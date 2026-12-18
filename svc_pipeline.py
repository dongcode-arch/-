# -*- coding: utf-8 -*-
"""
So-VITS-SVC 4.8 —— 视频/音频 -> 训练模型 -> 歌曲换音 流水线

设计要点:
  * 全部在整合包根目录下运行, 复用其内置 workenv / ffmpeg / uvr5_models
    根目录通过环境变量 SVC_ROOT 指定 (旧版本机默认 D:\\7zip)
  * 8GB 显存 (RTX 5070 Laptop) 下 batch_size 已下调
  * 每个阶段可独立重跑, 中断后能续

用法:
  python svc_pipeline.py check      <素材路径>      # 素材质量体检
  python svc_pipeline.py prepare    <素材路径>      # 全量准备: 抽音轨 -> 分离 -> 切片 -> 重采样
  python svc_pipeline.py add        <素材路径>      # 增量追加: 保留旧切片, 并入新素材
  python svc_pipeline.py preprocess                 # hubert/f0 特征提取 + 生成 filelist
  python svc_pipeline.py train      [选项]          # 训练 So-VITS 主模型
  python svc_pipeline.py train_diff [轮数]          # 训练扩散模型(可选, 音质更好)
  python svc_pipeline.py verify                     # 模型健康自检(训练后必跑)
  python svc_pipeline.py infer      <歌曲> [选项]   # 歌曲换音
"""
import os
import sys
import json
import shutil
import subprocess
import argparse
import datetime
import traceback

# ---------------------------------------------------------------- 路径常量
def _default_root():
    """定位 So-VITS-SVC 整合包根目录。

    优先级：环境变量 SVC_ROOT > 旧版本机路径 D:\\7zip > ~/SoVITS-SVC
    换机器时只需设置 SVC_ROOT，不用改代码。
    """
    env_root = os.environ.get("SVC_ROOT")
    if env_root and env_root.strip():
        return os.path.abspath(os.path.expanduser(env_root.strip()))
    legacy = r"D:\7zip"
    if os.path.isdir(legacy):
        return legacy
    return os.path.join(os.path.expanduser("~"), "SoVITS-SVC")


ROOT = _default_root()
PY = os.path.join(ROOT, "workenv", "Python", "python.exe")
SITE = os.path.join(ROOT, "workenv", "Lib", "site-packages")
FFMPEG = os.path.join(ROOT, "ffmpeg", "bin", "ffmpeg.exe")
FFPROBE = os.path.join(ROOT, "ffmpeg", "bin", "ffprobe.exe")

DATASET_RAW = os.path.join(ROOT, "dataset_raw")     # 原始素材 (切片前)
DATASET = os.path.join(ROOT, "dataset", "44k")       # 训练切片 (重采样后)
LOGS = os.path.join(ROOT, "logs", "44k")             # 训练产物
MODELS = os.path.join(ROOT, "models")                # 导出模型
FILELISTS = os.path.join(ROOT, "filelists")
CONFIGS = os.path.join(ROOT, "configs")
SEPARATED = os.path.join(ROOT, "separated")
RESULTS = os.path.join(ROOT, "results")

SPK = "A"          # 说话人文件夹名 (与 configs/config.json 的 spk.A 对应)
WORK = os.path.join(ROOT, "_svc_work")              # 本流水线的工作区


def env():
    """复刻 启动webui.bat 的环境, 否则 venv 起不来 (base 路径已失效)."""
    e = dict(os.environ)
    e["PYTHONHOME"] = os.path.join(ROOT, "workenv", "Python")
    e["PYTHONPATH"] = SITE
    e.pop("PYVENV_LAUNCHER", None)
    # Windows 控制台默认 GBK, 强制 UTF-8 输出 + 避免 GBK 编码报错
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONUTF8"] = "1"
    return e


def run(cmd, cwd=ROOT, desc=""):
    """跑一条命令, 继承环境变量。"""
    if isinstance(cmd, list):
        # subprocess 要求全是 str, 数字统一转字符串
        cmd = [str(x) for x in cmd]
    if desc:
        print(f"\n>>> {desc}\n    $ {cmd}", flush=True)
    p = subprocess.run(cmd, cwd=cwd, env=env(), shell=isinstance(cmd, str),
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = (p.stdout or "") + (p.stderr or "")
    if out.strip():
        # 只打尾部, 前面可能是海量进度条
        tail = "\n".join(out.strip().splitlines()[-25:])
        print(tail, flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"命令失败 (exit {p.returncode}): {cmd}")
    return out


def py(script, *args, desc=""):
    """调用整合包内的 python 脚本。"""
    cmd = [PY, script] + [str(a) for a in args]
    return run(cmd, desc=desc or f"运行 {script}")


def ensure_dirs():
    for d in (DATASET_RAW, DATASET, LOGS, MODELS, FILELISTS, CONFIGS, SEPARATED, RESULTS, WORK):
        os.makedirs(d, exist_ok=True)


def ffprobe_info(path):
    """返回 (duration, sr, channels, codec)。"""
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries",
         "format=duration:stream=codec_name,sample_rate,channels",
         "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        d = json.loads(out.stdout)
    except Exception:
        return None
    dur = float(d.get("format", {}).get("duration") or 0)
    sr = ch = codec = None
    for s in d.get("streams", []):
        if s.get("codec_type") == "audio":
            codec = s.get("codec_name")
            sr = int(s.get("sample_rate") or 0)
            ch = int(s.get("channels") or 0)
            break
    return dur, sr, ch, codec


# ================================================================ 阶段 0: 体检
def cmd_check(src):
    """素材质量体检: 时长/采样率/声道/静音比/是否有背景音乐迹象。"""
    ensure_dirs()
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        print(f"[X] 文件不存在: {src}")
        return 1

    info = ffprobe_info(src)
    if not info:
        print("[X] 无法解析音频流, 可能不是音视频文件")
        return 1
    dur, sr, ch, codec = info
    print("=" * 56)
    print("素材体检报告")
    print("=" * 56)
    print(f"  文件      : {src}")
    print(f"  时长      : {dur:.1f} 秒 ({dur/60:.1f} 分钟)")
    print(f"  采样率    : {sr} Hz")
    print(f"  声道      : {ch} ({'立体声' if ch == 2 else '单声道' if ch == 1 else '?'})")
    print(f"  编码      : {codec}")

    # 转成临时 wav 做静音分析
    tmp = os.path.join(WORK, "_check.wav")
    os.makedirs(WORK, exist_ok=True)
    run([FFMPEG, "-y", "-i", src, "-vn", "-ac", "1", "-ar", "44100",
         "-af", "loudnorm=I=-23:TP=-2:LRA=11", tmp], desc="转临时 wav 用于分析")

    import wave
    import numpy as np
    with wave.open(tmp, "rb") as w:
        sr2 = w.getframerate()
        raw = w.readframes(w.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    frame = int(0.05 * sr2)
    n = len(audio) // frame
    rms = np.array([np.sqrt(np.mean(audio[i*frame:(i+1)*frame]**2)) + 1e-9
                    for i in range(n)])
    db = 20 * np.log10(rms)
    active = db > (db.max() - 40)
    ratio = active.mean()

    print(f"  有效声段  : {ratio*100:.1f}%  (低于此值说明有大量静音/噪声)")
    print(f"  峰值电平  : {20*np.log10(max(abs(audio))):.1f} dBFS")

    print("-" * 56)
    ok = True
    if dur < 180:
        print("[!] 素材不足 3 分钟 —— 训练出的模型会明显失真, 建议 >= 10 分钟")
        ok = False
    else:
        print("[√] 时长充足 (>= 3 分钟)")
    if ratio < 0.25:
        print("[!] 有效声段过少 —— 可能是纯音乐/环境音, 请确认素材里有人声说话")
        ok = False
    else:
        print("[√] 有效声段比例正常")
    if ch == 2:
        print("[!] 立体声 —— 建议单声道人声 (先做 UVR 分离再切片)")
    else:
        print("[√] 单声道")
    print("-" * 56)
    print("结论:", "可以进行" if ok else "建议更换素材")
    return 0


# ================================================================ 阶段 1: 素材准备
def extract_audio(src, out_wav):
    """从视频抽音轨 -> 44.1k 单声道 wav (不做响度归一, 留给 resample.py)。"""
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    run([FFMPEG, "-y", "-i", src, "-vn", "-ac", "1", "-ar", "44100",
         "-c:a", "pcm_s16le", out_wav], desc="抽取音轨 -> 44.1k 单声道 wav")
    return out_wav


def separate_vocal(wav, model="MDX23C-8KFFT-InstVoc_HQ", out_name="vocals"):
    """用 UVR 分离人声。返回 (人声路径, 伴奏路径或 None)。

    走独立的 uvr_separate 模块 —— app.py 在 import 时就会 launch() 启动
    WebUI, 在脚本里用不了, 所以复刻了它内部的 MDX23C 调用。
    """
    os.makedirs(SEPARATED, exist_ok=True)
    out_dir = os.path.join(SEPARATED, out_name)
    os.makedirs(out_dir, exist_ok=True)
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from uvr_separate import separate
        vocal, inst = separate(wav, model, out_dir)
        return vocal, inst
    except Exception as e:
        print(f"    [警告] 分离失败 ({type(e).__name__}: {e}), 退回用原音频")
        return wav, None


def slice_audio(src_wav, out_dir, min_sec=2.0, max_sec=10.0):
    """用整合包自带的 slicer2 切成 2~10 秒片段。"""
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.lower().endswith(".wav"):
            os.remove(os.path.join(out_dir, f))
    sys.path.insert(0, ROOT)
    from modules.slicer2 import Slicer
    import soundfile as sf
    import numpy as np

    audio, sr = sf.read(src_wav, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    slicer = Slicer(sr=sr, threshold=-40, min_length=5000, min_interval=300,
                    hop_size=10, max_sil_kept=500)
    chunks = slicer.slice(audio)
    n = 0
    for i, ch in enumerate(chunks):
        if ch.ndim > 1:
            ch = ch.T
        d = len(ch) / sr
        if d < min_sec:
            continue
        while d > max_sec:
            # 过长再切一刀
            half = int(max_sec * sr)
            sf.write(os.path.join(out_dir, f"seg_{n:04d}.wav"), ch[:half], sr)
            ch = ch[half:]
            d = len(ch) / sr
            n += 1
            if d < min_sec:
                break
        if d < min_sec:
            continue
        sf.write(os.path.join(out_dir, f"seg_{n:04d}.wav"), ch, sr)
        n += 1
    print(f"    切出 {n} 个片段 -> {out_dir}")
    return n


def resample_dataset():
    """把 dataset_raw 全量重采样到 dataset/44k，旧的 dataset 先备份。"""
    if os.path.isdir(DATASET) and os.listdir(DATASET):
        bak = os.path.join(WORK, "dataset_backup_" +
                           datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        shutil.move(DATASET, bak)
        print(f"    旧数据集已备份到 {bak}")
    os.makedirs(DATASET, exist_ok=True)
    py("resample.py", "--in_dir", DATASET_RAW, "--out_dir2", DATASET,
       desc="重采样 + 响度归一")


def cmd_add(src):
    """增量追加素材：不清空原有切片，新素材切片后并入，再全量重采样。"""
    ensure_dirs()
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        print(f"[X] 文件不存在: {src}")
        return 1

    stem = os.path.splitext(os.path.basename(src))[0]
    stage = os.path.join(WORK, "add_" + stem)
    os.makedirs(stage, exist_ok=True)

    print("\n[1/5] 抽取音轨")
    raw = extract_audio(src, os.path.join(stage, "raw.wav"))

    print("\n[2/5] 分离人声")
    vocal, _inst = separate_vocal(raw, out_name="add_" + stem)

    print("\n[3/5] 切片到临时目录")
    tmp_seg = os.path.join(stage, "segments")
    n = slice_audio(vocal, tmp_seg)
    if n == 0:
        print("[X] 没切出有效片段 —— 素材可能没有人声")
        return 1

    # 关键：用带前缀的文件名，避免覆盖原有切片
    prefix = f"add_{stem[:8]}_"
    spk_dir = os.path.join(DATASET_RAW, SPK)
    os.makedirs(spk_dir, exist_ok=True)
    added = 0
    for f in sorted(os.listdir(tmp_seg)):
        if f.lower().endswith(".wav"):
            shutil.copy2(os.path.join(tmp_seg, f),
                         os.path.join(spk_dir, prefix + f))
            added += 1
    before = sum(1 for f in os.listdir(spk_dir) if f.lower().endswith(".wav")) - added
    print(f"    新增 {added} 段 -> {spk_dir} (原有 {before} 段)")

    print("\n[4/5] 全量重采样 -> dataset/44k/")
    resample_dataset()

    total = sum(1 for f in os.listdir(os.path.join(DATASET, SPK))
                if f.lower().endswith(".wav"))
    print(f"\n[√] 追加完成: dataset/44k/{SPK}/ 共 {total} 个 wav")
    return 0


def cmd_prepare(src):
    """视频/音频 -> dataset_raw/<SPK>/*.wav (未重采样)"""
    ensure_dirs()
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        print(f"[X] 文件不存在: {src}")
        return 1

    stem = os.path.splitext(os.path.basename(src))[0]
    stage = os.path.join(WORK, stem)
    os.makedirs(stage, exist_ok=True)

    print("\n[1/4] 抽取音轨")
    raw = extract_audio(src, os.path.join(stage, "raw.wav"))

    print("\n[2/4] 分离人声 (去掉背景音乐/伴奏)")
    vocal, _inst = separate_vocal(raw, out_name="prep_" + stem)

    print("\n[3/4] 切片 (2~10 秒)")
    spk_dir = os.path.join(DATASET_RAW, SPK)
    n = slice_audio(vocal, spk_dir)

    if n == 0:
        print("[X] 没切出有效片段 —— 素材可能没有人声")
        return 1

    print("\n[4/4] 重采样到 44.1k (loudnorm) -> dataset/44k/")
    resample_dataset()

    total = sum(1 for f in os.listdir(os.path.join(DATASET, SPK))
                if f.lower().endswith(".wav"))
    print(f"\n[√] 准备完成: dataset/44k/{SPK}/ 共 {total} 个 wav")
    return 0


# ================================================================ 阶段 2: 预处理
def cmd_preprocess(encoder="vec768l12", f0="rmvpe", use_diff=False, num_proc=2,
                   val_ratio=0.1, min_val=1):
    """生成 filelist + 提取 hubert/f0/spec 特征。

    num_proc 默认 2 —— 每个进程都要占一份显存, 8GB 卡上开太多会 OOM。
    """
    ensure_dirs()
    print(f"\n[1/3] 生成 filelist (encoder={encoder})")
    args = ["preprocess_flist_config.py", "--speech_encoder", encoder,
            "--val_ratio", val_ratio, "--min_val_per_spk", min_val]
    if use_diff:
        args.append("--use_diff")
    py(*args, desc="生成 train/val  filelist")

    # 清掉模板遗留的旧 test.txt (指向早已不存在的 taffy/nyaru 路径)
    test_list = os.path.join(FILELISTS, "test.txt")
    if os.path.isfile(test_list):
        with open(test_list, encoding="utf-8") as f:
            stale = [l.strip() for l in f if l.strip()]
        bad = [p for p in stale if not os.path.isfile(os.path.join(ROOT, p))]
        if bad:
            with open(test_list, "w", encoding="utf-8") as f:
                f.write("")
            print(f"    清理了失效的 test.txt ({len(bad)} 条指向不存在的文件)")

    for name in ("train.txt", "val.txt", "test.txt"):
        p = os.path.join(FILELISTS, name)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]
            print(f"    {name}: {len(lines)} 条")

    print(f"\n[2/3] 提取 hubert/f0 特征 (f0={f0}, 并发 {num_proc})")
    args = ["preprocess_hubert_f0.py", "--num_processes", num_proc,
            "--f0_predictor", f0]
    if use_diff:
        args.append("--use_diff")
    py(*args, desc="特征提取 (这一步比较慢)")

    print("\n[3/3] 校验")
    with open(os.path.join(FILELISTS, "train.txt"), encoding="utf-8") as f:
        items = [l.strip() for l in f if l.strip()]
    missing = [p for p in items if not os.path.isfile(os.path.join(ROOT, p))]
    if missing:
        print(f"    [X] 有 {len(missing)} 个文件在 filelist 里但不存在!")
        for m in missing[:5]:
            print("       ", m)
        return 1
    dur = 0.0
    for p in items:
        info = ffprobe_info(os.path.join(ROOT, p))
        if info:
            dur += info[0]
    print(f"    [√] {len(items)} 个文件全部就位, 训练集总时长 {dur/60:.1f} 分钟")
    return 0


# ================================================================ 阶段 3: 训练
def tune_config(batch_size=8, epochs=2000, lr=1e-5, diff_batch=8,
                amp="fp32", keep_ckpts=10):
    """按 8GB 显存 + 小数据集调整训练配置。

    lr 默认 1e-5 而不是官方的 1e-4:
      素材少(几个片段)时 batch 也很小, 梯度噪声极大, 1e-4 会把预训练权重直接打崩
      (实测 pre.weight std 从 0.0409 塌到 0.0093, 输出变成高频噪声)。
    amp 默认 fp32:
      训练代码里 GradScaler 是 fp16 专用工具, 配 bf16 会出问题(实测输出塌到 86Hz 恒定)。
    """
    cfg_path = os.path.join(CONFIGS, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["train"]["batch_size"] = batch_size
    cfg["train"]["epochs"] = epochs
    cfg["train"]["learning_rate"] = lr
    cfg["train"]["fp16_run"] = (amp != "fp32")
    cfg["train"]["half_type"] = "bf16" if amp == "bf16" else "fp16"
    cfg["train"]["all_in_mem"] = True
    cfg["train"]["keep_ckpts"] = keep_ckpts
    cfg["train"]["lr_decay"] = 0.999999
    cfg["train"]["eval_interval"] = max(400, epochs // 4)
    cfg["train"]["log_interval"] = 100
    # 单说话人
    cfg["model"]["n_speakers"] = 1
    cfg["spk"] = {SPK: 0}
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False)
    print(f"    config.json: batch={batch_size} epochs={epochs} lr={lr} amp={amp}")

    dy = os.path.join(CONFIGS, "diffusion.yaml")
    if os.path.isfile(dy):
        import re
        with open(dy, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = re.sub(r"(?m)^(\s*batch_size:)\s*\d+", rf"\g<1> {diff_batch}", txt)
        txt = re.sub(r"(?m)^(\s*cache_device:)\s*\w+", r"\g<1> cpu", txt)
        txt = re.sub(r"(?m)^(\s*epochs:)\s*\d+", rf"\g<1> {epochs}", txt)
        with open(dy, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"    diffusion.yaml: batch={diff_batch} cache_device=cpu")


# 编码器名 -> pre_trained_model 下的子目录名
# 目录用的是模型代号(768l12/hubertsoft/...), 不是编码器选项名(vec768l12/...)
ENCODER_DIR = {
    "vec256l9": "",
    "vec768l12": "768l12",
    "vec768l12_tiny": "tiny/vec768l12_vol_emb",
    "hubertsoft": "hubertsoft",
    "whisper-ppg": "whisper-ppg",
    "cnhubertlarge": "cnhubertlarge",
    "dphubert": "dphubert",
    "wavlmbase+": "wavlmbase+",
    "whisper-ppg-large": "whisper-ppg-large",
}


def pretrain_dir(encoder):
    """返回该编码器对应的预训练模型目录。"""
    sub = ENCODER_DIR.get(encoder, encoder)
    return os.path.join(ROOT, "pre_trained_model", sub) if sub \
        else os.path.join(ROOT, "pre_trained_model")


def verify_pretrain_loaded(encoder="vec768l12"):
    """检查 logs/44k 里的 G_0/D_0 确实是预训练权重, 而不是上一次训练的产物。

    这是踩过的坑: train.py 会加载 logs/44k/G_*.pth 继续训练, 如果那里躺的是
    上一轮训练产出的(已被污染的) checkpoint, 就会在坏基础上继续训, 最终音色完全失真。
    判据: 预训练文件没有 emb_g, 训练产物有; 且文件大小差约 3 倍(含优化器状态)。
    """
    import torch
    for name in ("G_0.pth", "D_0.pth"):
        p = os.path.join(LOGS, name)
        if not os.path.isfile(p):
            return False, f"缺少 {name}"
        try:
            sd = torch.load(p, map_location="cpu", weights_only=False).get("model", {})
        except Exception as e:
            return False, f"{name} 读取失败: {e}"
        if "emb_g.weight" in sd:
            return False, (f"{name} 含 emb_g —— 这是训练产物不是预训练权重, "
                           f"会被当成断点续训的起点")
    return True, "预训练权重正常"


def cmd_train(epochs=2000, batch_size=8, encoder="vec768l12",
              lr=1e-5, amp="fp32", fresh=True):
    ensure_dirs()
    print("[0/5] 调整训练配置 (8GB 显存)")
    tune_config(batch_size=batch_size, epochs=epochs, lr=lr, amp=amp)

    # train.py 启动时会把 configs/config.json 复制到 logs/44k/config.json 再读副本。
    # 这里先删掉旧副本, 保证用的是刚调好的配置。
    stale = os.path.join(LOGS, "config.json")
    if os.path.isfile(stale):
        try:
            with open(stale, encoding="utf-8") as f:
                old = json.load(f)
            print(f"    旧副本: epochs={old['train']['epochs']} "
                  f"batch={old['train']['batch_size']} "
                  f"fp16={old['train']['fp16_run']} "
                  f"all_in_mem={old['train']['all_in_mem']}")
        except Exception:
            pass
        os.remove(stale)

    print("\n[1/5] 装载预训练模型")
    # 关键: 必须强制覆盖 logs/44k 里的 G_0/D_0。
    # train.py 会把 logs/44k/G_*.pth 当作"断点续训的起点"加载, 如果那里躺的是
    # 上一次训练的产物(已被污染的 checkpoint), 就会在坏基础上继续训。
    src_dir = pretrain_dir(encoder)
    for f in ("D_0.pth", "G_0.pth"):
        s = os.path.join(src_dir, f)
        d = os.path.join(LOGS, f)
        if not os.path.isfile(s):
            print(f"    [X] 找不到预训练 {f}: {s}")
            return 1
        if fresh and os.path.isfile(d):
            os.remove(d)
        shutil.copy2(s, d)
        print(f"    {f} -> logs/44k/ ({os.path.getsize(d)/1024/1024:.0f} MB)")

    ok, msg = verify_pretrain_loaded(encoder)
    if not ok:
        print(f"    [X] 预训练权重校验失败: {msg}")
        return 1
    print(f"    [√] {msg}")

    # 清掉旧的训练产物, 避免 keep_ckpts 滚动删除时把预训练也删掉
    if fresh:
        for f in os.listdir(LOGS):
            if (f.startswith("G_") or f.startswith("D_")) and f.endswith(".pth") \
                    and f not in ("G_0.pth", "D_0.pth"):
                os.remove(os.path.join(LOGS, f))
        for sub in ("eval",):
            p = os.path.join(LOGS, sub)
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)

    print("\n[2/5] 开始训练 So-VITS 主模型")
    print(f"    (epochs={epochs}, batch={batch_size}, lr={lr}, amp={amp}, 8GB 显存)")
    run([PY, "train.py", "-c", "configs/config.json", "-m", "44k"],
        desc="train.py")

    print("\n[3/5] 训练完成, 导出模型")
    os.makedirs(MODELS, exist_ok=True)
    # 按 checkpoint 里的 iteration 选最新的, 不要按文件名排序
    # (keep_ckpts 滚动删除会让文件名和实际轮数错位)
    import torch
    latest, best_it = None, -1
    for f in os.listdir(LOGS):
        if not (f.startswith("G_") and f.endswith(".pth")):
            continue
        if f == "G_0.pth":
            continue                      # 预训练, 不导出
        try:
            it = torch.load(os.path.join(LOGS, f), map_location="cpu",
                            weights_only=False).get("iteration", 0)
        except Exception:
            it = 0
        if it > best_it:
            best_it, latest = it, f
    if latest:
        dst = os.path.join(MODELS, f"{SPK}_{latest}")
        shutil.copy2(os.path.join(LOGS, latest), dst)
        print(f"    [√] {latest} (iteration={best_it}) -> models/{os.path.basename(dst)}")
    else:
        print("    [X] logs/44k 里没找到 G_*.pth")
    return 0


def cmd_train_diff(epochs=2000, batch_size=8):
    ensure_dirs()
    tune_config(diff_batch=batch_size, epochs=epochs)
    print("\n[1/2] 装载扩散预训练模型")
    src = os.path.join(ROOT, "pre_trained_model", "diffusion", "vec768l12", "model_0.pt")
    dst = os.path.join(LOGS, "diffusion", "model_0.pt")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(src) and not os.path.isfile(dst):
        shutil.copy2(src, dst)
        print("    model_0.pt -> logs/44k/diffusion/")

    print("\n[2/2] 开始训练扩散模型")
    run([PY, "train_diff.py"], desc="train_diff.py")

    latest = None
    d = os.path.join(LOGS, "diffusion")
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.startswith("model_") and f.endswith(".pt"):
                latest = f
    if latest:
        os.makedirs(os.path.join(MODELS, "diffusion"), exist_ok=True)
        shutil.copy2(os.path.join(d, latest),
                     os.path.join(MODELS, "diffusion", latest))
        print(f"    [√] {latest} -> models/diffusion/{latest}")
    return 0


# ================================================================ 阶段 4: 换音
def cmd_verify(model=None):
    """模型健康自检: 用验证集样本重建, 对比原音频的基频/谱质心。

    这是踩坑后加的 —— 训练 loss 下降并不代表模型正常, 塌缩时 loss 照样降。
    判据:
      F0 与原音频接近(±25%)  且  谱质心接近(±40%)  -> 健康
    """
    import numpy as np
    import soundfile as sf

    ensure_dirs()
    model = model or find_model()
    if not model:
        print("[X] 找不到模型, 请先 train")
        return 1
    print(f"模型: {model}\n")

    # 挑一个验证集样本
    val_list = os.path.join(FILELISTS, "val.txt")
    sample = None
    if os.path.isfile(val_list):
        with open(val_list, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and os.path.isfile(os.path.join(ROOT, line)):
                    sample = os.path.join(ROOT, line)
                    break
    if not sample:
        print("[X] 验证集为空, 先跑 preprocess")
        return 1
    print(f"验证样本: {os.path.basename(sample)}")

    # 原音频特征
    a0, sr0 = sf.read(sample, always_2d=False)
    if a0.ndim > 1:
        a0 = a0.mean(axis=1)
    a0 = a0.astype(np.float32)

    def f0_median(a, sr):
        fl, hop = 1024, 256
        vals = []
        for i in range(0, len(a) - fl, hop):
            s = a[i:i + fl]
            if np.sqrt((s ** 2).mean()) < 0.02:
                continue
            s = s - s.mean()
            c = np.correlate(s, s, "full")[fl - 1:]
            if c[0] <= 0:
                continue
            lo, hi = int(sr / 450), int(sr / 70)
            if hi >= len(c):
                continue
            idx = int(np.argmax(c[lo:hi])) + lo
            if idx > 0 and c[idx] / c[0] > 0.3:
                vals.append(sr / idx)
        return float(np.median(vals)) if vals else 0.0

    def centroid(a, sr):
        S = np.abs(np.fft.rfft(a)).astype(np.float64)
        f = np.fft.rfftfreq(len(a), 1 / sr).astype(np.float64)
        return float((S * f).sum() / (S.sum() + 1e-12))

    f0_o, cen_o = f0_median(a0, sr0), centroid(a0, sr0)

    # 跑推理
    raw_dir = os.path.join(ROOT, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    stem = "verify_sample"
    shutil.copy2(sample, os.path.join(raw_dir, stem + ".wav"))
    for f in os.listdir(RESULTS):
        if f.startswith(stem):
            os.remove(os.path.join(RESULTS, f))

    cfg = os.path.join(CONFIGS, "config.json")
    run([PY, "inference_main.py", "-m", model, "-c", cfg, "-n", stem,
         "-t", "0", "-s", SPK, "-f0p", "rmvpe", "-cr", "0.0"],
        desc="推理验证样本")

    outs = [f for f in os.listdir(RESULTS) if f.startswith(stem)]
    if not outs:
        print("[X] 推理没有产出文件")
        return 1
    a1, sr1 = sf.read(os.path.join(RESULTS, outs[0]), always_2d=False)
    if a1.ndim > 1:
        a1 = a1.mean(axis=1)
    a1 = a1.astype(np.float32)
    f0_r, cen_r = f0_median(a1, sr1), centroid(a1, sr1)

    print()
    print(f"{'':<10} {'基频(Hz)':>12} {'谱质心(Hz)':>12} {'RMS':>8}")
    print(f"{'原音频':<10} {f0_o:12.1f} {cen_o:12.0f} {np.sqrt((a0**2).mean()):8.4f}")
    print(f"{'模型重建':<10} {f0_r:12.1f} {cen_r:12.0f} {np.sqrt((a1**2).mean()):8.4f}")
    print()

    f0_ok = f0_o > 0 and abs(f0_r - f0_o) / f0_o < 0.25
    cen_ok = cen_o > 0 and abs(cen_r - cen_o) / cen_o < 0.40
    if f0_ok and cen_ok:
        print("[√] 模型健康 —— 基频与音色都对得上")
        return 0
    print("[X] 模型异常 —— 音色塌缩。检查:")
    print("    1) logs/44k/G_0.pth 是不是预训练权重(训练产物含 emb_g, 预训练不含)")
    print("    2) 学习率是否过大(素材少时用 1e-5, 别用 1e-4)")
    print("    3) 混合精度是否用了 bf16(GradScaler 是 fp16 专用, 配 bf16 会塌)")
    return 1


def find_model():
    """找 iteration 最大的 G_*.pth 模型 (不按文件名排序, 文件名和实际轮数会错位)。"""
    import torch
    best, best_it = None, -1
    for base in (MODELS, LOGS):
        if not os.path.isdir(base):
            continue
        for f in os.listdir(base):
            if not (f.startswith("G_") and f.endswith(".pth")):
                continue
            p = os.path.join(base, f)
            try:
                it = torch.load(p, map_location="cpu",
                                weights_only=False).get("iteration", 0)
            except Exception:
                it = 0
            if it > best_it:
                best_it, best = it, p
    return best


def cmd_infer(song, model=None, f0="rmvpe", encoder="vec768l12",
              transpose=0, cluster=0.0, k_step=100, enhance=False,
              use_diff=False):
    """歌曲换音: 分离人声 -> SVC 转换 -> 混回伴奏。

    参数名严格对齐 inference_main.py:
      -m 模型 -c 配置 -n 源文件名(放 raw/ 下) -t 变调 -s 说话人
      -f0p F0预测器 -cr 聚类比例 -ks 扩散步数 -eh 增强器
    """
    ensure_dirs()
    song = os.path.abspath(song)
    if not os.path.isfile(song):
        print(f"[X] 歌曲不存在: {song}")
        return 1

    model = model or find_model()
    if not model:
        print("[X] 没找到训练好的模型 (models/G_*.pth), 请先 train")
        return 1
    print(f"    模型: {model}")

    stage = os.path.join(WORK, "infer_" +
                         datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(stage, exist_ok=True)

    print("\n[1/3] 分离歌曲人声/伴奏")
    wav = os.path.join(stage, "song.wav")
    run([FFMPEG, "-y", "-i", song, "-vn", "-ar", "44100",
         "-c:a", "pcm_s16le", wav], desc="转 wav")

    vocals, inst = separate_vocal(wav, out_name="infer_" +
                                  datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    if not vocals:
        print("    [提示] 分离失败, 直接对整首歌转换 (效果会差些)")
        vocals = wav
        inst = None

    print("\n[2/3] SVC 音色转换")
    cfg = os.path.join(ROOT, "configs", "config.json")
    with open(cfg, encoding="utf-8") as f:
        c = json.load(f)
    # 注意: -s 要的是说话人"名字"(如 "A"), 不是数字 id。
    # infer_tool 用 spk2id.get(speaker) 查表, 数字只在 type is int 时才 fallback。
    spk_name = SPK

    # inference_main.py 约定源文件放在 raw/ 下, 用文件名(不含扩展名)引用
    raw_dir = os.path.join(ROOT, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    stem = "svc_input"
    shutil.copy2(vocals, os.path.join(raw_dir, stem + ".wav"))

    kw = ["inference_main.py",
          "-m", model,
          "-c", cfg,
          "-n", stem,
          "-t", transpose,
          "-s", spk_name,
          "-f0p", f0,
          "-cr", cluster,
          "-p", 0.1]
    if enhance:
        kw.append("-eh")
    if use_diff:
        dm = os.path.join(MODELS, "diffusion", "model_0.pt")
        dc = os.path.join(CONFIGS, "diffusion.yaml")
        if os.path.isfile(dm):
            kw += ["-dm", dm, "-dc", dc, "-ks", k_step]
            print("    使用扩散模型")
    run([PY] + kw, desc="inference_main.py")

    # 找输出 (results/ 下, 扩展名可能是 wav/flac/mp3)
    AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")
    out = None
    cands = [f for f in sorted(os.listdir(RESULTS))
             if f.startswith(stem) and f.lower().endswith(AUDIO_EXT)]
    if not cands:
        cands = [f for f in sorted(os.listdir(RESULTS))
                 if f.lower().endswith(AUDIO_EXT)]
    if cands:
        out = os.path.join(RESULTS, cands[-1])
    if not out:
        print("    [X] results/ 里没找到输出")
        return 1
    print(f"    SVC 输出: {os.path.basename(out)}")

    print("\n[3/3] 混音输出")
    final = os.path.join(RESULTS, "final_" +
                         datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav")
    if inst:
        run([FFMPEG, "-y", "-i", out, "-i", inst,
             "-filter_complex",
             "[0:a]volume=1.0[a];[1:a]volume=0.85[b];[a][b]amix=inputs=2:duration=longest",
             "-c:a", "pcm_s16le", final], desc="人声 + 伴奏 混音")
    else:
        shutil.copy2(out, final)
    print(f"\n[√] 完成: {final}")
    return 0


# ================================================================ 主入口
def main():
    ap = argparse.ArgumentParser(add_help=True)
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("prepare", help="素材准备: 抽音轨/分离/切片/重采样 (全量替换)")
    p.add_argument("src")

    p = sub.add_parser("add", help="增量追加素材: 保留原有切片, 新素材并入后重采样")
    p.add_argument("src")

    p = sub.add_parser("preprocess", help="生成 filelist + 特征提取")
    p.add_argument("--encoder", default="vec768l12")
    p.add_argument("--f0", default="rmvpe")
    p.add_argument("--use_diff", action="store_true")
    p.add_argument("--num_proc", type=int, default=2)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--min_val", type=int, default=1)

    p = sub.add_parser("train", help="训练 So-VITS 主模型")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--encoder", default="vec768l12")
    p.add_argument("--lr", type=float, default=1e-5,
                   help="学习率。素材少时务必 <=1e-5, 1e-4 会打崩预训练权重")
    p.add_argument("--amp", default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--continue", dest="fresh", action="store_false",
                   help="从 logs/44k 现有 checkpoint 继续训练(默认从预训练重新开始)")

    p = sub.add_parser("train_diff", help="训练扩散模型")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=8)

    p = sub.add_parser("infer", help="歌曲换音")
    p.add_argument("song")
    p.add_argument("--model", default=None)
    p.add_argument("--f0", default="rmvpe")
    p.add_argument("--transpose", type=int, default=0)
    p.add_argument("--cluster", type=float, default=0.0)
    p.add_argument("--k_step", type=int, default=100)
    p.add_argument("--enhance", action="store_true")
    p.add_argument("--use_diff", action="store_true")

    p = sub.add_parser("check", help="素材体检")
    p.add_argument("src")

    p = sub.add_parser("verify", help="模型健康自检(用验证集重建对比)")
    p.add_argument("--model", default=None)

    args = ap.parse_args()
    if not args.cmd:
        ap.print_help()
        return 1

    try:
        if args.cmd == "prepare":
            return cmd_prepare(args.src)
        if args.cmd == "add":
            return cmd_add(args.src)
        if args.cmd == "preprocess":
            return cmd_preprocess(args.encoder, args.f0, args.use_diff, args.num_proc,
                                  args.val_ratio, args.min_val)
        if args.cmd == "train":
            return cmd_train(args.epochs, args.batch_size, args.encoder,
                             args.lr, args.amp, args.fresh)
        if args.cmd == "train_diff":
            return cmd_train_diff(args.epochs, args.batch_size)
        if args.cmd == "verify":
            return cmd_verify(args.model)
        if args.cmd == "infer":
            return cmd_infer(args.song, args.model, args.f0, transpose=args.transpose,
                            cluster=args.cluster, k_step=args.k_step,
                            enhance=args.enhance, use_diff=args.use_diff)
        if args.cmd == "check":
            return cmd_check(args.src)
    except Exception:
        traceback.print_exc()
        return 2
    return 0


if __name__ == "__main__":
    # Windows 控制台按 UTF-8 输出, 避免中文乱码 / GBK 编码报错
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
