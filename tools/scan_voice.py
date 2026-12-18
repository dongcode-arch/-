# -*- coding: utf-8 -*-
"""
从候选视频里找出与目标音色匹配的素材。

匹配思路(逐级筛选, 便宜的先做):
  1. 时长 >= 8s
  2. 有音轨, 且有效人声占比合理(不是纯音乐/静音)
  3. 基频中位数落在目标区间（默认值见下方常量，按你的目标修改）
  4. 谱质心(音色明亮度)接近目标

用整合包自带的 numpy/soundfile, 不依赖 ffmpeg 做重活。
"""
import os
import sys
import json
import subprocess
import numpy as np

def _default_root():
    env_root = os.environ.get("SVC_ROOT")
    if env_root and env_root.strip():
        return os.path.abspath(os.path.expanduser(env_root.strip()))
    legacy = r"D:\7zip"
    if os.path.isdir(legacy):
        return legacy
    return os.path.join(os.path.expanduser("~"), "SoVITS-SVC")


ROOT = _default_root()
FFPROBE = os.path.join(ROOT, "ffmpeg", "bin", "ffprobe.exe")
FFMPEG = os.path.join(ROOT, "ffmpeg", "bin", "ffmpeg.exe")
WORK = os.path.join(ROOT, "_svc_work", "scan")

# 示例目标特征：换成你自己的目标素材后，按实测结果调整这几个值
TARGET_F0_MED = 318.0        # 基频中位数
TARGET_F0_LO = 240.0
TARGET_F0_HI = 420.0
TARGET_SC_MIN = 8.0          # 最短片段


def probe(path):
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries",
         "format=duration:stream=codec_type,codec_name,sample_rate,channels",
         "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        d = json.loads(r.stdout)
    except Exception:
        return None
    dur = float(d.get("format", {}).get("duration") or 0)
    audio = None
    for s in d.get("streams", []):
        if s.get("codec_type") == "audio":
            audio = s
            break
    return dur, audio


def to_wav(src, dst, max_sec=60):
    """抽前 max_sec 秒音轨 -> 44.1k 单声道 wav (只为了分析, 不进训练集)."""
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", src, "-vn", "-t", str(max_sec),
                    "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", dst],
                   capture_output=True)
    return os.path.isfile(dst) and os.path.getsize(dst) > 1000


def analyze(wav):
    """返回 (基频中位, 有效人声占比, 谱质心) 或 None。"""
    import wave
    try:
        w = wave.open(wav, "rb")
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        w.close()
    except Exception:
        return None
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if len(a) < sr * 2:
        return None

    # 有效人声占比
    fl, hop = 1024, 256
    rms = []
    for i in range(0, len(a) - fl, hop):
        s = a[i:i + fl]
        rms.append(np.sqrt(np.mean(s ** 2)) + 1e-9)
    rms = np.array(rms)
    db = 20 * np.log10(rms)
    if db.max() < -50:
        return None
    voiced_ratio = float((db > db.max() - 35).mean())

    # 基频(自相关)
    f0s = []
    for i in range(0, len(a) - fl, hop):
        s = a[i:i + fl]
        if np.sqrt(np.mean(s ** 2)) < 0.02:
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
            f0s.append(sr / idx)
    if len(f0s) < 10:
        return None
    f0 = float(np.median(f0s))

    # 谱质心
    spec = np.abs(np.fft.rfft(a[:min(len(a), sr * 30)] * np.hanning(min(len(a), sr * 30))))
    freqs = np.fft.rfftfreq(min(len(a), sr * 30), 1 / sr)
    centroid = float((spec * freqs).sum() / max(spec.sum(), 1e-9))
    return f0, voiced_ratio, centroid


def main():
    if len(sys.argv) < 2:
        print("用法: python scan_voice.py <视频目录>")
        return 1
    root = sys.argv[1]
    os.makedirs(WORK, exist_ok=True)

    vids = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith((".mp4", ".mov", ".mkv")):
                p = os.path.join(dp, f)
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                if sz > 200_000:
                    vids.append(p)
    print(f"候选视频 {len(vids)} 个", flush=True)

    results = []
    for i, p in enumerate(vids):
        try:
            info = probe(p)
        except Exception:
            continue
        if not info:
            continue
        dur, ast = info
        if dur < TARGET_SC_MIN or not ast:
            continue

        tag = os.path.basename(p).rsplit(".", 1)[0][:40].replace("/", "_")
        wav = os.path.join(WORK, f"{i:03d}_{tag}.wav")
        if not to_wav(p, wav, max_sec=90):
            continue
        r = analyze(wav)
        if not r:
            continue
        f0, vr, cent = r
        # 命中: 基频在目标带内, 且有效人声占比高
        hit = (TARGET_F0_LO <= f0 <= TARGET_F0_HI) and vr >= 0.30
        results.append(dict(path=p, dur=round(dur, 1), f0=round(f0, 1),
                            voiced=round(vr, 3), centroid=round(cent, 0),
                            hit=hit))
        mark = "★" if hit else " "
        print(f"{mark} {dur:7.1f}s f0={f0:5.1f} voiced={vr:5.1%} "
              f"cent={cent:5.0f}  {os.path.basename(p)[:45]}", flush=True)
        os.remove(wav)

    hits = [r for r in results if r["hit"]]
    print(f"\n扫描 {len(results)} 个有语音的视频, 命中 {len(hits)} 个")
    with open(os.path.join(WORK, "scan_result.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for h in sorted(hits, key=lambda x: -x["dur"])[:20]:
        print(f"  ★ {h['dur']:7.1f}s  {h['path']}")


if __name__ == "__main__":
    main()
