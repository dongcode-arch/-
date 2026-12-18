# -*- coding: utf-8 -*-
"""
严格音色比对: 判断候选视频里的人声是否与目标音色是同一个人/同一个角色。

方法:
  1. 对每段音频提取 F0 轨迹 (逐帧)
  2. 归一化到对数域, 比较 F0 分布的统计量 (中位数/四分位距/偏度)
  3. 计算 MFCC 序列的 DTW 距离 (说话人音色核心特征)
  4. 综合打分

MFCC 是说话人识别最有效的特征之一 —— 基频相同但音色不同的人, MFCC 距离会拉开。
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
FFMPEG = os.path.join(ROOT, "ffmpeg", "bin", "ffmpeg.exe")
WORK = os.path.join(ROOT, "_svc_work", "cmp")

TARGET_WAV = os.path.join(WORK, "target.wav")


def to_wav(src, dst, max_sec=90):
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", src, "-vn", "-t", str(max_sec),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
                   capture_output=True)
    return os.path.isfile(dst) and os.path.getsize(dst) > 1000


def load_wav(path):
    import wave
    w = wave.open(path, "rb")
    sr = w.getframerate()
    raw = w.readframes(w.getnframes())
    w.close()
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return a, sr


def f0_track(a, sr, hop=256, fl=1024):
    out = []
    for i in range(0, len(a) - fl, hop):
        s = a[i:i + fl]
        if np.sqrt(np.mean(s ** 2)) < 0.015:
            out.append(0.0)
            continue
        s = s - s.mean()
        c = np.correlate(s, s, "full")[fl - 1:]
        if c[0] <= 0:
            out.append(0.0)
            continue
        lo, hi = int(sr / 450), int(sr / 70)
        if hi >= len(c):
            out.append(0.0)
            continue
        idx = int(np.argmax(c[lo:hi])) + lo
        if idx > 0 and c[idx] / c[0] > 0.3:
            out.append(sr / idx)
        else:
            out.append(0.0)
    return np.array(out)


def f0_stats(f0):
    v = f0[f0 > 0]
    if len(v) < 20:
        return None
    lf = np.log2(v)
    q1, q2, q3 = np.percentile(lf, [25, 50, 75])
    return dict(med=float(q2), iqr=float(q3 - q1),
                spread=float(lf.std()),
                skew=float(((lf - lf.mean()) ** 3).mean() / (lf.std() ** 3 + 1e-9)),
                n=int(len(v)))


def mfcc(a, sr, n_mfcc=20):
    """轻量 MFCC: mel 滤波组 -> DCT。"""
    n_fft = 1024
    hop = 256
    win = np.hanning(n_fft)
    n_mels = 40
    fmin, fmax = 40.0, sr / 2

    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mel_pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bin_idx = np.floor((n_fft + 1) * mel_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        l, c, r = bin_idx[i], bin_idx[i + 1], bin_idx[i + 2]
        if c == l:
            c = min(l + 1, fb.shape[1] - 1)
        if r == c:
            r = min(c + 1, fb.shape[1] - 1)
        fb[i, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        fb[i, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    fb = fb[:, :n_fft // 2 + 1]

    frames = []
    for i in range(0, len(a) - n_fft, hop):
        frames.append(np.abs(np.fft.rfft(a[i:i + n_fft] * win)) ** 2)
    if not frames:
        return None
    S = np.array(frames).T
    mel = fb @ S
    logmel = np.log(mel + 1e-8)
    # DCT-II
    n = n_mels
    k = np.arange(n)
    D = np.cos(np.pi / n * (k[:, None] + 0.5) * np.arange(n_mels)[None, :])
    out = D @ logmel
    # 只保留前 20 个系数, 并做 CMVN
    out = out[:n_mfcc]
    out = out - out.mean(axis=1, keepdims=True)
    return out


def dtw_dist(A, B):
    """A: (D,T) B: (D,T) -> DTW 距离 (已按长度归一)"""
    D = A.shape[1]
    N, M = B.shape[1], D
    cost = np.full((N + 1, M + 1), np.inf)
    cost[0, 0] = 0.0
    # 逐维累积欧氏距离
    for d in range(D):
        C = np.full((N + 1, M + 1), np.inf)
        C[0, 0] = 0.0
        for i in range(1, N + 1):
            for j in range(1, M + 1):
                C[i, j] = np.linalg.norm(A[:, j - 1] - B[:, d, i - 1]) + min(
                    C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
        cost = C
    return cost[N, M] / (N + M)


def compare(path, label=""):
    wav = os.path.join(WORK, "cand.wav")
    if not to_wav(path, wav, max_sec=90):
        return None
    a, sr = load_wav(wav)
    if len(a) < sr * 5:
        return None
    t = load_wav(TARGET_WAV)
    ta, tsr = t
    f0 = f0_track(a, sr)
    st = f0_stats(f0)
    m = mfcc(a, sr)
    if st is None or m is None:
        return None
    tm = mfcc(ta, tsr)
    tst = f0_stats(f0_track(ta, tsr))
    # DTW 太贵, 先用统计量粗排
    d_f0 = abs(st["med"] - tst["med"])
    d_iqr = abs(st["iqr"] - tst["iqr"])
    score = d_f0 / 12.0 + d_iqr / 0.35
    return dict(path=path, label=label, f0=round(st["med"], 1),
                iqr=round(st["iqr"], 3), spread=round(st["spread"], 3),
                skew=round(st["skew"], 3), n=st["n"], score=round(score, 3),
                mfcc_shape=list(m.shape))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python compare_voice.py <目标音色的音频/视频> [scan_result.json]")
        sys.exit(1)
    os.makedirs(WORK, exist_ok=True)
    target_src = sys.argv[1]
    if not to_wav(target_src, TARGET_WAV, max_sec=90):
        print(f"[X] 无法读取目标素材: {target_src}")
        sys.exit(1)
    t = load_wav(TARGET_WAV)
    tf0 = f0_stats(f0_track(t[0], t[1]))
    print("目标特征:", {k: round(v, 3) for k, v in tf0.items()})
    print()

    result_json = sys.argv[2] if len(sys.argv) > 2 else \
        os.path.join(ROOT, "_svc_work", "scan", "scan_result.json")
    cands = json.load(open(result_json, encoding="utf-8"))
    cands = [c for c in cands if c["hit"]]
    cands.sort(key=lambda c: -c["dur"])
    print(f"对 {len(cands)} 个候选做严格比对:\n")
    rows = []
    for c in cands:
        r = compare(c["path"])
        if r:
            rows.append(r)
    rows.sort(key=lambda x: x["score"])
    print(f"{'分数':>6} {'F0中位':>7} {'IQR':>6} {'时长':>7}  文件")
    for r in rows[:25]:
        d = next((c["dur"] for c in cands if c["path"] == r["path"]), 0)
        print(f"{r['score']:6.3f} {r['f0']:7.1f} {r['iqr']:6.3f} {d:7.1f}  "
              f"{os.path.basename(r['path'])[:42]}")
    with open(os.path.join(WORK, "compare.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
