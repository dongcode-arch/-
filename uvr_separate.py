# -*- coding: utf-8 -*-
"""
独立的 UVR 人声/伴奏分离模块。

为什么不直接用 app.py: 它在 import 时就会 app.launch() 启动 WebUI
(inbrowser=True 还会弹浏览器), 在脚本里用不了。所以这里复刻它内部的
MDX23C 调用逻辑, 直接用底层 API。

用法:
    from uvr_separate import separate
    vocal_path, inst_path = separate("song.wav", "MDX23C-8KFFT-InstVoc_HQ")
"""
import os
import sys
import json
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
MDX_DATA = os.path.join(ROOT, "mdx_model_data")
UVR_MODELS = os.path.join(ROOT, "uvr5_models")


def _find_model_file(model_name):
    """在 uvr5_models/ 下递归找模型文件。"""
    for root, _, files in os.walk(UVR_MODELS):
        for f in files:
            if model_name.lower() in f.lower():
                return os.path.join(root, f)
    return None


def _load_audio(path, sr=44100):
    """读成 [2, T] float32 立体声。优先 ffmpeg。"""
    import soundfile as sf
    try:
        data, in_sr = sf.read(path, always_2d=True, dtype="float32")
        if in_sr != sr:
            import librosa
            data = librosa.resample(data.T, orig_sr=in_sr, target_sr=sr).T
        if data.shape[1] < 2:
            data = np.repeat(data, 2, axis=1)
        return data[:, :2].T.copy()          # -> [2, T]
    except Exception:
        pass
    # fallback: ffmpeg
    import subprocess
    import tempfile
    ffmpeg = os.path.join(ROOT, "ffmpeg", "bin", "ffmpeg.exe")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp = tf.name
    subprocess.run([ffmpeg, "-y", "-i", path, "-ac", "2", "-ar", str(sr),
                    "-c:a", "pcm_f32le", tmp],
                   capture_output=True, check=True)
    data, _ = sf.read(tmp, always_2d=True, dtype="float32")
    os.remove(tmp)
    return data[:, :2].T.copy()


def separate(audio_path, model_name="MDX23C-8KFFT-InstVoc_HQ",
             out_dir=None, device=None, verbose=True):
    """分离人声/伴奏。

    Returns: (vocal_path or None, instrumental_path or None)
    """
    import torch  # 无论 device 是否显式传入都要用 torch.load
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if out_dir is None:
        out_dir = os.path.join(ROOT, "separated")
    os.makedirs(out_dir, exist_ok=True)

    model_file = _find_model_file(model_name)
    if not model_file:
        raise FileNotFoundError(f"找不到分离模型: {model_name}")

    sys.path.insert(0, ROOT)
    import mdx_inference as mdx_mod
    import soundfile as sf

    # --- 找配置 ---
    config_yaml = "model_2_stem_full_band_8k.yaml"
    config_path = os.path.join(MDX_DATA, "mdx_c_configs", config_yaml)
    params = mdx_mod.get_mdx_params(model_file, MDX_DATA)
    if params and "config_yaml" in params:
        config_yaml = params["config_yaml"]
        config_path = os.path.join(MDX_DATA, "mdx_c_configs", config_yaml)
    if not os.path.isfile(config_path):
        config_path = os.path.join(MDX_DATA, config_yaml)
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"找不到 MDXC 配置: {config_yaml}")

    config = mdx_mod.load_mdx_c_config(config_path)
    model = mdx_mod.TFC_TDF_net(config, device)
    model.load_state_dict(torch.load(model_file, map_location="cpu"))
    model.to(device).eval()

    if verbose:
        print(f"    引擎: MDX-Net | 模型: {os.path.basename(model_file)}")
        print(f"    设备: {device}")

    mix = _load_audio(audio_path)
    overlap = getattr(config.inference, "num_overlap", 8)
    result = mdx_mod.mdx_c_separate(model, config, mix, device,
                                     overlap=overlap, batch_size=1)

    stem_name = os.path.splitext(os.path.basename(audio_path))[0]
    out_files = []
    vocal = inst = None

    if isinstance(result, dict):
        for stem, audio in result.items():
            a = np.asarray(audio).squeeze()
            if a.ndim == 3:
                a = a[0]
            if a.ndim == 2 and a.shape[0] <= a.shape[1]:
                a = a.T
            p = os.path.join(out_dir, f"{stem_name}_{stem.lower()}.wav")
            sf.write(p, a, 44100)
            out_files.append(p)
            if "vocal" in stem.lower():
                vocal = p
            elif "instrument" in stem.lower():
                inst = p
    else:
        a = np.asarray(result).squeeze()
        if a.ndim == 3:
            a = a[0]
        if a.ndim == 2 and a.shape[0] <= a.shape[1]:
            a = a.T
        p = os.path.join(out_dir, f"{stem_name}_separated.wav")
        sf.write(p, a, 44100)
        out_files.append(p)
        vocal = p

    if vocal is None and out_files:
        vocal = out_files[0]

    if verbose:
        print(f"    人声: {os.path.basename(vocal) if vocal else '无'}")
        print(f"    伴奏: {os.path.basename(inst) if inst else '无'}")
    return vocal, inst


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("-m", "--model", default="MDX23C-8KFFT-InstVoc_HQ")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    v, i = separate(a.audio, a.model, a.out)
    print("vocal:", v)
    print("instrumental:", i)
