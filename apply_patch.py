# -*- coding: utf-8 -*-
"""
给 So-VITS-SVC 整合包的 models.py 打补丁：零初始化说话人嵌入 emb_g。

为什么需要：
    预训练 G_0.pth 不含 emb_g 这一层，加载时会被随机初始化（std≈1.0）。
    这个随机向量经 cond_layer 注入网络每一层，严重破坏预训练权重，
    实测会导致输出音色完全失真、基频塌到 ~86Hz。
    单说话人场景只有 1 个向量，零初始化后让它从"无扰动"状态开始学，
    只承载该说话人真正学到的偏移量。

用法：
    python apply_patch.py                  # 自动定位整合包根目录
    SVC_ROOT=D:\path\to\pack python apply_patch.py
    python apply_patch.py D:\path\to\pack  # 直接指定

脚本是幂等的：重复运行不会重复插入。原文件会先备份为 models.py.bak_<时间戳>。
"""
import os
import sys
import shutil
import datetime

ANCHOR = "self.emb_g = nn.Embedding(n_speakers, gin_channels)"
MARK = "self.emb_g.weight.zero_()"

PATCH = """        # 说话人嵌入零初始化：预训练不含 emb_g，随机值会经 cond_layer
        # 注入每一层并破坏预训练权重。单说话人下让它从零开始学偏移。
        if n_speakers > 0:
            with torch.no_grad():
                self.emb_g.weight.zero_()
"""


def default_root():
    env_root = os.environ.get("SVC_ROOT")
    if env_root and env_root.strip():
        return os.path.abspath(os.path.expanduser(env_root.strip()))
    legacy = r"D:\7zip"
    if os.path.isdir(legacy):
        return legacy
    return os.path.join(os.path.expanduser("~"), "SoVITS-SVC")


def read_text(path):
    for enc in ("utf-8", "gbk"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read(), enc
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"无法解码: {path}")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else default_root()
    target = os.path.join(root, "models.py")
    if not os.path.isfile(target):
        print(f"[X] 找不到 {target}")
        return 1

    text, enc = read_text(target)
    if MARK in text:
        print(f"[√] 已打过补丁，无需重复: {target}")
        return 0
    if ANCHOR not in text:
        print(f"[X] 没找到锚点，整合包版本可能不同: {ANCHOR}")
        return 1

    bak = target + ".bak_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(target, bak)
    print(f"    备份 -> {bak}")

    line_end = text.find("\n", text.index(ANCHOR))
    if line_end < 0:
        line_end = len(text)
    patched = text[:line_end + 1] + PATCH + text[line_end + 1:]

    with open(target, "w", encoding=enc) as f:
        f.write(patched)
    print(f"[√] 补丁已写入: {target}")
    print("    重新训练即可生效（建议同时确认 lr<=1e-5 且 amp=fp32）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
