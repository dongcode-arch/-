# So-VITS-SVC 训练与换音流水线

把视频/音频里的人声训练成 So-VITS-SVC 模型，再把模型套到别的歌曲或人声上。封装了素材体检、人声分离、切片、特征提取、训练、健康自检、换音混音的完整流程。

针对 So-VITS-SVC 4.8 整合包设计，在 RTX 5070 Laptop (8GB) 上实测通过。

## 能做什么

- 从视频/音频抽音轨，用 MDX23C/UVR 分离人声和伴奏
- 切片、重采样、响度归一，生成 filelist 并提取 HuBERT/F0 特征
- 单说话人训练，针对小数据集和 8GB 显存调过参数
- 模型健康自检 —— 防止 loss 下降但音色塌缩
- 歌曲/人声换音，自动混回伴奏
- 增量追加素材，不必从头准备数据集

## 目录

```
svc_pipeline.py      主流水线（8 个子命令）
uvr_separate.py      独立 UVR 人声分离模块（绕开 app.py 自动启动 WebUI）
svc.bat              Windows 快捷入口
apply_patch.py       models.py 零初始化补丁（解决 emb_g 随机初始化污染）
tools/
  scan_voice.py      批量扫描视频，按基频粗筛候选素材
  compare_voice.py   候选与目标音色的 MFCC/F0 严格比对
docs/使用说明.md     完整参数、素材要求和踩坑记录
```

## 前置条件

一份 So-VITS-SVC 4.8 整合包，里面要有：

- `workenv/Python/python.exe` 与 `workenv/Lib/site-packages`
- `ffmpeg/bin/ffmpeg.exe`、`ffprobe.exe`
- `uvr5_models/` 下的 MDX23C 模型
- `pre_trained_model/` 下的预训练权重（含 `768l12/G_0.pth`、`D_0.pth`）
- `resample.py`、`preprocess_flist_config.py`、`preprocess_hubert_f0.py`、`train.py`、`inference_main.py`、`mdx_inference.py`

环境要求：NVIDIA 显卡（8GB 可跑）、Windows（用了 `.bat`；Python 主脚本本身跨平台，路径需自行调整）。

设置整合包根目录：

```cmd
set SVC_ROOT=D:\path\to\your\sovits-pack
```

不设置时，脚本依次尝试旧版本机路径 `D:\7zip`，再尝试用户目录下的 `~/SoVITS-SVC`。

## 快速开始

```cmd
svc.bat check     <素材>          REM 1. 体检
svc.bat prepare   <素材>          REM 2. 准备数据（全量替换）
svc.bat preprocess                 REM 3. 提取特征
svc.bat train --epochs 2000 --batch_size 4 --lr 1e-5 --amp fp32
svc.bat verify                     REM 4. 必跑：检查模型有没有塌
svc.bat infer  <歌曲>              REM 5. 换音
```

后续想追加素材：

```cmd
svc.bat add <新素材>               REM 保留旧切片，并入新素材后重采样
svc.bat preprocess
svc.bat train --epochs 2000 --batch_size 4 --lr 1e-5 --amp fp32
```

## 关键参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--lr` | `1e-5` | 素材少时**不要**用官方 `1e-4`，一轮就能打崩预训练权重 |
| `--amp` | `fp32` | 不要用 `bf16`；GradScaler 是 fp16 专用，会让输出塌成恒定基频 |
| `--batch_size` | `4` | 8GB 显存适用 |
| `--f0` | `rmvpe` | F0 预测器 |
| `--transpose` | `0` | 变调半音数 |
| `--cluster` | `0.0` | 特征检索占比，提升咬字清晰度 |

完整参数说明见 `docs/使用说明.md`。

## 踩过的坑

1. **学习率过大**：小数据集 + 小 batch 时 `1e-4` 会让 `pre.weight` 的 std 从 0.0409 塌到 0.0093，输出变成高频噪声。用 `1e-5`。
2. **预训练权重没真正加载**：`train.py` 会加载 `logs/44k/G_*.pth` 当作续训起点，残留的旧 checkpoint 会污染训练。脚本强制覆盖 `G_0.pth`/`D_0.pth`，并校验预训练权重不含 `emb_g`。
3. **bf16 + GradScaler 不兼容**：输出塌成恒定 86Hz。用 fp32。
4. **emb_g 随机初始化**：预训练不含 `emb_g`，默认随机值经 cond_layer 注入每一层。用 `apply_patch.py` 做零初始化。
5. **checkpoint 文件名与 iteration 错位**：滚动删除后 `G_800.pth` 里可能只有 iteration=401。按文件内的 `iteration` 字段选最新模型，别信文件名。
6. **loss 下降 ≠ 模型正常**：一定要跑 `verify`，比较重建音频的基频与谱质心。

## 素材建议

- 时长 >= 10 分钟（最低 3 分钟），单人、干净、无伴奏无回声
- 先用 `check` 看有效声段比例
- 素材不够时用 `add` 追加，别用 `prepare` 覆盖

## 素材筛选工具

```cmd
python tools\scan_voice.py <视频目录>
python tools\compare_voice.py <目标音色的音频或视频> [scan_result.json]
```

第一个按基频/有效声段粗筛，第二个用 F0 统计 + MFCC 做严格比对。目标基频区间写在 `scan_voice.py` 顶部，换成你自己的目标改那几个常量即可。

## 许可与免责

本仓库未附带许可证文件，请自行决定使用条款。声音克隆涉及他人声音权益，请确保你有权使用训练素材，不要用于冒充真人。
