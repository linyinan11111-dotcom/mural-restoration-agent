# 拾壁 2.0 Windows 便携包

拾壁 2.0 是在 1.0 之外的新项目：多轮「识别当前画布 → 再修复」、多值化缺损图、按缺损类型路由到本机模型，并包含已训练的壁画纹理网络与缺损分类微调权重。

**所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。**

## 这个包里有什么

- 拾壁 2.0 源码、界面、启动和安装脚本。
- 已训练权重：`models/mural_inpaint.pt`（壁画纹理修复）、`models/damage_refine.pt`（污渍/风化分类校正）。
- 本机 LaMa 权重副本 `models/big-lama.pt`（约 196 MB），用于较大空洞；2.0 会优先使用官方目录中的 LaMa，找不到时使用本包自带文件。
- 示例图 `samples/original.jpg`（坐佛测试图，仅作演示，不是训练数据）。
- 本说明。

## 这个包里没有什么

- 不含 `.env`、API 密钥、训练原始数据、`training/hf_cache`、会话 `data/`。
- 不含 Qwen-VL、Stable Diffusion、ControlNet、SAM 等官方超大模型（2.0 默认修复路径不依赖它们）。
- 不含完整 Python / PyTorch 环境（请按下面安装）。

## 如何打开

### 方式 A：本机已经安装了拾壁 1.0（推荐）

若电脑上已有官方拾壁目录及其 `.venv`（例如 `D:\lyn\壁画修复agent`）：

1. 解压本 zip。
2. 如官方目录不在默认位置，先设置环境变量 `SHIBI_OFFICIAL_ROOT` 为 1.0 目录。
3. 双击 `start.cmd` 或运行 `.\start.ps1`。2.0 会复用 1.0 的 Python 环境和（如有）LaMa 权重。

也可把本包与 1.0 便携包解压到同一父目录（文件夹名可以是 `壁画修复agent`、`mural-restoration-agent` 或 `shibi-1.0`）。

### 方式 B：没有 1.0，单独安装 2.0

1. 安装 [Python 3.11+](https://www.python.org/downloads/)，并勾选加入 PATH。
2. 在本包目录的 PowerShell 中运行：

```powershell
.\setup.ps1
```

脚本会创建 `.venv`，安装 Qt / OpenCV，并尝试安装 GPU 版 PyTorch（失败则再试默认源）。第一次可能需要较长时间与数 GB 磁盘。

3. 再运行 `.\start.ps1` 或双击 `start.cmd`。

### 命令行示例

```powershell
.\ .venv\Scripts\python.exe -m shibi2.cli oneclick samples\original.jpg --out demos\my-run --local-only
```

（若使用官方 1.0 的解释器，把上面的 `.venv` 换成官方路径。）

界面流程：导入图片 →「识别当前图」→ 审阅建议 / 可手动画笔 →「一键修复」。修好后可对**当前结果**再识别再修复。拖动对比始终对照最初原图。

DeepSeek 等 API 为可选项：如需使用，请自己在本包目录创建 `.env` 写入密钥，且不要把 `.env` 再分发出去。没有密钥时，本地识别、纹理网络修复和色彩增强仍可使用。

## 依赖说明（是否自包含）

**不是完全自包含。** 需要本机 Python。若已有拾壁 1.0 的 `.venv`，解压即可启动。若没有，请先运行 `setup.ps1`。修复默认走本包中的壁画纹理网络 + OpenCV，大洞才用 LaMa（本包已带权重，但仍需 PyTorch）。未捆绑 1.0 的 Qwen / SD 权重。

## 声明

本软件输出为数字图像修补或增强结果，不能替代文物修复方案，也不是历史原貌或文物定稿。2.0 所含微调权重在公开敦煌壁画图与合成退化上训练，坐佛图只作验证。
