# 拾壁 1.0（旧版）Windows 便携包

这是拾壁 1.0 桌面端的便携包，来自仓库 [mural-restoration-agent](https://github.com/linyinan11111-dotcom/mural-restoration-agent) 在 2026-11-26 的本机工作副本（提交 `0eb05eb`，并额外包含本机已有、但尚未提交到 Git 的「色彩增强」和「整图去缺损」功能）。

**所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。**

## 这个包里有什么

- 拾壁 1.0 源码、界面、启动脚本，以及 `拾壁.exe` 启动器（需与本包放在同一目录）。
- 本机未提交的色彩增强、整图去缺损相关代码。
- 可选本地修复权重 `models/big-lama.pt`（LaMa，约 196 MB）。
- `使用说明.md`、`README.md`、开源许可证。

## 这个包里没有什么

- 不含 API 密钥，不含 `.env`，不含默认工作数据或 `workbench.sqlite3`。
- 不含官方超大模型：Qwen-VL（约 4 GB）、Stable Diffusion inpainting（约 2.6 GB）、ControlNet、SAM 2。这些可在已有官方安装的 `models/` 目录中使用，或按仓库说明自行下载。
- 不含 Python 虚拟环境和 PyTorch（体积约数 GB，请在本机安装，见下方）。

## 如何打开

1. 解压本 zip 到任意目录，例如 `D:\拾壁1.0`。请保持文件夹结构完整，不要只抽出 `拾壁.exe`。
2. 安装 [Python 3.11 或更高版本](https://www.python.org/downloads/)（建议勾选 “Add python.exe to PATH”）。
3. 双击 `start.cmd`，或在该目录右键使用 PowerShell 运行 `.\start.ps1`。
   - 第一次运行会自动创建 `.venv` 并安装 Qt、OpenCV 等基础依赖，可能需要几分钟。
   - 之后会启动拾壁窗口。
4. 若希望使用 LaMa 大洞修补（本包已带 `models/big-lama.pt`），还需要 GPU 版 PyTorch。在本目录的 PowerShell 中执行：

```powershell
.\ .venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

无 NVIDIA 显卡时可改为普通 `pip install torch torchvision`（会慢一些，且不走本机 RTX）。

5. 不要把别人的 `.env` 或 API 密钥放进此目录后再二次分发。

## 依赖说明（是否自包含）

**不是完全自包含。** 解压后还需要本机 Python；基础界面和 OpenCV 修补（Telea / NS、色彩增强）在安装基础依赖后即可使用。LaMa 需要额外安装 PyTorch。Qwen / SD / SAM 等大模型需自行准备，不在本包内。

## 声明

本软件输出为数字图像修补或增强结果，不能替代文物修复方案，也不是历史原貌或文物定稿。
