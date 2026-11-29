# 拾壁 2.0

壁画照片的数字修补工作台。界面刻意做得更简单：打开图 → 自动或手动画缺损 → 看建议 → 一键或分步修复 → 色彩增强 → 拖动对比与导出。

**所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。**

本仓库的默认分支现为拾壁 2.0。拾壁 1.0 仍保留在 git 历史中，也可从 2026-11-26 与 2026-11-29 的便携版 GitHub Releases 获取。

本项目是独立目录，不修改官方仓库 `D:\lyn\壁画修复agent`。本地 LaMa / SAM / Qwen / SD 权重从官方 `models` 目录只读加载，并使用官方项目已经装好的 `.venv`。

## 启动方式

在本机进入本目录后运行：

```powershell
cd D:\lyn\拾壁2.0
.\start.ps1
```

或：

```powershell
& 'D:\lyn\壁画修复agent\.venv\Scripts\python.exe' -m shibi2.desktop
```

命令行跑通示例坐佛图（不打开窗口）：

```powershell
cd D:\lyn\拾壁2.0
& 'D:\lyn\壁画修复agent\.venv\Scripts\python.exe' -m shibi2.cli oneclick samples\original.jpg --out demos\buddha --local-only
```

## 架构要点

1. **缺损识别**会生成多值化图：黑色 = 不修复；裂缝、颜料缺失、地仗缺失、起甲、污渍、密集小坑、其他缺损各有固定颜色。手动画笔可以按类型涂到这张图上，也可用橡皮清成黑色。
2. **DeepSeek**（`deepseek-flash`）支持看图、返回缺损框、色彩建议和文字流程，**不能生成修补像素**。有 key 时，API 框会与本地残差/密布小坑检测融合，不会只信几个框。没有 key 时，本地检测 + 本地分路修复 + 色彩增强 + 拖动对比仍可完整使用。
3. **像素修补**默认走本机模型路由（见下）。「尝试 API 修补」接口已保留；当前 DeepSeek 会明确回退到本地，不会伪造 API 生成结果。其他 API 提供商可在设置里切换（接口预留）。
4. **一键修复**先给出建议流程，再按该流程自动执行：分类修复，并按建议做色彩增强。
5. **色彩增强**复用本机已验证的 Lab vibrance（只提彩度、不改明度），强度可按建议调整。
6. **拖动对比**保留在主画布的「拖动对比」视图中。

### DeepSeek 能力与折中

查阅官方文档（2026）：`deepseek-flash` 的输入可以是文本和图像，输出只有文本；`deepseek-v4-pro` 只有文本输入。因此 2.0 把「API 识别 / 建议 / 规划」和「本地像素修补」分开，而不是假装 API 已经画出了修复图。

### 默认本地路由

先按下表运行，再用坐佛图实测后写入 `demos/bench/bench_report.md`。原则：

- 细裂缝 → Navier–Stokes（本机坐佛图上裂缝很少）
- 密集小坑 / 中小缺失 → Telea（在坐佛图上比结构保护 NS 填得更干净；启发式残差分会偏向“抹得更平”，所以最终以目视对照为准）
- 中小面积颜料缺失、起甲 → Telea
- 较大地仗或颜料缺失 → LaMa
- 污渍 → 周边色调匹配，必要时再轻量 NS
- **不把已被否决的 strength=0.80 加强扩散当作默认路径，也不整幅重绘五官。**

## API Key

在应用的「API 设置」里填写，或把 `DEEPSEEK_API_KEY` 写入本目录下未跟踪的 `.env`（可参考 `.env.example`）。不要把密钥提交到 git，也不要写进说明文档。

## 目录

- `shibi2/` 检测、路由修复、色彩增强、可插拔 API、桌面桥
- `ui/` 简单工作台（Qt WebEngine）
- `samples/original.jpg` 坐佛测试图（md5 `47fd425dabbafb5394304045383fae3f`）
- `demos/` 演示与模型对比输出
- `data/` 本机会话工作目录（不使用官方 `data` 或 `workbench.sqlite3`）


## 多轮识别与修复

修复一次之后可以再识别、再修复，不需要把结果另存为新图。

1. 打开图像，点「识别当前图」（或直接「一键修复」）。
2. 查看建议后一键或按类型修复。拖动对比始终对照**最初原图**。
3. 再点「识别当前图」：识别对象是**上一轮修复后的画布**，会生成新的多值化缺损图。手动画笔和橡皮仍然可用。
4. 再修复。可以继续循环。若已修好一轮，再点「一键修复」会自动先对当前结果重新识别，再修复。
5. 「撤销上一步」可回到上一轮识别或修复结果。

命令行多轮示例：

```powershell
& 'D:\lyn\壁画修复agent\.venv\Scripts\python.exe' -m shibi2.cli iterate samples\original.jpg --rounds 2 --out demos\iterate
```

## 壁画纹理网络与分类微调

2.0 可在本项目 `models/` 下加载自行训练的权重（不改官方仓库模型）：

- `models/mural_inpaint.pt`：密布小坑、中小缺失的默认修复工具，在 Telea 引导上补回壁画纹理。
- `models/damage_refine.pt`：识别后把软风化/中调色斑从「颜料缺失」校正为「污渍」，走更温和的色调匹配。

训练数据与脚本见 `training/README.md`。坐佛图只做验证。对照：

```
python -m shibi2.cli compare samples\original.jpg --out demos\new-models --local-only
```

五官与勾线在修复时作为硬约束保留。结果仍是数字修补，不是历史原貌。
