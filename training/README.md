# 拾壁 2.0 壁画网络训练

本目录只属于 `D:\lyn\拾壁2.0`，不写入官方仓库。训练权重保存在 `../models/`。

## 数据

1. 主要来源：Hugging Face 数据集 `lkljty/Dunhuang_Grottoes_Painting`（CMAMRNet / BMVC 2025，敦煌壁画 GT + 缺损掩膜）。
2. 若 Hub 不完整，脚本会用已缓存的 GT，并可用 Wikimedia Commons 上公开许可的壁画照片补足。
3. 坐佛验证图（md5 `47fd425dabbafb5394304045383fae3f`）**不会**进入训练集。

导出：

```
python training/download_data.py
```

## 训练

使用官方 `.venv` 解释器，在 2.0 目录下：

```
python training/train.py --stage all --inpaint-steps 4000 --damage-steps 2000
```

- `models/mural_inpaint.pt`：在 Telea / 色调匹配引导上补回壁画纹理
- `models/damage_refine.pt`：把软风化/中调色斑从「颜料缺失」校正为「污渍」

## 对照

```
python -m shibi2.cli compare samples\original.jpg --out demos\new-models --local-only
```

所有结果都是对照片做的数字修补，不是历史原貌或文物定稿。
