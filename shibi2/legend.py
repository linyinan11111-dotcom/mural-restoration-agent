# -*- coding: utf-8 -*-
"""Multi-valued damage-map legend.

Black means "do not repair". Every other class has a stable RGB colour so the
colour image and the label map can be converted either way, including strokes
painted by hand in the UI.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# id, key, Chinese label, RGB
CLASSES = [
    (0, "none", "不修复", (0, 0, 0)),
    (1, "crack", "裂缝", (220, 50, 50)),
    (2, "paint_loss", "颜料缺失", (240, 200, 40)),
    (3, "plaster_loss", "地仗缺失", (230, 120, 30)),
    (4, "flaking", "起甲", (160, 80, 200)),
    (5, "stain", "污渍", (50, 130, 220)),
    (6, "dense_pits", "密集小坑", (20, 180, 150)),
    (7, "other", "其他缺损", (160, 160, 160)),
]

ID_TO_KEY = {i: k for i, k, _n, _c in CLASSES}
KEY_TO_ID = {k: i for i, k, _n, _c in CLASSES}
ID_TO_NAME = {i: n for i, _k, n, _c in CLASSES}
ID_TO_COLOR = {i: c for i, _k, _n, c in CLASSES}
KEY_TO_NAME = {k: n for _i, k, n, _c in CLASSES}
KEY_TO_COLOR = {k: c for _i, k, _n, c in CLASSES}

# Preferred local tool after the sitting-Buddha bench (see demos/bench_report.md).
# These are starting rules and may be updated by the bench script.
DEFAULT_ROUTING = {
    "crack": "ns",
    "dense_pits": "telea",
    "stain": "color",
    "paint_loss": "telea",
    "plaster_loss": "lama",
    "flaking": "telea",
    "other": "telea",
}

ROUTING_REASON = {
    "crack": "细裂缝用 Navier–Stokes 沿边缘传播；本机坐佛图上裂缝很少，NS 与 Telea 差别很小。",
    "dense_pits": "密布小坑优先用壁画纹理网络（在 Telea 引导上补回颗粒）；若该权重不存在则回退 Telea。",
    "stain": "污渍先做周边色调匹配；若有壁画纹理网络，再对残留做纹理修补，而不是用 NS 抹平。",
    "paint_loss": "中小面积颜料缺失优先走壁画纹理网络；单块大洞仍升到 LaMa。软风化更宜标成污渍，避免被 Telea 抹平。",
    "plaster_loss": "较大地仗缺失用 LaMa；小块优先走壁画纹理网络，否则 Telea。",
    "flaking": "起甲按中小缺失处理，优先壁画纹理网络，否则 Telea。",
    "other": "未分清的区域优先走壁画纹理网络，否则保守 Telea。",
}


def legend_items():
    return [
        {
            "id": i,
            "key": k,
            "name": n,
            "color": "#{:02x}{:02x}{:02x}".format(*c),
            "rgb": list(c),
            "route": DEFAULT_ROUTING.get(k, ""),
            "reason": ROUTING_REASON.get(k, ""),
        }
        for i, k, n, c in CLASSES
        if i != 0
    ] + [
        {
            "id": 0,
            "key": "none",
            "name": "不修复",
            "color": "#000000",
            "rgb": [0, 0, 0],
            "route": "",
            "reason": "黑色区域保持原样，修复模型不会改动。",
        }
    ]


def labels_to_color(labels: np.ndarray) -> np.ndarray:
    color = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for i, _k, _n, rgb in CLASSES:
        if i == 0:
            continue
        color[labels == i] = rgb
    return color


def color_to_labels(color: np.ndarray) -> np.ndarray:
    """Map a painted RGB image back to class ids by nearest legend colour."""
    rgb = np.asarray(color)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("多值化图需要 RGB。")
    palette = np.array([c for _i, _k, _n, c in CLASSES], dtype=np.int16)
    ids = np.array([i for i, _k, _n, _c in CLASSES], dtype=np.uint8)
    pixels = rgb.reshape(-1, 3).astype(np.int16)
    dist = np.linalg.norm(pixels[:, None, :] - palette[None, :, :], axis=2)
    nearest = ids[dist.argmin(axis=1)]
    # Pure black and near-black stay "do not repair".
    near_black = (pixels.max(axis=1) < 12)
    nearest[near_black] = 0
    return nearest.reshape(rgb.shape[:2])


def overlay(image: np.ndarray, labels: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    color = labels_to_color(labels)
    out = image.copy()
    active = labels > 0
    if not active.any():
        return out
    blend = (
        image.astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha
    )
    out[active] = np.clip(blend[active], 0, 255).astype(np.uint8)
    return out


def class_stats(labels: np.ndarray) -> Dict[str, dict]:
    total = float(labels.size)
    stats = {}
    for i, key, name, rgb in CLASSES:
        if i == 0:
            continue
        count = int((labels == i).sum())
        if count:
            stats[key] = {
                "id": i,
                "name": name,
                "pixels": count,
                "fraction": round(count / total, 6),
                "color": "#{:02x}{:02x}{:02x}".format(*rgb),
            }
    return stats
