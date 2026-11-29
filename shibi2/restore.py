# -*- coding: utf-8 -*-
"""Route each damage class to a local repair tool and composite the result.

Default routing (updated by scripts/bench_models.py after the sitting-Buddha
test): fine cracks and dense pits → NS (structure-preserving for pits);
stains → colour match; mid-size paint loss / flaking → Telea; large plaster
or paint loss → LaMa. Strength-0.80 enhanced diffusion is never the default.
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from . import full_clean
from .imaging import color_match, composite, evaluate, opencv_inpaint
from .legend import DEFAULT_ROUTING, ID_TO_KEY, KEY_TO_ID, KEY_TO_NAME, ROUTING_REASON, class_stats
from .protect import hard_protect

Progress = Optional[Callable[[str, int], None]]

# Size (pixels) at which paint/plaster loss is promoted from Telea to LaMa.
LARGE_LOSS = 2500

# Apply classes in this order so later large fills cannot smear earlier hairlines.
APPLY_ORDER = ["crack", "dense_pits", "stain", "flaking", "paint_loss", "plaster_loss", "other"]


def _emit(progress: Progress, message: str, pct: int):
    if progress:
        progress(message, pct)


def split_by_component_size(mask: np.ndarray, min_area: int = LARGE_LOSS):
    """Split a class mask so LaMa is only used on truly large holes, not a union of specks."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    large = np.zeros_like(binary)
    small = np.zeros_like(binary)
    if not binary.any():
        return large, small, 0
    count, cc, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    n_large = 0
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= min_area:
            large[cc == index] = 255
            n_large += 1
        else:
            small[cc == index] = 255
    return large, small, n_large


def choose_tool(kind: str, mask: np.ndarray, available: dict, routing: dict | None = None) -> str:
    routing = routing or DEFAULT_ROUTING
    tool = routing.get(kind, "telea")
    mural = bool(available.get("mural"))
    if kind in {"dense_pits", "flaking", "other"} and mural:
        tool = "mural"
    if kind == "stain":
        tool = "color"
    if kind in {"paint_loss", "plaster_loss"}:
        _large, _small, n_large = split_by_component_size(mask)
        if n_large and available.get("lama"):
            tool = "lama"
        elif mural:
            tool = "mural"
        else:
            tool = "telea"
    if tool == "lama" and not available.get("lama"):
        tool = "mural" if mural else "telea"
    if tool == "mural" and not mural:
        tool = "telea"
    return tool


def plan_from_labels(labels: np.ndarray, available: dict, routing: dict | None = None) -> list[dict]:
    steps = []
    for kind in APPLY_ORDER:
        cid = KEY_TO_ID[kind]
        mask = (labels == cid)
        if not mask.any():
            continue
        jobs = [(choose_tool(kind, mask.astype(np.uint8), available, routing), mask)]
        if kind in {"paint_loss", "plaster_loss"}:
            large, small, n_large = split_by_component_size(mask.astype(np.uint8))
            jobs = []
            if small.any():
                jobs.append((("mural" if available.get("mural") else "telea"), small))
            if large.any():
                jobs.append((("lama" if available.get("lama") else ("mural" if available.get("mural") else "telea")), large))
        for tool, sub in jobs:
            sub_mask = sub if sub.dtype != np.uint8 or sub.max() <= 1 else (sub > 0)
            if hasattr(sub, "dtype") and sub.dtype == np.uint8 and sub.max() > 1:
                sub_mask = sub > 0
            else:
                sub_mask = np.asarray(sub) > 0
            steps.append({
                "type": kind,
                "name": KEY_TO_NAME[kind],
                "tool": tool,
                "pixels": int(sub_mask.sum()),
                "fraction": round(float(mask.mean()), 6),
                "reason": ROUTING_REASON.get(kind, ""),
            })
    return steps


def _apply_tool(image, mask, tool: str, lama=None, mural=None, protect=None):
    binary = (mask > 0).astype(np.uint8) * 255
    if not binary.any():
        return image
    if tool == "ns":
        # Plain OpenCV NS stays inside the mask. The structure-preserving grain
        # paste used by whole-image cleanup under-filled classified pits on the
        # sitting-Buddha photo and could change unmasked pixels.
        return opencv_inpaint(image, binary, "ns", radius=3)
    if tool == "telea":
        return opencv_inpaint(image, binary, "telea", radius=4)
    if tool == "color":
        shifted = color_match(image, binary, strength=1.0)
        # Residual blotches: prefer the mural texture net so mid-tone stains are
        # not flattened by a second NS/Telea pass.
        residual = binary.copy()
        gray = cv2.cvtColor(shifted, cv2.COLOR_RGB2GRAY)
        ring = (cv2.dilate((binary > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (binary == 0)
        if ring.any():
            still = (binary > 0) & (gray + 8 < gray[ring].mean())
            residual = (still.astype(np.uint8) * 255)
        if residual.any() and mural is not None and mural.available():
            filled = mural.predict(shifted, residual, guidance="color")
            return composite(shifted, filled, residual)
        if residual.any():
            filled = opencv_inpaint(shifted, residual, "ns", radius=3)
            return composite(shifted, filled, residual)
        return shifted
    if tool == "mural":
        if mural is not None and mural.available():
            return mural.predict(image, binary, guidance="telea")
        return opencv_inpaint(image, binary, "telea", radius=4)
    if tool == "lama":
        if lama is None or not lama.available():
            return opencv_inpaint(image, binary, "telea", radius=5)
        prediction = lama.predict(image, binary)
        return composite(image, prediction, binary)
    return opencv_inpaint(image, binary, "telea", radius=3)


def restore_local(image: np.ndarray, labels: np.ndarray, lama=None, mural=None, routing: dict | None = None,
                  progress: Progress = None, use_hard_protect: bool = True) -> tuple[np.ndarray, dict]:
    available = {
        "lama": bool(lama and lama.available()),
        "mural": bool(mural and mural.available()),
        "telea": True, "ns": True, "color": True,
    }
    steps = plan_from_labels(labels, available, routing)
    if not steps:
        _emit(progress, "没有需要修复的区域", 100)
        return image.copy(), {"steps": [], "metrics": evaluate(image, image, labels), "note": "没有需要修复的区域。"}

    params = full_clean.params_for_strength(0.70)
    if use_hard_protect:
        protect, protect_meta = hard_protect(image, 0.70)
    else:
        protect, protect_meta = full_clean.structure_protect(image, params)
    work = image.copy()
    applied = []
    n = len(steps)
    for i, step in enumerate(steps):
        pct = 10 + int(80 * i / max(1, n))
        mask = (labels == KEY_TO_ID[step["type"]]).astype(np.uint8) * 255
        mask[protect > 0] = 0
        if not mask.any():
            applied.append(dict(step, skipped="protected"))
            continue
        jobs = [(step["tool"], mask)]
        if step["type"] in {"paint_loss", "plaster_loss"}:
            large, small, n_large = split_by_component_size(mask)
            jobs = []
            small_tool = "mural" if available.get("mural") else "telea"
            if small.any():
                jobs.append((small_tool, small))
            if large.any() and available.get("lama"):
                jobs.append(("lama", large))
            elif large.any():
                jobs.append((small_tool, large))
        for tool, sub in jobs:
            _emit(progress, f"正在用 {tool} 修复{step['name']}…", pct)
            work = _apply_tool(work, sub, tool, lama=lama, mural=mural, protect=protect)
            work[protect > 0] = image[protect > 0]
            applied.append({**step, "tool": tool, "pixels": int((sub > 0).sum())})
    _emit(progress, "本地分类修复完成", 95)
    metrics = evaluate(image, work, (labels > 0).astype(np.uint8) * 255)
    return work, {
        "steps": applied,
        "metrics": metrics,
        "stats": class_stats(labels),
        "available": available,
        "protect": {k: protect_meta.get(k) for k in ("protect_fraction", "face_line_pixels", "face_edge_pixels") if k in protect_meta},
        "disclaimer": "对照片做数字修补，不是历史原貌或文物定稿。",
    }


def restore_one_class(image: np.ndarray, labels: np.ndarray, kind: str, tool: str, lama=None) -> np.ndarray:
    mask = (labels == KEY_TO_ID[kind]).astype(np.uint8) * 255
    params = full_clean.params_for_strength(0.70)
    protect, _ = full_clean.structure_protect(image, params)
    mask[protect > 0] = 0
    return _apply_tool(image, mask, tool, lama=lama, mural=None, protect=protect)
