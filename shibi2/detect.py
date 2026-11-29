# -*- coding: utf-8 -*-
"""Build a multi-valued damage map.

Local residual / crack / stain detectors always run, so dense halo pits are
not missed just because a vision model only returned a handful of boxes.
When a vision API is available, its boxes re-label residual pixels inside
those boxes and can add regions the local detector skipped. The API never
paints a whole loose rectangle as damage.
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from . import full_clean
from .enhance import local_color_advice
from .legend import KEY_TO_ID, ID_TO_KEY, class_stats, labels_to_color, color_to_labels, overlay

Progress = Optional[Callable[[str, int], None]]


def _emit(progress: Progress, message: str, pct: int):
    if progress:
        progress(message, pct)


def _circularity(area: float, perimeter: float) -> float:
    if perimeter <= 1:
        return 0.0
    return float(4 * np.pi * area / (perimeter * perimeter))


def _component_mask(labels, index) -> np.ndarray:
    return labels == index


def detect_local(image: np.ndarray, strength: float = 0.70, progress: Progress = None) -> tuple[np.ndarray, dict]:
    """Classify compact residuals and elongated cracks into the legend classes."""
    _emit(progress, "正在做本地缺损检测…", 10)
    params = full_clean.params_for_strength(strength)
    detected = full_clean.detect_defect_mask(image, strength=strength, params=params)
    binary = detected["mask"]
    detect_meta = detected.get("meta") or {}
    protect = detected["protect"]
    prot_info = detect_meta.get("protect") or {}
    gray = full_clean._to_gray(image)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2Lab).astype(np.float32)
    residual = detected.get("residual")
    if residual is None:
        residual = full_clean.dark_residual(gray, params.prior_scales)
    light = full_clean.light_residual(gray, params.prior_scales)
    field = detected["field"] > 0
    flesh = detected["flesh"] > 0
    zone_info = (detect_meta.get("zones") or {})

    labels = np.zeros(gray.shape, np.uint8)

    # Elongated dark lines that are not protected ink/ornament → cracks.
    bh = full_clean.directional_blackhat(gray)
    crack_bin = (bh > max(18, float(np.percentile(bh, 97)))) & (protect == 0)
    crack_bin = full_clean._keep_elongated(crack_bin.astype(np.uint8), min_length=18, min_aspect=3.2)
    # Don't let cracks claim the tiny compact pits.
    crack_bin = crack_bin & (cv2.dilate((binary > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    labels[crack_bin > 0] = KEY_TO_ID["crack"]

    work = (binary > 0) & (labels == 0) & (protect == 0)
    num, cc, stats, _ = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=8)
    _emit(progress, f"正在分类 {max(0, num-1)} 个残差连通域…", 35)

    for index in range(1, num):
        area = int(stats[index, cv2.CC_STAT_AREA])
        w = int(stats[index, cv2.CC_STAT_WIDTH])
        h = int(stats[index, cv2.CC_STAT_HEIGHT])
        region = cc == index
        aspect = max(w, h) / max(1, min(w, h))
        ys, xs = np.where(region)
        if ys.size == 0:
            continue
        peri = 0.0
        if area > 2:
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                peri = float(cv2.arcLength(max(contours, key=cv2.contourArea), True))
        circ = _circularity(area, peri)
        mean_res = float(residual[region].mean())
        mean_light = float(light[region].mean())
        # Chromatic distance vs a local ring: stains shift colour more than holes.
        ring = (cv2.dilate(region.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~region) & (protect == 0)
        if ring.any() and region.any():
            chroma_delta = float(np.linalg.norm(lab[region].mean(0)[1:] - lab[ring].mean(0)[1:]))
            luma_delta = float(lab[ring].mean(0)[0] - lab[region].mean(0)[0])  # positive = darker defect
        else:
            chroma_delta, luma_delta = 0.0, 0.0
        in_flesh = float(flesh[region].mean()) > 0.4
        in_field = float(field[region].mean()) > 0.4

        if aspect >= 3.6 and min(w, h) <= 10 and area >= 16:
            typ = "crack"
        elif area <= 140 and circ >= 0.18 and mean_res >= 8:
            typ = "dense_pits"
        elif chroma_delta >= 8.0 and abs(luma_delta) < 18 and area <= 1600:
            typ = "stain"
        elif mean_light >= 12 and luma_delta < 0 and area >= 80:
            typ = "plaster_loss"
        elif in_flesh and 80 <= area <= 900 and luma_delta >= 6:
            typ = "stain" if chroma_delta >= 5 else "paint_loss"
        elif area >= 500 and luma_delta >= 8:
            typ = "plaster_loss" if in_field and mean_light >= 6 else "paint_loss"
        elif 140 < area <= 700 and luma_delta >= 6:
            typ = "paint_loss"
        elif in_flesh and area <= 250:
            typ = "dense_pits"
        else:
            typ = "dense_pits" if area <= 220 else "other"
        labels[region] = KEY_TO_ID[typ]

    # Remaining compact residuals that the binary mask may have slightly missed
    # around already-labeled pits: leave them; one-click can dilate later.
    labels[protect > 0] = 0

    meta = {
        "source": "local",
        "strength": strength,
        "protect": {k: prot_info.get(k) for k in ("stroke_pixels", "ornament_pixels") if k in prot_info} if isinstance(prot_info, dict) else {},
        "zones": zone_info if isinstance(zone_info, dict) else {},
        "stats": class_stats(labels),
        "masked_fraction": round(float((labels > 0).mean()), 6),
        "detect_meta": {k: detect_meta.get(k) for k in detect_meta if k in ("mask_fraction", "passes") or isinstance(detect_meta.get(k), (int, float, str, bool))} if isinstance(detect_meta, dict) else {},
    }
    _emit(progress, "本地缺损检测完成", 55)
    return labels, meta


def _boxes_to_labels(image: np.ndarray, local: np.ndarray, items: list, scale: float) -> np.ndarray:
    """Re-label residual pixels inside vision boxes; never fill the raw rectangle."""
    h, w = local.shape
    out = local.copy()
    residual = (local > 0)
    # A 1-pixel dilation so a slightly loose box can still touch nearby pits,
    # without filling the gaps between many small pits inside a large halo box.
    dil = cv2.dilate(residual.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for item in items or []:
        typ = str(item.get("type") or item.get("kind") or "other")
        if typ not in KEY_TO_ID or typ == "none":
            typ = "other"
        bbox = item.get("bbox") or item.get("box") or []
        if len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [int(round(float(v) / scale)) if scale else int(v) for v in bbox]
        x0, x1 = np.clip(sorted((x0, x1)), 0, w)
        y0, y1 = np.clip(sorted((y0, y1)), 0, h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        region = np.zeros_like(local, dtype=bool)
        region[y0:y1, x0:x1] = True
        # Only residual (or dilated residual) pixels, never the whole box.
        claim = region & dil
        if typ == "crack":
            gray = full_clean._to_gray(image)
            bh = full_clean.directional_blackhat(gray[y0:y1, x0:x1])
            thin = np.zeros_like(local, dtype=bool)
            thin[y0:y1, x0:x1] = bh > max(14, float(np.percentile(bh, 96)) if bh.size else 14)
            claim = claim | (thin & region)
        if typ == "dense_pits":
            # Only residual pixels already found locally, not the gaps between pits.
            claim = region & residual
        # Do not let a vague "other/paint_loss" box overwrite dense pits.
        keep_pits = out == KEY_TO_ID["dense_pits"]
        if typ not in {"dense_pits", "crack"}:
            claim = claim & ~keep_pits
        out[claim] = KEY_TO_ID[typ]
    return out


def fuse_vision(image, local_labels, vision: dict, scale: float) -> tuple[np.ndarray, dict]:
    items = vision.get("items") or vision.get("regions") or []
    fused = _boxes_to_labels(image, local_labels, items, scale)
    meta = {
        "vision_items": len(items),
        "vision_note": vision.get("note") or vision.get("summary") or "",
        "stats": class_stats(fused),
        "masked_fraction": round(float((fused > 0).mean()), 6),
    }
    return fused, meta


def apply_manual(labels: np.ndarray, painted: np.ndarray, mode: str = "merge") -> np.ndarray:
    """Merge or replace with a hand-painted label map of the same size."""
    if painted.shape != labels.shape:
        raise ValueError("手绘掩膜与当前缺损图尺寸不一致。")
    if mode == "replace":
        return painted.copy()
    out = labels.copy()
    # Painted non-zero overwrites; a dedicated eraser sends 255 as clear? We use 0
    # only if mode is 'erase'. For merge, non-zero paint wins.
    painted = np.asarray(painted)
    out[painted > 0] = painted[painted > 0]
    return out


def erase_mask_from_image(eraser: np.ndarray) -> np.ndarray:
    """Turn an erase-layer image into a binary mask (nonzero pixels are cleared)."""
    arr = np.asarray(eraser)
    if arr.ndim == 3 and arr.shape[-1] == 4:
        return (arr[..., 3] > 8).astype(np.uint8) * 255
    if arr.ndim == 3:
        return (arr.max(axis=2) > 12).astype(np.uint8) * 255
    return (arr > 0).astype(np.uint8) * 255


def erase_labels(labels: np.ndarray, eraser: np.ndarray) -> np.ndarray:
    out = labels.copy()
    out[erase_mask_from_image(eraser) > 0] = 0
    return out


def render_maps(image: np.ndarray, labels: np.ndarray) -> dict:
    color = labels_to_color(labels)
    return {
        "color": color,
        "overlay": overlay(image, labels),
        "binary": ((labels > 0).astype(np.uint8) * 255),
        "stats": class_stats(labels),
        "masked_fraction": round(float((labels > 0).mean()), 6),
    }


def suggest_color(image: np.ndarray, vision: dict | None = None) -> dict:
    local = local_color_advice(image)
    if not vision:
        return local
    advice = vision.get("color_advice") or vision.get("color") or {}
    if not advice:
        return local
    try:
        strength = float(advice.get("strength", local["strength"]))
    except (TypeError, ValueError):
        strength = local["strength"]
    strength = float(np.clip(strength, 0.0, 0.8))
    note = str(advice.get("note") or advice.get("reason") or local["note"])
    return {
        "strength": round(strength, 2),
        "method": "lab_vibrance",
        "note": note,
        "source": "api+local",
        "mean_chroma": local.get("mean_chroma"),
        "mean_lightness": local.get("mean_lightness"),
        "disclaimer": local["disclaimer"],
        "api_raw_note": note,
    }
