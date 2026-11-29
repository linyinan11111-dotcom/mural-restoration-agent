# Copied into 拾壁 2.0 from the official project's uncommitted
# mural_agent/full_clean.py (working tree on top of SHA 0eb05eb).
# This copy lives only in the 2.0 project; the official repository is not modified.

# -*- coding: utf-8 -*-
"""Whole-image digital defect cleanup for mural photographs.

This module fills compact pits, blotches and mid-tone stains on relatively
flat grounds (halo plaster, flesh, clouds, pink ground) while locking
line work, ornaments and facial identity. It is a digital cleanup of the
photograph, not historical appearance restoration or a conservation
deliverable.

The earlier isolated micro-defect detector missed many mid-halo pits and
face stains because it used a high residual floor (32 / 56) against a
morphological close. Here the clean local prior is a multi-scale median,
thresholds are robust (median + k·MAD), mid-tone compact residuals are
kept, and a second pass runs after the first fill so leftover stains
stand out against a cleaner prior.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_FULL_CLEAN_STRENGTH = 0.70
FULL_CLEAN_NOTE = "对照片做数字去缺损修补，不是历史原貌或文物定稿。"


@dataclass
class CleanParams:
    # Structure protect
    stroke_percentile: float = 94.0
    stroke_min_length: int = 16
    stroke_min_aspect: float = 2.4
    ornament_min_sat: int = 45
    ornament_min_chroma: float = 16.0
    ornament_max_area: int = 2500
    protect_dilate: int = 3
    # Zones
    density_window: int = 61
    density_threshold: float = 0.03
    edge_window: int = 41
    edge_threshold: float = 52.0
    flesh_edge_threshold: float = 36.0
    # Robust residual
    prior_scales: Tuple[int, ...] = (21, 31, 51)
    field_k: float = 2.15
    field_floor: float = 12.0
    midtone_k: float = 1.65
    midtone_floor: float = 10.0
    midtone_peak: float = 13.0
    flesh_k: float = 2.40
    flesh_floor: float = 14.0
    figure_k: float = 3.20
    figure_floor: float = 28.0
    light_floor_extra: float = 3.0
    # Component filters
    min_area_small: int = 5
    max_area_field: int = 2200
    max_area_midtone: int = 900
    max_area_flesh: int = 900
    max_area_figure: int = 700
    max_length: int = 80
    max_aspect: float = 3.2
    strong_aspect: float = 4.8
    min_circularity: float = 0.16
    midtone_min_circularity: float = 0.22
    min_delta_field: float = 6.0
    min_delta_midtone: float = 7.0
    min_delta_flesh: float = 8.0
    min_delta_figure: float = 12.0
    max_component_area: int = 3600
    dilate_field: int = 3
    dilate_flesh: int = 2
    dilate_figure: int = 2
    # Repair
    passes: int = 2
    inpaint_radius: int = 3
    grain_sigma: float = 1.1
    grain_jitter: int = 3
    mask_fraction_cap: float = 0.18


def params_for_strength(strength: float) -> CleanParams:
    """Map a 0–1 strength slider onto detector / repair settings."""
    s = float(np.clip(strength, 0.0, 1.0))
    base = CleanParams()
    # 0.00: no-op. 0.35: strong pits only. 0.70 default. 1.00: denser mid-tone.
    t = 0.0 if s <= 0.0 else (s - 0.20) / 0.80 if s > 0.20 else 0.0
    t = float(np.clip(t, 0.0, 1.0))
    field_floor = 20.0 - 10.0 * s          # 20 at 0, 13 at 0.70, 10 at 1
    midtone_floor = 16.0 - 8.0 * s         # 16 / 10.4 / 8
    flesh_floor = 20.0 - 8.0 * s           # 20 / 14.4 / 12
    figure_floor = 36.0 - 10.0 * s         # 36 / 29 / 26
    passes = 1 if s < 0.45 else (2 if s < 0.88 else 3)
    return replace(
        base,
        field_floor=max(9.0, field_floor),
        midtone_floor=max(8.0, midtone_floor),
        midtone_peak=max(11.0, 18.0 - 7.0 * s),
        flesh_floor=max(13.0, flesh_floor),
        figure_floor=max(22.0, figure_floor),
        field_k=2.45 - 0.40 * s,
        midtone_k=1.90 - 0.35 * s,
        flesh_k=2.70 - 0.40 * s,
        max_area_field=int(1800 + 2200 * s),
        max_area_midtone=int(700 + 900 * s),
        max_area_flesh=int(800 + 1400 * s),
        max_component_area=int(2400 + 2000 * s),
        dilate_field=2 if s < 0.4 else 3,
        passes=passes,
        inpaint_radius=3 if s < 0.85 else 4,
        mask_fraction_cap=0.14 + 0.06 * s,
    )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _rot_kernel(length: int, width: int, angle: float) -> np.ndarray:
    length = int(length)
    width = max(1, int(width))
    side = length + 2
    canvas = np.zeros((side, side), np.uint8)
    return cv2.ellipse(
        canvas, (side // 2, side // 2), (length // 2, max(1, width // 2)),
        float(angle), 0, 360, 1, -1,
    )


def directional_blackhat(gray: np.ndarray, lengths=(17, 29, 43), width=3, step=20) -> np.ndarray:
    resp = np.zeros_like(gray)
    for length in lengths:
        for angle in range(0, 180, step):
            kernel = _rot_kernel(length, width, angle)
            if kernel.sum() == 0:
                continue
            resp = np.maximum(resp, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel))
    return resp


def isotropic_blackhat(gray: np.ndarray, sizes=(3, 5, 7)) -> np.ndarray:
    resp = np.zeros_like(gray)
    for size in sizes:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        resp = np.maximum(resp, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel))
    return resp


def _keep_elongated(binary: np.ndarray, min_length: int, min_aspect: float) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    out = np.zeros(binary.shape, np.uint8)
    for index in range(1, count):
        _x, _y, width, height, area = stats[index]
        long_side = max(width, height)
        short_side = max(1, min(width, height))
        aspect = long_side / short_side
        if area < 12:
            continue
        keep = False
        if long_side >= min_length and aspect >= min_aspect:
            keep = True
        elif long_side >= 36 and aspect >= 1.7 and area >= 40:
            keep = True
        elif long_side >= 70 and area >= 120:
            component = (labels == index).astype(np.uint8)
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if contours:
                peri = cv2.arcLength(contours[0], True)
                circularity = 4 * np.pi * area / max(peri * peri, 1)
                keep = circularity < 0.4
        if keep:
            out[labels == index] = 255
    return out


def structure_protect(image: np.ndarray, params: CleanParams) -> Tuple[np.ndarray, Dict]:
    """Elongated ink/paint strokes + compact chromatic ornaments. Never filled."""
    gray = _to_gray(image)
    blackhat = np.maximum(isotropic_blackhat(gray), directional_blackhat(gray))
    threshold = max(10.0, float(np.percentile(blackhat, params.stroke_percentile)))
    candidates = (blackhat >= threshold).astype(np.uint8)
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    strokes = _keep_elongated(candidates, params.stroke_min_length, params.stroke_min_aspect)

    # Short facial hairlines (lids, mouth slit) can miss the elongated test.
    # Keep only tight black-hat responses that are still line-like, never compact pits.
    tight = (blackhat >= max(threshold, float(np.percentile(blackhat, 97.5)))).astype(np.uint8)
    tight = cv2.morphologyEx(tight, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    tight = _keep_elongated(tight, max(10, params.stroke_min_length // 2), 1.8)
    strokes = cv2.bitwise_or(strokes, tight)

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    chroma = np.sqrt(
        (lab[:, :, 1].astype(np.int16) - 128).astype(np.float32) ** 2
        + (lab[:, :, 2].astype(np.int16) - 128).astype(np.float32) ** 2
    )
    hue, sat = hsv[:, :, 0], hsv[:, :, 1]
    greenish = (hue >= 35) & (hue <= 100)
    ornament_bin = ((sat >= params.ornament_min_sat) & (chroma >= params.ornament_min_chroma) & greenish).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ornament_bin, 8)
    ornaments = np.zeros(gray.shape, np.uint8)
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if 8 <= area <= params.ornament_max_area:
            ornaments[labels == index] = 255

    protect = cv2.bitwise_or(strokes, ornaments)
    if params.protect_dilate > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.protect_dilate, params.protect_dilate))
        protect = cv2.dilate(protect, kernel)
    meta = {
        "stroke_threshold": threshold,
        "stroke_fraction": float((strokes > 0).mean()),
        "ornament_fraction": float((ornaments > 0).mean()),
        "protect_fraction": float((protect > 0).mean()),
    }
    return protect, {"strokes": strokes, "ornaments": ornaments, **meta}


def zone_maps(image: np.ndarray, protect: np.ndarray, params: CleanParams) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Return (field, flesh, decorated) boolean maps. Zones are disjoint.

    Edge energy is measured on a median-smoothed gray so dense pits do not
    push a weathered halo or face into the decorated/figure class.
    """
    gray = _to_gray(image)
    density = cv2.blur((protect > 0).astype(np.float32), (params.density_window, params.density_window))
    smooth = cv2.medianBlur(gray, 15)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.boxFilter(np.sqrt(grad_x * grad_x + grad_y * grad_y), -1, (params.edge_window, params.edge_window))
    figure = (density >= params.density_threshold) | (edge >= params.edge_threshold)
    field = ~figure

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    a = lab[:, :, 1].astype(np.int16) - 128
    b = lab[:, :, 2].astype(np.int16) - 128
    chroma = np.sqrt(a.astype(np.float32) ** 2 + b.astype(np.float32) ** 2)
    # Warm beige / pink: reddish and yellowish in Lab, not muted green grounds.
    warm = (a >= 2) & (b >= 2) & (L >= 70) & (L <= 210) & (chroma >= 4.0) & (chroma <= 50.0)
    # Flesh is the warm neighbourhood of a *cluster* of strokes (eyes, nose,
    # mouth, hairline). Closing the protect mask fills a face, but only
    # thickens a halo ring, so the beige plaster field stays field.
    cluster = cv2.morphologyEx(
        (protect > 0).astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
    )
    cluster = cv2.dilate(cluster, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    # Build the flesh region from warm pixels, then close/dilate so dark stains
    # that sit *inside* the face (and fail the warm test themselves) are included.
    core = warm & (cluster > 0)
    core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    flesh = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0
    flesh[protect > 0] = False
    decorated = figure & (~flesh)
    field = field & (~flesh)

    return field, flesh, decorated, {
        "figure_fraction": float(figure.mean()),
        "field_fraction": float(field.mean()),
        "flesh_fraction": float(flesh.mean()),
        "decorated_fraction": float(decorated.mean()),
    }


def _odd(value: int) -> int:
    value = int(value)
    return value if value % 2 == 1 else value + 1


def dark_residual(gray: np.ndarray, scales: Tuple[int, ...]) -> np.ndarray:
    """Dark-spot residual against a multi-scale median prior (clean local ground)."""
    g = gray.astype(np.float32)
    acc = None
    for scale in scales:
        prior = cv2.medianBlur(gray, _odd(scale)).astype(np.float32)
        residual = prior - g
        acc = residual if acc is None else np.maximum(acc, residual)
    return acc


def light_residual(gray: np.ndarray, scales: Tuple[int, ...]) -> np.ndarray:
    g = gray.astype(np.float32)
    acc = None
    for scale in scales:
        prior = cv2.medianBlur(gray, _odd(scale)).astype(np.float32)
        residual = g - prior
        acc = residual if acc is None else np.maximum(acc, residual)
    return acc


def _robust_threshold(values: np.ndarray, k: float, floor: float) -> float:
    if values.size == 0:
        return float(floor)
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return float(max(floor, med + k * 1.4826 * max(mad, 1.0)))


def _components(
    residual: np.ndarray,
    allow: np.ndarray,
    protect: np.ndarray,
    threshold: float,
    min_area: int,
    max_area: int,
    params: CleanParams,
    min_delta: float,
    min_circularity: float,
    peak_min: float = 0.0,
) -> Tuple[np.ndarray, int]:
    raw = (residual >= threshold).astype(np.uint8)
    raw[~allow] = 0
    raw[protect > 0] = 0
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    out = np.zeros(residual.shape, np.uint8)
    kept = 0
    height, width = residual.shape
    pad = 5
    for index in range(1, count):
        x, y, cw, ch, area = stats[index]
        if area < min_area or area > max_area:
            continue
        long_side = max(cw, ch)
        short_side = max(1, min(cw, ch))
        aspect = long_side / short_side
        if long_side > params.max_length:
            continue
        roi = labels[y:y + ch, x:x + cw] == index
        values = residual[y:y + ch, x:x + cw][roi]
        mean_res = float(values.mean())
        peak = float(values.max())
        if peak < peak_min:
            continue
        max_aspect = params.strong_aspect if mean_res >= threshold + 12 else params.max_aspect
        if aspect >= max_aspect:
            continue
        contours, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        peri = cv2.arcLength(contours[0], True)
        circularity = 4 * np.pi * area / max(peri * peri, 1)
        if circularity < min_circularity:
            continue
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(width, x + cw + pad), min(height, y + ch + pad)
        box = residual[y0:y1, x0:x1]
        roi_big = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        roi_big[y - y0:y - y0 + ch, x - x0:x - x0 + cw] = roi
        ring = box[~roi_big]
        if ring.size >= 8 and (mean_res - float(ring.mean())) < min_delta:
            continue
        out[y:y + ch, x:x + cw][roi] = 255
        kept += 1
    return out, kept


def detect_defect_mask(image: np.ndarray, strength: float = DEFAULT_FULL_CLEAN_STRENGTH,
                      params: Optional[CleanParams] = None) -> Dict:
    """Build a compact residual-based defect mask with structure protection."""
    params = params or params_for_strength(strength)
    gray = _to_gray(image)
    protect, protect_parts = structure_protect(image, params)
    field, flesh, decorated, zone_meta = zone_maps(image, protect, params)
    dark = dark_residual(gray, params.prior_scales)
    light = light_residual(gray, params.prior_scales)
    union = np.zeros(gray.shape, np.uint8)
    parts: List[Dict] = []

    def add(mask: np.ndarray, kept: int, tag: str, threshold: float, dilate: int) -> None:
        if dilate > 0 and kept:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
            mask = cv2.dilate(mask, kernel)
            mask[protect > 0] = 0
        parts.append({
            "tag": tag, "kept": kept,
            "pixels": int((mask > 0).sum()),
            "threshold": float(threshold),
        })
        nonlocal union
        union = cv2.bitwise_or(union, mask)

    field_allow = field & (protect == 0)
    flesh_allow = flesh & (protect == 0)
    figure_allow = decorated & (protect == 0)

    field_values = dark[field_allow]
    field_thr = _robust_threshold(field_values, params.field_k, params.field_floor)
    mask, kept = _components(
        dark, field, protect, field_thr, params.min_area_small, params.max_area_field,
        params, params.min_delta_field, params.min_circularity,
    )
    add(mask, kept, "field_dark", field_thr, params.dilate_field)

    mid_thr = _robust_threshold(field_values, params.midtone_k, params.midtone_floor)
    if mid_thr < field_thr:
        mask, kept = _components(
            dark, field, protect, mid_thr, params.min_area_small, params.max_area_midtone,
            params, params.min_delta_midtone, params.midtone_min_circularity,
            peak_min=params.midtone_peak,
        )
        add(mask, kept, "field_midtone", mid_thr, max(2, params.dilate_field - 1))

    # Thresholds from the warmer, cleaner flesh pixels, not from the stains.
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    a = lab[:, :, 1].astype(np.int16) - 128
    b = lab[:, :, 2].astype(np.int16) - 128
    warm_core = flesh_allow & (a >= 2) & (b >= 2) & (lab[:, :, 0] >= 80)
    flesh_values = dark[warm_core] if warm_core.any() else dark[flesh_allow]
    flesh_thr = min(_robust_threshold(flesh_values, params.flesh_k, params.flesh_floor), 18.0)
    mask, kept = _components(
        dark, flesh, protect, flesh_thr, params.min_area_small, params.max_area_flesh,
        params, params.min_delta_flesh, params.min_circularity,
    )
    add(mask, kept, "flesh_dark", flesh_thr, params.dilate_flesh)

    flesh_mid = min(_robust_threshold(flesh_values, params.midtone_k + 0.15, max(10.0, params.flesh_floor - 4.0)), 14.5)
    if flesh_mid < flesh_thr:
        mask, kept = _components(
            dark, flesh, protect, flesh_mid, params.min_area_small, params.max_area_flesh,
            params, params.min_delta_flesh, params.midtone_min_circularity,
            peak_min=max(12.0, params.midtone_peak),
        )
        add(mask, kept, "flesh_midtone", flesh_mid, params.dilate_flesh)

    fig_values = dark[figure_allow]
    fig_thr = _robust_threshold(fig_values, params.figure_k, params.figure_floor)
    mask, kept = _components(
        dark, decorated, protect, fig_thr, params.min_area_small, params.max_area_figure,
        params, params.min_delta_figure, params.min_circularity,
    )
    add(mask, kept, "figure_dark", fig_thr, params.dilate_figure)

    light_floor = params.field_floor + params.light_floor_extra
    light_thr = _robust_threshold(light[field_allow], params.field_k + 0.2, light_floor)
    mask, kept = _components(
        light, field, protect, light_thr, max(8, params.min_area_small),
        min(params.max_area_midtone, 800), params, params.min_delta_field + 1.0,
        params.midtone_min_circularity,
    )
    add(mask, kept, "field_light", light_thr, 2)

    union[protect > 0] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats((union > 0).astype(np.uint8), 8)
    clean = np.zeros(gray.shape, np.uint8)
    kept_total = 0
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] > params.max_component_area:
            continue
        clean[labels == index] = 255
        kept_total += 1

    fraction = float((clean > 0).mean())
    if fraction > params.mask_fraction_cap:
        # Keep the strongest residuals only, to avoid one plaster-flattening blob.
        values = dark[clean > 0]
        if values.size:
            cut = float(np.percentile(values, 100.0 * (1.0 - params.mask_fraction_cap / max(fraction, 1e-6))))
            strong = (clean > 0) & (dark >= max(cut, field_thr))
            clean = np.where(strong, 255, 0).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats((clean > 0).astype(np.uint8), 8)
            trimmed = np.zeros(gray.shape, np.uint8)
            kept_total = 0
            for index in range(1, count):
                if stats[index, cv2.CC_STAT_AREA] > params.max_component_area:
                    continue
                trimmed[labels == index] = 255
                kept_total += 1
            clean = trimmed
            fraction = float((clean > 0).mean())

    pixels = int((clean > 0).sum())
    return {
        "mask": clean,
        "protect": protect,
        "strokes": protect_parts["strokes"],
        "ornaments": protect_parts["ornaments"],
        "field": (field.astype(np.uint8) * 255),
        "flesh": (flesh.astype(np.uint8) * 255),
        "decorated": (decorated.astype(np.uint8) * 255),
        "residual": dark,
        "params": asdict(params),
        "meta": {
            "method": "median_prior_residual + structure_protect + field/flesh/figure split",
            "component_count": kept_total,
            "pixels": pixels,
            "fraction": fraction,
            "percent": round(fraction * 100, 2),
            "protect": {k: protect_parts[k] for k in (
                "stroke_threshold", "stroke_fraction", "ornament_fraction", "protect_fraction")},
            "zones": zone_meta,
            "parts": parts,
            "notice": FULL_CLEAN_NOTE,
        },
    }


def _gblur(image: np.ndarray, sigma: float) -> np.ndarray:
    k = int(max(3, sigma * 6) // 2 * 2 + 1)
    return cv2.GaussianBlur(image, (k, k), sigma)


def _feather(mask: np.ndarray, px: float = 3.0) -> np.ndarray:
    dilated = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    dist = cv2.distanceTransform((dilated > 0).astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(dist / float(px), 0, 1)
    alpha = np.maximum(alpha, (mask > 0).astype(np.float32))
    return cv2.GaussianBlur(alpha, (0, 0), 0.7)


def _nearest_indices(safe: np.ndarray):
    try:
        from scipy.ndimage import distance_transform_edt
        _, (iy, ix) = distance_transform_edt(safe == 0, return_indices=True)
        return iy, ix
    except Exception:
        height, width = safe.shape
        inf = 1.0e9
        dist = np.full((height, width), inf, np.float32)
        iy = np.zeros((height, width), np.int32)
        ix = np.zeros((height, width), np.int32)
        ys, xs = np.where(safe > 0)
        if len(ys) == 0:
            return iy, ix
        iy[ys, xs], ix[ys, xs] = ys, xs
        dist[ys, xs] = 0
        neigh = [(-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414), (0, -1, 1.0),
                 (0, 1, 1.0), (1, -1, 1.414), (1, 0, 1.0), (1, 1, 1.414)]
        for _ in range(40):
            d0, iy0, ix0 = dist.copy(), iy.copy(), ix.copy()
            changed = False
            for dy, dx, cost in neigh:
                y0, y1 = max(0, dy), height + min(0, dy)
                x0, x1 = max(0, dx), width + min(0, dx)
                ys0, ys1 = max(0, -dy), height - max(0, dy)
                xs0, xs1 = max(0, -dx), width - max(0, dx)
                cand = d0[ys0:ys1, xs0:xs1] + cost
                sl = dist[y0:y1, x0:x1]
                better = cand < sl
                if not better.any():
                    continue
                changed = True
                sl[better] = cand[better]
                iy[y0:y1, x0:x1][better] = iy0[ys0:ys1, xs0:xs1][better]
                ix[y0:y1, x0:x1][better] = ix0[ys0:ys1, xs0:xs1][better]
            if not changed:
                break
        return iy, ix


def _inpaint_ns(image: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    repaired = cv2.inpaint(bgr, (mask > 0).astype(np.uint8), int(radius), cv2.INPAINT_NS)
    return cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)


def repair_structure_preserving(
    original: np.ndarray,
    mask: np.ndarray,
    protect: np.ndarray,
    radius: int = 3,
    sigma: float = 1.1,
    jitter: int = 3,
) -> np.ndarray:
    """Navier–Stokes fill + nearest unmasked grain; lock protected line work."""
    if not np.any(mask > 0):
        return original.copy()
    height, width = mask.shape
    work = mask.copy()
    work[protect > 0] = 0
    if not np.any(work > 0):
        return original.copy()
    filled = _inpaint_ns(original, work, radius)
    src = original.astype(np.float32)
    src_hf = src - _gblur(src, sigma)
    safe = ((work == 0) & (protect == 0)).astype(np.uint8)
    safe = cv2.erode(safe, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if int(safe.sum()) < 1000:
        safe = (work == 0).astype(np.uint8)
        safe = cv2.erode(safe, np.ones((3, 3), np.uint8))
    iy, ix = _nearest_indices(safe)
    rng = np.random.default_rng(0)
    sel = work > 0
    ys, xs = np.where(sel)
    jy = np.clip(iy[sel] + rng.integers(-jitter, jitter + 1, size=ys.shape), 0, height - 1)
    jx = np.clip(ix[sel] + rng.integers(-jitter, jitter + 1, size=xs.shape), 0, width - 1)
    ok = safe[jy, jx] > 0
    iy2, ix2 = iy.copy(), ix.copy()
    iy2[ys[ok], xs[ok]] = jy[ok]
    ix2[ys[ok], xs[ok]] = jx[ok]
    textured = np.clip(_gblur(filled.astype(np.float32), sigma) + src_hf[iy2, ix2], 0, 255)
    # Lock chroma to the local ground prior so a fill cannot bleed green/yellow.
    lab_src = cv2.cvtColor(original, cv2.COLOR_RGB2LAB)
    lab_tex = cv2.cvtColor(np.clip(textured, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    a_prior = cv2.medianBlur(lab_src[:, :, 1], 21)
    b_prior = cv2.medianBlur(lab_src[:, :, 2], 21)
    lab_tex[:, :, 1] = a_prior
    lab_tex[:, :, 2] = b_prior
    textured = cv2.cvtColor(lab_tex, cv2.COLOR_LAB2RGB).astype(np.float32)
    alpha = _feather(work, 3)[:, :, None]
    out = original.astype(np.float32) * (1 - alpha) + textured * alpha
    # Hard lock: protected strokes and high-gradient structure stay original.
    out[protect > 0] = original[protect > 0]
    gray = _to_gray(original)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    hard = np.sqrt(grad_x * grad_x + grad_y * grad_y) >= 48.0
    out[hard] = original[hard]
    return np.clip(out, 0, 255).astype(np.uint8)


def cleanup_defects(image: np.ndarray, strength: float = DEFAULT_FULL_CLEAN_STRENGTH,
                    params: Optional[CleanParams] = None) -> Tuple[np.ndarray, Dict]:
    """Run residual detection and structure-preserving inpainting.

    ``strength`` 0 leaves the photograph unchanged. The default is a stronger
    cleanup than the conservative micro-defect pass, still locking line work
    and facial features. Returns (cleaned_rgb, metadata).
    """
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("整图去缺损需要 RGB 图像。")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 0:
        h, w = rgb.shape[:2]
        empty = np.zeros((h, w), np.uint8)
        return rgb.copy(), {
            "strength": 0.0,
            "note": FULL_CLEAN_NOTE,
            "percent": 0.0,
            "passes": 0,
            "component_count": 0,
            "mask": empty,
            "protect": empty,
        }
    params = params or params_for_strength(strength)
    work = rgb.copy()
    # Protect from the original so later passes cannot nibble line work.
    protect, _ = structure_protect(rgb, params)
    union = np.zeros(rgb.shape[:2], np.uint8)
    pass_meta: List[Dict] = []
    for index in range(params.passes):
        detected = detect_defect_mask(work, strength=strength, params=params)
        mask = detected["mask"].copy()
        mask[protect > 0] = 0
        mask[union > 0] = 0
        if not np.any(mask > 0):
            break
        work = repair_structure_preserving(
            work, mask, protect,
            radius=params.inpaint_radius,
            sigma=params.grain_sigma,
            jitter=params.grain_jitter,
        )
        union = cv2.bitwise_or(union, mask)
        pass_meta.append({
            "pass": index + 1,
            "percent": detected["meta"]["percent"],
            "components": detected["meta"]["component_count"],
            "parts": detected["meta"]["parts"],
        })
    work[protect > 0] = rgb[protect > 0]
    fraction = float((union > 0).mean())
    meta = {
        "strength": strength,
        "note": FULL_CLEAN_NOTE,
        "method": "median_prior_residual + NS inpaint + grain + line lock",
        "percent": round(fraction * 100, 2),
        "fraction": fraction,
        "component_count": int(cv2.connectedComponents((union > 0).astype(np.uint8), 8)[0] - 1),
        "passes": len(pass_meta),
        "pass_meta": pass_meta,
        "protect_fraction": float((protect > 0).mean()),
        "mask": union,
        "protect": protect,
        "params": asdict(params),
    }
    return work, meta


def overlay_mask(image: np.ndarray, mask: np.ndarray, color=(220, 30, 30), alpha=0.45) -> np.ndarray:
    out = image.astype(np.float32)
    tint = np.zeros_like(out)
    tint[:] = color
    layer = (mask > 0).astype(np.float32)[:, :, None]
    return np.clip(out * (1 - layer * alpha) + tint * (layer * alpha), 0, 255).astype(np.uint8)
