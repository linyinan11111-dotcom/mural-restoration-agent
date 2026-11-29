# -*- coding: utf-8 -*-
"""Whole-image Lab vibrance, copied from the official uncommitted colour-enhance path.

This is a digital photograph adjustment, not historical colour restoration.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULT_COLOR_ENHANCE_STRENGTH = 0.35
COLOR_ENHANCE_NOTE = "对照片做数字色彩增强，不是历史色彩还原。"
_CHROMA_REF = 64.0
_CHROMA_CAP = 90.0
_SHOULDER = 0.85 * _CHROMA_CAP
_GAIN = 1.15
_GAMUT_TOL = 0.8


def enhance_color(image, strength=DEFAULT_COLOR_ENHANCE_STRENGTH):
    strength = float(np.clip(strength, 0.0, 1.0))
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("色彩增强需要 RGB 图像。")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if strength <= 0:
        return rgb.copy()

    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.sqrt(a * a + b * b)
    chroma_norm = np.clip(chroma / _CHROMA_REF, 0.0, 1.0)
    vibrance = (1.0 - chroma_norm) ** 1.6
    highlight = np.clip((L - 90.0) / 10.0, 0.0, 1.0)
    shadow = np.clip((7.0 - L) / 7.0, 0.0, 1.0)
    protect = 1.0 - np.maximum(highlight, shadow)
    noise_protect = np.clip(chroma / 2.5, 0.0, 1.0)
    gain = 1.0 + strength * _GAIN * vibrance * protect * noise_protect
    a2, b2 = _soft_clip_chroma(a * gain, b * gain)
    out = np.stack([L, a2, b2], axis=-1).astype(np.float32)
    rgb_f = cv2.cvtColor(out, cv2.COLOR_Lab2RGB)
    if np.any(rgb_f <= 0.0) or np.any(rgb_f >= 1.0):
        a2, b2 = _fit_rgb_gamut(L, a, b, a2, b2)
        out = np.stack([L, a2, b2], axis=-1).astype(np.float32)
        rgb_f = cv2.cvtColor(out, cv2.COLOR_Lab2RGB)
    rgb_f = np.clip(rgb_f, 0.0, 1.0)
    return np.rint(rgb_f * 255.0).astype(np.uint8)


def _soft_clip_chroma(a, b):
    chroma = np.sqrt(a * a + b * b)
    scale = np.ones_like(chroma)
    need = chroma > _SHOULDER
    if np.any(need):
        excess = chroma[need] - _SHOULDER
        limited = _SHOULDER + (_CHROMA_CAP - _SHOULDER) * np.tanh(
            excess / (_CHROMA_CAP - _SHOULDER)
        )
        scale[need] = limited / chroma[need]
    return a * scale, b * scale


def _lab_roundtrip_error(L, a, b):
    lab = np.stack([L, a, b], axis=-1).astype(np.float32)
    rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0.0, 1.0)
    back = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    return np.max(np.abs(back - lab), axis=-1)


def _fit_rgb_gamut(L, a, b, a2, b2, steps=8):
    if not np.any(_lab_roundtrip_error(L, a2, b2) > _GAMUT_TOL):
        return a2, b2
    lo = np.zeros(L.shape, np.float32)
    hi = np.ones(L.shape, np.float32)
    for _ in range(steps):
        mid = (lo + hi) * 0.5
        trial_a = a + (a2 - a) * mid
        trial_b = b + (b2 - b) * mid
        ok = _lab_roundtrip_error(L, trial_a, trial_b) <= _GAMUT_TOL
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return a + (a2 - a) * lo, b + (b2 - b) * lo


def local_color_advice(image: np.ndarray) -> dict:
    """Heuristic advice used when no vision API is available."""
    rgb = np.asarray(image, dtype=np.uint8)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    mean_chroma = float(np.median(chroma))
    mean_L = float(np.median(lab[..., 0]))
    if mean_chroma < 18:
        strength = 0.42
        note = "画面整体彩度偏低，建议中等偏强的 Lab vibrance（约 0.40），只提彩度、不改明度。"
    elif mean_chroma < 28:
        strength = 0.35
        note = "画面彩度中等偏低，建议默认强度 0.35 的 Lab vibrance。"
    elif mean_chroma < 40:
        strength = 0.28
        note = "画面已有一定矿物色，建议较弱的 0.28 增强，避免纹饰过艳。"
    else:
        strength = 0.18
        note = "彩度已经较高，只建议轻微增强（约 0.18）。"
    if mean_L < 40:
        note += " 画面偏暗，增强时会保护高光和暗部，不提亮度。"
    return {
        "strength": round(strength, 2),
        "method": "lab_vibrance",
        "note": note,
        "source": "local",
        "mean_chroma": round(mean_chroma, 2),
        "mean_lightness": round(mean_L, 2),
        "disclaimer": COLOR_ENHANCE_NOTE,
    }
