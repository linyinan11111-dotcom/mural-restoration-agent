# -*- coding: utf-8 -*-
"""Synthetic mural degradations for training (pits, cracks, holes, stains, weathering).

Used only on public mural images exported under training/data. The sitting-Buddha
validation photo is never a training source.
"""
from __future__ import annotations

import cv2
import numpy as np

from shibi2.legend import KEY_TO_ID


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def _soft_blob(h, w, rng, scale=0.35):
    mask = np.zeros((h, w), np.uint8)
    n = int(rng.integers(1, 5))
    for _ in range(n):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        ax = int(rng.integers(max(8, int(w * 0.03)), max(9, int(w * scale))))
        ay = int(rng.integers(max(8, int(h * 0.03)), max(9, int(h * scale))))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 255, -1)
    if rng.random() < 0.6:
        k = int(rng.choice([5, 7, 11, 15]))
        mask = cv2.GaussianBlur(mask, (k, k), 0)
        mask = (mask > int(rng.integers(40, 120))).astype(np.uint8) * 255
    return mask


def mask_pits(h, w, rng, density=None):
    rng = _rng(rng)
    mask = np.zeros((h, w), np.uint8)
    n_clusters = int(rng.integers(2, 8))
    density = density if density is not None else rng.uniform(0.004, 0.03)
    n = max(20, int(h * w * density))
    for _ in range(n_clusters):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        spread = int(rng.integers(20, max(21, min(h, w) // 3)))
        count = max(8, n // n_clusters)
        xs = np.clip(cx + rng.integers(-spread, spread, size=count), 0, w - 1)
        ys = np.clip(cy + rng.integers(-spread, spread, size=count), 0, h - 1)
        for x, y in zip(xs, ys):
            r = int(rng.integers(1, 4))
            cv2.circle(mask, (int(x), int(y)), r, 255, -1)
    return mask


def mask_cracks(h, w, rng):
    rng = _rng(rng)
    mask = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(1, 5))):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        length = int(rng.integers(30, max(31, min(h, w) // 2)))
        angle = rng.uniform(0, 2 * np.pi)
        for _step in range(length):
            angle += rng.uniform(-0.35, 0.35)
            x = int(np.clip(x + np.cos(angle) * 2, 0, w - 1))
            y = int(np.clip(y + np.sin(angle) * 2, 0, h - 1))
            mask[y, x] = 255
            if rng.random() < 0.08:
                # short branch
                bx, by, ba = x, y, angle + rng.choice([-0.8, 0.8])
                for _b in range(int(rng.integers(8, 24))):
                    ba += rng.uniform(-0.2, 0.2)
                    bx = int(np.clip(bx + np.cos(ba) * 2, 0, w - 1))
                    by = int(np.clip(by + np.sin(ba) * 2, 0, h - 1))
                    mask[by, bx] = 255
    k = int(rng.choice([1, 1, 2]))
    if k > 1:
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    return mask


def mask_holes(h, w, rng, max_scale=0.28):
    return _soft_blob(h, w, _rng(rng), scale=max_scale)


def apply_pits(image, mask, rng):
    rng = _rng(rng)
    out = image.astype(np.float32)
    darken = rng.uniform(0.25, 0.55)
    noise = rng.normal(0, 6, size=out.shape).astype(np.float32)
    region = mask > 0
    out[region] = out[region] * darken + rng.uniform(4, 18) + noise[region]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_cracks(image, mask, rng):
    rng = _rng(rng)
    out = image.astype(np.float32)
    out[mask > 0] = out[mask > 0] * rng.uniform(0.15, 0.4) + rng.uniform(0, 12)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_paint_loss(image, mask, rng):
    rng = _rng(rng)
    out = image.astype(np.float32)
    # Underlayer: grey-brown, slightly noisy, less chroma.
    under = np.array([rng.uniform(90, 140), rng.uniform(80, 125), rng.uniform(60, 110)], np.float32)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    if alpha.shape[2] if False else True:
        if mask.dtype != np.uint8:
            alpha = (mask > 0).astype(np.float32)[..., None]
        # soften the hole edge
        soft = cv2.GaussianBlur(mask, (7, 7), 0).astype(np.float32) / 255.0
        alpha = soft[..., None]
    grain = rng.normal(0, 5, size=out.shape).astype(np.float32)
    under_img = under + grain
    out = out * (1 - alpha) + under_img * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_plaster_loss(image, mask, rng):
    rng = _rng(rng)
    out = image.astype(np.float32)
    under = np.array([rng.uniform(170, 220), rng.uniform(165, 215), rng.uniform(150, 200)], np.float32)
    soft = cv2.GaussianBlur(mask, (9, 9), 0).astype(np.float32) / 255.0
    grain = rng.normal(0, 4, size=out.shape).astype(np.float32)
    out = out * (1 - soft[..., None]) + (under + grain) * soft[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_stain(image, mask, rng):
    """Mid-tone chromatic blotch: keep some texture, shift colour."""
    rng = _rng(rng)
    out = image.astype(np.float32)
    soft = cv2.GaussianBlur(mask, (15, 15), 0).astype(np.float32) / 255.0
    shift = rng.uniform(-28, 28, size=3).astype(np.float32)
    # Slight darken or yellow/brown bias common on murals.
    if rng.random() < 0.6:
        shift += np.array([rng.uniform(-10, 8), rng.uniform(-8, 6), rng.uniform(-22, -4)], np.float32)
    stain = np.clip(out + shift, 0, 255)
    # Desaturate a little.
    gray = stain.mean(axis=2, keepdims=True)
    stain = stain * 0.7 + gray * 0.3
    alpha = (soft * rng.uniform(0.35, 0.75))[..., None]
    out = out * (1 - alpha) + stain * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_weathering(image, mask, rng):
    """Soft low-frequency mottling — often mistaken for paint loss."""
    rng = _rng(rng)
    out = image.astype(np.float32)
    h, w = mask.shape
    # Low-frequency noise field
    small = cv2.resize(rng.normal(0, 1, (max(8, h // 16), max(8, w // 16))).astype(np.float32), (w, h))
    field = cv2.GaussianBlur(small, (0, 0), sigmaX=rng.uniform(3, 8))
    field = (field - field.min()) / max(1e-6, float(field.max() - field.min()))
    soft = cv2.GaussianBlur(mask, (21, 21), 0).astype(np.float32) / 255.0
    strength = rng.uniform(12, 32)
    # Mottled darken + slight chroma drop
    gray = out.mean(axis=2, keepdims=True)
    faded = out * 0.85 + gray * 0.15 - field[..., None] * strength
    alpha = (soft * rng.uniform(0.4, 0.85))[..., None]
    out = out * (1 - alpha) + faded * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


KIND_TO_ID = {
    "crack": KEY_TO_ID["crack"],
    "paint_loss": KEY_TO_ID["paint_loss"],
    "plaster_loss": KEY_TO_ID["plaster_loss"],
    "stain": KEY_TO_ID["stain"],
    "dense_pits": KEY_TO_ID["dense_pits"],
    "weathering": KEY_TO_ID["stain"],  # routing class; training can still tag via kind
}


def synthesize(image: np.ndarray, rng=None, kinds=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (degraded, binary_or_soft_mask, label_map).

    Multiple kinds may be composed on one crop. Label map uses the 2.0 legend.
    Weathering is written as stain in the legend so the refine net learns to
    send those regions to the gentler stain route.
    """
    rng = _rng(rng)
    h, w = image.shape[:2]
    dirty = image.copy()
    labels = np.zeros((h, w), np.uint8)
    if kinds is None:
        # Weighted mix; always at least one kind.
        pool = ["dense_pits", "dense_pits", "stain", "weathering", "paint_loss",
                "crack", "plaster_loss", "paint_loss"]
        n = int(rng.integers(1, 4))
        kinds = list(rng.choice(pool, size=n, replace=False))
    for kind in kinds:
        if kind == "dense_pits":
            mask = mask_pits(h, w, rng)
            dirty = apply_pits(dirty, mask, rng)
            labels[mask > 0] = KEY_TO_ID["dense_pits"]
        elif kind == "crack":
            mask = mask_cracks(h, w, rng)
            dirty = apply_cracks(dirty, mask, rng)
            labels[mask > 0] = KEY_TO_ID["crack"]
        elif kind == "paint_loss":
            mask = mask_holes(h, w, rng, max_scale=0.22)
            dirty = apply_paint_loss(dirty, mask, rng)
            labels[mask > 0] = KEY_TO_ID["paint_loss"]
        elif kind == "plaster_loss":
            mask = mask_holes(h, w, rng, max_scale=0.18)
            dirty = apply_plaster_loss(dirty, mask, rng)
            labels[mask > 0] = KEY_TO_ID["plaster_loss"]
        elif kind == "stain":
            mask = mask_holes(h, w, rng, max_scale=0.40)
            dirty = apply_stain(dirty, mask, rng)
            labels[mask > 0] = KEY_TO_ID["stain"]
        elif kind == "weathering":
            mask = mask_holes(h, w, rng, max_scale=0.45)
            dirty = apply_weathering(dirty, mask, rng)
            labels[mask > 0] = KEY_TO_ID["stain"]
    union = (labels > 0).astype(np.uint8) * 255
    return dirty, union, labels
