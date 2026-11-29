# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import hashlib

import cv2
import numpy as np
from PIL import Image

_THICK_CORE = 4.0
_CORE_REACH = 6


def load_rgb(path) -> np.ndarray:
    image = Image.open(path)
    if image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")
    elif image.mode == "L":
        image = image.convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def save_rgb(path, array: np.ndarray, quality: int = 95) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.asarray(array, dtype=np.uint8))
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(path, quality=quality, subsampling=0)
    else:
        image.save(path)
    return path


def decode_image(payload: bytes, mask: bool = False) -> Image.Image:
    from io import BytesIO
    image = Image.open(BytesIO(payload))
    return image.convert("L") if mask else image.convert("RGB")


def opencv_inpaint(original, mask, method="telea", radius=3):
    bgr = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    flags = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    repaired = cv2.inpaint(bgr, (mask > 0).astype(np.uint8), int(radius), flags)
    return cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)


def color_match(original, mask, strength: float = 1.0):
    """Shift selected pixels toward the mean tone of a surrounding ring."""
    mask = (mask > 0).astype(np.uint8)
    if not mask.any():
        return original.copy()
    ring = (cv2.dilate(mask, np.ones((21, 21), np.uint8)) > 0) & (mask == 0)
    if not ring.any():
        return original.copy()
    correction = original[ring].mean(axis=0) - original[mask > 0].mean(axis=0)
    output = original.astype(np.float32)
    output[mask > 0] = np.clip(output[mask > 0] + correction * float(strength), 0, 255)
    return output.astype(np.uint8)


def blend_alpha(mask):
    active = np.asarray(mask) > 0
    alpha = np.zeros(active.shape, np.float32)
    if not active.any():
        return alpha
    distance = cv2.distanceTransform(active.astype(np.uint8), cv2.DIST_L2, 3)
    if float(distance[active].max()) < _THICK_CORE:
        alpha[active] = 1
        return alpha
    alpha[active] = 1
    zone = (distance >= _THICK_CORE).astype(np.uint8)
    limit = active.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(_CORE_REACH):
        zone = cv2.bitwise_and(cv2.dilate(zone, kernel), limit)
    thick = zone > 0
    alpha[thick] = np.clip((distance[thick] - 1.0) / 3.0, 0, 1)
    return alpha


def composite(original, prediction, mask):
    if original.shape != prediction.shape or mask.shape != original.shape[:2]:
        raise ValueError("图像与掩膜尺寸不一致。")
    active = np.asarray(mask) > 0
    if not active.any() or np.array_equal(original, prediction):
        return original.copy()
    output = original.copy()
    alpha = blend_alpha(mask)[..., None]
    blended = original.astype(np.float32) * (1 - alpha) + np.asarray(prediction, dtype=np.float32) * alpha
    output[active] = np.clip(blended[active], 0, 255).astype(np.uint8)
    return output


def make_difference(original, output):
    delta = np.abs(original.astype(np.int16) - output.astype(np.int16)).max(axis=2)
    diff = np.zeros_like(original)
    diff[..., 0] = np.clip(delta * 4, 0, 255)
    diff[..., 1] = np.clip(delta, 0, 100)
    return diff


def evaluate(original, output, mask):
    edited = np.asarray(mask) > 0
    delta = np.abs(original.astype(np.int16) - output.astype(np.int16))
    outside = delta[~edited]
    ring = cv2.dilate((edited.astype(np.uint8)), np.ones((3, 3), np.uint8)) > 0
    ring &= ~edited
    inside_boundary = edited & (cv2.erode(edited.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    if ring.any() and inside_boundary.any():
        seam = float(np.linalg.norm(output[inside_boundary].mean(0) - output[ring].mean(0)))
    else:
        seam = 0.0
    changed = np.any(delta > 0, axis=2)
    return {
        "outside_max_difference": int(outside.max()) if outside.size else 0,
        "outside_unchanged": bool(not outside.size or outside.max() == 0),
        "masked_fraction": round(float(edited.mean()), 6),
        "changed_pixels": int(changed.sum()),
        "boundary_color_gap": round(seam, 3),
        "note": "边界色差仅作启发式参考，不代表历史真实性。",
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def downscale_preview(image: np.ndarray, max_side: int = 1024) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1:
        return image.copy(), 1.0
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    preview = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))
    return preview, scale
