# -*- coding: utf-8 -*-
"""Hard protection for ink lines and facial structure.

The earlier structure_protect already skips ornaments and elongated strokes,
but faint facial contours can still be pulled into a Telea/mural fill.
This tightens that lock: dilate strokes in flesh zones and keep smoothed
line-like edges on the face. Protected pixels are always copied back from
the pre-repair image.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import full_clean


def hard_protect(image: np.ndarray, strength: float = 0.70) -> tuple[np.ndarray, dict]:
    params = full_clean.params_for_strength(strength)
    protect, parts = full_clean.structure_protect(image, params)
    _field, flesh, _decorated, zone_meta = full_clean.zone_maps(image, protect, params)
    strokes = parts.get("strokes", np.zeros(protect.shape, np.uint8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    face_lines = cv2.dilate(strokes, kernel)
    face_lines[flesh == 0] = 0

    gray = full_clean._to_gray(image)
    smooth = cv2.medianBlur(gray, 5)
    edges = cv2.Canny(smooth, 50, 140)
    edges = full_clean._keep_elongated(edges, min_length=12, min_aspect=2.2)
    edges[flesh == 0] = 0
    # Drop edge pixels that look like compact pit rims (high circularity, tiny).
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    out = protect.copy()
    out = cv2.bitwise_or(out, face_lines)
    out = cv2.bitwise_or(out, edges)
    meta = {
        "protect_fraction": float((out > 0).mean()),
        "base_protect_fraction": float((protect > 0).mean()),
        "flesh_fraction": float(flesh.mean()) if hasattr(flesh, "mean") else zone_meta.get("flesh_fraction"),
        "face_line_pixels": int((face_lines > 0).sum()),
        "face_edge_pixels": int((edges > 0).sum()),
    }
    return out, meta
