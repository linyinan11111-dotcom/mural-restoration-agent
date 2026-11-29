# -*- coding: utf-8 -*-
"""Refine a local multi-valued damage map with a trained mural classifier.

The net is conservative: it mainly re-labels mid-tone weathering that the
residual rules called paint_loss into stain (gentler routing), and can add
stain pixels the local detector missed. It does not wipe cracks or pits,
and never writes into the protect mask.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from . import full_clean
from .config import ROOT, Settings
from .legend import KEY_TO_ID, class_stats
from .nets import DamageRefineNet


DEFAULT_WEIGHT = ROOT / "models" / "damage_refine.pt"
# Soft weathering is an internal training label; at merge time it becomes stain.
INTERNAL_WEATHERING = 8


class DamageRefineBackend:
    def __init__(self, settings: Settings | None = None, weight: Path | None = None):
        self.settings = settings or Settings.from_env()
        self.weight = Path(weight) if weight else DEFAULT_WEIGHT
        self.lock = Lock()
        self.model = None
        self.device = None
        self.meta = {}

    def available(self) -> bool:
        return self.weight.is_file()

    def info(self) -> dict:
        return {
            "available": self.available(),
            "loaded": self.model is not None,
            "weight": str(self.weight),
            "meta": {k: self.meta.get(k) for k in ("step", "val_miou", "base") if k in self.meta},
        }

    def _pick_device(self):
        import torch
        requested = self.settings.device
        cuda_usable = requested != "cpu" and torch.cuda.is_available()
        if cuda_usable:
            major, minor = torch.cuda.get_device_capability(0)
            architectures = torch.cuda.get_arch_list()
            cuda_usable = f"sm_{major}{minor}" in architectures
        return torch.device("cuda" if requested != "cpu" and cuda_usable else "cpu")

    def load(self):
        if self.model is not None:
            return
        if not self.available():
            raise RuntimeError("未找到缺损分类微调权重（models/damage_refine.pt）。")
        import torch
        self.device = self._pick_device()
        ckpt = torch.load(self.weight, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
            state = ckpt["state_dict"]
            base = int(self.meta.get("base") or 32)
            n_classes = int(self.meta.get("n_classes") or 8)
        else:
            state, base, n_classes = ckpt, 32, 8
        model = DamageRefineNet(base=base, n_classes=n_classes)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()

    def predict_logits(self, image: np.ndarray) -> np.ndarray:
        import torch
        gray = full_clean._to_gray(image)
        residual = full_clean.dark_residual(gray, (15, 31, 61))
        residual = residual / 32.0
        h, w = image.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        img = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else image
        res = np.pad(residual, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else residual
        with self.lock:
            self.load()
            tensor = torch.from_numpy(img.transpose(2, 0, 1)).float()[None].to(self.device) / 255.0
            res_t = torch.from_numpy(res.astype(np.float32))[None, None].to(self.device)
            with torch.inference_mode():
                logits = self.model(tensor, res_t)
            logits = logits[0, :, :h, :w].detach().float().cpu().numpy()
        return logits

    def refine(self, image: np.ndarray, labels: np.ndarray, protect: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        if not self.available():
            return labels, {"used": False, "reason": "no_weight"}
        import torch
        logits = self.predict_logits(image)
        prob = _softmax(logits)
        pred = prob.argmax(axis=0).astype(np.uint8)
        conf = prob.max(axis=0)
        # Map any internal weathering id (>=8) to stain.
        pred[pred >= 8] = KEY_TO_ID["stain"]
        out = labels.copy()
        if protect is None:
            protect, _ = full_clean.structure_protect(image, full_clean.params_for_strength(0.70))
        locked = protect > 0
        pred[locked] = 0

        paint = labels == KEY_TO_ID["paint_loss"]
        other = labels == KEY_TO_ID["other"]
        flaking = labels == KEY_TO_ID["flaking"]
        none = labels == 0
        want_stain = pred == KEY_TO_ID["stain"]
        # Reclassify soft weathering / mid-tone blotches that were called paint loss.
        reclass = (paint | other | flaking) & want_stain & (conf >= 0.45) & (~locked)
        out[reclass] = KEY_TO_ID["stain"]
        # Add missed mid-tone stains, but only on residual-ish pixels, not the whole mural.
        gray = full_clean._to_gray(image)
        residual = full_clean.dark_residual(gray, (15, 31, 61))
        add = none & want_stain & (conf >= 0.60) & (residual >= 5.0) & (~locked)
        # Keep added stains compact: drop huge connected components (likely over-call).
        add_u8 = add.astype(np.uint8)
        count, cc, stats, _ = cv2.connectedComponentsWithStats(add_u8, 8)
        keep = np.zeros_like(add_u8)
        added_px = 0
        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if 20 <= area <= 8000:
                keep[cc == i] = 1
                added_px += area
        out[keep > 0] = KEY_TO_ID["stain"]
        meta = {
            "used": True,
            "reclass_to_stain": int(reclass.sum()),
            "added_stain": int(added_px),
            "stats_before": class_stats(labels),
            "stats_after": class_stats(out),
            "weight": str(self.weight),
        }
        return out, meta


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - logits.max(axis=0, keepdims=True)
    e = np.exp(x)
    return e / np.clip(e.sum(axis=0, keepdims=True), 1e-8, None)
