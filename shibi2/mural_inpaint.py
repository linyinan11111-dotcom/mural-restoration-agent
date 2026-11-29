# -*- coding: utf-8 -*-
"""Inference wrapper for the 2.0 mural texture network.

Weights live under the 2.0 models/ folder. Official LaMa / SD weights are
never overwritten. The network is a texture refiner: a Telea or colour-match
guidance fill is computed first, then the net tries to put mural grain back
inside the mask only.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from .config import ROOT, Settings
from .imaging import color_match, composite, opencv_inpaint
from .nets import MuralInpaintNet


DEFAULT_WEIGHT = ROOT / "models" / "mural_inpaint.pt"


class MuralInpaintBackend:
    def __init__(self, settings: Settings | None = None, weight: Path | None = None):
        self.settings = settings or Settings.from_env()
        self.weight = Path(weight) if weight else Path(getattr(self.settings, "mural_inpaint_weight", DEFAULT_WEIGHT))
        if not self.weight.is_file():
            # Settings property may be defined later; fall back to default.
            self.weight = DEFAULT_WEIGHT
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
            "device": str(self.device) if self.device else self.settings.device,
            "weight": str(self.weight),
            "meta": {k: self.meta.get(k) for k in ("step", "val_psnr", "val_l1", "base") if k in self.meta},
        }

    def unload(self):
        with self.lock:
            self.model = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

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
            raise RuntimeError("未找到壁画纹理网络权重（models/mural_inpaint.pt）。")
        import torch
        self.device = self._pick_device()
        ckpt = torch.load(self.weight, map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            self.meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
            state = ckpt["state_dict"]
            base = int(self.meta.get("base") or 48)
        else:
            state = ckpt
            base = 48
        model = MuralInpaintNet(base=base)
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()

    def _run_tile(self, guide: np.ndarray, mask: np.ndarray) -> np.ndarray:
        import torch
        h, w = guide.shape[:2]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        if ph or pw:
            guide_p = np.pad(guide, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            mask_p = np.pad(mask, ((0, ph), (0, pw)), mode="constant")
        else:
            guide_p, mask_p = guide, mask
        tensor = torch.from_numpy(guide_p.transpose(2, 0, 1)).float()[None].to(self.device) / 255.0
        mask_t = torch.from_numpy((mask_p > 0).astype(np.float32))[None, None].to(self.device)
        with torch.inference_mode():
            pred = self.model(tensor, mask_t)
        out = pred[0].detach().float().cpu().numpy().transpose(1, 2, 0)[:h, :w]
        return np.clip(out * 255, 0, 255).astype(np.uint8)

    def predict(self, image: np.ndarray, mask: np.ndarray, guidance: str = "telea") -> np.ndarray:
        """Fill mask with a guidance method, refine texture, composite back."""
        binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
        if not binary.any():
            return image.copy()
        if guidance == "color":
            guide = color_match(image, binary, strength=1.0)
        elif guidance == "none":
            guide = image.copy()
        else:
            guide = opencv_inpaint(image, binary, "telea", radius=4)
        with self.lock:
            self.load()
            tile = 384
            overlap = 48
            h, w = image.shape[:2]
            if max(h, w) <= tile + 32:
                refined = self._run_tile(guide, binary)
            else:
                refined = guide.copy()
                acc = np.zeros(guide.shape, np.float32)
                weight = np.zeros(guide.shape[:2], np.float32)
                step = tile - overlap
                ys = list(range(0, max(1, h - overlap), step))
                xs = list(range(0, max(1, w - overlap), step))
                if ys[-1] + tile < h:
                    ys.append(max(0, h - tile))
                if xs[-1] + tile < w:
                    xs.append(max(0, w - tile))
                win = _hann2d(tile)
                for y0 in ys:
                    for x0 in xs:
                        y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
                        patch_mask = binary[y0:y1, x0:x1]
                        if not patch_mask.any():
                            continue
                        # Skip tiles that barely touch the mask.
                        if int(patch_mask.sum()) < 8:
                            continue
                        gh, gw = y1 - y0, x1 - x0
                        pred = self._run_tile(guide[y0:y1, x0:x1], patch_mask)
                        ww = win[:gh, :gw]
                        acc[y0:y1, x0:x1] += pred.astype(np.float32) * ww[..., None]
                        weight[y0:y1, x0:x1] += ww
                ok = weight > 1e-6
                refined[ok] = np.clip(acc[ok] / weight[ok, None], 0, 255).astype(np.uint8)
        return composite(image, refined, binary)


def _hann2d(n: int) -> np.ndarray:
    w = np.hanning(max(8, n)).astype(np.float32)
    w = np.maximum(w, 0.05)
    return np.outer(w, w)[:n, :n]
