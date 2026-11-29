# -*- coding: utf-8 -*-
"""Regression: hand-painted pixels must be restored, and must survive a later detect/oneclick.

Does not call a live API. Uses a synthetic dark rectangle, not the sitting-Buddha sample.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def _session(tmp: Path, img_path: Path):
    from shibi2.config import Settings
    from shibi2.pipeline import Session

    session = Session.__new__(Session)
    session.settings = Settings(official_root=tmp, data_dir=tmp)
    session.lama = type("L", (), {"available": lambda self=None: False, "unload": lambda self=None: None})()
    session.mural = type("M", (), {"available": lambda self=None: False})()
    session.damage_net = type("D", (), {"available": lambda self=None: False})()
    session.original = None
    session.work = None
    session.detect_base = None
    session.source_path = None
    session.labels = None
    session.labels_applied = False
    session.manual_labels = None
    session.manual_erase = None
    session.color_advice = {}
    session.plan = {}
    session.restore_meta = {}
    session.detect_meta = {}
    session.work_dir = None
    session.cycle = 0
    session.history = []
    session.auto_iterate = {"active": False, "round": 0, "total": 0, "cancelled": False, "status": "", "rounds": []}
    session.open_path(img_path)
    return session


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from shibi2.legend import KEY_TO_COLOR, KEY_TO_ID

    tmp = Path(tempfile.mkdtemp(prefix="shibi2-paint-restore-"))
    img_path = tmp / "spot.png"
    # Smooth light field with a dark rectangle that should be inpainted toward the surround.
    image = np.full((64, 64, 3), 200, dtype=np.uint8)
    y0, y1, x0, x1 = 16, 36, 12, 40
    image[y0:y1, x0:x1] = 25
    Image.fromarray(image).save(img_path)

    session = _session(tmp, img_path)
    strokes = np.zeros((64, 64, 3), dtype=np.uint8)
    strokes[y0:y1, x0:x1] = KEY_TO_COLOR["crack"]
    session.apply_painted_color_map(strokes, mode="merge")
    crack = KEY_TO_ID["crack"]
    assert int((session.labels[y0:y1, x0:x1] == crack).sum()) == 20 * 28
    assert session.manual_labels is not None
    assert int((session.manual_labels[y0:y1, x0:x1] == crack).sum()) == 20 * 28

    before = session.work.copy()
    session.restore(path="local")
    after = session.work
    rect_before = before[y0:y1, x0:x1].astype(np.float32)
    rect_after = after[y0:y1, x0:x1].astype(np.float32)
    changed = int(np.any(after[y0:y1, x0:x1] != before[y0:y1, x0:x1], axis=2).sum())
    mae = float(np.mean(np.abs(rect_after - rect_before)))
    # Telea/NS should lift the dark patch toward the surrounding 200-gray.
    assert changed > 200, f"painted rectangle was not inpainted, changed={changed}"
    assert float(rect_after.mean()) > float(rect_before.mean()) + 20, (
        f"painted rectangle mean did not rise enough: {rect_before.mean():.1f} -> {rect_after.mean():.1f}"
    )
    assert mae > 10, f"painted rectangle change too small, mae={mae:.2f}"

    # A later detect (what 一键修复 / 自动修复 does after a completed restore) must keep the paint.
    session.detect(use_api=False, strength=0.70)
    kept = int((session.labels[y0:y1, x0:x1] == crack).sum())
    assert kept == 20 * 28, f"detect wiped hand-painted crack labels, kept={kept}"
    assert bool((session.detect_meta.get("manual") or {}).get("kept")) is True
    assert int((session.detect_meta.get("manual") or {}).get("painted_pixels") or 0) == 20 * 28

    # Erased pixels must stay unrepaired even if auto-detect would mark them again.
    eraser = np.zeros((64, 64), dtype=np.uint8)
    eraser[y0:y1, x0:x0 + 8] = 255
    session.apply_painted_color_map(None, mode="merge", eraser=eraser)
    assert int((session.labels[y0:y1, x0:x0 + 8] != 0).sum()) == 0
    session.detect(use_api=False, strength=0.70)
    assert int((session.labels[y0:y1, x0:x0 + 8] != 0).sum()) == 0, "detect restored erased pixels"
    assert int((session.labels[y0:y1, x0 + 8:x1] == crack).sum()) == 20 * 20

    print(json.dumps({
        "ok": True,
        "tmp": str(tmp),
        "restore_changed": changed,
        "restore_mae": round(mae, 3),
        "mean_before": round(float(rect_before.mean()), 2),
        "mean_after": round(float(rect_after.mean()), 2),
        "checks": [
            "painted crack rectangle is inpainted by restore",
            "later detect keeps hand-painted labels",
            "erased pixels stay zero through detect",
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
