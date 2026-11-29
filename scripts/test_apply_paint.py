# -*- coding: utf-8 -*-
"""Short-circuit tests for merging hand-painted strokes into the damage map.

Does not run real models, APIs, or the sitting-Buddha sample.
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
    session.mural = type("M", (), {"available": lambda self=None: True})()
    session.damage_net = type("D", (), {"available": lambda self=None: False})()
    session.original = None
    session.work = None
    session.detect_base = None
    session.source_path = None
    session.labels = None
    session.labels_applied = False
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
    from shibi2.detect import apply_manual, color_to_labels, erase_labels
    from shibi2.legend import KEY_TO_COLOR, KEY_TO_ID, labels_to_color

    tmp = Path(tempfile.mkdtemp(prefix="shibi2-paint-"))
    img_path = tmp / "tiny.png"
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(img_path)

    # color_to_labels must be reachable the way the pipeline calls it
    import shibi2.detect as detect_mod
    assert hasattr(detect_mod, "color_to_labels")

    session = _session(tmp, img_path)

    # 1) No image -> error
    empty = type("E", (), {"original": None, "work": None, "labels": None})()
    try:
        session.apply_painted_color_map.__func__(empty, np.zeros((32, 32, 3), dtype=np.uint8))
        raise SystemExit("expected missing-image error")
    except RuntimeError as exc:
        if "打开" not in str(exc):
            raise SystemExit(f"unexpected error: {exc}")

    # 2) Empty strokes -> error
    try:
        session.apply_painted_color_map(np.zeros((32, 32, 3), dtype=np.uint8), mode="merge")
        raise SystemExit("expected empty-stroke error")
    except RuntimeError as exc:
        if "笔迹" not in str(exc):
            raise SystemExit(f"unexpected empty error: {exc}")

    # 3) Create a map from strokes when none exists yet
    strokes = np.zeros((32, 32, 3), dtype=np.uint8)
    strokes[4:10, 4:12] = KEY_TO_COLOR["crack"]
    state = session.apply_painted_color_map(strokes, mode="merge")
    assert state["has_labels"] is True
    assert session.labels is not None
    assert int((session.labels == KEY_TO_ID["crack"]).sum()) == 6 * 8
    assert int((session.labels > 0).sum()) == 6 * 8
    assert (tmp / Path(session.work_dir).name / "damage_color.png").exists() or (Path(session.work_dir) / "damage_color.png").exists()
    assert (Path(session.work_dir) / "damage_overlay.jpg").exists()

    # 4) Merge additional class strokes without wiping the first region
    more = np.zeros((32, 32, 3), dtype=np.uint8)
    more[16:20, 16:24] = KEY_TO_COLOR["dense_pits"]
    session.apply_painted_color_map(more, mode="merge")
    assert int((session.labels == KEY_TO_ID["crack"]).sum()) == 6 * 8
    assert int((session.labels == KEY_TO_ID["dense_pits"]).sum()) == 4 * 8

    # 5) Eraser clears only the touched labels
    eraser = np.zeros((32, 32), dtype=np.uint8)
    eraser[4:10, 4:8] = 255
    session.apply_painted_color_map(None, mode="merge", eraser=eraser)
    assert int((session.labels == KEY_TO_ID["crack"]).sum()) == 6 * 4
    assert int((session.labels == KEY_TO_ID["dense_pits"]).sum()) == 4 * 8

    # 6) Replace would wipe, merge must not: seed a full map and merge a small stroke
    baseline = np.zeros((32, 32), dtype=np.uint8)
    baseline[2:30, 2:30] = KEY_TO_ID["stain"]
    session.labels = baseline.copy()
    dab = np.zeros((32, 32, 3), dtype=np.uint8)
    dab[8:10, 8:10] = KEY_TO_COLOR["flaking"]
    session.apply_painted_color_map(dab, mode="merge")
    assert int((session.labels == KEY_TO_ID["stain"]).sum()) == (28 * 28) - 4
    assert int((session.labels == KEY_TO_ID["flaking"]).sum()) == 4

    # 7) decode path used by the UI: stroke-only RGB (black background) maps back
    painted = color_to_labels(strokes)
    assert int((painted == KEY_TO_ID["crack"]).sum()) == 6 * 8
    merged = apply_manual(np.zeros((32, 32), dtype=np.uint8), painted, mode="merge")
    assert int((merged == KEY_TO_ID["crack"]).sum()) == 6 * 8
    cleared = erase_labels(merged, eraser)
    assert int((cleared == KEY_TO_ID["crack"]).sum()) == 6 * 4

    # 8) color_to_labels round-trip of a rendered map stays stable
    color = labels_to_color(session.labels)
    back = color_to_labels(color)
    assert np.array_equal(back, session.labels)

    # 9) UI wires merge-only strokes, keeps overlay, and does not send replace+full map
    ui = (root / "ui" / "index.html").read_text(encoding="utf-8")
    js = (root / "ui" / "app.js").read_text(encoding="utf-8")
    assert 'id="btn-apply-paint"' in ui
    assert "合并到缺损图" in ui
    assert "applyPaintToDamageMap" in js
    assert "mergePaintIfDirty" in js
    assert "state.bridge.applyPaintedMask(paintUrl, 'merge', eraseUrl)" in js
    assert "exportStrokeMap" in js
    assert "exportEraseMask" in js
    assert "redrawPaintOverlay" in js
    assert "damage_color" not in js.split("function exportStrokeMap")[1].split("function exportEraseMask")[0]
    assert "applyPaintedMask(exportPaint(), 'replace')" not in js
    assert "applyPaintedMask(exportPaint()" not in js

    from shibi2.bridge import Bridge
    assert hasattr(Bridge, "applyPaintedMask")

    print(json.dumps({
        "ok": True,
        "tmp": str(tmp),
        "checks": [
            "missing-image error",
            "empty-stroke error",
            "create label map from strokes",
            "merge does not wipe existing labels",
            "eraser clears touched pixels",
            "color_to_labels reachable and stable",
            "UI merge/erase wiring",
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
