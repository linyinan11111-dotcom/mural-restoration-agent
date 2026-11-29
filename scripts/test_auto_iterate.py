# -*- coding: utf-8 -*-
"""Short-circuit tests for AI auto-iterate (default 10 rounds, plus a chosen N). Does not run real models or APIs."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    # Import after path setup if needed.
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from shibi2.config import Settings
    from shibi2.pipeline import Session

    tmp = Path(tempfile.mkdtemp(prefix="shibi2-auto-"))
    img_path = tmp / "tiny.png"
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(img_path)

    calls = []
    apis = []
    cancelled_after = {"n": None}

    session = Session.__new__(Session)
    # Minimal init without loading official backends or reading .env.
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

    # Use the real open_path / snapshot / public_state / iterate_rounds / revert.
    session.open_path(img_path)
    assert session.original is not None

    def detect(use_api=True, strength=0.70, progress=None):
        calls.append("detect")
        apis.append(bool(use_api))
        if progress:
            progress("mock detect", 80)
        session.labels = np.zeros(session.work.shape[:2], dtype=np.uint8)
        session.labels[8:12, 8:12] = 6
        session.labels_applied = False
        session.detect_meta = {
            "source": "original" if session.cycle == 0 else f"round{session.cycle}_result",
            "used_api": bool(use_api),
            "vision_model": "deepseek-flash" if use_api else None,
            "vision_items": 1 if use_api else 0,
            "vision_error": None,
            "local_stats": {},
            "fused_stats": {},
            "masked_fraction_local": 0.01,
            "masked_fraction_fused": 0.01,
            "damage_refine": {},
        }
        session._write_view_files()
        session._push("detect")
        return session.public_state()

    def propose(use_api=True, progress=None):
        calls.append("propose")
        if progress:
            progress("mock propose", 100)
        session.plan = {"source": "local", "model": "mock", "steps": []}
        return session.public_state()

    def restore(path="local", progress=None):
        calls.append(f"restore:{path}")
        if path != "local":
            raise AssertionError(f"pixel repair must stay local, got {path!r}")
        if progress:
            progress("mock restore", 100)
        prev = session.work
        session.cycle += 1
        session.work = np.clip(session.work.astype(np.int16) + 1, 0, 255).astype(np.uint8)
        session.labels_applied = True
        session.restore_meta = {"cycle": session.cycle, "steps": [{"type": "dense_pits", "tool": "mural", "pixels": 16}]}
        session._write_view_files(previous=prev)
        session._push("restore")
        return session.public_state()

    def enhance(strength=None, progress=None):
        calls.append("enhance")
        if progress:
            progress("mock enhance", 100)
        session.work = np.clip(session.work.astype(np.int16) + 3, 0, 255).astype(np.uint8)
        session._write_view_files()
        session._push("enhance")
        return session.public_state()

    session.detect = detect
    session.propose = propose
    session.restore = restore
    session.enhance = enhance

    # 1) No image -> error
    empty = Session.__new__(Session)
    empty.original = None
    empty.work = None
    empty.auto_iterate = {}
    try:
        Session.iterate_rounds(empty, rounds=10)
        raise SystemExit("expected missing-image error")
    except RuntimeError as exc:
        if "打开" not in str(exc):
            raise SystemExit(f"unexpected error: {exc}")

    # 2) Full 10 rounds, color only on last, always use_api True, restore path local
    calls.clear(); apis.clear()
    canvases = []

    def on_round(i, n, state, note):
        canvases.append((i, state.get("cycle"), note, state.get("auto_iterate", {}).get("status")))

    state = session.iterate_rounds(
        rounds=10,
        use_api=True,
        color_each=False,
        do_color_last=True,
        on_round=on_round,
    )
    assert calls.count("detect") == 10, calls
    assert calls.count("propose") == 10, calls
    assert calls.count("restore:local") == 10, calls
    assert calls.count("enhance") == 1, calls
    assert calls[-1] == "enhance", calls
    assert all(apis), apis
    assert state["cycle"] == 10, state["cycle"]
    assert state["auto_iterate"]["active"] is False
    assert state["auto_iterate"]["cancelled"] is False
    assert len(state["auto_iterate"]["rounds"]) == 10
    assert state["auto_iterate"]["rounds"][-1]["color_enhanced"] is True
    assert all(not rec.get("color_enhanced") for rec in state["auto_iterate"]["rounds"][:-1])
    assert state["can_revert_original"] is True
    # canvas hook ran (detect + completed round)
    assert any(note for _, _, note, _ in canvases)

    # 3) revert to original
    reverted = session.revert_to_original()
    assert reverted["cycle"] == 0
    assert reverted["has_restored"] is False
    assert int(session.work.mean()) == 120

    # 4) A non-default N (3) runs that many rounds; color enhance only on the last of those 3
    calls.clear(); apis.clear()
    state3 = session.iterate_rounds(
        rounds=3,
        use_api=True,
        color_each=False,
        do_color_last=True,
    )
    assert calls.count("detect") == 3, calls
    assert calls.count("propose") == 3, calls
    assert calls.count("restore:local") == 3, calls
    assert calls.count("enhance") == 1, calls
    assert calls[-1] == "enhance", calls
    assert all(apis), apis
    assert state3["cycle"] == 3, state3["cycle"]
    assert state3["auto_iterate"]["active"] is False
    assert state3["auto_iterate"]["cancelled"] is False
    assert state3["auto_iterate"]["total"] == 3
    assert len(state3["auto_iterate"]["rounds"]) == 3
    assert state3["auto_iterate"]["rounds"][-1]["color_enhanced"] is True
    assert all(not rec.get("color_enhanced") for rec in state3["auto_iterate"]["rounds"][:-1])
    assert "3/3" in (state3["auto_iterate"]["status"] or "")

    reverted = session.revert_to_original()
    assert reverted["cycle"] == 0
    assert int(session.work.mean()) == 120

    # 5) cancel mid-run after 3 completed detect+restore (before 4th detect)
    calls.clear()
    started = {"n": 0}

    def should_cancel():
        # cancel once 3 restores are done
        return calls.count("restore:local") >= 3 and started["n"] >= 3

    def on_round2(i, n, state, note):
        started["n"] = i

    session.iterate_rounds(rounds=10, use_api=True, should_cancel=should_cancel, on_round=on_round2)
    assert calls.count("restore:local") == 3, calls
    assert calls.count("enhance") == 0, calls  # cancelled before last planned round
    assert session.auto_iterate["cancelled"] is True
    assert session.cycle == 3

    # 6) UI / bridge symbols exist; round count is user-selectable (default 10, range 1-20)
    from shibi2.bridge import Bridge
    assert hasattr(Bridge, "autoIterate10")
    assert hasattr(Bridge, "autoIterate")
    assert hasattr(Bridge, "cancelAutoIterate")
    assert hasattr(Bridge, "revertToOriginal")

    ui = (root / "ui" / "index.html").read_text(encoding="utf-8")
    js = (root / "ui" / "app.js").read_text(encoding="utf-8")
    assert 'id="btn-auto-10"' in ui
    assert 'id="auto-rounds"' in ui
    assert 'min="1"' in ui
    assert 'max="20"' in ui
    assert 'value="10"' in ui
    assert "AI 自动修复 10 次" in ui  # default button label
    assert "所选轮次的最后一轮" in ui
    assert "btn-auto-stop" in ui
    assert "state.bridge.autoIterate(n)" in js
    assert "startAutoIterate" in js
    assert "cancelAutoIterate" in js
    assert "AUTO_ROUNDS_MAX = 20" in js
    assert "AUTO_ROUNDS_DEFAULT = 10" in js

    print(json.dumps({
        "ok": True,
        "tmp": str(tmp),
        "checks": [
            "missing-image error",
            "10 rounds detect/propose/local-restore",
            "use_api always true",
            "color enhance last round only",
            "on_round canvas hook",
            "revert to original",
            "3 rounds detect/propose/local-restore, color on last of 3",
            "cancel after 3 skips later rounds and enhance",
            "UI round-count control and bridge slots present",
        ],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
