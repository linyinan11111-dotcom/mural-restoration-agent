# -*- coding: utf-8 -*-
"""Headless 拾壁 2.0 commands: detect / oneclick / iterate."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import Settings
from .imaging import make_difference, save_rgb
from .legend import labels_to_color, overlay
from .pipeline import Session
from .restore import restore_local
from . import detect as detect_mod


def _print_progress(message: str, pct: int):
    print(f"[{pct:3d}%] {message}", flush=True)


def _session(args) -> Session:
    settings = Settings.from_env()
    if getattr(args, "data_dir", None):
        settings.data_dir = Path(args.data_dir)
    return Session(settings)


def _copy_if(src: Path, dest: Path):
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def _public_detect(state: dict) -> dict:
    meta = state.get("detect_meta") or {}
    return {
        "source": meta.get("source"),
        "used_api": meta.get("used_api"),
        "vision_model": meta.get("vision_model"),
        "vision_items": meta.get("vision_items"),
        "vision_summary": meta.get("vision_summary"),
        "vision_error": meta.get("vision_error"),
        "local_stats": meta.get("local_stats"),
        "fused_stats": meta.get("fused_stats"),
        "masked_fraction_local": meta.get("masked_fraction_local"),
        "masked_fraction_fused": meta.get("masked_fraction_fused"),
        "damage_refine": meta.get("damage_refine") or {},
    }


def cmd_detect(args):
    session = _session(args)
    session.open_path(args.image)
    state = session.detect(use_api=not args.local_only, strength=args.strength, progress=_print_progress)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if session.work_dir:
            for name in ("damage_color.png", "damage_overlay.jpg", "damage_color_local.png", "detect_meta.json", "color_advice.json"):
                _copy_if(session.work_dir / name, out / name)
        (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"stats": state.get("stats"), "color_advice": state.get("color_advice"),
                      "detect": _public_detect(state), "work_dir": state.get("work_dir")},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_oneclick(args):
    session = _session(args)
    session.open_path(args.image)
    state = session.one_click(use_api=not args.local_only, do_color=not args.no_color, strength=args.strength, progress=_print_progress)
    if args.out:
        _export_current(session, Path(args.out), state)
    print(json.dumps({
        "work_dir": state.get("work_dir"),
        "cycle": state.get("cycle"),
        "stats": state.get("stats"),
        "color_advice": state.get("color_advice"),
        "detect": _public_detect(state),
        "has_restored": state.get("has_restored"),
        "has_enhanced": state.get("has_enhanced"),
        "restore_steps": (state.get("restore_meta") or {}).get("steps"),
        "disclaimer": state.get("disclaimer"),
    }, ensure_ascii=False, indent=2))
    return 0


def _export_current(session: Session, out: Path, state: dict):
    out.mkdir(parents=True, exist_ok=True)
    base = session.detect_base if session.detect_base is not None else session.original
    if session.original is not None:
        save_rgb(out / "original.png", session.original)
    if session.current_image() is not None:
        save_rgb(out / "current.png", session.current_image())
    if session.labels is not None and base is not None:
        save_rgb(out / "damage_color.png", labels_to_color(session.labels))
        save_rgb(out / "damage_overlay.jpg", overlay(base, session.labels))
    if session.restored is not None:
        save_rgb(out / "restored.jpg", session.restored)
        save_rgb(out / "diff_restored.jpg", make_difference(session.original, session.restored))
    if session.enhanced is not None:
        save_rgb(out / "enhanced.jpg", session.enhanced)
        save_rgb(out / "diff_enhanced.jpg", make_difference(session.original, session.enhanced))
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if session.plan:
        (out / "plan.json").write_text(json.dumps(session.plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if session.detect_meta:
        (out / "detect_meta.json").write_text(json.dumps(session.detect_meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def cmd_iterate(args):
    session = _session(args)
    session.open_path(args.image)
    out = Path(args.out) if args.out else (session.settings.data_dir / "iterate-export")
    out.mkdir(parents=True, exist_ok=True)
    report = {"rounds": [], "disclaimer": "所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。"}
    rounds = max(1, int(args.rounds))
    state = session.iterate_rounds(
        rounds=rounds,
        use_api=not args.local_only,
        strength=args.strength,
        color_each=bool(args.color_each),
        do_color_last=not args.no_color,
        progress=_print_progress,
    )
    for index in range(1, rounds + 1):
        dest = out / f"round{index}"
        dest.mkdir(parents=True, exist_ok=True)
        if session.work_dir:
            src = session.work_dir / "rounds" / f"{index:02d}_detect"
            rst = session.work_dir / "rounds" / f"{index:02d}_restore"
            for name in ("detect_base.jpg", "damage_color.png", "damage_overlay.jpg", "damage_color_local.png", "detect_meta.json", "plan.json", "color_advice.json"):
                _copy_if(src / name, dest / name)
            for name in ("previous.jpg", "restored.jpg", "diff_vs_previous.jpg", "diff_vs_original.jpg", "restore_meta.json"):
                _copy_if(rst / name, dest / name)
        current = session.work_dir / "rounds" / f"{index:02d}_restore" / "restored.jpg" if session.work_dir else None
        # After the last round, current canvas may be color-enhanced; prefer the copied current if present later.
        if session.work_dir and (session.work_dir / "current.png").exists() and index == rounds:
            _copy_if(session.work_dir / "current.png", dest / "current.jpg")
        elif current and current.exists():
            _copy_if(current, dest / "current.jpg")
        elif session.original is not None and session.current_image() is not None and index == (session.auto_iterate or {}).get("round"):
            save_rgb(dest / "current.jpg", session.current_image())
        recs = list((session.auto_iterate or {}).get("rounds") or [])
        rec = next((item for item in recs if item.get("round") == index), None)
        if rec:
            (dest / "state.json").write_text(json.dumps({
                "cycle": rec.get("round"),
                "detect": rec.get("detect"),
                "plan_source": rec.get("plan_source"),
                "plan_model": rec.get("plan_model"),
                "plan_evaluation": rec.get("plan_evaluation"),
                "restore_steps": rec.get("restore_steps"),
                "color_enhanced": rec.get("color_enhanced"),
            }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    report["rounds"] = list((session.auto_iterate or {}).get("rounds") or [])
    if session.original is not None:
        save_rgb(out / "original.png", session.original)
        save_rgb(out / "final.jpg", session.current_image())
        save_rgb(out / "diff_final_vs_original.jpg", make_difference(session.original, session.current_image()))
    report["cycle"] = session.cycle
    report["settings"] = session.settings.to_public_dict()
    (out / "iterate_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0




def _zoom(im, box, label, out_path):
    x, y, w, h = box
    crop = im[y:y + h, x:x + w]
    save_rgb(out_path, crop)


def _hstack_label(images, labels, out_path):
    import cv2
    import numpy as np
    parts = []
    for im, text in zip(images, labels):
        canvas = im.copy()
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(canvas, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
        parts.append(canvas)
    gap = np.full((parts[0].shape[0], 8, 3), 30, np.uint8)
    row = parts[0]
    for p in parts[1:]:
        if p.shape[0] != row.shape[0]:
            p = cv2.resize(p, (int(p.shape[1] * row.shape[0] / p.shape[0]), row.shape[0]))
        row = np.hstack([row, gap, p])
    save_rgb(out_path, row)


def cmd_compare(args):
    """Old routing (Telea etc.) vs new mural net + refined labels, same photo."""
    session = _session(args)
    session.open_path(args.image)
    # Detect, then also keep a pre-refine copy if the net ran.
    state = session.detect(use_api=not args.local_only, strength=args.strength, progress=_print_progress)
    out = Path(args.out) if args.out else Path("demos") / "new-models"
    out.mkdir(parents=True, exist_ok=True)
    original = session.original
    base = session.detect_base if session.detect_base is not None else original
    labels_new = session.labels.copy()
    # Recompute a strictly-local map for the "old" detect baseline.
    labels_old, _ = detect_mod.detect_local(base, strength=args.strength)
    save_rgb(out / "original.png", original)
    save_rgb(out / "damage_old.png", labels_to_color(labels_old))
    save_rgb(out / "damage_new.png", labels_to_color(labels_new))
    save_rgb(out / "damage_old_overlay.jpg", overlay(base, labels_old))
    save_rgb(out / "damage_new_overlay.jpg", overlay(base, labels_new))
    print("===== restore old routing (no mural net) =====", flush=True)
    old_img, old_meta = restore_local(base, labels_old, lama=session.lama, mural=None,
                                      progress=_print_progress, use_hard_protect=False)
    print("===== restore new routing (mural net + hard protect + refined labels) =====", flush=True)
    new_img, new_meta = restore_local(base, labels_new, lama=session.lama, mural=session.mural,
                                      progress=_print_progress, use_hard_protect=True)
    print("===== restore mural net on old labels (isolates the inpaint model) =====", flush=True)
    mid_img, mid_meta = restore_local(base, labels_old, lama=session.lama, mural=session.mural,
                                      progress=_print_progress, use_hard_protect=True)
    save_rgb(out / "restored_old.jpg", old_img)
    save_rgb(out / "restored_new.jpg", new_img)
    save_rgb(out / "restored_mural_same_labels.jpg", mid_img)
    save_rgb(out / "diff_old.jpg", make_difference(original, old_img))
    save_rgb(out / "diff_new.jpg", make_difference(original, new_img))
    save_rgb(out / "diff_new_vs_old.jpg", make_difference(old_img, new_img))
    # Compare strip and zooms for the sitting-Buddha layout; also works on other sizes
    # by scaling the default boxes.
    h, w = original.shape[:2]
    boxes = {
        "face": (int(360 * w / 1024), int(180 * h / 1306), int(280 * w / 1024), int(320 * h / 1306)),
        "halo": (int(200 * w / 1024), int(40 * h / 1306), int(620 * w / 1024), int(280 * h / 1306)),
        "lotus": (int(180 * w / 1024), int(900 * h / 1306), int(660 * w / 1024), int(320 * h / 1306)),
    }
    _hstack_label([original, old_img, mid_img, new_img],
                  ["original", "old Telea route", "mural same labels", "new route+labels"],
                  out / "compare_strip.jpg")
    for name, box in boxes.items():
        crops = []
        tags = ["orig", "old", "mural", "new"]
        ims = [original, old_img, mid_img, new_img]
        for im, tag in zip(ims, tags):
            x, y, bw, bh = box
            crops.append(im[y:y + bh, x:x + bw])
        _hstack_label(crops, [f"{name} {t}" for t in tags], out / f"zoom_{name}.jpg")
    report = {
        "disclaimer": "所有结果都是对照片做的数字修补，不是历史原貌或文物定稿。",
        "image": str(args.image),
        "mural_available": session.mural.available(),
        "damage_refine_available": session.damage_net.available(),
        "mural_info": session.mural.info(),
        "damage_info": session.damage_net.info(),
        "detect": _public_detect(state),
        "old_steps": old_meta.get("steps"),
        "new_steps": new_meta.get("steps"),
        "mural_same_labels_steps": mid_meta.get("steps"),
        "old_metrics": old_meta.get("metrics"),
        "new_metrics": new_meta.get("metrics"),
        "protect_new": new_meta.get("protect"),
        "settings": session.settings.to_public_dict(),
    }
    (out / "compare_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("mural_available", "damage_refine_available", "old_steps", "new_steps",
                                            "mural_same_labels_steps", "disclaimer")},
                     ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="拾壁 2.0 命令行")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_det = sub.add_parser("detect", help="识别缺损并写出多值化图")
    p_one = sub.add_parser("oneclick", help="检测 + 分类修复 + 可选色彩增强")
    p_it = sub.add_parser("iterate", help="多轮：对当前结果反复识别并修复")
    p_cmp = sub.add_parser("compare", help="旧路由 vs 壁画纹理网络/微调分类的对照")
    for p in (p_det, p_one, p_it, p_cmp):
        p.add_argument("image")
        p.add_argument("--out", help="把演示结果复制到此目录")
        p.add_argument("--local-only", action="store_true", help="不调用 API")
        p.add_argument("--strength", type=float, default=0.70)
        p.add_argument("--data-dir")
    p_one.add_argument("--no-color", action="store_true")
    p_it.add_argument("--rounds", type=int, default=2)
    p_it.add_argument("--no-color", action="store_true", help="两轮都不做色彩增强")
    p_it.add_argument("--color-each", action="store_true", help="每一轮修复后都做色彩增强")

    args = parser.parse_args(argv)
    if args.cmd == "detect":
        return cmd_detect(args)
    if args.cmd == "oneclick":
        return cmd_oneclick(args)
    if args.cmd == "iterate":
        return cmd_iterate(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
