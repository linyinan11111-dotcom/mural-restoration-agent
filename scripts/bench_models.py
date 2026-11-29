# -*- coding: utf-8 -*-
"""Compare local repair models on each damage class of one mural photo.

Run on the user's machine, using official weights read-only:
  D:\\lyn\\壁画修复agent\\.venv\\Scripts\\python.exe scripts\\bench_models.py --image samples\\original.jpg --out demos\\bench
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shibi2.config import Settings
from shibi2.detect import detect_local, render_maps
from shibi2.imaging import evaluate, load_rgb, make_difference, save_rgb
from shibi2.lama import LamaBackend
from shibi2.legend import DEFAULT_ROUTING, KEY_TO_ID, KEY_TO_NAME, overlay
from shibi2.pipeline import Session
from shibi2.restore import restore_one_class


TOOLS = ["ns", "telea", "color", "lama"]


def _font(size=18):
    for name in ("msyh.ttc", "msyh.ttf", "arial.ttf", "DejaVuSans.ttf"):
        path = Path(r"C:\Windows\Fonts") / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def residual_score(original, output, mask) -> float:
    if not mask.any():
        return 0.0
    g0 = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY).astype(np.float32)
    prior = cv2.medianBlur(g0.astype(np.uint8), 21).astype(np.float32)
    before = np.abs(g0 - prior)[mask]
    after = np.abs(g1 - prior)[mask]
    return float((before.mean() - after.mean()) / max(1.0, before.mean()))


def edge_drift(original, output, protect) -> float:
    if protect is None or not protect.any():
        return 0.0
    g0 = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(output, cv2.COLOR_RGB2GRAY)
    e0 = cv2.Sobel(g0, cv2.CV_32F, 1, 1, ksize=3)
    e1 = cv2.Sobel(g1, cv2.CV_32F, 1, 1, ksize=3)
    return float(np.mean(np.abs(e0[protect] - e1[protect])))


def make_strip(images: list[tuple[str, np.ndarray]], path: Path, height=320):
    tiles = []
    font = _font(16)
    for title, arr in images:
        h, w = arr.shape[:2]
        scale = height / h
        tile = np.asarray(Image.fromarray(arr).resize((max(1, int(w * scale)), height), Image.Resampling.LANCZOS))
        canvas = Image.fromarray(tile)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, canvas.width, 26), fill=(20, 20, 20))
        draw.text((8, 4), title, fill=(255, 255, 255), font=font)
        tiles.append(np.asarray(canvas))
    strip = np.concatenate(tiles, axis=1)
    save_rgb(path, strip)
    return path


def interesting_crop(image, mask, size=360):
    ys, xs = np.where(mask)
    if xs.size == 0:
        h, w = image.shape[:2]
        return image[0:min(size, h), 0:min(size, w)]
    cy, cx = int(ys.mean()), int(xs.mean())
    h, w = image.shape[:2]
    half = size // 2
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = max(0, cx - half), min(w, cx + half)
    return image[y0:y1, x0:x1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "samples" / "original.jpg"))
    parser.add_argument("--out", default=str(ROOT / "demos" / "bench"))
    parser.add_argument("--skip-lama", action="store_true")
    parser.add_argument("--oneclick", action="store_true", default=True)
    parser.add_argument("--no-oneclick", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    settings = Settings.from_env()
    image = load_rgb(args.image)
    print("image", image.shape, flush=True)
    labels, meta = detect_local(image, strength=0.70)
    maps = render_maps(image, labels)
    save_rgb(out / "damage_color.png", maps["color"])
    save_rgb(out / "damage_overlay.jpg", maps["overlay"])
    (out / "detect_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("detect stats", json.dumps(maps["stats"], ensure_ascii=False), flush=True)

    from shibi2 import full_clean
    protect, _ = full_clean.structure_protect(image, full_clean.params_for_strength(0.70))

    lama = LamaBackend(settings)
    if args.skip_lama:
        lama = None
    elif lama.available():
        print("loading LaMa…", flush=True)
        lama.load()
        print("LaMa", lama.info(), flush=True)
    else:
        print("LaMa not available", flush=True)
        lama = None

    results = []
    routing = dict(DEFAULT_ROUTING)
    for kind, cid in KEY_TO_ID.items():
        if kind == "none":
            continue
        mask = labels == cid
        if not mask.any():
            continue
        row = {"type": kind, "name": KEY_TO_NAME[kind], "pixels": int(mask.sum()), "tools": {}}
        tiles = [("原图", interesting_crop(image, mask)), ("掩膜", interesting_crop(overlay(image, (mask.astype(np.uint8) * cid)), mask))]
        scores = {}
        for tool in TOOLS:
            if tool == "lama" and lama is None:
                continue
            print(f"  {kind} / {tool} …", flush=True)
            try:
                output = restore_one_class(image, labels, kind, tool, lama=lama)
                ev = evaluate(image, output, mask.astype(np.uint8) * 255)
                score = residual_score(image, output, mask)
                drift = edge_drift(image, output, protect > 0)
                row["tools"][tool] = {
                    "residual_drop": round(score, 4),
                    "edge_drift": round(drift, 3),
                    "outside_max": ev["outside_max_difference"],
                    "seam": ev["boundary_color_gap"],
                }
                scores[tool] = score - 0.01 * drift
                save_rgb(out / f"{kind}_{tool}.jpg", output)
                tiles.append((tool, interesting_crop(output, mask)))
            except Exception as exc:
                row["tools"][tool] = {"error": f"{type(exc).__name__}: {exc}"}
                print("    error", type(exc).__name__, exc, flush=True)
        make_strip(tiles, out / f"{kind}_compare.jpg")
        # Pick a winner but keep safety constraints.
        if scores:
            winner = max(scores, key=scores.get)
            if kind == "crack" and "ns" in scores:
                winner = "ns" if scores["ns"] >= scores.get(winner, -1) - 0.05 else winner
            if kind == "dense_pits" and "ns" in scores:
                # Prefer NS unless another tool is clearly better.
                winner = "ns" if scores["ns"] >= scores.get(winner, -1) - 0.08 else winner
            if kind == "stain" and "color" in row["tools"] and "error" not in row["tools"]["color"]:
                winner = "color"
            row["recommended"] = winner
            routing[kind] = winner
        results.append(row)

    report = {
        "image": str(args.image),
        "shape": list(image.shape),
        "stats": maps["stats"],
        "results": results,
        "routing": routing,
        "notes": [
            "分数是启发式残差下降，不是历史真实性。",
            "未把 strength=0.80 的增强扩散纳入默认路径。",
            "所有结果都是对照片做的数字修补，不是历史原貌或文物定稿。",
        ],
    }
    (out / "bench.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 本机修复模型对比（坐佛图）", "", "对照片做数字修补，不是历史原貌或文物定稿。分数只是残差启发式，用来选路由，不是文物质量评分。", ""]
    md.append("## 识别到的缺损")
    md.append("")
    for key, info in maps["stats"].items():
        md.append(f"- {info['name']}（{key}）：{info['pixels']} 像素，约占 {info['fraction']*100:.2f}%")
    md.append("")
    md.append("## 各类工具对比")
    md.append("")
    for row in results:
        md.append(f"### {row['name']}（{row['type']}，{row['pixels']} 像素）")
        md.append("")
        md.append("| 工具 | 残差下降 | 结构边缘漂移 | 掩膜外最大差 | 边界色差 |")
        md.append("| --- | --- | --- | --- | --- |")
        for tool, ev in row["tools"].items():
            if "error" in ev:
                md.append(f"| {tool} | 失败：{ev['error']} | | | |")
            else:
                md.append(f"| {tool} | {ev['residual_drop']} | {ev['edge_drift']} | {ev['outside_max']} | {ev['seam']} |")
        md.append("")
        md.append(f"建议路由：**{row.get('recommended', DEFAULT_ROUTING.get(row['type'], 'telea'))}**")
        md.append("")
        md.append(f"![{row['type']}]({row['type']}_compare.jpg)")
        md.append("")
    md.append("## 采用的路由")
    md.append("")
    for k, v in routing.items():
        md.append(f"- {KEY_TO_NAME.get(k, k)} → `{v}`")
    md.append("")
    md.append("默认不使用被否的 strength=0.80 加强扩散，也不会整幅重绘五官。")
    (out / "bench_report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "routing.json").write_text(json.dumps(routing, ensure_ascii=False, indent=2), encoding="utf-8")
    print("routing", routing, flush=True)

    if not args.no_oneclick:
        print("one-click…", flush=True)
        session = Session(settings)
        session.open_path(args.image)
        session.labels = labels
        session.detect_meta = meta
        from shibi2.detect import suggest_color
        session.color_advice = suggest_color(image, None)
        session.propose(use_api=False)
        session.restore(path="local")
        session.enhance()
        if session.restored is not None:
            save_rgb(out / "oneclick_restored.jpg", session.restored)
            save_rgb(out / "oneclick_diff.jpg", make_difference(image, session.restored))
        if session.enhanced is not None:
            save_rgb(out / "oneclick_enhanced.jpg", session.enhanced)
            save_rgb(out / "oneclick_diff_enhanced.jpg", make_difference(image, session.enhanced))
        make_strip(
            [
                ("原图", image),
                ("缺损叠加", maps["overlay"]),
                ("分类修复", session.restored if session.restored is not None else image),
                ("修复+色彩增强", session.enhanced if session.enhanced is not None else (session.restored if session.restored is not None else image)),
            ],
            out / "oneclick_strip.jpg",
            height=420,
        )
        # A wide swipe-like pair
        if session.enhanced is not None:
            h, w = image.shape[:2]
            pair = np.concatenate([image, session.enhanced], axis=1)
            save_rgb(out / "before_after.jpg", pair)
        if session.plan:
            (out / "plan.json").write_text(json.dumps(session.plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print("one-click done", flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
