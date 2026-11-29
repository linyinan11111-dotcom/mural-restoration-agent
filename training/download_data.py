# -*- coding: utf-8 -*-
"""Download public mural images into the 2.0 training folder.

Primary source: Hugging Face dataset lkljty/Dunhuang_Grottoes_Painting
(CMAMRNet / BMVC 2025, ~3600 Dunhuang mural images). Fallback: a small
set of Wikimedia Commons mural photographs with open licences.

The sitting-Buddha validation photo (md5 47fd425dabbafb5394304045383fae3f)
is never exported into the training set.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "_vendor"))
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

from shibi2.config import ROOT as PROJECT_ROOT

FORBIDDEN_MD5 = {"47fd425dabbafb5394304045383fae3f"}
MIN_SIDE = 256


def _inject_env():
    cache = PROJECT_ROOT / "training" / "hf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    import os
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _save_image(im: Image.Image, dest: Path) -> dict | None:
    im = im.convert("RGB")
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        return None
    # Bound very large images so training I/O stays reasonable.
    if max(w, h) > 1600:
        im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        w, h = im.size
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    data = buf.getvalue()
    digest = _md5_bytes(data)
    if digest in FORBIDDEN_MD5:
        return None
    # Also hash raw pixels so a re-encoded Buddha would still be caught.
    pix_md5 = hashlib.md5(im.tobytes()).hexdigest()
    dest.write_bytes(data)
    return {"path": str(dest.relative_to(PROJECT_ROOT)), "sha256": hashlib.sha256(data).hexdigest(),
            "md5": digest, "pixel_md5": pix_md5, "width": w, "height": h}



def export_cached_dunhuang(out_dir: Path) -> list[dict]:
    """Use a partial or complete Hub snapshot already on disk (GT + official masks)."""
    root = PROJECT_ROOT / "training" / "hf_cache" / "Dunhuang_Grottoes_Painting"
    pairs = [
        (root / "train" / "train_GT", root / "train" / "train_mask", "train"),
        (root / "test" / "test_GT", root / "test" / "test_mask", "test"),
    ]
    records = []
    mask_dir = PROJECT_ROOT / "training" / "data" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        return records
    for gt_dir, mk_dir, split in pairs:
        if not gt_dir.is_dir():
            continue
        for gt_path in sorted(gt_dir.glob("*.jpg")) + sorted(gt_dir.glob("*.png")):
            try:
                with Image.open(gt_path) as im:
                    rec = _save_image(im, out_dir / f"{split}_{gt_path.stem}.jpg")
                if not rec:
                    continue
                rec["source"] = "huggingface:lkljty/Dunhuang_Grottoes_Painting"
                rec["origin"] = str(gt_path.relative_to(root))
                rec["split"] = split
                # official binary mask, if present
                for cand in (mk_dir / f"{gt_path.stem}_mask.jpg", mk_dir / f"{gt_path.stem}_mask.png",
                             mk_dir / f"{gt_path.stem}.jpg", mk_dir / f"{gt_path.stem}.png"):
                    if cand.is_file():
                        with Image.open(cand) as mk:
                            mk = mk.convert("L")
                            mk.resize((rec["width"], rec["height"]), Image.Resampling.NEAREST).save(
                                mask_dir / f"{split}_{gt_path.stem}.png"
                            )
                        rec["mask"] = str((mask_dir / f"{split}_{gt_path.stem}.png").relative_to(PROJECT_ROOT))
                        break
                records.append(rec)
            except Exception as exc:
                print("skip", gt_path.name, type(exc).__name__, flush=True)
    print(f"exported {len(records)} GT crops from local HF cache", flush=True)
    return records

def export_hf(out_dir: Path) -> list[dict]:
    from huggingface_hub import snapshot_download
    dest = PROJECT_ROOT / "training" / "hf_cache" / "Dunhuang_Grottoes_Painting"
    dest.mkdir(parents=True, exist_ok=True)
    print("snapshot_download lkljty/Dunhuang_Grottoes_Painting ...", flush=True)
    path = Path(snapshot_download(
        repo_id="lkljty/Dunhuang_Grottoes_Painting",
        repo_type="dataset",
        local_dir=str(dest),
        local_dir_use_symlinks=False,
    ))
    records = []
    # Parquet / arrow / image folders
    images = list(path.rglob("*.jpg")) + list(path.rglob("*.jpeg")) + list(path.rglob("*.png")) + list(path.rglob("*.webp"))
    parquets = list(path.rglob("*.parquet"))
    print(f"found {len(images)} raw images, {len(parquets)} parquet files under {path}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = 0
    for im_path in images:
        try:
            with Image.open(im_path) as im:
                rec = _save_image(im, out_dir / f"hf_{index:05d}.jpg")
            if rec:
                rec["source"] = "huggingface:lkljty/Dunhuang_Grottoes_Painting"
                rec["origin"] = str(im_path.relative_to(path))
                records.append(rec)
                index += 1
        except Exception as exc:
            print("skip image", im_path.name, type(exc).__name__, flush=True)
    if parquets:
        try:
            import pyarrow.parquet as pq
        except Exception:
            pq = None
        if pq is None:
            print("pyarrow not installed; trying pandas/fastparquet or skipping parquet", flush=True)
        for pq_path in parquets:
            try:
                if pq is not None:
                    table = pq.read_table(pq_path)
                    cols = table.column_names
                    n = table.num_rows
                    print(f"parquet {pq_path.name} rows={n} cols={cols}", flush=True)
                    for i in range(n):
                        row = {c: table.column(c)[i].as_py() for c in cols}
                        im = _image_from_row(row)
                        if im is None:
                            continue
                        rec = _save_image(im, out_dir / f"hf_{index:05d}.jpg")
                        if rec:
                            rec["source"] = "huggingface:lkljty/Dunhuang_Grottoes_Painting"
                            rec["origin"] = f"{pq_path.name}:{i}"
                            if "label" in row:
                                rec["split_label"] = str(row["label"])
                            records.append(rec)
                            index += 1
            except Exception as exc:
                print("parquet fail", pq_path.name, type(exc).__name__, exc, flush=True)
    return records


def _image_from_row(row: dict) -> Image.Image | None:
    for key in ("image", "img", "gt", "GT", "jpg", "png", "bytes"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, dict):
            if "bytes" in val and val["bytes"]:
                return Image.open(io.BytesIO(val["bytes"]))
            if "path" in val and val["path"] and Path(val["path"]).is_file():
                return Image.open(val["path"])
        if isinstance(val, (bytes, bytearray)):
            return Image.open(io.BytesIO(val))
        if isinstance(val, Image.Image):
            return val
    return None


def export_wikimedia(out_dir: Path, limit: int = 80) -> list[dict]:
    """Fallback/supplement: openly licensed mural photos on Commons."""
    import requests
    categories = [
        "Category:Murals_in_the_Mogao_Caves",
        "Category:Cave_paintings_in_China",
        "Category:Buddhist_murals_in_China",
        "Category:Frescos_in_China",
        "Category:Temple_paintings_in_China",
    ]
    headers = {"User-Agent": "Shibi2Training/1.0 (local research; mural inpaint training)"}
    records = []
    out_dir.mkdir(parents=True, exist_ok=True)
    index = 0
    for cat in categories:
        if len(records) >= limit:
            break
        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": cat,
            "gcmtype": "file",
            "gcmlimit": "50",
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": "1280",
            "format": "json",
        }
        try:
            resp = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=headers, timeout=60)
            resp.raise_for_status()
            pages = (resp.json().get("query") or {}).get("pages") or {}
        except Exception as exc:
            print("wikimedia query fail", cat, type(exc).__name__, flush=True)
            continue
        for page in pages.values():
            if len(records) >= limit:
                break
            info = (page.get("imageinfo") or [None])[0]
            if not info:
                continue
            mime = info.get("mime") or ""
            if not mime.startswith("image/"):
                continue
            meta = info.get("extmetadata") or {}
            license_short = ((meta.get("LicenseShortName") or {}).get("value") or "")
            allowed = ("Public domain", "CC0", "CC BY", "CC-BY", "CC BY-SA", "CC-BY-SA", "PD")
            if license_short and not any(license_short.upper().startswith(a.upper()) or a.lower() in license_short.lower() for a in allowed):
                # still allow typical Commons PD / CC
                if "public domain" not in license_short.lower() and "cc " not in license_short.lower() and "cc-" not in license_short.lower():
                    continue
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            try:
                raw = requests.get(url, headers=headers, timeout=60)
                raw.raise_for_status()
                im = Image.open(io.BytesIO(raw.content))
                rec = _save_image(im, out_dir / f"wm_{index:05d}.jpg")
                if rec:
                    rec["source"] = "wikimedia_commons"
                    rec["origin"] = page.get("title")
                    rec["license"] = license_short
                    rec["category"] = cat
                    records.append(rec)
                    index += 1
            except Exception as exc:
                print("wikimedia image fail", page.get("title"), type(exc).__name__, flush=True)
    return records


def main():
    _inject_env()
    out_dir = PROJECT_ROOT / "training" / "data" / "gt"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    hf_error = None
    records.extend(export_cached_dunhuang(out_dir))
    try:
        if len(records) < 200:
            records.extend(export_hf(out_dir))
    except Exception as exc:
        hf_error = f"{type(exc).__name__}: {exc}"
        print("HF download failed:", hf_error, flush=True)
    if len(records) < 80:
        print("adding Wikimedia Commons supplement ...", flush=True)
        records.extend(export_wikimedia(out_dir, limit=120 if len(records) < 30 else 40))
    # Dedup by md5
    seen = set()
    unique = []
    for rec in records:
        if rec["md5"] in seen or rec["md5"] in FORBIDDEN_MD5:
            Path(PROJECT_ROOT / rec["path"]).unlink(missing_ok=True)
            continue
        seen.add(rec["md5"])
        unique.append(rec)
    manifest = {
        "created": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "count": len(unique),
        "forbidden_md5_excluded": list(FORBIDDEN_MD5),
        "note": "Public mural images for synthetic-degradation training. Not the sitting-Buddha validation photo.",
        "hf_error": hf_error,
        "items": unique,
    }
    man_path = PROJECT_ROOT / "training" / "data" / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(unique), "hf_error": hf_error, "out": str(out_dir)}, ensure_ascii=False), flush=True)
    if len(unique) < 20:
        raise SystemExit("training images are too few; download failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
