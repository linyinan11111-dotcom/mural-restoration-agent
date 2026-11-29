# -*- coding: utf-8 -*-
"""Build portable Windows zip packages for 拾壁 1.0 and 2.0.

Run on the user's machine. Never copies .env, API keys, official data/,
workbench databases, training caches, or oversized optional models.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

OFFICIAL = Path(os.environ.get("SHIBI_OFFICIAL_ROOT", r"D:\lyn\壁画修复agent"))
SHIBI2 = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("SHIBI_PACK_OUT", r"C:\Users\lin\agent-tools\shibi-packages"))
STAGING = OUT / "staging"

DENY_NAME = {
    ".env", ".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache",
    "workbench.sqlite3", "hf_cache", "desktop.log", "desktop.lock",
}
DENY_SUFFIX = {".sqlite3", ".sqlite", ".pyc", ".pyo"}
DENY_DIR_PARTS = {
    ".git", ".venv", "__pycache__", ".pytest_cache", "hf_cache",
    "artifacts", "build", "dist", "data", "training/data", "training/hf_cache",
    "training/runs", ".cache",
}
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([^\s\"']{8,})"),
]
TEXT_SUFFIX = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".ps1", ".cmd", ".bat", ".env", ".example", ".gitignore", ".html", ".js", ".css"}

# Official 1.0 allowlist (relative to official root)
OFFICIAL_FILES = [
    "LICENSE", "README.md", "CHANGELOG.md", "VALIDATION.md", "使用说明.md",
    ".gitignore", ".env.example", "pytest.ini",
    "requirements.txt", "requirements-dev.txt", "requirements-models.txt",
    "models.example.json", "desktop_launcher.py",
    "start.ps1", "start.cmd",
]
OFFICIAL_DIRS = ["mural_agent", "ui", "scripts", "tests", "assets", "图片"]
# 拾壁.exe is a small launcher; official gitignore excludes *.exe from git,
# but it is useful in the portable package.
OFFICIAL_OPTIONAL = ["拾壁.exe"]

FORBIDDEN_MODELS = {
    "qwen-vl", "sd-inpainting", "controlnet-inpaint", "sam2", "lpips",
}


def is_denied(path: Path, root: Path) -> bool:
    name = path.name
    if name in DENY_NAME or name.endswith(".sqlite3"):
        return True
    if path.suffix.lower() in DENY_SUFFIX:
        return True
    try:
        rel = path.relative_to(root).as_posix().lower()
    except ValueError:
        rel = path.as_posix().lower()
    if rel == ".env" or rel.endswith("/.env"):
        return True
    parts = set(path.relative_to(root).parts) if path.is_relative_to(root) else set(path.parts)
    if parts & {".git", ".venv", "__pycache__", ".pytest_cache", "hf_cache", "artifacts", "build", "dist"}:
        return True
    # official / 2.0 data dir
    rel_parts = path.relative_to(root).parts if path.is_relative_to(root) else ()
    if rel_parts and rel_parts[0] in {"data", "datasets", "demos"}:
        return True
    if "hf_cache" in rel or "training/data" in rel or "training/runs" in rel or "training/hf_cache" in rel:
        return True
    return False


def copy_file(src: Path, dest: Path, root_for_deny: Path):
    if is_denied(src, root_for_deny):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return True


def copy_tree(src_dir: Path, dest_dir: Path, root_for_deny: Path):
    n = 0
    for src in src_dir.rglob("*"):
        if src.is_dir():
            continue
        rel = src.relative_to(src_dir)
        if is_denied(src, root_for_deny) or is_denied(src, src_dir):
            continue
        # skip huge or obvious junk
        if src.suffix.lower() in {".pt", ".pth", ".safetensors", ".ckpt", ".bin"} and "models" not in src.parts:
            # 1.0 source tree shouldn't have stray weights; skip to be safe
            if src.stat().st_size > 10_000_000:
                print("skip large weight outside models/", src)
                continue
        dest = dest_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        n += 1
    return n


def audit_tree(root: Path) -> list[str]:
    problems = []
    for path in root.rglob("*"):
        if path.is_dir():
            if path.name in {".env", ".git", ".venv", "hf_cache"} or path.name.endswith(".sqlite3"):
                problems.append(f"denied dir: {path.relative_to(root)}")
            continue
        rel = path.relative_to(root).as_posix()
        low = rel.lower()
        if path.name == ".env" or low.endswith("/.env") or path.name.endswith(".sqlite3"):
            problems.append(f"denied file: {rel}")
        if "hf_cache" in low or "workbench.sqlite" in low:
            problems.append(f"denied path: {rel}")
        if "qwen-vl" in low or "sd-inpainting" in low or "controlnet-inpaint" in low or "/sam2" in low or low.startswith("sam2"):
            problems.append(f"oversized optional model packed: {rel}")
        if low.startswith("data/") or "/sessions/" in low or low.startswith("demos/"):
            problems.append(f"runtime/output path packed: {rel}")
        if path.suffix.lower() in TEXT_SUFFIX and path.stat().st_size < 2_000_000:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    # allow documentation that only mentions the pattern name, not a real key
                    snippet = pat.search(text).group(0)
                    if snippet.startswith("sk-") and len(snippet) > 12:
                        problems.append(f"possible secret in {rel}")
    return problems


def zip_dir(src: Path, dest_zip: Path):
    if dest_zip.exists():
        dest_zip.unlink()
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for path in src.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(src).as_posix())


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(staging: Path, name: str, extra: dict) -> dict:
    files = []
    total = 0
    for path in staging.rglob("*"):
        if path.is_file():
            n = path.stat().st_size
            total += n
            files.append({"path": path.relative_to(staging).as_posix(), "bytes": n})
    info = {
        "package": name,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "file_count": len(files),
        "bytes": total,
        "mb": round(total / 1024 / 1024, 1),
        "disclaimer": "所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。",
        **extra,
        "files": files,
    }
    (staging / "PACKAGE_MANIFEST.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def pack_1_0():
    staging = STAGING / "shibi-1.0"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    pkg = Path(__file__).resolve().parent
    # docs and launchers
    shutil.copy2(pkg / "README-1.0.md", staging / "使用说明.md")
    shutil.copy2(pkg / "start-1.0.ps1", staging / "start.ps1")
    shutil.copy2(pkg / "start-1.0.cmd", staging / "start.cmd")
    for rel in OFFICIAL_FILES:
        src = OFFICIAL / rel
        if src.is_file():
            # do not overwrite our portable start scripts
            if rel in {"start.ps1", "start.cmd"}:
                # keep a copy of the original official starters
                copy_file(src, staging / "official-start" / rel, OFFICIAL)
            else:
                copy_file(src, staging / rel, OFFICIAL)
    for rel in OFFICIAL_OPTIONAL:
        src = OFFICIAL / rel
        if src.is_file() and src.stat().st_size < 50_000_000:
            copy_file(src, staging / rel, OFFICIAL)
    for d in OFFICIAL_DIRS:
        src = OFFICIAL / d
        if src.is_dir():
            copy_tree(src, staging / d, OFFICIAL)
    # LaMa only
    lama = OFFICIAL / "models" / "big-lama.pt"
    if lama.is_file():
        copy_file(lama, staging / "models" / "big-lama.pt", lama.parent.parent)
        (staging / "models" / "README.txt").write_text(
            "本包只附带 big-lama.pt（大洞修补）。\n"
            "Qwen-VL、Stable Diffusion、ControlNet、SAM 2 体积过大，请使用已有官方 models 目录，或按仓库 scripts 自行下载。\n"
            "不要把 API 密钥放进本目录后再分发。\n",
            encoding="utf-8",
        )
    info = write_manifest(staging, "shibi-1.0-windows-portable", {
        "based_on": "official working tree at D:\\lyn\\壁画修复agent",
        "git_commit_intended": "0eb05eb (plus uncommitted color enhance + full_clean present on this machine)",
        "includes_uncommitted": ["color enhance", "full_clean whole-image cleanup"],
        "includes_lama": (staging / "models" / "big-lama.pt").is_file(),
        "self_contained": False,
        "needs": ["Python 3.11+", "optional GPU PyTorch for LaMa"],
        "excluded": [".env", "data/", "workbench.sqlite3", ".venv", "Qwen/SD/ControlNet/SAM weights", "artifacts/", "dist/"],
    })
    problems = audit_tree(staging)
    return staging, info, problems


def pack_2_0():
    staging = STAGING / "shibi-2.0"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    pkg = Path(__file__).resolve().parent
    shutil.copy2(pkg / "README-2.0.md", staging / "使用说明.md")
    shutil.copy2(pkg / "start-2.0.ps1", staging / "start.ps1")
    shutil.copy2(pkg / "start-2.0.cmd", staging / "start.cmd")
    shutil.copy2(pkg / "setup-2.0.ps1", staging / "setup.ps1")
    shutil.copy2(pkg / "requirements-desktop.txt", staging / "requirements-desktop.txt")
    if (SHIBI2 / "requirements.txt").is_file():
        shutil.copy2(SHIBI2 / "requirements.txt", staging / "requirements.txt")
    if (SHIBI2 / "README.md").is_file():
        shutil.copy2(SHIBI2 / "README.md", staging / "README.md")
    if (SHIBI2 / ".gitignore").is_file():
        shutil.copy2(SHIBI2 / ".gitignore", staging / ".gitignore")
    if (SHIBI2 / ".env.example").is_file():
        shutil.copy2(SHIBI2 / ".env.example", staging / ".env.example")
    copy_tree(SHIBI2 / "shibi2", staging / "shibi2", SHIBI2)
    if (SHIBI2 / "ui").is_dir():
        copy_tree(SHIBI2 / "ui", staging / "ui", SHIBI2)
    if (SHIBI2 / "scripts").is_dir():
        copy_tree(SHIBI2 / "scripts", staging / "scripts", SHIBI2)
    if (SHIBI2 / "_vendor").is_dir():
        copy_tree(SHIBI2 / "_vendor", staging / "_vendor", SHIBI2)
    # sample image only (not training data)
    sample = SHIBI2 / "samples" / "original.jpg"
    if sample.is_file():
        copy_file(sample, staging / "samples" / "original.jpg", SHIBI2)
    # trained weights + lama
    for name in ("mural_inpaint.pt", "damage_refine.pt"):
        src = SHIBI2 / "models" / name
        if not src.is_file():
            raise SystemExit(f"missing trained weight: {src}")
        copy_file(src, staging / "models" / name, SHIBI2)
    lama_src = SHIBI2 / "models" / "big-lama.pt"
    if not lama_src.is_file():
        lama_src = OFFICIAL / "models" / "big-lama.pt"
    if lama_src.is_file():
        copy_file(lama_src, staging / "models" / "big-lama.pt", lama_src.parent.parent)
    # tiny training scripts without data
    if (SHIBI2 / "training" / "README.md").is_file():
        dest = staging / "training"
        dest.mkdir(exist_ok=True)
        shutil.copy2(SHIBI2 / "training" / "README.md", dest / "README.md")
        for name in ("train.py", "degrade.py", "download_data.py", "__init__.py"):
            src = SHIBI2 / "training" / name
            if src.is_file():
                shutil.copy2(src, dest / name)
    (staging / "models" / "README.txt").write_text(
        "mural_inpaint.pt 与 damage_refine.pt 是 2.0 已训练权重。\n"
        "big-lama.pt 用于较大空洞，来自官方 LaMa 权重的副本。\n"
        "不要把 API 密钥放进本目录后再分发。\n",
        encoding="utf-8",
    )
    info = write_manifest(staging, "shibi-2.0-windows-portable", {
        "includes_weights": ["models/mural_inpaint.pt", "models/damage_refine.pt", "models/big-lama.pt"],
        "self_contained": False,
        "needs": ["Python 3.11+ or an existing 拾壁 1.0 .venv", "PyTorch for mural net and LaMa"],
        "excluded": [".env", "data/", "demos/", "training/data", "training/hf_cache", "training/runs", "Qwen/SD/SAM"],
        "includes_scripts": (staging / "scripts").is_dir(),
    })
    problems = audit_tree(staging)
    return staging, info, problems


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    only = None
    if argv:
        token = argv[0].strip().lower()
        if token in {"1", "1.0"}:
            only = "1.0"
        elif token in {"2", "2.0"}:
            only = "2.0"
        else:
            raise SystemExit("usage: build_packages.py [1.0|2.0]")
    if not OFFICIAL.is_dir():
        raise SystemExit(f"official project not found: {OFFICIAL}")
    if not SHIBI2.is_dir():
        raise SystemExit(f"2.0 project not found: {SHIBI2}")
    OUT.mkdir(parents=True, exist_ok=True)
    reports = {}
    jobs = (("shibi-1.0-windows-portable", pack_1_0), ("shibi-2.0-windows-portable", pack_2_0))
    if only:
        jobs = tuple((n, fn) for n, fn in jobs if only in n)
    for name, fn in jobs:
        print("packing", name, flush=True)
        staging, info, problems = fn()
        if problems:
            print("AUDIT FAILED", name)
            for p in problems:
                print(" -", p)
            raise SystemExit(2)
        zpath = OUT / f"{name}.zip"
        print("zipping", zpath, flush=True)
        zip_dir(staging, zpath)
        # audit zip names too
        with zipfile.ZipFile(zpath) as zf:
            for item in zf.namelist():
                low = item.replace("\\", "/").lower()
                if low.endswith("/.env") or low == ".env" or "hf_cache" in low or low.endswith(".sqlite3"):
                    raise SystemExit(f"zip contains denied path: {item}")
        info["zip"] = str(zpath)
        info["zip_bytes"] = zpath.stat().st_size
        info["zip_mb"] = round(zpath.stat().st_size / 1024 / 1024, 1)
        info["sha256"] = file_sha256(zpath)
        reports[name] = {k: v for k, v in info.items() if k != "files"}
        print(f"OK {name} zip {info['zip_mb']} MB sha256={info['sha256'][:16]}...", flush=True)
    report_path = OUT / "build_report.json"
    report_path.write_text(json.dumps({
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "disclaimer": "所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。",
        "packages": reports,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", report_path, flush=True)
    print(json.dumps(reports, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
