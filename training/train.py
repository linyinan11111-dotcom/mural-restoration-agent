# -*- coding: utf-8 -*-
"""Train the 2.0 mural inpaint and damage-refine networks on this machine.

Data: public mural images under training/data/gt (see download_data.py) plus
on-the-fly synthetic pits/cracks/holes/stains/weathering. The sitting-Buddha
photo is a held-out validation image only and is never loaded as a training crop.

Usage (official venv, 2.0 project as cwd):
  python training/train.py --stage all --inpaint-steps 4000 --damage-steps 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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
from shibi2.imaging import opencv_inpaint, color_match
from shibi2.nets import MuralInpaintNet, DamageRefineNet
from training.degrade import synthesize

FORBIDDEN_MD5 = {"47fd425dabbafb5394304045383fae3f"}


def _now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def list_gt_images(gt_dir: Path) -> list[Path]:
    files = sorted([p for p in gt_dir.glob("*.jpg")] + [p for p in gt_dir.glob("*.png")])
    kept = []
    for path in files:
        data = path.read_bytes()
        import hashlib
        if hashlib.md5(data).hexdigest() in FORBIDDEN_MD5:
            print("skip forbidden validation image", path.name, flush=True)
            continue
        kept.append(path)
    return kept


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def random_crop(image: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    h, w = image.shape[:2]
    if min(h, w) < size:
        scale = size / min(h, w)
        image = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
    y = int(rng.integers(0, max(1, h - size + 1)))
    x = int(rng.integers(0, max(1, w - size + 1)))
    return image[y:y + size, x:x + size]


class MuralCropDataset(Dataset):
    def __init__(self, paths: list[Path], size: int = 256, seed: int = 0, augment: bool = True):
        self.paths = paths
        self.size = size
        self.augment = augment
        self.seed = seed

    def __len__(self):
        return max(1, len(self.paths)) * 8  # several crops / image per epoch

    def __getitem__(self, index):
        extra = int(time.time() * 1e3) % 100000 if self.augment else 0
        rng = np.random.default_rng(self.seed + index * 9973 + extra)
        path = self.paths[index % len(self.paths)]
        image = load_rgb(path)
        if self.augment and rng.random() < 0.5:
            image = np.ascontiguousarray(np.flip(image, axis=1))
        if self.augment and rng.random() < 0.3:
            k = int(rng.choice([1, 2, 3]))
            image = np.ascontiguousarray(np.rot90(image, k))
        crop, crop_mask = self._crop_with_optional_mask(image, path, rng)
        if crop_mask is not None and float((crop_mask > 0).mean()) >= 0.01 and rng.random() < 0.45:
            dirty, mask, labels = self._apply_official_mask(crop, crop_mask, rng)
        else:
            dirty, mask, labels = synthesize(crop, rng)
        # Guidance: Telea for holes/pits/cracks, colour-match for stain-heavy masks.
        stain_frac = float(((labels == 5) & (mask > 0)).sum()) / max(1, int((mask > 0).sum()))
        if stain_frac >= 0.6:
            guide = color_match(dirty, mask, strength=1.0)
        else:
            guide = opencv_inpaint(dirty, mask, "telea", radius=4)
        # Sometimes train from the degraded pixels themselves (no guidance).
        if rng.random() < 0.2:
            guide = dirty.copy()
        sample = {
            "gt": _to_tensor(crop),
            "dirty": _to_tensor(dirty),
            "guide": _to_tensor(guide),
            "mask": torch.from_numpy((mask > 0).astype(np.float32))[None],
            "labels": torch.from_numpy(labels.astype(np.int64)),
        }
        # Residual prior for the classifier (dark residual-like).
        gray = cv2.cvtColor(dirty, cv2.COLOR_RGB2GRAY).astype(np.float32)
        blur = cv2.medianBlur(gray.astype(np.uint8), 15).astype(np.float32)
        residual = np.clip(blur - gray, 0, 64) / 32.0
        sample["residual"] = torch.from_numpy(residual.astype(np.float32))[None]
        return sample



    def _crop_with_optional_mask(self, image, path: Path, rng):
        mask_path = PROJECT_ROOT / "training" / "data" / "masks" / (path.stem + ".png")
        official = None
        if mask_path.is_file():
            official = np.asarray(Image.open(mask_path).convert("L"))
            if official.shape[:2] != image.shape[:2]:
                official = cv2.resize(official, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        h, w = image.shape[:2]
        size = self.size
        if min(h, w) < size:
            scale = size / min(h, w)
            image = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
            if official is not None:
                official = cv2.resize(official, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            h, w = image.shape[:2]
        y = int(rng.integers(0, max(1, h - size + 1)))
        x = int(rng.integers(0, max(1, w - size + 1)))
        crop = image[y:y + size, x:x + size]
        om = None if official is None else official[y:y + size, x:x + size]
        return crop, om

    def _apply_official_mask(self, crop, official, rng):
        mask = ((official > 127).astype(np.uint8) * 255)
        if not mask.any():
            return synthesize(crop, rng)
        # Treat official holes as paint/plaster loss (real mural damage shapes).
        kind = "plaster_loss" if rng.random() < 0.25 else "paint_loss"
        if kind == "plaster_loss":
            from training.degrade import apply_plaster_loss
            dirty = apply_plaster_loss(crop, mask, rng)
            labels = np.zeros(mask.shape, np.uint8)
            labels[mask > 0] = 3
        else:
            from training.degrade import apply_paint_loss
            dirty = apply_paint_loss(crop, mask, rng)
            labels = np.zeros(mask.shape, np.uint8)
            labels[mask > 0] = 2
        return dirty, mask, labels

def _to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255.0


def edge_map(x: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gray = x.mean(dim=1, keepdim=True)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def inpaint_loss(pred, gt, mask):
    # Higher weight inside the hole; also keep the unmasked region stable.
    l1_hole = (pred - gt).abs() * mask
    l1_valid = (pred - gt).abs() * (1 - mask)
    hole = l1_hole.sum() / mask.sum().clamp(min=1.0)
    valid = l1_valid.mean()
    e_pred, e_gt = edge_map(pred), edge_map(gt)
    edge = ((e_pred - e_gt).abs() * mask).sum() / mask.sum().clamp(min=1.0)
    # Local contrast (texture) inside the mask: match std over 16x16 folds when possible.
    tex = (pred.std(dim=(2, 3)) - gt.std(dim=(2, 3))).abs().mean()
    loss = hole * 1.0 + valid * 0.25 + edge * 0.4 + tex * 0.15
    return loss, {"l1_hole": float(hole.detach()), "l1_valid": float(valid.detach()),
                  "edge": float(edge.detach()), "tex": float(tex.detach())}


def psnr(pred, gt, mask=None):
    if mask is not None:
        # Evaluate on hole pixels; fall back to full image if mask is empty.
        m = mask.expand_as(pred)
        if m.sum() < 16:
            mse = (pred - gt).pow(2).mean()
        else:
            mse = ((pred - gt).pow(2) * m).sum() / m.sum().clamp(min=1.0)
    else:
        mse = (pred - gt).pow(2).mean()
    return float(10 * torch.log10(1.0 / mse.clamp(min=1e-8)))


def pick_device(prefer="auto"):
    if prefer == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    major, minor = torch.cuda.get_device_capability(0)
    if f"sm_{major}{minor}" not in torch.cuda.get_arch_list():
        print("GPU arch not in this PyTorch build, using CPU", flush=True)
        return torch.device("cpu")
    return torch.device("cuda")


def split_paths(paths, val_frac=0.1, seed=13):
    rng = np.random.default_rng(seed)
    order = np.arange(len(paths))
    rng.shuffle(order)
    n_val = max(8, int(round(len(paths) * val_frac))) if len(paths) >= 20 else max(1, len(paths) // 5)
    val = [paths[i] for i in order[:n_val]]
    train = [paths[i] for i in order[n_val:]] or val
    return train, val


def train_inpaint(args, train_paths, val_paths, device):
    run_dir = PROJECT_ROOT / "training" / "runs" / "inpaint"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model = MuralInpaintNet(base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.inpaint_steps))
    train_ds = MuralCropDataset(train_paths, size=args.size, seed=0, augment=True)
    val_ds = MuralCropDataset(val_paths, size=args.size, seed=123, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, args.batch // 2), shuffle=False, num_workers=0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    iterator = iter(train_loader)
    best = {"val_psnr": -1.0, "step": 0}
    history = []
    log_path = run_dir / "log.jsonl"
    t0 = time.time()
    model.train()
    for step in range(1, args.inpaint_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        guide = batch["guide"].to(device)
        gt = batch["gt"].to(device)
        mask = batch["mask"].to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            pred = model(guide, mask)
            loss, parts = inpaint_loss(pred, gt, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        rec = {"stage": "inpaint", "step": step, "loss": float(loss.detach()), **parts,
               "lr": float(opt.param_groups[0]["lr"]), "time": _now()}
        if step % 20 == 0 or step == 1:
            rec["train_psnr_hole"] = psnr(pred.detach().float(), gt, mask)
            print(f"[inpaint {step}/{args.inpaint_steps}] loss={rec['loss']:.4f} "
                  f"hole={parts['l1_hole']:.4f} psnr={rec.get('train_psnr_hole', 0):.2f}", flush=True)
        if step % args.val_every == 0 or step == args.inpaint_steps:
            val = evaluate_inpaint(model, val_loader, device)
            rec.update({f"val_{k}": v for k, v in val.items()})
            print(f"  val psnr_hole={val['psnr_hole']:.2f} l1_hole={val['l1_hole']:.4f}", flush=True)
            ckpt = {
                "state_dict": model.state_dict(),
                "step": step,
                "base": args.base,
                "val_psnr": val["psnr_hole"],
                "val_l1": val["l1_hole"],
                "created": _now(),
                "data_count_train": len(train_paths),
                "data_count_val": len(val_paths),
                "disclaimer": "数字修补网络，不是历史原貌还原。",
            }
            torch.save(ckpt, run_dir / f"step_{step:05d}.pt")
            if val["psnr_hole"] >= best["val_psnr"]:
                best = {"val_psnr": val["psnr_hole"], "step": step, "val_l1": val["l1_hole"]}
                torch.save(ckpt, model_dir / "mural_inpaint.pt")
                torch.save(ckpt, run_dir / "best.pt")
                print(f"  saved best mural_inpaint.pt (psnr_hole={val['psnr_hole']:.2f})", flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        history.append(rec)
    elapsed = time.time() - t0
    summary = {"stage": "inpaint", "steps": args.inpaint_steps, "elapsed_sec": round(elapsed, 1),
               "best": best, "device": str(device), "finished": _now()}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("inpaint done", summary, flush=True)
    return summary


@torch.no_grad()
def evaluate_inpaint(model, loader, device, max_batches=12):
    model.eval()
    holes, l1s, n = [], [], 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        guide = batch["guide"].to(device)
        gt = batch["gt"].to(device)
        mask = batch["mask"].to(device)
        pred = model(guide, mask)
        holes.append(psnr(pred, gt, mask))
        l1s.append(float(((pred - gt).abs() * mask).sum() / mask.sum().clamp(min=1.0)))
        n += 1
    model.train()
    return {"psnr_hole": float(np.mean(holes) if holes else 0), "l1_hole": float(np.mean(l1s) if l1s else 0), "batches": n}


def train_damage(args, train_paths, val_paths, device):
    run_dir = PROJECT_ROOT / "training" / "runs" / "damage"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    n_classes = 8
    model = DamageRefineNet(base=32, n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.damage_steps))
    train_ds = MuralCropDataset(train_paths, size=args.size, seed=7, augment=True)
    val_ds = MuralCropDataset(val_paths, size=args.size, seed=21, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, args.batch // 2), shuffle=False, num_workers=0)
    # Class weights: background is common, stains/weathering need emphasis.
    weights = torch.ones(n_classes, device=device)
    weights[0] = 0.4
    weights[5] = 1.8  # stain (includes synthetic weathering)
    weights[2] = 1.2  # paint_loss
    weights[6] = 1.3  # pits
    iterator = iter(train_loader)
    best = {"val_miou": -1.0, "step": 0}
    log_path = run_dir / "log.jsonl"
    t0 = time.time()
    model.train()
    for step in range(1, args.damage_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        image = batch["dirty"].to(device)
        residual = batch["residual"].to(device)
        labels = batch["labels"].to(device)
        opt.zero_grad(set_to_none=True)
        logits = model(image, residual)
        loss = F.cross_entropy(logits, labels, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        rec = {"stage": "damage", "step": step, "loss": float(loss.detach()),
               "lr": float(opt.param_groups[0]["lr"]), "time": _now()}
        if step % 20 == 0 or step == 1:
            with torch.no_grad():
                pred = logits.argmax(1)
                acc = float((pred == labels).float().mean())
            rec["train_acc"] = acc
            print(f"[damage {step}/{args.damage_steps}] loss={rec['loss']:.4f} acc={acc:.3f}", flush=True)
        if step % args.val_every == 0 or step == args.damage_steps:
            val = evaluate_damage(model, val_loader, device, n_classes)
            rec.update({f"val_{k}": v for k, v in val.items() if k != "per_class"})
            rec["val_per_class"] = val.get("per_class")
            print(f"  val miou={val['miou']:.3f} acc={val['acc']:.3f}", flush=True)
            ckpt = {
                "state_dict": model.state_dict(),
                "step": step,
                "base": 32,
                "n_classes": n_classes,
                "val_miou": val["miou"],
                "val_acc": val["acc"],
                "created": _now(),
                "data_count_train": len(train_paths),
                "data_count_val": len(val_paths),
            }
            torch.save(ckpt, run_dir / f"step_{step:05d}.pt")
            if val["miou"] >= best["val_miou"]:
                best = {"val_miou": val["miou"], "step": step, "val_acc": val["acc"]}
                torch.save(ckpt, model_dir / "damage_refine.pt")
                torch.save(ckpt, run_dir / "best.pt")
                print(f"  saved best damage_refine.pt (miou={val['miou']:.3f})", flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elapsed = time.time() - t0
    summary = {"stage": "damage", "steps": args.damage_steps, "elapsed_sec": round(elapsed, 1),
               "best": best, "device": str(device), "finished": _now()}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("damage done", summary, flush=True)
    return summary


@torch.no_grad()
def evaluate_damage(model, loader, device, n_classes, max_batches=12):
    model.eval()
    inter = np.zeros(n_classes, np.float64)
    union = np.zeros(n_classes, np.float64)
    correct = total = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        logits = model(batch["dirty"].to(device), batch["residual"].to(device))
        pred = logits.argmax(1).cpu().numpy()
        labels = batch["labels"].numpy()
        correct += int((pred == labels).sum())
        total += pred.size
        for c in range(n_classes):
            p, t = pred == c, labels == c
            inter[c] += np.logical_and(p, t).sum()
            union[c] += np.logical_or(p, t).sum()
    model.train()
    ious = [float(inter[c] / union[c]) if union[c] > 0 else 0.0 for c in range(n_classes)]
    # miou over classes that appeared
    present = [i for i, u in enumerate(union) if u > 0]
    miou = float(np.mean([ious[c] for c in present])) if present else 0.0
    return {"miou": miou, "acc": float(correct / max(1, total)), "per_class": ious}


def main():
    parser = argparse.ArgumentParser(description="Train 2.0 mural networks")
    parser.add_argument("--stage", default="all", choices=["inpaint", "damage", "all"])
    parser.add_argument("--inpaint-steps", type=int, default=4000)
    parser.add_argument("--damage-steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--base", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--gt-dir", default=None)
    args = parser.parse_args()
    gt_dir = Path(args.gt_dir) if args.gt_dir else PROJECT_ROOT / "training" / "data" / "gt"
    paths = list_gt_images(gt_dir)
    if len(paths) < 16:
        raise SystemExit(f"需要至少约 16 张公开壁画训练图，当前 {len(paths)}。请先运行 python training/download_data.py")
    train_paths, val_paths = split_paths(paths)
    device = pick_device()
    print(f"device={device} train={len(train_paths)} val={len(val_paths)} "
          f"inpaint_steps={args.inpaint_steps} damage_steps={args.damage_steps}", flush=True)
    report = {"data_train": len(train_paths), "data_val": len(val_paths), "device": str(device),
              "disclaimer": "训练与推理都是数字修补，不是历史原貌或文物定稿。"}
    if args.stage in ("inpaint", "all"):
        report["inpaint"] = train_inpaint(args, train_paths, val_paths, device)
    if args.stage in ("damage", "all"):
        report["damage"] = train_damage(args, train_paths, val_paths, device)
    out = PROJECT_ROOT / "training" / "runs" / "train_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
