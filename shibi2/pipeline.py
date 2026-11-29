# -*- coding: utf-8 -*-
"""Session-level pipeline used by the desktop UI and the headless CLI."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional
import json
import re
import time

import numpy as np
from PIL import Image

from . import detect as detect_mod
from .config import Settings
from .enhance import COLOR_ENHANCE_NOTE, enhance_color
from .imaging import downscale_preview, load_rgb, make_difference, save_rgb
from .lama import LamaBackend
from .mural_inpaint import MuralInpaintBackend
from .damage_refine import DamageRefineBackend
from .legend import labels_to_color
from .planner import build_plan
from .providers import create_provider, list_providers
from .providers.base import InpaintUnsupported
from .restore import restore_local

Progress = Optional[Callable[[str, int], None]]
HISTORY_LIMIT = 48  # enough for 20 detect+restore rounds plus enhance and an "open" snapshot


def safe_error(exc: BaseException) -> str:
    """Describe a failure without leaking secrets that may appear in HTTP errors."""
    text = f"{type(exc).__name__}: {exc}"
    text = re.sub(r"(?i)(bearer\s+)\S+", r"\1***", text)
    text = re.sub(r"(?i)(api[_-]?key\s*[=:]\s*)\S+", r"\1***", text)
    text = re.sub(r"(?i)sk-[A-Za-z0-9_\-]{8,}", "sk-***", text)
    return text


class Session:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.lama = LamaBackend(self.settings)
        self.mural = MuralInpaintBackend(self.settings)
        self.damage_net = DamageRefineBackend(self.settings)
        self.original: np.ndarray | None = None
        self.work: np.ndarray | None = None
        self.detect_base: np.ndarray | None = None
        self.source_path: Path | None = None
        self.labels: np.ndarray | None = None
        self.labels_applied = False
        self.manual_labels: np.ndarray | None = None
        self.manual_erase: np.ndarray | None = None
        self.color_advice: dict = {}
        self.plan: dict = {}
        self.restore_meta: dict = {}
        self.detect_meta: dict = {}
        self.work_dir: Path | None = None
        self.cycle = 0  # completed repair rounds
        self.history: list[dict] = []
        self.auto_iterate: dict = {"active": False, "round": 0, "total": 0, "cancelled": False, "status": "", "rounds": []}

    def _progress(self, progress: Progress, message: str, pct: int):
        if progress:
            progress(message, pct)

    def _new_work(self, stem: str) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        folder = self.settings.data_dir / "sessions" / f"{stamp}-{stem}"
        folder.mkdir(parents=True, exist_ok=True)
        self.work_dir = folder
        return folder

    def current_image(self) -> np.ndarray | None:
        return self.work if self.work is not None else self.original

    @property
    def restored(self) -> np.ndarray | None:
        return self.work if self.cycle > 0 else None

    @property
    def enhanced(self) -> np.ndarray | None:
        if self.history and self.history[-1].get("kind") == "enhance":
            return self.work
        return None

    def _snapshot(self, kind: str) -> dict:
        return {
            "kind": kind,
            "cycle": self.cycle,
            "work": None if self.work is None else self.work.copy(),
            "detect_base": None if self.detect_base is None else self.detect_base.copy(),
            "labels": None if self.labels is None else self.labels.copy(),
            "labels_applied": self.labels_applied,
            "manual_labels": None if self.manual_labels is None else self.manual_labels.copy(),
            "manual_erase": None if self.manual_erase is None else self.manual_erase.copy(),
            "color_advice": dict(self.color_advice or {}),
            "plan": dict(self.plan or {}),
            "detect_meta": dict(self.detect_meta or {}),
            "restore_meta": dict(self.restore_meta or {}),
        }

    def _load_snapshot(self, snap: dict):
        self.cycle = int(snap.get("cycle") or 0)
        self.work = None if snap.get("work") is None else snap["work"].copy()
        self.detect_base = None if snap.get("detect_base") is None else snap["detect_base"].copy()
        self.labels = None if snap.get("labels") is None else snap["labels"].copy()
        self.labels_applied = bool(snap.get("labels_applied"))
        self.manual_labels = None if snap.get("manual_labels") is None else snap["manual_labels"].copy()
        self.manual_erase = None if snap.get("manual_erase") is None else snap["manual_erase"].copy()
        self.color_advice = dict(snap.get("color_advice") or {})
        self.plan = dict(snap.get("plan") or {})
        self.detect_meta = dict(snap.get("detect_meta") or {})
        self.restore_meta = dict(snap.get("restore_meta") or {})
        self._write_view_files()

    def _push(self, kind: str):
        self.history.append(self._snapshot(kind))
        if len(self.history) > HISTORY_LIMIT:
            self.history = [self.history[0]] + self.history[-(HISTORY_LIMIT - 1):]

    def open_path(self, path) -> dict:
        path = Path(path)
        image = load_rgb(path)
        self.original = image
        self.work = image.copy()
        self.detect_base = image.copy()
        self.source_path = path
        self.labels = None
        self.labels_applied = False
        self.manual_labels = None
        self.manual_erase = None
        self.plan = {}
        self.color_advice = {}
        self.restore_meta = {}
        self.detect_meta = {}
        self.cycle = 0
        folder = self._new_work(path.stem)
        save_rgb(folder / "original.png", image)
        save_rgb(folder / "current.png", image)
        self.history = []
        self.auto_iterate = {"active": False, "round": 0, "total": 0, "cancelled": False, "status": "", "rounds": []}
        self._push("open")
        return self.public_state()


    def _resize_label_map(self, arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
        if arr.shape[:2] == target_shape:
            return arr
        return np.asarray(
            Image.fromarray(arr).resize((target_shape[1], target_shape[0]), Image.Resampling.NEAREST)
        )

    def _record_manual_paint(self, painted: np.ndarray) -> None:
        shape = painted.shape[:2]
        if self.manual_labels is None or self.manual_labels.shape != shape:
            base = np.zeros(shape, dtype=np.uint8) if self.manual_labels is None else self._resize_label_map(self.manual_labels, shape)
            self.manual_labels = base
        self.manual_labels = detect_mod.apply_manual(self.manual_labels, painted, mode="merge")
        if self.manual_erase is not None:
            erase = self._resize_label_map(self.manual_erase, shape)
            erase[painted > 0] = 0
            self.manual_erase = erase

    def _record_manual_erase(self, erase_mask: np.ndarray) -> None:
        shape = erase_mask.shape[:2]
        if self.manual_erase is None or self.manual_erase.shape != shape:
            base = np.zeros(shape, dtype=np.uint8) if self.manual_erase is None else self._resize_label_map(self.manual_erase, shape)
            self.manual_erase = base
        self.manual_erase[erase_mask > 0] = 255
        if self.manual_labels is not None:
            labels = self._resize_label_map(self.manual_labels, shape)
            labels[erase_mask > 0] = 0
            self.manual_labels = labels

    def _apply_manual_overrides(self, labels: np.ndarray) -> tuple[np.ndarray, dict]:
        """Re-apply hand-painted classes and erasures after a fresh auto detect."""
        out = labels
        painted_px = 0
        erased_px = 0
        shape = labels.shape[:2]
        if self.manual_labels is not None and (self.manual_labels > 0).any():
            painted = self._resize_label_map(self.manual_labels, shape)
            painted_px = int((painted > 0).sum())
            out = detect_mod.apply_manual(out, painted, mode="merge")
        if self.manual_erase is not None and (self.manual_erase > 0).any():
            erased = self._resize_label_map(self.manual_erase, shape)
            erased_px = int((erased > 0).sum())
            out = detect_mod.erase_labels(out, erased)
        return out, {"painted_pixels": painted_px, "erased_pixels": erased_px, "kept": bool(painted_px or erased_px)}

    def detect(self, use_api: bool = True, strength: float = 0.70, progress: Progress = None) -> dict:
        if self.original is None or self.work is None:
            raise RuntimeError("请先打开图像。")
        base = self.work
        self.detect_base = base.copy()
        source = "original" if self.cycle == 0 else f"round{self.cycle}_result"
        self._progress(progress, f"开始识别缺损（对象：{'最初原图' if self.cycle == 0 else '上一轮修复结果'}）…", 5)
        labels, local_meta = detect_mod.detect_local(base, strength=strength, progress=progress)
        local_stats = dict(local_meta.get("stats") or {})
        local_fraction = float(local_meta.get("masked_fraction") or 0)
        if self.work_dir:
            maps_local = detect_mod.render_maps(base, labels)
            save_rgb(self.work_dir / "damage_color_local.png", maps_local["color"])
            save_rgb(self.work_dir / "damage_overlay_local.jpg", maps_local["overlay"])
        vision = None
        vision_error = None
        provider = create_provider(self.settings) if use_api else None
        if use_api and provider is None:
            vision_error = "未配置可用的 API key，已仅用本地检测。本地检测包含密布小坑，不依赖少量框。"
        elif provider is not None:
            try:
                self._progress(progress, "正在调用 API 识别缺损与色彩建议…", 60)
                preview, scale = downscale_preview(base, 1024)
                result = provider.analyze_damage(base, preview=preview, scale=scale)
                vision = result.to_dict()
                labels, fuse_meta = detect_mod.fuse_vision(base, labels, vision, scale)
                local_meta["fusion"] = fuse_meta
                local_meta["vision_summary"] = result.summary
                local_meta["vision_items"] = len(result.items)
                local_meta["vision_model"] = result.model
                local_meta["vision_provider"] = result.provider
            except Exception as exc:
                vision_error = f"API 识别失败（{safe_error(exc)}），已仅保留本地检测结果。"
        if self.damage_net.available():
            try:
                self._progress(progress, "正在用壁画缺损分类网络校正污渍/风化…", 80)
                labels, refine_meta = self.damage_net.refine(base, labels)
                local_meta["damage_refine"] = refine_meta
            except Exception as exc:
                local_meta["damage_refine"] = {"used": False, "error": safe_error(exc)}
        advice = detect_mod.suggest_color(base, vision)
        labels, manual_meta = self._apply_manual_overrides(labels)
        fused_maps = detect_mod.render_maps(base, labels)
        self.labels = labels
        self.labels_applied = False
        self.color_advice = advice
        self.plan = {}
        self.detect_meta = {
            "source": source,
            "cycle_completed": self.cycle,
            "next_round": self.cycle + 1,
            "local_stats": local_stats,
            "fused_stats": fused_maps["stats"],
            "masked_fraction_local": local_fraction,
            "masked_fraction_fused": fused_maps["masked_fraction"],
            "vision_error": vision_error,
            "used_api": bool(vision),
            "vision_items": (local_meta.get("vision_items") if vision else 0) or 0,
            "vision_model": local_meta.get("vision_model"),
            "vision_provider": local_meta.get("vision_provider"),
            "vision_summary": local_meta.get("vision_summary") or "",
            "fusion": local_meta.get("fusion") or {},
            "damage_refine": local_meta.get("damage_refine") or {},
            "manual": manual_meta,
        }
        self._write_view_files()
        if self.work_dir:
            round_dir = self.work_dir / "rounds" / f"{self.cycle + 1:02d}_detect"
            round_dir.mkdir(parents=True, exist_ok=True)
            save_rgb(round_dir / "detect_base.jpg", base)
            save_rgb(round_dir / "damage_color.png", fused_maps["color"])
            save_rgb(round_dir / "damage_overlay.jpg", fused_maps["overlay"])
            if (self.work_dir / "damage_color_local.png").exists():
                Image.open(self.work_dir / "damage_color_local.png").save(round_dir / "damage_color_local.png")
            Image.fromarray(labels).save(round_dir / "damage_labels.png")
            (round_dir / "detect_meta.json").write_text(
                json.dumps(self.detect_meta, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            (round_dir / "color_advice.json").write_text(json.dumps(advice, ensure_ascii=False, indent=2), encoding="utf-8")
            (self.work_dir / "detect_meta.json").write_text(
                json.dumps(self.detect_meta, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            (self.work_dir / "color_advice.json").write_text(json.dumps(advice, ensure_ascii=False, indent=2), encoding="utf-8")
        self._push("detect")
        self._progress(progress, "缺损识别完成。可继续修复，也可在修复后再识别下一轮。", 100)
        return self.public_state()

    def apply_painted_color_map(self, color_image: np.ndarray | None = None, mode: str = "merge", eraser: np.ndarray | None = None) -> dict:
        if self.original is None or self.work is None:
            raise RuntimeError("请先打开图像，再手绘并合并到缺损图。")
        target_shape = self.work.shape[:2]

        def _resize_map(arr: np.ndarray) -> np.ndarray:
            if arr.shape[:2] == target_shape:
                return arr
            return np.asarray(
                Image.fromarray(arr).resize((target_shape[1], target_shape[0]), Image.Resampling.NEAREST)
            )

        painted = None
        if color_image is not None:
            if color_image.ndim == 3:
                painted = detect_mod.color_to_labels(color_image)
            else:
                painted = np.asarray(color_image)
            painted = _resize_map(painted)

        erase_mask = None
        if eraser is not None:
            erase_mask = detect_mod.erase_mask_from_image(eraser)
            erase_mask = _resize_map(erase_mask)

        has_paint = painted is not None and bool((painted > 0).any())
        has_erase = erase_mask is not None and bool((erase_mask > 0).any())
        if not has_paint and not has_erase:
            raise RuntimeError("还没有新的笔迹可合并。请先选择缺损类型在图上涂抹，或用橡皮涂掉要清除的区域。")
        if has_erase and not has_paint and self.labels is None:
            raise RuntimeError("还没有缺损图可擦除，请先识别或先画出缺损。")

        if has_paint:
            if self.labels is None or mode == "replace":
                self.labels = painted
            else:
                self.labels = detect_mod.apply_manual(self.labels, painted, mode="merge")
            if mode == "replace":
                self.manual_labels = painted.copy()
                self.manual_erase = None
            else:
                self._record_manual_paint(painted)
        if has_erase:
            self.labels = detect_mod.erase_labels(self.labels, erase_mask)
            self._record_manual_erase(erase_mask)

        self.labels_applied = False
        self.plan = {}
        if self.detect_base is None:
            self.detect_base = self.work.copy()
        self._write_view_files()
        self._push("paint")
        return self.public_state()

    def erase(self, eraser: np.ndarray) -> dict:
        if self.labels is None:
            raise RuntimeError("还没有缺损图。")
        if eraser.shape[:2] != self.labels.shape:
            eraser = np.asarray(Image.fromarray(eraser).resize((self.labels.shape[1], self.labels.shape[0]), Image.Resampling.NEAREST))
        self.labels = detect_mod.erase_labels(self.labels, eraser)
        self.labels_applied = False
        self._record_manual_erase(detect_mod.erase_mask_from_image(eraser) if eraser.ndim == 3 else eraser)
        self._write_view_files()
        return self.public_state()

    def propose(self, use_api: bool = True, progress: Progress = None) -> dict:
        if self.work is None or self.labels is None:
            raise RuntimeError("请先识别或手绘缺损。")
        self._progress(progress, "正在生成修改建议…", 20)
        if not self.color_advice:
            self.color_advice = detect_mod.suggest_color(self.work, None)
        available = {"lama": self.lama.available(), "mural": self.mural.available(), "telea": True, "ns": True, "color": True}
        provider = create_provider(self.settings) if use_api else None
        self.plan = build_plan(self.labels, available, self.color_advice, provider=provider, image=self.work)
        if self.work_dir:
            (self.work_dir / "plan.json").write_text(json.dumps(self.plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            round_dir = self.work_dir / "rounds" / f"{self.cycle + 1:02d}_detect"
            if round_dir.exists():
                (round_dir / "plan.json").write_text(json.dumps(self.plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        self._progress(progress, "修改建议已就绪", 100)
        return self.public_state()

    def restore(self, path: str = "local", progress: Progress = None) -> dict:
        if self.work is None or self.labels is None:
            raise RuntimeError("请先识别或手绘缺损。")
        base = self.work
        api_note = None
        if path == "api":
            provider = create_provider(self.settings)
            if provider is None:
                api_note = "未配置 API，已回退到本地分类修复。"
            else:
                try:
                    self._progress(progress, "正在尝试 API 修补…", 15)
                    result, meta = provider.inpaint(base, self.labels, labels_to_color(self.labels))
                    return self._commit_restore(result, {**meta, "path": "api"}, base, progress)
                except InpaintUnsupported as exc:
                    api_note = str(exc)
                except Exception as exc:
                    api_note = f"API 修补失败（{safe_error(exc)}），已回退到本地分类修复。"
        self._progress(progress, "正在按类型调用本地修复模型…", 20)
        result, meta = restore_local(base, self.labels, lama=self.lama, mural=self.mural, progress=progress)
        if api_note:
            meta["api_fallback"] = api_note
        return self._commit_restore(result, meta, base, progress)

    def _commit_restore(self, result: np.ndarray, meta: dict, previous: np.ndarray, progress: Progress) -> dict:
        self.cycle += 1
        self.work = result
        self.labels_applied = True
        self.restore_meta = {**meta, "cycle": self.cycle, "disclaimer": "对照片做数字修补，不是历史原貌或文物定稿。"}
        self._write_view_files(previous=previous)
        if self.work_dir:
            round_dir = self.work_dir / "rounds" / f"{self.cycle:02d}_restore"
            round_dir.mkdir(parents=True, exist_ok=True)
            save_rgb(round_dir / "previous.jpg", previous)
            save_rgb(round_dir / "restored.jpg", result)
            save_rgb(round_dir / "diff_vs_previous.jpg", make_difference(previous, result))
            if self.original is not None:
                save_rgb(round_dir / "diff_vs_original.jpg", make_difference(self.original, result))
            (round_dir / "restore_meta.json").write_text(
                json.dumps(self.restore_meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )
        self._push("restore")
        self._progress(progress, f"第 {self.cycle} 轮修复完成。可对当前结果再次识别并修复。", 100)
        return self.public_state()

    def enhance(self, strength: float | None = None, progress: Progress = None) -> dict:
        if self.work is None or self.original is None:
            raise RuntimeError("请先打开图像。")
        base = self.work
        if strength is None:
            strength = float((self.color_advice or {}).get("strength") or 0.35)
        self._progress(progress, f"正在做色彩增强（强度 {strength:.2f}）…", 40)
        enhanced = enhance_color(base, strength)
        self.work = enhanced
        if self.work_dir:
            save_rgb(self.work_dir / "enhanced.jpg", enhanced)
            save_rgb(self.work_dir / "diff_enhanced.jpg", make_difference(self.original, enhanced))
        self._write_view_files()
        self._push("enhance")
        self._progress(progress, COLOR_ENHANCE_NOTE, 100)
        return self.public_state()

    def undo_enhance(self) -> dict:
        """Back up to the last non-enhance snapshot, or the previous step."""
        return self.undo()

    def undo(self) -> dict:
        if len(self.history) <= 1:
            raise RuntimeError("没有可撤销的步骤。")
        self.history.pop()
        self._load_snapshot(self.history[-1])
        return self.public_state()

    def revert_to_original(self) -> dict:
        """Restore the immutable first original, dropping later rounds."""
        if self.original is None:
            raise RuntimeError("请先打开图像。")
        open_snap = next((item for item in self.history if item.get("kind") == "open"), None)
        if open_snap is not None:
            self.history = [open_snap]
            self._load_snapshot(open_snap)
            self.auto_iterate = {"active": False, "round": 0, "total": 0, "cancelled": False, "status": "已恢复到最初原图。", "rounds": []}
            return self.public_state()
        self.work = self.original.copy()
        self.detect_base = self.original.copy()
        self.labels = None
        self.labels_applied = False
        self.manual_labels = None
        self.manual_erase = None
        self.plan = {}
        self.color_advice = {}
        self.restore_meta = {}
        self.detect_meta = {}
        self.cycle = 0
        self.history = []
        self._push("open")
        self._write_view_files()
        self.auto_iterate = {"active": False, "round": 0, "total": 0, "cancelled": False, "status": "已恢复到最初原图。", "rounds": []}
        return self.public_state()

    def one_click(self, use_api: bool = True, do_color: bool = True, strength: float = 0.70, progress: Progress = None) -> dict:
        if self.work is None:
            raise RuntimeError("请先打开图像。")
        if self.labels is None or self.labels_applied:
            self.detect(use_api=use_api, strength=strength, progress=progress)
        self.propose(use_api=use_api, progress=progress)
        self.restore(path="local", progress=progress)
        apply_color = do_color
        color_strength = None
        if self.plan:
            apply_color = bool(self.plan.get("color", {}).get("apply", do_color)) and do_color
            color_strength = self.plan.get("color", {}).get("strength")
        if apply_color:
            self.enhance(strength=color_strength, progress=progress)
        return self.public_state()

    def _public_detect(self) -> dict:
        meta = self.detect_meta or {}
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

    def iterate_rounds(
        self,
        rounds: int = 10,
        use_api: bool = True,
        strength: float = 0.70,
        color_each: bool = False,
        do_color_last: bool = True,
        progress: Progress = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        on_round: Optional[Callable] = None,
    ) -> dict:
        """Run N detect → plan → local restore cycles (same path as the CLI iterate command).

        Pixel repair always uses local model routing. API is used for vision/planning
        when use_api is true; a failed API call falls back to local detect/plan and
        continues rather than aborting the remaining rounds. Color enhancement runs
        on the last completed planned round only, unless color_each is set.
        """
        if self.original is None or self.work is None:
            raise RuntimeError("请先打开图像，再开始 AI 自动修复。")
        total = max(1, int(rounds))
        self.auto_iterate = {
            "active": True,
            "round": 0,
            "total": total,
            "cancelled": False,
            "status": f"准备开始 AI 自动修复 1/{total}…",
            "rounds": [],
            "use_api": bool(use_api),
            "color_each": bool(color_each),
            "do_color_last": bool(do_color_last),
        }

        def cancelled() -> bool:
            return bool(should_cancel and should_cancel())

        def stop_now(index: int, started: bool) -> dict:
            done = index - 1 if not started else index
            msg = f"已停止。完成 {max(0, done)}/{total} 轮，未继续后面的轮次。"
            if not started and index == 1:
                msg = "已在开始前停止，没有执行任何一轮。"
            self.auto_iterate.update(active=False, cancelled=True, status=msg)
            self._progress(progress, msg, int(100 * max(0, done) / total) if total else 100)
            return self.public_state()

        def report_progress(index: int, message: str, pct: int):
            overall = int(((index - 1) + max(0, min(100, pct)) / 100.0) * 100 / total)
            self.auto_iterate["round"] = index
            self.auto_iterate["status"] = f"{index}/{total}：{message}"
            self._progress(progress, f"AI 自动修复 {index}/{total}：{message}", overall)

        for index in range(1, total + 1):
            if cancelled():
                return stop_now(index, started=False)
            self.auto_iterate.update(active=True, round=index, status=f"{index}/{total}：正在识别…")
            try:
                report_progress(index, "正在做 AI 识别（API 视觉 + 本地检测）…", 5)
                self.detect(use_api=use_api, strength=strength, progress=lambda m, p, i=index: report_progress(i, m, int(p * 0.45)))
                if on_round:
                    on_round(index, total, self.public_state(), None)
                if cancelled():
                    return stop_now(index, started=False)
                report_progress(index, "正在生成修复建议…", 50)
                try:
                    self.propose(use_api=use_api, progress=lambda m, p, i=index: report_progress(i, m, 50 + int(p * 0.1)))
                except Exception as exc:
                    # Planning should already fall back internally; keep going if it still raises.
                    self.plan = dict(self.plan or {})
                    self.plan["api_error"] = f"规划失败（{safe_error(exc)}），已继续用本地流程。"
                if cancelled():
                    return stop_now(index, started=False)
                report_progress(index, "正在用本机模型做像素修补…", 60)
                self.restore(path="local", progress=lambda m, p, i=index: report_progress(i, m, 60 + int(p * 0.30)))
                did_color = False
                is_last = index == total
                if color_each or (is_last and do_color_last):
                    if cancelled():
                        return stop_now(index, started=True)
                    report_progress(index, "正在做色彩增强（仅本轮）…" if is_last and not color_each else "正在做色彩增强…", 92)
                    self.enhance(progress=lambda m, p, i=index: report_progress(i, m, 92 + int(p * 0.08)))
                    did_color = True
            except Exception as exc:
                note = f"第 {index}/{total} 轮出错（{safe_error(exc)}），已跳过本轮并继续。"
                self.auto_iterate.setdefault("rounds", []).append({
                    "round": index,
                    "error": note,
                    "detect": self._public_detect(),
                })
                self.auto_iterate["status"] = note
                self._progress(progress, note, int(100 * index / total))
                if on_round:
                    on_round(index, total, self.public_state(), note)
                continue

            vision_error = (self.detect_meta or {}).get("vision_error")
            used_api = bool((self.detect_meta or {}).get("used_api"))
            if used_api:
                detect_note = f"第 {index} 轮：已用 API 视觉识别"
                if (self.detect_meta or {}).get("vision_model"):
                    detect_note += f"（{(self.detect_meta or {}).get('vision_model')}）"
                detect_note += "，像素修补走本机模型。"
            else:
                detect_note = f"第 {index} 轮：API 识别未成功，已回退本地识别后继续。"
                if vision_error:
                    detect_note += vision_error
            if did_color:
                detect_note += " 本轮已做色彩增强。"
            summary = {
                "round": index,
                "detect": self._public_detect(),
                "plan_source": (self.plan or {}).get("source"),
                "plan_model": (self.plan or {}).get("model"),
                "plan_evaluation": (self.plan or {}).get("evaluation"),
                "api_error": (self.plan or {}).get("api_error"),
                "restore_steps": (self.restore_meta or {}).get("steps"),
                "pixels_changed_vs_original": (self.restore_meta or {}).get("metrics"),
                "color_enhanced": did_color,
                "note": detect_note,
            }
            self.auto_iterate["rounds"].append(summary)
            self.auto_iterate["status"] = f"{index}/{total} 轮完成。" + detect_note
            if on_round:
                on_round(index, total, self.public_state(), self.auto_iterate["status"])
            report_progress(index, "本轮完成。", 100)

        self.auto_iterate.update(active=False, cancelled=False, round=total, status=f"已完成 {total}/{total} 轮 AI 自动修复。色彩增强仅在最后一轮。结果是数字修补，不是历史原貌。")
        self._progress(progress, self.auto_iterate["status"], 100)
        return self.public_state()

    def _write_view_files(self, previous: np.ndarray | None = None):
        if not self.work_dir or self.original is None:
            return
        save_rgb(self.work_dir / "original.png", self.original)
        current = self.current_image()
        if current is not None:
            save_rgb(self.work_dir / "current.png", current)
            save_rgb(self.work_dir / "restored.jpg", current)
            save_rgb(self.work_dir / "diff_restored.jpg", make_difference(self.original, current))
        base = self.detect_base if self.detect_base is not None else self.original
        if self.labels is not None and base is not None:
            maps = detect_mod.render_maps(base, self.labels)
            save_rgb(self.work_dir / "damage_color.png", maps["color"])
            save_rgb(self.work_dir / "damage_overlay.jpg", maps["overlay"])
            Image.fromarray(self.labels).save(self.work_dir / "damage_labels.png")
        if previous is not None and current is not None:
            save_rgb(self.work_dir / "diff_vs_previous.jpg", make_difference(previous, current))
        if self.restore_meta:
            (self.work_dir / "restore_meta.json").write_text(
                json.dumps(self.restore_meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
            )

    def export_current(self, dest: Path) -> Path:
        image = self.current_image()
        if image is None:
            raise RuntimeError("没有可导出的图像。")
        dest = Path(dest)
        save_rgb(dest, image)
        return dest

    def public_state(self) -> dict:
        from .legend import legend_items, class_stats

        def file_url(name: str):
            if not self.work_dir:
                return None
            path = self.work_dir / name
            if path.exists():
                return str(path)
            return None

        stats = class_stats(self.labels) if self.labels is not None else {}
        history_kinds = [item.get("kind") for item in self.history]
        return {
            "has_image": self.original is not None,
            "source_path": str(self.source_path) if self.source_path else None,
            "size": list(self.original.shape[:2][::-1]) if self.original is not None else None,
            "work_dir": str(self.work_dir) if self.work_dir else None,
            "has_labels": self.labels is not None,
            "labels_applied": self.labels_applied,
            "has_manual_labels": bool(
                (self.manual_labels is not None and bool((self.manual_labels > 0).any()))
                or (self.manual_erase is not None and bool((self.manual_erase > 0).any()))
            ),
            "has_restored": self.cycle > 0,
            "has_enhanced": bool(self.history and self.history[-1].get("kind") == "enhance"),
            "cycle": self.cycle,
            "next_round": self.cycle + 1,
            "can_undo": len(self.history) > 1,
            "can_revert_original": bool(self.original is not None and (self.cycle > 0 or len(self.history) > 1)),
            "auto_iterate": dict(self.auto_iterate or {}),
            "history": history_kinds,
            "detect_source": "original" if self.cycle == 0 else "current",
            "stats": stats,
            "color_advice": self.color_advice,
            "plan": self.plan,
            "detect_meta": self.detect_meta,
            "restore_meta": self.restore_meta,
            "files": {
                "original": file_url("original.png"),
                "current": file_url("current.png"),
                "damage_color": file_url("damage_color.png"),
                "damage_overlay": file_url("damage_overlay.jpg"),
                "damage_color_local": file_url("damage_color_local.png"),
                "restored": file_url("restored.jpg") or file_url("current.png"),
                "enhanced": file_url("enhanced.jpg") if (self.history and self.history[-1].get("kind") == "enhance") else None,
                "diff_restored": file_url("diff_restored.jpg"),
                "diff_enhanced": file_url("diff_enhanced.jpg"),
                "diff_vs_previous": file_url("diff_vs_previous.jpg"),
            },
            "legend": legend_items(),
            "settings": self.settings.to_public_dict(),
            "providers": list_providers(self.settings),
            "disclaimer": "所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。",
        }
