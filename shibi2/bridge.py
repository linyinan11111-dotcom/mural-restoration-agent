# -*- coding: utf-8 -*-
"""Qt WebChannel bridge. Heavy work runs in a thread so the UI stays responsive."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path
import base64
import json

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QUrl, Signal, Slot
from PySide6.QtWidgets import QFileDialog

from .config import ROOT, Settings
from .imaging import decode_image, save_rgb
from .pipeline import Session


def _file_url(path) -> str | None:
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    return QUrl.fromLocalFile(str(path.resolve())).toString()


def _encode_state(state: dict) -> dict:
    files = state.get("files") or {}
    state = dict(state)
    state["files"] = {k: _file_url(v) for k, v in files.items()}
    return state


class Bridge(QObject):
    notify = Signal(str)
    progress = Signal(str, int)
    stateChanged = Signal(str)  # JSON
    failed = Signal(str)
    _taskFinished = Signal(object, object, str)

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        self.session = Session(settings)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shibi2")
        self._busy = False
        self._cancel = threading.Event()
        self._taskFinished.connect(self._on_task_finished)

    def shutdown(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        try:
            self.session.lama.unload()
        except Exception:
            pass

    def _emit_state(self, state=None):
        state = _encode_state(state or self.session.public_state())
        self.stateChanged.emit(json.dumps(state, ensure_ascii=False, default=str))

    def _on_task_finished(self, result, error, ok_message: str):
        self._busy = False
        if error:
            self.failed.emit(str(error))
            self._emit_state()
            return
        self._emit_state(result)
        auto = (result or {}).get("auto_iterate") if isinstance(result, dict) else None
        if auto and auto.get("cancelled") and auto.get("status"):
            self.notify.emit(str(auto.get("status")))
        elif ok_message:
            self.notify.emit(ok_message)

    def _guard_idle(self) -> bool:
        if self._busy:
            self.notify.emit("请等待当前任务完成，或先点「停止」。")
            return False
        return True

    def _run(self, function, ok_message: str = ""):
        if self._busy:
            self.notify.emit("请等待当前任务完成，或先点「停止」。")
            return
        self._busy = True

        def work():
            try:
                def prog(message, pct):
                    self.progress.emit(str(message), int(pct))
                result = function(prog)
                self._taskFinished.emit(result, None, ok_message)
            except Exception as exc:
                self._taskFinished.emit(None, f"{exc}", "")

        self.executor.submit(work)

    @Slot(result=str)
    def getState(self) -> str:
        return json.dumps(_encode_state(self.session.public_state()), ensure_ascii=False, default=str)

    @Slot()
    def openImage(self):
        if not self._guard_idle():
            return
        path, _ = QFileDialog.getOpenFileName(
            None,
            "打开壁画照片",
            str(ROOT / "samples") if (ROOT / "samples").exists() else "",
            "Images (*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp)",
        )
        if not path:
            return
        try:
            state = self.session.open_path(path)
            self._emit_state(state)
            self.notify.emit("已打开图像。所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。")
        except Exception as exc:
            self.failed.emit(str(exc))

    @Slot()
    def loadSample(self):
        if not self._guard_idle():
            return
        sample = ROOT / "samples" / "original.jpg"
        if not sample.exists():
            self.failed.emit("未找到示例图 samples/original.jpg。")
            return
        try:
            state = self.session.open_path(sample)
            self._emit_state(state)
            self.notify.emit("已加载示例坐佛图。结果是数字修补，不是历史原貌。")
        except Exception as exc:
            self.failed.emit(str(exc))

    @Slot(bool, float)
    def detect(self, use_api: bool, strength: float):
        self._run(lambda prog: self.session.detect(use_api=bool(use_api), strength=float(strength or 0.70), progress=prog),
                  "缺损识别完成。识别对象是当前画布（若已修复，则是上一轮结果，不是只能对着最初原图）。")

    def _decode_data_url(self, data_url: str, mask: bool = False):
        if not data_url or not str(data_url).strip():
            return None
        raw = data_url.split(",", 1)[1] if "," in data_url else data_url
        return np.asarray(decode_image(base64.b64decode(raw), mask=mask))

    @Slot(str, str, str, result=bool)
    def applyPaintedMask(self, data_url: str, mode: str, erase_url: str = ""):
        if not self._guard_idle():
            return False
        if self.session.original is None:
            self.failed.emit("请先打开一张图像，再手绘并合并到缺损图。")
            return False
        try:
            image = self._decode_data_url(data_url or "", mask=False)
            eraser = self._decode_data_url(erase_url or "", mask=True)
            state = self.session.apply_painted_color_map(image, mode=mode or "merge", eraser=eraser)
            self._emit_state(state)
            self.notify.emit("已把手工描画合并进缺损图。")
            return True
        except Exception as exc:
            self.failed.emit(str(exc))
            return False

    @Slot(bool)
    def propose(self, use_api: bool):
        self._run(lambda prog: self.session.propose(use_api=bool(use_api), progress=prog),
                  "已给出修改建议和流程。可以先审阅，再一键修复。")

    @Slot(str)
    def restore(self, path: str):
        note = "本轮修复完成，可对当前结果再识别再修复。" if path != "api" else "修复完成（若 API 不能生图，已回退到本地模型）。可再识别再修复。"
        self._run(lambda prog: self.session.restore(path=path or "local", progress=prog), note)

    @Slot(float)
    def enhance(self, strength: float):
        self._run(lambda prog: self.session.enhance(strength=float(strength), progress=prog),
                  "色彩增强完成。对照片做数字色彩增强，不是历史色彩还原。")

    @Slot()
    def undoEnhance(self):
        if not self._guard_idle():
            return
        try:
            self._emit_state(self.session.undo())
            self.notify.emit("已撤销上一步，可回到上一轮识别或修复结果。")
        except Exception as exc:
            self.failed.emit(str(exc))

    @Slot()
    def undo(self):
        if not self._guard_idle():
            return
        try:
            self._emit_state(self.session.undo())
            self.notify.emit("已撤销上一步。")
        except Exception as exc:
            self.failed.emit(str(exc))

    @Slot(bool, bool, float)
    def oneClick(self, use_api: bool, do_color: bool, strength: float):
        self._run(
            lambda prog: self.session.one_click(use_api=bool(use_api), do_color=bool(do_color), strength=float(strength or 0.70), progress=prog),
            "一键修复完成。可对当前结果再次识别或再次一键，进入下一轮。拖动对比仍对照最初原图。",
        )

    @Slot()
    def exportImage(self):
        if self._busy:
            self.notify.emit("自动修复进行中，请等待本轮写入完成后再导出，或先停止。")
            return
        image = self.session.current_image()
        if image is None:
            self.failed.emit("没有可导出的图像。")
            return
        path, _ = QFileDialog.getSaveFileName(None, "导出结果", "shibi2-result.jpg", "JPEG (*.jpg);;PNG (*.png)")
        if not path:
            return
        try:
            save_rgb(path, image)
            self.notify.emit(f"已导出到 {path}。这是数字修补结果，不是文物定稿。")
        except Exception as exc:
            self.failed.emit(str(exc))

    @Slot()
    def autoIterate10(self):
        self.autoIterate(10)

    @Slot(int)
    def autoIterate(self, rounds: int = 10):
        if self.session.original is None:
            self.failed.emit("请先打开一张图像，再开始 AI 自动修复。")
            return
        try:
            rounds = int(rounds or 10)
        except (TypeError, ValueError):
            self.failed.emit("请输入 1 到 20 的整数轮次。")
            return
        if rounds < 1:
            self.failed.emit("轮次至少为 1。")
            return
        if rounds > 20:
            self.notify.emit("轮次最多 20，已改为 20，以免一次跑太久。")
            rounds = 20
        self._cancel.clear()

        def work(prog):
            def on_round(index, total, state, note):
                # Refresh the canvas after each finished round (Qt queues this to the UI thread).
                self._emit_state(state)
                if note:
                    self.notify.emit(str(note))

            return self.session.iterate_rounds(
                rounds=rounds,
                use_api=True,
                strength=0.70,
                color_each=False,
                do_color_last=True,
                progress=prog,
                should_cancel=self._cancel.is_set,
                on_round=on_round,
            )

        self._run(work, "自动修复结束。结果是对照片的数字修补或增强，不是历史原貌或文物定稿。")

    @Slot()
    def cancelAutoIterate(self):
        if not self._busy:
            self.notify.emit("当前没有正在进行的自动修复。")
            return
        self._cancel.set()
        self.notify.emit("已请求停止，将在当前识别或修复步骤结束后停下。")

    @Slot()
    def revertToOriginal(self):
        if not self._guard_idle():
            return
        try:
            self._emit_state(self.session.revert_to_original())
            self.notify.emit("已恢复到最初打开的原图。之前的自动修复轮次可视为已丢弃（可用导出提前保存结果）。")
        except Exception as exc:
            self.failed.emit(str(exc))

    @Slot(str, str, str, str)
    def saveApiSettings(self, provider: str, api_key: str, base_url: str, model: str):
        if not self._guard_idle():
            return
        try:
            self.settings.save_key(provider, api_key, base_url, model)
            # Recreate session settings reference; keep current image.
            self.session.settings = self.settings
            self._emit_state()
            self.notify.emit("已保存 API 设置（仅写在本机 .env，不会进入仓库）。")
        except Exception as exc:
            self.failed.emit(str(exc))
