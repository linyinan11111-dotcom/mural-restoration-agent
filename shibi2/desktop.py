# -*- coding: utf-8 -*-
"""拾壁 2.0 desktop entry: Qt WebEngine shell around a simple workbench."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QLockFile, QUrl
from PySide6.QtGui import QIcon
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from .bridge import Bridge
from .config import ROOT, Settings
from .qt_setup import configure_application


class WebMainWindow(QMainWindow):
    def __init__(self, settings: Settings):
        super().__init__()
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.setWindowTitle("拾壁 2.0")
        self.resize(1440, 920)
        self.setMinimumSize(980, 640)
        icon = ROOT / "assets" / "app.ico"
        official_icon = settings.official_root / "assets" / "app.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        elif official_icon.exists():
            self.setWindowIcon(QIcon(str(official_icon)))
        self.view = QWebEngineView(self)
        self.channel = QWebChannel(self.view.page())
        self.bridge = Bridge(settings)
        self.channel.registerObject("bridge", self.bridge)
        self.view.page().setWebChannel(self.channel)
        self.view.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        self.view.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        self.setCentralWidget(self.view)
        self.view.load(QUrl.fromLocalFile(str(ROOT / "ui" / "index.html")))

    def closeEvent(self, event):
        try:
            self.bridge.shutdown()
        except Exception:
            pass
        event.accept()


def main():
    os.chdir(ROOT)
    app = QApplication(sys.argv)
    app.setApplicationName("拾壁 2.0")
    app.setOrganizationName("Shibi2")
    configure_application(app)
    settings = Settings.from_env()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(settings.data_dir / "desktop.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        QMessageBox.information(None, "拾壁 2.0", "拾壁 2.0 已经在运行，请切换到已有窗口。")
        return 0
    if not settings.official_root.exists():
        QMessageBox.warning(
            None,
            "拾壁 2.0",
            f"未找到官方拾壁目录：\n{settings.official_root}\n将无法加载 LaMa 等本地权重。可在 .env 中设置 SHIBI_OFFICIAL_ROOT。",
        )
    window = WebMainWindow(settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
