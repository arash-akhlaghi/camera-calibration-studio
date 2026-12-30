"""Rotating file logging and GUI-safe fatal error reporting."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
import shutil
import subprocess
import sys
import traceback
from typing import Optional

APP_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "camera_calib_gui")
DEFAULT_LOG_PATH = os.path.join(APP_CACHE_DIR, "app.log")


class _StreamToLogger:
    """Tee stdout/stderr writes into the rotating log file without breaking consoles."""

    def __init__(self, logger: logging.Logger, level: int, orig):
        self._logger = logger
        self._level = level
        self._orig = orig

    def write(self, buf: str) -> int:
        text = buf.rstrip()
        if text:
            for line in text.splitlines():
                self._logger.log(self._level, line)
        if self._orig is not None:
            try:
                self._orig.write(buf)
            except Exception:
                pass
        return len(buf)

    def flush(self) -> None:
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass


def setup_logging(log_path: str = DEFAULT_LOG_PATH, tee_stdio: bool = False) -> str:
    """Configure a rotating log file under ~/.cache/camera_calib_gui/app.log."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid duplicate handlers if setup_logging is called twice
    if not any(isinstance(h, RotatingFileHandler) and getattr(h, "baseFilename", "") == os.path.abspath(log_path) for h in root.handlers):
        handler = RotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(fmt)
        root.addHandler(handler)

    if tee_stdio:
        log = logging.getLogger("camera_calib_gui")
        sys.stdout = _StreamToLogger(log, logging.INFO, sys.__stdout__)  # type: ignore[assignment]
        sys.stderr = _StreamToLogger(log, logging.ERROR, sys.__stderr__)  # type: ignore[assignment]

    return log_path


def show_gui_error(title: str, message: str, log_path: Optional[str] = DEFAULT_LOG_PATH) -> None:
    """Display an error dialog using Qt if available, falling back to zenity or tkinter."""
    full_msg = message.strip()
    if log_path:
        full_msg += f"\n\nLog file:\n{log_path}"

    # 1. Try Qt dialog if a QApplication is active or importable
    try:
        from .qt_compat import QtWidgets
        app = QtWidgets.QApplication.instance()
        owns_app = False
        if app is None:
            app = QtWidgets.QApplication(sys.argv[:1])
            owns_app = True
        QtWidgets.QMessageBox.critical(None, title, full_msg)
        if owns_app:
            app.quit()
        return
    except Exception:
        pass

    # 2. Try zenity (standard on Ubuntu Desktop)
    if shutil.which("zenity"):
        try:
            subprocess.run(
                ["zenity", "--error", f"--title={title}", f"--text={full_msg}", "--width=520"],
                check=False,
                timeout=30,
            )
            return
        except Exception:
            pass

    # 3. Try tkinter fallback
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, full_msg)
        root.destroy()
        return
    except Exception:
        pass

    sys.stderr.write(f"[{title}] {full_msg}\n")


def install_excepthook(log_path: str = DEFAULT_LOG_PATH) -> None:
    """Log uncaught exceptions and present a readable GUI error dialog."""
    logger = logging.getLogger("camera_calib_gui.crash")

    def _hook(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Unhandled exception:\n%s", tb_text)
        # Do not pop modal on Ctrl+C KeyboardInterrupt
        if issubclass(exc_type, KeyboardInterrupt):
            return
        show_gui_error(
            "Camera Calibration Studio — Unexpected Error",
            f"{exc_type.__name__}: {exc_value}",
            log_path=log_path,
        )

    sys.excepthook = _hook
