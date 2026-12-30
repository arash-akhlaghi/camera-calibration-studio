"""Zero-terminal desktop bootstrapper & launcher for Camera Calibration Studio.

Responsibilities:
1. Configure rotating file logging (~/.cache/camera_calib_gui/app.log) and crash dialog hook.
2. Check for PyQt5/PySide6 FIRST; if missing, prompt with zenity or tkinter and run `pkexec apt-get`.
3. Run pre-flight dependency audit (Core vs Recommended vs ROS 2 Core vs Optional Drivers):
   - Never block startup if only optional camera drivers (e.g. realsense2_camera) are absent.
   - Show SetupDialog automatically if core packages are missing.
4. Set custom application icon (assets/icon.svg) and launch MainWindow cleanly.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys

from .dependencies import build_pkexec_install_command, check_dependencies, detect_ros2_distro
from .logging_utils import DEFAULT_LOG_PATH, install_excepthook, setup_logging, show_gui_error

logger = logging.getLogger("camera_calib_gui.launcher")


def _has_qt() -> bool:
    for mod in ("PySide6", "PyQt5"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


def _prompt_and_install_qt_bootstrap() -> bool:
    """Fallback graphical installer when neither PyQt5 nor PySide6 is installed yet."""
    distro, _ = detect_ros2_distro()
    pkgs = ["python3-pyqt5", "python3-opencv", "python3-numpy", "python3-yaml", "v4l-utils", "usbutils"]
    if distro:
        pkgs.extend([
            f"ros-{distro}-cv-bridge",
            f"ros-{distro}-camera-info-manager",
            f"ros-{distro}-image-transport-plugins",
            f"ros-{distro}-usb-cam",
        ])
    msg = (
        "Camera Calibration Studio needs its GUI libraries installed:\n\n"
        + "  • " + "\n  • ".join(pkgs)
        + "\n\nClick OK to install automatically (you will be asked for your password)."
    )

    accepted = False
    if shutil.which("zenity"):
        r = subprocess.run(
            ["zenity", "--question", "--title=Camera Calibration Studio — First-Time Setup", f"--text={msg}", "--ok-label=Install Automatically", "--cancel-label=Cancel", "--width=520"],
            check=False,
        )
        accepted = r.returncode == 0
    else:
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            accepted = messagebox.askokcancel("Camera Calibration Studio — First-Time Setup", msg)
            root.destroy()
        except Exception:
            show_gui_error("Missing GUI Libraries", msg)
            return False

    if not accepted:
        return False

    cmd = build_pkexec_install_command(pkgs)
    if shutil.which("zenity"):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        zen = subprocess.Popen(
            ["zenity", "--progress", "--pulsate", "--auto-close", "--title=Installing Dependencies…", "--text=Running apt-get update && apt-get install…", "--width=440"],
            stdin=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            logger.info("[bootstrap apt] %s", line.rstrip())
        rc = proc.wait()
        if zen.poll() is None:
            try:
                zen.terminate()
            except Exception:
                pass
    else:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        logger.info("[bootstrap apt] rc=%s stdout=%s stderr=%s", res.returncode, res.stdout, res.stderr)
        rc = res.returncode

    if rc != 0:
        show_gui_error("Setup Incomplete", f"Automatic installation exited with code {rc}.", log_path=DEFAULT_LOG_PATH)
        return False
    return True


def _asset_icon_path() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "assets", "icon.svg"))


def main() -> int:
    log_path = setup_logging(DEFAULT_LOG_PATH, tee_stdio=(not sys.stdout.isatty() if hasattr(sys.stdout, "isatty") else True))
    install_excepthook(log_path)
    logger.info("Launching Camera Calibration Studio (pid=%d, ROS_DISTRO=%s)", os.getpid(), os.environ.get("ROS_DISTRO", ""))

    # Step 1: Ensure Qt binding exists before importing qt_compat
    if not _has_qt():
        logger.warning("Neither PySide6 nor PyQt5 is installed; running bootstrap prompt.")
        if not _prompt_and_install_qt_bootstrap():
            return 1
        # Re-exec cleanly so freshly installed packages are discoverable
        os.execv(sys.executable, [sys.executable, "-m", "camera_calib_gui.launcher", *sys.argv[1:]])

    from .qt_compat import QT_BINDING, QTimer, QtGui, QtWidgets, dialog_accepted, exec_app, exec_dialog
    from .ui.main_window import MainWindow
    from .ui.setup_dialog import SetupDialog
    from .ui.theme import DARK_STYLESHEET

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Camera Calibration Studio")
    app.setStyleSheet(DARK_STYLESHEET)

    icon_path = _asset_icon_path()
    if os.path.isfile(icon_path):
        icon = QtGui.QIcon(icon_path)
        app.setWindowIcon(icon)
    else:
        icon = QtGui.QIcon()

    # Step 2: Pre-flight dependency check (never block on optional drivers!)
    report = check_dependencies()
    prefer_direct = False
    if report.missing_core:
        logger.warning("Missing core packages: %s", [i.apt_package for i in report.missing_core])
        dlg = SetupDialog(
            report,
            highlight_packages=[i.apt_package for i in report.missing_core],
            allow_skip=False,
            allow_direct_fallback=False,
            heading="Required Core Setup",
        )
        if exec_dialog(dlg) != dialog_accepted():
            return 0
        report = check_dependencies()
        if report.missing_core:
            show_gui_error(
                "Missing Core Dependencies",
                "Cannot start without: " + ", ".join(i.apt_package for i in report.missing_core),
                log_path=log_path,
            )
            return 1

    # Re-check if ROS 2 is unavailable -> offer non-blocking setup or Direct OpenCV/V4L2 mode
    if not report.has_any_ros_backend():
        prefer_direct = True
        logger.info("No complete ROS 2 camera backend ready (ros_distro=%r); offering Direct OpenCV/V4L2 fallback.", report.ros_distro)

    # Step 3: Launch main window (use writable user dir when installed system-wide under /usr)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if os.access(project_root, os.W_OK):
        workspace_dir = project_root
    else:
        workspace_dir = os.path.join(os.path.expanduser("~"), "camera_calibrations")
    win = MainWindow(workspace_dir=workspace_dir, prefer_direct_v4l2=prefer_direct, dep_report=report)
    if not icon.isNull():
        win.setWindowIcon(icon)
    win.show()

    def _sigint_handler(_sig, _frame):
        win.close()

    signal.signal(signal.SIGINT, _sigint_handler)
    sig_timer = QTimer()
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start(250)

    logger.info("GUI started cleanly using %s (log=%s).", QT_BINDING, log_path)
    return exec_app(app)


if __name__ == "__main__":
    raise SystemExit(main())
