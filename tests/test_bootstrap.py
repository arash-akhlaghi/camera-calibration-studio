"""Tests for zero-terminal bootstrap, dependencies, icon, .desktop entry, SetupDialog, and Direct V4L2 fallback."""

import os
import shutil
import subprocess
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from camera_calib_gui.dependencies import (
    DependencyItem,
    DependencyReport,
    build_pkexec_install_command,
    check_dependencies,
    detect_ros2_distro,
    is_valid_apt_package,
)
from camera_calib_gui.logging_utils import setup_logging
from camera_calib_gui.qt_compat import QtWidgets
from camera_calib_gui.ui.setup_dialog import SetupDialog
from install_desktop import render_desktop_entry

_APP = None


def _get_app():
    global _APP
    if _APP is None:
        _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def test_detect_ros2_and_check_dependencies():
    distro, setup_path = detect_ros2_distro()
    if setup_path:
        assert distro != ""
        assert os.path.isfile(setup_path)
    report = check_dependencies()
    assert len(report.items) >= 10
    # Verify tier separation exists
    tiers = {i.tier for i in report.items}
    assert {"core", "recommended", "ros_core", "optional_driver"} <= tiers


def test_apt_package_validation_and_pkexec_command():
    assert is_valid_apt_package("ros-jazzy-usb-cam") is True
    assert is_valid_apt_package("python3-pyqt5") is True
    assert is_valid_apt_package("foo; rm -rf /") is False
    assert is_valid_apt_package("") is False

    cmd = build_pkexec_install_command(["python3-pyqt5", "v4l-utils", "v4l-utils"])
    assert cmd[0] == "pkexec"
    assert "python3-pyqt5 v4l-utils" in cmd[3]
    with pytest.raises(ValueError):
        build_pkexec_install_command(["bad$(id)"])


def test_setup_dialog_states():
    _get_app()
    missing_report = DependencyReport(
        ros_distro="jazzy",
        ros_setup_path="/opt/ros/jazzy/setup.bash",
        items=[
            DependencyItem("python3-opencv", "OpenCV", "core", "gui", "Vision", "py", "cv2", installed=True),
            DependencyItem("ros-jazzy-realsense2-camera", "RealSense", "optional_driver", "realsense", "RGB-D", "ros_pkg", "realsense2_camera", installed=False),
        ],
    )
    dlg = SetupDialog(
        missing_report,
        highlight_packages=["ros-jazzy-realsense2-camera"],
        allow_skip=True,
        allow_direct_fallback=True,
    )
    assert dlg.selected_packages() == ["ros-jazzy-realsense2-camera"]
    assert dlg._install_btn.isEnabled() is True

    ok_report = DependencyReport(
        ros_distro="jazzy",
        ros_setup_path="/opt/ros/jazzy/setup.bash",
        items=[
            DependencyItem("python3-opencv", "OpenCV", "core", "gui", "Vision", "py", "cv2", installed=True),
        ],
    )
    dlg_ok = SetupDialog(ok_report)
    assert dlg_ok._install_btn.isEnabled() is False


def test_icon_svg_and_desktop_entry_valid():
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    icon_path = os.path.join(project_dir, "camera_calib_gui", "assets", "icon.svg")
    assert os.path.isfile(icon_path)
    with open(icon_path, "r", encoding="utf-8") as fh:
        svg = fh.read()
    assert "<svg" in svg and "</svg>" in svg

    content = render_desktop_entry(project_dir)
    assert "Terminal=false" in content
    assert f"Icon={icon_path}" in content
    with tempfile.NamedTemporaryFile("w", suffix=".desktop", delete=False) as tf:
        tf.write(content)
        tmp_path = tf.name
    try:
        if shutil.which("desktop-file-validate"):
            r = subprocess.run(["desktop-file-validate", tmp_path], capture_output=True, text=True, check=False)
            assert r.returncode == 0, r.stdout + r.stderr
    finally:
        os.unlink(tmp_path)


def test_rotating_logging_creates_file():
    import logging
    with tempfile.TemporaryDirectory() as tmp:
        log_path = os.path.join(tmp, "app.log")
        out = setup_logging(log_path, tee_stdio=False)
        assert out == log_path
        root = logging.getLogger()
        added = [h for h in root.handlers if getattr(h, "baseFilename", "") == os.path.abspath(log_path)]
        assert len(added) == 1
        try:
            rec = logging.LogRecord("test_bootstrap", logging.INFO, __file__, 1, "hello desktop log", (), None)
            added[0].emit(rec)
            added[0].flush()
            assert os.path.isfile(log_path)
            with open(log_path, "r", encoding="utf-8") as fh:
                assert "hello desktop log" in fh.read()
        finally:
            root.removeHandler(added[0])
            added[0].close()
