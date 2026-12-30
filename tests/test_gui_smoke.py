"""Headless offscreen Qt smoke tests validating all 4 wizard tabs, dialogs, and canvas modes."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from camera_calib_gui.models import (
    CalibrationResult,
    CoverageStats,
    ParamDescriptor,
    VerificationRow,
    VerificationStatus,
)
from camera_calib_gui.qt_compat import QtWidgets
from camera_calib_gui.ui.coverage_bars import CoverageBarsWidget
from camera_calib_gui.ui.error_chart import QualitySummaryCard, quality_grade
from camera_calib_gui.ui.histogram_widget import assess_lighting_health
from camera_calib_gui.ui.param_panel import ParameterPanel
from camera_calib_gui.ui.stepper_header import StepperHeader
from camera_calib_gui.ui.verify_dialog import VerifyGateDialog
from camera_calib_gui.ui.video_canvas import VideoCanvas


_APP = None


def _get_app():
    global _APP
    if _APP is None:
        _APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    return _APP


def test_param_panel_dynamic_widgets_and_disparity_coupling():
    _get_app()
    panel = ParameterPanel()
    descs = [
        ParamDescriptor("disparity_filter.enable", "ros2", "bool", False, category="Depth / Emitter & Filters"),
        ParamDescriptor("disparity_to_depth.enable", "ros2", "bool", False, category="Depth / Emitter & Filters"),
        ParamDescriptor("auto_exposure", "v4l2", "enum", 3, choices={1: "Manual Mode", 3: "Aperture Priority"}, category="Exposure & Lighting"),
        ParamDescriptor("brightness", "v4l2", "int", 0, min_value=-64, max_value=64, step=1, category="Image & Color"),
        ParamDescriptor("rgb_camera.auto_exposure_roi.left", "ros2", "int", 0, min_value=0, max_value=1280, step=1, category="Exposure & Lighting"),
        ParamDescriptor("rgb_camera.auto_exposure_roi.top", "ros2", "int", 0, min_value=0, max_value=720, step=1, category="Exposure & Lighting"),
        ParamDescriptor("rgb_camera.auto_exposure_roi.right", "ros2", "int", 640, min_value=0, max_value=1280, step=1, category="Exposure & Lighting"),
        ParamDescriptor("rgb_camera.auto_exposure_roi.bottom", "ros2", "int", 480, min_value=0, max_value=720, step=1, category="Exposure & Lighting"),
    ]
    panel.populate(descs)
    # Trigger disparity_filter.enable -> must auto-sync disparity_to_depth.enable
    panel._on_row_edited("ros2", "disparity_filter.enable", True)
    ros_p, _ = panel.get_pending_changes()
    assert ros_p["disparity_filter.enable"] is True
    assert ros_p["disparity_to_depth.enable"] is True

    # ROI drag mapping
    applied = panel.apply_roi_rect(10, 20, 300, 200)
    assert len(applied) == 4
    ros_p, _ = panel.get_pending_changes()
    assert ros_p["rgb_camera.auto_exposure_roi.left"] == 10
    assert ros_p["rgb_camera.auto_exposure_roi.bottom"] == 200


def test_verify_gate_dialog_blocks_on_mismatch():
    _get_app()
    rows_ok = [VerificationRow("ros2", "gamma", 180, 180, VerificationStatus.VERIFIED, "ok")]
    d_ok = VerifyGateDialog(rows_ok, [], True, "Healthy 30 FPS")
    assert d_ok.has_blocking_issue is False
    assert d_ok._proceed_btn.isEnabled() is True

    rows_bad = [VerificationRow("v4l2", "exposure_time_absolute", 100, 157, VerificationStatus.MISMATCH, "inactive")]
    d_bad = VerifyGateDialog(rows_bad, ["Enable manual mode first"], True, "Healthy 30 FPS")
    assert d_bad.has_blocking_issue is True
    assert d_bad._proceed_btn.isEnabled() is False
    d_bad._override_chk.setChecked(True)
    assert d_bad._proceed_btn.isEnabled() is True


def test_coverage_bars_and_canvas_modes():
    _get_app()
    cb = CoverageBarsWidget()
    cb.update_coverage(
        CoverageStats(
            x_min=0.05, x_max=0.9, x_progress=1.0,
            y_min=0.1, y_max=0.9, y_progress=1.0,
            size_max=0.45, size_progress=1.0,
            skew_max=0.55, skew_progress=1.0,
            sample_count=12, good_enough=True, hint="Ready!",
        )
    )
    assert cb._bars["X"].value() == 100
    assert cb._bars["Skew"].value() == 100

    canvas = VideoCanvas()
    canvas.resize(640, 480)
    raw = np.zeros((240, 320, 3), dtype=np.uint8)
    rect = np.full((240, 320, 3), 128, dtype=np.uint8)
    canvas.set_pair(raw, rect)
    canvas.set_coaching_banner("Tilt the board ~30° left/right (Skew)", "info")
    canvas.set_footprint_quads([[(0.1, 0.1), (0.3, 0.1), (0.3, 0.35), (0.1, 0.35)]])
    canvas.show_toast("+1 Sample Captured (#1)", "good", 1200)
    canvas.flash_capture_success(400)
    for mode in ("single", "side_by_side", "split", "toggle_rect", "toggle_raw"):
        canvas.set_view_mode(mode)
        canvas.set_show_grid(True)
        canvas.grab()


def test_essential_vs_advanced_toggle_and_reset():
    _get_app()
    panel = ParameterPanel()
    descs = [
        ParamDescriptor("exposure_time_absolute", "v4l2", "int", 150, default_value=150, min_value=2, max_value=1000, step=1, category="Exposure & Lighting"),
        ParamDescriptor("some_obscure_vendor_reg", "ros2", "int", 7, default_value=7, min_value=0, max_value=20, step=1, category="Other / Advanced"),
    ]
    panel.populate(descs)
    assert panel.is_advanced_mode() is False
    # Essential mode hides obscure param (isHidden() works even without parent.show())
    assert panel._controls["v4l2:exposure_time_absolute"].isHidden() is False
    assert panel._controls["ros2:some_obscure_vendor_reg"].isHidden() is True
    # Switch to All Parameters -> reveals everything
    panel.set_advanced_mode(True)
    assert panel._controls["ros2:some_obscure_vendor_reg"].isHidden() is False

    # Edit and Reset All back to default
    panel._controls["v4l2:exposure_time_absolute"].set_value_silent(400, mark_dirty=True)
    panel.reset_all_to_defaults()
    assert panel._controls["v4l2:exposure_time_absolute"].get_value() == 150


def test_lighting_health_stepper_and_quality_card():
    _get_app()
    msg_ok, role_ok = assess_lighting_health(128.0, 1.0, 1.0, True)
    assert role_ok == "badge-ok" and "OK" in msg_ok
    msg_hi, role_hi = assess_lighting_health(220.0, 0.0, 15.0, True)
    assert role_hi == "badge-err" and "Overexposed" in msg_hi
    msg_dk, role_dk = assess_lighting_health(25.0, 40.0, 0.0, True)
    assert role_dk == "badge-err" and "dark" in msg_dk.lower()

    header = StepperHeader("dark")
    header.set_state(1, [True, True, False, True], [True, False, False, False])
    header.set_camera_status("Intel RealSense D456", 30.0, "ok")
    header.set_theme("light")
    assert header._buttons[2].isEnabled() is False

    grade, role, _ = quality_grade(0.28, 18)
    assert grade == "Excellent" and role == "badge-ok"
    card = QualitySummaryCard()
    res = CalibrationResult(
        640, 480,
        np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]]),
        np.zeros((1, 5)), "plumb_bob", np.eye(3), np.zeros((3, 4)),
        rms_error=0.31, per_sample_errors=[(0, 0.22), (1, 0.35), (2, 0.88), (3, 0.24), (4, 0.29), (5, 0.26), (6, 0.30)],
        sample_count=7, used_sample_indices=list(range(7)),
    )
    card.show_result(res)
    assert card._outlier_btn.isEnabled() is True
    card.grab()
