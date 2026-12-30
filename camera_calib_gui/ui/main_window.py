"""Modern 4-step Camera Calibration Studio main window with StepperHeader, collapsible logs drawer, and themes."""

from __future__ import annotations

import collections
import os
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from ..auto_tuner import (
    AutoTunerWorker,
    BackendTunerAdapter,
    TuningReport,
    VLMConfig,
)
from ..camera_backend import CameraBackend
from ..calibrator import (
    CalibrationSession,
    Rectifier,
    detect_pattern,
    draw_pattern_overlay,
    draw_pose_axes,
)
from ..dependencies import DependencyReport, check_dependencies
from ..models import (
    CalibrationResult,
    CameraInfoSnapshot,
    CoverageStats,
    DeviceInfo,
    DriverType,
    PatternConfig,
    SavedBundle,
    StreamProfile,
    VerificationRow,
    VerificationStatus,
)
from ..qt_compat import (
    Key_Space,
    QTimer,
    QtCore,
    QtWidgets,
    Signal,
    dialog_accepted,
    exec_dialog,
)
from ..storage import (
    load_bundle_from_dir,
    load_preset_yaml,
    sanitize_camera_id,
    save_calibration_bundle,
    save_preset_yaml,
)
from ..workers import (
    ApplyVerifyWorker,
    CalibrateWorker,
    ConnectWorker,
    DiscoveryWorker,
    PatternDetectWorker,
    RefreshParamsWorker,
    TestModeLaunchWorker,
)
from .icons import make_icon
from .setup_dialog import SetupDialog
from .step_calibrate import CalibrateStepWidget
from .step_connect import ConnectStepWidget
from .step_test import TestStepWidget
from .step_tune import TuneStepWidget
from .stepper_header import StepperHeader
from .theme import build_stylesheet
from .verify_dialog import VerifyGateDialog


def _corners_to_norm_quad(corners: np.ndarray, cfg: PatternConfig, w: int, h: int) -> Optional[List[Tuple[float, float]]]:
    """Extract normalized 4-corner footprint quad for translucent coverage overlay."""
    if corners is None or len(corners) < 4 or w <= 0 or h <= 0:
        return None
    pts = corners.reshape(-1, 2).astype(np.float32)
    import cv2
    hull = cv2.convexHull(pts).reshape(-1, 2)
    return [(float(x) / w, float(y) / h) for x, y in hull]


def _coaching_message(stats: CoverageStats) -> Tuple[str, str]:
    if stats.good_enough:
        return "Great coverage — click Run Calibration whenever ready!", "ready"
    if stats.sample_count == 0:
        return "Hold the calibration board steadily in view to start", "info"
    hint = stats.hint
    low = hint.lower()
    if "tilt" in low or "skew" in low:
        return "Tilt the board ~30° left/right or up/down (Skew)", "info"
    if "closer" in low and "size" in low:
        return "Move board closer so it fills more of the frame (Size)", "info"
    return hint, "info"


class MainWindow(QtWidgets.QMainWindow):
    _log_emitted = Signal(str)

    def __init__(
        self,
        workspace_dir: Optional[str] = None,
        prefer_direct_v4l2: bool = False,
        dep_report: Optional[DependencyReport] = None,
    ):
        super().__init__()
        self.setWindowTitle("Camera Calibration Studio")
        self.resize(1320, 820)
        self.setMinimumSize(1024, 680)

        self._workspace_dir = workspace_dir or os.getcwd()
        self._default_output_dir = os.path.join(self._workspace_dir, "calibrations")
        self._dep_report: Optional[DependencyReport] = dep_report
        self._prefer_direct_v4l2 = prefer_direct_v4l2
        self._theme_mode = "dark"

        self._log_buffer: Deque[str] = collections.deque(maxlen=250)
        self._log_emitted.connect(self._append_drawer_log)
        self._backend = CameraBackend(on_log=self._on_backend_log)

        self._active_device: Optional[DeviceInfo] = None
        self._active_profile: Optional[StreamProfile] = None
        self._active_v4l2_driver: str = "usb_cam"
        self._active_enable_depth: bool = True

        self._session = CalibrationSession(PatternConfig())
        self._footprints_by_idx: Dict[int, List[Tuple[float, float]]] = {}
        self._last_verification_rows: List[VerificationRow] = []
        self._locked_resolution: Optional[Tuple[int, int]] = None
        self._saved_bundle: Optional[SavedBundle] = None
        self._loaded_calib_ci: Optional[CameraInfoSnapshot] = None
        self._loaded_ros_params: Dict[str, Any] = {}
        self._loaded_v4l2_params: Dict[str, Any] = {}
        self._rectifier = Rectifier()

        # Step completion/unlock tracking for visual StepperHeader
        self._step_enabled = [True, False, False, True]
        self._step_completed = [False, False, False, False]

        # Latest detection state
        self._latest_detect_bgr: Optional[np.ndarray] = None
        self._latest_detect_corners: Optional[np.ndarray] = None
        self._latest_detect_ids: Optional[np.ndarray] = None
        self._latest_detect_sharpness: float = 0.0
        self._last_auto_capture_ts: float = 0.0
        self._last_reject_toast_ts: float = 0.0
        self._last_frame_seq_rendered: int = -1
        self._rms_frame_mod: int = 0
        self._workers: List[Any] = []
        self._tune_worker: Optional[AutoTunerWorker] = None

        self._build_ui()
        if self._prefer_direct_v4l2:
            self._step_connect.set_default_v4l2_driver("direct_opencv")

        self._detect_worker = PatternDetectWorker(
            self._backend,
            cfg_getter=self._step_calib.get_pattern_config,
            active_getter=lambda: (self._stack.currentIndex() == 2 and self._backend.is_connected()),
        )
        self._detect_worker.detected.connect(self._on_pattern_detected)
        self._detect_worker.start()

        self._ui_tick = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_ui_timer)
        self._timer.start(33)

        QTimer.singleShot(150, self._run_discovery)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Visual Stepper Header
        self._stepper = StepperHeader(theme_mode=self._theme_mode)
        self._stepper.step_clicked.connect(self._go_to_step)
        self._stepper.theme_toggle_requested.connect(self._toggle_theme)
        root.addWidget(self._stepper)

        # Step Stack
        self._stack = QtWidgets.QStackedWidget()
        self._step_connect = ConnectStepWidget()
        self._step_tune = TuneStepWidget()
        self._step_calib = CalibrateStepWidget(self._default_output_dir)
        self._step_test = TestStepWidget()
        self._stack.addWidget(self._step_connect)
        self._stack.addWidget(self._step_tune)
        self._stack.addWidget(self._step_calib)
        self._stack.addWidget(self._step_test)
        root.addWidget(self._stack, 1)

        # Collapsible Technical Details / Logs Drawer (collapsed by default!)
        drawer = QtWidgets.QFrame()
        drawer.setProperty("role", "drawer")
        dl = QtWidgets.QVBoxLayout(drawer)
        dl.setContentsMargins(14, 4, 14, 4)
        dl.setSpacing(4)

        d_hdr = QtWidgets.QHBoxLayout()
        self._drawer_btn = QtWidgets.QPushButton("Technical Details / Logs")
        self._drawer_btn.setProperty("ghost", True)
        self._drawer_btn.setCheckable(True)
        self._drawer_btn.setChecked(False)
        self._drawer_btn.setIcon(make_icon("chevron_up", "#91a0b5", 12))
        self._drawer_btn.toggled.connect(self._toggle_drawer)
        d_hdr.addWidget(self._drawer_btn)
        d_hdr.addStretch(1)
        self._mini_status = QtWidgets.QLabel("Ready")
        self._mini_status.setProperty("role", "hint")
        self._mini_status.setMinimumWidth(260)
        from ..qt_compat import AlignRight, AlignVCenter
        self._mini_status.setAlignment(AlignRight | AlignVCenter)
        d_hdr.addWidget(self._mini_status)
        dl.addLayout(d_hdr)

        self._drawer_body = QtWidgets.QWidget()
        self._drawer_body.setVisible(False)
        dbl = QtWidgets.QVBoxLayout(self._drawer_body)
        dbl.setContentsMargins(0, 2, 0, 6)
        dbl.setSpacing(4)
        self._tech_lbl = QtWidgets.QLabel("Node: —  |  Image: —  |  camera_info: —  |  QoS: —")
        self._tech_lbl.setProperty("role", "hint")
        self._tech_lbl.setWordWrap(True)
        dbl.addWidget(self._tech_lbl)
        self._log_view = QtWidgets.QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumHeight(120)
        self._log_view.setStyleSheet("font-family: monospace; font-size: 11px;")
        dbl.addWidget(self._log_view)
        dl.addWidget(self._drawer_body)
        root.addWidget(drawer)

        self.setCentralWidget(central)
        self._refresh_stepper()

        # Wire Step 1
        self._step_connect.refresh_requested.connect(self._run_discovery)
        self._step_connect.setup_requested.connect(self._on_open_setup_dialog)
        self._step_connect.connect_requested.connect(self._on_connect_requested)
        self._step_connect.disconnect_requested.connect(self._on_disconnect_requested)

        # Wire Step 2
        self._step_tune.refresh_params_requested.connect(self._on_refresh_params)
        self._step_tune.apply_live_requested.connect(self._on_apply_live)
        self._step_tune.verify_and_proceed_requested.connect(self._on_verify_and_proceed)
        self._step_tune.save_preset_requested.connect(self._on_save_preset)
        self._step_tune.load_preset_requested.connect(self._on_load_preset)
        self._step_tune.auto_tune_requested.connect(self._on_auto_tune_requested)
        self._step_tune.auto_tune_cancel_requested.connect(self._on_auto_tune_cancel)
        self._step_tune.keep_tuned_requested.connect(self._on_keep_tuned)
        self._step_tune.revert_tuned_requested.connect(self._on_revert_tuned)

        # Wire Step 3
        self._step_calib.pattern_changed.connect(self._on_pattern_changed)
        self._step_calib.manual_capture_requested.connect(self._on_manual_capture)
        self._step_calib.clear_samples_requested.connect(self._on_clear_samples)
        self._step_calib.sample_toggled.connect(self._on_sample_toggled)
        self._step_calib.sample_removed.connect(self._on_sample_removed)
        self._step_calib.calibrate_requested.connect(self._on_calibrate_requested)
        self._step_calib.auto_remove_outliers_requested.connect(self._on_auto_remove_outliers)
        self._step_calib.output_dir_browse_requested.connect(self._on_browse_output_dir)
        self._step_calib.save_bundle_requested.connect(self._on_save_bundle)
        self._step_calib.test_mode_requested.connect(self._on_launch_test_mode)

        # Wire Step 4
        self._step_test.relaunch_test_requested.connect(self._on_launch_test_mode)
        self._step_test.load_bundle_requested.connect(self._on_open_saved_bundle)

    # --- Theme, Stepper & Drawer ---

    def _toggle_theme(self) -> None:
        self._theme_mode = "light" if self._theme_mode == "dark" else "dark"
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(self._theme_mode))
        self._stepper.set_theme(self._theme_mode)
        self._set_status(f"Switched to {self._theme_mode.title()} Studio theme.")

    def _toggle_drawer(self, checked: bool) -> None:
        self._drawer_body.setVisible(checked)
        self._drawer_btn.setIcon(make_icon("chevron_down" if checked else "chevron_up", "#91a0b5", 12))

    def _set_status(self, msg: str) -> None:
        self._mini_status.setText(msg)

    def _refresh_stepper(self) -> None:
        reasons = [
            "",
            "Connect a camera in Step 1 first",
            "Verify camera settings in Step 2 first",
            "",
        ]
        self._stepper.set_state(
            active_index=self._stack.currentIndex(),
            enabled=self._step_enabled,
            completed=self._step_completed,
            lock_reasons=reasons,
        )

    def _go_to_step(self, idx: int) -> None:
        if 0 <= idx < self._stack.count() and self._step_enabled[idx]:
            self._stack.setCurrentIndex(idx)
            self._step_tune.parameter_panel.set_geometry_locked(idx == 2)
            self._refresh_stepper()

    def _append_drawer_log(self, msg: str) -> None:
        self._log_buffer.append(msg)
        self._log_view.appendPlainText(msg)

    def _on_backend_log(self, msg: str) -> None:
        print(f"[CameraBackend] {msg}", flush=True)
        self._log_emitted.emit(msg)

    # --- Natural keyboard shortcuts (Space, G, Enter) ---

    def keyPressEvent(self, event) -> None:
        idx = self._stack.currentIndex()
        key = event.key()
        if key == Key_Space:
            if idx == 2:
                self._step_calib.toggle_pause()
                return
        elif key == QtCore.Qt.Key.Key_G if hasattr(QtCore.Qt, "Key") else key == QtCore.Qt.Key_G:
            if idx == 2:
                self._step_calib.toggle_grid()
                return
            if idx == 3:
                self._step_test.toggle_grid()
                return
        elif key in (
            getattr(QtCore.Qt.Key, "Key_Return", QtCore.Qt.Key_Return) if hasattr(QtCore.Qt, "Key") else QtCore.Qt.Key_Return,
            getattr(QtCore.Qt.Key, "Key_Enter", QtCore.Qt.Key_Enter) if hasattr(QtCore.Qt, "Key") else QtCore.Qt.Key_Enter,
        ):
            focus = QtWidgets.QApplication.focusWidget()
            if not isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QPlainTextEdit)):
                if idx == 0:
                    self._step_connect.trigger_primary_action()
                    return
                if idx == 1:
                    self._step_tune.trigger_primary_action()
                    return
                if idx == 2:
                    self._step_calib.trigger_primary_action()
                    return
                if idx == 3:
                    self._step_test.trigger_primary_action()
                    return
        super().keyPressEvent(event)

    def _track_worker(self, w: Any) -> None:
        self._workers = [x for x in self._workers if x.isRunning()]
        self._workers.append(w)
        w.finished.connect(lambda: self._cleanup_worker(w))

    def _cleanup_worker(self, w: Any) -> None:
        if w in self._workers:
            self._workers.remove(w)

    # --- Step 1: Discovery & Connect ---

    def _run_discovery(self) -> None:
        self._step_connect.set_busy(True, "Scanning connected cameras and ROS 2 topics…")
        self._set_status("Scanning cameras…")
        w = DiscoveryWorker(self._backend)
        w.finished_ok.connect(self._on_discovery_ok)
        w.failed.connect(self._on_discovery_fail)
        self._track_worker(w)
        w.start()

    def _on_discovery_ok(self, devices: List[DeviceInfo], notes: List[str]) -> None:
        self._step_connect.set_devices(devices, notes)
        self._step_connect.set_busy(False)
        msg = f"Found {len(devices)} camera(s)."
        if not self._backend.is_connected():
            self._step_connect.set_connected_state(False, msg)
        self._set_status(msg)

    def _on_discovery_fail(self, err: str) -> None:
        self._step_connect.set_busy(False, "Discovery failed.")
        QtWidgets.QMessageBox.warning(self, "Discovery Error", err)

    def _on_open_setup_dialog(self) -> None:
        report = check_dependencies()
        self._dep_report = report
        dlg = SetupDialog(
            report,
            allow_skip=True,
            allow_direct_fallback=True,
            heading="Drivers & Setup",
            parent=self,
        )
        exec_dialog(dlg)
        self._dep_report = dlg.report
        if dlg.selected_action == SetupDialog.ACTION_USE_DIRECT:
            self._step_connect.set_default_v4l2_driver("direct_opencv")
            self._set_status("Switched USB backend to Direct OpenCV/V4L2 (zero-ROS mode).")
        elif dlg.selected_action == SetupDialog.ACTION_INSTALL_DONE:
            self._set_status("Drivers installed successfully.")

    def _check_driver_for_connect(self, device: DeviceInfo, v4l2_driver: str) -> Optional[str]:
        if device.driver_type == DriverType.EXISTING_ROS2:
            return v4l2_driver
        if device.driver_type == DriverType.V4L2 and v4l2_driver == "direct_opencv":
            return "direct_opencv"

        group = "realsense" if device.driver_type == DriverType.REALSENSE else v4l2_driver
        report = check_dependencies()
        self._dep_report = report
        if report.ros_driver_ready(group):
            return v4l2_driver

        missing = [i.apt_package for i in report.missing_ros_core] + [
            i.apt_package for i in report.missing_for_group(group)
        ]
        if not missing and not report.ros_setup_path:
            missing = [f"ros-jazzy-{group.replace('_', '-')}"]
        allow_direct = device.driver_type == DriverType.V4L2
        dlg = SetupDialog(
            report,
            highlight_packages=missing,
            allow_skip=False,
            allow_direct_fallback=allow_direct,
            heading=f"Install Driver for {device.name}",
            parent=self,
        )
        if exec_dialog(dlg) != dialog_accepted():
            return None
        if dlg.selected_action == SetupDialog.ACTION_USE_DIRECT and allow_direct:
            self._step_connect.set_default_v4l2_driver("direct_opencv")
            return "direct_opencv"
        if check_dependencies().ros_driver_ready(group):
            return v4l2_driver
        return None

    def _on_connect_requested(
        self,
        device: DeviceInfo,
        profile: Optional[StreamProfile],
        v4l2_driver: str,
        enable_depth: bool,
    ) -> None:
        effective_driver = self._check_driver_for_connect(device, v4l2_driver)
        if effective_driver is None:
            return
        self._active_device = device
        self._active_profile = profile
        self._active_v4l2_driver = effective_driver
        self._active_enable_depth = enable_depth

        self._step_connect.set_busy(True, f"Opening {device.name}…")
        self._set_status(f"Connecting to {device.name}…")

        w = ConnectWorker(
            self._backend,
            device=device,
            profile=profile,
            v4l2_driver=effective_driver,
            enable_depth=enable_depth,
        )
        w.finished_ok.connect(self._on_connect_ok)
        w.failed.connect(self._on_connect_fail)
        self._track_worker(w)
        w.start()

    def _on_connect_ok(self, node_fqn: str, img_topic: str, ci_topic: str, params, notes) -> None:
        self._step_connect.set_busy(False)
        dev_name = self._active_device.name if self._active_device else "Camera"
        self._step_connect.set_connected_state(True, f"Connected to {dev_name}.")
        self._step_tune.set_parameters(params, notes, preserve_pending=False)
        self._step_enabled[1] = True
        self._step_enabled[2] = False
        self._step_completed[0] = True
        self._step_completed[1] = False
        self._step_completed[2] = False
        self._stepper.set_camera_status(dev_name, 0.0, "ok")
        self._tech_lbl.setText(
            f"Node: {node_fqn or '—'}  |  Image: {img_topic}  |  camera_info: {ci_topic or 'none'}  |  QoS: {self._backend.active_qos_label}"
        )
        self._go_to_step(1)
        self._set_status(f"Connected to {dev_name}.")

    def _on_connect_fail(self, err: str) -> None:
        self._step_connect.set_busy(False)
        self._step_connect.set_connected_state(False, "Could not connect to camera.")
        self._stepper.set_camera_status("", 0.0, "idle")
        QtWidgets.QMessageBox.critical(self, "Connection Failed", err)
        self._set_status("Connection failed — check Technical Details.")

    def _on_disconnect_requested(self) -> None:
        self._backend.disconnect()
        self._step_connect.set_connected_state(False, "Camera disconnected cleanly.")
        self._step_enabled[1] = False
        self._step_enabled[2] = False
        self._step_completed[0] = False
        self._step_completed[1] = False
        self._step_completed[2] = False
        self._stepper.set_camera_status("", 0.0, "idle")
        self._go_to_step(0)
        self._set_status("Disconnected.")

    # --- Step 2: Tuning & Strict Verification Gate ---

    def _on_refresh_params(self) -> None:
        if not self._backend.is_connected():
            return
        self._step_tune.set_busy(True)
        self._set_status("Reloading camera settings…")
        w = RefreshParamsWorker(self._backend)
        w.finished_ok.connect(self._on_refresh_params_ok)
        w.failed.connect(self._on_refresh_params_fail)
        self._track_worker(w)
        w.start()

    def _on_refresh_params_ok(self, params, notes) -> None:
        self._step_tune.set_busy(False)
        self._step_tune.set_parameters(params, notes, preserve_pending=True)
        self._set_status(f"Loaded {len(params)} settings.")

    def _on_refresh_params_fail(self, err: str) -> None:
        self._step_tune.set_busy(False)
        QtWidgets.QMessageBox.warning(self, "Reload Failed", err)

    def _on_save_preset(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Parameter Preset", os.path.join(self._workspace_dir, "camera_params.yaml"), "YAML (*.yaml *.yml)"
        )
        if not path:
            return
        ros_map, v4l2_map = self._step_tune.parameter_panel.get_all_current_values()
        save_preset_yaml(path, self._backend.node_fqn, ros_map, v4l2_map)
        self._set_status(f"Saved preset: {os.path.basename(path)}")

    def _on_load_preset(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Parameter Preset", self._workspace_dir, "YAML (*.yaml *.yml)"
        )
        if not path:
            return
        try:
            ros_p, v4l2_p = load_preset_yaml(path)
            matched, skipped = self._step_tune.parameter_panel.load_preset_values(ros_p, v4l2_p)
            self._set_status(f"Loaded preset ({matched} queued, {skipped} skipped). Click Verify & Continue.")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Preset Load Failed", str(exc))

    def _on_apply_live(self, ros_changes: Dict[str, Any], v4l2_changes: Dict[str, Any]) -> None:
        if not ros_changes and not v4l2_changes:
            self._set_status("No unsaved changes to apply.")
            return
        self._step_tune.set_busy(True)
        w = ApplyVerifyWorker(self._backend, ros_changes, v4l2_changes, check_stream=False)
        w.finished_ok.connect(self._on_apply_live_done)
        w.failed.connect(self._on_apply_fail)
        self._track_worker(w)
        w.start()

    def _on_apply_live_done(self, rows: List[VerificationRow], warnings: List[str], _ok: bool, _msg: str) -> None:
        self._step_tune.set_busy(False)
        self._last_verification_rows = rows
        failures = [r for r in rows if r.status in (VerificationStatus.MISMATCH, VerificationStatus.ERROR)]
        if not failures:
            self._step_tune.parameter_panel.clear_pending()
            self._set_status(f"Applied & confirmed {len(rows)} setting(s).")
        else:
            dlg = VerifyGateDialog(rows, warnings, True, "Live apply readback check.", parent=self)
            exec_dialog(dlg)
        self._on_refresh_params()

    def _on_verify_and_proceed(self, ros_changes: Dict[str, Any], v4l2_changes: Dict[str, Any]) -> None:
        self._step_tune.set_busy(True)
        self._set_status("Verifying camera settings & stream stability…")
        expected = (
            (self._active_profile.width, self._active_profile.height)
            if (self._active_profile and self._active_profile.width > 0 and self._active_profile.height > 0)
            else None
        )
        w = ApplyVerifyWorker(
            self._backend, ros_changes, v4l2_changes, expected_size=expected, check_stream=True
        )
        w.finished_ok.connect(self._on_verify_gate_done)
        w.failed.connect(self._on_apply_fail)
        self._track_worker(w)
        w.start()

    def _on_verify_gate_done(
        self,
        rows: List[VerificationRow],
        warnings: List[str],
        stream_ok: bool,
        stream_msg: str,
    ) -> None:
        self._step_tune.set_busy(False)
        self._last_verification_rows = rows
        dlg = VerifyGateDialog(rows, warnings, stream_ok, stream_msg, parent=self)
        if exec_dialog(dlg) == dialog_accepted():
            failures = [r for r in rows if r.status in (VerificationStatus.MISMATCH, VerificationStatus.ERROR)]
            if not failures:
                self._step_tune.parameter_panel.clear_pending()

            t = self._backend.get_telemetry()
            self._locked_resolution = (t.width, t.height) if (t.width > 0 and t.height > 0) else None
            self._step_tune.parameter_panel.set_geometry_locked(True)
            cfg = self._step_calib.get_pattern_config()
            self._session.reset(cfg, self._locked_resolution or (0, 0))
            self._footprints_by_idx.clear()
            self._step_calib.set_footprints([])
            self._step_calib.refresh_samples(self._session.samples, self._session.coverage())
            self._step_calib.show_calibration_result(None)
            self._step_calib.set_coaching("Hold the calibration board steadily in view to start", "info")

            lock_txt = (
                f"Locked {self._locked_resolution[0]}×{self._locked_resolution[1]}"
                if self._locked_resolution
                else "Resolution Locked"
            )
            self._step_calib.set_lock_text(lock_txt)
            cam_id = sanitize_camera_id(
                self._active_device,
                self._locked_resolution[0] if self._locked_resolution else 0,
                self._locked_resolution[1] if self._locked_resolution else 0,
            )
            self._step_calib.set_camera_id(cam_id)

            self._step_completed[1] = True
            self._step_enabled[2] = True
            self._go_to_step(2)
            self._set_status("Settings verified — move calibration target through empty areas.")
        else:
            self._set_status("Adjust settings and retry verification.")

    def _on_apply_fail(self, err: str) -> None:
        self._step_tune.set_busy(False)
        QtWidgets.QMessageBox.critical(self, "Setting Apply Error", err)

    # --- Step 2b: 3-Phase Closed-Loop Auto-Tuner (agent-cam-mcp architecture) ---

    def _on_auto_tune_requested(self, max_iter: int, priority_roi_px, use_vlm: bool, vlm_cfg: VLMConfig) -> None:
        if not self._backend.is_connected():
            self._step_tune.set_tuning(False)
            self._set_status("Connect a camera before running Auto-Tune.")
            return
        adapter = BackendTunerAdapter(self._backend)
        w = AutoTunerWorker(
            adapter=adapter,
            max_iterations=max_iter,
            priority_roi_px=priority_roi_px,
            use_vlm=use_vlm,
            vlm_config=vlm_cfg,
            settle_frames=4,
        )
        w.progress.connect(self._step_tune.update_tune_progress)
        w.finished_report.connect(self._on_auto_tune_done)
        w.failed.connect(self._on_auto_tune_fail)
        self._tune_worker = w
        self._track_worker(w)
        w.start()
        self._set_status("Running 3-phase Auto-Tune (one verified change at a time)…")

    def _on_auto_tune_cancel(self) -> None:
        if self._tune_worker is not None and self._tune_worker.isRunning():
            self._tune_worker.cancel()

    def _on_auto_tune_done(self, report: TuningReport) -> None:
        self._tune_worker = None
        self._step_tune.show_tuning_report(report)
        if report.cancelled:
            self._set_status("Auto-Tune cancelled — baseline restored.")
        else:
            self._set_status(
                f"Auto-Tune {report.comparison.verdict}: "
                f"{report.baseline_metrics.composite_score:.1f} → {report.final_metrics.composite_score:.1f}"
            )

    def _on_auto_tune_fail(self, err: str) -> None:
        self._tune_worker = None
        self._step_tune.set_tuning(False)
        QtWidgets.QMessageBox.warning(self, "Auto-Tune Error", err)
        self._set_status("Auto-Tune failed.")

    def _on_keep_tuned(self, report: TuningReport) -> None:
        self._last_verification_rows = list(report.verification_rows)
        self._step_tune.parameter_panel.load_preset_values(report.final_ros, report.final_v4l2)
        self._step_tune.parameter_panel.clear_pending()
        self._on_refresh_params()
        self._set_status("Applied & kept tuned camera settings.")

    def _on_revert_tuned(self, report: TuningReport) -> None:
        r_rev = {k: report.baseline_ros[k] for k in report.final_ros if k in report.baseline_ros}
        v_rev = {k: report.baseline_v4l2[k] for k in report.final_v4l2 if k in report.baseline_v4l2}
        if not r_rev and not v_rev:
            self._set_status("Already at baseline settings.")
            return
        self._on_apply_live(r_rev, v_rev)
        self._set_status("Reverted camera back to baseline settings.")

    # --- Step 3: Active Coaching Calibration Engine ---

    def _sync_footprints(self) -> None:
        active_ids = {s.index for s in self._session.active_samples()}
        quads = [q for idx, q in self._footprints_by_idx.items() if idx in active_ids]
        self._step_calib.set_footprints(quads)

    def _on_pattern_changed(self, cfg: PatternConfig) -> None:
        old = self._session.cfg
        geom_changed = (
            old.pattern_type != cfg.pattern_type
            or old.cols != cfg.cols
            or old.rows != cfg.rows
            or abs(old.square_size_m - cfg.square_size_m) > 1e-6
            or abs(old.marker_size_m - cfg.marker_size_m) > 1e-6
            or old.aruco_dict_name != cfg.aruco_dict_name
        )
        self._session.cfg = cfg
        if geom_changed and self._session.samples:
            self._session.reset(cfg, self._locked_resolution or (0, 0))
            self._footprints_by_idx.clear()
            self._step_calib.set_footprints([])
            self._step_calib.refresh_samples(self._session.samples, self._session.coverage())
            self._step_calib.show_calibration_result(None)
            self._set_status("Board pattern changed — cleared previous samples.")

    def _on_pattern_detected(self, bgr: np.ndarray, corners, ids, sharpness: float, _seq: int) -> None:
        self._latest_detect_bgr = bgr
        self._latest_detect_corners = corners
        self._latest_detect_ids = ids
        self._latest_detect_sharpness = sharpness

        cfg = self._step_calib.get_pattern_config()
        stats = self._session.coverage()
        coach_txt, coach_tone = _coaching_message(stats)

        if corners is None:
            self._step_calib.set_coaching(coach_txt, coach_tone)
            self._step_calib.update_frame(bgr)
            return

        now = time.monotonic()
        accepted = False
        if self._step_calib.auto_capture_enabled() and (now - self._last_auto_capture_ts) >= cfg.auto_capture_cooldown_s:
            ok, reason, rec = self._session.try_add_sample(bgr, corners, ids, sharpness)
            if ok and rec is not None:
                accepted = True
                self._last_auto_capture_ts = now
                h, w = bgr.shape[:2]
                quad = _corners_to_norm_quad(corners, cfg, w, h)
                if quad:
                    self._footprints_by_idx[rec.index] = quad
                self._sync_footprints()
                new_stats = self._session.coverage()
                coach_txt, coach_tone = _coaching_message(new_stats)
                self._step_calib.refresh_samples(self._session.samples, new_stats)
                self._step_calib.notify_capture_accepted(rec.index + 1)
            elif (now - self._last_reject_toast_ts) >= 1.1:
                self._last_reject_toast_ts = now
                low = reason.lower()
                if "blurry" in low:
                    self._step_calib.notify_capture_rejected("Too blurry — hold the board steady")
                elif "similar" in low:
                    self._step_calib.notify_capture_rejected("Too similar — move board to a new spot")

        self._step_calib.set_coaching(coach_txt, coach_tone)
        vis = draw_pattern_overlay(bgr, cfg, corners, ids, accepted=accepted)
        if self._session.last_result is not None:
            draw_pose_axes(
                vis, cfg, corners, ids,
                self._session.last_result.camera_matrix,
                self._session.last_result.distortion_coeffs,
            )
        self._step_calib.update_frame(vis)

    def _on_manual_capture(self) -> None:
        if self._latest_detect_bgr is None or self._latest_detect_corners is None:
            self._step_calib.notify_capture_rejected("No board detected in view")
            return
        ok, msg, rec = self._session.try_add_sample(
            self._latest_detect_bgr,
            self._latest_detect_corners,
            self._latest_detect_ids,
            self._latest_detect_sharpness,
            force_bypass_diversity=True,
            force_bypass_blur=False,
        )
        if ok and rec is not None:
            h, w = self._latest_detect_bgr.shape[:2]
            quad = _corners_to_norm_quad(self._latest_detect_corners, self._step_calib.get_pattern_config(), w, h)
            if quad:
                self._footprints_by_idx[rec.index] = quad
            self._sync_footprints()
            self._step_calib.refresh_samples(self._session.samples, self._session.coverage())
            self._step_calib.notify_capture_accepted(rec.index + 1)
        else:
            self._step_calib.notify_capture_rejected("Too blurry — hold still and try again" if "blurry" in msg.lower() else msg)

    def _on_clear_samples(self) -> None:
        self._session.reset(self._step_calib.get_pattern_config(), self._locked_resolution or (0, 0))
        self._footprints_by_idx.clear()
        self._step_calib.set_footprints([])
        self._step_calib.refresh_samples(self._session.samples, self._session.coverage())
        self._step_calib.show_calibration_result(None)
        self._step_completed[2] = False
        self._refresh_stepper()
        self._set_status("Cleared all captured samples.")

    def _on_sample_toggled(self, sample_index: int, enabled: bool) -> None:
        self._session.set_sample_enabled(sample_index, enabled)
        self._sync_footprints()
        self._step_calib.refresh_samples(self._session.samples, self._session.coverage())

    def _on_sample_removed(self, sample_index: int) -> None:
        self._session.remove_sample(sample_index)
        self._footprints_by_idx.pop(sample_index, None)
        self._sync_footprints()
        self._step_calib.refresh_samples(self._session.samples, self._session.coverage())

    def _on_auto_remove_outliers(self) -> None:
        res = self._session.last_result
        if res is None or not res.per_sample_errors:
            return
        active_cnt = len(self._session.active_samples())
        if active_cnt <= 6:
            return
        # Disable frames > 1.5x RMS (or the single worst frame if none exceed 1.5x RMS)
        threshold = max(0.7, res.rms_error * 1.45)
        bad = [idx for idx, err in res.per_sample_errors if err > threshold]
        if not bad:
            worst_idx, _ = max(res.per_sample_errors, key=lambda pair: pair[1])
            bad = [worst_idx]
        # Keep at least 5 active samples
        max_drop = active_cnt - 5
        for idx in sorted(bad, key=lambda i: dict(res.per_sample_errors)[i], reverse=True)[:max_drop]:
            self._session.set_sample_enabled(idx, False)
        self._sync_footprints()
        self._step_calib.refresh_samples(self._session.samples, self._session.coverage())
        self._set_status(f"Removed {min(len(bad), max_drop)} outlier frame(s) — recalibrating…")
        self._on_calibrate_requested()

    def _on_calibrate_requested(self) -> None:
        self._step_calib.set_calibrating(True)
        self._set_status("Running calibration…")
        w = CalibrateWorker(self._session)
        w.finished_ok.connect(self._on_calibrate_ok)
        w.failed.connect(self._on_calibrate_fail)
        self._track_worker(w)
        w.start()

    def _on_calibrate_ok(self, res: CalibrationResult) -> None:
        self._step_calib.set_calibrating(False)
        self._step_calib.show_calibration_result(res)
        self._step_calib.refresh_samples(self._session.samples, self._session.coverage())
        self._step_completed[2] = True
        self._refresh_stepper()
        self._set_status(f"Calibration complete — RMS {res.rms_error:.3f} px.")

    def _on_calibrate_fail(self, err: str) -> None:
        self._step_calib.set_calibrating(False)
        QtWidgets.QMessageBox.critical(self, "Calibration Failed", err)
        self._set_status("Calibration failed.")

    def _on_browse_output_dir(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Output Directory", self._default_output_dir)
        if d:
            self._step_calib.set_output_dir(d)

    def _on_save_bundle(self, output_root: str, raw_cam_id: str) -> None:
        if self._session.last_result is None or self._active_device is None:
            return
        res = self._session.last_result
        cam_id = sanitize_camera_id(self._active_device, res.image_width, res.image_height, raw_cam_id)
        self._step_calib.set_camera_id(cam_id)

        ros_snap, v4l2_snap = self._backend.collect_current_param_snapshot()
        bundle = save_calibration_bundle(
            output_root=output_root or self._default_output_dir,
            camera_id=cam_id,
            device=self._active_device,
            node_fqn=self._backend.node_fqn,
            result=res,
            pattern_cfg=self._session.cfg,
            ros_params=ros_snap,
            v4l2_params=v4l2_snap,
            verification_rows=self._last_verification_rows,
        )
        self._saved_bundle = bundle
        self._loaded_calib_ci = CameraInfoSnapshot(
            width=res.image_width,
            height=res.image_height,
            distortion_model=res.distortion_model,
            k=[float(x) for x in np.ravel(res.camera_matrix)],
            d=[float(x) for x in np.ravel(res.distortion_coeffs)],
            r=[float(x) for x in np.ravel(res.rectification_matrix)],
            p=[float(x) for x in np.ravel(res.projection_matrix)],
        )
        self._loaded_ros_params = ros_snap
        self._loaded_v4l2_params = v4l2_snap
        self._rectifier.configure(self._loaded_calib_ci, self._step_test.alpha_value())

        self._step_calib.show_saved_bundle(bundle.bundle_dir)
        self._step_test.set_bundle_ready(
            True,
            f"Bundle '{bundle.camera_id}' saved ({res.image_width}×{res.image_height}, RMS {res.rms_error:.3f} px).",
            bundle_dir=bundle.bundle_dir,
        )
        self._set_status(f"Saved calibration bundle: {bundle.camera_id}")

    # --- Step 4: Post-Calibration Test Mode ---

    def _on_open_saved_bundle(self) -> None:
        start_dir = self._default_output_dir if os.path.isdir(self._default_output_dir) else self._workspace_dir
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Open Saved Calibration Bundle", start_dir)
        if not d:
            return
        try:
            bundle, ci, ros_p, v4l2_p, meta = load_bundle_from_dir(d)
            self._saved_bundle = bundle
            self._loaded_calib_ci = ci
            self._loaded_ros_params = ros_p
            self._loaded_v4l2_params = v4l2_p
            self._rectifier.configure(ci, self._step_test.alpha_value())

            if self._active_device is None:
                dev_m = meta.get("device", {})
                drv_t = DriverType(dev_m.get("driver_type", "v4l2"))
                self._active_device = DeviceInfo(
                    device_id=bundle.camera_id,
                    name=dev_m.get("name", bundle.camera_id),
                    driver_type=drv_t,
                    serial_or_bus=dev_m.get("serial_or_bus", ""),
                    device_path=dev_m.get("device_path", ""),
                    usb_port_id=dev_m.get("usb_port_id", ""),
                    has_depth=bool(dev_m.get("has_depth", False)),
                    has_imu=bool(dev_m.get("has_imu", False)),
                    ros_node_name=dev_m.get("ros_node_name", ""),
                )
            if self._active_profile is None:
                self._active_profile = StreamProfile(ci.width, ci.height, 30.0, "MJPG")

            self._step_test.set_bundle_ready(
                True,
                f"Loaded '{bundle.camera_id}' ({ci.width}×{ci.height}, RMS {meta.get('rms_reprojection_error_px', '?')} px).",
                bundle_dir=bundle.bundle_dir,
            )
            self._go_to_step(3)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Load Bundle Failed", str(exc))

    def _on_launch_test_mode(self) -> None:
        if self._saved_bundle is None or self._active_device is None or self._loaded_calib_ci is None:
            QtWidgets.QMessageBox.information(
                self, "No Bundle Ready", "Save a calibration in Step 3 or open a saved bundle first."
            )
            return

        prof = self._active_profile or StreamProfile(
            self._loaded_calib_ci.width, self._loaded_calib_ci.height, 30.0, "MJPG"
        )
        if self._loaded_calib_ci.width > 0 and self._loaded_calib_ci.height > 0:
            prof = StreamProfile(
                self._loaded_calib_ci.width,
                self._loaded_calib_ci.height,
                prof.fps if prof.fps > 0 else 30.0,
                prof.pixel_format,
            )

        self._step_test.set_busy(True)
        self._go_to_step(3)
        self._set_status("Relaunching camera with saved calibration & settings…")

        w = TestModeLaunchWorker(
            backend=self._backend,
            device=self._active_device,
            profile=prof,
            v4l2_driver=self._active_v4l2_driver,
            camera_id=self._saved_bundle.camera_id,
            calib_yaml_path=self._saved_bundle.calibration_yaml_path,
            ros_params=self._loaded_ros_params,
            v4l2_params=self._loaded_v4l2_params,
            enable_depth=self._active_enable_depth,
            loaded_camera_info=self._loaded_calib_ci,
        )
        w.finished_ok.connect(self._on_test_launch_ok)
        w.failed.connect(self._on_test_launch_fail)
        self._track_worker(w)
        w.start()

    def _on_test_launch_ok(
        self,
        node_fqn: str,
        img_topic: str,
        ci_topic: str,
        _params,
        rows: List[VerificationRow],
        warnings: List[str],
        stream_ok: bool,
        stream_msg: str,
    ) -> None:
        self._step_test.set_busy(False)
        self._step_test.update_audit_table(rows)
        self._rectifier.configure(self._loaded_calib_ci, self._step_test.alpha_value())
        self._step_completed[3] = True
        self._refresh_stepper()
        self._tech_lbl.setText(
            f"Node: {node_fqn or '—'}  |  Image: {img_topic}  |  camera_info: {ci_topic or 'none'}  |  QoS: {self._backend.active_qos_label}"
        )
        self._set_status(f"Test Mode active — {stream_msg}")

    def _on_test_launch_fail(self, err: str) -> None:
        self._step_test.set_busy(False)
        QtWidgets.QMessageBox.critical(self, "Test Mode Error", err)
        self._set_status("Test Mode launch failed.")

    # --- UI Timer (30 Hz display, ~4 Hz telemetry & status pill) ---

    def _on_ui_timer(self) -> None:
        self._ui_tick += 1
        idx = self._stack.currentIndex()
        if not self._backend.is_connected():
            return

        bgr, seq = self._backend.get_latest_frame()
        if bgr is not None and seq != self._last_frame_seq_rendered:
            self._last_frame_seq_rendered = seq
            if idx == 1:
                self._step_tune.update_frame(bgr)
            elif idx == 3:
                self._rectifier.set_alpha(self._step_test.alpha_value())
                rect = self._rectifier.undistort(bgr)
                self._rms_frame_mod += 1
                if self._step_test.live_rms_enabled() and (self._rms_frame_mod % 5 == 0):
                    cfg = self._step_calib.get_pattern_config()
                    ok, corners, ids, _sharp = detect_pattern(bgr, cfg, refine=True)
                    if ok and corners is not None and self._rectifier.camera_matrix is not None:
                        rmse = draw_pose_axes(
                            bgr, cfg, corners, ids,
                            self._rectifier.camera_matrix,
                            self._rectifier.dist_coeffs,
                        )
                        self._step_test.set_live_rms(rmse)
                    else:
                        self._step_test.set_live_rms(None)
                self._step_test.update_pair(bgr, rect)

        if self._ui_tick % 8 == 0:
            t = self._backend.get_telemetry()
            dev_name = self._active_device.name if self._active_device else "Camera"
            health = "ok" if (t.is_streaming and not t.last_error) else ("err" if not t.is_streaming else "warn")
            self._stepper.set_camera_status(dev_name, t.fps, health)

            tf_str = ", ".join(t.tf_frames[:4]) if t.tf_frames else "none"
            self._tech_lbl.setText(
                f"Node: {self._backend.node_fqn or '—'}  |  Image: {t.image_topic or '—'} ({t.width}×{t.height} {t.encoding})  |  "
                f"Drops: {t.dropped_frames}  |  QoS: {t.qos_profile or '—'}  |  TF: {tf_str}"
            )
            if idx == 1:
                self._step_tune.update_telemetry(t)
            elif idx == 3:
                self._step_test.update_telemetry(
                    t, self._loaded_calib_ci, self._backend.get_camera_info()
                )

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self._tune_worker is not None and self._tune_worker.isRunning():
            self._tune_worker.cancel()
            self._tune_worker.wait(2500)
        if self._detect_worker.isRunning():
            self._detect_worker.stop()
            self._detect_worker.wait(1500)
        self._backend._stop_process_gracefully()
        for w in list(self._workers):
            if w.isRunning():
                w.wait(2000)
        self._backend.shutdown()
        super().closeEvent(event)
