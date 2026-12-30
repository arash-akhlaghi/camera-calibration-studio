"""Background QThread workers keeping all I/O, ROS 2 RPCs, and OpenCV math off the Qt UI thread."""

from __future__ import annotations

import traceback
from typing import Any, Dict, List, Optional, Tuple

from .camera_backend import CameraBackend
from .calibrator import CalibrationSession
from .models import CameraInfoSnapshot, DeviceInfo, StreamProfile
from .qt_compat import QThread, Signal


class DiscoveryWorker(QThread):
    finished_ok = Signal(object, object)  # (List[DeviceInfo], List[str] notes)
    failed = Signal(str)

    def __init__(self, backend: CameraBackend):
        super().__init__()
        self._backend = backend

    def run(self) -> None:
        try:
            devices, notes = self._backend.discover_devices()
            self.finished_ok.emit(devices, notes)
        except Exception as exc:
            self.failed.emit(f"{exc}\n{traceback.format_exc()}")


class ConnectWorker(QThread):
    finished_ok = Signal(str, str, str, object, object)  # node_fqn, img_topic, ci_topic, params, notes
    failed = Signal(str)

    def __init__(
        self,
        backend: CameraBackend,
        device: DeviceInfo,
        profile: Optional[StreamProfile],
        v4l2_driver: str = "usb_cam",
        enable_depth: bool = True,
        camera_info_url: str = "",
        camera_name_override: str = "",
    ):
        super().__init__()
        self._backend = backend
        self._device = device
        self._profile = profile
        self._v4l2_driver = v4l2_driver
        self._enable_depth = enable_depth
        self._camera_info_url = camera_info_url
        self._camera_name_override = camera_name_override

    def run(self) -> None:
        try:
            node_fqn, img_topic, ci_topic = self._backend.connect(
                device=self._device,
                profile=self._profile,
                v4l2_driver=self._v4l2_driver,
                camera_info_url=self._camera_info_url,
                camera_name_override=self._camera_name_override,
                enable_depth=self._enable_depth,
            )
            params, notes = self._backend.introspect_all_parameters()
            self.finished_ok.emit(node_fqn, img_topic, ci_topic, params, notes)
        except Exception as exc:
            self.failed.emit(str(exc))


class RefreshParamsWorker(QThread):
    finished_ok = Signal(object, object)  # (params, notes)
    failed = Signal(str)

    def __init__(self, backend: CameraBackend):
        super().__init__()
        self._backend = backend

    def run(self) -> None:
        try:
            params, notes = self._backend.introspect_all_parameters()
            self.finished_ok.emit(params, notes)
        except Exception as exc:
            self.failed.emit(str(exc))


class ApplyVerifyWorker(QThread):
    finished_ok = Signal(object, object, bool, str)  # rows, warnings, stream_ok, stream_msg
    failed = Signal(str)

    def __init__(
        self,
        backend: CameraBackend,
        ros_changes: Dict[str, Any],
        v4l2_changes: Dict[str, Any],
        expected_size: Optional[Tuple[int, int]] = None,
        check_stream: bool = True,
        skip_geometry_locked: bool = False,
    ):
        super().__init__()
        self._backend = backend
        self._ros_changes = ros_changes
        self._v4l2_changes = v4l2_changes
        self._expected_size = expected_size
        self._check_stream = check_stream
        self._skip_geometry_locked = skip_geometry_locked

    def run(self) -> None:
        try:
            rows, warnings = self._backend.apply_and_verify(
                self._ros_changes,
                self._v4l2_changes,
                settling_delay_s=0.45,
                skip_geometry_locked=self._skip_geometry_locked,
            )
            stream_ok, stream_msg = (True, "Stream check skipped.")
            if self._check_stream:
                stream_ok, stream_msg = self._backend.check_stream_stability(
                    wait_s=1.0, expected_size=self._expected_size
                )
            self.finished_ok.emit(rows, warnings, stream_ok, stream_msg)
        except Exception as exc:
            self.failed.emit(str(exc))


class CalibrateWorker(QThread):
    finished_ok = Signal(object)  # CalibrationResult
    failed = Signal(str)

    def __init__(self, session: CalibrationSession):
        super().__init__()
        self._session = session

    def run(self) -> None:
        try:
            result = self._session.calibrate()
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class TestModeLaunchWorker(QThread):
    finished_ok = Signal(str, str, str, object, object, object, bool, str)
    # node_fqn, img_topic, ci_topic, params, rows, warnings, stream_ok, stream_msg
    failed = Signal(str)

    def __init__(
        self,
        backend: CameraBackend,
        device: DeviceInfo,
        profile: StreamProfile,
        v4l2_driver: str,
        camera_id: str,
        calib_yaml_path: str,
        ros_params: Dict[str, Any],
        v4l2_params: Dict[str, Any],
        enable_depth: bool = True,
        loaded_camera_info: Optional[CameraInfoSnapshot] = None,
    ):
        super().__init__()
        self._backend = backend
        self._device = device
        self._profile = profile
        self._v4l2_driver = v4l2_driver
        self._camera_id = camera_id
        self._calib_yaml_path = calib_yaml_path
        self._ros_params = ros_params
        self._v4l2_params = v4l2_params
        self._enable_depth = enable_depth
        self._loaded_camera_info = loaded_camera_info

    def run(self) -> None:
        try:
            # Reuse existing external node cleanly without spawning/killing if EXISTING_ROS2
            from .models import DriverType
            if self._device.driver_type == DriverType.EXISTING_ROS2:
                node_fqn = self._backend.node_fqn or self._device.ros_node_name
                if not self._backend.is_connected():
                    node_fqn, img_topic, ci_topic = self._backend.connect(
                        device=self._device,
                        profile=self._profile,
                    )
                else:
                    img_topic = self._backend.image_topic
                    ci_topic = self._backend.camera_info_topic
            else:
                camera_info_url = f"file://{self._calib_yaml_path}"
                node_fqn, img_topic, ci_topic = self._backend.connect(
                    device=self._device,
                    profile=self._profile,
                    v4l2_driver=self._v4l2_driver,
                    camera_info_url=camera_info_url,
                    camera_name_override=self._camera_id,
                    enable_depth=self._enable_depth,
                    loaded_camera_info=self._loaded_camera_info,
                )

            params, notes = self._backend.introspect_all_parameters()
            # Filter out geometry-locked params & camera_info_url when re-applying saved preset
            filtered_ros = {
                k: v for k, v in self._ros_params.items()
                if k not in ("camera_info_url", "camera_name", "video_device")
            }
            rows, warnings = self._backend.apply_and_verify(
                filtered_ros,
                self._v4l2_params,
                settling_delay_s=0.5,
                skip_geometry_locked=True,
            )
            warnings = list(notes) + warnings
            expected = (self._profile.width, self._profile.height) if self._profile.width > 0 else None
            stream_ok, stream_msg = self._backend.check_stream_stability(wait_s=1.0, expected_size=expected)
            self.finished_ok.emit(node_fqn, img_topic, ci_topic, params, rows, warnings, stream_ok, stream_msg)
        except Exception as exc:
            self.failed.emit(str(exc))


class PatternDetectWorker(QThread):
    """Background corner detector polling latest frame index without blocking the Qt event loop."""

    detected = Signal(object, object, object, float, int)  # bgr, corners, ids, sharpness, seq

    def __init__(self, backend: CameraBackend, cfg_getter, active_getter):
        super().__init__()
        self._backend = backend
        self._cfg_getter = cfg_getter
        self._active_getter = active_getter
        self._running = True
        self._last_seq = -1

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        from .calibrator import detect_pattern
        while self._running:
            if not self._active_getter():
                self.msleep(80)
                continue
            bgr, seq = self._backend.get_latest_frame()
            if bgr is None or seq == self._last_seq:
                self.msleep(35)
                continue
            self._last_seq = seq
            cfg = self._cfg_getter()
            try:
                ok, corners, ids, sharpness = detect_pattern(bgr, cfg, refine=True)
                self.detected.emit(bgr, corners if ok else None, ids if ok else None, sharpness, seq)
            except Exception:
                self.detected.emit(bgr, None, None, 0.0, seq)
            self.msleep(20)
