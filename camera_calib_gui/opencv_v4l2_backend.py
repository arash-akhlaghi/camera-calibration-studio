"""Zero-ROS fallback backend using OpenCV VideoCapture (V4L2) + v4l2-ctl hardware controls.

Used when ROS 2 or `usb_cam` / `v4l2_camera` is unavailable and the user declines installing
ROS packages. Produces identical frames, telemetry, V4L2 parameter verification, and
ROS-compatible calibration YAML bundles.
"""

from __future__ import annotations

import collections
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import v4l2_controls
from .models import (
    CameraInfoSnapshot,
    DeviceInfo,
    ParamDescriptor,
    StreamProfile,
    StreamTelemetry,
    VerificationRow,
    VerificationStatus,
)
from .param_rules import build_verification_row, order_parameter_writes


class DirectOpenCVV4L2Capture:
    """Thread-safe V4L2 webcam capture loop via OpenCV `cv2.VideoCapture`."""

    def __init__(self, on_log=None):
        self._log_cb = on_log
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame_lock = threading.Lock()

        self.device: Optional[DeviceInfo] = None
        self.profile: Optional[StreamProfile] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_time: float = 0.0
        self._frame_seq: int = 0
        self._frame_timestamps: Deque[float] = collections.deque(maxlen=60)
        self._dropped_frames: int = 0
        self._expected_period: float = 0.0
        self._width: int = 0
        self._height: int = 0
        self._encoding: str = "bgr8"
        self._hist_cache: Optional[np.ndarray] = None
        self._under_pct: float = 0.0
        self._over_pct: float = 0.0
        self._mean_luma: float = 0.0
        self._mod: int = 0
        self._last_error: str = ""
        self._camera_info = CameraInfoSnapshot()
        self._param_descriptors: Dict[str, ParamDescriptor] = {}

    def _log(self, msg: str) -> None:
        if self._log_cb:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    def open(
        self,
        device: DeviceInfo,
        profile: StreamProfile,
        loaded_camera_info: Optional[CameraInfoSnapshot] = None,
    ) -> Tuple[str, str, str]:
        self.close()
        self.device = device
        self.profile = profile
        self._expected_period = (1.0 / profile.fps) if profile.fps > 0 else 0.0
        target = device.device_path or 0

        cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open V4L2 device {target} via OpenCV.")

        if profile.pixel_format:
            fourcc_str = profile.pixel_format.upper()[:4]
            if len(fourcc_str) == 4:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))
        if profile.width > 0 and profile.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(profile.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(profile.height))
        if profile.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(profile.fps))

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._log(f"Opened {target} via Direct OpenCV/V4L2 ({actual_w}x{actual_h}).")

        with self._frame_lock:
            self._cap = cap
            self._latest_frame = None
            self._latest_frame_time = 0.0
            self._frame_seq = 0
            self._frame_timestamps.clear()
            self._dropped_frames = 0
            self._width = actual_w
            self._height = actual_h
            self._encoding = f"direct:{profile.pixel_format or 'BGR'}"
            self._last_error = ""
            self._hist_cache = None
            self._camera_info = loaded_camera_info if loaded_camera_info is not None else CameraInfoSnapshot()

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="opencv_v4l2_capture", daemon=True)
        self._thread.start()

        # Wait briefly for first frame
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            with self._frame_lock:
                if self._latest_frame is not None:
                    break
            time.sleep(0.05)

        return (f"direct://{device.device_id}", f"direct://{target}", "")

    def _capture_loop(self) -> None:
        fail_streak = 0
        prev_t: Optional[float] = None
        while self._running:
            cap = self._cap
            if cap is None or not cap.isOpened():
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                fail_streak += 1
                if fail_streak >= 15:
                    with self._frame_lock:
                        self._last_error = "Camera read failed repeatedly (device unplugged or busy)."
                    time.sleep(0.1)
                else:
                    time.sleep(0.02)
                continue
            fail_streak = 0
            now = time.monotonic()
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_frame_time = now
                self._frame_seq += 1
                self._height, self._width = frame.shape[:2]
                self._frame_timestamps.append(now)
                if prev_t is not None and self._expected_period > 0:
                    dt_s = now - prev_t
                    if dt_s > 1.8 * self._expected_period and dt_s < 5.0:
                        self._dropped_frames += max(1, int(round(dt_s / self._expected_period)) - 1)
                prev_t = now
                self._mod += 1
                if self._mod % 3 == 1:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                    self._hist_cache = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
                    total = float(gray.size) or 1.0
                    self._under_pct = float(np.count_nonzero(gray <= 5)) * 100.0 / total
                    self._over_pct = float(np.count_nonzero(gray >= 250)) * 100.0 / total
                    self._mean_luma = float(np.mean(gray))
                self._last_error = ""

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._param_descriptors.clear()
        self._log("Closed Direct OpenCV/V4L2 capture handle.")

    def is_open(self) -> bool:
        return self._cap is not None and self._running

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]:
        with self._frame_lock:
            if self._latest_frame is None:
                return None, self._frame_seq
            return self._latest_frame.copy(), self._frame_seq

    def get_camera_info(self) -> CameraInfoSnapshot:
        with self._frame_lock:
            ci = self._camera_info
            return CameraInfoSnapshot(
                width=ci.width, height=ci.height, distortion_model=ci.distortion_model,
                k=list(ci.k), d=list(ci.d), r=list(ci.r), p=list(ci.p), frame_id=ci.frame_id,
            )

    def get_telemetry(self) -> StreamTelemetry:
        now = time.monotonic()
        with self._frame_lock:
            ts = list(self._frame_timestamps)
            fps = 0.0
            if len(ts) >= 2 and (now - ts[-1]) < 2.5:
                dt_span = ts[-1] - ts[0]
                if dt_span > 1e-4:
                    fps = (len(ts) - 1) / dt_span
            streaming = self._latest_frame is not None and (now - self._latest_frame_time) < 2.5
            ci = self._camera_info
            ci_summary = "Direct OpenCV/V4L2 mode (no ROS 2 camera_info topic)"
            if ci.is_populated:
                ci_summary = f"Saved YAML: {ci.width}x{ci.height} fx={ci.k[0]:.1f} fy={ci.k[4]:.1f}"
            target = self.device.device_path if self.device else ""
            return StreamTelemetry(
                fps=fps,
                width=self._width,
                height=self._height,
                encoding=self._encoding,
                frame_count=self._frame_seq,
                dropped_frames=self._dropped_frames,
                underexposed_pct=self._under_pct,
                overexposed_pct=self._over_pct,
                mean_luma=self._mean_luma,
                is_streaming=streaming,
                qos_profile="Direct V4L2 (No ROS 2)",
                image_topic=f"direct://{target}",
                camera_info_topic="",
                camera_info_summary=ci_summary,
                histogram=self._hist_cache.copy() if self._hist_cache is not None else None,
                last_error=self._last_error,
            )

    def introspect_parameters(self) -> Tuple[List[ParamDescriptor], List[str]]:
        notes = ["Running in Direct OpenCV/V4L2 fallback mode (no ROS 2 driver node)."]
        params: List[ParamDescriptor] = []
        if self.device and self.device.device_path:
            if v4l2_controls.has_v4l2_ctl():
                params = v4l2_controls.list_v4l2_controls(self.device.device_path)
            else:
                notes.append("v4l2-ctl not installed — install `v4l-utils` to tune hardware controls.")
        self._param_descriptors = {p.key: p for p in params}
        return params, notes

    def apply_and_verify(
        self,
        ros_changes: Dict[str, Any],
        v4l2_changes: Dict[str, Any],
        settling_delay_s: float = 0.45,
    ) -> Tuple[List[VerificationRow], List[str]]:
        rows: List[VerificationRow] = []
        warnings: List[str] = []
        if ros_changes:
            warnings.append(f"Ignored {len(ros_changes)} ROS 2 parameter(s) in Direct OpenCV/V4L2 mode.")
        if not v4l2_changes or not self.device or not self.device.device_path:
            return rows, warnings

        v4l2_descs = {p.name: p for p in self._param_descriptors.values() if p.source == "v4l2"}
        errors: Dict[str, str] = {}
        ordered = order_parameter_writes(v4l2_changes)
        for nm, desired in ordered:
            desc = v4l2_descs.get(nm)
            if desc and desc.read_only:
                rows.append(VerificationRow("v4l2", nm, desired, desc.current_value, VerificationStatus.READ_ONLY, "Read-only control"))
                continue
            ok, msg = v4l2_controls.set_v4l2_control(self.device.device_path, nm, desired)
            if not ok:
                errors[nm] = msg
            if any(k in nm.lower() for k in ("auto_exposure", "white_balance_automatic", "focus_automatic")):
                time.sleep(0.2)

        time.sleep(max(0.1, settling_delay_s))

        verify_types = {
            nm: (v4l2_descs[nm].value_type if nm in v4l2_descs else "int")
            for nm in v4l2_changes
            if not (v4l2_descs.get(nm) and v4l2_descs[nm].read_only)
        }
        if verify_types:
            rb = v4l2_controls.get_v4l2_controls_batch(self.device.device_path, verify_types)
            for nm, desired in ordered:
                desc = v4l2_descs.get(nm)
                if desc and desc.read_only:
                    continue
                ok_r, actual, r_err = rb.get(nm, (False, None, "Missing V4L2 readback"))
                err_txt = errors.get(nm, "") or ("" if ok_r else r_err)
                row = build_verification_row("v4l2", nm, desired, actual if ok_r else None, desc=desc, error_msg=err_txt)
                if ok_r and desc is not None:
                    desc.current_value = actual
                rows.append(row)
        return rows, warnings

    def collect_param_snapshot(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not self.device or not self.device.device_path or not self._param_descriptors:
            return {}, {}
        v_types = {
            p.name: p.value_type
            for p in self._param_descriptors.values()
            if p.source == "v4l2" and not p.read_only
        }
        if not v_types:
            return {}, {}
        rb = v4l2_controls.get_v4l2_controls_batch(self.device.device_path, v_types)
        out: Dict[str, Any] = {}
        for nm in v_types:
            ok, val, _ = rb.get(nm, (False, None, ""))
            if ok:
                out[nm] = val
            elif f"v4l2:{nm}" in self._param_descriptors:
                out[nm] = self._param_descriptors[f"v4l2:{nm}"].current_value
        return {}, out
