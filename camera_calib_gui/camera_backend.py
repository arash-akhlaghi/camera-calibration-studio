"""ROS 2 Jazzy camera backend: node lifecycle, QoS-safe streaming, dynamic params, and verification."""

from __future__ import annotations

import collections
import os
import re
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import discovery, v4l2_controls
from .opencv_v4l2_backend import DirectOpenCVV4L2Capture
from .models import (
    CameraInfoSnapshot,
    DeviceInfo,
    DriverType,
    ParamDescriptor,
    StreamProfile,
    StreamTelemetry,
    VerificationRow,
    VerificationStatus,
)
from .param_rules import (
    build_verification_row,
    categorize_parameter,
    enforce_coupled_parameters,
    is_geometry_locked_param,
    order_parameter_writes,
)

try:
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from rcl_interfaces.msg import Parameter as RclParameter
    from rcl_interfaces.msg import ParameterType, ParameterValue
    from rcl_interfaces.srv import (
        DescribeParameters,
        GetParameters,
        ListParameters,
        SetParameters,
    )
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image
    from tf2_msgs.msg import TFMessage
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False


def _param_value_to_python(pv: Any) -> Tuple[str, Any]:
    """Convert `rcl_interfaces.msg.ParameterValue` to `(type_str, python_val)`."""
    t = pv.type
    if t == ParameterType.PARAMETER_BOOL:
        return "bool", bool(pv.bool_value)
    if t == ParameterType.PARAMETER_INTEGER:
        return "int", int(pv.integer_value)
    if t == ParameterType.PARAMETER_DOUBLE:
        return "float", float(pv.double_value)
    if t == ParameterType.PARAMETER_STRING:
        return "string", str(pv.string_value)
    if t == ParameterType.PARAMETER_BOOL_ARRAY:
        return "bool_array", [bool(x) for x in pv.bool_array_value]
    if t == ParameterType.PARAMETER_INTEGER_ARRAY:
        return "int_array", [int(x) for x in pv.integer_array_value]
    if t == ParameterType.PARAMETER_DOUBLE_ARRAY:
        return "float_array", [float(x) for x in pv.double_array_value]
    if t == ParameterType.PARAMETER_STRING_ARRAY:
        return "string_array", [str(x) for x in pv.string_array_value]
    return "unset", None


def _python_to_param_value(val: Any, target_type: str = "") -> Any:
    """Convert Python value to `rcl_interfaces.msg.ParameterValue` respecting target_type."""
    pv = ParameterValue()
    t = target_type.lower()
    if t == "bool" or (not t and isinstance(val, bool)):
        pv.type = ParameterType.PARAMETER_BOOL
        pv.bool_value = bool(val) if not isinstance(val, str) else val.strip().lower() in ("true", "1", "yes")
    elif t == "int" or (not t and isinstance(val, int) and not isinstance(val, bool)):
        pv.type = ParameterType.PARAMETER_INTEGER
        pv.integer_value = int(round(float(val)))
    elif t == "float" or (not t and isinstance(val, float)):
        pv.type = ParameterType.PARAMETER_DOUBLE
        pv.double_value = float(val)
    elif t == "string" or (not t and isinstance(val, str)):
        pv.type = ParameterType.PARAMETER_STRING
        pv.string_value = str(val)
    elif t == "bool_array":
        pv.type = ParameterType.PARAMETER_BOOL_ARRAY
        pv.bool_array_value = [bool(x) for x in val]
    elif t == "int_array":
        pv.type = ParameterType.PARAMETER_INTEGER_ARRAY
        pv.integer_array_value = [int(x) for x in val]
    elif t == "float_array":
        pv.type = ParameterType.PARAMETER_DOUBLE_ARRAY
        pv.double_array_value = [float(x) for x in val]
    elif t == "string_array":
        pv.type = ParameterType.PARAMETER_STRING_ARRAY
        pv.string_array_value = [str(x) for x in val]
    else:
        pv.type = ParameterType.PARAMETER_NOT_SET
    return pv


def _v4l2_pixel_format_to_usb_cam(fmt: str) -> str:
    low = (fmt or "").strip().lower()
    if "mjpg" in low or "mjpeg" in low:
        return "mjpeg2rgb"
    if "yuyv" in low or "yuy2" in low:
        return "yuyv2rgb"
    return "mjpeg2rgb"


def _v4l2_fourcc_for_v4l2_camera(fmt: str) -> str:
    low = (fmt or "").strip().upper()
    if "MJPG" in low or "MJPEG" in low:
        return "MJPG"
    if "YUYV" in low or "YUY2" in low:
        return "YUYV"
    return "MJPG"


class CameraBackend:
    """Thread-safe controller owning the ROS 2 helper node, spawned driver process, and streams."""

    def __init__(self, on_log: Optional[Callable[[str], None]] = None):
        self._log_cb = on_log
        self._lock = threading.RLock()
        self._ros_node: Optional[Any] = None
        self._executor: Optional[Any] = None
        self._spin_thread: Optional[threading.Thread] = None
        self._cb_group: Optional[Any] = None
        self._bridge = CvBridge() if ROS2_AVAILABLE else None
        self._ros_started = False

        # Subprocess management
        self._proc: Optional[subprocess.Popen] = None
        self._proc_output: Deque[str] = collections.deque(maxlen=200)
        self._proc_reader: Optional[threading.Thread] = None

        # Active connection state
        self.device: Optional[DeviceInfo] = None
        self.profile: Optional[StreamProfile] = None
        self.v4l2_driver: str = "usb_cam"  # "usb_cam" or "v4l2_camera"
        self.node_fqn: str = ""
        self.image_topic: str = ""
        self.is_compressed_topic: bool = False
        self.camera_info_topic: str = ""
        self.depth_topic: str = ""
        self.active_qos_label: str = ""

        # Subscriptions
        self._sub_img = None
        self._sub_ci = None
        self._sub_depth = None
        self._sub_tf = None

        # Latest frame & telemetry
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_time: float = 0.0
        self._frame_seq: int = 0
        self._frame_timestamps: Deque[float] = collections.deque(maxlen=60)
        self._last_msg_stamp: Optional[float] = None
        self._expected_period: float = 0.0
        self._dropped_frames: int = 0
        self._encoding: str = ""
        self._width: int = 0
        self._height: int = 0
        self._depth_encoding: str = ""
        self._depth_resolution: str = ""
        self._tf_frames: set = set()
        self._camera_info = CameraInfoSnapshot()
        self._last_error: str = ""
        self._hist_cache: Optional[np.ndarray] = None
        self._under_pct: float = 0.0
        self._over_pct: float = 0.0
        self._mean_luma: float = 0.0
        self._telemetry_frame_mod = 0

        # Parameter cache
        self._param_descriptors: Dict[str, ParamDescriptor] = {}
        self._owns_process = False
        self._shutting_down = False
        self._direct_backend = DirectOpenCVV4L2Capture(on_log=self._log)
        self._direct_mode = False

    def _log(self, msg: str) -> None:
        if self._log_cb:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    # --- ROS 2 helper node lifecycle ---

    def ensure_ros_started(self) -> bool:
        if not ROS2_AVAILABLE:
            self._last_error = "rclpy is not installed or ROS 2 Jazzy is not sourced."
            return False
        with self._lock:
            if self._ros_started:
                return True
            try:
                if not rclpy.ok():
                    rclpy.init(args=None)
                node_name = f"camera_calib_gui_{os.getpid()}"
                self._ros_node = Node(node_name)
                self._cb_group = ReentrantCallbackGroup()
                self._executor = SingleThreadedExecutor()
                self._executor.add_node(self._ros_node)
                self._spin_thread = threading.Thread(
                    target=self._spin_loop,
                    name="ros2_spin_worker",
                    daemon=True,
                )
                self._spin_thread.start()
                self._ros_started = True
                # Subscribe to /tf_static once for optional frame inspection (ros_2_jazzy.md)
                tf_qos = QoSProfile(
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=10,
                )
                self._sub_tf = self._ros_node.create_subscription(
                    TFMessage,
                    "/tf_static",
                    self._on_tf_static,
                    tf_qos,
                    callback_group=self._cb_group,
                )
                return True
            except Exception as exc:
                self._last_error = f"Failed to initialize ROS 2: {exc}"
                return False

    def _spin_loop(self) -> None:
        try:
            while self._executor is not None and rclpy.ok() and not self._shutting_down:
                self._executor.spin_once(timeout_sec=0.05)
        except Exception:
            pass

    @property
    def ros_node(self) -> Optional[Any]:
        return self._ros_node

    def is_connected(self) -> bool:
        if self._direct_mode:
            return self._direct_backend.is_open()
        return bool(self.image_topic and (self._sub_img is not None))

    @property
    def is_direct_mode(self) -> bool:
        return self._direct_mode

    def process_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get_recent_logs(self, lines: int = 30) -> str:
        return "\n".join(list(self._proc_output)[-lines:])

    # --- Discovery helper ---

    def discover_devices(self) -> Tuple[List[DeviceInfo], List[str]]:
        ros_node = self._ros_node if self.ensure_ros_started() else None
        return discovery.discover_all_devices(ros_node)

    # --- Subprocess management (graceful SIGINT teardown) ---

    def _spawn_process(self, cmd: List[str]) -> subprocess.Popen:
        self._proc_output.clear()
        self._log(f"Launching: {' '.join(cmd)}")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=os.environ.copy(),
        )
        self._proc = proc
        self._owns_process = True

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._proc_output.append(line.rstrip())
            except Exception:
                pass

        self._proc_reader = threading.Thread(target=_reader, daemon=True)
        self._proc_reader.start()
        return proc

    def _stop_process_gracefully(self, timeout_sigint: float = 5.0, timeout_sigterm: float = 2.0) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        self._owns_process = False
        if proc.poll() is not None:
            return
        self._log(f"Sending graceful SIGINT to camera driver process group (pid={proc.pid})...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except ProcessLookupError:
            return
        except OSError:
            try:
                proc.send_signal(signal.SIGINT)
            except OSError:
                return

        deadline = time.monotonic() + timeout_sigint
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self._log("Camera driver exited cleanly on SIGINT.")
                time.sleep(0.25)
                return
            time.sleep(0.1)

        self._log("Driver did not exit on SIGINT; sending SIGTERM...")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + timeout_sigterm
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self._log("Camera driver exited on SIGTERM.")
                time.sleep(0.25)
                return
            time.sleep(0.1)

        self._log("Driver unresponsive; sending SIGKILL to release device handle.")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            pass
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.25)

    # --- Connect / Launch / Relaunch ---

    def _build_launch_command(
        self,
        device: DeviceInfo,
        profile: StreamProfile,
        camera_info_url: str = "",
        camera_name_override: str = "",
        params_file: str = "",
        v4l2_driver: str = "usb_cam",
        enable_depth: bool = True,
    ) -> Tuple[List[str], str]:
        """Build ROS 2 launch/run command and return `(cmd, expected_node_substr)`."""
        # Sanitize a unique-ish camera name derived from device (never hardcoded to a specific model)
        raw_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", (camera_name_override or device.device_id).lower()).strip("_")
        if raw_slug and raw_slug[0].isdigit():
            raw_slug = f"cam_{raw_slug}"
        cam_name = raw_slug[:64] or "camera"
        yaml_cam_name = (camera_name_override or cam_name).strip()

        if device.driver_type == DriverType.REALSENSE:
            ns = cam_name
            cmd = [
                "ros2", "launch", "realsense2_camera", "rs_launch.py",
                f"camera_name:={cam_name}",
                f"camera_namespace:={ns}",
                f"rgb_camera.color_profile:={profile.rs_profile_str()}",
                f"enable_depth:={'true' if (enable_depth and device.has_depth) else 'false'}",
                f"align_depth.enable:={'true' if (enable_depth and device.has_depth) else 'false'}",
                f"enable_sync:={'true' if (enable_depth and device.has_depth) else 'false'}",
                "enable_infra1:=false",
                "enable_infra2:=false",
                "pointcloud.enable:=false",
            ]
            if enable_depth and device.has_depth:
                # Try matching depth profile to color resolution where common; otherwise let driver pick safe default
                if (profile.width, profile.height) in ((1280, 720), (848, 480), (640, 480)):
                    cmd.append(f"depth_module.depth_profile:={profile.rs_profile_str()}")
            if device.has_imu:
                cmd.extend(["enable_gyro:=true", "enable_accel:=true", "unite_imu_method:=2"])
            if device.serial_or_bus:
                # RealSense launch requires string quoting if numeric serial could be parsed as int
                cmd.append(f"serial_no:='{device.serial_or_bus}'")
            if params_file and os.path.isfile(params_file):
                cmd.append(f"config_file:={params_file}")
            return cmd, f"/{ns}/{cam_name}"

        # V4L2 / UVC
        if v4l2_driver == "v4l2_camera":
            cmd = [
                "ros2", "run", "v4l2_camera", "v4l2_camera_node",
                "--ros-args",
                "-r", f"__node:={cam_name}",
                "-p", f"video_device:={device.device_path}",
                "-p", f"image_size:=[{profile.width},{profile.height}]",
                "-p", f"pixel_format:={_v4l2_fourcc_for_v4l2_camera(profile.pixel_format)}",
                "-p", "output_encoding:=bgr8",
                "-p", f"camera_name:={yaml_cam_name}",
            ]
            if camera_info_url:
                cmd.extend(["-p", f"camera_info_url:={camera_info_url}"])
            return cmd, f"/{cam_name}"

        # Default: usb_cam (matches ros_2_jazzy.md)
        cmd = [
            "ros2", "run", "usb_cam", "usb_cam_node_exe",
            "--ros-args",
            "-r", f"__node:={cam_name}",
            "-p", f"video_device:={device.device_path}",
            "-p", f"image_width:={profile.width}",
            "-p", f"image_height:={profile.height}",
            "-p", f"framerate:={float(profile.fps):.1f}",
            "-p", f"pixel_format:={_v4l2_pixel_format_to_usb_cam(profile.pixel_format)}",
            "-p", f"camera_name:={yaml_cam_name}",
        ]
        if camera_info_url:
            cmd.extend(["-p", f"camera_info_url:={camera_info_url}"])
        return cmd, f"/{cam_name}"

    def _snapshot_image_topics(self) -> set:
        if self._ros_node is None:
            return set()
        try:
            return {
                t for t, types in self._ros_node.get_topic_names_and_types()
                if "sensor_msgs/msg/Image" in types or "sensor_msgs/msg/CompressedImage" in types
            }
        except Exception:
            return set()

    def _discover_spawned_node_and_topics(
        self,
        expected_node_fqn: str,
        pre_topics: set,
        timeout_s: float = 12.0,
    ) -> Tuple[str, str, str, str]:
        """Wait for newly spawned camera node & auto-discover node_fqn and topics."""
        assert self._ros_node is not None
        deadline = time.monotonic() + timeout_s
        first_seen_at: Optional[float] = None
        best_result: Optional[Tuple[str, str, str, str]] = None

        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Camera driver exited early (code {self._proc.returncode}).\n"
                    f"Recent log:\n{self.get_recent_logs(20)}"
                )
            try:
                topics = self._ros_node.get_topic_names_and_types()
            except Exception:
                time.sleep(0.25)
                continue

            img_candidates: List[Tuple[str, bool]] = []
            ci_candidates: List[str] = []
            depth_candidates: List[str] = []
            for tname, ttypes in topics:
                is_img = "sensor_msgs/msg/Image" in ttypes
                is_comp = "sensor_msgs/msg/CompressedImage" in ttypes
                if "sensor_msgs/msg/CameraInfo" in ttypes:
                    ci_candidates.append(tname)
                if is_img and "depth" in tname.lower():
                    depth_candidates.append(tname)
                if (is_img or is_comp) and "depth" not in tname.lower() and "infra" not in tname.lower():
                    if tname not in pre_topics or expected_node_fqn.split("/")[-1] in tname:
                        img_candidates.append((tname, is_comp and not is_img))

            # Fallback: check publishers matching expected_node_fqn
            if not img_candidates:
                for tname, ttypes in topics:
                    if ("sensor_msgs/msg/Image" in ttypes or "sensor_msgs/msg/CompressedImage" in ttypes) and "depth" not in tname.lower() and "infra" not in tname.lower():
                        try:
                            pubs = self._ros_node.get_publishers_info_by_topic(tname)
                            for p in pubs:
                                if "UNKNOWN" in p.node_name or "UNKNOWN" in p.node_namespace:
                                    continue
                                fqn = f"{p.node_namespace.rstrip('/')}/{p.node_name}"
                                if fqn == expected_node_fqn or p.node_name == expected_node_fqn.split("/")[-1]:
                                    img_candidates.append((tname, "sensor_msgs/msg/Image" not in ttypes))
                        except Exception:
                            pass

            if img_candidates:
                # Prefer raw color/image_raw topics over compressed/rect
                img_candidates.sort(key=lambda item: (
                    1 if item[1] else 0,
                    0 if ("color/image_raw" in item[0] or item[0].endswith("/image_raw")) else 1,
                    len(item[0]),
                ))
                chosen_img, chosen_is_comp = img_candidates[0]

                node_fqn = ""
                try:
                    pubs = self._ros_node.get_publishers_info_by_topic(chosen_img)
                    for p in pubs:
                        if "UNKNOWN" in p.node_name or "UNKNOWN" in p.node_namespace:
                            continue
                        ns = p.node_namespace.rstrip("/")
                        node_fqn = f"{ns}/{p.node_name}" if ns else f"/{p.node_name}"
                        break
                except Exception:
                    pass

                # Find matching camera_info topic
                base = re.sub(r"/(image_raw|image_rect|image_rect_color|image_color|image)(/compressed)?$", "", chosen_img)
                ci_topic = f"{base}/camera_info" if f"{base}/camera_info" in ci_candidates else ""
                if not ci_topic and ci_candidates:
                    for c in ci_candidates:
                        if "depth" not in c.lower() and "infra" not in c.lower():
                            ci_topic = c
                            break

                depth_topic = ""
                if depth_candidates:
                    depth_candidates.sort(key=lambda t: (0 if "aligned_depth" in t else 1, t))
                    depth_topic = depth_candidates[0]

                resolved_node = node_fqn or expected_node_fqn
                best_result = (resolved_node, chosen_img, ci_topic, depth_topic)

                # Wait briefly if DDS hasn't finished announcing raw image, camera_info, or real node FQN
                if (not chosen_is_comp) and ci_topic and node_fqn:
                    return best_result
                if first_seen_at is None:
                    first_seen_at = time.monotonic()
                elif (time.monotonic() - first_seen_at) >= 2.0:
                    return best_result

            time.sleep(0.2)

        if best_result is not None:
            return best_result

        raise TimeoutError(
            f"Timed out waiting for camera image topic from {expected_node_fqn}.\n"
            f"Recent driver output:\n{self.get_recent_logs(20)}"
        )

    def _qos_for_topic(self, topic: str) -> Tuple[Any, str]:
        """Match publisher QoS reliability dynamically (SensorDataQoS / BestEffort vs Reliable)."""
        reliability = ReliabilityPolicy.BEST_EFFORT
        durability = DurabilityPolicy.VOLATILE
        label = "BestEffort (SensorDataQoS)"
        if self._ros_node is not None:
            try:
                pubs = self._ros_node.get_publishers_info_by_topic(topic)
                if pubs:
                    p_qos = pubs[0].qos_profile
                    if p_qos.reliability == ReliabilityPolicy.RELIABLE:
                        reliability = ReliabilityPolicy.RELIABLE
                        label = "Reliable"
                    else:
                        reliability = ReliabilityPolicy.BEST_EFFORT
                        label = "BestEffort (SensorDataQoS)"
                    if p_qos.durability == DurabilityPolicy.TRANSIENT_LOCAL:
                        durability = DurabilityPolicy.TRANSIENT_LOCAL
            except Exception:
                pass
        qos = QoSProfile(
            reliability=reliability,
            durability=durability,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        return qos, label

    def _clear_subscriptions(self) -> None:
        if self._ros_node is None:
            return
        for attr in ("_sub_img", "_sub_ci", "_sub_depth"):
            sub = getattr(self, attr, None)
            if sub is not None:
                try:
                    self._ros_node.destroy_subscription(sub)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _subscribe_streams(self, img_topic: str, ci_topic: str, depth_topic: str) -> None:
        assert self._ros_node is not None
        self._clear_subscriptions()

        with self._frame_lock:
            self._latest_frame = None
            self._latest_frame_time = 0.0
            self._frame_seq = 0
            self._frame_timestamps.clear()
            self._last_msg_stamp = None
            self._dropped_frames = 0
            self._encoding = ""
            self._width = 0
            self._height = 0
            self._depth_encoding = ""
            self._depth_resolution = ""
            self._camera_info = CameraInfoSnapshot()
            self._hist_cache = None

        is_compressed = img_topic.endswith("/compressed")
        self.is_compressed_topic = is_compressed
        if not is_compressed:
            try:
                tdict = dict(self._ros_node.get_topic_names_and_types())
                if "sensor_msgs/msg/CompressedImage" in tdict.get(img_topic, []):
                    is_compressed = True
                    self.is_compressed_topic = True
            except Exception:
                pass

        qos, qos_label = self._qos_for_topic(img_topic)
        self.active_qos_label = qos_label
        msg_cls = CompressedImage if is_compressed else Image
        cb = self._on_compressed_image if is_compressed else self._on_raw_image
        self._sub_img = self._ros_node.create_subscription(
            msg_cls, img_topic, cb, qos, callback_group=self._cb_group
        )
        self.image_topic = img_topic

        if ci_topic:
            ci_qos, _ = self._qos_for_topic(ci_topic)
            self._sub_ci = self._ros_node.create_subscription(
                CameraInfo, ci_topic, self._on_camera_info, ci_qos, callback_group=self._cb_group
            )
            self.camera_info_topic = ci_topic
        else:
            self.camera_info_topic = ""

        if depth_topic:
            d_qos, _ = self._qos_for_topic(depth_topic)
            self._sub_depth = self._ros_node.create_subscription(
                Image, depth_topic, self._on_depth_image, d_qos, callback_group=self._cb_group
            )
            self.depth_topic = depth_topic
        else:
            self.depth_topic = ""

        self._log(f"Subscribed to {img_topic} [{qos_label}] (camera_info={ci_topic or 'none'})")

    def connect(
        self,
        device: DeviceInfo,
        profile: Optional[StreamProfile] = None,
        v4l2_driver: str = "usb_cam",
        camera_info_url: str = "",
        camera_name_override: str = "",
        params_file: str = "",
        enable_depth: bool = True,
        loaded_camera_info: Optional[CameraInfoSnapshot] = None,
    ) -> Tuple[str, str, str]:
        """Connect to existing ROS 2 node, spawn ROS 2 driver, or open Direct OpenCV/V4L2 fallback.

        Returns `(node_fqn, image_topic, camera_info_topic)`.
        """
        self.disconnect()
        self.device = device
        self.v4l2_driver = v4l2_driver
        chosen_profile = profile or (device.profiles[0] if device.profiles else StreamProfile(640, 480, 30, "MJPG"))
        self.profile = chosen_profile
        self._expected_period = (1.0 / chosen_profile.fps) if chosen_profile.fps > 0 else 0.0

        # Zero-ROS Direct OpenCV/V4L2 fallback for standard USB webcams
        if device.driver_type == DriverType.V4L2 and v4l2_driver == "direct_opencv":
            self._direct_mode = True
            node_fqn, img_topic, ci_topic = self._direct_backend.open(
                device=device,
                profile=chosen_profile,
                loaded_camera_info=loaded_camera_info,
            )
            self.node_fqn = node_fqn
            self.image_topic = img_topic
            self.camera_info_topic = ci_topic
            self.active_qos_label = "Direct V4L2 (No ROS 2)"
            return node_fqn, img_topic, ci_topic

        self._direct_mode = False
        if not self.ensure_ros_started():
            raise RuntimeError(self._last_error or "ROS 2 is unavailable.")

        if device.driver_type == DriverType.EXISTING_ROS2:
            self.node_fqn = device.ros_node_name
            self._subscribe_streams(
                device.ros_image_topic,
                device.ros_camera_info_topic,
                device.ros_depth_topic,
            )
            self._wait_for_first_frame(timeout_s=6.0)
            return self.node_fqn, self.image_topic, self.camera_info_topic

        pre_topics = self._snapshot_image_topics()
        cmd, expected_fqn = self._build_launch_command(
            device=device,
            profile=chosen_profile,
            camera_info_url=camera_info_url,
            camera_name_override=camera_name_override,
            params_file=params_file,
            v4l2_driver=v4l2_driver,
            enable_depth=enable_depth,
        )
        self._spawn_process(cmd)
        try:
            node_fqn, img_topic, ci_topic, depth_topic = self._discover_spawned_node_and_topics(
                expected_fqn, pre_topics, timeout_s=15.0
            )
            self.node_fqn = node_fqn
            self._subscribe_streams(img_topic, ci_topic, depth_topic)
            self._wait_for_first_frame(timeout_s=8.0)
            return self.node_fqn, self.image_topic, self.camera_info_topic
        except Exception:
            self.disconnect()
            raise

    def _wait_for_first_frame(self, timeout_s: float = 6.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._frame_lock:
                if self._latest_frame is not None:
                    return
            if self._owns_process and self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"Camera driver crashed before producing frames.\n{self.get_recent_logs(20)}"
                )
            time.sleep(0.1)
        # Do not hard-fail immediately if topic exists; report warning in telemetry
        self._last_error = f"Connected to {self.image_topic}, waiting for first frame..."
        self._log(self._last_error)

    def disconnect(self) -> None:
        if self._direct_mode:
            self._direct_backend.close()
            self._direct_mode = False
        self._clear_subscriptions()
        self._stop_process_gracefully()
        self.image_topic = ""
        self.camera_info_topic = ""
        self.depth_topic = ""
        self.node_fqn = ""
        self.active_qos_label = ""
        self._param_descriptors.clear()

    def shutdown(self) -> None:
        self._shutting_down = True
        self.disconnect()
        with self._lock:
            if self._sub_tf is not None and self._ros_node is not None:
                try:
                    self._ros_node.destroy_subscription(self._sub_tf)
                except Exception:
                    pass
                self._sub_tf = None
            if self._executor is not None:
                try:
                    self._executor.shutdown()
                except Exception:
                    pass
                self._executor = None
            if self._spin_thread is not None:
                self._spin_thread.join(timeout=1.5)
                self._spin_thread = None
            if self._ros_node is not None:
                try:
                    self._ros_node.destroy_node()
                except Exception:
                    pass
                self._ros_node = None
            if ROS2_AVAILABLE and self._ros_started:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                except Exception:
                    pass
            self._ros_started = False

    # --- Subscription callbacks (run on ROS 2 spin thread) ---

    def _decode_image_msg(self, msg: Any) -> Optional[np.ndarray]:
        enc = msg.encoding.lower() if hasattr(msg, "encoding") else ""
        try:
            if enc in ("bgr8", "rgb8", "mono8", "bgra8", "rgba8"):
                bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                return bgr
            if enc in ("16uc1", "mono16"):
                arr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                scaled = np.clip(arr.astype(np.float32) / 256.0, 0, 255).astype(np.uint8)
                return cv2.cvtColor(scaled, cv2.COLOR_GRAY2BGR)
            if "yuy" in enc or "yuv422" in enc:
                raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 2)
                code = cv2.COLOR_YUV2BGR_YUY2 if "yuy" in enc else cv2.COLOR_YUV2BGR_UYVY
                return cv2.cvtColor(raw, code)
            return self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            try:
                raw = np.frombuffer(msg.data, dtype=np.uint8)
                if raw.size == msg.height * msg.width * 3:
                    arr = raw.reshape(msg.height, msg.width, 3)
                    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if "rgb" in enc else arr.copy()
                if raw.size == msg.height * msg.width:
                    return cv2.cvtColor(raw.reshape(msg.height, msg.width), cv2.COLOR_GRAY2BGR)
            except Exception:
                return None
        return None

    def _record_frame(self, bgr: np.ndarray, enc: str, stamp_sec: Optional[float]) -> None:
        now = time.monotonic()
        with self._frame_lock:
            self._latest_frame = bgr
            self._latest_frame_time = now
            self._frame_seq += 1
            self._encoding = enc
            self._height, self._width = bgr.shape[:2]
            self._frame_timestamps.append(now)

            if stamp_sec is not None and self._last_msg_stamp is not None and self._expected_period > 0:
                dt_msg = stamp_sec - self._last_msg_stamp
                if dt_msg > 1.8 * self._expected_period and dt_msg < 5.0:
                    missed = max(1, int(round(dt_msg / self._expected_period)) - 1)
                    self._dropped_frames += missed
            if stamp_sec is not None:
                self._last_msg_stamp = stamp_sec

            self._telemetry_frame_mod += 1
            if self._telemetry_frame_mod % 3 == 1:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
                hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).ravel()
                total = float(gray.size) or 1.0
                self._hist_cache = hist
                self._under_pct = float(np.count_nonzero(gray <= 5)) * 100.0 / total
                self._over_pct = float(np.count_nonzero(gray >= 250)) * 100.0 / total
                self._mean_luma = float(np.mean(gray))
            self._last_error = ""

    def _on_raw_image(self, msg: Any) -> None:
        bgr = self._decode_image_msg(msg)
        if bgr is None:
            return
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self._record_frame(bgr, str(msg.encoding), stamp if stamp > 0 else None)

    def _on_compressed_image(self, msg: Any) -> None:
        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                return
            stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            self._record_frame(bgr, f"compressed:{msg.format}", stamp if stamp > 0 else None)
        except Exception:
            pass

    def _on_depth_image(self, msg: Any) -> None:
        with self._frame_lock:
            self._depth_encoding = str(msg.encoding)
            self._depth_resolution = f"{msg.width}x{msg.height}"

    def _on_camera_info(self, msg: Any) -> None:
        snap = CameraInfoSnapshot(
            width=int(msg.width),
            height=int(msg.height),
            distortion_model=str(msg.distortion_model),
            k=[float(x) for x in msg.k],
            d=[float(x) for x in msg.d],
            r=[float(x) for x in msg.r],
            p=[float(x) for x in msg.p],
            frame_id=str(msg.header.frame_id),
        )
        with self._frame_lock:
            self._camera_info = snap

    def _on_tf_static(self, msg: Any) -> None:
        with self._frame_lock:
            for tr in msg.transforms:
                self._tf_frames.add(f"{tr.header.frame_id} -> {tr.child_frame_id}")

    # --- Frame / Telemetry Accessors ---

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]:
        if self._direct_mode:
            return self._direct_backend.get_latest_frame()
        with self._frame_lock:
            if self._latest_frame is None:
                return None, self._frame_seq
            return self._latest_frame.copy(), self._frame_seq

    def get_camera_info(self) -> CameraInfoSnapshot:
        if self._direct_mode:
            return self._direct_backend.get_camera_info()
        with self._frame_lock:
            ci = self._camera_info
            return CameraInfoSnapshot(
                width=ci.width,
                height=ci.height,
                distortion_model=ci.distortion_model,
                k=list(ci.k),
                d=list(ci.d),
                r=list(ci.r),
                p=list(ci.p),
                frame_id=ci.frame_id,
            )

    def get_telemetry(self) -> StreamTelemetry:
        if self._direct_mode:
            return self._direct_backend.get_telemetry()
        now = time.monotonic()
        with self._frame_lock:
            ts = list(self._frame_timestamps)
            fps = 0.0
            if len(ts) >= 2 and (now - ts[-1]) < 2.5:
                dt_span = ts[-1] - ts[0]
                if dt_span > 1e-4:
                    fps = (len(ts) - 1) / dt_span
            is_streaming = self._latest_frame is not None and (now - self._latest_frame_time) < 2.5
            err = self._last_error
            if not is_streaming and self._owns_process and not self.process_alive():
                err = "Camera driver process exited unexpectedly (possible unplug or crash)."
            elif not is_streaming and self._frame_seq > 0:
                err = "Stream stalled (no frame received in >2.5s — check USB connection)."

            ci = self._camera_info
            ci_summary = "No camera_info received"
            if ci.is_populated:
                ci_summary = (
                    f"{ci.width}x{ci.height} {ci.distortion_model} | "
                    f"fx={ci.k[0]:.1f} fy={ci.k[4]:.1f} cx={ci.k[2]:.1f} cy={ci.k[5]:.1f}"
                )
            elif ci.width > 0:
                ci_summary = f"{ci.width}x{ci.height} (uncalibrated / zero K)"

            # Filter tf_static frames loosely matching current node name if many exist
            all_tf = sorted(self._tf_frames)
            node_leaf = self.node_fqn.split("/")[-1] if self.node_fqn else ""
            if node_leaf and len(all_tf) > 12:
                rel_tf = [f for f in all_tf if node_leaf in f or "camera" in f.lower() or "imu" in f.lower()]
                tf_list = rel_tf if rel_tf else all_tf[:12]
            else:
                tf_list = all_tf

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
                is_streaming=is_streaming,
                qos_profile=self.active_qos_label,
                image_topic=self.image_topic,
                camera_info_topic=self.camera_info_topic,
                depth_topic=self.depth_topic,
                depth_encoding=self._depth_encoding,
                depth_resolution=self._depth_resolution,
                tf_frames=tf_list,
                camera_info_summary=ci_summary,
                histogram=self._hist_cache.copy() if self._hist_cache is not None else None,
                last_error=err,
            )

    def check_stream_stability(self, wait_s: float = 1.0, expected_size: Optional[Tuple[int, int]] = None) -> Tuple[bool, str]:
        """Confirm frames are actively arriving at the expected resolution and healthy FPS."""
        t0 = self.get_telemetry()
        c0 = t0.frame_count
        time.sleep(wait_s)
        t1 = self.get_telemetry()
        dc = t1.frame_count - c0
        measured_fps = dc / max(wait_s, 0.1)
        if dc <= 0 or not t1.is_streaming:
            return False, f"No frames received over {wait_s:.1f}s ({t1.last_error or 'stream inactive'})."
        if expected_size and expected_size[0] > 0 and expected_size[1] > 0:
            if (t1.width, t1.height) != expected_size:
                return False, f"Resolution mismatch: live {t1.width}x{t1.height} != expected {expected_size[0]}x{expected_size[1]}."
        if measured_fps < 3.0:
            return False, f"Very low FPS ({measured_fps:.1f} Hz at {t1.width}x{t1.height})."
        return True, f"Healthy: {t1.width}x{t1.height} ({t1.encoding}) @ {measured_fps:.1f} FPS"

    # --- ROS 2 parameter service RPC (non-deadlocking via Event callback) ---

    def _call_service(self, srv_type: Any, srv_name: str, req: Any, timeout_s: float = 4.0) -> Tuple[bool, Any, str]:
        if self._ros_node is None:
            return False, None, "ROS 2 node not running"
        client = self._ros_node.create_client(srv_type, srv_name, callback_group=self._cb_group)
        try:
            if not client.wait_for_service(timeout_sec=min(timeout_s, 2.5)):
                return False, None, f"Service {srv_name} unavailable"
            future = client.call_async(req)
            ev = threading.Event()
            future.add_done_callback(lambda _f: ev.set())
            if not ev.wait(timeout=timeout_s):
                return False, None, f"Service call {srv_name} timed out"
            res = future.result()
            return True, res, ""
        except Exception as exc:
            return False, None, str(exc)
        finally:
            try:
                self._ros_node.destroy_client(client)
            except Exception:
                pass

    def list_ros_parameters(self) -> Tuple[List[ParamDescriptor], str]:
        """Introspect all ROS 2 node parameters via list/describe/get services."""
        if not self.node_fqn or not ROS2_AVAILABLE:
            return [], "No active ROS 2 camera node."
        base = self.node_fqn.rstrip("/")

        ok, list_res, err = self._call_service(
            ListParameters, f"{base}/list_parameters", ListParameters.Request()
        )
        if not ok or list_res is None:
            return [], f"list_parameters failed on {base}: {err}"

        names = sorted(n for n in list_res.result.names if n != "use_sim_time")
        if not names:
            return [], ""

        descs_by_name: Dict[str, Any] = {}
        vals_by_name: Dict[str, Tuple[str, Any]] = {}
        chunk = 40
        for i in range(0, len(names), chunk):
            batch = names[i : i + chunk]
            dreq = DescribeParameters.Request()
            dreq.names = batch
            ok_d, d_res, _ = self._call_service(DescribeParameters, f"{base}/describe_parameters", dreq, timeout_s=5.0)
            if ok_d and d_res is not None:
                for nm, desc in zip(batch, d_res.descriptors):
                    descs_by_name[nm] = desc

            greq = GetParameters.Request()
            greq.names = batch
            ok_g, g_res, _ = self._call_service(GetParameters, f"{base}/get_parameters", greq, timeout_s=5.0)
            if ok_g and g_res is not None:
                for nm, pv in zip(batch, g_res.values):
                    vals_by_name[nm] = _param_value_to_python(pv)

        out: List[ParamDescriptor] = []
        for nm in names:
            vtype, cur_val = vals_by_name.get(nm, ("unset", None))
            d = descs_by_name.get(nm)
            min_v: Optional[float] = None
            max_v: Optional[float] = None
            step_v: Optional[float] = None
            read_only = False
            description = ""
            extra = ""

            if d is not None:
                read_only = bool(d.read_only)
                description = str(d.description or "")
                extra = str(d.additional_constraints or "")
                if d.integer_range:
                    ir = d.integer_range[0]
                    min_v = float(ir.from_value)
                    max_v = float(ir.to_value)
                    step_v = float(ir.step) if ir.step > 0 else 1.0
                elif d.floating_point_range:
                    fr = d.floating_point_range[0]
                    min_v = float(fr.from_value)
                    max_v = float(fr.to_value)
                    step_v = float(fr.step) if fr.step > 0 else None
                if vtype == "unset":
                    type_map = {
                        ParameterType.PARAMETER_BOOL: "bool",
                        ParameterType.PARAMETER_INTEGER: "int",
                        ParameterType.PARAMETER_DOUBLE: "float",
                        ParameterType.PARAMETER_STRING: "string",
                        ParameterType.PARAMETER_BOOL_ARRAY: "bool_array",
                        ParameterType.PARAMETER_INTEGER_ARRAY: "int_array",
                        ParameterType.PARAMETER_DOUBLE_ARRAY: "float_array",
                        ParameterType.PARAMETER_STRING_ARRAY: "string_array",
                    }
                    vtype = type_map.get(d.type, "unset")

            if vtype == "unset":
                continue

            out.append(
                ParamDescriptor(
                    name=nm,
                    source="ros2",
                    value_type=vtype,
                    current_value=cur_val,
                    default_value=cur_val,
                    min_value=min_v,
                    max_value=max_v,
                    step=step_v,
                    description=description,
                    read_only=read_only,
                    category=categorize_parameter(nm),
                    additional_constraints=extra,
                )
            )
        return out, ""

    def introspect_all_parameters(self) -> Tuple[List[ParamDescriptor], List[str]]:
        """Query both ROS 2 node parameters and direct V4L2 hardware controls (if applicable)."""
        if self._direct_mode:
            params, notes = self._direct_backend.introspect_parameters()
            self._param_descriptors = {p.key: p for p in params}
            return params, notes
        notes: List[str] = []
        params: List[ParamDescriptor] = []

        ros_params, err = self.list_ros_parameters()
        if err:
            notes.append(err)
        params.extend(ros_params)

        if self.device is not None and self.device.driver_type == DriverType.V4L2 and self.device.device_path:
            if v4l2_controls.has_v4l2_ctl():
                v_params = v4l2_controls.list_v4l2_controls(self.device.device_path)
                params.extend(v_params)
            else:
                notes.append("v4l2-ctl not installed; only ROS 2 node parameters are shown.")

        self._param_descriptors = {p.key: p for p in params}
        return params, notes

    def get_ros_params(self, names: List[str]) -> Dict[str, Tuple[bool, Any, str]]:
        if not names or not self.node_fqn or not ROS2_AVAILABLE:
            return {}
        base = self.node_fqn.rstrip("/")
        out: Dict[str, Tuple[bool, Any, str]] = {}
        chunk = 40
        for i in range(0, len(names), chunk):
            batch = names[i : i + chunk]
            req = GetParameters.Request()
            req.names = batch
            ok, res, err = self._call_service(GetParameters, f"{base}/get_parameters", req, timeout_s=4.0)
            if ok and res is not None:
                for nm, pv in zip(batch, res.values):
                    t, val = _param_value_to_python(pv)
                    if t == "unset":
                        out[nm] = (False, None, "Parameter unset or missing")
                    else:
                        out[nm] = (True, val, "")
            else:
                for nm in batch:
                    out[nm] = (False, None, err or "get_parameters failed")
        return out

    def set_single_ros_param(self, name: str, value: Any, target_type: str = "") -> Tuple[bool, str]:
        if not self.node_fqn or not ROS2_AVAILABLE:
            return False, "No active ROS 2 camera node."
        base = self.node_fqn.rstrip("/")
        req = SetParameters.Request()
        msg = RclParameter()
        msg.name = name
        msg.value = _python_to_param_value(value, target_type)
        req.parameters = [msg]
        ok, res, err = self._call_service(SetParameters, f"{base}/set_parameters", req, timeout_s=4.0)
        if not ok or res is None:
            return False, err or "set_parameters failed"
        if not res.results:
            return False, "Empty SetParameters response"
        r0 = res.results[0]
        if not r0.successful:
            return False, str(r0.reason or "Rejected by driver")
        return True, ""

    def set_single_v4l2_ctrl(self, name: str, value: Any) -> Tuple[bool, str]:
        if self.device is None or not self.device.device_path:
            return False, "No V4L2 device path"
        return v4l2_controls.set_v4l2_control(self.device.device_path, name, value)

    def apply_and_verify(
        self,
        ros_changes: Dict[str, Any],
        v4l2_changes: Dict[str, Any],
        settling_delay_s: float = 0.45,
        skip_geometry_locked: bool = False,
    ) -> Tuple[List[VerificationRow], List[str]]:
        """Apply ROS 2 and V4L2 parameters in dependency order and strictly read back every one."""
        if self._direct_mode:
            return self._direct_backend.apply_and_verify(ros_changes, v4l2_changes, settling_delay_s=settling_delay_s)
        warnings: List[str] = []
        rows: List[VerificationRow] = []

        # Collect available names & current values for coupling checks
        ros_descs = {
            p.name: p for p in self._param_descriptors.values() if p.source == "ros2"
        }
        v4l2_descs = {
            p.name: p for p in self._param_descriptors.values() if p.source == "v4l2"
        }
        ros_current = {nm: d.current_value for nm, d in ros_descs.items()}

        # Enforce disparity coupling rule from ros_2_jazzy.md
        ros_filtered = dict(ros_changes)
        if skip_geometry_locked:
            for k in list(ros_filtered.keys()):
                if is_geometry_locked_param(k):
                    warnings.append(f"Skipped geometry-locked parameter '{k}' during Test Mode reload.")
                    ros_filtered.pop(k, None)

        ros_filtered, couple_warns = enforce_coupled_parameters(
            ros_filtered, list(ros_descs.keys()), ros_current
        )
        warnings.extend(couple_warns)

        # --- Step 1: Apply ROS 2 parameters in dependency order ---
        ros_errors: Dict[str, str] = {}
        ordered_ros = order_parameter_writes(ros_filtered)
        for nm, desired in ordered_ros:
            desc = ros_descs.get(nm)
            if desc is not None and desc.read_only:
                rows.append(
                    VerificationRow("ros2", nm, desired, desc.current_value, VerificationStatus.READ_ONLY, "Read-only parameter")
                )
                continue
            target_t = desc.value_type if desc else ""
            ok, msg = self.set_single_ros_param(nm, desired, target_t)
            if not ok:
                ros_errors[nm] = msg
            # Pause briefly after disabling/enabling auto modes or visual preset
            low_leaf = nm.lower().split(".")[-1]
            if any(k in low_leaf for k in ("auto_exposure", "auto_white_balance", "autofocus", "visual_preset", "hdr_enabled", "disparity")):
                time.sleep(0.15)

        # --- Step 2: Apply V4L2 hardware controls in dependency order ---
        v4l2_errors: Dict[str, str] = {}
        if v4l2_changes and self.device and self.device.device_path:
            ordered_v4l2 = order_parameter_writes(v4l2_changes)
            for nm, desired in ordered_v4l2:
                desc = v4l2_descs.get(nm)
                if desc is not None and desc.read_only:
                    rows.append(
                        VerificationRow("v4l2", nm, desired, desc.current_value, VerificationStatus.READ_ONLY, "Read-only control")
                    )
                    continue
                ok, msg = self.set_single_v4l2_ctrl(nm, desired)
                if not ok:
                    v4l2_errors[nm] = msg
                low = nm.lower()
                if any(k in low for k in ("auto_exposure", "white_balance_automatic", "focus_automatic")):
                    time.sleep(0.2)

        # --- Step 3: Settling delay so driver/UVC firmware commits registers ---
        if ordered_ros or v4l2_changes:
            time.sleep(max(0.1, settling_delay_s))

        # --- Step 4: Strict readback verification ---
        verify_ros_names = [nm for nm, _ in ordered_ros if not (ros_descs.get(nm) and ros_descs[nm].read_only)]
        if verify_ros_names:
            readback = self.get_ros_params(verify_ros_names)
            for nm, desired in ordered_ros:
                desc = ros_descs.get(nm)
                if desc and desc.read_only:
                    continue
                ok_r, actual, r_err = readback.get(nm, (False, None, "Missing readback"))
                err_txt = ros_errors.get(nm, "") or ("" if ok_r else r_err)
                row = build_verification_row("ros2", nm, desired, actual if ok_r else None, desc=desc, error_msg=err_txt)
                if ok_r and desc is not None:
                    desc.current_value = actual
                rows.append(row)

        if v4l2_changes and self.device and self.device.device_path:
            verify_v4l2_types = {
                nm: (v4l2_descs[nm].value_type if nm in v4l2_descs else "int")
                for nm in v4l2_changes
                if not (v4l2_descs.get(nm) and v4l2_descs[nm].read_only)
            }
            if verify_v4l2_types:
                rb_v = v4l2_controls.get_v4l2_controls_batch(self.device.device_path, verify_v4l2_types)
                for nm, desired in order_parameter_writes(v4l2_changes):
                    desc = v4l2_descs.get(nm)
                    if desc and desc.read_only:
                        continue
                    ok_r, actual, r_err = rb_v.get(nm, (False, None, "Missing V4L2 readback"))
                    err_txt = v4l2_errors.get(nm, "") or ("" if ok_r else r_err)
                    row = build_verification_row("v4l2", nm, desired, actual if ok_r else None, desc=desc, error_msg=err_txt)
                    if ok_r and desc is not None:
                        desc.current_value = actual
                    rows.append(row)

        return rows, warnings

    def collect_current_param_snapshot(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Read back fresh snapshots of current tunable ROS 2 and V4L2 parameters."""
        if self._direct_mode:
            return self._direct_backend.collect_param_snapshot()
        ros_map: Dict[str, Any] = {}
        v4l2_map: Dict[str, Any] = {}
        ros_names = [p.name for p in self._param_descriptors.values() if p.source == "ros2" and not p.read_only]
        if ros_names:
            rb = self.get_ros_params(ros_names)
            for nm in ros_names:
                ok, val, _ = rb.get(nm, (False, None, ""))
                if ok:
                    ros_map[nm] = val
                elif f"ros2:{nm}" in self._param_descriptors:
                    ros_map[nm] = self._param_descriptors[f"ros2:{nm}"].current_value

        if self.device and self.device.device_path:
            v_types = {
                p.name: p.value_type
                for p in self._param_descriptors.values()
                if p.source == "v4l2" and not p.read_only
            }
            if v_types:
                rb_v = v4l2_controls.get_v4l2_controls_batch(self.device.device_path, v_types)
                for nm in v_types:
                    ok, val, _ = rb_v.get(nm, (False, None, ""))
                    if ok:
                        v4l2_map[nm] = val
                    elif f"v4l2:{nm}" in self._param_descriptors:
                        v4l2_map[nm] = self._param_descriptors[f"v4l2:{nm}"].current_value
        return ros_map, v4l2_map
