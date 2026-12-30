"""Shared data models for the camera discovery, tuning, calibration, and verification pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class DriverType(str, Enum):
    REALSENSE = "realsense"
    V4L2 = "v4l2"
    EXISTING_ROS2 = "existing_ros2"


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    CLAMPED = "CLAMPED"
    MISMATCH = "MISMATCH"
    READ_ONLY = "READ-ONLY"
    ERROR = "ERROR"


class PatternType(str, Enum):
    CHECKERBOARD = "checkerboard"
    CHARUCO = "charuco"
    ACIRCLES = "acircles"


class DistortionModelType(str, Enum):
    PLUMB_BOB = "plumb_bob"
    RATIONAL_POLYNOMIAL = "rational_polynomial"


@dataclass(frozen=True)
class StreamProfile:
    width: int
    height: int
    fps: float
    pixel_format: str = ""

    def label(self) -> str:
        fps_str = f"{self.fps:g}"
        if self.pixel_format:
            return f"{self.width}x{self.height} @ {fps_str} fps ({self.pixel_format})"
        return f"{self.width}x{self.height} @ {fps_str} fps"

    def rs_profile_str(self) -> str:
        return f"{self.width}x{self.height}x{int(round(self.fps))}"


@dataclass
class DeviceInfo:
    device_id: str
    name: str
    driver_type: DriverType
    serial_or_bus: str = ""
    device_path: str = ""          # e.g., /dev/video0
    usb_port_id: str = ""          # e.g., usb-0000:00:14.0-7 or 2-3
    usb_speed_mbps: Optional[int] = None
    has_depth: bool = False
    has_imu: bool = False
    ros_node_name: str = ""        # For existing ROS 2 nodes
    ros_image_topic: str = ""
    ros_camera_info_topic: str = ""
    ros_depth_topic: str = ""
    profiles: List[StreamProfile] = field(default_factory=list)
    notes: str = ""
    metadata_nodes_filtered: List[str] = field(default_factory=list)

    def driver_display(self) -> str:
        if self.driver_type == DriverType.REALSENSE:
            return "Intel RealSense"
        if self.driver_type == DriverType.V4L2:
            return "V4L2 / UVC"
        return "Existing ROS 2 Node"


@dataclass
class ParamDescriptor:
    name: str
    source: str                    # "ros2" or "v4l2"
    value_type: str                # "bool", "int", "float", "string", "enum", "int_array", "float_array", "string_array", "bool_array"
    current_value: Any
    default_value: Any = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    step: Optional[float] = None
    choices: Dict[int, str] = field(default_factory=dict)  # enum int -> label
    description: str = ""
    read_only: bool = False
    inactive: bool = False
    category: str = "Other / Advanced"
    additional_constraints: str = ""

    @property
    def key(self) -> str:
        return f"{self.source}:{self.name}"


@dataclass
class VerificationRow:
    source: str
    name: str
    desired: Any
    actual: Any
    status: VerificationStatus
    message: str = ""


@dataclass
class StreamTelemetry:
    fps: float = 0.0
    width: int = 0
    height: int = 0
    encoding: str = ""
    frame_count: int = 0
    dropped_frames: int = 0
    underexposed_pct: float = 0.0
    overexposed_pct: float = 0.0
    mean_luma: float = 0.0
    is_streaming: bool = False
    qos_profile: str = ""
    image_topic: str = ""
    camera_info_topic: str = ""
    depth_topic: str = ""
    depth_encoding: str = ""
    depth_resolution: str = ""
    tf_frames: List[str] = field(default_factory=list)
    camera_info_summary: str = ""
    histogram: Optional[np.ndarray] = None
    last_error: str = ""


@dataclass
class PatternConfig:
    pattern_type: PatternType = PatternType.CHECKERBOARD
    cols: int = 9                  # inner corners for chessboard/acircles; squares for charuco
    rows: int = 6
    square_size_m: float = 0.025
    marker_size_m: float = 0.018   # ChArUco only
    aruco_dict_name: str = "4x4_50"
    distortion_model: DistortionModelType = DistortionModelType.PLUMB_BOB
    blur_threshold: float = 55.0   # Laplacian variance threshold
    min_diversity_dist: float = 0.2
    auto_capture_cooldown_s: float = 0.7


@dataclass
class CoverageStats:
    x_min: float = 0.0
    x_max: float = 0.0
    x_progress: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    y_progress: float = 0.0
    size_max: float = 0.0
    size_progress: float = 0.0
    skew_max: float = 0.0
    skew_progress: float = 0.0
    sample_count: int = 0
    good_enough: bool = False
    hint: str = "Hold calibration target in view to start collecting samples."


@dataclass
class SampleRecord:
    index: int
    params: Tuple[float, float, float, float]  # (X, Y, Size, Skew)
    corners: np.ndarray
    ids: Optional[np.ndarray]
    sharpness: float
    thumbnail: Optional[np.ndarray] = None
    reprojection_error: Optional[float] = None
    enabled: bool = True


@dataclass
class CalibrationResult:
    image_width: int
    image_height: int
    camera_matrix: np.ndarray          # 3x3
    distortion_coeffs: np.ndarray      # (1, N)
    distortion_model: str              # "plumb_bob" or "rational_polynomial"
    rectification_matrix: np.ndarray   # 3x3
    projection_matrix: np.ndarray      # 3x4
    rms_error: float
    per_sample_errors: List[Tuple[int, float]]  # (sample_index, rmse_px)
    sample_count: int
    used_sample_indices: List[int] = field(default_factory=list)


@dataclass
class CameraInfoSnapshot:
    width: int = 0
    height: int = 0
    distortion_model: str = ""
    k: List[float] = field(default_factory=list)
    d: List[float] = field(default_factory=list)
    r: List[float] = field(default_factory=list)
    p: List[float] = field(default_factory=list)
    frame_id: str = ""

    @property
    def is_populated(self) -> bool:
        return self.width > 0 and self.height > 0 and len(self.k) == 9 and self.k[0] > 0.0


@dataclass
class SavedBundle:
    camera_id: str
    bundle_dir: str
    calibration_yaml_path: str
    params_yaml_path: str
    metadata_json_path: str
    v4l2_params_yaml_path: str = ""
