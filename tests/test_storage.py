"""Unit tests for camera-named bundle persistence and ROS 2 YAML formatting."""

import os
import tempfile
import numpy as np

from camera_calib_gui.models import (
    CalibrationResult,
    DeviceInfo,
    DriverType,
    PatternConfig,
    VerificationRow,
    VerificationStatus,
)
from camera_calib_gui.storage import (
    load_bundle_from_dir,
    load_preset_yaml,
    load_ros_camera_info_yaml,
    sanitize_camera_id,
    save_calibration_bundle,
    save_preset_yaml,
)


def test_sanitize_camera_id():
    rs = DeviceInfo(
        device_id="rs_1",
        name="Intel RealSense D456",
        driver_type=DriverType.REALSENSE,
        serial_or_bus="218622274999",
        device_path="/dev/video4",
    )
    assert sanitize_camera_id(rs, 1280, 720) == "intel_realsense_d456_218622274999_1280x720"

    uvc = DeviceInfo(
        device_id="v4l2_video0",
        name="Logitech C920",
        driver_type=DriverType.V4L2,
        serial_or_bus="/dev/video0",
        device_path="/dev/video0",
    )
    assert sanitize_camera_id(uvc, 640, 480) == "logitech_c920_640x480"
    assert sanitize_camera_id(uvc, 640, 480, "My Custom Cam!") == "my_custom_cam"


def test_bundle_save_and_load_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        dev = DeviceInfo(
            device_id="v4l2_video0",
            name="Generic UVC Webcam",
            driver_type=DriverType.V4L2,
            device_path="/dev/video0",
        )
        res = CalibrationResult(
            image_width=640,
            image_height=480,
            camera_matrix=np.array([[500.0, 0.0, 320.0], [0.0, 501.0, 240.0], [0.0, 0.0, 1.0]]),
            distortion_coeffs=np.array([[-0.2, 0.05, 0.001, -0.002, 0.0]]),
            distortion_model="plumb_bob",
            rectification_matrix=np.eye(3),
            projection_matrix=np.array([[480.0, 0.0, 320.0, 0.0], [0.0, 480.0, 240.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
            rms_error=0.3123,
            per_sample_errors=[(0, 0.28), (1, 0.34)],
            sample_count=2,
            used_sample_indices=[0, 1],
        )
        ros_p = {"framerate": 30.0, ".camera.color.image_raw.compressed.jpeg_quality": 95}
        v4l2_p = {"auto_exposure": 1, "exposure_time_absolute": 150}
        vrows = [VerificationRow("v4l2", "auto_exposure", 1, 1, VerificationStatus.VERIFIED, "Exact match")]

        bundle = save_calibration_bundle(
            output_root=tmp,
            camera_id="generic_uvc_640x480",
            device=dev,
            node_fqn="/generic_uvc",
            result=res,
            pattern_cfg=PatternConfig(),
            ros_params=ros_p,
            v4l2_params=v4l2_p,
            verification_rows=vrows,
        )
        assert os.path.isfile(bundle.calibration_yaml_path)
        assert os.path.isfile(bundle.params_yaml_path)
        assert os.path.isfile(bundle.v4l2_params_yaml_path)
        assert os.path.isfile(bundle.metadata_json_path)

        ci, cname = load_ros_camera_info_yaml(bundle.calibration_yaml_path)
        assert cname == "generic_uvc_640x480"
        assert ci.width == 640 and ci.height == 480
        assert abs(ci.k[0] - 500.0) < 1e-4

        loaded_bundle, lci, lros, lv4l2, meta = load_bundle_from_dir(bundle.bundle_dir)
        assert loaded_bundle.camera_id == "generic_uvc_640x480"
        assert lci.distortion_model == "plumb_bob"
        assert lros[".camera.color.image_raw.compressed.jpeg_quality"] == 95
        assert lv4l2["exposure_time_absolute"] == 150
        assert meta["rms_reprojection_error_px"] == 0.3123


def test_preset_save_and_load_with_v4l2_sidecar():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "preset.yaml")
        save_preset_yaml(p, "/my_cam", {"rgb_camera.gamma": 180}, {"brightness": 10})
        rp, vp = load_preset_yaml(p)
        assert rp["rgb_camera.gamma"] == 180
        assert vp["brightness"] == 10
