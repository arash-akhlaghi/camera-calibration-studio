"""Unit tests for hardware-agnostic logical parameter mapping."""

from camera_calib_gui.models import ParamDescriptor
from camera_calib_gui.param_mapper import (
    manual_mode_value,
    map_camera_parameters,
    snap_to_bounds,
)


def test_realsense_prefixed_mapping_and_fixed_focus_note():
    params = [
        ParamDescriptor("rgb_camera.enable_auto_exposure", "ros2", "bool", True),
        ParamDescriptor("rgb_camera.exposure", "ros2", "int", 166, min_value=1, max_value=10000, step=1),
        ParamDescriptor("rgb_camera.gain", "ros2", "int", 64, min_value=0, max_value=128, step=1),
        ParamDescriptor("rgb_camera.sharpness", "ros2", "int", 50, min_value=0, max_value=100, step=1),
        ParamDescriptor("rgb_camera.brightness", "ros2", "int", 0, min_value=-64, max_value=64, step=1),
        ParamDescriptor("rgb_camera.contrast", "ros2", "int", 50, min_value=0, max_value=100, step=1),
        ParamDescriptor("rgb_camera.gamma", "ros2", "int", 300, min_value=100, max_value=500, step=1),
        ParamDescriptor("rgb_camera.enable_auto_white_balance", "ros2", "bool", True),
        ParamDescriptor("rgb_camera.white_balance", "ros2", "int", 4600, min_value=2800, max_value=6500, step=10),
        # Depth controls must NOT hijack RGB slots
        ParamDescriptor("depth_module.exposure", "ros2", "int", 8500, min_value=1, max_value=165000, step=1),
    ]
    cmap = map_camera_parameters(params)
    assert cmap.get("exposure").desc.name == "rgb_camera.exposure"
    assert cmap.get("exposure").auto_toggle.name == "rgb_camera.enable_auto_exposure"
    assert manual_mode_value(cmap.get("exposure").auto_toggle) is False
    assert cmap.get("white_balance").auto_toggle.name == "rgb_camera.enable_auto_white_balance"
    assert cmap.has("focus") is False
    assert any("Manual focus not supported" in n for n in cmap.unsupported_notes)


def test_prefers_v4l2_over_usb_cam_minus_one_placeholder():
    params = [
        ParamDescriptor("brightness", "ros2", "int", -1, min_value=-1, max_value=255, step=1),
        ParamDescriptor("brightness", "v4l2", "int", 10, min_value=-64, max_value=64, step=1),
        ParamDescriptor("auto_exposure", "v4l2", "enum", 3, choices={1: "Manual Mode", 3: "Aperture Priority Mode"}),
        ParamDescriptor("exposure_time_absolute", "v4l2", "int", 157, min_value=2, max_value=5000, step=1),
        ParamDescriptor("focus_auto", "v4l2", "bool", True),
        ParamDescriptor("focus_absolute", "v4l2", "int", 40, min_value=0, max_value=255, step=5),
    ]
    cmap = map_camera_parameters(params)
    assert cmap.get("brightness").desc.source == "v4l2"
    assert manual_mode_value(cmap.get("exposure").auto_toggle) == 1
    assert cmap.has("focus") is True
    assert snap_to_bounds(cmap.get("focus").desc, 123.0) == 125
    assert snap_to_bounds(cmap.get("focus").desc, 999.0) == 255
