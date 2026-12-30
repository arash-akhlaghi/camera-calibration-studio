"""Unit tests for parameter grouping, dependency ordering, disparity coupling, and readback checks."""

from camera_calib_gui.models import ParamDescriptor, VerificationStatus
from camera_calib_gui.param_rules import (
    categorize_parameter,
    enforce_coupled_parameters,
    order_parameter_writes,
    values_match,
)


def test_categorize_parameters():
    assert categorize_parameter("rgb_camera.enable_auto_exposure") == "Exposure & Lighting"
    assert categorize_parameter("exposure_time_absolute") == "Exposure & Lighting"
    assert categorize_parameter("rgb_camera.brightness") == "Image & Color"
    assert categorize_parameter("depth_module.laser_power") == "Depth / Emitter & Filters"
    assert categorize_parameter("disparity_filter.enable") == "Depth / Emitter & Filters"
    assert categorize_parameter(".camera.color.image_raw.compressed.jpeg_quality") == "Stream & Transport"


def test_dependency_ordering_disables_auto_before_manual():
    changes = {
        "rgb_camera.exposure": 120,
        "rgb_camera.gain": 16,
        "rgb_camera.enable_auto_exposure": False,
        "rgb_camera.white_balance": 4500,
        "rgb_camera.enable_auto_white_balance": False,
        "disparity_to_depth.enable": True,
        "disparity_filter.enable": True,
    }
    ordered = [k for k, _ in order_parameter_writes(changes)]
    assert ordered.index("rgb_camera.enable_auto_exposure") < ordered.index("rgb_camera.exposure")
    assert ordered.index("rgb_camera.enable_auto_exposure") < ordered.index("rgb_camera.gain")
    assert ordered.index("rgb_camera.enable_auto_white_balance") < ordered.index("rgb_camera.white_balance")
    assert ordered.index("disparity_filter.enable") < ordered.index("disparity_to_depth.enable")


def test_disparity_coupling_enforced():
    avail = ["disparity_filter.enable", "disparity_to_depth.enable", "spatial_filter.enable"]
    updated, warns = enforce_coupled_parameters(
        {"disparity_filter.enable": True},
        avail,
        current_values={"disparity_filter.enable": False, "disparity_to_depth.enable": False},
    )
    assert updated["disparity_filter.enable"] is True
    assert updated["disparity_to_depth.enable"] is True
    assert len(warns) == 1

    # Conflicting explicit values get reconciled with warning
    updated2, warns2 = enforce_coupled_parameters(
        {"disparity_filter.enable": True, "disparity_to_depth.enable": False},
        avail,
    )
    assert updated2["disparity_filter.enable"] is True
    assert updated2["disparity_to_depth.enable"] is True
    assert len(warns2) == 1


def test_values_match_statuses():
    desc = ParamDescriptor(
        name="gain",
        source="ros2",
        value_type="int",
        current_value=0,
        min_value=0.0,
        max_value=100.0,
        step=5.0,
    )
    assert values_match(50, 50, desc)[0] == VerificationStatus.VERIFIED
    assert values_match(120, 100, desc)[0] == VerificationStatus.CLAMPED
    assert values_match(52, 50, desc)[0] == VerificationStatus.CLAMPED
    assert values_match(80, 20, desc)[0] == VerificationStatus.MISMATCH
    assert values_match(80, None, desc)[0] == VerificationStatus.ERROR

    ro_desc = ParamDescriptor(name="fw", source="ros2", value_type="string", current_value="1.0", read_only=True)
    assert values_match("2.0", "1.0", ro_desc)[0] == VerificationStatus.READ_ONLY
