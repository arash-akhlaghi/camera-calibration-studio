"""Parameter categorization, dependency ordering, coupling rules, and readback comparison.

Aligns with ros_2_jazzy.md best practices while remaining completely hardware-agnostic
(handles both RealSense-style prefixed parameters like `rgb_camera.*` and generic
unprefixed parameters like `brightness` or `auto_exposure`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import ParamDescriptor, VerificationRow, VerificationStatus

CATEGORY_ORDER = [
    "Exposure & Lighting",
    "Image & Color",
    "Depth / Emitter & Filters",
    "Stream & Transport",
    "Other / Advanced",
]

# Keywords that trigger categorization (checked on lowercase parameter name)
_DEPTH_KEYWORDS = (
    "depth_module", "depth.", "emitter", "laser", "visual_preset", "clip_distance",
    "disparity", "spatial_filter", "temporal_filter", "hole_filling", "colorizer",
    "decimation_filter", "hdr_merge", "align_depth", "pointcloud", "infra",
    "thermal_compensation", "stereo", "confidence", "post_processing",
)

_EXPOSURE_KEYWORDS = (
    "exposure", "gain", "backlight", "power_line", "flicker", "iris",
    "dynamic_framerate", "hdr", "ae_", "auto_exp", "roi", "iso", "shutter",
)

_COLOR_KEYWORDS = (
    "white_balance", "awb", "wb_", "brightness", "contrast", "saturation",
    "gamma", "hue", "sharpness", "color", "focus", "autofocus", "zoom",
    "pan", "tilt", "mirror", "flip", "rotate", "rotation",
)

_STREAM_KEYWORDS = (
    "compressed", "jpeg_quality", "png_level", "image_width", "image_height",
    "image_size", "framerate", "fps", "profile", "pixel_format", "output_encoding",
    "io_method", "av_device_format", "frame_id", "tf_prefix", "publish_tf",
    "enable_sync", "enable_color", "enable_depth", "enable_gyro", "enable_accel",
    "enable_motion", "unite_imu", "camera_info_url", "camera_name", "video_device",
    "qos", "transport", "diagnostics_period", "serial_no", "usb_port_id",
)

# Coupled pairs documented in ros_2_jazzy.md (must always be toggled together)
COUPLED_BOOL_GROUPS: List[Tuple[str, ...]] = [
    ("disparity_filter.enable", "disparity_to_depth.enable"),
]


def categorize_parameter(name: str) -> str:
    low = name.lower()
    # Stream/transport rules for compressed topics & geometry take precedence over "color" in ".camera.color.image_raw.compressed.*"
    if "compressed" in low or "jpeg_quality" in low or "png_level" in low or "theora" in low:
        return "Stream & Transport"
    if any(k in low for k in _DEPTH_KEYWORDS):
        # Depth AE ROI / depth exposure stays grouped under Depth / Emitter & Filters so users know it affects depth
        return "Depth / Emitter & Filters"
    if any(k in low for k in _EXPOSURE_KEYWORDS):
        return "Exposure & Lighting"
    if any(k in low for k in _COLOR_KEYWORDS):
        return "Image & Color"
    if any(k in low for k in _STREAM_KEYWORDS):
        return "Stream & Transport"
    return "Other / Advanced"


def is_geometry_locked_param(name: str) -> bool:
    """Parameters that alter intrinsics (resolution / crop / profile / pixel scaling)."""
    low = name.lower()
    return any(
        k in low
        for k in (
            "image_width",
            "image_height",
            "image_size",
            "color_profile",
            "depth_profile",
            "infra_profile",
            "rotation_filter.rotation",
            "decimation_filter.enable",
            "decimation_filter.filter_magnitude",
            "pixel_format",
            "video_device",
        )
    )


def dependency_priority(name: str, value: Any) -> Tuple[int, str]:
    """Return sort key ordering parameter writes safely.

    Critical rules:
    1. Auto/mode toggles that unlock manual controls go FIRST when disabling auto
       (e.g., `auto_exposure`, `enable_auto_exposure`, `autoexposure`,
       `enable_auto_white_balance`, `white_balance_automatic`, `autofocus`,
       `hdr_enabled`, `visual_preset`).
    2. Disparity coupling flags go right after core toggles.
    3. Manual numeric controls (exposure, gain, white_balance_temperature, focus,
       laser_power, AE ROI) go AFTER auto modes are disabled.
    4. Auto modes being *enabled* go LAST so they aren't silently cleared by a
       subsequent manual write (unless both were queued).
    """
    low = name.lower()
    leaf = low.split(".")[-1]

    # Disabling auto modes first so manual parameters become writable
    if any(k in leaf for k in ("enable_auto_exposure", "auto_exposure", "autoexposure")):
        if "roi" in low:
            return (35, name)
        if "priority" in low:
            return (25, name)
        is_auto_off = (value is False) or (value == 0) or (leaf == "auto_exposure" and str(value) in ("1", "manual"))
        return (5 if is_auto_off else 60, name)

    if any(k in leaf for k in ("enable_auto_white_balance", "auto_white_balance", "white_balance_automatic")):
        is_auto_off = (value is False) or (value == 0)
        return (6 if is_auto_off else 61, name)

    if leaf in ("autofocus", "enable_auto_focus", "focus_automatic_continuous"):
        is_auto_off = (value is False) or (value == 0)
        return (7 if is_auto_off else 62, name)

    if "hdr_enabled" in leaf or "visual_preset" in leaf or "emitter_enabled" in leaf:
        return (10, name)

    if "disparity_filter.enable" in low:
        return (15, name)
    if "disparity_to_depth.enable" in low:
        return (16, name)

    if any(k in low for k in ("exposure_time", "exposure", "gain", "white_balance_temperature", "white_balance", "focus_absolute", "laser_power")):
        return (40, name)

    return (30, name)


def order_parameter_writes(changes: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """Order a mapping of `{param_name: desired_value}` respecting hardware dependencies."""
    return sorted(changes.items(), key=lambda kv: dependency_priority(kv[0], kv[1]))


def enforce_coupled_parameters(
    changes: Dict[str, Any],
    available_names: Sequence[str],
    current_values: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Ensure coupled parameters (like disparity_filter + disparity_to_depth) match.

    Returns (updated_changes, human_readable_warnings).
    """
    updated = dict(changes)
    warnings: List[str] = []
    avail_set = set(available_names)

    for group in COUPLED_BOOL_GROUPS:
        present = [g for g in group if g in avail_set]
        if len(present) < 2:
            continue
        touched = [g for g in present if g in updated]
        if not touched:
            continue
        # Use the primary flag's value if modified, otherwise the first touched flag
        target_val = bool(updated[touched[0]])
        if len(touched) > 1 and any(bool(updated[g]) != target_val for g in touched[1:]):
            # Conflicting values requested -> align both to primary flag and warn
            warnings.append(
                f"Coupled parameters {', '.join(present)} must match; "
                f"forcing all to {target_val} per ros_2_jazzy.md rule."
            )
            for g in present:
                updated[g] = target_val
        else:
            for g in present:
                if g not in updated:
                    cur = current_values.get(g) if current_values else None
                    if cur is None or bool(cur) != target_val:
                        updated[g] = target_val
                        warnings.append(
                            f"Auto-coupled '{g}' -> {target_val} to stay synchronized with '{touched[0]}'."
                        )
    return updated, warnings


def values_match(
    desired: Any,
    actual: Any,
    desc: Optional[ParamDescriptor] = None,
    float_rel_tol: float = 1e-3,
    float_abs_tol: float = 1e-3,
) -> Tuple[VerificationStatus, str]:
    """Compare desired vs actual readback value, handling clamping & float tolerances."""
    if desc is not None and desc.read_only:
        return VerificationStatus.READ_ONLY, "Parameter is read-only"

    if actual is None:
        return VerificationStatus.ERROR, "Failed to read back value from device/node"

    # Booleans (careful: isinstance(True, int) is True in Python)
    if isinstance(desired, bool) or (desc and desc.value_type == "bool"):
        b_des = bool(desired)
        if isinstance(actual, str):
            b_act = actual.strip().lower() in ("true", "1", "yes", "on")
        else:
            b_act = bool(actual)
        if b_des == b_act:
            return VerificationStatus.VERIFIED, "Exact match"
        return VerificationStatus.MISMATCH, f"Expected {b_des}, got {actual}"

    # Numeric types
    if isinstance(desired, (int, float)) and isinstance(actual, (int, float)) and not isinstance(actual, bool):
        des_f = float(desired)
        act_f = float(actual)
        step = float(desc.step) if (desc and desc.step and desc.step > 0) else 0.0
        tol = max(float_abs_tol, float_rel_tol * max(abs(des_f), abs(act_f), 1.0))

        if math.isclose(des_f, act_f, rel_tol=float_rel_tol, abs_tol=tol):
            return VerificationStatus.VERIFIED, "Matched within tolerance"

        # Check if hardware/driver clamped to [min_value, max_value]
        if desc is not None:
            if desc.min_value is not None and des_f < desc.min_value and math.isclose(act_f, desc.min_value, abs_tol=max(tol, step)):
                return VerificationStatus.CLAMPED, f"Clamped to min ({desc.min_value})"
            if desc.max_value is not None and des_f > desc.max_value and math.isclose(act_f, desc.max_value, abs_tol=max(tol, step)):
                return VerificationStatus.CLAMPED, f"Clamped to max ({desc.max_value})"
            if step > 0 and desc.min_value is not None:
                snapped = desc.min_value + round((des_f - desc.min_value) / step) * step
                if math.isclose(act_f, snapped, abs_tol=max(tol, step * 0.51)):
                    return VerificationStatus.CLAMPED, f"Rounded to step {step:g} ({actual})"
            if step > 0 and abs(act_f - des_f) <= step + 1e-6:
                return VerificationStatus.CLAMPED, f"Snapped to driver step ({actual})"

        # Check integer truncation mismatch vs real mismatch
        return VerificationStatus.MISMATCH, f"Desired {desired}, driver reported {actual}"

    # Lists / tuples (arrays)
    if isinstance(desired, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(desired) != len(actual):
            return VerificationStatus.MISMATCH, f"Length {len(desired)} != {len(actual)}"
        for a, b in zip(desired, actual):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(float(a), float(b), rel_tol=float_rel_tol, abs_tol=float_abs_tol):
                    return VerificationStatus.MISMATCH, f"Array element mismatch: {desired} vs {actual}"
            elif a != b:
                return VerificationStatus.MISMATCH, f"Array element mismatch: {desired} vs {actual}"
        return VerificationStatus.VERIFIED, "Array matched"

    # Strings / fallback
    if str(desired) == str(actual):
        return VerificationStatus.VERIFIED, "Exact match"
    return VerificationStatus.MISMATCH, f"Desired {desired!r}, got {actual!r}"


def build_verification_row(
    source: str,
    name: str,
    desired: Any,
    actual: Any,
    desc: Optional[ParamDescriptor] = None,
    error_msg: str = "",
) -> VerificationRow:
    if error_msg and actual is None:
        return VerificationRow(
            source=source,
            name=name,
            desired=desired,
            actual=actual,
            status=VerificationStatus.ERROR,
            message=error_msg,
        )
    status, msg = values_match(desired, actual, desc=desc)
    if error_msg and status == VerificationStatus.MISMATCH:
        msg = f"{msg} ({error_msg})"
    return VerificationRow(
        source=source,
        name=name,
        desired=desired,
        actual=actual,
        status=status,
        message=msg,
    )
