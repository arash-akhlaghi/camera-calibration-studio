"""Calibration bundle & ROS 2 parameter preset persistence (YAML + JSON)."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from .models import (
    CalibrationResult,
    CameraInfoSnapshot,
    DeviceInfo,
    PatternConfig,
    SavedBundle,
    VerificationRow,
)


def sanitize_camera_id(
    device: Optional[DeviceInfo],
    width: int,
    height: int,
    override_text: str = "",
) -> str:
    """Build a clean filesystem- and ROS-safe camera identifier.

    Example: `intel_realsense_d456_123456789012_1280x720` or `usb2_0_hd_uvc_webcam_1280x720`.
    """
    if override_text.strip():
        cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", override_text.strip().lower()).strip("_-")
        return cleaned or f"camera_{width}x{height}"

    if device is None:
        return f"camera_{width}x{height}"

    base_name = re.sub(r"[^a-zA-Z0-9]+", "_", device.name.strip().lower()).strip("_")
    # Collapse overly repetitive tokens like usb2_0_hd_uvc_webcam_usb2_0_hd
    parts = [p for p in base_name.split("_") if p]
    dedup: List[str] = []
    for p in parts:
        if len(dedup) >= 2 and p in dedup[:3]:
            continue
        dedup.append(p)
    base_name = "_".join(dedup[:6]) or "camera"

    serial = ""
    if device.serial_or_bus and device.device_path and device.serial_or_bus != device.device_path:
        raw_s = device.serial_or_bus.strip().lower()
        # Keep short alphanumeric serials; skip long PCI bus paths unless helpful
        if not raw_s.startswith("usb-") and not raw_s.startswith("/"):
            serial = re.sub(r"[^a-z0-9]+", "_", raw_s).strip("_")[:24]

    res = f"{width}x{height}" if (width > 0 and height > 0) else "unknown"
    if serial and serial not in base_name:
        return f"{base_name}_{serial}_{res}"
    return f"{base_name}_{res}"


def format_ros_camera_info_yaml(camera_name: str, result: CalibrationResult) -> str:
    """Format standard ROS 2 `camera_info_manager`-compatible YAML text."""
    k_data = [round(float(x), 6) for x in np.ravel(result.camera_matrix)]
    d_data = [round(float(x), 6) for x in np.ravel(result.distortion_coeffs)]
    r_data = [round(float(x), 6) for x in np.ravel(result.rectification_matrix)]
    p_data = [round(float(x), 6) for x in np.ravel(result.projection_matrix)]

    def _fmt_list(vals: List[float]) -> str:
        return "[" + ", ".join(f"{v:.6f}" for v in vals) + "]"

    lines = [
        f"image_width: {int(result.image_width)}",
        f"image_height: {int(result.image_height)}",
        f"camera_name: {camera_name}",
        "camera_matrix:",
        "  rows: 3",
        "  cols: 3",
        f"  data: {_fmt_list(k_data)}",
        f"distortion_model: {result.distortion_model}",
        "distortion_coefficients:",
        "  rows: 1",
        f"  cols: {len(d_data)}",
        f"  data: {_fmt_list(d_data)}",
        "rectification_matrix:",
        "  rows: 3",
        "  cols: 3",
        f"  data: {_fmt_list(r_data)}",
        "projection_matrix:",
        "  rows: 3",
        "  cols: 4",
        f"  data: {_fmt_list(p_data)}",
        "",
    ]
    return "\n".join(lines)


def load_ros_camera_info_yaml(path: str) -> Tuple[CameraInfoSnapshot, str]:
    """Load a ROS 2 `camera_info_manager` YAML file into a CameraInfoSnapshot."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid calibration YAML format in {path}")
    snap = CameraInfoSnapshot(
        width=int(data["image_width"]),
        height=int(data["image_height"]),
        distortion_model=str(data.get("distortion_model", "plumb_bob")),
        k=[float(x) for x in data["camera_matrix"]["data"]],
        d=[float(x) for x in data["distortion_coefficients"]["data"]],
        r=[float(x) for x in data.get("rectification_matrix", {}).get("data", [1, 0, 0, 0, 1, 0, 0, 0, 1])],
        p=[float(x) for x in data.get("projection_matrix", {}).get("data", [])],
    )
    if not snap.p and len(snap.k) == 9:
        snap.p = [
            snap.k[0], snap.k[1], snap.k[2], 0.0,
            snap.k[3], snap.k[4], snap.k[5], 0.0,
            snap.k[6], snap.k[7], snap.k[8], 0.0,
        ]
    cam_name = str(data.get("camera_name", ""))
    return snap, cam_name


def _to_yaml_safe(val: Any) -> Any:
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return [_to_yaml_safe(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_yaml_safe(v) for k, v in val.items()}
    return val


def save_ros_params_yaml(
    path: str,
    node_fqn: str,
    ros_params: Dict[str, Any],
) -> None:
    """Write a pure `ros2 param dump` / `--params-file` compatible YAML file."""
    key = node_fqn.strip() if node_fqn.strip() else "/**"
    if not key.startswith("/") and key != "/**":
        key = "/" + key
    payload = {
        key: {
            "ros__parameters": {k: _to_yaml_safe(v) for k, v in sorted(ros_params.items())}
        }
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, default_flow_style=False)


def save_v4l2_params_yaml(path: str, device_path: str, v4l2_params: Dict[str, Any]) -> None:
    payload = {
        "v4l2_device": device_path,
        "v4l2_controls": {k: _to_yaml_safe(v) for k, v in sorted(v4l2_params.items())},
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, default_flow_style=False)


def save_preset_yaml(
    path: str,
    node_fqn: str,
    ros_params: Dict[str, Any],
    v4l2_params: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a standalone parameter preset YAML readable by both our GUI and ROS 2."""
    save_ros_params_yaml(path, node_fqn, ros_params)
    if v4l2_params:
        # Store V4L2 controls in a sidecar `.v4l2.yaml` so the primary `.yaml` remains pure `--params-file` valid!
        stem, _ = os.path.splitext(path)
        save_v4l2_params_yaml(f"{stem}.v4l2.yaml", "", v4l2_params)


def load_preset_yaml(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load ROS 2 parameters (and optional V4L2 controls) from a YAML preset.

    Accepts:
    - Standard `ros2 param dump` YAML (`/<node>:\n  ros__parameters:\n    ...` or `/**:`)
    - Combined dict with `ros2_params` and/or `v4l2_controls`
    - Flat `{param_name: value}` dict
    Also checks sibling `<stem>.v4l2.yaml` if present.
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")

    ros_params: Dict[str, Any] = {}
    v4l2_params: Dict[str, Any] = {}

    if "v4l2_controls" in data and isinstance(data["v4l2_controls"], dict):
        v4l2_params.update(data["v4l2_controls"])
    if "ros2_params" in data and isinstance(data["ros2_params"], dict):
        ros_params.update(data["ros2_params"])

    # Standard ROS 2 param file format
    for k, v in data.items():
        if k in ("v4l2_controls", "v4l2_device", "ros2_params"):
            continue
        if isinstance(v, dict) and "ros__parameters" in v and isinstance(v["ros__parameters"], dict):
            ros_params.update(_flatten_ros_params(v["ros__parameters"]))
        elif not ros_params and not v4l2_params and not isinstance(v, dict):
            ros_params[str(k)] = v

    # Load companion .v4l2.yaml if present
    stem, _ = os.path.splitext(path)
    sidecar = f"{stem}.v4l2.yaml"
    if not v4l2_params and os.path.isfile(sidecar):
        try:
            with open(sidecar, "r", encoding="utf-8") as fh:
                sdata = yaml.safe_load(fh)
            if isinstance(sdata, dict) and isinstance(sdata.get("v4l2_controls"), dict):
                v4l2_params.update(sdata["v4l2_controls"])
        except Exception:
            pass

    return ros_params, v4l2_params


def _flatten_ros_params(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten nested YAML dicts into dotted ROS 2 parameter names while keeping leading-dot keys."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        ks = str(k)
        full = f"{prefix}.{ks}" if prefix else ks
        if isinstance(v, dict):
            out.update(_flatten_ros_params(v, full))
        else:
            out[full] = v
    return out


def save_calibration_bundle(
    output_root: str,
    camera_id: str,
    device: DeviceInfo,
    node_fqn: str,
    result: CalibrationResult,
    pattern_cfg: PatternConfig,
    ros_params: Dict[str, Any],
    v4l2_params: Dict[str, Any],
    verification_rows: List[VerificationRow],
) -> SavedBundle:
    """Save the complete calibration bundle into `<output_root>/<camera_id>/`."""
    bundle_dir = os.path.join(os.path.abspath(output_root), camera_id)
    os.makedirs(bundle_dir, exist_ok=True)

    calib_path = os.path.join(bundle_dir, f"{camera_id}_calibration.yaml")
    params_path = os.path.join(bundle_dir, f"{camera_id}_params.yaml")
    meta_path = os.path.join(bundle_dir, f"{camera_id}_metadata.json")
    v4l2_path = ""

    with open(calib_path, "w", encoding="utf-8") as fh:
        fh.write(format_ros_camera_info_yaml(camera_id, result))

    save_ros_params_yaml(params_path, node_fqn, ros_params)

    if v4l2_params:
        v4l2_path = os.path.join(bundle_dir, f"{camera_id}_v4l2.yaml")
        save_v4l2_params_yaml(v4l2_path, device.device_path, v4l2_params)

    meta = {
        "camera_id": camera_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rms_reprojection_error_px": round(float(result.rms_error), 6),
        "sample_count": int(result.sample_count),
        "used_sample_indices": [int(i) for i in result.used_sample_indices],
        "per_sample_errors_px": [
            {"sample_index": int(idx), "rmse_px": round(float(err), 6)}
            for idx, err in result.per_sample_errors
        ],
        "image_size": {"width": int(result.image_width), "height": int(result.image_height)},
        "distortion_model": result.distortion_model,
        "pattern": {
            "type": pattern_cfg.pattern_type.value,
            "cols": int(pattern_cfg.cols),
            "rows": int(pattern_cfg.rows),
            "square_size_m": float(pattern_cfg.square_size_m),
            "marker_size_m": float(pattern_cfg.marker_size_m),
            "aruco_dict": pattern_cfg.aruco_dict_name,
            "blur_threshold": float(pattern_cfg.blur_threshold),
            "min_diversity_dist": float(pattern_cfg.min_diversity_dist),
        },
        "device": {
            "name": device.name,
            "driver_type": device.driver_type.value,
            "serial_or_bus": device.serial_or_bus,
            "device_path": device.device_path,
            "usb_port_id": device.usb_port_id,
            "usb_speed_mbps": device.usb_speed_mbps,
            "has_depth": device.has_depth,
            "has_imu": device.has_imu,
            "ros_node_name": node_fqn or device.ros_node_name,
        },
        "files": {
            "calibration_yaml": calib_path,
            "params_yaml": params_path,
            "v4l2_params_yaml": v4l2_path,
        },
        "ros2_params_snapshot": {k: _to_yaml_safe(v) for k, v in sorted(ros_params.items())},
        "v4l2_controls_snapshot": {k: _to_yaml_safe(v) for k, v in sorted(v4l2_params.items())},
        "parameter_verification_snapshot": [
            {
                "source": r.source,
                "name": r.name,
                "desired": _to_yaml_safe(r.desired),
                "actual": _to_yaml_safe(r.actual),
                "status": r.status.value,
                "message": r.message,
            }
            for r in verification_rows
        ],
    }

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return SavedBundle(
        camera_id=camera_id,
        bundle_dir=bundle_dir,
        calibration_yaml_path=calib_path,
        params_yaml_path=params_path,
        metadata_json_path=meta_path,
        v4l2_params_yaml_path=v4l2_path,
    )


def load_bundle_from_dir(bundle_dir: str) -> Tuple[SavedBundle, CameraInfoSnapshot, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load an existing saved calibration bundle directory for Test & Verification Mode."""
    meta_files = [f for f in os.listdir(bundle_dir) if f.endswith("_metadata.json")]
    if not meta_files:
        raise FileNotFoundError(f"No *_metadata.json found in {bundle_dir}")
    meta_path = os.path.join(bundle_dir, meta_files[0])
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    files = meta.get("files", {})
    calib_path = files.get("calibration_yaml", "")
    params_path = files.get("params_yaml", "")
    v4l2_path = files.get("v4l2_params_yaml", "")
    camera_id = meta.get("camera_id", "")

    if not os.path.isfile(calib_path):
        calib_path = os.path.join(bundle_dir, f"{camera_id}_calibration.yaml")
    if not os.path.isfile(params_path):
        params_path = os.path.join(bundle_dir, f"{camera_id}_params.yaml")
    if v4l2_path and not os.path.isfile(v4l2_path):
        alt = os.path.join(bundle_dir, f"{camera_id}_v4l2.yaml")
        v4l2_path = alt if os.path.isfile(alt) else ""

    ci, _ = load_ros_camera_info_yaml(calib_path)
    ros_params: Dict[str, Any] = dict(meta.get("ros2_params_snapshot", {}))
    v4l2_params: Dict[str, Any] = dict(meta.get("v4l2_controls_snapshot", {}))
    if not ros_params and os.path.isfile(params_path):
        r_p, _ = load_preset_yaml(params_path)
        ros_params = r_p
    if not v4l2_params and v4l2_path and os.path.isfile(v4l2_path):
        with open(v4l2_path, "r", encoding="utf-8") as fh:
            vd = yaml.safe_load(fh)
        if isinstance(vd, dict) and isinstance(vd.get("v4l2_controls"), dict):
            v4l2_params = vd["v4l2_controls"]

    bundle = SavedBundle(
        camera_id=camera_id,
        bundle_dir=os.path.abspath(bundle_dir),
        calibration_yaml_path=calib_path,
        params_yaml_path=params_path,
        metadata_json_path=meta_path,
        v4l2_params_yaml_path=v4l2_path,
    )
    return bundle, ci, ros_params, v4l2_params, meta
