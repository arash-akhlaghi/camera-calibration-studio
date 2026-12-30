"""Hardware-agnostic logical parameter mapper for closed-loop camera auto-tuning.

Maps logical targets (`exposure`, `gain`, `focus`, `sharpness`, `brightness`,
`contrast`, `white_balance`, plus optional `gamma` / `backlight_compensation`)
dynamically to whichever actual ROS 2 or V4L2 parameters exist on the connected camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .models import ParamDescriptor

LOGICAL_TARGETS = (
    "exposure",
    "gain",
    "focus",
    "sharpness",
    "brightness",
    "contrast",
    "gamma",
    "white_balance",
    "backlight_compensation",
)

# Parent auto-toggle logical dependency -> required value to unlock manual control
AUTO_DEPENDENCIES: Dict[str, str] = {
    "exposure": "auto_exposure",
    "gain": "auto_exposure",
    "focus": "focus_auto",
    "white_balance": "auto_wb",
}


@dataclass
class MappedParameter:
    logical_name: str
    desc: ParamDescriptor
    auto_toggle: Optional[ParamDescriptor] = None

    @property
    def min_val(self) -> float:
        if self.desc.min_value is not None:
            return float(self.desc.min_value)
        return 0.0

    @property
    def max_val(self) -> float:
        if self.desc.max_value is not None:
            return float(self.desc.max_value)
        cur = float(self.desc.current_value) if isinstance(self.desc.current_value, (int, float)) else 100.0
        return max(100.0, cur * 2.0)

    @property
    def step(self) -> float:
        if self.desc.step is not None and self.desc.step > 0:
            return float(self.desc.step)
        return 1.0 if self.desc.value_type == "int" else 0.1

    def to_range_dict(self) -> Dict[str, Any]:
        return {
            "logical": self.logical_name,
            "name": self.desc.name,
            "source": self.desc.source,
            "type": self.desc.value_type,
            "current": self.desc.current_value,
            "min": self.min_val,
            "max": self.max_val,
            "step": self.step,
        }


@dataclass
class CameraParameterMap:
    targets: Dict[str, MappedParameter] = field(default_factory=dict)
    auto_toggles: Dict[str, ParamDescriptor] = field(default_factory=dict)
    unsupported_notes: List[str] = field(default_factory=list)

    def has(self, logical_name: str) -> bool:
        return logical_name in self.targets

    def get(self, logical_name: str) -> Optional[MappedParameter]:
        return self.targets.get(logical_name)

    def available_ranges(self) -> Dict[str, Dict[str, Any]]:
        return {k: v.to_range_dict() for k, v in self.targets.items()}


def _pick_candidate(
    params: List[ParamDescriptor],
    predicate: Callable[[ParamDescriptor], bool],
) -> Optional[ParamDescriptor]:
    matches = [p for p in params if not p.read_only and predicate(p)]
    if not matches:
        return None

    def _rank(p: ParamDescriptor) -> Tuple[int, int, int, str]:
        low = p.name.lower()
        # Avoid depth_module controls for RGB tuning
        is_depth = 1 if ("depth_module." in low or "depth." in low) else 0
        # Avoid usb_cam "-1" unset placeholders when a real hardware control exists
        is_placeholder = 1 if (p.source == "ros2" and p.current_value in (-1, None)) else 0
        # Prefer direct v4l2 control for UVC cameras (faster, reliable readback)
        src_pref = 0 if p.source == "v4l2" else 1
        return (is_depth, is_placeholder, src_pref, p.name)

    matches.sort(key=_rank)
    return matches[0]


def _leaf(p: ParamDescriptor) -> str:
    return p.name.lower().split(".")[-1]


def _is_rgb_tuning_candidate(p: ParamDescriptor) -> bool:
    low = p.name.lower()
    return ("depth_module." not in low) and ("roi" not in low) and ("priority" not in low)


def manual_mode_value(auto_desc: ParamDescriptor) -> Any:
    """Return value that switches an auto toggle into manual mode."""
    if auto_desc.value_type == "bool":
        return False
    if auto_desc.value_type == "enum" and auto_desc.choices:
        for code, label in sorted(auto_desc.choices.items()):
            if "manual" in label.lower():
                return int(code)
        return int(min(auto_desc.choices.keys()))
    return 1


def snap_to_bounds(desc: ParamDescriptor, value: float) -> Any:
    """Clamp & snap candidate value to descriptor min/max/step and Python type."""
    if desc.value_type == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "on")
        return bool(value)
    lo = float(desc.min_value) if desc.min_value is not None else float(value)
    hi = float(desc.max_value) if desc.max_value is not None else float(value)
    if hi < lo:
        lo, hi = hi, lo
    clamped = max(lo, min(hi, float(value)))
    if desc.value_type == "int":
        step = int(desc.step) if (desc.step and desc.step >= 1) else 1
        base = int(round(lo))
        snapped = base + round((clamped - base) / step) * step
        return int(max(round(lo), min(round(hi), snapped)))
    if desc.value_type == "enum":
        if desc.choices:
            target = int(round(clamped))
            return min(desc.choices.keys(), key=lambda c: abs(c - target))
        return int(round(clamped))
    if desc.step and desc.step > 0:
        snapped = lo + round((clamped - lo) / desc.step) * desc.step
        return round(float(max(lo, min(hi, snapped))), 4)
    return round(float(clamped), 4)


def map_camera_parameters(params: List[ParamDescriptor]) -> CameraParameterMap:
    """Dynamically map exposed ROS 2 / V4L2 parameters into logical tuning targets."""
    cmap = CameraParameterMap()

    auto_matchers: Dict[str, Callable[[ParamDescriptor], bool]] = {
        "auto_exposure": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) in (
            "enable_auto_exposure", "auto_exposure", "autoexposure"
        ) and p.value_type in ("bool", "enum"),
        "focus_auto": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) in (
            "focus_automatic_continuous", "focus_auto", "autofocus", "enable_auto_focus"
        ) and p.value_type == "bool",
        "auto_wb": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) in (
            "enable_auto_white_balance", "white_balance_automatic", "auto_white_balance"
        ) and p.value_type == "bool",
    }
    for aname, pred in auto_matchers.items():
        found = _pick_candidate(params, pred)
        if found is not None:
            cmap.auto_toggles[aname] = found

    target_matchers: Dict[str, Callable[[ParamDescriptor], bool]] = {
        "exposure": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) in (
            "exposure_time_absolute", "exposure_absolute", "exposure", "exposure_time"
        ) and p.value_type in ("int", "float"),
        "gain": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) == "gain" and p.value_type in ("int", "float"),
        "focus": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) in (
            "focus_absolute", "focus"
        ) and p.value_type in ("int", "float"),
        "sharpness": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) == "sharpness" and p.value_type in ("int", "float"),
        "brightness": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) == "brightness" and p.value_type in ("int", "float"),
        "contrast": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) == "contrast" and p.value_type in ("int", "float"),
        "gamma": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) == "gamma" and p.value_type in ("int", "float"),
        "white_balance": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) in (
            "white_balance_temperature", "white_balance"
        ) and p.value_type in ("int", "float"),
        "backlight_compensation": lambda p: _is_rgb_tuning_candidate(p) and _leaf(p) == "backlight_compensation" and p.value_type in ("int", "bool"),
    }
    for tname, pred in target_matchers.items():
        found = _pick_candidate(params, pred)
        if found is not None:
            # Skip ros2 usb_cam "-1" sentinel unless it's the only option and has real bounds
            if found.source == "ros2" and found.current_value == -1 and (found.min_value is None or found.min_value < 0):
                continue
            dep_key = AUTO_DEPENDENCIES.get(tname)
            dep = cmap.auto_toggles.get(dep_key) if dep_key else None
            cmap.targets[tname] = MappedParameter(logical_name=tname, desc=found, auto_toggle=dep)

    if not cmap.has("focus"):
        cmap.unsupported_notes.append("Manual focus not supported — tuning via exposure/sharpness.")
    if not cmap.has("exposure"):
        cmap.unsupported_notes.append("Manual exposure control not exposed by driver.")
    return cmap
