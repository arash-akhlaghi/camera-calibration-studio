"""Hardware-agnostic closed-loop multi-stage coordinate search image optimizer.

Dynamically discovers whichever exposure, gain, focus, tone (gamma/brightness/contrast),
and edge/color (sharpness/white balance/saturation) controls the connected camera exposes,
performs settled multi-frame evaluation with anti-noise & anti-halo guards, supports safe
cancellation restoring baseline values, and verifies the final winning preset by readback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from .image_quality import (
    ImageQualityReport,
    OptimizationProfile,
    PROFILES,
    average_quality_reports,
    evaluate_image_quality,
)
from .models import ParamDescriptor, VerificationRow, VerificationStatus
from .qt_compat import QThread, Signal


class OptimizerAdapter(Protocol):
    """Minimal hardware-agnostic adapter used by AutoImageOptimizer (real or mock)."""

    def list_params(self) -> List[ParamDescriptor]: ...
    def apply_params(self, ros_changes: Dict[str, Any], v4l2_changes: Dict[str, Any]) -> Tuple[List[VerificationRow], List[str]]: ...
    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]: ...
    def get_current_snapshot(self) -> Tuple[Dict[str, Any], Dict[str, Any]]: ...


class CameraBackendOptimizerAdapter:
    """Wraps `CameraBackend` (works identically for RealSense, UVC/V4L2, ROS 2, and Direct OpenCV)."""

    def __init__(self, backend: Any):
        self._backend = backend

    def list_params(self) -> List[ParamDescriptor]:
        params, _ = self._backend.introspect_all_parameters()
        return params

    def apply_params(self, ros_changes: Dict[str, Any], v4l2_changes: Dict[str, Any]) -> Tuple[List[VerificationRow], List[str]]:
        return self._backend.apply_and_verify(ros_changes, v4l2_changes, settling_delay_s=0.18)

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]:
        return self._backend.get_latest_frame()

    def get_current_snapshot(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return self._backend.collect_current_param_snapshot()


@dataclass
class OptimizationResult:
    cancelled: bool
    baseline_report: ImageQualityReport
    optimized_report: ImageQualityReport
    baseline_frame: Optional[np.ndarray]
    optimized_frame: Optional[np.ndarray]
    baseline_ros: Dict[str, Any] = field(default_factory=dict)
    baseline_v4l2: Dict[str, Any] = field(default_factory=dict)
    winning_ros: Dict[str, Any] = field(default_factory=dict)
    winning_v4l2: Dict[str, Any] = field(default_factory=dict)
    verification_rows: List[VerificationRow] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    evaluations_run: int = 0
    profile: OptimizationProfile = OptimizationProfile.MAX_DETAIL


@dataclass
class DiscoveredRoles:
    auto_exposure: Optional[ParamDescriptor] = None
    exposure: Optional[ParamDescriptor] = None
    gain: Optional[ParamDescriptor] = None
    backlight: Optional[ParamDescriptor] = None
    hdr: Optional[ParamDescriptor] = None
    focus_auto: Optional[ParamDescriptor] = None
    focus_abs: Optional[ParamDescriptor] = None
    gamma: Optional[ParamDescriptor] = None
    brightness: Optional[ParamDescriptor] = None
    contrast: Optional[ParamDescriptor] = None
    sharpness: Optional[ParamDescriptor] = None
    auto_wb: Optional[ParamDescriptor] = None
    saturation: Optional[ParamDescriptor] = None


def _pick_best(candidates: List[ParamDescriptor], predicate: Callable[[ParamDescriptor], bool]) -> Optional[ParamDescriptor]:
    matches = [p for p in candidates if not p.read_only and predicate(p)]
    if not matches:
        return None

    def _rank(p: ParamDescriptor) -> Tuple[int, int, str]:
        # Prefer active RGB/color/V4L2 controls over depth_module or usb_cam "-1" placeholders
        is_depth = 1 if p.name.lower().startswith("depth_module.") else 0
        is_placeholder = 1 if (p.source == "ros2" and p.current_value in (-1, None)) else 0
        # Prefer direct v4l2 control on UVC cameras if ros2 side is generic
        src_pref = 0 if p.source == "v4l2" else 1
        return (is_depth, is_placeholder, f"{src_pref}:{p.name}")

    matches.sort(key=_rank)
    return matches[0]


def discover_optimizable_roles(params: List[ParamDescriptor]) -> DiscoveredRoles:
    """Dynamically map exposed ROS 2 / V4L2 parameters into logical tuning roles."""
    def _leaf(p: ParamDescriptor) -> str:
        return p.name.lower().split(".")[-1]

    def _not_depth(p: ParamDescriptor) -> bool:
        return not p.name.lower().startswith("depth_module.") and "roi" not in p.name.lower()

    roles = DiscoveredRoles()
    roles.auto_exposure = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) in ("enable_auto_exposure", "auto_exposure", "autoexposure") and p.value_type in ("bool", "enum")
    )
    roles.exposure = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) in ("exposure_time_absolute", "exposure", "exposure_time") and p.value_type in ("int", "float")
    )
    roles.gain = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) == "gain" and p.value_type in ("int", "float")
    )
    roles.backlight = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) == "backlight_compensation" and p.value_type in ("int", "bool")
    )
    roles.hdr = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) in ("hdr_enabled", "enable_hdr") and p.value_type == "bool"
    )
    roles.focus_auto = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) in ("focus_automatic_continuous", "focus_auto", "autofocus") and p.value_type == "bool"
    )
    roles.focus_abs = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) in ("focus_absolute", "focus") and p.value_type in ("int", "float")
    )
    roles.gamma = _pick_best(params, lambda p: _not_depth(p) and _leaf(p) == "gamma" and p.value_type in ("int", "float"))
    roles.brightness = _pick_best(params, lambda p: _not_depth(p) and _leaf(p) == "brightness" and p.value_type in ("int", "float"))
    roles.contrast = _pick_best(params, lambda p: _not_depth(p) and _leaf(p) == "contrast" and p.value_type in ("int", "float"))
    roles.sharpness = _pick_best(params, lambda p: _not_depth(p) and _leaf(p) == "sharpness" and p.value_type in ("int", "float"))
    roles.auto_wb = _pick_best(
        params, lambda p: _not_depth(p) and _leaf(p) in ("enable_auto_white_balance", "white_balance_automatic", "auto_white_balance") and p.value_type == "bool"
    )
    roles.saturation = _pick_best(params, lambda p: _not_depth(p) and _leaf(p) == "saturation" and p.value_type in ("int", "float"))
    return roles


def _manual_value_for_auto_exposure(desc: ParamDescriptor) -> Any:
    if desc.value_type == "bool":
        return False
    if desc.value_type == "enum" and desc.choices:
        for code, label in sorted(desc.choices.items()):
            if "manual" in label.lower():
                return int(code)
        return int(min(desc.choices.keys()))
    return 1


def _snap_value(desc: ParamDescriptor, value: float) -> Any:
    lo = desc.min_value if desc.min_value is not None else value
    hi = desc.max_value if desc.max_value is not None else value
    clamped = max(lo, min(hi, value))
    if desc.value_type == "int":
        step = int(desc.step) if (desc.step and desc.step >= 1) else 1
        base = int(round(lo))
        snapped = base + round((clamped - base) / step) * step
        return int(max(round(lo), min(round(hi), snapped)))
    if desc.step and desc.step > 0:
        snapped = lo + round((clamped - lo) / desc.step) * desc.step
        return round(float(max(lo, min(hi, snapped))), 4)
    return round(float(clamped), 4)


def _dedup_grid(desc: ParamDescriptor, values: List[float]) -> List[Any]:
    out: List[Any] = []
    seen = set()
    for v in values:
        sv = _snap_value(desc, v)
        if sv not in seen:
            seen.add(sv)
            out.append(sv)
    return out


def _exposure_norm_for_param(desc: Optional[ParamDescriptor], val: Any) -> Optional[float]:
    if desc is None or val is None or desc.min_value is None or desc.max_value is None:
        return None
    span = desc.max_value - desc.min_value
    if span <= 0:
        return None
    return float(max(0.0, min(1.0, (float(val) - desc.min_value) / span)))


class AutoImageOptimizer:
    """Multi-stage coordinate search optimizer safe for live cameras and deterministic mocks."""

    def __init__(
        self,
        adapter: OptimizerAdapter,
        profile: OptimizationProfile = OptimizationProfile.MAX_DETAIL,
        priority_roi_px: Optional[Tuple[int, int, int, int]] = None,
        settle_frames: int = 3,
        sample_frames: int = 3,
        frame_wait_timeout_s: float = 1.8,
        on_progress: Optional[Callable[[int, str, float, Optional[np.ndarray]], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ):
        self._adapter = adapter
        self._profile = profile
        self._roi_px = priority_roi_px
        self._settle_frames = max(0, int(settle_frames))
        self._sample_frames = max(1, int(sample_frames))
        self._frame_timeout_s = max(0.3, float(frame_wait_timeout_s))
        self._on_progress = on_progress
        self._is_cancelled = is_cancelled or (lambda: False)
        self._last_seq = -1
        self._evals = 0

    def _emit(self, pct: int, text: str, score: float, frame: Optional[np.ndarray] = None) -> None:
        if self._on_progress:
            try:
                self._on_progress(int(max(0, min(100, pct))), text, float(score), frame)
            except Exception:
                pass

    def _write_param(self, desc: ParamDescriptor, value: Any) -> None:
        if desc.source == "ros2":
            self._adapter.apply_params({desc.name: value}, {})
        else:
            self._adapter.apply_params({}, {desc.name: value})

    def _write_changes(self, changes: Dict[str, Tuple[str, Any]]) -> Tuple[List[VerificationRow], List[str]]:
        ros_c = {name: val for name, (src, val) in changes.items() if src == "ros2"}
        v4l2_c = {name: val for name, (src, val) in changes.items() if src == "v4l2"}
        if not ros_c and not v4l2_c:
            return [], []
        return self._adapter.apply_params(ros_c, v4l2_c)

    def _capture_settled(self, exposure_desc: Optional[ParamDescriptor], exposure_val: Any) -> Tuple[ImageQualityReport, Optional[np.ndarray]]:
        # Discard `settle_frames` fresh frames so ISP/sensor registers take effect
        needed = self._settle_frames + self._sample_frames
        collected: List[np.ndarray] = []
        seen_new = 0
        deadline = time.monotonic() + self._frame_timeout_s

        while seen_new < needed and time.monotonic() < deadline:
            if self._is_cancelled():
                break
            frame, seq = self._adapter.get_latest_frame()
            if frame is not None and seq != self._last_seq:
                self._last_seq = seq
                seen_new += 1
                if seen_new > self._settle_frames:
                    collected.append(frame)
            else:
                time.sleep(0.015)

        if not collected:
            frame, seq = self._adapter.get_latest_frame()
            if frame is not None:
                self._last_seq = seq
                collected.append(frame)

        exp_norm = _exposure_norm_for_param(exposure_desc, exposure_val)
        reports = [evaluate_image_quality(f, self._profile, self._roi_px, exp_norm) for f in collected]
        self._evals += 1
        return average_quality_reports(reports), (collected[-1] if collected else None)

    def run(self) -> OptimizationResult:
        notes: List[str] = []
        params = self._adapter.list_params()
        roles = discover_optimizable_roles(params)

        # Stage 0: Baseline snapshot (always reversible!)
        self._emit(4, "Stage 0/5: Capturing baseline frame & parameters…", 0.0)
        base_ros, base_v4l2 = self._adapter.get_current_snapshot()
        cur_exp_val = roles.exposure.current_value if roles.exposure else None
        base_report, base_frame = self._capture_settled(roles.exposure, cur_exp_val)

        best_changes: Dict[str, Tuple[str, Any]] = {}
        best_report = base_report
        best_frame = base_frame
        best_exp_val = cur_exp_val

        def _set_cur(desc: ParamDescriptor, val: Any) -> None:
            best_changes[desc.name] = (desc.source, val)

        def _restore_baseline() -> OptimizationResult:
            self._emit(100, "Cancelled — restoring previous camera settings…", base_report.overall_score, base_frame)
            # Only restore parameters touched during this run (respecting dependency order)
            r_restore = {k: base_ros[k] for k, (s, _) in best_changes.items() if s == "ros2" and k in base_ros}
            v_restore = {k: base_v4l2[k] for k, (s, _) in best_changes.items() if s == "v4l2" and k in base_v4l2}
            if roles.auto_exposure:
                ae = roles.auto_exposure
                if ae.source == "ros2" and ae.name in base_ros:
                    r_restore[ae.name] = base_ros[ae.name]
                elif ae.source == "v4l2" and ae.name in base_v4l2:
                    v_restore[ae.name] = base_v4l2[ae.name]
            if r_restore or v_restore:
                self._adapter.apply_params(r_restore, v_restore)
            return OptimizationResult(
                cancelled=True,
                baseline_report=base_report,
                optimized_report=base_report,
                baseline_frame=base_frame,
                optimized_frame=base_frame,
                baseline_ros=base_ros,
                baseline_v4l2=base_v4l2,
                notes=["Optimization cancelled — previous settings restored."],
                evaluations_run=self._evals,
                profile=self._profile,
            )

        self._emit(10, "Baseline measured — starting Stage 1 (Exposure & Dynamic Range)…", best_report.overall_score, base_frame)
        weights = PROFILES[self._profile]

        # --- Stage 1: Exposure, Gain & Dynamic Range ---
        if roles.auto_exposure is not None:
            manual_val = _manual_value_for_auto_exposure(roles.auto_exposure)
            self._write_param(roles.auto_exposure, manual_val)
            _set_cur(roles.auto_exposure, manual_val)
            if self._is_cancelled():
                return _restore_baseline()

        # Pre-neutralize high gain & extreme sharpness before exposure/focus sweeps so
        # sensor noise and over-sharpening halos cannot mask true exposure/focus peaks.
        if roles.gain is not None:
            g_lo = _snap_value(roles.gain, float(roles.gain.min_value if roles.gain.min_value is not None else 0.0))
            self._write_param(roles.gain, g_lo)
            _set_cur(roles.gain, g_lo)

        orig_sharp_val = roles.sharpness.current_value if roles.sharpness is not None else None
        if roles.sharpness is not None:
            s_lo = float(roles.sharpness.min_value if roles.sharpness.min_value is not None else 0.0)
            s_hi = float(roles.sharpness.max_value if roles.sharpness.max_value is not None else 100.0)
            s_neutral = _snap_value(roles.sharpness, s_lo + 0.15 * (s_hi - s_lo))
            self._write_param(roles.sharpness, s_neutral)
            _set_cur(roles.sharpness, s_neutral)

        # Refresh neutral baseline so Stage 1 comparisons start from the clean gain/sharpness state
        if roles.gain is not None or roles.sharpness is not None:
            best_report, best_frame = self._capture_settled(roles.exposure, best_exp_val)

        if roles.exposure is not None:
            desc = roles.exposure
            lo = desc.min_value if desc.min_value is not None else 10.0
            hi = desc.max_value if desc.max_value is not None else 500.0
            # Cap coarse sweep near motion-blur comfort limit while still testing slightly higher if dark
            cap_hi = lo + max(1.0, (hi - lo) * min(0.85, weights.max_exposure_frac + 0.25))
            # Log-spaced coarse sweep works well across both small (5..500) and wide (2..5000) shutter ranges
            lo_pos = max(1.0, lo)
            ratios = np.geomspace(lo_pos, max(lo_pos + 1.0, cap_hi), num=7)
            coarse_vals = _dedup_grid(desc, [float(v) for v in ratios])

            def _exposure_rank(rep: ImageQualityReport) -> float:
                # Primary: overall_score; secondary tie-breaker prevents flatlining at 0.0 under extreme clipping
                return rep.overall_score - 0.15 * (rep.clip_high_pct + rep.clip_low_pct) - 0.05 * abs(rep.mean_luma - 122.0)

            stage_best_val = coarse_vals[0]
            stage_best_rep = best_report
            stage_best_fr = best_frame
            stage_best_rank = -1e9
            for i, cand in enumerate(coarse_vals):
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(desc, cand)
                self._emit(12 + int(16 * (i + 1) / max(1, len(coarse_vals))), f"Stage 1/4: Testing exposure {cand}…", rep.overall_score, fr)
                rk = _exposure_rank(rep)
                if rk > stage_best_rank:
                    stage_best_rank = rk
                    stage_best_rep, stage_best_fr, stage_best_val = rep, fr, cand

            # Fine refinement around winning exposure
            span = max(float(desc.step or 1.0) * 2.0, float(stage_best_val) * 0.25)
            fine_vals = _dedup_grid(desc, [float(stage_best_val) - span, float(stage_best_val) - span * 0.5, float(stage_best_val) + span * 0.5, float(stage_best_val) + span])
            for cand in fine_vals:
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(desc, cand)
                rk = _exposure_rank(rep)
                if rk > stage_best_rank + 0.15:
                    stage_best_rank = rk
                    stage_best_rep, stage_best_fr, stage_best_val = rep, fr, cand

            self._write_param(desc, stage_best_val)
            _set_cur(desc, stage_best_val)
            best_exp_val = stage_best_val
            best_report, best_frame = stage_best_rep, stage_best_fr

        if roles.gain is not None:
            desc = roles.gain
            lo = desc.min_value if desc.min_value is not None else 0.0
            hi = desc.max_value if desc.max_value is not None else 100.0
            # Prefer low gain values to keep sensor noise floor minimal
            cands = _dedup_grid(desc, [lo, lo + 0.12 * (hi - lo), lo + 0.25 * (hi - lo), lo + 0.42 * (hi - lo)])
            g_best = best_changes.get(desc.name, (desc.source, desc.current_value))[1]
            for i, cand in enumerate(cands):
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                self._emit(30 + int(10 * (i + 1) / max(1, len(cands))), f"Stage 1/4: Checking low-noise gain {cand}…", rep.overall_score, fr)
                if rep.overall_score > best_report.overall_score + 0.15:
                    best_report, best_frame, g_best = rep, fr, cand
            self._write_param(desc, g_best)
            _set_cur(desc, g_best)

        if roles.backlight is not None:
            desc = roles.backlight
            cur_bl = desc.current_value
            cands = [False, True] if desc.value_type == "bool" else _dedup_grid(desc, [desc.min_value or 0, desc.max_value or 1])
            bl_best = cur_bl
            for cand in cands:
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                if rep.overall_score > best_report.overall_score + 0.25:
                    best_report, best_frame, bl_best = rep, fr, cand
            self._write_param(desc, bl_best)
            _set_cur(desc, bl_best)

        # --- Stage 2: Focus Sweep (conditional — only if camera exposes manual focus!) ---
        if roles.focus_abs is not None:
            if roles.focus_auto is not None:
                self._write_param(roles.focus_auto, False)
                _set_cur(roles.focus_auto, False)
            desc = roles.focus_abs
            lo = desc.min_value if desc.min_value is not None else 0.0
            hi = desc.max_value if desc.max_value is not None else 255.0
            coarse_f = _dedup_grid(desc, list(np.linspace(lo, hi, num=7)))
            f_best = coarse_f[0]
            f_best_edge = -1.0
            for i, cand in enumerate(coarse_f):
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                self._emit(42 + int(12 * (i + 1) / max(1, len(coarse_f))), f"Stage 2/4: Sweeping focus ({cand})…", rep.overall_score, fr)
                # Contrast-detect AF metric: unsaturated Tenengrad guarded against noise & halos
                af_score = max(0.0, rep.tenengrad - 20.0 * (rep.noise_sigma ** 2)) * (1.0 - 0.55 * rep.halo_penalty)
                if af_score > f_best_edge:
                    f_best_edge = af_score
                    f_best = cand
                    best_report, best_frame = rep, fr
            # Fine sweep around best focus
            step_span = (hi - lo) / 10.0
            for cand in _dedup_grid(desc, [float(f_best) - step_span, float(f_best) - step_span * 0.5, float(f_best) + step_span * 0.5, float(f_best) + step_span]):
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                af_score = max(0.0, rep.tenengrad - 20.0 * (rep.noise_sigma ** 2)) * (1.0 - 0.55 * rep.halo_penalty)
                if af_score > f_best_edge * 1.01:
                    f_best_edge = af_score
                    f_best = cand
                    best_report, best_frame = rep, fr
            self._write_param(desc, f_best)
            _set_cur(desc, f_best)
            notes.append(f"Focus locked at {f_best} using distant edge sharpness.")
        else:
            notes.append("Fixed-focus optics — optimizing via exposure, tone & edge controls.")
            self._emit(54, "Stage 2/4: Fixed-focus optics — skipping focus sweep…", best_report.overall_score, best_frame)

        # --- Stage 3: Tone Mapping (Gamma, Brightness, Contrast) ---
        tone_roles = [
            (r, label) for r, label in (
                (roles.gamma, "gamma"),
                (roles.brightness, "brightness"),
                (roles.contrast, "contrast"),
            )
            if r is not None
        ]
        for t_idx, (desc, label) in enumerate(tone_roles):
            lo = desc.min_value if desc.min_value is not None else (float(desc.current_value or 0) - 20.0)
            hi = desc.max_value if desc.max_value is not None else (float(desc.current_value or 0) + 20.0)
            cur = float(desc.current_value if desc.current_value is not None else (lo + hi) * 0.5)
            span = (hi - lo) * 0.16
            cands = _dedup_grid(desc, [cur - span, cur - span * 0.5, cur, cur + span * 0.5, cur + span])
            t_best = _snap_value(desc, cur)
            for cand in cands:
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                pct = 58 + int(18 * (t_idx + 1) / max(1, len(tone_roles)))
                self._emit(pct, f"Stage 3/4: Tuning {label} ({cand})…", rep.overall_score, fr)
                # Guard against trading clipping for artificial brightness
                clip_ok = (rep.clip_high_pct <= best_report.clip_high_pct + 0.6) and (rep.clip_low_pct <= best_report.clip_low_pct + 1.0)
                if clip_ok and rep.overall_score > best_report.overall_score + 0.12:
                    best_report, best_frame, t_best = rep, fr, cand
            self._write_param(desc, t_best)
            _set_cur(desc, t_best)

        # --- Stage 4: Edge & Color Refinement (Anti-Halo Sharpness Sweep + WB check) ---
        if roles.sharpness is not None:
            desc = roles.sharpness
            lo = desc.min_value if desc.min_value is not None else 0.0
            hi = desc.max_value if desc.max_value is not None else 100.0
            # Sweep conservatively from low to medium-high; stop immediately when halo or noise spikes!
            sweep_fracs = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]
            cands = _dedup_grid(desc, [lo + f * (hi - lo) for f in sweep_fracs])
            s_best = cands[0]
            s_best_rep = None
            ref_noise = None
            ref_halo = None

            for i, cand in enumerate(cands):
                if self._is_cancelled():
                    return _restore_baseline()
                self._write_param(desc, cand)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                self._emit(78 + int(12 * (i + 1) / max(1, len(cands))), f"Stage 4/4: Refining sharpness ({cand}) with halo guard…", rep.overall_score, fr)

                if i == 0:
                    s_best = cand
                    s_best_rep = rep
                    ref_noise = rep.noise_sigma
                    ref_halo = rep.halo_ratio
                    best_report, best_frame = rep, fr
                    continue

                noise_spiked = (rep.noise_sigma > ref_noise + 2.5) and (rep.noise_penalty > s_best_rep.noise_penalty + 0.10)
                halo_spiked = (rep.halo_ratio > ref_halo + 0.07) or (rep.halo_penalty > 0.25)
                if halo_spiked or noise_spiked:
                    notes.append(f"Stopped sharpness sweep at {cand} to prevent ringing halos/noise.")
                    break
                if rep.overall_score > s_best_rep.overall_score + 0.08:
                    s_best = cand
                    s_best_rep = rep
                    best_report, best_frame = rep, fr
            self._write_param(desc, s_best)
            _set_cur(desc, s_best)

        if roles.auto_wb is not None:
            # Ensure natural white balance stays enabled if camera exposes it cleanly
            wb_cur = bool(roles.auto_wb.current_value)
            if not wb_cur:
                self._write_param(roles.auto_wb, True)
                rep, fr = self._capture_settled(roles.exposure, best_exp_val)
                if rep.overall_score >= best_report.overall_score - 0.5:
                    _set_cur(roles.auto_wb, True)
                    best_report, best_frame = rep, fr
                else:
                    self._write_param(roles.auto_wb, False)

        # --- Stage 5: Strict Readback Verification ---
        self._emit(94, "Stage 5/5: Verifying winning settings via readback…", best_report.overall_score, best_frame)
        v_rows, v_warns = self._write_changes(best_changes)
        notes.extend(v_warns)

        # If final live score dropped below baseline, be honest and revert automatically
        final_report, final_frame = self._capture_settled(roles.exposure, best_exp_val)
        if final_report.overall_score + 0.25 < base_report.overall_score:
            notes.append(
                f"Final score ({final_report.overall_score:.1f}) did not beat baseline ({base_report.overall_score:.1f}); reverted cleanly."
            )
            _restore_baseline()
            return OptimizationResult(
                cancelled=False,
                baseline_report=base_report,
                optimized_report=base_report,
                baseline_frame=base_frame,
                optimized_frame=base_frame,
                baseline_ros=base_ros,
                baseline_v4l2=base_v4l2,
                winning_ros={},
                winning_v4l2={},
                verification_rows=v_rows,
                notes=notes,
                evaluations_run=self._evals,
                profile=self._profile,
            )

        win_ros = {k: v for k, (s, v) in best_changes.items() if s == "ros2"}
        win_v4l2 = {k: v for k, (s, v) in best_changes.items() if s == "v4l2"}
        bad_verify = sum(1 for r in v_rows if r.status in (VerificationStatus.MISMATCH, VerificationStatus.ERROR))
        if bad_verify:
            notes.append(f"{bad_verify} parameter(s) did not match requested readback.")

        self._emit(100, f"Done! Quality {base_report.overall_score:.1f} → {final_report.overall_score:.1f}", final_report.overall_score, final_frame)
        return OptimizationResult(
            cancelled=False,
            baseline_report=base_report,
            optimized_report=final_report,
            baseline_frame=base_frame,
            optimized_frame=final_frame,
            baseline_ros=base_ros,
            baseline_v4l2=base_v4l2,
            winning_ros=win_ros,
            winning_v4l2=win_v4l2,
            verification_rows=v_rows,
            notes=notes,
            evaluations_run=self._evals,
            profile=self._profile,
        )


class AutoOptimizeWorker(QThread):
    """Non-blocking QThread runner for live closed-loop AutoImageOptimizer."""

    progress = Signal(int, str, float)  # pct, stage_text, live_score
    finished_result = Signal(object)    # OptimizationResult
    failed = Signal(str)

    def __init__(
        self,
        adapter: OptimizerAdapter,
        profile: OptimizationProfile,
        priority_roi_px: Optional[Tuple[int, int, int, int]] = None,
        settle_frames: int = 3,
        sample_frames: int = 3,
    ):
        super().__init__()
        self._adapter = adapter
        self._profile = profile
        self._roi_px = priority_roi_px
        self._settle_frames = settle_frames
        self._sample_frames = sample_frames
        self._cancel_flag = False

    def cancel(self) -> None:
        self._cancel_flag = True

    def run(self) -> None:
        try:
            opt = AutoImageOptimizer(
                adapter=self._adapter,
                profile=self._profile,
                priority_roi_px=self._roi_px,
                settle_frames=self._settle_frames,
                sample_frames=self._sample_frames,
                on_progress=lambda pct, txt, sc, _fr: self.progress.emit(pct, txt, sc),
                is_cancelled=lambda: self._cancel_flag,
            )
            res = opt.run()
            self.finished_result.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))
