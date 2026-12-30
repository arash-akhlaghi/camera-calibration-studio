"""Exact 3-phase, one-change-at-a-time closed-loop camera auto-tuner (agent-cam-mcp architecture).

Features:
- Strict single-parameter mutations per iteration with configurable budget (default 10, range 6..16).
- Driver readback verification after EVERY write; immediately detects & skips ignored/read-only params.
- Instant rollback whenever metrics degrade or anti-artifact guards trigger (noise/halo/clipping).
- Pluggable judges:
  - `RuleBasedJudge` (default, 100% offline)
  - `VisionLLMJudge` (optional OpenAI-compatible / Ollama / Gemini vision endpoint with automatic fallback)
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np

from .image_metrics import (
    BaselineComparison,
    ImageMetrics,
    average_metrics,
    compare_to_baseline,
    measure,
)
from .models import ParamDescriptor, VerificationRow, VerificationStatus
from .param_mapper import (
    CameraParameterMap,
    MappedParameter,
    map_camera_parameters,
    manual_mode_value,
    snap_to_bounds,
)
from .qt_compat import QThread, Signal


class TunerAdapter(Protocol):
    def list_params(self) -> List[ParamDescriptor]: ...
    def apply_params(self, ros_changes: Dict[str, Any], v4l2_changes: Dict[str, Any]) -> Tuple[List[VerificationRow], List[str]]: ...
    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]: ...
    def get_current_snapshot(self) -> Tuple[Dict[str, Any], Dict[str, Any]]: ...


class BackendTunerAdapter:
    """Wraps `CameraBackend` cleanly with zero camera-locking conflicts."""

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
class VLMConfig:
    endpoint_url: str = "http://localhost:11434/v1/chat/completions"
    model: str = "llava"
    api_key: str = ""
    timeout_s: float = 15.0


@dataclass
class IterationRecord:
    iteration: int
    phase: str
    logical_param: str
    param_name: str
    prev_value: Any
    requested_value: Any
    actual_value: Any
    outcome: str                    # "KEPT", "REVERTED", "IGNORED"
    reason: str
    score_before: float
    score_after: float


@dataclass
class ParamChangeRow:
    logical_name: str
    source: str
    param_name: str
    before: Any
    after: Any


@dataclass
class TuningReport:
    cancelled: bool
    baseline_metrics: ImageMetrics
    final_metrics: ImageMetrics
    comparison: BaselineComparison
    baseline_frame: Optional[np.ndarray]
    final_frame: Optional[np.ndarray]
    baseline_ros: Dict[str, Any] = field(default_factory=dict)
    baseline_v4l2: Dict[str, Any] = field(default_factory=dict)
    final_ros: Dict[str, Any] = field(default_factory=dict)
    final_v4l2: Dict[str, Any] = field(default_factory=dict)
    changed_params: List[ParamChangeRow] = field(default_factory=list)
    history: List[IterationRecord] = field(default_factory=list)
    verification_rows: List[VerificationRow] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    judge_used: str = "RuleBasedJudge"


@dataclass
class JudgeDecision:
    verdict: str                    # "keep" | "revert"
    reason: str
    next_action: Optional[Tuple[str, Any]] = None  # (logical_param, proposed_value) or None for "done"


# --- Perceptual anti-artifact guard shared by both judges ---

def check_artifact_guard(best_m: ImageMetrics, cand_m: ImageMetrics) -> Optional[str]:
    """Return plain-language failure reason if candidate triggers an anti-gaming guard."""
    if cand_m.noise_estimate > best_m.noise_estimate + 2.5 and cand_m.noise_estimate > 4.0:
        return f"Noise spike ({best_m.noise_estimate:.1f} → {cand_m.noise_estimate:.1f})"
    if cand_m.halo_ringing_score > best_m.halo_ringing_score + 0.06 and cand_m.halo_ringing_score > 0.14:
        return f"Halo/ringing spike ({best_m.halo_ringing_score:.2f} → {cand_m.halo_ringing_score:.2f})"
    if cand_m.highlight_clip_pct > max(best_m.highlight_clip_pct + 1.8, 3.0) and best_m.highlight_clip_pct < 15.0:
        return f"Highlight clipping rose ({best_m.highlight_clip_pct:.1f}% → {cand_m.highlight_clip_pct:.1f}%)"
    if cand_m.shadow_clip_pct > max(best_m.shadow_clip_pct + 3.0, 5.0) and best_m.shadow_clip_pct < 20.0:
        return f"Shadow clipping rose ({best_m.shadow_clip_pct:.1f}% → {cand_m.shadow_clip_pct:.1f}%)"
    return None


def _encode_jpeg_data_url(frame: Optional[np.ndarray], max_width: int = 512) -> str:
    if frame is None or frame.size == 0:
        return ""
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def parse_vlm_response(text: str, param_map: CameraParameterMap) -> JudgeDecision:
    """Strictly parse and validate Vision-LLM JSON response; raises ValueError on invalid schema."""
    cleaned = text.strip()
    # Strip optional markdown ```json ... ``` fences
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        m2 = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if m2:
            cleaned = m2.group(1)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("VLM response is not a JSON object")

    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict not in ("keep", "revert"):
        raise ValueError(f"Invalid verdict: {verdict!r}")
    reason = str(data.get("reason", "")).strip() or f"VLM verdict: {verdict}"

    nxt = data.get("next_action")
    next_action: Optional[Tuple[str, Any]] = None
    if isinstance(nxt, dict):
        p_name = str(nxt.get("param", "")).strip().lower()
        mp = param_map.get(p_name)
        if mp is None:
            raise ValueError(f"VLM suggested unknown/unsupported param: {p_name!r}")
        raw_val = nxt.get("value")
        if raw_val is None or isinstance(raw_val, (dict, list)):
            raise ValueError(f"Invalid value for param {p_name!r}: {raw_val!r}")
        next_action = (p_name, snap_to_bounds(mp.desc, float(raw_val)))
    elif nxt in (None, "done", "stop"):
        next_action = None
    else:
        raise ValueError(f"Invalid next_action: {nxt!r}")

    return JudgeDecision(verdict=verdict, reason=reason, next_action=next_action)


class RuleBasedJudge:
    """100% offline deterministic judge enforcing 3-phase discipline & anti-artifact guards."""

    name = "RuleBasedJudge"

    def evaluate(
        self,
        logical_param: str,
        best_metrics: ImageMetrics,
        cand_metrics: ImageMetrics,
        baseline_frame: Optional[np.ndarray] = None,
        current_frame: Optional[np.ndarray] = None,
        param_map: Optional[CameraParameterMap] = None,
        phase: str = "",
    ) -> JudgeDecision:
        cmp_res = compare_to_baseline(best_metrics, cand_metrics)

        # Always allow escaping severe clipping/underexposure or big net quality jumps from lowering gain/exposure
        escaping_clip = (
            (best_metrics.highlight_clip_pct > 15.0 and cand_metrics.highlight_clip_pct < best_metrics.highlight_clip_pct - 4.0)
            or (best_metrics.shadow_clip_pct > 20.0 and cand_metrics.shadow_clip_pct < best_metrics.shadow_clip_pct - 4.0)
        )
        big_clean_gain = (
            logical_param in ("gain", "exposure")
            and cmp_res.score_delta >= 3.0
            and cand_metrics.noise_estimate <= best_metrics.noise_estimate + 1.5
        )
        if not escaping_clip and not big_clean_gain:
            guard_err = check_artifact_guard(best_metrics, cand_metrics)
            if guard_err:
                return JudgeDecision(verdict="revert", reason=guard_err)

        # Focus phase optimizes edge crispness / sharpness cleanly
        if logical_param == "focus":
            best_af = max(0.0, best_metrics.tenengrad - 20.0 * (best_metrics.noise_estimate ** 2))
            cand_af = max(0.0, cand_metrics.tenengrad - 20.0 * (cand_metrics.noise_estimate ** 2))
            if cand_af > best_af * 1.04 and cand_metrics.composite_score >= best_metrics.composite_score - 1.5:
                return JudgeDecision(verdict="keep", reason=f"Focus edge energy improved ({best_af:.0f} → {cand_af:.0f})")
            return JudgeDecision(verdict="revert", reason="Focus step reduced or did not improve sharpness")

        # White balance phase checks color_cast reduction
        if logical_param == "white_balance":
            if cand_metrics.color_cast < best_metrics.color_cast - 1.8 and cand_metrics.composite_score >= best_metrics.composite_score - 0.5:
                return JudgeDecision(verdict="keep", reason=f"Color cast reduced ({best_metrics.color_cast:.1f} → {cand_metrics.color_cast:.1f})")
            return JudgeDecision(verdict="revert", reason="White balance did not neutralize color cast")

        if cmp_res.score_delta >= 0.35 or escaping_clip:
            return JudgeDecision(verdict="keep", reason=cmp_res.summary)
        return JudgeDecision(verdict="revert", reason=f"No gain (Δscore {cmp_res.score_delta:+.1f}) — {cmp_res.summary}")


class VisionLLMJudge:
    """Optional pluggable OpenAI-compatible / Ollama / Gemini vision judge with safe offline fallback."""

    name = "VisionLLMJudge"

    def __init__(self, config: VLMConfig, fallback: Optional[RuleBasedJudge] = None):
        self._cfg = config
        self._fallback = fallback or RuleBasedJudge()
        self.last_fallback_note: str = ""

    def evaluate(
        self,
        logical_param: str,
        best_metrics: ImageMetrics,
        cand_metrics: ImageMetrics,
        baseline_frame: Optional[np.ndarray] = None,
        current_frame: Optional[np.ndarray] = None,
        param_map: Optional[CameraParameterMap] = None,
        phase: str = "",
    ) -> JudgeDecision:
        # Hard anti-artifact check runs locally first so hallucinated advice cannot ruin frames
        if logical_param != "exposure":
            guard_err = check_artifact_guard(best_metrics, cand_metrics)
            if guard_err:
                return JudgeDecision(verdict="revert", reason=f"Guard: {guard_err}")

        try:
            prompt = (
                "You are a robotics camera calibration & computer vision engineer inspecting a camera tuning step.\n"
                f"Phase: {phase}. Parameter just adjusted: {logical_param}.\n"
                f"Best-so-far metrics: {json.dumps(best_metrics.to_dict())}\n"
                f"Candidate metrics: {json.dumps(cand_metrics.to_dict())}\n"
                f"Available parameter ranges: {json.dumps(param_map.available_ranges() if param_map else {})}\n"
                'Respond ONLY with strict JSON: {"verdict":"keep"|"revert","reason":"short plain explanation","next_action":{"param":"<logical>","value":<num>}|"done"}'
            )
            content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
            b_url = _encode_jpeg_data_url(baseline_frame)
            c_url = _encode_jpeg_data_url(current_frame)
            if b_url:
                content.append({"type": "image_url", "image_url": {"url": b_url}})
            if c_url:
                content.append({"type": "image_url", "image_url": {"url": c_url}})

            payload = {
                "model": self._cfg.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.1,
                "max_tokens": 220,
            }
            headers = {"Content-Type": "application/json"}
            if self._cfg.api_key:
                headers["Authorization"] = f"Bearer {self._cfg.api_key}"

            req = urllib.request.Request(
                self._cfg.endpoint_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._cfg.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["choices"][0]["message"]["content"]
            decision = parse_vlm_response(text, param_map or CameraParameterMap())
            self.last_fallback_note = ""
            return decision
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, json.JSONDecodeError, OSError) as exc:
            self.last_fallback_note = f"VLM unavailable ({exc}); fell back to offline judge."
            return self._fallback.evaluate(logical_param, best_metrics, cand_metrics, baseline_frame, current_frame, param_map, phase)


class AutoTuner:
    """Strict 3-phase, one-change-at-a-time closed-loop camera auto-tuner."""

    def __init__(
        self,
        adapter: TunerAdapter,
        max_iterations: int = 10,
        settle_frames: int = 4,
        sample_frames: int = 3,
        exposure_ceiling_frac: float = 0.55,
        priority_roi_px: Optional[Tuple[int, int, int, int]] = None,
        judge: Optional[Any] = None,
        frame_wait_timeout_s: float = 1.8,
        on_progress: Optional[Callable[[int, str, Optional[IterationRecord]], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ):
        self._adapter = adapter
        self._max_iter = max(4, min(20, int(max_iterations)))
        self._settle_frames = max(0, int(settle_frames))
        self._sample_frames = max(1, int(sample_frames))
        self._exp_ceil_frac = float(np.clip(exposure_ceiling_frac, 0.15, 0.95))
        self._roi_px = priority_roi_px
        self._judge = judge or RuleBasedJudge()
        self._frame_timeout_s = max(0.3, float(frame_wait_timeout_s))
        self._on_progress = on_progress
        self._is_cancelled = is_cancelled or (lambda: False)
        self._last_seq = -1

    def _emit(self, pct: int, phase_text: str, rec: Optional[IterationRecord] = None) -> None:
        if self._on_progress:
            try:
                self._on_progress(int(max(0, min(100, pct))), phase_text, rec)
            except Exception:
                pass

    def _write_one(self, desc: ParamDescriptor, value: Any) -> Tuple[Optional[VerificationRow], str]:
        if desc.source == "ros2":
            rows, warns = self._adapter.apply_params({desc.name: value}, {})
        else:
            rows, warns = self._adapter.apply_params({}, {desc.name: value})
        row = rows[0] if rows else None
        return row, ("; ".join(warns) if warns else "")

    def _capture_settled(self, n_samples: Optional[int] = None) -> Tuple[ImageMetrics, Optional[np.ndarray]]:
        samples_n = n_samples if n_samples is not None else self._sample_frames
        needed = self._settle_frames + samples_n
        frames: List[np.ndarray] = []
        seen = 0
        deadline = time.monotonic() + self._frame_timeout_s

        while seen < needed and time.monotonic() < deadline:
            if self._is_cancelled():
                break
            fr, seq = self._adapter.get_latest_frame()
            if fr is not None and seq != self._last_seq:
                self._last_seq = seq
                seen += 1
                if seen > self._settle_frames:
                    frames.append(fr)
            else:
                time.sleep(0.015)

        if not frames:
            fr, seq = self._adapter.get_latest_frame()
            if fr is not None:
                self._last_seq = seq
                frames.append(fr)

        mets = [measure(f, self._roi_px) for f in frames]
        return average_metrics(mets), (frames[-1] if frames else None)

    def _build_phase_candidates(
        self,
        cmap: CameraParameterMap,
        base_m: ImageMetrics,
    ) -> List[Tuple[str, str, float]]:
        """Generate ordered `(phase_label, logical_param, candidate_value)` steps."""
        queue: List[Tuple[str, str, float]] = []

        # --- Phase 1: Exposure & Gain (Dynamic Range First) ---
        if cmap.has("exposure"):
            mp = cmap.get("exposure")
            assert mp is not None
            cur = float(mp.desc.current_value if mp.desc.current_value is not None else (mp.min_val + mp.max_val) * 0.25)
            ceil_v = mp.min_val + (mp.max_val - mp.min_val) * self._exp_ceil_frac
            lo_pos = max(1.0, mp.min_val)
            # If overexposed/bright, step downward first; if dark, step upward toward ceiling; otherwise bracket
            if base_m.mean_brightness > 148 or base_m.highlight_clip_pct > 2.5:
                vals = [cur * 0.55, cur * 0.30, cur * 0.18]
            elif base_m.mean_brightness < 100 or base_m.shadow_clip_pct > 4.0:
                vals = [min(ceil_v, cur * 1.45), min(ceil_v, cur * 2.0), cur * 0.75]
            else:
                vals = [cur * 0.75, min(ceil_v, cur * 1.25)]
            for v in vals:
                sv = snap_to_bounds(mp.desc, max(lo_pos, min(ceil_v, v)))
                if sv != snap_to_bounds(mp.desc, cur):
                    queue.append(("Phase 1/3: Exposure & Gain", "exposure", float(sv)))

        if cmap.has("gain"):
            mp = cmap.get("gain")
            assert mp is not None
            cur = float(mp.desc.current_value if mp.desc.current_value is not None else mp.min_val)
            span = mp.max_val - mp.min_val
            # Prefer lower gain (reduces noise floor)
            vals = [mp.min_val, mp.min_val + 0.15 * span]
            if cur > mp.min_val + 0.2 * span:
                vals.insert(0, mp.min_val + 0.05 * span)
            for v in vals:
                sv = snap_to_bounds(mp.desc, v)
                if sv != snap_to_bounds(mp.desc, cur):
                    queue.append(("Phase 1/3: Exposure & Gain", "gain", float(sv)))

        # --- Phase 2: Focus (if supported) & Sharpness ---
        if cmap.has("focus"):
            mp = cmap.get("focus")
            assert mp is not None
            for frac in (0.18, 0.36, 0.55, 0.74, 0.90):
                sv = snap_to_bounds(mp.desc, mp.min_val + frac * (mp.max_val - mp.min_val))
                queue.append(("Phase 2/3: Focus & Sharpness", "focus", float(sv)))

        if cmap.has("sharpness"):
            mp = cmap.get("sharpness")
            assert mp is not None
            span = mp.max_val - mp.min_val
            for frac in (0.20, 0.35, 0.55, 0.75):
                sv = snap_to_bounds(mp.desc, mp.min_val + frac * span)
                queue.append(("Phase 2/3: Focus & Sharpness", "sharpness", float(sv)))

        # --- Phase 3: Contrast, Gamma & White Balance ---
        if cmap.has("gamma"):
            mp = cmap.get("gamma")
            assert mp is not None
            cur = float(mp.desc.current_value if mp.desc.current_value is not None else (mp.min_val + mp.max_val) * 0.5)
            span = (mp.max_val - mp.min_val) * 0.14
            for v in (cur + span, cur - span):
                queue.append(("Phase 3/3: Contrast & WB", "gamma", float(snap_to_bounds(mp.desc, v))))

        if cmap.has("contrast"):
            mp = cmap.get("contrast")
            assert mp is not None
            cur = float(mp.desc.current_value if mp.desc.current_value is not None else (mp.min_val + mp.max_val) * 0.5)
            span = (mp.max_val - mp.min_val) * 0.12
            for v in (cur + span, cur - span):
                queue.append(("Phase 3/3: Contrast & WB", "contrast", float(snap_to_bounds(mp.desc, v))))

        if cmap.has("white_balance"):
            mp = cmap.get("white_balance")
            assert mp is not None
            if base_m.color_cast > 5.0:
                for kelvin in (4500.0, 5500.0, 3800.0):
                    sv = snap_to_bounds(mp.desc, kelvin)
                    queue.append(("Phase 3/3: Contrast & WB", "white_balance", float(sv)))

        return queue

    def run(self) -> TuningReport:
        # 1. Identify & Map
        params = self._adapter.list_params()
        cmap = map_camera_parameters(params)
        notes = list(cmap.unsupported_notes)

        # 2. Save Baseline
        self._emit(4, "Saving baseline frame & camera parameters…")
        base_ros, base_v4l2 = self._adapter.get_current_snapshot()
        base_metrics, base_frame = self._capture_settled(n_samples=3)

        best_metrics = base_metrics
        best_frame = base_frame
        cur_state: Dict[str, Any] = {k: mp.desc.current_value for k, mp in cmap.targets.items()}
        touched_descs: Dict[str, ParamDescriptor] = {}
        ignored_params: set = set()
        unlocked_autos: set = set()
        history: List[IterationRecord] = []

        def _restore_all_baseline() -> TuningReport:
            r_res: Dict[str, Any] = {}
            v_res: Dict[str, Any] = {}
            for p_desc in touched_descs.values():
                if p_desc.source == "ros2" and p_desc.name in base_ros:
                    r_res[p_desc.name] = base_ros[p_desc.name]
                elif p_desc.source == "v4l2" and p_desc.name in base_v4l2:
                    v_res[p_desc.name] = base_v4l2[p_desc.name]
            if r_res or v_res:
                self._adapter.apply_params(r_res, v_res)
            self._emit(100, "Cancelled — restored baseline camera settings.")
            return TuningReport(
                cancelled=True,
                baseline_metrics=base_metrics,
                final_metrics=base_metrics,
                comparison=compare_to_baseline(base_metrics, base_metrics),
                baseline_frame=base_frame,
                final_frame=base_frame,
                baseline_ros=base_ros,
                baseline_v4l2=base_v4l2,
                final_ros=dict(base_ros),
                final_v4l2=dict(base_v4l2),
                history=history,
                notes=notes + ["Cancelled — baseline restored cleanly."],
                judge_used=self._judge.name,
            )

        # 3. Iterative One-Change-at-a-Time Loop
        candidates = self._build_phase_candidates(cmap, base_metrics)
        useful_iters = 0
        next_override: Optional[Tuple[str, str, float]] = None
        cand_idx = 0

        while useful_iters < self._max_iter:
            if self._is_cancelled():
                return _restore_all_baseline()

            if next_override is not None:
                phase_lbl, logical, target_raw = next_override
                next_override = None
            elif cand_idx < len(candidates):
                phase_lbl, logical, target_raw = candidates[cand_idx]
                cand_idx += 1
            else:
                break

            if logical in ignored_params or not cmap.has(logical):
                continue

            mp = cmap.get(logical)
            assert mp is not None
            prev_val = cur_state.get(logical, mp.desc.current_value)
            req_val = snap_to_bounds(mp.desc, target_raw)
            if req_val == prev_val:
                continue

            # Ensure parent auto toggle is switched to manual once before touching manual control
            if mp.auto_toggle is not None and mp.auto_toggle.name not in unlocked_autos:
                man_val = manual_mode_value(mp.auto_toggle)
                self._write_one(mp.auto_toggle, man_val)
                touched_descs[mp.auto_toggle.name] = mp.auto_toggle
                unlocked_autos.add(mp.auto_toggle.name)

            # Write exactly ONE parameter change
            v_row, _w = self._write_one(mp.desc, req_val)
            touched_descs[mp.desc.name] = mp.desc

            # Strict per-step driver readback check
            actual = v_row.actual if v_row is not None else None
            driver_failed = (
                v_row is None
                or v_row.status in (VerificationStatus.READ_ONLY, VerificationStatus.ERROR)
                or actual is None
                or (actual == prev_val and req_val != prev_val)
            )
            if driver_failed:
                ignored_params.add(logical)
                rec = IterationRecord(
                    iteration=useful_iters + 1,
                    phase=phase_lbl,
                    logical_param=logical,
                    param_name=mp.desc.name,
                    prev_value=prev_val,
                    requested_value=req_val,
                    actual_value=actual,
                    outcome="IGNORED",
                    reason="IGNORED BY DRIVER (read-only or clamped unchanged) — skipped",
                    score_before=best_metrics.composite_score,
                    score_after=best_metrics.composite_score,
                )
                history.append(rec)
                self._emit(int(10 + 80 * useful_iters / max(1, self._max_iter)), phase_lbl, rec)
                continue

            # Capture settled frame & evaluate via Decision Judge
            useful_iters += 1
            cand_metrics, cand_frame = self._capture_settled(n_samples=2)
            decision = self._judge.evaluate(
                logical_param=logical,
                best_metrics=best_metrics,
                cand_metrics=cand_metrics,
                baseline_frame=base_frame,
                current_frame=cand_frame,
                param_map=cmap,
                phase=phase_lbl,
            )

            if decision.verdict == "keep":
                cur_state[logical] = actual
                score_before = best_metrics.composite_score
                best_metrics = cand_metrics
                best_frame = cand_frame
                outcome = "KEPT"
                score_after = cand_metrics.composite_score
                if decision.next_action is not None:
                    n_p, n_v = decision.next_action
                    next_override = (phase_lbl, n_p, float(n_v))
            else:
                # Instant rollback to previous verified value!
                self._write_one(mp.desc, prev_val)
                score_before = best_metrics.composite_score
                score_after = cand_metrics.composite_score
                outcome = "REVERTED"

            rec = IterationRecord(
                iteration=useful_iters,
                phase=phase_lbl,
                logical_param=logical,
                param_name=mp.desc.name,
                prev_value=prev_val,
                requested_value=req_val,
                actual_value=actual,
                outcome=outcome,
                reason=decision.reason,
                score_before=score_before,
                score_after=score_after,
            )
            history.append(rec)
            pct = int(10 + 80 * useful_iters / max(1, self._max_iter))
            self._emit(pct, f"{phase_lbl} (Iter {useful_iters}/{self._max_iter})", rec)

            if isinstance(self._judge, VisionLLMJudge) and self._judge.last_fallback_note:
                if self._judge.last_fallback_note not in notes:
                    notes.append(self._judge.last_fallback_note)

        # 5. Finalize & Verify Readback
        self._emit(94, "Finalizing & verifying winning camera settings…")
        final_ros: Dict[str, Any] = {}
        final_v4l2: Dict[str, Any] = {}
        changed_rows: List[ParamChangeRow] = []

        # Collect only touched values that actually differ from baseline
        for logical, mp in cmap.targets.items():
            if mp.desc.name not in touched_descs:
                continue
            final_v = cur_state.get(logical, mp.desc.current_value)
            base_v = base_ros.get(mp.desc.name) if mp.desc.source == "ros2" else base_v4l2.get(mp.desc.name)
            if final_v != base_v:
                if mp.desc.source == "ros2":
                    final_ros[mp.desc.name] = final_v
                else:
                    final_v4l2[mp.desc.name] = final_v
                changed_rows.append(ParamChangeRow(logical, mp.desc.source, mp.desc.name, base_v, final_v))

        # Include unlocked auto toggles if changed from baseline
        for aname, adesc in cmap.auto_toggles.items():
            if adesc.name in unlocked_autos:
                man_v = manual_mode_value(adesc)
                base_v = base_ros.get(adesc.name) if adesc.source == "ros2" else base_v4l2.get(adesc.name)
                if man_v != base_v:
                    if adesc.source == "ros2":
                        final_ros[adesc.name] = man_v
                    else:
                        final_v4l2[adesc.name] = man_v
                    changed_rows.insert(0, ParamChangeRow(aname, adesc.source, adesc.name, base_v, man_v))

        ver_rows, ver_warns = self._adapter.apply_params(final_ros, final_v4l2) if (final_ros or final_v4l2) else ([], [])
        notes.extend(ver_warns)

        final_metrics, final_frame = self._capture_settled(n_samples=2)
        if final_metrics.composite_score + 0.5 < base_metrics.composite_score:
            notes.append("Final live score did not beat baseline; reverted cleanly.")
            _restore_all_baseline()
            return TuningReport(
                cancelled=False,
                baseline_metrics=base_metrics,
                final_metrics=base_metrics,
                comparison=compare_to_baseline(base_metrics, base_metrics),
                baseline_frame=base_frame,
                final_frame=base_frame,
                baseline_ros=base_ros,
                baseline_v4l2=base_v4l2,
                final_ros={},
                final_v4l2={},
                changed_params=[],
                history=history,
                verification_rows=ver_rows,
                notes=notes,
                judge_used=self._judge.name,
            )

        comparison = compare_to_baseline(base_metrics, final_metrics)
        self._emit(100, f"Done — {comparison.verdict} ({base_metrics.composite_score:.1f} → {final_metrics.composite_score:.1f})")
        return TuningReport(
            cancelled=False,
            baseline_metrics=base_metrics,
            final_metrics=final_metrics,
            comparison=comparison,
            baseline_frame=base_frame,
            final_frame=final_frame,
            baseline_ros=base_ros,
            baseline_v4l2=base_v4l2,
            final_ros=final_ros,
            final_v4l2=final_v4l2,
            changed_params=changed_rows,
            history=history,
            verification_rows=ver_rows,
            notes=notes,
            judge_used=self._judge.name,
        )


class AutoTunerWorker(QThread):
    """Non-blocking QThread runner streaming live phase & per-iteration results to Step 2."""

    progress = Signal(int, str, object)  # pct, phase_label, IterationRecord | None
    finished_report = Signal(object)    # TuningReport
    failed = Signal(str)

    def __init__(
        self,
        adapter: TunerAdapter,
        max_iterations: int = 10,
        priority_roi_px: Optional[Tuple[int, int, int, int]] = None,
        use_vlm: bool = False,
        vlm_config: Optional[VLMConfig] = None,
        settle_frames: int = 4,
    ):
        super().__init__()
        self._adapter = adapter
        self._max_iter = max_iterations
        self._roi_px = priority_roi_px
        self._use_vlm = use_vlm
        self._vlm_config = vlm_config or VLMConfig()
        self._settle_frames = settle_frames
        self._cancel_flag = False

    def cancel(self) -> None:
        self._cancel_flag = True

    def run(self) -> None:
        try:
            judge = VisionLLMJudge(self._vlm_config) if self._use_vlm else RuleBasedJudge()
            tuner = AutoTuner(
                adapter=self._adapter,
                max_iterations=self._max_iter,
                settle_frames=self._settle_frames,
                sample_frames=3,
                priority_roi_px=self._roi_px,
                judge=judge,
                on_progress=lambda pct, phase, rec: self.progress.emit(pct, phase, rec),
                is_cancelled=lambda: self._cancel_flag,
            )
            report = tuner.run()
            self.finished_report.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))
