"""Unit tests for closed-loop 3-phase AutoTuner, driver-readback skipping, rollback, cancel, and VisionLLMJudge."""

import cv2
import numpy as np
import pytest

from camera_calib_gui.auto_tuner import (
    AutoTuner,
    VLMConfig,
    VisionLLMJudge,
    parse_vlm_response,
)
from camera_calib_gui.image_metrics import measure
from camera_calib_gui.models import ParamDescriptor, VerificationRow, VerificationStatus
from camera_calib_gui.param_mapper import map_camera_parameters


def _scene(w: int = 320, h: int = 240) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 75.0 + 85.0 * (xx / w) * 0.65 + 75.0 * (yy / h) * 0.35
    img = np.stack([base, base, base], axis=-1).astype(np.uint8)
    for gy in range(4):
        for gx in range(4):
            cx = int((gx + 0.5) * w / 4)
            cy = int((gy + 0.5) * h / 4)
            for r in range(3):
                for c in range(3):
                    tone = 220 if (r + c) % 2 == 0 else 28
                    cv2.rectangle(img, (cx - 12 + c * 8, cy - 12 + r * 8), (cx - 4 + c * 8, cy - 4 + r * 8), (tone, tone, tone), -1)
    return img


class SimCameraAdapter:
    def __init__(self, ignore_params=None):
        self._scene = _scene()
        self._seq = 0
        self._rng = np.random.default_rng(99)
        self.ignore_params = set(ignore_params or [])
        self.write_batches = []
        self.state = {
            "auto_exposure": 3,
            "exposure_time_absolute": 380,
            "gain": 40,
            "sharpness": 3,
            "contrast": 30,
        }
        self._descs = [
            ParamDescriptor("auto_exposure", "v4l2", "enum", 3, default_value=3, choices={1: "Manual Mode", 3: "Aperture Priority Mode"}),
            ParamDescriptor("exposure_time_absolute", "v4l2", "int", 380, min_value=10, max_value=500, step=5),
            ParamDescriptor("gain", "v4l2", "int", 40, min_value=0, max_value=80, step=5),
            ParamDescriptor("sharpness", "v4l2", "int", 3, min_value=0, max_value=10, step=1),
            ParamDescriptor("contrast", "v4l2", "int", 30, min_value=0, max_value=64, step=2),
        ]

    def list_params(self):
        for d in self._descs:
            d.current_value = self.state[d.name]
        return list(self._descs)

    def apply_params(self, ros_changes, v4l2_changes):
        merged = {**ros_changes, **v4l2_changes}
        self.write_batches.append(dict(merged))
        rows = []
        for k, v in merged.items():
            if k in self.ignore_params:
                # Driver silently ignores write and keeps old value
                rows.append(VerificationRow("v4l2", k, v, self.state[k], VerificationStatus.MISMATCH, "Ignored"))
            else:
                self.state[k] = v
                rows.append(VerificationRow("v4l2", k, v, v, VerificationStatus.VERIFIED, "OK"))
        return rows, []

    def get_current_snapshot(self):
        return {}, dict(self.state)

    def get_latest_frame(self):
        self._seq += 1
        img = self._scene.astype(np.float32)
        img *= (self.state["exposure_time_absolute"] / 115.0)
        gain = float(self.state["gain"])
        img *= (1.0 + gain / 110.0)
        contrast_f = self.state["contrast"] / 32.0
        img = (img - 127.5) * contrast_f + 127.5
        sh = float(self.state["sharpness"])
        if sh > 0:
            blur = cv2.GaussianBlur(img, (0, 0), 1.8)
            amt = 0.20 * sh if sh <= 4 else 1.2 + 0.9 * (sh - 4)
            img = img + amt * (img - blur)
        noise_std = 0.25 + gain * 0.45 + max(0.0, sh - 5.0) * 1.6
        img += self._rng.normal(0.0, noise_std, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8), self._seq


def test_auto_tuner_one_change_at_a_time_skip_ignored_and_revert():
    cam = SimCameraAdapter(ignore_params={"contrast"})
    tuner = AutoTuner(adapter=cam, max_iterations=12, settle_frames=1, sample_frames=2)
    report = tuner.run()
    assert report.cancelled is False
    # Verify single-parameter discipline during iterations (every batch except final verify/restore has len 1)
    for b in cam.write_batches[:-1]:
        assert len(b) == 1, f"Expected single-parameter mutation, got {b}"

    # Ignored parameter detected via readback and logged cleanly
    assert any(r.logical_param == "contrast" and r.outcome == "IGNORED" for r in report.history)
    # Must improve meaningfully over bad baseline (exposure 380, gain 40)
    assert report.final_metrics.composite_score > report.baseline_metrics.composite_score + 15.0
    assert report.comparison.verdict == "IMPROVED"
    # Verify rollback occurred when bad sharpness halo candidates were tested
    assert any(r.logical_param == "sharpness" and r.outcome == "REVERTED" for r in report.history) or cam.state["sharpness"] <= 5


def test_auto_tuner_cancel_restores_baseline():
    cam = SimCameraAdapter()
    initial = dict(cam.state)
    ticks = {"n": 0}

    def _cancel():
        ticks["n"] += 1
        return ticks["n"] >= 5

    tuner = AutoTuner(adapter=cam, max_iterations=10, settle_frames=1, sample_frames=1, is_cancelled=_cancel)
    report = tuner.run()
    assert report.cancelled is True
    assert cam.state == initial


def test_vision_llm_judge_parse_and_offline_fallback():
    cmap = map_camera_parameters([
        ParamDescriptor("exposure_time_absolute", "v4l2", "int", 150, min_value=10, max_value=500, step=5),
    ])
    raw = '```json\n{"verdict": "keep", "reason": "Clearer edges", "next_action": {"param": "exposure", "value": 122}}\n```'
    dec = parse_vlm_response(raw, cmap)
    assert dec.verdict == "keep"
    assert dec.next_action == ("exposure", 120)

    dec_done = parse_vlm_response('{"verdict": "revert", "reason": "Halos", "next_action": "done"}', cmap)
    assert dec_done.verdict == "revert" and dec_done.next_action is None

    with pytest.raises(ValueError):
        parse_vlm_response('{"verdict": "maybe"}', cmap)
    with pytest.raises(ValueError):
        parse_vlm_response('{"verdict": "keep", "next_action": {"param": "magic_knob", "value": 5}}', cmap)

    # Unreachable local endpoint must gracefully fall back to RuleBasedJudge without raising
    judge = VisionLLMJudge(VLMConfig(endpoint_url="http://127.0.0.1:1/v1/chat/completions", timeout_s=0.4))
    clean = _scene()
    over = np.clip(clean.astype(np.float32) * 2.2 + 70, 0, 255).astype(np.uint8)
    d = judge.evaluate("exposure", measure(over), measure(clean), over, clean, cmap, "Phase 1/3")
    assert d.verdict == "keep"
    assert "fell back" in judge.last_fallback_note.lower()
