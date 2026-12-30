"""Unit tests for closed-loop multi-stage AutoImageOptimizer with deterministic mock cameras."""

import cv2
import numpy as np

from camera_calib_gui.auto_optimizer import AutoImageOptimizer
from camera_calib_gui.image_quality import OptimizationProfile
from camera_calib_gui.models import ParamDescriptor, VerificationRow, VerificationStatus


def _base_scene(w: int = 320, h: int = 240) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 75.0 + 85.0 * (xx / w) * 0.65 + 75.0 * (yy / h) * 0.35
    img = np.stack([bg, bg, bg], axis=-1).astype(np.uint8)
    for gy in range(4):
        for gx in range(4):
            cx = int((gx + 0.5) * w / 4)
            cy = int((gy + 0.5) * h / 4)
            for r in range(3):
                for c in range(3):
                    tone = 225 if (r + c) % 2 == 0 else 25
                    cv2.rectangle(img, (cx - 12 + c * 8, cy - 12 + r * 8), (cx - 4 + c * 8, cy - 4 + r * 8), (tone, tone, tone), -1)
    return img


class MockCameraAdapter:
    """Physically plausible mock camera responding to exposure, gain, focus, gamma, sharpness."""

    def __init__(self, has_focus: bool = True, start_bad: bool = True):
        self._scene = _base_scene()
        self._seq = 0
        self._rng = np.random.default_rng(123)
        self.has_focus = has_focus
        self.write_log = []
        self.state = {
            "auto_exposure": 3 if start_bad else 1,
            "exposure_time_absolute": 420 if start_bad else 120,
            "gain": 45 if start_bad else 0,
            "gamma": 85 if start_bad else 120,
            "sharpness": 9 if start_bad else 2,
        }
        if has_focus:
            self.state["focus_auto"] = True
            self.state["focus_absolute"] = 20 if start_bad else 155

        self._descs = [
            ParamDescriptor("auto_exposure", "v4l2", "enum", self.state["auto_exposure"], default_value=3,
                            choices={1: "Manual Mode", 3: "Aperture Priority Mode"}),
            ParamDescriptor("exposure_time_absolute", "v4l2", "int", self.state["exposure_time_absolute"],
                            default_value=157, min_value=10, max_value=500, step=5),
            ParamDescriptor("gain", "v4l2", "int", self.state["gain"], default_value=0, min_value=0, max_value=80, step=5),
            ParamDescriptor("gamma", "v4l2", "int", self.state["gamma"], default_value=100, min_value=70, max_value=190, step=10),
            ParamDescriptor("sharpness", "v4l2", "int", self.state["sharpness"], default_value=2, min_value=0, max_value=10, step=1),
        ]
        if has_focus:
            self._descs.extend([
                ParamDescriptor("focus_auto", "v4l2", "bool", True, default_value=True),
                ParamDescriptor("focus_absolute", "v4l2", "int", self.state["focus_absolute"],
                                default_value=150, min_value=0, max_value=250, step=5),
            ])

    def list_params(self):
        # Keep descriptor current values synced with live state
        out = []
        for d in self._descs:
            d.current_value = self.state[d.name]
            out.append(d)
        return out

    def apply_params(self, ros_changes, v4l2_changes):
        rows = []
        for k, v in {**ros_changes, **v4l2_changes}.items():
            self.write_log.append((k, v))
            self.state[k] = v
            rows.append(VerificationRow("v4l2", k, v, v, VerificationStatus.VERIFIED, "Mock match"))
        return rows, []

    def get_current_snapshot(self):
        return {}, dict(self.state)

    def get_latest_frame(self):
        self._seq += 1
        img = self._scene.astype(np.float32)

        # Exposure response: optimal near 115
        exp_factor = self.state["exposure_time_absolute"] / 115.0
        img *= exp_factor

        # Gain adds brightness + sensor noise
        gain = float(self.state["gain"])
        img *= (1.0 + gain / 90.0)

        # Gamma curve: neutral around 120
        gamma_exp = 120.0 / max(40.0, float(self.state["gamma"]))
        img = np.power(np.clip(img / 255.0, 0.0, 1.0), gamma_exp) * 255.0

        # Focus blur: crispest at focus=155
        if self.has_focus:
            f_err = abs(float(self.state["focus_absolute"]) - 155.0)
            if f_err > 12.0:
                sigma = min(5.5, f_err / 32.0)
                img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)

        # Sharpness: mild (1..3) boosts crispness cleanly; >5 adds aggressive halo ringing
        sh = float(self.state["sharpness"])
        if sh > 0:
            blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.8)
            amount = 0.25 * sh if sh <= 4 else 1.0 + 0.8 * (sh - 4)
            img = img + amount * (img - blur)

        # Noise grows with gain and excessive sharpness
        noise_std = 0.3 + gain * 0.45 + max(0.0, sh - 5.0) * 1.4
        img += self._rng.normal(0.0, noise_std, img.shape).astype(np.float32)

        return np.clip(img, 0, 255).astype(np.uint8), self._seq


def test_optimizer_converges_and_respects_dependency_order():
    mock = MockCameraAdapter(has_focus=True, start_bad=True)
    opt = AutoImageOptimizer(
        adapter=mock,
        profile=OptimizationProfile.MAX_DETAIL,
        settle_frames=1,
        sample_frames=2,
    )
    res = opt.run()
    assert res.cancelled is False
    # Must disable auto_exposure before setting manual exposure
    ae_idx = next(i for i, (k, v) in enumerate(mock.write_log) if k == "auto_exposure" and v == 1)
    exp_idx = next(i for i, (k, _) in enumerate(mock.write_log) if k == "exposure_time_absolute")
    assert ae_idx < exp_idx

    # Score dramatically improves over bad baseline (overexposed, noisy, defocused, haloed)
    assert res.optimized_report.overall_score > res.baseline_report.overall_score + 20.0
    # Converges near optimal focus, low gain, sane exposure, and avoids extreme halo sharpness
    assert abs(mock.state["focus_absolute"] - 155) <= 25
    assert mock.state["gain"] <= 15
    assert mock.state["sharpness"] <= 5
    assert 60 <= mock.state["exposure_time_absolute"] <= 185


def test_optimizer_fixed_focus_skips_stage2_cleanly():
    mock = MockCameraAdapter(has_focus=False, start_bad=True)
    opt = AutoImageOptimizer(adapter=mock, profile=OptimizationProfile.CALIBRATION_BOARD, settle_frames=1, sample_frames=2)
    res = opt.run()
    assert any("Fixed-focus optics" in n for n in res.notes)
    assert res.optimized_report.overall_score > res.baseline_report.overall_score + 15.0


def test_optimizer_cancel_restores_baseline():
    mock = MockCameraAdapter(has_focus=True, start_bad=True)
    baseline_before = dict(mock.state)
    calls = {"n": 0}

    def _cancel_after_few():
        calls["n"] += 1
        return calls["n"] >= 6

    opt = AutoImageOptimizer(
        adapter=mock,
        profile=OptimizationProfile.MAX_DETAIL,
        settle_frames=1,
        sample_frames=1,
        is_cancelled=_cancel_after_few,
    )
    res = opt.run()
    assert res.cancelled is True
    assert mock.state["auto_exposure"] == baseline_before["auto_exposure"]
    assert mock.state["exposure_time_absolute"] == baseline_before["exposure_time_absolute"]
