"""Unit tests for agent-cam-mcp parity measure(), anti-artifact guards, and compare_to_baseline()."""

import cv2
import numpy as np

from camera_calib_gui.image_metrics import compare_to_baseline, measure


def _clean_scene(w: int = 640, h: int = 480) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 72.0 + 88.0 * (xx / w) * 0.6 + 85.0 * (yy / h) * 0.4
    img = np.stack([base, base, base], axis=-1).astype(np.uint8)
    for gy in range(4):
        for gx in range(4):
            cx = int((gx + 0.5) * w / 4)
            cy = int((gy + 0.5) * h / 4)
            for r in range(3):
                for c in range(3):
                    tone = 222 if (r + c) % 2 == 0 else 28
                    cv2.rectangle(img, (cx - 18 + c * 12, cy - 18 + r * 12), (cx - 6 + c * 12, cy - 6 + r * 12), (tone, tone, tone), -1)
    cv2.line(img, (20, 440), (620, 40), (210, 210, 210), 2)
    return img


def test_measure_penalizes_all_degradations():
    clean = _clean_scene()
    blur = cv2.GaussianBlur(clean, (15, 15), 4.5)
    over = np.clip(clean.astype(np.float32) * 2.2 + 80.0, 0, 255).astype(np.uint8)
    dark = np.clip(clean.astype(np.float32) * 0.08 - 6.0, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(11)
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 24.0, clean.shape), 0, 255).astype(np.uint8)
    f = clean.astype(np.float32)
    halo = np.clip(f + 3.4 * (f - cv2.GaussianBlur(f, (0, 0), 2.4)), 0, 255).astype(np.uint8)
    cast = clean.copy()
    cast[:, :, 0] = np.clip(cast[:, :, 0].astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    cast[:, :, 2] = np.clip(cast[:, :, 2].astype(np.float32) * 1.35 + 25.0, 0, 255).astype(np.uint8)

    mc = measure(clean)
    mb = measure(blur)
    mo = measure(over)
    md = measure(dark)
    mn = measure(noisy)
    mh = measure(halo)
    mt = measure(cast)

    assert mc.lit_pixel_pct > 95.0
    assert mc.composite_score > mb.composite_score + 10.0
    assert mc.composite_score > mo.composite_score + 15.0
    assert mc.composite_score > md.composite_score + 15.0
    assert mc.composite_score > mn.composite_score + 10.0
    assert mc.composite_score > mh.composite_score + 10.0
    assert mc.composite_score > mt.composite_score

    assert mo.highlight_clip_pct > 25.0
    assert md.shadow_clip_pct > 20.0
    assert mb.sharpness < mc.sharpness * 0.25
    assert mn.noise_estimate > mc.noise_estimate + 10.0
    assert mh.halo_ringing_score > mc.halo_ringing_score + 0.12
    assert mt.color_cast > mc.color_cast + 15.0


def test_compare_to_baseline_verdict_and_roi():
    clean = _clean_scene()
    over = np.clip(clean.astype(np.float32) * 2.1 + 70.0, 0, 255).astype(np.uint8)
    cmp_up = compare_to_baseline(measure(over), measure(clean))
    assert cmp_up.verdict == "IMPROVED"
    assert cmp_up.score_delta > 15.0
    assert any("Highlight clipping reduced" in r for r in cmp_up.reasons)

    cmp_dn = compare_to_baseline(measure(clean), measure(over))
    assert cmp_dn.verdict == "DEGRADED"
    assert cmp_dn.score_delta < -15.0

    # ROI sharpness weighting
    half_blur = clean.copy()
    half_blur[:, 320:] = cv2.GaussianBlur(clean[:, 320:], (17, 17), 5.0)
    assert measure(half_blur, roi=(0, 0, 310, 480)).sharpness > measure(half_blur, roi=(330, 0, 640, 480)).sharpness * 2.0
