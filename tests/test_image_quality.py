"""Unit tests verifying quantitative image quality metrics, anti-noise & anti-halo guards, and profiles."""

import cv2
import numpy as np

from camera_calib_gui.image_quality import (
    OptimizationProfile,
    average_quality_reports,
    evaluate_image_quality,
)


def _make_clean_scene(w: int = 640, h: int = 480) -> np.ndarray:
    """Create a synthetic high-detail, balanced-exposure scene across a 4x4 grid."""
    # Smooth gradient background (rich entropy + smooth patches for noise floor estimation)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 70.0 + 95.0 * (xx / w) * 0.6 + 90.0 * (yy / h) * 0.4
    img = np.stack([base * 0.95, base, base * 1.03], axis=-1)
    img = np.clip(img, 20, 220).astype(np.uint8)

    # Crisp geometric structures & corner features spread across all 16 cells
    rng = np.random.default_rng(42)
    for gy in range(4):
        for gx in range(4):
            cx = int((gx + 0.5) * w / 4)
            cy = int((gy + 0.5) * h / 4)
            # Draw sharp small 3x3 checker / building block
            size = 14 if (gx + gy) % 2 == 0 else 12
            for r in range(3):
                for c in range(3):
                    x0 = cx - (3 * size) // 2 + c * size
                    y0 = cy - (3 * size) // 2 + r * size
                    tone = 225 if (r + c) % 2 == 0 else 28
                    if rng.random() > 0.15:
                        cv2.rectangle(img, (x0, y0), (x0 + size, y0 + size), (tone, tone, tone), -1)
    # Add crisp midtone diagonal lines for rich edge spectrum
    cv2.line(img, (20, 440), (620, 60), (210, 210, 210), 2)
    cv2.rectangle(img, (18, 18), (w - 18, h - 18), (35, 35, 35), 2)
    return img


def _make_over_sharpened_halo(clean: np.ndarray) -> np.ndarray:
    """Create aggressive unsharp-mask double-edge ringing halos around crisp boundaries."""
    f = clean.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigmaX=2.4)
    halo = f + 3.2 * (f - blur)
    return np.clip(halo, 0, 255).astype(np.uint8)


def test_clean_scene_strictly_outscores_degraded_variants():
    clean = _make_clean_scene()
    blurry = cv2.GaussianBlur(clean, (15, 15), sigmaX=4.5)
    overexposed = np.clip(clean.astype(np.float32) * 2.1 + 70.0, 0, 255).astype(np.uint8)
    underexposed = np.clip(clean.astype(np.float32) * 0.08 - 6.0, 0, 255).astype(np.uint8)
    rng = np.random.default_rng(7)
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, 24.0, clean.shape), 0, 255).astype(np.uint8)
    halo = _make_over_sharpened_halo(clean)

    q_clean = evaluate_image_quality(clean, OptimizationProfile.MAX_DETAIL)
    q_blur = evaluate_image_quality(blurry, OptimizationProfile.MAX_DETAIL)
    q_over = evaluate_image_quality(overexposed, OptimizationProfile.MAX_DETAIL)
    q_dark = evaluate_image_quality(underexposed, OptimizationProfile.MAX_DETAIL)
    q_noisy = evaluate_image_quality(noisy, OptimizationProfile.MAX_DETAIL)
    q_halo = evaluate_image_quality(halo, OptimizationProfile.MAX_DETAIL)

    assert q_clean.overall_score > q_blur.overall_score + 10.0
    assert q_clean.overall_score > q_over.overall_score + 15.0
    assert q_clean.overall_score > q_dark.overall_score + 10.0
    assert q_clean.overall_score > q_noisy.overall_score + 8.0
    assert q_clean.overall_score > q_halo.overall_score + 8.0

    # Verify individual guards genuinely fired
    assert q_over.clip_high_pct > 25.0
    assert q_dark.clip_low_pct > 10.0
    assert q_noisy.noise_sigma > q_clean.noise_sigma + 10.0
    assert q_halo.halo_ratio > q_clean.halo_ratio + 0.10


def test_priority_roi_and_motion_blur_profiles():
    clean = _make_clean_scene()
    # Blur ONLY the right half
    half_blur = clean.copy()
    half_blur[:, 320:] = cv2.GaussianBlur(clean[:, 320:], (17, 17), 5.0)

    q_left_roi = evaluate_image_quality(half_blur, priority_roi_px=(0, 0, 310, 480))
    q_right_roi = evaluate_image_quality(half_blur, priority_roi_px=(330, 0, 640, 480))
    assert q_left_roi.roi_used and q_right_roi.roi_used
    assert q_left_roi.edge_crispness > q_right_roi.edge_crispness + 0.20

    # High exposure hurts SLAM profile more than MAX_DETAIL
    q_detail = evaluate_image_quality(clean, OptimizationProfile.MAX_DETAIL, exposure_norm=0.75)
    q_slam = evaluate_image_quality(clean, OptimizationProfile.SLAM_FEATURES, exposure_norm=0.75)
    assert q_slam.motion_blur_risk > q_detail.motion_blur_risk

    avg = average_quality_reports([q_left_roi, q_right_roi])
    assert 0.0 <= avg.overall_score <= 100.0
