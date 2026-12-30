"""Quantitative, hardware-agnostic image quality scoring for closed-loop camera auto-optimization.

Evaluates visual information (Shannon entropy), dynamic range & clipping, noise-guarded
true edge crispness (Tenengrad + Laplacian), 4x4 spatial feature richness (FAST),
flat-patch sensor noise (Immerkaer), artificial over-sharpening halos, and motion-blur risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class OptimizationProfile(str, Enum):
    MAX_DETAIL = "max_detail"
    SLAM_FEATURES = "slam_features"
    CALIBRATION_BOARD = "calibration_board"


@dataclass(frozen=True)
class ProfileWeights:
    name: str
    description: str
    w_entropy: float
    w_dynamic_range: float
    w_edges: float
    w_features: float
    clip_high_penalty: float
    clip_low_penalty: float
    noise_penalty: float
    halo_penalty: float
    motion_blur_penalty: float
    max_exposure_frac: float  # Preferred upper bound as fraction of driver exposure range / blur cap


PROFILES: Dict[OptimizationProfile, ProfileWeights] = {
    OptimizationProfile.MAX_DETAIL: ProfileWeights(
        name="Max Detail & Distance",
        description="Balanced exposure, tone, and clean edges maximizing distant clarity and visual information.",
        w_entropy=0.28,
        w_dynamic_range=0.22,
        w_edges=0.28,
        w_features=0.22,
        clip_high_penalty=2.2,
        clip_low_penalty=1.4,
        noise_penalty=1.4,
        halo_penalty=1.6,
        motion_blur_penalty=0.20,
        max_exposure_frac=0.55,
    ),
    OptimizationProfile.SLAM_FEATURES: ProfileWeights(
        name="SLAM / Feature Tracking",
        description="Strict motion-blur cap; maximizes uniform 4x4 feature spread with minimal sensor noise.",
        w_entropy=0.20,
        w_dynamic_range=0.18,
        w_edges=0.24,
        w_features=0.38,
        clip_high_penalty=1.8,
        clip_low_penalty=1.3,
        noise_penalty=1.8,
        halo_penalty=1.3,
        motion_blur_penalty=0.45,
        max_exposure_frac=0.30,
    ),
    OptimizationProfile.CALIBRATION_BOARD: ProfileWeights(
        name="Calibration Board",
        description="Prevents specular glare/clipping and maximizes crisp checkerboard/ChArUco corner contrast.",
        w_entropy=0.24,
        w_dynamic_range=0.26,
        w_edges=0.34,
        w_features=0.16,
        clip_high_penalty=3.0,
        clip_low_penalty=1.8,
        noise_penalty=1.5,
        halo_penalty=1.8,
        motion_blur_penalty=0.28,
        max_exposure_frac=0.45,
    ),
}


@dataclass
class ImageQualityReport:
    overall_score: float                # Q in [0, 100]
    entropy_norm: float                 # [0, 1]
    entropy_bits: float                 # [0, 8]
    dynamic_range_norm: float           # [0, 1]
    dynamic_range_px: float             # p98 - p2
    clip_high_pct: float                # % pixels > 250
    clip_low_pct: float                 # % pixels < 5
    tenengrad: float                    # raw mean gradient energy
    laplacian_var: float                # raw variance of Laplacian
    edge_crispness: float               # noise/halo-guarded [0, 1]
    feature_count: int
    grid_coverage: float                # occupied 4x4 cells / 16
    feature_score: float                # [0, 1]
    noise_sigma: float                  # Immerkaer flat-patch noise estimate
    noise_penalty: float                # [0, 1]
    halo_ratio: float                   # overshoot/ringing indicator [0, 1]
    halo_penalty: float                 # [0, 1]
    motion_blur_risk: float             # [0, 1]
    roi_used: bool = False
    mean_luma: float = 0.0
    sub_scores: Dict[str, float] = field(default_factory=dict)


def _shannon_entropy(gray: np.ndarray) -> Tuple[float, float]:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0, 0.0
    probs = hist[hist > 0] / total
    bits = float(-np.sum(probs * np.log2(probs)))
    return bits, float(np.clip(bits / 8.0, 0.0, 1.0))


def _estimate_noise_immerkaer(gray_f: np.ndarray, grad_mag: np.ndarray) -> float:
    """Fast Immerkaer (1996) noise std-dev estimate masked to low-gradient smooth regions."""
    h, w = gray_f.shape[:2]
    if h < 8 or w < 8:
        return 0.0
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)
    resp = np.abs(cv2.filter2D(gray_f, cv2.CV_32F, kernel))
    # Crop 2-pixel border to avoid padding artifacts
    resp_c = resp[2:-2, 2:-2]
    grad_c = grad_mag[2:-2, 2:-2]

    # Focus on smoother regions so rich real scene textures aren't mistaken for noise
    p60 = float(np.percentile(grad_c, 60))
    smooth_mask = grad_c <= max(p60, 12.0)
    if int(np.count_nonzero(smooth_mask)) < max(64, int(0.08 * grad_c.size)):
        # If image is entirely high-frequency texture, fall back to lowest 25% gradients
        p25 = float(np.percentile(grad_c, 25))
        smooth_mask = grad_c <= p25

    mean_abs = float(np.mean(resp_c[smooth_mask])) if np.any(smooth_mask) else float(np.mean(resp_c))
    sigma = mean_abs * math.sqrt(0.5 * math.pi) / 6.0
    return float(max(0.0, sigma))


def _detect_halo_ringing(gray_f: np.ndarray, grad_mag: np.ndarray) -> float:
    """Detect artificial bright/dark overshoot halos around strong edges (over-sharpening).

    Compares pixels in a 2–3 px collar around strong edges against the local min/max
    envelope of a gently smoothed reference image. Natural sharp step edges stay inside
    the local neighborhood envelope; unsharp-mask halos overshoot past it.
    """
    if gray_f.shape[0] < 16 or gray_f.shape[1] < 16:
        return 0.0
    strong_thr = max(float(np.percentile(grad_mag, 92)), 45.0)
    strong_edges = (grad_mag >= strong_thr).astype(np.uint8)
    if int(np.count_nonzero(strong_edges)) < 20:
        return 0.0

    # Collar = pixels within 2–3 px of a strong edge (including boundary flanks where halos peak)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    collar = cv2.dilate(strong_edges, k_dil, iterations=1) > 0

    # Reference smoothed image suppresses 1-2 px ringing spikes while preserving true step transitions
    smooth = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=1.6)
    k_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    local_max = cv2.dilate(smooth, k_env)
    local_min = cv2.erode(smooth, k_env)

    # True overshoot beyond smooth neighborhood envelope (tolerance = 5 grey levels)
    tol = 5.0
    over_hi = np.maximum(0.0, gray_f - (local_max + tol))
    over_lo = np.maximum(0.0, (local_min - tol) - gray_f)
    overshoot = over_hi + over_lo

    collar_ov = overshoot[collar]
    if collar_ov.size == 0:
        return 0.0
    frac_overshoot = float(np.count_nonzero(collar_ov > 3.0)) / float(collar_ov.size)
    mean_overshoot = float(np.mean(collar_ov)) / 22.0
    return float(np.clip(0.55 * frac_overshoot + 0.45 * mean_overshoot, 0.0, 1.0))


def _feature_spread_score(gray: np.ndarray, roi_norm: Optional[Tuple[float, float, float, float]] = None) -> Tuple[int, float, float]:
    """Fast 4x4 grid-distributed keypoint detector rewarding spread + strength."""
    # Mild blur damps single-pixel sensor noise without erasing true corners
    denoised = cv2.GaussianBlur(gray, (3, 3), 0.65)
    detector = cv2.FastFeatureDetector_create(threshold=22, nonmaxSuppression=True)
    kps = detector.detect(denoised, None)
    strong = [kp for kp in kps if kp.response >= 26.0]
    count = len(strong)
    if count == 0:
        return 0, 0.0, 0.0

    h, w = gray.shape[:2]
    occupied = np.zeros((4, 4), dtype=np.int32)
    roi_hits = 0
    for kp in strong:
        gx = min(3, max(0, int((kp.pt[0] / max(1.0, float(w))) * 4.0)))
        gy = min(3, max(0, int((kp.pt[1] / max(1.0, float(h))) * 4.0)))
        occupied[gy, gx] += 1
        if roi_norm is not None:
            nx, ny = kp.pt[0] / max(1.0, float(w)), kp.pt[1] / max(1.0, float(h))
            if roi_norm[0] <= nx <= roi_norm[2] and roi_norm[1] <= ny <= roi_norm[3]:
                roi_hits += 1

    grid_cov = float(np.count_nonzero(occupied > 0)) / 16.0
    # Smooth saturation target ~180 strong keypoints at VGA-ish scale
    density = float(1.0 - math.exp(-count / 120.0))
    spread = 0.55 * grid_cov + 0.45 * density
    if roi_norm is not None:
        roi_density = float(1.0 - math.exp(-roi_hits / 45.0))
        spread = 0.60 * spread + 0.40 * roi_density
    return count, grid_cov, float(np.clip(spread, 0.0, 1.0))


def _clamp_roi(roi_px: Optional[Tuple[int, int, int, int]], w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    if roi_px is None or w < 16 or h < 16:
        return None
    x1, y1, x2, y2 = roi_px
    x1, x2 = max(0, min(w - 1, int(x1))), max(0, min(w, int(x2)))
    y1, y2 = max(0, min(h - 1, int(y1))), max(0, min(h, int(y2)))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return None
    return (x1, y1, x2, y2)


def evaluate_image_quality(
    bgr_img: np.ndarray,
    profile: OptimizationProfile = OptimizationProfile.MAX_DETAIL,
    priority_roi_px: Optional[Tuple[int, int, int, int]] = None,
    exposure_norm: Optional[float] = None,
) -> ImageQualityReport:
    """Compute normalized composite score Q in [0, 100] and transparent sub-metrics."""
    if bgr_img is None or bgr_img.size == 0:
        return ImageQualityReport(
            overall_score=0.0, entropy_norm=0.0, entropy_bits=0.0, dynamic_range_norm=0.0,
            dynamic_range_px=0.0, clip_high_pct=0.0, clip_low_pct=0.0, tenengrad=0.0,
            laplacian_var=0.0, edge_crispness=0.0, feature_count=0, grid_coverage=0.0,
            feature_score=0.0, noise_sigma=0.0, noise_penalty=0.0, halo_ratio=0.0,
            halo_penalty=0.0, motion_blur_risk=0.0,
        )

    weights = PROFILES[profile]
    gray_full = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY) if bgr_img.ndim == 3 else bgr_img
    fh, fw = gray_full.shape[:2]
    roi = _clamp_roi(priority_roi_px, fw, fh)

    # Downsample large frames gently for responsive closed-loop scoring (~10–25ms)
    scale = 1.0
    if fw > 960:
        scale = 960.0 / float(fw)
        gray = cv2.resize(gray_full, (960, max(16, int(round(fh * scale)))), interpolation=cv2.INTER_AREA)
    else:
        gray = gray_full
    gh, gw = gray.shape[:2]
    gray_f = gray.astype(np.float32)

    roi_scaled: Optional[Tuple[int, int, int, int]] = None
    roi_norm: Optional[Tuple[float, float, float, float]] = None
    if roi is not None:
        rx1, ry1, rx2, ry2 = [int(round(v * scale)) for v in roi]
        roi_scaled = _clamp_roi((rx1, ry1, rx2, ry2), gw, gh)
        if roi_scaled is not None:
            roi_norm = (
                roi_scaled[0] / float(gw),
                roi_scaled[1] / float(gh),
                roi_scaled[2] / float(gw),
                roi_scaled[3] / float(gh),
            )

    # 1. Entropy (global + optional ROI blend)
    ent_bits_g, ent_norm_g = _shannon_entropy(gray)
    if roi_scaled is not None:
        r_crop = gray[roi_scaled[1]:roi_scaled[3], roi_scaled[0]:roi_scaled[2]]
        ent_bits_r, ent_norm_r = _shannon_entropy(r_crop)
        ent_bits = 0.55 * ent_bits_g + 0.45 * ent_bits_r
        ent_norm = 0.55 * ent_norm_g + 0.45 * ent_norm_r
    else:
        ent_bits, ent_norm = ent_bits_g, ent_norm_g

    # 2. Dynamic range & clipping
    p2, p98 = np.percentile(gray, [2, 98])
    dr_px = float(max(0.0, p98 - p2))
    dr_norm = float(np.clip(dr_px / 220.0, 0.0, 1.0))
    total_px = float(gray.size) or 1.0
    clip_high_pct = float(np.count_nonzero(gray > 250)) * 100.0 / total_px
    clip_low_pct = float(np.count_nonzero(gray < 5)) * 100.0 / total_px
    mean_luma = float(np.mean(gray))

    # 3. Gradients, noise floor & halo detector
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    grad_mag = np.sqrt(grad_sq)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)

    noise_sigma = _estimate_noise_immerkaer(gray_f, grad_mag)
    halo_ratio = _detect_halo_ringing(gray_f, grad_mag)

    # Penalize noise > 2.5 grey levels sharply; tiny sensor noise <= 1.5 is negligible
    noise_pen = float(np.clip((noise_sigma - 1.5) / 14.0, 0.0, 1.0))
    # Penalize artificial edge overshoot > 0.06
    halo_pen = float(np.clip((halo_ratio - 0.05) / 0.35, 0.0, 1.0))

    # 4. Edge crispness (ROI weighted heavily if user selected distant area)
    def _edge_stats(sq: np.ndarray, l_arr: np.ndarray) -> Tuple[float, float, float]:
        ten = float(np.mean(sq))
        lvar = float(np.var(l_arr))
        # Guard against noise inflating Laplacian & Tenengrad
        noise_var_est = noise_sigma * noise_sigma
        clean_lvar = max(0.0, lvar - 8.0 * noise_var_est)
        clean_ten = max(0.0, ten - 20.0 * noise_var_est)
        t_norm = float(1.0 - math.exp(-clean_ten / 4500.0))
        l_norm = float(1.0 - math.exp(-clean_lvar / 700.0))
        raw_crisp = 0.62 * t_norm + 0.38 * l_norm
        # Attenuate fake over-sharpening halos
        return ten, lvar, float(np.clip(raw_crisp * (1.0 - 0.55 * halo_pen), 0.0, 1.0))

    ten_g, lvar_g, crisp_g = _edge_stats(grad_sq, lap)
    if roi_scaled is not None:
        x1, y1, x2, y2 = roi_scaled
        ten_r, lvar_r, crisp_r = _edge_stats(grad_sq[y1:y2, x1:x2], lap[y1:y2, x1:x2])
        ten_out = 0.35 * ten_g + 0.65 * ten_r
        lvar_out = 0.35 * lvar_g + 0.65 * lvar_r
        crisp = 0.35 * crisp_g + 0.65 * crisp_r
    else:
        ten_out, lvar_out, crisp = ten_g, lvar_g, crisp_g

    # 5. Feature richness & 4x4 spatial spread
    feat_count, grid_cov, feat_score = _feature_spread_score(gray, roi_norm)

    # 6. Motion-blur risk (optional normalized manual exposure [0..1])
    motion_risk = 0.0
    if exposure_norm is not None:
        exp_f = float(np.clip(exposure_norm, 0.0, 1.0))
        if exp_f > weights.max_exposure_frac:
            motion_risk = float(np.clip((exp_f - weights.max_exposure_frac) / max(0.05, 1.0 - weights.max_exposure_frac), 0.0, 1.0))

    # Clipping penalties (smooth ramp starting gently > 0.5% and harsh > 5%)
    hi_pen = float(np.clip(max(0.0, clip_high_pct - 0.5) / 14.0, 0.0, 1.0))
    lo_pen = float(np.clip(max(0.0, clip_low_pct - 1.5) / 20.0, 0.0, 1.0))

    # Positive base score in [0, 1]
    base = (
        weights.w_entropy * ent_norm
        + weights.w_dynamic_range * dr_norm
        + weights.w_edges * crisp
        + weights.w_features * feat_score
    )

    # Mild penalty deduction scaled cleanly so great images score 75–92+ and degraded images drop clearly
    penalty = (
        weights.clip_high_penalty * 0.22 * hi_pen
        + weights.clip_low_penalty * 0.16 * lo_pen
        + weights.noise_penalty * 0.28 * noise_pen
        + weights.halo_penalty * 0.28 * halo_pen
        + weights.motion_blur_penalty * 0.25 * motion_risk
    )
    score_100 = float(np.clip((base - penalty) * 100.0, 0.0, 100.0))

    return ImageQualityReport(
        overall_score=round(score_100, 2),
        entropy_norm=round(ent_norm, 4),
        entropy_bits=round(ent_bits, 3),
        dynamic_range_norm=round(dr_norm, 4),
        dynamic_range_px=round(dr_px, 1),
        clip_high_pct=round(clip_high_pct, 2),
        clip_low_pct=round(clip_low_pct, 2),
        tenengrad=round(ten_out, 1),
        laplacian_var=round(lvar_out, 1),
        edge_crispness=round(crisp, 4),
        feature_count=int(feat_count),
        grid_coverage=round(grid_cov, 4),
        feature_score=round(feat_score, 4),
        noise_sigma=round(noise_sigma, 3),
        noise_penalty=round(noise_pen, 4),
        halo_ratio=round(halo_ratio, 4),
        halo_penalty=round(halo_pen, 4),
        motion_blur_risk=round(motion_risk, 4),
        roi_used=(roi_scaled is not None),
        mean_luma=round(mean_luma, 1),
        sub_scores={
            "entropy": round(ent_norm * 100.0, 1),
            "dynamic_range": round(dr_norm * 100.0, 1),
            "edges": round(crisp * 100.0, 1),
            "features": round(feat_score * 100.0, 1),
            "noise_pen": round(noise_pen * 100.0, 1),
            "halo_pen": round(halo_pen * 100.0, 1),
        },
    )


def average_quality_reports(reports: list[ImageQualityReport]) -> ImageQualityReport:
    """Average metrics across multiple freshly settled frames."""
    if not reports:
        return evaluate_image_quality(np.zeros((16, 16, 3), dtype=np.uint8))
    if len(reports) == 1:
        return reports[0]
    n = float(len(reports))
    avg = lambda attr: sum(getattr(r, attr) for r in reports) / n
    return ImageQualityReport(
        overall_score=round(avg("overall_score"), 2),
        entropy_norm=round(avg("entropy_norm"), 4),
        entropy_bits=round(avg("entropy_bits"), 3),
        dynamic_range_norm=round(avg("dynamic_range_norm"), 4),
        dynamic_range_px=round(avg("dynamic_range_px"), 1),
        clip_high_pct=round(avg("clip_high_pct"), 2),
        clip_low_pct=round(avg("clip_low_pct"), 2),
        tenengrad=round(avg("tenengrad"), 1),
        laplacian_var=round(avg("laplacian_var"), 1),
        edge_crispness=round(avg("edge_crispness"), 4),
        feature_count=int(round(avg("feature_count"))),
        grid_coverage=round(avg("grid_coverage"), 4),
        feature_score=round(avg("feature_score"), 4),
        noise_sigma=round(avg("noise_sigma"), 3),
        noise_penalty=round(avg("noise_penalty"), 4),
        halo_ratio=round(avg("halo_ratio"), 4),
        halo_penalty=round(avg("halo_penalty"), 4),
        motion_blur_risk=round(avg("motion_blur_risk"), 4),
        roi_used=any(r.roi_used for r in reports),
        mean_luma=round(avg("mean_luma"), 1),
    )
