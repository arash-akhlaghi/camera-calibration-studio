"""Deterministic image measurement & perceptual anti-artifact guards (agent-cam-mcp parity).

Exposes:
- `measure(frame, roi=None) -> ImageMetrics`
- `average_metrics(items) -> ImageMetrics`
- `compare_to_baseline(baseline, current) -> BaselineComparison`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .image_quality import _detect_halo_ringing, _estimate_noise_immerkaer


@dataclass
class ImageMetrics:
    # Core 5 metrics (matching agent-cam-mcp)
    mean_brightness: float          # 0..255 luminance mean
    contrast: float                 # luminance std-dev (0..128)
    dynamic_range_px: float         # p98 - p2 (0..255)
    sharpness: float                # variance of Laplacian
    tenengrad: float                # Sobel gradient mean energy
    edge_density: float             # fraction of Canny edge pixels (0..1)
    lit_pixel_pct: float            # % pixels with 15 <= Y <= 240

    # Visual sanity / anti-gaming guards
    highlight_clip_pct: float       # % pixels >= 250
    shadow_clip_pct: float          # % pixels <= 5
    noise_estimate: float           # Immerkaer high-frequency flat-patch noise sigma
    halo_ringing_score: float       # edge-collar overshoot ratio (0..1)
    color_cast: float               # CIE Lab mean (a*, b*) distance from neutral (128, 128)

    composite_score: float = 0.0    # Perceptual ranking score in [0, 100]
    roi_used: bool = False

    def to_dict(self) -> Dict[str, float]:
        return {
            "mean_brightness": self.mean_brightness,
            "contrast": self.contrast,
            "dynamic_range_px": self.dynamic_range_px,
            "sharpness": self.sharpness,
            "tenengrad": self.tenengrad,
            "edge_density": self.edge_density,
            "lit_pixel_pct": self.lit_pixel_pct,
            "highlight_clip_pct": self.highlight_clip_pct,
            "shadow_clip_pct": self.shadow_clip_pct,
            "noise_estimate": self.noise_estimate,
            "halo_ringing_score": self.halo_ringing_score,
            "color_cast": self.color_cast,
            "composite_score": self.composite_score,
        }


@dataclass
class MetricDelta:
    name: str
    baseline: float
    current: float
    delta: float
    pct_change: Optional[float]


@dataclass
class BaselineComparison:
    verdict: str                    # "IMPROVED", "DEGRADED", "NO_CHANGE"
    score_delta: float
    summary: str
    reasons: List[str] = field(default_factory=list)
    deltas: Dict[str, MetricDelta] = field(default_factory=dict)


def _clamp_roi(roi: Optional[Tuple[int, int, int, int]], w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    if roi is None or w < 16 or h < 16:
        return None
    x1, y1, x2, y2 = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return None
    return (x1, y1, x2, y2)


def compute_composite_score(m: ImageMetrics) -> float:
    """Compute perceptual quality score [0..100] resisting noise/halo/clipping gaming."""
    # Balanced brightness target window ~105..145 (smooth bell penalty outside)
    if 105.0 <= m.mean_brightness <= 145.0:
        br_score = 1.0
    else:
        dist = min(abs(m.mean_brightness - 105.0), abs(m.mean_brightness - 145.0))
        br_score = float(np.clip(1.0 - dist / 105.0, 0.0, 1.0))

    contrast_score = float(np.clip((m.contrast / 55.0) * 0.5 + (m.dynamic_range_px / 210.0) * 0.5, 0.0, 1.0))
    lit_score = float(np.clip(m.lit_pixel_pct / 96.0, 0.0, 1.0))

    # Guard sharpness/tenengrad against flat-patch noise and artificial halo ringing
    noise_var = m.noise_estimate * m.noise_estimate
    clean_ten = max(0.0, m.tenengrad - 20.0 * noise_var)
    clean_lap = max(0.0, m.sharpness - 8.0 * noise_var)
    sharp_raw = 0.58 * (1.0 - math.exp(-clean_ten / 4200.0)) + 0.42 * (1.0 - math.exp(-clean_lap / 700.0))
    halo_pen = float(np.clip((m.halo_ringing_score - 0.05) / 0.35, 0.0, 1.0))
    sharp_score = float(np.clip(sharp_raw * (1.0 - 0.60 * halo_pen), 0.0, 1.0))

    edge_score = float(np.clip(m.edge_density / 0.14, 0.0, 1.0)) * (1.0 - 0.45 * halo_pen)

    # Anti-artifact penalties
    hi_pen = float(np.clip(max(0.0, m.highlight_clip_pct - 0.5) / 14.0, 0.0, 1.0))
    lo_pen = float(np.clip(max(0.0, m.shadow_clip_pct - 1.5) / 18.0, 0.0, 1.0))
    noise_pen = float(np.clip((m.noise_estimate - 1.5) / 13.0, 0.0, 1.0))
    cast_pen = float(np.clip((m.color_cast - 6.0) / 36.0, 0.0, 1.0))

    base = (
        0.22 * br_score
        + 0.20 * lit_score
        + 0.20 * contrast_score
        + 0.26 * sharp_score
        + 0.12 * edge_score
    )
    penalty = 0.36 * hi_pen + 0.24 * lo_pen + 0.36 * noise_pen + 0.40 * halo_pen + 0.14 * cast_pen
    return round(float(np.clip((base - penalty) * 100.0, 0.0, 100.0)), 2)


def measure(
    frame: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> ImageMetrics:
    """Measure core 5 agent-cam-mcp metrics plus anti-artifact perceptual guards."""
    if frame is None or frame.size == 0:
        return ImageMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    is_color = frame.ndim == 3 and frame.shape[2] >= 3
    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if is_color else frame
    fh, fw = gray_full.shape[:2]
    clamped = _clamp_roi(roi, fw, fh)

    # Downsample very large frames gently so closed-loop evaluation stays crisp (~8–20ms)
    scale = 1.0
    if fw > 960:
        scale = 960.0 / float(fw)
        nh = max(16, int(round(fh * scale)))
        work_bgr = cv2.resize(frame, (960, nh), interpolation=cv2.INTER_AREA) if is_color else None
        gray = cv2.resize(gray_full, (960, nh), interpolation=cv2.INTER_AREA)
    else:
        work_bgr = frame if is_color else None
        gray = gray_full

    gh, gw = gray.shape[:2]
    roi_s: Optional[Tuple[int, int, int, int]] = None
    if clamped is not None:
        rx1, ry1, rx2, ry2 = [int(round(v * scale)) for v in clamped]
        roi_s = _clamp_roi((rx1, ry1, rx2, ry2), gw, gh)

    # Photometry evaluated on whole frame (exposure clipping matters globally)
    gray_f = gray.astype(np.float32)
    mean_b = float(np.mean(gray_f))
    contrast_std = float(np.std(gray_f))
    p2, p98 = np.percentile(gray, [2, 98])
    dr_px = float(max(0.0, p98 - p2))

    total_px = float(gray.size) or 1.0
    lit_pct = float(np.count_nonzero((gray >= 15) & (gray <= 240))) * 100.0 / total_px
    hi_clip = float(np.count_nonzero(gray >= 250)) * 100.0 / total_px
    lo_clip = float(np.count_nonzero(gray <= 5)) * 100.0 / total_px

    # Gradients, noise, halo
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_sq = gx * gx + gy * gy
    grad_mag = np.sqrt(grad_sq)
    lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)

    noise_est = _estimate_noise_immerkaer(gray_f, grad_mag)
    halo_score = _detect_halo_ringing(gray_f, grad_mag)

    # Canny edges computed gently on luminance
    edges = cv2.Canny(gray, 80, 180)
    edge_density_g = float(np.count_nonzero(edges)) / total_px
    lap_var_g = float(np.var(lap))
    ten_g = float(np.mean(grad_sq))

    if roi_s is not None:
        x1, y1, x2, y2 = roi_s
        roi_lap = float(np.var(lap[y1:y2, x1:x2]))
        roi_ten = float(np.mean(grad_sq[y1:y2, x1:x2]))
        roi_edges = float(np.count_nonzero(edges[y1:y2, x1:x2])) / float(max(1, (y2 - y1) * (x2 - x1)))
        sharpness = 0.30 * lap_var_g + 0.70 * roi_lap
        tenengrad = 0.30 * ten_g + 0.70 * roi_ten
        edge_density = 0.30 * edge_density_g + 0.70 * roi_edges
    else:
        sharpness = lap_var_g
        tenengrad = ten_g
        edge_density = edge_density_g

    # Color cast in CIE Lab (distance of mean a*, b* from neutral 128, 128)
    color_cast = 0.0
    if work_bgr is not None:
        lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
        # Exclude severely clipped pixels from cast calculation
        valid_mask = (gray > 20) & (gray < 235)
        if int(np.count_nonzero(valid_mask)) >= 64:
            a_mean = float(np.mean(lab[:, :, 1][valid_mask]))
            b_mean = float(np.mean(lab[:, :, 2][valid_mask]))
        else:
            a_mean = float(np.mean(lab[:, :, 1]))
            b_mean = float(np.mean(lab[:, :, 2]))
        color_cast = float(math.hypot(a_mean - 128.0, b_mean - 128.0))

    m = ImageMetrics(
        mean_brightness=round(mean_b, 2),
        contrast=round(contrast_std, 2),
        dynamic_range_px=round(dr_px, 1),
        sharpness=round(sharpness, 1),
        tenengrad=round(tenengrad, 1),
        edge_density=round(edge_density, 4),
        lit_pixel_pct=round(lit_pct, 2),
        highlight_clip_pct=round(hi_clip, 2),
        shadow_clip_pct=round(lo_clip, 2),
        noise_estimate=round(noise_est, 3),
        halo_ringing_score=round(halo_score, 4),
        color_cast=round(color_cast, 2),
        roi_used=(roi_s is not None),
    )
    m.composite_score = compute_composite_score(m)
    return m


def average_metrics(items: List[ImageMetrics]) -> ImageMetrics:
    if not items:
        return measure(np.zeros((16, 16, 3), dtype=np.uint8))
    if len(items) == 1:
        return items[0]
    n = float(len(items))
    avg = lambda attr: sum(getattr(x, attr) for x in items) / n
    m = ImageMetrics(
        mean_brightness=round(avg("mean_brightness"), 2),
        contrast=round(avg("contrast"), 2),
        dynamic_range_px=round(avg("dynamic_range_px"), 1),
        sharpness=round(avg("sharpness"), 1),
        tenengrad=round(avg("tenengrad"), 1),
        edge_density=round(avg("edge_density"), 4),
        lit_pixel_pct=round(avg("lit_pixel_pct"), 2),
        highlight_clip_pct=round(avg("highlight_clip_pct"), 2),
        shadow_clip_pct=round(avg("shadow_clip_pct"), 2),
        noise_estimate=round(avg("noise_estimate"), 3),
        halo_ringing_score=round(avg("halo_ringing_score"), 4),
        color_cast=round(avg("color_cast"), 2),
        roi_used=any(x.roi_used for x in items),
    )
    m.composite_score = compute_composite_score(m)
    return m


def compare_to_baseline(baseline: ImageMetrics, current: ImageMetrics) -> BaselineComparison:
    """Return signed deltas, percentage changes, plain-language reasons, and verdict."""
    keys = (
        "mean_brightness", "contrast", "dynamic_range_px", "sharpness", "tenengrad",
        "edge_density", "lit_pixel_pct", "highlight_clip_pct", "shadow_clip_pct",
        "noise_estimate", "halo_ringing_score", "color_cast", "composite_score",
    )
    deltas: Dict[str, MetricDelta] = {}
    for k in keys:
        b = float(getattr(baseline, k))
        c = float(getattr(current, k))
        d = c - b
        pct = (d / abs(b) * 100.0) if abs(b) > 1e-6 else None
        deltas[k] = MetricDelta(name=k, baseline=b, current=c, delta=round(d, 4), pct_change=(round(pct, 1) if pct is not None else None))

    reasons: List[str] = []
    # Sharpness
    sh_d = deltas["sharpness"]
    if sh_d.pct_change is not None and abs(sh_d.pct_change) >= 5.0:
        sign = "+" if sh_d.pct_change > 0 else ""
        reasons.append(f"Sharpness {sign}{sh_d.pct_change:.0f}%")
    # Noise
    n_d = deltas["noise_estimate"]
    if n_d.delta > 1.8:
        reasons.append(f"Noise rose {baseline.noise_estimate:.1f} → {current.noise_estimate:.1f}")
    elif n_d.delta < -1.5:
        reasons.append(f"Noise reduced {baseline.noise_estimate:.1f} → {current.noise_estimate:.1f}")
    else:
        reasons.append("Noise stable")
    # Highlight & shadow clipping
    hc_d = deltas["highlight_clip_pct"]
    if hc_d.delta <= -1.0:
        reasons.append(f"Highlight clipping reduced {baseline.highlight_clip_pct:.1f}% → {current.highlight_clip_pct:.1f}%")
    elif hc_d.delta >= 1.5:
        reasons.append(f"Highlight clipping increased {baseline.highlight_clip_pct:.1f}% → {current.highlight_clip_pct:.1f}%")
    sc_d = deltas["shadow_clip_pct"]
    if sc_d.delta <= -1.5:
        reasons.append(f"Shadow clipping reduced {baseline.shadow_clip_pct:.1f}% → {current.shadow_clip_pct:.1f}%")
    elif sc_d.delta >= 2.0:
        reasons.append(f"Shadow clipping increased {baseline.shadow_clip_pct:.1f}% → {current.shadow_clip_pct:.1f}%")
    # Lit pixels
    lp_d = deltas["lit_pixel_pct"]
    if abs(lp_d.delta) >= 2.0:
        sign = "+" if lp_d.delta > 0 else ""
        reasons.append(f"Lit pixels {sign}{lp_d.delta:.1f}%")
    # Halo ringing
    h_d = deltas["halo_ringing_score"]
    if h_d.delta >= 0.06:
        reasons.append(f"Halo ringing rose ({baseline.halo_ringing_score:.2f} → {current.halo_ringing_score:.2f})")
    elif h_d.delta <= -0.06:
        reasons.append("Halo ringing reduced")
    # Color cast
    cc_d = deltas["color_cast"]
    if cc_d.delta <= -3.0:
        reasons.append(f"Color cast reduced ({baseline.color_cast:.1f} → {current.color_cast:.1f})")
    elif cc_d.delta >= 4.0:
        reasons.append(f"Color cast increased ({baseline.color_cast:.1f} → {current.color_cast:.1f})")

    score_delta = round(current.composite_score - baseline.composite_score, 2)
    if score_delta >= 0.3:
        verdict = "IMPROVED"
    elif score_delta <= -0.3:
        verdict = "DEGRADED"
    else:
        verdict = "NO_CHANGE"

    summary = ", ".join(reasons[:4]) if reasons else "No significant visual change"
    return BaselineComparison(
        verdict=verdict,
        score_delta=score_delta,
        summary=summary,
        reasons=reasons,
        deltas=deltas,
    )
