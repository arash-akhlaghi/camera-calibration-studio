"""ROS `camera_calibration`-style intrinsic calibration engine.

Features:
- Supports Checkerboard, ChArUco (OpenCV 4.6 legacy and OpenCV 4.7+/4.8+ APIs),
  and Asymmetric Circles Grid.
- Exact ROS `camera_calibration` X, Y, Size, Skew pose parameterization and
  coverage math (`param_ranges = [0.7, 0.7, 0.4, 0.5]`, `d > 0.2` diversity filter).
- Laplacian blur gating, live corner/axis overlay drawing, manual sample capture,
  background OpenCV `calibrateCamera`, per-sample reprojection error computation,
  and `Rectifier` helper for real-time undistortion + live board RMS verification.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .models import (
    CalibrationResult,
    CameraInfoSnapshot,
    CoverageStats,
    DistortionModelType,
    PatternConfig,
    PatternType,
    SampleRecord,
)

# Exact ROS camera_calibration coverage targets
PARAM_RANGES = (0.7, 0.7, 0.4, 0.5)
GOOD_ENOUGH_SAMPLE_COUNT = 40
MIN_CALIBRATE_SAMPLES = 5

ARUCO_DICT_MAP: Dict[str, str] = {
    "4x4_50": "DICT_4X4_50",
    "4x4_100": "DICT_4X4_100",
    "4x4_250": "DICT_4X4_250",
    "4x4_1000": "DICT_4X4_1000",
    "5x5_50": "DICT_5X5_50",
    "5x5_100": "DICT_5X5_100",
    "5x5_250": "DICT_5X5_250",
    "5x5_1000": "DICT_5X5_1000",
    "6x6_50": "DICT_6X6_50",
    "6x6_100": "DICT_6X6_100",
    "6x6_250": "DICT_6X6_250",
    "6x6_1000": "DICT_6X6_1000",
    "7x7_50": "DICT_7X7_50",
    "7x7_100": "DICT_7X7_100",
    "7x7_250": "DICT_7X7_250",
    "7x7_1000": "DICT_7X7_1000",
    "aruco_orig": "DICT_ARUCO_ORIGINAL",
}


def has_aruco() -> bool:
    return hasattr(cv2, "aruco")


def _cv_version_tuple() -> Tuple[int, int]:
    parts = cv2.__version__.split(".")
    try:
        return (int(parts[0]), int(parts[1]))
    except (ValueError, IndexError):
        return (4, 6)


def _create_aruco_dict(dict_name: str):
    if not has_aruco():
        raise RuntimeError("cv2.aruco is not available (install opencv-contrib-python).")
    attr_name = ARUCO_DICT_MAP.get(dict_name, "DICT_4X4_50")
    dict_id = getattr(cv2.aruco, attr_name)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        return cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.Dictionary_get(dict_id)


def _create_charuco_board(cfg: PatternConfig):
    aruco_dict = _create_aruco_dict(cfg.aruco_dict_name)
    if _cv_version_tuple() >= (4, 8) or (hasattr(cv2.aruco, "CharucoBoard") and not hasattr(cv2.aruco, "CharucoBoard_create")):
        board = cv2.aruco.CharucoBoard(
            (cfg.cols, cfg.rows),
            float(cfg.square_size_m),
            float(cfg.marker_size_m),
            aruco_dict,
        )
    else:
        board = cv2.aruco.CharucoBoard_create(
            cfg.cols,
            cfg.rows,
            float(cfg.square_size_m),
            float(cfg.marker_size_m),
            aruco_dict,
        )
    return board, aruco_dict


def _charuco_chessboard_corners(board) -> np.ndarray:
    if hasattr(board, "getChessboardCorners"):
        return np.asarray(board.getChessboardCorners(), dtype=np.float32)
    return np.asarray(board.chessboardCorners, dtype=np.float32)


def build_object_points(cfg: PatternConfig) -> np.ndarray:
    """Return 3D board points in meters, shape (N, 3) float32."""
    if cfg.pattern_type == PatternType.CHARUCO:
        board, _ = _create_charuco_board(cfg)
        return _charuco_chessboard_corners(board)

    if cfg.pattern_type == PatternType.CHECKERBOARD:
        n_cols = max(cfg.cols, cfg.rows)
        n_rows = min(cfg.cols, cfg.rows)
        pts = np.zeros((n_cols * n_rows, 3), dtype=np.float32)
        for j in range(n_cols * n_rows):
            pts[j, 0] = (j % n_cols) * cfg.square_size_m
            pts[j, 1] = (j // n_cols) * cfg.square_size_m
        return pts

    # Asymmetric circles grid (ROS convention: n_rows > n_cols if square-ish; keep cfg orientation)
    n_cols = min(cfg.cols, cfg.rows)
    n_rows = max(cfg.cols, cfg.rows)
    pts = np.zeros((n_cols * n_rows, 3), dtype=np.float32)
    for j in range(n_cols * n_rows):
        row = j // n_cols
        col = j % n_cols
        pts[j, 0] = (2 * col + (row % 2)) * cfg.square_size_m
        pts[j, 1] = row * cfg.square_size_m
    return pts


def compute_sharpness(gray: np.ndarray) -> float:
    """Laplacian variance focus/sharpness metric (higher is sharper)."""
    if gray.size == 0:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def _pdist(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(math.hypot(float(p1[0] - p2[0]), float(p1[1] - p2[1])))


def _calculate_skew(outside_corners: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> float:
    up_left, up_right, down_right, _ = outside_corners
    ab = np.asarray(up_left, dtype=np.float64) - np.asarray(up_right, dtype=np.float64)
    cb = np.asarray(down_right, dtype=np.float64) - np.asarray(up_right, dtype=np.float64)
    denom = float(np.linalg.norm(ab) * np.linalg.norm(cb))
    if denom < 1e-9:
        return 0.0
    cos_ang = float(np.clip(np.dot(ab, cb) / denom, -1.0, 1.0))
    angle = math.acos(cos_ang)
    return min(1.0, 2.0 * abs((math.pi / 2.0) - angle))


def _calculate_area(outside_corners: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> float:
    up_left, up_right, down_right, down_left = outside_corners
    a = up_right - up_left
    b = down_right - up_right
    c = down_left - down_right
    p = b + c
    q = a + b
    return float(abs(p[0] * q[1] - p[1] * q[0]) / 2.0)


def _get_outside_corners(corners: np.ndarray, n_cols: int, n_rows: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if corners.shape[0] != n_cols * n_rows:
        raise ValueError(f"Expected {n_cols * n_rows} corners, got {corners.shape[0]}")
    up_left = corners[0, 0]
    up_right = corners[n_cols - 1, 0]
    down_right = corners[-1, 0]
    down_left = corners[-n_cols, 0]
    return (up_left, up_right, down_right, down_left)


def _get_charuco_outside_corners(
    corners: np.ndarray,
    ids: np.ndarray,
    cfg: PatternConfig,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    xdim = cfg.cols - 1
    ydim = cfg.rows - 1
    if xdim < 2 or ydim < 2 or ids is None or len(ids) < 4:
        return None
    id_set = set(int(i) for i in np.ravel(ids))
    id_to_pt = {int(i): corners[k, 0] for k, i in enumerate(np.ravel(ids))}

    best_area = 0
    best_rect = None
    for x1 in range(xdim):
        for x2 in range(x1 + 1, xdim):
            for y1 in range(ydim):
                if (y1 * xdim + x1) not in id_set or (y1 * xdim + x2) not in id_set:
                    continue
                for y2 in range(y1 + 1, ydim):
                    if (y2 * xdim + x1) in id_set and (y2 * xdim + x2) in id_set:
                        rect_area = (x2 - x1 + 1) * (y2 - y1 + 1)
                        if rect_area > best_area:
                            best_area = rect_area
                            best_rect = (x1, x2, y1, y2)

    if best_rect is None:
        # Fallback to minAreaRect of detected corners so partial views still report sensible coverage
        pts = corners.reshape(-1, 2).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)
        return (box[0], box[1], box[2], box[3])

    x1, x2, y1, y2 = best_rect
    return (
        id_to_pt[y2 * xdim + x1],
        id_to_pt[y2 * xdim + x2],
        id_to_pt[y1 * xdim + x2],
        id_to_pt[y1 * xdim + x1],
    )


def compute_pose_params(
    corners: np.ndarray,
    ids: Optional[np.ndarray],
    cfg: PatternConfig,
    image_size: Tuple[int, int],
) -> Optional[Tuple[float, float, float, float]]:
    """Compute normalized `[X, Y, Size, Skew]` matching ROS `camera_calibration`."""
    width, height = image_size
    if width <= 0 or height <= 0 or corners is None or len(corners) < 4:
        return None

    if cfg.pattern_type == PatternType.CHARUCO:
        outside = _get_charuco_outside_corners(corners, ids, cfg)
        if outside is None:
            return None
    elif cfg.pattern_type == PatternType.CHECKERBOARD:
        n_cols = max(cfg.cols, cfg.rows)
        n_rows = min(cfg.cols, cfg.rows)
        outside = _get_outside_corners(corners, n_cols, n_rows)
    else:
        n_cols = min(cfg.cols, cfg.rows)
        n_rows = max(cfg.cols, cfg.rows)
        outside = _get_outside_corners(corners, n_cols, n_rows)

    area = _calculate_area(outside)
    skew = _calculate_skew(outside)
    border = math.sqrt(max(area, 0.0))

    xs = corners[:, :, 0]
    ys = corners[:, :, 1]
    denom_x = width - border
    denom_y = height - border
    p_x = 0.5 if denom_x <= 1.0 else min(1.0, max(0.0, (float(np.mean(xs)) - border / 2.0) / denom_x))
    p_y = 0.5 if denom_y <= 1.0 else min(1.0, max(0.0, (float(np.mean(ys)) - border / 2.0) / denom_y))
    p_size = min(1.0, math.sqrt(max(area, 0.0) / float(width * height)))
    return (p_x, p_y, p_size, skew)


def detect_pattern(
    bgr_img: np.ndarray,
    cfg: PatternConfig,
    refine: bool = True,
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], float]:
    """Detect calibration target corners in BGR image.

    Returns `(ok, corners, ids, sharpness_score)`.
    """
    if bgr_img is None or bgr_img.size == 0:
        return False, None, None, 0.0

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY) if bgr_img.ndim == 3 else bgr_img
    h, w = gray.shape[:2]
    sharpness = compute_sharpness(gray)

    if cfg.pattern_type == PatternType.CHECKERBOARD:
        n_cols = max(cfg.cols, cfg.rows)
        n_rows = min(cfg.cols, cfg.rows)
        scale = math.sqrt((w * h) / (640.0 * 480.0))
        work = cv2.resize(gray, (int(w / scale), int(h / scale))) if scale > 1.15 else gray
        x_scale = float(w) / work.shape[1]
        y_scale = float(h) / work.shape[0]

        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        ok, corners = cv2.findChessboardCorners(work, (n_cols, n_rows), flags=flags)
        if not ok or corners is None:
            return False, None, None, sharpness

        if work is not gray:
            corners = corners.copy()
            corners[:, :, 0] *= x_scale
            corners[:, :, 1] *= y_scale

        # Reject detections clipped right against image edge (matching ROS BORDER=8 scaled gently for low res)
        border = min(8.0, 0.015 * min(w, h))
        xs = corners[:, 0, 0]
        ys = corners[:, 0, 1]
        if not (np.all((xs > border) & (xs < w - border)) and np.all((ys > border) & (ys < h - border))):
            return False, None, None, sharpness

        # Canonical corner ordering (top-to-bottom / consistent orientation)
        if n_rows != n_cols:
            if corners[0, 0, 1] > corners[-1, 0, 1]:
                corners = np.copy(np.flipud(corners))
        else:
            direction = (corners[-1] - corners[0]) >= np.array([[0.0, 0.0]])
            if not np.all(direction):
                if not np.any(direction):
                    corners = np.copy(np.flipud(corners))
                elif direction[0][0]:
                    corners = np.rot90(corners.reshape(n_rows, n_cols, 2)).reshape(n_cols * n_rows, 1, 2)
                else:
                    corners = np.rot90(corners.reshape(n_rows, n_cols, 2), 3).reshape(n_cols * n_rows, 1, 2)

        if refine:
            # Compute minimum spacing using n_cols (fixes upstream ROS n_rows indexing typo)
            min_dist = float("inf")
            for r in range(n_rows):
                for c in range(n_cols - 1):
                    idx = r * n_cols + c
                    min_dist = min(min_dist, _pdist(corners[idx, 0], corners[idx + 1, 0]))
            for r in range(n_rows - 1):
                for c in range(n_cols):
                    idx = r * n_cols + c
                    min_dist = min(min_dist, _pdist(corners[idx, 0], corners[idx + n_cols, 0]))
            radius = max(2, min(15, int(math.ceil(min_dist * 0.45))))
            cv2.cornerSubPix(
                gray,
                corners,
                (radius, radius),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.05),
            )
        return True, corners.astype(np.float32), None, sharpness

    if cfg.pattern_type == PatternType.ACIRCLES:
        n_cols = min(cfg.cols, cfg.rows)
        n_rows = max(cfg.cols, cfg.rows)
        ok, corners = cv2.findCirclesGrid(gray, (n_cols, n_rows), flags=cv2.CALIB_CB_ASYMMETRIC_GRID)
        if not ok or corners is None:
            return False, None, None, sharpness
        return True, corners.astype(np.float32), None, sharpness

    # ChArUco
    board, aruco_dict = _create_charuco_board(cfg)
    if _cv_version_tuple() >= (4, 8) or (hasattr(cv2.aruco, "CharucoDetector") and not hasattr(cv2.aruco, "interpolateCornersCharuco")):
        detector = cv2.aruco.CharucoDetector(board)
        ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
        if marker_ids is None or len(marker_corners) == 0:
            return False, None, None, sharpness
        _, ch_corners, ch_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, board, minMarkers=1
        )
    ok = ch_corners is not None and ch_ids is not None and len(ch_corners) >= 6
    return (ok, ch_corners.astype(np.float32) if ok else None, ch_ids if ok else None, sharpness)


def draw_pattern_overlay(
    bgr_img: np.ndarray,
    cfg: PatternConfig,
    corners: np.ndarray,
    ids: Optional[np.ndarray],
    accepted: bool = False,
    status_text: str = "",
) -> np.ndarray:
    """Draw detected corners/pattern on a copy of the frame."""
    vis = bgr_img.copy()
    if cfg.pattern_type == PatternType.CHARUCO and has_aruco():
        color = (0, 230, 120) if accepted else (0, 200, 255)
        cv2.aruco.drawDetectedCornersCharuco(vis, corners, ids, color)
    else:
        if cfg.pattern_type == PatternType.CHECKERBOARD:
            size = (max(cfg.cols, cfg.rows), min(cfg.cols, cfg.rows))
        else:
            size = (min(cfg.cols, cfg.rows), max(cfg.cols, cfg.rows))
        cv2.drawChessboardCorners(vis, size, corners, True)

    if status_text:
        bg = (20, 120, 60) if accepted else (30, 40, 55)
        cv2.rectangle(vis, (10, 10), (min(vis.shape[1] - 10, 18 + 9 * len(status_text)), 42), bg, -1)
        cv2.putText(vis, status_text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def draw_pose_axes(
    vis: np.ndarray,
    cfg: PatternConfig,
    corners: np.ndarray,
    ids: Optional[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Optional[float]:
    """Solve board PnP, draw 3D coordinate axes overlay, and return live RMSE in pixels."""
    obj_all = build_object_points(cfg)
    if cfg.pattern_type == PatternType.CHARUCO:
        if ids is None or len(ids) < 6:
            return None
        flat_ids = np.ravel(ids).astype(int)
        obj_pts = obj_all[flat_ids]
        img_pts = corners.reshape(-1, 2)
    else:
        obj_pts = obj_all
        img_pts = corners.reshape(-1, 2)

    if len(obj_pts) < 4:
        return None
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, camera_matrix, dist_coeffs)
    if not ok:
        return None
    axis_len = float(cfg.square_size_m) * 3.0
    if hasattr(cv2, "drawFrameAxes"):
        cv2.drawFrameAxes(vis, camera_matrix, dist_coeffs, rvec, tvec, axis_len, 2)
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist_coeffs)
    err = np.linalg.norm(img_pts - proj.reshape(-1, 2), axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


class CalibrationSession:
    """Manages collected calibration samples, diversity filtering, coverage bars, and solving."""

    def __init__(self, pattern_cfg: PatternConfig, image_size: Tuple[int, int] = (0, 0)):
        self.cfg = pattern_cfg
        self.image_size = image_size
        self.samples: List[SampleRecord] = []
        self._next_index = 0
        self.last_result: Optional[CalibrationResult] = None

    def reset(self, pattern_cfg: Optional[PatternConfig] = None, image_size: Optional[Tuple[int, int]] = None) -> None:
        if pattern_cfg is not None:
            self.cfg = pattern_cfg
        if image_size is not None:
            self.image_size = image_size
        self.samples.clear()
        self._next_index = 0
        self.last_result = None

    def active_samples(self) -> List[SampleRecord]:
        return [s for s in self.samples if s.enabled]

    def is_diverse(self, params: Tuple[float, float, float, float]) -> Tuple[bool, float]:
        """Mirror ROS `camera_calibration` L1 distance threshold (`d > 0.2`)."""
        active = self.active_samples()
        if not active:
            return True, 1.0
        min_d = min(
            sum(abs(a - b) for a, b in zip(params, s.params))
            for s in active
        )
        return (min_d > self.cfg.min_diversity_dist), float(min_d)

    def try_add_sample(
        self,
        bgr_img: np.ndarray,
        corners: np.ndarray,
        ids: Optional[np.ndarray],
        sharpness: float,
        force_bypass_diversity: bool = False,
        force_bypass_blur: bool = False,
    ) -> Tuple[bool, str, Optional[SampleRecord]]:
        h, w = bgr_img.shape[:2]
        if self.image_size == (0, 0):
            self.image_size = (w, h)
        elif self.image_size != (w, h):
            return False, f"Resolution changed ({w}x{h} != {self.image_size[0]}x{self.image_size[1]})", None

        if not force_bypass_blur and sharpness < self.cfg.blur_threshold:
            return False, f"Too blurry (sharpness {sharpness:.0f} < {self.cfg.blur_threshold:.0f})", None

        params = compute_pose_params(corners, ids, self.cfg, (w, h))
        if params is None:
            return False, "Could not estimate target pose geometry", None

        if not force_bypass_diversity:
            diverse, min_d = self.is_diverse(params)
            if not diverse:
                return False, f"Too similar to existing sample (dist {min_d:.2f} <= {self.cfg.min_diversity_dist:.2f})", None

        thumb = cv2.resize(bgr_img, (128, 96), interpolation=cv2.INTER_AREA)
        rec = SampleRecord(
            index=self._next_index,
            params=params,
            corners=corners.copy(),
            ids=ids.copy() if ids is not None else None,
            sharpness=sharpness,
            thumbnail=thumb,
            enabled=True,
        )
        self._next_index += 1
        self.samples.append(rec)
        return True, f"Captured sample #{rec.index + 1}", rec

    def remove_sample(self, sample_index: int) -> None:
        self.samples = [s for s in self.samples if s.index != sample_index]

    def set_sample_enabled(self, sample_index: int, enabled: bool) -> None:
        for s in self.samples:
            if s.index == sample_index:
                s.enabled = enabled
                break

    def coverage(self) -> CoverageStats:
        active = self.active_samples()
        if not active:
            return CoverageStats()

        xs = [s.params[0] for s in active]
        ys = [s.params[1] for s in active]
        sizes = [s.params[2] for s in active]
        skews = [s.params[3] for s in active]

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        s_max = max(sizes)
        k_max = max(skews)

        xp = min(1.0, (x_max - x_min) / PARAM_RANGES[0])
        yp = min(1.0, (y_max - y_min) / PARAM_RANGES[1])
        sp = min(1.0, s_max / PARAM_RANGES[2])
        kp = min(1.0, k_max / PARAM_RANGES[3])

        good = (len(active) >= GOOD_ENOUGH_SAMPLE_COUNT) or (
            xp >= 1.0 and yp >= 1.0 and sp >= 1.0 and kp >= 1.0
        )

        # Build concise actionable hint targeting the weakest bar
        if good:
            hint = "Coverage targets reached — click Calibrate when ready (or add more samples)."
        else:
            needs: List[Tuple[float, str]] = []
            if xp < 1.0:
                if x_min > 0.25 and (1.0 - x_max) > 0.25:
                    needs.append((xp, "Move board closer to LEFT and RIGHT edges"))
                elif x_min > 0.22:
                    needs.append((xp, "Move board closer to the LEFT edge"))
                else:
                    needs.append((xp, "Move board closer to the RIGHT edge"))
            if yp < 1.0:
                if y_min > 0.25 and (1.0 - y_max) > 0.25:
                    needs.append((yp, "Move board closer to TOP and BOTTOM edges"))
                elif y_min > 0.22:
                    needs.append((yp, "Move board closer to the TOP edge"))
                else:
                    needs.append((yp, "Move board closer to the BOTTOM edge"))
            if sp < 1.0:
                needs.append((sp, "Move board CLOSER to fill more of the frame (Size)"))
            if kp < 1.0:
                needs.append((kp, "TILT / angle the board sharply in pitch & yaw (Skew)"))
            needs.sort(key=lambda item: item[0])
            hint = needs[0][1] if needs else "Keep moving the target smoothly."

        return CoverageStats(
            x_min=x_min,
            x_max=x_max,
            x_progress=xp,
            y_min=y_min,
            y_max=y_max,
            y_progress=yp,
            size_max=s_max,
            size_progress=sp,
            skew_max=k_max,
            skew_progress=kp,
            sample_count=len(active),
            good_enough=good,
            hint=hint,
        )

    def calibrate(self) -> CalibrationResult:
        """Compute OpenCV intrinsic calibration on currently enabled samples."""
        active = self.active_samples()
        if len(active) < MIN_CALIBRATE_SAMPLES:
            raise ValueError(f"Need at least {MIN_CALIBRATE_SAMPLES} enabled samples (have {len(active)}).")
        width, height = self.image_size
        if width <= 0 or height <= 0:
            raise ValueError("Invalid image resolution for calibration.")

        obj_template = build_object_points(self.cfg)
        obj_points_list: List[np.ndarray] = []
        img_points_list: List[np.ndarray] = []
        used_indices: List[int] = []

        for s in active:
            if self.cfg.pattern_type == PatternType.CHARUCO:
                if s.ids is None or len(s.ids) < 6:
                    continue
                flat_ids = np.ravel(s.ids).astype(int)
                obj_points_list.append(obj_template[flat_ids].reshape(-1, 1, 3).astype(np.float32))
                img_points_list.append(s.corners.reshape(-1, 1, 2).astype(np.float32))
            else:
                obj_points_list.append(obj_template.reshape(-1, 1, 3).astype(np.float32))
                img_points_list.append(s.corners.reshape(-1, 1, 2).astype(np.float32))
            used_indices.append(s.index)

        if len(obj_points_list) < MIN_CALIBRATE_SAMPLES:
            raise ValueError("Too few usable samples after validation.")

        flags = 0
        dist_model_name = self.cfg.distortion_model.value
        if self.cfg.distortion_model == DistortionModelType.RATIONAL_POLYNOMIAL:
            flags |= cv2.CALIB_RATIONAL_MODEL

        rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            obj_points_list,
            img_points_list,
            (width, height),
            None,
            None,
            flags=flags,
        )

        # Reshape distortion vector to 1x5 (plumb_bob) or 1x8 (rational_polynomial)
        d_flat = np.ravel(dist_coeffs).astype(np.float64)
        if self.cfg.distortion_model == DistortionModelType.PLUMB_BOB and d_flat.size > 5:
            d_flat = d_flat[:5]
        elif self.cfg.distortion_model == DistortionModelType.RATIONAL_POLYNOMIAL and d_flat.size > 8:
            d_flat = d_flat[:8]
        dist_row = d_flat.reshape(1, -1)

        # Per-sample RMSE reprojection error
        per_sample_errors: List[Tuple[int, float]] = []
        idx_to_err: Dict[int, float] = {}
        for idx, obj_p, img_p, rvec, tvec in zip(used_indices, obj_points_list, img_points_list, rvecs, tvecs):
            proj, _ = cv2.projectPoints(obj_p, rvec, tvec, camera_matrix, dist_row)
            diff = img_p.reshape(-1, 2) - proj.reshape(-1, 2)
            rmse = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
            per_sample_errors.append((idx, rmse))
            idx_to_err[idx] = rmse

        for s in self.samples:
            s.reprojection_error = idx_to_err.get(s.index)

        # Standard monocular rectification & projection matrices (ROS camera_calibration convention)
        rect_matrix = np.eye(3, dtype=np.float64)
        new_cam_mtx, _ = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_row, (width, height), alpha=0.0, newImgSize=(width, height)
        )
        proj_matrix = np.zeros((3, 4), dtype=np.float64)
        proj_matrix[:3, :3] = new_cam_mtx

        result = CalibrationResult(
            image_width=width,
            image_height=height,
            camera_matrix=camera_matrix.astype(np.float64),
            distortion_coeffs=dist_row,
            distortion_model=dist_model_name,
            rectification_matrix=rect_matrix,
            projection_matrix=proj_matrix,
            rms_error=float(rms),
            per_sample_errors=per_sample_errors,
            sample_count=len(used_indices),
            used_sample_indices=used_indices,
        )
        self.last_result = result
        return result


class Rectifier:
    """Caches `cv2.initUndistortRectifyMap` maps and applies fast `cv2.remap` undistortion."""

    def __init__(self, camera_info: Optional[CameraInfoSnapshot] = None, alpha: float = 0.0):
        self._ci: Optional[CameraInfoSnapshot] = None
        self._alpha: float = alpha
        self._map1: Optional[np.ndarray] = None
        self._map2: Optional[np.ndarray] = None
        self._size: Tuple[int, int] = (0, 0)
        self._k: Optional[np.ndarray] = None
        self._d: Optional[np.ndarray] = None
        if camera_info is not None:
            self.configure(camera_info, alpha)

    def configure(self, camera_info: CameraInfoSnapshot, alpha: float = 0.0) -> None:
        self._ci = camera_info
        self._alpha = float(np.clip(alpha, 0.0, 1.0))
        self._map1 = None
        self._map2 = None
        if camera_info.is_populated:
            self._k = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
            self._d = np.asarray(camera_info.d, dtype=np.float64).reshape(1, -1)
        else:
            self._k = None
            self._d = None

    def set_alpha(self, alpha: float) -> None:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if abs(alpha - self._alpha) > 1e-4:
            self._alpha = alpha
            self._map1 = None
            self._map2 = None

    @property
    def camera_matrix(self) -> Optional[np.ndarray]:
        return self._k

    @property
    def dist_coeffs(self) -> Optional[np.ndarray]:
        return self._d

    def undistort(self, bgr_img: np.ndarray) -> np.ndarray:
        if self._k is None or self._d is None or self._ci is None:
            return bgr_img
        h, w = bgr_img.shape[:2]
        if self._map1 is None or self._size != (w, h):
            # Scale K cleanly only if live frame differs? Warn caller elsewhere; assume matching size.
            r_mtx = (
                np.asarray(self._ci.r, dtype=np.float64).reshape(3, 3)
                if len(self._ci.r) == 9
                else np.eye(3, dtype=np.float64)
            )
            new_k, _ = cv2.getOptimalNewCameraMatrix(self._k, self._d, (w, h), self._alpha, (w, h))
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                self._k, self._d, r_mtx, new_k, (w, h), cv2.CV_16SC2
            )
            self._size = (w, h)
        return cv2.remap(bgr_img, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)
