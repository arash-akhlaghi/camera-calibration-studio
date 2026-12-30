"""Synthetic end-to-end calibration engine tests (Checkerboard, ChArUco, coverage, outliers, rectification)."""

import cv2
import numpy as np

from camera_calib_gui.calibrator import (
    CalibrationSession,
    Rectifier,
    _create_charuco_board,
    build_object_points,
    detect_pattern,
    has_aruco,
)
from camera_calib_gui.models import (
    CameraInfoSnapshot,
    DistortionModelType,
    PatternConfig,
    PatternType,
)


def _render_synthetic_checkerboard(width, height, K, D, rvec, tvec, cols=9, rows=6, sq_m=0.025):
    """Project a clean synthetic chessboard image with real perspective & lens distortion."""
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                continue
            pts3 = np.array(
                [
                    [(c - 1) * sq_m, (r - 1) * sq_m, 0.0],
                    [c * sq_m, (r - 1) * sq_m, 0.0],
                    [c * sq_m, r * sq_m, 0.0],
                    [(c - 1) * sq_m, r * sq_m, 0.0],
                ],
                dtype=np.float32,
            )
            pts2, _ = cv2.projectPoints(pts3, rvec, tvec, K, D)
            poly = np.round(pts2.reshape(-1, 2)).astype(np.int32)
            cv2.fillConvexPoly(img, poly, (20, 20, 20))
    return img


def test_checkerboard_coverage_calibration_and_rectifier():
    w, h = 640, 480
    K_true = np.array([[560.0, 0.0, 322.0], [0.0, 558.0, 238.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D_true = np.array([[-0.18, 0.09, 0.001, -0.001, 0.0]], dtype=np.float64)

    cfg = PatternConfig(
        pattern_type=PatternType.CHECKERBOARD,
        cols=9,
        rows=6,
        square_size_m=0.025,
        distortion_model=DistortionModelType.PLUMB_BOB,
        blur_threshold=20.0,
        min_diversity_dist=0.10,
    )
    session = CalibrationSession(cfg, (w, h))

    # Diverse views spanning left/right, top/bottom, near/far, tilted angles (all inside 640x480)
    poses = [
        (np.array([0.04, 0.02, 0.0]), np.array([-0.10, -0.06, 0.55])),
        (np.array([-0.32, 0.22, 0.08]), np.array([-0.16, -0.11, 0.48])),
        (np.array([0.32, -0.22, -0.06]), np.array([-0.03, -0.11, 0.48])),
        (np.array([-0.26, -0.32, 0.10]), np.array([-0.16, -0.01, 0.52])),
        (np.array([0.28, 0.26, -0.08]), np.array([-0.04, -0.01, 0.50])),
        (np.array([0.0, -0.42, 0.05]), np.array([-0.10, -0.06, 0.36])),
        (np.array([0.46, 0.12, 0.14]), np.array([-0.10, -0.06, 0.42])),
        (np.array([-0.10, 0.38, -0.12]), np.array([-0.11, -0.06, 0.68])),
        (np.array([0.18, -0.15, 0.20]), np.array([-0.05, -0.09, 0.42])),
    ]

    for i, (rvec, tvec) in enumerate(poses):
        img = _render_synthetic_checkerboard(w, h, K_true, D_true, rvec, tvec)
        ok, corners, ids, sharp = detect_pattern(img, cfg, refine=True)
        assert ok and corners is not None, f"Pose {i} failed detection (rvec={rvec}, tvec={tvec})"
        added, msg, _ = session.try_add_sample(img, corners, ids, sharp)
        assert added, f"Expected pose {i} to be accepted: {msg}"

    stats = session.coverage()
    assert stats.sample_count == len(poses)
    assert stats.x_progress > 0.3
    assert stats.y_progress > 0.3
    assert stats.size_progress > 0.5
    assert stats.skew_progress > 0.3

    # Verify duplicate pose is rejected by diversity filter
    dup_img = _render_synthetic_checkerboard(w, h, K_true, D_true, poses[0][0], poses[0][1])
    ok_d, corners_d, ids_d, sharp_d = detect_pattern(dup_img, cfg)
    assert ok_d
    added_d, _, _ = session.try_add_sample(dup_img, corners_d, ids_d, sharp_d)
    assert not added_d

    # Verify blurry frame rejection
    added_b, _, _ = session.try_add_sample(dup_img, corners_d, ids_d, sharpness=5.0, force_bypass_diversity=True)
    assert not added_b

    # Calibrate & check recovery of true intrinsics
    res = session.calibrate()
    assert res.rms_error < 0.8
    assert abs(res.camera_matrix[0, 0] - K_true[0, 0]) < 15.0
    assert abs(res.camera_matrix[1, 1] - K_true[1, 1]) < 15.0
    assert len(res.per_sample_errors) == len(poses)

    # Outlier disabling & re-calibration
    session.set_sample_enabled(0, False)
    res2 = session.calibrate()
    assert res2.sample_count == len(poses) - 1

    # Rectifier round-trip preserves dimensions
    ci = CameraInfoSnapshot(
        width=w,
        height=h,
        distortion_model=res.distortion_model,
        k=res.camera_matrix.ravel().tolist(),
        d=res.distortion_coeffs.ravel().tolist(),
        r=res.rectification_matrix.ravel().tolist(),
        p=res.projection_matrix.ravel().tolist(),
    )
    rectifier = Rectifier(ci, alpha=0.0)
    undist = rectifier.undistort(dup_img)
    assert undist.shape == dup_img.shape


def test_charuco_detection_smoke():
    if not has_aruco():
        return
    cfg = PatternConfig(
        pattern_type=PatternType.CHARUCO,
        cols=5,
        rows=7,
        square_size_m=0.04,
        marker_size_m=0.02,
        aruco_dict_name="4x4_50",
        blur_threshold=10.0,
    )
    board, _ = _create_charuco_board(cfg)
    if hasattr(board, "generateImage"):
        img_g = board.generateImage((500, 700), marginSize=20)
    else:
        img_g = board.draw((500, 700), marginSize=20)
    bgr = cv2.cvtColor(img_g, cv2.COLOR_GRAY2BGR)
    ok, corners, ids, _sharp = detect_pattern(bgr, cfg)
    assert ok and corners is not None and ids is not None and len(corners) >= 6
    obj = build_object_points(cfg)
    assert obj.shape[1] == 3
