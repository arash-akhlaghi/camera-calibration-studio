"""Step 3: Actively coached interactive calibration studio with footprints, toast feedback, and quality chart."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..calibrator import ARUCO_DICT_MAP, MIN_CALIBRATE_SAMPLES, has_aruco
from ..models import (
    CalibrationResult,
    CoverageStats,
    DistortionModelType,
    PatternConfig,
    PatternType,
    SampleRecord,
)
from ..qt_compat import (
    CheckChecked,
    CheckUnchecked,
    Horizontal,
    NoEditTriggers,
    NoFrame,
    QtGui,
    QtWidgets,
    ResizeInteractive,
    ResizeStretch,
    ScrollBarAlwaysOff,
    SelectRows,
    Signal,
    UserRole,
)
from .coverage_bars import CoverageBarsWidget
from .error_chart import QualitySummaryCard
from .icons import make_icon
from .video_canvas import VideoCanvas


class CalibrateStepWidget(QtWidgets.QWidget):
    pattern_changed = Signal(object)              # PatternConfig
    manual_capture_requested = Signal()
    clear_samples_requested = Signal()
    sample_toggled = Signal(int, bool)            # sample_index, enabled
    sample_removed = Signal(int)                  # sample_index
    calibrate_requested = Signal()
    auto_remove_outliers_requested = Signal()
    save_bundle_requested = Signal(str, str)      # output_root, camera_id
    test_mode_requested = Signal()
    output_dir_browse_requested = Signal()

    def __init__(self, default_output_dir: str, parent=None):
        super().__init__(parent)
        self._default_output_dir = default_output_dir
        self._calibrating = False
        self._paused = False
        self._sample_count = 0
        self._good_enough = False
        self._has_result = False
        self._has_saved = False

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(18, 12, 18, 10)
        layout.setSpacing(10)

        # Compact header
        hdr = QtWidgets.QHBoxLayout()
        tcol = QtWidgets.QVBoxLayout()
        tcol.setSpacing(2)
        t = QtWidgets.QLabel("Capture & Calibrate")
        t.setProperty("role", "title")
        sub = QtWidgets.QLabel(
            "Slowly move the target through the empty areas of the frame and tilt it left/right/up/down."
        )
        sub.setProperty("role", "hint")
        tcol.addWidget(t)
        tcol.addWidget(sub)
        hdr.addLayout(tcol, 1)

        self._lock_badge = QtWidgets.QLabel("Resolution Locked")
        self._lock_badge.setProperty("role", "badge-ok")
        hdr.addWidget(self._lock_badge)
        layout.addLayout(hdr)

        # Dominant preview (~65%) + calm scrollable right sidebar (~35%)
        splitter = QtWidgets.QSplitter(Horizontal)

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 8, 0)
        ll.setSpacing(8)

        self._canvas = VideoCanvas("Hold your calibration board in front of the camera…")
        self._canvas.set_coaching_banner("Hold the calibration target steadily in view to begin", "info")
        ll.addWidget(self._canvas, 1)

        # Clean capture toolbar directly under preview
        tb = QtWidgets.QHBoxLayout()
        tb.setSpacing(8)

        self._auto_cap_chk = QtWidgets.QCheckBox("Auto-capture")
        self._auto_cap_chk.setChecked(True)
        self._auto_cap_chk.setToolTip("Automatically saves sharp frames from new board positions.")
        tb.addWidget(self._auto_cap_chk)

        self._footprint_btn = QtWidgets.QPushButton("Footprints")
        self._footprint_btn.setProperty("pill", True)
        self._footprint_btn.setCheckable(True)
        self._footprint_btn.setChecked(True)
        self._footprint_btn.setIcon(make_icon("footprint", "#e6edf3", 13))
        self._footprint_btn.setToolTip("Show translucent outlines of already captured board positions.")
        self._footprint_btn.toggled.connect(self._canvas.set_show_footprints)
        tb.addWidget(self._footprint_btn)

        self._sound_btn = QtWidgets.QPushButton("Chime")
        self._sound_btn.setProperty("pill", True)
        self._sound_btn.setCheckable(True)
        self._sound_btn.setChecked(False)
        self._sound_btn.setIcon(make_icon("sound", "#e6edf3", 13))
        self._sound_btn.setToolTip("Play a subtle chime each time a valid frame is captured.")
        tb.addWidget(self._sound_btn)

        self._grid_btn = QtWidgets.QPushButton("Grid")
        self._grid_btn.setProperty("pill", True)
        self._grid_btn.setCheckable(True)
        self._grid_btn.setIcon(make_icon("grid", "#e6edf3", 13))
        self._grid_btn.setToolTip("Toggle alignment grid overlay (G).")
        self._grid_btn.toggled.connect(self._canvas.set_show_grid)
        tb.addWidget(self._grid_btn)

        tb.addStretch(1)

        self._pause_btn = QtWidgets.QPushButton("Pause")
        self._pause_btn.setIcon(make_icon("pause", "#e6edf3", 13))
        self._pause_btn.setToolTip("Pause or resume automatic capture (Space).")
        self._pause_btn.clicked.connect(self.toggle_pause)
        tb.addWidget(self._pause_btn)

        self._cap_btn = QtWidgets.QPushButton("Snap Frame")
        self._cap_btn.setIcon(make_icon("capture", "#e6edf3", 13))
        self._cap_btn.setToolTip("Manually capture the current detected target frame.")
        self._cap_btn.clicked.connect(self.manual_capture_requested.emit)
        tb.addWidget(self._cap_btn)

        self._clear_btn = QtWidgets.QPushButton("Clear")
        self._clear_btn.setProperty("ghost", True)
        self._clear_btn.setIcon(make_icon("trash", "#91a0b5", 13))
        self._clear_btn.setToolTip("Discard all captured samples and start fresh.")
        self._clear_btn.clicked.connect(self.clear_samples_requested.emit)
        tb.addWidget(self._clear_btn)
        ll.addLayout(tb)

        splitter.addWidget(left)

        # Scrollable right sidebar
        right_scroll = QtWidgets.QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(400)
        right_scroll.setFrameShape(NoFrame)
        right_inner = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right_inner)
        rl.setContentsMargins(6, 0, 4, 0)
        rl.setSpacing(10)

        # Coverage card
        cov_card = QtWidgets.QFrame()
        cov_card.setProperty("card", True)
        cvl = QtWidgets.QVBoxLayout(cov_card)
        cvl.setContentsMargins(12, 10, 12, 10)
        cvl.setSpacing(8)
        cv_title = QtWidgets.QLabel("Coverage Progress")
        cv_title.setProperty("role", "section")
        cvl.addWidget(cv_title)
        self._coverage = CoverageBarsWidget()
        cvl.addWidget(self._coverage)
        rl.addWidget(cov_card)

        # Quality summary card + error chart (prominently visible after calibration)
        self._quality_card = QualitySummaryCard()
        self._quality_card.auto_remove_outliers_requested.connect(self.auto_remove_outliers_requested.emit)
        rl.addWidget(self._quality_card)

        # Collapsible Pattern Setup card (keeps sidebar uncluttered while calibrating)
        pat_card = QtWidgets.QFrame()
        pat_card.setProperty("card", True)
        pcl = QtWidgets.QVBoxLayout(pat_card)
        pcl.setContentsMargins(12, 10, 12, 10)
        pcl.setSpacing(6)
        self._pat_toggle = QtWidgets.QPushButton("Board && Target Settings (9×6 Checkerboard)")
        self._pat_toggle.setProperty("ghost", True)
        self._pat_toggle.setCheckable(True)
        self._pat_toggle.setChecked(False)
        self._pat_toggle.setIcon(make_icon("chevron_down", "#91a0b5", 13))
        self._pat_toggle.toggled.connect(self._on_pat_toggle)
        pcl.addWidget(self._pat_toggle)

        self._pat_body = QtWidgets.QWidget()
        self._pat_body.setVisible(False)
        pg = QtWidgets.QGridLayout(self._pat_body)
        pg.setContentsMargins(0, 4, 0, 0)
        pg.setSpacing(6)

        pg.addWidget(QtWidgets.QLabel("Pattern:"), 0, 0)
        self._pattern_combo = QtWidgets.QComboBox()
        self._pattern_combo.addItem("Checkerboard", PatternType.CHECKERBOARD)
        if has_aruco():
            self._pattern_combo.addItem("ChArUco Board", PatternType.CHARUCO)
        self._pattern_combo.addItem("Asymmetric Circles Grid", PatternType.ACIRCLES)
        self._pattern_combo.currentIndexChanged.connect(self._on_pattern_ui_change)
        pg.addWidget(self._pattern_combo, 0, 1, 1, 3)

        pg.addWidget(QtWidgets.QLabel("Cols:"), 1, 0)
        self._cols_spin = QtWidgets.QSpinBox()
        self._cols_spin.setRange(3, 30)
        self._cols_spin.setValue(9)
        self._cols_spin.valueChanged.connect(self._emit_pattern)
        pg.addWidget(self._cols_spin, 1, 1)

        pg.addWidget(QtWidgets.QLabel("Rows:"), 1, 2)
        self._rows_spin = QtWidgets.QSpinBox()
        self._rows_spin.setRange(3, 30)
        self._rows_spin.setValue(6)
        self._rows_spin.valueChanged.connect(self._emit_pattern)
        pg.addWidget(self._rows_spin, 1, 3)

        pg.addWidget(QtWidgets.QLabel("Square (m):"), 2, 0)
        self._sq_spin = QtWidgets.QDoubleSpinBox()
        self._sq_spin.setDecimals(4)
        self._sq_spin.setRange(0.001, 1.0)
        self._sq_spin.setSingleStep(0.005)
        self._sq_spin.setValue(0.025)
        self._sq_spin.valueChanged.connect(self._emit_pattern)
        pg.addWidget(self._sq_spin, 2, 1)

        self._marker_lbl = QtWidgets.QLabel("Marker (m):")
        self._marker_spin = QtWidgets.QDoubleSpinBox()
        self._marker_spin.setDecimals(4)
        self._marker_spin.setRange(0.001, 0.9)
        self._marker_spin.setSingleStep(0.002)
        self._marker_spin.setValue(0.018)
        self._marker_spin.valueChanged.connect(self._emit_pattern)
        pg.addWidget(self._marker_lbl, 2, 2)
        pg.addWidget(self._marker_spin, 2, 3)

        self._dict_lbl = QtWidgets.QLabel("ArUco Dict:")
        self._dict_combo = QtWidgets.QComboBox()
        for k in ARUCO_DICT_MAP:
            self._dict_combo.addItem(k, k)
        self._dict_combo.currentIndexChanged.connect(self._emit_pattern)
        pg.addWidget(self._dict_lbl, 3, 0)
        pg.addWidget(self._dict_combo, 3, 1)

        pg.addWidget(QtWidgets.QLabel("Lens Model:"), 3, 2)
        self._dist_combo = QtWidgets.QComboBox()
        self._dist_combo.addItem("Standard (plumb_bob)", DistortionModelType.PLUMB_BOB)
        self._dist_combo.addItem("Wide / High-Distortion", DistortionModelType.RATIONAL_POLYNOMIAL)
        self._dist_combo.currentIndexChanged.connect(self._emit_pattern)
        pg.addWidget(self._dist_combo, 3, 3)

        pg.addWidget(QtWidgets.QLabel("Sharpness Min:"), 4, 0)
        self._blur_spin = QtWidgets.QDoubleSpinBox()
        self._blur_spin.setRange(0.0, 2000.0)
        self._blur_spin.setValue(55.0)
        self._blur_spin.valueChanged.connect(self._emit_pattern)
        pg.addWidget(self._blur_spin, 4, 1)

        pg.addWidget(QtWidgets.QLabel("Min Diversity:"), 4, 2)
        self._div_spin = QtWidgets.QDoubleSpinBox()
        self._div_spin.setDecimals(2)
        self._div_spin.setRange(0.05, 1.0)
        self._div_spin.setSingleStep(0.05)
        self._div_spin.setValue(0.20)
        self._div_spin.valueChanged.connect(self._emit_pattern)
        pg.addWidget(self._div_spin, 4, 3)
        pcl.addWidget(self._pat_body)
        rl.addWidget(pat_card)

        # Collapsible Samples List (toggle individual frames)
        smp_card = QtWidgets.QFrame()
        smp_card.setProperty("card", True)
        scl = QtWidgets.QVBoxLayout(smp_card)
        scl.setContentsMargins(12, 10, 12, 10)
        scl.setSpacing(6)
        self._smp_toggle = QtWidgets.QPushButton("Captured Samples (0)")
        self._smp_toggle.setProperty("ghost", True)
        self._smp_toggle.setCheckable(True)
        self._smp_toggle.setChecked(False)
        self._smp_toggle.setIcon(make_icon("chevron_down", "#91a0b5", 13))
        self._smp_toggle.toggled.connect(self._on_smp_toggle)
        scl.addWidget(self._smp_toggle)

        self._sample_table = QtWidgets.QTableWidget()
        self._sample_table.setColumnCount(5)
        self._sample_table.setHorizontalHeaderLabels(["Use", "#", "Sharp", "Err (px)", ""])
        self._sample_table.setEditTriggers(NoEditTriggers)
        self._sample_table.setSelectionBehavior(SelectRows)
        self._sample_table.verticalHeader().setVisible(False)
        self._sample_table.setMinimumHeight(140)
        self._sample_table.setVisible(False)
        sh = self._sample_table.horizontalHeader()
        sh.setSectionResizeMode(0, ResizeInteractive)
        sh.setSectionResizeMode(1, ResizeInteractive)
        sh.setSectionResizeMode(2, ResizeStretch)
        sh.setSectionResizeMode(3, ResizeStretch)
        sh.setSectionResizeMode(4, ResizeInteractive)
        self._sample_table.itemChanged.connect(self._on_sample_item_changed)
        scl.addWidget(self._sample_table)
        rl.addWidget(smp_card)

        # Save Bundle Card (auto-enabled once calibrated)
        self._save_card = QtWidgets.QFrame()
        self._save_card.setProperty("card", True)
        svg = QtWidgets.QGridLayout(self._save_card)
        svg.setContentsMargins(12, 10, 12, 10)
        svg.setSpacing(6)
        sv_t = QtWidgets.QLabel("Save Calibration Bundle")
        sv_t.setProperty("role", "section")
        svg.addWidget(sv_t, 0, 0, 1, 3)

        svg.addWidget(QtWidgets.QLabel("Name:"), 1, 0)
        self._cam_id_edit = QtWidgets.QLineEdit()
        self._cam_id_edit.setPlaceholderText("auto-named from camera & resolution")
        svg.addWidget(self._cam_id_edit, 1, 1, 1, 2)

        svg.addWidget(QtWidgets.QLabel("Folder:"), 2, 0)
        self._out_dir_edit = QtWidgets.QLineEdit(default_output_dir)
        svg.addWidget(self._out_dir_edit, 2, 1)
        self._browse_btn = QtWidgets.QPushButton("Browse…")
        self._browse_btn.clicked.connect(self.output_dir_browse_requested.emit)
        svg.addWidget(self._browse_btn, 2, 2)

        self._save_btn = QtWidgets.QPushButton("Save Bundle")
        self._save_btn.setIcon(make_icon("save", "#e6edf3", 14))
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(
            lambda: self.save_bundle_requested.emit(self._out_dir_edit.text().strip(), self._cam_id_edit.text().strip())
        )
        svg.addWidget(self._save_btn, 3, 0, 1, 3)

        self._saved_lbl = QtWidgets.QLabel("")
        self._saved_lbl.setWordWrap(True)
        self._saved_lbl.setProperty("role", "hint")
        svg.addWidget(self._saved_lbl, 4, 0, 1, 3)
        rl.addWidget(self._save_card)

        rl.addStretch(1)
        right_scroll.setWidget(right_inner)
        splitter.addWidget(right_scroll)

        splitter.setStretchFactor(0, 12)
        splitter.setStretchFactor(1, 8)
        splitter.setSizes([760, 470])
        layout.addWidget(splitter, 1)
        outer.addWidget(body, 1)

        # Bottom Action Bar (one prominent primary CTA + explicit helper hint)
        bar = QtWidgets.QFrame()
        bar.setProperty("role", "action-bar")
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(20, 12, 20, 12)
        bl.setSpacing(12)

        self._helper_lbl = QtWidgets.QLabel(
            f"Capture at least {MIN_CALIBRATE_SAMPLES} varied frames to enable calibration."
        )
        self._helper_lbl.setProperty("role", "helper")
        bl.addWidget(self._helper_lbl, 1)

        self._test_btn = QtWidgets.QPushButton("Launch Test Mode →")
        self._test_btn.setProperty("success", True)
        self._test_btn.setVisible(False)
        self._test_btn.clicked.connect(self.test_mode_requested.emit)
        bl.addWidget(self._test_btn)

        self._calibrate_btn = QtWidgets.QPushButton("Run Calibration")
        self._calibrate_btn.setProperty("accent", True)
        self._calibrate_btn.setMinimumHeight(38)
        self._calibrate_btn.setEnabled(False)
        self._calibrate_btn.clicked.connect(self.calibrate_requested.emit)
        bl.addWidget(self._calibrate_btn)
        outer.addWidget(bar)

        self._on_pattern_ui_change()

    def _on_pat_toggle(self, checked: bool) -> None:
        self._pat_body.setVisible(checked)
        self._pat_toggle.setIcon(make_icon("chevron_up" if checked else "chevron_down", "#91a0b5", 13))

    def _on_smp_toggle(self, checked: bool) -> None:
        self._sample_table.setVisible(checked)
        self._smp_toggle.setIcon(make_icon("chevron_up" if checked else "chevron_down", "#91a0b5", 13))

    def _on_pattern_ui_change(self) -> None:
        is_charuco = self._pattern_combo.currentData() == PatternType.CHARUCO
        self._marker_lbl.setVisible(is_charuco)
        self._marker_spin.setVisible(is_charuco)
        self._dict_lbl.setVisible(is_charuco)
        self._dict_combo.setVisible(is_charuco)
        self._update_pattern_summary()
        self._emit_pattern()

    def _update_pattern_summary(self) -> None:
        ptype = self._pattern_combo.currentText()
        self._pat_toggle.setText(f"Board && Target ({self._cols_spin.value()}×{self._rows_spin.value()} {ptype.split()[0]})")

    def _emit_pattern(self) -> None:
        self._update_pattern_summary()
        self.pattern_changed.emit(self.get_pattern_config())

    def get_pattern_config(self) -> PatternConfig:
        return PatternConfig(
            pattern_type=self._pattern_combo.currentData(),
            cols=int(self._cols_spin.value()),
            rows=int(self._rows_spin.value()),
            square_size_m=float(self._sq_spin.value()),
            marker_size_m=float(self._marker_spin.value()),
            aruco_dict_name=str(self._dict_combo.currentData() or "4x4_50"),
            distortion_model=self._dist_combo.currentData(),
            blur_threshold=float(self._blur_spin.value()),
            min_diversity_dist=float(self._div_spin.value()),
        )

    def auto_capture_enabled(self) -> bool:
        return bool(self._auto_cap_chk.isChecked()) and (not self._paused)

    def sound_enabled(self) -> bool:
        return bool(self._sound_btn.isChecked())

    def toggle_pause(self) -> None:
        self._paused = not self._paused
        self._pause_btn.setText("Resume" if self._paused else "Pause")
        self._pause_btn.setIcon(make_icon("play" if self._paused else "pause", "#e6edf3", 13))
        if self._paused:
            self._canvas.set_coaching_banner("Auto-capture paused — press Space to resume", "warn")
        else:
            self._canvas.set_coaching_banner("Auto-capture resumed — move target slowly", "info")

    def toggle_grid(self) -> None:
        self._grid_btn.setChecked(not self._grid_btn.isChecked())

    def update_frame(self, bgr: np.ndarray) -> None:
        self._canvas.set_frame(bgr)

    def set_coaching(self, text: str, tone: str = "info") -> None:
        if not self._paused:
            self._canvas.set_coaching_banner(text, tone)

    def notify_capture_accepted(self, sample_num: int) -> None:
        self._canvas.flash_capture_success(450)
        self._canvas.show_toast(f"+1 Sample Captured (#{sample_num})", tone="good", duration_ms=1300)
        if self.sound_enabled():
            QtWidgets.QApplication.beep()

    def notify_capture_rejected(self, reason: str) -> None:
        self._canvas.show_toast(reason, tone="warn", duration_ms=1100)

    def set_footprints(self, quads_norm: List[List[Tuple[float, float]]]) -> None:
        self._canvas.set_footprint_quads(quads_norm)

    def set_detection_status(self, text: str) -> None:
        # Kept for API compatibility; surface concise hint only when needed
        pass

    def set_lock_text(self, text: str) -> None:
        self._lock_badge.setText(text)

    def set_camera_id(self, camera_id: str) -> None:
        self._cam_id_edit.setText(camera_id)

    def set_output_dir(self, path: str) -> None:
        self._out_dir_edit.setText(path)

    def refresh_samples(self, samples: List[SampleRecord], stats: CoverageStats) -> None:
        self._coverage.update_coverage(stats)
        self._sample_count = stats.sample_count
        self._good_enough = stats.good_enough
        self._smp_toggle.setText(f"Captured Samples ({len(samples)})")

        self._sample_table.blockSignals(True)
        self._sample_table.setRowCount(len(samples))
        for row, s in enumerate(samples):
            chk_item = QtWidgets.QTableWidgetItem("")
            chk_item.setCheckState(CheckChecked if s.enabled else CheckUnchecked)
            chk_item.setData(UserRole, s.index)
            self._sample_table.setItem(row, 0, chk_item)
            self._sample_table.setItem(row, 1, QtWidgets.QTableWidgetItem(str(s.index + 1)))
            self._sample_table.setItem(row, 2, QtWidgets.QTableWidgetItem(f"{s.sharpness:.0f}"))
            err_txt = "—" if s.reprojection_error is None else f"{s.reprojection_error:.3f}"
            err_item = QtWidgets.QTableWidgetItem(err_txt)
            if s.reprojection_error is not None:
                err_item.setForeground(QtGui.QColor(
                    "#ef4444" if s.reprojection_error > 1.0 else ("#f59e0b" if s.reprojection_error > 0.5 else "#22c55e")
                ))
            self._sample_table.setItem(row, 3, err_item)

            rm_btn = QtWidgets.QPushButton("✕")
            rm_btn.setProperty("ghost", True)
            rm_btn.setMaximumWidth(30)
            idx = s.index
            rm_btn.clicked.connect(lambda _c=False, i=idx: self.sample_removed.emit(i))
            self._sample_table.setCellWidget(row, 4, rm_btn)

        self._sample_table.resizeColumnToContents(0)
        self._sample_table.resizeColumnToContents(1)
        self._sample_table.resizeColumnToContents(4)
        self._sample_table.blockSignals(False)

        self._update_calibrate_button()

    def _on_sample_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        idx = item.data(UserRole)
        if idx is not None:
            self.sample_toggled.emit(int(idx), item.checkState() == CheckChecked)

    def _update_calibrate_button(self) -> None:
        can_calib = (not self._calibrating) and (self._sample_count >= MIN_CALIBRATE_SAMPLES)
        self._calibrate_btn.setEnabled(can_calib)
        if self._calibrating:
            self._calibrate_btn.setText("Calibrating…")
            self._helper_lbl.setText("Solving lens intrinsics in the background…")
        elif self._sample_count < MIN_CALIBRATE_SAMPLES:
            need = MIN_CALIBRATE_SAMPLES - self._sample_count
            self._calibrate_btn.setText(f"Run Calibration ({self._sample_count}/{MIN_CALIBRATE_SAMPLES})")
            self._helper_lbl.setText(f"Capture {need} more varied frame(s) to unlock Run Calibration.")
        elif self._good_enough:
            self._calibrate_btn.setText(f"Run Calibration ({self._sample_count} samples)")
            self._helper_lbl.setText("Great coverage! Click Run Calibration whenever you're ready.")
        else:
            self._calibrate_btn.setText(f"Run Calibration ({self._sample_count} samples)")
            self._helper_lbl.setText("You can calibrate now, or keep adding frames until all 4 bars turn green.")

    def set_calibrating(self, busy: bool) -> None:
        self._calibrating = busy
        self._update_calibrate_button()

    def trigger_primary_action(self) -> None:
        if self._has_saved and self._test_btn.isVisible():
            self.test_mode_requested.emit()
        elif self._calibrate_btn.isEnabled():
            self.calibrate_requested.emit()

    def show_calibration_result(self, res: Optional[CalibrationResult]) -> None:
        self._has_result = res is not None
        self._quality_card.show_result(res)
        self._save_btn.setEnabled(self._has_result)
        if res is None:
            self._has_saved = False
            self._test_btn.setVisible(False)
            self._saved_lbl.setText("")

    def show_saved_bundle(self, bundle_dir: str) -> None:
        self._has_saved = True
        self._saved_lbl.setText(f"Saved ✓  {bundle_dir}")
        self._saved_lbl.setStyleSheet("color: #22c55e; font-size: 12px;")
        self._test_btn.setVisible(True)
        self._test_btn.setEnabled(True)
        self._helper_lbl.setText("Bundle saved! Click Launch Test Mode to visually confirm distortion removal.")
