"""Step 4: Intuitive Post-Calibration Test Mode defaulting to interactive Split-Slider."""

from __future__ import annotations

import os
from typing import List, Optional

from ..models import CameraInfoSnapshot, StreamTelemetry, VerificationRow, VerificationStatus
from ..qt_compat import QtCore, QtGui, QtWidgets, Signal
from .icons import make_icon
from .verify_dialog import populate_verification_table
from .video_canvas import VideoCanvas


class TestStepWidget(QtWidgets.QWidget):
    relaunch_test_requested = Signal()
    load_bundle_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._toggle_show_rect = True
        self._bundle_dir = ""
        self._bundle_ready = False

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(18, 14, 18, 10)
        layout.setSpacing(10)

        # Header + Open Saved Bundle
        hdr = QtWidgets.QHBoxLayout()
        tcol = QtWidgets.QVBoxLayout()
        tcol.setSpacing(2)
        t = QtWidgets.QLabel("Verify Calibrated Output")
        t.setProperty("role", "title")
        sub = QtWidgets.QLabel(
            "Drag the slider across the image and toggle Grid Lines to confirm straight edges are no longer curved."
        )
        sub.setProperty("role", "hint")
        tcol.addWidget(t)
        tcol.addWidget(sub)
        hdr.addLayout(tcol, 1)

        self._load_bundle_btn = QtWidgets.QPushButton("Open Bundle…")
        self._load_bundle_btn.setProperty("ghost", True)
        self._load_bundle_btn.setIcon(make_icon("folder", "#91a0b5", 14))
        self._load_bundle_btn.clicked.connect(self.load_bundle_requested.emit)
        hdr.addWidget(self._load_bundle_btn)

        self._open_folder_btn = QtWidgets.QPushButton("Open Saved Folder")
        self._open_folder_btn.setIcon(make_icon("folder", "#e6edf3", 14))
        self._open_folder_btn.setEnabled(False)
        self._open_folder_btn.clicked.connect(self._open_saved_folder)
        hdr.addWidget(self._open_folder_btn)
        layout.addLayout(hdr)

        # Compact Calibration Status Card
        self._status_card = QtWidgets.QFrame()
        self._status_card.setProperty("card", True)
        scl = QtWidgets.QHBoxLayout(self._status_card)
        scl.setContentsMargins(14, 10, 14, 10)
        scl.setSpacing(12)
        self._status_icon = QtWidgets.QLabel()
        self._status_icon.setPixmap(make_icon("camera", "#91a0b5", 22).pixmap(22, 22))
        scl.addWidget(self._status_icon)
        sc_txt = QtWidgets.QVBoxLayout()
        sc_txt.setSpacing(2)
        self._status_title = QtWidgets.QLabel("<b>No calibration bundle loaded yet</b>")
        self._status_detail = QtWidgets.QLabel("Complete Step 3 or click Open Bundle… to inspect a saved calibration.")
        self._status_detail.setProperty("role", "hint")
        self._status_detail.setWordWrap(True)
        sc_txt.addWidget(self._status_title)
        sc_txt.addWidget(self._status_detail)
        scl.addLayout(sc_txt, 1)
        self._rms_pill = QtWidgets.QLabel("")
        self._rms_pill.setProperty("role", "status-pill")
        self._rms_pill.setVisible(False)
        scl.addWidget(self._rms_pill)
        layout.addWidget(self._status_card)

        # Dominant Interactive Split-Slider Preview
        self._canvas = VideoCanvas("Click Launch Test Mode to compare Before (Raw) vs After (Rectified)")
        self._canvas.set_labels("BEFORE · RAW", "AFTER · RECTIFIED")
        self._canvas.set_view_mode("split")
        self._canvas.set_show_grid(True)
        layout.addWidget(self._canvas, 1)

        # Clean pill toolbar directly under preview
        tb = QtWidgets.QHBoxLayout()
        tb.setSpacing(8)

        self._split_btn = QtWidgets.QPushButton("Split")
        self._split_btn.setProperty("pill", True)
        self._split_btn.setCheckable(True)
        self._split_btn.setChecked(True)
        self._split_btn.setIcon(make_icon("split", "#e6edf3", 13))
        self._split_btn.clicked.connect(lambda: self._set_mode("split"))

        self._sbs_btn = QtWidgets.QPushButton("Side-by-Side")
        self._sbs_btn.setProperty("pill", True)
        self._sbs_btn.setCheckable(True)
        self._sbs_btn.setIcon(make_icon("side_by_side", "#e6edf3", 13))
        self._sbs_btn.clicked.connect(lambda: self._set_mode("side_by_side"))

        self._toggle_btn = QtWidgets.QPushButton("Rectified Only")
        self._toggle_btn.setProperty("pill", True)
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.clicked.connect(self._on_toggle_view)

        self._grid_btn = QtWidgets.QPushButton("Grid Lines")
        self._grid_btn.setProperty("pill", True)
        self._grid_btn.setCheckable(True)
        self._grid_btn.setChecked(True)
        self._grid_btn.setIcon(make_icon("grid", "#e6edf3", 13))
        self._grid_btn.setToolTip("Toggle straight-line grid overlay (G).")
        self._grid_btn.toggled.connect(self._canvas.set_show_grid)

        self._live_rms_btn = QtWidgets.QPushButton("Live Board Check")
        self._live_rms_btn.setProperty("pill", True)
        self._live_rms_btn.setCheckable(True)
        self._live_rms_btn.setToolTip("Hold the calibration board in view to measure live reprojection error.")

        tb.addWidget(self._split_btn)
        tb.addWidget(self._sbs_btn)
        tb.addWidget(self._toggle_btn)
        tb.addWidget(self._grid_btn)
        tb.addWidget(self._live_rms_btn)
        tb.addStretch(1)

        tb.addWidget(QtWidgets.QLabel("Edge Crop:"))
        self._alpha_slider = QtWidgets.QSlider()
        self._alpha_slider.setOrientation(QtCore.Qt.Horizontal)
        self._alpha_slider.setRange(0, 100)
        self._alpha_slider.setValue(0)
        self._alpha_slider.setMaximumWidth(110)
        self._alpha_slider.setToolTip("0 = crop black curved edges, 1 = keep all original pixels.")
        self._alpha_lbl = QtWidgets.QLabel("0%")
        self._alpha_lbl.setMinimumWidth(34)
        self._alpha_slider.valueChanged.connect(lambda v: self._alpha_lbl.setText(f"{v}%"))
        tb.addWidget(self._alpha_slider)
        tb.addWidget(self._alpha_lbl)
        layout.addLayout(tb)

        # Collapsible parameter readback audit (collapsed unless issues appear)
        self._audit_toggle = QtWidgets.QPushButton("Parameter Verification Readback")
        self._audit_toggle.setProperty("ghost", True)
        self._audit_toggle.setCheckable(True)
        self._audit_toggle.setIcon(make_icon("chevron_down", "#91a0b5", 13))
        self._audit_toggle.toggled.connect(self._on_audit_toggled)
        self._audit_toggle.setVisible(False)
        layout.addWidget(self._audit_toggle)

        self._audit_table = QtWidgets.QTableWidget()
        self._audit_table.setMaximumHeight(160)
        self._audit_table.setVisible(False)
        layout.addWidget(self._audit_table)

        outer.addWidget(body, 1)

        # Bottom Action Bar
        bar = QtWidgets.QFrame()
        bar.setProperty("role", "action-bar")
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(20, 12, 20, 12)
        bl.setSpacing(12)

        self._helper_lbl = QtWidgets.QLabel("Save a calibration in Step 3 or open an existing bundle to test it.")
        self._helper_lbl.setProperty("role", "helper")
        bl.addWidget(self._helper_lbl, 1)

        self._relaunch_btn = QtWidgets.QPushButton("Launch Test Mode")
        self._relaunch_btn.setProperty("accent", True)
        self._relaunch_btn.setIcon(make_icon("play", "#ffffff", 14))
        self._relaunch_btn.setMinimumHeight(38)
        self._relaunch_btn.setEnabled(False)
        self._relaunch_btn.clicked.connect(self.relaunch_test_requested.emit)
        bl.addWidget(self._relaunch_btn)
        outer.addWidget(bar)

    def _set_mode(self, mode: str) -> None:
        self._split_btn.setChecked(mode == "split")
        self._sbs_btn.setChecked(mode == "side_by_side")
        self._toggle_btn.setChecked(mode == "toggle")
        if mode == "toggle":
            self._canvas.set_view_mode("toggle_rect" if self._toggle_show_rect else "toggle_raw")
        else:
            self._canvas.set_view_mode(mode)

    def _on_toggle_view(self) -> None:
        if self._toggle_btn.isChecked() and self._split_btn.isChecked() is False and self._sbs_btn.isChecked() is False:
            self._toggle_show_rect = not self._toggle_show_rect
        else:
            self._toggle_show_rect = True
        self._toggle_btn.setText("Rectified Only" if self._toggle_show_rect else "Raw Only")
        self._set_mode("toggle")

    def toggle_grid(self) -> None:
        self._grid_btn.setChecked(not self._grid_btn.isChecked())

    def _on_audit_toggled(self, checked: bool) -> None:
        self._audit_table.setVisible(checked)
        self._audit_toggle.setIcon(make_icon("chevron_up" if checked else "chevron_down", "#91a0b5", 13))

    def _open_saved_folder(self) -> None:
        if self._bundle_dir and os.path.isdir(self._bundle_dir):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self._bundle_dir))

    def alpha_value(self) -> float:
        return self._alpha_slider.value() / 100.0

    def live_rms_enabled(self) -> bool:
        return bool(self._live_rms_btn.isChecked())

    def set_bundle_ready(self, ready: bool, summary: str = "", bundle_dir: str = "") -> None:
        self._bundle_ready = ready
        self._relaunch_btn.setEnabled(ready)
        if bundle_dir:
            self._bundle_dir = bundle_dir
            self._open_folder_btn.setEnabled(os.path.isdir(bundle_dir))
        if summary:
            self._status_title.setText("<b>Calibration Bundle Ready</b>")
            self._status_detail.setText(summary)
            self._status_icon.setPixmap(make_icon("check", "#22c55e", 22).pixmap(22, 22))
            self._helper_lbl.setText("Click Launch Test Mode to relaunch the camera with saved settings & calibration.")

    def set_busy(self, busy: bool) -> None:
        self._relaunch_btn.setEnabled((not busy) and self._bundle_ready)
        self._load_bundle_btn.setEnabled(not busy)
        if busy:
            self._helper_lbl.setText("Relaunching camera with saved calibration and parameters…")
        elif self._bundle_ready:
            self._helper_lbl.setText("Test Mode ready. Drag the divider on the preview to inspect distortion removal.")

    def update_pair(self, raw_bgr, rect_bgr) -> None:
        self._canvas.set_pair(raw_bgr, rect_bgr)

    def set_live_rms(self, rmse: Optional[float]) -> None:
        if rmse is None:
            self._rms_pill.setVisible(self.live_rms_enabled())
            self._rms_pill.setText("Hold board in view…")
        else:
            col = "#22c55e" if rmse < 0.6 else ("#f59e0b" if rmse < 1.2 else "#ef4444")
            self._rms_pill.setVisible(True)
            self._rms_pill.setText(f"<span style='color:{col};'>●</span>  Live error: {rmse:.2f} px")

    def update_audit_table(self, rows: List[VerificationRow]) -> None:
        if not rows:
            self._audit_toggle.setVisible(False)
            self._audit_table.setVisible(False)
            return
        populate_verification_table(self._audit_table, rows)
        bad = sum(1 for r in rows if r.status in (VerificationStatus.MISMATCH, VerificationStatus.ERROR, VerificationStatus.CLAMPED))
        self._audit_toggle.setVisible(True)
        if bad > 0:
            self._audit_toggle.setText(f"Parameter Verification — {bad} item(s) to review ({len(rows)} total)")
            self._audit_toggle.setChecked(True)
        else:
            self._audit_toggle.setText(f"All {len(rows)} saved parameters verified ✓ (click to inspect)")
            self._audit_toggle.setChecked(False)

    def update_telemetry(
        self,
        t: StreamTelemetry,
        saved_ci: Optional[CameraInfoSnapshot],
        live_ci: CameraInfoSnapshot,
    ) -> None:
        if saved_ci is None or not saved_ci.is_populated:
            return

        if not live_ci.is_populated:
            if t.image_topic.startswith("direct://"):
                self._status_icon.setPixmap(make_icon("check", "#22c55e", 22).pixmap(22, 22))
                self._status_title.setText("<b style='color:#22c55e;'>Calibration Active (Direct OpenCV/V4L2)</b>")
                self._status_detail.setText(
                    f"Rectifying live {t.width}×{t.height} stream from your saved calibration YAML ({saved_ci.distortion_model})."
                )
            else:
                self._status_icon.setPixmap(make_icon("warning", "#f59e0b", 22).pixmap(22, 22))
                self._status_title.setText("<b style='color:#f59e0b;'>Rectifying Locally from Saved YAML</b>")
                self._status_detail.setText("Camera stream did not publish calibration info; using your saved YAML file.")
        else:
            k_diff = max(abs(a - b) for a, b in zip(saved_ci.k, live_ci.k))
            d_diff = max((abs(a - b) for a, b in zip(saved_ci.d, live_ci.d)), default=0.0) if len(saved_ci.d) == len(live_ci.d) else 999.0
            if k_diff < 1e-2 and d_diff < 1e-3:
                self._status_icon.setPixmap(make_icon("check", "#22c55e", 22).pixmap(22, 22))
                self._status_title.setText("<b style='color:#22c55e;'>Calibration Active & Verified</b>")
                self._status_detail.setText(
                    f"Camera is actively publishing your saved {saved_ci.width}×{saved_ci.height} intrinsics."
                )
            else:
                self._status_icon.setPixmap(make_icon("warning", "#f59e0b", 22).pixmap(22, 22))
                self._status_title.setText("<b style='color:#f59e0b;'>Rectifying Locally from Saved YAML</b>")
                self._status_detail.setText(
                    "Hardware driver publishes factory intrinsics instead of camera_info_url; preview below uses your newly saved YAML."
                )

    def trigger_primary_action(self) -> None:
        if self._relaunch_btn.isEnabled():
            self.relaunch_test_requested.emit()
