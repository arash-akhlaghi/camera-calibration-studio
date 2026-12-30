"""Post-calibration Quality Summary Card & Per-Sample Reprojection Error Bar Chart."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..models import CalibrationResult
from ..qt_compat import Antialiasing, DashLine, NoPen, QtGui, QtWidgets, Signal
from .icons import make_icon


def quality_grade(rms_error: float, sample_count: int) -> Tuple[str, str, str]:
    """Return `(grade_label, badge_role, short_advice)` from RMS error & sample count."""
    if sample_count < 8:
        return "Needs More Samples", "badge-warn", "Add more diverse angles/edges for rock-solid intrinsics."
    if rms_error < 0.35:
        return "Excellent", "badge-ok", "Sub-pixel accuracy — ready for precision robotics & 3D vision."
    if rms_error < 0.65:
        return "Good", "badge-ok", "Solid calibration. You can optionally remove red spikes to tighten RMS."
    if rms_error < 1.1:
        return "Fair", "badge-warn", "Try removing the highest-error frames or adding tilted views."
    return "Needs Review", "badge-err", "High error detected — remove outliers or recapture with sharper focus."


class ErrorBarChart(QtWidgets.QWidget):
    """Compact horizontal bar chart visualizing per-sample RMSE with RMS threshold line."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(74)
        self.setMaximumHeight(96)
        self._errors: List[Tuple[int, float]] = []
        self._rms: float = 0.0

    def set_data(self, errors: List[Tuple[int, float]], rms: float) -> None:
        self._errors = list(errors)
        self._rms = float(rms)
        self.update()

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(Antialiasing, True)
        r = self.rect().adjusted(1, 1, -1, -1)
        p.fillRect(r, QtGui.QColor("#0d1219"))
        p.setPen(QtGui.QColor("#2a3545"))
        p.drawRoundedRect(r, 6, 6)

        if not self._errors:
            p.setPen(QtGui.QColor("#64748b"))
            p.drawText(r, 0x84, "Per-sample error chart appears after calibration.")
            p.end()
            return

        inner = r.adjusted(10, 18, -10, -14)
        max_e = max(max(e for _, e in self._errors), self._rms * 1.4, 0.8)
        n = len(self._errors)
        gap = 3.0 if n <= 24 else 1.5
        bar_w = max(3.0, (inner.width() - gap * (n - 1)) / float(n))

        p.setPen(NoPen)
        for i, (s_idx, err) in enumerate(self._errors):
            frac = min(1.0, err / max_e)
            bh = max(3.0, frac * inner.height())
            x = inner.x() + i * (bar_w + gap)
            y = inner.bottom() - bh
            if err > max(1.0, self._rms * 1.5):
                color = QtGui.QColor("#ef4444")
            elif err > max(0.55, self._rms * 1.2):
                color = QtGui.QColor("#f59e0b")
            else:
                color = QtGui.QColor("#22c55e")
            p.fillRect(int(round(x)), int(round(y)), int(round(bar_w)), int(round(bh)), color)

        # Dashed mean RMS line
        rms_y = inner.bottom() - int(round(min(1.0, self._rms / max_e) * inner.height()))
        pen = QtGui.QPen(QtGui.QColor("#38bdf8"), 1.2, DashLine)
        p.setPen(pen)
        p.drawLine(inner.x(), rms_y, inner.right(), rms_y)

        p.setPen(QtGui.QColor("#91a0b5"))
        p.drawText(r.x() + 10, r.y() + 13, f"Per-frame error (max {max(e for _, e in self._errors):.2f} px)")
        p.setPen(QtGui.QColor("#38bdf8"))
        p.drawText(r.adjusted(10, 2, -10, 0), 0x02 | 0x20, f"RMS {self._rms:.2f} px")
        p.end()


class QualitySummaryCard(QtWidgets.QFrame):
    """Human-readable post-calibration grade card with chart and one-click outlier cleanup."""

    auto_remove_outliers_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        top = QtWidgets.QHBoxLayout()
        self._grade_badge = QtWidgets.QLabel("Not calibrated yet")
        self._grade_badge.setProperty("role", "hint")
        top.addWidget(self._grade_badge)
        top.addStretch(1)
        self._rms_lbl = QtWidgets.QLabel("")
        self._rms_lbl.setStyleSheet("font-weight: 700; font-size: 13px;")
        top.addWidget(self._rms_lbl)
        layout.addLayout(top)

        self._advice_lbl = QtWidgets.QLabel("Collect diverse target poses across the frame, then run calibration.")
        self._advice_lbl.setWordWrap(True)
        self._advice_lbl.setProperty("role", "hint")
        layout.addWidget(self._advice_lbl)

        self._chart = ErrorBarChart()
        layout.addWidget(self._chart)

        self._intrinsics_lbl = QtWidgets.QLabel("")
        self._intrinsics_lbl.setProperty("role", "hint")
        self._intrinsics_lbl.setWordWrap(True)
        layout.addWidget(self._intrinsics_lbl)

        self._outlier_btn = QtWidgets.QPushButton("Remove Worst Outliers && Recalibrate")
        self._outlier_btn.setIcon(make_icon("sparkles", "#e6edf3", 14))
        self._outlier_btn.setToolTip("Automatically disables the worst reprojection-error frame(s) and re-runs calibration.")
        self._outlier_btn.setEnabled(False)
        self._outlier_btn.clicked.connect(self.auto_remove_outliers_requested.emit)
        layout.addWidget(self._outlier_btn)

    def show_result(self, res: Optional[CalibrationResult]) -> None:
        if res is None:
            self._grade_badge.setText("Not calibrated yet")
            self._grade_badge.setProperty("role", "hint")
            self._grade_badge.style().unpolish(self._grade_badge)
            self._grade_badge.style().polish(self._grade_badge)
            self._rms_lbl.setText("")
            self._advice_lbl.setText("Collect diverse target poses across the frame, then click Run Calibration.")
            self._intrinsics_lbl.setText("")
            self._chart.set_data([], 0.0)
            self._outlier_btn.setEnabled(False)
            return

        grade, role, advice = quality_grade(res.rms_error, res.sample_count)
        self._grade_badge.setText(grade)
        self._grade_badge.setProperty("role", role)
        self._grade_badge.style().unpolish(self._grade_badge)
        self._grade_badge.style().polish(self._grade_badge)
        self._rms_lbl.setText(f"RMS {res.rms_error:.3f} px · {res.sample_count} samples")
        self._advice_lbl.setText(advice)
        k = res.camera_matrix
        self._intrinsics_lbl.setText(
            f"Focal: fx={k[0,0]:.1f}, fy={k[1,1]:.1f}  |  Center: ({k[0,2]:.1f}, {k[1,2]:.1f})  |  {res.distortion_model}"
        )
        self._chart.set_data(res.per_sample_errors, res.rms_error)
        self._outlier_btn.setEnabled(res.sample_count >= 7)
