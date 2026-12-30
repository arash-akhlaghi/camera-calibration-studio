"""Clean, approachable X / Y / Size / Skew coverage progress bars with live coaching summary."""

from __future__ import annotations

from ..models import CoverageStats
from ..qt_compat import QtWidgets


class CoverageBarsWidget(QtWidgets.QWidget):
    """Displays X, Y, Size, Skew bars turning emerald at 100%, sample counter, and plain-language hint."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)

        self._bars = {}
        self._hints = {}
        specs = [
            ("X", "Left ↔ Right", "Move target toward both left and right edges"),
            ("Y", "Top ↕ Bottom", "Move target toward both top and bottom edges"),
            ("Size", "Near ↔ Far", "Move target closer to fill more of the frame"),
            ("Skew", "Tilt angle", "Tilt target ~30° left/right and up/down"),
        ]
        for row, (key, subtitle, tip) in enumerate(specs):
            name_lbl = QtWidgets.QLabel(f"<b>{key}</b> <span style='color:#7c8ba1; font-size:11px;'>{subtitle}</span>")
            name_lbl.setToolTip(tip)
            name_lbl.setMinimumWidth(98)
            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat("%p%")
            bar.setToolTip(tip)
            grid.addWidget(name_lbl, row, 0)
            grid.addWidget(bar, row, 1)
            self._bars[key] = bar
            self._hints[key] = tip

        layout.addLayout(grid)

        self._meta_lbl = QtWidgets.QLabel("Captured frames: <b>0</b>")
        self._meta_lbl.setProperty("role", "hint")
        layout.addWidget(self._meta_lbl)

    def _style_bar(self, bar: QtWidgets.QProgressBar, pct: int) -> None:
        if pct >= 100:
            chunk = "#22c55e"
        elif pct >= 55:
            chunk = "#3b82f6"
        else:
            chunk = "#f59e0b"
        bar.setStyleSheet(
            f"QProgressBar {{ border: 1px solid #2a3545; border-radius: 7px; "
            f"background-color: #0d1219; text-align: center; color: #f8fafc; font-weight: 700; min-height: 20px; }}"
            f"QProgressBar::chunk {{ background-color: {chunk}; border-radius: 6px; }}"
        )

    def update_coverage(self, stats: CoverageStats) -> None:
        for name, prog in (
            ("X", stats.x_progress),
            ("Y", stats.y_progress),
            ("Size", stats.size_progress),
            ("Skew", stats.skew_progress),
        ):
            pct = int(round(max(0.0, min(1.0, prog)) * 100))
            bar = self._bars[name]
            bar.setValue(pct)
            self._style_bar(bar, pct)

        ready = "  ·  <span style='color:#22c55e; font-weight:700;'>Ready to calibrate ✓</span>" if stats.good_enough else ""
        self._meta_lbl.setText(f"Captured frames: <b>{stats.sample_count}</b>{ready}")
