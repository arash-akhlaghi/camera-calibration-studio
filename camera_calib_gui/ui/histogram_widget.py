"""Live luminance histogram paired with a plain-language Lighting & Image Health badge."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..qt_compat import Antialiasing, NoPen, QtGui, QtWidgets


def assess_lighting_health(
    mean_luma: float,
    under_pct: float,
    over_pct: float,
    has_signal: bool = True,
) -> Tuple[str, str]:
    """Return `(plain_language_message, badge_role)` for human-friendly feedback."""
    if not has_signal:
        return "Waiting for video signal", "hint"
    if over_pct > 10.0:
        return "Overexposed — lower exposure or gain", "badge-err"
    if over_pct > 5.0:
        return "Slightly bright — highlights clipping", "badge-warn"
    if under_pct > 25.0 or mean_luma < 40:
        return "Too dark — raise exposure or add light", "badge-err"
    if under_pct > 12.0 or mean_luma < 65:
        return "Dim scene — consider brighter light", "badge-warn"
    if mean_luma > 205:
        return "Very bright — reduce exposure slightly", "badge-warn"
    return "Lighting OK — balanced exposure", "badge-ok"


class _HistBars(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(60)
        self.setMaximumHeight(72)
        self._hist: Optional[np.ndarray] = None
        self._under_pct = 0.0
        self._over_pct = 0.0

    def update_data(self, hist: Optional[np.ndarray], under_pct: float, over_pct: float) -> None:
        self._hist = hist
        self._under_pct = under_pct
        self._over_pct = over_pct
        self.update()

    def paintEvent(self, event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(Antialiasing, True)
        r = self.rect().adjusted(0, 0, -1, -1)
        p.fillRect(r, QtGui.QColor("#0d1219"))
        p.setPen(QtGui.QColor("#2a3545"))
        p.drawRoundedRect(r, 6, 6)

        if self._hist is None or self._hist.size == 0:
            p.setPen(QtGui.QColor("#64748b"))
            p.drawText(r, 0x84, "Exposure distribution")
            p.end()
            return

        inner = r.adjusted(6, 6, -6, -6)
        max_val = float(np.max(self._hist)) or 1.0
        n = int(self._hist.size)
        bar_w = inner.width() / float(n)
        p.setPen(NoPen)
        for i in range(n):
            v = float(self._hist[i]) / max_val
            bh = max(1.0, v * inner.height())
            x = inner.x() + i * bar_w
            y = inner.bottom() - bh
            if i <= 1 and self._under_pct > 10.0:
                color = QtGui.QColor("#38bdf8")
            elif i >= n - 2 and self._over_pct > 5.0:
                color = QtGui.QColor("#ef4444")
            else:
                color = QtGui.QColor("#60a5fa")
            p.fillRect(int(x), int(y), max(1, int(bar_w)), int(bh), color)
        p.end()


class HistogramWidget(QtWidgets.QFrame):
    """Card displaying a clean Lighting Health badge alongside the live exposure histogram."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("card", True)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(14)

        left = QtWidgets.QVBoxLayout()
        left.setSpacing(4)
        self._health_badge = QtWidgets.QLabel("Waiting for video signal")
        self._health_badge.setProperty("role", "hint")
        left.addWidget(self._health_badge)

        self._stats_lbl = QtWidgets.QLabel("Brightness: —   ·   Shadows: —   ·   Highlights: —")
        self._stats_lbl.setProperty("role", "hint")
        left.addWidget(self._stats_lbl)
        layout.addLayout(left, 2)

        self._bars = _HistBars()
        layout.addWidget(self._bars, 3)

    def update_histogram(
        self,
        hist: Optional[np.ndarray],
        under_pct: float,
        over_pct: float,
        mean_luma: float,
    ) -> None:
        has_sig = hist is not None and hist.size > 0
        msg, role = assess_lighting_health(mean_luma, under_pct, over_pct, has_signal=has_sig)
        self._health_badge.setText(msg)
        self._health_badge.setProperty("role", role)
        self._health_badge.style().unpolish(self._health_badge)
        self._health_badge.style().polish(self._health_badge)
        if has_sig:
            self._stats_lbl.setText(
                f"Avg: {mean_luma:.0f}/255   ·   Dark clip: {under_pct:.1f}%   ·   Bright clip: {over_pct:.1f}%"
            )
        self._bars.update_data(hist, under_pct, over_pct)
