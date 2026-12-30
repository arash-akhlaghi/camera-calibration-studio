"""Visual Stepper Header replacing plain tabs, with live camera health pill and theme toggle."""

from __future__ import annotations

from typing import List

from ..qt_compat import QSize, QtGui, QtWidgets, Signal
from .icons import make_icon
from .theme import DARK_PALETTE, LIGHT_PALETTE


STEP_TITLES = [
    ("1", "Connect"),
    ("2", "Tune"),
    ("3", "Calibrate"),
    ("4", "Test"),
]


class StepperHeader(QtWidgets.QFrame):
    """Top studio bar: Brand | 1. Connect → 2. Tune → 3. Calibrate → 4. Test | Camera Pill | Theme."""

    step_clicked = Signal(int)
    theme_toggle_requested = Signal()

    def __init__(self, theme_mode: str = "dark", parent=None):
        super().__init__(parent)
        self.setProperty("role", "stepper-bar")
        self._theme = theme_mode
        self._active = 0
        self._enabled = [True, False, False, True]
        self._completed = [False, False, False, False]
        self._lock_reasons = ["", "Connect a camera first", "Verify parameters in Step 2 first", ""]
        self._buttons: List[QtWidgets.QPushButton] = []
        self._arrows: List[QtWidgets.QLabel] = []

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(10)

        # Brand emblem + title
        brand_wrap = QtWidgets.QHBoxLayout()
        brand_wrap.setSpacing(8)
        self._logo = QtWidgets.QLabel()
        self._logo.setPixmap(make_icon("camera", "#38bdf8", 22).pixmap(22, 22))
        brand_wrap.addWidget(self._logo)
        self._title = QtWidgets.QLabel("<b>Calibration Studio</b>")
        self._title.setStyleSheet("font-size: 14px; letter-spacing: 0.2px;")
        brand_wrap.addWidget(self._title)
        layout.addLayout(brand_wrap)

        layout.addStretch(1)

        # Visual stepper pills
        steps_row = QtWidgets.QHBoxLayout()
        steps_row.setSpacing(6)
        for idx, (num, label) in enumerate(STEP_TITLES):
            btn = QtWidgets.QPushButton(f"{num}. {label}")
            btn.setCheckable(False)
            btn.setIconSize(QSize(14, 14))
            btn.setCursor(QtWidgets.QPushButton().cursor())
            btn.clicked.connect(lambda _c=False, i=idx: self._on_btn(i))
            self._buttons.append(btn)
            steps_row.addWidget(btn)
            if idx < len(STEP_TITLES) - 1:
                arr = QtWidgets.QLabel("→")
                arr.setProperty("role", "hint")
                self._arrows.append(arr)
                steps_row.addWidget(arr)
        layout.addLayout(steps_row)

        layout.addStretch(1)

        # Subtle camera health pill (Green / Amber / Red dot + name + FPS)
        self._pill = QtWidgets.QLabel("●  No camera")
        self._pill.setProperty("role", "status-pill")
        self._pill.setMinimumWidth(150)
        layout.addWidget(self._pill)

        # Light / Dark Studio toggle
        self._theme_btn = QtWidgets.QPushButton()
        self._theme_btn.setProperty("ghost", True)
        self._theme_btn.setToolTip("Toggle Light / Dark studio theme")
        self._theme_btn.setFixedSize(34, 34)
        self._theme_btn.clicked.connect(self.theme_toggle_requested.emit)
        layout.addWidget(self._theme_btn)

        self._refresh_styles()

    def _on_btn(self, idx: int) -> None:
        if self._enabled[idx]:
            self.step_clicked.emit(idx)

    def set_theme(self, mode: str) -> None:
        self._theme = mode
        self._refresh_styles()

    def set_state(
        self,
        active_index: int,
        enabled: List[bool],
        completed: List[bool],
        lock_reasons: List[str] | None = None,
    ) -> None:
        self._active = active_index
        self._enabled = list(enabled)
        self._completed = list(completed)
        if lock_reasons is not None:
            self._lock_reasons = list(lock_reasons)
        self._refresh_styles()

    def set_camera_status(self, name: str, fps: float = 0.0, health: str = "idle") -> None:
        """health: 'ok' (green), 'warn' (amber), 'err' (red), 'idle' (gray)."""
        dot_color = {
            "ok": "#22c55e",
            "warn": "#f59e0b",
            "err": "#ef4444",
            "idle": "#64748b",
        }.get(health, "#64748b")
        short = name if len(name) <= 22 else name[:20] + "…"
        if health == "idle":
            self._pill.setText(f"<span style='color:{dot_color};'>●</span>  No camera")
        elif fps > 0:
            self._pill.setText(f"<span style='color:{dot_color};'>●</span>  {short} · {fps:.0f} fps")
        else:
            self._pill.setText(f"<span style='color:{dot_color};'>●</span>  {short}")

    def _refresh_styles(self) -> None:
        pal = LIGHT_PALETTE if self._theme == "light" else DARK_PALETTE
        self._theme_btn.setIcon(make_icon("sun" if self._theme == "dark" else "moon", pal["text_muted"], 18))

        for i, btn in enumerate(self._buttons):
            num, label = STEP_TITLES[i]
            if i == self._active:
                btn.setText(f"{num}. {label}")
                btn.setIcon(make_icon("check", "#ffffff", 13) if self._completed[i] else QtGui.QIcon())
                btn.setEnabled(True)
                btn.setToolTip(f"Current step: {label}")
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {pal['accent']}; color: #ffffff; "
                    f"border: 1.5px solid {pal['accent']}; border-radius: 17px; "
                    f"padding: 6px 15px; font-weight: 700; font-size: 12px; }}"
                )
            elif self._completed[i]:
                btn.setText(f"{num}. {label}")
                btn.setIcon(make_icon("check", pal["success"], 14))
                btn.setEnabled(self._enabled[i])
                btn.setToolTip(f"Completed — click to return to {label}")
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {pal['success_bg']}; color: {pal['success_text']}; "
                    f"border: 1px solid {pal['success']}; border-radius: 17px; "
                    f"padding: 6px 14px; font-weight: 600; font-size: 12px; }}"
                    f"QPushButton:hover {{ border-width: 1.5px; }}"
                )
            elif self._enabled[i]:
                btn.setText(f"{num}. {label}")
                btn.setIcon(QtGui.QIcon())
                btn.setEnabled(True)
                btn.setToolTip(f"Go to {label}")
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {pal['surface_alt']}; color: {pal['text']}; "
                    f"border: 1px solid {pal['border_strong']}; border-radius: 17px; "
                    f"padding: 6px 14px; font-weight: 600; font-size: 12px; }}"
                    f"QPushButton:hover {{ border-color: {pal['accent']}; }}"
                )
            else:
                btn.setText(f"{num}. {label}")
                btn.setIcon(make_icon("lock", pal["text_subtle"], 12))
                btn.setEnabled(False)
                btn.setToolTip(self._lock_reasons[i] or "Complete previous step to unlock")
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: transparent; color: {pal['text_subtle']}; "
                    f"border: 1px dashed {pal['border']}; border-radius: 17px; "
                    f"padding: 6px 14px; font-weight: 600; font-size: 12px; }}"
                )
