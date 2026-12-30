"""Modern Dark & Light Studio themes with clear typography, generous spacing, and accessible contrast."""

from __future__ import annotations

DARK_PALETTE = {
    "bg": "#11161d",
    "surface": "#181f2a",
    "surface_alt": "#1e2734",
    "surface_deep": "#0c1016",
    "border": "#2a3545",
    "border_strong": "#3b4a62",
    "text": "#eaf0f6",
    "text_muted": "#91a0b5",
    "text_subtle": "#64748b",
    "accent": "#3b82f6",
    "accent_hover": "#2563eb",
    "accent_soft": "#162a47",
    "success": "#22c55e",
    "success_bg": "#112b1d",
    "success_text": "#86efac",
    "warn": "#f59e0b",
    "warn_bg": "#33230a",
    "warn_text": "#fde68a",
    "danger": "#ef4444",
    "danger_bg": "#361419",
    "danger_text": "#fca5a5",
}

LIGHT_PALETTE = {
    "bg": "#f3f6fa",
    "surface": "#ffffff",
    "surface_alt": "#eef2f7",
    "surface_deep": "#e6ecf3",
    "border": "#d2dbe6",
    "border_strong": "#b6c4d6",
    "text": "#17202e",
    "text_muted": "#4b5a70",
    "text_subtle": "#77869c",
    "accent": "#2563eb",
    "accent_hover": "#1d4ed8",
    "accent_soft": "#e0ecff",
    "success": "#16a34a",
    "success_bg": "#e7f7ed",
    "success_text": "#14532d",
    "warn": "#d97706",
    "warn_bg": "#fef5e6",
    "warn_text": "#78350f",
    "danger": "#dc2626",
    "danger_bg": "#fdecec",
    "danger_text": "#7f1d1d",
}


def build_stylesheet(mode: str = "dark") -> str:
    c = LIGHT_PALETTE if mode == "light" else DARK_PALETTE
    return f"""
QMainWindow, QDialog {{
    background-color: {c['bg']};
    color: {c['text']};
    font-family: "Inter", "Ubuntu", "DejaVu Sans", "Segoe UI", sans-serif;
    font-size: 13px;
}}
QWidget {{
    color: {c['text']};
    font-family: "Inter", "Ubuntu", "DejaVu Sans", "Segoe UI", sans-serif;
    font-size: 13px;
}}

/* Elevated cards & panels */
QFrame[card="true"] {{
    background-color: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 10px;
}}
QFrame[role="stepper-bar"] {{
    background-color: {c['surface']};
    border-bottom: 1px solid {c['border']};
}}
QFrame[role="action-bar"] {{
    background-color: {c['surface']};
    border-top: 1px solid {c['border']};
}}
QFrame[role="drawer"] {{
    background-color: {c['surface_deep']};
    border-top: 1px solid {c['border']};
}}

QGroupBox {{
    background-color: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 10px;
    margin-top: 10px;
    padding: 12px 10px 8px 10px;
    font-weight: 600;
    color: {c['text']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    background-color: {c['surface']};
    color: {c['accent']};
    border-radius: 4px;
}}

/* Buttons */
QPushButton {{
    background-color: {c['surface_alt']};
    border: 1px solid {c['border_strong']};
    border-radius: 8px;
    padding: 7px 14px;
    color: {c['text']};
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: {c['accent_soft']};
    border-color: {c['accent']};
}}
QPushButton:pressed {{
    background-color: {c['border']};
}}
QPushButton:disabled {{
    background-color: {c['surface']};
    color: {c['text_subtle']};
    border-color: {c['border']};
}}
QPushButton[accent="true"] {{
    background-color: {c['accent']};
    border-color: {c['accent']};
    color: #ffffff;
    padding: 8px 18px;
}}
QPushButton[accent="true"]:hover {{
    background-color: {c['accent_hover']};
    border-color: {c['accent_hover']};
}}
QPushButton[accent="true"]:disabled {{
    background-color: {c['surface_alt']};
    border-color: {c['border']};
    color: {c['text_subtle']};
}}
QPushButton[success="true"] {{
    background-color: {c['success']};
    border-color: {c['success']};
    color: #ffffff;
    padding: 8px 18px;
}}
QPushButton[success="true"]:hover {{
    background-color: #16a34a;
}}
QPushButton[danger="true"] {{
    background-color: {c['danger_bg']};
    border-color: {c['danger']};
    color: {c['danger_text']};
}}
QPushButton[danger="true"]:hover {{
    background-color: {c['danger']};
    color: #ffffff;
}}
QPushButton[ghost="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
    color: {c['text_muted']};
    padding: 5px 10px;
}}
QPushButton[ghost="true"]:hover {{
    background-color: {c['surface_alt']};
    color: {c['text']};
}}
QPushButton[pill="true"] {{
    border-radius: 16px;
    padding: 5px 13px;
    font-size: 12px;
}}
QPushButton[pill="true"]:checked {{
    background-color: {c['accent']};
    border-color: {c['accent']};
    color: #ffffff;
}}
QPushButton[reset-mini="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px;
    min-width: 24px;
    max-width: 24px;
    min-height: 24px;
    max-height: 24px;
}}
QPushButton[reset-mini="true"]:hover {{
    background-color: {c['surface_alt']};
    border-color: {c['border_strong']};
}}

/* Inputs */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
    background-color: {c['surface_deep']};
    border: 1px solid {c['border_strong']};
    border-radius: 7px;
    padding: 6px 10px;
    color: {c['text']};
    selection-background-color: {c['accent']};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {c['accent']};
}}
QComboBox::drop-down {{
    border: none;
    width: 24px;
}}
QComboBox QAbstractItemView {{
    background-color: {c['surface']};
    border: 1px solid {c['border_strong']};
    selection-background-color: {c['accent']};
    selection-color: #ffffff;
    color: {c['text']};
}}

/* Checkboxes */
QCheckBox {{
    spacing: 7px;
    color: {c['text']};
}}

/* Tables */
QTableWidget, QTreeWidget, QListWidget {{
    background-color: {c['surface_deep']};
    border: 1px solid {c['border']};
    border-radius: 8px;
    gridline-color: {c['border']};
    alternate-background-color: {c['surface']};
    selection-background-color: {c['accent_soft']};
    selection-color: {c['text']};
}}
QTableWidget::item {{
    padding: 6px 8px;
}}
QHeaderView::section {{
    background-color: {c['surface_alt']};
    color: {c['text_muted']};
    border: none;
    border-bottom: 1px solid {c['border_strong']};
    border-right: 1px solid {c['border']};
    padding: 7px 9px;
    font-weight: 600;
    font-size: 12px;
}}

/* Scrollbars */
QScrollArea {{
    border: none;
    background-color: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background-color: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {c['border_strong']};
    min-height: 28px;
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover {{
    background: {c['text_subtle']};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

/* Sliders */
QSlider::groove:horizontal {{
    height: 6px;
    background: {c['border']};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {c['accent']};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {c['surface']};
    border: 2px solid {c['accent']};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}}

/* Progress bars */
QProgressBar {{
    border: 1px solid {c['border']};
    border-radius: 7px;
    background-color: {c['surface_deep']};
    text-align: center;
    color: {c['text']};
    font-weight: 700;
    font-size: 11px;
    min-height: 20px;
}}
QProgressBar::chunk {{
    background-color: {c['accent']};
    border-radius: 6px;
}}

/* Splitter handle */
QSplitter::handle {{
    background-color: {c['border']};
    width: 2px;
    margin: 4px 2px;
    border-radius: 1px;
}}
QSplitter::handle:hover {{
    background-color: {c['accent']};
}}

/* Semantic Typography & Badges */
QLabel[role="title"] {{
    font-size: 18px;
    font-weight: 700;
    color: {c['text']};
}}
QLabel[role="section"] {{
    font-size: 14px;
    font-weight: 700;
    color: {c['text']};
}}
QLabel[role="hint"] {{
    color: {c['text_muted']};
    font-size: 12px;
}}
QLabel[role="helper"] {{
    color: {c['text_muted']};
    font-size: 12px;
    font-style: italic;
}}
QLabel[role="badge-ok"] {{
    background-color: {c['success_bg']};
    color: {c['success_text']};
    border: 1px solid {c['success']};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 12px;
}}
QLabel[role="badge-warn"] {{
    background-color: {c['warn_bg']};
    color: {c['warn_text']};
    border: 1px solid {c['warn']};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 12px;
}}
QLabel[role="badge-err"] {{
    background-color: {c['danger_bg']};
    color: {c['danger_text']};
    border: 1px solid {c['danger']};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 12px;
}}
QLabel[role="badge-info"] {{
    background-color: {c['accent_soft']};
    color: {c['text']};
    border: 1px solid {c['accent']};
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 600;
    font-size: 12px;
}}
QLabel[role="status-pill"] {{
    background-color: {c['surface_alt']};
    border: 1px solid {c['border']};
    border-radius: 14px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
    color: {c['text']};
}}
"""


# Default stylesheet constant kept for backwards compatibility
DARK_STYLESHEET = build_stylesheet("dark")
LIGHT_STYLESHEET = build_stylesheet("light")
