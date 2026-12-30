"""Unified compatibility layer supporting both PySide6 and PyQt5.

Prefers PySide6 unless QT_API=PyQt5 is set, and transparently falls back to PyQt5
(which ships cleanly with Ubuntu system Python + ROS 2 Jazzy packages).
"""

from __future__ import annotations

import os

_preferred = os.environ.get("QT_API", "").strip().lower()
QT_BINDING = ""

def _load_pyside6():
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Signal, Slot, Qt, QTimer, QThread, QSize, QPoint, QPointF, QRect, QRectF, QObject
    return "PySide6", QtCore, QtGui, QtWidgets, Signal, Slot, Qt, QTimer, QThread, QSize, QPoint, QPointF, QRect, QRectF, QObject

def _load_pyqt5():
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtCore import pyqtSignal as Signal, pyqtSlot as Slot, Qt, QTimer, QThread, QSize, QPoint, QPointF, QRect, QRectF, QObject
    return "PyQt5", QtCore, QtGui, QtWidgets, Signal, Slot, Qt, QTimer, QThread, QSize, QPoint, QPointF, QRect, QRectF, QObject

if _preferred == "pyqt5":
    _loaders = (_load_pyqt5, _load_pyside6)
else:
    _loaders = (_load_pyside6, _load_pyqt5)

_last_err: Exception | None = None
for _loader in _loaders:
    try:
        (
            QT_BINDING,
            QtCore,
            QtGui,
            QtWidgets,
            Signal,
            Slot,
            Qt,
            QTimer,
            QThread,
            QSize,
            QPoint,
            QPointF,
            QRect,
            QRectF,
            QObject,
        ) = _loader()
        break
    except ImportError as exc:
        _last_err = exc
else:
    raise ImportError(
        "Neither PySide6 nor PyQt5 is installed. "
        "Install python3-pyqt5 (recommended with ROS 2 Jazzy) or PySide6."
    ) from _last_err


def exec_app(app: QtWidgets.QApplication) -> int:
    """Call app.exec() on PySide6 or app.exec_() on PyQt5."""
    fn = getattr(app, "exec", None) or getattr(app, "exec_")
    return int(fn())


def exec_dialog(dlg: QtWidgets.QDialog) -> int:
    """Call dlg.exec() on PySide6 or dlg.exec_() on PyQt5."""
    fn = getattr(dlg, "exec", None) or getattr(dlg, "exec_")
    return int(fn())


def dialog_accepted() -> int:
    if hasattr(QtWidgets.QDialog, "DialogCode"):
        return int(QtWidgets.QDialog.DialogCode.Accepted)
    return int(QtWidgets.QDialog.Accepted)


def qt_enum(cls, attr_path: str):
    """Resolve scoped (PySide6) or unscoped (PyQt5) Qt enums cleanly."""
    parts = attr_path.split(".")
    # Try exact scoped path first (works on PySide6 and PyQt5 5.15+ for most enums)
    obj = cls
    for part in parts:
        if hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            obj = None
            break
    if obj is not None:
        return obj
    # Fallback to flat last attribute (PyQt5 classic enums)
    return getattr(cls, parts[-1])


# Commonly used enum shortcuts safe across PySide6 & PyQt5
AlignCenter = qt_enum(Qt, "AlignmentFlag.AlignCenter")
AlignLeft = qt_enum(Qt, "AlignmentFlag.AlignLeft")
AlignRight = qt_enum(Qt, "AlignmentFlag.AlignRight")
AlignVCenter = qt_enum(Qt, "AlignmentFlag.AlignVCenter")
Horizontal = qt_enum(Qt, "Orientation.Horizontal")
Vertical = qt_enum(Qt, "Orientation.Vertical")
KeepAspectRatio = qt_enum(Qt, "AspectRatioMode.KeepAspectRatio")
SmoothTransformation = qt_enum(Qt, "TransformationMode.SmoothTransformation")
UserRole = qt_enum(Qt, "ItemDataRole.UserRole")
CheckChecked = qt_enum(Qt, "CheckState.Checked")
CheckUnchecked = qt_enum(Qt, "CheckState.Unchecked")
NoPen = qt_enum(Qt, "PenStyle.NoPen")
DashLine = qt_enum(Qt, "PenStyle.DashLine")
NoBrush = qt_enum(Qt, "BrushStyle.NoBrush")
Antialiasing = qt_enum(QtGui.QPainter, "RenderHint.Antialiasing")
SmoothPixmapTransform = qt_enum(QtGui.QPainter, "RenderHint.SmoothPixmapTransform")
FormatRGB888 = qt_enum(QtGui.QImage, "Format.Format_RGB888")
FormatGrayscale8 = qt_enum(QtGui.QImage, "Format.Format_Grayscale8")
ResizeStretch = qt_enum(QtWidgets.QHeaderView, "ResizeMode.Stretch")
ResizeToContents = qt_enum(QtWidgets.QHeaderView, "ResizeMode.ResizeToContents")
ResizeInteractive = qt_enum(QtWidgets.QHeaderView, "ResizeMode.Interactive")
SelectRows = qt_enum(QtWidgets.QAbstractItemView, "SelectionBehavior.SelectRows")
SingleSelection = qt_enum(QtWidgets.QAbstractItemView, "SelectionMode.SingleSelection")
NoEditTriggers = qt_enum(QtWidgets.QAbstractItemView, "EditTrigger.NoEditTriggers")
ScrollBarAlwaysOff = qt_enum(Qt, "ScrollBarPolicy.ScrollBarAlwaysOff")
ScrollBarAsNeeded = qt_enum(Qt, "ScrollBarPolicy.ScrollBarAsNeeded")
CrossCursor = qt_enum(Qt, "CursorShape.CrossCursor")
SplitHCursor = qt_enum(Qt, "CursorShape.SplitHCursor")
ArrowCursor = qt_enum(Qt, "CursorShape.ArrowCursor")
SizePolicyExpanding = qt_enum(QtWidgets.QSizePolicy, "Policy.Expanding")
SizePolicyPreferred = qt_enum(QtWidgets.QSizePolicy, "Policy.Preferred")
SizePolicyFixed = qt_enum(QtWidgets.QSizePolicy, "Policy.Fixed")
SizePolicyMinimum = qt_enum(QtWidgets.QSizePolicy, "Policy.Minimum")
NoFrame = qt_enum(QtWidgets.QFrame, "Shape.NoFrame")
LeftButton = qt_enum(Qt, "MouseButton.LeftButton")
ElideRight = qt_enum(Qt, "TextElideMode.ElideRight")
WindowModal = qt_enum(Qt, "WindowModality.WindowModal")
Key_Space = qt_enum(Qt, "Key.Key_Space")
