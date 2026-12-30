"""High-FPS live preview canvas with coaching banner, toast pill, capture flash, footprint overlay, grid, split-slider, and AE ROI drag."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from ..qt_compat import (
    Antialiasing,
    ArrowCursor,
    CrossCursor,
    DashLine,
    FormatRGB888,
    LeftButton,
    NoBrush,
    NoPen,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QTimer,
    QtGui,
    QtWidgets,
    Signal,
    SizePolicyExpanding,
    SmoothPixmapTransform,
    SplitHCursor,
)


def _bgr_to_qimage(bgr: np.ndarray) -> QtGui.QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QtGui.QImage(rgb.data, w, h, ch * w, FormatRGB888).copy()


class VideoCanvas(QtWidgets.QWidget):
    """Unified preview canvas for Tune, Calibrate, and Test modes."""

    roi_selected = Signal(int, int, int, int)  # left, top, right, bottom in image px

    def __init__(self, placeholder: str = "No camera stream connected", parent=None):
        super().__init__(parent)
        self.setSizePolicy(SizePolicyExpanding, SizePolicyExpanding)
        self.setMinimumSize(360, 240)
        self.setMouseTracking(True)

        self._placeholder = placeholder
        self._qimg_primary: Optional[QtGui.QImage] = None
        self._qimg_secondary: Optional[QtGui.QImage] = None
        self._primary_size: Tuple[int, int] = (0, 0)
        self._view_mode: str = "single"  # "single", "side_by_side", "toggle_rect", "toggle_raw", "split"
        self._split_ratio: float = 0.5
        self._dragging_split: bool = False
        self._show_grid: bool = False
        self._grid_divs: int = 8
        self._label_left: str = "RAW"
        self._label_right: str = "RECTIFIED"

        # Active coaching overlay (used on Calibration step)
        self._coaching_text: str = ""
        self._coaching_tone: str = "info"  # "info" | "good" | "warn" | "ready"

        # Brief feedback toast pill
        self._toast_text: str = ""
        self._toast_tone: str = "good"
        self._toast_until: float = 0.0

        # Capture flash animation (emerald border pulse)
        self._flash_until: float = 0.0
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(40)
        self._anim_timer.timeout.connect(self._on_anim_tick)

        # Coverage footprint overlay: list of normalized convex quads [(x,y) in 0..1]
        self._footprints: List[List[Tuple[float, float]]] = []
        self._show_footprints: bool = True

        # Optional AE ROI drag
        self._roi_mode: bool = False
        self._roi_start: Optional[QPoint] = None
        self._roi_end: Optional[QPoint] = None
        self._active_roi_px: Optional[Tuple[int, int, int, int]] = None
        self._last_draw_rect: QRect = QRect()

    def _on_anim_tick(self) -> None:
        now = time.monotonic()
        if now >= self._flash_until and now >= self._toast_until:
            self._toast_text = ""
            self._anim_timer.stop()
        self.update()

    def set_frame(self, bgr: Optional[np.ndarray]) -> None:
        if bgr is None or bgr.size == 0:
            self._qimg_primary = None
            self._primary_size = (0, 0)
        else:
            self._qimg_primary = _bgr_to_qimage(bgr)
            self._primary_size = (bgr.shape[1], bgr.shape[0])
        self.update()

    def set_pair(self, raw_bgr: Optional[np.ndarray], rect_bgr: Optional[np.ndarray]) -> None:
        if raw_bgr is None or raw_bgr.size == 0:
            self._qimg_primary = None
            self._qimg_secondary = None
            self._primary_size = (0, 0)
        else:
            self._qimg_primary = _bgr_to_qimage(raw_bgr)
            self._primary_size = (raw_bgr.shape[1], raw_bgr.shape[0])
            self._qimg_secondary = _bgr_to_qimage(rect_bgr) if (rect_bgr is not None and rect_bgr.size > 0) else None
        self.update()

    def set_view_mode(self, mode: str) -> None:
        self._view_mode = mode
        self.update()

    def set_show_grid(self, enabled: bool) -> None:
        self._show_grid = bool(enabled)
        self.update()

    def set_labels(self, left: str, right: str) -> None:
        self._label_left = left
        self._label_right = right
        self.update()

    def set_coaching_banner(self, text: str, tone: str = "info") -> None:
        self._coaching_text = text
        self._coaching_tone = tone
        self.update()

    def show_toast(self, text: str, tone: str = "good", duration_ms: int = 1400) -> None:
        self._toast_text = text
        self._toast_tone = tone
        self._toast_until = time.monotonic() + max(0.3, duration_ms / 1000.0)
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def flash_capture_success(self, duration_ms: int = 420) -> None:
        self._flash_until = time.monotonic() + max(0.15, duration_ms / 1000.0)
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.update()

    def set_footprint_quads(self, quads_norm: List[List[Tuple[float, float]]]) -> None:
        self._footprints = list(quads_norm)
        self.update()

    def set_show_footprints(self, enabled: bool) -> None:
        self._show_footprints = bool(enabled)
        self.update()

    def set_roi_mode(self, enabled: bool) -> None:
        self._roi_mode = bool(enabled)
        self._roi_start = None
        self._roi_end = None
        self.setCursor(CrossCursor if self._roi_mode else ArrowCursor)
        self.update()

    def set_active_roi_overlay(self, roi_ltrb: Optional[Tuple[int, int, int, int]]) -> None:
        self._active_roi_px = roi_ltrb
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def _fit_rect(self, img_w: int, img_h: int, bounds: QRect) -> QRect:
        if img_w <= 0 or img_h <= 0 or bounds.width() <= 0 or bounds.height() <= 0:
            return QRect()
        scale = min(bounds.width() / float(img_w), bounds.height() / float(img_h))
        dw = max(1, int(round(img_w * scale)))
        dh = max(1, int(round(img_h * scale)))
        dx = bounds.x() + (bounds.width() - dw) // 2
        dy = bounds.y() + (bounds.height() - dh) // 2
        return QRect(dx, dy, dw, dh)

    def _draw_grid(self, painter: QtGui.QPainter, rect: QRect) -> None:
        pen = QtGui.QPen(QtGui.QColor(56, 189, 248, 165))
        pen.setWidth(1)
        pen.setStyle(DashLine)
        painter.setPen(pen)
        for i in range(1, self._grid_divs):
            x = rect.x() + int(round(rect.width() * i / self._grid_divs))
            y = rect.y() + int(round(rect.height() * i / self._grid_divs))
            painter.drawLine(x, rect.y(), x, rect.bottom())
            painter.drawLine(rect.x(), y, rect.right(), y)

    def _draw_badge(self, painter: QtGui.QPainter, x: int, y: int, text: str, border_col: QtGui.QColor, bg_alpha: int = 215) -> None:
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text) if hasattr(fm, "horizontalAdvance") else fm.width(text)
        th = fm.height()
        box = QRectF(x, y, tw + 16, th + 8)
        painter.setPen(QtGui.QPen(border_col, 1.2))
        painter.setBrush(QtGui.QColor(12, 16, 22, bg_alpha))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QtGui.QColor("#f8fafc"))
        painter.drawText(box, 0x84, text)

    def _draw_footprints(self, painter: QtGui.QPainter, rect: QRect) -> None:
        if not self._show_footprints or not self._footprints:
            return
        painter.save()
        for quad in self._footprints:
            if len(quad) < 3:
                continue
            pts = [QPointF(rect.x() + x * rect.width(), rect.y() + y * rect.height()) for x, y in quad]
            painter.setPen(QtGui.QPen(QtGui.QColor(34, 197, 94, 85), 1.2))
            painter.setBrush(QtGui.QColor(34, 197, 94, 24))
            painter.drawPolygon(QtGui.QPolygonF(pts))
            cx = sum(p.x() for p in pts) / len(pts)
            cy = sum(p.y() for p in pts) / len(pts)
            painter.setPen(NoPen)
            painter.setBrush(QtGui.QColor(74, 222, 128, 175))
            painter.drawEllipse(QPointF(cx, cy), 3.0, 3.0)
        painter.restore()

    def _draw_coaching_and_toast(self, painter: QtGui.QPainter, rect: QRect) -> None:
        now = time.monotonic()
        # Coaching banner pinned cleanly to top inside video frame
        if self._coaching_text and not rect.isEmpty():
            colors = {
                "info": (QtGui.QColor(15, 23, 42, 215), QtGui.QColor("#38bdf8"), QtGui.QColor("#f1f5f9")),
                "good": (QtGui.QColor(17, 43, 29, 220), QtGui.QColor("#22c55e"), QtGui.QColor("#bbf7d0")),
                "ready": (QtGui.QColor(17, 43, 29, 235), QtGui.QColor("#4ade80"), QtGui.QColor("#dcfce7")),
                "warn": (QtGui.QColor(51, 35, 10, 225), QtGui.QColor("#f59e0b"), QtGui.QColor("#fef3c7")),
            }
            bg, brd, fg = colors.get(self._coaching_tone, colors["info"])
            font = painter.font()
            font.setBold(True)
            font.setPointSize(max(10, font.pointSize()))
            painter.save()
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(self._coaching_text) if hasattr(fm, "horizontalAdvance") else fm.width(self._coaching_text)
            bw = min(rect.width() - 24, tw + 34)
            bh = fm.height() + 14
            bx = rect.x() + (rect.width() - bw) / 2.0
            by = rect.y() + 12.0
            box = QRectF(bx, by, bw, bh)
            painter.setPen(QtGui.QPen(brd, 1.5))
            painter.setBrush(bg)
            painter.drawRoundedRect(box, bh / 2.0, bh / 2.0)
            painter.setPen(fg)
            painter.drawText(box, 0x84, self._coaching_text)
            painter.restore()

        # Rejection / capture toast pill pinned near bottom center
        if self._toast_text and now < self._toast_until and not rect.isEmpty():
            alpha_f = min(1.0, (self._toast_until - now) / 0.35)
            if self._toast_tone == "good":
                bg = QtGui.QColor(21, 128, 61, int(230 * alpha_f))
                brd = QtGui.QColor(74, 222, 128, int(255 * alpha_f))
            else:
                bg = QtGui.QColor(120, 53, 15, int(230 * alpha_f))
                brd = QtGui.QColor(251, 191, 36, int(255 * alpha_f))
            painter.save()
            font = painter.font()
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(self._toast_text) if hasattr(fm, "horizontalAdvance") else fm.width(self._toast_text)
            bw = min(rect.width() - 24, tw + 28)
            bh = fm.height() + 12
            bx = rect.x() + (rect.width() - bw) / 2.0
            by = rect.bottom() - bh - 14.0
            box = QRectF(bx, by, bw, bh)
            painter.setPen(QtGui.QPen(brd, 1.4))
            painter.setBrush(bg)
            painter.drawRoundedRect(box, bh / 2.0, bh / 2.0)
            painter.setPen(QtGui.QColor(255, 255, 255, int(255 * alpha_f)))
            painter.drawText(box, 0x84, self._toast_text)
            painter.restore()

        # Subtle emerald border flash on capture success
        if now < self._flash_until and not rect.isEmpty():
            strength = min(1.0, (self._flash_until - now) / 0.42)
            pen = QtGui.QPen(QtGui.QColor(34, 197, 94, int(235 * strength)), 6.0)
            painter.setPen(pen)
            painter.setBrush(NoBrush)
            painter.drawRoundedRect(QRectF(rect).adjusted(3, 3, -3, -3), 8, 8)

    def paintEvent(self, event) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(Antialiasing, True)
        painter.setRenderHint(SmoothPixmapTransform, True)

        # Rounded dark viewfinder frame
        outer = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QtGui.QPen(QtGui.QColor("#2a3545"), 1.0))
        painter.setBrush(QtGui.QColor("#0a0e14"))
        painter.drawRoundedRect(outer, 10, 10)

        if self._qimg_primary is None:
            painter.setPen(QtGui.QColor("#7d8ea6"))
            painter.drawText(self.rect(), 0x84, self._placeholder)
            painter.end()
            return

        inner = self.rect().adjusted(6, 6, -6, -6)
        iw, ih = self._qimg_primary.width(), self._qimg_primary.height()

        if self._view_mode == "side_by_side" and self._qimg_secondary is not None:
            gap = 8
            half_w = max(10, (inner.width() - gap) // 2)
            lrect = self._fit_rect(iw, ih, QRect(inner.x(), inner.y(), half_w, inner.height()))
            rrect = self._fit_rect(self._qimg_secondary.width(), self._qimg_secondary.height(), QRect(inner.x() + half_w + gap, inner.y(), half_w, inner.height()))
            painter.drawImage(lrect, self._qimg_primary)
            painter.drawImage(rrect, self._qimg_secondary)
            if self._show_grid:
                self._draw_grid(painter, lrect)
                self._draw_grid(painter, rrect)
            self._draw_badge(painter, lrect.x() + 10, lrect.y() + 10, self._label_left, QtGui.QColor("#f59e0b"))
            self._draw_badge(painter, rrect.x() + 10, rrect.y() + 10, self._label_right, QtGui.QColor("#22c55e"))
            self._last_draw_rect = lrect
        elif self._view_mode == "split" and self._qimg_secondary is not None:
            rect = self._fit_rect(iw, ih, inner)
            self._last_draw_rect = rect
            split_x = rect.x() + int(round(rect.width() * self._split_ratio))
            painter.drawImage(rect, self._qimg_secondary)
            painter.save()
            painter.setClipRect(QRect(rect.x(), rect.y(), max(0, split_x - rect.x()), rect.height()))
            painter.drawImage(rect, self._qimg_primary)
            painter.restore()
            if self._show_grid:
                self._draw_grid(painter, rect)
            # Prominent draggable divider + pill handle
            painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 2.5))
            painter.drawLine(split_x, rect.y(), split_x, rect.bottom())
            cy = rect.y() + rect.height() / 2.0
            handle = QRectF(split_x - 20, cy - 14, 40, 28)
            painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.8))
            painter.setBrush(QtGui.QColor(15, 23, 42, 235))
            painter.drawRoundedRect(handle, 14, 14)
            painter.setPen(QtGui.QColor("#e0f2fe"))
            painter.drawText(handle, 0x84, "‹ │ ›")
            self._draw_badge(painter, rect.x() + 10, rect.y() + 10, self._label_left, QtGui.QColor("#f59e0b"))
            self._draw_badge(painter, max(split_x + 12, rect.right() - 105), rect.y() + 10, self._label_right, QtGui.QColor("#22c55e"))
        elif self._view_mode == "toggle_rect" and self._qimg_secondary is not None:
            rect = self._fit_rect(self._qimg_secondary.width(), self._qimg_secondary.height(), inner)
            self._last_draw_rect = rect
            painter.drawImage(rect, self._qimg_secondary)
            if self._show_grid:
                self._draw_grid(painter, rect)
            self._draw_badge(painter, rect.x() + 10, rect.y() + 10, self._label_right, QtGui.QColor("#22c55e"))
        else:
            rect = self._fit_rect(iw, ih, inner)
            self._last_draw_rect = rect
            painter.drawImage(rect, self._qimg_primary)
            self._draw_footprints(painter, rect)
            if self._show_grid:
                self._draw_grid(painter, rect)
            if self._view_mode == "toggle_raw":
                self._draw_badge(painter, rect.x() + 10, rect.y() + 10, self._label_left, QtGui.QColor("#f59e0b"))

        # Active AE ROI overlay
        if self._active_roi_px and not self._last_draw_rect.isEmpty() and self._primary_size[0] > 0:
            l, t, r, b = self._active_roi_px
            sx = self._last_draw_rect.width() / float(self._primary_size[0])
            sy = self._last_draw_rect.height() / float(self._primary_size[1])
            rx = QRect(
                self._last_draw_rect.x() + int(round(l * sx)),
                self._last_draw_rect.y() + int(round(t * sy)),
                max(2, int(round((r - l) * sx))),
                max(2, int(round((b - t) * sy))),
            )
            painter.setPen(QtGui.QPen(QtGui.QColor("#22d3ee"), 2, DashLine))
            painter.setBrush(NoBrush)
            painter.drawRect(rx)

        # In-progress ROI drag box
        if self._roi_mode and self._roi_start is not None and self._roi_end is not None:
            drag_rect = QRect(self._roi_start, self._roi_end).normalized()
            painter.setPen(QtGui.QPen(QtGui.QColor("#facc15"), 2))
            painter.setBrush(QtGui.QColor(250, 204, 21, 38))
            painter.drawRect(drag_rect)

        self._draw_coaching_and_toast(painter, self._last_draw_rect)
        painter.end()

    def _widget_to_image_px(self, pt: QPoint) -> Tuple[int, int]:
        rect = self._last_draw_rect
        iw, ih = self._primary_size
        if rect.isEmpty() or iw <= 0 or ih <= 0:
            return 0, 0
        nx = max(0.0, min(1.0, (pt.x() - rect.x()) / float(rect.width())))
        ny = max(0.0, min(1.0, (pt.y() - rect.y()) / float(rect.height())))
        return int(round(nx * iw)), int(round(ny * ih))

    def mousePressEvent(self, event) -> None:
        if event.button() == LeftButton:
            if self._roi_mode and not self._last_draw_rect.isEmpty():
                self._roi_start = event.pos()
                self._roi_end = event.pos()
                self.update()
                return
            if self._view_mode == "split" and not self._last_draw_rect.isEmpty():
                self._dragging_split = True
                self._update_split(event.pos().x())
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._roi_mode and self._roi_start is not None:
            self._roi_end = event.pos()
            self.update()
            return
        if self._dragging_split:
            self._update_split(event.pos().x())
            return
        if self._view_mode == "split" and not self._last_draw_rect.isEmpty():
            split_x = self._last_draw_rect.x() + int(round(self._last_draw_rect.width() * self._split_ratio))
            self.setCursor(SplitHCursor if abs(event.pos().x() - split_x) <= 22 else ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._roi_mode and self._roi_start is not None and self._roi_end is not None:
            p1 = self._widget_to_image_px(self._roi_start)
            p2 = self._widget_to_image_px(self._roi_end)
            l, r = min(p1[0], p2[0]), max(p1[0], p2[0])
            t, b = min(p1[1], p2[1]), max(p1[1], p2[1])
            self._roi_start = None
            self._roi_end = None
            self.set_roi_mode(False)
            if (r - l) >= 16 and (b - t) >= 16:
                self._active_roi_px = (l, t, r, b)
                self.roi_selected.emit(l, t, r, b)
            self.update()
            return
        self._dragging_split = False
        super().mouseReleaseEvent(event)

    def _update_split(self, mouse_x: int) -> None:
        if self._last_draw_rect.width() > 0:
            self._split_ratio = max(0.03, min(0.97, (mouse_x - self._last_draw_rect.x()) / float(self._last_draw_rect.width())))
            self.update()
