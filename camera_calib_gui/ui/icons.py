"""Pure-QPainter crisp vector icon factory (DPI-independent, works on PyQt5 & PySide6)."""

from __future__ import annotations

from ..qt_compat import (
    Antialiasing,
    NoBrush,
    NoPen,
    QPointF,
    QRectF,
    QtGui,
)


def make_icon(name: str, color: str = "#e6edf3", size: int = 18) -> QtGui.QIcon:
    """Draw a clean 1.8px-stroke vector icon onto a transparent QPixmap."""
    scale = 2
    dim = size * scale
    pm = QtGui.QPixmap(dim, dim)
    pm.fill(QtGui.QColor(0, 0, 0, 0))

    p = QtGui.QPainter(pm)
    p.setRenderHint(Antialiasing, True)
    pen = QtGui.QPen(QtGui.QColor(color))
    pen.setWidthF(1.8 * scale)
    pen.setCapStyle(QtGui.QPainter().pen().capStyle() if False else 0x20)  # RoundCap
    pen.setJoinStyle(0x80)  # RoundJoin
    p.setPen(pen)
    p.setBrush(NoBrush)

    s = float(dim)
    u = s / 24.0

    def pt(x: float, y: float) -> QPointF:
        return QPointF(x * u, y * u)

    if name == "camera":
        p.drawRoundedRect(QRectF(3 * u, 7 * u, 18 * u, 12 * u), 2.5 * u, 2.5 * u)
        p.drawPolyline(QtGui.QPolygonF([pt(7, 7), pt(9, 4), pt(15, 4), pt(17, 7)]))
        p.drawEllipse(pt(12, 13), 3.6 * u, 3.6 * u)
    elif name == "refresh":
        p.drawArc(QRectF(4.5 * u, 4.5 * u, 15 * u, 15 * u), 40 * 16, 280 * 16)
        p.drawPolyline(QtGui.QPolygonF([pt(16.5, 4.5), pt(19.5, 7.5), pt(15.5, 8.8)]))
    elif name == "sliders":
        for y, cx in ((6, 9), (12, 15), (18, 10)):
            p.drawLine(pt(4, y), pt(20, y))
            p.setBrush(QtGui.QColor(color))
            p.drawEllipse(pt(cx, y), 2.0 * u, 2.0 * u)
            p.setBrush(NoBrush)
    elif name == "check":
        p.drawPolyline(QtGui.QPolygonF([pt(5, 12.5), pt(10, 17.5), pt(19, 7)]))
    elif name == "warning":
        p.drawPolygon(QtGui.QPolygonF([pt(12, 3.5), pt(21, 19.5), pt(3, 19.5)]))
        p.drawLine(pt(12, 9.5), pt(12, 14))
        p.setBrush(QtGui.QColor(color))
        p.drawEllipse(pt(12, 16.8), 0.9 * u, 0.9 * u)
    elif name == "reset":
        p.drawArc(QRectF(5 * u, 5 * u, 14 * u, 14 * u), 135 * 16, -270 * 16)
        p.drawPolyline(QtGui.QPolygonF([pt(5, 6), pt(5.5, 10.5), pt(10, 10)]))
    elif name == "capture":
        p.drawRoundedRect(QRectF(4 * u, 5 * u, 16 * u, 14 * u), 3 * u, 3 * u)
        p.drawEllipse(pt(12, 12), 3.8 * u, 3.8 * u)
    elif name == "grid":
        p.drawRoundedRect(QRectF(4 * u, 4 * u, 16 * u, 16 * u), 2 * u, 2 * u)
        p.drawLine(pt(9.3, 4), pt(9.3, 20))
        p.drawLine(pt(14.7, 4), pt(14.7, 20))
        p.drawLine(pt(4, 9.3), pt(20, 9.3))
        p.drawLine(pt(4, 14.7), pt(20, 14.7))
    elif name == "folder":
        p.drawPolygon(QtGui.QPolygonF([pt(3, 6), pt(9, 6), pt(11, 8.5), pt(21, 8.5), pt(21, 19), pt(3, 19)]))
    elif name == "play":
        p.setBrush(QtGui.QColor(color))
        p.setPen(NoPen)
        p.drawPolygon(QtGui.QPolygonF([pt(7, 5), pt(19, 12), pt(7, 19)]))
    elif name == "pause":
        p.setBrush(QtGui.QColor(color))
        p.setPen(NoPen)
        p.drawRoundedRect(QRectF(6.5 * u, 5 * u, 4 * u, 14 * u), 1 * u, 1 * u)
        p.drawRoundedRect(QRectF(13.5 * u, 5 * u, 4 * u, 14 * u), 1 * u, 1 * u)
    elif name == "split":
        p.drawRoundedRect(QRectF(3.5 * u, 5 * u, 17 * u, 14 * u), 2.5 * u, 2.5 * u)
        p.drawLine(pt(12, 3), pt(12, 21))
    elif name == "side_by_side":
        p.drawRoundedRect(QRectF(3 * u, 5.5 * u, 7.8 * u, 13 * u), 2 * u, 2 * u)
        p.drawRoundedRect(QRectF(13.2 * u, 5.5 * u, 7.8 * u, 13 * u), 2 * u, 2 * u)
    elif name == "sun":
        p.drawEllipse(pt(12, 12), 4.2 * u, 4.2 * u)
        for ang in range(0, 360, 45):
            import math
            r = math.radians(ang)
            p.drawLine(
                pt(12 + 6.8 * math.cos(r), 12 + 6.8 * math.sin(r)),
                pt(12 + 9.0 * math.cos(r), 12 + 9.0 * math.sin(r)),
            )
    elif name == "moon":
        path = QtGui.QPainterPath()
        path.addEllipse(pt(12, 12), 7.2 * u, 7.2 * u)
        cut = QtGui.QPainterPath()
        cut.addEllipse(pt(15.2, 9.2), 6.0 * u, 6.0 * u)
        p.setBrush(QtGui.QColor(color))
        p.setPen(NoPen)
        p.drawPath(path.subtracted(cut))
    elif name == "lock":
        p.drawRoundedRect(QRectF(6 * u, 11 * u, 12 * u, 9 * u), 2 * u, 2 * u)
        p.drawArc(QRectF(8 * u, 5 * u, 8 * u, 10 * u), 0, 180 * 16)
    elif name == "chevron_up":
        p.drawPolyline(QtGui.QPolygonF([pt(6, 15), pt(12, 9), pt(18, 15)]))
    elif name == "chevron_down":
        p.drawPolyline(QtGui.QPolygonF([pt(6, 9), pt(12, 15), pt(18, 9)]))
    elif name == "wrench":
        p.drawLine(pt(6, 18), pt(14.5, 9.5))
        p.drawArc(QRectF(12.5 * u, 4.5 * u, 7 * u, 7 * u), 30 * 16, 250 * 16)
    elif name == "sparkles":
        p.drawPolygon(QtGui.QPolygonF([pt(12, 3), pt(14, 10), pt(21, 12), pt(14, 14), pt(12, 21), pt(10, 14), pt(3, 12), pt(10, 10)]))
    elif name == "sound":
        p.drawPolygon(QtGui.QPolygonF([pt(4, 9.5), pt(8.5, 9.5), pt(13, 5.5), pt(13, 18.5), pt(8.5, 14.5), pt(4, 14.5)]))
        p.drawArc(QRectF(12 * u, 8.5 * u, 6 * u, 7 * u), -55 * 16, 110 * 16)
        p.drawArc(QRectF(12.5 * u, 6 * u, 9 * u, 12 * u), -55 * 16, 110 * 16)
    elif name == "footprint":
        p.drawRoundedRect(QRectF(4 * u, 5 * u, 11 * u, 9 * u), 1.5 * u, 1.5 * u)
        p.drawRoundedRect(QRectF(9 * u, 10 * u, 11 * u, 9 * u), 1.5 * u, 1.5 * u)
    elif name == "trash":
        p.drawLine(pt(5, 7), pt(19, 7))
        p.drawPolyline(QtGui.QPolygonF([pt(7, 7), pt(8, 19.5), pt(16, 19.5), pt(17, 7)]))
        p.drawLine(pt(9.5, 4.5), pt(14.5, 4.5))
    elif name == "save":
        p.drawRoundedRect(QRectF(4.5 * u, 4.5 * u, 15 * u, 15 * u), 2 * u, 2 * u)
        p.drawRect(QRectF(8 * u, 4.5 * u, 8 * u, 5 * u))
        p.drawRect(QRectF(7.5 * u, 13 * u, 9 * u, 6.5 * u))
    elif name == "search":
        p.drawEllipse(pt(10.5, 10.5), 5.8 * u, 5.8 * u)
        p.drawLine(pt(15, 15), pt(20, 20))
    else:
        p.drawEllipse(pt(12, 12), 6 * u, 6 * u)

    p.end()
    pm.setDevicePixelRatio(float(scale))
    return QtGui.QIcon(pm)
