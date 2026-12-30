"""Human-friendly Pre-Calibration Verification Gate highlighting only exceptions by default."""

from __future__ import annotations

from typing import List

from ..models import VerificationRow, VerificationStatus
from ..qt_compat import (
    NoEditTriggers,
    QtGui,
    QtWidgets,
    ResizeInteractive,
    ResizeStretch,
    SelectRows,
)
from .icons import make_icon

STATUS_COLORS = {
    VerificationStatus.VERIFIED: ("#112b1d", "#86efac"),
    VerificationStatus.CLAMPED: ("#33230a", "#fde68a"),
    VerificationStatus.READ_ONLY: ("#1e293b", "#cbd5e1"),
    VerificationStatus.MISMATCH: ("#361419", "#fca5a5"),
    VerificationStatus.ERROR: ("#361419", "#fca5a5"),
}


def _plain_note(r: VerificationRow) -> str:
    if r.status == VerificationStatus.VERIFIED:
        return "Confirmed on camera"
    if r.status == VerificationStatus.CLAMPED:
        return f"Camera adjusted value to nearest supported step ({r.actual})"
    if r.status == VerificationStatus.READ_ONLY:
        return "Read-only setting (unchanged)"
    if "inactive" in (r.message or "").lower():
        return "Controlled by an Auto mode — switch Auto off first"
    return r.message or "Did not match requested value"


def populate_verification_table(table: QtWidgets.QTableWidget, rows: List[VerificationRow]) -> None:
    table.setColumnCount(5)
    table.setHorizontalHeaderLabels(["Setting", "Requested", "Camera Reported", "Status", "Explanation"])
    table.setRowCount(len(rows))
    table.setEditTriggers(NoEditTriggers)
    table.setSelectionBehavior(SelectRows)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.setWordWrap(True)

    header = table.horizontalHeader()
    header.setSectionResizeMode(0, ResizeInteractive)
    header.setSectionResizeMode(1, ResizeInteractive)
    header.setSectionResizeMode(2, ResizeInteractive)
    header.setSectionResizeMode(3, ResizeInteractive)
    header.setSectionResizeMode(4, ResizeStretch)

    # Sort attention items first
    order = {
        VerificationStatus.ERROR: 0,
        VerificationStatus.MISMATCH: 1,
        VerificationStatus.CLAMPED: 2,
        VerificationStatus.READ_ONLY: 3,
        VerificationStatus.VERIFIED: 4,
    }
    sorted_rows = sorted(rows, key=lambda r: (order.get(r.status, 9), r.name))

    for i, r in enumerate(sorted_rows):
        items = [
            QtWidgets.QTableWidgetItem(r.name),
            QtWidgets.QTableWidgetItem(str(r.desired)),
            QtWidgets.QTableWidgetItem("—" if r.actual is None else str(r.actual)),
            QtWidgets.QTableWidgetItem(r.status.value),
            QtWidgets.QTableWidgetItem(_plain_note(r)),
        ]
        items[0].setToolTip(f"Source: {r.source} | Raw note: {r.message}")
        bg_hex, fg_hex = STATUS_COLORS.get(r.status, ("#1e293b", "#e2e8f0"))
        items[3].setBackground(QtGui.QColor(bg_hex))
        items[3].setForeground(QtGui.QColor(fg_hex))
        f = items[3].font()
        f.setBold(True)
        items[3].setFont(f)
        for col, item in enumerate(items):
            table.setItem(i, col, item)

    table.resizeColumnsToContents()
    if table.columnWidth(0) < 190:
        table.setColumnWidth(0, 190)


class VerifyGateDialog(QtWidgets.QDialog):
    """Streamlined verification gate: calm green card on pass, focused attention list on issues."""

    def __init__(
        self,
        rows: List[VerificationRow],
        warnings: List[str],
        stream_ok: bool,
        stream_msg: str,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Confirm Camera Settings")
        self.resize(880, 470)

        failures = [r for r in rows if r.status in (VerificationStatus.MISMATCH, VerificationStatus.ERROR)]
        clamped = [r for r in rows if r.status == VerificationStatus.CLAMPED]
        verified = [r for r in rows if r.status == VerificationStatus.VERIFIED]
        attention = failures + clamped
        self.has_blocking_issue = bool(failures or not stream_ok)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        # Headline summary card
        card = QtWidgets.QFrame()
        card.setProperty("card", True)
        cl = QtWidgets.QHBoxLayout(card)
        cl.setContentsMargins(14, 14, 14, 14)
        cl.setSpacing(12)

        icon_lbl = QtWidgets.QLabel()
        if not self.has_blocking_issue and not clamped:
            icon_lbl.setPixmap(make_icon("check", "#22c55e", 28).pixmap(28, 28))
            headline = "Everything Verified & Ready"
            detail = (
                f"{len(verified)} setting(s) confirmed on the live camera. {stream_msg}"
                if verified
                else f"Current camera settings locked for calibration. {stream_msg}"
            )
            accent = "#22c55e"
        elif not self.has_blocking_issue and clamped:
            icon_lbl.setPixmap(make_icon("warning", "#f59e0b", 28).pixmap(28, 28))
            headline = f"Ready — {len(clamped)} Setting(s) Rounded by Driver"
            detail = f"{len(verified)} exact match(es); {len(clamped)} adjusted to hardware limits. {stream_msg}"
            accent = "#f59e0b"
        else:
            icon_lbl.setPixmap(make_icon("warning", "#ef4444", 28).pixmap(28, 28))
            reasons = []
            if failures:
                reasons.append(f"{len(failures)} setting(s) did not apply")
            if not stream_ok:
                reasons.append(stream_msg)
            headline = "Action Needed Before Calibrating"
            detail = " · ".join(reasons)
            accent = "#ef4444"
        cl.addWidget(icon_lbl)

        txt_col = QtWidgets.QVBoxLayout()
        h_lbl = QtWidgets.QLabel(f"<b style='font-size:15px; color:{accent};'>{headline}</b>")
        d_lbl = QtWidgets.QLabel(detail)
        d_lbl.setWordWrap(True)
        d_lbl.setProperty("role", "hint")
        txt_col.addWidget(h_lbl)
        txt_col.addWidget(d_lbl)
        cl.addLayout(txt_col, 1)
        layout.addWidget(card)

        if warnings:
            warn_lbl = QtWidgets.QLabel("\n".join(f"• {w}" for w in warnings))
            warn_lbl.setWordWrap(True)
            warn_lbl.setProperty("role", "badge-warn")
            layout.addWidget(warn_lbl)

        # Focused attention table (shown immediately only if there are clamped/mismatch/error items)
        if attention:
            att_lbl = QtWidgets.QLabel(f"<b>Items to review ({len(attention)}):</b>")
            layout.addWidget(att_lbl)
            self._att_table = QtWidgets.QTableWidget()
            populate_verification_table(self._att_table, attention)
            self._att_table.setMaximumHeight(190)
            layout.addWidget(self._att_table)

        # Collapsible full table toggle so clean passes never overwhelm users with 60 rows
        self._full_table = QtWidgets.QTableWidget()
        self._full_table.setVisible(False)
        if rows:
            populate_verification_table(self._full_table, rows)
            toggle_btn = QtWidgets.QPushButton(f"Show all {len(rows)} readback details")
            toggle_btn.setProperty("ghost", True)
            toggle_btn.setCheckable(True)
            toggle_btn.setIcon(make_icon("chevron_down", "#91a0b5", 13))

            def _toggle_details(checked: bool) -> None:
                self._full_table.setVisible(checked)
                toggle_btn.setText(f"Hide {len(rows)} readback details" if checked else f"Show all {len(rows)} readback details")
                toggle_btn.setIcon(make_icon("chevron_up" if checked else "chevron_down", "#91a0b5", 13))

            toggle_btn.toggled.connect(_toggle_details)
            layout.addWidget(toggle_btn)
            layout.addWidget(self._full_table, 1)
        else:
            layout.addStretch(1)

        self._override_chk = QtWidgets.QCheckBox(
            "Proceed anyway (I accept the mismatches above)"
        )
        self._override_chk.setVisible(self.has_blocking_issue)
        layout.addWidget(self._override_chk)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch(1)
        self._back_btn = QtWidgets.QPushButton("Go Back")
        self._back_btn.clicked.connect(self.reject)

        self._proceed_btn = QtWidgets.QPushButton("Lock Resolution && Start Calibration →")
        self._proceed_btn.setProperty("success" if not self.has_blocking_issue else "danger", True)
        self._proceed_btn.setEnabled(not self.has_blocking_issue)
        self._proceed_btn.clicked.connect(self.accept)
        if self.has_blocking_issue:
            self._override_chk.toggled.connect(self._proceed_btn.setEnabled)

        btn_row.addWidget(self._back_btn)
        btn_row.addWidget(self._proceed_btn)
        layout.addLayout(btn_row)
