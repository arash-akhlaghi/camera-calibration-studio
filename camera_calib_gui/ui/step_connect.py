"""Step 1: Calm, human-friendly camera discovery & connection step."""

from __future__ import annotations

from typing import List, Optional

from ..models import DeviceInfo, DriverType, StreamProfile
from ..qt_compat import (
    NoEditTriggers,
    QtGui,
    QtWidgets,
    ResizeInteractive,
    ResizeStretch,
    SelectRows,
    Signal,
    SingleSelection,
)
from .icons import make_icon


class ConnectStepWidget(QtWidgets.QWidget):
    refresh_requested = Signal()
    setup_requested = Signal()
    connect_requested = Signal(object, object, str, bool)  # DeviceInfo, StreamProfile, v4l2_driver, enable_depth
    disconnect_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._devices: List[DeviceInfo] = []
        self._busy = False
        self._connected = False

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Main workspace
        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(20, 18, 20, 14)
        layout.setSpacing(14)

        # Title header
        hdr = QtWidgets.QHBoxLayout()
        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        t = QtWidgets.QLabel("Choose a Camera")
        t.setProperty("role", "title")
        sub = QtWidgets.QLabel(
            "Plug in a USB webcam, Intel RealSense, or start a ROS 2 camera node — it will appear below automatically."
        )
        sub.setProperty("role", "hint")
        sub.setWordWrap(True)
        title_col.addWidget(t)
        title_col.addWidget(sub)
        hdr.addLayout(title_col, 1)

        self._setup_btn = QtWidgets.QPushButton("Drivers && Setup")
        self._setup_btn.setIcon(make_icon("wrench", "#91a0b5", 15))
        self._setup_btn.setToolTip("Check dependencies or install camera drivers without a terminal.")
        self._setup_btn.clicked.connect(self.setup_requested.emit)
        hdr.addWidget(self._setup_btn)

        self._refresh_btn = QtWidgets.QPushButton("Refresh")
        self._refresh_btn.setIcon(make_icon("refresh", "#e6edf3", 15))
        self._refresh_btn.setToolTip("Rescan plugged-in USB cameras and active ROS 2 topics.")
        self._refresh_btn.clicked.connect(self.refresh_requested.emit)
        hdr.addWidget(self._refresh_btn)
        layout.addLayout(hdr)

        # Device list card
        list_card = QtWidgets.QFrame()
        list_card.setProperty("card", True)
        lcl = QtWidgets.QVBoxLayout(list_card)
        lcl.setContentsMargins(12, 12, 12, 12)
        lcl.setSpacing(8)

        self._table = QtWidgets.QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["Camera", "Type", "Connection", "Notes"])
        self._table.setSelectionBehavior(SelectRows)
        self._table.setSelectionMode(SingleSelection)
        self._table.setEditTriggers(NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(0, ResizeStretch)
        hh.setSectionResizeMode(1, ResizeInteractive)
        hh.setSectionResizeMode(2, ResizeInteractive)
        hh.setSectionResizeMode(3, ResizeStretch)
        self._table.verticalHeader().setVisible(False)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._table.cellDoubleClicked.connect(lambda _r, _c: self._on_connect_clicked())
        lcl.addWidget(self._table, 1)

        self._empty_banner = QtWidgets.QLabel(
            "No cameras detected yet. Plug in a camera and click Refresh."
        )
        self._empty_banner.setProperty("role", "badge-warn")
        self._empty_banner.setWordWrap(True)
        self._empty_banner.setVisible(False)
        lcl.addWidget(self._empty_banner)
        layout.addWidget(list_card, 1)

        # Profile card (clean & simple by default, advanced driver choice collapsible)
        opts_card = QtWidgets.QFrame()
        opts_card.setProperty("card", True)
        ocl = QtWidgets.QVBoxLayout(opts_card)
        ocl.setContentsMargins(14, 12, 14, 12)
        ocl.setSpacing(8)

        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(12)
        res_lbl = QtWidgets.QLabel("<b>Video Resolution & Speed</b>")
        top_row.addWidget(res_lbl)
        self._profile_combo = QtWidgets.QComboBox()
        self._profile_combo.setMinimumWidth(290)
        self._profile_combo.setToolTip("Higher resolution gives sharper intrinsics; keep frame rate steady (e.g., 30 fps).")
        top_row.addWidget(self._profile_combo, 1)

        self._enable_depth_chk = QtWidgets.QCheckBox("Include aligned depth stream")
        self._enable_depth_chk.setChecked(True)
        self._enable_depth_chk.setVisible(False)
        top_row.addWidget(self._enable_depth_chk)

        self._adv_toggle = QtWidgets.QPushButton("Driver Options")
        self._adv_toggle.setProperty("ghost", True)
        self._adv_toggle.setCheckable(True)
        self._adv_toggle.setIcon(make_icon("chevron_down", "#91a0b5", 13))
        self._adv_toggle.toggled.connect(self._on_adv_toggled)
        top_row.addWidget(self._adv_toggle)
        ocl.addLayout(top_row)

        self._adv_panel = QtWidgets.QWidget()
        self._adv_panel.setVisible(False)
        apl = QtWidgets.QHBoxLayout(self._adv_panel)
        apl.setContentsMargins(0, 4, 0, 0)
        apl.setSpacing(10)
        self._v4l2_driver_lbl = QtWidgets.QLabel("USB Camera Backend:")
        self._v4l2_driver_lbl.setProperty("role", "hint")
        self._v4l2_driver_combo = QtWidgets.QComboBox()
        self._v4l2_driver_combo.addItem("usb_cam (ROS 2 — default)", "usb_cam")
        self._v4l2_driver_combo.addItem("v4l2_camera (ROS 2 alternative)", "v4l2_camera")
        self._v4l2_driver_combo.addItem("Direct OpenCV / V4L2 (no ROS 2 fallback)", "direct_opencv")
        apl.addWidget(self._v4l2_driver_lbl)
        apl.addWidget(self._v4l2_driver_combo, 1)
        ocl.addWidget(self._adv_panel)
        layout.addWidget(opts_card)

        self._diag_lbl = QtWidgets.QLabel("")
        self._diag_lbl.setWordWrap(True)
        self._diag_lbl.setProperty("role", "badge-warn")
        self._diag_lbl.setVisible(False)
        layout.addWidget(self._diag_lbl)

        outer.addWidget(body, 1)

        # Consistent bottom action bar (one primary action + clear helper hint)
        bar = QtWidgets.QFrame()
        bar.setProperty("role", "action-bar")
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(20, 12, 20, 12)
        bl.setSpacing(12)

        self._helper_lbl = QtWidgets.QLabel("Scanning for connected cameras…")
        self._helper_lbl.setProperty("role", "helper")
        bl.addWidget(self._helper_lbl, 1)

        self._disconnect_btn = QtWidgets.QPushButton("Disconnect")
        self._disconnect_btn.setProperty("danger", True)
        self._disconnect_btn.setVisible(False)
        self._disconnect_btn.clicked.connect(self.disconnect_requested.emit)
        bl.addWidget(self._disconnect_btn)

        self._connect_btn = QtWidgets.QPushButton("Connect Camera →")
        self._connect_btn.setProperty("accent", True)
        self._connect_btn.setMinimumHeight(38)
        self._connect_btn.setEnabled(False)
        self._connect_btn.setToolTip("Launch and preview the selected camera (Enter)")
        self._connect_btn.clicked.connect(self._on_connect_clicked)
        bl.addWidget(self._connect_btn)
        outer.addWidget(bar)

    def _on_adv_toggled(self, checked: bool) -> None:
        self._adv_panel.setVisible(checked)
        self._adv_toggle.setIcon(make_icon("chevron_up" if checked else "chevron_down", "#91a0b5", 13))

    def set_devices(self, devices: List[DeviceInfo], notes: List[str]) -> None:
        self._devices = list(devices)
        self._table.setRowCount(len(devices))

        for row, d in enumerate(devices):
            name_item = QtWidgets.QTableWidgetItem(d.name)
            f = name_item.font()
            f.setBold(True)
            name_item.setFont(f)
            drv_item = QtWidgets.QTableWidgetItem(d.driver_display())

            if d.usb_speed_mbps is not None:
                if d.usb_speed_mbps >= 5000:
                    conn_txt = f"USB 3.x · {d.usb_speed_mbps // 1000} Gbps"
                    conn_col = "#22c55e"
                else:
                    conn_txt = f"USB 2.0 · {d.usb_speed_mbps} Mbps"
                    conn_col = "#f59e0b" if d.has_depth else "#91a0b5"
            elif d.driver_type == DriverType.EXISTING_ROS2:
                conn_txt = "Active ROS 2 Stream"
                conn_col = "#38bdf8"
            else:
                conn_txt = d.serial_or_bus or "—"
                conn_col = "#91a0b5"
            conn_item = QtWidgets.QTableWidgetItem(conn_txt)
            conn_item.setForeground(QtGui.QColor(conn_col))

            friendly_notes = d.device_path or d.ros_node_name or d.notes
            if d.metadata_nodes_filtered:
                friendly_notes += " (metadata node hidden)"
            notes_item = QtWidgets.QTableWidgetItem(friendly_notes)
            notes_item.setToolTip(d.notes)

            for col, item in enumerate((name_item, drv_item, conn_item, notes_item)):
                self._table.setItem(row, col, item)

        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setSectionResizeMode(0, ResizeStretch)
        self._table.horizontalHeader().setSectionResizeMode(3, ResizeStretch)
        if devices:
            self._table.selectRow(0)
            self._empty_banner.setVisible(False)
        else:
            self._profile_combo.clear()
            self._empty_banner.setVisible(True)
            self._update_cta_state()

        if notes:
            self._diag_lbl.setText(" · ".join(notes))
            self._diag_lbl.setVisible(True)
        else:
            self._diag_lbl.setVisible(False)

    def _selected_device(self) -> Optional[DeviceInfo]:
        sel = self._table.selectionModel().selectedRows()
        if not sel:
            return None
        row = sel[0].row()
        return self._devices[row] if 0 <= row < len(self._devices) else None

    def _on_selection_changed(self) -> None:
        dev = self._selected_device()
        self._profile_combo.clear()
        if dev is None:
            self._enable_depth_chk.setVisible(False)
            self._update_cta_state()
            return
        for p in dev.profiles:
            self._profile_combo.addItem(p.label(), p)
        is_v4l2 = dev.driver_type == DriverType.V4L2
        is_rs = dev.driver_type == DriverType.REALSENSE
        self._adv_toggle.setVisible(is_v4l2)
        if not is_v4l2:
            self._adv_panel.setVisible(False)
        self._enable_depth_chk.setVisible(is_rs and dev.has_depth)
        self._update_cta_state()

    def _update_cta_state(self) -> None:
        dev = self._selected_device()
        can_connect = (not self._busy) and (dev is not None)
        self._connect_btn.setEnabled(can_connect)
        if self._busy:
            return
        if dev is None:
            self._helper_lbl.setText("Select a camera from the list above (or click Refresh) to connect.")
        elif self._connected:
            self._helper_lbl.setText("Camera is connected. Click Connect Camera to switch or proceed to Step 2.")
        else:
            self._helper_lbl.setText(f"Ready to connect to {dev.name}.")

    def _on_connect_clicked(self) -> None:
        dev = self._selected_device()
        if dev is None or self._busy:
            return
        prof = self._profile_combo.currentData()
        v4l2_drv = str(self._v4l2_driver_combo.currentData() or "usb_cam")
        enable_depth = bool(self._enable_depth_chk.isChecked())
        self.connect_requested.emit(dev, prof, v4l2_drv, enable_depth)

    def trigger_primary_action(self) -> None:
        if self._connect_btn.isEnabled():
            self._on_connect_clicked()

    def set_default_v4l2_driver(self, driver_key: str) -> None:
        for i in range(self._v4l2_driver_combo.count()):
            if self._v4l2_driver_combo.itemData(i) == driver_key:
                self._v4l2_driver_combo.setCurrentIndex(i)
                break

    def set_busy(self, busy: bool, msg: str = "") -> None:
        self._busy = busy
        self._refresh_btn.setEnabled(not busy)
        self._setup_btn.setEnabled(not busy)
        self._connect_btn.setEnabled((not busy) and (self._selected_device() is not None))
        if msg:
            self._helper_lbl.setText(msg)
        elif not busy:
            self._update_cta_state()

    def set_connected_state(self, connected: bool, summary: str) -> None:
        self._connected = connected
        self._disconnect_btn.setVisible(connected)
        self._disconnect_btn.setEnabled(connected)
        self._helper_lbl.setText(summary)
