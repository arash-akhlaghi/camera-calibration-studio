"""Graphical dependency setup & `pkexec` apt auto-installer dialog (zero terminal needed)."""

from __future__ import annotations

import logging
import subprocess
from typing import List, Optional

from ..dependencies import (
    DependencyItem,
    DependencyReport,
    build_pkexec_install_command,
    check_dependencies,
)
from ..qt_compat import (
    NoEditTriggers,
    QThread,
    QtGui,
    QtWidgets,
    ResizeInteractive,
    ResizeStretch,
    SelectRows,
    Signal,
)

logger = logging.getLogger("camera_calib_gui.setup")


class AptInstallWorker(QThread):
    """Runs `pkexec apt-get update && apt-get install -y ...` streaming output live."""

    output_line = Signal(str)
    finished_result = Signal(bool, int, str)  # ok, return_code, summary

    def __init__(self, packages: List[str]):
        super().__init__()
        self._packages = list(packages)
        self._proc: Optional[subprocess.Popen] = None
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass

    def run(self) -> None:
        try:
            cmd = build_pkexec_install_command(self._packages)
        except Exception as exc:
            self.finished_result.emit(False, -1, str(exc))
            return

        self.output_line.emit(f"Requesting administrator permission via pkexec for: {' '.join(self._packages)}")
        logger.info("Starting pkexec install for packages: %s", self._packages)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.rstrip()
                if txt:
                    self.output_line.emit(txt)
                    logger.info("[apt] %s", txt)
            rc = proc.wait()
        except FileNotFoundError:
            self.finished_result.emit(False, -2, "`pkexec` (polkit) is not installed on this system.")
            return
        except Exception as exc:
            self.finished_result.emit(False, -3, str(exc))
            return
        finally:
            self._proc = None

        if self._cancelled:
            self.finished_result.emit(False, rc, "Installation cancelled.")
        elif rc == 0:
            self.finished_result.emit(True, 0, "All selected packages installed successfully.")
        elif rc in (126, 127):
            self.finished_result.emit(False, rc, "Administrator authentication was dismissed or cancelled.")
        else:
            self.finished_result.emit(False, rc, f"apt-get exited with code {rc}. See log above for details.")


class SetupDialog(QtWidgets.QDialog):
    """Clean graphical setup dialog listing missing/available packages with one-click install."""

    ACTION_INSTALL_DONE = "installed"
    ACTION_USE_DIRECT = "direct_opencv"
    ACTION_SKIP = "skip"
    ACTION_CANCEL = "cancel"

    def __init__(
        self,
        report: DependencyReport,
        highlight_packages: Optional[List[str]] = None,
        allow_skip: bool = True,
        allow_direct_fallback: bool = True,
        heading: str = "System Dependencies & Camera Drivers",
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Camera Calibration Studio — {heading}")
        self.resize(820, 580)
        self.report = report
        self.selected_action = self.ACTION_CANCEL
        self._highlight = set(highlight_packages or [])
        self._worker: Optional[AptInstallWorker] = None

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)

        # Header summary banner
        self._banner = QtWidgets.QLabel()
        self._banner.setWordWrap(True)
        layout.addWidget(self._banner)

        # Dependency checklist table
        self._table = QtWidgets.QTableWidget()
        self._table.setColumnCount(5)
        self._table.setHorizontalHeaderLabels(["Install", "Package", "Component", "Tier", "Status"])
        self._table.setSelectionBehavior(SelectRows)
        self._table.setEditTriggers(NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        hh = self._table.horizontalHeader()
        hh.setSectionResizeMode(0, ResizeInteractive)
        hh.setSectionResizeMode(1, ResizeInteractive)
        hh.setSectionResizeMode(2, ResizeStretch)
        hh.setSectionResizeMode(3, ResizeInteractive)
        hh.setSectionResizeMode(4, ResizeInteractive)
        layout.addWidget(self._table, 1)

        # Live installer progress & output log
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        self._log_view = QtWidgets.QPlainTextEdit()
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumHeight(160)
        self._log_view.setVisible(False)
        self._log_view.setStyleSheet(
            "background-color: #0b0e14; color: #cbd5e1; border: 1px solid #2d3646; "
            "font-family: monospace; font-size: 11px;"
        )
        layout.addWidget(self._log_view)

        # Buttons
        btn_row = QtWidgets.QHBoxLayout()
        self._direct_btn = QtWidgets.QPushButton("Use Direct OpenCV/V4L2 Mode (No ROS 2)")
        self._direct_btn.setVisible(allow_direct_fallback)
        self._direct_btn.clicked.connect(self._on_use_direct)
        btn_row.addWidget(self._direct_btn)

        self._skip_btn = QtWidgets.QPushButton("Skip for Now")
        self._skip_btn.setVisible(allow_skip)
        self._skip_btn.clicked.connect(self._on_skip)
        btn_row.addWidget(self._skip_btn)

        btn_row.addStretch(1)

        self._cancel_btn = QtWidgets.QPushButton("Close")
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._cancel_btn)

        self._install_btn = QtWidgets.QPushButton("Install Automatically")
        self._install_btn.setProperty("accent", True)
        self._install_btn.setMinimumHeight(34)
        self._install_btn.clicked.connect(self._on_install_clicked)
        btn_row.addWidget(self._install_btn)
        layout.addLayout(btn_row)

        self._populate_table()

    def _populate_table(self) -> None:
        items = self.report.items
        self._table.setRowCount(len(items))
        tier_labels = {
            "core": "Required (Core)",
            "recommended": "Recommended",
            "ros_core": "ROS 2 Core",
            "optional_driver": "Optional Driver",
        }

        missing_count = 0
        for row, item in enumerate(items):
            chk = QtWidgets.QCheckBox()
            should_check = (not item.installed) and (
                (not self._highlight and item.tier in ("core", "recommended", "ros_core", "optional_driver"))
                or (item.apt_package in self._highlight)
                or (item.tier == "core")
            )
            chk.setChecked(should_check)
            chk.setEnabled(not item.installed)
            chk_wrap = QtWidgets.QWidget()
            cl = QtWidgets.QHBoxLayout(chk_wrap)
            cl.setContentsMargins(10, 0, 10, 0)
            cl.addWidget(chk)
            self._table.setCellWidget(row, 0, chk_wrap)

            pkg_item = QtWidgets.QTableWidgetItem(item.apt_package)
            desc_item = QtWidgets.QTableWidgetItem(f"{item.label} — {item.description}")
            tier_item = QtWidgets.QTableWidgetItem(tier_labels.get(item.tier, item.tier))
            status_item = QtWidgets.QTableWidgetItem("INSTALLED" if item.installed else "MISSING")

            if item.installed:
                status_item.setBackground(QtGui.QColor("#14532d"))
                status_item.setForeground(QtGui.QColor("#86efac"))
            else:
                missing_count += 1
                if item.tier == "core" or item.apt_package in self._highlight:
                    status_item.setBackground(QtGui.QColor("#7f1d1d"))
                    status_item.setForeground(QtGui.QColor("#fca5a5"))
                else:
                    status_item.setBackground(QtGui.QColor("#78350f"))
                    status_item.setForeground(QtGui.QColor("#fde68a"))
            f = status_item.font()
            f.setBold(True)
            status_item.setFont(f)

            self._table.setItem(row, 1, pkg_item)
            self._table.setItem(row, 2, desc_item)
            self._table.setItem(row, 3, tier_item)
            self._table.setItem(row, 4, status_item)

        self._table.resizeColumnToContents(0)
        self._table.resizeColumnToContents(1)
        self._table.resizeColumnToContents(3)
        self._table.resizeColumnToContents(4)

        ros_info = f"ROS 2 detected: <b>{self.report.ros_distro}</b>" if self.report.ros_distro else "ROS 2: <b>not found under /opt/ros/</b>"
        if missing_count == 0:
            self._banner.setText(f"✓ <b>All core tools and ROS 2 camera drivers are installed!</b> ({ros_info})")
            self._banner.setProperty("role", "badge-ok")
            self._install_btn.setEnabled(False)
            self._install_btn.setText("Everything Installed")
        else:
            if self._highlight:
                names = ", ".join(sorted(self._highlight))
                self._banner.setText(
                    f"<b>Driver package(s) needed:</b> {names}. "
                    f"Click <b>Install Automatically</b> to install via graphical polkit prompt (no terminal required). ({ros_info})"
                )
            else:
                self._banner.setText(
                    f"<b>{missing_count} package(s) missing.</b> Optional drivers never block the app. "
                    f"Select packages below and click <b>Install Automatically</b>. ({ros_info})"
                )
            self._banner.setProperty("role", "badge-warn")
            self._install_btn.setEnabled(True)
            self._install_btn.setText("Install Automatically")
        self._banner.style().unpolish(self._banner)
        self._banner.style().polish(self._banner)

    def selected_packages(self) -> List[str]:
        pkgs: List[str] = []
        for row, item in enumerate(self.report.items):
            if item.installed:
                continue
            wrap = self._table.cellWidget(row, 0)
            if wrap is None:
                continue
            chk = wrap.findChild(QtWidgets.QCheckBox)
            if chk is not None and chk.isChecked():
                pkgs.append(item.apt_package)
        return pkgs

    def _on_install_clicked(self) -> None:
        pkgs = self.selected_packages()
        if not pkgs:
            QtWidgets.QMessageBox.information(self, "Nothing Selected", "Check at least one missing package to install.")
            return

        self._install_btn.setEnabled(False)
        self._skip_btn.setEnabled(False)
        self._direct_btn.setEnabled(False)
        self._cancel_btn.setText("Cancel")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)  # Indeterminate live spinner
        self._log_view.setVisible(True)
        self._log_view.clear()

        self._worker = AptInstallWorker(pkgs)
        self._worker.output_line.connect(self._append_log)
        self._worker.finished_result.connect(self._on_install_done)
        self._worker.start()

    def _append_log(self, line: str) -> None:
        self._log_view.appendPlainText(line)

    def _on_install_done(self, ok: bool, _rc: int, summary: str) -> None:
        self._progress.setRange(0, 100)
        self._progress.setValue(100 if ok else 0)
        self._cancel_btn.setText("Close")
        self._skip_btn.setEnabled(True)
        self._direct_btn.setEnabled(True)

        self.report = check_dependencies()
        self._populate_table()
        if ok:
            self._banner.setText(f"✓ <b>{summary}</b>")
            self._banner.setProperty("role", "badge-ok")
            self._banner.style().unpolish(self._banner)
            self._banner.style().polish(self._banner)
            self.selected_action = self.ACTION_INSTALL_DONE
            if not self.report.missing_core and (not self._highlight or all(
                not any(i.apt_package == p and not i.installed for i in self.report.items) for p in self._highlight
            )):
                self.accept()
        else:
            self._banner.setText(f"<b>Installation did not complete:</b> {summary}")
            self._banner.setProperty("role", "badge-err")
            self._banner.style().unpolish(self._banner)
            self._banner.style().polish(self._banner)
            self._install_btn.setEnabled(True)

    def _on_use_direct(self) -> None:
        self.selected_action = self.ACTION_USE_DIRECT
        self.accept()

    def _on_skip(self) -> None:
        self.selected_action = self.ACTION_SKIP
        self.accept()

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)
            return
        self.selected_action = self.ACTION_CANCEL
        self.reject()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)
        super().closeEvent(event)
