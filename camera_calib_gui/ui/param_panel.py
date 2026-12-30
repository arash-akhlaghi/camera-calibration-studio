"""Human-friendly parameter tuning panel with Essential vs Advanced mode, quick reset, and search."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from ..models import ParamDescriptor
from ..param_rules import CATEGORY_ORDER, COUPLED_BOOL_GROUPS, is_geometry_locked_param
from ..qt_compat import (
    Horizontal,
    NoFrame,
    QSize,
    QtWidgets,
    ScrollBarAlwaysOff,
    Signal,
    SizePolicyExpanding,
)
from .icons import make_icon


# Maps parameter leaf names to `(friendly_label, plain_english_tooltip, is_essential)`
_FRIENDLY_META: Dict[str, Tuple[str, str, bool]] = {
    "enable_auto_exposure": (
        "Auto Exposure",
        "Turn off to lock exposure time manually so motion blur and brightness stay consistent during calibration.",
        True,
    ),
    "auto_exposure": (
        "Exposure Mode",
        "Choose Manual Mode to lock shutter speed and prevent brightness flicker while holding the board.",
        True,
    ),
    "autoexposure": (
        "Auto Exposure",
        "Turn off to lock exposure manually before calibrating.",
        True,
    ),
    "exposure_time_absolute": (
        "Exposure Time",
        "Controls how long the sensor gathers light. Lower = less blur (darker); higher = brighter (more blur).",
        True,
    ),
    "exposure": (
        "Exposure Time",
        "Manual sensor integration time. Lower values reduce motion blur during hand-held calibration.",
        True,
    ),
    "gain": (
        "Sensor Gain (ISO)",
        "Boosts brightness electronically. Keep low to minimize sensor grain/noise on checkerboard corners.",
        True,
    ),
    "brightness": (
        "Brightness",
        "Shifts overall image lightness up or down without changing shutter speed.",
        True,
    ),
    "contrast": (
        "Contrast",
        "Increases separation between black and white board squares for sharper corner detection.",
        True,
    ),
    "sharpness": (
        "Sharpness",
        "Enhances edge crispness around target corners. Avoid excessive ringing.",
        True,
    ),
    "gamma": (
        "Gamma",
        "Adjusts mid-tone brightness curve to balance shadows and highlights.",
        False,
    ),
    "saturation": (
        "Color Saturation",
        "Intensity of image colors (does not usually affect monochrome corner detection).",
        False,
    ),
    "hue": (
        "Hue",
        "Shifts overall color tint.",
        False,
    ),
    "enable_auto_white_balance": (
        "Auto White Balance",
        "Automatically adjusts color warmth to match room lighting.",
        True,
    ),
    "white_balance_automatic": (
        "Auto White Balance",
        "Automatically adjusts color warmth to match room lighting.",
        True,
    ),
    "auto_white_balance": (
        "Auto White Balance",
        "Automatically adjusts color warmth to match room lighting.",
        True,
    ),
    "white_balance_temperature": (
        "White Balance Temp",
        "Manual color temperature in Kelvin (disable Auto White Balance first).",
        True,
    ),
    "white_balance": (
        "White Balance",
        "Manual color temperature in Kelvin (disable Auto White Balance first).",
        True,
    ),
    "power_line_frequency": (
        "Anti-Flicker (Mains)",
        "Matches indoor lighting frequency (50 Hz / 60 Hz) to eliminate banding flicker.",
        True,
    ),
    "backlight_compensation": (
        "Backlight Boost",
        "Brightens foreground target when strong light is behind it.",
        False,
    ),
    "emitter_enabled": (
        "IR Laser Emitter",
        "Turns the depth projector pattern on/off. Turn off if dots confuse RGB/IR calibration.",
        True,
    ),
    "laser_power": (
        "IR Laser Power",
        "Adjusts depth projector intensity for RealSense RGB-D sensors.",
        True,
    ),
    "visual_preset": (
        "Depth Preset",
        "Sensor depth quality profile preset (RealSense).",
        False,
    ),
    "auto_exposure_priority": (
        "Allow FPS Drop for Light",
        "When off, keeps frame rate steady even in dim lighting.",
        False,
    ),
    "exposure_dynamic_framerate": (
        "Dynamic Frame Rate",
        "Allows webcam to slow FPS in low light for brighter frames.",
        False,
    ),
    "jpeg_quality": (
        "JPEG Quality",
        "Compression quality (higher = cleaner edges, slightly more bandwidth).",
        False,
    ),
}


def humanize_param(desc: ParamDescriptor) -> Tuple[str, str, bool]:
    """Return `(friendly_label, tooltip, is_essential)` for any ROS 2 or V4L2 parameter."""
    leaf = desc.name.lower().split(".")[-1]
    if leaf in _FRIENDLY_META:
        label, tip, ess = _FRIENDLY_META[leaf]
        # Disambiguate RGB vs Depth when both exist on RealSense
        if desc.name.startswith("depth_module.") and "depth" not in label.lower() and "laser" not in label.lower() and "emitter" not in label.lower():
            label = f"Depth {label}"
            ess = False  # Keep Essential view focused on main RGB/emitter controls
        # Avoid showing duplicate V4L2 + usb_cam (-1 placeholder) controls together in Essential mode
        if desc.source == "ros2" and leaf in ("brightness", "contrast", "saturation", "sharpness", "gain", "exposure", "autoexposure", "white_balance", "auto_white_balance") and desc.current_value in (-1, None):
            ess = False
        return label, tip, ess

    nice = leaf.replace("_", " ").strip().title() or desc.name
    tip = desc.description or f"Adjusts {desc.name} ({desc.source})."
    return nice, tip, False


def _format_val(val: Any) -> str:
    if isinstance(val, (list, dict)):
        return json.dumps(val)
    return str(val)


class _ParamRowControl(QtWidgets.QWidget):
    """Single parameter editor with friendly label, modified dot, slider/spinbox, and quick reset."""

    value_edited = Signal(str, str, object)  # source, name, new_value

    def __init__(self, desc: ParamDescriptor, parent=None):
        super().__init__(parent)
        self.desc = desc
        self.friendly_label, self.friendly_tip, self.is_essential = humanize_param(desc)
        self._dirty = False
        self._suppress = False
        self._locked = False
        self._advanced_mode = False

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 2, 4)
        layout.setSpacing(6)

        # Label stack (friendly name + subtle raw name in advanced mode)
        self._name_lbl = QtWidgets.QLabel()
        self._name_lbl.setMinimumWidth(115)
        self._name_lbl.setMaximumWidth(160)
        self._name_lbl.setWordWrap(True)
        tip_parts = [self.friendly_tip, f"\nTechnical name: [{desc.source}] {desc.name}"]
        if desc.min_value is not None or desc.max_value is not None:
            tip_parts.append(f"Range: [{desc.min_value}, {desc.max_value}] step={desc.step}")
        self._name_lbl.setToolTip("\n".join(tip_parts))
        layout.addWidget(self._name_lbl, 2)

        self._editor: Optional[QtWidgets.QWidget] = None
        self._slider: Optional[QtWidgets.QSlider] = None
        self._spin: Optional[QtWidgets.QWidget] = None

        if desc.value_type == "bool":
            chk = QtWidgets.QCheckBox("On" if desc.current_value else "Off")
            chk.setChecked(bool(desc.current_value))
            chk.toggled.connect(self._on_bool)
            self._editor = chk
            layout.addWidget(chk, 2)
        elif desc.value_type == "enum" and desc.choices:
            cmb = QtWidgets.QComboBox()
            cur_idx = 0
            for i, (code, label) in enumerate(sorted(desc.choices.items())):
                cmb.addItem(f"{label}", code)
                if code == desc.current_value:
                    cur_idx = i
            cmb.setCurrentIndex(cur_idx)
            cmb.currentIndexChanged.connect(self._on_enum)
            self._editor = cmb
            layout.addWidget(cmb, 2)
        elif desc.value_type == "int":
            has_bounded = (
                desc.min_value is not None
                and desc.max_value is not None
                and (desc.max_value - desc.min_value) <= 100000
                and desc.max_value > desc.min_value
            )
            spin = QtWidgets.QSpinBox()
            lo = max(-2147483647, int(desc.min_value) if desc.min_value is not None else -2147483647)
            hi = min(2147483647, int(desc.max_value) if desc.max_value is not None else 2147483647)
            spin.setRange(lo, hi)
            step = int(desc.step) if (desc.step and desc.step >= 1) else 1
            spin.setSingleStep(step)
            cur = int(desc.current_value) if desc.current_value is not None else max(lo, 0)
            spin.setValue(max(lo, min(hi, cur)))
            spin.setFixedWidth(68)
            spin.valueChanged.connect(self._on_int_spin)
            self._spin = spin
            if has_bounded:
                slider = QtWidgets.QSlider(Horizontal)
                slider.setRange(lo, hi)
                slider.setSingleStep(step)
                slider.setValue(spin.value())
                slider.valueChanged.connect(self._on_int_slider)
                self._slider = slider
                wrap = QtWidgets.QWidget()
                wl = QtWidgets.QHBoxLayout(wrap)
                wl.setContentsMargins(0, 0, 0, 0)
                wl.setSpacing(8)
                wl.addWidget(slider, 1)
                wl.addWidget(spin)
                self._editor = wrap
                layout.addWidget(wrap, 2)
            else:
                self._editor = spin
                layout.addWidget(spin, 2)
        elif desc.value_type == "float":
            spin_f = QtWidgets.QDoubleSpinBox()
            spin_f.setDecimals(3)
            lo_f = float(desc.min_value) if desc.min_value is not None else -1e6
            hi_f = float(desc.max_value) if desc.max_value is not None else 1e6
            spin_f.setRange(lo_f, hi_f)
            spin_f.setSingleStep(float(desc.step) if (desc.step and desc.step > 0) else 0.1)
            cur_f = float(desc.current_value) if desc.current_value is not None else 0.0
            spin_f.setValue(max(lo_f, min(hi_f, cur_f)))
            spin_f.setFixedWidth(74)
            spin_f.valueChanged.connect(self._on_float_spin)
            self._spin = spin_f
            if desc.min_value is not None and desc.max_value is not None and desc.max_value > desc.min_value:
                slider = QtWidgets.QSlider(Horizontal)
                slider.setRange(0, 1000)
                ratio = (spin_f.value() - lo_f) / (hi_f - lo_f)
                slider.setValue(int(round(max(0.0, min(1.0, ratio)) * 1000)))
                slider.valueChanged.connect(self._on_float_slider)
                self._slider = slider
                wrap = QtWidgets.QWidget()
                wl = QtWidgets.QHBoxLayout(wrap)
                wl.setContentsMargins(0, 0, 0, 0)
                wl.setSpacing(8)
                wl.addWidget(slider, 1)
                wl.addWidget(spin_f)
                self._editor = wrap
                layout.addWidget(wrap, 2)
            else:
                self._editor = spin_f
                layout.addWidget(spin_f, 2)
        else:
            edit = QtWidgets.QLineEdit(_format_val(desc.current_value))
            edit.editingFinished.connect(self._on_text)
            self._editor = edit
            layout.addWidget(edit, 2)

        # Quick status badge (AUTO / RO)
        if desc.read_only or desc.inactive:
            badge_txt = "RO" if desc.read_only else "AUTO"
            b_lbl = QtWidgets.QLabel(badge_txt)
            b_lbl.setProperty("role", "badge-warn" if desc.inactive else "hint")
            b_lbl.setToolTip(
                "Read-only setting reported by camera."
                if desc.read_only
                else "Currently managed by an Auto mode — switch Auto off to edit manually."
            )
            layout.addWidget(b_lbl)

        # Mini per-parameter reset button
        self._reset_btn = QtWidgets.QPushButton()
        self._reset_btn.setProperty("reset-mini", True)
        self._reset_btn.setIcon(make_icon("reset", "#91a0b5", 13))
        self._reset_btn.setIconSize(QSize(13, 13))
        self._reset_btn.setToolTip(f"Reset {self.friendly_label} to default ({desc.default_value})")
        self._reset_btn.setEnabled(not desc.read_only and desc.default_value is not None)
        self._reset_btn.clicked.connect(self._on_reset_clicked)
        layout.addWidget(self._reset_btn)

        if desc.read_only and self._editor is not None:
            self._editor.setEnabled(False)

        self._update_label()

    def set_advanced_mode(self, adv: bool) -> None:
        self._advanced_mode = adv
        self._update_label()

    def _update_label(self) -> None:
        dot = "<span style='color:#3b82f6; font-weight:700;'>●</span> " if self._dirty else ""
        if self._advanced_mode:
            sub = f"<br><span style='color:#64748b; font-size:10px;'>[{self.desc.source}] {self.desc.name}</span>"
        else:
            sub = ""
        self._name_lbl.setText(f"{dot}<b>{self.friendly_label}</b>{sub}")

    def mark_clean(self) -> None:
        self._dirty = False
        self._update_label()

    def set_geometry_locked(self, locked: bool) -> None:
        self._locked = locked
        if is_geometry_locked_param(self.desc.name) and self._editor is not None:
            self._editor.setEnabled((not locked) and (not self.desc.read_only))

    def get_value(self) -> Any:
        if self.desc.value_type == "bool":
            return bool(self._editor.isChecked())
        if self.desc.value_type == "enum" and self.desc.choices:
            return int(self._editor.currentData())
        if self.desc.value_type == "int":
            return int(self._spin.value())
        if self.desc.value_type == "float":
            return float(self._spin.value())
        raw = self._editor.text().strip()
        if self.desc.value_type in ("int_array", "float_array", "bool_array", "string_array"):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
        return raw

    def set_value_silent(self, val: Any, mark_dirty: bool = False) -> None:
        self._suppress = True
        try:
            if self.desc.value_type == "bool":
                b = bool(val) if not isinstance(val, str) else val.lower() in ("true", "1", "yes")
                self._editor.setChecked(b)
                self._editor.setText("On" if b else "Off")
            elif self.desc.value_type == "enum" and self.desc.choices:
                for i in range(self._editor.count()):
                    if self._editor.itemData(i) == int(val):
                        self._editor.setCurrentIndex(i)
                        break
            elif self.desc.value_type == "int":
                iv = int(round(float(val)))
                self._spin.setValue(iv)
                if self._slider is not None:
                    self._slider.setValue(self._spin.value())
            elif self.desc.value_type == "float":
                fv = float(val)
                self._spin.setValue(fv)
                if self._slider is not None and self.desc.max_value is not None and self.desc.min_value is not None:
                    span = self.desc.max_value - self.desc.min_value
                    if span > 0:
                        self._slider.setValue(int(round(((self._spin.value() - self.desc.min_value) / span) * 1000)))
            else:
                self._editor.setText(_format_val(val))
            self._dirty = mark_dirty
            self._update_label()
        finally:
            self._suppress = False

    def _on_reset_clicked(self) -> None:
        if self.desc.default_value is None or self.desc.read_only:
            return
        self.set_value_silent(self.desc.default_value, mark_dirty=True)
        self.value_edited.emit(self.desc.source, self.desc.name, self.desc.default_value)

    def _emit_edit(self, val: Any) -> None:
        if self._suppress:
            return
        self._dirty = True
        self._update_label()
        self.value_edited.emit(self.desc.source, self.desc.name, val)

    def _on_bool(self, checked: bool) -> None:
        self._editor.setText("On" if checked else "Off")
        self._emit_edit(bool(checked))

    def _on_enum(self, _idx: int) -> None:
        self._emit_edit(int(self._editor.currentData()))

    def _on_int_spin(self, val: int) -> None:
        if self._slider is not None and not self._suppress:
            self._slider.blockSignals(True)
            self._slider.setValue(val)
            self._slider.blockSignals(False)
        self._emit_edit(int(val))

    def _on_int_slider(self, val: int) -> None:
        if not self._suppress:
            self._spin.blockSignals(True)
            self._spin.setValue(val)
            self._spin.blockSignals(False)
        self._emit_edit(int(val))

    def _on_float_spin(self, val: float) -> None:
        if self._slider is not None and not self._suppress and self.desc.max_value is not None and self.desc.min_value is not None:
            span = self.desc.max_value - self.desc.min_value
            if span > 0:
                self._slider.blockSignals(True)
                self._slider.setValue(int(round(((val - self.desc.min_value) / span) * 1000)))
                self._slider.blockSignals(False)
        self._emit_edit(float(val))

    def _on_float_slider(self, pos: int) -> None:
        if self.desc.min_value is None or self.desc.max_value is None:
            return
        val = self.desc.min_value + (pos / 1000.0) * (self.desc.max_value - self.desc.min_value)
        if not self._suppress:
            self._spin.blockSignals(True)
            self._spin.setValue(val)
            self._spin.blockSignals(False)
        self._emit_edit(float(val))

    def _on_text(self) -> None:
        self._emit_edit(self.get_value())


class ParameterPanel(QtWidgets.QWidget):
    """Progressive-disclosure parameter panel: Essential Mode by default, All Parameters + Search for power users."""

    param_changed = Signal(str, str, object)  # source, name, value
    roi_pick_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._controls: Dict[str, _ParamRowControl] = {}
        self._pending_ros: Dict[str, Any] = {}
        self._pending_v4l2: Dict[str, Any] = {}
        self._categories: Dict[str, QtWidgets.QGroupBox] = {}
        self._geometry_locked = False
        self._roi_param_names: List[str] = []
        self._advanced_mode = False

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Segmented Essential / Advanced toggle + Reset All
        mode_row = QtWidgets.QHBoxLayout()
        mode_row.setSpacing(6)
        self._essential_btn = QtWidgets.QPushButton("Essential")
        self._essential_btn.setCheckable(True)
        self._essential_btn.setChecked(True)
        self._essential_btn.setProperty("pill", True)
        self._essential_btn.setToolTip("Show only the high-impact camera settings needed before calibration.")
        self._essential_btn.clicked.connect(lambda: self.set_advanced_mode(False))

        self._advanced_btn = QtWidgets.QPushButton("All Parameters")
        self._advanced_btn.setCheckable(True)
        self._advanced_btn.setChecked(False)
        self._advanced_btn.setProperty("pill", True)
        self._advanced_btn.setToolTip("Show every ROS 2 and V4L2 parameter exposed by the camera.")
        self._advanced_btn.clicked.connect(lambda: self.set_advanced_mode(True))

        mode_row.addWidget(self._essential_btn)
        mode_row.addWidget(self._advanced_btn)
        mode_row.addStretch(1)

        self._roi_btn = QtWidgets.QPushButton("AE ROI")
        self._roi_btn.setProperty("pill", True)
        self._roi_btn.setToolTip("Drag a rectangle on the video preview to set the auto-exposure region.")
        self._roi_btn.setVisible(False)
        self._roi_btn.clicked.connect(self.roi_pick_requested.emit)
        mode_row.addWidget(self._roi_btn)

        self._reset_all_btn = QtWidgets.QPushButton("Reset All")
        self._reset_all_btn.setIcon(make_icon("reset", "#91a0b5", 13))
        self._reset_all_btn.setToolTip("Queue default values for all modified/non-default parameters.")
        self._reset_all_btn.clicked.connect(self.reset_all_to_defaults)
        mode_row.addWidget(self._reset_all_btn)
        layout.addLayout(mode_row)

        # Search + Show Read-Only row
        search_row = QtWidgets.QHBoxLayout()
        search_row.setSpacing(8)
        self._search = QtWidgets.QLineEdit()
        self._search.setPlaceholderText("Search settings (exposure, gain, white balance, laser)…")
        self._search.textChanged.connect(self._apply_filter)
        search_row.addWidget(self._search, 1)

        self._show_ro_chk = QtWidgets.QCheckBox("Read-only")
        self._show_ro_chk.setChecked(False)
        self._show_ro_chk.setVisible(False)
        self._show_ro_chk.toggled.connect(self._apply_filter)
        search_row.addWidget(self._show_ro_chk)
        layout.addLayout(search_row)

        # Subtle pending edits status line
        self._pending_lbl = QtWidgets.QLabel("All settings match the camera.")
        self._pending_lbl.setProperty("role", "hint")
        layout.addWidget(self._pending_lbl)

        # Scroll area hosting category cards
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(ScrollBarAlwaysOff)
        self._scroll.setFrameShape(NoFrame)
        self._content = QtWidgets.QWidget()
        self._content.setSizePolicy(SizePolicyExpanding, SizePolicyExpanding)
        self._content_layout = QtWidgets.QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(2, 2, 4, 2)
        self._content_layout.setSpacing(10)
        self._content_layout.addStretch(1)
        self._scroll.setWidget(self._content)
        layout.addWidget(self._scroll, 1)

    def set_advanced_mode(self, advanced: bool) -> None:
        self._advanced_mode = bool(advanced)
        self._essential_btn.setChecked(not self._advanced_mode)
        self._advanced_btn.setChecked(self._advanced_mode)
        self._show_ro_chk.setVisible(self._advanced_mode)
        for ctrl in self._controls.values():
            ctrl.set_advanced_mode(self._advanced_mode)
        self._apply_filter()

    def is_advanced_mode(self) -> bool:
        return self._advanced_mode

    def populate(self, params: List[ParamDescriptor], preserve_pending: bool = False) -> None:
        if not preserve_pending:
            self._pending_ros.clear()
            self._pending_v4l2.clear()

        self._controls.clear()
        self._categories.clear()
        while self._content_layout.count() > 0:
            item = self._content_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        roi_names = [
            p.name for p in params
            if "auto_exposure_roi." in p.name.lower() and not p.read_only
        ]
        self._roi_param_names = roi_names
        self._roi_btn.setVisible(len(roi_names) >= 4)

        grouped: Dict[str, List[ParamDescriptor]] = {c: [] for c in CATEGORY_ORDER}
        for p in params:
            cat = p.category if p.category in grouped else "Other / Advanced"
            grouped[cat].append(p)

        for cat in CATEGORY_ORDER:
            items = grouped[cat]
            if not items:
                continue
            grp = QtWidgets.QGroupBox(cat.replace("&", "&&"))
            gl = QtWidgets.QVBoxLayout(grp)
            gl.setContentsMargins(8, 12, 8, 8)
            gl.setSpacing(2)
            for desc in sorted(items, key=lambda d: (not humanize_param(d)[2], d.source != "ros2", d.name)):
                row = _ParamRowControl(desc)
                row.set_advanced_mode(self._advanced_mode)
                row.value_edited.connect(self._on_row_edited)
                row.set_geometry_locked(self._geometry_locked)
                key = desc.key
                if preserve_pending:
                    if desc.source == "ros2" and desc.name in self._pending_ros:
                        row.set_value_silent(self._pending_ros[desc.name], mark_dirty=True)
                    elif desc.source == "v4l2" and desc.name in self._pending_v4l2:
                        row.set_value_silent(self._pending_v4l2[desc.name], mark_dirty=True)
                self._controls[key] = row
                gl.addWidget(row)
            self._categories[cat] = grp
            self._content_layout.addWidget(grp)

        self._content_layout.addStretch(1)
        self._apply_filter()
        self._update_pending_label()

    def reset_all_to_defaults(self) -> None:
        count = 0
        for ctrl in self._controls.values():
            if ctrl.desc.read_only or ctrl.desc.default_value is None:
                continue
            if not self._advanced_mode and not ctrl.is_essential:
                continue
            if ctrl.get_value() != ctrl.desc.default_value or ctrl._dirty:
                ctrl.set_value_silent(ctrl.desc.default_value, mark_dirty=True)
                if ctrl.desc.source == "ros2":
                    self._pending_ros[ctrl.desc.name] = ctrl.desc.default_value
                else:
                    self._pending_v4l2[ctrl.desc.name] = ctrl.desc.default_value
                count += 1
        self._update_pending_label()
        if count:
            self.param_changed.emit("bulk", "reset_all", count)

    def _on_row_edited(self, source: str, name: str, val: Any) -> None:
        if source == "ros2":
            self._pending_ros[name] = val
            for group in COUPLED_BOOL_GROUPS:
                if name in group:
                    for peer in group:
                        if peer != name and f"ros2:{peer}" in self._controls:
                            self._controls[f"ros2:{peer}"].set_value_silent(bool(val), mark_dirty=True)
                            self._pending_ros[peer] = bool(val)
        else:
            self._pending_v4l2[name] = val
        self._update_pending_label()
        self.param_changed.emit(source, name, val)

    def _apply_filter(self) -> None:
        query = self._search.text().strip().lower()
        show_ro = self._show_ro_chk.isChecked() and self._advanced_mode
        essential_total = sum(1 for c in self._controls.values() if c.is_essential and not c.desc.read_only)

        for cat, grp in self._categories.items():
            visible_count = 0
            for i in range(grp.layout().count()):
                w = grp.layout().itemAt(i).widget()
                if not isinstance(w, _ParamRowControl):
                    continue
                if w.desc.read_only and not show_ro:
                    w.setVisible(False)
                    continue
                # In Essential mode (when not searching), show only essential params (unless camera has none)
                if not self._advanced_mode and not query and essential_total > 0 and not w.is_essential and not w._dirty:
                    w.setVisible(False)
                    continue
                match = (
                    not query
                    or query in w.friendly_label.lower()
                    or query in w.desc.name.lower()
                    or query in w.desc.category.lower()
                    or query in w.friendly_tip.lower()
                )
                w.setVisible(match)
                if match:
                    visible_count += 1
            grp.setVisible(visible_count > 0)

    def _update_pending_label(self) -> None:
        total = len(self._pending_ros) + len(self._pending_v4l2)
        if total == 0:
            self._pending_lbl.setText("All settings match the camera.")
            self._pending_lbl.setStyleSheet("color: #22c55e; font-size: 12px;")
        else:
            self._pending_lbl.setText(
                f"<span style='color:#3b82f6;'>●</span> <b>{total}</b> unsaved change(s) — click Verify & Continue to apply and confirm."
            )
            self._pending_lbl.setStyleSheet("font-size: 12px;")

    def apply_roi_rect(self, left: int, top: int, right: int, bottom: int) -> List[str]:
        prefixes = sorted({n.rsplit(".", 1)[0] for n in self._roi_param_names})
        chosen = next((p for p in prefixes if "rgb" in p.lower() or "color" in p.lower()), prefixes[0] if prefixes else "")
        if not chosen:
            return []
        applied: List[str] = []
        for leaf, val in {"left": left, "top": top, "right": right, "bottom": bottom}.items():
            full = f"{chosen}.{leaf}"
            key = f"ros2:{full}"
            if key in self._controls:
                self._controls[key].set_value_silent(int(val), mark_dirty=True)
                self._pending_ros[full] = int(val)
                applied.append(f"{full}={val}")
        self._update_pending_label()
        return applied

    def get_pending_changes(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        return dict(self._pending_ros), dict(self._pending_v4l2)

    def clear_pending(self) -> None:
        self._pending_ros.clear()
        self._pending_v4l2.clear()
        for ctrl in self._controls.values():
            ctrl.mark_clean()
        self._update_pending_label()

    def load_preset_values(self, ros_params: Dict[str, Any], v4l2_params: Dict[str, Any]) -> Tuple[int, int]:
        matched = 0
        skipped = 0
        for name, val in ros_params.items():
            key = f"ros2:{name}"
            if key in self._controls and not self._controls[key].desc.read_only:
                self._controls[key].set_value_silent(val, mark_dirty=True)
                self._pending_ros[name] = val
                matched += 1
            else:
                skipped += 1
        for name, val in v4l2_params.items():
            key = f"v4l2:{name}"
            if key in self._controls and not self._controls[key].desc.read_only:
                self._controls[key].set_value_silent(val, mark_dirty=True)
                self._pending_v4l2[name] = val
                matched += 1
            else:
                skipped += 1
        self._update_pending_label()
        self._apply_filter()
        return matched, skipped

    def get_all_current_values(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        ros_map: Dict[str, Any] = {}
        v4l2_map: Dict[str, Any] = {}
        for ctrl in self._controls.values():
            if ctrl.desc.read_only:
                continue
            val = ctrl.get_value()
            if ctrl.desc.source == "ros2":
                ros_map[ctrl.desc.name] = val
            else:
                v4l2_map[ctrl.desc.name] = val
        return ros_map, v4l2_map

    def set_geometry_locked(self, locked: bool) -> None:
        self._geometry_locked = locked
        for ctrl in self._controls.values():
            ctrl.set_geometry_locked(locked)
