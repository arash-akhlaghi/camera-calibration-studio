"""Step 2: Calm, preview-dominant parameter tuning with 3-phase Closed-Loop Auto-Tuner."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from ..auto_tuner import IterationRecord, TuningReport, VLMConfig
from ..models import ParamDescriptor, StreamTelemetry
from ..qt_compat import Horizontal, NoFrame, QtWidgets, Signal
from .histogram_widget import HistogramWidget
from .icons import make_icon
from .param_panel import ParameterPanel
from .video_canvas import VideoCanvas


class TuneStepWidget(QtWidgets.QWidget):
    apply_live_requested = Signal(object, object)              # ros_changes, v4l2_changes
    verify_and_proceed_requested = Signal(object, object)
    refresh_params_requested = Signal()
    save_preset_requested = Signal()
    load_preset_requested = Signal()
    auto_tune_requested = Signal(int, object, bool, object)    # max_iter, roi_px, use_vlm, VLMConfig
    auto_tune_cancel_requested = Signal()
    keep_tuned_requested = Signal(object)                      # TuningReport
    revert_tuned_requested = Signal(object)                    # TuningReport

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False
        self._tuning = False
        self._roi_target = "ae_roi"  # "ae_roi" or "priority_roi"
        self._priority_roi_px: Optional[Tuple[int, int, int, int]] = None
        self._active_report: Optional[TuningReport] = None
        self._comparing_tuned = False

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(18, 12, 18, 10)
        layout.setSpacing(10)

        # Compact calm header
        hdr = QtWidgets.QHBoxLayout()
        tcol = QtWidgets.QVBoxLayout()
        tcol.setSpacing(2)
        t = QtWidgets.QLabel("Tune Image & Lighting")
        t.setProperty("role", "title")
        sub = QtWidgets.QLabel(
            "Run one-click closed-loop Auto-Tune (one verified change at a time) or adjust settings manually."
        )
        sub.setProperty("role", "hint")
        tcol.addWidget(t)
        tcol.addWidget(sub)
        hdr.addLayout(tcol, 1)

        self._load_btn = QtWidgets.QPushButton("Load Preset")
        self._load_btn.setProperty("ghost", True)
        self._load_btn.setIcon(make_icon("folder", "#91a0b5", 14))
        self._load_btn.clicked.connect(self.load_preset_requested.emit)
        self._save_btn = QtWidgets.QPushButton("Save Preset")
        self._save_btn.setProperty("ghost", True)
        self._save_btn.setIcon(make_icon("save", "#91a0b5", 14))
        self._save_btn.clicked.connect(self.save_preset_requested.emit)
        self._reintrospect_btn = QtWidgets.QPushButton("Reload")
        self._reintrospect_btn.setProperty("ghost", True)
        self._reintrospect_btn.setIcon(make_icon("refresh", "#91a0b5", 14))
        self._reintrospect_btn.clicked.connect(self.refresh_params_requested.emit)
        hdr.addWidget(self._load_btn)
        hdr.addWidget(self._save_btn)
        hdr.addWidget(self._reintrospect_btn)
        layout.addLayout(hdr)

        # Resizable splitter: preview dominates ~60% width
        splitter = QtWidgets.QSplitter(Horizontal)

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 8, 0)
        ll.setSpacing(10)

        self._canvas = VideoCanvas("Connecting live video preview…")
        self._canvas.roi_selected.connect(self._on_roi_selected)
        ll.addWidget(self._canvas, 1)

        self._hist = HistogramWidget()
        ll.addWidget(self._hist)

        self._stream_warn = QtWidgets.QLabel("")
        self._stream_warn.setWordWrap(True)
        self._stream_warn.setProperty("role", "badge-err")
        self._stream_warn.setVisible(False)
        ll.addWidget(self._stream_warn)
        splitter.addWidget(left)

        # Scrollable right sidebar holding Auto-Tune card + Manual Parameter Panel
        right_scroll = QtWidgets.QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(NoFrame)
        right_scroll.setMinimumWidth(420)
        right_col = QtWidgets.QWidget()
        rcl = QtWidgets.QVBoxLayout(right_col)
        rcl.setContentsMargins(0, 0, 4, 0)
        rcl.setSpacing(10)

        # --- Closed-Loop Auto-Tune Image Card ---
        tune_card = QtWidgets.QFrame()
        tune_card.setProperty("card", True)
        tl = QtWidgets.QVBoxLayout(tune_card)
        tl.setContentsMargins(12, 10, 12, 10)
        tl.setSpacing(8)

        thdr = QtWidgets.QHBoxLayout()
        t_lbl = QtWidgets.QLabel("<b>Auto-Tune Image</b>")
        t_lbl.setStyleSheet("font-size: 13px;")
        thdr.addWidget(t_lbl)
        thdr.addStretch(1)
        self._score_pill = QtWidgets.QLabel("")
        self._score_pill.setProperty("role", "status-pill")
        self._score_pill.setVisible(False)
        thdr.addWidget(self._score_pill)
        tl.addLayout(thdr)

        # Mode selector + iterations + ROI
        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.setSpacing(6)
        self._mode_combo = QtWidgets.QComboBox()
        self._mode_combo.addItem("Fast Offline (Default)", False)
        self._mode_combo.addItem("AI Vision Assist (VLM)", True)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        ctrl_row.addWidget(self._mode_combo, 1)

        ctrl_row.addWidget(QtWidgets.QLabel("Steps:"))
        self._iter_spin = QtWidgets.QSpinBox()
        self._iter_spin.setRange(6, 16)
        self._iter_spin.setValue(10)
        self._iter_spin.setFixedWidth(54)
        self._iter_spin.setToolTip("Maximum one-change-at-a-time tuning iterations (6–16).")
        ctrl_row.addWidget(self._iter_spin)

        self._roi_btn = QtWidgets.QPushButton("Priority ROI")
        self._roi_btn.setProperty("pill", True)
        self._roi_btn.setIcon(make_icon("capture", "#e6edf3", 12))
        self._roi_btn.setToolTip("Draw a box around distant objects or target area to prioritize clarity there.")
        self._roi_btn.clicked.connect(self._on_priority_roi_clicked)
        ctrl_row.addWidget(self._roi_btn)

        self._clear_roi_btn = QtWidgets.QPushButton("✕")
        self._clear_roi_btn.setProperty("reset-mini", True)
        self._clear_roi_btn.setToolTip("Clear priority area (evaluate whole frame).")
        self._clear_roi_btn.setVisible(False)
        self._clear_roi_btn.clicked.connect(self._clear_priority_roi)
        ctrl_row.addWidget(self._clear_roi_btn)
        tl.addLayout(ctrl_row)

        # Expandable optional VLM settings (hidden in default Offline mode)
        self._vlm_box = QtWidgets.QFrame()
        self._vlm_box.setVisible(False)
        self._vlm_box.setStyleSheet("QFrame { background-color: #0c1016; border: 1px solid #2a3545; border-radius: 6px; }")
        vl = QtWidgets.QGridLayout(self._vlm_box)
        vl.setContentsMargins(8, 6, 8, 6)
        vl.setSpacing(6)
        vl.addWidget(QtWidgets.QLabel("Endpoint:"), 0, 0)
        self._vlm_url = QtWidgets.QLineEdit("http://localhost:11434/v1/chat/completions")
        vl.addWidget(self._vlm_url, 0, 1)
        vl.addWidget(QtWidgets.QLabel("Model:"), 1, 0)
        self._vlm_model = QtWidgets.QLineEdit("llava")
        vl.addWidget(self._vlm_model, 1, 1)
        vl.addWidget(QtWidgets.QLabel("API Key:"), 2, 0)
        self._vlm_key = QtWidgets.QLineEdit()
        self._vlm_key.setPlaceholderText("optional (blank for local Ollama)")
        self._vlm_key.setEchoMode(QtWidgets.QLineEdit.Password)
        vl.addWidget(self._vlm_key, 2, 1)
        tl.addWidget(self._vlm_box)

        # Primary Auto-Tune button
        self._tune_btn = QtWidgets.QPushButton("Auto-Tune Camera")
        self._tune_btn.setProperty("accent", True)
        self._tune_btn.setIcon(make_icon("sparkles", "#ffffff", 14))
        self._tune_btn.setMinimumHeight(34)
        self._tune_btn.setToolTip("3-phase closed-loop search with driver readback & instant rollback on degradation.")
        self._tune_btn.clicked.connect(self._on_tune_clicked)
        tl.addWidget(self._tune_btn)

        # Progress bar & live iteration feed log
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        tl.addWidget(self._progress)

        self._phase_lbl = QtWidgets.QLabel("")
        self._phase_lbl.setProperty("role", "hint")
        self._phase_lbl.setWordWrap(True)
        self._phase_lbl.setVisible(False)
        tl.addWidget(self._phase_lbl)

        self._feed_log = QtWidgets.QPlainTextEdit()
        self._feed_log.setReadOnly(True)
        self._feed_log.setMaximumHeight(92)
        self._feed_log.setVisible(False)
        self._feed_log.setStyleSheet("font-family: monospace; font-size: 11px;")
        tl.addWidget(self._feed_log)

        # Result Comparison View (Metrics + Changed Params + Apply & Keep / Revert)
        self._result_wrap = QtWidgets.QWidget()
        self._result_wrap.setVisible(False)
        orl = QtWidgets.QVBoxLayout(self._result_wrap)
        orl.setContentsMargins(0, 2, 0, 0)
        orl.setSpacing(6)

        self._verdict_lbl = QtWidgets.QLabel("")
        self._verdict_lbl.setWordWrap(True)
        orl.addWidget(self._verdict_lbl)

        self._metrics_card = QtWidgets.QFrame()
        self._metrics_card.setStyleSheet(
            "QFrame { background-color: #0c1016; border: 1px solid #2a3545; border-radius: 8px; }"
            "QLabel { border: none; background: transparent; padding: 1px 4px; font-size: 12px; }"
        )
        mg = QtWidgets.QGridLayout(self._metrics_card)
        mg.setContentsMargins(10, 7, 10, 7)
        mg.setHorizontalSpacing(10)
        mg.setVerticalSpacing(3)
        for col, htxt in enumerate(("Metric", "Before", "After", "Δ")):
            mg.addWidget(QtWidgets.QLabel(f"<b style='color:#91a0b5;'>{htxt}</b>"), 0, col)
        self._metric_rows: List[Tuple[QtWidgets.QLabel, QtWidgets.QLabel, QtWidgets.QLabel]] = []
        for r_i, mname in enumerate(
            ("Brightness", "Contrast", "Sharpness", "Edge Density", "Lit Pixels %", "Clipped %", "Noise"),
            start=1,
        ):
            mg.addWidget(QtWidgets.QLabel(mname), r_i, 0)
            b_l = QtWidgets.QLabel("—")
            b_l.setProperty("role", "hint")
            a_l = QtWidgets.QLabel("—")
            d_l = QtWidgets.QLabel("—")
            mg.addWidget(b_l, r_i, 1)
            mg.addWidget(a_l, r_i, 2)
            mg.addWidget(d_l, r_i, 3)
            self._metric_rows.append((b_l, a_l, d_l))
        mg.setColumnStretch(0, 1)
        orl.addWidget(self._metrics_card)

        self._params_summary_lbl = QtWidgets.QLabel("")
        self._params_summary_lbl.setWordWrap(True)
        self._params_summary_lbl.setStyleSheet(
            "background-color: #0c1016; border: 1px solid #2a3545; border-radius: 6px; padding: 6px 8px; font-family: monospace; font-size: 11px;"
        )
        orl.addWidget(self._params_summary_lbl)

        self._notes_lbl = QtWidgets.QLabel("")
        self._notes_lbl.setWordWrap(True)
        self._notes_lbl.setProperty("role", "hint")
        orl.addWidget(self._notes_lbl)

        kr_row = QtWidgets.QHBoxLayout()
        kr_row.setSpacing(8)
        self._revert_btn = QtWidgets.QPushButton("Revert to Baseline")
        self._revert_btn.clicked.connect(self._on_revert_clicked)
        self._keep_btn = QtWidgets.QPushButton("Apply && Keep")
        self._keep_btn.setProperty("success", True)
        self._keep_btn.clicked.connect(self._on_keep_clicked)
        kr_row.addWidget(self._revert_btn)
        kr_row.addWidget(self._keep_btn)
        orl.addLayout(kr_row)
        tl.addWidget(self._result_wrap)

        rcl.addWidget(tune_card)

        # Manual Parameter Panel card
        right_card = QtWidgets.QFrame()
        right_card.setProperty("card", True)
        rl = QtWidgets.QVBoxLayout(right_card)
        rl.setContentsMargins(12, 10, 12, 10)
        rl.setSpacing(8)

        self._param_notes = QtWidgets.QLabel("")
        self._param_notes.setWordWrap(True)
        self._param_notes.setProperty("role", "badge-info")
        self._param_notes.setVisible(False)
        rl.addWidget(self._param_notes)

        self._panel = ParameterPanel()
        self._panel.setMinimumHeight(260)
        self._panel.roi_pick_requested.connect(self._start_ae_roi_drag)
        rl.addWidget(self._panel, 1)
        rcl.addWidget(right_card, 1)

        right_scroll.setWidget(right_col)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 12)
        splitter.setStretchFactor(1, 8)
        splitter.setSizes([720, 510])
        layout.addWidget(splitter, 1)
        outer.addWidget(body, 1)

        # Consistent bottom action bar
        bar = QtWidgets.QFrame()
        bar.setProperty("role", "action-bar")
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(20, 12, 20, 12)
        bl.setSpacing(12)

        self._helper_lbl = QtWidgets.QLabel(
            "Run Auto-Tune or adjust manually, then click Verify & Continue to lock settings for calibration."
        )
        self._helper_lbl.setProperty("role", "helper")
        bl.addWidget(self._helper_lbl, 1)

        self._apply_only_btn = QtWidgets.QPushButton("Apply Live")
        self._apply_only_btn.setToolTip("Apply pending changes now and stay on this screen to preview.")
        self._apply_only_btn.clicked.connect(self._emit_apply_only)
        bl.addWidget(self._apply_only_btn)

        self._verify_next_btn = QtWidgets.QPushButton("Verify && Continue →")
        self._verify_next_btn.setProperty("accent", True)
        self._verify_next_btn.setMinimumHeight(38)
        self._verify_next_btn.setToolTip("Apply and read back every setting on the camera before calibrating (Enter)")
        self._verify_next_btn.clicked.connect(self._emit_verify_and_proceed)
        bl.addWidget(self._verify_next_btn)
        outer.addWidget(bar)

    @property
    def parameter_panel(self) -> ParameterPanel:
        return self._panel

    @property
    def is_comparing_tuned(self) -> bool:
        return self._comparing_tuned

    def set_parameters(self, params: List[ParamDescriptor], notes: List[str], preserve_pending: bool = False) -> None:
        self._panel.populate(params, preserve_pending=preserve_pending)
        if notes:
            self._param_notes.setText(" · ".join(notes))
            self._param_notes.setVisible(True)
        else:
            self._param_notes.setVisible(False)

    def update_frame(self, bgr: np.ndarray) -> None:
        if not self._comparing_tuned:
            self._canvas.set_frame(bgr)

    def update_telemetry(self, t: StreamTelemetry) -> None:
        self._hist.update_histogram(t.histogram, t.underexposed_pct, t.overexposed_pct, t.mean_luma)
        if t.last_error:
            self._stream_warn.setText(t.last_error)
            self._stream_warn.setVisible(True)
        else:
            self._stream_warn.setVisible(False)

    def _on_mode_changed(self) -> None:
        self._vlm_box.setVisible(bool(self._mode_combo.currentData()))

    # --- ROI Drag (shared cleanly between AE ROI and Priority Area ROI) ---

    def _start_ae_roi_drag(self) -> None:
        self._roi_target = "ae_roi"
        self._canvas.set_roi_mode(True)
        self._canvas.show_toast("Drag a box on the video to set Auto-Exposure ROI", tone="warn", duration_ms=2600)
        self._helper_lbl.setText("Drag across the video preview to select your auto-exposure region.")

    def _on_priority_roi_clicked(self) -> None:
        self._roi_target = "priority_roi"
        self._canvas.set_roi_mode(True)
        self._canvas.show_toast("Drag a box around distant objects or target area", tone="warn", duration_ms=2600)
        self._helper_lbl.setText("Drag across the preview to mark the priority area for Auto-Tune.")

    def _clear_priority_roi(self) -> None:
        self._priority_roi_px = None
        self._roi_btn.setText("Priority ROI")
        self._clear_roi_btn.setVisible(False)
        self._canvas.set_active_roi_overlay(None)

    def _on_roi_selected(self, l: int, t: int, r: int, b: int) -> None:
        if self._roi_target == "priority_roi":
            self._priority_roi_px = (l, t, r, b)
            self._roi_btn.setText("ROI Set")
            self._clear_roi_btn.setVisible(True)
            self._canvas.show_toast("Priority area set for Auto-Tune", tone="good", duration_ms=1700)
            return
        applied = self._panel.apply_roi_rect(l, t, r, b)
        if applied:
            self._canvas.show_toast("AE ROI queued — click Verify & Continue", tone="good", duration_ms=1800)
            self._helper_lbl.setText("Auto-exposure region queued. Click Apply Live or Verify & Continue.")
        else:
            self._helper_lbl.setText("This camera does not expose writable auto-exposure ROI settings.")

    # --- Auto-Tune State & Live Iteration Log ---

    def _on_tune_clicked(self) -> None:
        if self._tuning:
            self.auto_tune_cancel_requested.emit()
            self._tune_btn.setEnabled(False)
            self._phase_lbl.setText("Cancelling and restoring baseline settings…")
            return
        self._exit_comparison_view()
        self._feed_log.clear()
        self.set_tuning(True)
        vlm_cfg = VLMConfig(
            endpoint_url=self._vlm_url.text().strip(),
            model=self._vlm_model.text().strip() or "llava",
            api_key=self._vlm_key.text().strip(),
        )
        self.auto_tune_requested.emit(
            int(self._iter_spin.value()),
            self._priority_roi_px,
            bool(self._mode_combo.currentData()),
            vlm_cfg,
        )

    def set_tuning(self, running: bool) -> None:
        self._tuning = running
        self._mode_combo.setEnabled(not running)
        self._iter_spin.setEnabled(not running)
        self._roi_btn.setEnabled(not running)
        self._apply_only_btn.setEnabled((not running) and (not self._busy))
        self._verify_next_btn.setEnabled((not running) and (not self._busy))
        self._reintrospect_btn.setEnabled((not running) and (not self._busy))
        self._progress.setVisible(running)
        self._phase_lbl.setVisible(running)
        self._feed_log.setVisible(running or bool(self._feed_log.toPlainText().strip()))
        self._result_wrap.setVisible(False)
        if running:
            self._progress.setValue(0)
            self._phase_lbl.setText("Phase 0: Identifying parameters & capturing baseline…")
            self._tune_btn.setText("Cancel && Restore")
            self._tune_btn.setProperty("accent", False)
            self._tune_btn.setProperty("danger", True)
            self._tune_btn.setIcon(make_icon("pause", "#fca5a5", 14))
        else:
            self._tune_btn.setEnabled(True)
            self._tune_btn.setText("Auto-Tune Camera")
            self._tune_btn.setProperty("danger", False)
            self._tune_btn.setProperty("accent", True)
            self._tune_btn.setIcon(make_icon("sparkles", "#ffffff", 14))
        self._tune_btn.style().unpolish(self._tune_btn)
        self._tune_btn.style().polish(self._tune_btn)

    def update_tune_progress(self, pct: int, phase_label: str, rec: Optional[IterationRecord]) -> None:
        self._progress.setValue(pct)
        self._phase_lbl.setText(phase_label)
        if rec is not None:
            line = (
                f"Iter {rec.iteration} [{rec.logical_param}]: "
                f"{rec.prev_value} → {rec.requested_value} | {rec.outcome} — {rec.reason}"
            )
            self._feed_log.appendPlainText(line)
            self._score_pill.setVisible(True)
            self._score_pill.setText(f"Score {rec.score_after:.1f}")

    def show_tuning_report(self, report: TuningReport) -> None:
        self.set_tuning(False)
        self._active_report = report
        if report.cancelled:
            self._score_pill.setVisible(False)
            self._helper_lbl.setText("Auto-Tune cancelled — baseline camera settings restored.")
            return

        b = report.baseline_metrics
        a = report.final_metrics
        cmp_r = report.comparison
        role = "badge-ok" if cmp_r.verdict == "IMPROVED" else ("badge-err" if cmp_r.verdict == "DEGRADED" else "badge-info")
        self._verdict_lbl.setProperty("role", role)
        self._verdict_lbl.setText(f"<b>{cmp_r.verdict}:</b> {cmp_r.summary}")
        self._verdict_lbl.style().unpolish(self._verdict_lbl)
        self._verdict_lbl.style().polish(self._verdict_lbl)

        clip_b = b.highlight_clip_pct + b.shadow_clip_pct
        clip_a = a.highlight_clip_pct + a.shadow_clip_pct
        metric_specs = [
            (f"{b.mean_brightness:.0f}", f"{a.mean_brightness:.0f}", f"{a.mean_brightness - b.mean_brightness:+.0f}", abs(a.mean_brightness - 125) <= abs(b.mean_brightness - 125) + 2),
            (f"{b.contrast:.1f}", f"{a.contrast:.1f}", f"{a.contrast - b.contrast:+.1f}", a.contrast >= b.contrast - 0.5),
            (f"{b.sharpness:.0f}", f"{a.sharpness:.0f}", f"{a.sharpness - b.sharpness:+.0f}", a.sharpness >= b.sharpness - 2.0),
            (f"{b.edge_density*100:.2f}%", f"{a.edge_density*100:.2f}%", f"{(a.edge_density - b.edge_density)*100:+.2f}%", a.edge_density >= b.edge_density - 0.002),
            (f"{b.lit_pixel_pct:.1f}%", f"{a.lit_pixel_pct:.1f}%", f"{a.lit_pixel_pct - b.lit_pixel_pct:+.1f}%", a.lit_pixel_pct >= b.lit_pixel_pct - 0.5),
            (f"{clip_b:.1f}%", f"{clip_a:.1f}%", f"{clip_a - clip_b:+.1f}%", clip_a <= clip_b + 0.1),
            (f"{b.noise_estimate:.2f}", f"{a.noise_estimate:.2f}", f"{a.noise_estimate - b.noise_estimate:+.2f}", a.noise_estimate <= b.noise_estimate + 0.4),
        ]
        for (b_l, a_l, d_l), (bs, as_, ds, good) in zip(self._metric_rows, metric_specs):
            b_l.setText(bs)
            col = "#22c55e" if good else "#ef4444"
            a_l.setText(f"<b>{as_}</b>")
            d_l.setText(f"<b style='color:{col};'>{ds}</b>")

        if report.changed_params:
            lines = [f"{r.logical_name} ({r.param_name}): {r.before} → {r.after}" for r in report.changed_params]
            self._params_summary_lbl.setText("\n".join(lines))
            self._params_summary_lbl.setVisible(True)
        else:
            self._params_summary_lbl.setText("No parameter changes beat the baseline.")
            self._params_summary_lbl.setVisible(True)

        self._notes_lbl.setText(" · ".join(report.notes) if report.notes else f"Judge: {report.judge_used} · {len(report.history)} step(s)")
        delta = a.composite_score - b.composite_score
        self._score_pill.setText(f"<span style='color:#22c55e;'>●</span>  {b.composite_score:.1f} → {a.composite_score:.1f} ({delta:+.1f})")
        self._score_pill.setVisible(True)
        self._result_wrap.setVisible(True)

        if report.baseline_frame is not None and report.final_frame is not None:
            self._comparing_tuned = True
            self._canvas.set_labels("BEFORE · BASELINE", "AFTER · TUNED")
            self._canvas.set_view_mode("split")
            self._canvas.set_pair(report.baseline_frame, report.final_frame)
            self._helper_lbl.setText("Drag the split handle to compare Before vs After, then Apply & Keep or Revert.")

    def _exit_comparison_view(self) -> None:
        self._comparing_tuned = False
        self._result_wrap.setVisible(False)
        self._canvas.set_view_mode("single")
        self._canvas.set_labels("RAW", "RECTIFIED")

    def _on_keep_clicked(self) -> None:
        rep = self._active_report
        self._exit_comparison_view()
        if rep is not None:
            self.keep_tuned_requested.emit(rep)
            self._helper_lbl.setText("Tuned settings applied! Click Verify & Continue to lock them for calibration.")

    def _on_revert_clicked(self) -> None:
        rep = self._active_report
        self._exit_comparison_view()
        if rep is not None:
            self.revert_tuned_requested.emit(rep)
            self._helper_lbl.setText("Reverting camera back to baseline settings…")

    # --- Manual footer signals ---

    def _emit_apply_only(self) -> None:
        ros_c, v4l2_c = self._panel.get_pending_changes()
        self.apply_live_requested.emit(ros_c, v4l2_c)

    def _emit_verify_and_proceed(self) -> None:
        ros_c, v4l2_c = self._panel.get_pending_changes()
        self.verify_and_proceed_requested.emit(ros_c, v4l2_c)

    def trigger_primary_action(self) -> None:
        if self._verify_next_btn.isEnabled():
            self._emit_verify_and_proceed()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._apply_only_btn.setEnabled((not busy) and (not self._tuning))
        self._verify_next_btn.setEnabled((not busy) and (not self._tuning))
        self._reintrospect_btn.setEnabled((not busy) and (not self._tuning))
        self._tune_btn.setEnabled((not busy) or self._tuning)
        if busy:
            self._helper_lbl.setText("Communicating with camera and verifying readback…")
        elif not self._tuning and not self._comparing_tuned:
            self._helper_lbl.setText("Run Auto-Tune or adjust manually, then click Verify & Continue.")
