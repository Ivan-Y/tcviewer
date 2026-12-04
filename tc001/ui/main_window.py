"""Main PySide6 window orchestrating frame processing, user controls, and layout."""

import argparse
from collections import deque
import math
import time
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from tc001.core.config import derive_nuc_path, save_user_profile
from tc001.core.constants import (
    COLORMAPS,
    DDE_MODES,
    FPS,
    ISOTHERM_MODES,
    MAX_SCALE,
    MIN_SCALE,
    SENSOR_H,
    SENSOR_W,
    WINDOW_NAME,
)
from tc001.core.geometry import (
    apply_orientation,
    normalize_rotation_deg,
    transform_matrix_screen,
    transform_point_screen,
    transform_rect_screen,
)
from tc001.core.units import (
    clamp_blur_level,
    format_delta_01,
    format_temp_01,
    nearest_temporal_preset,
    step_deconv_level,
    step_temporal_frames,
    unit_symbol,
)
from tc001.export import build_snapshot_metadata, create_video_writer, save_snapshot
from tc001.hardware import CameraWorker, TC001HardwareBridge
from tc001.metrology import (
    ExtremumTracker,
    ScaleBoundsController,
    compute_point_measurements,
    compute_roi_measurements,
    estimate_noise_sigma,
    extract_metrics,
    locate_frame_extrema,
    sample_line_profile,
)
from tc001.processing import (
    AdaptiveStatToneMapper,
    SuperResAccumulator,
    TemporalTempFilter,
    UserNucCalibrator,
    WienerDeconvCache,
    apply_bilateral_3x3_temp,
    apply_emissivity_correction,
    apply_wavelet_fft_destripe,
    parse_raw_temp_frame,
    render_thermal_visual,
)
from tc001.rendering import (
    COLORBAR_PANEL_W,
    STATUS_BAR_H,
    ColorbarLutCache,
    apply_isotherm_overlay,
    build_hud_sections,
    compute_hud_layout,
    draw_label_near_point,
    draw_line_profile_overlay,
    draw_outlined_text,
    render_colorbar_panel,
    render_hud_panel,
    render_status_bar,
)

from .canvas import DarkCanvasWidget
from .keymap import match_qt_action
from .theme import WIDGET_MAX_SIZE


class ThermalMainWindow(QtWidgets.QMainWindow):
    """Dark-themed PySide6 main window with portrait/landscape adaptation and forced D/C centering."""

    def __init__(
        self,
        args: argparse.Namespace,
        cfg: dict,
        worker: CameraWorker,
        save_dir: str,
        profile_path: str,
    ):
        super().__init__()
        self.args = args
        self.worker = worker
        self.save_dir = save_dir
        self.profile_path = profile_path
        self.hw_bridge = TC001HardwareBridge()

        self.setWindowTitle(WINDOW_NAME)
        self.setStyleSheet("QMainWindow { background-color: #121216; color: #e8eaf0; }")

        central = QtWidgets.QWidget(self)
        central.setStyleSheet("background-color: #121216;")
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.canvas = DarkCanvasWidget(central)
        layout.addWidget(self.canvas)
        self.setCentralWidget(central)

        self.colormap_idx = int(cfg["colormap"]) % len(COLORMAPS)
        self.blur_level = clamp_blur_level(float(cfg["blur"]))
        self.alpha = max(0.1, min(3.0, round(float(cfg["contrast"]), 1)))
        self.gamma = max(0.4, min(2.2, round(float(cfg["gamma"]), 1)))
        self.rotation_deg = normalize_rotation_deg(int(cfg["rotation_deg"]))
        self.flip_h = bool(cfg["flip_h"])
        self.flip_v = bool(cfg["flip_v"])
        self.markers_enabled = bool(cfg["markers_enabled"])
        self.profile_enabled = bool(cfg["profile_enabled"])
        self.auto_threshold = None
        self.temp_frames = nearest_temporal_preset(int(cfg["temp_frames"]))
        self.cal_offset = max(-10.0, min(10.0, round(float(cfg["cal_offset"]), 1)))
        self.use_kelvin = bool(cfg["use_kelvin"])
        self.emissivity = max(0.10, min(1.00, round(float(cfg["emissivity"]), 2)))
        self.t_refl = max(-40.0, min(200.0, round(float(cfg["t_refl"]), 1)))
        self.iso_mode = cfg["iso_mode"] if cfg["iso_mode"] in ISOTHERM_MODES else "off"
        self.iso_temp = round(float(cfg["iso_temp"]), 1) if cfg["iso_temp"] is not None else None
        self.iso_band = max(0.2, min(25.0, round(float(cfg["iso_band"]), 1)))
        self.iso_alarm_enabled = bool(cfg["iso_alarm"])

        self.bilateral_enabled = bool(cfg["bilateral_enabled"])
        self.bilateral_temp_sigma = max(0.05, float(cfg["bilateral_temp_sigma"]))
        self.destripe_enabled = bool(cfg["destripe_enabled"])
        self.dde_mode = cfg["dde_mode"] if cfg["dde_mode"] in DDE_MODES else "dde"
        self.dde_strength = max(0.5, min(3.0, round(float(cfg["dde_strength"]) * 4.0) / 4.0))
        self.deconv_strength = max(0.0, min(1.0, round(float(cfg["deconv_strength"]), 2)))
        self.mfsr_enabled = bool(cfg["mfsr_enabled"])

        self.colorbar_enabled = bool(cfg["colorbar_enabled"])
        self.hud = bool(cfg["hud"])

        self.fullscreen = False
        self.paused = False
        self.recording = False
        self.video_writer = None
        self.record_start = 0.0
        self._rec_pause_accum = 0.0
        self._rec_paused_since = None
        self._rec_frames_written = 0
        self.elapsed_str = "00:00:00"
        self.last_snap_str = "NONE"

        self.camera_online = False
        self.camera_status_msg = "CONNECTING TO CAMERA..."
        self.alert_msg = None
        self.alert_until = 0.0
        self._last_beep_time = 0.0
        self._last_alarm_tripped = False

        self._fps_stamps = deque(maxlen=30)
        self.measured_fps = 0.0

        self.hover_pos = None
        self.last_hud_w = 0
        self.hud_copy_hitboxes = {}
        self._hovered_copy_key = None
        self._copied_flash_key = None
        self._copied_flash_until = 0.0
        self.anchor_sensor_pt = None
        self.roi_sensor_rect = None
        self._roi_drag_start = None
        self._roi_drag_cur = None

        self._prev_thdata = None
        self._frozen_frame_count = 0
        self._last_max_state = None
        self._last_min_state = None
        self._last_metrics = None
        self.last_raw_sensor_temp = None
        self.last_raw_oriented_temp = None
        self.last_pretemp_oriented_temp = None
        self.last_processed_temp = None
        self.last_sr_temp = None
        self.last_display_img = None
        self.last_clean_img = None

        self._programmatic_resize = False
        self._expected_size = None

        nuc_path = None if args.no_profile else derive_nuc_path(profile_path)
        self.user_nuc = UserNucCalibrator(nuc_path=nuc_path, enabled=bool(cfg["nuc_enabled"]))
        self.super_res = SuperResAccumulator()
        self.wiener_deconv = WienerDeconvCache()
        self.stat_mapper = AdaptiveStatToneMapper()

        self.max_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4, jump_thresh=20.0)
        self.min_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4, jump_thresh=20.0)
        self.scale_bounds = ScaleBoundsController(confirm_frames=25, fast_confirm_frames=4, fast_jump_c=5)
        self.temp_filter = TemporalTempFilter(num_frames=self.temp_frames, alpha_fast=0.85, delta_thresh=2.0)
        self.colorbar_cache = ColorbarLutCache()

        self._desired_scale = max(MIN_SCALE, min(MAX_SCALE, float(cfg["scale"])))
        self.scale = self._desired_scale

        sample_sections = self._build_hud_sections(auto_thr=1.0, iso_pct=0.0, cmap_name="JET")
        cfg_label = "CONFIG (OFF)" if self.args.no_profile else "CONFIG PATH"
        path_items = [
            ("save_dir", "SAVE PATH", self.save_dir, False),
            ("config_path", cfg_label, self.profile_path, bool(self.args.no_profile)),
        ]
        self.hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=4, compact=False)
        _, avail_h, _ = self._screen_available_client_size()
        if self.hud_layout["min_h"] + STATUS_BAR_H > avail_h:
            self.hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=2, compact=True)
        if self.hud_layout["min_h"] + STATUS_BAR_H > avail_h:
            self.hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=1, compact=True)

        self.scale = self._clamp_scale(self._desired_scale)

        self._snap_timer = QtCore.QTimer(self)
        self._snap_timer.setSingleShot(True)
        self._snap_timer.timeout.connect(self._snap_window_to_aspect)

        self._center_timer = QtCore.QTimer(self)
        self._center_timer.setSingleShot(True)
        self._center_timer.timeout.connect(self._recenter_to_expected)

        self._copy_flash_timer = QtCore.QTimer(self)
        self._copy_flash_timer.setSingleShot(True)
        self._copy_flash_timer.timeout.connect(self._on_copy_flash_expired)

        self.canvas.mouse_moved.connect(self._on_mouse_move)
        self.canvas.mouse_left.connect(self._on_mouse_left)
        self.canvas.anchor_set.connect(self._on_anchor_set)
        self.canvas.anchor_cleared.connect(self._on_anchor_clear)
        self.canvas.roi_drag_started.connect(self._on_roi_drag_start)
        self.canvas.roi_drag_updated.connect(self._on_roi_drag_update)
        self.canvas.roi_drag_finished.connect(self._on_roi_drag_finish)
        self.canvas.roi_cleared.connect(self._on_roi_clear)
        self.canvas.wheel_zoom.connect(self._on_wheel_zoom)
        self.canvas.copy_path_clicked.connect(self._on_copy_path_clicked)

        self.worker.frame_available.connect(self.on_frame_available)
        self.worker.status_changed.connect(self.on_camera_status)
        self.worker.start()

        self.offline_timer = QtCore.QTimer(self)
        self.offline_timer.timeout.connect(self._render_offline_if_needed)
        self.offline_timer.start(250)

        self._apply_window_constraints(center=True)

    def focusNextPrevChild(self, _next: bool) -> bool:
        # Keep Tab / Shift+Tab bound to MFSR toggle instead of Qt focus traversal
        return False

    def _current_sensor_dims(self):
        if self.rotation_deg in (90, 270):
            return SENSOR_H, SENSOR_W
        return SENSOR_W, SENSOR_H

    def _screen_available_client_size(self):
        app = QtWidgets.QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if self.windowHandle() is not None and self.windowHandle().screen() is not None:
            screen = self.windowHandle().screen()
        avail = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1920, 1080)

        frame = self.frameGeometry()
        extra_w = max(8, frame.width() - self.width()) if self.isVisible() else 12
        extra_h = max(32, frame.height() - self.height()) if self.isVisible() else 40
        return max(480, avail.width() - extra_w), max(480, avail.height() - extra_h), avail

    def _min_allowed_scale(self) -> float:
        _, cur_h = self._current_sensor_dims()
        if self.hud:
            return max(MIN_SCALE, float(self.hud_layout["min_h"]) / float(cur_h))
        return MIN_SCALE

    def _max_allowed_scale(self) -> float:
        cur_w, cur_h = self._current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0
        avail_w, avail_h, _ = self._screen_available_client_size()
        avail_hm_w = max(cur_w * MIN_SCALE, avail_w - hud_w - bar_w)
        avail_hm_h = max(cur_h * MIN_SCALE, avail_h - STATUS_BAR_H)
        screen_max = min(avail_hm_w / float(cur_w), avail_hm_h / float(cur_h))
        return max(self._min_allowed_scale(), min(MAX_SCALE, screen_max))

    def _clamp_scale(self, value: float) -> float:
        return max(self._min_allowed_scale(), min(self._max_allowed_scale(), float(value)))

    def _heatmap_dims(self):
        cur_w, cur_h = self._current_sensor_dims()
        s = self._clamp_scale(self.scale)
        out_h = int(round(cur_h * s))
        if self.hud:
            out_h = max(out_h, int(self.hud_layout["min_h"]))
        out_w = max(int(round(cur_w * MIN_SCALE)), int(round(out_h * float(cur_w) / float(cur_h))))
        return out_w, out_h

    def _expected_window_size(self):
        out_w, out_h = self._heatmap_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0
        return hud_w + out_w + bar_w, out_h + STATUS_BAR_H

    def _window_min_max_sizes(self):
        cur_w, cur_h = self._current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0

        min_s = self._min_allowed_scale()
        min_hm_h = int(math.ceil(cur_h * min_s))
        if self.hud:
            min_hm_h = max(min_hm_h, int(self.hud_layout["min_h"]))
        min_hm_w = int(round(min_hm_h * float(cur_w) / float(cur_h)))

        max_s = self._max_allowed_scale()
        max_hm_h = max(min_hm_h, int(round(cur_h * max_s)))
        max_hm_w = max(min_hm_w, int(round(max_hm_h * float(cur_w) / float(cur_h))))

        min_w = hud_w + min_hm_w + bar_w
        min_h = min_hm_h + STATUS_BAR_H
        max_w = hud_w + max_hm_w + bar_w
        max_h = max_hm_h + STATUS_BAR_H
        return (min_w, min_h), (max_w, max_h)

    def _recenter_to_expected(self):
        if self.fullscreen:
            return
        target_w, target_h = self._expected_size or self._expected_window_size()
        self._place_window_centered(target_w, target_h)

    def _apply_window_constraints(self, center: bool = False):
        if self.fullscreen:
            return
        self._snap_timer.stop()

        if self.recording and self.last_display_img is not None:
            h, w = self.last_display_img.shape[:2]
            self._expected_size = (w, h)
            self._programmatic_resize = True
            try:
                self.setMinimumSize(w, h)
                self.setMaximumSize(w, h)
                if center:
                    self._place_window_centered(w, h)
            finally:
                self._programmatic_resize = False
            if center:
                self._center_timer.start(45)
            return

        (min_w, min_h), (max_w, max_h) = self._window_min_max_sizes()
        target_w, target_h = self._expected_window_size()
        target_w = max(min_w, min(max_w, target_w))
        target_h = max(min_h, min(max_h, target_h))

        self._expected_size = (target_w, target_h)
        self._programmatic_resize = True
        try:
            self.setMinimumSize(min_w, min_h)
            self.setMaximumSize(max_w, max_h)
            self.resize(target_w, target_h)
            if center:
                self._place_window_centered(target_w, target_h)
        finally:
            self._programmatic_resize = False

        if center:
            self._center_timer.start(45)

    def _snap_window_to_aspect(self):
        if self.fullscreen or self.recording:
            return
        target_w, target_h = self._expected_window_size()
        self._expected_size = (target_w, target_h)
        if self.width() != target_w or self.height() != target_h:
            self._programmatic_resize = True
            try:
                self.resize(target_w, target_h)
            finally:
                self._programmatic_resize = False

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        if self._programmatic_resize or self.fullscreen or self.recording:
            return

        new_w = int(event.size().width())
        new_h = int(event.size().height())
        if self._expected_size is not None and (new_w, new_h) == self._expected_size:
            return

        old = event.oldSize()
        dw = abs(new_w - old.width()) if old.isValid() else 1
        dh = abs(new_h - old.height()) if old.isValid() else 1

        cur_w, cur_h = self._current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0
        avail_hm_w = max(1, new_w - hud_w - bar_w)
        avail_hm_h = max(1, new_h - STATUS_BAR_H)

        s_w = avail_hm_w / float(cur_w)
        s_h = avail_hm_h / float(cur_h)

        if dw > 0 and dh == 0:
            raw_s = s_w
        elif dh > 0 and dw == 0:
            raw_s = s_h
        else:
            raw_s = min(s_w, s_h)

        clamped_s = round(self._clamp_scale(raw_s), 4)
        if abs(clamped_s - self.scale) > 1e-4:
            self.scale = clamped_s
            self._desired_scale = clamped_s
            self._rerender_cached_temp()
        self._snap_timer.start(90)

    def _on_wheel_zoom(self, direction: int):
        if self.recording or self.fullscreen:
            return
        new_s = self._clamp_scale(round((self.scale + direction * 0.2) * 10.0) / 10.0)
        if abs(new_s - self.scale) > 1e-4:
            self.scale = new_s
            self._desired_scale = new_s
            self._apply_window_constraints(center=False)
            self._rerender_cached_temp()

    def _export_profile_dict(self) -> dict:
        return {
            "scale": round(float(self._desired_scale), 2),
            "colormap": int(self.colormap_idx),
            "blur": float(self.blur_level),
            "contrast": float(self.alpha),
            "gamma": float(self.gamma),
            "rotation_deg": int(self.rotation_deg),
            "flip_h": bool(self.flip_h),
            "flip_v": bool(self.flip_v),
            "cal_offset": float(self.cal_offset),
            "use_kelvin": bool(self.use_kelvin),
            "emissivity": float(self.emissivity),
            "t_refl": float(self.t_refl),
            "temp_frames": int(self.temp_frames),
            "bilateral_enabled": bool(self.bilateral_enabled),
            "bilateral_temp_sigma": float(self.bilateral_temp_sigma),
            "destripe_enabled": bool(self.destripe_enabled),
            "nuc_enabled": bool(self.user_nuc.enabled),
            "dde_mode": str(self.dde_mode),
            "dde_strength": float(self.dde_strength),
            "deconv_strength": float(self.deconv_strength),
            "mfsr_enabled": bool(self.mfsr_enabled),
            "colorbar_enabled": bool(self.colorbar_enabled),
            "hud": bool(self.hud),
            "markers_enabled": bool(self.markers_enabled),
            "profile_enabled": bool(self.profile_enabled),
            "iso_mode": str(self.iso_mode),
            "iso_temp": self.iso_temp,
            "iso_band": float(self.iso_band),
            "iso_alarm": bool(self.iso_alarm_enabled),
        }

    def _set_alert(self, msg: str, duration_sec: float = 3.0):
        self.alert_msg = msg
        self.alert_until = time.monotonic() + duration_sec

    def _active_alert(self, stream_frozen: bool = False):
        if not self.camera_online:
            return self.camera_status_msg
        if self.user_nuc.capturing:
            return f"NUC CAPTURING {self.user_nuc.progress_str} (KEEP UNIFORM!)"
        if stream_frozen:
            return "STREAM FROZEN"
        if self.alert_msg and time.monotonic() < self.alert_until:
            return self.alert_msg
        self.alert_msg = None
        return None

    def _sync_recording_pause_state(self):
        if not self.recording:
            self._rec_paused_since = None
            return
        should_pause = self.paused or (not self.camera_online)
        if should_pause:
            if self._rec_paused_since is None:
                self._rec_paused_since = time.monotonic()
        else:
            if self._rec_paused_since is not None:
                self._rec_pause_accum += max(0.0, time.monotonic() - self._rec_paused_since)
                self._rec_paused_since = None

    def _active_record_elapsed(self) -> float:
        if not self.recording:
            return 0.0
        now_m = self._rec_paused_since if self._rec_paused_since is not None else time.monotonic()
        return max(0.0, now_m - self.record_start - self._rec_pause_accum)

    def _ensure_iso_temp_initialized(self):
        if self.iso_temp is not None:
            return
        if self.last_processed_temp is not None:
            base = float(np.mean(self.last_processed_temp, dtype=np.float64)) + 2.0
            self.iso_temp = round(base * 2.0) / 2.0
        else:
            self.iso_temp = 30.0

    def _is_cached_display_mode(self) -> bool:
        return self.paused or self._frozen_frame_count >= 2

    def on_camera_status(self, online: bool, message: str):
        self.camera_online = online
        self.camera_status_msg = message
        self._sync_recording_pause_state()
        if not online:
            self._render_offline_if_needed()

    def _render_offline_if_needed(self):
        if self.camera_online:
            return
        total_w, total_h = self._expected_window_size()
        self.last_hud_w = 0
        self.hud_copy_hitboxes = {}
        blank = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        blank[:, :] = (18, 18, 22)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(self.camera_status_msg, font, 0.52, 1)
        tx = max(16, (total_w - tw) // 2)
        draw_outlined_text(blank, self.camera_status_msg, (tx, total_h // 2), 0.52, (80, 120, 255), 1)
        self.canvas.set_copy_hitboxes({})
        self.canvas.set_heatmap_source_rect(QtCore.QRect())
        self.canvas.set_bgr_frame(blank, fullscreen=self.fullscreen)

    def _find_hovered_copy_key(self, x: int, y: int):
        for key, (rect, _) in self.hud_copy_hitboxes.items():
            if rect.contains(x, y):
                return key
        return None

    def _on_copy_flash_expired(self):
        self._copied_flash_key = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_copy_path_clicked(self, key: str):
        if key == "save_dir":
            path_str = self.save_dir
        elif key == "config_path":
            path_str = self.profile_path
        else:
            return

        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            CM = QtGui.QClipboard.Mode
            cb.setText(path_str, CM.Clipboard)
            if cb.supportsSelection():
                cb.setText(path_str, CM.Selection)

        self._copied_flash_key = key
        self._copied_flash_until = time.monotonic() + 1.5
        self._copy_flash_timer.start(1550)
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_mouse_move(self, x: int, y: int):
        if x < 0 or y < 0:
            self.hover_pos = None
            self._hovered_copy_key = None
        else:
            self.hover_pos = (int(x), int(y))
            self._hovered_copy_key = self._find_hovered_copy_key(int(x), int(y))
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_mouse_left(self):
        self.hover_pos = None
        self._hovered_copy_key = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_anchor_set(self, x: int, y: int):
        hx = int(x) - self.last_hud_w
        hy = int(y)
        out_w, out_h = self._heatmap_dims()
        cur_w, cur_h = self._current_sensor_dims()
        if 0 <= hx < out_w and 0 <= hy < out_h:
            sx = max(0, min(cur_w - 1, hx * cur_w // out_w))
            sy = max(0, min(cur_h - 1, hy * cur_h // out_h))
            self.anchor_sensor_pt = (sx, sy)
            if self._is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_anchor_clear(self):
        self.anchor_sensor_pt = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_roi_clear(self):
        self.roi_sensor_rect = None
        self._roi_drag_start = None
        self._roi_drag_cur = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _display_to_sensor_clamped(self, x: int, y: int):
        hx = int(x) - self.last_hud_w
        hy = int(y)
        out_w, out_h = self._heatmap_dims()
        cur_w, cur_h = self._current_sensor_dims()
        cx = max(0, min(out_w - 1, hx))
        cy = max(0, min(out_h - 1, hy))
        return cx * cur_w // out_w, cy * cur_h // out_h

    def _on_roi_drag_start(self, x: int, y: int):
        hx = int(x) - self.last_hud_w
        hy = int(y)
        out_w, out_h = self._heatmap_dims()
        if not (0 <= hx < out_w and 0 <= hy < out_h):
            return
        sx, sy = self._display_to_sensor_clamped(x, y)
        self._roi_drag_start = (sx, sy)
        self._roi_drag_cur = (sx, sy)
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_roi_drag_update(self, x: int, y: int):
        if self._roi_drag_start is not None:
            self._roi_drag_cur = self._display_to_sensor_clamped(x, y)
            if self._is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_roi_drag_finish(self, x: int, y: int):
        if self._roi_drag_start is not None:
            x0, y0 = self._roi_drag_start
            x1, y1 = self._display_to_sensor_clamped(x, y)
            rx0, rx1 = min(x0, x1), max(x0, x1) + 1
            ry0, ry1 = min(y0, y1), max(y0, y1) + 1
            if (rx1 - rx0) >= 2 and (ry1 - ry0) >= 2:
                self.roi_sensor_rect = (rx0, ry0, rx1, ry1)
        self._roi_drag_start = None
        self._roi_drag_cur = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _place_window_centered(self, width: int, height: int):
        if self.fullscreen:
            return 0, 0
        _, _, avail = self._screen_available_client_size()
        frame = self.frameGeometry()
        extra_w = max(0, frame.width() - self.width())
        extra_h = max(0, frame.height() - self.height())

        pos_x = avail.x() + max(0, (avail.width() - (int(width) + extra_w)) // 2)
        pos_y = avail.y() + max(0, (avail.height() - (int(height) + extra_h)) // 2)

        self.move(int(pos_x), int(pos_y))
        return int(pos_x), int(pos_y)

    def _set_scale_and_apply(self, new_scale: float, center: bool = False):
        clamped = self._clamp_scale(new_scale)
        self.scale = clamped
        self._desired_scale = clamped
        self._apply_window_constraints(center=center)
        if not self.camera_online:
            self._render_offline_if_needed()
        else:
            self._rerender_cached_temp()

    def _prepare_pretemporal_oriented_frame(self, raw_sensor_temp: np.ndarray) -> np.ndarray:
        """
        Sensor-native 1-pt NUC -> Wavelet-FFT destriping -> orientation -> emissivity -> cal_offset.
        Returns clean radiometric temperature matrix prior to temporal/MFSR accumulation.
        """
        clean_sensor = self.user_nuc.apply(raw_sensor_temp)
        if self.destripe_enabled:
            clean_sensor = apply_wavelet_fft_destripe(clean_sensor)
        oriented = apply_orientation(clean_sensor, self.rotation_deg, self.flip_h, self.flip_v)
        self.last_raw_oriented_temp = oriented
        emiss_temp = apply_emissivity_correction(oriented, self.emissivity, self.t_refl)
        if abs(self.cal_offset) > 1e-6:
            emiss_temp = emiss_temp + np.float32(self.cal_offset)
        self.last_pretemp_oriented_temp = emiss_temp
        return emiss_temp

    def _process_raw_sensor_frame(self, raw_sensor_temp: np.ndarray, update_temporal: bool) -> np.ndarray:
        pretemp = self._prepare_pretemporal_oriented_frame(raw_sensor_temp)
        raw_noise = estimate_noise_sigma(pretemp)

        if update_temporal:
            metrology_temp = self.temp_filter.update(pretemp, noise_sigma=raw_noise)
        else:
            metrology_temp = pretemp

        if self.mfsr_enabled:
            if update_temporal:
                self.last_sr_temp = self.super_res.update(pretemp, noise_sigma=raw_noise)
            elif self.last_sr_temp is None or self.last_sr_temp.shape != (pretemp.shape[0] * 2, pretemp.shape[1] * 2):
                self.last_sr_temp = self.super_res.update(pretemp, noise_sigma=raw_noise)
        else:
            self.last_sr_temp = None

        return metrology_temp

    def _recompute_cached_processed_temp(self):
        if self.last_raw_sensor_temp is None:
            self._rerender_cached_temp()
            return
        self.super_res.reset()
        self.last_processed_temp = self._process_raw_sensor_frame(self.last_raw_sensor_temp, update_temporal=False)
        ffc_active = (not self.paused) and (2 <= self._frozen_frame_count <= 60)
        stream_frozen = (not self.paused) and (self._frozen_frame_count > 60)
        self._render_from_processed_temp(
            self.last_processed_temp,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            write_video=False,
            update_trackers=True,
        )

    def _apply_screen_orientation_op(self, op: str):
        is_90 = op in ("rot90", "rot270")
        if is_90 and self.recording:
            self._set_alert("STOP REC TO ROTATE 90 DEG", 2.0)
            return

        cur_w, cur_h = self._current_sensor_dims()
        odd_flips = self.flip_h ^ self.flip_v

        if op == "rot90":
            self.rotation_deg = (self.rotation_deg + (-90 if odd_flips else 90)) % 360
        elif op == "rot270":
            self.rotation_deg = (self.rotation_deg + (90 if odd_flips else -90)) % 360
        elif op == "rot180":
            self.rotation_deg = (self.rotation_deg + 180) % 360
        elif op == "fliph":
            self.flip_h = not self.flip_h
        elif op == "flipv":
            self.flip_v = not self.flip_v

        self.last_raw_oriented_temp = transform_matrix_screen(self.last_raw_oriented_temp, op)
        self.last_pretemp_oriented_temp = transform_matrix_screen(self.last_pretemp_oriented_temp, op)
        self.temp_filter.state = transform_matrix_screen(self.temp_filter.state, op)
        self.last_processed_temp = transform_matrix_screen(self.last_processed_temp, op)
        self.last_sr_temp = transform_matrix_screen(self.last_sr_temp, op)
        self.super_res.reset()

        self.anchor_sensor_pt = transform_point_screen(self.anchor_sensor_pt, cur_w, cur_h, op)
        self.roi_sensor_rect = transform_rect_screen(self.roi_sensor_rect, cur_w, cur_h, op)
        self._roi_drag_start = None
        self._roi_drag_cur = None

        self.max_tracker.reset()
        self.min_tracker.reset()
        self._last_max_state = None
        self._last_min_state = None

        if is_90:
            self.hover_pos = None
            self.scale = self._clamp_scale(self._desired_scale)
            self._apply_window_constraints(center=True)

        if not self.camera_online and self.last_processed_temp is None:
            self._render_offline_if_needed()
            return

        if self._is_cached_display_mode() and self.last_processed_temp is not None:
            ffc_active = (not self.paused) and (2 <= self._frozen_frame_count <= 60)
            stream_frozen = (not self.paused) and (self._frozen_frame_count > 60)
            self._render_from_processed_temp(
                self.last_processed_temp,
                ffc_active=ffc_active,
                stream_frozen=stream_frozen,
                write_video=False,
                update_trackers=True,
            )
        else:
            self._rerender_cached_temp()

    def _adjust_calibration(self, delta_step: float):
        new_cal = max(-10.0, min(10.0, round(self.cal_offset + delta_step, 1)))
        actual_delta = new_cal - self.cal_offset
        if abs(actual_delta) > 1e-6:
            self.cal_offset = new_cal
            self.temp_filter.shift_state(actual_delta)
            self.super_res.reset()
            self.stat_mapper.reset()
            if self.iso_temp is not None:
                self.iso_temp = round(self.iso_temp + actual_delta, 1)
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
            self._last_max_state = None
            self._last_min_state = None
            if self._is_cached_display_mode() and self.last_raw_sensor_temp is not None:
                self._recompute_cached_processed_temp()
                return True
        return False

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self._snap_timer.stop()
            self._center_timer.stop()
            self.setMinimumSize(0, 0)
            self.setMaximumSize(WIDGET_MAX_SIZE, WIDGET_MAX_SIZE)
            self.showFullScreen()
            if not self.camera_online and self.last_display_img is None:
                self._render_offline_if_needed()
            elif self.last_display_img is not None:
                self.canvas.set_bgr_frame(self.last_display_img, fullscreen=True)
        else:
            self.showNormal()
            self.scale = self._clamp_scale(self._desired_scale)
            self._apply_window_constraints(center=True)
            if not self.camera_online and self.last_display_img is None:
                self._render_offline_if_needed()
            elif self.last_display_img is not None:
                self.canvas.set_bgr_frame(self.last_display_img, fullscreen=False)

    def _build_snapshot_metadata(self) -> dict:
        return build_snapshot_metadata(
            use_kelvin=self.use_kelvin,
            rotation_deg=self.rotation_deg,
            flip_h=self.flip_h,
            flip_v=self.flip_v,
            emissivity=self.emissivity,
            t_refl=self.t_refl,
            cal_offset=self.cal_offset,
            gain_label=self.hw_bridge.gain_label(),
            user_nuc_active=bool(self.user_nuc.enabled and self.user_nuc.has_map),
            destripe_enabled=self.destripe_enabled,
            dde_mode=self.dde_mode,
            dde_strength=self.dde_strength,
            deconv_strength=self.deconv_strength,
            mfsr_enabled=self.mfsr_enabled,
            mfsr_frames=self.super_res.frame_count,
            scale_min_int=self.scale_bounds.t_min_int,
            scale_max_int=self.scale_bounds.t_max_int,
            scale_locked=self.scale_bounds.locked,
            iso_mode=self.iso_mode,
            iso_temp=self.iso_temp,
            iso_band=self.iso_band,
            metrics=self._last_metrics,
            anchor_sensor_pt=self.anchor_sensor_pt,
            roi_sensor_rect=self.roi_sensor_rect,
        )

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        action = match_qt_action(event)
        if action is None:
            super().keyPressEvent(event)
            return

        KM = QtCore.Qt.KeyboardModifier

        if action == "QUIT":
            if self.fullscreen:
                self.toggle_fullscreen()
            else:
                self.close()
            return
        elif action == "PAUSE":
            self.paused = not self.paused
            self._sync_recording_pause_state()
            self._rerender_cached_temp()
            return
        elif action == "ROTATE_CCW":
            self._apply_screen_orientation_op("rot270")
            return
        elif action == "ROTATE_CW":
            self._apply_screen_orientation_op("rot90")
            return
        elif action == "ROTATE_180":
            self._apply_screen_orientation_op("rot180")
            return
        elif action == "FLIP_H":
            self._apply_screen_orientation_op("fliph")
            return
        elif action == "FLIP_V":
            self._apply_screen_orientation_op("flipv")
            return
        elif action == "BLUR_UP":
            self.blur_level = clamp_blur_level(self.blur_level + 0.5)
        elif action == "BLUR_DOWN":
            self.blur_level = clamp_blur_level(self.blur_level - 0.5)
        elif action == "TOGGLE_MARKERS":
            self.markers_enabled = not self.markers_enabled
        elif action == "SCALE_UP":
            if self.recording:
                self._set_alert("STOP REC TO CHANGE SCALE", 2.0)
            else:
                next_int = min(self._max_allowed_scale(), float(int(math.floor(self.scale + 1e-4)) + 1))
                self._set_scale_and_apply(next_int, center=True)
                return
        elif action == "SCALE_DOWN":
            if self.recording:
                self._set_alert("STOP REC TO CHANGE SCALE", 2.0)
            else:
                prev_int = float(int(math.ceil(self.scale - 1e-4)) - 1)
                self._set_scale_and_apply(prev_int, center=True)
                return
        elif action == "CONTRAST_UP":
            self.alpha = min(3.0, round(self.alpha + 0.1, 1))
        elif action == "CONTRAST_DOWN":
            self.alpha = max(0.1, round(self.alpha - 0.1, 1))
        elif action == "GAMMA_UP":
            self.gamma = min(2.2, round(self.gamma + 0.1, 1))
        elif action == "GAMMA_DOWN":
            self.gamma = max(0.4, round(self.gamma - 0.1, 1))
        elif action == "TEMPNR_UP":
            self.temp_frames = step_temporal_frames(self.temp_frames, +1)
            self.temp_filter.set_frames(self.temp_frames)
        elif action == "TEMPNR_DOWN":
            self.temp_frames = step_temporal_frames(self.temp_frames, -1)
            self.temp_filter.set_frames(self.temp_frames)
        elif action == "EMISS_UP":
            self.emissivity = min(1.00, round(self.emissivity + 0.01, 2))
            self.temp_filter.reset()
            self.super_res.reset()
            self.stat_mapper.reset()
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
            self._last_max_state = None
            self._last_min_state = None
            if self._is_cached_display_mode():
                self._recompute_cached_processed_temp()
                return
        elif action == "EMISS_DOWN":
            self.emissivity = max(0.10, round(self.emissivity - 0.01, 2))
            self.temp_filter.reset()
            self.super_res.reset()
            self.stat_mapper.reset()
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
            self._last_max_state = None
            self._last_min_state = None
            if self._is_cached_display_mode():
                self._recompute_cached_processed_temp()
                return
        elif action == "TREFL_UP":
            self.t_refl = min(200.0, round(self.t_refl + 1.0, 1))
            if self.emissivity < 0.999:
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
                if self._is_cached_display_mode():
                    self._recompute_cached_processed_temp()
                    return
        elif action == "TREFL_DOWN":
            self.t_refl = max(-40.0, round(self.t_refl - 1.0, 1))
            if self.emissivity < 0.999:
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
                if self._is_cached_display_mode():
                    self._recompute_cached_processed_temp()
                    return
        elif action == "CAL_UP":
            step = 0.1 if (event.modifiers() & KM.ShiftModifier) else 0.5
            if self._adjust_calibration(+step):
                return
        elif action == "CAL_DOWN":
            step = 0.1 if (event.modifiers() & KM.ShiftModifier) else 0.5
            if self._adjust_calibration(-step):
                return
        elif action == "LOCK_LEFT":
            if self.scale_bounds.locked:
                if event.modifiers() & KM.ShiftModifier:
                    self.scale_bounds.adjust_locked(widen_c=-1)
                else:
                    self.scale_bounds.adjust_locked(shift_c=-1)
                if self._is_cached_display_mode():
                    self.stat_mapper.reset()
            else:
                self._set_alert("PRESS (L) TO LOCK SCALE FIRST", 2.0)
        elif action == "LOCK_RIGHT":
            if self.scale_bounds.locked:
                if event.modifiers() & KM.ShiftModifier:
                    self.scale_bounds.adjust_locked(widen_c=+1)
                else:
                    self.scale_bounds.adjust_locked(shift_c=+1)
                if self._is_cached_display_mode():
                    self.stat_mapper.reset()
            else:
                self._set_alert("PRESS (L) TO LOCK SCALE FIRST", 2.0)
        elif action == "TOGGLE_UNITS":
            self.use_kelvin = not self.use_kelvin
        elif action == "TOGGLE_GAIN":
            ok, _, msg = self.hw_bridge.toggle_gain()
            self._set_alert(msg, 3.0)
            if ok:
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
        elif action == "NUC_ACTION":
            force_recap = bool(event.modifiers() & KM.ShiftModifier)
            if force_recap or not self.user_nuc.has_map:
                if self.paused or not self.camera_online:
                    self._set_alert("RESUME LIVE STREAM TO CAPTURE NUC", 2.5)
                else:
                    self.user_nuc.start_capture()
                    self._set_alert("NUC CAPTURING 32F (COVER LENS)", 3.0)
            else:
                self.user_nuc.enabled = not self.user_nuc.enabled
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
                self._set_alert(f"USER NUC: {'ON' if self.user_nuc.enabled else 'OFF'}", 2.0)
                if self._is_cached_display_mode():
                    self._recompute_cached_processed_temp()
                    return
        elif action == "DESTRIPE":
            self.destripe_enabled = not self.destripe_enabled
            self.temp_filter.reset()
            self.super_res.reset()
            self.stat_mapper.reset()
            self._set_alert(f"DESTRIPE (W-FFT): {'ON' if self.destripe_enabled else 'OFF'}", 2.0)
            if self._is_cached_display_mode():
                self._recompute_cached_processed_temp()
                return
        elif action == "DDE_MODE":
            next_idx = (DDE_MODES.index(self.dde_mode) + 1) % len(DDE_MODES)
            self.dde_mode = DDE_MODES[next_idx]
            self.stat_mapper.reset()
            lbl = {
                "off": "OFF",
                "dde": "DDE",
                "dde_phe": "DDE + PHE",
                "dde_stat": "DDE + AUTO STAT",
            }[self.dde_mode]
            self._set_alert(f"DETAIL MODE: {lbl}", 2.0)
        elif action == "DDE_UP":
            self.dde_strength = min(3.0, round((self.dde_strength + 0.25) * 4.0) / 4.0)
            if self.dde_mode == "off":
                self.dde_mode = "dde"
            self._set_alert(f"DDE STRENGTH: {self.dde_strength:.2f}", 2.0)
        elif action == "DDE_DOWN":
            self.dde_strength = max(0.5, round((self.dde_strength - 0.25) * 4.0) / 4.0)
            self._set_alert(f"DDE STRENGTH: {self.dde_strength:.2f}", 2.0)
        elif action == "DECONV_STEP":
            self.deconv_strength = step_deconv_level(self.deconv_strength)
            msg = "OFF" if self.deconv_strength <= 1e-4 else f"{self.deconv_strength:.1f}"
            self._set_alert(f"PSF DECONV: {msg}", 2.0)
        elif action == "MFSR_TOGGLE":
            self.mfsr_enabled = not self.mfsr_enabled
            self.super_res.reset()
            if self.mfsr_enabled and self.last_pretemp_oriented_temp is not None:
                rn = estimate_noise_sigma(self.last_pretemp_oriented_temp)
                self.last_sr_temp = self.super_res.update(self.last_pretemp_oriented_temp, noise_sigma=rn)
            else:
                self.last_sr_temp = None
            self._set_alert(f"2X SUPER-RES (MFSR): {'ON' if self.mfsr_enabled else 'OFF'}", 2.0)
        elif action == "ISO_MODE":
            next_idx = (ISOTHERM_MODES.index(self.iso_mode) + 1) % len(ISOTHERM_MODES)
            self.iso_mode = ISOTHERM_MODES[next_idx]
            if self.iso_mode != "off":
                self._ensure_iso_temp_initialized()
        elif action == "ISO_UP":
            self._ensure_iso_temp_initialized()
            self.iso_temp = min(600.0, round(self.iso_temp + 0.5, 1))
        elif action == "ISO_DOWN":
            self._ensure_iso_temp_initialized()
            self.iso_temp = max(-40.0, round(self.iso_temp - 0.5, 1))
        elif action == "ISO_BAND_UP":
            self.iso_band = min(25.0, round(self.iso_band + 0.2, 1))
            self._set_alert(f"ISO BAND: +-{format_delta_01(self.iso_band)}{unit_symbol(self.use_kelvin)}", 2.0)
        elif action == "ISO_BAND_DOWN":
            self.iso_band = max(0.2, round(self.iso_band - 0.2, 1))
            self._set_alert(f"ISO BAND: +-{format_delta_01(self.iso_band)}{unit_symbol(self.use_kelvin)}", 2.0)
        elif action == "ISO_ALARM":
            self.iso_alarm_enabled = not self.iso_alarm_enabled
        elif action == "BILATERAL":
            self.bilateral_enabled = not self.bilateral_enabled
            self._set_alert(f"BILATERAL (VIS): {'ON' if self.bilateral_enabled else 'OFF'}", 2.0)
        elif action == "SCALE_LOCK":
            self.scale_bounds.set_locked(not self.scale_bounds.locked)
        elif action == "FULL_VIEW":
            if self.recording:
                self._set_alert("STOP REC TO TOGGLE FULL VIEW", 2.0)
            else:
                target_state = not self.hud
                self.hud = target_state
                self.colorbar_enabled = target_state
                self.profile_enabled = target_state
                self.scale = self._clamp_scale(self._desired_scale if self.hud else self.scale)
                self._apply_window_constraints(center=False)
                if not self.camera_online and self.last_processed_temp is None:
                    self._render_offline_if_needed()
                else:
                    self._rerender_cached_temp()
                return
        elif action == "RESET_MEAS":
            self.anchor_sensor_pt = None
            self.roi_sensor_rect = None
            self._roi_drag_start = None
            self._roi_drag_cur = None
            self._set_alert("CLEARED ANCHOR A & ROI", 2.0)
        elif action == "RESET_DISPLAY":
            self.alpha = 1.0
            self.gamma = 1.0
            self.blur_level = 0.0
            self._set_alert("DISPLAY RESET (CONTRAST/GAMMA/BLUR)", 2.0)
        elif action == "COLORMAP":
            self.colormap_idx = (self.colormap_idx + 1) % len(COLORMAPS)
        elif action == "SNAPSHOT":
            if self.last_processed_temp is not None and self.last_display_img is not None:
                clean = self.last_clean_img if self.args.clean_snap else None
                sr_mat = self.last_sr_temp if self.mfsr_enabled else None
                meta = None if self.args.no_meta else self._build_snapshot_metadata()
                ok, snap_res = save_snapshot(
                    self.save_dir,
                    self.last_processed_temp,
                    self.last_display_img,
                    clean_image=clean,
                    sr_matrix=sr_mat,
                    export_csv=not self.args.no_csv,
                    metadata=meta,
                )
                if ok:
                    self.last_snap_str = snap_res
                else:
                    self._set_alert(f"SNAPSHOT {snap_res}")
        elif action == "REC_START" and not self.recording:
            if self.last_display_img is not None:
                disp_h, disp_w = self.last_display_img.shape[:2]
                writer, _ = create_video_writer(self.save_dir, disp_w, disp_h)
                if writer is not None:
                    self.video_writer = writer
                    self.recording = True
                    self.record_start = time.monotonic()
                    self._rec_pause_accum = 0.0
                    self._rec_paused_since = None
                    self._sync_recording_pause_state()
                    self.elapsed_str = "00:00:00"
                    self.video_writer.write(self.last_display_img)
                    self._rec_frames_written = 1
                    self._apply_window_constraints(center=False)
                else:
                    self._set_alert("REC ERROR: CANNOT OPEN VIDEO WRITER")
        elif action == "REC_STOP" and self.recording:
            self.recording = False
            self._rec_pause_accum = 0.0
            self._rec_paused_since = None
            self.elapsed_str = "00:00:00"
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self._apply_window_constraints(center=False)
        elif action == "FULLSCREEN":
            self.toggle_fullscreen()
            return

        if self._is_cached_display_mode():
            self._rerender_cached_temp()
        super().keyPressEvent(event)

    def _build_hud_sections(
        self,
        auto_thr: float,
        iso_pct: float,
        cmap_name: str,
    ):
        return build_hud_sections(
            use_kelvin=self.use_kelvin,
            markers_enabled=self.markers_enabled,
            auto_thr=auto_thr,
            iso_mode=self.iso_mode,
            iso_temp=self.iso_temp,
            iso_band=self.iso_band,
            iso_pct=iso_pct,
            iso_alarm_enabled=self.iso_alarm_enabled,
            alarm_tripped=self._last_alarm_tripped,
            temp_frames=self.temp_frames,
            nuc_progress_str=self.user_nuc.progress_str,
            nuc_capturing=self.user_nuc.capturing,
            nuc_active=bool(self.user_nuc.has_map and self.user_nuc.enabled),
            dde_mode=self.dde_mode,
            dde_strength=self.dde_strength,
            deconv_strength=self.deconv_strength,
            mfsr_enabled=self.mfsr_enabled,
            mfsr_frames=self.super_res.frame_count,
            cal_offset=self.cal_offset,
            t_refl=self.t_refl,
            emissivity=self.emissivity,
            gain_label=self.hw_bridge.gain_label(),
            scale=self.scale,
            rotation_deg=self.rotation_deg,
            flip_h=self.flip_h,
            flip_v=self.flip_v,
            scale_locked=self.scale_bounds.locked,
            scale_min_int=self.scale_bounds.t_min_int,
            scale_max_int=self.scale_bounds.t_max_int,
            paused=self.paused,
            measured_fps=self.measured_fps,
            last_snap_str=self.last_snap_str,
            elapsed_str=self.elapsed_str,
            recording=self.recording,
            hud_enabled=self.hud,
            colorbar_enabled=self.colorbar_enabled,
            profile_enabled=self.profile_enabled,
            fullscreen=self.fullscreen,
            destripe_enabled=self.destripe_enabled,
            bilateral_enabled=self.bilateral_enabled,
            cmap_name=cmap_name,
            contrast=self.alpha,
            gamma=self.gamma,
            blur_level=self.blur_level,
        )

    def _rerender_cached_temp(self):
        if self.last_processed_temp is None:
            return
        ffc_active = (not self.paused) and (2 <= self._frozen_frame_count <= 60)
        stream_frozen = (not self.paused) and (self._frozen_frame_count > 60)
        self._render_from_processed_temp(
            self.last_processed_temp,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            write_video=False,
            update_trackers=False,
        )

    def _render_from_processed_temp(
        self,
        processed_temp_frame: np.ndarray,
        ffc_active: bool,
        stream_frozen: bool,
        write_video: bool,
        update_trackers: bool = True,
    ):
        self.scale = self._clamp_scale(self.scale)
        u = unit_symbol(self.use_kelvin)
        cur_h, cur_w = processed_temp_frame.shape[:2]
        out_w, out_h = self._heatmap_dims()

        cur_hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        self.last_hud_w = cur_hud_w

        if (not update_trackers or ffc_active or stream_frozen) and self.auto_threshold is not None and self.scale_bounds.t_min_int is not None:
            center_temp = float(processed_temp_frame[cur_h // 2, cur_w // 2])
            avg_temp = float(np.mean(processed_temp_frame, dtype=np.float64))
            _, _, frame_min_c, _, _, frame_max_c = locate_frame_extrema(processed_temp_frame)
            max_state = self._last_max_state
            min_state = self._last_min_state
            auto_thr = self.auto_threshold
            scale_min_int = self.scale_bounds.t_min_int
            scale_max_int = self.scale_bounds.t_max_int
        else:
            center_temp, avg_temp, max_state, min_state, frame_max_c, frame_min_c, auto_thr = extract_metrics(
                processed_temp_frame,
                self.max_tracker,
                self.min_tracker,
                smoothed_auto_thr=self.auto_threshold,
            )
            self.auto_threshold = auto_thr
            self._last_max_state = max_state
            self._last_min_state = min_state
            scale_min_int, scale_max_int = self.scale_bounds.update(
                max_state, min_state, frame_max_c=frame_max_c, frame_min_c=frame_min_c
            )

        if self.iso_mode != "off" and self.iso_temp is None:
            self.iso_temp = round((avg_temp + 2.0) * 2.0) / 2.0

        hover_hm_pos = None
        if self.hover_pos is not None:
            hover_hm_pos = (int(self.hover_pos[0]) - cur_hud_w, int(self.hover_pos[1]))

        anchor_temp, probe_temp, delta_temp = compute_point_measurements(
            processed_temp_frame,
            anchor_sensor_pt=self.anchor_sensor_pt,
            hover_heatmap_pos=hover_hm_pos,
            out_w=out_w,
            out_h=out_h,
        )

        roi_stats = compute_roi_measurements(processed_temp_frame, self.roi_sensor_rect)

        profile_res = None
        profile_stats = None
        if self.profile_enabled:
            profile_res = sample_line_profile(
                processed_temp_frame,
                anchor_sensor_pt=self.anchor_sensor_pt,
                hover_heatmap_pos=hover_hm_pos,
                out_w=out_w,
                out_h=out_h,
            )
            if profile_res is not None:
                p_vals = profile_res[0]
                profile_stats = (
                    float(np.min(p_vals)),
                    float(np.mean(p_vals, dtype=np.float64)),
                    float(np.max(p_vals)),
                )

        self._last_metrics = {
            "avg": avg_temp,
            "min": frame_min_c,
            "max": frame_max_c,
            "center": center_temp,
            "profile_stats": list(profile_stats) if profile_stats is not None else None,
            "roi_stats": list(roi_stats) if roi_stats is not None else None,
        }

        # -------------------------------------------------------------------
        # VISUALIZATION PIPELINE (SEPARATE FROM METROLOGY MATRIX)
        # -------------------------------------------------------------------
        if self.mfsr_enabled and self.last_sr_temp is not None and self.last_sr_temp.shape == (cur_h * 2, cur_w * 2):
            vis_temp = self.last_sr_temp
            hr_factor = 2.0
        else:
            vis_temp = processed_temp_frame
            hr_factor = 1.0

        eff_noise = estimate_noise_sigma(processed_temp_frame)

        if self.bilateral_enabled:
            vis_temp = apply_bilateral_3x3_temp(vis_temp, sigma_temp=self.bilateral_temp_sigma)

        if self.deconv_strength > 1e-4:
            vis_temp = self.wiener_deconv.apply(
                vis_temp,
                strength=self.deconv_strength,
                noise_sigma=eff_noise,
                hr_factor=hr_factor,
            )

        heatmap, cmap_name = render_thermal_visual(
            vis_temp,
            t_min_int=scale_min_int,
            t_max_int=scale_max_int,
            contrast=self.alpha,
            gamma=self.gamma,
            out_w=out_w,
            out_h=out_h,
            blur_level=self.blur_level,
            colormap_idx=self.colormap_idx,
            dde_mode=self.dde_mode,
            dde_strength=self.dde_strength,
            noise_sigma=eff_noise,
            hr_factor=hr_factor,
            deconv_active=(self.deconv_strength > 1e-4),
            stat_mapper=self.stat_mapper,
            update_stat_lut=update_trackers,
        )

        active_stat_lut = (
            self.stat_mapper.get_lut_for_domain(scale_min_int, scale_max_int)
            if self.dde_mode == "dde_stat"
            else None
        )

        heatmap, iso_pct = apply_isotherm_overlay(
            heatmap,
            processed_temp_frame,
            iso_mode=self.iso_mode,
            iso_temp=self.iso_temp,
            iso_band=self.iso_band,
        )

        alarm_tripped = bool(self.iso_alarm_enabled and self.iso_mode == "above" and iso_pct > 0.0)
        self._last_alarm_tripped = alarm_tripped
        if alarm_tripped and update_trackers and (time.monotonic() - self._last_beep_time) >= 1.5:
            self._last_beep_time = time.monotonic()
            QtWidgets.QApplication.beep()

        if self.args.clean_snap:
            self.last_clean_img = heatmap.copy()

        label_font = 0.56 if out_w >= 640 else 0.46

        def sensor_center_to_px(col: int, row: int):
            px = int(round((float(col) + 0.5) * float(out_w) / float(cur_w)))
            py = int(round((float(row) + 0.5) * float(out_h) / float(cur_h)))
            return px, py

        cx, cy = out_w // 2, out_h // 2
        cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 2)
        cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 2)
        cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (0, 0, 0), 1)
        cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 1)
        ctr_lbl = f"{format_temp_01(center_temp, self.use_kelvin)} {u}"
        draw_label_near_point(heatmap, ctr_lbl, cx, cy, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=-12)

        if self.markers_enabled:
            if max_state is not None:
                scol, srow, smax_c = max_state
                mx, my = sensor_center_to_px(scol, srow)
                cv2.circle(heatmap, (mx, my), 6, (0, 0, 0), 2)
                cv2.circle(heatmap, (mx, my), 6, (0, 0, 255), -1)
                smax_lbl = f"{format_temp_01(smax_c, self.use_kelvin)} {u}"
                draw_label_near_point(heatmap, smax_lbl, mx, my, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=4)

            if min_state is not None:
                scol, srow, smin_c = min_state
                lx, ly = sensor_center_to_px(scol, srow)
                cv2.circle(heatmap, (lx, ly), 6, (0, 0, 0), 2)
                cv2.circle(heatmap, (lx, ly), 6, (255, 0, 0), -1)
                smin_lbl = f"{format_temp_01(smin_c, self.use_kelvin)} {u}"
                draw_label_near_point(heatmap, smin_lbl, lx, ly, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=4)

        active_roi = self.roi_sensor_rect
        if self._roi_drag_start is not None and self._roi_drag_cur is not None:
            x0, y0 = self._roi_drag_start
            x1, y1 = self._roi_drag_cur
            active_roi = (min(x0, x1), min(y0, y1), max(x0, x1) + 1, max(y0, y1) + 1)

        if active_roi is not None:
            rx0, ry0, rx1, ry1 = active_roi
            px0 = int(round(rx0 * float(out_w) / float(cur_w)))
            py0 = int(round(ry0 * float(out_h) / float(cur_h)))
            px1 = max(px0 + 1, int(round(rx1 * float(out_w) / float(cur_w))) - 1)
            py1 = max(py0 + 1, int(round(ry1 * float(out_h) / float(cur_h))) - 1)
            cv2.rectangle(heatmap, (px0, py0), (px1, py1), (0, 0, 0), 3)
            cv2.rectangle(heatmap, (px0, py0), (px1, py1), (255, 210, 120), 1)
            if roi_stats is not None and self._roi_drag_start is None:
                r_min, r_avg, r_max = roi_stats
                roi_lbl = (
                    f"ROI {format_temp_01(r_min, self.use_kelvin)}/"
                    f"{format_temp_01(r_avg, self.use_kelvin)}/"
                    f"{format_temp_01(r_max, self.use_kelvin)}{u}"
                )
                lbl_y = py0 - 8 if py0 > 24 else min(out_h - 6, py1 + 16)
                lbl_w = cv2.getTextSize(roi_lbl, cv2.FONT_HERSHEY_SIMPLEX, label_font * 0.85, 1)[0][0]
                lbl_x = min(px0, max(4, out_w - lbl_w - 6))
                draw_outlined_text(heatmap, roi_lbl, (lbl_x, lbl_y), label_font * 0.85, (255, 210, 120), 1)

        if self.anchor_sensor_pt is not None and anchor_temp is not None:
            asx, asy = self.anchor_sensor_pt
            ax, ay = sensor_center_to_px(asx, asy)
            cv2.circle(heatmap, (ax, ay), 7, (0, 0, 0), 2)
            cv2.circle(heatmap, (ax, ay), 5, (0, 220, 255), -1)
            a_lbl = f"A: {format_temp_01(anchor_temp, self.use_kelvin)} {u}"
            draw_label_near_point(heatmap, a_lbl, ax, ay, out_w, out_h, label_font * 0.92, (0, 220, 255), dx=12, dy=8)

        if hover_hm_pos is not None and probe_temp is not None:
            hx, hy = hover_hm_pos
            probe_label = f"P: {format_temp_01(probe_temp, self.use_kelvin)} {u}"
            if delta_temp is not None and self.anchor_sensor_pt is not None:
                probe_label = f"{probe_label} (dT {format_delta_01(delta_temp, signed=True)})"
                ax, ay = sensor_center_to_px(self.anchor_sensor_pt[0], self.anchor_sensor_pt[1])
                cv2.line(heatmap, (ax, ay), (hx, hy), (0, 220, 255), 1, cv2.LINE_AA)

            draw_label_near_point(heatmap, probe_label, hx, hy, out_w, out_h, label_font * 0.95, (120, 255, 120), dx=14, dy=-10)

        if profile_res is not None:
            draw_line_profile_overlay(heatmap, profile_res, cur_w, cur_h, self.use_kelvin, hover_hm_pos)

        if ffc_active:
            draw_outlined_text(heatmap, "FFC", (out_w - 46, 22), 0.52, (0, 200, 255), 1)
        elif self.paused:
            draw_outlined_text(heatmap, "PAUSED", (out_w - 78, 22), 0.52, (0, 220, 255), 1)

        if write_video and self.recording and self.video_writer is not None:
            elapsed_sec = self._active_record_elapsed()
            self.elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_sec))

        active_copied_key = self._copied_flash_key if time.monotonic() < self._copied_flash_until else None
        if active_copied_key is None:
            self._copied_flash_key = None

        main_parts = []
        if self.hud:
            sections = self._build_hud_sections(
                auto_thr=auto_thr,
                iso_pct=iso_pct,
                cmap_name=cmap_name,
            )
            hud_panel, copy_hitboxes = render_hud_panel(
                out_h,
                self.hud_layout,
                sections,
                hovered_copy_key=self._hovered_copy_key,
                copied_flash_key=active_copied_key,
            )
            self.last_hud_w = hud_panel.shape[1]
            self.hud_copy_hitboxes = copy_hitboxes
            main_parts.append(hud_panel)
        else:
            self.hud_copy_hitboxes = {}

        main_parts.append(heatmap)

        if self.colorbar_enabled:
            bar_panel = render_colorbar_panel(
                out_h,
                colormap_idx=self.colormap_idx,
                t_min_int=scale_min_int,
                t_max_int=scale_max_int,
                contrast=self.alpha,
                gamma=self.gamma,
                locked=self.scale_bounds.locked,
                use_kelvin=self.use_kelvin,
                anchor_temp=anchor_temp,
                probe_temp=probe_temp,
                iso_mode=self.iso_mode,
                iso_temp=self.iso_temp,
                iso_band=self.iso_band,
                phe_active=(self.dde_mode == "dde_phe"),
                stat_active=(self.dde_mode == "dde_stat"),
                stat_lut=active_stat_lut,
                lut_cache=self.colorbar_cache,
            )
            main_parts.append(bar_panel)

        main_scene = np.hstack(main_parts) if len(main_parts) > 1 else heatmap

        disp_min = float(min_state[2]) if min_state is not None else float(frame_min_c)
        disp_max = float(max_state[2]) if max_state is not None else float(frame_max_c)

        status_bar = render_status_bar(
            width=main_scene.shape[1],
            avg_temp=avg_temp,
            min_temp=disp_min,
            max_temp=disp_max,
            center_temp=center_temp,
            cursor_temp=probe_temp,
            point_a_temp=anchor_temp,
            delta_temp=delta_temp,
            use_kelvin=self.use_kelvin,
            iso_mode=self.iso_mode,
            iso_temp=self.iso_temp,
            iso_band=self.iso_band,
            iso_pct=iso_pct,
            profile_enabled=self.profile_enabled,
            profile_stats=profile_stats,
            roi_stats=roi_stats,
            ffc_active=ffc_active,
            paused=self.paused,
            alarm_tripped=alarm_tripped,
            alert_text=self._active_alert(stream_frozen=stream_frozen),
            recording=self.recording,
            record_elapsed=self.elapsed_str,
            show_rec_badge=(self.recording and not self.hud),
        )
        display_img = np.vstack([main_scene, status_bar])
        self.last_display_img = display_img

        self.canvas.set_copy_hitboxes(self.hud_copy_hitboxes)
        self.canvas.set_heatmap_source_rect(QtCore.QRect(self.last_hud_w, 0, out_w, out_h))
        self.canvas.set_bgr_frame(display_img, fullscreen=self.fullscreen)

        if write_video and self.recording and self.video_writer is not None and self.video_writer.isOpened():
            elapsed_sec = self._active_record_elapsed()
            target_count = int(elapsed_sec * FPS) + 1
            repeats = max(0, min(5, target_count - self._rec_frames_written))
            for _ in range(repeats):
                self.video_writer.write(display_img)
                self._rec_frames_written += 1

    @QtCore.Slot()
    def on_frame_available(self):
        frame = self.worker.take_latest_frame()
        if frame is None:
            return

        now = time.monotonic()
        self._fps_stamps.append(now)
        if len(self._fps_stamps) >= 2:
            dt = self._fps_stamps[-1] - self._fps_stamps[0]
            if dt > 1e-3:
                self.measured_fps = (len(self._fps_stamps) - 1) / dt

        if self.paused and self.last_processed_temp is not None:
            return

        thdata = frame[SENSOR_H:]
        if self._prev_thdata is not None and np.array_equal(thdata, self._prev_thdata):
            self._frozen_frame_count += 1
        else:
            self._frozen_frame_count = 0
            self._prev_thdata = thdata.copy()

        ffc_active = 2 <= self._frozen_frame_count <= 60
        stream_frozen = self._frozen_frame_count > 60

        if (ffc_active or stream_frozen) and self.last_processed_temp is not None:
            processed_temp_frame = self.last_processed_temp
        else:
            raw_sensor_temp = parse_raw_temp_frame(thdata)
            self.last_raw_sensor_temp = raw_sensor_temp

            if self.user_nuc.capturing:
                done = self.user_nuc.feed_raw_frame(raw_sensor_temp)
                if done:
                    self.temp_filter.reset()
                    self.super_res.reset()
                    self.stat_mapper.reset()
                    self.max_tracker.reset()
                    self.min_tracker.reset()
                    self.scale_bounds.reset()
                    self._last_max_state = None
                    self._last_min_state = None
                    self._set_alert("1-PT USER NUC CALIBRATED!", 3.0)

            processed_temp_frame = self._process_raw_sensor_frame(raw_sensor_temp, update_temporal=True)
            self.last_processed_temp = processed_temp_frame

        self._render_from_processed_temp(
            processed_temp_frame,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            write_video=True,
            update_trackers=not (ffc_active or stream_frozen),
        )

    def closeEvent(self, event: QtGui.QCloseEvent):
        self.hide()
        if not self.args.no_profile:
            save_user_profile(self._export_profile_dict(), self.profile_path)
        self.offline_timer.stop()
        self._snap_timer.stop()
        self._center_timer.stop()
        self._copy_flash_timer.stop()
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.worker is not None:
            try:
                self.worker.frame_available.disconnect(self.on_frame_available)
            except Exception:
                pass
            try:
                self.worker.status_changed.disconnect(self.on_camera_status)
            except Exception:
                pass
            if self.worker.isRunning():
                self.worker.requestInterruption()
                if not self.worker.wait(3000):
                    self.worker.terminate()
                    self.worker.wait(500)
        super().closeEvent(event)