"""Lean Qt MainWindow: window geometry, scaling/centering, timers, and input -> controller routing."""

import argparse
import math
import time
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from tc001.controller import ThermalController
from tc001.core.config import save_user_profile
from tc001.core.constants import MAX_SCALE, MIN_SCALE, WINDOW_NAME
from tc001.core.state import ActionResult, RuntimeStatus
from tc001.hardware import CameraWorker
from tc001.rendering import (
    COLORBAR_PANEL_W,
    STATUS_BAR_H,
    ColorbarLutCache,
    apply_isotherm_overlay,
    build_hud_sections,
    compose_display_frame,
    compute_hud_layout,
    draw_outlined_text,
)

from .canvas import DarkCanvasWidget
from .keymap import match_qt_action
from .theme import WIDGET_MAX_SIZE


class ThermalMainWindow(QtWidgets.QMainWindow):
    """Dark-themed PySide6 window acting as a thin Qt shell around ThermalController."""

    def __init__(
        self,
        args: argparse.Namespace,
        controller: ThermalController,
        worker: CameraWorker,
    ):
        super().__init__()
        self.args = args
        self.controller = controller
        self.settings = controller.settings
        self.worker = worker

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

        self.fullscreen = False
        self.hover_pos = None
        self.last_hud_w = 0
        self.hud_copy_hitboxes = {}
        self._hovered_copy_key = None
        self._copied_flash_key = None
        self._copied_flash_until = 0.0
        self._last_beep_time = 0.0

        self._programmatic_resize = False
        self._expected_size = None

        self.colorbar_cache = ColorbarLutCache()
        self.hud_layout = self._rebuild_hud_layout()
        self.settings.display.scale = self._clamp_scale(self.settings.display.desired_scale)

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

    def _rebuild_hud_layout(self) -> dict:
        sample_sections = build_hud_sections(
            self.settings,
            RuntimeStatus(gain_label=self.controller.hw_bridge.gain_label()),
            auto_thr=1.0,
            iso_pct=0.0,
            cmap_name="JET",
            visible_keys=self.settings.ui.hud_visible_keys,
        )
        cfg_label = "CONFIG (OFF)" if self.controller.no_profile else "CONFIG PATH"
        path_items = [
            ("save_dir", "SAVE PATH", self.controller.save_dir, False),
            ("config_path", cfg_label, self.controller.profile_path, bool(self.controller.no_profile)),
        ]
        hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=4, compact=False)
        _, avail_h, _ = self._screen_available_client_size()
        if hud_layout["min_h"] + STATUS_BAR_H > avail_h:
            hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=2, compact=True)
        if hud_layout["min_h"] + STATUS_BAR_H > avail_h:
            hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=1, compact=True)
        return hud_layout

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
        _, cur_h = self.controller.current_sensor_dims()
        if self.settings.ui.hud_enabled:
            return max(MIN_SCALE, float(self.hud_layout["min_h"]) / float(cur_h))
        return MIN_SCALE

    def _max_allowed_scale(self) -> float:
        cur_w, cur_h = self.controller.current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.settings.ui.hud_enabled else 0
        bar_w = COLORBAR_PANEL_W if self.settings.ui.colorbar_enabled else 0
        avail_w, avail_h, _ = self._screen_available_client_size()
        avail_hm_w = max(cur_w * MIN_SCALE, avail_w - hud_w - bar_w)
        avail_hm_h = max(cur_h * MIN_SCALE, avail_h - STATUS_BAR_H)
        screen_max = min(avail_hm_w / float(cur_w), avail_hm_h / float(cur_h))
        return max(self._min_allowed_scale(), min(MAX_SCALE, screen_max))

    def _clamp_scale(self, value: float) -> float:
        return max(self._min_allowed_scale(), min(self._max_allowed_scale(), float(value)))

    def _heatmap_dims(self):
        cur_w, cur_h = self.controller.current_sensor_dims()
        s = self._clamp_scale(self.settings.display.scale)
        out_h = int(round(cur_h * s))
        if self.settings.ui.hud_enabled:
            out_h = max(out_h, int(self.hud_layout["min_h"]))
        out_w = max(int(round(cur_w * MIN_SCALE)), int(round(out_h * float(cur_w) / float(cur_h))))
        return out_w, out_h

    def _expected_window_size(self):
        out_w, out_h = self._heatmap_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.settings.ui.hud_enabled else 0
        bar_w = COLORBAR_PANEL_W if self.settings.ui.colorbar_enabled else 0
        return hud_w + out_w + bar_w, out_h + STATUS_BAR_H

    def _window_min_max_sizes(self):
        cur_w, cur_h = self.controller.current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.settings.ui.hud_enabled else 0
        bar_w = COLORBAR_PANEL_W if self.settings.ui.colorbar_enabled else 0

        min_s = self._min_allowed_scale()
        min_hm_h = int(math.ceil(cur_h * min_s))
        if self.settings.ui.hud_enabled:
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

    def _recenter_to_expected(self):
        if self.fullscreen:
            return
        target_w, target_h = self._expected_size or self._expected_window_size()
        self._place_window_centered(target_w, target_h)

    def _apply_window_constraints(self, center: bool = False):
        if self.fullscreen:
            return
        self._snap_timer.stop()

        if self.controller.recorder.recording and self.controller.last_display_img is not None:
            h, w = self.controller.last_display_img.shape[:2]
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
        if self.fullscreen or self.controller.recorder.recording:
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
        if self._programmatic_resize or self.fullscreen or self.controller.recorder.recording:
            return

        new_w = int(event.size().width())
        new_h = int(event.size().height())
        if self._expected_size is not None and (new_w, new_h) == self._expected_size:
            return

        old = event.oldSize()
        dw = abs(new_w - old.width()) if old.isValid() else 1
        dh = abs(new_h - old.height()) if old.isValid() else 1

        cur_w, cur_h = self.controller.current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.settings.ui.hud_enabled else 0
        bar_w = COLORBAR_PANEL_W if self.settings.ui.colorbar_enabled else 0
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
        if abs(clamped_s - self.settings.display.scale) > 1e-4:
            self.settings.display.scale = clamped_s
            self.settings.display.desired_scale = clamped_s
            self._rerender_cached_temp()
        self._snap_timer.start(90)

    def _set_scale_and_apply(self, new_scale: float, center: bool = False):
        clamped = self._clamp_scale(new_scale)
        self.settings.display.scale = clamped
        self.settings.display.desired_scale = clamped
        self._apply_window_constraints(center=center)
        if not self.controller.camera_online and self.controller.pipeline.last_processed_temp is None:
            self._render_offline_if_needed()
        else:
            self._rerender_cached_temp()

    def _on_wheel_zoom(self, direction: int):
        if self.controller.recorder.recording or self.fullscreen:
            return
        new_s = round((self.settings.display.scale + direction * 0.2) * 10.0) / 10.0
        if abs(self._clamp_scale(new_s) - self.settings.display.scale) > 1e-4:
            self._set_scale_and_apply(new_s, center=False)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self._snap_timer.stop()
            self._center_timer.stop()
            self.setMinimumSize(0, 0)
            self.setMaximumSize(WIDGET_MAX_SIZE, WIDGET_MAX_SIZE)
            self.showFullScreen()
            if not self.controller.camera_online and self.controller.last_display_img is None:
                self._render_offline_if_needed()
            elif self.controller.last_display_img is not None:
                self.canvas.set_bgr_frame(self.controller.last_display_img, fullscreen=True)
        else:
            self.showNormal()
            self.settings.display.scale = self._clamp_scale(self.settings.display.desired_scale)
            self._apply_window_constraints(center=True)
            if not self.controller.camera_online and self.controller.last_display_img is None:
                self._render_offline_if_needed()
            elif self.controller.last_display_img is not None:
                self.canvas.set_bgr_frame(self.controller.last_display_img, fullscreen=False)

    # ------------------------------------------------------------------
    # Mouse & Clipboard events
    # ------------------------------------------------------------------
    def _find_hovered_copy_key(self, x: int, y: int):
        for key, (rect, _) in self.hud_copy_hitboxes.items():
            if rect.contains(x, y):
                return key
        return None

    def _on_copy_flash_expired(self):
        self._copied_flash_key = None
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_copy_path_clicked(self, key: str):
        if key == "save_dir":
            path_str = self.controller.save_dir
        elif key == "config_path":
            path_str = self.controller.profile_path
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
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_mouse_move(self, x: int, y: int):
        if x < 0 or y < 0:
            self.hover_pos = None
            self._hovered_copy_key = None
        else:
            self.hover_pos = (int(x), int(y))
            self._hovered_copy_key = self._find_hovered_copy_key(int(x), int(y))
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_mouse_left(self):
        self.hover_pos = None
        self._hovered_copy_key = None
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_anchor_set(self, x: int, y: int):
        out_w, out_h = self._heatmap_dims()
        if self.controller.set_anchor_from_heatmap(int(x) - self.last_hud_w, int(y), out_w, out_h):
            if self.controller.is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_anchor_clear(self):
        self.controller.clear_anchor()
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_roi_clear(self):
        self.controller.clear_roi()
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_roi_drag_start(self, x: int, y: int):
        out_w, out_h = self._heatmap_dims()
        if self.controller.start_roi_drag(int(x) - self.last_hud_w, int(y), out_w, out_h):
            if self.controller.is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_roi_drag_update(self, x: int, y: int):
        out_w, out_h = self._heatmap_dims()
        if self.controller.update_roi_drag(int(x) - self.last_hud_w, int(y), out_w, out_h):
            if self.controller.is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_roi_drag_finish(self, x: int, y: int):
        out_w, out_h = self._heatmap_dims()
        self.controller.finish_roi_drag(int(x) - self.last_hud_w, int(y), out_w, out_h)
        if self.controller.is_cached_display_mode():
            self._rerender_cached_temp()

    # ------------------------------------------------------------------
    # Keyboard routing & ActionResult application (reusable by future Settings UI)
    # ------------------------------------------------------------------
    def _apply_action_result(self, res: ActionResult) -> None:
        if res.request_close:
            self.close()
            return
        if res.toggle_fullscreen:
            self.toggle_fullscreen()
            return

        if res.update_window_constraints:
            self.hud_layout = self._rebuild_hud_layout()
            if res.recenter_window:
                self.hover_pos = None
                self.settings.display.scale = self._clamp_scale(self.settings.display.desired_scale)
            elif self.settings.ui.hud_enabled:
                self.settings.display.scale = self._clamp_scale(self.settings.display.desired_scale)
            else:
                self.settings.display.scale = self._clamp_scale(self.settings.display.scale)
            self._apply_window_constraints(center=res.recenter_window)

        if res.recompute_temp:
            if self.controller.pipeline.recompute_cached(self.settings):
                self._render_current(write_video=False, update_trackers=res.update_trackers_on_recompute)
            else:
                self._rerender_cached_temp()
        elif res.rerender:
            if not self.controller.camera_online and self.controller.pipeline.last_processed_temp is None:
                self._render_offline_if_needed()
            else:
                self._render_current(write_video=False, update_trackers=res.update_trackers_on_recompute)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        action = match_qt_action(event)
        if action is None:
            super().keyPressEvent(event)
            return

        if action == "SCALE_UP":
            if self.controller.recorder.recording:
                self.controller.set_alert("STOP REC TO CHANGE SCALE", 2.0)
                if self.controller.is_cached_display_mode():
                    self._rerender_cached_temp()
            else:
                next_int = min(
                    self._max_allowed_scale(),
                    float(int(math.floor(self.settings.display.scale + 1e-4)) + 1),
                )
                self._set_scale_and_apply(next_int, center=True)
            return

        if action == "SCALE_DOWN":
            if self.controller.recorder.recording:
                self.controller.set_alert("STOP REC TO CHANGE SCALE", 2.0)
                if self.controller.is_cached_display_mode():
                    self._rerender_cached_temp()
            else:
                prev_int = float(int(math.ceil(self.settings.display.scale - 1e-4)) - 1)
                self._set_scale_and_apply(prev_int, center=True)
            return

        shift = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        res = self.controller.handle_action(action, shift=shift, fullscreen=self.fullscreen)
        self._apply_action_result(res)
        if res.handled:
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Frame rendering & camera callbacks
    # ------------------------------------------------------------------
    def on_camera_status(self, online: bool, message: str):
        self.controller.set_camera_status(online, message)
        if not online:
            self._render_offline_if_needed()

    def _render_offline_if_needed(self):
        if self.controller.camera_online:
            return
        total_w, total_h = self._expected_window_size()
        self.last_hud_w = 0
        self.hud_copy_hitboxes = {}
        blank = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        blank[:, :] = (18, 18, 22)
        font = cv2.FONT_HERSHEY_SIMPLEX
        msg = self.controller.camera_status_msg
        (tw, _), _ = cv2.getTextSize(msg, font, 0.52, 1)
        tx = max(16, (total_w - tw) // 2)
        draw_outlined_text(blank, msg, (tx, total_h // 2), 0.52, (80, 120, 255), 1)
        self.canvas.set_copy_hitboxes({})
        self.canvas.set_heatmap_source_rect(QtCore.QRect())
        self.canvas.set_bgr_frame(blank, fullscreen=self.fullscreen)

    def _rerender_cached_temp(self):
        self._render_current(write_video=False, update_trackers=False)

    def _render_current(self, *, write_video: bool, update_trackers: bool):
        if self.controller.pipeline.last_processed_temp is None:
            return

        self.settings.display.scale = self._clamp_scale(self.settings.display.scale)
        out_w, out_h = self._heatmap_dims()
        cur_hud_w = int(self.hud_layout["panel_w"]) if self.settings.ui.hud_enabled else 0
        self.last_hud_w = cur_hud_w

        hover_hm_pos = None
        if self.hover_pos is not None:
            hover_hm_pos = (int(self.hover_pos[0]) - cur_hud_w, int(self.hover_pos[1]))

        ffc_active = (not self.controller.paused) and self.controller.pipeline.ffc_active
        stream_frozen = (not self.controller.paused) and self.controller.pipeline.stream_frozen

        frame_res = self.controller.pipeline.evaluate_and_render(
            self.settings,
            out_w=out_w,
            out_h=out_h,
            update_trackers=update_trackers,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            hover_hm_pos=hover_hm_pos,
            anchor_sensor_pt=self.controller.anchor_sensor_pt,
            roi_sensor_rect=self.controller.roi_sensor_rect,
            apply_isotherm_fn=apply_isotherm_overlay,
        )
        if frame_res is None:
            return

        self.controller.last_metrics = frame_res.metrics
        self.controller.last_alarm_tripped = frame_res.metrics.alarm_tripped
        if frame_res.metrics.alarm_tripped and update_trackers and (time.monotonic() - self._last_beep_time) >= 1.5:
            self._last_beep_time = time.monotonic()
            QtWidgets.QApplication.beep()

        if write_video and self.controller.recorder.recording:
            self.controller.recorder.refresh_elapsed_str()

        active_copied_key = self._copied_flash_key if time.monotonic() < self._copied_flash_until else None
        if active_copied_key is None:
            self._copied_flash_key = None

        status = self.controller.build_runtime_status(fullscreen=self.fullscreen)
        cur_w, cur_h = self.controller.current_sensor_dims()

        comp = compose_display_frame(
            frame_res,
            self.settings,
            status,
            hud_layout=self.hud_layout,
            colorbar_cache=self.colorbar_cache,
            cur_w=cur_w,
            cur_h=cur_h,
            anchor_sensor_pt=self.controller.anchor_sensor_pt,
            active_roi_rect=self.controller.active_roi_rect(),
            roi_dragging=(self.controller.roi_drag_start is not None),
            hover_hm_pos=hover_hm_pos,
            hovered_copy_key=self._hovered_copy_key,
            copied_flash_key=active_copied_key,
            capture_clean_img=bool(self.args.clean_snap),
        )

        self.last_hud_w = comp.hud_w
        self.hud_copy_hitboxes = comp.copy_hitboxes
        self.controller.last_display_img = comp.display_img
        if comp.clean_img is not None:
            self.controller.last_clean_img = comp.clean_img

        self.canvas.set_copy_hitboxes(comp.copy_hitboxes)
        hx, hy, hw, hh = comp.heatmap_rect_xywh
        self.canvas.set_heatmap_source_rect(QtCore.QRect(hx, hy, hw, hh))
        self.canvas.set_bgr_frame(comp.display_img, fullscreen=self.fullscreen)

        if write_video:
            self.controller.recorder.write_paced_frame(comp.display_img)

    @QtCore.Slot()
    def on_frame_available(self):
        frame = self.worker.take_latest_frame()
        if frame is None:
            return
        if not self.controller.ingest_raw_frame(frame):
            return
        update_trackers = not (self.controller.pipeline.ffc_active or self.controller.pipeline.stream_frozen)
        self._render_current(write_video=True, update_trackers=update_trackers)

    def closeEvent(self, event: QtGui.QCloseEvent):
        self.hide()
        if not self.controller.no_profile:
            save_user_profile(self.settings.to_profile_dict(), self.controller.profile_path)
        self.offline_timer.stop()
        self._snap_timer.stop()
        self._center_timer.stop()
        self._copy_flash_timer.stop()
        self.controller.recorder.stop()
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