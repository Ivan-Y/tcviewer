"""UI-agnostic application controller owning session settings, pipeline, capture, and commands."""

from collections import deque
import time
from typing import Iterable, Optional, Tuple
import numpy as np

from tc001.core.config import derive_nuc_path
from tc001.core.constants import COLORMAPS, DDE_MODES, ISOTHERM_MODES, SENSOR_H, SENSOR_W
from tc001.core.geometry import transform_point_screen, transform_rect_screen
from tc001.core.state import ActionResult, FrameMetrics, RuntimeStatus, ViewerSettings
from tc001.core.units import (
    clamp_blur_level,
    format_delta_01,
    nearest_temporal_preset,
    step_deconv_level,
    step_temporal_frames,
    unit_symbol,
)
from tc001.export import VideoRecorderController, build_snapshot_metadata, save_snapshot
from tc001.hardware import TC001HardwareBridge
from tc001.processing import ThermalPipeline


class ThermalController:
    """
    Central application controller.
    Exposes both absolute setters (for future Qt settings menus/dialogs) and
    relative step/cycle commands (for keyboard shortcuts) with consistent side effects.
    """

    def __init__(
        self,
        settings: ViewerSettings,
        *,
        save_dir: str,
        profile_path: str,
        no_profile: bool = False,
        track_window: int = 8,
        clean_snap: bool = False,
        export_csv: bool = True,
        export_meta: bool = True,
    ):
        self.settings = settings
        self.save_dir = save_dir
        self.profile_path = profile_path
        self.no_profile = bool(no_profile)
        self.clean_snap = bool(clean_snap)
        self.export_csv = bool(export_csv)
        self.export_meta = bool(export_meta)

        nuc_path = None if self.no_profile else derive_nuc_path(profile_path)
        self.pipeline = ThermalPipeline(settings, nuc_path=nuc_path, track_window=track_window)
        self.hw_bridge = TC001HardwareBridge()
        self.recorder = VideoRecorderController()

        self.paused: bool = False
        self.camera_online: bool = False
        self.camera_status_msg: str = "CONNECTING TO CAMERA..."
        self.last_snap_str: str = "NONE"

        self.alert_msg: Optional[str] = None
        self.alert_until: float = 0.0
        self.last_alarm_tripped: bool = False

        self._fps_stamps = deque(maxlen=30)
        self.measured_fps: float = 0.0

        self.anchor_sensor_pt: Optional[Tuple[int, int]] = None
        self.roi_sensor_rect: Optional[Tuple[int, int, int, int]] = None
        self.roi_drag_start: Optional[Tuple[int, int]] = None
        self.roi_drag_cur: Optional[Tuple[int, int]] = None

        self.last_metrics: Optional[FrameMetrics] = None
        self.last_display_img: Optional[np.ndarray] = None
        self.last_clean_img: Optional[np.ndarray] = None

    def current_sensor_dims(self) -> Tuple[int, int]:
        if self.settings.display.rotation_deg in (90, 270):
            return SENSOR_H, SENSOR_W
        return SENSOR_W, SENSOR_H

    def is_cached_display_mode(self) -> bool:
        return self.paused or self.pipeline.frozen_frame_count >= 2

    def set_alert(self, msg: Optional[str], duration_sec: float = 3.0) -> None:
        if msg is None:
            self.alert_msg = None
            return
        self.alert_msg = msg
        self.alert_until = time.monotonic() + float(duration_sec)

    def active_alert(self, stream_frozen: bool = False) -> Optional[str]:
        if not self.camera_online:
            return self.camera_status_msg
        if self.pipeline.user_nuc.capturing:
            return f"NUC CAPTURING {self.pipeline.user_nuc.progress_str} (KEEP UNIFORM!)"
        if stream_frozen:
            return "STREAM FROZEN"
        if self.alert_msg and time.monotonic() < self.alert_until:
            return self.alert_msg
        self.alert_msg = None
        return None

    def set_camera_status(self, online: bool, message: str) -> None:
        self.camera_online = bool(online)
        self.camera_status_msg = message
        self.recorder.sync_pause_state(paused=self.paused, camera_online=self.camera_online)

    def ingest_raw_frame(self, frame: np.ndarray) -> bool:
        """
        Processes one incoming YUYV frame if live.
        Returns True if caller should render the updated frame.
        """
        now = time.monotonic()
        self._fps_stamps.append(now)
        if len(self._fps_stamps) >= 2:
            dt = self._fps_stamps[-1] - self._fps_stamps[0]
            if dt > 1e-3:
                self.measured_fps = (len(self._fps_stamps) - 1) / dt

        if self.paused and self.pipeline.last_processed_temp is not None:
            return False

        nuc_done = self.pipeline.ingest_raw_yuyv_frame(frame, self.settings)
        if nuc_done:
            self.set_alert("1-PT USER NUC CALIBRATED!", 3.0)
        return True

    def build_runtime_status(self, fullscreen: bool = False) -> RuntimeStatus:
        stream_frozen = (not self.paused) and self.pipeline.stream_frozen
        ffc_active = (not self.paused) and self.pipeline.ffc_active
        return RuntimeStatus(
            paused=self.paused,
            camera_online=self.camera_online,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            measured_fps=self.measured_fps,
            recording=self.recorder.recording,
            record_elapsed=self.recorder.elapsed_str,
            last_snap_str=self.last_snap_str,
            fullscreen=bool(fullscreen),
            gain_label=self.hw_bridge.gain_label(),
            nuc_progress_str=self.pipeline.user_nuc.progress_str,
            nuc_capturing=self.pipeline.user_nuc.capturing,
            nuc_active=bool(self.pipeline.user_nuc.has_map and self.pipeline.user_nuc.enabled),
            mfsr_frames=self.pipeline.super_res.frame_count,
            scale_locked=self.pipeline.scale_bounds.locked,
            scale_min_int=self.pipeline.scale_bounds.t_min_int,
            scale_max_int=self.pipeline.scale_bounds.t_max_int,
            alarm_tripped=self.last_alarm_tripped,
            alert_text=self.active_alert(stream_frozen=stream_frozen),
        )

    def _finish_mutation(
        self,
        *,
        radiometry_changed: bool = False,
        destripe_changed: bool = False,
        reset_scale: bool = True,
        alert_msg: Optional[str] = None,
        alert_duration: float = 2.0,
    ) -> ActionResult:
        if alert_msg:
            self.set_alert(alert_msg, alert_duration)
        if radiometry_changed:
            self.pipeline.reset_for_radiometry_change(reset_scale=reset_scale)
        elif destripe_changed:
            self.pipeline.reset_for_destripe_change()

        if (radiometry_changed or destripe_changed) and self.is_cached_display_mode():
            return ActionResult(
                recompute_temp=True,
                update_trackers_on_recompute=True,
                alert_msg=alert_msg,
                alert_duration_sec=alert_duration,
            )
        return ActionResult(
            rerender=self.is_cached_display_mode(),
            alert_msg=alert_msg,
            alert_duration_sec=alert_duration,
        )

    # ------------------------------------------------------------------
    # Measurement / Pointer / ROI helpers
    # ------------------------------------------------------------------
    def _heatmap_to_sensor_clamped(self, hx: int, hy: int, out_w: int, out_h: int) -> Tuple[int, int]:
        cur_w, cur_h = self.current_sensor_dims()
        cx = max(0, min(max(1, out_w) - 1, int(hx)))
        cy = max(0, min(max(1, out_h) - 1, int(hy)))
        return cx * cur_w // max(1, out_w), cy * cur_h // max(1, out_h)

    def set_anchor_from_heatmap(self, hx: int, hy: int, out_w: int, out_h: int) -> bool:
        if not (0 <= hx < out_w and 0 <= hy < out_h):
            return False
        self.anchor_sensor_pt = self._heatmap_to_sensor_clamped(hx, hy, out_w, out_h)
        return True

    def clear_anchor(self) -> None:
        self.anchor_sensor_pt = None

    def start_roi_drag(self, hx: int, hy: int, out_w: int, out_h: int) -> bool:
        if not (0 <= hx < out_w and 0 <= hy < out_h):
            return False
        pt = self._heatmap_to_sensor_clamped(hx, hy, out_w, out_h)
        self.roi_drag_start = pt
        self.roi_drag_cur = pt
        return True

    def update_roi_drag(self, hx: int, hy: int, out_w: int, out_h: int) -> bool:
        if self.roi_drag_start is None:
            return False
        self.roi_drag_cur = self._heatmap_to_sensor_clamped(hx, hy, out_w, out_h)
        return True

    def finish_roi_drag(self, hx: int, hy: int, out_w: int, out_h: int) -> None:
        if self.roi_drag_start is not None:
            x0, y0 = self.roi_drag_start
            x1, y1 = self._heatmap_to_sensor_clamped(hx, hy, out_w, out_h)
            rx0, rx1 = min(x0, x1), max(x0, x1) + 1
            ry0, ry1 = min(y0, y1), max(y0, y1) + 1
            if (rx1 - rx0) >= 2 and (ry1 - ry0) >= 2:
                self.roi_sensor_rect = (rx0, ry0, rx1, ry1)
        self.roi_drag_start = None
        self.roi_drag_cur = None

    def clear_roi(self) -> None:
        self.roi_sensor_rect = None
        self.roi_drag_start = None
        self.roi_drag_cur = None

    def active_roi_rect(self) -> Optional[Tuple[int, int, int, int]]:
        if self.roi_drag_start is not None and self.roi_drag_cur is not None:
            x0, y0 = self.roi_drag_start
            x1, y1 = self.roi_drag_cur
            return (min(x0, x1), min(y0, y1), max(x0, x1) + 1, max(y0, y1) + 1)
        return self.roi_sensor_rect

    def clear_measurements(self) -> ActionResult:
        self.anchor_sensor_pt = None
        self.clear_roi()
        return self._finish_mutation(alert_msg="CLEARED ANCHOR A & ROI")

    # ------------------------------------------------------------------
    # Absolute Setters & Commands (shared by hotkeys and future Settings UI)
    # ------------------------------------------------------------------
    def set_paused(self, paused: bool) -> ActionResult:
        self.paused = bool(paused)
        self.recorder.sync_pause_state(paused=self.paused, camera_online=self.camera_online)
        return ActionResult(rerender=True)

    def set_emissivity(self, value: float) -> ActionResult:
        new_eps = max(0.10, min(1.00, round(float(value), 2)))
        if abs(new_eps - self.settings.radiometry.emissivity) < 1e-6:
            return ActionResult()
        self.settings.radiometry.emissivity = new_eps
        return self._finish_mutation(radiometry_changed=True)

    def step_emissivity(self, delta: float) -> ActionResult:
        return self.set_emissivity(self.settings.radiometry.emissivity + delta)

    def set_t_refl(self, value: float) -> ActionResult:
        new_t = max(-40.0, min(200.0, round(float(value), 1)))
        if abs(new_t - self.settings.radiometry.t_refl) < 1e-6:
            return ActionResult()
        self.settings.radiometry.t_refl = new_t
        if self.settings.radiometry.emissivity < 0.999:
            return self._finish_mutation(radiometry_changed=True)
        return ActionResult(rerender=self.is_cached_display_mode())

    def step_t_refl(self, delta: float) -> ActionResult:
        return self.set_t_refl(self.settings.radiometry.t_refl + delta)

    def set_cal_offset(self, value: float) -> ActionResult:
        new_cal = max(-10.0, min(10.0, round(float(value), 1)))
        actual_delta = new_cal - self.settings.radiometry.cal_offset
        if abs(actual_delta) <= 1e-6:
            return ActionResult()
        self.settings.radiometry.cal_offset = new_cal
        self.pipeline.shift_calibration(actual_delta)
        if self.settings.analysis.iso_temp is not None:
            self.settings.analysis.iso_temp = round(self.settings.analysis.iso_temp + actual_delta, 1)
        if self.is_cached_display_mode() and self.pipeline.last_raw_sensor_temp is not None:
            return ActionResult(recompute_temp=True, update_trackers_on_recompute=True)
        return ActionResult(rerender=self.is_cached_display_mode())

    def adjust_calibration(self, delta_step: float) -> ActionResult:
        return self.set_cal_offset(self.settings.radiometry.cal_offset + delta_step)

    def set_use_kelvin(self, use_kelvin: bool) -> ActionResult:
        self.settings.radiometry.use_kelvin = bool(use_kelvin)
        return ActionResult(rerender=self.is_cached_display_mode())

    def set_temp_frames(self, frames: int) -> ActionResult:
        val = nearest_temporal_preset(int(frames))
        self.settings.denoise.temp_frames = val
        self.pipeline.temp_filter.set_frames(val)
        return ActionResult(rerender=self.is_cached_display_mode())

    def step_temp_frames(self, direction: int) -> ActionResult:
        next_val = step_temporal_frames(self.settings.denoise.temp_frames, direction)
        return self.set_temp_frames(next_val)

    def set_destripe_enabled(self, enabled: bool) -> ActionResult:
        self.settings.denoise.destripe_enabled = bool(enabled)
        return self._finish_mutation(
            destripe_changed=True,
            alert_msg=f"DESTRIPE (W-FFT): {'ON' if self.settings.denoise.destripe_enabled else 'OFF'}",
        )

    def set_bilateral_enabled(self, enabled: bool) -> ActionResult:
        self.settings.denoise.bilateral_enabled = bool(enabled)
        return self._finish_mutation(
            alert_msg=f"BILATERAL (VIS): {'ON' if self.settings.denoise.bilateral_enabled else 'OFF'}",
        )

    def set_nuc_enabled(self, enabled: bool) -> ActionResult:
        if not self.pipeline.user_nuc.has_map:
            return self.start_nuc_capture()
        val = bool(enabled)
        self.settings.radiometry.nuc_enabled = val
        self.pipeline.user_nuc.enabled = val
        return self._finish_mutation(
            radiometry_changed=True,
            alert_msg=f"USER NUC: {'ON' if val else 'OFF'}",
        )

    def start_nuc_capture(self) -> ActionResult:
        if self.paused or not self.camera_online:
            msg = "RESUME LIVE STREAM TO CAPTURE NUC"
            self.set_alert(msg, 2.5)
            return ActionResult(rerender=self.is_cached_display_mode(), alert_msg=msg, alert_duration_sec=2.5)
        self.pipeline.user_nuc.start_capture()
        msg = "NUC CAPTURING 32F (COVER LENS)"
        self.set_alert(msg, 3.0)
        return ActionResult(alert_msg=msg, alert_duration_sec=3.0)

    def set_dde_mode(self, mode: str) -> ActionResult:
        if mode not in DDE_MODES:
            return ActionResult()
        self.settings.enhancement.dde_mode = mode
        self.pipeline.stat_mapper.reset()
        lbl = {
            "off": "OFF",
            "dde": "DDE",
            "dde_phe": "DDE + PHE",
            "dde_stat": "DDE + AUTO STAT",
        }[mode]
        return self._finish_mutation(alert_msg=f"DETAIL MODE: {lbl}")

    def cycle_dde_mode(self) -> ActionResult:
        cur = self.settings.enhancement.dde_mode
        next_idx = (DDE_MODES.index(cur) + 1) % len(DDE_MODES)
        return self.set_dde_mode(DDE_MODES[next_idx])

    def set_dde_strength(self, strength: float, auto_enable: bool = False) -> ActionResult:
        val = max(0.5, min(3.0, round(float(strength) * 4.0) / 4.0))
        self.settings.enhancement.dde_strength = val
        if auto_enable and self.settings.enhancement.dde_mode == "off":
            self.settings.enhancement.dde_mode = "dde"
        return self._finish_mutation(alert_msg=f"DDE STRENGTH: {val:.2f}")

    def set_deconv_strength(self, strength: float) -> ActionResult:
        val = max(0.0, min(1.0, round(float(strength), 2)))
        self.settings.enhancement.deconv_strength = val
        msg = "OFF" if val <= 1e-4 else f"{val:.1f}"
        return self._finish_mutation(alert_msg=f"PSF DECONV: {msg}")

    def cycle_deconv_strength(self) -> ActionResult:
        return self.set_deconv_strength(step_deconv_level(self.settings.enhancement.deconv_strength))

    def set_mfsr_enabled(self, enabled: bool) -> ActionResult:
        val = bool(enabled)
        self.settings.enhancement.mfsr_enabled = val
        self.pipeline.refresh_mfsr_from_cached(val)
        return self._finish_mutation(alert_msg=f"2X SUPER-RES (MFSR): {'ON' if val else 'OFF'}")

    def _ensure_iso_temp_initialized(self) -> None:
        if self.settings.analysis.iso_temp is not None:
            return
        if self.pipeline.last_processed_temp is not None:
            base = float(np.mean(self.pipeline.last_processed_temp, dtype=np.float64)) + 2.0
            self.settings.analysis.iso_temp = round(base * 2.0) / 2.0
        else:
            self.settings.analysis.iso_temp = 30.0

    def set_isotherm(
        self,
        *,
        mode: Optional[str] = None,
        temp_c: Optional[float] = None,
        band_c: Optional[float] = None,
        alarm_enabled: Optional[bool] = None,
        announce_band: bool = False,
    ) -> ActionResult:
        if mode is not None and mode in ISOTHERM_MODES:
            self.settings.analysis.iso_mode = mode
            if mode != "off":
                self._ensure_iso_temp_initialized()
        if temp_c is not None:
            self._ensure_iso_temp_initialized()
            self.settings.analysis.iso_temp = max(-40.0, min(600.0, round(float(temp_c), 1)))
        if band_c is not None:
            self.settings.analysis.iso_band = max(0.2, min(25.0, round(float(band_c), 1)))
        if alarm_enabled is not None:
            self.settings.analysis.iso_alarm_enabled = bool(alarm_enabled)

        alert = None
        if announce_band:
            u = unit_symbol(self.settings.radiometry.use_kelvin)
            alert = f"ISO BAND: +-{format_delta_01(self.settings.analysis.iso_band)}{u}"
        return self._finish_mutation(alert_msg=alert)

    def cycle_iso_mode(self) -> ActionResult:
        cur = self.settings.analysis.iso_mode
        next_idx = (ISOTHERM_MODES.index(cur) + 1) % len(ISOTHERM_MODES)
        return self.set_isotherm(mode=ISOTHERM_MODES[next_idx])

    def set_markers_enabled(self, enabled: bool) -> ActionResult:
        self.settings.analysis.markers_enabled = bool(enabled)
        return ActionResult(rerender=self.is_cached_display_mode())

    def set_profile_enabled(self, enabled: bool) -> ActionResult:
        self.settings.analysis.profile_enabled = bool(enabled)
        return ActionResult(rerender=self.is_cached_display_mode())

    def set_visual_adjustments(
        self,
        *,
        contrast: Optional[float] = None,
        gamma: Optional[float] = None,
        blur_level: Optional[float] = None,
        colormap_idx: Optional[int] = None,
    ) -> ActionResult:
        if contrast is not None:
            self.settings.display.contrast = max(0.1, min(3.0, round(float(contrast), 1)))
        if gamma is not None:
            self.settings.display.gamma = max(0.4, min(2.2, round(float(gamma), 1)))
        if blur_level is not None:
            self.settings.display.blur_level = clamp_blur_level(float(blur_level))
        if colormap_idx is not None:
            self.settings.display.colormap_idx = int(colormap_idx) % len(COLORMAPS)
        return ActionResult(rerender=self.is_cached_display_mode())

    def reset_visual_adjustments(self) -> ActionResult:
        self.settings.display.contrast = 1.0
        self.settings.display.gamma = 1.0
        self.settings.display.blur_level = 0.0
        return self._finish_mutation(alert_msg="DISPLAY RESET (CONTRAST/GAMMA/BLUR)")

    def set_scale_locked(self, locked: bool) -> ActionResult:
        self.pipeline.scale_bounds.set_locked(bool(locked))
        return ActionResult(rerender=self.is_cached_display_mode())

    def adjust_locked_scale(self, shift_c: int = 0, widen_c: int = 0) -> ActionResult:
        if not self.pipeline.scale_bounds.locked:
            return self._finish_mutation(alert_msg="PRESS (L) TO LOCK SCALE FIRST")
        self.pipeline.scale_bounds.adjust_locked(shift_c=shift_c, widen_c=widen_c)
        if self.is_cached_display_mode():
            self.pipeline.stat_mapper.reset()
        return ActionResult(rerender=self.is_cached_display_mode())

    def set_hud_visible_keys(self, visible_keys: Optional[Iterable[str]]) -> ActionResult:
        self.settings.ui.hud_visible_keys = frozenset(visible_keys) if visible_keys is not None else None
        return ActionResult(update_window_constraints=True, rerender=True)

    def set_full_view(self, enabled: bool) -> ActionResult:
        if self.recorder.recording:
            return self._finish_mutation(alert_msg="STOP REC TO TOGGLE FULL VIEW")
        val = bool(enabled)
        self.settings.ui.hud_enabled = val
        self.settings.ui.colorbar_enabled = val
        self.settings.analysis.profile_enabled = val
        return ActionResult(update_window_constraints=True, rerender=True)

    def toggle_gain(self) -> ActionResult:
        ok, _, msg = self.hw_bridge.toggle_gain()
        self.set_alert(msg, 3.0)
        if ok:
            self.pipeline.reset_for_radiometry_change(reset_scale=True)
        return ActionResult(rerender=self.is_cached_display_mode(), alert_msg=msg, alert_duration_sec=3.0)

    def apply_screen_orientation_op(self, op: str) -> ActionResult:
        is_90 = op in ("rot90", "rot270")
        if is_90 and self.recorder.recording:
            return self._finish_mutation(alert_msg="STOP REC TO ROTATE 90 DEG")

        cur_w, cur_h = self.current_sensor_dims()
        odd_flips = self.settings.display.flip_h ^ self.settings.display.flip_v

        if op == "rot90":
            self.settings.display.rotation_deg = (self.settings.display.rotation_deg + (-90 if odd_flips else 90)) % 360
        elif op == "rot270":
            self.settings.display.rotation_deg = (self.settings.display.rotation_deg + (90 if odd_flips else -90)) % 360
        elif op == "rot180":
            self.settings.display.rotation_deg = (self.settings.display.rotation_deg + 180) % 360
        elif op == "fliph":
            self.settings.display.flip_h = not self.settings.display.flip_h
        elif op == "flipv":
            self.settings.display.flip_v = not self.settings.display.flip_v

        self.pipeline.transform_cached_orientation(op)
        self.anchor_sensor_pt = transform_point_screen(self.anchor_sensor_pt, cur_w, cur_h, op)
        self.roi_sensor_rect = transform_rect_screen(self.roi_sensor_rect, cur_w, cur_h, op)
        self.roi_drag_start = None
        self.roi_drag_cur = None

        return ActionResult(
            rerender=True,
            update_trackers_on_recompute=self.is_cached_display_mode(),
            update_window_constraints=is_90,
            recenter_window=is_90,
        )

    def take_snapshot(self) -> ActionResult:
        if self.pipeline.last_processed_temp is None or self.last_display_img is None:
            return ActionResult()

        clean = self.last_clean_img if self.clean_snap else None
        sr_mat = self.pipeline.last_sr_temp if self.settings.enhancement.mfsr_enabled else None
        meta = None
        if self.export_meta:
            meta = build_snapshot_metadata(
                settings=self.settings,
                gain_label=self.hw_bridge.gain_label(),
                user_nuc_active=bool(self.pipeline.user_nuc.enabled and self.pipeline.user_nuc.has_map),
                mfsr_frames=self.pipeline.super_res.frame_count,
                scale_min_int=self.pipeline.scale_bounds.t_min_int,
                scale_max_int=self.pipeline.scale_bounds.t_max_int,
                scale_locked=self.pipeline.scale_bounds.locked,
                metrics=self.last_metrics,
                anchor_sensor_pt=self.anchor_sensor_pt,
                roi_sensor_rect=self.roi_sensor_rect,
            )

        ok, snap_res = save_snapshot(
            self.save_dir,
            self.pipeline.last_processed_temp,
            self.last_display_img,
            clean_image=clean,
            sr_matrix=sr_mat,
            export_csv=self.export_csv,
            metadata=meta,
        )
        if ok:
            self.last_snap_str = snap_res
            return ActionResult(rerender=self.is_cached_display_mode())
        return self._finish_mutation(alert_msg=f"SNAPSHOT {snap_res}", alert_duration=3.0)

    def start_recording(self) -> ActionResult:
        if self.recorder.recording or self.last_display_img is None:
            return ActionResult()
        ok, err = self.recorder.start(
            self.save_dir,
            self.last_display_img,
            paused=self.paused,
            camera_online=self.camera_online,
        )
        if ok:
            return ActionResult(update_window_constraints=True, rerender=self.is_cached_display_mode())
        return self._finish_mutation(alert_msg=err, alert_duration=3.0)

    def stop_recording(self) -> ActionResult:
        if not self.recorder.recording:
            return ActionResult()
        self.recorder.stop()
        return ActionResult(update_window_constraints=True, rerender=self.is_cached_display_mode())

    # ------------------------------------------------------------------
    # Unified action dispatcher for keymap / UI actions
    # ------------------------------------------------------------------
    def handle_action(self, action: str, *, shift: bool = False, fullscreen: bool = False) -> ActionResult:
        d = self.settings.display
        r = self.settings.radiometry
        e = self.settings.enhancement
        a = self.settings.analysis

        if action == "QUIT":
            if fullscreen:
                return ActionResult(toggle_fullscreen=True)
            return ActionResult(request_close=True)
        if action == "FULLSCREEN":
            return ActionResult(toggle_fullscreen=True)
        if action == "PAUSE":
            return self.set_paused(not self.paused)
        if action == "ROTATE_CCW":
            return self.apply_screen_orientation_op("rot270")
        if action == "ROTATE_CW":
            return self.apply_screen_orientation_op("rot90")
        if action == "ROTATE_180":
            return self.apply_screen_orientation_op("rot180")
        if action == "FLIP_H":
            return self.apply_screen_orientation_op("fliph")
        if action == "FLIP_V":
            return self.apply_screen_orientation_op("flipv")
        if action == "BLUR_UP":
            return self.set_visual_adjustments(blur_level=d.blur_level + 0.5)
        if action == "BLUR_DOWN":
            return self.set_visual_adjustments(blur_level=d.blur_level - 0.5)
        if action == "TOGGLE_MARKERS":
            return self.set_markers_enabled(not a.markers_enabled)
        if action == "CONTRAST_UP":
            return self.set_visual_adjustments(contrast=d.contrast + 0.1)
        if action == "CONTRAST_DOWN":
            return self.set_visual_adjustments(contrast=d.contrast - 0.1)
        if action == "GAMMA_UP":
            return self.set_visual_adjustments(gamma=d.gamma + 0.1)
        if action == "GAMMA_DOWN":
            return self.set_visual_adjustments(gamma=d.gamma - 0.1)
        if action == "TEMPNR_UP":
            return self.step_temp_frames(+1)
        if action == "TEMPNR_DOWN":
            return self.step_temp_frames(-1)
        if action == "EMISS_UP":
            return self.step_emissivity(+0.01)
        if action == "EMISS_DOWN":
            return self.step_emissivity(-0.01)
        if action == "TREFL_UP":
            return self.step_t_refl(+1.0)
        if action == "TREFL_DOWN":
            return self.step_t_refl(-1.0)
        if action == "CAL_UP":
            return self.adjust_calibration(0.1 if shift else 0.5)
        if action == "CAL_DOWN":
            return self.adjust_calibration(-(0.1 if shift else 0.5))
        if action == "LOCK_LEFT":
            return self.adjust_locked_scale(widen_c=-1) if shift else self.adjust_locked_scale(shift_c=-1)
        if action == "LOCK_RIGHT":
            return self.adjust_locked_scale(widen_c=+1) if shift else self.adjust_locked_scale(shift_c=+1)
        if action == "TOGGLE_UNITS":
            return self.set_use_kelvin(not r.use_kelvin)
        if action == "TOGGLE_GAIN":
            return self.toggle_gain()
        if action == "NUC_ACTION":
            if shift or not self.pipeline.user_nuc.has_map:
                return self.start_nuc_capture()
            return self.set_nuc_enabled(not self.pipeline.user_nuc.enabled)
        if action == "DESTRIPE":
            return self.set_destripe_enabled(not self.settings.denoise.destripe_enabled)
        if action == "DDE_MODE":
            return self.cycle_dde_mode()
        if action == "DDE_UP":
            return self.set_dde_strength(e.dde_strength + 0.25, auto_enable=True)
        if action == "DDE_DOWN":
            return self.set_dde_strength(e.dde_strength - 0.25, auto_enable=False)
        if action == "DECONV_STEP":
            return self.cycle_deconv_strength()
        if action == "MFSR_TOGGLE":
            return self.set_mfsr_enabled(not e.mfsr_enabled)
        if action == "ISO_MODE":
            return self.cycle_iso_mode()
        if action == "ISO_UP":
            self._ensure_iso_temp_initialized()
            return self.set_isotherm(temp_c=(a.iso_temp or 30.0) + 0.5)
        if action == "ISO_DOWN":
            self._ensure_iso_temp_initialized()
            return self.set_isotherm(temp_c=(a.iso_temp or 30.0) - 0.5)
        if action == "ISO_BAND_UP":
            return self.set_isotherm(band_c=a.iso_band + 0.2, announce_band=True)
        if action == "ISO_BAND_DOWN":
            return self.set_isotherm(band_c=a.iso_band - 0.2, announce_band=True)
        if action == "ISO_ALARM":
            return self.set_isotherm(alarm_enabled=not a.iso_alarm_enabled)
        if action == "BILATERAL":
            return self.set_bilateral_enabled(not self.settings.denoise.bilateral_enabled)
        if action == "SCALE_LOCK":
            return self.set_scale_locked(not self.pipeline.scale_bounds.locked)
        if action == "FULL_VIEW":
            return self.set_full_view(not self.settings.ui.hud_enabled)
        if action == "RESET_MEAS":
            return self.clear_measurements()
        if action == "RESET_DISPLAY":
            return self.reset_visual_adjustments()
        if action == "COLORMAP":
            return self.set_visual_adjustments(colormap_idx=d.colormap_idx + 1)
        if action == "SNAPSHOT":
            return self.take_snapshot()
        if action == "REC_START":
            return self.start_recording()
        if action == "REC_STOP":
            return self.stop_recording()

        return ActionResult(handled=False)