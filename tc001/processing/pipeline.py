"""Qt-free thermal processing and metrology pipeline."""

from dataclasses import dataclass
from typing import Optional
import numpy as np

from tc001.core.constants import SENSOR_H
from tc001.core.geometry import apply_orientation, transform_matrix_screen
from tc001.core.state import FrameMetrics, ViewerSettings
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

from .colormap import render_thermal_visual
from .enhancement import AdaptiveStatToneMapper, WienerDeconvCache, apply_bilateral_3x3_temp
from .nuc_destripe import UserNucCalibrator, apply_wavelet_fft_destripe
from .radiometry import apply_emissivity_correction, parse_raw_temp_frame
from .super_res import SuperResAccumulator
from .temporal import TemporalTempFilter


@dataclass
class ProcessedFrame:
    temp_matrix: np.ndarray
    heatmap_bgr: np.ndarray
    cmap_name: str
    metrics: FrameMetrics
    stat_lut: Optional[np.ndarray]
    ffc_active: bool
    stream_frozen: bool


class ThermalPipeline:
    """
    Stateful thermal DSP + metrology pipeline completely decoupled from Qt widgets.
    Maintains radiometric and visualization branches separately.
    """

    def __init__(
        self,
        settings: ViewerSettings,
        *,
        nuc_path: Optional[str] = None,
        track_window: int = 8,
    ):
        self.user_nuc = UserNucCalibrator(nuc_path=nuc_path, enabled=settings.radiometry.nuc_enabled)
        self.super_res = SuperResAccumulator()
        self.wiener_deconv = WienerDeconvCache()
        self.stat_mapper = AdaptiveStatToneMapper()

        self.max_tracker = ExtremumTracker(window_size=track_window, hysteresis=0.4, jump_thresh=20.0)
        self.min_tracker = ExtremumTracker(window_size=track_window, hysteresis=0.4, jump_thresh=20.0)
        self.scale_bounds = ScaleBoundsController(confirm_frames=25, fast_confirm_frames=4, fast_jump_c=5)
        self.temp_filter = TemporalTempFilter(
            num_frames=settings.denoise.temp_frames,
            alpha_fast=0.85,
            delta_thresh=2.0,
        )

        self._prev_thdata: Optional[np.ndarray] = None
        self.frozen_frame_count: int = 0
        self.auto_threshold: Optional[float] = None
        self._last_max_state = None
        self._last_min_state = None

        self.last_raw_sensor_temp: Optional[np.ndarray] = None
        self.last_raw_oriented_temp: Optional[np.ndarray] = None
        self.last_pretemp_oriented_temp: Optional[np.ndarray] = None
        self.last_processed_temp: Optional[np.ndarray] = None
        self.last_sr_temp: Optional[np.ndarray] = None

    @property
    def ffc_active(self) -> bool:
        return 2 <= self.frozen_frame_count <= 60

    @property
    def stream_frozen(self) -> bool:
        return self.frozen_frame_count > 60

    def reset_for_radiometry_change(self, reset_scale: bool = True) -> None:
        self.temp_filter.reset()
        self.super_res.reset()
        self.stat_mapper.reset()
        self.max_tracker.reset()
        self.min_tracker.reset()
        if reset_scale:
            self.scale_bounds.reset()
        self._last_max_state = None
        self._last_min_state = None

    def reset_for_destripe_change(self) -> None:
        self.temp_filter.reset()
        self.super_res.reset()
        self.stat_mapper.reset()

    def shift_calibration(self, delta_c: float) -> None:
        self.temp_filter.shift_state(delta_c)
        self.super_res.reset()
        self.stat_mapper.reset()
        self.max_tracker.reset()
        self.min_tracker.reset()
        self.scale_bounds.reset()
        self._last_max_state = None
        self._last_min_state = None

    def transform_cached_orientation(self, op: str) -> None:
        self.last_raw_oriented_temp = transform_matrix_screen(self.last_raw_oriented_temp, op)
        self.last_pretemp_oriented_temp = transform_matrix_screen(self.last_pretemp_oriented_temp, op)
        self.temp_filter.state = transform_matrix_screen(self.temp_filter.state, op)
        self.last_processed_temp = transform_matrix_screen(self.last_processed_temp, op)
        self.last_sr_temp = transform_matrix_screen(self.last_sr_temp, op)
        self.super_res.reset()

        self.max_tracker.reset()
        self.min_tracker.reset()
        self._last_max_state = None
        self._last_min_state = None

    def prepare_pretemporal_oriented_frame(
        self,
        raw_sensor_temp: np.ndarray,
        settings: ViewerSettings,
    ) -> np.ndarray:
        clean_sensor = self.user_nuc.apply(raw_sensor_temp)
        if settings.denoise.destripe_enabled:
            clean_sensor = apply_wavelet_fft_destripe(clean_sensor)
        oriented = apply_orientation(
            clean_sensor,
            settings.display.rotation_deg,
            settings.display.flip_h,
            settings.display.flip_v,
        )
        self.last_raw_oriented_temp = oriented
        emiss_temp = apply_emissivity_correction(
            oriented,
            settings.radiometry.emissivity,
            settings.radiometry.t_refl,
        )
        if abs(settings.radiometry.cal_offset) > 1e-6:
            emiss_temp = emiss_temp + np.float32(settings.radiometry.cal_offset)
        self.last_pretemp_oriented_temp = emiss_temp
        return emiss_temp

    def process_raw_sensor_frame(
        self,
        raw_sensor_temp: np.ndarray,
        settings: ViewerSettings,
        update_temporal: bool,
    ) -> np.ndarray:
        pretemp = self.prepare_pretemporal_oriented_frame(raw_sensor_temp, settings)
        raw_noise = estimate_noise_sigma(pretemp)

        if update_temporal:
            metrology_temp = self.temp_filter.update(pretemp, noise_sigma=raw_noise)
        else:
            metrology_temp = pretemp

        if settings.enhancement.mfsr_enabled:
            if update_temporal:
                self.last_sr_temp = self.super_res.update(pretemp, noise_sigma=raw_noise)
            elif self.last_sr_temp is None or self.last_sr_temp.shape != (pretemp.shape[0] * 2, pretemp.shape[1] * 2):
                self.last_sr_temp = self.super_res.update(pretemp, noise_sigma=raw_noise)
        else:
            self.last_sr_temp = None

        return metrology_temp

    def ingest_raw_yuyv_frame(self, frame: np.ndarray, settings: ViewerSettings) -> bool:
        """
        Ingests one raw 256x384x2 YUYV frame, handles freeze/FFC detection and NUC capture.
        Returns True if a 1-point NUC capture just completed on this frame.
        """
        thdata = frame[SENSOR_H:]
        if self._prev_thdata is not None and np.array_equal(thdata, self._prev_thdata):
            self.frozen_frame_count += 1
        else:
            self.frozen_frame_count = 0
            self._prev_thdata = thdata.copy()

        if (self.ffc_active or self.stream_frozen) and self.last_processed_temp is not None:
            return False

        raw_sensor_temp = parse_raw_temp_frame(thdata)
        self.last_raw_sensor_temp = raw_sensor_temp

        nuc_calibrated = False
        if self.user_nuc.capturing:
            if self.user_nuc.feed_raw_frame(raw_sensor_temp):
                self.reset_for_radiometry_change(reset_scale=True)
                nuc_calibrated = True

        self.last_processed_temp = self.process_raw_sensor_frame(
            raw_sensor_temp,
            settings,
            update_temporal=True,
        )
        return nuc_calibrated

    def recompute_cached(self, settings: ViewerSettings) -> bool:
        if self.last_raw_sensor_temp is None:
            return False
        self.super_res.reset()
        self.last_processed_temp = self.process_raw_sensor_frame(
            self.last_raw_sensor_temp,
            settings,
            update_temporal=False,
        )
        return True

    def refresh_mfsr_from_cached(self, enabled: bool) -> None:
        self.super_res.reset()
        if enabled and self.last_pretemp_oriented_temp is not None:
            rn = estimate_noise_sigma(self.last_pretemp_oriented_temp)
            self.last_sr_temp = self.super_res.update(self.last_pretemp_oriented_temp, noise_sigma=rn)
        else:
            self.last_sr_temp = None

    def evaluate_and_render(
        self,
        settings: ViewerSettings,
        *,
        out_w: int,
        out_h: int,
        update_trackers: bool,
        ffc_active: bool,
        stream_frozen: bool,
        hover_hm_pos=None,
        anchor_sensor_pt=None,
        roi_sensor_rect=None,
        apply_isotherm_fn=None,
    ) -> Optional[ProcessedFrame]:
        temp_frame = self.last_processed_temp
        if temp_frame is None:
            return None

        cur_h, cur_w = temp_frame.shape[:2]
        if (
            (not update_trackers or ffc_active or stream_frozen)
            and self.auto_threshold is not None
            and self.scale_bounds.t_min_int is not None
        ):
            center_temp = float(temp_frame[cur_h // 2, cur_w // 2])
            avg_temp = float(np.mean(temp_frame, dtype=np.float64))
            _, _, frame_min_c, _, _, frame_max_c = locate_frame_extrema(temp_frame)
            max_state = self._last_max_state
            min_state = self._last_min_state
            auto_thr = self.auto_threshold
            scale_min_int = self.scale_bounds.t_min_int
            scale_max_int = self.scale_bounds.t_max_int
        else:
            center_temp, avg_temp, max_state, min_state, frame_max_c, frame_min_c, auto_thr = extract_metrics(
                temp_frame,
                self.max_tracker,
                self.min_tracker,
                smoothed_auto_thr=self.auto_threshold,
            )
            self.auto_threshold = auto_thr
            self._last_max_state = max_state
            self._last_min_state = min_state
            scale_min_int, scale_max_int = self.scale_bounds.update(
                max_state,
                min_state,
                frame_max_c=frame_max_c,
                frame_min_c=frame_min_c,
            )

        if settings.analysis.iso_mode != "off" and settings.analysis.iso_temp is None:
            settings.analysis.iso_temp = round((avg_temp + 2.0) * 2.0) / 2.0

        anchor_temp, probe_temp, delta_temp = compute_point_measurements(
            temp_frame,
            anchor_sensor_pt=anchor_sensor_pt,
            hover_heatmap_pos=hover_hm_pos,
            out_w=out_w,
            out_h=out_h,
        )
        roi_stats = compute_roi_measurements(temp_frame, roi_sensor_rect)

        profile_res = None
        profile_stats = None
        if settings.analysis.profile_enabled:
            profile_res = sample_line_profile(
                temp_frame,
                anchor_sensor_pt=anchor_sensor_pt,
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

        if (
            settings.enhancement.mfsr_enabled
            and self.last_sr_temp is not None
            and self.last_sr_temp.shape == (cur_h * 2, cur_w * 2)
        ):
            vis_temp = self.last_sr_temp
            hr_factor = 2.0
        else:
            vis_temp = temp_frame
            hr_factor = 1.0

        eff_noise = estimate_noise_sigma(temp_frame)

        if settings.denoise.bilateral_enabled:
            vis_temp = apply_bilateral_3x3_temp(vis_temp, sigma_temp=settings.denoise.bilateral_temp_sigma)

        if settings.enhancement.deconv_strength > 1e-4:
            vis_temp = self.wiener_deconv.apply(
                vis_temp,
                strength=settings.enhancement.deconv_strength,
                noise_sigma=eff_noise,
                hr_factor=hr_factor,
            )

        heatmap, cmap_name = render_thermal_visual(
            vis_temp,
            t_min_int=scale_min_int,
            t_max_int=scale_max_int,
            contrast=settings.display.contrast,
            gamma=settings.display.gamma,
            out_w=out_w,
            out_h=out_h,
            blur_level=settings.display.blur_level,
            colormap_idx=settings.display.colormap_idx,
            dde_mode=settings.enhancement.dde_mode,
            dde_strength=settings.enhancement.dde_strength,
            noise_sigma=eff_noise,
            hr_factor=hr_factor,
            deconv_active=(settings.enhancement.deconv_strength > 1e-4),
            stat_mapper=self.stat_mapper,
            update_stat_lut=update_trackers,
        )

        active_stat_lut = (
            self.stat_mapper.get_lut_for_domain(scale_min_int, scale_max_int)
            if settings.enhancement.dde_mode == "dde_stat"
            else None
        )

        iso_pct = 0.0
        if apply_isotherm_fn is not None:
            heatmap, iso_pct = apply_isotherm_fn(
                heatmap,
                temp_frame,
                iso_mode=settings.analysis.iso_mode,
                iso_temp=settings.analysis.iso_temp,
                iso_band=settings.analysis.iso_band,
            )

        alarm_tripped = bool(
            settings.analysis.iso_alarm_enabled
            and settings.analysis.iso_mode == "above"
            and iso_pct > 0.0
        )

        disp_min = float(min_state[2]) if min_state is not None else float(frame_min_c)
        disp_max = float(max_state[2]) if max_state is not None else float(frame_max_c)

        metrics = FrameMetrics(
            avg_c=avg_temp,
            frame_min_c=frame_min_c,
            frame_max_c=frame_max_c,
            center_c=center_temp,
            disp_min_c=disp_min,
            disp_max_c=disp_max,
            auto_thr=auto_thr,
            max_state=max_state,
            min_state=min_state,
            scale_min_int=scale_min_int,
            scale_max_int=scale_max_int,
            anchor_temp_c=anchor_temp,
            probe_temp_c=probe_temp,
            delta_temp_c=delta_temp,
            profile_res=profile_res,
            profile_stats=profile_stats,
            roi_stats=roi_stats,
            iso_pct=iso_pct,
            alarm_tripped=alarm_tripped,
        )

        return ProcessedFrame(
            temp_matrix=temp_frame,
            heatmap_bgr=heatmap,
            cmap_name=cmap_name,
            metrics=metrics,
            stat_lut=active_stat_lut,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
        )