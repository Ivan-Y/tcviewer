"""Assembles HUD, annotated thermal heatmap, colorbar, and status bar into final display frame."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from tc001.core.state import RuntimeStatus, ViewerSettings
from tc001.processing.pipeline import ProcessedFrame

from .colorbar import ColorbarLutCache, render_colorbar_panel
from .hud import build_hud_sections, render_hud_panel
from .overlays import draw_measurement_overlays
from .status_bar import render_status_bar


@dataclass
class SceneComposition:
    display_img: np.ndarray
    clean_img: Optional[np.ndarray]
    hud_w: int
    heatmap_rect_xywh: Tuple[int, int, int, int]
    copy_hitboxes: dict


def compose_display_frame(
    frame_res: ProcessedFrame,
    settings: ViewerSettings,
    status: RuntimeStatus,
    *,
    hud_layout: dict,
    colorbar_cache: ColorbarLutCache,
    cur_w: int,
    cur_h: int,
    anchor_sensor_pt=None,
    active_roi_rect=None,
    roi_dragging: bool = False,
    hover_hm_pos=None,
    hovered_copy_key: Optional[str] = None,
    copied_flash_key: Optional[str] = None,
    capture_clean_img: bool = False,
) -> SceneComposition:
    heatmap = frame_res.heatmap_bgr
    out_h, out_w = heatmap.shape[:2]
    m = frame_res.metrics

    clean_img = heatmap.copy() if capture_clean_img else None

    draw_measurement_overlays(
        heatmap,
        metrics=m,
        cur_w=cur_w,
        cur_h=cur_h,
        use_kelvin=settings.radiometry.use_kelvin,
        markers_enabled=settings.analysis.markers_enabled,
        anchor_sensor_pt=anchor_sensor_pt,
        active_roi_rect=active_roi_rect,
        roi_dragging=roi_dragging,
        hover_hm_pos=hover_hm_pos,
        ffc_active=frame_res.ffc_active,
        paused=status.paused,
    )

    main_parts = []
    hud_w = 0
    copy_hitboxes = {}

    if settings.ui.hud_enabled:
        sections = build_hud_sections(
            settings,
            status,
            auto_thr=m.auto_thr,
            iso_pct=m.iso_pct,
            cmap_name=frame_res.cmap_name,
            visible_keys=settings.ui.hud_visible_keys,
        )
        hud_panel, copy_hitboxes = render_hud_panel(
            out_h,
            hud_layout,
            sections,
            hovered_copy_key=hovered_copy_key,
            copied_flash_key=copied_flash_key,
        )
        hud_w = int(hud_panel.shape[1])
        main_parts.append(hud_panel)

    main_parts.append(heatmap)

    if settings.ui.colorbar_enabled:
        bar_panel = render_colorbar_panel(
            out_h,
            colormap_idx=settings.display.colormap_idx,
            t_min_int=m.scale_min_int,
            t_max_int=m.scale_max_int,
            contrast=settings.display.contrast,
            gamma=settings.display.gamma,
            locked=status.scale_locked,
            use_kelvin=settings.radiometry.use_kelvin,
            anchor_temp=m.anchor_temp_c,
            probe_temp=m.probe_temp_c,
            iso_mode=settings.analysis.iso_mode,
            iso_temp=settings.analysis.iso_temp,
            iso_band=settings.analysis.iso_band,
            phe_active=(settings.enhancement.dde_mode == "dde_phe"),
            stat_active=(settings.enhancement.dde_mode == "dde_stat"),
            stat_lut=frame_res.stat_lut,
            lut_cache=colorbar_cache,
        )
        main_parts.append(bar_panel)

    if len(main_parts) > 1:
        target_h = max(p.shape[0] for p in main_parts)
        if any(p.shape[0] != target_h for p in main_parts):
            padded = []
            for p in main_parts:
                if p.shape[0] < target_h:
                    pad = np.full((target_h - p.shape[0], p.shape[1], 3), (16, 16, 18), dtype=np.uint8)
                    p = np.vstack([p, pad])
                padded.append(p)
            main_parts = padded
        main_scene = np.hstack(main_parts)
    else:
        main_scene = heatmap

    status_bar = render_status_bar(
        width=main_scene.shape[1],
        avg_temp=m.avg_c,
        min_temp=m.disp_min_c,
        max_temp=m.disp_max_c,
        center_temp=m.center_c,
        cursor_temp=m.probe_temp_c,
        point_a_temp=m.anchor_temp_c,
        delta_temp=m.delta_temp_c,
        use_kelvin=settings.radiometry.use_kelvin,
        iso_mode=settings.analysis.iso_mode,
        iso_temp=settings.analysis.iso_temp,
        iso_band=settings.analysis.iso_band,
        iso_pct=m.iso_pct,
        profile_enabled=settings.analysis.profile_enabled,
        profile_stats=m.profile_stats,
        roi_stats=m.roi_stats,
        ffc_active=frame_res.ffc_active,
        paused=status.paused,
        alarm_tripped=m.alarm_tripped,
        alert_text=status.alert_text,
        recording=status.recording,
        record_elapsed=status.record_elapsed,
        show_rec_badge=(status.recording and not settings.ui.hud_enabled),
    )

    display_img = np.vstack([main_scene, status_bar])
    return SceneComposition(
        display_img=display_img,
        clean_img=clean_img,
        hud_w=hud_w,
        heatmap_rect_xywh=(hud_w, 0, out_w, out_h),
        copy_hitboxes=copy_hitboxes,
    )