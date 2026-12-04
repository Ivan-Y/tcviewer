"""Heatmap overlays: isotherm highlighting, measurement annotations, A->P line profile, and labels."""

import cv2
import numpy as np

from tc001.core.state import FrameMetrics
from tc001.core.units import format_delta_01, format_temp_01, unit_symbol


def apply_isotherm_overlay(
    heatmap: np.ndarray,
    temp_frame: np.ndarray,
    iso_mode: str,
    iso_temp: float,
    iso_band: float,
):
    if iso_mode == "off" or iso_temp is None:
        return heatmap, 0.0

    out_h, out_w = heatmap.shape[:2]
    temp_vis = cv2.resize(temp_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    if iso_mode == "above":
        mask = temp_vis >= float(iso_temp)
        sensor_mask = temp_frame >= float(iso_temp)
    else:
        lo = float(iso_temp) - float(iso_band)
        hi = float(iso_temp) + float(iso_band)
        mask = (temp_vis >= lo) & (temp_vis <= hi)
        sensor_mask = (temp_frame >= lo) & (temp_frame <= hi)

    coverage_pct = 100.0 * float(np.count_nonzero(sensor_mask)) / float(sensor_mask.size)
    if not np.any(mask):
        return heatmap, coverage_pct

    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    edge = (mask_u8 > 0) & (eroded == 0)

    fill_color = np.array([70.0, 235.0, 90.0], dtype=np.float32)
    masked_px = heatmap[mask].astype(np.float32)
    heatmap[mask] = np.clip(masked_px * 0.58 + fill_color * 0.42, 0, 255).astype(np.uint8)
    heatmap[edge] = (150, 255, 170)
    return heatmap, coverage_pct


def draw_line_profile_overlay(
    heatmap: np.ndarray,
    profile_result,
    sensor_w: int,
    sensor_h: int,
    use_kelvin: bool,
    hover_hm_pos,
):
    if profile_result is None:
        return
    profile_vals_c, min_info, min_idx, max_info, max_idx = profile_result
    if profile_vals_c is None or profile_vals_c.size < 2:
        return

    out_h, out_w = heatmap.shape[:2]

    min_sx, min_sy, _ = min_info
    mn_px = int(round((min_sx + 0.5) * float(out_w) / float(sensor_w)))
    mn_py = int(round((min_sy + 0.5) * float(out_h) / float(sensor_h)))
    cv2.circle(heatmap, (mn_px, mn_py), 4, (0, 0, 0), 2)
    cv2.circle(heatmap, (mn_px, mn_py), 3, (255, 160, 40), -1)

    max_sx, max_sy, _ = max_info
    mx_px = int(round((max_sx + 0.5) * float(out_w) / float(sensor_w)))
    mx_py = int(round((max_sy + 0.5) * float(out_h) / float(sensor_h)))
    cv2.circle(heatmap, (mx_px, mx_py), 4, (0, 0, 0), 2)
    cv2.circle(heatmap, (mx_px, mx_py), 3, (0, 120, 255), -1)

    box_w = min(260, max(180, out_w // 3))
    box_h = min(96, max(68, out_h // 4))
    margin = 10

    x0 = out_w - box_w - margin
    y0 = out_h - box_h - margin
    if hover_hm_pos is not None:
        hx, hy = hover_hm_pos
        if hx > (x0 - 24) and hy > (y0 - 24):
            x0 = margin

    x1 = x0 + box_w
    y1 = y0 + box_h

    roi = heatmap[y0:y1, x0:x1].astype(np.float32)
    bg = np.full_like(roi, (14.0, 14.0, 18.0))
    heatmap[y0:y1, x0:x1] = np.clip(roi * 0.25 + bg * 0.75, 0, 255).astype(np.uint8)
    cv2.rectangle(heatmap, (x0, y0), (x1 - 1, y1 - 1), (85, 92, 106), 1)

    u = unit_symbol(use_kelvin)
    p_min = float(np.min(profile_vals_c))
    p_avg = float(np.mean(profile_vals_c, dtype=np.float64))
    p_max = float(np.max(profile_vals_c))

    hdr = (
        f"A->P {format_temp_01(p_min, use_kelvin)}/"
        f"{format_temp_01(p_avg, use_kelvin)}/"
        f"{format_temp_01(p_max, use_kelvin)}{u}"
    )
    cv2.putText(heatmap, hdr, (x0 + 8, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 230, 255), 1, cv2.LINE_AA)

    gx0 = x0 + 10
    gx1 = x1 - 10
    gy0 = y0 + 22
    gy1 = y1 - 14
    gh = max(10, gy1 - gy0)

    mid_y = (gy0 + gy1) // 2
    cv2.line(heatmap, (gx0, mid_y), (gx1, mid_y), (45, 50, 60), 1)
    cv2.rectangle(heatmap, (gx0, gy0), (gx1, gy1), (50, 54, 64), 1)

    span = max(0.5, p_max - p_min)
    n = len(profile_vals_c)
    xs = np.linspace(gx0, gx1, n)
    ys = gy1 - ((profile_vals_c - p_min) / span) * gh
    pts = np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(heatmap, [pts], False, (0, 235, 255), 1, cv2.LINE_AA)

    mn_gx = int(round(xs[min_idx]))
    mn_gy = int(round(ys[min_idx]))
    cv2.circle(heatmap, (mn_gx, mn_gy), 3, (255, 160, 40), -1)

    pk_gx = int(round(xs[max_idx]))
    pk_gy = int(round(ys[max_idx]))
    cv2.circle(heatmap, (pk_gx, pk_gy), 3, (0, 120, 255), -1)

    cv2.putText(heatmap, "A", (gx0, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(heatmap, "P", (gx1 - 8, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 255, 120), 1, cv2.LINE_AA)


def draw_outlined_text(img: np.ndarray, text: str, pos, scale_font: float, fg_color, thickness: int = 1):
    x, y = int(round(pos[0])), int(round(pos[1]))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, fg_color, thickness, cv2.LINE_AA)


def draw_label_near_point(
    img: np.ndarray,
    text: str,
    px: int,
    py: int,
    out_w: int,
    out_h: int,
    scale_font: float,
    fg_color,
    dx: int = 12,
    dy: int = -10,
):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale_font, 1)
    if px + dx + tw < out_w - 4:
        tx = px + dx
    else:
        tx = max(4, px - abs(dx) - tw)

    if dy < 0:
        ty = py + dy if (py + dy - th) > 4 else min(out_h - base - 4, py + abs(dy) + th)
    else:
        ty = py + dy + th if (py + dy + th + base) < out_h - 4 else max(th + 4, py - abs(dy))

    draw_outlined_text(img, text, (tx, ty), scale_font, fg_color, 1)


def draw_measurement_overlays(
    heatmap: np.ndarray,
    *,
    metrics: FrameMetrics,
    cur_w: int,
    cur_h: int,
    use_kelvin: bool,
    markers_enabled: bool,
    anchor_sensor_pt=None,
    active_roi_rect=None,
    roi_dragging: bool = False,
    hover_hm_pos=None,
    ffc_active: bool = False,
    paused: bool = False,
) -> None:
    """Draws center crosshair, extrema markers, ROI box, Anchor A, Probe P, line profile, and status badges."""
    out_h, out_w = heatmap.shape[:2]
    u = unit_symbol(use_kelvin)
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
    ctr_lbl = f"{format_temp_01(metrics.center_c, use_kelvin)} {u}"
    draw_label_near_point(heatmap, ctr_lbl, cx, cy, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=-12)

    if markers_enabled:
        if metrics.max_state is not None:
            scol, srow, smax_c = metrics.max_state
            mx, my = sensor_center_to_px(scol, srow)
            cv2.circle(heatmap, (mx, my), 6, (0, 0, 0), 2)
            cv2.circle(heatmap, (mx, my), 6, (0, 0, 255), -1)
            smax_lbl = f"{format_temp_01(smax_c, use_kelvin)} {u}"
            draw_label_near_point(heatmap, smax_lbl, mx, my, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=4)

        if metrics.min_state is not None:
            scol, srow, smin_c = metrics.min_state
            lx, ly = sensor_center_to_px(scol, srow)
            cv2.circle(heatmap, (lx, ly), 6, (0, 0, 0), 2)
            cv2.circle(heatmap, (lx, ly), 6, (255, 0, 0), -1)
            smin_lbl = f"{format_temp_01(smin_c, use_kelvin)} {u}"
            draw_label_near_point(heatmap, smin_lbl, lx, ly, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=4)

    if active_roi_rect is not None:
        rx0, ry0, rx1, ry1 = active_roi_rect
        px0 = int(round(rx0 * float(out_w) / float(cur_w)))
        py0 = int(round(ry0 * float(out_h) / float(cur_h)))
        px1 = max(px0 + 1, int(round(rx1 * float(out_w) / float(cur_w))) - 1)
        py1 = max(py0 + 1, int(round(ry1 * float(out_h) / float(cur_h))) - 1)
        cv2.rectangle(heatmap, (px0, py0), (px1, py1), (0, 0, 0), 3)
        cv2.rectangle(heatmap, (px0, py0), (px1, py1), (255, 210, 120), 1)
        if metrics.roi_stats is not None and not roi_dragging:
            r_min, r_avg, r_max = metrics.roi_stats
            roi_lbl = (
                f"ROI {format_temp_01(r_min, use_kelvin)}/"
                f"{format_temp_01(r_avg, use_kelvin)}/"
                f"{format_temp_01(r_max, use_kelvin)}{u}"
            )
            lbl_y = py0 - 8 if py0 > 24 else min(out_h - 6, py1 + 16)
            lbl_w = cv2.getTextSize(roi_lbl, cv2.FONT_HERSHEY_SIMPLEX, label_font * 0.85, 1)[0][0]
            lbl_x = min(px0, max(4, out_w - lbl_w - 6))
            draw_outlined_text(heatmap, roi_lbl, (lbl_x, lbl_y), label_font * 0.85, (255, 210, 120), 1)

    if anchor_sensor_pt is not None and metrics.anchor_temp_c is not None:
        asx, asy = anchor_sensor_pt
        ax, ay = sensor_center_to_px(asx, asy)
        cv2.circle(heatmap, (ax, ay), 7, (0, 0, 0), 2)
        cv2.circle(heatmap, (ax, ay), 5, (0, 220, 255), -1)
        a_lbl = f"A: {format_temp_01(metrics.anchor_temp_c, use_kelvin)} {u}"
        draw_label_near_point(heatmap, a_lbl, ax, ay, out_w, out_h, label_font * 0.92, (0, 220, 255), dx=12, dy=8)

    if hover_hm_pos is not None and metrics.probe_temp_c is not None:
        hx, hy = hover_hm_pos
        probe_label = f"P: {format_temp_01(metrics.probe_temp_c, use_kelvin)} {u}"
        if metrics.delta_temp_c is not None and anchor_sensor_pt is not None:
            probe_label = f"{probe_label} (dT {format_delta_01(metrics.delta_temp_c, signed=True)})"
            ax, ay = sensor_center_to_px(anchor_sensor_pt[0], anchor_sensor_pt[1])
            cv2.line(heatmap, (ax, ay), (hx, hy), (0, 220, 255), 1, cv2.LINE_AA)

        draw_label_near_point(
            heatmap, probe_label, hx, hy, out_w, out_h, label_font * 0.95, (120, 255, 120), dx=14, dy=-10
        )

    if metrics.profile_res is not None:
        draw_line_profile_overlay(heatmap, metrics.profile_res, cur_w, cur_h, use_kelvin, hover_hm_pos)

    if ffc_active:
        draw_outlined_text(heatmap, "FFC", (out_w - 46, 22), 0.52, (0, 200, 255), 1)
    elif paused:
        draw_outlined_text(heatmap, "PAUSED", (out_w - 78, 22), 0.52, (0, 220, 255), 1)