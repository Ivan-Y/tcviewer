"""Bottom telemetry/status bar renderer."""

import cv2
import numpy as np

from tc001.core.units import format_delta_01, format_temp_01, unit_symbol


def compute_status_bar_height() -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (_, lh), lbase = cv2.getTextSize("AVG:000.0K", font, 0.42, 1)
    return max(26, lh + lbase + 12)


STATUS_BAR_H = compute_status_bar_height()


def render_status_bar(
    width: int,
    avg_temp: float,
    min_temp: float,
    max_temp: float,
    center_temp: float,
    cursor_temp,
    point_a_temp,
    delta_temp,
    use_kelvin: bool = False,
    iso_mode: str = "off",
    iso_temp: float = None,
    iso_band: float = 1.0,
    iso_pct: float = 0.0,
    profile_enabled: bool = True,
    profile_stats=None,
    roi_stats=None,
    ffc_active: bool = False,
    paused: bool = False,
    alarm_tripped: bool = False,
    alert_text: str = None,
    recording: bool = False,
    record_elapsed: str = "00:00:00",
    show_rec_badge: bool = False,
) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.42
    thickness = 1
    u = unit_symbol(use_kelvin)

    avg_str = f"AVG:{format_temp_01(avg_temp, use_kelvin)}{u}"
    min_str = f"MIN:{format_temp_01(min_temp, use_kelvin)}{u}"
    max_str = f"MAX:{format_temp_01(max_temp, use_kelvin)}{u}"
    ctr_str = f"CTR:{format_temp_01(center_temp, use_kelvin)}{u}"
    cur_str = f"CUR:{format_temp_01(cursor_temp, use_kelvin)}{u}" if cursor_temp is not None else "CUR:N/A"
    pt_a_str = f"A:{format_temp_01(point_a_temp, use_kelvin)}{u}" if point_a_temp is not None else "A:N/A"
    if delta_temp is not None:
        dlt_str = f"dT:{format_delta_01(delta_temp, signed=True)}{u}"
    else:
        dlt_str = "dT:N/A"

    if profile_stats is not None:
        p_min, p_avg, p_max = profile_stats
        prf_str = (
            f"A->P:{format_temp_01(p_min, use_kelvin)}/"
            f"{format_temp_01(p_avg, use_kelvin)}/"
            f"{format_temp_01(p_max, use_kelvin)}{u}"
        )
        prf_col = (0, 235, 255)
    else:
        prf_str = "A->P:N/A"
        prf_col = (170, 170, 170)

    if roi_stats is not None:
        r_min, r_avg, r_max = roi_stats
        roi_str = (
            f"ROI:{format_temp_01(r_min, use_kelvin)}/"
            f"{format_temp_01(r_avg, use_kelvin)}/"
            f"{format_temp_01(r_max, use_kelvin)}{u}"
        )
        roi_col = (255, 210, 120)
    else:
        roi_str = "ROI:N/A"
        roi_col = (170, 170, 170)

    left_items = [
        (avg_str, (230, 238, 250)),
        (min_str, (120, 200, 255)),
        (max_str, (90, 120, 255)),
        (ctr_str, (0, 255, 255)),
        (cur_str, (120, 255, 120)),
    ]
    if iso_mode != "off" and iso_temp is not None:
        iso_disp_str = format_temp_01(iso_temp, use_kelvin)
        iso_band_str = format_delta_01(iso_band, signed=False)
        if iso_mode == "above":
            iso_str = f"ISO>={iso_disp_str}{u}({iso_pct:.1f}%)"
        else:
            iso_str = f"ISO:{iso_disp_str}+-{iso_band_str}{u}({iso_pct:.1f}%)"
        left_items.append((iso_str, (60, 90, 255) if alarm_tripped else (120, 255, 140)))

    if ffc_active:
        left_items = [("FFC", (0, 200, 255))] + left_items
    if paused:
        left_items = [("PAUSED", (0, 220, 255))] + left_items
    if recording and show_rec_badge:
        left_items = [(f"REC {record_elapsed}", (60, 80, 255))] + left_items
    if alarm_tripped:
        left_items = [("ALARM!", (50, 50, 255))] + left_items
    if alert_text:
        left_items = [(alert_text, (80, 80, 255))] + left_items

    right_specs = [
        (pt_a_str, (0, 220, 255) if point_a_temp is not None else (170, 170, 170), point_a_temp is not None),
        (dlt_str, (180, 255, 180) if delta_temp is not None else (170, 170, 170), delta_temp is not None),
    ]
    if profile_enabled:
        right_specs.append((prf_str, prf_col, profile_stats is not None))
    right_specs.append((roi_str, roi_col, roi_stats is not None))

    (_, lh), lbase = cv2.getTextSize("AVG:000.0K", font, f_scale, thickness)
    bar_h = STATUS_BAR_H
    bar = np.zeros((bar_h, int(width), 3), dtype=np.uint8)
    bar[:, :] = (28, 14, 16) if alarm_tripped else (14, 14, 16)
    border_col = (50, 50, 240) if alarm_tripped else (55, 55, 62)
    cv2.line(bar, (0, 0), (int(width) - 1, 0), border_col, 2 if alarm_tripped else 1)

    pad_x = 10
    gap = 10 if width < 960 else 14
    y_baseline = int((bar_h + lh - lbase) // 2) + 1

    def measure_text_w(txt: str) -> int:
        return int(cv2.getTextSize(txt, font, f_scale, thickness)[0][0])

    left_widths = [measure_text_w(txt) for txt, _ in left_items]
    right_widths = [measure_text_w(txt) for txt, _, _ in right_specs]
    total_left_w = sum(left_widths) + gap * max(0, len(left_items) - 1)
    total_all_right_w = sum(right_widths) + gap * max(0, len(right_specs) - 1)

    if pad_x * 2 + total_left_w + gap + total_all_right_w <= int(width):
        selected_right = [(txt, col) for txt, col, _ in right_specs]
    else:
        selected_right = [(txt, col) for txt, col, is_active in right_specs if is_active]

    first_w = min(int(width) - 2 * pad_x, left_widths[0])
    min_right_x = pad_x + first_w + gap

    placed_right = []
    rx_cursor = int(width) - pad_x
    for txt, col in reversed(selected_right):
        tw = measure_text_w(txt)
        x_start = rx_cursor - tw
        if x_start < min_right_x:
            break
        placed_right.append((x_start, txt, col))
        rx_cursor = x_start - gap

    left_limit_x = (placed_right[-1][0] - gap) if placed_right else (int(width) - pad_x)

    x_cursor = pad_x
    for idx, ((txt, col), tw) in enumerate(zip(left_items, left_widths)):
        if x_cursor + tw > left_limit_x:
            if idx == 0 and alert_text:
                cv2.putText(bar, txt, (x_cursor, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)
            break
        cv2.putText(bar, txt, (x_cursor, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)
        x_cursor += tw + gap

    if len(selected_right) < len(right_specs):
        min_extra_x = max(x_cursor, pad_x)
        extra_rx = (placed_right[-1][0] - gap) if placed_right else (int(width) - pad_x)
        for txt, col, is_active in reversed(right_specs):
            if is_active:
                continue
            tw = measure_text_w(txt)
            x_start = extra_rx - tw
            if x_start < min_extra_x:
                break
            placed_right.append((x_start, txt, col))
            extra_rx = x_start - gap

    for x_start, txt, col in placed_right:
        cv2.putText(bar, txt, (x_start, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)

    return bar