"""Radiometric measurements: noise estimation, extrema, spot A/P, line profile, ROI."""

import math
import cv2
import numpy as np

from .trackers import ExtremumTracker


def estimate_noise_sigma(temp_frame: np.ndarray) -> float:
    diffs = np.abs(temp_frame[:, 1::2] - temp_frame[:, :-1:2])
    if diffs.size == 0:
        return 0.04
    return max(0.005, float(np.median(diffs)) / 0.9539)


def compute_auto_threshold(temp_frame: np.ndarray, max_val_c: float, min_val_c: float) -> float:
    noise_sigma = estimate_noise_sigma(temp_frame)
    span = max(0.0, float(max_val_c) - float(min_val_c))
    thr = max(0.8, 4.0 * noise_sigma, min(4.0, 0.08 * span))
    return min(6.0, float(thr))


def locate_frame_extrema(temp_frame: np.ndarray):
    cur_h, cur_w = temp_frame.shape[:2]
    temp_locate = cv2.GaussianBlur(temp_frame, (3, 3), 0)

    min_idx = int(np.argmin(temp_locate))
    min_row, min_col = divmod(min_idx, cur_w)
    min_val_c = float(temp_frame[min_row, min_col])

    max_idx = int(np.argmax(temp_locate))
    max_row, max_col = divmod(max_idx, cur_w)
    max_val_c = float(temp_frame[max_row, max_col])

    return min_col, min_row, min_val_c, max_col, max_row, max_val_c


def extract_metrics(
    temp_frame: np.ndarray,
    max_tracker: ExtremumTracker,
    min_tracker: ExtremumTracker,
    smoothed_auto_thr: float = None,
):
    cur_h, cur_w = temp_frame.shape[:2]
    center_temp = float(temp_frame[cur_h // 2, cur_w // 2])
    avg_temp = float(np.mean(temp_frame, dtype=np.float64))

    min_col, min_row, min_val_c, max_col, max_row, max_val_c = locate_frame_extrema(temp_frame)

    raw_thr = compute_auto_threshold(temp_frame, max_val_c, min_val_c)
    if smoothed_auto_thr is None:
        auto_thr = raw_thr
    else:
        auto_thr = 0.85 * float(smoothed_auto_thr) + 0.15 * raw_thr

    max_state = max_tracker.update(max_col, max_row, max_val_c, avg_temp, auto_thr, mode="max")
    min_state = min_tracker.update(min_col, min_row, min_val_c, avg_temp, auto_thr, mode="min")

    return center_temp, avg_temp, max_state, min_state, max_val_c, min_val_c, auto_thr


def compute_point_measurements(
    temp_frame: np.ndarray,
    anchor_sensor_pt,
    hover_heatmap_pos,
    out_w: int,
    out_h: int,
):
    cur_h, cur_w = temp_frame.shape[:2]
    anchor_temp = None
    if anchor_sensor_pt is not None:
        asx = max(0, min(cur_w - 1, int(anchor_sensor_pt[0])))
        asy = max(0, min(cur_h - 1, int(anchor_sensor_pt[1])))
        anchor_temp = float(temp_frame[asy, asx])

    probe_temp = None
    delta_temp = None
    if hover_heatmap_pos is not None:
        hx, hy = hover_heatmap_pos
        if 0 <= hx < out_w and 0 <= hy < out_h:
            sx = max(0, min(cur_w - 1, int(hx) * cur_w // max(1, int(out_w))))
            sy = max(0, min(cur_h - 1, int(hy) * cur_h // max(1, int(out_h))))
            probe_temp = float(temp_frame[sy, sx])
            if anchor_temp is not None:
                delta_temp = probe_temp - anchor_temp

    return anchor_temp, probe_temp, delta_temp


def sample_line_profile(
    temp_frame: np.ndarray,
    anchor_sensor_pt,
    hover_heatmap_pos,
    out_w: int,
    out_h: int,
    num_samples: int = 128,
):
    if anchor_sensor_pt is None or hover_heatmap_pos is None:
        return None
    hx, hy = hover_heatmap_pos
    if not (0 <= hx < out_w and 0 <= hy < out_h):
        return None

    cur_h, cur_w = temp_frame.shape[:2]
    ax_f = float(max(0, min(cur_w - 1, int(anchor_sensor_pt[0]))))
    ay_f = float(max(0, min(cur_h - 1, int(anchor_sensor_pt[1]))))
    px_f = float(max(0, min(cur_w - 1, int(hx) * cur_w // max(1, int(out_w)))))
    py_f = float(max(0, min(cur_h - 1, int(hy) * cur_h // max(1, int(out_h)))))

    if math.hypot(px_f - ax_f, py_f - ay_f) < 1.5:
        return None

    ts = np.linspace(0.0, 1.0, max(16, int(num_samples)), dtype=np.float32)
    xs = ax_f + (px_f - ax_f) * ts
    ys = ay_f + (py_f - ay_f) * ts

    x0 = np.clip(np.floor(xs).astype(np.int32), 0, cur_w - 1)
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, cur_h - 1)
    x1 = np.minimum(x0 + 1, cur_w - 1)
    y1 = np.minimum(y0 + 1, cur_h - 1)
    wx = xs - x0
    wy = ys - y0

    vals = (
        temp_frame[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + temp_frame[y0, x1] * wx * (1.0 - wy)
        + temp_frame[y1, x0] * (1.0 - wx) * wy
        + temp_frame[y1, x1] * wx * wy
    ).astype(np.float32)

    min_idx = int(np.argmin(vals))
    max_idx = int(np.argmax(vals))
    min_info = (float(xs[min_idx]), float(ys[min_idx]), float(vals[min_idx]))
    max_info = (float(xs[max_idx]), float(ys[max_idx]), float(vals[max_idx]))
    return vals, min_info, min_idx, max_info, max_idx


def compute_roi_measurements(temp_frame: np.ndarray, roi_sensor_rect):
    if roi_sensor_rect is None:
        return None
    cur_h, cur_w = temp_frame.shape[:2]
    x0, y0, x1, y1 = roi_sensor_rect
    x0 = max(0, min(cur_w - 1, int(x0)))
    x1 = max(x0 + 1, min(cur_w, int(x1)))
    y0 = max(0, min(cur_h - 1, int(y0)))
    y1 = max(y0 + 1, min(cur_h, int(y1)))
    patch = temp_frame[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    return float(np.min(patch)), float(np.mean(patch, dtype=np.float64)), float(np.max(patch))

