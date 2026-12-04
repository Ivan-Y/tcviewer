"""Right-hand colorbar LUT cache and temperature scale panel renderer."""

import math
import cv2
import numpy as np

from tc001.core.constants import KELVIN_OFFSET
from tc001.processing.colormap import apply_palette
from tc001.processing.enhancement import apply_contrast_gamma_f32

COLORBAR_LEFT_W = 48
COLORBAR_BAR_X0 = COLORBAR_LEFT_W + 8
COLORBAR_BAR_W = 18
COLORBAR_RIGHT_W = 24
COLORBAR_PANEL_W = COLORBAR_BAR_X0 + COLORBAR_BAR_W + COLORBAR_RIGHT_W


class ColorbarLutCache:
    """Caches the rendered colorbar gradient strip for (bar_h, colormap_idx, contrast, gamma)."""

    def __init__(self):
        self._key = None
        self._strip = None

    def get_strip(self, bar_h: int, bar_w: int, colormap_idx: int, contrast: float, gamma: float) -> np.ndarray:
        key = (int(bar_h), int(bar_w), int(colormap_idx), round(float(contrast), 2), round(float(gamma), 2))
        if key != self._key or self._strip is None:
            grad = np.linspace(1.0, 0.0, bar_h, dtype=np.float32).reshape(bar_h, 1)
            grad = apply_contrast_gamma_f32(grad, contrast, gamma)
            grad_u8 = np.round(grad * 255.0).astype(np.uint8)
            grad_gray = np.repeat(grad_u8, bar_w, axis=1)
            self._strip, _ = apply_palette(grad_gray, colormap_idx)
            self._key = key
        return self._strip


def render_colorbar_panel(
    height: int,
    colormap_idx: int,
    t_min_int: int,
    t_max_int: int,
    contrast: float = 1.0,
    gamma: float = 1.0,
    locked: bool = False,
    use_kelvin: bool = False,
    anchor_temp=None,
    probe_temp=None,
    iso_mode: str = "off",
    iso_temp: float = None,
    iso_band: float = 1.0,
    phe_active: bool = False,
    stat_active: bool = False,
    stat_lut: np.ndarray = None,
    lut_cache: ColorbarLutCache = None,
) -> np.ndarray:
    bar_x0 = COLORBAR_BAR_X0
    bar_w = COLORBAR_BAR_W
    panel_w = COLORBAR_PANEL_W

    top_pad = 18
    bot_pad = 18
    bar_h = max(40, int(height) - top_pad - bot_pad)

    panel = np.zeros((int(height), panel_w, 3), dtype=np.uint8)
    panel[:, :] = (16, 16, 18)
    cv2.rectangle(panel, (0, 0), (panel_w - 1, int(height) - 1), (60, 60, 66), 1)

    if stat_lut is not None and len(stat_lut) >= 2:
        lin_pos = np.linspace(1.0, 0.0, bar_h, dtype=np.float32)
        xp = np.linspace(0.0, 1.0, len(stat_lut), dtype=np.float32)
        grad = np.interp(lin_pos, xp, stat_lut).astype(np.float32).reshape(bar_h, 1)
        grad = apply_contrast_gamma_f32(grad, contrast, gamma)
        grad_u8 = np.round(grad * 255.0).astype(np.uint8)
        bar_colored, _ = apply_palette(np.repeat(grad_u8, bar_w, axis=1), colormap_idx)
    elif lut_cache is not None:
        bar_colored = lut_cache.get_strip(bar_h, bar_w, colormap_idx, contrast, gamma)
    else:
        grad = np.linspace(1.0, 0.0, bar_h, dtype=np.float32).reshape(bar_h, 1)
        grad = apply_contrast_gamma_f32(grad, contrast, gamma)
        grad_u8 = np.round(grad * 255.0).astype(np.uint8)
        bar_colored, _ = apply_palette(np.repeat(grad_u8, bar_w, axis=1), colormap_idx)

    y0 = top_pad
    y1 = y0 + bar_h
    panel[y0:y1, bar_x0 : bar_x0 + bar_w] = bar_colored

    span = max(1, t_max_int - t_min_int)

    def temp_c_to_y(val_c: float) -> int:
        ratio = (float(val_c) - float(t_min_int)) / float(span)
        ratio = max(0.0, min(1.0, ratio))
        return int(round(y1 - ratio * bar_h))

    if iso_mode != "off" and iso_temp is not None:
        if iso_mode == "above":
            iy_top = y0
            iy_bot = temp_c_to_y(iso_temp)
        else:
            iy_top = temp_c_to_y(iso_temp + iso_band)
            iy_bot = temp_c_to_y(iso_temp - iso_band)
        iy_top = max(y0, min(y1, iy_top))
        iy_bot = max(y0, min(y1, iy_bot))
        if iy_bot >= iy_top:
            panel[iy_top : iy_bot + 1, bar_x0 + bar_w - 4 : bar_x0 + bar_w] = (70, 240, 90)
        iy_center = temp_c_to_y(iso_temp)
        cv2.line(panel, (bar_x0 - 2, iy_center), (bar_x0 + bar_w + 3, iy_center), (130, 255, 150), 2)

    border_col = (0, 180, 255) if locked else (200, 200, 200)
    cv2.rectangle(panel, (bar_x0, y0), (bar_x0 + bar_w, y1), border_col, 1)

    if locked:
        cv2.putText(panel, "LOCK", (bar_x0 - 6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 180, 255), 1, cv2.LINE_AA)
    elif stat_active:
        cv2.putText(panel, "STAT", (bar_x0 - 6, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 255, 190), 1, cv2.LINE_AA)
    elif phe_active:
        cv2.putText(panel, "PHE", (bar_x0 - 3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 255, 160), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.42
    min_px_gap = 14
    last_drawn_y = None

    if use_kelvin:
        deg_max = int(math.floor(float(t_max_int) + KELVIN_OFFSET))
        deg_min = int(math.ceil(float(t_min_int) + KELVIN_OFFSET))
        tick_pairs = [(deg_k, float(deg_k) - KELVIN_OFFSET) for deg_k in range(deg_max, deg_min - 1, -1)]
    else:
        tick_pairs = [(deg_c, float(deg_c)) for deg_c in range(t_max_int, t_min_int - 1, -1)]

    bottom_y = temp_c_to_y(tick_pairs[-1][1]) if tick_pairs else y1
    last_idx = len(tick_pairs) - 1

    for idx_tick, (deg_lbl, deg_c) in enumerate(tick_pairs):
        ty = temp_c_to_y(deg_c)
        cv2.line(panel, (bar_x0 - 4, ty), (bar_x0, ty), (210, 210, 210), 1)
        is_first = idx_tick == 0
        is_last = idx_tick == last_idx
        fits_prev = last_drawn_y is None or abs(ty - last_drawn_y) >= min_px_gap
        fits_bottom = abs(bottom_y - ty) >= min_px_gap
        if is_first or is_last or (fits_prev and fits_bottom):
            lbl = f"{deg_lbl}"
            (tw, th), base = cv2.getTextSize(lbl, font, f_scale, 1)
            tx = max(3, bar_x0 - 7 - tw)
            ty_text = max(th + 4, min(int(height) - base - 4, ty + th // 2))
            cv2.putText(panel, lbl, (tx, ty_text), font, f_scale, (0, 255, 255), 1, cv2.LINE_AA)
            last_drawn_y = ty

    if anchor_temp is not None:
        ay = temp_c_to_y(anchor_temp)
        cv2.line(panel, (bar_x0 - 2, ay), (bar_x0 + bar_w + 5, ay), (0, 220, 255), 2)
        (_, th), base = cv2.getTextSize("A", font, 0.42, 1)
        ay_txt = max(th + 4, min(int(height) - base - 4, ay + th // 2))
        cv2.putText(panel, "A", (bar_x0 + bar_w + 7, ay_txt), font, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

    if probe_temp is not None:
        py = temp_c_to_y(probe_temp)
        cv2.line(panel, (bar_x0 - 2, py), (bar_x0 + bar_w + 5, py), (255, 255, 255), 2)
        (_, th), base = cv2.getTextSize("P", font, 0.42, 1)
        py_txt = max(th + 4, min(int(height) - base - 4, py + th // 2))
        cv2.putText(panel, "P", (bar_x0 + bar_w + 7, py_txt), font, 0.42, (120, 255, 120), 1, cv2.LINE_AA)

    return panel