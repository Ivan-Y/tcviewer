"""Colormap lookup and final visual thermal image rendering."""

import cv2
import numpy as np

from tc001.core.constants import COLORMAPS
from tc001.core.units import clamp_blur_level

from .enhancement import AdaptiveStatToneMapper, apply_dde_and_tone_map


def apply_palette(gray_u8: np.ndarray, colormap_idx: int):
    name, cmap_code, invert_rgb = COLORMAPS[colormap_idx % len(COLORMAPS)]
    colored = cv2.applyColorMap(gray_u8, cmap_code)
    if invert_rgb:
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored, name


def render_thermal_visual(
    visual_temp: np.ndarray,
    t_min_int: int,
    t_max_int: int,
    contrast: float,
    gamma: float,
    out_w: int,
    out_h: int,
    blur_level: float,
    colormap_idx: int,
    dde_mode: str = "off",
    dde_strength: float = 1.25,
    noise_sigma: float = 0.04,
    hr_factor: float = 1.0,
    deconv_active: bool = False,
    stat_mapper: AdaptiveStatToneMapper = None,
    update_stat_lut: bool = True,
):
    cur_h = visual_temp.shape[0]
    norm_f32 = apply_dde_and_tone_map(
        visual_temp,
        t_min_int=t_min_int,
        t_max_int=t_max_int,
        contrast=contrast,
        gamma=gamma,
        dde_mode=dde_mode,
        dde_strength=dde_strength,
        noise_sigma=noise_sigma,
        hr_factor=hr_factor,
        stat_mapper=stat_mapper,
        update_stat_lut=update_stat_lut,
    )

    interp = cv2.INTER_LANCZOS4 if (dde_mode != "off" or deconv_active or hr_factor > 1.1) else cv2.INTER_CUBIC
    norm_scaled = cv2.resize(norm_f32, (int(out_w), int(out_h)), interpolation=interp)
    norm_scaled = np.clip(norm_scaled, 0.0, 1.0)

    blur_val = clamp_blur_level(blur_level)
    if blur_val > 0.0:
        scale_ratio = float(out_h) / float(max(1, cur_h)) * float(hr_factor)
        sigma = blur_val * scale_ratio * 0.5
        norm_scaled = cv2.GaussianBlur(norm_scaled, (0, 0), sigmaX=sigma, sigmaY=sigma)
        norm_scaled = np.clip(norm_scaled, 0.0, 1.0)

    gray_u8 = np.round(norm_scaled * 255.0).astype(np.uint8)
    return apply_palette(gray_u8, colormap_idx)

