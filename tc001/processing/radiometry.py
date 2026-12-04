"""Raw sensor frame decoding and Stefan-Boltzmann emissivity correction."""

import numpy as np

from tc001.core.constants import KELVIN_OFFSET


def raw_to_celsius(raw_values: np.ndarray) -> np.ndarray:
    return (raw_values / 64.0) - 273.15


def parse_raw_temp_frame(thdata: np.ndarray) -> np.ndarray:
    lo = thdata[..., 0].astype(np.uint16)
    hi = thdata[..., 1].astype(np.uint16)
    raw_frame = (hi << 8) | lo
    return raw_to_celsius(raw_frame.astype(np.float32))


def apply_emissivity_correction(apparent_c: np.ndarray, emissivity: float, t_refl_c: float) -> np.ndarray:
    eps = max(0.10, min(1.00, float(emissivity)))
    if eps >= 0.999:
        return apparent_c

    t_app_k = np.maximum(apparent_c.astype(np.float64) + KELVIN_OFFSET, 1.0)
    t_refl_k4 = (float(t_refl_c) + KELVIN_OFFSET) ** 4
    rad_obj = (np.power(t_app_k, 4) - (1.0 - eps) * t_refl_k4) / eps
    rad_obj = np.maximum(rad_obj, 1.0)
    return (np.power(rad_obj, 0.25) - KELVIN_OFFSET).astype(np.float32)

