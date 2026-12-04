"""Pure arithmetic rounding, temperature formatting, and parameter preset helpers."""

from decimal import Decimal, ROUND_HALF_UP
import math

from .constants import DECONV_LEVELS, KELVIN_OFFSET, TEMPORAL_PRESETS


def to_display_temp(temp_c: float, use_kelvin: bool) -> float:
    return (float(temp_c) + KELVIN_OFFSET) if use_kelvin else float(temp_c)


def unit_symbol(use_kelvin: bool) -> str:
    return "K" if use_kelvin else "C"


def round_math_01(value: float) -> float:
    """
    True mathematical (arithmetic) rounding half away from zero to 0.1 precision,
    avoiding Python's banker's rounding and negative zero (-0.0).
    """
    val = float(value)
    if not math.isfinite(val):
        return val
    q = Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    res = float(q)
    return 0.0 if res == 0.0 else res


def format_temp_01(temp_c: float, use_kelvin: bool = False) -> str:
    val = round_math_01(to_display_temp(temp_c, use_kelvin))
    return f"{val:.1f}"


def format_delta_01(delta_val: float, signed: bool = False) -> str:
    val = round_math_01(delta_val)
    if signed:
        sign = "+" if val >= 0.0 else ""
        return f"{sign}{val:.1f}"
    return f"{val:.1f}"


def nearest_temporal_preset(value: int) -> int:
    return min(TEMPORAL_PRESETS, key=lambda p: abs(p - int(value)))


def step_temporal_frames(current: int, direction: int) -> int:
    if direction > 0:
        for p in TEMPORAL_PRESETS:
            if p > current:
                return p
        return TEMPORAL_PRESETS[-1]
    for p in reversed(TEMPORAL_PRESETS):
        if p < current:
            return p
    return TEMPORAL_PRESETS[0]


def step_deconv_level(current: float) -> float:
    for lvl in DECONV_LEVELS:
        if lvl > current + 0.05:
            return lvl
    return DECONV_LEVELS[0]


def clamp_blur_level(value: float) -> float:
    clamped = max(0.0, min(2.0, float(value)))
    return round(clamped * 2.0) / 2.0
