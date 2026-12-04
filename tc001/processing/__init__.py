"""Pure NumPy/OpenCV radiometric calibration, denoising, super-res, DDE, colormapping, and pipeline."""

from .colormap import apply_palette, render_thermal_visual
from .enhancement import (
    AdaptiveStatToneMapper,
    WienerDeconvCache,
    apply_bilateral_3x3_temp,
    apply_contrast_gamma_f32,
    apply_dde_and_tone_map,
    fast_guided_filter_self,
    plateau_histogram_equalize_f32,
    temp_to_norm_f32,
)
from .nuc_destripe import UserNucCalibrator, apply_wavelet_fft_destripe
from .pipeline import ProcessedFrame, ThermalPipeline
from .radiometry import apply_emissivity_correction, parse_raw_temp_frame, raw_to_celsius
from .super_res import SuperResAccumulator
from .temporal import TemporalTempFilter

__all__ = [
    "AdaptiveStatToneMapper",
    "ProcessedFrame",
    "SuperResAccumulator",
    "TemporalTempFilter",
    "ThermalPipeline",
    "UserNucCalibrator",
    "WienerDeconvCache",
    "apply_bilateral_3x3_temp",
    "apply_contrast_gamma_f32",
    "apply_dde_and_tone_map",
    "apply_emissivity_correction",
    "apply_palette",
    "apply_wavelet_fft_destripe",
    "fast_guided_filter_self",
    "parse_raw_temp_frame",
    "plateau_histogram_equalize_f32",
    "raw_to_celsius",
    "render_thermal_visual",
    "temp_to_norm_f32",
]