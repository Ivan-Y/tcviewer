"""Thermal metrology: extrema tracking, scale debouncing, point/ROI/line measurements."""

from .measurements import (
    compute_auto_threshold,
    compute_point_measurements,
    compute_roi_measurements,
    estimate_noise_sigma,
    extract_metrics,
    locate_frame_extrema,
    sample_line_profile,
)
from .trackers import ExtremumTracker, ScaleBoundsController

__all__ = [
    "ExtremumTracker",
    "ScaleBoundsController",
    "compute_auto_threshold",
    "compute_point_measurements",
    "compute_roi_measurements",
    "estimate_noise_sigma",
    "extract_metrics",
    "locate_frame_extrema",
    "sample_line_profile",
]

