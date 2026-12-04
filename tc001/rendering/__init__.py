
"""Thermal overlays, colorbar, status bar, and HUD sidebar rendering."""

from .colorbar import (
    COLORBAR_BAR_W,
    COLORBAR_BAR_X0,
    COLORBAR_LEFT_W,
    COLORBAR_PANEL_W,
    COLORBAR_RIGHT_W,
    ColorbarLutCache,
    render_colorbar_panel,
)
from .hud import (
    build_hud_sections,
    compute_hud_layout,
    make_hud_path_font,
    qt_text_width,
    render_hud_panel,
    render_path_lines_bgr,
    wrap_path_lines,
)
from .overlays import (
    apply_isotherm_overlay,
    draw_label_near_point,
    draw_line_profile_overlay,
    draw_outlined_text,
)
from .status_bar import STATUS_BAR_H, compute_status_bar_height, render_status_bar

__all__ = [
    "COLORBAR_BAR_W",
    "COLORBAR_BAR_X0",
    "COLORBAR_LEFT_W",
    "COLORBAR_PANEL_W",
    "COLORBAR_RIGHT_W",
    "ColorbarLutCache",
    "STATUS_BAR_H",
    "apply_isotherm_overlay",
    "build_hud_sections",
    "compute_hud_layout",
    "compute_status_bar_height",
    "draw_label_near_point",
    "draw_line_profile_overlay",
    "draw_outlined_text",
    "make_hud_path_font",
    "qt_text_width",
    "render_colorbar_panel",
    "render_hud_panel",
    "render_path_lines_bgr",
    "render_status_bar",
    "wrap_path_lines",
]

