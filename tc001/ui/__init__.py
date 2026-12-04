"""PySide6 theme, keymap, canvas widget, and main application window."""

from .canvas import DarkCanvasWidget
from .keymap import PHYSICAL_KEY_GROUPS, match_qt_action
from .main_window import ThermalMainWindow
from .theme import HAS_BGR888, WIDGET_MAX_SIZE, build_dark_palette

__all__ = [
    "DarkCanvasWidget",
    "HAS_BGR888",
    "PHYSICAL_KEY_GROUPS",
    "ThermalMainWindow",
    "WIDGET_MAX_SIZE",
    "build_dark_palette",
    "match_qt_action",
]