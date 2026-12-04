"""Tests for QWERTY/Cyrillic key mapping and filterable HUD layout."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtGui, QtWidgets

from tc001.core.config import DEFAULT_PROFILE
from tc001.core.state import RuntimeStatus, ViewerSettings
from tc001.rendering import HUD_ESSENTIAL_KEYS, build_hud_sections, compute_hud_layout
from tc001.ui.keymap import match_qt_action


def _make_key_event(key, text: str = "", modifiers=QtCore.Qt.KeyboardModifier.NoModifier) -> QtGui.QKeyEvent:
    return QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifiers, text)


def test_keymap_qwerty_cyrillic_and_special_keys():
    assert match_qt_action(_make_key_event(ord("G"), "g")) == "DDE_MODE"
    assert match_qt_action(_make_key_event(0, "п")) == "DDE_MODE"
    assert match_qt_action(_make_key_event(ord("M"), "m")) == "COLORMAP"
    assert match_qt_action(_make_key_event(0, "ь")) == "COLORMAP"
    assert match_qt_action(_make_key_event(QtCore.Qt.Key.Key_Tab)) == "MFSR_TOGGLE"
    assert match_qt_action(_make_key_event(QtCore.Qt.Key.Key_Space, " ")) == "PAUSE"
    assert match_qt_action(_make_key_event(QtCore.Qt.Key.Key_Up)) == "CAL_UP"
    assert match_qt_action(_make_key_event(QtCore.Qt.Key.Key_Escape)) == "QUIT"
    assert (
        match_qt_action(_make_key_event(ord("P"), "p", QtCore.Qt.KeyboardModifier.ControlModifier))
        is None
    )


def test_hud_filtering_reduces_layout_height():
    _ = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = ViewerSettings.from_profile_dict(DEFAULT_PROFILE)
    status = RuntimeStatus()

    sec_full = build_hud_sections(settings, status, auto_thr=1.0, iso_pct=0.0, cmap_name="Jet")
    sec_slim = build_hud_sections(
        settings, status, auto_thr=1.0, iso_pct=0.0, cmap_name="Jet", visible_keys=HUD_ESSENTIAL_KEYS
    )

    layout_full = compute_hud_layout(sec_full)
    layout_slim = compute_hud_layout(sec_slim)
    assert layout_slim["min_h"] < layout_full["min_h"]