#!/usr/bin/env python3
"""
Refactored thermal viewer for Topdon TC001 (256x192 thermal + 256x192 telemetry in 256x384 YUYV)
with a native PySide6 dark-theme window, non-blocking QThread camera capture,
auto-reconnect, persistent JSON profile (~/.config/tc001_viewer.json or --config),
screen-aware 2X..5X mouse-resizable scaling with forced centering on D/C and rotation,
+/-90 & 180 deg rotation + H/V mirroring with automatic portrait/landscape window fitting,
fixed-size left HUD sidebar with Unicode-safe wrapped & clickable copyable SAVE/CONFIG paths,
unified FULL VIEW MODE (H) toggling HUD + Colorbar + Line Profile simultaneously,
FFC shutter freeze & stream freeze detection, pause/freeze frame (Space),
A->P line temperature profile with min/max markers and status bar readout,
PNG+NPY+CSV+JSON snapshots (plus _sr2x.npy when MFSR is active), time-paced video recording,
1-point user NUC flat-field calibration (K / Shift+K), Wavelet-FFT column/row destriping (;),
2X Multi-Frame Super-Resolution with sub-pixel ECC registration (Tab),
Laplacian-regularized Wiener PSF deconvolution ('),
FLIR-style Guided-Filter DDE + PHE + Cluster-Adaptive Statistical LUT tone mapping (G / , / .),
calibration offset (+/-10 C), emissivity & T_refl, Celsius/Kelvin switching,
gamma + contrast + Gaussian blur (0.0..2.0 step 0.5), isotherm + band width + alarm,
locked scale range shifting, ROI stats, and optional High/Low gain bridge.
"""

import argparse
from collections import deque
from decimal import Decimal, ROUND_HALF_UP
import importlib.util
import json
import math
import os
import sys
import threading
import time
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets


COLORMAPS = [
    ("Jet", cv2.COLORMAP_JET, False),
    ("Hot", cv2.COLORMAP_HOT, False),
    ("Magma", cv2.COLORMAP_MAGMA, False),
    ("Inferno", cv2.COLORMAP_INFERNO, False),
    ("Plasma", cv2.COLORMAP_PLASMA, False),
    ("Bone", cv2.COLORMAP_BONE, False),
    ("Spring", cv2.COLORMAP_SPRING, False),
    ("Autumn", cv2.COLORMAP_AUTUMN, False),
    ("Viridis", cv2.COLORMAP_VIRIDIS, False),
    ("Parula", cv2.COLORMAP_PARULA, False),
    # COLORMAP_RAINBOW goes Red(0)->Violet(255) in BGR; swapping B<->R turns it into Blue(cold)->Red(hot)
    ("Inv Rainbow", cv2.COLORMAP_RAINBOW, True),
]

SENSOR_W = 256
SENSOR_H = 192
RAW_FRAME_H = SENSOR_H * 2
RAW_FRAME_BYTES = SENSOR_W * RAW_FRAME_H * 2
MIN_SCALE = 2.0
MAX_SCALE = 5.0
FPS = 25.0
KELVIN_OFFSET = 273.15
TEMPORAL_PRESETS = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256]
ISOTHERM_MODES = ("off", "above", "band")
DDE_MODES = ("off", "dde", "dde_phe", "dde_stat")
DECONV_LEVELS = (0.0, 0.4, 0.7, 1.0)
NUC_CAPTURE_FRAMES = 32
PROFILE_PATH = os.path.expanduser("~/.config/tc001_viewer.json")
WINDOW_NAME = "TC001 Viewer"
HAS_BGR888 = hasattr(QtGui.QImage, "Format_BGR888")
WIDGET_MAX_SIZE = getattr(QtWidgets, "QWIDGETSIZE_MAX", 16777215)


def get_default_outdir() -> str:
    home = os.path.abspath(os.path.expanduser("~"))
    try:
        pics = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.StandardLocation.PicturesLocation
        )
        if pics:
            pics_abs = os.path.abspath(os.path.expanduser(pics))
            if pics_abs != home:
                return os.path.join(pics_abs, "Thermal")
    except Exception:
        pass
    return os.path.join(home, "Pictures", "Thermal")


DEFAULT_OUTDIR = get_default_outdir()

DEFAULT_PROFILE = {
    "scale": 4.0,
    "colormap": 0,
    "blur": 0.0,
    "contrast": 1.0,
    "gamma": 1.0,
    "rotation_deg": 0,
    "flip_h": False,
    "flip_v": False,
    "cal_offset": 0.0,
    "use_kelvin": False,
    "emissivity": 1.0,
    "t_refl": 25.0,
    "temp_frames": 2,
    "bilateral_enabled": False,
    "bilateral_temp_sigma": 0.25,
    "destripe_enabled": True,
    "nuc_enabled": True,
    "dde_mode": "dde",
    "dde_strength": 1.25,
    "deconv_strength": 0.4,
    "mfsr_enabled": False,
    "colorbar_enabled": True,
    "hud": True,
    "markers_enabled": True,
    "profile_enabled": True,
    "iso_mode": "off",
    "iso_temp": None,
    "iso_band": 1.0,
    "iso_alarm": False,
}

# US QWERTY physical key codes + same-key Cyrillic equivalents (Russian/Ukrainian)
PHYSICAL_KEY_GROUPS = {
    "BLUR_UP": {ord("a"), ord("A"), ord("ф"), ord("Ф")},
    "BLUR_DOWN": {ord("z"), ord("Z"), ord("я"), ord("Я")},
    "TOGGLE_MARKERS": {ord("s"), ord("S"), ord("ы"), ord("Ы"), ord("і"), ord("І")},
    "SCALE_UP": {ord("d"), ord("D"), ord("в"), ord("В")},
    "SCALE_DOWN": {ord("c"), ord("C"), ord("с"), ord("С")},
    "CONTRAST_UP": {ord("f"), ord("F"), ord("а"), ord("А")},
    "CONTRAST_DOWN": {ord("v"), ord("V"), ord("м"), ord("М")},
    "GAMMA_DOWN": {ord("1"), int(QtCore.Qt.Key.Key_1)},
    "GAMMA_UP": {ord("2"), int(QtCore.Qt.Key.Key_2)},
    "TREFL_DOWN": {ord("3"), int(QtCore.Qt.Key.Key_3)},
    "TREFL_UP": {ord("4"), int(QtCore.Qt.Key.Key_4)},
    "ISO_ALARM": {ord("5"), int(QtCore.Qt.Key.Key_5)},
    "ROTATE_CCW": {ord("6"), int(QtCore.Qt.Key.Key_6)},
    "ROTATE_CW": {ord("7"), int(QtCore.Qt.Key.Key_7)},
    "ROTATE_180": {ord("8"), int(QtCore.Qt.Key.Key_8)},
    "FLIP_H": {ord("9"), int(QtCore.Qt.Key.Key_9)},
    "FLIP_V": {ord("0"), int(QtCore.Qt.Key.Key_0)},
    "TEMPNR_UP": {ord("t"), ord("T"), ord("е"), ord("Е")},
    "TEMPNR_DOWN": {ord("y"), ord("Y"), ord("н"), ord("Н")},
    "EMISS_UP": {ord("e"), ord("E"), ord("у"), ord("У")},
    "EMISS_DOWN": {ord("q"), ord("Q"), ord("й"), ord("Й")},
    "TOGGLE_UNITS": {ord("u"), ord("U"), ord("г"), ord("Г")},
    "TOGGLE_GAIN": {ord("x"), ord("X"), ord("ч"), ord("Ч")},
    "ISO_MODE": {ord("i"), ord("I"), ord("ш"), ord("Ш")},
    "ISO_UP": {ord("j"), ord("J"), ord("о"), ord("О"), ord("="), ord("+")},
    "ISO_DOWN": {ord("n"), ord("N"), ord("т"), ord("Т"), ord("-"), ord("_")},
    "ISO_BAND_DOWN": {ord("["), ord("х"), ord("Х")},
    "ISO_BAND_UP": {ord("]"), ord("ъ"), ord("Ъ"), ord("ї"), ord("Ї")},
    "BILATERAL": {ord("b"), ord("B"), ord("и"), ord("И")},
    "DDE_MODE": {ord("g"), ord("G"), ord("п"), ord("П")},
    "DDE_DOWN": {ord(","), ord("<"), ord("б"), ord("Б")},
    "DDE_UP": {ord("."), ord(">"), ord("ю"), ord("Ю")},
    "DESTRIPE": {ord(";"), ord(":"), ord("ж"), ord("Ж")},
    "DECONV_STEP": {ord("'"), ord('"'), ord("э"), ord("Э")},
    "NUC_ACTION": {ord("k"), ord("K"), ord("л"), ord("Л")},
    "SCALE_LOCK": {ord("l"), ord("L"), ord("д"), ord("Д")},
    "COLORMAP": {ord("m"), ord("M"), ord("ь"), ord("Ь")},
    "FULL_VIEW": {ord("h"), ord("H"), ord("р"), ord("Р")},
    "SNAPSHOT": {ord("p"), ord("P"), ord("з"), ord("З")},
    "REC_START": {ord("r"), ord("R"), ord("к"), ord("К")},
    "REC_STOP": {ord("o"), ord("O"), ord("щ"), ord("Щ")},
    "FULLSCREEN": {ord("w"), ord("W"), ord("ц"), ord("Ц")},
    "PAUSE": {ord(" "), int(QtCore.Qt.Key.Key_Space)},
    "QUIT": {27, int(QtCore.Qt.Key.Key_Escape)},
}

KEYBINDINGS_LINES = [
    "A - Z   : BLUR + / - 0.5 (0.0..2.0, VISUAL ONLY)",
    "S       : TOGGLE MIN / MAX MARKERS (AUTO THRESHOLD)",
    "D - C   : SCALE + / - (2X..5X + CENTER WINDOW, ALSO MOUSE RESIZE / WHEEL)",
    "F - V   : CONTRAST + / - (VISUAL ONLY)",
    "1 - 2   : GAMMA - / + 0.1 (0.4..2.2, VISUAL ONLY)",
    "6/7/8   : ROTATE -90 / +90 / 180 DEG (AUTO PORTRAIT/LANDSCAPE)",
    "9 - 0   : MIRROR HORIZONTAL / VERTICAL",
    "T - Y   : TEMPNR FRAMES (1=OFF, 2, 3, 4..256)",
    "E - Q   : EMISSIVITY + / - (0.10..1.00)",
    "3 - 4   : REFLECTED TEMP T_REFL - / + 1 C",
    "UP - DN : CALIBRATION OFFSET +/- 0.5 C (SHIFT: +/- 0.1 C, RANGE +/-10 C)",
    "LT - RT : SHIFT LOCKED SCALE BOUNDS (SHIFT: NARROW / WIDEN SPAN)",
    "U       : TOGGLE UNITS (CELSIUS C / KELVIN K)",
    "X       : TOGGLE GAIN RANGE (HIGH / LOW, REQUIRES P2Pro_cmd)",
    "K       : 1-PT USER NUC TOGGLE / CAPTURE (SHIFT+K: RECALIBRATE ON CAP)",
    ";       : TOGGLE WAVELET-FFT DESTRIPING (COL/ROW FPN)",
    "G       : DETAIL MODE (OFF -> DDE -> DDE+PHE -> DDE+STAT, VISUAL ONLY)",
    ", - .   : DDE DETAIL STRENGTH - / + 0.25 (0.50..3.00)",
    "'       : PSF WIENER DECONVOLUTION (OFF / 0.4 / 0.7 / 1.0, VISUAL ONLY)",
    "TAB     : TOGGLE 2X SUPER-RESOLUTION (MFSR SUB-PIXEL STACKING)",
    "I       : ISOTHERM MODE (OFF -> ABOVE -> BAND)",
    "J - N   : ISOTHERM TEMP + / - 0.5 (ALSO + / -)",
    "[ - ]   : ISOTHERM BAND HALF-WIDTH - / + 0.2 (0.2..25.0)",
    "5       : TOGGLE ISOTHERM ALARM (IN ABOVE MODE)",
    "B       : TOGGLE 3X3 BILATERAL FILTER (VISUAL ONLY)",
    "L       : LOCK / UNLOCK SCALE BOUNDS",
    "M       : NEXT COLORMAP",
    "H       : FULL VIEW MODE (TOGGLE HUD + COLORBAR + LINE PROFILE)",
    "BKSP    : CLEAR ANCHOR A & ROI BOX",
    "HOME    : RESET DISPLAY (CONTRAST=1.0, GAMMA=1.0, BLUR=0.0)",
    "SPACE   : PAUSE / RESUME LIVE STREAM",
    "P       : SNAPSHOT PNG + NPY + CSV + JSON",
    "R - O   : START / STOP RECORD",
    "W       : TOGGLE FULLSCREEN",
    "ESC     : EXIT FULLSCREEN / QUIT",
]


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


def resolve_filesystem_path(path_arg: str, default_path: str) -> str:
    raw = str(path_arg).strip() if path_arg is not None else ""
    if not raw:
        raw = default_path
    return os.path.abspath(os.path.expanduser(raw))


def derive_nuc_path(profile_path: str) -> str:
    parent = os.path.dirname(profile_path) or os.path.expanduser("~/.config")
    return os.path.join(parent, "tc001_nuc_map.npz")


def make_hud_path_font() -> QtGui.QFont:
    font = QtGui.QFont()
    font.setPixelSize(11)
    font.setStyleStrategy(QtGui.QFont.StyleStrategy.PreferAntialias)
    return font


def qt_text_width(fm: QtGui.QFontMetrics, text: str) -> int:
    return int(fm.horizontalAdvance(text))


def wrap_path_lines(
    path_str: str,
    max_width_px: int,
    qfont: QtGui.QFont,
    max_lines: int = 4,
):
    """
    Wraps a Unicode filesystem path onto multiple lines to fit within `max_width_px`,
    measuring true glyph widths via QFontMetrics and preferring splits after '/' or '\\'.
    """
    if not path_str:
        return [""]

    fm = QtGui.QFontMetrics(qfont)

    tokens = []
    cur = []
    for ch in path_str:
        cur.append(ch)
        if ch in ("/", "\\"):
            tokens.append("".join(cur))
            cur.clear()
    if cur:
        tokens.append("".join(cur))

    lines = []
    line_buf = ""
    for tok in tokens:
        cand = line_buf + tok
        if qt_text_width(fm, cand) <= max_width_px:
            line_buf = cand
            continue

        if line_buf:
            lines.append(line_buf)
            line_buf = ""

        if qt_text_width(fm, tok) <= max_width_px:
            line_buf = tok
        else:
            chunk = ""
            for ch in tok:
                if qt_text_width(fm, chunk + ch) <= max_width_px or not chunk:
                    chunk += ch
                else:
                    lines.append(chunk)
                    chunk = ch
            line_buf = chunk

    if line_buf:
        lines.append(line_buf)

    if max_lines > 0 and len(lines) > max_lines:
        kept = lines[: max_lines - 1]
        tail_source = "".join(lines[max_lines - 1 :])
        trimmed = tail_source
        while trimmed and qt_text_width(fm, "..." + trimmed) > max_width_px:
            trimmed = trimmed[1:]
        kept.append("..." + trimmed if trimmed else "...")
        return kept

    return lines or [path_str]


def render_path_lines_bgr(
    lines,
    width: int,
    line_h: int,
    qfont: QtGui.QFont,
    bg_bgr: tuple,
    fg_bgr: tuple,
) -> np.ndarray:
    """Renders Unicode path lines onto a BGR NumPy buffer via QPainter on Format_RGB32."""
    w = max(1, int(width))
    h = max(1, len(lines) * int(line_h))
    bg_qcolor = QtGui.QColor(int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
    fg_qcolor = QtGui.QColor(int(fg_bgr[2]), int(fg_bgr[1]), int(fg_bgr[0]))

    qimg = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGB32)
    qimg.fill(bg_qcolor)

    painter = QtGui.QPainter(qimg)
    try:
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        painter.setFont(qfont)
        painter.setPen(fg_qcolor)
        for idx, pline in enumerate(lines):
            rect = QtCore.QRect(0, idx * int(line_h), w, int(line_h))
            painter.drawText(
                rect,
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                pline,
            )
    finally:
        painter.end()

    bpl = qimg.bytesPerLine()
    raw_view = memoryview(qimg.constBits())[: h * bpl]
    arr = np.frombuffer(raw_view, dtype=np.uint8).reshape((h, bpl))[:, : w * 4].reshape((h, w, 4))
    if sys.byteorder == "little":
        out = np.ascontiguousarray(arr[:, :, :3])
    else:
        out = np.ascontiguousarray(arr[:, :, 3:0:-1])
    del raw_view, arr, qimg
    return out


def build_dark_palette() -> QtGui.QPalette:
    palette = QtGui.QPalette()
    bg = QtGui.QColor(18, 18, 22)
    panel = QtGui.QColor(26, 26, 32)
    text = QtGui.QColor(232, 234, 240)
    disabled = QtGui.QColor(120, 124, 134)
    highlight = QtGui.QColor(52, 108, 168)

    CR = QtGui.QPalette.ColorRole
    CG = QtGui.QPalette.ColorGroup

    palette.setColor(CR.Window, bg)
    palette.setColor(CR.WindowText, text)
    palette.setColor(CR.Base, panel)
    palette.setColor(CR.AlternateBase, bg)
    palette.setColor(CR.ToolTipBase, panel)
    palette.setColor(CR.ToolTipText, text)
    palette.setColor(CR.Text, text)
    palette.setColor(CR.Button, panel)
    palette.setColor(CR.ButtonText, text)
    palette.setColor(CR.BrightText, QtGui.QColor(255, 90, 90))
    palette.setColor(CR.Link, QtGui.QColor(110, 180, 255))
    palette.setColor(CR.Highlight, highlight)
    palette.setColor(CR.HighlightedText, QtGui.QColor(255, 255, 255))

    palette.setColor(CG.Disabled, CR.WindowText, disabled)
    palette.setColor(CG.Disabled, CR.Text, disabled)
    palette.setColor(CG.Disabled, CR.ButtonText, disabled)
    return palette


def match_qt_action(event: QtGui.QKeyEvent):
    KM = QtCore.Qt.KeyboardModifier
    if event.modifiers() & (KM.ControlModifier | KM.AltModifier | KM.MetaModifier):
        return None

    K = QtCore.Qt.Key
    key_code = int(event.key())
    if key_code in PHYSICAL_KEY_GROUPS["QUIT"]:
        return "QUIT"
    if key_code == int(K.Key_Up):
        return "CAL_UP"
    if key_code == int(K.Key_Down):
        return "CAL_DOWN"
    if key_code == int(K.Key_Left):
        return "LOCK_LEFT"
    if key_code == int(K.Key_Right):
        return "LOCK_RIGHT"
    if key_code == int(K.Key_Space):
        return "PAUSE"
    if key_code in (int(K.Key_Tab), int(K.Key_Backtab)):
        return "MFSR_TOGGLE"
    if key_code == int(K.Key_Backspace):
        return "RESET_MEAS"
    if key_code == int(K.Key_Home):
        return "RESET_DISPLAY"

    candidates = set()
    if 0 <= key_code <= 0x10FFFF:
        candidates.add(key_code)
    text = event.text() or ""
    for ch in text:
        candidates.add(ord(ch))

    for action, codes in PHYSICAL_KEY_GROUPS.items():
        if candidates & codes:
            return action
    return None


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


def normalize_rotation_deg(value: int) -> int:
    rot = int(round(float(value) / 90.0)) * 90
    return rot % 360


def resolve_video_device(device_arg: str) -> str:
    s = str(device_arg).strip()
    if s.isdigit():
        return f"/dev/video{s}"
    return s


def to_display_temp(temp_c: float, use_kelvin: bool) -> float:
    return (float(temp_c) + KELVIN_OFFSET) if use_kelvin else float(temp_c)


def unit_symbol(use_kelvin: bool) -> str:
    return "K" if use_kelvin else "C"


def _coerce_profile_value(key: str, raw_val, default_val):
    if raw_val is None:
        return None if key == "iso_temp" else default_val
    if isinstance(default_val, bool):
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, (int, float)) and raw_val in (0, 1):
            return bool(raw_val)
        return default_val
    if isinstance(default_val, int):
        if isinstance(raw_val, bool):
            return default_val
        val = float(raw_val)
        if not math.isfinite(val):
            return default_val
        return int(round(val))
    if isinstance(default_val, float):
        if isinstance(raw_val, bool):
            return default_val
        val = float(raw_val)
        return val if math.isfinite(val) else default_val
    if isinstance(default_val, str):
        return str(raw_val)
    if key == "iso_temp":
        if isinstance(raw_val, bool):
            return default_val
        val = float(raw_val)
        return val if math.isfinite(val) else default_val
    return raw_val


def load_user_profile(path: str = PROFILE_PATH) -> dict:
    cfg = dict(DEFAULT_PROFILE)
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                for key, default_val in DEFAULT_PROFILE.items():
                    if key in data:
                        try:
                            cfg[key] = _coerce_profile_value(key, data[key], default_val)
                        except (TypeError, ValueError, OverflowError):
                            cfg[key] = default_val
                if cfg["iso_mode"] not in ISOTHERM_MODES:
                    cfg["iso_mode"] = DEFAULT_PROFILE["iso_mode"]
                if cfg["dde_mode"] not in DDE_MODES:
                    cfg["dde_mode"] = DEFAULT_PROFILE["dde_mode"]
    except Exception:
        pass
    return cfg


def save_user_profile(cfg: dict, path: str = PROFILE_PATH):
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except Exception:
        pass


class TC001HardwareBridge:
    """
    Optional bridge to LeoDJ's P2Pro_cmd USB vendor command interface (0x0BDA:0x5830)
    for switching hardware High/Low temperature gain ranges.
    Degrades gracefully if P2Pro_cmd / pyusb or USB permissions are absent.
    """

    def __init__(self):
        self._cmd_mod = None
        self._dev = None
        self._gain_mode = 1
        self._module_available = True
        try:
            if importlib.util.find_spec("P2Pro") is None:
                self._module_available = False
        except Exception:
            self._module_available = False

    def _ensure_connected(self):
        if self._dev is not None:
            return True, None
        if not self._module_available:
            return False, "GAIN CTRL NEEDS P2Pro_cmd + pyusb"
        try:
            import P2Pro.P2Pro_cmd as p2_cmd  # type: ignore

            self._cmd_mod = p2_cmd
            self._dev = p2_cmd.P2Pro()
            try:
                cur = self._dev.get_prop_tpd_params(p2_cmd.PropTpdParams.TPD_PROP_GAIN_SEL)
                if isinstance(cur, (int, float)) and int(cur) in (0, 1):
                    self._gain_mode = int(cur)
            except Exception:
                pass
            return True, None
        except ImportError:
            self._module_available = False
            self._dev = None
            return False, "GAIN CTRL NEEDS P2Pro_cmd + pyusb"
        except Exception:
            self._dev = None
            return False, "GAIN CTRL: USB PERMISSION / DEVICE ERR"

    def gain_label(self) -> str:
        if not self._module_available:
            return "HIGH (SW)"
        return "HIGH" if self._gain_mode == 1 else "LOW"

    def toggle_gain(self):
        ok, err = self._ensure_connected()
        if not ok:
            return False, self.gain_label(), err

        target = 0 if self._gain_mode == 1 else 1
        try:
            prop = self._cmd_mod.PropTpdParams.TPD_PROP_GAIN_SEL
            self._dev.set_prop_tpd_params(prop, target)
            self._gain_mode = target
            return True, self.gain_label(), f"GAIN -> {'HIGH (-20..150C)' if target == 1 else 'LOW (150..550C)'}"
        except Exception:
            self._dev = None
            return False, self.gain_label(), "GAIN SWITCH FAILED"


class CameraWorker(QtCore.QThread):
    """Non-blocking V4L2 camera capture thread with shape normalization and auto-reconnect."""

    frame_available = QtCore.Signal()
    status_changed = QtCore.Signal(bool, str)

    def __init__(self, device_source: str, parent=None):
        super().__init__(parent)
        self.device_source = device_source
        self._lock = threading.Lock()
        self._latest_frame = None
        self._signal_pending = False

    def take_latest_frame(self):
        with self._lock:
            frame = self._latest_frame
            self._latest_frame = None
            self._signal_pending = False
            return frame

    def _open_capture(self):
        cap = cv2.VideoCapture(self.device_source, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0.0)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, SENSOR_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RAW_FRAME_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    @staticmethod
    def _normalize_raw_frame(frame: np.ndarray):
        if frame is None or frame.nbytes != RAW_FRAME_BYTES:
            return None
        if frame.dtype != np.uint8:
            frame = frame.view(np.uint8)
        return np.array(frame, copy=True, order="C").reshape((RAW_FRAME_H, SENSOR_W, 2))

    def run(self):
        cap = None
        fail_count = 0

        try:
            while not self.isInterruptionRequested():
                if cap is None:
                    cap = self._open_capture()
                    if cap is None:
                        self.status_changed.emit(False, f"CAMERA OFFLINE ({self.device_source})")
                        self.msleep(600)
                        continue
                    fail_count = 0
                    self.status_changed.emit(True, "CAMERA ONLINE")

                ret, frame = cap.read()
                norm_frame = self._normalize_raw_frame(frame) if ret else None

                if norm_frame is None:
                    fail_count += 1
                    if fail_count >= 5:
                        cap.release()
                        cap = None
                        self.status_changed.emit(False, f"CAMERA LOST ({self.device_source}), RECONNECTING...")
                        self.msleep(500)
                    else:
                        self.msleep(20)
                    continue

                fail_count = 0
                should_emit = False
                with self._lock:
                    self._latest_frame = norm_frame
                    if not self._signal_pending:
                        self._signal_pending = True
                        should_emit = True

                if should_emit:
                    self.frame_available.emit()
        finally:
            if cap is not None:
                cap.release()


class ExtremumTracker:
    """
    Stabilizes min/max coordinates and temperatures against noise using
    threshold hysteresis (against avg_temp) and hotspot jump protection with
    competing-peak persistence hysteresis. Retains full floating-point precision internally.
    """

    def __init__(
        self,
        window_size: int = 8,
        hysteresis: float = 0.4,
        jump_thresh: float = 20.0,
        jump_margin: float = 0.2,
        jump_confirm_frames: int = 3,
    ):
        self.window_size = max(1, int(window_size))
        self.hysteresis = max(0.0, float(hysteresis))
        self.jump_thresh = max(1.0, float(jump_thresh))
        self.jump_margin = max(0.0, float(jump_margin))
        self.jump_confirm_frames = max(1, int(jump_confirm_frames))
        self.samples = []
        self.active = False
        self._cand_jump_samples = []

    def _smoothed_state(self):
        arr = np.asarray(self.samples, dtype=np.float64)
        smooth_col = int(round(float(np.mean(arr[:, 0]))))
        smooth_row = int(round(float(np.mean(arr[:, 1]))))
        smooth_temp = float(np.mean(arr[:, 2]))
        return smooth_col, smooth_row, smooth_temp

    def update(self, col: int, row: int, temp_val: float, avg_temp: float, threshold: float, mode: str = "max"):
        if mode == "max":
            enter_cond = temp_val > (avg_temp + threshold)
            stay_cond = temp_val > (avg_temp + max(0.0, threshold - self.hysteresis))
        else:
            enter_cond = temp_val < (avg_temp - threshold)
            stay_cond = temp_val < (avg_temp - max(0.0, threshold - self.hysteresis))

        if not self.active:
            if not enter_cond:
                return None
            self.active = True
        else:
            if not stay_cond:
                self.active = False
                self.samples.clear()
                self._cand_jump_samples.clear()
                return None

        if self.samples:
            prev_col, prev_row, _ = self.samples[-1]
            if math.hypot(float(col) - prev_col, float(row) - prev_row) > self.jump_thresh:
                ref_temp = float(np.mean([s[2] for s in self.samples]))
                beats_margin = (
                    (temp_val >= ref_temp + self.jump_margin)
                    if mode == "max"
                    else (temp_val <= ref_temp - self.jump_margin)
                )
                if beats_margin:
                    self.samples.clear()
                    self._cand_jump_samples.clear()
                else:
                    if self._cand_jump_samples:
                        c_col, c_row, _ = self._cand_jump_samples[-1]
                        if math.hypot(float(col) - c_col, float(row) - c_row) > self.jump_thresh:
                            self._cand_jump_samples.clear()
                    self._cand_jump_samples.append((float(col), float(row), float(temp_val)))
                    if len(self._cand_jump_samples) >= self.jump_confirm_frames:
                        self.samples = list(self._cand_jump_samples)
                        self._cand_jump_samples.clear()
                        return self._smoothed_state()
                    return self._smoothed_state()
            else:
                self._cand_jump_samples.clear()

        self.samples.append((float(col), float(row), float(temp_val)))
        if len(self.samples) > self.window_size:
            self.samples.pop(0)

        return self._smoothed_state()

    def reset(self):
        self.active = False
        self.samples.clear()
        self._cand_jump_samples.clear()


class ScaleBoundsController:
    """
    Debounces integer colorbar bounds using consistent directional shift over `confirm_frames`
    (accelerated to `fast_confirm_frames` on large jumps >= `fast_jump_c`),
    preventing oscillation lockups while supporting manual scale locking and bound shifting.
    """

    def __init__(self, confirm_frames: int = 25, fast_confirm_frames: int = 4, fast_jump_c: int = 5):
        self.confirm_frames = max(1, int(confirm_frames))
        self.fast_confirm_frames = max(1, int(fast_confirm_frames))
        self.fast_jump_c = max(1, int(fast_jump_c))
        self.locked = False

        self.t_min_int = None
        self.t_max_int = None

        self._cand_max_dir = 0
        self._cand_max_count = 0
        self._cand_max_vals = []

        self._cand_min_dir = 0
        self._cand_min_count = 0
        self._cand_min_vals = []

    def reset(self):
        if self.locked:
            return
        self.t_min_int = None
        self.t_max_int = None
        self._cand_max_dir = 0
        self._cand_max_count = 0
        self._cand_max_vals.clear()
        self._cand_min_dir = 0
        self._cand_min_count = 0
        self._cand_min_vals.clear()

    def set_locked(self, locked: bool):
        self.locked = bool(locked)
        if not self.locked:
            self._cand_max_dir = 0
            self._cand_max_count = 0
            self._cand_max_vals.clear()
            self._cand_min_dir = 0
            self._cand_min_count = 0
            self._cand_min_vals.clear()

    def adjust_locked(self, shift_c: int = 0, widen_c: int = 0):
        if not self.locked or self.t_min_int is None or self.t_max_int is None:
            return
        new_min = int(self.t_min_int) + int(shift_c) - int(widen_c)
        new_max = int(self.t_max_int) + int(shift_c) + int(widen_c)
        if new_max <= new_min:
            if widen_c < 0:
                return
            new_max = new_min + 1
        self.t_min_int = new_min
        self.t_max_int = new_max

    def update(self, max_state, min_state, frame_max_c: float, frame_min_c: float):
        if self.locked and self.t_min_int is not None and self.t_max_int is not None:
            return self.t_min_int, self.t_max_int

        max_ref = float(max_state[2]) if max_state is not None else float(frame_max_c)
        min_ref = float(min_state[2]) if min_state is not None else float(frame_min_c)

        target_max = int(math.ceil(max_ref + 0.5))
        target_min = int(math.floor(min_ref - 0.5))
        if target_max <= target_min:
            target_max = target_min + 1

        if self.t_max_int is None or self.t_min_int is None:
            self.t_min_int = target_min
            self.t_max_int = target_max
            return self.t_min_int, self.t_max_int

        if target_max != self.t_max_int:
            direction = 1 if target_max > self.t_max_int else -1
            if self._cand_max_dir == direction:
                self._cand_max_count += 1
                self._cand_max_vals.append(target_max)
            else:
                self._cand_max_dir = direction
                self._cand_max_count = 1
                self._cand_max_vals = [target_max]

            req_frames = (
                self.fast_confirm_frames
                if abs(target_max - self.t_max_int) >= self.fast_jump_c
                else self.confirm_frames
            )
            if self._cand_max_count >= req_frames:
                self.t_max_int = int(round(float(np.median(self._cand_max_vals))))
                self._cand_max_dir = 0
                self._cand_max_count = 0
                self._cand_max_vals.clear()
        else:
            self._cand_max_dir = 0
            self._cand_max_count = 0
            self._cand_max_vals.clear()

        if target_min != self.t_min_int:
            direction = 1 if target_min > self.t_min_int else -1
            if self._cand_min_dir == direction:
                self._cand_min_count += 1
                self._cand_min_vals.append(target_min)
            else:
                self._cand_min_dir = direction
                self._cand_min_count = 1
                self._cand_min_vals = [target_min]

            req_frames = (
                self.fast_confirm_frames
                if abs(target_min - self.t_min_int) >= self.fast_jump_c
                else self.confirm_frames
            )
            if self._cand_min_count >= req_frames:
                self.t_min_int = int(round(float(np.median(self._cand_min_vals))))
                self._cand_min_dir = 0
                self._cand_min_count = 0
                self._cand_min_vals.clear()
        else:
            self._cand_min_dir = 0
            self._cand_min_count = 0
            self._cand_min_vals.clear()

        if self.t_max_int <= self.t_min_int:
            self.t_max_int = self.t_min_int + 1

        return self.t_min_int, self.t_max_int


class TemporalTempFilter:
    """
    Motion-aware temporal EMA filter whose low-change knee adapts to measured sensor noise
    instead of using a coarse fixed 0.30 C threshold, reducing smearing on slow thermal drifts.
    """

    def __init__(self, num_frames: int = 2, alpha_fast: float = 0.85, delta_thresh: float = 2.0):
        self.num_frames = nearest_temporal_preset(num_frames)
        self.alpha_fast = float(alpha_fast)
        self.delta_thresh = max(0.5, float(delta_thresh))
        self.state = None

    def set_frames(self, num_frames: int):
        new_val = nearest_temporal_preset(num_frames)
        if new_val != self.num_frames:
            self.num_frames = new_val
            if self.num_frames == 1:
                self.state = None

    def shift_state(self, delta_c: float):
        if self.state is not None:
            self.state = (self.state + np.float32(delta_c)).astype(np.float32)

    @property
    def alpha_static(self) -> float:
        if self.num_frames <= 1:
            return 1.0
        return 2.0 / (self.num_frames + 1.0)

    def update(self, temp_frame: np.ndarray, noise_sigma: float = 0.05) -> np.ndarray:
        cur = temp_frame.astype(np.float32, copy=False)
        if self.num_frames <= 1:
            self.state = None
            return cur.copy()

        if self.state is None or self.state.shape != cur.shape:
            self.state = cur.copy()
            return self.state.copy()

        diff = np.abs(cur - self.state)
        low_knee = max(0.06, min(0.30, 2.5 * float(noise_sigma)))
        ramp = np.clip((diff - low_knee) / max(0.15, self.delta_thresh - low_knee), 0.0, 1.0)
        weights = (self.alpha_static + (self.alpha_fast - self.alpha_static) * ramp).astype(np.float32)
        self.state = (1.0 - weights) * self.state + weights * cur
        return self.state.copy()

    def reset(self):
        self.state = None


# ---------------------------------------------------------------------------
# 3.2: 1-POINT USER NUC + WAVELET-FFT DESTRIPING (SENSOR-NATIVE)
# ---------------------------------------------------------------------------
class UserNucCalibrator:
    """
    Captures a 32-frame uniform flat-field reference (e.g. lens cap) in sensor-native
    coordinates (192x256), removes residual FPN offsets and dead/hot outlier pixels,
    and optionally persists the NUC map to disk.
    """

    def __init__(self, nuc_path: str = None, enabled: bool = True):
        self.nuc_path = nuc_path
        self.enabled = bool(enabled)
        self.offset_map = None
        self.bad_mask = None
        self.capturing = False
        self._accum = None
        self._count = 0
        if self.nuc_path:
            self._load()

    def _load(self):
        try:
            if self.nuc_path and os.path.isfile(self.nuc_path):
                with np.load(self.nuc_path) as data:
                    off = data["offset_map"].astype(np.float32)
                    bad = data["bad_mask"].astype(bool)
                    if off.shape == (SENSOR_H, SENSOR_W) and bad.shape == (SENSOR_H, SENSOR_W):
                        self.offset_map = off
                        self.bad_mask = bad
        except Exception:
            self.offset_map = None
            self.bad_mask = None

    def _save(self):
        if not self.nuc_path or self.offset_map is None or self.bad_mask is None:
            return
        try:
            parent = os.path.dirname(self.nuc_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{self.nuc_path}.npz.tmp"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, offset_map=self.offset_map, bad_mask=self.bad_mask)
            os.replace(tmp, self.nuc_path)
        except Exception:
            pass

    @property
    def has_map(self) -> bool:
        return self.offset_map is not None

    @property
    def progress_str(self) -> str:
        if self.capturing:
            return f"CAP {self._count}/{NUC_CAPTURE_FRAMES}"
        if not self.has_map:
            return "NONE"
        return "ON" if self.enabled else "OFF"

    def start_capture(self):
        self.capturing = True
        self._accum = np.zeros((SENSOR_H, SENSOR_W), dtype=np.float64)
        self._count = 0

    def feed_raw_frame(self, raw_sensor_temp: np.ndarray) -> bool:
        """Feeds one sensor-native frame during capture. Returns True on completion."""
        if not self.capturing or self._accum is None:
            return False
        if raw_sensor_temp.shape != (SENSOR_H, SENSOR_W):
            return False

        self._accum += raw_sensor_temp.astype(np.float64)
        self._count += 1
        if self._count >= NUC_CAPTURE_FRAMES:
            mean_map = self._accum / float(self._count)
            med = float(np.median(mean_map))
            offset = (mean_map - med).astype(np.float32)
            bad = np.abs(offset) > 3.0
            offset[bad] = 0.0
            self.offset_map = offset
            self.bad_mask = bad
            self.enabled = True
            self.capturing = False
            self._accum = None
            self._save()
            return True
        return False

    def apply(self, raw_sensor_temp: np.ndarray) -> np.ndarray:
        if not self.enabled or self.offset_map is None:
            return raw_sensor_temp
        if raw_sensor_temp.shape != self.offset_map.shape:
            return raw_sensor_temp

        out = (raw_sensor_temp - self.offset_map).astype(np.float32, copy=False)
        if self.bad_mask is not None and np.any(self.bad_mask):
            med = cv2.medianBlur(out, 3)
            out = out.copy()
            out[self.bad_mask] = med[self.bad_mask]
        return out


def _haar_dwt2(arr: np.ndarray):
    a = arr[0::2, 0::2]
    b = arr[0::2, 1::2]
    c = arr[1::2, 0::2]
    d = arr[1::2, 1::2]
    ll = 0.5 * (a + b + c + d)
    lh = 0.5 * (a + b - c - d)
    hl = 0.5 * (a - b + c - d)
    hh = 0.5 * (a - b - c + d)
    return ll, lh, hl, hh


def _haar_idwt2(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray) -> np.ndarray:
    h2, w2 = ll.shape
    out = np.empty((h2 * 2, w2 * 2), dtype=np.float32)
    out[0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[0::2, 1::2] = 0.5 * (ll + lh - hl - hh)
    out[1::2, 0::2] = 0.5 * (ll - lh + hl - hh)
    out[1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out


def apply_wavelet_fft_destripe(
    temp_sensor: np.ndarray,
    levels: int = 3,
    sigma_bins: float = 1.25,
    max_delta_c: float = 0.30,
) -> np.ndarray:
    """
    Münch-style 2D Haar Wavelet-FFT destriping in pure NumPy.
    Damps low-frequency column (HL) and row (LH) readout FPN stripes while
    clamping per-pixel correction to +/-`max_delta_c` to protect real scene edges.
    """
    src = temp_sensor.astype(np.float32, copy=False)
    h, w = src.shape[:2]
    mult = 1 << max(1, int(levels))
    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult
    work = cv2.copyMakeBorder(src, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101) if (pad_h or pad_w) else src

    coeffs = []
    cur = work
    for _ in range(levels):
        ll, lh, hl, hh = _haar_dwt2(cur)

        # Vertical stripes live in HL (constant along axis 0)
        fy = np.arange(hl.shape[0] // 2 + 1, dtype=np.float32)
        notch_y = (1.0 - np.exp(-(fy * fy) / (2.0 * sigma_bins * sigma_bins))).astype(np.float32)
        f_hl = np.fft.rfft(hl, axis=0)
        hl_clean = np.fft.irfft(f_hl * notch_y[:, None], n=hl.shape[0], axis=0).astype(np.float32)

        # Horizontal stripes live in LH (constant along axis 1)
        fx = np.arange(lh.shape[1] // 2 + 1, dtype=np.float32)
        notch_x = (1.0 - np.exp(-(fx * fx) / (2.0 * sigma_bins * sigma_bins))).astype(np.float32)
        f_lh = np.fft.rfft(lh, axis=1)
        lh_clean = np.fft.irfft(f_lh * notch_x[None, :], n=lh.shape[1], axis=1).astype(np.float32)

        coeffs.append((lh_clean, hl_clean, hh))
        cur = ll

    for lh_c, hl_c, hh_c in reversed(coeffs):
        cur = _haar_idwt2(cur, lh_c, hl_c, hh_c)

    reconstructed = cur[:h, :w]
    delta = np.clip(reconstructed - src, -float(max_delta_c), float(max_delta_c))
    return (src + delta).astype(np.float32)


# ---------------------------------------------------------------------------
# 3.3: 2X MULTI-FRAME SUPER-RESOLUTION & WIENER PSF DECONVOLUTION
# ---------------------------------------------------------------------------
class SuperResAccumulator:
    """
    Incremental 2X sub-pixel Multi-Frame Super-Resolution (MFSR) engine.
    Aligns pre-temporal cleaned temperature frames via ECC (Euclidean sub-pixel warp)
    and splats samples onto a 2X grid (Drizzle) with adaptive local decay for slow changes.
    """

    def __init__(self):
        self.ref_norm = None
        self.hr_sum = None
        self.hr_weight = None
        self.shape_lr = None
        self.frame_count = 0

    def reset(self):
        self.ref_norm = None
        self.hr_sum = None
        self.hr_weight = None
        self.shape_lr = None
        self.frame_count = 0

    @staticmethod
    def _normalize_for_ecc(img: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(img, (1.0, 99.0))
        span = max(0.5, float(hi - lo))
        return np.clip((img - float(lo)) / span, 0.0, 1.0).astype(np.float32)

    def _init_from_frame(self, cur: np.ndarray, cur_norm: np.ndarray):
        h, w = cur.shape[:2]
        self.shape_lr = (h, w)
        self.ref_norm = cur_norm
        self.hr_sum = np.zeros((h * 2, w * 2), dtype=np.float32)
        self.hr_weight = np.zeros((h * 2, w * 2), dtype=np.float32)
        self.hr_sum[0::2, 0::2] = cur
        self.hr_weight[0::2, 0::2] = 1.0
        self.frame_count = 1

    def update(self, temp_frame: np.ndarray, noise_sigma: float = 0.05) -> np.ndarray:
        cur = temp_frame.astype(np.float32, copy=False)
        h, w = cur.shape[:2]
        cur_norm = self._normalize_for_ecc(cur)

        if self.hr_sum is None or self.shape_lr != (h, w) or self.ref_norm is None:
            self._init_from_frame(cur, cur_norm)
            return cv2.resize(cur, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        warp = np.eye(2, 3, dtype=np.float32)
        scene_std = float(np.std(cur))
        aligned_ok = True

        if scene_std >= 0.08:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1e-3)
            try:
                cc, warp = cv2.findTransformECC(
                    self.ref_norm,
                    cur_norm,
                    warp,
                    cv2.MOTION_EUCLIDEAN,
                    criteria,
                )
                dx = float(warp[0, 2])
                dy = float(warp[1, 2])
                ang = abs(math.atan2(float(warp[1, 0]), float(warp[0, 0])))
                if cc < 0.65 or math.hypot(dx, dy) > 8.0 or ang > 0.09:
                    aligned_ok = False
            except cv2.error:
                aligned_ok = False

        if not aligned_ok:
            self._init_from_frame(cur, cur_norm)
            return cv2.resize(cur, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        hr_w, hr_h = w * 2, h * 2
        sparse_t = np.zeros((hr_h, hr_w), dtype=np.float32)
        sparse_w = np.zeros((hr_h, hr_w), dtype=np.float32)
        sparse_t[0::2, 0::2] = cur
        sparse_w[0::2, 0::2] = 1.0

        warp_hr = warp.copy()
        warp_hr[:, 2] *= 2.0
        warp_flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP

        warped_t = cv2.warpAffine(
            sparse_t, warp_hr, (hr_w, hr_h), flags=warp_flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        warped_w = cv2.warpAffine(
            sparse_w, warp_hr, (hr_w, hr_h), flags=warp_flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        hit = warped_w > 0.05
        has_prev = self.hr_weight > 1e-3
        prev_est = self.hr_sum / np.maximum(self.hr_weight, 1e-3)
        cur_sample = warped_t / np.maximum(warped_w, 1e-3)
        diff = np.where(hit & has_prev, np.abs(cur_sample - prev_est), 0.0)

        chg_thresh = max(0.35, 4.0 * float(noise_sigma))
        ramp = np.clip((diff - chg_thresh) / max(0.25, 2.0 - chg_thresh), 0.0, 1.0)
        decay_map = np.where(hit, 0.92 - 0.67 * ramp, 0.96).astype(np.float32)

        self.hr_sum = self.hr_sum * decay_map + warped_t
        self.hr_weight = self.hr_weight * decay_map + warped_w
        self.frame_count = min(999, self.frame_count + 1)

        cur_aligned_lr = cv2.warpAffine(
            cur, warp, (w, h), flags=warp_flags, borderMode=cv2.BORDER_REPLICATE
        )
        fallback_hr = cv2.resize(cur_aligned_lr, (hr_w, hr_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        valid = self.hr_weight >= 1e-3
        return np.where(valid, self.hr_sum / np.maximum(self.hr_weight, 1e-3), fallback_hr).astype(np.float32)


class WienerDeconvCache:
    """
    Caches padded Gaussian PSF + Laplacian OTF for fast Laplacian-regularized
    Wiener deconvolution in frequency domain, with local anti-ringing clamping.
    """

    def __init__(self):
        self._key = None
        self._h_conj = None
        self._h_mag2 = None
        self._lap_mag2 = None

    def _get_otf(self, ph: int, pw: int, sigma_psf: float):
        key = (int(ph), int(pw), round(float(sigma_psf), 3))
        if key == self._key and self._h_conj is not None:
            return self._h_conj, self._h_mag2, self._lap_mag2

        # Centered Gaussian PSF rolled so peak sits at (0, 0) for zero-phase FFT
        yy = np.fft.fftfreq(ph)[:, None] * ph
        xx = np.fft.fftfreq(pw)[None, :] * pw
        psf = np.exp(-0.5 * (xx * xx + yy * yy) / max(1e-4, sigma_psf * sigma_psf)).astype(np.float32)
        psf /= np.sum(psf)
        h_otf = np.fft.rfft2(psf)

        lap = np.zeros((ph, pw), dtype=np.float32)
        lap[0, 0] = -4.0
        lap[0, 1] = 1.0
        lap[0, -1] = 1.0
        lap[1, 0] = 1.0
        lap[-1, 0] = 1.0
        l_otf = np.fft.rfft2(lap)

        self._key = key
        self._h_conj = np.conj(h_otf)
        self._h_mag2 = (h_otf.real * h_otf.real + h_otf.imag * h_otf.imag).astype(np.float32)
        self._lap_mag2 = (l_otf.real * l_otf.real + l_otf.imag * l_otf.imag).astype(np.float32)
        return self._h_conj, self._h_mag2, self._lap_mag2

    def apply(
        self,
        temp_img: np.ndarray,
        strength: float,
        noise_sigma: float = 0.04,
        hr_factor: float = 1.0,
    ) -> np.ndarray:
        s = max(0.0, min(1.0, float(strength)))
        if s <= 1e-4:
            return temp_img

        src = temp_img.astype(np.float32, copy=False)
        h, w = src.shape[:2]
        pad = 16
        padded = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        ph, pw = padded.shape[:2]

        mean_val = float(np.mean(padded, dtype=np.float64))
        centered = padded - mean_val

        sigma_psf = 0.65 * float(hr_factor)
        h_conj, h_mag2, lap_mag2 = self._get_otf(ph, pw, sigma_psf)

        lam = max(0.008, (0.075 - 0.060 * s)) + 0.15 * max(0.0, float(noise_sigma) - 0.03)
        denom = h_mag2 + np.float32(lam) * lap_mag2 + 1e-6
        deconv_pad = np.fft.irfft2(np.fft.rfft2(centered) * (h_conj / denom), s=(ph, pw)).astype(np.float32)
        deconv = deconv_pad[pad : pad + h, pad : pad + w] + mean_val

        # Anti-ringing clamp against local 3x3 neighborhood bounds
        kernel = np.ones((3, 3), dtype=np.uint8)
        lmin = cv2.erode(src, kernel)
        lmax = cv2.dilate(src, kernel)
        margin = 0.15 * (lmax - lmin)
        return np.clip(deconv, lmin - margin, lmax + margin).astype(np.float32)


def apply_bilateral_3x3_temp(temp_frame: np.ndarray, sigma_temp: float = 0.25) -> np.ndarray:
    """Edge-preserving 3x3 bilateral filter on temperature matrix (visualization branch)."""
    src = temp_frame.astype(np.float32, copy=False)
    return cv2.bilateralFilter(src, d=3, sigmaColor=float(sigma_temp), sigmaSpace=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topdon TC001 Thermal Camera Viewer")
    parser.add_argument("--device", type=str, default="0", help="V4L2 device index or path (e.g. 0 or /dev/video0)")
    parser.add_argument("--scale", type=float, default=None, help="Display scale multiplier (2.0..5.0)")
    parser.add_argument("--colormap", type=int, default=None, help="Initial colormap index (0..10)")
    parser.add_argument("--blur", type=float, default=None, help="Initial visual-only blur level (0.0..2.0 step 0.5)")
    parser.add_argument("--contrast", type=float, default=None, help="Initial visual contrast alpha (0.1..3.0)")
    parser.add_argument("--gamma", type=float, default=None, help="Initial visual gamma (0.4..2.2, default 1.0)")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270, -90], default=None, help="Initial image rotation in degrees")
    parser.add_argument("--flip-h", dest="flip_h", action="store_true", default=None, help="Mirror image horizontally")
    parser.add_argument("--no-flip-h", dest="flip_h", action="store_false", default=None, help="Disable horizontal mirror")
    parser.add_argument("--flip-v", dest="flip_v", action="store_true", default=None, help="Mirror image vertically")
    parser.add_argument("--no-flip-v", dest="flip_v", action="store_false", default=None, help="Disable vertical mirror")
    parser.add_argument("--markers", dest="markers_enabled", action="store_true", default=None, help="Start with min/max markers shown")
    parser.add_argument("--no-markers", dest="markers_enabled", action="store_false", default=None, help="Start with min/max markers hidden")
    parser.add_argument("--line-profile", dest="profile_enabled", action="store_true", default=None, help="Start with A->P profile shown")
    parser.add_argument("--no-line-profile", dest="profile_enabled", action="store_false", default=None, help="Start with A->P profile hidden")
    parser.add_argument("--track-window", type=int, default=8, help="Frames window for min/max marker stabilization")
    parser.add_argument(
        "--temp-frames",
        type=int,
        default=None,
        help="Temporal denoise averaging frames (1=OFF, 2, 3, 4, 8, 16, 32, 64, 128, 256)",
    )
    parser.add_argument("--cal-offset", type=float, default=None, help="Calibration temperature offset in C (-10.0..+10.0)")
    parser.add_argument("--kelvin", dest="use_kelvin", action="store_true", default=None, help="Display temperatures in Kelvin")
    parser.add_argument("--celsius", dest="use_kelvin", action="store_false", default=None, help="Display temperatures in Celsius")
    parser.add_argument("--emissivity", type=float, default=None, help="Target surface emissivity (0.10..1.00)")
    parser.add_argument("--t-refl", type=float, default=None, help="Reflected ambient temperature in Celsius")
    parser.add_argument("--iso-mode", type=str, default=None, choices=ISOTHERM_MODES, help="Initial isotherm mode: off, above, or band")
    parser.add_argument("--iso-temp", type=float, default=None, help="Initial isotherm temperature in Celsius")
    parser.add_argument("--iso-band", type=float, default=None, help="Half-width in C/K for band isotherm (+/-)")
    parser.add_argument("--alarm", dest="iso_alarm", action="store_true", default=None, help="Enable isotherm alarm in ABOVE mode")
    parser.add_argument("--no-alarm", dest="iso_alarm", action="store_false", default=None, help="Disable isotherm alarm")
    parser.add_argument("--bilateral", dest="bilateral_enabled", action="store_true", default=None, help="Enable 3x3 visual bilateral filter")
    parser.add_argument("--no-bilateral", dest="bilateral_enabled", action="store_false", default=None, help="Disable 3x3 visual bilateral filter")
    parser.add_argument(
        "--bilateral-temp-sigma",
        type=float,
        default=None,
        help="Temperature sigma in C for visual 3x3 bilateral filter",
    )
    parser.add_argument("--destripe", dest="destripe_enabled", action="store_true", default=None, help="Enable Wavelet-FFT destriping")
    parser.add_argument("--no-destripe", dest="destripe_enabled", action="store_false", default=None, help="Disable Wavelet-FFT destriping")
    parser.add_argument("--nuc", dest="nuc_enabled", action="store_true", default=None, help="Enable saved 1-point user NUC if present")
    parser.add_argument("--no-nuc", dest="nuc_enabled", action="store_false", default=None, help="Disable 1-point user NUC")
    parser.add_argument("--dde", dest="dde_mode", type=str, choices=DDE_MODES, default=None, help="Detail enhancement mode: off, dde, dde_phe, or dde_stat")
    parser.add_argument("--dde-strength", type=float, default=None, help="DDE detail boost strength (0.5..3.0)")
    parser.add_argument("--deconv", dest="deconv_strength", type=float, default=None, help="Wiener PSF deconvolution strength (0.0..1.0)")
    parser.add_argument("--mfsr", dest="mfsr_enabled", action="store_true", default=None, help="Start with 2X multi-frame super-resolution enabled")
    parser.add_argument("--no-mfsr", dest="mfsr_enabled", action="store_false", default=None, help="Start with 2X multi-frame super-resolution disabled")
    parser.add_argument("--colorbar", dest="colorbar_enabled", action="store_true", default=None, help="Start with right colorbar panel shown")
    parser.add_argument("--no-colorbar", dest="colorbar_enabled", action="store_false", default=None, help="Start with right colorbar panel hidden")
    parser.add_argument("--hud", dest="hud", action="store_true", default=None, help="Start with left HUD panel shown")
    parser.add_argument("--no-hud", dest="hud", action="store_false", default=None, help="Start with left HUD panel hidden")
    parser.add_argument("--clean-snap", action="store_true", help="Also save a HUD-free PNG on snapshot")
    parser.add_argument("--no-csv", action="store_true", help="Do not export .csv temperature matrix on snapshot")
    parser.add_argument("--no-meta", action="store_true", help="Do not export .json metadata on snapshot")
    parser.add_argument("--no-profile", action="store_true", help="Do not load or save the JSON config profile")
    parser.add_argument(
        "--config",
        "--profile",
        dest="profile_path",
        type=str,
        default=PROFILE_PATH,
        help=f"Path to JSON config/profile file (default: {PROFILE_PATH})",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=DEFAULT_OUTDIR,
        help=f"Directory for snapshots and recordings (default: {DEFAULT_OUTDIR})",
    )
    return parser.parse_args()


def merge_profile_and_args(args: argparse.Namespace, profile_path: str) -> dict:
    cfg = dict(DEFAULT_PROFILE) if args.no_profile else load_user_profile(profile_path)
    for key in DEFAULT_PROFILE:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.rotate is not None:
        cfg["rotation_deg"] = normalize_rotation_deg(args.rotate)
    return cfg


def print_terminal_help(save_dir: str, profile_path: str, no_profile: bool):
    print("\n=== TOPDON TC001 VIEWER - HOTKEYS (US QWERTY) ===")
    for line in KEYBINDINGS_LINES:
        print(f"  {line}")
    print("  LMB         : SET ANCHOR POINT A / CLICK [COPY] IN HUD TO COPY PATH")
    print("  RMB         : CLEAR ANCHOR POINT A")
    print("  SHIFT + LMB : DRAG ROI BOX (MIN / AVG / MAX)")
    print("  SHIFT + RMB : CLEAR ROI BOX")
    print(f"  SAVE PATH   : {save_dir}")
    print(f"  CONFIG PATH : {profile_path}{' (DISABLED)' if no_profile else ''}")
    print("================================================\n")


# ---------------------------------------------------------------------------
# STAGE 1 & 2: RAW DATA DECODING, ORIENTATION, EMISSIVITY & CALIBRATION
# ---------------------------------------------------------------------------
def raw_to_celsius(raw_values: np.ndarray) -> np.ndarray:
    return (raw_values / 64.0) - 273.15


def parse_raw_temp_frame(thdata: np.ndarray) -> np.ndarray:
    lo = thdata[..., 0].astype(np.uint16)
    hi = thdata[..., 1].astype(np.uint16)
    raw_frame = (hi << 8) | lo
    return raw_to_celsius(raw_frame.astype(np.float32))


def apply_orientation(temp_frame: np.ndarray, rotation_deg: int, flip_h: bool, flip_v: bool) -> np.ndarray:
    out = temp_frame
    rot = normalize_rotation_deg(rotation_deg)
    if rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if flip_h and flip_v:
        out = cv2.flip(out, -1)
    elif flip_h:
        out = cv2.flip(out, 1)
    elif flip_v:
        out = cv2.flip(out, 0)
    return np.ascontiguousarray(out)


def transform_matrix_screen(arr: np.ndarray, op: str) -> np.ndarray:
    if arr is None:
        return None
    if op == "rot90":
        return np.ascontiguousarray(cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE))
    if op == "rot270":
        return np.ascontiguousarray(cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE))
    if op == "rot180":
        return np.ascontiguousarray(cv2.rotate(arr, cv2.ROTATE_180))
    if op == "fliph":
        return np.ascontiguousarray(cv2.flip(arr, 1))
    if op == "flipv":
        return np.ascontiguousarray(cv2.flip(arr, 0))
    return arr


def transform_point_screen(pt, w: int, h: int, op: str):
    if pt is None:
        return None
    x, y = int(pt[0]), int(pt[1])
    if op == "rot90":
        return (h - 1 - y, x)
    if op == "rot270":
        return (y, w - 1 - x)
    if op == "rot180":
        return (w - 1 - x, h - 1 - y)
    if op == "fliph":
        return (w - 1 - x, y)
    if op == "flipv":
        return (x, h - 1 - y)
    return (x, y)


def transform_rect_screen(rect, w: int, h: int, op: str):
    if rect is None:
        return None
    x0, y0, x1, y1 = rect
    p1 = transform_point_screen((x0, y0), w, h, op)
    p2 = transform_point_screen((x1 - 1, y1 - 1), w, h, op)
    return (
        min(p1[0], p2[0]),
        min(p1[1], p2[1]),
        max(p1[0], p2[0]) + 1,
        max(p1[1], p2[1]) + 1,
    )


def apply_emissivity_correction(apparent_c: np.ndarray, emissivity: float, t_refl_c: float) -> np.ndarray:
    eps = max(0.10, min(1.00, float(emissivity)))
    if eps >= 0.999:
        return apparent_c

    t_app_k = np.maximum(apparent_c.astype(np.float64) + KELVIN_OFFSET, 1.0)
    t_refl_k4 = (float(t_refl_c) + KELVIN_OFFSET) ** 4
    rad_obj = (np.power(t_app_k, 4) - (1.0 - eps) * t_refl_k4) / eps
    rad_obj = np.maximum(rad_obj, 1.0)
    return (np.power(rad_obj, 0.25) - KELVIN_OFFSET).astype(np.float32)


# ---------------------------------------------------------------------------
# STAGE 5: DATA & METROLOGY CALCULATIONS (CLEAN RADIOMETRIC MATRIX)
# ---------------------------------------------------------------------------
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


def save_snapshot(
    outdir: str,
    temp_matrix: np.ndarray,
    visual_image: np.ndarray,
    clean_image: np.ndarray = None,
    sr_matrix: np.ndarray = None,
    export_csv: bool = True,
    metadata: dict = None,
):
    try:
        os.makedirs(outdir, exist_ok=True)
        stamp_folder = time.strftime("%Y_%m_%d_%H%M%S")
        stamp_file = time.strftime("%Y%m%d-%H%M%S")
        suffix = ""
        idx = 0

        while True:
            folder_name = f"Snapshot_{stamp_folder}{suffix}"
            target_dir = os.path.join(outdir, folder_name)
            try:
                os.makedirs(target_dir, exist_ok=False)
                break
            except FileExistsError:
                idx += 1
                suffix = f"_{idx:02d}"

        file_prefix = f"TC001_{stamp_file}{suffix}"
        npy_path = os.path.join(target_dir, f"{file_prefix}.npy")
        png_path = os.path.join(target_dir, f"{file_prefix}.png")
        csv_path = os.path.join(target_dir, f"{file_prefix}.csv")
        meta_path = os.path.join(target_dir, f"{file_prefix}.json")

        np.save(npy_path, temp_matrix.astype(np.float32))
        if sr_matrix is not None:
            sr_path = os.path.join(target_dir, f"{file_prefix}_sr2x.npy")
            np.save(sr_path, sr_matrix.astype(np.float32))
        if export_csv:
            np.savetxt(csv_path, temp_matrix.astype(np.float32), fmt="%.2f", delimiter=",")
        if metadata is not None:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(metadata, fh, indent=2)
        if not cv2.imwrite(png_path, visual_image):
            return False, "WRITE ERR"
        if clean_image is not None:
            clean_path = os.path.join(target_dir, f"{file_prefix}_clean.png")
            cv2.imwrite(clean_path, clean_image)

        return True, time.strftime("%H:%M:%S")
    except Exception:
        return False, "SAVE ERR"


# ---------------------------------------------------------------------------
# STAGE 6: VISUALIZATION, DDE/PHE/STAT, ISOTHERM, LINE PROFILE, HUD & COLORBAR
# ---------------------------------------------------------------------------
def apply_contrast_gamma_f32(norm_f32: np.ndarray, contrast: float, gamma: float = 1.0) -> np.ndarray:
    out = norm_f32
    if abs(gamma - 1.0) > 1e-6:
        out = np.power(np.clip(out, 0.0, 1.0), 1.0 / float(gamma))
    if abs(contrast - 1.0) > 1e-6:
        out = np.clip((out - 0.5) * float(contrast) + 0.5, 0.0, 1.0)
    return out


def temp_to_norm_f32(
    temp_frame: np.ndarray,
    t_min_int: int,
    t_max_int: int,
    contrast: float = 1.0,
    gamma: float = 1.0,
) -> np.ndarray:
    span = float(max(1, t_max_int - t_min_int))
    norm = (temp_frame.astype(np.float32) - float(t_min_int)) / span
    norm = np.clip(norm, 0.0, 1.0)
    return apply_contrast_gamma_f32(norm, contrast, gamma)


def fast_guided_filter_self(src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Self-guided edge-preserving smoothing via O(N) OpenCV boxFilter (no contrib needed)."""
    k = max(3, int(radius) * 2 + 1)
    mean_i = cv2.boxFilter(src, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    mean_ii = cv2.boxFilter(src * src, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    var_i = np.maximum(0.0, mean_ii - mean_i * mean_i)
    a = var_i / (var_i + float(eps))
    b = (1.0 - a) * mean_i
    mean_a = cv2.boxFilter(a, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    mean_b = cv2.boxFilter(b, -1, (k, k), borderType=cv2.BORDER_REFLECT_101)
    return (mean_a * src + mean_b).astype(np.float32)


def plateau_histogram_equalize_f32(
    base_lin: np.ndarray,
    plateau_ratio: float = 0.02,
    bins: int = 256,
) -> np.ndarray:
    """
    FLIR-style Plateau Histogram Equalization on normalized [0, 1] base layer.
    Caps populated histogram bins so large flat backgrounds do not starve faint details.
    """
    clipped = np.clip(base_lin, 0.0, 1.0)
    hist, _ = np.histogram(clipped, bins=bins, range=(0.0, 1.0))
    cap = max(1.0, float(plateau_ratio) * float(clipped.size))
    hist_capped = np.minimum(hist.astype(np.float64), cap)
    total = float(np.sum(hist_capped))
    if total <= 1e-6:
        return clipped

    cdf = np.cumsum(hist_capped) / total
    cdf = np.concatenate(([0.0], cdf))
    scaled = clipped * float(bins)
    idx0 = np.clip(np.floor(scaled).astype(np.int32), 0, bins - 1)
    frac = scaled - idx0
    eq = cdf[idx0] * (1.0 - frac) + cdf[idx0 + 1] * frac
    return np.clip(eq.astype(np.float32), 0.0, 1.0)


class AdaptiveStatToneMapper:
    """
    Cluster-adaptive + Log/Power Plateau 1D statistical tone mapper with temporal EMA
    anti-flicker and NETD noise-slope protection. Operates strictly on the DDE base layer
    so small details in distant temperature zones receive dedicated palette bandwidth
    while keeping temperature-to-color mapping strictly monotonic and synced with the colorbar.
    """

    def __init__(self, n_bins: int = 1024):
        self.n_bins = max(256, int(n_bins))
        self._lut = None
        self._domain = None

    def reset(self):
        self._lut = None
        self._domain = None

    def get_lut_for_domain(self, t_min_int: int, t_max_int: int):
        if self._lut is None or self._domain is None:
            return None
        dom = (int(t_min_int), int(t_max_int))
        if self._domain == dom:
            return self._lut
        old_min, old_max = self._domain
        old_temps = np.linspace(float(old_min), float(old_max), self.n_bins + 1, dtype=np.float32)
        new_temps = np.linspace(float(t_min_int), float(t_max_int), self.n_bins + 1, dtype=np.float32)
        return np.interp(new_temps, old_temps, self._lut).astype(np.float32)

    def _compute_lut(self, base: np.ndarray, t_min: float, t_max: float, noise_sigma: float) -> np.ndarray:
        n_bins = self.n_bins
        span = max(1.0, float(t_max - t_min))
        total_px = float(base.size)
        if total_px <= 0.0:
            return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)

        scaled = np.clip((base.astype(np.float32, copy=False) - float(t_min)) / span, 0.0, 1.0 - 1e-6)
        idx = (scaled * float(n_bins)).astype(np.int32)
        raw_hist = np.bincount(idx.ravel(), minlength=n_bins).astype(np.float64)

        # Noise-proportional 1D KDE smoothing prevents artificial splitting on smooth gradients
        sigma_bins = max(1.0, min(20.0, (max(0.01, float(noise_sigma)) / span) * float(n_bins)))
        ksize = int(math.ceil(sigma_bins * 3.0)) * 2 + 1
        smooth_hist = cv2.GaussianBlur(
            raw_hist.reshape(1, -1),
            (ksize, 1),
            sigmaX=sigma_bins,
            borderType=cv2.BORDER_REPLICATE,
        ).ravel()

        # Detect populated temperature clusters while rejecting isolated 1..2 px noise outliers
        min_bin_density = max(0.25, total_px * 0.000015)
        pop = (smooth_hist >= min_bin_density).astype(np.uint8)
        close_w = max(3, int(round(0.01 * n_bins)) | 1)
        pop_closed = (
            cv2.morphologyEx(pop.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, close_w), dtype=np.uint8)).ravel() > 0
        )

        padded = np.concatenate(([False], pop_closed, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])

        min_cluster_mass = max(3.0, total_px * 0.00006)
        clusters = []
        for s, e in zip(starts, ends):
            mass = float(np.sum(raw_hist[s:e]))
            if mass >= min_cluster_mass and e > s:
                clusters.append((int(s), int(e), mass))

        if not clusters:
            return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)

        n_clust = len(clusters)
        n_gaps = max(0, n_clust - 1)
        total_gap_budget = min(0.15, n_gaps * 0.03)
        gap_share = (total_gap_budget / float(n_gaps)) if n_gaps > 0 else 0.0
        cluster_budget = 1.0 - total_gap_budget

        bin_dt = span / float(n_bins)
        min_full_deg = max(1.0, 18.0 * float(noise_sigma))

        scores = []
        max_shares = []
        total_pop_deg = 0.0
        for s, e, mass in clusters:
            dt_k = float(e - s) * bin_dt
            total_pop_deg += dt_k
            frac_k = mass / total_px
            pop_term = math.pow(max(frac_k, 1e-5), 0.25)
            span_term = 0.4 + 0.6 * min(1.0, dt_k / 4.0)
            scores.append(pop_term * span_term)
            max_shares.append(min(1.0, dt_k / min_full_deg))

        scores_arr = np.asarray(scores, dtype=np.float64)
        max_shares_arr = np.asarray(max_shares, dtype=np.float64)
        score_sum = float(np.sum(scores_arr))
        if score_sum <= 1e-12:
            shares = np.full(n_clust, cluster_budget / float(n_clust), dtype=np.float64)
        else:
            shares = (scores_arr / score_sum) * cluster_budget

        max_sum = float(np.sum(max_shares_arr))
        if max_sum >= cluster_budget:
            for _ in range(n_clust):
                over = shares > (max_shares_arr + 1e-12)
                if not np.any(over):
                    break
                excess = float(np.sum(shares[over] - max_shares_arr[over]))
                shares[over] = max_shares_arr[over]
                under = (~over) & (shares < (max_shares_arr - 1e-12))
                if not np.any(under):
                    break
                under_sum = float(np.sum(shares[under]))
                if under_sum > 1e-12:
                    shares[under] += excess * (shares[under] / under_sum)
                else:
                    break
            s_tot = float(np.sum(shares))
            if s_tot > 1e-12:
                shares *= cluster_budget / s_tot
        elif max_sum > 1e-12:
            shares = (max_shares_arr / max_sum) * cluster_budget

        weights = np.zeros(n_bins, dtype=np.float64)
        for (s, e, _), share_k in zip(clusters, shares):
            h_sub = smooth_hist[s:e]
            w_pow = np.power(np.maximum(h_sub, 0.0), 0.40)
            nz_mask = h_sub >= (min_bin_density * 0.5)
            if np.any(nz_mask):
                w_med = float(np.median(w_pow[nz_mask]))
                w_cap = max(1e-9, 2.0 * w_med)
                w_plat = np.minimum(w_pow, w_cap)
            else:
                w_plat = np.ones_like(h_sub)
            sum_plat = float(np.sum(w_plat))
            if sum_plat > 1e-12:
                w_norm = 0.85 * (w_plat / sum_plat) + 0.15 / float(e - s)
            else:
                w_norm = np.full(e - s, 1.0 / float(e - s), dtype=np.float64)
            weights[s:e] = float(share_k) * w_norm

        for k in range(n_gaps):
            gs = clusters[k][1]
            ge = clusters[k + 1][0]
            if ge > gs:
                weights[gs:ge] = gap_share / float(ge - gs)

        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
        weights /= w_sum

        raw_cdf = np.concatenate(([0.0], np.cumsum(weights)))
        raw_cdf[-1] = 1.0

        # Prevent NETD noise amplification when entire scene spans < min_full_deg (e.g. uniform wall)
        if total_pop_deg < min_full_deg:
            used_range = max(0.08, total_pop_deg / min_full_deg)
            offset_0 = 0.5 * (1.0 - used_range)
            cdf = offset_0 + used_range * raw_cdf
            s_first = clusters[0][0]
            e_last = clusters[-1][1]
            if s_first > 0:
                cdf[: s_first + 1] = np.linspace(0.0, offset_0, s_first + 1, dtype=np.float64)
            if e_last < n_bins:
                cdf[e_last:] = np.linspace(offset_0 + used_range, 1.0, n_bins - e_last + 1, dtype=np.float64)
        else:
            cdf = raw_cdf

        return np.clip(cdf, 0.0, 1.0).astype(np.float32)

    def map_base(
        self,
        base: np.ndarray,
        t_min_int: int,
        t_max_int: int,
        noise_sigma: float = 0.04,
        update_temporal: bool = True,
    ) -> np.ndarray:
        t_min = float(t_min_int)
        t_max = float(t_max_int)
        span = max(1.0, t_max - t_min)
        dom = (int(t_min_int), int(t_max_int))

        if (not update_temporal) and self._lut is not None:
            lut = self.get_lut_for_domain(t_min_int, t_max_int)
        else:
            lut_cur = self._compute_lut(base, t_min=t_min, t_max=t_max, noise_sigma=noise_sigma)
            if self._lut is not None and self._domain is not None and update_temporal:
                prev_lut = self.get_lut_for_domain(t_min_int, t_max_int)
                max_diff = float(np.max(np.abs(lut_cur - prev_lut)))
                beta = 0.35 if max_diff > 0.15 else 0.15
                lut = np.clip((1.0 - beta) * prev_lut + beta * lut_cur, 0.0, 1.0).astype(np.float32)
            else:
                lut = lut_cur
            self._lut = lut
            self._domain = dom

        pos = np.clip((base.astype(np.float32, copy=False) - t_min) / span, 0.0, 1.0) * float(self.n_bins)
        i0 = np.clip(np.floor(pos).astype(np.int32), 0, self.n_bins - 1)
        frac = pos - i0
        mapped = lut[i0] * (1.0 - frac) + lut[i0 + 1] * frac
        return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def apply_dde_and_tone_map(
    visual_temp: np.ndarray,
    t_min_int: int,
    t_max_int: int,
    contrast: float,
    gamma: float,
    dde_mode: str,
    dde_strength: float,
    noise_sigma: float,
    hr_factor: float = 1.0,
    stat_mapper: AdaptiveStatToneMapper = None,
    update_stat_lut: bool = True,
) -> np.ndarray:
    """
    Visual-only FLIR DDE (Guided-Filter Base/Detail split with noise-adaptive soft coring)
    plus optional Plateau Histogram Equalization (PHE) or Cluster-Adaptive Statistical LUT.
    """
    if dde_mode == "off":
        return temp_to_norm_f32(visual_temp, t_min_int, t_max_int, contrast=contrast, gamma=gamma)

    src = visual_temp.astype(np.float32, copy=False)
    span = float(max(1, t_max_int - t_min_int))
    radius = max(3, int(round(6.0 * float(hr_factor))))
    eps = (max(0.30, 0.08 * span)) ** 2

    base = fast_guided_filter_self(src, radius=radius, eps=eps)
    detail = src - base

    # Smooth noise-coring shrinkage calibrated to current temporal/spatial noise floor
    thresh = max(0.015, 1.15 * float(noise_sigma))
    d2 = detail * detail
    detail_clean = detail * (d2 / (d2 + thresh * thresh + 1e-12))

    base_lin = np.clip((base - float(t_min_int)) / span, 0.0, 1.0)
    if dde_mode == "dde_stat" and stat_mapper is not None:
        base_norm = stat_mapper.map_base(
            base,
            t_min_int=t_min_int,
            t_max_int=t_max_int,
            noise_sigma=noise_sigma,
            update_temporal=update_stat_lut,
        )
    elif dde_mode == "dde_phe":
        base_phe = plateau_histogram_equalize_f32(base_lin, plateau_ratio=0.02, bins=256)
        base_norm = 0.65 * base_phe + 0.35 * base_lin
    else:
        base_norm = base_lin

    # Scale detail relative to an effective local contrast window so subtle gradients remain crisp
    detail_scale = max(1.5, min(span, 12.0))
    norm = np.clip(base_norm + float(dde_strength) * (detail_clean / detail_scale), 0.0, 1.0)
    return apply_contrast_gamma_f32(norm, contrast=contrast, gamma=gamma)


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


def apply_isotherm_overlay(
    heatmap: np.ndarray,
    temp_frame: np.ndarray,
    iso_mode: str,
    iso_temp: float,
    iso_band: float,
):
    if iso_mode == "off" or iso_temp is None:
        return heatmap, 0.0

    out_h, out_w = heatmap.shape[:2]
    temp_vis = cv2.resize(temp_frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    if iso_mode == "above":
        mask = temp_vis >= float(iso_temp)
        sensor_mask = temp_frame >= float(iso_temp)
    else:
        lo = float(iso_temp) - float(iso_band)
        hi = float(iso_temp) + float(iso_band)
        mask = (temp_vis >= lo) & (temp_vis <= hi)
        sensor_mask = (temp_frame >= lo) & (temp_frame <= hi)

    coverage_pct = 100.0 * float(np.count_nonzero(sensor_mask)) / float(sensor_mask.size)
    if not np.any(mask):
        return heatmap, coverage_pct

    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    edge = (mask_u8 > 0) & (eroded == 0)

    fill_color = np.array([70.0, 235.0, 90.0], dtype=np.float32)
    masked_px = heatmap[mask].astype(np.float32)
    heatmap[mask] = np.clip(masked_px * 0.58 + fill_color * 0.42, 0, 255).astype(np.uint8)
    heatmap[edge] = (150, 255, 170)
    return heatmap, coverage_pct


def draw_line_profile_overlay(
    heatmap: np.ndarray,
    profile_result,
    sensor_w: int,
    sensor_h: int,
    use_kelvin: bool,
    hover_hm_pos,
):
    if profile_result is None:
        return
    profile_vals_c, min_info, min_idx, max_info, max_idx = profile_result
    if profile_vals_c is None or profile_vals_c.size < 2:
        return

    out_h, out_w = heatmap.shape[:2]

    min_sx, min_sy, _ = min_info
    mn_px = int(round((min_sx + 0.5) * float(out_w) / float(sensor_w)))
    mn_py = int(round((min_sy + 0.5) * float(out_h) / float(sensor_h)))
    cv2.circle(heatmap, (mn_px, mn_py), 4, (0, 0, 0), 2)
    cv2.circle(heatmap, (mn_px, mn_py), 3, (255, 160, 40), -1)

    max_sx, max_sy, _ = max_info
    mx_px = int(round((max_sx + 0.5) * float(out_w) / float(sensor_w)))
    mx_py = int(round((max_sy + 0.5) * float(out_h) / float(sensor_h)))
    cv2.circle(heatmap, (mx_px, mx_py), 4, (0, 0, 0), 2)
    cv2.circle(heatmap, (mx_px, mx_py), 3, (0, 120, 255), -1)

    box_w = min(260, max(180, out_w // 3))
    box_h = min(96, max(68, out_h // 4))
    margin = 10

    x0 = out_w - box_w - margin
    y0 = out_h - box_h - margin
    if hover_hm_pos is not None:
        hx, hy = hover_hm_pos
        if hx > (x0 - 24) and hy > (y0 - 24):
            x0 = margin

    x1 = x0 + box_w
    y1 = y0 + box_h

    roi = heatmap[y0:y1, x0:x1].astype(np.float32)
    bg = np.full_like(roi, (14.0, 14.0, 18.0))
    heatmap[y0:y1, x0:x1] = np.clip(roi * 0.25 + bg * 0.75, 0, 255).astype(np.uint8)
    cv2.rectangle(heatmap, (x0, y0), (x1 - 1, y1 - 1), (85, 92, 106), 1)

    u = unit_symbol(use_kelvin)
    p_min = float(np.min(profile_vals_c))
    p_avg = float(np.mean(profile_vals_c, dtype=np.float64))
    p_max = float(np.max(profile_vals_c))

    hdr = (
        f"A->P {format_temp_01(p_min, use_kelvin)}/"
        f"{format_temp_01(p_avg, use_kelvin)}/"
        f"{format_temp_01(p_max, use_kelvin)}{u}"
    )
    cv2.putText(heatmap, hdr, (x0 + 8, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 230, 255), 1, cv2.LINE_AA)

    gx0 = x0 + 10
    gx1 = x1 - 10
    gy0 = y0 + 22
    gy1 = y1 - 14
    gh = max(10, gy1 - gy0)

    mid_y = (gy0 + gy1) // 2
    cv2.line(heatmap, (gx0, mid_y), (gx1, mid_y), (45, 50, 60), 1)
    cv2.rectangle(heatmap, (gx0, gy0), (gx1, gy1), (50, 54, 64), 1)

    span = max(0.5, p_max - p_min)
    n = len(profile_vals_c)
    xs = np.linspace(gx0, gx1, n)
    ys = gy1 - ((profile_vals_c - p_min) / span) * gh
    pts = np.stack([np.round(xs), np.round(ys)], axis=1).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(heatmap, [pts], False, (0, 235, 255), 1, cv2.LINE_AA)

    mn_gx = int(round(xs[min_idx]))
    mn_gy = int(round(ys[min_idx]))
    cv2.circle(heatmap, (mn_gx, mn_gy), 3, (255, 160, 40), -1)

    pk_gx = int(round(xs[max_idx]))
    pk_gy = int(round(ys[max_idx]))
    cv2.circle(heatmap, (pk_gx, pk_gy), 3, (0, 120, 255), -1)

    cv2.putText(heatmap, "A", (gx0, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(heatmap, "P", (gx1 - 8, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 255, 120), 1, cv2.LINE_AA)


def create_video_writer(outdir: str, width: int, height: int):
    try:
        os.makedirs(outdir, exist_ok=True)
    except OSError:
        return None, None

    stamp = time.strftime("%Y%m%d--%H%M%S")
    candidates = [("XVID", ".avi"), ("MJPG", ".avi"), ("mp4v", ".mp4")]
    for fourcc_str, ext in candidates:
        idx = 0
        while True:
            suffix = f"_{idx:02d}" if idx > 0 else ""
            filepath = os.path.join(outdir, f"{stamp}{suffix}_output{ext}")
            if not os.path.exists(filepath):
                break
            idx += 1
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(filepath, fourcc, FPS, (int(width), int(height)))
        if writer.isOpened():
            return writer, filepath
        writer.release()
        try:
            if os.path.exists(filepath) and os.path.getsize(filepath) == 0:
                os.remove(filepath)
        except OSError:
            pass
    return None, None


def draw_outlined_text(img: np.ndarray, text: str, pos, scale_font: float, fg_color, thickness: int = 1):
    x, y = int(round(pos[0])), int(round(pos[1]))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, fg_color, thickness, cv2.LINE_AA)


def draw_label_near_point(
    img: np.ndarray,
    text: str,
    px: int,
    py: int,
    out_w: int,
    out_h: int,
    scale_font: float,
    fg_color,
    dx: int = 12,
    dy: int = -10,
):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale_font, 1)
    if px + dx + tw < out_w - 4:
        tx = px + dx
    else:
        tx = max(4, px - abs(dx) - tw)

    if dy < 0:
        ty = py + dy if (py + dy - th) > 4 else min(out_h - base - 4, py + abs(dy) + th)
    else:
        ty = py + dy + th if (py + dy + th + base) < out_h - 4 else max(th + 4, py - abs(dy))

    draw_outlined_text(img, text, (tx, ty), scale_font, fg_color, 1)


def compute_status_bar_height() -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (_, lh), lbase = cv2.getTextSize("AVG:000.0K", font, 0.42, 1)
    return max(26, lh + lbase + 12)


STATUS_BAR_H = compute_status_bar_height()


def render_status_bar(
    width: int,
    avg_temp: float,
    min_temp: float,
    max_temp: float,
    center_temp: float,
    cursor_temp,
    point_a_temp,
    delta_temp,
    use_kelvin: bool = False,
    iso_mode: str = "off",
    iso_temp: float = None,
    iso_band: float = 1.0,
    iso_pct: float = 0.0,
    profile_enabled: bool = True,
    profile_stats=None,
    roi_stats=None,
    ffc_active: bool = False,
    paused: bool = False,
    alarm_tripped: bool = False,
    alert_text: str = None,
    recording: bool = False,
    record_elapsed: str = "00:00:00",
    show_rec_badge: bool = False,
) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.42
    thickness = 1
    u = unit_symbol(use_kelvin)

    avg_str = f"AVG:{format_temp_01(avg_temp, use_kelvin)}{u}"
    min_str = f"MIN:{format_temp_01(min_temp, use_kelvin)}{u}"
    max_str = f"MAX:{format_temp_01(max_temp, use_kelvin)}{u}"
    ctr_str = f"CTR:{format_temp_01(center_temp, use_kelvin)}{u}"
    cur_str = f"CUR:{format_temp_01(cursor_temp, use_kelvin)}{u}" if cursor_temp is not None else "CUR:N/A"
    pt_a_str = f"A:{format_temp_01(point_a_temp, use_kelvin)}{u}" if point_a_temp is not None else "A:N/A"
    if delta_temp is not None:
        dlt_str = f"dT:{format_delta_01(delta_temp, signed=True)}{u}"
    else:
        dlt_str = "dT:N/A"

    if profile_stats is not None:
        p_min, p_avg, p_max = profile_stats
        prf_str = (
            f"A->P:{format_temp_01(p_min, use_kelvin)}/"
            f"{format_temp_01(p_avg, use_kelvin)}/"
            f"{format_temp_01(p_max, use_kelvin)}{u}"
        )
        prf_col = (0, 235, 255)
    else:
        prf_str = "A->P:N/A"
        prf_col = (170, 170, 170)

    if roi_stats is not None:
        r_min, r_avg, r_max = roi_stats
        roi_str = (
            f"ROI:{format_temp_01(r_min, use_kelvin)}/"
            f"{format_temp_01(r_avg, use_kelvin)}/"
            f"{format_temp_01(r_max, use_kelvin)}{u}"
        )
        roi_col = (255, 210, 120)
    else:
        roi_str = "ROI:N/A"
        roi_col = (170, 170, 170)

    left_items = [
        (avg_str, (230, 238, 250)),
        (min_str, (120, 200, 255)),
        (max_str, (90, 120, 255)),
        (ctr_str, (0, 255, 255)),
        (cur_str, (120, 255, 120)),
    ]
    if iso_mode != "off" and iso_temp is not None:
        iso_disp_str = format_temp_01(iso_temp, use_kelvin)
        iso_band_str = format_delta_01(iso_band, signed=False)
        if iso_mode == "above":
            iso_str = f"ISO>={iso_disp_str}{u}({iso_pct:.1f}%)"
        else:
            iso_str = f"ISO:{iso_disp_str}+-{iso_band_str}{u}({iso_pct:.1f}%)"
        left_items.append((iso_str, (60, 90, 255) if alarm_tripped else (120, 255, 140)))

    if ffc_active:
        left_items = [("FFC", (0, 200, 255))] + left_items
    if paused:
        left_items = [("PAUSED", (0, 220, 255))] + left_items
    if recording and show_rec_badge:
        left_items = [(f"REC {record_elapsed}", (60, 80, 255))] + left_items
    if alarm_tripped:
        left_items = [("ALARM!", (50, 50, 255))] + left_items
    if alert_text:
        left_items = [(alert_text, (80, 80, 255))] + left_items

    right_specs = [
        (pt_a_str, (0, 220, 255) if point_a_temp is not None else (170, 170, 170), point_a_temp is not None),
        (dlt_str, (180, 255, 180) if delta_temp is not None else (170, 170, 170), delta_temp is not None),
    ]
    if profile_enabled:
        right_specs.append((prf_str, prf_col, profile_stats is not None))
    right_specs.append((roi_str, roi_col, roi_stats is not None))

    (_, lh), lbase = cv2.getTextSize("AVG:000.0K", font, f_scale, thickness)
    bar_h = STATUS_BAR_H
    bar = np.zeros((bar_h, int(width), 3), dtype=np.uint8)
    bar[:, :] = (28, 14, 16) if alarm_tripped else (14, 14, 16)
    border_col = (50, 50, 240) if alarm_tripped else (55, 55, 62)
    cv2.line(bar, (0, 0), (int(width) - 1, 0), border_col, 2 if alarm_tripped else 1)

    pad_x = 10
    gap = 10 if width < 960 else 14
    y_baseline = int((bar_h + lh - lbase) // 2) + 1

    def measure_text_w(txt: str) -> int:
        return int(cv2.getTextSize(txt, font, f_scale, thickness)[0][0])

    left_widths = [measure_text_w(txt) for txt, _ in left_items]
    right_widths = [measure_text_w(txt) for txt, _, _ in right_specs]
    total_left_w = sum(left_widths) + gap * max(0, len(left_items) - 1)
    total_all_right_w = sum(right_widths) + gap * max(0, len(right_specs) - 1)

    if pad_x * 2 + total_left_w + gap + total_all_right_w <= int(width):
        selected_right = [(txt, col) for txt, col, _ in right_specs]
    else:
        selected_right = [(txt, col) for txt, col, is_active in right_specs if is_active]

    first_w = min(int(width) - 2 * pad_x, left_widths[0])
    min_right_x = pad_x + first_w + gap

    placed_right = []
    rx_cursor = int(width) - pad_x
    for txt, col in reversed(selected_right):
        tw = measure_text_w(txt)
        x_start = rx_cursor - tw
        if x_start < min_right_x:
            break
        placed_right.append((x_start, txt, col))
        rx_cursor = x_start - gap

    left_limit_x = (placed_right[-1][0] - gap) if placed_right else (int(width) - pad_x)

    x_cursor = pad_x
    for idx, ((txt, col), tw) in enumerate(zip(left_items, left_widths)):
        if x_cursor + tw > left_limit_x:
            if idx == 0 and alert_text:
                cv2.putText(bar, txt, (x_cursor, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)
            break
        cv2.putText(bar, txt, (x_cursor, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)
        x_cursor += tw + gap

    if len(selected_right) < len(right_specs):
        min_extra_x = max(x_cursor, pad_x)
        extra_rx = (placed_right[-1][0] - gap) if placed_right else (int(width) - pad_x)
        for txt, col, is_active in reversed(right_specs):
            if is_active:
                continue
            tw = measure_text_w(txt)
            x_start = extra_rx - tw
            if x_start < min_extra_x:
                break
            placed_right.append((x_start, txt, col))
            extra_rx = x_start - gap

    for x_start, txt, col in placed_right:
        cv2.putText(bar, txt, (x_start, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)

    return bar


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


COLORBAR_LEFT_W = 48
COLORBAR_BAR_X0 = COLORBAR_LEFT_W + 8
COLORBAR_BAR_W = 18
COLORBAR_RIGHT_W = 24
COLORBAR_PANEL_W = COLORBAR_BAR_X0 + COLORBAR_BAR_W + COLORBAR_RIGHT_W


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


def compute_hud_layout(
    sections_structure,
    path_items=None,
    max_path_lines: int = 4,
    compact: bool = False,
) -> dict:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    font_scale = 0.40
    hdr_scale = 0.35

    pad_x = 10
    pad_y = 3 if compact else 5
    col_gap, key_gap = 8, 12
    row_pad = 1 if compact else 2
    hdr_pad = 1 if compact else 2
    sep_gap = 1 if compact else 2

    (lbl_tmpl_w, lbl_h), lbl_b = cv2.getTextSize("CALIBRATION", font, font_scale, thickness)
    (val_tmpl_w, val_h), val_b = cv2.getTextSize("550.0+-25.0K (100.0%)", font, font_scale, thickness)
    (key_tmpl_w, key_h), key_b = cv2.getTextSize("I/J-N/[]", font, font_scale, thickness)
    (wide_hint_w, _), _ = cv2.getTextSize("SHFT+LMB/RMB", font, font_scale, thickness)
    (_, hdr_h), hdr_base = cv2.getTextSize("METROLOGY", font, hdr_scale, thickness)

    max_lbl_w = lbl_tmpl_w
    max_val_w = val_tmpl_w
    max_key_w = key_tmpl_w
    max_valueless_key_w = wide_hint_w
    max_ascent = max(lbl_h, val_h, key_h)
    max_descent = max(lbl_b, val_b, key_b)

    for _, rows in sections_structure:
        for label_txt, val_txt, key_txt, _ in rows:
            (lw, lh), lb = cv2.getTextSize(label_txt, font, font_scale, thickness)
            (vw, vh), vb = cv2.getTextSize(val_txt, font, font_scale, thickness)
            (kw, kh), kb = cv2.getTextSize(key_txt, font, font_scale, thickness)
            max_lbl_w = max(max_lbl_w, lw)
            if val_txt:
                max_val_w = max(max_val_w, vw)
                max_key_w = max(max_key_w, kw)
            else:
                max_valueless_key_w = max(max_valueless_key_w, kw)
            max_ascent = max(max_ascent, lh, vh, kh)
            max_descent = max(max_descent, lb, vb, kb)

    line_h = max(12 if compact else 13, max_ascent + max_descent + row_pad)
    hdr_line_h = max(10 if compact else 11, hdr_h + hdr_base + hdr_pad)
    right_block_w = max(max_val_w + key_gap + max_key_w, max_valueless_key_w)
    panel_w = pad_x * 2 + max_lbl_w + col_gap + right_block_w

    total_rows = sum(len(rows) for _, rows in sections_structure)
    num_sections = len(sections_structure)
    num_seps = max(0, num_sections - 1)

    path_qfont = make_hud_path_font()
    path_fm = QtGui.QFontMetrics(path_qfont)
    path_line_h = max(13, path_fm.height() + (0 if compact else 1))
    path_inner_pad_x = 4
    path_max_text_w = max(80, int(panel_w) - pad_x * 2 - path_inner_pad_x * 2)

    wrapped_paths = []
    paths_total_h = 0
    if path_items:
        paths_total_h += 4
        for key, label, full_path, dimmed in path_items:
            lines = wrap_path_lines(full_path, path_max_text_w, path_qfont, max_lines=max_path_lines)
            wrapped_paths.append(
                {
                    "key": key,
                    "label": label,
                    "full_path": full_path,
                    "lines": lines,
                    "dimmed": bool(dimmed),
                }
            )
            paths_total_h += line_h + len(lines) * path_line_h + 6

    min_required_h = (
        pad_y * 2
        + num_sections * hdr_line_h
        + num_seps * (sep_gap + 2)
        + total_rows * line_h
        + paths_total_h
        + 4
    )

    return {
        "panel_w": int(panel_w),
        "min_h": int(min_required_h),
        "font_scale": font_scale,
        "hdr_scale": hdr_scale,
        "path_qfont": path_qfont,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "col_gap": col_gap,
        "max_lbl_w": max_lbl_w,
        "max_val_w": max_val_w,
        "max_ascent": max_ascent,
        "max_descent": max_descent,
        "line_h": line_h,
        "hdr_h": hdr_h,
        "hdr_line_h": hdr_line_h,
        "path_line_h": path_line_h,
        "path_inner_pad_x": path_inner_pad_x,
        "sep_gap": sep_gap,
        "wrapped_paths": wrapped_paths,
        "path_img_cache": {},
    }


def render_hud_panel(
    height: int,
    hud_layout: dict,
    sections,
    hovered_copy_key: str = None,
    copied_flash_key: str = None,
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    panel_w = hud_layout["panel_w"]
    font_scale = hud_layout["font_scale"]
    hdr_scale = hud_layout["hdr_scale"]
    path_qfont = hud_layout["path_qfont"]
    pad_x = hud_layout["pad_x"]
    pad_y = hud_layout["pad_y"]
    col_gap = hud_layout["col_gap"]
    max_lbl_w = hud_layout["max_lbl_w"]
    max_val_w = hud_layout["max_val_w"]
    max_ascent = hud_layout["max_ascent"]
    max_descent = hud_layout["max_descent"]
    line_h = hud_layout["line_h"]
    hdr_h = hud_layout["hdr_h"]
    hdr_line_h = hud_layout["hdr_line_h"]
    path_line_h = hud_layout["path_line_h"]
    path_inner_pad_x = hud_layout["path_inner_pad_x"]
    sep_gap = hud_layout["sep_gap"]
    wrapped_paths = hud_layout.get("wrapped_paths", [])
    path_img_cache = hud_layout.get("path_img_cache")

    panel_h = max(int(height), hud_layout["min_h"])
    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:, :] = (16, 16, 18)
    cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), (60, 60, 66), 1)

    x_lbl = pad_x
    x_val = pad_x + max_lbl_w + col_gap
    x_key_right = panel_w - pad_x
    y_cursor = pad_y

    for sec_idx, (sec_title, rows) in enumerate(sections):
        if sec_idx > 0:
            sep_y = y_cursor + 1
            cv2.line(panel, (pad_x, sep_y), (panel_w - pad_x, sep_y), (46, 46, 54), 1)
            y_cursor += sep_gap + 2

        hdr_y = y_cursor + hdr_h + 1
        cv2.putText(panel, sec_title, (x_lbl, hdr_y), font, hdr_scale, (135, 145, 165), thickness, cv2.LINE_AA)
        y_cursor += hdr_line_h

        for label_txt, val_txt, key_txt, val_color in rows:
            y_pos = y_cursor + (line_h - (max_ascent + max_descent)) // 2 + max_ascent
            if y_pos + max_descent + 1 >= panel_h:
                break

            cv2.putText(panel, label_txt, (x_lbl, y_pos), font, font_scale, (195, 200, 210), thickness, cv2.LINE_AA)
            if val_txt:
                cv2.putText(panel, val_txt, (x_val, y_pos), font, font_scale, val_color, thickness, cv2.LINE_AA)
            if key_txt:
                (kw, _), _ = cv2.getTextSize(key_txt, font, font_scale, thickness)
                min_kx = (x_val + max_val_w + 4) if val_txt else (x_lbl + max_lbl_w + col_gap)
                kx = max(min_kx, x_key_right - kw)
                cv2.putText(panel, key_txt, (kx, y_pos), font, font_scale, (135, 185, 240), thickness, cv2.LINE_AA)

            y_cursor += line_h

    copy_hitboxes = {}
    if wrapped_paths:
        y_cursor += 4
        box_x0 = pad_x
        box_x1 = panel_w - pad_x - 1
        for item in wrapped_paths:
            key = item["key"]
            label = item["label"]
            full_path = item["full_path"]
            lines = item["lines"]
            dimmed = item["dimmed"]

            card_h = line_h + len(lines) * path_line_h + 3
            if y_cursor + card_h >= panel_h:
                break

            is_copied = copied_flash_key == key
            is_hovered = hovered_copy_key == key

            box_y0 = y_cursor
            box_y1 = y_cursor + card_h - 1
            bg_col = (26, 36, 30) if is_copied else ((26, 30, 38) if is_hovered else (20, 21, 25))
            border_col = (80, 230, 145) if is_copied else ((100, 165, 230) if is_hovered else (44, 46, 54))
            cv2.rectangle(panel, (box_x0, box_y0), (box_x1, box_y1), bg_col, -1)
            cv2.rectangle(panel, (box_x0, box_y0), (box_x1, box_y1), border_col, 1)

            hdr_text_x = box_x0 + path_inner_pad_x
            hdr_text_y = box_y0 + (line_h - (max_ascent + max_descent)) // 2 + max_ascent
            lbl_col = (155, 160, 170) if dimmed else (185, 195, 210)
            cv2.putText(panel, label, (hdr_text_x, hdr_text_y), font, hdr_scale, lbl_col, thickness, cv2.LINE_AA)

            badge_txt = "[COPIED!]" if is_copied else "[COPY]"
            badge_col = (80, 255, 160) if is_copied else ((150, 230, 255) if is_hovered else (135, 185, 240))
            (bw, _), _ = cv2.getTextSize(badge_txt, font, hdr_scale, thickness)
            badge_x = box_x1 - path_inner_pad_x - bw
            cv2.putText(panel, badge_txt, (badge_x, hdr_text_y), font, hdr_scale, badge_col, thickness, cv2.LINE_AA)

            path_col = (
                (145, 150, 160)
                if (dimmed and not is_hovered and not is_copied)
                else ((240, 245, 255) if is_hovered else (210, 216, 226))
            )
            inner_w = (box_x1 - path_inner_pad_x) - hdr_text_x + 1
            cache_key = (key, is_hovered, is_copied, inner_w)
            if path_img_cache is not None and cache_key in path_img_cache:
                lines_bgr = path_img_cache[cache_key]
            else:
                lines_bgr = render_path_lines_bgr(
                    lines,
                    width=inner_w,
                    line_h=path_line_h,
                    qfont=path_qfont,
                    bg_bgr=bg_col,
                    fg_bgr=path_col,
                )
                if path_img_cache is not None:
                    path_img_cache[cache_key] = lines_bgr

            y_img0 = box_y0 + line_h
            y_img1 = y_img0 + lines_bgr.shape[0]
            panel[y_img0:y_img1, hdr_text_x : hdr_text_x + inner_w] = lines_bgr

            copy_hitboxes[key] = (
                QtCore.QRect(box_x0, box_y0, box_x1 - box_x0 + 1, box_y1 - box_y0 + 1),
                full_path,
            )
            y_cursor += card_h + 3

    return panel, copy_hitboxes


class DarkCanvasWidget(QtWidgets.QWidget):
    mouse_moved = QtCore.Signal(int, int)
    mouse_left = QtCore.Signal()
    anchor_set = QtCore.Signal(int, int)
    anchor_cleared = QtCore.Signal()
    roi_drag_started = QtCore.Signal(int, int)
    roi_drag_updated = QtCore.Signal(int, int)
    roi_drag_finished = QtCore.Signal(int, int)
    roi_cleared = QtCore.Signal()
    wheel_zoom = QtCore.Signal(int)
    copy_path_clicked = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        SP = QtWidgets.QSizePolicy.Policy
        self.setSizePolicy(SP.Expanding, SP.Expanding)
        self._pixmap = None
        self._img_buf = None
        self._source_w = 0
        self._source_h = 0
        self._draw_rect = QtCore.QRect()
        self._heatmap_source_rect = QtCore.QRect()
        self._copy_hitboxes = {}
        self._dragging_roi = False
        self._fullscreen = False

    def set_heatmap_source_rect(self, rect: QtCore.QRect):
        self._heatmap_source_rect = QtCore.QRect(rect)

    def set_copy_hitboxes(self, hitboxes: dict):
        self._copy_hitboxes = dict(hitboxes) if hitboxes else {}

    def set_bgr_frame(self, bgr_img: np.ndarray, fullscreen: bool = False):
        h, w = bgr_img.shape[:2]
        self._source_w = w
        self._source_h = h
        self._fullscreen = bool(fullscreen)

        if HAS_BGR888:
            contig = np.ascontiguousarray(bgr_img)
            self._img_buf = contig
            qimg = QtGui.QImage(contig.data, w, h, w * 3, QtGui.QImage.Format.Format_BGR888)
        else:
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
            self._img_buf = rgb
            qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format.Format_RGB888)

        self._pixmap = QtGui.QPixmap.fromImage(qimg)
        self.update()

    def _compute_draw_rect(self) -> QtCore.QRect:
        if self._source_w <= 0 or self._source_h <= 0:
            return QtCore.QRect()
        avail_w = self.width()
        avail_h = self.height()

        if not self._fullscreen and avail_w >= self._source_w and avail_h >= self._source_h:
            draw_x = (avail_w - self._source_w) // 2
            draw_y = (avail_h - self._source_h) // 2
            return QtCore.QRect(draw_x, draw_y, self._source_w, self._source_h)

        scale_f = min(avail_w / float(self._source_w), avail_h / float(self._source_h))
        draw_w = max(1, int(round(self._source_w * scale_f)))
        draw_h = max(1, int(round(self._source_h * scale_f)))
        draw_x = (avail_w - draw_w) // 2
        draw_y = (avail_h - draw_h) // 2
        return QtCore.QRect(draw_x, draw_y, draw_w, draw_h)

    @staticmethod
    def _event_pos_xy(event: QtGui.QMouseEvent):
        pos = event.position()
        return int(pos.x()), int(pos.y())

    def _map_to_source(self, wx: int, wy: int, clamp: bool = False):
        rect = self._compute_draw_rect()
        self._draw_rect = rect
        if rect.isEmpty() or self._source_w <= 0 or self._source_h <= 0:
            return None

        if not clamp and not rect.contains(wx, wy):
            return -1, -1

        rel_x = (wx - rect.x()) / float(rect.width())
        rel_y = (wy - rect.y()) / float(rect.height())
        sx = int(math.floor(rel_x * self._source_w))
        sy = int(math.floor(rel_y * self._source_h))
        if clamp:
            sx = max(0, min(self._source_w - 1, sx))
            sy = max(0, min(self._source_h - 1, sy))
        return sx, sy

    def _find_copy_hit(self, sx: int, sy: int):
        if sx < 0 or sy < 0:
            return None, None
        for key, (rect, full_path) in self._copy_hitboxes.items():
            if rect.contains(sx, sy):
                return key, full_path
        return None, None

    def _update_hover_cursor(self, sx: int, sy: int):
        CS = QtCore.Qt.CursorShape
        key, full_path = self._find_copy_hit(sx, sy)
        if key is not None:
            self.setCursor(CS.PointingHandCursor)
            self.setToolTip(f"Click to copy path:\n{full_path}")
            return
        self.setToolTip("")
        if sx >= 0 and sy >= 0 and self._heatmap_source_rect.contains(sx, sy):
            self.setCursor(CS.CrossCursor)
        else:
            self.setCursor(CS.ArrowCursor)

    def paintEvent(self, event: QtGui.QPaintEvent):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(14, 14, 16))
        if self._pixmap is None:
            return

        self._draw_rect = self._compute_draw_rect()
        if not self._draw_rect.isEmpty():
            if self._draw_rect.width() != self._source_w or self._draw_rect.height() != self._source_h:
                painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(self._draw_rect, self._pixmap)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        wx, wy = self._event_pos_xy(event)
        mapped = self._map_to_source(wx, wy, clamp=self._dragging_roi)
        if mapped is not None:
            self._update_hover_cursor(mapped[0], mapped[1])
            self.mouse_moved.emit(mapped[0], mapped[1])
            if self._dragging_roi:
                self.roi_drag_updated.emit(mapped[0], mapped[1])
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QtCore.QEvent):
        if not self._dragging_roi:
            self.setToolTip("")
            self.setCursor(QtCore.Qt.CursorShape.ArrowCursor)
            self.mouse_left.emit()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        MB = QtCore.Qt.MouseButton
        KM = QtCore.Qt.KeyboardModifier
        wx, wy = self._event_pos_xy(event)
        if event.button() == MB.LeftButton:
            if event.modifiers() & KM.ShiftModifier:
                mapped = self._map_to_source(wx, wy, clamp=False)
                if mapped is not None and mapped[0] >= 0 and self._heatmap_source_rect.contains(mapped[0], mapped[1]):
                    self._dragging_roi = True
                    self.roi_drag_started.emit(mapped[0], mapped[1])
            else:
                mapped = self._map_to_source(wx, wy, clamp=False)
                if mapped is not None and mapped[0] >= 0:
                    key, _ = self._find_copy_hit(mapped[0], mapped[1])
                    if key is not None:
                        self.copy_path_clicked.emit(key)
                        event.accept()
                        return
                    self.anchor_set.emit(mapped[0], mapped[1])
        elif event.button() == MB.RightButton:
            self._dragging_roi = False
            if event.modifiers() & KM.ShiftModifier:
                self.roi_cleared.emit()
            else:
                self.anchor_cleared.emit()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.MouseButton.LeftButton and self._dragging_roi:
            self._dragging_roi = False
            wx, wy = self._event_pos_xy(event)
            mapped = self._map_to_source(wx, wy, clamp=True)
            if mapped is not None:
                self.roi_drag_finished.emit(mapped[0], mapped[1])
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        delta = int(event.angleDelta().y())
        if delta != 0:
            self.wheel_zoom.emit(1 if delta > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)


class ThermalMainWindow(QtWidgets.QMainWindow):
    """Dark-themed PySide6 main window with portrait/landscape adaptation and forced D/C centering."""

    def __init__(
        self,
        args: argparse.Namespace,
        cfg: dict,
        worker: CameraWorker,
        save_dir: str,
        profile_path: str,
    ):
        super().__init__()
        self.args = args
        self.worker = worker
        self.save_dir = save_dir
        self.profile_path = profile_path
        self.hw_bridge = TC001HardwareBridge()

        self.setWindowTitle(WINDOW_NAME)
        self.setStyleSheet("QMainWindow { background-color: #121216; color: #e8eaf0; }")

        central = QtWidgets.QWidget(self)
        central.setStyleSheet("background-color: #121216;")
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.canvas = DarkCanvasWidget(central)
        layout.addWidget(self.canvas)
        self.setCentralWidget(central)

        self.colormap_idx = int(cfg["colormap"]) % len(COLORMAPS)
        self.blur_level = clamp_blur_level(float(cfg["blur"]))
        self.alpha = max(0.1, min(3.0, round(float(cfg["contrast"]), 1)))
        self.gamma = max(0.4, min(2.2, round(float(cfg["gamma"]), 1)))
        self.rotation_deg = normalize_rotation_deg(int(cfg["rotation_deg"]))
        self.flip_h = bool(cfg["flip_h"])
        self.flip_v = bool(cfg["flip_v"])
        self.markers_enabled = bool(cfg["markers_enabled"])
        self.profile_enabled = bool(cfg["profile_enabled"])
        self.auto_threshold = None
        self.temp_frames = nearest_temporal_preset(int(cfg["temp_frames"]))
        self.cal_offset = max(-10.0, min(10.0, round(float(cfg["cal_offset"]), 1)))
        self.use_kelvin = bool(cfg["use_kelvin"])
        self.emissivity = max(0.10, min(1.00, round(float(cfg["emissivity"]), 2)))
        self.t_refl = max(-40.0, min(200.0, round(float(cfg["t_refl"]), 1)))
        self.iso_mode = cfg["iso_mode"] if cfg["iso_mode"] in ISOTHERM_MODES else "off"
        self.iso_temp = round(float(cfg["iso_temp"]), 1) if cfg["iso_temp"] is not None else None
        self.iso_band = max(0.2, min(25.0, round(float(cfg["iso_band"]), 1)))
        self.iso_alarm_enabled = bool(cfg["iso_alarm"])

        self.bilateral_enabled = bool(cfg["bilateral_enabled"])
        self.bilateral_temp_sigma = max(0.05, float(cfg["bilateral_temp_sigma"]))
        self.destripe_enabled = bool(cfg["destripe_enabled"])
        self.dde_mode = cfg["dde_mode"] if cfg["dde_mode"] in DDE_MODES else "dde"
        self.dde_strength = max(0.5, min(3.0, round(float(cfg["dde_strength"]) * 4.0) / 4.0))
        self.deconv_strength = max(0.0, min(1.0, round(float(cfg["deconv_strength"]), 2)))
        self.mfsr_enabled = bool(cfg["mfsr_enabled"])

        self.colorbar_enabled = bool(cfg["colorbar_enabled"])
        self.hud = bool(cfg["hud"])

        self.fullscreen = False
        self.paused = False
        self.recording = False
        self.video_writer = None
        self.record_start = 0.0
        self._rec_pause_accum = 0.0
        self._rec_paused_since = None
        self._rec_frames_written = 0
        self.elapsed_str = "00:00:00"
        self.last_snap_str = "NONE"

        self.camera_online = False
        self.camera_status_msg = "CONNECTING TO CAMERA..."
        self.alert_msg = None
        self.alert_until = 0.0
        self._last_beep_time = 0.0
        self._last_alarm_tripped = False

        self._fps_stamps = deque(maxlen=30)
        self.measured_fps = 0.0

        self.hover_pos = None
        self.last_hud_w = 0
        self.hud_copy_hitboxes = {}
        self._hovered_copy_key = None
        self._copied_flash_key = None
        self._copied_flash_until = 0.0
        self.anchor_sensor_pt = None
        self.roi_sensor_rect = None
        self._roi_drag_start = None
        self._roi_drag_cur = None

        self._prev_thdata = None
        self._frozen_frame_count = 0
        self._last_max_state = None
        self._last_min_state = None
        self._last_metrics = None
        self.last_raw_sensor_temp = None
        self.last_raw_oriented_temp = None
        self.last_pretemp_oriented_temp = None
        self.last_processed_temp = None
        self.last_sr_temp = None
        self.last_display_img = None
        self.last_clean_img = None

        self._programmatic_resize = False
        self._expected_size = None

        nuc_path = None if args.no_profile else derive_nuc_path(profile_path)
        self.user_nuc = UserNucCalibrator(nuc_path=nuc_path, enabled=bool(cfg["nuc_enabled"]))
        self.super_res = SuperResAccumulator()
        self.wiener_deconv = WienerDeconvCache()
        self.stat_mapper = AdaptiveStatToneMapper()

        self.max_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4, jump_thresh=20.0)
        self.min_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4, jump_thresh=20.0)
        self.scale_bounds = ScaleBoundsController(confirm_frames=25, fast_confirm_frames=4, fast_jump_c=5)
        self.temp_filter = TemporalTempFilter(num_frames=self.temp_frames, alpha_fast=0.85, delta_thresh=2.0)
        self.colorbar_cache = ColorbarLutCache()

        self._desired_scale = max(MIN_SCALE, min(MAX_SCALE, float(cfg["scale"])))
        self.scale = self._desired_scale

        sample_sections = self._build_hud_sections(auto_thr=1.0, iso_pct=0.0, cmap_name="JET")
        cfg_label = "CONFIG (OFF)" if self.args.no_profile else "CONFIG PATH"
        path_items = [
            ("save_dir", "SAVE PATH", self.save_dir, False),
            ("config_path", cfg_label, self.profile_path, bool(self.args.no_profile)),
        ]
        self.hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=4, compact=False)
        _, avail_h, _ = self._screen_available_client_size()
        if self.hud_layout["min_h"] + STATUS_BAR_H > avail_h:
            self.hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=2, compact=True)
        if self.hud_layout["min_h"] + STATUS_BAR_H > avail_h:
            self.hud_layout = compute_hud_layout(sample_sections, path_items=path_items, max_path_lines=1, compact=True)

        self.scale = self._clamp_scale(self._desired_scale)

        self._snap_timer = QtCore.QTimer(self)
        self._snap_timer.setSingleShot(True)
        self._snap_timer.timeout.connect(self._snap_window_to_aspect)

        self._center_timer = QtCore.QTimer(self)
        self._center_timer.setSingleShot(True)
        self._center_timer.timeout.connect(self._recenter_to_expected)

        self._copy_flash_timer = QtCore.QTimer(self)
        self._copy_flash_timer.setSingleShot(True)
        self._copy_flash_timer.timeout.connect(self._on_copy_flash_expired)

        self.canvas.mouse_moved.connect(self._on_mouse_move)
        self.canvas.mouse_left.connect(self._on_mouse_left)
        self.canvas.anchor_set.connect(self._on_anchor_set)
        self.canvas.anchor_cleared.connect(self._on_anchor_clear)
        self.canvas.roi_drag_started.connect(self._on_roi_drag_start)
        self.canvas.roi_drag_updated.connect(self._on_roi_drag_update)
        self.canvas.roi_drag_finished.connect(self._on_roi_drag_finish)
        self.canvas.roi_cleared.connect(self._on_roi_clear)
        self.canvas.wheel_zoom.connect(self._on_wheel_zoom)
        self.canvas.copy_path_clicked.connect(self._on_copy_path_clicked)

        self.worker.frame_available.connect(self.on_frame_available)
        self.worker.status_changed.connect(self.on_camera_status)
        self.worker.start()

        self.offline_timer = QtCore.QTimer(self)
        self.offline_timer.timeout.connect(self._render_offline_if_needed)
        self.offline_timer.start(250)

        self._apply_window_constraints(center=True)

    def focusNextPrevChild(self, _next: bool) -> bool:
        # Keep Tab / Shift+Tab bound to MFSR toggle instead of Qt focus traversal
        return False

    def _current_sensor_dims(self):
        if self.rotation_deg in (90, 270):
            return SENSOR_H, SENSOR_W
        return SENSOR_W, SENSOR_H

    def _screen_available_client_size(self):
        app = QtWidgets.QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if self.windowHandle() is not None and self.windowHandle().screen() is not None:
            screen = self.windowHandle().screen()
        avail = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1920, 1080)

        frame = self.frameGeometry()
        extra_w = max(8, frame.width() - self.width()) if self.isVisible() else 12
        extra_h = max(32, frame.height() - self.height()) if self.isVisible() else 40
        return max(480, avail.width() - extra_w), max(480, avail.height() - extra_h), avail

    def _min_allowed_scale(self) -> float:
        _, cur_h = self._current_sensor_dims()
        if self.hud:
            return max(MIN_SCALE, float(self.hud_layout["min_h"]) / float(cur_h))
        return MIN_SCALE

    def _max_allowed_scale(self) -> float:
        cur_w, cur_h = self._current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0
        avail_w, avail_h, _ = self._screen_available_client_size()
        avail_hm_w = max(cur_w * MIN_SCALE, avail_w - hud_w - bar_w)
        avail_hm_h = max(cur_h * MIN_SCALE, avail_h - STATUS_BAR_H)
        screen_max = min(avail_hm_w / float(cur_w), avail_hm_h / float(cur_h))
        return max(self._min_allowed_scale(), min(MAX_SCALE, screen_max))

    def _clamp_scale(self, value: float) -> float:
        return max(self._min_allowed_scale(), min(self._max_allowed_scale(), float(value)))

    def _heatmap_dims(self):
        cur_w, cur_h = self._current_sensor_dims()
        s = self._clamp_scale(self.scale)
        out_h = int(round(cur_h * s))
        if self.hud:
            out_h = max(out_h, int(self.hud_layout["min_h"]))
        out_w = max(int(round(cur_w * MIN_SCALE)), int(round(out_h * float(cur_w) / float(cur_h))))
        return out_w, out_h

    def _expected_window_size(self):
        out_w, out_h = self._heatmap_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0
        return hud_w + out_w + bar_w, out_h + STATUS_BAR_H

    def _window_min_max_sizes(self):
        cur_w, cur_h = self._current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0

        min_s = self._min_allowed_scale()
        min_hm_h = int(math.ceil(cur_h * min_s))
        if self.hud:
            min_hm_h = max(min_hm_h, int(self.hud_layout["min_h"]))
        min_hm_w = int(round(min_hm_h * float(cur_w) / float(cur_h)))

        max_s = self._max_allowed_scale()
        max_hm_h = max(min_hm_h, int(round(cur_h * max_s)))
        max_hm_w = max(min_hm_w, int(round(max_hm_h * float(cur_w) / float(cur_h))))

        min_w = hud_w + min_hm_w + bar_w
        min_h = min_hm_h + STATUS_BAR_H
        max_w = hud_w + max_hm_w + bar_w
        max_h = max_hm_h + STATUS_BAR_H
        return (min_w, min_h), (max_w, max_h)

    def _recenter_to_expected(self):
        if self.fullscreen:
            return
        target_w, target_h = self._expected_size or self._expected_window_size()
        self._place_window_centered(target_w, target_h)

    def _apply_window_constraints(self, center: bool = False):
        if self.fullscreen:
            return
        self._snap_timer.stop()

        if self.recording and self.last_display_img is not None:
            h, w = self.last_display_img.shape[:2]
            self._expected_size = (w, h)
            self._programmatic_resize = True
            try:
                self.setMinimumSize(w, h)
                self.setMaximumSize(w, h)
                if center:
                    self._place_window_centered(w, h)
            finally:
                self._programmatic_resize = False
            if center:
                self._center_timer.start(45)
            return

        (min_w, min_h), (max_w, max_h) = self._window_min_max_sizes()
        target_w, target_h = self._expected_window_size()
        target_w = max(min_w, min(max_w, target_w))
        target_h = max(min_h, min(max_h, target_h))

        self._expected_size = (target_w, target_h)
        self._programmatic_resize = True
        try:
            self.setMinimumSize(min_w, min_h)
            self.setMaximumSize(max_w, max_h)
            self.resize(target_w, target_h)
            if center:
                self._place_window_centered(target_w, target_h)
        finally:
            self._programmatic_resize = False

        if center:
            self._center_timer.start(45)

    def _snap_window_to_aspect(self):
        if self.fullscreen or self.recording:
            return
        target_w, target_h = self._expected_window_size()
        self._expected_size = (target_w, target_h)
        if self.width() != target_w or self.height() != target_h:
            self._programmatic_resize = True
            try:
                self.resize(target_w, target_h)
            finally:
                self._programmatic_resize = False

    def resizeEvent(self, event: QtGui.QResizeEvent):
        super().resizeEvent(event)
        if self._programmatic_resize or self.fullscreen or self.recording:
            return

        new_w = int(event.size().width())
        new_h = int(event.size().height())
        if self._expected_size is not None and (new_w, new_h) == self._expected_size:
            return

        old = event.oldSize()
        dw = abs(new_w - old.width()) if old.isValid() else 1
        dh = abs(new_h - old.height()) if old.isValid() else 1

        cur_w, cur_h = self._current_sensor_dims()
        hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        bar_w = COLORBAR_PANEL_W if self.colorbar_enabled else 0
        avail_hm_w = max(1, new_w - hud_w - bar_w)
        avail_hm_h = max(1, new_h - STATUS_BAR_H)

        s_w = avail_hm_w / float(cur_w)
        s_h = avail_hm_h / float(cur_h)

        if dw > 0 and dh == 0:
            raw_s = s_w
        elif dh > 0 and dw == 0:
            raw_s = s_h
        else:
            raw_s = min(s_w, s_h)

        clamped_s = round(self._clamp_scale(raw_s), 4)
        if abs(clamped_s - self.scale) > 1e-4:
            self.scale = clamped_s
            self._desired_scale = clamped_s
            self._rerender_cached_temp()
        self._snap_timer.start(90)

    def _on_wheel_zoom(self, direction: int):
        if self.recording or self.fullscreen:
            return
        new_s = self._clamp_scale(round((self.scale + direction * 0.2) * 10.0) / 10.0)
        if abs(new_s - self.scale) > 1e-4:
            self.scale = new_s
            self._desired_scale = new_s
            self._apply_window_constraints(center=False)
            self._rerender_cached_temp()

    def _export_profile_dict(self) -> dict:
        return {
            "scale": round(float(self._desired_scale), 2),
            "colormap": int(self.colormap_idx),
            "blur": float(self.blur_level),
            "contrast": float(self.alpha),
            "gamma": float(self.gamma),
            "rotation_deg": int(self.rotation_deg),
            "flip_h": bool(self.flip_h),
            "flip_v": bool(self.flip_v),
            "cal_offset": float(self.cal_offset),
            "use_kelvin": bool(self.use_kelvin),
            "emissivity": float(self.emissivity),
            "t_refl": float(self.t_refl),
            "temp_frames": int(self.temp_frames),
            "bilateral_enabled": bool(self.bilateral_enabled),
            "bilateral_temp_sigma": float(self.bilateral_temp_sigma),
            "destripe_enabled": bool(self.destripe_enabled),
            "nuc_enabled": bool(self.user_nuc.enabled),
            "dde_mode": str(self.dde_mode),
            "dde_strength": float(self.dde_strength),
            "deconv_strength": float(self.deconv_strength),
            "mfsr_enabled": bool(self.mfsr_enabled),
            "colorbar_enabled": bool(self.colorbar_enabled),
            "hud": bool(self.hud),
            "markers_enabled": bool(self.markers_enabled),
            "profile_enabled": bool(self.profile_enabled),
            "iso_mode": str(self.iso_mode),
            "iso_temp": self.iso_temp,
            "iso_band": float(self.iso_band),
            "iso_alarm": bool(self.iso_alarm_enabled),
        }

    def _set_alert(self, msg: str, duration_sec: float = 3.0):
        self.alert_msg = msg
        self.alert_until = time.monotonic() + duration_sec

    def _active_alert(self, stream_frozen: bool = False):
        if not self.camera_online:
            return self.camera_status_msg
        if self.user_nuc.capturing:
            return f"NUC CAPTURING {self.user_nuc.progress_str} (KEEP UNIFORM!)"
        if stream_frozen:
            return "STREAM FROZEN"
        if self.alert_msg and time.monotonic() < self.alert_until:
            return self.alert_msg
        self.alert_msg = None
        return None

    def _sync_recording_pause_state(self):
        if not self.recording:
            self._rec_paused_since = None
            return
        should_pause = self.paused or (not self.camera_online)
        if should_pause:
            if self._rec_paused_since is None:
                self._rec_paused_since = time.monotonic()
        else:
            if self._rec_paused_since is not None:
                self._rec_pause_accum += max(0.0, time.monotonic() - self._rec_paused_since)
                self._rec_paused_since = None

    def _active_record_elapsed(self) -> float:
        if not self.recording:
            return 0.0
        now_m = self._rec_paused_since if self._rec_paused_since is not None else time.monotonic()
        return max(0.0, now_m - self.record_start - self._rec_pause_accum)

    def _ensure_iso_temp_initialized(self):
        if self.iso_temp is not None:
            return
        if self.last_processed_temp is not None:
            base = float(np.mean(self.last_processed_temp, dtype=np.float64)) + 2.0
            self.iso_temp = round(base * 2.0) / 2.0
        else:
            self.iso_temp = 30.0

    def _is_cached_display_mode(self) -> bool:
        return self.paused or self._frozen_frame_count >= 2

    def on_camera_status(self, online: bool, message: str):
        self.camera_online = online
        self.camera_status_msg = message
        self._sync_recording_pause_state()
        if not online:
            self._render_offline_if_needed()

    def _render_offline_if_needed(self):
        if self.camera_online:
            return
        total_w, total_h = self._expected_window_size()
        self.last_hud_w = 0
        self.hud_copy_hitboxes = {}
        blank = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        blank[:, :] = (18, 18, 22)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(self.camera_status_msg, font, 0.52, 1)
        tx = max(16, (total_w - tw) // 2)
        draw_outlined_text(blank, self.camera_status_msg, (tx, total_h // 2), 0.52, (80, 120, 255), 1)
        self.canvas.set_copy_hitboxes({})
        self.canvas.set_heatmap_source_rect(QtCore.QRect())
        self.canvas.set_bgr_frame(blank, fullscreen=self.fullscreen)

    def _find_hovered_copy_key(self, x: int, y: int):
        for key, (rect, _) in self.hud_copy_hitboxes.items():
            if rect.contains(x, y):
                return key
        return None

    def _on_copy_flash_expired(self):
        self._copied_flash_key = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_copy_path_clicked(self, key: str):
        if key == "save_dir":
            path_str = self.save_dir
        elif key == "config_path":
            path_str = self.profile_path
        else:
            return

        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            CM = QtGui.QClipboard.Mode
            cb.setText(path_str, CM.Clipboard)
            if cb.supportsSelection():
                cb.setText(path_str, CM.Selection)

        self._copied_flash_key = key
        self._copied_flash_until = time.monotonic() + 1.5
        self._copy_flash_timer.start(1550)
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_mouse_move(self, x: int, y: int):
        if x < 0 or y < 0:
            self.hover_pos = None
            self._hovered_copy_key = None
        else:
            self.hover_pos = (int(x), int(y))
            self._hovered_copy_key = self._find_hovered_copy_key(int(x), int(y))
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_mouse_left(self):
        self.hover_pos = None
        self._hovered_copy_key = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_anchor_set(self, x: int, y: int):
        hx = int(x) - self.last_hud_w
        hy = int(y)
        out_w, out_h = self._heatmap_dims()
        cur_w, cur_h = self._current_sensor_dims()
        if 0 <= hx < out_w and 0 <= hy < out_h:
            sx = max(0, min(cur_w - 1, hx * cur_w // out_w))
            sy = max(0, min(cur_h - 1, hy * cur_h // out_h))
            self.anchor_sensor_pt = (sx, sy)
            if self._is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_anchor_clear(self):
        self.anchor_sensor_pt = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_roi_clear(self):
        self.roi_sensor_rect = None
        self._roi_drag_start = None
        self._roi_drag_cur = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _display_to_sensor_clamped(self, x: int, y: int):
        hx = int(x) - self.last_hud_w
        hy = int(y)
        out_w, out_h = self._heatmap_dims()
        cur_w, cur_h = self._current_sensor_dims()
        cx = max(0, min(out_w - 1, hx))
        cy = max(0, min(out_h - 1, hy))
        return cx * cur_w // out_w, cy * cur_h // out_h

    def _on_roi_drag_start(self, x: int, y: int):
        hx = int(x) - self.last_hud_w
        hy = int(y)
        out_w, out_h = self._heatmap_dims()
        if not (0 <= hx < out_w and 0 <= hy < out_h):
            return
        sx, sy = self._display_to_sensor_clamped(x, y)
        self._roi_drag_start = (sx, sy)
        self._roi_drag_cur = (sx, sy)
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _on_roi_drag_update(self, x: int, y: int):
        if self._roi_drag_start is not None:
            self._roi_drag_cur = self._display_to_sensor_clamped(x, y)
            if self._is_cached_display_mode():
                self._rerender_cached_temp()

    def _on_roi_drag_finish(self, x: int, y: int):
        if self._roi_drag_start is not None:
            x0, y0 = self._roi_drag_start
            x1, y1 = self._display_to_sensor_clamped(x, y)
            rx0, rx1 = min(x0, x1), max(x0, x1) + 1
            ry0, ry1 = min(y0, y1), max(y0, y1) + 1
            if (rx1 - rx0) >= 2 and (ry1 - ry0) >= 2:
                self.roi_sensor_rect = (rx0, ry0, rx1, ry1)
        self._roi_drag_start = None
        self._roi_drag_cur = None
        if self._is_cached_display_mode():
            self._rerender_cached_temp()

    def _place_window_centered(self, width: int, height: int):
        if self.fullscreen:
            return 0, 0
        _, _, avail = self._screen_available_client_size()
        frame = self.frameGeometry()
        extra_w = max(0, frame.width() - self.width())
        extra_h = max(0, frame.height() - self.height())

        pos_x = avail.x() + max(0, (avail.width() - (int(width) + extra_w)) // 2)
        pos_y = avail.y() + max(0, (avail.height() - (int(height) + extra_h)) // 2)

        self.move(int(pos_x), int(pos_y))
        return int(pos_x), int(pos_y)

    def _set_scale_and_apply(self, new_scale: float, center: bool = False):
        clamped = self._clamp_scale(new_scale)
        self.scale = clamped
        self._desired_scale = clamped
        self._apply_window_constraints(center=center)
        if not self.camera_online:
            self._render_offline_if_needed()
        else:
            self._rerender_cached_temp()

    def _prepare_pretemporal_oriented_frame(self, raw_sensor_temp: np.ndarray) -> np.ndarray:
        """
        Sensor-native 1-pt NUC -> Wavelet-FFT destriping -> orientation -> emissivity -> cal_offset.
        Returns clean radiometric temperature matrix prior to temporal/MFSR accumulation.
        """
        clean_sensor = self.user_nuc.apply(raw_sensor_temp)
        if self.destripe_enabled:
            clean_sensor = apply_wavelet_fft_destripe(clean_sensor)
        oriented = apply_orientation(clean_sensor, self.rotation_deg, self.flip_h, self.flip_v)
        self.last_raw_oriented_temp = oriented
        emiss_temp = apply_emissivity_correction(oriented, self.emissivity, self.t_refl)
        if abs(self.cal_offset) > 1e-6:
            emiss_temp = emiss_temp + np.float32(self.cal_offset)
        self.last_pretemp_oriented_temp = emiss_temp
        return emiss_temp

    def _process_raw_sensor_frame(self, raw_sensor_temp: np.ndarray, update_temporal: bool) -> np.ndarray:
        pretemp = self._prepare_pretemporal_oriented_frame(raw_sensor_temp)
        raw_noise = estimate_noise_sigma(pretemp)

        if update_temporal:
            metrology_temp = self.temp_filter.update(pretemp, noise_sigma=raw_noise)
        else:
            metrology_temp = pretemp

        if self.mfsr_enabled:
            if update_temporal:
                self.last_sr_temp = self.super_res.update(pretemp, noise_sigma=raw_noise)
            elif self.last_sr_temp is None or self.last_sr_temp.shape != (pretemp.shape[0] * 2, pretemp.shape[1] * 2):
                self.last_sr_temp = self.super_res.update(pretemp, noise_sigma=raw_noise)
        else:
            self.last_sr_temp = None

        return metrology_temp

    def _recompute_cached_processed_temp(self):
        if self.last_raw_sensor_temp is None:
            self._rerender_cached_temp()
            return
        self.super_res.reset()
        self.last_processed_temp = self._process_raw_sensor_frame(self.last_raw_sensor_temp, update_temporal=False)
        ffc_active = (not self.paused) and (2 <= self._frozen_frame_count <= 60)
        stream_frozen = (not self.paused) and (self._frozen_frame_count > 60)
        self._render_from_processed_temp(
            self.last_processed_temp,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            write_video=False,
            update_trackers=True,
        )

    def _apply_screen_orientation_op(self, op: str):
        is_90 = op in ("rot90", "rot270")
        if is_90 and self.recording:
            self._set_alert("STOP REC TO ROTATE 90 DEG", 2.0)
            return

        cur_w, cur_h = self._current_sensor_dims()
        odd_flips = self.flip_h ^ self.flip_v

        if op == "rot90":
            self.rotation_deg = (self.rotation_deg + (-90 if odd_flips else 90)) % 360
        elif op == "rot270":
            self.rotation_deg = (self.rotation_deg + (90 if odd_flips else -90)) % 360
        elif op == "rot180":
            self.rotation_deg = (self.rotation_deg + 180) % 360
        elif op == "fliph":
            self.flip_h = not self.flip_h
        elif op == "flipv":
            self.flip_v = not self.flip_v

        self.last_raw_oriented_temp = transform_matrix_screen(self.last_raw_oriented_temp, op)
        self.last_pretemp_oriented_temp = transform_matrix_screen(self.last_pretemp_oriented_temp, op)
        self.temp_filter.state = transform_matrix_screen(self.temp_filter.state, op)
        self.last_processed_temp = transform_matrix_screen(self.last_processed_temp, op)
        self.last_sr_temp = transform_matrix_screen(self.last_sr_temp, op)
        self.super_res.reset()

        self.anchor_sensor_pt = transform_point_screen(self.anchor_sensor_pt, cur_w, cur_h, op)
        self.roi_sensor_rect = transform_rect_screen(self.roi_sensor_rect, cur_w, cur_h, op)
        self._roi_drag_start = None
        self._roi_drag_cur = None

        self.max_tracker.reset()
        self.min_tracker.reset()
        self._last_max_state = None
        self._last_min_state = None

        if is_90:
            self.hover_pos = None
            self.scale = self._clamp_scale(self._desired_scale)
            self._apply_window_constraints(center=True)

        if not self.camera_online and self.last_processed_temp is None:
            self._render_offline_if_needed()
            return

        if self._is_cached_display_mode() and self.last_processed_temp is not None:
            ffc_active = (not self.paused) and (2 <= self._frozen_frame_count <= 60)
            stream_frozen = (not self.paused) and (self._frozen_frame_count > 60)
            self._render_from_processed_temp(
                self.last_processed_temp,
                ffc_active=ffc_active,
                stream_frozen=stream_frozen,
                write_video=False,
                update_trackers=True,
            )
        else:
            self._rerender_cached_temp()

    def _adjust_calibration(self, delta_step: float):
        new_cal = max(-10.0, min(10.0, round(self.cal_offset + delta_step, 1)))
        actual_delta = new_cal - self.cal_offset
        if abs(actual_delta) > 1e-6:
            self.cal_offset = new_cal
            self.temp_filter.shift_state(actual_delta)
            self.super_res.reset()
            self.stat_mapper.reset()
            if self.iso_temp is not None:
                self.iso_temp = round(self.iso_temp + actual_delta, 1)
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
            self._last_max_state = None
            self._last_min_state = None
            if self._is_cached_display_mode() and self.last_raw_sensor_temp is not None:
                self._recompute_cached_processed_temp()
                return True
        return False

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self._snap_timer.stop()
            self._center_timer.stop()
            self.setMinimumSize(0, 0)
            self.setMaximumSize(WIDGET_MAX_SIZE, WIDGET_MAX_SIZE)
            self.showFullScreen()
            if not self.camera_online and self.last_display_img is None:
                self._render_offline_if_needed()
            elif self.last_display_img is not None:
                self.canvas.set_bgr_frame(self.last_display_img, fullscreen=True)
        else:
            self.showNormal()
            self.scale = self._clamp_scale(self._desired_scale)
            self._apply_window_constraints(center=True)
            if not self.camera_online and self.last_display_img is None:
                self._render_offline_if_needed()
            elif self.last_display_img is not None:
                self.canvas.set_bgr_frame(self.last_display_img, fullscreen=False)

    def _build_snapshot_metadata(self) -> dict:
        m = self._last_metrics or {}
        anchor_list = [int(self.anchor_sensor_pt[0]), int(self.anchor_sensor_pt[1])] if self.anchor_sensor_pt else None
        roi_list = [int(v) for v in self.roi_sensor_rect] if self.roi_sensor_rect else None
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "matrix_unit": "C",
            "display_unit": unit_symbol(self.use_kelvin),
            "rotation_deg": int(self.rotation_deg),
            "flip_h": bool(self.flip_h),
            "flip_v": bool(self.flip_v),
            "emissivity": float(self.emissivity),
            "t_refl_c": float(self.t_refl),
            "cal_offset_c": float(self.cal_offset),
            "gain_mode": self.hw_bridge.gain_label(),
            "user_nuc_active": bool(self.user_nuc.enabled and self.user_nuc.has_map),
            "destripe_enabled": bool(self.destripe_enabled),
            "dde_mode": str(self.dde_mode),
            "dde_strength": float(self.dde_strength),
            "deconv_strength": float(self.deconv_strength),
            "mfsr_enabled": bool(self.mfsr_enabled),
            "mfsr_frames": int(self.super_res.frame_count) if self.mfsr_enabled else 0,
            "scale_bounds_c": [self.scale_bounds.t_min_int, self.scale_bounds.t_max_int],
            "scale_locked": bool(self.scale_bounds.locked),
            "iso_mode": str(self.iso_mode),
            "iso_temp_c": float(self.iso_temp) if self.iso_temp is not None else None,
            "iso_band_c": float(self.iso_band),
            "metrics_c": {
                "avg": m.get("avg"),
                "min": m.get("min"),
                "max": m.get("max"),
                "center": m.get("center"),
            },
            "anchor_a_sensor": anchor_list,
            "profile_stats_c": m.get("profile_stats"),
            "roi_sensor_rect": roi_list,
            "roi_stats_c": m.get("roi_stats"),
        }

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        action = match_qt_action(event)
        if action is None:
            super().keyPressEvent(event)
            return

        KM = QtCore.Qt.KeyboardModifier

        if action == "QUIT":
            if self.fullscreen:
                self.toggle_fullscreen()
            else:
                self.close()
            return
        elif action == "PAUSE":
            self.paused = not self.paused
            self._sync_recording_pause_state()
            self._rerender_cached_temp()
            return
        elif action == "ROTATE_CCW":
            self._apply_screen_orientation_op("rot270")
            return
        elif action == "ROTATE_CW":
            self._apply_screen_orientation_op("rot90")
            return
        elif action == "ROTATE_180":
            self._apply_screen_orientation_op("rot180")
            return
        elif action == "FLIP_H":
            self._apply_screen_orientation_op("fliph")
            return
        elif action == "FLIP_V":
            self._apply_screen_orientation_op("flipv")
            return
        elif action == "BLUR_UP":
            self.blur_level = clamp_blur_level(self.blur_level + 0.5)
        elif action == "BLUR_DOWN":
            self.blur_level = clamp_blur_level(self.blur_level - 0.5)
        elif action == "TOGGLE_MARKERS":
            self.markers_enabled = not self.markers_enabled
        elif action == "SCALE_UP":
            if self.recording:
                self._set_alert("STOP REC TO CHANGE SCALE", 2.0)
            else:
                next_int = min(self._max_allowed_scale(), float(int(math.floor(self.scale + 1e-4)) + 1))
                self._set_scale_and_apply(next_int, center=True)
                return
        elif action == "SCALE_DOWN":
            if self.recording:
                self._set_alert("STOP REC TO CHANGE SCALE", 2.0)
            else:
                prev_int = float(int(math.ceil(self.scale - 1e-4)) - 1)
                self._set_scale_and_apply(prev_int, center=True)
                return
        elif action == "CONTRAST_UP":
            self.alpha = min(3.0, round(self.alpha + 0.1, 1))
        elif action == "CONTRAST_DOWN":
            self.alpha = max(0.1, round(self.alpha - 0.1, 1))
        elif action == "GAMMA_UP":
            self.gamma = min(2.2, round(self.gamma + 0.1, 1))
        elif action == "GAMMA_DOWN":
            self.gamma = max(0.4, round(self.gamma - 0.1, 1))
        elif action == "TEMPNR_UP":
            self.temp_frames = step_temporal_frames(self.temp_frames, +1)
            self.temp_filter.set_frames(self.temp_frames)
        elif action == "TEMPNR_DOWN":
            self.temp_frames = step_temporal_frames(self.temp_frames, -1)
            self.temp_filter.set_frames(self.temp_frames)
        elif action == "EMISS_UP":
            self.emissivity = min(1.00, round(self.emissivity + 0.01, 2))
            self.temp_filter.reset()
            self.super_res.reset()
            self.stat_mapper.reset()
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
            self._last_max_state = None
            self._last_min_state = None
            if self._is_cached_display_mode():
                self._recompute_cached_processed_temp()
                return
        elif action == "EMISS_DOWN":
            self.emissivity = max(0.10, round(self.emissivity - 0.01, 2))
            self.temp_filter.reset()
            self.super_res.reset()
            self.stat_mapper.reset()
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
            self._last_max_state = None
            self._last_min_state = None
            if self._is_cached_display_mode():
                self._recompute_cached_processed_temp()
                return
        elif action == "TREFL_UP":
            self.t_refl = min(200.0, round(self.t_refl + 1.0, 1))
            if self.emissivity < 0.999:
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
                if self._is_cached_display_mode():
                    self._recompute_cached_processed_temp()
                    return
        elif action == "TREFL_DOWN":
            self.t_refl = max(-40.0, round(self.t_refl - 1.0, 1))
            if self.emissivity < 0.999:
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
                if self._is_cached_display_mode():
                    self._recompute_cached_processed_temp()
                    return
        elif action == "CAL_UP":
            step = 0.1 if (event.modifiers() & KM.ShiftModifier) else 0.5
            if self._adjust_calibration(+step):
                return
        elif action == "CAL_DOWN":
            step = 0.1 if (event.modifiers() & KM.ShiftModifier) else 0.5
            if self._adjust_calibration(-step):
                return
        elif action == "LOCK_LEFT":
            if self.scale_bounds.locked:
                if event.modifiers() & KM.ShiftModifier:
                    self.scale_bounds.adjust_locked(widen_c=-1)
                else:
                    self.scale_bounds.adjust_locked(shift_c=-1)
                if self._is_cached_display_mode():
                    self.stat_mapper.reset()
            else:
                self._set_alert("PRESS (L) TO LOCK SCALE FIRST", 2.0)
        elif action == "LOCK_RIGHT":
            if self.scale_bounds.locked:
                if event.modifiers() & KM.ShiftModifier:
                    self.scale_bounds.adjust_locked(widen_c=+1)
                else:
                    self.scale_bounds.adjust_locked(shift_c=+1)
                if self._is_cached_display_mode():
                    self.stat_mapper.reset()
            else:
                self._set_alert("PRESS (L) TO LOCK SCALE FIRST", 2.0)
        elif action == "TOGGLE_UNITS":
            self.use_kelvin = not self.use_kelvin
        elif action == "TOGGLE_GAIN":
            ok, _, msg = self.hw_bridge.toggle_gain()
            self._set_alert(msg, 3.0)
            if ok:
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
        elif action == "NUC_ACTION":
            force_recap = bool(event.modifiers() & KM.ShiftModifier)
            if force_recap or not self.user_nuc.has_map:
                if self.paused or not self.camera_online:
                    self._set_alert("RESUME LIVE STREAM TO CAPTURE NUC", 2.5)
                else:
                    self.user_nuc.start_capture()
                    self._set_alert("NUC CAPTURING 32F (COVER LENS)", 3.0)
            else:
                self.user_nuc.enabled = not self.user_nuc.enabled
                self.temp_filter.reset()
                self.super_res.reset()
                self.stat_mapper.reset()
                self.max_tracker.reset()
                self.min_tracker.reset()
                self.scale_bounds.reset()
                self._last_max_state = None
                self._last_min_state = None
                self._set_alert(f"USER NUC: {'ON' if self.user_nuc.enabled else 'OFF'}", 2.0)
                if self._is_cached_display_mode():
                    self._recompute_cached_processed_temp()
                    return
        elif action == "DESTRIPE":
            self.destripe_enabled = not self.destripe_enabled
            self.temp_filter.reset()
            self.super_res.reset()
            self.stat_mapper.reset()
            self._set_alert(f"DESTRIPE (W-FFT): {'ON' if self.destripe_enabled else 'OFF'}", 2.0)
            if self._is_cached_display_mode():
                self._recompute_cached_processed_temp()
                return
        elif action == "DDE_MODE":
            next_idx = (DDE_MODES.index(self.dde_mode) + 1) % len(DDE_MODES)
            self.dde_mode = DDE_MODES[next_idx]
            self.stat_mapper.reset()
            lbl = {
                "off": "OFF",
                "dde": "DDE",
                "dde_phe": "DDE + PHE",
                "dde_stat": "DDE + AUTO STAT",
            }[self.dde_mode]
            self._set_alert(f"DETAIL MODE: {lbl}", 2.0)
        elif action == "DDE_UP":
            self.dde_strength = min(3.0, round((self.dde_strength + 0.25) * 4.0) / 4.0)
            if self.dde_mode == "off":
                self.dde_mode = "dde"
            self._set_alert(f"DDE STRENGTH: {self.dde_strength:.2f}", 2.0)
        elif action == "DDE_DOWN":
            self.dde_strength = max(0.5, round((self.dde_strength - 0.25) * 4.0) / 4.0)
            self._set_alert(f"DDE STRENGTH: {self.dde_strength:.2f}", 2.0)
        elif action == "DECONV_STEP":
            self.deconv_strength = step_deconv_level(self.deconv_strength)
            msg = "OFF" if self.deconv_strength <= 1e-4 else f"{self.deconv_strength:.1f}"
            self._set_alert(f"PSF DECONV: {msg}", 2.0)
        elif action == "MFSR_TOGGLE":
            self.mfsr_enabled = not self.mfsr_enabled
            self.super_res.reset()
            if self.mfsr_enabled and self.last_pretemp_oriented_temp is not None:
                rn = estimate_noise_sigma(self.last_pretemp_oriented_temp)
                self.last_sr_temp = self.super_res.update(self.last_pretemp_oriented_temp, noise_sigma=rn)
            else:
                self.last_sr_temp = None
            self._set_alert(f"2X SUPER-RES (MFSR): {'ON' if self.mfsr_enabled else 'OFF'}", 2.0)
        elif action == "ISO_MODE":
            next_idx = (ISOTHERM_MODES.index(self.iso_mode) + 1) % len(ISOTHERM_MODES)
            self.iso_mode = ISOTHERM_MODES[next_idx]
            if self.iso_mode != "off":
                self._ensure_iso_temp_initialized()
        elif action == "ISO_UP":
            self._ensure_iso_temp_initialized()
            self.iso_temp = min(600.0, round(self.iso_temp + 0.5, 1))
        elif action == "ISO_DOWN":
            self._ensure_iso_temp_initialized()
            self.iso_temp = max(-40.0, round(self.iso_temp - 0.5, 1))
        elif action == "ISO_BAND_UP":
            self.iso_band = min(25.0, round(self.iso_band + 0.2, 1))
            self._set_alert(f"ISO BAND: +-{format_delta_01(self.iso_band)}{unit_symbol(self.use_kelvin)}", 2.0)
        elif action == "ISO_BAND_DOWN":
            self.iso_band = max(0.2, round(self.iso_band - 0.2, 1))
            self._set_alert(f"ISO BAND: +-{format_delta_01(self.iso_band)}{unit_symbol(self.use_kelvin)}", 2.0)
        elif action == "ISO_ALARM":
            self.iso_alarm_enabled = not self.iso_alarm_enabled
        elif action == "BILATERAL":
            self.bilateral_enabled = not self.bilateral_enabled
            self._set_alert(f"BILATERAL (VIS): {'ON' if self.bilateral_enabled else 'OFF'}", 2.0)
        elif action == "SCALE_LOCK":
            self.scale_bounds.set_locked(not self.scale_bounds.locked)
        elif action == "FULL_VIEW":
            if self.recording:
                self._set_alert("STOP REC TO TOGGLE FULL VIEW", 2.0)
            else:
                target_state = not self.hud
                self.hud = target_state
                self.colorbar_enabled = target_state
                self.profile_enabled = target_state
                self.scale = self._clamp_scale(self._desired_scale if self.hud else self.scale)
                self._apply_window_constraints(center=False)
                if not self.camera_online and self.last_processed_temp is None:
                    self._render_offline_if_needed()
                else:
                    self._rerender_cached_temp()
                return
        elif action == "RESET_MEAS":
            self.anchor_sensor_pt = None
            self.roi_sensor_rect = None
            self._roi_drag_start = None
            self._roi_drag_cur = None
            self._set_alert("CLEARED ANCHOR A & ROI", 2.0)
        elif action == "RESET_DISPLAY":
            self.alpha = 1.0
            self.gamma = 1.0
            self.blur_level = 0.0
            self._set_alert("DISPLAY RESET (CONTRAST/GAMMA/BLUR)", 2.0)
        elif action == "COLORMAP":
            self.colormap_idx = (self.colormap_idx + 1) % len(COLORMAPS)
        elif action == "SNAPSHOT":
            if self.last_processed_temp is not None and self.last_display_img is not None:
                clean = self.last_clean_img if self.args.clean_snap else None
                sr_mat = self.last_sr_temp if self.mfsr_enabled else None
                meta = None if self.args.no_meta else self._build_snapshot_metadata()
                ok, snap_res = save_snapshot(
                    self.save_dir,
                    self.last_processed_temp,
                    self.last_display_img,
                    clean_image=clean,
                    sr_matrix=sr_mat,
                    export_csv=not self.args.no_csv,
                    metadata=meta,
                )
                if ok:
                    self.last_snap_str = snap_res
                else:
                    self._set_alert(f"SNAPSHOT {snap_res}")
        elif action == "REC_START" and not self.recording:
            if self.last_display_img is not None:
                disp_h, disp_w = self.last_display_img.shape[:2]
                writer, _ = create_video_writer(self.save_dir, disp_w, disp_h)
                if writer is not None:
                    self.video_writer = writer
                    self.recording = True
                    self.record_start = time.monotonic()
                    self._rec_pause_accum = 0.0
                    self._rec_paused_since = None
                    self._sync_recording_pause_state()
                    self.elapsed_str = "00:00:00"
                    self.video_writer.write(self.last_display_img)
                    self._rec_frames_written = 1
                    self._apply_window_constraints(center=False)
                else:
                    self._set_alert("REC ERROR: CANNOT OPEN VIDEO WRITER")
        elif action == "REC_STOP" and self.recording:
            self.recording = False
            self._rec_pause_accum = 0.0
            self._rec_paused_since = None
            self.elapsed_str = "00:00:00"
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self._apply_window_constraints(center=False)
        elif action == "FULLSCREEN":
            self.toggle_fullscreen()
            return

        if self._is_cached_display_mode():
            self._rerender_cached_temp()
        super().keyPressEvent(event)

    def _build_hud_sections(
        self,
        auto_thr: float,
        iso_pct: float,
        cmap_name: str,
    ):
        u = unit_symbol(self.use_kelvin)

        if self.markers_enabled:
            markers_val = f"ON (AUTO {format_delta_01(auto_thr)}{u})"
            markers_col = (80, 255, 160)
        else:
            markers_val = "OFF"
            markers_col = (165, 165, 175)

        if self.iso_mode == "off":
            iso_val = "OFF"
            iso_col = (165, 165, 175)
        elif self.iso_mode == "above":
            iso_disp_str = format_temp_01(self.iso_temp if self.iso_temp is not None else 30.0, self.use_kelvin)
            iso_val = f">={iso_disp_str}{u} ({iso_pct:.1f}%)"
            iso_col = (120, 255, 140)
        else:
            iso_disp_str = format_temp_01(self.iso_temp if self.iso_temp is not None else 30.0, self.use_kelvin)
            iso_band_str = format_delta_01(self.iso_band, signed=False)
            iso_val = f"{iso_disp_str}+-{iso_band_str}{u} ({iso_pct:.1f}%)"
            iso_col = (120, 255, 140)

        if self.iso_alarm_enabled:
            if self._last_alarm_tripped:
                alarm_val, alarm_col = "TRIPPED!", (60, 60, 255)
            elif self.iso_mode == "above":
                alarm_val, alarm_col = "ARMED", (80, 255, 160)
            else:
                alarm_val, alarm_col = "WAIT (ABOVE)", (0, 200, 255)
        else:
            alarm_val, alarm_col = "OFF", (165, 165, 175)

        if self.temp_frames <= 1:
            tempnr_val = "OFF (1F)"
            tempnr_col = (165, 165, 175)
        else:
            tempnr_val = f"{self.temp_frames}F ({self.temp_frames / FPS:.2f}S)"
            tempnr_col = (80, 255, 160)

        nuc_str = self.user_nuc.progress_str
        if self.user_nuc.capturing:
            nuc_col = (0, 220, 255)
        elif self.user_nuc.has_map and self.user_nuc.enabled:
            nuc_col = (80, 255, 160)
        else:
            nuc_col = (165, 165, 175)

        if self.dde_mode == "off":
            dde_val, dde_col = "OFF", (165, 165, 175)
        elif self.dde_mode == "dde":
            dde_val, dde_col = f"DDE ({self.dde_strength:.2f})", (80, 255, 160)
        elif self.dde_mode == "dde_phe":
            dde_val, dde_col = f"DDE+PHE ({self.dde_strength:.2f})", (0, 230, 255)
        else:
            dde_val, dde_col = f"DDE+STAT ({self.dde_strength:.2f})", (120, 255, 190)

        deconv_val = "OFF" if self.deconv_strength <= 1e-4 else f"ON ({self.deconv_strength:.1f})"
        deconv_col = (165, 165, 175) if self.deconv_strength <= 1e-4 else (80, 255, 160)

        mfsr_val = f"2X ({self.super_res.frame_count}F)" if self.mfsr_enabled else "OFF"
        mfsr_col = (0, 230, 255) if self.mfsr_enabled else (165, 165, 175)

        cal_col = (80, 255, 160) if abs(self.cal_offset) > 1e-6 else (0, 255, 255)
        t_refl_str = format_temp_01(self.t_refl, self.use_kelvin)
        cal_str = format_delta_01(self.cal_offset, signed=True)
        units_val = "KELVIN (K)" if self.use_kelvin else "CELSIUS (C)"
        units_col = (80, 255, 160) if self.use_kelvin else (0, 255, 255)
        gain_val = self.hw_bridge.gain_label()
        gain_col = (0, 180, 255) if gain_val == "LOW" else (0, 255, 255)
        scale_str = f"{int(round(self.scale))}X" if abs(self.scale - round(self.scale)) < 0.02 else f"{self.scale:.2f}X"

        rot_labels = {0: "0 DEG", 90: "+90 DEG", 180: "180 DEG", 270: "-90 DEG"}
        rot_val = rot_labels.get(self.rotation_deg, f"{self.rotation_deg} DEG")
        rot_col = (80, 255, 160) if self.rotation_deg != 0 else (0, 255, 255)

        if self.flip_h and self.flip_v:
            mirror_val, mirror_col = "H + V", (80, 255, 160)
        elif self.flip_h:
            mirror_val, mirror_col = "HORIZ (H)", (80, 255, 160)
        elif self.flip_v:
            mirror_val, mirror_col = "VERT (V)", (80, 255, 160)
        else:
            mirror_val, mirror_col = "OFF", (165, 165, 175)

        if self.scale_bounds.locked and self.scale_bounds.t_min_int is not None:
            l_min = int(round(to_display_temp(self.scale_bounds.t_min_int, self.use_kelvin)))
            l_max = int(round(to_display_temp(self.scale_bounds.t_max_int, self.use_kelvin)))
            lock_val = f"ON ({l_min}..{l_max}{u})"
            lock_col = (0, 180, 255)
            lock_key = "L/LT-RT"
        else:
            lock_val = "OFF"
            lock_col = (165, 165, 175)
            lock_key = "L"

        if self.paused:
            stream_val, stream_col = "PAUSED", (0, 220, 255)
        else:
            stream_val, stream_col = f"{self.measured_fps:.1f} FPS", (80, 255, 160)

        full_view_all_on = self.hud and self.colorbar_enabled and self.profile_enabled
        full_view_val = "ON" if full_view_all_on else "PARTIAL"
        full_view_col = (80, 255, 160) if full_view_all_on else (0, 220, 255)

        return [
            (
                "METROLOGY",
                [
                    ("ANCHOR A", "", "LMB/RMB", (165, 165, 175)),
                    ("ROI BOX", "", "SHFT+LMB/RMB", (165, 165, 175)),
                    ("EMISSIVITY", f"{self.emissivity:.2f}", "E-Q", (80, 255, 160) if self.emissivity < 0.999 else (0, 255, 255)),
                    ("T_REFL", f"{t_refl_str} {u}", "3-4", (0, 255, 255) if abs(self.t_refl - 25.0) < 1e-6 else (80, 255, 160)),
                    ("CALIBRATION", f"{cal_str} {u}", "UP-DN", cal_col),
                    ("USER NUC", nuc_str, "K/SHF+K", nuc_col),
                    ("UNITS", units_val, "U", units_col),
                    ("GAIN MODE", gain_val, "X", gain_col),
                ],
            ),
            (
                "ANALYSIS",
                [
                    ("MARKERS", markers_val, "S", markers_col),
                    ("ISOTHERM", iso_val, "I/J-N/[]", iso_col),
                    ("ISO ALARM", alarm_val, "5", alarm_col),
                ],
            ),
            (
                "DENOISE",
                [
                    ("TEMPNR", tempnr_val, "T-Y", tempnr_col),
                    ("DESTRIPE", "ON" if self.destripe_enabled else "OFF", ";", (80, 255, 160) if self.destripe_enabled else (165, 165, 175)),
                    ("BILATERAL", "ON (VIS)" if self.bilateral_enabled else "OFF", "B", (80, 255, 160) if self.bilateral_enabled else (165, 165, 175)),
                ],
            ),
            (
                "DISPLAY",
                [
                    ("DETAIL", dde_val, "G/,-.", dde_col),
                    ("DECONV", deconv_val, "'", deconv_col),
                    ("SUPER RES", mfsr_val, "TAB", mfsr_col),
                    ("COLORMAP", cmap_name.upper(), "M", (0, 255, 255)),
                    ("CONTRAST", f"{self.alpha:.1f}", "F-V", (0, 255, 255)),
                    ("GAMMA", f"{self.gamma:.1f}", "1-2", (80, 255, 160) if abs(self.gamma - 1.0) > 1e-6 else (0, 255, 255)),
                    ("BLUR", f"{self.blur_level:.1f}", "A-Z", (0, 255, 255)),
                    ("ROTATE", rot_val, "6/7/8", rot_col),
                    ("MIRROR", mirror_val, "9-0", mirror_col),
                    ("SCALE", scale_str, "D-C", (0, 255, 255)),
                    ("SCALE LOCK", lock_val, lock_key, lock_col),
                ],
            ),
            (
                "SYSTEM",
                [
                    ("STREAM", stream_val, "SPACE", stream_col),
                    ("SNAPSHOT", self.last_snap_str, "P", (0, 255, 255)),
                    ("RECORD", self.elapsed_str, "R-O", (60, 80, 255) if self.recording else (165, 165, 175)),
                    ("FULL VIEW", full_view_val, "H", full_view_col),
                    ("FULLSCREEN", "ON" if self.fullscreen else "OFF", "W", (80, 255, 160) if self.fullscreen else (165, 165, 175)),
                    ("QUIT", "", "ESC", (200, 200, 210)),
                ],
            ),
        ]

    def _rerender_cached_temp(self):
        if self.last_processed_temp is None:
            return
        ffc_active = (not self.paused) and (2 <= self._frozen_frame_count <= 60)
        stream_frozen = (not self.paused) and (self._frozen_frame_count > 60)
        self._render_from_processed_temp(
            self.last_processed_temp,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            write_video=False,
            update_trackers=False,
        )

    def _render_from_processed_temp(
        self,
        processed_temp_frame: np.ndarray,
        ffc_active: bool,
        stream_frozen: bool,
        write_video: bool,
        update_trackers: bool = True,
    ):
        self.scale = self._clamp_scale(self.scale)
        u = unit_symbol(self.use_kelvin)
        cur_h, cur_w = processed_temp_frame.shape[:2]
        out_w, out_h = self._heatmap_dims()

        cur_hud_w = int(self.hud_layout["panel_w"]) if self.hud else 0
        self.last_hud_w = cur_hud_w

        if (not update_trackers or ffc_active or stream_frozen) and self.auto_threshold is not None and self.scale_bounds.t_min_int is not None:
            center_temp = float(processed_temp_frame[cur_h // 2, cur_w // 2])
            avg_temp = float(np.mean(processed_temp_frame, dtype=np.float64))
            _, _, frame_min_c, _, _, frame_max_c = locate_frame_extrema(processed_temp_frame)
            max_state = self._last_max_state
            min_state = self._last_min_state
            auto_thr = self.auto_threshold
            scale_min_int = self.scale_bounds.t_min_int
            scale_max_int = self.scale_bounds.t_max_int
        else:
            center_temp, avg_temp, max_state, min_state, frame_max_c, frame_min_c, auto_thr = extract_metrics(
                processed_temp_frame,
                self.max_tracker,
                self.min_tracker,
                smoothed_auto_thr=self.auto_threshold,
            )
            self.auto_threshold = auto_thr
            self._last_max_state = max_state
            self._last_min_state = min_state
            scale_min_int, scale_max_int = self.scale_bounds.update(
                max_state, min_state, frame_max_c=frame_max_c, frame_min_c=frame_min_c
            )

        if self.iso_mode != "off" and self.iso_temp is None:
            self.iso_temp = round((avg_temp + 2.0) * 2.0) / 2.0

        hover_hm_pos = None
        if self.hover_pos is not None:
            hover_hm_pos = (int(self.hover_pos[0]) - cur_hud_w, int(self.hover_pos[1]))

        anchor_temp, probe_temp, delta_temp = compute_point_measurements(
            processed_temp_frame,
            anchor_sensor_pt=self.anchor_sensor_pt,
            hover_heatmap_pos=hover_hm_pos,
            out_w=out_w,
            out_h=out_h,
        )

        roi_stats = compute_roi_measurements(processed_temp_frame, self.roi_sensor_rect)

        profile_res = None
        profile_stats = None
        if self.profile_enabled:
            profile_res = sample_line_profile(
                processed_temp_frame,
                anchor_sensor_pt=self.anchor_sensor_pt,
                hover_heatmap_pos=hover_hm_pos,
                out_w=out_w,
                out_h=out_h,
            )
            if profile_res is not None:
                p_vals = profile_res[0]
                profile_stats = (
                    float(np.min(p_vals)),
                    float(np.mean(p_vals, dtype=np.float64)),
                    float(np.max(p_vals)),
                )

        self._last_metrics = {
            "avg": avg_temp,
            "min": frame_min_c,
            "max": frame_max_c,
            "center": center_temp,
            "profile_stats": list(profile_stats) if profile_stats is not None else None,
            "roi_stats": list(roi_stats) if roi_stats is not None else None,
        }

        # -------------------------------------------------------------------
        # VISUALIZATION PIPELINE (SEPARATE FROM METROLOGY MATRIX)
        # -------------------------------------------------------------------
        if self.mfsr_enabled and self.last_sr_temp is not None and self.last_sr_temp.shape == (cur_h * 2, cur_w * 2):
            vis_temp = self.last_sr_temp
            hr_factor = 2.0
        else:
            vis_temp = processed_temp_frame
            hr_factor = 1.0

        eff_noise = estimate_noise_sigma(processed_temp_frame)

        if self.bilateral_enabled:
            vis_temp = apply_bilateral_3x3_temp(vis_temp, sigma_temp=self.bilateral_temp_sigma)

        if self.deconv_strength > 1e-4:
            vis_temp = self.wiener_deconv.apply(
                vis_temp,
                strength=self.deconv_strength,
                noise_sigma=eff_noise,
                hr_factor=hr_factor,
            )

        heatmap, cmap_name = render_thermal_visual(
            vis_temp,
            t_min_int=scale_min_int,
            t_max_int=scale_max_int,
            contrast=self.alpha,
            gamma=self.gamma,
            out_w=out_w,
            out_h=out_h,
            blur_level=self.blur_level,
            colormap_idx=self.colormap_idx,
            dde_mode=self.dde_mode,
            dde_strength=self.dde_strength,
            noise_sigma=eff_noise,
            hr_factor=hr_factor,
            deconv_active=(self.deconv_strength > 1e-4),
            stat_mapper=self.stat_mapper,
            update_stat_lut=update_trackers,
        )

        active_stat_lut = (
            self.stat_mapper.get_lut_for_domain(scale_min_int, scale_max_int)
            if self.dde_mode == "dde_stat"
            else None
        )

        heatmap, iso_pct = apply_isotherm_overlay(
            heatmap,
            processed_temp_frame,
            iso_mode=self.iso_mode,
            iso_temp=self.iso_temp,
            iso_band=self.iso_band,
        )

        alarm_tripped = bool(self.iso_alarm_enabled and self.iso_mode == "above" and iso_pct > 0.0)
        self._last_alarm_tripped = alarm_tripped
        if alarm_tripped and update_trackers and (time.monotonic() - self._last_beep_time) >= 1.5:
            self._last_beep_time = time.monotonic()
            QtWidgets.QApplication.beep()

        if self.args.clean_snap:
            self.last_clean_img = heatmap.copy()

        label_font = 0.56 if out_w >= 640 else 0.46

        def sensor_center_to_px(col: int, row: int):
            px = int(round((float(col) + 0.5) * float(out_w) / float(cur_w)))
            py = int(round((float(row) + 0.5) * float(out_h) / float(cur_h)))
            return px, py

        cx, cy = out_w // 2, out_h // 2
        cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 2)
        cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 2)
        cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (0, 0, 0), 1)
        cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 1)
        ctr_lbl = f"{format_temp_01(center_temp, self.use_kelvin)} {u}"
        draw_label_near_point(heatmap, ctr_lbl, cx, cy, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=-12)

        if self.markers_enabled:
            if max_state is not None:
                scol, srow, smax_c = max_state
                mx, my = sensor_center_to_px(scol, srow)
                cv2.circle(heatmap, (mx, my), 6, (0, 0, 0), 2)
                cv2.circle(heatmap, (mx, my), 6, (0, 0, 255), -1)
                smax_lbl = f"{format_temp_01(smax_c, self.use_kelvin)} {u}"
                draw_label_near_point(heatmap, smax_lbl, mx, my, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=4)

            if min_state is not None:
                scol, srow, smin_c = min_state
                lx, ly = sensor_center_to_px(scol, srow)
                cv2.circle(heatmap, (lx, ly), 6, (0, 0, 0), 2)
                cv2.circle(heatmap, (lx, ly), 6, (255, 0, 0), -1)
                smin_lbl = f"{format_temp_01(smin_c, self.use_kelvin)} {u}"
                draw_label_near_point(heatmap, smin_lbl, lx, ly, out_w, out_h, label_font, (0, 255, 255), dx=12, dy=4)

        active_roi = self.roi_sensor_rect
        if self._roi_drag_start is not None and self._roi_drag_cur is not None:
            x0, y0 = self._roi_drag_start
            x1, y1 = self._roi_drag_cur
            active_roi = (min(x0, x1), min(y0, y1), max(x0, x1) + 1, max(y0, y1) + 1)

        if active_roi is not None:
            rx0, ry0, rx1, ry1 = active_roi
            px0 = int(round(rx0 * float(out_w) / float(cur_w)))
            py0 = int(round(ry0 * float(out_h) / float(cur_h)))
            px1 = max(px0 + 1, int(round(rx1 * float(out_w) / float(cur_w))) - 1)
            py1 = max(py0 + 1, int(round(ry1 * float(out_h) / float(cur_h))) - 1)
            cv2.rectangle(heatmap, (px0, py0), (px1, py1), (0, 0, 0), 3)
            cv2.rectangle(heatmap, (px0, py0), (px1, py1), (255, 210, 120), 1)
            if roi_stats is not None and self._roi_drag_start is None:
                r_min, r_avg, r_max = roi_stats
                roi_lbl = (
                    f"ROI {format_temp_01(r_min, self.use_kelvin)}/"
                    f"{format_temp_01(r_avg, self.use_kelvin)}/"
                    f"{format_temp_01(r_max, self.use_kelvin)}{u}"
                )
                lbl_y = py0 - 8 if py0 > 24 else min(out_h - 6, py1 + 16)
                lbl_w = cv2.getTextSize(roi_lbl, cv2.FONT_HERSHEY_SIMPLEX, label_font * 0.85, 1)[0][0]
                lbl_x = min(px0, max(4, out_w - lbl_w - 6))
                draw_outlined_text(heatmap, roi_lbl, (lbl_x, lbl_y), label_font * 0.85, (255, 210, 120), 1)

        if self.anchor_sensor_pt is not None and anchor_temp is not None:
            asx, asy = self.anchor_sensor_pt
            ax, ay = sensor_center_to_px(asx, asy)
            cv2.circle(heatmap, (ax, ay), 7, (0, 0, 0), 2)
            cv2.circle(heatmap, (ax, ay), 5, (0, 220, 255), -1)
            a_lbl = f"A: {format_temp_01(anchor_temp, self.use_kelvin)} {u}"
            draw_label_near_point(heatmap, a_lbl, ax, ay, out_w, out_h, label_font * 0.92, (0, 220, 255), dx=12, dy=8)

        if hover_hm_pos is not None and probe_temp is not None:
            hx, hy = hover_hm_pos
            probe_label = f"P: {format_temp_01(probe_temp, self.use_kelvin)} {u}"
            if delta_temp is not None and self.anchor_sensor_pt is not None:
                probe_label = f"{probe_label} (dT {format_delta_01(delta_temp, signed=True)})"
                ax, ay = sensor_center_to_px(self.anchor_sensor_pt[0], self.anchor_sensor_pt[1])
                cv2.line(heatmap, (ax, ay), (hx, hy), (0, 220, 255), 1, cv2.LINE_AA)

            draw_label_near_point(heatmap, probe_label, hx, hy, out_w, out_h, label_font * 0.95, (120, 255, 120), dx=14, dy=-10)

        if profile_res is not None:
            draw_line_profile_overlay(heatmap, profile_res, cur_w, cur_h, self.use_kelvin, hover_hm_pos)

        if ffc_active:
            draw_outlined_text(heatmap, "FFC", (out_w - 46, 22), 0.52, (0, 200, 255), 1)
        elif self.paused:
            draw_outlined_text(heatmap, "PAUSED", (out_w - 78, 22), 0.52, (0, 220, 255), 1)

        if write_video and self.recording and self.video_writer is not None:
            elapsed_sec = self._active_record_elapsed()
            self.elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_sec))

        active_copied_key = self._copied_flash_key if time.monotonic() < self._copied_flash_until else None
        if active_copied_key is None:
            self._copied_flash_key = None

        main_parts = []
        if self.hud:
            sections = self._build_hud_sections(
                auto_thr=auto_thr,
                iso_pct=iso_pct,
                cmap_name=cmap_name,
            )
            hud_panel, copy_hitboxes = render_hud_panel(
                out_h,
                self.hud_layout,
                sections,
                hovered_copy_key=self._hovered_copy_key,
                copied_flash_key=active_copied_key,
            )
            self.last_hud_w = hud_panel.shape[1]
            self.hud_copy_hitboxes = copy_hitboxes
            main_parts.append(hud_panel)
        else:
            self.hud_copy_hitboxes = {}

        main_parts.append(heatmap)

        if self.colorbar_enabled:
            bar_panel = render_colorbar_panel(
                out_h,
                colormap_idx=self.colormap_idx,
                t_min_int=scale_min_int,
                t_max_int=scale_max_int,
                contrast=self.alpha,
                gamma=self.gamma,
                locked=self.scale_bounds.locked,
                use_kelvin=self.use_kelvin,
                anchor_temp=anchor_temp,
                probe_temp=probe_temp,
                iso_mode=self.iso_mode,
                iso_temp=self.iso_temp,
                iso_band=self.iso_band,
                phe_active=(self.dde_mode == "dde_phe"),
                stat_active=(self.dde_mode == "dde_stat"),
                stat_lut=active_stat_lut,
                lut_cache=self.colorbar_cache,
            )
            main_parts.append(bar_panel)

        main_scene = np.hstack(main_parts) if len(main_parts) > 1 else heatmap

        disp_min = float(min_state[2]) if min_state is not None else float(frame_min_c)
        disp_max = float(max_state[2]) if max_state is not None else float(frame_max_c)

        status_bar = render_status_bar(
            width=main_scene.shape[1],
            avg_temp=avg_temp,
            min_temp=disp_min,
            max_temp=disp_max,
            center_temp=center_temp,
            cursor_temp=probe_temp,
            point_a_temp=anchor_temp,
            delta_temp=delta_temp,
            use_kelvin=self.use_kelvin,
            iso_mode=self.iso_mode,
            iso_temp=self.iso_temp,
            iso_band=self.iso_band,
            iso_pct=iso_pct,
            profile_enabled=self.profile_enabled,
            profile_stats=profile_stats,
            roi_stats=roi_stats,
            ffc_active=ffc_active,
            paused=self.paused,
            alarm_tripped=alarm_tripped,
            alert_text=self._active_alert(stream_frozen=stream_frozen),
            recording=self.recording,
            record_elapsed=self.elapsed_str,
            show_rec_badge=(self.recording and not self.hud),
        )
        display_img = np.vstack([main_scene, status_bar])
        self.last_display_img = display_img

        self.canvas.set_copy_hitboxes(self.hud_copy_hitboxes)
        self.canvas.set_heatmap_source_rect(QtCore.QRect(self.last_hud_w, 0, out_w, out_h))
        self.canvas.set_bgr_frame(display_img, fullscreen=self.fullscreen)

        if write_video and self.recording and self.video_writer is not None and self.video_writer.isOpened():
            elapsed_sec = self._active_record_elapsed()
            target_count = int(elapsed_sec * FPS) + 1
            repeats = max(0, min(5, target_count - self._rec_frames_written))
            for _ in range(repeats):
                self.video_writer.write(display_img)
                self._rec_frames_written += 1

    @QtCore.Slot()
    def on_frame_available(self):
        frame = self.worker.take_latest_frame()
        if frame is None:
            return

        now = time.monotonic()
        self._fps_stamps.append(now)
        if len(self._fps_stamps) >= 2:
            dt = self._fps_stamps[-1] - self._fps_stamps[0]
            if dt > 1e-3:
                self.measured_fps = (len(self._fps_stamps) - 1) / dt

        if self.paused and self.last_processed_temp is not None:
            return

        thdata = frame[SENSOR_H:]
        if self._prev_thdata is not None and np.array_equal(thdata, self._prev_thdata):
            self._frozen_frame_count += 1
        else:
            self._frozen_frame_count = 0
            self._prev_thdata = thdata.copy()

        ffc_active = 2 <= self._frozen_frame_count <= 60
        stream_frozen = self._frozen_frame_count > 60

        if (ffc_active or stream_frozen) and self.last_processed_temp is not None:
            processed_temp_frame = self.last_processed_temp
        else:
            raw_sensor_temp = parse_raw_temp_frame(thdata)
            self.last_raw_sensor_temp = raw_sensor_temp

            if self.user_nuc.capturing:
                done = self.user_nuc.feed_raw_frame(raw_sensor_temp)
                if done:
                    self.temp_filter.reset()
                    self.super_res.reset()
                    self.stat_mapper.reset()
                    self.max_tracker.reset()
                    self.min_tracker.reset()
                    self.scale_bounds.reset()
                    self._last_max_state = None
                    self._last_min_state = None
                    self._set_alert("1-PT USER NUC CALIBRATED!", 3.0)

            processed_temp_frame = self._process_raw_sensor_frame(raw_sensor_temp, update_temporal=True)
            self.last_processed_temp = processed_temp_frame

        self._render_from_processed_temp(
            processed_temp_frame,
            ffc_active=ffc_active,
            stream_frozen=stream_frozen,
            write_video=True,
            update_trackers=not (ffc_active or stream_frozen),
        )

    def closeEvent(self, event: QtGui.QCloseEvent):
        self.hide()
        if not self.args.no_profile:
            save_user_profile(self._export_profile_dict(), self.profile_path)
        self.offline_timer.stop()
        self._snap_timer.stop()
        self._center_timer.stop()
        self._copy_flash_timer.stop()
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.worker is not None:
            try:
                self.worker.frame_available.disconnect(self.on_frame_available)
            except Exception:
                pass
            try:
                self.worker.status_changed.disconnect(self.on_camera_status)
            except Exception:
                pass
            if self.worker.isRunning():
                self.worker.requestInterruption()
                if not self.worker.wait(3000):
                    self.worker.terminate()
                    self.worker.wait(500)
        super().closeEvent(event)


def main() -> int:
    args = parse_args()
    save_dir = resolve_filesystem_path(args.outdir, DEFAULT_OUTDIR)
    profile_path = resolve_filesystem_path(args.profile_path, PROFILE_PATH)
    cfg = merge_profile_and_args(args, profile_path)
    print_terminal_help(save_dir, profile_path, args.no_profile)

    device_source = resolve_video_device(args.device)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())

    worker = CameraWorker(device_source)
    window = ThermalMainWindow(args, cfg, worker, save_dir=save_dir, profile_path=profile_path)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
