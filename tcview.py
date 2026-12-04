#!/usr/bin/env python3
"""
Refactored thermal viewer for Topdon TC001 (256x192 thermal + 256x192 telemetry in 256x384 YUYV)
with a native PyQt5 dark-theme window (no toolbar, no RGB status strip,
and automatic window centering on every scale change).

Strict processing pipeline:
  1. RAW data     : 16-bit telemetry -> Celsius float32 matrix
  2. TEMPNR       : Power-of-two motion-aware temporal denoising (1=OFF .. 256 frames)
  3. BILATERAL    : Toggleable 3x3 edge-preserving bilateral filter (spatial + temperature difference)
  4. DATA STAGE   : Temperature matrix snapshot (.npy), center/avg metrics, stabilized min/max markers,
                    hysteresis + 25-frame debounced scale bounds, anchor A, cursor P, and delta-T
  5. VISUAL STAGE : Colormap normalization, integer-only display scaling, visual-only blur,
                    dark theme status bar, and crisp HUD overlays
"""

import argparse
import math
import os
import sys
import time
import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets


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
    ("Inv Rainbow", cv2.COLORMAP_RAINBOW, True),
]

SENSOR_W = 256
SENSOR_H = 192
FPS = 25.0
TEMPORAL_PRESETS = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256]
MAX_TEMPORAL_FRAMES = TEMPORAL_PRESETS[-1]
WINDOW_NAME = "Thermal"

# US QWERTY physical key codes + same-key Cyrillic equivalents for layout independence
PHYSICAL_KEY_GROUPS = {
    "BLUR_UP": {ord("a"), ord("A"), ord("ф"), ord("Ф")},
    "BLUR_DOWN": {ord("z"), ord("Z"), ord("я"), ord("Я")},
    "THRESH_UP": {ord("s"), ord("S"), ord("ы"), ord("Ы"), ord("і"), ord("І")},
    "THRESH_DOWN": {ord("x"), ord("X"), ord("ч"), ord("Ч")},
    "SCALE_UP": {ord("d"), ord("D"), ord("в"), ord("В")},
    "SCALE_DOWN": {ord("c"), ord("C"), ord("с"), ord("С")},
    "CONTRAST_UP": {ord("f"), ord("F"), ord("а"), ord("А")},
    "CONTRAST_DOWN": {ord("v"), ord("V"), ord("м"), ord("М")},
    "TEMPNR_UP": {ord("t"), ord("T"), ord("е"), ord("Е")},
    "TEMPNR_DOWN": {ord("y"), ord("Y"), ord("н"), ord("Н"), ord("ї"), ord("Ї")},
    "BILATERAL": {ord("b"), ord("B"), ord("и"), ord("И")},
    "COLORBAR": {ord("k"), ord("K"), ord("л"), ord("Л")},
    "CLEAR_ANCHOR": {ord("g"), ord("G"), ord("п"), ord("П")},
    "COLORMAP": {ord("m"), ord("M"), ord("ь"), ord("Ь")},
    "HUD": {ord("h"), ord("H"), ord("р"), ord("Р")},
    "SNAPSHOT": {ord("p"), ord("P"), ord("з"), ord("З")},
    "REC_START": {ord("r"), ord("R"), ord("к"), ord("К")},
    "REC_STOP": {ord("o"), ord("O"), ord("щ"), ord("Щ")},
    "FULLSCREEN": {ord("w"), ord("W"), ord("ц"), ord("Ц")},
    "QUIT": {27, QtCore.Qt.Key_Escape},
}

KEYBINDINGS_LINES = [
    "A - Z : BLUR + / - (VISUAL ONLY)",
    "S - X : THRESHOLD + / -",
    "D - C : SCALE + / - (INTEGER 1X..5X)",
    "F - V : CONTRAST + / - (VISUAL ONLY)",
    "T - Y : TEMPNR FRAMES (1=OFF, 2, 4, 8, 16, 32, 64, 128, 256)",
    "B     : TOGGLE 3X3 BILATERAL FILTER",
    "K     : TOGGLE COLORBAR",
    "G     : CLEAR POINT A (LMB SET / RMB CLEAR)",
    "M     : NEXT COLORMAP",
    "H     : TOGGLE HUD",
    "P     : SNAPSHOT PNG + TEMP MATRIX (.NPY)",
    "R - O : START / STOP RECORD",
    "W     : TOGGLE FULLSCREEN",
    "ESC   : QUIT",
]


def build_dark_palette() -> QtGui.QPalette:
    palette = QtGui.QPalette()
    bg = QtGui.QColor(18, 18, 22)
    panel = QtGui.QColor(26, 26, 32)
    text = QtGui.QColor(232, 234, 240)
    disabled = QtGui.QColor(120, 124, 134)
    highlight = QtGui.QColor(52, 108, 168)

    palette.setColor(QtGui.QPalette.Window, bg)
    palette.setColor(QtGui.QPalette.WindowText, text)
    palette.setColor(QtGui.QPalette.Base, panel)
    palette.setColor(QtGui.QPalette.AlternateBase, bg)
    palette.setColor(QtGui.QPalette.ToolTipBase, panel)
    palette.setColor(QtGui.QPalette.ToolTipText, text)
    palette.setColor(QtGui.QPalette.Text, text)
    palette.setColor(QtGui.QPalette.Button, panel)
    palette.setColor(QtGui.QPalette.ButtonText, text)
    palette.setColor(QtGui.QPalette.BrightText, QtGui.QColor(255, 90, 90))
    palette.setColor(QtGui.QPalette.Link, QtGui.QColor(110, 180, 255))
    palette.setColor(QtGui.QPalette.Highlight, highlight)
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor(255, 255, 255))

    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, disabled)
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, disabled)
    palette.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, disabled)
    return palette


def match_qt_action(event: QtGui.QKeyEvent):
    key_code = int(event.key())
    if key_code in PHYSICAL_KEY_GROUPS["QUIT"]:
        return "QUIT"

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
    else:
        for p in reversed(TEMPORAL_PRESETS):
            if p < current:
                return p
        return TEMPORAL_PRESETS[0]


class ExtremumTracker:
    """Stabilizes min/max coordinates and temperatures against frame-to-frame noise."""

    def __init__(self, window_size: int = 8, hysteresis: float = 0.4):
        self.window_size = max(1, int(window_size))
        self.hysteresis = max(0.0, float(hysteresis))
        self.samples = []
        self.active = False

    def update(self, col: int, row: int, temp_val: float, should_show: bool):
        if not should_show and not self.active:
            return None

        if not should_show and self.active:
            if len(self.samples) == 0:
                self.active = False
                return None
            last_t = self.samples[-1][2]
            if abs(temp_val - last_t) > max(self.hysteresis, 1.5):
                self.active = False
                self.samples.clear()
                return None

        self.samples.append((float(col), float(row), float(temp_val)))
        if len(self.samples) > self.window_size:
            self.samples.pop(0)

        arr = np.asarray(self.samples, dtype=np.float32)
        smooth_col = int(round(float(np.mean(arr[:, 0]))))
        smooth_row = int(round(float(np.mean(arr[:, 1]))))
        smooth_temp = round(float(np.mean(arr[:, 2])), 1)
        self.active = True
        return smooth_col, smooth_row, smooth_temp

    def reset(self):
        self.active = False
        self.samples.clear()


class ScaleBoundsController:
    """
    Updates integer colorbar bounds only when marker-derived bounds shift by
    at least `min_delta` (0.5 C) and hold steady for at least `confirm_frames` (25).
    """

    def __init__(self, min_delta: float = 0.5, confirm_frames: int = 25):
        self.min_delta = float(min_delta)
        self.confirm_frames = max(1, int(confirm_frames))

        self.t_min_int = None
        self.t_max_int = None

        self._cand_max = None
        self._cand_max_count = 0

        self._cand_min = None
        self._cand_min_count = 0

    def reset(self):
        self.t_min_int = None
        self.t_max_int = None
        self._cand_max = None
        self._cand_max_count = 0
        self._cand_min = None
        self._cand_min_count = 0

    def update(self, max_state, min_state, frame_max_c: float, frame_min_c: float):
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

        if abs(float(target_max) - float(self.t_max_int)) >= self.min_delta:
            if self._cand_max == target_max:
                self._cand_max_count += 1
            else:
                self._cand_max = target_max
                self._cand_max_count = 1

            if self._cand_max_count >= self.confirm_frames:
                self.t_max_int = target_max
                self._cand_max = None
                self._cand_max_count = 0
        else:
            self._cand_max = None
            self._cand_max_count = 0

        if abs(float(target_min) - float(self.t_min_int)) >= self.min_delta:
            if self._cand_min == target_min:
                self._cand_min_count += 1
            else:
                self._cand_min = target_min
                self._cand_min_count = 1

            if self._cand_min_count >= self.confirm_frames:
                self.t_min_int = target_min
                self._cand_min = None
                self._cand_min_count = 0
        else:
            self._cand_min = None
            self._cand_min_count = 0

        if self.t_max_int <= self.t_min_int:
            self.t_max_int = self.t_min_int + 1

        return self.t_min_int, self.t_max_int


class TemporalTempFilter:
    """Motion-aware temporal filter parameterized by equivalent frame window N."""

    def __init__(self, num_frames: int = 2, alpha_fast: float = 0.85, delta_thresh: float = 2.5):
        self.num_frames = nearest_temporal_preset(num_frames)
        self.alpha_fast = float(alpha_fast)
        self.delta_thresh = float(delta_thresh)
        self.state = None

    def set_frames(self, num_frames: int):
        new_val = nearest_temporal_preset(num_frames)
        if new_val != self.num_frames:
            self.num_frames = new_val
            if self.num_frames == 1:
                self.state = None

    @property
    def alpha_static(self) -> float:
        if self.num_frames <= 1:
            return 1.0
        return 2.0 / (self.num_frames + 1.0)

    def update(self, temp_frame: np.ndarray) -> np.ndarray:
        if self.num_frames <= 1:
            self.state = None
            return temp_frame.astype(np.float32, copy=False)

        cur = temp_frame.astype(np.float32, copy=False)
        if self.state is None or self.state.shape != cur.shape:
            self.state = cur.copy()
            return self.state

        diff = np.abs(cur - self.state)
        weights = np.where(diff > self.delta_thresh, self.alpha_fast, self.alpha_static).astype(np.float32)
        self.state = (1.0 - weights) * self.state + weights * cur
        return self.state

    def reset(self):
        self.state = None


def apply_bilateral_3x3_temp(temp_frame: np.ndarray, sigma_temp: float = 1.5) -> np.ndarray:
    """
    Edge-preserving 3x3 bilateral filter on temperature matrix (float32, in Celsius).
    Weights combine 3x3 spatial proximity (d=3, sigmaSpace=1.0) and temperature similarity (sigmaColor).
    """
    src = temp_frame.astype(np.float32, copy=False)
    return cv2.bilateralFilter(src, d=3, sigmaColor=float(sigma_temp), sigmaSpace=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topdon TC001 Thermal Camera Viewer")
    parser.add_argument("--device", type=int, default=0, help="V4L2 device index (e.g. 0)")
    parser.add_argument("--scale", type=int, default=5, help="Integer display scale multiplier (1..5)")
    parser.add_argument("--colormap", type=int, default=0, help="Initial colormap index (0..10)")
    parser.add_argument("--blur", type=int, default=0, help="Initial visual-only blur level (0..10)")
    parser.add_argument("--contrast", type=float, default=1.0, help="Initial visual contrast alpha (default: 1.0)")
    parser.add_argument("--threshold", type=float, default=2.0, help="Min/max label threshold above/below avg (C)")
    parser.add_argument("--track-window", type=int, default=8, help="Frames window for min/max marker stabilization")
    parser.add_argument(
        "--temp-frames",
        type=int,
        default=2,
        help="Temporal denoise averaging frames (1=OFF, 2, 4, 8, 16, 32, 64, 128, 256)",
    )
    parser.add_argument("--no-bilateral", action="store_true", help="Start with 3x3 bilateral filter disabled")
    parser.add_argument(
        "--bilateral-temp-sigma",
        type=float,
        default=1.5,
        help="Temperature difference sigma in Celsius for 3x3 bilateral filter (default: 1.5)",
    )
    parser.add_argument("--no-colorbar", action="store_true", help="Start with side colorbar hidden")
    parser.add_argument("--no-hud", action="store_true", help="Start with HUD hidden")
    parser.add_argument("--outdir", type=str, default=".", help="Directory for snapshots and recordings")
    return parser.parse_args()


def print_terminal_help():
    print("\n=== TOPDON TC001 VIEWER - HOTKEYS (US QWERTY) ===")
    for line in KEYBINDINGS_LINES:
        print(f"  {line}")
    print("  LMB   : SET ANCHOR POINT A FOR DELTA-T")
    print("  RMB   : CLEAR ANCHOR POINT A")
    print("================================================\n")


# ---------------------------------------------------------------------------
# STAGE 1: RAW DATA DECODING
# ---------------------------------------------------------------------------
def raw_to_celsius(raw_values: np.ndarray) -> np.ndarray:
    return (raw_values / 64.0) - 273.15


def parse_raw_temp_frame(thdata: np.ndarray) -> np.ndarray:
    hi = thdata[..., 0].astype(np.uint16)
    lo = thdata[..., 1].astype(np.uint16)
    raw_frame = (lo << 8) | hi
    return raw_to_celsius(raw_frame.astype(np.float32))


# ---------------------------------------------------------------------------
# STAGE 4: DATA & METROLOGY CALCULATIONS (ON FILTERED TEMPERATURE MATRIX)
# ---------------------------------------------------------------------------
def extract_metrics(temp_frame: np.ndarray, max_tracker: ExtremumTracker, min_tracker: ExtremumTracker, threshold: float):
    center_temp = round(float(temp_frame[SENSOR_H // 2, SENSOR_W // 2]), 2)
    avg_temp = round(float(np.mean(temp_frame)), 2)

    temp_locate = cv2.GaussianBlur(temp_frame, (3, 3), 0)

    min_idx = int(np.argmin(temp_locate))
    min_row, min_col = divmod(min_idx, SENSOR_W)
    min_val_c = float(temp_frame[min_row, min_col])

    max_idx = int(np.argmax(temp_locate))
    max_row, max_col = divmod(max_idx, SENSOR_W)
    max_val_c = float(temp_frame[max_row, max_col])

    show_max = max_val_c > (avg_temp + threshold)
    show_min = min_val_c < (avg_temp - threshold)

    max_state = max_tracker.update(max_col, max_row, max_val_c, show_max)
    min_state = min_tracker.update(min_col, min_row, min_val_c, show_min)

    return center_temp, avg_temp, max_state, min_state, max_val_c, min_val_c


def compute_point_measurements(
    temp_frame: np.ndarray,
    anchor_sensor_pt,
    hover_pos,
    scale: int,
    out_w: int,
    out_h: int,
):
    """Computes anchor A, cursor P, and delta-T strictly from the processed temperature matrix."""
    anchor_temp = None
    if anchor_sensor_pt is not None:
        asx, asy = anchor_sensor_pt
        anchor_temp = float(temp_frame[asy, asx])

    probe_temp = None
    delta_temp = None
    if hover_pos is not None:
        hx, hy = hover_pos
        if 0 <= hx < out_w and 0 <= hy < out_h:
            sx = max(0, min(SENSOR_W - 1, int(hx) // int(scale)))
            sy = max(0, min(SENSOR_H - 1, int(hy) // int(scale)))
            probe_temp = float(temp_frame[sy, sx])
            if anchor_temp is not None:
                delta_temp = probe_temp - anchor_temp

    return anchor_temp, probe_temp, delta_temp


def save_snapshot(outdir: str, temp_matrix: np.ndarray, visual_image: np.ndarray) -> str:
    """Saves both the processed temperature matrix (.npy) and the rendered PNG snapshot."""
    os.makedirs(outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    npy_path = os.path.join(outdir, f"TC001_{stamp}.npy")
    png_path = os.path.join(outdir, f"TC001_{stamp}.png")
    np.save(npy_path, temp_matrix.astype(np.float32))
    cv2.imwrite(png_path, visual_image)
    return time.strftime("%H:%M:%S")


# ---------------------------------------------------------------------------
# STAGE 5: VISUALIZATION & BLUR (DISPLAY ONLY, INTEGER PIXEL GRID)
# ---------------------------------------------------------------------------
def temp_to_norm_u8(temp_frame: np.ndarray, t_min_int: int, t_max_int: int, contrast: float = 1.0) -> np.ndarray:
    """
    Maps temperature matrix linearly onto [0..255] using exact colorbar bounds [t_min_int, t_max_int]
    so every temperature has an identical color on the heatmap and on the colorbar.
    """
    span = float(max(1, t_max_int - t_min_int))
    norm = (temp_frame.astype(np.float32) - float(t_min_int)) / span
    norm = np.clip(norm, 0.0, 1.0)
    if abs(contrast - 1.0) > 1e-6:
        mid = 0.5
        norm = np.clip((norm - mid) * float(contrast) + mid, 0.0, 1.0)
    return np.round(norm * 255.0).astype(np.uint8)


def apply_palette(gray_u8: np.ndarray, colormap_idx: int):
    name, cmap_code, invert_rgb = COLORMAPS[colormap_idx % len(COLORMAPS)]
    colored = cv2.applyColorMap(gray_u8, cmap_code)
    if invert_rgb:
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored, name


def render_thermal_visual(
    temp_frame: np.ndarray,
    t_min_int: int,
    t_max_int: int,
    contrast: float,
    scale: int,
    blur_level: int,
    colormap_idx: int,
):
    """Builds the visual heatmap layer on an exact integer scale grid."""
    int_scale = max(1, int(scale))
    out_w = SENSOR_W * int_scale
    out_h = SENSOR_H * int_scale

    norm_u8 = temp_to_norm_u8(temp_frame, t_min_int, t_max_int, contrast=contrast)
    if int_scale == 1:
        gray_scaled = norm_u8
    else:
        gray_scaled = cv2.resize(norm_u8, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    if blur_level > 0:
        ksize = int(blur_level) * 2 + 1
        gray_scaled = cv2.blur(gray_scaled, (ksize, ksize))

    return apply_palette(gray_scaled, colormap_idx)


def create_video_writer(outdir: str, width: int, height: int) -> cv2.VideoWriter:
    os.makedirs(outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d--%H%M%S")
    filepath = os.path.join(outdir, f"{stamp}_output.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter(filepath, fourcc, FPS, (int(width), int(height)))


def draw_outlined_text(img: np.ndarray, text: str, pos, scale_font: float, fg_color, thickness: int = 1):
    x, y = int(round(pos[0])), int(round(pos[1]))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, fg_color, thickness, cv2.LINE_AA)


def render_status_bar(
    width: int,
    min_temp: float,
    max_temp: float,
    center_temp: float,
    cursor_temp,
    point_a_temp,
    delta_temp,
) -> np.ndarray:
    """
    Renders a dark bottom status strip showing MIN, MAX, CENTER, CURSOR,
    POINT A, and DELTA temperatures in Celsius.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.44 if width >= 640 else 0.36
    thickness = 1

    min_str = f"MIN:{min_temp:.2f}C"
    max_str = f"MAX:{max_temp:.2f}C"
    ctr_str = f"CTR:{center_temp:.2f}C"
    cur_str = f"CUR:{cursor_temp:.2f}C" if cursor_temp is not None else "CUR:N/A"
    pt_a_str = f"A:{point_a_temp:.2f}C" if point_a_temp is not None else "A:N/A"
    if delta_temp is not None:
        sign = "+" if delta_temp >= 0 else ""
        dlt_str = f"dT:{sign}{delta_temp:.2f}C"
    else:
        dlt_str = "dT:N/A"

    items = [
        (min_str, (120, 200, 255)),
        (max_str, (90, 120, 255)),
        (ctr_str, (0, 255, 255)),
        (cur_str, (120, 255, 120)),
        (pt_a_str, (0, 220, 255)),
        (dlt_str, (180, 255, 180) if delta_temp is not None else (170, 170, 170)),
    ]

    (_, lh), lbase = cv2.getTextSize("MIN:00.00C", font, f_scale, thickness)
    bar_h = max(24, lh + lbase + 12)
    bar = np.zeros((bar_h, int(width), 3), dtype=np.uint8)
    bar[:, :] = (14, 14, 16)
    cv2.line(bar, (0, 0), (int(width) - 1, 0), (55, 55, 62), 1)

    x_cursor = 10
    y_baseline = int((bar_h + lh - lbase) // 2) + 1
    for txt, col in items:
        (tw, _), _ = cv2.getTextSize(txt, font, f_scale, thickness)
        if x_cursor + tw + 8 > int(width):
            break
        cv2.putText(bar, txt, (x_cursor, y_baseline), font, f_scale, col, thickness, cv2.LINE_AA)
        x_cursor += tw + 14

    return bar


def render_colorbar_panel(
    height: int,
    colormap_idx: int,
    t_min_int: int,
    t_max_int: int,
    anchor_temp=None,
    probe_temp=None,
) -> np.ndarray:
    """
    Renders a vertical temperature scale (Colorbar) with integer degree labels
    every 1 C to the left of the bar, bounds from ceil(max+0.5) / floor(min-0.5),
    and unclipped glyph vertical margins.
    """
    left_label_w = 44
    bar_x0 = left_label_w + 8
    bar_w = 18
    right_marker_w = 24
    panel_w = bar_x0 + bar_w + right_marker_w

    top_pad = 18
    bot_pad = 18
    bar_h = max(40, int(height) - top_pad - bot_pad)

    panel = np.zeros((int(height), panel_w, 3), dtype=np.uint8)
    panel[:, :] = (16, 16, 18)
    cv2.rectangle(panel, (0, 0), (panel_w - 1, int(height) - 1), (60, 60, 66), 1)

    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    grad_gray = np.repeat(grad, bar_w, axis=1)
    bar_colored, _ = apply_palette(grad_gray, colormap_idx)

    y0 = top_pad
    y1 = y0 + bar_h
    panel[y0:y1, bar_x0 : bar_x0 + bar_w] = bar_colored
    cv2.rectangle(panel, (bar_x0, y0), (bar_x0 + bar_w, y1), (200, 200, 200), 1)

    span = max(1, t_max_int - t_min_int)
    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.42

    def temp_to_y(val: float) -> int:
        ratio = (float(val) - float(t_min_int)) / float(span)
        ratio = max(0.0, min(1.0, ratio))
        return int(round(y1 - ratio * bar_h))

    min_px_gap = 14
    last_drawn_y = None
    for deg in range(t_max_int, t_min_int - 1, -1):
        ty = temp_to_y(float(deg))
        cv2.line(panel, (bar_x0 - 4, ty), (bar_x0, ty), (210, 210, 210), 1)
        if last_drawn_y is None or abs(ty - last_drawn_y) >= min_px_gap or deg in (t_max_int, t_min_int):
            lbl = f"{deg}"
            (tw, th), base = cv2.getTextSize(lbl, font, f_scale, 1)
            tx = max(3, bar_x0 - 7 - tw)
            ty_text = max(th + 4, min(int(height) - base - 4, ty + th // 2))
            cv2.putText(panel, lbl, (tx, ty_text), font, f_scale, (0, 255, 255), 1, cv2.LINE_AA)
            last_drawn_y = ty

    if anchor_temp is not None:
        ay = temp_to_y(anchor_temp)
        cv2.line(panel, (bar_x0 - 2, ay), (bar_x0 + bar_w + 5, ay), (0, 220, 255), 2)
        (_, th), base = cv2.getTextSize("A", font, 0.42, 1)
        ay_txt = max(th + 4, min(int(height) - base - 4, ay + th // 2))
        cv2.putText(panel, "A", (bar_x0 + bar_w + 7, ay_txt), font, 0.42, (0, 220, 255), 1, cv2.LINE_AA)

    if probe_temp is not None:
        py = temp_to_y(probe_temp)
        cv2.line(panel, (bar_x0 - 2, py), (bar_x0 + bar_w + 5, py), (255, 255, 255), 2)
        (_, th), base = cv2.getTextSize("P", font, 0.42, 1)
        py_txt = max(th + 4, min(int(height) - base - 4, py + th // 2))
        cv2.putText(panel, "P", (bar_x0 + bar_w + 7, py_txt), font, 0.42, (120, 255, 120), 1, cv2.LINE_AA)

    return panel


def draw_single_column_hud(heatmap: np.ndarray, rows, out_w: int, out_h: int):
    """
    Draws parameters strictly in one column with generous vertical line spacing
    and exact glyph metric alignment so top/bottom strokes of characters are never clipped.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.54 if out_w >= 640 else 0.44
    thickness = 1

    max_left_w = 0
    max_right_w = 0
    max_ascent = 0
    max_descent = 0
    for left_txt, right_txt, _ in rows:
        (lw, lh), lbase = cv2.getTextSize(left_txt, font, font_scale, thickness)
        (rw, rh), rbase = cv2.getTextSize(right_txt, font, font_scale, thickness)
        max_left_w = max(max_left_w, lw)
        max_right_w = max(max_right_w, rw)
        max_ascent = max(max_ascent, lh, rh)
        max_descent = max(max_descent, lbase, rbase)

    line_h = max(25 if out_w >= 640 else 20, max_ascent + max_descent + 10)
    pad_x = 12 if out_w >= 640 else 8
    pad_y = 10 if out_w >= 640 else 6
    gap_w = 24 if out_w >= 640 else 14

    desired_box_w = pad_x * 2 + max_left_w + gap_w + max_right_w
    desired_box_h = pad_y * 2 + len(rows) * line_h

    box_w = min(desired_box_w, out_w)
    box_h = min(desired_box_h, out_h)

    cv2.rectangle(heatmap, (0, 0), (box_w, box_h), (12, 12, 14), -1)
    cv2.rectangle(heatmap, (0, 0), (box_w, box_h), (70, 70, 78), 1)

    right_edge_x = box_w - pad_x
    vertical_pad_in_row = max(4, (line_h - (max_ascent + max_descent)) // 2)

    for idx, (left_txt, right_txt, color) in enumerate(rows):
        row_top = pad_y + idx * line_h
        y_pos = int(row_top + vertical_pad_in_row + max_ascent)
        if y_pos + max_descent + 2 >= box_h:
            break
        cv2.putText(heatmap, left_txt, (pad_x, y_pos), font, font_scale, color, thickness, cv2.LINE_AA)
        if right_txt:
            (rw, _), _ = cv2.getTextSize(right_txt, font, font_scale, thickness)
            rx = max(pad_x + max_left_w + 6, right_edge_x - rw)
            if rx + rw <= box_w - 2:
                cv2.putText(heatmap, right_txt, (rx, y_pos), font, font_scale, (180, 220, 255), thickness, cv2.LINE_AA)


class DarkCanvasWidget(QtWidgets.QLabel):
    """Integer-sized QLabel that renders BGR frames without fractional rescaling or toolbar."""

    mouse_moved = QtCore.pyqtSignal(int, int)
    anchor_set = QtCore.pyqtSignal(int, int)
    anchor_cleared = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setStyleSheet("background-color: #0e0e10; border: none;")
        self.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)

    def set_bgr_frame(self, bgr_img: np.ndarray):
        h, w = bgr_img.shape[:2]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        qimg = QtGui.QImage(rgb.data, w, h, w * 3, QtGui.QImage.Format_RGB888).copy()
        self.setPixmap(QtGui.QPixmap.fromImage(qimg))
        self.setFixedSize(w, h)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        self.mouse_moved.emit(int(event.x()), int(event.y()))
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if event.button() == QtCore.Qt.LeftButton:
            self.anchor_set.emit(int(event.x()), int(event.y()))
        elif event.button() == QtCore.Qt.RightButton:
            self.anchor_cleared.emit()
        super().mousePressEvent(event)


class ThermalMainWindow(QtWidgets.QMainWindow):
    """Dark-themed PyQt5 main window with automatic centering on scale changes."""

    def __init__(self, args: argparse.Namespace, cap: cv2.VideoCapture):
        super().__init__()
        self.args = args
        self.cap = cap

        self.setWindowTitle(WINDOW_NAME)
        self.setStyleSheet("QMainWindow { background-color: #121216; color: #e8eaf0; }")

        central = QtWidgets.QWidget(self)
        central.setStyleSheet("background-color: #121216;")
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.canvas = DarkCanvasWidget(central)
        layout.addWidget(self.canvas, 0, QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.setCentralWidget(central)

        self.scale = max(1, min(5, int(args.scale)))
        self.colormap_idx = int(args.colormap) % len(COLORMAPS)
        self.blur_level = max(0, int(args.blur))
        self.alpha = max(0.1, min(3.0, round(float(args.contrast), 1)))
        self.threshold = max(0.0, float(args.threshold))
        self.temp_frames = nearest_temporal_preset(args.temp_frames)
        self.bilateral_enabled = not args.no_bilateral
        self.bilateral_temp_sigma = max(0.1, float(args.bilateral_temp_sigma))
        self.colorbar_enabled = not args.no_colorbar
        self.hud = not args.no_hud

        self.fullscreen = False
        self.recording = False
        self.video_writer = None
        self.record_start = 0.0
        self.elapsed_str = "00:00:00"
        self.last_snap_str = "NONE"

        self.hover_pos = None
        self.anchor_sensor_pt = None
        self.last_processed_temp = None
        self.last_display_img = None
        self._last_geometry_size = None
        self._needs_recenter = True

        self.max_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4)
        self.min_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4)
        self.scale_bounds = ScaleBoundsController(min_delta=0.5, confirm_frames=25)
        self.temp_filter = TemporalTempFilter(num_frames=self.temp_frames, alpha_fast=0.85, delta_thresh=2.5)

        self.canvas.mouse_moved.connect(self._on_mouse_move)
        self.canvas.anchor_set.connect(self._on_anchor_set)
        self.canvas.anchor_cleared.connect(self._on_anchor_clear)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.process_next_frame)
        self.timer.start(1)

    def _on_mouse_move(self, x: int, y: int):
        self.hover_pos = (int(x), int(y))

    def _on_anchor_set(self, x: int, y: int):
        out_w = SENSOR_W * self.scale
        out_h = SENSOR_H * self.scale
        if 0 <= x < out_w and 0 <= y < out_h:
            sx = max(0, min(SENSOR_W - 1, int(x) // self.scale))
            sy = max(0, min(SENSOR_H - 1, int(y) // self.scale))
            self.anchor_sensor_pt = (sx, sy)

    def _on_anchor_clear(self):
        self.anchor_sensor_pt = None

    def _place_window_centered(self, width: int, height: int):
        if self.fullscreen:
            return 0, 0
        app = QtWidgets.QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if app is not None and self.windowHandle() is not None and self.windowHandle().screen() is not None:
            screen = self.windowHandle().screen()

        avail = screen.availableGeometry() if screen is not None else QtCore.QRect(0, 0, 1920, 1080)

        frame = self.frameGeometry()
        extra_w = max(0, frame.width() - self.width())
        extra_h = max(0, frame.height() - self.height())

        pos_x = avail.x() + max(0, (avail.width() - (int(width) + extra_w)) // 2)
        pos_y = avail.y() + max(0, (avail.height() - (int(height) + extra_h)) // 2)

        self.move(int(pos_x), int(pos_y))
        wh = self.windowHandle()
        if wh is not None:
            wh.setPosition(int(pos_x), int(pos_y))
        return int(pos_x), int(pos_y)

    def _apply_scale_and_center(self, display_img: np.ndarray):
        if self.fullscreen:
            return
        h, w = display_img.shape[:2]
        self.canvas.setFixedSize(w, h)
        self.setMinimumSize(w, h)
        self.setMaximumSize(w, h)
        self.resize(w, h)

        def _do_recenter():
            if self.fullscreen:
                return
            px, py = self._place_window_centered(w, h)
            if abs(self.x() - px) > 4 or abs(self.y() - py) > 4:
                self.hide()
                self.move(px, py)
                self.show()
                wh = self.windowHandle()
                if wh is not None:
                    wh.setPosition(px, py)

        QtCore.QTimer.singleShot(40, _do_recenter)

    def _sync_window_geometry(self, display_img: np.ndarray):
        if self.fullscreen:
            return
        h, w = display_img.shape[:2]
        size_changed = (w, h) != self._last_geometry_size
        if size_changed:
            self._last_geometry_size = (w, h)

        if self._needs_recenter or size_changed:
            self._needs_recenter = False
            self._apply_scale_and_center(display_img)

    def _set_scale(self, new_scale: int):
        clamped = int(max(1, min(5, new_scale)))
        if clamped != self.scale:
            self.scale = clamped
            self._needs_recenter = True

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.setMinimumSize(0, 0)
            self.setMaximumSize(QtWidgets.QWIDGETSIZE_MAX, QtWidgets.QWIDGETSIZE_MAX)
            self.showFullScreen()
        else:
            self.showNormal()
            self._needs_recenter = True
            if self.last_display_img is not None:
                self._sync_window_geometry(self.last_display_img)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        action = match_qt_action(event)
        if action == "QUIT":
            self.close()
            return
        elif action == "BLUR_UP":
            self.blur_level = min(10, self.blur_level + 1)
        elif action == "BLUR_DOWN":
            self.blur_level = max(0, self.blur_level - 1)
        elif action == "THRESH_UP":
            self.threshold = round(self.threshold + 0.5, 1)
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
        elif action == "THRESH_DOWN":
            self.threshold = max(0.0, round(self.threshold - 0.5, 1))
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
        elif action == "SCALE_UP" and not self.recording:
            self._set_scale(self.scale + 1)
        elif action == "SCALE_DOWN" and not self.recording:
            self._set_scale(self.scale - 1)
        elif action == "CONTRAST_UP":
            self.alpha = min(3.0, round(self.alpha + 0.1, 1))
        elif action == "CONTRAST_DOWN":
            self.alpha = max(0.1, round(self.alpha - 0.1, 1))
        elif action == "TEMPNR_UP":
            self.temp_frames = step_temporal_frames(self.temp_frames, +1)
            self.temp_filter.set_frames(self.temp_frames)
        elif action == "TEMPNR_DOWN":
            self.temp_frames = step_temporal_frames(self.temp_frames, -1)
            self.temp_filter.set_frames(self.temp_frames)
        elif action == "BILATERAL":
            self.bilateral_enabled = not self.bilateral_enabled
            self.max_tracker.reset()
            self.min_tracker.reset()
            self.scale_bounds.reset()
        elif action == "COLORBAR" and not self.recording:
            self.colorbar_enabled = not self.colorbar_enabled
        elif action == "CLEAR_ANCHOR":
            self.anchor_sensor_pt = None
        elif action == "HUD":
            self.hud = not self.hud
        elif action == "COLORMAP":
            self.colormap_idx = (self.colormap_idx + 1) % len(COLORMAPS)
        elif action == "SNAPSHOT":
            if self.last_processed_temp is not None and self.last_display_img is not None:
                self.last_snap_str = save_snapshot(self.args.outdir, self.last_processed_temp, self.last_display_img)
        elif action == "REC_START" and not self.recording:
            if self.last_display_img is not None:
                disp_h, disp_w = self.last_display_img.shape[:2]
                self.video_writer = create_video_writer(self.args.outdir, disp_w, disp_h)
                self.recording = True
                self.record_start = time.time()
        elif action == "REC_STOP" and self.recording:
            self.recording = False
            self.elapsed_str = "00:00:00"
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
        elif action == "FULLSCREEN":
            self.toggle_fullscreen()

        super().keyPressEvent(event)

    def process_next_frame(self):
        if not self.cap.isOpened():
            self.close()
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return

        self.scale = max(1, min(5, int(self.scale)))

        # ===============================================================
        # 1. RAW DATA
        # ===============================================================
        _, thdata = np.array_split(frame, 2)
        raw_temp_frame = parse_raw_temp_frame(thdata)

        # ===============================================================
        # 2. TEMPNR (TEMPORAL DENOISING)
        # ===============================================================
        tempnr_frame = self.temp_filter.update(raw_temp_frame)

        # ===============================================================
        # 3. BILATERAL (EDGE-PRESERVING SPATIAL + THERMAL FILTER)
        # ===============================================================
        if self.bilateral_enabled:
            processed_temp_frame = apply_bilateral_3x3_temp(tempnr_frame, sigma_temp=self.bilateral_temp_sigma)
        else:
            processed_temp_frame = tempnr_frame

        self.last_processed_temp = processed_temp_frame

        # ===============================================================
        # 4. DATA & METROLOGY (MARKERS, CURSOR, SCALE BOUNDS, DELTA-T)
        # ===============================================================
        out_w = SENSOR_W * self.scale
        out_h = SENSOR_H * self.scale

        center_temp, avg_temp, max_state, min_state, frame_max_c, frame_min_c = extract_metrics(
            processed_temp_frame, self.max_tracker, self.min_tracker, self.threshold
        )

        scale_min_int, scale_max_int = self.scale_bounds.update(
            max_state, min_state, frame_max_c=frame_max_c, frame_min_c=frame_min_c
        )

        anchor_temp, probe_temp, delta_temp = compute_point_measurements(
            processed_temp_frame,
            anchor_sensor_pt=self.anchor_sensor_pt,
            hover_pos=self.hover_pos,
            scale=self.scale,
            out_w=out_w,
            out_h=out_h,
        )

        # ===============================================================
        # 5. VISUALIZATION & BLUR (DISPLAY PRESENTATION ONLY)
        # ===============================================================
        heatmap, cmap_name = render_thermal_visual(
            processed_temp_frame,
            t_min_int=scale_min_int,
            t_max_int=scale_max_int,
            contrast=self.alpha,
            scale=self.scale,
            blur_level=self.blur_level,
            colormap_idx=self.colormap_idx,
        )

        label_font = 0.56 if out_w >= 640 else 0.46

        # Center crosshair and temperature
        cx, cy = out_w // 2, out_h // 2
        cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 2)
        cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 2)
        cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (0, 0, 0), 1)
        cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 1)
        draw_outlined_text(heatmap, f"{center_temp:.2f} C", (cx + 12, cy - 12), label_font, (0, 255, 255), 1)

        # Stabilized floating max / min markers
        if max_state is not None:
            scol, srow, smax_c = max_state
            mx, my = int(scol) * self.scale, int(srow) * self.scale
            cv2.circle(heatmap, (mx, my), 6, (0, 0, 0), 2)
            cv2.circle(heatmap, (mx, my), 6, (0, 0, 255), -1)
            draw_outlined_text(heatmap, f"{smax_c:.1f} C", (mx + 12, my + 6), label_font, (0, 255, 255), 1)

        if min_state is not None:
            scol, srow, smin_c = min_state
            lx, ly = int(scol) * self.scale, int(srow) * self.scale
            cv2.circle(heatmap, (lx, ly), 6, (0, 0, 0), 2)
            cv2.circle(heatmap, (lx, ly), 6, (255, 0, 0), -1)
            draw_outlined_text(heatmap, f"{smin_c:.1f} C", (lx + 12, ly + 6), label_font, (0, 255, 255), 1)

        # Pinned anchor point A
        if self.anchor_sensor_pt is not None and anchor_temp is not None:
            asx, asy = self.anchor_sensor_pt
            ax = int(asx) * self.scale + self.scale // 2
            ay = int(asy) * self.scale + self.scale // 2
            cv2.circle(heatmap, (ax, ay), 7, (0, 0, 0), 2)
            cv2.circle(heatmap, (ax, ay), 5, (0, 220, 255), -1)
            draw_outlined_text(
                heatmap, f"A: {anchor_temp:.2f} C", (ax + 12, ay + 16), label_font * 0.92, (0, 220, 255), 1
            )

        # Cursor probe P and Delta-T line
        delta_str = "N/A"
        if self.hover_pos is not None and probe_temp is not None:
            hx, hy = int(self.hover_pos[0]), int(self.hover_pos[1])
            probe_label = f"P: {probe_temp:.2f} C"
            if delta_temp is not None and self.anchor_sensor_pt is not None:
                sign = "+" if delta_temp >= 0 else ""
                delta_str = f"{sign}{delta_temp:.2f} C"
                probe_label = f"P: {probe_temp:.2f} C (dT {sign}{delta_temp:.2f})"
                ax = int(self.anchor_sensor_pt[0]) * self.scale + self.scale // 2
                ay = int(self.anchor_sensor_pt[1]) * self.scale + self.scale // 2
                cv2.line(heatmap, (ax, ay), (hx, hy), (0, 220, 255), 1, cv2.LINE_AA)

            p_font = label_font * 0.95
            (tw, th), base = cv2.getTextSize(probe_label, cv2.FONT_HERSHEY_SIMPLEX, p_font, 1)
            tx = hx + 14 if (hx + 14 + tw) < out_w else max(4, hx - 14 - tw)
            ty = hy - 10 if (hy - 10 - th) > 4 else min(out_h - base - 4, hy + th + 12)
            draw_outlined_text(heatmap, probe_label, (tx, ty), p_font, (120, 255, 120), 1)

        if self.hud:
            if self.temp_frames <= 1:
                tempnr_label = "TEMPNR: OFF (1F)"
                tempnr_color = (0, 255, 255)
            else:
                sec_val = self.temp_frames / FPS
                tempnr_label = f"TEMPNR: {self.temp_frames}F ({sec_val:.2f}S)"
                tempnr_color = (80, 255, 160)

            anchor_hud = f"{anchor_temp:.2f} C" if anchor_temp is not None else "NONE"
            rows = [
                (f"AVG TEMP: {avg_temp:.2f} C", "", (0, 255, 255)),
                (f"ANCHOR A: {anchor_hud}", "G", (0, 220, 255) if anchor_temp is not None else (0, 255, 255)),
                (f"DELTA T: {delta_str}", "", (120, 255, 120) if delta_str != "N/A" else (0, 255, 255)),
                (f"THRESHOLD: {self.threshold:.1f} C", "S - X", (0, 255, 255)),
                (f"COLORMAP: {cmap_name.upper()}", "M", (0, 255, 255)),
                (f"BLUR: {self.blur_level}", "A - Z", (0, 255, 255)),
                (f"SCALE: {self.scale}X", "D - C", (0, 255, 255)),
                (f"CONTRAST: {self.alpha:.1f}", "F - V", (0, 255, 255)),
                (tempnr_label, "T - Y", tempnr_color),
                (
                    f"BILATERAL: {'ON' if self.bilateral_enabled else 'OFF'}",
                    "B",
                    (80, 255, 160) if self.bilateral_enabled else (0, 255, 255),
                ),
                (
                    f"COLORBAR: {'ON' if self.colorbar_enabled else 'OFF'}",
                    "K",
                    (80, 255, 160) if self.colorbar_enabled else (0, 255, 255),
                ),
                (f"SNAPSHOT: {self.last_snap_str}", "P", (0, 255, 255)),
                (
                    f"RECORDING: {self.elapsed_str}",
                    "R - O",
                    (40, 40, 255) if self.recording else (200, 200, 200),
                ),
                (f"FULLSCREEN: {'ON' if self.fullscreen else 'OFF'}", "W", (0, 255, 255)),
                ("HUD: ON", "H", (0, 255, 255)),
                ("QUIT", "ESC", (0, 255, 255)),
            ]
            draw_single_column_hud(heatmap, rows, out_w, out_h)

        if self.colorbar_enabled:
            bar_panel = render_colorbar_panel(
                out_h,
                colormap_idx=self.colormap_idx,
                t_min_int=scale_min_int,
                t_max_int=scale_max_int,
                anchor_temp=anchor_temp,
                probe_temp=probe_temp,
            )
            main_scene = np.hstack([heatmap, bar_panel])
        else:
            main_scene = heatmap

        disp_min = float(min_state[2]) if min_state is not None else float(frame_min_c)
        disp_max = float(max_state[2]) if max_state is not None else float(frame_max_c)
        status_bar = render_status_bar(
            width=main_scene.shape[1],
            min_temp=disp_min,
            max_temp=disp_max,
            center_temp=center_temp,
            cursor_temp=probe_temp,
            point_a_temp=anchor_temp,
            delta_temp=delta_temp,
        )
        display_img = np.vstack([main_scene, status_bar])
        self.last_display_img = display_img

        self._sync_window_geometry(display_img)
        self.canvas.set_bgr_frame(display_img)

        if self.recording and self.video_writer is not None:
            elapsed_sec = max(0.0, time.time() - self.record_start)
            self.elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_sec))
            self.video_writer.write(display_img)

    def closeEvent(self, event: QtGui.QCloseEvent):
        self.timer.stop()
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        super().closeEvent(event)


def main() -> int:
    args = parse_args()
    print_terminal_help()

    cap = cv2.VideoCapture(f"/dev/video{args.device}", cv2.CAP_V4L)
    if not cap.isOpened():
        print(f"Error: cannot open /dev/video{args.device}")
        return 1

    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0.0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())

    window = ThermalMainWindow(args, cap)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
