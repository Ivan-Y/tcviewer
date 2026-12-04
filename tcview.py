#!/usr/bin/env python3
"""
Refactored thermal viewer for Topdon TC001 (256x192 thermal + 256x192 telemetry in 256x384 YUYV).
Includes power-of-two multi-frame temporal denoising (1=OFF .. 256 frames),
toggleable 3x3 edge-preserving bilateral filter (spatial + temperature difference),
stabilized min/max markers, cursor temperature readout, delta-T measurement between
a pinned point (left click) and cursor, side colorbar legend with 1 C degree ticks on the left,
single-column HUD, and layout-independent US QWERTY hotkey handling.
"""

import argparse
import io
import math
import os
import time
import cv2
import numpy as np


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
TEMPORAL_PRESETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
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
    "QUIT": {27, 0xFF1B},  # ESC / X11 XK_Escape
}

KEYBINDINGS_LINES = [
    "A - Z : BLUR + / -",
    "S - X : THRESHOLD + / -",
    "D - C : SCALE + / -",
    "F - V : CONTRAST + / -",
    "T - Y : TEMPNR FRAMES (1=OFF, 2, 4, 8, 16, 32, 64, 128, 256)",
    "B     : TOGGLE 3X3 BILATERAL FILTER",
    "K     : TOGGLE COLORBAR",
    "G     : CLEAR POINT A (LMB SET / RMB CLEAR)",
    "M     : NEXT COLORMAP",
    "H     : TOGGLE HUD",
    "P     : SNAPSHOT PNG",
    "R - O : START / STOP RECORD",
    "W     : TOGGLE FULLSCREEN",
    "ESC   : QUIT",
]


def match_action(raw_key: int):
    if raw_key < 0:
        return None
    candidates = {raw_key, raw_key & 0xFF, raw_key & 0xFFFF}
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
            return temp_frame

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


class TemporalImageFilter:
    """Motion-aware temporal filter on BGR frames parameterized by frame window N."""

    def __init__(self, num_frames: int = 2, alpha_fast: float = 0.85, delta_thresh: float = 18.0):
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

    def update(self, bgr_frame: np.ndarray) -> np.ndarray:
        if self.num_frames <= 1:
            self.state = None
            return bgr_frame

        cur = bgr_frame.astype(np.float32, copy=False)
        if self.state is None or self.state.shape != cur.shape:
            self.state = cur.copy()
            return bgr_frame

        diff = np.max(np.abs(cur - self.state), axis=2, keepdims=True)
        weights = np.where(diff > self.delta_thresh, self.alpha_fast, self.alpha_static).astype(np.float32)
        self.state = (1.0 - weights) * self.state + weights * cur
        return np.clip(self.state, 0, 255).astype(np.uint8)

    def reset(self):
        self.state = None


def apply_bilateral_3x3_temp(temp_frame: np.ndarray, sigma_temp: float = 1.5) -> np.ndarray:
    """
    Edge-preserving 3x3 bilateral filter on temperature matrix (float32, in Celsius).
    Weights combine 3x3 spatial proximity (d=3, sigmaSpace=1.0) and temperature similarity (sigmaColor).
    """
    src = temp_frame.astype(np.float32, copy=False)
    return cv2.bilateralFilter(src, d=3, sigmaColor=float(sigma_temp), sigmaSpace=1.0)


def apply_bilateral_3x3_bgr(bgr_frame: np.ndarray, sigma_color: float = 25.0) -> np.ndarray:
    """
    Edge-preserving 3x3 bilateral filter on sensor BGR frame (d=3, sigmaSpace=1.0).
    """
    return cv2.bilateralFilter(bgr_frame, d=3, sigmaColor=float(sigma_color), sigmaSpace=1.0)


def is_raspberrypi() -> bool:
    try:
        with io.open("/sys/firmware/devicetree/base/model", "r") as model_file:
            return "raspberry pi" in model_file.read().lower()
    except Exception:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topdon TC001 Thermal Camera Viewer")
    parser.add_argument("--device", type=int, default=0, help="V4L2 device index (e.g. 0)")
    parser.add_argument("--scale", type=int, default=5, help="Display scale multiplier (1..5)")
    parser.add_argument("--colormap", type=int, default=0, help="Initial colormap index (0..10)")
    parser.add_argument("--blur", type=int, default=0, help="Initial blur level (0..10)")
    parser.add_argument("--contrast", type=float, default=1.2, help="Initial contrast alpha (0.1..3.0)")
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


def raw_to_celsius(raw_values):
    return (raw_values / 64.0) - 273.15


def parse_raw_temp_frame(thdata: np.ndarray) -> np.ndarray:
    hi = thdata[..., 0].astype(np.uint16)
    lo = thdata[..., 1].astype(np.uint16)
    raw_frame = (lo << 8) | hi
    return raw_to_celsius(raw_frame.astype(np.float32))


def extract_metrics(temp_frame: np.ndarray, max_tracker: ExtremumTracker, min_tracker: ExtremumTracker, threshold: float):
    center_temp = round(float(temp_frame[SENSOR_H // 2, SENSOR_W // 2]), 2)
    avg_temp = round(float(np.mean(temp_frame)), 2)

    temp_smooth = cv2.GaussianBlur(temp_frame, (5, 5), 0)

    min_idx = int(np.argmin(temp_smooth))
    min_row, min_col = divmod(min_idx, SENSOR_W)
    min_raw_c = float(temp_frame[min_row, min_col])

    max_idx = int(np.argmax(temp_smooth))
    max_row, max_col = divmod(max_idx, SENSOR_W)
    max_raw_c = float(temp_frame[max_row, max_col])

    show_max = max_raw_c > (avg_temp + threshold)
    show_min = min_raw_c < (avg_temp - threshold)

    max_state = max_tracker.update(max_col, max_row, max_raw_c, show_max)
    min_state = min_tracker.update(min_col, min_row, min_raw_c, show_min)

    return center_temp, avg_temp, max_state, min_state, max_raw_c, min_raw_c


def compute_colorbar_bounds(max_state, min_state, frame_max_c: float, frame_min_c: float):
    """
    Scale max = ceil(max_marker_temp + 0.5) rounded up to integer degrees.
    Scale min = floor(min_marker_temp - 0.5) rounded down to integer degrees.
    """
    max_ref = float(max_state[2]) if max_state is not None else float(frame_max_c)
    min_ref = float(min_state[2]) if min_state is not None else float(frame_min_c)

    t_max_int = int(math.ceil(max_ref + 0.5))
    t_min_int = int(math.floor(min_ref - 0.5))
    if t_max_int <= t_min_int:
        t_max_int = t_min_int + 1
    return t_min_int, t_max_int


def create_video_writer(outdir: str, width: int, height: int) -> cv2.VideoWriter:
    os.makedirs(outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d--%H%M%S")
    filepath = os.path.join(outdir, f"{stamp}_output.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter(filepath, fourcc, FPS, (width, height))


def save_snapshot(outdir: str, image: np.ndarray) -> str:
    os.makedirs(outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    filepath = os.path.join(outdir, f"TC001_{stamp}.png")
    cv2.imwrite(filepath, image)
    return time.strftime("%H:%M:%S")


def apply_palette(bgr_scaled: np.ndarray, colormap_idx: int):
    name, cmap_code, invert_rgb = COLORMAPS[colormap_idx % len(COLORMAPS)]
    colored = cv2.applyColorMap(bgr_scaled, cmap_code)
    if invert_rgb:
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return colored, name


def draw_outlined_text(img: np.ndarray, text: str, pos, scale_font: float, fg_color, thickness: int = 1):
    x, y = int(pos[0]), int(pos[1])
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, fg_color, thickness, cv2.LINE_AA)


def render_colorbar_panel(
    height: int,
    colormap_idx: int,
    t_min_int: int,
    t_max_int: int,
    anchor_temp=None,
    probe_temp=None,
    probe_bgr=None,
) -> np.ndarray:
    """
    Renders a vertical temperature scale (Colorbar) with integer degree labels
    every 1 C to the left of the bar, bounds from ceil(max+0.5) / floor(min-0.5),
    and tick markers for fixed point A and cursor probe P.
    """
    left_label_w = 42
    bar_x0 = left_label_w + 8
    bar_w = 18
    right_marker_w = 28
    panel_w = bar_x0 + bar_w + right_marker_w

    top_pad = 16
    bot_pad = 16
    bar_h = max(40, height - top_pad - bot_pad)

    panel = np.zeros((height, panel_w, 3), dtype=np.uint8)
    panel[:, :] = (16, 16, 16)
    cv2.rectangle(panel, (0, 0), (panel_w - 1, height - 1), (65, 65, 65), 1)

    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    grad_bgr = np.repeat(grad, bar_w, axis=1)
    bar_colored, _ = apply_palette(grad_bgr, colormap_idx)

    y0 = top_pad
    y1 = y0 + bar_h
    panel[y0:y1, bar_x0 : bar_x0 + bar_w] = bar_colored
    cv2.rectangle(panel, (bar_x0, y0), (bar_x0 + bar_w, y1), (200, 200, 200), 1)

    span = max(1, t_max_int - t_min_int)
    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = 0.36

    def temp_to_y(val: float) -> int:
        ratio = (float(val) - float(t_min_int)) / float(span)
        ratio = max(0.0, min(1.0, ratio))
        return int(round(y1 - ratio * bar_h))

    # Draw 1-degree ticks and labels on the left side of the colorbar
    min_px_gap = 11
    last_drawn_y = None
    for deg in range(t_max_int, t_min_int - 1, -1):
        ty = temp_to_y(float(deg))
        cv2.line(panel, (bar_x0 - 4, ty), (bar_x0, ty), (210, 210, 210), 1)
        if last_drawn_y is None or abs(ty - last_drawn_y) >= min_px_gap or deg in (t_max_int, t_min_int):
            lbl = f"{deg}"
            (tw, th), _ = cv2.getTextSize(lbl, font, f_scale, 1)
            tx = max(3, bar_x0 - 7 - tw)
            ty_text = max(th + 2, min(height - 3, ty + th // 2))
            cv2.putText(panel, lbl, (tx, ty_text), font, f_scale, (0, 255, 255), 1, cv2.LINE_AA)
            last_drawn_y = ty

    if anchor_temp is not None:
        ay = temp_to_y(anchor_temp)
        cv2.line(panel, (bar_x0 - 2, ay), (bar_x0 + bar_w + 5, ay), (0, 220, 255), 2)
        cv2.putText(panel, "A", (bar_x0 + bar_w + 7, ay + 4), font, 0.38, (0, 220, 255), 1, cv2.LINE_AA)

    if probe_temp is not None:
        if probe_bgr is not None:
            bar_col = bar_colored[:, bar_w // 2, :].astype(np.float32)
            target = np.asarray(probe_bgr, dtype=np.float32)
            best_idx = int(np.argmin(np.linalg.norm(bar_col - target, axis=1)))
            py = y0 + best_idx
        else:
            py = temp_to_y(probe_temp)

        cv2.line(panel, (bar_x0 - 2, py), (bar_x0 + bar_w + 5, py), (255, 255, 255), 2)
        cv2.putText(panel, "P", (bar_x0 + bar_w + 7, py + 4), font, 0.38, (120, 255, 120), 1, cv2.LINE_AA)

    return panel


def draw_single_column_hud(heatmap: np.ndarray, rows, out_w: int, out_h: int):
    """
    Draws parameters strictly in one column with larger readable font,
    parameter text on the left, and uppercase 'X - Y' hotkey hints
    aligned to the right edge of the panel.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48 if out_w >= 640 else 0.38
    thickness = 1
    line_h = 19 if out_w >= 640 else 15
    pad_x = 10 if out_w >= 640 else 6
    pad_y = 8 if out_w >= 640 else 5
    gap_w = 24 if out_w >= 640 else 14

    max_left_w = 0
    max_right_w = 0
    for left_txt, right_txt, _ in rows:
        (lw, _), _ = cv2.getTextSize(left_txt, font, font_scale, thickness)
        (rw, _), _ = cv2.getTextSize(right_txt, font, font_scale, thickness)
        if lw > max_left_w:
            max_left_w = lw
        if rw > max_right_w:
            max_right_w = rw

    desired_box_w = pad_x * 2 + max_left_w + gap_w + max_right_w
    desired_box_h = pad_y * 2 + len(rows) * line_h

    box_w = min(desired_box_w, out_w)
    box_h = min(desired_box_h, out_h)

    cv2.rectangle(heatmap, (0, 0), (box_w, box_h), (0, 0, 0), -1)
    cv2.rectangle(heatmap, (0, 0), (box_w, box_h), (80, 80, 80), 1)

    right_edge_x = box_w - pad_x
    for idx, (left_txt, right_txt, color) in enumerate(rows):
        y_pos = pad_y + (idx + 1) * line_h - 4
        if y_pos >= box_h - 2:
            break
        cv2.putText(heatmap, left_txt, (pad_x, y_pos), font, font_scale, color, thickness, cv2.LINE_AA)
        if right_txt:
            (rw, _), _ = cv2.getTextSize(right_txt, font, font_scale, thickness)
            rx = max(pad_x + max_left_w + 6, right_edge_x - rw)
            if rx + rw <= box_w - 2:
                cv2.putText(heatmap, right_txt, (rx, y_pos), font, font_scale, (180, 220, 255), thickness, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    print_terminal_help()

    is_pi = is_raspberrypi()
    scale = max(1, min(5, args.scale))
    colormap_idx = args.colormap % len(COLORMAPS)
    blur_level = max(0, args.blur)
    alpha = max(0.1, min(3.0, round(args.contrast, 1)))
    threshold = max(0.0, float(args.threshold))
    temp_frames = nearest_temporal_preset(args.temp_frames)
    bilateral_enabled = not args.no_bilateral
    bilateral_temp_sigma = max(0.1, float(args.bilateral_temp_sigma))
    colorbar_enabled = not args.no_colorbar
    hud = not args.no_hud

    fullscreen = False
    recording = False
    video_writer = None
    record_start = 0.0
    elapsed_str = "00:00:00"
    last_snap_str = "NONE"

    hover_pos = None
    anchor_sensor_pt = None

    max_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4)
    min_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4)
    temp_filter = TemporalTempFilter(num_frames=temp_frames, alpha_fast=0.85, delta_thresh=2.5)
    img_filter = TemporalImageFilter(num_frames=temp_frames, alpha_fast=0.85, delta_thresh=18.0)

    def on_mouse(event, x, y, flags, param):
        nonlocal hover_pos, anchor_sensor_pt
        cur_scale = param["scale"]
        if event == cv2.EVENT_MOUSEMOVE:
            hover_pos = (x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if 0 <= x < SENSOR_W * cur_scale and 0 <= y < SENSOR_H * cur_scale:
                sx = max(0, min(SENSOR_W - 1, x // cur_scale))
                sy = max(0, min(SENSOR_H - 1, y // cur_scale))
                anchor_sensor_pt = (sx, sy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            anchor_sensor_pt = None

    mouse_state = {"scale": scale}

    cap = cv2.VideoCapture(f"/dev/video{args.device}", cv2.CAP_V4L)
    if not cap.isOpened():
        print(f"Error: cannot open /dev/video{args.device}")
        return 1

    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0.0)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse, mouse_state)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            mouse_state["scale"] = scale

            imdata, thdata = np.array_split(frame, 2)
            raw_temp_frame = parse_raw_temp_frame(thdata)
            active_temp_frame = temp_filter.update(raw_temp_frame)
            if bilateral_enabled:
                active_temp_frame = apply_bilateral_3x3_temp(active_temp_frame, sigma_temp=bilateral_temp_sigma)

            center_temp, avg_temp, max_state, min_state, frame_max_c, frame_min_c = extract_metrics(
                active_temp_frame, max_tracker, min_tracker, threshold
            )

            scale_min_int, scale_max_int = compute_colorbar_bounds(
                max_state, min_state, frame_max_c=frame_max_c, frame_min_c=frame_min_c
            )

            out_w = SENSOR_W * scale
            out_h = SENSOR_H * scale
            label_font = 0.55 if out_w >= 640 else 0.45

            bgr = cv2.cvtColor(imdata, cv2.COLOR_YUV2BGR_YUYV)
            bgr = img_filter.update(bgr)
            if bilateral_enabled:
                bgr = apply_bilateral_3x3_bgr(bgr, sigma_color=25.0)
            if abs(alpha - 1.0) > 1e-6:
                bgr = cv2.convertScaleAbs(bgr, alpha=alpha)

            bgr_scaled = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            if blur_level > 0:
                ksize = blur_level * 2 + 1
                bgr_scaled = cv2.blur(bgr_scaled, (ksize, ksize))

            heatmap, cmap_name = apply_palette(bgr_scaled, colormap_idx)

            probe_temp = None
            probe_bgr = None
            if hover_pos is not None:
                hx, hy = hover_pos
                if 0 <= hx < out_w and 0 <= hy < out_h:
                    sx = max(0, min(SENSOR_W - 1, hx // scale))
                    sy = max(0, min(SENSOR_H - 1, hy // scale))
                    probe_temp = float(active_temp_frame[sy, sx])
                    x0 = max(0, hx - 1)
                    x1 = min(out_w, hx + 2)
                    y0 = max(0, hy - 1)
                    y1 = min(out_h, hy + 2)
                    patch = heatmap[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
                    probe_bgr = tuple(int(round(v)) for v in np.mean(patch, axis=0))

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
                mx, my = scol * scale, srow * scale
                cv2.circle(heatmap, (mx, my), 6, (0, 0, 0), 2)
                cv2.circle(heatmap, (mx, my), 6, (0, 0, 255), -1)
                draw_outlined_text(heatmap, f"{smax_c:.1f} C", (mx + 12, my + 6), label_font, (0, 255, 255), 1)

            if min_state is not None:
                scol, srow, smin_c = min_state
                lx, ly = scol * scale, srow * scale
                cv2.circle(heatmap, (lx, ly), 6, (0, 0, 0), 2)
                cv2.circle(heatmap, (lx, ly), 6, (255, 0, 0), -1)
                draw_outlined_text(heatmap, f"{smin_c:.1f} C", (lx + 12, ly + 6), label_font, (0, 255, 255), 1)

            # Pinned anchor point A for Delta-T
            anchor_temp = None
            if anchor_sensor_pt is not None:
                asx, asy = anchor_sensor_pt
                anchor_temp = float(active_temp_frame[asy, asx])
                ax = asx * scale + scale // 2
                ay = asy * scale + scale // 2
                cv2.circle(heatmap, (ax, ay), 7, (0, 0, 0), 2)
                cv2.circle(heatmap, (ax, ay), 5, (0, 220, 255), -1)
                draw_outlined_text(heatmap, f"A: {anchor_temp:.2f} C", (ax + 12, ay + 16), label_font * 0.9, (0, 220, 255), 1)

            # Cursor probe readout and Delta-T (cursor minus anchor A)
            delta_str = "N/A"
            if hover_pos is not None and probe_temp is not None:
                hx, hy = hover_pos
                probe_label = f"P: {probe_temp:.2f} C"
                if anchor_temp is not None:
                    dt = probe_temp - anchor_temp
                    sign = "+" if dt >= 0 else ""
                    delta_str = f"{sign}{dt:.2f} C"
                    probe_label = f"P: {probe_temp:.2f} C (dT {sign}{dt:.2f})"
                    if anchor_sensor_pt is not None:
                        ax = anchor_sensor_pt[0] * scale + scale // 2
                        ay = anchor_sensor_pt[1] * scale + scale // 2
                        cv2.line(heatmap, (ax, ay), (hx, hy), (0, 220, 255), 1, cv2.LINE_AA)
                draw_outlined_text(heatmap, probe_label, (hx + 14, hy - 10), label_font * 0.92, (120, 255, 120), 1)

            if hud:
                if temp_frames <= 1:
                    tempnr_label = "TEMPNR: OFF (1F)"
                    tempnr_color = (0, 255, 255)
                else:
                    sec_val = temp_frames / FPS
                    tempnr_label = f"TEMPNR: {temp_frames}F ({sec_val:.2f}S)"
                    tempnr_color = (80, 255, 160)

                anchor_hud = f"{anchor_temp:.2f} C" if anchor_temp is not None else "NONE"
                rows = [
                    (f"AVG TEMP: {avg_temp:.2f} C", "", (0, 255, 255)),
                    (f"ANCHOR A: {anchor_hud}", "G", (0, 220, 255) if anchor_temp is not None else (0, 255, 255)),
                    (f"DELTA T: {delta_str}", "", (120, 255, 120) if delta_str != "N/A" else (0, 255, 255)),
                    (f"THRESHOLD: {threshold:.1f} C", "S - X", (0, 255, 255)),
                    (f"COLORMAP: {cmap_name.upper()}", "M", (0, 255, 255)),
                    (f"BLUR: {blur_level}", "A - Z", (0, 255, 255)),
                    (f"SCALE: {scale}X", "D - C", (0, 255, 255)),
                    (f"CONTRAST: {alpha:.1f}", "F - V", (0, 255, 255)),
                    (tempnr_label, "T - Y", tempnr_color),
                    (
                        f"BILATERAL: {'ON' if bilateral_enabled else 'OFF'}",
                        "B",
                        (80, 255, 160) if bilateral_enabled else (0, 255, 255),
                    ),
                    (
                        f"COLORBAR: {'ON' if colorbar_enabled else 'OFF'}",
                        "K",
                        (80, 255, 160) if colorbar_enabled else (0, 255, 255),
                    ),
                    (f"SNAPSHOT: {last_snap_str}", "P", (0, 255, 255)),
                    (f"RECORDING: {elapsed_str}", "R - O", (40, 40, 255) if recording else (200, 200, 200)),
                    (f"FULLSCREEN: {'ON' if fullscreen else 'OFF'}", "W", (0, 255, 255)),
                    ("HUD: ON", "H", (0, 255, 255)),
                    ("QUIT", "ESC", (0, 255, 255)),
                ]
                draw_single_column_hud(heatmap, rows, out_w, out_h)

            if colorbar_enabled:
                bar_panel = render_colorbar_panel(
                    out_h,
                    colormap_idx=colormap_idx,
                    t_min_int=scale_min_int,
                    t_max_int=scale_max_int,
                    anchor_temp=anchor_temp,
                    probe_temp=probe_temp,
                    probe_bgr=probe_bgr,
                )
                display_img = np.hstack([heatmap, bar_panel])
            else:
                display_img = heatmap

            cv2.imshow(WINDOW_NAME, display_img)

            if recording and video_writer is not None:
                elapsed_sec = max(0.0, time.time() - record_start)
                elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_sec))
                video_writer.write(display_img)

            raw_key = cv2.waitKeyEx(1)
            action = match_action(raw_key)

            if action == "QUIT":
                break
            elif action == "BLUR_UP":
                blur_level = min(10, blur_level + 1)
            elif action == "BLUR_DOWN":
                blur_level = max(0, blur_level - 1)
            elif action == "THRESH_UP":
                threshold = round(threshold + 0.5, 1)
                max_tracker.reset()
                min_tracker.reset()
            elif action == "THRESH_DOWN":
                threshold = max(0.0, round(threshold - 0.5, 1))
                max_tracker.reset()
                min_tracker.reset()
            elif action == "SCALE_UP":
                scale = min(5, scale + 1)
                if not fullscreen and not is_pi:
                    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)
            elif action == "SCALE_DOWN":
                scale = max(1, scale - 1)
                if not fullscreen and not is_pi:
                    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)
            elif action == "CONTRAST_UP":
                alpha = min(3.0, round(alpha + 0.1, 1))
            elif action == "CONTRAST_DOWN":
                alpha = max(0.1, round(alpha - 0.1, 1))
            elif action == "TEMPNR_UP":
                temp_frames = step_temporal_frames(temp_frames, +1)
                temp_filter.set_frames(temp_frames)
                img_filter.set_frames(temp_frames)
            elif action == "TEMPNR_DOWN":
                temp_frames = step_temporal_frames(temp_frames, -1)
                temp_filter.set_frames(temp_frames)
                img_filter.set_frames(temp_frames)
            elif action == "BILATERAL":
                bilateral_enabled = not bilateral_enabled
                max_tracker.reset()
                min_tracker.reset()
            elif action == "COLORBAR":
                colorbar_enabled = not colorbar_enabled
            elif action == "CLEAR_ANCHOR":
                anchor_sensor_pt = None
            elif action == "HUD":
                hud = not hud
            elif action == "COLORMAP":
                colormap_idx = (colormap_idx + 1) % len(COLORMAPS)
            elif action == "SNAPSHOT":
                last_snap_str = save_snapshot(args.outdir, display_img)
            elif action == "REC_START" and not recording:
                disp_h, disp_w = display_img.shape[:2]
                video_writer = create_video_writer(args.outdir, disp_w, disp_h)
                recording = True
                record_start = time.time()
            elif action == "REC_STOP" and recording:
                recording = False
                elapsed_str = "00:00:00"
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
            elif action == "FULLSCREEN":
                fullscreen = not fullscreen
                prop_val = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop_val)
                if not fullscreen and not is_pi:
                    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if video_writer is not None:
            video_writer.release()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
