#!/usr/bin/env python3
"""
Refactored thermal viewer for Topdon TC001 (256x192 thermal + 256x192 telemetry in 256x384 YUYV).
Includes temporal denoising, unsharp sharpening, stabilized min/max markers,
cursor temperature readout, single-column HUD with right-aligned hotkey hints.
"""

import argparse
import io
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
WINDOW_NAME = "Thermal"

KEYBINDINGS_LINES = [
    "a / z : Blur + / -",
    "s / x : Threshold + / -",
    "d / c : Scale + / -",
    "f / v : Contrast + / -",
    "t     : Temporal denoise on/off",
    "u     : Unsharp sharpen on/off",
    "m     : Next colormap",
    "h     : Toggle HUD",
    "p     : Snapshot PNG",
    "r / o : Start / Stop AVI record",
    "w     : Toggle Fullscreen",
    "Esc   : Quit",
]


class ExtremumTracker:
    """Stabilizes min/max coordinates and temperatures against frame-to-frame noise."""

    def __init__(self, window_size: int = 8, hysteresis: float = 0.4):
        self.window_size = max(1, int(window_size))
        self.hysteresis = max(0.0, float(hysteresis))
        self.samples = []  # list of (col, row, temp)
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
    """Motion-aware temporal filter across consecutive temperature frames."""

    def __init__(self, alpha_static: float = 0.15, alpha_fast: float = 0.85, delta_thresh: float = 2.5):
        self.alpha_static = float(alpha_static)
        self.alpha_fast = float(alpha_fast)
        self.delta_thresh = float(delta_thresh)
        self.state = None

    def update(self, temp_frame: np.ndarray) -> np.ndarray:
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
    """Motion-aware temporal filter on BGR frames so toggle 't' is visibly clear."""

    def __init__(self, alpha_static: float = 0.20, alpha_fast: float = 0.85, delta_thresh: float = 18.0):
        self.alpha_static = float(alpha_static)
        self.alpha_fast = float(alpha_fast)
        self.delta_thresh = float(delta_thresh)
        self.state = None

    def update(self, bgr_frame: np.ndarray) -> np.ndarray:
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


def is_raspberrypi() -> bool:
    try:
        with io.open("/sys/firmware/devicetree/base/model", "r") as model_file:
            return "raspberry pi" in model_file.read().lower()
    except Exception:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topdon TC001 Thermal Camera Viewer")
    parser.add_argument("--device", type=int, default=0, help="V4L2 device index (e.g. 0)")
    parser.add_argument("--scale", type=int, default=3, help="Display scale multiplier (1..5)")
    parser.add_argument("--colormap", type=int, default=0, help="Initial colormap index (0..10)")
    parser.add_argument("--blur", type=int, default=0, help="Initial blur level (0..10)")
    parser.add_argument("--contrast", type=float, default=1.0, help="Initial contrast alpha (0.1..3.0)")
    parser.add_argument("--threshold", type=float, default=2.0, help="Min/max label threshold above/below avg (C)")
    parser.add_argument("--track-window", type=int, default=8, help="Frames window for min/max marker stabilization")
    parser.add_argument("--no-temporal", action="store_true", help="Start with temporal frame denoising disabled")
    parser.add_argument("--sharpen", action="store_true", help="Start with unsharp sharpening enabled")
    parser.add_argument("--no-hud", action="store_true", help="Start with HUD hidden")
    parser.add_argument("--outdir", type=str, default=".", help="Directory for snapshots and recordings")
    return parser.parse_args()


def print_terminal_help():
    print("\n=== Topdon TC001 Viewer — Hotkeys ===")
    for line in KEYBINDINGS_LINES:
        print(f"  {line}")
    print("=====================================\n")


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

    return center_temp, avg_temp, max_state, min_state


def apply_unsharp_mask(img: np.ndarray, amount: float = 1.1, radius: int = 2) -> np.ndarray:
    ksize = radius * 2 + 1
    blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def create_video_writer(outdir: str, width: int, height: int) -> cv2.VideoWriter:
    os.makedirs(outdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d--%H%M%S")
    filepath = os.path.join(outdir, f"{stamp}_output.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    return cv2.VideoWriter(filepath, fourcc, 25.0, (width, height))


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
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale_font, fg_color, thickness, cv2.LINE_AA)


def draw_single_column_hud(heatmap: np.ndarray, rows, out_w: int, out_h: int):
    """
    Draws parameters strictly in one column with parameter text on the left
    and hotkey hints aligned to the right edge of the panel.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.38
    thickness = 1
    line_h = 15
    pad_x = 8
    pad_y = 6
    gap_w = 18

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
    cv2.rectangle(heatmap, (0, 0), (box_w, box_h), (70, 70, 70), 1)

    right_edge_x = box_w - pad_x
    for idx, (left_txt, right_txt, color) in enumerate(rows):
        y_pos = pad_y + (idx + 1) * line_h - 3
        if y_pos >= box_h - 2:
            break
        cv2.putText(heatmap, left_txt, (pad_x, y_pos), font, font_scale, color, thickness, cv2.LINE_AA)
        if right_txt:
            (rw, _), _ = cv2.getTextSize(right_txt, font, font_scale, thickness)
            rx = max(pad_x + max_left_w + 6, right_edge_x - rw)
            if rx + rw <= box_w - 2:
                cv2.putText(heatmap, right_txt, (rx, y_pos), font, font_scale, (170, 210, 255), thickness, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    print_terminal_help()

    is_pi = is_raspberrypi()
    scale = max(1, min(5, args.scale))
    colormap_idx = args.colormap % len(COLORMAPS)
    blur_level = max(0, args.blur)
    alpha = max(0.1, min(3.0, round(args.contrast, 1)))
    threshold = max(0.0, float(args.threshold))
    temporal_enabled = not args.no_temporal
    sharpen_enabled = bool(args.sharpen)
    hud = not args.no_hud

    fullscreen = False
    recording = False
    video_writer = None
    record_start = 0.0
    elapsed_str = "00:00:00"
    last_snap_str = "None"
    hover_pos = None

    max_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4)
    min_tracker = ExtremumTracker(window_size=args.track_window, hysteresis=0.4)
    temp_filter = TemporalTempFilter(alpha_static=0.15, alpha_fast=0.85, delta_thresh=2.5)
    img_filter = TemporalImageFilter(alpha_static=0.20, alpha_fast=0.85, delta_thresh=18.0)

    def on_mouse(event, x, y, flags, param):
        nonlocal hover_pos
        if event == cv2.EVENT_MOUSEMOVE:
            hover_pos = (x, y)

    cap = cv2.VideoCapture(f"/dev/video{args.device}", cv2.CAP_V4L)
    if not cap.isOpened():
        print(f"Error: cannot open /dev/video{args.device}")
        return 1

    # Keep raw YUYV stream intact so telemetry bytes are not corrupted
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0.0)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            imdata, thdata = np.array_split(frame, 2)
            raw_temp_frame = parse_raw_temp_frame(thdata)
            active_temp_frame = temp_filter.update(raw_temp_frame) if temporal_enabled else raw_temp_frame

            center_temp, avg_temp, max_state, min_state = extract_metrics(
                active_temp_frame, max_tracker, min_tracker, threshold
            )

            out_w = SENSOR_W * scale
            out_h = SENSOR_H * scale

            bgr = cv2.cvtColor(imdata, cv2.COLOR_YUV2BGR_YUYV)
            if temporal_enabled:
                bgr = img_filter.update(bgr)
            if abs(alpha - 1.0) > 1e-6:
                bgr = cv2.convertScaleAbs(bgr, alpha=alpha)

            bgr_scaled = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            if blur_level > 0:
                ksize = blur_level * 2 + 1
                bgr_scaled = cv2.blur(bgr_scaled, (ksize, ksize))
            if sharpen_enabled:
                bgr_scaled = apply_unsharp_mask(bgr_scaled, amount=1.1, radius=2)

            heatmap, cmap_name = apply_palette(bgr_scaled, colormap_idx)

            # Center crosshair and temperature
            cx, cy = out_w // 2, out_h // 2
            cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 2)
            cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 2)
            cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (0, 0, 0), 1)
            cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 1)
            draw_outlined_text(heatmap, f"{center_temp:.2f} C", (cx + 10, cy - 10), 0.45, (0, 255, 255), 1)

            # Stabilized floating max / min markers
            if max_state is not None:
                scol, srow, smax_c = max_state
                mx, my = scol * scale, srow * scale
                cv2.circle(heatmap, (mx, my), 5, (0, 0, 0), 2)
                cv2.circle(heatmap, (mx, my), 5, (0, 0, 255), -1)
                draw_outlined_text(heatmap, f"{smax_c:.1f} C", (mx + 10, my + 5), 0.45, (0, 255, 255), 1)

            if min_state is not None:
                scol, srow, smin_c = min_state
                lx, ly = scol * scale, srow * scale
                cv2.circle(heatmap, (lx, ly), 5, (0, 0, 0), 2)
                cv2.circle(heatmap, (lx, ly), 5, (255, 0, 0), -1)
                draw_outlined_text(heatmap, f"{smin_c:.1f} C", (lx + 10, ly + 5), 0.45, (0, 255, 255), 1)

            # Cursor probe readout
            if hover_pos is not None:
                hx, hy = hover_pos
                sx = max(0, min(SENSOR_W - 1, hx // scale))
                sy = max(0, min(SENSOR_H - 1, hy // scale))
                probe_c = float(active_temp_frame[sy, sx])
                if 0 <= hx < out_w and 0 <= hy < out_h:
                    draw_outlined_text(heatmap, f"P: {probe_c:.2f} C", (hx + 12, hy - 8), 0.42, (120, 255, 120), 1)

            # Single-column HUD with right-aligned hotkeys
            if hud:
                rows = [
                    (f"Avg Temp: {avg_temp:.2f} C", "", (0, 255, 255)),
                    (f"Threshold: {threshold:.1f} C", "s/x", (0, 255, 255)),
                    (f"Colormap: {cmap_name}", "m", (0, 255, 255)),
                    (f"Blur: {blur_level}", "a/z", (0, 255, 255)),
                    (f"Scale: {scale}x", "d/c", (0, 255, 255)),
                    (f"Contrast: {alpha:.1f}", "f/v", (0, 255, 255)),
                    (f"TempNR: {'ON' if temporal_enabled else 'OFF'}", "t", (80, 255, 160) if temporal_enabled else (0, 255, 255)),
                    (f"Sharp: {'ON' if sharpen_enabled else 'OFF'}", "u", (80, 255, 160) if sharpen_enabled else (0, 255, 255)),
                    (f"Snapshot: {last_snap_str}", "p", (0, 255, 255)),
                    (f"Recording: {elapsed_str}", "r/o", (40, 40, 255) if recording else (200, 200, 200)),
                    (f"Fullscreen: {'ON' if fullscreen else 'OFF'}", "w", (0, 255, 255)),
                    ("HUD: ON", "h", (0, 255, 255)),
                    ("Quit", "Esc", (0, 255, 255)),
                ]
                draw_single_column_hud(heatmap, rows, out_w, out_h)

            cv2.imshow(WINDOW_NAME, heatmap)

            if recording and video_writer is not None:
                elapsed_sec = max(0.0, time.time() - record_start)
                elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_sec))
                video_writer.write(heatmap)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == ord("a"):
                blur_level = min(10, blur_level + 1)
            elif key == ord("z"):
                blur_level = max(0, blur_level - 1)
            elif key == ord("s"):
                threshold = round(threshold + 0.5, 1)
                max_tracker.reset()
                min_tracker.reset()
            elif key == ord("x"):
                threshold = max(0.0, round(threshold - 0.5, 1))
                max_tracker.reset()
                min_tracker.reset()
            elif key == ord("d"):
                scale = min(5, scale + 1)
                if not fullscreen and not is_pi:
                    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)
            elif key == ord("c"):
                scale = max(1, scale - 1)
                if not fullscreen and not is_pi:
                    cv2.resizeWindow(WINDOW_NAME, SENSOR_W * scale, SENSOR_H * scale)
            elif key == ord("f"):
                alpha = min(3.0, round(alpha + 0.1, 1))
            elif key == ord("v"):
                alpha = max(0.1, round(alpha - 0.1, 1))
            elif key == ord("t"):
                temporal_enabled = not temporal_enabled
                temp_filter.reset()
                img_filter.reset()
                max_tracker.reset()
                min_tracker.reset()
            elif key == ord("u"):
                sharpen_enabled = not sharpen_enabled
            elif key == ord("h"):
                hud = not hud
            elif key == ord("m"):
                colormap_idx = (colormap_idx + 1) % len(COLORMAPS)
            elif key == ord("p"):
                last_snap_str = save_snapshot(args.outdir, heatmap)
            elif key == ord("r") and not recording:
                video_writer = create_video_writer(args.outdir, out_w, out_h)
                recording = True
                record_start = time.time()
            elif key == ord("o") and recording:
                recording = False
                elapsed_str = "00:00:00"
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
            elif key == ord("w"):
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
