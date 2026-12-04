#!/usr/bin/env python3
"""
Refactored thermal viewer for Topdon TC001 (256x192 thermal + 256x192 telemetry in 256x384 YUYV).
Based on Les Wright's PyThermalCamera v4.2 parser and layout.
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

        # Keep marker while within hysteresis band around threshold; reset cleanly when well below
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


def is_raspberrypi() -> bool:
    try:
        with io.open("/sys/firmware/devicetree/base/model", "r") as model_file:
            return "raspberry pi" in model_file.read().lower()
    except Exception:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topdon TC001 Thermal Camera Viewer")
    parser.add_argument("--device", type=int, default=0, help="V4L2 device index (e.g. 0)")
    parser.add_argument("--scale", type=int, default=4, help="Display scale multiplier (1..5)")
    parser.add_argument("--colormap", type=int, default=0, help="Initial colormap index (0..10)")
    parser.add_argument("--blur", type=int, default=1, help="Initial blur level (0..10)")
    parser.add_argument("--contrast", type=float, default=1.0, help="Initial contrast alpha (0.1..3.0)")
    parser.add_argument("--threshold", type=float, default=2.0, help="Min/max label threshold above/below avg (C)")
    parser.add_argument("--track-window", type=int, default=8, help="Frames window for min/max marker stabilization")
    parser.add_argument("--no-hud", action="store_true", help="Start with HUD hidden")
    parser.add_argument("--outdir", type=str, default=".", help="Directory for snapshots and recordings")
    return parser.parse_args()


def raw_to_celsius(raw_values):
    return (raw_values / 64.0) - 273.15


def extract_temperatures(thdata: np.ndarray):
    """
    Converts bottom telemetry frame (192x256x2) into Celsius array and key metrics.
    """
    hi = thdata[..., 0].astype(np.uint16)
    lo = thdata[..., 1].astype(np.uint16)
    raw_frame = (lo << 8) | hi
    temp_frame = raw_to_celsius(raw_frame.astype(np.float32))

    center_temp = round(float(temp_frame[SENSOR_H // 2, SENSOR_W // 2]), 2)
    avg_temp = round(float(np.mean(temp_frame)), 2)

    # Spatial smoothing suppresses hot/cold single-pixel noise before extremum search
    temp_smooth = cv2.GaussianBlur(temp_frame, (5, 5), 0)

    min_idx = int(np.argmin(temp_smooth))
    min_row, min_col = divmod(min_idx, SENSOR_W)
    min_temp = round(float(temp_frame[min_row, min_col]), 1)

    max_idx = int(np.argmax(temp_smooth))
    max_row, max_col = divmod(max_idx, SENSOR_W)
    max_temp = round(float(temp_frame[max_row, max_col]), 1)

    return temp_frame, center_temp, avg_temp, min_temp, (min_col, min_row), max_temp, (max_col, max_row)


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


def main() -> int:
    args = parse_args()
    is_pi = is_raspberrypi()

    scale = max(1, min(5, args.scale))
    colormap_idx = args.colormap % len(COLORMAPS)
    blur_level = max(0, args.blur)
    alpha = max(0.1, min(3.0, round(args.contrast, 1)))
    threshold = max(0.0, float(args.threshold))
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

    print("Controls: a/z blur | s/x threshold | d/c scale | f/v contrast | m colormap | h HUD | p snap | r/t rec | w fullscreen | Esc quit")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            imdata, thdata = np.array_split(frame, 2)
            temp_frame, center_temp, avg_temp, min_raw_c, min_pt, max_raw_c, max_pt = extract_temperatures(thdata)

            out_w = SENSOR_W * scale
            out_h = SENSOR_H * scale

            bgr = cv2.cvtColor(imdata, cv2.COLOR_YUV2BGR_YUYV)
            if abs(alpha - 1.0) > 1e-6:
                bgr = cv2.convertScaleAbs(bgr, alpha=alpha)

            bgr_scaled = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            if blur_level > 0:
                ksize = blur_level * 2 + 1
                bgr_scaled = cv2.blur(bgr_scaled, (ksize, ksize))

            heatmap, cmap_name = apply_palette(bgr_scaled, colormap_idx)

            # Center crosshair and temperature
            cx, cy = out_w // 2, out_h // 2
            cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (255, 255, 255), 2)
            cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (255, 255, 255), 2)
            cv2.line(heatmap, (cx, cy - 20), (cx, cy + 20), (0, 0, 0), 1)
            cv2.line(heatmap, (cx - 20, cy), (cx + 20, cy), (0, 0, 0), 1)
            draw_outlined_text(heatmap, f"{center_temp:.2f} C", (cx + 10, cy - 10), 0.45, (0, 255, 255), 1)

            # Stabilized floating max / min markers
            show_max = max_raw_c > (avg_temp + threshold)
            show_min = min_raw_c < (avg_temp - threshold)

            max_state = max_tracker.update(max_pt[0], max_pt[1], max_raw_c, show_max)
            min_state = min_tracker.update(min_pt[0], min_pt[1], min_raw_c, show_min)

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
                probe_c = float(temp_frame[sy, sx])
                if 0 <= hx < out_w and 0 <= hy < out_h:
                    draw_outlined_text(heatmap, f"P: {probe_c:.2f} C", (hx + 12, hy - 8), 0.42, (120, 255, 120), 1)

            # HUD overlay
            if hud:
                cv2.rectangle(heatmap, (0, 0), (175, 124), (0, 0, 0), -1)
                lines = [
                    (f"Avg Temp: {avg_temp:.2f} C", (0, 255, 255)),
                    (f"Threshold: {threshold:.1f} C", (0, 255, 255)),
                    (f"Colormap: {cmap_name}", (0, 255, 255)),
                    (f"Blur: {blur_level}", (0, 255, 255)),
                    (f"Scaling: {scale}x", (0, 255, 255)),
                    (f"Contrast: {alpha:.1f}", (0, 255, 255)),
                    (f"Snapshot: {last_snap_str}", (0, 255, 255)),
                    (f"Recording: {elapsed_str}", (40, 40, 255) if recording else (200, 200, 200)),
                ]
                for idx, (text, color) in enumerate(lines):
                    y_pos = 14 + idx * 14
                    cv2.putText(heatmap, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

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
            elif key == ord("t") and recording:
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
