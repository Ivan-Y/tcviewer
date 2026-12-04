"""VideoWriter initialization and time-paced recording controller."""

import os
import time
from typing import Optional, Tuple
import cv2
import numpy as np

from tc001.core.constants import FPS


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


class VideoRecorderController:
    """Manages time-paced recording, pause/disconnect accumulation, and elapsed formatting."""

    def __init__(self):
        self.recording: bool = False
        self.writer = None
        self.filepath: Optional[str] = None
        self.record_start: float = 0.0
        self._pause_accum: float = 0.0
        self._paused_since: Optional[float] = None
        self._frames_written: int = 0
        self.elapsed_str: str = "00:00:00"

    def start(
        self,
        outdir: str,
        first_frame: np.ndarray,
        paused: bool = False,
        camera_online: bool = True,
    ) -> Tuple[bool, Optional[str]]:
        if self.recording or first_frame is None:
            return False, None

        disp_h, disp_w = first_frame.shape[:2]
        writer, filepath = create_video_writer(outdir, disp_w, disp_h)
        if writer is None:
            return False, "REC ERROR: CANNOT OPEN VIDEO WRITER"

        self.writer = writer
        self.filepath = filepath
        self.recording = True
        self.record_start = time.monotonic()
        self._pause_accum = 0.0
        self._paused_since = None
        self.sync_pause_state(paused=paused, camera_online=camera_online)
        self.elapsed_str = "00:00:00"
        self.writer.write(first_frame)
        self._frames_written = 1
        return True, None

    def stop(self) -> None:
        self.recording = False
        self._pause_accum = 0.0
        self._paused_since = None
        self._frames_written = 0
        self.elapsed_str = "00:00:00"
        self.filepath = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def sync_pause_state(self, paused: bool, camera_online: bool) -> None:
        if not self.recording:
            self._paused_since = None
            return
        should_pause = paused or (not camera_online)
        if should_pause:
            if self._paused_since is None:
                self._paused_since = time.monotonic()
        else:
            if self._paused_since is not None:
                self._pause_accum += max(0.0, time.monotonic() - self._paused_since)
                self._paused_since = None

    def active_elapsed_sec(self) -> float:
        if not self.recording:
            return 0.0
        now_m = self._paused_since if self._paused_since is not None else time.monotonic()
        return max(0.0, now_m - self.record_start - self._pause_accum)

    def refresh_elapsed_str(self) -> str:
        if self.recording:
            self.elapsed_str = time.strftime("%H:%M:%S", time.gmtime(self.active_elapsed_sec()))
        return self.elapsed_str

    def write_paced_frame(self, display_img: np.ndarray) -> None:
        if not self.recording or self.writer is None or not self.writer.isOpened():
            return
        elapsed_sec = self.active_elapsed_sec()
        target_count = int(elapsed_sec * FPS) + 1
        repeats = max(0, min(5, target_count - self._frames_written))
        for _ in range(repeats):
            self.writer.write(display_img)
            self._frames_written += 1