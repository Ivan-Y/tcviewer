"""VideoWriter initialization with codec fallback (XVID -> MJPG -> mp4v)."""

import os
import time
import cv2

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

