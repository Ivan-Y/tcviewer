"""Non-blocking V4L2 capture QThread with shape normalization and auto-reconnect."""

import threading
import cv2
import numpy as np
from PySide6 import QtCore

from tc001.core.constants import RAW_FRAME_BYTES, RAW_FRAME_H, SENSOR_W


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

