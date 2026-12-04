"""Sensor-native 1-point user NUC calibration and Wavelet-FFT FPN destriping."""

import os
import cv2
import numpy as np

from tc001.core.constants import NUC_CAPTURE_FRAMES, SENSOR_H, SENSOR_W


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
    Munch-style 2D Haar Wavelet-FFT destriping in pure NumPy.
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

