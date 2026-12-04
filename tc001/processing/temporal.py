"""Motion-aware temporal EMA temperature filter."""

import numpy as np

from tc001.core.units import nearest_temporal_preset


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

