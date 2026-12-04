"""Stabilized extremum tracker and debounced colorbar bounds controller."""

import math
import numpy as np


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

