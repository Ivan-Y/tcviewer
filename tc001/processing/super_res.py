"""2X Multi-Frame Super-Resolution (MFSR) with ECC sub-pixel registration."""

import math
import cv2
import numpy as np


class SuperResAccumulator:
    """
    Incremental 2X sub-pixel Multi-Frame Super-Resolution (MFSR) engine.
    Aligns pre-temporal cleaned temperature frames via ECC (Euclidean sub-pixel warp)
    and splats samples onto a 2X grid (Drizzle) with adaptive local decay for slow changes.
    """

    def __init__(self):
        self.ref_norm = None
        self.hr_sum = None
        self.hr_weight = None
        self.shape_lr = None
        self.frame_count = 0

    def reset(self):
        self.ref_norm = None
        self.hr_sum = None
        self.hr_weight = None
        self.shape_lr = None
        self.frame_count = 0

    @staticmethod
    def _normalize_for_ecc(img: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(img, (1.0, 99.0))
        span = max(0.5, float(hi - lo))
        return np.clip((img - float(lo)) / span, 0.0, 1.0).astype(np.float32)

    def _init_from_frame(self, cur: np.ndarray, cur_norm: np.ndarray):
        h, w = cur.shape[:2]
        self.shape_lr = (h, w)
        self.ref_norm = cur_norm
        self.hr_sum = np.zeros((h * 2, w * 2), dtype=np.float32)
        self.hr_weight = np.zeros((h * 2, w * 2), dtype=np.float32)
        self.hr_sum[0::2, 0::2] = cur
        self.hr_weight[0::2, 0::2] = 1.0
        self.frame_count = 1

    def update(self, temp_frame: np.ndarray, noise_sigma: float = 0.05) -> np.ndarray:
        cur = temp_frame.astype(np.float32, copy=False)
        h, w = cur.shape[:2]
        cur_norm = self._normalize_for_ecc(cur)

        if self.hr_sum is None or self.shape_lr != (h, w) or self.ref_norm is None:
            self._init_from_frame(cur, cur_norm)
            return cv2.resize(cur, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        warp = np.eye(2, 3, dtype=np.float32)
        scene_std = float(np.std(cur))
        aligned_ok = True

        if scene_std >= 0.08:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 1e-3)
            try:
                cc, warp = cv2.findTransformECC(
                    self.ref_norm,
                    cur_norm,
                    warp,
                    cv2.MOTION_EUCLIDEAN,
                    criteria,
                )
                dx = float(warp[0, 2])
                dy = float(warp[1, 2])
                ang = abs(math.atan2(float(warp[1, 0]), float(warp[0, 0])))
                if cc < 0.65 or math.hypot(dx, dy) > 8.0 or ang > 0.09:
                    aligned_ok = False
            except cv2.error:
                aligned_ok = False

        if not aligned_ok:
            self._init_from_frame(cur, cur_norm)
            return cv2.resize(cur, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        hr_w, hr_h = w * 2, h * 2
        sparse_t = np.zeros((hr_h, hr_w), dtype=np.float32)
        sparse_w = np.zeros((hr_h, hr_w), dtype=np.float32)
        sparse_t[0::2, 0::2] = cur
        sparse_w[0::2, 0::2] = 1.0

        warp_hr = warp.copy()
        warp_hr[:, 2] *= 2.0
        warp_flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP

        warped_t = cv2.warpAffine(
            sparse_t, warp_hr, (hr_w, hr_h), flags=warp_flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        warped_w = cv2.warpAffine(
            sparse_w, warp_hr, (hr_w, hr_h), flags=warp_flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )

        hit = warped_w > 0.05
        has_prev = self.hr_weight > 1e-3
        prev_est = self.hr_sum / np.maximum(self.hr_weight, 1e-3)
        cur_sample = warped_t / np.maximum(warped_w, 1e-3)
        diff = np.where(hit & has_prev, np.abs(cur_sample - prev_est), 0.0)

        chg_thresh = max(0.35, 4.0 * float(noise_sigma))
        ramp = np.clip((diff - chg_thresh) / max(0.25, 2.0 - chg_thresh), 0.0, 1.0)
        decay_map = np.where(hit, 0.92 - 0.67 * ramp, 0.96).astype(np.float32)

        self.hr_sum = self.hr_sum * decay_map + warped_t
        self.hr_weight = self.hr_weight * decay_map + warped_w
        self.frame_count = min(999, self.frame_count + 1)

        cur_aligned_lr = cv2.warpAffine(
            cur, warp, (w, h), flags=warp_flags, borderMode=cv2.BORDER_REPLICATE
        )
        fallback_hr = cv2.resize(cur_aligned_lr, (hr_w, hr_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        valid = self.hr_weight >= 1e-3
        return np.where(valid, self.hr_sum / np.maximum(self.hr_weight, 1e-3), fallback_hr).astype(np.float32)

