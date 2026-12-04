"""Tests for ExtremumTracker, ScaleBoundsController, line profile, and ROI measurements."""

import numpy as np

from tc001.metrology import (
    ExtremumTracker,
    ScaleBoundsController,
    compute_roi_measurements,
    sample_line_profile,
)


def test_extremum_tracker_hysteresis_and_jump_protection():
    tr = ExtremumTracker(window_size=4, hysteresis=0.4, jump_thresh=20.0, jump_margin=0.2, jump_confirm_frames=3)

    # Below threshold (avg=25, thr=1.0 -> need >26)
    assert tr.update(10, 10, 25.8, 25.0, 1.0, mode="max") is None

    # Enter above threshold
    st = tr.update(10, 10, 27.0, 25.0, 1.0, mode="max")
    assert st is not None and st[0] == 10 and st[1] == 10

    # Stay inside hysteresis band (25.8 > 25 + 1.0 - 0.4 = 25.6)
    assert tr.update(11, 10, 25.8, 25.0, 1.0, mode="max") is not None

    # Far competing peak slightly cooler -> requires 3 persistent frames before switching
    st1 = tr.update(100, 100, 26.5, 25.0, 1.0, mode="max")
    st2 = tr.update(100, 100, 26.5, 25.0, 1.0, mode="max")
    assert st1[0] < 20 and st2[0] < 20
    st3 = tr.update(100, 100, 26.5, 25.0, 1.0, mode="max")
    assert st3[0] == 100 and st3[1] == 100

    # Drop below exit threshold -> deactivates
    assert tr.update(100, 100, 25.2, 25.0, 1.0, mode="max") is None


def test_scale_bounds_debounce_fast_jump_and_lock():
    sb = ScaleBoundsController(confirm_frames=10, fast_confirm_frames=3, fast_jump_c=5)
    mn, mx = sb.update(None, None, frame_max_c=30.0, frame_min_c=20.0)
    assert (mn, mx) == (19, 31)

    # Large jump >= 5 C updates in fast_confirm_frames=3
    for _ in range(2):
        mn2, mx2 = sb.update(None, None, frame_max_c=40.0, frame_min_c=20.0)
        assert mx2 == 31
    mn3, mx3 = sb.update(None, None, frame_max_c=40.0, frame_min_c=20.0)
    assert mx3 == 41

    # Lock + shift/widen
    sb.set_locked(True)
    sb.adjust_locked(shift_c=2, widen_c=1)
    assert (sb.t_min_int, sb.t_max_int) == (mn3 + 1, mx3 + 3)

    # Excessive narrowing keeps max >= min + 1
    sb.adjust_locked(widen_c=-100)
    assert sb.t_max_int > sb.t_min_int


def test_line_profile_and_roi_measurements():
    ramp = np.tile(np.linspace(20.0, 40.0, 256, dtype=np.float32), (192, 1))
    res = sample_line_profile(ramp, anchor_sensor_pt=(0, 96), hover_heatmap_pos=(510, 192), out_w=512, out_h=384)
    assert res is not None
    vals, min_info, min_idx, max_info, max_idx = res
    assert vals.size == 128
    assert min_idx == 0 and max_idx == 127
    assert min_info[2] < 20.5 and max_info[2] > 39.5

    roi = compute_roi_measurements(ramp, (0, 0, 10, 10))
    assert roi is not None
    r_min, r_avg, r_max = roi
    assert r_min < r_avg < r_max