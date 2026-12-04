"""Tests for rounding, unit formatting, geometry consistency, config loading, and ViewerSettings."""

import math
import numpy as np

from tc001.core.config import DEFAULT_PROFILE, load_user_profile, save_user_profile
from tc001.core.geometry import (
    apply_orientation,
    normalize_rotation_deg,
    transform_matrix_screen,
    transform_point_screen,
    transform_rect_screen,
)
from tc001.core.state import ViewerSettings
from tc001.core.units import clamp_blur_level, format_delta_01, format_temp_01, round_math_01


def test_math_rounding_and_formatting():
    assert round_math_01(0.05) == 0.1
    assert round_math_01(-0.05) == -0.1
    neg_zero = round_math_01(-0.04)
    assert neg_zero == 0.0 and math.copysign(1.0, neg_zero) > 0.0

    assert format_temp_01(0.0, use_kelvin=True) == "273.2"
    assert format_delta_01(1.25, signed=True) == "+1.3"
    assert format_delta_01(-0.04, signed=True) == "+0.0"
    assert clamp_blur_level(0.7) == 0.5
    assert clamp_blur_level(9.0) == 2.0
    assert normalize_rotation_deg(-90) == 270


def test_screen_orientation_matrix_and_point_consistency():
    arr = np.arange(24, dtype=np.float32).reshape((4, 6))
    src_pt = (2, 1)  # col=2, row=1 -> value 8.0
    expected_val = float(arr[src_pt[1], src_pt[0]])

    for op in ("rot90", "rot270", "rot180", "fliph", "flipv"):
        t_arr = transform_matrix_screen(arr, op)
        px, py = transform_point_screen(src_pt, 6, 4, op)
        assert float(t_arr[py, px]) == expected_val

        rect = transform_rect_screen((1, 1, 3, 3), 6, 4, op)
        th, tw = t_arr.shape
        assert 0 <= rect[0] < rect[2] <= tw
        assert 0 <= rect[1] < rect[3] <= th
        assert (rect[2] - rect[0]) * (rect[3] - rect[1]) == 4


def test_apply_orientation_shapes():
    arr = np.zeros((192, 256), dtype=np.float32)
    assert apply_orientation(arr, 90, False, False).shape == (256, 192)
    assert apply_orientation(arr, 180, True, True).shape == (192, 256)
    assert apply_orientation(arr, 270, True, False).shape == (256, 192)


def test_profile_persistence_and_resilience(tmp_path):
    missing = tmp_path / "missing.json"
    assert load_user_profile(str(missing)) == DEFAULT_PROFILE

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert load_user_profile(str(corrupt)) == DEFAULT_PROFILE

    bad_fields = tmp_path / "bad_fields.json"
    bad_fields.write_text(
        '{"emissivity": "bad", "scale": true, "dde_mode": "unknown", "iso_mode": "bad", "gamma": 1.4}',
        encoding="utf-8",
    )
    loaded = load_user_profile(str(bad_fields))
    assert loaded["emissivity"] == DEFAULT_PROFILE["emissivity"]
    assert loaded["scale"] == DEFAULT_PROFILE["scale"]
    assert loaded["dde_mode"] == DEFAULT_PROFILE["dde_mode"]
    assert loaded["iso_mode"] == DEFAULT_PROFILE["iso_mode"]
    assert loaded["gamma"] == 1.4

    settings = ViewerSettings.from_profile_dict(DEFAULT_PROFILE)
    settings.radiometry.emissivity = 5.0
    settings.radiometry.cal_offset = -25.0
    settings.clamp_all()
    assert settings.radiometry.emissivity == 1.0
    assert settings.radiometry.cal_offset == -10.0

    cfg_path = tmp_path / "profile.json"
    save_user_profile(settings.to_profile_dict(), str(cfg_path))
    reloaded = ViewerSettings.from_profile_dict(load_user_profile(str(cfg_path)))
    assert reloaded.to_profile_dict() == settings.to_profile_dict()