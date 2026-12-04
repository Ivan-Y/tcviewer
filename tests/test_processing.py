"""Tests for radiometry, 1-point NUC, Wavelet-FFT destriping, temporal filter, Wiener, DDE/STAT, and MFSR."""

import numpy as np

from tc001.core.constants import NUC_CAPTURE_FRAMES, SENSOR_H, SENSOR_W
from tc001.processing import (
    AdaptiveStatToneMapper,
    SuperResAccumulator,
    TemporalTempFilter,
    UserNucCalibrator,
    WienerDeconvCache,
    apply_dde_and_tone_map,
    apply_emissivity_correction,
    apply_wavelet_fft_destripe,
    parse_raw_temp_frame,
)


def test_raw_parse_and_emissivity():
    raw_u16 = int(round((25.0 + 273.15) * 64.0))
    thdata = np.empty((SENSOR_H, SENSOR_W, 2), dtype=np.uint8)
    thdata[..., 0] = raw_u16 & 0xFF
    thdata[..., 1] = (raw_u16 >> 8) & 0xFF

    temp_c = parse_raw_temp_frame(thdata)
    assert np.allclose(temp_c, 25.0, atol=0.02)

    assert np.allclose(apply_emissivity_correction(temp_c, 1.0, 25.0), temp_c)

    hot = np.full((16, 16), 50.0, dtype=np.float32)
    corrected = apply_emissivity_correction(hot, 0.80, 25.0)
    assert float(corrected[0, 0]) > 50.0


def test_user_nuc_capture_persistence_and_bad_pixel_repair(tmp_path):
    nuc_file = tmp_path / "nuc_map.npz"
    cal = UserNucCalibrator(nuc_path=str(nuc_file), enabled=True)
    cal.start_capture()

    frame = np.full((SENSOR_H, SENSOR_W), 24.0, dtype=np.float32)
    frame[:, ::2] += 0.4
    frame[10, 20] = 30.0  # > 3 C outlier -> bad pixel

    for idx in range(NUC_CAPTURE_FRAMES):
        done = cal.feed_raw_frame(frame)
        assert done == (idx == NUC_CAPTURE_FRAMES - 1)

    assert nuc_file.is_file()
    reloaded = UserNucCalibrator(nuc_path=str(nuc_file), enabled=True)
    assert reloaded.has_map
    assert bool(reloaded.bad_mask[10, 20]) is True

    cleaned = reloaded.apply(frame)
    assert abs(float(cleaned[10, 20]) - 24.0) < 0.25
    assert float(np.std(cleaned)) < 0.05


def test_wavelet_fft_destripe_reduces_column_stripes_within_clamp():
    y = np.linspace(20.0, 30.0, SENSOR_H, dtype=np.float32)[:, None]
    base = np.repeat(y, SENSOR_W, axis=1)
    stripes = np.where(np.arange(SENSOR_W)[None, :] % 2 == 0, 0.20, -0.20).astype(np.float32)
    noisy = base + stripes

    clean = apply_wavelet_fft_destripe(noisy, max_delta_c=0.30)
    assert float(np.max(np.abs(clean - noisy))) <= 0.30 + 1e-5
    assert float(np.mean(np.abs(clean - base))) < float(np.mean(np.abs(noisy - base)))


def test_temporal_filter_adaptation_and_shift():
    flt = TemporalTempFilter(num_frames=8)
    base = np.full((32, 32), 25.0, dtype=np.float32)
    flt.update(base, noise_sigma=0.04)

    spike = np.full((32, 32), 35.0, dtype=np.float32)
    out = flt.update(spike, noise_sigma=0.04)
    # Motion-aware alpha_fast=0.85 should jump close to 35.0 in a single frame
    assert float(out[0, 0]) > 32.0

    flt.shift_state(-2.0)
    assert float(flt.state[0, 0]) < 32.0


def test_wiener_deconv_anti_ringing_and_stat_mapper():
    img = np.full((64, 64), 22.0, dtype=np.float32)
    img[24:40, 24:40] = 65.0

    deconv = WienerDeconvCache().apply(img, strength=0.7, noise_sigma=0.04)
    assert deconv.shape == img.shape
    assert float(np.min(deconv)) >= 22.0 - 0.15 * 43.0 - 1e-3
    assert float(np.max(deconv)) <= 65.0 + 0.15 * 43.0 + 1e-3

    mapper = AdaptiveStatToneMapper()
    mapped = apply_dde_and_tone_map(
        img,
        t_min_int=20,
        t_max_int=70,
        contrast=1.0,
        gamma=1.0,
        dde_mode="dde_stat",
        dde_strength=1.25,
        noise_sigma=0.04,
        stat_mapper=mapper,
    )
    assert mapped.shape == img.shape
    assert 0.0 <= float(np.min(mapped)) <= float(np.max(mapped)) <= 1.0

    lut = mapper.get_lut_for_domain(15, 75)
    assert lut is not None
    assert np.all(np.diff(lut) >= -1e-6)


def test_super_res_accumulator_2x_output():
    acc = SuperResAccumulator()
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    frame1 = 20.0 + 5.0 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 50.0)
    frame2 = 20.0 + 5.0 * np.exp(-((xx - 32.4) ** 2 + (yy - 32.3) ** 2) / 50.0)

    out1 = acc.update(frame1, noise_sigma=0.04)
    out2 = acc.update(frame2, noise_sigma=0.04)
    assert out1.shape == (128, 128)
    assert out2.shape == (128, 128)
    assert acc.frame_count == 2