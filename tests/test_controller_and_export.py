"""Tests for ThermalController API equivalence (hotkeys vs setters), FFC freeze detection, and snapshot export."""

import json
import numpy as np

from tc001.controller import ThermalController
from tc001.core.config import DEFAULT_PROFILE
from tc001.core.constants import RAW_FRAME_H, SENSOR_W
from tc001.core.state import ViewerSettings
from tc001.export import build_snapshot_metadata, save_snapshot
from tc001.rendering import apply_isotherm_overlay


def _make_yuyv_frame(temp_c: float) -> np.ndarray:
    raw_u16 = int(round((temp_c + 273.15) * 64.0))
    frame = np.zeros((RAW_FRAME_H, SENSOR_W, 2), dtype=np.uint8)
    frame[..., 0] = raw_u16 & 0xFF
    frame[..., 1] = (raw_u16 >> 8) & 0xFF
    return frame


def test_controller_setters_and_hotkey_actions_equivalence(tmp_path):
    s_hot = ViewerSettings.from_profile_dict(DEFAULT_PROFILE)
    s_set = ViewerSettings.from_profile_dict(DEFAULT_PROFILE)

    c_hot = ThermalController(s_hot, save_dir=str(tmp_path), profile_path=str(tmp_path / "a.json"), no_profile=True)
    c_set = ThermalController(s_set, save_dir=str(tmp_path), profile_path=str(tmp_path / "b.json"), no_profile=True)

    c_hot.handle_action("DDE_MODE")
    c_hot.handle_action("EMISS_DOWN")
    c_hot.handle_action("CAL_UP")
    c_hot.handle_action("DESTRIPE")
    c_hot.handle_action("MFSR_TOGGLE")
    c_hot.handle_action("ISO_MODE")

    c_set.set_dde_mode("dde_phe")
    c_set.set_emissivity(0.99)
    c_set.set_cal_offset(0.5)
    c_set.set_destripe_enabled(False)
    c_set.set_mfsr_enabled(True)
    c_set.set_isotherm(mode="above", temp_c=30.0)

    assert s_hot.to_profile_dict() == s_set.to_profile_dict()


def test_ffc_freeze_detection_and_snapshot_export(tmp_path):
    settings = ViewerSettings.from_profile_dict(DEFAULT_PROFILE)
    ctrl = ThermalController(settings, save_dir=str(tmp_path), profile_path=str(tmp_path / "p.json"), no_profile=True)
    ctrl.set_camera_status(True, "CAMERA ONLINE")

    f1 = _make_yuyv_frame(26.0)
    ctrl.ingest_raw_frame(f1)
    assert not ctrl.pipeline.ffc_active

    # 2 identical frames -> FFC freeze active
    ctrl.ingest_raw_frame(f1)
    ctrl.ingest_raw_frame(f1)
    assert ctrl.pipeline.ffc_active

    # New frame clears FFC flag
    ctrl.ingest_raw_frame(_make_yuyv_frame(27.0))
    assert not ctrl.pipeline.ffc_active

    res = ctrl.pipeline.evaluate_and_render(
        settings,
        out_w=512,
        out_h=384,
        update_trackers=True,
        ffc_active=False,
        stream_frozen=False,
        apply_isotherm_fn=apply_isotherm_overlay,
    )
    assert res is not None

    sr = np.zeros((384, 512), dtype=np.float32)
    meta = build_snapshot_metadata(
        settings=settings,
        gain_label="HIGH",
        user_nuc_active=False,
        mfsr_frames=0,
        scale_min_int=res.metrics.scale_min_int,
        scale_max_int=res.metrics.scale_max_int,
        scale_locked=False,
        metrics=res.metrics,
    )
    ok, _ = save_snapshot(
        str(tmp_path),
        res.temp_matrix,
        res.heatmap_bgr,
        clean_image=res.heatmap_bgr,
        sr_matrix=sr,
        export_csv=True,
        metadata=meta,
    )
    assert ok
    snap_dirs = list(tmp_path.glob("Snapshot_*"))
    assert len(snap_dirs) == 1
    files = {p.name.split("_")[-1] for p in snap_dirs[0].iterdir()}
    assert any(p.name.endswith(".png") for p in snap_dirs[0].iterdir())
    assert any(p.name.endswith("_clean.png") for p in snap_dirs[0].iterdir())
    assert any(p.name.endswith("_sr2x.npy") for p in snap_dirs[0].iterdir())
    assert any(p.name.endswith(".csv") for p in snap_dirs[0].iterdir())
    json_files = list(snap_dirs[0].glob("*.json"))
    assert len(json_files) == 1
    parsed = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert parsed["matrix_unit"] == "C"
    assert files