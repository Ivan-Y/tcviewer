"""Snapshot folder creation and PNG/NPY/CSV/JSON persistence."""

import json
import os
import time
import cv2
import numpy as np

from tc001.core.state import FrameMetrics, ViewerSettings
from tc001.core.units import unit_symbol


def build_snapshot_metadata(
    *,
    settings: ViewerSettings,
    gain_label: str,
    user_nuc_active: bool,
    mfsr_frames: int,
    scale_min_int,
    scale_max_int,
    scale_locked: bool,
    metrics: FrameMetrics = None,
    anchor_sensor_pt=None,
    roi_sensor_rect=None,
) -> dict:
    m = metrics.to_metadata_dict() if metrics is not None else {}
    anchor_list = [int(anchor_sensor_pt[0]), int(anchor_sensor_pt[1])] if anchor_sensor_pt else None
    roi_list = [int(v) for v in roi_sensor_rect] if roi_sensor_rect else None
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "matrix_unit": "C",
        "display_unit": unit_symbol(settings.radiometry.use_kelvin),
        "rotation_deg": int(settings.display.rotation_deg),
        "flip_h": bool(settings.display.flip_h),
        "flip_v": bool(settings.display.flip_v),
        "emissivity": float(settings.radiometry.emissivity),
        "t_refl_c": float(settings.radiometry.t_refl),
        "cal_offset_c": float(settings.radiometry.cal_offset),
        "gain_mode": str(gain_label),
        "user_nuc_active": bool(user_nuc_active),
        "destripe_enabled": bool(settings.denoise.destripe_enabled),
        "dde_mode": str(settings.enhancement.dde_mode),
        "dde_strength": float(settings.enhancement.dde_strength),
        "deconv_strength": float(settings.enhancement.deconv_strength),
        "mfsr_enabled": bool(settings.enhancement.mfsr_enabled),
        "mfsr_frames": int(mfsr_frames) if settings.enhancement.mfsr_enabled else 0,
        "scale_bounds_c": [scale_min_int, scale_max_int],
        "scale_locked": bool(scale_locked),
        "iso_mode": str(settings.analysis.iso_mode),
        "iso_temp_c": float(settings.analysis.iso_temp) if settings.analysis.iso_temp is not None else None,
        "iso_band_c": float(settings.analysis.iso_band),
        "metrics_c": {
            "avg": m.get("avg"),
            "min": m.get("min"),
            "max": m.get("max"),
            "center": m.get("center"),
        },
        "anchor_a_sensor": anchor_list,
        "profile_stats_c": m.get("profile_stats"),
        "roi_sensor_rect": roi_list,
        "roi_stats_c": m.get("roi_stats"),
    }


def save_snapshot(
    outdir: str,
    temp_matrix: np.ndarray,
    visual_image: np.ndarray,
    clean_image: np.ndarray = None,
    sr_matrix: np.ndarray = None,
    export_csv: bool = True,
    metadata: dict = None,
):
    try:
        os.makedirs(outdir, exist_ok=True)
        stamp_folder = time.strftime("%Y_%m_%d_%H%M%S")
        stamp_file = time.strftime("%Y%m%d-%H%M%S")
        suffix = ""
        idx = 0

        while True:
            folder_name = f"Snapshot_{stamp_folder}{suffix}"
            target_dir = os.path.join(outdir, folder_name)
            try:
                os.makedirs(target_dir, exist_ok=False)
                break
            except FileExistsError:
                idx += 1
                suffix = f"_{idx:02d}"

        file_prefix = f"TC001_{stamp_file}{suffix}"
        npy_path = os.path.join(target_dir, f"{file_prefix}.npy")
        png_path = os.path.join(target_dir, f"{file_prefix}.png")
        csv_path = os.path.join(target_dir, f"{file_prefix}.csv")
        meta_path = os.path.join(target_dir, f"{file_prefix}.json")

        np.save(npy_path, temp_matrix.astype(np.float32))
        if sr_matrix is not None:
            sr_path = os.path.join(target_dir, f"{file_prefix}_sr2x.npy")
            np.save(sr_path, sr_matrix.astype(np.float32))
        if export_csv:
            np.savetxt(csv_path, temp_matrix.astype(np.float32), fmt="%.2f", delimiter=",")
        if metadata is not None:
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump(metadata, fh, indent=2)
        if not cv2.imwrite(png_path, visual_image):
            return False, "WRITE ERR"
        if clean_image is not None:
            clean_path = os.path.join(target_dir, f"{file_prefix}_clean.png")
            cv2.imwrite(clean_path, clean_image)

        return True, time.strftime("%H:%M:%S")
    except Exception:
        return False, "SAVE ERR"