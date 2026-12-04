"""CLI argument parsing, path resolution, and persistent JSON profile handling."""

import argparse
import json
import math
import os

from .constants import DDE_MODES, ISOTHERM_MODES, KEYBINDINGS_LINES, PROFILE_PATH
from .geometry import normalize_rotation_deg


def get_default_outdir() -> str:
    home = os.path.abspath(os.path.expanduser("~"))
    try:
        from PySide6 import QtCore

        pics = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.StandardLocation.PicturesLocation
        )
        if pics:
            pics_abs = os.path.abspath(os.path.expanduser(pics))
            if pics_abs != home:
                return os.path.join(pics_abs, "Thermal")
    except Exception:
        pass
    return os.path.join(home, "Pictures", "Thermal")


DEFAULT_OUTDIR = get_default_outdir()

DEFAULT_PROFILE = {
    "scale": 4.0,
    "colormap": 0,
    "blur": 0.0,
    "contrast": 1.0,
    "gamma": 1.0,
    "rotation_deg": 0,
    "flip_h": False,
    "flip_v": False,
    "cal_offset": 0.0,
    "use_kelvin": False,
    "emissivity": 1.0,
    "t_refl": 25.0,
    "temp_frames": 2,
    "bilateral_enabled": False,
    "bilateral_temp_sigma": 0.25,
    "destripe_enabled": True,
    "nuc_enabled": True,
    "dde_mode": "dde",
    "dde_strength": 1.25,
    "deconv_strength": 0.4,
    "mfsr_enabled": False,
    "colorbar_enabled": True,
    "hud": True,
    "markers_enabled": True,
    "profile_enabled": True,
    "iso_mode": "off",
    "iso_temp": None,
    "iso_band": 1.0,
    "iso_alarm": False,
}


def resolve_filesystem_path(path_arg: str, default_path: str) -> str:
    raw = str(path_arg).strip() if path_arg is not None else ""
    if not raw:
        raw = default_path
    return os.path.abspath(os.path.expanduser(raw))


def derive_nuc_path(profile_path: str) -> str:
    parent = os.path.dirname(profile_path) or os.path.expanduser("~/.config")
    return os.path.join(parent, "tc001_nuc_map.npz")


def resolve_video_device(device_arg: str) -> str:
    s = str(device_arg).strip()
    if s.isdigit():
        return f"/dev/video{s}"
    return s


def _coerce_profile_value(key: str, raw_val, default_val):
    if raw_val is None:
        return None if key == "iso_temp" else default_val
    if isinstance(default_val, bool):
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, (int, float)) and raw_val in (0, 1):
            return bool(raw_val)
        return default_val
    if isinstance(default_val, int):
        if isinstance(raw_val, bool):
            return default_val
        val = float(raw_val)
        if not math.isfinite(val):
            return default_val
        return int(round(val))
    if isinstance(default_val, float):
        if isinstance(raw_val, bool):
            return default_val
        val = float(raw_val)
        return val if math.isfinite(val) else default_val
    if isinstance(default_val, str):
        return str(raw_val)
    if key == "iso_temp":
        if isinstance(raw_val, bool):
            return default_val
        val = float(raw_val)
        return val if math.isfinite(val) else default_val
    return raw_val


def load_user_profile(path: str = PROFILE_PATH) -> dict:
    cfg = dict(DEFAULT_PROFILE)
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                for key, default_val in DEFAULT_PROFILE.items():
                    if key in data:
                        try:
                            cfg[key] = _coerce_profile_value(key, data[key], default_val)
                        except (TypeError, ValueError, OverflowError):
                            cfg[key] = default_val
                if cfg["iso_mode"] not in ISOTHERM_MODES:
                    cfg["iso_mode"] = DEFAULT_PROFILE["iso_mode"]
                if cfg["dde_mode"] not in DDE_MODES:
                    cfg["dde_mode"] = DEFAULT_PROFILE["dde_mode"]
    except Exception:
        pass
    return cfg


def save_user_profile(cfg: dict, path: str = PROFILE_PATH):
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Topdon TC001 Thermal Camera Viewer")
    parser.add_argument("--device", type=str, default="0", help="V4L2 device index or path (e.g. 0 or /dev/video0)")
    parser.add_argument("--scale", type=float, default=None, help="Display scale multiplier (2.0..5.0)")
    parser.add_argument("--colormap", type=int, default=None, help="Initial colormap index (0..10)")
    parser.add_argument("--blur", type=float, default=None, help="Initial visual-only blur level (0.0..2.0 step 0.5)")
    parser.add_argument("--contrast", type=float, default=None, help="Initial visual contrast alpha (0.1..3.0)")
    parser.add_argument("--gamma", type=float, default=None, help="Initial visual gamma (0.4..2.2, default 1.0)")
    parser.add_argument("--rotate", type=int, choices=[0, 90, 180, 270, -90], default=None, help="Initial image rotation in degrees")
    parser.add_argument("--flip-h", dest="flip_h", action="store_true", default=None, help="Mirror image horizontally")
    parser.add_argument("--no-flip-h", dest="flip_h", action="store_false", default=None, help="Disable horizontal mirror")
    parser.add_argument("--flip-v", dest="flip_v", action="store_true", default=None, help="Mirror image vertically")
    parser.add_argument("--no-flip-v", dest="flip_v", action="store_false", default=None, help="Disable vertical mirror")
    parser.add_argument("--markers", dest="markers_enabled", action="store_true", default=None, help="Start with min/max markers shown")
    parser.add_argument("--no-markers", dest="markers_enabled", action="store_false", default=None, help="Start with min/max markers hidden")
    parser.add_argument("--line-profile", dest="profile_enabled", action="store_true", default=None, help="Start with A->P profile shown")
    parser.add_argument("--no-line-profile", dest="profile_enabled", action="store_false", default=None, help="Start with A->P profile hidden")
    parser.add_argument("--track-window", type=int, default=8, help="Frames window for min/max marker stabilization")
    parser.add_argument(
        "--temp-frames",
        type=int,
        default=None,
        help="Temporal denoise averaging frames (1=OFF, 2, 3, 4, 8, 16, 32, 64, 128, 256)",
    )
    parser.add_argument("--cal-offset", type=float, default=None, help="Calibration temperature offset in C (-10.0..+10.0)")
    parser.add_argument("--kelvin", dest="use_kelvin", action="store_true", default=None, help="Display temperatures in Kelvin")
    parser.add_argument("--celsius", dest="use_kelvin", action="store_false", default=None, help="Display temperatures in Celsius")
    parser.add_argument("--emissivity", type=float, default=None, help="Target surface emissivity (0.10..1.00)")
    parser.add_argument("--t-refl", type=float, default=None, help="Reflected ambient temperature in Celsius")
    parser.add_argument("--iso-mode", type=str, default=None, choices=ISOTHERM_MODES, help="Initial isotherm mode: off, above, or band")
    parser.add_argument("--iso-temp", type=float, default=None, help="Initial isotherm temperature in Celsius")
    parser.add_argument("--iso-band", type=float, default=None, help="Half-width in C/K for band isotherm (+/-)")
    parser.add_argument("--alarm", dest="iso_alarm", action="store_true", default=None, help="Enable isotherm alarm in ABOVE mode")
    parser.add_argument("--no-alarm", dest="iso_alarm", action="store_false", default=None, help="Disable isotherm alarm")
    parser.add_argument("--bilateral", dest="bilateral_enabled", action="store_true", default=None, help="Enable 3x3 visual bilateral filter")
    parser.add_argument("--no-bilateral", dest="bilateral_enabled", action="store_false", default=None, help="Disable 3x3 visual bilateral filter")
    parser.add_argument(
        "--bilateral-temp-sigma",
        type=float,
        default=None,
        help="Temperature sigma in C for visual 3x3 bilateral filter",
    )
    parser.add_argument("--destripe", dest="destripe_enabled", action="store_true", default=None, help="Enable Wavelet-FFT destriping")
    parser.add_argument("--no-destripe", dest="destripe_enabled", action="store_false", default=None, help="Disable Wavelet-FFT destriping")
    parser.add_argument("--nuc", dest="nuc_enabled", action="store_true", default=None, help="Enable saved 1-point user NUC if present")
    parser.add_argument("--no-nuc", dest="nuc_enabled", action="store_false", default=None, help="Disable 1-point user NUC")
    parser.add_argument("--dde", dest="dde_mode", type=str, choices=DDE_MODES, default=None, help="Detail enhancement mode: off, dde, dde_phe, or dde_stat")
    parser.add_argument("--dde-strength", type=float, default=None, help="DDE detail boost strength (0.5..3.0)")
    parser.add_argument("--deconv", dest="deconv_strength", type=float, default=None, help="Wiener PSF deconvolution strength (0.0..1.0)")
    parser.add_argument("--mfsr", dest="mfsr_enabled", action="store_true", default=None, help="Start with 2X multi-frame super-resolution enabled")
    parser.add_argument("--no-mfsr", dest="mfsr_enabled", action="store_false", default=None, help="Start with 2X multi-frame super-resolution disabled")
    parser.add_argument("--colorbar", dest="colorbar_enabled", action="store_true", default=None, help="Start with right colorbar panel shown")
    parser.add_argument("--no-colorbar", dest="colorbar_enabled", action="store_false", default=None, help="Start with right colorbar panel hidden")
    parser.add_argument("--hud", dest="hud", action="store_true", default=None, help="Start with left HUD panel shown")
    parser.add_argument("--no-hud", dest="hud", action="store_false", default=None, help="Start with left HUD panel hidden")
    parser.add_argument("--clean-snap", action="store_true", help="Also save a HUD-free PNG on snapshot")
    parser.add_argument("--no-csv", action="store_true", help="Do not export .csv temperature matrix on snapshot")
    parser.add_argument("--no-meta", action="store_true", help="Do not export .json metadata on snapshot")
    parser.add_argument("--no-profile", action="store_true", help="Do not load or save the JSON config profile")
    parser.add_argument(
        "--config",
        "--profile",
        dest="profile_path",
        type=str,
        default=PROFILE_PATH,
        help=f"Path to JSON config/profile file (default: {PROFILE_PATH})",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=DEFAULT_OUTDIR,
        help=f"Directory for snapshots and recordings (default: {DEFAULT_OUTDIR})",
    )
    return parser.parse_args()


def merge_profile_and_args(args: argparse.Namespace, profile_path: str) -> dict:
    cfg = dict(DEFAULT_PROFILE) if args.no_profile else load_user_profile(profile_path)
    for key in DEFAULT_PROFILE:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.rotate is not None:
        cfg["rotation_deg"] = normalize_rotation_deg(args.rotate)
    return cfg


def print_terminal_help(save_dir: str, profile_path: str, no_profile: bool):
    print("\n=== TOPDON TC001 VIEWER - HOTKEYS (US QWERTY) ===")
    for line in KEYBINDINGS_LINES:
        print(f"  {line}")
    print("  LMB         : SET ANCHOR POINT A / CLICK [COPY] IN HUD TO COPY PATH")
    print("  RMB         : CLEAR ANCHOR POINT A")
    print("  SHIFT + LMB : DRAG ROI BOX (MIN / AVG / MAX)")
    print("  SHIFT + RMB : CLEAR ROI BOX")
    print(f"  SAVE PATH   : {save_dir}")
    print(f"  CONFIG PATH : {profile_path}{' (DISABLED)' if no_profile else ''}")
    print("================================================\n")
