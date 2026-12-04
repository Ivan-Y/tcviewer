"""Application bootstrap: CLI parsing, Qt palette initialization, controller, worker, and window launch."""

import sys
from PySide6 import QtWidgets

from tc001.controller import ThermalController
from tc001.core.config import (
    DEFAULT_OUTDIR,
    merge_profile_and_args,
    parse_args,
    print_terminal_help,
    resolve_filesystem_path,
    resolve_video_device,
)
from tc001.core.constants import PROFILE_PATH
from tc001.core.state import ViewerSettings
from tc001.hardware import CameraWorker
from tc001.ui import ThermalMainWindow, build_dark_palette


def main() -> int:
    args = parse_args()
    save_dir = resolve_filesystem_path(args.outdir, DEFAULT_OUTDIR)
    profile_path = resolve_filesystem_path(args.profile_path, PROFILE_PATH)
    cfg = merge_profile_and_args(args, profile_path)
    print_terminal_help(save_dir, profile_path, args.no_profile)

    settings = ViewerSettings.from_profile_dict(cfg)
    controller = ThermalController(
        settings,
        save_dir=save_dir,
        profile_path=profile_path,
        no_profile=bool(args.no_profile),
        track_window=int(args.track_window),
        clean_snap=bool(args.clean_snap),
        export_csv=not args.no_csv,
        export_meta=not args.no_meta,
    )

    device_source = resolve_video_device(args.device)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())

    worker = CameraWorker(device_source)
    window = ThermalMainWindow(args, controller, worker)
    window.show()
    return app.exec()