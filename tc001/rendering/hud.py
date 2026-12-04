"""Left HUD sidebar layout, Unicode path rendering, filterable section builder, and panel drawing."""

import sys
from typing import FrozenSet, Optional
import cv2
import numpy as np
from PySide6 import QtCore, QtGui

from tc001.core.constants import FPS
from tc001.core.state import RuntimeStatus, ViewerSettings
from tc001.core.units import format_delta_01, format_temp_01, to_display_temp, unit_symbol

HUD_ALL_KEYS: FrozenSet[str] = frozenset(
    {
        "anchor_a",
        "roi_box",
        "emissivity",
        "t_refl",
        "calibration",
        "user_nuc",
        "units",
        "gain_mode",
        "markers",
        "isotherm",
        "iso_alarm",
        "tempnr",
        "destripe",
        "bilateral",
        "detail",
        "deconv",
        "super_res",
        "colormap",
        "contrast",
        "gamma",
        "blur",
        "rotate",
        "mirror",
        "scale",
        "scale_lock",
        "stream",
        "snapshot",
        "record",
        "full_view",
        "fullscreen",
        "quit",
    }
)

# Example slim preset ready for future Settings Menu decluttering
HUD_ESSENTIAL_KEYS: FrozenSet[str] = frozenset(
    {
        "anchor_a",
        "roi_box",
        "emissivity",
        "units",
        "markers",
        "isotherm",
        "detail",
        "colormap",
        "scale",
        "scale_lock",
        "stream",
        "snapshot",
        "record",
        "full_view",
        "quit",
    }
)


def make_hud_path_font() -> QtGui.QFont:
    font = QtGui.QFont()
    font.setPixelSize(11)
    font.setStyleStrategy(QtGui.QFont.StyleStrategy.PreferAntialias)
    return font


def qt_text_width(fm: QtGui.QFontMetrics, text: str) -> int:
    return int(fm.horizontalAdvance(text))


def wrap_path_lines(
    path_str: str,
    max_width_px: int,
    qfont: QtGui.QFont,
    max_lines: int = 4,
):
    """
    Wraps a Unicode filesystem path onto multiple lines to fit within `max_width_px`,
    measuring true glyph widths via QFontMetrics and preferring splits after '/' or '\\'.
    """
    if not path_str:
        return [""]

    fm = QtGui.QFontMetrics(qfont)

    tokens = []
    cur = []
    for ch in path_str:
        cur.append(ch)
        if ch in ("/", "\\"):
            tokens.append("".join(cur))
            cur.clear()
    if cur:
        tokens.append("".join(cur))

    lines = []
    line_buf = ""
    for tok in tokens:
        cand = line_buf + tok
        if qt_text_width(fm, cand) <= max_width_px:
            line_buf = cand
            continue

        if line_buf:
            lines.append(line_buf)
            line_buf = ""

        if qt_text_width(fm, tok) <= max_width_px:
            line_buf = tok
        else:
            chunk = ""
            for ch in tok:
                if qt_text_width(fm, chunk + ch) <= max_width_px or not chunk:
                    chunk += ch
                else:
                    lines.append(chunk)
                    chunk = ch
            line_buf = chunk

    if line_buf:
        lines.append(line_buf)

    if max_lines > 0 and len(lines) > max_lines:
        kept = lines[: max_lines - 1]
        tail_source = "".join(lines[max_lines - 1 :])
        trimmed = tail_source
        while trimmed and qt_text_width(fm, "..." + trimmed) > max_width_px:
            trimmed = trimmed[1:]
        kept.append("..." + trimmed if trimmed else "...")
        return kept

    return lines or [path_str]


def render_path_lines_bgr(
    lines,
    width: int,
    line_h: int,
    qfont: QtGui.QFont,
    bg_bgr: tuple,
    fg_bgr: tuple,
) -> np.ndarray:
    """Renders Unicode path lines onto a BGR NumPy buffer via QPainter on Format_RGB32."""
    w = max(1, int(width))
    h = max(1, len(lines) * int(line_h))
    bg_qcolor = QtGui.QColor(int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
    fg_qcolor = QtGui.QColor(int(fg_bgr[2]), int(fg_bgr[1]), int(fg_bgr[0]))

    qimg = QtGui.QImage(w, h, QtGui.QImage.Format.Format_RGB32)
    qimg.fill(bg_qcolor)

    painter = QtGui.QPainter(qimg)
    try:
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
        painter.setFont(qfont)
        painter.setPen(fg_qcolor)
        for idx, pline in enumerate(lines):
            rect = QtCore.QRect(0, idx * int(line_h), w, int(line_h))
            painter.drawText(
                rect,
                QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
                pline,
            )
    finally:
        painter.end()

    bpl = qimg.bytesPerLine()
    raw_view = memoryview(qimg.constBits())[: h * bpl]
    arr = np.frombuffer(raw_view, dtype=np.uint8).reshape((h, bpl))[:, : w * 4].reshape((h, w, 4))
    if sys.byteorder == "little":
        out = np.ascontiguousarray(arr[:, :, :3])
    else:
        out = np.ascontiguousarray(arr[:, :, 3:0:-1])
    del raw_view, arr, qimg
    return out


def build_hud_sections(
    settings: ViewerSettings,
    status: RuntimeStatus,
    *,
    auto_thr: float,
    iso_pct: float,
    cmap_name: str,
    visible_keys: Optional[FrozenSet[str]] = None,
):
    r = settings.radiometry
    dn = settings.denoise
    en = settings.enhancement
    dp = settings.display
    an = settings.analysis
    ui = settings.ui

    u = unit_symbol(r.use_kelvin)

    if an.markers_enabled:
        markers_val = f"ON (AUTO {format_delta_01(auto_thr)}{u})"
        markers_col = (80, 255, 160)
    else:
        markers_val = "OFF"
        markers_col = (165, 165, 175)

    if an.iso_mode == "off":
        iso_val = "OFF"
        iso_col = (165, 165, 175)
    elif an.iso_mode == "above":
        iso_disp_str = format_temp_01(an.iso_temp if an.iso_temp is not None else 30.0, r.use_kelvin)
        iso_val = f">={iso_disp_str}{u} ({iso_pct:.1f}%)"
        iso_col = (120, 255, 140)
    else:
        iso_disp_str = format_temp_01(an.iso_temp if an.iso_temp is not None else 30.0, r.use_kelvin)
        iso_band_str = format_delta_01(an.iso_band, signed=False)
        iso_val = f"{iso_disp_str}+-{iso_band_str}{u} ({iso_pct:.1f}%)"
        iso_col = (120, 255, 140)

    if an.iso_alarm_enabled:
        if status.alarm_tripped:
            alarm_val, alarm_col = "TRIPPED!", (60, 60, 255)
        elif an.iso_mode == "above":
            alarm_val, alarm_col = "ARMED", (80, 255, 160)
        else:
            alarm_val, alarm_col = "WAIT (ABOVE)", (0, 200, 255)
    else:
        alarm_val, alarm_col = "OFF", (165, 165, 175)

    if dn.temp_frames <= 1:
        tempnr_val = "OFF (1F)"
        tempnr_col = (165, 165, 175)
    else:
        tempnr_val = f"{dn.temp_frames}F ({dn.temp_frames / FPS:.2f}S)"
        tempnr_col = (80, 255, 160)

    if status.nuc_capturing:
        nuc_col = (0, 220, 255)
    elif status.nuc_active:
        nuc_col = (80, 255, 160)
    else:
        nuc_col = (165, 165, 175)

    if en.dde_mode == "off":
        dde_val, dde_col = "OFF", (165, 165, 175)
    elif en.dde_mode == "dde":
        dde_val, dde_col = f"DDE ({en.dde_strength:.2f})", (80, 255, 160)
    elif en.dde_mode == "dde_phe":
        dde_val, dde_col = f"DDE+PHE ({en.dde_strength:.2f})", (0, 230, 255)
    else:
        dde_val, dde_col = f"DDE+STAT ({en.dde_strength:.2f})", (120, 255, 190)

    deconv_val = "OFF" if en.deconv_strength <= 1e-4 else f"ON ({en.deconv_strength:.1f})"
    deconv_col = (165, 165, 175) if en.deconv_strength <= 1e-4 else (80, 255, 160)

    mfsr_val = f"2X ({status.mfsr_frames}F)" if en.mfsr_enabled else "OFF"
    mfsr_col = (0, 230, 255) if en.mfsr_enabled else (165, 165, 175)

    cal_col = (80, 255, 160) if abs(r.cal_offset) > 1e-6 else (0, 255, 255)
    t_refl_str = format_temp_01(r.t_refl, r.use_kelvin)
    cal_str = format_delta_01(r.cal_offset, signed=True)
    units_val = "KELVIN (K)" if r.use_kelvin else "CELSIUS (C)"
    units_col = (80, 255, 160) if r.use_kelvin else (0, 255, 255)
    gain_col = (0, 180, 255) if status.gain_label == "LOW" else (0, 255, 255)
    scale_str = f"{int(round(dp.scale))}X" if abs(dp.scale - round(dp.scale)) < 0.02 else f"{dp.scale:.2f}X"

    rot_labels = {0: "0 DEG", 90: "+90 DEG", 180: "180 DEG", 270: "-90 DEG"}
    rot_val = rot_labels.get(dp.rotation_deg, f"{dp.rotation_deg} DEG")
    rot_col = (80, 255, 160) if dp.rotation_deg != 0 else (0, 255, 255)

    if dp.flip_h and dp.flip_v:
        mirror_val, mirror_col = "H + V", (80, 255, 160)
    elif dp.flip_h:
        mirror_val, mirror_col = "HORIZ (H)", (80, 255, 160)
    elif dp.flip_v:
        mirror_val, mirror_col = "VERT (V)", (80, 255, 160)
    else:
        mirror_val, mirror_col = "OFF", (165, 165, 175)

    if status.scale_locked and status.scale_min_int is not None:
        l_min = int(round(to_display_temp(status.scale_min_int, r.use_kelvin)))
        l_max = int(round(to_display_temp(status.scale_max_int, r.use_kelvin)))
        lock_val = f"ON ({l_min}..{l_max}{u})"
        lock_col = (0, 180, 255)
        lock_key = "L/LT-RT"
    else:
        lock_val = "OFF"
        lock_col = (165, 165, 175)
        lock_key = "L"

    if status.paused:
        stream_val, stream_col = "PAUSED", (0, 220, 255)
    else:
        stream_val, stream_col = f"{status.measured_fps:.1f} FPS", (80, 255, 160)

    full_view_all_on = ui.hud_enabled and ui.colorbar_enabled and an.profile_enabled
    full_view_val = "ON" if full_view_all_on else "PARTIAL"
    full_view_col = (80, 255, 160) if full_view_all_on else (0, 220, 255)

    raw_sections = [
        (
            "METROLOGY",
            [
                ("anchor_a", "ANCHOR A", "", "LMB/RMB", (165, 165, 175)),
                ("roi_box", "ROI BOX", "", "SHFT+LMB/RMB", (165, 165, 175)),
                ("emissivity", "EMISSIVITY", f"{r.emissivity:.2f}", "E-Q", (80, 255, 160) if r.emissivity < 0.999 else (0, 255, 255)),
                ("t_refl", "T_REFL", f"{t_refl_str} {u}", "3-4", (0, 255, 255) if abs(r.t_refl - 25.0) < 1e-6 else (80, 255, 160)),
                ("calibration", "CALIBRATION", f"{cal_str} {u}", "UP-DN", cal_col),
                ("user_nuc", "USER NUC", status.nuc_progress_str, "K/SHF+K", nuc_col),
                ("units", "UNITS", units_val, "U", units_col),
                ("gain_mode", "GAIN MODE", status.gain_label, "X", gain_col),
            ],
        ),
        (
            "ANALYSIS",
            [
                ("markers", "MARKERS", markers_val, "S", markers_col),
                ("isotherm", "ISOTHERM", iso_val, "I/J-N/[]", iso_col),
                ("iso_alarm", "ISO ALARM", alarm_val, "5", alarm_col),
            ],
        ),
        (
            "DENOISE",
            [
                ("tempnr", "TEMPNR", tempnr_val, "T-Y", tempnr_col),
                ("destripe", "DESTRIPE", "ON" if dn.destripe_enabled else "OFF", ";", (80, 255, 160) if dn.destripe_enabled else (165, 165, 175)),
                ("bilateral", "BILATERAL", "ON (VIS)" if dn.bilateral_enabled else "OFF", "B", (80, 255, 160) if dn.bilateral_enabled else (165, 165, 175)),
            ],
        ),
        (
            "DISPLAY",
            [
                ("detail", "DETAIL", dde_val, "G/,-.", dde_col),
                ("deconv", "DECONV", deconv_val, "'", deconv_col),
                ("super_res", "SUPER RES", mfsr_val, "TAB", mfsr_col),
                ("colormap", "COLORMAP", cmap_name.upper(), "M", (0, 255, 255)),
                ("contrast", "CONTRAST", f"{dp.contrast:.1f}", "F-V", (0, 255, 255)),
                ("gamma", "GAMMA", f"{dp.gamma:.1f}", "1-2", (80, 255, 160) if abs(dp.gamma - 1.0) > 1e-6 else (0, 255, 255)),
                ("blur", "BLUR", f"{dp.blur_level:.1f}", "A-Z", (0, 255, 255)),
                ("rotate", "ROTATE", rot_val, "6/7/8", rot_col),
                ("mirror", "MIRROR", mirror_val, "9-0", mirror_col),
                ("scale", "SCALE", scale_str, "D-C", (0, 255, 255)),
                ("scale_lock", "SCALE LOCK", lock_val, lock_key, lock_col),
            ],
        ),
        (
            "SYSTEM",
            [
                ("stream", "STREAM", stream_val, "SPACE", stream_col),
                ("snapshot", "SNAPSHOT", status.last_snap_str, "P", (0, 255, 255)),
                ("record", "RECORD", status.record_elapsed, "R-O", (60, 80, 255) if status.recording else (165, 165, 175)),
                ("full_view", "FULL VIEW", full_view_val, "H", full_view_col),
                ("fullscreen", "FULLSCREEN", "ON" if status.fullscreen else "OFF", "W", (80, 255, 160) if status.fullscreen else (165, 165, 175)),
                ("quit", "QUIT", "", "ESC", (200, 200, 210)),
            ],
        ),
    ]

    filtered_sections = []
    for sec_title, rows in raw_sections:
        kept = [
            (label_txt, val_txt, key_txt, val_col)
            for row_id, label_txt, val_txt, key_txt, val_col in rows
            if visible_keys is None or row_id in visible_keys
        ]
        if kept:
            filtered_sections.append((sec_title, kept))
    return filtered_sections


def compute_hud_layout(
    sections_structure,
    path_items=None,
    max_path_lines: int = 4,
    compact: bool = False,
) -> dict:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    font_scale = 0.40
    hdr_scale = 0.35

    pad_x = 10
    pad_y = 3 if compact else 5
    col_gap, key_gap = 8, 12
    row_pad = 1 if compact else 2
    hdr_pad = 1 if compact else 2
    sep_gap = 1 if compact else 2

    (lbl_tmpl_w, lbl_h), lbl_b = cv2.getTextSize("CALIBRATION", font, font_scale, thickness)
    (val_tmpl_w, val_h), val_b = cv2.getTextSize("550.0+-25.0K (100.0%)", font, font_scale, thickness)
    (key_tmpl_w, key_h), key_b = cv2.getTextSize("I/J-N/[]", font, font_scale, thickness)
    (wide_hint_w, _), _ = cv2.getTextSize("SHFT+LMB/RMB", font, font_scale, thickness)
    (_, hdr_h), hdr_base = cv2.getTextSize("METROLOGY", font, hdr_scale, thickness)

    max_lbl_w = lbl_tmpl_w
    max_val_w = val_tmpl_w
    max_key_w = key_tmpl_w
    max_valueless_key_w = wide_hint_w
    max_ascent = max(lbl_h, val_h, key_h)
    max_descent = max(lbl_b, val_b, key_b)

    for _, rows in sections_structure:
        for label_txt, val_txt, key_txt, _ in rows:
            (lw, lh), lb = cv2.getTextSize(label_txt, font, font_scale, thickness)
            (vw, vh), vb = cv2.getTextSize(val_txt, font, font_scale, thickness)
            (kw, kh), kb = cv2.getTextSize(key_txt, font, font_scale, thickness)
            max_lbl_w = max(max_lbl_w, lw)
            if val_txt:
                max_val_w = max(max_val_w, vw)
                max_key_w = max(max_key_w, kw)
            else:
                max_valueless_key_w = max(max_valueless_key_w, kw)
            max_ascent = max(max_ascent, lh, vh, kh)
            max_descent = max(max_descent, lb, vb, kb)

    line_h = max(12 if compact else 13, max_ascent + max_descent + row_pad)
    hdr_line_h = max(10 if compact else 11, hdr_h + hdr_base + hdr_pad)
    right_block_w = max(max_val_w + key_gap + max_key_w, max_valueless_key_w)
    panel_w = pad_x * 2 + max_lbl_w + col_gap + right_block_w

    total_rows = sum(len(rows) for _, rows in sections_structure)
    num_sections = len(sections_structure)
    num_seps = max(0, num_sections - 1)

    path_qfont = make_hud_path_font()
    path_fm = QtGui.QFontMetrics(path_qfont)
    path_line_h = max(13, path_fm.height() + (0 if compact else 1))
    path_inner_pad_x = 4
    path_max_text_w = max(80, int(panel_w) - pad_x * 2 - path_inner_pad_x * 2)

    wrapped_paths = []
    paths_total_h = 0
    if path_items:
        paths_total_h += 4
        for key, label, full_path, dimmed in path_items:
            lines = wrap_path_lines(full_path, path_max_text_w, path_qfont, max_lines=max_path_lines)
            wrapped_paths.append(
                {
                    "key": key,
                    "label": label,
                    "full_path": full_path,
                    "lines": lines,
                    "dimmed": bool(dimmed),
                }
            )
            paths_total_h += line_h + len(lines) * path_line_h + 6

    min_required_h = (
        pad_y * 2
        + num_sections * hdr_line_h
        + num_seps * (sep_gap + 2)
        + total_rows * line_h
        + paths_total_h
        + 4
    )

    return {
        "panel_w": int(panel_w),
        "min_h": int(min_required_h),
        "font_scale": font_scale,
        "hdr_scale": hdr_scale,
        "path_qfont": path_qfont,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "col_gap": col_gap,
        "max_lbl_w": max_lbl_w,
        "max_val_w": max_val_w,
        "max_ascent": max_ascent,
        "max_descent": max_descent,
        "line_h": line_h,
        "hdr_h": hdr_h,
        "hdr_line_h": hdr_line_h,
        "path_line_h": path_line_h,
        "path_inner_pad_x": path_inner_pad_x,
        "sep_gap": sep_gap,
        "wrapped_paths": wrapped_paths,
        "path_img_cache": {},
    }


def render_hud_panel(
    height: int,
    hud_layout: dict,
    sections,
    hovered_copy_key: str = None,
    copied_flash_key: str = None,
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    panel_w = hud_layout["panel_w"]
    font_scale = hud_layout["font_scale"]
    hdr_scale = hud_layout["hdr_scale"]
    path_qfont = hud_layout["path_qfont"]
    pad_x = hud_layout["pad_x"]
    pad_y = hud_layout["pad_y"]
    col_gap = hud_layout["col_gap"]
    max_lbl_w = hud_layout["max_lbl_w"]
    max_val_w = hud_layout["max_val_w"]
    max_ascent = hud_layout["max_ascent"]
    max_descent = hud_layout["max_descent"]
    line_h = hud_layout["line_h"]
    hdr_h = hud_layout["hdr_h"]
    hdr_line_h = hud_layout["hdr_line_h"]
    path_line_h = hud_layout["path_line_h"]
    path_inner_pad_x = hud_layout["path_inner_pad_x"]
    sep_gap = hud_layout["sep_gap"]
    wrapped_paths = hud_layout.get("wrapped_paths", [])
    path_img_cache = hud_layout.get("path_img_cache")

    panel_h = max(int(height), hud_layout["min_h"])
    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:, :] = (16, 16, 18)
    cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), (60, 60, 66), 1)

    x_lbl = pad_x
    x_val = pad_x + max_lbl_w + col_gap
    x_key_right = panel_w - pad_x
    y_cursor = pad_y

    for sec_idx, (sec_title, rows) in enumerate(sections):
        if sec_idx > 0:
            sep_y = y_cursor + 1
            cv2.line(panel, (pad_x, sep_y), (panel_w - pad_x, sep_y), (46, 46, 54), 1)
            y_cursor += sep_gap + 2

        hdr_y = y_cursor + hdr_h + 1
        cv2.putText(panel, sec_title, (x_lbl, hdr_y), font, hdr_scale, (135, 145, 165), thickness, cv2.LINE_AA)
        y_cursor += hdr_line_h

        for label_txt, val_txt, key_txt, val_color in rows:
            y_pos = y_cursor + (line_h - (max_ascent + max_descent)) // 2 + max_ascent
            if y_pos + max_descent + 1 >= panel_h:
                break

            cv2.putText(panel, label_txt, (x_lbl, y_pos), font, font_scale, (195, 200, 210), thickness, cv2.LINE_AA)
            if val_txt:
                cv2.putText(panel, val_txt, (x_val, y_pos), font, font_scale, val_color, thickness, cv2.LINE_AA)
            if key_txt:
                (kw, _), _ = cv2.getTextSize(key_txt, font, font_scale, thickness)
                min_kx = (x_val + max_val_w + 4) if val_txt else (x_lbl + max_lbl_w + col_gap)
                kx = max(min_kx, x_key_right - kw)
                cv2.putText(panel, key_txt, (kx, y_pos), font, font_scale, (135, 185, 240), thickness, cv2.LINE_AA)

            y_cursor += line_h

    copy_hitboxes = {}
    if wrapped_paths:
        y_cursor += 4
        box_x0 = pad_x
        box_x1 = panel_w - pad_x - 1
        for item in wrapped_paths:
            key = item["key"]
            label = item["label"]
            full_path = item["full_path"]
            lines = item["lines"]
            dimmed = item["dimmed"]

            card_h = line_h + len(lines) * path_line_h + 3
            if y_cursor + card_h >= panel_h:
                break

            is_copied = copied_flash_key == key
            is_hovered = hovered_copy_key == key

            box_y0 = y_cursor
            box_y1 = y_cursor + card_h - 1
            bg_col = (26, 36, 30) if is_copied else ((26, 30, 38) if is_hovered else (20, 21, 25))
            border_col = (80, 230, 145) if is_copied else ((100, 165, 230) if is_hovered else (44, 46, 54))
            cv2.rectangle(panel, (box_x0, box_y0), (box_x1, box_y1), bg_col, -1)
            cv2.rectangle(panel, (box_x0, box_y0), (box_x1, box_y1), border_col, 1)

            hdr_text_x = box_x0 + path_inner_pad_x
            hdr_text_y = box_y0 + (line_h - (max_ascent + max_descent)) // 2 + max_ascent
            lbl_col = (155, 160, 170) if dimmed else (185, 195, 210)
            cv2.putText(panel, label, (hdr_text_x, hdr_text_y), font, hdr_scale, lbl_col, thickness, cv2.LINE_AA)

            badge_txt = "[COPIED!]" if is_copied else "[COPY]"
            badge_col = (80, 255, 160) if is_copied else ((150, 230, 255) if is_hovered else (135, 185, 240))
            (bw, _), _ = cv2.getTextSize(badge_txt, font, hdr_scale, thickness)
            badge_x = box_x1 - path_inner_pad_x - bw
            cv2.putText(panel, badge_txt, (badge_x, hdr_text_y), font, hdr_scale, badge_col, thickness, cv2.LINE_AA)

            path_col = (
                (145, 150, 160)
                if (dimmed and not is_hovered and not is_copied)
                else ((240, 245, 255) if is_hovered else (210, 216, 226))
            )
            inner_w = (box_x1 - path_inner_pad_x) - hdr_text_x + 1
            cache_key = (key, is_hovered, is_copied, inner_w)
            if path_img_cache is not None and cache_key in path_img_cache:
                lines_bgr = path_img_cache[cache_key]
            else:
                lines_bgr = render_path_lines_bgr(
                    lines,
                    width=inner_w,
                    line_h=path_line_h,
                    qfont=path_qfont,
                    bg_bgr=bg_col,
                    fg_bgr=path_col,
                )
                if path_img_cache is not None:
                    path_img_cache[cache_key] = lines_bgr

            y_img0 = box_y0 + line_h
            y_img1 = y_img0 + lines_bgr.shape[0]
            panel[y_img0:y_img1, hdr_text_x : hdr_text_x + inner_w] = lines_bgr

            copy_hitboxes[key] = (
                QtCore.QRect(box_x0, box_y0, box_x1 - box_x0 + 1, box_y1 - box_y0 + 1),
                full_path,
            )
            y_cursor += card_h + 3

    return panel, copy_hitboxes