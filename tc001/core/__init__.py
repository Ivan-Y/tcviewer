"""Structured application state, domain settings dataclasses, metrics, and UI effect descriptors."""

from dataclasses import asdict, dataclass, field
import math
from typing import FrozenSet, Optional, Tuple

from .constants import COLORMAPS, DDE_MODES, ISOTHERM_MODES, MAX_SCALE, MIN_SCALE
from .geometry import normalize_rotation_deg
from .units import clamp_blur_level, nearest_temporal_preset


@dataclass
class RadiometrySettings:
    emissivity: float = 1.0
    t_refl: float = 25.0
    cal_offset: float = 0.0
    use_kelvin: bool = False
    nuc_enabled: bool = True

    def clamp(self) -> None:
        self.emissivity = max(0.10, min(1.00, round(float(self.emissivity), 2)))
        self.t_refl = max(-40.0, min(200.0, round(float(self.t_refl), 1)))
        self.cal_offset = max(-10.0, min(10.0, round(float(self.cal_offset), 1)))
        self.use_kelvin = bool(self.use_kelvin)
        self.nuc_enabled = bool(self.nuc_enabled)


@dataclass
class DenoiseSettings:
    temp_frames: int = 2
    destripe_enabled: bool = True
    bilateral_enabled: bool = False
    bilateral_temp_sigma: float = 0.25

    def clamp(self) -> None:
        self.temp_frames = nearest_temporal_preset(int(self.temp_frames))
        self.destripe_enabled = bool(self.destripe_enabled)
        self.bilateral_enabled = bool(self.bilateral_enabled)
        self.bilateral_temp_sigma = max(0.05, float(self.bilateral_temp_sigma))


@dataclass
class EnhancementSettings:
    dde_mode: str = "dde"
    dde_strength: float = 1.25
    deconv_strength: float = 0.4
    mfsr_enabled: bool = False

    def clamp(self) -> None:
        if self.dde_mode not in DDE_MODES:
            self.dde_mode = "dde"
        self.dde_strength = max(0.5, min(3.0, round(float(self.dde_strength) * 4.0) / 4.0))
        self.deconv_strength = max(0.0, min(1.0, round(float(self.deconv_strength), 2)))
        self.mfsr_enabled = bool(self.mfsr_enabled)


@dataclass
class DisplaySettings:
    scale: float = 4.0
    desired_scale: float = 4.0
    colormap_idx: int = 0
    contrast: float = 1.0
    gamma: float = 1.0
    blur_level: float = 0.0
    rotation_deg: int = 0
    flip_h: bool = False
    flip_v: bool = False

    def clamp(self) -> None:
        self.desired_scale = max(MIN_SCALE, min(MAX_SCALE, float(self.desired_scale)))
        self.scale = max(MIN_SCALE, min(MAX_SCALE, float(self.scale)))
        self.colormap_idx = int(self.colormap_idx) % len(COLORMAPS)
        self.contrast = max(0.1, min(3.0, round(float(self.contrast), 1)))
        self.gamma = max(0.4, min(2.2, round(float(self.gamma), 1)))
        self.blur_level = clamp_blur_level(float(self.blur_level))
        self.rotation_deg = normalize_rotation_deg(int(self.rotation_deg))
        self.flip_h = bool(self.flip_h)
        self.flip_v = bool(self.flip_v)


@dataclass
class AnalysisSettings:
    markers_enabled: bool = True
    profile_enabled: bool = True
    iso_mode: str = "off"
    iso_temp: Optional[float] = None
    iso_band: float = 1.0
    iso_alarm_enabled: bool = False

    def clamp(self) -> None:
        self.markers_enabled = bool(self.markers_enabled)
        self.profile_enabled = bool(self.profile_enabled)
        if self.iso_mode not in ISOTHERM_MODES:
            self.iso_mode = "off"
        if self.iso_temp is not None:
            val = float(self.iso_temp)
            self.iso_temp = max(-40.0, min(600.0, round(val, 1))) if math.isfinite(val) else None
        self.iso_band = max(0.2, min(25.0, round(float(self.iso_band), 1)))
        self.iso_alarm_enabled = bool(self.iso_alarm_enabled)


@dataclass
class UiLayoutSettings:
    hud_enabled: bool = True
    colorbar_enabled: bool = True
    # None -> show all rows in HUD; otherwise show only listed row keys (for compact/decluttered HUD)
    hud_visible_keys: Optional[FrozenSet[str]] = None

    def clamp(self) -> None:
        self.hud_enabled = bool(self.hud_enabled)
        self.colorbar_enabled = bool(self.colorbar_enabled)


@dataclass
class ViewerSettings:
    radiometry: RadiometrySettings = field(default_factory=RadiometrySettings)
    denoise: DenoiseSettings = field(default_factory=DenoiseSettings)
    enhancement: EnhancementSettings = field(default_factory=EnhancementSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    analysis: AnalysisSettings = field(default_factory=AnalysisSettings)
    ui: UiLayoutSettings = field(default_factory=UiLayoutSettings)

    def clamp_all(self) -> None:
        self.radiometry.clamp()
        self.denoise.clamp()
        self.enhancement.clamp()
        self.display.clamp()
        self.analysis.clamp()
        self.ui.clamp()

    @classmethod
    def from_profile_dict(cls, cfg: dict) -> "ViewerSettings":
        scale_val = float(cfg["scale"])
        settings = cls(
            radiometry=RadiometrySettings(
                emissivity=float(cfg["emissivity"]),
                t_refl=float(cfg["t_refl"]),
                cal_offset=float(cfg["cal_offset"]),
                use_kelvin=bool(cfg["use_kelvin"]),
                nuc_enabled=bool(cfg["nuc_enabled"]),
            ),
            denoise=DenoiseSettings(
                temp_frames=int(cfg["temp_frames"]),
                destripe_enabled=bool(cfg["destripe_enabled"]),
                bilateral_enabled=bool(cfg["bilateral_enabled"]),
                bilateral_temp_sigma=float(cfg["bilateral_temp_sigma"]),
            ),
            enhancement=EnhancementSettings(
                dde_mode=str(cfg["dde_mode"]),
                dde_strength=float(cfg["dde_strength"]),
                deconv_strength=float(cfg["deconv_strength"]),
                mfsr_enabled=bool(cfg["mfsr_enabled"]),
            ),
            display=DisplaySettings(
                scale=scale_val,
                desired_scale=scale_val,
                colormap_idx=int(cfg["colormap"]),
                contrast=float(cfg["contrast"]),
                gamma=float(cfg["gamma"]),
                blur_level=float(cfg["blur"]),
                rotation_deg=int(cfg["rotation_deg"]),
                flip_h=bool(cfg["flip_h"]),
                flip_v=bool(cfg["flip_v"]),
            ),
            analysis=AnalysisSettings(
                markers_enabled=bool(cfg["markers_enabled"]),
                profile_enabled=bool(cfg["profile_enabled"]),
                iso_mode=str(cfg["iso_mode"]),
                iso_temp=float(cfg["iso_temp"]) if cfg["iso_temp"] is not None else None,
                iso_band=float(cfg["iso_band"]),
                iso_alarm_enabled=bool(cfg["iso_alarm"]),
            ),
            ui=UiLayoutSettings(
                hud_enabled=bool(cfg["hud"]),
                colorbar_enabled=bool(cfg["colorbar_enabled"]),
            ),
        )
        settings.clamp_all()
        return settings

    def to_profile_dict(self) -> dict:
        return {
            "scale": round(float(self.display.desired_scale), 2),
            "colormap": int(self.display.colormap_idx),
            "blur": float(self.display.blur_level),
            "contrast": float(self.display.contrast),
            "gamma": float(self.display.gamma),
            "rotation_deg": int(self.display.rotation_deg),
            "flip_h": bool(self.display.flip_h),
            "flip_v": bool(self.display.flip_v),
            "cal_offset": float(self.radiometry.cal_offset),
            "use_kelvin": bool(self.radiometry.use_kelvin),
            "emissivity": float(self.radiometry.emissivity),
            "t_refl": float(self.radiometry.t_refl),
            "temp_frames": int(self.denoise.temp_frames),
            "bilateral_enabled": bool(self.denoise.bilateral_enabled),
            "bilateral_temp_sigma": float(self.denoise.bilateral_temp_sigma),
            "destripe_enabled": bool(self.denoise.destripe_enabled),
            "nuc_enabled": bool(self.radiometry.nuc_enabled),
            "dde_mode": str(self.enhancement.dde_mode),
            "dde_strength": float(self.enhancement.dde_strength),
            "deconv_strength": float(self.enhancement.deconv_strength),
            "mfsr_enabled": bool(self.enhancement.mfsr_enabled),
            "colorbar_enabled": bool(self.ui.colorbar_enabled),
            "hud": bool(self.ui.hud_enabled),
            "markers_enabled": bool(self.analysis.markers_enabled),
            "profile_enabled": bool(self.analysis.profile_enabled),
            "iso_mode": str(self.analysis.iso_mode),
            "iso_temp": self.analysis.iso_temp,
            "iso_band": float(self.analysis.iso_band),
            "iso_alarm": bool(self.analysis.iso_alarm_enabled),
        }

    def copy(self) -> "ViewerSettings":
        return ViewerSettings(
            radiometry=RadiometrySettings(**asdict(self.radiometry)),
            denoise=DenoiseSettings(**asdict(self.denoise)),
            enhancement=EnhancementSettings(**asdict(self.enhancement)),
            display=DisplaySettings(**asdict(self.display)),
            analysis=AnalysisSettings(**asdict(self.analysis)),
            ui=UiLayoutSettings(
                hud_enabled=self.ui.hud_enabled,
                colorbar_enabled=self.ui.colorbar_enabled,
                hud_visible_keys=self.ui.hud_visible_keys,
            ),
        )


@dataclass
class FrameMetrics:
    avg_c: float
    frame_min_c: float
    frame_max_c: float
    center_c: float
    disp_min_c: float
    disp_max_c: float
    auto_thr: float
    max_state: Optional[Tuple[int, int, float]]
    min_state: Optional[Tuple[int, int, float]]
    scale_min_int: int
    scale_max_int: int
    anchor_temp_c: Optional[float] = None
    probe_temp_c: Optional[float] = None
    delta_temp_c: Optional[float] = None
    profile_res: Optional[tuple] = None
    profile_stats: Optional[Tuple[float, float, float]] = None
    roi_stats: Optional[Tuple[float, float, float]] = None
    iso_pct: float = 0.0
    alarm_tripped: bool = False

    def to_metadata_dict(self) -> dict:
        return {
            "avg": self.avg_c,
            "min": self.frame_min_c,
            "max": self.frame_max_c,
            "center": self.center_c,
            "profile_stats": list(self.profile_stats) if self.profile_stats is not None else None,
            "roi_stats": list(self.roi_stats) if self.roi_stats is not None else None,
        }


@dataclass
class RuntimeStatus:
    paused: bool = False
    camera_online: bool = False
    ffc_active: bool = False
    stream_frozen: bool = False
    measured_fps: float = 0.0
    recording: bool = False
    record_elapsed: str = "00:00:00"
    last_snap_str: str = "NONE"
    fullscreen: bool = False
    gain_label: str = "HIGH (SW)"
    nuc_progress_str: str = "NONE"
    nuc_capturing: bool = False
    nuc_active: bool = False
    mfsr_frames: int = 0
    scale_locked: bool = False
    scale_min_int: Optional[int] = None
    scale_max_int: Optional[int] = None
    alarm_tripped: bool = False
    alert_text: Optional[str] = None


@dataclass
class ActionResult:
    handled: bool = True
    rerender: bool = False
    recompute_temp: bool = False
    update_trackers_on_recompute: bool = True
    update_window_constraints: bool = False
    recenter_window: bool = False
    toggle_fullscreen: bool = False
    request_close: bool = False
    alert_msg: Optional[str] = None
    alert_duration_sec: float = 3.0