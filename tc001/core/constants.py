"""Hardware, processing, and application constants (Qt-free)."""

import os
import cv2

COLORMAPS = [
    ("Jet", cv2.COLORMAP_JET, False),
    ("Hot", cv2.COLORMAP_HOT, False),
    ("Magma", cv2.COLORMAP_MAGMA, False),
    ("Inferno", cv2.COLORMAP_INFERNO, False),
    ("Plasma", cv2.COLORMAP_PLASMA, False),
    ("Bone", cv2.COLORMAP_BONE, False),
    ("Spring", cv2.COLORMAP_SPRING, False),
    ("Autumn", cv2.COLORMAP_AUTUMN, False),
    ("Viridis", cv2.COLORMAP_VIRIDIS, False),
    ("Parula", cv2.COLORMAP_PARULA, False),
    # COLORMAP_RAINBOW goes Red(0)->Violet(255) in BGR; swapping B<->R turns it into Blue(cold)->Red(hot)
    ("Inv Rainbow", cv2.COLORMAP_RAINBOW, True),
]

SENSOR_W = 256
SENSOR_H = 192
RAW_FRAME_H = SENSOR_H * 2
RAW_FRAME_BYTES = SENSOR_W * RAW_FRAME_H * 2
MIN_SCALE = 2.0
MAX_SCALE = 5.0
FPS = 25.0
KELVIN_OFFSET = 273.15
TEMPORAL_PRESETS = [1, 2, 3, 4, 8, 16, 32, 64, 128, 256]
ISOTHERM_MODES = ("off", "above", "band")
DDE_MODES = ("off", "dde", "dde_phe", "dde_stat")
DECONV_LEVELS = (0.0, 0.4, 0.7, 1.0)
NUC_CAPTURE_FRAMES = 32
PROFILE_PATH = os.path.expanduser("~/.config/tc001_viewer.json")
WINDOW_NAME = "TC001 Viewer"

KEYBINDINGS_LINES = [
    "A - Z   : BLUR + / - 0.5 (0.0..2.0, VISUAL ONLY)",
    "S       : TOGGLE MIN / MAX MARKERS (AUTO THRESHOLD)",
    "D - C   : SCALE + / - (2X..5X + CENTER WINDOW, ALSO MOUSE RESIZE / WHEEL)",
    "F - V   : CONTRAST + / - (VISUAL ONLY)",
    "1 - 2   : GAMMA - / + 0.1 (0.4..2.2, VISUAL ONLY)",
    "6/7/8   : ROTATE -90 / +90 / 180 DEG (AUTO PORTRAIT/LANDSCAPE)",
    "9 - 0   : MIRROR HORIZONTAL / VERTICAL",
    "T - Y   : TEMPNR FRAMES (1=OFF, 2, 3, 4..256)",
    "E - Q   : EMISSIVITY + / - (0.10..1.00)",
    "3 - 4   : REFLECTED TEMP T_REFL - / + 1 C",
    "UP - DN : CALIBRATION OFFSET +/- 0.5 C (SHIFT: +/- 0.1 C, RANGE +/-10 C)",
    "LT - RT : SHIFT LOCKED SCALE BOUNDS (SHIFT: NARROW / WIDEN SPAN)",
    "U       : TOGGLE UNITS (CELSIUS C / KELVIN K)",
    "X       : TOGGLE GAIN RANGE (HIGH / LOW, REQUIRES P2Pro_cmd)",
    "K       : 1-PT USER NUC TOGGLE / CAPTURE (SHIFT+K: RECALIBRATE ON CAP)",
    ";       : TOGGLE WAVELET-FFT DESTRIPING (COL/ROW FPN)",
    "G       : DETAIL MODE (OFF -> DDE -> DDE+PHE -> DDE+STAT, VISUAL ONLY)",
    ", - .   : DDE DETAIL STRENGTH - / + 0.25 (0.50..3.00)",
    "'       : PSF WIENER DECONVOLUTION (OFF / 0.4 / 0.7 / 1.0, VISUAL ONLY)",
    "TAB     : TOGGLE 2X SUPER-RESOLUTION (MFSR SUB-PIXEL STACKING)",
    "I       : ISOTHERM MODE (OFF -> ABOVE -> BAND)",
    "J - N   : ISOTHERM TEMP + / - 0.5 (ALSO + / -)",
    "[ - ]   : ISOTHERM BAND HALF-WIDTH - / + 0.2 (0.2..25.0)",
    "5       : TOGGLE ISOTHERM ALARM (IN ABOVE MODE)",
    "B       : TOGGLE 3X3 BILATERAL FILTER (VISUAL ONLY)",
    "L       : LOCK / UNLOCK SCALE BOUNDS",
    "M       : NEXT COLORMAP",
    "H       : FULL VIEW MODE (TOGGLE HUD + COLORBAR + LINE PROFILE)",
    "BKSP    : CLEAR ANCHOR A & ROI BOX",
    "HOME    : RESET DISPLAY (CONTRAST=1.0, GAMMA=1.0, BLUR=0.0)",
    "SPACE   : PAUSE / RESUME LIVE STREAM",
    "P       : SNAPSHOT PNG + NPY + CSV + JSON",
    "R - O   : START / STOP RECORD",
    "W       : TOGGLE FULLSCREEN",
    "ESC     : EXIT FULLSCREEN / QUIT",
]
