"""Keyboard action mapping supporting US QWERTY and RU/UA layouts."""

from PySide6 import QtCore, QtGui

# US QWERTY physical key codes + same-key Cyrillic equivalents (Russian/Ukrainian)
PHYSICAL_KEY_GROUPS = {
    "BLUR_UP": {ord("a"), ord("A"), ord("ф"), ord("Ф")},
    "BLUR_DOWN": {ord("z"), ord("Z"), ord("я"), ord("Я")},
    "TOGGLE_MARKERS": {ord("s"), ord("S"), ord("ы"), ord("Ы"), ord("і"), ord("І")},
    "SCALE_UP": {ord("d"), ord("D"), ord("в"), ord("В")},
    "SCALE_DOWN": {ord("c"), ord("C"), ord("с"), ord("С")},
    "CONTRAST_UP": {ord("f"), ord("F"), ord("а"), ord("А")},
    "CONTRAST_DOWN": {ord("v"), ord("V"), ord("м"), ord("М")},
    "GAMMA_DOWN": {ord("1"), int(QtCore.Qt.Key.Key_1)},
    "GAMMA_UP": {ord("2"), int(QtCore.Qt.Key.Key_2)},
    "TREFL_DOWN": {ord("3"), int(QtCore.Qt.Key.Key_3)},
    "TREFL_UP": {ord("4"), int(QtCore.Qt.Key.Key_4)},
    "ISO_ALARM": {ord("5"), int(QtCore.Qt.Key.Key_5)},
    "ROTATE_CCW": {ord("6"), int(QtCore.Qt.Key.Key_6)},
    "ROTATE_CW": {ord("7"), int(QtCore.Qt.Key.Key_7)},
    "ROTATE_180": {ord("8"), int(QtCore.Qt.Key.Key_8)},
    "FLIP_H": {ord("9"), int(QtCore.Qt.Key.Key_9)},
    "FLIP_V": {ord("0"), int(QtCore.Qt.Key.Key_0)},
    "TEMPNR_UP": {ord("t"), ord("T"), ord("е"), ord("Е")},
    "TEMPNR_DOWN": {ord("y"), ord("Y"), ord("н"), ord("Н")},
    "EMISS_UP": {ord("e"), ord("E"), ord("у"), ord("У")},
    "EMISS_DOWN": {ord("q"), ord("Q"), ord("й"), ord("Й")},
    "TOGGLE_UNITS": {ord("u"), ord("U"), ord("г"), ord("Г")},
    "TOGGLE_GAIN": {ord("x"), ord("X"), ord("ч"), ord("Ч")},
    "ISO_MODE": {ord("i"), ord("I"), ord("ш"), ord("Ш")},
    "ISO_UP": {ord("j"), ord("J"), ord("о"), ord("О"), ord("="), ord("+")},
    "ISO_DOWN": {ord("n"), ord("N"), ord("т"), ord("Т"), ord("-"), ord("_")},
    "ISO_BAND_DOWN": {ord("["), ord("х"), ord("Х")},
    "ISO_BAND_UP": {ord("]"), ord("ъ"), ord("Ъ"), ord("ї"), ord("Ї")},
    "BILATERAL": {ord("b"), ord("B"), ord("и"), ord("И")},
    "DDE_MODE": {ord("g"), ord("G"), ord("п"), ord("П")},
    "DDE_DOWN": {ord(","), ord("<"), ord("б"), ord("Б")},
    "DDE_UP": {ord("."), ord(">"), ord("ю"), ord("Ю")},
    "DESTRIPE": {ord(";"), ord(":"), ord("ж"), ord("Ж")},
    "DECONV_STEP": {ord("'"), ord('"'), ord("э"), ord("Э")},
    "NUC_ACTION": {ord("k"), ord("K"), ord("л"), ord("Л")},
    "SCALE_LOCK": {ord("l"), ord("L"), ord("д"), ord("Д")},
    "COLORMAP": {ord("m"), ord("M"), ord("ь"), ord("Ь")},
    "FULL_VIEW": {ord("h"), ord("H"), ord("р"), ord("Р")},
    "SNAPSHOT": {ord("p"), ord("P"), ord("з"), ord("З")},
    "REC_START": {ord("r"), ord("R"), ord("к"), ord("К")},
    "REC_STOP": {ord("o"), ord("O"), ord("щ"), ord("Щ")},
    "FULLSCREEN": {ord("w"), ord("W"), ord("ц"), ord("Ц")},
    "PAUSE": {ord(" "), int(QtCore.Qt.Key.Key_Space)},
    "QUIT": {27, int(QtCore.Qt.Key.Key_Escape)},
}


def match_qt_action(event: QtGui.QKeyEvent):
    KM = QtCore.Qt.KeyboardModifier
    if event.modifiers() & (KM.ControlModifier | KM.AltModifier | KM.MetaModifier):
        return None

    K = QtCore.Qt.Key
    key_code = int(event.key())
    if key_code in PHYSICAL_KEY_GROUPS["QUIT"]:
        return "QUIT"
    if key_code == int(K.Key_Up):
        return "CAL_UP"
    if key_code == int(K.Key_Down):
        return "CAL_DOWN"
    if key_code == int(K.Key_Left):
        return "LOCK_LEFT"
    if key_code == int(K.Key_Right):
        return "LOCK_RIGHT"
    if key_code == int(K.Key_Space):
        return "PAUSE"
    if key_code in (int(K.Key_Tab), int(K.Key_Backtab)):
        return "MFSR_TOGGLE"
    if key_code == int(K.Key_Backspace):
        return "RESET_MEAS"
    if key_code == int(K.Key_Home):
        return "RESET_DISPLAY"

    candidates = set()
    if 0 <= key_code <= 0x10FFFF:
        candidates.add(key_code)
    text = event.text() or ""
    for ch in text:
        candidates.add(ord(ch))

    for action, codes in PHYSICAL_KEY_GROUPS.items():
        if candidates & codes:
            return action
    return None