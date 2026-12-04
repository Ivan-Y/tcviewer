"""Optional USB vendor command bridge (P2Pro_cmd) for hardware gain switching."""

import importlib.util


class TC001HardwareBridge:
    """
    Optional bridge to LeoDJ's P2Pro_cmd USB vendor command interface (0x0BDA:0x5830)
    for switching hardware High/Low temperature gain ranges.
    Degrades gracefully if P2Pro_cmd / pyusb or USB permissions are absent.
    """

    def __init__(self):
        self._cmd_mod = None
        self._dev = None
        self._gain_mode = 1
        self._module_available = True
        try:
            if importlib.util.find_spec("P2Pro") is None:
                self._module_available = False
        except Exception:
            self._module_available = False

    def _ensure_connected(self):
        if self._dev is not None:
            return True, None
        if not self._module_available:
            return False, "GAIN CTRL NEEDS P2Pro_cmd + pyusb"
        try:
            import P2Pro.P2Pro_cmd as p2_cmd  # type: ignore

            self._cmd_mod = p2_cmd
            self._dev = p2_cmd.P2Pro()
            try:
                cur = self._dev.get_prop_tpd_params(p2_cmd.PropTpdParams.TPD_PROP_GAIN_SEL)
                if isinstance(cur, (int, float)) and int(cur) in (0, 1):
                    self._gain_mode = int(cur)
            except Exception:
                pass
            return True, None
        except ImportError:
            self._module_available = False
            self._dev = None
            return False, "GAIN CTRL NEEDS P2Pro_cmd + pyusb"
        except Exception:
            self._dev = None
            return False, "GAIN CTRL: USB PERMISSION / DEVICE ERR"

    def gain_label(self) -> str:
        if not self._module_available:
            return "HIGH (SW)"
        return "HIGH" if self._gain_mode == 1 else "LOW"

    def toggle_gain(self):
        ok, err = self._ensure_connected()
        if not ok:
            return False, self.gain_label(), err

        target = 0 if self._gain_mode == 1 else 1
        try:
            prop = self._cmd_mod.PropTpdParams.TPD_PROP_GAIN_SEL
            self._dev.set_prop_tpd_params(prop, target)
            self._gain_mode = target
            return True, self.gain_label(), f"GAIN -> {'HIGH (-20..150C)' if target == 1 else 'LOW (150..550C)'}"
        except Exception:
            self._dev = None
            return False, self.gain_label(), "GAIN SWITCH FAILED"

