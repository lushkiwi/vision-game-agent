"""macOS input backend: synthetic keyboard events via Quartz CGEventPost.

ARCHITECTURE.md §3.2 / §7: requires the Accessibility permission (TCC) for the
process running the agent. Events are posted at the HID tap level, so they go
to whichever window has focus — focus_window() runs before every batch.
"""

import re
import time

import Quartz
from AppKit import NSApplicationActivateIgnoringOtherApps, NSWorkspace

from .base import (
    BaseInput,
    GBAButton,
    InputError,
    InputPermissionError,
    KeymapError,
)

PERMISSION_HELP = (
    "grant Accessibility permission to this terminal/IDE in "
    "System Settings → Privacy & Security → Accessibility, then restart it"
)

# macOS virtual key codes (ANSI layout) for every key name the keymap may use.
MACOS_VIRTUAL_KEYCODES: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7,
    "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15,
    "y": 16, "t": 17, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37,
    "j": 38, "k": 40, "n": 45, "m": 46,
    "1": 18, "2": 19, "3": 20, "4": 21, "5": 23, "6": 22, "7": 26,
    "8": 28, "9": 25, "0": 29,
    "enter": 36, "return": 36, "backspace": 51, "delete": 51,
    "tab": 48, "space": 49, "escape": 53,
    "left": 123, "right": 124, "down": 125, "up": 126,
}

# Pause after activating the emulator so focus lands before events post.
FOCUS_SETTLE_S = 0.3


class QuartzInput(BaseInput):
    def __init__(self, settings, keymap, hotkeys=None):
        super().__init__(settings, keymap, hotkeys=hotkeys)
        self._ensure_post_event_permission()
        try:
            self._keycodes: dict[GBAButton, int] = {
                button: MACOS_VIRTUAL_KEYCODES[key_name]
                for button, key_name in keymap.items()
            }
        except KeyError as exc:
            raise KeymapError(
                f"key name {exc.args[0]!r} from config/keymap.toml has no "
                "macOS virtual key code — add it to MACOS_VIRTUAL_KEYCODES "
                "or use a supported name"
            ) from None

    # -------------------------------------------------------------- events

    def press(self, button: GBAButton, hold_ms: int) -> None:
        keycode = self._keycodes[button]
        self._post_key(keycode, down=True)
        time.sleep(hold_ms / 1000)
        self._post_key(keycode, down=False)

    def press_key(self, key_name: str, hold_ms: int) -> None:
        try:
            keycode = MACOS_VIRTUAL_KEYCODES[key_name.lower()]
        except KeyError:
            raise KeymapError(
                f"hotkey key name {key_name!r} has no macOS virtual key code "
                "— add it to MACOS_VIRTUAL_KEYCODES or use a supported name"
            ) from None
        self._post_key(keycode, down=True)
        time.sleep(hold_ms / 1000)
        self._post_key(keycode, down=False)

    @staticmethod
    def _post_key(keycode: int, down: bool) -> None:
        event = Quartz.CGEventCreateKeyboardEvent(None, keycode, down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    # --------------------------------------------------------------- focus

    def focus_window(self) -> None:
        pattern = re.compile(self.settings.window_title, re.IGNORECASE)
        for app in NSWorkspace.sharedWorkspace().runningApplications():
            name = app.localizedName() or ""
            if pattern.search(name):
                if not app.isActive():
                    app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
                    time.sleep(FOCUS_SETTLE_S)
                return
        raise InputError(
            f"no running application matches {self.settings.window_title!r} — "
            "launch mGBA before sending input"
        )

    # ----------------------------------------------------------- permissions

    @staticmethod
    def _ensure_post_event_permission() -> None:
        preflight = getattr(Quartz, "CGPreflightPostEventAccess", None)
        if preflight is None:
            return  # ancient macOS: no TCC gate to check
        if preflight():
            return
        request = getattr(Quartz, "CGRequestPostEventAccess", None)
        if request is not None:
            request()  # registers the app in the Accessibility pane + prompts
        raise InputPermissionError(
            f"Accessibility permission is not granted — {PERMISSION_HELP}"
        )
