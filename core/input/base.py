"""Input abstraction: semantic agent actions → timed OS key events.

Implements the BaseInput contract from ARCHITECTURE.md §2.2. Platform
backends (core/input/macos.py, windows.py, x11.py) supply press and
focus_window; action semantics and timing live here, shared by all.

The GBA-button → keyboard-key table is configuration (config/keymap.toml),
injected at construction — never hardcoded in this module.
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from config import Settings


class InputError(RuntimeError):
    """Base class for all input failures."""


class KeymapError(InputError):
    """The configured keymap is missing buttons or names unknown ones."""


class InputPermissionError(InputError):
    """The OS denied synthetic input (e.g. macOS Accessibility TCC)."""


class UnsupportedPlatformError(InputError):
    """No input backend exists for this platform."""


class GBAButton(StrEnum):
    A = "A"
    B = "B"
    START = "START"
    SELECT = "SELECT"
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    L = "L"
    R = "R"


class AgentAction(StrEnum):
    # menu / interaction: tap, then settle long enough for text-box scroll
    PRESS_A = "PRESS_A"
    PRESS_B = "PRESS_B"
    PRESS_START = "PRESS_START"
    PRESS_SELECT = "PRESS_SELECT"
    # locomotion: hold long enough to walk exactly one tile
    MOVE_UP = "MOVE_UP"
    MOVE_DOWN = "MOVE_DOWN"
    MOVE_LEFT = "MOVE_LEFT"
    MOVE_RIGHT = "MOVE_RIGHT"
    # orientation: tap short enough to turn in place WITHOUT stepping
    FACE_UP = "FACE_UP"
    FACE_DOWN = "FACE_DOWN"
    FACE_LEFT = "FACE_LEFT"
    FACE_RIGHT = "FACE_RIGHT"
    # explicit no-op; also the LLM validation-failure fallback (§4.4)
    WAIT = "WAIT"


@dataclass(frozen=True)
class InputTiming:
    hold_ms: int          # how long the key stays down
    post_delay_ms: int    # settle time after release (menu/text buffering)


HOTKEY_HOLD_MS = 80
HOTKEY_SETTLE_S = 0.5

# Central tunable table (§2.2). FireRed: a d-pad tap under ~100ms turns the
# player in place; walking one tile needs a ~250ms+ hold. Values tuned
# empirically during milestone M2. MOVE settle is 300ms because a 280ms hold
# can start a SECOND step (~266ms/tile) that always runs to completion —
# live session 10 captured the camera 13px mid-scroll at 120ms settle, which
# read as a fake scene change; 280+300ms outlasts a step begun at release.
ACTION_TIMING: dict[AgentAction, InputTiming] = {
    AgentAction.PRESS_A: InputTiming(80, 400),
    AgentAction.PRESS_B: InputTiming(80, 300),
    AgentAction.PRESS_START: InputTiming(80, 600),
    AgentAction.PRESS_SELECT: InputTiming(80, 300),
    AgentAction.MOVE_UP: InputTiming(280, 300),
    AgentAction.MOVE_DOWN: InputTiming(280, 300),
    AgentAction.MOVE_LEFT: InputTiming(280, 300),
    AgentAction.MOVE_RIGHT: InputTiming(280, 300),
    AgentAction.FACE_UP: InputTiming(60, 150),
    AgentAction.FACE_DOWN: InputTiming(60, 150),
    AgentAction.FACE_LEFT: InputTiming(60, 150),
    AgentAction.FACE_RIGHT: InputTiming(60, 150),
    AgentAction.WAIT: InputTiming(0, 500),
}

ACTION_BUTTON: dict[AgentAction, GBAButton | None] = {
    AgentAction.PRESS_A: GBAButton.A,
    AgentAction.PRESS_B: GBAButton.B,
    AgentAction.PRESS_START: GBAButton.START,
    AgentAction.PRESS_SELECT: GBAButton.SELECT,
    AgentAction.MOVE_UP: GBAButton.UP,
    AgentAction.MOVE_DOWN: GBAButton.DOWN,
    AgentAction.MOVE_LEFT: GBAButton.LEFT,
    AgentAction.MOVE_RIGHT: GBAButton.RIGHT,
    AgentAction.FACE_UP: GBAButton.UP,
    AgentAction.FACE_DOWN: GBAButton.DOWN,
    AgentAction.FACE_LEFT: GBAButton.LEFT,
    AgentAction.FACE_RIGHT: GBAButton.RIGHT,
    AgentAction.WAIT: None,
}


def keymap_from_names(names: dict[str, str]) -> dict[GBAButton, str]:
    """Convert config-layer name→key strings into a validated button keymap."""
    keymap: dict[GBAButton, str] = {}
    for button_name, key_name in names.items():
        try:
            button = GBAButton[button_name.upper()]
        except KeyError:
            raise KeymapError(
                f"keymap names unknown GBA button {button_name!r} "
                f"(valid: {', '.join(b.name for b in GBAButton)})"
            ) from None
        keymap[button] = key_name.lower()

    missing = [b.name for b in GBAButton if b not in keymap]
    if missing:
        raise KeymapError(f"keymap is missing buttons: {', '.join(missing)}")
    return keymap


class BaseInput(ABC):
    """Translate AgentActions into timed key events aimed at the emulator."""

    def __init__(self, settings: Settings, keymap: dict[GBAButton, str],
                 hotkeys: dict[str, str] | None = None):
        missing = [b.name for b in GBAButton if b not in keymap]
        if missing:
            raise KeymapError(f"keymap is missing buttons: {', '.join(missing)}")
        self.settings = settings
        self.keymap = keymap
        self.hotkeys = hotkeys or {}

    # ------------------------------------------------------------ abstract

    @abstractmethod
    def press(self, button: GBAButton, hold_ms: int) -> None:
        """Key-down, hold for hold_ms, key-up — via the platform backend."""

    @abstractmethod
    def focus_window(self) -> None:
        """Bring the emulator to the foreground. OS key events go to the
        focused window, so this runs before every action batch (§7)."""

    def press_key(self, key_name: str, hold_ms: int) -> None:
        """Press a raw keyboard key by name — emulator shortcuts, not GBA
        buttons. Backends override; the default refuses."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support raw key presses")

    def press_hotkey(self, name: str) -> None:
        """Press a configured [hotkeys] shortcut (savestate/loadstate)."""
        key = self.hotkeys.get(name)
        if not key:
            raise KeymapError(
                f"no hotkey {name!r} configured in config/keymap.toml [hotkeys]")
        self.focus_window()
        self.press_key(key, HOTKEY_HOLD_MS)
        time.sleep(HOTKEY_SETTLE_S)

    # ------------------------------------------------------------ concrete

    def execute(self, action: AgentAction, repeat: int = 1) -> None:
        if repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {repeat}")
        timing = ACTION_TIMING[action]
        button = ACTION_BUTTON[action]
        self.focus_window()
        for _ in range(repeat):
            if button is not None:
                self.press(button, timing.hold_ms)
            time.sleep(timing.post_delay_ms / 1000)
