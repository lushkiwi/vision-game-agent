"""Input backend factory (ARCHITECTURE.md §3.1).

Imports are lazy and live inside create_input so each platform only ever
imports its own backend's dependencies. The keymap is loaded from
config/keymap.toml here — backends receive it pre-validated.
"""

import sys

from config import Settings, load_hotkeys, load_keymap, load_settings

from .base import (
    ACTION_BUTTON,
    ACTION_TIMING,
    AgentAction,
    BaseInput,
    GBAButton,
    InputError,
    InputPermissionError,
    InputTiming,
    KeymapError,
    UnsupportedPlatformError,
    keymap_from_names,
)

__all__ = [
    "ACTION_BUTTON", "ACTION_TIMING", "AgentAction", "BaseInput",
    "GBAButton", "InputError", "InputPermissionError", "InputTiming",
    "KeymapError", "UnsupportedPlatformError", "create_input",
    "keymap_from_names",
]


def create_input(settings: Settings | None = None) -> BaseInput:
    settings = settings or load_settings()
    keymap = keymap_from_names(load_keymap())
    hotkeys = load_hotkeys()
    if sys.platform == "darwin":
        from .macos import QuartzInput
        return QuartzInput(settings, keymap, hotkeys)
    if sys.platform == "win32":
        raise UnsupportedPlatformError(
            "Windows SendInput/scancode backend is planned but not yet "
            "implemented (ARCHITECTURE.md §3.2 — M2 ships macOS only)"
        )
    if sys.platform.startswith("linux"):
        raise UnsupportedPlatformError(
            "Linux XTEST backend is planned but not yet implemented "
            "(ARCHITECTURE.md §3.2 — M2 ships macOS only)"
        )
    raise UnsupportedPlatformError(f"no input backend for {sys.platform!r}")
