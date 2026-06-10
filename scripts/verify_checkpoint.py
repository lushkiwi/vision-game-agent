#!/usr/bin/env python3
"""LIVE save-state hotkey round-trip (spec §8) — no AI.

Prereqs: mGBA running FireRed, player in the overworld, and mGBA shortcuts
rebound to match config/keymap.toml [hotkeys]:
    Settings → Keyboard shortcuts → Save state 1 → 8, Load state 1 → 7

Sequence: capture A → savestate → walk 2 tiles → capture B (must differ)
→ loadstate → capture C (must match A). Proves both hotkeys are bound.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_settings                              # noqa: E402
from core.capture import create_capture, frame_change_ratio   # noqa: E402
from core.input import AgentAction, create_input              # noqa: E402


def grab(capture, settings):
    capture.find_window(settings.window_title)
    return capture.crop_to_viewport(capture.capture_frame())


def main() -> int:
    settings = load_settings()
    capture = create_capture(settings)
    inp = create_input(settings)

    frame_a = grab(capture, settings)
    inp.press_hotkey("savestate")
    inp.execute(AgentAction.MOVE_RIGHT, repeat=2)
    time.sleep(0.5)
    frame_b = grab(capture, settings)
    moved = frame_change_ratio(frame_a, frame_b)
    print(f"after walking: {moved:.1%} changed (expect >15%)")

    inp.press_hotkey("loadstate")
    time.sleep(1.0)
    frame_c = grab(capture, settings)
    restored = frame_change_ratio(frame_a, frame_c)
    print(f"after loadstate: {restored:.1%} differs from start (expect <5%)")

    ok = moved > 0.15 and restored < 0.05
    print("PASS" if ok else "FAIL — check the mGBA shortcut bindings")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
