#!/usr/bin/env python3
"""M2 — Input Injection verification (ARCHITECTURE.md §6).

Human-observed, zero AI: sends timed key events to a live mGBA window and
prints what SHOULD happen on screen, including the FireRed tap-vs-hold
distinction (100ms turns the player in place, 300ms walks one tile).

Usage:
    1. Launch mGBA with FireRed and get the player into the OVERWORLD
       (standing on a path — not the title screen, not a menu or dialog).
    2. .venv/bin/python scripts/verify_input.py
    3. Watch the character; compare against the printed expectations.

Timing-tuning mode (drives the ACTION_TIMING table directly):
    .venv/bin/python scripts/verify_input.py --action MOVE_RIGHT --repeat 3
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings
from core.input import AgentAction, GBAButton, InputError, create_input


def countdown(seconds: int, message: str) -> None:
    print(f"\n{message}")
    for remaining in range(seconds, 0, -1):
        print(f"  ... {remaining}")
        time.sleep(1)


def run_m2_sequence(inp) -> None:
    print("M2 input verification — watch the mGBA window.")
    print("Prerequisite: player standing in the overworld with a free tile to the right.")

    inp.focus_window()
    countdown(3, "Focusing mGBA; first event in:")

    print("\n[1/4] RIGHT held 100ms — EXPECT: character TURNS to face right, does NOT step")
    inp.press(GBAButton.RIGHT, 100)
    time.sleep(1.5)

    print("[2/4] RIGHT held 300ms — EXPECT: character walks EXACTLY ONE tile right")
    inp.press(GBAButton.RIGHT, 300)
    time.sleep(1.5)

    print("[3/4] execute(FACE_LEFT) — EXPECT: character turns to face left (timing table)")
    inp.execute(AgentAction.FACE_LEFT)
    time.sleep(1.0)

    print("[4/4] execute(MOVE_LEFT) — EXPECT: one tile step left, back to the start")
    inp.execute(AgentAction.MOVE_LEFT)

    print("\nhuman checklist:")
    print("  - step 1 turned the character without moving (tap-to-face)")
    print("  - step 2 moved exactly one tile (not zero, not two)")
    print("  - steps 3-4 mirrored that via the ACTION_TIMING table")
    print("  - if step 2 only turned: raise MOVE_* hold_ms in core/input/base.py")
    print("  - if step 1 stepped: lower FACE_* hold_ms")


def run_single_action(inp, action_name: str, repeat: int) -> None:
    action = AgentAction[action_name.upper()]
    print(f"executing {action.name} x{repeat} via ACTION_TIMING — watch the window")
    inp.focus_window()
    countdown(3, "First event in:")
    inp.execute(action, repeat=repeat)
    print("done")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action",
        help="send one AgentAction instead of the default M2 sequence "
        f"(one of: {', '.join(a.name for a in AgentAction)})",
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    settings = load_settings()
    inp = create_input(settings)

    if args.action:
        run_single_action(inp, args.action, args.repeat)
    else:
        run_m2_sequence(inp)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as exc:
        print(f"\nINPUT ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
