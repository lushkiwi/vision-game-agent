#!/usr/bin/env python3
"""M3 — Closed-Loop Round Trip verification (ARCHITECTURE.md §6).

Proves capture + input + timing cooperate with zero AI:
capture a frame → execute MOVE_RIGHT through the input manager (which holds
the key per ACTION_TIMING and waits its post_delay_ms settle window) →
capture again → assert the pixel diff. Then MOVE_LEFT restores the player
and the net change is asserted back to near-zero.

Thresholds are empirical, measured live during M2 on this machine:
a turn-in-place changes ~0.3% of viewport pixels, a one-tile step with
camera scroll changes ~44%. MOVE must clear 15% — comfortably above any
sprite-only change, comfortably below a real step.

Usage:
    1. Launch mGBA with FireRed; get the player into the OVERWORLD with a
       free tile to their RIGHT (not the title screen, no menus open).
    2. .venv/bin/python scripts/verify_roundtrip.py
"""

import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import load_settings
from core.capture import CaptureError, create_capture, frame_change_ratio
from core.input import AgentAction, InputError, create_input

MOVE_MIN_RATIO = 0.15      # a one-tile step must change >15% of the viewport
RETURN_MAX_RATIO = 0.05    # after stepping back, net change must be <5%
ANIMATION_SETTLE_S = 0.5   # walk animation tail beyond execute()'s post-delay


def main() -> int:
    settings = load_settings()
    out_dir = settings.runs_dir / f"verify_roundtrip_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = create_capture(settings)
    inp = create_input(settings)
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    def snap(name: str):
        capture.find_window(settings.window_title)
        viewport = capture.crop_to_viewport(capture.capture_frame())
        viewport.save(out_dir / f"{name}.png")
        return viewport

    print(f"M3 closed-loop round trip → {out_dir}")
    print("prerequisite: player in the overworld, free tile to the right\n")

    before = snap("1_before")

    inp.execute(AgentAction.MOVE_RIGHT)
    time.sleep(ANIMATION_SETTLE_S)
    after_step = snap("2_after_move_right")

    step_ratio = frame_change_ratio(before, after_step)
    check(
        f"MOVE_RIGHT changed >{MOVE_MIN_RATIO:.0%} of viewport",
        step_ratio > MOVE_MIN_RATIO,
        f"{step_ratio:.1%} of pixels changed",
    )

    inp.execute(AgentAction.MOVE_LEFT)
    time.sleep(ANIMATION_SETTLE_S)
    after_return = snap("3_after_move_left")

    return_ratio = frame_change_ratio(after_step, after_return)
    check(
        f"MOVE_LEFT changed >{MOVE_MIN_RATIO:.0%} of viewport",
        return_ratio > MOVE_MIN_RATIO,
        f"{return_ratio:.1%} of pixels changed",
    )

    net_ratio = frame_change_ratio(before, after_return)
    check(
        f"net change after round trip <{RETURN_MAX_RATIO:.0%} (back at start)",
        net_ratio < RETURN_MAX_RATIO,
        f"{net_ratio:.1%} of pixels differ from the original frame",
    )

    failed = [name for name, ok, _ in results if not ok]
    print(f"\nround trip: {len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("note: a FAIL on the first check usually means the player is not "
              "in the overworld, a menu is open, or the right tile is blocked")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CaptureError, InputError) as exc:
        print(f"\nROUND-TRIP ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
