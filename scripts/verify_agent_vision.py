#!/usr/bin/env python3
"""Phase 3 — Ultimate Vision Smoke Test (ARCHITECTURE.md §1, §4, §6 spirit).

One single LIVE agent iteration, end to end, every layer real:
grab a frame from the running mGBA window → crop to the 240x160 viewport →
upscale + grid overlay → ship to the oMLX server (raw_b64) → parse/validate
the JSON reply (with corrective retries) → execute the chosen actions
through the OS input backend → capture again and report the pixel diff.

Usage:
    1. Launch mGBA with FireRed; have the player in the OVERWORLD.
    2. Ensure the oMLX server is running with a valid LLM_API_KEY in .env.
    3. .venv/bin/python scripts/verify_agent_vision.py [--goal "..."]

Exit codes: 0 = clean valid step · 1 = model never produced valid JSON
(WAIT fallback) · 2 = environment failure (capture/input/LLM).
"""

import argparse
import asyncio
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent import Agent, load_game_knowledge
from config import load_settings
from core.capture import CaptureError, create_capture, frame_change_ratio
from core.input import InputError, create_input
from core.llm import LLMClient, LLMConfig, LLMError
from core.llm.parse import MAX_ATTEMPTS
from core.memory import Scratchpad

DEFAULT_GOAL = ("Explore your surroundings. Take one or two safe steps or "
                "interact with something interesting nearby.")
ANIMATION_SETTLE_S = 0.5


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--goal", default=DEFAULT_GOAL,
                        help="Current Goal seeded into the fresh scratchpad")
    args = parser.parse_args()

    settings = load_settings()
    config = LLMConfig.from_env()
    run_dir = settings.runs_dir / f"verify_agent_vision_{datetime.now():%Y%m%d_%H%M%S}"

    scratchpad = Scratchpad(run_dir / "scratchpad.md")
    scratchpad.set_goal(args.goal)
    capture = create_capture(settings)
    agent = Agent(
        settings=settings,
        capture=capture,
        input_backend=create_input(settings),
        client=LLMClient(config),
        scratchpad=scratchpad,
        run_dir=run_dir,
        inference_timeout_s=config.timeout_s * MAX_ATTEMPTS + 15,
        game_knowledge=load_game_knowledge(),
    )

    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} — {detail}")

    print(f"vision smoke test → {run_dir}")
    print(f"model {config.model} @ {config.api_url} ({config.payload_format})")
    print(f"goal: {args.goal}\n")

    result = asyncio.run(agent.step(1))

    print(f"\n  observation: {result.response.observation}")
    print(f"  reasoning:   {result.response.reasoning}")
    print(f"  scratchpad:  {result.response.scratchpad_update!r}")
    if result.validation_errors:
        for error in result.validation_errors:
            print(f"  retry: {error.splitlines()[0]}")
    print()

    is_fallback = result.response.reasoning == "validation fallback"
    check(
        f"model produced valid JSON within {MAX_ATTEMPTS} attempts",
        not is_fallback,
        f"{result.retries} retries needed" if not is_fallback
        else "all attempts exhausted — WAIT fallback executed",
    )
    check(
        "actions executed through the input backend",
        True,
        ", ".join(f"{c.action.value} x{c.repeat}" for c in result.response.actions),
    )

    # closed-loop evidence: did the world visibly react?
    time.sleep(ANIMATION_SETTLE_S)
    capture.find_window(settings.window_title)
    after = capture.crop_to_viewport(capture.capture_frame())
    after.save(run_dir / "after_actions.png")
    before = (run_dir / "step_0001_raw.png")
    from PIL import Image
    ratio = frame_change_ratio(Image.open(before), after)
    moved = any(c.action.name.startswith(("MOVE", "PRESS")) for c in result.response.actions)
    check(
        "post-action frame diff (informational)",
        True,
        f"{ratio:.1%} of viewport pixels changed"
        + (" — visible world reaction" if ratio > 0.01 else
           " — little visible change" + ("" if not moved else " (blocked path?)")),
    )

    failed = [name for name, ok, _ in results if not ok]
    print(f"\nvision smoke test: {len(results) - len(failed)}/{len(results)} checks passed")
    print(f"artifacts: {run_dir}/trace.jsonl + step PNGs + after_actions.png")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CaptureError, InputError, LLMError) as exc:
        print(f"\nVISION SMOKE TEST ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
