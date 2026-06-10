#!/usr/bin/env python3
"""LIVE planner smoke (spec §8): one real planning call, every layer real.

Prereqs: mGBA running with FireRed visible, oMLX serving on :8000, .env
configured. The scratchpad is a fresh temp pad with NO goal — this is the
cold-open test: does Gemma, from pretraining alone, produce a sane first
goal (e.g. some phrasing of "leave the room / start the adventure")?
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import load_game_knowledge                       # noqa: E402
from config import load_settings                            # noqa: E402
from core.capture import create_capture                     # noqa: E402
from core.goals import GoalLifecycle, Planner, PlanTrigger  # noqa: E402
from core.llm import LLMClient, LLMConfig                   # noqa: E402
from core.memory import Scratchpad                          # noqa: E402


def main() -> int:
    settings = load_settings()
    client = LLMClient(LLMConfig.from_env())
    capture = create_capture(settings)
    capture.find_window(settings.window_title)
    grid = capture.preprocess_for_llm(
        capture.crop_to_viewport(capture.capture_frame()))

    with tempfile.TemporaryDirectory() as td:
        pad = Scratchpad(Path(td) / "pad.md")
        planner = Planner(client, pad, game_knowledge=load_game_knowledge())
        context = GoalLifecycle().trigger_context(PlanTrigger.COLD_OPEN)
        print(f"consulting planner (cold open): {context!r}\n")
        outcome = planner.plan(grid, context, completed=False, step_no=0)
        print(f"retries:    {outcome.chat.retries}")
        print(f"errors:     {outcome.chat.validation_errors}")
        print(f"next goal:  {outcome.goal!r}")
        print(f"budget:     {outcome.budget}")
        print(f"\nscratchpad after planning:\n{pad.read()}")
    return 0 if outcome.goal else 1


if __name__ == "__main__":
    raise SystemExit(main())
