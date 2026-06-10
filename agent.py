#!/usr/bin/env python3
"""Main orchestration loop (ARCHITECTURE.md §1, §8 note 4).

One logically sequential iteration: capture → preprocess → prompt assembly →
infer → validate/retry → act → settle. asyncio is used strictly for LLM
timeout and cancellation — at one action per 2-5s of local inference,
pipelining would only act on stale frames.

Every step appends a §4.5 flight-recorder record to runs/<ts>/trace.jsonl
with the raw viewport and annotated grid PNGs saved alongside, so any step
can be replayed by eye without re-running the model.
"""

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import Settings, load_settings
from core.capture import create_capture, detect_text_box, frame_change_ratio
from core.input import create_input
from core.llm import ChatResult, LLMClient, LLMConfig, chat_with_retry, fallback_response
from core.llm.parse import MAX_ATTEMPTS
from core.memory import Scratchpad
from core.prompt import build_prompt

OBSERVATION_NOTE_CHARS = 100  # observation excerpt kept in the step ring buffer

# M2 empirics (live-calibrated): turn-in-place ≈ 0.3% of viewport pixels,
# one-tile step with camera scroll ≈ 30-44%.
BLOCKED_RATIO = 0.015     # below this after a MOVE_*: the player did not move
TILE_STEP_RATIO = 0.15    # above this: at least one real tile was walked


def _excerpt(text: str, limit: int = OBSERVATION_NOTE_CHARS) -> str:
    """Single-line excerpt truncated at a word boundary, not mid-sentence."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


GAME_KNOWLEDGE_PATH = Path(__file__).resolve().parent / "config" / "game_knowledge.md"


def load_game_knowledge(path: str | Path = GAME_KNOWLEDGE_PATH) -> str | None:
    """Game-specific world/mechanics text for the system prompt (content,
    not code — edit config/game_knowledge.md, no module changes)."""
    path = Path(path)
    if not path.is_file():
        return None
    text = path.read_text().strip()
    return text or None


class Agent:
    """Wires capture, prompt, LLM, scratchpad, and input into the game loop."""

    def __init__(self, settings: Settings, capture, input_backend, client,
                 scratchpad: Scratchpad, run_dir: str | Path,
                 inference_timeout_s: float = 300.0,
                 game_knowledge: str | None = None):
        self.settings = settings
        self.capture = capture
        self.input = input_backend
        self.client = client
        self.scratchpad = scratchpad
        self.run_dir = Path(run_dir)
        self.inference_timeout_s = inference_timeout_s
        self.game_knowledge = game_knowledge
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._trace_path = self.run_dir / "trace.jsonl"
        self._last_viewport = None     # previous step's 240x160 frame
        self._last_summary = None      # previous step's executed actions
        self._last_box_open = False    # dialogue box state last step

    async def step(self, step_no: int) -> ChatResult:
        """Run one full §1 iteration and append its flight record."""
        # capture → preprocess (window re-queried every frame, §7 edge case 9)
        self.capture.find_window(self.settings.window_title)
        viewport = self.capture.crop_to_viewport(self.capture.capture_frame())
        grid = self.capture.preprocess_for_llm(viewport)

        raw_name = f"step_{step_no:04d}_raw.png"
        grid_name = f"step_{step_no:04d}_grid.png"
        viewport.save(self.run_dir / raw_name)
        grid.save(self.run_dir / grid_name)

        # proprioception: compare against the previous step's frame so the
        # model learns whether its last actions actually moved the world.
        # An open dialogue box overrides the pixel interpretation entirely —
        # a box covers ~26% of the frame and reads as a fake "tile step".
        box_open = detect_text_box(viewport)
        frame_change = None
        feedback = None
        if self._last_viewport is not None:
            frame_change = round(
                frame_change_ratio(self._last_viewport, viewport), 4
            )
        if box_open:
            feedback = (
                "A DIALOGUE/TEXT BOX IS OPEN at the bottom of the screen — "
                "movement is locked while it is up. PRESS_A advances it; "
                "PRESS_B speeds it up or declines. Ignore any pixel-change "
                "numbers this turn; they reflect the box, not walking."
            )
        elif frame_change is not None:
            if self._last_box_open:
                feedback = (
                    "The dialogue box closed. The screen change since last turn "
                    "reflects the box closing, not movement — re-assess the "
                    "frame fresh."
                )
            elif frame_change < BLOCKED_RATIO and "MOVE" in self._last_summary:
                feedback = (
                    f"Your previous actions ({self._last_summary}) changed only "
                    f"{frame_change:.1%} of the screen — you did NOT move; a wall, "
                    "furniture, or NPC is blocking that direction. Do NOT repeat "
                    "them; choose a different direction or interact instead."
                )
            else:
                feedback = (
                    f"Your previous actions ({self._last_summary}) changed "
                    f"{frame_change:.1%} of the screen"
                    + (" — you moved successfully."
                       if frame_change >= TILE_STEP_RATIO else ".")
                )

        # prompt → infer (asyncio purely for timeout/cancellation, §8 note 4)
        messages, images = build_prompt(
            grid, self.scratchpad.read(),
            feedback=feedback, game_knowledge=self.game_knowledge,
        )
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(
                    chat_with_retry, self.client, messages, images_b64=images
                ),
                timeout=self.inference_timeout_s,
            )
        except TimeoutError:
            result = ChatResult(
                fallback_response(), "", 0,
                [f"inference timed out after {self.inference_timeout_s:g}s"],
            )
        latency_ms = round((time.monotonic() - started) * 1000)

        # act: scratchpad first (a patch must survive even if input fails),
        # then dispatch each command — execute() holds keys per ACTION_TIMING
        # and sleeps the settle window itself
        self.scratchpad.update(result.response.scratchpad_update)
        for command in result.response.actions:
            self.input.execute(command.action, command.repeat)

        summary = ", ".join(
            f"{c.action.value} x{c.repeat}" for c in result.response.actions
        )
        observation = _excerpt(result.response.observation)
        self.scratchpad.record_step(
            f"step {step_no}: {summary}" + (f" — {observation}" if observation else "")
        )
        self._last_viewport = viewport
        self._last_summary = summary
        self._last_box_open = box_open

        record = {
            "step": step_no,
            "ts": datetime.now(timezone.utc)
                  .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "screenshot_raw": raw_name,
            "screenshot_grid": grid_name,
            "raw_response": result.raw_response,
            "parsed_action": {
                "actions": [c.model_dump(mode="json") for c in result.response.actions]
            },
            "retries": result.retries,
            "validation_errors": result.validation_errors,
            "latency_ms": latency_ms,
            "scratchpad_update": result.response.scratchpad_update,
            "frame_change_from_prev": frame_change,
            "text_box_open": box_open,
        }
        with self._trace_path.open("a") as trace:
            trace.write(json.dumps(record) + "\n")

        print(f"[step {step_no}] {summary} | retries={result.retries} "
              f"latency={latency_ms}ms | {observation or '(no observation)'}")
        return result

    async def run(self, max_steps: int | None = None) -> None:
        step_no = 0
        while max_steps is None or step_no < max_steps:
            step_no += 1
            await self.step(step_no)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Vision game agent: plays Pokémon FireRed on mGBA via a local VLM."
    )
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop after N iterations (default: run until Ctrl-C)")
    parser.add_argument("--goal", default=None,
                        help="seed/replace the scratchpad's Current Goal")
    parser.add_argument("--scratchpad", default="scratchpad.md",
                        help="path to the persistent scratchpad markdown file")
    parser.add_argument("--inference-timeout", type=float, default=None,
                        help="seconds before one inference (all retries) is "
                             "abandoned for a WAIT fallback")
    args = parser.parse_args(argv)

    settings = load_settings()
    config = LLMConfig.from_env()
    # all 3 retry attempts may each take a full HTTP timeout
    timeout = args.inference_timeout or config.timeout_s * MAX_ATTEMPTS + 15

    scratchpad = Scratchpad(args.scratchpad)
    if args.goal:
        scratchpad.set_goal(args.goal)

    run_dir = settings.runs_dir / f"agent_{datetime.now():%Y%m%d_%H%M%S}"
    agent = Agent(
        settings=settings,
        capture=create_capture(settings),
        input_backend=create_input(settings),
        client=LLMClient(config),
        scratchpad=scratchpad,
        run_dir=run_dir,
        inference_timeout_s=timeout,
        game_knowledge=load_game_knowledge(),
    )

    print(f"agent session → {run_dir}")
    print(f"model {config.model} @ {config.api_url} ({config.payload_format})")
    print(f"scratchpad: {scratchpad.path} | max steps: {args.max_steps or '∞'}\n")
    try:
        asyncio.run(agent.run(max_steps=args.max_steps))
    except KeyboardInterrupt:
        print("\nstopped by user")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
