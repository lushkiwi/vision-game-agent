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
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from config import Settings, load_settings
from core.capture import (VOID_FADE_MAX_CELLS, create_capture, detect_text_box,
                          detect_ui_overlay, detect_void_cells, estimate_scroll,
                          frame_change_ratio)
from core.goals import GoalLifecycle, Planner, PlanTrigger
from core.runner import CheckpointManager, FrozenFrameWatchdog, restore, supervised_run
from core.input import AgentAction, InputError, create_input
from core.llm import ChatResult, LLMClient, LLMConfig, chat_with_retry, fallback_response
from core.llm.parse import MAX_ATTEMPTS
from core.memory import Scratchpad, WorldTracker
from core.prompt import build_prompt

OBSERVATION_NOTE_CHARS = 100  # observation excerpt kept in the step ring buffer

# Movement feedback is scroll-based (core/capture/scroll.py): the alignment
# search reports exact tile displacement; frame_change_ratio remains only as
# the frozen-frame watchdog's signal and a trace field.

_MOVE_DELTAS = {
    AgentAction.MOVE_RIGHT: (1, 0), AgentAction.MOVE_LEFT: (-1, 0),
    AgentAction.MOVE_UP: (0, -1), AgentAction.MOVE_DOWN: (0, 1),
}

# any directional action leaves the player facing that way
_FACING_DELTAS = {
    **_MOVE_DELTAS,
    AgentAction.FACE_RIGHT: (1, 0), AgentAction.FACE_LEFT: (-1, 0),
    AgentAction.FACE_UP: (0, -1), AgentAction.FACE_DOWN: (0, 1),
}


def _single_move_direction(actions) -> tuple[int, int] | None:
    """The one direction a batch's MOVEs walk, or None when its MOVEs
    disagree or there are none. FACE/PRESS contribute zero displacement, so
    they don't disqualify wall inference — session 12 proved FACE+MOVE+PRESS
    is the model's dominant batch shape (23 blocked right-attempts marked
    zero walls when mixed batches were excluded)."""
    deltas = {_MOVE_DELTAS[c.action] for c in actions if c.action in _MOVE_DELTAS}
    return deltas.pop() if len(deltas) == 1 else None


def _displacement_text(scroll) -> str:
    parts = []
    if scroll.dx_tiles:
        n = abs(scroll.dx_tiles)
        parts.append(f"{n} tile{'s' if n > 1 else ''} "
                     f"{'RIGHT' if scroll.dx_tiles > 0 else 'LEFT'}")
    if scroll.dy_tiles:
        n = abs(scroll.dy_tiles)
        parts.append(f"{n} tile{'s' if n > 1 else ''} "
                     f"{'DOWN' if scroll.dy_tiles > 0 else 'UP'}")
    return " and ".join(parts)

SCREEN_CHECK_LINE = (
    "SCREEN CHECK: no dialogue box and no menu is open on this screen. "
    "If you believe you see a menu or dialogue, it is NOT real — trust "
    "this check."
)

# Session 18: with the assertion only emitted in the ABSENT direction, a
# detector false positive silently removed the guardrail and the model
# hallucinated a pause menu onto clean overworld frames for 4.2 hours.
# SCREEN CHECK is ground truth in both directions.
UI_OPEN_CHECK_LINE = (
    "SCREEN CHECK: a menu or UI panel IS open on this screen — movement is "
    "locked while it is up. Navigate it with the d-pad; PRESS_A selects, "
    "PRESS_B backs out of a submenu, and PRESS_START or the EXIT entry "
    "closes the pause menu."
)

# Session 15: 100 steps "outdoors on a grassy path" while standing in the
# bedroom, with 60+ void cells on screen the whole time. A void border IS
# indoors, by construction — assert the scene axis the model hallucinates on.
INDOOR_VOID_MIN_CELLS = 6
INDOOR_CHECK_LINE = (
    "SCENE CHECK: you are INDOORS in a room — out-of-bounds black void is "
    "visible at the screen edges. This is NOT an outdoor area: any "
    "grass-colored or path-colored tiles here are rugs and wooden flooring, "
    "and any 'building' you think you see is furniture or a stairwell."
)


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


def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def build_session_header(settings: Settings, config, game_knowledge: str | None,
                         *, resumed: bool = False) -> dict:
    """Run-attribution record (§4.5 extension): everything that must be known
    to compare two sessions — model + sampling, capture geometry, prompt and
    knowledge hashes, timing-table hash. Written as trace.jsonl line 1."""
    from core.input.base import ACTION_TIMING
    from core.prompt.builder import SYSTEM_PROMPT
    from core.prompt.planner import PLANNER_SYSTEM_PROMPT

    timing = json.dumps(
        {a.value: [t.hold_ms, t.post_delay_ms] for a, t in ACTION_TIMING.items()},
        sort_keys=True,
    )
    return {
        "model": config.model,
        "api_url": config.api_url,
        "payload_format": str(config.payload_format),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "upscale_factor": settings.upscale_factor,
        "map_memory": settings.map_memory,
        "system_prompt_sha256": _sha12(SYSTEM_PROMPT),
        "planner_prompt_sha256": _sha12(PLANNER_SYSTEM_PROMPT),
        "game_knowledge_sha256": _sha12(game_knowledge or ""),
        "action_timing_sha256": _sha12(timing),
        "resumed": resumed,
    }


class Agent:
    """Wires capture, prompt, LLM, scratchpad, and input into the game loop."""

    def __init__(self, settings: Settings, capture, input_backend, client,
                 scratchpad: Scratchpad, run_dir: str | Path,
                 inference_timeout_s: float = 300.0,
                 game_knowledge: str | None = None,
                 planner: Planner | None = None,
                 lifecycle: GoalLifecycle | None = None,
                 checkpoints: CheckpointManager | None = None,
                 session_header: dict | None = None):
        self.settings = settings
        self.capture = capture
        self.input = input_backend
        self.client = client
        self.scratchpad = scratchpad
        self.run_dir = Path(run_dir)
        self.inference_timeout_s = inference_timeout_s
        self.game_knowledge = game_knowledge
        self.planner = planner
        self.lifecycle = lifecycle
        self.checkpoints = checkpoints
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._trace_path = self.run_dir / "trace.jsonl"
        self._last_viewport = None     # previous step's 240x160 frame
        self._last_summary = None      # previous step's executed actions
        self._last_actions = []        # previous step's ActionCommands
        self._last_box_open = False    # dialogue box state last step
        self._facing = None            # direction of the last MOVE/FACE executed
        self._transition_pending = False  # one unmatched frame seen, awaiting a 2nd
        self._last_was_fade = False    # previous frame was a warp/battle fade
        self.world = WorldTracker()    # dead-reckoned per-room map
        self._frozen = FrozenFrameWatchdog()   # §6 watchdog 3
        if session_header is not None:
            self._write_trace(
                {"type": "session", "ts": self._now_iso(), **session_header}
            )

    @staticmethod
    def _now_iso() -> str:
        return (datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds").replace("+00:00", "Z"))

    def _write_trace(self, record: dict) -> None:
        with self._trace_path.open("a") as trace:
            trace.write(json.dumps(record) + "\n")

    async def step(self, step_no: int) -> ChatResult:
        """Run one full §1 iteration and append its flight record."""
        # capture → preprocess (window re-queried every frame, §7 edge case 9)
        self.capture.find_window(self.settings.window_title)
        viewport = self.capture.crop_to_viewport(self.capture.capture_frame())
        grid = self.capture.preprocess_for_llm(viewport)

        # NOTE: when the supervisor retries a step after a failure, this
        # step number is re-recorded — PNGs are overwritten and trace.jsonl
        # gets a second record with the same step (dedupe by (step, ts)).
        raw_name = f"step_{step_no:04d}_raw.png"
        grid_name = f"step_{step_no:04d}_grid.png"
        viewport.save(self.run_dir / raw_name)
        grid.save(self.run_dir / grid_name)

        # proprioception: compare against the previous step's frame so the
        # model learns whether its last actions actually moved the world.
        # An open dialogue box or UI overlay overrides the pixel interpretation —
        # a box covers ~26% of the frame and reads as a fake "tile step";
        # a static menu is the game waiting for input, not an emulator hang.
        box_open = detect_text_box(viewport)
        ui_open = detect_ui_overlay(viewport)
        frame_change = None
        feedback = None
        if self._last_viewport is not None:
            frame_change = round(
                frame_change_ratio(self._last_viewport, viewport), 4
            )
        self._frozen.observe(frame_change, box_open=box_open, ui_open=ui_open)

        # Out-of-bounds void on this frame: feeds the indoor assertion, the
        # map pre-marking, and the fade gate. A mostly-black frame is a warp/
        # battle fade caught mid-transition — bridged, not interpreted: no
        # scroll comparison (session 15: a fade double-counted one warp as
        # two room changes), no wall marking, and _last_viewport is kept so
        # the next real frame is compared against the pre-fade one.
        void_cells = set()
        if not box_open and not ui_open:
            void_cells = detect_void_cells(viewport)
        fade_frame = len(void_cells) > VOID_FADE_MAX_CELLS

        # tile-accurate proprioception: align prev/current viewports. Skipped
        # when any UI was up on either frame — boxes corrupt the alignment and
        # movement is locked under them anyway.
        #
        # A single unmatched frame is only SUSPECTED, not confirmed: a big
        # diagonal walk in an NPC-busy room can hit ~47% residual and read as
        # a false scene change (session 17). A real warp is corroborated — by
        # a preceding fade, or by a second consecutive unmatched frame — so we
        # hold the anchor and decide next step.
        scroll = None
        room_changed = False
        suspected = False
        if (self._last_viewport is not None and not box_open and not ui_open
                and not self._last_box_open and not fade_frame):
            scroll = estimate_scroll(self._last_viewport, viewport)
            if not scroll.matched:
                if self._transition_pending or self._last_was_fade:
                    self.world.enter_new_room(viewport)
                    room_changed = True
                    self._transition_pending = False
                else:
                    suspected = True
                    self._transition_pending = True
            else:
                self._transition_pending = False
                self._apply_movement(scroll)
            if self.lifecycle is not None and not suspected:
                # a room transition counts as movement; the streak is about
                # going nowhere, not about staying in one room
                self.lifecycle.note_movement(
                    attempted=any(c.action in _MOVE_DELTAS
                                  for c in self._last_actions),
                    moved=room_changed or bool(scroll.dx_tiles or scroll.dy_tiles),
                )
        elif box_open or ui_open:
            # A UI frame makes a pending suspicion unverifiable — and stale
            # pending flags confirm on unrelated mismatches (session 19 step
            # 17: busy-scene mismatch → menu opened → menu-closed frame
            # "confirmed" a fake room). A real warp re-suspects on clean
            # frames and still confirms by the two-frame rule.
            self._transition_pending = False

        # Room fingerprinting: the session-start room has no entry frame, so
        # the first clean frame seeds it (rooms entered later are
        # fingerprinted inside enter_new_room). No-op once seeded.
        if not box_open and not ui_open and not fade_frame:
            self.world.seed_fingerprint(viewport)

        # Void pre-marking (mechanical, not prompt — the prompt rule about
        # black areas exists and the model ignores it): out-of-bounds tiles
        # become MAP MEMORY walls before the agent ever bumps them.
        if void_cells and not fade_frame:
            self.world.mark_screen_walls(void_cells)

        # Examined-object bookkeeping: a box that JUST opened after a PRESS_A
        # was an examination of the faced tile. Re-opening one is the same
        # text again — assert it (session 14: 67 presses on one console; every
        # press opened REAL text, so no other assertion could fire).
        re_examined = False
        if (box_open and not self._last_box_open and self._facing is not None
                and any(c.action is AgentAction.PRESS_A
                        for c in self._last_actions)):
            re_examined = self.world.mark_examined(*self._facing)
            if self.lifecycle is not None:
                self.lifecycle.note_interaction(repeated=re_examined)

        if box_open:
            feedback = (
                "A DIALOGUE/TEXT BOX IS OPEN at the bottom of the screen — "
                "movement is locked while it is up. PRESS_A advances it; "
                "PRESS_B speeds it up or declines. Ignore any pixel-change "
                "numbers this turn; they reflect the box, not walking."
            )
            if re_examined:
                feedback += (
                    " NOTE: this is the SAME object or person you ALREADY "
                    "examined on this exact spot — its text just repeats. "
                    "Close it, then LEAVE; examining it again will never "
                    "progress your goal."
                )
        elif ui_open:
            feedback = (
                "Ignore any pixel-change numbers this turn; they reflect "
                "the menu, not walking."
            )
        elif frame_change is not None and self._last_box_open:
            feedback = (
                "The dialogue box closed. The screen change since last turn "
                "reflects the box closing, not movement — re-assess the "
                "frame fresh."
            )
        elif room_changed and self.world.last_entry_was_revisit:
            feedback = (
                "THE SCENE CHANGED COMPLETELY since your last actions — you "
                f"re-entered a room you already know (room "
                f"{self.world.room_no}). The map memory for this room was "
                "RESTORED: its walls, walked tiles, and examined objects "
                "are still valid."
            )
        elif room_changed:
            feedback = (
                "THE SCENE CHANGED COMPLETELY since your last actions — you "
                "entered a new area (a warp, doorway, battle, or cutscene). "
                "Your map memory was reset; re-orient from this frame."
            )
        elif scroll is not None:
            walked = abs(scroll.dx_tiles) + abs(scroll.dy_tiles)
            if walked:
                feedback = (
                    f"Your previous actions ({self._last_summary}) moved you "
                    f"{_displacement_text(scroll)}."
                )
            elif self._last_summary and "MOVE" in self._last_summary:
                feedback = (
                    f"Your previous actions ({self._last_summary}) did NOT "
                    "move you — a wall, furniture, or NPC is blocking that "
                    "direction. Do NOT repeat them; choose a different "
                    "direction or interact instead."
                )

        # Interaction truth (the SCREEN CHECK pattern, applied to A-presses):
        # a PRESS_A that opened nothing is mechanically provable — without
        # this assertion a hallucinated NPC survives indefinitely (session
        # 12: 23 fruitless A-presses at an empty wall).
        if (scroll is not None and scroll.matched and self._last_actions
                and any(c.action is AgentAction.PRESS_A
                        for c in self._last_actions)):
            no_effect = (
                "Your last PRESS_A opened NO dialogue — there is no person, "
                "sign, or object to interact with where you are facing. If "
                "you believed an NPC or item was there, it is NOT real; do "
                "not press A there again."
            )
            feedback = f"{feedback} {no_effect}" if feedback else no_effect

        # Fruitless-A streak (session 19: 70+ A-presses at an empty plaza
        # tile, the model hallucinating a dialogue every step — the no_effect
        # assertion above was in the prompt each turn and ignored each turn;
        # this feeds the mechanical trigger that cannot be ignored).
        if self.lifecycle is not None:
            if box_open:
                self.lifecycle.note_fruitless_a(fruitless=False)
            elif scroll is not None and scroll.matched:
                self.lifecycle.note_fruitless_a(fruitless=(
                    scroll.dx_tiles == 0 and scroll.dy_tiles == 0
                    and any(c.action is AgentAction.PRESS_A
                            for c in self._last_actions)))

        if room_changed:
            revisit = self.world.last_entry_was_revisit
            self.scratchpad.append_milestone(
                f"step {step_no}: returned to a known area "
                f"(room {self.world.room_no})" if revisit else
                f"step {step_no}: entered a new area (room {self.world.room_no})")
            self._write_trace({
                "type": "world_event", "event": "room_change",
                "room_no": self.world.room_no, "revisit": revisit,
                "step": step_no, "ts": self._now_iso(),
            })

        # Perception-anchoring: when neither box nor UI is open, assert absence
        # to override the model's imagination. Rendered outside the MOVEMENT
        # FEEDBACK header so it appears even on the first step (no prev frame).
        screen_check = None
        if not (box_open or ui_open):
            screen_check = SCREEN_CHECK_LINE
            if len(void_cells) >= INDOOR_VOID_MIN_CELLS:
                screen_check += "\n" + INDOOR_CHECK_LINE
        elif ui_open and not box_open:
            screen_check = UI_OPEN_CHECK_LINE

        # prompt → infer (asyncio purely for timeout/cancellation, §8 note 4)
        messages, images = build_prompt(
            grid, self.scratchpad.read(),
            feedback=feedback, game_knowledge=self.game_knowledge,
            screen_check=screen_check,
            map_memory=(self.world.render_screen_map()
                        if self.settings.map_memory else None),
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
        dropped = self.scratchpad.update(result.response.scratchpad_update)
        for command in result.response.actions:
            self.input.execute(command.action, command.repeat)

        # Menu-toggle proprioception (session 18: 1,434 START presses): a
        # step whose actions are ONLY START/B with no dialogue open feeds
        # the menu-loop streak; anything else resets it.
        if self.lifecycle is not None:
            self.lifecycle.note_menu_action(toggle_only=(
                not box_open and bool(result.response.actions)
                and all(c.action in (AgentAction.PRESS_START,
                                     AgentAction.PRESS_B)
                        for c in result.response.actions)))

        summary = ", ".join(
            f"{c.action.value} x{c.repeat}" for c in result.response.actions
        )
        observation = _excerpt(result.response.observation)
        self.scratchpad.record_step(
            f"step {step_no}: {summary}" + (f" — {observation}" if observation else "")
        )
        # keep the anchor across a fade or a suspected (held) transition so the
        # next real frame is compared to the pre-event frame, not the ambiguous
        # one; UI/box frames never become anchors either (session 19: a menu
        # frame as anchor made the menu-closed frame read as a scene change)
        if not fade_frame and not suspected and not box_open and not ui_open:
            self._last_viewport = viewport
        self._last_was_fade = fade_frame
        self._last_summary = summary
        self._last_actions = result.response.actions
        self._last_box_open = box_open
        for command in result.response.actions:
            if command.action in _FACING_DELTAS:
                self._facing = _FACING_DELTAS[command.action]

        record = {
            "type": "step",
            "step": step_no,
            "ts": self._now_iso(),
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
            "scroll": None if scroll is None else {
                "dx_tiles": scroll.dx_tiles, "dy_tiles": scroll.dy_tiles,
                "residual": scroll.residual, "matched": scroll.matched,
            },
            "room_no": self.world.room_no,
            "text_box_open": box_open,
            "ui_overlay_open": ui_open,
            "goal_status": result.response.goal_status,
            "dropped_patch_sections": dropped,
        }
        self._write_trace(record)

        print(f"[step {step_no}] {summary} | retries={result.retries} "
              f"latency={latency_ms}ms | {observation or '(no observation)'}")

        if self.planner is not None:
            self.planner.note_observation(observation)
        trigger = None
        if self.lifecycle is not None and self.planner is not None:
            trigger = self.lifecycle.after_step(result.response.goal_status)
            if trigger is None and room_changed:
                trigger = self.lifecycle.note_world_event()
            if trigger is not None:
                if (trigger is not PlanTrigger.GOAL_COMPLETE
                        and self.checkpoints is not None
                        and self.lifecycle.escalation_due()):
                    trigger = PlanTrigger.STALL_ESCALATION
                    self._stall_rollback(step_no)
                await self._run_planner(trigger, grid, step_no)
        if self.checkpoints is not None:
            # a planner timeout leaves the trigger set — checkpointing on it is
            # harmless (state saved either way); milestone just means "force now"
            self.checkpoints.maybe_checkpoint(
                step_no, milestone=trigger is PlanTrigger.GOAL_COMPLETE)

        return result

    def _apply_movement(self, scroll) -> None:
        """Fold a matched scroll estimate into the world map: advance the
        dead-reckoned position, and infer a wall when a single-direction MOVE
        batch came up short (the actions said N tiles, the pixels said
        fewer)."""
        if scroll.dx_tiles or scroll.dy_tiles:
            self.world.advance(scroll.dx_tiles, scroll.dy_tiles)
        direction = _single_move_direction(self._last_actions)
        if direction is None:
            return
        expected = sum(c.repeat for c in self._last_actions
                       if c.action in _MOVE_DELTAS)
        walked = abs(scroll.dx_tiles) + abs(scroll.dy_tiles)
        along_axis = (scroll.dx_tiles * direction[0] >= 0
                      and scroll.dy_tiles * direction[1] >= 0)
        if walked < expected and along_axis:
            self.world.mark_wall(*direction)

    def _stall_rollback(self, step_no: int) -> None:
        """Mechanical escape hatch (session 18: 170 consecutive same-goal
        budget failures, 65 saved checkpoints, zero restores). When the same
        goal keeps failing, the agent's belief about the world is wrong in a
        way more consulting cannot fix — reload the last emulator save state
        and let the planner re-orient from pixels. The scratchpad is NOT
        restored: the memory of what was tried is the valuable part."""
        try:
            self.input.press_hotkey("loadstate")
        except (InputError, NotImplementedError) as exc:
            # same policy as a failed checkpoint press: log and carry on —
            # the STALL_ESCALATION consult still happens
            print(f"[escalation] loadstate failed at step {step_no}: {exc}")
        self.scratchpad.append_milestone(
            f"step {step_no}: goal stalled repeatedly — rolled back to the "
            "last checkpoint save state")
        self._write_trace({
            "type": "world_event", "event": "stall_rollback",
            "room_no": self.world.room_no, "step": step_no,
            "ts": self._now_iso(),
        })
        self.lifecycle.note_escalated()

    async def _run_planner(self, trigger: PlanTrigger, frame, step_no: int) -> None:
        """One planning event: consult, apply, journal, trace (spec §2.1)."""
        context = self.lifecycle.trigger_context(trigger)
        started = time.monotonic()
        record = {"type": "planner", "step": step_no, "ts": self._now_iso(),
                  "trigger": trigger.value}
        try:
            outcome = await asyncio.wait_for(
                asyncio.to_thread(
                    self.planner.plan, frame, context,
                    completed=trigger is PlanTrigger.GOAL_COMPLETE,
                    step_no=step_no,
                ),
                timeout=self.inference_timeout_s,
            )
        except TimeoutError:
            # keep the goal; reset the step count so the trigger doesn't
            # re-fire every step, but keep the failure tally (same goal)
            self.lifecycle.begin_goal(self.lifecycle.budget, same_goal=True)
            record.update({
                "goal": self.scratchpad.current_goal(), "goal_changed": False,
                "budget": self.lifecycle.budget, "milestone_note": None,
                "raw_response": "", "retries": 0,
                "validation_errors":
                    [f"planner inference timed out after {self.inference_timeout_s:g}s"],
                "latency_ms": round((time.monotonic() - started) * 1000),
            })
            self._write_trace(record)
            print(f"[planner @ step {step_no}] TIMEOUT — goal kept")
            return
        self.lifecycle.begin_goal(outcome.budget,
                                  same_goal=not outcome.goal_changed)
        record.update({
            "goal": outcome.goal, "goal_changed": outcome.goal_changed,
            "budget": outcome.budget, "milestone_note": outcome.milestone_note,
            "raw_response": outcome.chat.raw_response,
            "retries": outcome.chat.retries,
            "validation_errors": outcome.chat.validation_errors,
            "latency_ms": round((time.monotonic() - started) * 1000),
        })
        self._write_trace(record)
        print(f"[planner @ step {step_no}] {trigger.value} → "
              f"goal: {outcome.goal!r} (budget {outcome.budget})")

    async def plan_now(self, trigger: PlanTrigger, step_no: int = 0) -> None:
        """Planning outside the step cycle: cold open and session resume. Requires the agent to be constructed with planner AND lifecycle."""
        self.capture.find_window(self.settings.window_title)
        viewport = self.capture.crop_to_viewport(self.capture.capture_frame())
        grid = self.capture.preprocess_for_llm(viewport)
        await self._run_planner(trigger, grid, step_no)

    async def run(self, max_steps: int | None = None, start_step: int = 0) -> None:
        if (self.planner is not None and self.lifecycle is not None
                and not self.scratchpad.current_goal()):
            await self.plan_now(PlanTrigger.COLD_OPEN)
        step_no, done = start_step, 0
        while max_steps is None or done < max_steps:
            step_no += 1
            done += 1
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
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="resume a previous session from its latest "
                             "checkpoint (loads save state + scratchpad)")
    parser.add_argument("--max-wallclock", type=float, default=None,
                        metavar="HOURS", help="hard stop after this many hours")
    args = parser.parse_args(argv)

    settings = load_settings()
    config = LLMConfig.from_env()
    # all 3 retry attempts may each take a full HTTP timeout
    timeout = args.inference_timeout or config.timeout_s * MAX_ATTEMPTS + 15

    capture = create_capture(settings)
    input_backend = create_input(settings)
    client = LLMClient(config)
    game_knowledge = load_game_knowledge()

    start_step = 0
    initial_trigger = None
    if args.resume:
        run_dir = Path(args.resume)
        try:
            start_step = restore(run_dir, args.scratchpad, input_backend)
        except FileNotFoundError as exc:
            print(f"cannot resume: {exc}")
            return 1
        initial_trigger = PlanTrigger.SESSION_RESUME
        print(f"resumed from checkpoint at step {start_step}")
    else:
        run_dir = settings.runs_dir / f"agent_{datetime.now():%Y%m%d_%H%M%S}"

    scratchpad = Scratchpad(args.scratchpad)
    # --goal beats a --resume'd goal on purpose: an explicit flag is an override
    if args.goal:
        scratchpad.set_goal(args.goal)

    agent = Agent(
        settings=settings,
        capture=capture,
        input_backend=input_backend,
        client=client,
        scratchpad=scratchpad,
        run_dir=run_dir,
        inference_timeout_s=timeout,
        game_knowledge=game_knowledge,
        planner=Planner(client, scratchpad, game_knowledge=game_knowledge),
        lifecycle=GoalLifecycle(),
        checkpoints=CheckpointManager(run_dir, args.scratchpad, input_backend,
                                      every=settings.checkpoint_every,
                                      savestate_path=settings.savestate_path or None),
        session_header=build_session_header(
            settings, config, game_knowledge, resumed=bool(args.resume)),
    )

    print(f"agent session → {run_dir}")
    print(f"model {config.model} @ {config.api_url} ({config.payload_format})")
    print(f"scratchpad: {scratchpad.path} | max steps: {args.max_steps or '∞'} "
          f"| wallclock: {args.max_wallclock or '∞'}h\n")
    try:
        asyncio.run(supervised_run(
            agent, settings, max_steps=args.max_steps, start_step=start_step,
            initial_trigger=initial_trigger,
            max_wallclock_s=(args.max_wallclock * 3600
                             if args.max_wallclock else None),
        ))
    except KeyboardInterrupt:
        print("\nstopped by user")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
