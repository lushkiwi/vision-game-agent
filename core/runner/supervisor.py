"""Watchdog supervision for unattended runs (spec §6).

Escalation order: per-step LLM failures back off exponentially and retry the
SAME step; emulator failures (window lost, input focus lost, frozen frames)
relaunch mGBA and reload the last save state; --max-wallclock is the only
hard stop. All mechanical — no AI decides recovery.
"""

import asyncio
import shlex
import subprocess
import time

from core.capture import WindowNotFoundError, frame_change_ratio
from core.input import AgentAction, InputError
from core.llm import LLMError

BACKOFF_INITIAL_S = 30.0
BACKOFF_MAX_S = 600.0
BOOT_WAIT_S = 14.0          # mGBA launch → ROM running (live-calibrated)

# spec §6 watchdog 3: 10 consecutive <0.1% diffs with no dialogue box open is
# a PRESUMED hang. It is only a presumption: a still room has no ambient
# animation, so an agent looping no-ops (FACE-in-place, fruitless A) produces
# pixel-identical frames too (session 13: two false relaunches). The START
# probe below settles which it is before anything drastic happens.
FROZEN_RATIO = 0.001
FROZEN_STEPS = 10
PROBE_ALIVE_RATIO = 0.01    # START opens the pause menu ≈ 20%+ of the frame

# A loaded in-game frame is textured (many distinct luma values); a title or
# boot screen is near-uniform. Used to confirm loadstate actually took.
INGAME_MIN_LUMA_SPREAD = 24
LOADSTATE_ATTEMPTS = 3


class EmulatorFrozenError(RuntimeError):
    """Consecutive unchanged frames with no dialogue box: presumed hang."""


class FrozenFrameWatchdog:
    """Frozen-frame detector (spec §6 watchdog 3), fed once per step.

    An open dialogue box or UI overlay means the game is waiting on input,
    not hung, so those frames never accumulate; a missing diff (first step,
    post-relaunch) resets too. The streak clears after raising so the
    post-relaunch session counts from zero.
    """

    def __init__(self, threshold: float = FROZEN_RATIO,
                 limit: int = FROZEN_STEPS):
        self.threshold = threshold
        self.limit = limit
        self.streak = 0

    def observe(self, frame_change: float | None, *,
                box_open: bool = False, ui_open: bool = False) -> None:
        if (box_open or ui_open or frame_change is None
                or frame_change >= self.threshold):
            self.streak = 0
            return
        self.streak += 1
        if self.streak >= self.limit:
            self.streak = 0
            raise EmulatorFrozenError(
                f"{self.limit} consecutive frames changed "
                f"<{self.threshold:.1%} with no dialogue box open"
            )


def emulator_alive_probe(agent) -> bool:
    """Distinguish a hung emulator from an idle game: press START — a live
    game opens the pause menu (a large visible change); press START again to
    close it. Runs only when the frozen-frame watchdog has already fired, so
    no dialogue box is open and START is safe."""
    capture, inp = agent.capture, agent.input
    capture.find_window(agent.settings.window_title)
    before = capture.crop_to_viewport(capture.capture_frame())
    inp.execute(AgentAction.PRESS_START)
    capture.find_window(agent.settings.window_title)
    after = capture.crop_to_viewport(capture.capture_frame())
    inp.execute(AgentAction.PRESS_START)
    return frame_change_ratio(before, after) >= PROBE_ALIVE_RATIO


def _ingame_frame(viewport) -> bool:
    """A loaded overworld frame is textured; a title/boot screen is flat."""
    extrema = viewport.convert("L").getextrema()
    return (extrema[1] - extrema[0]) >= INGAME_MIN_LUMA_SPREAD


def load_state_verified(capture, input_backend, settings, *,
                        attempts: int = LOADSTATE_ATTEMPTS) -> bool:
    """Press loadstate until the frame is a real in-game scene, not the
    title/boot screen a fresh relaunch lands on (session 17: a silent
    loadstate failure strands the agent capturing the title for the run).
    Returns True once an in-game frame appears, False if every attempt fails."""
    for _ in range(attempts):
        input_backend.press_hotkey("loadstate")
        capture.find_window(settings.window_title)
        if _ingame_frame(capture.crop_to_viewport(capture.capture_frame())):
            return True
    return False


def relaunch_emulator(settings, input_backend, *,
                      boot_wait_s: float = BOOT_WAIT_S, capture=None) -> None:
    """Spawn mGBA with the configured ROM and reload save-state slot 1.
    When a capture backend is supplied, loadstate is frame-verified so an
    unattended relaunch can't silently strand on the title screen."""
    if not settings.rom_path:
        raise RuntimeError(
            "AGENT_ROM_PATH is not set — cannot relaunch mGBA unattended")
    cmd = [*shlex.split(settings.emulator_cmd), settings.rom_path]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(boot_wait_s)
    if capture is not None:
        if not load_state_verified(capture, input_backend, settings):
            print("[supervisor] WARNING: loadstate did not reach an in-game "
                  "frame after relaunch")
    else:
        input_backend.press_hotkey("loadstate")


async def supervised_run(agent, settings, *, max_steps: int | None = None,
                         start_step: int = 0, initial_trigger=None,
                         max_wallclock_s: float | None = None,
                         backoff_initial_s: float = BACKOFF_INITIAL_S,
                         backoff_max_s: float = BACKOFF_MAX_S,
                         boot_wait_s: float = BOOT_WAIT_S) -> int:
    """Run the agent loop with recovery. Returns the last completed step."""
    deadline = (None if max_wallclock_s is None
                else time.monotonic() + max_wallclock_s)
    if agent.planner is not None and agent.lifecycle is not None:
        if initial_trigger is not None:
            await agent.plan_now(initial_trigger, step_no=start_step)
        elif not agent.scratchpad.current_goal():
            from core.goals import PlanTrigger
            await agent.plan_now(PlanTrigger.COLD_OPEN)

    step_no, done, backoff = start_step, 0, backoff_initial_s
    while max_steps is None or done < max_steps:
        if deadline is not None and time.monotonic() >= deadline:
            print(f"[supervisor] max wallclock reached at step {step_no}")
            break
        try:
            await agent.step(step_no + 1)
        except LLMError as exc:
            print(f"[supervisor] LLM failure: {exc} — backing off {backoff:g}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, backoff_max_s)
            continue
        except (WindowNotFoundError, InputError, EmulatorFrozenError) as exc:
            if isinstance(exc, EmulatorFrozenError):
                try:
                    alive = await asyncio.to_thread(emulator_alive_probe, agent)
                except Exception as probe_exc:
                    print(f"[supervisor] liveness probe failed: {probe_exc}")
                    alive = False
                if alive:
                    print("[supervisor] false hang — the game answered the "
                          "START probe; continuing without relaunch")
                    continue
            print(f"[supervisor] emulator failure: {exc} — relaunching mGBA")
            try:
                await asyncio.to_thread(
                    relaunch_emulator, settings, agent.input,
                    boot_wait_s=boot_wait_s, capture=agent.capture,
                )
            except RuntimeError:
                raise   # no ROM path configured — permanently broken, fail fast
            except Exception as relaunch_exc:
                print(f"[supervisor] relaunch failed: {relaunch_exc} — "
                      f"backing off {backoff:g}s")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, backoff_max_s)
            continue
        backoff = backoff_initial_s
        step_no += 1
        done += 1
    return step_no
