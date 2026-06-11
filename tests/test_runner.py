"""Unit tests for the unattended-run chassis (spec §5-§6) — fakes only."""

import asyncio
import json

import pytest

from core.llm import LLMError
from core.runner import (
    CheckpointManager,
    EmulatorFrozenError,
    FrozenFrameWatchdog,
    relaunch_emulator,
    restore,
    supervised_run,
)


class HotkeyInput:
    def __init__(self):
        self.hotkeys_pressed = []

    def press_hotkey(self, name):
        self.hotkeys_pressed.append(name)


def make_manager(tmp_path, every=50):
    pad = tmp_path / "pad.md"
    pad.write_text("# Agent Scratchpad\n## Milestones\n- step 8: left the bedroom\n")
    inp = HotkeyInput()
    mgr = CheckpointManager(tmp_path / "run", pad, inp, every=every)
    return mgr, pad, inp


class TestCheckpoint:
    def test_checkpoint_saves_state_and_scratchpad(self, tmp_path):
        mgr, pad, inp = make_manager(tmp_path)
        mgr.checkpoint(50)
        assert inp.hotkeys_pressed == ["savestate"]
        manifest = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
        assert manifest[-1]["step"] == 50
        copy = tmp_path / "run" / manifest[-1]["scratchpad"]
        assert copy.read_text() == pad.read_text()

    def test_maybe_checkpoint_respects_interval(self, tmp_path):
        mgr, _, inp = make_manager(tmp_path, every=50)
        assert mgr.maybe_checkpoint(10) is False
        assert mgr.maybe_checkpoint(50) is True
        assert mgr.maybe_checkpoint(60) is False     # only 10 since last
        assert mgr.maybe_checkpoint(100) is True
        assert inp.hotkeys_pressed == ["savestate", "savestate"]

    def test_milestone_forces_checkpoint(self, tmp_path):
        mgr, _, _ = make_manager(tmp_path, every=50)
        assert mgr.maybe_checkpoint(3, milestone=True) is True

    def test_manifest_accumulates(self, tmp_path):
        mgr, _, _ = make_manager(tmp_path)
        mgr.checkpoint(50)
        mgr.checkpoint(100)
        manifest = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
        assert [m["step"] for m in manifest] == [50, 100]

    def test_input_failure_skips_checkpoint_without_crashing(self, tmp_path):
        from core.input import InputError

        class FailingInput:
            def press_hotkey(self, name):
                raise InputError("no window")

        pad = tmp_path / "pad.md"
        pad.write_text("# Agent Scratchpad\n")
        mgr = CheckpointManager(tmp_path / "run", pad, FailingInput(), every=50)
        assert mgr.maybe_checkpoint(50) is False
        assert not (tmp_path / "run" / "checkpoint.json").exists()
        # interval not consumed: a later attempt still fires
        assert mgr._last_step == 0


class TouchingInput:
    """press_hotkey actually writes the savestate file, like a healthy mGBA."""

    def __init__(self, state_path):
        self.state_path = state_path
        self.pressed = []

    def press_hotkey(self, name):
        self.pressed.append(name)
        existing = (self.state_path.read_bytes()
                    if self.state_path.exists() else b"")
        self.state_path.write_bytes(existing + b"x")


class DeafInput:
    """press_hotkey silently does nothing — a lost window / dead hotkey."""

    def press_hotkey(self, name):
        pass


class TestSavestateVerification:
    def test_checkpoint_verified_when_savestate_written(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        state = tmp_path / "rom.ss1"
        manager = CheckpointManager(tmp_path / "run", pad,
                                    TouchingInput(state), every=1,
                                    savestate_path=state)
        assert manager.checkpoint(5) is True
        assert (tmp_path / "run" / "checkpoint.json").is_file()

    def test_checkpoint_skipped_when_savestate_stale(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        state = tmp_path / "rom.ss1"
        state.write_bytes(b"old")
        manager = CheckpointManager(tmp_path / "run", pad, DeafInput(), every=1,
                                    savestate_path=state, verify_timeout_s=0.05)
        assert manager.checkpoint(5) is False
        assert not (tmp_path / "run" / "checkpoint.json").is_file()

    def test_skipped_verification_retries_and_recovers(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        state = tmp_path / "rom.ss1"
        state.write_bytes(b"old")
        manager = CheckpointManager(tmp_path / "run", pad, DeafInput(), every=1,
                                    savestate_path=state, verify_timeout_s=0.05)
        assert manager.checkpoint(5) is False
        manager.input = TouchingInput(state)
        assert manager.checkpoint(6) is True

    def test_no_savestate_path_keeps_legacy_behavior(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        manager = CheckpointManager(tmp_path / "run", pad,
                                    TouchingInput(tmp_path / "unused.ss1"),
                                    every=1)
        assert manager.checkpoint(5) is True


class TestRestore:
    def test_restore_loads_state_and_scratchpad(self, tmp_path):
        mgr, pad, _ = make_manager(tmp_path)
        mgr.checkpoint(50)
        pad.write_text("corrupted later state")

        inp = HotkeyInput()
        step = restore(tmp_path / "run", pad, inp)
        assert step == 50
        assert inp.hotkeys_pressed == ["loadstate"]
        assert "left the bedroom" in pad.read_text()

    def test_restore_without_checkpoints_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            restore(tmp_path / "empty", tmp_path / "pad.md", HotkeyInput())

    def test_restore_with_empty_manifest_raises(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        (run_dir / "checkpoint.json").write_text("[]")
        with pytest.raises(FileNotFoundError):
            restore(run_dir, tmp_path / "pad.md", HotkeyInput())


class TestFrozenFrameWatchdog:
    """Watchdog 3: <0.1% frame change for 10 consecutive steps = presumed hang."""

    def test_raises_after_limit_consecutive_frozen_frames(self):
        dog = FrozenFrameWatchdog(threshold=0.001, limit=10)
        for _ in range(9):
            dog.observe(0.0)
        with pytest.raises(EmulatorFrozenError) as exc_info:
            dog.observe(0.0)
        assert "10" in str(exc_info.value)

    def test_live_frame_resets_streak(self):
        dog = FrozenFrameWatchdog(limit=3)
        dog.observe(0.0)
        dog.observe(0.0)
        dog.observe(0.30)        # one real change: the game is alive
        dog.observe(0.0)
        dog.observe(0.0)         # streak back to 2 — must not raise
        with pytest.raises(EmulatorFrozenError):
            dog.observe(0.0)

    def test_change_at_threshold_counts_as_alive(self):
        dog = FrozenFrameWatchdog(threshold=0.001, limit=2)
        dog.observe(0.001)
        dog.observe(0.001)       # >= threshold is alive, strictly-below is frozen
        assert dog.streak == 0

    def test_dialogue_box_frames_never_accumulate(self):
        # identical frames WITH a box open = the game waiting on input
        dog = FrozenFrameWatchdog(limit=2)
        for _ in range(5):
            dog.observe(0.0, box_open=True)
        assert dog.streak == 0

    def test_ui_overlay_frames_never_accumulate(self):
        dog = FrozenFrameWatchdog(limit=2)
        for _ in range(5):
            dog.observe(0.0, ui_open=True)
        assert dog.streak == 0

    def test_no_previous_frame_resets(self):
        dog = FrozenFrameWatchdog(limit=3)
        dog.observe(0.0)
        dog.observe(None)        # first step / post-relaunch: nothing to diff
        dog.observe(0.0)
        assert dog.streak == 1

    def test_streak_resets_after_raising(self):
        dog = FrozenFrameWatchdog(limit=2)
        dog.observe(0.0)
        with pytest.raises(EmulatorFrozenError):
            dog.observe(0.0)
        dog.observe(0.0)         # after the relaunch, counting starts fresh
        assert dog.streak == 1

    def test_defaults_match_spec(self):
        dog = FrozenFrameWatchdog()
        assert dog.threshold == 0.001
        assert dog.limit == 10


class _StaticCapture:
    """Returns one constant frame — enough for the liveness probe (which then
    sees no change and reports the game unresponsive) and for arg-eval of the
    capture-verified relaunch path."""

    def find_window(self, title_pattern="mGBA"):
        pass

    def capture_frame(self):
        return None

    def crop_to_viewport(self, frame):
        from PIL import Image
        return Image.new("RGB", (240, 160), (80, 120, 80))


class _ProbeInput(HotkeyInput):
    def execute(self, action, repeat=1):
        self.hotkeys_pressed.append(("execute", str(action)))


class ScriptedAgent:
    """Stands in for Agent: .step() plays a scripted list of effects."""

    def __init__(self, script):
        from config import Settings
        self.script = list(script)     # items: "ok" or an Exception instance
        self.steps_run = []
        self.planner = None
        self.lifecycle = None
        self.scratchpad = None
        self.input = _ProbeInput()
        self.capture = _StaticCapture()
        self.settings = Settings()

    async def step(self, step_no):
        effect = self.script.pop(0) if self.script else "ok"
        if isinstance(effect, Exception):
            raise effect
        self.steps_run.append(step_no)


class TestSupervisedRun:
    def test_steps_numbered_from_start(self, tmp_path):
        agent = ScriptedAgent(["ok", "ok"])
        last = asyncio.run(supervised_run(agent, None, max_steps=2, start_step=50))
        assert agent.steps_run == [51, 52]
        assert last == 52

    def test_llm_error_backs_off_and_retries_same_step(self):
        agent = ScriptedAgent([LLMError("server down"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1,
                                   backoff_initial_s=0.0))
        assert agent.steps_run == [1]

    def test_emulator_failure_relaunches(self, monkeypatch, tmp_path):
        import core.runner.supervisor as sup
        relaunches = []
        monkeypatch.setattr(sup, "relaunch_emulator",
                            lambda settings, inp, **kw: relaunches.append(1))
        agent = ScriptedAgent([EmulatorFrozenError("hung"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1))
        assert relaunches == [1]
        assert agent.steps_run == [1]

    def test_wallclock_stops_run(self):
        agent = ScriptedAgent(["ok"] * 100)
        asyncio.run(supervised_run(agent, None, max_steps=100, max_wallclock_s=0.0))
        assert agent.steps_run == []

    def test_missing_rom_path_fails_fast(self):
        # a permanently-broken config must not loop forever
        from config import Settings
        agent = ScriptedAgent([EmulatorFrozenError("hung"), "ok"])
        with pytest.raises(RuntimeError):
            asyncio.run(supervised_run(agent, Settings(), max_steps=1))

    def test_transient_relaunch_failure_backs_off_and_retries(self, monkeypatch):
        import core.runner.supervisor as sup
        attempts = []

        def flaky_relaunch(settings, inp, **kw):
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("emulator binary busy")

        monkeypatch.setattr(sup, "relaunch_emulator", flaky_relaunch)
        agent = ScriptedAgent(
            [EmulatorFrozenError("hung"), EmulatorFrozenError("hung"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1,
                                   backoff_initial_s=0.0))
        assert len(attempts) == 2
        assert agent.steps_run == [1]


class ProbeCapture:
    """Probe-time capture: plays a scripted sequence of viewports."""

    def __init__(self, frames):
        self.frames = list(frames)
        self.calls = 0

    def find_window(self, title_pattern="mGBA"):
        pass

    def capture_frame(self):
        return None

    def crop_to_viewport(self, frame):
        self.calls += 1
        return self.frames[min(self.calls, len(self.frames)) - 1]


class ProbeInput(HotkeyInput):
    def __init__(self):
        super().__init__()
        self.executed = []

    def execute(self, action, repeat=1):
        self.executed.append(action)


class TestFalseHangProbe:
    """Session 13: a no-op agent in a still room produces pixel-identical
    frames — indistinguishable from a hang without poking the game."""

    @staticmethod
    def make_probe_agent(frames, script):
        from config import Settings
        agent = ScriptedAgent(script)
        agent.settings = Settings()
        agent.capture = ProbeCapture(frames)
        agent.input = ProbeInput()
        return agent

    def test_responsive_game_skips_relaunch(self, monkeypatch):
        import core.runner.supervisor as sup
        from core.input import AgentAction
        from PIL import Image
        relaunches = []
        monkeypatch.setattr(sup, "relaunch_emulator",
                            lambda *a, **kw: relaunches.append(1))
        still = Image.new("RGB", (240, 160), (80, 120, 80))
        menu = still.copy()
        menu.paste(Image.new("RGB", (120, 100), (248, 248, 248)), (60, 30))
        agent = self.make_probe_agent(
            [still, menu], [EmulatorFrozenError("static"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1))
        assert relaunches == []
        assert agent.steps_run == [1]
        # START to open the pause menu, START again to close it
        assert agent.input.executed == [AgentAction.PRESS_START,
                                        AgentAction.PRESS_START]

    def test_unresponsive_game_still_relaunches(self, monkeypatch):
        import core.runner.supervisor as sup
        from PIL import Image
        relaunches = []
        monkeypatch.setattr(sup, "relaunch_emulator",
                            lambda *a, **kw: relaunches.append(1))
        still = Image.new("RGB", (240, 160), (80, 120, 80))
        agent = self.make_probe_agent(
            [still, still], [EmulatorFrozenError("static"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1))
        assert relaunches == [1]
        assert agent.steps_run == [1]


class TestVerifiedLoadstate:
    """Overnight crash-recovery: a relaunched mGBA boots to the TITLE screen,
    so loadstate must actually jump into the game — a silent failure strands
    the agent capturing the title screen for the rest of the run."""

    def _imports(self):
        import core.runner.supervisor as sup
        from core.input import AgentAction
        return sup, AgentAction

    def test_loadstate_retries_until_frame_is_in_game(self, monkeypatch):
        from PIL import Image
        sup, _ = self._imports()
        title = Image.new("RGB", (240, 160), (0, 0, 0))      # title/boot: near-uniform
        ingame = Image.new("RGB", (240, 160), (20, 20, 20))  # textured overworld
        ingame.paste(Image.new("RGB", (40, 40), (240, 240, 240)), (100, 60))
        frames = [title, ingame]                              # loads on the 2nd press

        class Cap:
            def __init__(self): self.i = -1
            def find_window(self, t="mGBA"): pass
            def capture_frame(self): return None
            def crop_to_viewport(self, f):
                self.i += 1
                return frames[min(self.i, len(frames) - 1)]

        class Inp:
            def __init__(self): self.loads = 0
            def press_hotkey(self, name): self.loads += 1

        cap, inp = Cap(), Inp()
        ok = sup.load_state_verified(cap, inp, _Settings(), attempts=3)
        assert ok is True
        assert inp.loads == 2

    def test_loadstate_gives_up_after_attempts(self, monkeypatch):
        from PIL import Image
        sup, _ = self._imports()
        title = Image.new("RGB", (240, 160), (0, 0, 0))

        class Cap:
            def find_window(self, t="mGBA"): pass
            def capture_frame(self): return None
            def crop_to_viewport(self, f): return title

        class Inp:
            def __init__(self): self.loads = 0
            def press_hotkey(self, name): self.loads += 1

        inp = Inp()
        ok = sup.load_state_verified(Cap(), inp, _Settings(), attempts=3)
        assert ok is False
        assert inp.loads == 3


class _Settings:
    window_title = "mGBA"


class TestExponentialBackoff:
    """§6 backoff simulator: 30s doubling to a 600s ceiling — sleeps recorded,
    never slept."""

    @staticmethod
    def run_recording_sleeps(agent, monkeypatch, **kwargs):
        import core.runner.supervisor as sup
        delays = []

        async def fake_sleep(seconds):
            delays.append(seconds)

        monkeypatch.setattr(sup.asyncio, "sleep", fake_sleep)
        asyncio.run(supervised_run(agent, None, **kwargs))
        return delays

    def test_llm_failures_double_to_ceiling(self, monkeypatch):
        agent = ScriptedAgent([LLMError("down")] * 7 + ["ok"])
        delays = self.run_recording_sleeps(agent, monkeypatch, max_steps=1)
        assert delays == [30.0, 60.0, 120.0, 240.0, 480.0, 600.0, 600.0]
        assert agent.steps_run == [1]

    def test_successful_step_resets_backoff(self, monkeypatch):
        agent = ScriptedAgent([LLMError("a"), "ok", LLMError("b"), "ok"])
        delays = self.run_recording_sleeps(agent, monkeypatch, max_steps=2)
        assert delays == [30.0, 30.0]
        assert agent.steps_run == [1, 2]

    def test_relaunch_failures_climb_the_same_ladder(self, monkeypatch):
        import core.runner.supervisor as sup

        def always_failing_relaunch(settings, inp, **kw):
            raise OSError("emulator binary busy")

        monkeypatch.setattr(sup, "relaunch_emulator", always_failing_relaunch)
        agent = ScriptedAgent([EmulatorFrozenError("hung")] * 3 + ["ok"])
        delays = self.run_recording_sleeps(agent, monkeypatch, max_steps=1)
        assert delays == [30.0, 60.0, 120.0]
        assert agent.steps_run == [1]

    def test_successful_relaunch_retries_without_sleeping(self, monkeypatch):
        import core.runner.supervisor as sup
        monkeypatch.setattr(sup, "relaunch_emulator",
                            lambda settings, inp, **kw: None)
        agent = ScriptedAgent([EmulatorFrozenError("hung"), "ok"])
        delays = self.run_recording_sleeps(agent, monkeypatch, max_steps=1)
        assert delays == []
        assert agent.steps_run == [1]


class TestCheckpointSerializationLoop:
    """The manifest is the resume contract: append-only, atomic, latest wins."""

    def test_manifest_written_atomically_no_tmp_left(self, tmp_path):
        mgr, _, _ = make_manager(tmp_path)
        mgr.checkpoint(50)
        leftovers = list((tmp_path / "run").rglob("*.tmp"))
        assert leftovers == []
        json.loads((tmp_path / "run" / "checkpoint.json").read_text())

    def test_manifest_survives_manager_restart(self, tmp_path):
        mgr, pad, _ = make_manager(tmp_path)
        mgr.checkpoint(50)
        # a crashed session restarts with a fresh manager on the same run dir
        mgr2 = CheckpointManager(tmp_path / "run", pad, HotkeyInput(), every=50)
        mgr2.checkpoint(100)
        manifest = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
        assert [m["step"] for m in manifest] == [50, 100]

    def test_each_snapshot_preserves_content_at_checkpoint_time(self, tmp_path):
        mgr, pad, _ = make_manager(tmp_path)
        mgr.checkpoint(50)
        pad.write_text("# Agent Scratchpad\n## Milestones\n- step 90: got the Pokédex\n")
        mgr.checkpoint(100)
        run = tmp_path / "run" / "checkpoints"
        assert "left the bedroom" in (run / "step_0050_scratchpad.md").read_text()
        assert "got the Pokédex" in (run / "step_0100_scratchpad.md").read_text()

    def test_restore_picks_latest_of_many(self, tmp_path):
        mgr, pad, _ = make_manager(tmp_path)
        for step in (50, 100, 150):
            mgr.checkpoint(step)
        assert restore(tmp_path / "run", pad, HotkeyInput()) == 150

    def test_snapshot_filenames_zero_padded(self, tmp_path):
        mgr, _, _ = make_manager(tmp_path)
        mgr.checkpoint(7)
        assert (tmp_path / "run" / "checkpoints" / "step_0007_scratchpad.md").is_file()

    def test_interval_counts_from_last_milestone(self, tmp_path):
        mgr, _, _ = make_manager(tmp_path, every=50)
        assert mgr.maybe_checkpoint(3, milestone=True) is True
        assert mgr.maybe_checkpoint(50) is False     # only 47 since the milestone
        assert mgr.maybe_checkpoint(53) is True

    def test_skipped_checkpoint_retries_and_recovers(self, tmp_path):
        from core.input import InputError

        class FlakyInput:
            def __init__(self):
                self.failures_left = 1
                self.hotkeys_pressed = []

            def press_hotkey(self, name):
                if self.failures_left:
                    self.failures_left -= 1
                    raise InputError("window lost")
                self.hotkeys_pressed.append(name)

        pad = tmp_path / "pad.md"
        pad.write_text("# Agent Scratchpad\n")
        inp = FlakyInput()
        mgr = CheckpointManager(tmp_path / "run", pad, inp, every=50)
        assert mgr.maybe_checkpoint(50) is False     # hotkey failed, skipped
        assert mgr.maybe_checkpoint(55) is True      # interval not consumed
        manifest = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
        assert [m["step"] for m in manifest] == [55]
        assert inp.hotkeys_pressed == ["savestate"]


class TestRelaunch:
    def test_relaunch_spawns_and_loads_state(self, monkeypatch):
        import core.runner.supervisor as sup
        from config import Settings
        spawned = []
        monkeypatch.setattr(sup.subprocess, "Popen",
                            lambda cmd, **kw: spawned.append(cmd))
        settings = Settings(rom_path="/tmp/firered.gba")
        inp = HotkeyInput()
        relaunch_emulator(settings, inp, boot_wait_s=0.0)
        assert spawned[0][-1] == "/tmp/firered.gba"
        assert inp.hotkeys_pressed == ["loadstate"]

    def test_relaunch_without_rom_path_raises(self):
        from config import Settings
        with pytest.raises(RuntimeError):
            relaunch_emulator(Settings(), HotkeyInput(), boot_wait_s=0.0)
