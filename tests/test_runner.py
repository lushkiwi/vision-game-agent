"""Unit tests for the unattended-run chassis (spec §5-§6) — fakes only."""

import asyncio
import json

import pytest

from core.llm import LLMError
from core.runner import CheckpointManager, EmulatorFrozenError, relaunch_emulator, restore, supervised_run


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


class ScriptedAgent:
    """Stands in for Agent: .step() plays a scripted list of effects."""

    def __init__(self, script):
        self.script = list(script)     # items: "ok" or an Exception instance
        self.steps_run = []
        self.planner = None
        self.lifecycle = None
        self.scratchpad = None
        self.input = HotkeyInput()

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
