"""Unit tests for the unattended-run chassis (spec §5-§6) — fakes only."""

import json

import pytest

from core.runner import CheckpointManager, restore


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
