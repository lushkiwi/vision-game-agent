"""Unit tests for the scratchpad state manager (core/memory/) — §5.

The scratchpad is a persistent markdown file with fixed sections: current
goal, sub-goal stack, notes, and a ring buffer of recent steps. read() is
injected verbatim into the prompt; update() applies the model's
scratchpad_update patch (§4.2: None = no change).
"""

from core.memory import Scratchpad


def make(tmp_path, **kwargs):
    return Scratchpad(tmp_path / "pad.md", **kwargs)


class TestSkeleton:
    def test_fresh_pad_has_all_sections(self, tmp_path):
        text = make(tmp_path).read()
        assert "# Agent Scratchpad" in text
        for header in ("## Current Goal", "## Sub-goal Stack",
                       "## Notes", "## Recent Steps"):
            assert header in text

    def test_file_created_on_disk(self, tmp_path):
        make(tmp_path)
        assert (tmp_path / "pad.md").is_file()


class TestUpdate:
    def test_none_patch_is_noop(self, tmp_path):
        pad = make(tmp_path)
        before = pad.read()
        pad.update(None)
        assert pad.read() == before

    def test_blank_patch_is_noop(self, tmp_path):
        pad = make(tmp_path)
        before = pad.read()
        pad.update("   \n ")
        assert pad.read() == before

    def test_bare_patch_appends_note(self, tmp_path):
        pad = make(tmp_path)
        pad.update("Entered Viridian Forest")
        assert "- Entered Viridian Forest" in pad.read()

    def test_sectioned_patch_replaces_goal(self, tmp_path):
        pad = make(tmp_path)
        pad.update("## Current Goal\nLeave the bedroom")
        assert "Leave the bedroom" in pad.read()

    def test_goal_replacement_overwrites_previous(self, tmp_path):
        pad = make(tmp_path)
        pad.update("## Current Goal\nOld goal text")
        pad.update("## Current Goal\nNew goal text")
        text = pad.read()
        assert "New goal text" in text
        assert "Old goal text" not in text

    def test_multi_section_patch(self, tmp_path):
        pad = make(tmp_path)
        pad.update(
            "## Current Goal\nReach Viridian City\n"
            "## Sub-goal Stack\n- exit the house\n- head north"
        )
        text = pad.read()
        assert "Reach Viridian City" in text
        assert "- exit the house" in text
        assert "- head north" in text

    def test_notes_ring_buffer_caps(self, tmp_path):
        pad = make(tmp_path, max_notes=3)
        for i in range(5):
            pad.update(f"note number {i}")
        text = pad.read()
        assert "note number 0" not in text
        assert "note number 1" not in text
        for i in (2, 3, 4):
            assert f"note number {i}" in text


class TestRecordStep:
    def test_steps_appended_in_order(self, tmp_path):
        pad = make(tmp_path)
        pad.record_step("step 1: MOVE_RIGHT x2")
        pad.record_step("step 2: PRESS_A x1")
        text = pad.read()
        assert text.index("step 1") < text.index("step 2")

    def test_ring_buffer_drops_oldest(self, tmp_path):
        pad = make(tmp_path, max_steps=3)
        for i in range(1, 6):
            pad.record_step(f"step {i}: WAIT x1")
        text = pad.read()
        assert "step 1:" not in text
        assert "step 2:" not in text
        for i in (3, 4, 5):
            assert f"step {i}:" in text


class TestPersistence:
    def test_reload_roundtrip(self, tmp_path):
        pad = make(tmp_path)
        pad.update("## Current Goal\nFind Professor Oak")
        pad.update("the door is at J3")
        pad.record_step("step 1: MOVE_RIGHT x2")

        reloaded = Scratchpad(tmp_path / "pad.md").read()
        assert "Find Professor Oak" in reloaded
        assert "- the door is at J3" in reloaded
        assert "step 1: MOVE_RIGHT x2" in reloaded

    def test_reload_respects_ring_buffer(self, tmp_path):
        pad = make(tmp_path, max_steps=2)
        for i in range(1, 4):
            pad.record_step(f"step {i}")
        reloaded = Scratchpad(tmp_path / "pad.md", max_steps=2)
        reloaded.record_step("step 4")
        text = reloaded.read()
        assert "step 2" not in text
        assert "step 3" in text and "step 4" in text


class TestSetGoal:
    def test_set_goal_writes_section(self, tmp_path):
        pad = make(tmp_path)
        pad.set_goal("Leave the bedroom and go downstairs")
        assert "Leave the bedroom and go downstairs" in pad.read()
