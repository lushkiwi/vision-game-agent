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
                       "## Milestones", "## Notes", "## Recent Steps"):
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

    def test_goal_patch_is_dropped(self, tmp_path):
        # spec §3: Current Goal is planner-owned; actor patches are dropped+reported
        pad = make(tmp_path)
        pad.set_goal("Original goal")
        dropped = pad.update("## Current Goal\nHijacked goal")
        assert dropped == ["Current Goal"]
        text = pad.read()
        assert "Original goal" in text
        assert "Hijacked goal" not in text

    def test_notes_patch_still_replaces_notes(self, tmp_path):
        pad = make(tmp_path)
        dropped = pad.update("## Notes\n- the door is on the south wall")
        assert dropped == []
        assert "- the door is on the south wall" in pad.read()

    def test_mixed_patch_applies_notes_drops_the_rest(self, tmp_path):
        pad = make(tmp_path)
        dropped = pad.update(
            "## Notes\n- hallway explored\n"
            "## Current Goal\nNew goal\n## Sub-goal Stack\n- nope"
        )
        assert sorted(dropped) == ["Current Goal", "Sub-goal Stack"]
        text = pad.read()
        assert "- hallway explored" in text
        assert "New goal" not in text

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
        pad.set_goal("Find Professor Oak")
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


class TestPlannerOwnedSections:
    def test_fresh_pad_has_milestones_section(self, tmp_path):
        assert "## Milestones" in make(tmp_path).read()

    def test_set_subgoals(self, tmp_path):
        pad = make(tmp_path)
        pad.set_subgoals(["exit the house", "find the lab"])
        text = pad.read()
        assert "- exit the house" in text
        assert "- find the lab" in text

    def test_set_subgoals_replaces(self, tmp_path):
        pad = make(tmp_path)
        pad.set_subgoals(["old subgoal"])
        pad.set_subgoals(["new subgoal"])
        assert "old subgoal" not in pad.read()

    def test_append_milestone_is_append_only(self, tmp_path):
        pad = make(tmp_path)
        pad.append_milestone("step 8: left the bedroom")
        pad.append_milestone("step 31: left the house")
        text = pad.read()
        assert text.index("step 8") < text.index("step 31")

    def test_milestones_never_trimmed(self, tmp_path):
        # spec §3: the journal is long-term memory; ring buffers don't apply
        pad = make(tmp_path, max_notes=2, max_steps=2)
        for i in range(10):
            pad.append_milestone(f"milestone {i}")
        text = pad.read()
        for i in range(10):
            assert f"milestone {i}" in text

    def test_current_goal_accessor(self, tmp_path):
        pad = make(tmp_path)
        assert pad.current_goal() == ""
        pad.set_goal("Leave the bedroom")
        assert pad.current_goal() == "Leave the bedroom"

    def test_current_goal_preserves_trailing_hyphen(self, tmp_path):
        pad = make(tmp_path)
        pad.set_goal("Catch a level 5- Pokémon")
        assert pad.current_goal() == "Catch a level 5- Pokémon"

    def test_set_subgoals_idempotent_with_bullets(self, tmp_path):
        pad = make(tmp_path)
        pad.set_subgoals(["- already bulleted", "clean"])
        text = pad.read()
        assert "- already bulleted" in text
        assert "- - already bulleted" not in text

    def test_milestones_survive_reload(self, tmp_path):
        pad = make(tmp_path)
        pad.append_milestone("step 8: left the bedroom")
        reloaded = Scratchpad(tmp_path / "pad.md")
        assert "step 8: left the bedroom" in reloaded.read()


class TestNoteDedupe:
    def test_duplicate_note_is_not_appended_twice(self, tmp_path):
        """Session 18: Notes carried the same 'Reached the westernmost
        point' line verbatim multiple times — pure context waste."""
        pad = Scratchpad(tmp_path / "pad.md")
        pad.update("Reached the westernmost point (column A is a wall).")
        pad.update("Reached the  westernmost point (column A is a wall).")
        assert pad.read().count("Reached the westernmost point") == 1

    def test_distinct_notes_still_append(self, tmp_path):
        pad = Scratchpad(tmp_path / "pad.md")
        pad.update("North wall confirmed blocked.")
        pad.update("South exit found.")
        text = pad.read()
        assert "North wall confirmed blocked." in text
        assert "South exit found." in text
