"""Unit tests for the loop-owned goal lifecycle (spec §2.1)."""

import json

from PIL import Image

from core.goals import (
    BLOCKED_STUCK_STEPS,
    BUDGET_DEFAULT,
    INTERACTION_LOOP_REPEATS,
    BUDGET_MAX,
    BUDGET_MIN,
    MIN_GOAL_STEPS,
    STALL_FAILURES,
    GoalLifecycle,
    PlanOutcome,
    Planner,
    PlanTrigger,
    clamp_budget,
    summarize_trace,
)
from core.memory import Scratchpad


class TestClampBudget:
    def test_none_is_default(self):
        assert clamp_budget(None) == BUDGET_DEFAULT

    def test_clamps_low_and_high(self):
        assert clamp_budget(1) == BUDGET_MIN
        assert clamp_budget(999) == BUDGET_MAX

    def test_in_range_passes_through(self):
        assert clamp_budget(25) == 25


class TestAfterStep:
    def test_complete_fires_immediately(self):
        lc = GoalLifecycle()
        assert lc.after_step("complete") is PlanTrigger.GOAL_COMPLETE

    def test_stuck_before_hysteresis_is_ignored(self):
        # spec §2.1: a goal must run ≥5 steps before replacement (completion exempt)
        lc = GoalLifecycle()
        for _ in range(MIN_GOAL_STEPS - 1):
            assert lc.after_step("stuck") is None
        assert lc.after_step("stuck") is PlanTrigger.GOAL_STUCK

    def test_budget_exhaustion_fires(self):
        lc = GoalLifecycle()
        lc.begin_goal(BUDGET_MIN, same_goal=False)
        trigger = None
        for _ in range(BUDGET_MIN):
            trigger = lc.after_step("in_progress")
        assert trigger is PlanTrigger.BUDGET_EXHAUSTED

    def test_in_progress_under_budget_is_quiet(self):
        lc = GoalLifecycle()
        assert lc.after_step("in_progress") is None


class TestFailureCounting:
    def test_failures_accumulate_on_same_goal(self):
        lc = GoalLifecycle()
        lc.begin_goal(BUDGET_MIN, same_goal=False)
        for _ in range(BUDGET_MIN):
            lc.after_step("in_progress")
        lc.begin_goal(BUDGET_MIN, same_goal=True)
        for _ in range(BUDGET_MIN):
            lc.after_step("in_progress")
        assert lc.failures_on_goal == 2

    def test_failures_reset_on_new_goal(self):
        lc = GoalLifecycle(failures_on_goal=2)
        lc.begin_goal(None, same_goal=False)
        assert lc.failures_on_goal == 0

    def test_stall_escalation_in_context(self):
        # spec §6: 3rd consecutive failure → explicit escalation text
        lc = GoalLifecycle(failures_on_goal=STALL_FAILURES)
        text = lc.trigger_context(PlanTrigger.BUDGET_EXHAUSTED)
        assert "consecutive" in text
        assert "different" in text

    def test_no_escalation_on_first_failure(self):
        lc = GoalLifecycle(failures_on_goal=1)
        assert "consecutive" not in lc.trigger_context(PlanTrigger.BUDGET_EXHAUSTED)


class TestTriggerContext:
    def test_every_trigger_has_context(self):
        lc = GoalLifecycle()
        for trigger in PlanTrigger:
            assert lc.trigger_context(trigger)


class TestMovementStuck:
    def test_streak_builds_only_on_blocked_attempts(self):
        lc = GoalLifecycle()
        lc.note_movement(attempted=True, moved=False)
        lc.note_movement(attempted=False, moved=False)   # interaction-only step
        assert lc.blocked_streak == 1
        lc.note_movement(attempted=True, moved=True)
        assert lc.blocked_streak == 0

    def test_trigger_after_consecutive_blocked_steps(self):
        lc = GoalLifecycle()
        trigger = None
        for _ in range(BLOCKED_STUCK_STEPS):
            lc.note_movement(attempted=True, moved=False)
            trigger = lc.after_step("in_progress")
        assert trigger is PlanTrigger.MOVEMENT_STUCK
        assert lc.failures_on_goal == 1
        assert lc.blocked_streak == 0          # cleared so it doesn't re-fire

    def test_hysteresis_still_applies(self):
        # a streak built before MIN_GOAL_STEPS cannot fire early
        lc = GoalLifecycle()
        for _ in range(BLOCKED_STUCK_STEPS):
            lc.note_movement(attempted=True, moved=False)
        for _ in range(MIN_GOAL_STEPS - 1):
            assert lc.after_step("in_progress") is None
        assert lc.after_step("in_progress") is PlanTrigger.MOVEMENT_STUCK

    def test_begin_goal_resets_streak(self):
        lc = GoalLifecycle()
        for _ in range(3):
            lc.note_movement(attempted=True, moved=False)
        lc.begin_goal(40, same_goal=False)
        assert lc.blocked_streak == 0

    def test_movement_stuck_context_states_the_fact(self):
        context = GoalLifecycle().trigger_context(PlanTrigger.MOVEMENT_STUCK)
        assert "without moving" in context
        assert "single tile" in context


class TestInteractionLoop:
    def test_streak_builds_on_repeated_examinations(self):
        lc = GoalLifecycle()
        lc.note_interaction(repeated=True)
        lc.note_interaction(repeated=True)
        assert lc.interaction_streak == 2
        lc.note_interaction(repeated=False)    # a NEW object resets
        assert lc.interaction_streak == 0

    def test_movement_resets_interaction_streak(self):
        lc = GoalLifecycle()
        lc.note_interaction(repeated=True)
        lc.note_movement(attempted=True, moved=True)
        assert lc.interaction_streak == 0

    def test_trigger_after_repeated_examinations(self):
        # session 14: 67 A-presses on the NES, no escalation ever fired
        lc = GoalLifecycle()
        trigger = None
        for _ in range(INTERACTION_LOOP_REPEATS):
            lc.note_interaction(repeated=True)
            trigger = lc.after_step("in_progress")
        for _ in range(MIN_GOAL_STEPS - INTERACTION_LOOP_REPEATS):
            trigger = lc.after_step("in_progress")
        assert trigger is PlanTrigger.INTERACTION_LOOP
        assert lc.failures_on_goal == 1
        assert lc.interaction_streak == 0

    def test_interaction_loop_context_states_the_fact(self):
        context = GoalLifecycle().trigger_context(PlanTrigger.INTERACTION_LOOP)
        assert "same" in context.lower()
        assert "re-examining" in context.lower() or "re-opening" in context.lower()


class TestWorldEvent:
    def test_no_trigger_before_hysteresis(self):
        lifecycle = GoalLifecycle()
        for _ in range(MIN_GOAL_STEPS - 1):
            lifecycle.after_step("in_progress")
        assert lifecycle.note_world_event() is None

    def test_room_changed_after_min_steps(self):
        lifecycle = GoalLifecycle()
        for _ in range(MIN_GOAL_STEPS):
            lifecycle.after_step("in_progress")
        assert lifecycle.note_world_event() is PlanTrigger.ROOM_CHANGED

    def test_room_changed_context_mentions_completion_check(self):
        lifecycle = GoalLifecycle()
        context = lifecycle.trigger_context(PlanTrigger.ROOM_CHANGED)
        assert "new" in context.lower()
        assert "complete" in context.lower()


# ---------------------------------------------------------------------------
# Planner tests
# ---------------------------------------------------------------------------


def planner_reply(**overrides):
    data = {"situation_summary": "Left the bedroom.",
            "next_goal": "You have left the house",
            "subgoals": ["reach the front door"],
            "milestone_note": "Reached the ground floor",
            "step_budget": 30}
    data.update(overrides)
    return json.dumps(data)


class SeqClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.convos = []

    def chat(self, messages, images_b64=None, **_):
        self.calls += 1
        self.convos.append([dict(m) for m in messages])
        return self.replies[min(self.calls, len(self.replies)) - 1]


def make_planner(tmp_path, replies):
    pad = Scratchpad(tmp_path / "pad.md")
    pad.set_goal("Leave the bedroom")
    return Planner(SeqClient(replies), pad), pad


FRAME = Image.new("RGB", (720, 480), (40, 80, 40))


class TestPlanner:
    def test_applies_new_goal_and_subgoals(self, tmp_path):
        planner, pad = make_planner(tmp_path, [planner_reply()])
        outcome = planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert outcome.goal == "You have left the house"
        assert outcome.goal_changed is True
        assert outcome.budget == 30
        assert pad.current_goal() == "You have left the house"
        assert "- reach the front door" in pad.read()

    def test_completed_goal_is_journaled_with_step(self, tmp_path):
        planner, pad = make_planner(tmp_path, [planner_reply()])
        planner.plan(FRAME, "trigger", completed=True, step_no=8)
        assert "- step 8: Reached the ground floor" in pad.read()

    def test_completed_without_note_journals_old_goal(self, tmp_path):
        planner, pad = make_planner(tmp_path, [planner_reply(milestone_note=None)])
        planner.plan(FRAME, "trigger", completed=True, step_no=8)
        assert "- step 8: Leave the bedroom" in pad.read()

    def test_milestone_note_journaled_even_when_not_completed(self, tmp_path):
        # a ROOM_CHANGED consult can complete a goal: the planner's note is
        # journaled on ANY trigger, not only actor-reported completion
        planner, pad = make_planner(tmp_path, [planner_reply()])
        planner.plan(FRAME, "room changed", completed=False, step_no=8)
        assert "- step 8: Reached the ground floor" in pad.read()

    def test_no_note_and_not_completed_writes_no_milestone(self, tmp_path):
        planner, pad = make_planner(tmp_path, [planner_reply(milestone_note=None)])
        planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert "step 8:" not in pad.read()

    def test_empty_next_goal_keeps_current(self, tmp_path):
        planner, pad = make_planner(tmp_path, [planner_reply(next_goal="")])
        outcome = planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert outcome.goal == "Leave the bedroom"
        assert outcome.goal_changed is False
        assert pad.current_goal() == "Leave the bedroom"

    def test_same_goal_text_is_not_a_change(self, tmp_path):
        planner, _ = make_planner(
            tmp_path, [planner_reply(next_goal="Leave the bedroom")])
        outcome = planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert outcome.goal_changed is False

    def test_validation_exhaustion_keeps_goal(self, tmp_path):
        planner, pad = make_planner(tmp_path, ["garbage, not json"])
        outcome = planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert outcome.goal == "Leave the bedroom"
        assert outcome.goal_changed is False
        assert outcome.chat.retries == 3

    def test_budget_clamped(self, tmp_path):
        planner, _ = make_planner(tmp_path, [planner_reply(step_budget=500)])
        outcome = planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert outcome.budget == 80

    def test_observation_ring_buffer(self, tmp_path):
        planner, _ = make_planner(tmp_path, [planner_reply()])
        for i in range(8):
            planner.note_observation(f"obs {i}")
        planner.plan(FRAME, "trigger", completed=False, step_no=8)
        user = planner.client.convos[0][-1]["content"]
        assert "obs 7" in user and "obs 3" in user
        assert "obs 2" not in user      # last 5 only (spec §2.3)

    def test_trigger_context_in_prompt(self, tmp_path):
        planner, _ = make_planner(tmp_path, [planner_reply()])
        planner.plan(FRAME, "third failed attempt", completed=False, step_no=8)
        assert "third failed attempt" in planner.client.convos[0][-1]["content"]

    def test_cold_open_fallback_leaves_goal_empty(self, tmp_path):
        # cold open (no previous goal) + validation exhaustion: goal stays "",
        # goal_changed False — the loop re-plans on the next trigger instead
        pad = Scratchpad(tmp_path / "pad.md")
        planner = Planner(SeqClient(["garbage, not json"]), pad)
        outcome = planner.plan(FRAME, "trigger", completed=False, step_no=0)
        assert outcome.goal == ""
        assert outcome.goal_changed is False
        assert pad.current_goal() == ""


# ---------------------------------------------------------------------------
# summarize_trace tests (spec §8)
# ---------------------------------------------------------------------------


def write_trace(tmp_path, records):
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


def planner_rec(step, trigger, goal, milestone=None):
    return {"type": "planner", "step": step, "trigger": trigger,
            "goal": goal, "goal_changed": True, "budget": 40,
            "milestone_note": milestone}


def step_rec(step):
    return {"type": "step", "step": step, "goal_status": "in_progress"}


class TestSummarizeTrace:
    def test_goal_spans_and_outcomes(self, tmp_path):
        path = write_trace(tmp_path, [
            planner_rec(0, "cold_open", "Leave the room"),
            *[step_rec(i) for i in range(1, 9)],
            planner_rec(8, "goal_complete", "Leave the house",
                        milestone="Left the room"),
            *[step_rec(i) for i in range(9, 49)],
            planner_rec(48, "budget_exhausted", "Find the exit"),
            *[step_rec(i) for i in range(49, 52)],
        ])
        summary = summarize_trace(path)
        assert summary["total_steps"] == 51
        assert summary["planner_calls"] == 3
        assert summary["goals_attempted"] == 3
        assert summary["goals_completed"] == 1
        assert summary["goals_abandoned"] == 1
        spans = summary["spans"]
        assert spans[0] == {"goal": "Leave the room", "start_step": 0,
                            "end_step": 8, "steps": 8, "outcome": "completed"}
        assert spans[1]["outcome"] == "abandoned"
        assert spans[2]["outcome"] == "in_progress"
        assert summary["milestones"] == [{"step": 8, "note": "Left the room"}]

    def test_legacy_trace_without_planner_records(self, tmp_path):
        path = write_trace(tmp_path, [step_rec(1), step_rec(2)])
        summary = summarize_trace(path)
        assert summary["total_steps"] == 2
        assert summary["goals_attempted"] == 0
