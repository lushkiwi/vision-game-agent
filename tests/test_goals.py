"""Unit tests for the loop-owned goal lifecycle (spec §2.1)."""

from core.goals import (
    BUDGET_DEFAULT,
    BUDGET_MAX,
    BUDGET_MIN,
    MIN_GOAL_STEPS,
    STALL_FAILURES,
    GoalLifecycle,
    PlanTrigger,
    clamp_budget,
)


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
