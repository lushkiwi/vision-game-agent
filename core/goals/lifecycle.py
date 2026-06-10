"""Loop-owned goal lifecycle (spec §2.1).

A goal is loop state with a step budget. The loop — never the model — decides
when the planner is consulted: actor-reported completion or stuckness, budget
exhaustion, and session events. Churn hysteresis (a goal must run a minimum
number of steps before replacement) and stall escalation (the same goal
failing consecutive budgets) live here as plain mechanics.
"""

from dataclasses import dataclass
from enum import StrEnum

MIN_GOAL_STEPS = 5        # churn hysteresis; completion is exempt
BUDGET_MIN = 10
BUDGET_MAX = 80
BUDGET_DEFAULT = 40
STALL_FAILURES = 3        # consecutive failures before escalation context


class PlanTrigger(StrEnum):
    COLD_OPEN = "cold_open"
    SESSION_RESUME = "session_resume"
    GOAL_COMPLETE = "goal_complete"
    GOAL_STUCK = "goal_stuck"
    BUDGET_EXHAUSTED = "budget_exhausted"
    ROOM_CHANGED = "room_changed"


def clamp_budget(value: int | None) -> int:
    """Planner budget suggestions are clamped, never trusted (spec §2.3)."""
    if value is None:
        return BUDGET_DEFAULT
    return max(BUDGET_MIN, min(BUDGET_MAX, value))


@dataclass
class GoalLifecycle:
    steps_on_goal: int = 0
    budget: int = BUDGET_DEFAULT
    failures_on_goal: int = 0     # consecutive stuck/budget events on the same goal

    def begin_goal(self, suggested_budget: int | None, *, same_goal: bool) -> None:
        self.budget = clamp_budget(suggested_budget)
        self.steps_on_goal = 0
        if not same_goal:
            self.failures_on_goal = 0

    def after_step(self, goal_status: str) -> PlanTrigger | None:
        """Called once per actor step; returns a trigger when the planner
        must be consulted, else None."""
        self.steps_on_goal += 1
        if goal_status == "complete":
            return PlanTrigger.GOAL_COMPLETE
        if goal_status == "stuck" and self.steps_on_goal >= MIN_GOAL_STEPS:
            self.failures_on_goal += 1
            return PlanTrigger.GOAL_STUCK
        if self.steps_on_goal >= self.budget:
            self.failures_on_goal += 1
            return PlanTrigger.BUDGET_EXHAUSTED
        return None

    def note_world_event(self) -> PlanTrigger | None:
        """A mechanical scene transition was detected this step. Consult the
        planner so it can verify goal completion — gated by the same churn
        hysteresis as stuck reports (a fresh goal gets its 5 steps first)."""
        if self.steps_on_goal >= MIN_GOAL_STEPS:
            return PlanTrigger.ROOM_CHANGED
        return None

    def trigger_context(self, trigger: PlanTrigger) -> str:
        """The 'why you are being consulted' line handed to the planner.
        Autonomy rule (spec §6): we state the FACT of failure, never what
        to do about it."""
        if trigger is PlanTrigger.GOAL_COMPLETE:
            return "The actor reports the Current Goal is COMPLETE."
        if trigger is PlanTrigger.COLD_OPEN:
            return "A new session is starting. Decide the first goal."
        if trigger is PlanTrigger.SESSION_RESUME:
            return ("The session was just resumed from a checkpoint. "
                    "Re-orient from the journal and decide the next goal.")
        if trigger is PlanTrigger.ROOM_CHANGED:
            return ("The screen just changed completely — the agent entered a "
                    "new room/area (or a battle or cutscene started). Decide "
                    "whether the Current Goal is now complete; if it is, record "
                    "it in milestone_note and set the next goal.")
        base = ("The actor reports it is STUCK on the Current Goal."
                if trigger is PlanTrigger.GOAL_STUCK
                else f"The Current Goal used its whole {self.budget}-step "
                     "budget without completing.")
        if self.failures_on_goal >= STALL_FAILURES:
            base += (f" This goal has now failed {self.failures_on_goal} "
                     "consecutive times — choose a different approach or a "
                     "different goal.")
        return base
