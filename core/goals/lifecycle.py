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
BLOCKED_STUCK_STEPS = 8   # consecutive blocked MOVE attempts → mechanical stuck
INTERACTION_LOOP_REPEATS = 3   # re-examinations of one tile → mechanical stuck


class PlanTrigger(StrEnum):
    COLD_OPEN = "cold_open"
    SESSION_RESUME = "session_resume"
    GOAL_COMPLETE = "goal_complete"
    GOAL_STUCK = "goal_stuck"
    BUDGET_EXHAUSTED = "budget_exhausted"
    ROOM_CHANGED = "room_changed"
    MOVEMENT_STUCK = "movement_stuck"
    INTERACTION_LOOP = "interaction_loop"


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
    blocked_streak: int = 0       # consecutive MOVE attempts with zero displacement
    interaction_streak: int = 0   # consecutive re-examinations of one tile

    def begin_goal(self, suggested_budget: int | None, *, same_goal: bool) -> None:
        self.budget = clamp_budget(suggested_budget)
        self.steps_on_goal = 0
        self.blocked_streak = 0
        self.interaction_streak = 0
        if not same_goal:
            self.failures_on_goal = 0

    def note_movement(self, *, attempted: bool, moved: bool) -> None:
        """Loop-fed proprioception: the actor never self-reports stuck
        (sessions 7-12: goal_status stayed in_progress through 44 blocked
        steps), so the loop counts blocked MOVE attempts mechanically.
        Interaction-only steps neither build nor reset the streak; any real
        displacement also breaks an interaction loop."""
        if moved:
            self.blocked_streak = 0
            self.interaction_streak = 0
        elif attempted:
            self.blocked_streak += 1

    def note_interaction(self, *, repeated: bool) -> None:
        """Loop-fed: the actor re-opened a dialogue on an ALREADY-examined
        tile (session 14: 67 A-presses on one game console — every press
        opened real text, so neither the blocked streak nor the fruitless-A
        assertion could fire). A new object resets the streak."""
        self.interaction_streak = self.interaction_streak + 1 if repeated else 0

    def after_step(self, goal_status: str) -> PlanTrigger | None:
        """Called once per actor step; returns a trigger when the planner
        must be consulted, else None."""
        self.steps_on_goal += 1
        if goal_status == "complete":
            return PlanTrigger.GOAL_COMPLETE
        if goal_status == "stuck" and self.steps_on_goal >= MIN_GOAL_STEPS:
            self.failures_on_goal += 1
            return PlanTrigger.GOAL_STUCK
        if (self.blocked_streak >= BLOCKED_STUCK_STEPS
                and self.steps_on_goal >= MIN_GOAL_STEPS):
            self.failures_on_goal += 1
            self.blocked_streak = 0
            return PlanTrigger.MOVEMENT_STUCK
        if (self.interaction_streak >= INTERACTION_LOOP_REPEATS
                and self.steps_on_goal >= MIN_GOAL_STEPS):
            self.failures_on_goal += 1
            self.interaction_streak = 0
            return PlanTrigger.INTERACTION_LOOP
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
        if trigger is PlanTrigger.MOVEMENT_STUCK:
            base = ("The agent has attempted to walk for many consecutive "
                    "steps without moving a single tile — it is walled in, "
                    "or pursuing something that is not actually on screen. "
                    "The Current Goal is not progressing from here.")
        elif trigger is PlanTrigger.INTERACTION_LOOP:
            base = ("The agent keeps re-opening the SAME dialogue on the "
                    "same tile — it is re-examining one object or person "
                    "over and over instead of progressing. Whatever it "
                    "believes that thing is, examining it again will not "
                    "advance the Current Goal.")
        elif trigger is PlanTrigger.GOAL_STUCK:
            base = "The actor reports it is STUCK on the Current Goal."
        else:
            base = (f"The Current Goal used its whole {self.budget}-step "
                    "budget without completing.")
        if self.failures_on_goal >= STALL_FAILURES:
            base += (f" This goal has now failed {self.failures_on_goal} "
                     "consecutive times — choose a different approach or a "
                     "different goal.")
        return base
