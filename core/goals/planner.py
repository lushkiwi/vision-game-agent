"""Planner orchestration (spec §2.3): one event-driven planning call.

Builds the planner prompt, runs it through the same §4.3/§4.4 parse-retry
machinery as the actor (PlannerResponse schema), applies the result to the
scratchpad (goal, sub-goals, milestone journal), and reports the outcome
for the lifecycle and the flight recorder.
"""

from dataclasses import dataclass

from core.llm import ChatResult, chat_with_retry
from core.llm.schema import PlannerResponse, planner_fallback
from core.prompt import build_planner_prompt

from .lifecycle import clamp_budget

RECENT_OBSERVATIONS = 5   # spec §2.3: last 5 actor observations


@dataclass
class PlanOutcome:
    goal: str                    # the goal now in force
    goal_changed: bool
    budget: int                  # clamped step budget for the lifecycle
    milestone_note: str | None   # what was journaled (None if nothing)
    chat: ChatResult             # raw exchange for the flight recorder


class Planner:
    """Runs one planning call and applies it to the scratchpad."""

    def __init__(self, client, scratchpad, game_knowledge: str | None = None):
        self.client = client
        self.scratchpad = scratchpad
        self.game_knowledge = game_knowledge
        self._recent: list[str] = []

    def note_observation(self, text: str) -> None:
        """Collect actor observations; the planner sees the last few."""
        if text:
            self._recent = (self._recent + [text])[-RECENT_OBSERVATIONS:]

    def plan(self, frame, trigger_context: str, *,
             completed: bool, step_no: int) -> PlanOutcome:
        previous_goal = self.scratchpad.current_goal()
        messages, images = build_planner_prompt(
            frame, self.scratchpad.read(), self._recent, trigger_context,
            game_knowledge=self.game_knowledge,
        )
        result = chat_with_retry(
            self.client, messages, images_b64=images,
            model_cls=PlannerResponse, fallback=planner_fallback,
        )
        response: PlannerResponse = result.response  # always PlannerResponse per model_cls above

        # journal first: a completed goal must be recorded even if the new
        # goal came from the fallback (spec §7 — milestones are the memory).
        # milestone_note is honored on ANY trigger (e.g. a room change that
        # completed the goal), not only actor-reported completion.
        milestone = response.milestone_note
        if completed:
            milestone = milestone or previous_goal or "goal completed"
        if milestone:
            self.scratchpad.append_milestone(f"step {step_no}: {milestone}")

        goal = response.next_goal.strip() or previous_goal
        # bool(goal) lets cold-open+fallback pass through as ("", False) —
        # the loop sees no goal was set and simply re-plans on the next trigger
        goal_changed = bool(goal) and goal != previous_goal
        if goal_changed:
            self.scratchpad.set_goal(goal)
        if response.subgoals:
            self.scratchpad.set_subgoals(response.subgoals)
        return PlanOutcome(goal=goal, goal_changed=goal_changed,
                           budget=clamp_budget(response.step_budget),
                           milestone_note=milestone, chat=result)
