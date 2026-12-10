"""LLM response schema (ARCHITECTURE.md §4.2).

Pydantic models the parse pipeline (§4.3) validates raw model output
against. The `action` field is strictly bound to the AgentAction enum from
core/input — the single source of truth for what the agent may do — and
`repeat` is bounded so a hallucinated count can never walk the player off
a route.
"""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from core.input.base import AgentAction

REPEAT_MIN = 1
REPEAT_MAX = 10

GoalStatus = Literal["in_progress", "complete", "stuck"]


class ActionCommand(BaseModel):
    action: AgentAction
    repeat: int = Field(default=1, ge=REPEAT_MIN, le=REPEAT_MAX)


class AgentResponse(BaseModel):
    observation: str                  # what the model sees in the frame
    reasoning: str                    # why it chose these actions
    scratchpad_update: str | None     # patch for core/memory (None = no change)
    actions: list[ActionCommand] = Field(min_length=1)
    goal_status: GoalStatus = "in_progress"   # spec §2.2: actor's read on the Current Goal


def fallback_response() -> AgentResponse:
    """Safe no-op returned when every parse attempt is exhausted (§4.4)."""
    return AgentResponse(
        observation="",
        reasoning="validation fallback",
        scratchpad_update=None,
        actions=[ActionCommand(action=AgentAction.WAIT)],
    )


# ---------------------------------------------------------------- planner

# Hard-won lesson, enforced mechanically (spec §2.3): goal text leaks into
# behavior. Grid cells and screen directions in a goal caused sessions of
# direction fixation — the lint rejects them so the corrective retry loop
# (§4.4) forces a neutral rewrite.
GRID_CELL_RE = re.compile(r"\b[A-O](?:10|[1-9])\b")
SCREEN_DIRECTION_RE = re.compile(
    r"\b(?:top|bottom|upper|lower)[ -](?:left|right)\b", re.IGNORECASE
)
# session 12: "Talk to the professor" — a role TITLE, not a name — locked the
# actor's perception into a laboratory misread for 70 steps. Titles leak
# exactly like names; the prompt rule alone does not hold, so lint them.
ROLE_ENTITY_RE = re.compile(
    r"\b(?:professor|prof|oak|rival|mom|mother|dad|nurse|gym\s+leader)\b",
    re.IGNORECASE,
)
# Session 18: 1,700 steps of menu-named goals ("Close the pause menu", "The
# pause menu is closed") kept the actor's perception collapsed onto a menu
# that was not on screen — UI chrome leaks exactly like role entities.
# Menus are means, never ends; the loop owns UI state via SCREEN CHECK.
UI_CHROME_RE = re.compile(
    r"\b(?:menus?|pause|submenus?|dialogue|dialog|text\s+box)\b",
    re.IGNORECASE,
)


class PlannerResponse(BaseModel):
    situation_summary: str            # the planner's read of the journal
    next_goal: str                    # "" = keep the current goal
    subgoals: list[str] = Field(default_factory=list)
    milestone_note: str | None = None # journal line when a goal completed
    step_budget: int = Field(default=40, ge=1, le=500)  # loop clamps to 10..80

    @field_validator("next_goal")
    @classmethod
    def _neutral_phrasing(cls, value: str) -> str:
        if GRID_CELL_RE.search(value) or SCREEN_DIRECTION_RE.search(value):
            raise ValueError(
                "next_goal must be a neutral, verifiable end-state with no "
                "grid coordinates (like F3) and no screen directions (like "
                "top-right) — describe WHAT should be true, not WHERE things "
                "appear on screen"
            )
        if ROLE_ENTITY_RE.search(value):
            raise ValueError(
                "next_goal must not reference people by name or role "
                "(professor, rival, Mom) — people-words collapse the actor's "
                "perception into its priors; state the neutral, verifiable "
                "END-STATE instead, e.g. 'A starter Pokémon is in your party'"
            )
        if UI_CHROME_RE.search(value):
            raise ValueError(
                "next_goal must not reference menus, dialogues, or other UI "
                "chrome — the loop handles open menus mechanically, and "
                "menu-words collapse the actor's perception onto a menu "
                "whether or not one is on screen; state the WORLD end-state "
                "instead, e.g. 'The game is saved' or 'You are outdoors'"
            )
        return value


def planner_fallback() -> PlannerResponse:
    """Keep-current-goal no-op when planner parsing is exhausted (spec §2.3)."""
    return PlannerResponse(situation_summary="planner validation fallback",
                           next_goal="")
