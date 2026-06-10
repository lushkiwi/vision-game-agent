"""LLM response schema (ARCHITECTURE.md §4.2).

Pydantic models the parse pipeline (§4.3) validates raw model output
against. The `action` field is strictly bound to the AgentAction enum from
core/input — the single source of truth for what the agent may do — and
`repeat` is bounded so a hallucinated count can never walk the player off
a route.
"""

from typing import Literal

from pydantic import BaseModel, Field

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
