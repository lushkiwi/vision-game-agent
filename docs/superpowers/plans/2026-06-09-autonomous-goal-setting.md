# Autonomous Goal-Setting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the single hand-written `--goal` with a Planner/Actor split: the agent generates, pursues, verifies, and retires its own goals, runs unattended for hours with checkpoints and watchdogs, under a mechanics-only seed-knowledge rule.

**Architecture:** Same Gemma model, two prompts. The per-step actor gains one schema field (`goal_status`); an event-driven planner (fired on complete/stuck/budget/stall/cold-open/resume) reads the scratchpad journal + current frame and writes the next goal. The loop owns the goal lifecycle (budgets, hysteresis, stall counting), checkpointing (mGBA save states), and watchdogs. Spec: `docs/superpowers/specs/2026-06-09-autonomous-goal-setting-design.md`.

**Tech Stack:** Python 3.12 (`.venv/`), pydantic v2, pytest (TDD-first: write test → watch fail → implement → pass), PIL, httpx. No emulator/LLM in unit tests — fakes only, per project convention.

**Conventions for every task:**
- Run tests with `.venv/bin/python -m pytest tests/ -q` (full suite) or the targeted command given per step. 129 tests green before this plan starts.
- Module docstrings reference ARCHITECTURE.md §s and the spec; match existing comment density and tone.
- Commit after every green task with the message given.

---

## Task 0: Initialize git

The project is not yet a repository; this plan commits per task. **`.env` holds a real API key and must never be committed.**

**Files:**
- Create: `.gitignore`

- [ ] **Step 1: Init and ignore**

```bash
cd /Users/shikharjoshi/Developer/pokemon_fun/vision-game-agent
git init
```

Create `.gitignore`:

```gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
.env
runs/
scratchpad.md
.DS_Store
```

- [ ] **Step 2: Verify .env is excluded**

Run: `git check-ignore .env`
Expected: prints `.env` (it is ignored). If it prints nothing, STOP and fix `.gitignore` before any commit.

- [ ] **Step 3: Initial commit**

```bash
git add -A
git commit -m "chore: initial commit — Phases 1-3 complete, 129 tests green"
```

---

## Stage 1 — Actor `goal_status` + goal lifecycle

## Task 1: `goal_status` on AgentResponse

**Files:**
- Modify: `core/llm/schema.py`
- Test: `tests/test_llm.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_llm.py`:

```python
class TestGoalStatus:
    def _minimal(self, **extra):
        data = {
            "observation": "o", "reasoning": "r", "scratchpad_update": None,
            "actions": [{"action": "WAIT", "repeat": 1}],
        }
        data.update(extra)
        return data

    def test_defaults_to_in_progress(self):
        resp = AgentResponse.model_validate(self._minimal())
        assert resp.goal_status == "in_progress"

    def test_accepts_complete_and_stuck(self):
        for status in ("complete", "stuck"):
            resp = AgentResponse.model_validate(self._minimal(goal_status=status))
            assert resp.goal_status == status

    def test_rejects_unknown_status(self):
        import json as _json
        with pytest.raises(ParseError):
            parse_agent_response(_json.dumps(self._minimal(goal_status="done")))

    def test_fallback_is_in_progress(self):
        assert fallback_response().goal_status == "in_progress"
```

(`AgentResponse`, `ParseError`, `parse_agent_response`, `fallback_response`, `pytest` are already imported at the top of `tests/test_llm.py`; if any is missing, add it to the existing import lines.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_llm.py::TestGoalStatus -q`
Expected: 4 FAIL/ERROR — `AgentResponse` has no `goal_status`.

- [ ] **Step 3: Implement**

In `core/llm/schema.py`, add to the imports and below `REPEAT_MAX`:

```python
from typing import Literal

GoalStatus = Literal["in_progress", "complete", "stuck"]
```

Add the field to `AgentResponse` (after `actions`):

```python
class AgentResponse(BaseModel):
    observation: str                  # what the model sees in the frame
    reasoning: str                    # why it chose these actions
    scratchpad_update: str | None     # patch for core/memory (None = no change)
    actions: list[ActionCommand] = Field(min_length=1)
    goal_status: GoalStatus = "in_progress"   # spec §2.2: actor's read on the Current Goal
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_llm.py -q`
Expected: all pass (existing replies without the field still validate via the default).

- [ ] **Step 5: Commit**

```bash
git add core/llm/schema.py tests/test_llm.py
git commit -m "feat: goal_status field on AgentResponse (spec §2.2)"
```

## Task 2: Actor prompt — GOAL STATUS rules

**Files:**
- Modify: `core/prompt/builder.py`
- Test: `tests/test_prompt.py`

- [ ] **Step 1: Write the failing tests**

Append to `TestSystemPrompt` in `tests/test_prompt.py`:

```python
    def test_goal_status_documented(self):
        # spec §2.2: complete only with visible evidence; stuck ≠ one blocked step
        assert '"goal_status"' in SYSTEM_PROMPT
        assert '"complete"' in SYSTEM_PROMPT
        assert '"stuck"' in SYSTEM_PROMPT
        assert "evidence" in SYSTEM_PROMPT.lower()

    def test_response_format_includes_goal_status(self):
        format_part = SYSTEM_PROMPT.split("RESPONSE FORMAT")[1]
        assert "goal_status" in format_part
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_prompt.py -q`
Expected: 2 FAIL.

- [ ] **Step 3: Implement**

In `core/prompt/builder.py`, inside the `SYSTEM_PROMPT` f-string, insert this block between the `TACTICS:` block and `SCRATCHPAD UPDATES`:

```
GOAL STATUS — set "goal_status" every turn:
- "in_progress": still working on the Current Goal (the default).
- "complete": the Current Goal is achieved. ONLY claim this when your "observation" describes visible evidence in THIS frame — never from memory or assumption.
- "stuck": the Current Goal seems unreachable as stated (every direction exhausted, or the situation no longer matches it). A single blocked step is NOT stuck.
```

Update the RESPONSE FORMAT line to:

```
{{"observation": "<what you see in the frame>", "reasoning": "<why these actions>", "scratchpad_update": null, "goal_status": "in_progress", "actions": [{{"action": "<ACTION>", "repeat": <{REPEAT_MIN}-{REPEAT_MAX}>}}]}}
```

Update the Example line to include `"goal_status": "in_progress", ` before `"actions"`.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_prompt.py -q
`
Expected: all pass (including `test_example_does_not_mention_stairs`).

- [ ] **Step 5: Commit**

```bash
git add core/prompt/builder.py tests/test_prompt.py
git commit -m "feat: actor prompt documents goal_status with evidence rule"
```

## Task 3: Goal lifecycle state machine

**Files:**
- Create: `core/goals/__init__.py`
- Create: `core/goals/lifecycle.py`
- Test: `tests/test_goals.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_goals.py`:

```python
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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: collection ERROR — `core.goals` does not exist.

- [ ] **Step 3: Implement**

Create `core/goals/lifecycle.py`:

```python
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
        base = ("The actor reports it is STUCK on the Current Goal."
                if trigger is PlanTrigger.GOAL_STUCK
                else f"The Current Goal used its whole {self.budget}-step "
                     "budget without completing.")
        if self.failures_on_goal >= STALL_FAILURES:
            base += (f" This goal has now failed {self.failures_on_goal} "
                     "consecutive times — choose a different approach or a "
                     "different goal.")
        return base
```

Create `core/goals/__init__.py`:

```python
"""Goal layer: lifecycle state machine, planner orchestration, run reports."""

from .lifecycle import (
    BUDGET_DEFAULT,
    BUDGET_MAX,
    BUDGET_MIN,
    MIN_GOAL_STEPS,
    STALL_FAILURES,
    GoalLifecycle,
    PlanTrigger,
    clamp_budget,
)

__all__ = [
    "BUDGET_DEFAULT", "BUDGET_MAX", "BUDGET_MIN", "MIN_GOAL_STEPS",
    "STALL_FAILURES", "GoalLifecycle", "PlanTrigger", "clamp_budget",
]
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add core/goals/ tests/test_goals.py
git commit -m "feat: loop-owned goal lifecycle with budgets, hysteresis, stall counting"
```

---

## Stage 2 — Planner

## Task 4: Generalize the parse/retry pipeline to any schema

`chat_with_retry` and the corrective template are hardwired to `AgentResponse`; the planner needs the same machinery with `PlannerResponse`. Backward-compatible parameterization.

**Files:**
- Modify: `core/llm/parse.py`
- Modify: `core/llm/__init__.py`
- Test: `tests/test_llm.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_llm.py`:

```python
class ToyModel(BaseModel):
    answer: str


def toy_fallback() -> ToyModel:
    return ToyModel(answer="fallback")


class SeqClient:
    """Returns canned replies in order; repeats the last one."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.convos = []

    def chat(self, messages, images_b64=None, **_):
        self.calls += 1
        self.convos.append([dict(m) for m in messages])
        return self.replies[min(self.calls, len(self.replies)) - 1]


class TestGenericRetry:
    def test_parses_against_custom_model(self):
        result = chat_with_retry(
            SeqClient(['{"answer": "42"}']), [],
            model_cls=ToyModel, fallback=toy_fallback,
        )
        assert result.response.answer == "42"
        assert result.retries == 0

    def test_corrective_turn_quotes_custom_schema(self):
        client = SeqClient(['{"wrong": 1}', '{"answer": "ok"}'])
        result = chat_with_retry(client, [],
                                 model_cls=ToyModel, fallback=toy_fallback)
        assert result.retries == 1
        corrective = client.convos[1][-1]["content"]
        assert "answer" in corrective          # ToyModel's schema, not AgentResponse's

    def test_fallback_factory_used_on_exhaustion(self):
        client = SeqClient(["nonsense"])
        result = chat_with_retry(client, [], model_cls=ToyModel, fallback=toy_fallback)
        assert result.response.answer == "fallback"
        assert result.retries == MAX_ATTEMPTS

    def test_default_model_is_agent_response(self):
        # the actor path must keep working unchanged
        client = SeqClient([json.dumps({
            "observation": "o", "reasoning": "r", "scratchpad_update": None,
            "actions": [{"action": "WAIT", "repeat": 1}],
        })])
        result = chat_with_retry(client, [])
        assert isinstance(result.response, AgentResponse)
```

Add `from pydantic import BaseModel` and `from core.llm.parse import MAX_ATTEMPTS` to the imports of `tests/test_llm.py` if not present (`json` is already imported).

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_llm.py::TestGenericRetry -q`
Expected: FAIL — `chat_with_retry` has no `model_cls`/`fallback` parameters.

- [ ] **Step 3: Implement**

In `core/llm/parse.py`:

1. Add `from functools import lru_cache` to the imports; change the pydantic import to `from pydantic import BaseModel, ValidationError`.
2. Delete the module-level `_SCHEMA_JSON` constant and add:

```python
@lru_cache(maxsize=8)
def _schema_json(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema())
```

3. Replace `parse_agent_response` with a generic function plus the old name as the actor-specific entry point:

```python
def parse_response(raw: str, model_cls: type[BaseModel] = AgentResponse) -> BaseModel:
    """Run the full §4.3 pipeline on raw model text, against any schema."""
    candidate = extract_first_json_object(strip_markdown_fences(raw))
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON: {exc}") from exc
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        raise ParseError(str(exc)) from exc


def parse_agent_response(raw: str) -> AgentResponse:
    """§4.3 pipeline bound to the actor's AgentResponse schema."""
    return parse_response(raw, AgentResponse)
```

4. In `ChatResult`, change the annotation `response: AgentResponse` to `response: BaseModel` (the actor still receives an `AgentResponse`; the planner a `PlannerResponse`).
5. Re-sign `chat_with_retry` and use the parameters:

```python
def chat_with_retry(client, messages, *, images_b64=None,
                    max_attempts: int = MAX_ATTEMPTS,
                    model_cls: type[BaseModel] = AgentResponse,
                    fallback=fallback_response) -> ChatResult:
```

Inside the loop, replace `parse_agent_response(raw)` with `parse_response(raw, model_cls)` and the corrective format call with `schema=_schema_json(model_cls)`. Replace the final `fallback_response()` with `fallback()`.

6. In `core/llm/__init__.py`, add `parse_response` to the `.parse` import block and to `__all__`.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass — defaults keep every existing caller identical.

- [ ] **Step 5: Commit**

```bash
git add core/llm/parse.py core/llm/__init__.py tests/test_llm.py
git commit -m "refactor: parameterize parse/retry pipeline over the response schema"
```

## Task 5: PlannerResponse schema with phrasing lint

**Files:**
- Modify: `core/llm/schema.py`
- Modify: `core/llm/__init__.py`
- Test: `tests/test_llm.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_llm.py`:

```python
class TestPlannerResponse:
    def _make(self, **overrides):
        data = {"situation_summary": "fresh start",
                "next_goal": "You have left the house",
                "subgoals": [], "milestone_note": None, "step_budget": 30}
        data.update(overrides)
        return PlannerResponse.model_validate(data)

    def test_valid_response(self):
        resp = self._make()
        assert resp.next_goal == "You have left the house"
        assert resp.step_budget == 30

    def test_lint_rejects_grid_coordinates(self):
        # spec §2.3: goal phrasing leaks into behavior — coordinates banned
        with pytest.raises(ValidationError):
            self._make(next_goal="Reach the stairs at F3")

    def test_lint_rejects_screen_directions(self):
        for phrase in ("Go to the top-right corner", "the upper left stairs",
                       "head to the bottom-right"):
            with pytest.raises(ValidationError):
                self._make(next_goal=phrase)

    def test_lint_allows_neutral_goals(self):
        self._make(next_goal="You are standing outside the house")
        self._make(next_goal="A starter Pokémon is in your party")

    def test_empty_next_goal_means_keep_current(self):
        assert self._make(next_goal="").next_goal == ""

    def test_defaults(self):
        resp = PlannerResponse.model_validate(
            {"situation_summary": "s", "next_goal": "Leave the room"})
        assert resp.subgoals == []
        assert resp.milestone_note is None
        assert resp.step_budget == 40

    def test_planner_fallback_keeps_goal(self):
        fb = planner_fallback()
        assert fb.next_goal == ""

    def test_lint_error_reaches_corrective_loop(self):
        # a coordinate-laced goal must trigger the retry machinery, then converge
        bad = json.dumps({"situation_summary": "s", "next_goal": "stairs at F3"})
        good = json.dumps({"situation_summary": "s", "next_goal": "You are downstairs"})
        client = SeqClient([bad, good])
        result = chat_with_retry(client, [], model_cls=PlannerResponse,
                                 fallback=planner_fallback)
        assert result.retries == 1
        assert result.response.next_goal == "You are downstairs"
        assert "neutral" in client.convos[1][-1]["content"]
```

Add `PlannerResponse, planner_fallback` to the schema imports and `from pydantic import ValidationError` to the imports of `tests/test_llm.py`.

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_llm.py::TestPlannerResponse -q`
Expected: ImportError — `PlannerResponse` does not exist.

- [ ] **Step 3: Implement**

In `core/llm/schema.py`, add `import re` and `field_validator` to the pydantic import, then append:

```python
# ---------------------------------------------------------------- planner

# Hard-won lesson, enforced mechanically (spec §2.3): goal text leaks into
# behavior. Grid cells and screen directions in a goal caused sessions of
# direction fixation — the lint rejects them so the corrective retry loop
# (§4.4) forces a neutral rewrite.
GRID_CELL_RE = re.compile(r"\b[A-O](?:10|[1-9])\b")
SCREEN_DIRECTION_RE = re.compile(
    r"\b(?:top|bottom|upper|lower)[ -](?:left|right)\b", re.IGNORECASE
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
        return value


def planner_fallback() -> PlannerResponse:
    """Keep-current-goal no-op when planner parsing is exhausted (spec §2.3)."""
    return PlannerResponse(situation_summary="planner validation fallback",
                           next_goal="")
```

In `core/llm/__init__.py`, add `GoalStatus, PlannerResponse, planner_fallback` to the `.schema` import block and `__all__`.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_llm.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/llm/schema.py core/llm/__init__.py tests/test_llm.py
git commit -m "feat: PlannerResponse schema with neutral-phrasing lint"
```

## Task 6: Scratchpad ownership + Milestones journal

Actor patches may only touch `## Notes`; `Current Goal` / `Sub-goal Stack` / `Milestones` become planner-owned with dedicated methods. `update()` reports dropped sections for the flight recorder. The actor prompt's scratchpad rules change to match.

**Files:**
- Modify: `core/memory/scratchpad.py`
- Modify: `core/prompt/builder.py`
- Test: `tests/test_memory.py`, `tests/test_prompt.py`

- [ ] **Step 1: Update the now-wrong existing tests and add new ones**

In `tests/test_memory.py`, **replace** `test_sectioned_patch_replaces_goal`, `test_goal_replacement_overwrites_previous`, and `test_multi_section_patch` in `TestUpdate` with:

```python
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
```

In `TestPersistence.test_reload_roundtrip`, replace the line
`pad.update("## Current Goal\nFind Professor Oak")` with
`pad.set_goal("Find Professor Oak")`.

Append new test classes:

```python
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

    def test_milestones_survive_reload(self, tmp_path):
        pad = make(tmp_path)
        pad.append_milestone("step 8: left the bedroom")
        reloaded = Scratchpad(tmp_path / "pad.md")
        assert "step 8: left the bedroom" in reloaded.read()
```

In `tests/test_prompt.py`, append to `TestSystemPrompt`:

```python
    def test_actor_cannot_rewrite_goal_sections(self):
        # spec §3: only Notes is actor-writable; goal state flows via goal_status
        section = SYSTEM_PROMPT.split("SCRATCHPAD UPDATES")[1].split("RESPONSE FORMAT")[0]
        assert '"## Current Goal"' not in section
        assert '"## Sub-goal Stack"' not in section
        assert '"## Notes"' in section
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_memory.py tests/test_prompt.py -q`
Expected: new tests FAIL (no Milestones section, update() returns None, prompt offers goal rewrite).

- [ ] **Step 3: Implement scratchpad changes**

In `core/memory/scratchpad.py`:

1. Update the module docstring's patch-semantics paragraph to:

```
Patch semantics (documented to the model in the system prompt):
- plain text                → appended as a note bullet (capped ring buffer)
- text with "## Notes"      → replaces the Notes section body. All other
  sections are NOT actor-writable: Current Goal, Sub-goal Stack, and
  Milestones are planner-owned (set_goal/set_subgoals/append_milestone),
  Recent Steps is loop-owned (record_step). Patches addressed to them are
  dropped and reported to the caller for the flight recorder (spec §3).
```

2. Replace the section constants block with:

```python
CURRENT_GOAL = "Current Goal"
SUBGOAL_STACK = "Sub-goal Stack"
MILESTONES = "Milestones"
NOTES = "Notes"
RECENT_STEPS = "Recent Steps"

ACTOR_SECTIONS = (NOTES,)
ALL_SECTIONS = (CURRENT_GOAL, SUBGOAL_STACK, MILESTONES, NOTES, RECENT_STEPS)
```

(`MODEL_SECTIONS` is deleted; `grep -rn MODEL_SECTIONS` must come back empty afterwards.)

3. Replace `update()` with:

```python
    def update(self, patch: str | None) -> list[str]:
        """Apply the actor's scratchpad_update (§4.2; None/blank = no change).

        Returns the names of sections the patch tried to write but does not
        own — dropped, and logged by the loop (spec §3)."""
        if patch is None or not patch.strip():
            return []
        dropped: list[str] = []
        if _HEADER_RE.search(patch):
            sections = _split_sections(patch)
            preamble = patch[: _HEADER_RE.search(patch).start()].strip()
            if preamble:
                self._append_note(preamble)
            for name, lines in sections.items():
                if name in ACTOR_SECTIONS:
                    self._sections[name] = lines
                else:
                    dropped.append(name)
        else:
            self._append_note(patch)
        self._trim()
        self._save()
        return dropped
```

4. Add below `set_goal()`:

```python
    def set_subgoals(self, subgoals: list[str]) -> None:
        """Planner-owned: replace the sub-goal stack (nearest first)."""
        self._sections[SUBGOAL_STACK] = [f"- {' '.join(s.split())}" for s in subgoals]
        self._save()

    def append_milestone(self, note: str) -> None:
        """Planner-owned playthrough journal — append-only, never trimmed:
        it is the long-term memory a multi-day run resumes from (spec §3)."""
        self._sections[MILESTONES].append(f"- {' '.join(note.split())}")
        self._save()

    def current_goal(self) -> str:
        return " ".join(ln.strip("- ").strip() for ln in self._sections[CURRENT_GOAL]).strip()
```

(`_trim()` is untouched — it caps only `NOTES` and `RECENT_STEPS`, so `Milestones` is naturally append-only.)

- [ ] **Step 4: Implement the prompt change**

In `core/prompt/builder.py`, replace the `SCRATCHPAD UPDATES` block with:

```
SCRATCHPAD UPDATES via "scratchpad_update":
- null = no change.
- A plain sentence is appended to your Notes.
- Include the markdown header "## Notes" to rewrite that whole section.
- The Current Goal, Sub-goal Stack, and Milestones sections are managed for you and cannot be edited here — report goal progress through "goal_status" instead.
```

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass. If `tests/test_agent.py::TestStep::test_applies_scratchpad_update_and_records_step` fails, it shouldn't — `"Entered the hallway"` is a bare note, still actor-legal.

- [ ] **Step 6: Commit**

```bash
git add core/memory/scratchpad.py core/prompt/builder.py tests/test_memory.py tests/test_prompt.py
git commit -m "feat: scratchpad ownership rules + append-only Milestones journal"
```

## Task 7: Planner prompt builder

**Files:**
- Create: `core/prompt/planner.py`
- Modify: `core/prompt/__init__.py`
- Test: `tests/test_prompt.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_prompt.py`:

```python
from core.prompt import PLANNER_SYSTEM_PROMPT, build_planner_prompt


class TestPlannerPrompt:
    def test_message_shape(self):
        messages, images = build_planner_prompt(
            make_frame(), "## Milestones\n(empty)", [], "A new session is starting.")
        assert [m["role"] for m in messages] == ["system", "user"]
        assert len(images) == 1

    def test_scratchpad_and_trigger_injected(self):
        messages, _ = build_planner_prompt(
            make_frame(), "## Milestones\n- step 8: left the bedroom",
            [], "The actor reports the Current Goal is COMPLETE.")
        user = messages[1]["content"]
        assert "step 8: left the bedroom" in user
        assert "COMPLETE" in user

    def test_recent_observations_listed(self):
        messages, _ = build_planner_prompt(
            make_frame(), "pad", ["I am downstairs", "Mom is in front of me"], "t")
        user = messages[1]["content"]
        assert "- I am downstairs" in user
        assert "- Mom is in front of me" in user

    def test_frame_rule_awareness_not_routing(self):
        # spec §2.3: planner sees pixels for situational awareness only
        assert "awareness" in PLANNER_SYSTEM_PROMPT.lower()
        assert "routing" in PLANNER_SYSTEM_PROMPT.lower() \
            or "routes" in PLANNER_SYSTEM_PROMPT.lower()

    def test_neutral_phrasing_rules_present(self):
        assert "grid coordinates" in PLANNER_SYSTEM_PROMPT.lower()
        assert "top-right" in PLANNER_SYSTEM_PROMPT.lower()

    def test_no_story_spoilers(self):
        # spec §2.3: zero story facts — pretraining supplies the storyline
        for spoiler in ("Oak", "Pallet", "Viridian", "bedroom", "Champion"):
            assert spoiler.lower() not in PLANNER_SYSTEM_PROMPT.lower()

    def test_schema_fields_documented(self):
        for field in ("situation_summary", "next_goal", "subgoals",
                      "milestone_note", "step_budget"):
            assert field in PLANNER_SYSTEM_PROMPT

    def test_game_knowledge_appended(self):
        messages, _ = build_planner_prompt(
            make_frame(), "pad", [], "t", game_knowledge="Warps trigger on step.")
        assert "GAME KNOWLEDGE" in messages[0]["content"]
        assert "Warps trigger on step." in messages[0]["content"]
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_prompt.py::TestPlannerPrompt -q`
Expected: ImportError.

- [ ] **Step 3: Implement**

Create `core/prompt/planner.py`:

```python
"""Planner prompt synthesis (spec §2.3).

The planner is the knowledge-elicitation surface of the research-autonomy
experiment: it contains ZERO story facts — the storyline must come from the
model's pretraining (or fail informatively). It is called between goals,
not every step; the frame it receives is for situational awareness only.
"""

from PIL import Image

from .builder import image_to_b64

PLANNER_SYSTEM_PROMPT = """You are the strategic planner for an agent playing Pokémon FireRed on a Game Boy Advance emulator. You know Pokémon FireRed well.

You are consulted between goals, not every step. An actor module executes one goal at a time; your job is to decide the SINGLE next objective a skilled player would pursue, based on the playthrough journal and the current frame.

YOU RECEIVE:
1. A screenshot of the current frame (with a coordinate grid overlay). Use it ONLY for situational awareness — where you are, what is on screen. Do NOT plan routes, name tiles, or reference screen positions; navigation is the actor's job.
2. The agent's scratchpad: Current Goal, Sub-goal Stack, Milestones (the append-only playthrough journal), Notes, and Recent Steps.
3. The most recent actor observations, and the reason you are being consulted.

RULES FOR "next_goal":
- A neutral, verifiable end-state, e.g. "You are standing outside the house" — never a direction.
- NEVER include grid coordinates (like F3) or screen directions (like top-right); how to get there is the actor's job.
- One goal at a time; put follow-ups in "subgoals" (ordered, nearest first).
- If the current goal should stand unchanged, return it verbatim in "next_goal".
- If the same goal has failed repeatedly, change strategy: a different goal, or a meaningfully different statement of intent.

MILESTONES: when the consultation reason says a goal was completed, record it in "milestone_note" as one short past-tense line. Otherwise use null.

"step_budget" is your estimate of the actor steps the goal needs (one step ≈ one tile walked or one button press).

RESPONSE FORMAT — reply with ONLY one JSON object, no markdown fences, no commentary:
{"situation_summary": "<where the playthrough stands>", "next_goal": "<the objective>", "subgoals": [], "milestone_note": null, "step_budget": 40}"""


def build_planner_prompt(frame: Image.Image, scratchpad_md: str,
                         recent_observations: list[str], trigger_context: str,
                         game_knowledge: str | None = None,
                         ) -> tuple[list[dict], list[str]]:
    """Assemble (messages, images_b64) for a planning call (spec §2.3)."""
    system = PLANNER_SYSTEM_PROMPT
    if game_knowledge:
        system = f"{system}\n\nGAME KNOWLEDGE:\n{game_knowledge.strip()}"
    parts = [scratchpad_md.strip()]
    if recent_observations:
        parts.append("RECENT ACTOR OBSERVATIONS:\n"
                     + "\n".join(f"- {o}" for o in recent_observations))
    parts.append(f"WHY YOU ARE BEING CONSULTED: {trigger_context}")
    parts.append("The attached image is the current game frame. Decide the "
                 "next goal and reply with ONLY the JSON object.")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    return messages, [image_to_b64(frame)]
```

Update `core/prompt/__init__.py`:

```python
"""Prompt layer: frame + scratchpad + schema instructions → chat messages."""

from .builder import SYSTEM_PROMPT, build_prompt, image_to_b64
from .planner import PLANNER_SYSTEM_PROMPT, build_planner_prompt

__all__ = ["PLANNER_SYSTEM_PROMPT", "SYSTEM_PROMPT", "build_planner_prompt",
           "build_prompt", "image_to_b64"]
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_prompt.py -q`
Expected: all pass. Note the PLANNER_SYSTEM_PROMPT is a plain string (no f-string braces to escape — the JSON example uses single braces deliberately).

- [ ] **Step 5: Commit**

```bash
git add core/prompt/planner.py core/prompt/__init__.py tests/test_prompt.py
git commit -m "feat: planner prompt — knowledge elicitation, zero story facts"
```

## Task 8: Planner orchestrator

One planning call: build prompt → retry-validated inference → apply to scratchpad → report outcome to the loop.

**Files:**
- Create: `core/goals/planner.py`
- Modify: `core/goals/__init__.py`
- Test: `tests/test_goals.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_goals.py`:

```python
import json

from PIL import Image

from core.goals import PlanOutcome, Planner
from core.memory import Scratchpad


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

    def test_not_completed_writes_no_milestone(self, tmp_path):
        planner, pad = make_planner(tmp_path, [planner_reply()])
        planner.plan(FRAME, "trigger", completed=False, step_no=8)
        assert "Reached the ground floor" not in pad.read()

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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: ImportError — `Planner` does not exist.

- [ ] **Step 3: Implement**

Create `core/goals/planner.py`:

```python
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
        response: PlannerResponse = result.response

        # journal first: a completed goal must be recorded even if the new
        # goal came from the fallback (spec §7 — milestones are the memory)
        milestone = None
        if completed:
            milestone = response.milestone_note or previous_goal or "goal completed"
            self.scratchpad.append_milestone(f"step {step_no}: {milestone}")

        goal = response.next_goal.strip() or previous_goal
        goal_changed = bool(goal) and goal != previous_goal
        if goal_changed:
            self.scratchpad.set_goal(goal)
        if response.subgoals:
            self.scratchpad.set_subgoals(response.subgoals)
        return PlanOutcome(goal=goal, goal_changed=goal_changed,
                           budget=clamp_budget(response.step_budget),
                           milestone_note=milestone, chat=result)
```

In `core/goals/__init__.py`, add:

```python
from .planner import PlanOutcome, Planner
```

and `"PlanOutcome", "Planner",` to `__all__`.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/goals/ tests/test_goals.py
git commit -m "feat: planner orchestrator — plan, journal, apply to scratchpad"
```

## Task 9: Wire lifecycle + planner into the agent loop

**Files:**
- Modify: `agent.py`
- Test: `tests/test_agent.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_agent.py`:

```python
from core.goals import GoalLifecycle, Planner

COMPLETE_REPLY = json.dumps({
    "observation": "I am downstairs; my mother is visible.",
    "reasoning": "The goal is achieved.",
    "scratchpad_update": None,
    "goal_status": "complete",
    "actions": [{"action": "WAIT", "repeat": 1}],
})

PLANNER_REPLY = json.dumps({
    "situation_summary": "Left the bedroom.",
    "next_goal": "You have left the house",
    "subgoals": [],
    "milestone_note": "Reached the ground floor",
    "step_budget": 30,
})


def make_goal_agent(tmp_path, client, *, seed_goal="Leave the bedroom"):
    capture, inp = FakeCapture(), FakeInput()
    pad = Scratchpad(tmp_path / "pad.md")
    if seed_goal:
        pad.set_goal(seed_goal)
    agent = Agent(
        settings=Settings(), capture=capture, input_backend=inp,
        client=client, scratchpad=pad, run_dir=tmp_path / "run",
        planner=Planner(client, pad), lifecycle=GoalLifecycle(),
    )
    return agent, pad


class TestGoalFlow:
    def test_complete_consults_planner(self, tmp_path):
        client = FakeChatClient([COMPLETE_REPLY, PLANNER_REPLY])
        agent, pad = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert client.calls == 2
        assert pad.current_goal() == "You have left the house"
        assert "step 1: Reached the ground floor" in pad.read()

    def test_in_progress_does_not_consult_planner(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _ = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert client.calls == 1

    def test_planner_record_in_trace(self, tmp_path):
        client = FakeChatClient([COMPLETE_REPLY, PLANNER_REPLY])
        agent, _ = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        records = [json.loads(line) for line in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        assert records[0].get("type") == "step"
        assert records[0]["goal_status"] == "complete"
        planner_recs = [r for r in records if r.get("type") == "planner"]
        assert len(planner_recs) == 1
        rec = planner_recs[0]
        assert rec["trigger"] == "goal_complete"
        assert rec["goal"] == "You have left the house"
        assert rec["goal_changed"] is True
        assert rec["budget"] == 30
        assert rec["milestone_note"] == "Reached the ground floor"

    def test_cold_open_plans_first(self, tmp_path):
        client = FakeChatClient([PLANNER_REPLY, VALID_REPLY])
        agent, pad = make_goal_agent(tmp_path, client, seed_goal=None)
        asyncio.run(agent.run(max_steps=1))
        assert client.calls == 2
        # first call was the planner (its system prompt, not the actor's)
        assert "strategic planner" in client.seen_messages[0][0]["content"]
        assert pad.current_goal() == "You have left the house"

    def test_seeded_goal_skips_cold_open(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _ = make_goal_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=1))
        assert client.calls == 1

    def test_planner_fallback_keeps_goal(self, tmp_path):
        client = FakeChatClient([COMPLETE_REPLY, "garbage", "garbage", "garbage"])
        agent, pad = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert pad.current_goal() == "Leave the bedroom"
        # completion is still journaled even when planning fell back
        assert "step 1: Leave the bedroom" in pad.read()

    def test_dropped_patch_sections_logged(self, tmp_path):
        hijack = json.dumps({
            "observation": "o", "reasoning": "r",
            "scratchpad_update": "## Current Goal\nHijacked",
            "actions": [{"action": "WAIT", "repeat": 1}],
        })
        client = FakeChatClient([hijack])
        agent, pad = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        record = json.loads(
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0])
        assert record["dropped_patch_sections"] == ["Current Goal"]
        assert pad.current_goal() == "Leave the bedroom"

    def test_legacy_agent_without_planner_unchanged(self, tmp_path):
        agent, _, inp = make_agent(tmp_path, FakeChatClient([COMPLETE_REPLY]))
        asyncio.run(agent.step(1))      # no planner/lifecycle → no second call
        assert inp.executed == [(AgentAction.WAIT, 1)]
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_agent.py::TestGoalFlow -q`
Expected: TypeError — `Agent.__init__` has no `planner`/`lifecycle` parameters.

- [ ] **Step 3: Implement in `agent.py`**

1. Imports: add `from core.goals import GoalLifecycle, Planner, PlanTrigger`.
2. `Agent.__init__` — add keyword params and state (after `game_knowledge`):

```python
                 planner: Planner | None = None,
                 lifecycle: GoalLifecycle | None = None):
        ...
        self.planner = planner
        self.lifecycle = lifecycle
```

3. Add two helpers to `Agent` (above `step`):

```python
    @staticmethod
    def _now_iso() -> str:
        return (datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds").replace("+00:00", "Z"))

    def _write_trace(self, record: dict) -> None:
        with self._trace_path.open("a") as trace:
            trace.write(json.dumps(record) + "\n")
```

Refactor the existing `step()` trace write to use both helpers (replace the inline `ts` expression and the `open/write` block).

4. In `step()`, change the scratchpad-update line to capture drops:

```python
        dropped = self.scratchpad.update(result.response.scratchpad_update)
```

and add to the step record:

```python
            "type": "step",
            "goal_status": result.response.goal_status,
            "dropped_patch_sections": dropped,
```

5. After `self._last_box_open = box_open` and the trace write/print, append the goal-flow tail (end of `step()`, before `return result`):

```python
        if self.planner is not None:
            self.planner.note_observation(observation)
        if self.lifecycle is not None and self.planner is not None:
            trigger = self.lifecycle.after_step(result.response.goal_status)
            if trigger is not None:
                await self._run_planner(trigger, grid, step_no)
```

6. Add `_run_planner` and `plan_now` methods:

```python
    async def _run_planner(self, trigger: PlanTrigger, frame, step_no: int) -> None:
        """One planning event: consult, apply, journal, trace (spec §2.1)."""
        context = self.lifecycle.trigger_context(trigger)
        started = time.monotonic()
        record = {"type": "planner", "step": step_no, "ts": self._now_iso(),
                  "trigger": trigger.value}
        try:
            outcome = await asyncio.wait_for(
                asyncio.to_thread(
                    self.planner.plan, frame, context,
                    completed=trigger is PlanTrigger.GOAL_COMPLETE,
                    step_no=step_no,
                ),
                timeout=self.inference_timeout_s,
            )
        except TimeoutError:
            # keep the goal; reset the step count so the trigger doesn't
            # re-fire every step, but keep the failure tally (same goal)
            self.lifecycle.begin_goal(self.lifecycle.budget, same_goal=True)
            record.update({
                "goal": self.scratchpad.current_goal(), "goal_changed": False,
                "budget": self.lifecycle.budget, "milestone_note": None,
                "raw_response": "", "retries": 0,
                "validation_errors":
                    [f"planner inference timed out after {self.inference_timeout_s:g}s"],
                "latency_ms": round((time.monotonic() - started) * 1000),
            })
            self._write_trace(record)
            print(f"[planner @ step {step_no}] TIMEOUT — goal kept")
            return
        self.lifecycle.begin_goal(outcome.budget,
                                  same_goal=not outcome.goal_changed)
        record.update({
            "goal": outcome.goal, "goal_changed": outcome.goal_changed,
            "budget": outcome.budget, "milestone_note": outcome.milestone_note,
            "raw_response": outcome.chat.raw_response,
            "retries": outcome.chat.retries,
            "validation_errors": outcome.chat.validation_errors,
            "latency_ms": round((time.monotonic() - started) * 1000),
        })
        self._write_trace(record)
        print(f"[planner @ step {step_no}] {trigger.value} → "
              f"goal: {outcome.goal!r} (budget {outcome.budget})")

    async def plan_now(self, trigger: PlanTrigger, step_no: int = 0) -> None:
        """Planning outside the step cycle: cold open and session resume."""
        self.capture.find_window(self.settings.window_title)
        viewport = self.capture.crop_to_viewport(self.capture.capture_frame())
        grid = self.capture.preprocess_for_llm(viewport)
        await self._run_planner(trigger, grid, step_no)
```

7. Replace `run()` with:

```python
    async def run(self, max_steps: int | None = None, start_step: int = 0) -> None:
        if (self.planner is not None and self.lifecycle is not None
                and not self.scratchpad.current_goal()):
            await self.plan_now(PlanTrigger.COLD_OPEN)
        step_no, done = start_step, 0
        while max_steps is None or done < max_steps:
            step_no += 1
            done += 1
            await self.step(step_no)
```

8. In `main()`, wire the new components (replace the `agent = Agent(...)` block):

```python
    game_knowledge = load_game_knowledge()
    client = LLMClient(config)
    agent = Agent(
        settings=settings,
        capture=create_capture(settings),
        input_backend=create_input(settings),
        client=client,
        scratchpad=scratchpad,
        run_dir=run_dir,
        inference_timeout_s=timeout,
        game_knowledge=game_knowledge,
        planner=Planner(client, scratchpad, game_knowledge=game_knowledge),
        lifecycle=GoalLifecycle(),
    )
```

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass (legacy tests construct `Agent` without planner/lifecycle → behavior identical; flight-record key test only checks presence of existing keys).

- [ ] **Step 5: Commit**

```bash
git add agent.py tests/test_agent.py
git commit -m "feat: planner/actor loop — triggers, cold open, planner flight records"
```

## Task 10: Mechanics-only knowledge rewrite

**Files:**
- Modify: `config/game_knowledge.md`
- Test: `tests/test_agent.py`

- [ ] **Step 1: Write the failing test**

Append to `TestGameKnowledge` in `tests/test_agent.py`:

```python
    def test_mechanics_only_no_solution_knowledge(self):
        # spec §4: manual-level mechanics OK; routes/locations/story banned
        from agent import load_game_knowledge
        knowledge = load_game_knowledge().lower()
        for spoiler in ("verified", "oak", "pallet", "route 1", "bedroom",
                        "top-right", "poster"):
            assert spoiler not in knowledge, f"solution knowledge leaked: {spoiler!r}"
        for mechanic in ("fight", "save", "black out"):
            assert mechanic in knowledge, f"missing manual mechanic: {mechanic!r}"
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_agent.py::TestGameKnowledge -q`
Expected: FAIL — current file contains "VERIFIED", "Oak", etc.

- [ ] **Step 3: Rewrite the file**

Replace the entire contents of `config/game_knowledge.md` with:

```markdown
WORLD MECHANICS (Pokémon FireRed):
- Warp tiles: staircases, ladders, door mats, and cave mouths activate by WALKING ONTO them — no button press needed. For stairs, the warp is the STAIRCASE'S TOP STEP TILE itself; decorative rugs/mats placed beside stairs are NOT warps. The entry step often points AWAY from where the staircase appears on screen — if your approaches are blocked, circle the structure and try entering from every side.
- Exiting a building: walk onto the door/mat tile, usually on the building's south wall.
- Ledges (brown ridges outdoors) are one-way: you can jump DOWN across them, never back up.
- Tall grass can trigger wild Pokémon battles; a battle replaces the whole screen with a battle menu.
- Battles: the battle menu offers FIGHT / BAG / POKéMON / RUN. Navigate it with the d-pad; PRESS_A selects, PRESS_B backs out. FIGHT opens your move list; pick a move with PRESS_A.
- If all your Pokémon faint you "black out": the screen fades and you wake at the last place you rested, losing money and any progress since your last save.
- The pause menu (PRESS_START) offers POKéDEX, POKéMON, BAG, SAVE, OPTION and more. To save the game: PRESS_START, select SAVE, then PRESS_A to confirm through the prompts.
- While a text box is open, movement is locked: PRESS_A advances the text, PRESS_B speeds it up or declines questions.
- NPCs and signs: stand on an adjacent tile, FACE them, then PRESS_A to talk/read.

VISUAL CONVENTIONS:
- You are the red-capped character at the screen center.
- Black/void regions beyond room walls are out of bounds, not corridors.
- Furniture (beds, consoles, plants, shelves) occupies whole tiles and blocks walking.
```

(The GAME START CONTEXT section is deleted entirely — stairs location, the verified bedroom route, lab position, and Route 1 are solution knowledge under the mechanics-only rule.)

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_agent.py -q`
Expected: all pass (`test_shipped_knowledge_file_loads` still finds "warp").

- [ ] **Step 5: Commit**

```bash
git add config/game_knowledge.md tests/test_agent.py
git commit -m "feat: mechanics-only game knowledge — solution content removed (spec §4)"
```

## Task 11: Live planner smoke script

**Files:**
- Create: `scripts/verify_planner.py`

- [ ] **Step 1: Write the script**

Create `scripts/verify_planner.py`:

```python
#!/usr/bin/env python3
"""LIVE planner smoke (spec §8): one real planning call, every layer real.

Prereqs: mGBA running with FireRed visible, oMLX serving on :8000, .env
configured. The scratchpad is a fresh temp pad with NO goal — this is the
cold-open test: does Gemma, from pretraining alone, produce a sane first
goal (e.g. some phrasing of "leave the room / start the adventure")?
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import load_game_knowledge                       # noqa: E402
from config import load_settings                            # noqa: E402
from core.capture import create_capture                     # noqa: E402
from core.goals import GoalLifecycle, Planner, PlanTrigger  # noqa: E402
from core.llm import LLMClient, LLMConfig                   # noqa: E402
from core.memory import Scratchpad                          # noqa: E402


def main() -> int:
    settings = load_settings()
    client = LLMClient(LLMConfig.from_env())
    capture = create_capture(settings)
    capture.find_window(settings.window_title)
    grid = capture.preprocess_for_llm(
        capture.crop_to_viewport(capture.capture_frame()))

    with tempfile.TemporaryDirectory() as td:
        pad = Scratchpad(Path(td) / "pad.md")
        planner = Planner(client, pad, game_knowledge=load_game_knowledge())
        context = GoalLifecycle().trigger_context(PlanTrigger.COLD_OPEN)
        print(f"consulting planner (cold open): {context!r}\n")
        outcome = planner.plan(grid, context, completed=False, step_no=0)
        print(f"retries:    {outcome.chat.retries}")
        print(f"errors:     {outcome.chat.validation_errors}")
        print(f"next goal:  {outcome.goal!r}")
        print(f"budget:     {outcome.budget}")
        print(f"\nscratchpad after planning:\n{pad.read()}")
    return 0 if outcome.goal else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run it live (manual; requires mGBA + oMLX up)**

Run: `.venv/bin/python scripts/verify_planner.py`
Expected: retries 0-2, a non-empty neutral goal, scratchpad showing `## Current Goal` filled. **Record the produced goal text in progress.md** — it is the first autonomy data point.

- [ ] **Step 3: Commit**

```bash
git add scripts/verify_planner.py
git commit -m "feat: live cold-open planner smoke script"
```

---

## Stage 3 — Checkpoints & resume

## Task 12: Hotkeys — config and raw key presses

mGBA's save/load-state shortcuts must be **rebound in mGBA** to single keys (chords need modifier support we don't have): mGBA → Settings → Keyboard shortcuts → set "Save state 1" to `8` and "Load state 1" to `7` (neither is used by gameplay).

**Files:**
- Modify: `config/keymap.toml`, `config/keymap.py`, `config/__init__.py`
- Modify: `core/input/base.py`, `core/input/macos.py`, `core/input/__init__.py`
- Test: `tests/test_keymap.py`, `tests/test_input_base.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_keymap.py`:

```python
from config.keymap import load_hotkeys


class TestHotkeys:
    def test_shipped_hotkeys_load(self):
        hotkeys = load_hotkeys()
        assert hotkeys["savestate"]
        assert hotkeys["loadstate"]

    def test_missing_table_is_empty(self, tmp_path):
        path = tmp_path / "keymap.toml"
        path.write_text('[keymap]\nA = "x"\n')
        assert load_hotkeys(path) == {}
```

Append to `tests/test_input_base.py` (it already defines a concrete `BaseInput` test double — reuse the same pattern; the class below is self-contained in case it doesn't):

```python
import pytest

from config import Settings
from core.input.base import BaseInput, GBAButton, KeymapError

FULL_KEYMAP = {b: "x" for b in GBAButton}


class RecordingInput(BaseInput):
    def __init__(self, hotkeys=None):
        super().__init__(Settings(), dict(FULL_KEYMAP), hotkeys=hotkeys)
        self.pressed_keys = []
        self.focused = 0

    def press(self, button, hold_ms):
        pass

    def focus_window(self):
        self.focused += 1

    def press_key(self, key_name, hold_ms):
        self.pressed_keys.append((key_name, hold_ms))


class TestHotkeyPress:
    def test_press_hotkey_focuses_then_presses(self):
        inp = RecordingInput(hotkeys={"savestate": "8"})
        inp.press_hotkey("savestate")
        assert inp.focused == 1
        assert inp.pressed_keys == [("8", 80)]

    def test_unconfigured_hotkey_raises(self):
        inp = RecordingInput(hotkeys={})
        with pytest.raises(KeymapError):
            inp.press_hotkey("savestate")

    def test_press_key_default_not_implemented(self):
        class NoRawKeys(BaseInput):
            def press(self, button, hold_ms): pass
            def focus_window(self): pass

        with pytest.raises(NotImplementedError):
            NoRawKeys(Settings(), dict(FULL_KEYMAP)).press_key("8", 80)
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_keymap.py tests/test_input_base.py -q`
Expected: new tests FAIL/ERROR.

- [ ] **Step 3: Implement config side**

Append to `config/keymap.toml`:

```toml
[hotkeys]
# Emulator-shortcut keys the LOOP presses for checkpointing (spec §5) —
# the model never sees these. Single keys only (no chords); rebind in
# mGBA → Settings → Keyboard shortcuts:  Save state 1 → 8, Load state 1 → 7.
savestate = "8"
loadstate = "7"
```

Append to `config/keymap.py`:

```python
def load_hotkeys(path: str | Path | None = None) -> dict[str, str]:
    """[hotkeys] table: emulator-shortcut keys the loop (not the model)
    presses — save/load state for checkpointing (spec §5). Optional."""
    path = Path(path) if path is not None else DEFAULT_KEYMAP_PATH
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    table = data.get("hotkeys", {})
    return {str(name): str(key) for name, key in table.items()}
```

In `config/__init__.py`, add `load_hotkeys` next to the existing `load_keymap` import and `__all__` entry.

- [ ] **Step 4: Implement input side**

In `core/input/base.py`:

1. `BaseInput.__init__` gains a `hotkeys` param:

```python
    def __init__(self, settings: Settings, keymap: dict[GBAButton, str],
                 hotkeys: dict[str, str] | None = None):
        ...
        self.hotkeys = hotkeys or {}
```

2. Add to the concrete section (constants above the class, methods inside):

```python
HOTKEY_HOLD_MS = 80
HOTKEY_SETTLE_S = 0.5
```

```python
    def press_key(self, key_name: str, hold_ms: int) -> None:
        """Press a raw keyboard key by name — emulator shortcuts, not GBA
        buttons. Backends override; the default refuses."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support raw key presses")

    def press_hotkey(self, name: str) -> None:
        """Press a configured [hotkeys] shortcut (savestate/loadstate)."""
        key = self.hotkeys.get(name)
        if not key:
            raise KeymapError(
                f"no hotkey {name!r} configured in config/keymap.toml [hotkeys]")
        self.focus_window()
        self.press_key(key, HOTKEY_HOLD_MS)
        time.sleep(HOTKEY_SETTLE_S)
```

In `core/input/macos.py`, update `QuartzInput.__init__` to accept/forward `hotkeys`:

```python
    def __init__(self, settings, keymap, hotkeys=None):
        super().__init__(settings, keymap, hotkeys=hotkeys)
```

and add:

```python
    def press_key(self, key_name: str, hold_ms: int) -> None:
        try:
            keycode = MACOS_VIRTUAL_KEYCODES[key_name.lower()]
        except KeyError:
            raise KeymapError(
                f"hotkey key name {key_name!r} has no macOS virtual key code "
                "— add it to MACOS_VIRTUAL_KEYCODES or use a supported name"
            ) from None
        self._post_key(keycode, down=True)
        time.sleep(hold_ms / 1000)
        self._post_key(keycode, down=False)
```

In `core/input/__init__.py`, update the factory:

```python
from config import Settings, load_hotkeys, load_keymap, load_settings
```

```python
def create_input(settings: Settings | None = None) -> BaseInput:
    settings = settings or load_settings()
    keymap = keymap_from_names(load_keymap())
    hotkeys = load_hotkeys()
    if sys.platform == "darwin":
        from .macos import QuartzInput
        return QuartzInput(settings, keymap, hotkeys)
    ...
```

- [ ] **Step 5: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add config/ core/input/ tests/test_keymap.py tests/test_input_base.py
git commit -m "feat: [hotkeys] config + raw key presses for save-state shortcuts"
```

## Task 13: CheckpointManager

**Files:**
- Create: `core/runner/__init__.py`, `core/runner/checkpoint.py`
- Modify: `config/settings.py` (checkpoint_every), `agent.py` (integration)
- Test: `tests/test_runner.py`, `tests/test_agent.py`, `tests/test_config.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_runner.py`:

```python
"""Unit tests for the unattended-run chassis (spec §5-§6) — fakes only."""

import json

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
        import pytest
        with pytest.raises(FileNotFoundError):
            restore(tmp_path / "empty", tmp_path / "pad.md", HotkeyInput())
```

Append to `tests/test_agent.py` (`FakeInput` needs the hotkey method — add it to the existing class):

```python
# in FakeInput, add:
    def press_hotkey(self, name):
        self.executed.append(("hotkey", name))
```

```python
class TestCheckpointIntegration:
    def test_checkpoint_every_n_steps(self, tmp_path):
        from core.runner import CheckpointManager
        client = FakeChatClient([VALID_REPLY])
        capture, inp = FakeCapture(), FakeInput()
        pad = Scratchpad(tmp_path / "pad.md")
        agent = Agent(
            settings=Settings(), capture=capture, input_backend=inp,
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            checkpoints=CheckpointManager(tmp_path / "run", tmp_path / "pad.md",
                                          inp, every=2),
        )
        asyncio.run(agent.run(max_steps=3))
        assert ("hotkey", "savestate") in inp.executed
        manifest = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
        assert manifest[0]["step"] == 2
```

Append to `tests/test_config.py`:

```python
def test_checkpoint_every_default_and_override(tmp_path, monkeypatch):
    from config import load_settings
    assert load_settings(tmp_path / "absent.env").checkpoint_every == 50
    monkeypatch.setenv("AGENT_CHECKPOINT_EVERY", "10")
    assert load_settings(tmp_path / "absent.env").checkpoint_every == 10
```

(Match the existing test style in `tests/test_config.py` — if its tests live in classes, put this inside one.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_runner.py tests/test_config.py -q`
Expected: ImportError / AttributeError.

- [ ] **Step 3: Implement**

Add to `config/settings.py` `Settings` (in the `-- io --` group):

```python
    checkpoint_every: int = 50        # steps between save-state checkpoints (spec §5)
```

Create `core/runner/checkpoint.py`:

```python
"""Checkpointing (spec §5): mGBA save state + scratchpad copy + manifest.

All mechanical, loop-owned, zero AI. Every checkpoint presses the emulator's
save-state hotkey (slot 1 — only the LATEST checkpoint is loadable, since the
slot is overwritten) and snapshots the scratchpad next to a checkpoint.json
manifest in the run directory. restore() reverses it for --resume.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = "checkpoint.json"


class CheckpointManager:
    def __init__(self, run_dir: str | Path, scratchpad_path: str | Path,
                 input_backend, every: int = 50):
        self.run_dir = Path(run_dir)
        self.scratchpad_path = Path(scratchpad_path)
        self.input = input_backend
        self.every = every
        self.manifest_path = self.run_dir / MANIFEST_NAME
        self._last_step = 0

    def maybe_checkpoint(self, step_no: int, *, milestone: bool = False) -> bool:
        """Checkpoint on the interval, or immediately on a milestone."""
        if not milestone and step_no - self._last_step < self.every:
            return False
        self.checkpoint(step_no)
        return True

    def checkpoint(self, step_no: int) -> None:
        checkpoints_dir = self.run_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.input.press_hotkey("savestate")
        copy = checkpoints_dir / f"step_{step_no:04d}_scratchpad.md"
        shutil.copy2(self.scratchpad_path, copy)
        manifest = self._read_manifest()
        manifest.append({
            "step": step_no,
            "ts": datetime.now(timezone.utc)
                  .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "scratchpad": str(copy.relative_to(self.run_dir)),
        })
        self.manifest_path.write_text(json.dumps(manifest, indent=2))
        self._last_step = step_no

    def _read_manifest(self) -> list[dict]:
        if not self.manifest_path.is_file():
            return []
        return json.loads(self.manifest_path.read_text())


def restore(run_dir: str | Path, scratchpad_path: str | Path,
            input_backend) -> int:
    """Load the latest checkpoint: save state + scratchpad. Returns the
    step number the session resumes after (spec §5)."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no {MANIFEST_NAME} in {run_dir} — nothing to resume")
    latest = json.loads(manifest_path.read_text())[-1]
    shutil.copy2(run_dir / latest["scratchpad"], scratchpad_path)
    input_backend.press_hotkey("loadstate")
    return latest["step"]
```

Create `core/runner/__init__.py`:

```python
"""Unattended-run chassis: checkpoints, resume, supervision (spec §5-§6)."""

from .checkpoint import CheckpointManager, restore

__all__ = ["CheckpointManager", "restore"]
```

Integrate in `agent.py`: `Agent.__init__` gains `checkpoints=None` (param after `lifecycle`, stored as `self.checkpoints`); at the end of `step()` replace the goal-flow tail from Task 9 with:

```python
        if self.planner is not None:
            self.planner.note_observation(observation)
        trigger = None
        if self.lifecycle is not None and self.planner is not None:
            trigger = self.lifecycle.after_step(result.response.goal_status)
            if trigger is not None:
                await self._run_planner(trigger, grid, step_no)
        if self.checkpoints is not None:
            self.checkpoints.maybe_checkpoint(
                step_no, milestone=trigger is PlanTrigger.GOAL_COMPLETE)
```

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/runner/ config/settings.py agent.py tests/
git commit -m "feat: save-state checkpoints with manifest + restore (spec §5)"
```

---

## Stage 4 — Watchdogs & supervised runs

## Task 14: Frozen-frame detector + supervisor

**Files:**
- Create: `core/runner/supervisor.py`
- Modify: `core/runner/__init__.py`, `agent.py`, `config/settings.py`
- Test: `tests/test_agent.py`, `tests/test_runner.py`, `tests/test_config.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_agent.py`:

```python
class TestFrozenFrameDetector:
    def test_raises_after_consecutive_identical_frames(self, tmp_path):
        from core.runner import EmulatorFrozenError
        # FakeCapture returns identical frames; diff 0.0 < 0.1% every step.
        # Step 1 has no prev frame; steps 2..11 increment the counter to 10,
        # and the step-11 raise happens BEFORE that step's LLM call.
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        with pytest.raises(EmulatorFrozenError):
            asyncio.run(agent.run(max_steps=30))
        assert client.calls == 10

    def test_dialogue_box_does_not_count_as_frozen(self, tmp_path):
        # identical frames WITH a box open = the game waiting on input, not a hang
        client = FakeChatClient([VALID_REPLY])
        agent = TestTextBoxFeedback.make_boxed_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=15))     # must not raise
```

Add `import pytest` to `tests/test_agent.py` imports if missing.

Append to `tests/test_runner.py`:

```python
import asyncio

from core.llm import LLMError
from core.runner import EmulatorFrozenError, relaunch_emulator, supervised_run


class ScriptedAgent:
    """Stands in for Agent: .step() plays a scripted list of effects."""

    def __init__(self, script):
        self.script = list(script)     # items: "ok" or an Exception instance
        self.steps_run = []
        self.planner = None
        self.lifecycle = None
        self.scratchpad = None
        self.input = HotkeyInput()

    async def step(self, step_no):
        effect = self.script.pop(0) if self.script else "ok"
        if isinstance(effect, Exception):
            raise effect
        self.steps_run.append(step_no)


class TestSupervisedRun:
    def test_steps_numbered_from_start(self, tmp_path):
        agent = ScriptedAgent(["ok", "ok"])
        last = asyncio.run(supervised_run(agent, None, max_steps=2, start_step=50))
        assert agent.steps_run == [51, 52]
        assert last == 52

    def test_llm_error_backs_off_and_retries_same_step(self):
        agent = ScriptedAgent([LLMError("server down"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1,
                                   backoff_initial_s=0.0))
        assert agent.steps_run == [1]

    def test_emulator_failure_relaunches(self, monkeypatch, tmp_path):
        import core.runner.supervisor as sup
        relaunches = []
        monkeypatch.setattr(sup, "relaunch_emulator",
                            lambda settings, inp, **kw: relaunches.append(1))
        agent = ScriptedAgent([EmulatorFrozenError("hung"), "ok"])
        asyncio.run(supervised_run(agent, None, max_steps=1))
        assert relaunches == [1]
        assert agent.steps_run == [1]

    def test_wallclock_stops_run(self):
        agent = ScriptedAgent(["ok"] * 100)
        asyncio.run(supervised_run(agent, None, max_steps=100, max_wallclock_s=0.0))
        assert agent.steps_run == []


class TestRelaunch:
    def test_relaunch_spawns_and_loads_state(self, monkeypatch):
        import core.runner.supervisor as sup
        from config import Settings
        spawned = []
        monkeypatch.setattr(sup.subprocess, "Popen",
                            lambda cmd, **kw: spawned.append(cmd))
        settings = Settings(rom_path="/tmp/firered.gba")
        inp = HotkeyInput()
        relaunch_emulator(settings, inp, boot_wait_s=0.0)
        assert spawned[0][-1] == "/tmp/firered.gba"
        assert inp.hotkeys_pressed == ["loadstate"]

    def test_relaunch_without_rom_path_raises(self):
        import pytest
        from config import Settings
        with pytest.raises(RuntimeError):
            relaunch_emulator(Settings(), HotkeyInput(), boot_wait_s=0.0)
```

Append to `tests/test_config.py` (same style note as Task 13):

```python
def test_rom_and_emulator_settings(tmp_path, monkeypatch):
    from config import load_settings
    settings = load_settings(tmp_path / "absent.env")
    assert settings.rom_path == ""
    assert "mgba" in settings.emulator_cmd
    monkeypatch.setenv("AGENT_ROM_PATH", "/roms/fr.gba")
    assert load_settings(tmp_path / "absent.env").rom_path == "/roms/fr.gba"
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_runner.py tests/test_agent.py tests/test_config.py -q`
Expected: ImportError — `EmulatorFrozenError`, `supervised_run` don't exist.

- [ ] **Step 3: Implement settings**

Add to `Settings` in `config/settings.py` (new `-- emulator --` group above `-- environment --`):

```python
    # -- emulator (unattended relaunch, spec §6) --
    rom_path: str = ""                              # AGENT_ROM_PATH
    emulator_cmd: str = "/opt/homebrew/bin/mgba -3" # split + [rom_path] to relaunch
```

- [ ] **Step 4: Implement the supervisor**

Create `core/runner/supervisor.py`:

```python
"""Watchdog supervision for unattended runs (spec §6).

Escalation order: per-step LLM failures back off exponentially and retry the
SAME step; emulator failures (window lost, input focus lost, frozen frames)
relaunch mGBA and reload the last save state; --max-wallclock is the only
hard stop. All mechanical — no AI decides recovery.
"""

import asyncio
import shlex
import subprocess
import time

from core.capture import WindowNotFoundError
from core.input import InputError
from core.llm import LLMError

BACKOFF_INITIAL_S = 30.0
BACKOFF_MAX_S = 600.0
BOOT_WAIT_S = 14.0          # mGBA launch → ROM running (live-calibrated)


class EmulatorFrozenError(RuntimeError):
    """Consecutive unchanged frames with no dialogue box: presumed hang."""


def relaunch_emulator(settings, input_backend, *,
                      boot_wait_s: float = BOOT_WAIT_S) -> None:
    """Spawn mGBA with the configured ROM and reload save-state slot 1."""
    if not settings.rom_path:
        raise RuntimeError(
            "AGENT_ROM_PATH is not set — cannot relaunch mGBA unattended")
    cmd = [*shlex.split(settings.emulator_cmd), settings.rom_path]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(boot_wait_s)
    input_backend.press_hotkey("loadstate")


async def supervised_run(agent, settings, *, max_steps: int | None = None,
                         start_step: int = 0, initial_trigger=None,
                         max_wallclock_s: float | None = None,
                         backoff_initial_s: float = BACKOFF_INITIAL_S,
                         backoff_max_s: float = BACKOFF_MAX_S,
                         boot_wait_s: float = BOOT_WAIT_S) -> int:
    """Run the agent loop with recovery. Returns the last completed step."""
    deadline = (None if max_wallclock_s is None
                else time.monotonic() + max_wallclock_s)
    if agent.planner is not None and agent.lifecycle is not None:
        if initial_trigger is not None:
            await agent.plan_now(initial_trigger, step_no=start_step)
        elif not agent.scratchpad.current_goal():
            from core.goals import PlanTrigger
            await agent.plan_now(PlanTrigger.COLD_OPEN)

    step_no, done, backoff = start_step, 0, backoff_initial_s
    while max_steps is None or done < max_steps:
        if deadline is not None and time.monotonic() >= deadline:
            print(f"[supervisor] max wallclock reached at step {step_no}")
            break
        try:
            await agent.step(step_no + 1)
        except LLMError as exc:
            print(f"[supervisor] LLM failure: {exc} — backing off {backoff:g}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, backoff_max_s)
            continue
        except (WindowNotFoundError, InputError, EmulatorFrozenError) as exc:
            print(f"[supervisor] emulator failure: {exc} — relaunching mGBA")
            relaunch_emulator(settings, agent.input, boot_wait_s=boot_wait_s)
            continue
        backoff = backoff_initial_s
        step_no += 1
        done += 1
    return step_no
```

Update `core/runner/__init__.py`:

```python
from .checkpoint import CheckpointManager, restore
from .supervisor import (
    EmulatorFrozenError,
    relaunch_emulator,
    supervised_run,
)

__all__ = ["CheckpointManager", "EmulatorFrozenError", "relaunch_emulator",
           "restore", "supervised_run"]
```

- [ ] **Step 5: Implement the frozen-frame detector in `agent.py`**

Add constants next to `BLOCKED_RATIO`/`TILE_STEP_RATIO`:

```python
# spec §6 watchdog 3: 10 consecutive <0.1% diffs with no dialogue box open
# means the emulator is presumed hung (a live game always animates a little).
FROZEN_RATIO = 0.001
FROZEN_STEPS = 10
```

Add `from core.runner import EmulatorFrozenError` to the imports, `self._frozen_steps = 0` to `__init__`, and in `step()` directly after `box_open`/`frame_change` are computed (before the feedback branches):

```python
        if box_open or frame_change is None or frame_change >= FROZEN_RATIO:
            self._frozen_steps = 0
        else:
            self._frozen_steps += 1
            if self._frozen_steps >= FROZEN_STEPS:
                self._frozen_steps = 0
                raise EmulatorFrozenError(
                    f"{FROZEN_STEPS} consecutive frames changed "
                    f"<{FROZEN_RATIO:.1%} with no dialogue box open"
                )
```

- [ ] **Step 6: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass. (Existing 2-step identical-frame tests only reach a counter of 1 — safe.)

- [ ] **Step 7: Commit**

```bash
git add core/runner/ agent.py config/settings.py tests/
git commit -m "feat: watchdogs — frozen-frame detector, relaunch, LLM backoff, wallclock"
```

## Task 15: CLI — `--resume`, `--max-wallclock`, supervised main()

**Files:**
- Modify: `agent.py` (main only)

No new unit tests: `main()` builds real OS backends and is exercised live; every piece it calls is unit-tested above.

- [ ] **Step 1: Implement**

In `main()` of `agent.py`:

1. Add arguments:

```python
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="resume a previous session from its latest "
                             "checkpoint (loads save state + scratchpad)")
    parser.add_argument("--max-wallclock", type=float, default=None,
                        metavar="HOURS", help="hard stop after this many hours")
```

2. Restructure the wiring so the input backend exists before restore, and the run goes through the supervisor (replace everything from `scratchpad = Scratchpad(...)` to the end of the function):

```python
    capture = create_capture(settings)
    input_backend = create_input(settings)
    client = LLMClient(config)
    game_knowledge = load_game_knowledge()

    start_step = 0
    initial_trigger = None
    if args.resume:
        run_dir = Path(args.resume)
        start_step = restore(run_dir, args.scratchpad, input_backend)
        initial_trigger = PlanTrigger.SESSION_RESUME
        print(f"resumed from checkpoint at step {start_step}")
    else:
        run_dir = settings.runs_dir / f"agent_{datetime.now():%Y%m%d_%H%M%S}"

    scratchpad = Scratchpad(args.scratchpad)
    if args.goal:
        scratchpad.set_goal(args.goal)

    agent = Agent(
        settings=settings,
        capture=capture,
        input_backend=input_backend,
        client=client,
        scratchpad=scratchpad,
        run_dir=run_dir,
        inference_timeout_s=timeout,
        game_knowledge=game_knowledge,
        planner=Planner(client, scratchpad, game_knowledge=game_knowledge),
        lifecycle=GoalLifecycle(),
        checkpoints=CheckpointManager(run_dir, args.scratchpad, input_backend,
                                      every=settings.checkpoint_every),
    )

    print(f"agent session → {run_dir}")
    print(f"model {config.model} @ {config.api_url} ({config.payload_format})")
    print(f"scratchpad: {scratchpad.path} | max steps: {args.max_steps or '∞'} "
          f"| wallclock: {args.max_wallclock or '∞'}h\n")
    try:
        asyncio.run(supervised_run(
            agent, settings, max_steps=args.max_steps, start_step=start_step,
            initial_trigger=initial_trigger,
            max_wallclock_s=(args.max_wallclock * 3600
                             if args.max_wallclock else None),
        ))
    except KeyboardInterrupt:
        print("\nstopped by user")
    return 0
```

3. Add to imports: `from core.runner import CheckpointManager, restore, supervised_run`.

- [ ] **Step 2: Verify**

Run: `.venv/bin/python -m pytest tests/ -q` (all green) and `.venv/bin/python agent.py --help`
Expected: help shows `--resume` and `--max-wallclock`; no import errors.

- [ ] **Step 3: Commit**

```bash
git add agent.py
git commit -m "feat: supervised CLI — --resume from checkpoint, --max-wallclock"
```

## Task 16: Live checkpoint round-trip script

**Files:**
- Create: `scripts/verify_checkpoint.py`

- [ ] **Step 1: Write the script**

Create `scripts/verify_checkpoint.py`:

```python
#!/usr/bin/env python3
"""LIVE save-state hotkey round-trip (spec §8) — no AI.

Prereqs: mGBA running FireRed, player in the overworld, and mGBA shortcuts
rebound to match config/keymap.toml [hotkeys]:
    Settings → Keyboard shortcuts → Save state 1 → 8, Load state 1 → 7

Sequence: capture A → savestate → walk 2 tiles → capture B (must differ)
→ loadstate → capture C (must match A). Proves both hotkeys are bound.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_settings                              # noqa: E402
from core.capture import create_capture, frame_change_ratio   # noqa: E402
from core.input import AgentAction, create_input              # noqa: E402


def grab(capture, settings):
    capture.find_window(settings.window_title)
    return capture.crop_to_viewport(capture.capture_frame())


def main() -> int:
    settings = load_settings()
    capture = create_capture(settings)
    inp = create_input(settings)

    frame_a = grab(capture, settings)
    inp.press_hotkey("savestate")
    inp.execute(AgentAction.MOVE_RIGHT, repeat=2)
    time.sleep(0.5)
    frame_b = grab(capture, settings)
    moved = frame_change_ratio(frame_a, frame_b)
    print(f"after walking: {moved:.1%} changed (expect >15%)")

    inp.press_hotkey("loadstate")
    time.sleep(1.0)
    frame_c = grab(capture, settings)
    restored = frame_change_ratio(frame_a, frame_c)
    print(f"after loadstate: {restored:.1%} differs from start (expect <5%)")

    ok = moved > 0.15 and restored < 0.05
    print("PASS" if ok else "FAIL — check the mGBA shortcut bindings")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Run it live (manual)**

First rebind the two shortcuts in mGBA as documented. Then:
Run: `.venv/bin/python scripts/verify_checkpoint.py`
Expected: `PASS`. If the walk shows >15% but restore fails, the loadstate key is misbound; if both fail, savestate is.

- [ ] **Step 3: Commit**

```bash
git add scripts/verify_checkpoint.py
git commit -m "feat: live save-state hotkey round-trip script"
```

---

## Stage 5 — Reporting & the first unattended run

## Task 17: Run report

**Files:**
- Create: `core/goals/report.py`
- Create: `scripts/report_run.py`
- Modify: `core/goals/__init__.py`
- Test: `tests/test_goals.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_goals.py`:

```python
from core.goals import summarize_trace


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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: ImportError — `summarize_trace`.

- [ ] **Step 3: Implement**

Create `core/goals/report.py`:

```python
"""Run digest (spec §8): research metrics from a session's trace.jsonl —
goals attempted/completed/abandoned, steps per goal, milestone timeline."""

import json
from pathlib import Path

_OUTCOMES = {"goal_complete": "completed", "goal_stuck": "stuck",
             "budget_exhausted": "abandoned"}


def summarize_trace(trace_path: str | Path) -> dict:
    records = [json.loads(line) for line
               in Path(trace_path).read_text().splitlines() if line.strip()]
    steps = [r for r in records if r.get("type") != "planner"]
    planning = [r for r in records if r.get("type") == "planner"]

    spans: list[dict] = []
    current = None
    for record in planning:
        if current is not None:
            spans.append({
                "goal": current.get("goal", ""),
                "start_step": current["step"],
                "end_step": record["step"],
                "steps": record["step"] - current["step"],
                "outcome": _OUTCOMES.get(record["trigger"], record["trigger"]),
            })
        current = record
    if current is not None:
        spans.append({"goal": current.get("goal", ""),
                      "start_step": current["step"], "end_step": None,
                      "steps": None, "outcome": "in_progress"})

    outcomes = [s["outcome"] for s in spans]
    return {
        "total_steps": len(steps),
        "planner_calls": len(planning),
        "goals_attempted": len(spans),
        "goals_completed": outcomes.count("completed"),
        "goals_abandoned": outcomes.count("abandoned") + outcomes.count("stuck"),
        "spans": spans,
        "milestones": [{"step": r["step"], "note": r["milestone_note"]}
                       for r in planning if r.get("milestone_note")],
    }


def format_summary(summary: dict) -> str:
    lines = [
        f"steps: {summary['total_steps']}  planner calls: {summary['planner_calls']}",
        f"goals: {summary['goals_attempted']} attempted, "
        f"{summary['goals_completed']} completed, "
        f"{summary['goals_abandoned']} abandoned/stuck",
        "",
        "GOAL TIMELINE:",
    ]
    for s in summary["spans"]:
        steps = "…" if s["steps"] is None else s["steps"]
        lines.append(f"  [{s['start_step']:>5}] {s['outcome']:<12} "
                     f"({steps} steps) {s['goal']}")
    lines += ["", "MILESTONES:"]
    for m in summary["milestones"]:
        lines.append(f"  step {m['step']}: {m['note']}")
    if not summary["milestones"]:
        lines.append("  (none)")
    return "\n".join(lines)
```

Add to `core/goals/__init__.py`:

```python
from .report import format_summary, summarize_trace
```

and `"format_summary", "summarize_trace",` to `__all__`.

Create `scripts/report_run.py`:

```python
#!/usr/bin/env python3
"""Digest a session's trace.jsonl into the research metrics (spec §8)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.goals import format_summary, summarize_trace   # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} runs/<session_dir>")
        return 2
    trace = Path(sys.argv[1]) / "trace.jsonl"
    if not trace.is_file():
        print(f"no trace.jsonl in {sys.argv[1]}")
        return 1
    print(format_summary(summarize_trace(trace)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: all pass. Also sanity-check against a real old session:
`.venv/bin/python scripts/report_run.py runs/agent_20260609_201254` → prints a summary with 0 goals (legacy trace, no planner records).

- [ ] **Step 5: Commit**

```bash
git add core/goals/ scripts/report_run.py tests/test_goals.py
git commit -m "feat: trace digest — goal spans, outcomes, milestone timeline"
```

## Task 18: Full verification + first autonomous session

- [ ] **Step 1: Full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: ~190 passed (129 pre-plan, 4 replaced, ~60 added), 0 failures.

- [ ] **Step 2: Live smoke chain (manual, in order)**

1. Boot mGBA to the save (player "LLM" on the bedroom rug) per the documented procedure; rebind the two state shortcuts if not done in Task 16.
2. `.venv/bin/python scripts/verify_planner.py` — cold-open goal sanity.
3. `.venv/bin/python scripts/verify_checkpoint.py` — PASS.
4. Attended autonomy session, no `--goal` (the planner is the experiment):

```bash
.venv/bin/python agent.py --max-steps 30 --scratchpad runs/auto1_scratchpad.md
.venv/bin/python scripts/report_run.py runs/agent_<ts>
```

Watch for: cold-open goal chosen by the planner; `goal_status` transitions; a planner record on completion; a milestone in the scratchpad; checkpoint at the milestone.

- [ ] **Step 3: First overnight run**

```bash
echo "AGENT_ROM_PATH=$HOME/Downloads/<firered rom file>" >> .env
.venv/bin/python agent.py --max-wallclock 8 --scratchpad runs/overnight1_scratchpad.md
# next morning:
.venv/bin/python scripts/report_run.py runs/agent_<ts>
```

- [ ] **Step 4: Update progress.md** with a Milestone 9 section (planner/actor autonomy: what shipped, session results, report output) and refresh the `CLAUDE.md` Current State block.

- [ ] **Step 5: Commit**

```bash
git add progress.md CLAUDE.md
git commit -m "docs: Milestone 9 — autonomous goal-setting shipped + first run results"
```

---

## Self-review notes

- **Spec coverage:** §2.1 lifecycle → Task 3+9; §2.2 actor → Tasks 1-2; §2.3 planner (frame, lint, fallback, elicitation) → Tasks 4-5, 7-8; §3 ownership/Milestones → Task 6; §4 knowledge → Task 10; §5 checkpoints/resume → Tasks 12-13, 15-16; §6 watchdogs → Task 14; §7 pathologies → reopening is emergent (planner sees journal+frame; no code needed), blackout = stuck→replan (covered by lifecycle); §8 tests/scripts/report → throughout + Tasks 11, 16-17; §9 build order → task order.
- **Deliberate deviations:** none from the spec. mGBA shortcut rebinding (single keys, not Shift-chords) is an implementation detail the spec left to live verification.
- **Type consistency check:** `goal_status` values, `PlanTrigger` members, `PlanOutcome` fields, `ChatResult` fields, and trace-record keys (`type`, `trigger`, `goal`, `goal_changed`, `budget`, `milestone_note`, `dropped_patch_sections`) are used identically across Tasks 3, 8, 9, 14, 17.
```
