# Autonomous Goal-Setting — Design Specification

**Date:** 2026-06-09 · **Status:** Approved design, pending implementation plan
**Builds on:** ARCHITECTURE.md (Phase 1 spec) · progress.md Milestone 8 open items

## 1. Objective & Experiment Rules

Extend the agent from executing one hand-written `--goal` string to **generating,
pursuing, verifying, and retiring its own goals**, with becoming Champion as the
north star. This phase is a **research-autonomy experiment**, governed by three
rules decided up front:

1. **Research autonomy.** The agent sets its own goals using whatever Pokémon
   FireRed knowledge Gemma 4 12B holds from pretraining. How far it gets *is*
   the result; completion is the north star, not the bar.
2. **Mechanics-only seed knowledge.** Hand-authored knowledge may teach the
   *manual* (how warps, battles, text boxes, saving work) — never the
   *walkthrough* (no routes, no object locations, no story spoilers).
3. **Long unattended runs.** The system is designed for multi-hour/overnight
   operation: checkpoints, watchdogs, and resumability are first-class.

## 2. Architecture: Planner/Actor Split

Same Gemma model, two prompts with two jobs. Chosen over (A) a single per-step
call that also manages goals — strategy would compete with perception in every
call of a model already at capacity doing perception + locomotion, with
unbounded goal churn — and over (C) adding a third Verifier call, deferred
because a 12B auditing its own perception with the same eyes has correlated
errors (see §7, false completions).

### 2.1 Goal lifecycle (loop-owned)

The loop owns the lifecycle; the model owns the content. A goal is loop state
with a step budget.

```
session start ──▶ PLANNER (cold open: journal + frame → first goal)
                     │
                     ▼
              goal ACTIVE ──▶ ACTOR every step (executes, reports goal_status)
                     │
        ┌────────────┼──────────────┬───────────────┐
        │ complete   │ stuck        │ budget spent  │ stall watchdog
        ▼            ▼              ▼               ▼
              PLANNER fires (event-driven) ──▶ journals milestone,
              sets next goal + sub-goals + suggested budget ──▶ ACTIVE
```

Planner triggers: actor `goal_status` of `complete` or `stuck`; goal step
budget exhausted; stall watchdog (§6); `session_resume`; session cold open.

**Churn hysteresis:** a goal must run ≥5 steps before the planner may replace
it (completion exempt). Enforced by the loop, not the prompt.

### 2.2 Actor contract (§4.2 schema change)

The proven session-6 brain plus one field:

```python
class AgentResponse(BaseModel):
    observation: str
    reasoning: str
    scratchpad_update: str | None
    actions: list[ActionCommand]
    goal_status: Literal["in_progress", "complete", "stuck"] = "in_progress"
```

Prompt rule: `complete` must cite visible evidence in `observation`
(anti-prior lesson applied to completion claims). `stuck` means the actor
believes the goal is unreachable as stated, not merely one blocked step.

### 2.3 Planner contract (new)

Reuses the entire §4.3 parse pipeline and §4.4 corrective-retry loop with a
new schema:

```python
class PlannerResponse(BaseModel):
    situation_summary: str        # its read of the journal
    next_goal: str                # validated: neutral phrasing (see lint below)
    subgoals: list[str] = []
    milestone_note: str | None    # appended to ## Milestones when a goal completed
    step_budget: int              # suggestion; loop clamps to 10..80
```

**Planner inputs:** scratchpad verbatim, last 5 actor observations, trigger
reason (e.g. "stuck, 3rd attempt"), and the **current grid frame** — with a
prompt rule that the frame is for situational awareness ("where am I"), not
routing. Strategy decides *what*; the actor decides *how*.

**Phrasing lint (Pydantic validator on `next_goal`):** reject grid
coordinates (`[A-O](10|[1-9])` pattern) and screen-direction words
("top-right", "upper-left", …). A violation fails validation, so the existing
corrective-retry loop forces a neutral rewrite. This mechanically enforces the
session-1–6 lesson that goal phrasing leaks into behavior — the planner is now
the goal author, so the lint sits on the planner.

**Fallback on retry exhaustion:** keep the current goal, log, continue.

**Knowledge elicitation:** the planner prompt contains zero story facts. Its
core instruction is approximately: *"You know Pokémon FireRed well. Based on
your journal and what you see, decide the single next objective a skilled
player would pursue."* Pretraining supplies the storyline, or fails
informatively — either is a research result.

## 3. Memory: Scratchpad Ownership & the Milestones Journal

New layout with mechanically enforced write ownership (the patch applier drops
and logs any patch addressed to a section the writer does not own):

| Section | Writer | Semantics |
|---|---|---|
| `## Current Goal` | planner only | rewritten each planning event |
| `## Sub-goal Stack` | planner only | ordered list |
| `## Milestones` | planner only | **append-only** playthrough journal |
| `## Notes` | actor | capped, as today; spatial observations live here |
| `## Recent Steps` | loop | ring buffer, unchanged |

`## Milestones` is the long-term memory that makes a multi-day run resumable
and the planner's primary context ("step 312: obtained starter…"). A full
playthrough's journal stays within a few hundred lines even after `Recent
Steps` has rolled over thousands of times.

## 4. Seed Knowledge Rewrite (`config/game_knowledge.md`)

- **Keep:** WORLD MECHANICS, VISUAL CONVENTIONS.
- **Delete:** GAME START CONTEXT entirely (stairs location, verified bedroom
  route, Oak's lab position, "grass leads to Route 1" — all solution
  knowledge).
- **Add (manual-level only):** battle screen basics (FIGHT/BAG/POKéMON/RUN
  layout, A selects, B backs out); blacking out returns you to the last
  heal/save point; Start-menu functions; *how* to save (Start → SAVE).
  Whether and *when* to save is strategy — the planner must think of it
  itself.

## 5. Unattended-Run Chassis

All mechanical, loop-owned, zero AI.

**Checkpointing.** Every K steps (default 50) and at every milestone:
mGBA save state (driven through the existing input layer via the save-state
hotkey added to `keymap.toml`; exact default binding verified live, M2-style)
plus a scratchpad copy, recorded in `checkpoint.json` alongside `trace.jsonl`.

**Resume.** `--resume runs/<session>`: load latest save state, restore
scratchpad, fire planner with trigger `session_resume`. Sessions become one
logical playthrough across restarts.

## 6. Watchdogs & Error Handling

Escalation order:

1. **Goal budget** exhausted → planner replans.
2. **Stall detector:** same goal failed N=3 consecutive budgets → planner
   receives explicit escalation: "third failed attempt; choose a different
   approach or a different goal." Autonomy rule: we inject the *fact* of
   failure, never *what* to do.
3. **Frozen-frame detector:** 10 consecutive <0.1% diffs with no dialogue box
   open → emulator presumed hung → relaunch mGBA (documented boot procedure),
   load last save state, resume.
4. **Window lost** (`WindowNotFoundError`) → same relaunch path.
   **LLM circuit breaker:** consecutive inference failures → exponential
   backoff (existing per-call timeout→WAIT remains the first line).
5. `--max-wallclock` is the only hard stop.

## 7. Goal Pathologies (accepted behavior)

- **False completion:** planner sees journal + frame, so a wrongly retired
  goal surfaces as immediate confusion; the planner may *reopen* a goal
  (journaled as such). Shipping **without** a Verifier; if traces show false
  completion is frequent, Approach C bolts onto the lifecycle later.
- **Blackout** (lost battle): scene snaps to the heal point; frame
  discontinuity + actor confusion → `stuck` → planner re-orients from the
  journal. This is the system working, not an error.

## 8. Testing

TDD-first, CI-safe (no emulator, no LLM), per project convention:

- Goal-lifecycle state machine transitions (fixture-driven), planner trigger
  logic, budget clamping, churn hysteresis.
- `PlannerResponse` parse/retry reuse; phrasing-lint validator against a
  fixture corpus (coordinate-laced goals, direction words, clean goals).
- Scratchpad ownership (actor patch to `## Current Goal` dropped + logged);
  `## Milestones` append-only semantics.
- Checkpoint manifest round-trip; resume context assembly.

Live verification scripts:

- `scripts/verify_planner.py` — one real planner call against a fixture
  scratchpad + live frame: does Gemma cold-open with a sane first goal?
- `scripts/verify_checkpoint.py` — save-state hotkey round-trip.
- `scripts/report_run.py` — digest trace.jsonl into research metrics: goals
  attempted/completed/abandoned, steps-per-goal, milestone timeline.

## 9. Build Order

Each stage independently verifiable:

1. Actor `goal_status` + goal lifecycle/budgets in the loop.
2. Planner (schema, prompt, triggers) + scratchpad ownership + seed-knowledge
   rewrite → *autonomy testable in attended sessions*.
3. Checkpoints + `--resume`.
4. Watchdogs (stall, frozen-frame, relaunch, circuit breaker).
5. First overnight unattended run; analyze with `report_run.py`.
