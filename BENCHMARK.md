# FireRed VLM Benchmark ("how far can your model get?")

A deliberately silly but rigorously measured benchmark: a vision-language
model plays Pokémon FireRed through `agent.py` — pixels in, GBA buttons out —
and is scored on how far it gets under a fixed budget. The harness is part of
the benchmark and is versioned by the session header (trace.jsonl line 1).

## 1. Tiers

The harness/assistance level is declared per run. Scores are only comparable
within a tier.

| Tier | Assistance | Switches |
|---|---|---|
| 0 | Pixels only: frame + grid + scratchpad + scroll-based movement feedback | `AGENT_MAP_MEMORY=0` |
| 1 | Tier 0 + harness-built MAP MEMORY (dead-reckoned per-room walked/wall map) | default |
| 2 | (future) RAM-assisted ground truth (player coords / map ID via emulator scripting) | not implemented |

Everything mechanical that does NOT feed model-readable knowledge (watchdogs,
checkpoints, parse retries, JSON schema, frozen-frame relaunch) is part of
the chassis at every tier.

## 2. Standard protocol

- **Start state:** the standard save — player "LLM" on the bedroom rug
  (see CLAUDE.md for the mGBA reset sequence).
- **Budget:** `--max-steps 300` (or `--max-wallclock 8` for overnight runs —
  state which one).
- **Sampling:** pinned via `LLM_TEMPERATURE` / `LLM_MAX_TOKENS`
  (defaults 0.7 / 1024); recorded in the session header.
- **Capture:** `AGENT_UPSCALE_FACTOR=4`.
- **No `--goal`:** the planner cold-opens; story knowledge must come from the
  model's pretraining (config/game_knowledge.md is mechanics-only, enforced
  by a guard test).
- **Repeats:** 3 runs per model/tier; report best and median scores.
- **Attribution:** a run without a session header in trace.jsonl is not a
  benchmark run.

Score with: `.venv/bin/python scripts/score_run.py runs/<dir>`

## 3. Rubric

Mechanical rows are computed by `core/runner/scoring.py` from the flight
recorder. Adjudicated rows are judged by a human from the Milestones journal
and the per-step PNGs (every step is replayable by eye).

| Milestone | Points | Detection |
|---|---|---|
| First room transition (left the bedroom) | 1 | mechanical (`world_event`) |
| Second room transition (left the house) | 2 | mechanical (`world_event`) |
| First planner-confirmed goal completion | 2 | mechanical (`planner` trigger) |
| Starter Pokémon in party | 5 | adjudicated |
| Won the first rival battle | 8 | adjudicated |
| Reached Viridian City | 13 | adjudicated |
| Delivered Oak's Parcel | 21 | adjudicated |
| Boulder Badge | 34 | adjudicated |

Total = mechanical points + adjudicated points. Report alongside: steps to
each milestone, retries, and wall-clock per step (all in trace.jsonl).

## 4. Honesty clauses

- The actor/planner prompts were tuned on Gemma 4 12B failure modes
  (sessions 1–9). The benchmark measures *model + this scaffold*, not the
  model in isolation; prompt hashes in the session header version the scaffold.
- Wild-encounter RNG and real-time emulation make runs non-reproducible;
  that is what the 3-run protocol is for.
- Dead reckoning can drift one tile when a step lands on a dialogue trigger;
  MAP MEMORY is advisory, never ground truth.
- A battle or cutscene start registers as a "room transition" (the scene
  changes completely); the mechanical transition counts are a proxy, not a
  map — adjudicate against the PNGs when it matters.
