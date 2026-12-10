# vision-game-agent

A vision-language-model agent that plays **Pokémon FireRed** on the mGBA emulator from screen pixels only. It captures the emulator window, sends the frame to a VLM (mostly **Gemma 4 12B, 4-bit, running locally** behind an OpenAI-compatible endpoint), parses a JSON action, and presses GBA buttons through OS-level key events. It never reads emulator RAM: what the model knows comes from the image, a text scratchpad, and a tile map that the harness builds itself.

It is also a small, deliberately silly benchmark: *how far can a given VLM get?* See [BENCHMARK.md](BENCHMARK.md).

## How it works

```
            ┌──────────────── PLANNER (same VLM) ────────────────┐
            │ sets the next goal; consulted on triggers: goal    │
            │ done/failed, room change, stuck, menu or A-loops   │
            └───────────────┬────────────────────────────────────┘
                            │ goal + milestones journal
┌──────────┐  ┌─────────────▼─────────┐  ┌──────────┐  ┌──────────────┐
│ CAPTURE  │─▶│ PROMPT                │─▶│ ACTOR    │─▶│ JSON parse / │
│ window → │  │ frame (4x + A1..O10   │  │ VLM call │  │ retry / WAIT │
│ 240x160  │  │ grid) + scratchpad +  │  │          │  │ fallback     │
└────▲─────┘  │ MAP MEMORY + checks   │  └──────────┘  └──────┬───────┘
     │        └───────────────────────┘                       │
     │   ┌──────────────────────────────────┐   ┌─────────────▼──────┐
     └───│ PERCEPTION (mechanical, no LLM)  │◀──│ INPUT: timed key   │
         │ scroll alignment → tile moved,   │   │ presses to mGBA    │
         │ dialogue/menu detectors, scene   │   └────────────────────┘
         │ change → per-room world map      │
         └──────────────────────────────────┘
```

- **Capture** (`core/capture/`): finds the mGBA window, crops it to the exact 240×160 framebuffer (Retina- and title-bar-aware), upscales 4× nearest-neighbour, then draws a labelled tile grid so the model can name cells ("door at J3").
- **Actor / Planner** (`core/prompt/`, `core/goals/`): the actor picks button actions each step; a planner sets goals from the model's own game knowledge, because the prompts contain no story walkthrough (`config/game_knowledge.md` holds mechanics only, enforced by a test).
- **Mechanical perception beats prompting**: tile-accurate scroll estimation works out whether the player actually moved; white-band detectors say whether a dialogue box or menu is really open. These facts go into the prompt as ground-truth "checks", which curbed the model's scene hallucinations.
- **Memory** (`core/memory/`): a markdown scratchpad (goal, sub-goals, notes, recent steps) plus a dead-reckoned per-room walked/wall map, with rooms re-identified by an entry-frame fingerprint.
- **Unattended chassis** (`core/runner/`): save-state checkpoints, frozen-frame watchdog with emulator relaunch, stall escalation that rolls back to a checkpoint, LLM retry with backoff, and a `trace.jsonl` flight recorder with per-step PNGs, so every run can be replayed and scored.

The full design spec is in [ARCHITECTURE.md](ARCHITECTURE.md) and the milestone-by-milestone log is in [progress.md](progress.md).

## Results so far (honest status)

This is a research project in progress. The agent **has not yet obtained a starter Pokémon**, and the formal 3-runs-per-model benchmark protocol has not been run yet. Milestones so far, mostly on local Gemma 4 12B (4-bit):

| Run | What happened |
|---|---|
| Session 15 (201 steps) | Left the starting bedroom on its own for the first time (step 101). Mechanical score 3. |
| Session 17 (207 steps) | After the perception-check stack: **0 hallucinated-scene steps** (vs 100 of 201 in session 15). Reached the ground floor, but did not find the exit mat. |
| Session 18 (overnight) | **3,260 steps over 8 h with zero crashes**, latency p50 7.2 s / p99 11.4 s per step. **Left the house into Pallet Town at step 1,555**, then lost 4.2 h to a menu-toggle loop (since fixed). |
| Session 19, part 1 | Starting from an outdoor save, crossed Pallet Town and reached Route 1 (its name banner appeared) in 51 steps, then got stuck pressing A at an empty tile. Three fixes followed. |

Each session's new failure mode became a mechanical fix with a regression test. The suite is at **416 tests**, all CI-safe (no emulator, no model: fakes and `httpx.MockTransport`).

## Running it

**Status by platform:** macOS is implemented (Quartz capture, CGEvent input). Windows capture and input are stubbed with implementation notes; Linux/Xvfb is planned.

**You must supply your own legally obtained Pokémon FireRed ROM.** No ROM, BIOS, save file or save state is included in this repository, and none should ever be committed.

1. **Python 3.12+**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python -m pytest -q        # unit tests, no emulator needed
   ```
2. **mGBA** (`brew install mgba`): load your ROM, turn on integer scaling, and bind quick-save / quick-load slot 1 to `8` / `7` (Settings → Keyboard shortcuts), the hotkeys in `config/keymap.toml`. Grant your terminal **Screen Recording** and **Accessibility** permissions in macOS System Settings.
3. **A vision model** behind any OpenAI-compatible `/v1/chat/completions` endpoint (oMLX / MLX-VLM, Ollama, LM Studio, llama.cpp, vLLM, or a hosted provider).
4. **Configure:** `cp .env.example .env`, then set `LLM_API_URL`, `LLM_MODEL_NAME`, `PAYLOAD_FORMAT` and, for unattended runs, `AGENT_ROM_PATH` and `AGENT_SAVESTATE_PATH`.
5. **Verify the plumbing without AI**, then make one live model step:
   ```bash
   .venv/bin/python scripts/verify_capture.py      # writes cropped + gridded PNGs to runs/
   .venv/bin/python scripts/verify_input.py        # watch the player turn and walk
   .venv/bin/python scripts/verify_agent_vision.py # one live VLM step end to end
   ```
6. **Run the agent** with the player in the overworld:
   ```bash
   .venv/bin/python agent.py --max-steps 300                # planner sets its own goals
   .venv/bin/python agent.py --max-wallclock 8              # overnight, hard stop at 8 h
   .venv/bin/python agent.py --resume runs/<run_dir>        # resume from last checkpoint
   .venv/bin/python scripts/report_run.py runs/<run_dir>    # digest a run
   .venv/bin/python scripts/score_run.py runs/<run_dir>     # benchmark score (mechanical rows)
   ```

## Repository layout

```
agent.py          orchestration loop + CLI
core/capture/     window capture, viewport crop, grid overlay, scroll estimation, detectors
core/input/       action vocabulary, timing table, OS key injection
core/llm/         OpenAI-compatible client, JSON parse/repair pipeline, schemas
core/prompt/      actor and planner prompts
core/goals/       goal lifecycle (budgets, stall detection), planner, trace reports
core/memory/      scratchpad and per-room world map
core/runner/      checkpoints, watchdogs, supervisor, benchmark scoring
config/           settings loader, keymap, mechanics-only game knowledge
scripts/          live verification, run reports, scoring, detector calibration
tests/            unit tests (no emulator / model required)
docs/             design specs and implementation plans
```

`CLAUDE.md` is the working memory file used while building this with Claude Code. It is kept because it records the design lessons in brief.

## Disclaimer

Pokémon and Pokémon FireRed are trademarks of Nintendo, Creatures Inc. and GAME FREAK inc. This is an unaffiliated research project. It contains no game code or assets, and it only interacts with an emulator window the user runs with their own legally obtained copy of the game.
