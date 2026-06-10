# Vision Game Agent Project Memory

## Project Context
Building a cross-platform, vision-based AI game agent designed to autonomously play Pokémon FireRed on a GBA emulator (like mGBA) using a local open model (Gemma 4 12B). The agent captures the game screen, interprets the visual layout, tracks state via an external text scratchpad, and injects controller inputs (Up, Down, Left, Right, A, B, Start, Select) back into the game.

## Target Environments
- **MacBook Pro:** M5 Pro (24GB Unified Memory), running Gemma 4 12B via MLX-VLM / Ollama.
- **Home PC:** Ryzen + Radeon RX 7800 XT, running Gemma 4 GGUF via LM Studio or llama.cpp.
- **Cloud Server:** Headless Linux, running vLLM over virtual framebuffers (Xvfb).

## Project Structure (as built)
```text
vision-game-agent/
├── core/
│   ├── capture/          # Window targeting, 240x160 crop, grid overlay, frame_change_ratio, detect_text_box, scroll.py (tile-accurate alignment search); windows.py = Phase-4 DXGI stub
│   ├── input/            # AgentAction/GBAButton enums, ACTION_TIMING, OS key injection (macOS done); windows.py = Phase-4 scancode stub
│   ├── llm/              # OpenAI-compat client (payload_format knob, pinned temperature/max_tokens), §4.3 parse pipeline (held at 100% cov), §4.4 retry loop
│   ├── memory/           # Scratchpad: Current Goal / Sub-goal Stack / Notes / Recent Steps ring buffer; world_map.py (WorldTracker dead-reckoned per-room map)
│   ├── prompt/           # System prompt (action vocab from enum, NAVIGATION PROCEDURE, MAP MEMORY), planner prompt (zero story facts), build_prompt
│   ├── goals/            # GoalLifecycle (budgets/hysteresis/stall, ROOM_CHANGED), Planner orchestrator, trace report
│   └── runner/           # CheckpointManager (+.ss1 mtime verify) + restore, supervised_run watchdogs, FrozenFrameWatchdog, relaunch, scoring.py (benchmark rubric)
├── config/               # Settings loader (AGENT_*), keymap.toml, game_knowledge.md (content, not code)
├── tests/                # 336 green, TDD-first, CI-safe (no emulator/LLM; httpx.MockTransport + fakes)
├── scripts/              # verify_capture / verify_input / verify_roundtrip / verify_agent_vision / verify_planner / verify_checkpoint / report_run / score_run / calibrate_detectors
├── runs/                 # Per-session trace.jsonl flight recorder + step PNGs (§4.5) — replayable; line 1 = session config header
├── agent.py              # Orchestration loop + CLI; build_session_header(); load_game_knowledge(); asyncio only for LLM timeout
├── ARCHITECTURE.md       # Approved Phase 1 design spec (§ references in code point here)
├── BENCHMARK.md          # Benchmark tiers (0 pixels-only / 1 +map memory), protocol, scoring rubric
└── progress.md           # Milestone log — READ THIS for full Phase 3 history & next items
```

## Current State (2026-06-10)
- **Phases 1-3 + Milestones 9-11 COMPLETE.** Phase 2 (OS plumbing) locked & live-verified. Phase 3 (agent brain) shipped through Milestone 10: Planner/Actor split, unattended chassis, first fully autonomous session (session 7, no `--goal`), perception-anchoring stack. **286 unit tests green** (was 227). Repo now under git. Six live sessions logged in `runs/` with full flight-recorder traces.
- **Milestone 11 (2026-06-10): repository hardening** (see progress.md for detail). (1) Parse corpus bulletproofed — nested arrays, escaped-JSON string values, split-lines/CRLF shapes pinned as regressions; one real fix: new §4.3 stage `undouble_encoded_json()` recovers double-encoded replies (the whole object arriving as ONE JSON string broke the brace scanner); `core/llm/parse.py` held at 100% coverage (pytest-cov in requirements.txt). (2) `FrozenFrameWatchdog` extracted from agent.py into `core/runner` (agent delegates via `self._frozen.observe(...)`); the 30s→600s backoff ladder and checkpoint-manifest serialization loop are pinned in `tests/test_runner.py` with a monkeypatched sleep (nothing actually sleeps). (3) Phase 4 baselines: `core/capture/windows.py` (`DXGICapture`) and `core/input/windows.py` (`ScancodeInput`) are NotImplementedError stubs whose docstrings carry the full implementation maps (dxcam Desktop Duplication + PrintWindow fallback; SendInput + KEYEVENTF_SCANCODE with DIK table and extended arrows); factories route win32 per §3.1 with lazy imports, CI-safe on any host.
- **Model/serving:** oMLX server on `localhost:8000` (oMLX.app), model `gemma-4-12B-it-OptiQ-4bit` pinned in `.env` with a real `LLM_API_KEY` (server 401s without it). `PAYLOAD_FORMAT=raw_b64`. ~5-8s/step. The e4b-8bit model is inadequate (misreads scenes); qat-6bit/mxfp8 variants also hosted.
- **Run a session:** `.venv/bin/python agent.py --max-steps 30 --scratchpad runs/sessionN_scratchpad.md` (no `--goal` → planner cold-opens; `--resume runs/<dir>` resumes from checkpoint; `--max-wallclock H` hard-stops). One-step live smoke: `scripts/verify_agent_vision.py`. Reset/boot mGBA: launch `mgba "<ROM in ~/Downloads>"` (config sets window size; no `-3` needed), wait ~14s, then START, A, A (2s settles), check frame — if on the CONTINUE screen press A again, then B to clear. Save = player "LLM" on the bedroom rug. mGBA save/load-state hotkeys are bound via `~/.config/mgba/qt.ini` `[shortcutKey]` `quickSave.1=8` / `quickLoad.1=7`; window size is set in `~/.config/mgba/config.ini` `[ports.qt]` `width=720` / `height=480`.
- **Hard-won agent-design lessons (don't relearn these):**
  - The model's grid-cell reads for distant objects follow its PRIORS, not the frame (claimed stairs at I2 when at F3). Landmark-conditioned routes in `config/game_knowledge.md` (keyed to things it reliably sees, e.g. the wall poster) beat coordinate trust.
  - MOVEMENT FEEDBACK (frame_change_from_prev vs M2 thresholds: <1.5% blocked, >15% walked) is the agent's proprioception; a dialogue box covers ~26% and fakes a "step" — `detect_text_box` overrides the interpretation.
  - Pressing A right after a dialogue closes re-examines the sign you face (infinite loop; ate 11/20 steps in session 5). Prompt forbids it.
  - Goal text phrasing leaks into behavior: "stairs in the top-right" caused 60 steps of up/right fixation. Keep goals neutral; geometry belongs in game_knowledge.md.
  - Goal ENTITIES leak into PERCEPTION (session 7): a goal naming "Professor Oak" made the actor hallucinate Oak's lab + a starter menu for 30 steps while standing in the bedroom. FIXED in Milestone 10 by a three-layer stack: SCREEN CHECK absence assertion (`detect_ui_overlay`), OBSERVATION DISCIPLINE prompt rules, entity-light goal phrasing. Mechanical assertions beat instructions — telling the model what ISN'T on screen works.
  - UPSCALE MATTERS MORE THAN PROMPTS for scene classification: at 3x the 12B read the bedroom as "a laboratory" (the white bed = "a scientist in a white coat"); at 4x it read scenes accurately at unchanged ~6-8s latency. Default is now 4x (session 8 probe).
- **Milestone 12 (2026-06-10): benchmark hardening.** Session config header (model/sampling/prompt hashes) as trace.jsonl line 1; pinned LLM_TEMPERATURE/LLM_MAX_TOKENS (defaults 0.7/1024) in every payload; scroll-estimation proprioception (`core/capture/scroll.py`, ±3-tile alignment search → exact tile displacement; unmatched = scene change) feeding a dead-reckoned per-room `WorldTracker` map rendered as MAP MEMORY into the actor prompt (`AGENT_MAP_MEMORY=0` for Tier-0 runs); room transitions journal a milestone, write a `world_event` trace record, and consult the planner via `PlanTrigger.ROOM_CHANGED` (hysteresis-gated); `detect_ui_overlay` now also requires a contiguous 4x2-cell solid-white block (bright floors can't soft-lock the agent; validated against 40 real session frames); checkpoints verify the `.ss1` mtime when `AGENT_SAVESTATE_PATH` is set; `BENCHMARK.md` tiers + rubric with `scripts/score_run.py` (mechanical rows) and `scripts/calibrate_detectors.py` (threshold re-pinning before overnight runs). **336 tests green.**
- **Next up:** longer-budget autonomous run (session 9 ended ONE TILE from the stairs with zero route knowledge) — first Tier-1 run with MAP MEMORY live, 26B-A4B model A/B for tile-level grounding, first overnight run (`AGENT_ROM_PATH` + `AGENT_SAVESTATE_PATH` in .env, `--max-wallclock 8`), then Phase 4 (Windows/Linux backends).
- **Environment quirks:** macOS 26 Tahoe = 32pt title bar (`.env` pins `AGENT_MACOS_TITLEBAR_POINTS=32`); Screen Recording + Accessibility both granted; mGBA at `-3` on 2x Retina = 1440x1024px frames. Python 3.12.4, venv at `.venv/`; run tests with `.venv/bin/python -m pytest tests/`; TDD-first is the project convention (tests before implementation, watch them fail).