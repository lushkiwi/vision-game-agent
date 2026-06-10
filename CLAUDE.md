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
│   ├── capture/          # Window targeting, 240x160 crop, grid overlay, frame_change_ratio, detect_text_box
│   ├── input/            # AgentAction/GBAButton enums, ACTION_TIMING, OS key injection (macOS done)
│   ├── llm/              # OpenAI-compat client (payload_format knob), §4.3 parse pipeline, §4.4 retry loop
│   ├── memory/           # Scratchpad: Current Goal / Sub-goal Stack / Notes / Recent Steps ring buffer
│   └── prompt/           # System prompt (action vocab from enum, NAVIGATION PROCEDURE), build_prompt
├── config/               # Settings loader (AGENT_*), keymap.toml, game_knowledge.md (content, not code)
├── tests/                # 129 green, TDD-first, CI-safe (no emulator/LLM; httpx.MockTransport + fakes)
├── scripts/              # verify_capture / verify_input / verify_roundtrip / verify_agent_vision (live)
├── runs/                 # Per-session trace.jsonl flight recorder + step PNGs (§4.5) — replayable
├── agent.py              # Orchestration loop + CLI; load_game_knowledge(); asyncio only for LLM timeout
├── ARCHITECTURE.md       # Approved Phase 1 design spec (§ references in code point here)
└── progress.md           # Milestone log — READ THIS for full Phase 3 history & next items
```

## Current State (2026-06-09)
- **Phases 1-3 COMPLETE.** Phase 2 (OS plumbing) locked & live-verified. Phase 3 (agent brain) shipped through Milestone 8: **the agent autonomously completed its first goal** — "Leave the bedroom by going downstairs" in 8 steps (session 6, `runs/agent_20260609_201254`). 129 unit tests green. Six live sessions logged in `runs/` with full flight-recorder traces.
- **Model/serving:** oMLX server on `localhost:8000` (oMLX.app), model `gemma-4-12B-it-OptiQ-4bit` pinned in `.env` with a real `LLM_API_KEY` (server 401s without it). `PAYLOAD_FORMAT=raw_b64`. ~5-8s/step. The e4b-8bit model is inadequate (misreads scenes); qat-6bit/mxfp8 variants also hosted.
- **Run a session:** `.venv/bin/python agent.py --goal "..." --max-steps 15 --scratchpad runs/sessionN_scratchpad.md`. One-step live smoke: `scripts/verify_agent_vision.py`. Reset/boot mGBA: launch `/opt/homebrew/bin/mgba -3 "<ROM in ~/Downloads>"`, wait ~14s, then START, A, A (2s settles), check frame — if on the CONTINUE screen press A again, then B to clear. Save = player "LLM" on the bedroom rug.
- **Hard-won agent-design lessons (don't relearn these):**
  - The model's grid-cell reads for distant objects follow its PRIORS, not the frame (claimed stairs at I2 when at F3). Landmark-conditioned routes in `config/game_knowledge.md` (keyed to things it reliably sees, e.g. the wall poster) beat coordinate trust.
  - MOVEMENT FEEDBACK (frame_change_from_prev vs M2 thresholds: <1.5% blocked, >15% walked) is the agent's proprioception; a dialogue box covers ~26% and fakes a "step" — `detect_text_box` overrides the interpretation.
  - Pressing A right after a dialogue closes re-examines the sign you face (infinite loop; ate 11/20 steps in session 5). Prompt forbids it.
  - Goal text phrasing leaks into behavior: "stairs in the top-right" caused 60 steps of up/right fixation. Keep goals neutral; geometry belongs in game_knowledge.md.
- **Next up (Milestone 8 open items):** goal-completion detection (model declares success → loop terminates; likely a `goal_complete` field — a deliberate §4.2 schema change), warp-tile awareness (session 6 accidentally re-took the stairs up after succeeding), NPC interaction (Mom blocks paths downstairs). Then Phase 4 (Windows/Linux backends).
- **Environment quirks:** macOS 26 Tahoe = 32pt title bar (`.env` pins `AGENT_MACOS_TITLEBAR_POINTS=32`); Screen Recording + Accessibility both granted; mGBA at `-3` on 2x Retina = 1440x1024px frames. Python 3.12.4, venv at `.venv/`; run tests with `.venv/bin/python -m pytest tests/`; TDD-first is the project convention (tests before implementation, watch them fail).