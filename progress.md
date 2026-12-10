# Project Progress Checklist

## Phase 1 — Architecture
- [x] `ARCHITECTURE.md` design specification drafted, reviewed, and approved (2026-06-09)

## Phase 2 — OS-Level Plumbing (no AI) ✅ 100% COMPLETE, VERIFIED & LOCKED (2026-06-09)
### Milestone 1 — Capture Isolation ✅ COMPLETE (verified live 2026-06-09)
- [x] `requirements.txt` with PEP 508 platform markers (§3.1)
- [x] `config/` settings loader (defaults < `.env` < `AGENT_*` env vars)
- [x] `core/capture/base.py` — `BaseCapture`, `WindowGeometry`, crop math, upscale-then-grid preprocessing (§2.1)
- [x] `core/capture/macos.py` — `QuartzCapture` (CGWindowListCreateImage + `screencapture` fallback)
- [x] `core/capture/__init__.py` — lazy-import platform factory (§3.1)
- [x] Unit tests: 15 passed (crop math, grid overlay, config coercion) — TDD, CI-safe
- [x] `scripts/verify_capture.py`: 5/5 automated checks against live mGBA + FireRed
- [x] Visual confirmation: pixel-perfect 240x160 viewport, sharp A1–O10 grid labels
- [x] Found & fixed live: macOS 26 draws 32pt chrome → pinned in `.env`

### Milestone 2 — Input Injection ✅ COMPLETE (verified live 2026-06-09)
- [x] `core/input/base.py` — `GBAButton`/`AgentAction` enums, `InputTiming`, `ACTION_TIMING` table (§2.2)
- [x] `config/keymap.toml` — central GBA→keyboard mapping (mGBA defaults)
- [x] `core/input/macos.py` — `QuartzInput` via CGEventPost + AppKit focus
- [x] `core/input/__init__.py` — platform factory (loads + validates keymap)
- [x] Unit tests: 15 new (timing table, keymap, execute semantics) — 30 total green
- [x] `scripts/verify_input.py` + live sequence: 100ms RIGHT turned in place (0.3% px diff),
      300ms RIGHT stepped exactly one tile (44% px diff); FACE_LEFT/MOVE_LEFT via
      ACTION_TIMING returned the player to the start frame (pixel-symmetric diffs)
- [x] macOS Accessibility permission granted & verified live (no terminal restart needed)
- [x] Bonus: menu navigation (Start/A/B) through pause menu + bag proven live

### Notes from live M2 run
- Default ACTION_TIMING values validated as-shipped: 60-100ms = turn only, 280-300ms = one tile
- Tap → ~0.3% viewport pixel change (sprite redraw); step → 30-44% (camera scroll):
  M3's verify_roundtrip.py asserts MOVE >15% and round-trip net <5%

### Milestone 3 — Closed Loop ✅ COMPLETE (verified live 2026-06-09)
- [x] `frame_change_ratio()` in `core/capture/base.py` — TDD'd pixel-diff helper (5 new tests, 35 total green)
- [x] `scripts/verify_roundtrip.py`: capture → MOVE_RIGHT via input manager → capture,
      >15% diff asserted; MOVE_LEFT restore asserted; net change <5% asserted
- [x] Live run 3/3: step 30.4% / return 30.4% / net 0.3% — player restored to start tile

## Phase 3 — Agent Brain ✅ COMPLETE (2026-06-09)
### Milestone 4 — LLM parsing engine ✅ COMPLETE (2026-06-09)
- [x] `core/llm/schema.py` — `ActionCommand` / `AgentResponse` (§4.2): strict `AgentAction`
      enum binding, `repeat` bounded 1..10, `scratchpad_update` required-but-nullable
      per blueprint, `fallback_response()` WAIT no-op (§4.4)
- [x] `core/llm/client.py` — `LLMClient` + `LLMConfig.from_env()` (LLM_API_URL /
      LLM_API_KEY / LLM_MODEL_NAME / PAYLOAD_FORMAT; real env beats `.env`, same
      precedence as AGENT_*); `payload_format` knob: `image_url_b64` | `raw_b64` (§4.1)
- [x] `core/llm/parse.py` — strip_markdown_fences → extract_first_json_object
      (balanced-brace, string-safe) → json.loads → model_validate (§4.3);
      `chat_with_retry` 3-attempt corrective loop feeding the exact validation error
      back as a user turn, WAIT fallback on exhaustion; `ChatResult` carries
      raw_response / retries / validation_errors for the §4.5 flight recorder
- [x] `tests/test_llm.py` — 40 new tests (TDD, CI-safe, no live model): §6 fixture
      corpus (fenced JSON, prose-wrapped, truncated, invalid enum), retry
      recovery/exhaustion/no-mutation, payload shaping per format, httpx.MockTransport
      client tests — **75 total green**
- [x] Live smoke: `LLMConfig.from_env()` reads project `.env` (raw_b64 + gemma model);
      client surfaced a live oMLX HTTP failure cleanly as `LLMError`
- [x] oMLX on :8000 enforces a real API key (placeholder got 401) — real key now
      pinned in machine-local `.env`; live text round-trip verified (2026-06-09)

### Milestone 5 — Agent loop & live vision round trip ✅ COMPLETE (2026-06-09)
- [x] `core/memory/scratchpad.py` — §5 markdown scratchpad: Current Goal / Sub-goal
      Stack / Notes / Recent Steps; `read()` verbatim for prompts, `update(patch)`
      (bare text → capped note, `## `-headed patch → section rewrite), loop-owned
      `record_step()` ring buffer, persists across sessions
- [x] `core/prompt/builder.py` — system prompt with action vocabulary generated
      from the AgentAction enum (can't drift), grid semantics, scratchpad patch
      rules, JSON-only response contract; `image_to_b64` bare PNG b64 (wire
      shaping stays in the client's payload_format knob)
- [x] `agent.py` — §1 sequential loop: capture → preprocess → prompt → infer →
      validate/retry → act; asyncio strictly for inference timeout → WAIT fallback
      (§8 note 4); §4.5 trace.jsonl flight recorder + per-step PNG pairs;
      CLI: --max-steps / --goal / --scratchpad / --inference-timeout
- [x] Unit tests: 31 new (scratchpad semantics/persistence, prompt content,
      loop order, flight record, timeout fallback) — **106 total green**
- [x] `scripts/verify_agent_vision.py` — single LIVE iteration, all layers real
- [x] **LIVE RUN 3/3 PASSED (2026-06-09):** Gemma (e4b @ oMLX, raw_b64) returned
      valid JSON on the FIRST attempt (0 retries, 3.2s), chose MOVE_RIGHT x1,
      input backend executed it, post-action diff 30.4% = exactly the one-tile
      camera-scroll signature from M2 empirics. Full §4.5 record + PNGs in
      `runs/verify_agent_vision_20260609_191134/`
- Note: model misread the bedroom as "grassland" — plumbing is proven; VLM scene
  accuracy (prompt tuning, model size, upscale factor) is the next frontier
- [x] **Model A/B (2026-06-09), same save/position/goal:** `gemma-4-12B-it-OptiQ-4bit`
      (now pinned in `.env`) vs e4b-8bit. 12B: correctly read "starting room, likely
      a bedroom… door and basic furniture" (e4b said "grassland"), 0 retries, used the
      `## Notes` sectioned scratchpad patch correctly, 5.1s vs 3.2s latency (~1.6x).
      Chose MOVE_UP x2 into the console/wall → 0.0% diff, caught by the smoke test's
      blocked-path hint — precise tile-level spatial grounding is the remaining gap.
      Server also hosts qat-6bit / mxfp8 variants if quality needs another notch.
      Run: `runs/verify_agent_vision_20260609_192739/`

### Milestone 6 — Closed-loop proprioception (2026-06-09)
- [x] `frame_change_from_prev` computed each step (prev vs current viewport) and
      injected as a MOVEMENT FEEDBACK user-turn line (">15%/tile = walked,
      <2% = blocked"); logged in trace.jsonl; 9 new tests — **115 total green**
- [x] Anti-parroting prompt rules (coordinates are STALE, re-derive per frame;
      repeated action = blocked → change direction); system-prompt example swapped
      off the stairs/bedroom scenario; record_step excerpts cut at word boundaries
- [x] **A/B sessions, same save/goal ("go downstairs"), 15 steps each:**
      Session 1 (no feedback, `runs/agent_20260609_192933`): parroted "stairs at
      J3" all 15 steps, ground into walls for the last 8, ended right of stairs.
      Session 2 (feedback, `runs/agent_20260609_193754`): fresh observations each
      step, explicitly reasoned about blocks ("MOVE_RIGHT failed, indicating a
      wall"), 7 successful tile-moves incl. recovery detour (MOVE_DOWN), ended
      directly LEFT of the staircase. Neither found the exact warp-entry tile —
      1-tile-scale spatial resolution is the remaining gap (next levers: upscale
      4x, more steps, perpendicular-detour tactic in prompt).

### Milestone 7 — Game knowledge prompt + the dialogue-box discovery (2026-06-09)
- [x] `config/game_knowledge.md` (content, not code) injected as a GAME KNOWLEDGE
      system-prompt section: warp mechanics, visual conventions, game-start context;
      `load_game_knowledge()` + `build_prompt(game_knowledge=)`; 4 new tests —
      **119 total green**
- [x] Stair geometry verified by manual diagnostic: from the corner tile the route
      is LEFT → UP onto the mat → LEFT onto the stair-top tile (the warp); the mat
      itself is decorative. Entry requires moving LEFT — away from "top-right".
- [x] Sessions 3 & 4 (knowledge enabled, `runs/agent_20260609_194652` /
      `..._195200`): efficient cross-room navigation, but the agent still never
      pressed MOVE_LEFT near the stairs (goal-direction fixation) and never warped.
- [x] **Flight-recorder find (session 4):** an "It's…" dialogue box opened
      mid-session and toggled across steps 8-15. A text box covers ~26% of the
      frame — indistinguishable from a tile-step by the pixel-ratio heuristic — so
      MOVEMENT FEEDBACK reported successful moves while the player was pinned by
      the box. The model never mentioned the box in its observations.
- [x] Next: text-box detector in the capture layer feeding "A DIALOGUE BOX IS
      OPEN — use PRESS_A/B" into the feedback line → shipped in Milestone 8

### Milestone 8 — 🏁 FIRST AUTONOMOUS GOAL COMPLETION (2026-06-09)
- [x] `detect_text_box()` in core/capture (white-band heuristic): 8/8 against real
      session-4 frames; agent feedback now reports "DIALOGUE BOX OPEN — PRESS_A/B"
      and suppresses fake movement readings; `text_box_open` in trace.jsonl
- [x] NAVIGATION PROCEDURE in system prompt (target cell vs H5/H6, letter/number
      comparison → direction); goal text de-anchored (no more "top-right")
- [x] Session 5 (`runs/agent_20260609_200714`): box detection worked (model saw
      boxes, pressed A, knew movement was locked) and the NAVIGATION PROCEDURE
      fired ("stairs at I2: I > H → RIGHT") — but on a hallucinated cell (stairs
      actually at F3), and the poster A-loop ate 11/20 steps
- [x] Post-dialogue rule (A after a box closes re-examines the sign you face);
      landmark-conditioned route in game_knowledge.md keyed to the wall poster
      the model reliably sees — **129 tests green**
- [x] **Session 6 (`runs/agent_20260609_201254`): goal "Leave the bedroom by going
      downstairs" ACHIEVED in 8 steps.** First MOVE_LEFTs in 6 sessions (steps 2,
      4, 7); step 7 executed the exact route LEFT→UP→LEFT and warped; step 9
      observation: "I am downstairs… my mother is standing in front of me."
      Steps 9-15 navigated downstairs around Mom, then accidentally re-took the
      stairs back UP (~step 14) — no goal-completion termination exists yet.
- Key lesson for the next room: the model's grid-cell reads for distant objects
  follow its priors, not the frame (claimed stairs at I2 when they sat at F3);
  landmark-conditioned routes + proprioception beat coordinate trust.
- [ ] Next: goal-completion detection (model declares success → loop stops),
      warp-tile awareness (don't re-enter stairs), NPC interaction (Mom)

### Milestone 9 — Autonomous goal-setting: Planner/Actor split (2026-06-09/10)
- [x] Research-autonomy phase shipped per `docs/superpowers/specs/2026-06-09-autonomous-goal-setting-design.md`
      (plan: `docs/superpowers/plans/2026-06-09-autonomous-goal-setting.md`), built task-by-task with
      subagent implement→spec-review→quality-review loops. **227 tests green** (was 129). Repo now under git.
- [x] Actor: `goal_status` (§4.2 schema change: in_progress|complete|stuck) + prompt rules (complete
      needs visible evidence; one blocked step ≠ stuck)
- [x] Loop-owned `GoalLifecycle` (core/goals): budgets 10..80 clamped, 5-step churn hysteresis,
      stall escalation after 3 consecutive failures — triggers, never strategy
- [x] Planner (core/goals/planner.py + core/prompt/planner.py): event-driven (complete/stuck/budget/
      cold-open/resume), sees scratchpad + last 5 observations + current frame (awareness-only rule),
      ZERO story facts in prompt; reuses §4.3/§4.4 parse-retry with `PlannerResponse`; neutral-phrasing
      lint (pydantic validator bans grid cells + screen directions) feeds the corrective loop
- [x] Scratchpad ownership: only `## Notes` actor-writable (hijacks dropped + logged in trace);
      planner-owned `## Current Goal`/`## Sub-goal Stack` + append-only `## Milestones` journal
- [x] Mechanics-only `game_knowledge.md` (solution knowledge deleted; battle/save/blackout manual added;
      guard test bans VERIFIED/Oak/Pallet/route names from ever returning)
- [x] Unattended chassis: save-state checkpoints (`[hotkeys]` 8/7 via mGBA qt.ini `[shortcutKey]`
      quickSave.1/quickLoad.1) + checkpoint.json manifest + `--resume`; watchdogs (frozen-frame 10×<0.1%,
      LLM backoff 30s→600s, emulator relaunch, `--max-wallclock`); `scripts/report_run.py` digest
- [x] **LIVE (2026-06-10): cold-open planner smoke PASSED** — fresh pad, zero story facts, Gemma produced
      "Speak to Professor Oak to receive the first Pokémon" + 4 sane subgoals, 0 retries
      (`scripts/verify_planner.py`). Save-state round-trip PASSED (44.3% walk / 0.5% restore).
- [x] **Session 7 (`runs/agent_20260609_232206`): first fully autonomous session** — no `--goal`.
      Cold-open goal "Obtain the first Pokémon from Professor Oak" (budget 30); 30 steps, 0 retries;
      budget exhausted → planner re-planned "Select a starter Pokémon". All goal mechanics worked.
- **KEY RESEARCH FINDING — goal-entity leakage into perception:** the player never left the bedroom,
  but from step 1 the actor reported "I am in Professor Oak's laboratory" and by step 15 a fully
  hallucinated starter-selection menu (Bulbasaur/Charmander/Squirtle), ignoring 0.0% frame-change
  feedback on every PRESS_A. The goal text naming a story entity (Oak) collapsed the 12B's perception
  into its priors — the phrasing lint blocks coordinates/directions but not entities. Sessions 1-6
  taught "goal phrasing leaks into behavior"; session 7 teaches "goal ENTITIES leak into PERCEPTION."
- [x] Next: perception-anchoring (actor describes the frame before reading the goal? entity-free goal
      phrasing? Verifier from spec Approach C?), then the first overnight run (`--max-wallclock 8`,
      needs `AGENT_ROM_PATH` in .env) → **shipped in Milestone 10**

### Milestone 10 — Perception anchoring: the hallucination fix (2026-06-10)
- [x] Three-layer anti-hallucination stack, A/B-tested against session 7's exact conditions
      (same save, no `--goal`, 30 steps) — **239 tests green**:
      1. `detect_ui_overlay()` (white-fraction ≥10% at luma ≥220; calibrated on real session frames:
         no-UI 3.2-6.3%, dialogue 22-25%) + **SCREEN CHECK feedback assertion** — when nothing is
         detected the prompt states "no dialogue box and no menu is open … it is NOT real" (the
         detect_text_box override pattern, applied to absence)
      2. OBSERVATION DISCIPLINE in the actor prompt: describe from the image alone; goal entities
         FORBIDDEN in observation unless visibly on screen; SCREEN CHECK is ground truth
      3. Entity-light goal rule in the planner prompt: no character/place names in `next_goal`
         (names stay in `situation_summary`)
- [x] **Session 8 A/B (`runs/agent_20260610_001833`):** planner emitted the entity-free goal
      "A starter Pokémon is in your party"; ZERO hallucinated menus/dialogues in 30 steps (vs 15
      straight steps of fabricated starter menu in session 7); by step 27 the actor wrote "an NPC
      in a white coat" instead of inventing identities. Remaining failure: scene misclassification
      ("laboratory interior"; the white BED read as a white-coated scientist) — a vision limit,
      not goal leakage.
- [x] **4x upscale fixes scene classification (session 8 probe → default).** At 3x the 12B read the
      bedroom as a lab; at `AGENT_UPSCALE_FACTOR=4` (960x640 to the encoder) it produced accurate
      generic reads ("interior of a small building, wooden floor") at unchanged ~6-8s latency.
      `upscale_factor` default changed 3 → 4.
- [x] **Session 9 (`runs/agent_20260610_002616`, 4x + full stack): best autonomous navigation yet.**
      Accurate observations all 30 steps, real dialogues only, SCREEN CHECK echoed back ("No
      dialogue or menu is open"), and from step 14 it tracked "a door at J3" (the actual stairwell)
      and navigated to **one tile from the staircase warp** — with mechanics-only knowledge, no
      routes. Sessions 1-5 failed this WITH route hints; session 6 needed a hand-authored route.
      Goal still incomplete in 30 steps (warp-entry sidestep remains the gap, as in sessions 1-6).
- [ ] Next: longer-budget run to see if it takes the stairs + leaves the house; 26B-A4B model A/B
      (better tile-level grounding?); first overnight run (`--max-wallclock 8`, AGENT_ROM_PATH in .env)

### Milestone 11 — Repository hardening: parse corpus, chassis tests, Phase 4 baselines (2026-06-10)
TDD-first across three tracks; **286 tests green, zero warnings** (was 239).
- [x] **Parse corpus bulletproofed** (`tests/test_llm.py`, 69 tests): deeply nested arrays,
      escaped-JSON string values (incl. trailing-backslash strings, brackets/braces inside strings),
      objects split across lines with trailing whitespace + CRLF variants — all pinned as regressions.
      One real gap found and fixed: **double-encoded replies** (the whole object arriving as ONE JSON
      string, `"{\"observation\": …}"`) inverted the balanced-brace scanner's string tracking and read
      as "truncated". New §4.3 pipeline stage `undouble_encoded_json()` peels the outer layer; leading
      quoted prose is not mistaken for it. `core/llm/parse.py` at **100% coverage** (pytest-cov added).
- [x] **Frozen-frame watchdog extracted to the chassis**: `FrozenFrameWatchdog` (threshold 0.1%,
      limit 10) moved from inline agent.py logic into `core/runner/supervisor.py`; agent.py delegates.
      8 unit tests: threshold boundary (≥0.1% is alive), box/UI frames never accumulate, None resets,
      streak clears after raising (post-relaunch counts fresh).
- [x] **Backoff ladder + checkpoint serialization loop pinned** (`tests/test_runner.py`, 35 tests):
      LLM failures climb 30→60→120→240→480→600→600 (recorded via monkeypatched sleep, never slept);
      success resets to 30; failed relaunches climb the same ladder; successful relaunch retries
      without sleeping. Manifest: atomic write (no .tmp leftovers), survives manager restart,
      latest-wins restore, zero-padded snapshots, milestone resets the interval, skipped checkpoint
      (hotkey failure) retries and recovers.
- [x] **Phase 4 Windows baselines** (`tests/test_windows_stubs.py`, 15 tests): `core/capture/windows.py`
      `DXGICapture` + `core/input/windows.py` `ScancodeInput` — NotImplementedError stubs whose
      docstrings carry the full implementation map (dxcam DXGI Desktop Duplication region-grab,
      `PrintWindow(PW_RENDERFULLCONTENT)` fallback for the BitBlt black-frame problem, per-monitor-v2
      DPI awareness; `SendInput` + `KEYEVENTF_SCANCODE` with the DIK scancode table incl. extended
      arrow keys, `pydirectinput.PAUSE = 0`, AttachThreadInput focus workaround). Factories route
      win32 per §3.1 (lazy imports); ABC abstract surfaces pinned; keymap validation runs for real
      in the stub constructor.

### Milestone 12 — Benchmark hardening: attribution, scroll proprioception, world map, scoring (2026-06-10)
TDD-first per `docs/superpowers/plans/2026-06-10-benchmark-hardening.md`; **336 tests green** (was 286).
- [x] **Run attribution:** `build_session_header()` writes a `type: session` record as trace.jsonl
      line 1 — model, api_url, payload_format, temperature, max_tokens, upscale_factor, map_memory,
      sha256-12 hashes of both system prompts + game_knowledge + ACTION_TIMING, resumed flag.
      Sampling pinned: `LLM_TEMPERATURE`/`LLM_MAX_TOKENS` (defaults 0.7/1024) set on every payload
      (caller gen_kwargs still win). `report.py` step filter narrowed to `type == "step"`.
- [x] **Scroll estimation** (`core/capture/scroll.py`): ±3-tile alignment search over prev/current
      raw viewports (NEVER the grid frame) → exact tile displacement; nearest-first candidates with
      strictly-better wins so uniform frames resolve to (0,0); best-residual > 20% = scene change.
      Movement feedback now reports "moved you N tile(s) DIRECTION" / "did NOT move" from pixels.
- [x] **WorldTracker** (`core/memory/world_map.py`): dead-reckoned per-room visited/wall sets fed by
      scroll estimates + blocked single-direction MOVE batches; rendered as a screen-aligned 15x10
      MAP MEMORY block in the actor prompt (P at H5, # bumped wall, . walked, ? unknown);
      `AGENT_MAP_MEMORY=0` disables (benchmark Tier 0). Map is advisory: a step landing on a
      dialogue trigger is not scroll-measured (documented drift case).
- [x] **Room-transition events:** unmatched scroll → `world_event` trace record + loop-journaled
      milestone ("entered a new area (room N)") + planner consult via new `PlanTrigger.ROOM_CHANGED`
      (gated by the 5-step churn hysteresis); planner now journals `milestone_note` on ANY trigger
      (a room change can complete a goal), prompt MILESTONES rule updated accordingly.
- [x] **Detector hardening:** `detect_ui_overlay` requires whole-frame white ≥10% AND a contiguous
      4x2-cell solidly-white block — bright scattered floors / white furniture can no longer fake
      "a menu is open" (which froze movement AND blinded the frozen-frame watchdog). Validated
      against 40 real session frames (no-UI: 0-1 white cells; dialogue: 38-39 cells + block).
      `scripts/calibrate_detectors.py` prints per-frame metrics (+ `--live`) for re-pinning
      thresholds on unseen scene types (battles, naming screen, Pokémon Centers) before overnight runs.
- [x] **Checkpoint verification:** `CheckpointManager(savestate_path=…)` polls the `.ss1` mtime
      after the savestate hotkey (2s budget); unchanged file = skip + retry next interval, same
      policy as a failed press. `AGENT_SAVESTATE_PATH` setting; legacy behavior when unset.
- [x] **Benchmark:** `BENCHMARK.md` — declared tiers (0 pixels-only / 1 +map memory / 2 future
      RAM-assisted), standard protocol (standard save, fixed budget, pinned sampling, 3 runs,
      header required), scoring rubric (mechanical rows: room transitions + planner-confirmed
      completions; story rows adjudicated from journal + PNGs). `core/runner/scoring.py` +
      `scripts/score_run.py` compute the mechanical score from any trace.
- Behavior change pinned in tests: planner `milestone_note` is now journaled even when the trigger
  was not goal-complete (`test_milestone_note_journaled_even_when_not_completed` replaces
  `test_not_completed_writes_no_milestone`).
- [x] **LIVE VALIDATION (2026-06-10, sessions 10-11 + deterministic probes) — 340 tests green:**
      - Boot-from-CLI + savestate round trip + `relaunch_emulator()` recovery path all verified live
        (mGBA died mid-session once; relaunch respawned it and loaded slot 1 cleanly).
      - Checkpoint `.ss1` mtime verification confirmed against the real mGBA savestate
        (`AGENT_ROM_PATH`/`AGENT_SAVESTATE_PATH`/`AGENT_EMULATOR_CMD` now pinned in `.env`).
      - Session 10 (15 steps): header ✓, scroll telemetry ✓, ROOM_CHANGED planner consult fired ✓,
        score_run gave 3 mechanical points — **but the two "room transitions" were FALSE: the
        capture caught the camera 13px mid-scroll** (a 280ms hold can start a second step the
        120ms settle didn't cover), which no tile-quantized alignment explains. Bonus find: the
        agent located the bedroom PC and withdrew the Potion via real menus (box/ui flags all real).
      - **Fix (TDD, pinned on per-pixel-noise worlds):** coarse miss now falls through to a full
        pixel-resolution refinement that snaps in-flight offsets to the tile being entered
        (~0.9s, only on coarse-miss steps); MOVE settle 120→300ms so a step begun at key-release
        completes before capture. Replaying session 10's frames through the fix: steps 5→6/6→7
        recover (0,±1) at 1% residual.
      - Deterministic d-pad probe after the fix: 5/5 batches matched at 1-2% residual, zero false
        scene changes, world map renders the walked row correctly. Real finding: **MOVE_X x2
        sometimes walks 3 tiles** (held-key buffering) — the estimator reports the truth, which is
        the design; per-repeat hold tuning is a future nicety.
- [x] **Sessions 12-17 (2026-06-10/11): the 30-minute-run campaign.** Each session died on a NEW
      failure mode; each got a mechanical fix (see commits):
      - S12: corner-stuck pressing A at a phantom NPC → wall inference on mixed batches, fruitless-A
        assertion, MOVEMENT_STUCK trigger, role-word goal lint.
      - S13: top-right corner + 2 false "hung emulator" relaunches → void tiles pre-marked as map
        walls; START liveness probe before relaunch.
      - S14: 67 A-presses on the bedroom NES (real text each time) → examined-tile memory ('o' on
        the map), same-text assertion, INTERACTION_LOOP trigger.
      - S15 (201 steps, score 3): LEFT THE BEDROOM autonomously at step 101 (project first), then
        relapsed: 100 steps navigating a hallucinated "grassy outdoor path" (= rug/floor/stairwell)
        → INDOOR SCENE CHECK from void cells; warp fades bridged (one warp = one transition).
      - S16: model A/B aborted — `26B-A4B-qat-mxfp4` crashes oMLX on prompts >~800 tokens
        (deterministic; TurboQuant additionally breaks vision; works via image_url content parts
        only), `12B-qat-6bit` crashes intermittently (10 drops/12 min). OptiQ-4bit: 0 drops ever.
      - S17 (207 steps, OptiQ + full stack): **ZERO hallucinated-scene steps (was 100/201)**,
        accurate indoor reads all run, reached the ground floor and spent ~150 steps hunting the
        front door (never stepped on the exit mat). 0 retries, 0 false relaunches.
- [ ] Known next gaps (S17 evidence): loadstate is unverified (session start positions can drift —
      benchmark protocol hole); scroll MATCH_MAX_RESIDUAL=0.20 is brittle in NPC-busy rooms (one
      false transition at 47% residual downstairs); warp oscillation (5 transitions in 17 steps —
      the just-arrived-through warp tile should be marked on the fresh room map); door-mat warp
      entry remains the navigation wall (as in sessions 1-9, one room further along).
- [x] **Session 18 (2026-06-11): FIRST OVERNIGHT RUN — 3,260 steps, 8h00m, zero crashes.**
      `runs/agent_20260611_011017`. Chassis fully validated: latency flat p50 7.2s/p99 11.4s across
      all 8 hours, 2 parse retries total, 65 checkpoints, no relaunches. **EXITED THE HOUSE into
      Pallet Town at step 1555** (project first). Two dominant failure modes ate the run:
      - Steps 1-1555 (~3.8h): bedroom↔downstairs bounce — every stair transit allocated a fresh
        room number (rooms 2-30 for the same two rooms), wiping MAP MEMORY each time.
      - Steps 1556-3260 (~4.2h, 52% of run): START-toggle menu loop. `detect_ui_overlay` fired on
        EVERY outdoor frame (house siding = 5x3 white-cell block at the old luma-220 gate; 36.6%
        frame white vs 10% gate — calibration corpus was indoor-only). The withheld SCREEN CHECK
        absence assertion licensed the 12B to hallucinate a pause menu onto clean overworld frames;
        each START press then really opened/closed one (fc≈0.38 every frame defeated the frozen-
        frame watchdog; interaction_loop only watched A-presses). 1,434 START presses; the planner
        re-issued menu-named goals through 170 consecutive budget_exhausted consults; 65 checkpoints
        saved, zero restored.
- [x] **Milestone 13 (2026-06-11): session-18 fixes + Ollama cloud backend. 407 tests green
      (was 340).**
      - **Cloud model**: `.env` now points at Ollama cloud (`https://ollama.com/v1`,
        `gemma4:31b`, `image_url_b64` — zero client code needed). Live-verified: 3.9-4.1s/step
        (vs 7.2s local 12B), parses through §4.3, and reads the session-18 trap frame correctly
        ("no menu or dialogue box is open"). `LLMClient.chat` now retries transient 429/502/503
        with backoff (honours Retry-After; 500 stays fatal) — free tiers rate-limit agent loops.
      - **`detect_ui_overlay` recalibrated on session-18 frames**: `UI_WHITE_LUMA` 220→250. Real
        mGBA menu/dialogue interiors are luma 255; Pallet siding tops out ≤251. Sweep: outdoor
        false positives 38/38→0/38, dialogue 40/40, menus 2/2, clean indoor 0/54.
      - **SCREEN CHECK is now symmetric** (`UI_OPEN_CHECK_LINE`): when the detector fires, the
        prompt asserts a menu IS open (navigation guidance included) instead of silently dropping
        the absence guardrail; prompt rule 4 covers both directions.
      - **Room re-identification** (`WorldTracker`): rooms fingerprinted by entry-frame per-cell
        mean luma (`ROOM_MATCH_MAX_DIFF=2.0`; measured: same-door re-entries ≤0.1, different rooms
        ≥4.8). Same-door re-entry restores the room's map (visited/walls/examined) with the player
        on its entry tile; different-door entries get fresh numbers (bounded by doors, not
        transits). Replaying the 29 session-18 transitions: 29 rooms → 16, the stair-bounce rooms
        re-identified up to 6x. Journaled as "returned to a known area"; trace gains `revisit`.
      - **Menu-toggle loop trigger** (`MENU_LOOP_REPEATS=8`): consecutive START/B-only steps with
        no dialogue → `PlanTrigger.MENU_LOOP` consult.
      - **Stall escalation → checkpoint rollback** (`ESCALATION_FAILURES=6`): the same goal failing
        6 consecutive budgets presses loadstate, journals the rollback, traces a `stall_rollback`
        world_event, and consults with `STALL_ESCALATION` ("the emulator was ROLLED BACK…").
        Would have capped the 4.2h loop at ~15 min.
      - **Goal lint extended** (`UI_CHROME_RE`): menu/dialogue/pause words rejected in `next_goal`
        (the planner's "Close the pause menu" goals fed the hallucination); scratchpad Notes
        dedupe exact repeats.
- [x] **Session 19 part 1 (2026-06-11 evening, local OptiQ-4bit, ~240 steps): stopped + fixed.**
      Battery save now starts OUTDOORS (S18's agent really did save in-game). Crossed Pallet Town
      to the Route 1 banner in 51 steps, then orbited the plaza and finally soft-locked 70+ steps
      pressing A at an empty tile while hallucinating "Indoor room … a dialogue text box is open"
      — contradicting the SCREEN CHECK absence assertion verbatim every single step. Three new
      mechanical gaps found, three fixed TDD (suite 407→416):
      - **Fruitless-A streak** (`FRUITLESS_A_REPEATS=5` → `PlanTrigger.FRUITLESS_INTERACTION`):
        matched zero-displacement scroll + PRESS_A + no box opening. The pathology was invisible
        to interaction_loop (needs a box to OPEN), movement_stuck (needs MOVEs), menu_loop (START/B).
      - **Escalation starvation** (`ESCALATION_CONSULTS=10`): the planner rephrased the goal every
        ~5 failures ("starter" → "Exit the current room" → "You are standing in an empty room" —
        the last one absorbed the actor's indoor hallucination), resetting failures_on_goal each
        time; the rollback could never arm. Failure consults now ALSO count across goal changes;
        only goal completion (or the escalation itself) resets that streak.
      - **UI frames minted fake transitions** (S19 step 17): a busy-scene scroll mismatch set the
        pending flag, the menu opened (estimation skipped, pending SURVIVED, the menu frame became
        the anchor), and the menu-closed frame "confirmed" a fake room. UI/box frames now clear
        `_transition_pending` and never become scroll anchors.
- [ ] **Deferred (diagnosed, not fixed): held-anchor self-confirmation in repeat-texture corridors**
      (S19 steps 63-64): a misread WALK (3-tile move through the tree corridor, best alignment
      residual 0.54 > 0.20 gate) sets pending; the HELD anchor guarantees the next comparison
      mismatches identically (same displacement still present) → fake room confirmed. NOTE for the
      implementer: comparing the confirm frame against the INTERMEDIATE frame does NOT discriminate
      — a real warp's destination frames also match each other (see
      test_scene_change_writes_world_event_and_milestone: f2→f3 match (1,1) is a REAL warp). The
      discriminator must use the commanded MOVE batch: suspected mismatch whose best-alignment
      displacement ≈ the commanded displacement (±1 for held-key buffering) is a walk, not a warp.
- [ ] Next: S19 part 2 relaunch (fix stack live); overnight re-run on gemma4:31b cloud; A/B vs
      local OptiQ-4bit on the BENCHMARK.md rubric; verify loadstate drift (now load-bearing for
      stall escalation); door-mat warp entry navigation.

## Phase 4 — Other Platforms (baselines stubbed — Milestone 11)
- [x] Windows backend stubs + §3.1 factory routing + ABC contract tests (Milestone 11)
- [ ] Windows backends (dxcam / pydirectinput) — implement against the stub docstring maps
- [ ] Linux X11 + Xvfb headless backends
