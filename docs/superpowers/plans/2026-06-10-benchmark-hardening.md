# Benchmark Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make runs attributable and comparable (session config header, pinned sampling), replace the scalar pixel-diff with true scroll estimation feeding a harness-built per-room tile map with mechanical room-transition milestones, harden the UI detector and checkpoint verification, and ship a scoring rubric + benchmark tier doc.

**Architecture:** All five improvements stay on the existing "mechanical scaffolding around an untrusted model" line. Scroll estimation and the world map are vision-pure (pixels only, no RAM reads); room transitions become loop-owned milestone events that can consult the planner; everything lands in `trace.jsonl` for the flight recorder and the new scorer.

**Tech Stack:** Python 3.12, PIL (no numpy — alignment search over tile-quantized shifts), pydantic, pytest. Venv at `.venv/`; run tests with `.venv/bin/python -m pytest tests/`. TDD-first is the repo convention.

**Working state when this plan was written:** 286 tests green at commit `7ca1697`.

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `config/settings.py` | modify | new `map_memory`, `savestate_path` settings |
| `core/llm/client.py` | modify | `temperature`/`max_tokens` in `LLMConfig`, pinned into every payload |
| `agent.py` | modify | `build_session_header()`, session trace record, scroll/world integration, wiring |
| `core/goals/report.py` | modify | step filter must be `type == "step"` (new record types exist now) |
| `core/capture/scroll.py` | create | `ScrollEstimate`, `estimate_scroll()` — tile-quantized alignment search |
| `core/capture/__init__.py` | modify | export scroll API |
| `core/memory/world_map.py` | create | `WorldTracker` — dead-reckoned per-room visited/wall map + screen-aligned render |
| `core/memory/__init__.py` | modify | export `WorldTracker` |
| `core/goals/lifecycle.py` | modify | `PlanTrigger.ROOM_CHANGED`, `note_world_event()`, context text |
| `core/goals/planner.py` | modify | journal `milestone_note` even when trigger wasn't goal-complete |
| `core/prompt/builder.py` | modify | `map_memory` prompt block + one TACTICS line |
| `core/prompt/planner.py` | modify | MILESTONES rule mentions room-change events |
| `core/capture/base.py` | modify | `detect_ui_overlay` shape check (contiguous white-cell block) |
| `core/runner/checkpoint.py` | modify | savestate mtime verification |
| `core/runner/scoring.py` | create | mechanical rubric scorer over trace.jsonl |
| `scripts/calibrate_detectors.py` | create | detector metrics over saved/live frames (manual tool) |
| `scripts/score_run.py` | create | CLI for the scorer |
| `BENCHMARK.md` | create | tiers, protocol, rubric table |
| `CLAUDE.md`, `progress.md` | modify | Milestone 12 record |
| Tests | create/modify | `tests/test_capture_scroll.py`, `tests/test_world_map.py`, `tests/test_scoring.py` new; additions to `test_config.py`, `test_llm.py`, `test_agent.py`, `test_goals.py`, `test_prompt.py`, `test_capture_base.py`, `test_runner.py` |

Conventions to honor in every task: tests are CI-safe (no emulator, no LLM — fakes and `httpx.MockTransport` only), commit after each green task, commit messages end with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.

---

### Task 1: Settings — `map_memory` and `savestate_path`

**Files:**
- Modify: `config/settings.py` (Settings dataclass)
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing tests** — append to `tests/test_config.py`:

```python
def test_map_memory_and_savestate_defaults(tmp_path):
    settings = load_settings(tmp_path / "missing.env")
    assert settings.map_memory is True
    assert settings.savestate_path == ""


def test_map_memory_and_savestate_override(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MAP_MEMORY", "0")
    monkeypatch.setenv("AGENT_SAVESTATE_PATH", "/tmp/firered.ss1")
    settings = load_settings(tmp_path / "missing.env")
    assert settings.map_memory is False
    assert settings.savestate_path == "/tmp/firered.ss1"
```

(Match the import style already used at the top of `tests/test_config.py` — it already imports `load_settings`.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_config.py -q`
Expected: 2 failures — `Settings` has no attribute `map_memory`.

- [ ] **Step 3: Implement** — in `config/settings.py`, inside the `Settings` dataclass:

After the `emulator_cmd` line add:

```python
    savestate_path: str = ""          # AGENT_SAVESTATE_PATH — mGBA .ss1 file; when set,
                                      # checkpoints verify its mtime advanced (spec §5)
```

After the `headless` line add:

```python
    # -- prompting / benchmark tier (BENCHMARK.md) --
    map_memory: bool = True           # render the walked/bumped tile map into the actor
                                      # prompt (Tier 1); AGENT_MAP_MEMORY=0 for Tier 0
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_config.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add config/settings.py tests/test_config.py
git commit -m "feat: map_memory + savestate_path settings (benchmark tiers, checkpoint verify)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 2: Pinned sampling — `temperature` / `max_tokens` in `LLMConfig` and every payload

**Files:**
- Modify: `core/llm/client.py`
- Test: `tests/test_llm.py` (class `TestLLMClientChat` has a `make_client(handler, **config_overrides)` helper to reuse)

- [ ] **Step 1: Write the failing tests** — add to `TestLLMClientChat` in `tests/test_llm.py`:

```python
    def test_pinned_sampling_params_in_payload(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client = self.make_client(handler)
        client.chat([{"role": "user", "content": "hi"}])
        assert seen["body"]["temperature"] == 0.7
        assert seen["body"]["max_tokens"] == 1024

    def test_caller_gen_kwargs_beat_pinned_defaults(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client = self.make_client(handler)
        client.chat([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=64)
        assert seen["body"]["temperature"] == 0.0
        assert seen["body"]["max_tokens"] == 64
```

And a from_env test in the existing config-test class/section of `tests/test_llm.py` (same placement as the other `from_env` tests, which write a tmp `.env`):

```python
def test_from_env_reads_sampling_params(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "LLM_MODEL_NAME=m\nLLM_TEMPERATURE=0.1\nLLM_MAX_TOKENS=256\n"
    )
    config = LLMConfig.from_env(env)
    assert config.temperature == 0.1
    assert config.max_tokens == 256


def test_sampling_defaults_when_unset(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL_NAME=m\n")
    config = LLMConfig.from_env(env)
    assert config.temperature == 0.7
    assert config.max_tokens == 1024
```

(If existing from_env tests guard against real environment variables with `monkeypatch.delenv`, copy that pattern.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_llm.py -q`
Expected: 4 new failures (unknown field / missing payload keys).

- [ ] **Step 3: Implement** — in `core/llm/client.py`:

Add to the `LLMConfig` dataclass after `timeout_s`:

```python
    # pinned sampling — recorded in the session header so runs are comparable
    temperature: float = 0.7
    max_tokens: int = 1024
```

In `from_env`, extend the returned `cls(...)` call:

```python
            temperature=float(get("LLM_TEMPERATURE", "0.7")),
            max_tokens=int(get("LLM_MAX_TOKENS", "1024")),
```

In `LLMClient.chat`, after `payload.update(gen_kwargs)`:

```python
        payload.setdefault("temperature", self.config.temperature)
        payload.setdefault("max_tokens", self.config.max_tokens)
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_llm.py -q`
Expected: all pass (existing payload tests assert specific keys, not exact bodies — unaffected).

- [ ] **Step 5: Commit**

```bash
git add core/llm/client.py tests/test_llm.py
git commit -m "feat: pin temperature/max_tokens in every LLM payload (LLM_TEMPERATURE/LLM_MAX_TOKENS)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 3: Session config header in trace.jsonl

**Files:**
- Modify: `agent.py` (new `build_session_header()`, `Agent.__init__` writes it), `core/goals/report.py` (step filter)
- Test: `tests/test_agent.py`

- [ ] **Step 1: Write the failing tests** — add a new class to `tests/test_agent.py`:

```python
class TestSessionHeader:
    def test_header_fields(self):
        from agent import build_session_header
        from core.llm import LLMConfig

        header = build_session_header(Settings(), LLMConfig(model="m"), "knowledge")
        assert header["model"] == "m"
        assert header["temperature"] == 0.7
        assert header["max_tokens"] == 1024
        assert header["upscale_factor"] == 4
        assert header["map_memory"] is True
        assert header["resumed"] is False
        for key in ("system_prompt_sha256", "planner_prompt_sha256",
                    "game_knowledge_sha256", "action_timing_sha256"):
            assert len(header[key]) == 12, key

    def test_knowledge_hash_changes_with_content(self):
        from agent import build_session_header
        from core.llm import LLMConfig

        a = build_session_header(Settings(), LLMConfig(model="m"), "alpha")
        b = build_session_header(Settings(), LLMConfig(model="m"), "beta")
        assert a["game_knowledge_sha256"] != b["game_knowledge_sha256"]
        assert a["system_prompt_sha256"] == b["system_prompt_sha256"]

    def test_agent_writes_session_record_first(self, tmp_path):
        agent, _, _ = make_agent(
            tmp_path, FakeChatClient([VALID_REPLY]),
            session_header={"model": "m", "temperature": 0.7},
        )
        asyncio.run(agent.step(1))
        lines = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        first, second = json.loads(lines[0]), json.loads(lines[1])
        assert first["type"] == "session"
        assert first["model"] == "m"
        assert "ts" in first
        assert second["type"] == "step"

    def test_no_header_no_session_record(self, tmp_path):
        agent, _, _ = make_agent(tmp_path, FakeChatClient([VALID_REPLY]))
        asyncio.run(agent.step(1))
        lines = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        assert json.loads(lines[0])["type"] == "step"
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_agent.py::TestSessionHeader -q`
Expected: ImportError (`build_session_header` doesn't exist) / TypeError on `session_header` kwarg.

- [ ] **Step 3: Implement** — in `agent.py`:

Add `import hashlib` to the imports. Below `load_game_knowledge` add:

```python
def _sha12(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def build_session_header(settings: Settings, config, game_knowledge: str | None,
                         *, resumed: bool = False) -> dict:
    """Run-attribution record (§4.5 extension): everything that must be known
    to compare two sessions — model + sampling, capture geometry, prompt and
    knowledge hashes, timing-table hash. Written as trace.jsonl line 1."""
    from core.input.base import ACTION_TIMING
    from core.prompt.builder import SYSTEM_PROMPT
    from core.prompt.planner import PLANNER_SYSTEM_PROMPT

    timing = json.dumps(
        {a.value: [t.hold_ms, t.post_delay_ms] for a, t in ACTION_TIMING.items()},
        sort_keys=True,
    )
    return {
        "model": config.model,
        "api_url": config.api_url,
        "payload_format": str(config.payload_format),
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "upscale_factor": settings.upscale_factor,
        "map_memory": settings.map_memory,
        "system_prompt_sha256": _sha12(SYSTEM_PROMPT),
        "planner_prompt_sha256": _sha12(PLANNER_SYSTEM_PROMPT),
        "game_knowledge_sha256": _sha12(game_knowledge or ""),
        "action_timing_sha256": _sha12(timing),
        "resumed": resumed,
    }
```

`Agent.__init__`: add keyword param `session_header: dict | None = None` (after `checkpoints`). At the end of `__init__` (after `self._frozen = ...`):

```python
        if session_header is not None:
            self._write_trace(
                {"type": "session", "ts": self._now_iso(), **session_header}
            )
```

In `main()`, pass it to the `Agent(...)` construction:

```python
        session_header=build_session_header(
            settings, config, game_knowledge, resumed=bool(args.resume)),
```

In `core/goals/report.py`, change the step filter (session/world_event records must not count as steps):

```python
    steps = [r for r in records if r.get("type") == "step"]
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_agent.py tests/test_goals.py -q`
Expected: all pass. If a `report.py` test fixture writes step records without `"type": "step"`, update that fixture to include it (the agent has always written `"type": "step"` — the fixture would be unrepresentative).

- [ ] **Step 5: Commit**

```bash
git add agent.py core/goals/report.py tests/test_agent.py tests/test_goals.py
git commit -m "feat: session config header as trace.jsonl line 1 — runs are now attributable

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 4: Scroll estimation — `core/capture/scroll.py`

**Files:**
- Create: `core/capture/scroll.py`
- Modify: `core/capture/__init__.py` (exports)
- Test: `tests/test_capture_scroll.py` (new file)

- [ ] **Step 1: Write the failing tests** — create `tests/test_capture_scroll.py`:

```python
"""Camera-scroll estimation between consecutive viewports (vision-pure
proprioception). Synthetic worlds: per-tile random colors make wrong
alignments score ~1.0 and the true alignment ~0.0."""

import random

import pytest
from PIL import Image

from core.capture import ScrollEstimate, estimate_scroll
from core.capture.base import TILE_PX


def patterned_world(seed: int = 7, tiles_w: int = 30, tiles_h: int = 24) -> Image.Image:
    rng = random.Random(seed)
    world = Image.new("RGB", (tiles_w * TILE_PX, tiles_h * TILE_PX))
    for ty in range(tiles_h):
        for tx in range(tiles_w):
            color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            world.paste(Image.new("RGB", (TILE_PX, TILE_PX), color),
                        (tx * TILE_PX, ty * TILE_PX))
    return world


def window(world: Image.Image, tile_x: int, tile_y: int) -> Image.Image:
    return world.crop((tile_x * TILE_PX, tile_y * TILE_PX,
                       tile_x * TILE_PX + 240, tile_y * TILE_PX + 160))


WORLD = patterned_world()


def test_no_motion_is_zero_and_matched():
    before = window(WORLD, 5, 5)
    estimate = estimate_scroll(before, before)
    assert (estimate.dx_tiles, estimate.dy_tiles) == (0, 0)
    assert estimate.matched
    assert estimate.residual == 0.0


def test_one_tile_right():
    estimate = estimate_scroll(window(WORLD, 5, 5), window(WORLD, 6, 5))
    assert (estimate.dx_tiles, estimate.dy_tiles) == (1, 0)
    assert estimate.matched


def test_two_tiles_left():
    estimate = estimate_scroll(window(WORLD, 5, 5), window(WORLD, 3, 5))
    assert (estimate.dx_tiles, estimate.dy_tiles) == (-2, 0)
    assert estimate.matched


def test_one_tile_down():
    estimate = estimate_scroll(window(WORLD, 5, 5), window(WORLD, 5, 6))
    assert (estimate.dx_tiles, estimate.dy_tiles) == (0, 1)
    assert estimate.matched


def test_diagonal_net_displacement():
    estimate = estimate_scroll(window(WORLD, 5, 5), window(WORLD, 6, 6))
    assert (estimate.dx_tiles, estimate.dy_tiles) == (1, 1)
    assert estimate.matched


def test_scene_change_is_not_matched():
    other = patterned_world(seed=99)
    estimate = estimate_scroll(window(WORLD, 5, 5), window(other, 5, 5))
    assert not estimate.matched


def test_uniform_frames_prefer_zero_shift():
    flat = Image.new("RGB", (240, 160), (80, 120, 80))
    estimate = estimate_scroll(flat, flat.copy())
    assert (estimate.dx_tiles, estimate.dy_tiles) == (0, 0)
    assert estimate.matched


def test_sprite_noise_tolerated():
    # one tile right, plus an "NPC" tile that changed independently
    after = window(WORLD, 6, 5).copy()
    after.paste(Image.new("RGB", (TILE_PX, TILE_PX), (255, 0, 255)), (112, 80))
    estimate = estimate_scroll(window(WORLD, 5, 5), after)
    assert (estimate.dx_tiles, estimate.dy_tiles) == (1, 0)
    assert estimate.matched
    assert estimate.residual > 0.0


def test_size_mismatch_raises():
    with pytest.raises(ValueError):
        estimate_scroll(Image.new("RGB", (240, 160)), Image.new("RGB", (120, 80)))
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_capture_scroll.py -q`
Expected: ImportError — `ScrollEstimate` not in `core.capture`.

- [ ] **Step 3: Implement** — create `core/capture/scroll.py`:

```python
"""Camera-scroll estimation: the agent's tile-accurate proprioception.

FireRed keeps the player screen-centered, so a walked tile shifts the whole
world by exactly 16 px. Instead of one scalar pixel-diff ("30% changed"),
the displacement between consecutive 240x160 viewports is recovered by
testing every tile-quantized alignment within ±MAX_SHIFT_TILES and keeping
the one with the smallest changed-fraction residual:

    matched + (0,0)      → the player did not move (turn, interaction, blocked)
    matched + (dx,dy)    → the player walked exactly that many tiles
    not matched          → no alignment explains the frames: warp, battle
                           start, or cutscene — a ROOM/SCENE TRANSITION

Runs on raw viewports (NEVER the grid-annotated frame — static labels would
pin the best alignment to (0,0)). Animated tiles and NPC motion only raise
the residual a few percent; MATCH_MAX_RESIDUAL is far above that and far
below the ~1.0 residual of a genuine scene change.
"""

from dataclasses import dataclass

from PIL import Image

from .base import TILE_PX, frame_change_ratio

MAX_SHIFT_TILES = 3        # repeat cap is 10 but FireRed walks ~2 tiles/step batch
MATCH_MAX_RESIDUAL = 0.20  # best-alignment changed fraction above this = scene change


@dataclass(frozen=True)
class ScrollEstimate:
    dx_tiles: int      # +1 = the player moved one tile RIGHT
    dy_tiles: int      # +1 = the player moved one tile DOWN
    residual: float    # changed fraction of the overlap at the best alignment
    matched: bool      # False = scene transition (warp / battle / cutscene)


def _alignment_residual(before: Image.Image, after: Image.Image,
                        dx_px: int, dy_px: int, min_luma_delta: int) -> float:
    """Changed fraction when after(x, y) is aligned to before(x+dx, y+dy)."""
    w, h = before.size
    b = before.crop((max(0, dx_px), max(0, dy_px), w + min(0, dx_px), h + min(0, dy_px)))
    a = after.crop((max(0, -dx_px), max(0, -dy_px), w + min(0, -dx_px), h + min(0, -dy_px)))
    return frame_change_ratio(b, a, min_luma_delta)


def estimate_scroll(before: Image.Image, after: Image.Image,
                    max_tiles: int = MAX_SHIFT_TILES,
                    min_luma_delta: int = 8) -> ScrollEstimate:
    """Best tile-quantized alignment between two equal-size viewports.

    Candidates are tried nearest-first and a strictly smaller residual is
    required to displace the incumbent, so degenerate (uniform) frames
    resolve to (0, 0) rather than an arbitrary shift.
    """
    if before.size != after.size:
        raise ValueError(f"frame sizes differ: {before.size} vs {after.size}")
    candidates = sorted(
        ((dx, dy)
         for dx in range(-max_tiles, max_tiles + 1)
         for dy in range(-max_tiles, max_tiles + 1)),
        key=lambda c: (abs(c[0]) + abs(c[1]), abs(c[1])),
    )
    best, best_residual = (0, 0), None
    for dx, dy in candidates:
        residual = _alignment_residual(
            before, after, dx * TILE_PX, dy * TILE_PX, min_luma_delta)
        if best_residual is None or residual < best_residual:
            best, best_residual = (dx, dy), residual
    return ScrollEstimate(best[0], best[1], round(best_residual, 4),
                          best_residual <= MATCH_MAX_RESIDUAL)
```

In `core/capture/__init__.py` add to the imports block and `__all__`:

```python
from .scroll import ScrollEstimate, estimate_scroll
```

```python
    "ScrollEstimate",
    "estimate_scroll",
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_capture_scroll.py tests/test_capture_base.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/capture/scroll.py core/capture/__init__.py tests/test_capture_scroll.py
git commit -m "feat: tile-accurate scroll estimation — alignment search replaces scalar diff

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 5: World map — `core/memory/world_map.py`

**Files:**
- Create: `core/memory/world_map.py`
- Modify: `core/memory/__init__.py` (export `WorldTracker`)
- Test: `tests/test_world_map.py` (new file)

- [ ] **Step 1: Write the failing tests** — create `tests/test_world_map.py`:

```python
"""Dead-reckoned per-room tile map built from scroll estimates — the
harness-owned spatial memory the 12B cannot keep for itself."""

from core.memory import WorldTracker


def row(rendered: str, n: int) -> str:
    """Row n (1-based grid row) of the rendered map, without its label."""
    return rendered.splitlines()[n][3:]


class TestTracking:
    def test_starts_at_origin_room_one(self):
        t = WorldTracker()
        assert t.room_no == 1
        assert (t.x, t.y) == (0, 0)
        assert (0, 0) in t.visited

    def test_advance_marks_straight_path_visited(self):
        t = WorldTracker()
        t.advance(2, 0)
        assert (t.x, t.y) == (2, 0)
        assert {(0, 0), (1, 0), (2, 0)} <= t.visited

    def test_advance_diagonal_marks_endpoint_only(self):
        t = WorldTracker()
        t.advance(1, 1)
        assert (t.x, t.y) == (1, 1)
        assert (1, 1) in t.visited
        assert (1, 0) not in t.visited

    def test_mark_wall_is_relative_to_position(self):
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_wall(1, 0)
        assert (3, 0) in t.walls

    def test_enter_new_room_resets_map(self):
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_wall(1, 0)
        assert t.enter_new_room() == 2
        assert (t.x, t.y) == (0, 0)
        assert t.visited == {(0, 0)}
        assert t.walls == set()
        assert t.room_no == 2


class TestRender:
    def test_player_rendered_at_h5(self):
        rendered = WorldTracker().render_screen_map()
        assert rendered.splitlines()[0].strip() == "ABCDEFGHIJKLMNO"
        assert row(rendered, 5)[7] == "P"          # column H, 0-indexed 7

    def test_wall_and_visited_rendered_relative_to_player(self):
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_wall(1, 0)
        rendered = t.render_screen_map()
        assert row(rendered, 5)[8] == "#"           # wall one tile right: I5
        assert row(rendered, 5)[5] == "."           # origin two tiles left: F5
        assert row(rendered, 5)[7] == "P"

    def test_unknown_tiles_render_question_marks(self):
        rendered = WorldTracker().render_screen_map()
        assert row(rendered, 1) == "?" * 15
        assert len(rendered.splitlines()) == 11     # header + 10 rows
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_world_map.py -q`
Expected: ImportError — `WorldTracker` not in `core.memory`.

- [ ] **Step 3: Implement** — create `core/memory/world_map.py`:

```python
"""Dead-reckoned per-room tile map (vision-pure spatial memory).

Positions are tile offsets from where the player stood when the current room
was entered; every displacement comes from the scroll estimator, every wall
from a blocked single-direction MOVE batch. The render is aligned with the
prompt's screen grid (player pinned at H5), so the model can read its own
movement history in the same coordinates it navigates by.

Known limit (documented, accepted): a step that lands ON a dialogue trigger
is not scroll-measured (the box corrupts the diff), so the map can drift one
tile in rare cases — it is advisory memory, never ground truth.
"""

from core.capture.base import COLUMN_LABELS, GRID_COLS, GRID_ROWS

PLAYER_SCREEN_COL = 7   # 0-indexed column H
PLAYER_SCREEN_ROW = 4   # 0-indexed row 5 → the prompt's "you are at H5/H6"


class WorldTracker:
    """Visited tiles, bumped walls, and a room counter for one session."""

    def __init__(self):
        self.room_no = 1
        self._reset_room()

    def _reset_room(self) -> None:
        self.x = 0
        self.y = 0
        self.visited: set[tuple[int, int]] = {(0, 0)}
        self.walls: set[tuple[int, int]] = set()

    def advance(self, dx_tiles: int, dy_tiles: int) -> None:
        """Apply a measured displacement. Axis-aligned moves mark every tile
        along the path visited; mixed displacements mark the endpoint only
        (the path taken is unknown)."""
        if dx_tiles == 0 or dy_tiles == 0:
            step_x = (dx_tiles > 0) - (dx_tiles < 0)
            step_y = (dy_tiles > 0) - (dy_tiles < 0)
            for _ in range(abs(dx_tiles) + abs(dy_tiles)):
                self.x += step_x
                self.y += step_y
                self.visited.add((self.x, self.y))
        else:
            self.x += dx_tiles
            self.y += dy_tiles
            self.visited.add((self.x, self.y))

    def mark_wall(self, dx: int, dy: int) -> None:
        """Record the adjacent tile in direction (dx, dy) as impassable."""
        self.walls.add((self.x + dx, self.y + dy))

    def enter_new_room(self) -> int:
        """Scene transition: archive nothing, start a fresh map. Returns the
        new room number (rooms are counted, not recognized)."""
        self.room_no += 1
        self._reset_room()
        return self.room_no

    def render_screen_map(self) -> str:
        """The visible 15x10 window of this room's discovered tiles, aligned
        with the prompt grid: P = player (H5), # = bumped wall, . = walked,
        ? = never visited."""
        lines = ["   " + COLUMN_LABELS]
        for row in range(GRID_ROWS):
            cells = []
            for col in range(GRID_COLS):
                world_x = self.x + col - PLAYER_SCREEN_COL
                world_y = self.y + row - PLAYER_SCREEN_ROW
                if (col, row) == (PLAYER_SCREEN_COL, PLAYER_SCREEN_ROW):
                    cells.append("P")
                elif (world_x, world_y) in self.walls:
                    cells.append("#")
                elif (world_x, world_y) in self.visited:
                    cells.append(".")
                else:
                    cells.append("?")
            lines.append(f"{row + 1:>2} " + "".join(cells))
        return "\n".join(lines)
```

In `core/memory/__init__.py`, add the import and `__all__` entry for `WorldTracker` alongside `Scratchpad`.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_world_map.py tests/test_memory.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/memory/world_map.py core/memory/__init__.py tests/test_world_map.py
git commit -m "feat: WorldTracker — dead-reckoned per-room tile map with screen-aligned render

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 6: Lifecycle `ROOM_CHANGED` trigger + planner journals room-change milestones

**Files:**
- Modify: `core/goals/lifecycle.py`, `core/goals/planner.py`, `core/prompt/planner.py`
- Test: `tests/test_goals.py`

- [ ] **Step 1: Write the failing tests** — add to `tests/test_goals.py` (match the file's existing import style; it already imports `GoalLifecycle`, `PlanTrigger`, and has planner tests with a fake client):

```python
class TestWorldEvent:
    def test_no_trigger_before_hysteresis(self):
        lifecycle = GoalLifecycle()
        for _ in range(4):
            lifecycle.after_step("in_progress")
        assert lifecycle.note_world_event() is None

    def test_room_changed_after_min_steps(self):
        lifecycle = GoalLifecycle()
        for _ in range(5):
            lifecycle.after_step("in_progress")
        assert lifecycle.note_world_event() is PlanTrigger.ROOM_CHANGED

    def test_room_changed_context_mentions_completion_check(self):
        lifecycle = GoalLifecycle()
        context = lifecycle.trigger_context(PlanTrigger.ROOM_CHANGED)
        assert "new" in context.lower()
        assert "complete" in context.lower()
```

And one planner test (place inside the existing planner test class, reusing its fake-client pattern — the fake returns a scripted JSON reply):

```python
    def test_milestone_note_journaled_even_when_not_completed(self, tmp_path):
        reply = json.dumps({
            "situation_summary": "left the house",
            "next_goal": "You are standing in the town outside",
            "subgoals": [],
            "milestone_note": "Left the player's house",
            "step_budget": 30,
        })
        scratchpad = Scratchpad(tmp_path / "pad.md")
        planner = Planner(FakeClient([reply]), scratchpad)
        planner.plan(Image.new("RGB", (240, 160)), "room changed",
                     completed=False, step_no=12)
        assert "Left the player's house" in scratchpad.read()
```

(`FakeClient`, `Scratchpad`, `Planner`, `Image`, `json` — reuse whatever names the existing planner tests in this file already use; adjust only if the local fake is named differently.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_goals.py -q`
Expected: failures — `PlanTrigger` has no `ROOM_CHANGED`, no `note_world_event`, milestone not journaled.

- [ ] **Step 3: Implement**

In `core/goals/lifecycle.py` — add to `PlanTrigger`:

```python
    ROOM_CHANGED = "room_changed"
```

Add to `GoalLifecycle` (after `after_step`):

```python
    def note_world_event(self) -> PlanTrigger | None:
        """A mechanical scene transition was detected this step. Consult the
        planner so it can verify goal completion — gated by the same churn
        hysteresis as stuck reports (a fresh goal gets its 5 steps first)."""
        if self.steps_on_goal >= MIN_GOAL_STEPS:
            return PlanTrigger.ROOM_CHANGED
        return None
```

In `trigger_context`, add before the `base = ...` block:

```python
        if trigger is PlanTrigger.ROOM_CHANGED:
            return ("The screen just changed completely — the agent entered a "
                    "new room/area (or a battle or cutscene started). Decide "
                    "whether the Current Goal is now complete; if it is, record "
                    "it in milestone_note and set the next goal.")
```

In `core/goals/planner.py`, replace the milestone block in `plan()`:

```python
        # journal first: a completed goal must be recorded even if the new
        # goal came from the fallback (spec §7 — milestones are the memory).
        # milestone_note is honored on ANY trigger (e.g. a room change that
        # completed the goal), not only actor-reported completion.
        milestone = response.milestone_note
        if completed:
            milestone = milestone or previous_goal or "goal completed"
        if milestone:
            self.scratchpad.append_milestone(f"step {step_no}: {milestone}")
```

In `core/prompt/planner.py`, replace the MILESTONES line:

```python
MILESTONES: when the consultation reason says a goal was completed — or a room/scene change means the Current Goal's end-state is now visibly true — record it in "milestone_note" as one short past-tense line. Otherwise use null.
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_goals.py tests/test_prompt.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/goals/lifecycle.py core/goals/planner.py core/prompt/planner.py tests/test_goals.py
git commit -m "feat: ROOM_CHANGED plan trigger — scene transitions can verify goal completion

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 7: `build_prompt(map_memory=)` + MAP MEMORY tactics line

**Files:**
- Modify: `core/prompt/builder.py`
- Test: `tests/test_prompt.py`

- [ ] **Step 1: Write the failing tests** — add to `tests/test_prompt.py` (reuse its existing frame fixture/helper):

```python
def test_map_memory_block_in_user_message():
    frame = Image.new("RGB", (720, 480))
    rendered = "   ABCDEFGHIJKLMNO\n 1 ???????????????"
    messages, _ = build_prompt(frame, "# Agent Scratchpad", map_memory=rendered)
    user = messages[-1]["content"]
    assert "MAP MEMORY" in user
    assert rendered in user
    assert user.index("Scratchpad") < user.index("MAP MEMORY")


def test_no_map_memory_block_by_default():
    frame = Image.new("RGB", (720, 480))
    messages, _ = build_prompt(frame, "# Agent Scratchpad")
    assert "MAP MEMORY" not in messages[-1]["content"]


def test_system_prompt_explains_map_memory():
    assert "MAP MEMORY" in SYSTEM_PROMPT
```

(`SYSTEM_PROMPT` and `build_prompt` are already imported by this test file; if not, import from `core.prompt.builder`.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_prompt.py -q`
Expected: 3 failures.

- [ ] **Step 3: Implement** — in `core/prompt/builder.py`:

Add one line to the TACTICS block of `SYSTEM_PROMPT` (after the MOVEMENT FEEDBACK bullet):

```python
- A MAP MEMORY grid may show this room's tiles you have already walked (.) and walls you have bumped into (#). Never re-try a direction whose adjacent tile is # — prefer unexplored (?) directions when searching.
```

Change `build_prompt`'s signature and body:

```python
def build_prompt(frame: Image.Image, scratchpad_md: str,
                 feedback: str | None = None,
                 game_knowledge: str | None = None,
                 screen_check: str | None = None,
                 map_memory: str | None = None) -> tuple[list[dict], list[str]]:
```

In the docstring add:

```
    map_memory is the WorldTracker's screen-aligned render of this room's
    discovered tiles (None = tier 0 / disabled).
```

After `parts = [scratchpad_md.strip()]` add:

```python
    if map_memory:
        parts.append(
            "MAP MEMORY — tiles of this room discovered by walking, aligned "
            "to the screen grid (P = you at H5, # = a wall you bumped into, "
            ". = a tile you have walked, ? = never visited — unknown, NOT "
            "necessarily blocked):\n" + map_memory
        )
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_prompt.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/prompt/builder.py tests/test_prompt.py
git commit -m "feat: MAP MEMORY block in the actor prompt

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 8: Agent integration — scroll feedback, world updates, room-change events

This is the core rewiring. The old `BLOCKED_RATIO`/`TILE_STEP_RATIO` percent-feedback branch is replaced by scroll-driven feedback; `frame_change_ratio` stays for the frozen-frame watchdog and the trace field (`frame_change_from_prev` is unchanged).

**Files:**
- Modify: `agent.py`
- Test: `tests/test_agent.py`

- [ ] **Step 1: Write the failing tests** — add to `tests/test_agent.py`:

```python
def patterned_world(seed=7, tiles_w=30, tiles_h=24):
    import random
    rng = random.Random(seed)
    world = Image.new("RGB", (tiles_w * 16, tiles_h * 16))
    for ty in range(tiles_h):
        for tx in range(tiles_w):
            color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            world.paste(Image.new("RGB", (16, 16), color), (tx * 16, ty * 16))
    return world


class SequenceCapture(FakeCapture):
    """Yields a scripted sequence of 240x160 viewports, one per step."""

    def __init__(self, viewports):
        super().__init__()
        self.viewports = list(viewports)
        self.index = -1

    def crop_to_viewport(self, frame):
        self.calls.append("crop_to_viewport")
        self.index += 1
        return self.viewports[min(self.index, len(self.viewports) - 1)]


def window(world, tile_x, tile_y):
    return world.crop((tile_x * 16, tile_y * 16, tile_x * 16 + 240, tile_y * 16 + 160))


class TestScrollIntegration:
    def make_sequence_agent(self, tmp_path, viewports, replies=None, **kwargs):
        client = FakeChatClient(replies or [VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture(viewports),
            input_backend=FakeInput(),
            client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
            **kwargs,
        )
        return agent, client

    def test_walked_feedback_names_tiles_and_direction(self, tmp_path):
        world = patterned_world()
        agent, client = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), window(world, 6, 5)])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "moved you 1 tile RIGHT" in second_user
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
                   if json.loads(l)["type"] == "step"]
        assert records[1]["scroll"] == {
            "dx_tiles": 1, "dy_tiles": 0,
            "residual": records[1]["scroll"]["residual"], "matched": True,
        }
        assert records[1]["room_no"] == 1

    def test_blocked_move_marks_wall_and_reports_blocked(self, tmp_path):
        world = patterned_world()
        frame = window(world, 5, 5)
        agent, client = self.make_sequence_agent(tmp_path, [frame, frame])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "did NOT move" in second_user
        assert "MOVE_RIGHT x2" in second_user
        assert (1, 0) in agent.world.walls       # VALID_REPLY walks MOVE_RIGHT x2

    def test_scene_change_writes_world_event_and_milestone(self, tmp_path):
        world, other = patterned_world(), patterned_world(seed=99)
        agent, client = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), window(other, 5, 5)])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "SCENE CHANGED" in second_user
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        events = [r for r in records if r["type"] == "world_event"]
        assert events == [{
            "type": "world_event", "event": "room_change", "room_no": 2,
            "step": 2, "ts": events[0]["ts"],
        }]
        assert agent.world.room_no == 2
        assert "entered a new area (room 2)" in agent.scratchpad.read()

    def test_map_memory_rendered_into_prompt(self, tmp_path):
        agent, client = self.make_sequence_agent(
            tmp_path, [window(patterned_world(), 5, 5)])
        asyncio.run(agent.step(1))
        user = client.seen_messages[0][-1]["content"]
        assert "MAP MEMORY" in user
        assert "ABCDEFGHIJKLMNO" in user

    def test_map_memory_disabled_by_setting(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(map_memory=False),
            capture=SequenceCapture([window(patterned_world(), 5, 5)]),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
        )
        asyncio.run(agent.step(1))
        assert "MAP MEMORY" not in client.seen_messages[0][-1]["content"]

    def test_room_change_consults_planner_after_hysteresis(self, tmp_path):
        from core.goals import GoalLifecycle
        from core.goals.planner import PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback

        class FakePlanner:
            def __init__(self):
                self.contexts = []

            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                self.contexts.append(context)
                return PlanOutcome(goal="g", goal_changed=False, budget=40,
                                   milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        world, other = patterned_world(), patterned_world(seed=99)
        # 6 frames: 5 quiet steps, then a scene change on step 6
        frames = [window(world, 5, 5)] * 5 + [window(other, 5, 5)]
        planner, lifecycle = FakePlanner(), GoalLifecycle()
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture(frames),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
            planner=planner, lifecycle=lifecycle,
        )
        agent.scratchpad.set_goal("seeded goal")   # suppress cold-open planning
        asyncio.run(agent.run(max_steps=6))
        assert len(planner.contexts) == 1
        assert "new room" in planner.contexts[0] or "new room/area" in planner.contexts[0]
        planner_records = [
            json.loads(l) for l in
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
            if json.loads(l)["type"] == "planner"
        ]
        assert planner_records[0]["trigger"] == "room_changed"
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_agent.py -q`
Expected: new tests fail (`agent.world` missing, no scroll feedback); old tests still pass.

- [ ] **Step 3: Implement** — in `agent.py`:

Imports: extend the capture import and memory import lines:

```python
from core.capture import (create_capture, detect_text_box, detect_ui_overlay,
                          estimate_scroll, frame_change_ratio)
from core.memory import Scratchpad, WorldTracker
```

Replace the M2-empirics constants block (`BLOCKED_RATIO` / `TILE_STEP_RATIO` lines) with:

```python
# Movement feedback is scroll-based (core/capture/scroll.py): the alignment
# search reports exact tile displacement; frame_change_ratio remains only as
# the frozen-frame watchdog's signal and a trace field.

_MOVE_DELTAS = {
    AgentAction.MOVE_RIGHT: (1, 0), AgentAction.MOVE_LEFT: (-1, 0),
    AgentAction.MOVE_UP: (0, -1), AgentAction.MOVE_DOWN: (0, 1),
}


def _single_move_direction(actions) -> tuple[int, int] | None:
    """The one direction a batch walks, or None for mixed/non-MOVE batches —
    wall inference is only safe when every command pushed the same way."""
    deltas = {_MOVE_DELTAS.get(c.action) for c in actions}
    if len(deltas) == 1 and None not in deltas:
        return deltas.pop()
    return None


def _displacement_text(scroll) -> str:
    parts = []
    if scroll.dx_tiles:
        n = abs(scroll.dx_tiles)
        parts.append(f"{n} tile{'s' if n > 1 else ''} "
                     f"{'RIGHT' if scroll.dx_tiles > 0 else 'LEFT'}")
    if scroll.dy_tiles:
        n = abs(scroll.dy_tiles)
        parts.append(f"{n} tile{'s' if n > 1 else ''} "
                     f"{'DOWN' if scroll.dy_tiles > 0 else 'UP'}")
    return " and ".join(parts)
```

This needs `AgentAction` imported in `agent.py`:

```python
from core.input import AgentAction, create_input
```

(Check `core/input/__init__.py` exports `AgentAction`; if it doesn't, add it there.)

`Agent.__init__` additions (next to `self._last_summary`):

```python
        self.world = WorldTracker()    # dead-reckoned per-room map
        self._last_actions = []        # previous step's ActionCommands
```

In `step()`, after `self._frozen.observe(...)`, insert the scroll/world block:

```python
        # tile-accurate proprioception: align prev/current viewports. Skipped
        # when any UI was up on either frame — boxes corrupt the alignment and
        # movement is locked under them anyway.
        scroll = None
        room_changed = False
        if (self._last_viewport is not None and not box_open and not ui_open
                and not self._last_box_open):
            scroll = estimate_scroll(self._last_viewport, viewport)
            if not scroll.matched:
                self.world.enter_new_room()
                room_changed = True
            else:
                self._apply_movement(scroll)
```

Replace the `elif frame_change is not None:` feedback branch (keep the `box_open`, `ui_open`, and `self._last_box_open` branches exactly as they are) with:

```python
        elif room_changed:
            feedback = (
                "THE SCENE CHANGED COMPLETELY since your last actions — you "
                "entered a new area (a warp, doorway, battle, or cutscene). "
                "Your map memory was reset; re-orient from this frame."
            )
        elif scroll is not None:
            walked = abs(scroll.dx_tiles) + abs(scroll.dy_tiles)
            if walked:
                feedback = (
                    f"Your previous actions ({self._last_summary}) moved you "
                    f"{_displacement_text(scroll)}."
                )
            elif self._last_summary and "MOVE" in self._last_summary:
                feedback = (
                    f"Your previous actions ({self._last_summary}) did NOT "
                    "move you — a wall, furniture, or NPC is blocking that "
                    "direction. Do NOT repeat them; choose a different "
                    "direction or interact instead."
                )
```

After the feedback block, where the room change is now known, journal + trace + (later) trigger. Insert right before the `screen_check` line:

```python
        if room_changed:
            self.scratchpad.append_milestone(
                f"step {step_no}: entered a new area (room {self.world.room_no})")
            self._write_trace({
                "type": "world_event", "event": "room_change",
                "room_no": self.world.room_no, "step": step_no,
                "ts": self._now_iso(),
            })
```

Pass the map into the prompt — change the `build_prompt(...)` call:

```python
        messages, images = build_prompt(
            grid, self.scratchpad.read(),
            feedback=feedback, game_knowledge=self.game_knowledge,
            screen_check=screen_check,
            map_memory=(self.world.render_screen_map()
                        if self.settings.map_memory else None),
        )
```

Update the post-action bookkeeping (after `self._last_box_open = box_open`):

```python
        self._last_actions = result.response.actions
```

Add the trace fields to `record`:

```python
            "scroll": None if scroll is None else {
                "dx_tiles": scroll.dx_tiles, "dy_tiles": scroll.dy_tiles,
                "residual": scroll.residual, "matched": scroll.matched,
            },
            "room_no": self.world.room_no,
```

Extend the planner-trigger block:

```python
        trigger = None
        if self.lifecycle is not None and self.planner is not None:
            trigger = self.lifecycle.after_step(result.response.goal_status)
            if trigger is None and room_changed:
                trigger = self.lifecycle.note_world_event()
            if trigger is not None:
                await self._run_planner(trigger, grid, step_no)
```

Add the `_apply_movement` method to `Agent` (after `step`):

```python
    def _apply_movement(self, scroll) -> None:
        """Fold a matched scroll estimate into the world map: advance the
        dead-reckoned position, and infer a wall when a single-direction MOVE
        batch came up short (the actions said N tiles, the pixels said
        fewer)."""
        if scroll.dx_tiles or scroll.dy_tiles:
            self.world.advance(scroll.dx_tiles, scroll.dy_tiles)
        direction = _single_move_direction(self._last_actions)
        if direction is None:
            return
        expected = sum(c.repeat for c in self._last_actions)
        walked = abs(scroll.dx_tiles) + abs(scroll.dy_tiles)
        along_axis = (scroll.dx_tiles * direction[0] >= 0
                      and scroll.dy_tiles * direction[1] >= 0)
        if walked < expected and along_axis:
            self.world.mark_wall(*direction)
```

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: all pass. Notes for expected friction:
- `test_blocked_feedback_when_frame_unchanged` asserts `"did NOT move"` and `"MOVE_RIGHT x2"` — the new blocked text preserves both.
- `test_frame_change_logged_in_flight_record` — `frame_change_from_prev` is untouched.
- The default `FakeCapture` returns identical solid-green frames: scroll = (0,0) matched → same blocked behavior as before.
- Frozen-frame tests: `frame_change` still computed and fed to `self._frozen` before the scroll block.
- If any old test asserts the removed `"changed X% of the screen"` text, update that assertion to the new walked/blocked phrasing — the behavior it pinned (feedback exists and names the actions) is preserved.

- [ ] **Step 5: Commit**

```bash
git add agent.py core/input/__init__.py tests/test_agent.py
git commit -m "feat: scroll-driven movement feedback + world map + room-change events in the loop

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 9: `detect_ui_overlay` shape check

**Files:**
- Modify: `core/capture/base.py`
- Test: `tests/test_capture_base.py`

- [ ] **Step 1: Write the failing tests** — add to `tests/test_capture_base.py` next to the existing `test_ui_overlay_*` tests (reuse their viewport-construction style):

```python
def test_ui_overlay_bright_scattered_floor_is_false():
    """30%+ near-white pixels spread as alternating dots — bright tilework,
    not a UI panel. The whole-frame fraction alone would have said True;
    the contiguous-block requirement must say False."""
    viewport = Image.new("RGB", (240, 160), (80, 120, 80))
    for y in range(0, 160, 2):
        for x in range(0, 240, 3):
            viewport.putpixel((x, y), (250, 250, 250))
    assert detect_ui_overlay(viewport) is False


def test_ui_overlay_white_furniture_blocks_too_small_to_be_ui():
    """Two separate 3x2-cell solid white rects (beds/tables) + scattered
    bright pixels cross the 10% fraction gate but form no 4x2 block."""
    viewport = Image.new("RGB", (240, 160), (80, 120, 80))
    viewport.paste(Image.new("RGB", (48, 32), (250, 250, 250)), (16, 16))
    viewport.paste(Image.new("RGB", (48, 32), (250, 250, 250)), (160, 96))
    for y in range(64, 96, 2):
        for x in range(0, 240, 3):
            viewport.putpixel((x, y), (250, 250, 250))
    assert detect_ui_overlay(viewport) is False
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_capture_base.py -q`
Expected: the two new tests FAIL (current detector returns True for both); all old `test_ui_overlay_*` still pass.

- [ ] **Step 3: Implement** — in `core/capture/base.py`, replace the `detect_ui_overlay` function and its constants block with:

```python
# General UI-overlay detector. Two conditions, BOTH required:
#  1. whole-frame near-white fraction ≥ UI_WHITE_FRACTION (calibration
#     2026-06-10, real frames: no-UI 1.7-6.3%, dialogue/menu 22-25%), and
#  2. a contiguous UI_BLOCK_COLS x UI_BLOCK_ROWS block of solidly-white tile
#     cells — real FireRed panels are solid rectangles spanning many tiles;
#     bright floors scatter white without forming one, and white furniture
#     (beds ~3x2 cells) stays under the block size.
# A false positive here is a soft-lock: the prompt asserts "a menu is open,
# movement is locked" and the frozen-frame watchdog stops counting.
UI_WHITE_LUMA = 220
UI_WHITE_FRACTION = 0.10
UI_CELL_WHITE_FRACTION = 0.55   # a tile cell counts as "UI white" above this
UI_BLOCK_COLS = 4
UI_BLOCK_ROWS = 2


def _white_cell_grid(viewport: Image.Image) -> list[list[bool]]:
    """Per-tile-cell near-white classification on a 240x160 viewport."""
    gray = viewport.convert("L")
    grid = []
    for row in range(GRID_ROWS):
        cells = []
        for col in range(GRID_COLS):
            cell = gray.crop((col * TILE_PX, row * TILE_PX,
                              (col + 1) * TILE_PX, (row + 1) * TILE_PX))
            white = sum(cell.histogram()[UI_WHITE_LUMA:])
            cells.append(white / (TILE_PX * TILE_PX) >= UI_CELL_WHITE_FRACTION)
        grid.append(cells)
    return grid


def _has_white_block(grid: list[list[bool]],
                     cols: int = UI_BLOCK_COLS, rows: int = UI_BLOCK_ROWS) -> bool:
    for top in range(GRID_ROWS - rows + 1):
        for left in range(GRID_COLS - cols + 1):
            if all(grid[top + r][left + c]
                   for r in range(rows) for c in range(cols)):
                return True
    return False


def detect_ui_overlay(viewport: Image.Image) -> bool:
    """Is a large SOLID white UI region present on a 240x160 viewport?

    Covers dialogue boxes, side menu panels, full-screen menus. Returns True
    even when detect_text_box also fires (a dialogue IS a UI overlay); the
    caller must check box_open first to route feedback. Bright-but-scattered
    frames (sunny tilework, white furniture) are rejected by the contiguous
    block requirement — see the constants block for why that matters.
    """
    gray = viewport.convert("L")
    white = sum(gray.histogram()[UI_WHITE_LUMA:])
    if white / (gray.width * gray.height) < UI_WHITE_FRACTION:
        return False
    return _has_white_block(_white_cell_grid(viewport))
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_capture_base.py tests/test_agent.py -q`
Expected: all pass (the `test_menu_frame_reports_ui_panel` agent test pastes an 80x100 white rect — a 5x6-cell block, still detected).

- [ ] **Step 5: Commit**

```bash
git add core/capture/base.py tests/test_capture_base.py
git commit -m "fix: detect_ui_overlay requires a contiguous white block — bright floors no longer soft-lock

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 10: Checkpoint savestate mtime verification

**Files:**
- Modify: `core/runner/checkpoint.py`, `agent.py` (wiring)
- Test: `tests/test_runner.py`

- [ ] **Step 1: Write the failing tests** — add to `tests/test_runner.py` (reuse the file's existing fake-input pattern for checkpoint tests; the fakes below are self-contained if none fits):

```python
class TouchingInput:
    """press_hotkey actually writes the savestate file, like a healthy mGBA."""

    def __init__(self, state_path):
        self.state_path = Path(state_path)
        self.pressed = []

    def press_hotkey(self, name):
        self.pressed.append(name)
        self.state_path.write_bytes(self.state_path.read_bytes() + b"x"
                                    if self.state_path.exists() else b"state")


class DeafInput:
    """press_hotkey silently does nothing — a lost window / dead hotkey."""

    def press_hotkey(self, name):
        pass


class TestSavestateVerification:
    def test_checkpoint_verified_when_savestate_written(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        state = tmp_path / "rom.ss1"
        manager = CheckpointManager(tmp_path / "run", pad,
                                    TouchingInput(state), every=1,
                                    savestate_path=state)
        assert manager.checkpoint(5) is True
        assert (tmp_path / "run" / "checkpoint.json").is_file()

    def test_checkpoint_skipped_when_savestate_stale(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        state = tmp_path / "rom.ss1"
        state.write_bytes(b"old")
        manager = CheckpointManager(tmp_path / "run", pad, DeafInput(), every=1,
                                    savestate_path=state, verify_timeout_s=0.05)
        assert manager.checkpoint(5) is False
        assert not (tmp_path / "run" / "checkpoint.json").is_file()

    def test_skipped_verification_retries_and_recovers(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        state = tmp_path / "rom.ss1"
        state.write_bytes(b"old")
        manager = CheckpointManager(tmp_path / "run", pad, DeafInput(), every=1,
                                    savestate_path=state, verify_timeout_s=0.05)
        assert manager.checkpoint(5) is False
        manager.input = TouchingInput(state)
        assert manager.checkpoint(6) is True

    def test_no_savestate_path_keeps_legacy_behavior(self, tmp_path):
        pad = tmp_path / "pad.md"
        pad.write_text("# pad")
        manager = CheckpointManager(tmp_path / "run", pad,
                                    TouchingInput(tmp_path / "unused.ss1"), every=1)
        assert manager.checkpoint(5) is True
```

(Imports at the top of the file already include `CheckpointManager` and `Path`; add them if this section of the file lacks them.)

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_runner.py -q`
Expected: TypeError — `CheckpointManager` has no `savestate_path` parameter.

- [ ] **Step 3: Implement** — in `core/runner/checkpoint.py`:

Add `import time` to the imports. Extend the constructor:

```python
    def __init__(self, run_dir: str | Path, scratchpad_path: str | Path,
                 input_backend, every: int = 50,
                 savestate_path: str | Path | None = None,
                 verify_timeout_s: float = 2.0):
        self.run_dir = Path(run_dir)
        self.scratchpad_path = Path(scratchpad_path)
        self.input = input_backend
        self.every = every
        self.savestate_path = Path(savestate_path) if savestate_path else None
        self.verify_timeout_s = verify_timeout_s
        self.manifest_path = self.run_dir / MANIFEST_NAME
        self._last_step = 0
```

In `checkpoint()`, capture the pre-press state right before the `try` block:

```python
        state = self.savestate_path
        before = (state.stat().st_mtime_ns if state and state.exists() else None)
```

After the existing `except` block (hotkey failure path), add verification before the scratchpad copy:

```python
        if state is not None and not self._savestate_written(state, before):
            # the hotkey was sent but the .ss1 never changed — mGBA did not
            # receive it (lost focus, rebound key). Same policy as a failed
            # press: skip, leave the manifest untouched, retry next interval.
            print(f"[checkpoint] skipped at step {step_no}: "
                  f"savestate file did not update ({state})")
            return False
```

Add the helper method:

```python
    def _savestate_written(self, state: Path, before_mtime_ns: int | None) -> bool:
        """Poll until the savestate file's mtime moves past its pre-press
        value (mGBA writes the slot asynchronously after the hotkey)."""
        deadline = time.monotonic() + self.verify_timeout_s
        while True:
            if state.exists() and state.stat().st_mtime_ns != before_mtime_ns:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
```

In `agent.py` `main()`, wire the setting into the manager:

```python
        checkpoints=CheckpointManager(run_dir, args.scratchpad, input_backend,
                                      every=settings.checkpoint_every,
                                      savestate_path=settings.savestate_path or None),
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_runner.py tests/test_agent.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add core/runner/checkpoint.py agent.py tests/test_runner.py
git commit -m "feat: checkpoints verify the .ss1 actually updated (AGENT_SAVESTATE_PATH)

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 11: `scripts/calibrate_detectors.py` (manual tool — no unit tests, repo convention)

**Files:**
- Create: `scripts/calibrate_detectors.py`

- [ ] **Step 1: Write the script**

```python
#!/usr/bin/env python3
"""Detector calibration over saved run frames (and optionally one live frame).

Prints per-frame metrics behind detect_text_box / detect_ui_overlay so
thresholds can be re-pinned from real data before long unattended runs —
especially frames the detectors have never seen: battles, the naming screen,
Pokémon Centers, bright outdoor maps.

    .venv/bin/python scripts/calibrate_detectors.py runs/agent_*/step_*_raw.png
    .venv/bin/python scripts/calibrate_detectors.py --live
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from core.capture.base import (
    TEXT_BOX_BAND, TEXT_BOX_WHITE_LUMA, UI_WHITE_LUMA,
    _has_white_block, _white_cell_grid, detect_text_box, detect_ui_overlay,
)


def metrics(viewport: Image.Image) -> dict:
    gray = viewport.convert("L")
    band = gray.crop(TEXT_BOX_BAND)
    band_white = sum(band.histogram()[TEXT_BOX_WHITE_LUMA:]) / (band.width * band.height)
    frame_white = sum(gray.histogram()[UI_WHITE_LUMA:]) / (gray.width * gray.height)
    grid = _white_cell_grid(viewport)
    return {
        "box": detect_text_box(viewport),
        "ui": detect_ui_overlay(viewport),
        "band_white": band_white,
        "frame_white": frame_white,
        "white_cells": sum(cell for row in grid for cell in row),
        "block": _has_white_block(grid),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("frames", nargs="*", help="step_*_raw.png viewports (240x160)")
    parser.add_argument("--live", action="store_true",
                        help="capture one live frame from the running emulator")
    args = parser.parse_args()

    frames: list[tuple[str, Image.Image]] = []
    for path in args.frames:
        image = Image.open(path)
        if image.size != (240, 160):
            print(f"skip {path}: {image.size} is not a raw 240x160 viewport")
            continue
        frames.append((path, image))
    if args.live:
        from config import load_settings
        from core.capture import create_capture
        settings = load_settings()
        capture = create_capture(settings)
        capture.find_window(settings.window_title)
        frames.append(("LIVE", capture.crop_to_viewport(capture.capture_frame())))
    if not frames:
        parser.error("no frames: pass step_*_raw.png paths and/or --live")

    print(f"{'frame':<58} {'box':>4} {'ui':>4} {'band%':>7} {'white%':>7} "
          f"{'cells':>6} {'block':>6}")
    groups: dict[tuple[bool, bool], list[float]] = {}
    for name, viewport in frames:
        m = metrics(viewport)
        print(f"{Path(name).name[-58:]:<58} {str(m['box']):>4} {str(m['ui']):>4} "
              f"{m['band_white']:>7.1%} {m['frame_white']:>7.1%} "
              f"{m['white_cells']:>6} {str(m['block']):>6}")
        groups.setdefault((m["box"], m["ui"]), []).append(m["frame_white"])

    print("\nwhite-fraction ranges by (box, ui) verdict:")
    for verdict, values in sorted(groups.items()):
        print(f"  box={verdict[0]!s:<5} ui={verdict[1]!s:<5} "
              f"n={len(values):<4} min={min(values):.1%} max={max(values):.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Smoke it against real frames**

Run: `.venv/bin/python scripts/calibrate_detectors.py runs/agent_20260610_002616/step_00*_raw.png | head -20`
Expected: a metrics table; no-UI bedroom frames show `ui=False`, dialogue frames show `box=True ui=True`. If any real frame's verdict looks wrong, flag it in the final report — that's the script doing its job.

- [ ] **Step 3: Commit**

```bash
git add scripts/calibrate_detectors.py
git commit -m "feat: detector calibration script — pin thresholds from real frames before overnight runs

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 12: Scoring — `core/runner/scoring.py` + `scripts/score_run.py`

**Files:**
- Create: `core/runner/scoring.py`, `scripts/score_run.py`
- Test: `tests/test_scoring.py` (new file)

- [ ] **Step 1: Write the failing tests** — create `tests/test_scoring.py`:

```python
"""Benchmark scorer: mechanical milestone rubric over trace.jsonl
(BENCHMARK.md). Adjudicated milestones are NOT scored here — the scorer
surfaces the journal so a human can do that part."""

import json

from core.runner.scoring import format_score, score_run


def write_trace(tmp_path, records):
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


SESSION = {"type": "session", "ts": "t", "model": "m", "temperature": 0.7,
           "upscale_factor": 4, "map_memory": True}


def step(n):
    return {"type": "step", "step": n, "ts": "t"}


def room_change(n, room_no):
    return {"type": "world_event", "event": "room_change",
            "room_no": room_no, "step": n, "ts": "t"}


def planner(n, trigger, note=None):
    return {"type": "planner", "step": n, "ts": "t", "trigger": trigger,
            "milestone_note": note}


def test_empty_run_scores_zero(tmp_path):
    trace = write_trace(tmp_path, [SESSION, step(1), step(2)])
    result = score_run(trace)
    assert result["score"] == 0
    assert result["total_steps"] == 2
    assert result["room_transitions"] == 0
    assert result["session"]["model"] == "m"


def test_transitions_and_completions_score(tmp_path):
    trace = write_trace(tmp_path, [
        SESSION, step(1), step(2), room_change(3, 2), step(3),
        planner(10, "goal_complete", "Left the house"), step(10),
        room_change(12, 3), step(12),
    ])
    result = score_run(trace)
    assert result["room_transitions"] == 2
    assert result["goals_completed"] == 1
    names = {m["name"]: m for m in result["milestones"]}
    assert names["first_room_transition"]["points"] == 1
    assert names["first_room_transition"]["step"] == 3
    assert names["second_room_transition"]["points"] == 2
    assert names["first_goal_completed"]["points"] == 2
    assert result["score"] == 5
    assert result["journal_notes"] == [{"step": 10, "note": "Left the house"}]


def test_missing_session_header_tolerated(tmp_path):
    trace = write_trace(tmp_path, [step(1), room_change(2, 2)])
    result = score_run(trace)
    assert result["session"] is None
    assert result["score"] == 1


def test_format_score_is_readable(tmp_path):
    trace = write_trace(tmp_path, [SESSION, step(1), room_change(2, 2)])
    text = format_score(score_run(trace))
    assert "score: 1" in text
    assert "first_room_transition" in text
    assert "model: m" in text
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q`
Expected: ImportError — no `core.runner.scoring`.

- [ ] **Step 3: Implement** — create `core/runner/scoring.py`:

```python
"""Benchmark scorer (BENCHMARK.md): mechanical milestones over trace.jsonl.

Scores ONLY what the harness can prove from the flight recorder — room
transitions (world_event records) and planner-confirmed goal completions.
Story milestones (starter obtained, badge won, …) are adjudicated by a human
from the journal notes and step PNGs; the scorer surfaces those notes but
never guesses at them.
"""

import json
from pathlib import Path

SESSION_KEYS = ("model", "temperature", "upscale_factor", "map_memory")

# (name, points, predicate over the collected counters)
MECHANICAL_RUBRIC = (
    ("first_room_transition", 1, lambda c: len(c["transitions"]) >= 1),
    ("second_room_transition", 2, lambda c: len(c["transitions"]) >= 2),
    ("first_goal_completed", 2, lambda c: len(c["completions"]) >= 1),
)


def score_run(trace_path: str | Path) -> dict:
    records = [json.loads(line) for line
               in Path(trace_path).read_text().splitlines() if line.strip()]
    counters = {
        "steps": [r for r in records if r.get("type") == "step"],
        "transitions": [r for r in records
                        if r.get("type") == "world_event"
                        and r.get("event") == "room_change"],
        "completions": [r for r in records
                        if r.get("type") == "planner"
                        and r.get("trigger") == "goal_complete"],
    }
    session = next((r for r in records if r.get("type") == "session"), None)

    milestones = []
    for name, points, hit in MECHANICAL_RUBRIC:
        if hit(counters):
            source = (counters["transitions"] if "room" in name
                      else counters["completions"])
            index = 1 if name.startswith("second") else 0
            milestones.append(
                {"name": name, "points": points, "step": source[index]["step"]})

    return {
        "session": ({k: session.get(k) for k in SESSION_KEYS}
                    if session else None),
        "total_steps": len(counters["steps"]),
        "room_transitions": len(counters["transitions"]),
        "goals_completed": len(counters["completions"]),
        "milestones": milestones,
        "score": sum(m["points"] for m in milestones),
        "journal_notes": [
            {"step": r["step"], "note": r["milestone_note"]}
            for r in records
            if r.get("type") == "planner" and r.get("milestone_note")
        ],
    }


def format_score(result: dict) -> str:
    lines = []
    if result["session"]:
        s = result["session"]
        lines.append(f"model: {s['model']}  temp: {s['temperature']}  "
                     f"upscale: {s['upscale_factor']}x  "
                     f"map_memory: {s['map_memory']}")
    else:
        lines.append("model: (no session header — pre-hardening trace)")
    lines.append(f"steps: {result['total_steps']}  "
                 f"room transitions: {result['room_transitions']}  "
                 f"goals completed: {result['goals_completed']}")
    lines.append(f"score: {result['score']}")
    lines.append("")
    lines.append("MECHANICAL MILESTONES:")
    for m in result["milestones"]:
        lines.append(f"  [{m['step']:>5}] +{m['points']} {m['name']}")
    if not result["milestones"]:
        lines.append("  (none)")
    lines.append("")
    lines.append("JOURNAL (adjudicate story milestones from these + step PNGs):")
    for note in result["journal_notes"]:
        lines.append(f"  step {note['step']}: {note['note']}")
    if not result["journal_notes"]:
        lines.append("  (none)")
    return "\n".join(lines)
```

Create `scripts/score_run.py`:

```python
#!/usr/bin/env python3
"""Score a session against the BENCHMARK.md mechanical rubric.

    .venv/bin/python scripts/score_run.py runs/agent_20260610_002616
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.runner.scoring import format_score, score_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="session directory containing trace.jsonl")
    args = parser.parse_args()
    trace = Path(args.run_dir) / "trace.jsonl"
    if not trace.is_file():
        print(f"no trace.jsonl in {args.run_dir}")
        return 1
    print(format_score(score_run(trace)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/python -m pytest tests/test_scoring.py -q` then smoke:
`.venv/bin/python scripts/score_run.py runs/agent_20260610_002616`
Expected: tests pass; the old session prints score 0 with "(no session header — pre-hardening trace)" — correct, it predates the events.

- [ ] **Step 5: Commit**

```bash
git add core/runner/scoring.py scripts/score_run.py tests/test_scoring.py
git commit -m "feat: mechanical benchmark scorer + score_run CLI

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 13: `BENCHMARK.md` + docs updates

**Files:**
- Create: `BENCHMARK.md`
- Modify: `CLAUDE.md` (project structure + current state), `progress.md` (Milestone 12)

- [ ] **Step 1: Write `BENCHMARK.md`:**

```markdown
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
```

- [ ] **Step 2: Update `CLAUDE.md`** — in the project-structure tree add lines for the new files (`core/capture/` gains scroll estimation, `core/memory/` gains world_map, `core/runner/` gains scoring, root gains `BENCHMARK.md`), and append a Milestone 12 sentence to the Current State section:

```markdown
- **Milestone 12 (2026-06-10): benchmark hardening.** Session config header (model/sampling/prompt hashes) as trace.jsonl line 1; pinned LLM_TEMPERATURE/LLM_MAX_TOKENS in every payload; scroll-estimation proprioception (`core/capture/scroll.py`, ±3-tile alignment search → exact tile displacement; unmatched = scene change) feeding a dead-reckoned per-room `WorldTracker` map rendered as MAP MEMORY into the actor prompt (`AGENT_MAP_MEMORY=0` for Tier-0 runs); room transitions journal a milestone, write a `world_event` trace record, and consult the planner via `PlanTrigger.ROOM_CHANGED` (hysteresis-gated); `detect_ui_overlay` now also requires a contiguous 4x2-cell solid-white block (bright floors can't soft-lock the agent); checkpoints verify the `.ss1` mtime when `AGENT_SAVESTATE_PATH` is set; `BENCHMARK.md` tiers + rubric with `scripts/score_run.py` (mechanical rows) and `scripts/calibrate_detectors.py` (threshold re-pinning before overnight runs).
```

- [ ] **Step 3: Update `progress.md`** — append a Milestone 12 section mirroring the structure of Milestone 11 (checkbox list of the six shipped items above, with test counts from the final suite run).

- [ ] **Step 4: Commit**

```bash
git add BENCHMARK.md CLAUDE.md progress.md
git commit -m "docs: BENCHMARK.md tiers/protocol/rubric + Milestone 12 records

Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>"
```

---

### Task 14: Final verification

- [ ] **Step 1: Full suite with parse coverage gate**

Run: `.venv/bin/python -m pytest tests/ -q --cov=core/llm/parse --cov-report=term`
Expected: ~320+ tests, 0 failures, `core/llm/parse.py` still 100% (untouched by this plan).

- [ ] **Step 2: Live one-step smoke (only if mGBA + oMLX are up)**

Run: `.venv/bin/python scripts/verify_agent_vision.py`
Expected: one full step; the printed prompt should now include MAP MEMORY. Skip gracefully if the emulator/server isn't running — note it in the report.

- [ ] **Step 3: Score a fresh trace end-to-end**

Run a 2-step offline check that the header lands:
`.venv/bin/python -c "import json; print(open('runs/agent_20260610_002616/trace.jsonl').readline()[:80])"` — old runs lack headers (expected). New runs get them via `main()`; covered by unit tests.

---

## Self-Review Notes

- **Spec coverage:** item 1 → Tasks 2–3; item 2 → Tasks 4 + 8; item 3 → Tasks 5–8; item 4 → Tasks 9–11; item 5 → Tasks 12–13. ✓
- **Known judgment calls baked in:** ROOM_CHANGED reuses MIN_GOAL_STEPS hysteresis (prevents stair-thrash re-planning); wall inference only on single-direction MOVE batches; scroll skipped when any UI is up on either frame; map resets per room (rooms counted, not recognized); milestone_note journaled on any trigger.
- **Type consistency check:** `ScrollEstimate(dx_tiles, dy_tiles, residual, matched)` used identically in Tasks 4, 8; `WorldTracker.advance/mark_wall/enter_new_room/render_screen_map` in Tasks 5, 8; `build_session_header(settings, config, game_knowledge, *, resumed)` in Tasks 3 and `main()`; `CheckpointManager(..., savestate_path, verify_timeout_s)` in Tasks 10 and `main()`. ✓
