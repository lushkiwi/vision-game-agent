# ARCHITECTURE.md — Vision Game Agent

**Phase 1 Design Specification** · Status: Draft for structural review · No implementation code in this phase.

A cross-platform, vision-based AI agent that autonomously plays Pokémon FireRed on mGBA by capturing the emulator window, interpreting the frame with a local VLM (Gemma 4 12B), tracking state in a text scratchpad, and injecting GBA controller inputs at the OS level.

---

## 1. System Overview & Data Flow

```
┌─────────────┐   ┌──────────────────┐   ┌─────────────────┐   ┌──────────────┐
│   CAPTURE    │   │   PREPROCESS      │   │ PROMPT ASSEMBLY  │   │  LLM INFER    │
│ find window  │──▶│ crop → 240x160    │──▶│ image + scratch- │──▶│ Gemma 4 12B   │
│ grab pixels  │   │ upscale 3-4x NN   │   │ pad + last-N     │   │ (OpenAI-compat│
│              │   │ THEN grid overlay │   │ action history   │   │  endpoint)    │
└─────────────┘   └──────────────────┘   └─────────────────┘   └──────┬───────┘
       ▲                                                               │
       │                                                               ▼
┌──────┴───────┐   ┌──────────────────┐   ┌─────────────────┐   ┌──────────────┐
│ SETTLE DELAY │   │ INPUT INJECTION   │   │ ACTION DISPATCH  │   │ JSON VALIDATE │
│ post-action  │◀──│ focus window,     │◀──│ AgentAction enum │◀──│ parse → retry │
│ buffer, loop │   │ OS key events     │   │ → timing table   │   │ → fallback    │
└─────────────┘   └──────────────────┘   └─────────────────┘   └──────────────┘
```

| Stage | Owning module |
|---|---|
| Capture | `core/capture/` — window targeting, pixel grab, viewport crop |
| Preprocess | `core/capture/` — upscale + coordinate grid overlay |
| Prompt assembly | `agent.py` + `core/memory/` — scratchpad and step history |
| LLM inference | `core/llm/` — OpenAI-compatible client, payload shaping |
| JSON validation | `core/llm/` — parse pipeline, retry loop, fallback |
| Action dispatch & input | `core/input/` — action enums, timing table, OS key events |
| Configuration | `config/` — env parsing, keymap, backend selection, Xvfb management |

The loop is **logically sequential**: capture → infer → act, one iteration at a time. `agent.py` uses asyncio only for LLM-call timeout and cancellation — at one action per 2–5 s of local inference, pipelined concurrency buys nothing and complicates state (see Design Note 4).

---

## 2. Component Specifications

### 2.1 `BaseCapture` (core/capture/base.py)

Responsible for: finding the emulator window, grabbing its pixels, reducing them to the exact GBA framebuffer, and producing the annotated image the VLM sees.

```python
@dataclass
class WindowGeometry:
    x: int; y: int                      # window origin, logical (point) coords
    width: int; height: int             # logical size
    scale_factor: float                 # DPI/Retina backing scale (physical px per point)
    content_offset: tuple[int, int]     # title-bar / chrome inset to the drawable area

class BaseCapture(ABC):

    @abstractmethod
    def find_window(self, title_pattern: str = "mGBA") -> WindowGeometry:
        """Locate the emulator window by title substring/regex.
        Raises WindowNotFoundError. Re-queried every frame — the window
        may move, resize, or change displays between iterations."""

    @abstractmethod
    def capture_frame(self) -> Image:
        """Grab the window's pixels (physical px) using the platform backend."""

    # ---- concrete (shared) methods ----

    def crop_to_viewport(self, frame: Image) -> Image:
        """Reduce the raw capture to the exact 240x160 GBA framebuffer."""

    def preprocess_for_llm(self, viewport: Image) -> Image:
        """3-4x nearest-neighbor upscale FIRST, then draw the coordinate grid."""
```

**Viewport crop math.** The GBA renders 240×160. The emulator displays it at some integer scale *k* (mGBA config: integer scaling on, filters off — see §7):

1. Convert logical geometry to physical pixels: every coordinate × `scale_factor` (Retina/DPI — see §7).
2. Subtract `content_offset` to remove the title bar and chrome.
3. Detect the emulator scale: `k = content_width // 240`. Assert `content_width % 240` and `content_height % 160` are within a small tolerance; a mismatch means letterboxing or a non-integer scale.
4. Strip letterbox/pillarbox bars (center-crop to `240k × 160k`), then downscale by exactly *k* (nearest-neighbor / box) to a pristine 240×160.

**Coordinate grid overlay.** GBA overworld metatiles are 16×16 px, so the viewport is a **15-column × 10-row** grid. `preprocess_for_llm`:

1. Upscale the clean 240×160 viewport 3–4× with **nearest-neighbor** (preserves pixel-art edges; bilinear smears sprites).
2. **Only after upscaling**, draw grid lines on the 16k-px-pitch boundaries and render alphanumeric cell labels (`A1`…`O10`, columns lettered, rows numbered).

> **Ordering is mandatory:** labels are drawn *after* the upscale so the glyphs are rendered at final resolution and arrive pin-sharp at the vision encoder. Drawing text at 240×160 and then upscaling would alias/blur the labels into illegibility.

The player sprite is always screen-centered (≈ tile **H5/H6**); the doc-level convention is that grid coordinates give the VLM *relative* navigation targets ("door at J3 → 2 tiles right, 2 up"), not absolute map positions. Absolute progress lives in the scratchpad (§5).

### 2.2 `BaseInput` (core/input/base.py)

Responsible for: translating semantic agent actions into timed OS-level key events aimed at the emulator window.

```python
class GBAButton(StrEnum):
    A; B; START; SELECT; UP; DOWN; LEFT; RIGHT; L; R

class AgentAction(StrEnum):
    # menu / interaction (tap + settle)
    PRESS_A; PRESS_B; PRESS_START; PRESS_SELECT
    # locomotion (hold ~280ms → walk exactly one tile)
    MOVE_UP; MOVE_DOWN; MOVE_LEFT; MOVE_RIGHT
    # orientation (tap ~60ms → turn in place WITHOUT stepping)
    FACE_UP; FACE_DOWN; FACE_LEFT; FACE_RIGHT
    # explicit no-op (also the validation-failure fallback, §4.4)
    WAIT

@dataclass
class InputTiming:
    hold_ms: int          # how long the key stays down
    post_delay_ms: int    # settle time after release — absorbs menu animation,
                          # text-box scroll, and walk completion before next capture

ACTION_TIMING: dict[AgentAction, InputTiming]   # single central tunable table

class BaseInput(ABC):

    @abstractmethod
    def press(self, button: GBAButton, hold_ms: int) -> None:
        """Key-down, hold for hold_ms, key-up — via the platform backend."""

    @abstractmethod
    def focus_window(self) -> None:
        """Bring the emulator window to the foreground. OS key events go to the
        focused window; called before every action batch (see §7)."""

    # ---- concrete template method ----
    def execute(self, action: AgentAction, repeat: int = 1) -> None:
        """focus_window → for each repeat: press(mapped key, timing.hold_ms)
        → sleep(timing.post_delay_ms)."""
```

**Why `FACE_*` and `MOVE_*` are separate actions.** In FireRed, a short d-pad tap (~60 ms) only *turns* the player; walking one tile requires holding the direction ~250 ms+. Collapsing both into one action makes movement non-deterministic from the model's point of view. Splitting them gives the VLM two precise verbs: orient (to interact with an adjacent object) and step (to translate one tile). Indicative defaults: `FACE_* = (60, 150)`, `MOVE_* = (280, 120)`, `PRESS_A = (80, 400)` — the larger `post_delay_ms` on `PRESS_A` is the **menu buffer**, absorbing text-box scroll before the next frame is captured. All values live in `ACTION_TIMING` and are tuned empirically during milestone M2 (§6).

**Key mapping is configuration, not code.** The GBA-button → keyboard-key table is **not hardcoded in `BaseInput`**. It lives in a central config file under `config/` (`config/keymap.toml`), is loaded at startup by the config layer, and is injected into the input backend's constructor. The file ships with mGBA's defaults:

| GBA button | Default key (mGBA) |
|---|---|
| A | `X` |
| B | `Z` |
| START | `Enter` |
| SELECT | `Backspace` |
| UP / DOWN / LEFT / RIGHT | arrow keys |
| L / R | `A` / `S` |

Users with remapped emulator bindings edit the TOML; no module changes anywhere.

---

## 3. Platform Matrix Strategy

### 3.1 Conditional imports via lazy factories

Platform backends are selected by **factory functions whose imports live inside the function body**, so a macOS host never imports `dxcam`/`pywin32`, and a Windows host never imports `pyobjc`:

```python
# core/capture/__init__.py  (mirrored by core/input/__init__.py)
def create_capture(settings: Settings) -> BaseCapture:
    if sys.platform == "darwin":
        from .macos import QuartzCapture
        return QuartzCapture(settings)
    if sys.platform == "win32":
        from .windows import DXGICapture
        return DXGICapture(settings)
    if sys.platform.startswith("linux"):
        from .x11 import X11Capture          # same class, headless or not (§3.3)
        return X11Capture(settings)
    raise UnsupportedPlatformError(sys.platform)
```

`requirements.txt` uses PEP 508 environment markers so each machine installs only its own backend:

```
pyobjc-framework-Quartz ; sys_platform == "darwin"
dxcam                   ; sys_platform == "win32"
pydirectinput           ; sys_platform == "win32"
python-xlib             ; sys_platform == "linux"
mss                     # cross-platform fallback grabber
pillow
pydantic
httpx
```

### 3.2 Backend matrix

| Environment | Detection | Capture backend | Input backend |
|---|---|---|---|
| macOS (M5 Pro) | `sys.platform == "darwin"` | Quartz `CGWindowListCreateImage` via pyobjc — per-window capture incl. occluded windows. *Deprecated since macOS 14; ScreenCaptureKit is the documented migration path (§7).* | Quartz `CGEventPost` with virtual key codes (pyautogui is too slow/unreliable for held keys) |
| Windows (Ryzen / RX 7800 XT) | `sys.platform == "win32"` | `dxcam` (DXGI Desktop Duplication — GPU-composited output, immune to the GDI black-frame problem); `PrintWindow(PW_RENDERFULLCONTENT)` as fallback | `SendInput` with **DirectInput scancodes** via pydirectinput — SDL apps like mGBA can ignore plain virtual-key events |
| Linux desktop | `linux` + `DISPLAY` set | `mss` region grab + python-xlib for window geometry | XTEST extension (python-xlib / xdotool) |
| Linux headless (cloud) | `linux` + **no** `DISPLAY` (or `AGENT_HEADLESS=1` override) | **identical `X11Capture`**, pointed at the Xvfb display | **identical XTEST input**, into the Xvfb display |

### 3.3 Headless detection & the Xvfb insight

**Xvfb is transparent to capture and input code.** An Xvfb server *is* an X server — `mss` grabs from it and XTEST injects into it exactly as on a desktop. Headless mode therefore does **not** get its own backend; it gets an environment manager in the config layer:

```
config/environment.py — detection order:
1. AGENT_HEADLESS=1 set            → headless, regardless of DISPLAY
2. sys.platform == "linux" and not os.environ.get("DISPLAY")
                                   → headless: XvfbManager starts `Xvfb :99
                                     -screen 0 1280x800x24`, exports DISPLAY=:99,
                                     launches mGBA (software renderer, §7) on it
3. otherwise                       → desktop mode, use the existing DISPLAY
```

`XvfbManager` owns the Xvfb process lifecycle (spawn, health-check via `xdpyinfo`, teardown). The capture/input factories never know whether the X server has a physical monitor.

---

## 4. LLM Client, JSON Validation & Logging Schema (core/llm/)

### 4.1 Client

A thin OpenAI-compatible chat-completions client (`core/llm/client.py`) configured by `base_url` / `model` / `api_key`. The same client serves every target host: Ollama and MLX-VLM on the Mac, LM Studio / llama.cpp server on the PC, vLLM in the cloud.

**Image payload shaping is backend-configurable.** OpenAI-compatible servers differ subtly in how they accept images. The client wrapper owns this difference behind a `payload_format` config knob with per-backend presets:

| `payload_format` | Wire shape | Typical hosts |
|---|---|---|
| `image_url_b64` (default) | `{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}` content part | llama.cpp server, LM Studio, vLLM, Ollama (OpenAI-compat route) |
| `raw_b64` | raw base64 string in the backend's image field (e.g. MLX-VLM-style `images: [...]`) | MLX-VLM server |

Swapping inference hosts is a config change; `agent.py` and the prompt-assembly code never touch wire formats. New variants are added as presets in one place.

### 4.2 Response schema (Pydantic, `core/llm/schema.py`)

```python
class ActionCommand(BaseModel):
    action: AgentAction              # must be a member of the enum in §2.2
    repeat: int = 1                  # bounded, e.g. 1..10

class AgentResponse(BaseModel):
    observation: str                 # what the model sees in the frame
    reasoning: str                   # why it chose these actions
    scratchpad_update: str | None    # patch for core/memory (None = no change)
    actions: list[ActionCommand]     # executed in order; min length 1
```

### 4.3 Parse pipeline

Each stage is a named, independently unit-testable function (fixture corpus in §6):

```
raw model text
  → strip_markdown_fences()          # remove ```json … ``` wrappers
  → extract_first_json_object()      # balanced-brace scan; tolerates prose
                                     # before/after the object
  → json.loads()
  → AgentResponse.model_validate()   # Pydantic: types, required fields,
                                     # enum membership, repeat bounds
```

### 4.4 Retry loop

```
for attempt in 1..3:
    response = client.chat(messages)
    try:    return parse(response)
    except ParseError as e:
        messages += [assistant: response.raw,
                     user: f"Your previous reply failed validation: {e}. "
                            "Respond with ONLY a valid JSON object matching "
                            "this schema — no markdown, no commentary: {schema}"]
# all attempts exhausted:
return AgentResponse(observation="", reasoning="validation fallback",
                     scratchpad_update=None,
                     actions=[ActionCommand(action=WAIT)])   # safe no-op, logged
```

Feeding the *exact* validation error back as a corrective user turn is what makes a 12B model converge — generic "try again" prompts don't.

**First line of defense is server-side constrained decoding**, where the host supports it: Ollama `format` (JSON schema), vLLM `guided_json`, llama.cpp GBNF grammars. When enabled, malformed output becomes nearly impossible and the retry loop is the portable backstop for hosts without grammar support (and for semantic violations a grammar can't express).

### 4.5 Logging schema — the flight recorder

Every step appends one JSONL record to `runs/<session_ts>/trace.jsonl`, with the two frame PNGs saved alongside:

```json
{
  "step": 142,
  "ts": "2026-06-09T15:42:07.318Z",
  "screenshot_raw": "step_0142_raw.png",
  "screenshot_grid": "step_0142_grid.png",
  "raw_response": "...",
  "parsed_action": {"actions": [{"action": "MOVE_RIGHT", "repeat": 3}]},
  "retries": 1,
  "validation_errors": ["attempt 1: actions.0.action: 'WALK_RIGHT' is not a valid AgentAction"],
  "latency_ms": 2840,
  "scratchpad_update": "Entered Viridian Forest"
}
```

This is the primary debugging artifact for agent behavior: any step can be replayed by eye (image pair + raw response + decision) without re-running the model.

---

## 5. Memory Scratchpad (core/memory/) — interface only

Full design is Phase 2; Phase 1 pins the contract so prompt assembly can be specified:

- A persistent markdown file with fixed sections: **current goal**, **sub-goal stack**, **ring buffer of the last N steps** (capped to bound prompt size).
- Interface: `read() -> str` (injected verbatim into the prompt) and `update(patch: str)` (applies `scratchpad_update` from §4.2).

---

## 6. Verification Milestones — zero AI involved

Three manually runnable scripts prove the OS plumbing end-to-end before any model is in the loop, plus CI-safe unit tests in `tests/`.

### M1 — Capture isolation (`scripts/verify_capture.py`)
Find the running mGBA window → save `viewport.png` and `grid.png` to disk.
*Programmatic asserts:* viewport is exactly 240×160; pixel variance above a threshold (catches the all-black GPU-capture failure mode).
*Human check:* `grid.png` shows a sharp game frame with legible cell labels.

### M2 — Input injection (`scripts/verify_input.py`)
With mGBA focused and the player in the overworld: send **RIGHT held 100 ms** → *expected: the character turns to face right but does not move* (documented FireRed behavior — this validates the input pipe, not locomotion). Then send **RIGHT held 300 ms** → *expected: exactly one tile step.* Human observes; the script prints what should have happened. This is also where `ACTION_TIMING` values get tuned.

### M3 — Closed loop (`scripts/verify_roundtrip.py`)
Capture a frame → inject `MOVE_RIGHT` → wait `post_delay_ms` → capture again → **assert pixel diff between frames exceeds a threshold**. One script proves capture + input + timing cooperate, with zero AI.

### Unit tests (`tests/`, no emulator, no LLM, CI-safe)
- **Crop math:** synthetic images with known scale factors, chrome offsets, and letterbox bars → assert exact 240×160 output.
- **Parse pipeline:** fixture corpus of malformed model outputs — markdown-fenced JSON, JSON with trailing prose, truncated JSON, wrong enum values — each asserted to fail/recover at the right pipeline stage.
- **Timing table completeness:** every `AgentAction` member has an `ACTION_TIMING` entry; keymap config covers every `GBAButton`.

---

## 7. Edge Cases & Risks

| # | Risk | Mitigation |
|---|---|---|
| 1 | **macOS needs TWO permissions**: Screen Recording (capture) *and* Accessibility (input injection) — separate TCC prompts, granted to the terminal/Python binary actually running the agent | Startup pre-flight check that exercises both APIs and prints exact System Settings instructions on failure |
| 2 | **macOS Retina scaling**: window bounds come back in points, pixels at 2× | All crop math multiplies by `WindowGeometry.scale_factor`; never assume 1:1 |
| 3 | **`CGWindowListCreateImage` deprecated** (macOS 14+) — still functional today | Isolated behind `BaseCapture`; ScreenCaptureKit (via pyobjc) is the drop-in migration path |
| 4 | **Windows GDI black frames**: `BitBlt` returns black for GPU-rendered windows | Primary backend is DXGI desktop duplication (`dxcam`); `PrintWindow(PW_RENDERFULLCONTENT)` fallback |
| 5 | **SDL ignores virtual keys** on Windows | Input uses `SendInput` with DirectInput scancodes (pydirectinput) |
| 6 | **Wayland** breaks both XTEST and window capture | Require X11 or XWayland; detect `WAYLAND_DISPLAY` at startup and fail loudly with guidance |
| 7 | **Xvfb has no GPU** | Launch mGBA with its software renderer in headless mode (`XvfbManager` owns the launch flags) |
| 8 | **Focus stealing**: OS key events go to the focused window — a Slack popup mid-run sends `X` keystrokes to Slack | `focus_window()` before every action batch; document "pin the emulator focused" for attended runs |
| 9 | **Window scaling drift**: user resizes mGBA mid-run, non-integer scale corrupts crop math | Re-run `find_window` + scale detection every frame; tolerance assert fails fast with a clear error |
| 10 | **mGBA prerequisites**: shaders/filters or non-integer scaling silently break tile alignment | Documented required config: integer scaling ON, filters OFF, fixed window size; M1 catches violations visually |

---

## 8. Design Notes / Architect's Opinions

1. **The 100 ms test won't move the character — by design of the game.** FireRed treats a short d-pad tap as "turn in place"; walking needs ~250 ms+. That's why §2.2 splits `FACE_*` from `MOVE_*`, and why M2 keeps the 100 ms send as a pure plumbing check (the turn is still visible proof).
2. **Constrained decoding beats retry loops.** Enable server-side JSON-schema/grammar enforcement wherever the host supports it (§4.4); the retry loop is the portable backstop, not the primary defense.
3. **mGBA's Lua scripting bridge is the escape hatch.** mGBA can read its framebuffer and inject buttons via its scripting API over a local socket — that path eliminates roughly 80 % of §7 (no permissions, no focus, no scaling math, trivially headless). It is deliberately *not* the primary path because this project's stated goal is vision-based, OS-level generality — but `BaseCapture`/`BaseInput` are shaped so a future `MgbaScriptBackend` can implement *both* ABCs, and serve as ground truth when validating the OS-level backends.
4. **Sequential loop, async at the edges.** The game loop is capture → infer → act; asyncio is used only for LLM timeout/cancellation. Pipelining capture against inference would act on stale frames for zero practical speedup at local-model latencies.
5. **Upscale before everything the model sees.** 240×160 raw is far below the vision encoder's working resolution; 3–4× nearest-neighbor keeps pixel art crisp, and (per §2.1) grid labels are always drawn *after* the upscale so they reach the encoder pin-sharp.
