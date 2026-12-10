"""Unit tests for BaseCapture crop math and grid preprocessing (ARCHITECTURE.md §2.1, §6).

Synthetic window frames only — no emulator, no screen capture, CI-safe.
"""

import pytest
from PIL import Image

from config import Settings
from core.capture.base import (
    GBA_HEIGHT,
    GBA_WIDTH,
    GRID_COLS,
    GRID_ROWS,
    TILE_PX,
    BaseCapture,
    CaptureError,
    CaptureGeometryError,
    WindowGeometry,
    frame_change_ratio,
)


class StaticCapture(BaseCapture):
    """Test double: returns a pre-built frame and geometry, no OS calls."""

    def __init__(self, settings, frame, geometry):
        super().__init__(settings)
        self._frame = frame
        self._static_geometry = geometry

    def find_window(self, title_pattern: str = "mGBA") -> WindowGeometry:
        self._geometry = self._static_geometry
        return self._geometry

    def capture_frame(self) -> Image.Image:
        return self._frame


def make_game_image() -> Image.Image:
    """Deterministic 240x160 'GBA framebuffer' with per-pixel structure."""
    img = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT))
    px = img.load()
    for y in range(GBA_HEIGHT):
        for x in range(GBA_WIDTH):
            px[x, y] = (x % 256, y % 256, (x * 7 + y * 13) % 256)
    return img


def make_window_frame(
    game: Image.Image,
    emu_scale: int = 3,
    backing_scale: float = 1.0,
    titlebar_pts: int = 0,
    bars_px: tuple[int, int] = (0, 0),
):
    """Build a synthetic physical-pixel window capture plus its WindowGeometry.

    Layout (physical px): [titlebar strip] above [content = bars + centered game].
    emu_scale * backing_scale must be an integer for pixel-exact assertions.
    """
    total_scale = emu_scale * backing_scale
    assert total_scale == int(total_scale)
    total_scale = int(total_scale)

    game_w, game_h = GBA_WIDTH * total_scale, GBA_HEIGHT * total_scale
    bar_x, bar_y = bars_px
    content_w, content_h = game_w + bar_x, game_h + bar_y
    titlebar_px = round(titlebar_pts * backing_scale)

    frame = Image.new("RGB", (content_w, content_h + titlebar_px), (40, 40, 40))
    scaled_game = game.resize((game_w, game_h), Image.NEAREST)
    frame.paste(scaled_game, (bar_x // 2, titlebar_px + bar_y // 2))

    geometry = WindowGeometry(
        x=0,
        y=0,
        width=round(content_w / backing_scale),
        height=round(content_h / backing_scale) + titlebar_pts,
        scale_factor=backing_scale,
        content_offset=(0, titlebar_pts),
    )
    return frame, geometry


def crop_with(settings=None, **frame_kwargs):
    game = make_game_image()
    frame, geometry = make_window_frame(game, **frame_kwargs)
    cap = StaticCapture(settings or Settings(), frame, geometry)
    cap.find_window()
    return game, cap.crop_to_viewport(cap.capture_frame())


# ---------------------------------------------------------------- crop math

def test_crop_exact_integer_scale_is_pixel_perfect():
    game, viewport = crop_with(emu_scale=3)
    assert viewport.size == (GBA_WIDTH, GBA_HEIGHT)
    assert viewport.tobytes() == game.tobytes()


def test_crop_handles_retina_scale_and_titlebar():
    game, viewport = crop_with(emu_scale=3, backing_scale=2.0, titlebar_pts=28)
    assert viewport.size == (GBA_WIDTH, GBA_HEIGHT)
    assert viewport.tobytes() == game.tobytes()


def test_crop_strips_pillarbox_bars():
    game, viewport = crop_with(emu_scale=3, bars_px=(120, 0))
    assert viewport.tobytes() == game.tobytes()


def test_crop_strips_letterbox_bars():
    game, viewport = crop_with(emu_scale=3, bars_px=(0, 80))
    assert viewport.tobytes() == game.tobytes()


def test_crop_rejects_non_integer_emulator_scale():
    game = make_game_image()
    frame = game.resize((600, 400), Image.BILINEAR)  # 2.5x: no integer fit
    geometry = WindowGeometry(
        x=0, y=0, width=600, height=400, scale_factor=1.0, content_offset=(0, 0)
    )
    cap = StaticCapture(Settings(), frame, geometry)
    cap.find_window()
    with pytest.raises(CaptureGeometryError):
        cap.crop_to_viewport(cap.capture_frame())


def test_crop_rejects_window_smaller_than_gba_framebuffer():
    game = make_game_image()
    frame = game.resize((200, 120), Image.BILINEAR)
    geometry = WindowGeometry(
        x=0, y=0, width=200, height=120, scale_factor=1.0, content_offset=(0, 0)
    )
    cap = StaticCapture(Settings(), frame, geometry)
    cap.find_window()
    with pytest.raises(CaptureGeometryError):
        cap.crop_to_viewport(cap.capture_frame())


def test_crop_requires_find_window_first():
    game = make_game_image()
    frame, geometry = make_window_frame(game)
    cap = StaticCapture(Settings(), frame, geometry)
    with pytest.raises(CaptureError):
        cap.crop_to_viewport(frame)  # find_window never called


# ------------------------------------------------------ grid preprocessing

def test_preprocess_output_is_upscaled_by_configured_factor():
    settings = Settings(upscale_factor=3)
    cap = StaticCapture(settings, Image.new("RGB", (1, 1)), None)
    viewport = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (0, 0, 0))
    out = cap.preprocess_for_llm(viewport)
    assert out.size == (GBA_WIDTH * 3, GBA_HEIGHT * 3)


def test_preprocess_draws_grid_lines_on_tile_boundaries():
    settings = Settings(upscale_factor=3)
    cap = StaticCapture(settings, Image.new("RGB", (1, 1)), None)
    viewport = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (0, 0, 0))
    out = cap.preprocess_for_llm(viewport)
    cell = TILE_PX * 3

    # On a black input, every interior tile boundary must be brighter than black.
    for col in range(1, GRID_COLS):
        assert sum(out.getpixel((col * cell, out.height // 2))) > 0
    for row in range(1, GRID_ROWS):
        assert sum(out.getpixel((out.width // 2, row * cell))) > 0

    # Cell centers (away from lines and corner labels) stay untouched.
    assert out.getpixel((cell // 2 + cell * 5, cell // 2 + cell * 5)) == (0, 0, 0)


def test_preprocess_renders_labels_in_every_corner_cell():
    settings = Settings(upscale_factor=3)
    cap = StaticCapture(settings, Image.new("RGB", (1, 1)), None)
    viewport = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (0, 0, 0))
    out = cap.preprocess_for_llm(viewport)
    cell = TILE_PX * 3

    corners = [(0, 0), (GRID_COLS - 1, 0), (0, GRID_ROWS - 1), (GRID_COLS - 1, GRID_ROWS - 1)]
    for col, row in corners:
        region = out.crop((col * cell, row * cell, col * cell + cell, row * cell + cell))
        # Label glyph/background must put non-black pixels inside the cell,
        # not merely on its boundary lines.
        inner = region.crop((2, 2, cell - 2, cell - 2))
        assert inner.getbbox() is not None, f"no label drawn in cell ({col},{row})"


# ------------------------------------------------------ frame change ratio

def test_change_ratio_is_zero_for_identical_frames():
    frame = make_game_image()
    assert frame_change_ratio(frame, frame.copy()) == 0.0


def test_change_ratio_is_one_when_everything_changes():
    black = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (0, 0, 0))
    white = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (255, 255, 255))
    assert frame_change_ratio(black, white) == 1.0


def test_change_ratio_counts_exactly_the_changed_region():
    before = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (0, 0, 0))
    after = before.copy()
    after.paste(Image.new("RGB", (24, 16), (255, 255, 255)), (100, 80))
    expected = (24 * 16) / (GBA_WIDTH * GBA_HEIGHT)
    assert frame_change_ratio(before, after) == pytest.approx(expected)


def test_change_ratio_ignores_subthreshold_noise():
    before = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (100, 100, 100))
    after = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (103, 103, 103))
    assert frame_change_ratio(before, after) == 0.0


def test_change_ratio_rejects_mismatched_sizes():
    a = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT))
    b = Image.new("RGB", (120, 80))
    with pytest.raises(ValueError):
        frame_change_ratio(a, b)


# --------------------------------------------------------------------------
# Dialogue/text-box detection (Milestone 7 follow-up: a text box covers ~26%
# of the frame and is indistinguishable from movement by pixel ratio alone)
# --------------------------------------------------------------------------

def _floor_frame():
    """FireRed-ish floor: warm yellow tiles, luma well below white."""
    return Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (200, 176, 112))


def _with_text_box(frame):
    """Paint the standard message box: white interior strip across the
    bottom three tile-rows, dark border. Interior is 255 — measured level
    of real mGBA-captured FireRed UI whites (session 18 calibration)."""
    boxed = frame.copy()
    boxed.paste(Image.new("RGB", (GBA_WIDTH - 12, 42), (40, 56, 64)), (6, 114))
    boxed.paste(Image.new("RGB", (GBA_WIDTH - 20, 34), (255, 255, 255)), (10, 118))
    return boxed


def test_text_box_detected():
    from core.capture.base import detect_text_box
    assert detect_text_box(_with_text_box(_floor_frame())) is True


def test_plain_floor_is_not_a_text_box():
    from core.capture.base import detect_text_box
    assert detect_text_box(_floor_frame()) is False


def test_white_furniture_outside_band_is_not_a_text_box():
    from core.capture.base import detect_text_box
    frame = _floor_frame()
    # white bed/table in the middle of the room, above the message-box band
    frame.paste(Image.new("RGB", (40, 40), (250, 250, 250)), (30, 40))
    assert detect_text_box(frame) is False


def test_text_box_with_printed_text_still_detected():
    from core.capture.base import detect_text_box
    boxed = _with_text_box(_floor_frame())
    # dark glyph pixels sprinkle the interior without breaking detection
    for x in range(16, 200, 3):
        boxed.putpixel((x, 130), (72, 72, 72))
        boxed.putpixel((x + 1, 138), (72, 72, 72))
    assert detect_text_box(boxed) is True


# --------------------------------------------------------------------------
# UI-overlay detector: any large near-white region anywhere in the frame
# (dialogue box, side menu panel, full-screen menu).
# --------------------------------------------------------------------------

def test_ui_overlay_solid_color_overworld_is_false():
    """Solid-color frame (like FakeCapture) with zero white pixels → False."""
    from core.capture.base import detect_ui_overlay
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (80, 120, 80))
    assert detect_ui_overlay(frame) is False


def test_ui_overlay_floor_with_scattered_white_pixels_is_false():
    """FireRed-ish floor with bedsheet / window white pixels stays below threshold."""
    from core.capture.base import detect_ui_overlay
    frame = _floor_frame()
    # Simulate a white bedsheet / window (same pattern as
    # test_white_furniture_outside_band_is_not_a_text_box): 40×40 = 1600 px
    # = 4.2% of frame — below the 10% threshold.
    frame.paste(Image.new("RGB", (40, 40), (250, 250, 250)), (30, 40))
    assert detect_ui_overlay(frame) is False


def test_ui_overlay_fully_dark_frame_is_false():
    """A pitch-black frame has no white pixels → False."""
    from core.capture.base import detect_ui_overlay
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (0, 0, 0))
    assert detect_ui_overlay(frame) is False


def test_ui_overlay_bottom_dialogue_band_is_true():
    """Standard message box (220×34 white band) fires the overlay detector.

    The band covers 7 480 px = 19.5% of the frame, well above the 10%
    threshold. box_open takes priority in agent.py; this confirms both
    detectors fire together, as required.
    """
    from core.capture.base import detect_ui_overlay
    boxed = _with_text_box(_floor_frame())
    assert detect_ui_overlay(boxed) is True


def test_ui_overlay_side_menu_panel_is_true():
    """An 80×100 white menu panel at the right edge of the screen → True.

    80×100 = 8 000 px = 20.8% of the 240×160 frame, above the 10% threshold.
    """
    from core.capture.base import detect_ui_overlay
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (80, 120, 80))
    # Right-side menu panel (e.g. FireRed battle menu or item list);
    # interior 255 = measured real mGBA UI white (session 18 calibration)
    frame.paste(Image.new("RGB", (80, 100), (255, 255, 255)), (150, 10))
    assert detect_ui_overlay(frame) is True


def test_void_cells_detected_on_black_band():
    """Out-of-bounds void left of a room: 3 solid-black tile columns."""
    from core.capture.base import detect_void_cells
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (80, 120, 80))
    frame.paste(Image.new("RGB", (48, GBA_HEIGHT), (0, 0, 0)), (0, 0))
    cells = detect_void_cells(frame)
    assert cells == {(col, row) for col in range(3) for row in range(10)}


def test_dark_textured_floor_is_not_void():
    """A dim cave-ish floor (luma ~40) must not read as out-of-bounds."""
    from core.capture.base import detect_void_cells
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (40, 40, 48))
    assert detect_void_cells(frame) == set()


def test_void_free_room_has_no_cells():
    from core.capture.base import detect_void_cells
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (80, 120, 80))
    assert detect_void_cells(frame) == set()


def test_ui_overlay_bright_scattered_floor_is_false():
    """30%+ near-white pixels spread as alternating dots — bright tilework,
    not a UI panel. The whole-frame fraction alone would have said True; a
    false positive here is a soft-lock (prompt asserts "movement is locked"
    and the frozen-frame watchdog stops counting) — the contiguous-block
    requirement must say False."""
    from core.capture.base import detect_ui_overlay
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (80, 120, 80))
    for y in range(0, GBA_HEIGHT, 2):
        for x in range(0, GBA_WIDTH, 3):
            frame.putpixel((x, y), (250, 250, 250))
    assert detect_ui_overlay(frame) is False


def test_ui_overlay_white_furniture_blocks_too_small_to_be_ui():
    """Two separate 3x2-cell solid white rects (beds/tables) + scattered
    bright pixels cross the 10% fraction gate but form no 4x2 block."""
    from core.capture.base import detect_ui_overlay
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (80, 120, 80))
    frame.paste(Image.new("RGB", (48, 32), (250, 250, 250)), (16, 16))
    frame.paste(Image.new("RGB", (48, 32), (250, 250, 250)), (160, 96))
    for y in range(64, 96, 2):
        for x in range(0, GBA_WIDTH, 3):
            frame.putpixel((x, y), (250, 250, 250))
    assert detect_ui_overlay(frame) is False


def test_ui_overlay_outdoor_house_siding_is_false():
    """Pallet Town house siding — a large LIGHT-GRAY block (luma ~236, GBA
    palette whites top out at 251 outdoors) — must not read as a UI panel.

    Session 18 (2026-06-11, overnight): the detector fired on every outdoor
    frame for 1,705 consecutive steps; the withheld SCREEN CHECK absence
    assertion let the model hallucinate a pause menu onto clean overworld
    frames and toggle START for 4.2 hours. Real menu/dialogue interiors
    render at luma 255 in mGBA captures; siding stays ≤251 — the white gate
    must sit between them.
    """
    from core.capture.base import detect_ui_overlay
    frame = Image.new("RGB", (GBA_WIDTH, GBA_HEIGHT), (96, 160, 96))
    # house wall: 80x56 px (5x3.5 tile cells) of light-gray siding = 11.7%
    # of the frame — over the 10% fraction gate, solid 4x2+ cell block
    frame.paste(Image.new("RGB", (80, 56), (236, 236, 236)), (32, 64))
    assert detect_ui_overlay(frame) is False
