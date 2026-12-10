"""Capture abstraction: window targeting, viewport crop, VLM preprocessing.

Implements the BaseCapture contract from ARCHITECTURE.md §2.1. Platform
backends (core/capture/macos.py, windows.py, x11.py) supply find_window and
capture_frame; the crop and grid math here is shared by all of them.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageDraw, ImageFont

from config import Settings

# GBA framebuffer geometry: 240x160 px, 16x16 px overworld metatiles.
GBA_WIDTH = 240
GBA_HEIGHT = 160
TILE_PX = 16
GRID_COLS = GBA_WIDTH // TILE_PX      # 15
GRID_ROWS = GBA_HEIGHT // TILE_PX     # 10
COLUMN_LABELS = "ABCDEFGHIJKLMNO"     # one letter per grid column

GRID_LINE_COLOR = (255, 255, 255)
GRID_LABEL_COLOR = (255, 255, 0)      # yellow reads well over FireRed palettes
GRID_LABEL_BG = (0, 0, 0)


class CaptureError(RuntimeError):
    """Base class for all capture failures."""


class WindowNotFoundError(CaptureError):
    """No window matched the configured title pattern."""


class CaptureGeometryError(CaptureError):
    """Window content does not reduce to a clean 240x160 viewport."""


class CapturePermissionError(CaptureError):
    """The OS denied screen capture (e.g. macOS Screen Recording TCC)."""


class UnsupportedPlatformError(CaptureError):
    """No capture backend exists for this platform."""


def frame_change_ratio(
    before: Image.Image, after: Image.Image, min_luma_delta: int = 8
) -> float:
    """Fraction of pixels whose luma changed by more than min_luma_delta.

    Empirical FireRed baselines (M2, live): a d-pad tap that turns the player
    in place changes ~0.003 of the viewport; a one-tile step with camera
    scroll changes ~0.44. The delta floor absorbs compositor/scaling noise.
    """
    if before.size != after.size:
        raise ValueError(f"frame sizes differ: {before.size} vs {after.size}")
    diff = ImageChops.difference(before.convert("L"), after.convert("L"))
    histogram = diff.histogram()
    changed = sum(histogram[min_luma_delta + 1:])
    return changed / (diff.width * diff.height)


# The FireRed message box: white interior strip spanning the bottom ~3 tile
# rows. Band excludes the outer border tiles so floor showing at the box's
# rounded corners doesn't dilute the white fraction.
TEXT_BOX_BAND = (12, 118, GBA_WIDTH - 12, 152)   # (left, top, right, bottom)
TEXT_BOX_WHITE_LUMA = 200
TEXT_BOX_MIN_WHITE_FRACTION = 0.5

# General UI-overlay detector. Two conditions, BOTH required:
#  1. whole-frame near-white fraction ≥ UI_WHITE_FRACTION (calibration
#     2026-06-10, real frames: no-UI 1.7-6.3%, dialogue/menu 22-25%), and
#  2. a contiguous UI_BLOCK_COLS x UI_BLOCK_ROWS block of solidly-white tile
#     cells — real FireRed panels are solid rectangles spanning many tiles;
#     bright floors scatter white without forming one, and white furniture
#     (beds ~3x2 cells) stays under the block size.
# A false positive here is a soft-lock: the prompt asserts "a menu is open,
# movement is locked" and the frozen-frame watchdog stops counting.
# Note: small yes/no popups (~4-6% of frame) fall below the fraction gate —
# FireRed always pairs them with an open dialogue band, which detect_text_box
# catches first.
# UI_WHITE_LUMA recalibration 2026-06-11 (session 18 overnight frames):
# Pallet Town house siding is luma ~224-251 and forms a 5x3-cell block — at
# the old gate of 220 the detector fired on EVERY outdoor frame (1,705
# straight steps → a 4.2-hour menu-toggle soft-lock). Real menu/dialogue
# interiors render at exactly 255 in mGBA captures (dialogue band 95.2%
# ≥255; outdoor frames 0.0% ≥252). 250 splits the bands with margin.
UI_WHITE_LUMA = 250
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
    caller must check box_open first to route to the appropriate feedback
    branch. Bright-but-scattered frames (sunny tilework, white furniture)
    are rejected by the contiguous block requirement — see the constants
    block for why a false positive matters.
    """
    gray = viewport.convert("L")
    white = sum(gray.histogram()[UI_WHITE_LUMA:])
    if white / (gray.width * gray.height) < UI_WHITE_FRACTION:
        return False
    return _has_white_block(_white_cell_grid(viewport))


# Out-of-bounds void: the pure-black region beyond room walls. A cell is
# void when ≥95% of its pixels are near-black. A mostly-void frame is a
# fade/battle transition, not room geometry — callers must skip those
# (marking them would wall off the entire map).
VOID_LUMA = 16
VOID_CELL_FRACTION = 0.95
VOID_FADE_MAX_CELLS = 90    # >60% of the 150 cells = a fade, not room void


def detect_void_cells(viewport: Image.Image) -> set[tuple[int, int]]:
    """Screen-grid cells (col, row), 0-indexed, that are out-of-bounds black
    void on a 240x160 viewport. The prompt already SAYS void is impassable
    (game_knowledge.md) and the model walks at it anyway — sessions 12-13;
    this detector exists so the world map can assert it mechanically."""
    gray = viewport.convert("L")
    cells = set()
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            cell = gray.crop((col * TILE_PX, row * TILE_PX,
                              (col + 1) * TILE_PX, (row + 1) * TILE_PX))
            dark = sum(cell.histogram()[:VOID_LUMA])
            if dark / (TILE_PX * TILE_PX) >= VOID_CELL_FRACTION:
                cells.add((col, row))
    return cells


def detect_text_box(viewport: Image.Image) -> bool:
    """Is a dialogue/message box open at the bottom of a 240x160 viewport?

    A text box covers ~26% of the frame, which frame_change_ratio cannot
    distinguish from a tile step (session 4 flight recorder, 2026-06-09) —
    so the box state is detected explicitly: the box interior is near-white,
    a color the FireRed floor/furniture band never dominates.
    """
    band = viewport.convert("L").crop(TEXT_BOX_BAND)
    histogram = band.histogram()
    white = sum(histogram[TEXT_BOX_WHITE_LUMA:])
    return white / (band.width * band.height) >= TEXT_BOX_MIN_WHITE_FRACTION


@dataclass
class WindowGeometry:
    x: int                              # window origin, logical (point) coords
    y: int
    width: int                          # logical size
    height: int
    scale_factor: float                 # physical px per logical point (Retina/DPI)
    content_offset: tuple[int, int]     # chrome inset (title bar) to drawable area


class BaseCapture(ABC):
    """Find the emulator window, grab pixels, reduce to the GBA framebuffer."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._geometry: WindowGeometry | None = None

    # ------------------------------------------------------------ abstract

    @abstractmethod
    def find_window(self, title_pattern: str = "mGBA") -> WindowGeometry:
        """Locate the emulator window and store/return its geometry.

        Raises WindowNotFoundError. Re-query every frame: the window may
        move, resize, or change displays between loop iterations.
        """

    @abstractmethod
    def capture_frame(self) -> Image.Image:
        """Grab the window's raw pixels (physical px) via the platform backend."""

    # ------------------------------------------------------------ concrete

    def crop_to_viewport(self, frame: Image.Image) -> Image.Image:
        """Reduce a raw window capture to the exact 240x160 GBA framebuffer.

        Steps (ARCHITECTURE.md §2.1): strip chrome via content_offset and
        scale_factor, detect the integer emulator scale, strip letterbox or
        pillarbox bars by center-cropping, downscale to native resolution.
        """
        geo = self._geometry
        if geo is None:
            raise CaptureError("crop_to_viewport called before find_window")

        offset_x = round(geo.content_offset[0] * geo.scale_factor)
        offset_y = round(geo.content_offset[1] * geo.scale_factor)
        content = frame.crop((offset_x, offset_y, frame.width, frame.height))
        cw, ch = content.size

        scale = min(cw // GBA_WIDTH, ch // GBA_HEIGHT)
        if scale < 1:
            raise CaptureGeometryError(
                f"window content {cw}x{ch}px is smaller than the {GBA_WIDTH}x"
                f"{GBA_HEIGHT} GBA framebuffer — is the right window matched?"
            )

        residual_x = cw - GBA_WIDTH * scale
        residual_y = ch - GBA_HEIGHT * scale
        tolerance = self.settings.crop_tolerance_px
        # One large residual = letterbox/pillarbox bars (strippable). Both
        # axes off means a non-integer emulator scale: center-cropping would
        # silently zoom into the frame, so fail fast (§7 edge case 9).
        if residual_x > tolerance and residual_y > tolerance:
            raise CaptureGeometryError(
                f"window content {cw}x{ch}px does not fit an integer GBA scale "
                f"(nearest {scale}x leaves {residual_x}x{residual_y}px "
                "unexplained) — enable integer scaling in mGBA and disable "
                "shaders/filters"
            )

        left = residual_x // 2
        top = residual_y // 2
        game = content.crop(
            (left, top, left + GBA_WIDTH * scale, top + GBA_HEIGHT * scale)
        )
        if scale == 1:
            return game
        return game.resize((GBA_WIDTH, GBA_HEIGHT), Image.NEAREST)

    def preprocess_for_llm(self, viewport: Image.Image) -> Image.Image:
        """Produce the annotated frame the VLM sees.

        Ordering is mandatory: nearest-neighbor upscale FIRST, grid lines and
        cell labels AFTER, so label glyphs render at final resolution and stay
        pin-sharp for the vision encoder (§2.1).
        """
        factor = self.settings.upscale_factor
        upscaled = viewport.resize(
            (GBA_WIDTH * factor, GBA_HEIGHT * factor), Image.NEAREST
        )
        annotated = self._draw_grid(upscaled.convert("RGBA"), factor)
        return annotated.convert("RGB")

    def _draw_grid(self, image: Image.Image, factor: int) -> Image.Image:
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        cell = TILE_PX * factor
        line_fill = (*GRID_LINE_COLOR, self.settings.grid_line_alpha)

        for col in range(1, GRID_COLS):
            x = col * cell
            draw.line([(x, 0), (x, image.height)], fill=line_fill, width=1)
        for row in range(1, GRID_ROWS):
            y = row * cell
            draw.line([(0, y), (image.width, y)], fill=line_fill, width=1)

        font = self._load_font(max(8, int(cell * 0.28)))
        label_alpha = self.settings.grid_label_alpha
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                label = f"{COLUMN_LABELS[col]}{row + 1}"
                x, y = col * cell + 2, row * cell + 1
                bbox = draw.textbbox((x, y), label, font=font)
                draw.rectangle(
                    (bbox[0] - 1, bbox[1] - 1, bbox[2] + 1, bbox[3] + 1),
                    fill=(*GRID_LABEL_BG, label_alpha),
                )
                draw.text((x, y), label, fill=(*GRID_LABEL_COLOR, 255), font=font)

        return Image.alpha_composite(image, overlay)

    @staticmethod
    def _load_font(size: int) -> ImageFont.ImageFont:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1 has no sizable default font
            return ImageFont.load_default()
