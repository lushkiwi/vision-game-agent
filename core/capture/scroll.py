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

A capture can also land while the camera is STILL SCROLLING (live session 10:
13 of 16 px into a step — a 280ms hold occasionally starts a second step the
settle window doesn't cover). Then no tile-quantized candidate matches and
the frames would read as a fake scene change, so a refinement pass re-searches
the coarse best's neighborhood at pixel resolution and snaps to the nearest
tile; a genuine scene change finds no low-residual pixel alignment either and
stays unmatched.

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
REFINE_WINDOW_PX = TILE_PX - 1   # pixel search radius around the coarse best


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


def _refine_pixelwise(before: Image.Image, after: Image.Image,
                      radius_px: int,
                      min_luma_delta: int) -> tuple[tuple[int, int], float]:
    """Exhaustive pixel-resolution search over the whole shift range.

    The coarse pass offers no usable gradient when every candidate misses
    (densely textured frames make a 3px misalignment as bad as a 3-tile one),
    so the refinement cannot trust the coarse best as a center — it sweeps
    the full radius. ~127x127 ≈ 16k cheap histogram diffs (~1.2s), and it
    only runs when the coarse pass failed — i.e. on mid-scroll captures and
    genuine scene changes.
    """
    best, best_residual = (0, 0), None
    for dy in range(-radius_px, radius_px + 1):
        for dx in range(-radius_px, radius_px + 1):
            residual = _alignment_residual(before, after, dx, dy, min_luma_delta)
            if best_residual is None or residual < best_residual:
                best, best_residual = (dx, dy), residual
    return best, best_residual


def estimate_scroll(before: Image.Image, after: Image.Image,
                    max_tiles: int = MAX_SHIFT_TILES,
                    min_luma_delta: int = 8) -> ScrollEstimate:
    """Best tile-quantized alignment between two equal-size viewports.

    Candidates are tried nearest-first and a strictly smaller residual is
    required to displace the incumbent, so degenerate (uniform) frames
    resolve to (0, 0) rather than an arbitrary shift. A coarse miss falls
    through to the pixel-resolution refinement (mid-scroll captures).
    """
    if before.size != after.size:
        raise ValueError(f"frame sizes differ: {before.size} vs {after.size}")
    before_l = before.convert("L")
    after_l = after.convert("L")
    candidates = sorted(
        ((dx, dy)
         for dx in range(-max_tiles, max_tiles + 1)
         for dy in range(-max_tiles, max_tiles + 1)),
        key=lambda c: (abs(c[0]) + abs(c[1]), abs(c[1])),
    )
    best, best_residual = (0, 0), None
    for dx, dy in candidates:
        residual = _alignment_residual(
            before_l, after_l, dx * TILE_PX, dy * TILE_PX, min_luma_delta)
        if best_residual is None or residual < best_residual:
            best, best_residual = (dx, dy), residual

    if best_residual > MATCH_MAX_RESIDUAL:
        (px, py), refined = _refine_pixelwise(
            before_l, after_l, max_tiles * TILE_PX + REFINE_WINDOW_PX,
            min_luma_delta)
        if refined <= MATCH_MAX_RESIDUAL:
            # mid-scroll capture: a begun step always completes, so the
            # in-flight fraction belongs to the tile it is walking into
            return ScrollEstimate(round(px / TILE_PX), round(py / TILE_PX),
                                  round(refined, 4), True)

    return ScrollEstimate(best[0], best[1], round(best_residual, 4),
                          best_residual <= MATCH_MAX_RESIDUAL)
