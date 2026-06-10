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
