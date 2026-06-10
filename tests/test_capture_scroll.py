"""Camera-scroll estimation between consecutive viewports (vision-pure
proprioception). Synthetic worlds: per-tile random colors make wrong
alignments score ~1.0 and the true alignment ~0.0."""

import random

import pytest
from PIL import Image

from core.capture import estimate_scroll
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


# ---------------------------------------------------------------------------
# Mid-scroll captures (live session 10, steps 5-7): a capture taken while the
# camera is still scrolling sits BETWEEN tile alignments (e.g. 13 of 16 px).
# No 16px-quantized candidate matches and the frames read as a fake "scene
# change". The pixel-level refinement pass must snap these to the nearest
# tile instead.
# ---------------------------------------------------------------------------

def window_px(world: Image.Image, px: int, py: int) -> Image.Image:
    return world.crop((px, py, px + 240, py + 160))


def noise_world(seed: int = 11, width: int = 480, height: int = 384) -> Image.Image:
    """Per-PIXEL noise: real pixel art is textured everywhere, so a few px of
    misalignment ruins every tile candidate (live frames hit 21% residual at
    the best tile; solid-color tiles only mismatch at their boundaries)."""
    rng = random.Random(seed)
    return Image.frombytes("RGB", (width, height),
                           rng.randbytes(width * height * 3))


NOISE = noise_world()


def test_mid_scroll_vertical_snaps_to_nearest_tile():
    before = window_px(NOISE, 5 * TILE_PX, 5 * TILE_PX)
    after = window_px(NOISE, 5 * TILE_PX, 5 * TILE_PX + 13)   # 13px into a step down
    estimate = estimate_scroll(before, after)
    assert (estimate.dx_tiles, estimate.dy_tiles) == (0, 1)
    assert estimate.matched


def test_mid_scroll_horizontal_snaps_to_nearest_tile():
    before = window_px(NOISE, 5 * TILE_PX, 5 * TILE_PX)
    after = window_px(NOISE, 5 * TILE_PX + 13, 5 * TILE_PX)
    estimate = estimate_scroll(before, after)
    assert (estimate.dx_tiles, estimate.dy_tiles) == (1, 0)
    assert estimate.matched


def test_mid_scroll_diagonal_snaps_both_axes():
    before = window_px(NOISE, 6 * TILE_PX, 6 * TILE_PX)
    after = window_px(NOISE, 6 * TILE_PX + 13, 6 * TILE_PX - 13)
    estimate = estimate_scroll(before, after)
    assert (estimate.dx_tiles, estimate.dy_tiles) == (1, -1)
    assert estimate.matched


def test_scene_change_not_rescued_by_refinement():
    other = patterned_world(seed=99)
    estimate = estimate_scroll(window(WORLD, 5, 5), window(other, 5, 5))
    assert not estimate.matched
