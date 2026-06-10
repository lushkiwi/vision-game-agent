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

    print(f"{'frame':<58} {'box':>5} {'ui':>5} {'band%':>7} {'white%':>7} "
          f"{'cells':>6} {'block':>6}")
    groups: dict[tuple[bool, bool], list[float]] = {}
    for name, viewport in frames:
        m = metrics(viewport)
        print(f"{Path(name).name[-58:]:<58} {str(m['box']):>5} {str(m['ui']):>5} "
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
