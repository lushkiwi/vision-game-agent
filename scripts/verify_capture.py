#!/usr/bin/env python3
"""M1 — Capture Isolation verification (ARCHITECTURE.md §6).

Proves the capture pipeline end-to-end with zero AI involved:
window targeting → raw grab → 240x160 viewport crop → upscaled grid overlay.

Usage:
    1. Launch mGBA with a ROM loaded and the window visible.
    2. .venv/bin/python scripts/verify_capture.py
    3. Inspect the PNGs written under runs/verify_capture_<timestamp>/.
"""

import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import ImageStat

from config import load_settings
from core.capture import GBA_HEIGHT, GBA_WIDTH, CaptureError, create_capture

# Below this luma standard deviation the frame is essentially flat — the
# classic symptom of capturing a black/blank surface instead of the game.
MIN_LUMA_STDDEV = 5.0


def main() -> int:
    settings = load_settings()
    out_dir = settings.runs_dir / f"verify_capture_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    print(f"M1 capture verification → {out_dir}\n")

    capture = create_capture(settings)

    geometry = capture.find_window(settings.window_title)
    check(
        "window found",
        True,
        f"{geometry.width}x{geometry.height}pt at ({geometry.x},{geometry.y}), "
        f"scale {geometry.scale_factor:g}x, "
        f"chrome offset {geometry.content_offset}pt",
    )

    frame = capture.capture_frame()
    frame.save(out_dir / "frame_raw.png")
    check("raw frame captured", frame.width > 0, f"{frame.width}x{frame.height}px")

    viewport = capture.crop_to_viewport(frame)
    viewport.save(out_dir / "viewport.png")
    check(
        "viewport is exactly 240x160",
        viewport.size == (GBA_WIDTH, GBA_HEIGHT),
        f"got {viewport.size[0]}x{viewport.size[1]}",
    )

    stddev = ImageStat.Stat(viewport.convert("L")).stddev[0]
    check(
        "viewport has real content (not black/flat)",
        stddev > MIN_LUMA_STDDEV,
        f"luma stddev {stddev:.1f} (threshold {MIN_LUMA_STDDEV})",
    )

    grid = capture.preprocess_for_llm(viewport)
    grid.save(out_dir / "grid.png")
    expected = (GBA_WIDTH * settings.upscale_factor, GBA_HEIGHT * settings.upscale_factor)
    check(
        f"grid image is {expected[0]}x{expected[1]} ({settings.upscale_factor}x upscale)",
        grid.size == expected,
        f"got {grid.size[0]}x{grid.size[1]}",
    )

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{'=' * 60}")
    print(f"automated checks: {len(results) - len(failed)}/{len(results)} passed")
    print(f"output: {out_dir.resolve()}\n")
    print("human checklist (open grid.png):")
    print("  - the game frame is fully visible — no title bar, no desktop")
    print("  - grid lines sit ON tile boundaries (fences/doors align to cells)")
    print("  - cell labels A1..O10 are pin-sharp and legible")
    print("  - the player sprite is centered around column H, rows 5-6")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CaptureError as exc:
        print(f"\nCAPTURE ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
