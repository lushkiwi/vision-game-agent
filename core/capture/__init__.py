"""Capture backend factory (ARCHITECTURE.md §3.1).

Imports are lazy and live inside create_capture so each platform only ever
imports its own backend's dependencies.
"""

import sys

from config import Settings, load_settings

from .base import (
    GBA_HEIGHT,
    GBA_WIDTH,
    GRID_COLS,
    GRID_ROWS,
    TILE_PX,
    BaseCapture,
    CaptureError,
    CaptureGeometryError,
    CapturePermissionError,
    UnsupportedPlatformError,
    WindowGeometry,
    WindowNotFoundError,
    VOID_FADE_MAX_CELLS,
    detect_text_box,
    detect_ui_overlay,
    detect_void_cells,
    frame_change_ratio,
)
from .scroll import ScrollEstimate, estimate_scroll

__all__ = [
    "GBA_HEIGHT", "GBA_WIDTH", "GRID_COLS", "GRID_ROWS", "TILE_PX",
    "BaseCapture", "CaptureError", "CaptureGeometryError",
    "CapturePermissionError", "UnsupportedPlatformError",
    "WindowGeometry", "WindowNotFoundError", "create_capture",
    "VOID_FADE_MAX_CELLS",
    "detect_text_box",
    "detect_ui_overlay",
    "detect_void_cells",
    "frame_change_ratio",
    "ScrollEstimate",
    "estimate_scroll",
]


def create_capture(settings: Settings | None = None) -> BaseCapture:
    settings = settings or load_settings()
    if sys.platform == "darwin":
        from .macos import QuartzCapture
        return QuartzCapture(settings)
    if sys.platform == "win32":
        from .windows import DXGICapture
        return DXGICapture(settings)   # Phase 4 stub: methods raise NotImplementedError
    if sys.platform.startswith("linux"):
        raise UnsupportedPlatformError(
            "Linux X11/Xvfb backend is planned but not yet implemented "
            "(ARCHITECTURE.md §3.2 — M1 ships macOS only)"
        )
    raise UnsupportedPlatformError(f"no capture backend for {sys.platform!r}")
