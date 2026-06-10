"""macOS capture backend: Quartz CGWindowListCreateImage via pyobjc.

ARCHITECTURE.md §3.2 / §7: requires the Screen Recording permission (TCC) for
the process running the agent (your terminal or IDE). CGWindowListCreateImage
is deprecated since macOS 14; if it stops returning images, capture falls back
to the `screencapture -l <window>` CLI, and the long-term migration path is
ScreenCaptureKit.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import Quartz
from PIL import Image

from .base import (
    BaseCapture,
    CaptureError,
    CapturePermissionError,
    WindowGeometry,
    WindowNotFoundError,
)

PERMISSION_HELP = (
    "grant Screen Recording permission to this terminal/IDE in "
    "System Settings → Privacy & Security → Screen Recording, then restart it"
)


class QuartzCapture(BaseCapture):
    def __init__(self, settings):
        super().__init__(settings)
        self._window_id: int | None = None

    # ------------------------------------------------------------- finding

    def find_window(self, title_pattern: str = "mGBA") -> WindowGeometry:
        self._ensure_screen_recording_permission()
        pattern = re.compile(title_pattern, re.IGNORECASE)

        window_list = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        ) or []

        candidates = []
        for info in window_list:
            if info.get(Quartz.kCGWindowLayer, 1) != 0:
                continue  # skip menus, status items, overlays
            name = info.get(Quartz.kCGWindowName) or ""
            owner = info.get(Quartz.kCGWindowOwnerName) or ""
            if not (pattern.search(name) or pattern.search(owner)):
                continue
            bounds = info[Quartz.kCGWindowBounds]
            if bounds["Width"] < 240 or bounds["Height"] < 160:
                continue  # aux windows (logs, palettes) smaller than the GBA screen
            candidates.append((bounds["Width"] * bounds["Height"], info, bounds))

        if not candidates:
            raise WindowNotFoundError(
                f"no on-screen window matches {title_pattern!r} — is mGBA "
                "running with a ROM loaded? (If its window is definitely open, "
                f"{PERMISSION_HELP}: without it macOS hides window titles.)"
            )

        _, info, bounds = max(candidates, key=lambda c: c[0])
        self._window_id = int(info[Quartz.kCGWindowNumber])

        # Probe one capture to measure the Retina backing scale empirically:
        # physical px / logical points avoids an AppKit/NSScreen dependency.
        probe = self._copy_window_image()
        if probe is None:
            probe_img = self._capture_via_screencapture()
            probe_width = probe_img.width
        else:
            probe_width = Quartz.CGImageGetWidth(probe)
        scale = probe_width / bounds["Width"]

        self._geometry = WindowGeometry(
            x=int(bounds["X"]),
            y=int(bounds["Y"]),
            width=int(bounds["Width"]),
            height=int(bounds["Height"]),
            scale_factor=scale,
            content_offset=(0, self.settings.macos_titlebar_points),
        )
        return self._geometry

    # ------------------------------------------------------------ capturing

    def capture_frame(self) -> Image.Image:
        if self._window_id is None:
            self.find_window(self.settings.window_title)

        cg_image = self._copy_window_image()
        if cg_image is None or Quartz.CGImageGetWidth(cg_image) == 0:
            # Deprecated API path failed (macOS 14+ tightening) — CLI fallback.
            return self._capture_via_screencapture()
        return self._cgimage_to_pil(cg_image)

    def _copy_window_image(self):
        return Quartz.CGWindowListCreateImage(
            Quartz.CGRectNull,
            Quartz.kCGWindowListOptionIncludingWindow,
            self._window_id,
            Quartz.kCGWindowImageBoundsIgnoreFraming
            | Quartz.kCGWindowImageBestResolution,
        )

    @staticmethod
    def _cgimage_to_pil(cg_image) -> Image.Image:
        width = Quartz.CGImageGetWidth(cg_image)
        height = Quartz.CGImageGetHeight(cg_image)
        bytes_per_row = Quartz.CGImageGetBytesPerRow(cg_image)
        provider = Quartz.CGImageGetDataProvider(cg_image)
        data = bytes(Quartz.CGDataProviderCopyData(provider))
        # Window captures are 32-bit little-endian ARGB = BGRA in memory; the
        # window is opaque so premultiplied alpha is effectively a no-op.
        image = Image.frombuffer(
            "RGBA", (width, height), data, "raw", "BGRA", bytes_per_row, 1
        )
        return image.convert("RGB")

    def _capture_via_screencapture(self) -> Image.Image:
        """Fallback: `screencapture -l` (no shadow, silent, Retina-resolution)."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "window.png"
            result = subprocess.run(
                ["screencapture", "-x", "-o", "-l", str(self._window_id), str(out)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0 or not out.is_file():
                raise CaptureError(
                    "both CGWindowListCreateImage and the screencapture CLI "
                    f"failed for window {self._window_id} "
                    f"({result.stderr.strip() or 'no output'}) — {PERMISSION_HELP}"
                )
            return Image.open(out).convert("RGB")

    # ----------------------------------------------------------- permissions

    @staticmethod
    def _ensure_screen_recording_permission() -> None:
        preflight = getattr(Quartz, "CGPreflightScreenCaptureAccess", None)
        if preflight is None:
            return  # ancient macOS: no TCC gate to check
        if preflight():
            return
        request = getattr(Quartz, "CGRequestScreenCaptureAccess", None)
        if request is not None:
            request()  # registers the app in the Screen Recording pane + prompts
        raise CapturePermissionError(
            f"Screen Recording permission is not granted — {PERMISSION_HELP}"
        )
