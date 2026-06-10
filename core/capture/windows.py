"""Windows capture backend — Phase 4 stub (ARCHITECTURE.md §3.2, §7 risk 4).

Nothing here touches the OS yet: every entry point raises NotImplementedError
so the §3.1 factory can already route win32 while CI on any host imports this
module freely. Windows-only dependencies (dxcam, pywin32) must be imported
lazily INSIDE methods when Phase 4 lands — never at module top.
"""

from PIL import Image

from .base import BaseCapture, WindowGeometry

_PHASE4 = ("Windows capture is a Phase 4 stub — see the DXGICapture "
           "docstring for the implementation map")


class DXGICapture(BaseCapture):
    """DXGI Desktop Duplication capture via dxcam — Phase 4 implementation map.

    Why this backend (§7 risk 4): GDI `BitBlt` returns black frames for
    GPU-composited windows, which is exactly what mGBA's OpenGL/D3D display
    is. `dxcam` reads the DXGI Desktop Duplication output — the composited
    desktop the GPU actually presents — so the GBA frame is always real.

    Planned structure:

    * **Setup** — one process-wide `dxcam.create(output_color="RGB")` camera,
      created lazily on first `capture_frame()`. `camera.grab(region=...)`
      (not `start()`/streaming) keeps the loop logically sequential (§1):
      one fresh frame per agent iteration, no stale buffers.

    * **find_window()** — `win32gui.EnumWindows` + `GetWindowTextW`, regex
      match against the title pattern (same contract as QuartzCapture).
      Geometry from `GetClientRect` + `ClientToScreen` so the title bar and
      borders are excluded via `WindowGeometry.content_offset`. Call
      `SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)` once at startup
      so every coordinate is physical pixels (`scale_factor` stays 1.0 —
      the Windows analogue of the macOS Retina ×2 trap, §7 risk 2).

    * **capture_frame()** — `camera.grab(region=(left, top, right, bottom))`
      with the region recomputed from `find_window()` EVERY frame (§7 risk
      9: the user may move or resize mGBA mid-run). Returns an RGB
      `PIL.Image`; the shared §2.1 crop math reduces it to 240×160.

    * **Fallback** — `PrintWindow(hwnd, hdc, PW_RENDERFULLCONTENT)`: per-
      window capture that survives occlusion (the one thing Desktop
      Duplication cannot do). Used only when the dxcam region grab fails
      its pixel-variance sanity check (the all-black M1 failure mode).

    * **Failure mapping** — no window → WindowNotFoundError; duplication
      device lost (UAC prompt, fullscreen exclusive app, RDP session) →
      CaptureError with guidance, letting the §6 supervisor relaunch.
    """

    def find_window(self, title_pattern: str = "mGBA") -> WindowGeometry:
        raise NotImplementedError(_PHASE4)

    def capture_frame(self) -> Image.Image:
        raise NotImplementedError(_PHASE4)
