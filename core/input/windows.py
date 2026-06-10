"""Windows input backend — Phase 4 stub (ARCHITECTURE.md §3.2, §7 risk 5).

Nothing here touches the OS yet: every entry point raises NotImplementedError
so the §3.1 factory can already route win32 while CI on any host imports this
module freely. Windows-only dependencies (pydirectinput, pywin32) must be
imported lazily INSIDE methods when Phase 4 lands — never at module top.
The keymap/hotkey validation from BaseInput runs for real, so configuration
errors surface identically on every platform today.
"""

from .base import BaseInput, GBAButton

_PHASE4 = ("Windows input is a Phase 4 stub — see the ScancodeInput "
           "docstring for the implementation map")

# Phase 4: DirectInput (DIK_*) make codes for every key name the keymap may
# use — the Windows mirror of MACOS_VIRTUAL_KEYCODES. Arrow keys are extended
# keys: their events need KEYEVENTF_EXTENDEDKEY in addition to the scancode.
WINDOWS_DIK_SCANCODES: dict[str, int] = {
    "x": 0x2D, "z": 0x2C,                      # default mGBA A / B
    "enter": 0x1C, "return": 0x1C,             # START
    "backspace": 0x0E,                         # SELECT
    "a": 0x1E, "s": 0x1F,                      # default mGBA L / R
    "up": 0x48, "down": 0x50, "left": 0x4B, "right": 0x4D,   # extended!
    "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06,
    "6": 0x07, "7": 0x08, "8": 0x09, "9": 0x0A, "0": 0x0B,   # save/load hotkeys
}


class ScancodeInput(BaseInput):
    """SendInput with DirectInput scancodes — Phase 4 implementation map.

    Why scancodes (§7 risk 5): mGBA is an SDL app, and SDL reads the
    keyboard through DirectInput scancodes. A plain virtual-key SendInput
    event (or anything pyautogui emits) is invisible to it. Every key event
    must be a Win32 `SendInput` call carrying `KEYBDINPUT` with
    `wScan=<DIK scancode>` and `dwFlags=KEYEVENTF_SCANCODE` — set
    `KEYEVENTF_KEYUP` on release and `KEYEVENTF_EXTENDEDKEY` for the arrow
    keys (see WINDOWS_DIK_SCANCODES).

    Planned structure:

    * **Backend** — `pydirectinput.keyDown(key)` / `keyUp(key)`, which wraps
      exactly the SendInput+KEYEVENTF_SCANCODE structure above; drop to raw
      `ctypes.windll.user32.SendInput` only if its key-name coverage falls
      short of the keymap. Disable its default per-call pause
      (`pydirectinput.PAUSE = 0`) — hold timing is owned by ACTION_TIMING.

    * **press()** — keyDown → `time.sleep(hold_ms / 1000)` → keyUp, same
      hold semantics as QuartzInput.press so FACE_*/MOVE_* timing (§2.2)
      transfers unchanged.

    * **press_key()** — raw key name → WINDOWS_DIK_SCANCODES lookup for the
      savestate/loadstate hotkeys; unknown names raise KeymapError exactly
      like the macOS backend.

    * **focus_window()** — `win32gui.SetForegroundWindow(hwnd)` with the
      `AttachThreadInput` workaround for the foreground-lock (Windows
      refuses focus changes from background processes), then a short settle
      sleep (§7 risk 8: focus stealing).

    * **Permissions** — none needed (no macOS-style TCC), but UIPI silently
      drops SendInput aimed at elevated windows: constructor pre-flight
      should warn when mGBA runs elevated and the agent does not.
    """

    def press(self, button: GBAButton, hold_ms: int) -> None:
        raise NotImplementedError(_PHASE4)

    def focus_window(self) -> None:
        raise NotImplementedError(_PHASE4)
