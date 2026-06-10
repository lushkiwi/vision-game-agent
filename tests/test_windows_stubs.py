"""Phase 4 baselines (ARCHITECTURE.md §3.2, §7): Windows backend stubs.

CI-safe on any host: the stub modules must import without dxcam/pydirectinput
installed (platform deps stay lazy per §3.1), satisfy the shared ABCs, and
refuse every OS-touching call with NotImplementedError until Phase 4 lands.
"""

import pytest

import core.capture as capture_factory
import core.input as input_factory
from config import Settings
from core.capture.base import BaseCapture
from core.capture.windows import DXGICapture
from core.input.base import BaseInput, GBAButton
from core.input.windows import ScancodeInput

FULL_KEYMAP = {button: "x" for button in GBAButton}


def make_capture():
    return DXGICapture(Settings())


def make_input():
    return ScancodeInput(Settings(), FULL_KEYMAP)


class TestAbstractContract:
    """The ABCs are the validation interface every Phase 4 backend must satisfy."""

    def test_base_capture_abstract_surface_pinned(self):
        assert BaseCapture.__abstractmethods__ == frozenset(
            {"find_window", "capture_frame"})

    def test_base_input_abstract_surface_pinned(self):
        assert BaseInput.__abstractmethods__ == frozenset(
            {"press", "focus_window"})

    def test_stubs_implement_the_abcs(self):
        assert issubclass(DXGICapture, BaseCapture)
        assert issubclass(ScancodeInput, BaseInput)


class TestDXGICaptureStub:
    def test_constructs_without_windows_deps(self):
        # dxcam must not be imported at module or construction time (§3.1)
        make_capture()

    def test_find_window_not_implemented(self):
        with pytest.raises(NotImplementedError, match="Phase 4"):
            make_capture().find_window("mGBA")

    def test_capture_frame_not_implemented(self):
        with pytest.raises(NotImplementedError, match="Phase 4"):
            make_capture().capture_frame()

    def test_docstring_maps_the_dxcam_plan(self):
        doc = DXGICapture.__doc__ or ""
        for marker in ("dxcam", "Desktop Duplication", "PrintWindow",
                       "PW_RENDERFULLCONTENT", "BitBlt"):
            assert marker in doc, f"DXGICapture docstring missing {marker!r}"


class TestScancodeInputStub:
    def test_constructs_without_windows_deps(self):
        # pydirectinput must not be imported at module or construction time
        make_input()

    def test_keymap_still_validated_at_construction(self):
        from core.input.base import KeymapError
        incomplete = {GBAButton.A: "x"}
        with pytest.raises(KeymapError):
            ScancodeInput(Settings(), incomplete)

    def test_press_not_implemented(self):
        with pytest.raises(NotImplementedError, match="Phase 4"):
            make_input().press(GBAButton.A, 80)

    def test_focus_window_not_implemented(self):
        with pytest.raises(NotImplementedError, match="Phase 4"):
            make_input().focus_window()

    def test_press_key_refused_until_phase_4(self):
        # savestate/loadstate hotkeys ride press_key — Phase 4 must override it
        with pytest.raises(NotImplementedError):
            make_input().press_key("8", 80)

    def test_docstring_maps_the_sendinput_plan(self):
        doc = ScancodeInput.__doc__ or ""
        for marker in ("SendInput", "KEYEVENTF_SCANCODE", "DirectInput",
                       "pydirectinput", "scancode"):
            assert marker in doc, f"ScancodeInput docstring missing {marker!r}"


class TestFactoryRouting:
    """§3.1: factories route by sys.platform with imports inside the body."""

    def test_create_capture_routes_win32_to_dxgi(self, monkeypatch):
        monkeypatch.setattr(capture_factory.sys, "platform", "win32")
        backend = capture_factory.create_capture(Settings())
        assert isinstance(backend, DXGICapture)

    def test_create_input_routes_win32_to_scancode(self, monkeypatch):
        monkeypatch.setattr(input_factory.sys, "platform", "win32")
        backend = input_factory.create_input(Settings())
        assert isinstance(backend, ScancodeInput)
