"""Unit tests for the input abstraction (ARCHITECTURE.md §2.2, §6).

Pure logic only — enums, timing table, keymap validation, execute() template
method. No OS events, no emulator, CI-safe.
"""

import pytest

from config import Settings
from core.input.base import (
    ACTION_BUTTON,
    ACTION_TIMING,
    AgentAction,
    BaseInput,
    GBAButton,
    InputTiming,
    KeymapError,
    keymap_from_names,
)

FULL_KEYMAP_NAMES = {
    "A": "x", "B": "z", "START": "enter", "SELECT": "backspace",
    "UP": "up", "DOWN": "down", "LEFT": "left", "RIGHT": "right",
    "L": "a", "R": "s",
}


class RecordingInput(BaseInput):
    """Test double: records calls instead of posting OS events."""

    def __init__(self, settings, keymap):
        super().__init__(settings, keymap)
        self.events: list[tuple] = []

    def press(self, button: GBAButton, hold_ms: int) -> None:
        self.events.append(("press", button, hold_ms))

    def focus_window(self) -> None:
        self.events.append(("focus",))


@pytest.fixture
def recorder(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("core.input.base.time.sleep", sleeps.append)
    inp = RecordingInput(Settings(), keymap_from_names(FULL_KEYMAP_NAMES))
    return inp, sleeps


# ------------------------------------------------------------- enum tables

def test_every_action_has_a_timing_entry():
    for action in AgentAction:
        assert action in ACTION_TIMING, f"ACTION_TIMING missing {action}"
        timing = ACTION_TIMING[action]
        assert isinstance(timing, InputTiming)
        assert timing.hold_ms >= 0 and timing.post_delay_ms >= 0


def test_every_action_maps_to_a_button_or_none():
    for action in AgentAction:
        assert action in ACTION_BUTTON, f"ACTION_BUTTON missing {action}"
    assert ACTION_BUTTON[AgentAction.WAIT] is None
    assert ACTION_BUTTON[AgentAction.PRESS_A] is GBAButton.A
    assert ACTION_BUTTON[AgentAction.MOVE_RIGHT] is GBAButton.RIGHT
    assert ACTION_BUTTON[AgentAction.FACE_RIGHT] is GBAButton.RIGHT


def test_face_taps_are_shorter_than_move_holds():
    """FireRed: short tap turns in place, long hold walks one tile (§2.2)."""
    for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
        face = ACTION_TIMING[AgentAction[f"FACE_{direction}"]]
        move = ACTION_TIMING[AgentAction[f"MOVE_{direction}"]]
        assert face.hold_ms < 100, "a face-tap above ~100ms risks stepping"
        assert move.hold_ms >= 250, "a move-hold under ~250ms only turns"


# ---------------------------------------------------------- keymap loading

def test_keymap_from_names_covers_all_buttons():
    keymap = keymap_from_names(FULL_KEYMAP_NAMES)
    assert set(keymap) == set(GBAButton)
    assert keymap[GBAButton.A] == "x"


def test_keymap_from_names_is_case_insensitive():
    keymap = keymap_from_names({k.lower(): v.upper() for k, v in FULL_KEYMAP_NAMES.items()})
    assert keymap[GBAButton.START] == "enter"


def test_keymap_from_names_rejects_missing_buttons():
    incomplete = dict(FULL_KEYMAP_NAMES)
    del incomplete["SELECT"]
    with pytest.raises(KeymapError, match="SELECT"):
        keymap_from_names(incomplete)


def test_keymap_from_names_rejects_unknown_buttons():
    with pytest.raises(KeymapError, match="TURBO"):
        keymap_from_names({**FULL_KEYMAP_NAMES, "TURBO": "t"})


def test_base_input_rejects_incomplete_keymap():
    with pytest.raises(KeymapError):
        RecordingInput(Settings(), {GBAButton.A: "x"})


# ------------------------------------------------------- execute() semantics

def test_execute_focuses_once_then_presses_with_table_timing(recorder):
    inp, sleeps = recorder
    inp.execute(AgentAction.MOVE_RIGHT, repeat=3)

    hold = ACTION_TIMING[AgentAction.MOVE_RIGHT].hold_ms
    assert inp.events == [
        ("focus",),
        ("press", GBAButton.RIGHT, hold),
        ("press", GBAButton.RIGHT, hold),
        ("press", GBAButton.RIGHT, hold),
    ]
    post = ACTION_TIMING[AgentAction.MOVE_RIGHT].post_delay_ms / 1000
    assert sleeps == [post, post, post]


def test_execute_wait_presses_nothing_but_still_delays(recorder):
    inp, sleeps = recorder
    inp.execute(AgentAction.WAIT)
    assert inp.events == [("focus",)]
    assert sleeps == [ACTION_TIMING[AgentAction.WAIT].post_delay_ms / 1000]


def test_execute_rejects_nonpositive_repeat(recorder):
    inp, _ = recorder
    with pytest.raises(ValueError):
        inp.execute(AgentAction.PRESS_A, repeat=0)
