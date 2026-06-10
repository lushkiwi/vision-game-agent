"""Tests for the central keymap config layer (ARCHITECTURE.md §2.2).

The GBA→keyboard table lives in config/keymap.toml, never hardcoded in
core/input modules.
"""

import pytest

from config import load_keymap
from config.keymap import load_hotkeys
from core.input.base import GBAButton, keymap_from_names


def test_shipped_keymap_covers_every_gba_button():
    keymap = keymap_from_names(load_keymap())
    assert set(keymap) == set(GBAButton)


def test_shipped_keymap_matches_mgba_defaults():
    keymap = keymap_from_names(load_keymap())
    assert keymap[GBAButton.A] == "x"
    assert keymap[GBAButton.B] == "z"
    assert keymap[GBAButton.START] == "enter"
    assert keymap[GBAButton.SELECT] == "backspace"
    assert keymap[GBAButton.UP] == "up"


def test_custom_keymap_file_overrides_defaults(tmp_path):
    custom = tmp_path / "keymap.toml"
    custom.write_text(
        "[keymap]\n"
        'A = "space"\nB = "z"\nSTART = "enter"\nSELECT = "backspace"\n'
        'UP = "up"\nDOWN = "down"\nLEFT = "left"\nRIGHT = "right"\n'
        'L = "a"\nR = "s"\n'
    )
    keymap = keymap_from_names(load_keymap(custom))
    assert keymap[GBAButton.A] == "space"


def test_keymap_file_without_table_is_rejected(tmp_path):
    bad = tmp_path / "keymap.toml"
    bad.write_text('title = "not a keymap"\n')
    with pytest.raises(ValueError, match="keymap"):
        load_keymap(bad)


class TestHotkeys:
    def test_shipped_hotkeys_load(self):
        hotkeys = load_hotkeys()
        assert hotkeys["savestate"]
        assert hotkeys["loadstate"]

    def test_missing_table_is_empty(self, tmp_path):
        path = tmp_path / "keymap.toml"
        path.write_text('[keymap]\nA = "x"\n')
        assert load_hotkeys(path) == {}
