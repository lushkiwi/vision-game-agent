"""Keymap config loader (ARCHITECTURE.md §2.2).

Reads the [keymap] table from a TOML file and returns raw name→key strings.
Validation against the GBAButton enum happens in core/input (this layer has
no knowledge of core modules).
"""

import tomllib
from pathlib import Path

DEFAULT_KEYMAP_PATH = Path(__file__).parent / "keymap.toml"


def load_keymap(path: str | Path | None = None) -> dict[str, str]:
    path = Path(path) if path is not None else DEFAULT_KEYMAP_PATH
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    table = data.get("keymap")
    if not isinstance(table, dict) or not table:
        raise ValueError(f"{path} has no [keymap] table")
    return {str(button): str(key) for button, key in table.items()}
