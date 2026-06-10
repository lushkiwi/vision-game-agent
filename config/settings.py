"""Environment configuration loader (ARCHITECTURE.md §3.3, §2.2).

Precedence: built-in defaults  <  .env file  <  real environment variables.
Every Settings field maps to an AGENT_<UPPER_SNAKE> key in both sources.
"""

import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_type_hints

ENV_PREFIX = "AGENT_"

_TRUTHY = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # -- capture (core/capture) --
    window_title: str = "mGBA"
    upscale_factor: int = 4   # 3x made the 12B misread scenes; 4x fixed it (session 8)
    macos_titlebar_points: int = 28   # standard macOS chrome; 0 for borderless
    crop_tolerance_px: int = 8        # max unexplained px per axis (§7 edge case 9)

    # -- grid overlay styling --
    grid_line_alpha: int = 110        # 0-255
    grid_label_alpha: int = 220       # 0-255

    # -- emulator (unattended relaunch, spec §6) --
    rom_path: str = ""                              # AGENT_ROM_PATH
    emulator_cmd: str = "/opt/homebrew/bin/mgba -3" # split + [rom_path] to relaunch
    savestate_path: str = ""          # AGENT_SAVESTATE_PATH — mGBA .ss1 file; when set,
                                      # checkpoints verify its mtime advanced (spec §5)

    # -- io --
    runs_dir: Path = Path("runs")
    checkpoint_every: int = 50        # steps between save-state checkpoints (spec §5)

    # -- environment --
    headless: bool = False

    # -- prompting / benchmark tier (BENCHMARK.md) --
    map_memory: bool = True           # render the walked/bumped tile map into the actor
                                      # prompt (Tier 1); AGENT_MAP_MEMORY=0 for Tier 0


def _read_env_file(path: Path) -> dict[str, str]:
    """Minimal .env parser: KEY=VALUE lines, '#' comments, optional quotes."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _normalize(key: str) -> str:
    """AGENT_WINDOW_TITLE -> window_title (prefix optional in .env files)."""
    if key.upper().startswith(ENV_PREFIX):
        key = key[len(ENV_PREFIX):]
    return key.lower()


def _coerce(raw: str, target_type: type):
    if target_type is bool:
        return raw.strip().lower() in _TRUTHY
    if target_type is int:
        return int(raw)
    if target_type is float:
        return float(raw)
    if target_type is Path:
        return Path(raw)
    return raw


def load_settings(env_file: str | Path = ".env") -> Settings:
    raw: dict[str, str] = {}
    raw.update({_normalize(k): v for k, v in _read_env_file(Path(env_file)).items()})
    raw.update(
        {_normalize(k): v for k, v in os.environ.items() if k.startswith(ENV_PREFIX)}
    )

    hints = get_type_hints(Settings)
    kwargs = {
        f.name: _coerce(raw[f.name], hints[f.name])
        for f in fields(Settings)
        if f.name in raw
    }
    return Settings(**kwargs)
