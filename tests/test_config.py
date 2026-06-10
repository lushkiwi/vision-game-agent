"""Unit tests for the config loader (config/) — no OS or LLM dependencies."""

import os
from pathlib import Path

import pytest

from config import Settings, load_settings


@pytest.fixture(autouse=True)
def clean_agent_env(monkeypatch):
    """Strip any real AGENT_* variables so tests are hermetic."""
    for key in list(os.environ):
        if key.startswith("AGENT_"):
            monkeypatch.delenv(key)


def test_defaults_when_nothing_is_configured(tmp_path):
    settings = load_settings(env_file=tmp_path / "does-not-exist.env")
    assert settings == Settings()
    assert settings.window_title == "mGBA"
    # 4x default since session 8: at 3x the 12B misread the bedroom as a lab;
    # at 4x scene classification became accurate at unchanged latency
    assert settings.upscale_factor == 4


def test_env_file_overrides_defaults(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment line\n"
        "\n"
        "AGENT_WINDOW_TITLE=VisualBoyAdvance\n"
        "AGENT_UPSCALE_FACTOR=4\n"
    )
    settings = load_settings(env_file=env)
    assert settings.window_title == "VisualBoyAdvance"
    assert settings.upscale_factor == 4


def test_real_environment_beats_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("AGENT_UPSCALE_FACTOR=4\n")
    monkeypatch.setenv("AGENT_UPSCALE_FACTOR", "2")
    settings = load_settings(env_file=env)
    assert settings.upscale_factor == 2


def test_bool_and_path_coercion(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "AGENT_HEADLESS=true\n"
        "AGENT_RUNS_DIR=/tmp/agent-runs\n"
        'AGENT_WINDOW_TITLE="quoted title"\n'
    )
    settings = load_settings(env_file=env)
    assert settings.headless is True
    assert settings.runs_dir == Path("/tmp/agent-runs")
    assert settings.window_title == "quoted title"


def test_unknown_keys_are_ignored(tmp_path):
    env = tmp_path / ".env"
    env.write_text("AGENT_NOT_A_REAL_FIELD=zzz\nAGENT_UPSCALE_FACTOR=4\n")
    settings = load_settings(env_file=env)
    assert settings.upscale_factor == 4
    assert not hasattr(settings, "not_a_real_field")


def test_checkpoint_every_default_and_override(tmp_path, monkeypatch):
    from config import load_settings
    assert load_settings(tmp_path / "absent.env").checkpoint_every == 50
    monkeypatch.setenv("AGENT_CHECKPOINT_EVERY", "10")
    assert load_settings(tmp_path / "absent.env").checkpoint_every == 10


def test_rom_and_emulator_settings(tmp_path, monkeypatch):
    from config import load_settings
    settings = load_settings(tmp_path / "absent.env")
    assert settings.rom_path == ""
    assert "mgba" in settings.emulator_cmd
    monkeypatch.setenv("AGENT_ROM_PATH", "/roms/fr.gba")
    assert load_settings(tmp_path / "absent.env").rom_path == "/roms/fr.gba"


def test_map_memory_and_savestate_defaults(tmp_path):
    settings = load_settings(tmp_path / "missing.env")
    assert settings.map_memory is True
    assert settings.savestate_path == ""


def test_map_memory_and_savestate_override(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MAP_MEMORY", "0")
    monkeypatch.setenv("AGENT_SAVESTATE_PATH", "/tmp/firered.ss1")
    settings = load_settings(tmp_path / "missing.env")
    assert settings.map_memory is False
    assert settings.savestate_path == "/tmp/firered.ss1"
