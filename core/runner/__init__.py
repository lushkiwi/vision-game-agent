"""Unattended-run chassis: checkpoints, resume, supervision (spec §5-§6)."""

from .checkpoint import CheckpointManager, restore
from .supervisor import (
    EmulatorFrozenError,
    FrozenFrameWatchdog,
    relaunch_emulator,
    supervised_run,
)

__all__ = ["CheckpointManager", "EmulatorFrozenError", "FrozenFrameWatchdog",
           "relaunch_emulator", "restore", "supervised_run"]
