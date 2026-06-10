"""Checkpointing (spec §5): mGBA save state + scratchpad copy + manifest.

All mechanical, loop-owned, zero AI. Every checkpoint presses the emulator's
save-state hotkey (slot 1 — only the LATEST checkpoint is loadable, since the
slot is overwritten) and snapshots the scratchpad next to a checkpoint.json
manifest in the run directory. restore() reverses it for --resume.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_NAME = "checkpoint.json"


class CheckpointManager:
    def __init__(self, run_dir: str | Path, scratchpad_path: str | Path,
                 input_backend, every: int = 50):
        self.run_dir = Path(run_dir)
        self.scratchpad_path = Path(scratchpad_path)
        self.input = input_backend
        self.every = every
        self.manifest_path = self.run_dir / MANIFEST_NAME
        self._last_step = 0

    def maybe_checkpoint(self, step_no: int, *, milestone: bool = False) -> bool:
        """Checkpoint on the interval, or immediately on a milestone."""
        if not milestone and step_no - self._last_step < self.every:
            return False
        self.checkpoint(step_no)
        return True

    def checkpoint(self, step_no: int) -> None:
        checkpoints_dir = self.run_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.input.press_hotkey("savestate")
        copy = checkpoints_dir / f"step_{step_no:04d}_scratchpad.md"
        shutil.copy2(self.scratchpad_path, copy)
        manifest = self._read_manifest()
        manifest.append({
            "step": step_no,
            "ts": datetime.now(timezone.utc)
                  .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "scratchpad": str(copy.relative_to(self.run_dir)),
        })
        self.manifest_path.write_text(json.dumps(manifest, indent=2))
        self._last_step = step_no

    def _read_manifest(self) -> list[dict]:
        if not self.manifest_path.is_file():
            return []
        return json.loads(self.manifest_path.read_text())


def restore(run_dir: str | Path, scratchpad_path: str | Path,
            input_backend) -> int:
    """Load the latest checkpoint: save state + scratchpad. Returns the
    step number the session resumes after (spec §5)."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no {MANIFEST_NAME} in {run_dir} — nothing to resume")
    latest = json.loads(manifest_path.read_text())[-1]
    shutil.copy2(run_dir / latest["scratchpad"], scratchpad_path)
    input_backend.press_hotkey("loadstate")
    return latest["step"]
