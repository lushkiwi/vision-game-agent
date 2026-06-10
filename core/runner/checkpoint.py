"""Checkpointing (spec §5): mGBA save state + scratchpad copy + manifest.

All mechanical, loop-owned, zero AI. Every checkpoint presses the emulator's
save-state hotkey (slot 1 — only the LATEST checkpoint is loadable, since the
slot is overwritten) and snapshots the scratchpad next to a checkpoint.json
manifest in the run directory. restore() reverses it for --resume.
"""

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from core.input import InputError

MANIFEST_NAME = "checkpoint.json"


class CheckpointManager:
    def __init__(self, run_dir: str | Path, scratchpad_path: str | Path,
                 input_backend, every: int = 50,
                 savestate_path: str | Path | None = None,
                 verify_timeout_s: float = 2.0):
        self.run_dir = Path(run_dir)
        self.scratchpad_path = Path(scratchpad_path)
        self.input = input_backend
        self.every = every
        self.savestate_path = Path(savestate_path) if savestate_path else None
        self.verify_timeout_s = verify_timeout_s
        self.manifest_path = self.run_dir / MANIFEST_NAME
        self._last_step = 0

    def maybe_checkpoint(self, step_no: int, *, milestone: bool = False) -> bool:
        """Checkpoint on the interval, or immediately on a milestone.
        Returns True if the checkpoint was recorded, False if skipped."""
        if not milestone and step_no - self._last_step < self.every:
            return False
        return self.checkpoint(step_no)

    def checkpoint(self, step_no: int) -> bool:
        """Press the emulator save-state hotkey and snapshot the scratchpad.

        Returns True if the checkpoint was fully recorded, False if skipped
        because the hotkey injection failed (e.g. lost window or misconfigured
        keymap). On skip, the manifest and _last_step are left untouched so the
        next call at the same interval will retry.
        """
        checkpoints_dir = self.run_dir / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        state = self.savestate_path
        before = state.stat().st_mtime_ns if state and state.exists() else None
        try:
            self.input.press_hotkey("savestate")
        except (InputError, NotImplementedError) as exc:
            # an unattended run must outlive a misconfigured hotkey or a lost
            # window — skip this checkpoint (manifest untouched) and move on
            print(f"[checkpoint] skipped at step {step_no}: {exc}")
            return False
        if state is not None and not self._savestate_written(state, before):
            # the hotkey was sent but the .ss1 never changed — mGBA did not
            # receive it (lost focus, rebound key). Same policy as a failed
            # press: skip, leave the manifest untouched, retry next interval.
            print(f"[checkpoint] skipped at step {step_no}: "
                  f"savestate file did not update ({state})")
            return False
        copy = checkpoints_dir / f"step_{step_no:04d}_scratchpad.md"
        shutil.copy2(self.scratchpad_path, copy)
        manifest = self._read_manifest()
        manifest.append({
            "step": step_no,
            "ts": datetime.now(timezone.utc)
                  .isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            "scratchpad": str(copy.relative_to(self.run_dir)),
        })
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp, self.manifest_path)
        self._last_step = step_no
        return True

    def _savestate_written(self, state: Path, before_mtime_ns: int | None) -> bool:
        """Poll until the savestate file's mtime moves past its pre-press
        value (mGBA writes the slot asynchronously after the hotkey)."""
        deadline = time.monotonic() + self.verify_timeout_s
        while True:
            if state.exists() and state.stat().st_mtime_ns != before_mtime_ns:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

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
    entries = json.loads(manifest_path.read_text())
    if not entries:
        raise FileNotFoundError(
            f"{MANIFEST_NAME} in {run_dir} is empty — no checkpoints recorded")
    latest = entries[-1]
    shutil.copy2(run_dir / latest["scratchpad"], scratchpad_path)
    input_backend.press_hotkey("loadstate")
    return latest["step"]
