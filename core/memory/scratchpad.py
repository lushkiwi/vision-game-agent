"""Persistent agent scratchpad (ARCHITECTURE.md §5).

A markdown file with fixed sections — current goal, sub-goal stack, notes,
and a ring buffer of recent steps — that survives across loop iterations
and sessions. read() is injected verbatim into the prompt; update() applies
the model's scratchpad_update patch from §4.2 (None = no change).

Patch semantics (documented to the model in the system prompt):
- plain text                → appended as a note bullet (capped ring buffer)
- text with "## <Section>"  → replaces that section's body; Current Goal,
  Sub-goal Stack, and Notes are model-writable. Recent Steps is loop-owned
  and only written through record_step().
"""

import re
from pathlib import Path

TITLE = "# Agent Scratchpad"

CURRENT_GOAL = "Current Goal"
SUBGOAL_STACK = "Sub-goal Stack"
NOTES = "Notes"
RECENT_STEPS = "Recent Steps"

MODEL_SECTIONS = (CURRENT_GOAL, SUBGOAL_STACK, NOTES)
ALL_SECTIONS = (CURRENT_GOAL, SUBGOAL_STACK, NOTES, RECENT_STEPS)

EMPTY_PLACEHOLDER = "(empty)"

_HEADER_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def _split_sections(text: str) -> dict[str, list[str]]:
    """Split markdown into {section name: body lines}; drops the title."""
    sections: dict[str, list[str]] = {}
    matches = list(_HEADER_RE.finditer(text))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip("\n")
        lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
        if lines == [EMPTY_PLACEHOLDER]:
            lines = []
        sections[match.group(1)] = lines
    return sections


class Scratchpad:
    """Markdown-backed state manager; persists on every mutation."""

    def __init__(self, path: str | Path, max_steps: int = 20, max_notes: int = 10):
        self.path = Path(path)
        self.max_steps = max_steps
        self.max_notes = max_notes
        self._sections: dict[str, list[str]] = {name: [] for name in ALL_SECTIONS}
        if self.path.is_file():
            for name, lines in _split_sections(self.path.read_text()).items():
                if name in self._sections:
                    self._sections[name] = lines
            self._trim()
        self._save()

    # ------------------------------------------------------------ interface

    def read(self) -> str:
        """Current scratchpad markdown — injected verbatim into the prompt."""
        parts = [TITLE]
        for name in ALL_SECTIONS:
            body = self._sections[name] or [EMPTY_PLACEHOLDER]
            parts.append(f"## {name}\n" + "\n".join(body))
        return "\n\n".join(parts) + "\n"

    def update(self, patch: str | None) -> None:
        """Apply the model's scratchpad_update (§4.2; None/blank = no change)."""
        if patch is None or not patch.strip():
            return
        if _HEADER_RE.search(patch):
            sections = _split_sections(patch)
            preamble = patch[: _HEADER_RE.search(patch).start()].strip()
            if preamble:
                self._append_note(preamble)
            for name, lines in sections.items():
                if name in MODEL_SECTIONS:
                    self._sections[name] = lines
                else:                      # unknown/loop-owned header → note
                    self._append_note(f"{name}: " + " ".join(lines))
        else:
            self._append_note(patch)
        self._trim()
        self._save()

    def record_step(self, entry: str) -> None:
        """Append one executed-step summary to the loop-owned ring buffer."""
        self._sections[RECENT_STEPS].append(f"- {' '.join(entry.split())}")
        self._trim()
        self._save()

    def set_goal(self, goal: str) -> None:
        """Seed/replace the current goal (e.g. from the CLI at session start)."""
        self._sections[CURRENT_GOAL] = [goal.strip()]
        self._save()

    # ------------------------------------------------------------ internals

    def _append_note(self, text: str) -> None:
        self._sections[NOTES].append(f"- {' '.join(text.split())}")

    def _trim(self) -> None:
        self._sections[NOTES] = self._sections[NOTES][-self.max_notes:]
        self._sections[RECENT_STEPS] = self._sections[RECENT_STEPS][-self.max_steps:]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.read())
