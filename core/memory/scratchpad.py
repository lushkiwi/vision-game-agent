"""Persistent agent scratchpad (ARCHITECTURE.md §5).

A markdown file with fixed sections — current goal, sub-goal stack, notes,
and a ring buffer of recent steps — that survives across loop iterations
and sessions. read() is injected verbatim into the prompt; update() applies
the model's scratchpad_update patch from §4.2 (None = no change).

Patch semantics (documented to the model in the system prompt):
- plain text                → appended as a note bullet (capped ring buffer)
- text with "## Notes"      → replaces the Notes section body. All other
  sections are NOT actor-writable: Current Goal, Sub-goal Stack, and
  Milestones are planner-owned (set_goal/set_subgoals/append_milestone),
  Recent Steps is loop-owned (record_step). Patches addressed to them are
  dropped and reported to the caller for the flight recorder (spec §3).
"""

import re
from pathlib import Path

TITLE = "# Agent Scratchpad"

CURRENT_GOAL = "Current Goal"
SUBGOAL_STACK = "Sub-goal Stack"
MILESTONES = "Milestones"
NOTES = "Notes"
RECENT_STEPS = "Recent Steps"

ACTOR_SECTIONS = (NOTES,)
ALL_SECTIONS = (CURRENT_GOAL, SUBGOAL_STACK, MILESTONES, NOTES, RECENT_STEPS)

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

    def update(self, patch: str | None) -> list[str]:
        """Apply the actor's scratchpad_update (§4.2; None/blank = no change).

        Returns the names of sections the patch tried to write but does not
        own — dropped, and logged by the loop (spec §3)."""
        if patch is None or not patch.strip():
            return []
        dropped: list[str] = []
        match = _HEADER_RE.search(patch)
        if match:
            sections = _split_sections(patch)
            preamble = patch[: match.start()].strip()
            if preamble:
                self._append_note(preamble)
            for name, lines in sections.items():
                if name in ACTOR_SECTIONS:
                    self._sections[name] = lines
                else:
                    dropped.append(name)
        else:
            self._append_note(patch)
        self._trim()
        self._save()
        return dropped

    def record_step(self, entry: str) -> None:
        """Append one executed-step summary to the loop-owned ring buffer."""
        self._sections[RECENT_STEPS].append(f"- {' '.join(entry.split())}")
        self._trim()
        self._save()

    def set_goal(self, goal: str) -> None:
        """Seed/replace the current goal (e.g. from the CLI at session start)."""
        self._sections[CURRENT_GOAL] = [goal.strip()]
        self._save()

    def set_subgoals(self, subgoals: list[str]) -> None:
        """Planner-owned: replace the sub-goal stack (nearest first)."""
        self._sections[SUBGOAL_STACK] = [
            f"- {' '.join(s.removeprefix('- ').split())}" for s in subgoals
        ]
        self._save()

    def append_milestone(self, note: str) -> None:
        """Planner-owned playthrough journal — append-only, never trimmed:
        it is the long-term memory a multi-day run resumes from (spec §3)."""
        self._sections[MILESTONES].append(f"- {' '.join(note.split())}")
        self._save()

    def current_goal(self) -> str:
        """The Current Goal as one plain line ("" when unset)."""
        lines = [ln.removeprefix("- ").rstrip() for ln in self._sections[CURRENT_GOAL]]
        return " ".join(lines).strip()

    # ------------------------------------------------------------ internals

    def _append_note(self, text: str) -> None:
        # exact-duplicate notes are dropped (session 18: the same "reached
        # the westernmost point" line accumulated verbatim — context waste)
        line = f"- {' '.join(text.split())}"
        if line not in self._sections[NOTES]:
            self._sections[NOTES].append(line)

    def _trim(self) -> None:
        self._sections[NOTES] = self._sections[NOTES][-self.max_notes:]
        self._sections[RECENT_STEPS] = self._sections[RECENT_STEPS][-self.max_steps:]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.read())
