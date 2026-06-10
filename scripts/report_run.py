#!/usr/bin/env python3
"""Digest a session's trace.jsonl into the research metrics (spec §8)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.goals import format_summary, summarize_trace   # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} runs/<session_dir>")
        return 2
    trace = Path(sys.argv[1]) / "trace.jsonl"
    if not trace.is_file():
        print(f"no trace.jsonl in {sys.argv[1]}")
        return 1
    print(format_summary(summarize_trace(trace)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
