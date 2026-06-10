#!/usr/bin/env python3
"""Score a session against the BENCHMARK.md mechanical rubric.

    .venv/bin/python scripts/score_run.py runs/agent_20260610_002616
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.runner.scoring import format_score, score_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="session directory containing trace.jsonl")
    args = parser.parse_args()
    trace = Path(args.run_dir) / "trace.jsonl"
    if not trace.is_file():
        print(f"no trace.jsonl in {args.run_dir}")
        return 1
    print(format_score(score_run(trace)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
