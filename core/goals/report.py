"""Run digest (spec §8): research metrics from a session's trace.jsonl —
goals attempted/completed/abandoned, steps per goal, milestone timeline."""

import json
from pathlib import Path

_OUTCOMES = {"goal_complete": "completed", "goal_stuck": "stuck",
             "budget_exhausted": "abandoned"}


def summarize_trace(trace_path: str | Path) -> dict:
    records = [json.loads(line) for line
               in Path(trace_path).read_text().splitlines() if line.strip()]
    steps = [r for r in records if r.get("type") != "planner"]
    planning = [r for r in records if r.get("type") == "planner"]

    spans: list[dict] = []
    current = None
    for record in planning:
        if current is not None:
            spans.append({
                "goal": current.get("goal", ""),
                "start_step": current["step"],
                "end_step": record["step"],
                "steps": record["step"] - current["step"],
                "outcome": _OUTCOMES.get(record["trigger"], record["trigger"]),
            })
        current = record
    if current is not None:
        spans.append({"goal": current.get("goal", ""),
                      "start_step": current["step"], "end_step": None,
                      "steps": None, "outcome": "in_progress"})

    outcomes = [s["outcome"] for s in spans]
    return {
        "total_steps": len(steps),
        "planner_calls": len(planning),
        "goals_attempted": len(spans),
        "goals_completed": outcomes.count("completed"),
        "goals_abandoned": outcomes.count("abandoned") + outcomes.count("stuck"),
        "spans": spans,
        "milestones": [{"step": r["step"], "note": r["milestone_note"]}
                       for r in planning if r.get("milestone_note")],
    }


def format_summary(summary: dict) -> str:
    lines = [
        f"steps: {summary['total_steps']}  planner calls: {summary['planner_calls']}",
        f"goals: {summary['goals_attempted']} attempted, "
        f"{summary['goals_completed']} completed, "
        f"{summary['goals_abandoned']} abandoned/stuck",
        "",
        "GOAL TIMELINE:",
    ]
    for s in summary["spans"]:
        steps = "..." if s["steps"] is None else s["steps"]
        lines.append(f"  [{s['start_step']:>5}] {s['outcome']:<12} "
                     f"({steps} steps) {s['goal']}")
    lines += ["", "MILESTONES:"]
    for m in summary["milestones"]:
        lines.append(f"  step {m['step']}: {m['note']}")
    if not summary["milestones"]:
        lines.append("  (none)")
    return "\n".join(lines)
