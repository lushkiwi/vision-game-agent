"""Benchmark scorer (BENCHMARK.md): mechanical milestones over trace.jsonl.

Scores ONLY what the harness can prove from the flight recorder — room
transitions (world_event records) and planner-confirmed goal completions.
Story milestones (starter obtained, badge won, …) are adjudicated by a human
from the journal notes and step PNGs; the scorer surfaces those notes but
never guesses at them.
"""

import json
from pathlib import Path

SESSION_KEYS = ("model", "temperature", "upscale_factor", "map_memory")

# (name, points, predicate over the collected counters)
MECHANICAL_RUBRIC = (
    ("first_room_transition", 1, lambda c: len(c["transitions"]) >= 1),
    ("second_room_transition", 2, lambda c: len(c["transitions"]) >= 2),
    ("first_goal_completed", 2, lambda c: len(c["completions"]) >= 1),
)


def score_run(trace_path: str | Path) -> dict:
    records = [json.loads(line) for line
               in Path(trace_path).read_text().splitlines() if line.strip()]
    counters = {
        "steps": [r for r in records if r.get("type") == "step"],
        "transitions": [r for r in records
                        if r.get("type") == "world_event"
                        and r.get("event") == "room_change"],
        "completions": [r for r in records
                        if r.get("type") == "planner"
                        and r.get("trigger") == "goal_complete"],
    }
    session = next((r for r in records if r.get("type") == "session"), None)

    milestones = []
    for name, points, hit in MECHANICAL_RUBRIC:
        if hit(counters):
            source = (counters["transitions"] if "room" in name
                      else counters["completions"])
            index = 1 if name.startswith("second") else 0
            milestones.append(
                {"name": name, "points": points, "step": source[index]["step"]})

    return {
        "session": ({k: session.get(k) for k in SESSION_KEYS}
                    if session else None),
        "total_steps": len(counters["steps"]),
        "room_transitions": len(counters["transitions"]),
        "goals_completed": len(counters["completions"]),
        "milestones": milestones,
        "score": sum(m["points"] for m in milestones),
        "journal_notes": [
            {"step": r["step"], "note": r["milestone_note"]}
            for r in records
            if r.get("type") == "planner" and r.get("milestone_note")
        ],
    }


def format_score(result: dict) -> str:
    lines = []
    if result["session"]:
        s = result["session"]
        lines.append(f"model: {s['model']}  temp: {s['temperature']}  "
                     f"upscale: {s['upscale_factor']}x  "
                     f"map_memory: {s['map_memory']}")
    else:
        lines.append("model: (no session header — pre-hardening trace)")
    lines.append(f"steps: {result['total_steps']}  "
                 f"room transitions: {result['room_transitions']}  "
                 f"goals completed: {result['goals_completed']}")
    lines.append(f"score: {result['score']}")
    lines.append("")
    lines.append("MECHANICAL MILESTONES:")
    for m in result["milestones"]:
        lines.append(f"  [{m['step']:>5}] +{m['points']} {m['name']}")
    if not result["milestones"]:
        lines.append("  (none)")
    lines.append("")
    lines.append("JOURNAL (adjudicate story milestones from these + step PNGs):")
    for note in result["journal_notes"]:
        lines.append(f"  step {note['step']}: {note['note']}")
    if not result["journal_notes"]:
        lines.append("  (none)")
    return "\n".join(lines)
