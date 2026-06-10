"""Benchmark scorer: mechanical milestone rubric over trace.jsonl
(BENCHMARK.md). Adjudicated milestones are NOT scored here — the scorer
surfaces the journal so a human can do that part."""

import json

from core.runner.scoring import format_score, score_run


def write_trace(tmp_path, records):
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


SESSION = {"type": "session", "ts": "t", "model": "m", "temperature": 0.7,
           "upscale_factor": 4, "map_memory": True}


def step(n):
    return {"type": "step", "step": n, "ts": "t"}


def room_change(n, room_no):
    return {"type": "world_event", "event": "room_change",
            "room_no": room_no, "step": n, "ts": "t"}


def planner(n, trigger, note=None):
    return {"type": "planner", "step": n, "ts": "t", "trigger": trigger,
            "milestone_note": note}


def test_empty_run_scores_zero(tmp_path):
    trace = write_trace(tmp_path, [SESSION, step(1), step(2)])
    result = score_run(trace)
    assert result["score"] == 0
    assert result["total_steps"] == 2
    assert result["room_transitions"] == 0
    assert result["session"]["model"] == "m"


def test_transitions_and_completions_score(tmp_path):
    trace = write_trace(tmp_path, [
        SESSION, step(1), step(2), room_change(3, 2), step(3),
        planner(10, "goal_complete", "Left the house"), step(10),
        room_change(12, 3), step(12),
    ])
    result = score_run(trace)
    assert result["room_transitions"] == 2
    assert result["goals_completed"] == 1
    names = {m["name"]: m for m in result["milestones"]}
    assert names["first_room_transition"]["points"] == 1
    assert names["first_room_transition"]["step"] == 3
    assert names["second_room_transition"]["points"] == 2
    assert names["second_room_transition"]["step"] == 12
    assert names["first_goal_completed"]["points"] == 2
    assert result["score"] == 5
    assert result["journal_notes"] == [{"step": 10, "note": "Left the house"}]


def test_missing_session_header_tolerated(tmp_path):
    trace = write_trace(tmp_path, [step(1), room_change(2, 2)])
    result = score_run(trace)
    assert result["session"] is None
    assert result["score"] == 1


def test_format_score_is_readable(tmp_path):
    trace = write_trace(tmp_path, [SESSION, step(1), room_change(2, 2)])
    text = format_score(score_run(trace))
    assert "score: 1" in text
    assert "first_room_transition" in text
    assert "model: m" in text
