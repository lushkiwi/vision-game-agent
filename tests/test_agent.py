"""Unit tests for the orchestration loop (agent.py) — fakes only, no OS/LLM.

Verifies the §1 sequence (capture → preprocess → prompt → infer →
validate → act), the §4.5 flight recorder, scratchpad integration, and
the asyncio inference timeout (§8 note 4).
"""

import asyncio
import json
import time

import pytest
from PIL import Image

from agent import Agent
from config import Settings
from core.input.base import AgentAction
from core.memory import Scratchpad

VALID_REPLY = json.dumps({
    "observation": "Player in bedroom, stairs at K3.",
    "reasoning": "Move toward the stairs.",
    "scratchpad_update": "Entered the hallway",
    "actions": [{"action": "MOVE_RIGHT", "repeat": 2}],
})


class FakeCapture:
    def __init__(self):
        self.calls = []

    def find_window(self, title_pattern="mGBA"):
        self.calls.append("find_window")

    def capture_frame(self):
        self.calls.append("capture_frame")
        return Image.new("RGB", (1440, 1024), (40, 40, 40))

    def crop_to_viewport(self, frame):
        self.calls.append("crop_to_viewport")
        return Image.new("RGB", (240, 160), (80, 120, 80))

    def preprocess_for_llm(self, viewport):
        self.calls.append("preprocess_for_llm")
        return Image.new("RGB", (720, 480), (80, 120, 80))


class FakeInput:
    def __init__(self):
        self.executed = []

    def execute(self, action, repeat=1):
        self.executed.append((action, repeat))


class FakeChatClient:
    def __init__(self, replies, delay_s=0.0):
        self.replies = list(replies)
        self.delay_s = delay_s
        self.calls = 0
        self.seen_messages = []

    def chat(self, messages, images_b64=None, **_):
        self.calls += 1
        self.seen_messages.append([dict(m) for m in messages])
        if self.delay_s:
            time.sleep(self.delay_s)
        return self.replies[min(self.calls, len(self.replies)) - 1]


def make_agent(tmp_path, client, **kwargs):
    capture, inp = FakeCapture(), FakeInput()
    agent = Agent(
        settings=Settings(),
        capture=capture,
        input_backend=inp,
        client=client,
        scratchpad=Scratchpad(tmp_path / "pad.md"),
        run_dir=tmp_path / "run",
        **kwargs,
    )
    return agent, capture, inp


class TestStep:
    def test_pipeline_order(self, tmp_path):
        agent, capture, _ = make_agent(tmp_path, FakeChatClient([VALID_REPLY]))
        asyncio.run(agent.step(1))
        assert capture.calls == [
            "find_window", "capture_frame", "crop_to_viewport", "preprocess_for_llm",
        ]

    def test_executes_parsed_actions(self, tmp_path):
        agent, _, inp = make_agent(tmp_path, FakeChatClient([VALID_REPLY]))
        asyncio.run(agent.step(1))
        assert inp.executed == [(AgentAction.MOVE_RIGHT, 2)]

    def test_writes_flight_record(self, tmp_path):
        agent, _, _ = make_agent(tmp_path, FakeChatClient([VALID_REPLY]))
        asyncio.run(agent.step(1))

        trace = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        assert len(trace) == 1
        record = json.loads(trace[0])
        for key in ("step", "ts", "screenshot_raw", "screenshot_grid",
                    "raw_response", "parsed_action", "retries",
                    "validation_errors", "latency_ms", "scratchpad_update"):
            assert key in record, f"missing flight-recorder key {key!r}"
        assert record["step"] == 1
        assert record["retries"] == 0
        assert record["parsed_action"]["actions"][0]["action"] == "MOVE_RIGHT"
        assert (tmp_path / "run" / record["screenshot_raw"]).is_file()
        assert (tmp_path / "run" / record["screenshot_grid"]).is_file()

    def test_applies_scratchpad_update_and_records_step(self, tmp_path):
        agent, _, _ = make_agent(tmp_path, FakeChatClient([VALID_REPLY]))
        asyncio.run(agent.step(1))
        pad = agent.scratchpad.read()
        assert "Entered the hallway" in pad
        assert "step 1" in pad
        assert "MOVE_RIGHT" in pad

    def test_inference_timeout_falls_back_to_wait(self, tmp_path):
        client = FakeChatClient([VALID_REPLY], delay_s=0.5)
        agent, _, inp = make_agent(tmp_path, client, inference_timeout_s=0.05)
        asyncio.run(agent.step(1))

        assert inp.executed == [(AgentAction.WAIT, 1)]
        record = json.loads(
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0]
        )
        assert any("timed out" in e for e in record["validation_errors"])


class TestClosedLoopFeedback:
    def test_no_feedback_on_first_step(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert "MOVEMENT FEEDBACK" not in client.seen_messages[0][-1]["content"]

    def test_blocked_feedback_when_frame_unchanged(self, tmp_path):
        # FakeCapture returns an identical viewport every step, so after the
        # MOVE_RIGHT of step 1 the agent must tell the model it did not move
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=2))

        second_user = client.seen_messages[1][-1]["content"]
        assert "MOVEMENT FEEDBACK" in second_user
        assert "did NOT move" in second_user
        assert "MOVE_RIGHT x2" in second_user

    def test_frame_change_logged_in_flight_record(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=2))

        records = [
            json.loads(line)
            for line in (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        ]
        assert records[0]["frame_change_from_prev"] is None
        assert records[1]["frame_change_from_prev"] == 0.0


class BoxedCapture(FakeCapture):
    """FakeCapture whose viewport shows an open FireRed message box."""

    def crop_to_viewport(self, frame):
        self.calls.append("crop_to_viewport")
        viewport = Image.new("RGB", (240, 160), (200, 176, 112))
        viewport.paste(Image.new("RGB", (220, 34), (248, 248, 248)), (10, 118))
        return viewport


class TestTextBoxFeedback:
    @staticmethod
    def make_boxed_agent(tmp_path, client):
        capture = BoxedCapture()
        agent = Agent(
            settings=Settings(),
            capture=capture,
            input_backend=FakeInput(),
            client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
        )
        return agent

    def test_open_box_reported_even_on_first_step(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent = self.make_boxed_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        user = client.seen_messages[0][-1]["content"]
        assert "DIALOGUE" in user
        assert "PRESS_A" in user

    def test_box_state_logged_in_flight_record(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent = self.make_boxed_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        record = json.loads(
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0]
        )
        assert record["text_box_open"] is True

    def test_box_change_not_reported_as_movement(self, tmp_path):
        # box open both steps with identical frames: the model must not be
        # told it "moved successfully" while a dialogue is up
        client = FakeChatClient([VALID_REPLY])
        agent = self.make_boxed_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "DIALOGUE" in second_user
        assert "moved successfully" not in second_user

    def test_no_box_keeps_existing_feedback(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=2))
        record = json.loads(
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0]
        )
        assert record["text_box_open"] is False
        assert "DIALOGUE" not in client.seen_messages[1][-1]["content"]


class TestGameKnowledge:
    def test_passed_through_to_system_message(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(
            tmp_path, client, game_knowledge="Stairs warp on contact."
        )
        asyncio.run(agent.step(1))
        assert "Stairs warp on contact." in client.seen_messages[0][0]["content"]

    def test_shipped_knowledge_file_loads(self):
        from agent import load_game_knowledge
        knowledge = load_game_knowledge()
        assert knowledge is not None
        assert "warp" in knowledge.lower()


class TestExcerpt:
    def test_truncates_at_word_boundary(self):
        from agent import _excerpt
        out = _excerpt("word " * 50, limit=20)
        assert out == "word word word word…"

    def test_short_text_unchanged(self):
        from agent import _excerpt
        assert _excerpt("stairs at J3", limit=20) == "stairs at J3"


class TestRun:
    def test_run_stops_at_max_steps(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _, inp = make_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=2))

        assert client.calls == 2
        trace = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        assert len(trace) == 2
        assert json.loads(trace[1])["step"] == 2
