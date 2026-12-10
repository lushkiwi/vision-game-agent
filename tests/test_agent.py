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
from core.goals import GoalLifecycle, Planner, BUDGET_MIN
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

    def press_hotkey(self, name):
        self.executed.append(("hotkey", name))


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


def patterned_world(seed=7, tiles_w=30, tiles_h=24):
    import random
    rng = random.Random(seed)
    world = Image.new("RGB", (tiles_w * 16, tiles_h * 16))
    for ty in range(tiles_h):
        for tx in range(tiles_w):
            color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            world.paste(Image.new("RGB", (16, 16), color), (tx * 16, ty * 16))
    return world


def window(world, tile_x, tile_y):
    return world.crop((tile_x * 16, tile_y * 16, tile_x * 16 + 240, tile_y * 16 + 160))


class SequenceCapture(FakeCapture):
    """Yields a scripted sequence of 240x160 viewports, one per step."""

    def __init__(self, viewports):
        super().__init__()
        self.viewports = list(viewports)
        self.index = -1

    def crop_to_viewport(self, frame):
        self.calls.append("crop_to_viewport")
        self.index += 1
        return self.viewports[min(self.index, len(self.viewports) - 1)]


class TestScrollIntegration:
    def make_sequence_agent(self, tmp_path, viewports, replies=None, **kwargs):
        client = FakeChatClient(replies or [VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture(viewports),
            input_backend=FakeInput(),
            client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
            **kwargs,
        )
        return agent, client

    def test_walked_feedback_names_tiles_and_direction(self, tmp_path):
        world = patterned_world()
        agent, client = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), window(world, 6, 5)])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "moved you 1 tile RIGHT" in second_user
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
                   if json.loads(l)["type"] == "step"]
        assert records[0]["scroll"] is None
        assert records[1]["scroll"]["dx_tiles"] == 1
        assert records[1]["scroll"]["dy_tiles"] == 0
        assert records[1]["scroll"]["matched"] is True
        assert records[1]["room_no"] == 1

    def test_blocked_move_marks_wall_and_reports_blocked(self, tmp_path):
        world = patterned_world()
        frame = window(world, 5, 5)
        agent, client = self.make_sequence_agent(tmp_path, [frame, frame])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "did NOT move" in second_user
        assert "MOVE_RIGHT x2" in second_user
        assert (1, 0) in agent.world.walls       # VALID_REPLY walks MOVE_RIGHT x2

    def test_scene_change_writes_world_event_and_milestone(self, tmp_path):
        # two consecutive unmatched frames confirm a transition (one is only
        # suspected — a busy-room walk can read as a false scene change)
        world, other = patterned_world(), patterned_world(seed=99)
        agent, client = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), window(other, 5, 5),
                       window(other, 6, 6)])
        asyncio.run(agent.run(max_steps=3))
        third_user = client.seen_messages[2][-1]["content"]
        assert "SCENE CHANGED" in third_user
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        events = [r for r in records if r["type"] == "world_event"]
        assert len(events) == 1
        assert events[0]["event"] == "room_change"
        assert events[0]["room_no"] == 2
        assert events[0]["step"] == 3
        assert agent.world.room_no == 2
        assert "entered a new area (room 2)" in agent.scratchpad.read()

    def test_map_memory_rendered_into_prompt(self, tmp_path):
        agent, client = self.make_sequence_agent(
            tmp_path, [window(patterned_world(), 5, 5)])
        asyncio.run(agent.step(1))
        user = client.seen_messages[0][-1]["content"]
        assert "MAP MEMORY" in user
        assert "ABCDEFGHIJKLMNO" in user

    def test_map_memory_disabled_by_setting(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(map_memory=False),
            capture=SequenceCapture([window(patterned_world(), 5, 5)]),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
        )
        asyncio.run(agent.step(1))
        assert "MAP MEMORY" not in client.seen_messages[0][-1]["content"]

    MIXED_REPLY = json.dumps({
        "observation": "An NPC stands at I6.",
        "reasoning": "Face it and talk.",
        "scratchpad_update": None,
        "actions": [{"action": "FACE_RIGHT", "repeat": 1},
                    {"action": "MOVE_RIGHT", "repeat": 2},
                    {"action": "PRESS_A", "repeat": 1}],
    })

    def test_blocked_mixed_batch_still_marks_wall(self, tmp_path):
        # session 12: FACE+MOVE+PRESS is the model's dominant batch shape —
        # 23 blocked right-attempts marked zero walls because FACE/PRESS
        # disqualified the batch from wall inference
        frame = window(patterned_world(), 5, 5)
        agent, _ = self.make_sequence_agent(
            tmp_path, [frame, frame], replies=[self.MIXED_REPLY])
        asyncio.run(agent.run(max_steps=2))
        assert (1, 0) in agent.world.walls

    def test_fruitless_a_press_gets_no_object_assertion(self, tmp_path):
        # session 12: 23 A-presses at an empty wall went unchallenged — the
        # harness knows no dialogue opened and must say so
        frame = window(patterned_world(), 5, 5)
        agent, client = self.make_sequence_agent(
            tmp_path, [frame, frame], replies=[self.MIXED_REPLY])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "opened NO dialogue" in second_user
        assert "NOT real" in second_user

    def test_a_press_that_opens_dialogue_gets_no_assertion(self, tmp_path):
        # a real dialogue box on the next frame routes to the box branch
        frame = window(patterned_world(), 5, 5)
        boxed = frame.copy()
        boxed.paste(Image.new("RGB", (216, 34), (248, 248, 248)), (12, 118))
        agent, client = self.make_sequence_agent(
            tmp_path, [frame, boxed], replies=[self.MIXED_REPLY])
        asyncio.run(agent.run(max_steps=2))
        second_user = client.seen_messages[1][-1]["content"]
        assert "DIALOGUE/TEXT BOX IS OPEN" in second_user
        assert "opened NO dialogue" not in second_user

    def test_blocked_loop_consults_planner_mechanically(self, tmp_path):
        # session 12: 44 blocked steps never escalated — the loop must
        # detect mechanical stuckness without the actor self-reporting
        from core.goals import PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback

        class FakePlanner:
            def __init__(self):
                self.contexts = []

            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                self.contexts.append(context)
                return PlanOutcome(goal="g", goal_changed=False, budget=40,
                                   milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        frame = window(patterned_world(), 5, 5)
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture([frame]),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
            planner=FakePlanner(), lifecycle=GoalLifecycle(),
        )
        agent.scratchpad.set_goal("seeded goal")
        asyncio.run(agent.run(max_steps=10))
        planner_records = [
            json.loads(l) for l in
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
            if json.loads(l)["type"] == "planner"
        ]
        assert [r["trigger"] for r in planner_records] == ["movement_stuck"]
        assert "without moving" in agent.planner.contexts[0]

    FACE_A_REPLY = json.dumps({
        "observation": "A console at H4.", "reasoning": "Examine it.",
        "scratchpad_update": None,
        "actions": [{"action": "FACE_UP", "repeat": 1},
                    {"action": "PRESS_A", "repeat": 1}],
    })
    A_REPLY = json.dumps({
        "observation": "Text box open.", "reasoning": "Advance it.",
        "scratchpad_update": None,
        "actions": [{"action": "PRESS_A", "repeat": 1}],
    })

    def test_re_examined_object_gets_same_text_assertion(self, tmp_path):
        # session 14: 67 A-presses on the NES — every press opened a REAL
        # dialogue, so no existing assertion fired. Re-opening text on an
        # already-examined tile must now be called out.
        from core.goals import GoalLifecycle
        clean = window(patterned_world(), 5, 5)
        boxed = clean.copy()
        boxed.paste(Image.new("RGB", (216, 34), (248, 248, 248)), (12, 118))
        client = FakeChatClient(
            [self.FACE_A_REPLY, self.A_REPLY, self.FACE_A_REPLY, self.A_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture([clean, boxed, clean, boxed]),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
            lifecycle=GoalLifecycle(),
        )
        for n in range(1, 5):
            asyncio.run(agent.step(n))
        second_user = client.seen_messages[1][-1]["content"]
        fourth_user = client.seen_messages[3][-1]["content"]
        # "on this exact spot" appears only in the repeat assertion, never in
        # the always-present MAP MEMORY legend
        assert "on this exact spot" not in second_user    # first look is fine
        assert "DIALOGUE/TEXT BOX IS OPEN" in fourth_user
        assert "on this exact spot" in fourth_user        # the repeat is not
        assert agent.world.examined == {(0, -1)}
        assert agent.lifecycle.interaction_streak == 1
        rendered = agent.world.render_screen_map()
        assert rendered.splitlines()[4][3 + 7] == "o"     # H4 above the player

    def test_void_band_premarks_walls_in_map(self, tmp_path):
        # session 13: the agent ground into corners next to out-of-bounds
        # void — black tiles are mechanically detectable and must appear in
        # MAP MEMORY as walls BEFORE the agent ever bumps them
        frame = window(patterned_world(), 5, 5).copy()
        frame.paste(Image.new("RGB", (32, 160), (0, 0, 0)), (0, 0))
        agent, _ = self.make_sequence_agent(tmp_path, [frame])
        asyncio.run(agent.step(1))
        assert (-7, -4) in agent.world.walls      # screen A1
        assert (-6, 1) in agent.world.walls       # screen B6
        rendered = agent.world.render_screen_map()
        assert rendered.splitlines()[1][3:5] == "##"

    def test_fade_frame_does_not_poison_map(self, tmp_path):
        # a battle/warp fade is mostly black — marking it would wall off
        # the whole map
        black = Image.new("RGB", (240, 160), (0, 0, 0))
        agent, _ = self.make_sequence_agent(tmp_path, [black])
        asyncio.run(agent.step(1))
        assert agent.world.walls == set()

    def test_single_unmatched_frame_is_not_a_transition(self, tmp_path):
        # session 17: a big diagonal walk in a busy room hit 47% residual on
        # one frame — a false "scene change" that reset the map. One unmatched
        # frame is suspected, not confirmed.
        world, other = patterned_world(), patterned_world(seed=99)
        # frame 3 matches frame 1 again (the "busy" frame was a one-off)
        agent, _ = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), window(other, 2, 2),
                       window(world, 6, 5)])
        asyncio.run(agent.run(max_steps=3))
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        assert [r for r in records if r["type"] == "world_event"] == []
        assert agent.world.room_no == 1

    def test_two_consecutive_unmatched_confirms_transition(self, tmp_path):
        world, other = patterned_world(), patterned_world(seed=99)
        agent, _ = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), window(other, 2, 2),
                       window(other, 3, 3)])
        asyncio.run(agent.run(max_steps=3))
        events = [json.loads(l) for l in
                  (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
                  if json.loads(l)["type"] == "world_event"]
        assert len(events) == 1
        assert agent.world.room_no == 2

    def test_fade_frame_bridges_one_transition(self, tmp_path):
        # session 15: the stairs warp counted as rooms 3 AND 4 because the
        # mid-fade black frame produced its own "scene change" — the fade
        # must be bridged, comparing the next real frame to the pre-fade one
        world, other = patterned_world(), patterned_world(seed=99)
        black = Image.new("RGB", (240, 160), (0, 0, 0))
        agent, _ = self.make_sequence_agent(
            tmp_path, [window(world, 5, 5), black, window(other, 5, 5)])
        asyncio.run(agent.run(max_steps=3))
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        events = [r for r in records if r["type"] == "world_event"]
        assert len(events) == 1
        assert agent.world.room_no == 2

    def test_indoor_assertion_when_void_visible(self, tmp_path):
        # session 15: 100 steps "outdoors on a grassy path" while standing in
        # the bedroom — with 60+ void cells on screen the whole time. A void
        # border IS indoors, by construction; assert it.
        frame = window(patterned_world(), 5, 5).copy()
        frame.paste(Image.new("RGB", (32, 160), (0, 0, 0)), (0, 0))
        agent, client = self.make_sequence_agent(tmp_path, [frame])
        asyncio.run(agent.step(1))
        user = client.seen_messages[0][-1]["content"]
        assert "you are INDOORS" in user
        assert "NOT an outdoor area" in user

    def test_no_indoor_assertion_without_void(self, tmp_path):
        flat = Image.new("RGB", (240, 160), (80, 120, 80))
        agent, client = self.make_sequence_agent(tmp_path, [flat])
        asyncio.run(agent.step(1))
        assert "you are INDOORS" not in client.seen_messages[0][-1]["content"]

    def test_room_change_consults_planner_after_hysteresis(self, tmp_path):
        from core.goals import PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback

        class FakePlanner:
            def __init__(self):
                self.contexts = []

            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                self.contexts.append(context)
                return PlanOutcome(goal="g", goal_changed=False, budget=40,
                                   milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        world, other = patterned_world(), patterned_world(seed=99)
        # 5 quiet steps, then two consecutive unmatched frames confirm a change
        frames = [window(world, 5, 5)] * 5 + [window(other, 5, 5),
                                              window(other, 6, 6)]
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture(frames),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
            planner=FakePlanner(), lifecycle=GoalLifecycle(),
        )
        agent.scratchpad.set_goal("seeded goal")   # suppress cold-open planning
        asyncio.run(agent.run(max_steps=7))
        assert len(agent.planner.contexts) == 1
        assert "new room" in agent.planner.contexts[0]
        planner_records = [
            json.loads(l) for l in
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
            if json.loads(l)["type"] == "planner"
        ]
        assert planner_records[0]["trigger"] == "room_changed"


class TestSessionHeader:
    def test_header_fields(self):
        from agent import build_session_header
        from core.llm import LLMConfig

        header = build_session_header(Settings(), LLMConfig(model="m"), "knowledge")
        assert header["model"] == "m"
        assert header["temperature"] == 0.7
        assert header["max_tokens"] == 1024
        assert header["upscale_factor"] == 4
        assert header["map_memory"] is True
        assert header["resumed"] is False
        for key in ("system_prompt_sha256", "planner_prompt_sha256",
                    "game_knowledge_sha256", "action_timing_sha256"):
            assert len(header[key]) == 12, key

    def test_knowledge_hash_changes_with_content(self):
        from agent import build_session_header
        from core.llm import LLMConfig

        a = build_session_header(Settings(), LLMConfig(model="m"), "alpha")
        b = build_session_header(Settings(), LLMConfig(model="m"), "beta")
        assert a["game_knowledge_sha256"] != b["game_knowledge_sha256"]
        assert a["system_prompt_sha256"] == b["system_prompt_sha256"]

    def test_agent_writes_session_record_first(self, tmp_path):
        agent, _, _ = make_agent(
            tmp_path, FakeChatClient([VALID_REPLY]),
            session_header={"model": "m", "temperature": 0.7},
        )
        asyncio.run(agent.step(1))
        lines = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        first, second = json.loads(lines[0]), json.loads(lines[1])
        assert first["type"] == "session"
        assert first["model"] == "m"
        assert "ts" in first
        assert second["type"] == "step"

    def test_no_header_no_session_record(self, tmp_path):
        agent, _, _ = make_agent(tmp_path, FakeChatClient([VALID_REPLY]))
        asyncio.run(agent.step(1))
        lines = (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
        assert json.loads(lines[0])["type"] == "step"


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

    def test_mechanics_only_no_solution_knowledge(self):
        # spec §4: manual-level mechanics OK; routes/locations/story banned
        from agent import load_game_knowledge
        knowledge = load_game_knowledge().lower()
        for spoiler in ("verified", "oak", "pallet", "route 1", "bedroom",
                        "top-right", "poster"):
            assert spoiler not in knowledge, f"solution knowledge leaked: {spoiler!r}"
        for mechanic in ("fight", "save", "black out"):
            assert mechanic in knowledge, f"missing manual mechanic: {mechanic!r}"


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


COMPLETE_REPLY = json.dumps({
    "observation": "I am downstairs; my mother is visible.",
    "reasoning": "The goal is achieved.",
    "scratchpad_update": None,
    "goal_status": "complete",
    "actions": [{"action": "WAIT", "repeat": 1}],
})

PLANNER_REPLY = json.dumps({
    "situation_summary": "Left the bedroom.",
    "next_goal": "You have left the house",
    "subgoals": [],
    "milestone_note": "Reached the ground floor",
    "step_budget": 30,
})


def make_goal_agent(tmp_path, client, *, seed_goal="Leave the bedroom",
                    lifecycle=None):
    capture, inp = FakeCapture(), FakeInput()
    pad = Scratchpad(tmp_path / "pad.md")
    if seed_goal:
        pad.set_goal(seed_goal)
    agent = Agent(
        settings=Settings(), capture=capture, input_backend=inp,
        client=client, scratchpad=pad, run_dir=tmp_path / "run",
        planner=Planner(client, pad), lifecycle=lifecycle or GoalLifecycle(),
    )
    return agent, pad


class TestGoalFlow:
    def test_complete_consults_planner(self, tmp_path):
        client = FakeChatClient([COMPLETE_REPLY, PLANNER_REPLY])
        agent, pad = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert client.calls == 2
        assert pad.current_goal() == "You have left the house"
        assert "step 1: Reached the ground floor" in pad.read()

    def test_in_progress_does_not_consult_planner(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _ = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert client.calls == 1

    def test_planner_record_in_trace(self, tmp_path):
        client = FakeChatClient([COMPLETE_REPLY, PLANNER_REPLY])
        agent, _ = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        records = [json.loads(line) for line in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        assert records[0].get("type") == "step"
        assert records[0]["goal_status"] == "complete"
        planner_recs = [r for r in records if r.get("type") == "planner"]
        assert len(planner_recs) == 1
        rec = planner_recs[0]
        assert rec["trigger"] == "goal_complete"
        assert rec["goal"] == "You have left the house"
        assert rec["goal_changed"] is True
        assert rec["budget"] == 30
        assert rec["milestone_note"] == "Reached the ground floor"

    def test_cold_open_plans_first(self, tmp_path):
        client = FakeChatClient([PLANNER_REPLY, VALID_REPLY])
        agent, pad = make_goal_agent(tmp_path, client, seed_goal=None)
        asyncio.run(agent.run(max_steps=1))
        assert client.calls == 2
        # first call was the planner (its system prompt, not the actor's)
        assert "strategic planner" in client.seen_messages[0][0]["content"]
        assert pad.current_goal() == "You have left the house"

    def test_seeded_goal_skips_cold_open(self, tmp_path):
        client = FakeChatClient([VALID_REPLY])
        agent, _ = make_goal_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=1))
        assert client.calls == 1

    def test_planner_fallback_keeps_goal(self, tmp_path):
        client = FakeChatClient([COMPLETE_REPLY, "garbage", "garbage", "garbage"])
        agent, pad = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert pad.current_goal() == "Leave the bedroom"
        # completion is still journaled even when planning fell back
        assert "step 1: Leave the bedroom" in pad.read()

    def test_dropped_patch_sections_logged(self, tmp_path):
        hijack = json.dumps({
            "observation": "o", "reasoning": "r",
            "scratchpad_update": "## Current Goal\nHijacked",
            "actions": [{"action": "WAIT", "repeat": 1}],
        })
        client = FakeChatClient([hijack])
        agent, pad = make_goal_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        record = json.loads(
            (tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0])
        assert record["dropped_patch_sections"] == ["Current Goal"]
        assert pad.current_goal() == "Leave the bedroom"

    def test_legacy_agent_without_planner_unchanged(self, tmp_path):
        agent, _, inp = make_agent(tmp_path, FakeChatClient([COMPLETE_REPLY]))
        asyncio.run(agent.step(1))      # no planner/lifecycle → no second call
        assert inp.executed == [(AgentAction.WAIT, 1)]

    def test_planner_timeout_keeps_goal(self, tmp_path, monkeypatch):
        # Simulate a planner TimeoutError: the first wait_for (actor inference)
        # passes through normally; the second (planner) raises TimeoutError
        # immediately, exercising the _run_planner timeout branch with no
        # background threads racing to complete.
        import agent as agent_module

        call_count = 0
        original_wait_for = asyncio.wait_for

        async def patched_wait_for(coro, timeout):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # first call: actor inference — run normally
                return await original_wait_for(coro, timeout)
            # second call: planner — cancel the coro and raise TimeoutError
            coro.close()
            raise TimeoutError

        monkeypatch.setattr(agent_module.asyncio, "wait_for", patched_wait_for)

        client = FakeChatClient([COMPLETE_REPLY, PLANNER_REPLY])
        capture, inp = FakeCapture(), FakeInput()
        pad = Scratchpad(tmp_path / "pad.md")
        pad.set_goal("Leave the bedroom")
        lifecycle = GoalLifecycle()
        agent = Agent(
            settings=Settings(), capture=capture, input_backend=inp,
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            inference_timeout_s=0.1,
            planner=Planner(client, pad), lifecycle=lifecycle,
        )
        asyncio.run(agent.step(1))
        assert pad.current_goal() == "Leave the bedroom"
        assert lifecycle.steps_on_goal == 0          # reset so trigger doesn't re-fire
        records = [json.loads(line) for line in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        planner_rec = [r for r in records if r.get("type") == "planner"][0]
        assert any("timed out" in e for e in planner_rec["validation_errors"])

    def test_budget_exhaustion_consults_planner(self, tmp_path):
        # WAIT replies: a MOVE reply on frozen frames would now (correctly)
        # fire MOVEMENT_STUCK at step 9, before the budget runs out
        wait_reply = json.dumps({
            "observation": "Waiting.", "reasoning": "r",
            "scratchpad_update": None,
            "actions": [{"action": "WAIT", "repeat": 1}],
        })
        replies = [wait_reply] * BUDGET_MIN + [PLANNER_REPLY]
        client = FakeChatClient(replies)
        agent, _ = make_goal_agent(
            tmp_path, client, lifecycle=GoalLifecycle(budget=BUDGET_MIN))
        asyncio.run(agent.run(max_steps=BUDGET_MIN))
        assert client.calls == BUDGET_MIN + 1        # 10 actor + 1 planner
        records = [json.loads(line) for line in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        planner_rec = [r for r in records if r.get("type") == "planner"][0]
        assert planner_rec["trigger"] == "budget_exhausted"


class TestFrozenFrameDetector:
    def test_raises_after_consecutive_identical_frames(self, tmp_path):
        from core.runner import EmulatorFrozenError
        # FakeCapture returns identical frames; diff 0.0 < 0.1% every step.
        # Step 1 has no prev frame; steps 2..11 increment the counter to 10,
        # and the step-11 raise happens BEFORE that step's LLM call.
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        with pytest.raises(EmulatorFrozenError):
            asyncio.run(agent.run(max_steps=30))
        assert client.calls == 10

    def test_dialogue_box_does_not_count_as_frozen(self, tmp_path):
        # identical frames WITH a box open = the game waiting on input, not a hang
        client = FakeChatClient([VALID_REPLY])
        agent = TestTextBoxFeedback.make_boxed_agent(tmp_path, client)
        asyncio.run(agent.run(max_steps=15))     # must not raise
        assert agent._frozen.streak == 0     # box frames reset, never accumulate


_SCREEN_CHECK_TEXT = "SCREEN CHECK: no dialogue box and no menu is open on this screen."
_SCREEN_CHECK_NOT_REAL = "NOT real"


class TestScreenCheck:
    def test_no_ui_gets_screen_check_assertion(self, tmp_path):
        """Default FakeCapture (solid green, no white) → SCREEN CHECK in prompt."""
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        user = client.seen_messages[0][-1]["content"]
        assert "SCREEN CHECK" in user
        assert _SCREEN_CHECK_NOT_REAL in user

    def test_open_box_suppresses_screen_check(self, tmp_path):
        """BoxedCapture (dialogue box open) → SCREEN CHECK absent, box branch fires."""
        client = FakeChatClient([VALID_REPLY])
        agent = TestTextBoxFeedback.make_boxed_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        assert "SCREEN CHECK" not in client.seen_messages[0][-1]["content"]

    def test_menu_frame_asserts_menu_open_screen_check(self, tmp_path):
        """Side-menu white rect (80×100 px = 20.8%, luma 255 = measured real
        UI white) → a POSITIVE SCREEN CHECK assertion that a menu IS open.

        Session 18: the assertion was previously withheld on ui_open, so a
        detector false positive silently licensed the model to hallucinate a
        menu for 4.2 hours. SCREEN CHECK must be ground truth in BOTH
        directions; pixel-change override guidance stays in feedback.
        """
        class MenuCapture(FakeCapture):
            def crop_to_viewport(self, frame):
                self.calls.append("crop_to_viewport")
                viewport = Image.new("RGB", (240, 160), (80, 120, 80))
                viewport.paste(Image.new("RGB", (80, 100), (255, 255, 255)), (150, 10))
                return viewport

        client = FakeChatClient([VALID_REPLY])
        pad = Scratchpad(tmp_path / "pad.md")
        agent = Agent(settings=Settings(), capture=MenuCapture(),
                      input_backend=FakeInput(), client=client,
                      scratchpad=pad, run_dir=tmp_path / "run")
        asyncio.run(agent.step(1))
        user = client.seen_messages[0][-1]["content"]
        assert "SCREEN CHECK: a menu or UI panel IS open" in user
        assert "no dialogue box and no menu" not in user
        assert "reflect the menu, not walking" in user
        record = json.loads((tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0])
        assert record["ui_overlay_open"] is True

    def test_ui_overlay_logged_false_when_absent(self, tmp_path):
        """FakeCapture frame (no white) → ui_overlay_open: false in trace."""
        client = FakeChatClient([VALID_REPLY])
        agent, _, _ = make_agent(tmp_path, client)
        asyncio.run(agent.step(1))
        record = json.loads((tmp_path / "run" / "trace.jsonl").read_text().splitlines()[0])
        assert record["ui_overlay_open"] is False


class TestCheckpointIntegration:
    """Checkpointing wired into the agent loop (spec §5)."""

    def test_checkpoint_every_n_steps(self, tmp_path):
        from core.runner import CheckpointManager
        client = FakeChatClient([VALID_REPLY])
        capture, inp = FakeCapture(), FakeInput()
        pad = Scratchpad(tmp_path / "pad.md")
        agent = Agent(
            settings=Settings(), capture=capture, input_backend=inp,
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            checkpoints=CheckpointManager(tmp_path / "run", tmp_path / "pad.md",
                                          inp, every=2),
        )
        asyncio.run(agent.run(max_steps=3))
        assert ("hotkey", "savestate") in inp.executed
        manifest = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
        assert manifest[0]["step"] == 2
        assert len(manifest) == 1


class TestStallEscalationRollback:
    def test_escalation_presses_loadstate_and_consults(self, tmp_path):
        """Session 18: 170 consecutive same-goal budget failures, 65 saved
        checkpoints, zero restores. When escalation_due(), the loop must
        press loadstate, journal it, trace a world_event, and consult the
        planner with the stall_escalation trigger — failures reset after."""
        from core.goals import ESCALATION_FAILURES, PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback
        from core.runner import CheckpointManager

        class FakePlanner:
            def __init__(self):
                self.contexts = []

            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                self.contexts.append(context)
                return PlanOutcome(goal="seeded goal", goal_changed=False,
                                   budget=40, milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        client = FakeChatClient([VALID_REPLY])
        inp = FakeInput()
        pad = Scratchpad(tmp_path / "pad.md")
        pad.set_goal("seeded goal")
        lifecycle = GoalLifecycle(budget=1,
                                  failures_on_goal=ESCALATION_FAILURES - 1)
        agent = Agent(
            settings=Settings(), capture=FakeCapture(), input_backend=inp,
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            planner=FakePlanner(), lifecycle=lifecycle,
            checkpoints=CheckpointManager(tmp_path / "run", tmp_path / "pad.md",
                                          inp, every=50),
        )
        asyncio.run(agent.step(1))

        assert ("hotkey", "loadstate") in inp.executed
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        events = [r for r in records if r["type"] == "world_event"]
        assert any(r["event"] == "stall_rollback" for r in events)
        planner_recs = [r for r in records if r["type"] == "planner"]
        assert [r["trigger"] for r in planner_recs] == ["stall_escalation"]
        assert "ROLLED BACK" in agent.planner.contexts[0]
        assert lifecycle.failures_on_goal == 0
        assert "rolled back" in pad.read()

    def test_no_escalation_below_threshold(self, tmp_path):
        """One failure short → ordinary budget_exhausted consult, no loadstate."""
        from core.goals import ESCALATION_FAILURES, PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback
        from core.runner import CheckpointManager

        class FakePlanner:
            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                return PlanOutcome(goal="seeded goal", goal_changed=False,
                                   budget=40, milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        client = FakeChatClient([VALID_REPLY])
        inp = FakeInput()
        pad = Scratchpad(tmp_path / "pad.md")
        pad.set_goal("seeded goal")
        lifecycle = GoalLifecycle(budget=1,
                                  failures_on_goal=ESCALATION_FAILURES - 2)
        agent = Agent(
            settings=Settings(), capture=FakeCapture(), input_backend=inp,
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            planner=FakePlanner(), lifecycle=lifecycle,
            checkpoints=CheckpointManager(tmp_path / "run", tmp_path / "pad.md",
                                          inp, every=50),
        )
        asyncio.run(agent.step(1))
        assert ("hotkey", "loadstate") not in inp.executed
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        planner_recs = [r for r in records if r["type"] == "planner"]
        assert [r["trigger"] for r in planner_recs] == ["budget_exhausted"]


class TestRoomReidentificationIntegration:
    def test_round_trip_restores_room_one(self, tmp_path):
        """Session 18: 29 stair transits allocated rooms 2-30 for the same
        two rooms. A→B→A through the same doors must come back to room 1
        with its map intact, journaled as a return, not a new area."""
        world, other = patterned_world(), patterned_world(seed=99)
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture([
                window(world, 5, 5),     # step 1: seeds room 1 fingerprint
                window(other, 5, 5),     # step 2: suspected transition
                window(other, 6, 6),     # step 3: confirmed → room 2
                window(world, 5, 5),     # step 4: suspected again
                window(world, 5, 5),     # step 5: confirmed → room 1 again
            ]),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
        )
        asyncio.run(agent.run(max_steps=5))
        assert agent.world.room_no == 1
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        events = [r for r in records if r["type"] == "world_event"]
        assert [e["room_no"] for e in events] == [2, 1]
        assert events[0]["revisit"] is False
        assert events[1]["revisit"] is True
        pad = agent.scratchpad.read()
        assert "entered a new area (room 2)" in pad
        assert "returned to a known area (room 1)" in pad
        fifth_user = client.seen_messages[4][-1]["content"]
        assert "map memory for this room was RESTORED" in fifth_user


class TestMenuToggleLoopIntegration:
    def test_start_mashing_consults_planner_mechanically(self, tmp_path):
        """Session 18: 1,434 START presses, no trigger ever fired — frames
        kept changing (38%/step) and no dialogue opened. Consecutive
        START/B-only steps must consult the planner as menu_loop."""
        from core.goals import MENU_LOOP_REPEATS, PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback

        class FakePlanner:
            def __init__(self):
                self.contexts = []

            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                self.contexts.append(context)
                return PlanOutcome(goal="seeded goal", goal_changed=False,
                                   budget=40, milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        start_reply = json.dumps({
            "observation": "A menu seems open.",
            "reasoning": "Toggle it closed.",
            "scratchpad_update": None,
            "actions": [{"action": "PRESS_START", "repeat": 1}],
        })
        client = FakeChatClient([start_reply])
        pad = Scratchpad(tmp_path / "pad.md")
        pad.set_goal("seeded goal")
        agent = Agent(
            settings=Settings(), capture=FakeCapture(), input_backend=FakeInput(),
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            planner=FakePlanner(), lifecycle=GoalLifecycle(),
        )
        asyncio.run(agent.run(max_steps=MENU_LOOP_REPEATS + 1))
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
                   if json.loads(l)["type"] == "planner"]
        assert [r["trigger"] for r in records] == ["menu_loop"]
        assert "START" in agent.planner.contexts[0]


class TestFruitlessInteractionIntegration:
    def test_a_mashing_at_nothing_consults_planner(self, tmp_path):
        """Session 19: 70+ consecutive PRESS_A steps at an empty tile while
        hallucinating a dialogue box — invisible to every existing trigger.
        Matched zero-displacement scrolls + PRESS_A + no box must consult
        the planner as fruitless_interaction."""
        from core.goals import FRUITLESS_A_REPEATS, PlanOutcome
        from core.llm import ChatResult
        from core.llm.schema import planner_fallback

        class FakePlanner:
            def __init__(self):
                self.contexts = []

            def note_observation(self, text):
                pass

            def plan(self, frame, context, *, completed, step_no):
                self.contexts.append(context)
                return PlanOutcome(goal="seeded goal", goal_changed=False,
                                   budget=40, milestone_note=None,
                                   chat=ChatResult(planner_fallback(), "", 0, []))

        a_reply = json.dumps({
            "observation": "A dialogue box is open.",
            "reasoning": "Press A to advance the text.",
            "scratchpad_update": None,
            "actions": [{"action": "PRESS_A", "repeat": 1}],
        })
        client = FakeChatClient([a_reply])
        pad = Scratchpad(tmp_path / "pad.md")
        pad.set_goal("seeded goal")
        agent = Agent(
            settings=Settings(), capture=FakeCapture(), input_backend=FakeInput(),
            client=client, scratchpad=pad, run_dir=tmp_path / "run",
            planner=FakePlanner(), lifecycle=GoalLifecycle(),
        )
        asyncio.run(agent.run(max_steps=FRUITLESS_A_REPEATS + 2))
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()
                   if json.loads(l)["type"] == "planner"]
        assert [r["trigger"] for r in records] == ["fruitless_interaction"]
        assert "NO" in agent.planner.contexts[0]


class TestUiFramesDontMintTransitions:
    def test_stale_suspicion_does_not_confirm_across_a_menu(self, tmp_path):
        """Session 19 step 17: a busy-scene scroll mismatch set the pending
        flag, the pause menu opened (estimation skipped — but pending
        SURVIVED and the menu frame became the anchor), and the menu-closed
        frame then 'confirmed' the stale suspicion. UI frames must clear the
        pending flag and never become scroll anchors."""
        world, other = patterned_world(), patterned_world(seed=99)
        menu = window(other, 5, 5).copy()
        menu.paste(Image.new("RGB", (80, 100), (255, 255, 255)), (150, 10))
        client = FakeChatClient([VALID_REPLY])
        agent = Agent(
            settings=Settings(),
            capture=SequenceCapture([
                window(world, 5, 5),    # step 1: clean
                window(other, 5, 5),    # step 2: unmatched → suspected
                menu,                   # step 3: menu open → skip, clear pending
                window(other, 5, 5),    # step 4: menu closed — must NOT confirm
            ]),
            input_backend=FakeInput(), client=client,
            scratchpad=Scratchpad(tmp_path / "pad.md"),
            run_dir=tmp_path / "run",
        )
        asyncio.run(agent.run(max_steps=4))
        records = [json.loads(l) for l in
                   (tmp_path / "run" / "trace.jsonl").read_text().splitlines()]
        assert [r for r in records if r["type"] == "world_event"] == []
        assert agent.world.room_no == 1
