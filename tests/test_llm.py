"""Unit tests for the LLM layer (core/llm/) — no emulator, no live model.

Covers the §6 fixture corpus deferred from Phase 2: markdown-fenced JSON,
JSON with surrounding prose, truncated JSON, and invalid enum actions, each
asserted to fail or recover at the right pipeline stage (ARCHITECTURE.md §4).
"""

import json
import os

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from core.input.base import AgentAction
from core.llm.client import (
    LLMClient,
    LLMConfig,
    LLMConfigError,
    LLMError,
    PayloadFormat,
    build_payload,
)
from core.llm.parse import (
    MAX_ATTEMPTS,
    ParseError,
    chat_with_retry,
    extract_first_json_object,
    parse_agent_response,
    strip_markdown_fences,
)
from core.llm.schema import (
    ActionCommand,
    AgentResponse,
    PlannerResponse,
    fallback_response,
    planner_fallback,
)

# --------------------------------------------------------------------------
# Fixture corpus (§6: parse pipeline)
# --------------------------------------------------------------------------

VALID_DICT = {
    "observation": "Player centered in bedroom; door visible at J3.",
    "reasoning": "Walk right twice to reach the door.",
    "scratchpad_update": None,
    "actions": [{"action": "MOVE_RIGHT", "repeat": 2}],
}
VALID_JSON = json.dumps(VALID_DICT)

FENCED_JSON = f"```json\n{VALID_JSON}\n```"
FENCED_NO_LANG = f"```\n{VALID_JSON}\n```"
PROSE_WRAPPED = f"Sure! Here is my analysis:\n{FENCED_JSON}\nLet me know if that helps."
TRUNCATED_JSON = VALID_JSON[: len(VALID_JSON) // 2]
UNCLOSED_FENCE = f"```json\n{TRUNCATED_JSON}"

BAD_ENUM_DICT = dict(VALID_DICT, actions=[{"action": "WALK_RIGHT", "repeat": 1}])
BAD_ENUM_JSON = json.dumps(BAD_ENUM_DICT)

# Bulletproofing corpus: deeply nested arrays, escaped-JSON string values,
# double-encoded replies, and objects split across lines with trailing
# whitespace — every malformed shape a small local model produces in the wild.

NESTED_ARRAYS_DICT = dict(
    VALID_DICT,
    route_plan=[[["A1", "B2"], ["C3", ["D4", ["E5"]]]], [], [[{"leg": ["F6", []]}]]],
)
NESTED_ARRAYS_JSON = json.dumps(NESTED_ARRAYS_DICT)

EMBEDDED_JSON_STRING_DICT = dict(
    VALID_DICT,
    observation="Save path is C:\\runs\\",
    scratchpad_update='sign: {"town": "Pallet", "exits": ["north"], "pos": {"x": 3, "y": [1, 2]}}',
)
EMBEDDED_JSON_STRING = json.dumps(EMBEDDED_JSON_STRING_DICT)

# the whole object arrives as ONE JSON string: "{\"observation\": ...}"
DOUBLE_ENCODED = json.dumps(VALID_JSON)

SPLIT_LINES_JSON = (
    '{  \n'
    '  "observation":\t\n'
    '      "Player centered in bedroom; door visible at J3.",   \n'
    '  "reasoning":   \n'
    '      "Walk right twice to reach the door.",\t \n'
    '  "scratchpad_update":\n'
    '      null,  \n'
    '  "actions": [  \n'
    '      {  \n'
    '          "action": "MOVE_RIGHT",  \n'
    '          "repeat":\n'
    '              2  \n'
    '      }  \n'
    '  ]  \n'
    '}  \n'
    '   '
)
SPLIT_LINES_CRLF = SPLIT_LINES_JSON.replace("\n", "\r\n")


# --------------------------------------------------------------------------
# Schema (§4.2)
# --------------------------------------------------------------------------

class TestSchema:
    def test_valid_response_parses(self):
        response = AgentResponse.model_validate(VALID_DICT)
        assert response.observation.startswith("Player centered")
        assert response.scratchpad_update is None
        assert response.actions[0].action is AgentAction.MOVE_RIGHT
        assert response.actions[0].repeat == 2

    def test_repeat_defaults_to_one(self):
        command = ActionCommand(action=AgentAction.PRESS_A)
        assert command.repeat == 1

    @pytest.mark.parametrize("repeat", [0, -1, 11])
    def test_repeat_out_of_bounds_rejected(self, repeat):
        with pytest.raises(Exception) as exc_info:
            ActionCommand(action=AgentAction.PRESS_A, repeat=repeat)
        assert "repeat" in str(exc_info.value)

    def test_unknown_action_rejected(self):
        with pytest.raises(Exception) as exc_info:
            ActionCommand(action="WALK_RIGHT")
        assert "WALK_RIGHT" in str(exc_info.value)

    def test_actions_must_be_nonempty(self):
        with pytest.raises(Exception):
            AgentResponse.model_validate(dict(VALID_DICT, actions=[]))

    def test_scratchpad_update_is_required_but_nullable(self):
        # §4.2 blueprint: `scratchpad_update: str | None` with no default —
        # the model must emit the key explicitly, null meaning "no change".
        data = dict(VALID_DICT)
        del data["scratchpad_update"]
        with pytest.raises(Exception):
            AgentResponse.model_validate(data)
        ok = AgentResponse.model_validate(dict(VALID_DICT, scratchpad_update="In bedroom"))
        assert ok.scratchpad_update == "In bedroom"

    def test_observation_and_reasoning_required(self):
        for field in ("observation", "reasoning"):
            data = dict(VALID_DICT)
            del data[field]
            with pytest.raises(Exception):
                AgentResponse.model_validate(data)

    def test_fallback_response_is_safe_noop(self):
        fallback = fallback_response()
        assert fallback.reasoning == "validation fallback"
        assert fallback.scratchpad_update is None
        assert [c.action for c in fallback.actions] == [AgentAction.WAIT]


# --------------------------------------------------------------------------
# Parse stages (§4.3)
# --------------------------------------------------------------------------

class TestStripMarkdownFences:
    def test_strips_json_fence(self):
        assert strip_markdown_fences(FENCED_JSON).strip() == VALID_JSON

    def test_strips_anonymous_fence(self):
        assert strip_markdown_fences(FENCED_NO_LANG).strip() == VALID_JSON

    def test_unfenced_text_unchanged(self):
        assert strip_markdown_fences(VALID_JSON) == VALID_JSON

    def test_unclosed_fence_marker_removed(self):
        stripped = strip_markdown_fences(UNCLOSED_FENCE)
        assert "```" not in stripped
        assert stripped.strip() == TRUNCATED_JSON.strip()


class TestExtractFirstJsonObject:
    def test_extracts_object_with_prose_around(self):
        text = f"Thinking out loud... {VALID_JSON} ...done."
        assert extract_first_json_object(text) == VALID_JSON

    def test_extracts_nested_object(self):
        text = 'noise {"a": {"b": {"c": 1}}, "d": 2} trailing'
        assert extract_first_json_object(text) == '{"a": {"b": {"c": 1}}, "d": 2}'

    def test_braces_inside_strings_ignored(self):
        text = '{"observation": "a door shaped like }{", "x": 1}'
        assert extract_first_json_object(text) == text

    def test_truncated_object_raises(self):
        with pytest.raises(ParseError):
            extract_first_json_object(TRUNCATED_JSON)

    def test_no_object_raises(self):
        with pytest.raises(ParseError):
            extract_first_json_object("I see a bedroom with a rug.")

    def test_deeply_nested_arrays_with_prose(self):
        text = f"Routing... {NESTED_ARRAYS_JSON} ...end."
        assert extract_first_json_object(text) == NESTED_ARRAYS_JSON

    def test_brackets_inside_strings_ignored(self):
        text = '{"a": ["][", "}{"], "b": [1]}'
        assert extract_first_json_object(text) == text

    def test_escaped_json_string_values(self):
        text = f"Noting the sign. {EMBEDDED_JSON_STRING} Done."
        assert extract_first_json_object(text) == EMBEDDED_JSON_STRING

    def test_string_ending_in_escaped_backslash(self):
        text = '{"observation": "saved to C:\\\\runs\\\\", "x": 1}'
        assert extract_first_json_object(text) == text

    def test_multiline_object_with_trailing_whitespace(self):
        extracted = extract_first_json_object(SPLIT_LINES_JSON)
        assert json.loads(extracted)["actions"][0]["repeat"] == 2


class TestParsePipeline:
    def test_happy_path_fenced_with_prose(self):
        response = parse_agent_response(PROSE_WRAPPED)
        assert response.actions[0].action is AgentAction.MOVE_RIGHT

    def test_bare_json_parses(self):
        response = parse_agent_response(VALID_JSON)
        assert response.actions[0].repeat == 2

    def test_invalid_enum_raises_with_exact_value(self):
        with pytest.raises(ParseError) as exc_info:
            parse_agent_response(BAD_ENUM_JSON)
        assert "WALK_RIGHT" in str(exc_info.value)

    def test_truncated_raises(self):
        with pytest.raises(ParseError):
            parse_agent_response(UNCLOSED_FENCE)

    def test_repeat_out_of_bounds_raises(self):
        bad = json.dumps(
            dict(VALID_DICT, actions=[{"action": "MOVE_UP", "repeat": 99}])
        )
        with pytest.raises(ParseError):
            parse_agent_response(bad)

    def test_non_json_garbage_raises(self):
        with pytest.raises(ParseError):
            parse_agent_response("{not json at all]}")


class TestBulletproofCorpus:
    """Expanded §6 corpus: edge shapes that must parse end-to-end."""

    def test_nested_arrays_fenced_with_prose(self):
        raw = f"Plan attached.\n```json\n{NESTED_ARRAYS_JSON}\n```\nEnd."
        response = parse_agent_response(raw)
        assert response.actions[0].action is AgentAction.MOVE_RIGHT

    def test_escaped_json_string_value_survives(self):
        response = parse_agent_response(f"Noted. {EMBEDDED_JSON_STRING}")
        assert response.scratchpad_update.startswith('sign: {"town": "Pallet"')
        assert response.observation == "Save path is C:\\runs\\"

    def test_double_encoded_object_recovered(self):
        response = parse_agent_response(DOUBLE_ENCODED)
        assert response.actions[0].action is AgentAction.MOVE_RIGHT
        assert response.actions[0].repeat == 2

    def test_double_encoded_fenced_recovered(self):
        response = parse_agent_response(f"```json\n{DOUBLE_ENCODED}\n```")
        assert response.actions[0].repeat == 2

    def test_double_encoded_garbage_still_fails(self):
        # outer string decodes but contains no object → still a ParseError
        with pytest.raises(ParseError):
            parse_agent_response(json.dumps("no json in here"))

    def test_leading_quoted_prose_not_mistaken_for_double_encoding(self):
        # starts with a quote but is NOT one JSON string → normal extraction
        response = parse_agent_response(f'"On my way!" he said. {VALID_JSON}')
        assert response.actions[0].repeat == 2

    def test_split_lines_trailing_whitespace(self):
        response = parse_agent_response(SPLIT_LINES_JSON)
        assert response.actions[0].repeat == 2

    def test_split_lines_crlf_fenced(self):
        raw = f"```json\r\n{SPLIT_LINES_CRLF}```"
        response = parse_agent_response(raw)
        assert response.actions[0].action is AgentAction.MOVE_RIGHT


# --------------------------------------------------------------------------
# Retry loop (§4.4)
# --------------------------------------------------------------------------

class FakeClient:
    """Scripted stand-in for LLMClient.chat — records every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []          # list of message-list snapshots
        self.images_seen = []

    def chat(self, messages, images_b64=None, **_):
        self.calls.append([dict(m) for m in messages])
        self.images_seen.append(images_b64)
        return self.replies[len(self.calls) - 1]


SYSTEM_TURN = {"role": "system", "content": "You are the navigator."}
USER_TURN = {"role": "user", "content": "What do you see?"}


class TestChatWithRetry:
    def test_first_try_success_no_retries(self):
        client = FakeClient([FENCED_JSON])
        result = chat_with_retry(client, [SYSTEM_TURN, USER_TURN], images_b64=["abc"])
        assert result.response.actions[0].action is AgentAction.MOVE_RIGHT
        assert result.retries == 0
        assert result.validation_errors == []
        assert result.raw_response == FENCED_JSON
        assert client.images_seen == [["abc"]]

    def test_recovers_on_second_attempt_with_corrective_turn(self):
        client = FakeClient([BAD_ENUM_JSON, VALID_JSON])
        result = chat_with_retry(client, [SYSTEM_TURN, USER_TURN])

        assert result.retries == 1
        assert len(result.validation_errors) == 1
        assert result.validation_errors[0].startswith("attempt 1:")
        assert result.response.actions[0].action is AgentAction.MOVE_RIGHT

        # Second call must carry the failed reply plus the corrective user
        # turn quoting the exact validation error (§4.4).
        second_convo = client.calls[1]
        assert second_convo[0] == SYSTEM_TURN
        assert second_convo[-2]["role"] == "assistant"
        assert second_convo[-2]["content"] == BAD_ENUM_JSON
        assert second_convo[-1]["role"] == "user"
        assert "failed validation" in second_convo[-1]["content"]
        assert "WALK_RIGHT" in second_convo[-1]["content"]

    def test_exhaustion_returns_wait_fallback(self):
        client = FakeClient([BAD_ENUM_JSON, TRUNCATED_JSON, "no json here"])
        result = chat_with_retry(client, [SYSTEM_TURN, USER_TURN])

        assert len(client.calls) == 3
        assert result.retries == 3
        assert len(result.validation_errors) == 3
        assert result.response.reasoning == "validation fallback"
        assert [c.action for c in result.response.actions] == [AgentAction.WAIT]

    def test_caller_messages_not_mutated(self):
        messages = [SYSTEM_TURN, USER_TURN]
        client = FakeClient([BAD_ENUM_JSON, VALID_JSON])
        chat_with_retry(client, messages)
        assert messages == [SYSTEM_TURN, USER_TURN]


# --------------------------------------------------------------------------
# Client config & payload shaping (§4.1)
# --------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def clean_llm_env(monkeypatch):
    """Strip real LLM_* / PAYLOAD_FORMAT variables so tests are hermetic."""
    for key in list(os.environ):
        if key.startswith("LLM_") or key == "PAYLOAD_FORMAT":
            monkeypatch.delenv(key)


class TestLLMConfig:
    def test_from_real_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_API_URL", "http://envhost:9000/v1")
        monkeypatch.setenv("LLM_API_KEY", "sk-env")
        monkeypatch.setenv("LLM_MODEL_NAME", "env-model")
        monkeypatch.setenv("PAYLOAD_FORMAT", "raw_b64")
        config = LLMConfig.from_env(env_file=tmp_path / "missing.env")
        assert config.api_url == "http://envhost:9000/v1"
        assert config.api_key == "sk-env"
        assert config.model == "env-model"
        assert config.payload_format is PayloadFormat.RAW_B64

    def test_env_file_fallback_and_env_wins(self, monkeypatch, tmp_path):
        env = tmp_path / ".env"
        env.write_text(
            "LLM_API_URL=http://filehost:8000/v1\n"
            "LLM_API_KEY=sk-file\n"
            "LLM_MODEL_NAME=file-model\n"
            "PAYLOAD_FORMAT=raw_b64\n"
        )
        config = LLMConfig.from_env(env_file=env)
        assert config.model == "file-model"
        assert config.api_key == "sk-file"

        monkeypatch.setenv("LLM_MODEL_NAME", "env-model")
        config = LLMConfig.from_env(env_file=env)
        assert config.model == "env-model"          # real env beats file
        assert config.api_url == "http://filehost:8000/v1"

    def test_payload_format_defaults_to_image_url(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_MODEL_NAME", "m")
        config = LLMConfig.from_env(env_file=tmp_path / "missing.env")
        assert config.payload_format is PayloadFormat.IMAGE_URL_B64

    def test_missing_model_raises(self, tmp_path):
        with pytest.raises(LLMConfigError):
            LLMConfig.from_env(env_file=tmp_path / "missing.env")

    def test_unknown_payload_format_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_MODEL_NAME", "m")
        monkeypatch.setenv("PAYLOAD_FORMAT", "carrier_pigeon")
        with pytest.raises(LLMConfigError):
            LLMConfig.from_env(env_file=tmp_path / "missing.env")

    def test_from_env_reads_sampling_params(self, tmp_path):
        env = tmp_path / ".env"
        env.write_text(
            "LLM_MODEL_NAME=m\nLLM_TEMPERATURE=0.1\nLLM_MAX_TOKENS=256\n"
        )
        config = LLMConfig.from_env(env_file=env)
        assert config.temperature == 0.1
        assert config.max_tokens == 256

    def test_sampling_defaults_when_unset(self, monkeypatch, tmp_path):
        monkeypatch.setenv("LLM_MODEL_NAME", "m")
        config = LLMConfig.from_env(env_file=tmp_path / "missing.env")
        assert config.temperature == 0.7
        assert config.max_tokens == 1024


class TestBuildPayload:
    MESSAGES = [
        {"role": "system", "content": "navigator"},
        {"role": "user", "content": "what do you see?"},
    ]

    def test_image_url_b64_shape(self):
        payload = build_payload(
            "m", self.MESSAGES, ["AAAA"], PayloadFormat.IMAGE_URL_B64
        )
        assert payload["model"] == "m"
        assert "images" not in payload
        user_content = payload["messages"][-1]["content"]
        assert user_content[0] == {"type": "text", "text": "what do you see?"}
        assert user_content[1]["type"] == "image_url"
        assert user_content[1]["image_url"]["url"] == "data:image/png;base64,AAAA"
        # caller's messages must not be mutated
        assert self.MESSAGES[-1]["content"] == "what do you see?"

    def test_raw_b64_shape(self):
        payload = build_payload("m", self.MESSAGES, ["AAAA"], PayloadFormat.RAW_B64)
        assert payload["images"] == ["AAAA"]
        assert payload["messages"][-1]["content"] == "what do you see?"

    def test_no_images_keeps_plain_messages(self):
        for fmt in PayloadFormat:
            payload = build_payload("m", self.MESSAGES, None, fmt)
            assert payload["messages"] == self.MESSAGES
            assert "images" not in payload


class TestGoalStatus:
    def _minimal(self, **extra):
        data = {
            "observation": "o", "reasoning": "r", "scratchpad_update": None,
            "actions": [{"action": "WAIT", "repeat": 1}],
        }
        data.update(extra)
        return data

    def test_defaults_to_in_progress(self):
        resp = AgentResponse.model_validate(self._minimal())
        assert resp.goal_status == "in_progress"

    def test_accepts_complete_and_stuck(self):
        for status in ("complete", "stuck"):
            resp = AgentResponse.model_validate(self._minimal(goal_status=status))
            assert resp.goal_status == status

    def test_rejects_unknown_status(self):
        with pytest.raises(ParseError):
            parse_agent_response(json.dumps(self._minimal(goal_status="done")))

    def test_fallback_is_in_progress(self):
        assert fallback_response().goal_status == "in_progress"


class TestLLMClientChat:
    @staticmethod
    def make_client(handler, **config_overrides):
        config = LLMConfig(
            api_url="http://test/v1",
            api_key="sk-test",
            model="test-model",
            **config_overrides,
        )
        return LLMClient(config, transport=httpx.MockTransport(handler))

    def test_posts_openai_shape_and_returns_content(self):
        seen = {}

        def handler(request):
            seen["path"] = request.url.path
            seen["auth"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "hello"}}]}
            )

        client = self.make_client(handler)
        text = client.chat([{"role": "user", "content": "hi"}])
        assert text == "hello"
        assert seen["path"] == "/v1/chat/completions"
        assert seen["auth"] == "Bearer sk-test"
        assert seen["body"]["model"] == "test-model"
        assert seen["body"]["messages"][0]["content"] == "hi"

    def test_pinned_sampling_params_in_payload(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client = self.make_client(handler)
        client.chat([{"role": "user", "content": "hi"}])
        assert seen["body"]["temperature"] == 0.7
        assert seen["body"]["max_tokens"] == 1024

    def test_caller_gen_kwargs_beat_pinned_defaults(self):
        seen = {}

        def handler(request):
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "ok"}}]}
            )

        client = self.make_client(handler)
        client.chat([{"role": "user", "content": "hi"}],
                    temperature=0.0, max_tokens=64)
        assert seen["body"]["temperature"] == 0.0
        assert seen["body"]["max_tokens"] == 64

    def test_http_error_raises_llm_error(self):
        def handler(request):
            return httpx.Response(500, text="boom")

        client = self.make_client(handler)
        with pytest.raises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_malformed_response_raises_llm_error(self):
        def handler(request):
            return httpx.Response(200, json={"unexpected": True})

        client = self.make_client(handler)
        with pytest.raises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])


# --------------------------------------------------------------------------
# Generic parse/retry pipeline (parameterized schema)
# --------------------------------------------------------------------------

class ToyModel(BaseModel):
    answer: str


def toy_fallback() -> ToyModel:
    return ToyModel(answer="fallback")


class SeqClient:
    """Returns canned replies in order; repeats the last one."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.convos = []

    def chat(self, messages, images_b64=None, **_):
        self.calls += 1
        self.convos.append([dict(m) for m in messages])
        return self.replies[min(self.calls, len(self.replies)) - 1]


class TestGenericRetry:
    def test_parses_against_custom_model(self):
        result = chat_with_retry(
            SeqClient(['{"answer": "42"}']), [],
            model_cls=ToyModel, fallback=toy_fallback,
        )
        assert result.response.answer == "42"
        assert result.retries == 0

    def test_corrective_turn_quotes_custom_schema(self):
        client = SeqClient(['{"wrong": 1}', '{"answer": "ok"}'])
        result = chat_with_retry(client, [],
                                 model_cls=ToyModel, fallback=toy_fallback)
        assert result.retries == 1
        corrective = client.convos[1][-1]["content"]
        assert "answer" in corrective          # ToyModel's schema, not AgentResponse's

    def test_fallback_factory_used_on_exhaustion(self):
        client = SeqClient(["nonsense"])
        result = chat_with_retry(client, [], model_cls=ToyModel, fallback=toy_fallback)
        assert result.response.answer == "fallback"
        assert result.retries == MAX_ATTEMPTS

    def test_default_model_is_agent_response(self):
        # the actor path must keep working unchanged
        client = SeqClient([json.dumps({
            "observation": "o", "reasoning": "r", "scratchpad_update": None,
            "actions": [{"action": "WAIT", "repeat": 1}],
        })])
        result = chat_with_retry(client, [])
        assert isinstance(result.response, AgentResponse)


# --------------------------------------------------------------------------
# Planner schema with neutral-phrasing lint (spec §2.3)
# --------------------------------------------------------------------------

class TestPlannerResponse:
    def _make(self, **overrides):
        data = {"situation_summary": "fresh start",
                "next_goal": "You have left the house",
                "subgoals": [], "milestone_note": None, "step_budget": 30}
        data.update(overrides)
        return PlannerResponse.model_validate(data)

    def test_valid_response(self):
        resp = self._make()
        assert resp.next_goal == "You have left the house"
        assert resp.step_budget == 30

    def test_lint_rejects_grid_coordinates(self):
        # spec §2.3: goal phrasing leaks into behavior — coordinates banned
        with pytest.raises(ValidationError):
            self._make(next_goal="Reach the stairs at F3")

    def test_lint_rejects_screen_directions(self):
        for phrase in ("Go to the top-right corner", "the upper left stairs",
                       "head to the bottom-right"):
            with pytest.raises(ValidationError):
                self._make(next_goal=phrase)

    def test_lint_allows_neutral_goals(self):
        self._make(next_goal="You are standing outside the house")
        self._make(next_goal="A starter Pokémon is in your party")

    def test_lint_rejects_role_entities(self):
        # session 12: "Talk to the professor" locked the actor into a
        # laboratory misread for 70 steps — role titles leak like names do
        for phrase in ("Talk to the professor", "Find Prof. Oak",
                       "Defeat your rival", "Talk to Mom downstairs",
                       "Challenge the gym leader"):
            with pytest.raises(ValidationError):
                self._make(next_goal=phrase)

    def test_empty_next_goal_means_keep_current(self):
        assert self._make(next_goal="").next_goal == ""

    def test_defaults(self):
        resp = PlannerResponse.model_validate(
            {"situation_summary": "s", "next_goal": "Leave the room"})
        assert resp.subgoals == []
        assert resp.milestone_note is None
        assert resp.step_budget == 40

    def test_planner_fallback_keeps_goal(self):
        fb = planner_fallback()
        assert fb.next_goal == ""

    def test_lint_error_reaches_corrective_loop(self):
        # a coordinate-laced goal must trigger the retry machinery, then converge
        bad = json.dumps({"situation_summary": "s", "next_goal": "stairs at F3"})
        good = json.dumps({"situation_summary": "s", "next_goal": "You are downstairs"})
        client = SeqClient([bad, good])
        result = chat_with_retry(client, [], model_cls=PlannerResponse,
                                 fallback=planner_fallback)
        assert result.retries == 1
        assert result.response.next_goal == "You are downstairs"
        assert "neutral" in client.convos[1][-1]["content"]


# --------------------------------------------------------------------------
# Rate-limit / transient-error backoff (cloud backends; Ollama free tier)
# --------------------------------------------------------------------------

class TestRateLimitRetry:
    """A hosted backend 429s/503s under load; one agent step must not die for
    that. chat() retries transient statuses with backoff, honouring
    Retry-After, and still fails fast on deterministic errors (400, 500)."""

    OK = {"choices": [{"message": {"content": "ok"}}]}

    def make_client(self, handler):
        config = LLMConfig(api_url="http://test/v1", api_key="sk", model="m")
        return LLMClient(config, transport=httpx.MockTransport(handler))

    @pytest.fixture
    def sleeps(self, monkeypatch):
        import core.llm.client as client_mod
        recorded = []
        monkeypatch.setattr(client_mod.time, "sleep",
                            lambda seconds: recorded.append(seconds))
        return recorded

    def test_recovers_after_429s(self, sleeps):
        statuses = iter([429, 429, 200])

        def handler(request):
            status = next(statuses)
            if status == 200:
                return httpx.Response(200, json=self.OK)
            return httpx.Response(status, text="rate limited")

        client = self.make_client(handler)
        assert client.chat([{"role": "user", "content": "hi"}]) == "ok"
        assert len(sleeps) == 2
        assert sleeps == sorted(sleeps)        # non-decreasing backoff

    def test_retry_after_header_wins(self, sleeps):
        statuses = iter([429, 200])

        def handler(request):
            if next(statuses) == 429:
                return httpx.Response(429, text="slow down",
                                      headers={"Retry-After": "7"})
            return httpx.Response(200, json=self.OK)

        client = self.make_client(handler)
        client.chat([{"role": "user", "content": "hi"}])
        assert sleeps == [7.0]

    def test_503_is_retried(self, sleeps):
        statuses = iter([503, 200])

        def handler(request):
            if next(statuses) == 503:
                return httpx.Response(503, text="capacity")
            return httpx.Response(200, json=self.OK)

        client = self.make_client(handler)
        assert client.chat([{"role": "user", "content": "hi"}]) == "ok"
        assert len(sleeps) == 1

    def test_exhaustion_raises_llm_error(self, sleeps):
        def handler(request):
            return httpx.Response(429, text="rate limited")

        client = self.make_client(handler)
        with pytest.raises(LLMError, match="429"):
            client.chat([{"role": "user", "content": "hi"}])
        from core.llm.client import TRANSIENT_MAX_RETRIES
        assert len(sleeps) == TRANSIENT_MAX_RETRIES

    def test_400_fails_immediately_without_sleeping(self, sleeps):
        calls = []

        def handler(request):
            calls.append(1)
            return httpx.Response(400, text="bad request")

        client = self.make_client(handler)
        with pytest.raises(LLMError, match="400"):
            client.chat([{"role": "user", "content": "hi"}])
        assert len(calls) == 1
        assert sleeps == []


class TestUiChromeGoalLint:
    """Session 18: 1,700 steps of menu-named goals ('Close the pause menu',
    'The pause menu is closed') kept the actor's perception collapsed onto a
    menu that was not there — UI chrome leaks exactly like role entities.
    Menus are means, never ends; the loop owns UI state via SCREEN CHECK."""

    def _goal(self, text):
        return {"situation_summary": "s", "next_goal": text}

    @pytest.mark.parametrize("goal", [
        "Close the pause menu",
        "The pause menu is closed",
        "Navigate back to the main menu",
        "Advance the dialogue box",
    ])
    def test_ui_chrome_goals_rejected(self, goal):
        with pytest.raises(ValidationError):
            PlannerResponse.model_validate(self._goal(goal))

    @pytest.mark.parametrize("goal", [
        "The game is saved",
        "A starter Pokémon is in your party",
        "You are standing outside the house",
    ])
    def test_world_state_goals_accepted(self, goal):
        resp = PlannerResponse.model_validate(self._goal(goal))
        assert resp.next_goal == goal
