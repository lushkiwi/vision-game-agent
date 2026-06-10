"""Unit tests for the prompt synthesis engine (core/prompt/) — §1 prompt assembly.

The builder packages the annotated frame (as a bare base64 PNG string — the
client's payload_format knob owns wire shaping), the scratchpad markdown,
and a system message demanding JSON matching the §4.2 schema.
"""

import base64
from io import BytesIO

from PIL import Image

from core.input.base import AgentAction
from core.prompt import PLANNER_SYSTEM_PROMPT, SYSTEM_PROMPT, build_planner_prompt, build_prompt, image_to_b64


def make_frame(size=(720, 480)):
    return Image.new("RGB", size, (10, 200, 60))


class TestImageToB64:
    def test_encodes_png(self):
        b64 = image_to_b64(make_frame())
        decoded = base64.b64decode(b64)
        assert decoded[:4] == b"\x89PNG"

    def test_no_data_url_prefix(self):
        # bare base64 — the data: prefix is added by the client only for
        # image_url_b64 backends; oMLX raw_b64 wants the naked string
        assert not image_to_b64(make_frame()).startswith("data:")

    def test_roundtrips_pixels(self):
        frame = make_frame((48, 32))
        decoded = Image.open(BytesIO(base64.b64decode(image_to_b64(frame))))
        assert decoded.size == (48, 32)


class TestSystemPrompt:
    def test_every_action_documented(self):
        for action in AgentAction:
            assert action.value in SYSTEM_PROMPT

    def test_schema_fields_present(self):
        for field in ("observation", "reasoning", "scratchpad_update", "actions"):
            assert field in SYSTEM_PROMPT

    def test_grid_semantics_present(self):
        assert "A1" in SYSTEM_PROMPT
        assert "O10" in SYSTEM_PROMPT

    def test_demands_json_only(self):
        assert "JSON" in SYSTEM_PROMPT

    def test_stale_coordinate_rule(self):
        # anti-parroting: the view scrolls, so coordinates must be re-derived
        # from the current frame, never echoed from history
        assert "stale" in SYSTEM_PROMPT.lower()

    def test_example_does_not_mention_stairs(self):
        # session 1 showed the model parroting the example's stairs
        # coordinates; the example must not look like the opening bedroom
        assert "stairs" not in SYSTEM_PROMPT.split("Example:")[1].lower()

    def test_post_dialogue_rule_present(self):
        # session 5: pressing A right after a box closes re-examines the
        # sign you are facing, looping forever — the prompt must forbid it
        assert "re-open" in SYSTEM_PROMPT.lower()

    def test_navigation_procedure_present(self):
        # sessions 1-4: the model never converted target-cell vs player-cell
        # into a direction; the procedure makes that arithmetic mandatory
        assert "NAVIGATION PROCEDURE" in SYSTEM_PROMPT
        assert "column" in SYSTEM_PROMPT.lower()
        assert "row" in SYSTEM_PROMPT.lower()

    def test_goal_status_documented(self):
        # spec §2.2: complete only with visible evidence; stuck ≠ one blocked step
        assert '"goal_status"' in SYSTEM_PROMPT
        assert '"complete"' in SYSTEM_PROMPT
        assert '"stuck"' in SYSTEM_PROMPT
        assert "evidence" in SYSTEM_PROMPT.lower()

    def test_response_format_includes_goal_status(self):
        format_part = SYSTEM_PROMPT.split("RESPONSE FORMAT")[1]
        assert "goal_status" in format_part

    def test_actor_cannot_rewrite_goal_sections(self):
        # spec §3: only Notes is actor-writable; goal state flows via goal_status
        section = SYSTEM_PROMPT.split("SCRATCHPAD UPDATES")[1].split("RESPONSE FORMAT")[0]
        assert '"## Current Goal"' not in section
        assert '"## Sub-goal Stack"' not in section
        assert '"## Notes"' in section

    def test_observation_discipline_present(self):
        # session 7: goal entities (Professor Oak) leaked into perception —
        # the actor narrated a lab + starter menu while standing in the bedroom
        assert "OBSERVATION DISCIPLINE" in SYSTEM_PROMPT
        assert "FORBIDDEN" in SYSTEM_PROMPT
        assert "SCREEN CHECK" in SYSTEM_PROMPT

    def test_observation_forbids_goal_entities(self):
        section = SYSTEM_PROMPT.split("OBSERVATION DISCIPLINE")[1].split("NAVIGATION")[0]
        assert "goal" in section.lower()
        assert "visibly" in section.lower() or "visible" in section.lower()


class TestBuildPrompt:
    def test_message_roles_and_system_content(self):
        messages, _ = build_prompt(make_frame(), "## Current Goal\nexplore")
        assert [m["role"] for m in messages] == ["system", "user"]
        assert messages[0]["content"] == SYSTEM_PROMPT

    def test_scratchpad_injected_verbatim(self):
        scratchpad_md = "## Current Goal\nFind the stairs at K3"
        messages, _ = build_prompt(make_frame(), scratchpad_md)
        assert scratchpad_md in messages[1]["content"]

    def test_user_content_is_plain_string(self):
        # wire shaping (content parts vs raw images field) is the client's
        # job — the builder must hand over plain text turns
        messages, _ = build_prompt(make_frame(), "pad")
        assert isinstance(messages[1]["content"], str)

    def test_single_frame_attached(self):
        frame = make_frame()
        _, images = build_prompt(frame, "pad")
        assert images == [image_to_b64(frame)]

    def test_feedback_included_when_given(self):
        messages, _ = build_prompt(
            make_frame(), "pad", feedback="you did NOT move; pick another direction"
        )
        content = messages[1]["content"]
        assert "MOVEMENT FEEDBACK" in content
        assert "you did NOT move; pick another direction" in content

    def test_no_feedback_section_by_default(self):
        messages, _ = build_prompt(make_frame(), "pad")
        assert "MOVEMENT FEEDBACK" not in messages[1]["content"]

    def test_game_knowledge_appended_to_system_message(self):
        messages, _ = build_prompt(
            make_frame(), "pad", game_knowledge="Stairs warp when stepped on."
        )
        system = messages[0]["content"]
        assert system.startswith(SYSTEM_PROMPT)
        assert "GAME KNOWLEDGE" in system
        assert "Stairs warp when stepped on." in system

    def test_no_game_knowledge_by_default(self):
        messages, _ = build_prompt(make_frame(), "pad")
        assert messages[0]["content"] == SYSTEM_PROMPT

    def test_map_memory_block_in_user_message(self):
        rendered = "   ABCDEFGHIJKLMNO\n 1 ???????????????"
        messages, _ = build_prompt(
            make_frame(), "# Agent Scratchpad", map_memory=rendered)
        user = messages[1]["content"]
        assert "MAP MEMORY" in user
        assert rendered in user
        assert user.index("Scratchpad") < user.index("MAP MEMORY")

    def test_no_map_memory_block_by_default(self):
        messages, _ = build_prompt(make_frame(), "# Agent Scratchpad")
        assert "MAP MEMORY" not in messages[1]["content"]

    def test_system_prompt_explains_map_memory(self):
        assert "MAP MEMORY" in SYSTEM_PROMPT


class TestPlannerPrompt:
    def test_message_shape(self):
        messages, images = build_planner_prompt(
            make_frame(), "## Milestones\n(empty)", [], "A new session is starting.")
        assert [m["role"] for m in messages] == ["system", "user"]
        assert len(images) == 1

    def test_scratchpad_and_trigger_injected(self):
        messages, _ = build_planner_prompt(
            make_frame(), "## Milestones\n- step 8: left the bedroom",
            [], "The actor reports the Current Goal is COMPLETE.")
        user = messages[1]["content"]
        assert "step 8: left the bedroom" in user
        assert "COMPLETE" in user

    def test_recent_observations_listed(self):
        messages, _ = build_planner_prompt(
            make_frame(), "pad", ["I am downstairs", "Mom is in front of me"], "t")
        user = messages[1]["content"]
        assert "- I am downstairs" in user
        assert "- Mom is in front of me" in user

    def test_frame_rule_awareness_not_routing(self):
        # spec §2.3: planner sees pixels for situational awareness only
        assert "awareness" in PLANNER_SYSTEM_PROMPT.lower()
        assert "routing" in PLANNER_SYSTEM_PROMPT.lower() \
            or "routes" in PLANNER_SYSTEM_PROMPT.lower()

    def test_neutral_phrasing_rules_present(self):
        assert "grid coordinates" in PLANNER_SYSTEM_PROMPT.lower()
        assert "top-right" in PLANNER_SYSTEM_PROMPT.lower()

    def test_no_story_spoilers(self):
        # spec §2.3: zero story facts — pretraining supplies the storyline
        for spoiler in ("Oak", "Pallet", "Viridian", "bedroom", "Champion"):
            assert spoiler.lower() not in PLANNER_SYSTEM_PROMPT.lower()

    def test_schema_fields_documented(self):
        for field in ("situation_summary", "next_goal", "subgoals",
                      "milestone_note", "step_budget"):
            assert field in PLANNER_SYSTEM_PROMPT

    def test_game_knowledge_appended(self):
        messages, _ = build_planner_prompt(
            make_frame(), "pad", [], "t", game_knowledge="Warps trigger on step.")
        assert "GAME KNOWLEDGE" in messages[0]["content"]
        assert "Warps trigger on step." in messages[0]["content"]

    def test_entity_light_goal_rule(self):
        # session 7: a goal naming "Professor Oak" made the actor hallucinate
        # Oak's lab — names leak from goal text into the actor's perception
        rules = PLANNER_SYSTEM_PROMPT.split('RULES FOR "next_goal"')[1].split("MILESTONES")[0]
        assert "character or place names" in rules
        assert "situation_summary" in rules
        assert "starter Pokémon is in your party" in rules
