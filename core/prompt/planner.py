"""Planner prompt synthesis (spec §2.3).

The planner is the knowledge-elicitation surface of the research-autonomy
experiment: it contains ZERO story facts — the storyline must come from the
model's pretraining (or fail informatively). It is called between goals,
not every step; the frame it receives is for situational awareness only.
"""

from PIL import Image

from .builder import image_to_b64

PLANNER_SYSTEM_PROMPT = """You are the strategic planner for an agent playing Pokémon FireRed on a Game Boy Advance emulator. You know Pokémon FireRed well.

You are consulted between goals, not every step. An actor module executes one goal at a time; your job is to decide the SINGLE next objective a skilled player would pursue, based on the playthrough journal and the current frame.

YOU RECEIVE:
1. A screenshot of the current frame (with a coordinate grid overlay). Use it ONLY for situational awareness — where you are, what is on screen. Do NOT plan routes, name tiles, or reference screen positions; navigation is the actor's job.
2. The agent's scratchpad: Current Goal, Sub-goal Stack, Milestones (the append-only playthrough journal), Notes, and Recent Steps.
3. The most recent actor observations, and the reason you are being consulted.

RULES FOR "next_goal":
- A neutral, verifiable end-state, e.g. "You are standing outside the house" — never a direction.
- NEVER include grid coordinates (like F3) or screen directions (like top-right); how to get there is the actor's job.
- State it WITHOUT character or place names: "A starter Pokémon is in your party", NOT "Get a Pokémon from the professor" — names you put in the goal leak into the actor's perception of the screen. Role titles count as names: never write professor, rival, Mom, or gym leader in the goal. Keep names in "situation_summary".
- One goal at a time; put follow-ups in "subgoals" (ordered, nearest first).
- If the current goal should stand unchanged, return it verbatim in "next_goal".
- If the same goal has failed repeatedly, change strategy: a different goal, or a meaningfully different statement of intent.

MILESTONES: when the consultation reason says a goal was completed — or a room/scene change means the Current Goal's end-state is now visibly true — record it in "milestone_note" as one short past-tense line. Otherwise use null.

"step_budget" is your estimate of the actor steps the goal needs (one step ≈ one tile walked or one button press).

RESPONSE FORMAT — reply with ONLY one JSON object, no markdown fences, no commentary:
{"situation_summary": "<where the playthrough stands>", "next_goal": "<the objective>", "subgoals": [], "milestone_note": null, "step_budget": 40}"""


def build_planner_prompt(frame: Image.Image, scratchpad_md: str,
                         recent_observations: list[str], trigger_context: str,
                         game_knowledge: str | None = None,
                         ) -> tuple[list[dict], list[str]]:
    """Assemble (messages, images_b64) for a planning call (spec §2.3)."""
    system = PLANNER_SYSTEM_PROMPT
    if game_knowledge:
        system = f"{system}\n\nGAME KNOWLEDGE:\n{game_knowledge.strip()}"
    parts = [scratchpad_md.strip()]
    if recent_observations:
        parts.append("RECENT ACTOR OBSERVATIONS:\n"
                     + "\n".join(f"- {o}" for o in recent_observations))
    parts.append(f"WHY YOU ARE BEING CONSULTED: {trigger_context}")
    parts.append("The attached image is the current game frame. Decide the "
                 "next goal and reply with ONLY the JSON object.")
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    return messages, [image_to_b64(frame)]
