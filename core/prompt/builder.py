"""Prompt synthesis engine (ARCHITECTURE.md §1 prompt assembly, §4.2).

Packages what the model needs each turn: the annotated frame as a bare
base64 PNG string (wire shaping — raw_b64 for oMLX vs image_url content
parts — belongs to the client's payload_format knob, never here), the
scratchpad markdown verbatim, and a system message that pins the action
vocabulary to the AgentAction enum and demands a JSON-only reply matching
the §4.2 schema.
"""

import base64
import io

from PIL import Image

from core.capture.base import GRID_COLS, GRID_ROWS
from core.input.base import AgentAction
from core.llm.schema import REPEAT_MAX, REPEAT_MIN

_DIRECTION = {"UP": "up", "DOWN": "down", "LEFT": "left", "RIGHT": "right"}


def _action_vocabulary() -> str:
    """Render one doc line per AgentAction so the vocabulary can never
    drift from the enum the schema validates against."""
    lines = []
    for action in AgentAction:
        prefix, _, suffix = action.name.partition("_")
        if prefix == "PRESS":
            doc = f"tap the {suffix} button"
            if suffix == "A":
                doc += " (confirm / interact / advance dialogue)"
            elif suffix == "B":
                doc += " (cancel / back out)"
            elif suffix == "START":
                doc += " (open or close the pause menu)"
        elif prefix == "MOVE":
            doc = f"walk exactly one tile {_DIRECTION[suffix]}"
        elif prefix == "FACE":
            doc = f"turn in place to face {_DIRECTION[suffix]} WITHOUT stepping"
        else:  # WAIT
            doc = "do nothing this turn (waiting out an animation, or unsure)"
        lines.append(f"- {action.value}: {doc}")
    return "\n".join(lines)


SYSTEM_PROMPT = f"""You are an expert Pokémon FireRed player controlling the game through a Game Boy Advance emulator.

EACH TURN YOU RECEIVE:
1. A screenshot of the current frame, overlaid with a {GRID_COLS}x{GRID_ROWS} coordinate grid labeled A1 (top-left) to O{GRID_ROWS} (bottom-right). One cell = one walkable tile. The player is always at the screen center, around H5/H6. Grid coordinates are RELATIVE to the screen: a door at J3 is 2 tiles right and 2-3 tiles up from you. The view scrolls with you, so coordinates change after every step.
2. Your persistent scratchpad: current goal, sub-goal stack, notes, and your recent steps. Use it — it is your only memory between turns.

AVAILABLE ACTIONS (the ONLY valid values for "action"):
{_action_vocabulary()}

OBSERVATION DISCIPLINE — write "observation" from the IMAGE ALONE, before deciding anything:
1. Describe ONLY what is literally visible: the room/terrain type, 2-4 concrete objects WITH their grid cells, and any open dialogue or menu.
2. NEVER name a character or place you cannot visually identify in THIS frame. If unsure, write "an NPC" or "this room" — never guess an identity from your goal or memory.
3. Your Current Goal describes where you are GOING, not where you ARE. Goal people and places are FORBIDDEN in "observation" unless they are visibly on screen right now.
4. A SCREEN CHECK line is ground truth in BOTH directions; your reading of the image is not. If it says no menu or dialogue is open, you MUST NOT describe one. If it says a menu IS open, work the menu — do not describe the world behind it.

NAVIGATION PROCEDURE (run it EVERY time you plan movement):
1. Find your target (stairs, door, NPC, item) in THIS frame and name its grid cell.
2. You are at H5/H6. Compare mechanically, letter by letter and number by number:
   - target column letter BEFORE H in A-O → MOVE_LEFT (one per letter of distance)
   - target column letter AFTER H → MOVE_RIGHT
   - target row number LESS than 5 → MOVE_UP; GREATER than 6 → MOVE_DOWN
3. Write the comparison into "reasoning", e.g. "stairs at F3: F < H → LEFT x2; 3 < 5 → UP x2".
Never choose a direction that contradicts this comparison — descriptions like "the stairs are in the top-right of the room" refer to the ROOM, not to where the target sits relative to YOU right now.

TACTICS:
- In dialogue or menus, use PRESS_A / PRESS_B; never walk while a text box is open.
- The moment a dialogue box CLOSES, do NOT press A again: if you are facing a sign, poster, or bookshelf, another A re-opens the same text in an endless loop. After closing a dialogue, MOVE away or turn first.
- To interact with an object or person, FACE it first (if not already facing), then PRESS_A.
- The view scrolls with every step, so grid coordinates from earlier turns are STALE. Re-derive every coordinate from THIS frame only — never repeat a coordinate from your scratchpad or past observations without confirming it in the current image.
- Walls, furniture, and NPCs block movement. If your Recent Steps show the same action repeating, you are blocked or misreading the scene: choose a DIFFERENT direction.
- When the directions toward your target keep failing, systematically try the remaining directions — including ones that feel AWAY from the target. Stair and door entries often require a sidestep or an approach from the far side.
- A MOVEMENT FEEDBACK line may report how much of the screen changed after your last actions: roughly 15%+ per tile means you walked; under 2% means you did NOT move (blocked, or you only turned in place). Treat "did NOT move" as proof that direction is impassable from here.
- A MAP MEMORY grid may show this room's tiles you have already walked (.) and blocked tiles (#) — walls you bumped into, plus out-of-bounds black void. Never move toward an adjacent # tile; prefer unexplored (?) directions when searching.

GOAL STATUS — set "goal_status" every turn:
- "in_progress": still working on the Current Goal (the default).
- "complete": the Current Goal is achieved. ONLY claim this when your "observation" describes visible evidence in THIS frame — never from memory or assumption.
- "stuck": the Current Goal seems unreachable as stated (every direction exhausted, or the situation no longer matches it). A single blocked step is NOT stuck.

SCRATCHPAD UPDATES via "scratchpad_update":
- null = no change.
- A plain sentence is appended to your Notes.
- Include the markdown header "## Notes" to rewrite that whole section.
- The Current Goal, Sub-goal Stack, and Milestones sections are managed for you and cannot be edited here — report goal progress through "goal_status" instead.

RESPONSE FORMAT — reply with ONLY one JSON object, no markdown fences, no commentary:
{{"observation": "<what you see in the frame>", "reasoning": "<why these actions>", "scratchpad_update": null, "goal_status": "in_progress", "actions": [{{"action": "<ACTION>", "repeat": <{REPEAT_MIN}-{REPEAT_MAX}>}}]}}

Example:
{{"observation": "Small house interior; an NPC stands directly left of me at G6.", "reasoning": "Face the NPC, then talk to them.", "scratchpad_update": null, "goal_status": "in_progress", "actions": [{{"action": "FACE_LEFT", "repeat": 1}}, {{"action": "PRESS_A", "repeat": 1}}]}}"""


_FINAL_INSTRUCTION = (
    "The attached image is the current game frame. Decide your next "
    "action(s) and reply with ONLY the JSON object."
)


def image_to_b64(image: Image.Image) -> str:
    """Encode a frame as a bare base64 PNG string (no data: URL prefix)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_prompt(frame: Image.Image, scratchpad_md: str,
                 feedback: str | None = None,
                 game_knowledge: str | None = None,
                 screen_check: str | None = None,
                 map_memory: str | None = None) -> tuple[list[dict], list[str]]:
    """Assemble (messages, images_b64) ready for chat_with_retry (§4.4).

    feedback is the agent's proprioception line — what the pixel diff said
    about the previous actions — injected between scratchpad and instruction
    under the "MOVEMENT FEEDBACK:" header.
    screen_check is an optional perception-anchoring assertion (e.g.
    SCREEN CHECK: no dialogue box and no menu is open) rendered WITHOUT the
    MOVEMENT FEEDBACK header so it can appear even on the first step.
    game_knowledge is game-specific world/mechanics text (shipped as
    config/game_knowledge.md — content, not code) appended to the system
    message as a GAME KNOWLEDGE section.
    map_memory is the WorldTracker's screen-aligned render of this room's
    discovered tiles (None = tier 0 / disabled).
    """
    system = SYSTEM_PROMPT
    if game_knowledge:
        system = f"{system}\n\nGAME KNOWLEDGE:\n{game_knowledge.strip()}"
    parts = [scratchpad_md.strip()]
    if map_memory:
        parts.append(
            "MAP MEMORY — this room's tiles, aligned to the screen grid "
            "(P = you at H5, o = an object/person you ALREADY examined — "
            "pressing A there repeats the same text, # = blocked: a wall "
            "you bumped into or out-of-bounds void, . = a tile you have "
            "walked, ? = never visited — unknown, NOT necessarily "
            "blocked):\n" + map_memory
        )
    if feedback:
        parts.append(f"MOVEMENT FEEDBACK: {feedback}")
    if screen_check:
        parts.append(screen_check)
    parts.append(_FINAL_INSTRUCTION)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    return messages, [image_to_b64(frame)]
