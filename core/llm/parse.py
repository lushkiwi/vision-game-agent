"""Parse pipeline and corrective retry loop (ARCHITECTURE.md §4.3–§4.4).

Pipeline, each stage a named, independently testable function:

    raw model text
      → strip_markdown_fences()        # remove ```json … ``` wrappers
      → undouble_encoded_json()        # peel a double-encoded reply (the whole
                                       # object arriving as ONE JSON string)
      → extract_first_json_object()    # balanced-brace scan, tolerates prose
      → json.loads()
      → model_cls.model_validate()     # types, enums, repeat bounds (defaults to AgentResponse)

Failures at any stage raise ParseError carrying the exact error text, which
the retry loop feeds back to the model as a corrective user turn — quoting
the precise validation error is what makes a 12B model converge; a generic
"try again" does not.
"""

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from pydantic import BaseModel, ValidationError

from .schema import AgentResponse, fallback_response

MAX_ATTEMPTS = 3

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*\n?(.*?)```", re.DOTALL)
_FENCE_MARKER_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*\n?")

_CORRECTIVE_TEMPLATE = (
    "Your previous reply failed validation: {error}. "
    "Respond with ONLY a valid JSON object matching this schema — "
    "no markdown, no commentary: {schema}"
)


@lru_cache(maxsize=8)
def _schema_json(model_cls: type[BaseModel]) -> str:
    return json.dumps(model_cls.model_json_schema())


class ParseError(ValueError):
    """Model output could not be parsed or validated against the target schema."""


def strip_markdown_fences(text: str) -> str:
    """Return the content of the first ``` fence, or text with any unpaired
    fence markers removed (a truncated reply can cut off the closing fence)."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1)
    return _FENCE_MARKER_RE.sub("", text)


def undouble_encoded_json(text: str) -> str | None:
    """Peel the outer layer of a double-encoded reply — the whole object
    arriving as ONE JSON string ("{\\"observation\\": …}"). The escaped quotes
    invert the balanced-brace scanner's string tracking, so this runs before
    extraction. Returns None when text is not a bare JSON string."""
    stripped = text.strip()
    if not stripped.startswith('"'):
        return None
    try:
        inner = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return inner if isinstance(inner, str) else None


def extract_first_json_object(text: str) -> str:
    """Balanced-brace scan for the first JSON object; tolerates prose
    before/after and braces inside string literals."""
    start = text.find("{")
    if start == -1:
        raise ParseError("no JSON object found in model output")
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ParseError("JSON object is truncated (braces never balance)")


def parse_response(raw: str, model_cls: type[BaseModel] = AgentResponse) -> BaseModel:
    """Run the full §4.3 pipeline on raw model text, against any schema."""
    text = strip_markdown_fences(raw)
    text = undouble_encoded_json(text) or text
    candidate = extract_first_json_object(text)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON: {exc}") from exc
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        raise ParseError(str(exc)) from exc


def parse_agent_response(raw: str) -> AgentResponse:
    """§4.3 pipeline bound to the actor's AgentResponse schema."""
    return parse_response(raw, AgentResponse)


@dataclass
class ChatResult:
    """One model exchange, with the bookkeeping the §4.5 flight recorder logs."""

    response: BaseModel
    raw_response: str                          # last raw reply received
    retries: int                               # 0 = clean first attempt
    validation_errors: list[str] = field(default_factory=list)


def chat_with_retry(client, messages, *, images_b64=None,
                    max_attempts: int = MAX_ATTEMPTS,
                    model_cls: type[BaseModel] = AgentResponse,
                    fallback=fallback_response) -> ChatResult:
    """§4.4 corrective retry loop around any object with a .chat() method.

    On each failure the failed reply and a user turn quoting the exact
    validation error are appended before re-asking. After max_attempts the
    safe WAIT fallback is returned (never raises ParseError). The caller's
    messages list is never mutated.
    """
    convo = list(messages)
    validation_errors: list[str] = []
    raw = ""
    for attempt in range(1, max_attempts + 1):
        raw = client.chat(convo, images_b64=images_b64)
        try:
            response = parse_response(raw, model_cls)
        except ParseError as exc:
            validation_errors.append(f"attempt {attempt}: {exc}")
            convo.append({"role": "assistant", "content": raw})
            convo.append({
                "role": "user",
                "content": _CORRECTIVE_TEMPLATE.format(
                    error=exc, schema=_schema_json(model_cls)
                ),
            })
            continue
        return ChatResult(response, raw, attempt - 1, validation_errors)
    return ChatResult(fallback(), raw, max_attempts, validation_errors)
