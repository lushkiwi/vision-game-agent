"""LLM layer: OpenAI-compatible client, response schema, parse + retry (§4)."""

from .client import (
    LLMClient,
    LLMConfig,
    LLMConfigError,
    LLMError,
    PayloadFormat,
    build_payload,
)
from .parse import (
    ChatResult,
    ParseError,
    chat_with_retry,
    extract_first_json_object,
    parse_agent_response,
    parse_response,
    strip_markdown_fences,
)
from .schema import (
    ActionCommand,
    AgentResponse,
    GoalStatus,
    PlannerResponse,
    fallback_response,
    planner_fallback,
)

__all__ = [
    "ActionCommand",
    "AgentResponse",
    "ChatResult",
    "GoalStatus",
    "LLMClient",
    "LLMConfig",
    "LLMConfigError",
    "LLMError",
    "ParseError",
    "PayloadFormat",
    "PlannerResponse",
    "build_payload",
    "chat_with_retry",
    "extract_first_json_object",
    "fallback_response",
    "parse_agent_response",
    "parse_response",
    "planner_fallback",
    "strip_markdown_fences",
]
