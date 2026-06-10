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
from .schema import ActionCommand, AgentResponse, fallback_response

__all__ = [
    "ActionCommand",
    "AgentResponse",
    "ChatResult",
    "LLMClient",
    "LLMConfig",
    "LLMConfigError",
    "LLMError",
    "ParseError",
    "PayloadFormat",
    "build_payload",
    "chat_with_retry",
    "extract_first_json_object",
    "fallback_response",
    "parse_agent_response",
    "parse_response",
    "strip_markdown_fences",
]
