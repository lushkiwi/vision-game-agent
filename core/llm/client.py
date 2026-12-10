"""Thin OpenAI-compatible chat-completions client (ARCHITECTURE.md §4.1).

One client serves every target host — oMLX / MLX-VLM and Ollama on the Mac,
LM Studio / llama.cpp server on the PC, vLLM in the cloud. Subtle per-host
differences in image payload shape live behind the `payload_format` knob;
agent.py and prompt assembly never touch wire formats.

Config comes from LLM_API_URL / LLM_API_KEY / LLM_MODEL_NAME / PAYLOAD_FORMAT,
real environment variables winning over the project .env file (same
precedence as the AGENT_* settings loader).
"""

import os
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import httpx

from config.settings import _read_env_file

DEFAULT_API_URL = "http://localhost:8000/v1"
DEFAULT_TIMEOUT_S = 120.0   # local 12B vision inference is slow; httpx's 5s default would cut it off

# Transient statuses a hosted backend emits under load (Ollama cloud free
# tier rate-limits an agent loop within minutes). 500 stays fatal: from a
# local server it is deterministic and retrying would just triple the pain.
TRANSIENT_STATUSES = frozenset({429, 502, 503})
TRANSIENT_MAX_RETRIES = 4
TRANSIENT_BACKOFF_S = (2.0, 4.0, 8.0, 16.0)   # used when no Retry-After header


class LLMError(RuntimeError):
    """Base class for all LLM client failures."""


class LLMConfigError(LLMError):
    """The LLM_* environment configuration is missing or invalid."""


class PayloadFormat(StrEnum):
    # data-URL content part: llama.cpp, LM Studio, vLLM, Ollama (OpenAI route)
    IMAGE_URL_B64 = "image_url_b64"
    # raw base64 in a top-level `images: [...]` field: MLX-VLM-style servers
    RAW_B64 = "raw_b64"


@dataclass(frozen=True)
class LLMConfig:
    api_url: str = DEFAULT_API_URL
    api_key: str = ""
    model: str = ""
    payload_format: PayloadFormat = PayloadFormat.IMAGE_URL_B64
    timeout_s: float = DEFAULT_TIMEOUT_S
    # pinned sampling — recorded in the session header so runs are comparable
    temperature: float = 0.7
    max_tokens: int = 1024

    @classmethod
    def from_env(cls, env_file: str | Path = ".env") -> "LLMConfig":
        file_values = _read_env_file(Path(env_file))

        def get(key: str, default: str = "") -> str:
            return os.environ.get(key, file_values.get(key, default))

        model = get("LLM_MODEL_NAME")
        if not model:
            raise LLMConfigError(
                "LLM_MODEL_NAME is not set (export it or add it to .env)"
            )
        raw_format = get("PAYLOAD_FORMAT", PayloadFormat.IMAGE_URL_B64)
        try:
            payload_format = PayloadFormat(raw_format)
        except ValueError:
            raise LLMConfigError(
                f"unknown PAYLOAD_FORMAT {raw_format!r} "
                f"(valid: {', '.join(PayloadFormat)})"
            ) from None
        return cls(
            api_url=get("LLM_API_URL", DEFAULT_API_URL).rstrip("/"),
            api_key=get("LLM_API_KEY"),
            model=model,
            payload_format=payload_format,
            timeout_s=float(get("LLM_TIMEOUT_S", str(DEFAULT_TIMEOUT_S))),
            temperature=float(get("LLM_TEMPERATURE", "0.7")),
            max_tokens=int(get("LLM_MAX_TOKENS", "1024")),
        )


def build_payload(model: str, messages: list[dict], images_b64: list[str] | None,
                  payload_format: PayloadFormat | str) -> dict:
    """Shape one chat-completions request body for the configured backend."""
    try:
        payload_format = PayloadFormat(payload_format)
    except ValueError:
        raise LLMConfigError(
            f"unknown payload_format {payload_format!r} "
            f"(valid: {', '.join(PayloadFormat)})"
        ) from None

    if not images_b64:
        return {"model": model, "messages": list(messages)}

    if payload_format is PayloadFormat.RAW_B64:
        return {"model": model, "messages": list(messages), "images": list(images_b64)}

    # IMAGE_URL_B64: attach frames as content parts on the last user turn
    shaped = [dict(m) for m in messages]
    for message in reversed(shaped):
        if message["role"] == "user":
            message["content"] = [
                {"type": "text", "text": message["content"]},
                *(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                    for b64 in images_b64
                ),
            ]
            break
    else:
        raise LLMError("images supplied but no user message to attach them to")
    return {"model": model, "messages": shaped}


class LLMClient:
    """Synchronous chat client; returns the raw assistant text, parsing is §4.3's job."""

    def __init__(self, config: LLMConfig, transport: httpx.BaseTransport | None = None):
        self.config = config
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        self._http = httpx.Client(
            base_url=config.api_url,
            timeout=config.timeout_s,
            headers=headers,
            transport=transport,
        )

    def chat(self, messages: list[dict], images_b64: list[str] | None = None,
             **gen_kwargs) -> str:
        """POST one chat-completions request; gen_kwargs (temperature, max_tokens,
        Ollama `format`, vLLM `guided_json`, …) pass straight through."""
        payload = build_payload(
            self.config.model, messages, images_b64, self.config.payload_format
        )
        payload.update(gen_kwargs)
        payload.setdefault("temperature", self.config.temperature)
        payload.setdefault("max_tokens", self.config.max_tokens)
        for attempt in range(TRANSIENT_MAX_RETRIES + 1):
            try:
                response = self._http.post("/chat/completions", json=payload)
            except httpx.HTTPError as exc:
                raise LLMError(f"LLM request failed: {exc}") from exc
            if (response.status_code in TRANSIENT_STATUSES
                    and attempt < TRANSIENT_MAX_RETRIES):
                retry_after = response.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after
                           else TRANSIENT_BACKOFF_S[attempt])
                continue
            break
        if response.status_code != 200:
            raise LLMError(
                f"LLM server returned {response.status_code}: {response.text[:500]}"
            )
        try:
            return response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError(
                f"unexpected completion shape: {response.text[:500]}"
            ) from exc

    def close(self) -> None:
        self._http.close()
