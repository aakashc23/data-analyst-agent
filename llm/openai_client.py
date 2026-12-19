"""
llm/openai_client.py

Async client for any OpenAI-compatible chat API (Groq, OpenAI, OpenRouter,
Together, a hosted vLLM server…). It has the same interface as OllamaClient,
so the agent can run in the cloud where there is no local Ollama.

Select it with LLM_PROVIDER=openai and set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL.
"""
from __future__ import annotations

import json
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from config import cfg
from llm.ollama_client import (
    LLMResponse,
    ToolCall,
    _arguments_are_schema_leaked,
    _extract_tool_calls_from_text,
)
from utils.logger import get_logger

log = get_logger(__name__)


def _is_retryable(exc: BaseException) -> bool:
    """Retry network errors, rate limits and server errors, not bad requests."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """
    Convert the agent's stored messages (Ollama style) to the OpenAI format.

    - tool_call arguments become JSON strings
    - tool results whose assistant tool_call was trimmed out of short-term
      memory are dropped, because OpenAI-style APIs reject orphan tool messages
    """
    out: list[dict] = []
    open_call_ids: set[str] = set()

    for msg in messages:
        role = msg.get("role")

        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", {})
                calls.append(
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
                open_call_ids.add(tc["id"])
            out.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
            continue

        if role == "tool":
            call_id = msg.get("tool_call_id")
            if call_id not in open_call_ids:
                continue
            out.append({"role": "tool", "tool_call_id": call_id, "content": msg.get("content", "")})
            continue

        out.append({"role": role, "content": msg.get("content") or ""})

    return out


class OpenAICompatibleClient:
    def __init__(self) -> None:
        self.base_url = cfg.LLM_BASE_URL.rstrip("/")
        self.model = cfg.LLM_MODEL
        self.api_key = cfg.LLM_API_KEY

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
            "max_tokens": 1024,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        log.debug(f"Sending {len(messages)} messages to {self.base_url} ({self.model})")

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
            if response.status_code >= 400:
                log.error(f"LLM API error {response.status_code}: {response.text[:500]}")
            response.raise_for_status()
            data = response.json()

        choice = (data.get("choices") or [{}])[0]
        message: dict = choice.get("message", {})
        content: str = message.get("content") or ""

        tool_calls: list[ToolCall] = []
        for i, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict) or _arguments_are_schema_leaked(args):
                log.warning(f"Dropping malformed tool call '{fn.get('name')}'")
                continue
            tool_calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))

        if not tool_calls and content:
            tool_calls = _extract_tool_calls_from_text(content)

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason") or "stop",
            raw=data,
        )

    async def health_check(self) -> bool:
        """Return True if the API key works and the endpoint answers."""
        if not self.api_key:
            log.error("LLM_API_KEY is not set")
            return False
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(f"{self.base_url}/models", headers=self._headers())
                r.raise_for_status()
                return True
        except Exception as exc:
            log.error(f"LLM API health check failed: {exc}")
            return False
