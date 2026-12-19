"""
llm/openai_client.py

Async client for any OpenAI-compatible chat API (Groq, OpenAI, OpenRouter,
Together, a hosted vLLM server…). It has the same interface as OllamaClient,
so the agent can run in the cloud where there is no local Ollama.

Select it with LLM_PROVIDER=openai and set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL.
"""
from __future__ import annotations

import json
import re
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

KNOWN_TOOLS = {"file_search", "pdf_read", "web_scrape", "vector_search", "code_exec"}


class LLMError(Exception):
    """An error response from the LLM API, with the provider's own message."""

    def __init__(self, status: int, message: str, code: str | None = None, details: dict | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.details = details or {}


def _error_from_response(response: httpx.Response) -> LLMError:
    try:
        body = response.json()
    except ValueError:
        body = {}
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        message = err.get("message") or response.text[:300]
        code = err.get("code") or err.get("type")
        return LLMError(response.status_code, message, code, err)
    message = err if isinstance(err, str) else (response.text[:300] or f"HTTP {response.status_code}")
    return LLMError(response.status_code, message)


def _is_retryable(exc: BaseException) -> bool:
    """Retry network errors, rate limits and server errors, not bad requests."""
    if isinstance(exc, LLMError):
        return exc.status == 429 or exc.status >= 500
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return isinstance(exc, httpx.TransportError)


def _is_tool_use_failure(exc: LLMError) -> bool:
    """Groq returns 400 'tool_use_failed' when the model writes a malformed tool call."""
    return exc.status == 400 and (
        exc.code == "tool_use_failed" or "failed to call a function" in str(exc).lower()
    )


# Llama models on Groq sometimes write calls as <function=name>{...}</function>
_FUNCTION_TAG_RE = re.compile(r"<function=([A-Za-z_][\w-]*)>?\s*(\{.*?\})\s*</function>", re.DOTALL)


def _tool_calls_from_failed_generation(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for i, (name, raw) in enumerate(_FUNCTION_TAG_RE.findall(text or "")):
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(args, dict) and name in KNOWN_TOOLS and not _arguments_are_schema_leaked(args):
            calls.append(ToolCall(id=f"recovered_{i}", name=name, arguments=args))
    return calls or _extract_tool_calls_from_text(text or "")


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


# Providers retire models (Groq dropped llama-3.3-70b-versatile). When the
# configured model is gone, the client switches to the best chat model the key
# can use, so the app keeps working without a config change.
PREFERRED_MODELS = (
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "moonshotai/kimi-k2-instruct",
    "openai/gpt-oss-20b",
    "llama-3.1-8b-instant",
)
_NON_CHAT_HINTS = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "distil", "compound")

# (base_url, configured model) -> model actually used
_model_overrides: dict[tuple[str, str], str] = {}


def _is_model_missing(exc: LLMError) -> bool:
    code = (exc.code or "").lower()
    return exc.status == 404 or code in {"model_not_found", "model_decommissioned"} or "decommissioned" in str(exc).lower()


def pick_fallback_model(ids: list[str]) -> str | None:
    """Choose the best chat model from a provider's /models list."""
    available = [i for i in ids if i]
    for name in PREFERRED_MODELS:
        if name in available:
            return name
    chat = [i for i in available if not any(h in i.lower() for h in _NON_CHAT_HINTS)]
    if not chat:
        return None

    def size(model_id: str) -> float:
        m = re.findall(r"(\d+(?:\.\d+)?)b\b", model_id.lower())
        return float(m[-1]) if m else 0.0

    return max(chat, key=size)


class OpenAICompatibleClient:
    def __init__(self) -> None:
        self.base_url = cfg.LLM_BASE_URL.rstrip("/")
        self.configured_model = cfg.LLM_MODEL
        self.model = _model_overrides.get((self.base_url, self.configured_model), self.configured_model)
        self.api_key = cfg.LLM_API_KEY
        self.last_error: str | None = None
        self.notice: str | None = None

    async def _list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self.base_url}/models", headers=self._headers())
        if r.status_code >= 400:
            raise _error_from_response(r)
        return [m.get("id") for m in (r.json().get("data") or []) if isinstance(m, dict) and m.get("id")]

    def _use_model(self, model: str) -> None:
        log.warning(f"Model '{self.configured_model}' is not available; using '{model}' instead")
        _model_overrides[(self.base_url, self.configured_model)] = model
        self.model = model
        self.notice = (
            f"'{self.configured_model}' is no longer offered by the provider, so '{model}' is used. "
            f"Set LLM_MODEL={model} to make this permanent."
        )

    async def _switch_to_available_model(self) -> bool:
        """After a 'model not found' error, move to a model the key can use."""
        try:
            ids = await self._list_models()
        except Exception as exc:
            log.error(f"Could not list models: {exc}")
            return False
        choice = pick_fallback_model(ids)
        if not choice or choice == self.model:
            return False
        self._use_model(choice)
        return True

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    )
    async def _post(self, payload: dict[str, Any]) -> dict:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        if response.status_code >= 400:
            log.error(f"LLM API error {response.status_code}: {response.text[:500]}")
            raise _error_from_response(response)
        return response.json()

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMError(401, "LLM_API_KEY is not set on the server.")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "temperature": temperature,
            # Reasoning models (gpt-oss) count their thinking against this limit.
            "max_tokens": 4096,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        log.debug(f"Sending {len(messages)} messages to {self.base_url} ({self.model})")

        try:
            try:
                data = await self._post(payload)
            except LLMError as exc:
                if not (_is_model_missing(exc) and await self._switch_to_available_model()):
                    raise
                payload["model"] = self.model
                data = await self._post(payload)
        except LLMError as exc:
            if not (tools and _is_tool_use_failure(exc)):
                raise
            # The model tried to call a tool but wrote it badly. Use the call if
            # it can be parsed; otherwise ask again without tools (small talk
            # like "hi" needs none).
            recovered = _tool_calls_from_failed_generation(str(exc.details.get("failed_generation", "")))
            if recovered:
                log.warning(f"Recovered {len(recovered)} tool call(s) from a failed generation")
                return LLMResponse(content="", tool_calls=recovered, finish_reason="tool_calls")
            log.warning("Malformed tool call from the model; retrying without tools")
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
            data = await self._post(payload)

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
        """
        Return True if the API key works and a usable model is offered.
        If the configured model is gone, switch to the best available one.
        On failure the reason is kept in self.last_error.
        """
        self.last_error = None
        if not self.api_key:
            self.last_error = "LLM_API_KEY is not set on the server."
            return False
        try:
            ids = await self._list_models()
        except LLMError as exc:
            self.last_error = f"The LLM API refused the key (HTTP {exc.status}): {exc}"
            return False
        except Exception as exc:
            self.last_error = f"Could not reach {self.base_url}: {exc}"
            log.error(f"LLM API health check failed: {exc}")
            return False

        if not ids or self.model in ids:
            if self.model != self.configured_model:
                self.notice = (
                    f"'{self.configured_model}' is no longer offered by the provider, so '{self.model}' is used. "
                    f"Set LLM_MODEL={self.model} to make this permanent."
                )
            return True
        if self.configured_model in ids:
            # The configured model is back; stop using the fallback.
            _model_overrides.pop((self.base_url, self.configured_model), None)
            self.model = self.configured_model
            return True
        choice = pick_fallback_model(ids)
        if choice:
            self._use_model(choice)
            return True
        self.last_error = f"Model '{self.model}' is not available and no chat model was found for this key."
        return False
