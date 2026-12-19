"""
tests/test_cloud_and_api.py

Tests for the OpenAI-compatible LLM client, the provider switch, the web UI
route and the access-key protection. None of them need a running LLM.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


def run(coro):
    """Run a coroutine on a private loop, leaving the global event loop untouched."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ── Message conversion ────────────────────────────────────────────────────────

class TestToOpenAIMessages:
    def test_arguments_become_json_strings(self):
        from llm.openai_client import to_openai_messages

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "code_exec", "arguments": {"code": "print(1)"}}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "1"},
        ]
        out = to_openai_messages(msgs)
        assert out[2]["tool_calls"][0]["function"]["arguments"] == json.dumps({"code": "print(1)"})
        assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "1"}

    def test_orphan_tool_results_are_dropped(self):
        from llm.openai_client import to_openai_messages

        msgs = [
            {"role": "tool", "tool_call_id": "gone", "content": "old result"},
            {"role": "user", "content": "next question"},
        ]
        out = to_openai_messages(msgs)
        assert out == [{"role": "user", "content": "next question"}]


# ── OpenAI-compatible client against a fake API ───────────────────────────────

def _fake_api(handler):
    """Patch httpx.AsyncClient so requests go to *handler* instead of the network."""
    real = httpx.AsyncClient

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    return factory


class TestOpenAICompatibleClient:
    def test_parses_tool_calls(self, monkeypatch):
        from llm import openai_client

        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["auth"] = request.headers.get("authorization")
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [{
                            "id": "call_9", "type": "function",
                            "function": {"name": "code_exec", "arguments": "{\"code\": \"print(2+2)\"}"},
                        }],
                    },
                }]
            })

        monkeypatch.setattr(openai_client.httpx, "AsyncClient", _fake_api(handler))
        client = openai_client.OpenAICompatibleClient()
        client.api_key = "test-key"
        resp = run(client.chat([{"role": "user", "content": "add"}], tools=[{"type": "function"}]))

        assert seen["auth"] == "Bearer test-key"
        assert seen["body"]["tool_choice"] == "auto"
        assert resp.tool_calls[0].name == "code_exec"
        assert resp.tool_calls[0].arguments == {"code": "print(2+2)"}
        assert resp.tool_calls[0].id == "call_9"

    def test_plain_answer(self, monkeypatch):
        from llm import openai_client

        def handler(request):
            return httpx.Response(200, json={"choices": [{"message": {"content": "The mean is 20."}}]})

        monkeypatch.setattr(openai_client.httpx, "AsyncClient", _fake_api(handler))
        client = openai_client.OpenAICompatibleClient()
        client.api_key = "k"
        resp = run(client.chat([{"role": "user", "content": "x"}]))
        assert resp.content == "The mean is 20."
        assert resp.tool_calls == []

    def test_bad_request_is_not_retried(self, monkeypatch):
        from llm import openai_client

        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(400, json={"error": "bad"})

        monkeypatch.setattr(openai_client.httpx, "AsyncClient", _fake_api(handler))
        client = openai_client.OpenAICompatibleClient()
        client.api_key = "k"
        with pytest.raises(openai_client.LLMError) as info:
            run(client.chat([{"role": "user", "content": "x"}]))
        assert calls["n"] == 1
        assert info.value.status == 400

    def test_health_check_needs_key(self):
        from llm.openai_client import OpenAICompatibleClient

        client = OpenAICompatibleClient()
        client.api_key = ""
        assert run(client.health_check()) is False


# ── Groq-style failures ───────────────────────────────────────────────────────

class TestLLMFailures:
    def _client(self, monkeypatch, handler):
        from llm import openai_client

        monkeypatch.setattr(openai_client.httpx, "AsyncClient", _fake_api(handler))
        c = openai_client.OpenAICompatibleClient()
        c.api_key = "k"
        return c

    def test_tool_use_failed_retries_without_tools(self, monkeypatch):
        bodies = []

        def handler(request):
            body = json.loads(request.content)
            bodies.append(body)
            if "tools" in body:
                return httpx.Response(400, json={"error": {
                    "message": "Failed to call a function. Please adjust your prompt.",
                    "type": "invalid_request_error", "code": "tool_use_failed",
                    "failed_generation": "Hello! How can I help?"}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hi! Upload a dataset to start."}}]})

        resp = run(self._client(monkeypatch, handler).chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}]))
        assert resp.content == "Hi! Upload a dataset to start."
        assert len(bodies) == 2 and "tools" not in bodies[1]

    def test_tool_use_failed_recovers_tool_call(self, monkeypatch):
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            return httpx.Response(400, json={"error": {
                "message": "Failed to call a function.", "code": "tool_use_failed",
                "failed_generation": '<function=code_exec>{"code": "print(2)"}</function>'}})

        resp = run(self._client(monkeypatch, handler).chat([{"role": "user", "content": "x"}], tools=[{"type": "function"}]))
        assert calls["n"] == 1
        assert resp.tool_calls[0].name == "code_exec"
        assert resp.tool_calls[0].arguments == {"code": "print(2)"}

    def test_provider_message_is_kept(self, monkeypatch):
        from llm.openai_client import LLMError

        def handler(request):
            return httpx.Response(400, json={"error": {
                "message": "The model `old-model` has been decommissioned.", "code": "model_decommissioned"}})

        with pytest.raises(LLMError) as info:
            run(self._client(monkeypatch, handler).chat([{"role": "user", "content": "x"}]))
        assert "decommissioned" in str(info.value)

    def test_rate_limit_is_retried(self, monkeypatch):
        from llm import openai_client

        monkeypatch.setattr(openai_client.wait_exponential, "__call__", lambda self, rs: 0)
        calls = {"n": 0}

        def handler(request):
            calls["n"] += 1
            if calls["n"] < 3:
                return httpx.Response(429, json={"error": {"message": "Rate limit reached"}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        resp = run(self._client(monkeypatch, handler).chat([{"role": "user", "content": "x"}]))
        assert resp.content == "ok" and calls["n"] == 3

    # The list Groq returned for the user's key after llama-3.3-70b-versatile was retired
    GROQ_MODELS = ["allam-2-7b", "canopylabs/orpheus-arabic-saudi", "canopylabs/orpheus-v1-english",
                   "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]

    @pytest.fixture(autouse=True)
    def _clear_overrides(self):
        from llm import openai_client

        openai_client._model_overrides.clear()
        yield
        openai_client._model_overrides.clear()

    def test_pick_fallback_model(self):
        from llm.openai_client import pick_fallback_model

        assert pick_fallback_model(self.GROQ_MODELS) == "openai/gpt-oss-120b"
        assert pick_fallback_model(["allam-2-7b", "qwen/qwen3.8-27b", "canopylabs/orpheus-v1-english"]) == "qwen/qwen3.8-27b"
        assert pick_fallback_model(["whisper-large-v3", "canopylabs/orpheus-v1-english"]) is None

    def test_chat_switches_from_retired_model(self, monkeypatch):
        from llm import openai_client

        seen = []

        def handler(request):
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": i} for i in self.GROQ_MODELS]})
            model = json.loads(request.content)["model"]
            seen.append(model)
            if model == "llama-3.3-70b-versatile":
                return httpx.Response(404, json={"error": {
                    "message": "The model `llama-3.3-70b-versatile` does not exist or you do not have access to it.",
                    "type": "invalid_request_error", "code": "model_not_found"}})
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hello!"}}]})

        c = self._client(monkeypatch, handler)
        c.model = c.configured_model = "llama-3.3-70b-versatile"
        resp = run(c.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}]))
        assert resp.content == "Hello!"
        assert seen == ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]
        # later clients start on the working model straight away
        monkeypatch.setattr(openai_client.cfg, "LLM_MODEL", "llama-3.3-70b-versatile")
        assert openai_client.OpenAICompatibleClient().model == "openai/gpt-oss-120b"

    def test_health_check_switches_from_retired_model(self, monkeypatch):
        def handler(request):
            return httpx.Response(200, json={"data": [{"id": i} for i in self.GROQ_MODELS]})

        c = self._client(monkeypatch, handler)
        c.model = c.configured_model = "llama-3.3-70b-versatile"
        assert run(c.health_check()) is True
        assert c.model == "openai/gpt-oss-120b"
        assert "LLM_MODEL=openai/gpt-oss-120b" in c.notice

    def test_health_check_no_chat_model(self, monkeypatch):
        def handler(request):
            return httpx.Response(200, json={"data": [{"id": "whisper-large-v3"}]})

        c = self._client(monkeypatch, handler)
        c.model = "retired-model"
        assert run(c.health_check()) is False
        assert "retired-model" in c.last_error

    def test_health_check_bad_key(self, monkeypatch):
        def handler(request):
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

        c = self._client(monkeypatch, handler)
        assert run(c.health_check()) is False
        assert "Invalid API Key" in c.last_error


# ── Provider switch ───────────────────────────────────────────────────────────

class TestProviderSwitch:
    def test_selects_client(self, monkeypatch):
        from config import cfg
        from llm import get_llm_client
        from llm.ollama_client import OllamaClient
        from llm.openai_client import OpenAICompatibleClient

        monkeypatch.setattr(cfg, "LLM_PROVIDER", "openai")
        assert isinstance(get_llm_client(), OpenAICompatibleClient)
        monkeypatch.setattr(cfg, "LLM_PROVIDER", "ollama")
        assert isinstance(get_llm_client(), OllamaClient)
        monkeypatch.setattr(cfg, "LLM_PROVIDER", "nope")
        with pytest.raises(ValueError):
            get_llm_client()


# ── API: web UI + access key ──────────────────────────────────────────────────

@pytest.fixture
def api_client(monkeypatch):
    from fastapi.testclient import TestClient

    import api

    async def fake_run_query(self, query, context=None):
        self.last_charts = []
        return f"echo: {query}"

    monkeypatch.setattr(api.DataAnalystAgent, "run_query", fake_run_query)
    with TestClient(api.app) as client:
        yield client


class TestAPI:
    def test_llm_error_is_shown_to_user(self, api_client, monkeypatch):
        import api
        from config import cfg
        from llm.openai_client import LLMError

        async def failing(self, query, context=None):
            raise LLMError(400, "The model `x` has been decommissioned.")

        monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "")
        monkeypatch.setattr(api.DataAnalystAgent, "run_query", failing)
        r = api_client.post("/chat", json={"query": "hi"})
        assert r.status_code == 502
        assert "decommissioned" in r.json()["detail"]

    def test_index_serves_ui(self, api_client):
        r = api_client.get("/")
        assert r.status_code == 200
        assert "Data Analyst Agent" in r.text

    def test_chat_without_key_configured(self, api_client, monkeypatch):
        from config import cfg

        monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "")
        r = api_client.post("/chat", json={"query": "hello"})
        assert r.status_code == 200
        assert r.json()["response"] == "echo: hello"

    def test_chat_requires_key_when_configured(self, api_client, monkeypatch):
        from config import cfg

        monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "s3cret")
        assert api_client.post("/chat", json={"query": "hi"}).status_code == 401
        assert api_client.post("/chat", json={"query": "hi"}, headers={"X-Access-Key": "wrong"}).status_code == 401
        r = api_client.post("/chat", json={"query": "hi"}, headers={"X-Access-Key": "s3cret"})
        assert r.status_code == 200

    def test_sessions_are_separate(self, api_client, monkeypatch):
        from config import cfg

        monkeypatch.setattr(cfg, "APP_ACCESS_KEY", "")
        a = api_client.post("/chat", json={"query": "one"}).json()["session_id"]
        b = api_client.post("/chat", json={"query": "two"}).json()["session_id"]
        assert a != b
        again = api_client.post("/chat", json={"query": "three", "session_id": a}).json()["session_id"]
        assert again == a
