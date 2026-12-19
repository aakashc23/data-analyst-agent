"""LLM clients. Use get_llm_client() to get the one selected by LLM_PROVIDER."""
from __future__ import annotations


def get_llm_client():
    from config import cfg

    if cfg.LLM_PROVIDER == "openai":
        from llm.openai_client import OpenAICompatibleClient

        return OpenAICompatibleClient()
    if cfg.LLM_PROVIDER != "ollama":
        raise ValueError(f"Unknown LLM_PROVIDER '{cfg.LLM_PROVIDER}' (use 'ollama' or 'openai')")
    from llm.ollama_client import OllamaClient

    return OllamaClient()
