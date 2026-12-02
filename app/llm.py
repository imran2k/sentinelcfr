"""Client for the local LLM, served by Ollama through its OpenAI-compatible API."""
from functools import lru_cache

from openai import NotFoundError, OpenAI

from app import config


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    """Create the client once and reuse it for every request."""
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


def chat(messages: list[dict], **kwargs):
    """
    Send one chat request to the local model.

    If the custom `safety-qwen` model has not been created in Ollama yet, fall back to the
    plain base model so the app still answers.
    """
    client = get_client()
    try:
        return client.chat.completions.create(model=config.LLM_MODEL, messages=messages, **kwargs)
    except NotFoundError:
        if config.LLM_FALLBACK_MODEL == config.LLM_MODEL:
            raise
        return client.chat.completions.create(model=config.LLM_FALLBACK_MODEL, messages=messages, **kwargs)
