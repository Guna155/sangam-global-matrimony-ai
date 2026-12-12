"""Model and secret configuration for Groq (openai/gpt-oss-120b)."""

import os
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel

GROQ_MODEL = "openai/gpt-oss-120b"

T = TypeVar("T", bound=BaseModel)


def load_local_env() -> None:
    """Load .env from the project or parent directory if present (local fallback)."""
    here = Path(__file__).resolve().parent.parent
    for candidate in (here / ".env", here.parent / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def get_groq_api_key(override_key: str = "") -> tuple[str, str]:
    """Return (api_key, source_label) checking UI override, st.secrets, then .env."""
    if override_key.strip():
        return override_key.strip(), "Sidebar input"

    try:
        import streamlit as st

        secret_val = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret_val:
            return secret_val, "Streamlit secrets.toml"
    except Exception:
        pass

    load_local_env()
    env_val = os.getenv("GROQ_API_KEY", "").strip()
    if env_val:
        return env_val, ".env environment"

    return "", "Not configured"


def get_model(
    api_key: str,
    temperature: float = 0.0,
    max_tokens: int = 500,
    reasoning_effort: str = "low",
) -> ChatGroq:
    """Create a ChatGroq client pinned to openai/gpt-oss-120b.

    openai/gpt-oss-120b counts reasoning tokens toward max_tokens, so we add
    a headroom buffer to prevent truncated or empty responses.
    """
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens + 700,
        reasoning_effort=reasoning_effort,
        max_retries=8,
    )


def structured_llm(model: ChatGroq, schema: type[T]):
    """Wrap ChatGroq with strict JSON-schema structured output.

    Using method='json_schema' with strict=True avoids Groq's tool_use_failed
    errors on decision nodes when user inputs resemble direct instructions.
    """
    return model.with_structured_output(schema, method="json_schema", strict=True)
