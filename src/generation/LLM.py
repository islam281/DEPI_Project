"""Construct the chat models; credentials are never stored in code."""
import os

from src.Config.settings import NateqSettings

LLM_PROVIDERS = ("groq", "openai")


def _openai_chat(model: str):
    """OpenAI chat model with the project's provider policy (no retries, no temperature)."""
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("Missing OPENAI_API_KEY. Add it to your private .env")
    from langchain_openai import ChatOpenAI
    # No temperature: reasoning models may reject sampling parameters. No retries:
    # a failure is reported, never silently repeated (same policy as Groq).
    return ChatOpenAI(model=model, max_retries=0, max_tokens=3200)


def make_llm(settings: NateqSettings):
    """Main model for routing, rewriting and generation (and judging by default).

    NATEQ_LLM_PROVIDER = groq (default) | openai
    NATEQ_LLM_MODEL    = model id, required for openai (Groq keeps settings.groq_model_name)
    Keys stay in the private .env and are never logged.
    """
    from dotenv import load_dotenv
    load_dotenv()
    provider = (os.getenv("NATEQ_LLM_PROVIDER") or "groq").strip().lower()
    if provider not in LLM_PROVIDERS:
        raise ValueError(f"NATEQ_LLM_PROVIDER must be one of {', '.join(LLM_PROVIDERS)}")
    if provider == "openai":
        model = (os.getenv("NATEQ_LLM_MODEL") or "").strip()
        if not model:
            raise ValueError("NATEQ_LLM_MODEL is required when NATEQ_LLM_PROVIDER=openai")
        return _openai_chat(model)
    from langchain_groq import ChatGroq
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("Missing GROQ_API_KEY. Add it to your private .env")
    return ChatGroq(
        model=settings.groq_model_name,
        temperature=0,
        max_retries=0,
    )


JUDGE_PROVIDERS = ("groq", "openai")


def make_judge_llm():
    """Return a separate judge model, or None to keep judging on the main model.

    Configured only through the server's private environment:
      NATEQ_JUDGE_PROVIDER = groq (default: same model as generation) | openai
      NATEQ_JUDGE_MODEL    = model id for that provider (required for openai)
    The OpenAI key (OPENAI_API_KEY) stays server-side; it is never logged.
    """
    from dotenv import load_dotenv
    load_dotenv()
    provider = (os.getenv("NATEQ_JUDGE_PROVIDER") or "groq").strip().lower()
    if provider not in JUDGE_PROVIDERS:
        raise ValueError(f"NATEQ_JUDGE_PROVIDER must be one of {', '.join(JUDGE_PROVIDERS)}")
    if provider == "groq":
        return None
    model = (os.getenv("NATEQ_JUDGE_MODEL") or "").strip()
    if not model:
        raise ValueError("NATEQ_JUDGE_MODEL is required when NATEQ_JUDGE_PROVIDER=openai")
    return _openai_chat(model)


def make_escalation_llm():
    """Return the stronger generation model used once when an answer fails, or None.

    Configured only through the server's private environment:
      NATEQ_ESCALATION_MODEL = OpenAI model id (empty or unset: no escalation)
    Only answer generation moves to this model; routing and judging do not.
    """
    from dotenv import load_dotenv
    load_dotenv()
    model = (os.getenv("NATEQ_ESCALATION_MODEL") or "").strip()
    return _openai_chat(model) if model else None
