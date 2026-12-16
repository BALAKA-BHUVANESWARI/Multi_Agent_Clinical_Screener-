"""Thin wrapper around the Gemini API that always returns a validated Pydantic object."""

import time
from pathlib import Path
from typing import Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.services.observability import log_event
from app.services.retry import PermanentError, TransientError, with_retries

T = TypeVar("T", bound=BaseModel)
MAX_BACKOFF_S = 10.0
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


class LLMError(Exception):
    """The LLM could not produce a usable answer (after retries, or permanently)."""


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def llm_enabled() -> bool:
    return get_settings().llm_provider != "offline"


def response_schema_for(schema: Type[BaseModel]) -> dict:
    """The JSON schema we send to Gemini: no `default` values, and every field required.

    Defaults are not reliably supported by the Gemini API, and an optional field would let the
    model skip e.g. event_counts, which would then look like 'Not reported in the abstract'.
    """
    def clean(node):
        if isinstance(node, list):
            return [clean(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {}
        for key, value in node.items():
            if key in ("properties", "$defs"):
                result[key] = {name: clean(child) for name, child in value.items()}
            elif key != "default":
                result[key] = clean(value)
        if "properties" in result:
            result["required"] = list(result["properties"])
        return result

    return clean(schema.model_json_schema())


def _call_gemini(system: str, user: str, schema: Type[BaseModel], model: str) -> str:
    from google import genai
    from google.genai import errors, types

    settings = get_settings()
    client = genai.Client(
        api_key=settings.gemini_api_key,
        # v1beta is pinned: structured output and several current models are not served on v1.
        http_options=types.HttpOptions(timeout=int(settings.llm_timeout_s * 1000), api_version="v1beta"),
    )
    start = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=0,
                response_mime_type="application/json",
                response_schema=response_schema_for(schema),
            ),
        )
    except errors.APIError as exc:
        if exc.code in (408, 429) or (exc.code or 0) >= 500:
            raise TransientError(f"Gemini API {exc.code}: {exc.message}") from exc
        raise PermanentError(
            f"Gemini API {exc.code}: {exc.message} (check GEMINI_API_KEY and GEMINI_MODEL)"
        ) from exc
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        raise TransientError(f"Gemini connection problem: {type(exc).__name__}") from exc

    usage = response.usage_metadata
    log_event(
        "tool_call", name="gemini.generate_content", model=model,
        schema=schema.__name__, duration_ms=round((time.perf_counter() - start) * 1000),
        prompt_tokens=getattr(usage, "prompt_token_count", None),
        output_tokens=getattr(usage, "candidates_token_count", None),
    )
    return response.text or ""


def generate_structured(system: str, user: str, schema: Type[T]) -> T:
    """Ask the LLM for JSON matching `schema`. Invalid output counts as a transient failure."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise LLMError(
            "GEMINI_API_KEY is not set. Add it to the .env file, or set LLM_PROVIDER=offline."
        )

    # Attempts rotate through the models (primary, backup 1, backup 2, primary, ...), so a model
    # that is overloaded is left after one failure. Each model gets `max_retries` attempts.
    models = list(dict.fromkeys([settings.gemini_model, *settings.gemini_fallback_models]))
    rotation = iter(models * settings.max_retries)

    def attempt() -> T:
        model = next(rotation)
        try:
            raw = _call_gemini(system, user, schema, model)
        except PermanentError as exc:
            if model == settings.gemini_model:
                raise  # bad key or bad request: no point in trying anything else
            raise TransientError(f"Backup model {model} is unusable: {exc}") from exc
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            raise TransientError(
                f"Invalid structured output for {schema.__name__}: {exc.error_count()} validation error(s)"
            ) from exc

    try:
        return with_retries(attempt, name="llm", max_retries=settings.max_retries * len(models),
                            backoff_base_s=settings.backoff_base_s * 2,
                            sleep=lambda seconds: time.sleep(min(seconds, MAX_BACKOFF_S)))
    except (TransientError, PermanentError) as exc:
        raise LLMError(str(exc)) from exc
