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


class LLMOutputError(LLMError):
    """The LLM answered, but its answers failed validation even after being told what was wrong."""


class _InvalidAnswer(TransientError):
    """One answer that failed validation and may still be retried."""


def correction_for(error: ValidationError) -> str:
    """Tell the model what was wrong. Only field names and messages: the rejected answer is not echoed back."""
    problems = "\n".join(
        f"- {'.'.join(str(part) for part in e['loc']) or 'response'}: {e['msg']}" for e in error.errors()[:8]
    )
    return (
        "\n\nYour previous answer was rejected because it did not match the required JSON schema:\n"
        f"{problems}\n"
        "Send the complete answer again as valid JSON that matches the schema, with no other text."
    )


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

    def log_call(status: str, **fields) -> None:
        log_event("tool_call", name="gemini.generate_content", status=status, model=model, schema=schema.__name__,
                  duration_ms=round((time.perf_counter() - start) * 1000), **fields)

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
        log_call("error", error=f"Gemini API {exc.code}: {exc.message}")
        if exc.code in (408, 429) or (exc.code or 0) >= 500:
            raise TransientError(f"Gemini API {exc.code}: {exc.message}") from exc
        raise PermanentError(
            f"Gemini API {exc.code}: {exc.message} (check GEMINI_API_KEY and GEMINI_MODEL)"
        ) from exc
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        log_call("error", error=f"Gemini connection problem: {type(exc).__name__}")
        raise TransientError(f"Gemini connection problem: {type(exc).__name__}") from exc

    usage = response.usage_metadata
    log_call("ok", prompt_tokens=getattr(usage, "prompt_token_count", None),
             output_tokens=getattr(usage, "candidates_token_count", None))
    return response.text or ""


def generate_structured(system: str, user: str, schema: Type[T]) -> T:
    """Ask the LLM for JSON matching `schema`.

    A model that is busy or unreachable is swapped for the next one. An answer that fails validation
    is retried with the problem spelled out: first by the same model, then by the next one. After
    `max_retries` invalid answers this raises LLMOutputError. A malformed answer is never returned.
    """
    settings = get_settings()
    if not settings.gemini_api_key:
        raise LLMError(
            "GEMINI_API_KEY is not set. Add it to the .env file, or set LLM_PROVIDER=offline."
        )

    # Attempts rotate through the models (primary, backup 1, backup 2, primary, ...), so a model
    # that is overloaded is left after one failure. Each model gets `max_retries` attempts.
    models = list(dict.fromkeys([settings.gemini_model, *settings.gemini_fallback_models]))
    rotation = iter(models * settings.max_retries)
    ask_again = None  # the model that gets one chance to correct its own answer
    correction = ""
    invalid_answers = 0

    def attempt() -> T:
        nonlocal ask_again, correction, invalid_answers
        model = ask_again or next(rotation)
        ask_again = None
        try:
            raw = _call_gemini(system, user + correction, schema, model)
        except PermanentError as exc:
            if model == settings.gemini_model:
                raise  # bad key or bad request: no point in trying anything else
            raise TransientError(f"Backup model {model} is unusable: {exc}") from exc
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            invalid_answers += 1
            correction = correction_for(exc)
            if invalid_answers == 1:
                ask_again = model
            message = f"Invalid structured output for {schema.__name__}: {exc.error_count()} validation error(s)"
            log_event("invalid_output", model=model, schema=schema.__name__, attempt=invalid_answers)
            if invalid_answers >= settings.max_retries:
                raise LLMOutputError(message) from exc
            raise _InvalidAnswer(message) from exc

    try:
        return with_retries(attempt, name="llm", max_retries=settings.max_retries * len(models),
                            backoff_base_s=settings.backoff_base_s * 2,
                            sleep=lambda seconds: time.sleep(min(seconds, MAX_BACKOFF_S)))
    except _InvalidAnswer as exc:
        raise LLMOutputError(str(exc)) from exc
    except (TransientError, PermanentError) as exc:
        raise LLMError(str(exc)) from exc
