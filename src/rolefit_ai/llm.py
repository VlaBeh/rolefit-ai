"""Thin structured-output client for any OpenAI-compatible endpoint (Ollama by default)."""

import json
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from rolefit_ai.config import Settings
from rolefit_ai.errors import LLMError

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")

__all__ = ["LLMError", "OpenAICompatibleLLM", "StructuredLLM", "parse_json_output"]


class StructuredLLM(Protocol):
    """Anything that can turn a prompt into a validated Pydantic object."""

    def complete(
        self, *, system: str, user: str, schema: type[T], model: str, temperature: float
    ) -> T: ...


def parse_json_output[M: BaseModel](raw: str, schema: type[M]) -> M:
    cleaned = _FENCE_RE.sub("", _THINK_RE.sub("", raw).strip())
    return schema.model_validate_json(cleaned)


def _is_local(base_url: str) -> bool:
    return any(h in base_url for h in ("localhost", "127.0.0.1", "0.0.0.0", ":11434"))


def _model_available(model: str, available: set[str]) -> bool:
    # Ollama lists untagged models as "<name>:latest".
    return model in available or (":" not in model and f"{model}:latest" in available)


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings, max_retries: int = 1) -> None:
        from openai import OpenAI

        self._base_url = settings.llm_base_url
        self._local = _is_local(settings.llm_base_url)
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=1,  # SDK-level retry for transient network errors only
        )
        self._timeout = settings.llm_timeout_seconds
        self._max_retries = max_retries

    # ---------- error translation ----------

    def _translate(self, exc: Exception, model: str) -> LLMError:
        import openai

        if isinstance(exc, openai.APITimeoutError):
            return LLMError(
                f"The model '{model}' did not answer within {self._timeout:.0f}s. "
                "Increase LLM_TIMEOUT_SECONDS or use a smaller model."
            )
        if isinstance(exc, openai.APIConnectionError):
            hint = (
                "Is Ollama running? Start it with `ollama serve` (or open the Ollama app)."
                if self._local
                else "Check LLM_BASE_URL and your network connection."
            )
            return LLMError(f"Cannot connect to the LLM at {self._base_url}. {hint}")
        if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
            return LLMError(f"The LLM endpoint rejected the API key. Check LLM_API_KEY. ({exc})")
        if isinstance(exc, openai.NotFoundError):
            hint = f"Download it with `ollama pull {model}`." if self._local else ""
            return LLMError(f"Model '{model}' not found at {self._base_url}. {hint}".strip())
        if isinstance(exc, openai.RateLimitError):
            return LLMError(f"Rate limit or quota exceeded at {self._base_url}. ({exc})")
        if isinstance(exc, openai.APIStatusError):
            return LLMError(f"LLM request failed (HTTP {exc.status_code}): {exc.message}")
        return LLMError(f"LLM request failed: {exc}")

    # ---------- public API ----------

    def ensure_models(self, models: list[str]) -> None:
        """Fail fast, before any work, if the endpoint is down or a model is not installed."""
        import openai

        try:
            available = {m.id for m in self._client.models.list()}
        except openai.APIConnectionError as exc:
            raise self._translate(exc, models[0]) from exc
        except openai.APIError:
            return  # some providers do not support listing models; let the real call decide
        if not available:
            return
        missing = [m for m in dict.fromkeys(models) if not _model_available(m, available)]
        if missing:
            hint = (
                "Download with: " + " && ".join(f"ollama pull {m}" for m in missing)
                if self._local
                else "Check the model names in your .env."
            )
            raise LLMError(
                f"Model(s) not available at {self._base_url}: {', '.join(missing)}. {hint}"
            )

    def complete(
        self, *, system: str, user: str, schema: type[T], model: str, temperature: float
    ) -> T:
        import openai

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
        last_error: Exception | None = None
        for _ in range(self._max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    response_format=response_format,
                )
            except openai.OpenAIError as exc:
                raise self._translate(exc, model) from exc
            if not resp.choices:
                raise LLMError(f"Model '{model}' returned an empty response.")
            choice = resp.choices[0]
            raw = choice.message.content or ""
            try:
                return parse_json_output(raw, schema)
            except (ValidationError, json.JSONDecodeError) as exc:
                if choice.finish_reason == "length":
                    raise LLMError(
                        f"Model '{model}' ran out of context while writing {schema.__name__}. "
                        "For Ollama, raise the context window, e.g. "
                        "`OLLAMA_CONTEXT_LENGTH=16384 ollama serve`."
                    ) from exc
                last_error = exc
                messages += [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"Invalid JSON for the schema: {exc}. Return only valid JSON.",
                    },
                ]
        raise LLMError(
            f"Model '{model}' did not return valid {schema.__name__} after "
            f"{self._max_retries + 1} attempt(s). Try again or use a stronger model. "
            f"Last error: {last_error}"
        )
