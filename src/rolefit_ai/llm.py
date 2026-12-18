import json
import re
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from rolefit_ai.config import Settings
from rolefit_ai.errors import LLMError

T = TypeVar("T", bound=BaseModel)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")

__all__ = ["LLMError", "OpenAICompatibleLLM", "StructuredLLM", "parse_json_output"]


class StructuredLLM(Protocol):
    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        model: str,
        temperature: float,
        reasoning_effort: str | None = None,
        on_chunk: Callable[[int], None] | None = None,
    ) -> T: ...


def parse_json_output[M: BaseModel](raw: str, schema: type[M]) -> M:
    without_think = _THINK_RE.sub("", raw).strip()
    if fenced := _FENCED_BLOCK_RE.search(without_think):
        cleaned = fenced.group(1).strip()
    else:
        cleaned = _FENCE_RE.sub("", without_think).strip()
        if cleaned and not cleaned.startswith("{"):
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if 0 <= start < end:
                cleaned = cleaned[start : end + 1]
    return schema.model_validate_json(cleaned)


def _is_local(base_url: str) -> bool:
    return any(
        h in base_url
        for h in ("localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal", ":11434")
    )


def _model_available(model: str, available: set[str]) -> bool:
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
            max_retries=1,
        )
        self._timeout = settings.llm_timeout_seconds
        self._max_retries = max_retries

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

    def ensure_models(self, models: list[str]) -> None:
        import openai

        model_label = models[0] if models else "default"
        try:
            available = {m.id for m in self._client.models.list()}
        except openai.NotFoundError:
            return
        except openai.OpenAIError as exc:
            raise self._translate(exc, model_label) from exc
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

    def _call(
        self,
        kwargs: dict[str, Any],
        model: str,
        on_chunk: Callable[[int], None] | None,
    ) -> tuple[str, str | None]:
        import openai

        try:
            if on_chunk is None:
                resp = self._client.chat.completions.create(**kwargs)
                if not resp.choices:
                    raise LLMError(f"Model '{model}' returned an empty response.")
                choice = resp.choices[0]
                return choice.message.content or "", choice.finish_reason

            stream = self._client.chat.completions.create(**kwargs, stream=True)
            parts: list[str] = []
            finish_reason: str | None = None
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
                delta = choice.delta
                content = getattr(delta, "content", None) or ""
                reasoning = getattr(delta, "reasoning", None) or ""
                if content:
                    parts.append(content)
                if content or reasoning:
                    on_chunk(1)
            if not parts and finish_reason is None:
                raise LLMError(f"Model '{model}' returned an empty response.")
            return "".join(parts), finish_reason
        except openai.OpenAIError as exc:
            raise self._translate(exc, model) from exc

    def complete(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        model: str,
        temperature: float,
        reasoning_effort: str | None = None,
        on_chunk: Callable[[int], None] | None = None,
    ) -> T:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
        last_error: Exception | None = None
        for _ in range(self._max_retries + 1):
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
            }
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort

            raw, finish_reason = self._call(kwargs, model, on_chunk)
            try:
                return parse_json_output(raw, schema)
            except (ValidationError, json.JSONDecodeError) as exc:
                if finish_reason == "length":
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
