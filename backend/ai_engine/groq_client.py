"""Official Groq Python SDK wrapper with live model verification and error handling."""

import logging
from dataclasses import dataclass, field
from typing import Any

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
)

from core.errors import JarvisError

logger = logging.getLogger("jarvis.ai.groq")


_NO_TOOLS_GUARD = (
    "Do not emit function calls or tool-call syntax. "
    "Answer directly in natural plain text."
)


def _is_tool_or_format_error(exc: Exception) -> bool:
    """Return True when Groq rejects an unexpected Harmony tool-call or JSON-mode response."""
    msg = str(exc).lower()
    if any(
        needle in msg
        for needle in (
            "tool choice is none",
            "called a tool",
            "tool_use_failed",
            "json_validate_failed",
        )
    ):
        return True
    return isinstance(exc, BadRequestError) and "tool" in msg


def _with_no_tools_instruction(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return a copy of messages reinforced against spurious tool calls."""
    if not messages:
        return [{"role": "system", "content": _NO_TOOLS_GUARD}]
    updated = [dict(m) for m in messages]
    if updated[0].get("role") == "system":
        updated[0]["content"] = f"{updated[0].get('content', '')}\n\n{_NO_TOOLS_GUARD}".strip()
    else:
        updated.insert(0, {"role": "system", "content": _NO_TOOLS_GUARD})
    return updated


class AIServiceError(JarvisError):
    """Structured error raised for Groq API failures."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.retryable = retryable


@dataclass(slots=True)
class ModelVerificationResult:
    """Result of verifying live Groq credentials and model accessibility."""

    connected: bool
    preferred_model: str
    active_model: str | None
    preferred_available: bool
    available_models: list[str] = field(default_factory=list)
    error_code: str | None = None
    message: str = ""


class GroqClient:
    """Async Groq client with live model probing and clean error translation."""

    def __init__(
        self,
        api_key: str,
        preferred_model: str = "openai/gpt-oss-120b",
        fallback_model: str = "openai/gpt-oss-20b",
        timeout_seconds: float = 30.0,
        client_factory: Any = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._preferred_model = preferred_model
        self._fallback_model = fallback_model
        self._timeout_seconds = timeout_seconds
        self._client_factory = client_factory
        self._client: AsyncGroq | None = None
        self._last_verification: ModelVerificationResult | None = None

    @property
    def is_configured(self) -> bool:
        """Whether a non-empty API key is present."""
        return bool(self._api_key)

    @property
    def last_verification(self) -> ModelVerificationResult | None:
        """Latest cached model verification result."""
        return self._last_verification

    @property
    def active_model(self) -> str:
        """Return verified active model or preferred/fallback candidate."""
        if self._last_verification and self._last_verification.active_model:
            return self._last_verification.active_model
        return self._preferred_model

    def _get_client(self) -> AsyncGroq:
        if not self._api_key:
            raise AIServiceError(
                "GROQ_API_KEY is not configured in .env.",
                error_code="not_configured",
            )
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory(
                    api_key=self._api_key,
                    timeout=self._timeout_seconds,
                )
            else:
                self._client = AsyncGroq(
                    api_key=self._api_key,
                    timeout=self._timeout_seconds,
                    max_retries=1,
                )
        return self._client

    async def _probe_model(self, client: AsyncGroq, model_id: str) -> bool:
        """Verify that a specific model ID actually accepts chat completions."""
        try:
            await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                temperature=0,
            )
            return True
        except (NotFoundError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            if isinstance(exc, NotFoundError) or status in {400, 403, 404}:
                logger.warning("Groq model %s unavailable during probe: %s", model_id, exc)
                return False
            raise

    async def verify_models(self) -> ModelVerificationResult:
        """Query live Groq models and verify preferred/fallback accessibility."""
        if not self._api_key:
            result = ModelVerificationResult(
                connected=False,
                preferred_model=self._preferred_model,
                active_model=None,
                preferred_available=False,
                error_code="not_configured",
                message="GROQ_API_KEY is missing. Add it to .env to enable AI features.",
            )
            self._last_verification = result
            return result

        try:
            client = self._get_client()
            models_page = await client.models.list()
            available_ids = sorted(
                str(m.id) for m in getattr(models_page, "data", []) if getattr(m, "id", None)
            )

            preferred_available = False
            active_model: str | None = None

            if self._preferred_model in available_ids and await self._probe_model(
                client, self._preferred_model
            ):
                preferred_available = True
                active_model = self._preferred_model
            else:
                candidates = [
                    m
                    for m in [
                        self._fallback_model,
                        "openai/gpt-oss-20b",
                        "qwen/qwen3.8-27b",
                        "llama-3.3-70b-versatile",
                        "llama-3.1-8b-instant",
                    ]
                    if m and m in available_ids and m != self._preferred_model
                ]
                for candidate in candidates:
                    if await self._probe_model(client, candidate):
                        active_model = candidate
                        break

            if active_model is None:
                result = ModelVerificationResult(
                    connected=False,
                    preferred_model=self._preferred_model,
                    active_model=None,
                    preferred_available=False,
                    available_models=available_ids,
                    error_code="model_unavailable",
                    message=(
                        f"Preferred model '{self._preferred_model}' and fallback "
                        f"'{self._fallback_model}' were not accessible on this Groq account."
                    ),
                )
            else:
                note = (
                    f"Verified preferred model '{active_model}'."
                    if preferred_available
                    else (
                        f"Preferred model '{self._preferred_model}' unavailable; "
                        f"using verified fallback '{active_model}'."
                    )
                )
                result = ModelVerificationResult(
                    connected=True,
                    preferred_model=self._preferred_model,
                    active_model=active_model,
                    preferred_available=preferred_available,
                    available_models=available_ids,
                    message=note,
                )

            self._last_verification = result
            return result
        except AIServiceError as exc:
            result = ModelVerificationResult(
                connected=False,
                preferred_model=self._preferred_model,
                active_model=None,
                preferred_available=False,
                error_code=exc.error_code,
                message=str(exc),
            )
            self._last_verification = result
            return result
        except Exception as exc:  # noqa: BLE001
            translated = self._translate_exception(exc)
            result = ModelVerificationResult(
                connected=False,
                preferred_model=self._preferred_model,
                active_model=None,
                preferred_available=False,
                error_code=translated.error_code,
                message=str(translated),
            )
            self._last_verification = result
            return result

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        """Execute a Groq chat completion and return `(reply_text, model_used)`."""
        client = self._get_client()
        target_model = model or self.active_model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = await client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            return content.strip(), target_model
        except NotFoundError:
            if target_model != self._fallback_model and self._fallback_model:
                logger.warning(
                    "Model %s not found; retrying with fallback %s",
                    target_model,
                    self._fallback_model,
                )
                kwargs["model"] = self._fallback_model
                try:
                    response = await client.chat.completions.create(**kwargs)
                    content = response.choices[0].message.content or ""
                    return content.strip(), self._fallback_model
                except Exception as fallback_exc:  # noqa: BLE001
                    raise self._translate_exception(fallback_exc) from fallback_exc
            raise self._translate_exception(
                AIServiceError(f"Model '{target_model}' not found", error_code="model_unavailable")
            ) from None
        except Exception as exc:  # noqa: BLE001
            if _is_tool_or_format_error(exc):
                logger.warning(
                    "Groq %s raised tool/format mismatch (%s); recovering via fallback",
                    target_model,
                    exc,
                )
                retry_model = (
                    self._fallback_model
                    if (self._fallback_model and target_model != self._fallback_model)
                    else target_model
                )
                retry_kwargs: dict[str, Any] = {
                    "model": retry_model,
                    "messages": _with_no_tools_instruction(messages),
                    "temperature": min(temperature, 0.3),
                    "max_tokens": max_tokens,
                }
                if json_mode and "json_validate_failed" not in str(exc).lower():
                    retry_kwargs["response_format"] = {"type": "json_object"}
                try:
                    response = await client.chat.completions.create(**retry_kwargs)
                    content = response.choices[0].message.content or ""
                    return content.strip(), retry_model
                except Exception as retry_exc:  # noqa: BLE001
                    if "response_format" in retry_kwargs:
                        retry_kwargs.pop("response_format", None)
                        try:
                            response = await client.chat.completions.create(**retry_kwargs)
                            content = response.choices[0].message.content or ""
                            return content.strip(), retry_model
                        except Exception as second_exc:  # noqa: BLE001
                            raise self._translate_exception(second_exc) from second_exc
                    raise self._translate_exception(retry_exc) from retry_exc
            raise self._translate_exception(exc) from exc

    async def stream_chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.4,
        max_tokens: int = 2048,
    ):
        """Yield `(delta_text, model_used)` chunks from Groq streaming completions."""
        client = self._get_client()
        target_model = model or self.active_model
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        async def _consume(use_model: str, use_messages: list[dict[str, str]]):
            req_kwargs = {**kwargs, "model": use_model, "messages": use_messages}
            stream = await client.chat.completions.create(**req_kwargs)
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0].delta, "content", None)
                if delta:
                    yield delta, use_model

        yielded_any = False
        try:
            async for pair in _consume(target_model, messages):
                yielded_any = True
                yield pair
        except NotFoundError:
            if target_model != self._fallback_model and self._fallback_model:
                logger.warning(
                    "Streaming model %s not found; retrying with fallback %s",
                    target_model,
                    self._fallback_model,
                )
                try:
                    async for pair in _consume(self._fallback_model, messages):
                        yield pair
                    return
                except Exception as fallback_exc:  # noqa: BLE001
                    raise self._translate_exception(fallback_exc) from fallback_exc
            raise self._translate_exception(
                AIServiceError(f"Model '{target_model}' not found", error_code="model_unavailable")
            ) from None
        except Exception as exc:  # noqa: BLE001
            if _is_tool_or_format_error(exc):
                logger.warning(
                    "Streaming %s hit tool-choice mismatch (%s); recovering cleanly",
                    target_model,
                    exc,
                )
                if not yielded_any:
                    retry_model = (
                        self._fallback_model
                        if (self._fallback_model and target_model != self._fallback_model)
                        else target_model
                    )
                    guarded_msgs = _with_no_tools_instruction(messages)
                    try:
                        async for pair in _consume(retry_model, guarded_msgs):
                            yielded_any = True
                            yield pair
                        return
                    except Exception:
                        if not yielded_any:
                            text, used = await self.chat_completion(
                                guarded_msgs,
                                model=retry_model,
                                temperature=min(temperature, 0.3),
                                max_tokens=max_tokens,
                            )
                            if text:
                                yield text, used
                                return
                else:
                    # Partial content already streamed cleanly before trailing tool token
                    return
            raise self._translate_exception(exc) from exc

    def _translate_exception(self, exc: Exception) -> AIServiceError:
        if isinstance(exc, AIServiceError):
            return exc
        if isinstance(exc, AuthenticationError):
            return AIServiceError(
                "Groq authentication failed. Verify GROQ_API_KEY in .env.",
                error_code="auth_error",
            )
        if isinstance(exc, RateLimitError):
            return AIServiceError(
                "Groq rate limit reached. Please wait briefly and try again.",
                error_code="rate_limit",
                retryable=True,
            )
        if isinstance(exc, APITimeoutError):
            return AIServiceError(
                "Groq API request timed out.",
                error_code="timeout",
                retryable=True,
            )
        if isinstance(exc, APIConnectionError):
            return AIServiceError(
                "Unable to reach Groq API. Check your internet connection.",
                error_code="network_error",
                retryable=True,
            )
        if isinstance(exc, APIStatusError):
            return AIServiceError(
                f"Groq API returned status {exc.status_code}: {exc.message}",
                error_code="api_error",
                retryable=exc.status_code >= 500,
            )
        if isinstance(exc, APIError):
            return AIServiceError(
                f"Groq stream error: {exc}",
                error_code="api_error",
                retryable=True,
            )
        return AIServiceError(
            f"Unexpected AI client error: {exc}",
            error_code="unknown_error",
        )
