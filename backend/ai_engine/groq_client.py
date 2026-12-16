"""Official Groq Python SDK wrapper with live model verification and error handling."""

import asyncio
import logging
import random
import time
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

from ai_engine.model_config import (
    FALLBACK_CHAT_MODEL,
    PRIMARY_CHAT_MODEL,
    is_deprecated_chat_model,
)
from core.errors import JarvisError

logger = logging.getLogger("jarvis.ai.groq")


_NO_TOOLS_GUARD = (
    "Do not emit function calls or tool-call syntax. "
    "Answer directly in natural plain text."
)


def _extract_error_code(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err_obj = body.get("error")
        if isinstance(err_obj, dict):
            return str(err_obj.get("code") or "").lower()
    return ""


def _is_tool_or_format_error(exc: Exception) -> bool:
    """Return True when Groq rejects an unexpected Harmony tool-call or JSON-mode response."""
    msg = str(exc).lower()
    body_code = _extract_error_code(exc)
    if any(
        needle in msg or needle in body_code
        for needle in (
            "tool choice is none",
            "called a tool",
            "tool_use_failed",
            "json_validate_failed",
            "failed to generate json",
            "failed to validate json",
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


def _is_model_unavailable_error(exc: Exception) -> bool:
    """Return True when Groq indicates a model ID is not found, deprecated, or unsupported."""
    if isinstance(exc, AuthenticationError):
        return False
    if isinstance(exc, NotFoundError):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        msg = str(exc).lower()
        body = getattr(exc, "body", None)
        body_code = ""
        if isinstance(body, dict):
            err_obj = body.get("error")
            if isinstance(err_obj, dict):
                body_code = str(err_obj.get("code") or "").lower()
        if status == 404:
            return True
        if any(
            marker in msg or marker in body_code
            for marker in (
                "model_not_found",
                "model_decommissioned",
                "does not exist",
                "decommissioned",
                "not supported",
            )
        ):
            return True
    return False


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
        preferred_model: str = PRIMARY_CHAT_MODEL,
        fallback_model: str = FALLBACK_CHAT_MODEL,
        timeout_seconds: float = 30.0,
        client_factory: Any = None,
        migration_notices: list[str] | tuple[str, ...] = (),
    ) -> None:
        self._api_key = api_key.strip()
        self._preferred_model = preferred_model
        self._fallback_model = fallback_model
        self._timeout_seconds = timeout_seconds
        self._client_factory = client_factory
        self._client: AsyncGroq | None = None
        self._last_verification: ModelVerificationResult | None = None
        self._unavailable_models: set[str] = set()
        self._last_model_error: str | None = None
        self._migration_notices: list[str] = list(migration_notices)
        self._rate_limited_until: dict[str, tuple[float, bool]] = {}

    @property
    def is_configured(self) -> bool:
        """Whether a non-empty API key is present."""
        return bool(self._api_key)

    @property
    def preferred_model(self) -> str:
        """Configured primary chat model ID."""
        return self._preferred_model

    @property
    def fallback_model(self) -> str:
        """Configured fallback chat model ID."""
        return self._fallback_model

    @property
    def unavailable_models(self) -> list[str]:
        """Sorted list of models observed unavailable or deprecated."""
        return sorted(self._unavailable_models)

    @property
    def last_model_error(self) -> str | None:
        """Most recent model selection/availability error (no credentials)."""
        return self._last_model_error

    @property
    def migration_notices(self) -> list[str]:
        """Notices produced when deprecated model settings were migrated."""
        return list(self._migration_notices)

    @property
    def last_verification(self) -> ModelVerificationResult | None:
        """Latest cached model verification result."""
        return self._last_verification

    @property
    def active_model(self) -> str:
        """Return verified/usable active model, avoiding known-unavailable models."""
        if (
            self._last_verification
            and self._last_verification.active_model
            and self._last_verification.active_model not in self._unavailable_models
        ):
            return self._last_verification.active_model
        if (
            self._preferred_model in self._unavailable_models
            and self._fallback_model
            and self._fallback_model not in self._unavailable_models
        ):
            return self._fallback_model
        return self._preferred_model

    def configure_models(
        self,
        *,
        preferred_model: str,
        fallback_model: str,
        migration_notices: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """Update configured primary/fallback models and reset stale verification state."""
        self._preferred_model = preferred_model
        self._fallback_model = fallback_model
        self._unavailable_models.clear()
        self._last_model_error = None
        self._last_verification = None
        if migration_notices is not None:
            self._migration_notices = list(migration_notices)

    def configure_api_key(self, api_key: str) -> None:
        """Update the Groq API key at runtime and reset client/verification state."""
        cleaned = api_key.strip()
        self._api_key = cleaned
        self._client = None
        self._last_model_error = None
        self._last_verification = None
        self._rate_limited_until.clear()

    def _record_model_fallback(
        self,
        failed_model: str,
        active_fallback: str,
        reason: str,
        *,
        permanent: bool,
    ) -> None:
        if permanent:
            self._unavailable_models.add(failed_model)
        self._last_model_error = reason
        logger.warning("%s", reason)
        prev_available = (
            list(self._last_verification.available_models) if self._last_verification else []
        )
        self._last_verification = ModelVerificationResult(
            connected=True,
            preferred_model=self._preferred_model,
            active_model=active_fallback,
            preferred_available=(active_fallback == self._preferred_model),
            available_models=prev_available,
            error_code=None,
            message=reason,
        )

    def _parse_rate_limit(self, exc: Exception) -> tuple[float, bool]:
        """Extract Retry-After delay (seconds) and whether daily RPD/TPD quota is exhausted."""
        msg = str(exc).lower()
        is_daily = any(
            m in msg
            for m in ("tokens per day", "requests per day", "tpd", "rpd", "daily limit")
        )
        retry_after = 0.0
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
        if headers is not None:
            raw_ra = headers.get("retry-after") or headers.get("x-ratelimit-reset-requests")
            if raw_ra is not None:
                try:
                    retry_after = float(str(raw_ra).rstrip("s").strip())
                except ValueError:
                    retry_after = 0.0
        if is_daily or retry_after > 30.0:
            cooldown = min(max(retry_after, 600.0), 3600.0)
            return cooldown, True
        cooldown = min(max(retry_after, 2.0), 30.0)
        return cooldown, False

    def _is_model_rate_limited(self, model_id: str) -> bool:
        entry = self._rate_limited_until.get(model_id)
        if entry is None:
            return False
        until, _daily = entry
        if time.monotonic() >= until:
            self._rate_limited_until.pop(model_id, None)
            return False
        return True

    def _record_model_failure(self, model_id: str, exc: Exception) -> None:
        if _is_model_unavailable_error(exc):
            self._unavailable_models.add(model_id)
            self._last_model_error = f"Model '{model_id}' is unavailable or not found: {exc}"
        elif isinstance(exc, RateLimitError):
            cooldown, is_daily = self._parse_rate_limit(exc)
            self._rate_limited_until[model_id] = (time.monotonic() + cooldown, is_daily)
            kind = "daily quota exhausted" if is_daily else "temporarily rate-limited"
            self._last_model_error = f"Model '{model_id}' is {kind} (~{int(cooldown)}s)."
        else:
            return
        if self._last_verification and self._last_verification.active_model == model_id:
            self._last_verification = ModelVerificationResult(
                connected=False,
                preferred_model=self._preferred_model,
                active_model=None,
                preferred_available=False,
                available_models=list(self._last_verification.available_models),
                error_code="rate_limit" if isinstance(exc, RateLimitError) else "model_unavailable",
                message=self._last_model_error,
            )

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
                    max_retries=0,
                )
        return self._client

    async def _probe_model(self, client: AsyncGroq, model_id: str) -> tuple[bool, bool, str | None]:
        """Return `(ok, rate_limited, error_reason)` for a model ID probe."""
        try:
            await client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
                temperature=0,
            )
            return True, False, None
        except RateLimitError as exc:
            reason = f"Model '{model_id}' rate-limited during probe."
            logger.warning("%s (%s)", reason, exc)
            return False, True, reason
        except AuthenticationError:
            raise
        except (NotFoundError, APIStatusError) as exc:
            status = getattr(exc, "status_code", None)
            if _is_model_unavailable_error(exc) or status in {400, 403, 404}:
                reason = f"Model '{model_id}' unavailable during probe (status {status})."
                logger.warning("%s", reason)
                return False, False, reason
            raise

    async def verify_models(self) -> ModelVerificationResult:
        """Query live Groq models and verify preferred/fallback accessibility."""
        if not self._api_key:
            self._last_model_error = "GROQ_API_KEY is missing in .env."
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
            self._unavailable_models.clear()

            preferred_available = False
            active_model: str | None = None
            saw_rate_limit = False
            primary_error: str | None = None

            if self._preferred_model in available_ids:
                ok, rate_limited, reason = await self._probe_model(client, self._preferred_model)
                saw_rate_limit = saw_rate_limit or rate_limited
                if ok:
                    preferred_available = True
                    active_model = self._preferred_model
                else:
                    primary_error = reason
                    if not rate_limited:
                        self._unavailable_models.add(self._preferred_model)
            else:
                self._unavailable_models.add(self._preferred_model)
                primary_error = (
                    f"Configured primary model '{self._preferred_model}' "
                    "is not listed on this Groq account."
                )

            if active_model is None:
                fallback_candidates: list[str] = []
                if self._fallback_model and not is_deprecated_chat_model(self._fallback_model):
                    fallback_candidates.append(self._fallback_model)
                elif FALLBACK_CHAT_MODEL not in fallback_candidates:
                    fallback_candidates.append(FALLBACK_CHAT_MODEL)
                candidates = [
                    m
                    for m in fallback_candidates
                    if m and m in available_ids and m != self._preferred_model
                ]
                for candidate in candidates:
                    ok, rate_limited, reason = await self._probe_model(client, candidate)
                    saw_rate_limit = saw_rate_limit or rate_limited
                    if ok:
                        active_model = candidate
                        break
                    if not rate_limited:
                        self._unavailable_models.add(candidate)
                    if reason:
                        primary_error = reason

            if active_model is None:
                self._last_model_error = primary_error or (
                    "Groq rate limit reached. Please wait briefly and try again."
                    if saw_rate_limit
                    else (
                        f"Configured primary model '{self._preferred_model}' and fallback "
                        f"'{self._fallback_model}' are not accessible."
                    )
                )
                result = ModelVerificationResult(
                    connected=False,
                    preferred_model=self._preferred_model,
                    active_model=None,
                    preferred_available=False,
                    available_models=available_ids,
                    error_code="rate_limit" if saw_rate_limit else "model_unavailable",
                    message=self._last_model_error,
                )
            else:
                if preferred_available:
                    self._last_model_error = None
                    note = f"Verified preferred model '{active_model}'."
                else:
                    fallback_prefix = (
                        primary_error
                        or f"Primary model '{self._preferred_model}' unavailable."
                    )
                    note = f"{fallback_prefix} Using verified fallback '{active_model}'."
                    self._last_model_error = note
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
            if exc.error_code != "auth_error":
                self._last_model_error = str(exc)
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
            if translated.error_code != "auth_error":
                self._last_model_error = str(translated)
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

    def _resolve_request_model(self, model: str | None) -> str:
        chosen = model or self.active_model
        unavailable_or_rl = (
            chosen in self._unavailable_models or self._is_model_rate_limited(chosen)
        )
        if (
            unavailable_or_rl
            and self._fallback_model
            and self._fallback_model not in self._unavailable_models
            and not self._is_model_rate_limited(self._fallback_model)
        ):
            return self._fallback_model
        return chosen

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
        target_model = self._resolve_request_model(model)
        kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
            if target_model.startswith("openai/gpt-oss"):
                kwargs["reasoning_effort"] = "low"

        try:
            response = await client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            return content.strip(), target_model
        except AuthenticationError as auth_exc:
            raise self._translate_exception(auth_exc) from auth_exc
        except Exception as exc:  # noqa: BLE001
            if _is_model_unavailable_error(exc) or isinstance(exc, RateLimitError):
                is_permanent = _is_model_unavailable_error(exc)
                if isinstance(exc, RateLimitError):
                    self._record_model_failure(target_model, exc)
                    _, is_daily = self._rate_limited_until.get(target_model, (0.0, False))
                    if not is_daily and target_model == self._fallback_model:
                        # Bounded single jittered retry only for short transient RPM rate-limits
                        await asyncio.sleep(0.2 + random.uniform(0.05, 0.2))
                        try:
                            response = await client.chat.completions.create(**kwargs)
                            content = response.choices[0].message.content or ""
                            return content.strip(), target_model
                        except Exception as retry_exc:  # noqa: BLE001
                            self._record_model_failure(target_model, retry_exc)
                            raise self._translate_exception(retry_exc) from retry_exc
                if (
                    target_model != self._fallback_model
                    and self._fallback_model
                    and self._fallback_model not in self._unavailable_models
                    and not self._is_model_rate_limited(self._fallback_model)
                ):
                    reason = (
                        f"Model '{target_model}' unavailable ({type(exc).__name__}); "
                        f"switched to fallback '{self._fallback_model}'."
                    )
                    kwargs["model"] = self._fallback_model
                    try:
                        response = await client.chat.completions.create(**kwargs)
                        content = response.choices[0].message.content or ""
                        self._record_model_fallback(
                            target_model, self._fallback_model, reason, permanent=is_permanent
                        )
                        return content.strip(), self._fallback_model
                    except Exception as fallback_exc:  # noqa: BLE001
                        self._record_model_failure(self._fallback_model, fallback_exc)
                        raise self._translate_exception(fallback_exc) from fallback_exc
                self._record_model_failure(target_model, exc)
                raise self._translate_exception(exc) from exc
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
                retry_max_tokens = (
                    max(max_tokens, 1024)
                    if "max completion tokens" in str(exc).lower()
                    else max_tokens
                )
                retry_kwargs: dict[str, Any] = {
                    "model": retry_model,
                    "messages": _with_no_tools_instruction(messages),
                    "temperature": min(temperature, 0.3),
                    "max_tokens": retry_max_tokens,
                }
                if retry_model.startswith("openai/gpt-oss") and json_mode:
                    retry_kwargs["reasoning_effort"] = "low"
                is_json_validate_err = (
                    "json_validate_failed" in str(exc).lower()
                    or _extract_error_code(exc) == "json_validate_failed"
                )
                if json_mode and not is_json_validate_err:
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
        target_model = self._resolve_request_model(model)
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
        except AuthenticationError as auth_exc:
            raise self._translate_exception(auth_exc) from auth_exc
        except Exception as exc:  # noqa: BLE001
            if _is_model_unavailable_error(exc) or isinstance(exc, RateLimitError):
                is_permanent = _is_model_unavailable_error(exc)
                if isinstance(exc, RateLimitError):
                    self._record_model_failure(target_model, exc)
                if (
                    not yielded_any
                    and target_model != self._fallback_model
                    and self._fallback_model
                    and self._fallback_model not in self._unavailable_models
                    and not self._is_model_rate_limited(self._fallback_model)
                ):
                    reason = (
                        f"Streaming model '{target_model}' unavailable ({type(exc).__name__}); "
                        f"switched to fallback '{self._fallback_model}'."
                    )
                    try:
                        switched = False
                        async for pair in _consume(self._fallback_model, messages):
                            if not switched:
                                self._record_model_fallback(
                                    target_model,
                                    self._fallback_model,
                                    reason,
                                    permanent=is_permanent,
                                )
                                switched = True
                            yield pair
                        if not switched:
                            self._record_model_fallback(
                                target_model,
                                self._fallback_model,
                                reason,
                                permanent=is_permanent,
                            )
                        return
                    except Exception as fallback_exc:  # noqa: BLE001
                        self._record_model_failure(self._fallback_model, fallback_exc)
                        raise self._translate_exception(fallback_exc) from fallback_exc
                self._record_model_failure(target_model, exc)
                raise self._translate_exception(exc) from exc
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
        if _is_model_unavailable_error(exc):
            return AIServiceError(
                f"Groq model unavailable or not found: {exc}",
                error_code="model_unavailable",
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
