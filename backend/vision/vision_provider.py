"""Modular multimodal Vision Provider backed by Groq Vision with model verification."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)

from vision.screenshot import compress_image_for_vision

logger = logging.getLogger("jarvis.vision.provider")

DEFAULT_SCREEN_SYSTEM_PROMPT = (
    "You are JARVIS AI 3.0 visual assistant analyzing a user's screen capture or image. "
    "Describe only what is genuinely visible in the image. Never invent buttons, text, errors, "
    "or objects that are not clearly observable. Be concise, accurate, and actionable."
)


@dataclass(slots=True)
class VisionAnalysisResult:
    """Structured multimodal inference output."""

    success: bool
    answer: str
    model_used: str | None = None
    provider: str = "groq_vision"
    error_code: str | None = None
    error_message: str | None = None
    latency_ms: float = 0.0
    width: int = 0
    height: int = 0
    compressed_bytes: int = 0


@dataclass(slots=True)
class VisionProviderStatus:
    """Availability status of the multimodal vision engine."""

    configured: bool
    preferred_model: str
    active_model: str
    verified: bool
    available_models: list[str] = field(default_factory=list)
    note: str = ""


class VisionProvider:
    """Modular Groq Vision inference wrapper supporting image compression & safe fallbacks."""

    FALLBACK_CANDIDATES = (
        "qwen/qwen3.8-27b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
    )

    def __init__(
        self,
        *,
        api_key: str,
        preferred_model: str = "qwen/qwen3.8-27b",
        timeout_seconds: float = 25.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._preferred_model = preferred_model.strip() or "qwen/qwen3.8-27b"
        self._active_model = self._preferred_model
        self._timeout = timeout_seconds
        self._client_factory = client_factory
        self._client: Any = None
        self._verified = False
        self._available_models: list[str] = []
        self._status_note = ""

        if self._api_key:
            self._client = (
                client_factory(api_key=self._api_key, timeout=self._timeout)
                if client_factory is not None
                else Groq(api_key=self._api_key, timeout=self._timeout)
            )
        else:
            self._status_note = "GROQ_API_KEY not configured."

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key) and self._client is not None

    def configure_api_key(self, api_key: str) -> None:
        """Update the Groq Vision API key at runtime."""
        self._api_key = api_key.strip()
        self._verified = False
        if not self._api_key:
            self._client = None
            self._status_note = "GROQ_API_KEY not configured."
            return
        self._client = (
            self._client_factory(api_key=self._api_key, timeout=self._timeout)
            if self._client_factory is not None
            else Groq(api_key=self._api_key, timeout=self._timeout)
        )
        self._status_note = ""

    def status(self) -> VisionProviderStatus:
        return VisionProviderStatus(
            configured=self.is_configured,
            preferred_model=self._preferred_model,
            active_model=self._active_model,
            verified=self._verified,
            available_models=list(self._available_models),
            note=self._status_note,
        )

    def _candidate_order(self) -> list[str]:
        candidates = [self._preferred_model]
        for model_id in self.FALLBACK_CANDIDATES:
            if model_id not in candidates:
                candidates.append(model_id)
        if self._available_models:
            # Prefer models present on the configured Groq account
            in_acct = [m for m in candidates if m in self._available_models]
            missing = [m for m in candidates if m not in self._available_models]
            return in_acct + missing
        return candidates

    async def verify(self) -> VisionProviderStatus:
        """Check configured Groq account models without sending unnecessary image traffic."""
        if not self.is_configured:
            self._verified = False
            self._status_note = "GROQ_API_KEY missing."
            return self.status()

        def _list() -> list[str]:
            resp = self._client.models.list()
            return sorted(str(getattr(m, "id", "")) for m in getattr(resp, "data", []) if m)

        try:
            models = await asyncio.to_thread(_list)
            self._available_models = models
            for cand in self._candidate_order():
                if cand in models:
                    self._active_model = cand
                    self._verified = True
                    self._status_note = (
                        f"Using {cand}"
                        if cand == self._preferred_model
                        else f"Preferred '{self._preferred_model}' unavailable; selected '{cand}'"
                    )
                    return self.status()
            self._verified = False
            self._status_note = "No known multimodal vision model found in account model list."
            return self.status()
        except Exception as exc:  # noqa: BLE001
            self._verified = False
            self._status_note = f"Vision model check failed: {type(exc).__name__}"
            logger.warning("Vision model verification error: %s", exc)
            return self.status()

    async def analyze_image(
        self,
        image_bytes: bytes,
        question: str,
        *,
        system_prompt: str = DEFAULT_SCREEN_SYSTEM_PROMPT,
        max_tokens: int = 512,
    ) -> VisionAnalysisResult:
        """Compress single image cleanly and run multimodal completion via Groq Vision."""
        return await self.analyze_images(
            [image_bytes],
            question,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )

    async def analyze_images(
        self,
        images: Sequence[bytes],
        question: str,
        *,
        system_prompt: str = DEFAULT_SCREEN_SYSTEM_PROMPT,
        max_tokens: int = 800,
        max_edge: int = 1280,
    ) -> VisionAnalysisResult:
        """Compress one or more images and run multimodal completion via Groq Vision."""
        if not self.is_configured:
            return VisionAnalysisResult(
                success=False,
                answer="",
                error_code="not_configured",
                error_message="Groq API key is not configured for vision analysis.",
            )

        if not images or len(images) > 4:
            return VisionAnalysisResult(
                success=False,
                answer="",
                error_code="invalid_image",
                error_message="Provide between 1 and 4 images for vision analysis.",
            )

        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": question.strip() or "Describe what is currently visible in this image.",
            }
        ]
        total_compressed = 0
        primary_w = 0
        primary_h = 0

        for idx, raw_bytes in enumerate(images):
            try:
                jpeg_bytes, meta = compress_image_for_vision(raw_bytes, max_edge=max_edge)
            except Exception as exc:  # noqa: BLE001
                return VisionAnalysisResult(
                    success=False,
                    answer="",
                    error_code="invalid_image",
                    error_message=f"Could not read or compress image #{idx + 1}: {exc}",
                )
            b64 = base64.b64encode(jpeg_bytes).decode("ascii")
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
            total_compressed += int(meta["compressed_bytes"])
            if idx == 0:
                primary_w = int(meta["width"])
                primary_h = int(meta["height"])

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_parts},
        ]

        t0 = time.perf_counter()
        last_error: tuple[str, str] | None = None
        for model_id in self._candidate_order():
            if self._available_models and model_id not in self._available_models:
                continue

            def _call(target_model: str = model_id) -> str:
                resp = self._client.chat.completions.create(
                    model=target_model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=max_tokens,
                )
                return str(resp.choices[0].message.content or "").strip()

            try:
                answer = await asyncio.to_thread(_call)
                self._active_model = model_id
                self._verified = True
                return VisionAnalysisResult(
                    success=True,
                    answer=answer or "No visual description was returned.",
                    model_used=model_id,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    width=primary_w,
                    height=primary_h,
                    compressed_bytes=total_compressed,
                )
            except NotFoundError as exc:
                last_error = ("model_unavailable", f"Vision model '{model_id}' unavailable: {exc}")
                continue
            except BadRequestError as exc:
                last_error = ("bad_request", f"Model '{model_id}' rejected image input: {exc}")
                continue
            except AuthenticationError as exc:
                return VisionAnalysisResult(
                    success=False,
                    answer="",
                    error_code="auth_error",
                    error_message=f"Groq authentication failed: {exc}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    width=primary_w,
                    height=primary_h,
                    compressed_bytes=total_compressed,
                )
            except RateLimitError as exc:
                return VisionAnalysisResult(
                    success=False,
                    answer="",
                    error_code="rate_limit",
                    error_message=f"Vision provider rate limit reached: {exc}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    width=primary_w,
                    height=primary_h,
                    compressed_bytes=total_compressed,
                )
            except (APITimeoutError, TimeoutError) as exc:
                return VisionAnalysisResult(
                    success=False,
                    answer="",
                    error_code="timeout",
                    error_message=f"Vision request timed out: {exc}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    width=primary_w,
                    height=primary_h,
                    compressed_bytes=total_compressed,
                )
            except (APIConnectionError, APIStatusError) as exc:
                last_error = ("network_error", f"Vision service error: {exc}")
                break

        code, msg = last_error or ("vision_unavailable", "No compatible vision model available.")
        return VisionAnalysisResult(
            success=False,
            answer="",
            error_code=code,
            error_message=msg,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            width=primary_w,
            height=primary_h,
            compressed_bytes=total_compressed,
        )
