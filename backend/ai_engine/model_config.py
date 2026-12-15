"""Centralized Groq chat model policy, priority resolution, and deprecation migration."""

from __future__ import annotations

from dataclasses import dataclass, field

PRIMARY_CHAT_MODEL = "openai/gpt-oss-120b"
FALLBACK_CHAT_MODEL = "openai/gpt-oss-20b"

APPROVED_CHAT_MODELS: tuple[str, ...] = (
    PRIMARY_CHAT_MODEL,
    FALLBACK_CHAT_MODEL,
)

DEPRECATED_CHAT_MODELS: frozenset[str] = frozenset(
    {
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "llama-3.1-70b-versatile",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
        "gemma-7b-it",
    }
)


def is_deprecated_chat_model(model_id: str | None) -> bool:
    """Return True if *model_id* is a known deprecated/decommissioned Groq chat model."""
    cleaned = (model_id or "").strip().lower()
    return cleaned in DEPRECATED_CHAT_MODELS


def is_valid_chat_model(model_id: str | None) -> bool:
    """Return True when *model_id* is non-empty and not in the deprecated list."""
    cleaned = (model_id or "").strip()
    return bool(cleaned) and not is_deprecated_chat_model(cleaned)


@dataclass(frozen=True, slots=True)
class ResolvedChatModelConfig:
    """Resolved chat model settings plus any deprecation/migration notices."""

    primary_model: str
    fallback_model: str
    migrations: tuple[str, ...] = field(default_factory=tuple)
    primary_source: str = "default"
    fallback_source: str = "default"
    persisted_primary_needs_migration: bool = False
    persisted_fallback_needs_migration: bool = False


def resolve_chat_model_config(
    *,
    explicit_primary: str | None = None,
    explicit_fallback: str | None = None,
    persisted_primary: str | None = None,
    persisted_fallback: str | None = None,
    env_primary: str | None = None,
    env_fallback: str | None = None,
) -> ResolvedChatModelConfig:
    """Resolve chat model settings with strict priority and safe deprecation migration.

    Priority order:
    1. Explicit valid user-selected model.
    2. Valid persisted user model setting.
    3. Valid ``.env`` / runtime settings model.
    4. Safe default (``openai/gpt-oss-120b`` primary, ``openai/gpt-oss-20b`` fallback).
    """
    migrations: list[str] = []

    def _pick(
        tiers: list[tuple[str, str | None]],
        safe_default: str,
        role_label: str,
    ) -> tuple[str, str]:
        for source_name, candidate in tiers:
            raw = (candidate or "").strip()
            if not raw:
                continue
            if is_deprecated_chat_model(raw):
                migrations.append(
                    f"Deprecated {role_label} model '{raw}' from {source_name} "
                    f"was migrated to '{safe_default}'."
                )
                continue
            return raw, source_name
        return safe_default, "default"

    primary, primary_source = _pick(
        [
            ("user_selection", explicit_primary),
            ("persisted_setting", persisted_primary),
            ("env", env_primary),
        ],
        PRIMARY_CHAT_MODEL,
        "primary",
    )

    fallback, fallback_source = _pick(
        [
            ("user_selection", explicit_fallback),
            ("persisted_setting", persisted_fallback),
            ("env", env_fallback),
        ],
        FALLBACK_CHAT_MODEL,
        "fallback",
    )

    persisted_primary_migrated = is_deprecated_chat_model(persisted_primary)
    persisted_fallback_migrated = is_deprecated_chat_model(persisted_fallback)

    return ResolvedChatModelConfig(
        primary_model=primary,
        fallback_model=fallback,
        migrations=tuple(migrations),
        primary_source=primary_source,
        fallback_source=fallback_source,
        persisted_primary_needs_migration=persisted_primary_migrated,
        persisted_fallback_needs_migration=persisted_fallback_migrated,
    )
