"""Regression tests for Groq chat model config priority, deprecation migration, and fallback."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from groq import AuthenticationError, NotFoundError

from ai_engine.groq_client import AIServiceError, GroqClient
from ai_engine.model_config import (
    DEPRECATED_CHAT_MODELS,
    FALLBACK_CHAT_MODEL,
    PRIMARY_CHAT_MODEL,
    resolve_chat_model_config,
)
from config import Settings
from container import build_container
from main import create_app
from memory.database import Database, run_migrations


def _resp(status: int) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )


def test_default_settings_use_gpt_oss_and_preserve_whisper_stt(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("JARVIS_GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("JARVIS_GROQ_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)

    s = Settings(_env_file=None, JARVIS_ENV="test", JARVIS_DB_PATH=str(tmp_path / "t.db"))
    assert s.groq_model == PRIMARY_CHAT_MODEL == "openai/gpt-oss-120b"
    assert s.groq_fallback_model == FALLBACK_CHAT_MODEL == "openai/gpt-oss-20b"
    assert s.groq_model not in DEPRECATED_CHAT_MODELS
    assert s.groq_fallback_model not in DEPRECATED_CHAT_MODELS
    assert s.stt_primary_model == "whisper-large-v3"
    assert s.stt_secondary_model == "whisper-large-v3-turbo"


def test_env_aliases_respected_and_deprecated_env_migrated(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "llama-3.3-70b-versatile")

    s = Settings(_env_file=None, JARVIS_ENV="test", JARVIS_DB_PATH=str(tmp_path / "env.db"))
    assert s.groq_model == "openai/gpt-oss-20b"
    assert s.groq_fallback_model == "openai/gpt-oss-20b"
    assert any("llama-3.3-70b-versatile" in note for note in s.model_migration_notices)


def test_configuration_priority_order() -> None:
    resolved = resolve_chat_model_config(
        explicit_primary="openai/gpt-oss-20b",
        persisted_primary="openai/gpt-oss-120b",
        env_primary="openai/gpt-oss-120b",
    )
    assert resolved.primary_model == "openai/gpt-oss-20b"
    assert resolved.primary_source == "user_selection"

    # Deprecated explicit value must not override valid persisted/env setting.
    resolved_dep = resolve_chat_model_config(
        explicit_primary="llama-3.3-70b-versatile",
        persisted_primary="openai/gpt-oss-120b",
        env_primary="openai/gpt-oss-20b",
    )
    assert resolved_dep.primary_model == "openai/gpt-oss-120b"
    assert resolved_dep.primary_source == "persisted_setting"
    assert any("llama-3.3-70b-versatile" in m for m in resolved_dep.migrations)


async def test_persisted_deprecated_db_models_migrated_and_not_restored(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "migrate.db"
    db = Database(db_path)
    await run_migrations(db)
    await db.set_user_setting("groq_model", "llama-3.3-70b-versatile")
    await db.set_user_setting("groq_fallback_model", "llama-3.1-8b-instant")
    await db.dispose()

    monkeypatch.delenv("JARVIS_GROQ_MODEL", raising=False)
    monkeypatch.delenv("JARVIS_GROQ_FALLBACK_MODEL", raising=False)

    s = Settings(
        _env_file=None,
        JARVIS_ENV="test",
        JARVIS_DB_PATH=str(db_path),
        JARVIS_CAPTURES_DIR=str(tmp_path / "cap"),
        JARVIS_LOGS_DIR=str(tmp_path / "logs"),
    )
    c1 = await build_container(s)
    try:
        assert c1.groq_client.preferred_model == "openai/gpt-oss-120b"
        assert c1.groq_client.fallback_model == "openai/gpt-oss-20b"
        assert len(c1.groq_client.migration_notices) == 2
        assert await c1.database.get_user_setting("groq_model") == "openai/gpt-oss-120b"
        assert await c1.database.get_user_setting("groq_fallback_model") == "openai/gpt-oss-20b"
    finally:
        await c1.voice_manager.shutdown()
        await c1.database.dispose()

    # Restart simulation: deprecated model does not return.
    c2 = await build_container(s)
    try:
        assert c2.groq_client.preferred_model == "openai/gpt-oss-120b"
        assert c2.groq_client.fallback_model == "openai/gpt-oss-20b"
    finally:
        await c2.voice_manager.shutdown()
        await c2.database.dispose()


async def test_model_not_found_switches_to_fallback_and_never_retries_repeatedly() -> None:
    calls: list[str] = []

    class _NotFoundPrimaryGroq:
        def __init__(self) -> None:
            self.models = SimpleNamespace(list=self._list)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _list(self):
            return SimpleNamespace(data=[SimpleNamespace(id="openai/gpt-oss-20b")])

        async def _create(self, **kwargs):
            m = kwargs["model"]
            calls.append(m)
            if m == "openai/gpt-oss-120b":
                raise NotFoundError(
                    "model_not_found",
                    response=_resp(404),
                    body={"error": {"code": "model_not_found", "message": "deprecated"}},
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Fallback response"))]
            )

    client = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: _NotFoundPrimaryGroq(),
    )

    reply1, used1 = await client.chat_completion([{"role": "user", "content": "Hi"}])
    assert reply1 == "Fallback response"
    assert used1 == "openai/gpt-oss-20b"
    assert client.active_model == "openai/gpt-oss-20b"
    assert "openai/gpt-oss-120b" in client.unavailable_models
    assert client.last_model_error is not None
    assert "openai/gpt-oss-20b" in client.last_model_error

    # Second call must go straight to fallback without retrying unavailable primary.
    calls.clear()
    reply2, used2 = await client.chat_completion([{"role": "user", "content": "Again"}])
    assert reply2 == "Fallback response"
    assert used2 == "openai/gpt-oss-20b"
    assert calls == ["openai/gpt-oss-20b"]


async def test_model_not_found_distinct_from_auth_error_and_settings_api(tmp_path: Path) -> None:
    class _All404Groq:
        def __init__(self) -> None:
            self.models = SimpleNamespace(list=self._list)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _list(self):
            return SimpleNamespace(data=[])

        async def _create(self, **_kwargs):
            raise NotFoundError("model_not_found", response=_resp(404), body=None)

    c_404 = GroqClient(
        api_key="gsk_test_key",
        preferred_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        client_factory=lambda **_: _All404Groq(),
    )
    with pytest.raises(AIServiceError) as exc_404:
        await c_404.chat_completion([{"role": "user", "content": "test"}])
    assert exc_404.value.error_code == "model_unavailable"

    class _Auth401Groq(_All404Groq):
        async def _list(self):
            raise AuthenticationError("invalid key", response=_resp(401), body=None)

        async def _create(self, **_kwargs):
            raise AuthenticationError("invalid key", response=_resp(401), body=None)

    c_401 = GroqClient(api_key="gsk_test_key", client_factory=lambda **_: _Auth401Groq())
    ver_401 = await c_401.verify_models()
    assert ver_401.error_code == "auth_error"

    settings = Settings(
        _env_file=None,
        JARVIS_ENV="test",
        JARVIS_DB_PATH=str(tmp_path / "api.db"),
        JARVIS_CAPTURES_DIR=str(tmp_path / "cap"),
        JARVIS_LOGS_DIR=str(tmp_path / "logs"),
    )
    app = create_app(settings)
    with TestClient(app) as tc:
        bad = tc.patch("/api/settings", json={"groq_model": "llama-3.3-70b-versatile"})
        assert bad.status_code == 400

        ok = tc.patch(
            "/api/settings",
            json={
                "groq_model": "openai/gpt-oss-20b",
                "groq_fallback_model": "openai/gpt-oss-120b",
            },
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["groq_model"] == "openai/gpt-oss-20b"
        assert data["groq_fallback_model"] == "openai/gpt-oss-120b"
        assert data["stt_primary_model"] == "whisper-large-v3"
        assert data["stt_secondary_model"] == "whisper-large-v3-turbo"
