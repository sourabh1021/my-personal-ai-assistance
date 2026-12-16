"""Phase 12 production configuration, path separation, runtime checks, and API key tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from config import Settings, resolve_user_data_root
from main import create_app
from runtime_checks import collect_runtime_checks


def test_production_paths_separate_user_data_from_install_dir(tmp_path: Path) -> None:
    install_dir = tmp_path / "ProgramFiles" / "JARVIS AI 3.0" / "resources"
    user_dir = tmp_path / "AppData" / "Roaming" / "JARVIS AI 3.0"
    install_dir.mkdir(parents=True)

    settings = Settings(
        env="production",
        app_root_raw=str(install_dir),
        user_data_dir_raw=str(user_dir),
        groq_api_key="",
    )

    assert settings.app_root == install_dir
    assert settings.user_data_root == user_dir
    assert settings.db_path == user_dir / "data" / "jarvis.db"
    assert settings.logs_dir == user_dir / "data" / "logs"
    assert settings.captures_dir == user_dir / "data" / "captures"
    assert settings.user_env_path == user_dir / ".env"

    # Read-only bundled model directories must stay inside install_dir
    assert settings.vad_model_path == install_dir / "data" / "models" / "vad" / "silero_vad.onnx"
    assert (
        settings.vosk_model_dir
        == install_dir / "data" / "models" / "vosk-model-small-en-us-0.15"
    )
    assert settings.vision_models_dir == install_dir / "data" / "models" / "vision"
    assert "null" in settings.cors_origins


def test_resolve_user_data_root_uses_appdata_in_production(
    monkeypatch, tmp_path: Path
) -> None:
    appdata = tmp_path / "Roaming"
    monkeypatch.setenv("APPDATA", str(appdata))
    resolved = resolve_user_data_root("production")
    assert resolved == appdata / "JARVIS AI 3.0"


def test_production_loads_api_key_from_user_env_file(tmp_path: Path) -> None:
    install_dir = tmp_path / "install"
    user_dir = tmp_path / "userData"
    install_dir.mkdir(parents=True)
    user_dir.mkdir(parents=True)
    fake_secret = "gsk_test_prod_secret_1234567890"
    (user_dir / ".env").write_text(f"GROQ_API_KEY={fake_secret}\n", encoding="utf-8")

    settings = Settings(
        env="production",
        app_root_raw=str(install_dir),
        user_data_dir_raw=str(user_dir),
        groq_api_key="",
    )
    assert settings.groq_api_key == fake_secret


def test_runtime_checks_degrade_gracefully_when_missing_models_and_key(tmp_path: Path) -> None:
    install_dir = tmp_path / "empty_install"
    user_dir = tmp_path / "clean_user"
    install_dir.mkdir(parents=True)

    settings = Settings(
        env="production",
        app_root_raw=str(install_dir),
        user_data_dir_raw=str(user_dir),
        groq_api_key="",
    )
    checks = collect_runtime_checks(settings)

    assert checks["env"] == "production"
    assert checks["app_version"] == "3.0.0"
    assert checks["user_data_writable"] is True
    assert checks["vad_model_present"] is False
    assert checks["vosk_model_present"] is False
    assert checks["vision_models_present"] is False
    assert checks["groq_api_key_configured"] is False
    assert len(checks["warnings"]) >= 4


def test_settings_patch_persists_and_masks_groq_api_key(tmp_path: Path) -> None:
    install_dir = tmp_path / "install"
    user_dir = tmp_path / "user"
    install_dir.mkdir(parents=True)
    settings = Settings(
        env="test",
        app_root_raw=str(install_dir),
        user_data_dir_raw=str(user_dir),
        db_path_raw=str(user_dir / "test.db"),
        captures_dir_raw=str(user_dir / "captures"),
        logs_dir_raw=str(user_dir / "logs"),
        groq_api_key="",
    )
    # Redirect user_env_path in test by temporarily swapping env to production after app create,
    # or patch container settings user_data_dir via monkeypatch; here verify masked API flow safely.
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert "runtime_checks" in health
        assert health["runtime_checks"]["groq_api_key_configured"] is False

        # Reject empty/multiline keys
        bad_resp = client.patch("/api/settings", json={"groq_api_key": "   "})
        assert bad_resp.status_code == 400

        # Persist to an isolated production env file under user_dir
        settings.env = "production"
        secret_val = "gsk_runtime_saved_key_987654"
        save_resp = client.patch("/api/settings", json={"groq_api_key": secret_val})
        assert save_resp.status_code == 200
        payload = save_resp.json()
        assert payload["groq_configured"] is True
        assert payload["groq_key_masked"] == "gsk_...7654"
        assert secret_val not in str(payload)
        assert (user_dir / ".env").exists()
        assert secret_val in (user_dir / ".env").read_text(encoding="utf-8")

        # Keep test fixture cleanup safe when app shuts down
        settings.env = "test"
