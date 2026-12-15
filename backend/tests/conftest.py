"""Shared pytest fixtures for JARVIS AI 3.0 backend tests."""

from pathlib import Path

import pytest

from config import Settings
from main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Isolated settings pointing all storage to temporary test directory."""
    return Settings(
        JARVIS_ENV="test",
        JARVIS_DB_PATH=str(tmp_path / "jarvis_test.db"),
        JARVIS_CAPTURES_DIR=str(tmp_path / "captures"),
        JARVIS_LOGS_DIR=str(tmp_path / "logs"),
    )


@pytest.fixture
def test_app(test_settings: Settings):
    """Create a FastAPI app configured with isolated test storage."""
    return create_app(test_settings)
