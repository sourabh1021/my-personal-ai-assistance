"""Runtime dependency & configuration preflight checks for dev and packaged production."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from config import Settings
from voice.speech_to_text import list_input_devices

logger = logging.getLogger("jarvis.runtime")


def _check_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def collect_runtime_checks(settings: Settings) -> dict[str, Any]:
    """Collect structured runtime readiness & missing-dependency warnings without failing boot."""
    warnings: list[str] = []

    user_data_writable = _check_dir_writable(settings.db_path.parent)
    if not user_data_writable:
        warnings.append(f"User data directory is not writable: {settings.db_path.parent}")

    vad_ok = settings.vad_model_path.exists()
    if not vad_ok:
        warnings.append(f"Silero VAD model missing at {settings.vad_model_path}")

    vosk_ok = settings.vosk_model_dir.exists()
    if not vosk_ok:
        warnings.append(f"Vosk wake-word model missing at {settings.vosk_model_dir}")

    vision_ok = settings.vision_models_dir.exists()
    if not vision_ok:
        warnings.append(f"Vision ONNX models missing at {settings.vision_models_dir}")

    groq_configured = bool(settings.groq_api_key.strip())
    if not groq_configured:
        warnings.append(
            "GROQ_API_KEY is not configured; local offline tools remain active cleanly."
        )

    try:
        mic_count = len(list_input_devices())
    except Exception:  # noqa: BLE001
        mic_count = 0

    f5_python = _resolve_optional_f5_python(settings.app_root)
    f5_ok = f5_python is not None and f5_python.exists()
    tess_path = settings.resolved_tesseract_cmd
    tess_ok = bool(tess_path and tess_path.exists())

    return {
        "env": settings.env,
        "app_version": settings.app_version,
        "app_root": str(settings.app_root),
        "user_data_dir": str(settings.user_data_root),
        "user_data_writable": user_data_writable,
        "vad_model_present": vad_ok,
        "vosk_model_present": vosk_ok,
        "vision_models_present": vision_ok,
        "groq_api_key_configured": groq_configured,
        "audio_input_devices_count": mic_count,
        "f5_tts_runtime_present": f5_ok,
        "tesseract_available": tess_ok,
        "warnings": warnings,
    }


def _resolve_optional_f5_python(app_root: Path) -> Path | None:
    env_dir = os.environ.get("JARVIS_VOICE_LAB_DIR", "").strip()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    candidates = [
        Path(env_dir) / ".venv" / "Scripts" / "python.exe" if env_dir else None,
        app_root / "voice_lab" / ".venv" / "Scripts" / "python.exe",
        (
            Path(local_app) / "JARVIS AI 3.0" / "voice_lab" / ".venv" / "Scripts" / "python.exe"
            if local_app
            else None
        ),
    ]
    for cand in candidates:
        if cand is not None and cand.exists():
            return cand
    return None
