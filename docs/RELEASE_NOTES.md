# JARVIS AI 3.0 — Release Notes (v3.0.0)

**Release Date:** 2026-12-16  
**Platform:** Windows 11 / Windows 10 (64-bit, x64)  
**Package:** `JARVIS-AI-3.0-Setup-3.0.0.exe`

---

## Highlights

- **Standalone Windows Desktop Installer:** Full NSIS setup wizard (`oneClick: false`) with custom installation directory support, Desktop and Start Menu shortcuts, application icon, and Windows uninstaller (`Uninstall JARVIS AI 3.0.exe`).
- **Zero-Venv Packaged Backend:** Python `3.12` + FastAPI + SQLAlchemy backend compiled via PyInstaller into `resources/backend/jarvis-backend.exe` with local Silero VAD ONNX, Vosk offline wake-word model, and Vision ONNX models bundled cleanly (`147.61 MB`).
- **Clean User Data Separation:** Database (`jarvis.db`), captures, logs, and user `.env` secrets are stored in `%APPDATA%\JARVIS AI 3.0`—strictly outside the installation directory—and preserved across uninstallation (`deleteAppDataOnUninstall: false`).
- **In-App Groq API Key Setup:** Fresh installations without a pre-existing `.env` can enter and save a Groq API key directly in **Settings → AI Configuration**, persisting locally without reinstalling.
- **Startup Diagnostics & Graceful Fallback:** `/api/health` exposes structured `runtime_checks` for storage writability, local AI model presence, microphone count, optional F5-TTS runtime, and Tesseract availability.

---

## Core Assistant Capabilities Included

- **Multilingual Voice & Chat:** English, Hindi (Devanagari), and Romanized Hinglish via Groq Whisper (`whisper-large-v3` / `whisper-large-v3-turbo`), Groq LLMs (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`), F5-TTS (`JARVIS_SHAAN` when optional `voice_lab` is present), Edge TTS Hindi (`hi-IN-MadhurNeural`), and Windows SAPI5 fallback.
- **3D Interactive Avatar:** Real-time viseme lip-sync, gesture animations, and backend state synchronization.
- **Windows System & Automation Control:** Master volume, mute/unmute, display brightness, battery/CPU/RAM/Wi-Fi/Bluetooth status, safe app/browser/media control, file search with ordinal contextual selection, and risk-tiered confirmation gating.
- **Personal Productivity Suite:** Persistent SQLite tasks, timezone-aware recurring reminders with recovery, notes, calendar events, focus/Pomodoro timer, daily planning/briefing, and native Windows toast alerts.
- **Vision & Document Intelligence:** Screen capture, webcam analysis, Vision Q&A, image comparison, ONNX object/scene/face detection, and Tesseract OCR / PDF summarization.
