# JARVIS AI 3.0 — Phase 12 Installation Report

**Date:** 2026-12-16  
**Version:** 3.0.0  
**Target Platform:** Windows 11 (x64)  
**Installer Artifact:** `frontend/release/JARVIS-AI-3.0-Setup-3.0.0.exe` (`432.04 MB`)

---

## 1. Packaging Architecture

JARVIS AI 3.0 is packaged as an Electron + NSIS desktop installer containing a frozen Python FastAPI backend (`jarvis-backend.exe`), bundled local AI models, and static frontend assets:

| Component | Source / Tooling | Packaged Location | Size / Details |
|---|---|---|---|
| Desktop Shell & UI | Electron `33.2.1` + React/Vite + `electron-builder` `26.18.0` | `JARVIS AI 3.0.exe` + `resources/app.asar` | Compiled `frontend/dist` & `frontend/dist-electron` |
| Python Backend Runtime | PyInstaller `6.22.3` (`--onedir`, `backend/server_entry.py`) | `resources/backend/jarvis-backend.exe` | Self-contained; no `.venv` or global Python required |
| Bundled Local Models | `data/models/` (`extraResources`) | `resources/data/models/` | `147.61 MB` total (VAD `2.1 MB`, Vision ONNX `77.89 MB`, Vosk `67.61 MB`) |
| Voice Reference Assets | `assets/` (`extraResources`) | `resources/assets/` | `shaan-audio.mp3` reference clip |
| Production Env Template | `.env.production.example` | `resources/.env.production.example` | Reference keys only; zero secrets |
| Persistent User Data | Runtime `%APPDATA%\JARVIS AI 3.0` | Outside install directory | SQLite `data/jarvis.db`, `data/captures/`, `data/logs/`, optional `.env` |

### Security & Privacy Isolation
- `.env` and `data/jarvis.db` are **never** copied into `win-unpacked` or the NSIS installer (`LEAKS_COUNT=0`, `INSTALL_LEAKS=0`).
- Secrets added via **Settings → AI Configuration → Save API Key** are written exclusively to `%APPDATA%\JARVIS AI 3.0\.env` (`settings.user_env_path`) and masked in API/UI responses (`_mask_secret`).
- `deleteAppDataOnUninstall` is set to `false` so uninstallation preserves user memories, tasks, reminders, and local configuration unless deleted intentionally by the user.

---

## 2. NSIS Installer Configuration (`frontend/package.json`)

- **App ID:** `com.jarvis.ai.v3`
- **Product Name:** `JARVIS AI 3.0`
- **Version:** `3.0.0`
- **Installer Mode:** Attended NSIS wizard (`oneClick: false`, `perMachine: false`, `allowToChangeInstallationDirectory: true`, `allowElevation: true`)
- **Shortcuts:** Desktop (`JARVIS AI 3.0.lnk`) and Start Menu (`Programs\JARVIS AI 3.0.lnk`)
- **Icon:** Multi-resolution `frontend/electron/assets/icon.ico` (`256x256` max frame)
- **Uninstaller:** `Uninstall JARVIS AI 3.0.exe`

---

## 3. Observed Installation, Launch & Uninstallation Verification

### 3.1 Standalone Packaged Backend Check (`jarvis-backend.exe`)
- Executed frozen `frontend\resources-backend\jarvis-backend.exe --host 127.0.0.1 --port 8123` with `JARVIS_ENV=production` and isolated `JARVIS_USER_DATA_DIR`:
  - `GET /api/health` -> `200 OK`, `env=production`, `version=3.0.0`, `database=true` inside isolated temp directory, `vad_model_present=true`, `vosk_model_present=true`, `vision_models_present=true`, `audio_input_devices_count=5`, `groq_api_key_configured=false` with graceful warning (`"GROQ_API_KEY is not configured; local offline tools remain active cleanly."`).

### 3.2 Clean NSIS Install -> First Launch -> Uninstall (`task-2835`)
- **Command:** Silent NSIS install (`JARVIS-AI-3.0-Setup-3.0.0.exe /S /D=D:\python\jarvis 3.0\build\jarvis-install-test`) with isolated `JARVIS_USER_DATA_DIR` and `ELECTRON_RUN_AS_NODE` cleared:
  - `INSTALL_EXIT=0`
  - `EXE_EXISTS=True`, `BACKEND_EXISTS=True`, `UNINST_EXISTS=True`
  - `DESKTOP_SHORTCUT=True`, `STARTMENU_SHORTCUT=True`
  - `INSTALL_LEAKS=0` (no `.env` or `*.db` inside installation folder)
  - `LAUNCH1_HEALTH=True` (`ENV=production`, `VERSION=3.0.0`, `TOOLS_COUNT=75`, `FILES_FOLDERS_OK=True`, WebSocket `/ws` connected)
  - `ORPHAN_BACKEND_1=0` after window close (`jarvis-backend.exe` stopped cleanly)
  - `ELECTRON_MAIN_LOG_EXISTS=True`, `USERDATA_DB_EXISTS=True`
  - `UNINSTALL_EXIT=0`, `EXE_AFTER_UNINSTALL=False`, `DESKTOP_AFTER_UNINSTALL=False`, `STARTMENU_AFTER_UNINSTALL=False`, `USERDATA_PRESERVED_ON_UNINSTALL=True`
  - *Note:* In the combined run `task-2835`, the immediate second launch check (`LAUNCH2_HEALTH`) reported `False`; a dedicated restart test was immediately performed to isolate restart behavior (see Section 3.3).

### 3.3 Targeted Packaged Restart Persistence Check (`task-2844`)
- Tested `frontend\release\win-unpacked\JARVIS AI 3.0.exe` across two sequential launches against an isolated `JARVIS_USER_DATA_DIR`:
  - `LAUNCH1_OK=True` (`2.51s` from spawn to backend health `ok`; `WS_RECV` reported `connection.ready` with startup greeting state `speaking`)
  - Created persistent task via `POST /api/productivity/tasks` (`CREATED_KEYS=success,implemented,message,data`)
  - Closed Electron cleanly (`ORPHAN1=0`)
  - `LAUNCH2_OK=True` (`2.39s` from spawn to backend health `ok`)
  - Verified task persistence after restart: `TASKS_AFTER_RESTART_COUNT=1`, `MATCH=1`
  - Closed Electron cleanly (`ORPHAN2=0`)

### 3.4 Silent Upgrade Re-Run Check (`task-2848`)
- `INSTALL1_EXIT=0` succeeded.
- Re-running `JARVIS-AI-3.0-Setup-3.0.0.exe /S /D=...` over an existing installation timed out at `UPGRADE_SILENT_FINISHED=False` (`EXIT=TIMEOUT_PROMPT`) due to NSIS `oneClick: false` interactive prompt handling during silent overwrite. Uninstalling first or running the interactive setup wizard is recommended when upgrading.
