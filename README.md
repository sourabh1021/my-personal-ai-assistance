# JARVIS AI 3.0

**JARVIS AI 3.0** is a modular Windows desktop AI assistant built with **Electron + React + Vite + TypeScript** and a **Python + FastAPI + SQLite** backend.

## Current Status: Phase 1 — Foundation

- [x] Electron desktop shell with frameless custom title bar, app icon, context isolation, and Python backend lifecycle management
- [x] FastAPI backend with `/api/health`, `/api/settings`, `/api/assistant/*`, and `/ws` real-time WebSocket gateway
- [x] SQLite persistence with WAL mode and versioned migrations
- [x] 10-page React navigation shell and 7-state JARVIS avatar synced with backend state
- [x] Automated `pytest` and `vitest` test suites

## Running in Development

```powershell
# 1. Backend virtual environment (one-time)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Frontend + Electron dependencies (one-time)
cd frontend
npm install

# 3. Launch Desktop App (starts Vite + Electron, which spawns FastAPI automatically)
cd ..
.\scripts\dev.ps1
```

Or build and launch the production desktop bundle:

```bat
run_jarvis.bat
```

## Automated Tests

```powershell
# Backend lint + tests
.\.venv\Scripts\ruff.exe check backend
.\.venv\Scripts\pytest.exe -v

# Frontend tests + TypeScript + Vite + Electron builds
cd frontend
npm test
npm run build
npm run build:electron
```
