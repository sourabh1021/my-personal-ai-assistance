# JARVIS AI 3.0 — User Installation Guide

Welcome to **JARVIS AI 3.0** for Windows (x64).

---

## 1. System Requirements

- **Operating System:** Windows 11 (recommended) or Windows 10 (64-bit)
- **RAM:** 8 GB minimum (16 GB recommended)
- **Disk Space:** ~1.5 GB free for base installation + user data (additional ~9 GB only if installing the optional F5-TTS GPU voice pack)
- **Audio & Camera (Optional):** Working microphone for voice commands, speakers/headphones for TTS, webcam for vision features
- **Optional External Tools:**
  - **Groq API Key** (for cloud LLM chat, Groq Vision, and Whisper STT; local offline system tools remain available without a key)
  - **Tesseract OCR** (`C:\Program Files\Tesseract-OCR\tesseract.exe`) for offline screenshot/document OCR

---

## 2. Installing JARVIS AI 3.0

1. Run **`JARVIS-AI-3.0-Setup-3.0.0.exe`**.
   - If Windows SmartScreen warns about an unrecognized publisher on an unsigned local build, click **More info → Run anyway**.
2. Choose your preferred installation directory (default: per-user `LocalAppData\Programs\JARVIS AI 3.0`).
3. Complete the setup wizard. The installer creates:
   - Desktop shortcut: **JARVIS AI 3.0**
   - Start Menu shortcut: **JARVIS AI 3.0**
   - Uninstaller: **Uninstall JARVIS AI 3.0.exe**

---

## 3. First Launch & API Key Configuration

1. Launch **JARVIS AI 3.0** from the Desktop or Start Menu shortcut.
2. Wait a few seconds for the local backend service (`jarvis-backend.exe`) to connect (indicated in the top status bar).
3. Open **Settings → AI Configuration**:
   - Under **Groq API Key**, paste your `gsk_...` key and click **Save API Key**.
   - Click **Verify Groq Connection** to confirm access to `openai/gpt-oss-120b` / `openai/gpt-oss-20b`.
4. (Optional) Power users can also manage `.env` manually at:
   `%APPDATA%\JARVIS AI 3.0\.env`  
   See `resources\.env.production.example` in your install directory for supported variable names.

---

## 4. Where Your Data Is Stored

All user data stays outside the installation folder inside:
`%APPDATA%\JARVIS AI 3.0\`

- `data\jarvis.db` — Conversations, memories, tasks, reminders, notes, calendar events, and preferences
- `data\captures\` — Saved screenshots and vision captures (consent-governed)
- `data\logs\` — Electron (`electron-main.log`) and backend logs
- `.env` — Locally saved API key and optional overrides

---

## 5. Optional F5-TTS Neural Voice Pack (`voice_lab`)

To enable local CUDA neural voice synthesis (`JARVIS_SHAAN`), place a configured `voice_lab` Python environment at either:
- `%LOCALAPPDATA%\JARVIS AI 3.0\voice_lab\.venv\Scripts\python.exe`, or
- Custom directory referenced by environment variable `JARVIS_VOICE_LAB_DIR`.

Without `voice_lab`, JARVIS automatically uses Windows SAPI5 and Edge TTS Hindi (`hi-IN-MadhurNeural`).

---

## 6. Upgrading & Uninstalling

- **Upgrading:** Uninstall the previous version via Windows **Installed apps** (or `Uninstall JARVIS AI 3.0.exe`), or follow the interactive setup wizard prompts. Your `%APPDATA%\JARVIS AI 3.0` database and settings are preserved automatically (`deleteAppDataOnUninstall: false`).
- **Uninstalling:** Run **Uninstall JARVIS AI 3.0** from Windows Settings → Apps or the installation folder. To erase personal data as well, delete `%APPDATA%\JARVIS AI 3.0` manually afterward.
