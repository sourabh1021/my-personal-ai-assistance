# JARVIS AI 3.0 — Phase 12 Known Issues & Operational Notes

**Version:** 3.0.0  
**Last Updated:** 2026-12-16

---

## 1. Optional F5-TTS Neural Voice Pack (`voice_lab`) Not Bundled in Base Installer

- **Details:** `voice_lab/` contains ~8.78 GB (`8775.28 MB`) of PyTorch CUDA and HuggingFace model files (`JARVIS_SHAAN` voice cloning on RTX 4060 GPU). Bundling it directly into the NSIS installer would bloat the installer beyond practical Windows distribution limits (~9+ GB).
- **Impact:** Out of the box on a clean machine without `voice_lab`, JARVIS cleanly falls back to Windows SAPI5 (English/Hinglish) and Edge TTS (`hi-IN-MadhurNeural` for Devanagari Hindi when online).
- **Mitigation:** `f5_tts_provider.py` and `runtime_checks.py` automatically detect an external `voice_lab` pack at `%LOCALAPPDATA%\JARVIS AI 3.0\voice_lab`, `<install>\resources\voice_lab`, or `JARVIS_VOICE_LAB_DIR`.

---

## 2. Unsigned Installer & Executables (Windows SmartScreen)

- **Details:** No Authenticode code-signing certificate is configured during packaging (`no code signing certificate configured, signing is skipped`).
- **Impact:** Windows Defender SmartScreen may display an "Unknown publisher" warning when first running `JARVIS-AI-3.0-Setup-3.0.0.exe`.
- **Mitigation:** Select **More info → Run anyway** on verified local builds, or sign the installer with an organization Authenticode certificate prior to public distribution.

---

## 3. Silent `/S` Installer Re-Run Over Existing Install

- **Details:** In unattended test `task-2848`, running `JARVIS-AI-3.0-Setup-3.0.0.exe /S /D=...` silently a second time over an already-installed directory hung (`EXIT=TIMEOUT_PROMPT`) due to NSIS attended (`oneClick: false`) existing-install handling.
- **Impact:** Unattended/scripted upgrade over an existing installation should uninstall the prior version first (`Uninstall JARVIS AI 3.0.exe /S`), whereas interactive users can follow the attended GUI installer prompts.

---

## 4. Tesseract OCR External Binary Dependency

- **Details:** Document and screenshot OCR leverages local Tesseract OCR when installed on the host OS (`C:\Program Files\Tesseract-OCR\tesseract.exe` or `TESSERACT_CMD`).
- **Impact:** If Tesseract OCR is not installed on a fresh Windows PC, OCR-specific actions report unavailability while Groq Vision multimodal analysis continues working when `GROQ_API_KEY` is configured.

---

## 5. Sandbox / IDE `ELECTRON_RUN_AS_NODE` Inheritance

- **Details:** Running `JARVIS AI 3.0.exe` from an Electron-hosted developer terminal where `ELECTRON_RUN_AS_NODE=1` is set in environment variables causes the Electron binary to start in Node.js CLI mode and exit immediately (`code 0`) instead of launching the desktop window.
- **Impact:** Normal Windows Explorer / Desktop / Start Menu launches are unaffected. Automated test scripts launched from Electron terminals must unset `ELECTRON_RUN_AS_NODE`.

---

## 6. Interactive Desktop Hardware Tests Pending User Sign-Off

- While live F5-TTS synthesis, Groq cloud verification, microphone array detection, PyInstaller EXE startup, and silent NSIS install/uninstall were all executed and observed, an interactive human user walkthrough of:
  1. First-run Settings API key save on an unconnected clean profile,
  2. Live microphone voice round-trip (`"Hey Jarvis"` / `"Open Chrome"` / Hinglish commands) in the packaged window, and
  3. Visual confirmation of a native Windows Action Center reminder toast notification
  should be confirmed interactively after installing via the GUI wizard.
