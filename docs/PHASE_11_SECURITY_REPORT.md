# JARVIS AI 3.0 — Phase 11 Security & Permission Hardening Report

**Workspace:** `D:\python\jarvis 3.0`  
**Date:** 2026-12-16

---

## 1. Unified Permission & Risk Architecture (`backend/security/permissions.py` & `backend/ai_engine/tool_registry.py`)

All executable tools (`75` registered tools) flow through `ActionPlanner.validate_plan()` -> `ToolRegistry.execute()` -> `PermissionManager.evaluate()` -> `AuditLogger.record()`. No LLM output or REST automation endpoint bypasses `ToolRegistry`.

| Risk Category | `PermissionManager` Tier | Representative Tools | Enforcement |
|---|---|---|---|
| **Category A — Low Risk (Read / Query / Safe Navigation)** | `RiskLevel.READ_ONLY` (`PolicyAction.ALLOW`) & Safe `LOW` queries | `get_current_time`, `get_current_date`, `memory_retrieve`, `file_search`, `battery_status`, `cpu_status`, `ram_status`, `disk_status`, `system_info`, `wifi_status`, `wifi_list`, `bluetooth_status`, `bluetooth_list`, `process_list`, `active_application`, `volume_status`, `visual_context_retrieve`, `visual_context_search`, `webcam_stop`, `task_manage(view)`, `reminder_manage(view)` | Executes immediately without repeated confirmation dialogs; still validated by Pydantic schemas (`extra="forbid"`). |
| **Category B — Moderate Risk (Reversible / State-Changing / Cloud Vision)** | `RiskLevel.LOW` (`ALLOW`) or `RiskLevel.SENSITIVE` (`ASK` where configured) | **Reversible local (`LOW`):** `brightness_control`, `media_control` (volume/mute/playback), `window_control`, `wifi_enable`, `bluetooth_enable`, `task_manage`, `reminder_manage`, `note_manage`, `calendar_manage`, `focus_manage`, `preference_manage`, `email_draft`, `open_app`, `open_platform`, `google_search`. **Sensitive (`ASK`):** `wifi_control` (disconnect/disable), `bluetooth_control` (disable/disconnect), `screenshot_capture`, `image_analyze`, `ocr_extract`, `document_analyze`, `image_*`, `object_*`, `scene_recognize`, `camera_capture`, `face_detect`, `memory_save` (consent required). | Reversible controls execute cleanly; `SENSITIVE` tools require `user_confirmed=True` or user opt-in policy (`PolicyAction.ALLOW` for vision toggle). |
| **Category C — High Risk / Destructive / Restricted** | `RiskLevel.CRITICAL` / `RiskLevel.SENSITIVE` (`ASK`) & Planner `FORBIDDEN_TOOL_PATTERNS` (`DENY` / Blocked) | **Explicit Confirmation (`ASK`):** `file_delete`, `power_action` (sleep/restart/shutdown), `process_close`, `task_delete`, `reminder_delete`, `note_delete`, `calendar_delete`, `schedule_apply`, `email_send`, `memory_delete`, `system_control`. **Blocked Always:** `exec_shell`, `shell`, `powershell`, `exec`, `eval`, `subprocess`, `arbitrary`, `raw_cmd` (or any unregistered tool name). | Unconfirmed calls raise `PermissionDeniedError` (HTTP `403`). Forbidden/unknown tools are rejected at both `ActionPlanner` (`PlanValidationError`) and `ToolRegistry` (`PermissionDeniedError`) and recorded as `"blocked"`. |

---

## 2. Phase 11 Security Hardening Applied

### A. Confirmation Binding, Expiry & Non-Replay (`backend/ai_engine/conversation.py`)
- `_pending_confirmation` now binds strictly to `{conversation_id, content, tool_name, arguments, expires_at}`.
- Saying `"Yes"` from a **different** `conversation_id` never triggers another conversation's pending action.
- Saying `"Yes"` after timeout (`time.monotonic() > expires_at`) clears the pending token immediately and returns `action_status="confirmation_expired"` (`"That confirmation request expired. Please ask again if you still want it run."`) rather than falling through unpredictably.
- Repeated `"Yes"` after single-use execution cannot replay the deletion or action.
- Exact `tool_name` and validated `tool_args` match is enforced before honoring `effective_confirmed=True`.

### B. Protected Path Deletion Guard (`backend/automation/file_manager.py`)
- `FileManager.delete_path()` now rejects protected/credential paths **even when `user_confirmed=True`** (`PermissionDeniedError`), covering:
  - `is_sensitive_path(path)`: `.ssh`, `.gnupg`, `.aws`, `.kube`, `credentials`, `.env`, `id_rsa`, `id_ed25519`.
  - Protected system/database markers: `\windows\`, `\program files`, `jarvis.db`, `.sqlite`.
  - Non-file directories (`"Refusing recursive directory deletion for safety."`).

### C. Upload Validation, Secrets & Audit Logging
- **Document & Image Uploads (`backend/vision/documents.py`, `image_understanding.py`):** Enforce extension allowlists, MIME/magic-byte validation (`detect_file_kind`), `20 MB` doc / `15 MB` image size limits, `25` max PDF pages, `12,000 px` image dimension limit, and never leak host paths.
- **Secret Masking & Preference/Notification Filtering:**
  - `/api/settings` masks `groq_api_key` via `_mask_secret()` and never exposes `.env` contents.
  - `PersonalContextService` rejects preference keys/values matching `_SECRET_PATTERN` (`password`, `pin`, `api_key`, `token`, `otp`, `cvv`, `credit_card`).
  - `NotificationService` redacts secret assignments (`password=...` -> `[REDACTED]`) before persistence/broadcast, and Electron logs only `title_len`.
- **SQLite Immutable Auditing (`backend/security/audit_log.py`):** Every tool call, denial, schema rejection, and unknown tool block is persisted in `audit_records`.

---

## 3. Verified Security Test Results
- `test_phase11_security_confirmation_expiry_non_replay_and_protected_paths` (`test_phase11_integration.py`): **PASSED**
- `test_tool_registry_and_permissions.py`: **PASSED** (`2/2`)
- `test_volume_control.py` (`test_volume_permissions_and_destructive_guards`): **PASSED**
- `test_security_confirmation_enforced_and_routes_end_to_end` (`test_phase10_productivity.py`): **PASSED**
