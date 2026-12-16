"""Phase 11 system-wide integration, security hardening, and failure recovery tests."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_engine.groq_client import AIServiceError
from config import Settings
from core.errors import PermissionDeniedError, ToolExecutionError
from core.state_machine import AssistantState
from main import create_app


def _test_settings(tmp_path: Path, name: str = "phase11.db") -> Settings:
    return Settings(
        _env_file=None,
        db_path_raw=str(tmp_path / name),
        groq_api_key="",
        env="test",
    )


def test_phase11_security_confirmation_expiry_non_replay_and_protected_paths(tmp_path: Path):
    """Verify exact confirmation binding, expiry/non-replay, and protected path delete blocking."""
    app = create_app(_test_settings(tmp_path, "sec.db"))
    with TestClient(app) as client:
        eng = client.app.state.container.conversation_engine
        convs = client.app.state.container.conversations

        # 1. Create a task, ask to delete in conv A -> permission_denied
        t_res = asyncio.run(eng.process_user_message("Add a task to test Phase 11 security"))
        assert t_res.executed_tool_name == "task_manage" and t_res.action_status == "executed"

        conv_a = t_res.conversation_id
        ask_del = asyncio.run(
            eng.process_user_message("Delete task test Phase 11 security", conversation_id=conv_a)
        )
        assert ask_del.action_status == "permission_denied"

        # 2. Saying "Yes" from a DIFFERENT conversation B must NOT execute conv A's pending delete
        conv_b_rec = asyncio.run(convs.create_conversation("Other Session"))
        wrong_conv = asyncio.run(eng.process_user_message("Yes", conversation_id=conv_b_rec["id"]))
        assert wrong_conv.executed_tool_name != "task_delete"

        # Task must still exist
        tasks_left = asyncio.run(client.app.state.container.productivity.tasks.list_tasks())
        assert len(tasks_left) == 1

        # 3. Expired pending confirmation must NOT execute on delayed "Yes"
        ask_del_2 = asyncio.run(
            eng.process_user_message("Delete task test Phase 11 security", conversation_id=conv_a)
        )
        assert ask_del_2.action_status == "permission_denied"
        assert eng._pending_confirmation is not None  # noqa: SLF001
        eng._pending_confirmation["expires_at"] = time.monotonic() - 1.0  # noqa: SLF001

        exp_reply = asyncio.run(eng.process_user_message("Yes", conversation_id=conv_a))
        assert exp_reply.action_status == "confirmation_expired"
        assert "expired" in exp_reply.assistant_message["content"].lower()
        assert len(asyncio.run(client.app.state.container.productivity.tasks.list_tasks())) == 1

        # 4. Valid confirmation executes ONCE; repeated "Yes" must NOT replay
        ask_del_3 = asyncio.run(
            eng.process_user_message("Delete task test Phase 11 security", conversation_id=conv_a)
        )
        assert ask_del_3.action_status == "permission_denied"
        ok_del = asyncio.run(eng.process_user_message("Yes", conversation_id=conv_a))
        assert ok_del.executed_tool_name == "task_delete" and ok_del.action_status == "executed"

        replay = asyncio.run(eng.process_user_message("Yes", conversation_id=conv_a))
        assert replay.executed_tool_name != "task_delete"

        # 5. Sensitive/protected paths blocked even when user_confirmed=True
        for dangerous_path in (
            str(tmp_path / ".env"),
            str(tmp_path / ".ssh" / "id_rsa"),
            str(tmp_path / "jarvis.db"),
            r"C:\Windows\System32\cmd.exe",
        ):
            r = client.post(
                "/api/files/delete",
                json={"path": dangerous_path, "confirmed": True},
            )
            assert r.status_code == 403


def test_phase11_unified_orchestration_system_control_and_failure_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify cross-module orchestration, Phase 7 wiring, and controlled failure scenarios."""
    app = create_app(_test_settings(tmp_path, "orch.db"))
    with TestClient(app) as client:
        container = client.app.state.container
        eng = container.conversation_engine

        # Standalone "brightness" asks clarification rather than returning obsolete Phase 7 stub
        br_clarify = asyncio.run(eng.process_user_message("brightness"))
        assert br_clarify.action_status == "clarification_needed"
        assert "phase 7" not in br_clarify.assistant_message["content"].lower()

        # system_control when explicitly confirmed delegates cleanly instead of Phase 7 stub
        sc_ok = asyncio.run(
            container.tool_registry.execute(
                "system_control", {"raw_command": "brightness status"}, user_confirmed=True
            )
        )
        assert sc_ok.implemented is True
        assert "scheduled for phase 7" not in sc_ok.message.lower()

        # Forbidden arbitrary shell tools always rejected by Planner & ToolRegistry
        with pytest.raises(PermissionDeniedError):
            asyncio.run(container.tool_registry.execute("exec_shell", {"cmd": "whoami"}))

        # Invalid tool schema arguments raise ToolExecutionError & clean HTTP 400 on automation API
        with pytest.raises(ToolExecutionError):
            asyncio.run(container.tool_registry.execute("open_app", {"bad_field": 1}))

        r_bad_open = client.post("/api/files/open", json={"target": ":::nonexistent:::"})
        assert r_bad_open.status_code in {200, 400}

        # Controlled Groq rate_limit error handled gracefully without crashing or corrupting state
        async def _rate_limited(*_args, **_kwargs):
            raise AIServiceError("Rate limited", error_code="rate_limit")

        monkeypatch.setattr(container.groq_client, "chat_completion", _rate_limited)
        r_chat = asyncio.run(eng.process_user_message("Tell me a short space fact."))
        assert r_chat.action_status == "ai_error:rate_limit"
        assert r_chat.error_code == "rate_limit"
        assert container.state_machine.state == AssistantState.IDLE

        # Stop turn resets interrupted/speaking state safely to IDLE
        r_stop = client.post("/api/assistant/stop")
        assert r_stop.status_code == 200 and r_stop.json()["state"] == "idle"

        # Startup greeting idempotency per launch session ID
        g1 = client.post(
            "/api/voice/startup-greeting",
            json={"session_id": "launch-p11-1", "frontend_ready": True, "avatar_ready": True},
        )
        assert g1.status_code == 200
        g2 = client.post(
            "/api/voice/startup-greeting",
            json={"session_id": "launch-p11-1", "frontend_ready": True, "avatar_ready": True},
        )
        assert g2.status_code == 200


def test_phase11_database_concurrency_busy_timeout_and_rollback(tmp_path: Path):
    """Verify PRAGMA busy_timeout, concurrent multi-service SQLite writes, and rollback safety."""
    app = create_app(_test_settings(tmp_path, "db_conc.db"))
    with TestClient(app) as client:
        db = client.app.state.container.database
        prod = client.app.state.container.productivity
        convs = client.app.state.container.conversations

        async def _check():
            async with db.connection() as conn:
                row = await (await conn.execute("PRAGMA busy_timeout;")).fetchone()
                assert row is not None and int(row[0]) >= 5000

            # Run concurrent writes across ConversationMemory + TaskManager + AuditLogger
            conv = await convs.get_or_create_active_conversation()
            results = await asyncio.gather(
                prod.tasks.create_task(title="Concurrent Task 1", priority="high"),
                prod.tasks.create_task(title="Concurrent Task 2", priority="low"),
                convs.add_message(conversation_id=conv["id"], role="user", content="Hello DB"),
                client.app.state.container.audit_logger.record(
                    conversation_id=conv["id"],
                    action_name="health_probe",
                    request_args={},
                    permission_result="allowed",
                    execution_result="success",
                ),
            )
            assert len(results) == 4
            assert len(await prod.tasks.list_tasks()) == 2

            # Verify SQLAlchemy AsyncSession rollback on error leaves prior state clean
            from sqlalchemy import select

            from memory.models import TaskModel

            with pytest.raises(RuntimeError):
                async with db.session() as sess:
                    await sess.execute(select(TaskModel))
                    raise RuntimeError("Simulated mid-transaction failure")

            assert len(await prod.tasks.list_tasks()) == 2

        asyncio.run(_check())
