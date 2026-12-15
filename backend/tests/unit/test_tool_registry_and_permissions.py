"""Unit tests for ToolRegistry schema checks, permissions, and audit logging."""

from pathlib import Path

import pytest

from ai_engine.tool_registry import build_default_tool_registry
from core.errors import PermissionDeniedError
from memory.database import Database, run_migrations
from security.audit_log import AuditLogger
from security.permissions import PermissionManager, PolicyAction


async def test_builtin_time_tool_executes_and_audits(tmp_path: Path) -> None:
    db = Database(tmp_path / "audit.db")
    await run_migrations(db)
    audit = AuditLogger(db)
    registry = build_default_tool_registry(PermissionManager(), audit)

    out = await registry.execute("get_current_time", {}, conversation_id="conv-1")
    assert out.success is True
    assert out.implemented is True
    assert "time" in out.data

    records = await audit.list_recent()
    assert len(records) == 1
    assert records[0]["action_name"] == "get_current_time"
    assert records[0]["permission_result"] == "allowed"
    assert records[0]["execution_result"] == "success"


async def test_unconfirmed_sensitive_and_unknown_tools_rejected(tmp_path: Path) -> None:
    db = Database(tmp_path / "perm.db")
    await run_migrations(db)
    audit = AuditLogger(db)
    permissions = PermissionManager()
    registry = build_default_tool_registry(permissions, audit)

    with pytest.raises(PermissionDeniedError):
        await registry.execute(
            "system_control",
            {"raw_command": "shutdown computer"},
            user_confirmed=False,
        )

    with pytest.raises(PermissionDeniedError):
        await registry.execute("exec_shell", {"cmd": "dir"})

    permissions.set_policy("open_app", PolicyAction.DENY)
    with pytest.raises(PermissionDeniedError):
        await registry.execute("open_app", {"app_name": "notepad"})

    records = await audit.list_recent()
    assert len(records) == 3
    assert {r["permission_result"] for r in records} == {"denied", "blocked"}
