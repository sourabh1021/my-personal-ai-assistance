"""SQLite-backed audit logging for every tool permission and execution event."""

import json
from typing import Any

from memory.database import Database


class AuditLogger:
    """Records immutable action audit entries in SQLite."""

    def __init__(self, database: Database) -> None:
        self._db = database

    async def record(
        self,
        *,
        conversation_id: str | None,
        action_name: str,
        request_args: dict[str, Any],
        permission_result: str,
        execution_result: str,
        detail: str = "",
    ) -> None:
        """Insert a single audit record."""
        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO audit_records (
                    conversation_id, action_name, request_json,
                    permission_result, execution_result, detail
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    conversation_id,
                    action_name,
                    json.dumps(request_args, default=str),
                    permission_result,
                    execution_result,
                    detail,
                ),
            )
            await conn.commit()

    async def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch latest audit records."""
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(
                    """
                    SELECT id, conversation_id, action_name, request_json,
                           permission_result, execution_result, detail, created_at
                    FROM audit_records
                    ORDER BY id DESC
                    LIMIT ?;
                    """,
                    (limit,),
                )
            ).fetchall()
            return [dict(row) for row in rows]
