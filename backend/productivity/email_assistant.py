"""Honest email preparation and draft workflow (confirmation-gated send, zero fabricated mail)."""

from __future__ import annotations

import uuid
from typing import Any

from core.events import EventBus
from memory.database import Database
from productivity.time_parser import to_iso_utc, utc_now


class EmailAssistantService:
    """Manages local email drafts and audits external email integration status honestly."""

    def __init__(self, *, database: Database, event_bus: EventBus) -> None:
        self._db = database
        self._bus = event_bus

    @staticmethod
    def integration_status() -> dict[str, Any]:
        """Audit whether an authenticated email client / SMTP OAuth token is connected."""
        return {
            "connected": False,
            "provider": "local_drafts_only",
            "can_read_inbox": False,
            "can_send_directly": False,
            "message": (
                "No authenticated email account (Gmail/Outlook OAuth or SMTP) is configured. "
                "JARVIS supports preparing, editing, and reviewing local email drafts safely."
            ),
        }

    async def create_draft(
        self,
        *,
        subject: str,
        body: str,
        recipient: str = "",
    ) -> dict[str, Any]:
        clean_subj = subject.strip()
        clean_body = body.strip()
        if not clean_subj or not clean_body:
            raise ValueError("Email subject and body are required to create a draft.")
        draft_id = str(uuid.uuid4())
        now_iso = to_iso_utc(utc_now())
        async with self._db.connection() as conn:
            await conn.execute(
                """
                INSERT INTO email_drafts (
                    id, recipient, subject, body, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'draft', ?, ?);
                """,
                (draft_id, recipient.strip(), clean_subj, clean_body, now_iso, now_iso),
            )
            await conn.commit()
        draft = await self.get_draft(draft_id)
        assert draft is not None
        await self._bus.publish("productivity.email_updated", {"action": "created", "draft": draft})
        return draft

    async def get_draft(self, draft_id: str) -> dict[str, Any] | None:
        async with self._db.connection() as conn:
            row = await (
                await conn.execute("SELECT * FROM email_drafts WHERE id = ?;", (draft_id,))
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    async def list_drafts(self, *, limit: int = 50) -> list[dict[str, Any]]:
        async with self._db.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT * FROM email_drafts WHERE status != 'cancelled' "
                    "ORDER BY updated_at DESC LIMIT ?;",
                    (limit,),
                )
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    async def update_draft(
        self,
        draft_id: str,
        *,
        recipient: str | None = None,
        subject: str | None = None,
        body: str | None = None,
    ) -> dict[str, Any] | None:
        existing = await self.get_draft(draft_id)
        if existing is None:
            return None
        fields: dict[str, Any] = {}
        if recipient is not None:
            fields["recipient"] = recipient.strip()
        if subject is not None:
            if not subject.strip():
                raise ValueError("Subject cannot be empty.")
            fields["subject"] = subject.strip()
        if body is not None:
            if not body.strip():
                raise ValueError("Body cannot be empty.")
            fields["body"] = body.strip()
        if not fields:
            return existing
        fields["updated_at"] = to_iso_utc(utc_now())
        set_sql = ", ".join(f"{k} = ?" for k in fields)
        async with self._db.connection() as conn:
            await conn.execute(
                f"UPDATE email_drafts SET {set_sql} WHERE id = ?;", [*fields.values(), draft_id]
            )
            await conn.commit()
        updated = await self.get_draft(draft_id)
        assert updated is not None
        await self._bus.publish(
            "productivity.email_updated", {"action": "updated", "draft": updated}
        )
        return updated

    async def prepare_send(self, draft_id: str) -> dict[str, Any]:
        """Confirm sending readiness without faking remote delivery when no account is linked."""
        draft = await self.get_draft(draft_id)
        if draft is None:
            raise LookupError("Email draft not found.")
        if not draft["recipient"]:
            raise ValueError("Recipient address is required before sending an email.")
        now_iso = to_iso_utc(utc_now())
        async with self._db.connection() as conn:
            await conn.execute(
                "UPDATE email_drafts SET status = 'ready_external', updated_at = ? WHERE id = ?;",
                (now_iso, draft_id),
            )
            await conn.commit()
        updated = await self.get_draft(draft_id)
        assert updated is not None
        return {
            "draft": updated,
            "sent": False,
            "integration": self.integration_status(),
            "message": (
                f"Email to {updated['recipient']} ('{updated['subject']}') is approved and ready, "
                "but no authenticated email account is connected to transmit externally."
            ),
        }

    async def delete_draft(self, draft_id: str) -> bool:
        async with self._db.connection() as conn:
            cur = await conn.execute("DELETE FROM email_drafts WHERE id = ?;", (draft_id,))
            await conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "recipient": str(row["recipient"] or ""),
            "subject": str(row["subject"]),
            "body": str(row["body"]),
            "status": str(row["status"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }
