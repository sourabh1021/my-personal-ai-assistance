"""Unit tests for SQLite WAL configuration and idempotent migrations."""

from pathlib import Path

from memory.database import Database, run_migrations


async def test_migrations_create_core_and_memory_tables_and_are_idempotent(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "migrations.db")

    first_run = await run_migrations(db)
    assert first_run == [1, 2, 3, 4]

    second_run = await run_migrations(db)
    assert second_run == []

    async with db.connection() as conn:
        journal_row = await (await conn.execute("PRAGMA journal_mode;")).fetchone()
        assert journal_row is not None
        assert str(journal_row[0]).lower() == "wal"

        tables_cursor = await conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';")
        table_names = {row["name"] for row in await tables_cursor.fetchall()}

    expected = {
        "schema_migrations",
        "conversations",
        "messages",
        "user_settings",
        "audit_records",
        "memories",
        "memories_fts",
        "visual_context_items",
        "tasks",
        "calendar_events",
        "reminders",
        "notes",
        "notes_fts",
        "focus_sessions",
        "productivity_preferences",
        "notification_records",
        "email_drafts",
    }
    assert expected.issubset(table_names)
    await db.dispose()
