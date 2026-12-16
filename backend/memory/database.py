"""Async SQLite + SQLAlchemy engine manager and versioned schema migrations."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


@dataclass(frozen=True, slots=True)
class Migration:
    """Versioned SQLite migration."""

    version: int
    name: str
    sql: str


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="foundation_tables",
        sql="""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            started_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_active_at TEXT NOT NULL DEFAULT (datetime('now')),
            summary TEXT NOT NULL DEFAULT '',
            is_active INTEGER NOT NULL DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
            content TEXT NOT NULL,
            action_status TEXT,
            input_mode TEXT NOT NULL DEFAULT 'text' CHECK (input_mode IN ('voice', 'text')),
            interrupted INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
            ON messages(conversation_id, created_at);

        CREATE TABLE IF NOT EXISTS user_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS audit_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT,
            action_name TEXT NOT NULL,
            request_json TEXT NOT NULL DEFAULT '{}',
            permission_result TEXT NOT NULL CHECK (
                permission_result IN ('allowed', 'approved', 'denied', 'blocked')
            ),
            execution_result TEXT NOT NULL CHECK (
                execution_result IN ('success', 'error', 'cancelled', 'skipped')
            ),
            detail TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """,
    ),
    Migration(
        version=2,
        name="long_term_memory_and_fts",
        sql="""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL DEFAULT 'fact' CHECK (
                category IN ('preference', 'project', 'personal', 'fact', 'workflow', 'general')
            ),
            content TEXT NOT NULL,
            keywords TEXT NOT NULL DEFAULT '',
            source_conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
            consent_given INTEGER NOT NULL DEFAULT 1 CHECK (consent_given IN (0, 1)),
            importance INTEGER NOT NULL DEFAULT 5 CHECK (importance BETWEEN 1 AND 10),
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
        CREATE INDEX IF NOT EXISTS idx_memories_updated ON memories(updated_at DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            keywords,
            category,
            content='memories',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, keywords, category)
            VALUES (new.id, new.content, new.keywords, new.category);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, keywords, category)
            VALUES ('delete', old.id, old.content, old.keywords, old.category);
        END;

        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, keywords, category)
            VALUES ('delete', old.id, old.content, old.keywords, old.category);
            INSERT INTO memories_fts(rowid, content, keywords, category)
            VALUES (new.id, new.content, new.keywords, new.category);
        END;
        """,
    ),
    Migration(
        version=3,
        name="visual_memory_session_context",
        sql="""
        CREATE TABLE IF NOT EXISTS visual_context_items (
            id TEXT PRIMARY KEY,
            conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
            source_type TEXT NOT NULL CHECK (
                source_type IN (
                    'screenshot',
                    'uploaded_image',
                    'document_ocr',
                    'object_detection',
                    'scene_recognition',
                    'webcam_snapshot'
                )
            ),
            source_ref_id TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            thumbnail_url TEXT NOT NULL DEFAULT '',
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            ocr_summary TEXT NOT NULL DEFAULT '',
            ocr_confidence REAL,
            object_summary TEXT NOT NULL DEFAULT '',
            object_counts_json TEXT NOT NULL DEFAULT '{}',
            scene_category TEXT NOT NULL DEFAULT '',
            scene_confidence REAL,
            user_question TEXT NOT NULL DEFAULT '',
            analysis_summary TEXT NOT NULL DEFAULT '',
            provenance_json TEXT NOT NULL DEFAULT '{}',
            saved_memory_id INTEGER REFERENCES memories(id) ON DELETE SET NULL,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_visual_ctx_conv_created
            ON visual_context_items(conversation_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_visual_ctx_expires
            ON visual_context_items(expires_at);
        CREATE INDEX IF NOT EXISTS idx_visual_ctx_source_ref
            ON visual_context_items(source_ref_id);
        """,
    ),
    Migration(
        version=4,
        name="phase10_productivity_tables",
        sql="""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            due_date TEXT,
            due_time TEXT,
            due_at_utc TEXT,
            priority TEXT NOT NULL DEFAULT 'medium' CHECK (
                priority IN ('low', 'medium', 'high', 'urgent')
            ),
            status TEXT NOT NULL DEFAULT 'pending' CHECK (
                status IN ('pending', 'in_progress', 'completed', 'cancelled')
            ),
            category TEXT NOT NULL DEFAULT 'general',
            tags_json TEXT NOT NULL DEFAULT '[]',
            recurrence TEXT NOT NULL DEFAULT 'none' CHECK (
                recurrence IN ('none', 'daily', 'weekly', 'monthly', 'custom')
            ),
            recurrence_rule TEXT NOT NULL DEFAULT '',
            reminder_at_utc TEXT,
            completed_at TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_tasks_status_due
            ON tasks(status, due_at_utc);
        CREATE INDEX IF NOT EXISTS idx_tasks_priority
            ON tasks(priority);
        CREATE INDEX IF NOT EXISTS idx_tasks_due_date
            ON tasks(due_date);

        CREATE TABLE IF NOT EXISTS calendar_events (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT 'general',
            start_at_utc TEXT NOT NULL,
            end_at_utc TEXT NOT NULL,
            timezone_name TEXT NOT NULL DEFAULT 'local',
            location TEXT NOT NULL DEFAULT '',
            recurrence TEXT NOT NULL DEFAULT 'none' CHECK (
                recurrence IN ('none', 'daily', 'weekly', 'monthly', 'custom')
            ),
            recurrence_rule TEXT NOT NULL DEFAULT '',
            reminder_minutes_before INTEGER,
            status TEXT NOT NULL DEFAULT 'scheduled' CHECK (
                status IN ('scheduled', 'cancelled', 'completed')
            ),
            external_source TEXT NOT NULL DEFAULT 'internal',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_calendar_start
            ON calendar_events(start_at_utc, status);

        CREATE TABLE IF NOT EXISTS reminders (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            message TEXT NOT NULL DEFAULT '',
            task_id TEXT REFERENCES tasks(id) ON DELETE SET NULL,
            event_id TEXT REFERENCES calendar_events(id) ON DELETE SET NULL,
            remind_at_utc TEXT NOT NULL,
            timezone_name TEXT NOT NULL DEFAULT 'local',
            recurrence TEXT NOT NULL DEFAULT 'none' CHECK (
                recurrence IN ('none', 'daily', 'weekly', 'monthly', 'custom')
            ),
            recurrence_rule TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'scheduled' CHECK (
                status IN (
                    'scheduled', 'snoozed', 'triggered', 'dismissed', 'completed', 'cancelled'
                )
            ),
            snoozed_until_utc TEXT,
            last_triggered_at TEXT,
            trigger_count INTEGER NOT NULL DEFAULT 0,
            dedupe_key TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_reminders_due_status
            ON reminders(status, remind_at_utc);
        CREATE INDEX IF NOT EXISTS idx_reminders_dedupe
            ON reminders(dedupe_key);

        CREATE TABLE IF NOT EXISTS notes (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            tags_json TEXT NOT NULL DEFAULT '[]',
            pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1)),
            archived INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0, 1)),
            linked_memory_id INTEGER REFERENCES memories(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_notes_pinned_archived
            ON notes(pinned DESC, archived ASC, updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_notes_category
            ON notes(category);

        CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
            title,
            content,
            category,
            tags_json,
            content='notes',
            content_rowid='rowid'
        );

        CREATE TRIGGER IF NOT EXISTS notes_ai AFTER INSERT ON notes BEGIN
            INSERT INTO notes_fts(rowid, title, content, category, tags_json)
            VALUES (new.rowid, new.title, new.content, new.category, new.tags_json);
        END;

        CREATE TRIGGER IF NOT EXISTS notes_ad AFTER DELETE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, title, content, category, tags_json)
            VALUES ('delete', old.rowid, old.title, old.content, old.category, old.tags_json);
        END;

        CREATE TRIGGER IF NOT EXISTS notes_au AFTER UPDATE ON notes BEGIN
            INSERT INTO notes_fts(notes_fts, rowid, title, content, category, tags_json)
            VALUES ('delete', old.rowid, old.title, old.content, old.category, old.tags_json);
            INSERT INTO notes_fts(rowid, title, content, category, tags_json)
            VALUES (new.rowid, new.title, new.content, new.category, new.tags_json);
        END;

        CREATE TABLE IF NOT EXISTS focus_sessions (
            id TEXT PRIMARY KEY,
            subject TEXT NOT NULL DEFAULT 'Focus Session',
            task_id TEXT REFERENCES tasks(id) ON DELETE SET NULL,
            mode TEXT NOT NULL DEFAULT 'pomodoro' CHECK (
                mode IN ('pomodoro', 'study', 'break', 'custom')
            ),
            planned_minutes INTEGER NOT NULL DEFAULT 25,
            elapsed_seconds INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'running' CHECK (
                status IN ('running', 'paused', 'completed', 'cancelled')
            ),
            notes TEXT NOT NULL DEFAULT '',
            started_at_utc TEXT NOT NULL,
            last_resumed_at_utc TEXT,
            ended_at_utc TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_focus_status_started
            ON focus_sessions(status, started_at_utc DESC);

        CREATE TABLE IF NOT EXISTS productivity_preferences (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'productivity',
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS notification_records (
            id TEXT PRIMARY KEY,
            source_type TEXT NOT NULL CHECK (
                source_type IN (
                    'reminder',
                    'task_deadline',
                    'calendar_event',
                    'focus_session',
                    'daily_briefing',
                    'system'
                )
            ),
            source_id TEXT NOT NULL DEFAULT '',
            dedupe_key TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'unread' CHECK (
                status IN ('unread', 'acknowledged', 'snoozed', 'dismissed')
            ),
            spoken INTEGER NOT NULL DEFAULT 0 CHECK (spoken IN (0, 1)),
            delivered_at_utc TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_notifications_delivered
            ON notification_records(delivered_at_utc DESC, status);

        CREATE TABLE IF NOT EXISTS email_drafts (
            id TEXT PRIMARY KEY,
            recipient TEXT NOT NULL DEFAULT '',
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'draft' CHECK (
                status IN ('draft', 'approval_required', 'ready_external', 'cancelled')
            ),
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """,
    ),
)


class Database:
    """Manages SQLite connections, SQLAlchemy async sessions, and WAL pragmas."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def db_path(self) -> Path:
        """Resolved path to the SQLite database file."""
        return self._db_path

    def _ensure_engine(self) -> async_sessionmaker[AsyncSession]:
        if self._engine is None or self._session_factory is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            url = f"sqlite+aiosqlite:///{self._db_path.as_posix()}"
            self._engine = create_async_engine(
                url,
                echo=False,
                future=True,
                connect_args={"timeout": 10.0},
            )

            @event.listens_for(self._engine.sync_engine, "connect")
            def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.execute("PRAGMA foreign_keys=ON;")
                cursor.execute("PRAGMA busy_timeout=5000;")
                cursor.close()

            self._session_factory = async_sessionmaker(
                self._engine, expire_on_commit=False, class_=AsyncSession
            )
        return self._session_factory

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a SQLAlchemy AsyncSession with automatic commit/rollback safety."""
        factory = self._ensure_engine()
        async with factory() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield a raw configured aiosqlite connection (used for pragmas & FTS5)."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self._db_path, timeout=10.0)
        conn.row_factory = aiosqlite.Row
        try:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute("PRAGMA foreign_keys=ON;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
        finally:
            await conn.close()

    async def get_user_setting(self, key: str, default: Any = None) -> Any:
        """Read JSON-encoded preference from user_settings table safely."""
        import json

        async with self.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT value_json FROM user_settings WHERE key = ?;", (key,)
                )
            ).fetchone()
            if row is None:
                return default
            try:
                return json.loads(str(row["value_json"]))
            except Exception:  # noqa: BLE001
                return default

    async def set_user_setting(self, key: str, value: Any) -> None:
        """Persist JSON-encoded preference into user_settings table."""
        import json

        payload = json.dumps(value)
        async with self.connection() as conn:
            await conn.execute(
                """
                INSERT INTO user_settings (key, value_json, updated_at)
                VALUES (?, ?, datetime('now'))
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = datetime('now');
                """,
                (key, payload),
            )
            await conn.commit()

    async def dispose(self) -> None:
        """Close pooled SQLAlchemy connections cleanly on shutdown."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None


async def run_migrations(database: Database) -> list[int]:
    """Run unapplied migrations once and return newly applied version numbers."""
    applied: list[int] = []
    async with database.connection() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            """
        )
        rows = await (await conn.execute("SELECT version FROM schema_migrations;")).fetchall()
        existing = {int(row["version"]) for row in rows}

        for migration in MIGRATIONS:
            if migration.version in existing:
                continue
            await conn.executescript(migration.sql)
            await conn.execute(
                "INSERT INTO schema_migrations (version, name) VALUES (?, ?);",
                (migration.version, migration.name),
            )
            applied.append(migration.version)

        await conn.commit()
    return applied
