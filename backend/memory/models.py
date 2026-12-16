"""SQLAlchemy 2.0 ORM models and relationships for JARVIS AI 3.0."""

from sqlalchemy import ForeignKey, Integer, Text, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all SQLite ORM entities."""


class ConversationModel(Base):
    """Persistent conversation session."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    started_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    last_active_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    is_active: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")

    messages: Mapped[list["MessageModel"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="MessageModel.id",
    )
    memories: Mapped[list["MemoryModel"]] = relationship(
        back_populates="source_conversation",
        passive_deletes=True,
    )


class MessageModel(Base):
    """Single message belonging to a conversation."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    action_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_mode: Mapped[str] = mapped_column(Text, nullable=False, default="text")
    interrupted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )

    conversation: Mapped[ConversationModel] = relationship(back_populates="messages")


class MemoryModel(Base):
    """Explicitly consented long-term memory record."""

    __tablename__ = "memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(Text, nullable=False, default="fact")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    keywords: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source_conversation_id: Mapped[str | None] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    consent_given: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    importance: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )

    source_conversation: Mapped[ConversationModel | None] = relationship(back_populates="memories")


class UserSettingModel(Base):
    """Persistent key-value user preferences (never for raw secrets)."""

    __tablename__ = "user_settings"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class AuditRecordModel(Base):
    """Immutable audit log for action permissions and execution outcomes."""

    __tablename__ = "audit_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    action_name: Mapped[str] = mapped_column(Text, nullable=False)
    request_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    permission_result: Mapped[str] = mapped_column(Text, nullable=False)
    execution_result: Mapped[str] = mapped_column(Text, nullable=False)
    detail: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class VisualContextItemModel(Base):
    """Temporary session-scoped visual metadata referencing existing captures."""

    __tablename__ = "visual_context_items"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    conversation_id: Mapped[str | None] = mapped_column(
        Text,
        ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    source_ref_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    thumbnail_url: Mapped[str] = mapped_column(Text, nullable=False, default="")
    width: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    height: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ocr_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    object_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    object_counts_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    scene_category: Mapped[str] = mapped_column(Text, nullable=False, default="")
    user_question: Mapped[str] = mapped_column(Text, nullable=False, default="")
    analysis_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    provenance_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    saved_memory_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("memories.id", ondelete="SET NULL"),
        nullable=True,
    )
    expires_at: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class TaskModel(Base):
    """Persistent Phase 10 task item."""

    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    due_date: Mapped[str | None] = mapped_column(Text, nullable=True)
    due_time: Mapped[str | None] = mapped_column(Text, nullable=True)
    due_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    priority: Mapped[str] = mapped_column(Text, nullable=False, default="medium")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending")
    category: Mapped[str] = mapped_column(Text, nullable=False, default="general")
    tags_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    recurrence: Mapped[str] = mapped_column(Text, nullable=False, default="none")
    recurrence_rule: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reminder_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    completed_at: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class CalendarEventModel(Base):
    """Internal calendar event with recurrence support."""

    __tablename__ = "calendar_events"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    category: Mapped[str] = mapped_column(Text, nullable=False, default="general")
    start_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    end_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    timezone_name: Mapped[str] = mapped_column(Text, nullable=False, default="local")
    location: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recurrence: Mapped[str] = mapped_column(Text, nullable=False, default="none")
    recurrence_rule: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reminder_minutes_before: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="scheduled")
    external_source: Mapped[str] = mapped_column(Text, nullable=False, default="internal")
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class ReminderModel(Base):
    """Persistent reminder record supporting restart recovery and recurrence."""

    __tablename__ = "reminders"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    task_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True
    )
    event_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("calendar_events.id", ondelete="SET NULL"), nullable=True
    )
    remind_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    timezone_name: Mapped[str] = mapped_column(Text, nullable=False, default="local")
    recurrence: Mapped[str] = mapped_column(Text, nullable=False, default="none")
    recurrence_rule: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="scheduled")
    snoozed_until_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_triggered_at: Mapped[str | None] = mapped_column(Text, nullable=True)
    trigger_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dedupe_key: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class NoteModel(Base):
    """Structured personal note with pinning, archival, tags, and FTS5 sync."""

    __tablename__ = "notes"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(Text, nullable=False, default="general")
    tags_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    pinned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    archived: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    linked_memory_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("memories.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class FocusSessionModel(Base):
    """Persistent study/Pomodoro focus timer session."""

    __tablename__ = "focus_sessions"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    subject: Mapped[str] = mapped_column(Text, nullable=False, default="Focus Session")
    task_id: Mapped[str | None] = mapped_column(
        Text, ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True
    )
    mode: Mapped[str] = mapped_column(Text, nullable=False, default="pomodoro")
    planned_minutes: Mapped[int] = mapped_column(Integer, nullable=False, default=25)
    elapsed_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="running")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    started_at_utc: Mapped[str] = mapped_column(Text, nullable=False)
    last_resumed_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    ended_at_utc: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class ProductivityPreferenceModel(Base):
    """Structured productivity preferences (working hours, study slots, Pomodoro defaults)."""

    __tablename__ = "productivity_preferences"

    key: Mapped[str] = mapped_column(Text, primary_key=True)
    value_json: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(Text, nullable=False, default="productivity")
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )


class NotificationRecordModel(Base):
    """Persistent deduplicated notification delivery history."""

    __tablename__ = "notification_records"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    source_id: Mapped[str] = mapped_column(Text, nullable=False, default="")
    dedupe_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="unread")
    spoken: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    delivered_at_utc: Mapped[str] = mapped_column(Text, nullable=False)


class EmailDraftModel(Base):
    """Safe local email draft workflow (requires explicit confirmation to send)."""

    __tablename__ = "email_drafts"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    recipient: Mapped[str] = mapped_column(Text, nullable=False, default="")
    subject: Mapped[str] = mapped_column(Text, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="draft")
    created_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
    updated_at: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("(datetime('now'))")
    )
