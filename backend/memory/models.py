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
