"""SQLAlchemy-backed conversation session and short-term context persistence."""

from typing import Any
from uuid import uuid4

from sqlalchemy import delete, func, select, update

from memory.database import Database
from memory.models import ConversationModel, MessageModel


def _conv_to_dict(conv: ConversationModel, message_count: int | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": conv.id,
        "title": conv.title,
        "started_at": conv.started_at,
        "last_active_at": conv.last_active_at,
        "summary": conv.summary,
        "is_active": conv.is_active,
    }
    if message_count is not None:
        data["message_count"] = message_count
    return data


def _msg_to_dict(msg: MessageModel) -> dict[str, Any]:
    return {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "role": msg.role,
        "content": msg.content,
        "action_status": msg.action_status,
        "input_mode": msg.input_mode,
        "interrupted": msg.interrupted,
        "created_at": msg.created_at,
    }


class ConversationMemory:
    """Manages multiple conversation sessions and short-term message history."""

    def __init__(self, database: Database) -> None:
        self._db = database

    async def create_conversation(
        self, title: str = "New Conversation", *, make_active: bool = True
    ) -> dict[str, Any]:
        """Create a new conversation session and optionally activate it."""
        conv_id = uuid4().hex
        cleaned_title = title.strip() or "New Conversation"
        async with self._db.session() as session:
            async with session.begin():
                if make_active:
                    await session.execute(update(ConversationModel).values(is_active=0))
                conv = ConversationModel(
                    id=conv_id,
                    title=cleaned_title,
                    is_active=1 if make_active else 0,
                )
                session.add(conv)
            await session.refresh(conv)
            return _conv_to_dict(conv, message_count=0)

    async def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Fetch a single conversation by ID."""
        async with self._db.session() as session:
            row = await session.get(ConversationModel, conversation_id)
            if row is None:
                return None
            count_q = select(func.count(MessageModel.id)).where(
                MessageModel.conversation_id == conversation_id
            )
            count = (await session.execute(count_q)).scalar_one()
            return _conv_to_dict(row, message_count=int(count))

    async def get_or_create_active_conversation(self) -> dict[str, Any]:
        """Return the active conversation or most recent conversation, or create one."""
        async with self._db.session() as session:
            stmt = (
                select(ConversationModel)
                .order_by(
                    ConversationModel.is_active.desc(), ConversationModel.last_active_at.desc()
                )
                .limit(1)
            )
            conv = (await session.execute(stmt)).scalar_one_or_none()
            if conv is not None:
                if conv.is_active != 1:
                    conv.is_active = 1
                    await session.commit()
                    await session.refresh(conv)
                return _conv_to_dict(conv)
        return await self.create_conversation("Primary Session", make_active=True)

    async def activate_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        """Set a conversation as the active session."""
        async with self._db.session() as session:
            async with session.begin():
                conv = await session.get(ConversationModel, conversation_id)
                if conv is None:
                    return None
                await session.execute(update(ConversationModel).values(is_active=0))
                conv.is_active = 1
            await session.refresh(conv)
            return _conv_to_dict(conv)

    async def rename_conversation(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        """Update a conversation title."""
        cleaned = title.strip()
        if not cleaned:
            return None
        async with self._db.session() as session:
            async with session.begin():
                conv = await session.get(ConversationModel, conversation_id)
                if conv is None:
                    return None
                conv.title = cleaned[:120]
            await session.refresh(conv)
            return _conv_to_dict(conv)

    async def list_conversations(self, *, query: str = "", limit: int = 50) -> list[dict[str, Any]]:
        """List or search conversations by title or message content."""
        async with self._db.session() as session:
            count_sub = (
                select(
                    MessageModel.conversation_id.label("cid"),
                    func.count(MessageModel.id).label("msg_count"),
                )
                .group_by(MessageModel.conversation_id)
                .subquery()
            )
            stmt = (
                select(
                    ConversationModel,
                    func.coalesce(count_sub.c.msg_count, 0).label("msg_count"),
                )
                .outerjoin(count_sub, ConversationModel.id == count_sub.c.cid)
                .order_by(
                    ConversationModel.is_active.desc(),
                    ConversationModel.last_active_at.desc(),
                )
                .limit(limit)
            )
            cleaned_q = query.strip()
            if cleaned_q:
                pattern = f"%{cleaned_q}%"
                matching_msg_convs = select(MessageModel.conversation_id).where(
                    MessageModel.content.ilike(pattern)
                )
                stmt = stmt.where(
                    ConversationModel.title.ilike(pattern)
                    | ConversationModel.id.in_(matching_msg_convs)
                )

            rows = (await session.execute(stmt)).all()
            return [_conv_to_dict(conv, int(cnt)) for conv, cnt in rows]

    async def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and cascade-delete its messages."""
        async with self._db.session() as session:
            async with session.begin():
                conv = await session.get(ConversationModel, conversation_id)
                if conv is None:
                    return False
                await session.delete(conv)
            return True

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        input_mode: str = "text",
        action_status: str | None = None,
    ) -> dict[str, Any]:
        """Persist a message, auto-title default sessions on first user turn, and bump timestamp."""
        async with self._db.session() as session:
            async with session.begin():
                conv = await session.get(ConversationModel, conversation_id)
                if conv is None:
                    conv = ConversationModel(
                        id=conversation_id, title="New Conversation", is_active=1
                    )
                    session.add(conv)
                    await session.flush()

                if role == "user" and conv.title in {"New Conversation", "Primary Session"}:
                    snippet = " ".join(content.strip().split())
                    if snippet:
                        conv.title = snippet[:56] + ("..." if len(snippet) > 56 else "")

                msg = MessageModel(
                    conversation_id=conversation_id,
                    role=role,
                    content=content,
                    action_status=action_status,
                    input_mode=input_mode,
                )
                session.add(msg)
                await session.flush()
                await session.execute(
                    update(ConversationModel)
                    .where(ConversationModel.id == conversation_id)
                    .values(last_active_at=func.datetime("now"))
                )
            await session.refresh(msg)
            return _msg_to_dict(msg)

    async def list_messages(self, conversation_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return chronological messages for a conversation."""
        async with self._db.session() as session:
            stmt = (
                select(MessageModel)
                .where(MessageModel.conversation_id == conversation_id)
                .order_by(MessageModel.id.asc())
                .limit(limit)
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [_msg_to_dict(m) for m in rows]

    async def get_recent_context(
        self, conversation_id: str, limit: int = 12
    ) -> list[dict[str, Any]]:
        """Return the latest N messages in chronological order for short-term LLM context."""
        async with self._db.session() as session:
            stmt = (
                select(MessageModel)
                .where(MessageModel.conversation_id == conversation_id)
                .order_by(MessageModel.id.desc())
                .limit(limit)
            )
            rows = list((await session.execute(stmt)).scalars().all())
            rows.reverse()
            return [_msg_to_dict(m) for m in rows]

    async def clear_messages(self, conversation_id: str) -> int:
        """Delete all messages in a conversation and return count removed."""
        async with self._db.session() as session:
            async with session.begin():
                result = await session.execute(
                    delete(MessageModel).where(MessageModel.conversation_id == conversation_id)
                )
            return int(result.rowcount or 0)
