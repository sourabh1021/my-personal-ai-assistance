"""Unit tests for SQLAlchemy conversation memory, long-term memory, and retrieval."""

from pathlib import Path

import pytest

from memory.conversation_memory import ConversationMemory
from memory.database import Database, run_migrations
from memory.long_term_memory import LongTermMemory, MemoryValidationError
from memory.retrieval import MemoryRetriever


async def test_multi_session_conversations_and_restart_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    db1 = Database(db_path)
    await run_migrations(db1)
    cm1 = ConversationMemory(db1)

    conv_a = await cm1.create_conversation("Python Architecture")
    await cm1.add_message(conv_a["id"], "user", "Let us design Phase 3")
    await cm1.add_message(conv_a["id"], "assistant", "SQLAlchemy ORM ready.")

    conv_b = await cm1.create_conversation("New Conversation")
    await cm1.add_message(conv_b["id"], "user", "Remember my preferred theme is dark navy")
    await db1.dispose()

    # Simulate fresh application restart with new Database instance on same SQLite file
    db2 = Database(db_path)
    await run_migrations(db2)
    cm2 = ConversationMemory(db2)

    all_convs = await cm2.list_conversations()
    assert len(all_convs) == 2

    search_hits = await cm2.list_conversations(query="Phase 3")
    assert len(search_hits) == 1
    assert search_hits[0]["id"] == conv_a["id"]

    restored_msgs = await cm2.list_messages(conv_a["id"])
    assert [m["content"] for m in restored_msgs] == [
        "Let us design Phase 3",
        "SQLAlchemy ORM ready.",
    ]

    await cm2.activate_conversation(conv_a["id"])
    active = await cm2.get_or_create_active_conversation()
    assert active["id"] == conv_a["id"]
    await db2.dispose()


async def test_long_term_memory_consent_crud_and_fts_deletion(tmp_path: Path) -> None:
    db = Database(tmp_path / "ltm.db")
    await run_migrations(db)
    ltm = LongTermMemory(db)
    retriever = MemoryRetriever(ltm)

    # Explicit consent required
    with pytest.raises(MemoryValidationError):
        await ltm.save_memory("Should not save", consent_given=False)

    saved = await ltm.save_memory("My main project is JARVIS AI 3.0.", consent_given=True)
    assert saved["category"] == "project"

    retrieved = await retriever.retrieve_for_query("What is my main project?")
    assert len(retrieved) == 1
    assert "JARVIS AI 3.0" in retrieved[0]["content"]

    updated = await ltm.update_memory(
        saved["id"], content="My main project is JARVIS AI 3.0 Desktop."
    )
    assert updated is not None
    assert "Desktop" in updated["content"]

    after_update = await ltm.search_memories("Desktop")
    assert len(after_update) == 1

    assert await ltm.delete_memory(saved["id"]) is True
    assert await ltm.get_memory(saved["id"]) is None
    assert await ltm.search_memories("JARVIS") == []
    assert await ltm.search_memories("Desktop") == []
    await db.dispose()
