"""REST routes for multi-session conversation history and consented long-term memory."""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from api.deps import ContainerDep
from memory.long_term_memory import MemoryCategory, MemoryValidationError

router = APIRouter(tags=["memory"])


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New Conversation", min_length=1, max_length=120)
    make_active: bool = True


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class SaveMemoryRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    category: MemoryCategory | None = None
    consent_given: bool = True
    importance: int = Field(default=6, ge=1, le=10)
    source_conversation_id: str | None = None


class UpdateMemoryRequest(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=2000)
    category: MemoryCategory | None = None
    importance: int | None = Field(default=None, ge=1, le=10)


@router.get("/api/conversations")
async def list_conversations(
    container: ContainerDep,
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, object]:
    """List or search persisted conversation sessions."""
    items = await container.conversations.list_conversations(query=q, limit=limit)
    return {"conversations": items}


@router.post("/api/conversations")
async def create_conversation(
    body: CreateConversationRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Create a new conversation session."""
    conv = await container.conversations.create_conversation(
        title=body.title,
        make_active=body.make_active,
    )
    await container.event_bus.publish("conversations.updated", {"conversation": conv})
    return {"conversation": conv}


@router.get("/api/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: str,
    container: ContainerDep,
    limit: int = Query(default=200, ge=1, le=500),
) -> dict[str, object]:
    """Retrieve a specific conversation and its persisted messages."""
    conv = await container.conversations.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = await container.conversations.list_messages(conversation_id, limit=limit)
    return {"conversation": conv, "messages": messages}


@router.post("/api/conversations/{conversation_id}/activate")
async def activate_conversation(
    conversation_id: str,
    container: ContainerDep,
) -> dict[str, object]:
    """Switch active conversation to continue an earlier session."""
    conv = await container.conversations.activate_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = await container.conversations.list_messages(conversation_id)
    await container.event_bus.publish("conversations.updated", {"conversation": conv})
    return {"conversation": conv, "messages": messages}


@router.patch("/api/conversations/{conversation_id}")
async def rename_conversation(
    conversation_id: str,
    body: RenameConversationRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Rename an existing conversation."""
    conv = await container.conversations.rename_conversation(conversation_id, body.title)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await container.event_bus.publish("conversations.updated", {"conversation": conv})
    return {"conversation": conv}


@router.delete("/api/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    container: ContainerDep,
) -> dict[str, object]:
    """Delete a conversation and its messages."""
    deleted = await container.conversations.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await container.event_bus.publish("conversations.deleted", {"conversation_id": conversation_id})
    return {"deleted": True, "conversation_id": conversation_id}


@router.get("/api/memory")
async def list_memories(
    container: ContainerDep,
    q: str = Query(default="", max_length=200),
    category: MemoryCategory | None = None,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, object]:
    """List or search explicitly stored long-term memories."""
    items = await container.long_term_memory.list_memories(
        category=category.value if category else None,
        query=q,
        limit=limit,
    )
    return {"memories": items}


@router.post("/api/memory")
async def save_memory(
    body: SaveMemoryRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Save an explicit long-term memory with user consent."""
    try:
        memory = await container.long_term_memory.save_memory(
            body.content,
            category=body.category.value if body.category else None,
            consent_given=body.consent_given,
            importance=body.importance,
            source_conversation_id=body.source_conversation_id,
        )
    except MemoryValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await container.event_bus.publish("memory.updated", {"memory": memory})
    return {"memory": memory}


@router.patch("/api/memory/{memory_id}")
async def update_memory(
    memory_id: int,
    body: UpdateMemoryRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Update an existing long-term memory."""
    try:
        memory = await container.long_term_memory.update_memory(
            memory_id,
            content=body.content,
            category=body.category.value if body.category else None,
            importance=body.importance,
        )
    except MemoryValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    await container.event_bus.publish("memory.updated", {"memory": memory})
    return {"memory": memory}


@router.delete("/api/memory/{memory_id}")
async def delete_memory(
    memory_id: int,
    container: ContainerDep,
) -> dict[str, object]:
    """Permanently delete a stored long-term memory."""
    deleted = await container.long_term_memory.delete_memory(memory_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory not found")
    await container.event_bus.publish("memory.deleted", {"memory_id": memory_id})
    return {"deleted": True, "memory_id": memory_id}
