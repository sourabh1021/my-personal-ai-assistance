"""Assistant conversation, AI verification, and tool registry inspection routes."""

import asyncio

from fastapi import APIRouter
from pydantic import BaseModel, Field

from api.deps import ContainerDep
from core.state_machine import AssistantState

router = APIRouter(prefix="/api/assistant", tags=["assistant"])


class AssistantMessageRequest(BaseModel):
    """Incoming user text command."""

    content: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    user_confirmed: bool = False
    speak: bool = False


@router.get("/conversation")
async def get_active_conversation(container: ContainerDep) -> dict[str, object]:
    """Return active conversation metadata and persisted messages."""
    conversation = await container.conversations.get_or_create_active_conversation()
    messages = await container.conversations.list_messages(conversation["id"])
    return {
        "conversation": conversation,
        "messages": messages,
    }


@router.delete("/conversation")
async def clear_active_conversation(container: ContainerDep) -> dict[str, object]:
    """Clear messages in the active conversation."""
    conversation = await container.conversations.get_or_create_active_conversation()
    deleted = await container.conversations.clear_messages(conversation["id"])
    await container.event_bus.publish(
        "conversation.cleared",
        {"conversation_id": conversation["id"], "deleted": deleted},
    )
    return {"conversation_id": conversation["id"], "deleted": deleted}


@router.post("/message")
async def send_message(
    body: AssistantMessageRequest,
    container: ContainerDep,
) -> dict[str, object]:
    """Process a user message through intent, planning, tools, or Groq AI."""
    stream_handle = None
    if body.speak:
        container.voice_manager.bind_loop(asyncio.get_running_loop())
        stream_handle = container.voice_manager.begin_speech_stream(kind="response")

    try:
        result = await container.conversation_engine.process_user_message(
            body.content,
            conversation_id=body.conversation_id,
            input_mode="text",
            user_confirmed=body.user_confirmed,
            on_sentence=stream_handle.push_sentence if stream_handle is not None else None,
        )
    finally:
        if stream_handle is not None:
            stream_handle.finish()

    return {
        "conversation_id": result.conversation_id,
        "user_message": result.user_message,
        "assistant_message": result.assistant_message,
        "spoken_text": result.spoken_text,
        "intent": result.intent.model_dump(),
        "plan": result.plan.model_dump(),
        "model_used": result.model_used,
        "error_code": result.error_code,
        "speech_id": stream_handle.speech_id if stream_handle is not None else None,
        "timings": result.timings,
        "detected_language": result.detected_language,
        "response_language": result.response_language,
        "is_code_switched": result.is_code_switched,
    }


@router.post("/verify-ai")
async def verify_ai_connection(container: ContainerDep) -> dict[str, object]:
    """Verify live Groq credentials and accessible preferred/fallback models."""
    res = await container.groq_client.verify_models()
    return {
        "connected": res.connected,
        "preferred_model": res.preferred_model,
        "fallback_model": container.groq_client.fallback_model,
        "active_model": res.active_model,
        "preferred_available": res.preferred_available,
        "available_models_count": len(res.available_models),
        "available_models": res.available_models[:25],
        "error_code": res.error_code,
        "last_model_error": container.groq_client.last_model_error,
        "message": res.message,
    }


@router.get("/tools")
async def list_registered_tools(container: ContainerDep) -> dict[str, object]:
    """List authorized tools registered in ToolRegistry."""
    return {"tools": container.tool_registry.list_tools()}


@router.post("/stop")
async def stop_active_turn(container: ContainerDep) -> dict[str, object]:
    """Interrupt speech playback and return assistant safely to idle state."""
    container.voice_manager.interrupt_speech(reason="user.stop")
    await container.state_machine.transition(AssistantState.IDLE, reason="user.stop", force=True)
    return {"state": container.state_machine.state.value}
