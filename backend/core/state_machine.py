"""Central 8-state assistant lifecycle state machine."""

import asyncio
from enum import StrEnum

from core.errors import InvalidStateTransitionError
from core.events import EventBus


class AssistantState(StrEnum):
    """Canonical states matching both backend services and the desktop avatar."""

    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    EXECUTING_ACTION = "executing_action"
    ERROR = "error"
    OFFLINE = "offline"


ALLOWED_TRANSITIONS: dict[AssistantState, set[AssistantState]] = {
    AssistantState.IDLE: {
        AssistantState.LISTENING,
        AssistantState.PROCESSING,
        AssistantState.SPEAKING,
        AssistantState.ERROR,
        AssistantState.OFFLINE,
    },
    AssistantState.LISTENING: {
        AssistantState.PROCESSING,
        AssistantState.IDLE,
        AssistantState.ERROR,
        AssistantState.OFFLINE,
    },
    AssistantState.PROCESSING: {
        AssistantState.EXECUTING_ACTION,
        AssistantState.SPEAKING,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.EXECUTING_ACTION: {
        AssistantState.PROCESSING,
        AssistantState.SPEAKING,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.SPEAKING: {
        AssistantState.INTERRUPTED,
        AssistantState.LISTENING,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.INTERRUPTED: {
        AssistantState.LISTENING,
        AssistantState.PROCESSING,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.ERROR: {
        AssistantState.IDLE,
        AssistantState.LISTENING,
        AssistantState.OFFLINE,
    },
    AssistantState.OFFLINE: {
        AssistantState.IDLE,
    },
}


class AssistantStateMachine:
    """Coordinates state changes across voice, AI, tools, and WebSocket UI."""

    def __init__(self, event_bus: EventBus) -> None:
        self._state = AssistantState.IDLE
        self._turn_id = 0
        self._event_bus = event_bus
        self._lock = asyncio.Lock()

    @property
    def state(self) -> AssistantState:
        """Current assistant state."""
        return self._state

    @property
    def turn_id(self) -> int:
        """Monotonic turn identifier used to cancel superseded operations."""
        return self._turn_id

    async def transition(
        self,
        target: AssistantState,
        *,
        reason: str = "",
        force: bool = False,
    ) -> AssistantState:
        """Transition to target state and broadcast `state.changed`."""
        async with self._lock:
            previous = self._state
            if target == previous:
                return self._state
            if not force and target not in ALLOWED_TRANSITIONS[previous]:
                raise InvalidStateTransitionError(f"Cannot transition from {previous} to {target}")
            if target in {AssistantState.LISTENING, AssistantState.PROCESSING} and previous in {
                AssistantState.IDLE,
                AssistantState.SPEAKING,
                AssistantState.INTERRUPTED,
                AssistantState.ERROR,
            }:
                self._turn_id += 1
            self._state = target
            turn_id = self._turn_id

        await self._event_bus.publish(
            "state.changed",
            {
                "previous": previous.value,
                "state": target.value,
                "turn_id": turn_id,
                "reason": reason,
            },
        )
        return target
