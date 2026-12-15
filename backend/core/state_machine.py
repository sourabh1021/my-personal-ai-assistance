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
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    EXECUTING_ACTION = "executing_action"
    ERROR = "error"
    OFFLINE = "offline"


ALLOWED_TRANSITIONS: dict[AssistantState, set[AssistantState]] = {
    AssistantState.IDLE: {
        AssistantState.LISTENING,
        AssistantState.PROCESSING,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
        AssistantState.ERROR,
        AssistantState.OFFLINE,
    },
    AssistantState.LISTENING: {
        AssistantState.PROCESSING,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
        AssistantState.IDLE,
        AssistantState.ERROR,
        AssistantState.OFFLINE,
    },
    AssistantState.PROCESSING: {
        AssistantState.THINKING,
        AssistantState.EXECUTING_ACTION,
        AssistantState.SPEAKING,
        AssistantState.INTERRUPTED,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.THINKING: {
        AssistantState.EXECUTING_ACTION,
        AssistantState.SPEAKING,
        AssistantState.INTERRUPTED,
        AssistantState.PROCESSING,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.EXECUTING_ACTION: {
        AssistantState.PROCESSING,
        AssistantState.THINKING,
        AssistantState.SPEAKING,
        AssistantState.INTERRUPTED,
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
        AssistantState.THINKING,
        AssistantState.SPEAKING,
        AssistantState.IDLE,
        AssistantState.ERROR,
    },
    AssistantState.ERROR: {
        AssistantState.IDLE,
        AssistantState.LISTENING,
        AssistantState.PROCESSING,
        AssistantState.OFFLINE,
    },
    AssistantState.OFFLINE: {
        AssistantState.IDLE,
    },
}


class AssistantStateMachine:
    """Coordinates serialized state changes across voice, AI, tools, and UI."""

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

    @staticmethod
    def is_valid_transition(source: AssistantState, target: AssistantState) -> bool:
        """Return whether `source -> target` is permitted by the canonical table."""
        return source == target or target in ALLOWED_TRANSITIONS.get(source, set())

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

    async def begin_processing(
        self, *, reason: str = "turn.processing"
    ) -> tuple[AssistantState, int]:
        """Safely transition to PROCESSING, preempting lingering SPEAKING state if active."""
        transitions_to_emit: list[tuple[AssistantState, AssistantState, int, str]] = []
        async with self._lock:
            previous = self._state
            if previous == AssistantState.PROCESSING:
                return self._state, self._turn_id

            if previous == AssistantState.SPEAKING:
                self._state = AssistantState.INTERRUPTED
                transitions_to_emit.append(
                    (previous, AssistantState.INTERRUPTED, self._turn_id, f"{reason}.preempt")
                )
                previous = AssistantState.INTERRUPTED

            if previous in {
                AssistantState.IDLE,
                AssistantState.INTERRUPTED,
                AssistantState.ERROR,
                AssistantState.OFFLINE,
            }:
                self._turn_id += 1
            elif previous == AssistantState.THINKING or previous == AssistantState.EXECUTING_ACTION:
                pass

            self._state = AssistantState.PROCESSING
            turn_id = self._turn_id
            transitions_to_emit.append((previous, AssistantState.PROCESSING, turn_id, reason))

        for prev_state, next_state, tid, msg_reason in transitions_to_emit:
            await self._event_bus.publish(
                "state.changed",
                {
                    "previous": prev_state.value,
                    "state": next_state.value,
                    "turn_id": tid,
                    "reason": msg_reason,
                },
            )
        return AssistantState.PROCESSING, turn_id

    async def finish_speaking(
        self,
        target: AssistantState,
        *,
        expected_turn_id: int | None = None,
        reason: str = "tts.finished",
    ) -> AssistantState:
        """Release SPEAKING cleanly unless a newer turn already superseded it."""
        if target not in {
            AssistantState.IDLE,
            AssistantState.LISTENING,
            AssistantState.INTERRUPTED,
            AssistantState.ERROR,
        }:
            target = AssistantState.IDLE

        async with self._lock:
            previous = self._state
            if previous != AssistantState.SPEAKING:
                return previous
            if expected_turn_id is not None and expected_turn_id != self._turn_id:
                return previous
            if target == AssistantState.LISTENING:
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
