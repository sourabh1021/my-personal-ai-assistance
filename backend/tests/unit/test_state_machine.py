"""Unit tests for the 7-state AssistantStateMachine."""

import pytest

from core.errors import InvalidStateTransitionError
from core.events import EventBus
from core.state_machine import AssistantState, AssistantStateMachine


async def test_valid_transitions_and_turn_id() -> None:
    sm = AssistantStateMachine(EventBus())

    assert sm.state == AssistantState.IDLE
    assert sm.turn_id == 0

    await sm.transition(AssistantState.LISTENING, reason="wake")
    assert sm.state == AssistantState.LISTENING
    assert sm.turn_id == 1

    await sm.transition(AssistantState.PROCESSING, reason="stt_done")
    await sm.transition(AssistantState.EXECUTING_ACTION, reason="tool_run")
    await sm.transition(AssistantState.SPEAKING, reason="tts_start")
    assert sm.turn_id == 1

    await sm.transition(AssistantState.INTERRUPTED, reason="barge_in")
    assert sm.state == AssistantState.INTERRUPTED
    await sm.transition(AssistantState.LISTENING, reason="capture_interrupt")
    assert sm.turn_id == 2


async def test_invalid_transition_raises() -> None:
    sm = AssistantStateMachine(EventBus())
    with pytest.raises(InvalidStateTransitionError):
        await sm.transition(AssistantState.EXECUTING_ACTION)
