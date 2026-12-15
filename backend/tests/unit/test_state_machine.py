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


async def test_thinking_and_speaking_preemption_prevent_race_crash() -> None:
    bus = EventBus()
    sm = AssistantStateMachine(bus)

    await sm.transition(AssistantState.LISTENING, reason="mic.ready")
    await sm.transition(AssistantState.PROCESSING, reason="stt.done")
    await sm.transition(AssistantState.THINKING, reason="ai.thinking")
    assert sm.state == AssistantState.THINKING

    await sm.transition(AssistantState.SPEAKING, reason="tts.started")
    assert sm.state == AssistantState.SPEAKING
    prev_turn = sm.turn_id

    # Fast turn during SPEAKING must preempt cleanly without InvalidStateTransitionError
    next_state, new_turn = await sm.begin_processing(reason="fast.utterance")
    assert next_state == AssistantState.PROCESSING
    assert new_turn == prev_turn + 1
    assert sm.state == AssistantState.PROCESSING

    # Stale finish_speaking for old turn must NOT overwrite PROCESSING back to IDLE/LISTENING
    res = await sm.finish_speaking(AssistantState.IDLE, expected_turn_id=prev_turn)
    assert res == AssistantState.PROCESSING
    assert sm.state == AssistantState.PROCESSING

    await sm.transition(AssistantState.SPEAKING, reason="tts.started")
    released = await sm.finish_speaking(AssistantState.LISTENING, reason="tts.finished")
    assert released == AssistantState.LISTENING
    assert sm.state == AssistantState.LISTENING


async def test_invalid_transition_raises() -> None:
    sm = AssistantStateMachine(EventBus())
    with pytest.raises(InvalidStateTransitionError):
        await sm.transition(AssistantState.EXECUTING_ACTION)
