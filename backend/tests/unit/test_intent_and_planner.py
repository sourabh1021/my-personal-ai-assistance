"""Unit tests for IntentRecognizer and structured ActionPlanner validation."""

import pytest

from ai_engine.intent import IntentRecognizer, IntentType
from ai_engine.planner import ActionPlan, ActionPlanner, PlannedAction, PlanValidationError
from ai_engine.tool_registry import build_default_tool_registry
from security.permissions import PermissionManager


@pytest.mark.parametrize(
    ("utterance", "expected_intent", "expected_mode", "expected_tool"),
    [
        ("Open Notepad.", IntentType.OPEN_DESKTOP_APP, "action", "open_app"),
        ("Open VS Code.", IntentType.OPEN_DESKTOP_APP, "action", "open_app"),
        ("Open Calculator.", IntentType.OPEN_DESKTOP_APP, "action", "open_app"),
        ("Open ChatGPT.", IntentType.OPEN_PLATFORM, "action", "open_platform"),
        ("Launch Gemini.", IntentType.OPEN_PLATFORM, "action", "open_platform"),
        ("Go to Claude.", IntentType.OPEN_PLATFORM, "action", "open_platform"),
        ("Open Perplexity.", IntentType.OPEN_PLATFORM, "action", "open_platform"),
        ("Open my Google Drive.", IntentType.OPEN_PLATFORM, "action", "open_platform"),
        (
            "Search ChatGPT for machine learning.",
            IntentType.SEARCH_PLATFORM,
            "action",
            "search_platform",
        ),
        (
            "Search GitHub for MERN stack projects.",
            IntentType.SEARCH_PLATFORM,
            "action",
            "search_platform",
        ),
        (
            "Ask Gemini to explain RAG.",
            IntentType.ASK_AI_PLATFORM,
            "action",
            "search_platform",
        ),
        (
            "Search Google for Python tutorials.",
            IntentType.SEARCH_WEB,
            "action",
            "google_search",
        ),
        (
            "Search YouTube for relaxing music.",
            IntentType.YOUTUBE_SEARCH,
            "action",
            "youtube_search",
        ),
        ("Play Saiyaara.", IntentType.YOUTUBE_PLAY, "action", "youtube_play"),
        ("Find my Python project.", IntentType.FILE_SEARCH, "action", "file_search"),
        ("Pause music.", IntentType.MEDIA_CONTROL, "action", "media_control"),
        ("What is artificial intelligence?", IntentType.CHAT, "chat", None),
    ],
)
async def test_required_acceptance_intents_and_plans(
    utterance: str,
    expected_intent: IntentType,
    expected_mode: str,
    expected_tool: str | None,
) -> None:
    recognizer = IntentRecognizer()
    registry = build_default_tool_registry(PermissionManager())
    planner = ActionPlanner(registry)

    intent = await recognizer.recognize(utterance)
    assert intent.intent == expected_intent

    plan = planner.build_plan(intent)
    assert plan.mode == expected_mode
    if expected_tool is None:
        assert plan.actions == []
    else:
        assert len(plan.actions) == 1
        assert plan.actions[0].tool_name == expected_tool


def test_planner_rejects_arbitrary_or_unregistered_tools() -> None:
    planner = ActionPlanner(build_default_tool_registry(PermissionManager()))

    with pytest.raises(PlanValidationError):
        planner.validate_plan(
            ActionPlan(
                mode="action",
                intent=IntentType.OPEN_DESKTOP_APP,
                actions=[
                    PlannedAction(
                        tool_name="run_powershell",
                        arguments={"cmd": "Remove-Item -Recurse C:\\"},
                    )
                ],
            )
        )

    with pytest.raises(PlanValidationError):
        planner.validate_plan(
            ActionPlan(
                mode="action",
                intent=IntentType.OPEN_PLATFORM,
                actions=[PlannedAction(tool_name="unknown_tool", arguments={})],
            )
        )

    with pytest.raises(PlanValidationError):
        planner.validate_plan(
            ActionPlan(
                mode="action",
                intent=IntentType.OPEN_DESKTOP_APP,
                actions=[PlannedAction(tool_name="open_app", arguments={"wrong_key": 123})],
            )
        )


async def test_llm_empty_youtube_play_falls_back_to_clarification() -> None:
    class _FakeGroq:
        is_configured = True

        async def chat_completion(self, **_kwargs):
            payload = (
                '{"intent": "youtube_play", "confidence": 0.72, "parameters": {"query": ""}}'
            )
            return (payload, "m")

    recognizer = IntentRecognizer(groq_client=_FakeGroq())  # type: ignore[arg-type]
    intent = await recognizer.recognize("Please, I have a song.")
    assert intent.intent == IntentType.CHAT
    assert intent.parameters.get("clarify") is True
    assert intent.parameters.get("proposed_intent") == "youtube_play"


@pytest.mark.parametrize(
    ("utterance", "expected_intent", "expected_param_key", "expected_param_val"),
    [
        ("Please, I have a song.", IntentType.CHAT, "clarify", True),
        ("Play Saiyaara song.", IntentType.YOUTUBE_PLAY, "query", "Saiyaara"),
        ("Please, Saiyaara, Song.", IntentType.YOUTUBE_PLAY, "query", "Saiyaara"),
        ("Play any song.", IntentType.YOUTUBE_PLAY, "any_song", True),
        ("Oz Music.", IntentType.YOUTUBE_SEARCH, "query", "Oz Music"),
        (
            "Search YouTube for AI tutorials.",
            IntentType.YOUTUBE_SEARCH,
            "query",
            "AI tutorials",
        ),
        ("Open Instagram.", IntentType.OPEN_PLATFORM, "target", "Instagram"),
        ("Find a resume.", IntentType.FILE_SEARCH, "query", "resume"),
        ("Open download.", IntentType.FILE_OPEN, "target", "downloads"),
        ("Play another one.", IntentType.MEDIA_CONTROL, "action", "play_another"),
        ("Play the same song again.", IntentType.MEDIA_CONTROL, "action", "replay"),
        ("Stop the music.", IntentType.MEDIA_CONTROL, "action", "stop"),
        ("Pause it.", IntentType.MEDIA_CONTROL, "action", "pause"),
        ("Resume.", IntentType.MEDIA_CONTROL, "action", "resume"),
        ("Turn the volume up.", IntentType.MEDIA_CONTROL, "action", "volume_up"),
        ("Search for that artist.", IntentType.CHAT, "contextual_action", "search_last_artist"),
    ],
)
async def test_round6_voice_intent_cases(
    utterance: str,
    expected_intent: IntentType,
    expected_param_key: str,
    expected_param_val: object,
) -> None:
    recognizer = IntentRecognizer()
    intent = await recognizer.recognize(utterance)
    assert intent.intent == expected_intent
    assert intent.parameters.get(expected_param_key) == expected_param_val


