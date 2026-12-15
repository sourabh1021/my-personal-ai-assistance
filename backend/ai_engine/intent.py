"""Natural-language intent recognition combining deterministic rules and Groq fallback."""

import json
import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_engine.contextual_results import parse_ordinal_selection
from ai_engine.groq_client import AIServiceError, GroqClient
from ai_engine.prompts import INTENT_CLASSIFICATION_PROMPT
from automation.app_launcher import ALIAS_TO_SPEC, AppLauncher
from automation.platform_registry import PlatformCategory, PlatformRegistry


class IntentType(StrEnum):
    """Supported JARVIS AI 3.0 intents."""

    CHAT = "chat"
    OPEN_PLATFORM = "open_platform"
    SEARCH_PLATFORM = "search_platform"
    ASK_AI_PLATFORM = "ask_ai_platform"
    OPEN_DESKTOP_APP = "open_desktop_app"
    SEARCH_WEB = "search_web"
    OPEN_APP = "open_app"
    OPEN_WEBSITE = "open_website"
    GOOGLE_SEARCH = "google_search"
    YOUTUBE_SEARCH = "youtube_search"
    YOUTUBE_PLAY = "youtube_play"
    YOUTUBE_CONTROL = "youtube_control"
    MEDIA_CONTROL = "media_control"
    FILE_SEARCH = "file_search"
    FILE_OPEN = "file_open"
    FILE_SELECT = "file_select"
    CONTEXT_SELECT = "context_select"
    SYSTEM_CONTROL = "system_control"
    SYSTEM_INFO = "system_info"
    WEATHER = "weather"
    NEWS = "news"
    TIME = "time"
    DATE = "date"
    CAMERA = "camera"
    SCREENSHOT = "screenshot"
    OCR = "ocr"
    DOCUMENT_ANALYZE = "document_analyze"
    IMAGE_ANALYSIS = "image_analysis"
    IMAGE_DESCRIBE = "image_describe"
    IMAGE_QUESTION_ANSWER = "image_question_answer"
    IMAGE_COMPARE = "image_compare"
    OBJECT_DETECT = "object_detect"
    OBJECT_COUNT = "object_count"
    SCENE_RECOGNIZE = "scene_recognize"
    WEBCAM_STOP = "webcam_stop"
    FACE_DETECT = "face_detect"
    VISUAL_CONTEXT_RETRIEVE = "visual_context_retrieve"
    VISUAL_CONTEXT_SEARCH = "visual_context_search"
    VISUAL_CONTEXT_COMPARE = "visual_context_compare"
    VISUAL_MEMORY_SAVE = "visual_memory_save"
    VISUAL_MEMORY_CLEAR = "visual_memory_clear"
    REMINDER = "reminder"
    NOTE = "note"
    TASK = "task"
    EMAIL_DRAFT = "email_draft"
    MEMORY_SAVE = "memory_save"
    MEMORY_RETRIEVE = "memory_retrieve"
    MEMORY_UPDATE = "memory_update"
    MEMORY_DELETE = "memory_delete"


class IntentResult(BaseModel):
    """Validated intent recognition output."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    parameters: dict[str, Any] = Field(default_factory=dict)
    source: Literal["rule", "llm", "fallback"] = "rule"
    reasoning: str = ""


KNOWN_FOLDER_ALIASES: dict[str, str] = {
    "desktop": "desktop",
    "documents": "documents",
    "document": "documents",
    "downloads": "downloads",
    "download": "downloads",
    "pictures": "pictures",
    "picture": "pictures",
    "videos": "videos",
    "video": "videos",
    "music": "music",
}

KNOWN_FOLDERS = set(KNOWN_FOLDER_ALIASES.values())

DESKTOP_PREFERRED_APPS = {
    "notepad",
    "note pad",
    "calculator",
    "calc",
    "paint",
    "mspaint",
    "ms paint",
    "file explorer",
    "explorer",
    "windows explorer",
    "command prompt",
    "cmd",
    "powershell",
    "windows powershell",
    "vs code",
    "vscode",
    "visual studio code",
    "code",
    "chrome",
    "google chrome",
    "edge",
    "microsoft edge",
    "msedge",
    "task manager",
    "taskmgr",
    "settings",
    "windows settings",
}


class IntentRecognizer:
    """Classifies user utterances into structured intents."""

    def __init__(
        self,
        groq_client: GroqClient | None = None,
        platform_registry: PlatformRegistry | None = None,
        app_launcher: AppLauncher | None = None,
    ) -> None:
        self._groq = groq_client
        self._platforms = platform_registry or PlatformRegistry()
        self._apps = app_launcher or AppLauncher()

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize whitespace for matching."""
        return re.sub(r"\s+", " ", text.strip())

    def classify_by_rules(self, text: str) -> IntentResult | None:
        """Fast deterministic classification for desktop, platform, and media commands."""
        norm = self.normalize(text)
        norm_trimmed = norm.rstrip(".!?")
        lower = norm_trimmed.lower()

        # Strip conversational filler / wake prefixes for deterministic action matching
        cmd_clean = norm_trimmed
        for _ in range(3):
            updated = re.sub(
                r"^(?:(?:hey\s+)?jarvis|please|can you|could you|would you)[\s,]+",
                "",
                cmd_clean,
                flags=re.IGNORECASE,
            ).strip()
            if updated == cmd_clean:
                break
            cmd_clean = updated
        cmd_lower = cmd_clean.lower()

        if not lower:
            return IntentResult(intent=IntentType.CHAT, confidence=1.0, source="rule")

        # 1. Conversational / informational questions (exclude personal memory queries)
        if (
            re.match(
                r"^(what is|what are|who is|why |how does|explain |define |tell me about )",
                lower,
            )
            and not re.match(r"^(what is my|what are my)\b", lower)
            and not any(
                kw in lower
                for kw in (
                    "time",
                    "date",
                    "on my screen",
                    "the screen",
                    "this error",
                    "application is",
                    "currently open",
                    "visible on",
                    "visible text",
                    "click next",
                    "this image",
                    "this picture",
                    "this photo",
                    "this screenshot",
                    "this chart",
                    "the chart",
                    "this graph",
                    "the graph",
                    "this diagram",
                    "the diagram",
                    "this document",
                    "the document",
                    "this invoice",
                    "this pdf",
                    "this table",
                    "these two",
                    "environment is",
                    "people are",
                    "objects are",
                    "faces are",
                    "in front of the camera",
                    "earlier",
                    "previous",
                    "showed",
                    "ram",
                    "cpu",
                    "disk",
                    "battery",
                    "memory",
                )
            )
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.95,
                parameters={"topic": norm},
                source="rule",
                reasoning="General knowledge/explanation question",
            )

        # 2. Time & Date
        if re.search(r"\b(what time is it|current time|tell me the time)\b", lower):
            return IntentResult(intent=IntentType.TIME, confidence=0.96, source="rule")
        if re.search(r"\b(what is today'?s date|current date|today'?s date)\b", lower):
            return IntentResult(intent=IntentType.DATE, confidence=0.96, source="rule")

        # 2.5 Contextual ordinal / follow-up selection (BEFORE platform, app, or media rules)
        if ordinal_ref := parse_ordinal_selection(cmd_clean):
            is_bare_numeric_file = (
                not ordinal_ref.is_last
                and not ordinal_ref.is_previous_result
                and ordinal_ref.preferred_type is None
                and ordinal_ref.action_verb in {"open", "select", "choose", "reveal"}
                and bool(
                    re.match(
                        r"^(?:open containing folder for|reveal|open|select|choose)"
                        r"\s+(?:the\s+)?(?:number|result|#)?\s*\d+$",
                        cmd_lower,
                    )
                )
            )
            if is_bare_numeric_file and ordinal_ref.position is not None:
                return IntentResult(
                    intent=IntentType.FILE_SELECT,
                    confidence=0.96,
                    parameters={
                        "index": ordinal_ref.position,
                        "open_containing": ordinal_ref.open_containing,
                    },
                    source="rule",
                    reasoning="Numeric selection of recent search result",
                )
            return IntentResult(
                intent=IntentType.CONTEXT_SELECT,
                confidence=0.97,
                parameters={
                    "index": ordinal_ref.position,
                    "is_last": ordinal_ref.is_last,
                    "is_previous": ordinal_ref.is_previous_result,
                    "open_containing": ordinal_ref.open_containing,
                    "preferred_type": ordinal_ref.preferred_type,
                    "action_verb": ordinal_ref.action_verb,
                },
                source="rule",
                reasoning="Contextual ordinal selection from recent session results",
            )

        # 3. Media controls & YouTube hierarchy (BEFORE website/application lookup)
        if re.match(
            r"^(?:(?:i have|i've got|i got|i want)\s+(?:a\s+)?song|"
            r"i\s+want\s+to\s+play\s+a\s+song|play\s+song)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.95,
                parameters={
                    "clarify": True,
                    "proposed_intent": "youtube_play",
                    "clarify_message": "Which song would you like me to play?",
                },
                source="rule",
                reasoning="User mentioned a song without naming a title; ask for clarification",
            )

        if re.match(
            r"^(?:play\s+(?:any|a\s+random|random)\s+(?:song|music)|"
            r"play\s+(?:music|a\s+song|something)|"
            r"start\s+(?:playing|the\s+music)|"
            r"put\s+on\s+(?:some\s+)?music|"
            r"(?:i\s+want\s+to\s+|let'?s\s+)listen\s+to\s+music|"
            r"play\s+something|i\s+want\s+some\s+background\s+music|"
            r"play\s+my\s+favo(?:u)?rite\s+songs|play\s+music\s+on\s+youtube)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.YOUTUBE_PLAY,
                confidence=0.95,
                parameters={"query": "popular trending song", "any_song": True},
                source="rule",
                reasoning="General music playback request routed to YouTube",
            )

        if re.match(
            r"^(?:(?:play\s+)?another\s+(?:one|song|track)|"
            r"(?:play\s+)?a\s+different\s+(?:song|track))$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.96,
                parameters={"action": "play_another"},
                source="rule",
                reasoning="Contextual request to play a different song",
            )

        if re.match(
            r"^(?:play\s+(?:the\s+same\s+song|it|this\s+song)\s+again|"
            r"replay(?:\s+(?:that|the|this)\s+song)?|same\s+song\s+again|"
            r"start\s+from\s+(?:the\s+)?beginning|start\s+(?:the\s+)?song\s+again)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.96,
                parameters={"action": "replay"},
                source="rule",
                reasoning="Contextual request to replay the current/previous song",
            )

        if re.match(
            r"^(?:repeat\s+(?:this|the)\s+(?:song|track)|turn\s+repeat\s+on)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.95,
                parameters={"action": "repeat_on"},
                source="rule",
                reasoning="Enable repeat mode for active track",
            )

        if re.match(r"^(?:turn\s+repeat\s+off|stop\s+repeating)$", cmd_lower):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.95,
                parameters={"action": "repeat_off"},
                source="rule",
                reasoning="Disable repeat mode",
            )

        if re.match(
            r"^(?:skip\s+forward(?:\s+\d+\s+seconds?)?|fast\s+forward(?:\s+a\s+little)?)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.94,
                parameters={"action": "seek_forward"},
                source="rule",
                reasoning="Seek forward media control request",
            )

        if re.match(
            r"^(?:go\s+back\s+\d+\s+seconds?|rewind(?:\s+a\s+little|\s+the\s+song)?)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.94,
                parameters={"action": "seek_backward"},
                source="rule",
                reasoning="Seek backward media control request",
            )

        if re.match(
            r"^(?:search|find)(?:\s+for)?\s+(?:that|this|the)\s+(?:artist|singer|channel)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.95,
                parameters={"contextual_action": "search_last_artist"},
                source="rule",
                reasoning="Contextual request to search for the previously played artist",
            )

        if m_vol := re.match(
            r"^(?:set|change|put)\s+(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*(?:%|percent)?$",
            cmd_lower,
        ):
            pct = max(0, min(100, int(m_vol.group(1))))
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.97,
                parameters={"action": "volume_set", "volume_percent": pct},
                source="rule",
                reasoning=f"Explicit volume percentage set to {pct}%",
            )

        if re.match(
            r"^(?:set\s+(?:the\s+)?volume\s+(?:to\s+)?(?:max|maximum|full)|max\s+volume)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.96,
                parameters={"action": "volume_set", "volume_percent": 100},
                source="rule",
                reasoning="Set volume to maximum (100%)",
            )

        if re.match(
            r"^(?:keep|set)\s+(?:the\s+)?volume\s+(?:to\s+)?low$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.MEDIA_CONTROL,
                confidence=0.95,
                parameters={"action": "volume_set", "volume_percent": 20},
                source="rule",
                reasoning="Set volume low (20%)",
            )

        media_map = {
            (
                r"^(?:pause|pause it|pause this|pause playback|"
                r"pause (?:the |my )?(?:music|playback|video|song)|"
                r"stop temporarily|hold on|wait a minute|"
                r"put (?:the )?(?:music|song) on hold|"
                r"stop (?:the )?(?:music|song) for a (?:moment|second))$"
            ): "pause",
            (
                r"^(?:play|resume|resume it|resume (?:the |my )?(?:music|playback|video|song)|"
                r"unpause|continue|continue playing|continue (?:the )?(?:song|music)|"
                r"start again|carry on|play again|play this track|resume playback|"
                r"start where you stopped|continue from where we left off|"
                r"play (?:the )?paused song|let'?s continue listening)$"
            ): "resume",
            (
                r"^(?:next|next song|next video|next track|next music|play next|"
                r"play the next song|skip|skip song|skip track|"
                r"skip (?:this|the) (?:song|track|video)|move to the next song|"
                r"change (?:the )?(?:song|track)|play something else|"
                r"i'?m not liking this song|forward to the next track|go to the next video)$"
            ): "next",
            (
                r"^(?:previous|previous song|previous video|previous track|go back|"
                r"play (?:the )?last song|return to (?:the )?previous track|"
                r"(?:i want )?(?:the )?previous song|go to (?:the )?earlier song|"
                r"play (?:the )?song before this)$"
            ): "previous",
            (
                r"^(?:stop|stop it|stop (?:the |my )?(?:music|playback|playing|video|song)|"
                r"stop youtube(?: music)?|turn off (?:the )?music|end playback|"
                r"stop this track|enough,? stop|that'?s enough|"
                r"i don'?t want to listen anymore|shut off (?:the )?music|"
                r"stop (?:the )?audio|end (?:the )?current song)$"
            ): "stop",
            (
                r"^(?:volume up|increase (?:the )?volume(?:\s+(?:a little|a bit|slightly|up))?|"
                r"turn (?:the )?volume up|turn it up|make it louder|louder)$"
            ): "volume_up",
            (
                r"^(?:volume down|decrease (?:the )?volume(?:\s+(?:a little|a bit|slightly|down))?|"
                r"turn (?:the )?volume down|"
                r"lower (?:the )?volume(?:\s+(?:a little|a bit|slightly))?|"
                r"reduce (?:the )?volume(?:\s+(?:a little|a bit|slightly))?|"
                r"turn it down|make it quieter|quieter)$"
            ): "volume_down",
            r"^(?:mute|mute audio|mute (?:the )?volume|mute sound)$": "mute",
            r"^(?:unmute|unmute audio|unmute (?:the )?volume|unmute sound)$": "unmute",
        }
        for pattern, action in media_map.items():
            if re.match(pattern, cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.97,
                    parameters={"action": action},
                    source="rule",
                    reasoning=f"Media control command: {action}",
                )

        # 4. YouTube search and playback
        if m := re.match(
            r"^(?:search(?:\s+on)?\s+youtube\s+for|youtube\s+search)\s+(.+)$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.YOUTUBE_SEARCH,
                confidence=0.96,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="YouTube search request",
            )

        if m := re.match(
            r"^(?:(?:i want to |i'd like to |please )?watch|put on|play)\s+(.+?)\s+on youtube$",
            cmd_clean,
            re.IGNORECASE,
        ):
            raw_q = re.sub(r"^(?:some|a|an)\s+", "", m.group(1).strip(), flags=re.IGNORECASE)
            return IntentResult(
                intent=IntentType.YOUTUBE_PLAY,
                confidence=0.95,
                parameters={"query": raw_q or m.group(1).strip()},
                source="rule",
                reasoning="YouTube watch/play request",
            )

        if m := re.match(r"^play\s+(?:some\s+)?(.+?)(?:\s+on youtube)?$", cmd_clean, re.IGNORECASE):
            raw_q = m.group(1).strip().strip(",")
            cleaned_q = re.sub(r",?\s+song$", "", raw_q, flags=re.IGNORECASE).strip() or raw_q
            return IntentResult(
                intent=IntentType.YOUTUBE_PLAY,
                confidence=0.95,
                parameters={"query": cleaned_q},
                source="rule",
                reasoning="YouTube song/video playback request",
            )

        if m := re.match(r"^(.+?),\s*song$", cmd_clean, re.IGNORECASE):
            title_q = m.group(1).strip()
            if title_q:
                return IntentResult(
                    intent=IntentType.YOUTUBE_PLAY,
                    confidence=0.92,
                    parameters={"query": title_q},
                    source="rule",
                    reasoning="YouTube song playback request",
                )

        if re.match(r"^[a-z0-9][a-z0-9\s'&-]{1,40}\bmusic$", cmd_clean, re.IGNORECASE):
            return IntentResult(
                intent=IntentType.YOUTUBE_SEARCH,
                confidence=0.88,
                parameters={"query": cmd_clean},
                source="rule",
                reasoning="Music query routed to YouTube search",
            )

        # 5. Ask AI platform: "Ask Claude to explain neural networks" / "Ask Gemini how to..."
        if m := re.match(
            r"^ask\s+([a-z0-9.\s-]+?)\s+(?:to|about|for|how|what|why)\s+(.+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            raw_plat = m.group(1).strip()
            rest = m.group(2).strip()
            # Keep "how/what/why" inside the prompt when matched without "to"
            full_match = re.match(
                r"^ask\s+([a-z0-9.\s-]+?)\s+(?:to\s+)?((?:how|what|why)\s+.+|.+)$",
                norm_trimmed,
                re.IGNORECASE,
            )
            prompt_text = full_match.group(2).strip() if full_match else rest
            if prompt_text.lower().startswith("to "):
                prompt_text = prompt_text[3:].strip()
            platform_entry = self._platforms.resolve(raw_plat)
            if platform_entry is not None or raw_plat.lower() in {"chatgpt", "gemini", "claude"}:
                return IntentResult(
                    intent=IntentType.ASK_AI_PLATFORM,
                    confidence=0.95,
                    parameters={"platform": raw_plat, "query": prompt_text},
                    source="rule",
                    reasoning="AI platform query request",
                )

        # 6. Google / Web search (handles natural "Open Google search for ..." too)
        if m := re.match(
            r"^(?:(?:open|launch|start|go to|run)\s+google(?:\s+search)?\s+for|"
            r"search(?:\s+on)?\s+google\s+for|google\s+search(?:\s+for)?|google\s+for|google)\s+(.+)$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.SEARCH_WEB,
                confidence=0.96,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="Web search on Google",
            )

        if (
            not re.search(
                r"\b(?:file|files|folder|folders|document|documents|pdf|resume|drive|disk)\b",
                cmd_lower,
            )
            and (
                m := re.match(
                    r"^search\s+(?:(?:the\s+)?web\s+|online\s+)?for\s+(.+)$",
                    cmd_clean,
                    re.IGNORECASE,
                )
            )
        ):
            return IntentResult(
                intent=IntentType.SEARCH_WEB,
                confidence=0.92,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="General web search request",
            )

        # 6.5 Session visual memory commands (checked before platform search / file search)
        if re.search(
            r"\b(clear|reset)\s+(?:the\s+)?visual\s+(?:session|memory|context)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.VISUAL_MEMORY_CLEAR,
                confidence=0.96,
                parameters={},
                source="rule",
                reasoning="Clear temporary visual session context",
            )
        if re.search(
            r"\b(remember what i just showed|remember this (?:visual )?summary|"
            r"save (?:this )?visual summary"
            r"(?:\s+to\s+(?:long[- ]term\s+)?memory)?|"
            r"save what (?:i )?(?:just )?showed(?: you)? to memory)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.VISUAL_MEMORY_SAVE,
                confidence=0.96,
                parameters={},
                source="rule",
                reasoning="Explicitly promote recent visual summary to long-term memory",
            )
        if re.search(
            r"\b(compare (?:it|this(?: image| screenshot)?) with the (?:previous|earlier) "
            r"(?:one|screenshot|image|photo|picture)|"
            r"what changed between these two (?:screenshots|images))\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.VISUAL_CONTEXT_COMPARE,
                confidence=0.95,
                parameters={"question": cmd_clean},
                source="rule",
                reasoning="Compare current visual context against earlier visual item",
            )
        if m := re.match(
            r"^search\s+(?:in\s+|my\s+)?visual\s+(?:memory|context)\s+(?:for\s+)?(.+)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.VISUAL_CONTEXT_SEARCH,
                confidence=0.96,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="Search temporary visual session context",
            )
        if re.search(
            r"\b(?:find|search)\s+(?:the\s+)?(?:diagram|chart|image|screenshot|picture|photo)"
            r"(?:\s+i\s+(?:just\s+)?(?:showed|uploaded)\s*(?:earlier|before)?)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.VISUAL_CONTEXT_SEARCH,
                confidence=0.95,
                parameters={"query": cmd_clean},
                source="rule",
                reasoning="Search temporary visual session context",
            )
        if re.search(
            r"\b(what was in the (?:last|previous|earlier) (?:image|screenshot|picture|photo)|"
            r"what was in the image i showed(?: you)? earlier|"
            r"what did i show you (?:earlier|before)|"
            r"what did you detect (?:earlier|before)|"
            r"how many objects were visible earlier)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.VISUAL_CONTEXT_RETRIEVE,
                confidence=0.95,
                parameters={"query": cmd_clean},
                source="rule",
                reasoning="Retrieve recent visual session context",
            )

        # 7. Search inside a specific platform: "Search GitHub for ...", "Search on ChatGPT for ..."
        if m := re.match(
            r"^search(?:\s+on|\s+in)?\s+([a-z0-9.\s-]+?)\s+(?:for|about)\s+(.+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            raw_plat = m.group(1).strip()
            query = m.group(2).strip()
            if raw_plat.lower() not in {
                "files",
                "folders",
                "my files",
                "computer",
                "pc",
                "visual memory",
                "visual context",
            }:
                return IntentResult(
                    intent=IntentType.SEARCH_PLATFORM,
                    confidence=0.94,
                    parameters={"platform": raw_plat, "query": query},
                    source="rule",
                    reasoning=f"Platform-scoped search on {raw_plat}",
                )

        # 8. File search / selection / open
        if m := re.match(
            r"^(?:open containing folder for|reveal)\s+(?:number|result|#)?\s*(\d+)$",
            lower,
        ):
            return IntentResult(
                intent=IntentType.FILE_SELECT,
                confidence=0.96,
                parameters={"index": int(m.group(1)), "open_containing": True},
                source="rule",
            )

        if m := re.match(r"^(?:open|select|choose)\s+(?:number|result|#)?\s*(\d+)$", lower):
            return IntentResult(
                intent=IntentType.FILE_SELECT,
                confidence=0.96,
                parameters={"index": int(m.group(1))},
                source="rule",
            )

        if (
            not re.search(
                r"\bin this (?:image|picture|photo|screenshot)\b", cmd_lower
            )
            and not re.search(
                r"\b(?:i showed|uploaded)\s+(?:earlier|before)\b", cmd_lower
            )
            and (
                m := re.match(
                    r"^(?:find|search|locate)\s+(?:my\s+|for\s+|files?\s+|folders?\s+)*(?:called\s+)?(.+)$",
                    cmd_clean,
                    re.IGNORECASE,
                )
            )
        ):
            query = m.group(1).strip()
            ext_match = re.match(r"^\*?\.([a-z0-9]{1,8})\s+files?$", query, re.IGNORECASE)
            if ext_match:
                return IntentResult(
                    intent=IntentType.FILE_SEARCH,
                    confidence=0.93,
                    parameters={"query": "", "extension": ext_match.group(1)},
                    source="rule",
                    reasoning="Extension file search command",
                )
            query_clean = re.sub(r"^(?:a|an|the)\s+", "", query, flags=re.IGNORECASE).strip()
            return IntentResult(
                intent=IntentType.FILE_SEARCH,
                confidence=0.93,
                parameters={"query": query_clean or query},
                source="rule",
                reasoning="Local file/folder search command",
            )

        # 8.5 Webcam activation/stop checked before generic 'open/start <target>' rule
        if re.search(
            r"\b(stop|turn off|disable|close)\s+(?:the\s+)?(?:webcam|camera(?:\s+vision)?)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.WEBCAM_STOP,
                confidence=0.96,
                parameters={},
                source="rule",
                reasoning="Immediate webcam stop and hardware release request",
            )
        if re.search(
            r"\b(start|turn on|enable|open)\s+(?:the\s+)?(?:webcam|camera(?:\s+vision)?)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.CAMERA,
                confidence=0.96,
                parameters={"action": "start"},
                source="rule",
                reasoning="Explicit webcam activation request",
            )

        # 9. Open / Launch / Go to / Visit (Desktop App vs Folder vs Platform/Website)
        if m := re.match(
            r"^(?:open|launch|start|run|go to|visit)\s+(.+)$",
            cmd_clean,
            re.IGNORECASE,
        ):
            target_orig = m.group(1).strip()
            target_clean = re.sub(r"^(?:my|the)\s+", "", target_orig, flags=re.IGNORECASE).strip()
            target_lower = target_clean.lower()

            if m_doc := re.match(
                r"^(?:recent\s+)?([a-z0-9]{2,6})\s+(?:document|file)s?$",
                target_lower,
            ):
                return IntentResult(
                    intent=IntentType.FILE_SEARCH,
                    confidence=0.92,
                    parameters={"query": "", "extension": m_doc.group(1)},
                    source="rule",
                    reasoning="File search by requested document extension",
                )

            if target_lower in {"project folder", "my project folder", "project directory"}:
                return IntentResult(
                    intent=IntentType.FILE_SEARCH,
                    confidence=0.92,
                    parameters={"query": "project"},
                    source="rule",
                    reasoning="Project folder search command",
                )

            if target_lower in KNOWN_FOLDER_ALIASES:
                return IntentResult(
                    intent=IntentType.FILE_OPEN,
                    confidence=0.95,
                    parameters={"target": KNOWN_FOLDER_ALIASES[target_lower]},
                    source="rule",
                )

            if target_lower in DESKTOP_PREFERRED_APPS or target_lower in ALIAS_TO_SPEC:
                return IntentResult(
                    intent=IntentType.OPEN_DESKTOP_APP,
                    confidence=0.97,
                    parameters={"app_name": target_clean},
                    source="rule",
                    reasoning="Core Windows desktop application",
                )

            platform_entry = self._platforms.resolve(target_clean)
            if platform_entry is not None:
                # Prefer installed desktop app if user didn't specify "web" and app exists locally
                if (
                    "web" not in target_lower
                    and platform_entry.category != PlatformCategory.AI
                    and self._apps.is_known_app_name(target_clean)
                ):
                    return IntentResult(
                        intent=IntentType.OPEN_DESKTOP_APP,
                        confidence=0.92,
                        parameters={"app_name": target_clean},
                        source="rule",
                        reasoning="Installed desktop application preferred",
                    )
                return IntentResult(
                    intent=IntentType.OPEN_PLATFORM,
                    confidence=0.96,
                    parameters={"target": target_clean},
                    source="rule",
                    reasoning=f"Known platform: {platform_entry.name}",
                )

            if target_lower.startswith(("http://", "https://")) or "." in target_lower:
                return IntentResult(
                    intent=IntentType.OPEN_PLATFORM,
                    confidence=0.92,
                    parameters={"target": target_orig},
                    source="rule",
                )

            if self._apps.is_known_app_name(target_clean):
                return IntentResult(
                    intent=IntentType.OPEN_DESKTOP_APP,
                    confidence=0.91,
                    parameters={"app_name": target_clean},
                    source="rule",
                    reasoning="Discovered Windows Start Menu application",
                )

            # Unknown platform/app -> route through controlled open_platform/resolver
            return IntentResult(
                intent=IntentType.OPEN_PLATFORM,
                confidence=0.78,
                parameters={"target": target_clean},
                source="rule",
                reasoning="Unrecognized platform/app routed to safe resolver",
            )

        # 10. System controls & monitoring
        if re.search(r"\b(ram|memory usage|cpu|disk|battery)\b", lower):
            return IntentResult(
                intent=IntentType.SYSTEM_INFO,
                confidence=0.92,
                parameters={"query": norm},
                source="rule",
            )
        if re.search(r"\b(volume|mute|unmute|brightness|shutdown|restart|lock)\b", lower):
            return IntentResult(
                intent=IntentType.SYSTEM_CONTROL,
                confidence=0.9,
                parameters={"raw_command": norm},
                source="rule",
            )

        # 11. Vision
        if re.search(
            r"\b(stop|turn off|disable|close)\s+(?:the\s+)?(?:webcam|camera(?:\s+vision)?)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.WEBCAM_STOP,
                confidence=0.96,
                parameters={},
                source="rule",
                reasoning="Immediate webcam stop and hardware release request",
            )
        if re.search(
            r"\b(start|turn on|enable|open)\s+(?:the\s+)?(?:webcam|camera(?:\s+vision)?)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.CAMERA,
                confidence=0.96,
                parameters={"action": "start"},
                source="rule",
                reasoning="Explicit webcam activation request",
            )
        if re.search(
            r"\b(detect faces|how many (?:people|faces) are in front of (?:the )?camera|"
            r"how many faces are (?:visible|there)|"
            r"(?:are there |is anyone )?in front of (?:the )?camera|"
            r"check (?:for )?faces)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.FACE_DETECT,
                confidence=0.95,
                parameters={},
                source="rule",
                reasoning="Live webcam face detection query",
            )
        if re.search(
            r"\b(what kind of environment|recognize (?:the )?scene|what scene is this|"
            r"classify (?:the )?scene)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.SCENE_RECOGNIZE,
                confidence=0.95,
                parameters={},
                source="rule",
                reasoning="Local Places365 scene recognition request",
            )
        if re.search(
            r"\b(how many objects are (?:visible|there|detected)|"
            r"count (?:all|the) objects)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.OBJECT_DETECT,
                confidence=0.95,
                parameters={
                    "prefer_screenshot": "screenshot" in cmd_lower or "screen" in cmd_lower
                },
                source="rule",
                reasoning="Count all detected objects via local YOLOX detector",
            )
        if m := re.search(
            r"\b(?:how many|count(?: the)?|find all)\s+([a-z][a-z\s]{1,28}?)"
            r"(?:\s+(?:are visible|are there|in this (?:image|picture|photo|screenshot)|"
            r"visible|here))?[\?\.]*$",
            cmd_lower,
        ):
            raw_cls = m.group(1).strip()
            singular_map = {
                "people": "person",
                "persons": "person",
                "laptops": "laptop",
                "chairs": "chair",
                "cars": "car",
                "monitors": "tv",
                "phones": "cell phone",
                "bottles": "bottle",
                "cups": "cup",
                "books": "book",
                "tables": "dining table",
                "desks": "dining table",
            }
            norm_cls = singular_map.get(raw_cls, raw_cls.rstrip("s"))
            return IntentResult(
                intent=IntentType.OBJECT_COUNT,
                confidence=0.94,
                parameters={"target_class": norm_cls},
                source="rule",
                reasoning="Local object counting / filtering request",
            )
        if re.search(
            r"\b(detect(?: the)? objects|identify(?: the)? objects|run object detection)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.OBJECT_DETECT,
                confidence=0.95,
                parameters={
                    "prefer_screenshot": "screenshot" in cmd_lower or "screen" in cmd_lower
                },
                source="rule",
                reasoning="Local ONNX object detection request",
            )
        if re.search(
            r"\bcompare\b.*\b(two|images?|pictures?|photos?|screenshots?)\b|"
            r"\bwhat changed between\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.IMAGE_COMPARE,
                confidence=0.95,
                parameters={"question": cmd_clean},
                source="rule",
                reasoning="Two-image visual comparison request",
            )
        if re.search(
            r"\b(read (?:this|the) document|summarize (?:this|the) (?:pdf|document)|"
            r"(?:in|from) this (?:document|invoice|pdf)|explain this table)\b",
            cmd_lower,
        ):
            doc_task = "qa"
            if "summarize" in cmd_lower or "summary" in cmd_lower:
                doc_task = "summarize"
            elif "date" in cmd_lower or "name" in cmd_lower:
                doc_task = "entities_dates"
            elif "table" in cmd_lower or "total" in cmd_lower or "amount" in cmd_lower:
                doc_task = "tables_numbers"
            return IntentResult(
                intent=IntentType.DOCUMENT_ANALYZE,
                confidence=0.95,
                parameters={"task": doc_task, "question": cmd_clean},
                source="rule",
                reasoning="Voice document reading / summarization / Q&A request",
            )
        if re.search(
            r"\b(describe|identify objects in|what objects are in)\b.*"
            r"\b(image|picture|photo)\b|"
            r"\bexplain (?:this|the) (?:graph|chart|diagram)\b",
            cmd_lower,
        ):
            mode = "describe"
            if "object" in cmd_lower:
                mode = "objects"
            elif any(k in cmd_lower for k in ("graph", "chart", "diagram")):
                mode = "chart_diagram"
            elif "scene" in cmd_lower:
                mode = "scene"
            return IntentResult(
                intent=IntentType.IMAGE_DESCRIBE,
                confidence=0.94,
                parameters={"mode": mode, "question": cmd_clean},
                source="rule",
                reasoning="Image description or chart/diagram understanding request",
            )
        if re.search(
            r"\b(what is in this (?:picture|image|photo)|what'?s in this (?:picture|image|photo)|"
            r"what is this (?:picture|image|photo|screenshot) showing|"
            r"what is wrong in this screenshot|what is happening in this picture|"
            r"analyze this (?:image|picture|photo|screenshot))\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.IMAGE_QUESTION_ANSWER,
                confidence=0.94,
                parameters={"question": cmd_clean},
                source="rule",
                reasoning="Visual question answering about an uploaded image or screenshot",
            )
        if (
            re.search(
                r"\b(look at my screen|what is on my screen|what'?s on my screen|"
                r"what does this window show|summarize what is displayed|"
                r"(?:take a screenshot|capture(?: my| the)? screen) and "
                r"(?:explain|analyze|summarize|describe)\b|"
                r"summarize what is visible|what should i click next|"
                r"what application is currently open|explain this error|"
                r"analyze (?:the |my )?screen)\b",
                cmd_lower,
            )
        ):
            return IntentResult(
                intent=IntentType.IMAGE_ANALYSIS,
                confidence=0.94,
                parameters={
                    "target": "screen",
                    "query": cmd_clean,
                    "mode": "window" if "window" in cmd_lower else "full",
                },
                source="rule",
                reasoning="Screen understanding / visual question answering request",
            )
        if re.search(
            r"\b(take a screenshot|capture(?: my| the)? screen|screenshot|"
            r"capture active window|capture window)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.SCREENSHOT,
                confidence=0.95,
                parameters={
                    "action": "capture",
                    "mode": "window" if "window" in cmd_lower else "full",
                },
                source="rule",
                reasoning="Screen capture request",
            )
        if re.search(
            r"\b(ocr|extract text|read text|scan text|"
            r"read (?:the )?(?:visible )?text(?:\s+on (?:my|the) screen)?|"
            r"read what'?s on my screen)\b",
            cmd_lower,
        ):
            ocr_target = (
                "image"
                if any(k in cmd_lower for k in ("image", "picture", "photo"))
                else "screen"
            )
            return IntentResult(
                intent=IntentType.OCR,
                confidence=0.94,
                parameters={
                    "target": ocr_target,
                    "mode": "window" if "window" in cmd_lower else "full",
                },
                source="rule",
                reasoning="Local OCR text extraction request",
            )
        if re.search(r"\b(capture webcam|snapshot from webcam|open webcam)\b", cmd_lower):
            return IntentResult(
                intent=IntentType.CAMERA,
                confidence=0.9,
                parameters={"action": "start"},
                source="rule",
            )

        # 12. Memory
        if m := re.match(
            r"^(?:remember that|remember|save memory:?)\s+(.+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.MEMORY_SAVE,
                confidence=0.94,
                parameters={"content": m.group(1).strip()},
                source="rule",
                reasoning="Explicit user memory save request",
            )
        if m := re.match(
            r"^(?:update memory|change memory)\s+(?:id\s+)?(\d+)\s+to\s+(.+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.MEMORY_UPDATE,
                confidence=0.92,
                parameters={"memory_id": int(m.group(1)), "content": m.group(2).strip()},
                source="rule",
            )
        if m := re.match(
            r"^(?:forget|delete memory|remove memory)\s+(?:id\s+)?(\d+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.MEMORY_DELETE,
                confidence=0.92,
                parameters={"memory_id": int(m.group(1))},
                source="rule",
            )
        if m := re.match(
            r"^(?:forget|delete memory about|remove memory about)\s+(.+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.MEMORY_DELETE,
                confidence=0.9,
                parameters={"query": m.group(1).strip()},
                source="rule",
            )
        if re.match(r"^(?:what is my|what are my|do you remember|recall)\b", lower):
            return IntentResult(
                intent=IntentType.MEMORY_RETRIEVE,
                confidence=0.88,
                parameters={"query": norm},
                source="rule",
            )

        # 13. Productivity
        if "remind me" in lower or lower.startswith("reminder"):
            return IntentResult(
                intent=IntentType.REMINDER,
                confidence=0.9,
                parameters={"raw": norm},
                source="rule",
            )
        if lower.startswith(("take a note", "create note", "note:")):
            return IntentResult(
                intent=IntentType.NOTE,
                confidence=0.9,
                parameters={"raw": norm},
                source="rule",
            )
        if lower.startswith(("add task", "create task", "list tasks")):
            return IntentResult(
                intent=IntentType.TASK,
                confidence=0.9,
                parameters={"raw": norm},
                source="rule",
            )

        return None

    @staticmethod
    def _validate_or_clarify_llm_intent(
        intent_type: IntentType,
        params: dict[str, Any],
        confidence: float,
        reasoning: str,
        raw_text: str,
    ) -> IntentResult:
        """Prevent empty/uncertain action parameters (e.g. empty youtube_play) from executing."""
        required_param_map: dict[IntentType, tuple[str, ...]] = {
            IntentType.YOUTUBE_PLAY: ("query",),
            IntentType.YOUTUBE_SEARCH: ("query",),
            IntentType.GOOGLE_SEARCH: ("query",),
            IntentType.SEARCH_WEB: ("query",),
            IntentType.FILE_SEARCH: ("query",),
            IntentType.SEARCH_PLATFORM: ("platform", "query"),
            IntentType.ASK_AI_PLATFORM: ("platform", "query"),
            IntentType.OPEN_APP: ("app_name",),
            IntentType.OPEN_DESKTOP_APP: ("app_name",),
            IntentType.OPEN_PLATFORM: ("platform", "target"),
            IntentType.OPEN_WEBSITE: ("target", "url", "platform"),
        }
        req_keys = required_param_map.get(intent_type)
        if req_keys is not None:
            has_value = (
                all(str(params.get(k, "")).strip() for k in req_keys)
                if intent_type in {IntentType.SEARCH_PLATFORM, IntentType.ASK_AI_PLATFORM}
                else any(str(params.get(k, "")).strip() for k in req_keys)
            )
            if not has_value or confidence < 0.55:
                return IntentResult(
                    intent=IntentType.CHAT,
                    confidence=0.45,
                    parameters={
                        "clarify": True,
                        "proposed_intent": intent_type.value,
                        "missing_param": req_keys[0],
                    },
                    source="llm",
                    reasoning=(
                        f"Missing required parameter for {intent_type.value}; "
                        "requesting clarification instead of invalid execution."
                    ),
                )
        return IntentResult(
            intent=intent_type,
            confidence=confidence,
            parameters=params,
            source="llm",
            reasoning=reasoning,
        )

    async def recognize(self, text: str) -> IntentResult:
        """Recognize user intent via deterministic rules first, then Groq JSON fallback."""
        rule_hit = self.classify_by_rules(text)
        if rule_hit is not None:
            return rule_hit

        if self._groq is not None and self._groq.is_configured:
            try:
                raw_json, _ = await self._groq.chat_completion(
                    messages=[
                        {"role": "system", "content": INTENT_CLASSIFICATION_PROMPT},
                        {"role": "user", "content": text},
                    ],
                    temperature=0.0,
                    max_tokens=256,
                    json_mode=True,
                )
                parsed = json.loads(raw_json)
                return self._validate_or_clarify_llm_intent(
                    IntentType(parsed.get("intent", "chat")),
                    dict(parsed.get("parameters", {})),
                    float(parsed.get("confidence", 0.7)),
                    str(parsed.get("reasoning", "")),
                    text,
                )
            except (AIServiceError, ValueError, TypeError, json.JSONDecodeError):
                pass

        return IntentResult(
            intent=IntentType.CHAT,
            confidence=0.6,
            parameters={"topic": self.normalize(text)},
            source="fallback",
            reasoning="Defaulted to general conversation",
        )
