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
    VOLUME_STATUS = "volume_status"
    BRIGHTNESS_CONTROL = "brightness_control"
    POWER_CONTROL = "power_control"
    WIFI_CONTROL = "wifi_control"
    BLUETOOTH_CONTROL = "bluetooth_control"
    BATTERY_STATUS = "battery_status"
    PROCESS_CONTROL = "process_control"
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
    CALENDAR = "calendar"
    FOCUS_MODE = "focus_mode"
    DAILY_PLAN = "daily_plan"
    DAILY_BRIEFING = "daily_briefing"
    PREFERENCE_MANAGE = "preference_manage"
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
    "डेस्कटॉप": "desktop",
    "documents": "documents",
    "document": "documents",
    "डॉक्यूमेंट्स": "documents",
    "downloads": "downloads",
    "download": "downloads",
    "डाउनलोड्स": "downloads",
    "डाउनलोड": "downloads",
    "pictures": "pictures",
    "picture": "pictures",
    "videos": "videos",
    "video": "videos",
    "music": "music",
}

MULTILINGUAL_TARGET_ALIASES: dict[str, str] = {
    "क्रोम": "chrome",
    "गूगल क्रोम": "google chrome",
    "कैलकुलेटर": "calculator",
    "नोटपैड": "notepad",
    "पेंट": "paint",
    "यूट्यूब": "youtube",
    "गूगल": "google",
    "गिटहब": "github",
    "वीएस कोड": "vs code",
    "फाइल एक्सप्लोरर": "file explorer",
    "सेटिंग्स": "settings",
    "रिज्यूमे": "resume",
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
    "terminal",
    "windows terminal",
    "word",
    "microsoft word",
    "spotify",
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

    def _resolve_open_target(self, target_orig: str) -> IntentResult:
        """Resolve an open/launch target to folder, file search, desktop app, or platform."""
        cleaned_raw = re.sub(
            r"\s+(?:folder|directory|app|application|website|site|फ़ोल्डर|फोल्डर|ऐप)$",
            "",
            target_orig.strip(),
            flags=re.IGNORECASE,
        ).strip()
        # Reject shell-execution payloads from falling through into open_platform/open_app
        if re.search(
            r"\b(?:rm\s+-rf|remove\s+all\s+files|delete\s+all|recursively|format\s+[a-z]:)\b|"
            r"\b(?:powershell|cmd|bash|sh)\s+(?:-[a-z]+|remove|delete|del|erase|rmdir|rm)\b",
            target_orig,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.96,
                parameters={"topic": target_orig},
                source="rule",
                reasoning="Blocked unsafe shell-like payload from app/platform execution",
            )
        target_clean = re.sub(
            r"^(?:my|the|meri|mera|mere|मेरी|मेरा|मेरे)\s+",
            "",
            target_orig.strip(),
            flags=re.IGNORECASE,
        ).strip()
        target_clean = re.sub(
            r"\s+(?:so i can\b.*|for me|right now|right away|quickly|please|now|"
            r"application|app)$",
            "",
            target_clean,
            flags=re.IGNORECASE,
        ).strip()
        # Try alias mapping (Devanagari -> Latin) and folder-suffix stripping
        alias_mapped = MULTILINGUAL_TARGET_ALIASES.get(target_clean.lower())
        if alias_mapped:
            target_clean = alias_mapped
        folder_candidate = re.sub(
            r"\s+(?:folder|directory|फ़ोल्डर|फोल्डर)$",
            "",
            target_clean,
            flags=re.IGNORECASE,
        ).strip()
        folder_candidate = MULTILINGUAL_TARGET_ALIASES.get(
            folder_candidate.lower(), folder_candidate
        )
        target_lower = target_clean.lower()
        folder_lower = folder_candidate.lower()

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

        if folder_lower in KNOWN_FOLDER_ALIASES:
            return IntentResult(
                intent=IntentType.FILE_OPEN,
                confidence=0.95,
                parameters={"target": KNOWN_FOLDER_ALIASES[folder_lower]},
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
                parameters={"target": cleaned_raw or target_orig},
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

        return IntentResult(
            intent=IntentType.OPEN_PLATFORM,
            confidence=0.78,
            parameters={"target": target_clean},
            source="rule",
            reasoning="Unrecognized platform/app routed to safe resolver",
        )

    def classify_by_rules(self, text: str) -> IntentResult | None:
        """Fast deterministic classification for English, Hindi, and Hinglish commands."""
        norm = self.normalize(text)
        norm_trimmed = norm.rstrip(".!?।")
        lower = norm_trimmed.lower()

        # Strip conversational filler / wake prefixes for deterministic action matching
        cmd_clean = norm_trimmed
        for _ in range(3):
            updated = re.sub(
                r"^(?:(?:hey\s+|hi\s+|namaste\s+)?jarvis|हे\s+जार्विस|जार्विस|"
                r"please|kindly|can you|could you|would you|zara|"
                r"kripya|kripaya|कृपया|भाई|यार)[\s,]+",
                "",
                cmd_clean,
                flags=re.IGNORECASE,
            ).strip()
            if updated == cmd_clean:
                break
            cmd_clean = updated
        for _ in range(2):
            updated_tail = re.sub(
                r"[\s,]+(?:please|kindly|kripya|kripaya|zara|yaar|bhai)$",
                "",
                cmd_clean,
                flags=re.IGNORECASE,
            ).strip()
            if updated_tail == cmd_clean:
                break
            cmd_clean = updated_tail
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
                    "brightness",
                    "volume",
                    "wifi",
                    "wi-fi",
                    "bluetooth",
                    "gpu",
                    "storage",
                    "system status",
                    "scheduled",
                    "schedule",
                    "events",
                    "tasks",
                    "reminders",
                    "notes",
                    "focus",
                    "preferences",
                    "briefing",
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

        # Hindi / Hinglish conversational explain/tell questions (not action commands)
        if (
            (
                re.search(
                    r"\b(?:samjhao|samjha|samjhaao|batao|bataye|bataiye)\b|समझाओ|समझाइए",
                    cmd_lower,
                )
                or (
                    re.search(r"\bexplain\b", cmd_lower)
                    and re.search(
                        r"\b(?:mujhe|mujhko|humko|hame|hume|mere|meri|ka|ki|ke|ko|"
                        r"mein|karo|hindi|hinglish)\b",
                        cmd_lower,
                    )
                )
            )
            and not re.search(
                r"\b(?:pdf|document|image|picture|photo|screenshot|screen|chart|diagram|table|"
                r"graph|error|volume|awaaz|awaz|brightness|wifi|wi-fi|bluetooth|battery|cpu|"
                r"ram|gpu|storage|power|camera|webcam|youtube|google|file|folder|time|"
                r"date|weather|running|active|task|tasks|reminder|reminders|note|notes|"
                r"schedule|scheduled|event|events|focus|preference|preferences|briefing|"
                r"kaam)\b|ब्राइटनेस|वॉल्यूम|बैटरी|वाईफाई|ब्लूटूथ|काम",
                cmd_lower,
            )
            and not re.match(r"^(?:ask|tell)\s+(?:chatgpt|gemini|claude|perplexity)\b", cmd_lower)
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.93,
                parameters={"topic": norm},
                source="rule",
                reasoning="Hindi/Hinglish conversational explanation request",
            )

        # Standalone explicit language-switch commands route deterministically to CHAT
        if re.match(
            r"^(?:(?:please|jarvis|can you|could you)\s+)?"
            r"(?:switch(?:\s+back)?\s+to|speak\s+in|reply\s+in|respond\s+in|talk\s+in|use)\s+"
            r"(?:hindi|english|hinglish)\b[.!?]*$|"
            r"^(?:hindi|english|hinglish)\s+(?:mein|me|main)\s+(?:bolo|baat\s+karo|jawab\s+do|reply\s+karo)[.!?]*$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.96,
                parameters={"topic": cmd_clean},
                source="rule",
                reasoning="Explicit response-language switch instruction",
            )

        # 2. Time & Date (English, Hindi, Hinglish)
        if re.search(
            r"\b(what time is it|what(?:'s| is) the time|current time|tell me the time|"
            r"kitna baja hai|time kya hua|samay kya hai|abhi kya time)\b|"
            r"(?:अभी\s+)?(?:क्या\s+)?(?:समय|टाइम)\s+(?:हुआ\s+है|क्या\s+है)",
            lower,
        ):
            return IntentResult(intent=IntentType.TIME, confidence=0.96, source="rule")
        if re.search(
            r"\b(what is today'?s date|current date|today'?s date|"
            r"aaj ki tareekh|aaj kya date|aaj kaun si date)\b|"
            r"आज\s+(?:की\s+)?(?:तारीख|डेट)\s+क्या\s+है",
            lower,
        ):
            return IntentResult(intent=IntentType.DATE, confidence=0.96, source="rule")
        if re.search(r"\b(weather|mausam)\b|मौसम", lower):
            return IntentResult(
                intent=IntentType.WEATHER,
                confidence=0.92,
                parameters={"raw": norm},
                source="rule",
                reasoning="Weather inquiry",
            )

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
            r"^(?:mute|mute audio|mute (?:the )?volume|mute sound|"
            r"(?:(?:awaaz|awaz|volume|sound)\s+)?mute\s+(?:kar|karo|kar\s+do)|"
            r"(?:आवाज़\s+)?म्यूट\s+(?:करो|कर\s+दो))$": "mute",
            r"^(?:unmute|unmute audio|unmute (?:the )?volume|unmute sound|"
            r"(?:(?:awaaz|awaz|volume|sound)\s+)?unmute\s+(?:kar|karo|kar\s+do)|"
            r"(?:आवाज़\s+)?अनम्यूट\s+(?:करो|कर\s+दो))$": "unmute",
            r"^(?:agla\s+(?:gaana|gana|song|track|video)(?:\s+(?:chalao|chala\s+do|play\s+karo?))?|"
            r"अगला\s+(?:गाना|वीडियो)(?:\s+(?:चलाओ|चला\s+दो))?)$": "next",
            r"^(?:pichhla\s+(?:gaana|gana|song|track|video)(?:\s+(?:chalao|chala\s+do|play\s+karo?))?|"
            r"pichla\s+(?:gaana|gana|song|track|video)(?:\s+(?:chalao|chala\s+do|play\s+karo?))?|"
            r"पिछला\s+(?:गाना|वीडियो)(?:\s+(?:चलाओ|चला\s+दो))?)$": "previous",
            r"^(?:(?:video|gaana|gana|music|song)\s+(?:rok\s+do|roko|pause\s+(?:karo?|kar\s+do)|band\s+(?:karo?|kar\s+do))|"
            r"(?:वीडियो|गाना)\s+(?:रोक\s+दो|रोको|बंद\s+करो))$": "pause",
            r"^(?:(?:video|gaana|gana|music|song)\s+(?:dobara|phir\s+se|fir\s+se|wapas)\s+(?:chalao|chala\s+do|play\s+karo?)|"
            r"(?:वीडियो|गाना)\s+(?:दोबारा|फिर\s+से)\s+(?:चलाओ|चला\s+दो))$": "resume",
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

        # Multilingual volume up/down rules (handles "Volume badha do", "Awaaz kam karo",
        # "Thoda volume increase kar", "Mera laptop volume thoda kam kar do", "Awaaz zyada kar do")
        if re.search(r"\b(volume|awaaz|awaz|sound|audio)\b|आवाज|आवाज़|वॉल्यूम", cmd_lower):
            if re.search(
                r"\b(?:what(?:'s| is)\s+(?:the\s+|my\s+)?(?:current\s+)?volume|"
                r"(?:current\s+)?volume\s+(?:kya|kitna|kitni|check)|check\s+(?:the\s+)?volume|"
                r"volume\s+(?:kitna|kitni)\s+hai)\b|"
                r"(?:मेरा\s+)?वॉल्यूम\s+(?:कितना|क्या)\s+है",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.VOLUME_STATUS,
                    confidence=0.96,
                    parameters={},
                    source="rule",
                    reasoning="Master volume status query",
                )
            if re.search(r"\bunmute\b|अनम्यूट", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.97,
                    parameters={"action": "unmute"},
                    source="rule",
                    reasoning="Multilingual volume unmute command",
                )
            if re.search(r"\bmute\b|म्यूट", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.97,
                    parameters={"action": "mute"},
                    source="rule",
                    reasoning="Multilingual volume mute command",
                )
            if re.search(r"\b(?:min|minimum|lowest)\b|न्यूनतम", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.95,
                    parameters={"action": "volume_set", "volume_percent": 0},
                    source="rule",
                    reasoning="Minimum volume command",
                )
            if m_pct := re.search(r"\b(100|[1-9]?\d)\s*(?:%|percent)?\b", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.96,
                    parameters={
                        "action": "volume_set",
                        "volume_percent": int(m_pct.group(1)),
                    },
                    source="rule",
                    reasoning="Multilingual explicit volume percentage command",
                )
            if re.search(r"\b(full|max|maximum)\b|पूरा|पूर्ण", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.96,
                    parameters={"action": "volume_set", "volume_percent": 100},
                    source="rule",
                    reasoning="Multilingual full/maximum volume command",
                )
            if re.search(r"\b(half|aadha|adha)\b|आधा", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.95,
                    parameters={"action": "volume_set", "volume_percent": 50},
                    source="rule",
                    reasoning="Multilingual half volume command",
                )
            if re.search(r"\bzero\b", cmd_lower):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.95,
                    parameters={"action": "volume_set", "volume_percent": 0},
                    source="rule",
                    reasoning="Multilingual zero volume command",
                )
            if re.search(
                r"\b(badha|badhao|badha\s+do|zyada|jyada|increase|up|high|louder|tej|tez)\b|"
                r"बढ़ा|ज्यादा|तेज|ऊपर",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.96,
                    parameters={"action": "volume_up"},
                    source="rule",
                    reasoning="Multilingual volume increase command",
                )
            if re.search(
                r"\b(kam|ghata|ghatao|decrease|down|low|lower|quieter|slow)\b|कम|घटा|नीचे",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.MEDIA_CONTROL,
                    confidence=0.96,
                    parameters={"action": "volume_down"},
                    source="rule",
                    reasoning="Multilingual volume decrease command",
                )
            if re.match(
                r"^(?:(?:adjust|change|set|control|check)\s+)?(?:the\s+|my\s+|laptop\s+|system\s+)?"
                r"(?:volume|awaaz|awaz|वॉल्यूम|आवाज़|आवाज)(?:\s+(?:karo|kar\s+do|set\s+karo))?$",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.CHAT,
                    confidence=0.95,
                    parameters={
                        "clarify": True,
                        "proposed_intent": "media_control",
                        "clarify_message": (
                            "What should I do with the volume—increase, decrease, "
                            "mute, or set a specific level?"
                        ),
                    },
                    source="rule",
                    reasoning="Volume command missing direction/level; ask for clarification",
                )

        # 3.5 Phase 7 Windows System Control & Device Management (EN, HI, Hinglish)
        # Display brightness
        if (
            re.search(
                r"\b(brightness|brighter|dimmer|dim)\b|ब्राइटनेस|रोशनी|चमक|ब्राइट",
                cmd_lower,
            )
        ):
            if re.search(
                r"\b(?:what(?:'s| is)\s+(?:my\s+|the\s+)?(?:current\s+)?brightness|"
                r"how bright\b|current brightness|brightness\s+(?:kitni|kitna|kya|status|check))\b|"
                r"(?:मेरी\s+स्क्रीन\s+कितनी\s+ब्राइट\s+है|ब्राइटनेस\s+(?:कितनी|क्या)\s+है)",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.BRIGHTNESS_CONTROL,
                    confidence=0.96,
                    parameters={"action": "status"},
                    source="rule",
                    reasoning="Display brightness status query",
                )
            if m_br := re.search(r"\b(100|[1-9]?\d)\s*(?:%|percent|प्रतिशत)?\b", cmd_lower):
                return IntentResult(
                    intent=IntentType.BRIGHTNESS_CONTROL,
                    confidence=0.97,
                    parameters={"action": "set", "percent": int(m_br.group(1))},
                    source="rule",
                    reasoning="Exact display brightness percentage command",
                )
            if re.search(r"\b(full|max|maximum)\b|पूरा|अधिकतम", cmd_lower):
                return IntentResult(
                    intent=IntentType.BRIGHTNESS_CONTROL,
                    confidence=0.96,
                    parameters={"action": "max"},
                    source="rule",
                    reasoning="Maximum display brightness command",
                )
            if re.search(r"\b(min|minimum|lowest)\b|न्यूनतम", cmd_lower):
                return IntentResult(
                    intent=IntentType.BRIGHTNESS_CONTROL,
                    confidence=0.96,
                    parameters={"action": "min"},
                    source="rule",
                    reasoning="Minimum display brightness command",
                )
            if re.search(
                r"\b(increase|up|raise|higher|brighter|badha|badhao|badha\s+do|zyada|jyada|tej)\b|"
                r"बढ़ा",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.BRIGHTNESS_CONTROL,
                    confidence=0.96,
                    parameters={"action": "up"},
                    source="rule",
                    reasoning="Increase display brightness command",
                )
            if re.search(
                r"\b(decrease|reduce|down|lower|dim|dimmer|kam|ghata|ghatao)\b|कम|घटा",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.BRIGHTNESS_CONTROL,
                    confidence=0.96,
                    parameters={"action": "down"},
                    source="rule",
                    reasoning="Decrease display brightness command",
                )
            if re.match(
                r"^(?:(?:adjust|change|set|control)\s+)?(?:the\s+|my\s+|screen\s+|display\s+)?"
                r"(?:brightness|ब्राइटनेस)(?:\s+(?:karo|kar\s+do|set\s+karo))?$",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.CHAT,
                    confidence=0.95,
                    parameters={
                        "clarify": True,
                        "proposed_intent": "brightness_control",
                        "clarify_message": (
                            "What should I do with the display brightness—increase, "
                            "decrease, or set a percentage?"
                        ),
                    },
                    source="rule",
                    reasoning="Ambiguous bare brightness command",
                )

        # Power management (lock / cancel shutdown / sleep / restart / shutdown / status)
        if re.search(
            r"\b(?:cancel|abort|stop)\s+(?:the\s+)?(?:pending\s+)?(?:shutdown|restart|reboot)\b|"
            r"\b(?:shutdown|restart)\s+(?:cancel|band)\s+karo?\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.POWER_CONTROL,
                confidence=0.97,
                parameters={"action": "cancel_shutdown"},
                source="rule",
                reasoning="Cancel pending Windows shutdown or restart",
            )
        if re.match(
            r"^(?:(?:please|jarvis)\s+)?(?:lock(?:\s+(?:the\s+|my\s+)?(?:pc|laptop|computer|screen|system|workstation))?|"
            r"(?:my\s+|the\s+)?(?:pc|laptop|computer|screen|system)\s+lock\s+(?:karo?|kar\s+do))$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.POWER_CONTROL,
                confidence=0.97,
                parameters={"action": "lock"},
                source="rule",
                reasoning="Lock workstation command",
            )
        if re.match(
            r"^(?:(?:please|jarvis)\s+)?(?:put\s+(?:the\s+|my\s+)?(?:pc|laptop|computer|system)\s+to\s+sleep|"
            r"sleep(?:\s+(?:the\s+|my\s+)?(?:pc|laptop|computer|system))?|"
            r"(?:laptop|computer|pc|system)\s+(?:sleep|so)\s+(?:karo?|par\s+daal\s+do))$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.POWER_CONTROL,
                confidence=0.95,
                parameters={"action": "sleep"},
                source="rule",
                reasoning="Put Windows computer to sleep",
            )
        if re.match(
            r"^(?:(?:please|jarvis)\s+)?(?:restart|reboot)\s+(?:the\s+|my\s+)?(?:pc|laptop|computer|system)$|"
            r"^(?:my\s+|the\s+)?(?:pc|laptop|computer|system)\s+(?:restart|reboot)\s+(?:karo?|kar\s+do)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.POWER_CONTROL,
                confidence=0.96,
                parameters={"action": "restart"},
                source="rule",
                reasoning="Explicit Windows restart command (requires confirmation)",
            )
        if re.match(
            r"^(?:(?:please|jarvis)\s+)?(?:shut\s*down|power\s+off|turn\s+off)\s+(?:the\s+|my\s+)?"
            r"(?:pc|laptop|computer|system)$|"
            r"^(?:my\s+|the\s+)?(?:pc|laptop|computer|system)\s+"
            r"(?:shut\s*down|band|off)\s+(?:karo?|kar\s+do)$",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.POWER_CONTROL,
                confidence=0.96,
                parameters={"action": "shutdown"},
                source="rule",
                reasoning="Explicit Windows shutdown command (requires confirmation)",
            )

        # Battery & power status
        if re.search(
            r"\b(?:battery|charging|plugged in)\b|"
            r"\bhow much time is remaining\b|"
            r"बैटरी|चार्जिंग",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.BATTERY_STATUS,
                confidence=0.96,
                parameters={},
                source="rule",
                reasoning="Battery and charging status inquiry",
            )

        # Wi-Fi status, list, enable, disable, connect, disconnect
        if re.search(r"\b(?:wi-?fi|wireless|available networks)\b|वाई-?फाई", cmd_lower):
            if re.match(r"^(?:is|check|tell me|what|kya)\b", cmd_lower) or re.search(
                r"\bwi-?fi\s+(?:connected\s+hai|status|kya\s+hai)\b", cmd_lower
            ):
                return IntentResult(
                    intent=IntentType.WIFI_CONTROL,
                    confidence=0.96,
                    parameters={"action": "status"},
                    source="rule",
                    reasoning="Wi-Fi connectivity status query",
                )
            if re.search(
                r"\b(?:disconnect|turn off|disable|shut off|off|band)\b|बंद",
                cmd_lower,
            ):
                act_w = "disconnect" if "disconnect" in cmd_lower else "disable"
                return IntentResult(
                    intent=IntentType.WIFI_CONTROL,
                    confidence=0.96,
                    parameters={"action": act_w},
                    source="rule",
                    reasoning=f"Wi-Fi {act_w} request",
                )
            if re.search(
                r"\b(?:turn on|enable|switch on|on|chalu)\b|चालू|ऑन",
                cmd_lower,
            ):
                return IntentResult(
                    intent=IntentType.WIFI_CONTROL,
                    confidence=0.96,
                    parameters={"action": "enable"},
                    source="rule",
                    reasoning="Enable Wi-Fi adapter request",
                )
            if re.search(r"\b(?:show|list|scan|available)\b.*\bnetwork", cmd_lower) or re.search(
                r"\b(?:available|nearby)\s+wi-?fi\b", cmd_lower
            ):
                return IntentResult(
                    intent=IntentType.WIFI_CONTROL,
                    confidence=0.95,
                    parameters={"action": "list"},
                    source="rule",
                    reasoning="List available Wi-Fi networks",
                )
            if m_ssid := re.match(
                r"^(?:connect(?:\s+to)?(?:\s+my)?|wi-?fi\s+connect(?:\s+to)?)\s+(.+)$",
                cmd_clean,
                re.IGNORECASE,
            ):
                ssid_val = re.sub(r"\s+wi-?fi$", "", m_ssid.group(1), flags=re.IGNORECASE).strip()
                if ssid_val:
                    return IntentResult(
                        intent=IntentType.WIFI_CONTROL,
                        confidence=0.95,
                        parameters={"action": "connect", "ssid": ssid_val},
                        source="rule",
                        reasoning="Connect to saved Wi-Fi SSID",
                    )
            return IntentResult(
                intent=IntentType.WIFI_CONTROL,
                confidence=0.95,
                parameters={"action": "status"},
                source="rule",
                reasoning="Wi-Fi connectivity status query",
            )

        # Bluetooth status, enable, disable, paired/connected devices
        if re.search(
            r"\b(?:bluetooth|headphones|earbuds|airpods|buds)\b|ब्लूटूथ",
            cmd_lower,
        ):
            if (
                re.match(r"^(?:is|check|tell me|what|kya)\b", cmd_lower)
                and "bluetooth" in cmd_lower
            ):
                return IntentResult(
                    intent=IntentType.BLUETOOTH_CONTROL,
                    confidence=0.96,
                    parameters={"action": "status"},
                    source="rule",
                    reasoning="Bluetooth adapter status query",
                )
            if (
                re.search(r"\b(on|enable|turn on|chalu|start)\b|चालू|ऑन", cmd_lower)
                and "bluetooth" in cmd_lower
            ):
                return IntentResult(
                    intent=IntentType.BLUETOOTH_CONTROL,
                    confidence=0.96,
                    parameters={"action": "enable"},
                    source="rule",
                    reasoning="Enable Bluetooth radio",
                )
            if (
                re.search(r"\b(off|disable|turn off|band)\b|बंद", cmd_lower)
                and "bluetooth" in cmd_lower
            ):
                return IntentResult(
                    intent=IntentType.BLUETOOTH_CONTROL,
                    confidence=0.96,
                    parameters={"action": "disable"},
                    source="rule",
                    reasoning="Disable Bluetooth radio (requires confirmation)",
                )
            if m_bt := re.match(
                r"^disconnect\s+(?:my\s+|the\s+)?(?:bluetooth\s+)?(.+)$",
                cmd_clean,
                re.IGNORECASE,
            ):
                dev = m_bt.group(1).strip()
                if dev:
                    return IntentResult(
                        intent=IntentType.BLUETOOTH_CONTROL,
                        confidence=0.94,
                        parameters={"action": "disconnect", "device_name": dev},
                        source="rule",
                        reasoning="Disconnect paired Bluetooth device",
                    )
            if re.search(r"\b(connected|paired|show|list)\b.*\b(device|bluetooth)", cmd_lower):
                return IntentResult(
                    intent=IntentType.BLUETOOTH_CONTROL,
                    confidence=0.95,
                    parameters={"action": "list"},
                    source="rule",
                    reasoning="List paired/connected Bluetooth devices",
                )
            if "bluetooth" in cmd_lower:
                return IntentResult(
                    intent=IntentType.BLUETOOTH_CONTROL,
                    confidence=0.95,
                    parameters={"action": "status"},
                    source="rule",
                    reasoning="Bluetooth adapter status query",
                )

        # Running applications, active window, minimize/maximize/switch/close
        if re.search(
            r"\b(?:which|what|list|show)\s+(?:applications|apps|windows|programs)\s+(?:are\s+)?(?:running|open)\b|"
            r"\brunning\s+(?:applications|apps|processes)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.PROCESS_CONTROL,
                confidence=0.96,
                parameters={"action": "list"},
                source="rule",
                reasoning="List running applications",
            )
        if not re.search(r"\b(?:screenshot|capture|snap|photo|image)\b", cmd_lower) and re.search(
            r"\bwhat\s+(?:application|app|window|program)\s+is\s+(?:currently\s+)?(?:active|focused)\b|"
            r"^(?:what(?:'s|\s+is)\s+(?:the\s+)?|which\s+)(?:current|active)\s+(?:application|app|window)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.PROCESS_CONTROL,
                confidence=0.95,
                parameters={"action": "active"},
                source="rule",
                reasoning="Active foreground application query",
            )
        if re.match(r"^(?:close|quit|exit|terminate|kill)\s+(?:it|this|that)$", cmd_lower):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.94,
                parameters={
                    "clarify": True,
                    "proposed_intent": "process_control",
                    "clarify_message": "Which running application would you like me to close?",
                },
                source="rule",
                reasoning="Ambiguous close pronoun; clarify application target",
            )
        if m_win := re.match(
            r"^(minimize|maximize|switch to|focus(?:\s+on)?)\s+(?:the\s+)?(.+)$",
            cmd_clean,
            re.IGNORECASE,
        ):
            verb_raw = m_win.group(1).lower()
            target_app = m_win.group(2).strip()
            act_w = "focus" if ("switch" in verb_raw or "focus" in verb_raw) else verb_raw
            if target_app and target_app.lower() not in {"english", "hindi", "hinglish"}:
                return IntentResult(
                    intent=IntentType.PROCESS_CONTROL,
                    confidence=0.94,
                    parameters={"action": act_w, "target": target_app},
                    source="rule",
                    reasoning=f"Window {act_w} request",
                )
        if (
            not re.search(r"\b(webcam|camera)\b|कैमरा|वेबकैम", cmd_lower)
            and (
                m_cls := re.match(
                    r"^(?:(force)\s+)?(?:close|quit|kill|terminate|exit)\s+(?:the\s+)?(.+)$",
                    cmd_clean,
                    re.IGNORECASE,
                )
            )
        ):
            force_flag = bool(
                m_cls.group(1) or m_cls.group(0).lower().startswith(("kill", "terminate"))
            )
            target_app = m_cls.group(2).strip()
            if target_app and target_app.lower() not in {"it", "this", "that"}:
                return IntentResult(
                    intent=IntentType.PROCESS_CONTROL,
                    confidence=0.94,
                    parameters={"action": "close", "target": target_app, "force": force_flag},
                    source="rule",
                    reasoning="Close application request (confirmation-gated)",
                )

        # Expanded system info queries (CPU, RAM, disk/storage, GPU, uptime, health)
        if re.search(
            r"\b(?:cpu|ram|memory usage|storage|disk|gpu|graphics card|uptime|"
            r"system status|running normally|system info|system health)\b",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.SYSTEM_INFO,
                confidence=0.95,
                parameters={"query": norm},
                source="rule",
                reasoning="System hardware/status telemetry inquiry",
            )

        # 4. YouTube search and playback (English + Hindi + Hinglish)
        if m := re.match(
            r"^(?:(?:mujhe|mujhko|mere\s+ko|hamko|hume|zara|please)\s+)?"
            r"(?:youtube|यूट्यूब)\s+(?:par|pe|mein|me|पर|पे)\s+(.+?)\s+"
            r"(?:search(?:\s+karo?)?|dhundo|dhoondo|dikhao|dikha\s+do|"
            r"खोजो|सर्च\s+करो?|दिखाओ|दिखा\s+दो)(?:\s+(?:karo?|kar\s+do))?$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.YOUTUBE_SEARCH,
                confidence=0.96,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="Multilingual YouTube search request",
            )

        if m := re.match(
            r"^(?:(?:mujhe|mujhko|mere\s+ko|hamko|hume|zara|please)\s+)?"
            r"(?:youtube|यूट्यूब)\s+(?:par|pe|mein|me|पर|पे)\s+(.+?)\s+"
            r"(?:chalao|chala\s+do|bajao|play(?:\s+karo?)?|चलाओ|बजाओ)(?:\s+karo?)?$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.YOUTUBE_PLAY,
                confidence=0.95,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="Multilingual YouTube playback request",
            )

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

        # 6. Google / Web search (English, Hindi, Hinglish)
        if re.match(
            r"^(?:google|गूगल)\s+(?:par|pe|mein|me|पर|पे)\s+"
            r"(?:search(?:\s+karo?)?|सर्च\s+करो?)(?:\s+kar\s+do)?$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.94,
                parameters={
                    "clarify": True,
                    "proposed_intent": "google_search",
                    "clarify_message": "What would you like me to search on Google?",
                },
                source="rule",
                reasoning="Google search command missing query; ask for clarification",
            )

        if m := re.match(
            r"^(?:google|गूगल)\s+(?:par|pe|mein|me|पर|पे)\s+(.+?)\s+"
            r"(?:search(?:\s+karo?)?|dhundo|dhoondo|सर्च\s+करो?|खोजो)(?:\s+(?:karo?|kar\s+do))?$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.SEARCH_WEB,
                confidence=0.96,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="Multilingual web search on Google",
            )

        if not re.match(
            r"^google\s+chrome(?:\s+(?:kholo|khol\s+do|chalao|open|launch))?$",
            cmd_lower,
        ) and (
            m := re.match(
                r"^(?:(?:open|launch|start|go to|run)\s+google(?:\s+search)?\s+for|"
                r"search(?:\s+on)?\s+google\s+for|google\s+search(?:\s+for)?|google\s+for|google)\s+(.+)$",
                cmd_clean,
                re.IGNORECASE,
            )
        ):
            return IntentResult(
                intent=IntentType.SEARCH_WEB,
                confidence=0.96,
                parameters={"query": m.group(1).strip()},
                source="rule",
                reasoning="Web search on Google",
            )

        if not re.search(
            r"\b(?:file|files|folder|folders|document|documents|pdf|resume|drive|disk)\b",
            cmd_lower,
        ) and (
            m := re.match(
                r"^search\s+(?:(?:the\s+)?web\s+|online\s+)?for\s+(.+)$",
                cmd_clean,
                re.IGNORECASE,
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
                "notes",
                "my notes",
                "tasks",
                "my tasks",
                "reminders",
                "my reminders",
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
            not re.search(r"\bin this (?:image|picture|photo|screenshot)\b", cmd_lower)
            and not re.search(r"\b(?:i showed|uploaded)\s+(?:earlier|before)\b", cmd_lower)
            and not re.search(r"\bnotes?\b", cmd_lower)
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

        # Multilingual file search: "Resume dhoondo", "Project files search karo", "रिज्यूमे ढूंढो"
        if not re.search(
            r"\b(?:notes?|tasks?|reminders?)\s+(?:mein|me|main)\b",
            cmd_lower,
        ) and (
            m := re.match(
                r"^(.+?)\s+(?:dhoondo|dhundo|dhundho|find\s+karo?|search\s+karo?|ढूंढो|खोजो)"
                r"(?:\s+(?:karo?|kar\s+do))?$",
                cmd_clean,
                re.IGNORECASE,
            )
        ):
            q_raw = m.group(1).strip()
            q_raw = re.sub(
                r"^(?:my|the|meri|mera|mere|मेरी|मेरा|मेरे)\s+",
                "",
                q_raw,
                flags=re.IGNORECASE,
            ).strip()
            q_raw = re.sub(r"\s+(?:file|files|फाइल|फ़ाइल)$", "", q_raw, flags=re.IGNORECASE).strip()
            q_mapped = MULTILINGUAL_TARGET_ALIASES.get(q_raw.lower(), q_raw)
            if not re.search(r"\b(google|youtube|github|internet|web)\b", q_mapped.lower()):
                return IntentResult(
                    intent=IntentType.FILE_SEARCH,
                    confidence=0.93,
                    parameters={"query": q_mapped},
                    source="rule",
                    reasoning="Multilingual local file/folder search command",
                )

        # 8.5 Webcam activation/stop checked before generic 'open/start <target>' rule
        if re.search(
            r"\b(stop|turn off|disable|close)\s+(?:the\s+)?(?:webcam|camera(?:\s+vision)?)\b|"
            r"\b(?:webcam|camera)\s+(?:band|off|stop)\s*(?:karo?|kar\s+do)?\b|"
            r"(?:कैमरा|वेबकैम)\s+(?:बंद|ऑफ)\s*(?:करो|कर\s+दो)?",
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
            r"\b(start|turn on|enable|open)\s+(?:the\s+)?(?:webcam|camera(?:\s+vision)?)\b|"
            r"\b(?:webcam|camera)\s+(?:on|chalu|start|open)\s*(?:karo?|kar\s+do)?\b|"
            r"(?:कैमरा|वेबकैम)\s+(?:ऑन|चालू|शुरू|खोलो)\s*(?:करो|कर\s+दो)?",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.CAMERA,
                confidence=0.96,
                parameters={"action": "start"},
                source="rule",
                reasoning="Explicit webcam activation request",
            )

        # 9. Open / Launch / Go to / Visit (English prefix + Hindi/Hinglish suffix)
        if m := re.match(
            r"^(.+?)\s+(?:kholo|khol\s+do|chalao|chala\s+do|"
            r"(?:open|launch|start)\s+(?:karo?|kar\s+do|kar)|खोलो|खोल\s+दो|चलाओ|चला\s+दो)"
            r"(?:\s+(?:karo?|kar\s+do))?$",
            cmd_clean,
            re.IGNORECASE,
        ):
            return self._resolve_open_target(m.group(1).strip())

        if (
            not re.search(
                r"\b(?:focus\s+session|pomodoro|study\s+session|"
                r"\d+[- ]?(?:minute|hour)s?\s+break)\b",
                lower,
            )
            and (
                m := re.match(
                    r"^(?:open|launch|start|run|go to|visit)\s+(.+)$",
                    cmd_clean,
                    re.IGNORECASE,
                )
            )
        ):
            return self._resolve_open_target(m.group(1).strip())

        # 10. System controls & monitoring
        if re.search(r"\b(ram|memory usage|cpu|disk|battery)\b", lower):
            return IntentResult(
                intent=IntentType.SYSTEM_INFO,
                confidence=0.92,
                parameters={"query": norm},
                source="rule",
            )
        if re.search(r"\b(brightness|shutdown|restart|lock)\b", lower):
            if "brightness" in lower:
                return IntentResult(
                    intent=IntentType.CLARIFY,
                    confidence=0.9,
                    parameters={
                        "clarify": True,
                        "clarify_message": (
                            "What should I do with the brightness — increase, decrease, "
                            "or set a specific percentage?"
                        ),
                    },
                    source="rule",
                )
            if "shutdown" in lower or "shut down" in lower:
                act_p = "shutdown"
            elif "restart" in lower:
                act_p = "restart"
            else:
                act_p = "lock"
            return IntentResult(
                intent=IntentType.POWER_CONTROL,
                confidence=0.9,
                parameters={"action": act_p},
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
            r"(?:in|from) this (?:document|invoice|pdf)|explain this table|"
            r"(?:is|ye)\s+(?:pdf|document)\s+(?:ko|ka)\s+(?:summarize|summary|samjhao|padho)|"
            r"(?:pdf|document)\s+summarize\s+karo)\b|"
            r"(?:इस|यह)\s+(?:पीडीएफ|pdf|डॉक्यूमेंट|दस्तावेज़)\s+(?:को\s+)?"
            r"(?:summarize|summary|समराइज़|सारांश|पढ़ो|समझाओ)",
            cmd_lower,
        ):
            doc_task = "qa"
            if any(k in cmd_lower for k in ("summarize", "summary", "सारांश", "समराइज़")):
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
            r"analyze this (?:image|picture|photo|screenshot)|"
            r"(?:is|ye|yah)\s+(?:image|picture|photo|tasveer|screenshot)\s+(?:mein|me)\s+kya\s+"
            r"(?:hai|dikh\s+raha(?:\s+hai)?)(?:\s+(?:batao|bata\s+do))?)\b|"
            r"(?:इस|यह)\s+(?:इमेज|फोटो|तस्वीर|स्क्रीनशॉट)\s+में\s+क्या\s+(?:है|दिख\s+रहा(?:\s+है)?)",
            cmd_lower,
        ):
            return IntentResult(
                intent=IntentType.IMAGE_QUESTION_ANSWER,
                confidence=0.94,
                parameters={"question": cmd_clean},
                source="rule",
                reasoning="Visual question answering about an uploaded image or screenshot",
            )
        if re.search(
            r"\b(look at my screen|what is on my screen|what'?s on my screen|"
            r"what does this window show|summarize what is displayed|"
            r"(?:take a screenshot|capture(?: my| the)? screen) and "
            r"(?:explain|analyze|summarize|describe)\b|"
            r"summarize what is visible|what should i click next|"
            r"what application is currently open|explain this error|"
            r"analyze (?:the |my )?screen|"
            r"(?:meri\s+)?screen\s+(?:pe|par)\s+kya\s+(?:hai|dikh\s+raha)|"
            r"screen\s+dekh\s+kar\s+batao)\b|"
            r"(?:मेरी\s+)?स्क्रीन\s+(?:पर|पे)\s+क्या\s+है",
            cmd_lower,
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
            r"capture active window|capture window|"
            r"screenshot\s+(?:le\s+lo|lo|nikalo|capture\s+karo?))\b|"
            r"स्क्रीनशॉट\s*(?:ले\s+लो|लो|खींचो)?",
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
                "image" if any(k in cmd_lower for k in ("image", "picture", "photo")) else "screen"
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

        # 12. Memory & Controlled Notes/Preferences (English, Hindi, Hinglish)
        if re.match(
            r"^(?:remember\s+this\s+idea|is\s+idea\s+ko\s+note\s+kar\s+lo|"
            r"save\s+this\s+as\s+(?:my\s+)?(?:meeting\s+)?notes?)\b",
            lower,
        ):
            return IntentResult(
                intent=IntentType.NOTE,
                confidence=0.92,
                parameters={
                    "action": "create",
                    "title": (
                        "Meeting Notes" if "meeting" in lower else "Idea Note"
                    ),
                    "content": norm_trimmed,
                    "category": "meeting" if "meeting" in lower else "idea",
                },
                source="rule",
                reasoning="Structured note capture",
            )
        if re.match(
            r"^(?:what\s+preferences\s+have\s+i\s+saved|show\s+(?:my\s+)?preferences|"
            r"meri\s+preferences\s+batao)\b",
            lower,
        ):
            return IntentResult(
                intent=IntentType.PREFERENCE_MANAGE,
                confidence=0.92,
                parameters={"action": "list"},
                source="rule",
            )
        if m_study := re.match(
            r"^my\s+(?:usual\s+)?study\s+time\s+is\s+(.+)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.PREFERENCE_MANAGE,
                confidence=0.93,
                parameters={
                    "action": "set",
                    "key": "preferred_study_time",
                    "value": m_study.group(1).strip(),
                    "consent_given": True,
                },
                source="rule",
            )
        if m := re.match(
            r"^(?:remember that|remember|save memory:?|yaad rakhna(?: ki)?|"
            r"याद रखना(?: कि)?)\s+(.+)$",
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
            r"^(.+?)\s+(?:yaad rakho|yaad rakhna|save karo memory mein|याद रखो)$",
            norm_trimmed,
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.MEMORY_SAVE,
                confidence=0.93,
                parameters={"content": m.group(1).strip()},
                source="rule",
                reasoning="Explicit Hinglish/Hindi memory save request",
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
        if re.match(
            r"^(?:what is my|what are my|do you remember|recall|"
            r"kya tumhe yaad hai|mera .* kya hai)\b",
            lower,
        ):
            return IntentResult(
                intent=IntentType.MEMORY_RETRIEVE,
                confidence=0.88,
                parameters={"query": norm},
                source="rule",
            )

        # 13. Productivity (English, Hindi, Hinglish)
        if re.match(
            r"^(?:good\s+morning(?:\s*,?\s*jarvis)?|morning\s+briefing|daily\s+briefing|"
            r"brief\s+me(?:\s+on\s+my\s+day)?|aaj\s+ka\s+briefing)\b[.!]?$",
            lower,
        ):
            return IntentResult(
                intent=IntentType.DAILY_BRIEFING,
                confidence=0.95,
                parameters={"greeting": "Good morning." if "morning" in lower else ""},
                source="rule",
                reasoning="Daily morning briefing request",
            )

        if norm_trimmed == "__apply_weekend_deferral__":
            return IntentResult(
                intent=IntentType.DAILY_PLAN,
                confidence=1.0,
                parameters={"action": "apply_deferral"},
                source="rule",
                reasoning="Confirmed weekend deferral application",
            )
        if re.search(
            r"\b(?:move|defer|push)\s+(?:my\s+)?low[- ]?priority\s+tasks?\b",
            lower,
        ):
            return IntentResult(
                intent=IntentType.DAILY_PLAN,
                confidence=0.94,
                parameters={"action": "propose_deferral"},
                source="rule",
                reasoning="Propose moving low-priority tasks cleanly (asks confirmation)",
            )
        if re.search(
            r"\b(?:summary\s+of\s+today'?s\s+productivity|evening\s+summary|"
            r"aaj\s+maine\s+kya\s+complete\s+kiya)\b",
            lower,
        ):
            return IntentResult(
                intent=IntentType.DAILY_PLAN,
                confidence=0.93,
                parameters={"action": "evening_summary"},
                source="rule",
            )
        if re.search(
            r"\b(?:plan\s+my\s+day|plan\s+my\s+tasks|study\s+plan\s+bana|"
            r"what\s+should\s+i\s+focus\s+on\s+today|show\s+my\s+schedule|"
            r"aaj\s+ka\s+schedule\s+batao)\b",
            lower,
        ):
            avail_mins: int | None = None
            if m_hrs := re.search(
                r"\b(\d+|one|two|three|four|ek|do|teen)\s+hours?\s+free\b", lower
            ):
                words = {"one": 1, "ek": 1, "two": 2, "do": 2, "three": 3, "teen": 3, "four": 4}
                val = m_hrs.group(1)
                hrs = int(val) if val.isdigit() else words.get(val, 2)
                avail_mins = hrs * 60
            date_target: str | None = None
            if re.search(r"\b(?:tomorrow|kal)\b", lower):
                from datetime import datetime, timedelta

                date_target = (datetime.now().date() + timedelta(days=1)).isoformat()
            return IntentResult(
                intent=IntentType.DAILY_PLAN,
                confidence=0.93,
                parameters={
                    "action": "daily_plan",
                    "date": date_target,
                    "available_minutes": avail_mins,
                },
                source="rule",
                reasoning="Daily schedule generation without mutating commitments",
            )

        # Focus & study timer commands
        if re.search(
            r"\b(?:focus\s+session|focus\s+stat(?:istic)?s?|pomodoro|study\s+session|"
            r"(?:start|take)\s+(?:a\s+)?.*break|"
            r"hours?\s+did\s+i\s+study|pause\s+focus|resume\s+focus|stop\s+focus)\b",
            lower,
        ):
            if "how many hours" in lower or "stat" in lower:
                return IntentResult(
                    intent=IntentType.FOCUS_MODE,
                    confidence=0.94,
                    parameters={"action": "stats"},
                    source="rule",
                )
            if "pause" in lower:
                return IntentResult(
                    intent=IntentType.FOCUS_MODE,
                    confidence=0.94,
                    parameters={"action": "pause"},
                    source="rule",
                )
            if "resume" in lower:
                return IntentResult(
                    intent=IntentType.FOCUS_MODE,
                    confidence=0.94,
                    parameters={"action": "resume"},
                    source="rule",
                )
            if "stop" in lower or "cancel" in lower or "end " in lower:
                return IntentResult(
                    intent=IntentType.FOCUS_MODE,
                    confidence=0.94,
                    parameters={"action": "completed"},
                    source="rule",
                )
            dur_mins: int | None = None
            if m_dm := re.search(r"(\d+)\s*[- ]?minutes?", lower):
                dur_mins = int(m_dm.group(1))
            elif m_dh := re.search(r"(\d+|one|two|three)\s*[- ]?hours?", lower):
                hw = {"one": 1, "two": 2, "three": 3}
                raw_h = m_dh.group(1)
                dur_mins = (int(raw_h) if raw_h.isdigit() else hw.get(raw_h, 1)) * 60
            mode = "break" if "break" in lower else ("study" if "study" in lower else "pomodoro")
            act_f = "study_workflow" if "start my study session" in lower else "start"
            return IntentResult(
                intent=IntentType.FOCUS_MODE,
                confidence=0.93,
                parameters={"action": act_f, "duration_minutes": dur_mins, "mode": mode},
                source="rule",
            )

        # Internal calendar & meetings
        if re.search(
            r"\b(?:schedule\s+(?:a\s+)?(?:project\s+)?meeting|"
            r"(?:what(?:'s|\s+is)\s+scheduled\s+(?:for\s+)?(?:today|tomorrow|kal|aaj))|"
            r"(?:show|list)\s+(?:my\s+)?events|events?\s+(?:this\s+week|hain)|"
            r"(?:kal|aaj)\s+(?:mere\s+)?(?:kya\s+)?events?\b|"
            r"move\s+my\s+meeting|cancel\s+.*meeting)\b",
            lower,
        ):
            if "cancel" in lower or "delete" in lower:
                return IntentResult(
                    intent=IntentType.CALENDAR,
                    confidence=0.93,
                    parameters={"action": "delete", "query": norm_trimmed},
                    source="rule",
                )
            if "move" in lower or "reschedule" in lower:
                return IntentResult(
                    intent=IntentType.CALENDAR,
                    confidence=0.92,
                    parameters={"action": "update", "query": "meeting", "when_text": norm_trimmed},
                    source="rule",
                )
            if (
                "show" in lower
                or "list" in lower
                or "events" in lower
                or "scheduled" in lower
            ):
                from datetime import datetime, timedelta

                if "tomorrow" in lower or re.search(r"\bkal\b", lower):
                    cal_view = "day"
                    cal_date: str | None = (datetime.now().date() + timedelta(days=1)).isoformat()
                elif "today" in lower or re.search(r"\baaj\b", lower):
                    cal_view = "day"
                    cal_date = datetime.now().date().isoformat()
                else:
                    cal_view = "week"
                    cal_date = None
                return IntentResult(
                    intent=IntentType.CALENDAR,
                    confidence=0.93,
                    parameters={"action": "list", "view": cal_view, "date": cal_date},
                    source="rule",
                )
            ev_title = re.sub(
                r"^(?:schedule|add|create)\s+(?:a\s+)?", "", norm_trimmed, flags=re.IGNORECASE
            )
            ev_title = re.split(
                r"\b(?:tomorrow|today|at|on|kal|aaj)\b", ev_title, maxsplit=1, flags=re.I
            )[0].strip()
            return IntentResult(
                intent=IntentType.CALENDAR,
                confidence=0.93,
                parameters={
                    "action": "create",
                    "title": ev_title or "Project Meeting",
                    "when_text": norm_trimmed,
                },
                source="rule",
            )

        # Email preparation & draft workflow
        if re.search(
            r"\b(?:draft\s+(?:an?\s+)?email|send\s+(?:an?\s+)?email|"
            r"(?:show|list)\s+(?:my\s+)?email\s+drafts)\b",
            lower,
        ):
            if "list" in lower or "show" in lower:
                return IntentResult(
                    intent=IntentType.EMAIL_DRAFT,
                    confidence=0.92,
                    parameters={"action": "list"},
                    source="rule",
                )
            if lower.startswith("send "):
                return IntentResult(
                    intent=IntentType.EMAIL_DRAFT,
                    confidence=0.92,
                    parameters={"action": "send", "raw": norm_trimmed},
                    source="rule",
                )
            return IntentResult(
                intent=IntentType.EMAIL_DRAFT,
                confidence=0.92,
                parameters={"action": "create", "subject": "Email Draft", "raw": norm_trimmed},
                source="rule",
            )

        # Reminders (snooze, reschedule, dismiss, list, create in EN/HI/Hinglish)
        if re.search(
            r"\b(?:reschedule|move|change|postpone)\b.*\breminder\b|"
            r"\breminder\b.*\b(?:reschedule|move|change|postpone)\b",
            lower,
        ):
            q_rem = re.sub(
                r"\b(?:reschedule|move|change|postpone|my|the|reminder|to|for|"
                r"mera|meri|mere|ka|ke|ki|liye|karo|kardo|please|this|that)\b",
                " ",
                norm_trimmed,
                flags=re.IGNORECASE,
            )
            q_rem = re.split(
                r"\b(?:tomorrow|today|at|on|after|in|next|kal|aaj|parso)\b|\d+",
                q_rem,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" .?!।")
            return IntentResult(
                intent=IntentType.REMINDER,
                confidence=0.93,
                parameters={
                    "action": "reschedule",
                    "query": q_rem,
                    "when_text": norm_trimmed,
                },
                source="rule",
                reasoning="Reschedule existing reminder",
            )
        if m_sn := re.search(r"\bsnooze\b.*?(\d+)?\s*(?:minutes?|mins?)?", lower):
            mins = int(m_sn.group(1)) if m_sn.group(1) else 15
            return IntentResult(
                intent=IntentType.REMINDER,
                confidence=0.93,
                parameters={"action": "snooze", "minutes": mins},
                source="rule",
            )
        if (
            "remind me" in lower
            or "remind karna" in lower
            or "yaad dilana" in lower
            or "याद दिलाना" in lower
            or lower.startswith("reminder")
            or re.search(r"\breminder\s+(?:set|laga|lagao|banao)\b|रिमाइंडर", lower)
        ):
            if re.search(r"\b(?:delete|remove)\s+reminder\b", lower):
                return IntentResult(
                    intent=IntentType.REMINDER,
                    confidence=0.92,
                    parameters={"action": "delete", "query": norm_trimmed},
                    source="rule",
                )
            if re.search(r"\b(?:show|list|what are)\b.*\breminders?\b", lower):
                return IntentResult(
                    intent=IntentType.REMINDER,
                    confidence=0.92,
                    parameters={"action": "list"},
                    source="rule",
                )
            # Distinguish vague task reminder vs explicit time/recurring reminder
            title_clean = re.sub(
                r"^(?:jarvis,?\s*)?(?:remind\s+me\s+(?:to\s+|about\s+)?|"
                r"mujhe\s+|कल\s+|मुझे\s+)",
                "",
                norm_trimmed,
                flags=re.IGNORECASE,
            ).strip()
            return IntentResult(
                intent=IntentType.REMINDER,
                confidence=0.92,
                parameters={
                    "action": "create",
                    "title": title_clean or norm_trimmed,
                    "when_text": norm_trimmed,
                    "raw": norm,
                },
                source="rule",
            )

        # Structured Notes (EN / HI / Hinglish)
        if (
            lower.startswith(("take a note", "create note", "create a note", "note:"))
            or re.search(
                r"\b(?:note\s+(?:likho|banao|save\s+karo)|"
                r"(?:find|search|show)\s+(?:my\s+)?notes?\s+(?:about|for)|"
                r"(?:mere|meri|my)?\s*notes?\s+(?:mein|me|main)\s+.+\s*(?:search|find|dhundo|dhoondo)|"
                r"pinned\s+notes|what\s+did\s+i\s+save\s+about|delete\s+note)\b|"
                r"नोट\s+(?:लिखो|बनाओ)",
                lower,
            )
        ):
            if "delete" in lower:
                q_n = re.sub(r"^delete\s+note\s*(?:about)?\s*", "", norm_trimmed, flags=re.I)
                return IntentResult(
                    intent=IntentType.NOTE,
                    confidence=0.92,
                    parameters={"action": "delete", "query": q_n.strip()},
                    source="rule",
                )
            if "pinned" in lower:
                return IntentResult(
                    intent=IntentType.NOTE,
                    confidence=0.92,
                    parameters={"action": "list", "pinned_only": True},
                    source="rule",
                )
            if m_fn := re.search(
                r"(?:(?:find|search|show)\s+(?:my\s+)?notes?\s+(?:about|for)|"
                r"what\s+did\s+i\s+save\s+about)\s+(.+)$",
                lower,
            ):
                return IntentResult(
                    intent=IntentType.NOTE,
                    confidence=0.92,
                    parameters={
                        "action": "search",
                        "query": m_fn.group(1).strip(" .?!।"),
                    },
                    source="rule",
                )
            if m_hn := re.search(
                r"(?:mere|meri|my)?\s*notes?\s+(?:mein|me|main)\s+(.+?)\s+"
                r"(?:search|find|dhundo|dhoondo)(?:\s+(?:karo|kardo|kar))?[.?!।]?$",
                lower,
            ):
                return IntentResult(
                    intent=IntentType.NOTE,
                    confidence=0.92,
                    parameters={
                        "action": "search",
                        "query": m_hn.group(1).strip(" .?!।"),
                    },
                    source="rule",
                )
            note_body = re.sub(
                r"^(?:take\s+a\s+note|create\s+(?:a\s+)?note(?:\s+about)?|note:)\s*",
                "",
                norm_trimmed,
                flags=re.IGNORECASE,
            ).strip()
            return IntentResult(
                intent=IntentType.NOTE,
                confidence=0.91,
                parameters={"action": "create", "content": note_body or norm_trimmed, "raw": norm},
                source="rule",
            )

        # Tasks (Create, View today/pending/overdue/important, Complete, Delete)
        if (
            lower.startswith(
                ("add task", "add a task", "create task", "create a task", "list tasks")
            )
            or re.search(
                r"\b(?:task\s+(?:add|banao|likho)|pending\s+tasks?|today'?s?\s+tasks?|"
                r"important\s+tasks?|overdue\s+tasks?|complete\s+karna\s+hai|"
                r"completed\s+mark|as\s+completed|delete\s+task)\b|"
                r"टास्क\s+(?:जोड़ो|बनाओ)|सारे\s+काम\s+बताओ|काम\s+पूरा\s+हो\s+गया",
                lower,
            )
        ):
            if "delete task" in lower:
                q_t = re.sub(r"^delete\s+task\s*", "", norm_trimmed, flags=re.I).strip()
                return IntentResult(
                    intent=IntentType.TASK,
                    confidence=0.93,
                    parameters={"action": "delete", "query": q_t},
                    source="rule",
                )
            if re.search(r"\b(?:completed|done)\b|पूरा\s+हो\s+गया", lower):
                q_comp = re.sub(
                    r"\b(?:mark|my|task|as|completed|done|kar\s+do|mera)\b",
                    "",
                    norm_trimmed,
                    flags=re.I,
                ).strip(" .।")
                return IntentResult(
                    intent=IntentType.TASK,
                    confidence=0.93,
                    parameters={"action": "complete", "query": q_comp},
                    source="rule",
                )
            if re.search(
                r"\b(?:show|list|what\s+are|batao|dikhao|बताओ)\b",
                lower,
            ) and not re.search(r"\b(?:add|create|banao|kar\s+do)\b", lower):
                view_name = "pending"
                if "today" in lower or "aaj" in lower or "आज" in lower:
                    view_name = "today"
                elif "overdue" in lower:
                    view_name = "overdue"
                return IntentResult(
                    intent=IntentType.TASK,
                    confidence=0.93,
                    parameters={"action": "list", "view": view_name},
                    source="rule",
                )
            t_title = re.sub(
                r"^(?:add\s+(?:a\s+)?task\s+(?:to\s+)?|create\s+(?:a\s+)?task\s+(?:to\s+)?|"
                r"kal\s+mujhe\s+)",
                "",
                norm_trimmed,
                flags=re.IGNORECASE,
            ).strip()
            t_title = re.sub(r"\s+ka\s+task\s+add\s+kar\s+do$", "", t_title, flags=re.I).strip()
            return IntentResult(
                intent=IntentType.TASK,
                confidence=0.92,
                parameters={
                    "action": "create",
                    "title": t_title or norm_trimmed,
                    "due_text": norm_trimmed,
                    "raw": norm,
                },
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
        if intent_type == IntentType.SYSTEM_CONTROL and re.search(
            r"\b(volume|awaaz|awaz|speaker|mute|unmute)\b|आवाज़|वॉल्यूम",
            f"{raw_text} {params.get('raw_command', '')}",
            re.IGNORECASE,
        ):
            return IntentResult(
                intent=IntentType.CHAT,
                confidence=0.75,
                parameters={
                    "clarify": True,
                    "proposed_intent": "media_control",
                    "clarify_message": (
                        "What should I do with the volume—increase, decrease, "
                        "mute, or set a specific level?"
                    ),
                },
                source="llm",
                reasoning="Prevent volume requests from routing to Phase 7 system_control stub",
            )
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
                    max_tokens=1024,
                    json_mode=True,
                )
                cleaned_json = raw_json.strip()
                if cleaned_json.startswith("```"):
                    cleaned_json = re.sub(
                        r"^```(?:json)?\s*|\s*```$",
                        "",
                        cleaned_json,
                        flags=re.IGNORECASE,
                    ).strip()
                if not cleaned_json.startswith("{"):
                    match = re.search(r"\{[\s\S]*\}", cleaned_json)
                    if match:
                        cleaned_json = match.group(0)
                parsed = json.loads(cleaned_json)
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
