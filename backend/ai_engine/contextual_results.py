"""Session-scoped contextual result storage and ordinal follow-up resolution."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

ResultType = Literal["file", "folder", "application", "website", "youtube", "document"]

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "1st": 1,
    "one": 1,
    "second": 2,
    "2nd": 2,
    "two": 2,
    "third": 3,
    "3rd": 3,
    "three": 3,
    "fourth": 4,
    "4th": 4,
    "four": 4,
    "fifth": 5,
    "5th": 5,
    "five": 5,
    "sixth": 6,
    "6th": 6,
    "six": 6,
    "seventh": 7,
    "7th": 7,
    "seven": 7,
    "eighth": 8,
    "8th": 8,
    "eight": 8,
    "ninth": 9,
    "9th": 9,
    "nine": 9,
    "tenth": 10,
    "10th": 10,
    "ten": 10,
    "pehla": 1,
    "pehli": 1,
    "pehle": 1,
    "pahla": 1,
    "pahli": 1,
    "पहला": 1,
    "पहली": 1,
    "dusra": 2,
    "dusri": 2,
    "doosra": 2,
    "doosri": 2,
    "दूसरा": 2,
    "दूसरी": 2,
    "teesra": 3,
    "teesri": 3,
    "tisra": 3,
    "tisri": 3,
    "तीसरा": 3,
    "तीसरी": 3,
    "chautha": 4,
    "chauthi": 4,
    "चौथा": 4,
    "चौथी": 4,
    "panchva": 5,
    "paanchva": 5,
    "panchwa": 5,
    "पांचवा": 5,
    "पांचवां": 5,
}

_TYPE_HINT_MAP: dict[str, str] = {
    "file": "file",
    "files": "file",
    "फाइल": "file",
    "फ़ाइल": "file",
    "resume": "file",
    "document": "document",
    "doc": "document",
    "pdf": "document",
    "दस्तावेज": "document",
    "दस्तावेज़": "document",
    "folder": "folder",
    "directory": "folder",
    "फोल्डर": "folder",
    "फ़ोल्डर": "folder",
    "video": "youtube",
    "वीडियो": "youtube",
    "song": "youtube",
    "gaana": "youtube",
    "gana": "youtube",
    "गाना": "youtube",
    "track": "youtube",
    "app": "application",
    "application": "application",
    "website": "website",
    "site": "website",
    "link": "website",
}


@dataclass(frozen=True, slots=True)
class SelectableResult:
    """Single item in a selectable result list bound to a conversation session."""

    result_id: str
    display_name: str
    result_type: ResultType
    target: str
    position: int
    source_tool: str
    conversation_id: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SelectableResultList:
    """Ordered list of selectable results for one tool invocation."""

    list_id: str
    conversation_id: str
    source_tool: str
    result_type: ResultType
    query: str
    created_at: float
    items: tuple[SelectableResult, ...]


@dataclass(frozen=True, slots=True)
class OrdinalReference:
    """Parsed ordinal/contextual selection intent extracted from user text."""

    position: int | None = None
    is_last: bool = False
    is_previous_result: bool = False
    open_containing: bool = False
    preferred_type: str | None = None
    action_verb: str = "open"


@dataclass(frozen=True, slots=True)
class SelectionResolution:
    """Result of resolving an ordinal/contextual selection against session memory."""

    status: Literal["resolved", "empty", "expired", "out_of_range", "ambiguous"]
    item: SelectableResult | None = None
    result_list: SelectableResultList | None = None
    message: str = ""


def parse_ordinal_selection(text: str) -> OrdinalReference | None:
    """Parse English, Hindi, or Hinglish ordinal/positional follow-up references cleanly."""
    cleaned = re.sub(r"\s+", " ", text.strip().rstrip(".!?।")).lower()
    if not cleaned:
        return None

    # Hindi/Hinglish suffix-verb form: "dusri file kholo", "pehla video chalao"
    if m_hi := re.match(
        r"^(.+?)\s+(kholo|khol|chalao|chala|dikhao|dikha|bajao|select karo|open karo|play karo|"
        r"खोलो|चलाओ|दिखाओ|बजाओ)(?:\s+karo)?$",
        cleaned,
    ):
        hi_tail = m_hi.group(1).strip()
        hi_verb_raw = m_hi.group(2)
        hi_verb = (
            "play"
            if hi_verb_raw in {"chalao", "chala", "bajao", "play karo", "चलाओ", "बजाओ"}
            else "open"
        )
        hi_tail = re.sub(r"\s+(?:wala|wali|wale|number|result|वाला|वाली|वाले)$", "", hi_tail).strip()
        hi_tokens = hi_tail.split()
        if 1 <= len(hi_tokens) <= 3:
            if hi_tokens[0] in {"pichhla", "pichla", "पिछला"} and (
                len(hi_tokens) == 1 or hi_tokens[1] in {"result", "item", "नतीजा"}
            ):
                return OrdinalReference(
                    position=1,
                    is_previous_result=True,
                    preferred_type=None,
                    action_verb=hi_verb,
                )
            pos_hi: int | None = None
            last_hi = False
            if hi_tokens[0] in {"aakhri", "akhri", "last", "आखिरी", "अंतिम"}:
                last_hi = True
            elif hi_tokens[0] in _ORDINAL_WORDS:
                pos_hi = _ORDINAL_WORDS[hi_tokens[0]]
            elif hi_tokens[0].isdigit() and 1 <= int(hi_tokens[0]) <= 50:
                pos_hi = int(hi_tokens[0])
            if pos_hi is not None or last_hi:
                pref_hi: str | None = None
                for t in hi_tokens[1:]:
                    if t in _TYPE_HINT_MAP:
                        pref_hi = _TYPE_HINT_MAP[t]
                if (
                    len(hi_tokens) == 1
                    or pref_hi is not None
                    or hi_tokens[1] in {"result", "option", "item", "number"}
                ):
                    return OrdinalReference(
                        position=pos_hi,
                        is_last=last_hi,
                        preferred_type=pref_hi,
                        action_verb=hi_verb,
                    )

    open_containing = False
    if m_rev := re.match(
        r"^(?:open containing folder for|reveal)\s+(?:the\s+)?(.+)$",
        cleaned,
    ):
        open_containing = True
        verb = "reveal"
        tail = m_rev.group(1).strip()
    elif re.match(
        r"^(?:open|select|choose|show|play|go back to|return to)\s+(?:the\s+)?"
        r"(?:previous|earlier)\s+(?:search\s+)?(?:result|list|item|one)$",
        cleaned,
    ):
        return OrdinalReference(
            position=1,
            is_previous_result=True,
            preferred_type=None,
            action_verb="open",
        )
    elif m_go := re.match(
        r"^(?:go back to|return to)\s+(?:the\s+)?(.+)$",
        cleaned,
    ):
        verb = "open"
        tail = m_go.group(1).strip()
    elif m_cmd := re.match(
        r"^(open|select|choose|pick|play|launch|start|show)\s+(.+)$",
        cleaned,
    ):
        verb = m_cmd.group(1).strip()
        tail = m_cmd.group(2).strip()
    else:
        return None

    # Strip polite filler words around ordinal phrase
    tail = re.sub(r"^(?:the|number|result|option|item|no\.?|#)\s+", "", tail).strip()
    tail = re.sub(r"^(?:number|result|option|item|#)\s+", "", tail).strip()

    # Check exact single/compound ordinal forms:
    # "second", "first one", "second file", "two", "3", "third result", "last", "last one"
    tokens = tail.split()
    if not tokens:
        return None

    # Prevent grabbing general phrases like "play one direction" or "open firstcry" unless valid
    if len(tokens) > 3:
        return None

    first_tok = tokens[0].lstrip("#")
    second_tok = tokens[1] if len(tokens) >= 2 else ""
    third_tok = tokens[2] if len(tokens) >= 3 else ""

    # Handle "one" carefully: only treat as ordinal if explicitly qualified ("first one",
    # "number one", "result one") — bare "play one" without qualifier should stay out unless
    # "open number one" / "select one" -> bare "one" alone after "open/select" ok? Wait:
    # "open one" or "play one" in normal speech could be ambiguous unless "the first one".
    if (
        first_tok == "one"
        and not second_tok
        and "number" not in cleaned
        and "result" not in cleaned
    ):
        return None

    # Do not intercept "play the last song" / "play last song" (handled by media previous song!)
    if verb == "play" and first_tok == "last" and second_tok in {"song", "track", "music"}:
        return None

    position: int | None = None
    is_last = False
    if first_tok in {"last", "final"}:
        is_last = True
    elif first_tok.isdigit():
        val = int(first_tok)
        if 1 <= val <= 50:
            position = val
    elif first_tok in _ORDINAL_WORDS:
        position = _ORDINAL_WORDS[first_tok]
    else:
        return None

    # Validate trailing qualifier tokens so non-ordinal nouns aren't misparsed
    allowed_suffixes = {
        "one",
        "result",
        "option",
        "item",
        "match",
        "entry",
        *_TYPE_HINT_MAP.keys(),
    }
    preferred_type: str | None = None
    for extra in (second_tok, third_tok):
        if not extra:
            continue
        if extra not in allowed_suffixes:
            return None
        if extra in _TYPE_HINT_MAP:
            preferred_type = _TYPE_HINT_MAP[extra]

    return OrdinalReference(
        position=position,
        is_last=is_last,
        is_previous_result=False,
        open_containing=open_containing,
        preferred_type=preferred_type,
        action_verb=verb,
    )


class SessionResultStore:
    """Maintains expiring selectable search results isolated by conversation session."""

    def __init__(self, *, ttl_seconds: float = 600.0, max_lists_per_session: int = 5) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_lists = max_lists_per_session
        self._sessions: dict[str, list[SelectableResultList]] = {}

    def record_results(
        self,
        *,
        conversation_id: str,
        source_tool: str,
        result_type: ResultType,
        items: list[dict[str, Any]],
        query: str = "",
        timestamp: float | None = None,
    ) -> SelectableResultList | None:
        """Store a normalized ordered result list for the given conversation session."""
        if not items or not conversation_id:
            return None
        now = timestamp if timestamp is not None else time.monotonic()
        list_id = uuid.uuid4().hex[:12]
        built: list[SelectableResult] = []
        for idx, raw in enumerate(items, start=1):
            pos = int(raw.get("position") or raw.get("index") or idx)
            target = str(raw.get("target") or "").strip()
            display_name = str(raw.get("display_name") or raw.get("name") or f"Result {pos}")
            item_type = str(raw.get("result_type") or result_type)
            if not target:
                continue
            built.append(
                SelectableResult(
                    result_id=f"{list_id}:{pos}",
                    display_name=display_name,
                    result_type=item_type,  # type: ignore[arg-type]
                    target=target,
                    position=pos,
                    source_tool=source_tool,
                    conversation_id=conversation_id,
                    timestamp=now,
                    metadata=dict(raw.get("metadata") or {}),
                )
            )
        if not built:
            return None
        result_list = SelectableResultList(
            list_id=list_id,
            conversation_id=conversation_id,
            source_tool=source_tool,
            result_type=result_type,
            query=query,
            created_at=now,
            items=tuple(built),
        )
        bucket = self._sessions.setdefault(conversation_id, [])
        bucket.append(result_list)
        if len(bucket) > self._max_lists:
            del bucket[:-self._max_lists]
        return result_list

    def record_from_tool_output(
        self,
        *,
        conversation_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        output: Any,
    ) -> SelectableResultList | None:
        """Extract selectable result items from supported search/list ToolOutputs."""
        if not getattr(output, "success", False):
            return None
        data = getattr(output, "data", None)
        if not isinstance(data, dict):
            return None

        if tool_name == "file_search":
            raw_results = data.get("results") or []
            items: list[dict[str, Any]] = []
            for row in raw_results:
                if not isinstance(row, dict) or not row.get("path"):
                    continue
                is_dir = bool(row.get("is_dir"))
                items.append(
                    {
                        "position": row.get("index"),
                        "display_name": row.get("name"),
                        "result_type": "folder" if is_dir else "file",
                        "target": str(row["path"]),
                        "metadata": {
                            "parent_dir": str(row.get("parent_dir") or ""),
                            "is_dir": is_dir,
                            "size_bytes": int(row.get("size_bytes") or 0),
                        },
                    }
                )
            list_type: ResultType = (
                "folder" if items and all(i["result_type"] == "folder" for i in items) else "file"
            )
            return self.record_results(
                conversation_id=conversation_id,
                source_tool="file_search",
                result_type=list_type,
                items=items,
                query=str(arguments.get("query") or ""),
            )

        if tool_name == "youtube_search":
            raw_videos = data.get("results") or []
            yt_items: list[dict[str, Any]] = []
            for row in raw_videos:
                if not isinstance(row, dict) or not row.get("url"):
                    continue
                yt_items.append(
                    {
                        "position": row.get("index"),
                        "display_name": row.get("title"),
                        "result_type": "youtube",
                        "target": str(row["url"]),
                        "metadata": {
                            "channel": str(row.get("channel") or "YouTube"),
                            "duration_seconds": row.get("duration_seconds"),
                        },
                    }
                )
            return self.record_results(
                conversation_id=conversation_id,
                source_tool="youtube_search",
                result_type="youtube",
                items=yt_items,
                query=str(arguments.get("query") or ""),
            )

        return None

    def clear_session(self, conversation_id: str) -> None:
        """Clear stored result lists for one conversation session."""
        self._sessions.pop(conversation_id, None)

    def resolve_selection(
        self,
        conversation_id: str,
        *,
        position: int | None = None,
        is_last: bool = False,
        is_previous_result: bool = False,
        preferred_type: str | None = None,
        now: float | None = None,
    ) -> SelectionResolution:
        """Resolve an ordinal/contextual selection strictly within *conversation_id*."""
        bucket = self._sessions.get(conversation_id, [])
        if not bucket:
            return SelectionResolution(
                status="empty",
                message="There are no recent search results in this conversation to select from.",
            )

        current_time = now if now is not None else time.monotonic()
        active_lists = [
            lst for lst in bucket if (current_time - lst.created_at) <= self._ttl_seconds
        ]
        if not active_lists:
            return SelectionResolution(
                status="expired",
                message=(
                    "Your earlier search results have expired. "
                    "Please search again so I can show fresh numbered results."
                ),
            )

        target_list: SelectableResultList | None = None
        if preferred_type:
            matching_type = [
                lst
                for lst in reversed(active_lists)
                if lst.result_type == preferred_type
                or any(it.result_type == preferred_type for it in lst.items)
            ]
            if not matching_type:
                return SelectionResolution(
                    status="empty",
                    message=(
                        f"I couldn't find any recent {preferred_type} search results "
                        "in this conversation."
                    ),
                )
            target_list = matching_type[0]
        elif is_previous_result and len(active_lists) >= 2:
            target_list = active_lists[-2]
        else:
            target_list = active_lists[-1]

        total = len(target_list.items)
        if total == 0:
            return SelectionResolution(
                status="empty",
                result_list=target_list,
                message="The previous search returned no selectable items.",
            )

        resolved_pos = total if is_last else (position or 1)
        if resolved_pos < 1 or resolved_pos > total:
            return SelectionResolution(
                status="out_of_range",
                result_list=target_list,
                message=(
                    f"Result {resolved_pos} does not exist. "
                    f"There {'is' if total == 1 else 'are'} only {total} "
                    f"result{'s' if total != 1 else ''} (1 to {total})."
                ),
            )

        item = next(
            (it for it in target_list.items if it.position == resolved_pos),
            target_list.items[resolved_pos - 1],
        )
        return SelectionResolution(
            status="resolved",
            item=item,
            result_list=target_list,
            message=f"Selected result {resolved_pos}: {item.display_name}.",
        )
