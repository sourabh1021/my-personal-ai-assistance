"""Timezone-aware multilingual (EN / HI / Hinglish) date, time, and recurrence parser."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable
from dataclasses import dataclass

WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "mon": 0,
    "somvar": 0,
    "somvaar": 0,
    "सोमवार": 0,
    "tuesday": 1,
    "tue": 1,
    "mangalvar": 1,
    "mangalvaar": 1,
    "मंगलवार": 1,
    "wednesday": 2,
    "wed": 2,
    "budhvar": 2,
    "budhvaar": 2,
    "बुधवार": 2,
    "thursday": 3,
    "thu": 3,
    "guruvar": 3,
    "guruvaar": 3,
    "गुरुवार": 3,
    "friday": 4,
    "fri": 4,
    "shukravar": 4,
    "shukravaar": 4,
    "शुक्रवार": 4,
    "saturday": 5,
    "sat": 5,
    "shanivar": 5,
    "shanivaar": 5,
    "शनिवार": 5,
    "sunday": 6,
    "sun": 6,
    "ravivar": 6,
    "ravivaar": 6,
    "रविवार": 6,
}

_NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "ek": 1,
    "एक": 1,
    "two": 2,
    "do": 2,
    "दो": 2,
    "three": 3,
    "teen": 3,
    "तीन": 3,
    "four": 4,
    "char": 4,
    "चार": 4,
    "five": 5,
    "paanch": 5,
    "panch": 5,
    "पाँच": 5,
    "ten": 10,
    "das": 10,
    "दस": 10,
    "fifteen": 15,
    "pandrah": 15,
    "पंद्रह": 15,
    "twenty": 20,
    "bees": 20,
    "बीस": 20,
    "thirty": 30,
    "tees": 30,
    "तीस": 30,
    "half": 30,
    "aadha": 30,
    "forty": 40,
    "forty-five": 45,
    "sixty": 60,
}


@dataclass(slots=True)
class ParsedSchedule:
    """Result of parsing a natural-language schedule or deadline."""

    due_at_utc: dt.datetime | None = None
    due_date: str | None = None
    due_time: str | None = None
    recurrence: str = "none"
    recurrence_rule: str = ""
    timezone_name: str = "local"
    ambiguous: bool = False
    clarification: str = ""


def utc_now() -> dt.datetime:
    """Return current timezone-aware UTC datetime."""
    return dt.datetime.now(dt.UTC)


def local_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    """Convert UTC datetime to user's system local timezone."""
    base = now_utc or utc_now()
    if base.tzinfo is None:
        base = base.replace(tzinfo=dt.UTC)
    return base.astimezone()


def to_iso_utc(value: dt.datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC."""
    aware = value if value.tzinfo is not None else value.replace(tzinfo=dt.UTC)
    return aware.astimezone(dt.UTC).isoformat()


def from_iso_utc(raw: str) -> dt.datetime:
    """Parse an ISO-8601 timestamp cleanly as timezone-aware UTC."""
    parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC)


def advance_recurrence(
    current_utc: dt.datetime,
    recurrence: str,
    rule: str = "",
) -> dt.datetime | None:
    """Compute next occurrence timestamp preserving local wall-clock time across DST."""
    rec = (recurrence or "none").lower()
    if rec == "none":
        return None
    loc = current_utc.astimezone()
    if rec == "daily":
        return (loc + dt.timedelta(days=1)).astimezone(dt.UTC)
    if rec == "weekly":
        return (loc + dt.timedelta(weeks=1)).astimezone(dt.UTC)
    if rec == "monthly":
        year = loc.year + (1 if loc.month == 12 else 0)
        month = 1 if loc.month == 12 else loc.month + 1
        # Clamp day cleanly to month length (e.g., Jan 31 -> Feb 28/29)
        for day in range(loc.day, 27, -1):
            try:
                return loc.replace(year=year, month=month, day=day).astimezone(dt.UTC)
            except ValueError:
                continue
        return loc.replace(year=year, month=month, day=28).astimezone(dt.UTC)
    if rec == "custom":
        m = re.search(r"every[_\s]+(\d+)\s*(minute|min|hour|hr|day)", rule.lower())
        if m:
            n = max(1, int(m.group(1)))
            unit = m.group(2)
            if unit.startswith("min"):
                return (loc + dt.timedelta(minutes=n)).astimezone(dt.UTC)
            if unit.startswith(("hour", "hr")):
                return (loc + dt.timedelta(hours=n)).astimezone(dt.UTC)
            return (loc + dt.timedelta(days=n)).astimezone(dt.UTC)
    return (loc + dt.timedelta(days=1)).astimezone(dt.UTC)


def _extract_time_hm(lower: str) -> tuple[int, int, bool] | None:
    """Return `(hour, minute, period_explicit)` if time is present."""
    # Hinglish "subah 8 baje", "sham 6:30 baje", "raat 9 baje"
    if m_hi := re.search(
        r"\b(?:(subah|morning|dopahar|afternoon|sham|shaam|evening|raat|night)\s*)?"
        r"(\d{1,2})(?::(\d{2}))?\s*(?:baje|बजे)\b",
        lower,
    ):
        hr = int(m_hi.group(2))
        mn = int(m_hi.group(3) or 0)
        period = (m_hi.group(1) or "").lower()
        explicit = bool(period)
        if period in {"sham", "shaam", "evening", "raat", "night"} and hr < 12:
            hr += 12
        elif period in {"dopahar", "afternoon"} and hr < 12 and hr != 12:
            hr += 12
        elif period in {"subah", "morning"} and hr == 12:
            hr = 0
        if 0 <= hr <= 23 and 0 <= mn <= 59:
            return hr, mn, explicit

    # Standard "at 9 AM", "9:30 pm", "21:00"
    if m_ampm := re.search(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b", lower):
        hr = int(m_ampm.group(1))
        mn = int(m_ampm.group(2) or 0)
        ampm = m_ampm.group(3).replace(".", "")
        if 1 <= hr <= 12 and 0 <= mn <= 59:
            if ampm == "pm" and hr != 12:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
            return hr, mn, True

    if m_24 := re.search(r"\b(?:at\s+)?([01]?\d|2[0-3]):([0-5]\d)\b", lower):
        return int(m_24.group(1)), int(m_24.group(2)), True

    if m_bare := re.search(r"\bat\s+(\d{1,2})\b", lower):
        hr = int(m_bare.group(1))
        if 1 <= hr <= 12:
            return hr, 0, False
    return None


def _parse_qty(tok: str) -> int | None:
    low = tok.strip().lower()
    if low.isdigit():
        return int(low)
    return _NUMBER_WORDS.get(low)


def parse_natural_schedule(
    text: str,
    *,
    now_fn: Callable[[], dt.datetime] | None = None,
    require_time_for_reminder: bool = False,
) -> ParsedSchedule:
    """Parse English/Hindi/Hinglish deadlines, relative durations, and recurrences."""
    now_u = now_fn() if now_fn else utc_now()
    loc_now = local_now(now_u)
    tz_name = str(loc_now.tzname() or "local")
    lower = text.strip().lower()

    # Check explicitly ambiguous vague expressions first
    has_anchor = re.search(
        r"\d+|today|tomorrow|kal|aaj|parso|monday|tuesday|wednesday|"
        r"thursday|friday|saturday|sunday",
        lower,
    )
    if (
        re.search(r"\b(?:later|sometime|some time|baad mein|kisi din|bad me|कभी|बाद में)\b", lower)
        and not has_anchor
    ):
        return ParsedSchedule(
            timezone_name=tz_name,
            ambiguous=True,
            clarification="When exactly should I schedule that? Please specify a date or time.",
        )

    # 1. Relative time expressions ("in 10 minutes", "after 30 minutes", "10 minute baad")
    qty_pat = (
        r"(\d+|one|two|three|four|five|ten|fifteen|twenty|thirty|half|sixty|"
        r"ek|do|teen|char|paanch|das|pandrah|bees|tees)"
    )
    if m_rel := re.search(
        rf"(?:in|after|baad|के\s*बाद)?\s*{qty_pat}\s*"
        r"(minutes?|mins?|minute|hours?|hrs?|hour|days?|ghante|ghanta|minat|मिनट|घंटे)"
        r"\s*(?:after|baad|mein|में|later|from now)?",
        lower,
    ):
        qty = _parse_qty(m_rel.group(1))
        unit = m_rel.group(2)
        if qty is not None and qty > 0:
            if unit.startswith(("min", "मिन")):
                target_loc = loc_now + dt.timedelta(minutes=qty)
            elif unit.startswith(("hour", "hr", "ghant", "घंट")):
                target_loc = loc_now + dt.timedelta(hours=qty)
            else:
                target_loc = loc_now + dt.timedelta(days=qty)
            target_utc = target_loc.astimezone(dt.UTC)
            return ParsedSchedule(
                due_at_utc=target_utc,
                due_date=target_loc.strftime("%Y-%m-%d"),
                due_time=target_loc.strftime("%H:%M"),
                timezone_name=tz_name,
            )

    # 2. Recurrence detection
    recurrence = "none"
    recurrence_rule = ""
    weekday_target: int | None = None
    if re.search(r"\b(every\s*day|daily|roz|har\s*din|प्रतिदिन|रोज़)\b", lower):
        recurrence = "daily"
        recurrence_rule = "daily"
    elif m_wrec := re.search(
        r"\b(?:every|har|हर)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday|somvar|mangalvar|budhvar|guruvar|shukravar|shanivar|ravivar|week)\b",
        lower,
    ):
        recurrence = "weekly"
        tok = m_wrec.group(1)
        recurrence_rule = f"weekly:{tok}"
        weekday_target = WEEKDAYS.get(tok)
    elif re.search(r"\b(every\s*month|monthly|har\s*mahine)\b", lower):
        recurrence = "monthly"
        recurrence_rule = "monthly"

    # 3. Date anchor detection
    target_date: dt.date | None = None
    if re.search(r"\b(today|aaj|आज)\b", lower):
        target_date = loc_now.date()
    elif re.search(r"\b(day after tomorrow|parso|परसों)\b", lower):
        target_date = loc_now.date() + dt.timedelta(days=2)
    elif re.search(r"\b(tomorrow|kal|कल)\b", lower):
        target_date = loc_now.date() + dt.timedelta(days=1)
    elif m_iso := re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", lower):
        try:
            target_date = dt.date.fromisoformat(m_iso.group(1))
        except ValueError:
            target_date = None
    else:
        for w_name, w_idx in WEEKDAYS.items():
            if re.search(rf"\b{re.escape(w_name)}\b", lower):
                weekday_target = w_idx
                break
        if weekday_target is not None:
            days_ahead = (weekday_target - loc_now.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            target_date = loc_now.date() + dt.timedelta(days=days_ahead)

    time_info = _extract_time_hm(lower)
    if time_info is not None:
        hr, mn, period_explicit = time_info
        if not period_explicit and re.search(r"\bat\s+\d{1,2}\b", lower):
            return ParsedSchedule(
                timezone_name=tz_name,
                ambiguous=True,
                clarification=f"Did you mean {hr}:00 AM or {hr}:00 PM?",
            )
        if target_date is None:
            candidate = loc_now.replace(hour=hr, minute=mn, second=0, microsecond=0)
            if candidate <= loc_now and recurrence == "none":
                candidate = candidate + dt.timedelta(days=1)
            target_date = candidate.date()
        target_loc = dt.datetime(
            target_date.year, target_date.month, target_date.day, hr, mn, tzinfo=loc_now.tzinfo
        )
        return ParsedSchedule(
            due_at_utc=target_loc.astimezone(dt.UTC),
            due_date=target_date.isoformat(),
            due_time=f"{hr:02d}:{mn:02d}",
            recurrence=recurrence,
            recurrence_rule=recurrence_rule,
            timezone_name=tz_name,
        )

    if target_date is not None:
        # Date given without specific time
        default_hr = 9 if require_time_for_reminder else 18
        target_loc = dt.datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            default_hr,
            0,
            tzinfo=loc_now.tzinfo,
        )
        return ParsedSchedule(
            due_at_utc=target_loc.astimezone(dt.UTC),
            due_date=target_date.isoformat(),
            due_time=None if not require_time_for_reminder else f"{default_hr:02d}:00",
            recurrence=recurrence,
            recurrence_rule=recurrence_rule,
            timezone_name=tz_name,
        )

    if recurrence != "none":
        next_loc = (loc_now + dt.timedelta(days=1)).replace(
            hour=9, minute=0, second=0, microsecond=0
        )
        return ParsedSchedule(
            due_at_utc=next_loc.astimezone(dt.UTC),
            due_date=next_loc.date().isoformat(),
            due_time="09:00",
            recurrence=recurrence,
            recurrence_rule=recurrence_rule,
            timezone_name=tz_name,
        )

    if require_time_for_reminder:
        return ParsedSchedule(
            timezone_name=tz_name,
            ambiguous=True,
            clarification="What date or time should I set that reminder for?",
        )
    return ParsedSchedule(timezone_name=tz_name)
