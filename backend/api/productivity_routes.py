"""REST routes for Phase 10 Productivity (tasks, reminders, notes, calendar, focus, briefing)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from api.deps import ContainerDep
from core.errors import PermissionDeniedError, ToolExecutionError

router = APIRouter(prefix="/api/productivity", tags=["productivity"])


class TaskCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=2000)
    due_date: str | None = None
    due_time: str | None = None
    due_text: str = ""
    priority: str = "medium"
    category: str = "general"
    tags: list[str] = Field(default_factory=list)
    recurrence: str = "none"
    recurrence_rule: str = ""


class TaskUpdateRequest(BaseModel):
    title: str | None = None
    description: str | None = None
    due_date: str | None = None
    due_time: str | None = None
    priority: str | None = None
    status: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    recurrence: str | None = None


class ReminderCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    message: str = ""
    when_text: str = ""
    remind_at_utc: str | None = None
    recurrence: str = "none"
    recurrence_rule: str = ""
    task_id: str | None = None


class ReminderSnoozeRequest(BaseModel):
    minutes: int = Field(default=15, ge=1, le=1440)


class ReminderRescheduleRequest(BaseModel):
    when_text: str = ""
    remind_at_utc: str | None = None


class ReminderStatusRequest(BaseModel):
    status: str = Field(pattern="^(dismissed|completed|cancelled)$")


class NoteCreateRequest(BaseModel):
    title: str = ""
    content: str = Field(min_length=1, max_length=8000)
    category: str = "general"
    tags: list[str] = Field(default_factory=list)
    pinned: bool = False
    save_to_memory: bool = False
    memory_consent_given: bool = False


class NoteUpdateRequest(BaseModel):
    title: str | None = None
    content: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    pinned: bool | None = None
    archived: bool | None = None


class CalendarCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    when_text: str = ""
    start_at_utc: str | None = None
    end_at_utc: str | None = None
    duration_minutes: int = Field(default=60, ge=10, le=720)
    description: str = ""
    category: str = "general"
    location: str = ""
    recurrence: str = "none"
    recurrence_rule: str = ""
    reminder_minutes_before: int | None = 15


class CalendarUpdateRequest(BaseModel):
    title: str | None = None
    when_text: str | None = None
    start_at_utc: str | None = None
    end_at_utc: str | None = None
    description: str | None = None
    category: str | None = None
    location: str | None = None
    status: str | None = None


class FocusStartRequest(BaseModel):
    subject: str = "Focus Session"
    duration_minutes: int | None = Field(default=None, ge=1, le=480)
    mode: str = "pomodoro"
    task_id: str | None = None
    notes: str = ""


class FocusFinishRequest(BaseModel):
    status: str = Field(default="completed", pattern="^(completed|cancelled)$")
    notes: str | None = None


class DeferralRequest(BaseModel):
    user_confirmed: bool = False


class NotificationStatusRequest(BaseModel):
    status: str = Field(pattern="^(unread|acknowledged|snoozed|dismissed)$")


class NotificationPreferencesRequest(BaseModel):
    enabled: bool | None = None
    voice_announcements_enabled: bool | None = None
    desktop_toasts_enabled: bool | None = None
    deadline_lead_minutes: int | None = Field(default=None, ge=0, le=120)
    auto_morning_briefing: bool | None = None


class ProductivityPreferenceUpdateRequest(BaseModel):
    key: str = Field(min_length=1, max_length=80)
    value: Any
    category: str = "productivity"
    consent_given: bool = True


class EmailDraftCreateRequest(BaseModel):
    recipient: str = ""
    subject: str = Field(min_length=1, max_length=240)
    body: str = Field(min_length=1, max_length=8000)


class EmailDraftUpdateRequest(BaseModel):
    recipient: str | None = None
    subject: str | None = None
    body: str | None = None


class ConfirmRequest(BaseModel):
    user_confirmed: bool = False


async def _exec_tool(
    container: ContainerDep,
    tool_name: str,
    args: dict[str, Any],
    *,
    user_confirmed: bool = False,
) -> dict[str, object]:
    try:
        out = await container.tool_registry.execute(
            tool_name, args, user_confirmed=user_confirmed
        )
        return out.model_dump()
    except PermissionDeniedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ToolExecutionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/overview")
async def get_productivity_overview(container: ContainerDep) -> dict[str, object]:
    """Return full real SQLite productivity overview for the desktop dashboard."""
    return await container.productivity.overview()


@router.get("/tasks")
async def list_tasks(
    container: ContainerDep,
    view: str = Query(default="all"),
    priority: str | None = None,
    category: str | None = None,
    q: str = Query(default=""),
) -> dict[str, object]:
    items = await container.productivity.tasks.list_tasks(
        view=view, priority=priority, category=category, search=q
    )
    return {"tasks": items}


@router.post("/tasks")
async def create_task(body: TaskCreateRequest, container: ContainerDep) -> dict[str, object]:
    return await _exec_tool(
        container,
        "task_manage",
        {"action": "create", **body.model_dump()},
    )


@router.patch("/tasks/{task_id}")
async def update_task(
    task_id: str, body: TaskUpdateRequest, container: ContainerDep
) -> dict[str, object]:
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    return await _exec_tool(
        container,
        "task_manage",
        {"action": "update", "task_id": task_id, **payload},
    )


@router.delete("/tasks/{task_id}")
async def delete_task(
    task_id: str,
    container: ContainerDep,
    user_confirmed: bool = Query(default=False),
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "task_delete",
        {"task_id": task_id},
        user_confirmed=user_confirmed,
    )


@router.get("/reminders")
async def list_reminders(
    container: ContainerDep,
    include_inactive: bool = Query(default=False),
) -> dict[str, object]:
    items = await container.productivity.reminders.list_reminders(
        include_inactive=include_inactive
    )
    return {"reminders": items}


@router.post("/reminders")
async def create_reminder(
    body: ReminderCreateRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "reminder_manage",
        {"action": "create", **body.model_dump()},
    )


@router.post("/reminders/{reminder_id}/snooze")
async def snooze_reminder(
    reminder_id: str, body: ReminderSnoozeRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "reminder_manage",
        {"action": "snooze", "reminder_id": reminder_id, "minutes": body.minutes},
    )


@router.post("/reminders/{reminder_id}/reschedule")
async def reschedule_reminder(
    reminder_id: str, body: ReminderRescheduleRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "reminder_manage",
        {"action": "reschedule", "reminder_id": reminder_id, **body.model_dump()},
    )


@router.post("/reminders/{reminder_id}/status")
async def set_reminder_status(
    reminder_id: str, body: ReminderStatusRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "reminder_manage",
        {"action": body.status, "reminder_id": reminder_id},
    )


@router.delete("/reminders/{reminder_id}")
async def delete_reminder(
    reminder_id: str,
    container: ContainerDep,
    user_confirmed: bool = Query(default=False),
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "reminder_delete",
        {"reminder_id": reminder_id},
        user_confirmed=user_confirmed,
    )


@router.get("/notes")
async def list_notes(
    container: ContainerDep,
    q: str = Query(default=""),
    category: str | None = None,
    pinned_only: bool = Query(default=False),
    include_archived: bool = Query(default=False),
) -> dict[str, object]:
    items = await container.productivity.notes.list_notes(
        search=q,
        category=category,
        pinned_only=pinned_only,
        include_archived=include_archived,
    )
    return {"notes": items}


@router.post("/notes")
async def create_note(body: NoteCreateRequest, container: ContainerDep) -> dict[str, object]:
    return await _exec_tool(
        container,
        "note_manage",
        {"action": "create", **body.model_dump()},
    )


@router.patch("/notes/{note_id}")
async def update_note(
    note_id: str, body: NoteUpdateRequest, container: ContainerDep
) -> dict[str, object]:
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    return await _exec_tool(
        container,
        "note_manage",
        {"action": "update", "note_id": note_id, **payload},
    )


@router.delete("/notes/{note_id}")
async def delete_note(
    note_id: str,
    container: ContainerDep,
    user_confirmed: bool = Query(default=False),
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "note_delete",
        {"note_id": note_id},
        user_confirmed=user_confirmed,
    )


@router.get("/calendar")
async def list_calendar_events(
    container: ContainerDep,
    view: str = Query(default="week"),
    date: str | None = Query(default=None),
) -> dict[str, object]:
    items = await container.productivity.calendar.list_events(view=view, reference_date=date)
    return {
        "events": items,
        "sync": container.productivity.calendar.external_sync_status(),
    }


@router.post("/calendar")
async def create_calendar_event(
    body: CalendarCreateRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "calendar_manage",
        {"action": "create", **body.model_dump()},
    )


@router.patch("/calendar/{event_id}")
async def update_calendar_event(
    event_id: str, body: CalendarUpdateRequest, container: ContainerDep
) -> dict[str, object]:
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    return await _exec_tool(
        container,
        "calendar_manage",
        {"action": "update", "event_id": event_id, **payload},
    )


@router.delete("/calendar/{event_id}")
async def delete_calendar_event(
    event_id: str,
    container: ContainerDep,
    user_confirmed: bool = Query(default=False),
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "calendar_delete",
        {"event_id": event_id},
        user_confirmed=user_confirmed,
    )


@router.get("/focus")
async def get_focus_state(container: ContainerDep) -> dict[str, object]:
    await container.productivity.focus.check_completions()
    active = await container.productivity.focus.get_active_session()
    history = await container.productivity.focus.list_sessions(limit=25)
    stats = await container.productivity.focus.stats(days=7)
    return {"active_session": active, "history": history, "stats": stats}


@router.post("/focus/start")
async def start_focus(body: FocusStartRequest, container: ContainerDep) -> dict[str, object]:
    return await _exec_tool(
        container,
        "focus_manage",
        {"action": "start", **body.model_dump()},
    )


@router.post("/focus/{session_id}/pause")
async def pause_focus(session_id: str, container: ContainerDep) -> dict[str, object]:
    return await _exec_tool(
        container,
        "focus_manage",
        {"action": "pause", "session_id": session_id},
    )


@router.post("/focus/{session_id}/resume")
async def resume_focus(session_id: str, container: ContainerDep) -> dict[str, object]:
    return await _exec_tool(
        container,
        "focus_manage",
        {"action": "resume", "session_id": session_id},
    )


@router.post("/focus/{session_id}/finish")
async def finish_focus(
    session_id: str, body: FocusFinishRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "focus_manage",
        {"action": body.status, "session_id": session_id, "notes": body.notes},
    )


@router.get("/plan")
async def get_daily_plan(
    container: ContainerDep,
    date: str | None = Query(default=None),
    available_minutes: int | None = Query(default=None, ge=25, le=720),
) -> dict[str, object]:
    return await container.productivity.planner.build_daily_plan(
        target_date=date, available_minutes=available_minutes
    )


@router.post("/plan/defer-low-priority")
async def defer_low_priority_tasks(
    body: DeferralRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "schedule_apply",
        {"action": "defer_low_priority"},
        user_confirmed=body.user_confirmed,
    )


@router.get("/briefing")
async def get_daily_briefing(container: ContainerDep) -> dict[str, object]:
    return await container.productivity.briefing.generate_briefing()


@router.get("/notifications")
async def list_notifications(
    container: ContainerDep,
    unread_only: bool = Query(default=False),
) -> dict[str, object]:
    items = await container.productivity.notifications.list_notifications(unread_only=unread_only)
    prefs = await container.productivity.notifications.get_preferences()
    return {"notifications": items, "preferences": prefs}


@router.post("/notifications/{notif_id}/status")
async def update_notification_status(
    notif_id: str, body: NotificationStatusRequest, container: ContainerDep
) -> dict[str, object]:
    updated = await container.productivity.notifications.update_status(notif_id, body.status)
    if updated is None:
        raise HTTPException(status_code=404, detail="Notification not found.")
    return {"notification": updated}


@router.put("/notifications/preferences")
async def update_notification_preferences(
    body: NotificationPreferencesRequest, container: ContainerDep
) -> dict[str, object]:
    prefs = await container.productivity.notifications.update_preferences(body.model_dump())
    return {"preferences": prefs}


@router.get("/preferences")
async def get_productivity_preferences(container: ContainerDep) -> dict[str, object]:
    return await container.productivity.preferences.summarize_personal_context()


@router.put("/preferences")
async def set_productivity_preference(
    body: ProductivityPreferenceUpdateRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "preference_manage",
        {"action": "set", **body.model_dump()},
    )


@router.get("/email/drafts")
async def list_email_drafts(container: ContainerDep) -> dict[str, object]:
    drafts = await container.productivity.email.list_drafts()
    return {
        "integration": container.productivity.email.integration_status(),
        "drafts": drafts,
    }


@router.post("/email/drafts")
async def create_email_draft(
    body: EmailDraftCreateRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "email_draft",
        {"action": "create", **body.model_dump()},
    )


@router.patch("/email/drafts/{draft_id}")
async def update_email_draft(
    draft_id: str, body: EmailDraftUpdateRequest, container: ContainerDep
) -> dict[str, object]:
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    return await _exec_tool(
        container,
        "email_draft",
        {"action": "update", "draft_id": draft_id, **payload},
    )


@router.post("/email/drafts/{draft_id}/send")
async def send_email_draft(
    draft_id: str, body: ConfirmRequest, container: ContainerDep
) -> dict[str, object]:
    return await _exec_tool(
        container,
        "email_send",
        {"draft_id": draft_id},
        user_confirmed=body.user_confirmed,
    )


@router.delete("/email/drafts/{draft_id}")
async def delete_email_draft(
    draft_id: str,
    container: ContainerDep,
    user_confirmed: bool = Query(default=False),
) -> dict[str, object]:
    if not user_confirmed:
        raise HTTPException(
            status_code=403,
            detail="Explicit confirmation required to delete an email draft.",
        )
    deleted = await container.productivity.email.delete_draft(draft_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Draft not found.")
    return {"deleted": True, "draft_id": draft_id}
