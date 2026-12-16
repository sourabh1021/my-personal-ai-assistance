"""Phase 10 Personal Productivity & Assistant package."""

from productivity.briefing import DailyBriefingService
from productivity.calendar_service import CalendarManager
from productivity.email_assistant import EmailAssistantService
from productivity.focus import FocusModeService
from productivity.manager import ProductivityManager
from productivity.notes import NotesManager
from productivity.notifications import NotificationService
from productivity.planner_service import DailyPlannerService
from productivity.preferences import PersonalContextService
from productivity.reminders import ReminderEngine
from productivity.tasks import TaskManager

__all__ = [
    "CalendarManager",
    "DailyBriefingService",
    "DailyPlannerService",
    "EmailAssistantService",
    "FocusModeService",
    "NotesManager",
    "NotificationService",
    "PersonalContextService",
    "ProductivityManager",
    "ReminderEngine",
    "TaskManager",
]
