"""Shared structured result and telemetry models for Phase 7 Windows system control."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class SystemControlResult:
    """Structured outcome returned by every Phase 7 system controller operation."""

    operation: str
    success: bool
    message: str
    requested_value: Any = None
    previous_value: Any = None
    actual_value: Any = None
    implemented: bool = True
    error_category: str | None = None
    confirmation_required: bool = False
    duration_ms: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def to_tool_payload(self) -> dict[str, Any]:
        """Serialize structured result fields safely for ToolOutput.data and logging."""
        return {
            "operation": self.operation,
            "requested_value": self.requested_value,
            "previous_value": self.previous_value,
            "actual_value": self.actual_value,
            "error_category": self.error_category,
            "confirmation_required": self.confirmation_required,
            "duration_ms": self.duration_ms,
            **self.data,
        }
