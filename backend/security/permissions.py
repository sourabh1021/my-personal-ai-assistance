"""Permission policy manager separating authorization from intent recognition."""

from dataclasses import dataclass
from enum import StrEnum


class RiskLevel(StrEnum):
    """Tool execution risk tiers."""

    READ_ONLY = "read_only"
    LOW = "low"
    SENSITIVE = "sensitive"
    CRITICAL = "critical"


class PolicyAction(StrEnum):
    """Permission decision policy."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    """Result of evaluating a tool invocation against security policy."""

    allowed: bool
    requires_confirmation: bool
    result_code: str  # 'allowed' | 'approved' | 'denied' | 'blocked'
    reason: str


DEFAULT_POLICIES: dict[RiskLevel, PolicyAction] = {
    RiskLevel.READ_ONLY: PolicyAction.ALLOW,
    RiskLevel.LOW: PolicyAction.ALLOW,
    RiskLevel.SENSITIVE: PolicyAction.ASK,
    RiskLevel.CRITICAL: PolicyAction.ASK,
}


class PermissionManager:
    """Evaluates whether a registered tool is permitted to execute."""

    def __init__(self, overrides: dict[str, PolicyAction] | None = None) -> None:
        self._overrides: dict[str, PolicyAction] = dict(overrides or {})

    def set_policy(self, tool_name: str, policy: PolicyAction) -> None:
        """Configure per-tool policy override."""
        self._overrides[tool_name] = policy

    def evaluate(
        self,
        tool_name: str,
        risk_level: RiskLevel,
        *,
        user_confirmed: bool = False,
    ) -> PermissionDecision:
        """Evaluate tool permission independently of intent classification."""
        policy = self._overrides.get(tool_name, DEFAULT_POLICIES[risk_level])

        if policy == PolicyAction.DENY:
            return PermissionDecision(
                allowed=False,
                requires_confirmation=False,
                result_code="blocked",
                reason=f"Tool '{tool_name}' is denied by security policy.",
            )

        if policy == PolicyAction.ASK and not user_confirmed:
            return PermissionDecision(
                allowed=False,
                requires_confirmation=True,
                result_code="denied",
                reason=(
                    f"Tool '{tool_name}' ({risk_level.value}) requires explicit user confirmation."
                ),
            )

        return PermissionDecision(
            allowed=True,
            requires_confirmation=False,
            result_code="approved" if user_confirmed else "allowed",
            reason="Authorized by permission policy.",
        )
