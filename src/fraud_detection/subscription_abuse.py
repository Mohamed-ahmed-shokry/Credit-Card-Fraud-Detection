"""Subscription, Free-Trial & Recurring Billing Abuse Defense Engine.

In-process, zero-dependency defense engine that detects multi-account
free-trial farming, virtual/prepaid trial abuse, card-fingerprint cycling,
failed re-bill velocity spikes, rapid cancel-and-resubscribe churning, and
prior confirmed subscription abuse markers. Places reversible subscription
freezes, escalates high-risk cases to ``CaseManager``, and streams domain
lifecycle events to ``EventBus``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(ts: str) -> datetime:
    parsed = datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _canonical_email(email: str) -> str:
    cleaned = email.strip().lower()
    if "@" not in cleaned:
        return cleaned
    local, domain = cleaned.split("@", 1)
    if "+" in local:
        local = local.split("+", 1)[0]
    if domain in {"gmail.com", "googlemail.com"}:
        local = local.replace(".", "")
    return f"{local}@{domain}"


class PlanTier(StrEnum):
    """Subscription plan tiers monitored by the engine."""

    FREE_TRIAL = "free_trial"
    STARTER = "starter"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class SubscriptionActionType(StrEnum):
    """Lifecycle operations monitored by the subscription abuse engine."""

    TRIAL_SIGNUP = "trial_signup"
    PAID_SIGNUP = "paid_signup"
    REBILL_ATTEMPT = "rebill_attempt"
    CANCEL = "cancel"
    REACTIVATE = "reactivate"


class SubscriptionSignalType(StrEnum):
    """Subscription and recurring-billing abuse signal categories."""

    FREE_TRIAL_FARMING = "free_trial_farming"
    VIRTUAL_PREPAID_TRIAL_ABUSE = "virtual_prepaid_trial_abuse"
    CARD_FINGERPRINT_CYCLING = "card_fingerprint_cycling"
    FAILED_REBILL_VELOCITY = "failed_rebill_velocity"
    RAPID_CHURN_RESUBSCRIBE = "rapid_churn_resubscribe"
    PRIOR_SUBSCRIPTION_ABUSE = "prior_subscription_abuse"


class SubscriptionRiskLevel(StrEnum):
    """Calibrated subscription abuse risk severity tier."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SubscriptionDefenseAction(StrEnum):
    """Automated defense action for subscription lifecycle operations."""

    ALLOW = "allow"
    REQUIRE_CARD_VERIFICATION = "require_card_verification"
    DENY_FREE_TRIAL = "deny_free_trial"
    FREEZE_SUBSCRIPTION = "freeze_subscription"
    BLOCK_AND_ESCALATE = "block_and_escalate"


class SubscriptionFreezeStatus(StrEnum):
    """Lifecycle status of a reversible subscription freeze."""

    ACTIVE = "active"
    RELEASED = "released"
    CONFIRMED_ABUSE_REVOKED = "confirmed_abuse_revoked"


@dataclass(slots=True)
class SubscriptionEvent:
    """Single subscription, free-trial, or recurring-billing lifecycle event."""

    account_id: str
    subscription_id: str
    merchant_id: str
    amount: float
    action_type: SubscriptionActionType | str = SubscriptionActionType.TRIAL_SIGNUP
    plan_tier: PlanTier | str = PlanTier.FREE_TRIAL
    card_fingerprint: str = ""
    email: str = ""
    device_id: str = ""
    ip_address: str = ""
    is_virtual_or_prepaid_card: bool = False
    rebill_failed: bool = False
    prior_abuse_flag: bool = False
    tenant_id: str = "default"
    event_id: str = field(default_factory=lambda: f"sub_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.account_id = self.account_id.strip()
        if not self.account_id:
            raise ValueError("account_id must not be empty")
        self.subscription_id = self.subscription_id.strip()
        if not self.subscription_id:
            raise ValueError("subscription_id must not be empty")
        self.merchant_id = self.merchant_id.strip()
        if not self.merchant_id:
            raise ValueError("merchant_id must not be empty")
        self.amount = float(self.amount)
        if self.amount < 0.0:
            raise ValueError("amount must be non-negative")
        if not isinstance(self.action_type, SubscriptionActionType):
            self.action_type = SubscriptionActionType(str(self.action_type).lower())
        if not isinstance(self.plan_tier, PlanTier):
            self.plan_tier = PlanTier(str(self.plan_tier).lower())
        self.card_fingerprint = self.card_fingerprint.strip()
        self.email = self.email.strip().lower()
        self.device_id = self.device_id.strip()
        self.ip_address = self.ip_address.strip()
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "account_id": self.account_id,
            "subscription_id": self.subscription_id,
            "merchant_id": self.merchant_id,
            "amount": self.amount,
            "action_type": SubscriptionActionType(self.action_type).value,
            "plan_tier": PlanTier(self.plan_tier).value,
            "card_fingerprint": self.card_fingerprint,
            "email": self.email,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "is_virtual_or_prepaid_card": self.is_virtual_or_prepaid_card,
            "rebill_failed": self.rebill_failed,
            "prior_abuse_flag": self.prior_abuse_flag,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SubscriptionEvent:
        return cls(
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            subscription_id=str(payload["subscription_id"]),
            merchant_id=str(payload["merchant_id"]),
            amount=float(payload["amount"]),
            action_type=SubscriptionActionType(
                str(payload.get("action_type", "trial_signup")).lower()
            ),
            plan_tier=PlanTier(str(payload.get("plan_tier", "free_trial")).lower()),
            card_fingerprint=str(payload.get("card_fingerprint", "")),
            email=str(payload.get("email", "")),
            device_id=str(payload.get("device_id", "")),
            ip_address=str(payload.get("ip_address", "")),
            is_virtual_or_prepaid_card=bool(payload.get("is_virtual_or_prepaid_card", False)),
            rebill_failed=bool(payload.get("rebill_failed", False)),
            prior_abuse_flag=bool(payload.get("prior_abuse_flag", False)),
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )
