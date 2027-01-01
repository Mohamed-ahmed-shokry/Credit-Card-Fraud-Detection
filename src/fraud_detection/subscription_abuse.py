"""Subscription, Free-Trial & Recurring Billing Abuse Defense Engine.

In-process, zero-dependency defense engine that detects multi-account
free-trial farming, virtual/prepaid trial abuse, card-fingerprint cycling,
failed re-bill velocity spikes, rapid cancel-and-resubscribe churning, and
prior confirmed subscription abuse markers. Places reversible subscription
freezes, escalates high-risk cases to ``CaseManager``, and streams domain
lifecycle events to ``EventBus``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum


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
