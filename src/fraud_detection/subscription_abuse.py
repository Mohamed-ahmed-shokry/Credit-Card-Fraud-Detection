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
from datetime import UTC, datetime, timedelta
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

@dataclass(slots=True)
class SubscriptionRiskSignal:
    """Single subscription abuse indicator emitted by an analyzer."""

    signal_type: SubscriptionSignalType | str
    severity: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal_type, SubscriptionSignalType):
            self.signal_type = SubscriptionSignalType(str(self.signal_type).lower())
        self.severity = _clamp(self.severity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_type": SubscriptionSignalType(self.signal_type).value,
            "severity": round(self.severity, 4),
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SubscriptionRiskSignal:
        return cls(
            signal_type=SubscriptionSignalType(str(payload["signal_type"]).lower()),
            severity=float(payload["severity"]),
            detail=str(payload["detail"]),
            evidence=dict(payload.get("evidence", {})),
        )


@dataclass(slots=True)
class SubscriptionFreezeRecord:
    """Reversible freeze placed on a suspicious subscription or trial account."""

    account_id: str
    subscription_id: str
    merchant_id: str
    event_id: str
    amount: float
    reason: str
    tenant_id: str = "default"
    status: SubscriptionFreezeStatus | str = SubscriptionFreezeStatus.ACTIVE
    freeze_id: str = field(default_factory=lambda: f"subf_{uuid4().hex[:12]}")
    created_at: str = field(default_factory=_utc_now_iso)
    resolved_at: str | None = None
    resolution_note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, SubscriptionFreezeStatus):
            self.status = SubscriptionFreezeStatus(str(self.status).lower())
        self.amount = max(0.0, float(self.amount))

    def to_dict(self) -> dict[str, Any]:
        return {
            "freeze_id": self.freeze_id,
            "account_id": self.account_id,
            "subscription_id": self.subscription_id,
            "merchant_id": self.merchant_id,
            "event_id": self.event_id,
            "amount": self.amount,
            "reason": self.reason,
            "tenant_id": self.tenant_id,
            "status": SubscriptionFreezeStatus(self.status).value,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "resolution_note": self.resolution_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SubscriptionFreezeRecord:
        return cls(
            freeze_id=str(payload["freeze_id"]),
            account_id=str(payload["account_id"]),
            subscription_id=str(payload["subscription_id"]),
            merchant_id=str(payload["merchant_id"]),
            event_id=str(payload["event_id"]),
            amount=float(payload.get("amount", 0.0)),
            reason=str(payload.get("reason", "")),
            tenant_id=str(payload.get("tenant_id", "default")),
            status=SubscriptionFreezeStatus(str(payload.get("status", "active")).lower()),
            created_at=str(payload.get("created_at", _utc_now_iso())),
            resolved_at=str(payload["resolved_at"])
            if payload.get("resolved_at") is not None
            else None,
            resolution_note=str(payload.get("resolution_note", "")),
        )


@dataclass(slots=True)
class SubscriptionAssessment:
    """Calibrated defense assessment for a subscription lifecycle event."""

    event_id: str
    account_id: str
    subscription_id: str
    merchant_id: str
    action_type: SubscriptionActionType | str
    plan_tier: PlanTier | str
    amount: float
    risk_score: float
    risk_level: SubscriptionRiskLevel | str
    defense_action: SubscriptionDefenseAction | str
    signals: list[SubscriptionRiskSignal] = field(default_factory=list)
    freeze_id: str | None = None
    case_id: str | None = None
    tenant_id: str = "default"
    assessment_id: str = field(default_factory=lambda: f"suba_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.action_type, SubscriptionActionType):
            self.action_type = SubscriptionActionType(str(self.action_type).lower())
        if not isinstance(self.plan_tier, PlanTier):
            self.plan_tier = PlanTier(str(self.plan_tier).lower())
        if not isinstance(self.risk_level, SubscriptionRiskLevel):
            self.risk_level = SubscriptionRiskLevel(str(self.risk_level).lower())
        if not isinstance(self.defense_action, SubscriptionDefenseAction):
            self.defense_action = SubscriptionDefenseAction(str(self.defense_action).lower())
        self.risk_score = _clamp(self.risk_score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "event_id": self.event_id,
            "account_id": self.account_id,
            "subscription_id": self.subscription_id,
            "merchant_id": self.merchant_id,
            "action_type": SubscriptionActionType(self.action_type).value,
            "plan_tier": PlanTier(self.plan_tier).value,
            "amount": self.amount,
            "risk_score": round(self.risk_score, 4),
            "risk_level": SubscriptionRiskLevel(self.risk_level).value,
            "defense_action": SubscriptionDefenseAction(self.defense_action).value,
            "signals": [s.to_dict() for s in self.signals],
            "freeze_id": self.freeze_id,
            "case_id": self.case_id,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SubscriptionAssessment:
        return cls(
            assessment_id=str(payload["assessment_id"]),
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            subscription_id=str(payload["subscription_id"]),
            merchant_id=str(payload["merchant_id"]),
            action_type=SubscriptionActionType(
                str(payload.get("action_type", "trial_signup")).lower()
            ),
            plan_tier=PlanTier(str(payload.get("plan_tier", "free_trial")).lower()),
            amount=float(payload.get("amount", 0.0)),
            risk_score=float(payload.get("risk_score", 0.0)),
            risk_level=SubscriptionRiskLevel(str(payload.get("risk_level", "low")).lower()),
            defense_action=SubscriptionDefenseAction(
                str(payload.get("defense_action", "allow")).lower()
            ),
            signals=[SubscriptionRiskSignal.from_dict(s) for s in payload.get("signals", [])],
            freeze_id=str(payload["freeze_id"]) if payload.get("freeze_id") is not None else None,
            case_id=str(payload["case_id"]) if payload.get("case_id") is not None else None,
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


class TrialFarmingAnalyzer:
    """Detects multi-account free-trial farming and virtual/prepaid trial abuse."""

    def __init__(
        self,
        *,
        window_days: float = 30.0,
        linked_account_threshold: int = 3,
    ) -> None:
        self.window_days = float(window_days)
        self.linked_account_threshold = int(linked_account_threshold)

    def analyze(
        self,
        event: SubscriptionEvent,
        history: list[SubscriptionEvent],
        *,
        reference_time: datetime | None = None,
    ) -> list[SubscriptionRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(days=self.window_days)
        recent = [ev for ev in history if _parse_iso(ev.timestamp) >= cutoff]
        signals: list[SubscriptionRiskSignal] = []

        action = SubscriptionActionType(event.action_type)
        tier = PlanTier(event.plan_tier)
        is_trial = action is SubscriptionActionType.TRIAL_SIGNUP or tier is PlanTier.FREE_TRIAL
        if not is_trial:
            return signals

        canon_email = _canonical_email(event.email) if event.email else ""
        linked_accounts: set[str] = {event.account_id}
        if event.device_id:
            linked_accounts.update(
                ev.account_id for ev in recent if ev.device_id == event.device_id
            )
        if event.ip_address:
            linked_accounts.update(
                ev.account_id for ev in recent if ev.ip_address == event.ip_address
            )
        if canon_email:
            linked_accounts.update(
                ev.account_id
                for ev in recent
                if ev.email and _canonical_email(ev.email) == canon_email
            )

        if len(linked_accounts) >= self.linked_account_threshold:
            severity = _clamp(
                0.55 + 0.1 * (len(linked_accounts) - self.linked_account_threshold),
                0.55,
                0.92,
            )
            signals.append(
                SubscriptionRiskSignal(
                    signal_type=SubscriptionSignalType.FREE_TRIAL_FARMING,
                    severity=severity,
                    detail=(
                        f"{len(linked_accounts)} accounts share device, IP, or canonical "
                        f"email for free trials within {int(self.window_days)}d"
                    ),
                    evidence={"linked_accounts_count": len(linked_accounts)},
                )
            )

        if event.is_virtual_or_prepaid_card:
            signals.append(
                SubscriptionRiskSignal(
                    signal_type=SubscriptionSignalType.VIRTUAL_PREPAID_TRIAL_ABUSE,
                    severity=0.45,
                    detail="Free-trial signup attempted with a virtual or prepaid card",
                    evidence={"is_virtual_or_prepaid_card": True},
                )
            )
        return signals


class CardCyclingAnalyzer:
    """Detects card-fingerprint cycling across accounts and failed re-bill velocity spikes."""

    def __init__(
        self,
        *,
        window_days: float = 30.0,
        card_account_threshold: int = 3,
        failed_rebill_threshold: int = 3,
    ) -> None:
        self.window_days = float(window_days)
        self.card_account_threshold = int(card_account_threshold)
        self.failed_rebill_threshold = int(failed_rebill_threshold)

    def analyze(
        self,
        event: SubscriptionEvent,
        history: list[SubscriptionEvent],
        *,
        reference_time: datetime | None = None,
    ) -> list[SubscriptionRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(days=self.window_days)
        recent = [ev for ev in history if _parse_iso(ev.timestamp) >= cutoff]
        signals: list[SubscriptionRiskSignal] = []

        if event.card_fingerprint:
            accounts = {event.account_id}
            accounts.update(
                ev.account_id for ev in recent if ev.card_fingerprint == event.card_fingerprint
            )
            if len(accounts) >= self.card_account_threshold:
                severity = _clamp(
                    0.6 + 0.1 * (len(accounts) - self.card_account_threshold),
                    0.6,
                    0.92,
                )
                signals.append(
                    SubscriptionRiskSignal(
                        signal_type=SubscriptionSignalType.CARD_FINGERPRINT_CYCLING,
                        severity=severity,
                        detail=(
                            f"Card fingerprint cycled across {len(accounts)} accounts "
                            f"within {int(self.window_days)}d"
                        ),
                        evidence={"accounts_count": len(accounts)},
                    )
                )

        if event.rebill_failed:
            prior_failures = sum(
                1
                for ev in recent
                if ev.account_id == event.account_id and ev.rebill_failed
            )
            total_failures = prior_failures + 1
            if total_failures >= self.failed_rebill_threshold:
                severity = _clamp(
                    0.5 + 0.1 * (total_failures - self.failed_rebill_threshold),
                    0.5,
                    0.85,
                )
                signals.append(
                    SubscriptionRiskSignal(
                        signal_type=SubscriptionSignalType.FAILED_REBILL_VELOCITY,
                        severity=severity,
                        detail=(
                            f"Account {event.account_id} hit {total_failures} failed "
                            f"re-bill attempts within {int(self.window_days)}d"
                        ),
                        evidence={"failed_rebill_count": total_failures},
                    )
                )
        return signals


class ChurnAndPriorAbuseAnalyzer:
    """Detects rapid cancel-and-resubscribe churning and prior confirmed abuse markers."""

    def __init__(
        self,
        *,
        window_days: float = 14.0,
        churn_cancel_threshold: int = 2,
    ) -> None:
        self.window_days = float(window_days)
        self.churn_cancel_threshold = int(churn_cancel_threshold)

    def analyze(
        self,
        event: SubscriptionEvent,
        history: list[SubscriptionEvent],
        *,
        abuse_identifiers: set[str] | None = None,
        reference_time: datetime | None = None,
    ) -> list[SubscriptionRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(days=self.window_days)
        recent = [ev for ev in history if _parse_iso(ev.timestamp) >= cutoff]
        markers = abuse_identifiers or set()
        signals: list[SubscriptionRiskSignal] = []

        action = SubscriptionActionType(event.action_type)
        if action in {
            SubscriptionActionType.TRIAL_SIGNUP,
            SubscriptionActionType.PAID_SIGNUP,
            SubscriptionActionType.REACTIVATE,
        }:
            cancels = sum(
                1
                for ev in recent
                if ev.account_id == event.account_id
                and SubscriptionActionType(ev.action_type) is SubscriptionActionType.CANCEL
            )
            if cancels >= self.churn_cancel_threshold:
                severity = _clamp(
                    0.55 + 0.1 * (cancels - self.churn_cancel_threshold),
                    0.55,
                    0.88,
                )
                signals.append(
                    SubscriptionRiskSignal(
                        signal_type=SubscriptionSignalType.RAPID_CHURN_RESUBSCRIBE,
                        severity=severity,
                        detail=(
                            f"Account {event.account_id} resubscribed after {cancels} "
                            f"cancellations within {int(self.window_days)}d"
                        ),
                        evidence={"recent_cancellations": cancels},
                    )
                )

        if (
            event.prior_abuse_flag
            or event.account_id in markers
            or (event.card_fingerprint and event.card_fingerprint in markers)
            or (event.device_id and event.device_id in markers)
        ):
            signals.append(
                SubscriptionRiskSignal(
                    signal_type=SubscriptionSignalType.PRIOR_SUBSCRIPTION_ABUSE,
                    severity=0.95,
                    detail="Entity matches a confirmed prior subscription abuse marker",
                    evidence={
                        "prior_abuse_flag": event.prior_abuse_flag,
                        "account_marked": event.account_id in markers,
                    },
                )
            )
        return signals
