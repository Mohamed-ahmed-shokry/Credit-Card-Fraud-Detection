"""Promo, Referral & Loyalty Points Abuse Defense Engine.

Detects multi-account coupon farming, self-referral rings, loyalty point
liquidation bursts, voucher velocity spikes, and new-account bonus harvesting,
applies reversible loyalty wallet freezes, and escalates high-risk abuse to
CaseManager and EventBus.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType, FraudDomainEvent


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(ts: str) -> datetime:
    parsed = datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


class PromoEventType(StrEnum):
    """Types of promotional, referral, or loyalty point events."""

    COUPON_REDEMPTION = "coupon_redemption"
    REFERRAL_CLAIM = "referral_claim"
    LOYALTY_BURN = "loyalty_burn"
    SIGNUP_BONUS = "signup_bonus"


class PromoAbuseSignalType(StrEnum):
    """Distinct promo, referral, and loyalty points abuse signals."""

    MULTI_ACCOUNT_COUPON_FARMING = "multi_account_coupon_farming"
    SELF_REFERRAL_RING = "self_referral_ring"
    LOYALTY_POINT_LIQUIDATION_BURST = "loyalty_point_liquidation_burst"
    VOUCHER_VELOCITY_SPIKE = "voucher_velocity_spike"
    NEW_ACCOUNT_BONUS_HARVESTING = "new_account_bonus_harvesting"


class PromoRiskLevel(StrEnum):
    """Calibrated risk tier for a promotional or loyalty activity evaluation."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class PromoDefenseAction(StrEnum):
    """Graduated promo and loyalty wallet mitigation actions."""

    ALLOW = "allow"
    REQUIRE_IDENTITY_VERIFICATION = "require_identity_verification"
    REVOKE_PROMO_CREDIT = "revoke_promo_credit"
    FREEZE_LOYALTY_WALLET = "freeze_loyalty_wallet"
    BLOCK_AND_ESCALATE = "block_and_escalate"


class WalletFreezeStatus(StrEnum):
    """Lifecycle states of a reversible loyalty wallet freeze."""

    ACTIVE = "active"
    RELEASED = "released"
    CONFIRMED_ABUSE_FORFEITED = "confirmed_abuse_forfeited"


@dataclass(slots=True)
class PromoActivityEvent:
    """Inbound promotional, referral, or loyalty burn event for abuse scoring."""

    account_id: str
    event_type: PromoEventType | str
    promo_value: float
    promo_code: str = ""
    referrer_account_id: str | None = None
    device_id: str = ""
    ip_address: str = ""
    payment_instrument_hash: str | None = None
    email_domain: str = ""
    account_age_hours: float = 720.0
    loyalty_balance_before: float | None = None
    tenant_id: str = "default"
    event_id: str = field(default_factory=lambda: f"prm_{uuid4().hex[:12]}")
    occurred_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.account_id = self.account_id.strip()
        if not self.account_id:
            raise ValueError("account_id must not be empty")
        if not isinstance(self.event_type, PromoEventType):
            self.event_type = PromoEventType(str(self.event_type).lower())
        self.promo_value = float(self.promo_value)
        if self.promo_value <= 0.0:
            raise ValueError("promo_value must be greater than zero")
        self.promo_code = self.promo_code.strip().upper()
        if self.referrer_account_id is not None:
            self.referrer_account_id = self.referrer_account_id.strip() or None
        self.device_id = self.device_id.strip()
        self.ip_address = self.ip_address.strip()
        if self.payment_instrument_hash is not None:
            self.payment_instrument_hash = self.payment_instrument_hash.strip() or None
        self.email_domain = self.email_domain.strip().lower()
        self.account_age_hours = max(0.0, float(self.account_age_hours))
        if self.loyalty_balance_before is not None:
            self.loyalty_balance_before = max(0.0, float(self.loyalty_balance_before))
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "account_id": self.account_id,
            "event_type": PromoEventType(self.event_type).value,
            "promo_value": self.promo_value,
            "promo_code": self.promo_code,
            "referrer_account_id": self.referrer_account_id,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "payment_instrument_hash": self.payment_instrument_hash,
            "email_domain": self.email_domain,
            "account_age_hours": self.account_age_hours,
            "loyalty_balance_before": self.loyalty_balance_before,
            "tenant_id": self.tenant_id,
            "occurred_at": self.occurred_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PromoActivityEvent:
        return cls(
            event_id=str(payload.get("event_id", f"prm_{uuid4().hex[:12]}")),
            account_id=str(payload["account_id"]),
            event_type=PromoEventType(str(payload["event_type"]).lower()),
            promo_value=float(payload["promo_value"]),
            promo_code=str(payload.get("promo_code", "")),
            referrer_account_id=(
                str(payload["referrer_account_id"])
                if payload.get("referrer_account_id") is not None
                else None
            ),
            device_id=str(payload.get("device_id", "")),
            ip_address=str(payload.get("ip_address", "")),
            payment_instrument_hash=(
                str(payload["payment_instrument_hash"])
                if payload.get("payment_instrument_hash") is not None
                else None
            ),
            email_domain=str(payload.get("email_domain", "")),
            account_age_hours=float(payload.get("account_age_hours", 720.0)),
            loyalty_balance_before=(
                float(payload["loyalty_balance_before"])
                if payload.get("loyalty_balance_before") is not None
                else None
            ),
            tenant_id=str(payload.get("tenant_id", "default")),
            occurred_at=str(payload.get("occurred_at", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class PromoAbuseSignal:
    """Individual promo, referral, or loyalty abuse risk signal."""

    signal_type: PromoAbuseSignalType | str
    severity: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal_type, PromoAbuseSignalType):
            self.signal_type = PromoAbuseSignalType(str(self.signal_type).lower())
        self.severity = round(_clamp(self.severity), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_type": PromoAbuseSignalType(self.signal_type).value,
            "severity": self.severity,
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PromoAbuseSignal:
        return cls(
            signal_type=PromoAbuseSignalType(str(payload["signal_type"]).lower()),
            severity=float(payload.get("severity", 0.0)),
            detail=str(payload.get("detail", "")),
            evidence=dict(payload.get("evidence", {})),
        )


@dataclass(slots=True)
class LoyaltyWalletFreeze:
    """Reversible freeze placed on a suspected abusive loyalty/promo wallet."""

    account_id: str
    event_id: str
    frozen_value: float
    reason: str
    tenant_id: str = "default"
    freeze_id: str = field(default_factory=lambda: f"lwf_{uuid4().hex[:12]}")
    status: WalletFreezeStatus | str = WalletFreezeStatus.ACTIVE
    created_at: str = field(default_factory=_utc_now_iso)
    resolved_at: str | None = None
    resolution_note: str = ""

    def __post_init__(self) -> None:
        self.account_id = self.account_id.strip()
        if not self.account_id:
            raise ValueError("account_id must not be empty")
        self.frozen_value = max(0.0, float(self.frozen_value))
        if not isinstance(self.status, WalletFreezeStatus):
            self.status = WalletFreezeStatus(str(self.status).lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "freeze_id": self.freeze_id,
            "account_id": self.account_id,
            "event_id": self.event_id,
            "frozen_value": self.frozen_value,
            "reason": self.reason,
            "tenant_id": self.tenant_id,
            "status": WalletFreezeStatus(self.status).value,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "resolution_note": self.resolution_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LoyaltyWalletFreeze:
        return cls(
            freeze_id=str(payload.get("freeze_id", f"lwf_{uuid4().hex[:12]}")),
            account_id=str(payload["account_id"]),
            event_id=str(payload["event_id"]),
            frozen_value=float(payload.get("frozen_value", 0.0)),
            reason=str(payload.get("reason", "")),
            tenant_id=str(payload.get("tenant_id", "default")),
            status=WalletFreezeStatus(str(payload.get("status", "active")).lower()),
            created_at=str(payload.get("created_at", _utc_now_iso())),
            resolved_at=(
                str(payload["resolved_at"]) if payload.get("resolved_at") is not None else None
            ),
            resolution_note=str(payload.get("resolution_note", "")),
        )


@dataclass(slots=True)
class PromoAbuseAssessment:
    """Calibrated promo/loyalty abuse risk assessment and defense action."""

    event_id: str
    account_id: str
    event_type: PromoEventType | str
    promo_value: float
    risk_score: float
    risk_level: PromoRiskLevel | str
    action: PromoDefenseAction | str
    tenant_id: str = "default"
    assessment_id: str = field(default_factory=lambda: f"paa_{uuid4().hex[:12]}")
    signals: list[PromoAbuseSignal] = field(default_factory=list)
    freeze_id: str | None = None
    case_id: str | None = None
    assessed_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, PromoEventType):
            self.event_type = PromoEventType(str(self.event_type).lower())
        self.risk_score = round(_clamp(self.risk_score), 4)
        if not isinstance(self.risk_level, PromoRiskLevel):
            self.risk_level = PromoRiskLevel(str(self.risk_level).lower())
        if not isinstance(self.action, PromoDefenseAction):
            self.action = PromoDefenseAction(str(self.action).lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "event_id": self.event_id,
            "account_id": self.account_id,
            "event_type": PromoEventType(self.event_type).value,
            "promo_value": self.promo_value,
            "risk_score": self.risk_score,
            "risk_level": PromoRiskLevel(self.risk_level).value,
            "action": PromoDefenseAction(self.action).value,
            "tenant_id": self.tenant_id,
            "signals": [sig.to_dict() for sig in self.signals],
            "freeze_id": self.freeze_id,
            "case_id": self.case_id,
            "assessed_at": self.assessed_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PromoAbuseAssessment:
        return cls(
            assessment_id=str(payload.get("assessment_id", f"paa_{uuid4().hex[:12]}")),
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            event_type=PromoEventType(str(payload["event_type"]).lower()),
            promo_value=float(payload["promo_value"]),
            risk_score=float(payload["risk_score"]),
            risk_level=PromoRiskLevel(str(payload["risk_level"]).lower()),
            action=PromoDefenseAction(str(payload["action"]).lower()),
            tenant_id=str(payload.get("tenant_id", "default")),
            signals=[PromoAbuseSignal.from_dict(item) for item in payload.get("signals", [])],
            freeze_id=str(payload["freeze_id"]) if payload.get("freeze_id") is not None else None,
            case_id=str(payload["case_id"]) if payload.get("case_id") is not None else None,
            assessed_at=str(payload.get("assessed_at", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


def _events_in_window(
    event: PromoActivityEvent,
    recent_events: list[PromoActivityEvent],
    window_seconds: int,
) -> list[PromoActivityEvent]:
    now_dt = _parse_iso(event.occurred_at)
    matched: list[PromoActivityEvent] = []
    for prev in recent_events:
        if prev.event_id == event.event_id:
            continue
        delta = (now_dt - _parse_iso(prev.occurred_at)).total_seconds()
        if 0.0 <= delta <= window_seconds:
            matched.append(prev)
    return matched


class CouponFarmingAnalyzer:
    """Detects multi-account coupon farming and high-velocity voucher redemptions."""

    def __init__(
        self,
        *,
        window_seconds: int = 3600,
        multi_account_threshold: int = 2,
        velocity_threshold: int = 4,
    ) -> None:
        self.window_seconds = max(60, int(window_seconds))
        self.multi_account_threshold = max(2, int(multi_account_threshold))
        self.velocity_threshold = max(2, int(velocity_threshold))

    def analyze(
        self,
        event: PromoActivityEvent,
        recent_events: list[PromoActivityEvent],
    ) -> list[PromoAbuseSignal]:
        window = _events_in_window(event, recent_events, self.window_seconds)
        all_events = [*window, event]
        signals: list[PromoAbuseSignal] = []

        if event.promo_code and (event.device_id or event.ip_address):
            shared_accounts = {
                e.account_id
                for e in all_events
                if e.promo_code == event.promo_code
                and (
                    (bool(event.device_id) and e.device_id == event.device_id)
                    or (bool(event.ip_address) and e.ip_address == event.ip_address)
                )
            }
            if len(shared_accounts) >= self.multi_account_threshold:
                severity = 0.88 if len(shared_accounts) >= self.multi_account_threshold + 1 else 0.7
                signals.append(
                    PromoAbuseSignal(
                        signal_type=PromoAbuseSignalType.MULTI_ACCOUNT_COUPON_FARMING,
                        severity=severity,
                        detail=(
                            f"Promo '{event.promo_code}' redeemed across "
                            f"{len(shared_accounts)} accounts on shared device/IP."
                        ),
                        evidence={
                            "promo_code": event.promo_code,
                            "distinct_accounts": len(shared_accounts),
                        },
                    )
                )

        same_actor = [
            e
            for e in all_events
            if e.account_id == event.account_id
            or (bool(event.device_id) and e.device_id == event.device_id)
        ]
        if len(same_actor) >= self.velocity_threshold:
            severity = 0.82 if len(same_actor) >= self.velocity_threshold * 2 else 0.6
            signals.append(
                PromoAbuseSignal(
                    signal_type=PromoAbuseSignalType.VOUCHER_VELOCITY_SPIKE,
                    severity=severity,
                    detail=f"Detected {len(same_actor)} promo/voucher redemptions in window.",
                    evidence={"redemption_count": len(same_actor)},
                )
            )

        return signals


_DISPOSABLE_EMAIL_DOMAINS = frozenset(
    {"mailinator.com", "guerrillamail.com", "tempmail.com", "10minutemail.com", "yopmail.com"}
)


class ReferralRingAnalyzer:
    """Detects self-referral rings and new-account signup bonus harvesting."""

    def __init__(
        self,
        *,
        new_account_hours_threshold: float = 24.0,
        high_bonus_value_threshold: float = 20.0,
    ) -> None:
        self.new_account_hours_threshold = max(1.0, float(new_account_hours_threshold))
        self.high_bonus_value_threshold = max(1.0, float(high_bonus_value_threshold))

    def analyze(
        self,
        event: PromoActivityEvent,
        recent_events: list[PromoActivityEvent],
    ) -> list[PromoAbuseSignal]:
        signals: list[PromoAbuseSignal] = []

        if event.event_type is PromoEventType.REFERRAL_CLAIM and event.referrer_account_id:
            referrer = event.referrer_account_id
            direct_self = referrer == event.account_id
            reciprocal = any(
                e.account_id == referrer and e.referrer_account_id == event.account_id
                for e in recent_events
            )
            shared_infra = any(
                e.account_id == referrer
                and (
                    (bool(event.device_id) and e.device_id == event.device_id)
                    or (bool(event.ip_address) and e.ip_address == event.ip_address)
                    or (
                        event.payment_instrument_hash is not None
                        and e.payment_instrument_hash == event.payment_instrument_hash
                    )
                )
                for e in recent_events
            )
            if direct_self or reciprocal or shared_infra:
                severity = 0.92 if (direct_self or reciprocal) else 0.80
                signals.append(
                    PromoAbuseSignal(
                        signal_type=PromoAbuseSignalType.SELF_REFERRAL_RING,
                        severity=severity,
                        detail="Self-referral, reciprocal ring, or shared-infrastructure claim.",
                        evidence={
                            "referrer_account_id": referrer,
                            "direct_self": direct_self,
                            "reciprocal": reciprocal,
                            "shared_infra": shared_infra,
                        },
                    )
                )

        if (
            event.event_type in {PromoEventType.SIGNUP_BONUS, PromoEventType.REFERRAL_CLAIM}
            and event.account_age_hours <= self.new_account_hours_threshold
            and event.promo_value >= self.high_bonus_value_threshold
        ):
            disposable = event.email_domain in _DISPOSABLE_EMAIL_DOMAINS
            shared_device_prior = bool(event.device_id) and any(
                e.account_id != event.account_id and e.device_id == event.device_id
                for e in recent_events
            )
            if disposable or shared_device_prior:
                severity = 0.85 if (disposable and shared_device_prior) else 0.65
                signals.append(
                    PromoAbuseSignal(
                        signal_type=PromoAbuseSignalType.NEW_ACCOUNT_BONUS_HARVESTING,
                        severity=severity,
                        detail="New account harvesting bonus via disposable/shared infra.",
                        evidence={
                            "account_age_hours": event.account_age_hours,
                            "disposable_email": disposable,
                            "shared_device": shared_device_prior,
                        },
                    )
                )

        return signals


class LoyaltyLiquidationAnalyzer:
    """Detects sudden loyalty point liquidation bursts and high balance-drain burns."""

    def __init__(
        self,
        *,
        window_seconds: int = 1800,
        burn_burst_threshold: int = 3,
        balance_drain_ratio: float = 0.75,
        min_liquidation_value: float = 50.0,
    ) -> None:
        self.window_seconds = max(60, int(window_seconds))
        self.burn_burst_threshold = max(2, int(burn_burst_threshold))
        self.balance_drain_ratio = _clamp(balance_drain_ratio, 0.1, 1.0)
        self.min_liquidation_value = max(1.0, float(min_liquidation_value))

    def analyze(
        self,
        event: PromoActivityEvent,
        recent_events: list[PromoActivityEvent],
    ) -> list[PromoAbuseSignal]:
        if event.event_type is not PromoEventType.LOYALTY_BURN:
            return []

        window = _events_in_window(event, recent_events, self.window_seconds)
        account_burns = [
            e
            for e in [*window, event]
            if e.account_id == event.account_id and e.event_type is PromoEventType.LOYALTY_BURN
        ]
        burst = len(account_burns) >= self.burn_burst_threshold

        drained = False
        drain_ratio = 0.0
        if event.loyalty_balance_before is not None and event.loyalty_balance_before > 0:
            cumulative = sum(e.promo_value for e in account_burns)
            drain_ratio = cumulative / event.loyalty_balance_before
            if drain_ratio >= self.balance_drain_ratio and cumulative >= self.min_liquidation_value:
                drained = True

        if not burst and not drained:
            return []

        severity = 0.90 if (burst and drained) else (0.78 if drained else 0.68)
        return [
            PromoAbuseSignal(
                signal_type=PromoAbuseSignalType.LOYALTY_POINT_LIQUIDATION_BURST,
                severity=severity,
                detail="Rapid loyalty point liquidation or high balance-drain burn detected.",
                evidence={
                    "burn_count": len(account_burns),
                    "burst": burst,
                    "drained": drained,
                    "drain_ratio": round(drain_ratio, 4),
                },
            )
        ]


class PromoAbuseStore:
    """Thread-safe ledger of promo events, abuse assessments, and loyalty wallet freezes."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self.max_records = max(1, int(max_records))
        self._lock = threading.RLock()
        self._events: list[PromoActivityEvent] = []
        self._assessments: dict[str, PromoAbuseAssessment] = {}
        self._assessment_order: list[str] = []
        self._freezes: dict[str, LoyaltyWalletFreeze] = {}
        self._freeze_order: list[str] = []

    def record_event(self, event: PromoActivityEvent) -> None:
        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_records:
                self._events = self._events[-self.max_records :]

    def recent_events(self, *, tenant_id: str | None = None) -> list[PromoActivityEvent]:
        with self._lock:
            return [
                item for item in self._events if tenant_id is None or item.tenant_id == tenant_id
            ]

    def record_assessment(self, assessment: PromoAbuseAssessment) -> None:
        with self._lock:
            if assessment.assessment_id not in self._assessments:
                self._assessment_order.append(assessment.assessment_id)
            self._assessments[assessment.assessment_id] = assessment
            while len(self._assessment_order) > self.max_records:
                evicted = self._assessment_order.pop(0)
                self._assessments.pop(evicted, None)

    def get_assessment(self, assessment_id: str) -> PromoAbuseAssessment | None:
        with self._lock:
            return self._assessments.get(assessment_id)

    def list_assessments(
        self,
        *,
        tenant_id: str | None = None,
        account_id: str | None = None,
        event_type: PromoEventType | str | None = None,
        risk_level: PromoRiskLevel | str | None = None,
        limit: int = 100,
    ) -> list[PromoAbuseAssessment]:
        et_filter = PromoEventType(str(event_type).lower()) if event_type is not None else None
        lvl_filter = PromoRiskLevel(str(risk_level).lower()) if risk_level is not None else None
        with self._lock:
            items = [self._assessments[aid] for aid in reversed(self._assessment_order)]
        filtered = [
            item
            for item in items
            if (tenant_id is None or item.tenant_id == tenant_id)
            and (account_id is None or item.account_id == account_id)
            and (et_filter is None or item.event_type == et_filter)
            and (lvl_filter is None or item.risk_level == lvl_filter)
        ]
        return filtered[: max(1, int(limit))]

    def record_freeze(self, freeze: LoyaltyWalletFreeze) -> None:
        with self._lock:
            if freeze.freeze_id not in self._freezes:
                self._freeze_order.append(freeze.freeze_id)
            self._freezes[freeze.freeze_id] = freeze
            while len(self._freeze_order) > self.max_records:
                evicted = self._freeze_order.pop(0)
                self._freezes.pop(evicted, None)

    def get_freeze(self, freeze_id: str) -> LoyaltyWalletFreeze | None:
        with self._lock:
            return self._freezes.get(freeze_id)

    def find_active_freeze(
        self,
        *,
        account_id: str,
        tenant_id: str,
    ) -> LoyaltyWalletFreeze | None:
        with self._lock:
            for fid in reversed(self._freeze_order):
                frz = self._freezes[fid]
                if (
                    frz.status == WalletFreezeStatus.ACTIVE
                    and frz.account_id == account_id
                    and frz.tenant_id == tenant_id
                ):
                    return frz
        return None

    def list_freezes(
        self,
        *,
        tenant_id: str | None = None,
        account_id: str | None = None,
        status: WalletFreezeStatus | str | None = None,
        limit: int = 100,
    ) -> list[LoyaltyWalletFreeze]:
        status_filter = WalletFreezeStatus(str(status).lower()) if status is not None else None
        with self._lock:
            items = [self._freezes[fid] for fid in reversed(self._freeze_order)]
        filtered = [
            item
            for item in items
            if (tenant_id is None or item.tenant_id == tenant_id)
            and (account_id is None or item.account_id == account_id)
            and (status_filter is None or item.status == status_filter)
        ]
        return filtered[: max(1, int(limit))]

    def summary(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            assessments = [
                self._assessments[aid]
                for aid in self._assessment_order
                if tenant_id is None or self._assessments[aid].tenant_id == tenant_id
            ]
            freezes = [
                self._freezes[fid]
                for fid in self._freeze_order
                if tenant_id is None or self._freezes[fid].tenant_id == tenant_id
            ]
        by_level: dict[str, int] = {lvl.value: 0 for lvl in PromoRiskLevel}
        by_action: dict[str, int] = {act.value: 0 for act in PromoDefenseAction}
        protected_value = 0.0
        for item in assessments:
            by_level[PromoRiskLevel(item.risk_level).value] += 1
            by_action[PromoDefenseAction(item.action).value] += 1
            if item.action in {
                PromoDefenseAction.REVOKE_PROMO_CREDIT,
                PromoDefenseAction.FREEZE_LOYALTY_WALLET,
                PromoDefenseAction.BLOCK_AND_ESCALATE,
            }:
                protected_value += item.promo_value
        freezes_by_status: dict[str, int] = {st.value: 0 for st in WalletFreezeStatus}
        for frz in freezes:
            freezes_by_status[WalletFreezeStatus(frz.status).value] += 1
        return {
            "total_assessments": len(assessments),
            "by_risk_level": by_level,
            "by_action": by_action,
            "total_freezes": len(freezes),
            "freezes_by_status": freezes_by_status,
            "protected_promo_value": round(protected_value, 2),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "max_records": self.max_records,
                "events": [e.to_dict() for e in self._events],
                "assessments": [self._assessments[aid].to_dict() for aid in self._assessment_order],
                "freezes": [self._freezes[fid].to_dict() for fid in self._freeze_order],
            }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> PromoAbuseStore:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(max_records=int(data.get("max_records", 5000)))
        for item in data.get("events", []):
            store.record_event(PromoActivityEvent.from_dict(item))
        for item in data.get("assessments", []):
            store.record_assessment(PromoAbuseAssessment.from_dict(item))
        for item in data.get("freezes", []):
            store.record_freeze(LoyaltyWalletFreeze.from_dict(item))
        return store


class PromoAbuseDefenseEngine:
    """Orchestrates promo/loyalty abuse detection, wallet freezes, cases, and EventBus events."""

    def __init__(
        self,
        *,
        store: PromoAbuseStore | None = None,
        coupon_analyzer: CouponFarmingAnalyzer | None = None,
        referral_analyzer: ReferralRingAnalyzer | None = None,
        loyalty_analyzer: LoyaltyLiquidationAnalyzer | None = None,
        case_manager: CaseManager | None = None,
        event_bus: EventBus | None = None,
        verify_threshold: float = 0.30,
        revoke_threshold: float = 0.55,
        freeze_threshold: float = 0.72,
        block_threshold: float = 0.85,
    ) -> None:
        self.store = store or PromoAbuseStore()
        self.coupon_analyzer = coupon_analyzer or CouponFarmingAnalyzer()
        self.referral_analyzer = referral_analyzer or ReferralRingAnalyzer()
        self.loyalty_analyzer = loyalty_analyzer or LoyaltyLiquidationAnalyzer()
        self.case_manager = case_manager
        self.event_bus = event_bus
        self.verify_threshold = _clamp(verify_threshold)
        self.revoke_threshold = _clamp(revoke_threshold)
        self.freeze_threshold = _clamp(freeze_threshold)
        self.block_threshold = _clamp(block_threshold)
        self._lock = threading.RLock()

    def _emit_event(
        self,
        event_type: EventType,
        *,
        tenant_id: str,
        payload: dict[str, Any],
    ) -> None:
        if self.event_bus is None:
            return
        self.event_bus.publish(
            FraudDomainEvent(
                event_type=event_type,
                tenant_id=tenant_id,
                payload=payload,
            )
        )

    def _score_signals(self, signals: list[PromoAbuseSignal]) -> float:
        if not signals:
            return 0.0
        residual = 1.0
        for sig in signals:
            residual *= 1.0 - _clamp(sig.severity)
        return round(_clamp(1.0 - residual), 4)

    def _route_score(self, score: float) -> tuple[PromoRiskLevel, PromoDefenseAction]:
        if score >= self.block_threshold:
            return PromoRiskLevel.CRITICAL, PromoDefenseAction.BLOCK_AND_ESCALATE
        if score >= self.freeze_threshold:
            return PromoRiskLevel.HIGH, PromoDefenseAction.FREEZE_LOYALTY_WALLET
        if score >= self.revoke_threshold:
            return PromoRiskLevel.HIGH, PromoDefenseAction.REVOKE_PROMO_CREDIT
        if score >= self.verify_threshold:
            return PromoRiskLevel.MEDIUM, PromoDefenseAction.REQUIRE_IDENTITY_VERIFICATION
        return PromoRiskLevel.LOW, PromoDefenseAction.ALLOW

    def _escalate_case(
        self,
        *,
        event: PromoActivityEvent,
        score: float,
        signals: list[PromoAbuseSignal],
    ) -> str | None:
        if self.case_manager is None:
            return None
        created = self.case_manager.create_case(
            transaction_id=f"promo_abuse:{event.event_id}",
            fraud_score=score,
            tenant_id=event.tenant_id,
            metadata={
                "source": "promo_abuse_defense_engine",
                "account_id": event.account_id,
                "event_type": PromoEventType(event.event_type).value,
                "promo_value": event.promo_value,
                "signals": [PromoAbuseSignalType(s.signal_type).value for s in signals],
            },
        )
        return created.case_id

    def evaluate_activity(self, event: PromoActivityEvent) -> PromoAbuseAssessment:
        """Evaluate an inbound promo, referral, or loyalty burn event for abuse."""
        with self._lock:
            existing_freeze = self.store.find_active_freeze(
                account_id=event.account_id,
                tenant_id=event.tenant_id,
            )
            recent = self.store.recent_events(tenant_id=event.tenant_id)
            signals = [
                *self.coupon_analyzer.analyze(event, recent),
                *self.referral_analyzer.analyze(event, recent),
                *self.loyalty_analyzer.analyze(event, recent),
            ]
            score = self._score_signals(signals)
            if existing_freeze is not None:
                score = max(score, 0.90)
            risk_level, action = self._route_score(score)

            freeze_id: str | None = (
                existing_freeze.freeze_id if existing_freeze is not None else None
            )
            newly_frozen: LoyaltyWalletFreeze | None = None
            if existing_freeze is None and action in {
                PromoDefenseAction.FREEZE_LOYALTY_WALLET,
                PromoDefenseAction.BLOCK_AND_ESCALATE,
            }:
                freeze = LoyaltyWalletFreeze(
                    account_id=event.account_id,
                    event_id=event.event_id,
                    frozen_value=event.promo_value,
                    reason=f"Auto-frozen loyalty wallet ({action.value}, score={score:.2f})",
                    tenant_id=event.tenant_id,
                )
                self.store.record_freeze(freeze)
                freeze_id = freeze.freeze_id
                newly_frozen = freeze

            case_id: str | None = None
            if risk_level in {PromoRiskLevel.HIGH, PromoRiskLevel.CRITICAL}:
                case_id = self._escalate_case(event=event, score=score, signals=signals)

            assessment = PromoAbuseAssessment(
                event_id=event.event_id,
                account_id=event.account_id,
                event_type=event.event_type,
                promo_value=event.promo_value,
                risk_score=score,
                risk_level=risk_level,
                action=action,
                tenant_id=event.tenant_id,
                signals=signals,
                freeze_id=freeze_id,
                case_id=case_id,
                metadata=dict(event.metadata),
            )
            self.store.record_event(event)
            self.store.record_assessment(assessment)

        self._emit_event(
            EventType.PROMO_ABUSE_EVALUATED,
            tenant_id=event.tenant_id,
            payload=assessment.to_dict(),
        )
        if risk_level in {PromoRiskLevel.HIGH, PromoRiskLevel.CRITICAL}:
            self._emit_event(
                EventType.PROMO_ABUSE_DETECTED,
                tenant_id=event.tenant_id,
                payload=assessment.to_dict(),
            )
        if newly_frozen is not None:
            self._emit_event(
                EventType.LOYALTY_WALLET_FROZEN,
                tenant_id=event.tenant_id,
                payload=newly_frozen.to_dict(),
            )
        return assessment

    def resolve_freeze(
        self,
        freeze_id: str,
        *,
        outcome: WalletFreezeStatus | str,
        note: str = "",
    ) -> LoyaltyWalletFreeze:
        """Resolve an active loyalty wallet freeze as RELEASED or CONFIRMED_ABUSE_FORFEITED."""
        resolved = (
            outcome
            if isinstance(outcome, WalletFreezeStatus)
            else WalletFreezeStatus(str(outcome).lower())
        )
        if resolved == WalletFreezeStatus.ACTIVE:
            raise ValueError(
                "Freeze resolution outcome must be 'released' or 'confirmed_abuse_forfeited'"
            )
        with self._lock:
            freeze = self.store.get_freeze(freeze_id)
            if freeze is None:
                raise KeyError(f"Loyalty wallet freeze '{freeze_id}' not found")
            if freeze.status != WalletFreezeStatus.ACTIVE:
                raise ValueError(f"Loyalty wallet freeze '{freeze_id}' is already {freeze.status}")
            freeze.status = resolved
            freeze.resolved_at = _utc_now_iso()
            freeze.resolution_note = note.strip()
            self.store.record_freeze(freeze)

        self._emit_event(
            EventType.LOYALTY_WALLET_RESOLVED,
            tenant_id=freeze.tenant_id,
            payload=freeze.to_dict(),
        )
        return freeze
