"""Gift Card, Stored-Value & Prepaid Cash-Out Fraud Defense Engine.

In-process, zero-dependency defense engine that detects bulk e-gift laundering,
reload-velocity stacking, balance-check enumeration/PIN brute-forcing, mismatched
purchaser/recipient draining, rapid redeem-after-purchase cash-out, and prior
confirmed gift-card fraud markers. Places reversible card freezes, escalates
high-risk cases to ``CaseManager``, and streams domain lifecycle events to ``EventBus``.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from fraud_detection.cases import CaseManager, CasePriority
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


class GiftCardType(StrEnum):
    """Supported gift-card and stored-value instrument types."""

    DIGITAL_EGIFT = "digital_egift"
    PHYSICAL_GIFT = "physical_gift"
    PREPAID_RELOADABLE = "prepaid_reloadable"
    STORE_CREDIT = "store_credit"


class GiftCardActionType(StrEnum):
    """Lifecycle operations monitored by the gift-card defense engine."""

    PURCHASE = "purchase"
    RELOAD = "reload"
    BALANCE_CHECK = "balance_check"
    REDEEM = "redeem"
    TRANSFER = "transfer"


class GiftCardSignalType(StrEnum):
    """Gift-card and stored-value fraud signal categories."""

    BULK_EGIFT_LAUNDERING = "bulk_egift_laundering"
    RELOAD_VELOCITY_STACKING = "reload_velocity_stacking"
    BALANCE_CHECK_ENUMERATION = "balance_check_enumeration"
    MISMATCHED_RECIPIENT_DRAIN = "mismatched_recipient_drain"
    RAPID_CASH_OUT_REDEMPTION = "rapid_cash_out_redemption"
    PRIOR_GIFT_CARD_FRAUD = "prior_gift_card_fraud"


class GiftCardRiskLevel(StrEnum):
    """Calibrated gift-card fraud risk severity tier."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class GiftCardDefenseAction(StrEnum):
    """Automated defense action for gift-card and stored-value operations."""

    ALLOW = "allow"
    REQUIRE_STEP_UP = "require_step_up"
    DELAY_DELIVERY = "delay_delivery"
    FREEZE_CARD = "freeze_card"
    BLOCK_AND_ESCALATE = "block_and_escalate"


class GiftCardFreezeStatus(StrEnum):
    """Lifecycle status of a reversible gift-card or stored-value freeze."""

    ACTIVE = "active"
    RELEASED = "released"
    CONFIRMED_FRAUD_REVOKED = "confirmed_fraud_revoked"


@dataclass(slots=True)
class GiftCardEvent:
    """Single gift-card or stored-value lifecycle event."""

    account_id: str
    card_id: str
    merchant_id: str
    amount: float
    action_type: GiftCardActionType | str = GiftCardActionType.PURCHASE
    card_type: GiftCardType | str = GiftCardType.DIGITAL_EGIFT
    quantity: int = 1
    purchaser_email: str = ""
    recipient_email: str = ""
    device_id: str = ""
    ip_address: str = ""
    pin_check_failed: bool = False
    account_age_hours: float = 720.0
    prior_fraud_flag: bool = False
    tenant_id: str = "default"
    event_id: str = field(default_factory=lambda: f"gc_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.account_id = self.account_id.strip()
        if not self.account_id:
            raise ValueError("account_id must not be empty")
        self.card_id = self.card_id.strip()
        if not self.card_id:
            raise ValueError("card_id must not be empty")
        self.merchant_id = self.merchant_id.strip()
        if not self.merchant_id:
            raise ValueError("merchant_id must not be empty")
        self.amount = float(self.amount)
        if self.amount < 0.0:
            raise ValueError("amount must be non-negative")
        if not isinstance(self.action_type, GiftCardActionType):
            self.action_type = GiftCardActionType(str(self.action_type).lower())
        if not isinstance(self.card_type, GiftCardType):
            self.card_type = GiftCardType(str(self.card_type).lower())
        self.quantity = max(1, int(self.quantity))
        self.purchaser_email = self.purchaser_email.strip().lower()
        self.recipient_email = self.recipient_email.strip().lower()
        self.device_id = self.device_id.strip()
        self.ip_address = self.ip_address.strip()
        self.account_age_hours = max(0.0, float(self.account_age_hours))
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "account_id": self.account_id,
            "card_id": self.card_id,
            "merchant_id": self.merchant_id,
            "amount": self.amount,
            "action_type": GiftCardActionType(self.action_type).value,
            "card_type": GiftCardType(self.card_type).value,
            "quantity": self.quantity,
            "purchaser_email": self.purchaser_email,
            "recipient_email": self.recipient_email,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "pin_check_failed": self.pin_check_failed,
            "account_age_hours": self.account_age_hours,
            "prior_fraud_flag": self.prior_fraud_flag,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GiftCardEvent:
        return cls(
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            card_id=str(payload["card_id"]),
            merchant_id=str(payload["merchant_id"]),
            amount=float(payload["amount"]),
            action_type=GiftCardActionType(str(payload.get("action_type", "purchase")).lower()),
            card_type=GiftCardType(str(payload.get("card_type", "digital_egift")).lower()),
            quantity=int(payload.get("quantity", 1)),
            purchaser_email=str(payload.get("purchaser_email", "")),
            recipient_email=str(payload.get("recipient_email", "")),
            device_id=str(payload.get("device_id", "")),
            ip_address=str(payload.get("ip_address", "")),
            pin_check_failed=bool(payload.get("pin_check_failed", False)),
            account_age_hours=float(payload.get("account_age_hours", 720.0)),
            prior_fraud_flag=bool(payload.get("prior_fraud_flag", False)),
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class GiftCardRiskSignal:
    """Single gift-card fraud indicator emitted by an analyzer."""

    signal_type: GiftCardSignalType | str
    severity: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal_type, GiftCardSignalType):
            self.signal_type = GiftCardSignalType(str(self.signal_type).lower())
        self.severity = _clamp(self.severity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_type": GiftCardSignalType(self.signal_type).value,
            "severity": round(self.severity, 4),
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GiftCardRiskSignal:
        return cls(
            signal_type=GiftCardSignalType(str(payload["signal_type"]).lower()),
            severity=float(payload["severity"]),
            detail=str(payload["detail"]),
            evidence=dict(payload.get("evidence", {})),
        )


@dataclass(slots=True)
class GiftCardFreezeRecord:
    """Reversible freeze placed on a gift card or stored-value account."""

    account_id: str
    card_id: str
    merchant_id: str
    event_id: str
    amount: float
    reason: str
    tenant_id: str = "default"
    status: GiftCardFreezeStatus | str = GiftCardFreezeStatus.ACTIVE
    freeze_id: str = field(default_factory=lambda: f"gcf_{uuid4().hex[:12]}")
    created_at: str = field(default_factory=_utc_now_iso)
    resolved_at: str | None = None
    resolution_note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, GiftCardFreezeStatus):
            self.status = GiftCardFreezeStatus(str(self.status).lower())
        self.amount = max(0.0, float(self.amount))

    def to_dict(self) -> dict[str, Any]:
        return {
            "freeze_id": self.freeze_id,
            "account_id": self.account_id,
            "card_id": self.card_id,
            "merchant_id": self.merchant_id,
            "event_id": self.event_id,
            "amount": self.amount,
            "reason": self.reason,
            "tenant_id": self.tenant_id,
            "status": GiftCardFreezeStatus(self.status).value,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "resolution_note": self.resolution_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GiftCardFreezeRecord:
        return cls(
            freeze_id=str(payload["freeze_id"]),
            account_id=str(payload["account_id"]),
            card_id=str(payload["card_id"]),
            merchant_id=str(payload["merchant_id"]),
            event_id=str(payload["event_id"]),
            amount=float(payload.get("amount", 0.0)),
            reason=str(payload.get("reason", "")),
            tenant_id=str(payload.get("tenant_id", "default")),
            status=GiftCardFreezeStatus(str(payload.get("status", "active")).lower()),
            created_at=str(payload.get("created_at", _utc_now_iso())),
            resolved_at=str(payload["resolved_at"])
            if payload.get("resolved_at") is not None
            else None,
            resolution_note=str(payload.get("resolution_note", "")),
        )


@dataclass(slots=True)
class GiftCardAssessment:
    """Calibrated defense assessment for a gift-card lifecycle event."""

    event_id: str
    account_id: str
    card_id: str
    merchant_id: str
    action_type: GiftCardActionType | str
    card_type: GiftCardType | str
    amount: float
    risk_score: float
    risk_level: GiftCardRiskLevel | str
    defense_action: GiftCardDefenseAction | str
    signals: list[GiftCardRiskSignal] = field(default_factory=list)
    freeze_id: str | None = None
    case_id: str | None = None
    tenant_id: str = "default"
    assessment_id: str = field(default_factory=lambda: f"gca_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.action_type, GiftCardActionType):
            self.action_type = GiftCardActionType(str(self.action_type).lower())
        if not isinstance(self.card_type, GiftCardType):
            self.card_type = GiftCardType(str(self.card_type).lower())
        if not isinstance(self.risk_level, GiftCardRiskLevel):
            self.risk_level = GiftCardRiskLevel(str(self.risk_level).lower())
        if not isinstance(self.defense_action, GiftCardDefenseAction):
            self.defense_action = GiftCardDefenseAction(str(self.defense_action).lower())
        self.risk_score = _clamp(self.risk_score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "event_id": self.event_id,
            "account_id": self.account_id,
            "card_id": self.card_id,
            "merchant_id": self.merchant_id,
            "action_type": GiftCardActionType(self.action_type).value,
            "card_type": GiftCardType(self.card_type).value,
            "amount": self.amount,
            "risk_score": round(self.risk_score, 4),
            "risk_level": GiftCardRiskLevel(self.risk_level).value,
            "defense_action": GiftCardDefenseAction(self.defense_action).value,
            "signals": [s.to_dict() for s in self.signals],
            "freeze_id": self.freeze_id,
            "case_id": self.case_id,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GiftCardAssessment:
        return cls(
            assessment_id=str(payload["assessment_id"]),
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            card_id=str(payload["card_id"]),
            merchant_id=str(payload["merchant_id"]),
            action_type=GiftCardActionType(str(payload.get("action_type", "purchase")).lower()),
            card_type=GiftCardType(str(payload.get("card_type", "digital_egift")).lower()),
            amount=float(payload.get("amount", 0.0)),
            risk_score=float(payload.get("risk_score", 0.0)),
            risk_level=GiftCardRiskLevel(str(payload.get("risk_level", "low")).lower()),
            defense_action=GiftCardDefenseAction(
                str(payload.get("defense_action", "allow")).lower()
            ),
            signals=[GiftCardRiskSignal.from_dict(s) for s in payload.get("signals", [])],
            freeze_id=str(payload["freeze_id"]) if payload.get("freeze_id") is not None else None,
            case_id=str(payload["case_id"]) if payload.get("case_id") is not None else None,
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


class BulkPurchaseLaunderingAnalyzer:
    """Detects bulk e-gift laundering bursts and reload-velocity stacking."""

    def __init__(
        self,
        *,
        window_hours: float = 24.0,
        bulk_quantity_threshold: int = 5,
        bulk_amount_threshold: float = 1000.0,
        reload_count_threshold: int = 4,
        reload_amount_threshold: float = 750.0,
    ) -> None:
        self.window_hours = float(window_hours)
        self.bulk_quantity_threshold = int(bulk_quantity_threshold)
        self.bulk_amount_threshold = float(bulk_amount_threshold)
        self.reload_count_threshold = int(reload_count_threshold)
        self.reload_amount_threshold = float(reload_amount_threshold)

    def analyze(
        self,
        event: GiftCardEvent,
        history: list[GiftCardEvent],
        *,
        reference_time: datetime | None = None,
    ) -> list[GiftCardRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(hours=self.window_hours)
        recent = [
            item
            for item in history
            if item.tenant_id == event.tenant_id
            and item.account_id == event.account_id
            and _parse_iso(item.timestamp) >= cutoff
        ]
        signals: list[GiftCardRiskSignal] = []

        if event.action_type is GiftCardActionType.PURCHASE:
            purchases = [item for item in recent if item.action_type is GiftCardActionType.PURCHASE]
            total_qty = event.quantity + sum(item.quantity for item in purchases)
            total_amount = event.amount + sum(item.amount for item in purchases)
            if (
                total_qty >= self.bulk_quantity_threshold
                and total_amount >= self.bulk_amount_threshold
            ):
                severity = _clamp(0.55 + 0.05 * (total_qty - self.bulk_quantity_threshold))
                signals.append(
                    GiftCardRiskSignal(
                        signal_type=GiftCardSignalType.BULK_EGIFT_LAUNDERING,
                        severity=severity,
                        detail=(
                            f"Bulk gift-card purchase burst: {total_qty} cards "
                            f"totaling {total_amount:.2f} in {self.window_hours:.0f}h"
                        ),
                        evidence={
                            "total_quantity": total_qty,
                            "total_amount": round(total_amount, 2),
                            "window_hours": self.window_hours,
                        },
                    )
                )

        if event.action_type is GiftCardActionType.RELOAD:
            reloads = [item for item in recent if item.action_type is GiftCardActionType.RELOAD]
            reload_count = 1 + len(reloads)
            reload_amount = event.amount + sum(item.amount for item in reloads)
            if (
                reload_count >= self.reload_count_threshold
                or reload_amount >= self.reload_amount_threshold
            ):
                ratio = max(
                    reload_count / max(1, self.reload_count_threshold),
                    reload_amount / max(1.0, self.reload_amount_threshold),
                )
                severity = _clamp(0.5 + 0.15 * min(3.0, ratio))
                signals.append(
                    GiftCardRiskSignal(
                        signal_type=GiftCardSignalType.RELOAD_VELOCITY_STACKING,
                        severity=severity,
                        detail=(
                            f"Reload velocity stacking: {reload_count} reloads "
                            f"totaling {reload_amount:.2f} in {self.window_hours:.0f}h"
                        ),
                        evidence={
                            "reload_count": reload_count,
                            "reload_amount": round(reload_amount, 2),
                            "window_hours": self.window_hours,
                        },
                    )
                )

        return signals


class BalanceEnumerationAnalyzer:
    """Detects balance-check/PIN enumeration bursts and prior confirmed gift-card fraud."""

    def __init__(
        self,
        *,
        window_minutes: float = 30.0,
        balance_check_threshold: int = 6,
        failed_pin_threshold: int = 3,
    ) -> None:
        self.window_minutes = float(window_minutes)
        self.balance_check_threshold = int(balance_check_threshold)
        self.failed_pin_threshold = int(failed_pin_threshold)

    def analyze(
        self,
        event: GiftCardEvent,
        history: list[GiftCardEvent],
        *,
        fraud_identifiers: set[str] | None = None,
        reference_time: datetime | None = None,
    ) -> list[GiftCardRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(minutes=self.window_minutes)
        known_fraud = fraud_identifiers or set()
        signals: list[GiftCardRiskSignal] = []

        if (
            event.prior_fraud_flag
            or event.account_id in known_fraud
            or event.card_id in known_fraud
        ):
            signals.append(
                GiftCardRiskSignal(
                    signal_type=GiftCardSignalType.PRIOR_GIFT_CARD_FRAUD,
                    severity=0.92,
                    detail="Account or card matches prior confirmed gift-card fraud marker",
                    evidence={
                        "prior_fraud_flag": event.prior_fraud_flag,
                        "account_matched": event.account_id in known_fraud,
                        "card_matched": event.card_id in known_fraud,
                    },
                )
            )

        if event.action_type is GiftCardActionType.BALANCE_CHECK or event.pin_check_failed:
            recent_checks = [
                item
                for item in history
                if item.tenant_id == event.tenant_id
                and (
                    item.account_id == event.account_id
                    or (event.ip_address and item.ip_address == event.ip_address)
                    or (event.device_id and item.device_id == event.device_id)
                )
                and (item.action_type is GiftCardActionType.BALANCE_CHECK or item.pin_check_failed)
                and _parse_iso(item.timestamp) >= cutoff
            ]
            check_count = 1 + len(recent_checks)
            failed_pins = int(event.pin_check_failed) + sum(
                1 for item in recent_checks if item.pin_check_failed
            )
            if (
                check_count >= self.balance_check_threshold
                or failed_pins >= self.failed_pin_threshold
            ):
                distinct_cards = len({event.card_id, *(item.card_id for item in recent_checks)})
                severity = _clamp(0.58 + 0.06 * failed_pins + 0.04 * max(0, distinct_cards - 1))
                signals.append(
                    GiftCardRiskSignal(
                        signal_type=GiftCardSignalType.BALANCE_CHECK_ENUMERATION,
                        severity=severity,
                        detail=(
                            f"Balance/PIN enumeration burst: {check_count} checks, "
                            f"{failed_pins} failed PINs across {distinct_cards} cards"
                        ),
                        evidence={
                            "check_count": check_count,
                            "failed_pins": failed_pins,
                            "distinct_cards": distinct_cards,
                            "window_minutes": self.window_minutes,
                        },
                    )
                )

        return signals


class RapidCashOutAnalyzer:
    """Detects mismatched purchaser/recipient draining and rapid redeem-after-purchase cash-out."""

    def __init__(
        self,
        *,
        rapid_redeem_minutes: float = 45.0,
        high_value_amount: float = 250.0,
        new_account_hours: float = 72.0,
    ) -> None:
        self.rapid_redeem_minutes = float(rapid_redeem_minutes)
        self.high_value_amount = float(high_value_amount)
        self.new_account_hours = float(new_account_hours)

    @staticmethod
    def _email_domain(email: str) -> str:
        if "@" not in email:
            return ""
        return email.rsplit("@", 1)[1].lower()

    def analyze(
        self,
        event: GiftCardEvent,
        history: list[GiftCardEvent],
        *,
        reference_time: datetime | None = None,
    ) -> list[GiftCardRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        signals: list[GiftCardRiskSignal] = []

        if (
            event.action_type in {GiftCardActionType.PURCHASE, GiftCardActionType.TRANSFER}
            and event.purchaser_email
            and event.recipient_email
            and event.purchaser_email != event.recipient_email
            and event.amount >= self.high_value_amount
            and event.account_age_hours <= self.new_account_hours
        ):
            same_domain = self._email_domain(event.purchaser_email) == self._email_domain(
                event.recipient_email
            )
            severity = 0.56 if same_domain else 0.72
            signals.append(
                GiftCardRiskSignal(
                    signal_type=GiftCardSignalType.MISMATCHED_RECIPIENT_DRAIN,
                    severity=severity,
                    detail=(
                        f"High-value ({event.amount:.2f}) gift-card transfer to mismatched "
                        f"recipient on new account ({event.account_age_hours:.1f}h old)"
                    ),
                    evidence={
                        "amount": round(event.amount, 2),
                        "account_age_hours": round(event.account_age_hours, 2),
                        "same_email_domain": same_domain,
                    },
                )
            )

        if event.action_type is GiftCardActionType.REDEEM:
            cutoff = now - timedelta(minutes=self.rapid_redeem_minutes)
            prior_funding = [
                item
                for item in history
                if item.tenant_id == event.tenant_id
                and item.card_id == event.card_id
                and item.action_type in {GiftCardActionType.PURCHASE, GiftCardActionType.RELOAD}
                and _parse_iso(item.timestamp) >= cutoff
            ]
            if prior_funding and event.amount >= self.high_value_amount * 0.5:
                latest_funding = max(prior_funding, key=lambda item: _parse_iso(item.timestamp))
                elapsed_min = max(
                    0.0,
                    (now - _parse_iso(latest_funding.timestamp)).total_seconds() / 60.0,
                )
                severity = _clamp(0.76 if elapsed_min <= 10.0 else 0.6)
                signals.append(
                    GiftCardRiskSignal(
                        signal_type=GiftCardSignalType.RAPID_CASH_OUT_REDEMPTION,
                        severity=severity,
                        detail=(
                            f"Rapid redemption of {event.amount:.2f} occurred "
                            f"{elapsed_min:.1f}m after card funding"
                        ),
                        evidence={
                            "elapsed_minutes": round(elapsed_min, 2),
                            "redeem_amount": round(event.amount, 2),
                            "funding_event_id": latest_funding.event_id,
                        },
                    )
                )

        return signals


class GiftCardFraudStore:
    """Thread-safe bounded store for gift-card events, assessments, freezes, and fraud markers."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self.max_records = max(1, int(max_records))
        self._lock = threading.RLock()
        self._events: list[GiftCardEvent] = []
        self._assessments: dict[str, GiftCardAssessment] = {}
        self._assessment_order: list[str] = []
        self._freezes: dict[str, GiftCardFreezeRecord] = {}
        self._freeze_order: list[str] = []
        self._fraud_identifiers: set[str] = set()

    def record_event(self, event: GiftCardEvent) -> None:
        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_records:
                self._events = self._events[-self.max_records :]

    def recent_events(self, *, tenant_id: str | None = None) -> list[GiftCardEvent]:
        with self._lock:
            if tenant_id is None:
                return list(self._events)
            return [item for item in self._events if item.tenant_id == tenant_id]

    def record_assessment(self, assessment: GiftCardAssessment) -> None:
        with self._lock:
            aid = assessment.assessment_id
            if aid not in self._assessments:
                self._assessment_order.append(aid)
            self._assessments[aid] = assessment
            while len(self._assessment_order) > self.max_records:
                evicted = self._assessment_order.pop(0)
                self._assessments.pop(evicted, None)

    def list_assessments(
        self,
        *,
        tenant_id: str | None = None,
        account_id: str | None = None,
        risk_level: GiftCardRiskLevel | str | None = None,
        limit: int = 100,
    ) -> list[GiftCardAssessment]:
        target_level = GiftCardRiskLevel(str(risk_level).lower()) if risk_level else None
        with self._lock:
            items = [self._assessments[aid] for aid in reversed(self._assessment_order)]
            if tenant_id is not None:
                items = [item for item in items if item.tenant_id == tenant_id]
            if account_id is not None:
                items = [item for item in items if item.account_id == account_id]
            if target_level is not None:
                items = [
                    item for item in items if GiftCardRiskLevel(item.risk_level) is target_level
                ]
            return items[: max(0, int(limit))]

    def record_freeze(self, freeze: GiftCardFreezeRecord) -> None:
        with self._lock:
            fid = freeze.freeze_id
            if fid not in self._freezes:
                self._freeze_order.append(fid)
            self._freezes[fid] = freeze
            while len(self._freeze_order) > self.max_records:
                evicted = self._freeze_order.pop(0)
                self._freezes.pop(evicted, None)

    def get_freeze(self, freeze_id: str) -> GiftCardFreezeRecord | None:
        with self._lock:
            return self._freezes.get(freeze_id)

    def list_freezes(
        self,
        *,
        tenant_id: str | None = None,
        status: GiftCardFreezeStatus | str | None = None,
        limit: int = 100,
    ) -> list[GiftCardFreezeRecord]:
        target_status = GiftCardFreezeStatus(str(status).lower()) if status else None
        with self._lock:
            items = [self._freezes[fid] for fid in reversed(self._freeze_order)]
            if tenant_id is not None:
                items = [item for item in items if item.tenant_id == tenant_id]
            if target_status is not None:
                items = [
                    item for item in items if GiftCardFreezeStatus(item.status) is target_status
                ]
            return items[: max(0, int(limit))]

    def mark_fraud_identifier(self, identifier: str) -> None:
        cleaned = identifier.strip()
        if cleaned:
            with self._lock:
                self._fraud_identifiers.add(cleaned)

    def fraud_identifiers(self) -> set[str]:
        with self._lock:
            return set(self._fraud_identifiers)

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
            fraud_count = len(self._fraud_identifiers)
        by_level = {lvl.value: 0 for lvl in GiftCardRiskLevel}
        by_action = {act.value: 0 for act in GiftCardDefenseAction}
        protected = 0.0
        for item in assessments:
            by_level[GiftCardRiskLevel(item.risk_level).value] += 1
            act = GiftCardDefenseAction(item.defense_action)
            by_action[act.value] += 1
            if act in {
                GiftCardDefenseAction.FREEZE_CARD,
                GiftCardDefenseAction.BLOCK_AND_ESCALATE,
            }:
                protected += item.amount
        freezes_by_status = {st.value: 0 for st in GiftCardFreezeStatus}
        for freeze in freezes:
            freezes_by_status[GiftCardFreezeStatus(freeze.status).value] += 1
        return {
            "total_assessments": len(assessments),
            "total_freezes": len(freezes),
            "active_freezes": freezes_by_status[GiftCardFreezeStatus.ACTIVE.value],
            "fraud_markers_count": fraud_count,
            "protected_amount": round(protected, 2),
            "by_risk_level": by_level,
            "by_action": by_action,
            "freezes_by_status": freezes_by_status,
        }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_records": self.max_records,
                "events": [e.to_dict() for e in self._events],
                "assessments": [self._assessments[aid].to_dict() for aid in self._assessment_order],
                "freezes": [self._freezes[fid].to_dict() for fid in self._freeze_order],
                "fraud_identifiers": sorted(self._fraud_identifiers),
            }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GiftCardFraudStore:
        store = cls(max_records=int(payload.get("max_records", 5000)))
        for raw_ev in payload.get("events", []):
            store.record_event(GiftCardEvent.from_dict(raw_ev))
        for raw_ass in payload.get("assessments", []):
            store.record_assessment(GiftCardAssessment.from_dict(raw_ass))
        for raw_freeze in payload.get("freezes", []):
            store.record_freeze(GiftCardFreezeRecord.from_dict(raw_freeze))
        for ident in payload.get("fraud_identifiers", []):
            store.mark_fraud_identifier(str(ident))
        return store

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> GiftCardFraudStore:
        source = Path(path)
        if not source.exists():
            return cls()
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


class GiftCardFraudDefenseEngine:
    """Orchestrates gift-card fraud detection, freezes, CaseManager escalation, and EventBus."""

    def __init__(
        self,
        *,
        store: GiftCardFraudStore | None = None,
        case_manager: CaseManager | None = None,
        event_bus: EventBus | None = None,
        bulk_analyzer: BulkPurchaseLaunderingAnalyzer | None = None,
        enum_analyzer: BalanceEnumerationAnalyzer | None = None,
        cashout_analyzer: RapidCashOutAnalyzer | None = None,
    ) -> None:
        self.store = store or GiftCardFraudStore()
        self.case_manager = case_manager
        self.event_bus = event_bus
        self.bulk_analyzer = bulk_analyzer or BulkPurchaseLaunderingAnalyzer()
        self.enum_analyzer = enum_analyzer or BalanceEnumerationAnalyzer()
        self.cashout_analyzer = cashout_analyzer or RapidCashOutAnalyzer()

    @staticmethod
    def _combine_scores(signals: list[GiftCardRiskSignal]) -> float:
        if not signals:
            return 0.05
        complement = 1.0
        for sig in signals:
            complement *= 1.0 - _clamp(sig.severity)
        return round(_clamp(1.0 - complement), 4)

    @staticmethod
    def route_risk_and_action(
        risk_score: float,
        signals: list[GiftCardRiskSignal],
    ) -> tuple[GiftCardRiskLevel, GiftCardDefenseAction]:
        signal_types = {s.signal_type for s in signals}
        if risk_score >= 0.85 or GiftCardSignalType.PRIOR_GIFT_CARD_FRAUD in signal_types:
            return GiftCardRiskLevel.CRITICAL, GiftCardDefenseAction.BLOCK_AND_ESCALATE
        if risk_score >= 0.65:
            return GiftCardRiskLevel.HIGH, GiftCardDefenseAction.FREEZE_CARD
        if risk_score >= 0.45:
            return GiftCardRiskLevel.MEDIUM, GiftCardDefenseAction.DELAY_DELIVERY
        if risk_score >= 0.25:
            return GiftCardRiskLevel.MEDIUM, GiftCardDefenseAction.REQUIRE_STEP_UP
        return GiftCardRiskLevel.LOW, GiftCardDefenseAction.ALLOW

    def _publish(
        self,
        event_type: EventType,
        *,
        tenant_id: str,
        payload: dict[str, Any],
    ) -> None:
        if self.event_bus is not None:
            self.event_bus.publish(
                FraudDomainEvent(
                    event_type=event_type,
                    tenant_id=tenant_id,
                    payload=payload,
                )
            )

    def evaluate_event(
        self,
        event: GiftCardEvent,
        *,
        reference_time: datetime | None = None,
    ) -> GiftCardAssessment:
        now = reference_time or _parse_iso(event.timestamp)
        history = self.store.recent_events(tenant_id=event.tenant_id)

        signals: list[GiftCardRiskSignal] = []
        signals.extend(self.bulk_analyzer.analyze(event, history, reference_time=now))
        signals.extend(
            self.enum_analyzer.analyze(
                event,
                history,
                fraud_identifiers=self.store.fraud_identifiers(),
                reference_time=now,
            )
        )
        signals.extend(self.cashout_analyzer.analyze(event, history, reference_time=now))

        risk_score = self._combine_scores(signals)
        risk_level, defense_action = self.route_risk_and_action(risk_score, signals)

        freeze_id: str | None = None
        if defense_action in {
            GiftCardDefenseAction.FREEZE_CARD,
            GiftCardDefenseAction.BLOCK_AND_ESCALATE,
        }:
            freeze = GiftCardFreezeRecord(
                account_id=event.account_id,
                card_id=event.card_id,
                merchant_id=event.merchant_id,
                event_id=event.event_id,
                amount=event.amount,
                reason="; ".join(s.detail for s in signals) or "High gift-card fraud risk",
                tenant_id=event.tenant_id,
            )
            self.store.record_freeze(freeze)
            freeze_id = freeze.freeze_id
            self._publish(
                EventType.GIFT_CARD_FROZEN,
                tenant_id=event.tenant_id,
                payload=freeze.to_dict(),
            )

        case_id: str | None = None
        if self.case_manager is not None and risk_level in {
            GiftCardRiskLevel.HIGH,
            GiftCardRiskLevel.CRITICAL,
        }:
            priority = (
                CasePriority.CRITICAL
                if risk_level is GiftCardRiskLevel.CRITICAL
                else CasePriority.HIGH
            )
            case = self.case_manager.create_case(
                transaction_id=f"gc:{event.event_id}",
                amount=event.amount,
                fraud_score=risk_score,
                priority=priority,
                tenant_id=event.tenant_id,
                metadata={
                    "source": "gift_card_fraud_defense_engine",
                    "account_id": event.account_id,
                    "card_id": event.card_id,
                    "merchant_id": event.merchant_id,
                    "action_type": GiftCardActionType(event.action_type).value,
                    "card_type": GiftCardType(event.card_type).value,
                    "freeze_id": freeze_id,
                    "signals": [GiftCardSignalType(s.signal_type).value for s in signals],
                },
            )
            case_id = case.case_id

        assessment = GiftCardAssessment(
            event_id=event.event_id,
            account_id=event.account_id,
            card_id=event.card_id,
            merchant_id=event.merchant_id,
            action_type=event.action_type,
            card_type=event.card_type,
            amount=event.amount,
            risk_score=risk_score,
            risk_level=risk_level,
            defense_action=defense_action,
            signals=signals,
            freeze_id=freeze_id,
            case_id=case_id,
            tenant_id=event.tenant_id,
            metadata={"quantity": event.quantity},
        )
        self.store.record_event(event)
        self.store.record_assessment(assessment)

        self._publish(
            EventType.GIFT_CARD_EVALUATED,
            tenant_id=event.tenant_id,
            payload=assessment.to_dict(),
        )
        if risk_level in {GiftCardRiskLevel.HIGH, GiftCardRiskLevel.CRITICAL}:
            self._publish(
                EventType.GIFT_CARD_ABUSE_DETECTED,
                tenant_id=event.tenant_id,
                payload=assessment.to_dict(),
            )
        return assessment

    def resolve_freeze(
        self,
        freeze_id: str,
        *,
        outcome: GiftCardFreezeStatus | str,
        note: str = "",
    ) -> GiftCardFreezeRecord:
        target = GiftCardFreezeStatus(str(outcome).lower())
        if target is GiftCardFreezeStatus.ACTIVE:
            raise ValueError("Resolution outcome must be 'released' or 'confirmed_fraud_revoked'")
        freeze = self.store.get_freeze(freeze_id)
        if freeze is None:
            raise KeyError(f"Gift-card freeze '{freeze_id}' not found")
        freeze.status = target
        freeze.resolved_at = _utc_now_iso()
        freeze.resolution_note = note.strip()
        if target is GiftCardFreezeStatus.CONFIRMED_FRAUD_REVOKED:
            self.store.mark_fraud_identifier(freeze.account_id)
            self.store.mark_fraud_identifier(freeze.card_id)
        self._publish(
            EventType.GIFT_CARD_FREEZE_RESOLVED,
            tenant_id=freeze.tenant_id,
            payload=freeze.to_dict(),
        )
        return freeze
