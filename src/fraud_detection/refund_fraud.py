"""Refund, Return & Credit-Voucher Fraud Defense Engine.

In-process, zero-dependency defense engine that detects excessive/wardrobing
returns, high refund-to-spend ratios, return-to-different-card payouts,
cross-account return cycling, phantom/ghost no-receipt refunds, merchant
employee refund collusion, and prior confirmed refund fraud markers. Places
reversible refund holds, escalates high-risk cases to ``CaseManager``, and
streams domain lifecycle events to ``EventBus``.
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


class RefundMethod(StrEnum):
    """Supported refund and credit-voucher payout methods."""

    ORIGINAL_CARD = "original_card"
    DIFFERENT_CARD = "different_card"
    STORE_CREDIT = "store_credit"
    BANK_TRANSFER = "bank_transfer"
    CASH_VOUCHER = "cash_voucher"


class RefundActionType(StrEnum):
    """Lifecycle operations monitored by the refund fraud defense engine."""

    RETURN_REQUEST = "return_request"
    PARTIAL_REFUND = "partial_refund"
    FULL_REFUND = "full_refund"
    EXCHANGE_CREDIT = "exchange_credit"
    CHARGEBACK_REVERSAL = "chargeback_reversal"


class RefundSignalType(StrEnum):
    """Refund, return, and credit-voucher fraud signal categories."""

    EXCESSIVE_RETURN_VELOCITY = "excessive_return_velocity"
    HIGH_REFUND_TO_SPEND_RATIO = "high_refund_to_spend_ratio"
    RETURN_TO_DIFFERENT_CARD = "return_to_different_card"
    CROSS_ACCOUNT_RETURN_CYCLING = "cross_account_return_cycling"
    GHOST_NO_RECEIPT_REFUND = "ghost_no_receipt_refund"
    EMPLOYEE_REFUND_COLLUSION = "employee_refund_collusion"
    PRIOR_REFUND_FRAUD = "prior_refund_fraud"


class RefundRiskLevel(StrEnum):
    """Calibrated refund fraud risk severity tier."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RefundDefenseAction(StrEnum):
    """Automated defense action for refund and return operations."""

    ALLOW = "allow"
    REQUIRE_RECEIPT_VERIFICATION = "require_receipt_verification"
    MANUAL_REVIEW = "manual_review"
    HOLD_REFUND = "hold_refund"
    BLOCK_AND_ESCALATE = "block_and_escalate"


class RefundHoldStatus(StrEnum):
    """Lifecycle status of a reversible refund payout hold."""

    ACTIVE = "active"
    RELEASED = "released"
    CONFIRMED_FRAUD_DENIED = "confirmed_fraud_denied"


@dataclass(slots=True)
class RefundEvent:
    """Single refund, return, or credit-voucher lifecycle event."""

    account_id: str
    order_id: str
    merchant_id: str
    refund_amount: float
    original_purchase_amount: float = 0.0
    action_type: RefundActionType | str = RefundActionType.FULL_REFUND
    refund_method: RefundMethod | str = RefundMethod.ORIGINAL_CARD
    original_card_fingerprint: str = ""
    payout_card_fingerprint: str = ""
    receipt_verified: bool = True
    item_returned: bool = True
    approving_employee_id: str = ""
    device_id: str = ""
    ip_address: str = ""
    days_since_purchase: float = 0.0
    prior_fraud_flag: bool = False
    tenant_id: str = "default"
    event_id: str = field(default_factory=lambda: f"rf_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.account_id = self.account_id.strip()
        if not self.account_id:
            raise ValueError("account_id must not be empty")
        self.order_id = self.order_id.strip()
        if not self.order_id:
            raise ValueError("order_id must not be empty")
        self.merchant_id = self.merchant_id.strip()
        if not self.merchant_id:
            raise ValueError("merchant_id must not be empty")
        self.refund_amount = float(self.refund_amount)
        if self.refund_amount < 0.0:
            raise ValueError("refund_amount must be non-negative")
        self.original_purchase_amount = max(0.0, float(self.original_purchase_amount))
        if not isinstance(self.action_type, RefundActionType):
            self.action_type = RefundActionType(str(self.action_type).lower())
        if not isinstance(self.refund_method, RefundMethod):
            self.refund_method = RefundMethod(str(self.refund_method).lower())
        self.original_card_fingerprint = self.original_card_fingerprint.strip()
        self.payout_card_fingerprint = self.payout_card_fingerprint.strip()
        self.approving_employee_id = self.approving_employee_id.strip()
        self.device_id = self.device_id.strip()
        self.ip_address = self.ip_address.strip()
        self.days_since_purchase = max(0.0, float(self.days_since_purchase))
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "account_id": self.account_id,
            "order_id": self.order_id,
            "merchant_id": self.merchant_id,
            "refund_amount": self.refund_amount,
            "original_purchase_amount": self.original_purchase_amount,
            "action_type": RefundActionType(self.action_type).value,
            "refund_method": RefundMethod(self.refund_method).value,
            "original_card_fingerprint": self.original_card_fingerprint,
            "payout_card_fingerprint": self.payout_card_fingerprint,
            "receipt_verified": self.receipt_verified,
            "item_returned": self.item_returned,
            "approving_employee_id": self.approving_employee_id,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "days_since_purchase": self.days_since_purchase,
            "prior_fraud_flag": self.prior_fraud_flag,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RefundEvent:
        return cls(
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            order_id=str(payload["order_id"]),
            merchant_id=str(payload["merchant_id"]),
            refund_amount=float(payload["refund_amount"]),
            original_purchase_amount=float(payload.get("original_purchase_amount", 0.0)),
            action_type=RefundActionType(str(payload.get("action_type", "full_refund")).lower()),
            refund_method=RefundMethod(str(payload.get("refund_method", "original_card")).lower()),
            original_card_fingerprint=str(payload.get("original_card_fingerprint", "")),
            payout_card_fingerprint=str(payload.get("payout_card_fingerprint", "")),
            receipt_verified=bool(payload.get("receipt_verified", True)),
            item_returned=bool(payload.get("item_returned", True)),
            approving_employee_id=str(payload.get("approving_employee_id", "")),
            device_id=str(payload.get("device_id", "")),
            ip_address=str(payload.get("ip_address", "")),
            days_since_purchase=float(payload.get("days_since_purchase", 0.0)),
            prior_fraud_flag=bool(payload.get("prior_fraud_flag", False)),
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class RefundRiskSignal:
    """Single refund fraud indicator emitted by an analyzer."""

    signal_type: RefundSignalType | str
    severity: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal_type, RefundSignalType):
            self.signal_type = RefundSignalType(str(self.signal_type).lower())
        self.severity = _clamp(self.severity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_type": RefundSignalType(self.signal_type).value,
            "severity": round(self.severity, 4),
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RefundRiskSignal:
        return cls(
            signal_type=RefundSignalType(str(payload["signal_type"]).lower()),
            severity=float(payload["severity"]),
            detail=str(payload["detail"]),
            evidence=dict(payload.get("evidence", {})),
        )


@dataclass(slots=True)
class RefundHoldRecord:
    """Reversible payout hold placed on a suspicious refund or return."""

    account_id: str
    order_id: str
    merchant_id: str
    event_id: str
    refund_amount: float
    reason: str
    tenant_id: str = "default"
    status: RefundHoldStatus | str = RefundHoldStatus.ACTIVE
    hold_id: str = field(default_factory=lambda: f"rfh_{uuid4().hex[:12]}")
    created_at: str = field(default_factory=_utc_now_iso)
    resolved_at: str | None = None
    resolution_note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, RefundHoldStatus):
            self.status = RefundHoldStatus(str(self.status).lower())
        self.refund_amount = max(0.0, float(self.refund_amount))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "account_id": self.account_id,
            "order_id": self.order_id,
            "merchant_id": self.merchant_id,
            "event_id": self.event_id,
            "refund_amount": self.refund_amount,
            "reason": self.reason,
            "tenant_id": self.tenant_id,
            "status": RefundHoldStatus(self.status).value,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "resolution_note": self.resolution_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RefundHoldRecord:
        return cls(
            hold_id=str(payload["hold_id"]),
            account_id=str(payload["account_id"]),
            order_id=str(payload["order_id"]),
            merchant_id=str(payload["merchant_id"]),
            event_id=str(payload["event_id"]),
            refund_amount=float(payload.get("refund_amount", 0.0)),
            reason=str(payload.get("reason", "")),
            tenant_id=str(payload.get("tenant_id", "default")),
            status=RefundHoldStatus(str(payload.get("status", "active")).lower()),
            created_at=str(payload.get("created_at", _utc_now_iso())),
            resolved_at=str(payload["resolved_at"])
            if payload.get("resolved_at") is not None
            else None,
            resolution_note=str(payload.get("resolution_note", "")),
        )


@dataclass(slots=True)
class RefundAssessment:
    """Calibrated defense assessment for a refund or return lifecycle event."""

    event_id: str
    account_id: str
    order_id: str
    merchant_id: str
    action_type: RefundActionType | str
    refund_method: RefundMethod | str
    refund_amount: float
    risk_score: float
    risk_level: RefundRiskLevel | str
    defense_action: RefundDefenseAction | str
    signals: list[RefundRiskSignal] = field(default_factory=list)
    hold_id: str | None = None
    case_id: str | None = None
    tenant_id: str = "default"
    assessment_id: str = field(default_factory=lambda: f"rfa_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.action_type, RefundActionType):
            self.action_type = RefundActionType(str(self.action_type).lower())
        if not isinstance(self.refund_method, RefundMethod):
            self.refund_method = RefundMethod(str(self.refund_method).lower())
        if not isinstance(self.risk_level, RefundRiskLevel):
            self.risk_level = RefundRiskLevel(str(self.risk_level).lower())
        if not isinstance(self.defense_action, RefundDefenseAction):
            self.defense_action = RefundDefenseAction(str(self.defense_action).lower())
        self.risk_score = _clamp(self.risk_score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "event_id": self.event_id,
            "account_id": self.account_id,
            "order_id": self.order_id,
            "merchant_id": self.merchant_id,
            "action_type": RefundActionType(self.action_type).value,
            "refund_method": RefundMethod(self.refund_method).value,
            "refund_amount": self.refund_amount,
            "risk_score": round(self.risk_score, 4),
            "risk_level": RefundRiskLevel(self.risk_level).value,
            "defense_action": RefundDefenseAction(self.defense_action).value,
            "signals": [s.to_dict() for s in self.signals],
            "hold_id": self.hold_id,
            "case_id": self.case_id,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RefundAssessment:
        return cls(
            assessment_id=str(payload["assessment_id"]),
            event_id=str(payload["event_id"]),
            account_id=str(payload["account_id"]),
            order_id=str(payload["order_id"]),
            merchant_id=str(payload["merchant_id"]),
            action_type=RefundActionType(str(payload.get("action_type", "full_refund")).lower()),
            refund_method=RefundMethod(str(payload.get("refund_method", "original_card")).lower()),
            refund_amount=float(payload.get("refund_amount", 0.0)),
            risk_score=float(payload.get("risk_score", 0.0)),
            risk_level=RefundRiskLevel(str(payload.get("risk_level", "low")).lower()),
            defense_action=RefundDefenseAction(str(payload.get("defense_action", "allow")).lower()),
            signals=[RefundRiskSignal.from_dict(s) for s in payload.get("signals", [])],
            hold_id=str(payload["hold_id"]) if payload.get("hold_id") is not None else None,
            case_id=str(payload["case_id"]) if payload.get("case_id") is not None else None,
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


class ExcessiveReturnAnalyzer:
    """Detects excessive return velocity (wardrobing) and high refund-to-spend ratios."""

    def __init__(
        self,
        *,
        window_days: float = 30.0,
        return_count_threshold: int = 4,
        refund_ratio_threshold: float = 0.75,
        min_spend_for_ratio: float = 100.0,
    ) -> None:
        self.window_days = float(window_days)
        self.return_count_threshold = int(return_count_threshold)
        self.refund_ratio_threshold = float(refund_ratio_threshold)
        self.min_spend_for_ratio = float(min_spend_for_ratio)

    def analyze(
        self,
        event: RefundEvent,
        history: list[RefundEvent],
        *,
        reference_time: datetime | None = None,
    ) -> list[RefundRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(days=self.window_days)
        acct_events = [
            ev
            for ev in history
            if ev.account_id == event.account_id and _parse_iso(ev.timestamp) >= cutoff
        ]
        signals: list[RefundRiskSignal] = []

        total_returns = len(acct_events) + 1
        if total_returns >= self.return_count_threshold:
            severity = _clamp(
                0.45 + 0.1 * (total_returns - self.return_count_threshold),
                0.45,
                0.85,
            )
            signals.append(
                RefundRiskSignal(
                    signal_type=RefundSignalType.EXCESSIVE_RETURN_VELOCITY,
                    severity=severity,
                    detail=(
                        f"Account {event.account_id} submitted {total_returns} returns "
                        f"within {int(self.window_days)}d"
                    ),
                    evidence={
                        "return_count": total_returns,
                        "window_days": self.window_days,
                    },
                )
            )

        total_refunds = sum(ev.refund_amount for ev in acct_events) + event.refund_amount
        total_spend = (
            sum(max(ev.original_purchase_amount, ev.refund_amount) for ev in acct_events)
            + event.original_purchase_amount
        )
        if total_spend >= self.min_spend_for_ratio and total_spend > 0.0:
            ratio = total_refunds / total_spend
            if ratio >= self.refund_ratio_threshold:
                severity = _clamp(0.4 + (ratio - self.refund_ratio_threshold) * 1.2, 0.4, 0.85)
                signals.append(
                    RefundRiskSignal(
                        signal_type=RefundSignalType.HIGH_REFUND_TO_SPEND_RATIO,
                        severity=severity,
                        detail=(
                            f"Refund-to-spend ratio {ratio:.2f} exceeds threshold "
                            f"{self.refund_ratio_threshold:.2f}"
                        ),
                        evidence={
                            "refund_ratio": round(ratio, 4),
                            "total_refunds": round(total_refunds, 2),
                            "total_spend": round(total_spend, 2),
                        },
                    )
                )
        return signals


class PayoutMismatchAnalyzer:
    """Detects return-to-different-card payouts and cross-account return cycling."""

    def __init__(
        self,
        *,
        window_days: float = 14.0,
        shared_entity_account_threshold: int = 3,
    ) -> None:
        self.window_days = float(window_days)
        self.shared_entity_account_threshold = int(shared_entity_account_threshold)

    def analyze(
        self,
        event: RefundEvent,
        history: list[RefundEvent],
        *,
        reference_time: datetime | None = None,
    ) -> list[RefundRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(days=self.window_days)
        recent = [ev for ev in history if _parse_iso(ev.timestamp) >= cutoff]
        signals: list[RefundRiskSignal] = []

        method = RefundMethod(event.refund_method)
        card_mismatch = (
            bool(event.original_card_fingerprint)
            and bool(event.payout_card_fingerprint)
            and event.original_card_fingerprint != event.payout_card_fingerprint
        )
        if method is RefundMethod.DIFFERENT_CARD or card_mismatch:
            signals.append(
                RefundRiskSignal(
                    signal_type=RefundSignalType.RETURN_TO_DIFFERENT_CARD,
                    severity=0.72,
                    detail=(
                        f"Refund for order {event.order_id} directed to a different "
                        "payment instrument than the original purchase"
                    ),
                    evidence={
                        "refund_method": method.value,
                        "card_mismatch": card_mismatch,
                    },
                )
            )

        linked_accounts: set[str] = {event.account_id}
        if event.device_id:
            linked_accounts.update(
                ev.account_id for ev in recent if ev.device_id == event.device_id
            )
        if event.ip_address:
            linked_accounts.update(
                ev.account_id for ev in recent if ev.ip_address == event.ip_address
            )
        if event.payout_card_fingerprint:
            linked_accounts.update(
                ev.account_id
                for ev in recent
                if ev.payout_card_fingerprint == event.payout_card_fingerprint
            )
        if len(linked_accounts) >= self.shared_entity_account_threshold:
            severity = _clamp(
                0.55 + 0.08 * (len(linked_accounts) - self.shared_entity_account_threshold),
                0.55,
                0.9,
            )
            signals.append(
                RefundRiskSignal(
                    signal_type=RefundSignalType.CROSS_ACCOUNT_RETURN_CYCLING,
                    severity=severity,
                    detail=(
                        f"{len(linked_accounts)} accounts share refund device, IP, "
                        f"or payout card within {int(self.window_days)}d"
                    ),
                    evidence={"linked_accounts_count": len(linked_accounts)},
                )
            )
        return signals


class CollusionAndGhostRefundAnalyzer:
    """Detects ghost/no-receipt refunds, employee collusion, and prior fraud markers."""

    def __init__(
        self,
        *,
        window_days: float = 14.0,
        ghost_amount_threshold: float = 75.0,
        employee_refund_count_threshold: int = 3,
    ) -> None:
        self.window_days = float(window_days)
        self.ghost_amount_threshold = float(ghost_amount_threshold)
        self.employee_refund_count_threshold = int(employee_refund_count_threshold)

    def analyze(
        self,
        event: RefundEvent,
        history: list[RefundEvent],
        *,
        fraud_identifiers: set[str] | None = None,
        reference_time: datetime | None = None,
    ) -> list[RefundRiskSignal]:
        now = reference_time or _parse_iso(event.timestamp)
        cutoff = now - timedelta(days=self.window_days)
        recent = [ev for ev in history if _parse_iso(ev.timestamp) >= cutoff]
        markers = fraud_identifiers or set()
        signals: list[RefundRiskSignal] = []

        if (
            not event.receipt_verified or not event.item_returned
        ) and event.refund_amount >= self.ghost_amount_threshold:
            method = RefundMethod(event.refund_method)
            boost = (
                0.15 if method in {RefundMethod.CASH_VOUCHER, RefundMethod.STORE_CREDIT} else 0.0
            )
            severity = _clamp(
                (0.75 if (not event.receipt_verified and not event.item_returned) else 0.55)
                + boost,
                0.55,
                0.92,
            )
            signals.append(
                RefundRiskSignal(
                    signal_type=RefundSignalType.GHOST_NO_RECEIPT_REFUND,
                    severity=severity,
                    detail=(
                        f"High-value refund (${event.refund_amount:.2f}) lacks "
                        f"verified receipt={event.receipt_verified} / "
                        f"returned item={event.item_returned}"
                    ),
                    evidence={
                        "receipt_verified": event.receipt_verified,
                        "item_returned": event.item_returned,
                        "refund_amount": event.refund_amount,
                    },
                )
            )

        if event.approving_employee_id:
            pair_count = (
                sum(
                    1
                    for ev in recent
                    if ev.approving_employee_id == event.approving_employee_id
                    and ev.account_id == event.account_id
                )
                + 1
            )
            if pair_count >= self.employee_refund_count_threshold:
                severity = _clamp(
                    0.65 + 0.08 * (pair_count - self.employee_refund_count_threshold),
                    0.65,
                    0.95,
                )
                signals.append(
                    RefundRiskSignal(
                        signal_type=RefundSignalType.EMPLOYEE_REFUND_COLLUSION,
                        severity=severity,
                        detail=(
                            f"Employee {event.approving_employee_id} approved "
                            f"{pair_count} refunds for account {event.account_id} "
                            f"within {int(self.window_days)}d"
                        ),
                        evidence={
                            "approving_employee_id": event.approving_employee_id,
                            "pair_count": pair_count,
                        },
                    )
                )

        if (
            event.prior_fraud_flag
            or event.account_id in markers
            or (event.payout_card_fingerprint and event.payout_card_fingerprint in markers)
            or (event.approving_employee_id and event.approving_employee_id in markers)
        ):
            signals.append(
                RefundRiskSignal(
                    signal_type=RefundSignalType.PRIOR_REFUND_FRAUD,
                    severity=0.95,
                    detail="Entity matches a confirmed prior refund fraud marker",
                    evidence={
                        "prior_fraud_flag": event.prior_fraud_flag,
                        "account_marked": event.account_id in markers,
                    },
                )
            )
        return signals


class RefundFraudStore:
    """Thread-safe bounded in-memory store with JSON persistence for refund fraud defense."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self.max_records = max(10, int(max_records))
        self._lock = threading.RLock()
        self._events: list[RefundEvent] = []
        self._assessments: dict[str, RefundAssessment] = {}
        self._assessment_order: list[str] = []
        self._holds: dict[str, RefundHoldRecord] = {}
        self._hold_order: list[str] = []
        self._fraud_identifiers: set[str] = set()

    def record_event(self, event: RefundEvent) -> None:
        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_records:
                self._events = self._events[-self.max_records :]

    def recent_events(
        self,
        *,
        tenant_id: str | None = None,
        limit: int = 1000,
    ) -> list[RefundEvent]:
        with self._lock:
            items = self._events
            if tenant_id is not None:
                items = [e for e in items if e.tenant_id == tenant_id]
            return list(items[-max(0, int(limit)) :])

    def record_assessment(self, assessment: RefundAssessment) -> None:
        with self._lock:
            self._assessments[assessment.assessment_id] = assessment
            self._assessment_order.append(assessment.assessment_id)
            while len(self._assessment_order) > self.max_records:
                evicted = self._assessment_order.pop(0)
                self._assessments.pop(evicted, None)

    def list_assessments(
        self,
        *,
        tenant_id: str | None = None,
        account_id: str | None = None,
        risk_level: RefundRiskLevel | str | None = None,
        limit: int = 100,
    ) -> list[RefundAssessment]:
        target_level = RefundRiskLevel(str(risk_level).lower()) if risk_level else None
        with self._lock:
            items = [self._assessments[aid] for aid in reversed(self._assessment_order)]
            if tenant_id is not None:
                items = [item for item in items if item.tenant_id == tenant_id]
            if account_id is not None:
                items = [item for item in items if item.account_id == account_id]
            if target_level is not None:
                items = [item for item in items if RefundRiskLevel(item.risk_level) is target_level]
            return items[: max(0, int(limit))]

    def record_hold(self, hold: RefundHoldRecord) -> None:
        with self._lock:
            self._holds[hold.hold_id] = hold
            self._hold_order.append(hold.hold_id)
            while len(self._hold_order) > self.max_records:
                evicted = self._hold_order.pop(0)
                self._holds.pop(evicted, None)

    def get_hold(self, hold_id: str) -> RefundHoldRecord | None:
        with self._lock:
            return self._holds.get(hold_id)

    def list_holds(
        self,
        *,
        tenant_id: str | None = None,
        status: RefundHoldStatus | str | None = None,
        limit: int = 100,
    ) -> list[RefundHoldRecord]:
        target_status = RefundHoldStatus(str(status).lower()) if status else None
        with self._lock:
            items = [self._holds[hid] for hid in reversed(self._hold_order)]
            if tenant_id is not None:
                items = [item for item in items if item.tenant_id == tenant_id]
            if target_status is not None:
                items = [item for item in items if RefundHoldStatus(item.status) is target_status]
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
            holds = [
                self._holds[hid]
                for hid in self._hold_order
                if tenant_id is None or self._holds[hid].tenant_id == tenant_id
            ]
            fraud_count = len(self._fraud_identifiers)
        by_level = {lvl.value: 0 for lvl in RefundRiskLevel}
        by_action = {act.value: 0 for act in RefundDefenseAction}
        protected = 0.0
        for item in assessments:
            by_level[RefundRiskLevel(item.risk_level).value] += 1
            act = RefundDefenseAction(item.defense_action)
            by_action[act.value] += 1
            if act in {
                RefundDefenseAction.HOLD_REFUND,
                RefundDefenseAction.BLOCK_AND_ESCALATE,
            }:
                protected += item.refund_amount
        holds_by_status = {st.value: 0 for st in RefundHoldStatus}
        for hold in holds:
            holds_by_status[RefundHoldStatus(hold.status).value] += 1
        return {
            "total_assessments": len(assessments),
            "total_holds": len(holds),
            "active_holds": holds_by_status[RefundHoldStatus.ACTIVE.value],
            "fraud_markers_count": fraud_count,
            "protected_amount": round(protected, 2),
            "by_risk_level": by_level,
            "by_action": by_action,
            "holds_by_status": holds_by_status,
        }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_records": self.max_records,
                "events": [e.to_dict() for e in self._events],
                "assessments": [self._assessments[aid].to_dict() for aid in self._assessment_order],
                "holds": [self._holds[hid].to_dict() for hid in self._hold_order],
                "fraud_identifiers": sorted(self._fraud_identifiers),
            }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RefundFraudStore:
        store = cls(max_records=int(payload.get("max_records", 5000)))
        for raw_ev in payload.get("events", []):
            store.record_event(RefundEvent.from_dict(raw_ev))
        for raw_ass in payload.get("assessments", []):
            store.record_assessment(RefundAssessment.from_dict(raw_ass))
        for raw_hold in payload.get("holds", []):
            store.record_hold(RefundHoldRecord.from_dict(raw_hold))
        for ident in payload.get("fraud_identifiers", []):
            store.mark_fraud_identifier(str(ident))
        return store

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> RefundFraudStore:
        source = Path(path)
        if not source.exists():
            return cls()
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


class RefundFraudDefenseEngine:
    """Orchestrates refund fraud detection, holds, CaseManager escalation, and EventBus."""

    def __init__(
        self,
        *,
        store: RefundFraudStore | None = None,
        case_manager: CaseManager | None = None,
        event_bus: EventBus | None = None,
        excessive_analyzer: ExcessiveReturnAnalyzer | None = None,
        payout_analyzer: PayoutMismatchAnalyzer | None = None,
        collusion_analyzer: CollusionAndGhostRefundAnalyzer | None = None,
    ) -> None:
        self.store = store or RefundFraudStore()
        self.case_manager = case_manager
        self.event_bus = event_bus
        self.excessive_analyzer = excessive_analyzer or ExcessiveReturnAnalyzer()
        self.payout_analyzer = payout_analyzer or PayoutMismatchAnalyzer()
        self.collusion_analyzer = collusion_analyzer or CollusionAndGhostRefundAnalyzer()

    @staticmethod
    def _combine_scores(signals: list[RefundRiskSignal]) -> float:
        if not signals:
            return 0.05
        complement = 1.0
        for sig in signals:
            complement *= 1.0 - _clamp(sig.severity)
        return round(_clamp(1.0 - complement), 4)

    @staticmethod
    def route_risk_and_action(
        risk_score: float,
        signals: list[RefundRiskSignal],
    ) -> tuple[RefundRiskLevel, RefundDefenseAction]:
        signal_types = {s.signal_type for s in signals}
        if risk_score >= 0.85 or RefundSignalType.PRIOR_REFUND_FRAUD in signal_types:
            return RefundRiskLevel.CRITICAL, RefundDefenseAction.BLOCK_AND_ESCALATE
        if risk_score >= 0.65:
            return RefundRiskLevel.HIGH, RefundDefenseAction.HOLD_REFUND
        if risk_score >= 0.45:
            return RefundRiskLevel.MEDIUM, RefundDefenseAction.MANUAL_REVIEW
        if risk_score >= 0.25:
            return RefundRiskLevel.MEDIUM, RefundDefenseAction.REQUIRE_RECEIPT_VERIFICATION
        return RefundRiskLevel.LOW, RefundDefenseAction.ALLOW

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
        event: RefundEvent,
        *,
        reference_time: datetime | None = None,
    ) -> RefundAssessment:
        now = reference_time or _parse_iso(event.timestamp)
        history = self.store.recent_events(tenant_id=event.tenant_id)

        signals: list[RefundRiskSignal] = []
        signals.extend(self.excessive_analyzer.analyze(event, history, reference_time=now))
        signals.extend(self.payout_analyzer.analyze(event, history, reference_time=now))
        signals.extend(
            self.collusion_analyzer.analyze(
                event,
                history,
                fraud_identifiers=self.store.fraud_identifiers(),
                reference_time=now,
            )
        )

        risk_score = self._combine_scores(signals)
        risk_level, defense_action = self.route_risk_and_action(risk_score, signals)

        hold_id: str | None = None
        if defense_action in {
            RefundDefenseAction.HOLD_REFUND,
            RefundDefenseAction.BLOCK_AND_ESCALATE,
        }:
            hold = RefundHoldRecord(
                account_id=event.account_id,
                order_id=event.order_id,
                merchant_id=event.merchant_id,
                event_id=event.event_id,
                refund_amount=event.refund_amount,
                reason="; ".join(s.detail for s in signals) or "High refund fraud risk",
                tenant_id=event.tenant_id,
            )
            self.store.record_hold(hold)
            hold_id = hold.hold_id
            self._publish(
                EventType.REFUND_HELD,
                tenant_id=event.tenant_id,
                payload=hold.to_dict(),
            )

        case_id: str | None = None
        if self.case_manager is not None and risk_level in {
            RefundRiskLevel.HIGH,
            RefundRiskLevel.CRITICAL,
        }:
            priority = (
                CasePriority.CRITICAL
                if risk_level is RefundRiskLevel.CRITICAL
                else CasePriority.HIGH
            )
            case = self.case_manager.create_case(
                transaction_id=f"rf:{event.event_id}",
                amount=event.refund_amount,
                fraud_score=risk_score,
                priority=priority,
                tenant_id=event.tenant_id,
                metadata={
                    "source": "refund_fraud_defense_engine",
                    "account_id": event.account_id,
                    "order_id": event.order_id,
                    "merchant_id": event.merchant_id,
                    "action_type": RefundActionType(event.action_type).value,
                    "refund_method": RefundMethod(event.refund_method).value,
                    "hold_id": hold_id,
                    "signals": [RefundSignalType(s.signal_type).value for s in signals],
                },
            )
            case_id = case.case_id

        assessment = RefundAssessment(
            event_id=event.event_id,
            account_id=event.account_id,
            order_id=event.order_id,
            merchant_id=event.merchant_id,
            action_type=event.action_type,
            refund_method=event.refund_method,
            refund_amount=event.refund_amount,
            risk_score=risk_score,
            risk_level=risk_level,
            defense_action=defense_action,
            signals=signals,
            hold_id=hold_id,
            case_id=case_id,
            tenant_id=event.tenant_id,
            metadata={"days_since_purchase": event.days_since_purchase},
        )
        self.store.record_event(event)
        self.store.record_assessment(assessment)

        self._publish(
            EventType.REFUND_EVALUATED,
            tenant_id=event.tenant_id,
            payload=assessment.to_dict(),
        )
        if risk_level in {RefundRiskLevel.HIGH, RefundRiskLevel.CRITICAL}:
            self._publish(
                EventType.REFUND_ABUSE_DETECTED,
                tenant_id=event.tenant_id,
                payload=assessment.to_dict(),
            )
        return assessment

    def resolve_hold(
        self,
        hold_id: str,
        *,
        outcome: RefundHoldStatus | str,
        note: str = "",
    ) -> RefundHoldRecord:
        target = RefundHoldStatus(str(outcome).lower())
        if target is RefundHoldStatus.ACTIVE:
            raise ValueError("Resolution outcome must be 'released' or 'confirmed_fraud_denied'")
        hold = self.store.get_hold(hold_id)
        if hold is None:
            raise KeyError(f"Refund hold '{hold_id}' not found")
        hold.status = target
        hold.resolved_at = _utc_now_iso()
        hold.resolution_note = note.strip()
        if target is RefundHoldStatus.CONFIRMED_FRAUD_DENIED:
            self.store.mark_fraud_identifier(hold.account_id)
        self._publish(
            EventType.REFUND_HOLD_RESOLVED,
            tenant_id=hold.tenant_id,
            payload=hold.to_dict(),
        )
        return hold
