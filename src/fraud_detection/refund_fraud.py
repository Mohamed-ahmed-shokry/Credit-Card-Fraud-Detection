"""Refund, Return & Credit-Voucher Fraud Defense Engine.

In-process, zero-dependency defense engine that detects excessive/wardrobing
returns, high refund-to-spend ratios, return-to-different-card payouts,
cross-account return cycling, phantom/ghost no-receipt refunds, merchant
employee refund collusion, and prior confirmed refund fraud markers. Places
reversible refund holds, escalates high-risk cases to ``CaseManager``, and
streams domain lifecycle events to ``EventBus``.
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
            defense_action=RefundDefenseAction(
                str(payload.get("defense_action", "allow")).lower()
            ),
            signals=[RefundRiskSignal.from_dict(s) for s in payload.get("signals", [])],
            hold_id=str(payload["hold_id"]) if payload.get("hold_id") is not None else None,
            case_id=str(payload["case_id"]) if payload.get("case_id") is not None else None,
            tenant_id=str(payload.get("tenant_id", "default")),
            timestamp=str(payload.get("timestamp", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )
