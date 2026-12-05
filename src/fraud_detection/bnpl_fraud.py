"""Buy Now Pay Later (BNPL) & Installment Stacking / First-Payment Default Defense Engine.

In-process, zero-dependency defense engine that detects cross-merchant BNPL loan
stacking, synthetic-borrower first-payment default (FPD) rings, prior FPD history,
debt-to-limit velocity spikes, and high-ticket resalable-goods bursts on new accounts.
Places reversible installment plan holds, escalates high-risk cases to ``CaseManager``,
and streams domain lifecycle events to ``EventBus``.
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


class BnplPlanType(StrEnum):
    """Supported BNPL installment plan structures."""

    PAY_IN_4 = "pay_in_4"
    MONTHLY_INSTALLMENT = "monthly_installment"
    ZERO_APR_PROMO = "zero_apr_promo"
    REVOLVING_SPLIT = "revolving_split"


class BnplSignalType(StrEnum):
    """BNPL stacking and first-payment default risk signal categories."""

    CROSS_MERCHANT_LOAN_STACKING = "cross_merchant_loan_stacking"
    DEBT_TO_LIMIT_VELOCITY_SPIKE = "debt_to_limit_velocity_spike"
    SYNTHETIC_FPD_RING = "synthetic_fpd_ring"
    PRIOR_FIRST_PAYMENT_DEFAULT = "prior_first_payment_default"
    HIGH_TICKET_RESALABLE_BURST = "high_ticket_resalable_burst"


class BnplRiskLevel(StrEnum):
    """Calibrated BNPL fraud risk severity tier."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class BnplDefenseAction(StrEnum):
    """Automated underwriting defense action for BNPL applications."""

    APPROVE = "approve"
    REQUIRE_HIGHER_DOWN_PAYMENT = "require_higher_down_payment"
    STEP_UP_INCOME_VERIFICATION = "step_up_income_verification"
    HOLD_INSTALLMENT_PLAN = "hold_installment_plan"
    DECLINE_AND_ESCALATE = "decline_and_escalate"


class InstallmentHoldStatus(StrEnum):
    """Lifecycle status of a reversible BNPL installment plan hold."""

    ACTIVE = "active"
    RELEASED = "released"
    CONFIRMED_FPD_CANCELLED = "confirmed_fpd_cancelled"


@dataclass(slots=True)
class BnplApplicationEvent:
    """Single BNPL installment checkout or financing application event."""

    borrower_id: str
    merchant_id: str
    principal_amount: float
    plan_type: BnplPlanType | str = BnplPlanType.PAY_IN_4
    installment_count: int = 4
    merchant_category: str = "general"
    device_id: str = ""
    ip_address: str = ""
    card_hash: str = ""
    account_age_hours: float = 720.0
    credit_limit: float = 1500.0
    prior_fpd_flag: bool = False
    tenant_id: str = "default"
    event_id: str = field(default_factory=lambda: f"bnpl_{uuid4().hex[:12]}")
    timestamp: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.borrower_id = self.borrower_id.strip()
        if not self.borrower_id:
            raise ValueError("borrower_id must not be empty")
        self.merchant_id = self.merchant_id.strip()
        if not self.merchant_id:
            raise ValueError("merchant_id must not be empty")
        self.principal_amount = float(self.principal_amount)
        if self.principal_amount <= 0.0:
            raise ValueError("principal_amount must be positive")
        if not isinstance(self.plan_type, BnplPlanType):
            self.plan_type = BnplPlanType(str(self.plan_type).lower())
        self.installment_count = max(1, int(self.installment_count))
        self.merchant_category = self.merchant_category.strip().lower() or "general"
        self.device_id = self.device_id.strip()
        self.ip_address = self.ip_address.strip()
        self.card_hash = self.card_hash.strip()
        self.account_age_hours = max(0.0, float(self.account_age_hours))
        self.credit_limit = max(1.0, float(self.credit_limit))
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "borrower_id": self.borrower_id,
            "merchant_id": self.merchant_id,
            "principal_amount": round(self.principal_amount, 2),
            "plan_type": BnplPlanType(self.plan_type).value,
            "installment_count": self.installment_count,
            "merchant_category": self.merchant_category,
            "device_id": self.device_id,
            "ip_address": self.ip_address,
            "card_hash": self.card_hash,
            "account_age_hours": self.account_age_hours,
            "credit_limit": round(self.credit_limit, 2),
            "prior_fpd_flag": self.prior_fpd_flag,
            "tenant_id": self.tenant_id,
            "timestamp": self.timestamp,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BnplApplicationEvent:
        return cls(
            event_id=str(payload.get("event_id") or f"bnpl_{uuid4().hex[:12]}"),
            borrower_id=str(payload["borrower_id"]),
            merchant_id=str(payload["merchant_id"]),
            principal_amount=float(payload["principal_amount"]),
            plan_type=BnplPlanType(str(payload.get("plan_type", "pay_in_4")).lower()),
            installment_count=int(payload.get("installment_count", 4)),
            merchant_category=str(payload.get("merchant_category", "general")),
            device_id=str(payload.get("device_id", "")),
            ip_address=str(payload.get("ip_address", "")),
            card_hash=str(payload.get("card_hash", "")),
            account_age_hours=float(payload.get("account_age_hours", 720.0)),
            credit_limit=float(payload.get("credit_limit", 1500.0)),
            prior_fpd_flag=bool(payload.get("prior_fpd_flag", False)),
            tenant_id=str(payload.get("tenant_id") or "default"),
            timestamp=str(payload.get("timestamp") or _utc_now_iso()),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class BnplRiskSignal:
    """Individual BNPL stacking or first-payment default risk signal."""

    signal_type: BnplSignalType | str
    severity: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal_type, BnplSignalType):
            self.signal_type = BnplSignalType(str(self.signal_type).lower())
        self.severity = round(_clamp(self.severity), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_type": BnplSignalType(self.signal_type).value,
            "severity": self.severity,
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BnplRiskSignal:
        return cls(
            signal_type=BnplSignalType(str(payload["signal_type"]).lower()),
            severity=float(payload.get("severity", 0.0)),
            detail=str(payload.get("detail", "")),
            evidence=dict(payload.get("evidence", {})),
        )


@dataclass(slots=True)
class InstallmentPlanHold:
    """Reversible hold placed on a suspected stacking or FPD BNPL installment plan."""

    borrower_id: str
    merchant_id: str
    event_id: str
    principal_amount: float
    reason: str
    tenant_id: str = "default"
    hold_id: str = field(default_factory=lambda: f"bph_{uuid4().hex[:12]}")
    status: InstallmentHoldStatus | str = InstallmentHoldStatus.ACTIVE
    created_at: str = field(default_factory=_utc_now_iso)
    resolved_at: str | None = None
    resolution_note: str = ""

    def __post_init__(self) -> None:
        self.borrower_id = self.borrower_id.strip()
        if not self.borrower_id:
            raise ValueError("borrower_id must not be empty")
        self.merchant_id = self.merchant_id.strip() or "unknown"
        self.principal_amount = max(0.0, float(self.principal_amount))
        if not isinstance(self.status, InstallmentHoldStatus):
            self.status = InstallmentHoldStatus(str(self.status).lower())
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "borrower_id": self.borrower_id,
            "merchant_id": self.merchant_id,
            "event_id": self.event_id,
            "principal_amount": round(self.principal_amount, 2),
            "reason": self.reason,
            "tenant_id": self.tenant_id,
            "status": InstallmentHoldStatus(self.status).value,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "resolution_note": self.resolution_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> InstallmentPlanHold:
        return cls(
            hold_id=str(payload.get("hold_id") or f"bph_{uuid4().hex[:12]}"),
            borrower_id=str(payload["borrower_id"]),
            merchant_id=str(payload.get("merchant_id", "unknown")),
            event_id=str(payload.get("event_id", "")),
            principal_amount=float(payload.get("principal_amount", 0.0)),
            reason=str(payload.get("reason", "")),
            tenant_id=str(payload.get("tenant_id") or "default"),
            status=InstallmentHoldStatus(str(payload.get("status", "active")).lower()),
            created_at=str(payload.get("created_at") or _utc_now_iso()),
            resolved_at=payload.get("resolved_at"),
            resolution_note=str(payload.get("resolution_note", "")),
        )


@dataclass(slots=True)
class BnplAssessment:
    """Calibrated BNPL stacking & first-payment default risk assessment."""

    event_id: str
    borrower_id: str
    merchant_id: str
    plan_type: BnplPlanType | str
    principal_amount: float
    risk_score: float
    risk_level: BnplRiskLevel | str
    action: BnplDefenseAction | str
    signals: list[BnplRiskSignal] = field(default_factory=list)
    hold_id: str | None = None
    case_id: str | None = None
    tenant_id: str = "default"
    assessment_id: str = field(default_factory=lambda: f"bna_{uuid4().hex[:12]}")
    assessed_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.plan_type, BnplPlanType):
            self.plan_type = BnplPlanType(str(self.plan_type).lower())
        if not isinstance(self.risk_level, BnplRiskLevel):
            self.risk_level = BnplRiskLevel(str(self.risk_level).lower())
        if not isinstance(self.action, BnplDefenseAction):
            self.action = BnplDefenseAction(str(self.action).lower())
        self.risk_score = round(_clamp(self.risk_score), 4)
        self.principal_amount = max(0.0, float(self.principal_amount))
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "event_id": self.event_id,
            "borrower_id": self.borrower_id,
            "merchant_id": self.merchant_id,
            "plan_type": BnplPlanType(self.plan_type).value,
            "principal_amount": round(self.principal_amount, 2),
            "risk_score": self.risk_score,
            "risk_level": BnplRiskLevel(self.risk_level).value,
            "action": BnplDefenseAction(self.action).value,
            "signals": [s.to_dict() for s in self.signals],
            "hold_id": self.hold_id,
            "case_id": self.case_id,
            "tenant_id": self.tenant_id,
            "assessed_at": self.assessed_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BnplAssessment:
        return cls(
            assessment_id=str(payload.get("assessment_id") or f"bna_{uuid4().hex[:12]}"),
            event_id=str(payload["event_id"]),
            borrower_id=str(payload["borrower_id"]),
            merchant_id=str(payload.get("merchant_id", "unknown")),
            plan_type=BnplPlanType(str(payload.get("plan_type", "pay_in_4")).lower()),
            principal_amount=float(payload.get("principal_amount", 0.0)),
            risk_score=float(payload["risk_score"]),
            risk_level=BnplRiskLevel(str(payload["risk_level"]).lower()),
            action=BnplDefenseAction(str(payload["action"]).lower()),
            signals=[BnplRiskSignal.from_dict(s) for s in payload.get("signals", [])],
            hold_id=payload.get("hold_id"),
            case_id=payload.get("case_id"),
            tenant_id=str(payload.get("tenant_id") or "default"),
            assessed_at=str(payload.get("assessed_at") or _utc_now_iso()),
            metadata=dict(payload.get("metadata", {})),
        )


class LoanStackingAnalyzer:
    """Detects cross-merchant BNPL loan stacking and debt-to-limit velocity spikes."""

    def __init__(
        self,
        *,
        window_seconds: int = 86400,
        min_distinct_merchants: int = 3,
        limit_utilization_ratio: float = 0.85,
    ) -> None:
        self.window_seconds = max(60, int(window_seconds))
        self.min_distinct_merchants = max(2, int(min_distinct_merchants))
        self.limit_utilization_ratio = _clamp(limit_utilization_ratio, 0.2, 2.0)

    def analyze(
        self,
        event: BnplApplicationEvent,
        history: list[BnplApplicationEvent],
        *,
        reference_time: datetime,
    ) -> list[BnplRiskSignal]:
        signals: list[BnplRiskSignal] = []
        recent_borrower = [
            item
            for item in history
            if item.borrower_id == event.borrower_id
            and item.tenant_id == event.tenant_id
            and 0.0
            <= (reference_time - _parse_iso(item.timestamp)).total_seconds()
            <= self.window_seconds
        ]

        distinct_merchants = {item.merchant_id for item in recent_borrower} | {event.merchant_id}
        if len(distinct_merchants) >= self.min_distinct_merchants:
            severity = _clamp(0.68 + 0.08 * (len(distinct_merchants) - self.min_distinct_merchants))
            signals.append(
                BnplRiskSignal(
                    signal_type=BnplSignalType.CROSS_MERCHANT_LOAN_STACKING,
                    severity=severity,
                    detail=(
                        f"Borrower '{event.borrower_id}' opened BNPL plans across "
                        f"{len(distinct_merchants)} distinct merchants within "
                        f"{self.window_seconds}s"
                    ),
                    evidence={
                        "distinct_merchants": len(distinct_merchants),
                        "window_seconds": self.window_seconds,
                    },
                )
            )

        cumulative_principal = sum(item.principal_amount for item in recent_borrower) + (
            event.principal_amount
        )
        utilization = cumulative_principal / event.credit_limit
        if utilization >= self.limit_utilization_ratio:
            severity = _clamp(0.55 + 0.25 * min(1.5, utilization - self.limit_utilization_ratio))
            signals.append(
                BnplRiskSignal(
                    signal_type=BnplSignalType.DEBT_TO_LIMIT_VELOCITY_SPIKE,
                    severity=severity,
                    detail=(
                        f"Borrower '{event.borrower_id}' reached {utilization:.0%} of "
                        f"credit limit (${cumulative_principal:.2f}/${event.credit_limit:.2f})"
                    ),
                    evidence={
                        "cumulative_principal": round(cumulative_principal, 2),
                        "credit_limit": round(event.credit_limit, 2),
                        "utilization_ratio": round(utilization, 4),
                    },
                )
            )

        return signals


class FirstPaymentDefaultAnalyzer:
    """Detects synthetic-borrower FPD rings and prior first-payment default history."""

    def __init__(
        self,
        *,
        window_seconds: int = 86400,
        min_ring_borrowers: int = 3,
    ) -> None:
        self.window_seconds = max(60, int(window_seconds))
        self.min_ring_borrowers = max(2, int(min_ring_borrowers))

    def analyze(
        self,
        event: BnplApplicationEvent,
        history: list[BnplApplicationEvent],
        *,
        fpd_identifiers: set[str],
        reference_time: datetime,
    ) -> list[BnplRiskSignal]:
        signals: list[BnplRiskSignal] = []

        matched_ids = [
            ident
            for ident in (event.borrower_id, event.device_id, event.card_hash)
            if ident and ident in fpd_identifiers
        ]
        if event.prior_fpd_flag or matched_ids:
            signals.append(
                BnplRiskSignal(
                    signal_type=BnplSignalType.PRIOR_FIRST_PAYMENT_DEFAULT,
                    severity=0.88,
                    detail=(
                        f"Borrower '{event.borrower_id}' or linked instrument has prior "
                        "first-payment default (FPD) history"
                    ),
                    evidence={
                        "prior_fpd_flag": event.prior_fpd_flag,
                        "matched_fpd_identifiers": matched_ids,
                    },
                )
            )

        if event.device_id or event.ip_address or event.card_hash:
            linked_borrowers = {event.borrower_id}
            for item in history:
                if item.tenant_id != event.tenant_id:
                    continue
                age = (reference_time - _parse_iso(item.timestamp)).total_seconds()
                if not (0.0 <= age <= self.window_seconds):
                    continue
                shared_device = bool(event.device_id and item.device_id == event.device_id)
                shared_ip = bool(event.ip_address and item.ip_address == event.ip_address)
                shared_card = bool(event.card_hash and item.card_hash == event.card_hash)
                if shared_device or shared_ip or shared_card:
                    linked_borrowers.add(item.borrower_id)

            if len(linked_borrowers) >= self.min_ring_borrowers:
                severity = _clamp(0.76 + 0.06 * (len(linked_borrowers) - self.min_ring_borrowers))
                signals.append(
                    BnplRiskSignal(
                        signal_type=BnplSignalType.SYNTHETIC_FPD_RING,
                        severity=severity,
                        detail=(
                            f"{len(linked_borrowers)} distinct borrower accounts share "
                            "device/IP/card telemetry within BNPL window"
                        ),
                        evidence={
                            "linked_borrowers": len(linked_borrowers),
                            "device_id": event.device_id,
                            "ip_address": event.ip_address,
                        },
                    )
                )

        return signals


HIGH_RESALE_CATEGORIES: frozenset[str] = frozenset(
    {"electronics", "luxury", "jewelry", "gift_cards", "sneakers", "watches"}
)


class ResalableGoodsAnalyzer:
    """Detects high-ticket resalable-goods BNPL bursts on fresh or thin-file accounts."""

    def __init__(
        self,
        *,
        high_ticket_amount: float = 500.0,
        new_account_max_hours: float = 72.0,
    ) -> None:
        self.high_ticket_amount = max(1.0, float(high_ticket_amount))
        self.new_account_max_hours = max(1.0, float(new_account_max_hours))

    def analyze(self, event: BnplApplicationEvent) -> list[BnplRiskSignal]:
        if (
            event.merchant_category in HIGH_RESALE_CATEGORIES
            and event.principal_amount >= self.high_ticket_amount
            and event.account_age_hours <= self.new_account_max_hours
        ):
            ticket_ratio = event.principal_amount / self.high_ticket_amount
            severity = _clamp(0.62 + 0.08 * min(3.0, ticket_ratio - 1.0))
            return [
                BnplRiskSignal(
                    signal_type=BnplSignalType.HIGH_TICKET_RESALABLE_BURST,
                    severity=severity,
                    detail=(
                        f"New account ({event.account_age_hours:.1f}h) requested "
                        f"${event.principal_amount:.2f} BNPL plan in high-resale "
                        f"category '{event.merchant_category}'"
                    ),
                    evidence={
                        "merchant_category": event.merchant_category,
                        "principal_amount": round(event.principal_amount, 2),
                        "account_age_hours": event.account_age_hours,
                    },
                )
            ]
        return []


class BnplFraudStore:
    """Thread-safe ledger of BNPL applications, assessments, holds, and FPD markers."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self.max_records = max(1, int(max_records))
        self._lock = threading.RLock()
        self._events: list[BnplApplicationEvent] = []
        self._assessments: dict[str, BnplAssessment] = {}
        self._assessment_order: list[str] = []
        self._holds: dict[str, InstallmentPlanHold] = {}
        self._hold_order: list[str] = []
        self._fpd_identifiers: set[str] = set()

    def record_event(self, event: BnplApplicationEvent) -> None:
        with self._lock:
            self._events.append(event)
            if len(self._events) > self.max_records:
                self._events = self._events[-self.max_records :]

    def recent_events(self, *, tenant_id: str | None = None) -> list[BnplApplicationEvent]:
        with self._lock:
            return [
                item for item in self._events if tenant_id is None or item.tenant_id == tenant_id
            ]

    def mark_first_payment_default(self, identifier: str) -> None:
        cleaned = identifier.strip()
        if cleaned:
            with self._lock:
                self._fpd_identifiers.add(cleaned)

    def fpd_identifiers(self) -> set[str]:
        with self._lock:
            return set(self._fpd_identifiers)

    def record_assessment(self, assessment: BnplAssessment) -> None:
        with self._lock:
            if assessment.assessment_id not in self._assessments:
                self._assessment_order.append(assessment.assessment_id)
            self._assessments[assessment.assessment_id] = assessment
            while len(self._assessment_order) > self.max_records:
                evicted = self._assessment_order.pop(0)
                self._assessments.pop(evicted, None)

    def get_assessment(self, assessment_id: str) -> BnplAssessment | None:
        with self._lock:
            return self._assessments.get(assessment_id)

    def list_assessments(
        self,
        *,
        tenant_id: str | None = None,
        borrower_id: str | None = None,
        risk_level: BnplRiskLevel | str | None = None,
        limit: int = 100,
    ) -> list[BnplAssessment]:
        lvl_filter = BnplRiskLevel(str(risk_level).lower()) if risk_level is not None else None
        with self._lock:
            items = [self._assessments[aid] for aid in reversed(self._assessment_order)]
        filtered = [
            item
            for item in items
            if (tenant_id is None or item.tenant_id == tenant_id)
            and (borrower_id is None or item.borrower_id == borrower_id)
            and (lvl_filter is None or item.risk_level == lvl_filter)
        ]
        return filtered[: max(1, int(limit))]

    def record_hold(self, hold: InstallmentPlanHold) -> None:
        with self._lock:
            if hold.hold_id not in self._holds:
                self._hold_order.append(hold.hold_id)
            self._holds[hold.hold_id] = hold
            while len(self._hold_order) > self.max_records:
                evicted = self._hold_order.pop(0)
                self._holds.pop(evicted, None)

    def get_hold(self, hold_id: str) -> InstallmentPlanHold | None:
        with self._lock:
            return self._holds.get(hold_id)

    def list_holds(
        self,
        *,
        tenant_id: str | None = None,
        borrower_id: str | None = None,
        status: InstallmentHoldStatus | str | None = None,
        limit: int = 100,
    ) -> list[InstallmentPlanHold]:
        st_filter = InstallmentHoldStatus(str(status).lower()) if status is not None else None
        with self._lock:
            items = [self._holds[hid] for hid in reversed(self._hold_order)]
        filtered = [
            item
            for item in items
            if (tenant_id is None or item.tenant_id == tenant_id)
            and (borrower_id is None or item.borrower_id == borrower_id)
            and (st_filter is None or item.status == st_filter)
        ]
        return filtered[: max(1, int(limit))]

    def summary(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            assessments = [
                item
                for item in self._assessments.values()
                if tenant_id is None or item.tenant_id == tenant_id
            ]
            holds = [
                item
                for item in self._holds.values()
                if tenant_id is None or item.tenant_id == tenant_id
            ]
            fpd_count = len(self._fpd_identifiers)
        by_level = {lvl.value: 0 for lvl in BnplRiskLevel}
        by_action = {act.value: 0 for act in BnplDefenseAction}
        protected = 0.0
        for item in assessments:
            by_level[BnplRiskLevel(item.risk_level).value] += 1
            by_action[BnplDefenseAction(item.action).value] += 1
            if item.action in {
                BnplDefenseAction.HOLD_INSTALLMENT_PLAN,
                BnplDefenseAction.DECLINE_AND_ESCALATE,
            }:
                protected += item.principal_amount
        holds_by_status = {st.value: 0 for st in InstallmentHoldStatus}
        for hold in holds:
            holds_by_status[InstallmentHoldStatus(hold.status).value] += 1
        return {
            "total_assessments": len(assessments),
            "total_holds": len(holds),
            "active_holds": holds_by_status[InstallmentHoldStatus.ACTIVE.value],
            "fpd_markers_count": fpd_count,
            "protected_principal_amount": round(protected, 2),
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
                "fpd_identifiers": sorted(self._fpd_identifiers),
            }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BnplFraudStore:
        store = cls(max_records=int(payload.get("max_records", 5000)))
        for raw_ev in payload.get("events", []):
            store.record_event(BnplApplicationEvent.from_dict(raw_ev))
        for raw_ass in payload.get("assessments", []):
            store.record_assessment(BnplAssessment.from_dict(raw_ass))
        for raw_hold in payload.get("holds", []):
            store.record_hold(InstallmentPlanHold.from_dict(raw_hold))
        for ident in payload.get("fpd_identifiers", []):
            store.mark_first_payment_default(str(ident))
        return store

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> BnplFraudStore:
        source = Path(path)
        if not source.exists():
            return cls()
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


class BnplFraudDefenseEngine:
    """Orchestrates BNPL stacking/FPD detection, holds, CaseManager escalation, and EventBus."""

    def __init__(
        self,
        *,
        store: BnplFraudStore | None = None,
        case_manager: CaseManager | None = None,
        event_bus: EventBus | None = None,
        stacking_analyzer: LoanStackingAnalyzer | None = None,
        fpd_analyzer: FirstPaymentDefaultAnalyzer | None = None,
        resale_analyzer: ResalableGoodsAnalyzer | None = None,
    ) -> None:
        self.store = store or BnplFraudStore()
        self.case_manager = case_manager
        self.event_bus = event_bus
        self.stacking_analyzer = stacking_analyzer or LoanStackingAnalyzer()
        self.fpd_analyzer = fpd_analyzer or FirstPaymentDefaultAnalyzer()
        self.resale_analyzer = resale_analyzer or ResalableGoodsAnalyzer()

    @staticmethod
    def _combine_scores(signals: list[BnplRiskSignal]) -> float:
        if not signals:
            return 0.05
        complement = 1.0
        for sig in signals:
            complement *= 1.0 - _clamp(sig.severity)
        return round(_clamp(1.0 - complement), 4)

    @staticmethod
    def _route_risk_and_action(
        risk_score: float,
        signals: list[BnplRiskSignal],
    ) -> tuple[BnplRiskLevel, BnplDefenseAction]:
        signal_types = {s.signal_type for s in signals}
        if risk_score >= 0.85 or BnplSignalType.PRIOR_FIRST_PAYMENT_DEFAULT in signal_types:
            return BnplRiskLevel.CRITICAL, BnplDefenseAction.DECLINE_AND_ESCALATE
        if risk_score >= 0.65:
            return BnplRiskLevel.HIGH, BnplDefenseAction.HOLD_INSTALLMENT_PLAN
        if risk_score >= 0.45:
            return BnplRiskLevel.MEDIUM, BnplDefenseAction.STEP_UP_INCOME_VERIFICATION
        if risk_score >= 0.25:
            return BnplRiskLevel.MEDIUM, BnplDefenseAction.REQUIRE_HIGHER_DOWN_PAYMENT
        return BnplRiskLevel.LOW, BnplDefenseAction.APPROVE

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

    def evaluate_application(
        self,
        event: BnplApplicationEvent,
        *,
        reference_time: datetime | None = None,
    ) -> BnplAssessment:
        now = reference_time or _parse_iso(event.timestamp)
        history = self.store.recent_events(tenant_id=event.tenant_id)

        signals: list[BnplRiskSignal] = []
        signals.extend(self.stacking_analyzer.analyze(event, history, reference_time=now))
        signals.extend(
            self.fpd_analyzer.analyze(
                event,
                history,
                fpd_identifiers=self.store.fpd_identifiers(),
                reference_time=now,
            )
        )
        signals.extend(self.resale_analyzer.analyze(event))

        risk_score = self._combine_scores(signals)
        risk_level, action = self._route_risk_and_action(risk_score, signals)

        hold_id: str | None = None
        if action in {
            BnplDefenseAction.HOLD_INSTALLMENT_PLAN,
            BnplDefenseAction.DECLINE_AND_ESCALATE,
        }:
            hold = InstallmentPlanHold(
                borrower_id=event.borrower_id,
                merchant_id=event.merchant_id,
                event_id=event.event_id,
                principal_amount=event.principal_amount,
                reason="; ".join(s.detail for s in signals) or "High BNPL stacking/FPD risk",
                tenant_id=event.tenant_id,
            )
            self.store.record_hold(hold)
            hold_id = hold.hold_id
            self._publish(
                EventType.BNPL_PLAN_HELD,
                tenant_id=event.tenant_id,
                payload=hold.to_dict(),
            )

        case_id: str | None = None
        if self.case_manager is not None and risk_level in {
            BnplRiskLevel.HIGH,
            BnplRiskLevel.CRITICAL,
        }:
            priority = (
                CasePriority.CRITICAL if risk_level is BnplRiskLevel.CRITICAL else CasePriority.HIGH
            )
            case = self.case_manager.create_case(
                transaction_id=f"bnpl:{event.event_id}",
                amount=event.principal_amount,
                fraud_score=risk_score,
                priority=priority,
                tenant_id=event.tenant_id,
                metadata={
                    "source": "bnpl_fraud_defense_engine",
                    "borrower_id": event.borrower_id,
                    "merchant_id": event.merchant_id,
                    "plan_type": BnplPlanType(event.plan_type).value,
                    "hold_id": hold_id,
                    "signals": [BnplSignalType(s.signal_type).value for s in signals],
                },
            )
            case_id = case.case_id

        assessment = BnplAssessment(
            event_id=event.event_id,
            borrower_id=event.borrower_id,
            merchant_id=event.merchant_id,
            plan_type=event.plan_type,
            principal_amount=event.principal_amount,
            risk_score=risk_score,
            risk_level=risk_level,
            action=action,
            signals=signals,
            hold_id=hold_id,
            case_id=case_id,
            tenant_id=event.tenant_id,
            metadata={
                "merchant_category": event.merchant_category,
                "installment_count": event.installment_count,
            },
        )
        self.store.record_event(event)
        self.store.record_assessment(assessment)

        self._publish(
            EventType.BNPL_APPLICATION_EVALUATED,
            tenant_id=event.tenant_id,
            payload=assessment.to_dict(),
        )
        if risk_level in {BnplRiskLevel.HIGH, BnplRiskLevel.CRITICAL}:
            self._publish(
                EventType.BNPL_ABUSE_DETECTED,
                tenant_id=event.tenant_id,
                payload=assessment.to_dict(),
            )
        return assessment

    def resolve_hold(
        self,
        hold_id: str,
        *,
        outcome: InstallmentHoldStatus | str,
        note: str = "",
    ) -> InstallmentPlanHold:
        target = InstallmentHoldStatus(str(outcome).lower())
        if target is InstallmentHoldStatus.ACTIVE:
            raise ValueError("Resolution outcome must be 'released' or 'confirmed_fpd_cancelled'")
        hold = self.store.get_hold(hold_id)
        if hold is None:
            raise KeyError(f"Installment plan hold '{hold_id}' not found")
        hold.status = target
        hold.resolved_at = _utc_now_iso()
        hold.resolution_note = note.strip()
        if target is InstallmentHoldStatus.CONFIRMED_FPD_CANCELLED:
            self.store.mark_first_payment_default(hold.borrower_id)
        self._publish(
            EventType.BNPL_HOLD_RESOLVED,
            tenant_id=hold.tenant_id,
            payload=hold.to_dict(),
        )
        return hold
