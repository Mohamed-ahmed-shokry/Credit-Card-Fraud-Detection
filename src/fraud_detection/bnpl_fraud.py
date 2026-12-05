"""Buy Now Pay Later (BNPL) & Installment Stacking / First-Payment Default Defense Engine.

In-process, zero-dependency defense engine that detects cross-merchant BNPL loan
stacking, synthetic-borrower first-payment default (FPD) rings, prior FPD history,
debt-to-limit velocity spikes, and high-ticket resalable-goods bursts on new accounts.
Places reversible installment plan holds, escalates high-risk cases to ``CaseManager``,
and streams domain lifecycle events to ``EventBus``.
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
