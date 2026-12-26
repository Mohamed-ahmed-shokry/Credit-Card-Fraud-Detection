"""Gift Card, Stored-Value & Prepaid Cash-Out Fraud Defense Engine.

In-process, zero-dependency defense engine that detects bulk e-gift laundering,
reload-velocity stacking, balance-check enumeration/PIN brute-forcing, mismatched
purchaser/recipient draining, rapid redeem-after-purchase cash-out, and prior
confirmed gift-card fraud markers. Places reversible card freezes, escalates
high-risk cases to ``CaseManager``, and streams domain lifecycle events to ``EventBus``.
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
