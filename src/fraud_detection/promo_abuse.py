"""Promo, Referral & Loyalty Points Abuse Defense Engine.

Detects multi-account coupon farming, self-referral rings, loyalty point
liquidation bursts, voucher velocity spikes, and new-account bonus harvesting,
applies reversible loyalty wallet freezes, and escalates high-risk abuse to
CaseManager and EventBus.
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
