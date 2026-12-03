"""Promo, Referral & Loyalty Points Abuse Defense Engine.

Detects multi-account coupon farming, self-referral rings, loyalty point
liquidation bursts, voucher velocity spikes, and new-account bonus harvesting,
applies reversible loyalty wallet freezes, and escalates high-risk abuse to
CaseManager and EventBus.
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
