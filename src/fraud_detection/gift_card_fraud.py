"""Gift Card, Stored-Value & Prepaid Cash-Out Fraud Defense Engine.

In-process, zero-dependency defense engine that detects bulk e-gift laundering,
reload-velocity stacking, balance-check enumeration/PIN brute-forcing, mismatched
purchaser/recipient draining, rapid redeem-after-purchase cash-out, and prior
confirmed gift-card fraud markers. Places reversible card freezes, escalates
high-risk cases to ``CaseManager``, and streams domain lifecycle events to ``EventBus``.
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
