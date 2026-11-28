"""Real-Time Card-Testing & BIN Enumeration Defense Engine.

Detects automated card-testing storms (sub-dollar micro-authorization probes,
$0 card-on-file verification abuse, sequential PAN/BIN sweeps, CVV/expiry/AVS
brute-force bursts, merchant gateway stuffing, and decline-ratio spikes),
applies reversible BIN/IP throttle rules, and escalates attacks to CaseManager
and EventBus.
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


class CardTestingSignalType(StrEnum):
    """Distinct card-testing and BIN enumeration attack signals."""

    MICRO_AUTH_STORM = "micro_auth_storm"
    ZERO_DOLLAR_VERIFICATION_ABUSE = "zero_dollar_verification_abuse"
    BIN_SEQUENTIAL_SWEEP = "bin_sequential_sweep"
    GATEWAY_STUFFING_VELOCITY = "gateway_stuffing_velocity"
    CVV_EXPIRY_BRUTE_FORCE = "cvv_expiry_brute_force"
    DECLINE_RATIO_SPIKE = "decline_ratio_spike"


class CardTestingRiskLevel(StrEnum):
    """Calibrated risk tier for an authorization probe evaluation."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class CardTestingAction(StrEnum):
    """Automated gateway defense actions for card-testing mitigation."""

    ALLOW = "allow"
    CHALLENGE_CAPTCHA_3DS = "challenge_captcha_3ds"
    RATE_LIMIT_GATEWAY = "rate_limit_gateway"
    BLOCK_IP_OR_BIN = "block_ip_or_bin"
    BLOCK_AND_ESCALATE = "block_and_escalate"


class AuthOutcome(StrEnum):
    """Card network authorization response outcome for a probe attempt."""

    APPROVED = "approved"
    DECLINED_CVV = "declined_cvv"
    DECLINED_EXPIRY = "declined_expiry"
    DECLINED_AVS = "declined_avs"
    DECLINED_INSUFFICIENT_FUNDS = "declined_insufficient_funds"
    DECLINED_DO_NOT_HONOR = "declined_do_not_honor"
    DECLINED_OTHER = "declined_other"


class ThrottleStatus(StrEnum):
    """Lifecycle states of a reversible BIN or IP throttle rule."""

    ACTIVE = "active"
    LIFTED = "lifted"


@dataclass(slots=True)
class AuthProbeEvent:
    """Inbound card authorization probe for real-time card-testing evaluation."""

    card_hash: str
    bin_prefix: str
    merchant_id: str
    ip_address: str
    amount: float
    currency: str = "USD"
    outcome: AuthOutcome | str = AuthOutcome.APPROVED
    device_id: str | None = None
    tenant_id: str = "default"
    probe_id: str = field(default_factory=lambda: f"prb_{uuid4().hex[:12]}")
    attempted_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.card_hash = self.card_hash.strip()
        self.bin_prefix = self.bin_prefix.strip()[:8]
        self.merchant_id = self.merchant_id.strip()
        self.ip_address = self.ip_address.strip()
        if not self.card_hash or not self.bin_prefix or not self.merchant_id or not self.ip_address:
            raise ValueError("card_hash, bin_prefix, merchant_id, and ip_address must not be empty")
        self.amount = float(self.amount)
        if self.amount < 0.0:
            raise ValueError("amount must be non-negative")
        self.currency = self.currency.strip().upper() or "USD"
        if not isinstance(self.outcome, AuthOutcome):
            self.outcome = AuthOutcome(str(self.outcome).lower())
        if self.device_id is not None:
            self.device_id = self.device_id.strip() or None
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "card_hash": self.card_hash,
            "bin_prefix": self.bin_prefix,
            "merchant_id": self.merchant_id,
            "ip_address": self.ip_address,
            "amount": self.amount,
            "currency": self.currency,
            "outcome": AuthOutcome(self.outcome).value,
            "device_id": self.device_id,
            "tenant_id": self.tenant_id,
            "attempted_at": self.attempted_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AuthProbeEvent:
        return cls(
            probe_id=str(payload.get("probe_id", f"prb_{uuid4().hex[:12]}")),
            card_hash=str(payload["card_hash"]),
            bin_prefix=str(payload["bin_prefix"]),
            merchant_id=str(payload["merchant_id"]),
            ip_address=str(payload["ip_address"]),
            amount=float(payload["amount"]),
            currency=str(payload.get("currency", "USD")),
            outcome=AuthOutcome(str(payload.get("outcome", "approved")).lower()),
            device_id=(str(payload["device_id"]) if payload.get("device_id") is not None else None),
            tenant_id=str(payload.get("tenant_id", "default")),
            attempted_at=str(payload.get("attempted_at", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )
