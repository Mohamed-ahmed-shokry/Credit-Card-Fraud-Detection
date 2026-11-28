"""Real-Time Card-Testing & BIN Enumeration Defense Engine.

Detects automated card-testing storms (sub-dollar micro-authorization probes,
$0 card-on-file verification abuse, sequential PAN/BIN sweeps, CVV/expiry/AVS
brute-force bursts, merchant gateway stuffing, and decline-ratio spikes),
applies reversible BIN/IP throttle rules, and escalates attacks to CaseManager
and EventBus.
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
