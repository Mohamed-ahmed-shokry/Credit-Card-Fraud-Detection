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


@dataclass(slots=True)
class CardTestingSignal:
    """Individual card-testing or BIN enumeration risk signal."""

    signal_type: CardTestingSignalType | str
    severity: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal_type, CardTestingSignalType):
            self.signal_type = CardTestingSignalType(str(self.signal_type).lower())
        self.severity = round(_clamp(self.severity), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_type": CardTestingSignalType(self.signal_type).value,
            "severity": self.severity,
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CardTestingSignal:
        return cls(
            signal_type=CardTestingSignalType(str(payload["signal_type"]).lower()),
            severity=float(payload.get("severity", 0.0)),
            detail=str(payload.get("detail", "")),
            evidence=dict(payload.get("evidence", {})),
        )


@dataclass(slots=True)
class BinThrottleRule:
    """Reversible BIN or IP throttle rule applied during a card-testing attack."""

    target_type: str
    target_value: str
    reason: str
    tenant_id: str = "default"
    throttle_id: str = field(default_factory=lambda: f"thr_{uuid4().hex[:12]}")
    status: ThrottleStatus | str = ThrottleStatus.ACTIVE
    duration_minutes: int = 60
    created_at: str = field(default_factory=_utc_now_iso)
    lifted_at: str | None = None
    lift_note: str = ""

    def __post_init__(self) -> None:
        self.target_type = self.target_type.strip().lower()
        self.target_value = self.target_value.strip()
        if self.target_type not in {"bin", "ip", "merchant"} or not self.target_value:
            raise ValueError("target_type must be 'bin', 'ip', or 'merchant' with non-empty value")
        if not isinstance(self.status, ThrottleStatus):
            self.status = ThrottleStatus(str(self.status).lower())
        self.duration_minutes = max(1, int(self.duration_minutes))

    def to_dict(self) -> dict[str, Any]:
        return {
            "throttle_id": self.throttle_id,
            "target_type": self.target_type,
            "target_value": self.target_value,
            "reason": self.reason,
            "tenant_id": self.tenant_id,
            "status": ThrottleStatus(self.status).value,
            "duration_minutes": self.duration_minutes,
            "created_at": self.created_at,
            "lifted_at": self.lifted_at,
            "lift_note": self.lift_note,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BinThrottleRule:
        return cls(
            throttle_id=str(payload.get("throttle_id", f"thr_{uuid4().hex[:12]}")),
            target_type=str(payload["target_type"]),
            target_value=str(payload["target_value"]),
            reason=str(payload.get("reason", "")),
            tenant_id=str(payload.get("tenant_id", "default")),
            status=ThrottleStatus(str(payload.get("status", "active")).lower()),
            duration_minutes=int(payload.get("duration_minutes", 60)),
            created_at=str(payload.get("created_at", _utc_now_iso())),
            lifted_at=str(payload["lifted_at"]) if payload.get("lifted_at") is not None else None,
            lift_note=str(payload.get("lift_note", "")),
        )


@dataclass(slots=True)
class CardTestingAssessment:
    """Calibrated card-testing risk assessment and mitigation recommendation."""

    probe_id: str
    card_hash: str
    bin_prefix: str
    merchant_id: str
    ip_address: str
    amount: float
    risk_score: float
    risk_level: CardTestingRiskLevel | str
    action: CardTestingAction | str
    tenant_id: str = "default"
    assessment_id: str = field(default_factory=lambda: f"cta_{uuid4().hex[:12]}")
    signals: list[CardTestingSignal] = field(default_factory=list)
    throttle_id: str | None = None
    case_id: str | None = None
    assessed_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.risk_score = round(_clamp(self.risk_score), 4)
        if not isinstance(self.risk_level, CardTestingRiskLevel):
            self.risk_level = CardTestingRiskLevel(str(self.risk_level).lower())
        if not isinstance(self.action, CardTestingAction):
            self.action = CardTestingAction(str(self.action).lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "probe_id": self.probe_id,
            "card_hash": self.card_hash,
            "bin_prefix": self.bin_prefix,
            "merchant_id": self.merchant_id,
            "ip_address": self.ip_address,
            "amount": self.amount,
            "risk_score": self.risk_score,
            "risk_level": CardTestingRiskLevel(self.risk_level).value,
            "action": CardTestingAction(self.action).value,
            "tenant_id": self.tenant_id,
            "signals": [sig.to_dict() for sig in self.signals],
            "throttle_id": self.throttle_id,
            "case_id": self.case_id,
            "assessed_at": self.assessed_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CardTestingAssessment:
        return cls(
            assessment_id=str(payload.get("assessment_id", f"cta_{uuid4().hex[:12]}")),
            probe_id=str(payload["probe_id"]),
            card_hash=str(payload["card_hash"]),
            bin_prefix=str(payload["bin_prefix"]),
            merchant_id=str(payload["merchant_id"]),
            ip_address=str(payload["ip_address"]),
            amount=float(payload["amount"]),
            risk_score=float(payload["risk_score"]),
            risk_level=CardTestingRiskLevel(str(payload["risk_level"]).lower()),
            action=CardTestingAction(str(payload["action"]).lower()),
            tenant_id=str(payload.get("tenant_id", "default")),
            signals=[CardTestingSignal.from_dict(item) for item in payload.get("signals", [])],
            throttle_id=(
                str(payload["throttle_id"]) if payload.get("throttle_id") is not None else None
            ),
            case_id=str(payload["case_id"]) if payload.get("case_id") is not None else None,
            assessed_at=str(payload.get("assessed_at", _utc_now_iso())),
            metadata=dict(payload.get("metadata", {})),
        )


def _probes_in_window(
    event: AuthProbeEvent,
    recent_probes: list[AuthProbeEvent],
    window_seconds: int,
) -> list[AuthProbeEvent]:
    now_dt = _parse_iso(event.attempted_at)
    matched: list[AuthProbeEvent] = []
    for prev in recent_probes:
        if prev.probe_id == event.probe_id:
            continue
        delta = (now_dt - _parse_iso(prev.attempted_at)).total_seconds()
        if 0.0 <= delta <= window_seconds:
            matched.append(prev)
    return matched


class MicroAuthStormAnalyzer:
    """Detects sub-dollar micro-authorization bursts and $0 verification abuse."""

    def __init__(
        self,
        *,
        window_seconds: int = 300,
        micro_amount_ceiling: float = 2.0,
        micro_burst_threshold: int = 3,
        zero_dollar_threshold: int = 3,
    ) -> None:
        self.window_seconds = max(10, int(window_seconds))
        self.micro_amount_ceiling = max(0.01, float(micro_amount_ceiling))
        self.micro_burst_threshold = max(2, int(micro_burst_threshold))
        self.zero_dollar_threshold = max(2, int(zero_dollar_threshold))

    def analyze(
        self,
        event: AuthProbeEvent,
        recent_probes: list[AuthProbeEvent],
    ) -> list[CardTestingSignal]:
        window = _probes_in_window(event, recent_probes, self.window_seconds)
        same_source = [
            p
            for p in window
            if p.ip_address == event.ip_address or p.merchant_id == event.merchant_id
        ]
        all_source = [*same_source, event]
        signals: list[CardTestingSignal] = []

        zero_count = sum(1 for p in all_source if p.amount == 0.0)
        if event.amount == 0.0 and zero_count >= self.zero_dollar_threshold:
            severity = 0.85 if zero_count >= self.zero_dollar_threshold * 2 else 0.65
            signals.append(
                CardTestingSignal(
                    signal_type=CardTestingSignalType.ZERO_DOLLAR_VERIFICATION_ABUSE,
                    severity=severity,
                    detail=f"Detected {zero_count} zero-dollar verification probes in window.",
                    evidence={"zero_dollar_count": zero_count, "ip_address": event.ip_address},
                )
            )

        micro_count = sum(1 for p in all_source if 0.0 < p.amount <= self.micro_amount_ceiling)
        if (
            0.0 < event.amount <= self.micro_amount_ceiling
            and micro_count >= self.micro_burst_threshold
        ):
            severity = 0.85 if micro_count >= self.micro_burst_threshold * 2 else 0.65
            signals.append(
                CardTestingSignal(
                    signal_type=CardTestingSignalType.MICRO_AUTH_STORM,
                    severity=severity,
                    detail=(
                        f"Detected {micro_count} micro-authorization probes "
                        f"(<= {self.micro_amount_ceiling:.2f}) in window."
                    ),
                    evidence={"micro_probe_count": micro_count, "amount": event.amount},
                )
            )

        return signals


class BinEnumerationAnalyzer:
    """Detects sequential multi-PAN BIN sweeps and rapid multi-card gateway stuffing."""

    def __init__(
        self,
        *,
        window_seconds: int = 300,
        bin_distinct_cards_threshold: int = 3,
        gateway_distinct_cards_threshold: int = 4,
    ) -> None:
        self.window_seconds = max(10, int(window_seconds))
        self.bin_distinct_cards_threshold = max(2, int(bin_distinct_cards_threshold))
        self.gateway_distinct_cards_threshold = max(2, int(gateway_distinct_cards_threshold))

    def analyze(
        self,
        event: AuthProbeEvent,
        recent_probes: list[AuthProbeEvent],
    ) -> list[CardTestingSignal]:
        window = _probes_in_window(event, recent_probes, self.window_seconds)
        signals: list[CardTestingSignal] = []

        bin_key = event.bin_prefix[:6]
        same_bin_cards = {p.card_hash for p in [*window, event] if p.bin_prefix[:6] == bin_key}
        if len(same_bin_cards) >= self.bin_distinct_cards_threshold:
            severity = 0.9 if len(same_bin_cards) >= self.bin_distinct_cards_threshold * 2 else 0.72
            signals.append(
                CardTestingSignal(
                    signal_type=CardTestingSignalType.BIN_SEQUENTIAL_SWEEP,
                    severity=severity,
                    detail=f"BIN {bin_key} probed across {len(same_bin_cards)} distinct cards.",
                    evidence={"bin_prefix": bin_key, "distinct_cards": len(same_bin_cards)},
                )
            )

        ip_cards = {p.card_hash for p in [*window, event] if p.ip_address == event.ip_address}
        if len(ip_cards) >= self.gateway_distinct_cards_threshold:
            severity = 0.88 if len(ip_cards) >= self.gateway_distinct_cards_threshold * 2 else 0.7
            signals.append(
                CardTestingSignal(
                    signal_type=CardTestingSignalType.GATEWAY_STUFFING_VELOCITY,
                    severity=severity,
                    detail=f"IP {event.ip_address} probed {len(ip_cards)} distinct cards.",
                    evidence={"ip_address": event.ip_address, "distinct_cards": len(ip_cards)},
                )
            )

        return signals


_CREDENTIAL_DECLINES = frozenset(
    {AuthOutcome.DECLINED_CVV, AuthOutcome.DECLINED_EXPIRY, AuthOutcome.DECLINED_AVS}
)


class DeclineBruteForceAnalyzer:
    """Detects CVV/expiry/AVS brute-force bursts and abnormal decline-ratio spikes."""

    def __init__(
        self,
        *,
        window_seconds: int = 300,
        credential_decline_threshold: int = 3,
        min_attempts_for_ratio: int = 4,
        decline_ratio_threshold: float = 0.75,
    ) -> None:
        self.window_seconds = max(10, int(window_seconds))
        self.credential_decline_threshold = max(2, int(credential_decline_threshold))
        self.min_attempts_for_ratio = max(2, int(min_attempts_for_ratio))
        self.decline_ratio_threshold = _clamp(decline_ratio_threshold, 0.1, 1.0)

    def analyze(
        self,
        event: AuthProbeEvent,
        recent_probes: list[AuthProbeEvent],
    ) -> list[CardTestingSignal]:
        window = _probes_in_window(event, recent_probes, self.window_seconds)
        same_ip = [p for p in [*window, event] if p.ip_address == event.ip_address]
        signals: list[CardTestingSignal] = []

        cred_declines = sum(1 for p in same_ip if p.outcome in _CREDENTIAL_DECLINES)
        if (
            event.outcome in _CREDENTIAL_DECLINES
            and cred_declines >= self.credential_decline_threshold
        ):
            severity = 0.88 if cred_declines >= self.credential_decline_threshold * 2 else 0.72
            signals.append(
                CardTestingSignal(
                    signal_type=CardTestingSignalType.CVV_EXPIRY_BRUTE_FORCE,
                    severity=severity,
                    detail=f"Detected {cred_declines} CVV/expiry/AVS declines.",
                    evidence={"credential_declines": cred_declines, "ip_address": event.ip_address},
                )
            )

        if len(same_ip) >= self.min_attempts_for_ratio:
            declined = sum(1 for p in same_ip if p.outcome != AuthOutcome.APPROVED)
            ratio = declined / len(same_ip)
            if ratio >= self.decline_ratio_threshold:
                severity = 0.8 if ratio >= 0.9 else 0.6
                signals.append(
                    CardTestingSignal(
                        signal_type=CardTestingSignalType.DECLINE_RATIO_SPIKE,
                        severity=severity,
                        detail=f"Decline ratio {ratio:.0%} across {len(same_ip)} attempts.",
                        evidence={
                            "attempts": len(same_ip),
                            "declined": declined,
                            "decline_ratio": round(ratio, 4),
                        },
                    )
                )

        return signals
