"""Real-Time Card-Testing & BIN Enumeration Defense Engine.

Detects automated card-testing storms (sub-dollar micro-authorization probes,
$0 card-on-file verification abuse, sequential PAN/BIN sweeps, CVV/expiry/AVS
brute-force bursts, merchant gateway stuffing, and decline-ratio spikes),
applies reversible BIN/IP throttle rules, and escalates attacks to CaseManager
and EventBus.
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

from fraud_detection.cases import CaseManager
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


class CardTestingStore:
    """Thread-safe ledger of authorization probes, assessments, and BIN/IP throttles."""

    def __init__(self, *, max_records: int = 5000) -> None:
        self.max_records = max(1, int(max_records))
        self._lock = threading.RLock()
        self._probes: list[AuthProbeEvent] = []
        self._assessments: dict[str, CardTestingAssessment] = {}
        self._assessment_order: list[str] = []
        self._throttles: dict[str, BinThrottleRule] = {}
        self._throttle_order: list[str] = []

    def record_probe(self, event: AuthProbeEvent) -> None:
        with self._lock:
            self._probes.append(event)
            if len(self._probes) > self.max_records:
                self._probes = self._probes[-self.max_records :]

    def recent_probes(self, *, tenant_id: str | None = None) -> list[AuthProbeEvent]:
        with self._lock:
            return [
                item for item in self._probes if tenant_id is None or item.tenant_id == tenant_id
            ]

    def record_assessment(self, assessment: CardTestingAssessment) -> None:
        with self._lock:
            if assessment.assessment_id not in self._assessments:
                self._assessment_order.append(assessment.assessment_id)
            self._assessments[assessment.assessment_id] = assessment
            while len(self._assessment_order) > self.max_records:
                evicted = self._assessment_order.pop(0)
                self._assessments.pop(evicted, None)

    def get_assessment(self, assessment_id: str) -> CardTestingAssessment | None:
        with self._lock:
            return self._assessments.get(assessment_id)

    def list_assessments(
        self,
        *,
        tenant_id: str | None = None,
        merchant_id: str | None = None,
        bin_prefix: str | None = None,
        risk_level: CardTestingRiskLevel | str | None = None,
        limit: int = 100,
    ) -> list[CardTestingAssessment]:
        level_filter = (
            CardTestingRiskLevel(str(risk_level).lower()) if risk_level is not None else None
        )
        with self._lock:
            items = [self._assessments[aid] for aid in reversed(self._assessment_order)]
        filtered = [
            item
            for item in items
            if (tenant_id is None or item.tenant_id == tenant_id)
            and (merchant_id is None or item.merchant_id == merchant_id)
            and (bin_prefix is None or item.bin_prefix.startswith(bin_prefix))
            and (level_filter is None or item.risk_level == level_filter)
        ]
        return filtered[: max(1, int(limit))]

    def record_throttle(self, rule: BinThrottleRule) -> None:
        with self._lock:
            if rule.throttle_id not in self._throttles:
                self._throttle_order.append(rule.throttle_id)
            self._throttles[rule.throttle_id] = rule
            while len(self._throttle_order) > self.max_records:
                evicted = self._throttle_order.pop(0)
                self._throttles.pop(evicted, None)

    def get_throttle(self, throttle_id: str) -> BinThrottleRule | None:
        with self._lock:
            return self._throttles.get(throttle_id)

    def list_throttles(
        self,
        *,
        tenant_id: str | None = None,
        target_type: str | None = None,
        status: ThrottleStatus | str | None = None,
        limit: int = 100,
    ) -> list[BinThrottleRule]:
        status_filter = ThrottleStatus(str(status).lower()) if status is not None else None
        tt_filter = target_type.strip().lower() if target_type is not None else None
        with self._lock:
            items = [self._throttles[tid] for tid in reversed(self._throttle_order)]
        filtered = [
            item
            for item in items
            if (tenant_id is None or item.tenant_id == tenant_id)
            and (tt_filter is None or item.target_type == tt_filter)
            and (status_filter is None or item.status == status_filter)
        ]
        return filtered[: max(1, int(limit))]

    def find_active_throttle(
        self,
        *,
        bin_prefix: str,
        ip_address: str,
        merchant_id: str,
        tenant_id: str,
    ) -> BinThrottleRule | None:
        bin_key = bin_prefix[:6]
        with self._lock:
            for tid in reversed(self._throttle_order):
                rule = self._throttles[tid]
                if rule.status != ThrottleStatus.ACTIVE or rule.tenant_id != tenant_id:
                    continue
                if (
                    (rule.target_type == "bin" and rule.target_value == bin_key)
                    or (rule.target_type == "ip" and rule.target_value == ip_address)
                    or (rule.target_type == "merchant" and rule.target_value == merchant_id)
                ):
                    return rule
        return None

    def summary(self, *, tenant_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            assessments = [
                self._assessments[aid]
                for aid in self._assessment_order
                if tenant_id is None or self._assessments[aid].tenant_id == tenant_id
            ]
            throttles = [
                self._throttles[tid]
                for tid in self._throttle_order
                if tenant_id is None or self._throttles[tid].tenant_id == tenant_id
            ]
        by_level: dict[str, int] = {lvl.value: 0 for lvl in CardTestingRiskLevel}
        by_action: dict[str, int] = {act.value: 0 for act in CardTestingAction}
        for item in assessments:
            by_level[CardTestingRiskLevel(item.risk_level).value] += 1
            by_action[CardTestingAction(item.action).value] += 1
        throttles_by_status: dict[str, int] = {st.value: 0 for st in ThrottleStatus}
        for rule in throttles:
            throttles_by_status[ThrottleStatus(rule.status).value] += 1
        return {
            "total_assessments": len(assessments),
            "by_risk_level": by_level,
            "by_action": by_action,
            "total_throttles": len(throttles),
            "throttles_by_status": throttles_by_status,
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "max_records": self.max_records,
                "probes": [p.to_dict() for p in self._probes],
                "assessments": [self._assessments[aid].to_dict() for aid in self._assessment_order],
                "throttles": [self._throttles[tid].to_dict() for tid in self._throttle_order],
            }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> CardTestingStore:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(max_records=int(data.get("max_records", 5000)))
        for item in data.get("probes", []):
            store.record_probe(AuthProbeEvent.from_dict(item))
        for item in data.get("assessments", []):
            store.record_assessment(CardTestingAssessment.from_dict(item))
        for item in data.get("throttles", []):
            store.record_throttle(BinThrottleRule.from_dict(item))
        return store


class CardTestingDefenseEngine:
    """Orchestrates card-testing detection, BIN/IP throttling, cases, and EventBus events."""

    def __init__(
        self,
        *,
        store: CardTestingStore | None = None,
        micro_analyzer: MicroAuthStormAnalyzer | None = None,
        bin_analyzer: BinEnumerationAnalyzer | None = None,
        decline_analyzer: DeclineBruteForceAnalyzer | None = None,
        case_manager: CaseManager | None = None,
        event_bus: EventBus | None = None,
        challenge_threshold: float = 0.30,
        rate_limit_threshold: float = 0.55,
        block_threshold: float = 0.72,
        escalate_threshold: float = 0.85,
        default_throttle_minutes: int = 60,
    ) -> None:
        self.store = store or CardTestingStore()
        self.micro_analyzer = micro_analyzer or MicroAuthStormAnalyzer()
        self.bin_analyzer = bin_analyzer or BinEnumerationAnalyzer()
        self.decline_analyzer = decline_analyzer or DeclineBruteForceAnalyzer()
        self.case_manager = case_manager
        self.event_bus = event_bus
        self.challenge_threshold = _clamp(challenge_threshold)
        self.rate_limit_threshold = _clamp(rate_limit_threshold)
        self.block_threshold = _clamp(block_threshold)
        self.escalate_threshold = _clamp(escalate_threshold)
        self.default_throttle_minutes = max(1, int(default_throttle_minutes))
        self._lock = threading.RLock()

    def _emit_event(
        self,
        event_type: EventType,
        *,
        tenant_id: str,
        payload: dict[str, Any],
    ) -> None:
        if self.event_bus is None:
            return
        self.event_bus.publish(
            FraudDomainEvent(
                event_type=event_type,
                tenant_id=tenant_id,
                payload=payload,
            )
        )

    def _score_signals(self, signals: list[CardTestingSignal]) -> float:
        if not signals:
            return 0.0
        residual = 1.0
        for sig in signals:
            residual *= 1.0 - _clamp(sig.severity)
        return round(_clamp(1.0 - residual), 4)

    def _route_score(self, score: float) -> tuple[CardTestingRiskLevel, CardTestingAction]:
        if score >= self.escalate_threshold:
            return CardTestingRiskLevel.CRITICAL, CardTestingAction.BLOCK_AND_ESCALATE
        if score >= self.block_threshold:
            return CardTestingRiskLevel.HIGH, CardTestingAction.BLOCK_IP_OR_BIN
        if score >= self.rate_limit_threshold:
            return CardTestingRiskLevel.HIGH, CardTestingAction.RATE_LIMIT_GATEWAY
        if score >= self.challenge_threshold:
            return CardTestingRiskLevel.MEDIUM, CardTestingAction.CHALLENGE_CAPTCHA_3DS
        return CardTestingRiskLevel.LOW, CardTestingAction.ALLOW

    def _escalate_case(
        self,
        *,
        event: AuthProbeEvent,
        score: float,
        signals: list[CardTestingSignal],
    ) -> str | None:
        if self.case_manager is None:
            return None
        created = self.case_manager.create_case(
            transaction_id=f"card_testing:{event.probe_id}",
            fraud_score=score,
            tenant_id=event.tenant_id,
            metadata={
                "source": "card_testing_defense_engine",
                "bin_prefix": event.bin_prefix,
                "merchant_id": event.merchant_id,
                "ip_address": event.ip_address,
                "signals": [CardTestingSignalType(s.signal_type).value for s in signals],
            },
        )
        return created.case_id

    def evaluate_probe(self, event: AuthProbeEvent) -> CardTestingAssessment:
        """Evaluate an inbound authorization probe for card-testing and BIN enumeration."""
        with self._lock:
            existing_throttle = self.store.find_active_throttle(
                bin_prefix=event.bin_prefix,
                ip_address=event.ip_address,
                merchant_id=event.merchant_id,
                tenant_id=event.tenant_id,
            )
            recent = self.store.recent_probes(tenant_id=event.tenant_id)
            signals = [
                *self.micro_analyzer.analyze(event, recent),
                *self.bin_analyzer.analyze(event, recent),
                *self.decline_analyzer.analyze(event, recent),
            ]
            score = self._score_signals(signals)
            if existing_throttle is not None:
                score = max(score, 0.90)
            risk_level, action = self._route_score(score)

            throttle_id: str | None = (
                existing_throttle.throttle_id if existing_throttle is not None else None
            )
            newly_applied_throttle: BinThrottleRule | None = None
            if existing_throttle is None and action in {
                CardTestingAction.BLOCK_IP_OR_BIN,
                CardTestingAction.BLOCK_AND_ESCALATE,
            }:
                sig_types = {CardTestingSignalType(s.signal_type) for s in signals}
                target_type = (
                    "bin" if CardTestingSignalType.BIN_SEQUENTIAL_SWEEP in sig_types else "ip"
                )
                target_val = event.bin_prefix[:6] if target_type == "bin" else event.ip_address
                rule = BinThrottleRule(
                    target_type=target_type,
                    target_value=target_val,
                    reason=f"Auto-throttled {target_type} ({action.value}, score={score:.2f})",
                    tenant_id=event.tenant_id,
                    duration_minutes=self.default_throttle_minutes,
                )
                self.store.record_throttle(rule)
                throttle_id = rule.throttle_id
                newly_applied_throttle = rule

            case_id: str | None = None
            if risk_level in {CardTestingRiskLevel.HIGH, CardTestingRiskLevel.CRITICAL}:
                case_id = self._escalate_case(event=event, score=score, signals=signals)

            assessment = CardTestingAssessment(
                probe_id=event.probe_id,
                card_hash=event.card_hash,
                bin_prefix=event.bin_prefix,
                merchant_id=event.merchant_id,
                ip_address=event.ip_address,
                amount=event.amount,
                risk_score=score,
                risk_level=risk_level,
                action=action,
                tenant_id=event.tenant_id,
                signals=signals,
                throttle_id=throttle_id,
                case_id=case_id,
                metadata=dict(event.metadata),
            )
            self.store.record_probe(event)
            self.store.record_assessment(assessment)

        self._emit_event(
            EventType.CARD_TESTING_EVALUATED,
            tenant_id=event.tenant_id,
            payload=assessment.to_dict(),
        )
        if risk_level in {CardTestingRiskLevel.HIGH, CardTestingRiskLevel.CRITICAL}:
            self._emit_event(
                EventType.CARD_TESTING_ATTACK_DETECTED,
                tenant_id=event.tenant_id,
                payload=assessment.to_dict(),
            )
        if newly_applied_throttle is not None:
            self._emit_event(
                EventType.BIN_THROTTLE_APPLIED,
                tenant_id=event.tenant_id,
                payload=newly_applied_throttle.to_dict(),
            )
        return assessment

    def lift_throttle(self, throttle_id: str, *, note: str = "") -> BinThrottleRule:
        """Lift an active BIN/IP/merchant throttle rule."""
        with self._lock:
            rule = self.store.get_throttle(throttle_id)
            if rule is None:
                raise KeyError(f"Throttle rule '{throttle_id}' not found")
            if rule.status != ThrottleStatus.ACTIVE:
                raise ValueError(f"Throttle rule '{throttle_id}' is already {rule.status}")
            rule.status = ThrottleStatus.LIFTED
            rule.lifted_at = _utc_now_iso()
            rule.lift_note = note.strip()
            self.store.record_throttle(rule)

        self._emit_event(
            EventType.BIN_THROTTLE_LIFTED,
            tenant_id=rule.tenant_id,
            payload=rule.to_dict(),
        )
        return rule
