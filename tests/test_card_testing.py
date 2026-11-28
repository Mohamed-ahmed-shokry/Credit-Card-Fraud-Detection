"""Unit tests for Phase 59 Real-Time Card-Testing & BIN Enumeration Defense Engine."""

from __future__ import annotations

import pytest

from fraud_detection.card_testing import (
    AuthOutcome,
    AuthProbeEvent,
    BinThrottleRule,
    CardTestingAction,
    CardTestingAssessment,
    CardTestingRiskLevel,
    CardTestingSignal,
    CardTestingSignalType,
    ThrottleStatus,
    _clamp,
    _parse_iso,
)


def test_card_testing_helpers_and_enums() -> None:
    assert _clamp(-1.0) == 0.0
    assert _clamp(2.0) == 1.0
    assert _clamp(0.55) == 0.55
    naive = _parse_iso("2026-11-28T12:00:00")
    assert naive.tzinfo is not None
    assert _parse_iso("2026-11-28T12:00:00+00:00") == naive
    assert CardTestingSignalType.BIN_SEQUENTIAL_SWEEP == "bin_sequential_sweep"
    assert CardTestingRiskLevel.CRITICAL == "critical"
    assert CardTestingAction.BLOCK_IP_OR_BIN == "block_ip_or_bin"
    assert AuthOutcome.DECLINED_CVV == "declined_cvv"
    assert ThrottleStatus.ACTIVE == "active"


def test_auth_probe_event_validation_and_roundtrip() -> None:
    ev = AuthProbeEvent(
        card_hash=" card_abc ",
        bin_prefix=" 411111999999 ",
        merchant_id=" m_shop_1 ",
        ip_address=" 198.51.100.10 ",
        amount=0.50,
        currency=" eur ",
        outcome="declined_cvv",
        device_id=" ",
        tenant_id=" ",
        metadata={"gateway": "stripe"},
    )
    assert ev.card_hash == "card_abc"
    assert ev.bin_prefix == "41111199"
    assert ev.merchant_id == "m_shop_1"
    assert ev.ip_address == "198.51.100.10"
    assert ev.currency == "EUR"
    assert ev.outcome is AuthOutcome.DECLINED_CVV
    assert ev.device_id is None
    assert ev.tenant_id == "default"
    assert AuthProbeEvent.from_dict(ev.to_dict()) == ev

    with pytest.raises(ValueError, match="must not be empty"):
        AuthProbeEvent(
            card_hash=" ",
            bin_prefix="411111",
            merchant_id="m1",
            ip_address="1.2.3.4",
            amount=1.0,
        )
    with pytest.raises(ValueError, match="non-negative"):
        AuthProbeEvent(
            card_hash="c1",
            bin_prefix="411111",
            merchant_id="m1",
            ip_address="1.2.3.4",
            amount=-1.0,
        )


def test_signal_throttle_and_assessment_roundtrip() -> None:
    sig = CardTestingSignal(
        signal_type="micro_auth_storm",
        severity=1.5,
        detail="Micro-auth burst",
        evidence={"count": 6},
    )
    assert sig.signal_type is CardTestingSignalType.MICRO_AUTH_STORM
    assert sig.severity == 1.0
    assert CardTestingSignal.from_dict(sig.to_dict()) == sig

    rule = BinThrottleRule(
        target_type="BIN",
        target_value="411111",
        reason="BIN sweep",
        status="active",
        duration_minutes=0,
    )
    assert rule.target_type == "bin"
    assert rule.status is ThrottleStatus.ACTIVE
    assert rule.duration_minutes == 1
    assert BinThrottleRule.from_dict(rule.to_dict()) == rule

    with pytest.raises(ValueError, match="target_type must be"):
        BinThrottleRule(target_type="invalid", target_value="x", reason="bad")

    assessment = CardTestingAssessment(
        probe_id="prb_1",
        card_hash="c1",
        bin_prefix="411111",
        merchant_id="m1",
        ip_address="198.51.100.10",
        amount=0.5,
        risk_score=0.91,
        risk_level="critical",
        action="block_and_escalate",
        signals=[sig],
        throttle_id=rule.throttle_id,
        case_id="case_1",
    )
    assert assessment.risk_level is CardTestingRiskLevel.CRITICAL
    assert assessment.action is CardTestingAction.BLOCK_AND_ESCALATE
    assert CardTestingAssessment.from_dict(assessment.to_dict()) == assessment
