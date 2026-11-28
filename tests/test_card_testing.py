"""Unit tests for Phase 59 Real-Time Card-Testing & BIN Enumeration Defense Engine."""

from __future__ import annotations

import pytest

from fraud_detection.card_testing import (
    AuthOutcome,
    AuthProbeEvent,
    BinEnumerationAnalyzer,
    BinThrottleRule,
    CardTestingAction,
    CardTestingAssessment,
    CardTestingRiskLevel,
    CardTestingSignal,
    CardTestingSignalType,
    DeclineBruteForceAnalyzer,
    MicroAuthStormAnalyzer,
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


def test_card_testing_analyzers_detect_all_six_signals() -> None:
    t0 = "2026-11-28T12:00:00+00:00"
    t1 = "2026-11-28T12:01:00+00:00"
    stale_t = "2026-11-28T10:00:00+00:00"

    micro_analyzer = MicroAuthStormAnalyzer()
    bin_analyzer = BinEnumerationAnalyzer()
    decline_analyzer = DeclineBruteForceAnalyzer()

    # Clean normal transaction
    normal = AuthProbeEvent(
        probe_id="p_norm",
        card_hash="c_norm",
        bin_prefix="411111",
        merchant_id="m_clean",
        ip_address="198.51.100.1",
        amount=85.0,
        attempted_at=t1,
    )
    stale = AuthProbeEvent(
        probe_id="p_stale",
        card_hash="c_stale",
        bin_prefix="411111",
        merchant_id="m_clean",
        ip_address="198.51.100.1",
        amount=0.5,
        attempted_at=stale_t,
    )
    assert micro_analyzer.analyze(normal, [normal, stale]) == []
    assert bin_analyzer.analyze(normal, [normal, stale]) == []
    assert decline_analyzer.analyze(normal, [normal, stale]) == []

    # Zero-dollar abuse (3 zero-dollar probes)
    zero_history = [
        AuthProbeEvent(
            card_hash=f"cz_{i}",
            bin_prefix="520000",
            merchant_id="m1",
            ip_address="203.0.113.5",
            amount=0.0,
            attempted_at=t0,
        )
        for i in range(2)
    ]
    zero_cur = AuthProbeEvent(
        card_hash="cz_2",
        bin_prefix="520000",
        merchant_id="m1",
        ip_address="203.0.113.5",
        amount=0.0,
        attempted_at=t1,
    )
    z_sigs = micro_analyzer.analyze(zero_cur, zero_history)
    assert {s.signal_type for s in z_sigs} == {
        CardTestingSignalType.ZERO_DOLLAR_VERIFICATION_ABUSE
    }

    # Micro-auth storm + BIN sweep + Gateway stuffing + CVV brute force + Decline ratio spike
    storm_history = [
        AuthProbeEvent(
            card_hash=f"c_{i}",
            bin_prefix="424242",
            merchant_id="m2",
            ip_address="203.0.113.9",
            amount=0.50,
            outcome=AuthOutcome.DECLINED_CVV,
            attempted_at=t0,
        )
        for i in range(3)
    ]
    storm_cur = AuthProbeEvent(
        card_hash="c_3",
        bin_prefix="424242",
        merchant_id="m2",
        ip_address="203.0.113.9",
        amount=0.50,
        outcome=AuthOutcome.DECLINED_CVV,
        attempted_at=t1,
    )
    all_sigs = [
        *micro_analyzer.analyze(storm_cur, storm_history),
        *bin_analyzer.analyze(storm_cur, storm_history),
        *decline_analyzer.analyze(storm_cur, storm_history),
    ]
    assert {s.signal_type for s in all_sigs} == {
        CardTestingSignalType.MICRO_AUTH_STORM,
        CardTestingSignalType.BIN_SEQUENTIAL_SWEEP,
        CardTestingSignalType.GATEWAY_STUFFING_VELOCITY,
        CardTestingSignalType.CVV_EXPIRY_BRUTE_FORCE,
        CardTestingSignalType.DECLINE_RATIO_SPIKE,
    }
