"""Unit tests for Phase 59 Real-Time Card-Testing & BIN Enumeration Defense Engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraud_detection.card_testing import (
    AuthOutcome,
    AuthProbeEvent,
    BinEnumerationAnalyzer,
    BinThrottleRule,
    CardTestingAction,
    CardTestingAssessment,
    CardTestingDefenseEngine,
    CardTestingRiskLevel,
    CardTestingSignal,
    CardTestingSignalType,
    CardTestingStore,
    DeclineBruteForceAnalyzer,
    MicroAuthStormAnalyzer,
    ThrottleStatus,
    _clamp,
    _parse_iso,
)
from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType, FraudDomainEvent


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
    assert {s.signal_type for s in z_sigs} == {CardTestingSignalType.ZERO_DOLLAR_VERIFICATION_ABUSE}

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


def test_card_testing_store_eviction_filtering_and_persistence(tmp_path: Path) -> None:
    store = CardTestingStore(max_records=2)
    for idx in range(3):
        ev = AuthProbeEvent(
            probe_id=f"p_{idx}",
            card_hash=f"c_{idx}",
            bin_prefix=f"41111{idx}",
            merchant_id="m1",
            ip_address=f"198.51.100.{idx}",
            amount=1.0,
            tenant_id="t1" if idx < 2 else "t2",
        )
        store.record_probe(ev)
        assessment = CardTestingAssessment(
            assessment_id=f"a_{idx}",
            probe_id=ev.probe_id,
            card_hash=ev.card_hash,
            bin_prefix=ev.bin_prefix,
            merchant_id=ev.merchant_id,
            ip_address=ev.ip_address,
            amount=ev.amount,
            risk_score=0.3 * idx,
            risk_level=CardTestingRiskLevel.HIGH if idx == 2 else CardTestingRiskLevel.LOW,
            action=(CardTestingAction.BLOCK_IP_OR_BIN if idx == 2 else CardTestingAction.ALLOW),
            tenant_id=ev.tenant_id,
        )
        store.record_assessment(assessment)
        rule = BinThrottleRule(
            throttle_id=f"thr_{idx}",
            target_type="bin",
            target_value=ev.bin_prefix,
            reason="test",
            tenant_id=ev.tenant_id,
        )
        store.record_throttle(rule)

    assert len(store.recent_probes()) == 2
    assert store.get_assessment("a_0") is None
    assert store.get_assessment("a_2") is not None
    assert store.get_throttle("thr_0") is None
    assert store.get_throttle("thr_2") is not None
    assert (
        len(
            store.list_assessments(
                tenant_id="t2",
                merchant_id="m1",
                bin_prefix="411112",
                risk_level="high",
            )
        )
        == 1
    )
    assert len(store.list_throttles(tenant_id="t2", target_type="bin", status="active")) == 1

    saved = store.save(tmp_path / "card_testing_store.json")
    loaded = CardTestingStore.load(saved)
    assert loaded.summary() == store.summary()


def test_card_testing_engine_end_to_end_throttles_cases_and_events() -> None:
    events: list[FraudDomainEvent] = []
    bus = EventBus()
    for et in (
        EventType.CARD_TESTING_EVALUATED,
        EventType.CARD_TESTING_ATTACK_DETECTED,
        EventType.BIN_THROTTLE_APPLIED,
        EventType.BIN_THROTTLE_LIFTED,
    ):
        bus.subscribe(events.append, event_type=et)

    case_mgr = CaseManager()
    engine = CardTestingDefenseEngine(case_manager=case_mgr, event_bus=bus)

    # 1. Clean low-risk probe -> ALLOW
    low = engine.evaluate_probe(
        AuthProbeEvent(
            card_hash="c_clean",
            bin_prefix="400000",
            merchant_id="m_ok",
            ip_address="198.51.100.1",
            amount=125.0,
        )
    )
    assert low.risk_level is CardTestingRiskLevel.LOW
    assert low.action is CardTestingAction.ALLOW
    assert low.throttle_id is None
    assert low.case_id is None

    # 2. Trigger BIN sweep + micro-auth storm -> CRITICAL + auto BIN throttle + CaseManager
    t = "2026-11-28T12:05:00+00:00"
    for i in range(2):
        engine.evaluate_probe(
            AuthProbeEvent(
                card_hash=f"c_bin_{i}",
                bin_prefix="424242",
                merchant_id="m_target",
                ip_address="203.0.113.50",
                amount=0.50,
                outcome=AuthOutcome.DECLINED_CVV,
                attempted_at=t,
            )
        )
    attack = engine.evaluate_probe(
        AuthProbeEvent(
            card_hash="c_bin_2",
            bin_prefix="424242",
            merchant_id="m_target",
            ip_address="203.0.113.50",
            amount=0.50,
            outcome=AuthOutcome.DECLINED_CVV,
            attempted_at=t,
        )
    )
    assert attack.risk_level is CardTestingRiskLevel.CRITICAL
    assert attack.action is CardTestingAction.BLOCK_AND_ESCALATE
    assert attack.throttle_id is not None
    assert attack.case_id is not None

    # 3. Subsequent probe on same BIN hits existing active throttle immediately
    subsequent = engine.evaluate_probe(
        AuthProbeEvent(
            card_hash="c_bin_99",
            bin_prefix="424242",
            merchant_id="m_other",
            ip_address="198.51.100.77",
            amount=250.0,
            attempted_at=t,
        )
    )
    assert subsequent.throttle_id == attack.throttle_id
    assert subsequent.action is CardTestingAction.BLOCK_AND_ESCALATE

    # 4. Lift throttle & error paths
    lifted = engine.lift_throttle(attack.throttle_id, note="Attack subsided")
    assert lifted.status is ThrottleStatus.LIFTED
    assert lifted.lifted_at is not None

    with pytest.raises(ValueError, match="already"):
        engine.lift_throttle(attack.throttle_id)
    with pytest.raises(KeyError, match="not found"):
        engine.lift_throttle("thr_missing")

    # Verify all 4 EventBus event types fired
    assert {e.event_type for e in events} == {
        EventType.CARD_TESTING_EVALUATED,
        EventType.CARD_TESTING_ATTACK_DETECTED,
        EventType.BIN_THROTTLE_APPLIED,
        EventType.BIN_THROTTLE_LIFTED,
    }

    # Verify MEDIUM / CHALLENGE_CAPTCHA_3DS & HIGH / RATE_LIMIT_GATEWAY & bare engine
    bare = CardTestingDefenseEngine(
        challenge_threshold=0.30,
        rate_limit_threshold=0.60,
        block_threshold=0.72,
        escalate_threshold=0.85,
    )
    assert bare._route_score(0.40) == (  # noqa: SLF001
        CardTestingRiskLevel.MEDIUM,
        CardTestingAction.CHALLENGE_CAPTCHA_3DS,
    )
    assert bare._route_score(0.65) == (  # noqa: SLF001
        CardTestingRiskLevel.HIGH,
        CardTestingAction.RATE_LIMIT_GATEWAY,
    )
    assert bare._route_score(0.78) == (  # noqa: SLF001
        CardTestingRiskLevel.HIGH,
        CardTestingAction.BLOCK_IP_OR_BIN,
    )
    # Bare engine escalates with no case_manager/event_bus cleanly
    bare.store.record_throttle(
        BinThrottleRule(target_type="ip", target_value="203.0.113.88", reason="manual")
    )
    bare_res = bare.evaluate_probe(
        AuthProbeEvent(
            card_hash="c_bare",
            bin_prefix="511111",
            merchant_id="m_bare",
            ip_address="203.0.113.88",
            amount=10.0,
        )
    )
    assert bare_res.case_id is None
    assert bare_res.risk_level is CardTestingRiskLevel.CRITICAL
