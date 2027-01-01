"""Unit tests for the Phase 67 Refund, Return & Credit-Voucher Fraud Defense Engine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType
from fraud_detection.refund_fraud import (
    CollusionAndGhostRefundAnalyzer,
    ExcessiveReturnAnalyzer,
    PayoutMismatchAnalyzer,
    RefundActionType,
    RefundAssessment,
    RefundDefenseAction,
    RefundEvent,
    RefundFraudDefenseEngine,
    RefundFraudStore,
    RefundHoldRecord,
    RefundHoldStatus,
    RefundMethod,
    RefundRiskLevel,
    RefundRiskSignal,
    RefundSignalType,
)


def test_refund_event_validation_and_roundtrip() -> None:
    event = RefundEvent(
        account_id=" acct_1 ",
        order_id=" ord_1 ",
        merchant_id=" merch_1 ",
        refund_amount=120.5,
        original_purchase_amount=150.0,
        action_type="partial_refund",
        refund_method="store_credit",
        original_card_fingerprint="fp_orig",
        payout_card_fingerprint="fp_new",
        receipt_verified=False,
        item_returned=False,
        approving_employee_id=" emp_7 ",
        device_id=" dev_1 ",
        ip_address=" 10.0.0.1 ",
        days_since_purchase=-5.0,
        prior_fraud_flag=True,
        tenant_id="  ",
        metadata={"channel": "web"},
    )
    assert event.account_id == "acct_1"
    assert event.order_id == "ord_1"
    assert event.merchant_id == "merch_1"
    assert event.action_type is RefundActionType.PARTIAL_REFUND
    assert event.refund_method is RefundMethod.STORE_CREDIT
    assert event.approving_employee_id == "emp_7"
    assert event.device_id == "dev_1"
    assert event.ip_address == "10.0.0.1"
    assert event.days_since_purchase == 0.0
    assert event.tenant_id == "default"

    restored = RefundEvent.from_dict(event.to_dict())
    assert restored == event

    with pytest.raises(ValueError, match="account_id"):
        RefundEvent(account_id=" ", order_id="o", merchant_id="m", refund_amount=10.0)
    with pytest.raises(ValueError, match="order_id"):
        RefundEvent(account_id="a", order_id=" ", merchant_id="m", refund_amount=10.0)
    with pytest.raises(ValueError, match="merchant_id"):
        RefundEvent(account_id="a", order_id="o", merchant_id=" ", refund_amount=10.0)
    with pytest.raises(ValueError, match="refund_amount"):
        RefundEvent(account_id="a", order_id="o", merchant_id="m", refund_amount=-1.0)


def test_refund_signal_hold_and_assessment_roundtrip() -> None:
    sig = RefundRiskSignal(
        signal_type="return_to_different_card",
        severity=1.4,
        detail="Refund card mismatch",
        evidence={"mismatch": True},
    )
    assert sig.signal_type is RefundSignalType.RETURN_TO_DIFFERENT_CARD
    assert sig.severity == 1.0
    assert RefundRiskSignal.from_dict(sig.to_dict()).to_dict() == sig.to_dict()

    hold = RefundHoldRecord(
        account_id="acct_1",
        order_id="ord_1",
        merchant_id="merch_1",
        event_id="rf_1",
        refund_amount=-10.0,
        reason="High risk",
        status="active",
    )
    assert hold.refund_amount == 0.0
    assert hold.status is RefundHoldStatus.ACTIVE
    assert RefundHoldRecord.from_dict(hold.to_dict()) == hold

    assessment = RefundAssessment(
        event_id="rf_1",
        account_id="acct_1",
        order_id="ord_1",
        merchant_id="merch_1",
        action_type="full_refund",
        refund_method="different_card",
        refund_amount=200.0,
        risk_score=1.2,
        risk_level="high",
        defense_action="hold_refund",
        signals=[sig],
        hold_id=hold.hold_id,
        case_id="case_1",
    )
    assert assessment.risk_score == 1.0
    assert assessment.risk_level is RefundRiskLevel.HIGH
    assert assessment.defense_action is RefundDefenseAction.HOLD_REFUND
    assert RefundAssessment.from_dict(assessment.to_dict()).to_dict() == assessment.to_dict()


def test_excessive_return_analyzer_velocity_and_ratio() -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
    history = [
        RefundEvent(
            account_id="acct_wardrobe",
            order_id=f"ord_{i}",
            merchant_id="m1",
            refund_amount=90.0,
            original_purchase_amount=100.0,
            timestamp=(now - timedelta(days=i + 1)).isoformat(),
        )
        for i in range(3)
    ]
    current = RefundEvent(
        account_id="acct_wardrobe",
        order_id="ord_4",
        merchant_id="m1",
        refund_amount=95.0,
        original_purchase_amount=100.0,
        timestamp=now.isoformat(),
    )
    analyzer = ExcessiveReturnAnalyzer()
    signals = analyzer.analyze(current, history, reference_time=now)
    types = {s.signal_type for s in signals}
    assert RefundSignalType.EXCESSIVE_RETURN_VELOCITY in types
    assert RefundSignalType.HIGH_REFUND_TO_SPEND_RATIO in types

    clean = RefundEvent(
        account_id="acct_clean",
        order_id="ord_c",
        merchant_id="m1",
        refund_amount=20.0,
        original_purchase_amount=200.0,
        timestamp=now.isoformat(),
    )
    assert analyzer.analyze(clean, history, reference_time=now) == []


def test_payout_mismatch_analyzer_different_card_and_cycling() -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
    history = [
        RefundEvent(
            account_id="acct_a",
            order_id="o1",
            merchant_id="m1",
            refund_amount=50.0,
            device_id="dev_shared",
            ip_address="198.51.100.5",
            payout_card_fingerprint="fp_mule",
            timestamp=(now - timedelta(days=1)).isoformat(),
        ),
        RefundEvent(
            account_id="acct_b",
            order_id="o2",
            merchant_id="m1",
            refund_amount=60.0,
            device_id="dev_shared",
            ip_address="198.51.100.5",
            payout_card_fingerprint="fp_mule",
            timestamp=(now - timedelta(days=2)).isoformat(),
        ),
    ]
    current = RefundEvent(
        account_id="acct_c",
        order_id="o3",
        merchant_id="m1",
        refund_amount=75.0,
        refund_method=RefundMethod.DIFFERENT_CARD,
        original_card_fingerprint="fp_orig",
        payout_card_fingerprint="fp_mule",
        device_id="dev_shared",
        ip_address="198.51.100.5",
        timestamp=now.isoformat(),
    )
    signals = PayoutMismatchAnalyzer().analyze(current, history, reference_time=now)
    types = {s.signal_type for s in signals}
    assert RefundSignalType.RETURN_TO_DIFFERENT_CARD in types
    assert RefundSignalType.CROSS_ACCOUNT_RETURN_CYCLING in types


def test_collusion_and_ghost_refund_analyzer() -> None:
    now = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
    history = [
        RefundEvent(
            account_id="acct_col",
            order_id=f"oc_{i}",
            merchant_id="m1",
            refund_amount=100.0,
            approving_employee_id="emp_bad",
            timestamp=(now - timedelta(days=i + 1)).isoformat(),
        )
        for i in range(2)
    ]
    current = RefundEvent(
        account_id="acct_col",
        order_id="oc_3",
        merchant_id="m1",
        refund_amount=150.0,
        refund_method=RefundMethod.CASH_VOUCHER,
        receipt_verified=False,
        item_returned=False,
        approving_employee_id="emp_bad",
        timestamp=now.isoformat(),
    )
    signals = CollusionAndGhostRefundAnalyzer().analyze(
        current,
        history,
        fraud_identifiers={"acct_col"},
        reference_time=now,
    )
    types = {s.signal_type for s in signals}
    assert RefundSignalType.GHOST_NO_RECEIPT_REFUND in types
    assert RefundSignalType.EMPLOYEE_REFUND_COLLUSION in types
    assert RefundSignalType.PRIOR_REFUND_FRAUD in types


def test_store_eviction_and_json_persistence(tmp_path: Path) -> None:
    store = RefundFraudStore(max_records=10)
    for i in range(15):
        ev = RefundEvent(
            account_id=f"acct_{i}",
            order_id=f"ord_{i}",
            merchant_id="m1",
            refund_amount=10.0 + i,
            event_id=f"rf_{i}",
        )
        store.record_event(ev)
        store.record_assessment(
            RefundAssessment(
                event_id=ev.event_id,
                account_id=ev.account_id,
                order_id=ev.order_id,
                merchant_id=ev.merchant_id,
                action_type=RefundActionType.FULL_REFUND,
                refund_method=RefundMethod.ORIGINAL_CARD,
                refund_amount=ev.refund_amount,
                risk_score=0.1,
                risk_level=RefundRiskLevel.LOW,
                defense_action=RefundDefenseAction.ALLOW,
                assessment_id=f"rfa_{i}",
            )
        )
        store.record_hold(
            RefundHoldRecord(
                account_id=ev.account_id,
                order_id=ev.order_id,
                merchant_id=ev.merchant_id,
                event_id=ev.event_id,
                refund_amount=ev.refund_amount,
                reason="test",
                hold_id=f"rfh_{i}",
            )
        )
    store.mark_fraud_identifier("acct_bad")
    assert len(store.recent_events()) == 10
    assert len(store.list_holds(limit=20)) == 10
    assert "acct_bad" in store.fraud_identifiers()

    target = tmp_path / "refund_store.json"
    store.save(target)
    loaded = RefundFraudStore.load(target)
    assert loaded.summary() == store.summary()
    assert RefundFraudStore.load(tmp_path / "missing.json").summary()["total_assessments"] == 0


def test_engine_evaluate_hold_resolve_case_and_events() -> None:
    bus = EventBus()
    received: list[EventType] = []
    bus.subscribe(lambda evt: received.append(evt.event_type))

    case_manager = CaseManager()
    engine = RefundFraudDefenseEngine(case_manager=case_manager, event_bus=bus)

    # Low risk allow
    low = engine.evaluate_event(
        RefundEvent(
            account_id="acct_ok",
            order_id="ord_ok",
            merchant_id="m1",
            refund_amount=25.0,
            original_purchase_amount=100.0,
        )
    )
    assert low.risk_level is RefundRiskLevel.LOW
    assert low.defense_action is RefundDefenseAction.ALLOW
    assert low.hold_id is None

    # High/critical ghost refund with mismatch
    high = engine.evaluate_event(
        RefundEvent(
            account_id="acct_risky",
            order_id="ord_risky",
            merchant_id="m1",
            refund_amount=250.0,
            original_purchase_amount=250.0,
            refund_method=RefundMethod.DIFFERENT_CARD,
            original_card_fingerprint="fp_1",
            payout_card_fingerprint="fp_2",
            receipt_verified=False,
            item_returned=False,
        )
    )
    assert high.risk_level is RefundRiskLevel.CRITICAL
    assert high.defense_action is RefundDefenseAction.BLOCK_AND_ESCALATE
    assert high.hold_id is not None
    assert high.case_id is not None

    with pytest.raises(ValueError, match="Resolution outcome"):
        engine.resolve_hold(high.hold_id, outcome="active")
    with pytest.raises(KeyError, match="not found"):
        engine.resolve_hold("rfh_missing", outcome="released")

    resolved = engine.resolve_hold(
        high.hold_id,
        outcome="confirmed_fraud_denied",
        note="Verified phantom refund",
    )
    assert resolved.status is RefundHoldStatus.CONFIRMED_FRAUD_DENIED
    assert "acct_risky" in engine.store.fraud_identifiers()
    assert EventType.REFUND_EVALUATED in received
    assert EventType.REFUND_ABUSE_DETECTED in received
    assert EventType.REFUND_HELD in received
    assert EventType.REFUND_HOLD_RESOLVED in received

    # Medium risk routing helper check
    assert engine.route_risk_and_action(0.5, []) == (
        RefundRiskLevel.MEDIUM,
        RefundDefenseAction.MANUAL_REVIEW,
    )
    assert engine.route_risk_and_action(0.3, []) == (
        RefundRiskLevel.MEDIUM,
        RefundDefenseAction.REQUIRE_RECEIPT_VERIFICATION,
    )
    assert engine.route_risk_and_action(0.7, []) == (
        RefundRiskLevel.HIGH,
        RefundDefenseAction.HOLD_REFUND,
    )

    summary = engine.store.summary()
    assert summary["total_assessments"] == 2
    assert summary["total_holds"] == 1
    assert summary["active_holds"] == 0
    assert summary["protected_amount"] == 250.0
    assert (
        len(
            engine.store.list_holds(
                tenant_id="default",
                status=RefundHoldStatus.CONFIRMED_FRAUD_DENIED,
            )
        )
        == 1
    )
    assert len(engine.store.list_holds(tenant_id="other")) == 0
    assert (
        len(
            engine.store.list_assessments(
                tenant_id="default",
                account_id="acct_risky",
                risk_level=RefundRiskLevel.CRITICAL,
            )
        )
        == 1
    )
    assert len(engine.store.list_assessments(tenant_id="other")) == 0
    assert engine.store.summary(tenant_id="other")["total_assessments"] == 0
