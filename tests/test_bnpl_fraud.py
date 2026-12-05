"""Unit tests for the BNPL & Installment Stacking / FPD Defense Engine (Phase 63)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fraud_detection.bnpl_fraud import (
    BnplApplicationEvent,
    BnplAssessment,
    BnplDefenseAction,
    BnplFraudDefenseEngine,
    BnplFraudStore,
    BnplPlanType,
    BnplRiskLevel,
    BnplRiskSignal,
    BnplSignalType,
    FirstPaymentDefaultAnalyzer,
    InstallmentHoldStatus,
    InstallmentPlanHold,
    LoanStackingAnalyzer,
    ResalableGoodsAnalyzer,
    _parse_iso,
)
from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType


def test_bnpl_domain_models_validation_and_roundtrip() -> None:
    naive = _parse_iso("2026-12-05T01:00:00")
    assert naive.tzinfo is not None

    with pytest.raises(ValueError, match="borrower_id"):
        BnplApplicationEvent(borrower_id="  ", merchant_id="m1", principal_amount=100.0)
    with pytest.raises(ValueError, match="merchant_id"):
        BnplApplicationEvent(borrower_id="b1", merchant_id=" ", principal_amount=100.0)
    with pytest.raises(ValueError, match="principal_amount"):
        BnplApplicationEvent(borrower_id="b1", merchant_id="m1", principal_amount=0.0)

    ev = BnplApplicationEvent(
        borrower_id="bor_1",
        merchant_id="merch_elec",
        principal_amount=450.0,
        plan_type="pay_in_4",
        merchant_category="Electronics",
        device_id="dev_1",
        ip_address="198.51.100.5",
        card_hash="card_abc",
        account_age_hours=12.0,
        credit_limit=1000.0,
    )
    ev2 = BnplApplicationEvent.from_dict(ev.to_dict())
    assert ev2.borrower_id == "bor_1"
    assert ev2.plan_type is BnplPlanType.PAY_IN_4
    assert ev2.merchant_category == "electronics"

    sig = BnplRiskSignal(
        signal_type="cross_merchant_loan_stacking",
        severity=1.4,
        detail="Stacked 4 merchants",
        evidence={"merchants": 4},
    )
    assert sig.severity == 1.0
    assert BnplRiskSignal.from_dict(sig.to_dict()).signal_type is (
        BnplSignalType.CROSS_MERCHANT_LOAN_STACKING
    )

    with pytest.raises(ValueError, match="borrower_id"):
        InstallmentPlanHold(
            borrower_id="", merchant_id="m1", event_id="e1", principal_amount=100.0, reason="r"
        )
    hold = InstallmentPlanHold(
        borrower_id="bor_1",
        merchant_id="merch_elec",
        event_id=ev.event_id,
        principal_amount=450.0,
        reason="stacking",
        status="active",
    )
    hold2 = InstallmentPlanHold.from_dict(hold.to_dict())
    assert hold2.status is InstallmentHoldStatus.ACTIVE

    ass = BnplAssessment(
        event_id=ev.event_id,
        borrower_id="bor_1",
        merchant_id="merch_elec",
        plan_type="pay_in_4",
        principal_amount=450.0,
        risk_score=0.82,
        risk_level="high",
        action="hold_installment_plan",
        signals=[sig],
        hold_id=hold.hold_id,
    )
    ass2 = BnplAssessment.from_dict(ass.to_dict())
    assert ass2.risk_level is BnplRiskLevel.HIGH
    assert ass2.action is BnplDefenseAction.HOLD_INSTALLMENT_PLAN
    assert len(ass2.signals) == 1


def test_bnpl_analyzers_detect_all_five_signal_types() -> None:
    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    old_ts = (now - timedelta(days=3)).isoformat()
    recent_ts = (now - timedelta(hours=1)).isoformat()

    stacker = LoanStackingAnalyzer(min_distinct_merchants=3, limit_utilization_ratio=0.85)
    history = [
        BnplApplicationEvent(
            borrower_id="b_stack",
            merchant_id="m_1",
            principal_amount=500.0,
            credit_limit=1200.0,
            timestamp=recent_ts,
        ),
        BnplApplicationEvent(
            borrower_id="b_stack",
            merchant_id="m_2",
            principal_amount=400.0,
            credit_limit=1200.0,
            timestamp=recent_ts,
        ),
        BnplApplicationEvent(
            borrower_id="b_stack",
            merchant_id="m_old",
            principal_amount=300.0,
            credit_limit=1200.0,
            timestamp=old_ts,
        ),
    ]
    cur = BnplApplicationEvent(
        borrower_id="b_stack",
        merchant_id="m_3",
        principal_amount=300.0,
        credit_limit=1200.0,
        timestamp=now.isoformat(),
    )
    stack_sigs = stacker.analyze(cur, history, reference_time=now)
    types = {s.signal_type for s in stack_sigs}
    assert BnplSignalType.CROSS_MERCHANT_LOAN_STACKING in types
    assert BnplSignalType.DEBT_TO_LIMIT_VELOCITY_SPIKE in types

    fpd = FirstPaymentDefaultAnalyzer(min_ring_borrowers=3)
    ring_hist = [
        BnplApplicationEvent(
            borrower_id="b_ring_1",
            merchant_id="m_1",
            principal_amount=200.0,
            device_id="dev_ring",
            timestamp=recent_ts,
        ),
        BnplApplicationEvent(
            borrower_id="b_ring_2",
            merchant_id="m_2",
            principal_amount=200.0,
            device_id="dev_ring",
            timestamp=recent_ts,
        ),
        BnplApplicationEvent(
            borrower_id="b_other_tenant",
            merchant_id="m_2",
            principal_amount=200.0,
            device_id="dev_ring",
            tenant_id="other",
            timestamp=recent_ts,
        ),
        BnplApplicationEvent(
            borrower_id="b_old_ring",
            merchant_id="m_2",
            principal_amount=200.0,
            device_id="dev_ring",
            timestamp=old_ts,
        ),
    ]
    ring_cur = BnplApplicationEvent(
        borrower_id="b_ring_3",
        merchant_id="m_3",
        principal_amount=250.0,
        device_id="dev_ring",
        prior_fpd_flag=True,
        timestamp=now.isoformat(),
    )
    fpd_sigs = fpd.analyze(ring_cur, ring_hist, fpd_identifiers={"dev_ring"}, reference_time=now)
    fpd_types = {s.signal_type for s in fpd_sigs}
    assert BnplSignalType.PRIOR_FIRST_PAYMENT_DEFAULT in fpd_types
    assert BnplSignalType.SYNTHETIC_FPD_RING in fpd_types

    # Clean event without device/IP/card produces no FPD signals
    clean = BnplApplicationEvent(borrower_id="b_clean", merchant_id="m_1", principal_amount=50.0)
    assert fpd.analyze(clean, [], fpd_identifiers=set(), reference_time=now) == []

    resale = ResalableGoodsAnalyzer(high_ticket_amount=500.0, new_account_max_hours=72.0)
    burst = BnplApplicationEvent(
        borrower_id="b_new",
        merchant_id="m_lux",
        principal_amount=950.0,
        merchant_category="luxury",
        account_age_hours=6.0,
    )
    resale_sigs = resale.analyze(burst)
    assert len(resale_sigs) == 1
    assert resale_sigs[0].signal_type is BnplSignalType.HIGH_TICKET_RESALABLE_BURST
    assert resale.analyze(clean) == []


def test_bnpl_store_eviction_persistence_and_filters(tmp_path: Path) -> None:
    store = BnplFraudStore(max_records=2)
    for i in range(3):
        ev = BnplApplicationEvent(
            borrower_id=f"b_{i}",
            merchant_id=f"m_{i}",
            principal_amount=100.0 + i,
            tenant_id="t1" if i < 2 else "t2",
        )
        store.record_event(ev)
        ass = BnplAssessment(
            event_id=ev.event_id,
            borrower_id=ev.borrower_id,
            merchant_id=ev.merchant_id,
            plan_type=BnplPlanType.PAY_IN_4,
            principal_amount=ev.principal_amount,
            risk_score=0.8 if i == 2 else 0.1,
            risk_level=BnplRiskLevel.HIGH if i == 2 else BnplRiskLevel.LOW,
            action=(
                BnplDefenseAction.HOLD_INSTALLMENT_PLAN if i == 2 else BnplDefenseAction.APPROVE
            ),
            tenant_id=ev.tenant_id,
        )
        store.record_assessment(ass)
        hold = InstallmentPlanHold(
            borrower_id=ev.borrower_id,
            merchant_id=ev.merchant_id,
            event_id=ev.event_id,
            principal_amount=ev.principal_amount,
            reason="test",
            tenant_id=ev.tenant_id,
        )
        store.record_hold(hold)
    store.mark_first_payment_default("b_fpd")
    store.mark_first_payment_default("   ")

    assert len(store.recent_events()) == 2
    assert len(store.list_assessments(limit=10)) == 2
    assert len(store.list_assessments(tenant_id="t2", risk_level=BnplRiskLevel.HIGH)) == 1
    assert len(store.list_holds(tenant_id="t2", status=InstallmentHoldStatus.ACTIVE)) == 1
    assert "b_fpd" in store.fpd_identifiers()

    target = tmp_path / "bnpl_store.json"
    store.save(target)
    reloaded = BnplFraudStore.load(target)
    assert reloaded.summary()["total_assessments"] == 2
    assert reloaded.summary()["fpd_markers_count"] == 1
    assert BnplFraudStore.load(tmp_path / "missing.json").summary()["total_assessments"] == 0


def test_bnpl_defense_engine_holds_cases_and_event_bus() -> None:
    bus = EventBus()
    case_mgr = CaseManager()
    seen: list[EventType] = []
    bus.subscribe(lambda ev: seen.append(ev.event_type))

    engine = BnplFraudDefenseEngine(case_manager=case_mgr, event_bus=bus)

    # 1. Low-risk application -> APPROVE
    low = engine.evaluate_application(
        BnplApplicationEvent(
            borrower_id="b_good",
            merchant_id="m_1",
            principal_amount=120.0,
            credit_limit=2000.0,
            tenant_id="t_bnpl",
        )
    )
    assert low.risk_level is BnplRiskLevel.LOW
    assert low.action is BnplDefenseAction.APPROVE
    assert low.hold_id is None
    assert low.case_id is None

    # 2. High-risk resalable goods burst on new account -> HOLD_INSTALLMENT_PLAN + Case
    high = engine.evaluate_application(
        BnplApplicationEvent(
            borrower_id="b_high",
            merchant_id="m_elec",
            principal_amount=750.0,
            merchant_category="electronics",
            account_age_hours=4.0,
            credit_limit=2000.0,
            tenant_id="t_bnpl",
        )
    )
    assert high.risk_level is BnplRiskLevel.HIGH
    assert high.action is BnplDefenseAction.HOLD_INSTALLMENT_PLAN
    assert high.hold_id is not None
    assert high.case_id is not None

    # 3. Resolve hold as CONFIRMED_FPD_CANCELLED -> marks borrower FPD
    resolved = engine.resolve_hold(
        high.hold_id,
        outcome=InstallmentHoldStatus.CONFIRMED_FPD_CANCELLED,
        note="Confirmed first-payment default",
    )
    assert resolved.status is InstallmentHoldStatus.CONFIRMED_FPD_CANCELLED
    assert "b_high" in engine.store.fpd_identifiers()

    # 4. Repeat application from b_high -> PRIOR_FIRST_PAYMENT_DEFAULT -> CRITICAL / DECLINE
    crit = engine.evaluate_application(
        BnplApplicationEvent(
            borrower_id="b_high",
            merchant_id="m_other",
            principal_amount=200.0,
            tenant_id="t_bnpl",
        )
    )
    assert crit.risk_level is BnplRiskLevel.CRITICAL
    assert crit.action is BnplDefenseAction.DECLINE_AND_ESCALATE
    assert crit.hold_id is not None

    # Release the second hold
    rel2 = engine.resolve_hold(crit.hold_id, outcome="released", note="manual override")
    assert rel2.status is InstallmentHoldStatus.RELEASED

    # Verify EventBus lifecycle events
    assert EventType.BNPL_APPLICATION_EVALUATED in seen
    assert EventType.BNPL_ABUSE_DETECTED in seen
    assert EventType.BNPL_PLAN_HELD in seen
    assert EventType.BNPL_HOLD_RESOLVED in seen

    # Verify medium routing branches directly
    assert engine.route_risk_and_action(0.50, []) == (
        BnplRiskLevel.MEDIUM,
        BnplDefenseAction.STEP_UP_INCOME_VERIFICATION,
    )
    assert engine.route_risk_and_action(0.30, []) == (
        BnplRiskLevel.MEDIUM,
        BnplDefenseAction.REQUIRE_HIGHER_DOWN_PAYMENT,
    )

    # Error branches on resolve_hold
    with pytest.raises(ValueError, match="Resolution outcome"):
        engine.resolve_hold(high.hold_id, outcome="active")
    with pytest.raises(KeyError, match="not found"):
        engine.resolve_hold("bph_missing", outcome="released")

    # Summary checks
    summary = engine.store.summary(tenant_id="t_bnpl")
    assert summary["total_assessments"] == 3
    assert summary["total_holds"] == 2
    assert summary["protected_principal_amount"] == 950.0
