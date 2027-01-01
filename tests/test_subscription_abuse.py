"""Unit tests for the Phase 69 Subscription & Free-Trial Abuse Defense Engine."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType
from fraud_detection.subscription_abuse import (
    CardCyclingAnalyzer,
    ChurnAndPriorAbuseAnalyzer,
    PlanTier,
    SubscriptionAbuseDefenseEngine,
    SubscriptionAbuseStore,
    SubscriptionActionType,
    SubscriptionAssessment,
    SubscriptionDefenseAction,
    SubscriptionEvent,
    SubscriptionFreezeRecord,
    SubscriptionFreezeStatus,
    SubscriptionRiskLevel,
    SubscriptionRiskSignal,
    SubscriptionSignalType,
    TrialFarmingAnalyzer,
    _canonical_email,
)


def test_canonical_email_normalization() -> None:
    assert _canonical_email("User.Name+trial1@Gmail.com") == "username@gmail.com"
    assert _canonical_email("alice+test@example.com") == "alice@example.com"
    assert _canonical_email("not-an-email") == "not-an-email"


def test_subscription_event_validation_and_roundtrip() -> None:
    event = SubscriptionEvent(
        account_id=" acct_1 ",
        subscription_id=" sub_1 ",
        merchant_id=" merch_1 ",
        amount=29.99,
        action_type="trial_signup",
        plan_tier="pro",
        card_fingerprint=" fp_1 ",
        email=" Alice+1@Example.com ",
        device_id=" dev_1 ",
        ip_address=" 10.0.0.1 ",
        is_virtual_or_prepaid_card=True,
        rebill_failed=True,
        prior_abuse_flag=True,
        tenant_id="  ",
        metadata={"channel": "web"},
    )
    assert event.account_id == "acct_1"
    assert event.subscription_id == "sub_1"
    assert event.merchant_id == "merch_1"
    assert event.action_type is SubscriptionActionType.TRIAL_SIGNUP
    assert event.plan_tier is PlanTier.PRO
    assert event.card_fingerprint == "fp_1"
    assert event.email == "alice+1@example.com"
    assert event.tenant_id == "default"
    assert SubscriptionEvent.from_dict(event.to_dict()) == event

    with pytest.raises(ValueError, match="account_id"):
        SubscriptionEvent(account_id=" ", subscription_id="s", merchant_id="m", amount=1.0)
    with pytest.raises(ValueError, match="subscription_id"):
        SubscriptionEvent(account_id="a", subscription_id=" ", merchant_id="m", amount=1.0)
    with pytest.raises(ValueError, match="merchant_id"):
        SubscriptionEvent(account_id="a", subscription_id="s", merchant_id=" ", amount=1.0)
    with pytest.raises(ValueError, match="amount"):
        SubscriptionEvent(account_id="a", subscription_id="s", merchant_id="m", amount=-1.0)


def test_signal_freeze_and_assessment_roundtrip() -> None:
    sig = SubscriptionRiskSignal(
        signal_type="free_trial_farming",
        severity=1.4,
        detail="Trial farm detected",
        evidence={"linked": 3},
    )
    assert sig.signal_type is SubscriptionSignalType.FREE_TRIAL_FARMING
    assert sig.severity == 1.0
    assert SubscriptionRiskSignal.from_dict(sig.to_dict()).to_dict() == sig.to_dict()

    freeze = SubscriptionFreezeRecord(
        account_id="acct_1",
        subscription_id="sub_1",
        merchant_id="merch_1",
        event_id="ev_1",
        amount=-5.0,
        reason="High risk",
        status="active",
    )
    assert freeze.amount == 0.0
    assert freeze.status is SubscriptionFreezeStatus.ACTIVE
    assert SubscriptionFreezeRecord.from_dict(freeze.to_dict()) == freeze

    assessment = SubscriptionAssessment(
        event_id="ev_1",
        account_id="acct_1",
        subscription_id="sub_1",
        merchant_id="merch_1",
        action_type="trial_signup",
        plan_tier="free_trial",
        amount=0.0,
        risk_score=1.2,
        risk_level="high",
        defense_action="freeze_subscription",
        signals=[sig],
        freeze_id=freeze.freeze_id,
        case_id="case_1",
    )
    assert assessment.risk_score == 1.0
    assert assessment.risk_level is SubscriptionRiskLevel.HIGH
    assert assessment.defense_action is SubscriptionDefenseAction.FREEZE_SUBSCRIPTION
    assert SubscriptionAssessment.from_dict(assessment.to_dict()).to_dict() == assessment.to_dict()


def test_trial_farming_analyzer_and_virtual_card() -> None:
    now = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    history = [
        SubscriptionEvent(
            account_id="acct_a",
            subscription_id="sub_a",
            merchant_id="m1",
            amount=0.0,
            email="farmer+1@gmail.com",
            device_id="dev_farm",
            ip_address="198.51.100.9",
            timestamp=(now - timedelta(days=1)).isoformat(),
        ),
        SubscriptionEvent(
            account_id="acct_b",
            subscription_id="sub_b",
            merchant_id="m1",
            amount=0.0,
            email="f.armer+2@googlemail.com",
            device_id="dev_farm",
            ip_address="198.51.100.9",
            timestamp=(now - timedelta(days=2)).isoformat(),
        ),
    ]
    current = SubscriptionEvent(
        account_id="acct_c",
        subscription_id="sub_c",
        merchant_id="m1",
        amount=0.0,
        email="farmer+3@gmail.com",
        device_id="dev_farm",
        ip_address="198.51.100.9",
        is_virtual_or_prepaid_card=True,
        timestamp=now.isoformat(),
    )
    signals = TrialFarmingAnalyzer().analyze(current, history, reference_time=now)
    types = {s.signal_type for s in signals}
    assert SubscriptionSignalType.FREE_TRIAL_FARMING in types
    assert SubscriptionSignalType.VIRTUAL_PREPAID_TRIAL_ABUSE in types

    paid = SubscriptionEvent(
        account_id="acct_p",
        subscription_id="sub_p",
        merchant_id="m1",
        amount=49.0,
        action_type=SubscriptionActionType.PAID_SIGNUP,
        plan_tier=PlanTier.PRO,
        timestamp=now.isoformat(),
    )
    assert TrialFarmingAnalyzer().analyze(paid, history, reference_time=now) == []


def test_card_cycling_and_failed_rebill_analyzer() -> None:
    now = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    history = [
        SubscriptionEvent(
            account_id=f"acct_{i}",
            subscription_id=f"sub_{i}",
            merchant_id="m1",
            amount=19.0,
            card_fingerprint="fp_cycle",
            timestamp=(now - timedelta(days=1)).isoformat(),
        )
        for i in range(2)
    ] + [
        SubscriptionEvent(
            account_id="acct_fail",
            subscription_id="sub_fail",
            merchant_id="m1",
            amount=19.0,
            action_type=SubscriptionActionType.REBILL_ATTEMPT,
            rebill_failed=True,
            timestamp=(now - timedelta(hours=i + 1)).isoformat(),
        )
        for i in range(2)
    ]
    current = SubscriptionEvent(
        account_id="acct_fail",
        subscription_id="sub_fail",
        merchant_id="m1",
        amount=19.0,
        action_type=SubscriptionActionType.REBILL_ATTEMPT,
        card_fingerprint="fp_cycle",
        rebill_failed=True,
        timestamp=now.isoformat(),
    )
    signals = CardCyclingAnalyzer().analyze(current, history, reference_time=now)
    types = {s.signal_type for s in signals}
    assert SubscriptionSignalType.CARD_FINGERPRINT_CYCLING in types
    assert SubscriptionSignalType.FAILED_REBILL_VELOCITY in types


def test_churn_and_prior_abuse_analyzer() -> None:
    now = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    history = [
        SubscriptionEvent(
            account_id="acct_churn",
            subscription_id=f"sub_{i}",
            merchant_id="m1",
            amount=0.0,
            action_type=SubscriptionActionType.CANCEL,
            timestamp=(now - timedelta(days=i + 1)).isoformat(),
        )
        for i in range(2)
    ]
    current = SubscriptionEvent(
        account_id="acct_churn",
        subscription_id="sub_3",
        merchant_id="m1",
        amount=0.0,
        action_type=SubscriptionActionType.REACTIVATE,
        device_id="dev_bad",
        timestamp=now.isoformat(),
    )
    signals = ChurnAndPriorAbuseAnalyzer().analyze(
        current,
        history,
        abuse_identifiers={"dev_bad"},
        reference_time=now,
    )
    types = {s.signal_type for s in signals}
    assert SubscriptionSignalType.RAPID_CHURN_RESUBSCRIBE in types
    assert SubscriptionSignalType.PRIOR_SUBSCRIPTION_ABUSE in types


def test_store_eviction_filtering_and_persistence(tmp_path: Path) -> None:
    store = SubscriptionAbuseStore(max_records=10)
    for i in range(15):
        ev = SubscriptionEvent(
            account_id=f"acct_{i}",
            subscription_id=f"sub_{i}",
            merchant_id="m1",
            amount=10.0 + i,
            event_id=f"ev_{i}",
        )
        store.record_event(ev)
        store.record_assessment(
            SubscriptionAssessment(
                event_id=ev.event_id,
                account_id=ev.account_id,
                subscription_id=ev.subscription_id,
                merchant_id=ev.merchant_id,
                action_type=SubscriptionActionType.TRIAL_SIGNUP,
                plan_tier=PlanTier.FREE_TRIAL,
                amount=ev.amount,
                risk_score=0.1,
                risk_level=SubscriptionRiskLevel.LOW,
                defense_action=SubscriptionDefenseAction.ALLOW,
                assessment_id=f"suba_{i}",
            )
        )
        store.record_freeze(
            SubscriptionFreezeRecord(
                account_id=ev.account_id,
                subscription_id=ev.subscription_id,
                merchant_id=ev.merchant_id,
                event_id=ev.event_id,
                amount=ev.amount,
                reason="test",
                freeze_id=f"subf_{i}",
            )
        )
    store.mark_abuse_identifier("acct_marked")
    assert len(store.recent_events()) == 10
    assert len(store.list_assessments(tenant_id="default", risk_level="low", limit=20)) == 10
    assert len(store.list_freezes(tenant_id="default", status="active", limit=20)) == 10
    assert "acct_marked" in store.abuse_identifiers()

    target = tmp_path / "sub_store.json"
    store.save(target)
    loaded = SubscriptionAbuseStore.load(target)
    assert loaded.summary() == store.summary()
    assert (
        SubscriptionAbuseStore.load(tmp_path / "missing.json").summary()["total_assessments"] == 0
    )


def test_engine_evaluate_freeze_resolve_case_and_events() -> None:
    bus = EventBus()
    received: list[EventType] = []
    bus.subscribe(lambda evt: received.append(evt.event_type))

    case_manager = CaseManager()
    engine = SubscriptionAbuseDefenseEngine(case_manager=case_manager, event_bus=bus)

    low = engine.evaluate_event(
        SubscriptionEvent(
            account_id="acct_ok",
            subscription_id="sub_ok",
            merchant_id="m1",
            amount=29.0,
            action_type=SubscriptionActionType.PAID_SIGNUP,
            plan_tier=PlanTier.PRO,
        )
    )
    assert low.risk_level is SubscriptionRiskLevel.LOW
    assert low.defense_action is SubscriptionDefenseAction.ALLOW
    assert low.freeze_id is None

    high = engine.evaluate_event(
        SubscriptionEvent(
            account_id="acct_bad",
            subscription_id="sub_bad",
            merchant_id="m1",
            amount=99.0,
            action_type=SubscriptionActionType.TRIAL_SIGNUP,
            plan_tier=PlanTier.FREE_TRIAL,
            is_virtual_or_prepaid_card=True,
            prior_abuse_flag=True,
        )
    )
    assert high.risk_level is SubscriptionRiskLevel.CRITICAL
    assert high.defense_action is SubscriptionDefenseAction.BLOCK_AND_ESCALATE
    assert high.freeze_id is not None
    assert high.case_id is not None

    with pytest.raises(ValueError, match="Resolution outcome"):
        engine.resolve_freeze(high.freeze_id, outcome="active")
    with pytest.raises(KeyError, match="not found"):
        engine.resolve_freeze("subf_missing", outcome="released")

    resolved = engine.resolve_freeze(
        high.freeze_id,
        outcome="confirmed_abuse_revoked",
        note="Trial farming confirmed",
    )
    assert resolved.status is SubscriptionFreezeStatus.CONFIRMED_ABUSE_REVOKED
    assert "acct_bad" in engine.store.abuse_identifiers()
    assert EventType.SUBSCRIPTION_EVALUATED in received
    assert EventType.SUBSCRIPTION_ABUSE_DETECTED in received
    assert EventType.SUBSCRIPTION_FROZEN in received
    assert EventType.SUBSCRIPTION_FREEZE_RESOLVED in received

    assert engine.route_risk_and_action(0.7, []) == (
        SubscriptionRiskLevel.HIGH,
        SubscriptionDefenseAction.FREEZE_SUBSCRIPTION,
    )
    assert engine.route_risk_and_action(0.5, []) == (
        SubscriptionRiskLevel.MEDIUM,
        SubscriptionDefenseAction.DENY_FREE_TRIAL,
    )
    assert engine.route_risk_and_action(0.3, []) == (
        SubscriptionRiskLevel.MEDIUM,
        SubscriptionDefenseAction.REQUIRE_CARD_VERIFICATION,
    )
    assert len(engine.store.list_assessments(account_id="acct_bad")) == 1
    assert engine.store.summary()["protected_amount"] == 99.0
