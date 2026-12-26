from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType, FraudDomainEvent
from fraud_detection.gift_card_fraud import (
    BalanceEnumerationAnalyzer,
    BulkPurchaseLaunderingAnalyzer,
    GiftCardActionType,
    GiftCardAssessment,
    GiftCardDefenseAction,
    GiftCardEvent,
    GiftCardFraudDefenseEngine,
    GiftCardFraudStore,
    GiftCardFreezeRecord,
    GiftCardFreezeStatus,
    GiftCardRiskLevel,
    GiftCardRiskSignal,
    GiftCardSignalType,
    GiftCardType,
    RapidCashOutAnalyzer,
)


def _ts(offset_minutes: float = 0.0) -> str:
    base = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
    return (base + timedelta(minutes=offset_minutes)).isoformat()


def test_gift_card_event_validation_and_roundtrip() -> None:
    event = GiftCardEvent(
        account_id=" acct_1 ",
        card_id=" gc_1 ",
        merchant_id=" m_1 ",
        amount=150.0,
        action_type="purchase",
        card_type="digital_egift",
        quantity=0,
        purchaser_email=" BUYER@Example.COM ",
        recipient_email=" DEST@Other.COM ",
        device_id=" dev_1 ",
        ip_address=" 10.0.0.1 ",
        account_age_hours=-5.0,
        tenant_id="  ",
        timestamp="2026-12-26T12:00:00",
    )
    assert event.account_id == "acct_1"
    assert event.card_id == "gc_1"
    assert event.merchant_id == "m_1"
    assert event.action_type is GiftCardActionType.PURCHASE
    assert event.card_type is GiftCardType.DIGITAL_EGIFT
    assert event.quantity == 1
    assert event.purchaser_email == "buyer@example.com"
    assert event.recipient_email == "dest@other.com"
    assert event.account_age_hours == 0.0
    assert event.tenant_id == "default"

    rebuilt = GiftCardEvent.from_dict(event.to_dict())
    assert rebuilt == event

    with pytest.raises(ValueError, match="account_id"):
        GiftCardEvent(account_id="  ", card_id="gc_1", merchant_id="m_1", amount=10.0)
    with pytest.raises(ValueError, match="card_id"):
        GiftCardEvent(account_id="a", card_id="  ", merchant_id="m_1", amount=10.0)
    with pytest.raises(ValueError, match="merchant_id"):
        GiftCardEvent(account_id="a", card_id="gc_1", merchant_id="  ", amount=10.0)
    with pytest.raises(ValueError, match="amount"):
        GiftCardEvent(account_id="a", card_id="gc_1", merchant_id="m_1", amount=-1.0)


def test_gift_card_signal_freeze_assessment_roundtrip() -> None:
    sig = GiftCardRiskSignal(
        signal_type="bulk_egift_laundering",
        severity=1.4,
        detail="burst",
        evidence={"count": 6},
    )
    assert sig.signal_type is GiftCardSignalType.BULK_EGIFT_LAUNDERING
    assert sig.severity == 1.0
    assert GiftCardRiskSignal.from_dict(sig.to_dict()) == sig

    freeze = GiftCardFreezeRecord(
        account_id="acct_1",
        card_id="gc_1",
        merchant_id="m_1",
        event_id="ev_1",
        amount=500.0,
        reason="high risk",
        status="active",
    )
    assert freeze.status is GiftCardFreezeStatus.ACTIVE
    assert GiftCardFreezeRecord.from_dict(freeze.to_dict()) == freeze

    assessment = GiftCardAssessment(
        event_id="ev_1",
        account_id="acct_1",
        card_id="gc_1",
        merchant_id="m_1",
        action_type="purchase",
        card_type="digital_egift",
        amount=500.0,
        risk_score=0.88,
        risk_level="critical",
        defense_action="block_and_escalate",
        signals=[sig],
        freeze_id=freeze.freeze_id,
        case_id="case_1",
    )
    assert assessment.risk_level is GiftCardRiskLevel.CRITICAL
    assert assessment.defense_action is GiftCardDefenseAction.BLOCK_AND_ESCALATE
    assert GiftCardAssessment.from_dict(assessment.to_dict()) == assessment


def test_bulk_purchase_and_reload_velocity_analyzer() -> None:
    analyzer = BulkPurchaseLaunderingAnalyzer(
        window_hours=24.0,
        bulk_quantity_threshold=5,
        bulk_amount_threshold=1000.0,
        reload_count_threshold=4,
        reload_amount_threshold=750.0,
    )
    history = [
        GiftCardEvent(
            account_id="acct_b",
            card_id=f"gc_{i}",
            merchant_id="m_1",
            amount=300.0,
            quantity=2,
            action_type=GiftCardActionType.PURCHASE,
            timestamp=_ts(-60 + i * 5),
        )
        for i in range(2)
    ]
    purchase = GiftCardEvent(
        account_id="acct_b",
        card_id="gc_3",
        merchant_id="m_1",
        amount=500.0,
        quantity=2,
        action_type=GiftCardActionType.PURCHASE,
        timestamp=_ts(0),
    )
    signals = analyzer.analyze(purchase, history)
    assert [s.signal_type for s in signals] == [GiftCardSignalType.BULK_EGIFT_LAUNDERING]

    reload_history = [
        GiftCardEvent(
            account_id="acct_r",
            card_id="gc_r",
            merchant_id="m_1",
            amount=200.0,
            action_type=GiftCardActionType.RELOAD,
            timestamp=_ts(-30 + i * 5),
        )
        for i in range(3)
    ]
    reload_ev = GiftCardEvent(
        account_id="acct_r",
        card_id="gc_r",
        merchant_id="m_1",
        amount=200.0,
        action_type=GiftCardActionType.RELOAD,
        timestamp=_ts(0),
    )
    reload_signals = analyzer.analyze(reload_ev, reload_history)
    assert [s.signal_type for s in reload_signals] == [GiftCardSignalType.RELOAD_VELOCITY_STACKING]


def test_balance_enumeration_and_prior_fraud_analyzer() -> None:
    analyzer = BalanceEnumerationAnalyzer(
        window_minutes=30.0,
        balance_check_threshold=5,
        failed_pin_threshold=3,
    )
    history = [
        GiftCardEvent(
            account_id="acct_e",
            card_id=f"gc_e_{i}",
            merchant_id="m_1",
            amount=0.0,
            action_type=GiftCardActionType.BALANCE_CHECK,
            ip_address="198.51.100.10",
            pin_check_failed=i < 2,
            timestamp=_ts(-10 + i),
        )
        for i in range(4)
    ]
    probe = GiftCardEvent(
        account_id="acct_e",
        card_id="gc_e_4",
        merchant_id="m_1",
        amount=0.0,
        action_type=GiftCardActionType.BALANCE_CHECK,
        ip_address="198.51.100.10",
        pin_check_failed=True,
        timestamp=_ts(0),
    )
    signals = analyzer.analyze(probe, history, fraud_identifiers={"gc_e_4"})
    types = {s.signal_type for s in signals}
    assert GiftCardSignalType.PRIOR_GIFT_CARD_FRAUD in types
    assert GiftCardSignalType.BALANCE_CHECK_ENUMERATION in types


def test_rapid_cashout_and_mismatched_recipient_analyzer() -> None:
    analyzer = RapidCashOutAnalyzer(
        rapid_redeem_minutes=45.0,
        high_value_amount=250.0,
        new_account_hours=72.0,
    )
    mismatch_diff = GiftCardEvent(
        account_id="acct_m",
        card_id="gc_m",
        merchant_id="m_1",
        amount=300.0,
        action_type=GiftCardActionType.PURCHASE,
        purchaser_email="alice@good.org",
        recipient_email="bob@burner.net",
        account_age_hours=12.0,
        timestamp=_ts(0),
    )
    mismatch_signals = analyzer.analyze(mismatch_diff, [])
    assert [s.signal_type for s in mismatch_signals] == [
        GiftCardSignalType.MISMATCHED_RECIPIENT_DRAIN
    ]
    assert mismatch_signals[0].severity == pytest.approx(0.72)

    mismatch_same = GiftCardEvent(
        account_id="acct_m",
        card_id="gc_m2",
        merchant_id="m_1",
        amount=300.0,
        action_type=GiftCardActionType.TRANSFER,
        purchaser_email="alice@same.org",
        recipient_email="bob@same.org",
        account_age_hours=12.0,
        timestamp=_ts(0),
    )
    same_signals = analyzer.analyze(mismatch_same, [])
    assert same_signals[0].severity == pytest.approx(0.56)

    funding = GiftCardEvent(
        account_id="acct_c",
        card_id="gc_c",
        merchant_id="m_1",
        amount=400.0,
        action_type=GiftCardActionType.PURCHASE,
        timestamp=_ts(-5),
    )
    redeem = GiftCardEvent(
        account_id="acct_c",
        card_id="gc_c",
        merchant_id="m_2",
        amount=350.0,
        action_type=GiftCardActionType.REDEEM,
        timestamp=_ts(0),
    )
    redeem_signals = analyzer.analyze(redeem, [funding])
    assert [s.signal_type for s in redeem_signals] == [
        GiftCardSignalType.RAPID_CASH_OUT_REDEMPTION
    ]
    assert redeem_signals[0].severity == pytest.approx(0.76)
