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
