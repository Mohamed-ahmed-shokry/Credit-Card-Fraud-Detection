"""Unit tests for the Phase 69 Subscription & Free-Trial Abuse Defense Engine."""

from __future__ import annotations

import pytest

from fraud_detection.subscription_abuse import (
    PlanTier,
    SubscriptionActionType,
    SubscriptionAssessment,
    SubscriptionDefenseAction,
    SubscriptionEvent,
    SubscriptionFreezeRecord,
    SubscriptionFreezeStatus,
    SubscriptionRiskLevel,
    SubscriptionRiskSignal,
    SubscriptionSignalType,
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
    assert (
        SubscriptionAssessment.from_dict(assessment.to_dict()).to_dict() == assessment.to_dict()
    )
