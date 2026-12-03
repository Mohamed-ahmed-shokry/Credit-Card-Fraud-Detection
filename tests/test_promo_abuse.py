"""Unit tests for Phase 61 Promo, Referral & Loyalty Points Abuse Defense Engine."""

from __future__ import annotations

import pytest

from fraud_detection.promo_abuse import (
    LoyaltyWalletFreeze,
    PromoAbuseAssessment,
    PromoAbuseSignal,
    PromoAbuseSignalType,
    PromoActivityEvent,
    PromoDefenseAction,
    PromoEventType,
    PromoRiskLevel,
    WalletFreezeStatus,
    _clamp,
    _parse_iso,
)


def test_promo_abuse_helpers_and_enums() -> None:
    assert _clamp(-0.2) == 0.0
    assert _clamp(1.7) == 1.0
    assert _clamp(0.42) == 0.42
    naive = _parse_iso("2026-12-03T03:00:00")
    assert naive.tzinfo is not None
    assert _parse_iso("2026-12-03T03:00:00+00:00") == naive
    assert PromoEventType.COUPON_REDEMPTION == "coupon_redemption"
    assert PromoAbuseSignalType.SELF_REFERRAL_RING == "self_referral_ring"
    assert PromoRiskLevel.CRITICAL == "critical"
    assert PromoDefenseAction.FREEZE_LOYALTY_WALLET == "freeze_loyalty_wallet"
    assert WalletFreezeStatus.ACTIVE == "active"


def test_promo_activity_event_validation_and_roundtrip() -> None:
    ev = PromoActivityEvent(
        account_id=" acct_1 ",
        event_type="coupon_redemption",
        promo_value=25.0,
        promo_code=" welcome25 ",
        referrer_account_id=" ",
        device_id=" dev_1 ",
        ip_address=" 198.51.100.1 ",
        payment_instrument_hash=" ",
        email_domain=" Mailinator.COM ",
        account_age_hours=-5.0,
        loyalty_balance_before=100.0,
        tenant_id=" ",
        metadata={"campaign": "q4"},
    )
    assert ev.account_id == "acct_1"
    assert ev.event_type is PromoEventType.COUPON_REDEMPTION
    assert ev.promo_code == "WELCOME25"
    assert ev.referrer_account_id is None
    assert ev.payment_instrument_hash is None
    assert ev.email_domain == "mailinator.com"
    assert ev.account_age_hours == 0.0
    assert ev.tenant_id == "default"
    assert PromoActivityEvent.from_dict(ev.to_dict()) == ev

    with pytest.raises(ValueError, match="account_id must not be empty"):
        PromoActivityEvent(account_id=" ", event_type="coupon_redemption", promo_value=10.0)
    with pytest.raises(ValueError, match="greater than zero"):
        PromoActivityEvent(account_id="a1", event_type="coupon_redemption", promo_value=0.0)


def test_promo_signal_freeze_and_assessment_roundtrip() -> None:
    sig = PromoAbuseSignal(
        signal_type="self_referral_ring",
        severity=1.4,
        detail="Self-referral detected",
        evidence={"referrer": "acct_1"},
    )
    assert sig.signal_type is PromoAbuseSignalType.SELF_REFERRAL_RING
    assert sig.severity == 1.0
    assert PromoAbuseSignal.from_dict(sig.to_dict()) == sig

    freeze = LoyaltyWalletFreeze(
        account_id=" acct_1 ",
        event_id="prm_1",
        frozen_value=250.0,
        reason="Abuse freeze",
        status="active",
    )
    assert freeze.account_id == "acct_1"
    assert freeze.status is WalletFreezeStatus.ACTIVE
    assert LoyaltyWalletFreeze.from_dict(freeze.to_dict()) == freeze

    with pytest.raises(ValueError, match="account_id must not be empty"):
        LoyaltyWalletFreeze(account_id=" ", event_id="prm_1", frozen_value=10.0, reason="bad")

    assessment = PromoAbuseAssessment(
        event_id="prm_1",
        account_id="acct_1",
        event_type="loyalty_burn",
        promo_value=250.0,
        risk_score=0.88,
        risk_level="critical",
        action="block_and_escalate",
        signals=[sig],
        freeze_id=freeze.freeze_id,
        case_id="case_1",
    )
    assert assessment.event_type is PromoEventType.LOYALTY_BURN
    assert assessment.risk_level is PromoRiskLevel.CRITICAL
    assert assessment.action is PromoDefenseAction.BLOCK_AND_ESCALATE
    assert PromoAbuseAssessment.from_dict(assessment.to_dict()) == assessment
