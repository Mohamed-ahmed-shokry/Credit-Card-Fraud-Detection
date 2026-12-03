"""Unit tests for Phase 61 Promo, Referral & Loyalty Points Abuse Defense Engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraud_detection.cases import CaseManager
from fraud_detection.events import EventBus, EventType, FraudDomainEvent
from fraud_detection.promo_abuse import (
    CouponFarmingAnalyzer,
    LoyaltyLiquidationAnalyzer,
    LoyaltyWalletFreeze,
    PromoAbuseAssessment,
    PromoAbuseDefenseEngine,
    PromoAbuseSignal,
    PromoAbuseSignalType,
    PromoAbuseStore,
    PromoActivityEvent,
    PromoDefenseAction,
    PromoEventType,
    PromoRiskLevel,
    ReferralRingAnalyzer,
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


def test_promo_analyzers_detect_all_five_signals() -> None:
    t0 = "2026-12-03T03:00:00+00:00"
    t1 = "2026-12-03T03:05:00+00:00"
    stale_t = "2026-12-03T00:00:00+00:00"

    coupon_analyzer = CouponFarmingAnalyzer()
    referral_analyzer = ReferralRingAnalyzer()
    loyalty_analyzer = LoyaltyLiquidationAnalyzer()

    # Clean normal event
    clean = PromoActivityEvent(
        event_id="e_clean",
        account_id="acct_clean",
        event_type=PromoEventType.COUPON_REDEMPTION,
        promo_value=10.0,
        promo_code="SAVE10",
        device_id="dev_clean",
        ip_address="198.51.100.1",
        occurred_at=t1,
    )
    stale = PromoActivityEvent(
        event_id="e_stale",
        account_id="acct_other",
        event_type=PromoEventType.COUPON_REDEMPTION,
        promo_value=10.0,
        promo_code="SAVE10",
        device_id="dev_clean",
        occurred_at=stale_t,
    )
    assert coupon_analyzer.analyze(clean, [clean, stale]) == []
    assert referral_analyzer.analyze(clean, [clean, stale]) == []
    assert loyalty_analyzer.analyze(clean, [clean, stale]) == []

    # Coupon farming + velocity spike
    farm_history = [
        PromoActivityEvent(
            account_id=f"acct_farm_{i}",
            event_type=PromoEventType.COUPON_REDEMPTION,
            promo_value=15.0,
            promo_code="FREE50",
            device_id="dev_farm",
            ip_address="203.0.113.10",
            occurred_at=t0,
        )
        for i in range(3)
    ]
    farm_cur = PromoActivityEvent(
        account_id="acct_farm_3",
        event_type=PromoEventType.COUPON_REDEMPTION,
        promo_value=15.0,
        promo_code="FREE50",
        device_id="dev_farm",
        ip_address="203.0.113.10",
        occurred_at=t1,
    )
    c_sigs = coupon_analyzer.analyze(farm_cur, farm_history)
    assert {s.signal_type for s in c_sigs} == {
        PromoAbuseSignalType.MULTI_ACCOUNT_COUPON_FARMING,
        PromoAbuseSignalType.VOUCHER_VELOCITY_SPIKE,
    }

    # Self-referral ring + new-account bonus harvesting
    ref_prior = PromoActivityEvent(
        account_id="acct_ref_a",
        event_type=PromoEventType.SIGNUP_BONUS,
        promo_value=25.0,
        device_id="dev_ring",
        ip_address="203.0.113.20",
        payment_instrument_hash="card_ring",
        occurred_at=t0,
    )
    ref_claim = PromoActivityEvent(
        account_id="acct_ref_b",
        event_type=PromoEventType.REFERRAL_CLAIM,
        promo_value=30.0,
        referrer_account_id="acct_ref_a",
        device_id="dev_ring",
        email_domain="mailinator.com",
        account_age_hours=2.0,
        occurred_at=t1,
    )
    r_sigs = referral_analyzer.analyze(ref_claim, [ref_prior])
    assert {s.signal_type for s in r_sigs} == {
        PromoAbuseSignalType.SELF_REFERRAL_RING,
        PromoAbuseSignalType.NEW_ACCOUNT_BONUS_HARVESTING,
    }

    # Loyalty point liquidation burst + balance drain
    burn_hist = [
        PromoActivityEvent(
            account_id="acct_loy",
            event_type=PromoEventType.LOYALTY_BURN,
            promo_value=100.0,
            occurred_at=t0,
        )
        for _ in range(2)
    ]
    burn_cur = PromoActivityEvent(
        account_id="acct_loy",
        event_type=PromoEventType.LOYALTY_BURN,
        promo_value=200.0,
        loyalty_balance_before=450.0,
        occurred_at=t1,
    )
    l_sigs = loyalty_analyzer.analyze(burn_cur, burn_hist)
    assert len(l_sigs) == 1
    assert l_sigs[0].signal_type is PromoAbuseSignalType.LOYALTY_POINT_LIQUIDATION_BURST
    assert l_sigs[0].severity == 0.90

    # Clean single small loyalty burn -> []
    small_burn = PromoActivityEvent(
        account_id="acct_small",
        event_type=PromoEventType.LOYALTY_BURN,
        promo_value=10.0,
        loyalty_balance_before=500.0,
        occurred_at=t1,
    )
    assert loyalty_analyzer.analyze(small_burn, []) == []


def test_promo_abuse_store_eviction_filtering_and_persistence(tmp_path: Path) -> None:
    store = PromoAbuseStore(max_records=2)
    for idx in range(3):
        ev = PromoActivityEvent(
            event_id=f"e_{idx}",
            account_id=f"acct_{idx}",
            event_type=PromoEventType.COUPON_REDEMPTION,
            promo_value=20.0 * (idx + 1),
            tenant_id="t1" if idx < 2 else "t2",
        )
        store.record_event(ev)
        assessment = PromoAbuseAssessment(
            assessment_id=f"a_{idx}",
            event_id=ev.event_id,
            account_id=ev.account_id,
            event_type=ev.event_type,
            promo_value=ev.promo_value,
            risk_score=0.3 * idx,
            risk_level=PromoRiskLevel.HIGH if idx == 2 else PromoRiskLevel.LOW,
            action=(
                PromoDefenseAction.FREEZE_LOYALTY_WALLET if idx == 2 else PromoDefenseAction.ALLOW
            ),
            tenant_id=ev.tenant_id,
        )
        store.record_assessment(assessment)
        freeze = LoyaltyWalletFreeze(
            freeze_id=f"f_{idx}",
            account_id=ev.account_id,
            event_id=ev.event_id,
            frozen_value=ev.promo_value,
            reason="test",
            tenant_id=ev.tenant_id,
        )
        store.record_freeze(freeze)

    assert len(store.recent_events()) == 2
    assert store.get_assessment("a_0") is None
    assert store.get_assessment("a_2") is not None
    assert store.get_freeze("f_0") is None
    assert store.get_freeze("f_2") is not None
    assert (
        len(
            store.list_assessments(
                tenant_id="t2",
                account_id="acct_2",
                event_type="coupon_redemption",
                risk_level="high",
            )
        )
        == 1
    )
    assert len(store.list_freezes(tenant_id="t2", account_id="acct_2", status="active")) == 1

    saved = store.save(tmp_path / "promo_store.json")
    loaded = PromoAbuseStore.load(saved)
    assert loaded.summary() == store.summary()
    assert loaded.summary()["protected_promo_value"] == 60.0


def test_promo_abuse_engine_end_to_end_freezes_cases_and_events() -> None:
    events: list[FraudDomainEvent] = []
    bus = EventBus()
    for et in (
        EventType.PROMO_ABUSE_EVALUATED,
        EventType.PROMO_ABUSE_DETECTED,
        EventType.LOYALTY_WALLET_FROZEN,
        EventType.LOYALTY_WALLET_RESOLVED,
    ):
        bus.subscribe(events.append, event_type=et)

    case_mgr = CaseManager()
    engine = PromoAbuseDefenseEngine(case_manager=case_mgr, event_bus=bus)

    # 1. Clean low-risk redemption -> ALLOW
    low = engine.evaluate_activity(
        PromoActivityEvent(
            account_id="acct_ok",
            event_type=PromoEventType.COUPON_REDEMPTION,
            promo_value=10.0,
            promo_code="WELCOME10",
            device_id="dev_ok",
        )
    )
    assert low.risk_level is PromoRiskLevel.LOW
    assert low.action is PromoDefenseAction.ALLOW
    assert low.freeze_id is None
    assert low.case_id is None

    # 2. Direct self-referral -> CRITICAL + auto wallet freeze + CaseManager escalation
    abuse = engine.evaluate_activity(
        PromoActivityEvent(
            account_id="acct_abuser",
            event_type=PromoEventType.REFERRAL_CLAIM,
            promo_value=75.0,
            referrer_account_id="acct_abuser",
            device_id="dev_abuser",
        )
    )
    assert abuse.risk_level is PromoRiskLevel.CRITICAL
    assert abuse.action is PromoDefenseAction.BLOCK_AND_ESCALATE
    assert abuse.freeze_id is not None
    assert abuse.case_id is not None

    # 3. Subsequent event on already-frozen account hits active freeze immediately
    repeat = engine.evaluate_activity(
        PromoActivityEvent(
            account_id="acct_abuser",
            event_type=PromoEventType.COUPON_REDEMPTION,
            promo_value=5.0,
        )
    )
    assert repeat.freeze_id == abuse.freeze_id
    assert repeat.action is PromoDefenseAction.BLOCK_AND_ESCALATE

    # 4. Resolve freeze & error paths
    resolved = engine.resolve_freeze(
        abuse.freeze_id,
        outcome=WalletFreezeStatus.CONFIRMED_ABUSE_FORFEITED,
        note="Self-referral confirmed",
    )
    assert resolved.status is WalletFreezeStatus.CONFIRMED_ABUSE_FORFEITED
    assert resolved.resolved_at is not None

    with pytest.raises(ValueError, match="already"):
        engine.resolve_freeze(abuse.freeze_id, outcome="released")
    with pytest.raises(ValueError, match="outcome must be"):
        engine.resolve_freeze(abuse.freeze_id, outcome="active")
    with pytest.raises(KeyError, match="not found"):
        engine.resolve_freeze("lwf_missing", outcome="released")

    # Verify all 4 EventBus event types fired
    assert {e.event_type for e in events} == {
        EventType.PROMO_ABUSE_EVALUATED,
        EventType.PROMO_ABUSE_DETECTED,
        EventType.LOYALTY_WALLET_FROZEN,
        EventType.LOYALTY_WALLET_RESOLVED,
    }

    # Verify routing thresholds & bare engine (no case_manager, no event_bus)
    bare = PromoAbuseDefenseEngine()
    assert bare._route_score(0.40) == (  # noqa: SLF001
        PromoRiskLevel.MEDIUM,
        PromoDefenseAction.REQUIRE_IDENTITY_VERIFICATION,
    )
    assert bare._route_score(0.60) == (  # noqa: SLF001
        PromoRiskLevel.HIGH,
        PromoDefenseAction.REVOKE_PROMO_CREDIT,
    )
    assert bare._route_score(0.78) == (  # noqa: SLF001
        PromoRiskLevel.HIGH,
        PromoDefenseAction.FREEZE_LOYALTY_WALLET,
    )
    bare_res = bare.evaluate_activity(
        PromoActivityEvent(
            account_id="acct_bare",
            event_type=PromoEventType.REFERRAL_CLAIM,
            promo_value=50.0,
            referrer_account_id="acct_bare",
        )
    )
    assert bare_res.case_id is None
    assert bare_res.risk_level is PromoRiskLevel.CRITICAL
