"""Unit tests for the BNPL & Installment Stacking / FPD Defense Engine (Phase 63)."""

from __future__ import annotations

import pytest

from fraud_detection.bnpl_fraud import (
    BnplApplicationEvent,
    BnplAssessment,
    BnplDefenseAction,
    BnplPlanType,
    BnplRiskLevel,
    BnplRiskSignal,
    BnplSignalType,
    InstallmentHoldStatus,
    InstallmentPlanHold,
    _parse_iso,
)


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
