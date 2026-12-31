"""Unit tests for the Phase 67 Refund, Return & Credit-Voucher Fraud Defense Engine."""

from __future__ import annotations

import pytest

from fraud_detection.refund_fraud import (
    RefundActionType,
    RefundAssessment,
    RefundDefenseAction,
    RefundEvent,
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
