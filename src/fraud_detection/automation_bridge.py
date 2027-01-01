"""Event-Driven Cross-Engine Automation Bridge (Orchestrator <-> SOAR <-> Wallet).

Subscribes to ``EventBus`` domain events to automatically cascade high-severity
cross-engine risk escalations into reversible SOAR containment playbooks and
active digital wallet token suspensions, while feeding wallet provisioning
declines back into ``UnifiedRiskOrchestrator`` with per-entity cooldown guards
and zero-recursion guarantees.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from fraud_detection.bnpl_fraud import (
    BnplFraudDefenseEngine,
    InstallmentHoldStatus,
    InstallmentPlanHold,
)
from fraud_detection.card_testing import (
    BinThrottleRule,
    CardTestingDefenseEngine,
    ThrottleStatus,
)
from fraud_detection.events import EventBus, EventType, FraudDomainEvent
from fraud_detection.gift_card_fraud import (
    GiftCardFraudDefenseEngine,
    GiftCardFreezeRecord,
    GiftCardFreezeStatus,
)
from fraud_detection.mule_detection import (
    MuleDetectionEngine,
    MuleTransferRecord,
    TransferDirection,
)
from fraud_detection.promo_abuse import (
    LoyaltyWalletFreeze,
    PromoAbuseDefenseEngine,
)
from fraud_detection.refund_fraud import (
    RefundFraudDefenseEngine,
    RefundHoldRecord,
    RefundHoldStatus,
)
from fraud_detection.risk_orchestrator import (
    CrossSignalPattern,
    DomainRiskSignal,
    OrchestratorAction,
    RiskDomain,
    UnifiedRiskAssessment,
    UnifiedRiskLevel,
    UnifiedRiskOrchestrator,
)
from fraud_detection.soar import SoarEngine
from fraud_detection.wallet_fraud import TokenStatus, WalletFraudEngine


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_iso(ts: str) -> datetime:
    parsed = datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


class BridgeRuleAction(StrEnum):
    """Automated cross-engine actions executed by the automation bridge."""

    TRIGGER_SOAR_PLAYBOOK = "trigger_soar_playbook"
    SUSPEND_ENTITY_WALLET_TOKENS = "suspend_entity_wallet_tokens"
    INGEST_ORCHESTRATOR_SIGNAL = "ingest_orchestrator_signal"
    FULL_CONTAINMENT_CASCADE = "full_containment_cascade"
    CORRELATE_APP_SCAM_MULE = "correlate_app_scam_mule"
    CORRELATE_CARD_TESTING_MERCHANT = "correlate_card_testing_merchant"
    CORRELATE_PROMO_ABUSE_RING = "correlate_promo_abuse_ring"
    CORRELATE_BNPL_FPD_RING = "correlate_bnpl_fpd_ring"
    CORRELATE_GIFT_CARD_CASHOUT_RING = "correlate_gift_card_cashout_ring"
    CORRELATE_REFUND_ABUSE_RING = "correlate_refund_abuse_ring"


class BridgeDispatchStatus(StrEnum):
    """Execution outcome of an automated cross-engine bridge dispatch."""

    EXECUTED = "executed"
    SKIPPED_COOLDOWN = "skipped_cooldown"
    SKIPPED_DISABLED = "skipped_disabled"
    FAILED = "failed"


@dataclass(slots=True)
class BridgePolicy:
    """Configurable toggles, risk floor, and cooldown guardrails for the bridge."""

    enabled: bool = True
    auto_trigger_soar: bool = True
    auto_suspend_wallet_tokens: bool = True
    auto_forward_wallet_signals: bool = True
    auto_forward_app_scam_signals: bool = True
    auto_correlate_mule_beneficiaries: bool = True
    auto_forward_card_testing_signals: bool = True
    auto_protect_merchant_gateways: bool = True
    auto_forward_promo_abuse_signals: bool = True
    auto_freeze_promo_wallets: bool = True
    auto_forward_bnpl_signals: bool = True
    auto_hold_bnpl_plans: bool = True
    auto_forward_gift_card_signals: bool = True
    auto_freeze_gift_cards: bool = True
    auto_forward_refund_signals: bool = True
    auto_hold_refunds: bool = True
    min_soar_risk_level: UnifiedRiskLevel | str = UnifiedRiskLevel.HIGH
    cooldown_seconds: int = 300

    def __post_init__(self) -> None:
        if not isinstance(self.min_soar_risk_level, UnifiedRiskLevel):
            self.min_soar_risk_level = UnifiedRiskLevel(str(self.min_soar_risk_level).lower())
        self.cooldown_seconds = max(0, int(self.cooldown_seconds))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "auto_trigger_soar": self.auto_trigger_soar,
            "auto_suspend_wallet_tokens": self.auto_suspend_wallet_tokens,
            "auto_forward_wallet_signals": self.auto_forward_wallet_signals,
            "auto_forward_app_scam_signals": self.auto_forward_app_scam_signals,
            "auto_correlate_mule_beneficiaries": self.auto_correlate_mule_beneficiaries,
            "auto_forward_card_testing_signals": self.auto_forward_card_testing_signals,
            "auto_protect_merchant_gateways": self.auto_protect_merchant_gateways,
            "auto_forward_promo_abuse_signals": self.auto_forward_promo_abuse_signals,
            "auto_freeze_promo_wallets": self.auto_freeze_promo_wallets,
            "auto_forward_bnpl_signals": self.auto_forward_bnpl_signals,
            "auto_hold_bnpl_plans": self.auto_hold_bnpl_plans,
            "auto_forward_gift_card_signals": self.auto_forward_gift_card_signals,
            "auto_freeze_gift_cards": self.auto_freeze_gift_cards,
            "auto_forward_refund_signals": self.auto_forward_refund_signals,
            "auto_hold_refunds": self.auto_hold_refunds,
            "min_soar_risk_level": UnifiedRiskLevel(self.min_soar_risk_level).value,
            "cooldown_seconds": self.cooldown_seconds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BridgePolicy:
        return cls(
            enabled=bool(payload.get("enabled", True)),
            auto_trigger_soar=bool(payload.get("auto_trigger_soar", True)),
            auto_suspend_wallet_tokens=bool(payload.get("auto_suspend_wallet_tokens", True)),
            auto_forward_wallet_signals=bool(payload.get("auto_forward_wallet_signals", True)),
            auto_forward_app_scam_signals=bool(payload.get("auto_forward_app_scam_signals", True)),
            auto_correlate_mule_beneficiaries=bool(
                payload.get("auto_correlate_mule_beneficiaries", True)
            ),
            auto_forward_card_testing_signals=bool(
                payload.get("auto_forward_card_testing_signals", True)
            ),
            auto_protect_merchant_gateways=bool(
                payload.get("auto_protect_merchant_gateways", True)
            ),
            auto_forward_promo_abuse_signals=bool(
                payload.get("auto_forward_promo_abuse_signals", True)
            ),
            auto_freeze_promo_wallets=bool(payload.get("auto_freeze_promo_wallets", True)),
            auto_forward_bnpl_signals=bool(payload.get("auto_forward_bnpl_signals", True)),
            auto_hold_bnpl_plans=bool(payload.get("auto_hold_bnpl_plans", True)),
            auto_forward_gift_card_signals=bool(
                payload.get("auto_forward_gift_card_signals", True)
            ),
            auto_freeze_gift_cards=bool(payload.get("auto_freeze_gift_cards", True)),
            auto_forward_refund_signals=bool(payload.get("auto_forward_refund_signals", True)),
            auto_hold_refunds=bool(payload.get("auto_hold_refunds", True)),
            min_soar_risk_level=UnifiedRiskLevel(
                str(payload.get("min_soar_risk_level", "high")).lower()
            ),
            cooldown_seconds=int(payload.get("cooldown_seconds", 300)),
        )


@dataclass(slots=True)
class BridgeDispatchRecord:
    """Audit record of an automated cross-engine cascade or signal-forwarding dispatch."""

    entity_id: str
    action: BridgeRuleAction | str
    status: BridgeDispatchStatus | str
    tenant_id: str = "default"
    dispatch_id: str = field(default_factory=lambda: f"ab_{uuid4().hex[:12]}")
    source_event_id: str | None = None
    source_event_type: str = "manual"
    soar_execution_id: str | None = None
    suspended_token_ids: list[str] = field(default_factory=list)
    orchestrator_signal_id: str | None = None
    detail: str = ""
    dispatched_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.entity_id = self.entity_id.strip()
        if not self.entity_id:
            raise ValueError("entity_id must not be empty")
        if not isinstance(self.action, BridgeRuleAction):
            self.action = BridgeRuleAction(str(self.action).lower())
        if not isinstance(self.status, BridgeDispatchStatus):
            self.status = BridgeDispatchStatus(str(self.status).lower())
        self.tenant_id = self.tenant_id.strip() or "default"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatch_id": self.dispatch_id,
            "entity_id": self.entity_id,
            "tenant_id": self.tenant_id,
            "action": BridgeRuleAction(self.action).value,
            "status": BridgeDispatchStatus(self.status).value,
            "source_event_id": self.source_event_id,
            "source_event_type": self.source_event_type,
            "soar_execution_id": self.soar_execution_id,
            "suspended_token_ids": list(self.suspended_token_ids),
            "orchestrator_signal_id": self.orchestrator_signal_id,
            "detail": self.detail,
            "dispatched_at": self.dispatched_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BridgeDispatchRecord:
        return cls(
            dispatch_id=str(payload.get("dispatch_id") or f"ab_{uuid4().hex[:12]}"),
            entity_id=str(payload["entity_id"]),
            tenant_id=str(payload.get("tenant_id") or "default"),
            action=BridgeRuleAction(str(payload["action"]).lower()),
            status=BridgeDispatchStatus(str(payload["status"]).lower()),
            source_event_id=payload.get("source_event_id"),
            source_event_type=str(payload.get("source_event_type", "manual")),
            soar_execution_id=payload.get("soar_execution_id"),
            suspended_token_ids=[str(t) for t in payload.get("suspended_token_ids", [])],
            orchestrator_signal_id=payload.get("orchestrator_signal_id"),
            detail=str(payload.get("detail", "")),
            dispatched_at=str(payload.get("dispatched_at") or _utc_now_iso()),
            metadata=dict(payload.get("metadata", {})),
        )


class AutomationBridgeStore:
    """Thread-safe bounded audit ledger and cooldown tracker for bridge dispatches."""

    def __init__(self, *, max_dispatches: int = 10000) -> None:
        self._lock = threading.RLock()
        self.max_dispatches = max(1, max_dispatches)
        self._dispatches: dict[str, BridgeDispatchRecord] = {}
        self._dispatch_order: list[str] = []
        self._cooldowns: dict[tuple[str, str, str], str] = {}

    def _evict_if_needed(self) -> None:
        while len(self._dispatch_order) > self.max_dispatches:
            oldest_id = self._dispatch_order.pop(0)
            self._dispatches.pop(oldest_id, None)

    def save_dispatch(self, record: BridgeDispatchRecord) -> None:
        with self._lock:
            if record.dispatch_id not in self._dispatches:
                self._dispatch_order.append(record.dispatch_id)
            self._dispatches[record.dispatch_id] = record
            self._evict_if_needed()

    def get_dispatch(self, dispatch_id: str) -> BridgeDispatchRecord | None:
        with self._lock:
            return self._dispatches.get(dispatch_id)

    def list_dispatches(
        self,
        *,
        entity_id: str | None = None,
        tenant_id: str | None = None,
        action: BridgeRuleAction | None = None,
        status: BridgeDispatchStatus | None = None,
        limit: int = 100,
    ) -> list[BridgeDispatchRecord]:
        with self._lock:
            items = [self._dispatches[did] for did in reversed(self._dispatch_order)]
            if entity_id is not None:
                items = [d for d in items if d.entity_id == entity_id]
            if tenant_id is not None:
                items = [d for d in items if d.tenant_id == tenant_id]
            if action is not None:
                items = [d for d in items if d.action is action]
            if status is not None:
                items = [d for d in items if d.status is status]
            return items[: max(1, limit)]

    def is_in_cooldown(
        self,
        *,
        tenant_id: str,
        entity_id: str,
        action: BridgeRuleAction,
        cooldown_seconds: int,
        reference_time: datetime | None = None,
    ) -> bool:
        if cooldown_seconds <= 0:
            return False
        now = reference_time or datetime.now(UTC)
        key = (tenant_id, entity_id, action.value)
        with self._lock:
            last_ts = self._cooldowns.get(key)
            if last_ts is None:
                return False
            elapsed = (now - _parse_iso(last_ts)).total_seconds()
            return elapsed < cooldown_seconds

    def record_cooldown(
        self,
        *,
        tenant_id: str,
        entity_id: str,
        action: BridgeRuleAction,
        reference_time: datetime | None = None,
    ) -> None:
        now = reference_time or datetime.now(UTC)
        key = (tenant_id, entity_id, action.value)
        with self._lock:
            self._cooldowns[key] = now.isoformat()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            by_status: dict[str, int] = {st.value: 0 for st in BridgeDispatchStatus}
            by_action: dict[str, int] = {act.value: 0 for act in BridgeRuleAction}
            tokens_suspended = 0
            soar_triggered = 0
            for rec in self._dispatches.values():
                s_key = BridgeDispatchStatus(rec.status).value
                a_key = BridgeRuleAction(rec.action).value
                by_status[s_key] = by_status.get(s_key, 0) + 1
                by_action[a_key] = by_action.get(a_key, 0) + 1
                tokens_suspended += len(rec.suspended_token_ids)
                if rec.soar_execution_id:
                    soar_triggered += 1
            app_scam_correlations = sum(
                1
                for rec in self._dispatches.values()
                if BridgeRuleAction(rec.action) is BridgeRuleAction.CORRELATE_APP_SCAM_MULE
                and BridgeDispatchStatus(rec.status) is BridgeDispatchStatus.EXECUTED
            )
            card_testing_correlations = sum(
                1
                for rec in self._dispatches.values()
                if BridgeRuleAction(rec.action) is BridgeRuleAction.CORRELATE_CARD_TESTING_MERCHANT
                and BridgeDispatchStatus(rec.status) is BridgeDispatchStatus.EXECUTED
            )
            promo_abuse_correlations = sum(
                1
                for rec in self._dispatches.values()
                if BridgeRuleAction(rec.action) is BridgeRuleAction.CORRELATE_PROMO_ABUSE_RING
                and BridgeDispatchStatus(rec.status) is BridgeDispatchStatus.EXECUTED
            )
            bnpl_correlations = sum(
                1
                for rec in self._dispatches.values()
                if BridgeRuleAction(rec.action) is BridgeRuleAction.CORRELATE_BNPL_FPD_RING
                and BridgeDispatchStatus(rec.status) is BridgeDispatchStatus.EXECUTED
            )
            gift_card_correlations = sum(
                1
                for rec in self._dispatches.values()
                if BridgeRuleAction(rec.action) is BridgeRuleAction.CORRELATE_GIFT_CARD_CASHOUT_RING
                and BridgeDispatchStatus(rec.status) is BridgeDispatchStatus.EXECUTED
            )
            refund_correlations = sum(
                1
                for rec in self._dispatches.values()
                if BridgeRuleAction(rec.action) is BridgeRuleAction.CORRELATE_REFUND_ABUSE_RING
                and BridgeDispatchStatus(rec.status) is BridgeDispatchStatus.EXECUTED
            )
            return {
                "dispatch_count": len(self._dispatches),
                "soar_triggered_count": soar_triggered,
                "tokens_suspended_count": tokens_suspended,
                "app_scam_correlations_count": app_scam_correlations,
                "card_testing_correlations_count": card_testing_correlations,
                "promo_abuse_correlations_count": promo_abuse_correlations,
                "bnpl_correlations_count": bnpl_correlations,
                "gift_card_correlations_count": gift_card_correlations,
                "refund_correlations_count": refund_correlations,
                "by_status": by_status,
                "by_action": by_action,
            }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_dispatches": self.max_dispatches,
                "dispatches": [self._dispatches[did].to_dict() for did in self._dispatch_order],
            }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AutomationBridgeStore:
        store = cls(max_dispatches=int(payload.get("max_dispatches", 10000)))
        for raw in payload.get("dispatches", []):
            rec = BridgeDispatchRecord.from_dict(raw)
            store._dispatches[rec.dispatch_id] = rec
            store._dispatch_order.append(rec.dispatch_id)
        return store

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> AutomationBridgeStore:
        source = Path(path)
        if not source.exists():
            return cls()
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))


_RISK_ORDER: dict[UnifiedRiskLevel, int] = {
    UnifiedRiskLevel.LOW: 0,
    UnifiedRiskLevel.MEDIUM: 1,
    UnifiedRiskLevel.HIGH: 2,
    UnifiedRiskLevel.CRITICAL: 3,
}


class CrossEngineAutomationBridge:
    """Bridges UnifiedRiskOrchestrator, SoarEngine, and WalletFraudEngine over EventBus."""

    def __init__(
        self,
        *,
        event_bus: EventBus | None = None,
        orchestrator: UnifiedRiskOrchestrator | None = None,
        soar_engine: SoarEngine | None = None,
        wallet_engine: WalletFraudEngine | None = None,
        mule_engine: MuleDetectionEngine | None = None,
        card_testing_engine: CardTestingDefenseEngine | None = None,
        promo_abuse_engine: PromoAbuseDefenseEngine | None = None,
        bnpl_engine: BnplFraudDefenseEngine | None = None,
        gift_card_engine: GiftCardFraudDefenseEngine | None = None,
        refund_engine: RefundFraudDefenseEngine | None = None,
        policy: BridgePolicy | None = None,
        store: AutomationBridgeStore | None = None,
    ) -> None:
        self.event_bus = event_bus
        self.orchestrator = orchestrator
        self.soar_engine = soar_engine
        self.wallet_engine = wallet_engine
        self.mule_engine = mule_engine
        self.card_testing_engine = card_testing_engine
        self.promo_abuse_engine = promo_abuse_engine
        self.bnpl_engine = bnpl_engine
        self.gift_card_engine = gift_card_engine
        self.refund_engine = refund_engine
        self.policy = policy or BridgePolicy()
        self.store = store or AutomationBridgeStore()
        self._lock = threading.RLock()
        self._subscription_tokens: list[str] = []
        self._reentrancy_depth = 0

    @property
    def is_attached(self) -> bool:
        with self._lock:
            return bool(self._subscription_tokens)

    def attach(self) -> bool:
        """Subscribe to cross-engine domain events on EventBus (idempotent)."""
        with self._lock:
            if self.event_bus is None or self._subscription_tokens:
                return False
            watched = (
                EventType.ENTITY_ESCALATION_TRIGGERED,
                EventType.CROSS_SIGNAL_PATTERN_DETECTED,
                EventType.WALLET_PROVISIONING_DECLINED,
                EventType.WALLET_TOKEN_SUSPENDED,
                EventType.APP_SCAM_BLOCKED,
                EventType.APP_SCAM_HOLD_RESOLVED,
                EventType.CARD_TESTING_ATTACK_DETECTED,
                EventType.BIN_THROTTLE_APPLIED,
                EventType.PROMO_ABUSE_DETECTED,
                EventType.LOYALTY_WALLET_FROZEN,
                EventType.BNPL_ABUSE_DETECTED,
                EventType.BNPL_PLAN_HELD,
                EventType.GIFT_CARD_ABUSE_DETECTED,
                EventType.GIFT_CARD_FROZEN,
                EventType.REFUND_ABUSE_DETECTED,
                EventType.REFUND_HELD,
            )
            for ev_type in watched:
                tok = self.event_bus.subscribe(self._on_event, event_type=ev_type)
                self._subscription_tokens.append(tok)
            return True

    def _on_event(self, event: FraudDomainEvent) -> None:
        self.handle_event(event)

    def detach(self) -> int:
        """Unsubscribe all EventBus listeners and return count removed."""
        with self._lock:
            if self.event_bus is None or not self._subscription_tokens:
                return 0
            removed = 0
            for tok in self._subscription_tokens:
                if self.event_bus.unsubscribe(tok):
                    removed += 1
            self._subscription_tokens.clear()
            return removed

    def update_policy(self, policy: BridgePolicy) -> BridgePolicy:
        with self._lock:
            self.policy = policy
            return self.policy

    def pause(self) -> None:
        with self._lock:
            self.policy.enabled = False

    def resume(self) -> None:
        with self._lock:
            self.policy.enabled = True

    def _emit_bridge_event(self, record: BridgeDispatchRecord) -> None:
        if self.event_bus is None:
            return
        ev_type = (
            EventType.AUTOMATION_BRIDGE_EXECUTED
            if record.status is BridgeDispatchStatus.EXECUTED
            else EventType.AUTOMATION_BRIDGE_SKIPPED
        )
        self.event_bus.publish(
            FraudDomainEvent(
                event_type=ev_type,
                tenant_id=record.tenant_id,
                payload=record.to_dict(),
            )
        )

    def _suspend_entity_tokens(
        self,
        *,
        entity_id: str,
        tenant_id: str,
        reason: str,
        reference_time: datetime,
    ) -> list[str]:
        if self.wallet_engine is None:
            return []
        active_by_card = self.wallet_engine.store.list_tokens(
            card_hash=entity_id,
            tenant_id=tenant_id,
            status=TokenStatus.ACTIVE,
            limit=1000,
        )
        active_by_device = self.wallet_engine.store.list_tokens(
            device_id=entity_id,
            tenant_id=tenant_id,
            status=TokenStatus.ACTIVE,
            limit=1000,
        )
        seen: dict[str, str] = {}
        for tok in [*active_by_card, *active_by_device]:
            seen[tok.token_id] = tok.token_id
        suspended: list[str] = []
        for token_id in seen:
            self.wallet_engine.suspend_token(
                token_id,
                reason=reason,
                reference_time=reference_time,
            )
            suspended.append(token_id)
        return suspended

    def trigger_cascade(
        self,
        *,
        entity_id: str,
        composite_score: float,
        risk_level: UnifiedRiskLevel = UnifiedRiskLevel.HIGH,
        patterns: list[CrossSignalPattern] | None = None,
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Execute a cooldown-guarded SOAR + Wallet containment cascade for an entity."""
        now = reference_time or datetime.now(UTC)
        with self._lock:
            action = BridgeRuleAction.FULL_CONTAINMENT_CASCADE
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=entity_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=entity_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=entity_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Entity '{entity_id}' is within {self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                soar_exec_id: str | None = None
                suspended_ids: list[str] = []

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=entity_id,
                        tenant_id=tenant_id,
                        composite_score=composite_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=list(patterns or []),
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                if self.policy.auto_suspend_wallet_tokens:
                    suspended_ids = self._suspend_entity_tokens(
                        entity_id=entity_id,
                        tenant_id=tenant_id,
                        reason=f"automation_bridge:{source_event_type}",
                        reference_time=now,
                    )

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=entity_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=entity_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    suspended_token_ids=suspended_ids,
                    detail=(
                        f"SOAR={soar_exec_id or 'none'}, suspended_tokens={len(suspended_ids)}"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1

    def _forward_wallet_signal(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        if not self.policy.auto_forward_wallet_signals or self.orchestrator is None:
            return None
        entity_id = str(
            event.payload.get("card_hash") or event.payload.get("device_id") or ""
        ).strip()
        if not entity_id:
            return None
        action = BridgeRuleAction.INGEST_ORCHESTRATOR_SIGNAL
        if not self.policy.enabled:
            skipped = BridgeDispatchRecord(
                entity_id=entity_id,
                tenant_id=event.tenant_id,
                action=action,
                status=BridgeDispatchStatus.SKIPPED_DISABLED,
                source_event_id=event.event_id,
                source_event_type=event.event_type.value,
                detail="Automation bridge is currently paused/disabled",
                dispatched_at=reference_time.isoformat(),
            )
            self.store.save_dispatch(skipped)
            self._emit_bridge_event(skipped)
            return skipped

        raw_score = event.payload.get("risk_score")
        score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.85
        signal = DomainRiskSignal(
            entity_id=entity_id,
            domain=RiskDomain.TRANSACTION,
            score=score,
            tenant_id=event.tenant_id,
            reason_codes=[event.event_type.value],
            metadata={"source_event_id": event.event_id},
        )
        self.orchestrator.ingest_signal(signal)
        rec = BridgeDispatchRecord(
            entity_id=entity_id,
            tenant_id=event.tenant_id,
            action=action,
            status=BridgeDispatchStatus.EXECUTED,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            orchestrator_signal_id=signal.signal_id,
            detail=f"Forwarded wallet risk signal ({score:.2f}) to UnifiedRiskOrchestrator",
            dispatched_at=reference_time.isoformat(),
        )
        self.store.save_dispatch(rec)
        self._emit_bridge_event(rec)
        return rec

    def handle_event(self, event: FraudDomainEvent) -> BridgeDispatchRecord | None:
        """Process an EventBus domain event without recursive re-entry."""
        with self._lock:
            if self._reentrancy_depth > 0:
                return None
            now = datetime.now(UTC)
            if event.event_type in {
                EventType.ENTITY_ESCALATION_TRIGGERED,
                EventType.CROSS_SIGNAL_PATTERN_DETECTED,
            }:
                entity_id = str(event.payload.get("entity_id", "")).strip()
                if not entity_id:
                    return None
                score = float(event.payload.get("composite_score", 0.85))
                level_raw = str(event.payload.get("risk_level", "high")).lower()
                risk_level = UnifiedRiskLevel(level_raw)
                patterns = [
                    CrossSignalPattern(str(p).lower()) for p in event.payload.get("patterns", [])
                ]
                return self.trigger_cascade(
                    entity_id=entity_id,
                    composite_score=score,
                    risk_level=risk_level,
                    patterns=patterns,
                    tenant_id=event.tenant_id,
                    source_event_id=event.event_id,
                    source_event_type=event.event_type.value,
                    reference_time=now,
                )
            if event.event_type in {
                EventType.WALLET_PROVISIONING_DECLINED,
                EventType.WALLET_TOKEN_SUSPENDED,
            }:
                return self._forward_wallet_signal(event, reference_time=now)
            if event.event_type in {
                EventType.APP_SCAM_BLOCKED,
                EventType.APP_SCAM_HOLD_RESOLVED,
            }:
                return self._handle_app_scam_event(event, reference_time=now)
            if event.event_type in {
                EventType.CARD_TESTING_ATTACK_DETECTED,
                EventType.BIN_THROTTLE_APPLIED,
            }:
                return self._handle_card_testing_event(event, reference_time=now)
            if event.event_type in {
                EventType.PROMO_ABUSE_DETECTED,
                EventType.LOYALTY_WALLET_FROZEN,
            }:
                return self._handle_promo_abuse_event(event, reference_time=now)
            if event.event_type in {
                EventType.BNPL_ABUSE_DETECTED,
                EventType.BNPL_PLAN_HELD,
            }:
                return self._handle_bnpl_event(event, reference_time=now)
            if event.event_type in {
                EventType.GIFT_CARD_ABUSE_DETECTED,
                EventType.GIFT_CARD_FROZEN,
            }:
                return self._handle_gift_card_event(event, reference_time=now)
            if event.event_type in {
                EventType.REFUND_ABUSE_DETECTED,
                EventType.REFUND_HELD,
            }:
                return self._handle_refund_event(event, reference_time=now)
            return None

    def _handle_app_scam_event(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        if (
            event.event_type is EventType.APP_SCAM_HOLD_RESOLVED
            and str(event.payload.get("status", "")).lower() != "confirmed_scam_cancelled"
        ):
            return None
        payee_id = str(event.payload.get("payee_account_id", "")).strip()
        sender_id = str(event.payload.get("sender_account_id", "")).strip()
        if not payee_id:
            return None
        raw_score = event.payload.get("risk_score")
        risk_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.88
        raw_amount = event.payload.get("amount")
        amount = float(raw_amount) if isinstance(raw_amount, (int, float)) else 0.0
        typology = str(event.payload.get("typology", "unknown"))
        return self.correlate_app_scam_incident(
            sender_account_id=sender_id or "unknown_sender",
            payee_account_id=payee_id,
            amount=amount,
            risk_score=risk_score,
            typology=typology,
            tenant_id=event.tenant_id,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            reference_time=reference_time,
        )

    def correlate_app_scam_incident(
        self,
        *,
        sender_account_id: str,
        payee_account_id: str,
        amount: float,
        risk_score: float = 0.88,
        typology: str = "unknown",
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Correlate a confirmed APP scam with MuleDetectionEngine, Orchestrator, and SOAR."""
        now = reference_time or datetime.now(UTC)
        action = BridgeRuleAction.CORRELATE_APP_SCAM_MULE
        with self._lock:
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=payee_account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=payee_account_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=payee_account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Beneficiary '{payee_account_id}' is within "
                        f"{self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                orch_sig_id: str | None = None
                mule_risk_score: float | None = None
                patterns: list[CrossSignalPattern] = []
                soar_exec_id: str | None = None
                effective_score = max(0.0, min(1.0, float(risk_score)))

                if self.policy.auto_forward_app_scam_signals and self.orchestrator is not None:
                    payee_sig = DomainRiskSignal(
                        entity_id=payee_account_id,
                        domain=RiskDomain.APP_SCAM,
                        score=effective_score,
                        tenant_id=tenant_id,
                        reason_codes=[f"app_scam:{typology}"],
                        metadata={
                            "sender_account_id": sender_account_id,
                            "amount": float(amount),
                            "typology": typology,
                        },
                    )
                    self.orchestrator.ingest_signal(payee_sig)
                    orch_sig_id = payee_sig.signal_id

                if self.policy.auto_correlate_mule_beneficiaries and self.mule_engine is not None:
                    self.mule_engine.store.record_transfer(
                        MuleTransferRecord(
                            transfer_id=f"app_scam_{uuid4().hex[:10]}",
                            account_id=payee_account_id,
                            counterparty_id=sender_account_id,
                            direction=TransferDirection.INBOUND,
                            amount=max(0.01, float(amount)),
                            timestamp=now,
                            tenant_id=tenant_id,
                            metadata={"source": "app_scam_correlation", "typology": typology},
                        )
                    )
                    mule_assessment = self.mule_engine.evaluate_account(payee_account_id, now=now)
                    mule_risk_score = mule_assessment.risk_score
                    if self.orchestrator is not None:
                        mule_sig = DomainRiskSignal(
                            entity_id=payee_account_id,
                            domain=RiskDomain.MULE,
                            score=max(mule_assessment.risk_score, round(effective_score * 0.85, 4)),
                            tenant_id=tenant_id,
                            reason_codes=["app_scam_beneficiary_mule_correlation"],
                            metadata={"mule_assessment_id": mule_assessment.assessment_id},
                        )
                        self.orchestrator.ingest_signal(mule_sig)

                risk_level = (
                    UnifiedRiskLevel.CRITICAL if effective_score >= 0.85 else UnifiedRiskLevel.HIGH
                )
                if self.orchestrator is not None and self.policy.auto_forward_app_scam_signals:
                    unified = self.orchestrator.evaluate_entity(
                        payee_account_id,
                        tenant_id=tenant_id,
                        reference_time=now,
                    )
                    patterns = list(unified.patterns_detected)
                    effective_score = max(effective_score, unified.composite_score)
                    risk_level = unified.risk_level

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    soar_assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=payee_account_id,
                        tenant_id=tenant_id,
                        composite_score=effective_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=patterns
                        or [CrossSignalPattern.APP_SCAM_TO_MULE_BENEFICIARY],
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        soar_assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=payee_account_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=payee_account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    orchestrator_signal_id=orch_sig_id,
                    detail=(
                        f"APP scam ({typology}) correlated to beneficiary '{payee_account_id}': "
                        f"SOAR={soar_exec_id or 'none'}, patterns={len(patterns)}"
                    ),
                    dispatched_at=now.isoformat(),
                    metadata={
                        "sender_account_id": sender_account_id,
                        "payee_account_id": payee_account_id,
                        "amount": float(amount),
                        "typology": typology,
                        "mule_risk_score": mule_risk_score,
                        "patterns_detected": [p.value for p in patterns],
                    },
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1

    def _handle_card_testing_event(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        merchant_id = str(event.payload.get("merchant_id", "")).strip()
        if not merchant_id:
            if (
                event.event_type is EventType.BIN_THROTTLE_APPLIED
                and str(event.payload.get("target_type", "")).lower() == "merchant"
            ):
                merchant_id = str(event.payload.get("target_value", "")).strip()
            if not merchant_id:
                return None
        bin_prefix = str(event.payload.get("bin_prefix") or event.payload.get("target_value") or "")
        ip_address = str(event.payload.get("ip_address", ""))
        raw_score = event.payload.get("risk_score")
        risk_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.88
        return self.correlate_card_testing_incident(
            merchant_id=merchant_id,
            bin_prefix=bin_prefix or "unknown",
            ip_address=ip_address or "unknown",
            risk_score=risk_score,
            tenant_id=event.tenant_id,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            reference_time=reference_time,
        )

    def correlate_card_testing_incident(
        self,
        *,
        merchant_id: str,
        bin_prefix: str = "unknown",
        ip_address: str = "unknown",
        risk_score: float = 0.88,
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Correlate a card-testing attack with Orchestrator, merchant throttling, and SOAR."""
        now = reference_time or datetime.now(UTC)
        action = BridgeRuleAction.CORRELATE_CARD_TESTING_MERCHANT
        with self._lock:
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=merchant_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=merchant_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=merchant_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Merchant '{merchant_id}' is within "
                        f"{self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                orch_sig_id: str | None = None
                merchant_throttle_id: str | None = None
                patterns: list[CrossSignalPattern] = []
                soar_exec_id: str | None = None
                effective_score = max(0.0, min(1.0, float(risk_score)))

                if self.policy.auto_forward_card_testing_signals and self.orchestrator is not None:
                    ct_sig = DomainRiskSignal(
                        entity_id=merchant_id,
                        domain=RiskDomain.CARD_TESTING,
                        score=effective_score,
                        tenant_id=tenant_id,
                        reason_codes=[f"card_testing:{bin_prefix}"],
                        metadata={"bin_prefix": bin_prefix, "ip_address": ip_address},
                    )
                    self.orchestrator.ingest_signal(ct_sig)
                    orch_sig_id = ct_sig.signal_id
                    gw_sig = DomainRiskSignal(
                        entity_id=merchant_id,
                        domain=RiskDomain.TRANSACTION,
                        score=round(effective_score * 0.85, 4),
                        tenant_id=tenant_id,
                        reason_codes=["card_testing_merchant_gateway_stress"],
                        metadata={"bin_prefix": bin_prefix},
                    )
                    self.orchestrator.ingest_signal(gw_sig)

                if (
                    self.policy.auto_protect_merchant_gateways
                    and self.card_testing_engine is not None
                ):
                    existing = self.card_testing_engine.store.list_throttles(
                        tenant_id=tenant_id,
                        target_type="merchant",
                        status=ThrottleStatus.ACTIVE,
                        limit=100,
                    )
                    matched = next((r for r in existing if r.target_value == merchant_id), None)
                    if matched is not None:
                        merchant_throttle_id = matched.throttle_id
                    else:
                        rule = BinThrottleRule(
                            target_type="merchant",
                            target_value=merchant_id,
                            reason=(
                                f"Bridge gateway protection for card-testing "
                                f"(bin={bin_prefix}, score={effective_score:.2f})"
                            ),
                            tenant_id=tenant_id,
                        )
                        self.card_testing_engine.store.record_throttle(rule)
                        merchant_throttle_id = rule.throttle_id

                risk_level = (
                    UnifiedRiskLevel.CRITICAL if effective_score >= 0.85 else UnifiedRiskLevel.HIGH
                )
                if self.orchestrator is not None and self.policy.auto_forward_card_testing_signals:
                    unified = self.orchestrator.evaluate_entity(
                        merchant_id,
                        tenant_id=tenant_id,
                        reference_time=now,
                    )
                    patterns = list(unified.patterns_detected)
                    effective_score = max(effective_score, unified.composite_score)
                    risk_level = unified.risk_level

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    soar_assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=merchant_id,
                        tenant_id=tenant_id,
                        composite_score=effective_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=patterns
                        or [CrossSignalPattern.CARD_TESTING_TO_MERCHANT_BUST_OUT],
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        soar_assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=merchant_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=merchant_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    orchestrator_signal_id=orch_sig_id,
                    detail=(
                        f"Card-testing (bin={bin_prefix}) correlated to merchant '{merchant_id}': "
                        f"SOAR={soar_exec_id or 'none'}, throttle={merchant_throttle_id or 'none'}"
                    ),
                    dispatched_at=now.isoformat(),
                    metadata={
                        "merchant_id": merchant_id,
                        "bin_prefix": bin_prefix,
                        "ip_address": ip_address,
                        "merchant_throttle_id": merchant_throttle_id,
                        "patterns_detected": [p.value for p in patterns],
                    },
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1

    def _handle_promo_abuse_event(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        account_id = str(event.payload.get("account_id", "")).strip()
        if not account_id:
            return None
        promo_code = str(event.payload.get("promo_code", "") or "unknown")
        raw_val = event.payload.get("promo_value", event.payload.get("frozen_value", 0.0))
        promo_value = float(raw_val) if isinstance(raw_val, (int, float)) else 0.0
        raw_score = event.payload.get("risk_score")
        risk_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.86
        return self.correlate_promo_abuse_incident(
            account_id=account_id,
            promo_code=promo_code,
            promo_value=promo_value,
            risk_score=risk_score,
            tenant_id=event.tenant_id,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            reference_time=reference_time,
        )

    def correlate_promo_abuse_incident(
        self,
        *,
        account_id: str,
        promo_code: str = "unknown",
        promo_value: float = 0.0,
        risk_score: float = 0.86,
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Correlate promo/loyalty abuse with Orchestrator, wallet freeze, and SOAR."""
        now = reference_time or datetime.now(UTC)
        action = BridgeRuleAction.CORRELATE_PROMO_ABUSE_RING
        with self._lock:
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=account_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Account '{account_id}' is within {self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                orch_sig_id: str | None = None
                wallet_freeze_id: str | None = None
                patterns: list[CrossSignalPattern] = []
                soar_exec_id: str | None = None
                effective_score = max(0.0, min(1.0, float(risk_score)))

                if self.policy.auto_forward_promo_abuse_signals and self.orchestrator is not None:
                    pa_sig = DomainRiskSignal(
                        entity_id=account_id,
                        domain=RiskDomain.PROMO_ABUSE,
                        score=effective_score,
                        tenant_id=tenant_id,
                        reason_codes=[f"promo_abuse:{promo_code}"],
                        metadata={"promo_code": promo_code, "promo_value": float(promo_value)},
                    )
                    self.orchestrator.ingest_signal(pa_sig)
                    orch_sig_id = pa_sig.signal_id
                    fp_sig = DomainRiskSignal(
                        entity_id=account_id,
                        domain=RiskDomain.FIRST_PARTY,
                        score=round(effective_score * 0.85, 4),
                        tenant_id=tenant_id,
                        reason_codes=["promo_abuse_first_party_ring_correlation"],
                        metadata={"promo_code": promo_code},
                    )
                    self.orchestrator.ingest_signal(fp_sig)

                if self.policy.auto_freeze_promo_wallets and self.promo_abuse_engine is not None:
                    existing_freeze = self.promo_abuse_engine.store.find_active_freeze(
                        account_id=account_id,
                        tenant_id=tenant_id,
                    )
                    if existing_freeze is not None:
                        wallet_freeze_id = existing_freeze.freeze_id
                    else:
                        freeze = LoyaltyWalletFreeze(
                            account_id=account_id,
                            event_id=source_event_id or f"ab_{uuid4().hex[:12]}",
                            frozen_value=max(0.0, float(promo_value)),
                            reason=(
                                f"Bridge wallet freeze for promo/loyalty abuse "
                                f"(code={promo_code}, score={effective_score:.2f})"
                            ),
                            tenant_id=tenant_id,
                        )
                        self.promo_abuse_engine.store.record_freeze(freeze)
                        wallet_freeze_id = freeze.freeze_id

                risk_level = (
                    UnifiedRiskLevel.CRITICAL if effective_score >= 0.85 else UnifiedRiskLevel.HIGH
                )
                if self.orchestrator is not None and self.policy.auto_forward_promo_abuse_signals:
                    unified = self.orchestrator.evaluate_entity(
                        account_id,
                        tenant_id=tenant_id,
                        reference_time=now,
                    )
                    patterns = list(unified.patterns_detected)
                    effective_score = max(effective_score, unified.composite_score)
                    risk_level = unified.risk_level

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    soar_assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=account_id,
                        tenant_id=tenant_id,
                        composite_score=effective_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=patterns
                        or [CrossSignalPattern.PROMO_ABUSE_TO_FIRST_PARTY_RING],
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        soar_assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=account_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    orchestrator_signal_id=orch_sig_id,
                    detail=(
                        f"Promo abuse (code={promo_code}) correlated to account '{account_id}': "
                        f"SOAR={soar_exec_id or 'none'}, freeze={wallet_freeze_id or 'none'}"
                    ),
                    dispatched_at=now.isoformat(),
                    metadata={
                        "account_id": account_id,
                        "promo_code": promo_code,
                        "promo_value": float(promo_value),
                        "wallet_freeze_id": wallet_freeze_id,
                        "patterns_detected": [p.value for p in patterns],
                    },
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1

    def _handle_bnpl_event(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        borrower_id = str(event.payload.get("borrower_id", "")).strip()
        if not borrower_id:
            return None
        merchant_id = str(event.payload.get("merchant_id", "") or "unknown")
        raw_principal = event.payload.get("principal_amount", 0.0)
        principal_amount = float(raw_principal) if isinstance(raw_principal, (int, float)) else 0.0
        raw_score = event.payload.get("risk_score")
        risk_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.87
        return self.correlate_bnpl_incident(
            borrower_id=borrower_id,
            merchant_id=merchant_id,
            principal_amount=principal_amount,
            risk_score=risk_score,
            tenant_id=event.tenant_id,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            reference_time=reference_time,
        )

    def correlate_bnpl_incident(
        self,
        *,
        borrower_id: str,
        merchant_id: str = "unknown",
        principal_amount: float = 0.0,
        risk_score: float = 0.87,
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Correlate BNPL stacking/FPD with Orchestrator, installment hold, and SOAR."""
        now = reference_time or datetime.now(UTC)
        action = BridgeRuleAction.CORRELATE_BNPL_FPD_RING
        with self._lock:
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=borrower_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=borrower_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=borrower_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Borrower '{borrower_id}' is within "
                        f"{self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                orch_sig_id: str | None = None
                plan_hold_id: str | None = None
                patterns: list[CrossSignalPattern] = []
                soar_exec_id: str | None = None
                effective_score = max(0.0, min(1.0, float(risk_score)))

                if self.policy.auto_forward_bnpl_signals and self.orchestrator is not None:
                    bnpl_sig = DomainRiskSignal(
                        entity_id=borrower_id,
                        domain=RiskDomain.BNPL_FRAUD,
                        score=effective_score,
                        tenant_id=tenant_id,
                        reason_codes=[f"bnpl_fraud:{merchant_id}"],
                        metadata={
                            "merchant_id": merchant_id,
                            "principal_amount": float(principal_amount),
                        },
                    )
                    self.orchestrator.ingest_signal(bnpl_sig)
                    orch_sig_id = bnpl_sig.signal_id
                    syn_sig = DomainRiskSignal(
                        entity_id=borrower_id,
                        domain=RiskDomain.SYNTHETIC_IDENTITY,
                        score=round(effective_score * 0.85, 4),
                        tenant_id=tenant_id,
                        reason_codes=["bnpl_synthetic_fpd_ring_correlation"],
                        metadata={"merchant_id": merchant_id},
                    )
                    self.orchestrator.ingest_signal(syn_sig)

                if self.policy.auto_hold_bnpl_plans and self.bnpl_engine is not None:
                    existing_holds = self.bnpl_engine.store.list_holds(
                        tenant_id=tenant_id,
                        borrower_id=borrower_id,
                        status=InstallmentHoldStatus.ACTIVE,
                        limit=1,
                    )
                    if existing_holds:
                        plan_hold_id = existing_holds[0].hold_id
                    else:
                        hold = InstallmentPlanHold(
                            borrower_id=borrower_id,
                            merchant_id=merchant_id,
                            event_id=source_event_id or f"ab_{uuid4().hex[:12]}",
                            principal_amount=max(0.0, float(principal_amount)),
                            reason=(
                                f"Bridge installment hold for BNPL stacking/FPD "
                                f"(merchant={merchant_id}, score={effective_score:.2f})"
                            ),
                            tenant_id=tenant_id,
                        )
                        self.bnpl_engine.store.record_hold(hold)
                        plan_hold_id = hold.hold_id

                risk_level = (
                    UnifiedRiskLevel.CRITICAL if effective_score >= 0.85 else UnifiedRiskLevel.HIGH
                )
                if self.orchestrator is not None and self.policy.auto_forward_bnpl_signals:
                    unified = self.orchestrator.evaluate_entity(
                        borrower_id,
                        tenant_id=tenant_id,
                        reference_time=now,
                    )
                    patterns = list(unified.patterns_detected)
                    effective_score = max(effective_score, unified.composite_score)
                    risk_level = unified.risk_level

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    soar_assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=borrower_id,
                        tenant_id=tenant_id,
                        composite_score=effective_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=patterns
                        or [CrossSignalPattern.BNPL_STACKING_TO_SYNTHETIC_FPD_RING],
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        soar_assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=borrower_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=borrower_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    orchestrator_signal_id=orch_sig_id,
                    detail=(
                        f"BNPL stacking/FPD (merchant={merchant_id}) correlated to borrower "
                        f"'{borrower_id}': SOAR={soar_exec_id or 'none'}, "
                        f"hold={plan_hold_id or 'none'}"
                    ),
                    dispatched_at=now.isoformat(),
                    metadata={
                        "borrower_id": borrower_id,
                        "merchant_id": merchant_id,
                        "principal_amount": float(principal_amount),
                        "plan_hold_id": plan_hold_id,
                        "patterns_detected": [p.value for p in patterns],
                    },
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1

    def _handle_gift_card_event(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        account_id = str(event.payload.get("account_id", "")).strip()
        if not account_id:
            return None
        card_id = str(event.payload.get("card_id", "") or "unknown")
        merchant_id = str(event.payload.get("merchant_id", "") or "unknown")
        raw_amount = event.payload.get("amount", 0.0)
        amount = float(raw_amount) if isinstance(raw_amount, (int, float)) else 0.0
        raw_score = event.payload.get("risk_score")
        risk_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.88
        return self.correlate_gift_card_incident(
            account_id=account_id,
            card_id=card_id,
            merchant_id=merchant_id,
            amount=amount,
            risk_score=risk_score,
            tenant_id=event.tenant_id,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            reference_time=reference_time,
        )

    def correlate_gift_card_incident(
        self,
        *,
        account_id: str,
        card_id: str = "unknown",
        merchant_id: str = "unknown",
        amount: float = 0.0,
        risk_score: float = 0.88,
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Correlate gift-card cash-out risk with Orchestrator, card freeze, and SOAR."""
        now = reference_time or datetime.now(UTC)
        action = BridgeRuleAction.CORRELATE_GIFT_CARD_CASHOUT_RING
        with self._lock:
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=account_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Account '{account_id}' is within {self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                orch_sig_id: str | None = None
                freeze_id: str | None = None
                patterns: list[CrossSignalPattern] = []
                soar_exec_id: str | None = None
                effective_score = max(0.0, min(1.0, float(risk_score)))

                if self.policy.auto_forward_gift_card_signals and self.orchestrator is not None:
                    gc_sig = DomainRiskSignal(
                        entity_id=account_id,
                        domain=RiskDomain.GIFT_CARD_FRAUD,
                        score=effective_score,
                        tenant_id=tenant_id,
                        reason_codes=[f"gift_card_fraud:{merchant_id}"],
                        metadata={
                            "card_id": card_id,
                            "merchant_id": merchant_id,
                            "amount": float(amount),
                        },
                    )
                    self.orchestrator.ingest_signal(gc_sig)
                    orch_sig_id = gc_sig.signal_id
                    mule_sig = DomainRiskSignal(
                        entity_id=account_id,
                        domain=RiskDomain.MULE,
                        score=round(effective_score * 0.85, 4),
                        tenant_id=tenant_id,
                        reason_codes=["gift_card_mule_cashout_ring_correlation"],
                        metadata={"card_id": card_id, "merchant_id": merchant_id},
                    )
                    self.orchestrator.ingest_signal(mule_sig)

                if self.policy.auto_freeze_gift_cards and self.gift_card_engine is not None:
                    existing_freezes = [
                        item
                        for item in self.gift_card_engine.store.list_freezes(
                            tenant_id=tenant_id,
                            status=GiftCardFreezeStatus.ACTIVE,
                            limit=100,
                        )
                        if item.card_id == card_id or item.account_id == account_id
                    ]
                    if existing_freezes:
                        freeze_id = existing_freezes[0].freeze_id
                    else:
                        freeze = GiftCardFreezeRecord(
                            account_id=account_id,
                            card_id=card_id,
                            merchant_id=merchant_id,
                            event_id=source_event_id or f"ab_{uuid4().hex[:12]}",
                            amount=max(0.0, float(amount)),
                            reason=(
                                f"Bridge protective freeze for gift-card cash-out risk "
                                f"(card={card_id}, merchant={merchant_id}, "
                                f"score={effective_score:.2f})"
                            ),
                            tenant_id=tenant_id,
                        )
                        self.gift_card_engine.store.record_freeze(freeze)
                        freeze_id = freeze.freeze_id

                risk_level = (
                    UnifiedRiskLevel.CRITICAL if effective_score >= 0.85 else UnifiedRiskLevel.HIGH
                )
                if self.orchestrator is not None and self.policy.auto_forward_gift_card_signals:
                    unified = self.orchestrator.evaluate_entity(
                        account_id,
                        tenant_id=tenant_id,
                        reference_time=now,
                    )
                    patterns = list(unified.patterns_detected)
                    effective_score = max(effective_score, unified.composite_score)
                    risk_level = unified.risk_level

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    soar_assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=account_id,
                        tenant_id=tenant_id,
                        composite_score=effective_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=patterns
                        or [CrossSignalPattern.GIFT_CARD_TO_MULE_CASHOUT_RING],
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        soar_assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=account_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    orchestrator_signal_id=orch_sig_id,
                    detail=(
                        f"Gift-card cash-out (card={card_id}, merchant={merchant_id}) correlated "
                        f"to account '{account_id}': SOAR={soar_exec_id or 'none'}, "
                        f"freeze={freeze_id or 'none'}"
                    ),
                    dispatched_at=now.isoformat(),
                    metadata={
                        "account_id": account_id,
                        "card_id": card_id,
                        "merchant_id": merchant_id,
                        "amount": float(amount),
                        "freeze_id": freeze_id,
                        "patterns_detected": [p.value for p in patterns],
                    },
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1

    def _handle_refund_event(
        self,
        event: FraudDomainEvent,
        *,
        reference_time: datetime,
    ) -> BridgeDispatchRecord | None:
        account_id = str(event.payload.get("account_id", "")).strip()
        if not account_id:
            return None
        order_id = str(event.payload.get("order_id", "") or "unknown")
        merchant_id = str(event.payload.get("merchant_id", "") or "unknown")
        raw_amount = event.payload.get("refund_amount", 0.0)
        refund_amount = float(raw_amount) if isinstance(raw_amount, (int, float)) else 0.0
        raw_score = event.payload.get("risk_score")
        risk_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.88
        return self.correlate_refund_incident(
            account_id=account_id,
            order_id=order_id,
            merchant_id=merchant_id,
            refund_amount=refund_amount,
            risk_score=risk_score,
            tenant_id=event.tenant_id,
            source_event_id=event.event_id,
            source_event_type=event.event_type.value,
            reference_time=reference_time,
        )

    def correlate_refund_incident(
        self,
        *,
        account_id: str,
        order_id: str = "unknown",
        merchant_id: str = "unknown",
        refund_amount: float = 0.0,
        risk_score: float = 0.88,
        tenant_id: str = "default",
        source_event_id: str | None = None,
        source_event_type: str = "manual",
        reference_time: datetime | None = None,
    ) -> BridgeDispatchRecord:
        """Correlate refund abuse risk with Orchestrator, refund hold, and SOAR."""
        now = reference_time or datetime.now(UTC)
        action = BridgeRuleAction.CORRELATE_REFUND_ABUSE_RING
        with self._lock:
            if not self.policy.enabled:
                skipped = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_DISABLED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail="Automation bridge is currently paused/disabled",
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(skipped)
                self._emit_bridge_event(skipped)
                return skipped

            if self.store.is_in_cooldown(
                tenant_id=tenant_id,
                entity_id=account_id,
                action=action,
                cooldown_seconds=self.policy.cooldown_seconds,
                reference_time=now,
            ):
                cooled = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.SKIPPED_COOLDOWN,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    detail=(
                        f"Account '{account_id}' is within {self.policy.cooldown_seconds}s cooldown"
                    ),
                    dispatched_at=now.isoformat(),
                )
                self.store.save_dispatch(cooled)
                self._emit_bridge_event(cooled)
                return cooled

            self._reentrancy_depth += 1
            try:
                orch_sig_id: str | None = None
                hold_id: str | None = None
                patterns: list[CrossSignalPattern] = []
                soar_exec_id: str | None = None
                effective_score = max(0.0, min(1.0, float(risk_score)))

                if self.policy.auto_forward_refund_signals and self.orchestrator is not None:
                    rf_sig = DomainRiskSignal(
                        entity_id=account_id,
                        domain=RiskDomain.REFUND_FRAUD,
                        score=effective_score,
                        tenant_id=tenant_id,
                        reason_codes=[f"refund_fraud:{merchant_id}"],
                        metadata={
                            "order_id": order_id,
                            "merchant_id": merchant_id,
                            "refund_amount": float(refund_amount),
                        },
                    )
                    self.orchestrator.ingest_signal(rf_sig)
                    orch_sig_id = rf_sig.signal_id
                    fp_sig = DomainRiskSignal(
                        entity_id=account_id,
                        domain=RiskDomain.FIRST_PARTY,
                        score=round(effective_score * 0.85, 4),
                        tenant_id=tenant_id,
                        reason_codes=["refund_first_party_abuse_ring_correlation"],
                        metadata={"order_id": order_id, "merchant_id": merchant_id},
                    )
                    self.orchestrator.ingest_signal(fp_sig)

                if self.policy.auto_hold_refunds and self.refund_engine is not None:
                    existing_holds = [
                        item
                        for item in self.refund_engine.store.list_holds(
                            tenant_id=tenant_id,
                            status=RefundHoldStatus.ACTIVE,
                            limit=100,
                        )
                        if item.order_id == order_id or item.account_id == account_id
                    ]
                    if existing_holds:
                        hold_id = existing_holds[0].hold_id
                    else:
                        hold = RefundHoldRecord(
                            account_id=account_id,
                            order_id=order_id,
                            merchant_id=merchant_id,
                            event_id=source_event_id or f"ab_{uuid4().hex[:12]}",
                            refund_amount=max(0.0, float(refund_amount)),
                            reason=(
                                f"Bridge protective hold for refund abuse risk "
                                f"(order={order_id}, merchant={merchant_id}, "
                                f"score={effective_score:.2f})"
                            ),
                            tenant_id=tenant_id,
                        )
                        self.refund_engine.store.record_hold(hold)
                        hold_id = hold.hold_id

                risk_level = (
                    UnifiedRiskLevel.CRITICAL if effective_score >= 0.85 else UnifiedRiskLevel.HIGH
                )
                if self.orchestrator is not None and self.policy.auto_forward_refund_signals:
                    unified = self.orchestrator.evaluate_entity(
                        account_id,
                        tenant_id=tenant_id,
                        reference_time=now,
                    )
                    patterns = list(unified.patterns_detected)
                    effective_score = max(effective_score, unified.composite_score)
                    risk_level = unified.risk_level

                min_rank = _RISK_ORDER[UnifiedRiskLevel(self.policy.min_soar_risk_level)]
                if (
                    self.policy.auto_trigger_soar
                    and self.soar_engine is not None
                    and _RISK_ORDER[risk_level] >= min_rank
                ):
                    soar_assessment = UnifiedRiskAssessment(
                        assessment_id=source_event_id or f"ora_{uuid4().hex[:12]}",
                        entity_id=account_id,
                        tenant_id=tenant_id,
                        composite_score=effective_score,
                        risk_level=risk_level,
                        action=OrchestratorAction.BLOCK_AND_ESCALATE,
                        patterns_detected=patterns
                        or [CrossSignalPattern.REFUND_TO_FIRST_PARTY_ABUSE_RING],
                    )
                    soar_rec = self.soar_engine.execute_for_assessment(
                        soar_assessment,
                        reference_time=now,
                    )
                    soar_exec_id = soar_rec.execution_id

                self.store.record_cooldown(
                    tenant_id=tenant_id,
                    entity_id=account_id,
                    action=action,
                    reference_time=now,
                )
                record = BridgeDispatchRecord(
                    entity_id=account_id,
                    tenant_id=tenant_id,
                    action=action,
                    status=BridgeDispatchStatus.EXECUTED,
                    source_event_id=source_event_id,
                    source_event_type=source_event_type,
                    soar_execution_id=soar_exec_id,
                    orchestrator_signal_id=orch_sig_id,
                    detail=(
                        f"Refund abuse (order={order_id}, merchant={merchant_id}) correlated "
                        f"to account '{account_id}': SOAR={soar_exec_id or 'none'}, "
                        f"hold={hold_id or 'none'}"
                    ),
                    dispatched_at=now.isoformat(),
                    metadata={
                        "account_id": account_id,
                        "order_id": order_id,
                        "merchant_id": merchant_id,
                        "refund_amount": float(refund_amount),
                        "hold_id": hold_id,
                        "patterns_detected": [p.value for p in patterns],
                    },
                )
                self.store.save_dispatch(record)
                self._emit_bridge_event(record)
                return record
            finally:
                self._reentrancy_depth -= 1
