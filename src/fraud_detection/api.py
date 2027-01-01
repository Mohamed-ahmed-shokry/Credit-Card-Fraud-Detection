"""FastAPI application for online fraud scoring."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import secrets
import time
from collections.abc import AsyncIterator, Callable, Collection
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Annotated, Any, Self, cast
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from fraud_detection import __version__
from fraud_detection.aml import (
    AmlAssessment,
    AmlEngine,
    AmlRiskLevel,
    AmlTransactionEvent,
    AmlTypology,
    SarDossier,
    SarManager,
    SarStatus,
    TransactionDirection,
    WatchlistEntry,
    WatchlistType,
)
from fraud_detection.app_scam import (
    AppPaymentContext,
    AppScamAssessment,
    AppScamDefenseEngine,
    CoolingOffHoldStatus,
    ScamCoolingOffHold,
    ScamInterventionAction,
    ScamRiskLevel,
    ScamSignalType,
    ScamTypology,
)
from fraud_detection.ato import (
    AccountMutationRecord,
    AccountMutationType,
    AccountProfile,
    AtoEngine,
    AtoRiskAssessment,
    LoginEvent,
    LoginOutcome,
)
from fraud_detection.audit import (
    AuditSink,
    JsonlAuditSink,
    NullAuditSink,
    _mask_pans_in_string,
    build_challenger_retrained_audit_event,
    build_delayed_label_audit_event,
    build_device_anomaly_audit_event,
    build_merchant_anomaly_audit_event,
    build_model_promoted_audit_event,
    build_pipeline_chaos_audit_event,
    build_pipeline_replay_audit_event,
    build_retraining_trigger_audit_event,
    build_scoring_audit_event,
    build_shadow_scoring_audit_event,
)
from fraud_detection.automation_bridge import (
    BridgeDispatchRecord,
    BridgeDispatchStatus,
    BridgePolicy,
    BridgeRuleAction,
    CrossEngineAutomationBridge,
)
from fraud_detection.bnpl_fraud import (
    BnplApplicationEvent,
    BnplAssessment,
    BnplDefenseAction,
    BnplFraudDefenseEngine,
    BnplPlanType,
    BnplRiskLevel,
    BnplSignalType,
    InstallmentHoldStatus,
    InstallmentPlanHold,
)
from fraud_detection.card_testing import (
    AuthOutcome,
    AuthProbeEvent,
    BinThrottleRule,
    CardTestingAction,
    CardTestingAssessment,
    CardTestingDefenseEngine,
    CardTestingRiskLevel,
    CardTestingSignalType,
    ThrottleStatus,
)
from fraud_detection.cases import (
    CaseAssignmentError,
    CaseDisposition,
    CaseManager,
    CaseNotFoundError,
    CasePriority,
    CaseStatus,
    CaseValidationError,
    DisputeEvidencePackage,
    EvidencePackagingError,
    FraudCase,
    InvalidCaseStateTransitionError,
)
from fraud_detection.challenge import (
    ChallengeError,
    ChallengeExpiredError,
    ChallengeLockedOutError,
    ChallengeManager,
    ChallengeMaxAttemptsExceededError,
    ChallengeMethod,
    ChallengeSessionNotFoundError,
    InvalidChallengeTokenError,
    RateLimitExceededError,
)
from fraud_detection.chargeback import (
    CardScheme,
    ChargebackCategory,
    ChargebackDispute,
    ChargebackManager,
    ChargebackStage,
    DisputeNotFoundError,
    DisputeValidationError,
    InvalidDisputeStateTransitionError,
)
from fraud_detection.device import (
    DeviceFeatureExtractor,
    DeviceFingerprint,
    DeviceFingerprintError,
    DeviceHasher,
    DeviceTracker,
    DeviceTrackerConfig,
)
from fraud_detection.evaluation import DecisionAction, TieredThresholds
from fraud_detection.events import (
    EventBus,
    EventDeliveryStatus,
    EventType,
    FraudDomainEvent,
    SubscriptionError,
    WebhookSubscription,
)
from fraud_detection.explanations import ExplanationProvider
from fraud_detection.features import FeatureStoreProtocol, FileFeatureStore
from fraud_detection.feedback import (
    DelayedLabelRecord,
    DisputeType,
    FeedbackError,
    FeedbackSurveillanceAnalyzer,
    LabelIngestionStore,
    LabelMaturationCurve,
    LabelSource,
    RealizedMetricsReport,
    RetrainingTriggerPolicy,
    match_labels_with_audit_log,
    partition_into_cohorts,
)
from fraud_detection.first_party_fraud import (
    ClaimOutcome,
    FirstPartyAccountProfile,
    FirstPartyAction,
    FirstPartyAssessment,
    FirstPartyEventRecord,
    FirstPartyFraudEngine,
    FirstPartyRiskLevel,
    OrderClaimType,
)
from fraud_detection.geolocation import (
    GeoCoordinates,
    GeoFeatureConfig,
    GeoFeatureExtractor,
    GeoLocationEvent,
    GeoLocationTracker,
    IPGeoResolver,
)
from fraud_detection.gift_card_fraud import (
    GiftCardActionType,
    GiftCardAssessment,
    GiftCardDefenseAction,
    GiftCardEvent,
    GiftCardFraudDefenseEngine,
    GiftCardFreezeRecord,
    GiftCardFreezeStatus,
    GiftCardRiskLevel,
    GiftCardSignalType,
    GiftCardType,
)
from fraud_detection.graph import (
    EntityGraph,
    EntityType,
    FraudRingDetector,
    GraphConfig,
)
from fraud_detection.merchant import (
    MerchantFeatureExtractor,
    MerchantRiskError,
    MerchantTracker,
    MerchantTrackerConfig,
    MerchantTransactionEvent,
    resolve_mcc_profile,
)
from fraud_detection.model import FraudModel, ModelArtifactError, load_model
from fraud_detection.mule_detection import (
    ExfiltrationChannel,
    MuleAccountProfile,
    MuleAssessment,
    MuleDetectionEngine,
    MuleTransferRecord,
    TransferDirection,
)
from fraud_detection.pipeline import (
    DecisionGraph,
    DecisionGraphExecutor,
    StageCircuitState,
    StageFaultSpec,
    StageFaultType,
    create_default_fraud_pipeline,
    optimize_counterfactual_pipeline,
    replay_audit_log_through_pipeline,
    simulate_pipeline_chaos,
)
from fraud_detection.promo_abuse import (
    LoyaltyWalletFreeze,
    PromoAbuseAssessment,
    PromoAbuseDefenseEngine,
    PromoAbuseSignalType,
    PromoActivityEvent,
    PromoDefenseAction,
    PromoEventType,
    PromoRiskLevel,
    WalletFreezeStatus,
)
from fraud_detection.recalibration import BaseRecalibrator
from fraud_detection.refund_fraud import (
    RefundActionType,
    RefundAssessment,
    RefundDefenseAction,
    RefundEvent,
    RefundFraudDefenseEngine,
    RefundHoldRecord,
    RefundHoldStatus,
    RefundMethod,
    RefundRiskLevel,
    RefundSignalType,
)
from fraud_detection.retraining import (
    ChallengerSafetyVerifier,
    ChallengerTrainer,
    ChallengerVerificationReport,
    RetrainingConfig,
    RetrainingDatasetBuilder,
    RetrainingError,
    VerificationError,
    VerificationStatus,
    export_certified_candidate,
    verify_certified_candidate,
)
from fraud_detection.risk_orchestrator import (
    CrossSignalPattern,
    DomainRiskSignal,
    EntityRiskProfile,
    OrchestratorAction,
    RiskDomain,
    UnifiedRiskAssessment,
    UnifiedRiskLevel,
    UnifiedRiskOrchestrator,
)
from fraud_detection.routing import (
    CanaryConfig,
    CanaryStatus,
    ChampionChallengerRouter,
    ModelRole,
    RoutingMetricsTracker,
    RoutingPolicy,
    TrafficSplitStrategy,
)
from fraud_detection.rules import RulePrecedence, RuleSet
from fraud_detection.soar import (
    ActiveContainmentRecord,
    ContainmentControlType,
    PlaybookExecutionRecord,
    PlaybookRunStatus,
    ResponsePlaybook,
    SoarEngine,
)
from fraud_detection.subscription_abuse import (
    PlanTier,
    SubscriptionAbuseDefenseEngine,
    SubscriptionActionType,
    SubscriptionAssessment,
    SubscriptionDefenseAction,
    SubscriptionEvent,
    SubscriptionFreezeRecord,
    SubscriptionFreezeStatus,
    SubscriptionRiskLevel,
    SubscriptionSignalType,
)
from fraud_detection.synthetic_identity import (
    AuthorizedUserRecord,
    IdentityProfile,
    SifAction,
    SifAssessment,
    SifRiskLevel,
    SyntheticIdentityEngine,
)
from fraud_detection.telemetry import (
    DEFAULT_OTLP_TIMEOUT_SECONDS,
    DEFAULT_SERVICE_NAME,
    OTLP_ENDPOINT_ENVIRONMENT_VARIABLE,
    OTLP_SERVICE_NAME_ENVIRONMENT_VARIABLE,
    NullTraceExporter,
    OTLPHttpTraceExporter,
    TraceContext,
    TraceExporter,
    TraceSpan,
    parse_traceparent,
)
from fraud_detection.tenant import (
    RuleInheritanceMode,
    TenantContext,
    TenantNotFoundError,
    TenantRegistry,
    TenantRiskProfile,
    TenantStatus,
    TenantTier,
    TenantValidationError,
)
from fraud_detection.velocity import (
    VelocityConfig,
    VelocityWindowBuffer,
    enrich_record_velocity,
)
from fraud_detection.wallet_fraud import (
    ProvisioningPath,
    TokenStatus,
    WalletFraudEngine,
    WalletProvider,
    WalletProvisioningRequest,
    WalletRiskAssessment,
    WalletTokenRecord,
)

MODEL_PATH_ENVIRONMENT_VARIABLE = "FRAUD_MODEL_PATH"
AUDIT_LOG_ENVIRONMENT_VARIABLE = "FRAUD_AUDIT_LOG_PATH"
FALLBACK_MODE_ENVIRONMENT_VARIABLE = "FRAUD_FALLBACK_MODE"
FALLBACK_SCORE_ENVIRONMENT_VARIABLE = "FRAUD_FALLBACK_SCORE"
FALLBACK_AMOUNT_THRESHOLD_ENVIRONMENT_VARIABLE = "FRAUD_FALLBACK_AMOUNT_THRESHOLD"
DEGRADED_MODE_ENVIRONMENT_VARIABLE = "FRAUD_DEGRADED_MODE"
SHADOW_MODEL_PATH_ENVIRONMENT_VARIABLE = "FRAUD_SHADOW_MODEL_PATH"
ATTESTATION_PATH_ENVIRONMENT_VARIABLE = "FRAUD_ATTESTATION_PATH"
TRUST_BUNDLE_PATH_ENVIRONMENT_VARIABLE = "FRAUD_TRUST_BUNDLE_PATH"
CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE = "FRAUD_CIRCUIT_BREAKER_ENABLED"
CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE = "FRAUD_CIRCUIT_BREAKER_FAILURE_THRESHOLD"
CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE = "FRAUD_CIRCUIT_BREAKER_RECOVERY_TIMEOUT"
CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE = "FRAUD_CIRCUIT_BREAKER_LATENCY_BUDGET_MS"
OTLP_TIMEOUT_ENVIRONMENT_VARIABLE = "FRAUD_OTLP_TIMEOUT_SECONDS"
API_KEYS_ENVIRONMENT_VARIABLE = "FRAUD_API_KEYS"
RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE = "FRAUD_RATE_LIMIT_REQUESTS"
RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE = "FRAUD_RATE_LIMIT_WINDOW_SECONDS"
MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE = "FRAUD_MAX_CONCURRENT_SCORING"
ENABLE_CHAOS_HEADER_ENVIRONMENT_VARIABLE = "FRAUD_ENABLE_CHAOS_HEADER"
RULES_PATH_ENVIRONMENT_VARIABLE = "FRAUD_RULES_PATH"
RULE_PRECEDENCE_ENVIRONMENT_VARIABLE = "FRAUD_RULE_PRECEDENCE"
VELOCITY_CONFIG_PATH_ENVIRONMENT_VARIABLE = "FRAUD_VELOCITY_CONFIG_PATH"
FEATURE_STORE_PATH_ENVIRONMENT_VARIABLE = "FRAUD_FEATURE_STORE_PATH"
CHALLENGER_MODEL_PATH_ENVIRONMENT_VARIABLE = "FRAUD_CHALLENGER_MODEL_PATH"
ROUTING_STRATEGY_ENVIRONMENT_VARIABLE = "FRAUD_ROUTING_STRATEGY"
CHALLENGER_WEIGHT_ENVIRONMENT_VARIABLE = "FRAUD_CHALLENGER_WEIGHT"
ROUTING_ENTITY_KEY_ENVIRONMENT_VARIABLE = "FRAUD_ROUTING_ENTITY_KEY"
CANARY_MAX_DISCREPANCY_ENVIRONMENT_VARIABLE = "FRAUD_CANARY_MAX_DISCREPANCY"
CANARY_MAX_DIVERGENCE_ENVIRONMENT_VARIABLE = "FRAUD_CANARY_MAX_DIVERGENCE"
CANARY_AUTO_ROLLBACK_ENVIRONMENT_VARIABLE = "FRAUD_CANARY_AUTO_ROLLBACK"
PIPELINE_ENABLED_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_ENABLED"
PIPELINE_CACHE_ENABLED_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_CACHE_ENABLED"
PIPELINE_SPECULATIVE_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_SPECULATIVE_ENABLED"
PIPELINE_CACHE_TTL_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_CACHE_TTL_SECONDS"
PIPELINE_CACHE_SIZE_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_CACHE_MAX_SIZE"
PIPELINE_CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_CIRCUIT_BREAKER_ENABLED"
PIPELINE_CIRCUIT_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE = "FRAUD_PIPELINE_CIRCUIT_FAILURE_THRESHOLD"
PIPELINE_CIRCUIT_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE = (
    "FRAUD_PIPELINE_CIRCUIT_RECOVERY_TIMEOUT_SECONDS"
)
GRAPH_WINDOW_SECONDS_ENVIRONMENT_VARIABLE = "FRAUD_GRAPH_WINDOW_SECONDS"
MAX_GRAPH_NODES_ENVIRONMENT_VARIABLE = "FRAUD_MAX_GRAPH_NODES"
GEO_WINDOW_SECONDS_ENVIRONMENT_VARIABLE = "FRAUD_GEO_WINDOW_SECONDS"
GEO_MAX_SPEED_KMH_ENVIRONMENT_VARIABLE = "FRAUD_GEO_MAX_SPEED_KMH"
DEVICE_WINDOW_SECONDS_ENVIRONMENT_VARIABLE = "FRAUD_DEVICE_WINDOW_SECONDS"
DEVICE_CARD_CYCLING_THRESHOLD_ENVIRONMENT_VARIABLE = "FRAUD_DEVICE_CARD_CYCLING_THRESHOLD"
DEVICE_CYCLING_THRESHOLD_ENVIRONMENT_VARIABLE = "FRAUD_DEVICE_CYCLING_THRESHOLD"
DEVICE_MAX_DEVICES_ENVIRONMENT_VARIABLE = "FRAUD_DEVICE_MAX_DEVICES"
MERCHANT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE = "FRAUD_MERCHANT_WINDOW_SECONDS"
MERCHANT_MAX_MERCHANTS_ENVIRONMENT_VARIABLE = "FRAUD_MERCHANT_MAX_MERCHANTS"
MERCHANT_CHARGEBACK_RATE_THRESHOLD_ENVIRONMENT_VARIABLE = "FRAUD_MERCHANT_CHARGEBACK_RATE_THRESHOLD"
REQUEST_ID_HEADER = "X-Request-ID"
PROCESS_TIME_HEADER = "X-Process-Time-Ms"
MAX_REQUEST_BODY_BYTES = 2 * 1024 * 1024
RATE_LIMIT_TRACKED_KEY_LIMIT = 10_000
SHADOW_SHUTDOWN_TIMEOUT_SECONDS = 5.0
OPERATIONAL_PATHS = frozenset(
    {
        "/health",
        "/metrics",
        "/live",
        "/ready",
        "/v1/routing/status",
        "/v1/routing/rollback",
        "/v1/routing/reset",
        "/v1/features/stats",
        "/v1/pipeline/topology",
        "/v1/pipeline/cache/stats",
        "/v1/pipeline/cache/clear",
        "/v1/pipeline/circuits",
        "/v1/pipeline/circuits/reset",
        "/v1/pipeline/chaos",
        "/v1/graph/stats",
        "/v1/graph/rings",
        "/v1/graph/reset",
        "/v1/geo/stats",
        "/v1/geo/assess",
        "/v1/geo/reset",
        "/v1/device/stats",
        "/v1/device/assess",
        "/v1/device/reset",
        "/v1/merchant/stats",
        "/v1/merchant/assess",
        "/v1/merchant/reset",
        "/v1/tenants",
        "/v1/tenants/",
        "/v1/webhooks",
        "/v1/webhooks/",
        "/v1/webhooks/dlq",
        "/v1/webhooks/dlq/replay",
        "/v1/challenges",
        "/v1/challenges/",
        "/v1/cases",
        "/v1/cases/",
        "/v1/cases/summary",
        "/v1/chargebacks",
        "/v1/chargebacks/",
        "/v1/chargebacks/summary",
        "/v1/chargebacks/webhook",
        "/v1/ato/login",
        "/v1/ato/evaluate",
        "/v1/ato/assessments",
        "/v1/aml/transactions/monitor",
        "/v1/aml/watchlist/screen",
        "/v1/aml/alerts",
        "/v1/aml/sar",
        "/v1/sif/evaluate",
        "/v1/sif/assessments",
        "/v1/sif/profiles",
        "/v1/mule/transfers",
        "/v1/mule/evaluate",
        "/v1/mule/assessments",
        "/v1/mule/accounts",
        "/v1/mule/metrics",
        "/v1/first-party/events",
        "/v1/first-party/evaluate",
        "/v1/first-party/assessments",
        "/v1/first-party/accounts",
        "/v1/first-party/metrics",
    }
)
UNMATCHED_ROUTE_LABEL = "unmatched"
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
logger = logging.getLogger(__name__)

TransactionValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]


@dataclass(frozen=True)
class _RateLimitDecision:
    """Outcome of one fixed-window rate-limit check."""

    allowed: bool
    remaining: int
    retry_after_seconds: int


@dataclass(frozen=True)
class _OperationalStatus:
    """Fallback, degraded, circuit-breaker, shadow, and rules detail for operational endpoints."""

    fallback_mode: str
    degraded_mode: bool
    circuit_breaker: dict[str, Any] | None
    shadow_model_version: str | None
    rules_count: int | None = None
    rule_precedence: str | None = None
    velocity_enabled: bool | None = None
    velocity_entities_count: int | None = None
    recalibration_enabled: bool | None = None
    recalibration_method: str | None = None
    routing_strategy: str | None = None
    challenger_model_version: str | None = None
    canary_status: str | None = None
    features_enabled: bool | None = None
    features_views_count: int | None = None
    features_entities_count: int | None = None
    pipeline_enabled: bool | None = None
    pipeline_nodes_count: int | None = None
    geo_enabled: bool | None = None
    geo_entities_count: int | None = None

    def response_fields(self) -> dict[str, Any]:
        """Return the response fields shared by `/health` and `/ready`."""
        fields: dict[str, Any] = {
            "degraded_mode": True if self.degraded_mode else None,
            "fallback_mode": self.fallback_mode if self.fallback_mode != "raise" else None,
            "circuit_breaker": self.circuit_breaker,
            "shadow_model_version": self.shadow_model_version,
        }
        if self.rules_count is not None:
            fields["rules_count"] = self.rules_count
        if self.rule_precedence is not None:
            fields["rule_precedence"] = self.rule_precedence
        if self.velocity_enabled is not None:
            fields["velocity_enabled"] = self.velocity_enabled
        if self.velocity_entities_count is not None:
            fields["velocity_entities_count"] = self.velocity_entities_count
        if self.recalibration_enabled is not None:
            fields["recalibration_enabled"] = self.recalibration_enabled
        if self.recalibration_method is not None:
            fields["recalibration_method"] = self.recalibration_method
        if self.routing_strategy is not None:
            fields["routing_strategy"] = self.routing_strategy
        if self.challenger_model_version is not None:
            fields["challenger_model_version"] = self.challenger_model_version
        if self.canary_status is not None:
            fields["canary_status"] = self.canary_status
        if self.features_enabled is not None:
            fields["features_enabled"] = self.features_enabled
        if self.features_views_count is not None:
            fields["features_views_count"] = self.features_views_count
        if self.features_entities_count is not None:
            fields["features_entities_count"] = self.features_entities_count
        if self.pipeline_enabled is not None:
            fields["pipeline_enabled"] = self.pipeline_enabled
        if self.pipeline_nodes_count is not None:
            fields["pipeline_nodes_count"] = self.pipeline_nodes_count
        if self.geo_enabled is not None:
            fields["geo_enabled"] = self.geo_enabled
        if self.geo_entities_count is not None:
            fields["geo_entities_count"] = self.geo_entities_count
        return fields


class _ScoringOverloadedError(Exception):
    """Raised internally when the scoring concurrency cap sheds a request."""


class _RateLimiter:
    """Simple in-memory rate limiter using fixed window."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, list[float]] = {}
        self._last_eviction = 0.0

    @property
    def tracked_clients(self) -> int:
        """Number of clients currently tracked in the window."""
        return len(self._requests)

    def _evict_idle_keys(self, window_start: float) -> None:
        """Drop clients with no request inside the current window.

        Without this the in-memory window grows with every client address the process
        ever sees, which is unbounded for a long-lived server.
        """
        stale = [
            key
            for key, timestamps in self._requests.items()
            if not timestamps or timestamps[-1] <= window_start
        ]
        for key in stale:
            del self._requests[key]

    def check(self, key: str) -> _RateLimitDecision:
        """Record one request and report whether it fits the window."""
        now = time.time()
        window_start = now - self.window_seconds
        # Swept at most once per window so the scan cannot dominate request latency.
        if (
            len(self._requests) >= RATE_LIMIT_TRACKED_KEY_LIMIT
            and now - self._last_eviction >= self.window_seconds
        ):
            self._evict_idle_keys(window_start)
            self._last_eviction = now
        timestamps = [ts for ts in self._requests.get(key, []) if ts > window_start]
        if len(timestamps) >= self.max_requests:
            self._requests[key] = timestamps
            retry_after = max(0, math.ceil(timestamps[0] + self.window_seconds - now))
            return _RateLimitDecision(allowed=False, remaining=0, retry_after_seconds=retry_after)
        timestamps.append(now)
        self._requests[key] = timestamps
        return _RateLimitDecision(
            allowed=True,
            remaining=self.max_requests - len(timestamps),
            retry_after_seconds=0,
        )


def _resolve_api_keys(api_keys: list[str] | None) -> list[str] | None:
    """Resolve API keys from an explicit argument or the environment."""
    if api_keys is not None:
        return list(api_keys) or None
    raw = os.getenv(API_KEYS_ENVIRONMENT_VARIABLE, "")
    keys = [part.strip() for part in raw.split(",") if part.strip()]
    return keys or None


def _api_key_is_valid(candidate: str | None, accepted: Collection[str]) -> bool:
    """Check a candidate key against every accepted key in constant time.

    Every configured key is compared even after a match so the loop duration
    does not depend on which key (if any) matched.
    """
    if not candidate:
        return False
    candidate_bytes = candidate.encode()
    matched = False
    for accepted_key in accepted:
        if secrets.compare_digest(candidate_bytes, accepted_key.encode()):
            matched = True
    return matched


def _resolve_rate_limit_requests(rate_limit_requests: int) -> int:
    """Resolve the per-window request cap from an explicit argument or the environment."""
    if rate_limit_requests > 0:
        return rate_limit_requests
    raw = os.getenv(RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE, "").strip()
    if not raw:
        return 0
    try:
        resolved = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE} must be an integer, got {raw!r}."
        ) from exc
    if resolved < 0:
        raise ValueError(
            f"{RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE} must be >= 0, got {resolved}."
        )
    return resolved


def _resolve_rate_limit_window_seconds(rate_limit_window_seconds: float) -> float:
    """Resolve the rate-limit window from an explicit non-default argument or the environment."""
    if rate_limit_window_seconds != 60.0:
        return rate_limit_window_seconds
    raw = os.getenv(RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE, "").strip()
    if not raw:
        return rate_limit_window_seconds
    try:
        resolved = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE} must be a number, got {raw!r}."
        ) from exc
    if resolved <= 0:
        raise ValueError(
            f"{RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE} must be > 0, got {resolved}."
        )
    return resolved


def _resolve_max_concurrent_scoring(max_concurrent_scoring: int) -> int:
    """Resolve the scoring concurrency cap from an explicit argument or the environment."""
    if max_concurrent_scoring < 0:
        raise ValueError(f"max_concurrent_scoring must be >= 0, got {max_concurrent_scoring}.")
    if max_concurrent_scoring > 0:
        return max_concurrent_scoring
    raw = os.getenv(MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE, "").strip()
    if not raw:
        return 0
    try:
        resolved = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE} must be an integer, got {raw!r}."
        ) from exc
    if resolved < 0:
        raise ValueError(
            f"{MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE} must be >= 0, got {resolved}."
        )
    return resolved


def _resolve_positive_int(name: str, raw: str) -> int:
    """Parse a strictly positive integer environment value with a named error."""
    try:
        resolved = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if resolved < 1:
        raise ValueError(f"{name} must be >= 1, got {resolved}.")
    return resolved


def _resolve_positive_float(name: str, raw: str) -> float:
    """Parse a strictly positive float environment value with a named error."""
    try:
        resolved = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    if resolved <= 0:
        raise ValueError(f"{name} must be > 0, got {resolved}.")
    return resolved


def _resolve_optional_positive_float(name: str, raw: str | None) -> float | None:
    """Parse an optional strictly positive float environment value with a named error."""
    if raw is None or not raw.strip():
        return None
    return _resolve_positive_float(name, raw.strip())


class CircuitBreaker:
    """Automated operational circuit breaker protecting scoring endpoints."""

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        latency_budget_ms: float | None = None,
        half_open_success_threshold: int = 1,
        on_trip: Callable[[], None] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1.")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be positive.")
        if latency_budget_ms is not None and latency_budget_ms <= 0:
            raise ValueError("latency_budget_ms must be positive.")
        if half_open_success_threshold < 1:
            raise ValueError("half_open_success_threshold must be at least 1.")

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.latency_budget_ms = latency_budget_ms
        self.half_open_success_threshold = half_open_success_threshold
        self.on_trip = on_trip
        # Scoring runs concurrently in the threadpool, so every state transition is
        # guarded: without it a lost update can erase a failure and keep the breaker
        # closed while the model is failing.
        self._lock = RLock()

        self.state = "closed"
        self.consecutive_failures = 0
        self.consecutive_successes = 0
        self.last_failure_time: float | None = None
        self.last_state_change = time.time()

    def allow_request(self) -> bool:
        """Determine whether an incoming request may proceed to primary model scoring."""
        with self._lock:
            return self._allow_request_locked()

    def _allow_request_locked(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            now = time.time()
            if (
                self.last_failure_time is not None
                and (now - self.last_failure_time) >= self.recovery_timeout
            ):
                self.state = "half_open"
                self.consecutive_successes = 0
                self.last_state_change = now
                logger.info("CircuitBreaker transitioned from open to half_open (probing).")
                return True
            return False
        return True

    def record_success(self) -> None:
        """Record a successful primary evaluation within latency budget."""
        with self._lock:
            if self.state == "half_open":
                self.consecutive_successes += 1
                if self.consecutive_successes >= self.half_open_success_threshold:
                    self.state = "closed"
                    self.consecutive_failures = 0
                    self.consecutive_successes = 0
                    self.last_state_change = time.time()
                    logger.info("CircuitBreaker recovered: transitioned from half_open to closed.")
            elif self.state == "closed":
                self.consecutive_failures = 0

    def record_failure(self, reason: str = "exception") -> None:
        """Record a failure (exception or latency budget breach)."""
        with self._lock:
            now = time.time()
            self.last_failure_time = now
            self.consecutive_failures += 1
            if self.state == "half_open":
                self.state = "open"
                self.last_state_change = now
                if self.on_trip is not None:
                    self.on_trip()
                logger.warning(
                    "CircuitBreaker probe failed (%s); transitioned back to open.", reason
                )
            elif self.state == "closed" and self.consecutive_failures >= self.failure_threshold:
                self.state = "open"
                self.last_state_change = now
                if self.on_trip is not None:
                    self.on_trip()
                logger.warning(
                    "CircuitBreaker tripped to open after %d consecutive failures (%s).",
                    self.consecutive_failures,
                    reason,
                )

    def trip(self) -> None:
        """Force the circuit breaker to OPEN state."""
        with self._lock:
            self.state = "open"
            self.last_failure_time = time.time()
            self.last_state_change = time.time()
            if self.on_trip is not None:
                self.on_trip()

    def reset(self) -> None:
        """Reset the circuit breaker to CLOSED state."""
        with self._lock:
            self.state = "closed"
            self.consecutive_failures = 0
            self.consecutive_successes = 0
            self.last_state_change = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Return circuit breaker status dictionary."""
        with self._lock:
            return {
                "state": self.state,
                "consecutive_failures": self.consecutive_failures,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout": self.recovery_timeout,
                "latency_budget_ms": self.latency_budget_ms,
            }


class PredictionRequest(BaseModel):
    """Bounded batch of numeric transaction feature mappings."""

    model_config = ConfigDict(extra="forbid")

    transactions: Annotated[
        list[dict[str, TransactionValue]],
        Field(min_length=1, max_length=1_000),
    ]
    explain: bool = False
    explain_llm: bool = False
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    review_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    deny_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    include_shadow: bool = False

    @model_validator(mode="after")
    def validate_tiered_thresholds(self) -> Self:
        if (self.review_threshold is None) ^ (self.deny_threshold is None):
            raise ValueError(
                "review_threshold and deny_threshold must both be provided or both omitted."
            )
        if (
            self.review_threshold is not None
            and self.deny_threshold is not None
            and self.review_threshold > self.deny_threshold
        ):
            raise ValueError("review_threshold cannot exceed deny_threshold.")
        return self


class PredictionResult(BaseModel):
    """Fraud score and thresholded decision for one transaction."""

    fraud_probability: float
    is_fraud: bool
    decision: str = "ALLOW"
    matched_rule: str | None = None
    rule_action: str | None = None
    contributions: dict[str, float] | None = None
    explanation: str | None = None
    raw_probability: float | None = None


class PredictionResponse(BaseModel):
    """Ordered batch prediction response."""

    model_version: str
    threshold: float
    model_threshold: float
    review_threshold: float | None = None
    deny_threshold: float | None = None
    predictions: list[PredictionResult]
    fallback_applied: bool = False
    fallback_reason: str | None = None
    model_role: str | None = None
    routed_model_version: str | None = None
    shadow_predictions: list[dict[str, Any]] | None = None


class ScoreRequest(BaseModel):
    """One numeric transaction feature mapping."""

    model_config = ConfigDict(extra="forbid")

    transaction: dict[str, TransactionValue]
    entities: dict[str, str] | None = None
    explain: bool = False
    explain_llm: bool = False
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    review_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    deny_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    include_shadow: bool = False

    @model_validator(mode="after")
    def validate_tiered_thresholds(self) -> Self:
        if (self.review_threshold is None) ^ (self.deny_threshold is None):
            raise ValueError(
                "review_threshold and deny_threshold must both be provided or both omitted."
            )
        if (
            self.review_threshold is not None
            and self.deny_threshold is not None
            and self.review_threshold > self.deny_threshold
        ):
            raise ValueError("review_threshold cannot exceed deny_threshold.")
        return self


class ScoreResponse(BaseModel):
    """Single-transaction prediction response."""

    model_version: str
    threshold: float
    model_threshold: float
    review_threshold: float | None = None
    deny_threshold: float | None = None
    prediction: PredictionResult
    fallback_applied: bool = False
    fallback_reason: str | None = None
    model_role: str | None = None
    routed_model_version: str | None = None
    shadow_prediction: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    """Readiness and loaded model information."""

    status: str
    service_version: str
    model_created_at: str
    feature_count: int
    threshold: float
    degraded_mode: bool | None = None
    fallback_mode: str | None = None
    circuit_breaker: dict[str, Any] | None = None
    shadow_model_version: str | None = None
    rules_count: int | None = None
    rule_precedence: str | None = None
    velocity_enabled: bool | None = None
    velocity_entities_count: int | None = None
    recalibration_enabled: bool | None = None
    recalibration_method: str | None = None
    routing_strategy: str | None = None
    challenger_model_version: str | None = None
    canary_status: str | None = None
    features_enabled: bool | None = None
    features_views_count: int | None = None
    features_entities_count: int | None = None
    pipeline_enabled: bool | None = None
    pipeline_nodes_count: int | None = None


class LivenessResponse(BaseModel):
    """Process liveness information."""

    status: str
    service_version: str


class ReadinessResponse(BaseModel):
    """Scoring-path readiness information."""

    status: str
    service_version: str
    detail: str | None = None
    model_created_at: str | None = None
    feature_count: int | None = None
    threshold: float | None = None
    degraded_mode: bool | None = None
    fallback_mode: str | None = None
    circuit_breaker: dict[str, Any] | None = None
    shadow_model_version: str | None = None
    rules_count: int | None = None
    rule_precedence: str | None = None
    velocity_enabled: bool | None = None
    velocity_entities_count: int | None = None
    recalibration_enabled: bool | None = None
    recalibration_method: str | None = None
    routing_strategy: str | None = None
    challenger_model_version: str | None = None
    canary_status: str | None = None
    pipeline_enabled: bool | None = None
    pipeline_nodes_count: int | None = None
    geo_enabled: bool | None = None
    geo_entities_count: int | None = None


class RoutingStatusResponse(BaseModel):
    """Multi-model traffic routing topology and canary telemetry status."""

    champion_model_version: str
    challenger_model_version: str | None = None
    routing_policy: dict[str, Any]
    metrics: dict[str, Any]
    canary_status: str
    rollback_reason: str | None = None


class PipelineScoreRequest(BaseModel):
    """Transaction input mapping for decision graph execution."""

    model_config = ConfigDict(extra="forbid")

    transaction: dict[str, TransactionValue]
    explain: bool = False


class PipelineScoreResponse(BaseModel):
    """Decision, trace, and telemetry returned by the decision graph pipeline."""

    execution_id: str
    decision: str
    is_fraud: bool
    fraud_probability: float
    raw_probability: float | None = None
    matched_rule: str | None = None
    rule_action: str | None = None
    contributions: dict[str, float] | None = None
    total_latency_ms: float
    degraded: bool
    degraded_nodes: list[str]
    circuit_short_circuits: list[str] = Field(default_factory=list)
    execution_path: list[str]
    stage_results: dict[str, Any]


class PipelineTopologyResponse(BaseModel):
    """Topological graph description for the registered decision pipeline."""

    name: str
    node_count: int
    edge_count: int
    nodes: dict[str, Any]
    edges: list[dict[str, str]]
    execution_plan: dict[str, Any]


class PipelineCacheStatsResponse(BaseModel):
    """Runtime cache statistics for decision graph pipeline stages."""

    total_hits: int
    total_misses: int
    total_lookups: int
    hit_ratio: float
    total_evictions: int
    total_expirations: int
    total_size: int
    nodes: dict[str, Any]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hits(self) -> int:
        return self.total_hits

    @computed_field  # type: ignore[prop-decorator]
    @property
    def misses(self) -> int:
        return self.total_misses

    @computed_field  # type: ignore[prop-decorator]
    @property
    def size(self) -> int:
        return self.total_size


class PipelineCacheClearResponse(BaseModel):
    """Result of clearing the pipeline stage execution cache."""

    status: str
    message: str | None = None


class PipelineReplayRequest(BaseModel):
    """Payload to request replay of an audit log through a candidate pipeline."""

    model_config = ConfigDict(extra="forbid")

    audit_log_path: str = Field(min_length=1)
    data_path: str | None = None
    tolerance: float = Field(default=1e-4, ge=0.0)
    max_discrepancies: int = Field(default=100, ge=0)


class PipelineReplayResponse(BaseModel):
    """Execution summary and divergence telemetry from pipeline audit replay."""

    total_events: int
    scoring_events: int
    replayed_events: int
    skipped_events: int
    total_transactions: int
    score_discrepancies: int
    decision_flips: int
    flip_rate: float
    max_absolute_difference: float
    mean_absolute_difference: float
    tolerance: float
    status: str
    transition_matrix: dict[str, Any]
    baseline_decision_counts: dict[str, int]
    replayed_decision_counts: dict[str, int]
    mean_latency_ms: float
    p95_latency_ms: float
    degraded_executions: int
    stage_latencies: dict[str, dict[str, float]]
    discrepancies: list[dict[str, Any]]


class PipelineCounterfactualRequest(BaseModel):
    """Payload to evaluate counterfactual policy shifts on probabilities."""

    model_config = ConfigDict(extra="forbid")

    probabilities: list[float] = Field(min_length=1)
    candidate_review_threshold: float = Field(ge=0.0, le=1.0)
    candidate_deny_threshold: float = Field(ge=0.0, le=1.0)
    baseline_review_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    baseline_deny_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    baseline_decisions: list[str] | None = None
    y_true: list[int] | None = None
    manual_review_cost: float = Field(default=5.0, ge=0.0)
    false_deny_cost: float = Field(default=50.0, ge=0.0)
    missed_fraud_cost: float = Field(default=200.0, ge=0.0)

    @model_validator(mode="after")
    def validate_threshold_boundaries(self) -> Self:
        if self.candidate_review_threshold > self.candidate_deny_threshold:
            raise ValueError("candidate_review_threshold cannot exceed candidate_deny_threshold.")
        if (self.baseline_review_threshold is None) ^ (self.baseline_deny_threshold is None):
            raise ValueError(
                "baseline_review_threshold and baseline_deny_threshold "
                "must both be provided or omitted."
            )
        if (
            self.baseline_review_threshold is not None
            and self.baseline_deny_threshold is not None
            and self.baseline_review_threshold > self.baseline_deny_threshold
        ):
            raise ValueError("baseline_review_threshold cannot exceed baseline_deny_threshold.")
        return self


class PipelineCounterfactualResponse(BaseModel):
    """Simulation outcomes, transition matrices, and cost impacts of counterfactual policies."""

    rows: int
    baseline_thresholds: dict[str, float]
    candidate_thresholds: dict[str, float]
    transition_matrix: dict[str, Any]
    baseline_decision_counts: dict[str, int]
    candidate_decision_counts: dict[str, int]
    review_count_delta: int
    review_rate_delta: float
    deny_count_delta: int
    deny_rate_delta: float
    turnover_count: int
    turnover_rate: float
    baseline_metrics: dict[str, Any] | None = None
    candidate_metrics: dict[str, Any] | None = None
    cost_delta: float | None = None
    fraud_catch_delta: int | None = None


class PipelineCircuitStatusResponse(BaseModel):
    """Telemetry and operational state for pipeline stage circuit breakers."""

    total_trips: int
    total_short_circuits: int
    open_nodes: list[str]
    half_open_nodes: list[str]
    nodes: dict[str, Any]


class PipelineCircuitResetRequest(BaseModel):
    """Optional filter to reset a single stage or all stage circuit breakers."""

    model_config = ConfigDict(extra="forbid")

    stage_name: str | None = None


class PipelineCircuitResetResponse(BaseModel):
    """Outcome of manually resetting stage circuit breakers."""

    status: str
    reset_nodes: list[str]
    message: str | None = None


class StageFaultSpecModel(BaseModel):
    """Specification for deterministic fault injection during chaos simulation."""

    model_config = ConfigDict(extra="forbid")

    node_name: str = Field(min_length=1)
    fault_type: str = Field(pattern="^(exception|timeout|latency_spike)$")
    start_index: int = Field(default=0, ge=0)
    end_index: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_message: str = "Injected stage chaos fault"

    @model_validator(mode="after")
    def validate_indices(self) -> Self:
        if self.end_index is not None and self.end_index < self.start_index:
            raise ValueError("end_index must be >= start_index")
        return self


class PipelineChaosRequest(BaseModel):
    """Payload to trigger deterministic chaos resilience verification."""

    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1)
    fault_specs: list[StageFaultSpecModel]
    sla_budget_ms: float = Field(default=100.0, gt=0.0)
    enable_circuit_breaker: bool = True
    circuit_failure_threshold: int = Field(default=5, ge=1)
    circuit_recovery_timeout_seconds: float = Field(default=30.0, gt=0.0)


class PipelineChaosResponse(BaseModel):
    """Telemetry report emitted by stage chaos resilience verification."""

    total_transactions: int
    fault_specs: list[dict[str, Any]]
    circuit_breaker_enabled: bool
    sla_budget_ms: float
    sla_breaches: int
    circuit_trips: int
    short_circuited_calls: int
    unhandled_errors: int
    degraded_transactions: int
    latencies_p50_ms: float
    latencies_p95_ms: float
    latencies_max_ms: float
    stage_metrics: dict[str, Any]
    recovered: bool
    status: str


class DelayedLabelItem(BaseModel):
    """Ground-truth feedback label for a historical transaction."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1)
    event_timestamp: float = Field(ge=0.0)
    label_timestamp: float = Field(ge=0.0)
    dispute_type: str = Field(default="chargeback")
    is_fraud: bool = True
    amount: float = Field(default=0.0, ge=0.0)
    label_source: str = Field(default="network_report")
    entity_key: str | None = None
    notes: str | None = None


class DelayedLabelIngestionRequest(BaseModel):
    """Payload for asynchronous delayed label ingestion."""

    model_config = ConfigDict(extra="forbid")

    labels: list[DelayedLabelItem] = Field(min_length=1)


class DelayedLabelIngestionResponse(BaseModel):
    """Result of delayed label batch ingestion."""

    status: str
    ingested_count: int
    total_stored: int


class FeedbackSurveillanceResponse(BaseModel):
    """Realized performance surveillance report and retraining trigger event."""

    realized_metrics: dict[str, Any]
    trigger_event: dict[str, Any] | None = None
    matured_cohort_count: int
    total_matured_transactions: int
    audit_log_path: str | None = None


class FeedbackMaturationResponse(BaseModel):
    """Summary of empirical label maturation delay curve."""

    total_labels_observed: int
    p50_delay_days: float
    p75_delay_days: float
    p90_delay_days: float
    p95_delay_days: float
    p99_delay_days: float
    max_delay_days: float
    delay_cdf_points: list[list[float]] = Field(default_factory=list)


class ModelReloadRequest(BaseModel):
    """Payload to trigger dynamic zero-downtime model reload."""

    model_config = ConfigDict(extra="forbid")

    model_path: str | None = None
    attestation_path: str | None = None
    require_attestation: bool = False
    trusted_key_path: str | None = None
    strict: bool = False


class ModelReloadResponse(BaseModel):
    """Result of dynamic zero-downtime model reload."""

    status: str
    previous_model_version: str
    new_model_version: str
    artifact_path: str
    verified: bool
    message: str


class ModelPromoteRequest(BaseModel):
    """Payload to promote candidate model to champion or canary."""

    model_config = ConfigDict(extra="forbid")

    candidate_path: str
    promotion_type: str = Field(default="full")
    canary_percentage: float = Field(default=100.0, ge=0.0, le=100.0)
    attestation_path: str | None = None
    require_attestation: bool = True
    trusted_key_path: str | None = None
    strict: bool = False


class ModelPromoteResponse(BaseModel):
    """Result of candidate model promotion or canary rollout."""

    status: str
    promotion_type: str
    champion_model_version: str
    challenger_model_version: str | None = None
    canary_percentage: float
    attestation_verified: bool
    message: str


class RetrainingTriggerRequest(BaseModel):
    """Payload to invoke closed-loop retraining and safety verification."""

    model_config = ConfigDict(extra="forbid")

    trigger_reason: str = Field(default="manual_api_trigger")
    start_timestamp: float | None = None
    end_timestamp: float | None = None
    holdout_gap_seconds: float = 0.0
    estimator: str = "logistic_regression"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    auto_promote: bool = False
    promotion_type: str = "full"
    canary_percentage: float = Field(default=100.0, ge=0.0, le=100.0)
    signing_key_path: str | None = None
    trusted_key_path: str | None = None
    output_dir: str | None = None
    slice_column: str | None = None
    audit_log_path: str | None = None


class RetrainingTriggerResponse(BaseModel):
    """Outcome of automated closed-loop retraining run."""

    run_id: str
    status: str
    candidate_version: str | None = None
    champion_version: str | None = None
    verification_passed: bool
    promoted: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    attestation_digest: str | None = None
    message: str


class GeoVelocityResponse(BaseModel):
    """Recent trajectory and velocity calculations for a tracked entity."""

    entity_id: str
    event_count: int
    latest_velocity: dict[str, Any] | None = None
    trajectory: list[dict[str, Any]] = Field(default_factory=list)


class GeoStatsResponse(BaseModel):
    """Operational metrics of the real-time geolocation tracking engine."""

    enabled: bool
    tracked_entities: int
    total_events: int
    window_seconds: float
    max_speed_kmh: float


class GeoAssessRequest(BaseModel):
    """Candidate geolocation event assessment request."""

    entity_id: str
    timestamp: float
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    country_code: str | None = None
    city: str | None = None
    ip_address: str | None = None
    record: bool = False


class GeoAssessResponse(BaseModel):
    """Velocity and impossible travel assessment outcome."""

    entity_id: str
    has_prior_location: bool
    distance_km: float
    time_elapsed_seconds: float
    velocity_kmh: float
    is_impossible_travel: bool
    is_cross_border: bool
    origin_country: str | None = None
    destination_country: str | None = None
    origin_city: str | None = None
    destination_city: str | None = None


class GeoResetResponse(BaseModel):
    """Confirmation of geolocation tracker reset."""

    status: str
    message: str


class DeviceProfileResponse(BaseModel):
    """Profile and card associations for a tracked device."""

    device_id: str
    first_seen_timestamp: float
    last_seen_timestamp: float
    transaction_count: int
    distinct_cards_count: int
    cards: list[str] = Field(default_factory=list)
    has_emulator_signatures: bool
    active_fingerprint: dict[str, Any] | None = None
    known_fingerprints_count: int = 1


class DeviceStatsResponse(BaseModel):
    """Operational metrics of the real-time device fingerprint tracker."""

    enabled: bool
    tracked_devices: int
    window_seconds: float
    card_cycling_threshold: int
    device_cycling_threshold: int
    max_devices: int


class DeviceAssessRequest(BaseModel):
    """Candidate device fingerprint anomaly assessment request."""

    device: dict[str, Any]
    card_id: str | None = None
    timestamp: float | None = None
    record: bool = False


class DeviceAssessResponse(BaseModel):
    """Device anomaly, emulator signatures, and entropy assessment outcome."""

    device_id: str
    fingerprint_hash: str
    is_emulator: bool
    is_card_cycling: bool
    is_device_cycling: bool
    is_fingerprint_drift: bool
    distinct_cards_count: int
    distinct_devices_count: int
    similarity_to_baseline: float
    severity: str
    reasons: list[str] = Field(default_factory=list)
    entropy_score: float
    features: dict[str, float] = Field(default_factory=dict)


class DeviceResetResponse(BaseModel):
    """Device tracker reset acknowledgement."""

    status: str = "ok"
    message: str = "Device tracker reset successfully."


class MerchantProfileResponse(BaseModel):
    """Sliding-window risk and chargeback profile for a tracked merchant."""

    merchant_id: str
    mcc: str
    mcc_category: str
    first_seen_timestamp: float
    last_seen_timestamp: float
    transaction_count: int
    fraud_count: int
    chargeback_count: int
    total_amount: float
    mean_amount: float
    std_amount: float
    distinct_cards_count: int
    micro_tx_count: int
    smoothed_fraud_rate: float
    wilson_upper_bound: float
    mcc_risk_score: float


class MerchantStatsResponse(BaseModel):
    """Operational metrics of the real-time merchant risk tracker."""

    enabled: bool
    tracked_merchants: int
    max_merchants: int
    window_seconds: float
    total_evaluations: int
    total_anomalies: int


class MerchantAssessRequest(BaseModel):
    """Candidate merchant transaction anomaly assessment request."""

    merchant_id: str
    mcc: str = "0000"
    amount: float
    timestamp: float | None = None
    card_id: str | None = None
    is_fraud: bool = False
    is_chargeback: bool = False
    record: bool = False


class MerchantAssessResponse(BaseModel):
    """Merchant chargeback and bust-out anomaly assessment outcome."""

    merchant_id: str
    mcc: str
    mcc_category: str
    mcc_risk_score: float
    has_anomaly: bool
    is_high_chargeback: bool
    is_bust_out_surge: bool
    is_card_testing: bool
    is_ticket_outlier: bool
    smoothed_fraud_rate: float
    amount_zscore: float
    micro_tx_ratio: float
    distinct_cards_count: int
    transaction_count: int
    severity: str
    reasons: list[str] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)


class MerchantResetResponse(BaseModel):
    """Merchant tracker reset acknowledgement."""

    status: str = "ok"
    cleared_merchants: int = 0
    message: str = "Merchant tracker reset successfully."


class TenantRiskProfileModel(BaseModel):
    """Configurable risk and threshold parameters for a tenant."""

    decline_threshold: float = 0.85
    challenge_threshold: float = 0.60
    review_threshold: float = 0.35
    max_amount_per_tx: float | None = None
    velocity_tx_limit_1h: int | None = None
    chargeback_rate_limit: float = 0.015
    rule_inheritance_mode: str = "inherit_and_override"
    feature_overrides: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TenantContextResponse(BaseModel):
    """Full detail response model for a registered tenant."""

    tenant_id: str
    tier: str
    status: str
    is_active: bool
    rate_limit_rpm: int
    created_at: str
    tags: list[str] = Field(default_factory=list)
    risk_profile: TenantRiskProfileModel


class TenantSummaryModel(BaseModel):
    """Summary item in tenant list."""

    tenant_id: str
    tier: str
    status: str
    is_active: bool
    rate_limit_rpm: int


class TenantListResponse(BaseModel):
    """Response containing list of registered tenants."""

    total_count: int
    tenants: list[TenantSummaryModel]


class TenantRegisterRequest(BaseModel):
    """Payload to register or update a tenant context."""

    tenant_id: str
    tier: str = "standard"
    status: str = "active"
    rate_limit_rpm: int = 1000
    tags: list[str] = Field(default_factory=list)
    risk_profile: TenantRiskProfileModel | None = None


class TenantStatusUpdateRequest(BaseModel):
    """Payload to update a tenant's lifecycle status."""

    status: str


class WebhookSubscriptionCreateRequest(BaseModel):
    """Payload to register a new webhook notification endpoint."""

    tenant_id: str = "default"
    target_url: str
    secret_token: str | None = None
    subscribed_events: list[str] = Field(
        default_factory=lambda: [
            EventType.TRANSACTION_SCORED.value,
            EventType.DECISION_DENIED.value,
        ]
    )
    is_active: bool = True
    max_retries: int = 3
    timeout_seconds: float = 5.0


class WebhookSubscriptionResponse(BaseModel):
    """Serialized representation of a webhook subscription."""

    subscription_id: str
    tenant_id: str
    target_url: str
    secret_token: str | None = None
    subscribed_events: list[str]
    is_active: bool
    max_retries: int
    timeout_seconds: float
    created_at: str


class WebhookSubscriptionListResponse(BaseModel):
    """Response containing registered webhook subscriptions."""

    total_count: int
    subscriptions: list[WebhookSubscriptionResponse]


class WebhookTestDeliveryResponse(BaseModel):
    """Outcome of an on-demand test webhook dispatch."""

    delivery_id: str
    subscription_id: str
    status: str
    status_code: int | None = None
    error_message: str | None = None
    attempt_count: int
    duration_seconds: float


class DeadLetterRecordResponse(BaseModel):
    """Dead-letter queue record representation."""

    record_id: str
    subscription_id: str
    target_url: str
    event_id: str
    event_type: str
    tenant_id: str
    error_reason: str
    attempt_count: int
    failed_at: str


class DeadLetterListResponse(BaseModel):
    """Response containing dead-letter queue records."""

    total_count: int
    records: list[DeadLetterRecordResponse]


class DeadLetterReplayResponse(BaseModel):
    """Summary of replaying failed dead-letter records."""

    total_matched: int
    replayed_count: int
    success_count: int


class ChallengeCreateRequest(BaseModel):
    """Payload to create an SCA step-up challenge session."""

    transaction_id: str
    user_id: str
    tenant_id: str = "default"
    destination: str
    method: str = "sms_otp"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChallengeVerifyRequest(BaseModel):
    """Payload to verify an entered challenge token."""

    token: str


class ChallengeResendRequest(BaseModel):
    """Payload to request an OTP resend."""

    destination: str | None = None


class ChallengeSessionResponse(BaseModel):
    """Serialized step-up challenge session response."""

    challenge_id: str
    transaction_id: str
    user_id: str
    tenant_id: str
    method: str
    target_masked: str
    attempts_count: int
    max_attempts: int
    status: str
    created_at: str
    expires_at: str
    verified_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChallengeListResponse(BaseModel):
    """List of active and historical challenge sessions."""

    total_count: int
    challenges: list[ChallengeSessionResponse]


class CaseCreateRequest(BaseModel):
    """Payload to create an investigation case."""

    transaction_id: str
    fraud_score: float = 0.0
    amount: float = 0.0
    currency: str = "USD"
    tenant_id: str = "default"
    priority: str | None = None
    sla_deadline_hours: float = 24.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    auto_assign: str | None = None


class CaseUpdateRequest(BaseModel):
    """Payload to update an existing case's status or assignment."""

    assigned_analyst: str | None = None
    status: str | None = None
    priority: str | None = None
    reason: str = ""
    actor: str = "system"


class CaseNoteRequest(BaseModel):
    """Payload to append an analyst investigation note."""

    author: str
    text: str


class CaseResolveRequest(BaseModel):
    """Payload to finalize and resolve a fraud case."""

    disposition: str
    actor: str
    notes: str = ""


class CaseEvidenceRequest(BaseModel):
    """Payload to compile and fingerprint a dispute evidence package."""

    transaction_data: dict[str, Any] = Field(default_factory=dict)
    device_data: dict[str, Any] | None = None
    geo_data: dict[str, Any] | None = None
    challenge_data: dict[str, Any] | None = None
    merchant_data: dict[str, Any] | None = None
    additional_evidence: dict[str, Any] | None = None
    actor: str = "system"


class CaseNoteResponse(BaseModel):
    """Serialized analyst case note."""

    note_id: str
    author: str
    text: str
    timestamp: str


class FraudCaseResponse(BaseModel):
    """Serialized fraud case representation."""

    case_id: str
    transaction_id: str
    tenant_id: str
    assigned_analyst: str | None = None
    status: str
    priority: str
    fraud_score: float
    amount: float
    currency: str
    disposition: str
    notes: list[CaseNoteResponse]
    audit_trail: list[dict[str, Any]]
    created_at: str
    updated_at: str
    sla_deadline_hours: float
    sla_expires_at: str
    is_sla_breached: bool
    resolved_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CaseListResponse(BaseModel):
    """List of queried fraud cases."""

    total_count: int
    cases: list[FraudCaseResponse]


class CaseSummaryResponse(BaseModel):
    """Aggregate statistics for fraud cases."""

    total_cases: int
    by_status: dict[str, int]
    by_priority: dict[str, int]
    sla_breached_count: int


class DisputeEvidenceResponse(BaseModel):
    """Serialized dispute evidence package."""

    package_id: str
    case_id: str
    transaction_id: str
    tenant_id: str
    created_at: str
    evidence_items: dict[str, Any]
    device_fingerprint: dict[str, Any] | None = None
    geolocation_data: dict[str, Any] | None = None
    challenge_verification: dict[str, Any] | None = None
    merchant_profile: dict[str, Any] | None = None
    sha256_fingerprint: str


class ChargebackIngestRequest(BaseModel):
    """Payload for manual or automated scheme chargeback ingestion."""

    transaction_id: str
    scheme: str
    reason_code: str
    disputed_amount: float
    currency: str = "USD"
    tenant_id: str = "default"
    scheme_dispute_id: str | None = None
    filing_date: str | None = None
    response_deadline: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    auto_evaluate: bool = True
    transaction_context: dict[str, Any] | None = None
    challenge_session: dict[str, Any] | None = None
    prior_customer_transactions: list[dict[str, Any]] | None = None
    evidence_package: dict[str, Any] | None = None


class ChargebackWebhookRequest(BaseModel):
    """Inbound webhook payload from card schemes or payment gateways."""

    event_type: str = "chargeback.created"
    scheme: str
    scheme_dispute_id: str
    transaction_id: str
    reason_code: str
    amount: float
    currency: str = "USD"
    filing_date: str | None = None
    response_deadline: str | None = None
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChargebackRepresentRequest(BaseModel):
    """Payload for submitting dispute representment with defense evidence."""

    package_id: str | None = None
    evidence_fingerprint: str | None = None
    notes: str = ""
    actor: str = "analyst"


class ChargebackResolveRequest(BaseModel):
    """Payload for finalizing dispute outcome."""

    outcome: str
    actor: str = "analyst"
    notes: str = ""


class ChargebackDisputeResponse(BaseModel):
    """Serialized representation of a card scheme dispute."""

    dispute_id: str
    transaction_id: str
    tenant_id: str
    scheme: str
    reason_code: str
    category: str
    stage: str
    disputed_amount: float
    currency: str
    filing_date: str
    response_deadline: str
    is_expired: bool
    is_terminal: bool
    liability_shift_proven: bool
    winnability_score: float
    recommended_action: str
    representment_package_id: str | None = None
    evidence_fingerprint: str | None = None
    represented_at: str | None = None
    resolved_at: str | None = None
    audit_trail: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class ChargebackListResponse(BaseModel):
    """Collection response for multi-criteria dispute queries."""

    total_count: int
    disputes: list[ChargebackDisputeResponse]


class ChargebackSummaryResponse(BaseModel):
    """Aggregated portfolio statistics across all scheme disputes."""

    total_disputes: int
    total_disputed_amount: float
    by_stage: dict[str, int]
    by_scheme: dict[str, int]
    by_category: dict[str, int]
    expired_count: int
    liability_shift_proven_count: int
    high_winnability_count: int


def _dispute_to_response(dispute: ChargebackDispute) -> ChargebackDisputeResponse:
    """Helper to convert ChargebackDispute dataclass to ChargebackDisputeResponse Pydantic model."""
    return ChargebackDisputeResponse(
        dispute_id=dispute.dispute_id,
        transaction_id=dispute.transaction_id,
        tenant_id=dispute.tenant_id,
        scheme=dispute.scheme.value,
        reason_code=dispute.reason_code,
        category=dispute.category.value,
        stage=dispute.stage.value,
        disputed_amount=dispute.disputed_amount,
        currency=dispute.currency,
        filing_date=dispute.filing_date,
        response_deadline=dispute.response_deadline,
        is_expired=dispute.is_expired,
        is_terminal=dispute.is_terminal,
        liability_shift_proven=dispute.liability_shift_proven,
        winnability_score=dispute.winnability_score,
        recommended_action=dispute.recommended_action.value,
        representment_package_id=dispute.representment_package_id,
        evidence_fingerprint=dispute.evidence_fingerprint,
        represented_at=dispute.represented_at,
        resolved_at=dispute.resolved_at,
        audit_trail=dispute.audit_trail,
        metadata=dispute.metadata,
        created_at=dispute.created_at,
        updated_at=dispute.updated_at,
    )


class AtoLoginRequest(BaseModel):
    """Payload for authentication attempt ingestion and ATO evaluation."""

    user_id: str
    tenant_id: str = "default"
    ip_address: str = "127.0.0.1"
    outcome: str = "success"
    device_fingerprint: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    user_agent: str | None = None


class AtoEvaluateRequest(BaseModel):
    """Payload for evaluating an account transaction or action for takeover risk."""

    user_id: str
    tenant_id: str = "default"
    action_type: str = "transaction"
    ip_address: str = "127.0.0.1"
    device_fingerprint: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    transaction_amount: float | None = None


class AtoMutationRequest(BaseModel):
    """Payload for recording a sensitive account profile mutation."""

    mutation_type: str
    channel: str = "web"
    metadata: dict[str, Any] = Field(default_factory=dict)


class AtoQuarantineRequest(BaseModel):
    """Payload for administrative account quarantine."""

    reason: str
    tenant_id: str = "default"


class AtoReleaseRequest(BaseModel):
    """Payload for administrative release from quarantine."""

    reason: str
    tenant_id: str = "default"


class AtoMutationResponse(BaseModel):
    """Response confirming sensitive mutation recorded."""

    status: str
    user_id: str
    mutation_id: str


class AtoActionStatusResponse(BaseModel):
    """Response confirming administrative action (quarantine/release)."""

    status: str
    user_id: str
    reason: str


class AtoAssessmentResponse(BaseModel):
    """Serialized response of an ATO risk assessment."""

    assessment_id: str
    user_id: str
    tenant_id: str
    risk_score: float
    recommended_action: str
    factors_triggered: list[str]
    score_breakdown: dict[str, float]
    impossible_travel_kmh: float | None = None
    is_new_device: bool
    hours_since_last_mutation: float | None = None
    quarantined: bool
    timestamp: str
    details: dict[str, Any] = Field(default_factory=dict)


class AtoAssessmentListResponse(BaseModel):
    """Collection response for ATO risk assessments."""

    total_count: int
    assessments: list[AtoAssessmentResponse]


class AtoProfileResponse(BaseModel):
    """Serialized representation of a user's account baseline and security profile."""

    user_id: str
    tenant_id: str
    known_devices: list[str]
    known_locations: list[list[float]]
    last_known_ip: str | None = None
    last_known_location: list[float] | None = None
    last_active_at: str | None = None
    created_at: str
    is_quarantined: bool
    quarantine_reason: str | None = None
    quarantined_at: str | None = None
    released_at: str | None = None
    mutations: list[dict[str, Any]] = Field(default_factory=list)


def _assessment_to_response(assessment: AtoRiskAssessment) -> AtoAssessmentResponse:
    """Helper to convert AtoRiskAssessment dataclass to AtoAssessmentResponse."""
    data = assessment.to_dict()
    return AtoAssessmentResponse(**data)


def _profile_to_response(profile: AccountProfile) -> AtoProfileResponse:
    """Helper to convert AccountProfile dataclass to AtoProfileResponse."""
    data = profile.to_dict()
    return AtoProfileResponse(**data)


class AmlMonitorRequest(BaseModel):
    """Payload to evaluate a financial transaction for AML typologies."""

    transaction_id: str = Field(default_factory=lambda: f"tx_{uuid4().hex[:12]}")
    user_id: str
    amount: float = Field(gt=0.0)
    currency: str = "USD"
    direction: str = "outflow"
    counterparty_id: str = ""
    country: str = "US"
    payment_method: str = "card"
    entity_name: str | None = None
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class AmlAssessmentResponse(BaseModel):
    """Evaluation response from the AML scoring and policy decisioning engine."""

    transaction_id: str
    user_id: str
    risk_score: float
    risk_level: str
    recommended_action: str
    triggered_typologies: list[str]
    score_breakdown: dict[str, float]
    screening_matches: list[dict[str, Any]]
    alert_id: str | None = None
    case_id: str | None = None
    tenant_id: str = "default"
    evaluated_at: str


class AmlWatchlistScreenRequest(BaseModel):
    """Request to screen an entity name against sanctions and PEP watchlists."""

    name: str
    threshold: float | None = None
    country: str | None = None


class AmlWatchlistEntryRequest(BaseModel):
    """Request to add or update an entry in the watchlist."""

    name: str
    watchlist_type: str
    country: str = ""
    aliases: list[str] = Field(default_factory=list)
    notes: str = ""


class AmlWatchlistMatchResponse(BaseModel):
    """Screening match record."""

    match_id: str
    entity_name: str
    matched_entry: dict[str, Any]
    similarity_score: float
    match_algorithm: str
    risk_level: str
    screened_at: str


class AmlAlertResponse(BaseModel):
    """Serialized AML alert."""

    alert_id: str
    user_id: str
    typology: str
    risk_level: str
    recommended_action: str
    risk_score: float
    trigger_details: dict[str, Any]
    transaction_ids: list[str]
    tenant_id: str
    created_at: str


class AmlAlertListResponse(BaseModel):
    """List of AML alerts."""

    total_count: int
    alerts: list[AmlAlertResponse]


class AmlSarGenerateRequest(BaseModel):
    """Request to compile a regulatory SAR filing dossier."""

    user_id: str
    alert_ids: list[str]
    suspect_name: str = ""
    suspect_details: dict[str, Any] = Field(default_factory=dict)
    transactions: list[dict[str, Any]] = Field(default_factory=list)
    tenant_id: str = "default"


class AmlSarStatusUpdateRequest(BaseModel):
    """Request to transition the status of a SAR filing dossier."""

    new_status: str
    notes: str = ""
    actor: str = "compliance_officer"


class AmlSarResponse(BaseModel):
    """Serialized SAR regulatory filing dossier."""

    sar_id: str
    user_id: str
    alert_ids: list[str]
    status: str
    narrative: str
    suspect_details: dict[str, Any]
    summary_financials: dict[str, Any]
    jurisdictions: list[str]
    filing_date: str
    tenant_id: str
    created_at: str
    updated_at: str
    audit_trail: list[dict[str, Any]]


class AmlSarListResponse(BaseModel):
    """List of SAR dossiers."""

    total_count: int
    sars: list[AmlSarResponse]


def _aml_assessment_to_response(assessment: AmlAssessment) -> AmlAssessmentResponse:
    """Helper to convert AmlAssessment dataclass to AmlAssessmentResponse."""
    d = assessment.to_dict()
    alert_id = d["alert"]["alert_id"] if d.get("alert") else None
    return AmlAssessmentResponse(
        transaction_id=d["transaction_id"],
        user_id=d["user_id"],
        risk_score=d["risk_score"],
        risk_level=d["risk_level"],
        recommended_action=d["recommended_action"],
        triggered_typologies=d["triggered_typologies"],
        score_breakdown=d["score_breakdown"],
        screening_matches=d["screening_matches"],
        alert_id=alert_id,
        case_id=d.get("case_id"),
        tenant_id=d.get("tenant_id", "default"),
        evaluated_at=d["evaluated_at"],
    )


def _aml_sar_to_response(sar: SarDossier) -> AmlSarResponse:
    """Helper to convert SarDossier dataclass to AmlSarResponse."""
    d = sar.to_dict()
    return AmlSarResponse(**d)


class SifEvaluateRequest(BaseModel):
    """Payload to evaluate an identity profile for synthetic fraud."""

    applicant_id: str = Field(default_factory=lambda: f"app_{uuid4().hex[:12]}")
    ssn: str
    first_name: str
    last_name: str
    dob: str
    address: str
    phone: str
    email: str
    credit_line_requested: float = 5000.0
    authorized_users: list[dict[str, Any]] = Field(default_factory=list)
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SifProfileRequest(BaseModel):
    """Payload to create or store an applicant identity profile."""

    applicant_id: str = Field(default_factory=lambda: f"app_{uuid4().hex[:12]}")
    ssn: str
    first_name: str
    last_name: str
    dob: str
    address: str
    phone: str
    email: str
    credit_line_requested: float = 5000.0
    authorized_users: list[dict[str, Any]] = Field(default_factory=list)
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SifAssessmentResponse(BaseModel):
    """Synthetic identity assessment report response."""

    assessment_id: str
    applicant_id: str
    tenant_id: str
    risk_score: float
    risk_level: str
    action: str
    triggered_anomalies: list[str]
    anomaly_breakdown: dict[str, float]
    identity_fragmentation_score: float
    ssn_validation: dict[str, Any] | None = None
    evaluated_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SifProfileResponse(BaseModel):
    """Applicant identity profile response."""

    applicant_id: str
    ssn: str
    ssn_hash: str
    first_name: str
    last_name: str
    dob: str
    address: str
    phone: str
    email: str
    credit_line_requested: float
    authorized_users: list[dict[str, Any]]
    tenant_id: str
    created_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SifAssessmentListResponse(BaseModel):
    """List of synthetic identity assessments."""

    total_count: int
    assessments: list[SifAssessmentResponse]


class SifProfileListResponse(BaseModel):
    """List of identity profiles."""

    total_count: int
    profiles: list[SifProfileResponse]


def _sif_assessment_to_response(assessment: SifAssessment) -> SifAssessmentResponse:
    d = assessment.to_dict()
    return SifAssessmentResponse(**d)


def _sif_profile_to_response(profile: IdentityProfile) -> SifProfileResponse:
    d = profile.to_dict()
    return SifProfileResponse(**d)


class MuleTransferRequest(BaseModel):
    """Inbound or outbound transfer payload for mule risk evaluation."""

    transfer_id: str | None = None
    account_id: str
    counterparty_id: str
    direction: TransferDirection
    amount: float = Field(gt=0.0)
    channel: ExfiltrationChannel = ExfiltrationChannel.ACH
    timestamp: str | None = None
    device_id: str | None = None
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class MuleEvaluateRequest(BaseModel):
    """Request to evaluate an existing account for mule activity."""

    account_id: str
    tenant_id: str = "default"


class MuleAssessmentResponse(BaseModel):
    """Mule account risk assessment response."""

    assessment_id: str
    account_id: str
    tenant_id: str
    risk_score: float
    risk_level: str
    action: str
    triggered_anomalies: list[str]
    anomaly_breakdown: dict[str, float]
    pass_through_ratio: float
    median_dwell_hours: float | None = None
    unique_inbound_counterparties: int
    unique_outbound_counterparties: int
    inbound_volume: float
    outbound_volume: float
    evaluated_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class MuleAssessmentListResponse(BaseModel):
    """List of mule assessments."""

    total_count: int
    assessments: list[MuleAssessmentResponse]


class MuleAccountProfileResponse(BaseModel):
    """Monitored mule account profile response."""

    account_id: str
    tenant_id: str
    account_opened_at: str
    transfers: list[dict[str, Any]]
    last_assessed_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def _mule_assessment_to_response(assessment: MuleAssessment) -> MuleAssessmentResponse:
    return MuleAssessmentResponse(**assessment.to_dict())


def _mule_profile_to_response(profile: MuleAccountProfile) -> MuleAccountProfileResponse:
    return MuleAccountProfileResponse(**profile.to_dict())


class FirstPartyEventRequest(BaseModel):
    """Order, refund, INR claim, friendly dispute, or promo event payload."""

    event_id: str
    account_id: str
    claim_type: OrderClaimType
    amount: float = Field(..., ge=0)
    timestamp: str
    order_id: str = ""
    currency: str = "USD"
    merchant_category: str = "general"
    outcome: ClaimOutcome = ClaimOutcome.APPROVED
    promo_code: str = ""
    shipping_address_hash: str = ""
    payment_instrument_hash: str = ""
    device_id: str = ""
    avs_cvv_matched: bool = False
    three_ds_authenticated: bool = False
    delivery_confirmed: bool = False
    signature_captured: bool = False
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class FirstPartyEvaluateRequest(BaseModel):
    """Request to evaluate an existing account for first-party abuse."""

    account_id: str


class FirstPartyAssessmentResponse(BaseModel):
    """First-party fraud and refund abuse assessment response."""

    assessment_id: str
    account_id: str
    tenant_id: str
    risk_score: float
    risk_level: str
    action: str
    anomalies: list[str]
    return_ratio: float
    purchase_volume: float
    refund_volume: float
    dispute_count: int
    inr_claim_count: int
    promo_redemption_count: int
    linked_account_count: int
    case_id: str | None = None
    reasons: list[str]
    evaluated_at: str


class FirstPartyAssessmentListResponse(BaseModel):
    """List of first-party fraud assessments."""

    total_count: int
    assessments: list[FirstPartyAssessmentResponse]


class FirstPartyAccountProfileResponse(BaseModel):
    """Monitored first-party account profile response."""

    account_id: str
    tenant_id: str
    created_at: str
    events: list[dict[str, Any]]
    linked_accounts: list[str]
    risk_level: str
    last_action: str
    last_assessed_at: str | None = None
    last_assessment_id: str | None = None


def _first_party_assessment_to_response(
    assessment: FirstPartyAssessment,
) -> FirstPartyAssessmentResponse:
    return FirstPartyAssessmentResponse(**assessment.to_dict())


def _first_party_profile_to_response(
    profile: FirstPartyAccountProfile,
) -> FirstPartyAccountProfileResponse:
    return FirstPartyAccountProfileResponse(**profile.to_dict())


class OrchestratorSignalRequest(BaseModel):
    """Request payload for ingesting a domain risk signal into the orchestrator."""

    entity_id: str = Field(..., min_length=1)
    domain: RiskDomain
    score: float = Field(..., ge=0.0, le=1.0)
    tenant_id: str = "default"
    source_assessment_id: str | None = None
    transaction_id: str | None = None
    reason_codes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OrchestratorEvaluateRequest(BaseModel):
    """Request payload for evaluating an entity's cross-engine unified risk."""

    entity_id: str = Field(..., min_length=1)
    tenant_id: str = "default"
    signals: list[OrchestratorSignalRequest] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OrchestratorAssessmentResponse(BaseModel):
    """Response payload for a unified cross-engine risk assessment."""

    assessment_id: str
    entity_id: str
    tenant_id: str
    composite_score: float
    risk_level: str
    action: str
    domain_scores: dict[str, float]
    patterns_detected: list[str]
    contributing_signal_ids: list[str]
    correlated_case_id: str | None = None
    case_created: bool = False
    rationale: list[str]
    evaluated_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class OrchestratorAssessmentListResponse(BaseModel):
    """Response payload for listing unified risk assessments."""

    total_count: int
    assessments: list[OrchestratorAssessmentResponse]


class OrchestratorEntityProfileResponse(BaseModel):
    """Response payload for an entity's cross-domain risk profile."""

    entity_id: str
    tenant_id: str
    signal_count: int
    domain_scores: dict[str, float]
    signals: list[dict[str, Any]]
    last_updated: str
    last_assessment_id: str | None = None
    active_case_id: str | None = None
    high_risk_streak: int


def _orchestrator_assessment_to_response(
    assessment: UnifiedRiskAssessment,
) -> OrchestratorAssessmentResponse:
    return OrchestratorAssessmentResponse(**assessment.to_dict())


def _orchestrator_profile_to_response(
    profile: EntityRiskProfile,
) -> OrchestratorEntityProfileResponse:
    return OrchestratorEntityProfileResponse(**profile.to_dict())


class SoarExecuteRequest(BaseModel):
    """Request payload for triggering SOAR containment playbook execution."""

    entity_id: str = Field(..., min_length=1)
    tenant_id: str = "default"
    composite_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: UnifiedRiskLevel = UnifiedRiskLevel.HIGH
    patterns_detected: list[CrossSignalPattern] = Field(default_factory=list)
    source_assessment_id: str | None = None
    correlated_case_id: str | None = None
    playbook_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SoarRollbackRequest(BaseModel):
    """Request payload for rolling back a SOAR playbook execution."""

    reason: str = "operator_rollback"


class SoarExecutionResponse(BaseModel):
    """Response payload for a SOAR playbook execution record."""

    execution_id: str
    playbook_id: str
    entity_id: str
    tenant_id: str
    status: str
    composite_score: float
    risk_level: str
    source_assessment_id: str | None = None
    triggered_patterns: list[str]
    step_results: list[dict[str, Any]]
    correlated_case_id: str | None = None
    executed_at: str
    rolled_back_at: str | None = None
    rollback_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SoarExecutionListResponse(BaseModel):
    """Response payload for listing SOAR playbook executions."""

    total_count: int
    executions: list[SoarExecutionResponse]


class SoarContainmentResponse(BaseModel):
    """Response payload for a single compensating containment record."""

    containment_id: str
    entity_id: str
    tenant_id: str
    control_type: str
    execution_id: str | None = None
    playbook_id: str | None = None
    state: str
    reason: str
    applied_at: str
    expires_at: str | None = None
    released_at: str | None = None
    release_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SoarContainmentListResponse(BaseModel):
    """Response payload for listing entity containments."""

    entity_id: str
    total_count: int
    containments: list[SoarContainmentResponse]


class SoarPlaybookListResponse(BaseModel):
    """Response payload for listing registered SOAR playbooks."""

    total_count: int
    playbooks: list[dict[str, Any]]


def _soar_execution_to_response(record: PlaybookExecutionRecord) -> SoarExecutionResponse:
    return SoarExecutionResponse(**record.to_dict())


def _soar_containment_to_response(record: ActiveContainmentRecord) -> SoarContainmentResponse:
    return SoarContainmentResponse(**record.to_dict())


def _soar_playbooks_to_response(playbooks: list[ResponsePlaybook]) -> SoarPlaybookListResponse:
    return SoarPlaybookListResponse(
        total_count=len(playbooks),
        playbooks=[pb.to_dict() for pb in playbooks],
    )


class WalletProvisionRequest(BaseModel):
    """Request payload for digital wallet provisioning risk evaluation."""

    card_hash: str = Field(..., min_length=1)
    device_id: str = Field(..., min_length=1)
    wallet_account_id: str = Field(..., min_length=1)
    wallet_provider: WalletProvider = WalletProvider.APPLE_PAY
    tenant_id: str = "default"
    wallet_account_age_days: int = Field(default=365, ge=0)
    device_country: str = "US"
    issuer_country: str = "US"
    phone_match: bool = True
    sim_swap_detected: bool = False
    otp_attempts: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class WalletTokenActionRequest(BaseModel):
    """Request payload for token lifecycle actions (verify_idv, fail_idv, suspend, deactivate)."""

    action: str = Field(..., min_length=1)
    reason: str = "operator_action"


class WalletTokenSpendRequest(BaseModel):
    """Request payload for recording spend against a provisioned network token."""

    amount: float = Field(..., ge=0.0)


class WalletTokenResponse(BaseModel):
    """Response payload for a provisioned network payment token."""

    token_id: str
    card_hash: str
    device_id: str
    wallet_account_id: str
    wallet_provider: str
    tenant_id: str
    status: str
    provisioned_at: str
    activated_at: str | None = None
    updated_at: str
    total_spend_amount: float
    transaction_count: int
    suspension_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class WalletTokenListResponse(BaseModel):
    """Response payload for listing provisioned network tokens."""

    total_count: int
    tokens: list[WalletTokenResponse]


class WalletAssessmentResponse(BaseModel):
    """Response payload for a digital wallet provisioning or spend risk assessment."""

    assessment_id: str
    request_id: str
    card_hash: str
    device_id: str
    wallet_account_id: str
    wallet_provider: str
    tenant_id: str
    risk_score: float
    risk_level: str
    provisioning_path: str
    anomalies: list[str]
    rationale: list[str]
    token_id: str | None = None
    correlated_case_id: str | None = None
    evaluated_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class WalletAssessmentListResponse(BaseModel):
    """Response payload for listing wallet risk assessments."""

    total_count: int
    assessments: list[WalletAssessmentResponse]


def _wallet_token_to_response(record: WalletTokenRecord) -> WalletTokenResponse:
    return WalletTokenResponse(**record.to_dict())


def _wallet_assessment_to_response(record: WalletRiskAssessment) -> WalletAssessmentResponse:
    return WalletAssessmentResponse(**record.to_dict())


class AutomationPolicyRequest(BaseModel):
    """Request payload for updating CrossEngineAutomationBridge policy settings."""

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
    min_soar_risk_level: UnifiedRiskLevel = UnifiedRiskLevel.HIGH
    cooldown_seconds: int = Field(default=300, ge=0)


class AutomationBnplCorrelateRequest(BaseModel):
    """Request payload for manually correlating BNPL stacking/FPD with Orchestrator/SOAR."""

    model_config = ConfigDict(extra="forbid")

    borrower_id: str = Field(..., min_length=1)
    merchant_id: str = Field(default="unknown", min_length=1)
    principal_amount: float = Field(default=0.0, ge=0.0)
    risk_score: float = Field(default=0.87, ge=0.0, le=1.0)
    tenant_id: str = Field(default="default", min_length=1)


class AutomationGiftCardCorrelateRequest(BaseModel):
    """Request payload for manually correlating gift-card cash-out risk with Orchestrator/SOAR."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    card_id: str = Field(default="unknown", min_length=1)
    merchant_id: str = Field(default="unknown", min_length=1)
    amount: float = Field(default=0.0, ge=0.0)
    risk_score: float = Field(default=0.88, ge=0.0, le=1.0)
    tenant_id: str = Field(default="default", min_length=1)


class AutomationRefundCorrelateRequest(BaseModel):
    """Request payload for manually correlating refund abuse risk with Orchestrator/SOAR."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    order_id: str = Field(default="unknown", min_length=1)
    merchant_id: str = Field(default="unknown", min_length=1)
    refund_amount: float = Field(default=0.0, ge=0.0)
    risk_score: float = Field(default=0.88, ge=0.0, le=1.0)
    tenant_id: str = Field(default="default", min_length=1)


class AutomationPromoAbuseCorrelateRequest(BaseModel):
    """Request payload for manually correlating promo/loyalty abuse with Orchestrator/SOAR."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    promo_code: str = Field(default="unknown", min_length=1)
    promo_value: float = Field(default=0.0, ge=0.0)
    risk_score: float = Field(default=0.86, ge=0.0, le=1.0)
    tenant_id: str = Field(default="default", min_length=1)


class AutomationCardTestingCorrelateRequest(BaseModel):
    """Request payload for manually correlating a card-testing attack with Orchestrator/SOAR."""

    model_config = ConfigDict(extra="forbid")

    merchant_id: str = Field(..., min_length=1)
    bin_prefix: str = Field(default="unknown", min_length=1)
    ip_address: str = Field(default="unknown", min_length=1)
    risk_score: float = Field(default=0.88, ge=0.0, le=1.0)
    tenant_id: str = Field(default="default", min_length=1)


class AutomationAppScamCorrelateRequest(BaseModel):
    """Request payload for manually correlating an APP scam with Mule/Orchestrator/SOAR."""

    model_config = ConfigDict(extra="forbid")

    sender_account_id: str = Field(..., min_length=1)
    payee_account_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0.0)
    risk_score: float = Field(default=0.88, ge=0.0, le=1.0)
    typology: str = Field(default="unknown", min_length=1)
    tenant_id: str = Field(default="default", min_length=1)


class AutomationTriggerRequest(BaseModel):
    """Request payload for manually triggering a cross-engine containment cascade."""

    entity_id: str = Field(..., min_length=1)
    composite_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: UnifiedRiskLevel = UnifiedRiskLevel.HIGH
    patterns: list[CrossSignalPattern] = Field(default_factory=list)
    tenant_id: str = "default"


class AutomationDispatchResponse(BaseModel):
    """Response payload for an automated cross-engine bridge dispatch audit record."""

    dispatch_id: str
    entity_id: str
    tenant_id: str
    action: str
    status: str
    source_event_id: str | None = None
    source_event_type: str
    soar_execution_id: str | None = None
    suspended_token_ids: list[str]
    orchestrator_signal_id: str | None = None
    detail: str
    dispatched_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AutomationDispatchListResponse(BaseModel):
    """Response payload for listing automated cross-engine dispatch records."""

    total_count: int
    dispatches: list[AutomationDispatchResponse]


def _automation_dispatch_to_response(record: BridgeDispatchRecord) -> AutomationDispatchResponse:
    return AutomationDispatchResponse(**record.to_dict())


class AppScamEvaluateRequest(BaseModel):
    """Request payload for evaluating an authorized push payment for APP scam risk."""

    model_config = ConfigDict(extra="forbid")

    sender_account_id: str = Field(..., min_length=1)
    payee_account_id: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0.0)
    currency: str = Field(default="USD", min_length=1)
    payment_rail: str = Field(default="faster_payments", min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    is_new_payee: bool = Field(default=True)
    cop_name_match: str = Field(default="match")
    active_phone_call: bool = Field(default=False)
    screen_share_or_rat_detected: bool = Field(default=False)
    payee_details_pasted: bool = Field(default=False)
    session_hesitation_seconds: float = Field(default=0.0, ge=0.0)
    urgency_keywords_detected: bool = Field(default=False)
    stated_purpose: str = Field(default="general")
    sender_age_years: int | None = Field(default=None, ge=0)
    sender_balance_before: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AppScamAssessmentResponse(BaseModel):
    """Response model for an APP scam evaluation."""

    assessment_id: str
    payment_id: str
    sender_account_id: str
    payee_account_id: str
    amount: float
    risk_score: float
    risk_level: str
    typology: str
    action: str
    tenant_id: str
    signals: list[dict[str, Any]]
    customer_warning: str
    hold_id: str | None = None
    case_id: str | None = None
    assessed_at: str
    metadata: dict[str, Any]


class AppScamAssessmentListResponse(BaseModel):
    """Paginated list of APP scam assessments."""

    total_count: int
    assessments: list[AppScamAssessmentResponse]


class AppScamHoldResponse(BaseModel):
    """Response model for a cooling-off hold."""

    hold_id: str
    payment_id: str
    sender_account_id: str
    payee_account_id: str
    amount: float
    typology: str
    tenant_id: str
    status: str
    hold_duration_minutes: int
    reason: str
    created_at: str
    resolved_at: str | None = None
    resolution_note: str


class AppScamHoldListResponse(BaseModel):
    """Paginated list of cooling-off holds."""

    total_count: int
    holds: list[AppScamHoldResponse]


class AppScamHoldResolveRequest(BaseModel):
    """Request payload for resolving an active APP scam cooling-off hold."""

    model_config = ConfigDict(extra="forbid")

    outcome: CoolingOffHoldStatus
    note: str = Field(default="")


def _app_scam_assessment_to_response(assessment: AppScamAssessment) -> AppScamAssessmentResponse:
    return AppScamAssessmentResponse(**assessment.to_dict())


def _app_scam_hold_to_response(hold: ScamCoolingOffHold) -> AppScamHoldResponse:
    return AppScamHoldResponse(**hold.to_dict())


class CardTestingEvaluateRequest(BaseModel):
    """Request payload for evaluating an authorization probe for card-testing."""

    model_config = ConfigDict(extra="forbid")

    card_hash: str = Field(..., min_length=1)
    bin_prefix: str = Field(..., min_length=6)
    merchant_id: str = Field(..., min_length=1)
    ip_address: str = Field(..., min_length=1)
    amount: float = Field(..., ge=0.0)
    currency: str = Field(default="USD", min_length=1)
    outcome: AuthOutcome = Field(default=AuthOutcome.APPROVED)
    device_id: str | None = Field(default=None)
    tenant_id: str = Field(default="default", min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CardTestingAssessmentResponse(BaseModel):
    """Response payload for a card-testing evaluation."""

    assessment_id: str
    probe_id: str
    card_hash: str
    bin_prefix: str
    merchant_id: str
    ip_address: str
    amount: float
    risk_score: float
    risk_level: str
    action: str
    tenant_id: str
    signals: list[dict[str, Any]]
    throttle_id: str | None = None
    case_id: str | None = None
    assessed_at: str
    metadata: dict[str, Any]


class CardTestingAssessmentListResponse(BaseModel):
    """Paginated list of card-testing assessments."""

    total_count: int
    assessments: list[CardTestingAssessmentResponse]


class CardTestingThrottleResponse(BaseModel):
    """Response payload for a BIN/IP/merchant throttle rule."""

    throttle_id: str
    target_type: str
    target_value: str
    reason: str
    tenant_id: str
    status: str
    duration_minutes: int
    created_at: str
    lifted_at: str | None = None
    lift_note: str


class CardTestingThrottleListResponse(BaseModel):
    """Paginated list of BIN/IP/merchant throttle rules."""

    total_count: int
    throttles: list[CardTestingThrottleResponse]


class CardTestingThrottleLiftRequest(BaseModel):
    """Request payload for lifting an active card-testing throttle rule."""

    model_config = ConfigDict(extra="forbid")

    note: str = Field(default="")


def _card_testing_assessment_to_response(
    assessment: CardTestingAssessment,
) -> CardTestingAssessmentResponse:
    return CardTestingAssessmentResponse(**assessment.to_dict())


def _card_testing_throttle_to_response(rule: BinThrottleRule) -> CardTestingThrottleResponse:
    return CardTestingThrottleResponse(**rule.to_dict())


class PromoAbuseEvaluateRequest(BaseModel):
    """Request payload for evaluating a promo, referral, or loyalty burn event."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    event_type: PromoEventType
    promo_value: float = Field(..., gt=0.0)
    promo_code: str = Field(default="")
    referrer_account_id: str | None = Field(default=None)
    device_id: str = Field(default="")
    ip_address: str = Field(default="")
    payment_instrument_hash: str | None = Field(default=None)
    email_domain: str = Field(default="")
    account_age_hours: float = Field(default=720.0, ge=0.0)
    loyalty_balance_before: float | None = Field(default=None, ge=0.0)
    tenant_id: str = Field(default="default", min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PromoAbuseAssessmentResponse(BaseModel):
    """Response payload for a promo/loyalty abuse evaluation."""

    assessment_id: str
    event_id: str
    account_id: str
    event_type: str
    promo_value: float
    risk_score: float
    risk_level: str
    action: str
    tenant_id: str
    signals: list[dict[str, Any]]
    freeze_id: str | None = None
    case_id: str | None = None
    assessed_at: str
    metadata: dict[str, Any]


class PromoAbuseAssessmentListResponse(BaseModel):
    """Paginated list of promo/loyalty abuse assessments."""

    total_count: int
    assessments: list[PromoAbuseAssessmentResponse]


class PromoAbuseFreezeResponse(BaseModel):
    """Response payload for a loyalty wallet freeze."""

    freeze_id: str
    account_id: str
    event_id: str
    frozen_value: float
    reason: str
    tenant_id: str
    status: str
    created_at: str
    resolved_at: str | None = None
    resolution_note: str


class PromoAbuseFreezeListResponse(BaseModel):
    """Paginated list of loyalty wallet freezes."""

    total_count: int
    freezes: list[PromoAbuseFreezeResponse]


class PromoAbuseFreezeResolveRequest(BaseModel):
    """Request payload for resolving an active loyalty wallet freeze."""

    model_config = ConfigDict(extra="forbid")

    outcome: WalletFreezeStatus
    note: str = Field(default="")


def _promo_abuse_assessment_to_response(
    assessment: PromoAbuseAssessment,
) -> PromoAbuseAssessmentResponse:
    return PromoAbuseAssessmentResponse(**assessment.to_dict())


def _promo_abuse_freeze_to_response(freeze: LoyaltyWalletFreeze) -> PromoAbuseFreezeResponse:
    return PromoAbuseFreezeResponse(**freeze.to_dict())


class BnplEvaluateRequest(BaseModel):
    """Request payload for evaluating a BNPL installment application."""

    model_config = ConfigDict(extra="forbid")

    borrower_id: str = Field(..., min_length=1)
    merchant_id: str = Field(..., min_length=1)
    principal_amount: float = Field(..., gt=0.0)
    plan_type: BnplPlanType = BnplPlanType.PAY_IN_4
    installment_count: int = Field(default=4, ge=1)
    merchant_category: str = Field(default="general")
    device_id: str = Field(default="")
    ip_address: str = Field(default="")
    card_hash: str = Field(default="")
    account_age_hours: float = Field(default=720.0, ge=0.0)
    credit_limit: float = Field(default=1500.0, gt=0.0)
    prior_fpd_flag: bool = Field(default=False)
    tenant_id: str = Field(default="default", min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BnplAssessmentResponse(BaseModel):
    """Response payload for a BNPL stacking/FPD risk assessment."""

    assessment_id: str
    event_id: str
    borrower_id: str
    merchant_id: str
    plan_type: str
    principal_amount: float
    risk_score: float
    risk_level: str
    action: str
    signals: list[dict[str, Any]]
    hold_id: str | None = None
    case_id: str | None = None
    tenant_id: str
    assessed_at: str
    metadata: dict[str, Any]


class BnplAssessmentListResponse(BaseModel):
    """Paginated list of BNPL assessments."""

    total_count: int
    assessments: list[BnplAssessmentResponse]


class BnplHoldResponse(BaseModel):
    """Response payload for a BNPL installment plan hold."""

    hold_id: str
    borrower_id: str
    merchant_id: str
    event_id: str
    principal_amount: float
    reason: str
    tenant_id: str
    status: str
    created_at: str
    resolved_at: str | None = None
    resolution_note: str


class BnplHoldListResponse(BaseModel):
    """Paginated list of BNPL installment plan holds."""

    total_count: int
    holds: list[BnplHoldResponse]


class BnplHoldResolveRequest(BaseModel):
    """Request payload for resolving an active BNPL installment plan hold."""

    model_config = ConfigDict(extra="forbid")

    outcome: InstallmentHoldStatus
    note: str = Field(default="")


def _bnpl_assessment_to_response(assessment: BnplAssessment) -> BnplAssessmentResponse:
    return BnplAssessmentResponse(**assessment.to_dict())


def _bnpl_hold_to_response(hold: InstallmentPlanHold) -> BnplHoldResponse:
    return BnplHoldResponse(**hold.to_dict())


class GiftCardEvaluateRequest(BaseModel):
    """Request payload for evaluating a gift-card or stored-value event."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    card_id: str = Field(..., min_length=1)
    merchant_id: str = Field(..., min_length=1)
    amount: float = Field(..., ge=0.0)
    action_type: GiftCardActionType = GiftCardActionType.PURCHASE
    card_type: GiftCardType = GiftCardType.DIGITAL_EGIFT
    quantity: int = Field(default=1, ge=1)
    purchaser_email: str = Field(default="")
    recipient_email: str = Field(default="")
    device_id: str = Field(default="")
    ip_address: str = Field(default="")
    pin_check_failed: bool = False
    account_age_hours: float = Field(default=720.0, ge=0.0)
    prior_fraud_flag: bool = False
    tenant_id: str = Field(default="default")
    metadata: dict[str, Any] = Field(default_factory=dict)


class GiftCardAssessmentResponse(BaseModel):
    """Response payload for a gift-card fraud assessment."""

    assessment_id: str
    event_id: str
    account_id: str
    card_id: str
    merchant_id: str
    action_type: str
    card_type: str
    amount: float
    risk_score: float
    risk_level: str
    defense_action: str
    signals: list[dict[str, Any]]
    freeze_id: str | None = None
    case_id: str | None = None
    tenant_id: str
    timestamp: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GiftCardAssessmentListResponse(BaseModel):
    """Paginated list of gift-card fraud assessments."""

    total: int
    assessments: list[GiftCardAssessmentResponse]


class GiftCardFreezeResponse(BaseModel):
    """Response payload for a reversible gift-card freeze record."""

    freeze_id: str
    account_id: str
    card_id: str
    merchant_id: str
    event_id: str
    amount: float
    reason: str
    tenant_id: str
    status: str
    created_at: str
    resolved_at: str | None = None
    resolution_note: str = ""


class GiftCardFreezeListResponse(BaseModel):
    """Paginated list of gift-card freeze records."""

    total: int
    freezes: list[GiftCardFreezeResponse]


class GiftCardFreezeResolveRequest(BaseModel):
    """Request payload for resolving an active gift-card freeze."""

    model_config = ConfigDict(extra="forbid")

    outcome: GiftCardFreezeStatus
    note: str = Field(default="")


def _gift_card_assessment_to_response(
    assessment: GiftCardAssessment,
) -> GiftCardAssessmentResponse:
    return GiftCardAssessmentResponse(**assessment.to_dict())


def _gift_card_freeze_to_response(freeze: GiftCardFreezeRecord) -> GiftCardFreezeResponse:
    return GiftCardFreezeResponse(**freeze.to_dict())


class RefundEvaluateRequest(BaseModel):
    """Request payload for evaluating a refund, return, or credit-voucher event."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    order_id: str = Field(..., min_length=1)
    merchant_id: str = Field(..., min_length=1)
    refund_amount: float = Field(..., ge=0.0)
    original_purchase_amount: float = Field(default=0.0, ge=0.0)
    action_type: RefundActionType = RefundActionType.FULL_REFUND
    refund_method: RefundMethod = RefundMethod.ORIGINAL_CARD
    original_card_fingerprint: str = Field(default="")
    payout_card_fingerprint: str = Field(default="")
    receipt_verified: bool = True
    item_returned: bool = True
    approving_employee_id: str = Field(default="")
    device_id: str = Field(default="")
    ip_address: str = Field(default="")
    days_since_purchase: float = Field(default=0.0, ge=0.0)
    prior_fraud_flag: bool = False
    tenant_id: str = Field(default="default")
    metadata: dict[str, Any] = Field(default_factory=dict)


class RefundAssessmentResponse(BaseModel):
    """Response payload for a refund fraud assessment."""

    assessment_id: str
    event_id: str
    account_id: str
    order_id: str
    merchant_id: str
    action_type: str
    refund_method: str
    refund_amount: float
    risk_score: float
    risk_level: str
    defense_action: str
    signals: list[dict[str, Any]]
    hold_id: str | None = None
    case_id: str | None = None
    tenant_id: str
    timestamp: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RefundAssessmentListResponse(BaseModel):
    """Paginated list of refund fraud assessments."""

    total: int
    assessments: list[RefundAssessmentResponse]


class RefundHoldResponse(BaseModel):
    """Response payload for a reversible refund hold record."""

    hold_id: str
    account_id: str
    order_id: str
    merchant_id: str
    event_id: str
    refund_amount: float
    reason: str
    tenant_id: str
    status: str
    created_at: str
    resolved_at: str | None = None
    resolution_note: str = ""


class RefundHoldListResponse(BaseModel):
    """Paginated list of refund hold records."""

    total: int
    holds: list[RefundHoldResponse]


class RefundHoldResolveRequest(BaseModel):
    """Request payload for resolving an active refund hold."""

    model_config = ConfigDict(extra="forbid")

    outcome: RefundHoldStatus
    note: str = Field(default="")


def _refund_assessment_to_response(
    assessment: RefundAssessment,
) -> RefundAssessmentResponse:
    return RefundAssessmentResponse(**assessment.to_dict())


def _refund_hold_to_response(hold: RefundHoldRecord) -> RefundHoldResponse:
    return RefundHoldResponse(**hold.to_dict())


class SubscriptionEvaluateRequest(BaseModel):
    """Request payload for evaluating a subscription or free-trial lifecycle event."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(..., min_length=1)
    subscription_id: str = Field(..., min_length=1)
    merchant_id: str = Field(..., min_length=1)
    amount: float = Field(..., ge=0.0)
    action_type: SubscriptionActionType = SubscriptionActionType.TRIAL_SIGNUP
    plan_tier: PlanTier = PlanTier.FREE_TRIAL
    card_fingerprint: str = Field(default="")
    email: str = Field(default="")
    device_id: str = Field(default="")
    ip_address: str = Field(default="")
    is_virtual_or_prepaid_card: bool = False
    rebill_failed: bool = False
    prior_abuse_flag: bool = False
    tenant_id: str = Field(default="default")
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubscriptionAssessmentResponse(BaseModel):
    """Response payload for a subscription abuse assessment."""

    assessment_id: str
    event_id: str
    account_id: str
    subscription_id: str
    merchant_id: str
    action_type: str
    plan_tier: str
    amount: float
    risk_score: float
    risk_level: str
    defense_action: str
    signals: list[dict[str, Any]]
    freeze_id: str | None = None
    case_id: str | None = None
    tenant_id: str
    timestamp: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubscriptionAssessmentListResponse(BaseModel):
    """Paginated list of subscription abuse assessments."""

    total: int
    assessments: list[SubscriptionAssessmentResponse]


class SubscriptionFreezeResponse(BaseModel):
    """Response payload for a reversible subscription freeze record."""

    freeze_id: str
    account_id: str
    subscription_id: str
    merchant_id: str
    event_id: str
    amount: float
    reason: str
    tenant_id: str
    status: str
    created_at: str
    resolved_at: str | None = None
    resolution_note: str = ""


class SubscriptionFreezeListResponse(BaseModel):
    """Paginated list of subscription freeze records."""

    total: int
    freezes: list[SubscriptionFreezeResponse]


class SubscriptionFreezeResolveRequest(BaseModel):
    """Request payload for resolving an active subscription freeze."""

    model_config = ConfigDict(extra="forbid")

    outcome: SubscriptionFreezeStatus
    note: str = Field(default="")


def _subscription_assessment_to_response(
    assessment: SubscriptionAssessment,
) -> SubscriptionAssessmentResponse:
    return SubscriptionAssessmentResponse(**assessment.to_dict())


def _subscription_freeze_to_response(
    freeze: SubscriptionFreezeRecord,
) -> SubscriptionFreezeResponse:
    return SubscriptionFreezeResponse(**freeze.to_dict())


def create_app(
    *,
    model: FraudModel | None = None,
    model_path: Path | str | None = None,
    api_keys: list[str] | None = None,
    rate_limit_requests: int = 0,
    rate_limit_window_seconds: float = 60.0,
    max_concurrent_scoring: int = 0,
    audit_sink: AuditSink | None = None,
    explanation_provider: ExplanationProvider | None = None,
    fallback_mode: str | None = None,
    fallback_score: float | None = None,
    fallback_amount_threshold: float | None = None,
    degraded_mode: bool | None = None,
    enable_chaos_header: bool | None = None,
    shadow_model: FraudModel | None = None,
    shadow_model_path: Path | str | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    latency_budget_ms: float | None = None,
    circuit_breaker_failure_threshold: int = 5,
    circuit_breaker_recovery_timeout: float = 30.0,
    trace_exporter: TraceExporter | None = None,
    otlp_endpoint: str | None = None,
    otlp_service_name: str | None = None,
    otlp_timeout_seconds: float = DEFAULT_OTLP_TIMEOUT_SECONDS,
    attestation_path: Path | str | None = None,
    trust_bundle_path: Path | str | None = None,
    rules: RuleSet | None = None,
    rules_path: Path | str | None = None,
    rule_precedence: RulePrecedence | None = None,
    velocity_config: VelocityConfig | None = None,
    velocity_config_path: Path | str | None = None,
    challenger_model: FraudModel | None = None,
    challenger_model_path: Path | str | None = None,
    router: ChampionChallengerRouter | None = None,
    routing_policy: RoutingPolicy | None = None,
    routing_strategy: TrafficSplitStrategy | str | None = None,
    challenger_weight: float | None = None,
    routing_entity_key: str | None = None,
    canary_config: CanaryConfig | None = None,
    canary_max_discrepancy: float | None = None,
    canary_max_divergence: float | None = None,
    canary_auto_rollback: bool | None = None,
    feature_store: FeatureStoreProtocol | None = None,
    feature_store_path: Path | str | None = None,
    pipeline: DecisionGraph | None = None,
    enable_pipeline: bool = False,
    pipeline_executor: DecisionGraphExecutor | None = None,
    enable_pipeline_cache: bool = False,
    enable_speculative_pipeline: bool = False,
    pipeline_cache_ttl_seconds: float = 60.0,
    pipeline_cache_max_size: int = 1000,
    enable_pipeline_circuit_breaker: bool = False,
    pipeline_circuit_failure_threshold: int = 5,
    pipeline_circuit_recovery_timeout_seconds: float = 30.0,
    label_store: LabelIngestionStore | None = None,
    feedback_surveillance_analyzer: FeedbackSurveillanceAnalyzer | None = None,
    retraining_policy: RetrainingTriggerPolicy | None = None,
    entity_graph: EntityGraph | None = None,
    fraud_ring_detector: FraudRingDetector | None = None,
    graph_window_seconds: float = 86400.0,
    max_graph_nodes: int = 50000,
    geo_tracker: GeoLocationTracker | None = None,
    ip_resolver: IPGeoResolver | None = None,
    geo_feature_extractor: GeoFeatureExtractor | None = None,
    geo_window_seconds: float = 86400.0,
    geo_max_speed_kmh: float = 900.0,
    device_tracker: DeviceTracker | None = None,
    device_feature_extractor: DeviceFeatureExtractor | None = None,
    device_window_seconds: float = 86400.0,
    device_card_cycling_threshold: int = 3,
    device_cycling_threshold: int = 3,
    device_max_devices: int = 50000,
    merchant_tracker: MerchantTracker | None = None,
    merchant_feature_extractor: MerchantFeatureExtractor | None = None,
    merchant_window_seconds: float = 86400.0,
    merchant_max_merchants: int = 50000,
    merchant_chargeback_rate_threshold: float = 0.015,
    tenant_registry: TenantRegistry | None = None,
    event_bus: EventBus | None = None,
    challenge_manager: ChallengeManager | None = None,
    case_manager: CaseManager | None = None,
    chargeback_manager: ChargebackManager | None = None,
    ato_engine: AtoEngine | None = None,
    aml_engine: AmlEngine | None = None,
    sar_manager: SarManager | None = None,
    sif_engine: SyntheticIdentityEngine | None = None,
    mule_engine: MuleDetectionEngine | None = None,
    first_party_engine: FirstPartyFraudEngine | None = None,
    risk_orchestrator: UnifiedRiskOrchestrator | None = None,
    soar_engine: SoarEngine | None = None,
    wallet_engine: WalletFraudEngine | None = None,
    automation_bridge: CrossEngineAutomationBridge | None = None,
    app_scam_engine: AppScamDefenseEngine | None = None,
    card_testing_engine: CardTestingDefenseEngine | None = None,
    promo_abuse_engine: PromoAbuseDefenseEngine | None = None,
    bnpl_engine: BnplFraudDefenseEngine | None = None,
    gift_card_engine: GiftCardFraudDefenseEngine | None = None,
    refund_engine: RefundFraudDefenseEngine | None = None,
    subscription_engine: SubscriptionAbuseDefenseEngine | None = None,
) -> FastAPI:
    """Create an application using an injected model or a trusted artifact path.

    Args:
        model: Pre-loaded model instance.
        model_path: Path to model artifact directory.
        api_keys: Optional list of valid API keys. If provided, enables API key
            authentication via the `X-API-Key` header. When omitted, the
            comma-separated `FRAUD_API_KEYS` environment variable is used.
        rate_limit_requests: Maximum requests per window. If > 0, enables rate
            limiting per client IP. When not set, `FRAUD_RATE_LIMIT_REQUESTS`
            is used.
        rate_limit_window_seconds: Time window for rate limiting in seconds.
            When left at the default, `FRAUD_RATE_LIMIT_WINDOW_SECONDS` is used.
        max_concurrent_scoring: Maximum scoring requests allowed to run at the
            same time; 0 disables the cap. When 0, `FRAUD_MAX_CONCURRENT_SCORING`
            is used. Excess scoring requests receive HTTP 503 with `Retry-After`.
        audit_sink: Optional structured audit sink. If omitted, checks
            the `FRAUD_AUDIT_LOG_PATH` environment variable or defaults to NullAuditSink.
        explanation_provider: Optional explanation provider for natural language risk
            summaries. Defaults to offline deterministic TemplateExplanationProvider.
        fallback_mode: Fallback policy when degraded or on model failure:
            'raise' (default), 'rule' (heuristic on Amount), or 'constant'.
        fallback_score: Fixed score for 'constant' fallback mode (default: 0.5).
        fallback_amount_threshold: Amount cutoff for 'rule' fallback mode (default: 1000.0).
        degraded_mode: When True, bypasses primary model and uses fallback policy. Requires a
            fallback policy other than 'raise'.
        enable_chaos_header: When True, honor the `X-Simulate-Degraded` request header so a
            degraded-state fallback can be exercised on demand. Defaults to False, and when
            unset reads `FRAUD_ENABLE_CHAOS_HEADER`; the header is ignored unless enabled
            because any client able to reach the service could otherwise force fallback
            scoring for its own requests.
        shadow_model: Pre-loaded shadow challenger model instance.
        shadow_model_path: Path to shadow challenger model artifact directory.
        circuit_breaker: Optional pre-configured CircuitBreaker instance.
        latency_budget_ms: Max scoring latency (ms) before tripping circuit breaker. Applied
            to an injected `circuit_breaker` as well, overriding the instance's own budget
            and making the effective budget visible in the operational endpoints.
        circuit_breaker_failure_threshold: Consecutive failures before opening circuit breaker.
        circuit_breaker_recovery_timeout: Seconds before probing recovery in half-open state.
        trace_exporter: Optional injectable trace exporter; defaults to NullTraceExporter.
        otlp_endpoint: Optional OTLP/HTTP collector endpoint. Environment fallback is
            ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``.
        otlp_service_name: Service name included in exported spans.
        otlp_timeout_seconds: Collector request timeout for the optional OTLP exporter.
        attestation_path: Optional signed deployment attestation required before model load.
        trust_bundle_path: Optional rotation-aware trust bundle paired with attestation_path.
        rules: Optional pre-loaded declarative RuleSet.
        rules_path: Optional path to JSON or YAML declarative rules file.
        rule_precedence: Optional RulePrecedence strategy governing rule vs model priority.
        velocity_config: Optional pre-configured VelocityConfig specification.
        velocity_config_path: Optional path to JSON file defining VelocityConfig.
    """
    logging.basicConfig(level=logging.INFO)

    raw_mode = (
        (
            fallback_mode
            if fallback_mode is not None
            else os.getenv(FALLBACK_MODE_ENVIRONMENT_VARIABLE, "raise")
        )
        .lower()
        .strip()
    )
    if raw_mode not in {"raise", "rule", "constant"}:
        raise ValueError(
            f"Invalid fallback_mode '{raw_mode}'; must be 'raise', 'rule', or 'constant'."
        )
    resolved_fallback_mode = raw_mode

    raw_score = (
        fallback_score
        if fallback_score is not None
        else float(os.getenv(FALLBACK_SCORE_ENVIRONMENT_VARIABLE, "0.5"))
    )
    if not (0.0 <= raw_score <= 1.0):
        raise ValueError("fallback_score must be between 0.0 and 1.0.")
    resolved_fallback_score = raw_score

    resolved_fallback_amount = (
        fallback_amount_threshold
        if fallback_amount_threshold is not None
        else float(os.getenv(FALLBACK_AMOUNT_THRESHOLD_ENVIRONMENT_VARIABLE, "1000.0"))
    )

    resolved_degraded_mode = (
        degraded_mode
        if degraded_mode is not None
        else os.getenv(DEGRADED_MODE_ENVIRONMENT_VARIABLE, "false").lower() in {"1", "true", "yes"}
    )
    if resolved_degraded_mode and resolved_fallback_mode == "raise":
        # Degraded mode only means something with a fallback policy to activate; with
        # 'raise' the primary model would keep serving while /health reported degraded.
        raise ValueError(
            f"{DEGRADED_MODE_ENVIRONMENT_VARIABLE}/degraded_mode requires a fallback policy; "
            f"set fallback_mode to 'rule' or 'constant' instead of "
            f"'{resolved_fallback_mode}'."
        )

    resolved_enable_chaos_header = (
        enable_chaos_header
        if enable_chaos_header is not None
        else os.getenv(ENABLE_CHAOS_HEADER_ENVIRONMENT_VARIABLE, "false").lower()
        in {"1", "true", "yes"}
    )

    resolved_shadow_path = shadow_model_path or os.getenv(SHADOW_MODEL_PATH_ENVIRONMENT_VARIABLE)
    resolved_attestation_path = attestation_path or os.getenv(ATTESTATION_PATH_ENVIRONMENT_VARIABLE)
    resolved_trust_bundle_path = trust_bundle_path or os.getenv(
        TRUST_BUNDLE_PATH_ENVIRONMENT_VARIABLE
    )
    if (resolved_attestation_path is None) != (resolved_trust_bundle_path is None):
        raise ValueError(
            f"{ATTESTATION_PATH_ENVIRONMENT_VARIABLE} and "
            f"{TRUST_BUNDLE_PATH_ENVIRONMENT_VARIABLE} must be configured together."
        )

    cb_enabled = (
        circuit_breaker is not None
        or latency_budget_ms is not None
        or os.getenv(CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE, "false").lower()
        in {"1", "true", "yes"}
    )
    resolved_latency_budget_ms = _resolve_optional_positive_float(
        CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE,
        os.getenv(CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE),
    )
    if latency_budget_ms is not None:
        resolved_latency_budget_ms = latency_budget_ms

    resolved_cb: CircuitBreaker | None = None
    if circuit_breaker is not None:
        resolved_cb = circuit_breaker
        if resolved_latency_budget_ms is not None:
            resolved_cb.latency_budget_ms = resolved_latency_budget_ms
    elif cb_enabled:
        fail_thresh = _resolve_positive_int(
            CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE,
            os.getenv(
                CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE,
                str(circuit_breaker_failure_threshold),
            ).strip(),
        )
        recov_timeout = _resolve_positive_float(
            CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE,
            os.getenv(
                CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE,
                str(circuit_breaker_recovery_timeout),
            ).strip(),
        )
        resolved_cb = CircuitBreaker(
            failure_threshold=fail_thresh,
            recovery_timeout=recov_timeout,
            latency_budget_ms=resolved_latency_budget_ms,
        )

    resolved_rules_path = rules_path or os.getenv(RULES_PATH_ENVIRONMENT_VARIABLE)
    resolved_rules: RuleSet | None = rules
    if resolved_rules is None and resolved_rules_path is not None:
        resolved_rules = RuleSet.load_file(resolved_rules_path)

    raw_precedence = os.getenv(RULE_PRECEDENCE_ENVIRONMENT_VARIABLE)
    if rule_precedence is not None:
        resolved_precedence = rule_precedence
    elif raw_precedence:
        resolved_precedence = RulePrecedence(raw_precedence.strip().lower())
    else:
        resolved_precedence = RulePrecedence.RULES_OVERRIDE_MODEL

    resolved_velocity_path = velocity_config_path or os.getenv(
        VELOCITY_CONFIG_PATH_ENVIRONMENT_VARIABLE
    )
    resolved_velocity_config: VelocityConfig | None = velocity_config
    if resolved_velocity_config is None and resolved_velocity_path is not None:
        resolved_velocity_config = VelocityConfig.load_file(resolved_velocity_path)

    resolved_velocity_buffer: VelocityWindowBuffer | None = (
        VelocityWindowBuffer(config=resolved_velocity_config)
        if resolved_velocity_config is not None
        else None
    )

    resolved_feature_store_path = feature_store_path or os.getenv(
        FEATURE_STORE_PATH_ENVIRONMENT_VARIABLE
    )
    resolved_feature_store: FeatureStoreProtocol | None = feature_store
    if resolved_feature_store is None and resolved_feature_store_path is not None:
        resolved_feature_store = FileFeatureStore.from_file(resolved_feature_store_path)

    raw_pipeline_env = os.getenv(PIPELINE_ENABLED_ENVIRONMENT_VARIABLE)
    resolved_pipeline_enabled = (
        enable_pipeline
        or (
            raw_pipeline_env.lower() in ("true", "1", "yes")
            if raw_pipeline_env is not None
            else False
        )
        or (pipeline is not None)
    )

    raw_cache_env = os.getenv(PIPELINE_CACHE_ENABLED_ENVIRONMENT_VARIABLE)
    resolved_pipeline_cache_enabled = enable_pipeline_cache or (
        raw_cache_env.lower() in ("true", "1", "yes") if raw_cache_env is not None else False
    )

    raw_spec_env = os.getenv(PIPELINE_SPECULATIVE_ENVIRONMENT_VARIABLE)
    resolved_pipeline_speculative_enabled = enable_speculative_pipeline or (
        raw_spec_env.lower() in ("true", "1", "yes") if raw_spec_env is not None else False
    )

    raw_ttl_env = os.getenv(PIPELINE_CACHE_TTL_ENVIRONMENT_VARIABLE)
    resolved_pipeline_cache_ttl = (
        float(raw_ttl_env) if raw_ttl_env is not None else pipeline_cache_ttl_seconds
    )

    raw_size_env = os.getenv(PIPELINE_CACHE_SIZE_ENVIRONMENT_VARIABLE)
    resolved_pipeline_cache_max_size = (
        int(raw_size_env) if raw_size_env is not None else pipeline_cache_max_size
    )

    raw_pipe_cb_env = os.getenv(PIPELINE_CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE)
    resolved_pipeline_cb_enabled = enable_pipeline_circuit_breaker or (
        raw_pipe_cb_env.lower() in ("true", "1", "yes") if raw_pipe_cb_env is not None else False
    )

    raw_pipe_thresh_env = os.getenv(PIPELINE_CIRCUIT_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE)
    resolved_pipeline_cb_failure_threshold = (
        int(raw_pipe_thresh_env)
        if raw_pipe_thresh_env is not None
        else pipeline_circuit_failure_threshold
    )

    raw_pipe_recov_env = os.getenv(PIPELINE_CIRCUIT_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE)
    resolved_pipeline_cb_recovery_timeout = (
        float(raw_pipe_recov_env)
        if raw_pipe_recov_env is not None
        else pipeline_circuit_recovery_timeout_seconds
    )

    resolved_entity_graph: EntityGraph | None = entity_graph
    if resolved_entity_graph is None:
        raw_graph_window = os.getenv(GRAPH_WINDOW_SECONDS_ENVIRONMENT_VARIABLE)
        eff_graph_window = (
            float(raw_graph_window) if raw_graph_window is not None else graph_window_seconds
        )
        raw_graph_nodes = os.getenv(MAX_GRAPH_NODES_ENVIRONMENT_VARIABLE)
        eff_graph_nodes = int(raw_graph_nodes) if raw_graph_nodes is not None else max_graph_nodes
        resolved_entity_graph = EntityGraph(
            GraphConfig(window_seconds=eff_graph_window, max_transactions=eff_graph_nodes)
        )

    resolved_fraud_ring_detector: FraudRingDetector | None = fraud_ring_detector
    if resolved_fraud_ring_detector is None and resolved_entity_graph is not None:
        resolved_fraud_ring_detector = FraudRingDetector(resolved_entity_graph)

    resolved_geo_tracker: GeoLocationTracker | None = geo_tracker
    resolved_ip_resolver: IPGeoResolver | None = ip_resolver
    resolved_geo_feature_extractor: GeoFeatureExtractor | None = geo_feature_extractor

    if resolved_geo_tracker is None:
        raw_geo_window = os.getenv(GEO_WINDOW_SECONDS_ENVIRONMENT_VARIABLE)
        eff_geo_window = float(raw_geo_window) if raw_geo_window is not None else geo_window_seconds
        raw_geo_speed = os.getenv(GEO_MAX_SPEED_KMH_ENVIRONMENT_VARIABLE)
        eff_geo_speed = float(raw_geo_speed) if raw_geo_speed is not None else geo_max_speed_kmh
        resolved_geo_tracker = GeoLocationTracker(
            window_seconds=eff_geo_window,
            max_speed_kmh=eff_geo_speed,
        )

    if resolved_ip_resolver is None:
        resolved_ip_resolver = IPGeoResolver()

    if resolved_geo_feature_extractor is None and resolved_geo_tracker is not None:
        resolved_geo_feature_extractor = GeoFeatureExtractor(
            tracker=resolved_geo_tracker,
            resolver=resolved_ip_resolver,
            config=GeoFeatureConfig(max_speed_kmh=resolved_geo_tracker.max_speed_kmh),
        )

    resolved_device_tracker: DeviceTracker | None = device_tracker
    resolved_device_feature_extractor: DeviceFeatureExtractor | None = device_feature_extractor

    if resolved_device_tracker is None:
        raw_dev_window = os.getenv(DEVICE_WINDOW_SECONDS_ENVIRONMENT_VARIABLE)
        eff_dev_window = (
            float(raw_dev_window) if raw_dev_window is not None else device_window_seconds
        )
        raw_card_thresh = os.getenv(DEVICE_CARD_CYCLING_THRESHOLD_ENVIRONMENT_VARIABLE)
        eff_card_thresh = (
            int(raw_card_thresh) if raw_card_thresh is not None else device_card_cycling_threshold
        )
        raw_dev_thresh = os.getenv(DEVICE_CYCLING_THRESHOLD_ENVIRONMENT_VARIABLE)
        eff_dev_thresh = (
            int(raw_dev_thresh) if raw_dev_thresh is not None else device_cycling_threshold
        )
        raw_max_dev = os.getenv(DEVICE_MAX_DEVICES_ENVIRONMENT_VARIABLE)
        eff_max_dev = int(raw_max_dev) if raw_max_dev is not None else device_max_devices
        resolved_device_tracker = DeviceTracker(
            config=DeviceTrackerConfig(
                window_seconds=eff_dev_window,
                max_devices=eff_max_dev,
                card_cycling_threshold=eff_card_thresh,
                device_cycling_threshold=eff_dev_thresh,
            )
        )

    if resolved_device_feature_extractor is None and resolved_device_tracker is not None:
        resolved_device_feature_extractor = DeviceFeatureExtractor(
            tracker=resolved_device_tracker,
        )

    resolved_merchant_tracker: MerchantTracker | None = merchant_tracker
    resolved_merchant_feature_extractor: MerchantFeatureExtractor | None = (
        merchant_feature_extractor
    )

    if resolved_merchant_tracker is None:
        raw_merch_window = os.getenv(MERCHANT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE)
        eff_merch_window = (
            float(raw_merch_window) if raw_merch_window is not None else merchant_window_seconds
        )
        raw_max_merch = os.getenv(MERCHANT_MAX_MERCHANTS_ENVIRONMENT_VARIABLE)
        eff_max_merch = int(raw_max_merch) if raw_max_merch is not None else merchant_max_merchants
        raw_cb_thresh = os.getenv(MERCHANT_CHARGEBACK_RATE_THRESHOLD_ENVIRONMENT_VARIABLE)
        eff_cb_thresh = (
            float(raw_cb_thresh)
            if raw_cb_thresh is not None
            else merchant_chargeback_rate_threshold
        )
        resolved_merchant_tracker = MerchantTracker(
            config=MerchantTrackerConfig(
                window_seconds=eff_merch_window,
                max_merchants=eff_max_merch,
                chargeback_rate_threshold=eff_cb_thresh,
            )
        )

    if resolved_merchant_feature_extractor is None and resolved_merchant_tracker is not None:
        resolved_merchant_feature_extractor = MerchantFeatureExtractor(
            tracker=resolved_merchant_tracker,
        )

    metrics_registry = CollectorRegistry()
    tenant_evaluations_counter = Counter(
        "fraud_tenant_evaluations_total",
        "Total fraud evaluations categorized by tenant ID, tier, and outcome.",
        ["tenant_id", "tier", "outcome"],
        registry=metrics_registry,
    )
    tenant_rule_overrides_counter = Counter(
        "fraud_tenant_rule_overrides_total",
        "Total rule matches triggered on tenant custom or federated rules.",
        ["tenant_id", "rule_id"],
        registry=metrics_registry,
    )
    event_bus_published_counter = Counter(
        "fraud_event_bus_published_total",
        "Total domain events published to event bus.",
        ["event_type", "tenant_id"],
        registry=metrics_registry,
    )
    webhook_dispatches_counter = Counter(
        "fraud_webhook_dispatches_total",
        "Total webhook notification dispatches by delivery status.",
        ["status", "tenant_id"],
        registry=metrics_registry,
    )
    webhook_dlq_size_gauge = Gauge(
        "fraud_webhook_dlq_size",
        "Current number of failed webhook events retained in the dead-letter queue.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    challenges_issued_counter = Counter(
        "fraud_challenges_issued_total",
        "Total step-up challenge sessions created.",
        ["tenant_id", "method"],
        registry=metrics_registry,
    )
    challenges_verified_counter = Counter(
        "fraud_challenges_verified_total",
        "Total step-up challenge sessions successfully verified.",
        ["tenant_id", "method"],
        registry=metrics_registry,
    )
    challenges_failed_counter = Counter(
        "fraud_challenges_failed_total",
        "Total step-up challenge verification failures by reason.",
        ["tenant_id", "method", "reason"],
        registry=metrics_registry,
    )
    cases_created_counter = Counter(
        "fraud_cases_total",
        "Total fraud cases created by priority.",
        ["tenant_id", "priority"],
        registry=metrics_registry,
    )
    cases_resolved_counter = Counter(
        "fraud_cases_resolved_total",
        "Total fraud cases resolved by disposition.",
        ["tenant_id", "disposition"],
        registry=metrics_registry,
    )
    evidence_packages_counter = Counter(
        "fraud_evidence_packages_total",
        "Total dispute evidence packages compiled.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    chargebacks_received_counter = Counter(
        "fraud_chargebacks_received_total",
        "Total card scheme chargebacks received by scheme and category.",
        ["tenant_id", "scheme", "category"],
        registry=metrics_registry,
    )
    chargebacks_represented_counter = Counter(
        "fraud_chargebacks_represented_total",
        "Total card scheme disputes represented with evidence packages.",
        ["tenant_id", "scheme"],
        registry=metrics_registry,
    )
    chargebacks_won_counter = Counter(
        "fraud_chargebacks_won_total",
        "Total card scheme disputes successfully won in representment.",
        ["tenant_id", "scheme"],
        registry=metrics_registry,
    )
    chargebacks_lost_counter = Counter(
        "fraud_chargebacks_lost_total",
        "Total card scheme disputes resolved as lost or accepted liability.",
        ["tenant_id", "scheme"],
        registry=metrics_registry,
    )
    chargeback_exposure_gauge = Gauge(
        "fraud_chargeback_financial_exposure_amount",
        "Total disputed exposure amount across active chargeback disputes.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    ato_login_attempts_counter = Counter(
        "fraud_ato_login_attempts_total",
        "Total authentication attempts evaluated by ATO engine.",
        ["tenant_id", "outcome", "action"],
        registry=metrics_registry,
    )
    ato_evaluations_counter = Counter(
        "fraud_ato_risk_assessments_total",
        "Total ATO risk evaluations executed.",
        ["tenant_id", "action"],
        registry=metrics_registry,
    )
    ato_quarantines_counter = Counter(
        "fraud_ato_quarantines_total",
        "Total user accounts quarantined for ATO security breach.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    aml_transactions_counter = Counter(
        "fraud_aml_transactions_monitored_total",
        "Total transactions evaluated by AML engine.",
        ["tenant_id", "action", "risk_level"],
        registry=metrics_registry,
    )
    aml_alerts_counter = Counter(
        "fraud_aml_alerts_total",
        "Total AML alerts triggered.",
        ["tenant_id", "typology", "risk_level"],
        registry=metrics_registry,
    )
    aml_sanction_hits_counter = Counter(
        "fraud_aml_sanction_hits_total",
        "Total sanctions and PEP watchlist matches detected.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    aml_sars_created_counter = Counter(
        "fraud_aml_sars_created_total",
        "Total SAR dossiers compiled.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    aml_sars_filed_counter = Counter(
        "fraud_aml_sars_filed_total",
        "Total SAR dossiers transitioned to FILED status.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    sif_evaluations_counter = Counter(
        "fraud_sif_evaluations_total",
        "Total synthetic identity fraud evaluations performed.",
        ["tenant_id", "action", "risk_level"],
        registry=metrics_registry,
    )
    sif_anomalies_counter = Counter(
        "fraud_sif_anomalies_total",
        "Total synthetic identity fraud anomalies detected.",
        ["tenant_id", "anomaly_type"],
        registry=metrics_registry,
    )
    sif_high_risk_counter = Counter(
        "fraud_sif_high_risk_total",
        "Total synthetic identity evaluations flagged as HIGH or CRITICAL risk.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    sif_blocks_counter = Counter(
        "fraud_sif_blocks_total",
        "Total applications blocked due to synthetic identity fraud.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    mule_evaluations_counter = Counter(
        "fraud_mule_evaluations_total",
        "Total money mule account evaluations performed.",
        ["tenant_id", "action", "risk_level"],
        registry=metrics_registry,
    )
    mule_anomalies_counter = Counter(
        "fraud_mule_anomalies_total",
        "Total money mule anomalies detected.",
        ["tenant_id", "anomaly_type"],
        registry=metrics_registry,
    )
    mule_flagged_counter = Counter(
        "fraud_mule_flagged_total",
        "Total accounts flagged as HIGH or CRITICAL mule risk.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    first_party_evaluations_counter = Counter(
        "fraud_first_party_evaluations_total",
        "Total first-party fraud and refund abuse evaluations performed.",
        ["tenant_id", "action", "risk_level"],
        registry=metrics_registry,
    )
    first_party_anomalies_counter = Counter(
        "fraud_first_party_anomalies_total",
        "Total first-party fraud anomalies detected.",
        ["tenant_id", "anomaly_type"],
        registry=metrics_registry,
    )
    first_party_restricted_counter = Counter(
        "fraud_first_party_restricted_total",
        "Total accounts restricted or blocked for first-party abuse.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    orchestrator_evaluations_counter = Counter(
        "fraud_orchestrator_evaluations_total",
        "Total cross-engine unified risk evaluations performed.",
        ["tenant_id", "action", "risk_level"],
        registry=metrics_registry,
    )
    orchestrator_patterns_counter = Counter(
        "fraud_orchestrator_patterns_total",
        "Total cross-signal compound patterns detected by the risk orchestrator.",
        ["tenant_id", "pattern"],
        registry=metrics_registry,
    )
    orchestrator_escalations_counter = Counter(
        "fraud_orchestrator_escalations_total",
        "Total entities restricted or escalated by the unified risk orchestrator.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    soar_playbooks_executed_counter = Counter(
        "fraud_soar_playbooks_executed_total",
        "Total SOAR incident response playbooks executed.",
        ["tenant_id", "playbook_id", "status"],
        registry=metrics_registry,
    )
    soar_containments_applied_counter = Counter(
        "fraud_soar_containments_applied_total",
        "Total compensating containment controls applied by SOAR playbooks.",
        ["tenant_id", "control_type"],
        registry=metrics_registry,
    )
    soar_rollbacks_counter = Counter(
        "fraud_soar_rollbacks_total",
        "Total SOAR playbook executions rolled back by operators.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    wallet_provisioning_evaluations_counter = Counter(
        "fraud_wallet_provisioning_evaluations_total",
        "Total digital wallet provisioning risk evaluations performed.",
        ["tenant_id", "provider", "path"],
        registry=metrics_registry,
    )
    wallet_anomalies_counter = Counter(
        "fraud_wallet_anomalies_total",
        "Total digital wallet provisioning and token anomalies detected.",
        ["tenant_id", "anomaly_type"],
        registry=metrics_registry,
    )
    wallet_token_suspensions_counter = Counter(
        "fraud_wallet_token_suspensions_total",
        "Total digital wallet network tokens suspended or deactivated.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_dispatches_counter = Counter(
        "fraud_automation_bridge_dispatches_total",
        "Total cross-engine automation bridge dispatches recorded.",
        ["tenant_id", "action", "status"],
        registry=metrics_registry,
    )
    automation_bridge_tokens_suspended_counter = Counter(
        "fraud_automation_bridge_tokens_suspended_total",
        "Total digital wallet tokens auto-suspended by the automation bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_soar_triggers_counter = Counter(
        "fraud_automation_bridge_soar_triggers_total",
        "Total SOAR playbooks auto-triggered by the automation bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_app_scam_correlations_counter = Counter(
        "fraud_automation_bridge_app_scam_correlations_total",
        "Total APP scam to mule beneficiary correlations executed by the automation bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_card_testing_correlations_counter = Counter(
        "fraud_automation_bridge_card_testing_correlations_total",
        "Total card-testing to merchant gateway correlations executed by the automation bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_promo_abuse_correlations_counter = Counter(
        "fraud_automation_bridge_promo_abuse_correlations_total",
        "Total promo/loyalty abuse to first-party ring correlations executed by the bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_bnpl_correlations_counter = Counter(
        "fraud_automation_bridge_bnpl_correlations_total",
        "Total BNPL stacking/FPD to synthetic ring correlations executed by the bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_gift_card_correlations_counter = Counter(
        "fraud_automation_bridge_gift_card_correlations_total",
        "Total gift-card cash-out to mule ring correlations executed by the bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    automation_bridge_refund_correlations_counter = Counter(
        "fraud_automation_bridge_refund_correlations_total",
        "Total refund abuse to first-party ring correlations executed by the bridge.",
        ["tenant_id"],
        registry=metrics_registry,
    )
    app_scam_evaluations_counter = Counter(
        "fraud_app_scam_evaluations_total",
        "Total Authorized Push Payment (APP) scam evaluations performed.",
        ["tenant_id", "risk_level", "action", "typology"],
        registry=metrics_registry,
    )
    app_scam_signals_counter = Counter(
        "fraud_app_scam_signals_total",
        "Total APP scam social engineering signals detected by type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    app_scam_holds_counter = Counter(
        "fraud_app_scam_holds_total",
        "Total APP scam cooling-off holds placed or resolved.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    card_testing_evaluations_counter = Counter(
        "fraud_card_testing_evaluations_total",
        "Total card-testing and BIN enumeration probe evaluations performed.",
        ["tenant_id", "risk_level", "action"],
        registry=metrics_registry,
    )
    card_testing_signals_counter = Counter(
        "fraud_card_testing_signals_total",
        "Total card-testing signals detected by signal type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    card_testing_throttles_counter = Counter(
        "fraud_card_testing_throttles_total",
        "Total BIN/IP card-testing throttle rules applied or lifted.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    promo_abuse_evaluations_counter = Counter(
        "fraud_promo_abuse_evaluations_total",
        "Total promo, referral, and loyalty abuse evaluations performed.",
        ["tenant_id", "risk_level", "action"],
        registry=metrics_registry,
    )
    promo_abuse_signals_counter = Counter(
        "fraud_promo_abuse_signals_total",
        "Total promo/loyalty abuse signals detected by signal type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    promo_abuse_freezes_counter = Counter(
        "fraud_promo_abuse_freezes_total",
        "Total loyalty wallet freezes placed or resolved.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    bnpl_evaluations_counter = Counter(
        "fraud_bnpl_evaluations_total",
        "Total BNPL installment stacking and FPD evaluations performed.",
        ["tenant_id", "risk_level", "action"],
        registry=metrics_registry,
    )
    bnpl_signals_counter = Counter(
        "fraud_bnpl_signals_total",
        "Total BNPL stacking and FPD signals detected by signal type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    bnpl_holds_counter = Counter(
        "fraud_bnpl_holds_total",
        "Total BNPL installment plan holds placed or resolved.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    gift_card_evaluations_counter = Counter(
        "fraud_gift_card_evaluations_total",
        "Total gift-card and stored-value fraud evaluations performed.",
        ["tenant_id", "risk_level", "action"],
        registry=metrics_registry,
    )
    gift_card_signals_counter = Counter(
        "fraud_gift_card_signals_total",
        "Total gift-card fraud signals detected by signal type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    gift_card_freezes_counter = Counter(
        "fraud_gift_card_freezes_total",
        "Total gift-card freezes placed or resolved.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    refund_evaluations_counter = Counter(
        "fraud_refund_evaluations_total",
        "Total refund and return fraud evaluations performed.",
        ["tenant_id", "risk_level", "action"],
        registry=metrics_registry,
    )
    refund_signals_counter = Counter(
        "fraud_refund_signals_total",
        "Total refund fraud signals detected by signal type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    refund_holds_counter = Counter(
        "fraud_refund_holds_total",
        "Total refund holds placed or resolved.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    subscription_evaluations_counter = Counter(
        "fraud_subscription_evaluations_total",
        "Total subscription and free-trial abuse evaluations performed.",
        ["tenant_id", "risk_level", "action"],
        registry=metrics_registry,
    )
    subscription_signals_counter = Counter(
        "fraud_subscription_signals_total",
        "Total subscription abuse signals detected by signal type.",
        ["tenant_id", "signal_type"],
        registry=metrics_registry,
    )
    subscription_freezes_counter = Counter(
        "fraud_subscription_freezes_total",
        "Total subscription freezes placed or resolved.",
        ["tenant_id", "status"],
        registry=metrics_registry,
    )
    merchant_anomalies_counter = Counter(
        "fraud_merchant_anomalies_total",
        "Total merchant risk and chargeback anomalies detected by anomaly type.",
        ["anomaly_type"],
        registry=metrics_registry,
    )
    merchant_evaluations_counter = Counter(
        "fraud_merchant_evaluations_total",
        "Total merchant risk evaluations performed.",
        registry=metrics_registry,
    )
    merchant_tracked_gauge = Gauge(
        "fraud_merchant_tracked_merchants_total",
        "Total active tracked merchants in sliding temporal window.",
        registry=metrics_registry,
    )
    device_anomalies_counter = Counter(
        "fraud_device_anomalies_total",
        "Total device and browser anomalies detected by anomaly type.",
        ["anomaly_type"],
        registry=metrics_registry,
    )
    device_evaluations_counter = Counter(
        "fraud_device_evaluations_total",
        "Total device fingerprint evaluations performed.",
        registry=metrics_registry,
    )
    device_tracked_gauge = Gauge(
        "fraud_device_tracked_devices_total",
        "Total active tracked devices in sliding temporal window.",
        registry=metrics_registry,
    )
    geo_impossible_travel_counter = Counter(
        "fraud_geo_impossible_travel_total",
        "Total impossible travel geolocation anomalies detected.",
        registry=metrics_registry,
    )
    geo_events_counter = Counter(
        "fraud_geo_events_total",
        "Total geolocation events processed.",
        registry=metrics_registry,
    )
    geo_distance_counter = Counter(
        "fraud_geo_distance_kilometers",
        "Total cumulative geodesic displacement tracked in kilometers.",
        registry=metrics_registry,
    )
    graph_nodes_gauge = Gauge(
        "fraud_graph_nodes_total",
        "Total active entity nodes in the link graph by entity type.",
        ["entity_type"],
        registry=metrics_registry,
    )
    graph_edges_gauge = Gauge(
        "fraud_graph_edges_total",
        "Total active edges in the bipartite entity-transaction graph.",
        registry=metrics_registry,
    )
    graph_rings_counter = Counter(
        "fraud_graph_rings_detected_total",
        "Total fraud syndicates and rings detected by severity.",
        ["severity"],
        registry=metrics_registry,
    )
    graph_ring_detection_duration = Histogram(
        "fraud_graph_ring_detection_seconds",
        "Latency of fraud ring community detection in seconds.",
        registry=metrics_registry,
    )
    request_counter = Counter(
        "http_requests_total",
        "Total HTTP requests handled.",
        ["method", "path", "status_code"],
        registry=metrics_registry,
    )
    request_duration = Histogram(
        "http_request_duration_seconds",
        "HTTP request duration in seconds.",
        ["method", "path"],
        registry=metrics_registry,
    )
    prediction_counter = Counter(
        "fraud_predictions_total",
        "Total scored transactions by decision.",
        ["is_fraud"],
        registry=metrics_registry,
    )
    decision_counter = Counter(
        "fraud_decisions_total",
        "Total scored transactions by decision policy tier.",
        ["action"],
        registry=metrics_registry,
    )
    score_histogram = Histogram(
        "fraud_output_score",
        "Distribution of model prediction fraud scores.",
        buckets=(0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
        registry=metrics_registry,
    )
    fallback_counter = Counter(
        "fraud_fallback_predictions_total",
        "Total fallback predictions executed due to degraded mode or runtime error.",
        ["mode", "reason"],
        registry=metrics_registry,
    )
    circuit_breaker_gauge = Gauge(
        "fraud_circuit_breaker_state",
        "State of the scoring circuit breaker (0=closed, 1=half_open, 2=open).",
        registry=metrics_registry,
    )
    circuit_breaker_tripped_counter = Counter(
        "fraud_circuit_breaker_tripped_total",
        "Total times the scoring circuit breaker has tripped to open.",
        registry=metrics_registry,
    )
    shadow_evaluations_counter = Counter(
        "fraud_shadow_evaluations_total",
        "Total transactions evaluated by shadow challenger model.",
        ["has_discrepancy"],
        registry=metrics_registry,
    )
    shadow_discrepancies_counter = Counter(
        "fraud_shadow_discrepancies_total",
        "Total shadow challenger classification discrepancies with primary model.",
        ["shadow_decision", "primary_decision"],
        registry=metrics_registry,
    )
    scoring_rejected_counter = Counter(
        "fraud_scoring_rejected_total",
        "Total requests rejected before scoring by an optional guardrail.",
        ["reason"],
        registry=metrics_registry,
    )
    rules_counter = Counter(
        "fraud_rules_triggered_total",
        "Total transactions triggering declarative decision rules.",
        ["rule_id", "action"],
        registry=metrics_registry,
    )
    velocity_enrichments_counter = Counter(
        "fraud_velocity_enrichments_total",
        "Total transactions enriched with sliding window velocity features.",
        registry=metrics_registry,
    )
    velocity_entities_gauge = Gauge(
        "fraud_velocity_entities_active",
        "Number of active unique entities tracked in the velocity window buffer.",
        registry=metrics_registry,
    )
    recalibrated_predictions_counter = Counter(
        "fraud_recalibrated_predictions_total",
        "Total predictions processed with post-hoc probability recalibration.",
        ["method"],
        registry=metrics_registry,
    )
    routing_predictions_counter = Counter(
        "fraud_routing_predictions_total",
        "Total prediction decisions routed by model role and version.",
        ["route", "model_version"],
        registry=metrics_registry,
    )
    shadow_discrepancy_total_counter = Counter(
        "fraud_shadow_discrepancy_total",
        "Total shadow challenger classification discrepancies with primary model.",
        ["shadow_decision", "primary_decision"],
        registry=metrics_registry,
    )
    canary_status_gauge = Gauge(
        "fraud_canary_status",
        "Current operational status of canary routing (1=active, 0=inactive).",
        ["status"],
        registry=metrics_registry,
    )
    feature_lookups_counter = Counter(
        "fraud_feature_lookups_total",
        "Total online feature lookups performed by the feature store.",
        ["entity_key", "status"],
        registry=metrics_registry,
    )
    pipeline_stage_duration_histogram = Histogram(
        "fraud_pipeline_stage_duration_seconds",
        "Duration of decision graph pipeline stages in seconds.",
        ["stage", "status"],
        registry=metrics_registry,
    )
    pipeline_executions_counter = Counter(
        "fraud_pipeline_executions_total",
        "Total decision graph pipeline executions.",
        ["status", "degraded"],
        registry=metrics_registry,
    )
    pipeline_cache_hits_counter = Counter(
        "fraud_pipeline_cache_hits_total",
        "Total pipeline stage cache hits.",
        ["stage"],
        registry=metrics_registry,
    )
    pipeline_cache_misses_counter = Counter(
        "fraud_pipeline_cache_misses_total",
        "Total pipeline stage cache misses.",
        ["stage"],
        registry=metrics_registry,
    )
    pipeline_speculative_executions_counter = Counter(
        "fraud_pipeline_speculative_executions_total",
        "Total speculative pipeline evaluations launched.",
        registry=metrics_registry,
    )
    pipeline_speculative_hits_counter = Counter(
        "fraud_pipeline_speculative_hits_total",
        "Total speculative pipeline evaluation hits adopted.",
        registry=metrics_registry,
    )
    pipeline_replay_evaluations_counter = Counter(
        "fraud_pipeline_replay_evaluations_total",
        "Total audit log replay evaluations through decision graph.",
        ["status"],
        registry=metrics_registry,
    )
    pipeline_replay_discrepancies_counter = Counter(
        "fraud_pipeline_replay_discrepancies_total",
        "Total discrepancies identified during pipeline replay.",
        registry=metrics_registry,
    )
    pipeline_circuit_short_circuits_counter = Counter(
        "fraud_pipeline_circuit_short_circuits_total",
        "Total short-circuited executions triggered by stage circuit breaker.",
        ["stage"],
        registry=metrics_registry,
    )
    pipeline_circuit_state_gauge = Gauge(
        "fraud_pipeline_circuit_state",
        "Current state of pipeline stage circuit breaker (0=closed, 1=open, 2=half_open).",
        ["stage"],
        registry=metrics_registry,
    )
    pipeline_chaos_simulations_counter = Counter(
        "fraud_pipeline_chaos_simulations_total",
        "Total chaos resilience simulations performed.",
        ["status"],
        registry=metrics_registry,
    )
    delayed_labels_counter = Counter(
        "fraud_delayed_labels_ingested_total",
        "Total asynchronous delayed feedback labels ingested.",
        ["dispute_type", "is_fraud"],
        registry=metrics_registry,
    )
    realized_auprc_gauge = Gauge(
        "fraud_realized_auprc",
        "Realized area under precision-recall curve on matured cohorts.",
        registry=metrics_registry,
    )
    realized_precision_gauge = Gauge(
        "fraud_realized_precision",
        "Realized precision on matured cohorts.",
        registry=metrics_registry,
    )
    realized_recall_gauge = Gauge(
        "fraud_realized_recall",
        "Realized recall on matured cohorts.",
        registry=metrics_registry,
    )
    retraining_triggers_counter = Counter(
        "fraud_retraining_triggers_total",
        "Total automated retraining triggers generated due to policy breaches.",
        registry=metrics_registry,
    )
    retraining_runs_counter = Counter(
        "fraud_retraining_runs_total",
        "Total automated closed-loop retraining executions.",
        ["status", "trigger_reason"],
        registry=metrics_registry,
    )
    challenger_verification_gauge = Gauge(
        "fraud_challenger_verification_status",
        "Operational status of challenger verification gating.",
        ["status", "candidate_version"],
        registry=metrics_registry,
    )
    model_promotions_counter = Counter(
        "fraud_model_promotions_total",
        "Total model promotion and dynamic canary adjustment events.",
        ["promotion_type", "status"],
        registry=metrics_registry,
    )

    if resolved_cb is not None:
        # Keep a caller-supplied callback: the metrics counter is chained onto it
        # instead of replacing it, so an injected breaker's own instrumentation runs.
        caller_on_trip = resolved_cb.on_trip
        if caller_on_trip is None:

            def on_trip() -> None:
                circuit_breaker_tripped_counter.inc()

            resolved_cb.on_trip = on_trip
        else:

            def on_trip_with_caller() -> None:
                caller_on_trip()
                circuit_breaker_tripped_counter.inc()

            resolved_cb.on_trip = on_trip_with_caller

    resolved_trace_exporter = trace_exporter
    if resolved_trace_exporter is None:
        configured_otlp_endpoint = otlp_endpoint or os.getenv(OTLP_ENDPOINT_ENVIRONMENT_VARIABLE)
        if configured_otlp_endpoint:
            configured_service_name = (
                otlp_service_name
                or os.getenv(OTLP_SERVICE_NAME_ENVIRONMENT_VARIABLE)
                or DEFAULT_SERVICE_NAME
            )
            configured_timeout = float(
                os.getenv(OTLP_TIMEOUT_ENVIRONMENT_VARIABLE, str(otlp_timeout_seconds))
            )
            resolved_trace_exporter = OTLPHttpTraceExporter(
                configured_otlp_endpoint,
                service_name=configured_service_name,
                timeout_seconds=configured_timeout,
            )
        else:
            resolved_trace_exporter = NullTraceExporter()

    resolved_rate_limit_requests = _resolve_rate_limit_requests(rate_limit_requests)
    resolved_rate_limit_window_seconds = _resolve_rate_limit_window_seconds(
        rate_limit_window_seconds
    )
    rate_limiter = (
        _RateLimiter(resolved_rate_limit_requests, resolved_rate_limit_window_seconds)
        if resolved_rate_limit_requests > 0
        else None
    )
    resolved_api_keys = _resolve_api_keys(api_keys)
    api_key_set = set(resolved_api_keys) if resolved_api_keys else None
    resolved_max_concurrent_scoring = _resolve_max_concurrent_scoring(max_concurrent_scoring)
    scoring_semaphore = (
        asyncio.Semaphore(resolved_max_concurrent_scoring)
        if resolved_max_concurrent_scoring > 0
        else None
    )

    resolved_audit_sink: AuditSink
    if audit_sink is not None:
        resolved_audit_sink = audit_sink
    else:
        configured_audit_path = os.getenv(AUDIT_LOG_ENVIRONMENT_VARIABLE)
        if configured_audit_path:
            resolved_audit_sink = JsonlAuditSink(Path(configured_audit_path))
        else:
            resolved_audit_sink = NullAuditSink()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if resolved_attestation_path is not None and resolved_trust_bundle_path is not None:
            from fraud_detection.trust import verify_admission_files

            admission_valid, admission_message = verify_admission_files(
                resolved_attestation_path,
                resolved_trust_bundle_path,
            )
            if not admission_valid:
                raise RuntimeError(f"Deployment admission failed: {admission_message}")

        loaded_model = model
        configured_path = model_path or os.getenv(MODEL_PATH_ENVIRONMENT_VARIABLE)
        if loaded_model is None:
            if configured_path is None:
                raise RuntimeError(
                    f"No model configured. Set {MODEL_PATH_ENVIRONMENT_VARIABLE} "
                    "or pass model_path to create_app()."
                )
            loaded_model = load_model(configured_path)

        resolved_challenger_path = (
            challenger_model_path
            or os.getenv(CHALLENGER_MODEL_PATH_ENVIRONMENT_VARIABLE)
            or resolved_shadow_path
        )
        loaded_challenger = challenger_model or shadow_model
        if loaded_challenger is None and resolved_challenger_path is not None:
            loaded_challenger = load_model(resolved_challenger_path)

        active_router = router
        if active_router is None and loaded_model is not None:
            if routing_policy is not None:
                active_router = ChampionChallengerRouter(
                    champion_model=loaded_model,
                    challenger_model=loaded_challenger,
                    policy=routing_policy,
                )
            else:
                strat_str = routing_strategy or os.getenv(ROUTING_STRATEGY_ENVIRONMENT_VARIABLE)
                if strat_str is not None:
                    parsed_strat = TrafficSplitStrategy(str(strat_str))
                elif (
                    loaded_challenger is not None
                    and challenger_model is None
                    and challenger_model_path is None
                    and (shadow_model is not None or resolved_shadow_path is not None)
                ):
                    parsed_strat = TrafficSplitStrategy.SHADOW
                else:
                    parsed_strat = TrafficSplitStrategy.CHAMPION_ONLY

                c_weight = challenger_weight
                if c_weight is None:
                    raw_w = os.getenv(CHALLENGER_WEIGHT_ENVIRONMENT_VARIABLE)
                    c_weight = float(raw_w) if raw_w is not None else 0.0

                e_key = str(
                    routing_entity_key
                    or os.getenv(ROUTING_ENTITY_KEY_ENVIRONMENT_VARIABLE)
                    or "card_id"
                )

                c_disc = canary_max_discrepancy
                if c_disc is None:
                    raw_d = os.getenv(CANARY_MAX_DISCREPANCY_ENVIRONMENT_VARIABLE)
                    c_disc = float(raw_d) if raw_d is not None else 0.15

                c_div = canary_max_divergence
                if c_div is None:
                    raw_div = os.getenv(CANARY_MAX_DIVERGENCE_ENVIRONMENT_VARIABLE)
                    c_div = float(raw_div) if raw_div is not None else 0.25

                c_auto = canary_auto_rollback
                if c_auto is None:
                    raw_auto = os.getenv(CANARY_AUTO_ROLLBACK_ENVIRONMENT_VARIABLE)
                    c_auto = (
                        raw_auto.lower() in ("true", "1", "yes") if raw_auto is not None else True
                    )

                built_canary_cfg = canary_config or CanaryConfig(
                    max_discrepancy_rate=c_disc,
                    max_probability_divergence=c_div,
                    auto_rollback=c_auto,
                )
                built_policy = RoutingPolicy(
                    strategy=parsed_strat,
                    challenger_weight=c_weight,
                    entity_key=e_key,
                    canary_config=built_canary_cfg,
                    shadow_challenger=(
                        parsed_strat in (TrafficSplitStrategy.SHADOW, TrafficSplitStrategy.CANARY)
                    ),
                )
                active_router = ChampionChallengerRouter(
                    champion_model=loaded_model,
                    challenger_model=loaded_challenger,
                    policy=built_policy,
                )

        resolved_pipeline_graph: DecisionGraph | None = pipeline
        if (
            resolved_pipeline_graph is None
            and resolved_pipeline_enabled
            and loaded_model is not None
        ):
            resolved_pipeline_graph = create_default_fraud_pipeline(
                model=loaded_model,
                rules=resolved_rules,
                rule_precedence=resolved_precedence,
                feature_store=resolved_feature_store,
                velocity_buffer=resolved_velocity_buffer,
                velocity_config=resolved_velocity_config,
                recalibrator=getattr(loaded_model, "recalibrator", None),
                enable_cache=resolved_pipeline_cache_enabled,
                cache_ttl_seconds=resolved_pipeline_cache_ttl,
                cache_max_size=resolved_pipeline_cache_max_size,
                speculative_inference=resolved_pipeline_speculative_enabled,
                enable_circuit_breaker=resolved_pipeline_cb_enabled,
                circuit_failure_threshold=resolved_pipeline_cb_failure_threshold,
                circuit_recovery_timeout_seconds=resolved_pipeline_cb_recovery_timeout,
                entity_graph=entity_graph,
                fraud_ring_detector=fraud_ring_detector,
                geo_tracker=geo_tracker,
                ip_resolver=ip_resolver,
                geo_feature_extractor=geo_feature_extractor,
                device_tracker=device_tracker,
                device_feature_extractor=device_feature_extractor,
                merchant_tracker=merchant_tracker,
                merchant_feature_extractor=merchant_feature_extractor,
            )

        resolved_pipeline_exec = pipeline_executor
        if resolved_pipeline_exec is None and resolved_pipeline_graph is not None:
            resolved_pipeline_exec = DecisionGraphExecutor(
                resolved_pipeline_graph,
                enable_cache=resolved_pipeline_cache_enabled,
                enable_speculative=resolved_pipeline_speculative_enabled,
                enable_circuit_breaker=resolved_pipeline_cb_enabled,
            )
        elif resolved_pipeline_exec is not None and resolved_pipeline_graph is None:
            resolved_pipeline_graph = resolved_pipeline_exec.graph

        application.state.model = loaded_model
        application.state.shadow_model = loaded_challenger
        application.state.challenger_model = loaded_challenger
        application.state.router = active_router
        application.state.circuit_breaker = resolved_cb
        application.state.entity_graph = resolved_entity_graph
        application.state.fraud_ring_detector = resolved_fraud_ring_detector
        application.state.graph_nodes_gauge = graph_nodes_gauge
        application.state.graph_edges_gauge = graph_edges_gauge
        application.state.graph_rings_counter = graph_rings_counter
        application.state.graph_ring_detection_duration = graph_ring_detection_duration
        application.state.geo_tracker = resolved_geo_tracker
        application.state.ip_resolver = resolved_ip_resolver
        application.state.geo_feature_extractor = resolved_geo_feature_extractor
        application.state.geo_impossible_travel_counter = geo_impossible_travel_counter
        application.state.geo_events_counter = geo_events_counter
        application.state.geo_distance_counter = geo_distance_counter
        application.state.device_tracker = resolved_device_tracker
        application.state.device_feature_extractor = resolved_device_feature_extractor
        application.state.device_anomalies_counter = device_anomalies_counter
        application.state.device_evaluations_counter = device_evaluations_counter
        application.state.device_tracked_gauge = device_tracked_gauge
        application.state.merchant_tracker = resolved_merchant_tracker
        application.state.merchant_feature_extractor = resolved_merchant_feature_extractor
        application.state.merchant_anomalies_counter = merchant_anomalies_counter
        application.state.merchant_evaluations_counter = merchant_evaluations_counter
        application.state.merchant_tracked_gauge = merchant_tracked_gauge
        resolved_tenant_registry = tenant_registry or TenantRegistry()
        application.state.tenant_registry = resolved_tenant_registry
        application.state.tenant_evaluations_counter = tenant_evaluations_counter
        application.state.tenant_rule_overrides_counter = tenant_rule_overrides_counter
        resolved_event_bus = event_bus or EventBus()
        application.state.event_bus = resolved_event_bus
        application.state.event_bus_published_counter = event_bus_published_counter
        application.state.webhook_dispatches_counter = webhook_dispatches_counter
        application.state.webhook_dlq_size_gauge = webhook_dlq_size_gauge
        resolved_challenge_manager = challenge_manager or ChallengeManager()
        application.state.challenge_manager = resolved_challenge_manager
        application.state.challenges_issued_counter = challenges_issued_counter
        application.state.challenges_verified_counter = challenges_verified_counter
        application.state.challenges_failed_counter = challenges_failed_counter
        resolved_case_manager = case_manager or CaseManager()
        application.state.case_manager = resolved_case_manager
        application.state.cases_created_counter = cases_created_counter
        application.state.cases_resolved_counter = cases_resolved_counter
        application.state.evidence_packages_counter = evidence_packages_counter
        resolved_chargeback_manager = chargeback_manager or ChargebackManager(
            event_bus=resolved_event_bus
        )
        application.state.chargeback_manager = resolved_chargeback_manager
        application.state.chargebacks_received_counter = chargebacks_received_counter
        application.state.chargebacks_represented_counter = chargebacks_represented_counter
        application.state.chargebacks_won_counter = chargebacks_won_counter
        application.state.chargebacks_lost_counter = chargebacks_lost_counter
        application.state.chargeback_exposure_gauge = chargeback_exposure_gauge
        resolved_ato_engine = ato_engine or AtoEngine(event_bus=resolved_event_bus)
        application.state.ato_engine = resolved_ato_engine
        application.state.ato_login_attempts_counter = ato_login_attempts_counter
        application.state.ato_evaluations_counter = ato_evaluations_counter
        application.state.ato_quarantines_counter = ato_quarantines_counter
        resolved_aml_engine = aml_engine or AmlEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        resolved_sar_manager = sar_manager or SarManager(
            store=resolved_aml_engine.store,
            event_bus=resolved_event_bus,
        )
        application.state.aml_engine = resolved_aml_engine
        application.state.sar_manager = resolved_sar_manager
        application.state.aml_transactions_counter = aml_transactions_counter
        application.state.aml_alerts_counter = aml_alerts_counter
        application.state.aml_sanction_hits_counter = aml_sanction_hits_counter
        application.state.aml_sars_created_counter = aml_sars_created_counter
        application.state.aml_sars_filed_counter = aml_sars_filed_counter
        resolved_sif_engine = sif_engine or SyntheticIdentityEngine(
            case_manager=application.state.case_manager,
            challenge_manager=application.state.challenge_manager,
            event_bus=resolved_event_bus,
        )
        application.state.sif_engine = resolved_sif_engine
        application.state.sif_evaluations_counter = sif_evaluations_counter
        application.state.sif_anomalies_counter = sif_anomalies_counter
        application.state.sif_high_risk_counter = sif_high_risk_counter
        application.state.sif_blocks_counter = sif_blocks_counter
        resolved_mule_engine = mule_engine or MuleDetectionEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.mule_engine = resolved_mule_engine
        application.state.mule_evaluations_counter = mule_evaluations_counter
        application.state.mule_anomalies_counter = mule_anomalies_counter
        application.state.mule_flagged_counter = mule_flagged_counter
        resolved_first_party_engine = first_party_engine or FirstPartyFraudEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.first_party_engine = resolved_first_party_engine
        application.state.first_party_evaluations_counter = first_party_evaluations_counter
        application.state.first_party_anomalies_counter = first_party_anomalies_counter
        application.state.first_party_restricted_counter = first_party_restricted_counter
        resolved_risk_orchestrator = risk_orchestrator or UnifiedRiskOrchestrator(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.risk_orchestrator = resolved_risk_orchestrator
        application.state.orchestrator_evaluations_counter = orchestrator_evaluations_counter
        application.state.orchestrator_patterns_counter = orchestrator_patterns_counter
        application.state.orchestrator_escalations_counter = orchestrator_escalations_counter
        resolved_soar_engine = soar_engine or SoarEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.soar_engine = resolved_soar_engine
        application.state.soar_playbooks_executed_counter = soar_playbooks_executed_counter
        application.state.soar_containments_applied_counter = soar_containments_applied_counter
        application.state.soar_rollbacks_counter = soar_rollbacks_counter
        resolved_wallet_engine = wallet_engine or WalletFraudEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.wallet_engine = resolved_wallet_engine
        application.state.wallet_provisioning_evaluations_counter = (
            wallet_provisioning_evaluations_counter
        )
        application.state.wallet_anomalies_counter = wallet_anomalies_counter
        application.state.wallet_token_suspensions_counter = wallet_token_suspensions_counter
        resolved_card_testing_engine = card_testing_engine or CardTestingDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.card_testing_engine = resolved_card_testing_engine
        application.state.card_testing_evaluations_counter = card_testing_evaluations_counter
        application.state.card_testing_signals_counter = card_testing_signals_counter
        application.state.card_testing_throttles_counter = card_testing_throttles_counter
        resolved_promo_abuse_engine = promo_abuse_engine or PromoAbuseDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.promo_abuse_engine = resolved_promo_abuse_engine
        application.state.promo_abuse_evaluations_counter = promo_abuse_evaluations_counter
        application.state.promo_abuse_signals_counter = promo_abuse_signals_counter
        application.state.promo_abuse_freezes_counter = promo_abuse_freezes_counter
        resolved_bnpl_engine = bnpl_engine or BnplFraudDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.bnpl_engine = resolved_bnpl_engine
        application.state.bnpl_evaluations_counter = bnpl_evaluations_counter
        application.state.bnpl_signals_counter = bnpl_signals_counter
        application.state.bnpl_holds_counter = bnpl_holds_counter
        resolved_gift_card_engine = gift_card_engine or GiftCardFraudDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.gift_card_engine = resolved_gift_card_engine
        application.state.gift_card_evaluations_counter = gift_card_evaluations_counter
        application.state.gift_card_signals_counter = gift_card_signals_counter
        application.state.gift_card_freezes_counter = gift_card_freezes_counter
        resolved_refund_engine = refund_engine or RefundFraudDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.refund_engine = resolved_refund_engine
        application.state.refund_evaluations_counter = refund_evaluations_counter
        application.state.refund_signals_counter = refund_signals_counter
        application.state.refund_holds_counter = refund_holds_counter
        resolved_subscription_engine = subscription_engine or SubscriptionAbuseDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.subscription_engine = resolved_subscription_engine
        application.state.subscription_evaluations_counter = subscription_evaluations_counter
        application.state.subscription_signals_counter = subscription_signals_counter
        application.state.subscription_freezes_counter = subscription_freezes_counter
        resolved_automation_bridge = automation_bridge or CrossEngineAutomationBridge(
            event_bus=resolved_event_bus,
            orchestrator=resolved_risk_orchestrator,
            soar_engine=resolved_soar_engine,
            wallet_engine=resolved_wallet_engine,
            mule_engine=resolved_mule_engine,
            card_testing_engine=resolved_card_testing_engine,
            promo_abuse_engine=resolved_promo_abuse_engine,
            bnpl_engine=resolved_bnpl_engine,
            gift_card_engine=resolved_gift_card_engine,
            refund_engine=resolved_refund_engine,
        )
        resolved_automation_bridge.attach()
        application.state.automation_bridge = resolved_automation_bridge
        application.state.automation_bridge_dispatches_counter = (
            automation_bridge_dispatches_counter
        )
        application.state.automation_bridge_tokens_suspended_counter = (
            automation_bridge_tokens_suspended_counter
        )
        application.state.automation_bridge_soar_triggers_counter = (
            automation_bridge_soar_triggers_counter
        )
        application.state.automation_bridge_app_scam_correlations_counter = (
            automation_bridge_app_scam_correlations_counter
        )
        application.state.automation_bridge_card_testing_correlations_counter = (
            automation_bridge_card_testing_correlations_counter
        )
        application.state.automation_bridge_promo_abuse_correlations_counter = (
            automation_bridge_promo_abuse_correlations_counter
        )
        application.state.automation_bridge_bnpl_correlations_counter = (
            automation_bridge_bnpl_correlations_counter
        )
        application.state.automation_bridge_gift_card_correlations_counter = (
            automation_bridge_gift_card_correlations_counter
        )
        application.state.automation_bridge_refund_correlations_counter = (
            automation_bridge_refund_correlations_counter
        )
        resolved_app_scam_engine = app_scam_engine or AppScamDefenseEngine(
            case_manager=application.state.case_manager,
            event_bus=resolved_event_bus,
        )
        application.state.app_scam_engine = resolved_app_scam_engine
        application.state.app_scam_evaluations_counter = app_scam_evaluations_counter
        application.state.app_scam_signals_counter = app_scam_signals_counter
        application.state.app_scam_holds_counter = app_scam_holds_counter
        application.state.audit_sink = resolved_audit_sink
        application.state.explanation_provider = explanation_provider
        application.state.fallback_mode = resolved_fallback_mode
        application.state.fallback_score = resolved_fallback_score
        application.state.fallback_amount_threshold = resolved_fallback_amount
        application.state.degraded_mode = resolved_degraded_mode
        application.state.enable_chaos_header = resolved_enable_chaos_header
        application.state.fallback_counter = fallback_counter
        application.state.shadow_evaluations_counter = shadow_evaluations_counter
        application.state.shadow_discrepancies_counter = shadow_discrepancies_counter
        application.state.circuit_breaker_tripped_counter = circuit_breaker_tripped_counter
        application.state.circuit_breaker_gauge = circuit_breaker_gauge
        application.state.trace_exporter = resolved_trace_exporter
        application.state.rules = resolved_rules
        application.state.rule_precedence = resolved_precedence
        application.state.rules_counter = rules_counter
        application.state.velocity_config = resolved_velocity_config
        application.state.velocity_buffer = resolved_velocity_buffer
        application.state.velocity_enrichments_counter = velocity_enrichments_counter
        application.state.velocity_entities_gauge = velocity_entities_gauge
        application.state.routing_predictions_counter = routing_predictions_counter
        application.state.shadow_discrepancy_total_counter = shadow_discrepancy_total_counter
        application.state.canary_status_gauge = canary_status_gauge
        application.state.feature_store = resolved_feature_store
        application.state.feature_lookups_counter = feature_lookups_counter
        application.state.pipeline_enabled = resolved_pipeline_enabled
        application.state.pipeline_graph = resolved_pipeline_graph
        application.state.pipeline_executor = resolved_pipeline_exec
        application.state.pipeline_stage_duration_histogram = pipeline_stage_duration_histogram
        application.state.pipeline_executions_counter = pipeline_executions_counter
        application.state.pipeline_cache_hits_counter = pipeline_cache_hits_counter
        application.state.pipeline_cache_misses_counter = pipeline_cache_misses_counter
        application.state.pipeline_speculative_executions_counter = (
            pipeline_speculative_executions_counter
        )
        application.state.pipeline_speculative_hits_counter = pipeline_speculative_hits_counter
        application.state.pipeline_replay_evaluations_counter = pipeline_replay_evaluations_counter
        application.state.pipeline_replay_discrepancies_counter = (
            pipeline_replay_discrepancies_counter
        )
        application.state.pipeline_circuit_breaker_enabled = resolved_pipeline_cb_enabled
        application.state.pipeline_circuit_failure_threshold = (
            resolved_pipeline_cb_failure_threshold
        )
        application.state.pipeline_circuit_recovery_timeout = resolved_pipeline_cb_recovery_timeout
        application.state.pipeline_circuit_short_circuits_counter = (
            pipeline_circuit_short_circuits_counter
        )
        application.state.pipeline_circuit_state_gauge = pipeline_circuit_state_gauge
        application.state.pipeline_chaos_simulations_counter = pipeline_chaos_simulations_counter
        active_label_store = label_store if label_store is not None else LabelIngestionStore()
        active_retraining_policy = (
            retraining_policy if retraining_policy is not None else RetrainingTriggerPolicy()
        )
        active_feedback_analyzer = (
            feedback_surveillance_analyzer
            if feedback_surveillance_analyzer is not None
            else FeedbackSurveillanceAnalyzer(default_policy=active_retraining_policy)
        )
        application.state.label_store = active_label_store
        application.state.retraining_policy = active_retraining_policy
        application.state.feedback_surveillance_analyzer = active_feedback_analyzer
        application.state.delayed_labels_counter = delayed_labels_counter
        application.state.realized_auprc_gauge = realized_auprc_gauge
        application.state.realized_precision_gauge = realized_precision_gauge
        application.state.realized_recall_gauge = realized_recall_gauge
        application.state.retraining_triggers_counter = retraining_triggers_counter
        application.state.model_path = configured_path
        if not getattr(application.state, "audit_log_path", None):
            application.state.audit_log_path = (
                str(getattr(resolved_audit_sink, "path", None))
                if getattr(resolved_audit_sink, "path", None) is not None
                else os.getenv(AUDIT_LOG_ENVIRONMENT_VARIABLE)
            )
        application.state.retraining_runs_counter = retraining_runs_counter
        application.state.challenger_verification_gauge = challenger_verification_gauge
        application.state.model_promotions_counter = model_promotions_counter
        shadow_tasks: set[asyncio.Task[None]] = set()
        application.state.shadow_tasks = shadow_tasks
        yield
        resolved_event_bus.close()
        await _drain_shadow_tasks(shadow_tasks, SHADOW_SHUTDOWN_TIMEOUT_SECONDS)
        resolved_audit_sink.close()

    application = FastAPI(
        title="Credit Card Fraud Detection API",
        summary="Low-latency scoring with a validation-tuned fraud threshold.",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    @application.middleware("http")
    async def api_key_middleware(
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        is_operational = request.url.path in OPERATIONAL_PATHS or request.url.path.startswith(
            (
                "/v1/device/profile/",
                "/v1/geo/velocity/",
                "/v1/merchant/profile/",
                "/v1/tenants/",
                "/v1/webhooks/",
                "/v1/challenges/",
                "/v1/cases/",
                "/v1/chargebacks/",
            )
        )
        if (
            api_key_set is not None
            and not is_operational
            and not _api_key_is_valid(request.headers.get("X-API-Key"), api_key_set)
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )
        return await call_next(request)

    @application.middleware("http")
    async def rate_limit_middleware(
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        # Registered after the API-key middleware, so it runs outside it: unauthenticated
        # traffic has to consume the client budget, otherwise key guessing is unmetered.
        is_operational = request.url.path in OPERATIONAL_PATHS or request.url.path.startswith(
            (
                "/v1/device/profile/",
                "/v1/geo/velocity/",
                "/v1/merchant/profile/",
                "/v1/tenants/",
                "/v1/webhooks/",
                "/v1/challenges/",
                "/v1/cases/",
                "/v1/chargebacks/",
            )
        )
        if rate_limiter is None or is_operational:
            return await call_next(request)
        client_ip = request.client.host if request.client else "unknown"
        decision = rate_limiter.check(client_ip)
        if not decision.allowed:
            scoring_rejected_counter.labels(reason="rate_limited").inc()
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={
                    "Retry-After": str(decision.retry_after_seconds),
                    "X-RateLimit-Limit": str(rate_limiter.max_requests),
                    "X-RateLimit-Remaining": "0",
                },
            )
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(rate_limiter.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        return response

    @application.middleware("http")
    async def request_context(
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        incoming_trace_context = parse_traceparent(request.headers.get("traceparent"))
        server_trace_context = (
            incoming_trace_context.child()
            if incoming_trace_context is not None
            else TraceContext.new()
        )
        request.state.trace_context = server_trace_context
        supplied_request_id = request.headers.get(REQUEST_ID_HEADER)
        request_id = (
            supplied_request_id
            if supplied_request_id is not None
            and _REQUEST_ID_PATTERN.fullmatch(supplied_request_id)
            else uuid4().hex
        )
        request.state.request_id = request_id
        started_at = perf_counter()
        started_at_unix_nano = time.time_ns()

        def export_trace(status_code: int, *, error_type: str | None = None) -> None:
            attributes: dict[str, str | int | float | bool] = {
                "http.request.method": request.method,
                "http.route": request.url.path,
                "http.response.status_code": status_code,
                "fraud.request_id": request_id,
            }
            loaded_model = getattr(request.app.state, "model", None)
            if loaded_model is not None:
                attributes["fraud.model_version"] = str(
                    loaded_model.metadata.get("dataset_fingerprint", "")
                )[:12]
            if error_type is not None:
                attributes["error.type"] = error_type
            span = TraceSpan(
                name=f"HTTP {request.url.path}",
                context=server_trace_context,
                parent_span_id=(
                    incoming_trace_context.span_id if incoming_trace_context is not None else None
                ),
                start_time_unix_nano=started_at_unix_nano,
                end_time_unix_nano=time.time_ns(),
                attributes=attributes,
                status_code=status_code,
            )
            try:
                resolved_trace_exporter.export(span)
            except Exception:
                logger.exception("Failed to export request trace.")

        def stamp_response(response: Response, duration_ms: float) -> Response:
            response.headers[REQUEST_ID_HEADER] = request_id
            response.headers[PROCESS_TIME_HEADER] = f"{duration_ms:.3f}"
            response.headers["traceparent"] = server_trace_context.traceparent
            return response

        try:
            response: Response | None = await _request_body_error(request)
            if response is None:
                response = await call_next(request)
        except Exception as exc:
            duration_ms = (perf_counter() - started_at) * 1_000
            request_counter.labels(
                method=request.method,
                path=_metric_path(request),
                status_code="500",
            ).inc()
            request_duration.labels(method=request.method, path=_metric_path(request)).observe(
                duration_ms / 1_000
            )
            logger.exception(
                "request_failed method=%s path=%s duration_ms=%.3f request_id=%s",
                request.method,
                request.url.path,
                duration_ms,
                request_id,
            )
            export_trace(500, error_type=type(exc).__name__)
            # Answer here rather than re-raising: the sanitized body must still carry the
            # correlation headers, which an outer error handler would not be able to add.
            return stamp_response(
                JSONResponse(status_code=500, content={"detail": "Internal server error."}),
                duration_ms,
            )

        duration_ms = (perf_counter() - started_at) * 1_000
        request_counter.labels(
            method=request.method,
            path=_metric_path(request),
            status_code=str(response.status_code),
        ).inc()
        request_duration.labels(method=request.method, path=_metric_path(request)).observe(
            duration_ms / 1_000
        )
        stamp_response(response, duration_ms)
        export_trace(response.status_code)
        logger.info(
            "request_completed method=%s path=%s status_code=%d duration_ms=%.3f request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response

    @application.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        _request: Request,
        exception: RequestValidationError,
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "type": error["type"],
                "loc": error["loc"],
                "msg": error["msg"],
            }
            for error in exception.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": sanitized_errors})

    @application.exception_handler(ModelArtifactError)
    async def model_artifact_error_handler(
        _request: Request,
        exception: ModelArtifactError,
    ) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exception)})

    @application.get(
        "/health",
        response_model=HealthResponse,
        response_model_exclude_none=True,
        responses={503: {"description": "No model is loaded."}},
        tags=["operations"],
    )
    async def health(request: Request, response: Response) -> HealthResponse | JSONResponse:
        loaded = getattr(request.app.state, "model", None)
        if loaded is None:
            # Same answer as /ready: an unloaded model is a service problem to report,
            # not an internal error for the probe to trip over.
            response.status_code = 503
            return JSONResponse(status_code=503, content={"detail": "Model not loaded."})
        status = _operational_status(request)
        return HealthResponse(
            status="degraded" if status.degraded_mode else "ready",
            service_version=__version__,
            model_created_at=str(loaded.metadata["created_at"]),
            feature_count=len(loaded.feature_names),
            threshold=loaded.threshold,
            **status.response_fields(),
        )

    @application.get(
        "/live",
        response_model=LivenessResponse,
        response_model_exclude_none=True,
        tags=["operations"],
    )
    async def live() -> LivenessResponse:
        return LivenessResponse(status="alive", service_version=__version__)

    @application.get(
        "/ready",
        response_model=ReadinessResponse,
        response_model_exclude_none=True,
        responses={
            200: {"description": "Service can accept scoring traffic."},
            503: {"description": "Service cannot accept scoring traffic."},
        },
        tags=["operations"],
    )
    async def ready(request: Request, response: Response) -> ReadinessResponse:
        loaded = getattr(request.app.state, "model", None)
        if loaded is None:
            response.status_code = 503
            return ReadinessResponse(
                status="not_ready",
                service_version=__version__,
                detail="Model not loaded.",
            )
        status = _operational_status(request)
        cannot_serve = (
            status.circuit_breaker is not None
            and status.circuit_breaker["state"] == "open"
            and status.fallback_mode == "raise"
        )
        if cannot_serve:
            response.status_code = 503
        return ReadinessResponse(
            status="not_ready" if cannot_serve else "ready",
            service_version=__version__,
            detail="Circuit breaker is open and fallback mode is raise." if cannot_serve else None,
            model_created_at=str(loaded.metadata["created_at"]),
            feature_count=len(loaded.feature_names),
            threshold=loaded.threshold,
            **status.response_fields(),
        )

    def _primary_results(
        loaded: FraudModel,
        frame: pd.DataFrame,
        probabilities: np.ndarray,
        *,
        raw_probabilities: np.ndarray | None = None,
        applied_threshold: float,
        eff_review: float,
        eff_deny: float,
        explain: bool,
        explain_llm: bool,
        rules: RuleSet | None = None,
        rule_precedence: RulePrecedence = RulePrecedence.RULES_OVERRIDE_MODEL,
    ) -> list[PredictionResult]:
        """Classify primary probabilities using tiered thresholds and build
        per-transaction results.
        """
        for prob in probabilities:
            score_histogram.observe(float(prob))

        final_decisions, matched_rule_ids, _ = loaded.predict_decisions_with_details(
            frame,
            probabilities=probabilities,
            review_threshold=eff_review,
            deny_threshold=eff_deny,
            rules=rules,
            rule_precedence=rule_precedence,
        )

        decision_actions = [str(act) for act in final_decisions]
        is_fraud_flags: list[bool] = [act == DecisionAction.DENY.value for act in decision_actions]

        local_explanations = loaded.explain_local(frame) if explain or explain_llm else None
        natural_language = (
            loaded.explain_local_natural_language(
                frame,
                probabilities,
                threshold=applied_threshold,
                contributions=local_explanations,
                decisions=decision_actions,
                provider=explanation_provider,
            )
            if explain_llm
            else None
        )
        results: list[PredictionResult] = []
        for index, (prob, is_fraud, action, matched_id) in enumerate(
            zip(probabilities, is_fraud_flags, decision_actions, matched_rule_ids, strict=True)
        ):
            results.append(
                PredictionResult(
                    fraud_probability=float(prob),
                    is_fraud=is_fraud,
                    decision=action,
                    matched_rule=matched_id,
                    rule_action=action if matched_id is not None else None,
                    contributions=(
                        local_explanations[index]
                        if explain and local_explanations is not None
                        else None
                    ),
                    explanation=(natural_language[index] if natural_language else None),
                    raw_probability=(
                        float(raw_probabilities[index]) if raw_probabilities is not None else None
                    ),
                )
            )
        fraud_sum = sum(1 for f in is_fraud_flags if f)
        prediction_counter.labels(is_fraud="true").inc(fraud_sum)
        prediction_counter.labels(is_fraud="false").inc(len(is_fraud_flags) - fraud_sum)
        for action in (
            DecisionAction.ALLOW.value,
            DecisionAction.CHALLENGE.value,
            DecisionAction.DENY.value,
        ):
            act_count = sum(1 for a in decision_actions if a == action)
            if act_count > 0:
                decision_counter.labels(action=action).inc(act_count)
        for matched_id, act in zip(matched_rule_ids, decision_actions, strict=True):
            if matched_id is not None:
                rules_counter.labels(rule_id=matched_id, action=act).inc()
        recal = getattr(loaded, "recalibrator", None)
        if isinstance(recal, BaseRecalibrator):
            recalibrated_predictions_counter.labels(method=recal.method.value).inc(len(results))
        return results

    def _require_probabilities(probabilities: Any, expected_rows: int) -> np.ndarray:
        """Return the model's probabilities, rejecting a response that cannot answer the batch.

        Raises:
            RuntimeError: The model returned no probabilities, or one row per requested
                transaction was not returned. Both are model failures, so they must reach
                the circuit breaker and the fallback policy rather than fail late.
        """
        if probabilities is None:
            raise RuntimeError("Primary model returned no probabilities.")
        if len(probabilities) != expected_rows:
            raise RuntimeError(
                f"Primary model returned probabilities for {len(probabilities)} "
                f"of {expected_rows} transactions."
            )
        return cast("np.ndarray", probabilities)

    def score_frame(
        loaded: FraudModel,
        frame: pd.DataFrame,
        *,
        explain: bool,
        explain_llm: bool,
        threshold: float | None,
        review_threshold: float | None = None,
        deny_threshold: float | None = None,
        fallback_mode: str = "raise",
        fallback_score: float = 0.5,
        fallback_amount_threshold: float = 1000.0,
        force_degraded: bool = False,
        circuit_breaker: CircuitBreaker | None = None,
        rules: RuleSet | None = None,
        rule_precedence: RulePrecedence = RulePrecedence.RULES_OVERRIDE_MODEL,
    ) -> tuple[float, list[PredictionResult], bool, str | None, float, float]:
        """Score transactions with runtime guardrails and resilient degraded-state fallback."""
        # Reject a request whose feature schema does not match the artifact before any
        # guardrail state changes: a malformed request is a client error, never a model
        # failure, so it must not record a circuit-breaker failure or be answered with a
        # fabricated fallback score.
        loaded.validate_features(frame)
        raw_th = getattr(loaded, "threshold", 0.5) if threshold is None else threshold
        applied_threshold = float(raw_th) if isinstance(raw_th, (int, float)) else 0.5

        tiered = getattr(loaded, "tiered_thresholds", None)
        if review_threshold is not None and deny_threshold is not None:
            eff_review = float(review_threshold)
            eff_deny = float(deny_threshold)
        elif isinstance(tiered, TieredThresholds):
            eff_review = float(tiered.review_threshold)
            eff_deny = float(tiered.deny_threshold)
        else:
            eff_review = applied_threshold
            eff_deny = applied_threshold

        fallback_applied = False
        fallback_reason: str | None = None
        results: list[PredictionResult] = []

        if force_degraded and fallback_mode != "raise":
            fallback_applied = True
            fallback_reason = "degraded_mode_active"
        elif circuit_breaker is not None and not circuit_breaker.allow_request():
            if fallback_mode == "raise":
                raise RuntimeError("Circuit breaker is OPEN: primary model scoring is suspended.")
            fallback_applied = True
            fallback_reason = "circuit_breaker_open"
        else:
            t0 = perf_counter()
            try:
                recal = getattr(loaded, "recalibrator", None)
                if isinstance(recal, BaseRecalibrator):
                    raw_probabilities = _require_probabilities(
                        loaded.predict_probabilities(frame, raw=True), len(frame)
                    )
                    probabilities = _require_probabilities(
                        recal.transform(raw_probabilities), len(frame)
                    )
                else:
                    raw_probabilities = None
                    probabilities = _require_probabilities(
                        loaded.predict_probabilities(frame), len(frame)
                    )
                elapsed_ms = (perf_counter() - t0) * 1000.0
                if circuit_breaker is not None:
                    if (
                        circuit_breaker.latency_budget_ms is not None
                        and elapsed_ms > circuit_breaker.latency_budget_ms
                    ):
                        circuit_breaker.record_failure(reason="latency_budget_exceeded")
                    else:
                        circuit_breaker.record_success()
                results = _primary_results(
                    loaded,
                    frame,
                    probabilities,
                    raw_probabilities=raw_probabilities,
                    applied_threshold=applied_threshold,
                    eff_review=eff_review,
                    eff_deny=eff_deny,
                    explain=explain,
                    explain_llm=explain_llm,
                    rules=rules,
                    rule_precedence=rule_precedence,
                )
            except Exception as exc:
                if circuit_breaker is not None:
                    circuit_breaker.record_failure(reason=f"model_exception: {type(exc).__name__}")
                if fallback_mode == "raise":
                    raise
                logger.warning(
                    "Primary model scoring failed; activating fallback guardrail (%s): %s",
                    fallback_mode,
                    exc,
                )
                fallback_applied = True
                fallback_reason = f"model_exception: {type(exc).__name__}"

        if not fallback_applied:
            return applied_threshold, results, False, None, eff_review, eff_deny

        if fallback_mode == "constant":
            prob_const = float(fallback_score)
            if prob_const < eff_review:
                act_const = DecisionAction.ALLOW.value
                flag_const = False
            elif prob_const >= eff_deny:
                act_const = DecisionAction.DENY.value
                flag_const = True
            else:
                act_const = DecisionAction.CHALLENGE.value
                flag_const = False
            results = [
                PredictionResult(
                    fraud_probability=prob_const,
                    is_fraud=flag_const,
                    decision=act_const,
                    contributions=None,
                    explanation="Fallback policy (constant) applied.",
                )
                for _ in range(len(frame))
            ]
        else:
            amounts = frame["Amount"] if "Amount" in frame.columns else [0.0] * len(frame)
            for amount in amounts:
                amt_val = float(amount)
                is_high = amt_val >= fallback_amount_threshold
                prob = 1.0 if is_high else 0.0
                if prob < eff_review:
                    act_rule = DecisionAction.ALLOW.value
                    flag_rule = False
                elif prob >= eff_deny:
                    act_rule = DecisionAction.DENY.value
                    flag_rule = True
                else:
                    act_rule = DecisionAction.CHALLENGE.value
                    flag_rule = False
                rule_exp = (
                    f"Fallback rule applied: Amount ({amt_val:.2f}) "
                    f"{'>=' if is_high else '<'} {fallback_amount_threshold:.2f}."
                )
                results.append(
                    PredictionResult(
                        fraud_probability=prob,
                        is_fraud=flag_rule,
                        decision=act_rule,
                        contributions=None,
                        explanation=rule_exp,
                    )
                )
        fraud_count = sum(1 for r in results if r.is_fraud)
        prediction_counter.labels(is_fraud="true").inc(fraud_count)
        prediction_counter.labels(is_fraud="false").inc(len(results) - fraud_count)
        for action in (
            DecisionAction.ALLOW.value,
            DecisionAction.CHALLENGE.value,
            DecisionAction.DENY.value,
        ):
            act_count = sum(1 for r in results if r.decision == action)
            if act_count > 0:
                decision_counter.labels(action=action).inc(act_count)
        fallback_counter.labels(mode=fallback_mode, reason=fallback_reason or "unknown").inc(
            len(results)
        )
        return applied_threshold, results, True, fallback_reason, eff_review, eff_deny

    async def _score_with_guardrails(
        request: Request,
        loaded: FraudModel,
        frame: pd.DataFrame,
        *,
        features: list[dict[str, float]],
        explain: bool,
        explain_llm: bool,
        threshold: float | None,
        review_threshold: float | None = None,
        deny_threshold: float | None = None,
        include_shadow: bool = False,
        enriched_features: list[str] | None = None,
        feature_views_applied: list[str] | None = None,
    ) -> tuple[
        float,
        list[PredictionResult],
        bool,
        str | None,
        float,
        float,
        str,
        str,
        list[dict[str, Any]] | None,
    ]:
        """Run the shared scoring pipeline: cap, inference, audit emit, and shadow scheduling.

        Raises:
            _ScoringOverloadedError: The scoring concurrency cap is already saturated.
        """
        force_degraded = bool(getattr(request.app.state, "degraded_mode", False)) or (
            bool(getattr(request.app.state, "enable_chaos_header", False))
            and request.headers.get("X-Simulate-Degraded", "").lower() == "true"
        )
        fb_mode = str(getattr(request.app.state, "fallback_mode", "raise"))
        fb_score = float(getattr(request.app.state, "fallback_score", 0.5))
        fb_amount = float(getattr(request.app.state, "fallback_amount_threshold", 1000.0))
        cb: CircuitBreaker | None = getattr(request.app.state, "circuit_breaker", None)
        active_rules: RuleSet | None = getattr(request.app.state, "rules", None)
        active_rule_precedence: RulePrecedence = getattr(
            request.app.state, "rule_precedence", RulePrecedence.RULES_OVERRIDE_MODEL
        )

        if scoring_semaphore is not None:
            if scoring_semaphore.locked():
                scoring_rejected_counter.labels(reason="concurrency_cap").inc()
                raise _ScoringOverloadedError
            await scoring_semaphore.acquire()

        router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
        model_to_use = loaded
        model_role = "champion"
        routed_version = _model_version(loaded)
        decisions = []
        is_mixed = False
        champ_indices: list[int] = []
        chall_indices: list[int] = []

        if router is not None and router.challenger_model is not None:
            decisions = router.route_batch(features)
            r_counter: Counter | None = getattr(
                request.app.state, "routing_predictions_counter", None
            )
            for d in decisions:
                router.metrics.record_route(d.role)
                if r_counter is not None:
                    r_counter.labels(route=d.role.value, model_version=d.model_version).inc()

            chall_count = sum(1 for d in decisions if d.role == ModelRole.CHALLENGER)
            if chall_count == len(decisions):
                model_to_use = router.challenger_model
                model_role = "challenger"
                routed_version = router.challenger_version or "challenger"
            elif chall_count == 0:
                model_to_use = router.champion_model
                model_role = "champion"
                routed_version = router.champion_version
            else:
                is_mixed = True
                model_role = "mixed"
                routed_version = f"{router.champion_version}+{router.challenger_version}"
                champ_indices = [i for i, d in enumerate(decisions) if d.role == ModelRole.CHAMPION]
                chall_indices = [
                    i for i, d in enumerate(decisions) if d.role == ModelRole.CHALLENGER
                ]

        try:
            if not is_mixed:
                (
                    applied_threshold,
                    results,
                    fallback_applied,
                    fallback_reason,
                    eff_review,
                    eff_deny,
                ) = await run_in_threadpool(
                    score_frame,
                    model_to_use,
                    frame,
                    explain=explain,
                    explain_llm=explain_llm,
                    threshold=threshold,
                    review_threshold=review_threshold,
                    deny_threshold=deny_threshold,
                    fallback_mode=fb_mode,
                    fallback_score=fb_score,
                    fallback_amount_threshold=fb_amount,
                    force_degraded=force_degraded,
                    circuit_breaker=cb,
                    rules=active_rules,
                    rule_precedence=active_rule_precedence,
                )
            else:
                champ_res: list[PredictionResult] = []
                chall_res: list[PredictionResult] = []
                applied_threshold = loaded.threshold
                eff_review = 0.0
                eff_deny = 1.0
                fallback_applied = False
                fallback_reason = None
                if champ_indices and router is not None:
                    (
                        applied_threshold,
                        champ_res,
                        fallback_applied,
                        fallback_reason,
                        eff_review,
                        eff_deny,
                    ) = await run_in_threadpool(
                        score_frame,
                        router.champion_model,
                        frame.iloc[champ_indices],
                        explain=explain,
                        explain_llm=explain_llm,
                        threshold=threshold,
                        review_threshold=review_threshold,
                        deny_threshold=deny_threshold,
                        fallback_mode=fb_mode,
                        fallback_score=fb_score,
                        fallback_amount_threshold=fb_amount,
                        force_degraded=force_degraded,
                        circuit_breaker=cb,
                        rules=active_rules,
                        rule_precedence=active_rule_precedence,
                    )
                if chall_indices and router is not None and router.challenger_model is not None:
                    (
                        _,
                        chall_res,
                        _,
                        _,
                        _,
                        _,
                    ) = await run_in_threadpool(
                        score_frame,
                        router.challenger_model,
                        frame.iloc[chall_indices],
                        explain=explain,
                        explain_llm=explain_llm,
                        threshold=threshold,
                        review_threshold=review_threshold,
                        deny_threshold=deny_threshold,
                        fallback_mode=fb_mode,
                        fallback_score=fb_score,
                        fallback_amount_threshold=fb_amount,
                        force_degraded=force_degraded,
                        circuit_breaker=cb,
                        rules=active_rules,
                        rule_precedence=active_rule_precedence,
                    )
                merged_results: list[PredictionResult] = [None] * len(decisions)  # type: ignore[list-item]
                for idx, res in zip(champ_indices, champ_res, strict=True):
                    merged_results[idx] = res
                for idx, res in zip(chall_indices, chall_res, strict=True):
                    merged_results[idx] = res
                results = merged_results
        finally:
            if scoring_semaphore is not None:
                scoring_semaphore.release()

        sh_model: FraudModel | None = getattr(request.app.state, "shadow_model", None)
        shadow_results_sync: list[dict[str, Any]] | None = None
        if include_shadow and sh_model is not None:
            try:
                sh_probs = await run_in_threadpool(sh_model.predict_probabilities, frame)
                sh_decs = sh_probs >= sh_model.threshold
                shadow_results_sync = [
                    {
                        "shadow_probability": float(sp),
                        "shadow_decision": bool(sd),
                        "shadow_model_version": _model_version(sh_model),
                    }
                    for sp, sd in zip(sh_probs, sh_decs, strict=True)
                ]
            except Exception:
                logger.exception("Synchronous shadow scoring evaluation failed.")
                shadow_results_sync = None

        sink: AuditSink = getattr(request.app.state, "audit_sink", resolved_audit_sink)
        try:
            audit_event = build_scoring_audit_event(
                model_version=str(loaded.metadata.get("dataset_fingerprint", ""))[:12],
                dataset_fingerprint=str(loaded.metadata.get("dataset_fingerprint", "")),
                threshold=applied_threshold,
                review_threshold=eff_review,
                deny_threshold=eff_deny,
                features=features,
                fallback_applied=fallback_applied,
                fallback_reason=fallback_reason,
                predictions=[
                    {
                        "fraud_probability": r.fraud_probability,
                        "raw_probability": r.raw_probability,
                        "is_fraud": r.is_fraud,
                        "decision": r.decision,
                        "matched_rule": r.matched_rule,
                        "rule_action": r.rule_action,
                        "contributions": r.contributions,
                        "explanation": r.explanation,
                    }
                    for r in results
                ],
                request_id=getattr(request.state, "request_id", None),
                model_role=model_role,
                routed_model_version=routed_version,
                shadow_predictions=shadow_results_sync,
                enriched_features=enriched_features,
                feature_views_applied=feature_views_applied,
            )
            await run_in_threadpool(sink.emit, audit_event)
        except Exception:
            logger.exception("Failed to emit scoring audit event.")

        # Asynchronous non-blocking shadow evaluation
        should_shadow_async = sh_model is not None and model_role == "champion" and not is_mixed
        if should_shadow_async and sh_model is not None:
            shadow_tasks: set[asyncio.Task[None]] = request.app.state.shadow_tasks
            shadow_task = asyncio.ensure_future(
                run_in_threadpool(
                    _evaluate_shadow_traffic,
                    shadow_model=sh_model,
                    frame=frame,
                    primary_results=results,
                    audit_sink=sink,
                    request_id=getattr(request.state, "request_id", None),
                    shadow_evaluations_counter=getattr(
                        request.app.state, "shadow_evaluations_counter", None
                    ),
                    shadow_discrepancies_counter=getattr(
                        request.app.state, "shadow_discrepancies_counter", None
                    ),
                    primary_model_version=routed_version,
                    router=router,
                    shadow_discrepancy_total_counter=getattr(
                        request.app.state, "shadow_discrepancy_total_counter", None
                    ),
                    canary_status_gauge=getattr(request.app.state, "canary_status_gauge", None),
                )
            )
            shadow_tasks.add(shadow_task)
            shadow_task.add_done_callback(shadow_tasks.discard)

        return (
            applied_threshold,
            results,
            fallback_applied,
            fallback_reason,
            eff_review,
            eff_deny,
            model_role,
            routed_version,
            shadow_results_sync,
        )

    def _enrich_records_with_feature_store(
        request: Request,
        records: list[dict[str, float]],
        expected_cols: set[str],
    ) -> tuple[list[dict[str, float]], list[str], list[str]]:
        store: FeatureStoreProtocol | None = getattr(request.app.state, "feature_store", None)
        if store is None:
            return records, [], []

        counter: Counter | None = getattr(request.app.state, "feature_lookups_counter", None)
        applied_views: list[str] = []
        enriched_features: list[str] = []
        header_entity = request.headers.get("X-Entity-ID")

        enriched_records: list[dict[str, float]] = []
        for rec in records:
            tx = dict(rec)
            for vn in store.list_views():
                view = store.get_view(vn)
                if view is None:
                    continue
                eid = tx.get(view.entity_key)
                if eid is None and header_entity:
                    eid = header_entity  # type: ignore[assignment]
                if eid is not None:
                    obs_t = tx.get("Time")
                    as_of = float(obs_t) if obs_t is not None else None
                    str_eid = (
                        str(int(eid))
                        if isinstance(eid, (int, float)) and float(eid).is_integer()
                        else str(eid)
                    )
                    res = store.lookup_online(
                        entity_key=view.entity_key,
                        entity_id=str_eid,
                        view_name=view.name,
                        as_of_time=as_of,
                    )
                    if not res.found and str_eid != str(eid):
                        alt_res = store.lookup_online(
                            entity_key=view.entity_key,
                            entity_id=str(eid),
                            view_name=view.name,
                            as_of_time=as_of,
                        )
                        if alt_res.found:
                            res = alt_res
                    if counter is not None:
                        counter.labels(
                            entity_key=view.entity_key,
                            status="hit" if res.found else "miss",
                        ).inc()
                    if res.found:
                        if view.name not in applied_views:
                            applied_views.append(view.name)
                        for fname, fval in res.values.items():
                            if fname in expected_cols or fname in tx:
                                tx[fname] = float(fval)
                                if fname not in enriched_features:
                                    enriched_features.append(fname)
            enriched_records.append(tx)

        pruned_records: list[dict[str, float]] = [
            {k: float(v) for k, v in rec_item.items() if k in expected_cols}
            for rec_item in enriched_records
        ]

        return pruned_records, enriched_features, applied_views

    @application.post(
        "/v1/predict",
        response_model=PredictionResponse,
        responses={503: {"description": "Scoring concurrency cap reached."}},
        tags=["predictions"],
    )
    async def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse | JSONResponse:
        loaded = _model_from_request(request)
        tenant_registry: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        active_tenant: TenantContext | None = None
        if tenant_registry is not None:
            header_tenant = request.headers.get("X-Tenant-ID") or "default"
            try:
                active_tenant = tenant_registry.get(header_tenant)
            except TenantNotFoundError:
                return JSONResponse(
                    status_code=404,
                    content={"detail": f"Tenant '{header_tenant}' not found in registry"},
                )
            if not active_tenant.is_active:
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": (
                            f"Tenant '{active_tenant.tenant_id}' is "
                            f"{active_tenant.status.value} and cannot process requests"
                        )
                    },
                )
        vel_buf: VelocityWindowBuffer | None = getattr(request.app.state, "velocity_buffer", None)
        vel_cfg: VelocityConfig | None = getattr(request.app.state, "velocity_config", None)
        vel_counter: Counter | None = getattr(
            request.app.state, "velocity_enrichments_counter", None
        )
        vel_gauge: Gauge | None = getattr(request.app.state, "velocity_entities_gauge", None)

        if vel_buf is not None and vel_cfg is not None:
            enriched_records: list[dict[str, float]] = []
            expected_cols = set(loaded.feature_names)
            for tx in payload.transactions:
                header_entity = request.headers.get("X-Entity-ID")
                tx_copy = dict(tx)
                if header_entity and vel_cfg.entity_key not in tx_copy:
                    tx_copy[vel_cfg.entity_key] = header_entity  # type: ignore[assignment]
                enriched = enrich_record_velocity(tx_copy, vel_buf, vel_cfg, update=True)
                frame_row: dict[str, float] = {}
                for k, v in enriched.items():
                    if k in expected_cols or (k in tx and k != vel_cfg.entity_key):
                        frame_row[k] = float(v)
                enriched_records.append(frame_row)
            frame_records = enriched_records
            if vel_counter is not None:
                vel_counter.inc(len(payload.transactions))
            if vel_gauge is not None:
                vel_gauge.set(vel_buf.entity_count)
        else:
            frame_records = payload.transactions

        (
            frame_records,
            enriched_features,
            feature_views_applied,
        ) = _enrich_records_with_feature_store(request, frame_records, set(loaded.feature_names))

        try:
            (
                applied_threshold,
                results,
                fallback_applied,
                fallback_reason,
                eff_review,
                eff_deny,
                model_role,
                routed_version,
                shadow_results,
            ) = await _score_with_guardrails(
                request,
                loaded,
                pd.DataFrame(frame_records),
                features=frame_records,
                explain=payload.explain,
                explain_llm=payload.explain_llm,
                threshold=payload.threshold,
                review_threshold=payload.review_threshold,
                deny_threshold=payload.deny_threshold,
                include_shadow=payload.include_shadow,
                enriched_features=enriched_features or None,
                feature_views_applied=feature_views_applied or None,
            )
        except _ScoringOverloadedError:
            return _scoring_overloaded_response()
        return PredictionResponse(
            model_version=_model_version(loaded),
            threshold=applied_threshold,
            model_threshold=loaded.threshold,
            review_threshold=eff_review,
            deny_threshold=eff_deny,
            predictions=results,
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
            model_role=model_role,
            routed_model_version=routed_version,
            shadow_predictions=shadow_results,
        )

    @application.post(
        "/v1/score",
        response_model=ScoreResponse,
        responses={503: {"description": "Scoring concurrency cap reached."}},
        tags=["predictions"],
    )
    async def score(
        payload: ScoreRequest,
        request: Request,
    ) -> ScoreResponse | JSONResponse:
        loaded = _model_from_request(request)
        tenant_registry: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        active_tenant: TenantContext | None = None
        if tenant_registry is not None:
            header_tenant = request.headers.get("X-Tenant-ID") or "default"
            try:
                active_tenant = tenant_registry.get(header_tenant)
            except TenantNotFoundError:
                return JSONResponse(
                    status_code=404,
                    content={"detail": f"Tenant '{header_tenant}' not found in registry"},
                )
            if not active_tenant.is_active:
                return JSONResponse(
                    status_code=403,
                    content={
                        "detail": (
                            f"Tenant '{active_tenant.tenant_id}' is "
                            f"{active_tenant.status.value} and cannot process requests"
                        )
                    },
                )
        vel_buf: VelocityWindowBuffer | None = getattr(request.app.state, "velocity_buffer", None)
        vel_cfg: VelocityConfig | None = getattr(request.app.state, "velocity_config", None)
        vel_counter: Counter | None = getattr(
            request.app.state, "velocity_enrichments_counter", None
        )
        vel_gauge: Gauge | None = getattr(request.app.state, "velocity_entities_gauge", None)

        if vel_buf is not None and vel_cfg is not None:
            expected_cols = set(loaded.feature_names)
            header_entity = request.headers.get("X-Entity-ID")
            tx_copy = dict(payload.transaction)
            if header_entity and vel_cfg.entity_key not in tx_copy:
                tx_copy[vel_cfg.entity_key] = header_entity  # type: ignore[assignment]
            enriched = enrich_record_velocity(tx_copy, vel_buf, vel_cfg, update=True)
            frame_row: dict[str, float] = {}
            for k, v in enriched.items():
                if k in expected_cols or (k in payload.transaction and k != vel_cfg.entity_key):
                    frame_row[k] = float(v)
            frame_records = [frame_row]
            if vel_counter is not None:
                vel_counter.inc()
            if vel_gauge is not None:
                vel_gauge.set(vel_buf.entity_count)
        else:
            frame_records = [payload.transaction]

        (
            frame_records,
            enriched_features,
            feature_views_applied,
        ) = _enrich_records_with_feature_store(request, frame_records, set(loaded.feature_names))

        try:
            (
                applied_threshold,
                results,
                fallback_applied,
                fallback_reason,
                eff_review,
                eff_deny,
                model_role,
                routed_version,
                shadow_results,
            ) = await _score_with_guardrails(
                request,
                loaded,
                pd.DataFrame(frame_records),
                features=frame_records,
                explain=payload.explain,
                explain_llm=payload.explain_llm,
                threshold=payload.threshold,
                review_threshold=payload.review_threshold,
                deny_threshold=payload.deny_threshold,
                include_shadow=payload.include_shadow,
                enriched_features=enriched_features or None,
                feature_views_applied=feature_views_applied or None,
            )
        except _ScoringOverloadedError:
            return _scoring_overloaded_response()

        entity_graph_obj: EntityGraph | None = getattr(request.app.state, "entity_graph", None)
        if entity_graph_obj is not None:
            tx_data = payload.transaction
            req_entities = payload.entities or {}
            graph_entities: dict[EntityType, str] = {}
            for et in EntityType:
                val = (
                    req_entities.get(et.value)
                    or req_entities.get(et.name.lower())
                    or req_entities.get(et.value.replace("_", ""))
                )
                if not val:
                    h_val = request.headers.get(f"X-{et.value.replace('_', '-').title()}")
                    if not h_val and et == EntityType.CARD_ID:
                        h_val = request.headers.get("X-Entity-ID")
                    if h_val:
                        val = h_val
                if not val:
                    num_val = tx_data.get(et.value) or tx_data.get(et.value.replace("_", ""))
                    if num_val is not None:
                        val = (
                            str(int(num_val))
                            if isinstance(num_val, (int, float)) and float(num_val).is_integer()
                            else str(num_val)
                        )
                if val is not None and str(val).strip():
                    graph_entities[et] = str(val).strip()

            if graph_entities:
                tx_id = str(req_entities.get("transaction_id") or uuid4())
                ts = float(tx_data.get("timestamp") or tx_data.get("Time") or time.time())
                amt = float(tx_data.get("Amount") or tx_data.get("amount") or 0.0)
                pred_result = results[0]
                entity_graph_obj.add_transaction(
                    transaction_id=tx_id,
                    timestamp=ts,
                    amount=amt,
                    entities=graph_entities,
                    is_fraud=pred_result.is_fraud,
                    risk_score=pred_result.fraud_probability,
                )

        geo_tracker_obj: GeoLocationTracker | None = getattr(request.app.state, "geo_tracker", None)
        geo_extractor_obj: GeoFeatureExtractor | None = getattr(
            request.app.state, "geo_feature_extractor", None
        )
        if geo_tracker_obj is not None and geo_extractor_obj is not None:
            tx_data = payload.transaction
            req_entities = payload.entities or {}
            ent_val = (
                req_entities.get("card_id")
                or req_entities.get("user_id")
                or req_entities.get("entity_id")
                or request.headers.get("X-Entity-ID")
            )
            lat_val = req_entities.get("latitude") or tx_data.get("latitude")
            lon_val = req_entities.get("longitude") or tx_data.get("longitude")
            ip_val = req_entities.get("ip_address") or request.headers.get("X-Forwarded-For")
            if ent_val and ((lat_val is not None and lon_val is not None) or ip_val is not None):
                ts = float(tx_data.get("timestamp") or tx_data.get("Time") or time.time())
                tx_geo: dict[str, Any] = {
                    "card_id": str(ent_val),
                    "entity_id": str(ent_val),
                    "timestamp": ts,
                    "transaction_id": str(req_entities.get("transaction_id") or uuid4().hex[:12]),
                }
                if lat_val is not None and lon_val is not None:
                    tx_geo["latitude"] = float(lat_val)
                    tx_geo["longitude"] = float(lon_val)
                if ip_val is not None:
                    tx_geo["ip_address"] = str(ip_val)
                if "country_code" in req_entities:
                    tx_geo["billing_country"] = req_entities["country_code"]
                extracted = geo_extractor_obj.extract_features(tx_geo, mutate_tracker=True)
                geo_ev_c: Counter | None = getattr(request.app.state, "geo_events_counter", None)
                if geo_ev_c is not None:
                    geo_ev_c.inc()
                dist = extracted.get("geo_distance_km", 0.0)
                geo_dist_c: Counter | None = getattr(
                    request.app.state, "geo_distance_counter", None
                )
                if geo_dist_c is not None and dist > 0.0:
                    geo_dist_c.inc(dist)
                if extracted.get("geo_is_impossible_travel", 0.0) == 1.0:
                    geo_imp_c: Counter | None = getattr(
                        request.app.state, "geo_impossible_travel_counter", None
                    )
                    if geo_imp_c is not None:
                        geo_imp_c.inc()

        device_tracker_obj: DeviceTracker | None = getattr(
            request.app.state, "device_tracker", None
        )
        device_extractor_obj: DeviceFeatureExtractor | None = getattr(
            request.app.state, "device_feature_extractor", None
        )
        if device_tracker_obj is not None and device_extractor_obj is not None:
            req_entities = payload.entities or {}
            card_val = (
                req_entities.get("card_id")
                or req_entities.get("user_id")
                or req_entities.get("entity_id")
            )
            device_val = req_entities.get("device_id") or req_entities.get("device")
            if device_val:
                ts = float(
                    payload.transaction.get("timestamp")
                    or payload.transaction.get("Time")
                    or time.time()
                )
                dev_tx: dict[str, Any] = {
                    "card_id": str(card_val) if card_val else None,
                    "timestamp": ts,
                    "device_id": str(device_val),
                }
                dev_feats = device_extractor_obj.extract_features(dev_tx, mutate_tracker=True)
                dev_eval_c: Counter | None = getattr(
                    request.app.state, "device_evaluations_counter", None
                )
                if dev_eval_c is not None:
                    dev_eval_c.inc()
                dev_anom_c: Counter | None = getattr(
                    request.app.state, "device_anomalies_counter", None
                )
                if dev_anom_c is not None:
                    if dev_feats.get("device_is_emulator") == 1.0:
                        dev_anom_c.labels(anomaly_type="emulator").inc()
                    if dev_feats.get("device_is_card_cycling") == 1.0:
                        dev_anom_c.labels(anomaly_type="card_cycling").inc()
                    if dev_feats.get("device_is_device_cycling") == 1.0:
                        dev_anom_c.labels(anomaly_type="device_cycling").inc()

        if active_tenant is not None:
            t_eval_counter: Counter | None = getattr(
                request.app.state, "tenant_evaluations_counter", None
            )
            if t_eval_counter is not None:
                for r in results:
                    t_eval_counter.labels(
                        tenant_id=active_tenant.tenant_id,
                        tier=active_tenant.tier.value,
                        outcome=r.decision,
                    ).inc()

        app_event_bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if app_event_bus is not None and results:
            resolved_tenant_id = active_tenant.tenant_id if active_tenant is not None else "default"
            first_res = results[0]
            dec_type = EventType.TRANSACTION_SCORED
            if first_res.decision == "DENY":
                dec_type = EventType.DECISION_DENIED
            elif first_res.decision == "CHALLENGE":
                dec_type = EventType.DECISION_CHALLENGED
            elif first_res.decision == "REVIEW":
                dec_type = EventType.DECISION_REVIEW

            tc = getattr(request.state, "trace_context", None)
            ev = FraudDomainEvent(
                event_type=dec_type,
                tenant_id=resolved_tenant_id,
                payload={
                    "decision": first_res.decision,
                    "probability": first_res.fraud_probability,
                    "threshold": applied_threshold,
                    "rule_action": first_res.rule_action,
                },
                traceparent=tc.traceparent if tc is not None else None,
            )
            app_event_bus.publish(ev, synchronous=False)
            pub_counter: Counter | None = getattr(
                request.app.state, "event_bus_published_counter", None
            )
            if pub_counter is not None:
                pub_counter.labels(event_type=dec_type.value, tenant_id=resolved_tenant_id).inc()

        return ScoreResponse(
            model_version=_model_version(loaded),
            threshold=applied_threshold,
            model_threshold=loaded.threshold,
            review_threshold=eff_review,
            deny_threshold=eff_deny,
            prediction=results[0],
            fallback_applied=fallback_applied,
            fallback_reason=fallback_reason,
            model_role=model_role,
            routed_model_version=routed_version,
            shadow_prediction=shadow_results[0] if shadow_results else None,
        )

    @application.get("/v1/velocity/stats", tags=["velocity"])
    async def velocity_stats(request: Request) -> dict[str, Any]:
        """Return operational metrics of the in-memory velocity window buffer."""
        buf: VelocityWindowBuffer | None = getattr(request.app.state, "velocity_buffer", None)
        if buf is None:
            return {
                "enabled": False,
                "entities_tracked": 0,
                "total_events": 0,
                "max_entities": 0,
                "max_events_per_entity": 0,
                "configured_windows": [],
            }
        out_stats = buf.stats()
        out_stats["enabled"] = True
        return out_stats

    @application.get("/v1/velocity/profile/{entity_id}", tags=["velocity"])
    async def velocity_profile(entity_id: str, request: Request) -> Any:
        """Inspect real-time sliding window velocity profile for an entity."""
        buf: VelocityWindowBuffer | None = getattr(request.app.state, "velocity_buffer", None)
        if buf is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Velocity tracking is not enabled on this service."},
            )
        return buf.get_entity_profile(entity_id)

    @application.get("/v1/features/stats", tags=["features"])
    async def feature_store_stats(request: Request) -> dict[str, Any]:
        """Return operational metrics of the integrated feature store."""
        fs: FeatureStoreProtocol | None = getattr(request.app.state, "feature_store", None)
        if fs is None:
            return {
                "enabled": False,
                "views_count": 0,
                "entities_count": 0,
                "views": [],
            }
        base_stats = fs.get_stats()
        views_info = []
        for v_name in fs.list_views():
            view = fs.get_view(v_name)
            if view is not None:
                views_info.append(
                    {
                        "name": view.name,
                        "entity_key": view.entity_key,
                        "features": [f.name for f in view.features],
                        "ttl_seconds": view.ttl_seconds,
                    }
                )
        return {
            "enabled": True,
            **base_stats,
            "views_detail": views_info,
        }

    @application.get("/v1/features/lookup/{entity_key}/{entity_id}", tags=["features"])
    async def feature_store_lookup(entity_key: str, entity_id: str, request: Request) -> Any:
        """Inspect online feature values for a specific entity."""
        fs: FeatureStoreProtocol | None = getattr(request.app.state, "feature_store", None)
        if fs is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Feature store is not enabled on this service."},
            )
        result = fs.lookup_online(entity_key=entity_key, entity_id=entity_id)
        if not result.found:
            return JSONResponse(
                status_code=404,
                content={
                    "detail": (
                        f"Entity '{entity_id}' with key '{entity_key}' not found in feature store."
                    )
                },
            )
        return result.to_dict()

    @application.get("/v1/graph/stats", tags=["graph"])
    async def graph_stats(request: Request) -> dict[str, Any]:
        """Return operational metrics of the real-time bipartite entity graph."""
        eg: EntityGraph | None = getattr(request.app.state, "entity_graph", None)
        if eg is None:
            return {
                "enabled": False,
                "total_transactions": 0,
                "total_entities": 0,
                "total_edges": 0,
                "entities_by_type": {},
                "window_seconds": 0.0,
                "oldest_timestamp": None,
                "newest_timestamp": None,
            }
        metrics = eg.get_metrics()
        return {
            "enabled": True,
            "total_transactions": metrics.total_transactions,
            "total_entities": metrics.total_entities,
            "total_edges": metrics.total_edges,
            "entities_by_type": metrics.entities_by_type,
            "window_seconds": metrics.window_seconds,
            "oldest_timestamp": metrics.oldest_timestamp,
            "newest_timestamp": metrics.newest_timestamp,
        }

    @application.get("/v1/graph/entity/{entity_type}/{entity_id}", tags=["graph"])
    async def graph_entity(entity_type: str, entity_id: str, request: Request) -> Any:
        """Inspect topological details, degree, and 2-hop reachability for an entity node."""
        eg: EntityGraph | None = getattr(request.app.state, "entity_graph", None)
        if eg is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Entity graph link analysis is not enabled on this service."},
            )
        try:
            matched_et = EntityType(entity_type.lower())
        except ValueError:
            valid_types = [e.value for e in EntityType]
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Invalid entity_type: '{entity_type}'. Must be one of {valid_types}."
                },
            )
        node = eg.get_entity(matched_et, entity_id)
        if node is None:
            return JSONResponse(
                status_code=404,
                content={
                    "detail": (
                        f"Entity '{entity_id}' of type '{matched_et.value}' "
                        "not found in link graph."
                    )
                },
            )
        txs = eg.get_entity_transactions(matched_et, entity_id)
        two_hop_nodes = eg.get_2hop_entities(matched_et, entity_id)
        two_hop_counts: dict[str, int] = {}
        for n in two_hop_nodes:
            t_key = n.entity_type.value
            two_hop_counts[t_key] = two_hop_counts.get(t_key, 0) + 1

        return {
            "entity_type": node.entity_type.value,
            "entity_id": node.entity_id,
            "first_seen_timestamp": node.first_seen_timestamp,
            "last_seen_timestamp": node.last_seen_timestamp,
            "risk_score": node.risk_score,
            "transaction_count": len(txs),
            "recent_transaction_ids": [t.transaction_id for t in txs[-10:]],
            "two_hop_entity_counts": two_hop_counts,
        }

    @application.get("/v1/graph/rings", tags=["graph"])
    async def graph_rings(
        request: Request,
        min_risk: float = Query(0.0, ge=0.0, le=1.0),
        max_rings: int = Query(50, ge=1, le=500),
    ) -> dict[str, Any]:
        """Detect and return active fraud rings, botnets, and syndicate bicliques."""
        detector: FraudRingDetector | None = getattr(request.app.state, "fraud_ring_detector", None)
        if detector is None:
            return {"enabled": False, "count": 0, "total_detected": 0, "rings": []}

        t0 = perf_counter()
        report = detector.detect_rings()
        duration = perf_counter() - t0

        ring_duration_hist: Histogram | None = getattr(
            request.app.state, "graph_ring_detection_duration", None
        )
        if ring_duration_hist is not None:
            ring_duration_hist.observe(duration)

        filtered_clusters = [c for c in report.clusters if c.risk_score >= min_risk]

        rings_counter: Counter | None = getattr(request.app.state, "graph_rings_counter", None)
        if rings_counter is not None:
            for cluster in filtered_clusters:
                rings_counter.labels(severity=cluster.severity.value).inc()

        limited = filtered_clusters[:max_rings]
        return {
            "enabled": True,
            "count": len(limited),
            "total_detected": len(filtered_clusters),
            "detection_duration_ms": round(duration * 1000.0, 2),
            "rings": [c.to_dict() for c in limited],
        }

    @application.post("/v1/graph/reset", tags=["graph"])
    async def graph_reset(request: Request) -> dict[str, str]:
        """Reset the real-time link analysis entity graph and clear active topology."""
        eg: EntityGraph | None = getattr(request.app.state, "entity_graph", None)
        if eg is not None:
            eg.reset()
        return {"status": "ok", "message": "Entity graph reset successfully."}

    @application.get(
        "/v1/geo/velocity/{entity_id}",
        response_model=GeoVelocityResponse,
        responses={404: {"description": "Entity or tracker not found."}},
        tags=["geolocation"],
    )
    async def geo_velocity(entity_id: str, request: Request) -> GeoVelocityResponse | JSONResponse:
        """Query recent trajectory and travel velocity calculations for a tracked entity."""
        tracker: GeoLocationTracker | None = getattr(request.app.state, "geo_tracker", None)
        if tracker is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Geolocation tracking is not enabled on this service."},
            )
        trajectory = tracker.get_trajectory(entity_id)
        if not trajectory:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Entity '{entity_id}' has no recorded geolocation trajectory."},
            )
        velocity = tracker.assess_latest_velocity(entity_id)
        return GeoVelocityResponse(
            entity_id=entity_id,
            event_count=len(trajectory),
            latest_velocity=velocity.to_dict() if velocity is not None else None,
            trajectory=[ev.to_dict() for ev in trajectory],
        )

    @application.get("/v1/geo/stats", response_model=GeoStatsResponse, tags=["geolocation"])
    async def geo_stats(request: Request) -> GeoStatsResponse:
        """Return operational metrics of the real-time geolocation tracking engine."""
        tracker: GeoLocationTracker | None = getattr(request.app.state, "geo_tracker", None)
        if tracker is None:
            return GeoStatsResponse(
                enabled=False,
                tracked_entities=0,
                total_events=0,
                window_seconds=0.0,
                max_speed_kmh=0.0,
            )
        stats = tracker.get_stats()
        return GeoStatsResponse(
            enabled=True,
            tracked_entities=stats["tracked_entities"],
            total_events=stats["total_events"],
            window_seconds=tracker.window_seconds,
            max_speed_kmh=tracker.max_speed_kmh,
        )

    @application.post(
        "/v1/geo/assess",
        response_model=GeoAssessResponse,
        responses={404: {"description": "Geolocation tracking not enabled."}},
        tags=["geolocation"],
    )
    async def geo_assess(
        payload: GeoAssessRequest,
        request: Request,
    ) -> GeoAssessResponse | JSONResponse:
        """Assess velocity, displacement, and impossible travel for a candidate event."""
        tracker: GeoLocationTracker | None = getattr(request.app.state, "geo_tracker", None)
        if tracker is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Geolocation tracking is not enabled on this service."},
            )
        coords = GeoCoordinates(
            latitude=payload.latitude,
            longitude=payload.longitude,
            country_code=payload.country_code,
            city=payload.city,
        )
        event = GeoLocationEvent(
            event_id=f"assess_{uuid4().hex[:12]}",
            entity_id=payload.entity_id,
            timestamp=payload.timestamp,
            coordinates=coords,
            ip_address=payload.ip_address,
        )
        velocity = tracker.assess_candidate_velocity(event)
        if payload.record:
            tracker.record_event(event)
            events_counter: Counter | None = getattr(request.app.state, "geo_events_counter", None)
            if events_counter is not None:
                events_counter.inc()
            if velocity is not None:
                dist_counter: Counter | None = getattr(
                    request.app.state, "geo_distance_counter", None
                )
                if dist_counter is not None and velocity.distance_km > 0.0:
                    dist_counter.inc(velocity.distance_km)
                if velocity.is_impossible_travel:
                    imp_counter: Counter | None = getattr(
                        request.app.state, "geo_impossible_travel_counter", None
                    )
                    if imp_counter is not None:
                        imp_counter.inc()

        has_prior = velocity is not None
        return GeoAssessResponse(
            entity_id=payload.entity_id,
            has_prior_location=has_prior,
            distance_km=velocity.distance_km if velocity else 0.0,
            time_elapsed_seconds=velocity.time_elapsed_seconds if velocity else 0.0,
            velocity_kmh=velocity.velocity_kmh if velocity else 0.0,
            is_impossible_travel=velocity.is_impossible_travel if velocity else False,
            is_cross_border=velocity.is_cross_border if velocity else False,
            origin_country=velocity.origin_country if velocity else None,
            destination_country=velocity.destination_country if velocity else None,
            origin_city=velocity.origin_city if velocity else None,
            destination_city=velocity.destination_city if velocity else None,
        )

    @application.post("/v1/geo/reset", response_model=GeoResetResponse, tags=["geolocation"])
    async def geo_reset(request: Request) -> GeoResetResponse:
        """Reset the real-time geolocation tracker and clear tracked trajectories."""
        tracker: GeoLocationTracker | None = getattr(request.app.state, "geo_tracker", None)
        if tracker is not None:
            tracker.reset()
        return GeoResetResponse(
            status="ok",
            message="Geolocation tracker reset successfully.",
        )

    @application.get(
        "/v1/device/profile/{device_id}",
        response_model=DeviceProfileResponse,
        responses={404: {"description": "Device profile or tracker not found."}},
        tags=["device"],
    )
    async def device_profile(
        device_id: str, request: Request
    ) -> DeviceProfileResponse | JSONResponse:
        """Query profile, active fingerprint, and card associations for a tracked device."""
        tracker: DeviceTracker | None = getattr(request.app.state, "device_tracker", None)
        if tracker is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Device tracking is not enabled on this service."},
            )
        prof = tracker.get_profile(device_id)
        if prof is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Device '{device_id}' has no recorded profile."},
            )
        masked_cards = [_mask_pans_in_string(c) for c in prof.cards_seen]
        return DeviceProfileResponse(
            device_id=prof.device_id,
            first_seen_timestamp=prof.first_seen_timestamp,
            last_seen_timestamp=prof.last_seen_timestamp,
            transaction_count=prof.transaction_count,
            distinct_cards_count=len(prof.cards_seen),
            cards=masked_cards,
            has_emulator_signatures=prof.is_emulator,
            active_fingerprint=prof.baseline_fingerprint.to_dict()
            if prof.baseline_fingerprint
            else None,
            known_fingerprints_count=len(prof.canonical_hashes),
        )

    @application.get("/v1/device/stats", response_model=DeviceStatsResponse, tags=["device"])
    async def device_stats(request: Request) -> DeviceStatsResponse:
        """Return operational metrics of the real-time device fingerprint tracker."""
        tracker: DeviceTracker | None = getattr(request.app.state, "device_tracker", None)
        if tracker is None:
            return DeviceStatsResponse(
                enabled=False,
                tracked_devices=0,
                window_seconds=0.0,
                card_cycling_threshold=0,
                device_cycling_threshold=0,
                max_devices=0,
            )
        return DeviceStatsResponse(
            enabled=True,
            tracked_devices=tracker.get_tracked_device_count(),
            window_seconds=tracker.config.window_seconds,
            card_cycling_threshold=tracker.config.card_cycling_threshold,
            device_cycling_threshold=tracker.config.device_cycling_threshold,
            max_devices=tracker.config.max_devices,
        )

    @application.post(
        "/v1/device/assess",
        response_model=DeviceAssessResponse,
        responses={404: {"description": "Device tracking not enabled."}},
        tags=["device"],
    )
    async def device_assess(
        payload: DeviceAssessRequest,
        request: Request,
    ) -> DeviceAssessResponse | JSONResponse:
        """Assess emulator signatures, card cycling, drift, and entropy for a device fingerprint."""
        tracker: DeviceTracker | None = getattr(request.app.state, "device_tracker", None)
        extractor: DeviceFeatureExtractor | None = getattr(
            request.app.state, "device_feature_extractor", None
        )
        if tracker is None or extractor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Device tracking is not enabled on this service."},
            )

        ts = payload.timestamp if payload.timestamp is not None else time.time()
        try:
            fp = DeviceFingerprint.from_dict(payload.device)
        except (DeviceFingerprintError, ValueError, TypeError, KeyError) as e:
            return JSONResponse(
                status_code=422,
                content={"detail": f"Invalid device fingerprint payload: {e}"},
            )

        dev_id = str(fp.device_id or "unknown")
        clean_card = payload.card_id.strip() if payload.card_id is not None else None

        if payload.record:
            report = tracker.record_event(
                device_id=dev_id,
                card_id=clean_card,
                timestamp=ts,
                fingerprint=fp,
            )
        else:
            report = tracker.assess_event(
                device_id=dev_id,
                card_id=clean_card,
                timestamp=ts,
                fingerprint=fp,
            )

        dev_tx: dict[str, Any] = {
            "device": fp.to_dict(),
            "card_id": clean_card,
            "timestamp": ts,
        }
        features = extractor.extract_features(dev_tx, mutate_tracker=False)

        eval_counter: Counter | None = getattr(
            request.app.state, "device_evaluations_counter", None
        )
        if eval_counter is not None:
            eval_counter.inc()

        anom_counter: Counter | None = getattr(request.app.state, "device_anomalies_counter", None)
        if anom_counter is not None:
            if report.is_emulator:
                anom_counter.labels(anomaly_type="emulator").inc()
            if report.is_card_cycling:
                anom_counter.labels(anomaly_type="card_cycling").inc()
            if report.is_device_cycling:
                anom_counter.labels(anomaly_type="device_cycling").inc()
            if report.is_fingerprint_drift:
                anom_counter.labels(anomaly_type="fingerprint_drift").inc()

        if report.severity in ("HIGH", "CRITICAL"):
            audit_sink_obj: AuditSink | None = getattr(request.app.state, "audit_sink", None)
            if audit_sink_obj is not None:
                audit_sink_obj.emit(
                    build_device_anomaly_audit_event(
                        report=report,
                        device_id=dev_id,
                        card_id=clean_card,
                        trigger_action="DENY" if report.severity == "CRITICAL" else "CHALLENGE",
                    )
                )

        fp_hash = DeviceHasher.canonical_hash(fp)
        return DeviceAssessResponse(
            device_id=dev_id,
            fingerprint_hash=fp_hash,
            is_emulator=report.is_emulator,
            is_card_cycling=report.is_card_cycling,
            is_device_cycling=report.is_device_cycling,
            is_fingerprint_drift=report.is_fingerprint_drift,
            distinct_cards_count=report.distinct_cards_count,
            distinct_devices_count=report.distinct_devices_count,
            similarity_to_baseline=report.similarity_to_baseline,
            severity=report.severity,
            reasons=list(report.reasons),
            entropy_score=features.get("device_entropy_score", 0.0),
            features=features,
        )

    @application.post("/v1/device/reset", response_model=DeviceResetResponse, tags=["device"])
    async def device_reset(request: Request) -> DeviceResetResponse:
        """Reset the real-time device fingerprint tracker and clear active profiles."""
        tracker: DeviceTracker | None = getattr(request.app.state, "device_tracker", None)
        if tracker is not None:
            tracker.reset()
        return DeviceResetResponse(
            status="ok",
            message="Device tracker reset successfully.",
        )

    @application.get(
        "/v1/merchant/profile/{merchant_id}",
        response_model=MerchantProfileResponse,
        responses={404: {"description": "Merchant profile or tracker not found."}},
        tags=["merchant"],
    )
    async def merchant_profile(
        merchant_id: str, request: Request
    ) -> MerchantProfileResponse | JSONResponse:
        """Query sliding-window risk, ticket statistics, and chargeback profile for a merchant."""
        tracker: MerchantTracker | None = getattr(request.app.state, "merchant_tracker", None)
        if tracker is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Merchant tracking is not enabled on this service."},
            )
        prof = tracker.get_profile(merchant_id)
        if prof is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Merchant '{merchant_id}' has no recorded profile."},
            )
        return MerchantProfileResponse(**prof.to_dict())

    @application.get("/v1/merchant/stats", response_model=MerchantStatsResponse, tags=["merchant"])
    async def merchant_stats(request: Request) -> MerchantStatsResponse:
        """Return operational metrics of the real-time merchant risk tracker."""
        tracker: MerchantTracker | None = getattr(request.app.state, "merchant_tracker", None)
        if tracker is None:
            return MerchantStatsResponse(
                enabled=False,
                tracked_merchants=0,
                max_merchants=0,
                window_seconds=0.0,
                total_evaluations=0,
                total_anomalies=0,
            )
        stats = tracker.get_stats()
        return MerchantStatsResponse(
            enabled=True,
            tracked_merchants=stats["tracked_merchants"],
            max_merchants=stats["max_merchants"],
            window_seconds=stats["window_seconds"],
            total_evaluations=stats["total_evaluations"],
            total_anomalies=stats["total_anomalies"],
        )

    @application.post(
        "/v1/merchant/assess",
        response_model=MerchantAssessResponse,
        responses={404: {"description": "Merchant tracking not enabled."}},
        tags=["merchant"],
    )
    async def merchant_assess(
        payload: MerchantAssessRequest,
        request: Request,
    ) -> MerchantAssessResponse | JSONResponse:
        """Assess chargeback rate, ticket-size Z-score, card testing, and bust-out risk."""
        tracker: MerchantTracker | None = getattr(request.app.state, "merchant_tracker", None)
        extractor: MerchantFeatureExtractor | None = getattr(
            request.app.state, "merchant_feature_extractor", None
        )
        if tracker is None or extractor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Merchant tracking is not enabled on this service."},
            )

        ts = payload.timestamp if payload.timestamp is not None else time.time()
        clean_card = (
            payload.card_id.strip()
            if payload.card_id is not None and payload.card_id.strip()
            else None
        )
        try:
            event = MerchantTransactionEvent(
                merchant_id=payload.merchant_id,
                timestamp=ts,
                amount=payload.amount,
                mcc=payload.mcc,
                card_id=clean_card,
                is_fraud=payload.is_fraud,
                is_chargeback=payload.is_chargeback,
            )
            mcc_prof = resolve_mcc_profile(event.mcc)
        except (MerchantRiskError, ValueError, TypeError) as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": f"Invalid merchant assessment payload: {exc}"},
            )

        if payload.record:
            _, report = tracker.record_event(event)
        else:
            report = tracker.assess_event(event)

        features = {
            "merchant_tx_count_24h": float(report.transaction_count),
            "merchant_smoothed_fraud_rate": round(float(report.smoothed_fraud_rate), 6),
            "merchant_mcc_risk_score": round(float(mcc_prof.risk_score), 4),
            "merchant_amount_zscore": round(float(report.amount_zscore), 4),
            "merchant_distinct_cards_24h": float(report.distinct_cards_count),
            "merchant_micro_tx_ratio": round(float(report.micro_tx_ratio), 4),
            "merchant_is_high_chargeback": 1.0 if report.is_high_chargeback else 0.0,
            "merchant_is_bust_out_surge": 1.0 if report.is_bust_out_surge else 0.0,
        }

        eval_counter: Counter | None = getattr(
            request.app.state, "merchant_evaluations_counter", None
        )
        if eval_counter is not None:
            eval_counter.inc()

        anom_counter: Counter | None = getattr(
            request.app.state, "merchant_anomalies_counter", None
        )
        if anom_counter is not None:
            if report.is_high_chargeback:
                anom_counter.labels(anomaly_type="high_chargeback").inc()
            if report.is_bust_out_surge:
                anom_counter.labels(anomaly_type="bust_out_surge").inc()
            if report.is_card_testing:
                anom_counter.labels(anomaly_type="card_testing").inc()
            if report.is_ticket_outlier:
                anom_counter.labels(anomaly_type="ticket_outlier").inc()

        if report.severity in ("HIGH", "CRITICAL"):
            audit_sink_obj: AuditSink | None = getattr(request.app.state, "audit_sink", None)
            if audit_sink_obj is not None:
                audit_sink_obj.emit(
                    build_merchant_anomaly_audit_event(
                        report=report,
                        merchant_id=event.merchant_id,
                        card_id=clean_card,
                        trigger_action="DENY" if report.severity == "CRITICAL" else "CHALLENGE",
                    )
                )

        return MerchantAssessResponse(
            merchant_id=event.merchant_id,
            mcc=mcc_prof.mcc,
            mcc_category=str(mcc_prof.category),
            mcc_risk_score=mcc_prof.risk_score,
            has_anomaly=report.has_anomaly,
            is_high_chargeback=report.is_high_chargeback,
            is_bust_out_surge=report.is_bust_out_surge,
            is_card_testing=report.is_card_testing,
            is_ticket_outlier=report.is_ticket_outlier,
            smoothed_fraud_rate=report.smoothed_fraud_rate,
            amount_zscore=report.amount_zscore,
            micro_tx_ratio=report.micro_tx_ratio,
            distinct_cards_count=report.distinct_cards_count,
            transaction_count=report.transaction_count,
            severity=report.severity,
            reasons=list(report.reasons),
            features=features,
        )

    @application.post("/v1/merchant/reset", response_model=MerchantResetResponse, tags=["merchant"])
    async def merchant_reset(request: Request) -> MerchantResetResponse:
        """Reset the real-time merchant risk tracker and clear active profiles."""
        tracker: MerchantTracker | None = getattr(request.app.state, "merchant_tracker", None)
        cleared = tracker.reset() if tracker is not None else 0
        return MerchantResetResponse(
            status="ok",
            cleared_merchants=cleared,
            message="Merchant tracker reset successfully.",
        )

    @application.get(
        "/v1/tenants",
        response_model=TenantListResponse,
        tags=["tenants"],
    )
    async def list_tenants_endpoint(
        request: Request,
        limit: int = 100,
    ) -> TenantListResponse:
        """List all registered tenants and their operational status."""
        reg: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        if reg is None:
            return TenantListResponse(total_count=0, tenants=[])
        tenants = reg.list_tenants(limit=limit)
        summaries = [
            TenantSummaryModel(
                tenant_id=t.tenant_id,
                tier=t.tier.value,
                status=t.status.value,
                is_active=t.is_active,
                rate_limit_rpm=t.rate_limit_rpm,
            )
            for t in tenants
        ]
        return TenantListResponse(total_count=reg.count(), tenants=summaries)

    @application.get(
        "/v1/tenants/{tenant_id}",
        response_model=TenantContextResponse,
        responses={404: {"description": "Tenant not found."}},
        tags=["tenants"],
    )
    async def get_tenant_endpoint(
        tenant_id: str,
        request: Request,
    ) -> TenantContextResponse | JSONResponse:
        """Retrieve full configuration and risk profile for a specific tenant."""
        reg: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        if reg is None:
            return JSONResponse(
                status_code=404, content={"detail": "Tenant registry not initialized"}
            )
        try:
            t = reg.get(tenant_id)
            if reg.config.strict_isolation and t.tenant_id != tenant_id:
                return JSONResponse(
                    status_code=404, content={"detail": f"Tenant '{tenant_id}' not found"}
                )
        except TenantNotFoundError:
            return JSONResponse(
                status_code=404, content={"detail": f"Tenant '{tenant_id}' not found"}
            )

        rp = t.risk_profile
        return TenantContextResponse(
            tenant_id=t.tenant_id,
            tier=t.tier.value,
            status=t.status.value,
            is_active=t.is_active,
            rate_limit_rpm=t.rate_limit_rpm,
            created_at=t.created_at,
            tags=list(t.tags),
            risk_profile=TenantRiskProfileModel(
                decline_threshold=rp.decline_threshold,
                challenge_threshold=rp.challenge_threshold,
                review_threshold=rp.review_threshold,
                max_amount_per_tx=rp.max_amount_per_tx,
                velocity_tx_limit_1h=rp.velocity_tx_limit_1h,
                chargeback_rate_limit=rp.chargeback_rate_limit,
                rule_inheritance_mode=rp.rule_inheritance_mode.value,
                feature_overrides=dict(rp.feature_overrides),
                metadata=dict(rp.metadata),
            ),
        )

    @application.post(
        "/v1/tenants",
        response_model=TenantContextResponse,
        responses={400: {"description": "Invalid tenant payload."}},
        tags=["tenants"],
    )
    async def register_tenant_endpoint(
        payload: TenantRegisterRequest,
        request: Request,
    ) -> TenantContextResponse | JSONResponse:
        """Register or update a tenant context and risk profile."""
        reg: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        if reg is None:
            return JSONResponse(
                status_code=400, content={"detail": "Tenant registry not initialized"}
            )
        try:
            tier = TenantTier(payload.tier.lower())
            status = TenantStatus(payload.status.lower())
            rp_req = payload.risk_profile
            if rp_req:
                mode = RuleInheritanceMode(rp_req.rule_inheritance_mode.lower())
                risk_profile = TenantRiskProfile(
                    decline_threshold=rp_req.decline_threshold,
                    challenge_threshold=rp_req.challenge_threshold,
                    review_threshold=rp_req.review_threshold,
                    max_amount_per_tx=rp_req.max_amount_per_tx,
                    velocity_tx_limit_1h=rp_req.velocity_tx_limit_1h,
                    chargeback_rate_limit=rp_req.chargeback_rate_limit,
                    rule_inheritance_mode=mode,
                    feature_overrides=dict(rp_req.feature_overrides),
                    metadata=dict(rp_req.metadata),
                )
            else:
                risk_profile = TenantRiskProfile()

            context = TenantContext(
                tenant_id=payload.tenant_id,
                tier=tier,
                status=status,
                risk_profile=risk_profile,
                rate_limit_rpm=payload.rate_limit_rpm,
                tags=tuple(payload.tags),
            )
            reg.register(context, overwrite=True)
        except (TenantValidationError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        return TenantContextResponse(
            tenant_id=context.tenant_id,
            tier=context.tier.value,
            status=context.status.value,
            is_active=context.is_active,
            rate_limit_rpm=context.rate_limit_rpm,
            created_at=context.created_at,
            tags=list(context.tags),
            risk_profile=TenantRiskProfileModel(
                decline_threshold=risk_profile.decline_threshold,
                challenge_threshold=risk_profile.challenge_threshold,
                review_threshold=risk_profile.review_threshold,
                max_amount_per_tx=risk_profile.max_amount_per_tx,
                velocity_tx_limit_1h=risk_profile.velocity_tx_limit_1h,
                chargeback_rate_limit=risk_profile.chargeback_rate_limit,
                rule_inheritance_mode=risk_profile.rule_inheritance_mode.value,
                feature_overrides=dict(risk_profile.feature_overrides),
                metadata=dict(risk_profile.metadata),
            ),
        )

    @application.post(
        "/v1/tenants/{tenant_id}/status",
        response_model=TenantContextResponse,
        responses={
            404: {"description": "Tenant not found."},
            400: {"description": "Invalid status."},
        },
        tags=["tenants"],
    )
    async def update_tenant_status_endpoint(
        tenant_id: str,
        payload: TenantStatusUpdateRequest,
        request: Request,
    ) -> TenantContextResponse | JSONResponse:
        """Update the lifecycle status of an existing tenant."""
        reg: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        if reg is None:
            return JSONResponse(
                status_code=404, content={"detail": "Tenant registry not initialized"}
            )
        try:
            new_status = TenantStatus(payload.status.lower())
            updated = reg.update_status(tenant_id, new_status)
        except TenantNotFoundError:
            return JSONResponse(
                status_code=404, content={"detail": f"Tenant '{tenant_id}' not found"}
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        rp = updated.risk_profile
        return TenantContextResponse(
            tenant_id=updated.tenant_id,
            tier=updated.tier.value,
            status=updated.status.value,
            is_active=updated.is_active,
            rate_limit_rpm=updated.rate_limit_rpm,
            created_at=updated.created_at,
            tags=list(updated.tags),
            risk_profile=TenantRiskProfileModel(
                decline_threshold=rp.decline_threshold,
                challenge_threshold=rp.challenge_threshold,
                review_threshold=rp.review_threshold,
                max_amount_per_tx=rp.max_amount_per_tx,
                velocity_tx_limit_1h=rp.velocity_tx_limit_1h,
                chargeback_rate_limit=rp.chargeback_rate_limit,
                rule_inheritance_mode=rp.rule_inheritance_mode.value,
                feature_overrides=dict(rp.feature_overrides),
                metadata=dict(rp.metadata),
            ),
        )

    @application.delete(
        "/v1/tenants/{tenant_id}",
        responses={
            400: {"description": "Cannot delete default tenant."},
            404: {"description": "Tenant not found."},
        },
        tags=["tenants"],
    )
    async def delete_tenant_endpoint(
        tenant_id: str,
        request: Request,
    ) -> JSONResponse:
        """Delete a registered tenant context."""
        reg: TenantRegistry | None = getattr(request.app.state, "tenant_registry", None)
        if reg is None:
            return JSONResponse(
                status_code=404, content={"detail": "Tenant registry not initialized"}
            )
        try:
            deleted = reg.delete(tenant_id)
            if not deleted:
                return JSONResponse(
                    status_code=404, content={"detail": f"Tenant '{tenant_id}' not found"}
                )
            return JSONResponse(
                status_code=200, content={"detail": f"Tenant '{tenant_id}' deleted successfully"}
            )
        except TenantValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.get(
        "/v1/webhooks",
        response_model=WebhookSubscriptionListResponse,
        tags=["webhooks"],
    )
    async def list_webhooks_endpoint(
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> WebhookSubscriptionListResponse:
        """List registered webhook notification subscriptions."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return WebhookSubscriptionListResponse(total_count=0, subscriptions=[])
        subs = bus.registry.list_subscriptions(tenant_id=tenant_id)
        return WebhookSubscriptionListResponse(
            total_count=len(subs),
            subscriptions=[
                WebhookSubscriptionResponse(
                    subscription_id=s.subscription_id,
                    tenant_id=s.tenant_id,
                    target_url=s.target_url,
                    secret_token=None,
                    subscribed_events=[e.value for e in s.subscribed_events],
                    is_active=s.is_active,
                    max_retries=s.max_retries,
                    timeout_seconds=s.timeout_seconds,
                    created_at=s.created_at,
                )
                for s in subs
            ],
        )

    @application.post(
        "/v1/webhooks",
        response_model=WebhookSubscriptionResponse,
        responses={
            400: {"description": "Invalid subscription configuration."},
        },
        tags=["webhooks"],
    )
    async def create_webhook_endpoint(
        payload: WebhookSubscriptionCreateRequest,
        request: Request,
    ) -> WebhookSubscriptionResponse | JSONResponse:
        """Register a new webhook subscription endpoint."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return JSONResponse(status_code=500, content={"detail": "EventBus not initialized"})

        secret = payload.secret_token or secrets.token_hex(24)
        try:
            event_types = tuple(EventType(e) for e in payload.subscribed_events)
            subscription = WebhookSubscription(
                tenant_id=payload.tenant_id,
                target_url=payload.target_url,
                secret_token=secret,
                subscribed_events=event_types,
                is_active=payload.is_active,
                max_retries=payload.max_retries,
                timeout_seconds=payload.timeout_seconds,
            )
            bus.registry.register(subscription, overwrite=True)
        except (SubscriptionError, ValueError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        return WebhookSubscriptionResponse(
            subscription_id=subscription.subscription_id,
            tenant_id=subscription.tenant_id,
            target_url=subscription.target_url,
            secret_token=subscription.secret_token,
            subscribed_events=[e.value for e in subscription.subscribed_events],
            is_active=subscription.is_active,
            max_retries=subscription.max_retries,
            timeout_seconds=subscription.timeout_seconds,
            created_at=subscription.created_at,
        )

    @application.get(
        "/v1/webhooks/dlq",
        response_model=DeadLetterListResponse,
        tags=["webhooks"],
    )
    async def list_dlq_endpoint(
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> DeadLetterListResponse:
        """Inspect undeliverable webhook events in the Dead Letter Queue."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return DeadLetterListResponse(total_count=0, records=[])
        records = bus.dispatcher.dlq.list_records(tenant_id=tenant_id)
        return DeadLetterListResponse(
            total_count=len(records),
            records=[
                DeadLetterRecordResponse(
                    record_id=r.record_id,
                    subscription_id=r.subscription_id,
                    target_url=r.target_url,
                    event_id=r.event.event_id,
                    event_type=r.event.event_type.value,
                    tenant_id=r.event.tenant_id,
                    error_reason=r.error_reason,
                    attempt_count=r.attempt_count,
                    failed_at=r.failed_at,
                )
                for r in records
            ],
        )

    @application.post(
        "/v1/webhooks/dlq/replay",
        response_model=DeadLetterReplayResponse,
        tags=["webhooks"],
    )
    async def replay_dlq_endpoint(
        request: Request,
        tenant_id: str | None = Query(default=None),
    ) -> DeadLetterReplayResponse:
        """Replay failed webhook events from the Dead Letter Queue."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return DeadLetterReplayResponse(total_matched=0, replayed_count=0, success_count=0)

        records = bus.dispatcher.dlq.list_records(tenant_id=tenant_id)
        replayed = 0
        successes = 0

        counter: Counter | None = getattr(request.app.state, "webhook_dispatches_counter", None)

        for rec in records:
            sub = bus.registry.get(rec.subscription_id)
            if sub is not None:
                replayed += 1
                res = await run_in_threadpool(bus.dispatcher.dispatch, sub, rec.event)
                if counter is not None:
                    counter.labels(status=res.status.value, tenant_id=sub.tenant_id).inc()
                if res.status == EventDeliveryStatus.DELIVERED:
                    bus.dispatcher.dlq.acknowledge(rec.record_id)
                    successes += 1

        dlq_gauge: Gauge | None = getattr(request.app.state, "webhook_dlq_size_gauge", None)
        if dlq_gauge is not None:
            dlq_gauge.labels(tenant_id=tenant_id or "all").set(bus.dispatcher.dlq.size)

        return DeadLetterReplayResponse(
            total_matched=len(records),
            replayed_count=replayed,
            success_count=successes,
        )

    @application.get(
        "/v1/webhooks/{subscription_id}",
        response_model=WebhookSubscriptionResponse,
        responses={
            404: {"description": "Webhook subscription not found."},
        },
        tags=["webhooks"],
    )
    async def get_webhook_endpoint(
        subscription_id: str,
        request: Request,
    ) -> WebhookSubscriptionResponse | JSONResponse:
        """Retrieve details of a registered webhook subscription."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return JSONResponse(status_code=404, content={"detail": "EventBus not initialized"})
        sub = bus.registry.get(subscription_id)
        if sub is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Webhook subscription '{subscription_id}' not found"},
            )
        return WebhookSubscriptionResponse(
            subscription_id=sub.subscription_id,
            tenant_id=sub.tenant_id,
            target_url=sub.target_url,
            secret_token=None,
            subscribed_events=[e.value for e in sub.subscribed_events],
            is_active=sub.is_active,
            max_retries=sub.max_retries,
            timeout_seconds=sub.timeout_seconds,
            created_at=sub.created_at,
        )

    @application.delete(
        "/v1/webhooks/{subscription_id}",
        responses={
            200: {"description": "Webhook subscription deleted."},
            404: {"description": "Webhook subscription not found."},
        },
        tags=["webhooks"],
    )
    async def delete_webhook_endpoint(
        subscription_id: str,
        request: Request,
    ) -> JSONResponse:
        """Unregister a webhook subscription."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return JSONResponse(status_code=404, content={"detail": "EventBus not initialized"})
        removed = bus.registry.remove(subscription_id)
        if not removed:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Webhook subscription '{subscription_id}' not found"},
            )
        return JSONResponse(
            status_code=200,
            content={"detail": f"Webhook subscription '{subscription_id}' deleted successfully"},
        )

    @application.post(
        "/v1/webhooks/{subscription_id}/test",
        response_model=WebhookTestDeliveryResponse,
        responses={
            404: {"description": "Webhook subscription not found."},
        },
        tags=["webhooks"],
    )
    async def test_webhook_endpoint(
        subscription_id: str,
        request: Request,
    ) -> WebhookTestDeliveryResponse | JSONResponse:
        """Trigger an on-demand test webhook ping to verify target reachability."""
        bus: EventBus | None = getattr(request.app.state, "event_bus", None)
        if bus is None:
            return JSONResponse(status_code=404, content={"detail": "EventBus not initialized"})
        sub = bus.registry.get(subscription_id)
        if sub is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Webhook subscription '{subscription_id}' not found"},
            )

        test_event = FraudDomainEvent(
            event_type=EventType.TRANSACTION_SCORED,
            tenant_id=sub.tenant_id,
            payload={"test": True, "ping": "pong"},
        )
        delivery_res = await run_in_threadpool(bus.dispatcher.dispatch, sub, test_event)
        counter: Counter | None = getattr(request.app.state, "webhook_dispatches_counter", None)
        if counter is not None:
            counter.labels(status=delivery_res.status.value, tenant_id=sub.tenant_id).inc()

        dlq_gauge: Gauge | None = getattr(request.app.state, "webhook_dlq_size_gauge", None)
        if dlq_gauge is not None:
            dlq_gauge.labels(tenant_id=sub.tenant_id).set(bus.dispatcher.dlq.size)

        return WebhookTestDeliveryResponse(
            delivery_id=delivery_res.delivery_id,
            subscription_id=delivery_res.subscription_id,
            status=delivery_res.status.value,
            status_code=delivery_res.status_code,
            error_message=delivery_res.error_message,
            attempt_count=delivery_res.attempt_count,
            duration_seconds=delivery_res.duration_seconds,
        )

    @application.get(
        "/v1/challenges",
        response_model=ChallengeListResponse,
        tags=["challenges"],
    )
    async def list_challenges(
        request: Request,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> ChallengeListResponse:
        """List active and historical step-up challenge sessions."""
        mgr: ChallengeManager | None = getattr(request.app.state, "challenge_manager", None)
        if mgr is None:
            return ChallengeListResponse(total_count=0, challenges=[])
        sessions = mgr.store.list_sessions(tenant_id=tenant_id, limit=limit)
        return ChallengeListResponse(
            total_count=len(sessions),
            challenges=[
                ChallengeSessionResponse(
                    challenge_id=s.challenge_id,
                    transaction_id=s.transaction_id,
                    user_id=s.user_id,
                    tenant_id=s.tenant_id,
                    method=s.method.value,
                    target_masked=s.target_masked,
                    attempts_count=s.attempts_count,
                    max_attempts=s.max_attempts,
                    status=s.status.value,
                    created_at=s.created_at,
                    expires_at=s.expires_at,
                    verified_at=s.verified_at,
                    metadata=s.metadata,
                )
                for s in sessions
            ],
        )

    @application.post(
        "/v1/challenges",
        response_model=ChallengeSessionResponse,
        status_code=201,
        responses={
            400: {"description": "Invalid challenge parameters."},
            429: {"description": "User is locked out."},
        },
        tags=["challenges"],
    )
    async def create_challenge_endpoint(
        payload: ChallengeCreateRequest,
        request: Request,
    ) -> ChallengeSessionResponse | JSONResponse:
        """Create a new step-up friction challenge session."""
        mgr: ChallengeManager | None = getattr(request.app.state, "challenge_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChallengeManager not initialized"}
            )

        try:
            method_enum = ChallengeMethod(payload.method)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Unsupported challenge method '{payload.method}'"},
            )

        try:
            session, _ = mgr.create_challenge(
                transaction_id=payload.transaction_id,
                user_id=payload.user_id,
                tenant_id=payload.tenant_id,
                destination=payload.destination,
                method=method_enum,
                metadata=payload.metadata,
            )
        except ChallengeLockedOutError as exc:
            return JSONResponse(status_code=429, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        issued_counter: Counter | None = getattr(
            request.app.state, "challenges_issued_counter", None
        )
        if issued_counter is not None:
            issued_counter.labels(tenant_id=session.tenant_id, method=session.method.value).inc()

        return ChallengeSessionResponse(
            challenge_id=session.challenge_id,
            transaction_id=session.transaction_id,
            user_id=session.user_id,
            tenant_id=session.tenant_id,
            method=session.method.value,
            target_masked=session.target_masked,
            attempts_count=session.attempts_count,
            max_attempts=session.max_attempts,
            status=session.status.value,
            created_at=session.created_at,
            expires_at=session.expires_at,
            verified_at=session.verified_at,
            metadata=session.metadata,
        )

    @application.get(
        "/v1/challenges/{challenge_id}",
        response_model=ChallengeSessionResponse,
        responses={
            404: {"description": "Challenge session not found."},
        },
        tags=["challenges"],
    )
    async def get_challenge_endpoint(
        challenge_id: str,
        request: Request,
    ) -> ChallengeSessionResponse | JSONResponse:
        """Retrieve the status and masked destination of a challenge session."""
        mgr: ChallengeManager | None = getattr(request.app.state, "challenge_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChallengeManager not initialized"}
            )
        session = mgr.get_session(challenge_id)
        if session is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Challenge session '{challenge_id}' not found"},
            )

        return ChallengeSessionResponse(
            challenge_id=session.challenge_id,
            transaction_id=session.transaction_id,
            user_id=session.user_id,
            tenant_id=session.tenant_id,
            method=session.method.value,
            target_masked=session.target_masked,
            attempts_count=session.attempts_count,
            max_attempts=session.max_attempts,
            status=session.status.value,
            created_at=session.created_at,
            expires_at=session.expires_at,
            verified_at=session.verified_at,
            metadata=session.metadata,
        )

    @application.post(
        "/v1/challenges/{challenge_id}/verify",
        response_model=ChallengeSessionResponse,
        responses={
            400: {"description": "Invalid token or inactive session."},
            404: {"description": "Challenge session not found."},
            410: {"description": "Challenge has expired."},
            429: {"description": "Max attempts exceeded or user locked out."},
        },
        tags=["challenges"],
    )
    async def verify_challenge_endpoint(
        challenge_id: str,
        payload: ChallengeVerifyRequest,
        request: Request,
    ) -> ChallengeSessionResponse | JSONResponse:
        """Verify candidate OTP token for an active challenge session."""
        mgr: ChallengeManager | None = getattr(request.app.state, "challenge_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChallengeManager not initialized"}
            )

        failed_counter: Counter | None = getattr(
            request.app.state, "challenges_failed_counter", None
        )
        verified_counter: Counter | None = getattr(
            request.app.state, "challenges_verified_counter", None
        )

        try:
            session = mgr.verify_challenge(challenge_id, payload.token)
            if verified_counter is not None:
                verified_counter.labels(
                    tenant_id=session.tenant_id, method=session.method.value
                ).inc()
            return ChallengeSessionResponse(
                challenge_id=session.challenge_id,
                transaction_id=session.transaction_id,
                user_id=session.user_id,
                tenant_id=session.tenant_id,
                method=session.method.value,
                target_masked=session.target_masked,
                attempts_count=session.attempts_count,
                max_attempts=session.max_attempts,
                status=session.status.value,
                created_at=session.created_at,
                expires_at=session.expires_at,
                verified_at=session.verified_at,
                metadata=session.metadata,
            )
        except ChallengeSessionNotFoundError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Challenge session '{challenge_id}' not found"},
            )
        except ChallengeExpiredError as exc:
            if failed_counter is not None:
                failed_counter.labels(tenant_id="unknown", method="unknown", reason="expired").inc()
            return JSONResponse(status_code=410, content={"detail": str(exc)})
        except (ChallengeMaxAttemptsExceededError, ChallengeLockedOutError) as exc:
            if failed_counter is not None:
                failed_counter.labels(
                    tenant_id="unknown", method="unknown", reason="locked_out"
                ).inc()
            return JSONResponse(status_code=429, content={"detail": str(exc)})
        except InvalidChallengeTokenError as exc:
            if failed_counter is not None:
                failed_counter.labels(
                    tenant_id="unknown", method="unknown", reason="invalid_token"
                ).inc()
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        except ChallengeError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.post(
        "/v1/challenges/{challenge_id}/resend",
        response_model=ChallengeSessionResponse,
        responses={
            400: {"description": "Cannot resend challenge."},
            404: {"description": "Challenge session not found."},
            429: {"description": "Cooldown rate limit active."},
        },
        tags=["challenges"],
    )
    async def resend_challenge_endpoint(
        challenge_id: str,
        payload: ChallengeResendRequest,
        request: Request,
    ) -> ChallengeSessionResponse | JSONResponse:
        """Request a fresh OTP token subject to cooldown rate-limiting."""
        mgr: ChallengeManager | None = getattr(request.app.state, "challenge_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChallengeManager not initialized"}
            )

        try:
            session, _ = mgr.resend_challenge(challenge_id, destination=payload.destination)
            return ChallengeSessionResponse(
                challenge_id=session.challenge_id,
                transaction_id=session.transaction_id,
                user_id=session.user_id,
                tenant_id=session.tenant_id,
                method=session.method.value,
                target_masked=session.target_masked,
                attempts_count=session.attempts_count,
                max_attempts=session.max_attempts,
                status=session.status.value,
                created_at=session.created_at,
                expires_at=session.expires_at,
                verified_at=session.verified_at,
                metadata=session.metadata,
            )
        except ChallengeSessionNotFoundError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Challenge session '{challenge_id}' not found"},
            )
        except RateLimitExceededError as exc:
            return JSONResponse(status_code=429, content={"detail": str(exc)})
        except ChallengeError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.delete(
        "/v1/challenges/{challenge_id}",
        responses={
            404: {"description": "Challenge session not found."},
        },
        tags=["challenges"],
    )
    async def cancel_challenge_endpoint(
        challenge_id: str,
        request: Request,
    ) -> JSONResponse:
        """Cancel a pending challenge session."""
        mgr: ChallengeManager | None = getattr(request.app.state, "challenge_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChallengeManager not initialized"}
            )
        try:
            mgr.cancel_challenge(challenge_id, reason="Cancelled via API")
            return JSONResponse(
                status_code=200,
                content={"detail": f"Challenge '{challenge_id}' cancelled"},
            )
        except ChallengeSessionNotFoundError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Challenge session '{challenge_id}' not found"},
            )

    def _case_to_response(case: FraudCase) -> FraudCaseResponse:
        return FraudCaseResponse(
            case_id=case.case_id,
            transaction_id=case.transaction_id,
            tenant_id=case.tenant_id,
            assigned_analyst=case.assigned_analyst,
            status=case.status.value,
            priority=case.priority.value,
            fraud_score=case.fraud_score,
            amount=case.amount,
            currency=case.currency,
            disposition=case.disposition.value,
            notes=[
                CaseNoteResponse(
                    note_id=n.note_id,
                    author=n.author,
                    text=n.text,
                    timestamp=n.timestamp,
                )
                for n in case.notes
            ],
            audit_trail=list(case.audit_trail),
            created_at=case.created_at,
            updated_at=case.updated_at,
            sla_deadline_hours=case.sla_deadline_hours,
            sla_expires_at=case.sla_expires_at,
            is_sla_breached=case.is_sla_breached,
            resolved_at=case.resolved_at,
            metadata=dict(case.metadata),
        )

    def _evidence_to_response(pkg: DisputeEvidencePackage) -> DisputeEvidenceResponse:
        return DisputeEvidenceResponse(
            package_id=pkg.package_id,
            case_id=pkg.case_id,
            transaction_id=pkg.transaction_id,
            tenant_id=pkg.tenant_id,
            created_at=pkg.created_at,
            evidence_items=dict(pkg.evidence_items),
            device_fingerprint=pkg.device_fingerprint,
            geolocation_data=pkg.geolocation_data,
            challenge_verification=pkg.challenge_verification,
            merchant_profile=pkg.merchant_profile,
            sha256_fingerprint=pkg.sha256_fingerprint,
        )

    @application.get(
        "/v1/cases/summary",
        response_model=CaseSummaryResponse,
        tags=["cases"],
    )
    async def case_summary_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> CaseSummaryResponse | JSONResponse:
        """Retrieve aggregated statistics across all investigation cases."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})
        summary = mgr.get_summary(tenant_id=tenant_id)
        return CaseSummaryResponse(
            total_cases=summary["total_cases"],
            by_status=summary["by_status"],
            by_priority=summary["by_priority"],
            sla_breached_count=summary["sla_breached_count"],
        )

    @application.get(
        "/v1/cases",
        response_model=CaseListResponse,
        tags=["cases"],
    )
    async def list_cases_endpoint(
        request: Request,
        tenant_id: str | None = None,
        status: str | None = None,
        priority: str | None = None,
        assigned_analyst: str | None = None,
        sla_breached_only: bool = False,
        limit: int = 100,
    ) -> CaseListResponse | JSONResponse:
        """Query and filter fraud cases with multi-criteria search."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return CaseListResponse(total_count=0, cases=[])

        status_enum = None
        if status:
            try:
                status_enum = CaseStatus(status)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Invalid case status '{status}'"},
                )

        prio_enum = None
        if priority:
            try:
                prio_enum = CasePriority(priority)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Invalid case priority '{priority}'"},
                )

        cases = mgr.store.list_cases(
            tenant_id=tenant_id,
            status=status_enum,
            priority=prio_enum,
            assigned_analyst=assigned_analyst,
            sla_breached_only=sla_breached_only,
            limit=limit,
        )
        return CaseListResponse(
            total_count=len(cases),
            cases=[_case_to_response(c) for c in cases],
        )

    @application.post(
        "/v1/cases",
        response_model=FraudCaseResponse,
        status_code=201,
        responses={
            400: {"description": "Invalid case parameters."},
        },
        tags=["cases"],
    )
    async def create_case_endpoint(
        payload: CaseCreateRequest,
        request: Request,
    ) -> FraudCaseResponse | JSONResponse:
        """Create a new manual or automated fraud investigation case."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        prio_enum = None
        if payload.priority:
            try:
                prio_enum = CasePriority(payload.priority)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Invalid case priority '{payload.priority}'"},
                )

        try:
            case = mgr.create_case(
                transaction_id=payload.transaction_id,
                fraud_score=payload.fraud_score,
                amount=payload.amount,
                currency=payload.currency,
                tenant_id=payload.tenant_id,
                priority=prio_enum,
                sla_deadline_hours=payload.sla_deadline_hours,
                metadata=payload.metadata,
                auto_assign=payload.auto_assign,
            )
        except CaseValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        cases_counter: Counter | None = getattr(request.app.state, "cases_created_counter", None)
        if cases_counter is not None:
            cases_counter.labels(tenant_id=case.tenant_id, priority=case.priority.value).inc()

        return _case_to_response(case)

    @application.get(
        "/v1/cases/{case_id}",
        response_model=FraudCaseResponse,
        responses={
            404: {"description": "Case not found."},
        },
        tags=["cases"],
    )
    async def get_case_endpoint(
        case_id: str,
        request: Request,
    ) -> FraudCaseResponse | JSONResponse:
        """Retrieve full details, notes, and audit trail of a fraud case."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        try:
            case = mgr.get_case(case_id)
            return _case_to_response(case)
        except CaseNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.patch(
        "/v1/cases/{case_id}",
        response_model=FraudCaseResponse,
        responses={
            400: {"description": "Invalid transition or assignment."},
            404: {"description": "Case not found."},
        },
        tags=["cases"],
    )
    async def update_case_endpoint(
        case_id: str,
        payload: CaseUpdateRequest,
        request: Request,
    ) -> FraudCaseResponse | JSONResponse:
        """Update case assignment, status, or priority."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        try:
            case = mgr.get_case(case_id)
            if payload.assigned_analyst is not None:
                case = mgr.assign_case(case_id, payload.assigned_analyst, actor=payload.actor)
            if payload.status is not None:
                try:
                    new_st = CaseStatus(payload.status)
                    case = mgr.update_status(
                        case_id, new_st, actor=payload.actor, reason=payload.reason
                    )
                except ValueError:
                    return JSONResponse(
                        status_code=400,
                        content={"detail": f"Invalid status '{payload.status}'"},
                    )
            if payload.priority is not None:
                try:
                    case.priority = CasePriority(payload.priority)
                    case.add_audit_entry(
                        action="priority_changed",
                        actor=payload.actor,
                        details={"new_priority": case.priority.value, "reason": payload.reason},
                    )
                    mgr.store.put(case)
                except ValueError:
                    return JSONResponse(
                        status_code=400,
                        content={"detail": f"Invalid priority '{payload.priority}'"},
                    )
            return _case_to_response(case)
        except CaseNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (InvalidCaseStateTransitionError, CaseAssignmentError, CaseValidationError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.post(
        "/v1/cases/{case_id}/notes",
        response_model=CaseNoteResponse,
        status_code=201,
        responses={
            400: {"description": "Invalid note content."},
            404: {"description": "Case not found."},
        },
        tags=["cases"],
    )
    async def add_case_note_endpoint(
        case_id: str,
        payload: CaseNoteRequest,
        request: Request,
    ) -> CaseNoteResponse | JSONResponse:
        """Append an investigation finding note to a fraud case."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        try:
            note = mgr.add_note(case_id, author=payload.author, text=payload.text)
            return CaseNoteResponse(
                note_id=note.note_id,
                author=note.author,
                text=note.text,
                timestamp=note.timestamp,
            )
        except CaseNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except CaseValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.post(
        "/v1/cases/{case_id}/resolve",
        response_model=FraudCaseResponse,
        responses={
            400: {"description": "Invalid disposition."},
            404: {"description": "Case not found."},
        },
        tags=["cases"],
    )
    async def resolve_case_endpoint(
        case_id: str,
        payload: CaseResolveRequest,
        request: Request,
    ) -> FraudCaseResponse | JSONResponse:
        """Resolve a fraud case with a final disposition and conclusion notes."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        try:
            disp_enum = CaseDisposition(payload.disposition)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid disposition '{payload.disposition}'"},
            )

        try:
            case = mgr.resolve_case(
                case_id,
                disposition=disp_enum,
                actor=payload.actor,
                notes=payload.notes,
            )
            resolved_counter: Counter | None = getattr(
                request.app.state, "cases_resolved_counter", None
            )
            if resolved_counter is not None:
                resolved_counter.labels(
                    tenant_id=case.tenant_id, disposition=case.disposition.value
                ).inc()

            return _case_to_response(case)
        except CaseNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (CaseValidationError, InvalidCaseStateTransitionError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.post(
        "/v1/cases/{case_id}/evidence",
        response_model=DisputeEvidenceResponse,
        status_code=201,
        responses={
            400: {"description": "Evidence packaging failed."},
            404: {"description": "Case not found."},
        },
        tags=["cases"],
    )
    async def generate_evidence_endpoint(
        case_id: str,
        payload: CaseEvidenceRequest,
        request: Request,
    ) -> DisputeEvidenceResponse | JSONResponse:
        """Generate and fingerprint a tamper-evident dispute evidence dossier."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        try:
            pkg = mgr.generate_evidence_package(
                case_id=case_id,
                transaction_data=payload.transaction_data,
                device_data=payload.device_data,
                geo_data=payload.geo_data,
                challenge_data=payload.challenge_data,
                merchant_data=payload.merchant_data,
                additional_evidence=payload.additional_evidence,
                actor=payload.actor,
            )
            ev_counter: Counter | None = getattr(
                request.app.state, "evidence_packages_counter", None
            )
            if ev_counter is not None:
                ev_counter.labels(tenant_id=pkg.tenant_id).inc()

            return _evidence_to_response(pkg)
        except CaseNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except EvidencePackagingError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.get(
        "/v1/cases/{case_id}/evidence",
        response_model=list[DisputeEvidenceResponse],
        responses={
            404: {"description": "Case not found."},
        },
        tags=["cases"],
    )
    async def list_evidence_endpoint(
        case_id: str,
        request: Request,
    ) -> list[DisputeEvidenceResponse] | JSONResponse:
        """List all compiled dispute evidence packages for a case."""
        mgr: CaseManager | None = getattr(request.app.state, "case_manager", None)
        if mgr is None:
            return JSONResponse(status_code=500, content={"detail": "CaseManager not initialized"})

        try:
            mgr.get_case(case_id)
            packages = mgr.store.list_evidence_packages(case_id)
            return [_evidence_to_response(p) for p in packages]
        except CaseNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.get(
        "/v1/chargebacks/summary",
        response_model=ChargebackSummaryResponse,
        tags=["chargebacks"],
    )
    async def chargeback_summary_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> ChargebackSummaryResponse | JSONResponse:
        """Retrieve aggregated portfolio statistics across all scheme disputes."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChargebackManager not initialized"}
            )
        summary = mgr.get_summary(tenant_id=tenant_id)
        return ChargebackSummaryResponse(
            total_disputes=summary["total_disputes"],
            total_disputed_amount=summary["total_disputed_amount"],
            by_stage=summary["by_stage"],
            by_scheme=summary["by_scheme"],
            by_category=summary["by_category"],
            expired_count=summary["expired_count"],
            liability_shift_proven_count=summary["liability_shift_proven_count"],
            high_winnability_count=summary["high_winnability_count"],
        )

    @application.get(
        "/v1/chargebacks",
        response_model=ChargebackListResponse,
        tags=["chargebacks"],
    )
    async def list_chargebacks_endpoint(
        request: Request,
        tenant_id: str | None = None,
        scheme: str | None = None,
        stage: str | None = None,
        category: str | None = None,
        expired_only: bool = False,
        limit: int = 100,
    ) -> ChargebackListResponse | JSONResponse:
        """Query and filter card scheme chargebacks with multi-criteria search."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return ChargebackListResponse(total_count=0, disputes=[])

        scheme_enum = None
        if scheme:
            try:
                scheme_enum = CardScheme(scheme.lower())
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Invalid card scheme '{scheme}'"},
                )

        stage_enum = None
        if stage:
            try:
                stage_enum = ChargebackStage(stage.lower())
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Invalid chargeback stage '{stage}'"},
                )

        category_enum = None
        if category:
            try:
                category_enum = ChargebackCategory(category.lower())
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Invalid chargeback category '{category}'"},
                )

        disputes = mgr.store.list_disputes(
            tenant_id=tenant_id,
            scheme=scheme_enum,
            stage=stage_enum,
            category=category_enum,
            expired_only=expired_only,
            limit=limit,
        )
        return ChargebackListResponse(
            total_count=len(disputes),
            disputes=[_dispute_to_response(d) for d in disputes],
        )

    @application.post(
        "/v1/chargebacks",
        response_model=ChargebackDisputeResponse,
        status_code=201,
        responses={
            400: {"description": "Invalid chargeback parameters."},
            500: {"description": "ChargebackManager not initialized."},
        },
        tags=["chargebacks"],
    )
    async def ingest_chargeback_endpoint(
        request: Request,
        payload: ChargebackIngestRequest,
    ) -> ChargebackDisputeResponse | JSONResponse:
        """Ingest, evaluate, and index an incoming scheme chargeback dispute."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChargebackManager not initialized"}
            )

        try:
            scheme_enum = CardScheme(payload.scheme.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid card scheme '{payload.scheme}'"},
            )

        try:
            dispute = mgr.ingest_chargeback(
                transaction_id=payload.transaction_id,
                scheme=scheme_enum,
                reason_code=payload.reason_code,
                disputed_amount=payload.disputed_amount,
                currency=payload.currency,
                tenant_id=payload.tenant_id,
                scheme_dispute_id=payload.scheme_dispute_id,
                filing_date=payload.filing_date,
                response_deadline=payload.response_deadline,
                metadata=payload.metadata,
                auto_evaluate=payload.auto_evaluate,
                transaction_context=payload.transaction_context,
                challenge_session=payload.challenge_session,
                prior_customer_transactions=payload.prior_customer_transactions,
                evidence_package=payload.evidence_package,
            )
            rcv_counter = getattr(request.app.state, "chargebacks_received_counter", None)
            if rcv_counter is not None:
                rcv_counter.labels(
                    tenant_id=dispute.tenant_id,
                    scheme=dispute.scheme.value,
                    category=dispute.category.value,
                ).inc()
            exp_gauge = getattr(request.app.state, "chargeback_exposure_gauge", None)
            if exp_gauge is not None:
                summary = mgr.get_summary(tenant_id=dispute.tenant_id)
                exp_gauge.labels(tenant_id=dispute.tenant_id).set(summary["total_disputed_amount"])
            return _dispute_to_response(dispute)
        except DisputeValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.post(
        "/v1/chargebacks/webhook",
        response_model=ChargebackDisputeResponse,
        status_code=201,
        responses={
            400: {"description": "Invalid webhook payload."},
            500: {"description": "ChargebackManager not initialized."},
        },
        tags=["chargebacks"],
    )
    async def chargeback_webhook_endpoint(
        request: Request,
        payload: ChargebackWebhookRequest,
    ) -> ChargebackDisputeResponse | JSONResponse:
        """Process inbound payment gateway/scheme chargeback webhook event."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChargebackManager not initialized"}
            )

        try:
            scheme_enum = CardScheme(payload.scheme.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid card scheme '{payload.scheme}'"},
            )

        try:
            meta = dict(payload.metadata)
            meta["webhook_event_type"] = payload.event_type
            dispute = mgr.ingest_chargeback(
                transaction_id=payload.transaction_id,
                scheme=scheme_enum,
                reason_code=payload.reason_code,
                disputed_amount=payload.amount,
                currency=payload.currency,
                tenant_id=payload.tenant_id,
                scheme_dispute_id=payload.scheme_dispute_id,
                filing_date=payload.filing_date,
                response_deadline=payload.response_deadline,
                metadata=meta,
                auto_evaluate=True,
            )
            rcv_counter = getattr(request.app.state, "chargebacks_received_counter", None)
            if rcv_counter is not None:
                rcv_counter.labels(
                    tenant_id=dispute.tenant_id,
                    scheme=dispute.scheme.value,
                    category=dispute.category.value,
                ).inc()
            exp_gauge = getattr(request.app.state, "chargeback_exposure_gauge", None)
            if exp_gauge is not None:
                summary = mgr.get_summary(tenant_id=dispute.tenant_id)
                exp_gauge.labels(tenant_id=dispute.tenant_id).set(summary["total_disputed_amount"])
            return _dispute_to_response(dispute)
        except DisputeValidationError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.get(
        "/v1/chargebacks/{dispute_id}",
        response_model=ChargebackDisputeResponse,
        responses={
            404: {"description": "Chargeback dispute not found."},
            500: {"description": "ChargebackManager not initialized."},
        },
        tags=["chargebacks"],
    )
    async def get_chargeback_endpoint(
        dispute_id: str,
        request: Request,
    ) -> ChargebackDisputeResponse | JSONResponse:
        """Retrieve full dispute record including audit trail and representment status."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChargebackManager not initialized"}
            )

        try:
            dispute = mgr.get_dispute(dispute_id)
            return _dispute_to_response(dispute)
        except DisputeNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})

    @application.post(
        "/v1/chargebacks/{dispute_id}/represent",
        response_model=ChargebackDisputeResponse,
        responses={
            400: {"description": "Dispute cannot be represented."},
            404: {"description": "Chargeback dispute not found."},
            500: {"description": "ChargebackManager not initialized."},
        },
        tags=["chargebacks"],
    )
    async def represent_chargeback_endpoint(
        dispute_id: str,
        request: Request,
        payload: ChargebackRepresentRequest,
    ) -> ChargebackDisputeResponse | JSONResponse:
        """Submit representment package and defense evidence to card network."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChargebackManager not initialized"}
            )

        try:
            dispute = mgr.represent_dispute(
                dispute_id=dispute_id,
                package_id=payload.package_id,
                evidence_fingerprint=payload.evidence_fingerprint,
                notes=payload.notes,
                actor=payload.actor,
            )
            rep_counter = getattr(request.app.state, "chargebacks_represented_counter", None)
            if rep_counter is not None:
                rep_counter.labels(
                    tenant_id=dispute.tenant_id,
                    scheme=dispute.scheme.value,
                ).inc()
            return _dispute_to_response(dispute)
        except DisputeNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (InvalidDisputeStateTransitionError, DisputeValidationError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    @application.post(
        "/v1/chargebacks/{dispute_id}/resolve",
        response_model=ChargebackDisputeResponse,
        responses={
            400: {"description": "Invalid outcome or illegal resolution transition."},
            404: {"description": "Chargeback dispute not found."},
            500: {"description": "ChargebackManager not initialized."},
        },
        tags=["chargebacks"],
    )
    async def resolve_chargeback_endpoint(
        dispute_id: str,
        request: Request,
        payload: ChargebackResolveRequest,
    ) -> ChargebackDisputeResponse | JSONResponse:
        """Finalize dispute with terminal outcome and forward realized label to feedback engine."""
        mgr: ChargebackManager | None = getattr(request.app.state, "chargeback_manager", None)
        if mgr is None:
            return JSONResponse(
                status_code=500, content={"detail": "ChargebackManager not initialized"}
            )

        try:
            outcome_enum = ChargebackStage(payload.outcome.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid resolution outcome '{payload.outcome}'"},
            )

        try:
            dispute = mgr.resolve_dispute(
                dispute_id=dispute_id,
                outcome=outcome_enum,
                actor=payload.actor,
                notes=payload.notes,
            )
            if outcome_enum == ChargebackStage.RESOLVED_WON:
                won_counter = getattr(request.app.state, "chargebacks_won_counter", None)
                if won_counter is not None:
                    won_counter.labels(
                        tenant_id=dispute.tenant_id,
                        scheme=dispute.scheme.value,
                    ).inc()
            else:
                lost_counter = getattr(request.app.state, "chargebacks_lost_counter", None)
                if lost_counter is not None:
                    lost_counter.labels(
                        tenant_id=dispute.tenant_id,
                        scheme=dispute.scheme.value,
                    ).inc()

            label_store = getattr(request.app.state, "label_store", None)
            if label_store is not None:
                try:
                    mgr.publish_feedback_label(dispute.dispute_id, label_store=label_store)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to publish feedback label for dispute %s: %s",
                        dispute_id,
                        exc,
                    )

            exp_gauge = getattr(request.app.state, "chargeback_exposure_gauge", None)
            if exp_gauge is not None:
                summary = mgr.get_summary(tenant_id=dispute.tenant_id)
                exp_gauge.labels(tenant_id=dispute.tenant_id).set(summary["total_disputed_amount"])

            return _dispute_to_response(dispute)
        except DisputeNotFoundError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except (InvalidDisputeStateTransitionError, DisputeValidationError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

    # =========================================================================
    # Phase 47: Account Takeover (ATO) & Credential Stuffing Defense Endpoints
    # =========================================================================

    @application.post(
        "/v1/ato/login",
        response_model=AtoAssessmentResponse,
        responses={
            400: {"description": "Invalid authentication event data."},
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_login_endpoint(
        request: Request,
        payload: AtoLoginRequest,
    ) -> AtoAssessmentResponse | JSONResponse:
        """Ingest authentication attempt and evaluate Account Takeover risk."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        try:
            outcome_enum = LoginOutcome(payload.outcome.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid login outcome '{payload.outcome}'"},
            )

        event = LoginEvent(
            user_id=payload.user_id,
            tenant_id=payload.tenant_id,
            ip_address=payload.ip_address,
            outcome=outcome_enum,
            device_fingerprint=payload.device_fingerprint,
            latitude=payload.latitude,
            longitude=payload.longitude,
            user_agent=payload.user_agent,
        )

        assessment = engine.evaluate_attempt(event, action_type="login")

        counter = getattr(request.app.state, "ato_login_attempts_counter", None)
        if counter is not None:
            counter.labels(
                tenant_id=assessment.tenant_id,
                outcome=outcome_enum.value,
                action=assessment.recommended_action.value,
            ).inc()

        if assessment.quarantined:
            q_counter = getattr(request.app.state, "ato_quarantines_counter", None)
            if q_counter is not None:
                q_counter.labels(tenant_id=assessment.tenant_id).inc()

        return _assessment_to_response(assessment)

    @application.post(
        "/v1/ato/evaluate",
        response_model=AtoAssessmentResponse,
        responses={
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_evaluate_endpoint(
        request: Request,
        payload: AtoEvaluateRequest,
    ) -> AtoAssessmentResponse | JSONResponse:
        """Evaluate a transactional action or session context for ATO compromise."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        event = LoginEvent(
            user_id=payload.user_id,
            tenant_id=payload.tenant_id,
            ip_address=payload.ip_address,
            outcome=LoginOutcome.SUCCESS,
            device_fingerprint=payload.device_fingerprint,
            latitude=payload.latitude,
            longitude=payload.longitude,
        )

        assessment = engine.evaluate_attempt(
            event,
            action_type=payload.action_type,
            transaction_amount=payload.transaction_amount,
        )

        counter = getattr(request.app.state, "ato_evaluations_counter", None)
        if counter is not None:
            counter.labels(
                tenant_id=assessment.tenant_id,
                action=assessment.recommended_action.value,
            ).inc()

        if assessment.quarantined:
            q_counter = getattr(request.app.state, "ato_quarantines_counter", None)
            if q_counter is not None:
                q_counter.labels(tenant_id=assessment.tenant_id).inc()

        return _assessment_to_response(assessment)

    @application.get(
        "/v1/ato/accounts/{user_id}",
        response_model=AtoProfileResponse,
        responses={
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_get_profile_endpoint(
        user_id: str,
        request: Request,
    ) -> AtoProfileResponse | JSONResponse:
        """Retrieve user baseline account profile, known devices, and security status."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        profile = engine.profile_tracker.get_or_create_profile(user_id)
        return _profile_to_response(profile)

    @application.post(
        "/v1/ato/accounts/{user_id}/mutations",
        response_model=AtoMutationResponse,
        responses={
            400: {"description": "Invalid mutation type."},
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_record_mutation_endpoint(
        user_id: str,
        payload: AtoMutationRequest,
        request: Request,
    ) -> AtoMutationResponse | JSONResponse:
        """Record a sensitive profile change (password, email, MFA) for takeover surveillance."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        try:
            m_type = AccountMutationType(payload.mutation_type.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid mutation type '{payload.mutation_type}'"},
            )

        record = AccountMutationRecord(
            mutation_type=m_type,
            channel=payload.channel,
            metadata=payload.metadata,
        )
        engine.profile_tracker.record_mutation(user_id, record)
        return AtoMutationResponse(
            status="recorded", user_id=user_id, mutation_id=record.mutation_id
        )

    @application.post(
        "/v1/ato/accounts/{user_id}/quarantine",
        response_model=AtoActionStatusResponse,
        responses={
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_quarantine_account_endpoint(
        user_id: str,
        payload: AtoQuarantineRequest,
        request: Request,
    ) -> AtoActionStatusResponse | JSONResponse:
        """Administratively place an account under quarantine."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        engine.quarantine_account(user_id, reason=payload.reason, tenant_id=payload.tenant_id)
        q_counter = getattr(request.app.state, "ato_quarantines_counter", None)
        if q_counter is not None:
            q_counter.labels(tenant_id=payload.tenant_id).inc()

        return AtoActionStatusResponse(status="quarantined", user_id=user_id, reason=payload.reason)

    @application.post(
        "/v1/ato/accounts/{user_id}/release",
        response_model=AtoActionStatusResponse,
        responses={
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_release_account_endpoint(
        user_id: str,
        payload: AtoReleaseRequest,
        request: Request,
    ) -> AtoActionStatusResponse | JSONResponse:
        """Administratively release an account from quarantine."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        engine.release_account(user_id, reason=payload.reason, tenant_id=payload.tenant_id)
        return AtoActionStatusResponse(status="released", user_id=user_id, reason=payload.reason)

    @application.get(
        "/v1/ato/assessments",
        response_model=AtoAssessmentListResponse,
        responses={
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_list_assessments_endpoint(
        request: Request,
        user_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> AtoAssessmentListResponse | JSONResponse:
        """Query and list recent ATO risk assessments."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        if user_id:
            assessments = engine.store.get_user_assessments(user_id, limit=limit)
        else:
            assessments = engine.store.list_assessments(tenant_id=tenant_id, limit=limit)

        return AtoAssessmentListResponse(
            total_count=len(assessments),
            assessments=[_assessment_to_response(a) for a in assessments],
        )

    @application.get(
        "/v1/ato/assessments/{assessment_id}",
        response_model=AtoAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "AtoEngine not initialized."},
        },
        tags=["ato"],
    )
    async def ato_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> AtoAssessmentResponse | JSONResponse:
        """Retrieve details of a single ATO assessment by ID."""
        engine: AtoEngine | None = getattr(request.app.state, "ato_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AtoEngine not initialized"})

        assessment = engine.store.get_assessment(assessment_id)
        if assessment is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"ATO assessment '{assessment_id}' not found"},
            )
        return _assessment_to_response(assessment)

    # -------------------------------------------------------------------------
    # Phase 48: Anti-Money Laundering (AML) & Regulatory SAR Endpoints
    # -------------------------------------------------------------------------

    @application.post(
        "/v1/aml/transactions/monitor",
        response_model=AmlAssessmentResponse,
        responses={
            400: {"description": "Invalid transaction direction or parameters."},
            500: {"description": "AmlEngine not initialized."},
        },
        tags=["aml"],
    )
    async def aml_monitor_transaction_endpoint(
        payload: AmlMonitorRequest,
        request: Request,
    ) -> AmlAssessmentResponse | JSONResponse:
        """Monitor financial transaction for AML typologies, structuring, and sanctions hits."""
        engine: AmlEngine | None = getattr(request.app.state, "aml_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AmlEngine not initialized"})

        try:
            direction_enum = TransactionDirection(payload.direction.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid direction '{payload.direction}'"},
            )

        event = AmlTransactionEvent(
            transaction_id=payload.transaction_id,
            user_id=payload.user_id,
            amount=payload.amount,
            currency=payload.currency,
            direction=direction_enum,
            counterparty_id=payload.counterparty_id,
            country=payload.country,
            payment_method=payload.payment_method,
            tenant_id=payload.tenant_id,
            metadata=payload.metadata,
        )

        assessment = engine.evaluate_transaction(event, entity_name=payload.entity_name)

        tx_counter = getattr(request.app.state, "aml_transactions_counter", None)
        if tx_counter is not None:
            tx_counter.labels(
                tenant_id=assessment.tenant_id,
                action=assessment.recommended_action.value,
                risk_level=assessment.risk_level.value,
            ).inc()

        if assessment.alert is not None:
            alt_counter = getattr(request.app.state, "aml_alerts_counter", None)
            if alt_counter is not None:
                alt_counter.labels(
                    tenant_id=assessment.tenant_id,
                    typology=assessment.alert.typology.value,
                    risk_level=assessment.risk_level.value,
                ).inc()

        if AmlTypology.SANCTION_PEP_MATCH in assessment.triggered_typologies:
            s_counter = getattr(request.app.state, "aml_sanction_hits_counter", None)
            if s_counter is not None:
                s_counter.labels(tenant_id=assessment.tenant_id).inc()

        return _aml_assessment_to_response(assessment)

    @application.post(
        "/v1/aml/watchlist/screen",
        response_model=list[AmlWatchlistMatchResponse],
        responses={
            500: {"description": "AmlEngine not initialized."},
        },
        tags=["aml"],
    )
    async def aml_watchlist_screen_endpoint(
        payload: AmlWatchlistScreenRequest,
        request: Request,
    ) -> list[AmlWatchlistMatchResponse] | JSONResponse:
        """Screen entity name against registered OFAC, PEP, and law enforcement watchlists."""
        engine: AmlEngine | None = getattr(request.app.state, "aml_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AmlEngine not initialized"})

        matches = engine.screening_engine.screen_entity(
            name=payload.name,
            threshold=payload.threshold,
            country=payload.country,
        )
        return [
            AmlWatchlistMatchResponse(
                match_id=m.match_id,
                entity_name=m.entity_name,
                matched_entry=m.matched_entry.to_dict(),
                similarity_score=m.similarity_score,
                match_algorithm=m.match_algorithm,
                risk_level=m.risk_level.value,
                screened_at=m.screened_at.isoformat(),
            )
            for m in matches
        ]

    @application.post(
        "/v1/aml/watchlist/entries",
        responses={
            400: {"description": "Invalid watchlist type."},
            500: {"description": "AmlEngine not initialized."},
        },
        tags=["aml"],
    )
    async def aml_add_watchlist_entry_endpoint(
        payload: AmlWatchlistEntryRequest,
        request: Request,
    ) -> JSONResponse:
        """Register a new sanctions or PEP entity in the fuzzy screening watchlist."""
        engine: AmlEngine | None = getattr(request.app.state, "aml_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AmlEngine not initialized"})

        try:
            wl_type = WatchlistType(payload.watchlist_type.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid watchlist type '{payload.watchlist_type}'"},
            )

        entry = WatchlistEntry(
            name=payload.name,
            watchlist_type=wl_type,
            country=payload.country,
            aliases=tuple(payload.aliases),
            notes=payload.notes,
        )
        engine.screening_engine.add_entry(entry)
        return JSONResponse(
            status_code=201,
            content={"status": "created", "entry": entry.to_dict()},
        )

    @application.get(
        "/v1/aml/alerts",
        response_model=AmlAlertListResponse,
        responses={
            500: {"description": "AmlEngine not initialized."},
        },
        tags=["aml"],
    )
    async def aml_list_alerts_endpoint(
        request: Request,
        user_id: str | None = None,
        typology: str | None = None,
        risk_level: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> AmlAlertListResponse | JSONResponse:
        """Query recorded AML surveillance alerts."""
        engine: AmlEngine | None = getattr(request.app.state, "aml_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AmlEngine not initialized"})

        typ_enum = None
        if typology:
            with suppress(ValueError):
                typ_enum = AmlTypology(typology.lower())

        risk_enum = None
        if risk_level:
            with suppress(ValueError):
                risk_enum = AmlRiskLevel(risk_level.lower())

        alerts = engine.store.list_alerts(
            user_id=user_id,
            typology=typ_enum,
            risk_level=risk_enum,
            tenant_id=tenant_id,
            limit=limit,
        )
        return AmlAlertListResponse(
            total_count=len(alerts),
            alerts=[AmlAlertResponse(**a.to_dict()) for a in alerts],
        )

    @application.get(
        "/v1/aml/alerts/{alert_id}",
        response_model=AmlAlertResponse,
        responses={
            404: {"description": "AML alert not found."},
            500: {"description": "AmlEngine not initialized."},
        },
        tags=["aml"],
    )
    async def aml_get_alert_endpoint(
        alert_id: str,
        request: Request,
    ) -> AmlAlertResponse | JSONResponse:
        """Retrieve details of a single AML alert by ID."""
        engine: AmlEngine | None = getattr(request.app.state, "aml_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "AmlEngine not initialized"})

        alert = engine.store.get_alert(alert_id)
        if alert is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"AML alert '{alert_id}' not found"},
            )
        return AmlAlertResponse(**alert.to_dict())

    @application.post(
        "/v1/aml/sar/generate",
        response_model=AmlSarResponse,
        responses={
            500: {"description": "SarManager not initialized."},
        },
        tags=["aml"],
    )
    async def aml_generate_sar_endpoint(
        payload: AmlSarGenerateRequest,
        request: Request,
    ) -> AmlSarResponse | JSONResponse:
        """Compile a Suspicious Activity Report (SAR) regulatory dossier."""
        sar_mgr: SarManager | None = getattr(request.app.state, "sar_manager", None)
        if sar_mgr is None:
            return JSONResponse(status_code=500, content={"detail": "SarManager not initialized"})

        txs = [AmlTransactionEvent.from_dict(t) for t in payload.transactions]
        dossier = sar_mgr.generate_sar(
            user_id=payload.user_id,
            alert_ids=payload.alert_ids,
            suspect_name=payload.suspect_name,
            suspect_details=payload.suspect_details,
            transactions=txs,
            tenant_id=payload.tenant_id,
        )

        counter = getattr(request.app.state, "aml_sars_created_counter", None)
        if counter is not None:
            counter.labels(tenant_id=dossier.tenant_id).inc()

        return _aml_sar_to_response(dossier)

    @application.get(
        "/v1/aml/sar",
        response_model=AmlSarListResponse,
        responses={
            500: {"description": "SarManager not initialized."},
        },
        tags=["aml"],
    )
    async def aml_list_sars_endpoint(
        request: Request,
        user_id: str | None = None,
        status: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> AmlSarListResponse | JSONResponse:
        """Query SAR dossiers by user, filing status, or tenant."""
        sar_mgr: SarManager | None = getattr(request.app.state, "sar_manager", None)
        if sar_mgr is None:
            return JSONResponse(status_code=500, content={"detail": "SarManager not initialized"})

        status_enum = None
        if status:
            with suppress(ValueError):
                status_enum = SarStatus(status.lower())

        sars = sar_mgr.store.list_sars(
            user_id=user_id,
            status=status_enum,
            tenant_id=tenant_id,
            limit=limit,
        )
        return AmlSarListResponse(
            total_count=len(sars),
            sars=[_aml_sar_to_response(s) for s in sars],
        )

    @application.get(
        "/v1/aml/sar/{sar_id}",
        response_model=AmlSarResponse,
        responses={
            404: {"description": "SAR dossier not found."},
            500: {"description": "SarManager not initialized."},
        },
        tags=["aml"],
    )
    async def aml_get_sar_endpoint(
        sar_id: str,
        request: Request,
    ) -> AmlSarResponse | JSONResponse:
        """Retrieve a specific SAR regulatory filing dossier."""
        sar_mgr: SarManager | None = getattr(request.app.state, "sar_manager", None)
        if sar_mgr is None:
            return JSONResponse(status_code=500, content={"detail": "SarManager not initialized"})

        dossier = sar_mgr.store.get_sar(sar_id)
        if dossier is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"SAR dossier '{sar_id}' not found"},
            )
        return _aml_sar_to_response(dossier)

    @application.get(
        "/v1/aml/sar/{sar_id}/xml",
        response_model=None,
        responses={
            404: {"description": "SAR dossier not found."},
            500: {"description": "SarManager not initialized."},
        },
        tags=["aml"],
    )
    async def aml_get_sar_xml_endpoint(
        sar_id: str,
        request: Request,
    ) -> Response | JSONResponse:
        """Export SAR regulatory filing dossier in standard FinCEN BSA XML schema."""
        sar_mgr: SarManager | None = getattr(request.app.state, "sar_manager", None)
        if sar_mgr is None:
            return JSONResponse(status_code=500, content={"detail": "SarManager not initialized"})

        try:
            xml_content = sar_mgr.export_fincen_xml(sar_id)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"SAR dossier '{sar_id}' not found"},
            )
        return Response(content=xml_content, media_type="application/xml")

    @application.post(
        "/v1/aml/sar/{sar_id}/status",
        response_model=AmlSarResponse,
        responses={
            400: {"description": "Invalid status transition."},
            404: {"description": "SAR dossier not found."},
            500: {"description": "SarManager not initialized."},
        },
        tags=["aml"],
    )
    async def aml_update_sar_status_endpoint(
        sar_id: str,
        payload: AmlSarStatusUpdateRequest,
        request: Request,
    ) -> AmlSarResponse | JSONResponse:
        """Transition the review or regulatory filing status of a SAR dossier."""
        sar_mgr: SarManager | None = getattr(request.app.state, "sar_manager", None)
        if sar_mgr is None:
            return JSONResponse(status_code=500, content={"detail": "SarManager not initialized"})

        try:
            target_status = SarStatus(payload.new_status.lower())
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Invalid SAR status '{payload.new_status}'"},
            )

        try:
            updated = sar_mgr.transition_status(
                sar_id,
                target_status,
                notes=payload.notes,
                actor=payload.actor,
            )
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"SAR dossier '{sar_id}' not found"},
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        if target_status == SarStatus.FILED:
            counter = getattr(request.app.state, "aml_sars_filed_counter", None)
            if counter is not None:
                counter.labels(tenant_id=updated.tenant_id).inc()

        return _aml_sar_to_response(updated)

    @application.post(
        "/v1/sif/evaluate",
        response_model=SifAssessmentResponse,
        responses={
            500: {"description": "SyntheticIdentityEngine not initialized."},
        },
        tags=["synthetic_identity"],
    )
    async def sif_evaluate_endpoint(
        payload: SifEvaluateRequest,
        request: Request,
    ) -> SifAssessmentResponse | JSONResponse:
        """Evaluate an applicant credit profile for synthetic identity fraud."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500, content={"detail": "SyntheticIdentityEngine not initialized"}
            )

        auth_users = [
            AuthorizedUserRecord.from_dict(u) if isinstance(u, dict) else u
            for u in payload.authorized_users
        ]
        profile = IdentityProfile(
            applicant_id=payload.applicant_id,
            ssn=payload.ssn,
            first_name=payload.first_name,
            last_name=payload.last_name,
            dob=payload.dob,
            address=payload.address,
            phone=payload.phone,
            email=payload.email,
            credit_line_requested=payload.credit_line_requested,
            authorized_users=auth_users,
            tenant_id=payload.tenant_id,
            metadata=payload.metadata,
        )

        assessment = engine.evaluate(profile)

        # Update Prometheus metrics
        eval_counter = getattr(request.app.state, "sif_evaluations_counter", None)
        if eval_counter is not None:
            eval_counter.labels(
                tenant_id=assessment.tenant_id,
                action=assessment.action.value,
                risk_level=assessment.risk_level.value,
            ).inc()

        anom_counter = getattr(request.app.state, "sif_anomalies_counter", None)
        if anom_counter is not None:
            for anom in assessment.triggered_anomalies:
                anom_counter.labels(
                    tenant_id=assessment.tenant_id,
                    anomaly_type=anom.value,
                ).inc()

        if assessment.risk_level in (SifRiskLevel.HIGH, SifRiskLevel.CRITICAL):
            high_risk_counter = getattr(request.app.state, "sif_high_risk_counter", None)
            if high_risk_counter is not None:
                high_risk_counter.labels(tenant_id=assessment.tenant_id).inc()

        if assessment.action == SifAction.DECLINE_BLOCK:
            block_counter = getattr(request.app.state, "sif_blocks_counter", None)
            if block_counter is not None:
                block_counter.labels(tenant_id=assessment.tenant_id).inc()

        return _sif_assessment_to_response(assessment)

    @application.get(
        "/v1/sif/assessments/{assessment_id}",
        response_model=SifAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "SyntheticIdentityEngine not initialized."},
        },
        tags=["synthetic_identity"],
    )
    async def sif_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> SifAssessmentResponse | JSONResponse:
        """Fetch synthetic identity risk assessment by ID."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500, content={"detail": "SyntheticIdentityEngine not initialized"}
            )

        assessment = engine.store.get_assessment(assessment_id)
        if assessment is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Assessment '{assessment_id}' not found"},
            )
        return _sif_assessment_to_response(assessment)

    @application.get(
        "/v1/sif/assessments",
        response_model=SifAssessmentListResponse,
        responses={
            500: {"description": "SyntheticIdentityEngine not initialized."},
        },
        tags=["synthetic_identity"],
    )
    async def sif_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> SifAssessmentListResponse | JSONResponse:
        """Query synthetic identity assessments with optional tenant filter."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500, content={"detail": "SyntheticIdentityEngine not initialized"}
            )

        assessments = engine.store.list_assessments(tenant_id=tenant_id, limit=limit)
        return SifAssessmentListResponse(
            total_count=len(assessments),
            assessments=[_sif_assessment_to_response(a) for a in assessments],
        )

    @application.post(
        "/v1/sif/profiles",
        response_model=SifProfileResponse,
        responses={
            500: {"description": "SyntheticIdentityEngine not initialized."},
        },
        tags=["synthetic_identity"],
    )
    async def sif_create_profile_endpoint(
        payload: SifProfileRequest,
        request: Request,
    ) -> SifProfileResponse | JSONResponse:
        """Store an applicant profile in the synthetic identity store."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500, content={"detail": "SyntheticIdentityEngine not initialized"}
            )

        auth_users = [
            AuthorizedUserRecord.from_dict(u) if isinstance(u, dict) else u
            for u in payload.authorized_users
        ]
        profile = IdentityProfile(
            applicant_id=payload.applicant_id,
            ssn=payload.ssn,
            first_name=payload.first_name,
            last_name=payload.last_name,
            dob=payload.dob,
            address=payload.address,
            phone=payload.phone,
            email=payload.email,
            credit_line_requested=payload.credit_line_requested,
            authorized_users=auth_users,
            tenant_id=payload.tenant_id,
            metadata=payload.metadata,
        )
        engine.store.add_profile(profile)
        return _sif_profile_to_response(profile)

    @application.get(
        "/v1/sif/applicants/{applicant_id}",
        response_model=SifProfileResponse,
        responses={
            404: {"description": "Applicant profile not found."},
            500: {"description": "SyntheticIdentityEngine not initialized."},
        },
        tags=["synthetic_identity"],
    )
    async def sif_get_profile_endpoint(
        applicant_id: str,
        request: Request,
    ) -> SifProfileResponse | JSONResponse:
        """Fetch an applicant profile by applicant_id."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500, content={"detail": "SyntheticIdentityEngine not initialized"}
            )

        profile = engine.store.get_profile(applicant_id)
        if profile is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Applicant '{applicant_id}' not found"},
            )
        return _sif_profile_to_response(profile)

    @application.get(
        "/v1/sif/profiles",
        response_model=SifProfileListResponse,
        responses={
            500: {"description": "SyntheticIdentityEngine not initialized."},
        },
        tags=["synthetic_identity"],
    )
    async def sif_list_profiles_endpoint(
        request: Request,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> SifProfileListResponse | JSONResponse:
        """Query applicant profiles with optional tenant filter."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500, content={"detail": "SyntheticIdentityEngine not initialized"}
            )

        profiles = engine.store.list_profiles(tenant_id=tenant_id, limit=limit)
        return SifProfileListResponse(
            total_count=len(profiles),
            profiles=[_sif_profile_to_response(p) for p in profiles],
        )

    @application.get(
        "/v1/sif/metrics",
        response_model=dict[str, Any],
        tags=["synthetic_identity"],
    )
    async def sif_metrics_endpoint(request: Request) -> dict[str, Any]:
        """Summary metrics of synthetic identity evaluations and storage."""
        engine: SyntheticIdentityEngine | None = getattr(request.app.state, "sif_engine", None)
        total_profiles = engine.store.profile_count if engine else 0
        total_assessments = engine.store.assessment_count if engine else 0
        return {
            "total_profiles_tracked": total_profiles,
            "total_assessments_recorded": total_assessments,
            "status": "operational" if engine else "uninitialized",
        }

    def _record_mule_metrics(request: Request, assessment: MuleAssessment) -> None:
        eval_c = getattr(request.app.state, "mule_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                action=assessment.action.value,
                risk_level=assessment.risk_level.value,
            ).inc()
        anom_c = getattr(request.app.state, "mule_anomalies_counter", None)
        if anom_c is not None:
            for anom in assessment.triggered_anomalies:
                anom_c.labels(
                    tenant_id=assessment.tenant_id,
                    anomaly_type=anom.value,
                ).inc()
        flag_c = getattr(request.app.state, "mule_flagged_counter", None)
        if flag_c is not None and assessment.risk_level.value in ("high", "critical"):
            flag_c.labels(tenant_id=assessment.tenant_id).inc()

    @application.post(
        "/v1/mule/transfers",
        response_model=MuleAssessmentResponse,
        responses={
            401: {"description": "Missing or invalid API key."},
            500: {"description": "Mule engine not initialized."},
        },
        tags=["mule_detection"],
    )
    async def mule_ingest_transfer_endpoint(
        payload: MuleTransferRequest,
        request: Request,
    ) -> MuleAssessmentResponse | JSONResponse:
        """Ingest a transfer and evaluate the account for money mule activity."""
        engine: MuleDetectionEngine | None = getattr(request.app.state, "mule_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "Mule engine not initialized."})
        xfer = MuleTransferRecord.from_dict(payload.model_dump())
        assessment = engine.ingest_and_evaluate(xfer)
        _record_mule_metrics(request, assessment)
        return _mule_assessment_to_response(assessment)

    @application.post(
        "/v1/mule/evaluate",
        response_model=MuleAssessmentResponse,
        responses={
            401: {"description": "Missing or invalid API key."},
            500: {"description": "Mule engine not initialized."},
        },
        tags=["mule_detection"],
    )
    async def mule_evaluate_account_endpoint(
        payload: MuleEvaluateRequest,
        request: Request,
    ) -> MuleAssessmentResponse | JSONResponse:
        """Evaluate an account's mule risk profile on demand."""
        engine: MuleDetectionEngine | None = getattr(request.app.state, "mule_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "Mule engine not initialized."})
        prof = engine.store.get_profile(payload.account_id)
        if prof is None:
            engine.store.upsert_profile(
                MuleAccountProfile(account_id=payload.account_id, tenant_id=payload.tenant_id)
            )
        assessment = engine.evaluate_account(payload.account_id)
        _record_mule_metrics(request, assessment)
        return _mule_assessment_to_response(assessment)

    @application.get(
        "/v1/mule/assessments/{assessment_id}",
        response_model=MuleAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "Mule engine not initialized."},
        },
        tags=["mule_detection"],
    )
    async def mule_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> MuleAssessmentResponse | JSONResponse:
        """Retrieve a specific mule risk assessment by ID."""
        engine: MuleDetectionEngine | None = getattr(request.app.state, "mule_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "Mule engine not initialized."})
        assessment = engine.store.get_assessment(assessment_id)
        if assessment is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Mule assessment '{assessment_id}' not found."},
            )
        return _mule_assessment_to_response(assessment)

    @application.get(
        "/v1/mule/assessments",
        response_model=MuleAssessmentListResponse,
        responses={500: {"description": "Mule engine not initialized."}},
        tags=["mule_detection"],
    )
    async def mule_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> MuleAssessmentListResponse | JSONResponse:
        """Query mule risk assessments with optional tenant filter."""
        engine: MuleDetectionEngine | None = getattr(request.app.state, "mule_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "Mule engine not initialized."})
        assessments = engine.store.list_assessments(tenant_id=tenant_id, limit=limit)
        return MuleAssessmentListResponse(
            total_count=len(assessments),
            assessments=[_mule_assessment_to_response(a) for a in assessments],
        )

    @application.get(
        "/v1/mule/accounts/{account_id}",
        response_model=MuleAccountProfileResponse,
        responses={
            404: {"description": "Account not found."},
            500: {"description": "Mule engine not initialized."},
        },
        tags=["mule_detection"],
    )
    async def mule_get_account_endpoint(
        account_id: str,
        request: Request,
    ) -> MuleAccountProfileResponse | JSONResponse:
        """Fetch a monitored mule account profile and its transfer history."""
        engine: MuleDetectionEngine | None = getattr(request.app.state, "mule_engine", None)
        if engine is None:
            return JSONResponse(status_code=500, content={"detail": "Mule engine not initialized."})
        prof = engine.store.get_profile(account_id)
        if prof is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Mule account '{account_id}' not found."},
            )
        return _mule_profile_to_response(prof)

    @application.get(
        "/v1/mule/metrics",
        response_model=dict[str, Any],
        tags=["mule_detection"],
    )
    async def mule_metrics_endpoint(request: Request) -> dict[str, Any]:
        """Summary metrics of money mule detection and storage."""
        engine: MuleDetectionEngine | None = getattr(request.app.state, "mule_engine", None)
        return {
            "total_accounts_monitored": engine.store.profile_count if engine else 0,
            "total_assessments_recorded": engine.store.assessment_count if engine else 0,
            "status": "operational" if engine else "uninitialized",
        }

    def _record_first_party_metrics(
        request: Request,
        assessment: FirstPartyAssessment,
    ) -> None:
        eval_c = getattr(request.app.state, "first_party_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                action=assessment.action.value,
                risk_level=assessment.risk_level.value,
            ).inc()
        anom_c = getattr(request.app.state, "first_party_anomalies_counter", None)
        if anom_c is not None:
            for anomaly in assessment.anomalies:
                anom_c.labels(
                    tenant_id=assessment.tenant_id,
                    anomaly_type=anomaly.value,
                ).inc()
        rest_c = getattr(request.app.state, "first_party_restricted_counter", None)
        if rest_c is not None and assessment.action in {
            FirstPartyAction.RESTRICT_INSTANT_REFUND,
            FirstPartyAction.DENY_REFUND_MANUAL_REVIEW,
            FirstPartyAction.REVOKE_PRIVILEGES_AND_BLOCK,
        }:
            rest_c.labels(tenant_id=assessment.tenant_id).inc()

    @application.post(
        "/v1/first-party/events",
        response_model=FirstPartyAssessmentResponse,
        responses={
            422: {"description": "Invalid event payload."},
            500: {"description": "First-party engine not initialized."},
        },
        tags=["first_party_fraud"],
    )
    async def first_party_ingest_event_endpoint(
        payload: FirstPartyEventRequest,
        request: Request,
    ) -> FirstPartyAssessmentResponse | JSONResponse:
        """Ingest an order/refund/dispute/promo event and evaluate first-party risk."""
        engine: FirstPartyFraudEngine | None = getattr(
            request.app.state, "first_party_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "First-party engine not initialized."},
            )
        record = FirstPartyEventRecord.from_dict(payload.model_dump())
        assessment = engine.record_and_evaluate(record)
        _record_first_party_metrics(request, assessment)
        return _first_party_assessment_to_response(assessment)

    @application.post(
        "/v1/first-party/evaluate",
        response_model=FirstPartyAssessmentResponse,
        responses={
            404: {"description": "First-party account not found."},
            500: {"description": "First-party engine not initialized."},
        },
        tags=["first_party_fraud"],
    )
    async def first_party_evaluate_account_endpoint(
        payload: FirstPartyEvaluateRequest,
        request: Request,
    ) -> FirstPartyAssessmentResponse | JSONResponse:
        """Evaluate an existing account's first-party abuse risk profile."""
        engine: FirstPartyFraudEngine | None = getattr(
            request.app.state, "first_party_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "First-party engine not initialized."},
            )
        try:
            assessment = engine.evaluate_account(payload.account_id)
        except KeyError:
            return JSONResponse(
                status_code=404,
                content={"detail": f"First-party account '{payload.account_id}' not found."},
            )
        _record_first_party_metrics(request, assessment)
        return _first_party_assessment_to_response(assessment)

    @application.get(
        "/v1/first-party/assessments/{assessment_id}",
        response_model=FirstPartyAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "First-party engine not initialized."},
        },
        tags=["first_party_fraud"],
    )
    async def first_party_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> FirstPartyAssessmentResponse | JSONResponse:
        """Retrieve a specific first-party fraud assessment by ID."""
        engine: FirstPartyFraudEngine | None = getattr(
            request.app.state, "first_party_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "First-party engine not initialized."},
            )
        assessment = engine.get_assessment(assessment_id)
        if assessment is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"First-party assessment '{assessment_id}' not found."},
            )
        return _first_party_assessment_to_response(assessment)

    @application.get(
        "/v1/first-party/assessments",
        response_model=FirstPartyAssessmentListResponse,
        responses={500: {"description": "First-party engine not initialized."}},
        tags=["first_party_fraud"],
    )
    async def first_party_list_assessments_endpoint(
        request: Request,
        account_id: str | None = None,
        risk_level: FirstPartyRiskLevel | None = None,
        tenant_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> FirstPartyAssessmentListResponse | JSONResponse:
        """Query first-party fraud assessments with optional filters."""
        engine: FirstPartyFraudEngine | None = getattr(
            request.app.state, "first_party_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "First-party engine not initialized."},
            )
        items = engine.list_assessments(
            account_id=account_id,
            risk_level=risk_level,
            tenant_id=tenant_id,
            limit=limit,
        )
        return FirstPartyAssessmentListResponse(
            total_count=len(items),
            assessments=[_first_party_assessment_to_response(a) for a in items],
        )

    @application.get(
        "/v1/first-party/accounts/{account_id}",
        response_model=FirstPartyAccountProfileResponse,
        responses={
            404: {"description": "Account not found."},
            500: {"description": "First-party engine not initialized."},
        },
        tags=["first_party_fraud"],
    )
    async def first_party_get_account_endpoint(
        account_id: str,
        request: Request,
    ) -> FirstPartyAccountProfileResponse | JSONResponse:
        """Fetch a monitored first-party account profile and its event history."""
        engine: FirstPartyFraudEngine | None = getattr(
            request.app.state, "first_party_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "First-party engine not initialized."},
            )
        prof = engine.get_profile(account_id)
        if prof is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"First-party account '{account_id}' not found."},
            )
        return _first_party_profile_to_response(prof)

    @application.get(
        "/v1/first-party/metrics",
        response_model=dict[str, Any],
        tags=["first_party_fraud"],
    )
    async def first_party_metrics_endpoint(request: Request) -> dict[str, Any]:
        """Summary metrics of first-party fraud detection and storage."""
        engine: FirstPartyFraudEngine | None = getattr(
            request.app.state, "first_party_engine", None
        )
        if engine is None:
            return {
                "total_accounts": 0,
                "total_assessments": 0,
                "status": "uninitialized",
            }
        return {**engine.summary(), "status": "operational"}

    def _record_orchestrator_metrics(
        request: Request,
        assessment: UnifiedRiskAssessment,
    ) -> None:
        eval_c = getattr(request.app.state, "orchestrator_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                action=assessment.action.value,
                risk_level=assessment.risk_level.value,
            ).inc()
        pat_c = getattr(request.app.state, "orchestrator_patterns_counter", None)
        if pat_c is not None:
            for pattern in assessment.patterns_detected:
                pat_c.labels(
                    tenant_id=assessment.tenant_id,
                    pattern=pattern.value,
                ).inc()
        esc_c = getattr(request.app.state, "orchestrator_escalations_counter", None)
        if esc_c is not None and assessment.action in {
            OrchestratorAction.RESTRICT_ENTITY,
            OrchestratorAction.BLOCK_AND_ESCALATE,
        }:
            esc_c.labels(tenant_id=assessment.tenant_id).inc()

    @application.post(
        "/v1/orchestrator/signals",
        response_model=OrchestratorEntityProfileResponse,
        responses={
            422: {"description": "Invalid signal payload."},
            500: {"description": "Risk orchestrator not initialized."},
        },
        tags=["risk_orchestrator"],
    )
    async def orchestrator_ingest_signal_endpoint(
        payload: OrchestratorSignalRequest,
        request: Request,
    ) -> OrchestratorEntityProfileResponse | JSONResponse:
        """Ingest a domain risk signal into the unified risk orchestrator."""
        orch: UnifiedRiskOrchestrator | None = getattr(request.app.state, "risk_orchestrator", None)
        if orch is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Risk orchestrator not initialized."},
            )
        signal = DomainRiskSignal.from_dict(payload.model_dump())
        profile = orch.ingest_signal(signal)
        return _orchestrator_profile_to_response(profile)

    @application.post(
        "/v1/orchestrator/evaluate",
        response_model=OrchestratorAssessmentResponse,
        responses={
            422: {"description": "Invalid evaluation payload."},
            500: {"description": "Risk orchestrator not initialized."},
        },
        tags=["risk_orchestrator"],
    )
    async def orchestrator_evaluate_endpoint(
        payload: OrchestratorEvaluateRequest,
        request: Request,
    ) -> OrchestratorAssessmentResponse | JSONResponse:
        """Evaluate an entity's cross-engine unified risk and correlate cases."""
        orch: UnifiedRiskOrchestrator | None = getattr(request.app.state, "risk_orchestrator", None)
        if orch is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Risk orchestrator not initialized."},
            )
        inline_signals = [DomainRiskSignal.from_dict(sig.model_dump()) for sig in payload.signals]
        assessment = orch.evaluate_entity(
            payload.entity_id,
            tenant_id=payload.tenant_id,
            signals=inline_signals,
            metadata=payload.metadata,
        )
        _record_orchestrator_metrics(request, assessment)
        return _orchestrator_assessment_to_response(assessment)

    @application.get(
        "/v1/orchestrator/assessments/{assessment_id}",
        response_model=OrchestratorAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "Risk orchestrator not initialized."},
        },
        tags=["risk_orchestrator"],
    )
    async def orchestrator_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> OrchestratorAssessmentResponse | JSONResponse:
        """Retrieve a specific unified risk assessment by ID."""
        orch: UnifiedRiskOrchestrator | None = getattr(request.app.state, "risk_orchestrator", None)
        if orch is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Risk orchestrator not initialized."},
            )
        assessment = orch.store.get_assessment(assessment_id)
        if assessment is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Orchestrator assessment '{assessment_id}' not found."},
            )
        return _orchestrator_assessment_to_response(assessment)

    @application.get(
        "/v1/orchestrator/assessments",
        response_model=OrchestratorAssessmentListResponse,
        responses={500: {"description": "Risk orchestrator not initialized."}},
        tags=["risk_orchestrator"],
    )
    async def orchestrator_list_assessments_endpoint(
        request: Request,
        entity_id: str | None = None,
        risk_level: UnifiedRiskLevel | None = None,
        tenant_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> OrchestratorAssessmentListResponse | JSONResponse:
        """Query unified risk assessments with optional filters."""
        orch: UnifiedRiskOrchestrator | None = getattr(request.app.state, "risk_orchestrator", None)
        if orch is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Risk orchestrator not initialized."},
            )
        items = orch.store.list_assessments(
            entity_id=entity_id,
            tenant_id=tenant_id,
            risk_level=risk_level,
            limit=limit,
        )
        return OrchestratorAssessmentListResponse(
            total_count=len(items),
            assessments=[_orchestrator_assessment_to_response(a) for a in items],
        )

    @application.get(
        "/v1/orchestrator/entities/{entity_id}",
        response_model=OrchestratorEntityProfileResponse,
        responses={
            404: {"description": "Entity not found."},
            500: {"description": "Risk orchestrator not initialized."},
        },
        tags=["risk_orchestrator"],
    )
    async def orchestrator_get_entity_endpoint(
        entity_id: str,
        request: Request,
        tenant_id: str = "default",
    ) -> OrchestratorEntityProfileResponse | JSONResponse:
        """Fetch an entity's cross-domain risk profile and ingested signals."""
        orch: UnifiedRiskOrchestrator | None = getattr(request.app.state, "risk_orchestrator", None)
        if orch is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Risk orchestrator not initialized."},
            )
        prof = orch.store.get_profile(entity_id, tenant_id=tenant_id)
        if prof is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Orchestrator entity '{entity_id}' not found."},
            )
        return _orchestrator_profile_to_response(prof)

    @application.get(
        "/v1/orchestrator/metrics",
        response_model=dict[str, Any],
        tags=["risk_orchestrator"],
    )
    async def orchestrator_metrics_endpoint(request: Request) -> dict[str, Any]:
        """Summary metrics of unified cross-engine risk orchestration."""
        orch: UnifiedRiskOrchestrator | None = getattr(request.app.state, "risk_orchestrator", None)
        if orch is None:
            return {
                "entity_count": 0,
                "assessment_count": 0,
                "status": "uninitialized",
            }
        return {**orch.store.summary(), "status": "operational"}

    def _record_soar_metrics(
        request: Request,
        record: PlaybookExecutionRecord,
    ) -> None:
        exec_c = getattr(request.app.state, "soar_playbooks_executed_counter", None)
        if exec_c is not None:
            exec_c.labels(
                tenant_id=record.tenant_id,
                playbook_id=record.playbook_id,
                status=PlaybookRunStatus(record.status).value,
            ).inc()
        cnt_c = getattr(request.app.state, "soar_containments_applied_counter", None)
        if cnt_c is not None:
            for step in record.step_results:
                if step.applied and step.containment_id:
                    cnt_c.labels(
                        tenant_id=record.tenant_id,
                        control_type=ContainmentControlType(step.control_type).value,
                    ).inc()

    @application.post(
        "/v1/soar/execute",
        response_model=SoarExecutionResponse,
        responses={
            404: {"description": "Playbook not found."},
            422: {"description": "Invalid execution payload."},
            500: {"description": "SOAR engine not initialized."},
        },
        tags=["soar"],
    )
    async def soar_execute_endpoint(
        payload: SoarExecuteRequest,
        request: Request,
    ) -> SoarExecutionResponse | JSONResponse:
        """Execute a matching or explicit SOAR containment playbook for an entity."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "SOAR engine not initialized."},
            )
        assessment = UnifiedRiskAssessment(
            assessment_id=payload.source_assessment_id or f"ora_{uuid4().hex[:12]}",
            entity_id=payload.entity_id,
            tenant_id=payload.tenant_id,
            composite_score=payload.composite_score,
            risk_level=payload.risk_level,
            action=OrchestratorAction.BLOCK_AND_ESCALATE,
            patterns_detected=list(payload.patterns_detected),
            correlated_case_id=payload.correlated_case_id,
        )
        try:
            record = engine.execute_for_assessment(
                assessment,
                playbook_id=payload.playbook_id,
                metadata=payload.metadata,
            )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        _record_soar_metrics(request, record)
        return _soar_execution_to_response(record)

    @application.post(
        "/v1/soar/executions/{execution_id}/rollback",
        response_model=SoarExecutionResponse,
        responses={
            404: {"description": "Execution not found."},
            500: {"description": "SOAR engine not initialized."},
        },
        tags=["soar"],
    )
    async def soar_rollback_endpoint(
        execution_id: str,
        payload: SoarRollbackRequest,
        request: Request,
    ) -> SoarExecutionResponse | JSONResponse:
        """Roll back a SOAR playbook execution and release its active containments."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "SOAR engine not initialized."},
            )
        try:
            record = engine.rollback_execution(execution_id, reason=payload.reason)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        rb_c = getattr(request.app.state, "soar_rollbacks_counter", None)
        if rb_c is not None:
            rb_c.labels(tenant_id=record.tenant_id).inc()
        return _soar_execution_to_response(record)

    @application.get(
        "/v1/soar/executions/{execution_id}",
        response_model=SoarExecutionResponse,
        responses={
            404: {"description": "Execution not found."},
            500: {"description": "SOAR engine not initialized."},
        },
        tags=["soar"],
    )
    async def soar_get_execution_endpoint(
        execution_id: str,
        request: Request,
    ) -> SoarExecutionResponse | JSONResponse:
        """Retrieve a specific SOAR playbook execution record by ID."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "SOAR engine not initialized."},
            )
        record = engine.store.get_execution(execution_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"SOAR execution '{execution_id}' not found."},
            )
        return _soar_execution_to_response(record)

    @application.get(
        "/v1/soar/executions",
        response_model=SoarExecutionListResponse,
        responses={500: {"description": "SOAR engine not initialized."}},
        tags=["soar"],
    )
    async def soar_list_executions_endpoint(
        request: Request,
        entity_id: str | None = None,
        tenant_id: str | None = None,
        status: PlaybookRunStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> SoarExecutionListResponse | JSONResponse:
        """List SOAR playbook executions with optional filters."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "SOAR engine not initialized."},
            )
        items = engine.store.list_executions(
            entity_id=entity_id,
            tenant_id=tenant_id,
            status=status,
            limit=limit,
        )
        return SoarExecutionListResponse(
            total_count=len(items),
            executions=[_soar_execution_to_response(item) for item in items],
        )

    @application.get(
        "/v1/soar/containments/{entity_id}",
        response_model=SoarContainmentListResponse,
        responses={500: {"description": "SOAR engine not initialized."}},
        tags=["soar"],
    )
    async def soar_list_containments_endpoint(
        entity_id: str,
        request: Request,
        tenant_id: str = "default",
        active_only: bool = True,
    ) -> SoarContainmentListResponse | JSONResponse:
        """Inspect active or historical compensating containments for an entity."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "SOAR engine not initialized."},
            )
        items = engine.store.list_containments(
            entity_id=entity_id,
            tenant_id=tenant_id,
            active_only=active_only,
        )
        return SoarContainmentListResponse(
            entity_id=entity_id,
            total_count=len(items),
            containments=[_soar_containment_to_response(c) for c in items],
        )

    @application.get(
        "/v1/soar/playbooks",
        response_model=SoarPlaybookListResponse,
        responses={500: {"description": "SOAR engine not initialized."}},
        tags=["soar"],
    )
    async def soar_list_playbooks_endpoint(
        request: Request,
        enabled_only: bool = False,
    ) -> SoarPlaybookListResponse | JSONResponse:
        """List registered SOAR incident response playbooks."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "SOAR engine not initialized."},
            )
        return _soar_playbooks_to_response(engine.catalog.list_playbooks(enabled_only=enabled_only))

    @application.get(
        "/v1/soar/metrics",
        response_model=dict[str, Any],
        tags=["soar"],
    )
    async def soar_metrics_endpoint(request: Request) -> dict[str, Any]:
        """Summary metrics of SOAR playbook executions and active containments."""
        engine: SoarEngine | None = getattr(request.app.state, "soar_engine", None)
        if engine is None:
            return {
                "execution_count": 0,
                "active_containments": 0,
                "status": "uninitialized",
            }
        return {**engine.store.summary(), "status": "operational"}

    def _record_wallet_metrics(
        request: Request,
        assessment: WalletRiskAssessment,
    ) -> None:
        eval_c = getattr(request.app.state, "wallet_provisioning_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                provider=WalletProvider(assessment.wallet_provider).value,
                path=ProvisioningPath(assessment.provisioning_path).value,
            ).inc()
        anom_c = getattr(request.app.state, "wallet_anomalies_counter", None)
        if anom_c is not None:
            for anom in assessment.anomalies:
                anom_c.labels(
                    tenant_id=assessment.tenant_id,
                    anomaly_type=anom.value,
                ).inc()

    @application.post(
        "/v1/wallet/provision",
        response_model=WalletAssessmentResponse,
        responses={
            422: {"description": "Invalid provisioning request."},
            500: {"description": "Wallet fraud engine not initialized."},
        },
        tags=["wallet_fraud"],
    )
    async def wallet_provision_endpoint(
        payload: WalletProvisionRequest,
        request: Request,
    ) -> WalletAssessmentResponse | JSONResponse:
        """Evaluate a digital wallet tokenization request and route VTS/MDES path."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Wallet fraud engine not initialized."},
            )
        req_obj = WalletProvisioningRequest.from_dict(payload.model_dump())
        assessment = engine.evaluate_provisioning(req_obj)
        _record_wallet_metrics(request, assessment)
        return _wallet_assessment_to_response(assessment)

    @application.post(
        "/v1/wallet/tokens/{token_id}/action",
        response_model=WalletTokenResponse,
        responses={
            400: {"description": "Invalid token lifecycle action."},
            404: {"description": "Token not found."},
            500: {"description": "Wallet fraud engine not initialized."},
        },
        tags=["wallet_fraud"],
    )
    async def wallet_token_action_endpoint(
        token_id: str,
        payload: WalletTokenActionRequest,
        request: Request,
    ) -> WalletTokenResponse | JSONResponse:
        """Apply a lifecycle action (verify_idv, fail_idv, suspend, deactivate) to a token."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Wallet fraud engine not initialized."},
            )
        action = payload.action.strip().lower()
        try:
            if action == "verify_idv":
                tok = engine.complete_idv(token_id, verified=True)
            elif action == "fail_idv":
                tok = engine.complete_idv(token_id, verified=False)
            elif action == "suspend":
                tok = engine.suspend_token(token_id, reason=payload.reason)
            elif action == "deactivate":
                tok = engine.deactivate_token(token_id, reason=payload.reason)
            else:
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Unsupported wallet token action '{payload.action}'."},
                )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})

        if action in {"fail_idv", "suspend", "deactivate"}:
            susp_c = getattr(request.app.state, "wallet_token_suspensions_counter", None)
            if susp_c is not None:
                susp_c.labels(tenant_id=tok.tenant_id).inc()
        return _wallet_token_to_response(tok)

    @application.post(
        "/v1/wallet/tokens/{token_id}/spend",
        response_model=WalletAssessmentResponse,
        responses={
            404: {"description": "Token not found."},
            500: {"description": "Wallet fraud engine not initialized."},
        },
        tags=["wallet_fraud"],
    )
    async def wallet_token_spend_endpoint(
        token_id: str,
        payload: WalletTokenSpendRequest,
        request: Request,
    ) -> WalletAssessmentResponse | JSONResponse:
        """Record spend against a provisioned token and detect post-provisioning bursts."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Wallet fraud engine not initialized."},
            )
        try:
            assessment = engine.record_token_spend(token_id, payload.amount)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        _record_wallet_metrics(request, assessment)
        if assessment.anomalies:
            susp_c = getattr(request.app.state, "wallet_token_suspensions_counter", None)
            if susp_c is not None:
                susp_c.labels(tenant_id=assessment.tenant_id).inc()
        return _wallet_assessment_to_response(assessment)

    @application.get(
        "/v1/wallet/tokens/{token_id}",
        response_model=WalletTokenResponse,
        responses={
            404: {"description": "Token not found."},
            500: {"description": "Wallet fraud engine not initialized."},
        },
        tags=["wallet_fraud"],
    )
    async def wallet_get_token_endpoint(
        token_id: str,
        request: Request,
    ) -> WalletTokenResponse | JSONResponse:
        """Retrieve a provisioned network payment token by ID."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Wallet fraud engine not initialized."},
            )
        tok = engine.store.get_token(token_id)
        if tok is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Wallet token '{token_id}' not found."},
            )
        return _wallet_token_to_response(tok)

    @application.get(
        "/v1/wallet/tokens",
        response_model=WalletTokenListResponse,
        responses={500: {"description": "Wallet fraud engine not initialized."}},
        tags=["wallet_fraud"],
    )
    async def wallet_list_tokens_endpoint(
        request: Request,
        card_hash: str | None = None,
        device_id: str | None = None,
        tenant_id: str | None = None,
        status: TokenStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> WalletTokenListResponse | JSONResponse:
        """List provisioned network payment tokens with optional filters."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Wallet fraud engine not initialized."},
            )
        items = engine.store.list_tokens(
            card_hash=card_hash,
            device_id=device_id,
            tenant_id=tenant_id,
            status=status,
            limit=limit,
        )
        return WalletTokenListResponse(
            total_count=len(items),
            tokens=[_wallet_token_to_response(item) for item in items],
        )

    @application.get(
        "/v1/wallet/assessments",
        response_model=WalletAssessmentListResponse,
        responses={500: {"description": "Wallet fraud engine not initialized."}},
        tags=["wallet_fraud"],
    )
    async def wallet_list_assessments_endpoint(
        request: Request,
        card_hash: str | None = None,
        device_id: str | None = None,
        tenant_id: str | None = None,
        path: ProvisioningPath | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> WalletAssessmentListResponse | JSONResponse:
        """List digital wallet provisioning and spend risk assessments."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Wallet fraud engine not initialized."},
            )
        items = engine.store.list_assessments(
            card_hash=card_hash,
            device_id=device_id,
            tenant_id=tenant_id,
            path=path,
            limit=limit,
        )
        return WalletAssessmentListResponse(
            total_count=len(items),
            assessments=[_wallet_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/wallet/metrics",
        response_model=dict[str, Any],
        tags=["wallet_fraud"],
    )
    async def wallet_metrics_endpoint(request: Request) -> dict[str, Any]:
        """Summary metrics of digital wallet provisioning and network token lifecycle."""
        engine: WalletFraudEngine | None = getattr(request.app.state, "wallet_engine", None)
        if engine is None:
            return {
                "token_count": 0,
                "assessment_count": 0,
                "status": "uninitialized",
            }
        return {**engine.store.summary(), "status": "operational"}

    def _record_automation_metrics(
        request: Request,
        record: BridgeDispatchRecord,
    ) -> None:
        disp_c = getattr(request.app.state, "automation_bridge_dispatches_counter", None)
        if disp_c is not None:
            disp_c.labels(
                tenant_id=record.tenant_id,
                action=BridgeRuleAction(record.action).value,
                status=BridgeDispatchStatus(record.status).value,
            ).inc()
        if record.suspended_token_ids:
            tok_c = getattr(request.app.state, "automation_bridge_tokens_suspended_counter", None)
            if tok_c is not None:
                tok_c.labels(tenant_id=record.tenant_id).inc(len(record.suspended_token_ids))
        if record.soar_execution_id:
            soar_c = getattr(request.app.state, "automation_bridge_soar_triggers_counter", None)
            if soar_c is not None:
                soar_c.labels(tenant_id=record.tenant_id).inc()
        if (
            BridgeRuleAction(record.action) is BridgeRuleAction.CORRELATE_APP_SCAM_MULE
            and BridgeDispatchStatus(record.status) is BridgeDispatchStatus.EXECUTED
        ):
            corr_c = getattr(
                request.app.state,
                "automation_bridge_app_scam_correlations_counter",
                None,
            )
            if corr_c is not None:
                corr_c.labels(tenant_id=record.tenant_id).inc()
        if (
            BridgeRuleAction(record.action) is BridgeRuleAction.CORRELATE_CARD_TESTING_MERCHANT
            and BridgeDispatchStatus(record.status) is BridgeDispatchStatus.EXECUTED
        ):
            ct_corr_c = getattr(
                request.app.state,
                "automation_bridge_card_testing_correlations_counter",
                None,
            )
            if ct_corr_c is not None:
                ct_corr_c.labels(tenant_id=record.tenant_id).inc()
        if (
            BridgeRuleAction(record.action) is BridgeRuleAction.CORRELATE_PROMO_ABUSE_RING
            and BridgeDispatchStatus(record.status) is BridgeDispatchStatus.EXECUTED
        ):
            pa_corr_c = getattr(
                request.app.state,
                "automation_bridge_promo_abuse_correlations_counter",
                None,
            )
            if pa_corr_c is not None:
                pa_corr_c.labels(tenant_id=record.tenant_id).inc()
        if (
            BridgeRuleAction(record.action) is BridgeRuleAction.CORRELATE_BNPL_FPD_RING
            and BridgeDispatchStatus(record.status) is BridgeDispatchStatus.EXECUTED
        ):
            bnpl_corr_c = getattr(
                request.app.state,
                "automation_bridge_bnpl_correlations_counter",
                None,
            )
            if bnpl_corr_c is not None:
                bnpl_corr_c.labels(tenant_id=record.tenant_id).inc()
        if (
            BridgeRuleAction(record.action) is BridgeRuleAction.CORRELATE_GIFT_CARD_CASHOUT_RING
            and BridgeDispatchStatus(record.status) is BridgeDispatchStatus.EXECUTED
        ):
            gc_corr_c = getattr(
                request.app.state,
                "automation_bridge_gift_card_correlations_counter",
                None,
            )
            if gc_corr_c is not None:
                gc_corr_c.labels(tenant_id=record.tenant_id).inc()
        if (
            BridgeRuleAction(record.action) is BridgeRuleAction.CORRELATE_REFUND_ABUSE_RING
            and BridgeDispatchStatus(record.status) is BridgeDispatchStatus.EXECUTED
        ):
            rf_corr_c = getattr(
                request.app.state,
                "automation_bridge_refund_correlations_counter",
                None,
            )
            if rf_corr_c is not None:
                rf_corr_c.labels(tenant_id=record.tenant_id).inc()

    @application.get(
        "/v1/automation/status",
        response_model=dict[str, Any],
        tags=["automation_bridge"],
    )
    async def automation_status_endpoint(request: Request) -> dict[str, Any]:
        """Inspect CrossEngineAutomationBridge attachment state, policy, and summary."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return {
                "status": "uninitialized",
                "attached": False,
                "dispatch_count": 0,
            }
        return {
            "status": "operational",
            "attached": bridge.is_attached,
            "policy": bridge.policy.to_dict(),
            **bridge.store.summary(),
        }

    @application.post(
        "/v1/automation/policy",
        response_model=dict[str, Any],
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_update_policy_endpoint(
        payload: AutomationPolicyRequest,
        request: Request,
    ) -> dict[str, Any] | JSONResponse:
        """Update CrossEngineAutomationBridge toggles, risk floor, and cooldown."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        updated = bridge.update_policy(BridgePolicy.from_dict(payload.model_dump()))
        return {"status": "updated", "policy": updated.to_dict()}

    @application.post(
        "/v1/automation/trigger",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_trigger_endpoint(
        payload: AutomationTriggerRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Manually trigger a cross-engine SOAR + Wallet containment cascade."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.trigger_cascade(
            entity_id=payload.entity_id,
            composite_score=payload.composite_score,
            risk_level=payload.risk_level,
            patterns=list(payload.patterns),
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_trigger",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.post(
        "/v1/automation/correlate-app-scam",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_correlate_app_scam_endpoint(
        payload: AutomationAppScamCorrelateRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Correlate a confirmed APP scam with MuleDetectionEngine, Orchestrator, and SOAR."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.correlate_app_scam_incident(
            sender_account_id=payload.sender_account_id,
            payee_account_id=payload.payee_account_id,
            amount=payload.amount,
            risk_score=payload.risk_score,
            typology=payload.typology,
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_app_scam_correlation",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.post(
        "/v1/automation/correlate-card-testing",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_correlate_card_testing_endpoint(
        payload: AutomationCardTestingCorrelateRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Correlate a card-testing attack with merchant throttling, Orchestrator, and SOAR."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.correlate_card_testing_incident(
            merchant_id=payload.merchant_id,
            bin_prefix=payload.bin_prefix,
            ip_address=payload.ip_address,
            risk_score=payload.risk_score,
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_card_testing_correlation",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.post(
        "/v1/automation/correlate-promo-abuse",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_correlate_promo_abuse_endpoint(
        payload: AutomationPromoAbuseCorrelateRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Correlate promo/loyalty abuse with wallet freeze, Orchestrator, and SOAR."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.correlate_promo_abuse_incident(
            account_id=payload.account_id,
            promo_code=payload.promo_code,
            promo_value=payload.promo_value,
            risk_score=payload.risk_score,
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_promo_abuse_correlation",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.post(
        "/v1/automation/correlate-bnpl",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_correlate_bnpl_endpoint(
        payload: AutomationBnplCorrelateRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Correlate BNPL stacking/FPD with installment hold, Orchestrator, and SOAR."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.correlate_bnpl_incident(
            borrower_id=payload.borrower_id,
            merchant_id=payload.merchant_id,
            principal_amount=payload.principal_amount,
            risk_score=payload.risk_score,
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_bnpl_correlation",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.post(
        "/v1/automation/correlate-gift-card",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_correlate_gift_card_endpoint(
        payload: AutomationGiftCardCorrelateRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Correlate gift-card cash-out risk with card freeze, Orchestrator, and SOAR."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.correlate_gift_card_incident(
            account_id=payload.account_id,
            card_id=payload.card_id,
            merchant_id=payload.merchant_id,
            amount=payload.amount,
            risk_score=payload.risk_score,
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_gift_card_correlation",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.post(
        "/v1/automation/correlate-refund",
        response_model=AutomationDispatchResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_correlate_refund_endpoint(
        payload: AutomationRefundCorrelateRequest,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Correlate refund abuse risk with refund hold, Orchestrator, and SOAR."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        record = bridge.correlate_refund_incident(
            account_id=payload.account_id,
            order_id=payload.order_id,
            merchant_id=payload.merchant_id,
            refund_amount=payload.refund_amount,
            risk_score=payload.risk_score,
            tenant_id=payload.tenant_id,
            source_event_type="api.manual_refund_correlation",
        )
        _record_automation_metrics(request, record)
        return _automation_dispatch_to_response(record)

    @application.get(
        "/v1/automation/dispatches/{dispatch_id}",
        response_model=AutomationDispatchResponse,
        responses={
            404: {"description": "Dispatch not found."},
            500: {"description": "Automation bridge not initialized."},
        },
        tags=["automation_bridge"],
    )
    async def automation_get_dispatch_endpoint(
        dispatch_id: str,
        request: Request,
    ) -> AutomationDispatchResponse | JSONResponse:
        """Retrieve a specific automated bridge dispatch audit record."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        rec = bridge.store.get_dispatch(dispatch_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Automation dispatch '{dispatch_id}' not found."},
            )
        return _automation_dispatch_to_response(rec)

    @application.get(
        "/v1/automation/dispatches",
        response_model=AutomationDispatchListResponse,
        responses={500: {"description": "Automation bridge not initialized."}},
        tags=["automation_bridge"],
    )
    async def automation_list_dispatches_endpoint(
        request: Request,
        entity_id: str | None = None,
        tenant_id: str | None = None,
        action: BridgeRuleAction | None = None,
        status: BridgeDispatchStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> AutomationDispatchListResponse | JSONResponse:
        """List automated cross-engine bridge dispatches with optional filters."""
        bridge: CrossEngineAutomationBridge | None = getattr(
            request.app.state, "automation_bridge", None
        )
        if bridge is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Automation bridge not initialized."},
            )
        items = bridge.store.list_dispatches(
            entity_id=entity_id,
            tenant_id=tenant_id,
            action=action,
            status=status,
            limit=limit,
        )
        return AutomationDispatchListResponse(
            total_count=len(items),
            dispatches=[_automation_dispatch_to_response(item) for item in items],
        )

    def _record_app_scam_metrics(
        request: Request,
        assessment: AppScamAssessment,
    ) -> None:
        eval_c = getattr(request.app.state, "app_scam_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=ScamRiskLevel(assessment.risk_level).value,
                action=ScamInterventionAction(assessment.action).value,
                typology=ScamTypology(assessment.typology).value,
            ).inc()
        sig_c = getattr(request.app.state, "app_scam_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=ScamSignalType(sig.signal_type).value,
                ).inc()
        if assessment.hold_id is not None:
            hold_c = getattr(request.app.state, "app_scam_holds_counter", None)
            if hold_c is not None:
                hold_c.labels(
                    tenant_id=assessment.tenant_id,
                    status=CoolingOffHoldStatus.ACTIVE.value,
                ).inc()

    @application.post(
        "/v1/app-scam/evaluate",
        response_model=AppScamAssessmentResponse,
        responses={500: {"description": "APP scam engine not initialized."}},
        tags=["app_scam"],
    )
    async def app_scam_evaluate_endpoint(
        payload: AppScamEvaluateRequest,
        request: Request,
    ) -> AppScamAssessmentResponse | JSONResponse:
        """Evaluate an authorized push payment for social engineering scam risk."""
        engine: AppScamDefenseEngine | None = getattr(request.app.state, "app_scam_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "APP scam engine not initialized."},
            )
        context = AppPaymentContext(**payload.model_dump())
        assessment = engine.evaluate_payment(context)
        _record_app_scam_metrics(request, assessment)
        return _app_scam_assessment_to_response(assessment)

    @application.get(
        "/v1/app-scam/assessments",
        response_model=AppScamAssessmentListResponse,
        responses={500: {"description": "APP scam engine not initialized."}},
        tags=["app_scam"],
    )
    async def app_scam_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        sender_account_id: str | None = None,
        risk_level: ScamRiskLevel | None = None,
        typology: ScamTypology | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> AppScamAssessmentListResponse | JSONResponse:
        """List APP scam assessments with optional tenant, sender, risk, and typology filters."""
        engine: AppScamDefenseEngine | None = getattr(request.app.state, "app_scam_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "APP scam engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            sender_account_id=sender_account_id,
            risk_level=risk_level,
            typology=typology,
            limit=limit,
        )
        return AppScamAssessmentListResponse(
            total_count=len(items),
            assessments=[_app_scam_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/app-scam/assessments/{assessment_id}",
        response_model=AppScamAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "APP scam engine not initialized."},
        },
        tags=["app_scam"],
    )
    async def app_scam_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> AppScamAssessmentResponse | JSONResponse:
        """Retrieve a specific APP scam risk assessment."""
        engine: AppScamDefenseEngine | None = getattr(request.app.state, "app_scam_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "APP scam engine not initialized."},
            )
        rec = engine.store.get_assessment(assessment_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"APP scam assessment '{assessment_id}' not found."},
            )
        return _app_scam_assessment_to_response(rec)

    @application.get(
        "/v1/app-scam/holds",
        response_model=AppScamHoldListResponse,
        responses={500: {"description": "APP scam engine not initialized."}},
        tags=["app_scam"],
    )
    async def app_scam_list_holds_endpoint(
        request: Request,
        tenant_id: str | None = None,
        sender_account_id: str | None = None,
        status: CoolingOffHoldStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> AppScamHoldListResponse | JSONResponse:
        """List APP scam cooling-off payment holds."""
        engine: AppScamDefenseEngine | None = getattr(request.app.state, "app_scam_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "APP scam engine not initialized."},
            )
        items = engine.store.list_holds(
            tenant_id=tenant_id,
            sender_account_id=sender_account_id,
            status=status,
            limit=limit,
        )
        return AppScamHoldListResponse(
            total_count=len(items),
            holds=[_app_scam_hold_to_response(item) for item in items],
        )

    @application.post(
        "/v1/app-scam/holds/{hold_id}/resolve",
        response_model=AppScamHoldResponse,
        responses={
            400: {"description": "Invalid hold resolution request."},
            404: {"description": "Cooling-off hold not found."},
            500: {"description": "APP scam engine not initialized."},
        },
        tags=["app_scam"],
    )
    async def app_scam_resolve_hold_endpoint(
        hold_id: str,
        payload: AppScamHoldResolveRequest,
        request: Request,
    ) -> AppScamHoldResponse | JSONResponse:
        """Resolve an active APP scam cooling-off hold."""
        engine: AppScamDefenseEngine | None = getattr(request.app.state, "app_scam_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "APP scam engine not initialized."},
            )
        try:
            hold = engine.resolve_hold(hold_id, outcome=payload.outcome, note=payload.note)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        hold_c = getattr(request.app.state, "app_scam_holds_counter", None)
        if hold_c is not None:
            hold_c.labels(
                tenant_id=hold.tenant_id,
                status=CoolingOffHoldStatus(hold.status).value,
            ).inc()
        return _app_scam_hold_to_response(hold)

    @application.get(
        "/v1/app-scam/metrics",
        response_model=dict[str, Any],
        tags=["app_scam"],
    )
    async def app_scam_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the APP scam defense engine."""
        engine: AppScamDefenseEngine | None = getattr(request.app.state, "app_scam_engine", None)
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_holds": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    def _record_card_testing_metrics(
        request: Request,
        assessment: CardTestingAssessment,
    ) -> None:
        eval_c = getattr(request.app.state, "card_testing_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=CardTestingRiskLevel(assessment.risk_level).value,
                action=CardTestingAction(assessment.action).value,
            ).inc()
        sig_c = getattr(request.app.state, "card_testing_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=CardTestingSignalType(sig.signal_type).value,
                ).inc()
        if assessment.throttle_id is not None:
            thr_c = getattr(request.app.state, "card_testing_throttles_counter", None)
            if thr_c is not None:
                thr_c.labels(
                    tenant_id=assessment.tenant_id,
                    status=ThrottleStatus.ACTIVE.value,
                ).inc()

    @application.post(
        "/v1/card-testing/evaluate",
        response_model=CardTestingAssessmentResponse,
        responses={500: {"description": "Card-testing engine not initialized."}},
        tags=["card_testing"],
    )
    async def card_testing_evaluate_endpoint(
        payload: CardTestingEvaluateRequest,
        request: Request,
    ) -> CardTestingAssessmentResponse | JSONResponse:
        """Evaluate an authorization probe for card-testing and BIN enumeration."""
        engine: CardTestingDefenseEngine | None = getattr(
            request.app.state, "card_testing_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Card-testing engine not initialized."},
            )
        event = AuthProbeEvent(**payload.model_dump())
        assessment = engine.evaluate_probe(event)
        _record_card_testing_metrics(request, assessment)
        return _card_testing_assessment_to_response(assessment)

    @application.get(
        "/v1/card-testing/assessments",
        response_model=CardTestingAssessmentListResponse,
        responses={500: {"description": "Card-testing engine not initialized."}},
        tags=["card_testing"],
    )
    async def card_testing_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        merchant_id: str | None = None,
        bin_prefix: str | None = None,
        risk_level: CardTestingRiskLevel | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> CardTestingAssessmentListResponse | JSONResponse:
        """List card-testing assessments with optional filters."""
        engine: CardTestingDefenseEngine | None = getattr(
            request.app.state, "card_testing_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Card-testing engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            merchant_id=merchant_id,
            bin_prefix=bin_prefix,
            risk_level=risk_level,
            limit=limit,
        )
        return CardTestingAssessmentListResponse(
            total_count=len(items),
            assessments=[_card_testing_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/card-testing/assessments/{assessment_id}",
        response_model=CardTestingAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "Card-testing engine not initialized."},
        },
        tags=["card_testing"],
    )
    async def card_testing_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> CardTestingAssessmentResponse | JSONResponse:
        """Retrieve a specific card-testing assessment record."""
        engine: CardTestingDefenseEngine | None = getattr(
            request.app.state, "card_testing_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Card-testing engine not initialized."},
            )
        rec = engine.store.get_assessment(assessment_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Card-testing assessment '{assessment_id}' not found."},
            )
        return _card_testing_assessment_to_response(rec)

    @application.get(
        "/v1/card-testing/throttles",
        response_model=CardTestingThrottleListResponse,
        responses={500: {"description": "Card-testing engine not initialized."}},
        tags=["card_testing"],
    )
    async def card_testing_list_throttles_endpoint(
        request: Request,
        tenant_id: str | None = None,
        target_type: str | None = None,
        status: ThrottleStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> CardTestingThrottleListResponse | JSONResponse:
        """List BIN/IP/merchant card-testing throttle rules."""
        engine: CardTestingDefenseEngine | None = getattr(
            request.app.state, "card_testing_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Card-testing engine not initialized."},
            )
        items = engine.store.list_throttles(
            tenant_id=tenant_id,
            target_type=target_type,
            status=status,
            limit=limit,
        )
        return CardTestingThrottleListResponse(
            total_count=len(items),
            throttles=[_card_testing_throttle_to_response(item) for item in items],
        )

    @application.post(
        "/v1/card-testing/throttles/{throttle_id}/lift",
        response_model=CardTestingThrottleResponse,
        responses={
            400: {"description": "Throttle already lifted."},
            404: {"description": "Throttle rule not found."},
            500: {"description": "Card-testing engine not initialized."},
        },
        tags=["card_testing"],
    )
    async def card_testing_lift_throttle_endpoint(
        throttle_id: str,
        payload: CardTestingThrottleLiftRequest,
        request: Request,
    ) -> CardTestingThrottleResponse | JSONResponse:
        """Lift an active BIN/IP/merchant card-testing throttle rule."""
        engine: CardTestingDefenseEngine | None = getattr(
            request.app.state, "card_testing_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Card-testing engine not initialized."},
            )
        try:
            rule = engine.lift_throttle(throttle_id, note=payload.note)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        thr_c = getattr(request.app.state, "card_testing_throttles_counter", None)
        if thr_c is not None:
            thr_c.labels(
                tenant_id=rule.tenant_id,
                status=ThrottleStatus.LIFTED.value,
            ).inc()
        return _card_testing_throttle_to_response(rule)

    @application.get(
        "/v1/card-testing/metrics",
        response_model=dict[str, Any],
        tags=["card_testing"],
    )
    async def card_testing_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the card-testing defense engine."""
        engine: CardTestingDefenseEngine | None = getattr(
            request.app.state, "card_testing_engine", None
        )
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_throttles": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    def _record_promo_abuse_metrics(
        request: Request,
        assessment: PromoAbuseAssessment,
    ) -> None:
        eval_c = getattr(request.app.state, "promo_abuse_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=PromoRiskLevel(assessment.risk_level).value,
                action=PromoDefenseAction(assessment.action).value,
            ).inc()
        sig_c = getattr(request.app.state, "promo_abuse_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=PromoAbuseSignalType(sig.signal_type).value,
                ).inc()
        if assessment.freeze_id is not None:
            frz_c = getattr(request.app.state, "promo_abuse_freezes_counter", None)
            if frz_c is not None:
                frz_c.labels(
                    tenant_id=assessment.tenant_id,
                    status=WalletFreezeStatus.ACTIVE.value,
                ).inc()

    @application.post(
        "/v1/promo-abuse/evaluate",
        response_model=PromoAbuseAssessmentResponse,
        responses={500: {"description": "Promo abuse engine not initialized."}},
        tags=["promo_abuse"],
    )
    async def promo_abuse_evaluate_endpoint(
        payload: PromoAbuseEvaluateRequest,
        request: Request,
    ) -> PromoAbuseAssessmentResponse | JSONResponse:
        """Evaluate a promo, referral, or loyalty burn event for abuse."""
        engine: PromoAbuseDefenseEngine | None = getattr(
            request.app.state, "promo_abuse_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Promo abuse engine not initialized."},
            )
        event = PromoActivityEvent(**payload.model_dump())
        assessment = engine.evaluate_activity(event)
        _record_promo_abuse_metrics(request, assessment)
        return _promo_abuse_assessment_to_response(assessment)

    @application.get(
        "/v1/promo-abuse/assessments",
        response_model=PromoAbuseAssessmentListResponse,
        responses={500: {"description": "Promo abuse engine not initialized."}},
        tags=["promo_abuse"],
    )
    async def promo_abuse_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        account_id: str | None = None,
        event_type: PromoEventType | None = None,
        risk_level: PromoRiskLevel | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> PromoAbuseAssessmentListResponse | JSONResponse:
        """List promo/loyalty abuse assessments with optional filters."""
        engine: PromoAbuseDefenseEngine | None = getattr(
            request.app.state, "promo_abuse_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Promo abuse engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            account_id=account_id,
            event_type=event_type,
            risk_level=risk_level,
            limit=limit,
        )
        return PromoAbuseAssessmentListResponse(
            total_count=len(items),
            assessments=[_promo_abuse_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/promo-abuse/assessments/{assessment_id}",
        response_model=PromoAbuseAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "Promo abuse engine not initialized."},
        },
        tags=["promo_abuse"],
    )
    async def promo_abuse_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> PromoAbuseAssessmentResponse | JSONResponse:
        """Retrieve a specific promo/loyalty abuse assessment."""
        engine: PromoAbuseDefenseEngine | None = getattr(
            request.app.state, "promo_abuse_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Promo abuse engine not initialized."},
            )
        rec = engine.store.get_assessment(assessment_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Promo abuse assessment '{assessment_id}' not found."},
            )
        return _promo_abuse_assessment_to_response(rec)

    @application.get(
        "/v1/promo-abuse/freezes",
        response_model=PromoAbuseFreezeListResponse,
        responses={500: {"description": "Promo abuse engine not initialized."}},
        tags=["promo_abuse"],
    )
    async def promo_abuse_list_freezes_endpoint(
        request: Request,
        tenant_id: str | None = None,
        account_id: str | None = None,
        status: WalletFreezeStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> PromoAbuseFreezeListResponse | JSONResponse:
        """List loyalty wallet freezes."""
        engine: PromoAbuseDefenseEngine | None = getattr(
            request.app.state, "promo_abuse_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Promo abuse engine not initialized."},
            )
        items = engine.store.list_freezes(
            tenant_id=tenant_id,
            account_id=account_id,
            status=status,
            limit=limit,
        )
        return PromoAbuseFreezeListResponse(
            total_count=len(items),
            freezes=[_promo_abuse_freeze_to_response(item) for item in items],
        )

    @application.post(
        "/v1/promo-abuse/freezes/{freeze_id}/resolve",
        response_model=PromoAbuseFreezeResponse,
        responses={
            400: {"description": "Invalid freeze resolution request."},
            404: {"description": "Loyalty wallet freeze not found."},
            500: {"description": "Promo abuse engine not initialized."},
        },
        tags=["promo_abuse"],
    )
    async def promo_abuse_resolve_freeze_endpoint(
        freeze_id: str,
        payload: PromoAbuseFreezeResolveRequest,
        request: Request,
    ) -> PromoAbuseFreezeResponse | JSONResponse:
        """Resolve an active loyalty wallet freeze."""
        engine: PromoAbuseDefenseEngine | None = getattr(
            request.app.state, "promo_abuse_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Promo abuse engine not initialized."},
            )
        try:
            freeze = engine.resolve_freeze(freeze_id, outcome=payload.outcome, note=payload.note)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        frz_c = getattr(request.app.state, "promo_abuse_freezes_counter", None)
        if frz_c is not None:
            frz_c.labels(
                tenant_id=freeze.tenant_id,
                status=WalletFreezeStatus(freeze.status).value,
            ).inc()
        return _promo_abuse_freeze_to_response(freeze)

    @application.get(
        "/v1/promo-abuse/metrics",
        response_model=dict[str, Any],
        tags=["promo_abuse"],
    )
    async def promo_abuse_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the promo/loyalty abuse defense engine."""
        engine: PromoAbuseDefenseEngine | None = getattr(
            request.app.state, "promo_abuse_engine", None
        )
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_freezes": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    def _record_bnpl_metrics(request: Request, assessment: BnplAssessment) -> None:
        eval_c = getattr(request.app.state, "bnpl_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=BnplRiskLevel(assessment.risk_level).value,
                action=BnplDefenseAction(assessment.action).value,
            ).inc()
        sig_c = getattr(request.app.state, "bnpl_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=BnplSignalType(sig.signal_type).value,
                ).inc()
        if assessment.hold_id is not None:
            hold_c = getattr(request.app.state, "bnpl_holds_counter", None)
            if hold_c is not None:
                hold_c.labels(
                    tenant_id=assessment.tenant_id,
                    status=InstallmentHoldStatus.ACTIVE.value,
                ).inc()

    @application.post(
        "/v1/bnpl/evaluate",
        response_model=BnplAssessmentResponse,
        responses={500: {"description": "BNPL fraud engine not initialized."}},
        tags=["bnpl"],
    )
    async def bnpl_evaluate_endpoint(
        payload: BnplEvaluateRequest,
        request: Request,
    ) -> BnplAssessmentResponse | JSONResponse:
        """Evaluate a BNPL installment application for stacking and FPD risk."""
        engine: BnplFraudDefenseEngine | None = getattr(request.app.state, "bnpl_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "BNPL fraud engine not initialized."},
            )
        event = BnplApplicationEvent(**payload.model_dump())
        assessment = engine.evaluate_application(event)
        _record_bnpl_metrics(request, assessment)
        return _bnpl_assessment_to_response(assessment)

    @application.get(
        "/v1/bnpl/assessments",
        response_model=BnplAssessmentListResponse,
        responses={500: {"description": "BNPL fraud engine not initialized."}},
        tags=["bnpl"],
    )
    async def bnpl_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        borrower_id: str | None = None,
        risk_level: BnplRiskLevel | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> BnplAssessmentListResponse | JSONResponse:
        """List BNPL stacking/FPD assessments with optional filters."""
        engine: BnplFraudDefenseEngine | None = getattr(request.app.state, "bnpl_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "BNPL fraud engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            borrower_id=borrower_id,
            risk_level=risk_level,
            limit=limit,
        )
        return BnplAssessmentListResponse(
            total_count=len(items),
            assessments=[_bnpl_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/bnpl/assessments/{assessment_id}",
        response_model=BnplAssessmentResponse,
        responses={
            404: {"description": "Assessment not found."},
            500: {"description": "BNPL fraud engine not initialized."},
        },
        tags=["bnpl"],
    )
    async def bnpl_get_assessment_endpoint(
        assessment_id: str,
        request: Request,
    ) -> BnplAssessmentResponse | JSONResponse:
        """Retrieve a specific BNPL stacking/FPD assessment."""
        engine: BnplFraudDefenseEngine | None = getattr(request.app.state, "bnpl_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "BNPL fraud engine not initialized."},
            )
        rec = engine.store.get_assessment(assessment_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"BNPL assessment '{assessment_id}' not found."},
            )
        return _bnpl_assessment_to_response(rec)

    @application.get(
        "/v1/bnpl/holds",
        response_model=BnplHoldListResponse,
        responses={500: {"description": "BNPL fraud engine not initialized."}},
        tags=["bnpl"],
    )
    async def bnpl_list_holds_endpoint(
        request: Request,
        tenant_id: str | None = None,
        borrower_id: str | None = None,
        status: InstallmentHoldStatus | None = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> BnplHoldListResponse | JSONResponse:
        """List BNPL installment plan holds."""
        engine: BnplFraudDefenseEngine | None = getattr(request.app.state, "bnpl_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "BNPL fraud engine not initialized."},
            )
        items = engine.store.list_holds(
            tenant_id=tenant_id,
            borrower_id=borrower_id,
            status=status,
            limit=limit,
        )
        return BnplHoldListResponse(
            total_count=len(items),
            holds=[_bnpl_hold_to_response(item) for item in items],
        )

    @application.post(
        "/v1/bnpl/holds/{hold_id}/resolve",
        response_model=BnplHoldResponse,
        responses={
            400: {"description": "Invalid hold resolution request."},
            404: {"description": "Installment plan hold not found."},
            500: {"description": "BNPL fraud engine not initialized."},
        },
        tags=["bnpl"],
    )
    async def bnpl_resolve_hold_endpoint(
        hold_id: str,
        payload: BnplHoldResolveRequest,
        request: Request,
    ) -> BnplHoldResponse | JSONResponse:
        """Resolve an active BNPL installment plan hold."""
        engine: BnplFraudDefenseEngine | None = getattr(request.app.state, "bnpl_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "BNPL fraud engine not initialized."},
            )
        try:
            hold = engine.resolve_hold(hold_id, outcome=payload.outcome, note=payload.note)
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        hold_c = getattr(request.app.state, "bnpl_holds_counter", None)
        if hold_c is not None:
            hold_c.labels(
                tenant_id=hold.tenant_id,
                status=InstallmentHoldStatus(hold.status).value,
            ).inc()
        return _bnpl_hold_to_response(hold)

    @application.get(
        "/v1/bnpl/metrics",
        response_model=dict[str, Any],
        tags=["bnpl"],
    )
    async def bnpl_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the BNPL defense engine."""
        engine: BnplFraudDefenseEngine | None = getattr(request.app.state, "bnpl_engine", None)
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_holds": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    @application.post(
        "/v1/gift-cards/evaluate",
        response_model=GiftCardAssessmentResponse,
        responses={500: {"description": "Gift-card fraud engine not initialized."}},
        tags=["gift-cards"],
    )
    async def gift_card_evaluate_endpoint(
        request: Request,
        payload: GiftCardEvaluateRequest,
    ) -> GiftCardAssessmentResponse | JSONResponse:
        """Evaluate a gift-card or stored-value event for laundering, enumeration, or cash-out."""
        engine: GiftCardFraudDefenseEngine | None = getattr(
            request.app.state, "gift_card_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Gift-card fraud engine not initialized."},
            )
        event = GiftCardEvent(
            account_id=payload.account_id,
            card_id=payload.card_id,
            merchant_id=payload.merchant_id,
            amount=payload.amount,
            action_type=payload.action_type,
            card_type=payload.card_type,
            quantity=payload.quantity,
            purchaser_email=payload.purchaser_email,
            recipient_email=payload.recipient_email,
            device_id=payload.device_id,
            ip_address=payload.ip_address,
            pin_check_failed=payload.pin_check_failed,
            account_age_hours=payload.account_age_hours,
            prior_fraud_flag=payload.prior_fraud_flag,
            tenant_id=payload.tenant_id,
            metadata=payload.metadata,
        )
        assessment = engine.evaluate_event(event)
        eval_c = getattr(request.app.state, "gift_card_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=GiftCardRiskLevel(assessment.risk_level).value,
                action=GiftCardDefenseAction(assessment.defense_action).value,
            ).inc()
        sig_c = getattr(request.app.state, "gift_card_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=GiftCardSignalType(sig.signal_type).value,
                ).inc()
        freeze_c = getattr(request.app.state, "gift_card_freezes_counter", None)
        if freeze_c is not None and assessment.freeze_id is not None:
            freeze_c.labels(
                tenant_id=assessment.tenant_id,
                status=GiftCardFreezeStatus.ACTIVE.value,
            ).inc()
        return _gift_card_assessment_to_response(assessment)

    @application.get(
        "/v1/gift-cards/assessments",
        response_model=GiftCardAssessmentListResponse,
        responses={500: {"description": "Gift-card fraud engine not initialized."}},
        tags=["gift-cards"],
    )
    async def gift_card_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        account_id: str | None = None,
        risk_level: GiftCardRiskLevel | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> GiftCardAssessmentListResponse | JSONResponse:
        """List gift-card fraud assessments with optional filters."""
        engine: GiftCardFraudDefenseEngine | None = getattr(
            request.app.state, "gift_card_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Gift-card fraud engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            account_id=account_id,
            risk_level=risk_level,
            limit=limit,
        )
        return GiftCardAssessmentListResponse(
            total=len(items),
            assessments=[_gift_card_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/gift-cards/freezes",
        response_model=GiftCardFreezeListResponse,
        responses={500: {"description": "Gift-card fraud engine not initialized."}},
        tags=["gift-cards"],
    )
    async def gift_card_list_freezes_endpoint(
        request: Request,
        tenant_id: str | None = None,
        status: GiftCardFreezeStatus | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> GiftCardFreezeListResponse | JSONResponse:
        """List reversible gift-card freezes."""
        engine: GiftCardFraudDefenseEngine | None = getattr(
            request.app.state, "gift_card_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Gift-card fraud engine not initialized."},
            )
        items = engine.store.list_freezes(tenant_id=tenant_id, status=status, limit=limit)
        return GiftCardFreezeListResponse(
            total=len(items),
            freezes=[_gift_card_freeze_to_response(item) for item in items],
        )

    @application.post(
        "/v1/gift-cards/freezes/{freeze_id}/resolve",
        response_model=GiftCardFreezeResponse,
        responses={
            400: {"description": "Invalid resolution outcome."},
            404: {"description": "Gift-card freeze not found."},
            500: {"description": "Gift-card fraud engine not initialized."},
        },
        tags=["gift-cards"],
    )
    async def gift_card_resolve_freeze_endpoint(
        request: Request,
        freeze_id: str,
        payload: GiftCardFreezeResolveRequest,
    ) -> GiftCardFreezeResponse | JSONResponse:
        """Resolve an active gift-card freeze."""
        engine: GiftCardFraudDefenseEngine | None = getattr(
            request.app.state, "gift_card_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Gift-card fraud engine not initialized."},
            )
        try:
            freeze = engine.resolve_freeze(
                freeze_id,
                outcome=payload.outcome,
                note=payload.note,
            )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        freeze_c = getattr(request.app.state, "gift_card_freezes_counter", None)
        if freeze_c is not None:
            freeze_c.labels(
                tenant_id=freeze.tenant_id,
                status=GiftCardFreezeStatus(freeze.status).value,
            ).inc()
        return _gift_card_freeze_to_response(freeze)

    @application.get(
        "/v1/gift-cards/metrics",
        response_model=dict[str, Any],
        tags=["gift-cards"],
    )
    async def gift_card_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the gift-card defense engine."""
        engine: GiftCardFraudDefenseEngine | None = getattr(
            request.app.state, "gift_card_engine", None
        )
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_freezes": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    @application.post(
        "/v1/refunds/evaluate",
        response_model=RefundAssessmentResponse,
        responses={500: {"description": "Refund fraud engine not initialized."}},
        tags=["refunds"],
    )
    async def refund_evaluate_endpoint(
        request: Request,
        payload: RefundEvaluateRequest,
    ) -> RefundAssessmentResponse | JSONResponse:
        """Evaluate a refund, return, or credit-voucher event for fraud and collusion."""
        engine: RefundFraudDefenseEngine | None = getattr(request.app.state, "refund_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Refund fraud engine not initialized."},
            )
        event = RefundEvent(
            account_id=payload.account_id,
            order_id=payload.order_id,
            merchant_id=payload.merchant_id,
            refund_amount=payload.refund_amount,
            original_purchase_amount=payload.original_purchase_amount,
            action_type=payload.action_type,
            refund_method=payload.refund_method,
            original_card_fingerprint=payload.original_card_fingerprint,
            payout_card_fingerprint=payload.payout_card_fingerprint,
            receipt_verified=payload.receipt_verified,
            item_returned=payload.item_returned,
            approving_employee_id=payload.approving_employee_id,
            device_id=payload.device_id,
            ip_address=payload.ip_address,
            days_since_purchase=payload.days_since_purchase,
            prior_fraud_flag=payload.prior_fraud_flag,
            tenant_id=payload.tenant_id,
            metadata=payload.metadata,
        )
        assessment = engine.evaluate_event(event)
        eval_c = getattr(request.app.state, "refund_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=RefundRiskLevel(assessment.risk_level).value,
                action=RefundDefenseAction(assessment.defense_action).value,
            ).inc()
        sig_c = getattr(request.app.state, "refund_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=RefundSignalType(sig.signal_type).value,
                ).inc()
        hold_c = getattr(request.app.state, "refund_holds_counter", None)
        if hold_c is not None and assessment.hold_id is not None:
            hold_c.labels(
                tenant_id=assessment.tenant_id,
                status=RefundHoldStatus.ACTIVE.value,
            ).inc()
        return _refund_assessment_to_response(assessment)

    @application.get(
        "/v1/refunds/assessments",
        response_model=RefundAssessmentListResponse,
        responses={500: {"description": "Refund fraud engine not initialized."}},
        tags=["refunds"],
    )
    async def refund_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        account_id: str | None = None,
        risk_level: RefundRiskLevel | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> RefundAssessmentListResponse | JSONResponse:
        """List refund fraud assessments with optional filters."""
        engine: RefundFraudDefenseEngine | None = getattr(request.app.state, "refund_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Refund fraud engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            account_id=account_id,
            risk_level=risk_level,
            limit=limit,
        )
        return RefundAssessmentListResponse(
            total=len(items),
            assessments=[_refund_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/refunds/holds",
        response_model=RefundHoldListResponse,
        responses={500: {"description": "Refund fraud engine not initialized."}},
        tags=["refunds"],
    )
    async def refund_list_holds_endpoint(
        request: Request,
        tenant_id: str | None = None,
        status: RefundHoldStatus | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> RefundHoldListResponse | JSONResponse:
        """List reversible refund payout holds."""
        engine: RefundFraudDefenseEngine | None = getattr(request.app.state, "refund_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Refund fraud engine not initialized."},
            )
        items = engine.store.list_holds(tenant_id=tenant_id, status=status, limit=limit)
        return RefundHoldListResponse(
            total=len(items),
            holds=[_refund_hold_to_response(item) for item in items],
        )

    @application.post(
        "/v1/refunds/holds/{hold_id}/resolve",
        response_model=RefundHoldResponse,
        responses={
            400: {"description": "Invalid resolution outcome."},
            404: {"description": "Refund hold not found."},
            500: {"description": "Refund fraud engine not initialized."},
        },
        tags=["refunds"],
    )
    async def refund_resolve_hold_endpoint(
        request: Request,
        hold_id: str,
        payload: RefundHoldResolveRequest,
    ) -> RefundHoldResponse | JSONResponse:
        """Resolve an active refund payout hold."""
        engine: RefundFraudDefenseEngine | None = getattr(request.app.state, "refund_engine", None)
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Refund fraud engine not initialized."},
            )
        try:
            hold = engine.resolve_hold(
                hold_id,
                outcome=payload.outcome,
                note=payload.note,
            )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        hold_c = getattr(request.app.state, "refund_holds_counter", None)
        if hold_c is not None:
            hold_c.labels(
                tenant_id=hold.tenant_id,
                status=RefundHoldStatus(hold.status).value,
            ).inc()
        return _refund_hold_to_response(hold)

    @application.get(
        "/v1/refunds/metrics",
        response_model=dict[str, Any],
        tags=["refunds"],
    )
    async def refund_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the refund defense engine."""
        engine: RefundFraudDefenseEngine | None = getattr(request.app.state, "refund_engine", None)
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_holds": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    @application.post(
        "/v1/subscriptions/evaluate",
        response_model=SubscriptionAssessmentResponse,
        responses={500: {"description": "Subscription abuse engine not initialized."}},
        tags=["subscriptions"],
    )
    async def subscription_evaluate_endpoint(
        request: Request,
        payload: SubscriptionEvaluateRequest,
    ) -> SubscriptionAssessmentResponse | JSONResponse:
        """Evaluate a subscription or free-trial event for farming, cycling, or churn abuse."""
        engine: SubscriptionAbuseDefenseEngine | None = getattr(
            request.app.state, "subscription_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Subscription abuse engine not initialized."},
            )
        event = SubscriptionEvent(
            account_id=payload.account_id,
            subscription_id=payload.subscription_id,
            merchant_id=payload.merchant_id,
            amount=payload.amount,
            action_type=payload.action_type,
            plan_tier=payload.plan_tier,
            card_fingerprint=payload.card_fingerprint,
            email=payload.email,
            device_id=payload.device_id,
            ip_address=payload.ip_address,
            is_virtual_or_prepaid_card=payload.is_virtual_or_prepaid_card,
            rebill_failed=payload.rebill_failed,
            prior_abuse_flag=payload.prior_abuse_flag,
            tenant_id=payload.tenant_id,
            metadata=payload.metadata,
        )
        assessment = engine.evaluate_event(event)
        eval_c = getattr(request.app.state, "subscription_evaluations_counter", None)
        if eval_c is not None:
            eval_c.labels(
                tenant_id=assessment.tenant_id,
                risk_level=SubscriptionRiskLevel(assessment.risk_level).value,
                action=SubscriptionDefenseAction(assessment.defense_action).value,
            ).inc()
        sig_c = getattr(request.app.state, "subscription_signals_counter", None)
        if sig_c is not None:
            for sig in assessment.signals:
                sig_c.labels(
                    tenant_id=assessment.tenant_id,
                    signal_type=SubscriptionSignalType(sig.signal_type).value,
                ).inc()
        freeze_c = getattr(request.app.state, "subscription_freezes_counter", None)
        if freeze_c is not None and assessment.freeze_id is not None:
            freeze_c.labels(
                tenant_id=assessment.tenant_id,
                status=SubscriptionFreezeStatus.ACTIVE.value,
            ).inc()
        return _subscription_assessment_to_response(assessment)

    @application.get(
        "/v1/subscriptions/assessments",
        response_model=SubscriptionAssessmentListResponse,
        responses={500: {"description": "Subscription abuse engine not initialized."}},
        tags=["subscriptions"],
    )
    async def subscription_list_assessments_endpoint(
        request: Request,
        tenant_id: str | None = None,
        account_id: str | None = None,
        risk_level: SubscriptionRiskLevel | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> SubscriptionAssessmentListResponse | JSONResponse:
        """List subscription abuse assessments with optional filters."""
        engine: SubscriptionAbuseDefenseEngine | None = getattr(
            request.app.state, "subscription_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Subscription abuse engine not initialized."},
            )
        items = engine.store.list_assessments(
            tenant_id=tenant_id,
            account_id=account_id,
            risk_level=risk_level,
            limit=limit,
        )
        return SubscriptionAssessmentListResponse(
            total=len(items),
            assessments=[_subscription_assessment_to_response(item) for item in items],
        )

    @application.get(
        "/v1/subscriptions/freezes",
        response_model=SubscriptionFreezeListResponse,
        responses={500: {"description": "Subscription abuse engine not initialized."}},
        tags=["subscriptions"],
    )
    async def subscription_list_freezes_endpoint(
        request: Request,
        tenant_id: str | None = None,
        status: SubscriptionFreezeStatus | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> SubscriptionFreezeListResponse | JSONResponse:
        """List reversible subscription freezes."""
        engine: SubscriptionAbuseDefenseEngine | None = getattr(
            request.app.state, "subscription_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Subscription abuse engine not initialized."},
            )
        items = engine.store.list_freezes(tenant_id=tenant_id, status=status, limit=limit)
        return SubscriptionFreezeListResponse(
            total=len(items),
            freezes=[_subscription_freeze_to_response(item) for item in items],
        )

    @application.post(
        "/v1/subscriptions/freezes/{freeze_id}/resolve",
        response_model=SubscriptionFreezeResponse,
        responses={
            400: {"description": "Invalid resolution outcome."},
            404: {"description": "Subscription freeze not found."},
            500: {"description": "Subscription abuse engine not initialized."},
        },
        tags=["subscriptions"],
    )
    async def subscription_resolve_freeze_endpoint(
        request: Request,
        freeze_id: str,
        payload: SubscriptionFreezeResolveRequest,
    ) -> SubscriptionFreezeResponse | JSONResponse:
        """Resolve an active subscription freeze."""
        engine: SubscriptionAbuseDefenseEngine | None = getattr(
            request.app.state, "subscription_engine", None
        )
        if engine is None:
            return JSONResponse(
                status_code=500,
                content={"detail": "Subscription abuse engine not initialized."},
            )
        try:
            freeze = engine.resolve_freeze(
                freeze_id,
                outcome=payload.outcome,
                note=payload.note,
            )
        except KeyError as exc:
            return JSONResponse(status_code=404, content={"detail": str(exc)})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})
        freeze_c = getattr(request.app.state, "subscription_freezes_counter", None)
        if freeze_c is not None:
            freeze_c.labels(
                tenant_id=freeze.tenant_id,
                status=SubscriptionFreezeStatus(freeze.status).value,
            ).inc()
        return _subscription_freeze_to_response(freeze)

    @application.get(
        "/v1/subscriptions/metrics",
        response_model=dict[str, Any],
        tags=["subscriptions"],
    )
    async def subscription_metrics_endpoint(
        request: Request,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        """Return operational summary metrics for the subscription abuse defense engine."""
        engine: SubscriptionAbuseDefenseEngine | None = getattr(
            request.app.state, "subscription_engine", None
        )
        if engine is None:
            return {"status": "uninitialized", "total_assessments": 0, "total_freezes": 0}
        return {**engine.store.summary(tenant_id=tenant_id), "status": "operational"}

    @application.get(
        "/v1/routing/status",
        response_model=RoutingStatusResponse,
        responses={503: {"description": "Model not loaded."}},
        tags=["routing"],
    )
    async def routing_status(request: Request) -> RoutingStatusResponse | JSONResponse:
        """Inspect multi-model routing topology, weights, and canary telemetry status."""
        loaded = getattr(request.app.state, "model", None)
        if loaded is None:
            return JSONResponse(status_code=503, content={"detail": "Model not loaded."})
        router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
        champ_ver = _model_version(loaded)
        if router is None:
            return RoutingStatusResponse(
                champion_model_version=champ_ver,
                challenger_model_version=None,
                routing_policy=RoutingPolicy().to_dict(),
                metrics=RoutingMetricsTracker().get_summary(),
                canary_status="healthy",
                rollback_reason=None,
            )
        return RoutingStatusResponse(
            champion_model_version=router.champion_version,
            challenger_model_version=router.challenger_version,
            routing_policy=router.policy.to_dict(),
            metrics=router.metrics.get_summary(),
            canary_status=router.metrics.canary_status.value,
            rollback_reason=router.metrics.rollback_reason,
        )

    @application.post(
        "/v1/routing/rollback",
        response_model=RoutingStatusResponse,
        responses={503: {"description": "Model not loaded."}},
        tags=["routing"],
    )
    async def routing_rollback(
        request: Request,
        reason: str = "Operational rollback triggered via API",
    ) -> RoutingStatusResponse | JSONResponse:
        """Trigger manual operational rollback of canary routing back to Champion."""
        loaded = getattr(request.app.state, "model", None)
        if loaded is None:
            return JSONResponse(status_code=503, content={"detail": "Model not loaded."})
        router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
        if router is not None:
            router.metrics.trigger_rollback(reason)
        return await routing_status(request)

    @application.post(
        "/v1/routing/reset",
        response_model=RoutingStatusResponse,
        responses={503: {"description": "Model not loaded."}},
        tags=["routing"],
    )
    async def routing_reset(request: Request) -> RoutingStatusResponse | JSONResponse:
        """Reset canary divergence metrics and operational status back to HEALTHY."""
        loaded = getattr(request.app.state, "model", None)
        if loaded is None:
            return JSONResponse(status_code=503, content={"detail": "Model not loaded."})
        router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
        if router is not None:
            router.metrics.reset_canary()
        return await routing_status(request)

    @application.get(
        "/v1/pipeline/topology",
        response_model=PipelineTopologyResponse,
        responses={404: {"description": "Decision graph pipeline is not enabled."}},
        tags=["pipeline"],
    )
    async def pipeline_topology(request: Request) -> PipelineTopologyResponse | JSONResponse:
        """Inspect the registered decision graph pipeline topology and execution plan."""
        graph: DecisionGraph | None = getattr(request.app.state, "pipeline_graph", None)
        if graph is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )
        data = graph.to_dict()
        return PipelineTopologyResponse(
            name=data["name"],
            node_count=data["node_count"],
            edge_count=data["edge_count"],
            nodes=data["nodes"],
            edges=data["edges"],
            execution_plan=data["execution_plan"],
        )

    @application.post(
        "/v1/pipeline/score",
        response_model=PipelineScoreResponse,
        responses={404: {"description": "Decision graph pipeline is not enabled."}},
        tags=["pipeline"],
    )
    async def pipeline_score(
        payload: PipelineScoreRequest,
        request: Request,
    ) -> PipelineScoreResponse | JSONResponse:
        """Execute the real-time decision graph pipeline for a single transaction."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )

        metadata = {"explain": payload.explain}
        result = await executor.execute(payload.transaction, metadata=metadata)

        stage_dur_hist: Histogram | None = getattr(
            request.app.state, "pipeline_stage_duration_histogram", None
        )
        if stage_dur_hist is not None:
            for node_name, stage_res in result.stage_results.items():
                stage_dur_hist.labels(
                    stage=node_name,
                    status=stage_res.status.value,
                ).observe(stage_res.latency_ms / 1000.0)

        exec_counter: Counter | None = getattr(
            request.app.state, "pipeline_executions_counter", None
        )
        if exec_counter is not None:
            exec_counter.labels(
                status="success" if result.success else "failed",
                degraded=str(result.degraded).lower(),
            ).inc()

        cache_hits_counter: Counter | None = getattr(
            request.app.state, "pipeline_cache_hits_counter", None
        )
        if cache_hits_counter is not None:
            for stage_name, stage_res in result.stage_results.items():
                if stage_res.cached:
                    cache_hits_counter.labels(stage=stage_name).inc()

        cache_misses_counter: Counter | None = getattr(
            request.app.state, "pipeline_cache_misses_counter", None
        )
        if cache_misses_counter is not None:
            for stage_name, stage_res in result.stage_results.items():
                node_obj = executor.graph.nodes.get(stage_name)
                if not stage_res.cached and (
                    executor.cache.get_policy(stage_name) is not None
                    or getattr(node_obj, "cache_policy", None) is not None
                ):
                    cache_misses_counter.labels(stage=stage_name).inc()

        spec_exec_counter: Counter | None = getattr(
            request.app.state, "pipeline_speculative_executions_counter", None
        )
        if spec_exec_counter is not None and result.speculative_executed:
            spec_exec_counter.inc()

        spec_hit_counter: Counter | None = getattr(
            request.app.state, "pipeline_speculative_hits_counter", None
        )
        if spec_hit_counter is not None and result.speculative_hit:
            spec_hit_counter.inc()

        pipe_cb_counter: Counter | None = getattr(
            request.app.state, "pipeline_circuit_short_circuits_counter", None
        )
        if pipe_cb_counter is not None and result.circuit_short_circuits:
            for stage_name in result.circuit_short_circuits:
                pipe_cb_counter.labels(stage=stage_name).inc()

        sink: AuditSink = getattr(request.app.state, "audit_sink", resolved_audit_sink)
        loaded_model_for_audit: FraudModel | None = getattr(request.app.state, "model", None)
        try:
            audit_event = build_scoring_audit_event(
                model_version=(
                    _model_version(loaded_model_for_audit)
                    if loaded_model_for_audit is not None
                    else "pipeline"
                ),
                dataset_fingerprint=(
                    str(loaded_model_for_audit.metadata.get("dataset_fingerprint", ""))
                    if loaded_model_for_audit is not None
                    else "pipeline"
                ),
                threshold=(
                    loaded_model_for_audit.threshold if loaded_model_for_audit is not None else 0.5
                ),
                features=[payload.transaction],
                fallback_applied=result.degraded,
                fallback_reason="pipeline_degraded" if result.degraded else None,
                predictions=[
                    {
                        "fraud_probability": result.fraud_probability,
                        "raw_probability": result.raw_probability,
                        "is_fraud": result.is_fraud,
                        "decision": result.decision,
                        "matched_rule": result.matched_rule,
                        "rule_action": result.rule_action,
                        "contributions": result.contributions,
                        "explanation": None,
                    }
                ],
                request_id=getattr(request.state, "request_id", None),
                execution_trace=result.to_dict(),
                pipeline_stages=[s.to_dict() for s in result.stage_results.values()],
                degraded_nodes=result.degraded_nodes,
                cache_hits=result.cache_hits,
                cache_misses=result.cache_misses,
                speculative_executed=result.speculative_executed,
                speculative_hit=result.speculative_hit,
                circuit_short_circuits=result.circuit_short_circuits,
            )
            await run_in_threadpool(sink.emit, audit_event)
        except Exception:
            logger.exception("Failed to emit pipeline scoring audit event.")

        return PipelineScoreResponse(
            execution_id=result.execution_id,
            decision=result.decision,
            is_fraud=result.is_fraud,
            fraud_probability=result.fraud_probability,
            raw_probability=result.raw_probability,
            matched_rule=result.matched_rule,
            rule_action=result.rule_action,
            contributions=result.contributions,
            total_latency_ms=result.total_latency_ms,
            degraded=result.degraded,
            degraded_nodes=result.degraded_nodes,
            execution_path=result.execution_path,
            stage_results={k: v.to_dict() for k, v in result.stage_results.items()},
            circuit_short_circuits=result.circuit_short_circuits,
        )

    @application.get(
        "/v1/pipeline/cache/stats",
        response_model=PipelineCacheStatsResponse,
        responses={
            404: {"description": "Decision graph pipeline or cache is not enabled."},
        },
        tags=["pipeline"],
    )
    async def pipeline_cache_stats(
        request: Request,
    ) -> PipelineCacheStatsResponse | JSONResponse:
        """Retrieve operational statistics for pipeline node caching."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )
        if not executor.enable_cache:
            return JSONResponse(
                status_code=404,
                content={"detail": "Pipeline caching is not enabled."},
            )
        return PipelineCacheStatsResponse(**executor.cache.stats_dict())

    @application.post(
        "/v1/pipeline/cache/clear",
        response_model=PipelineCacheClearResponse,
        responses={
            404: {"description": "Decision graph pipeline or cache is not enabled."},
        },
        tags=["pipeline"],
    )
    async def pipeline_cache_clear(
        request: Request,
    ) -> PipelineCacheClearResponse | JSONResponse:
        """Clear all cached entries across all pipeline stages."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )
        if not executor.enable_cache:
            return JSONResponse(
                status_code=404,
                content={"detail": "Pipeline caching is not enabled."},
            )
        executor.cache.clear()
        return PipelineCacheClearResponse(
            status="cleared",
            message="Pipeline cache cleared successfully.",
        )

    @application.post(
        "/v1/pipeline/replay",
        response_model=PipelineReplayResponse,
        responses={
            400: {"description": "Invalid audit log path or parameter error."},
            404: {"description": "Decision graph pipeline is not enabled or file not found."},
        },
        tags=["pipeline"],
    )
    async def pipeline_replay(
        payload: PipelineReplayRequest,
        request: Request,
    ) -> PipelineReplayResponse | JSONResponse:
        """Replay historical scoring events from an audit log through the active decision graph."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )

        def _check_files() -> str | None:
            log_p = Path(payload.audit_log_path)
            if not log_p.is_file():
                return f"Audit log file not found: {payload.audit_log_path}"
            if payload.data_path is not None:
                d_p = Path(payload.data_path)
                if not d_p.is_file():
                    return f"External data file not found: {payload.data_path}"
            return None

        file_error = await run_in_threadpool(_check_files)
        if file_error is not None:
            return JSONResponse(status_code=404, content={"detail": file_error})

        try:
            report = await run_in_threadpool(
                replay_audit_log_through_pipeline,
                Path(payload.audit_log_path),
                executor,
                data_path=payload.data_path,
                tolerance=payload.tolerance,
                max_discrepancies_to_record=payload.max_discrepancies,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        rep_counter: Counter | None = getattr(
            request.app.state, "pipeline_replay_evaluations_counter", None
        )
        if rep_counter is not None:
            rep_counter.labels(status=report.status.lower()).inc()

        disc_counter: Counter | None = getattr(
            request.app.state, "pipeline_replay_discrepancies_counter", None
        )
        if disc_counter is not None and report.score_discrepancies > 0:
            disc_counter.inc(report.score_discrepancies)

        sink: AuditSink = getattr(request.app.state, "audit_sink", resolved_audit_sink)
        try:
            audit_ev = build_pipeline_replay_audit_event(
                pipeline_name=executor.graph.name,
                audit_source=str(payload.audit_log_path),
                replayed_events=report.replayed_events,
                total_transactions=report.total_transactions,
                score_discrepancies=report.score_discrepancies,
                decision_flips=report.decision_flips,
                flip_rate=report.flip_rate,
                status=report.status,
                transition_matrix=report.transition_matrix.to_dict(),
                mean_latency_ms=report.mean_latency_ms,
                p95_latency_ms=report.p95_latency_ms,
                metadata={"tolerance": payload.tolerance},
            )
            await run_in_threadpool(sink.emit, audit_ev)
        except Exception:
            logger.exception("Failed to emit pipeline replay audit event.")

        rep_dict = report.to_dict()
        return PipelineReplayResponse(**rep_dict)

    @application.post(
        "/v1/pipeline/counterfactual",
        response_model=PipelineCounterfactualResponse,
        responses={
            400: {"description": "Validation or cost parameter error."},
        },
        tags=["pipeline"],
    )
    async def pipeline_counterfactual(
        payload: PipelineCounterfactualRequest,
    ) -> PipelineCounterfactualResponse | JSONResponse:
        """Evaluate counterfactual policy shifts, decision turnover, and workload/cost impact."""
        candidate_th = TieredThresholds(
            review_threshold=payload.candidate_review_threshold,
            deny_threshold=payload.candidate_deny_threshold,
        )

        baseline_th: TieredThresholds | None = None
        if (
            payload.baseline_review_threshold is not None
            and payload.baseline_deny_threshold is not None
        ):
            baseline_th = TieredThresholds(
                review_threshold=payload.baseline_review_threshold,
                deny_threshold=payload.baseline_deny_threshold,
            )

        try:
            cf_eval = await run_in_threadpool(
                optimize_counterfactual_pipeline,
                probabilities=payload.probabilities,
                candidate_thresholds=candidate_th,
                baseline_thresholds=baseline_th,
                baseline_decisions=payload.baseline_decisions,
                y_true=payload.y_true,
                manual_review_cost=payload.manual_review_cost,
                false_deny_cost=payload.false_deny_cost,
                missed_fraud_cost=payload.missed_fraud_cost,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        cf_dict = cf_eval.to_dict()
        return PipelineCounterfactualResponse(**cf_dict)

    @application.get(
        "/v1/pipeline/circuits",
        response_model=PipelineCircuitStatusResponse,
        responses={
            404: {"description": "Decision graph pipeline or circuit breakers not enabled."},
        },
        tags=["pipeline"],
    )
    async def pipeline_circuits_status(
        request: Request,
    ) -> PipelineCircuitStatusResponse | JSONResponse:
        """Inspect the current health and state of all pipeline stage circuit breakers."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )
        if not executor.enable_circuit_breaker:
            return JSONResponse(
                status_code=404,
                content={"detail": "Pipeline stage circuit breakers are not enabled."},
            )
        return PipelineCircuitStatusResponse(**executor.circuits.summary())

    @application.post(
        "/v1/pipeline/circuits/reset",
        response_model=PipelineCircuitResetResponse,
        responses={
            404: {"description": "Decision graph pipeline or circuit breakers not enabled."},
        },
        tags=["pipeline"],
    )
    async def pipeline_circuits_reset(
        payload: PipelineCircuitResetRequest,
        request: Request,
    ) -> PipelineCircuitResetResponse | JSONResponse:
        """Manually reset tripped stage circuit breakers back to CLOSED state."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )
        if not executor.enable_circuit_breaker:
            return JSONResponse(
                status_code=404,
                content={"detail": "Pipeline stage circuit breakers are not enabled."},
            )

        reset_nodes = executor.circuits.reset(payload.stage_name)
        pipe_gauge: Gauge | None = getattr(request.app.state, "pipeline_circuit_state_gauge", None)
        if pipe_gauge is not None:
            for node_name in reset_nodes:
                pipe_gauge.labels(stage=node_name).set(0.0)

        return PipelineCircuitResetResponse(
            status="reset",
            reset_nodes=reset_nodes,
            message=f"Reset circuit breaker state for {len(reset_nodes)} stage(s).",
        )

    @application.post(
        "/v1/pipeline/chaos",
        response_model=PipelineChaosResponse,
        responses={
            400: {"description": "Invalid fault specification or parameters."},
            404: {"description": "Decision graph pipeline is not enabled."},
        },
        tags=["pipeline"],
    )
    async def pipeline_chaos(
        payload: PipelineChaosRequest,
        request: Request,
    ) -> PipelineChaosResponse | JSONResponse:
        """Inject deterministic faults into pipeline stages to evaluate fault isolation and SLAs."""
        executor: DecisionGraphExecutor | None = getattr(
            request.app.state, "pipeline_executor", None
        )
        if executor is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Decision graph pipeline is not enabled on this service."},
            )

        try:
            converted_specs: list[StageFaultSpec] = [
                StageFaultSpec(
                    node_name=s.node_name,
                    fault_type=StageFaultType(s.fault_type),
                    start_index=s.start_index,
                    end_index=s.end_index,
                    latency_ms=s.latency_ms,
                    error_message=s.error_message,
                )
                for s in payload.fault_specs
            ]
        except (ValueError, KeyError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        try:
            report = await run_in_threadpool(
                simulate_pipeline_chaos,
                payload.records,
                executor.graph,
                converted_specs,
                sla_budget_ms=payload.sla_budget_ms,
                enable_circuit_breaker=payload.enable_circuit_breaker,
                circuit_failure_threshold=payload.circuit_failure_threshold,
                circuit_recovery_timeout_seconds=payload.circuit_recovery_timeout_seconds,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        chaos_counter: Counter | None = getattr(
            request.app.state, "pipeline_chaos_simulations_counter", None
        )
        if chaos_counter is not None:
            chaos_counter.labels(status=report.status).inc()

        sink: AuditSink = getattr(request.app.state, "audit_sink", resolved_audit_sink)
        loaded_model_for_audit: FraudModel | None = getattr(request.app.state, "model", None)
        try:
            audit_ev = build_pipeline_chaos_audit_event(
                chaos_report=report,
                model_version=(
                    _model_version(loaded_model_for_audit)
                    if loaded_model_for_audit is not None
                    else "pipeline"
                ),
                dataset_fingerprint=(
                    str(loaded_model_for_audit.metadata.get("dataset_fingerprint", ""))
                    if loaded_model_for_audit is not None
                    else "pipeline"
                ),
            )
            await run_in_threadpool(sink.emit, audit_ev)
        except Exception:
            logger.exception("Failed to emit pipeline chaos audit event.")

        rep_dict = report.to_dict()
        return PipelineChaosResponse(**rep_dict)

    @application.post(
        "/v1/feedback/labels",
        response_model=DelayedLabelIngestionResponse,
        responses={400: {"description": "Invalid label record format or validation error."}},
        tags=["feedback"],
    )
    async def ingest_feedback_labels(
        payload: DelayedLabelIngestionRequest,
        request: Request,
    ) -> DelayedLabelIngestionResponse | JSONResponse:
        """Ingest asynchronous ground-truth feedback labels into the operational store."""
        store: LabelIngestionStore = request.app.state.label_store
        sink: AuditSink = getattr(request.app.state, "audit_sink", resolved_audit_sink)
        counter: Counter | None = getattr(request.app.state, "delayed_labels_counter", None)

        converted_records: list[DelayedLabelRecord] = []
        for item in payload.labels:
            try:
                rec = DelayedLabelRecord(
                    transaction_id=item.transaction_id,
                    event_timestamp=item.event_timestamp,
                    label_timestamp=item.label_timestamp,
                    dispute_type=DisputeType(item.dispute_type),
                    is_fraud=item.is_fraud,
                    amount=item.amount,
                    label_source=LabelSource(item.label_source),
                    entity_key=item.entity_key,
                    notes=item.notes,
                )
                converted_records.append(rec)
            except (ValueError, FeedbackError) as exc:
                return JSONResponse(status_code=400, content={"detail": str(exc)})

        ingested_count = 0
        for rec in converted_records:
            added = store.ingest_record(rec)
            if added:
                ingested_count += 1
                if counter is not None:
                    counter.labels(
                        dispute_type=rec.dispute_type.value,
                        is_fraud=str(rec.is_fraud).lower(),
                    ).inc()

                try:
                    audit_ev = build_delayed_label_audit_event(
                        record=rec,
                        ingestion_status="ingested",
                    )
                    await run_in_threadpool(sink.emit, audit_ev)
                except Exception:
                    logger.exception("Failed to emit delayed label audit event.")

        return DelayedLabelIngestionResponse(
            status="ingested",
            ingested_count=ingested_count,
            total_stored=len(store),
        )

    @application.get(
        "/v1/feedback/surveillance",
        response_model=FeedbackSurveillanceResponse,
        responses={400: {"description": "Surveillance parameter or calculation error."}},
        tags=["feedback"],
    )
    async def feedback_surveillance(
        request: Request,
        audit_log_path: str | None = None,
        target_maturity_level: float = 0.90,
        min_precision: float | None = None,
        min_auprc: float | None = None,
        max_fpr: float | None = None,
        max_missed_fraud_rate: float | None = None,
        min_matured_transactions: int | None = None,
    ) -> FeedbackSurveillanceResponse | JSONResponse:
        """Surveil realized model performance on cohorts and trigger retraining."""
        store: LabelIngestionStore = request.app.state.label_store
        analyzer: FeedbackSurveillanceAnalyzer = request.app.state.feedback_surveillance_analyzer
        base_policy: RetrainingTriggerPolicy = request.app.state.retraining_policy
        sink: AuditSink = getattr(request.app.state, "audit_sink", resolved_audit_sink)

        log_path_str = audit_log_path
        if not log_path_str:
            if isinstance(sink, JsonlAuditSink):
                log_path_str = str(sink.path)
            else:
                log_path_str = os.getenv(AUDIT_LOG_ENVIRONMENT_VARIABLE)

        def _log_exists(path_str: str | None) -> bool:
            return bool(path_str and Path(path_str).is_file())

        has_log = await run_in_threadpool(_log_exists, log_path_str)
        if not has_log:
            empty_rep = RealizedMetricsReport(
                total_transactions=0,
                actual_fraud_count=0,
                actual_fraud_rate=0.0,
                predicted_positive_count=0,
                true_positives=0,
                false_positives=0,
                true_negatives=0,
                false_negatives=0,
                realized_precision=0.0,
                realized_recall=0.0,
                realized_f1=0.0,
                realized_fpr=0.0,
                realized_auprc=0.0,
                total_fraud_loss=0.0,
                prevented_fraud_amount=0.0,
                missed_fraud_amount=0.0,
                false_positive_cost=0.0,
                net_financial_savings=0.0,
                decision_counts={},
            )
            return FeedbackSurveillanceResponse(
                realized_metrics=empty_rep.to_dict(),
                trigger_event=None,
                matured_cohort_count=0,
                total_matured_transactions=0,
                audit_log_path=log_path_str,
            )

        resolved_log_path = cast(str, log_path_str)
        try:
            matched = await run_in_threadpool(match_labels_with_audit_log, resolved_log_path, store)
            cohorts = partition_into_cohorts(matched)
            curve = LabelMaturationCurve.fit_from_records(matched)
            now = time.time()
            matured_cohorts = curve.filter_mature_cohorts(
                cohorts, now, min_maturation_fraction=target_maturity_level
            )
            matured_records = [r for c in matured_cohorts for r in c.records]

            active_policy = base_policy
            if any(
                v is not None
                for v in (
                    min_precision,
                    min_auprc,
                    max_fpr,
                    max_missed_fraud_rate,
                    min_matured_transactions,
                )
            ):
                active_policy = RetrainingTriggerPolicy(
                    min_precision=(
                        min_precision if min_precision is not None else base_policy.min_precision
                    ),
                    min_auprc=min_auprc if min_auprc is not None else base_policy.min_auprc,
                    max_fpr=max_fpr if max_fpr is not None else base_policy.max_fpr,
                    max_missed_fraud_rate=(
                        max_missed_fraud_rate
                        if max_missed_fraud_rate is not None
                        else base_policy.max_missed_fraud_rate
                    ),
                    min_matured_transactions=(
                        min_matured_transactions
                        if min_matured_transactions is not None
                        else base_policy.min_matured_transactions
                    ),
                    recommended_retrain_window_days=base_policy.recommended_retrain_window_days,
                    recommended_temporal_gap_days=base_policy.recommended_temporal_gap_days,
                )

            report, trigger = analyzer.evaluate_cohort(matured_records, policy=active_policy)
        except (ValueError, FeedbackError) as exc:
            return JSONResponse(status_code=400, content={"detail": str(exc)})

        auprc_gauge: Gauge | None = getattr(request.app.state, "realized_auprc_gauge", None)
        prec_gauge: Gauge | None = getattr(request.app.state, "realized_precision_gauge", None)
        rec_gauge: Gauge | None = getattr(request.app.state, "realized_recall_gauge", None)
        trig_counter: Counter | None = getattr(
            request.app.state, "retraining_triggers_counter", None
        )

        if auprc_gauge is not None:
            auprc_gauge.set(report.realized_auprc)
        if prec_gauge is not None:
            prec_gauge.set(report.realized_precision)
        if rec_gauge is not None:
            rec_gauge.set(report.realized_recall)

        if trigger is not None:
            if trig_counter is not None:
                trig_counter.inc()
            try:
                audit_ev = build_retraining_trigger_audit_event(trigger_event=trigger)
                await run_in_threadpool(sink.emit, audit_ev)
            except Exception:
                logger.exception("Failed to emit retraining trigger audit event.")

        return FeedbackSurveillanceResponse(
            realized_metrics=report.to_dict(),
            trigger_event=trigger.to_dict() if trigger is not None else None,
            matured_cohort_count=len(matured_cohorts),
            total_matured_transactions=len(matured_records),
            audit_log_path=log_path_str,
        )

    @application.get(
        "/v1/feedback/maturation",
        response_model=FeedbackMaturationResponse,
        tags=["feedback"],
    )
    async def feedback_maturation(
        request: Request,
    ) -> FeedbackMaturationResponse:
        """Return empirical label maturation delay quantiles from ingested feedback labels."""
        store: LabelIngestionStore = request.app.state.label_store
        curve = LabelMaturationCurve.fit_from_records(store.all_records())
        return FeedbackMaturationResponse(**curve.to_dict())

    @application.post(
        "/v1/models/reload",
        response_model=ModelReloadResponse,
        responses={400: {"description": "Invalid artifact or attestation failure."}},
        tags=["models"],
    )
    async def reload_model_endpoint(
        request: Request,
        payload: ModelReloadRequest,
    ) -> ModelReloadResponse | JSONResponse:
        """Hot-reload model weights and metadata into memory with zero downtime."""
        target_path_str = payload.model_path or getattr(request.app.state, "model_path", None)
        if not target_path_str:
            return JSONResponse(
                status_code=400,
                content={"detail": "No model path provided or configured in service state."},
            )
        target_path = Path(target_path_str)
        path_exists = await run_in_threadpool(target_path.exists)
        if not path_exists:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Target model path does not exist: {target_path}"},
            )

        promotions_counter: Counter | None = getattr(
            request.app.state, "model_promotions_counter", None
        )
        sink: AuditSink = request.app.state.audit_sink

        # Verify certified candidate attestation if requested or key provided
        verified = True
        attestation_dict: dict[str, Any] = {}
        if payload.require_attestation or payload.trusted_key_path is not None:
            is_valid, msg, attestation_dict = await run_in_threadpool(
                verify_certified_candidate,
                target_path,
                trusted_public_key_path=payload.trusted_key_path,
                require_signature=payload.require_attestation,
                strict=payload.strict,
            )
            if not is_valid:
                if promotions_counter is not None:
                    promotions_counter.labels(promotion_type="reload", status="failed").inc()
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Attestation verification failed: {msg}"},
                )
            verified = True

        try:
            new_model = await run_in_threadpool(load_model, target_path)
        except (ModelArtifactError, OSError, ValueError, TypeError) as exc:
            if promotions_counter is not None:
                promotions_counter.labels(promotion_type="reload", status="failed").inc()
            return JSONResponse(
                status_code=400,
                content={"detail": f"Failed to load model from {target_path}: {exc}"},
            )

        old_model: FraudModel | None = getattr(request.app.state, "model", None)
        old_ver = _model_version(old_model) if old_model else "unknown"
        new_ver = _model_version(new_model)

        # Atomic in-memory hot-reload
        request.app.state.model = new_model
        request.app.state.model_version = new_ver
        request.app.state.model_path = target_path

        router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
        if router is not None:
            router.champion_model = new_model

        if promotions_counter is not None:
            promotions_counter.labels(promotion_type="reload", status="success").inc()

        audit_ev = build_model_promoted_audit_event(
            previous_champion_version=old_ver,
            new_champion_version=new_ver,
            promotion_type="reload",
            canary_percentage=100.0,
            attestation_digest=attestation_dict.get("attestation_digest"),
            promoted_by="api_model_reload",
            status="reloaded",
        )
        await run_in_threadpool(sink.emit, audit_ev)

        return ModelReloadResponse(
            status="reloaded",
            previous_model_version=old_ver,
            new_model_version=new_ver,
            artifact_path=str(target_path),
            verified=verified,
            message="Model successfully reloaded with zero downtime.",
        )

    @application.post(
        "/v1/models/promote",
        response_model=ModelPromoteResponse,
        responses={400: {"description": "Promotion rejection or verification failure."}},
        tags=["models"],
    )
    async def promote_model_endpoint(
        request: Request,
        payload: ModelPromoteRequest,
    ) -> ModelPromoteResponse | JSONResponse:
        """Promote candidate model to Canary or Champion."""
        target_path = Path(payload.candidate_path)
        path_exists = await run_in_threadpool(target_path.exists)
        if not path_exists:
            return JSONResponse(
                status_code=400,
                content={"detail": f"Candidate artifact path does not exist: {target_path}"},
            )

        promotions_counter: Counter | None = getattr(
            request.app.state, "model_promotions_counter", None
        )
        sink: AuditSink = request.app.state.audit_sink

        # Attestation verification
        verified = True
        attestation_dict: dict[str, Any] = {}
        if payload.require_attestation or payload.trusted_key_path is not None:
            is_valid, msg, attestation_dict = await run_in_threadpool(
                verify_certified_candidate,
                target_path,
                trusted_public_key_path=payload.trusted_key_path,
                require_signature=payload.require_attestation,
                strict=payload.strict,
            )
            if not is_valid:
                if promotions_counter is not None:
                    promotions_counter.labels(
                        promotion_type=payload.promotion_type, status="rejected"
                    ).inc()
                return JSONResponse(
                    status_code=400,
                    content={"detail": f"Candidate verification gate failed: {msg}"},
                )

        try:
            cand_model = await run_in_threadpool(load_model, target_path)
        except (ModelArtifactError, OSError, ValueError, TypeError) as exc:
            if promotions_counter is not None:
                promotions_counter.labels(
                    promotion_type=payload.promotion_type, status="failed"
                ).inc()
            return JSONResponse(
                status_code=400,
                content={"detail": f"Failed to load candidate model: {exc}"},
            )

        old_champion: FraudModel | None = getattr(request.app.state, "model", None)
        old_champ_ver = _model_version(old_champion) if old_champion else "unknown"
        cand_ver = _model_version(cand_model)

        router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
        norm_type = payload.promotion_type.lower()

        if norm_type == "canary":
            canary_pct = payload.canary_percentage
            weight = canary_pct / 100.0
            if router is None:
                router = ChampionChallengerRouter(
                    champion_model=old_champion or cand_model,
                    challenger_model=cand_model,
                    policy=RoutingPolicy(
                        strategy=TrafficSplitStrategy.CANARY,
                        challenger_weight=weight,
                    ),
                )
                request.app.state.router = router
            else:
                router.challenger_model = cand_model
                router.policy = RoutingPolicy(
                    strategy=TrafficSplitStrategy.CANARY,
                    challenger_weight=weight,
                )
                router.metrics.reset_canary()

            if promotions_counter is not None:
                promotions_counter.labels(promotion_type="canary", status="success").inc()

            audit_ev = build_model_promoted_audit_event(
                previous_champion_version=old_champ_ver,
                new_champion_version=cand_ver,
                promotion_type="canary",
                canary_percentage=canary_pct,
                attestation_digest=attestation_dict.get("attestation_digest"),
                promoted_by="api_model_promote",
                status="canary_active",
            )
            await run_in_threadpool(sink.emit, audit_ev)

            return ModelPromoteResponse(
                status="promoted",
                promotion_type="canary",
                champion_model_version=router.champion_version,
                challenger_model_version=router.challenger_version,
                canary_percentage=canary_pct,
                attestation_verified=verified,
                message=f"Candidate deployed as canary with {canary_pct:.1f}% traffic.",
            )

        # Full promotion to champion
        request.app.state.model = cand_model
        request.app.state.model_version = cand_ver
        request.app.state.model_path = target_path

        if router is not None:
            router.champion_model = cand_model
            router.challenger_model = None
            router.policy = RoutingPolicy(strategy=TrafficSplitStrategy.CHAMPION_ONLY)
            router.metrics.reset_canary()

        if promotions_counter is not None:
            promotions_counter.labels(promotion_type="full", status="success").inc()

        audit_ev = build_model_promoted_audit_event(
            previous_champion_version=old_champ_ver,
            new_champion_version=cand_ver,
            promotion_type="full",
            canary_percentage=100.0,
            attestation_digest=attestation_dict.get("attestation_digest"),
            promoted_by="api_model_promote",
            status="promoted",
        )
        await run_in_threadpool(sink.emit, audit_ev)

        return ModelPromoteResponse(
            status="promoted",
            promotion_type="full",
            champion_model_version=cand_ver,
            challenger_model_version=None,
            canary_percentage=100.0,
            attestation_verified=verified,
            message="Candidate successfully promoted to primary champion.",
        )

    @application.post(
        "/v1/retraining/trigger",
        response_model=RetrainingTriggerResponse,
        responses={400: {"description": "Retraining error or insufficient data."}},
        tags=["retraining"],
    )
    async def trigger_retraining_endpoint(
        request: Request,
        payload: RetrainingTriggerRequest,
    ) -> RetrainingTriggerResponse | JSONResponse:
        """Trigger automated closed-loop model retraining and challenger safety verification."""
        run_id = f"retrain_{uuid4().hex[:12]}"
        sink: AuditSink = request.app.state.audit_sink
        retrain_counter: Counter | None = getattr(
            request.app.state, "retraining_runs_counter", None
        )
        challenger_gauge: Gauge | None = getattr(
            request.app.state, "challenger_verification_gauge", None
        )

        champion_model: FraudModel | None = getattr(request.app.state, "model", None)
        champ_ver = _model_version(champion_model) if champion_model else "champion"

        # 1. Dataset materialization
        store: LabelIngestionStore = request.app.state.label_store
        audit_log_path_str: str | None = (
            payload.audit_log_path
            or getattr(request.app.state, "audit_log_path", None)
            or (str(sink.path) if hasattr(sink, "path") and sink.path is not None else None)
            or os.getenv(AUDIT_LOG_ENVIRONMENT_VARIABLE)
        )

        retrain_cfg = RetrainingConfig(
            estimator=payload.estimator,
            hyperparameters=payload.hyperparameters,
            holdout_gap_seconds=payload.holdout_gap_seconds,
            retrain_start_timestamp=payload.start_timestamp,
            retrain_end_timestamp=payload.end_timestamp,
        )

        try:
            builder = RetrainingDatasetBuilder(retrain_cfg)
            dataset = await run_in_threadpool(
                builder.build_from_audit_and_labels,
                audit_log_path_str or "",
                store,
            )
        except (RetrainingError, ValueError, OSError) as exc:
            if retrain_counter is not None:
                retrain_counter.labels(status="failed", trigger_reason=payload.trigger_reason).inc()
            return JSONResponse(
                status_code=400,
                content={"detail": f"Failed to materialize retraining dataset: {exc}"},
            )

        # 2. Train challenger
        trainer = ChallengerTrainer(retrain_cfg)
        try:
            cand_res = await run_in_threadpool(trainer.train, dataset)
        except (RetrainingError, ValueError, RuntimeError) as exc:
            if retrain_counter is not None:
                retrain_counter.labels(status="failed", trigger_reason=payload.trigger_reason).inc()
            return JSONResponse(
                status_code=400,
                content={"detail": f"Challenger training failed: {exc}"},
            )

        cand_ver = cand_res.model_version

        # 3. Verify against champion if champion is present
        v_passed = True
        v_report: ChallengerVerificationReport | None = None
        if champion_model is not None:
            verifier = ChallengerSafetyVerifier()
            try:
                v_report = await run_in_threadpool(
                    verifier.verify_candidate,
                    candidate_model=cand_res.model,
                    champion_model=champion_model,
                    holdout_dataset=dataset,
                    slice_column=payload.slice_column,
                )
                v_passed = v_report.status == VerificationStatus.PASSED
            except (VerificationError, RetrainingError, ValueError, TypeError):
                v_passed = False

        if challenger_gauge is not None:
            challenger_gauge.labels(
                status="passed" if v_passed else "failed", candidate_version=cand_ver
            ).set(1.0 if v_passed else 0.0)

        # 4. Handle certification and export if output_dir provided
        attestation_digest: str | None = None
        if payload.output_dir:
            out_p = Path(payload.output_dir)
            try:
                att_p = await run_in_threadpool(
                    export_certified_candidate,
                    cand_res,
                    out_p,
                    verification_report=v_report,
                    signing_key_path=payload.signing_key_path,
                )
                text = await run_in_threadpool(att_p.read_text, encoding="utf-8")
                att_dict: dict[str, Any] = json.loads(text)
                attestation_digest = att_dict.get("attestation_digest")
            except (RetrainingError, OSError, ValueError):
                logger.exception("Failed to export certified candidate.")

        # 5. Promotion if verification passed and auto_promote is set
        promoted = False
        if v_passed and payload.auto_promote:
            norm_type = payload.promotion_type.lower()
            if norm_type == "canary":
                router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
                canary_pct = payload.canary_percentage
                weight = canary_pct / 100.0
                if router is None:
                    router = ChampionChallengerRouter(
                        champion_model=champion_model or cand_res.model,
                        challenger_model=cand_res.model,
                        policy=RoutingPolicy(
                            strategy=TrafficSplitStrategy.CANARY,
                            challenger_weight=weight,
                        ),
                    )
                    request.app.state.router = router
                else:
                    router.challenger_model = cand_res.model
                    router.policy = RoutingPolicy(
                        strategy=TrafficSplitStrategy.CANARY,
                        challenger_weight=weight,
                    )
                    router.metrics.reset_canary()
                promoted = True
            else:
                request.app.state.model = cand_res.model
                request.app.state.model_version = cand_ver
                promoted = True

        status_str = "completed" if v_passed else "rejected"
        if retrain_counter is not None:
            retrain_counter.labels(status=status_str, trigger_reason=payload.trigger_reason).inc()

        audit_ev = build_challenger_retrained_audit_event(
            candidate_result=cand_res,
            verification_report=v_report,
            attestation_digest=attestation_digest,
            model_version=cand_ver,
            champion_version=champ_ver,
            metadata={"run_id": run_id, "trigger_reason": payload.trigger_reason},
        )
        await run_in_threadpool(sink.emit, audit_ev)

        msg = (
            f"Challenger {cand_ver} retrained and verified successfully."
            if v_passed
            else f"Challenger {cand_ver} failed safety verification gates."
        )

        return RetrainingTriggerResponse(
            run_id=run_id,
            status=status_str,
            candidate_version=cand_ver,
            champion_version=champ_ver,
            verification_passed=v_passed,
            promoted=promoted,
            metrics=cand_res.test_metrics,
            attestation_digest=attestation_digest,
            message=msg,
        )

    @application.get("/metrics", tags=["operations"])
    async def metrics() -> Response:
        cb: CircuitBreaker | None = getattr(application.state, "circuit_breaker", None)
        if cb is not None:
            gauge: Gauge | None = getattr(application.state, "circuit_breaker_gauge", None)
            if gauge is not None:
                state_map = {"closed": 0.0, "half_open": 1.0, "open": 2.0}
                gauge.set(state_map.get(cb.state, 0.0))

        pipe_exec: DecisionGraphExecutor | None = getattr(
            application.state, "pipeline_executor", None
        )
        pipe_gauge: Gauge | None = getattr(application.state, "pipeline_circuit_state_gauge", None)
        if pipe_exec is not None and pipe_gauge is not None:
            stage_map = {
                StageCircuitState.CLOSED: 0.0,
                StageCircuitState.OPEN: 1.0,
                StageCircuitState.HALF_OPEN: 2.0,
            }
            for stage_name, breaker in pipe_exec.circuits.breakers.items():
                pipe_gauge.labels(stage=stage_name).set(stage_map.get(breaker.state, 0.0))

        entity_graph_obj: EntityGraph | None = getattr(application.state, "entity_graph", None)
        if entity_graph_obj is not None:
            g_nodes_gauge: Gauge | None = getattr(application.state, "graph_nodes_gauge", None)
            g_edges_gauge: Gauge | None = getattr(application.state, "graph_edges_gauge", None)
            g_metrics = entity_graph_obj.get_metrics()
            if g_edges_gauge is not None:
                g_edges_gauge.set(float(g_metrics.total_edges))
            if g_nodes_gauge is not None:
                for et in EntityType:
                    g_nodes_gauge.labels(entity_type=et.value).set(
                        float(g_metrics.entities_by_type.get(et.value, 0))
                    )

        dev_trk: DeviceTracker | None = getattr(application.state, "device_tracker", None)
        if dev_trk is not None:
            dev_gauge: Gauge | None = getattr(application.state, "device_tracked_gauge", None)
            if dev_gauge is not None:
                dev_gauge.set(float(dev_trk.get_tracked_device_count()))

        merch_trk: MerchantTracker | None = getattr(application.state, "merchant_tracker", None)
        if merch_trk is not None:
            merch_gauge: Gauge | None = getattr(application.state, "merchant_tracked_gauge", None)
            if merch_gauge is not None:
                merch_gauge.set(float(merch_trk.get_tracked_merchant_count()))

        return Response(
            content=generate_latest(metrics_registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    return application


def _evaluate_shadow_traffic(
    *,
    shadow_model: FraudModel,
    frame: pd.DataFrame,
    primary_results: list[PredictionResult],
    audit_sink: AuditSink,
    request_id: str | None,
    shadow_evaluations_counter: Counter | None = None,
    shadow_discrepancies_counter: Counter | None = None,
    primary_model_version: str | None = None,
    router: ChampionChallengerRouter | None = None,
    shadow_discrepancy_total_counter: Counter | None = None,
    canary_status_gauge: Gauge | None = None,
) -> None:
    """Evaluate candidate transactions against shadow model asynchronously."""
    try:
        shadow_probabilities = shadow_model.predict_probabilities(frame)
        shadow_decisions = shadow_probabilities >= shadow_model.threshold

        discrepancies = 0
        discrepancy_details: list[dict[str, Any]] = []
        for idx, (p_res, s_prob, s_dec) in enumerate(
            zip(primary_results, shadow_probabilities, shadow_decisions, strict=True)
        ):
            s_dec_bool = bool(s_dec)
            if p_res.is_fraud != s_dec_bool:
                discrepancies += 1
                discrepancy_details.append(
                    {
                        "index": idx,
                        "primary_probability": p_res.fraud_probability,
                        "primary_decision": p_res.is_fraud,
                        "shadow_probability": float(s_prob),
                        "shadow_decision": s_dec_bool,
                    }
                )
                if shadow_discrepancies_counter is not None:
                    shadow_discrepancies_counter.labels(
                        shadow_decision=str(s_dec_bool).lower(),
                        primary_decision=str(p_res.is_fraud).lower(),
                    ).inc()
                if shadow_discrepancy_total_counter is not None:
                    shadow_discrepancy_total_counter.labels(
                        shadow_decision=str(s_dec_bool).lower(),
                        primary_decision=str(p_res.is_fraud).lower(),
                    ).inc()

        has_discrepancy = discrepancies > 0
        if shadow_evaluations_counter is not None:
            shadow_evaluations_counter.labels(has_discrepancy=str(has_discrepancy).lower()).inc(
                len(primary_results)
            )

        primary_probs = [p.fraud_probability for p in primary_results]
        prob_diffs = [
            abs(p - float(s)) for p, s in zip(primary_probs, shadow_probabilities, strict=True)
        ]
        mean_div = float(np.mean(prob_diffs)) if prob_diffs else 0.0
        max_div = float(np.max(prob_diffs)) if prob_diffs else 0.0

        if router is not None:
            router.metrics.record_batch_comparison(
                champion_probs=primary_probs,
                champion_decs=[p.is_fraud for p in primary_results],
                challenger_probs=[float(s) for s in shadow_probabilities],
                challenger_decs=[bool(s) for s in shadow_decisions],
                canary_config=router.policy.canary_config,
            )
            if canary_status_gauge is not None:
                for c_stat in CanaryStatus:
                    canary_status_gauge.labels(status=c_stat.value).set(
                        1.0 if router.metrics.canary_status == c_stat else 0.0
                    )

        shadow_event = build_shadow_scoring_audit_event(
            shadow_model_version=_model_version(shadow_model),
            shadow_dataset_fingerprint=str(shadow_model.metadata.get("dataset_fingerprint", "")),
            evaluated_count=len(primary_results),
            discrepancy_count=discrepancies,
            discrepancies=discrepancy_details,
            request_id=request_id,
            mean_probability_divergence=mean_div,
            max_probability_divergence=max_div,
            primary_model_version=primary_model_version,
        )
        audit_sink.emit(shadow_event)
    except Exception:
        logger.exception("Shadow scoring evaluation failed.")


async def _request_body_error(request: Request) -> JSONResponse | None:
    if request.method not in _BODY_METHODS:
        return None

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
        if declared_length < 0:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length."})
        if declared_length > MAX_REQUEST_BODY_BYTES:
            return _request_too_large_response()

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_REQUEST_BODY_BYTES:
            return _request_too_large_response()
        body.extend(chunk)
    # Starlette has no public API to seed the body cache; without this, the
    # stream we just consumed above would appear empty to route handlers.
    request._body = bytes(body)  # noqa: SLF001
    return None


def _request_too_large_response() -> JSONResponse:
    return JSONResponse(
        status_code=413,
        content={"detail": f"Request body exceeds the {MAX_REQUEST_BODY_BYTES}-byte limit."},
    )


def _metric_path(request: Request) -> str:
    """Return a bounded metric label for a request.

    The matched route template is used instead of the raw path so an undeclared path
    cannot create a new time series per request, which would let any client grow the
    registry without limit.
    """
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    return route_path if isinstance(route_path, str) else UNMATCHED_ROUTE_LABEL


def _scoring_overloaded_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Too many concurrent scoring requests."},
        headers={"Retry-After": "1"},
    )


async def _drain_shadow_tasks(
    tasks: Collection[asyncio.Task[None]],
    timeout_seconds: float,
) -> None:
    """Wait for in-flight shadow evaluations so a shutdown does not silently drop them."""
    pending = [task for task in tasks if not task.done()]
    if not pending:
        return
    _, unfinished = await asyncio.wait(pending, timeout=timeout_seconds)
    for task in unfinished:
        logger.warning("Cancelling a shadow evaluation that outlived the shutdown grace period.")
        task.cancel()
    if unfinished:
        await asyncio.gather(*unfinished, return_exceptions=True)


def _model_from_request(request: Request) -> FraudModel:
    return cast(FraudModel, request.app.state.model)


def _model_version(model: FraudModel) -> str:
    return str(model.metadata.get("dataset_fingerprint", ""))[:12]


def _shadow_model_version(shadow_model: FraudModel | None) -> str | None:
    if shadow_model is None:
        return None
    return _model_version(shadow_model)


def _operational_status(request: Request) -> _OperationalStatus:
    """Collect the circuit-breaker, fallback, degraded, shadow, and rules detail of a service."""
    circuit_breaker: CircuitBreaker | None = getattr(request.app.state, "circuit_breaker", None)
    degraded_mode = bool(getattr(request.app.state, "degraded_mode", False))
    if circuit_breaker is not None and circuit_breaker.state == "open":
        degraded_mode = True
    active_rules: RuleSet | None = getattr(request.app.state, "rules", None)
    prec = getattr(request.app.state, "rule_precedence", None)
    prec_str = (
        prec.value
        if isinstance(prec, RulePrecedence)
        else (str(prec) if prec is not None else None)
    )
    vel_buf: VelocityWindowBuffer | None = getattr(request.app.state, "velocity_buffer", None)
    loaded_model: FraudModel | None = getattr(request.app.state, "model", None)
    recalibration_enabled: bool | None = None
    recalibration_method: str | None = None
    recal = getattr(loaded_model, "recalibrator", None)
    if isinstance(recal, BaseRecalibrator):
        recalibration_enabled = True
        recalibration_method = recal.method.value

    router: ChampionChallengerRouter | None = getattr(request.app.state, "router", None)
    routing_strategy: str | None = None
    challenger_model_version: str | None = None
    canary_status: str | None = None
    if router is not None and (
        router.challenger_model is not None
        or router.policy.strategy != TrafficSplitStrategy.CHAMPION_ONLY
    ):
        routing_strategy = router.policy.strategy.value
        challenger_model_version = router.challenger_version
        canary_status = router.metrics.canary_status.value

    fs: FeatureStoreProtocol | None = getattr(request.app.state, "feature_store", None)
    features_enabled: bool | None = None
    features_views_count: int | None = None
    features_entities_count: int | None = None
    if fs is not None:
        features_enabled = True
        fs_stats = fs.get_stats()
        features_views_count = int(fs_stats.get("views_count", len(fs.list_views())))
        features_entities_count = int(fs_stats.get("total_entities", 0))

    pipe_graph: DecisionGraph | None = getattr(request.app.state, "pipeline_graph", None)
    raw_pipe_enabled: bool = bool(getattr(request.app.state, "pipeline_enabled", False))
    pipe_enabled: bool | None = True if (raw_pipe_enabled and pipe_graph is not None) else None
    pipe_nodes_count: int | None = (
        len(pipe_graph.nodes) if pipe_enabled and pipe_graph is not None else None
    )

    geo_trk: GeoLocationTracker | None = getattr(request.app.state, "geo_tracker", None)
    geo_enabled = True if geo_trk is not None else None
    geo_entities_count = geo_trk.entity_count if geo_trk is not None else None

    return _OperationalStatus(
        fallback_mode=str(getattr(request.app.state, "fallback_mode", "raise")),
        degraded_mode=degraded_mode,
        circuit_breaker=circuit_breaker.to_dict() if circuit_breaker is not None else None,
        shadow_model_version=_shadow_model_version(
            cast(FraudModel | None, getattr(request.app.state, "shadow_model", None))
        ),
        rules_count=len(active_rules) if active_rules is not None else None,
        rule_precedence=prec_str if active_rules is not None else None,
        velocity_enabled=True if vel_buf is not None else None,
        velocity_entities_count=vel_buf.entity_count if vel_buf is not None else None,
        recalibration_enabled=recalibration_enabled,
        recalibration_method=recalibration_method,
        routing_strategy=routing_strategy,
        challenger_model_version=challenger_model_version,
        canary_status=canary_status,
        features_enabled=features_enabled,
        features_views_count=features_views_count,
        features_entities_count=features_entities_count,
        pipeline_enabled=pipe_enabled,
        pipeline_nodes_count=pipe_nodes_count,
        geo_enabled=geo_enabled,
        geo_entities_count=geo_entities_count,
    )


def app_from_environment() -> FastAPI:
    """Uvicorn factory that resolves the model path during application startup."""
    return create_app()
