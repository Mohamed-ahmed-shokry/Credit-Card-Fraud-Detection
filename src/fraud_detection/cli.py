"""Command-line workflows for the fraud detection system."""

from __future__ import annotations

import contextlib
import json
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, NoReturn, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import typer
import uvicorn

from fraud_detection import __version__
from fraud_detection.aml import (
    DEFAULT_WATCHLIST_ENTRIES,
    AmlAlert,
    AmlEngine,
    AmlRiskLevel,
    AmlStore,
    AmlTransactionEvent,
    AmlTypology,
    SarDossier,
    SarManager,
    SarStatus,
    TransactionDirection,
    WatchlistEntry,
    WatchlistScreeningEngine,
)
from fraud_detection.app_scam import (
    AppPaymentContext,
    AppScamDefenseEngine,
    AppScamStore,
    ScamInterventionAction,
    ScamRiskLevel,
    ScamTypology,
)
from fraud_detection.ato import (
    AccountMutationRecord,
    AccountMutationType,
    AccountProfile,
    AccountProfileTracker,
    AtoEngine,
    AtoRiskAssessment,
    AtoStore,
    LoginEvent,
    LoginOutcome,
)
from fraud_detection.audit import (
    JsonlAuditSink,
    backtest_audit_policy,
    build_pipeline_chaos_audit_event,
    build_pipeline_replay_audit_event,
    build_promotion_audit_event,
    build_scoring_audit_event,
    replay_audit_log,
)
from fraud_detection.automation_bridge import (
    AutomationBridgeStore,
    BridgeDispatchStatus,
    BridgeRuleAction,
    CrossEngineAutomationBridge,
)
from fraud_detection.bnpl_fraud import (
    BnplApplicationEvent,
    BnplDefenseAction,
    BnplFraudDefenseEngine,
    BnplFraudStore,
    BnplPlanType,
    BnplRiskLevel,
)
from fraud_detection.card_testing import (
    AuthOutcome,
    AuthProbeEvent,
    CardTestingAction,
    CardTestingDefenseEngine,
    CardTestingRiskLevel,
    CardTestingStore,
)
from fraud_detection.cases import (
    CaseDisposition,
    CaseError,
    CaseManager,
    CasePriority,
    CaseStore,
    FraudCase,
)
from fraud_detection.challenge import (
    ChallengeError,
    ChallengeManager,
    ChallengeMethod,
    ChallengePolicy,
    ChallengeSession,
    ChallengeStore,
)
from fraud_detection.chargeback import (
    CardScheme,
    ChargebackDispute,
    ChargebackError,
    ChargebackManager,
    ChargebackStage,
    ChargebackStore,
)
from fraud_detection.data import (
    DEFAULT_TARGET,
    DataValidationError,
    ValidatedDataset,
    generate_synthetic_data,
    inject_drift,
    load_csv,
)
from fraud_detection.device import (
    DeviceFeatureExtractor,
    DeviceFingerprint,
    DeviceFingerprintError,
    DeviceHasher,
    DeviceTracker,
    DeviceTrackerConfig,
    ScreenGeometry,
)
from fraud_detection.drift import (
    DriftError,
    DriftReport,
    MultiWindowDriftReport,
    ScoreDriftReport,
    StreamingProfile,
    assess_drift,
    assess_multi_window_drift,
    build_reference_profile,
    calculate_score_drift,
    surveillance_tripped,
)
from fraud_detection.edge import EdgeArtifactError, build_edge_model, score_batch_file
from fraud_detection.evaluation import (
    SliceDisparityReport,
    ThresholdRow,
    TieredThresholds,
    TieredTuningObjective,
    calibration_report,
    evaluate_predictions,
    evaluate_slices,
    expected_classification_cost,
    summarize_thresholds,
)
from fraud_detection.events import (
    DeadLetterRecord,
    DispatchConfig,
    EventDeliveryStatus,
    EventError,
    EventType,
    FraudDomainEvent,
    SubscriptionRegistry,
    WebhookDispatcher,
    WebhookSubscription,
)
from fraud_detection.explanations import ExplanationProvider
from fraud_detection.features import (
    FeatureSkewAnalyzer,
    FeatureStoreError,
    FileFeatureStore,
    SkewStatus,
    point_in_time_join,
)
from fraud_detection.feedback import (
    FeedbackError,
    FeedbackSurveillanceAnalyzer,
    LabelIngestionStore,
    LabelMaturationCurve,
    RetrainingTriggerPolicy,
    match_labels_with_audit_log,
    partition_into_cohorts,
)
from fraud_detection.first_party_fraud import (
    ClaimOutcome,
    FirstPartyAccountStore,
    FirstPartyEventRecord,
    FirstPartyFraudEngine,
    OrderClaimType,
)
from fraud_detection.geolocation import (
    DEFAULT_MAX_SPEED_KMH,
    GeoCoordinates,
    GeoFeatureConfig,
    GeoFeatureExtractor,
    GeoLocationError,
    GeoLocationEvent,
    GeoLocationTracker,
    IPGeoResolver,
)
from fraud_detection.gift_card_fraud import (
    GiftCardActionType,
    GiftCardDefenseAction,
    GiftCardEvent,
    GiftCardFraudDefenseEngine,
    GiftCardFraudStore,
    GiftCardRiskLevel,
    GiftCardType,
)
from fraud_detection.graph import (
    EntityGraph,
    EntityType,
    FraudRingDetector,
    FraudRingDetectorConfig,
    GraphConfig,
    GraphFeatureConfig,
    GraphFeatureExtractor,
    RingSeverity,
)
from fraud_detection.merchant import (
    MerchantFeatureExtractor,
    MerchantRiskError,
    MerchantTracker,
    MerchantTrackerConfig,
    MerchantTransactionEvent,
    resolve_mcc_profile,
)
from fraud_detection.model import (
    MANIFEST_FILENAME,
    CalibrationMethod,
    EstimatorType,
    FraudModel,
    ModelArtifactError,
    SplitStrategy,
    ThresholdStrategy,
    TrainingConfig,
    load_model,
    recalibrate_model,
    save_model,
    split_dataset,
    train_model,
    validate_artifact,
    verify_attestation,
)
from fraud_detection.mule_detection import (
    ExfiltrationChannel,
    MuleAccountStore,
    MuleDetectionEngine,
    MuleTransferRecord,
    TransferDirection,
)
from fraud_detection.pipeline import (
    DecisionGraphExecutor,
    StageFaultSpec,
    StageFaultType,
    create_default_fraud_pipeline,
    optimize_counterfactual_pipeline,
    replay_audit_log_through_pipeline,
    simulate_pipeline_chaos,
)
from fraud_detection.promo_abuse import (
    PromoAbuseDefenseEngine,
    PromoAbuseStore,
    PromoActivityEvent,
    PromoDefenseAction,
    PromoEventType,
    PromoRiskLevel,
)
from fraud_detection.recalibration import (
    CalibrationDiagnostics,
    CalibrationStrategy,
    RecalibrationMethod,
    compute_calibration_diagnostics,
    compute_calibration_drift,
)
from fraud_detection.refund_fraud import (
    RefundActionType,
    RefundDefenseAction,
    RefundEvent,
    RefundFraudDefenseEngine,
    RefundFraudStore,
    RefundMethod,
    RefundRiskLevel,
)
from fraud_detection.reporting import ComplianceReportError, render_compliance_report
from fraud_detection.retraining import (
    ChallengerSafetyVerifier,
    ChallengerTrainer,
    RetrainingConfig,
    RetrainingDatasetBuilder,
    RetrainingError,
    SafetyGatingThresholds,
    VerificationStatus,
    export_certified_candidate,
)
from fraud_detection.risk_orchestrator import (
    CrossSignalPattern,
    DomainRiskSignal,
    OrchestratorAction,
    RiskDomain,
    UnifiedRiskAssessment,
    UnifiedRiskLevel,
    UnifiedRiskOrchestrator,
    UnifiedRiskStore,
)
from fraud_detection.routing import (
    CanaryConfig,
    TrafficSplitStrategy,
    evaluate_model_divergence,
)
from fraud_detection.rules import RuleSet
from fraud_detection.signing import (
    SigningError,
    load_private_key,
    load_public_key,
    verify_attestation_signature,
    write_keypair,
)
from fraud_detection.soar import PlaybookRunStatus, SoarEngine, SoarStore
from fraud_detection.subscription_abuse import (
    PlanTier,
    SubscriptionAbuseDefenseEngine,
    SubscriptionAbuseStore,
    SubscriptionActionType,
    SubscriptionDefenseAction,
    SubscriptionEvent,
    SubscriptionRiskLevel,
)
from fraud_detection.synthetic_identity import (
    IdentityProfile,
    SifAssessment,
    SsnValidator,
    SyntheticIdentityEngine,
    SyntheticIdentityStore,
)
from fraud_detection.tenant import (
    RuleInheritanceMode,
    TenantContext,
    TenantError,
    TenantRegistry,
    TenantRiskProfile,
    TenantStatus,
    TenantTier,
)
from fraud_detection.trust import (
    TrustBundle,
    TrustBundleError,
    load_public_keys,
    load_trust_bundle,
    verify_attestation_with_bundle,
    write_trust_bundle,
)
from fraud_detection.velocity import VelocityConfig, VelocityWindowBuffer
from fraud_detection.wallet_fraud import (
    ProvisioningPath,
    TokenStatus,
    WalletFraudEngine,
    WalletProvider,
    WalletProvisioningRequest,
    WalletRiskLevel,
    WalletTokenStore,
)

app = typer.Typer(
    name="fraud-detect",
    help="Train, inspect, and run a credit-card fraud detector.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

TestSizeOption = Annotated[
    float, typer.Option(min=0.05, max=0.4, help="Untouched test-set fraction.")
]
ValidationSizeOption = Annotated[
    float, typer.Option(min=0.05, max=0.4, help="Threshold-tuning validation fraction.")
]
SeedOption = Annotated[int, typer.Option(help="Random seed.")]
RegularizationOption = Annotated[
    float,
    typer.Option(min=0.000001, help="Inverse regularization strength (logistic regression)."),
]
MaxIterationsOption = Annotated[
    int,
    typer.Option(min=100, help="Solver iterations (logistic regression) or trees (boosting)."),
]
NEstimatorsOption = Annotated[int, typer.Option(min=10, help="Number of trees (random forest).")]
MaxDepthOption = Annotated[
    int | None,
    typer.Option(help="Maximum tree depth for forest/boosting models; omit for unlimited."),
]
LearningRateOption = Annotated[
    float,
    typer.Option(min=0.000001, help="Shrinkage step size (histogram gradient boosting)."),
]
L2RegularizationOption = Annotated[
    float, typer.Option(min=0.0, help="L2 regularization (histogram gradient boosting).")
]
MaxBinsOption = Annotated[
    int, typer.Option(min=2, help="Feature bin count (histogram gradient boosting).")
]
ThresholdStrategyOption = Annotated[
    ThresholdStrategy,
    typer.Option(help="Validation objective: maximize F1 or minimize weighted mistake cost."),
]
CostPolicyOption = Annotated[
    str, typer.Option(help="Name of the business-cost policy recorded in the model card.")
]
FalsePositiveCostOption = Annotated[
    float,
    typer.Option(min=0.000001, help="Relative cost of flagging a legitimate transaction."),
]
FalseNegativeCostOption = Annotated[
    float,
    typer.Option(min=0.000001, help="Relative cost of missing a fraudulent transaction."),
]
CalibrationMethodOption = Annotated[
    CalibrationMethod,
    typer.Option(help="Probability calibration policy fitted within training data."),
]
CalibrationFoldsOption = Annotated[
    int, typer.Option(min=2, max=10, help="Cross-validation folds used for calibration.")
]
CalibrationJobsOption = Annotated[
    int, typer.Option(help="Calibration workers: 1 is conservative; -1 uses all processors.")
]
SplitStrategyOption = Annotated[
    SplitStrategy,
    typer.Option(help="Random stratified or chronological dataset partitioning."),
]
TimeColumnOption = Annotated[
    str, typer.Option(help="Ordering feature used when --split-strategy temporal.")
]
TemporalGapOption = Annotated[
    float,
    typer.Option(
        min=0.0,
        help="Minimum temporal gap (in time units) between splits to enforce label delay.",
    ),
]


def _training_config(
    *,
    test_size: float,
    validation_size: float,
    random_state: int,
    estimator: EstimatorType,
    max_iterations: int,
    regularization: float,
    n_estimators: int,
    max_depth: int | None,
    learning_rate: float,
    l2_regularization: float,
    max_bins: int,
    threshold_strategy: ThresholdStrategy,
    cost_policy: str,
    false_positive_cost: float,
    false_negative_cost: float,
    calibration_method: CalibrationMethod,
    calibration_folds: int,
    calibration_jobs: int,
    split_strategy: SplitStrategy,
    time_column: str,
    temporal_gap: float = 0.0,
    tune_tiered: bool = False,
    tiered_objective: TieredTuningObjective = TieredTuningObjective.COST_MINIMIZATION,
    tiered_manual_review_cost: float = 5.0,
    tiered_max_review_rate: float | None = None,
    tiered_min_deny_precision: float | None = None,
    overrides: dict[str, Any] | None = None,
) -> TrainingConfig:
    """Assemble the shared training configuration for train, compare, and stability."""
    obj_val = (
        tiered_objective.value if hasattr(tiered_objective, "value") else str(tiered_objective)
    )
    kwargs: dict[str, Any] = {
        "test_size": test_size,
        "validation_size": validation_size,
        "random_state": random_state,
        "estimator": estimator,
        "max_iterations": max_iterations,
        "regularization": regularization,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "l2_regularization": l2_regularization,
        "max_bins": max_bins,
        "threshold_strategy": threshold_strategy,
        "cost_policy": cost_policy,
        "false_positive_cost": false_positive_cost,
        "false_negative_cost": false_negative_cost,
        "calibration_method": calibration_method,
        "calibration_folds": calibration_folds,
        "calibration_jobs": calibration_jobs,
        "split_strategy": split_strategy,
        "time_column": time_column,
        "temporal_gap": temporal_gap,
        "tune_tiered": tune_tiered,
        "tiered_objective": obj_val,
        "tiered_manual_review_cost": tiered_manual_review_cost,
        "tiered_max_review_rate": tiered_max_review_rate,
        "tiered_min_deny_precision": tiered_min_deny_precision,
    }
    if overrides:
        kwargs.update(overrides)
    return TrainingConfig(**kwargs)


def _version_callback(show_version: bool) -> None:
    if show_version:
        typer.echo(__version__)
        raise typer.Exit()


def _git_info() -> dict[str, str]:
    """Return best-effort Git information for model provenance and inspection."""
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path.cwd(),
            check=False,
        )
        if commit_result.returncode != 0 or not commit_result.stdout.strip():
            return {}

        info = {"commit": commit_result.stdout.strip()}
        log_result = subprocess.run(
            ["git", "log", "-1", "--format=%ci %s"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path.cwd(),
            check=False,
        )
        if log_result.returncode == 0 and log_result.stdout.strip():
            info["last_commit"] = log_result.stdout.strip()

        remote_result = subprocess.run(
            ["git", "config", "--get", "remote.origin.url"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path.cwd(),
            check=False,
        )
        if remote_result.returncode == 0 and remote_result.stdout.strip():
            info["repository"] = remote_result.stdout.strip()
        return info
    except (OSError, subprocess.SubprocessError):
        return {}


@app.callback()
def _main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the installed version and exit.",
        ),
    ] = False,
) -> None:
    """Train, inspect, and run a credit-card fraud detector."""


@app.command("generate-data")
def generate_data_command(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination CSV file."),
    ] = Path("data/synthetic_transactions.csv"),
    rows: Annotated[int, typer.Option(min=200, help="Number of transactions.")] = 5_000,
    fraud_rate: Annotated[
        float,
        typer.Option(min=0.005, max=0.5, help="Approximate fraction of fraudulent rows."),
    ] = 0.02,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 42,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing output file.")] = False,
) -> None:
    """Create deterministic synthetic data for demos and smoke tests."""
    if output.exists() and not overwrite:
        _abort(f"Output already exists: {output}. Pass --overwrite to replace it.")

    try:
        frame = generate_synthetic_data(rows=rows, fraud_rate=fraud_rate, random_state=seed)
        _atomic_write_csv(frame, output)
    except (OSError, ValueError) as exc:
        _abort(str(exc))
    typer.echo(
        json.dumps(
            {
                "output": str(output),
                "rows": len(frame),
                "fraud_rows": int(frame[DEFAULT_TARGET].sum()),
            }
        )
    )


@app.command("train")
def train_command(
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Training CSV."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Artifact output directory."),
    ] = Path("artifacts/model"),
    target: Annotated[
        str,
        typer.Option(help="Binary target column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    test_size: TestSizeOption = 0.2,
    validation_size: ValidationSizeOption = 0.2,
    seed: SeedOption = 42,
    estimator: Annotated[
        EstimatorType,
        typer.Option(
            help="Base classifier: the interpretable logistic-regression baseline, "
            "or an opt-in random forest or histogram gradient boosting model."
        ),
    ] = EstimatorType.LOGISTIC_REGRESSION,
    regularization: RegularizationOption = 1.0,
    max_iterations: MaxIterationsOption = 1_000,
    n_estimators: NEstimatorsOption = 100,
    max_depth: MaxDepthOption = None,
    learning_rate: LearningRateOption = 0.1,
    l2_regularization: L2RegularizationOption = 0.0,
    max_bins: MaxBinsOption = 255,
    threshold_strategy: ThresholdStrategyOption = ThresholdStrategy.F1,
    cost_policy: CostPolicyOption = "default",
    false_positive_cost: FalsePositiveCostOption = 1.0,
    false_negative_cost: FalseNegativeCostOption = 10.0,
    calibration_method: CalibrationMethodOption = CalibrationMethod.SIGMOID,
    calibration_folds: CalibrationFoldsOption = 3,
    calibration_jobs: CalibrationJobsOption = 1,
    split_strategy: SplitStrategyOption = SplitStrategy.STRATIFIED,
    time_column: TimeColumnOption = "Time",
    temporal_gap: TemporalGapOption = 0.0,
    tune_tiered: Annotated[
        bool,
        typer.Option(
            "--tune-tiered", help="Optimize three-tier decision boundaries on validation data."
        ),
    ] = False,
    tiered_objective: Annotated[
        TieredTuningObjective,
        typer.Option(
            "--tiered-objective",
            help="Tuning objective: cost_minimization or capacity_constrained.",
        ),
    ] = TieredTuningObjective.COST_MINIMIZATION,
    tiered_manual_review_cost: Annotated[
        float,
        typer.Option(
            "--tiered-manual-review-cost",
            "--manual-review-cost",
            min=0.0,
            help="Operational cost per challenged transaction.",
        ),
    ] = 5.0,
    tiered_max_review_rate: Annotated[
        float | None,
        typer.Option(
            "--tiered-max-review-rate",
            "--max-review-rate",
            min=0.0,
            max=1.0,
            help="Maximum allowed challenge rate (capacity constraint).",
        ),
    ] = None,
    tiered_min_deny_precision: Annotated[
        float | None,
        typer.Option(
            "--tiered-min-deny-precision",
            "--min-deny-precision",
            min=0.0,
            max=1.0,
            help="Minimum acceptable precision for automated denials.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing model artifact."),
    ] = False,
) -> None:
    """Train, tune on validation data, evaluate on test data, and save."""
    output_has_content = output.is_file() or (
        output.is_dir() and next(output.iterdir(), None) is not None
    )
    if output_has_content and not overwrite:
        _abort(f"Output already exists: {output}. Pass --overwrite to replace it.")

    try:
        dataset = load_csv(data, target_column=target)
        config = _training_config(
            test_size=test_size,
            validation_size=validation_size,
            random_state=seed,
            estimator=estimator,
            max_iterations=max_iterations,
            regularization=regularization,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            l2_regularization=l2_regularization,
            max_bins=max_bins,
            threshold_strategy=threshold_strategy,
            cost_policy=cost_policy,
            false_positive_cost=false_positive_cost,
            false_negative_cost=false_negative_cost,
            calibration_method=calibration_method,
            calibration_folds=calibration_folds,
            calibration_jobs=calibration_jobs,
            split_strategy=split_strategy,
            time_column=time_column,
            temporal_gap=temporal_gap,
            tune_tiered=tune_tiered,
            tiered_objective=tiered_objective,
            tiered_manual_review_cost=tiered_manual_review_cost,
            tiered_max_review_rate=tiered_max_review_rate,
            tiered_min_deny_precision=tiered_min_deny_precision,
        )
        git_info = _git_info()
        provenance = {
            key: git_info[source]
            for key, source in (
                ("git_commit", "commit"),
                ("git_repository", "repository"),
            )
            if source in git_info
        }
        model = train_model(dataset, config=config, provenance=provenance or None)
        model_path = save_model(model, output)
    except (OSError, DataValidationError, ModelArtifactError, ValueError) as exc:
        _abort(str(exc))

    result_payload: dict[str, Any] = {
        "model": str(model_path),
        "estimator": model.metadata["estimator"],
        "threshold": model.threshold,
        "test_metrics": model.metadata["test_metrics"],
    }
    if model.tiered_thresholds is not None:
        result_payload["tiered_thresholds"] = model.tiered_thresholds.to_dict()
    if model.tiered_tuning is not None:
        result_payload["tiered_tuning"] = model.tiered_tuning

    typer.echo(
        json.dumps(
            result_payload,
            indent=2,
            sort_keys=True,
        )
    )


@app.command("retrain")
def retrain_command(
    champion: Annotated[
        Path,
        typer.Argument(
            exists=True, readable=True, help="Existing champion model file or directory."
        ),
    ],
    data: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="New labeled transaction dataset."
        ),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination path for challenger model artifact."),
    ] = Path("artifacts/challenger"),
    target: Annotated[
        str,
        typer.Option(help="Binary target column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    metric: Annotated[
        str,
        typer.Option(
            help="Primary evaluation metric for promotion: 'auprc', 'f1', or 'expected_cost'."
        ),
    ] = "auprc",
    min_gain: Annotated[
        float,
        typer.Option(help="Minimum required metric improvement to promote challenger."),
    ] = 0.0,
    test_size: TestSizeOption = 0.2,
    validation_size: ValidationSizeOption = 0.2,
    seed: SeedOption = 42,
    estimator: Annotated[
        EstimatorType | None,
        typer.Option(help="Estimator type for challenger; defaults to champion's estimator."),
    ] = None,
    threshold_strategy: Annotated[
        ThresholdStrategy | None,
        typer.Option(help="Threshold strategy; defaults to champion's strategy."),
    ] = None,
    cost_policy: CostPolicyOption = "default",
    false_positive_cost: Annotated[
        float | None,
        typer.Option(help="False positive cost weight; defaults to champion's cost weight."),
    ] = None,
    false_negative_cost: Annotated[
        float | None,
        typer.Option(help="False negative cost weight; defaults to champion's cost weight."),
    ] = None,
    calibration_method: Annotated[
        CalibrationMethod | None,
        typer.Option(help="Calibration method; defaults to champion's calibration method."),
    ] = None,
    calibration_folds: CalibrationFoldsOption = 3,
    calibration_jobs: CalibrationJobsOption = 1,
    split_strategy: Annotated[
        SplitStrategy | None,
        typer.Option(help="Split strategy; defaults to champion's split strategy or temporal."),
    ] = None,
    time_column: TimeColumnOption = "Time",
    temporal_gap: TemporalGapOption = 0.0,
    report_output: Annotated[
        Path | None,
        typer.Option("--report-output", "-r", help="Optional JSON path for retraining report."),
    ] = None,
    promote: Annotated[
        bool,
        typer.Option(
            help=(
                "Automatically promote challenger (saving to champion destination) "
                "if criteria pass."
            )
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing challenger output."),
    ] = False,
    fail_on_rejection: Annotated[
        bool,
        typer.Option(help="Exit with non-zero code if challenger fails promotion criteria."),
    ] = False,
) -> None:
    """Train challenger, compare with champion on test data, and decide promotion."""
    valid_metrics = {"auprc", "f1", "expected_cost"}
    normalized_metric = metric.lower().strip()
    if normalized_metric not in valid_metrics:
        _abort(f"Invalid evaluation metric '{metric}'; must be one of {sorted(valid_metrics)}.")

    if promote and not champion.is_dir():
        _abort(f"--promote requires champion to be an artifact directory; got file {champion}.")

    output_has_content = output.is_file() or (
        output.is_dir() and next(output.iterdir(), None) is not None
    )
    if output_has_content and not overwrite:
        _abort(f"Output already exists: {output}. Pass --overwrite to replace it.")
    _guard_output(report_output, overwrite)

    try:
        champion_model = load_model(champion)
        champ_meta = champion_model.metadata
        champ_tc = champ_meta.get("training_config", {})

        # Resolve configuration defaults from champion metadata
        champ_est_raw = champ_tc.get("estimator")
        if champ_est_raw is not None:
            try:
                default_est = EstimatorType(champ_est_raw)
            except ValueError:
                default_est = EstimatorType.LOGISTIC_REGRESSION
        else:
            est_desc = str(champ_meta.get("estimator", "")).lower()
            if "forest" in est_desc:
                default_est = EstimatorType.RANDOM_FOREST
            elif "boost" in est_desc:
                default_est = EstimatorType.HIST_GRADIENT_BOOSTING
            else:
                default_est = EstimatorType.LOGISTIC_REGRESSION
        resolved_estimator = estimator if estimator is not None else default_est

        champ_thresh_raw = champ_tc.get("threshold_strategy")
        try:
            default_thresh = (
                ThresholdStrategy(champ_thresh_raw)
                if champ_thresh_raw is not None
                else ThresholdStrategy.F1
            )
        except ValueError:
            default_thresh = ThresholdStrategy.F1
        resolved_thresh_strat = (
            threshold_strategy if threshold_strategy is not None else default_thresh
        )

        champ_calib_raw = champ_tc.get("calibration_method")
        try:
            default_calib = (
                CalibrationMethod(champ_calib_raw)
                if champ_calib_raw is not None
                else CalibrationMethod.SIGMOID
            )
        except ValueError:
            default_calib = CalibrationMethod.SIGMOID
        resolved_calib_method = (
            calibration_method if calibration_method is not None else default_calib
        )

        champ_split_raw = champ_tc.get("split_strategy")
        try:
            default_split = (
                SplitStrategy(champ_split_raw)
                if champ_split_raw is not None
                else SplitStrategy.STRATIFIED
            )
        except ValueError:
            default_split = SplitStrategy.STRATIFIED
        resolved_split_strat = split_strategy if split_strategy is not None else default_split

        resolved_fp_cost = (
            false_positive_cost
            if false_positive_cost is not None
            else float(champ_tc.get("false_positive_cost", 1.0))
        )
        resolved_fn_cost = (
            false_negative_cost
            if false_negative_cost is not None
            else float(champ_tc.get("false_negative_cost", 10.0))
        )
        resolved_max_iter = int(champ_tc.get("max_iterations", 1_000))
        resolved_regularization = float(champ_tc.get("regularization", 1.0))
        resolved_n_est = int(champ_tc.get("n_estimators", 100))
        raw_depth = champ_tc.get("max_depth")
        resolved_max_depth = int(raw_depth) if raw_depth is not None else None
        resolved_lr = float(champ_tc.get("learning_rate", 0.1))
        resolved_l2 = float(champ_tc.get("l2_regularization", 0.0))
        resolved_max_bins = int(champ_tc.get("max_bins", 255))

        dataset = load_csv(data, target_column=target)
        config = _training_config(
            test_size=test_size,
            validation_size=validation_size,
            random_state=seed,
            estimator=resolved_estimator,
            max_iterations=resolved_max_iter,
            regularization=resolved_regularization,
            n_estimators=resolved_n_est,
            max_depth=resolved_max_depth,
            learning_rate=resolved_lr,
            l2_regularization=resolved_l2,
            max_bins=resolved_max_bins,
            threshold_strategy=resolved_thresh_strat,
            cost_policy=cost_policy,
            false_positive_cost=resolved_fp_cost,
            false_negative_cost=resolved_fn_cost,
            calibration_method=resolved_calib_method,
            calibration_folds=calibration_folds,
            calibration_jobs=calibration_jobs,
            split_strategy=resolved_split_strat,
            time_column=time_column,
            temporal_gap=temporal_gap,
        )

        git_info = _git_info()
        provenance = {
            key: git_info[source]
            for key, source in (
                ("git_commit", "commit"),
                ("git_repository", "repository"),
            )
            if source in git_info
        }

        # Train challenger model
        challenger_model = train_model(dataset, config=config, provenance=provenance or None)
        challenger_path = save_model(challenger_model, output)

        # Get exact test split to evaluate both models on identical data
        (
            _,
            _,
            features_test,
            _,
            _,
            target_test,
        ) = split_dataset(dataset, config)
        y_test = target_test.to_numpy()

        # Evaluate challenger on test split
        chall_probs = challenger_model.predict_probabilities(features_test)
        chall_metrics = evaluate_predictions(
            y_test,
            chall_probs,
            threshold=challenger_model.threshold,
        )
        chall_cost = expected_classification_cost(
            y_test,
            chall_probs,
            threshold=challenger_model.threshold,
            false_positive_cost=resolved_fp_cost,
            false_negative_cost=resolved_fn_cost,
        )

        # Evaluate champion on test split
        champ_probs = champion_model.predict_probabilities(features_test)
        champ_metrics = evaluate_predictions(
            y_test,
            champ_probs,
            threshold=champion_model.threshold,
        )
        champ_cost = expected_classification_cost(
            y_test,
            champ_probs,
            threshold=champion_model.threshold,
            false_positive_cost=resolved_fp_cost,
            false_negative_cost=resolved_fn_cost,
        )

        # Compare primary metric
        if normalized_metric == "auprc":
            champ_metric_val = champ_metrics.average_precision
            chall_metric_val = chall_metrics.average_precision
            metric_gain = chall_metric_val - champ_metric_val
            meets_gain = metric_gain >= min_gain
        elif normalized_metric == "f1":
            champ_metric_val = champ_metrics.f1
            chall_metric_val = chall_metrics.f1
            metric_gain = chall_metric_val - champ_metric_val
            meets_gain = metric_gain >= min_gain
        else:  # expected_cost
            champ_metric_val = champ_cost
            chall_metric_val = chall_cost
            metric_gain = champ_metric_val - chall_metric_val
            meets_gain = metric_gain >= min_gain

        # Guardrail: ensure challenger recall has not collapsed
        guardrail_passed = True
        guardrail_reason: str | None = None
        if chall_metrics.recall < 0.05 and champ_metrics.recall >= 0.05:
            guardrail_passed = False
            guardrail_reason = (
                f"Challenger recall ({chall_metrics.recall:.4f}) collapsed below 0.05 guardrail."
            )

        is_promoted = meets_gain and guardrail_passed
        decision = "PROMOTED" if is_promoted else "REJECTED"
        if not meets_gain:
            decision_reason = (
                f"Challenger {normalized_metric} ({chall_metric_val:.4f}) failed to achieve "
                f"minimum gain {min_gain:+.4f} against champion ({champ_metric_val:.4f}); "
                f"actual gain: {metric_gain:+.4f}."
            )
        elif not guardrail_passed:
            decision_reason = f"Challenger failed guardrail: {guardrail_reason}"
        else:
            decision_reason = (
                f"Challenger {normalized_metric} ({chall_metric_val:.4f}) exceeded champion "
                f"({champ_metric_val:.4f}) with gain {metric_gain:+.4f} "
                f"(required: >={min_gain:+.4f})."
            )

        promoted_to_champion = False
        if is_promoted and promote:
            save_model(challenger_model, champion)
            promoted_to_champion = True

        champ_metrics_dict = champ_metrics.to_dict()
        champ_metrics_dict["expected_cost_per_transaction"] = champ_cost
        chall_metrics_dict = chall_metrics.to_dict()
        chall_metrics_dict["expected_cost_per_transaction"] = chall_cost

        report: dict[str, Any] = {
            "decision": decision,
            "decision_reason": decision_reason,
            "primary_metric": normalized_metric,
            "min_gain_required": min_gain,
            "metric_gain": round(metric_gain, 6),
            "promoted_to_champion": promoted_to_champion,
            "champion": {
                "path": str(champion),
                "model_version": str(champ_meta.get("dataset_fingerprint", ""))[:12],
                "estimator": champ_meta.get("estimator"),
                "threshold": champion_model.threshold,
                "test_metrics": champ_metrics_dict,
            },
            "challenger": {
                "path": str(challenger_path),
                "model_version": str(challenger_model.metadata.get("dataset_fingerprint", ""))[:12],
                "estimator": challenger_model.metadata.get("estimator"),
                "threshold": challenger_model.threshold,
                "test_metrics": chall_metrics_dict,
            },
            "dataset": {
                "path": str(data),
                "total_rows": len(dataset.target),
                "test_rows": len(y_test),
                "split_strategy": config.split_strategy.value,
                "temporal_gap": config.temporal_gap,
            },
        }

        report_json = json.dumps(report, indent=2, sort_keys=True)
        if report_output is not None:
            _atomic_write_text(report_json + "\n", report_output)

        typer.echo(report_json)

        if fail_on_rejection and not is_promoted:
            raise typer.Exit(code=1)

    except (OSError, DataValidationError, ModelArtifactError, ValueError) as exc:
        _abort(str(exc))


@app.command("compare")
def compare_command(
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Training CSV."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary target column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    test_size: TestSizeOption = 0.2,
    validation_size: ValidationSizeOption = 0.2,
    seed: SeedOption = 42,
    estimators: Annotated[
        list[EstimatorType] | None,
        typer.Option(
            "--estimator",
            help="Estimator to include; repeat to compare specific choices. "
            "Defaults to comparing every supported estimator.",
        ),
    ] = None,
    regularization: RegularizationOption = 1.0,
    max_iterations: MaxIterationsOption = 1_000,
    n_estimators: NEstimatorsOption = 100,
    max_depth: MaxDepthOption = None,
    learning_rate: LearningRateOption = 0.1,
    l2_regularization: L2RegularizationOption = 0.0,
    max_bins: MaxBinsOption = 255,
    threshold_strategy: ThresholdStrategyOption = ThresholdStrategy.F1,
    cost_policy: CostPolicyOption = "default",
    false_positive_cost: FalsePositiveCostOption = 1.0,
    false_negative_cost: FalseNegativeCostOption = 10.0,
    calibration_method: CalibrationMethodOption = CalibrationMethod.SIGMOID,
    calibration_folds: CalibrationFoldsOption = 3,
    calibration_jobs: CalibrationJobsOption = 1,
    split_strategy: SplitStrategyOption = SplitStrategy.STRATIFIED,
    time_column: TimeColumnOption = "Time",
    param_name: Annotated[
        str | None,
        typer.Option(
            "--param-name",
            help="Hyperparameter name to sweep (e.g., regularization, max_iterations, max_depth). "
            "Requires --param-values.",
        ),
    ] = None,
    param_values: Annotated[
        str | None,
        typer.Option(
            "--param-values",
            help="Comma-separated values for the hyperparameter sweep (e.g., 0.1,1.0,10.0). "
            "Requires --param-name.",
        ),
    ] = None,
) -> None:
    """Train each estimator (or hyperparameter configuration) on the same split
    and report metrics side by side.

    Nothing is saved; this is for evidence-based estimator/hyperparameter
    selection before a real `train` run. Every candidate shares the same split,
    calibration policy, and threshold-selection objective.

    For hyperparameter sweeps, specify a single estimator with --estimator and
    use --param-name/--param-values to define the sweep.
    """
    chosen_estimators = list(dict.fromkeys(estimators or list(EstimatorType)))

    sweepable_parameters: dict[str, tuple[str, set[EstimatorType]]] = {
        "regularization": ("float", {EstimatorType.LOGISTIC_REGRESSION}),
        "max_iterations": (
            "int",
            {EstimatorType.LOGISTIC_REGRESSION, EstimatorType.HIST_GRADIENT_BOOSTING},
        ),
        "n_estimators": ("int", {EstimatorType.RANDOM_FOREST}),
        "max_depth": (
            "int",
            {EstimatorType.RANDOM_FOREST, EstimatorType.HIST_GRADIENT_BOOSTING},
        ),
        "learning_rate": ("float", {EstimatorType.HIST_GRADIENT_BOOSTING}),
        "l2_regularization": ("float", {EstimatorType.HIST_GRADIENT_BOOSTING}),
        "max_bins": ("int", {EstimatorType.HIST_GRADIENT_BOOSTING}),
        "calibration_folds": (
            "int",
            {
                EstimatorType.LOGISTIC_REGRESSION,
                EstimatorType.RANDOM_FOREST,
                EstimatorType.HIST_GRADIENT_BOOSTING,
            },
        ),
    }

    if param_name is not None and param_values is not None:
        if len(chosen_estimators) != 1:
            _abort("--param-name/--param-values requires exactly one estimator via --estimator")
        if param_name not in sweepable_parameters:
            _abort(
                f"Unknown hyperparameter: {param_name}. "
                f"Supported: {', '.join(sorted(sweepable_parameters))}"
            )
        _, supported_estimators = sweepable_parameters[param_name]
        if chosen_estimators[0] not in supported_estimators:
            _abort(
                f"Hyperparameter {param_name!r} does not apply to {chosen_estimators[0].value!r}."
            )
        param_values_list = [v.strip() for v in param_values.split(",") if v.strip()]
        if not param_values_list:
            _abort("--param-values must contain at least one value")
    elif param_name is not None or param_values is not None:
        _abort("Both --param-name and --param-values must be provided together")
    else:
        param_values_list = None

    try:
        dataset = load_csv(data, target_column=target)
        results = []

        if param_values_list is not None:
            # Hyperparameter sweep mode
            if param_name is None:
                _abort("Internal error: param_name should not be None in sweep mode")
            candidate = chosen_estimators[0]
            for value_str in param_values_list:
                # Parse value based on parameter type
                kind, _ = sweepable_parameters[param_name]
                try:
                    value: int | float = int(value_str) if kind == "int" else float(value_str)
                except ValueError as exc:
                    _abort(f"Invalid value {value_str!r} for hyperparameter {param_name!r}: {exc}")

                # Build config with the hyperparameter value
                config = _training_config(
                    test_size=test_size,
                    validation_size=validation_size,
                    random_state=seed,
                    estimator=candidate,
                    max_iterations=max_iterations,
                    regularization=regularization,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    l2_regularization=l2_regularization,
                    max_bins=max_bins,
                    threshold_strategy=threshold_strategy,
                    cost_policy=cost_policy,
                    false_positive_cost=false_positive_cost,
                    false_negative_cost=false_negative_cost,
                    calibration_method=calibration_method,
                    calibration_folds=calibration_folds,
                    calibration_jobs=calibration_jobs,
                    split_strategy=split_strategy,
                    time_column=time_column,
                    overrides={param_name: value},
                )

                model = train_model(dataset, config=config)
                results.append(
                    {
                        "estimator": model.metadata["estimator"],
                        "hyperparameter": {param_name: value},
                        "threshold": model.threshold,
                        "validation_metrics": model.metadata["validation_metrics"],
                        "test_metrics": model.metadata["test_metrics"],
                    }
                )
        else:
            # Estimator comparison mode
            for candidate in chosen_estimators:
                config = _training_config(
                    test_size=test_size,
                    validation_size=validation_size,
                    random_state=seed,
                    estimator=candidate,
                    max_iterations=max_iterations,
                    regularization=regularization,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    l2_regularization=l2_regularization,
                    max_bins=max_bins,
                    threshold_strategy=threshold_strategy,
                    cost_policy=cost_policy,
                    false_positive_cost=false_positive_cost,
                    false_negative_cost=false_negative_cost,
                    calibration_method=calibration_method,
                    calibration_folds=calibration_folds,
                    calibration_jobs=calibration_jobs,
                    split_strategy=split_strategy,
                    time_column=time_column,
                )
                model = train_model(dataset, config=config)
                results.append(
                    {
                        "estimator": model.metadata["estimator"],
                        "threshold": model.threshold,
                        "validation_metrics": model.metadata["validation_metrics"],
                        "test_metrics": model.metadata["test_metrics"],
                    }
                )
    except (OSError, DataValidationError, ModelArtifactError, ValueError) as exc:
        _abort(str(exc))

    typer.echo(json.dumps({"results": results}, indent=2, sort_keys=True))


_STABILITY_METRICS = (
    "roc_auc",
    "average_precision",
    "brier_score",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
)


@app.command("stability")
def stability_command(
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Training CSV."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary target column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    test_size: TestSizeOption = 0.2,
    validation_size: ValidationSizeOption = 0.2,
    seed: Annotated[int, typer.Option(help="Base random seed; repeat N uses seed+N.")] = 42,
    repeats: Annotated[
        int,
        typer.Option(min=2, max=10, help="Repeated train/validate/test runs."),
    ] = 5,
    estimators: Annotated[
        list[EstimatorType] | None,
        typer.Option(
            "--estimator",
            help="Estimator to include; repeat to assess specific choices. "
            "Defaults to assessing every supported estimator.",
        ),
    ] = None,
    regularization: RegularizationOption = 1.0,
    max_iterations: MaxIterationsOption = 1_000,
    n_estimators: NEstimatorsOption = 100,
    max_depth: MaxDepthOption = None,
    learning_rate: LearningRateOption = 0.1,
    l2_regularization: L2RegularizationOption = 0.0,
    max_bins: MaxBinsOption = 255,
    threshold_strategy: ThresholdStrategyOption = ThresholdStrategy.F1,
    cost_policy: CostPolicyOption = "default",
    false_positive_cost: FalsePositiveCostOption = 1.0,
    false_negative_cost: FalseNegativeCostOption = 10.0,
    calibration_method: CalibrationMethodOption = CalibrationMethod.SIGMOID,
    calibration_folds: CalibrationFoldsOption = 3,
    calibration_jobs: CalibrationJobsOption = 1,
) -> None:
    """Repeat training with successive seeds and report test-metric stability.

    Nothing is saved; this measures how sensitive holdout metrics are to the
    random split before trusting a single `train` run. Every repeat shares the
    same configuration and differs only in random seed. Repeats require the
    stratified split because chronological windows are deterministic.
    """
    chosen_estimators = list(dict.fromkeys(estimators or list(EstimatorType)))

    try:
        dataset = load_csv(data, target_column=target)
        results = []
        for candidate in chosen_estimators:
            runs = []
            estimator_label = ""
            for offset in range(repeats):
                config = _training_config(
                    test_size=test_size,
                    validation_size=validation_size,
                    random_state=seed + offset,
                    estimator=candidate,
                    max_iterations=max_iterations,
                    regularization=regularization,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    l2_regularization=l2_regularization,
                    max_bins=max_bins,
                    threshold_strategy=threshold_strategy,
                    cost_policy=cost_policy,
                    false_positive_cost=false_positive_cost,
                    false_negative_cost=false_negative_cost,
                    calibration_method=calibration_method,
                    calibration_folds=calibration_folds,
                    calibration_jobs=calibration_jobs,
                    split_strategy=SplitStrategy.STRATIFIED,
                    time_column="Time",
                )
                model = train_model(dataset, config=config)
                estimator_label = str(model.metadata["estimator"])
                runs.append(
                    {
                        "seed": seed + offset,
                        "threshold": model.threshold,
                        "test_metrics": model.metadata["test_metrics"],
                    }
                )
            means = {
                metric: statistics.mean(run["test_metrics"][metric] for run in runs)
                for metric in _STABILITY_METRICS
            }
            deviations = {
                metric: statistics.stdev(run["test_metrics"][metric] for run in runs)
                for metric in _STABILITY_METRICS
            }
            results.append(
                {
                    "estimator": estimator_label,
                    "repeats": repeats,
                    "test_metrics_mean": means,
                    "test_metrics_std": deviations,
                    "runs": runs,
                }
            )
    except (OSError, DataValidationError, ModelArtifactError, ValueError) as exc:
        _abort(str(exc))

    typer.echo(json.dumps({"results": results}, indent=2, sort_keys=True))


@app.command("rolling")
def rolling_command(
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Training CSV."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary target column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    time_column: Annotated[
        str,
        typer.Option(help="Ordering feature for chronological prefixes."),
    ] = "Time",
    origins: Annotated[
        int,
        typer.Option(min=2, max=5, help="Rolling time prefixes to evaluate."),
    ] = 3,
    test_size: TestSizeOption = 0.2,
    validation_size: ValidationSizeOption = 0.2,
    seed: SeedOption = 42,
    estimators: Annotated[
        list[EstimatorType] | None,
        typer.Option(
            "--estimator",
            help="Estimator to include; repeat to assess specific choices. "
            "Defaults to assessing every supported estimator.",
        ),
    ] = None,
    regularization: RegularizationOption = 1.0,
    max_iterations: MaxIterationsOption = 1_000,
    n_estimators: NEstimatorsOption = 100,
    max_depth: MaxDepthOption = None,
    learning_rate: LearningRateOption = 0.1,
    l2_regularization: L2RegularizationOption = 0.0,
    max_bins: MaxBinsOption = 255,
    threshold_strategy: ThresholdStrategyOption = ThresholdStrategy.F1,
    cost_policy: CostPolicyOption = "default",
    false_positive_cost: FalsePositiveCostOption = 1.0,
    false_negative_cost: FalseNegativeCostOption = 10.0,
    calibration_method: CalibrationMethodOption = CalibrationMethod.SIGMOID,
    calibration_folds: CalibrationFoldsOption = 3,
    calibration_jobs: CalibrationJobsOption = 1,
    temporal_gap: TemporalGapOption = 0.0,
) -> None:
    """Evaluate rolling chronological prefixes and report metric spread.

    Nothing is saved; this measures how holdout metrics evolve as more history
    becomes available. Origin N trains, tunes, and tests on the first
    (N+3)/(origins+2) of time-ordered rows using the same temporal split as
    `train`, so later origins strictly extend earlier ones. Every time window
    must contain both classes or the run stops with an actionable error.
    """
    chosen_estimators = list(dict.fromkeys(estimators or list(EstimatorType)))

    try:
        dataset = load_csv(data, target_column=target)
        if time_column not in dataset.features.columns:
            raise ValueError(f"Rolling evaluation requires feature column {time_column!r}.")
        order = np.argsort(dataset.features[time_column].to_numpy(dtype=float), kind="stable")
        ordered_features = dataset.features.iloc[order].reset_index(drop=True)
        ordered_target = dataset.target.iloc[order].reset_index(drop=True)
        results = []
        for candidate in chosen_estimators:
            runs = []
            estimator_label = ""
            for index in range(origins):
                prefix_rows = max(1, round(len(ordered_target) * (index + 3) / (origins + 2)))
                prefix = ValidatedDataset(
                    features=ordered_features.iloc[:prefix_rows],
                    target=ordered_target.iloc[:prefix_rows],
                )
                config = _training_config(
                    test_size=test_size,
                    validation_size=validation_size,
                    random_state=seed,
                    estimator=candidate,
                    max_iterations=max_iterations,
                    regularization=regularization,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=learning_rate,
                    l2_regularization=l2_regularization,
                    max_bins=max_bins,
                    threshold_strategy=threshold_strategy,
                    cost_policy=cost_policy,
                    false_positive_cost=false_positive_cost,
                    false_negative_cost=false_negative_cost,
                    calibration_method=calibration_method,
                    calibration_folds=calibration_folds,
                    calibration_jobs=calibration_jobs,
                    split_strategy=SplitStrategy.TEMPORAL,
                    time_column=time_column,
                    temporal_gap=temporal_gap,
                )
                model = train_model(prefix, config=config)
                estimator_label = str(model.metadata["estimator"])
                time_ranges = model.metadata["split_time_ranges"]
                runs.append(
                    {
                        "origin": index,
                        "rows": prefix_rows,
                        "threshold": model.threshold,
                        "test_metrics": model.metadata["test_metrics"],
                        "test_time_range": time_ranges["test"],
                    }
                )
            means = {
                metric: statistics.mean(run["test_metrics"][metric] for run in runs)
                for metric in _STABILITY_METRICS
            }
            deviations = {
                metric: statistics.stdev(run["test_metrics"][metric] for run in runs)
                for metric in _STABILITY_METRICS
            }
            results.append(
                {
                    "estimator": estimator_label,
                    "origins": origins,
                    "test_metrics_mean": means,
                    "test_metrics_std": deviations,
                    "runs": runs,
                }
            )
    except (OSError, DataValidationError, ModelArtifactError, ValueError) as exc:
        _abort(str(exc))

    typer.echo(json.dumps({"results": results}, indent=2, sort_keys=True))


def _generate_llm_explanations(
    *,
    model: FraudModel,
    features: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    provider: ExplanationProvider | None = None,
) -> list[str]:
    """Generate natural-language explanations from model effects via provider."""
    return model.explain_local_natural_language(
        features,
        probabilities,
        threshold=threshold,
        provider=provider,
    )


@app.command("export-edge")
def export_edge_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Edge JSON artifact destination."),
    ] = Path("edge-model.json"),
    validation_data: Annotated[
        Path | None,
        typer.Option(
            "--validation-data",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional CSV used to measure source-model probability error.",
        ),
    ] = None,
    target: Annotated[
        str,
        typer.Option(help="Optional label column to exclude from validation features."),
    ] = DEFAULT_TARGET,
    prune_epsilon: Annotated[
        float,
        typer.Option(min=0.0, help="Zero coefficients whose absolute value is below this value."),
    ] = 0.0,
    max_error: Annotated[
        float,
        typer.Option(min=0.0, help="Maximum allowed validation probability error."),
    ] = 0.01,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing edge artifact.")] = False,
) -> None:
    """Export a supported model to the dependency-light int8 edge runtime."""
    _guard_output(output, overwrite)
    try:
        model = load_model(model_path)
        edge_model = build_edge_model(model, prune_epsilon=prune_epsilon)
        validation: dict[str, Any] | None = None
        if validation_data is not None:
            frame = pd.read_csv(validation_data)
            features = frame.drop(columns=target, errors="ignore")
            source_probabilities = model.predict_probabilities(features)
            records = [
                {str(key): value for key, value in record.items()}
                for record in features.to_dict(orient="records")
            ]
            edge_probabilities = edge_model.score_records(records)
            errors = np.abs(source_probabilities - np.asarray(edge_probabilities))
            maximum_error = float(errors.max())
            mean_error = float(errors.mean())
            validation = {
                "rows": len(features),
                "max_absolute_probability_error": maximum_error,
                "mean_absolute_probability_error": mean_error,
                "max_error_tolerance": max_error,
            }
            if maximum_error > max_error:
                _abort(
                    "Edge export exceeds the probability error tolerance: "
                    f"max={maximum_error:.6f}, tolerance={max_error:.6f}."
                )

        payload = edge_model.to_dict()
        if validation is not None:
            payload["validation"] = validation
        _atomic_write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", output)
    except (
        EdgeArtifactError,
        ModelArtifactError,
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as exc:
        _abort(str(exc))

    typer.echo(
        json.dumps(
            {
                "output": str(output),
                "feature_count": len(edge_model.feature_names),
                "quantization_bits": edge_model.quantization_bits,
                "pruned_features": list(edge_model.pruned_features),
                "validation": validation,
            }
        )
    )


@app.command("predict")
def predict_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Transactions CSV."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Scored CSV destination."),
    ] = Path("predictions.csv"),
    target: Annotated[
        str,
        typer.Option(help="Optional label column to exclude from model features."),
    ] = DEFAULT_TARGET,
    explain: Annotated[
        bool,
        typer.Option(help="Include per-transaction feature contributions in the output."),
    ] = False,
    threshold: Annotated[
        float | None,
        typer.Option(
            help="Override the model's tuned threshold for audit/backtest scoring. "
            "Both thresholds are reported in the summary."
        ),
    ] = None,
    review_threshold: Annotated[
        float | None,
        typer.Option(
            "--review-threshold",
            help="Upper score threshold for automatic ALLOW routing in tiered policy.",
        ),
    ] = None,
    deny_threshold: Annotated[
        float | None,
        typer.Option(
            "--deny-threshold",
            help="Lower score threshold for automatic DENY routing in tiered policy.",
        ),
    ] = None,
    explain_llm: Annotated[
        bool,
        typer.Option(help="Include per-transaction LLM-generated natural language explanations."),
    ] = False,
    audit_log: Annotated[
        Path | None,
        typer.Option(
            "--audit-log",
            "-a",
            help="Optional JSONL destination for structured scoring audit events.",
        ),
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing output file.")] = False,
) -> None:
    """Batch-score transactions and write probabilities plus binary decisions."""
    if output.exists() and not overwrite:
        _abort(f"Output already exists: {output}. Pass --overwrite to replace it.")
    if threshold is not None and (isinstance(threshold, bool) or not 0.0 <= threshold <= 1.0):
        _abort(f"Invalid threshold {threshold!r}: must fall between 0 and 1.")
    if (review_threshold is None) ^ (deny_threshold is None):
        _abort("Both --review-threshold and --deny-threshold must be supplied together.")
    if review_threshold is not None and deny_threshold is not None:
        if (
            isinstance(review_threshold, bool)
            or not 0.0 <= review_threshold <= 1.0
            or isinstance(deny_threshold, bool)
            or not 0.0 <= deny_threshold <= 1.0
        ):
            _abort("Tiered thresholds must fall between 0.0 and 1.0.")
        if review_threshold > deny_threshold:
            _abort("--review-threshold cannot exceed --deny-threshold.")

    try:
        model = load_model(model_path)
        frame = pd.read_csv(data)
        features = frame.drop(columns=target, errors="ignore")
        probabilities = model.predict_probabilities(features)
        applied_threshold = model.threshold if threshold is None else threshold
        predictions = (probabilities >= applied_threshold).astype("int8")
        decisions = model.predict_decisions(
            features,
            review_threshold=review_threshold,
            deny_threshold=deny_threshold,
        )
        scored = frame.copy()
        scored["fraud_probability"] = probabilities
        scored["is_fraud"] = predictions
        scored["decision"] = decisions
        if explain:
            explanations = model.explain_local(features)
            for idx, expl in enumerate(explanations):
                for feature, contribution in expl.items():
                    scored.loc[scored.index[idx], f"contrib_{feature}"] = contribution
        if explain_llm:
            llm_explanations = _generate_llm_explanations(
                model=model,
                features=features,
                probabilities=probabilities,
                threshold=applied_threshold,
            )
            for idx, explanation in enumerate(llm_explanations):
                scored.loc[scored.index[idx], "llm_explanation"] = explanation
        _atomic_write_csv(scored, output)

        if audit_log is not None:
            sink = JsonlAuditSink(audit_log)
            try:
                scoring_event = build_scoring_audit_event(
                    model_version=str(model.metadata.get("dataset_fingerprint", ""))[:12],
                    dataset_fingerprint=str(model.metadata.get("dataset_fingerprint", "")),
                    threshold=applied_threshold,
                    review_threshold=review_threshold,
                    deny_threshold=deny_threshold,
                    features=features.to_dict(orient="records"),
                    predictions=[
                        {
                            "index": int(idx),
                            "fraud_probability": float(prob),
                            "is_fraud": bool(pred),
                            "decision": str(dec),
                        }
                        for idx, prob, pred, dec in zip(
                            scored.index,
                            probabilities,
                            predictions,
                            decisions,
                            strict=True,
                        )
                    ],
                    client_metadata={"source_file": str(data), "output_file": str(output)},
                )
                sink.emit(scoring_event)
            finally:
                sink.close()
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
    ) as exc:
        _abort(str(exc))

    decision_counts = {
        "ALLOW": int((decisions == "ALLOW").sum()),
        "CHALLENGE": int((decisions == "CHALLENGE").sum()),
        "DENY": int((decisions == "DENY").sum()),
    }
    typer.echo(
        json.dumps(
            {
                "output": str(output),
                "rows": len(scored),
                "flagged": int(predictions.sum()),
                "threshold": applied_threshold,
                "model_threshold": model.threshold,
                "threshold_overridden": threshold is not None,
                "review_threshold": review_threshold,
                "deny_threshold": deny_threshold,
                "decision_counts": decision_counts,
            }
        )
    )


@app.command("benchmark")
def benchmark_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Transactions CSV."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Optional label column to exclude from model features."),
    ] = DEFAULT_TARGET,
    batch_sizes: Annotated[
        str,
        typer.Option(help="Comma-separated scoring batch sizes, e.g. '1,10,100,1000'."),
    ] = "1,10,100,1000",
    repeat: Annotated[
        int,
        typer.Option(min=1, max=10, help="Timed runs per batch size; the median is reported."),
    ] = 3,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
) -> None:
    """Time offline batch scoring for capacity planning.

    Measures this host only; production throughput also depends on the serving
    stack, concurrency, and hardware. Nothing is saved except the report.
    """
    _guard_output(output, overwrite)

    try:
        sizes = _parse_batch_sizes(batch_sizes)
        model = load_model(model_path)
        frame = pd.read_csv(data)
        features = model.validate_features(frame.drop(columns=target, errors="ignore"))
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        ValueError,
    ) as exc:
        _abort(str(exc))

    payload = _benchmark_payload(model, features, sizes, repeat)
    report_json = json.dumps(
        {
            "model_version": str(model.metadata["dataset_fingerprint"])[:12],
            **payload,
        },
        indent=2,
    )
    try:
        _emit_report(report_json, output)
    except OSError as exc:
        _abort(str(exc))


def _parse_batch_sizes(raw: str) -> list[int]:
    try:
        sizes = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid batch_sizes {raw!r}: every entry must be an integer.") from exc
    if not sizes:
        raise ValueError("batch_sizes must contain at least one batch size.")
    if any(size < 1 for size in sizes):
        raise ValueError("batch_sizes must contain only positive batch sizes.")
    if any(size > 100_000 for size in sizes):
        raise ValueError("batch_sizes must not exceed 100,000 per batch.")
    return sizes


@app.command("inspect")
def inspect_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
) -> None:
    """Print the persisted model card as JSON."""
    try:
        model = load_model(model_path)
    except ModelArtifactError as exc:
        _abort(str(exc))
    typer.echo(json.dumps(model.metadata, indent=2, sort_keys=True))


@app.command("replay-audit")
def replay_audit_command(
    audit_log: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Audit log JSONL file."),
    ],
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path | None,
        typer.Option(
            "--data",
            "-d",
            exists=True,
            readable=True,
            help="Optional CSV containing original transactions if features are not inline.",
        ),
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option(help="Override scoring decision threshold during replay."),
    ] = None,
    tolerance: Annotated[
        float,
        typer.Option(min=0.0, help="Score difference tolerance before flagging discrepancy."),
    ] = 1e-4,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON destination for replay report."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing output file."),
    ] = False,
    fail_on_divergence: Annotated[
        bool,
        typer.Option(help="Exit with non-zero code if scores or decisions diverge."),
    ] = False,
) -> None:
    """Replay scoring events from a JSONL audit log against a model to detect score divergence."""
    _guard_output(output, overwrite)

    try:
        report = replay_audit_log(
            audit_log,
            model_path,
            data_path=data,
            threshold=threshold,
            tolerance=tolerance,
        )
    except (FileNotFoundError, ModelArtifactError, OSError, ValueError) as exc:
        _abort(str(exc))

    report_dict = report.to_dict()
    if output is not None:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report_dict, indent=2, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            _abort(f"Failed to write replay report: {exc}")

    typer.echo(json.dumps(report_dict, indent=2, sort_keys=True))

    if fail_on_divergence and report.status == "DIVERGENT":
        raise typer.Exit(code=1)


@app.command("generate-signing-key")
def generate_signing_key_command(
    private_key: Annotated[
        Path,
        typer.Option("--private-key", "-k", help="Private Ed25519 PEM output path."),
    ] = Path("signing-private.pem"),
    public_key: Annotated[
        Path,
        typer.Option("--public-key", "-p", help="Public Ed25519 PEM output path."),
    ] = Path("signing-public.pem"),
    overwrite: Annotated[bool, typer.Option(help="Replace existing key files.")] = False,
) -> None:
    """Generate an Ed25519 keypair for signing and verifying attestations."""
    _guard_output(private_key, overwrite)
    _guard_output(public_key, overwrite)
    try:
        fingerprint = write_keypair(private_key, public_key, overwrite=overwrite)
    except SigningError as exc:
        _abort(str(exc))
    typer.echo(
        json.dumps(
            {
                "private_key": str(private_key),
                "public_key": str(public_key),
                "public_key_fingerprint": fingerprint,
            }
        )
    )


@app.command("generate-trust-bundle")
def generate_trust_bundle_command(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Trust-bundle JSON output path."),
    ] = Path("trust-bundle.json"),
    public_keys: Annotated[
        list[Path] | None,
        typer.Option(
            "--public-key",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Public Ed25519 PEM key; repeat for rotation overlap.",
        ),
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing trust bundle.")] = False,
) -> None:
    """Create a validated trust bundle from one or more public keys."""
    selected_public_keys = public_keys or []
    if not selected_public_keys:
        _abort("At least one --public-key is required.")
    _guard_output(output, overwrite)
    try:
        bundle = TrustBundle.from_public_keys(load_public_keys(tuple(selected_public_keys)))
        write_trust_bundle(output, bundle, overwrite=overwrite)
    except TrustBundleError as exc:
        _abort(str(exc))
    typer.echo(
        json.dumps(
            {
                "output": str(output),
                "active_key_ids": list(bundle.active_key_ids()),
                "revoked_key_ids": [],
            }
        )
    )


@app.command("rotate-trust-bundle")
def rotate_trust_bundle_command(
    bundle_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Existing trust bundle."),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Rotated trust-bundle JSON output path."),
    ] = Path("trust-bundle.json"),
    add_public_keys: Annotated[
        list[Path] | None,
        typer.Option(
            "--add-public-key",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Public key to add as active; repeat for multiple keys.",
        ),
    ] = None,
    revoke_key_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--revoke-key-id",
            help="Existing active key ID to revoke; repeat for multiple keys.",
        ),
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing trust bundle.")] = False,
) -> None:
    """Rotate a trust bundle by adding and/or revoking verification keys."""
    selected_additions = add_public_keys or []
    selected_revocations = revoke_key_ids or []
    if not selected_additions and not selected_revocations:
        _abort("Provide --add-public-key or --revoke-key-id.")
    _guard_output(output, overwrite)
    try:
        bundle = load_trust_bundle(bundle_path)
        rotated = bundle.rotate(
            additions=load_public_keys(tuple(selected_additions)),
            revoked_key_ids=tuple(selected_revocations),
        )
        write_trust_bundle(output, rotated, overwrite=overwrite)
    except TrustBundleError as exc:
        _abort(str(exc))
    typer.echo(
        json.dumps(
            {
                "output": str(output),
                "active_key_ids": list(rotated.active_key_ids()),
                "revoked_key_ids": [key.key_id for key in rotated.keys if key.status == "revoked"],
            }
        )
    )


@app.command("validate-artifact")
def validate_artifact_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Enforce strict requirements including Git provenance and directory manifest.",
        ),
    ] = False,
    attestation_output: Annotated[
        Path | None,
        typer.Option(
            "--attestation-output",
            "-a",
            help="Optional JSON destination for signed attestation manifest.",
        ),
    ] = None,
    signer: Annotated[
        str | None,
        typer.Option(help="Identifier or entity signing the verification attestation."),
    ] = None,
    signing_key: Annotated[
        Path | None,
        typer.Option(
            "--signing-key",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Ed25519 private PEM key used to sign the attestation.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing attestation output file."),
    ] = False,
) -> None:
    """Validate artifact integrity, runtime compatibility, lineage, and report readiness."""
    _guard_output(attestation_output, overwrite)
    if signing_key is not None and attestation_output is None:
        _abort("--signing-key requires --attestation-output.")
    if signing_key is not None and not strict:
        _abort("--signing-key requires --strict validation.")
    private_key = None
    if signing_key is not None:
        try:
            private_key = load_private_key(signing_key)
        except SigningError as exc:
            _abort(str(exc))
    report = validate_artifact(model_path, strict=strict)

    if attestation_output is not None:
        attestation = report.to_attestation(signer=signer, signing_key=private_key)
        _atomic_write_text(
            json.dumps(attestation, indent=2, sort_keys=True) + "\n",
            attestation_output,
        )

    typer.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    if not report.valid:
        raise typer.Exit(code=1)


@app.command("verify-attestation")
def verify_attestation_command(
    attestation: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Attestation JSON file."),
    ],
    public_key: Annotated[
        Path | None,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Trusted public PEM key; use --trust-bundle for rotation-aware admission.",
        ),
    ] = None,
    trust_bundle: Annotated[
        Path | None,
        typer.Option(
            "--trust-bundle",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Rotation-aware JSON trust bundle; mutually exclusive with public key.",
        ),
    ] = None,
    require_signature: Annotated[
        bool,
        typer.Option("--require-signature/--allow-unsigned", help="Require an Ed25519 signature."),
    ] = True,
    require_passed: Annotated[
        bool,
        typer.Option("--require-passed/--allow-failed", help="Require PASSED artifact status."),
    ] = True,
) -> None:
    """Verify attestation integrity, signature authenticity, and admission status."""
    if (public_key is None) == (trust_bundle is None):
        _abort("Provide exactly one trusted public key argument or --trust-bundle.")
    try:
        payload = json.loads(attestation.read_text(encoding="utf-8"))
        trusted_key = load_public_key(public_key) if public_key is not None else None
        loaded_bundle = load_trust_bundle(trust_bundle) if trust_bundle is not None else None
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        SigningError,
        TrustBundleError,
    ) as exc:
        typer.echo(json.dumps({"valid": False, "message": str(exc)}, sort_keys=True))
        raise typer.Exit(code=1) from exc

    if not isinstance(payload, dict):
        result = {"valid": False, "message": "Attestation root must be a JSON object."}
        typer.echo(json.dumps(result, sort_keys=True))
        raise typer.Exit(code=1)

    digest_valid, digest_message = verify_attestation(payload)
    status = payload.get("status")
    status_valid = not require_passed or status == "PASSED"
    signature = payload.get("signature")
    signature_key_id = signature.get("key_id") if isinstance(signature, dict) else None
    signature_key_status = "external"
    if signature is None and not require_signature:
        signature_valid, signature_message = True, "Unsigned attestation accepted."
    elif signature is None:
        signature_valid, signature_message = False, "Attestation has no signature."
    elif loaded_bundle is not None:
        signature_valid, signature_message, selected_key = verify_attestation_with_bundle(
            payload, loaded_bundle
        )
        if selected_key is not None:
            signature_key_status = selected_key.status
    else:
        if trusted_key is None:
            _abort("A trusted public key is required for single-key verification.")
        signature_valid, signature_message = verify_attestation_signature(payload, trusted_key)

    valid = digest_valid and status_valid and signature_valid
    result = {
        "valid": valid,
        "status": {"value": status, "valid": status_valid},
        "digest": {"message": digest_message, "valid": digest_valid},
        "signature": {
            "key_id": signature_key_id,
            "key_status": signature_key_status,
            "message": signature_message,
            "trust_source": "trust_bundle" if loaded_bundle is not None else "public_key",
            "valid": signature_valid,
        },
    }
    typer.echo(json.dumps(result, indent=2, sort_keys=True))
    if not valid:
        raise typer.Exit(code=1)


@app.command("explain")
def explain_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    top: Annotated[
        int,
        typer.Option(min=1, max=100, help="Number of ranked feature effects to show."),
    ] = 10,
) -> None:
    """Show the strongest global standardized feature effects."""
    try:
        model = load_model(model_path)
        effects = model.metadata.get("feature_effects")
        if not isinstance(effects, list):
            raise ModelArtifactError("Model artifact does not contain feature effects.")
    except ModelArtifactError as exc:
        _abort(str(exc))

    typer.echo(
        json.dumps(
            {
                "model_version": str(model.metadata["dataset_fingerprint"])[:12],
                "effects": effects[:top],
            },
            indent=2,
        )
    )


@app.command("drift")
def drift_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Current transactions."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Optional label column to exclude from feature analysis."),
    ] = DEFAULT_TARGET,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
    fail_on: Annotated[
        str | None,
        typer.Option(
            help="Exit 1 when the overall status reaches 'warning' or 'drifted', "
            "for scheduled surveillance."
        ),
    ] = None,
    webhook_slack: Annotated[
        str | None,
        typer.Option(help="Slack webhook URL for drift alerts."),
    ] = None,
    webhook_pagerduty: Annotated[
        str | None,
        typer.Option(help="PagerDuty Events API v2 integration key for drift alerts."),
    ] = None,
) -> None:
    """Compare current feature distributions with the training baseline."""
    _guard_output(output, overwrite)

    try:
        model = load_model(model_path)
        frame = pd.read_csv(data).drop(columns=target, errors="ignore")
        features = model.validate_features(frame)
        profile = model.metadata.get("reference_profile")
        if not isinstance(profile, dict):
            raise DriftError("Model artifact does not contain a reference profile.")
        report = assess_drift(profile, features, thresholds=model.metadata.get("drift_thresholds"))
        report_json = json.dumps(report.to_dict(), indent=2)
        _emit_report(report_json, output)
        tripped = surveillance_tripped(report.overall_status, fail_on)
        if tripped and (webhook_slack or webhook_pagerduty):
            _send_drift_alert(
                report=report,
                webhook_slack=webhook_slack,
                webhook_pagerduty=webhook_pagerduty,
                model_version=str(model.metadata["dataset_fingerprint"])[:12],
            )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DriftError,
    ) as exc:
        _abort(str(exc))

    if tripped:
        typer.echo(
            f"Drift surveillance tripped: overall_status={report.overall_status} "
            f"meets --fail-on {fail_on}.",
            err=True,
        )
        raise typer.Exit(code=1)


def _send_drift_alert(
    *,
    report: DriftReport,
    webhook_slack: str | None,
    webhook_pagerduty: str | None,
    model_version: str,
) -> None:
    """Send drift alert to configured webhooks (Slack and/or PagerDuty)."""

    # Build alert payload
    alert_payload: dict[str, Any] = {
        "model_version": model_version,
        "overall_status": report.overall_status,
        "mean_psi": report.mean_psi,
        "max_psi": report.max_psi,
        "drifted_features": [
            {"feature": f.feature, "psi": f.psi, "status": f.status}
            for f in report.features
            if f.status in ("warning", "drifted")
        ],
    }

    # Send to Slack
    if webhook_slack:
        slack_payload = {
            "text": f"Drift Alert: Model {model_version} - {report.overall_status.upper()}",
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": f"Drift Alert: {report.overall_status.upper()}",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Model:* {model_version}"},
                        {"type": "mrkdwn", "text": f"*Status:* {report.overall_status}"},
                        {"type": "mrkdwn", "text": f"*Mean PSI:* {report.mean_psi:.4f}"},
                        {"type": "mrkdwn", "text": f"*Max PSI:* {report.max_psi:.4f}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": "Drifted Features:\n"
                        + "\n".join(
                            f"• {f['feature']}: PSI={f['psi']:.4f} ({f['status']})"
                            for f in alert_payload["drifted_features"][:5]
                        ),
                    },
                },
            ],
        }
        _post_webhook(webhook_slack, slack_payload)

    # Send to PagerDuty
    if webhook_pagerduty:
        # PagerDuty Events API v2
        has_drifted = any(f["status"] == "drifted" for f in alert_payload["drifted_features"])
        severity = "critical" if has_drifted else "warning"
        pd_payload: dict[str, Any] = {
            "routing_key": webhook_pagerduty,
            "event_action": "trigger",
            "payload": {
                "summary": f"Drift Alert: Model {model_version} - {report.overall_status.upper()}",
                "source": "fraud-detection",
                "severity": severity,
                "custom_details": alert_payload,
            },
        }
        _post_webhook("https://events.pagerduty.com/v2/enqueue", pd_payload)


def _post_webhook(url: str, payload: dict[str, Any]) -> None:
    """Post JSON payload to a webhook URL with error handling."""
    req = urllib.request.Request(  # noqa: S310
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        urllib.request.urlopen(req, timeout=10)  # noqa: S310
    except urllib.error.URLError as exc:
        typer.echo(f"Warning: Failed to send webhook: {exc}", err=True)


def _send_score_drift_alert(
    *,
    report: ScoreDriftReport,
    webhook_url: str,
    model_version: str,
) -> None:
    """Post score drift alert payload to webhook URL."""
    payload = {
        "alert": "SCORE_DRIFT",
        "model_version": model_version,
        "status": report.status,
        "psi": round(report.psi, 6),
        "score_shift": round(report.score_shift, 6),
        "flagged_rate_shift": round(report.flagged_rate_shift, 6),
    }
    _post_webhook(webhook_url, payload)


def _send_slice_disparity_alert(
    *,
    report: SliceDisparityReport,
    webhook_url: str,
    model_version: str,
    slice_column: str,
) -> None:
    """Post slice disparity alert payload to webhook URL."""
    payload = {
        "alert": "SLICE_DISPARITY",
        "model_version": model_version,
        "slice_column": slice_column,
        "total_records": report.total_records,
        "underperforming_slices": list(report.underperforming_slices),
        "slices_evaluated": len(report.slices),
        "global_recall": round(report.global_recall, 4),
        "global_fpr": round(report.global_false_positive_rate, 4),
        "slices": [s.to_dict() for s in report.slices if s.is_underperforming],
    }
    _post_webhook(webhook_url, payload)


@app.command("score-drift")
def score_drift_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    scores_or_predictions: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Current predictions CSV or scores file.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
    fail_on: Annotated[
        str | None,
        typer.Option(
            help="Exit code 1 when status reaches 'warning' or 'drifted' (for CI/CD or cron).",
        ),
    ] = None,
    alert_webhook_url: Annotated[
        str | None,
        typer.Option(
            "--alert-webhook-url",
            help="HTTP webhook URL to receive drift alert when surveillance triggers.",
        ),
    ] = None,
    score_column: Annotated[
        str | None,
        typer.Option(
            "--score-column",
            help="Column name for probability if input is CSV (auto-detected if omitted).",
        ),
    ] = None,
) -> None:
    """Assess drift between baseline validation scores and operational predictions."""
    _guard_output(output, overwrite)
    try:
        model = load_model(model_path)
        profile = model.score_profile
        if profile is None:
            raise DriftError("Model artifact does not contain a baseline score_profile.")

        suffix = scores_or_predictions.suffix.lower()
        if suffix in (".csv", ".tsv"):
            delimiter = "\t" if suffix == ".tsv" else ","
            df = pd.read_csv(scores_or_predictions, delimiter=delimiter)
            target_col = score_column
            if target_col is None:
                for candidate in (
                    "fraud_probability",
                    "probability",
                    "score",
                    "fraud_score",
                    "pred_prob",
                ):
                    if candidate in df.columns:
                        target_col = candidate
                        break
            if target_col is None or target_col not in df.columns:
                raise DriftError(
                    f"Could not identify probability column in {scores_or_predictions}. "
                    "Specify --score-column."
                )
            series = pd.to_numeric(df[target_col], errors="coerce").dropna()
            current_scores = series.to_numpy(dtype=float)
        elif suffix in (".jsonl", ".ndjson"):
            scores_list: list[float] = []
            with scores_or_predictions.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        col = score_column or (
                            "fraud_probability" if "fraud_probability" in obj else "score"
                        )
                        if col in obj:
                            scores_list.append(float(obj[col]))
                    elif isinstance(obj, (int, float)):
                        scores_list.append(float(obj))
            current_scores = np.asarray(scores_list, dtype=float)
        else:
            lines = scores_or_predictions.read_text(encoding="utf-8").splitlines()
            current_scores = np.asarray(
                [float(line.strip()) for line in lines if line.strip()], dtype=float
            )

        if len(current_scores) == 0:
            raise DriftError(f"No valid scores found in {scores_or_predictions}.")

        report = calculate_score_drift(profile, current_scores)
        report_json = json.dumps(report.to_dict(), indent=2)
        _emit_report(report_json, output)

        tripped = False
        if fail_on is not None:
            norm_fail = fail_on.strip().lower()
            if norm_fail not in ("warning", "drifted"):
                _abort(f"Invalid --fail-on {fail_on!r}: must be 'warning' or 'drifted'.")
            rep_status = report.status.lower()
            tripped = (norm_fail == "warning" and rep_status in ("warning", "drifted")) or (
                norm_fail == "drifted" and rep_status == "drifted"
            )

        if tripped:
            if alert_webhook_url:
                _send_score_drift_alert(
                    report=report,
                    webhook_url=alert_webhook_url,
                    model_version=str(model.metadata.get("dataset_fingerprint", ""))[:12],
                )
            typer.echo(
                f"Score drift surveillance tripped: status={report.status} "
                f"meets --fail-on {fail_on}.",
                err=True,
            )
            raise typer.Exit(code=1)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DriftError,
    ) as exc:
        _abort(str(exc))


@app.command("score-edge")
def score_edge_command(
    edge_model: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Edge artifact JSON path."),
    ],
    input_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Input transaction batch file (CSV, TSV, JSON, or JSONL).",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Scored output file destination."),
    ] = Path("edge_predictions.jsonl"),
    explain: Annotated[
        bool,
        typer.Option(help="Include feature explanations and top risk contributors."),
    ] = False,
    top_k: Annotated[
        int,
        typer.Option(help="Number of top contributing features when --explain is active."),
    ] = 3,
    review_threshold: Annotated[
        float | None,
        typer.Option(
            "--review-threshold",
            help="Upper score threshold for automatic ALLOW routing in tiered policy.",
        ),
    ] = None,
    deny_threshold: Annotated[
        float | None,
        typer.Option(
            "--deny-threshold",
            help="Lower score threshold for automatic DENY routing in tiered policy.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing output file."),
    ] = False,
) -> None:
    """Stream-score transactions using a dependency-light quantized edge artifact."""
    if output.exists() and not overwrite:
        _abort(f"Output already exists: {output}. Pass --overwrite to replace it.")
    try:
        summary = score_batch_file(
            edge_model,
            input_file,
            output,
            explain=explain,
            top_k=top_k,
            review_threshold=review_threshold,
            deny_threshold=deny_threshold,
        )
        typer.echo(json.dumps(summary, indent=2))
    except (EdgeArtifactError, OSError) as exc:
        _abort(str(exc))


@app.command("multi-window-drift")
def multi_window_drift_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Current transactions."),
    ],
    short_window_rows: Annotated[
        int,
        typer.Option(min=2, help="Number of recent rows for the short surveillance window."),
    ] = 100,
    target: Annotated[
        str,
        typer.Option(help="Optional label column to exclude from feature analysis."),
    ] = DEFAULT_TARGET,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
    fail_on: Annotated[
        str | None,
        typer.Option(
            help="Exit 1 when the overall status reaches 'warning' or 'drifted', "
            "for scheduled surveillance."
        ),
    ] = None,
    webhook_slack: Annotated[
        str | None,
        typer.Option(help="Slack webhook URL for drift alerts."),
    ] = None,
    webhook_pagerduty: Annotated[
        str | None,
        typer.Option(help="PagerDuty Events API v2 integration key for drift alerts."),
    ] = None,
) -> None:
    """Perform dual-window drift surveillance comparing recent and aggregate features."""
    _guard_output(output, overwrite)

    try:
        model = load_model(model_path)
        frame = pd.read_csv(data).drop(columns=target, errors="ignore")
        features = model.validate_features(frame)
        profile = model.metadata.get("reference_profile")
        if not isinstance(profile, dict):
            raise DriftError("Model artifact does not contain a reference profile.")
        report = assess_multi_window_drift(
            profile,
            features,
            short_window_rows=short_window_rows,
            thresholds=model.metadata.get("drift_thresholds"),
        )
        report_json = json.dumps(report.to_dict(), indent=2)
        _emit_report(report_json, output)
        tripped = surveillance_tripped(report.overall_status, fail_on)
        if tripped and (webhook_slack or webhook_pagerduty):
            _send_multi_window_drift_alert(
                report=report,
                webhook_slack=webhook_slack,
                webhook_pagerduty=webhook_pagerduty,
                model_version=str(model.metadata["dataset_fingerprint"])[:12],
            )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DriftError,
    ) as exc:
        _abort(str(exc))

    if tripped:
        typer.echo(
            f"Multi-window drift surveillance tripped: overall_status={report.overall_status} "
            f"meets --fail-on {fail_on}.",
            err=True,
        )
        raise typer.Exit(code=1)


def _send_multi_window_drift_alert(
    *,
    report: MultiWindowDriftReport,
    webhook_slack: str | None,
    webhook_pagerduty: str | None,
    model_version: str,
) -> None:
    """Send multi-window drift alert to configured webhooks (Slack and/or PagerDuty)."""
    alert_payload: dict[str, Any] = {
        "model_version": model_version,
        "overall_status": report.overall_status,
        "short_window_rows": report.short_window_rows,
        "long_window_rows": report.long_window_rows,
        "mean_short_psi": report.mean_short_psi,
        "max_short_psi": report.max_short_psi,
        "mean_long_psi": report.mean_long_psi,
        "max_long_psi": report.max_long_psi,
        "max_velocity": report.max_velocity,
        "drifted_features": [
            {
                "feature": f.feature,
                "short_psi": f.short_psi,
                "long_psi": f.long_psi,
                "velocity": f.velocity,
                "status": f.status,
            }
            for f in report.features
            if f.status in ("warning", "drifted")
        ],
    }

    if webhook_slack:
        slack_payload = {
            "text": (
                f"Multi-Window Drift Alert: Model {model_version} - {report.overall_status.upper()}"
            ),
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": f"Multi-Window Drift Alert: {report.overall_status.upper()}",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Model:* {model_version}"},
                        {"type": "mrkdwn", "text": f"*Status:* {report.overall_status}"},
                        {"type": "mrkdwn", "text": f"*Max Short PSI:* {report.max_short_psi:.4f}"},
                        {"type": "mrkdwn", "text": f"*Max Long PSI:* {report.max_long_psi:.4f}"},
                        {"type": "mrkdwn", "text": f"*Max Velocity:* {report.max_velocity:.4f}"},
                        {
                            "type": "mrkdwn",
                            "text": (
                                f"*Windows:* {report.short_window_rows}/"
                                f"{report.long_window_rows} rows"
                            ),
                        },
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": "Drifted Features:\n"
                        + "\n".join(
                            f"• {f['feature']}: Short PSI={f['short_psi']:.4f}, "
                            f"Long PSI={f['long_psi']:.4f}, Vel={f['velocity']:+.4f} "
                            f"({f['status']})"
                            for f in alert_payload["drifted_features"][:5]
                        ),
                    },
                },
            ],
        }
        _post_webhook(webhook_slack, slack_payload)

    if webhook_pagerduty:
        has_drifted = any(f["status"] == "drifted" for f in alert_payload["drifted_features"])
        severity = "critical" if has_drifted else "warning"
        pd_payload: dict[str, Any] = {
            "routing_key": webhook_pagerduty,
            "event_action": "trigger",
            "payload": {
                "summary": (
                    f"Multi-Window Drift Alert: Model {model_version} - "
                    f"{report.overall_status.upper()}"
                ),
                "source": "fraud-detection",
                "severity": severity,
                "custom_details": alert_payload,
            },
        }
        _post_webhook("https://events.pagerduty.com/v2/enqueue", pd_payload)


@app.command("stream-profile")
def stream_profile_command(
    data: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="Streaming CSV or JSONL audit file."
        ),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination JSON path for reference profile."),
    ],
    model_path: Annotated[
        Path | None,
        typer.Option(
            help="Optional trained model artifact to supply initial reference profile edges."
        ),
    ] = None,
    state_input: Annotated[
        Path | None,
        typer.Option(help="Optional saved StreamingProfile JSON checkpoint to resume from."),
    ] = None,
    checkpoint_output: Annotated[
        Path | None,
        typer.Option(help="Optional destination path to save updated StreamingProfile state."),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option(min=1, help="Number of rows per streaming update chunk."),
    ] = 500,
    target: Annotated[
        str,
        typer.Option(help="Optional label column to exclude from feature profiling."),
    ] = DEFAULT_TARGET,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace existing destination files."),
    ] = False,
) -> None:
    """Incrementally profile feature distributions from streaming CSV batches or JSONL logs."""
    _guard_output(output, overwrite)
    if checkpoint_output is not None:
        _guard_output(checkpoint_output, overwrite)

    try:
        profiler: StreamingProfile | None = None
        if state_input is not None:
            if not state_input.is_file():
                _abort(f"State input file not found: {state_input}")
            state_data = json.loads(state_input.read_text(encoding="utf-8"))
            profiler = StreamingProfile.from_dict(state_data)
        elif model_path is not None:
            model = load_model(model_path)
            profile = model.metadata.get("reference_profile")
            if not isinstance(profile, dict):
                raise DriftError("Model artifact does not contain a reference profile.")
            profiler = StreamingProfile.from_reference_profile(profile)

        total_rows_processed = 0
        is_jsonl = data.suffix.lower() == ".jsonl"

        if is_jsonl:
            batch_records: list[dict[str, Any]] = []
            with data.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        event = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    payload = event.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    features_list = payload.get("features")
                    if isinstance(features_list, list):
                        for item in features_list:
                            if isinstance(item, dict):
                                batch_records.append(item)
                                if len(batch_records) >= batch_size:
                                    if profiler is None:
                                        init_frame = pd.DataFrame(batch_records).drop(
                                            columns=target, errors="ignore"
                                        )
                                        ref = build_reference_profile(init_frame)
                                        profiler = StreamingProfile.from_reference_profile(ref)
                                    profiler.update(batch_records)
                                    total_rows_processed += len(batch_records)
                                    batch_records = []
            if batch_records:
                if profiler is None:
                    init_frame = pd.DataFrame(batch_records).drop(columns=target, errors="ignore")
                    ref = build_reference_profile(init_frame)
                    profiler = StreamingProfile.from_reference_profile(ref)
                profiler.update(batch_records)
                total_rows_processed += len(batch_records)
        else:
            reader = pd.read_csv(data, chunksize=batch_size)
            for chunk in reader:
                features_chunk = chunk.drop(columns=target, errors="ignore")
                if profiler is None:
                    ref = build_reference_profile(features_chunk)
                    profiler = StreamingProfile.from_reference_profile(ref)
                profiler.update(features_chunk)
                total_rows_processed += len(features_chunk)

        if profiler is None or total_rows_processed == 0:
            _abort("No valid transaction records found to profile.")

        ref_profile = profiler.to_reference_profile()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(ref_profile, indent=2), encoding="utf-8")

        if checkpoint_output is not None:
            checkpoint_output.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_output.write_text(json.dumps(profiler.to_dict(), indent=2), encoding="utf-8")

        typer.echo(
            f"Successfully updated streaming profile for {len(ref_profile)} features "
            f"across {total_rows_processed} transactions."
        )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DriftError,
    ) as exc:
        _abort(str(exc))


@app.command("simulate-drift")
def simulate_drift_command(
    data: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Input CSV dataset to inject drift into.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination CSV file for drifted dataset."),
    ],
    features: Annotated[
        list[str] | None,
        typer.Option(help="Specific features to drift (repeat flag; defaults to all non-target)."),
    ] = None,
    mean_offset: Annotated[
        float,
        typer.Option(help="Additive shift applied to feature distributions."),
    ] = 0.0,
    variance_scale: Annotated[
        float,
        typer.Option(min=0.0, help="Multiplicative scale applied to standard deviations."),
    ] = 1.0,
    anomaly_fraction: Annotated[
        float,
        typer.Option(min=0.0, max=1.0, help="Fraction of rows to inject anomaly spikes into."),
    ] = 0.0,
    anomaly_scale: Annotated[
        float,
        typer.Option(min=0.0, help="Magnitude multiplier for injected anomaly spikes."),
    ] = 5.0,
    sample_fraction: Annotated[
        float,
        typer.Option(min=0.01, max=1.0, help="Fraction of recent tail rows to modify."),
    ] = 1.0,
    seed: Annotated[
        int,
        typer.Option(help="Random seed for repeatable noise and sampling."),
    ] = 42,
    target: Annotated[
        str,
        typer.Option(help="Optional label column to preserve without modification."),
    ] = DEFAULT_TARGET,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace existing destination file."),
    ] = False,
) -> None:
    """Inject synthetic distribution shifts and anomalies for chaos and surveillance testing."""
    _guard_output(output, overwrite)

    try:
        frame = pd.read_csv(data)
        drifted = inject_drift(
            frame,
            target_features=features,
            mean_offset=mean_offset,
            variance_scale=variance_scale,
            anomaly_fraction=anomaly_fraction,
            anomaly_scale=anomaly_scale,
            sample_fraction=sample_fraction,
            target_column=target,
            random_state=seed,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        drifted.to_csv(output, index=False)
        num_drifted_features = (
            len(features) if features else len([c for c in frame.columns if c != target])
        )
        affected_rows = max(1, round(len(frame) * sample_fraction))
        typer.echo(
            f"Successfully injected drift into {num_drifted_features} features across "
            f"{affected_rows}/{len(frame)} rows. Saved to {output}."
        )
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        DataValidationError,
    ) as exc:
        _abort(str(exc))


@app.command("calibration")
def calibration_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="Labeled transactions CSV."
        ),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary label column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    bins: Annotated[
        int,
        typer.Option(min=2, max=20, help="Equal-width reliability bins."),
    ] = 10,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
) -> None:
    """Report reliability bins and Brier decomposition for labeled transactions.

    Use held-out labeled data (never the threshold-tuning validation split) to
    judge whether predicted probabilities mean what they say.
    """
    _guard_output(output, overwrite)

    try:
        model = load_model(model_path)
        dataset = load_csv(data, target_column=target)
        probabilities = model.predict_probabilities(dataset.features)
        report = calibration_report(dataset.target.to_numpy(), probabilities, bins=bins).to_dict()
        report_json = json.dumps(
            {
                "model_version": str(model.metadata["dataset_fingerprint"])[:12],
                **report,
            },
            indent=2,
        )
        _emit_report(report_json, output)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DataValidationError,
        ValueError,
    ) as exc:
        _abort(str(exc))


@app.command("thresholds")
def thresholds_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="Labeled transactions CSV."
        ),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary label column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    thresholds: Annotated[
        str,
        typer.Option(help="Comma-separated candidate thresholds, e.g. '0.2,0.5,0.8'."),
    ] = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    false_positive_cost: Annotated[
        float | None,
        typer.Option(help="Override the model's false-positive cost weight."),
    ] = None,
    false_negative_cost: Annotated[
        float | None,
        typer.Option(help="Override the model's false-negative cost weight."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
) -> None:
    """Score candidate thresholds on labeled transactions.

    Reports precision, recall, F1, and expected cost per threshold alongside
    the model's tuned operating point. Use held-out labeled data (never the
    threshold-tuning validation split). Costs default to the model's training
    policy unless overridden.
    """
    _guard_output(output, overwrite)

    try:
        model = load_model(model_path)
        dataset = load_csv(data, target_column=target)
        candidates = _parse_thresholds(thresholds)
        policy_name, fp_cost, fn_cost = _resolve_report_costs(
            model, false_positive_cost, false_negative_cost
        )
        payload = _thresholds_payload(model, dataset, candidates, policy_name, fp_cost, fn_cost)
        report_json = json.dumps(
            {
                "model_version": str(model.metadata["dataset_fingerprint"])[:12],
                **payload,
            },
            indent=2,
        )
        _emit_report(report_json, output)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DataValidationError,
        ValueError,
    ) as exc:
        _abort(str(exc))


def _thresholds_payload(
    model: FraudModel,
    dataset: ValidatedDataset,
    candidates: list[float],
    policy_name: str,
    false_positive_cost: float,
    false_negative_cost: float,
) -> dict[str, Any]:
    """Score candidate thresholds plus the tuned operating point on labeled data."""
    probabilities = model.predict_probabilities(dataset.features)
    y_true = dataset.target.to_numpy()
    tradeoff = summarize_thresholds(
        y_true,
        probabilities,
        candidates,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    ).to_dict()
    at_tuned = evaluate_predictions(y_true, probabilities, threshold=model.threshold)
    tuned_cost = expected_classification_cost(
        y_true,
        probabilities,
        threshold=model.threshold,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    tuned_row = ThresholdRow(
        threshold=model.threshold,
        precision=at_tuned.precision,
        recall=at_tuned.recall,
        f1=at_tuned.f1,
        expected_cost_per_transaction=tuned_cost,
        flagged=at_tuned.false_positives + at_tuned.true_positives,
        flagged_rate=(at_tuned.false_positives + at_tuned.true_positives) / y_true.size,
        true_positives=at_tuned.true_positives,
        false_positives=at_tuned.false_positives,
    ).to_dict()
    return {
        "model_threshold": model.threshold,
        "cost_policy": {
            "name": policy_name,
            "false_positive_cost": false_positive_cost,
            "false_negative_cost": false_negative_cost,
        },
        "false_positive_cost": false_positive_cost,
        "false_negative_cost": false_negative_cost,
        "model_threshold_metrics": tuned_row,
        **tradeoff,
    }


def _benchmark_payload(
    model: FraudModel,
    features: pd.DataFrame,
    sizes: list[int],
    repeat: int,
) -> dict[str, Any]:
    """Time offline batch scoring and report latency plus throughput."""
    rows = len(features)
    results = []
    for size in sizes:
        batch = features.iloc[[index % rows for index in range(size)]]
        model.predict_probabilities(batch)  # warmup, excluded from timing
        samples = []
        for _ in range(repeat):
            started = time.perf_counter()
            model.predict_probabilities(batch)
            samples.append((time.perf_counter() - started) * 1_000)
        median_ms = max(statistics.median(samples), 1e-9)
        results.append(
            {
                "batch_size": size,
                "median_ms": median_ms,
                "ms_per_transaction": median_ms / size,
                "transactions_per_second": 1_000.0 / (median_ms / size),
            }
        )
    return {"rows_available": rows, "repeat": repeat, "results": results}


def _parse_thresholds(raw: str) -> list[float]:
    try:
        return [float(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid thresholds {raw!r}: every entry must be a number.") from exc


def _resolve_report_costs(
    model: object,
    false_positive_cost: float | None,
    false_negative_cost: float | None,
) -> tuple[str, float, float]:
    """Resolve the effective named cost policy for a report.

    Without overrides the model's persisted policy applies; any override
    produces a policy named "custom" so ad-hoc weights are never confused
    with a recorded business-cost definition.
    """
    metadata = getattr(model, "metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Model artifact metadata is invalid.")
    policy = metadata.get("cost_policy", {})
    if policy is None:
        policy = {}
    if not isinstance(policy, dict):
        raise ValueError("Model artifact cost_policy is invalid.")
    training_config = metadata.get("training_config", {})
    if training_config is None:
        training_config = {}
    if not isinstance(training_config, dict):
        raise ValueError("Model artifact training_config is invalid.")
    policy_name = policy.get("name", "default")
    if not isinstance(policy_name, str) or not policy_name.strip():
        raise ValueError("Model artifact cost_policy name is invalid.")
    base_fp = policy.get("false_positive_cost", training_config.get("false_positive_cost", 1.0))
    base_fn = policy.get("false_negative_cost", training_config.get("false_negative_cost", 10.0))
    raw_fp: Any = base_fp if false_positive_cost is None else false_positive_cost
    raw_fn: Any = base_fn if false_negative_cost is None else false_negative_cost
    try:
        fp_cost = float(raw_fp)
        fn_cost = float(raw_fn)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid classification costs: {exc}") from exc
    if false_positive_cost is None and false_negative_cost is None:
        return (policy_name, fp_cost, fn_cost)
    return ("custom", fp_cost, fn_cost)


@app.command("promote")
def promote_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    heldout: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="Held-out labeled transactions."
        ),
    ],
    recent: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="Recent transactions for drift."
        ),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary label column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    thresholds: Annotated[
        str,
        typer.Option(help="Comma-separated candidate thresholds, e.g. '0.2,0.5,0.8'."),
    ] = "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    false_positive_cost: Annotated[
        float | None,
        typer.Option(help="Override the model's false-positive cost weight."),
    ] = None,
    false_negative_cost: Annotated[
        float | None,
        typer.Option(help="Override the model's false-negative cost weight."),
    ] = None,
    bins: Annotated[
        int,
        typer.Option(min=2, max=20, help="Equal-width reliability bins."),
    ] = 10,
    batch_sizes: Annotated[
        str,
        typer.Option(help="Comma-separated scoring batch sizes, e.g. '1,10,100'."),
    ] = "1,10,100",
    repeat: Annotated[
        int,
        typer.Option(min=1, max=10, help="Timed runs per batch size; the median is reported."),
    ] = 3,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON bundle destination."),
    ] = None,
    audit_log: Annotated[
        Path | None,
        typer.Option(
            "--audit-log",
            "-a",
            help="Optional JSONL destination for structured promotion audit events.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing bundle file."),
    ] = False,
) -> None:
    """Assemble the promotion evidence bundle for a challenger model.

    Runs calibration, threshold, drift, and benchmark evidence against held-out
    labeled data and recent traffic, and packs the results with the model card
    summary into one reviewable document. Assessment only: nothing is trained
    and the bundle states facts, not a promotion verdict.
    """
    _guard_output(output, overwrite)

    try:
        model = load_model(model_path)
        labeled = load_csv(heldout, target_column=target)
        recent_features = model.validate_features(
            pd.read_csv(recent).drop(columns=target, errors="ignore")
        )
        candidates = _parse_thresholds(thresholds)
        policy_name, fp_cost, fn_cost = _resolve_report_costs(
            model, false_positive_cost, false_negative_cost
        )
        sizes = _parse_batch_sizes(batch_sizes)
        profile = model.metadata.get("reference_profile")
        if not isinstance(profile, dict):
            raise DriftError("Model artifact does not contain a reference profile.")
        bundle: dict[str, Any] = {
            "model_version": str(model.metadata["dataset_fingerprint"])[:12],
            "model": {
                "estimator": model.metadata["estimator"],
                "threshold": model.threshold,
                "cost_policy": model.metadata.get("cost_policy"),
                "created_at": model.metadata["created_at"],
                "test_metrics": model.metadata["test_metrics"],
            },
            "calibration": calibration_report(
                labeled.target.to_numpy(),
                model.predict_probabilities(labeled.features),
                bins=bins,
            ).to_dict(),
            "thresholds": _thresholds_payload(
                model, labeled, candidates, policy_name, fp_cost, fn_cost
            ),
            "drift": assess_drift(
                profile, recent_features, thresholds=model.metadata.get("drift_thresholds")
            ).to_dict(),
            "benchmark": _benchmark_payload(model, labeled.features, sizes, repeat),
        }
        _emit_report(json.dumps(bundle, indent=2), output)

        if audit_log is not None:
            sink = JsonlAuditSink(audit_log)
            try:
                promotion_event = build_promotion_audit_event(
                    model_version=str(model.metadata.get("dataset_fingerprint", ""))[:12],
                    dataset_fingerprint=str(model.metadata.get("dataset_fingerprint", "")),
                    bundle_summary={
                        "model_version": bundle["model_version"],
                        "estimator": bundle["model"]["estimator"],
                        "threshold": bundle["model"]["threshold"],
                        "test_metrics": bundle["model"]["test_metrics"],
                        "drift_detected": bundle["drift"].get("drift_detected", False),
                        "warning_detected": bundle["drift"].get("warning_detected", False),
                    },
                    metadata={"heldout_path": str(heldout), "recent_path": str(recent)},
                )
                sink.emit(promotion_event)
            finally:
                sink.close()
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        ModelArtifactError,
        DataValidationError,
        DriftError,
        ValueError,
    ) as exc:
        _abort(str(exc))


@app.command("compliance")
def compliance_command(
    bundle: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Promotion bundle JSON produced by the promote command.",
        ),
    ],
    stability: Annotated[
        Path | None,
        typer.Option(
            "--stability",
            help="Optional stability report JSON to include in the HTML report.",
        ),
    ] = None,
    artifact: Annotated[
        Path | None,
        typer.Option(
            "--artifact",
            help="Optional model artifact directory or manifest JSON for integrity evidence.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional HTML report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
) -> None:
    """Render promotion evidence as a self-contained HTML compliance report."""
    _guard_output(output, overwrite)
    try:
        bundle_payload = _read_json_mapping(bundle, "promotion bundle")
        stability_payload = (
            _read_json_mapping(stability, "stability report") if stability is not None else None
        )
        manifest_payload = None
        if artifact is not None:
            manifest_path = artifact / MANIFEST_FILENAME if artifact.is_dir() else artifact
            manifest_payload = _read_json_mapping(manifest_path, "artifact manifest")
        report = render_compliance_report(
            bundle_payload,
            stability=stability_payload,
            manifest=manifest_payload,
        )
        if output is not None:
            _atomic_write_text(report, output)
        typer.echo(report)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ComplianceReportError) as exc:
        _abort(str(exc))


def _read_json_mapping(path: Path, description: str) -> dict[str, Any]:
    """Read a JSON object used as compliance evidence."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ComplianceReportError(f"Invalid {description} JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ComplianceReportError(f"The {description} must be a JSON object.")
    return payload


@app.command("model-card")
def model_card_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    verbose: Annotated[
        bool,
        typer.Option(help="Include full model card with all metadata."),
    ] = False,
    git_info_flag: Annotated[
        bool,
        typer.Option(
            "--git-info/--no-git-info", help="Include Git commit information if available."
        ),
    ] = True,
) -> None:
    """Display model card with versioning, lineage, and provenance information.

    Shows content-addressable identifiers (SHA-256 of training data,
    hyperparameters, and code version), training configuration, and
    performance metrics. Optionally includes Git commit information.
    """
    try:
        model = load_model(model_path)
        metadata = model.metadata

        git_info = _git_info() if git_info_flag else {}

        # Build model card
        card: dict[str, Any] = {
            "model_version": str(metadata.get("dataset_fingerprint", ""))[:12],
            "dataset_fingerprint": metadata.get("dataset_fingerprint"),
            "lineage": metadata.get("lineage"),
            "created_at": metadata.get("created_at"),
            "estimator": metadata.get("estimator"),
            "threshold": metadata.get("threshold"),
            "artifact_version": metadata.get("artifact_version"),
            "training_config": metadata.get("training_config"),
            "cost_policy": metadata.get("cost_policy"),
            "drift_thresholds": metadata.get("drift_thresholds"),
            "splits": metadata.get("splits"),
            "split_time_ranges": metadata.get("split_time_ranges"),
            "test_metrics": metadata.get("test_metrics"),
            "validation_metrics": metadata.get("validation_metrics"),
            "feature_count": metadata.get("feature_count"),
            "row_count": metadata.get("row_count"),
            "fraud_count": metadata.get("fraud_count"),
            "fraud_rate": metadata.get("fraud_rate"),
            "feature_effects": metadata.get("feature_effects") if verbose else None,
            "scaler_mean": metadata.get("scaler_mean") if verbose else None,
            "scaler_scale": metadata.get("scaler_scale") if verbose else None,
        }

        if git_info:
            card["git"] = git_info

        if not verbose:
            # Compact view
            compact = {
                "model_version": card["model_version"],
                "dataset_fingerprint": card["dataset_fingerprint"],
                "lineage": card["lineage"],
                "estimator": card["estimator"],
                "threshold": card["threshold"],
                "created_at": card["created_at"],
                "test_roc_auc": card.get("test_metrics", {}).get("roc_auc"),
                "test_f1": card.get("test_metrics", {}).get("f1"),
            }
            if git_info:
                compact["git"] = git_info
            typer.echo(json.dumps(compact, indent=2, sort_keys=True))
        else:
            typer.echo(json.dumps(card, indent=2, sort_keys=True))

    except (
        OSError,
        ModelArtifactError,
        ValueError,
    ) as exc:
        _abort(str(exc))


@app.command("serve")
def serve_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model file or artifact directory."),
    ],
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65_535, help="TCP port.")] = 8000,
    otlp_endpoint: Annotated[
        str | None,
        typer.Option(help="Optional OTLP/HTTP traces endpoint; env fallback is supported."),
    ] = None,
    otlp_service_name: Annotated[
        str | None,
        typer.Option(help="Service name included in optional OTLP spans."),
    ] = None,
    otlp_timeout_seconds: Annotated[
        float,
        typer.Option(min=0.01, help="Optional OTLP collector request timeout in seconds."),
    ] = 0.5,
    attestation: Annotated[
        Path | None,
        typer.Option(
            "--attestation",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional signed attestation required before serving.",
        ),
    ] = None,
    trust_bundle: Annotated[
        Path | None,
        typer.Option(
            "--trust-bundle",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional rotation-aware trust bundle paired with --attestation.",
        ),
    ] = None,
    api_key: Annotated[
        list[str] | None,
        typer.Option(
            "--api-key",
            help="Valid X-API-Key value; repeat for multiple keys. Env fallback is FRAUD_API_KEYS.",
        ),
    ] = None,
    rate_limit_requests: Annotated[
        int,
        typer.Option(
            min=0,
            help=(
                "Max requests per client IP per window; 0 disables. "
                "Env fallback is FRAUD_RATE_LIMIT_REQUESTS."
            ),
        ),
    ] = 0,
    rate_limit_window_seconds: Annotated[
        float,
        typer.Option(
            min=0.01,
            help=("Rate-limit window in seconds. Env fallback is FRAUD_RATE_LIMIT_WINDOW_SECONDS."),
        ),
    ] = 60.0,
    max_concurrent_scoring: Annotated[
        int,
        typer.Option(
            min=0,
            help=(
                "Max scoring requests running at once; 0 disables. "
                "Env fallback is FRAUD_MAX_CONCURRENT_SCORING."
            ),
        ),
    ] = 0,
    rules: Annotated[
        Path | None,
        typer.Option(
            "--rules",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional declarative JSON rules file for decision policy overrides.",
        ),
    ] = None,
    rule_precedence: Annotated[
        str,
        typer.Option(
            "--rule-precedence",
            help="Precedence: 'rules_override_model' or 'model_overrides_rules'.",
        ),
    ] = "rules_override_model",
    challenger_model: Annotated[
        Path | None,
        typer.Option(
            "--challenger-model",
            exists=True,
            readable=True,
            help="Optional candidate Challenger model artifact directory or file.",
        ),
    ] = None,
    routing_strategy: Annotated[
        str | None,
        typer.Option(
            "--routing-strategy",
            help="Traffic split strategy (e.g. champion_only, canary, hash, percentage).",
        ),
    ] = None,
    challenger_weight: Annotated[
        float | None,
        typer.Option(
            "--challenger-weight",
            min=0.0,
            max=1.0,
            help="Traffic weight assigned to Challenger (0.0 to 1.0).",
        ),
    ] = None,
    routing_entity_key: Annotated[
        str | None,
        typer.Option(
            "--routing-entity-key",
            help="Entity identifier key for sticky hash partitioning (default 'card_id').",
        ),
    ] = None,
    canary_max_discrepancy: Annotated[
        float | None,
        typer.Option(
            "--canary-max-discrepancy",
            min=0.0,
            max=1.0,
            help="Max allowable canary flip rate before safeguard trip.",
        ),
    ] = None,
    canary_max_divergence: Annotated[
        float | None,
        typer.Option(
            "--canary-max-divergence",
            min=0.0,
            max=1.0,
            help="Max allowable canary mean probability divergence before safeguard trip.",
        ),
    ] = None,
    canary_auto_rollback: Annotated[
        bool,
        typer.Option(
            "--canary-auto-rollback/--no-canary-auto-rollback",
            help="Automatically roll back canary routing if discrepancy safeguards trip.",
        ),
    ] = True,
    feature_store: Annotated[
        Path | None,
        typer.Option(
            "--feature-store",
            exists=True,
            dir_okay=False,
            readable=True,
            help=(
                "Optional path to serialized feature store JSON file. "
                "Env fallback is FRAUD_FEATURE_STORE_PATH."
            ),
        ),
    ] = None,
) -> None:
    """Run the versioned HTTP prediction service with optional trace export."""
    from fraud_detection.api import create_app
    from fraud_detection.rules import RulePrecedence

    try:
        resolved_prec = RulePrecedence(rule_precedence.strip().lower())
    except ValueError:
        _abort(
            f"Invalid --rule-precedence '{rule_precedence}'. "
            "Must be 'rules_override_model' or 'model_overrides_rules'."
        )

    resolved_strategy: TrafficSplitStrategy | None = None
    if routing_strategy is not None:
        try:
            resolved_strategy = TrafficSplitStrategy(routing_strategy.strip().lower())
        except ValueError:
            valid_strategies = ", ".join(s.value for s in TrafficSplitStrategy)
            _abort(
                f"Invalid --routing-strategy '{routing_strategy}'. "
                f"Must be one of: {valid_strategies}."
            )

    try:
        model = load_model(model_path)
    except ModelArtifactError as exc:
        _abort(str(exc))
    uvicorn.run(
        create_app(
            model=model,
            api_keys=api_key,
            rate_limit_requests=rate_limit_requests,
            rate_limit_window_seconds=rate_limit_window_seconds,
            max_concurrent_scoring=max_concurrent_scoring,
            otlp_endpoint=otlp_endpoint,
            otlp_service_name=otlp_service_name,
            otlp_timeout_seconds=otlp_timeout_seconds,
            attestation_path=attestation,
            trust_bundle_path=trust_bundle,
            rules_path=rules,
            rule_precedence=resolved_prec,
            challenger_model_path=challenger_model,
            routing_strategy=resolved_strategy,
            challenger_weight=challenger_weight,
            routing_entity_key=routing_entity_key,
            canary_max_discrepancy=canary_max_discrepancy,
            canary_max_divergence=canary_max_divergence,
            canary_auto_rollback=canary_auto_rollback,
            feature_store_path=feature_store,
        ),
        host=host,
        port=port,
    )


@app.command("backtest-policy")
def backtest_policy_command(
    audit_log: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, readable=True, help="JSONL audit log to backtest."
        ),
    ],
    candidate_review: Annotated[
        float,
        typer.Option(
            "--candidate-review", "-r", min=0.0, max=1.0, help="Candidate review threshold."
        ),
    ],
    candidate_deny: Annotated[
        float,
        typer.Option("--candidate-deny", "-d", min=0.0, max=1.0, help="Candidate deny threshold."),
    ],
    baseline_review: Annotated[
        float | None,
        typer.Option(
            "--baseline-review", min=0.0, max=1.0, help="Optional baseline review threshold."
        ),
    ] = None,
    baseline_deny: Annotated[
        float | None,
        typer.Option("--baseline-deny", min=0.0, max=1.0, help="Optional baseline deny threshold."),
    ] = None,
    manual_review_cost: Annotated[
        float,
        typer.Option(min=0.0, help="Operational cost per challenged transaction."),
    ] = 5.0,
    false_deny_cost: Annotated[
        float,
        typer.Option(min=0.0, help="Friction/support cost per legitimate transaction denied."),
    ] = 50.0,
    missed_fraud_cost: Annotated[
        float,
        typer.Option(min=0.0, help="Loss cost per undetected fraud allowed."),
    ] = 200.0,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output raw JSON instead of formatted text."),
    ] = False,
) -> None:
    """Counterfactually backtest tiered decision thresholds against audit logs."""
    _guard_output(output, overwrite)
    try:
        candidate = TieredThresholds(candidate_review, candidate_deny)
        baseline: TieredThresholds | None = None
        if baseline_review is not None or baseline_deny is not None:
            if baseline_review is None or baseline_deny is None:
                _abort("Both --baseline-review and --baseline-deny must be provided together.")
            baseline = TieredThresholds(baseline_review, baseline_deny)

        report = backtest_audit_policy(
            audit_log_path=audit_log,
            candidate_thresholds=candidate,
            baseline_thresholds=baseline,
            manual_review_cost=manual_review_cost,
            false_deny_cost=false_deny_cost,
            missed_fraud_cost=missed_fraud_cost,
        )
    except (OSError, ValueError, TypeError) as exc:
        _abort(str(exc))

    report_dict = report.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if json_output or output is None:
        if json_output:
            typer.echo(report_json)
        else:
            matrix = report.transition_matrix
            typer.echo(
                f"Policy Backtest: {report.rows} records evaluated\n"
                f"Baseline: review={report.baseline_thresholds.review_threshold:.4f}, "
                f"deny={report.baseline_thresholds.deny_threshold:.4f}\n"
                f"Candidate: review={report.candidate_thresholds.review_threshold:.4f}, "
                f"deny={report.candidate_thresholds.deny_threshold:.4f}\n"
                f"Turnover: {matrix.turnover_count} / {matrix.total_records} "
                f"({matrix.turnover_rate:.1%})\n"
                f"Review Workload Delta: {report.review_count_delta:+d} "
                f"({report.review_rate_delta:+.1%})\n"
                f"Deny Volume Delta: {report.deny_count_delta:+d} "
                f"({report.deny_rate_delta:+.1%})\n"
                f"Transition Matrix (Baseline -> Candidate):\n"
                f"  ALLOW     -> ALLOW: {matrix.allow_to_allow:<5} "
                f"CHALLENGE: {matrix.allow_to_challenge:<5} "
                f"DENY: {matrix.allow_to_deny:<5}\n"
                f"  CHALLENGE -> ALLOW: {matrix.challenge_to_allow:<5} "
                f"CHALLENGE: {matrix.challenge_to_challenge:<5} "
                f"DENY: {matrix.challenge_to_deny:<5}\n"
                f"  DENY      -> ALLOW: {matrix.deny_to_allow:<5} "
                f"CHALLENGE: {matrix.deny_to_challenge:<5} "
                f"DENY: {matrix.deny_to_deny:<5}"
            )


@app.command("slice-metrics")
def slice_metrics_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model artifact file or directory."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Evaluation dataset CSV."),
    ],
    slice_column: Annotated[
        str,
        typer.Option("--slice-column", "-s", help="Categorical column name defining slices."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary target column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    threshold: Annotated[
        float | None,
        typer.Option(min=0.0, max=1.0, help="Custom binary classification threshold."),
    ] = None,
    use_tiered: Annotated[
        bool,
        typer.Option("--use-tiered", help="Use model's tuned tiered thresholds if available."),
    ] = False,
    min_slice_size: Annotated[
        int,
        typer.Option(min=1, help="Minimum record count to evaluate a slice."),
    ] = 1,
    min_recall_disparity: Annotated[
        float,
        typer.Option(min=0.0, help="Minimum acceptable slice recall disparity ratio."),
    ] = 0.8,
    max_fpr_disparity: Annotated[
        float,
        typer.Option(min=0.0, help="Maximum acceptable slice false-positive disparity ratio."),
    ] = 1.5,
    fail_on_disparity: Annotated[
        bool,
        typer.Option("--fail-on-disparity", help="Exit code 1 if any slice is underperforming."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output raw JSON instead of formatted text."),
    ] = False,
    alert_webhook_url: Annotated[
        str | None,
        typer.Option(
            "--alert-webhook-url",
            help=(
                "HTTP webhook URL to receive disparity alert when "
                "underperforming slices are detected."
            ),
        ),
    ] = None,
) -> None:
    """Evaluate decision performance and disparity across data sub-populations."""
    _guard_output(output, overwrite)
    try:
        model = load_model(model_path)
        df = pd.read_csv(data)
        if target not in df.columns:
            _abort(f"Target column {target!r} not found in {data}.")
        if slice_column not in df.columns:
            _abort(f"Slice column {slice_column!r} not found in {data}.")

        y_true = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=int)
        slice_values = df[slice_column].astype(str).to_numpy()

        feature_cols = list(model.feature_names)
        missing_features = [col for col in feature_cols if col not in df.columns]
        if missing_features:
            _abort(f"Missing required model features in data: {missing_features}.")

        features_df = df[feature_cols]
        probs = model.predict_probabilities(features_df)

        eff_threshold = threshold if threshold is not None else (model.threshold or 0.5)
        eff_tiered = model.tiered_thresholds if use_tiered else None

        report = evaluate_slices(
            y_true=y_true,
            probabilities=probs,
            slices=slice_values,
            threshold=eff_threshold,
            tiered_thresholds=eff_tiered,
            min_slice_size=min_slice_size,
            min_recall_disparity=min_recall_disparity,
            max_fpr_disparity=max_fpr_disparity,
        )

        if alert_webhook_url and report.underperforming_slices:
            _send_slice_disparity_alert(
                report=report,
                webhook_url=alert_webhook_url,
                model_version=str(model.metadata.get("dataset_fingerprint", ""))[:12],
                slice_column=slice_column,
            )
    except (OSError, ValueError, TypeError, ModelArtifactError) as exc:
        _abort(str(exc))

    report_dict = report.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if json_output or output is None:
        if json_output:
            typer.echo(report_json)
        else:
            typer.echo(
                f"Slice Disparity Analysis: {report.total_records} records across "
                f"{len(report.slices)} slices\n"
                f"Global: fraud_rate={report.global_fraud_rate:.2%}, "
                f"recall={report.global_recall:.2%}, "
                f"fpr={report.global_false_positive_rate:.2%}\n"
                f"Disparity bounds: min_recall={report.min_recall_disparity:.2f}, "
                f"max_fpr={report.max_fpr_disparity:.2f}\n"
                f"{'Slice':<20} {'Count':<8} {'Fraud%':<8} {'Recall':<8} "
                f"{'RecDisp':<9} {'FPR':<8} {'FprDisp':<9} {'Status'}"
            )
            for s in report.slices:
                status_str = "UNDERPERFORMING" if s.is_underperforming else "PASS"
                typer.echo(
                    f"{s.slice_name:<20} {s.count:<8} {s.fraud_rate:<8.2%} {s.recall:<8.2%} "
                    f"{s.recall_disparity:<9.2f} {s.false_positive_rate:<8.2%} "
                    f"{s.fpr_disparity:<9.2f} {status_str}"
                )
            if report.underperforming_slices:
                under_str = ", ".join(report.underperforming_slices)
                typer.echo(f"\nWarning: Underperforming slices detected: {under_str}")

    if fail_on_disparity and report.underperforming_slices:
        raise typer.Exit(code=1)


@app.command("test-rules")
def test_rules_command(
    rules_file: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Declarative JSON rules file to evaluate.",
        ),
    ],
    data: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Dataset CSV to evaluate rules against.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output JSON destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing output file."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output raw JSON instead of table."),
    ] = False,
) -> None:
    """Validate declarative rules syntax and report match statistics against a dataset."""
    _guard_output(output, overwrite)
    from fraud_detection.rules import RuleError, RuleSet

    try:
        rule_set = RuleSet.load_file(rules_file)
    except (RuleError, OSError, ValueError, FileNotFoundError) as exc:
        _abort(f"Failed to load rules from {rules_file}: {exc}")

    try:
        df = pd.read_csv(data)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        _abort(f"Failed to load dataset from {data}: {exc}")

    total_records = len(df)
    records = df.to_dict(orient="records")

    per_rule_matches: dict[str, int] = {rule.rule_id: 0 for rule in rule_set.rules}
    per_rule_effective_matches: dict[str, int] = {rule.rule_id: 0 for rule in rule_set.rules}
    total_effective_matched = 0

    for rec in records:
        str_rec = {str(k): v for k, v in rec.items()}
        for rule in rule_set.rules:
            if rule.evaluate(str_rec):
                per_rule_matches[rule.rule_id] += 1
        eval_res = rule_set.evaluate_record(str_rec)
        if eval_res.matched and eval_res.matched_rule_id:
            per_rule_effective_matches[eval_res.matched_rule_id] += 1
            total_effective_matched += 1

    match_rate = round(total_effective_matched / total_records, 4) if total_records > 0 else 0.0
    summary: dict[str, Any] = {
        "rules_file": str(rules_file),
        "total_rules": len(rule_set),
        "data_file": str(data),
        "total_records": total_records,
        "matched_records": total_effective_matched,
        "match_rate": match_rate,
        "unmatched_records": total_records - total_effective_matched,
        "rules": [
            {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "priority": rule.priority,
                "action": rule.action.value,
                "standalone_matches": per_rule_matches[rule.rule_id],
                "standalone_match_rate": (
                    round(per_rule_matches[rule.rule_id] / total_records, 4)
                    if total_records > 0
                    else 0.0
                ),
                "effective_matches": per_rule_effective_matches[rule.rule_id],
                "effective_match_rate": (
                    round(per_rule_effective_matches[rule.rule_id] / total_records, 4)
                    if total_records > 0
                    else 0.0
                ),
            }
            for rule in rule_set.rules
        ],
    }

    report_json = json.dumps(summary, indent=2)
    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if json_output or output is None:
        if json_output:
            typer.echo(report_json)
        else:
            typer.echo(
                f"Rule Evaluation: {len(rule_set)} rules evaluated across {total_records} records\n"
                f"Total Matched: {total_effective_matched} ({match_rate:.2%})\n"
                f"{'Rule ID':<16} {'Priority':<10} {'Action':<10} {'Standalone':<12} "
                f"{'Effective':<12} {'Eff Rate':<10} {'Name'}"
            )
            for r in summary["rules"]:
                standalone = r["standalone_matches"]
                effective = r["effective_matches"]
                eff_rate = r["effective_match_rate"]
                typer.echo(
                    f"{r['rule_id']:<16} {r['priority']:<10} {r['action']:<10} "
                    f"{standalone:<12} {effective:<12} {eff_rate:<10.2%} {r['name']}"
                )


@app.command("compute-velocity")
def compute_velocity(
    data: Annotated[
        Path,
        typer.Option(
            "--data",
            "-d",
            help="Path to CSV dataset to enrich with sliding window velocity features.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Destination path for enriched dataset (CSV)."),
    ],
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Optional path to custom VelocityConfig JSON file.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    entity_col: Annotated[
        str | None,
        typer.Option(
            "--entity-col",
            help="Column name identifying entity stream (e.g. card_id, user_id).",
        ),
    ] = None,
    timestamp_col: Annotated[
        str | None,
        typer.Option(
            "--timestamp-col",
            help="Column name containing transaction timestamps (default: Time).",
        ),
    ] = None,
    amount_col: Annotated[
        str | None,
        typer.Option(
            "--amount-col",
            help="Column name containing transaction amounts (default: Amount).",
        ),
    ] = None,
    windows: Annotated[
        str | None,
        typer.Option(
            "--windows",
            help="Comma-separated window durations in seconds (e.g. 300,3600,86400).",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing output file."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output execution summary in JSON."),
    ] = False,
) -> None:
    """Compute sliding window behavioral velocity features across a dataset."""
    _guard_output(output, overwrite)
    from fraud_detection.velocity import (
        VelocityConfig,
        VelocityError,
        VelocityWindow,
        compute_batch_velocity,
    )

    try:
        if config_file is not None:
            base_cfg = VelocityConfig.load_file(config_file)
        else:
            base_cfg = VelocityConfig()
    except (VelocityError, OSError, ValueError, FileNotFoundError) as exc:
        _abort(f"Failed to load velocity configuration: {exc}")

    # Apply overrides
    parsed_windows: tuple[VelocityWindow, ...] = base_cfg.windows
    if windows is not None:
        try:
            durations = [float(w.strip()) for w in windows.split(",") if w.strip()]
            if not durations:
                raise ValueError("No durations provided in --windows.")
            parsed_windows = tuple(VelocityWindow(duration_seconds=dur) for dur in durations)
        except (ValueError, VelocityError) as exc:
            _abort(f"Invalid window specification {windows!r}: {exc}")

    try:
        cfg = VelocityConfig(
            entity_key=entity_col if entity_col is not None else base_cfg.entity_key,
            timestamp_key=timestamp_col if timestamp_col is not None else base_cfg.timestamp_key,
            amount_key=amount_col if amount_col is not None else base_cfg.amount_key,
            windows=parsed_windows,
            include_ratios=base_cfg.include_ratios,
            include_deltas=base_cfg.include_deltas,
            feature_prefix=base_cfg.feature_prefix,
            max_events_per_entity=base_cfg.max_events_per_entity,
            max_entities=base_cfg.max_entities,
            default_entity_id=base_cfg.default_entity_id,
        )
    except VelocityError as exc:
        _abort(f"Invalid velocity configuration: {exc}")

    try:
        df = pd.read_csv(data)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        _abort(f"Failed to load dataset from {data}: {exc}")

    if df.empty:
        _abort("Input dataset is empty.")

    try:
        enriched_df = compute_batch_velocity(
            df,
            config=cfg,
            timestamp_col=timestamp_col,
            amount_col=amount_col,
            entity_col=entity_col,
        )
    except (VelocityError, ValueError) as exc:
        _abort(f"Velocity computation failed: {exc}")

    try:
        _atomic_write_csv(enriched_df, output)
    except OSError as exc:
        _abort(f"Failed to save enriched dataset to {output}: {exc}")

    generated_features = [col for col in enriched_df.columns if col.startswith(cfg.feature_prefix)]
    e_col = entity_col or cfg.entity_key
    distinct_entities = int(df[e_col].nunique()) if e_col in df.columns else 1

    window_names = [w.name or str(w.duration_seconds) for w in cfg.windows]
    summary = {
        "data_file": str(data),
        "output_file": str(output),
        "rows_processed": len(df),
        "distinct_entities": distinct_entities,
        "features_generated_count": len(generated_features),
        "features_generated": generated_features,
        "windows": window_names,
    }

    if json_output:
        typer.echo(json.dumps(summary, indent=2))
    else:
        typer.echo(
            f"Velocity Feature Enrichment Complete\n"
            f"Rows processed:       {len(df):,}\n"
            f"Distinct entities:    {distinct_entities:,}\n"
            f"Features generated:   {len(generated_features)} columns\n"
            f"Configured windows:   {', '.join(window_names)}\n"
            f"Enriched output:      {output}"
        )


@app.command("calibrate-eval")
def calibrate_eval(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Model artifact directory or file."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Evaluation dataset CSV."),
    ],
    target: Annotated[
        str,
        typer.Option(help="Binary label column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    bins: Annotated[
        int,
        typer.Option(min=2, max=100, help="Number of probability bins."),
    ] = 10,
    strategy: Annotated[
        CalibrationStrategy,
        typer.Option(help="Binning strategy: uniform, quantile, or tiered."),
    ] = CalibrationStrategy.UNIFORM,
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to baseline calibration JSON report for drift detection.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Allow overwriting an existing report file."),
    ] = False,
    fail_on_drift: Annotated[
        bool,
        typer.Option(help="Exit with non-zero status code if calibration drift is detected."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print machine-readable JSON output."),
    ] = False,
) -> None:
    """Evaluate model probability calibration surveillance diagnostics and detect drift."""
    _guard_output(output, overwrite)

    try:
        model = load_model(model_path)
    except ModelArtifactError as exc:
        _abort(f"Failed to load model from {model_path}: {exc}")

    try:
        dataset = load_csv(data, target_column=target)
    except (DataValidationError, ValueError, OSError) as exc:
        _abort(f"Failed to load dataset from {data}: {exc}")

    probabilities = model.predict_probabilities(dataset.features)
    y_true = dataset.target.to_numpy(dtype=float)

    try:
        diagnostics = compute_calibration_diagnostics(
            y_true,
            probabilities,
            bins=bins,
            strategy=strategy,
        )
    except ValueError as exc:
        _abort(f"Calibration diagnostics computation failed: {exc}")

    drift_report = None
    if baseline is not None:
        try:
            baseline_payload = json.loads(baseline.read_text(encoding="utf-8"))
            if isinstance(baseline_payload, dict) and "diagnostics" in baseline_payload:
                baseline_diag = CalibrationDiagnostics.from_dict(baseline_payload["diagnostics"])
            else:
                baseline_diag = CalibrationDiagnostics.from_dict(baseline_payload)
            drift_report = compute_calibration_drift(diagnostics, baseline_diag)
        except (json.JSONDecodeError, KeyError, ValueError, TypeError, OSError) as exc:
            _abort(f"Failed to load or compare baseline calibration report from {baseline}: {exc}")

    result_payload: dict[str, Any]
    if drift_report is not None:
        result_payload = {
            "diagnostics": diagnostics.to_dict(),
            "drift": drift_report.to_dict(),
        }
    else:
        result_payload = diagnostics.to_dict()

    if output is not None:
        _atomic_write_text(json.dumps(result_payload, indent=2) + "\n", output)

    if json_output:
        typer.echo(json.dumps(result_payload, indent=2))
    else:
        typer.echo("Calibration Surveillance Diagnostics")
        typer.echo(f"Rows:                       {diagnostics.rows:,}")
        typer.echo(f"Bins:                       {diagnostics.bins} ({diagnostics.strategy})")
        typer.echo(f"Expected Calibration Error: {diagnostics.expected_calibration_error:.4f}")
        typer.echo(f"Maximum Calibration Error:  {diagnostics.max_calibration_error:.4f}")
        typer.echo(f"Root Mean Squared Error:    {diagnostics.root_mean_squared_error:.4f}")
        typer.echo(f"Brier Score:                {diagnostics.brier_score:.4f}")
        typer.echo(f"Reliability:                {diagnostics.reliability:.4f}")
        typer.echo(f"Monotonicity Violations:    {diagnostics.monotonicity_violations}")
        if drift_report is not None:
            status_str = "DRIFT DETECTED" if drift_report.drift_detected else "STABLE"
            typer.echo(f"Calibration Drift:          {status_str}")
            typer.echo(f"ECE Shift:                  {drift_report.ece_shift:+.4f}")
            typer.echo(f"Max Gap Shift:              {drift_report.max_gap_shift:+.4f}")
            typer.echo(f"Brier Shift:                {drift_report.brier_shift:+.4f}")

    if fail_on_drift and drift_report is not None and drift_report.drift_detected:
        _abort(
            f"Calibration drift detected (ECE shift={drift_report.ece_shift:+.4f}, "
            f"max gap shift={drift_report.max_gap_shift:+.4f})."
        )


@app.command("recalibrate")
def recalibrate_command(
    model_path: Annotated[
        Path,
        typer.Argument(exists=True, readable=True, help="Source model artifact directory or file."),
    ],
    data: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Calibration dataset CSV."),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Destination directory for recalibrated model artifact.",
        ),
    ],
    method: Annotated[
        RecalibrationMethod,
        typer.Option(help="Recalibration algorithm: sigmoid, isotonic, or temperature."),
    ] = RecalibrationMethod.SIGMOID,
    retune_threshold: Annotated[
        bool,
        typer.Option(
            "--retune-threshold/--no-retune-threshold",
            help="Retune operational decision threshold on recalibrated probabilities.",
        ),
    ] = True,
    target: Annotated[
        str,
        typer.Option(help="Binary label column containing 0 and 1."),
    ] = DEFAULT_TARGET,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace existing destination directory."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print machine-readable JSON summary."),
    ] = False,
) -> None:
    """Fit a post-hoc probability recalibrator on a dataset and export updated artifact."""
    if output.exists() and (output / "model.joblib").exists() and not overwrite:
        _abort(f"Model artifact already exists at {output}. Pass --overwrite to replace it.")

    try:
        model = load_model(model_path)
    except ModelArtifactError as exc:
        _abort(f"Failed to load model from {model_path}: {exc}")

    try:
        dataset = load_csv(data, target_column=target)
    except (DataValidationError, ValueError, OSError) as exc:
        _abort(f"Failed to load dataset from {data}: {exc}")

    raw_probs = model.predict_probabilities(dataset.features, raw=True)
    y_true = dataset.target.to_numpy(dtype=float)
    pre_diag = compute_calibration_diagnostics(y_true, raw_probs)

    try:
        recalibrated = recalibrate_model(
            model,
            dataset,
            method=method,
            retune_threshold=retune_threshold,
        )
    except (ValueError, TypeError, ModelArtifactError) as exc:
        _abort(f"Model recalibration failed: {exc}")

    post_probs = recalibrated.predict_probabilities(dataset.features)
    post_diag = compute_calibration_diagnostics(y_true, post_probs)

    try:
        save_model(recalibrated, output)
    except (ModelArtifactError, OSError) as exc:
        _abort(f"Failed to save recalibrated model to {output}: {exc}")

    summary = {
        "method": method.value,
        "model_version": str(recalibrated.metadata.get("dataset_fingerprint", ""))[:12],
        "previous_threshold": round(float(model.threshold), 6),
        "updated_threshold": round(float(recalibrated.threshold), 6),
        "pre_calibration": {
            "expected_calibration_error": round(pre_diag.expected_calibration_error, 6),
            "max_calibration_error": round(pre_diag.max_calibration_error, 6),
            "brier_score": round(pre_diag.brier_score, 6),
        },
        "post_calibration": {
            "expected_calibration_error": round(post_diag.expected_calibration_error, 6),
            "max_calibration_error": round(post_diag.max_calibration_error, 6),
            "brier_score": round(post_diag.brier_score, 6),
        },
        "artifact_path": str(output),
    }

    if json_output:
        typer.echo(json.dumps(summary, indent=2))
    else:
        typer.echo("Post-Hoc Model Recalibration Complete")
        typer.echo(f"Algorithm:            {method.value}")
        typer.echo(f"Original Threshold:   {model.threshold:.4f}")
        typer.echo(f"Updated Threshold:    {recalibrated.threshold:.4f}")
        typer.echo(
            f"Pre-Calibration ECE:  {pre_diag.expected_calibration_error:.4f} "
            f"(Brier: {pre_diag.brier_score:.4f})"
        )
        typer.echo(
            f"Post-Calibration ECE: {post_diag.expected_calibration_error:.4f} "
            f"(Brier: {post_diag.brier_score:.4f})"
        )
        typer.echo(f"Artifact Saved:       {output}")


@app.command("route-eval")
def route_eval_command(
    champion: Annotated[
        Path,
        typer.Option(
            "--champion",
            "-c",
            exists=True,
            readable=True,
            help="Path to production Champion model artifact directory or file.",
        ),
    ],
    challenger: Annotated[
        Path,
        typer.Option(
            "--challenger",
            "-k",
            exists=True,
            readable=True,
            help="Path to candidate Challenger model artifact directory or file.",
        ),
    ],
    data: Annotated[
        Path,
        typer.Option(
            "--data",
            "-d",
            exists=True,
            readable=True,
            help="Evaluation dataset file (CSV or JSONL audit event log).",
        ),
    ],
    max_discrepancy_rate: Annotated[
        float,
        typer.Option(
            "--max-discrepancy-rate",
            min=0.0,
            max=1.0,
            help="Maximum acceptable fraction of classification decision flips.",
        ),
    ] = 0.15,
    max_divergence: Annotated[
        float,
        typer.Option(
            "--max-divergence",
            min=0.0,
            max=1.0,
            help="Maximum acceptable mean absolute difference in predicted probabilities.",
        ),
    ] = 0.25,
    min_evaluations: Annotated[
        int,
        typer.Option(
            "--min-evaluations",
            min=1,
            help="Minimum evaluated samples before safeguard trip triggers.",
        ),
    ] = 10,
    fail_on_discrepancy: Annotated[
        bool,
        typer.Option(
            "--fail-on-discrepancy",
            help="Exit with non-zero exit code (1) if discrepancy safeguards trip.",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional JSON report output destination."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(help="Replace an existing report file."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output raw JSON instead of formatted text."),
    ] = False,
) -> None:
    """Evaluate decision discrepancies and probability divergence between
    Champion and Challenger models.
    """
    _guard_output(output, overwrite)

    try:
        champ_model = load_model(champion)
    except ModelArtifactError as exc:
        _abort(f"Failed to load Champion model: {exc}")

    try:
        chall_model = load_model(challenger)
    except ModelArtifactError as exc:
        _abort(f"Failed to load Challenger model: {exc}")

    try:
        if data.suffix.lower() == ".jsonl":
            records: list[dict[str, Any]] = []
            with data.open("r", encoding="utf-8") as f:
                for line in f:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    event = json.loads(line_str)
                    payload = event.get("payload", {})
                    feats = payload.get("features", event.get("features"))
                    if isinstance(feats, list):
                        records.extend(feats)
                    elif isinstance(feats, dict):
                        records.append(feats)
            if not records:
                _abort(f"No valid transaction features found in JSONL audit log '{data}'.")
            eval_frame = pd.DataFrame(records)
        else:
            eval_frame = pd.read_csv(data).drop(columns="Class", errors="ignore")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        _abort(f"Failed to load evaluation dataset: {exc}")

    canary_cfg = CanaryConfig(
        max_discrepancy_rate=max_discrepancy_rate,
        max_probability_divergence=max_divergence,
        min_evaluations=min_evaluations,
        auto_rollback=True,
    )

    try:
        report = evaluate_model_divergence(
            champion_model=champ_model,
            challenger_model=chall_model,
            data=eval_frame,
            canary_config=canary_cfg,
        )
    except (ValueError, TypeError, ModelArtifactError) as exc:
        _abort(f"Divergence evaluation failed: {exc}")

    report_dict = report.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if json_output:
        typer.echo(report_json)
    else:
        champ_ver = str(champ_model.metadata.get("dataset_fingerprint", "unknown"))[:12]
        chall_ver = str(chall_model.metadata.get("dataset_fingerprint", "unknown"))[:12]
        typer.echo("Canary Multi-Model Divergence Evaluation Report")
        typer.echo(f"Champion Version:            {champ_ver}")
        typer.echo(f"Challenger Version:          {chall_ver}")
        typer.echo(f"Evaluated Transactions:      {report.total_samples}")
        typer.echo(f"Decision Flips:              {report.discrepancies} ({report.flip_rate:.2%})")
        typer.echo(f"Mean Probability Divergence:  {report.mean_probability_divergence:.4f}")
        typer.echo(f"Max Probability Divergence:   {report.max_probability_divergence:.4f}")
        typer.echo(f"Champion Flagged Rate:       {report.champion_flagged_rate:.2%}")
        typer.echo(f"Challenger Flagged Rate:     {report.challenger_flagged_rate:.2%}")
        typer.echo(f"Canary Safeguard Status:     {report.canary_status.value.upper()}")
        typer.echo(f"Safeguard Tripped:           {report.safeguard_tripped}")
        typer.echo(f"Rollout Recommendation:      {report.recommendation}")
        if output is not None:
            typer.echo(f"Report Saved:                {output}")

    if fail_on_discrepancy and report.safeguard_tripped:
        raise typer.Exit(code=1)


@app.command("feature-join")
def feature_join_command(
    observations: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to observation frame CSV (e.g. transactions).",
        ),
    ],
    store: Annotated[
        Path,
        typer.Option(
            "--store",
            "-s",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to serialized FileFeatureStore JSON file.",
        ),
    ],
    views: Annotated[
        list[str] | None,
        typer.Option(
            "--view",
            "-v",
            help="Specific feature view(s) to join. Repeat for multiple views. Default joins all.",
        ),
    ] = None,
    timestamp_col: Annotated[
        str,
        typer.Option(
            "--timestamp-col",
            "-t",
            help="Observation timestamp column name for time-travel point-in-time join.",
        ),
    ] = "Time",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Destination CSV path for enriched observation frame.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow overwriting output file."),
    ] = False,
) -> None:
    """Execute point-in-time time-travel feature join with zero lookahead bias guarantee."""
    _guard_output(output, overwrite)

    try:
        obs_df = pd.read_csv(observations)
    except (OSError, ValueError, TypeError) as exc:
        _abort(f"Failed to read observations file '{observations}': {exc}")

    try:
        feature_store = FileFeatureStore.from_file(store)
    except (OSError, ValueError, TypeError, KeyError, FeatureStoreError) as exc:
        _abort(f"Failed to load feature store from '{store}': {exc}")

    try:
        enriched_df, summary = point_in_time_join(
            observations=obs_df,
            store=feature_store,
            view_names=views,
            timestamp_col=timestamp_col,
        )
    except (FeatureStoreError, ValueError, KeyError) as exc:
        _abort(f"Feature join failed: {exc}")

    if output is not None:
        _atomic_write_csv(enriched_df, output)

    views_str = ", ".join(summary.views_applied) or "None"
    features_str = ", ".join(summary.enriched_features) or "None"
    typer.echo("Point-in-Time Feature Join Completed:")
    typer.echo(f"  Total observations:    {summary.total_observations}")
    typer.echo(f"  Matched observations:  {summary.matched_observations}")
    typer.echo(f"  Defaulted:             {summary.defaulted_observations}")
    typer.echo(f"  Stale observations:    {summary.stale_observations}")
    typer.echo(f"  Match rate:            {summary.match_rate:.1%}")
    typer.echo(f"  Views applied:         {views_str}")
    typer.echo(f"  Enriched features:     {features_str}")
    if output is not None:
        typer.echo(f"  Saved to:              {output}")


@app.command("feature-check")
def feature_check_command(
    reference: Annotated[
        Path,
        typer.Option(
            "--reference",
            "-r",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to reference feature CSV (e.g. baseline or training dataset).",
        ),
    ],
    current: Annotated[
        Path,
        typer.Option(
            "--current",
            "-c",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Path to current serving or inference feature CSV.",
        ),
    ],
    features: Annotated[
        list[str] | None,
        typer.Option(
            "--feature",
            "-f",
            help="Specific feature name(s) to analyze. Repeat for multiple features.",
        ),
    ] = None,
    warning_psi: Annotated[
        float,
        typer.Option(
            "--warning-psi",
            min=0.01,
            max=1.0,
            help="PSI threshold above which status is WARNING.",
        ),
    ] = 0.1,
    drift_psi: Annotated[
        float,
        typer.Option(
            "--drift-psi",
            min=0.01,
            max=2.0,
            help="PSI threshold above which status is DRIFTED.",
        ),
    ] = 0.25,
    fail_on_skew: Annotated[
        bool,
        typer.Option(
            "--fail-on-skew/--no-fail-on-skew",
            help="Exit with code 1 if critical feature skew (DRIFTED) is detected.",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write JSON skew report.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print report in JSON format.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow overwriting output file."),
    ] = False,
) -> None:
    """Analyze training-serving distribution skew (PSI, KS, Wasserstein) across features."""
    _guard_output(output, overwrite)

    try:
        ref_df = pd.read_csv(reference)
    except (OSError, ValueError, TypeError) as exc:
        _abort(f"Failed to read reference dataset '{reference}': {exc}")

    try:
        curr_df = pd.read_csv(current)
    except (OSError, ValueError, TypeError) as exc:
        _abort(f"Failed to read current dataset '{current}': {exc}")

    try:
        analyzer = FeatureSkewAnalyzer(
            warning_threshold_psi=warning_psi,
            drift_threshold_psi=drift_psi,
        )
        report = analyzer.analyze_skew(ref_df, curr_df, feature_names=features)
    except (FeatureStoreError, ValueError) as exc:
        _abort(f"Feature skew analysis failed: {exc}")

    report_dict = report.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Training-Serving Feature Skew Report:")
        typer.echo(report.summary_table())
        if output is not None:
            typer.echo(f"Report written to: {output}")

    if fail_on_skew and report.overall_status == SkewStatus.DRIFTED:
        raise typer.Exit(code=1)


@app.command("pipeline-eval")
def pipeline_eval(
    model: Annotated[
        Path,
        typer.Option(
            "--model",
            "-m",
            help="Path to primary FraudModel artifact directory.",
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            resolve_path=True,
        ),
    ],
    input_data: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to input transactions CSV dataset.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ],
    rules: Annotated[
        Path | None,
        typer.Option(
            "--rules",
            "-r",
            help="Optional declarative rules file (JSON or YAML).",
        ),
    ] = None,
    feature_store: Annotated[
        Path | None,
        typer.Option(
            "--feature-store",
            "-fs",
            help="Optional FileFeatureStore JSON snapshot path.",
        ),
    ] = None,
    velocity_config: Annotated[
        Path | None,
        typer.Option(
            "--velocity-config",
            "-vc",
            help="Optional VelocityConfig JSON file path.",
        ),
    ] = None,
    max_records: Annotated[
        int | None,
        typer.Option(
            "--max-records",
            "-n",
            help="Maximum transactions to evaluate.",
            min=1,
        ),
    ] = None,
    fail_on_degraded: Annotated[
        bool,
        typer.Option(
            "--fail-on-degraded/--no-fail-on-degraded",
            help="Exit with code 1 if any transaction executed in degraded mode.",
        ),
    ] = False,
    enable_cache: Annotated[
        bool,
        typer.Option(
            "--enable-cache/--no-enable-cache",
            help="Enable deterministic in-memory node caching across pipeline stages.",
        ),
    ] = False,
    cache_size: Annotated[
        int,
        typer.Option(
            "--cache-size",
            help="Maximum LRU cache entries per pipeline stage.",
            min=1,
        ),
    ] = 1000,
    cache_ttl: Annotated[
        float,
        typer.Option(
            "--cache-ttl",
            help="TTL in seconds for cached stage outputs.",
            min=0.001,
        ),
    ] = 60.0,
    speculative: Annotated[
        bool,
        typer.Option(
            "--speculative/--no-speculative",
            help="Enable speculative asynchronous model inference execution.",
        ),
    ] = False,
    enable_circuit_breaker: Annotated[
        bool,
        typer.Option(
            "--enable-circuit-breaker/--no-circuit-breaker",
            help="Enable stage-level circuit breakers for fast-fail isolation.",
        ),
    ] = False,
    cb_failure_threshold: Annotated[
        int,
        typer.Option(
            "--cb-failure-threshold",
            help="Consecutive failure threshold before tripping stage circuit breaker.",
            min=1,
        ),
    ] = 5,
    cb_recovery_timeout: Annotated[
        float,
        typer.Option(
            "--cb-recovery-timeout",
            help="Recovery timeout in seconds before stage circuit attempts half-open probe.",
            min=0.001,
        ),
    ] = 30.0,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write JSON evaluation report.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print report in JSON format.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow overwriting output file."),
    ] = False,
) -> None:
    """Evaluate transactions batch through real-time Decision Graph pipeline."""
    _guard_output(output, overwrite)

    try:
        loaded_model = load_model(model)
    except (ModelArtifactError, OSError, ValueError) as exc:
        _abort(f"Failed to load model from '{model}': {exc}")

    loaded_rules: RuleSet | None = None
    if rules is not None:
        try:
            loaded_rules = RuleSet.load_file(rules)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            _abort(f"Failed to load rules from '{rules}': {exc}")

    loaded_fs: FileFeatureStore | None = None
    if feature_store is not None:
        try:
            loaded_fs = FileFeatureStore.from_file(feature_store)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            _abort(f"Failed to load feature store from '{feature_store}': {exc}")

    loaded_vc: VelocityConfig | None = None
    loaded_vb: VelocityWindowBuffer | None = None
    if velocity_config is not None:
        try:
            loaded_vc = VelocityConfig.load_file(velocity_config)
            loaded_vb = VelocityWindowBuffer(config=loaded_vc)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            _abort(f"Failed to load velocity config from '{velocity_config}': {exc}")

    try:
        df = pd.read_csv(input_data)
    except (OSError, ValueError, TypeError) as exc:
        _abort(f"Failed to read input dataset '{input_data}': {exc}")

    if max_records is not None:
        df = df.iloc[:max_records]

    pipeline_graph = create_default_fraud_pipeline(
        model=loaded_model,
        rules=loaded_rules,
        feature_store=loaded_fs,
        velocity_buffer=loaded_vb,
        velocity_config=loaded_vc,
        recalibrator=getattr(loaded_model, "recalibrator", None),
        enable_cache=enable_cache,
        cache_ttl_seconds=cache_ttl,
        cache_max_size=cache_size,
        speculative_inference=speculative,
        enable_circuit_breaker=enable_circuit_breaker,
        circuit_failure_threshold=cb_failure_threshold,
        circuit_recovery_timeout_seconds=cb_recovery_timeout,
    )
    executor = DecisionGraphExecutor(
        pipeline_graph,
        enable_cache=enable_cache,
        enable_speculative=speculative,
        enable_circuit_breaker=enable_circuit_breaker,
    )

    total = len(df)
    decisions_count: dict[str, int] = {"ALLOW": 0, "REVIEW": 0, "DENY": 0}
    fraud_count = 0
    degraded_count = 0
    degraded_node_counts: dict[str, int] = {}
    circuit_short_circuits_count = 0
    circuit_short_circuit_node_counts: dict[str, int] = {}
    latencies: list[float] = []
    stage_latencies: dict[str, list[float]] = {node_name: [] for node_name in pipeline_graph.nodes}
    total_cache_hits = 0
    total_cache_misses = 0
    speculative_executed_count = 0
    speculative_hit_count = 0

    records = cast(list[dict[str, Any]], df.to_dict(orient="records"))
    for rec in records:
        res = executor.execute_sync(rec)
        latencies.append(res.total_latency_ms)
        dec = res.decision
        decisions_count[dec] = decisions_count.get(dec, 0) + 1
        if res.is_fraud:
            fraud_count += 1
        if res.degraded:
            degraded_count += 1
            for node_name in res.degraded_nodes:
                degraded_node_counts[node_name] = degraded_node_counts.get(node_name, 0) + 1
        if res.circuit_short_circuits:
            circuit_short_circuits_count += len(res.circuit_short_circuits)
            for sc_node in res.circuit_short_circuits:
                circuit_short_circuit_node_counts[sc_node] = (
                    circuit_short_circuit_node_counts.get(sc_node, 0) + 1
                )
        for stage_name, s_res in res.stage_results.items():
            if stage_name in stage_latencies:
                stage_latencies[stage_name].append(s_res.latency_ms)
        total_cache_hits += res.cache_hits
        total_cache_misses += res.cache_misses
        if res.speculative_executed:
            speculative_executed_count += 1
        if res.speculative_hit:
            speculative_hit_count += 1

    mean_lat = statistics.fmean(latencies) if latencies else 0.0
    p50_lat = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95_lat = float(np.percentile(latencies, 95)) if latencies else 0.0
    p99_lat = float(np.percentile(latencies, 99)) if latencies else 0.0

    cache_lookups = total_cache_hits + total_cache_misses
    cache_hit_ratio = round(total_cache_hits / cache_lookups, 4) if cache_lookups > 0 else 0.0

    stage_stats: dict[str, dict[str, float]] = {}
    for stage_name, slist in stage_latencies.items():
        stage_stats[stage_name] = {
            "mean_ms": round(statistics.fmean(slist), 3) if slist else 0.0,
            "p95_ms": round(float(np.percentile(slist, 95)), 3) if slist else 0.0,
        }

    report_dict: dict[str, Any] = {
        "pipeline_name": pipeline_graph.name,
        "node_count": len(pipeline_graph.nodes),
        "total_evaluated": total,
        "decisions": decisions_count,
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_count / total, 4) if total > 0 else 0.0,
        "degraded_count": degraded_count,
        "degraded_rate": round(degraded_count / total, 4) if total > 0 else 0.0,
        "degraded_nodes": degraded_node_counts,
        "circuit_breaker": {
            "enabled": enable_circuit_breaker,
            "short_circuits_count": circuit_short_circuits_count,
            "short_circuit_nodes": circuit_short_circuit_node_counts,
            "summary": executor.circuits.summary() if enable_circuit_breaker else {},
        },
        "cache": {
            "enabled": enable_cache,
            "hits": total_cache_hits,
            "misses": total_cache_misses,
            "hit_ratio": cache_hit_ratio,
            "size": executor.cache.stats_dict()["total_size"] if enable_cache else 0,
            "max_size": cache_size if enable_cache else 0,
        },
        "speculative": {
            "enabled": speculative,
            "executed": speculative_executed_count,
            "hits": speculative_hit_count,
        },
        "latency_ms": {
            "mean": round(mean_lat, 3),
            "p50": round(p50_lat, 3),
            "p95": round(p95_lat, 3),
            "p99": round(p99_lat, 3),
        },
        "stage_latency_ms": stage_stats,
    }

    report_json = json.dumps(report_dict, indent=2)
    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Decision Graph Pipeline Evaluation Report:")
        typer.echo(f"  Pipeline: {pipeline_graph.name} ({len(pipeline_graph.nodes)} nodes)")
        typer.echo(f"  Evaluated: {total} transactions")
        dec_str = ", ".join(f"{k}={v}" for k, v in decisions_count.items())
        typer.echo(f"  Decisions: {dec_str}")
        fraud_pct = (fraud_count / total * 100.0) if total > 0 else 0.0
        typer.echo(f"  Fraud Count: {fraud_count} ({fraud_pct:.2f}%)")
        deg_pct = (degraded_count / total * 100.0) if total > 0 else 0.0
        typer.echo(f"  Degraded Executions: {degraded_count} ({deg_pct:.2f}%)")
        if enable_circuit_breaker:
            typer.echo(
                f"  Circuit Breaker: Short Circuits={circuit_short_circuits_count}, "
                f"Trips={executor.circuits.summary().get('total_trips', 0)}"
            )
        if enable_cache:
            cache_pct = cache_hit_ratio * 100.0
            typer.echo(
                f"  Cache: Hits={total_cache_hits}, Misses={total_cache_misses}, "
                f"Hit Ratio={cache_pct:.1f}%"
            )
        if speculative:
            typer.echo(
                f"  Speculative Inference: Executed={speculative_executed_count}, "
                f"Hits={speculative_hit_count}"
            )
        typer.echo(
            f"  Latency (ms): Mean={mean_lat:.2f}ms, P50={p50_lat:.2f}ms, "
            f"P95={p95_lat:.2f}ms, P99={p99_lat:.2f}ms"
        )
        typer.echo("  Stage Latencies (mean / p95):")
        for sname, sdata in stage_stats.items():
            typer.echo(f"    - {sname}: {sdata['mean_ms']:.2f}ms / {sdata['p95_ms']:.2f}ms")
        if output is not None:
            typer.echo(f"Report written to: {output}")

    if fail_on_degraded and degraded_count > 0:
        raise typer.Exit(code=1)


@app.command("pipeline-replay")
def pipeline_replay_command(
    audit_log: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="JSONL audit log file containing historical scoring events.",
        ),
    ],
    model: Annotated[
        Path,
        typer.Option(
            "--model",
            "-m",
            exists=True,
            readable=True,
            help="Model artifact directory or file to evaluate in the decision graph.",
        ),
    ],
    rules: Annotated[
        Path | None,
        typer.Option(
            "--rules",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional declarative JSON rules file for graph rules stage.",
        ),
    ] = None,
    rule_precedence: Annotated[
        str,
        typer.Option(
            "--rule-precedence",
            help="Precedence: 'rules_override_model' or 'model_overrides_rules'.",
        ),
    ] = "rules_override_model",
    data: Annotated[
        Path | None,
        typer.Option(
            "--data",
            "-d",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Optional CSV of transactions if features are not logged inline in the audit log.",
        ),
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option(
            "--threshold",
            "-t",
            min=0.0,
            max=1.0,
            help="Operational threshold override for binary decision.",
        ),
    ] = None,
    review_threshold: Annotated[
        float | None,
        typer.Option(
            "--review-threshold",
            min=0.0,
            max=1.0,
            help="Review boundary for tiered decision policy.",
        ),
    ] = None,
    deny_threshold: Annotated[
        float | None,
        typer.Option(
            "--deny-threshold",
            min=0.0,
            max=1.0,
            help="Deny boundary for tiered decision policy.",
        ),
    ] = None,
    tolerance: Annotated[
        float,
        typer.Option(
            "--tolerance",
            min=0.0,
            help="Maximum acceptable difference between logged and replayed probability.",
        ),
    ] = 1e-4,
    enable_cache: Annotated[
        bool,
        typer.Option(
            "--enable-cache/--no-cache",
            help="Enable stage execution memoization during replay.",
        ),
    ] = False,
    speculative: Annotated[
        bool,
        typer.Option(
            "--speculative/--no-speculative",
            help="Enable speculative asynchronous inference during replay.",
        ),
    ] = False,
    fail_on_divergence: Annotated[
        bool,
        typer.Option(
            "--fail-on-divergence",
            help="Exit with code 1 if status reaches DIVERGENT.",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write JSON replay report.",
        ),
    ] = None,
    audit_output: Annotated[
        Path | None,
        typer.Option(
            "--audit-log",
            "-a",
            help="Optional destination JSONL file to record pipeline replay audit event.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print report in JSON format.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            help="Allow overwriting output file.",
        ),
    ] = False,
) -> None:
    """Replay historical audit events through a candidate decision graph pipeline."""
    _guard_output(output, overwrite)

    try:
        from fraud_detection.rules import RulePrecedence, RuleSet

        resolved_prec = RulePrecedence(rule_precedence.strip().lower())
    except ValueError:
        _abort(
            f"Invalid --rule-precedence '{rule_precedence}'. "
            "Must be 'rules_override_model' or 'model_overrides_rules'."
        )

    try:
        loaded_model = load_model(model)
    except (ModelArtifactError, OSError, ValueError) as exc:
        _abort(f"Failed to load model from '{model}': {exc}")

    loaded_rules: RuleSet | None = None
    if rules is not None:
        try:
            loaded_rules = RuleSet.load_file(rules)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            _abort(f"Failed to load rules from '{rules}': {exc}")

    graph = create_default_fraud_pipeline(
        model=loaded_model,
        rules=loaded_rules,
        rule_precedence=resolved_prec,
        threshold=threshold,
        review_threshold=review_threshold,
        deny_threshold=deny_threshold,
        enable_cache=enable_cache,
        speculative_inference=speculative,
    )
    executor = DecisionGraphExecutor(
        graph,
        enable_cache=enable_cache,
        enable_speculative=speculative,
    )

    try:
        report = replay_audit_log_through_pipeline(
            audit_log_path=audit_log,
            pipeline=executor,
            data_path=data,
            tolerance=tolerance,
        )
    except (OSError, ValueError, TypeError, FileNotFoundError) as exc:
        _abort(str(exc))

    if audit_output is not None:
        sink = JsonlAuditSink(audit_output)
        try:
            audit_ev = build_pipeline_replay_audit_event(
                pipeline_name=graph.name,
                audit_source=str(audit_log),
                replayed_events=report.replayed_events,
                total_transactions=report.total_transactions,
                score_discrepancies=report.score_discrepancies,
                decision_flips=report.decision_flips,
                flip_rate=report.flip_rate,
                status=report.status,
                transition_matrix=report.transition_matrix.to_dict(),
                mean_latency_ms=report.mean_latency_ms,
                p95_latency_ms=report.p95_latency_ms,
                metadata={"tolerance": tolerance},
            )
            sink.emit(audit_ev)
        finally:
            sink.close()

    report_dict = report.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        matrix = report.transition_matrix
        typer.echo("Decision Graph Pipeline Replay Report:")
        typer.echo(f"  Status: {report.status}")
        typer.echo(f"  Scoring Events: {report.replayed_events}/{report.scoring_events}")
        typer.echo(f"  Transactions Replayed: {report.total_transactions}")
        typer.echo(
            f"  Score Discrepancies: {report.score_discrepancies} (tolerance={report.tolerance})"
        )
        typer.echo(f"  Decision Flips: {report.decision_flips} ({report.flip_rate:.2%})")
        typer.echo(
            f"  Probability Diff: Max={report.max_absolute_difference:.6f}, "
            f"Mean={report.mean_absolute_difference:.6f}"
        )
        typer.echo(
            f"  Latency: Mean={report.mean_latency_ms:.2f}ms, P95={report.p95_latency_ms:.2f}ms"
        )
        typer.echo(f"  Degraded Executions: {report.degraded_executions}")
        typer.echo("  Transition Matrix (Logged -> Replayed):")
        typer.echo(
            f"    ALLOW     -> ALLOW: {matrix.allow_to_allow:<5} "
            f"CHALLENGE: {matrix.allow_to_challenge:<5} DENY: {matrix.allow_to_deny:<5}"
        )
        typer.echo(
            f"    CHALLENGE -> ALLOW: {matrix.challenge_to_allow:<5} "
            f"CHALLENGE: {matrix.challenge_to_challenge:<5} DENY: {matrix.challenge_to_deny:<5}"
        )
        typer.echo(
            f"    DENY      -> ALLOW: {matrix.deny_to_allow:<5} "
            f"CHALLENGE: {matrix.deny_to_challenge:<5} DENY: {matrix.deny_to_deny:<5}"
        )
        if output is not None:
            typer.echo(f"Report written to: {output}")

    if fail_on_divergence and report.status == "DIVERGENT":
        raise typer.Exit(code=1)


@app.command("pipeline-counterfactual")
def pipeline_counterfactual_command(
    audit_log: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="JSONL audit log file containing historical scored probabilities.",
        ),
    ],
    candidate_review: Annotated[
        float,
        typer.Option(
            "--candidate-review",
            "-r",
            min=0.0,
            max=1.0,
            help="Candidate review threshold for CHALLENGE decision.",
        ),
    ],
    candidate_deny: Annotated[
        float,
        typer.Option(
            "--candidate-deny",
            "-d",
            min=0.0,
            max=1.0,
            help="Candidate deny threshold for DENY decision.",
        ),
    ],
    baseline_review: Annotated[
        float | None,
        typer.Option(
            "--baseline-review",
            min=0.0,
            max=1.0,
            help="Optional baseline review threshold override.",
        ),
    ] = None,
    baseline_deny: Annotated[
        float | None,
        typer.Option(
            "--baseline-deny",
            min=0.0,
            max=1.0,
            help="Optional baseline deny threshold override.",
        ),
    ] = None,
    manual_review_cost: Annotated[
        float,
        typer.Option(
            "--manual-review-cost",
            min=0.0,
            help="Operational friction cost per challenged transaction.",
        ),
    ] = 5.0,
    false_deny_cost: Annotated[
        float,
        typer.Option(
            "--false-deny-cost",
            min=0.0,
            help="Friction/support loss cost per legitimate transaction denied.",
        ),
    ] = 50.0,
    missed_fraud_cost: Annotated[
        float,
        typer.Option(
            "--missed-fraud-cost",
            min=0.0,
            help="Loss cost per undetected fraud transaction allowed.",
        ),
    ] = 200.0,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional JSON report output destination.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print report in JSON format.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            help="Allow overwriting output file.",
        ),
    ] = False,
) -> None:
    """Evaluate counterfactual policy shifts, decision turnover, and workload/cost impact."""
    _guard_output(output, overwrite)

    if candidate_review > candidate_deny:
        _abort("--candidate-review cannot exceed --candidate-deny.")
    if (baseline_review is None) ^ (baseline_deny is None):
        _abort("Both --baseline-review and --baseline-deny must be provided or omitted.")
    if (
        baseline_review is not None
        and baseline_deny is not None
        and baseline_review > baseline_deny
    ):
        _abort("--baseline-review cannot exceed --baseline-deny.")

    probs_list: list[float] = []
    logged_decisions: list[str] = []
    inferred_baseline_review: float | None = None
    inferred_baseline_deny: float | None = None

    try:
        with audit_log.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    event = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict) or event.get("event_type") != "scoring":
                    continue
                payload = event.get("payload")
                if not isinstance(payload, dict):
                    continue

                if inferred_baseline_review is None and baseline_review is None:
                    r_th = payload.get("review_threshold")
                    d_th = payload.get("deny_threshold")
                    if r_th is not None and d_th is not None:
                        try:
                            rf = float(r_th)
                            df = float(d_th)
                            if 0.0 <= rf <= df <= 1.0:
                                inferred_baseline_review = rf
                                inferred_baseline_deny = df
                        except (TypeError, ValueError):
                            pass

                predictions = payload.get("predictions")
                if not isinstance(predictions, list):
                    continue
                for pred in predictions:
                    if not isinstance(pred, dict):
                        continue
                    raw_prob = pred.get("fraud_probability")
                    if raw_prob is None or isinstance(raw_prob, bool):
                        continue
                    try:
                        p_val = float(raw_prob)
                        if 0.0 <= p_val <= 1.0:
                            probs_list.append(p_val)
                            dec = pred.get("decision")
                            if dec is not None:
                                logged_decisions.append(str(dec))
                            else:
                                is_f = bool(pred.get("is_fraud", False))
                                logged_decisions.append("DENY" if is_f else "ALLOW")
                    except (TypeError, ValueError):
                        continue
    except OSError as exc:
        _abort(f"Failed to read audit log '{audit_log}': {exc}")

    if not probs_list:
        _abort(f"No valid scoring transactions found in audit log '{audit_log}'.")

    candidate_th = TieredThresholds(candidate_review, candidate_deny)
    baseline_th: TieredThresholds | None = None
    if baseline_review is not None and baseline_deny is not None:
        baseline_th = TieredThresholds(baseline_review, baseline_deny)
    elif inferred_baseline_review is not None and inferred_baseline_deny is not None:
        baseline_th = TieredThresholds(inferred_baseline_review, inferred_baseline_deny)

    try:
        base_decs = logged_decisions if len(logged_decisions) == len(probs_list) else None
        cf_eval = optimize_counterfactual_pipeline(
            probabilities=probs_list,
            candidate_thresholds=candidate_th,
            baseline_thresholds=baseline_th,
            baseline_decisions=base_decs,
            manual_review_cost=manual_review_cost,
            false_deny_cost=false_deny_cost,
            missed_fraud_cost=missed_fraud_cost,
        )
    except (ValueError, TypeError) as exc:
        _abort(str(exc))

    report_dict = cf_eval.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        matrix = cf_eval.transition_matrix
        typer.echo(f"Pipeline Counterfactual Evaluation: {cf_eval.rows} records evaluated")
        typer.echo(
            f"Baseline: review={cf_eval.baseline_thresholds.review_threshold:.4f}, "
            f"deny={cf_eval.baseline_thresholds.deny_threshold:.4f}"
        )
        typer.echo(
            f"Candidate: review={cf_eval.candidate_thresholds.review_threshold:.4f}, "
            f"deny={cf_eval.candidate_thresholds.deny_threshold:.4f}"
        )
        typer.echo(
            f"Turnover: {matrix.turnover_count} / {matrix.total_records} "
            f"({matrix.turnover_rate:.1%})"
        )
        typer.echo(
            f"Review Workload Delta: {cf_eval.review_count_delta:+d} "
            f"({cf_eval.review_rate_delta:+.1%})"
        )
        typer.echo(
            f"Deny Volume Delta: {cf_eval.deny_count_delta:+d} ({cf_eval.deny_rate_delta:+.1%})"
        )
        typer.echo("Transition Matrix (Baseline -> Candidate):")
        typer.echo(
            f"  ALLOW     -> ALLOW: {matrix.allow_to_allow:<5} "
            f"CHALLENGE: {matrix.allow_to_challenge:<5} DENY: {matrix.allow_to_deny:<5}"
        )
        typer.echo(
            f"  CHALLENGE -> ALLOW: {matrix.challenge_to_allow:<5} "
            f"CHALLENGE: {matrix.challenge_to_challenge:<5} DENY: {matrix.challenge_to_deny:<5}"
        )
        typer.echo(
            f"  DENY      -> ALLOW: {matrix.deny_to_allow:<5} "
            f"CHALLENGE: {matrix.deny_to_challenge:<5} DENY: {matrix.deny_to_deny:<5}"
        )
        if output is not None:
            typer.echo(f"Report written to: {output}")


@app.command("pipeline-chaos")
def pipeline_chaos_command(
    input_data: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            help="Path to input transactions CSV dataset.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ],
    fault_spec_path: Annotated[
        Path,
        typer.Option(
            "--faults",
            "-f",
            help="JSON file containing list of StageFaultSpec definitions.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ],
    model: Annotated[
        Path | None,
        typer.Option(
            "--model",
            "-m",
            help="Optional path to FraudModel artifact. If omitted, default model is loaded.",
        ),
    ] = None,
    rules: Annotated[
        Path | None,
        typer.Option(
            "--rules",
            "-r",
            help="Optional declarative rules file (JSON or YAML).",
        ),
    ] = None,
    sla_budget_ms: Annotated[
        float,
        typer.Option(
            "--sla-budget-ms",
            help="Latency SLA budget in milliseconds per transaction.",
            min=0.001,
        ),
    ] = 100.0,
    enable_circuit_breaker: Annotated[
        bool,
        typer.Option(
            "--enable-circuit-breaker/--no-circuit-breaker",
            help="Enable stage circuit breakers for fast-fail isolation during chaos.",
        ),
    ] = True,
    cb_failure_threshold: Annotated[
        int,
        typer.Option(
            "--cb-failure-threshold",
            help="Consecutive failure threshold before tripping stage circuit breaker.",
            min=1,
        ),
    ] = 5,
    cb_recovery_timeout: Annotated[
        float,
        typer.Option(
            "--cb-recovery-timeout",
            help="Recovery timeout in seconds before stage circuit probes half-open.",
            min=0.001,
        ),
    ] = 30.0,
    max_records: Annotated[
        int | None,
        typer.Option(
            "--max-records",
            "-n",
            help="Maximum transactions to evaluate.",
            min=1,
        ),
    ] = None,
    fail_on_sla_breach: Annotated[
        bool,
        typer.Option(
            "--fail-on-sla-breach/--no-fail-on-sla-breach",
            help="Exit with code 1 if any transaction breached the SLA budget.",
        ),
    ] = False,
    fail_on_unrecovered: Annotated[
        bool,
        typer.Option(
            "--fail-on-unrecovered/--no-fail-on-unrecovered",
            help="Exit with code 1 if any circuit breaker remained unrecovered.",
        ),
    ] = False,
    audit_log: Annotated[
        Path | None,
        typer.Option(
            "--audit-log",
            help="Optional path to append structured chaos audit event.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write JSON chaos report.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print report in JSON format.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite/--no-overwrite", help="Allow overwriting output file."),
    ] = False,
) -> None:
    """Simulate stage-level chaos faults and evaluate circuit breaking resilience and SLAs."""
    _guard_output(output, overwrite)

    loaded_model: FraudModel
    if model is not None:
        try:
            loaded_model = load_model(model)
        except (ModelArtifactError, OSError, ValueError) as exc:
            _abort(f"Failed to load model from '{model}': {exc}")
    else:
        from fraud_detection.data import generate_synthetic_data, validate_frame
        from fraud_detection.model import train_model

        syn_df = generate_synthetic_data(rows=500, fraud_rate=0.05)
        syn_dataset = validate_frame(syn_df)
        loaded_model = train_model(syn_dataset)

    loaded_rules: RuleSet | None = None
    if rules is not None:
        try:
            loaded_rules = RuleSet.load_file(rules)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            _abort(f"Failed to load rules from '{rules}': {exc}")

    try:
        raw_fault_specs = json.loads(fault_spec_path.read_text(encoding="utf-8"))
        if not isinstance(raw_fault_specs, list):
            _abort("Fault specifications file must contain a JSON list of objects.")
        converted_specs: list[StageFaultSpec] = [
            StageFaultSpec(
                node_name=str(f["node_name"]),
                fault_type=StageFaultType(f["fault_type"]),
                start_index=int(f.get("start_index", 0)),
                end_index=int(f["end_index"]) if f.get("end_index") is not None else None,
                latency_ms=float(f.get("latency_ms", 0.0)),
                error_message=str(f.get("error_message", "Injected stage chaos fault")),
            )
            for f in raw_fault_specs
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _abort(f"Failed to read/parse fault specifications from '{fault_spec_path}': {exc}")

    try:
        df = pd.read_csv(input_data)
    except (OSError, ValueError, TypeError) as exc:
        _abort(f"Failed to read input dataset '{input_data}': {exc}")

    if max_records is not None:
        df = df.iloc[:max_records]

    pipeline_graph = create_default_fraud_pipeline(
        model=loaded_model,
        rules=loaded_rules,
        recalibrator=getattr(loaded_model, "recalibrator", None),
        enable_circuit_breaker=enable_circuit_breaker,
        circuit_failure_threshold=cb_failure_threshold,
        circuit_recovery_timeout_seconds=cb_recovery_timeout,
    )

    records = cast(list[dict[str, Any]], df.to_dict(orient="records"))

    try:
        report = simulate_pipeline_chaos(
            records=records,
            pipeline=pipeline_graph,
            fault_specs=converted_specs,
            sla_budget_ms=sla_budget_ms,
            enable_circuit_breaker=enable_circuit_breaker,
            circuit_failure_threshold=cb_failure_threshold,
            circuit_recovery_timeout_seconds=cb_recovery_timeout,
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        _abort(f"Chaos simulation failed: {exc}")

    if audit_log is not None:
        sink = JsonlAuditSink(audit_log)
        audit_ev = build_pipeline_chaos_audit_event(
            chaos_report=report,
            model_version=str(loaded_model.metadata.get("dataset_fingerprint", ""))[:12],
            dataset_fingerprint=str(loaded_model.metadata.get("dataset_fingerprint", "")),
        )
        sink.emit(audit_ev)
        sink.close()

    report_dict = report.to_dict()
    report_json = json.dumps(report_dict, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Pipeline Chaos Resilience Report:")
        typer.echo(f"  Status: {report.status}")
        typer.echo(f"  Transactions: {report.total_transactions}")
        typer.echo(f"  Circuit Breaker Enabled: {report.circuit_breaker_enabled}")
        typer.echo(f"  SLA Budget: {report.sla_budget_ms:.2f}ms (Breaches: {report.sla_breaches})")
        typer.echo(
            f"  Circuit Trips: {report.circuit_trips}, "
            f"Short-Circuited: {report.short_circuited_calls}"
        )
        typer.echo(
            f"  Degraded: {report.degraded_transactions}, "
            f"Unhandled Errors: {report.unhandled_errors}"
        )
        typer.echo(
            f"  Latency (ms): P50={report.latencies_p50_ms:.2f}ms, "
            f"P95={report.latencies_p95_ms:.2f}ms, Max={report.latencies_max_ms:.2f}ms"
        )
        typer.echo(f"  Recovered: {report.recovered}")
        typer.echo("  Stage Metrics:")
        for node_name, sm in report.stage_metrics.items():
            typer.echo(
                f"    - {node_name} [{sm.fault_type}]: Injected={sm.injected_count}, "
                f"Handled={sm.handled_count}, Tripped={sm.tripped_circuit}"
            )
        if output is not None:
            typer.echo(f"Report written to: {output}")

    if fail_on_sla_breach and report.sla_breaches > 0:
        raise typer.Exit(code=1)

    if fail_on_unrecovered and not report.recovered:
        raise typer.Exit(code=1)


@app.command("ingest-labels")
def ingest_labels_cmd(
    labels_path: Annotated[
        Path,
        typer.Option(
            "--labels-path",
            "-l",
            help="Path to CSV or JSONL ground-truth labels file.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write JSON ingestion report.",
            dir_okay=False,
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit report directly to stdout as formatted JSON."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite report file if destination already exists."),
    ] = False,
) -> None:
    """Ingest delayed ground-truth feedback labels from CSV or JSONL into an operational store."""
    _guard_output(output, overwrite)

    store = LabelIngestionStore()
    suffix = labels_path.suffix.lower()
    try:
        if suffix == ".csv":
            count = store.ingest_from_csv(labels_path)
        elif suffix in {".jsonl", ".json"}:
            count = store.ingest_from_jsonl(labels_path)
        else:
            _abort(f"Unsupported labels file extension '{suffix}'. Expected .csv or .jsonl.")
    except (FeedbackError, ValueError) as exc:
        _abort(f"Label ingestion failed: {exc}")

    report = {
        "labels_path": str(labels_path),
        "ingested_count": count,
        "total_stored": len(store),
        "status": "success",
    }
    report_json = json.dumps(report, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo(f"Successfully ingested {count} delayed label(s) from {labels_path}.")
        typer.echo(f"Total unique records in store: {len(store)}")
        if output is not None:
            typer.echo(f"Report written to: {output}")


@app.command("feedback-surveillance")
def feedback_surveillance_cmd(
    audit_log: Annotated[
        Path,
        typer.Option(
            "--audit-log",
            "-a",
            help="Path to JSONL audit log containing historical scoring events.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    labels_path: Annotated[
        Path,
        typer.Option(
            "--labels-path",
            "-l",
            help="Path to CSV or JSONL ground-truth labels file.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    min_precision: Annotated[
        float | None,
        typer.Option("--min-precision", help="Minimum required realized precision threshold."),
    ] = None,
    min_auprc: Annotated[
        float | None,
        typer.Option("--min-auprc", help="Minimum required realized AUPRC threshold."),
    ] = None,
    max_fpr: Annotated[
        float | None,
        typer.Option("--max-fpr", help="Maximum allowable false positive rate threshold."),
    ] = None,
    max_missed_rate: Annotated[
        float | None,
        typer.Option("--max-missed-rate", help="Maximum allowable missed fraud rate threshold."),
    ] = None,
    min_transactions: Annotated[
        int,
        typer.Option("--min-transactions", help="Minimum matured transactions to evaluate."),
    ] = 10,
    target_maturity_level: Annotated[
        float,
        typer.Option("--target-maturity-level", help="Cohort maturity threshold for evaluation."),
    ] = 0.90,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write JSON surveillance report.",
            dir_okay=False,
        ),
    ] = None,
    gate: Annotated[
        bool,
        typer.Option(
            "--gate", help="Exit with code 1 if any retraining policy threshold is breached."
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit report directly to stdout as formatted JSON."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite report file if destination already exists."),
    ] = False,
) -> None:
    """Surveil realized performance on mature cohorts and evaluate automated retraining triggers."""
    _guard_output(output, overwrite)

    store = LabelIngestionStore()
    suffix = labels_path.suffix.lower()
    try:
        if suffix == ".csv":
            store.ingest_from_csv(labels_path)
        elif suffix in {".jsonl", ".json"}:
            store.ingest_from_jsonl(labels_path)
        else:
            _abort(f"Unsupported labels file extension '{suffix}'. Expected .csv or .jsonl.")
    except (FeedbackError, ValueError) as exc:
        _abort(f"Label loading failed: {exc}")

    try:
        matched = match_labels_with_audit_log(audit_log, store)
        cohorts = partition_into_cohorts(matched)
        curve = LabelMaturationCurve.fit_from_records(matched)
        now = time.time()
        matured_cohorts = curve.filter_mature_cohorts(
            cohorts, now, min_maturation_fraction=target_maturity_level
        )
        matured_records = [r for c in matured_cohorts for r in c.records]

        policy = RetrainingTriggerPolicy(
            min_precision=min_precision,
            min_auprc=min_auprc,
            max_fpr=max_fpr,
            max_missed_fraud_rate=max_missed_rate,
            min_matured_transactions=min_transactions,
        )
        analyzer = FeedbackSurveillanceAnalyzer(maturation_curve=curve, default_policy=policy)
        report, trigger = analyzer.evaluate_cohort(matured_records, policy=policy)
    except (FeedbackError, ValueError) as exc:
        _abort(f"Feedback surveillance failed: {exc}")

    out_data = {
        "audit_log": str(audit_log),
        "labels_path": str(labels_path),
        "total_matched": len(matched),
        "total_cohorts": len(cohorts),
        "matured_cohort_count": len(matured_cohorts),
        "total_matured_transactions": len(matured_records),
        "realized_metrics": report.to_dict(),
        "trigger_event": trigger.to_dict() if trigger is not None else None,
        "policy_breached": trigger is not None,
    }
    report_json = json.dumps(out_data, indent=2)

    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo(
            f"Feedback surveillance evaluated on {len(matured_records)} mature transaction(s):"
        )
        typer.echo(f"  Realized Precision: {report.realized_precision:.4f}")
        typer.echo(f"  Realized Recall:    {report.realized_recall:.4f}")
        typer.echo(f"  Realized AUPRC:     {report.realized_auprc:.4f}")
        typer.echo(f"  Realized FPR:       {report.realized_fpr:.4f}")
        typer.echo(f"  Net Savings:        ${report.net_financial_savings:.2f}")
        if trigger is not None:
            typer.echo(f"  [RETRAINING TRIGGERED]: {trigger.reason}")
        else:
            typer.echo("  [POLICY OK]: All thresholds satisfied.")
        if output is not None:
            typer.echo(f"Report written to: {output}")

    if gate and trigger is not None:
        raise typer.Exit(code=1)


@app.command("auto-retrain")
def auto_retrain(
    audit_log_path: Annotated[
        Path,
        typer.Option(
            "--audit-log-path",
            help="Path to JSONL scoring audit log file.",
            dir_okay=False,
            file_okay=True,
            exists=True,
            readable=True,
        ),
    ],
    labels_path: Annotated[
        Path,
        typer.Option(
            "--labels-path",
            "--labels-file",
            help="Path to ground truth labels file (.jsonl or .csv).",
            dir_okay=False,
            file_okay=True,
            exists=True,
            readable=True,
        ),
    ],
    champion_model_path: Annotated[
        Path,
        typer.Option(
            "--champion-model-path",
            help="Directory path to active champion model artifact.",
            dir_okay=True,
            file_okay=False,
            exists=True,
        ),
    ],
    output_dir: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            "-o",
            help="Directory path where candidate artifact bundle will be exported.",
            dir_okay=True,
            file_okay=False,
        ),
    ],
    estimator: Annotated[
        str,
        typer.Option(
            "--estimator",
            help="Estimator to train (logistic_regression, random_forest, lightgbm).",
        ),
    ] = "logistic_regression",
    hyperparameters_file: Annotated[
        Path | None,
        typer.Option(
            "--hyperparameters-file",
            help="Optional JSON file path containing model hyperparameters.",
            dir_okay=False,
            file_okay=True,
            readable=True,
        ),
    ] = None,
    hyperparameters_json: Annotated[
        str | None,
        typer.Option(
            "--hyperparameters-json",
            help="Optional JSON string containing model hyperparameters.",
        ),
    ] = None,
    signing_key_path: Annotated[
        Path | None,
        typer.Option(
            "--signing-key-path",
            "--signing-key",
            help="Optional path to Ed25519 private key PEM file for candidate signing.",
            dir_okay=False,
            file_okay=True,
            readable=True,
        ),
    ] = None,
    holdout_gap_seconds: Annotated[
        float,
        typer.Option(
            "--holdout-gap-seconds",
            help="Temporal purge gap in seconds between train and holdout splits.",
        ),
    ] = 0.0,
    promote: Annotated[
        str,
        typer.Option("--promote", help="Promotion target: 'canary', 'full', or 'none'."),
    ] = "none",
    canary_percentage: Annotated[
        float,
        typer.Option(
            "--canary-percentage", help="Traffic percentage for canary promotion (0.0 to 100.0)."
        ),
    ] = 10.0,
    slice_column: Annotated[
        str | None,
        typer.Option(
            "--slice-column", help="Optional feature column name for slice disparity evaluation."
        ),
    ] = None,
    api_url: Annotated[
        str | None,
        typer.Option(
            "--api-url", help="Optional base URL of running fraud detection service for promotion."
        ),
    ] = None,
    min_pr_auc_delta: Annotated[
        float,
        typer.Option(
            "--min-pr-auc-delta",
            help="Minimum required PR-AUC difference (candidate - champion).",
        ),
    ] = -0.02,
    min_recall_delta: Annotated[
        float,
        typer.Option(
            "--min-recall-delta",
            help="Minimum required Recall difference (candidate - champion).",
        ),
    ] = -0.03,
    max_ece_increase: Annotated[
        float,
        typer.Option(
            "--max-ece-increase", help="Maximum allowable increase in Expected Calibration Error."
        ),
    ] = 0.03,
    max_slice_disparity: Annotated[
        float,
        typer.Option(
            "--max-slice-disparity",
            help="Maximum allowable slice disparity between candidate and champion.",
        ),
    ] = 0.25,
    max_net_cost_increase_pct: Annotated[
        float,
        typer.Option(
            "--max-net-cost-increase-pct",
            help="Maximum allowable percentage increase in net expected cost.",
        ),
    ] = 0.05,
    false_positive_cost: Annotated[
        float,
        typer.Option(
            "--false-positive-cost", help="Cost of a false positive in financial evaluation."
        ),
    ] = 1.0,
    false_negative_cost: Annotated[
        float,
        typer.Option(
            "--false-negative-cost", help="Cost of a false negative in financial evaluation."
        ),
    ] = 10.0,
    report_output: Annotated[
        Path | None,
        typer.Option(
            "--report-output", help="Optional path to write JSON retraining report.", dir_okay=False
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit report directly to stdout as formatted JSON."),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite report file if destination already exists."),
    ] = False,
) -> None:
    """Automate closed-loop candidate retraining, safety verification gating, and safe promotion."""
    _guard_output(report_output, overwrite)

    promote_norm = promote.strip().lower()
    if promote_norm not in {"canary", "full", "none"}:
        _abort(f"Invalid --promote option '{promote}'. Must be one of: 'canary', 'full', 'none'.")

    if canary_percentage < 0.0 or canary_percentage > 100.0:
        _abort(f"Invalid --canary-percentage '{canary_percentage}'. Must be between 0.0 and 100.0.")

    # Parse hyperparameters
    hparams: dict[str, Any] = {}
    if hyperparameters_file is not None:
        try:
            hparams = json.loads(hyperparameters_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to read hyperparameters file: {exc}")
    elif hyperparameters_json is not None:
        try:
            hparams = json.loads(hyperparameters_json)
        except (ValueError, json.JSONDecodeError) as exc:
            _abort(f"Failed to parse hyperparameters JSON: {exc}")

    # Load labels
    store = LabelIngestionStore()
    suffix = labels_path.suffix.lower()
    try:
        if suffix == ".csv":
            store.ingest_from_csv(labels_path)
        elif suffix in {".jsonl", ".json"}:
            store.ingest_from_jsonl(labels_path)
        else:
            _abort(f"Unsupported labels file extension '{suffix}'. Expected .csv or .jsonl.")
    except (FeedbackError, ValueError, OSError) as exc:
        _abort(f"Label loading failed: {exc}")

    # Load champion model
    try:
        champion_model = load_model(champion_model_path)
    except (ModelArtifactError, OSError, ValueError) as exc:
        _abort(f"Failed to load champion model from {champion_model_path}: {exc}")

    # Materialize dataset
    cfg = RetrainingConfig(
        estimator=estimator,
        hyperparameters=hparams,
        holdout_gap_seconds=holdout_gap_seconds,
    )
    try:
        builder = RetrainingDatasetBuilder(cfg)
        dataset = builder.build_from_audit_and_labels(audit_log_path, store)
    except (RetrainingError, ValueError, OSError) as exc:
        typer.echo(f"Retraining dataset materialization failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # Train challenger candidate
    try:
        trainer = ChallengerTrainer(cfg)
        cand_res = trainer.train(dataset)
    except (RetrainingError, ValueError, RuntimeError) as exc:
        typer.echo(f"Challenger model training failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # Evaluate safety gating
    thresholds = SafetyGatingThresholds(
        min_pr_auc_delta=min_pr_auc_delta,
        min_recall_delta=min_recall_delta,
        max_ece_increase=max_ece_increase,
        max_slice_disparity=max_slice_disparity,
        max_net_cost_increase_pct=max_net_cost_increase_pct,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
    )
    verifier = ChallengerSafetyVerifier(thresholds)
    try:
        verif_report = verifier.verify_candidate(
            cand_res.model,
            champion_model,
            dataset,
            slice_column=slice_column,
        )
    except (RetrainingError, ValueError, TypeError, KeyError) as exc:
        typer.echo(f"Candidate verification error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # Export candidate artifact bundle and attestation
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        attestation_path = export_certified_candidate(
            cand_res,
            output_dir,
            verification_report=verif_report,
            signing_key_path=signing_key_path,
        )
        attestation_data = json.loads(attestation_path.read_text(encoding="utf-8"))
        attestation_digest = attestation_data.get("attestation_digest")
    except (RetrainingError, OSError, ValueError, TypeError) as exc:
        typer.echo(f"Failed to export candidate artifact: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    # Promotion handling
    promoted = False
    promotion_message: str | None = None
    if verif_report.status == VerificationStatus.PASSED and promote_norm != "none":
        if api_url:
            base = api_url.rstrip("/")
            if not base.startswith(("http://", "https://")):
                _abort(f"Invalid api-url '{api_url}'. Must begin with http:// or https://")
            endpoint = f"{base}/v1/models/promote"
            promote_payload = {
                "candidate_path": str(output_dir.resolve()),
                "promotion_type": promote_norm,
                "canary_percentage": canary_percentage if promote_norm == "canary" else 100.0,
                "require_attestation": False,
            }
            try:
                req = urllib.request.Request(  # noqa: S310
                    endpoint,
                    data=json.dumps(promote_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:  # noqa: S310
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    promoted = True
                    promotion_message = resp_data.get("message", "Candidate successfully promoted.")
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                OSError,
                TimeoutError,
                json.JSONDecodeError,
            ) as exc:
                typer.echo(f"API promotion call failed to {endpoint}: {exc}", err=True)
                raise typer.Exit(code=1) from exc
        else:
            promoted = True
            promotion_message = (
                f"Candidate certified for {promote_norm} promotion (no API URL specified)."
            )

    report_dict: dict[str, Any] = {
        "status": "completed",
        "verification_status": verif_report.status.value,
        "verification_report": verif_report.to_dict(),
        "training_metrics": cand_res.test_metrics,
        "model_version": cand_res.model_version,
        "artifact_path": str(output_dir.resolve()),
        "attestation_digest": attestation_digest,
        "promoted": promoted,
        "promotion_type": promote_norm,
        "promotion_message": promotion_message,
    }
    report_json = json.dumps(report_dict, indent=2)

    if report_output is not None:
        _atomic_write_text(report_json + "\n", report_output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Candidate Retraining Complete:")
        typer.echo(f"  Status:                 {verif_report.status.value.upper()}")
        typer.echo(f"  Artifact Export:        {output_dir.resolve()}")
        typer.echo(f"  Attestation Digest:     {attestation_digest}")
        typer.echo(f"  Summary:                {verif_report.summary}")
        for comp in verif_report.comparisons:
            tag = "[PASS]" if comp.passed else "[FAIL]"
            typer.echo(
                f"  {tag} {comp.metric_name}: Cand={comp.challenger_value:.4f} "
                f"Champ={comp.champion_value:.4f} "
                f"(delta={comp.delta:+.4f}, thresh={comp.threshold})"
            )
        if verif_report.slice_disparities:
            for sname, sval in verif_report.slice_disparities.items():
                typer.echo(f"  Slice disparity ({sname}): {sval:.4f}")
        if promoted:
            typer.echo(f"  Promotion:              {promotion_message}")

    if verif_report.status == VerificationStatus.FAILED:
        raise typer.Exit(code=3)


@app.command("graph-rings")
def graph_rings(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV or JSON file containing transactions with entity identifiers.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional file path to persist the fraud rings JSON report.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print report as raw JSON to stdout.",
        ),
    ] = False,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for entity link analysis.",
        ),
    ] = 86400.0,
    min_cards_per_device: Annotated[
        int,
        typer.Option(
            "--min-cards-per-device",
            help="Minimum cards sharing a device/IP to flag as dense biclique.",
        ),
    ] = 3,
    min_devices_per_card: Annotated[
        int,
        typer.Option(
            "--min-devices-per-card",
            help="Minimum devices/IPs associated with a card to flag as dense biclique.",
        ),
    ] = 2,
    card_testing_window_seconds: Annotated[
        float,
        typer.Option(
            "--card-testing-window-seconds",
            help="Rapid burst window threshold in seconds for card-testing botnet attacks.",
        ),
    ] = 300.0,
    card_testing_min_cards: Annotated[
        int,
        typer.Option(
            "--card-testing-min-cards",
            help="Minimum cards tested within burst window to detect botnet attack.",
        ),
    ] = 4,
    min_risk: Annotated[
        float,
        typer.Option(
            "--min-risk",
            help="Minimum risk score threshold to include in fraud ring clusters.",
        ),
    ] = 0.0,
    fail_on_rings: Annotated[
        bool,
        typer.Option(
            "--fail-on-rings",
            help="Exit with code 3 if any critical or high severity rings are detected.",
        ),
    ] = False,
) -> None:
    """Detect organized fraud rings, botnets, and syndicate bicliques from transaction history."""
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    _guard_output(output, overwrite)

    if input_file.suffix.lower() in (".json", ".jsonl"):
        content = input_file.read_text(encoding="utf-8")
        if input_file.suffix.lower() == ".jsonl" or "\n" in content.strip():
            raw_records = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            raw_records = json.loads(content)
        records = raw_records if isinstance(raw_records, list) else [raw_records]
    else:
        df = pd.read_csv(input_file)
        records = df.to_dict(orient="records")

    graph = EntityGraph(
        GraphConfig(window_seconds=window_seconds, max_transactions=max(1000, len(records) * 2))
    )
    for idx, rec in enumerate(records):
        entities: dict[EntityType, str] = {}
        for et in EntityType:
            val = (
                rec.get(et.value) or rec.get(et.name.lower()) or rec.get(et.value.replace("_", ""))
            )
            if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
                entities[et] = str(val).strip()
        if not entities:
            continue
        tx_id = str(rec.get("transaction_id") or rec.get("tx_id") or f"tx_{idx}")
        ts = float(rec.get("timestamp") or rec.get("Time") or float(idx))
        amt = float(rec.get("Amount") or rec.get("amount") or 0.0)
        is_fraud = bool(rec.get("Class") or rec.get("is_fraud") or False)
        risk = float(
            rec.get("risk_score") or rec.get("fraud_probability") or (1.0 if is_fraud else 0.0)
        )
        graph.add_transaction(
            transaction_id=tx_id,
            timestamp=ts,
            amount=amt,
            entities=entities,
            is_fraud=is_fraud,
            risk_score=risk,
        )

    detector_config = FraudRingDetectorConfig(
        min_cards_per_device=min_cards_per_device,
        min_devices_per_card=min_devices_per_card,
        card_testing_window_seconds=card_testing_window_seconds,
        card_testing_min_cards=card_testing_min_cards,
    )
    detector = FraudRingDetector(graph, detector_config)
    report = detector.detect_rings()

    if min_risk > 0.0:
        filtered_clusters = tuple(c for c in report.clusters if c.risk_score >= min_risk)
        crit = sum(1 for c in filtered_clusters if c.severity == RingSeverity.CRITICAL)
        high = sum(1 for c in filtered_clusters if c.severity == RingSeverity.HIGH)
        med = sum(1 for c in filtered_clusters if c.severity == RingSeverity.MEDIUM)
        low = sum(1 for c in filtered_clusters if c.severity == RingSeverity.LOW)
        report_dict: dict[str, Any] = {
            "generated_at": report.generated_at,
            "total_clusters": len(filtered_clusters),
            "critical_count": crit,
            "high_count": high,
            "medium_count": med,
            "low_count": low,
            "clusters": [c.to_dict() for c in filtered_clusters],
            "summary": report.summary,
        }
    else:
        report_dict = report.to_dict()

    report_json = json.dumps(report_dict, indent=2)
    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Fraud Ring Link Analysis Report:")
        typer.echo(f"  Total Clusters:         {report_dict['total_clusters']}")
        typer.echo(f"  Critical Severity:      {report_dict['critical_count']}")
        typer.echo(f"  High Severity:          {report_dict['high_count']}")
        typer.echo(f"  Medium Severity:        {report_dict['medium_count']}")
        typer.echo(f"  Low Severity:           {report_dict['low_count']}")
        for c in report_dict["clusters"]:
            typer.echo(
                f"  [{c['severity'].upper()}] Cluster '{c['cluster_id']}' "
                f"({c['pattern_type']}): {c['transaction_count']} txs, "
                f"${c['total_amount']:.2f}, risk={c['risk_score']:.2f} -> {c['recommended_action']}"
            )
            typer.echo(f"    Description: {c['description']}")

    if fail_on_rings and (report_dict["critical_count"] > 0 or report_dict["high_count"] > 0):
        typer.echo(
            f"Error: Fraud rings detected ({report_dict['critical_count']} critical, "
            f"{report_dict['high_count']} high). Failing per --fail-on-rings.",
            err=True,
        )
        raise typer.Exit(code=3)


@app.command("graph-enrich")
def graph_enrich(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV file containing transactions to enrich with graph features.",
        ),
    ],
    output_file: Annotated[
        Path,
        typer.Option(
            "--output-file",
            "-o",
            help="Output CSV file destination for enriched transaction dataset.",
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for entity graph aggregation.",
        ),
    ] = 86400.0,
    diffusion_damping: Annotated[
        float,
        typer.Option(
            "--diffusion-damping",
            help="Damping factor alpha for Personalized PageRank risk diffusion.",
        ),
    ] = 0.85,
    diffusion_iterations: Annotated[
        int,
        typer.Option(
            "--diffusion-iterations",
            help="Iteration count for power-iteration risk diffusion.",
        ),
    ] = 5,
) -> None:
    """Enrich transactions with streaming bipartite link analysis and graph features.

    Features are extracted sequentially without lookahead bias.
    """
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    _guard_output(output_file, overwrite)

    df = pd.read_csv(input_file)
    if df.empty:
        _abort(f"Input file contains no transactions: {input_file}")

    graph = EntityGraph(
        GraphConfig(window_seconds=window_seconds, max_transactions=max(1000, len(df) * 2))
    )
    feat_config = GraphFeatureConfig(
        windows_seconds=(window_seconds,),
        diffusion_damping=diffusion_damping,
        diffusion_iterations=diffusion_iterations,
    )
    extractor = GraphFeatureExtractor(graph, feat_config)

    records = df.to_dict(orient="records")
    enriched_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(records):
        entities: dict[EntityType, str] = {}
        for et in EntityType:
            val = (
                row.get(et.value) or row.get(et.name.lower()) or row.get(et.value.replace("_", ""))
            )
            if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
                entities[et] = str(val).strip()

        tx_id = str(row.get("transaction_id") or row.get("tx_id") or f"tx_{idx}")
        ts = float(row.get("timestamp") or row.get("Time") or float(idx))
        amt = float(row.get("Amount") or row.get("amount") or 0.0)
        is_fraud = bool(row.get("Class") or row.get("is_fraud") or False)
        risk = float(
            row.get("risk_score") or row.get("fraud_probability") or (1.0 if is_fraud else 0.0)
        )

        graph_features = extractor.extract_features(
            transaction_id=tx_id,
            timestamp=ts,
            entities=entities,
        )

        if entities:
            graph.add_transaction(
                transaction_id=tx_id,
                timestamp=ts,
                amount=amt,
                entities=entities,
                is_fraud=is_fraud,
                risk_score=risk,
            )

        new_row: dict[str, Any] = {str(k): v for k, v in row.items()}
        new_row.update(graph_features)
        enriched_rows.append(new_row)

    enriched_df = pd.DataFrame(enriched_rows)
    _atomic_write_csv(enriched_df, output_file)
    feature_count = len(enriched_df.columns) - len(df.columns)
    typer.echo(
        f"Successfully enriched {len(enriched_df)} transactions with {feature_count} "
        f"graph features -> {output_file}"
    )


@app.command("geo-velocity")
def geo_velocity(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Path to input transactions CSV or JSON audit log file.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional file path to persist velocity evaluation report as JSON.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--as-json",
            help="Print report in structured JSON format.",
        ),
    ] = False,
    speed_threshold: Annotated[
        float,
        typer.Option(
            "--speed-threshold",
            help="Velocity threshold in km/h to classify impossible travel.",
        ),
    ] = DEFAULT_MAX_SPEED_KMH,
    max_events_per_entity: Annotated[
        int,
        typer.Option(
            "--max-events-per-entity",
            help="Maximum historical geolocation events retained per entity in sliding window.",
        ),
    ] = 1000,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window in seconds.",
        ),
    ] = 86400.0,
    fail_on_impossible: Annotated[
        bool,
        typer.Option(
            "--fail-on-impossible",
            help="Exit with return code 3 if impossible travel velocity anomalies are detected.",
        ),
    ] = False,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output report if it already exists.",
        ),
    ] = False,
) -> None:
    """Evaluate consecutive geolocation events and detect impossible travel velocity anomalies."""
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    _guard_output(output, overwrite)

    records: list[dict[str, Any]] = []
    if input_file.suffix.lower() == ".csv":
        try:
            df = pd.read_csv(input_file)
        except pd.errors.EmptyDataError:
            _abort(f"Input file contains no transactions: {input_file}")
        if df.empty:
            _abort(f"Input file contains no transactions: {input_file}")
        records = [{str(k): v for k, v in r.items()} for r in df.to_dict(orient="records")]
    else:
        content = input_file.read_text(encoding="utf-8").strip()
        if not content:
            _abort(f"Input file is empty: {input_file}")
        if content.startswith("["):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    records = [dict(item) for item in parsed if isinstance(item, dict)]
            except (json.JSONDecodeError, ValueError) as exc:
                _abort(f"Failed to parse JSON file {input_file}: {exc}")
        else:
            for line_idx, line in enumerate(content.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed_item = json.loads(line)
                    if isinstance(parsed_item, dict):
                        records.append(parsed_item)
                except (json.JSONDecodeError, ValueError) as exc:
                    _abort(f"Failed to parse JSONL line {line_idx + 1} in {input_file}: {exc}")

    if not records:
        _abort(f"Input file contains no valid transaction records: {input_file}")

    tracker = GeoLocationTracker(
        max_entities=max_events_per_entity * 10,
        window_seconds=window_seconds,
        max_speed_kmh=speed_threshold,
    )
    ip_resolver = IPGeoResolver()

    evaluated_transitions: list[dict[str, Any]] = []
    impossible_anomalies: list[dict[str, Any]] = []
    max_speed_kmh = 0.0

    for idx, row in enumerate(records):
        raw_entity = (
            row.get("card_id")
            or row.get("entity_id")
            or row.get("user_id")
            or row.get("customer_id")
            or row.get("client_id")
        )
        if raw_entity is None:
            continue
        entity_id = str(raw_entity).strip()
        if not entity_id or entity_id == "nan":
            continue

        raw_ts = row.get("timestamp") or row.get("Time") or row.get("time") or row.get("epoch")
        try:
            ts = float(raw_ts) if raw_ts is not None else float(idx)
        except (ValueError, TypeError):
            ts = float(idx)

        lat_val = row.get("latitude") if row.get("latitude") is not None else row.get("lat")
        lon_val = (
            row.get("longitude")
            if row.get("longitude") is not None
            else (row.get("lon") if row.get("lon") is not None else row.get("lng"))
        )
        raw_ip = row.get("ip_address") or row.get("ip") or row.get("client_ip")
        ip_str = (
            str(raw_ip).strip()
            if raw_ip is not None and str(raw_ip).strip() and str(raw_ip).strip() != "nan"
            else None
        )

        country = row.get("country_code") or row.get("country")
        country_str = (
            str(country).strip().upper() if country is not None and str(country).strip() else None
        )
        city = row.get("city")
        city_str = str(city).strip() if city is not None and str(city).strip() else None

        coords: GeoCoordinates | None = None
        if lat_val is not None and lon_val is not None:
            try:
                coords = GeoCoordinates(
                    latitude=float(lat_val),
                    longitude=float(lon_val),
                    country_code=country_str,
                    city=city_str,
                )
            except (ValueError, TypeError, GeoLocationError):
                coords = None

        if coords is None and ip_str:
            try:
                resolved = ip_resolver.resolve(ip_str)
                if not resolved.is_private and resolved.coordinates.country_code != "XX":
                    coords = resolved.coordinates
            except GeoLocationError:
                pass

        if coords is None:
            continue

        tx_id = str(row.get("transaction_id") or row.get("tx_id") or f"tx_{idx}")

        event = GeoLocationEvent(
            event_id=tx_id,
            entity_id=entity_id,
            timestamp=ts,
            coordinates=coords,
            ip_address=ip_str,
        )

        vel = tracker.record_event(event)
        if vel is not None:
            v_dict = vel.to_dict()
            v_dict["entity_id"] = entity_id
            v_dict["event_id"] = tx_id
            evaluated_transitions.append(v_dict)
            if vel.velocity_kmh > max_speed_kmh:
                max_speed_kmh = vel.velocity_kmh
            if vel.is_impossible_travel:
                impossible_anomalies.append(v_dict)

    stats = tracker.stats()
    report_dict: dict[str, Any] = {
        "input_file": str(input_file),
        "total_entities": stats["total_entities"],
        "total_events_processed": stats["total_events"],
        "evaluated_transitions_count": len(evaluated_transitions),
        "impossible_travel_count": len(impossible_anomalies),
        "speed_threshold_kmh": speed_threshold,
        "max_speed_kmh": round(max_speed_kmh, 2),
        "impossible_anomalies": impossible_anomalies,
    }

    report_json = json.dumps(report_dict, indent=2)
    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Geolocation Travel Velocity Analysis Report:")
        typer.echo(f"  Input File:                 {report_dict['input_file']}")
        typer.echo(f"  Total Entities Tracked:     {report_dict['total_entities']}")
        typer.echo(f"  Total Events Processed:     {report_dict['total_events_processed']}")
        typer.echo(f"  Transitions Evaluated:      {report_dict['evaluated_transitions_count']}")
        typer.echo(f"  Speed Threshold:            {report_dict['speed_threshold_kmh']} km/h")
        typer.echo(f"  Max Speed Observed:         {report_dict['max_speed_kmh']} km/h")
        typer.echo(f"  Impossible Travel Anomalies:{report_dict['impossible_travel_count']}")
        for anomaly in impossible_anomalies:
            typer.echo(
                f"  [IMPOSSIBLE TRAVEL] Entity '{anomaly['entity_id']}': "
                f"{anomaly['distance_km']:.1f} km in {anomaly['time_elapsed_seconds']:.1f}s "
                f"({anomaly['velocity_kmh']:.1f} km/h)"
            )

    if fail_on_impossible and len(impossible_anomalies) > 0:
        typer.echo(
            f"Error: Impossible travel detected ({len(impossible_anomalies)} events "
            f"exceeding {speed_threshold} km/h). Failing per --fail-on-impossible.",
            err=True,
        )
        raise typer.Exit(code=3)


@app.command("geo-enrich")
def geo_enrich(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV file containing transactions to enrich with geolocation features.",
        ),
    ],
    output_file: Annotated[
        Path,
        typer.Option(
            "--output-file",
            "-o",
            help="Output destination file for enriched transaction dataset.",
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    speed_threshold: Annotated[
        float,
        typer.Option(
            "--speed-threshold",
            help="Velocity threshold in km/h for impossible travel classification.",
        ),
    ] = DEFAULT_MAX_SPEED_KMH,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for trajectory tracking in seconds.",
        ),
    ] = 86400.0,
    max_events_per_entity: Annotated[
        int,
        typer.Option(
            "--max-events-per-entity",
            help="Max historical geolocation events retained per entity.",
        ),
    ] = 1000,
    billing_country_field: Annotated[
        str,
        typer.Option(
            "--billing-country-field",
            help="Field name in input dataset containing billing/reference country.",
        ),
    ] = "billing_country",
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            help="Output format: 'csv' or 'json'.",
        ),
    ] = "csv",
) -> None:
    """Enrich transactions with streaming geolocation and travel velocity features.

    Features are extracted sequentially without lookahead bias.
    """
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    _guard_output(output_file, overwrite)

    try:
        df = pd.read_csv(input_file)
    except pd.errors.EmptyDataError:
        _abort(f"Input file contains no transactions: {input_file}")
    if df.empty:
        _abort(f"Input file contains no transactions: {input_file}")

    tracker = GeoLocationTracker(
        max_entities=max_events_per_entity * 10,
        window_seconds=window_seconds,
        max_speed_kmh=speed_threshold,
    )
    feature_config = GeoFeatureConfig(
        max_speed_kmh=speed_threshold,
        billing_country_field=billing_country_field,
    )
    extractor = GeoFeatureExtractor(tracker=tracker, config=feature_config)

    enriched_df = extractor.extract_batch(df, mutate_tracker=True)

    fmt = output_format.lower().strip()
    if fmt == "json" or output_file.suffix.lower() == ".json":
        _atomic_write_text(enriched_df.to_json(orient="records", indent=2) + "\n", output_file)
    else:
        _atomic_write_csv(enriched_df, output_file)

    feature_count = len(enriched_df.columns) - len(df.columns)
    typer.echo(
        f"Successfully enriched {len(enriched_df)} transactions with {feature_count} "
        f"geolocation features -> {output_file}"
    )


@app.command("device-clusters")
def device_clusters(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV dataset with device identifiers and fingerprints.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Destination file path for anomaly detection and clustering report.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for velocity and cycling tracking in seconds.",
        ),
    ] = 86400.0,
    card_cycling_threshold: Annotated[
        int,
        typer.Option(
            "--card-cycling-threshold",
            help="Threshold for distinct credit cards seen on a single device.",
        ),
    ] = 3,
    device_cycling_threshold: Annotated[
        int,
        typer.Option(
            "--device-cycling-threshold",
            help="Threshold for distinct devices seen on a single card.",
        ),
    ] = 3,
    similarity_threshold: Annotated[
        float,
        typer.Option(
            "--similarity-threshold",
            help="Minimum similarity score below which device drift anomaly is flagged.",
        ),
    ] = 0.8,
    fail_on_anomaly: Annotated[
        bool,
        typer.Option(
            "--fail-on-anomaly",
            help="Exit with code 3 if any HIGH or CRITICAL device anomalies are detected.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            "-j",
            help="Output report formatted as JSON.",
        ),
    ] = False,
) -> None:
    """Analyze transaction dataset for device card cycling, emulator bots, and fingerprint drift."""
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    _guard_output(output, overwrite)

    try:
        df = pd.read_csv(input_file)
    except pd.errors.EmptyDataError:
        _abort(f"Input file contains no transactions: {input_file}")
    if df.empty:
        _abort(f"Input file contains no transactions: {input_file}")

    tracker = DeviceTracker(
        config=DeviceTrackerConfig(
            window_seconds=window_seconds,
            card_cycling_threshold=card_cycling_threshold,
            device_cycling_threshold=device_cycling_threshold,
            min_similarity_threshold=similarity_threshold,
        )
    )

    card_cycling_anomalies: list[dict[str, Any]] = []
    device_cycling_anomalies: list[dict[str, Any]] = []
    emulator_anomalies: list[dict[str, Any]] = []
    drift_anomalies: list[dict[str, Any]] = []
    high_critical_anomalies: list[dict[str, Any]] = []
    all_anomalies: list[dict[str, Any]] = []

    records: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in df.to_dict(orient="records")
    ]

    for idx, raw_row in enumerate(records):
        raw_ts = (
            raw_row.get("timestamp")
            if raw_row.get("timestamp") is not None
            else (
                raw_row.get("trans_date_trans_time")
                if raw_row.get("trans_date_trans_time") is not None
                else (
                    raw_row.get("unix_time")
                    if raw_row.get("unix_time") is not None
                    else raw_row.get("event_time")
                )
            )
        )
        try:
            ts = float(raw_ts) if raw_ts is not None else float(idx)
        except (ValueError, TypeError):
            ts = float(idx)

        screen_obj: ScreenGeometry | None = None
        if "screen_width" in raw_row and "screen_height" in raw_row:
            try:
                w = int(raw_row["screen_width"])
                h = int(raw_row["screen_height"])
                if w > 0 and h > 0:
                    screen_obj = ScreenGeometry(
                        width=w,
                        height=h,
                        color_depth=int(raw_row.get("screen_color_depth", 24)),
                        pixel_ratio=float(raw_row.get("screen_pixel_ratio", 1.0)),
                    )
            except (ValueError, TypeError, DeviceFingerprintError):
                screen_obj = None

        fp: DeviceFingerprint | None = None
        raw_fp = raw_row.get("fingerprint", raw_row.get("device_fingerprint"))
        if isinstance(raw_fp, DeviceFingerprint):
            fp = raw_fp
        elif isinstance(raw_fp, dict):
            try:
                fp = DeviceFingerprint.from_dict(raw_fp)
            except (ValueError, TypeError, DeviceFingerprintError):
                fp = None
        elif any(
            k in raw_row for k in ("user_agent", "os_platform", "browser_family", "screen_width")
        ):
            try:
                raw_dev = raw_row.get("device_id")
                dev_str = (
                    str(raw_dev).strip()
                    if raw_dev is not None
                    and str(raw_dev).strip()
                    and str(raw_dev).strip() != "nan"
                    else None
                )
                fp = DeviceFingerprint(
                    device_id=dev_str,
                    user_agent=str(raw_row.get("user_agent", "")),
                    os_platform=str(raw_row.get("os_platform", "")),
                    browser_family=str(raw_row.get("browser_family", "")),
                    screen=screen_obj,
                    language=str(raw_row.get("language", "en")),
                    timezone_offset_minutes=int(raw_row.get("timezone_offset_minutes", 0)),
                    hardware_concurrency=int(raw_row.get("hardware_concurrency", 4)),
                    device_memory_gb=float(raw_row.get("device_memory_gb", 8.0)),
                    webgl_vendor=str(raw_row.get("webgl_vendor", "")),
                    webgl_renderer=str(raw_row.get("webgl_renderer", "")),
                    canvas_hash=str(raw_row.get("canvas_hash", "")),
                    audio_hash=str(raw_row.get("audio_hash", "")),
                    is_touch_capable=bool(raw_row.get("is_touch_capable", False)),
                    has_webdriver=bool(raw_row.get("has_webdriver", False)),
                    plugins_count=int(raw_row.get("plugins_count", 0)),
                )
            except (ValueError, TypeError, DeviceFingerprintError):
                fp = None

        raw_device = raw_row.get("device_id") or raw_row.get("device")
        device_id = (
            str(raw_device).strip()
            if raw_device is not None
            and str(raw_device).strip()
            and str(raw_device).strip() != "nan"
            else ""
        )
        if not device_id and fp is not None:
            device_id = fp.device_id or DeviceHasher.canonical_hash(fp)
        if not device_id:
            device_id = f"device_{idx}"

        card_id: str | None = None
        for key in ("card_id", "cc_num", "account_id", "user_id"):
            val = raw_row.get(key)
            if val is not None and str(val).strip() and str(val).strip() != "nan":
                card_id = str(val).strip()
                break

        report = tracker.record_event(
            device_id=device_id,
            card_id=card_id,
            timestamp=ts,
            fingerprint=fp,
        )

        if report.has_anomaly:
            rep_dict = report.to_dict()
            rep_dict["event_index"] = idx
            rep_dict["card_id"] = card_id

            all_anomalies.append(rep_dict)
            if report.is_card_cycling:
                card_cycling_anomalies.append(rep_dict)
            if report.is_device_cycling:
                device_cycling_anomalies.append(rep_dict)
            if report.is_emulator:
                emulator_anomalies.append(rep_dict)
            if report.is_fingerprint_drift:
                drift_anomalies.append(rep_dict)
            if report.severity in ("HIGH", "CRITICAL"):
                high_critical_anomalies.append(rep_dict)

    stats = tracker.get_stats()
    report_dict: dict[str, Any] = {
        "input_file": str(input_file),
        "total_events_processed": len(df),
        "total_devices_tracked": stats["tracked_devices_count"],
        "total_cards_tracked": stats["tracked_cards_count"],
        "total_anomalies_detected": len(all_anomalies),
        "card_cycling_anomalies_count": len(card_cycling_anomalies),
        "device_cycling_anomalies_count": len(device_cycling_anomalies),
        "emulator_anomalies_count": len(emulator_anomalies),
        "drift_anomalies_count": len(drift_anomalies),
        "high_critical_anomalies_count": len(high_critical_anomalies),
        "anomalies": all_anomalies,
    }

    report_json = json.dumps(report_dict, indent=2)
    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Device Fingerprinting & Anomaly Clustering Report:")
        typer.echo(f"  Input File:                    {report_dict['input_file']}")
        typer.echo(f"  Total Events Processed:        {report_dict['total_events_processed']}")
        typer.echo(f"  Total Devices Tracked:         {report_dict['total_devices_tracked']}")
        typer.echo(f"  Total Cards Tracked:           {report_dict['total_cards_tracked']}")
        typer.echo(f"  Total Anomalies Detected:      {report_dict['total_anomalies_detected']}")
        typer.echo(
            f"  Card-Cycling Anomalies:        {report_dict['card_cycling_anomalies_count']}"
        )
        typer.echo(
            f"  Device-Cycling Anomalies:      {report_dict['device_cycling_anomalies_count']}"
        )
        typer.echo(f"  Emulator Anomalies:            {report_dict['emulator_anomalies_count']}")
        typer.echo(f"  Fingerprint Drift Anomalies:   {report_dict['drift_anomalies_count']}")
        typer.echo(
            f"  High/Critical Severity Count:  {report_dict['high_critical_anomalies_count']}"
        )
        for anomaly in high_critical_anomalies[:10]:
            reasons_str = "; ".join(anomaly.get("reasons", []))
            typer.echo(
                f"  [{anomaly.get('severity')}] Device '{anomaly.get('device_id')}': {reasons_str}"
            )

    if fail_on_anomaly and len(high_critical_anomalies) > 0:
        typer.echo(
            f"Error: High/critical device anomalies detected "
            f"({len(high_critical_anomalies)} events). Failing per --fail-on-anomaly.",
            err=True,
        )
        raise typer.Exit(code=3)


@app.command("device-enrich")
def device_enrich(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV file to enrich with device fingerprint features.",
        ),
    ],
    output_file: Annotated[
        Path,
        typer.Option(
            "--output-file",
            "-o",
            help="Output destination file for enriched transaction dataset.",
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for velocity and cycling tracking in seconds.",
        ),
    ] = 86400.0,
    card_cycling_threshold: Annotated[
        int,
        typer.Option(
            "--card-cycling-threshold",
            help="Threshold for distinct credit cards seen on a single device.",
        ),
    ] = 3,
    device_cycling_threshold: Annotated[
        int,
        typer.Option(
            "--device-cycling-threshold",
            help="Threshold for distinct devices seen on a single card.",
        ),
    ] = 3,
    similarity_threshold: Annotated[
        float,
        typer.Option(
            "--similarity-threshold",
            help="Minimum similarity score below which device drift anomaly is flagged.",
        ),
    ] = 0.8,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            help="Output format: 'csv' or 'json'.",
        ),
    ] = "csv",
) -> None:
    """Enrich transactions with streaming device fingerprint and anomaly clustering features.

    Features are extracted sequentially without lookahead bias.
    """
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    _guard_output(output_file, overwrite)

    try:
        df = pd.read_csv(input_file)
    except pd.errors.EmptyDataError:
        _abort(f"Input file contains no transactions: {input_file}")
    if df.empty:
        _abort(f"Input file contains no transactions: {input_file}")

    tracker = DeviceTracker(
        config=DeviceTrackerConfig(
            window_seconds=window_seconds,
            card_cycling_threshold=card_cycling_threshold,
            device_cycling_threshold=device_cycling_threshold,
            min_similarity_threshold=similarity_threshold,
        )
    )
    extractor = DeviceFeatureExtractor(tracker=tracker)

    records: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in df.to_dict(orient="records")
    ]
    extracted_features = extractor.extract_batch(records, mutate_tracker=True)

    features_df = pd.DataFrame(extracted_features)
    enriched_df = pd.concat([df.reset_index(drop=True), features_df.reset_index(drop=True)], axis=1)

    fmt = output_format.lower().strip()
    if fmt == "json" or output_file.suffix.lower() == ".json":
        _atomic_write_text(enriched_df.to_json(orient="records", indent=2) + "\n", output_file)
    else:
        _atomic_write_csv(enriched_df, output_file)

    feature_count = len(extracted_features[0]) if extracted_features else 0
    typer.echo(
        f"Successfully enriched {len(enriched_df)} transactions with {feature_count} "
        f"device features -> {output_file}"
    )


def _load_transaction_dataframe(input_file: Path) -> pd.DataFrame:
    """Load CSV or JSON transaction records into a DataFrame or abort on error."""
    if not input_file.exists():
        _abort(f"Input file not found: {input_file}")
    try:
        if input_file.suffix.lower() == ".json":
            raw_json = json.loads(input_file.read_text(encoding="utf-8"))
            if not isinstance(raw_json, list):
                _abort(f"Input JSON file must contain a list of records: {input_file}")
            df = pd.DataFrame(raw_json)
        else:
            df = pd.read_csv(input_file)
    except (pd.errors.EmptyDataError, json.JSONDecodeError, ValueError) as exc:
        _abort(f"Input file contains no valid transactions ({exc}): {input_file}")
    if df.empty:
        _abort(f"Input file contains no transactions: {input_file}")
    return df


def _row_to_merchant_event(
    record: dict[str, Any],
    default_ts: float,
) -> MerchantTransactionEvent:
    """Convert a raw transaction dictionary into a validated MerchantTransactionEvent."""
    merchant_id = "merchant_unknown"
    for m_key in ("merchant_id", "merchant", "merch_id"):
        raw_m = record.get(m_key)
        if raw_m is not None and str(raw_m).strip() and str(raw_m).strip() != "nan":
            merchant_id = str(raw_m).strip()
            break

    raw_mcc = "0000"
    for mcc_key in ("mcc", "merchant_category_code", "category_code"):
        val_mcc = record.get(mcc_key)
        if val_mcc is not None and str(val_mcc).strip() and str(val_mcc).strip() != "nan":
            raw_mcc = str(val_mcc).strip()
            break

    try:
        mcc_profile = resolve_mcc_profile(raw_mcc)
    except MerchantRiskError:
        mcc_profile = resolve_mcc_profile("0000")

    amount = 0.0
    for a_key in ("amount", "amt", "Amount"):
        if a_key in record and record[a_key] is not None:
            try:
                parsed_amt = float(record[a_key])
                if np.isfinite(parsed_amt) and parsed_amt >= 0.0:
                    amount = parsed_amt
                    break
            except (ValueError, TypeError):
                pass

    timestamp = default_ts
    for t_key in ("timestamp", "unix_time", "Time", "event_time"):
        if t_key in record and record[t_key] is not None:
            try:
                parsed_ts = float(record[t_key])
                if np.isfinite(parsed_ts):
                    timestamp = parsed_ts
                    break
            except (ValueError, TypeError):
                pass

    card_id: str | None = None
    for c_key in ("card_id", "cc_num", "account_id", "user_id"):
        raw_c = record.get(c_key)
        if raw_c is not None and str(raw_c).strip() and str(raw_c).strip() != "nan":
            card_id = str(raw_c).strip()
            break

    raw_fraud = record.get("is_fraud", record.get("Class", False))
    is_fraud = bool(raw_fraud) and str(raw_fraud).strip().lower() not in ("0", "false", "", "nan")
    raw_cb = record.get("is_chargeback", False)
    is_chargeback = bool(raw_cb) and str(raw_cb).strip().lower() not in ("0", "false", "", "nan")

    return MerchantTransactionEvent(
        merchant_id=merchant_id,
        timestamp=timestamp,
        amount=amount,
        mcc=mcc_profile.mcc,
        card_id=card_id,
        is_fraud=is_fraud,
        is_chargeback=is_chargeback,
    )


@app.command("merchant-surveillance")
def merchant_surveillance(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV or JSON file containing transaction records with merchant telemetry.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional JSON report output file.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for merchant velocity tracking in seconds.",
        ),
    ] = 86400.0,
    chargeback_rate_threshold: Annotated[
        float,
        typer.Option(
            "--chargeback-rate-threshold",
            help="Maximum allowed chargeback ratio before high-chargeback anomaly triggers.",
        ),
    ] = 0.015,
    min_chargeback_count: Annotated[
        int,
        typer.Option(
            "--min-chargeback-count",
            help="Minimum chargebacks in window required to trigger chargeback breach.",
        ),
    ] = 3,
    bust_out_zscore_threshold: Annotated[
        float,
        typer.Option(
            "--bust-out-zscore-threshold",
            help="Ticket amount Z-score threshold for terminal bust-out surge detection.",
        ),
    ] = 3.0,
    min_distinct_cards_for_testing: Annotated[
        int,
        typer.Option(
            "--min-distinct-cards-for-testing",
            help="Minimum distinct cards in window for micro-transaction card-testing detection.",
        ),
    ] = 5,
    fail_on_anomaly: Annotated[
        bool,
        typer.Option(
            "--fail-on-anomaly",
            help="Exit with code 3 if any HIGH or CRITICAL merchant anomalies are detected.",
        ),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            "-j",
            help="Output report formatted as JSON.",
        ),
    ] = False,
) -> None:
    """Analyze transaction dataset for merchant chargeback breaches, bust-outs, and card testing."""
    _guard_output(output, overwrite)
    df = _load_transaction_dataframe(input_file)

    tracker = MerchantTracker(
        config=MerchantTrackerConfig(
            window_seconds=window_seconds,
            chargeback_rate_threshold=chargeback_rate_threshold,
            min_chargeback_count=min_chargeback_count,
            bust_out_zscore_threshold=bust_out_zscore_threshold,
            min_distinct_cards_for_testing=min_distinct_cards_for_testing,
        )
    )

    chargeback_anomalies: list[dict[str, Any]] = []
    bust_out_anomalies: list[dict[str, Any]] = []
    card_testing_anomalies: list[dict[str, Any]] = []
    ticket_outlier_anomalies: list[dict[str, Any]] = []
    high_critical_anomalies: list[dict[str, Any]] = []
    all_anomalies: list[dict[str, Any]] = []

    records: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in df.to_dict(orient="records")
    ]

    for idx, raw_row in enumerate(records):
        event = _row_to_merchant_event(raw_row, default_ts=float(idx))
        _, report = tracker.record_event(event)

        if report.has_anomaly:
            rep_dict = report.to_dict()
            rep_dict["event_index"] = idx
            rep_dict["card_id"] = event.card_id

            all_anomalies.append(rep_dict)
            if report.is_high_chargeback:
                chargeback_anomalies.append(rep_dict)
            if report.is_bust_out_surge:
                bust_out_anomalies.append(rep_dict)
            if report.is_card_testing:
                card_testing_anomalies.append(rep_dict)
            if report.is_ticket_outlier:
                ticket_outlier_anomalies.append(rep_dict)
            if report.severity in ("HIGH", "CRITICAL"):
                high_critical_anomalies.append(rep_dict)

    stats = tracker.get_stats()
    report_dict: dict[str, Any] = {
        "input_file": str(input_file),
        "total_events_processed": len(df),
        "total_merchants_tracked": stats["tracked_merchants"],
        "total_anomalies_detected": len(all_anomalies),
        "chargeback_anomalies_count": len(chargeback_anomalies),
        "bust_out_anomalies_count": len(bust_out_anomalies),
        "card_testing_anomalies_count": len(card_testing_anomalies),
        "ticket_outlier_anomalies_count": len(ticket_outlier_anomalies),
        "high_critical_anomalies_count": len(high_critical_anomalies),
        "anomalies": all_anomalies,
    }

    report_json = json.dumps(report_dict, indent=2)
    if output is not None:
        _atomic_write_text(report_json + "\n", output)

    if as_json:
        typer.echo(report_json)
    else:
        typer.echo("Merchant Risk Profiling & Chargeback Surveillance Report:")
        typer.echo(f"  Input File:                    {report_dict['input_file']}")
        typer.echo(f"  Total Events Processed:        {report_dict['total_events_processed']}")
        typer.echo(f"  Total Merchants Tracked:       {report_dict['total_merchants_tracked']}")
        typer.echo(f"  Total Anomalies Detected:      {report_dict['total_anomalies_detected']}")
        typer.echo(f"  Chargeback Breach Anomalies:   {report_dict['chargeback_anomalies_count']}")
        typer.echo(f"  Bust-Out Surge Anomalies:      {report_dict['bust_out_anomalies_count']}")
        typer.echo(
            f"  Card-Testing Anomalies:        {report_dict['card_testing_anomalies_count']}"
        )
        typer.echo(
            f"  Ticket Outlier Anomalies:      {report_dict['ticket_outlier_anomalies_count']}"
        )
        typer.echo(
            f"  High/Critical Severity Count:  {report_dict['high_critical_anomalies_count']}"
        )
        for anomaly in high_critical_anomalies[:10]:
            reasons_str = "; ".join(anomaly.get("reasons", []))
            typer.echo(
                f"  [{anomaly.get('severity')}] Merchant "
                f"'{anomaly.get('merchant_id')}': {reasons_str}"
            )

    if fail_on_anomaly and len(high_critical_anomalies) > 0:
        typer.echo(
            f"Error: High/critical merchant anomalies detected "
            f"({len(high_critical_anomalies)} events). Failing per --fail-on-anomaly.",
            err=True,
        )
        raise typer.Exit(code=3)


@app.command("merchant-enrich")
def merchant_enrich(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV or JSON file to enrich with merchant risk features.",
        ),
    ],
    output_file: Annotated[
        Path,
        typer.Option(
            "--output-file",
            "-o",
            help="Output destination file for enriched transaction dataset.",
        ),
    ],
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite existing output file if it exists.",
        ),
    ] = False,
    window_seconds: Annotated[
        float,
        typer.Option(
            "--window-seconds",
            help="Sliding temporal lookback window for merchant velocity tracking in seconds.",
        ),
    ] = 86400.0,
    chargeback_rate_threshold: Annotated[
        float,
        typer.Option(
            "--chargeback-rate-threshold",
            help="Maximum allowed chargeback ratio before high-chargeback anomaly triggers.",
        ),
    ] = 0.015,
    min_chargeback_count: Annotated[
        int,
        typer.Option(
            "--min-chargeback-count",
            help="Minimum chargebacks in window required to trigger chargeback breach.",
        ),
    ] = 3,
    bust_out_zscore_threshold: Annotated[
        float,
        typer.Option(
            "--bust-out-zscore-threshold",
            help="Ticket amount Z-score threshold for terminal bust-out surge detection.",
        ),
    ] = 3.0,
    min_distinct_cards_for_testing: Annotated[
        int,
        typer.Option(
            "--min-distinct-cards-for-testing",
            help="Minimum distinct cards in window for micro-transaction card-testing detection.",
        ),
    ] = 5,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            help="Output format: 'csv' or 'json'.",
        ),
    ] = "csv",
) -> None:
    """Enrich transactions with streaming merchant risk, MCC, and chargeback features.

    Features are extracted sequentially without lookahead bias.
    """
    _guard_output(output_file, overwrite)
    df = _load_transaction_dataframe(input_file)

    tracker = MerchantTracker(
        config=MerchantTrackerConfig(
            window_seconds=window_seconds,
            chargeback_rate_threshold=chargeback_rate_threshold,
            min_chargeback_count=min_chargeback_count,
            bust_out_zscore_threshold=bust_out_zscore_threshold,
            min_distinct_cards_for_testing=min_distinct_cards_for_testing,
        )
    )
    extractor = MerchantFeatureExtractor(tracker=tracker)

    records: list[dict[str, Any]] = [
        {str(k): v for k, v in r.items()} for r in df.to_dict(orient="records")
    ]
    extracted_features = extractor.extract_batch(records, mutate_tracker=True)

    features_df = pd.DataFrame(extracted_features)
    enriched_df = pd.concat([df.reset_index(drop=True), features_df.reset_index(drop=True)], axis=1)

    fmt = output_format.lower().strip()
    if fmt == "json" or output_file.suffix.lower() == ".json":
        _atomic_write_text(enriched_df.to_json(orient="records", indent=2) + "\n", output_file)
    else:
        _atomic_write_csv(enriched_df, output_file)

    feature_count = len(extracted_features[0]) if extracted_features else 0
    typer.echo(
        f"Successfully enriched {len(enriched_df)} transactions with {feature_count} "
        f"merchant features -> {output_file}"
    )


@app.command("tenant-list")
def tenant_list(
    registry_file: Annotated[
        Path | None,
        typer.Option(
            "--registry-file",
            "-r",
            help="Optional path to serialized tenant registry JSON file.",
        ),
    ] = None,
    tier: Annotated[
        str | None,
        typer.Option(
            "--tier",
            help="Filter tenants by tier: 'free', 'standard', 'premium', 'enterprise'.",
        ),
    ] = None,
    status: Annotated[
        str | None,
        typer.Option(
            "--status",
            help="Filter tenants by status: 'active', 'suspended', 'deprecated'.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """List registered tenant partitions and their operational configuration."""
    registry = TenantRegistry()
    if registry_file is not None:
        if not registry_file.is_file():
            _abort(f"Tenant registry file not found: {registry_file}")
        try:
            raw = registry_file.read_text(encoding="utf-8")
            registry = TenantRegistry.import_manifest(json.loads(raw))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
            TenantError,
        ) as exc:
            _abort(f"Failed to load tenant registry from {registry_file}: {exc}")

    tenants = registry.list_tenants()
    if tier is not None:
        tenants = [t for t in tenants if t.tier.value.lower() == tier.lower()]
    if status is not None:
        tenants = [t for t in tenants if t.status.value.lower() == status.lower()]

    rows = [
        {
            "tenant_id": t.tenant_id,
            "tier": t.tier.value,
            "status": t.status.value,
            "is_active": t.is_active,
            "rate_limit_rpm": t.rate_limit_rpm,
            "decline_threshold": t.risk_profile.decline_threshold,
            "challenge_threshold": t.risk_profile.challenge_threshold,
            "review_threshold": t.risk_profile.review_threshold,
            "tags": list(t.tags),
        }
        for t in tenants
    ]

    payload = {
        "total_count": len(rows),
        "tenants": rows,
    }

    if output_format.lower() == "table":
        headers = ["Tenant ID", "Tier", "Status", "Rate Limit", "Decline", "Review"]
        col_w = [18, 12, 12, 12, 10, 10]
        header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_w, strict=True))
        divider = "-+-".join("-" * w for w in col_w)
        typer.echo(header_line)
        typer.echo(divider)
        for r in rows:
            line = " | ".join(
                [
                    str(r["tenant_id"])[:18].ljust(18),
                    str(r["tier"])[:12].ljust(12),
                    str(r["status"])[:12].ljust(12),
                    str(r["rate_limit_rpm"]).ljust(12),
                    f"{r['decline_threshold']:.2f}".ljust(10),
                    f"{r['review_threshold']:.2f}".ljust(10),
                ]
            )
            typer.echo(line)
        typer.echo(f"\nTotal: {len(rows)} tenant(s)")
    else:
        typer.echo(json.dumps(payload, indent=2))


@app.command("tenant-validate")
def tenant_validate(
    manifest_file: Annotated[
        Path,
        typer.Option(
            "--manifest-file",
            "-m",
            help="Path to tenant JSON manifest file to validate.",
        ),
    ],
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Enforce strict validation (require at least one tag and custom thresholds).",
        ),
    ] = False,
) -> None:
    """Validate tenant definition or registry manifest file for semantic correctness."""
    if not manifest_file.is_file():
        _abort(f"Manifest file not found: {manifest_file}")

    try:
        raw = manifest_file.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Failed to read JSON manifest {manifest_file}: {exc}")

    tenant_items: list[dict[str, Any]] = []
    if isinstance(data, list):
        tenant_items = data
    elif isinstance(data, dict):
        if "tenants" in data and isinstance(data["tenants"], list):
            tenant_items = data["tenants"]
        else:
            tenant_items = [data]
    else:
        _abort("Manifest root must be an object or a list of tenant objects.")

    errors: list[str] = []
    validated_count = 0

    for idx, item in enumerate(tenant_items):
        tid = item.get("tenant_id", f"<index {idx}>")
        try:
            rp_dict = item.get("risk_profile", {})
            risk_profile = TenantRiskProfile(
                decline_threshold=float(rp_dict.get("decline_threshold", 0.85)),
                challenge_threshold=float(rp_dict.get("challenge_threshold", 0.60)),
                review_threshold=float(rp_dict.get("review_threshold", 0.35)),
                max_amount_per_tx=rp_dict.get("max_amount_per_tx"),
                velocity_tx_limit_1h=rp_dict.get("velocity_tx_limit_1h"),
                chargeback_rate_limit=float(rp_dict.get("chargeback_rate_limit", 0.015)),
                rule_inheritance_mode=RuleInheritanceMode(
                    rp_dict.get("rule_inheritance_mode", "inherit_and_override")
                ),
            )
            ctx = TenantContext(
                tenant_id=str(item.get("tenant_id", "")),
                tier=TenantTier(item.get("tier", "standard")),
                status=TenantStatus(item.get("status", "active")),
                risk_profile=risk_profile,
                rate_limit_rpm=int(item.get("rate_limit_rpm", 1000)),
                tags=tuple(item.get("tags", ())),
            )
            if strict and not ctx.tags:
                errors.append(f"Tenant '{tid}': Strict mode requires at least one tag.")
            validated_count += 1
        except (ValueError, TypeError, KeyError, TenantError) as exc:
            errors.append(f"Tenant '{tid}': {exc}")

    report = {
        "file": str(manifest_file),
        "total_evaluated": len(tenant_items),
        "valid_count": validated_count - len(errors),
        "status": "VALID" if not errors else "INVALID",
        "errors": errors,
    }
    typer.echo(json.dumps(report, indent=2))
    if errors:
        raise typer.Exit(code=2)


@app.command("tenant-eval")
def tenant_eval(
    input_file: Annotated[
        Path,
        typer.Option(
            "--input-file",
            "-i",
            help="Input CSV or JSON file containing transactions to evaluate.",
        ),
    ],
    tenant_id: Annotated[
        str,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Target tenant ID whose policy partition and thresholds apply.",
        ),
    ] = "default",
    registry_file: Annotated[
        Path | None,
        typer.Option(
            "--registry-file",
            "-r",
            help="Optional path to serialized tenant registry JSON file.",
        ),
    ] = None,
    model_path: Annotated[
        Path | None,
        typer.Option(
            "--model-path",
            "-m",
            help="Optional directory containing trained FraudModel.",
        ),
    ] = None,
    output_file: Annotated[
        Path | None,
        typer.Option(
            "--output-file",
            "-o",
            help="Optional output destination file to write scored batch with tenant decisions.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite",
            help="Overwrite output file if it exists.",
        ),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Evaluate a batch of transactions under a specific tenant's policy partition."""
    if output_file is not None:
        _guard_output(output_file, overwrite)

    registry = TenantRegistry()
    if registry_file is not None:
        if not registry_file.is_file():
            _abort(f"Tenant registry file not found: {registry_file}")
        try:
            raw = registry_file.read_text(encoding="utf-8")
            registry = TenantRegistry.import_manifest(json.loads(raw))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
            TenantError,
        ) as exc:
            _abort(f"Failed to load tenant registry from {registry_file}: {exc}")

    try:
        tenant_ctx = registry.get(tenant_id)
        tenant_ctx.check_active()
    except TenantError as exc:
        _abort(f"Tenant resolution error: {exc}")

    df = _load_transaction_dataframe(input_file)
    model: FraudModel | None = None
    if model_path is not None:
        try:
            model = load_model(model_path)
        except (OSError, ValueError, RuntimeError, ModelArtifactError) as exc:
            _abort(f"Failed to load model from {model_path}: {exc}")

    features = df.copy()
    feature_cols = [c for c in features.columns if c not in ("Class", "is_fraud", "target")]
    features_subset = features[feature_cols]

    if model is not None:
        scores = model.predict_probabilities(features_subset)
    else:
        amount_col = (
            features_subset["Amount"]
            if "Amount" in features_subset.columns
            else pd.Series(0.0, index=features_subset.index)
        )
        amounts = pd.to_numeric(amount_col, errors="coerce").fillna(0.0)
        scores = np.clip(amounts.to_numpy(dtype=float) / 1000.0, 0.05, 0.95)

    rp = tenant_ctx.risk_profile
    decisions: list[str] = []
    actions: dict[str, int] = {"ALLOW": 0, "CHALLENGE": 0, "REVIEW": 0, "DENY": 0}

    for score in scores:
        if score >= rp.decline_threshold:
            decision = "DENY"
        elif score >= rp.challenge_threshold:
            decision = "CHALLENGE"
        elif score >= rp.review_threshold:
            decision = "REVIEW"
        else:
            decision = "ALLOW"
        decisions.append(decision)
        actions[decision] = actions.get(decision, 0) + 1

    df_result = df.copy()
    df_result["tenant_id"] = tenant_ctx.tenant_id
    df_result["fraud_score"] = scores
    df_result["decision"] = decisions

    if output_file is not None:
        fmt = output_file.suffix.lower()
        if fmt == ".json":
            _atomic_write_text(df_result.to_json(orient="records", indent=2) + "\n", output_file)
        else:
            _atomic_write_csv(df_result, output_file)

    summary = {
        "tenant_id": tenant_ctx.tenant_id,
        "tenant_tier": tenant_ctx.tier.value,
        "status": tenant_ctx.status.value,
        "total_evaluated": len(df),
        "thresholds": {
            "decline": rp.decline_threshold,
            "challenge": rp.challenge_threshold,
            "review": rp.review_threshold,
        },
        "decisions": actions,
        "fraud_rate_detected": float(np.mean([1 if d == "DENY" else 0 for d in decisions])),
    }

    if output_format.lower() == "table":
        typer.echo(f"Tenant Policy Evaluation: {tenant_ctx.tenant_id} ({tenant_ctx.tier.value})")
        typer.echo("=" * 45)
        typer.echo(f"Total Transactions: {len(df)}")
        typer.echo(f"ALLOW:              {actions['ALLOW']}")
        typer.echo(f"REVIEW:             {actions['REVIEW']}")
        typer.echo(f"CHALLENGE:          {actions['CHALLENGE']}")
        typer.echo(f"DENY:               {actions['DENY']}")
        typer.echo(f"Detected Fraud Rate:{summary['fraud_rate_detected']:.2%}")
    else:
        typer.echo(json.dumps(summary, indent=2))


@app.command("webhook-list")
def webhook_list(
    manifest_file: Annotated[
        Path | None,
        typer.Option(
            "--manifest-file",
            "-m",
            help="Optional path to serialized webhook subscription registry manifest JSON.",
        ),
    ] = None,
    tenant_id: Annotated[
        str | None,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Optional tenant filter for webhook subscriptions.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """List registered webhook notification subscriptions and dispatch targets."""
    registry = SubscriptionRegistry()
    if manifest_file is not None:
        if not manifest_file.is_file():
            _abort(f"Webhook manifest file not found: {manifest_file}")
        try:
            raw = manifest_file.read_text(encoding="utf-8")
            registry = SubscriptionRegistry.import_manifest(json.loads(raw))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
            EventError,
        ) as exc:
            _abort(f"Failed to load webhook registry from {manifest_file}: {exc}")

    subs = registry.list_subscriptions(tenant_id=tenant_id)
    rows = [
        {
            "subscription_id": s.subscription_id,
            "tenant_id": s.tenant_id,
            "target_url": s.target_url,
            "is_active": s.is_active,
            "max_retries": s.max_retries,
            "timeout_seconds": s.timeout_seconds,
            "subscribed_events": [e.value for e in s.subscribed_events],
            "created_at": s.created_at,
        }
        for s in subs
    ]

    payload = {
        "total_count": len(rows),
        "subscriptions": rows,
    }

    if output_format.lower() == "table":
        headers = ["Subscription ID", "Tenant ID", "Target URL", "Active", "Retries"]
        col_w = [18, 12, 30, 8, 8]
        header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_w, strict=True))
        divider = "-+-".join("-" * w for w in col_w)
        typer.echo(header_line)
        typer.echo(divider)
        for r in rows:
            line = " | ".join(
                [
                    str(r["subscription_id"])[:18].ljust(18),
                    str(r["tenant_id"])[:12].ljust(12),
                    str(r["target_url"])[:30].ljust(30),
                    str(r["is_active"]).ljust(8),
                    str(r["max_retries"]).ljust(8),
                ]
            )
            typer.echo(line)
        typer.echo(f"\nTotal: {len(rows)} subscription(s)")
    else:
        typer.echo(json.dumps(payload, indent=2))


@app.command("webhook-test")
def webhook_test(
    target_url: Annotated[
        str,
        typer.Option(
            "--target-url",
            "-u",
            help="Target HTTP/HTTPS webhook receiver URL.",
        ),
    ],
    secret: Annotated[
        str | None,
        typer.Option(
            "--secret",
            "-s",
            help="Shared HMAC-SHA256 signature secret (minimum 16 characters).",
        ),
    ] = None,
    tenant_id: Annotated[
        str,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Tenant identifier context for the simulated event.",
        ),
    ] = "default",
    event_type: Annotated[
        str,
        typer.Option(
            "--event-type",
            "-e",
            help="Domain event type to simulate (e.g. fraud.transaction.scored).",
        ),
    ] = EventType.TRANSACTION_SCORED.value,
    timeout_seconds: Annotated[
        float,
        typer.Option(
            "--timeout",
            help="HTTP connection and read timeout in seconds.",
        ),
    ] = 5.0,
) -> None:
    """Send a signed test notification payload to a webhook destination."""
    try:
        ev_type = EventType(event_type)
    except ValueError:
        _abort(f"Unknown event type: '{event_type}'. Valid types: {[e.value for e in EventType]}")

    token = secret or f"test_secret_{uuid4().hex}"
    try:
        sub = WebhookSubscription(
            tenant_id=tenant_id,
            target_url=target_url,
            secret_token=token,
            subscribed_events=(ev_type,),
            timeout_seconds=timeout_seconds,
            max_retries=1,
        )
    except EventError as exc:
        _abort(f"Invalid webhook subscription configuration: {exc}")

    event = FraudDomainEvent(
        event_type=ev_type,
        tenant_id=tenant_id,
        payload={"ping": "test", "simulated": True, "timestamp": time.time()},
    )

    config = DispatchConfig(
        max_retries=1,
        initial_backoff_seconds=0.1,
        http_timeout_seconds=timeout_seconds,
    )
    dispatcher = WebhookDispatcher(config=config)
    result = dispatcher.dispatch(sub, event)

    result_payload = {
        "delivery_id": result.delivery_id,
        "subscription_id": result.subscription_id,
        "status": result.status.value,
        "status_code": result.status_code,
        "attempt_count": result.attempt_count,
        "duration_seconds": round(result.duration_seconds, 4),
        "error_message": result.error_message,
    }
    typer.echo(json.dumps(result_payload, indent=2))

    if result.status != EventDeliveryStatus.DELIVERED:
        raise typer.Exit(code=1)


@app.command("webhook-replay-dlq")
def webhook_replay_dlq(
    dlq_file: Annotated[
        Path,
        typer.Option(
            "--dlq-file",
            "-d",
            help="Path to serialized Dead Letter Queue JSON file.",
        ),
    ],
    target_url: Annotated[
        str | None,
        typer.Option(
            "--target-url",
            "-u",
            help="Optional override endpoint URL for replayed notifications.",
        ),
    ] = None,
    tenant_id: Annotated[
        str | None,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Optional tenant filter for dead-letter records.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Inspect matching failed records without performing network delivery.",
        ),
    ] = False,
) -> None:
    """Replay undeliverable webhook events from a dead letter queue file."""
    if not dlq_file.is_file():
        _abort(f"DLQ file not found: {dlq_file}")

    try:
        raw_data = json.loads(dlq_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Failed to read DLQ file {dlq_file}: {exc}")

    if "records" not in raw_data or not isinstance(raw_data["records"], list):
        _abort(f"Invalid DLQ file structure: expected top-level 'records' array in {dlq_file}")

    records_data = raw_data["records"]

    records: list[DeadLetterRecord] = []
    for item in records_data:
        try:
            records.append(DeadLetterRecord.from_dict(item))
        except EventError as exc:
            _abort(f"Corrupted dead-letter record in {dlq_file}: {exc}")

    if tenant_id is not None:
        records = [r for r in records if r.event.tenant_id == tenant_id]

    replayed = 0
    succeeded = 0
    failed = 0

    if not dry_run:
        dispatcher = WebhookDispatcher()
        for rec in records:
            dest_url = target_url or rec.target_url
            sub = WebhookSubscription(
                subscription_id=rec.subscription_id,
                tenant_id=rec.event.tenant_id,
                target_url=dest_url,
                secret_token=uuid4().hex,
                subscribed_events=(rec.event.event_type,),
                max_retries=1,
            )
            replayed += 1
            res = dispatcher.dispatch(sub, rec.event)
            if res.status == EventDeliveryStatus.DELIVERED:
                succeeded += 1
            else:
                failed += 1

    summary = {
        "dlq_file": str(dlq_file),
        "total_matched": len(records),
        "dry_run": dry_run,
        "replayed_count": replayed,
        "succeeded_count": succeeded,
        "failed_count": failed,
    }
    typer.echo(json.dumps(summary, indent=2))


@app.command("challenge-create")
def challenge_create(
    transaction_id: Annotated[
        str,
        typer.Option(
            "--transaction-id",
            "-x",
            help="Unique transaction ID requiring step-up challenge.",
        ),
    ],
    user_id: Annotated[
        str,
        typer.Option(
            "--user-id",
            "-u",
            help="User identifier associated with the transaction.",
        ),
    ],
    destination: Annotated[
        str,
        typer.Option(
            "--destination",
            "-d",
            help="Destination phone number or email address for OTP delivery.",
        ),
    ],
    tenant_id: Annotated[
        str,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Tenant identifier.",
        ),
    ] = "default",
    method: Annotated[
        str,
        typer.Option(
            "--method",
            "-m",
            help="Challenge method (sms_otp, email_otp, totp, biometric_push).",
        ),
    ] = "sms_otp",
    ttl_seconds: Annotated[
        int,
        typer.Option(
            "--ttl-seconds",
            help="Challenge session lifetime in seconds.",
        ),
    ] = 300,
    store_file: Annotated[
        Path | None,
        typer.Option(
            "--store-file",
            "-s",
            help="Optional path to persistent JSON file to append session record.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Issue a new step-up authentication challenge for a friction decision."""
    try:
        method_enum = ChallengeMethod(method)
    except ValueError:
        valid_opts = [m.value for m in ChallengeMethod]
        _abort(f"Invalid challenge method '{method}'. Valid options: {valid_opts}")

    policy = ChallengePolicy(default_ttl_seconds=ttl_seconds)
    manager = ChallengeManager(policy=policy)

    try:
        session, raw_token = manager.create_challenge(
            transaction_id=transaction_id,
            user_id=user_id,
            tenant_id=tenant_id,
            destination=destination,
            method=method_enum,
        )
    except (ChallengeError, ValueError) as exc:
        _abort(f"Failed to create challenge: {exc}")

    if store_file is not None:
        try:
            records: list[dict[str, Any]] = []
            if store_file.is_file():
                raw = store_file.read_text(encoding="utf-8")
                records = json.loads(raw) if raw.strip() else []
                if not isinstance(records, list):
                    records = []
            records.append(session.to_dict())
            _atomic_write_text(json.dumps(records, indent=2), store_file)
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to persist challenge session to store file: {exc}")

    output_data = {
        "challenge_id": session.challenge_id,
        "transaction_id": session.transaction_id,
        "user_id": session.user_id,
        "tenant_id": session.tenant_id,
        "method": session.method.value,
        "target_masked": session.target_masked,
        "status": session.status.value,
        "raw_token": raw_token,
        "expires_at": session.expires_at,
        "created_at": session.created_at,
    }

    if output_format.lower() == "table":
        typer.echo(f"Challenge ID:    {output_data['challenge_id']}")
        typer.echo(f"Transaction ID:  {output_data['transaction_id']}")
        typer.echo(f"User ID:         {output_data['user_id']}")
        typer.echo(f"Tenant ID:       {output_data['tenant_id']}")
        typer.echo(f"Method:          {output_data['method']}")
        typer.echo(f"Target Masked:   {output_data['target_masked']}")
        typer.echo(f"Status:          {output_data['status']}")
        typer.echo(f"Issued OTP:      {output_data['raw_token']}")
        typer.echo(f"Expires At:      {output_data['expires_at']}")
    else:
        typer.echo(json.dumps(output_data, indent=2))


@app.command("challenge-verify")
def challenge_verify(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing challenge session records.",
        ),
    ],
    challenge_id: Annotated[
        str,
        typer.Option(
            "--challenge-id",
            "-c",
            help="Challenge ID to verify.",
        ),
    ],
    token: Annotated[
        str,
        typer.Option(
            "--token",
            help="Candidate token entered by the user.",
        ),
    ],
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Verify an entered OTP token against a stored challenge session."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of session objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    matching_idx = None
    target_session = None
    for idx, item in enumerate(records):
        if isinstance(item, dict) and item.get("challenge_id") == challenge_id:
            matching_idx = idx
            target_session = ChallengeSession.from_dict(item)
            break

    if target_session is None or matching_idx is None:
        _abort(f"Challenge session '{challenge_id}' not found in store file.")

    store = ChallengeStore()
    store.put(target_session)
    manager = ChallengeManager(store=store)

    success = False
    error_msg = None
    try:
        updated_session = manager.verify_challenge(challenge_id, token)
        success = True
        records[matching_idx] = updated_session.to_dict()
        _atomic_write_text(json.dumps(records, indent=2), store_file)
    except ChallengeError as exc:
        records[matching_idx] = target_session.to_dict()
        with contextlib.suppress(OSError):
            _atomic_write_text(json.dumps(records, indent=2), store_file)
        error_msg = str(exc)

    summary = {
        "challenge_id": challenge_id,
        "verified": success,
        "status": target_session.status.value,
        "attempts_count": target_session.attempts_count,
        "max_attempts": target_session.max_attempts,
        "error": error_msg,
    }

    if output_format.lower() == "table":
        typer.echo(f"Challenge ID:  {summary['challenge_id']}")
        typer.echo(f"Verified:      {summary['verified']}")
        typer.echo(f"Status:        {summary['status']}")
        typer.echo(f"Attempts:      {summary['attempts_count']}/{summary['max_attempts']}")
        if error_msg:
            typer.echo(f"Error:         {error_msg}")
    else:
        typer.echo(json.dumps(summary, indent=2))

    if not success:
        raise typer.Exit(code=1)


@app.command("challenge-inspect")
def challenge_inspect(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing challenge session records.",
        ),
    ],
    challenge_id: Annotated[
        str | None,
        typer.Option(
            "--challenge-id",
            "-c",
            help="Specific challenge ID to inspect.",
        ),
    ] = None,
    tenant_id: Annotated[
        str | None,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Filter by tenant ID.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Inspect stored challenge sessions from a session store file."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of session objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    matched: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        if challenge_id and item.get("challenge_id") != challenge_id:
            continue
        if tenant_id and item.get("tenant_id") != tenant_id:
            continue
        matched.append(item)

    if challenge_id and not matched:
        _abort(f"Challenge session '{challenge_id}' not found.")

    if output_format.lower() == "table":
        if not matched:
            typer.echo("No challenge sessions found.")
            return
        header = (
            f"{'CHALLENGE ID':<36}  {'TENANT':<12}  {'USER':<12}  "
            f"{'METHOD':<10}  {'STATUS':<10}  {'ATTEMPTS':<8}"
        )
        typer.echo(header)
        typer.echo("-" * len(header))
        for m in matched:
            att = f"{m.get('attempts_count', 0)}/{m.get('max_attempts', 3)}"
            typer.echo(
                f"{m.get('challenge_id', ''):<36}  {m.get('tenant_id', ''):<12}  "
                f"{m.get('user_id', ''):<12}  {m.get('method', ''):<10}  "
                f"{m.get('status', ''):<10}  {att}"
            )
    else:
        typer.echo(json.dumps({"total_count": len(matched), "challenges": matched}, indent=2))


@app.command("case-create")
def case_create(
    transaction_id: Annotated[
        str,
        typer.Option(
            "--transaction-id",
            "-x",
            help="Transaction identifier to investigate.",
        ),
    ],
    amount: Annotated[
        float,
        typer.Option(
            "--amount",
            "-a",
            help="Transaction amount.",
        ),
    ] = 0.0,
    currency: Annotated[
        str,
        typer.Option(
            "--currency",
            "-c",
            help="Transaction currency (e.g. USD, EUR).",
        ),
    ] = "USD",
    fraud_score: Annotated[
        float,
        typer.Option(
            "--fraud-score",
            help="Model predicted fraud probability (0.0 to 1.0).",
        ),
    ] = 0.0,
    tenant_id: Annotated[
        str,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Tenant identifier.",
        ),
    ] = "default",
    priority: Annotated[
        str | None,
        typer.Option(
            "--priority",
            "-p",
            help="Case priority (low, medium, high, critical).",
        ),
    ] = None,
    sla_hours: Annotated[
        float,
        typer.Option(
            "--sla-hours",
            help="SLA deadline in hours.",
        ),
    ] = 24.0,
    analyst: Annotated[
        str | None,
        typer.Option(
            "--assign",
            "-u",
            help="Analyst identifier to assign.",
        ),
    ] = None,
    store_file: Annotated[
        Path | None,
        typer.Option(
            "--store-file",
            "-s",
            help="Optional path to persistent JSON file to append case record.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Create a new fraud investigation case."""
    prio_enum = None
    if priority:
        try:
            prio_enum = CasePriority(priority)
        except ValueError:
            valid_opts = [p.value for p in CasePriority]
            _abort(f"Invalid case priority '{priority}'. Valid options: {valid_opts}")

    store = CaseStore()
    manager = CaseManager(store=store)

    try:
        case = manager.create_case(
            transaction_id=transaction_id,
            fraud_score=fraud_score,
            amount=amount,
            currency=currency,
            tenant_id=tenant_id,
            priority=prio_enum,
            sla_deadline_hours=sla_hours,
            auto_assign=analyst,
        )
    except CaseError as exc:
        _abort(f"Failed to create case: {exc}")

    if store_file is not None:
        try:
            records: list[dict[str, Any]] = []
            if store_file.is_file():
                raw = store_file.read_text(encoding="utf-8")
                records = json.loads(raw) if raw.strip() else []
                if not isinstance(records, list):
                    records = []
            records.append(case.to_dict())
            _atomic_write_text(json.dumps(records, indent=2), store_file)
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to persist case to store file: {exc}")

    if output_format.lower() == "table":
        typer.echo(f"Case ID:        {case.case_id}")
        typer.echo(f"Transaction ID: {case.transaction_id}")
        typer.echo(f"Tenant ID:      {case.tenant_id}")
        typer.echo(f"Status:         {case.status.value}")
        typer.echo(f"Priority:       {case.priority.value}")
        typer.echo(f"Amount:         {case.amount} {case.currency}")
        typer.echo(f"Fraud Score:    {case.fraud_score}")
        typer.echo(f"Assigned To:    {case.assigned_analyst or 'Unassigned'}")
        typer.echo(f"SLA Deadline:   {case.sla_expires_at}")
    else:
        typer.echo(json.dumps(case.to_dict(), indent=2))


@app.command("case-list")
def case_list(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing case records.",
        ),
    ],
    tenant_id: Annotated[
        str | None,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Filter by tenant ID.",
        ),
    ] = None,
    status: Annotated[
        str | None,
        typer.Option(
            "--status",
            help="Filter by case status.",
        ),
    ] = None,
    priority: Annotated[
        str | None,
        typer.Option(
            "--priority",
            "-p",
            help="Filter by case priority.",
        ),
    ] = None,
    analyst: Annotated[
        str | None,
        typer.Option(
            "--analyst",
            "-u",
            help="Filter by assigned analyst.",
        ),
    ] = None,
    sla_breached_only: Annotated[
        bool,
        typer.Option(
            "--sla-breached-only",
            help="Filter to show only SLA breached cases.",
        ),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """List stored fraud cases with optional multi-criteria filters."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of case objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    matched: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        if tenant_id and item.get("tenant_id") != tenant_id:
            continue
        if status and str(item.get("status", "")).upper() != status.upper():
            continue
        if priority and str(item.get("priority", "")).upper() != priority.upper():
            continue
        if analyst and item.get("assigned_analyst") != analyst:
            continue
        if sla_breached_only and not item.get("is_sla_breached"):
            continue
        matched.append(item)

    if output_format.lower() == "table":
        if not matched:
            typer.echo("No fraud cases found.")
            return
        header = (
            f"{'CASE ID':<18}  {'TENANT':<12}  {'PRIORITY':<10}  "
            f"{'STATUS':<14}  {'AMOUNT':<10}  {'ANALYST':<14}  {'BREACHED':<8}"
        )
        typer.echo(header)
        typer.echo("-" * len(header))
        for m in matched:
            c_id = str(m.get("case_id", ""))
            t_id = str(m.get("tenant_id", ""))
            p_val = str(m.get("priority", ""))
            s_val = str(m.get("status", ""))
            amt = f"{m.get('amount', 0.0):.2f}"
            ans = str(m.get("assigned_analyst") or "None")
            br = "YES" if m.get("is_sla_breached") else "NO"
            typer.echo(
                f"{c_id:<18}  {t_id:<12}  {p_val:<10}  {s_val:<14}  {amt:<10}  {ans:<14}  {br:<8}"
            )
    else:
        typer.echo(json.dumps({"total_count": len(matched), "cases": matched}, indent=2))


@app.command("case-inspect")
def case_inspect(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing case records.",
        ),
    ],
    case_id: Annotated[
        str,
        typer.Option(
            "--case-id",
            "-c",
            help="Case ID to inspect.",
        ),
    ],
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Inspect full details, notes, and audit history of a fraud case."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of case objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    target: dict[str, Any] | None = None
    for item in records:
        if isinstance(item, dict) and item.get("case_id") == case_id:
            target = item
            break

    if target is None:
        _abort(f"Case '{case_id}' not found in store file.")

    if output_format.lower() == "table":
        typer.echo(f"Case ID:        {target.get('case_id')}")
        typer.echo(f"Transaction ID: {target.get('transaction_id')}")
        typer.echo(f"Tenant ID:      {target.get('tenant_id')}")
        typer.echo(f"Status:         {target.get('status')}")
        typer.echo(f"Priority:       {target.get('priority')}")
        typer.echo(f"Disposition:    {target.get('disposition')}")
        typer.echo(f"Amount:         {target.get('amount')} {target.get('currency')}")
        typer.echo(f"Fraud Score:    {target.get('fraud_score')}")
        typer.echo(f"Assigned To:    {target.get('assigned_analyst') or 'Unassigned'}")
        typer.echo(f"SLA Breached:   {target.get('is_sla_breached')}")
        typer.echo(f"Notes Count:    {len(target.get('notes') or [])}")
        typer.echo(f"Audit Entries:  {len(target.get('audit_trail') or [])}")
    else:
        typer.echo(json.dumps(target, indent=2))


@app.command("case-resolve")
def case_resolve(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing case records.",
        ),
    ],
    case_id: Annotated[
        str,
        typer.Option(
            "--case-id",
            "-c",
            help="Case ID to resolve.",
        ),
    ],
    disposition: Annotated[
        str,
        typer.Option(
            "--disposition",
            "-d",
            help="Resolution disposition (confirmed_fraud, false_positive, etc.).",
        ),
    ],
    actor: Annotated[
        str,
        typer.Option(
            "--actor",
            help="Analyst or system resolving the case.",
        ),
    ] = "analyst",
    notes: Annotated[
        str,
        typer.Option(
            "--notes",
            "-n",
            help="Resolution explanation notes.",
        ),
    ] = "",
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Resolve an active fraud case with a final disposition and conclusion notes."""
    try:
        disp_enum = CaseDisposition(disposition)
    except ValueError:
        valid_opts = [d.value for d in CaseDisposition if d != CaseDisposition.UNRESOLVED]
        _abort(f"Invalid disposition '{disposition}'. Valid options: {valid_opts}")

    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of case objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    target_idx: int | None = None
    target_case: FraudCase | None = None
    for idx, item in enumerate(records):
        if isinstance(item, dict) and item.get("case_id") == case_id:
            target_idx = idx
            target_case = FraudCase.from_dict(item)
            break

    if target_case is None or target_idx is None:
        _abort(f"Case '{case_id}' not found in store file.")

    store = CaseStore()
    store.put(target_case)
    manager = CaseManager(store=store)

    try:
        resolved = manager.resolve_case(
            case_id,
            disposition=disp_enum,
            actor=actor,
            notes=notes,
        )
        records[target_idx] = resolved.to_dict()
        _atomic_write_text(json.dumps(records, indent=2), store_file)
    except CaseError as exc:
        _abort(f"Failed to resolve case: {exc}")

    if output_format.lower() == "table":
        typer.echo(f"Case ID:     {resolved.case_id}")
        typer.echo(f"Status:      {resolved.status.value}")
        typer.echo(f"Disposition: {resolved.disposition.value}")
        typer.echo(f"Resolved At: {resolved.resolved_at}")
    else:
        typer.echo(json.dumps(resolved.to_dict(), indent=2))


@app.command("case-evidence")
def case_evidence(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing case records.",
        ),
    ],
    case_id: Annotated[
        str,
        typer.Option(
            "--case-id",
            "-c",
            help="Case ID to generate evidence for.",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to write compiled evidence package JSON.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Compile and fingerprint a tamper-evident dispute evidence dossier."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of case objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    target_case: FraudCase | None = None
    for item in records:
        if isinstance(item, dict) and item.get("case_id") == case_id:
            target_case = FraudCase.from_dict(item)
            break

    if target_case is None:
        _abort(f"Case '{case_id}' not found in store file.")

    store = CaseStore()
    store.put(target_case)
    manager = CaseManager(store=store)

    tx_data = {
        "amount": target_case.amount,
        "currency": target_case.currency,
        "transaction_id": target_case.transaction_id,
    }
    pkg = manager.generate_evidence_package(
        case_id=case_id,
        transaction_data=tx_data,
        actor="cli",
    )

    if output is not None:
        _atomic_write_text(json.dumps(pkg.to_dict(), indent=2), output)

    if output_format.lower() == "table":
        typer.echo(f"Package ID:   {pkg.package_id}")
        typer.echo(f"Case ID:      {pkg.case_id}")
        typer.echo(f"Created At:   {pkg.created_at}")
        typer.echo(f"Fingerprint:  {pkg.sha256_fingerprint}")
        typer.echo(f"Integrity:    {pkg.verify_integrity()}")
    else:
        typer.echo(json.dumps(pkg.to_dict(), indent=2))


@app.command("chargeback-ingest")
def chargeback_ingest(
    transaction_id: Annotated[
        str,
        typer.Option(
            "--transaction-id",
            "-x",
            help="Transaction identifier subject to chargeback.",
        ),
    ],
    scheme: Annotated[
        str,
        typer.Option(
            "--scheme",
            help="Card scheme (visa, mastercard, amex, discover).",
        ),
    ],
    reason_code: Annotated[
        str,
        typer.Option(
            "--reason-code",
            "-r",
            help="Card network chargeback reason code.",
        ),
    ],
    amount: Annotated[
        float,
        typer.Option(
            "--amount",
            "-a",
            help="Disputed transaction amount.",
        ),
    ] = 0.0,
    currency: Annotated[
        str,
        typer.Option(
            "--currency",
            "-c",
            help="Transaction currency (e.g. USD, EUR).",
        ),
    ] = "USD",
    tenant_id: Annotated[
        str,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Tenant identifier.",
        ),
    ] = "default",
    scheme_dispute_id: Annotated[
        str | None,
        typer.Option(
            "--scheme-dispute-id",
            help="Scheme or gateway dispute reference.",
        ),
    ] = None,
    deadline: Annotated[
        str | None,
        typer.Option(
            "--deadline",
            help="ISO timestamp representment deadline.",
        ),
    ] = None,
    store_file: Annotated[
        Path | None,
        typer.Option(
            "--store-file",
            "-s",
            help="Optional path to persistent JSON file to append dispute record.",
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Ingest a new card scheme chargeback dispute."""
    try:
        scheme_enum = CardScheme(scheme.lower())
    except ValueError:
        valid_opts = [s.value for s in CardScheme]
        _abort(f"Invalid card scheme '{scheme}'. Valid options: {valid_opts}")

    store = ChargebackStore()
    manager = ChargebackManager(store=store)

    try:
        dispute = manager.ingest_chargeback(
            transaction_id=transaction_id,
            scheme=scheme_enum,
            reason_code=reason_code,
            disputed_amount=amount,
            currency=currency,
            tenant_id=tenant_id,
            scheme_dispute_id=scheme_dispute_id,
            response_deadline=deadline,
        )
    except ChargebackError as exc:
        _abort(f"Failed to ingest chargeback: {exc}")

    if store_file is not None:
        try:
            records: list[dict[str, Any]] = []
            if store_file.is_file():
                raw = store_file.read_text(encoding="utf-8")
                records = json.loads(raw) if raw.strip() else []
                if not isinstance(records, list):
                    records = []
            records.append(dispute.to_dict())
            _atomic_write_text(json.dumps(records, indent=2), store_file)
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to persist chargeback to store file: {exc}")

    if output_format.lower() == "table":
        typer.echo(f"Dispute ID:     {dispute.dispute_id}")
        typer.echo(f"Transaction ID: {dispute.transaction_id}")
        typer.echo(f"Scheme:         {dispute.scheme.value}")
        typer.echo(f"Reason Code:    {dispute.reason_code}")
        typer.echo(f"Category:       {dispute.category.value}")
        typer.echo(f"Stage:          {dispute.stage.value}")
        typer.echo(f"Amount:         {dispute.disputed_amount} {dispute.currency}")
        typer.echo(f"Deadline:       {dispute.response_deadline}")
        typer.echo(f"Winnability:    {dispute.winnability_score:.2f}")
        typer.echo(f"Recommendation: {dispute.recommended_action.value}")
    else:
        typer.echo(json.dumps(dispute.to_dict(), indent=2))


@app.command("chargeback-list")
def chargeback_list(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing dispute records.",
        ),
    ],
    tenant_id: Annotated[
        str | None,
        typer.Option(
            "--tenant-id",
            "-t",
            help="Filter by tenant ID.",
        ),
    ] = None,
    scheme: Annotated[
        str | None,
        typer.Option(
            "--scheme",
            help="Filter by card scheme.",
        ),
    ] = None,
    stage: Annotated[
        str | None,
        typer.Option(
            "--stage",
            help="Filter by chargeback stage.",
        ),
    ] = None,
    category: Annotated[
        str | None,
        typer.Option(
            "--category",
            help="Filter by normalized chargeback category.",
        ),
    ] = None,
    expired_only: Annotated[
        bool,
        typer.Option(
            "--expired-only",
            help="Filter to show only deadline-expired disputes.",
        ),
    ] = False,
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """List stored card scheme disputes with optional multi-criteria filters."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of dispute objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    matched: list[dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        if tenant_id and item.get("tenant_id") != tenant_id:
            continue
        if scheme and str(item.get("scheme", "")).lower() != scheme.lower():
            continue
        if stage and str(item.get("stage", "")).lower() != stage.lower():
            continue
        if category and str(item.get("category", "")).lower() != category.lower():
            continue
        if expired_only and not item.get("is_expired"):
            continue
        matched.append(item)

    if output_format.lower() == "table":
        if not matched:
            typer.echo("No chargeback disputes found.")
            return
        header = (
            f"{'DISPUTE ID':<18}  {'TX ID':<16}  {'SCHEME':<10}  "
            f"{'REASON':<8}  {'STAGE':<18}  {'AMOUNT':<10}  {'WINNABILITY':<11}"
        )
        typer.echo(header)
        typer.echo("-" * len(header))
        for m in matched:
            d_id = str(m.get("dispute_id", ""))
            tx_id = str(m.get("transaction_id", ""))
            sc = str(m.get("scheme", ""))
            rc = str(m.get("reason_code", ""))
            st = str(m.get("stage", ""))
            amt = f"{m.get('disputed_amount', 0.0):.2f}"
            win = f"{m.get('winnability_score', 0.0):.2f}"
            typer.echo(
                f"{d_id:<18}  {tx_id:<16}  {sc:<10}  {rc:<8}  {st:<18}  {amt:<10}  {win:<11}"
            )
    else:
        typer.echo(json.dumps({"total_count": len(matched), "disputes": matched}, indent=2))


@app.command("chargeback-inspect")
def chargeback_inspect(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing dispute records.",
        ),
    ],
    dispute_id: Annotated[
        str,
        typer.Option(
            "--dispute-id",
            "-d",
            help="Dispute ID to inspect.",
        ),
    ],
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Inspect full details, audit trail, and representment readiness of a dispute."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of dispute objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    target: dict[str, Any] | None = None
    for item in records:
        if isinstance(item, dict) and item.get("dispute_id") == dispute_id:
            target = item
            break

    if target is None:
        _abort(f"Dispute '{dispute_id}' not found in store file.")

    if output_format.lower() == "table":
        typer.echo(f"Dispute ID:      {target.get('dispute_id')}")
        typer.echo(f"Transaction ID:  {target.get('transaction_id')}")
        typer.echo(f"Tenant ID:       {target.get('tenant_id')}")
        typer.echo(f"Scheme:          {target.get('scheme')}")
        typer.echo(f"Reason Code:     {target.get('reason_code')}")
        typer.echo(f"Category:        {target.get('category')}")
        typer.echo(f"Stage:           {target.get('stage')}")
        typer.echo(f"Amount:          {target.get('disputed_amount')} {target.get('currency')}")
        typer.echo(f"Filing Date:     {target.get('filing_date')}")
        typer.echo(f"Deadline:        {target.get('response_deadline')}")
        typer.echo(f"Expired:         {target.get('is_expired')}")
        typer.echo(f"Terminal:        {target.get('is_terminal')}")
        typer.echo(f"Liability Shift: {target.get('liability_shift_proven')}")
        typer.echo(f"Winnability:     {target.get('winnability_score')}")
        typer.echo(f"Recommendation:  {target.get('recommended_action')}")
        typer.echo(f"Package ID:      {target.get('representment_package_id') or 'None'}")
        typer.echo(f"Audit Entries:   {len(target.get('audit_trail') or [])}")
    else:
        typer.echo(json.dumps(target, indent=2))


@app.command("chargeback-represent")
def chargeback_represent(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing dispute records.",
        ),
    ],
    dispute_id: Annotated[
        str,
        typer.Option(
            "--dispute-id",
            "-d",
            help="Dispute ID to represent.",
        ),
    ],
    package_id: Annotated[
        str | None,
        typer.Option(
            "--package-id",
            "-p",
            help="Evidence package reference ID.",
        ),
    ] = None,
    evidence_fingerprint: Annotated[
        str | None,
        typer.Option(
            "--fingerprint",
            help="Cryptographic SHA-256 fingerprint of evidence package.",
        ),
    ] = None,
    notes: Annotated[
        str,
        typer.Option(
            "--notes",
            "-n",
            help="Representment defense narrative or notes.",
        ),
    ] = "",
    actor: Annotated[
        str,
        typer.Option(
            "--actor",
            help="Analyst or automated agent submitting representment.",
        ),
    ] = "analyst",
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Submit dispute representment attaching evidence package and cryptographic digest."""
    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of dispute objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    target_idx: int | None = None
    target_dispute: ChargebackDispute | None = None
    for idx, item in enumerate(records):
        if isinstance(item, dict) and item.get("dispute_id") == dispute_id:
            target_idx = idx
            target_dispute = ChargebackDispute.from_dict(item)
            break

    if target_dispute is None or target_idx is None:
        _abort(f"Dispute '{dispute_id}' not found in store file.")

    store = ChargebackStore()
    store.put(target_dispute)
    manager = ChargebackManager(store=store)

    try:
        updated = manager.represent_dispute(
            dispute_id=dispute_id,
            package_id=package_id,
            evidence_fingerprint=evidence_fingerprint,
            notes=notes,
            actor=actor,
        )
        records[target_idx] = updated.to_dict()
        _atomic_write_text(json.dumps(records, indent=2), store_file)
    except ChargebackError as exc:
        _abort(f"Failed to represent dispute: {exc}")

    if output_format.lower() == "table":
        typer.echo(f"Dispute ID:     {updated.dispute_id}")
        typer.echo(f"Stage:          {updated.stage.value}")
        typer.echo(f"Package ID:     {updated.representment_package_id}")
        typer.echo(f"Fingerprint:    {updated.evidence_fingerprint}")
        typer.echo(f"Represented At: {updated.represented_at}")
    else:
        typer.echo(json.dumps(updated.to_dict(), indent=2))


@app.command("chargeback-resolve")
def chargeback_resolve(
    store_file: Annotated[
        Path,
        typer.Option(
            "--store-file",
            "-s",
            help="Path to JSON file containing dispute records.",
        ),
    ],
    dispute_id: Annotated[
        str,
        typer.Option(
            "--dispute-id",
            "-d",
            help="Dispute ID to resolve.",
        ),
    ],
    outcome: Annotated[
        str,
        typer.Option(
            "--outcome",
            "-o",
            help="Resolution outcome: resolved_won, resolved_lost, or accepted_liability.",
        ),
    ],
    actor: Annotated[
        str,
        typer.Option(
            "--actor",
            help="Analyst or system resolving the dispute.",
        ),
    ] = "system",
    notes: Annotated[
        str,
        typer.Option(
            "--notes",
            "-n",
            help="Resolution explanation notes.",
        ),
    ] = "",
    output_format: Annotated[
        str,
        typer.Option(
            "--format",
            "-f",
            help="Output format: 'json' or 'table'.",
        ),
    ] = "json",
) -> None:
    """Finalize dispute with a terminal resolution outcome."""
    try:
        stage_enum = ChargebackStage(outcome.lower())
    except ValueError:
        valid_opts = [
            ChargebackStage.RESOLVED_WON.value,
            ChargebackStage.RESOLVED_LOST.value,
            ChargebackStage.ACCEPTED_LIABILITY.value,
        ]
        _abort(f"Invalid outcome '{outcome}'. Valid options: {valid_opts}")

    if not store_file.is_file():
        _abort(f"Store file not found: {store_file}")

    try:
        raw = store_file.read_text(encoding="utf-8")
        records = json.loads(raw)
        if not isinstance(records, list):
            _abort("Invalid store file format: expected a JSON array of dispute objects.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read store file: {exc}")

    target_idx: int | None = None
    target_dispute: ChargebackDispute | None = None
    for idx, item in enumerate(records):
        if isinstance(item, dict) and item.get("dispute_id") == dispute_id:
            target_idx = idx
            target_dispute = ChargebackDispute.from_dict(item)
            break

    if target_dispute is None or target_idx is None:
        _abort(f"Dispute '{dispute_id}' not found in store file.")

    store = ChargebackStore()
    store.put(target_dispute)
    manager = ChargebackManager(store=store)

    try:
        resolved = manager.resolve_dispute(
            dispute_id=dispute_id,
            outcome=stage_enum,
            actor=actor,
            notes=notes,
        )
        records[target_idx] = resolved.to_dict()
        _atomic_write_text(json.dumps(records, indent=2), store_file)
    except ChargebackError as exc:
        _abort(f"Failed to resolve dispute: {exc}")

    if output_format.lower() == "table":
        typer.echo(f"Dispute ID:  {resolved.dispute_id}")
        typer.echo(f"Stage:       {resolved.stage.value}")
        typer.echo(f"Resolved At: {resolved.resolved_at}")
        typer.echo(f"Terminal:    {resolved.is_terminal}")
    else:
        typer.echo(json.dumps(resolved.to_dict(), indent=2))


# =========================================================================
# Phase 47: Account Takeover (ATO) & Credential Stuffing CLI Commands
# =========================================================================


def _load_ato_state(
    store_file: Path | None,
) -> tuple[AccountProfileTracker, AtoStore]:
    """Load persistent ATO profiles and assessment history from store file."""
    tracker = AccountProfileTracker()
    store = AtoStore()
    if store_file is None or not store_file.exists():
        return tracker, store

    try:
        raw = store_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            _abort("Invalid ATO store file format: expected JSON object with 'profiles'.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read ATO store file: {exc}")

    profiles_data = data.get("profiles", {})
    if isinstance(profiles_data, dict):
        for uid, p_data in profiles_data.items():
            if isinstance(p_data, dict):
                p = AccountProfile.from_dict(p_data)
                tracker._profiles[uid] = p  # noqa: SLF001

    assessments_data = data.get("assessments", [])
    if isinstance(assessments_data, list):
        for a_data in assessments_data:
            if isinstance(a_data, dict):
                a = AtoRiskAssessment.from_dict(a_data)
                store.record_assessment(a)

    return tracker, store


def _save_ato_state(
    store_file: Path | None,
    tracker: AccountProfileTracker,
    store: AtoStore,
) -> None:
    """Save persistent ATO profiles and assessment history to store file."""
    if store_file is None:
        return
    data = {
        "profiles": {uid: p.to_dict() for uid, p in tracker._profiles.items()},  # noqa: SLF001
        "assessments": [a.to_dict() for a in store.list_assessments(limit=1000)],
    }
    _atomic_write_text(json.dumps(data, indent=2), store_file)


def _load_aml_state(
    store_file: Path | None,
) -> tuple[AmlEngine, SarManager, list[AmlTransactionEvent]]:
    """Load persistent AML transactions, alerts, and SAR dossiers from store file."""
    store = AmlStore()
    engine = AmlEngine(store=store)
    for wl_entry in DEFAULT_WATCHLIST_ENTRIES:
        engine.screening_engine.add_entry(wl_entry)
    sar_manager = SarManager(store=store)
    transactions: list[AmlTransactionEvent] = []
    if store_file is None or not store_file.exists():
        return engine, sar_manager, transactions

    try:
        raw = store_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            _abort("Invalid AML store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read AML store file: {exc}")

    for tx_data in data.get("transactions", []):
        if isinstance(tx_data, dict):
            tx = AmlTransactionEvent.from_dict(tx_data)
            transactions.append(tx)
            engine.structuring_detector.record_and_evaluate(tx)
            engine.layering_detector.record_and_evaluate(tx)
            engine.circular_detector.record_and_evaluate(tx)

    for alert_data in data.get("alerts", []):
        if isinstance(alert_data, dict):
            store.record_alert(AmlAlert.from_dict(alert_data))

    for sar_data in data.get("sars", []):
        if isinstance(sar_data, dict):
            store.record_sar(SarDossier.from_dict(sar_data))

    return engine, sar_manager, transactions


def _save_aml_state(
    store_file: Path | None,
    store: AmlStore,
    transactions: list[AmlTransactionEvent],
) -> None:
    """Save persistent AML transactions, alerts, and SAR dossiers to store file."""
    if store_file is None:
        return
    data = {
        "transactions": [tx.to_dict() for tx in transactions[-5000:]],
        "alerts": [alert.to_dict() for alert in store.list_alerts(limit=5000)],
        "sars": [sar.to_dict() for sar in store.list_sars(limit=5000)],
    }
    _atomic_write_text(json.dumps(data, indent=2), store_file)


@app.command("ato-login")
def ato_login(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User identifier."),
    ],
    ip_address: Annotated[
        str,
        typer.Option("--ip-address", "-i", help="Client IP address."),
    ] = "127.0.0.1",
    outcome: Annotated[
        str,
        typer.Option(
            "--outcome", "-o", help="Authentication outcome (success, failed_credentials)."
        ),
    ] = "success",
    device_fingerprint: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Client device fingerprint hash."),
    ] = None,
    latitude: Annotated[
        float | None,
        typer.Option("--latitude", help="Client geolocation latitude."),
    ] = None,
    longitude: Annotated[
        float | None,
        typer.Option("--longitude", help="Client geolocation longitude."),
    ] = None,
    tenant_id: Annotated[
        str,
        typer.Option("--tenant-id", help="Tenant organization partition."),
    ] = "default",
    store_file: Annotated[
        Path | None,
        typer.Option("--store-file", "-s", help="Path to JSON file storing ATO profiles."),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Evaluate an authentication attempt for Account Takeover risk."""
    try:
        outcome_enum = LoginOutcome(outcome.lower())
    except ValueError:
        _abort(f"Invalid outcome '{outcome}'. Expected: success, failed_credentials, failed_mfa.")

    tracker, store = _load_ato_state(store_file)
    engine = AtoEngine(profile_tracker=tracker, store=store, auto_quarantine=True)

    event = LoginEvent(
        user_id=user_id,
        tenant_id=tenant_id,
        ip_address=ip_address,
        outcome=outcome_enum,
        device_fingerprint=device_fingerprint,
        latitude=latitude,
        longitude=longitude,
    )
    assessment = engine.evaluate_attempt(event, action_type="login")
    _save_ato_state(store_file, tracker, store)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID: {assessment.assessment_id}")
        typer.echo(f"User ID:       {assessment.user_id}")
        typer.echo(f"Risk Score:    {assessment.risk_score:.4f}")
        typer.echo(f"Action:        {assessment.recommended_action.value.upper()}")
        typer.echo(
            f"Factors:       {', '.join(f.value for f in assessment.factors_triggered) or 'none'}"
        )
        typer.echo(f"Quarantined:   {assessment.quarantined}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("ato-eval")
def ato_eval(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User identifier."),
    ],
    action_type: Annotated[
        str,
        typer.Option(
            "--action-type", "-a", help="Action type (transaction, transfer, profile_view)."
        ),
    ] = "transaction",
    amount: Annotated[
        float | None,
        typer.Option("--amount", help="Transaction amount if applicable."),
    ] = None,
    ip_address: Annotated[
        str,
        typer.Option("--ip-address", "-i", help="Client IP address."),
    ] = "127.0.0.1",
    device_fingerprint: Annotated[
        str | None,
        typer.Option("--device", "-d", help="Client device fingerprint hash."),
    ] = None,
    latitude: Annotated[
        float | None,
        typer.Option("--latitude", help="Client geolocation latitude."),
    ] = None,
    longitude: Annotated[
        float | None,
        typer.Option("--longitude", help="Client geolocation longitude."),
    ] = None,
    tenant_id: Annotated[
        str,
        typer.Option("--tenant-id", help="Tenant organization partition."),
    ] = "default",
    store_file: Annotated[
        Path | None,
        typer.Option("--store-file", "-s", help="Path to JSON file storing ATO profiles."),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Evaluate an ongoing session action or card transaction for ATO compromise."""
    tracker, store = _load_ato_state(store_file)
    engine = AtoEngine(profile_tracker=tracker, store=store, auto_quarantine=True)

    event = LoginEvent(
        user_id=user_id,
        tenant_id=tenant_id,
        ip_address=ip_address,
        outcome=LoginOutcome.SUCCESS,
        device_fingerprint=device_fingerprint,
        latitude=latitude,
        longitude=longitude,
    )
    assessment = engine.evaluate_attempt(event, action_type=action_type, transaction_amount=amount)
    _save_ato_state(store_file, tracker, store)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID: {assessment.assessment_id}")
        typer.echo(f"User ID:       {assessment.user_id}")
        typer.echo(f"Risk Score:    {assessment.risk_score:.4f}")
        typer.echo(f"Action:        {assessment.recommended_action.value.upper()}")
        typer.echo(
            f"Factors:       {', '.join(f.value for f in assessment.factors_triggered) or 'none'}"
        )
        typer.echo(f"Quarantined:   {assessment.quarantined}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("ato-inspect")
def ato_inspect(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User identifier."),
    ],
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to JSON file storing ATO profiles."),
    ],
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Inspect user baseline account profile, known devices, and quarantine status."""
    tracker, _ = _load_ato_state(store_file)
    profile = tracker.get_or_create_profile(user_id)

    if output_format.lower() == "table":
        typer.echo(f"User ID:        {profile.user_id}")
        typer.echo(f"Known Devices:  {', '.join(sorted(profile.known_devices)) or 'none'}")
        typer.echo(f"Known Locs:     {len(profile.known_locations)} recorded")
        typer.echo(f"Last Known IP:  {profile.last_known_ip or 'none'}")
        typer.echo(f"Quarantined:    {profile.is_quarantined}")
        if profile.is_quarantined:
            typer.echo(f"Reason:         {profile.quarantine_reason}")
        typer.echo(f"Mutations:      {len(profile.mutations)} recorded")
    else:
        typer.echo(json.dumps(profile.to_dict(), indent=2))


@app.command("ato-quarantine")
def ato_quarantine(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User identifier."),
    ],
    reason: Annotated[
        str,
        typer.Option("--reason", "-r", help="Reason for placing account in security quarantine."),
    ],
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to JSON file storing ATO profiles."),
    ],
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Administratively place a user account under security quarantine."""
    tracker, store = _load_ato_state(store_file)
    tracker.quarantine_account(user_id, reason=reason)
    _save_ato_state(store_file, tracker, store)

    if output_format.lower() == "table":
        typer.echo(f"User ID:     {user_id}")
        typer.echo("Status:      QUARANTINED")
        typer.echo(f"Reason:      {reason}")
    else:
        typer.echo(
            json.dumps({"status": "quarantined", "user_id": user_id, "reason": reason}, indent=2)
        )


@app.command("ato-release")
def ato_release(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User identifier."),
    ],
    reason: Annotated[
        str,
        typer.Option("--reason", "-r", help="Reason for releasing account from quarantine."),
    ],
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to JSON file storing ATO profiles."),
    ],
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Administratively release a user account from security quarantine."""
    tracker, store = _load_ato_state(store_file)
    tracker.release_account(user_id, reason=reason)
    _save_ato_state(store_file, tracker, store)

    if output_format.lower() == "table":
        typer.echo(f"User ID:     {user_id}")
        typer.echo("Status:      RELEASED")
        typer.echo(f"Reason:      {reason}")
    else:
        typer.echo(
            json.dumps({"status": "released", "user_id": user_id, "reason": reason}, indent=2)
        )


@app.command("ato-mutation")
def ato_mutation(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User identifier."),
    ],
    mutation_type: Annotated[
        str,
        typer.Option(
            "--type", "-m", help="Mutation type (password_change, email_change, mfa_reset)."
        ),
    ],
    channel: Annotated[
        str,
        typer.Option(
            "--channel", "-c", help="Channel where mutation occurred (web, mobile, support)."
        ),
    ] = "web",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to JSON file storing ATO profiles."),
    ] = Path("ato_store.json"),
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Record a sensitive profile mutation for ATO surveillance."""
    try:
        m_type = AccountMutationType(mutation_type.lower())
    except ValueError:
        _abort(
            f"Invalid mutation type '{mutation_type}'. "
            "Expected: password_change, email_change, mfa_reset."
        )

    tracker, store = _load_ato_state(store_file)
    rec = AccountMutationRecord(mutation_type=m_type, channel=channel)
    tracker.record_mutation(user_id, rec)
    _save_ato_state(store_file, tracker, store)

    if output_format.lower() == "table":
        typer.echo(f"Mutation ID: {rec.mutation_id}")
        typer.echo(f"User ID:     {user_id}")
        typer.echo(f"Type:        {rec.mutation_type.value}")
        typer.echo(f"Channel:     {rec.channel}")
    else:
        typer.echo(json.dumps(rec.to_dict(), indent=2))


@app.command("aml-monitor")
def aml_monitor(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="User or account identifier."),
    ],
    amount: Annotated[
        float,
        typer.Option("--amount", "-a", help="Transaction amount in currency units."),
    ],
    counterparty_id: Annotated[
        str,
        typer.Option("--counterparty-id", "-c", help="Counterparty account or entity ID."),
    ] = "",
    entity_name: Annotated[
        str,
        typer.Option(
            "--entity-name", "-n", help="Legal name of counterparty/entity for screening."
        ),
    ] = "",
    country: Annotated[
        str,
        typer.Option("--country", help="ISO country code (e.g. US, IR, KP, MM)."),
    ] = "US",
    direction: Annotated[
        str,
        typer.Option("--direction", "-d", help="Transaction direction (inbound or outbound)."),
    ] = "outbound",
    currency: Annotated[
        str,
        typer.Option("--currency", help="ISO currency code (e.g. USD, EUR)."),
    ] = "USD",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to AML state JSON file."),
    ] = Path("aml_store.json"),
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Monitor financial transaction for AML typologies, sanctions hits, and corridor risk."""
    direction_normalized = direction.lower()
    if direction_normalized in ("inflow", "inbound", "in"):
        tx_dir = TransactionDirection.INFLOW
    elif direction_normalized in ("outflow", "outbound", "out"):
        tx_dir = TransactionDirection.OUTFLOW
    else:
        _abort(f"Invalid transaction direction '{direction}'. Expected 'inflow' or 'outflow'.")

    engine, _, transactions = _load_aml_state(store_file)
    event = AmlTransactionEvent(
        transaction_id=str(uuid4()),
        user_id=user_id,
        amount=amount,
        counterparty_id=counterparty_id,
        country=country.upper(),
        direction=tx_dir,
        currency=currency.upper(),
    )
    assessment = engine.evaluate_transaction(event, entity_name=entity_name or None)
    transactions.append(event)
    _save_aml_state(store_file, engine.store, transactions)

    if output_format.lower() == "table":
        typer.echo(f"Transaction ID: {assessment.transaction_id}")
        typer.echo(f"User ID:        {assessment.user_id}")
        typer.echo(f"Risk Score:     {assessment.risk_score:.4f}")
        typer.echo(f"Risk Level:     {assessment.risk_level.value}")
        typer.echo(f"Policy Action:  {assessment.recommended_action.value}")
        typs = ", ".join(t.value for t in assessment.triggered_typologies) or "none"
        typer.echo(f"Typologies:     {typs}")
        if assessment.alert:
            typer.echo(f"Alert ID:       {assessment.alert.alert_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("aml-screen")
def aml_screen(
    name: Annotated[
        str,
        typer.Option("--name", "-n", help="Entity or individual name to screen."),
    ],
    threshold: Annotated[
        float,
        typer.Option("--threshold", "-t", help="Fuzzy match similarity threshold [0.0 - 1.0]."),
    ] = 0.85,
    watchlist_file: Annotated[
        Path | None,
        typer.Option(
            "--watchlist-file", "-w", help="Optional JSON file with custom watchlist entries."
        ),
    ] = None,
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Screen entity name against OFAC/PEP watchlists with fuzzy and phonetic matching."""
    screening_engine = WatchlistScreeningEngine()
    if watchlist_file is not None:
        if not watchlist_file.exists():
            _abort(f"Watchlist file not found: {watchlist_file}")
        try:
            raw = watchlist_file.read_text(encoding="utf-8")
            entries_data = json.loads(raw)
            if isinstance(entries_data, list):
                for ed in entries_data:
                    if isinstance(ed, dict):
                        screening_engine.add_entry(WatchlistEntry.from_dict(ed))
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Could not load watchlist file: {exc}")
    else:
        for wl_entry in DEFAULT_WATCHLIST_ENTRIES:
            screening_engine.add_entry(wl_entry)

    matches = screening_engine.screen_entity(name, threshold=threshold)

    if output_format.lower() == "table":
        typer.echo(f"Screening Query: {name}")
        typer.echo(f"Threshold:       {threshold}")
        typer.echo(f"Matches Found:   {len(matches)}")
        if matches:
            typer.echo("-" * 60)
            for m in matches:
                typer.echo(
                    f"[{m.matched_entry.watchlist_type.value.upper()}] {m.matched_entry.name} "
                    f"| Score: {m.similarity_score:.4f} | Method: {m.match_algorithm}"
                )
    else:
        typer.echo(json.dumps([m.to_dict() for m in matches], indent=2))


@app.command("aml-alerts")
def aml_alerts(
    user_id: Annotated[
        str | None,
        typer.Option("--user-id", "-u", help="Filter by user identifier."),
    ] = None,
    typology: Annotated[
        str | None,
        typer.Option("--typology", "-t", help="Filter by AML typology."),
    ] = None,
    risk_level: Annotated[
        str | None,
        typer.Option(
            "--risk-level", "-r", help="Filter by risk level (low, medium, high, critical)."
        ),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum alerts to return."),
    ] = 100,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to AML state JSON file."),
    ] = Path("aml_store.json"),
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Inspect and filter AML detection alerts from store file."""
    typology_enum: AmlTypology | None = None
    if typology:
        try:
            typology_enum = AmlTypology(typology.lower())
        except ValueError:
            _abort(f"Invalid typology '{typology}'.")

    risk_level_enum: AmlRiskLevel | None = None
    if risk_level:
        try:
            risk_level_enum = AmlRiskLevel(risk_level.lower())
        except ValueError:
            _abort(f"Invalid risk level '{risk_level}'.")

    engine, _, _ = _load_aml_state(store_file)
    alerts = engine.store.list_alerts(
        user_id=user_id,
        typology=typology_enum,
        risk_level=risk_level_enum,
        limit=limit,
    )

    if output_format.lower() == "table":
        typer.echo(f"Alerts ({len(alerts)}):")
        for a in alerts:
            typer.echo(
                f"- ID: {a.alert_id} | User: {a.user_id} | Level: {a.risk_level.value.upper()} "
                f"| Typology: {a.typology.value} | Action: {a.recommended_action.value} "
                f"| Score: {a.risk_score:.2f}"
            )
    else:
        typer.echo(json.dumps([a.to_dict() for a in alerts], indent=2))


@app.command("aml-sar-generate")
def aml_sar_generate(
    user_id: Annotated[
        str,
        typer.Option("--user-id", "-u", help="Subject user identifier."),
    ],
    alert_ids: Annotated[
        str,
        typer.Option("--alert-ids", "-a", help="Comma-separated AML alert IDs."),
    ],
    suspect_name: Annotated[
        str,
        typer.Option("--suspect-name", "-n", help="Subject suspect legal name."),
    ] = "",
    narrative: Annotated[
        str,
        typer.Option("--narrative", help="Optional narrative summary or context."),
    ] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to AML state JSON file."),
    ] = Path("aml_store.json"),
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Compile and package a regulatory SAR filing dossier from suspicious alerts."""
    a_ids = [aid.strip() for aid in alert_ids.split(",") if aid.strip()]
    if not a_ids:
        _abort("At least one alert ID must be specified.")

    engine, sar_manager, transactions = _load_aml_state(store_file)
    dossier = sar_manager.generate_sar(
        user_id=user_id,
        alert_ids=a_ids,
        suspect_name=suspect_name,
        narrative_summary=narrative,
    )
    _save_aml_state(store_file, engine.store, transactions)

    if output_format.lower() == "table":
        typer.echo(f"SAR ID:        {dossier.sar_id}")
        typer.echo(f"Filing Status: {dossier.status.value}")
        subj = dossier.suspect_details.get("full_name") or dossier.user_id
        typer.echo(f"Subject:       {subj}")
        typer.echo(f"Alerts Count:  {len(dossier.alert_ids)}")
        typer.echo(f"Narrative:     {dossier.narrative[:120]}...")
    else:
        typer.echo(json.dumps(dossier.to_dict(), indent=2))


@app.command("aml-sar-list")
def aml_sar_list(
    status: Annotated[
        str | None,
        typer.Option(
            "--status",
            help="Filter by SAR filing status (draft, pending_review, approved, filed, rejected).",
        ),
    ] = None,
    user_id: Annotated[
        str | None,
        typer.Option("--user-id", "-u", help="Filter by subject user identifier."),
    ] = None,
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum SAR dossiers to return."),
    ] = 100,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to AML state JSON file."),
    ] = Path("aml_store.json"),
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """List regulatory SAR dossiers filtered by filing status or subject user."""
    status_enum: SarStatus | None = None
    if status:
        try:
            status_enum = SarStatus(status.lower())
        except ValueError:
            _abort(f"Invalid SAR status '{status}'.")

    _, sar_manager, _ = _load_aml_state(store_file)
    sars = sar_manager.list_sars(status=status_enum, user_id=user_id, limit=limit)

    if output_format.lower() == "table":
        typer.echo(f"SAR Dossiers ({len(sars)}):")
        for s in sars:
            subj = s.suspect_details.get("full_name") or s.user_id
            typer.echo(
                f"- ID: {s.sar_id} | Status: {s.status.value.upper()} "
                f"| Subject: {subj} | Alerts: {len(s.alert_ids)}"
            )
    else:
        typer.echo(json.dumps([s.to_dict() for s in sars], indent=2))


@app.command("aml-sar-status")
def aml_sar_status(
    sar_id: Annotated[
        str,
        typer.Option("--sar-id", help="SAR filing dossier ID."),
    ],
    status: Annotated[
        str,
        typer.Option(
            "--status",
            help="New target status (pending_review, approved, filed, rejected).",
        ),
    ],
    reviewer: Annotated[
        str,
        typer.Option("--reviewer", "-r", help="Compliance officer / reviewer identifier."),
    ] = "compliance_officer",
    comment: Annotated[
        str,
        typer.Option("--comment", "-c", help="Status transition review comment."),
    ] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to AML state JSON file."),
    ] = Path("aml_store.json"),
    output_format: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format (table or json)."),
    ] = "table",
) -> None:
    """Update regulatory SAR filing status according to strict compliance lifecycle."""
    try:
        new_status = SarStatus(status.lower())
    except ValueError:
        _abort(f"Invalid SAR status '{status}'.")

    engine, sar_manager, transactions = _load_aml_state(store_file)
    try:
        updated = sar_manager.transition_status(
            sar_id=sar_id,
            new_status=new_status,
            actor=reviewer,
            notes=comment,
        )
    except KeyError:
        _abort(f"SAR dossier '{sar_id}' not found.")
    except (ValueError, RuntimeError) as exc:
        _abort(str(exc))

    _save_aml_state(store_file, engine.store, transactions)

    if output_format.lower() == "table":
        typer.echo(f"SAR ID:        {updated.sar_id}")
        typer.echo(f"New Status:    {updated.status.value}")
        typer.echo(f"Reviewer:      {reviewer}")
        if updated.filing_date:
            typer.echo(f"Filing Date:   {updated.filing_date}")
    else:
        typer.echo(json.dumps(updated.to_dict(), indent=2))


def _load_sif_state(
    store_file: Path | None,
) -> tuple[SyntheticIdentityEngine, SyntheticIdentityStore]:
    """Load persistent identity profiles and assessments from store file."""
    store = SyntheticIdentityStore()
    engine = SyntheticIdentityEngine(store=store)
    if store_file is None or not store_file.exists():
        return engine, store

    try:
        raw = store_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            _abort("Invalid SIF store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read SIF store file: {exc}")

    for p_data in data.get("profiles", []):
        if isinstance(p_data, dict):
            store.add_profile(IdentityProfile.from_dict(p_data))

    for a_data in data.get("assessments", []):
        if isinstance(a_data, dict):
            store.add_assessment(SifAssessment.from_dict(a_data))

    return engine, store


def _save_sif_state(
    store_file: Path | None,
    store: SyntheticIdentityStore,
) -> None:
    """Save persistent identity profiles and assessments to store file."""
    if store_file is None:
        return
    data = {
        "profiles": [p.to_dict() for p in store.list_profiles(limit=5000)],
        "assessments": [a.to_dict() for a in store.list_assessments(limit=5000)],
    }
    _atomic_write_text(json.dumps(data, indent=2), store_file)


@app.command("sif-eval")
def sif_eval(
    ssn: Annotated[str, typer.Option("--ssn", help="Applicant Social Security Number.")],
    first_name: Annotated[str, typer.Option("--first-name", help="Applicant first name.")],
    last_name: Annotated[str, typer.Option("--last-name", help="Applicant last name.")],
    dob: Annotated[str, typer.Option("--dob", help="Date of birth in YYYY-MM-DD format.")],
    address: Annotated[str, typer.Option("--address", help="Residential street address.")],
    phone: Annotated[str, typer.Option("--phone", help="Contact phone number.")],
    email: Annotated[str, typer.Option("--email", help="Contact email address.")],
    applicant_id: Annotated[
        str, typer.Option("--applicant-id", help="Optional applicant ID.")
    ] = "",
    credit_line: Annotated[
        float, typer.Option("--credit-line", help="Requested credit line.")
    ] = 5000.0,
    tenant_id: Annotated[str, typer.Option("--tenant-id", help="Tenant identifier.")] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SIF state JSON file."),
    ] = Path("sif_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate an applicant credit profile for synthetic identity fraud."""
    engine, store = _load_sif_state(store_file)
    aid = applicant_id or f"app_{uuid4().hex[:12]}"
    profile = IdentityProfile(
        applicant_id=aid,
        ssn=ssn,
        first_name=first_name,
        last_name=last_name,
        dob=dob,
        address=address,
        phone=phone,
        email=email,
        credit_line_requested=credit_line,
        tenant_id=tenant_id,
    )
    assessment = engine.evaluate(profile)
    _save_sif_state(store_file, store)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Applicant ID:     {assessment.applicant_id}")
        typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
        typer.echo(f"Risk Level:       {assessment.risk_level.value}")
        typer.echo(f"Policy Action:    {assessment.action.value}")
        anoms = ", ".join(a.value for a in assessment.triggered_anomalies) or "none"
        typer.echo(f"Anomalies:        {anoms}")
        if assessment.ssn_validation:
            typer.echo(f"SSN Status:       {assessment.ssn_validation.status.value}")
            typer.echo(f"State Issued:     {assessment.ssn_validation.state_issued}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("sif-check-ssn")
def sif_check_ssn(
    ssn: Annotated[str, typer.Option("--ssn", help="Social Security Number to audit.")],
    dob: Annotated[str, typer.Option("--dob", help="Optional date of birth (YYYY-MM-DD).")] = "",
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Validate SSN against SSA allocation tables, deceased registries, and birth year."""
    validator = SsnValidator()
    result = validator.validate(ssn, dob=dob or None)

    if output_format.lower() == "table":
        typer.echo(f"SSN Valid:        {result.is_valid}")
        typer.echo(f"Status:           {result.status.value}")
        typer.echo(f"Area Number:      {result.area_number:03d}")
        typer.echo(f"Group Number:     {result.group_number:02d}")
        typer.echo(f"State Issued:     {result.state_issued}")
        if result.estimated_issuance_year_range:
            y_start, y_end = result.estimated_issuance_year_range
            typer.echo(f"Issuance Window:  {y_start}-{y_end}")
        typer.echo(f"Is Deceased:      {result.is_deceased}")
        typer.echo(f"Details:          {result.details}")
    else:
        typer.echo(json.dumps(result.to_dict(), indent=2))


@app.command("sif-inspect")
def sif_inspect(
    applicant_id: Annotated[
        str, typer.Option("--applicant-id", "-a", help="Applicant ID to inspect.")
    ] = "",
    assessment_id: Annotated[
        str, typer.Option("--assessment-id", "-i", help="Assessment ID to inspect.")
    ] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SIF state JSON file."),
    ] = Path("sif_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Inspect stored applicant profile or synthetic identity assessment."""
    if not applicant_id and not assessment_id:
        _abort("Must provide either --applicant-id or --assessment-id to inspect.")

    _, store = _load_sif_state(store_file)

    if assessment_id:
        assessment = store.get_assessment(assessment_id)
        if assessment is None:
            _abort(f"Assessment '{assessment_id}' not found in store.")
        if output_format.lower() == "table":
            typer.echo(f"Assessment ID:    {assessment.assessment_id}")
            typer.echo(f"Applicant ID:     {assessment.applicant_id}")
            typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
            typer.echo(f"Risk Level:       {assessment.risk_level.value}")
            typer.echo(f"Action:           {assessment.action.value}")
            anoms = ", ".join(a.value for a in assessment.triggered_anomalies) or "none"
            typer.echo(f"Anomalies:        {anoms}")
        else:
            typer.echo(json.dumps(assessment.to_dict(), indent=2))
        return

    profile = store.get_profile(applicant_id)
    if profile is None:
        _abort(f"Applicant profile '{applicant_id}' not found in store.")
    if output_format.lower() == "table":
        typer.echo(f"Applicant ID:     {profile.applicant_id}")
        typer.echo(f"Name:             {profile.first_name} {profile.last_name}")
        typer.echo(f"SSN (Masked):     {profile.ssn_masked()}")
        typer.echo(f"DOB:              {profile.dob}")
        typer.echo(f"Address:          {profile.address}")
        typer.echo(f"Phone:            {profile.phone}")
        typer.echo(f"Email:            {profile.email}")
        typer.echo(f"Credit Line:      ${profile.credit_line_requested:,.2f}")
    else:
        typer.echo(json.dumps(profile.to_dict(), indent=2))


@app.command("sif-summary")
def sif_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SIF state JSON file."),
    ] = Path("sif_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of tracked applicant profiles and synthetic fraud assessments."""
    _, store = _load_sif_state(store_file)
    assessments = store.list_assessments(limit=50000)
    profiles = store.list_profiles(limit=50000)

    actions: dict[str, int] = defaultdict(int)
    risk_levels: dict[str, int] = defaultdict(int)
    for a in assessments:
        actions[a.action.value] += 1
        risk_levels[a.risk_level.value] += 1

    summary_data = {
        "total_profiles": len(profiles),
        "total_assessments": len(assessments),
        "actions": dict(actions),
        "risk_levels": dict(risk_levels),
    }

    if output_format.lower() == "table":
        typer.echo("Synthetic Identity Fraud Store Summary:")
        typer.echo(f"  Total Profiles:     {summary_data['total_profiles']}")
        typer.echo(f"  Total Assessments:  {summary_data['total_assessments']}")
        typer.echo("  Actions:")
        for act, cnt in actions.items():
            typer.echo(f"    {act:25s}: {cnt}")
        typer.echo("  Risk Levels:")
        for rk, cnt in risk_levels.items():
            typer.echo(f"    {rk:25s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_mule_state(
    store_file: Path | None,
) -> tuple[MuleDetectionEngine, MuleAccountStore]:
    """Load persistent mule account profiles and assessments from a JSON store file."""
    if store_file is None or not store_file.exists():
        store = MuleAccountStore()
        return MuleDetectionEngine(store=store), store

    try:
        data = json.loads(store_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            _abort("Invalid mule store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read mule store file: {exc}")

    store = MuleAccountStore.from_dict(data)
    return MuleDetectionEngine(store=store), store


def _save_mule_state(store: MuleAccountStore, store_file: Path | None) -> None:
    """Persist mule account profiles and assessments atomically."""
    if store_file is None:
        return
    _atomic_write_text(json.dumps(store.to_dict(), indent=2) + "\n", store_file)


@app.command("mule-ingest")
def mule_ingest(
    account_id: Annotated[str, typer.Option("--account-id", "-a", help="Monitored account ID.")],
    counterparty_id: Annotated[
        str, typer.Option("--counterparty-id", "-c", help="Counterparty ID.")
    ],
    direction: Annotated[
        str, typer.Option("--direction", "-d", help="Transfer direction (inbound or outbound).")
    ],
    amount: Annotated[float, typer.Option("--amount", "-m", help="Transfer amount in USD.")],
    channel: Annotated[
        str,
        typer.Option(
            "--channel",
            help=(
                "Channel (ach, card, p2p_wallet, crypto_exchange, "
                "wire_international, prepaid_load, atm_cash_out)."
            ),
        ),
    ] = "ach",
    timestamp: Annotated[
        str, typer.Option("--timestamp", "-t", help="Optional ISO-8601 timestamp.")
    ] = "",
    tenant_id: Annotated[str, typer.Option("--tenant-id", help="Tenant identifier.")] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to mule state JSON file."),
    ] = Path("mule_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Ingest a transfer and evaluate the account for money mule risk."""
    try:
        dir_enum = TransferDirection(direction.lower())
        chan_enum = ExfiltrationChannel(channel.lower())
    except ValueError as exc:
        _abort(f"Invalid transfer direction or channel: {exc}")

    engine, store = _load_mule_state(store_file)
    xfer = MuleTransferRecord.from_dict(
        {
            "account_id": account_id,
            "counterparty_id": counterparty_id,
            "direction": dir_enum.value,
            "amount": amount,
            "channel": chan_enum.value,
            "timestamp": timestamp or None,
            "tenant_id": tenant_id,
        }
    )
    assessment = engine.ingest_and_evaluate(xfer)
    _save_mule_state(store, store_file)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Account ID:       {assessment.account_id}")
        typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
        typer.echo(f"Risk Level:       {assessment.risk_level.value}")
        typer.echo(f"Action:           {assessment.action.value}")
        typer.echo(f"Pass-Through:     {assessment.pass_through_ratio:.2%}")
        anoms = ", ".join(a.value for a in assessment.triggered_anomalies) or "none"
        typer.echo(f"Anomalies:        {anoms}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("mule-eval")
def mule_eval(
    account_id: Annotated[str, typer.Option("--account-id", "-a", help="Account ID to evaluate.")],
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to mule state JSON file."),
    ] = Path("mule_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a stored account's money mule risk profile."""
    engine, store = _load_mule_state(store_file)
    assessment = engine.evaluate_account(account_id)
    _save_mule_state(store, store_file)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Account ID:       {assessment.account_id}")
        typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
        typer.echo(f"Risk Level:       {assessment.risk_level.value}")
        typer.echo(f"Action:           {assessment.action.value}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("mule-inspect")
def mule_inspect(
    account_id: Annotated[
        str, typer.Option("--account-id", "-a", help="Account ID to inspect.")
    ] = "",
    assessment_id: Annotated[
        str, typer.Option("--assessment-id", "-i", help="Assessment ID to inspect.")
    ] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to mule state JSON file."),
    ] = Path("mule_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Inspect a monitored mule account profile or assessment."""
    if not account_id and not assessment_id:
        _abort("Must provide either --account-id or --assessment-id to inspect.")

    _, store = _load_mule_state(store_file)
    if assessment_id:
        assessment = store.get_assessment(assessment_id)
        if assessment is None:
            _abort(f"Assessment '{assessment_id}' not found in mule store.")
        if output_format.lower() == "table":
            typer.echo(f"Assessment ID:    {assessment.assessment_id}")
            typer.echo(f"Account ID:       {assessment.account_id}")
            typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
            typer.echo(f"Action:           {assessment.action.value}")
        else:
            typer.echo(json.dumps(assessment.to_dict(), indent=2))
        return

    profile = store.get_profile(account_id)
    if profile is None:
        _abort(f"Account profile '{account_id}' not found in mule store.")
    if output_format.lower() == "table":
        typer.echo(f"Account ID:       {profile.account_id}")
        typer.echo(f"Tenant ID:        {profile.tenant_id}")
        typer.echo(f"Transfers:        {len(profile.transfers)}")
    else:
        typer.echo(json.dumps(profile.to_dict(), indent=2))


@app.command("mule-summary")
def mule_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to mule state JSON file."),
    ] = Path("mule_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of monitored mule accounts and assessments."""
    _, store = _load_mule_state(store_file)
    assessments = store.list_assessments(limit=50000)
    profiles = store.list_profiles(limit=50000)
    actions: dict[str, int] = defaultdict(int)
    for a in assessments:
        actions[a.action.value] += 1
    summary_data = {
        "total_accounts": len(profiles),
        "total_assessments": len(assessments),
        "actions": dict(actions),
    }
    if output_format.lower() == "table":
        typer.echo("Money Mule Detection Store Summary:")
        typer.echo(f"  Total Accounts:     {summary_data['total_accounts']}")
        typer.echo(f"  Total Assessments:  {summary_data['total_assessments']}")
        for act, cnt in actions.items():
            typer.echo(f"    {act:25s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_first_party_state(
    store_file: Path | None,
) -> tuple[FirstPartyFraudEngine, FirstPartyAccountStore]:
    """Load persistent first-party account profiles and assessments from a JSON store file."""
    store = FirstPartyAccountStore()
    if store_file is None or not store_file.exists():
        return FirstPartyFraudEngine(store=store), store

    try:
        data = json.loads(store_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            _abort("Invalid first-party store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read first-party store file: {exc}")

    store.load_state(data)
    return FirstPartyFraudEngine(store=store), store


def _save_first_party_state(store: FirstPartyAccountStore, store_file: Path) -> None:
    """Persist first-party account store atomically to disk."""
    _atomic_write_text(json.dumps(store.export_state(), indent=2), store_file)


@app.command("first-party-ingest")
def first_party_ingest(
    account_id: Annotated[str, typer.Option("--account-id", "-a", help="Account identifier.")],
    claim_type: Annotated[
        str,
        typer.Option(
            "--claim-type",
            "-c",
            help=(
                "Event type (purchase, refund_return, inr_claim, "
                "friendly_dispute, promo_redemption)."
            ),
        ),
    ],
    amount: Annotated[float, typer.Option("--amount", "-m", help="Monetary amount.")],
    event_id: Annotated[
        str, typer.Option("--event-id", "-e", help="Unique event identifier.")
    ] = "",
    merchant_category: Annotated[
        str, typer.Option("--category", help="Merchant category (e.g. apparel, electronics).")
    ] = "general",
    outcome: Annotated[
        str, typer.Option("--outcome", help="Claim outcome (approved, pending, denied, reversed).")
    ] = "approved",
    three_ds: Annotated[
        bool, typer.Option("--three-ds", help="Whether 3DS authentication succeeded.")
    ] = False,
    delivery_confirmed: Annotated[
        bool, typer.Option("--delivery-confirmed", help="Whether carrier delivery was confirmed.")
    ] = False,
    timestamp: Annotated[
        str, typer.Option("--timestamp", "-t", help="Optional ISO-8601 timestamp.")
    ] = "",
    tenant_id: Annotated[str, typer.Option("--tenant-id", help="Tenant identifier.")] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to first-party state JSON file."),
    ] = Path("first_party_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Ingest an order, refund, INR, dispute, or promo event and evaluate first-party risk."""
    try:
        claim_enum = OrderClaimType(claim_type.lower())
        outcome_enum = ClaimOutcome(outcome.lower())
    except ValueError as exc:
        _abort(f"Invalid claim type or outcome: {exc}")

    engine, store = _load_first_party_state(store_file)
    record = FirstPartyEventRecord.from_dict(
        {
            "event_id": event_id or f"fp_{uuid4().hex[:10]}",
            "account_id": account_id,
            "claim_type": claim_enum.value,
            "amount": amount,
            "timestamp": timestamp or datetime.now(UTC).isoformat(),
            "merchant_category": merchant_category,
            "outcome": outcome_enum.value,
            "three_ds_authenticated": three_ds,
            "delivery_confirmed": delivery_confirmed,
            "tenant_id": tenant_id,
        }
    )
    assessment = engine.record_and_evaluate(record)
    _save_first_party_state(store, store_file)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Account ID:       {assessment.account_id}")
        typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
        typer.echo(f"Risk Level:       {assessment.risk_level.value}")
        typer.echo(f"Action:           {assessment.action.value}")
        typer.echo(f"Return Ratio:     {assessment.return_ratio:.2%}")
        anoms = ", ".join(a.value for a in assessment.anomalies) or "none"
        typer.echo(f"Anomalies:        {anoms}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("first-party-eval")
def first_party_eval(
    account_id: Annotated[str, typer.Option("--account-id", "-a", help="Account ID to evaluate.")],
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to first-party state JSON file."),
    ] = Path("first_party_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a stored account's first-party abuse risk profile."""
    engine, store = _load_first_party_state(store_file)
    try:
        assessment = engine.evaluate_account(account_id)
    except KeyError:
        _abort(f"Account '{account_id}' not found in first-party store.")
    _save_first_party_state(store, store_file)

    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Account ID:       {assessment.account_id}")
        typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
        typer.echo(f"Risk Level:       {assessment.risk_level.value}")
        typer.echo(f"Action:           {assessment.action.value}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("first-party-inspect")
def first_party_inspect(
    account_id: Annotated[
        str, typer.Option("--account-id", "-a", help="Account ID to inspect.")
    ] = "",
    assessment_id: Annotated[
        str, typer.Option("--assessment-id", "-i", help="Assessment ID to inspect.")
    ] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to first-party state JSON file."),
    ] = Path("first_party_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Inspect a monitored first-party account profile or assessment."""
    if not account_id and not assessment_id:
        _abort("Must provide either --account-id or --assessment-id to inspect.")

    _, store = _load_first_party_state(store_file)
    if assessment_id:
        assessment = store.get_assessment(assessment_id)
        if assessment is None:
            _abort(f"Assessment '{assessment_id}' not found in first-party store.")
        if output_format.lower() == "table":
            typer.echo(f"Assessment ID:    {assessment.assessment_id}")
            typer.echo(f"Account ID:       {assessment.account_id}")
            typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
            typer.echo(f"Action:           {assessment.action.value}")
        else:
            typer.echo(json.dumps(assessment.to_dict(), indent=2))
        return

    profile = store.get_profile(account_id)
    if profile is None:
        _abort(f"Account profile '{account_id}' not found in first-party store.")
    if output_format.lower() == "table":
        typer.echo(f"Account ID:       {profile.account_id}")
        typer.echo(f"Tenant ID:        {profile.tenant_id}")
        typer.echo(f"Events:           {len(profile.events)}")
        typer.echo(f"Risk Level:       {profile.risk_level.value}")
    else:
        typer.echo(json.dumps(profile.to_dict(), indent=2))


@app.command("first-party-summary")
def first_party_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to first-party state JSON file."),
    ] = Path("first_party_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of monitored first-party accounts and assessments."""
    _, store = _load_first_party_state(store_file)
    summary_data = store.summary()
    if output_format.lower() == "table":
        typer.echo("First-Party Fraud Store Summary:")
        typer.echo(f"  Total Accounts:     {summary_data['total_accounts']}")
        typer.echo(f"  Total Assessments:  {summary_data['total_assessments']}")
        for level, cnt in summary_data["risk_distribution"].items():
            typer.echo(f"    {level:25s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_orchestrator_state(
    store_file: Path,
) -> tuple[UnifiedRiskOrchestrator, UnifiedRiskStore]:
    """Load persistent orchestrator entity profiles and assessments from a JSON store file."""
    if not store_file.exists():
        store = UnifiedRiskStore()
        return UnifiedRiskOrchestrator(store=store), store
    try:
        data = json.loads(store_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            _abort("Invalid orchestrator store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read orchestrator store file: {exc}")
    store = UnifiedRiskStore.from_dict(data)
    return UnifiedRiskOrchestrator(store=store), store


def _save_orchestrator_state(store: UnifiedRiskStore, store_file: Path) -> None:
    """Persist orchestrator store atomically to disk."""
    _atomic_write_text(json.dumps(store.to_dict(), indent=2), store_file)


@app.command("orchestrator-ingest")
def orchestrator_ingest(
    entity_id: Annotated[str, typer.Option("--entity-id", "-e", help="Entity identifier.")],
    domain: Annotated[
        RiskDomain, typer.Option("--domain", "-d", help="Source risk domain engine.")
    ],
    score: Annotated[float, typer.Option("--score", help="Normalized domain risk score (0-1).")],
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    reason_code: Annotated[
        list[str] | None,
        typer.Option("--reason-code", "-r", help="Reason code(s) for the domain signal."),
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to orchestrator state JSON file."),
    ] = Path("orchestrator_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Ingest a domain risk signal into the unified risk orchestrator store."""
    orch, store = _load_orchestrator_state(store_file)
    signal = DomainRiskSignal(
        entity_id=entity_id,
        domain=domain,
        score=score,
        tenant_id=tenant_id,
        reason_codes=list(reason_code or []),
    )
    profile = orch.ingest_signal(signal)
    _save_orchestrator_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Entity:        {profile.entity_id}")
        typer.echo(f"Tenant:        {profile.tenant_id}")
        typer.echo(f"Signal ID:     {signal.signal_id}")
        typer.echo(f"Signal Count:  {len(profile.signals)}")
        typer.echo(f"Domain Scores: {json.dumps(profile.domain_scores)}")
    else:
        typer.echo(json.dumps(profile.to_dict(), indent=2))


@app.command("orchestrator-eval")
def orchestrator_eval(
    entity_id: Annotated[str, typer.Option("--entity-id", "-e", help="Entity identifier.")],
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to orchestrator state JSON file."),
    ] = Path("orchestrator_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a stored entity's cross-engine unified risk and compound patterns."""
    orch, store = _load_orchestrator_state(store_file)
    if store.get_profile(entity_id, tenant_id=tenant_id) is None:
        _abort(f"Orchestrator entity '{entity_id}' not found in store.")
    assessment = orch.evaluate_entity(entity_id, tenant_id=tenant_id)
    _save_orchestrator_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Entity:           {assessment.entity_id}")
        typer.echo(f"Composite Score:  {assessment.composite_score:.4f}")
        typer.echo(f"Risk Level:       {assessment.risk_level.value}")
        typer.echo(f"Action:           {assessment.action.value}")
        if assessment.patterns_detected:
            typer.echo(
                "Patterns:         " + ", ".join(p.value for p in assessment.patterns_detected)
            )
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("orchestrator-inspect")
def orchestrator_inspect(
    entity_id: Annotated[str, typer.Option("--entity-id", "-e", help="Entity identifier.")],
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to orchestrator state JSON file."),
    ] = Path("orchestrator_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Inspect a stored entity's cross-domain risk profile."""
    _, store = _load_orchestrator_state(store_file)
    profile = store.get_profile(entity_id, tenant_id=tenant_id)
    if profile is None:
        _abort(f"Orchestrator entity '{entity_id}' not found in store.")
    if output_format.lower() == "table":
        typer.echo(f"Entity:          {profile.entity_id}")
        typer.echo(f"Tenant:          {profile.tenant_id}")
        typer.echo(f"Signals:         {len(profile.signals)}")
        typer.echo(f"High-Risk Streak:{profile.high_risk_streak}")
        typer.echo(f"Domain Scores:   {json.dumps(profile.domain_scores)}")
    else:
        typer.echo(json.dumps(profile.to_dict(), indent=2))


@app.command("orchestrator-summary")
def orchestrator_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to orchestrator state JSON file."),
    ] = Path("orchestrator_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of orchestrated entities and cross-signal assessments."""
    _, store = _load_orchestrator_state(store_file)
    summary_data = store.summary()
    if output_format.lower() == "table":
        typer.echo("Unified Risk Orchestrator Summary:")
        typer.echo(f"  Entities:             {summary_data['entity_count']}")
        typer.echo(f"  Assessments:          {summary_data['assessment_count']}")
        typer.echo(f"  Correlated Cases:     {summary_data['correlated_assessments']}")
        for level, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level:22s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_soar_state(store_file: Path) -> tuple[SoarEngine, SoarStore]:
    """Load persistent SOAR executions and containments from a JSON store file."""
    if not store_file.exists():
        store = SoarStore()
        return SoarEngine(store=store), store
    try:
        data = json.loads(store_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            _abort("Invalid SOAR store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read SOAR store file: {exc}")
    store = SoarStore.from_dict(data)
    return SoarEngine(store=store), store


def _save_soar_state(store: SoarStore, store_file: Path) -> None:
    """Persist SOAR store atomically to disk."""
    _atomic_write_text(json.dumps(store.to_dict(), indent=2), store_file)


@app.command("soar-execute")
def soar_execute(
    entity_id: Annotated[str, typer.Option("--entity-id", "-e", help="Entity identifier.")],
    score: Annotated[float, typer.Option("--score", help="Composite risk score (0-1).")],
    risk_level: Annotated[
        UnifiedRiskLevel, typer.Option("--risk-level", "-r", help="Unified risk level.")
    ] = UnifiedRiskLevel.HIGH,
    pattern: Annotated[
        list[CrossSignalPattern] | None,
        typer.Option("--pattern", "-p", help="Detected cross-signal pattern(s)."),
    ] = None,
    playbook_id: Annotated[
        str | None,
        typer.Option("--playbook-id", help="Optional explicit playbook ID override."),
    ] = None,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SOAR state JSON file."),
    ] = Path("soar_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Execute a matching or explicit SOAR response playbook for an entity."""
    engine, store = _load_soar_state(store_file)
    assessment = UnifiedRiskAssessment(
        assessment_id=f"ora_{uuid4().hex[:12]}",
        entity_id=entity_id,
        tenant_id=tenant_id,
        composite_score=score,
        risk_level=risk_level,
        action=OrchestratorAction.BLOCK_AND_ESCALATE,
        patterns_detected=list(pattern or []),
    )
    try:
        record = engine.execute_for_assessment(assessment, playbook_id=playbook_id)
    except KeyError as exc:
        _abort(str(exc))
    _save_soar_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Execution ID:   {record.execution_id}")
        typer.echo(f"Playbook ID:    {record.playbook_id}")
        typer.echo(f"Entity:         {record.entity_id}")
        typer.echo(f"Status:         {PlaybookRunStatus(record.status).value}")
        typer.echo(f"Steps Applied:  {sum(1 for s in record.step_results if s.applied)}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("soar-rollback")
def soar_rollback(
    execution_id: Annotated[str, typer.Option("--execution-id", "-x", help="Execution ID.")],
    reason: Annotated[
        str, typer.Option("--reason", help="Audit reason for rolling back containment.")
    ] = "operator_rollback",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SOAR state JSON file."),
    ] = Path("soar_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Roll back a SOAR playbook execution and release its active containments."""
    engine, store = _load_soar_state(store_file)
    try:
        record = engine.rollback_execution(execution_id, reason=reason)
    except KeyError as exc:
        _abort(str(exc))
    _save_soar_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Execution ID:   {record.execution_id}")
        typer.echo(f"Status:         {PlaybookRunStatus(record.status).value}")
        typer.echo(f"Rollback Reason:{record.rollback_reason}")
        released = record.metadata.get("released_containment_ids", [])
        typer.echo(f"Released Count: {len(released)}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("soar-inspect")
def soar_inspect(
    entity_id: Annotated[str, typer.Option("--entity-id", "-e", help="Entity identifier.")],
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    active_only: Annotated[
        bool, typer.Option("--active-only/--all", help="Filter to active containments only.")
    ] = True,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SOAR state JSON file."),
    ] = Path("soar_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Inspect active or historical compensating containments for an entity."""
    _, store = _load_soar_state(store_file)
    items = store.list_containments(
        entity_id=entity_id,
        tenant_id=tenant_id,
        active_only=active_only,
    )
    if output_format.lower() == "table":
        typer.echo(f"Entity:        {entity_id}")
        typer.echo(f"Tenant:        {tenant_id}")
        typer.echo(f"Containments:  {len(items)}")
        for item in items:
            typer.echo(f"  - {item.containment_id} [{item.control_type}] ({item.state})")
    else:
        typer.echo(json.dumps([item.to_dict() for item in items], indent=2))


@app.command("soar-summary")
def soar_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to SOAR state JSON file."),
    ] = Path("soar_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of SOAR playbook executions and active containments."""
    _, store = _load_soar_state(store_file)
    summary_data = store.summary()
    if output_format.lower() == "table":
        typer.echo("SOAR Response Playbook Summary:")
        typer.echo(f"  Executions:           {summary_data['execution_count']}")
        typer.echo(f"  Containments (Total): {summary_data['containment_count']}")
        typer.echo(f"  Containments (Active):{summary_data['active_containments']}")
        for status_key, cnt in summary_data["by_status"].items():
            typer.echo(f"    {status_key:22s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_wallet_state(store_file: Path) -> tuple[WalletFraudEngine, WalletTokenStore]:
    """Load persistent digital wallet tokens and assessments from a JSON store file."""
    if not store_file.exists():
        store = WalletTokenStore()
        return WalletFraudEngine(store=store), store
    try:
        data = json.loads(store_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            _abort("Invalid wallet store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read wallet store file: {exc}")
    store = WalletTokenStore.from_dict(data)
    return WalletFraudEngine(store=store), store


def _save_wallet_state(store: WalletTokenStore, store_file: Path) -> None:
    """Persist digital wallet store atomically to disk."""
    _atomic_write_text(json.dumps(store.to_dict(), indent=2), store_file)


@app.command("wallet-provision")
def wallet_provision(
    card_hash: Annotated[str, typer.Option("--card-hash", "-c", help="Hashed card PAN.")],
    device_id: Annotated[str, typer.Option("--device-id", "-d", help="Wallet device ID.")],
    wallet_account_id: Annotated[
        str, typer.Option("--wallet-account-id", "-w", help="Wallet account identifier.")
    ],
    provider: Annotated[
        WalletProvider, typer.Option("--provider", "-p", help="Digital wallet provider.")
    ] = WalletProvider.APPLE_PAY,
    account_age_days: Annotated[
        int, typer.Option("--account-age-days", help="Wallet account age in days.")
    ] = 365,
    device_country: Annotated[
        str, typer.Option("--device-country", help="ISO country code of device.")
    ] = "US",
    issuer_country: Annotated[
        str, typer.Option("--issuer-country", help="ISO country code of card issuer.")
    ] = "US",
    phone_match: Annotated[
        bool, typer.Option("--phone-match/--phone-mismatch", help="Phone matches issuer file.")
    ] = True,
    sim_swap: Annotated[
        bool, typer.Option("--sim-swap", help="Flag recent carrier SIM-swap signal.")
    ] = False,
    otp_attempts: Annotated[
        int, typer.Option("--otp-attempts", help="Number of OTP verification attempts.")
    ] = 0,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to wallet state JSON file."),
    ] = Path("wallet_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a digital wallet provisioning request and route VTS/MDES path."""
    engine, store = _load_wallet_state(store_file)
    req = WalletProvisioningRequest(
        card_hash=card_hash,
        device_id=device_id,
        wallet_account_id=wallet_account_id,
        wallet_provider=provider,
        tenant_id=tenant_id,
        wallet_account_age_days=account_age_days,
        device_country=device_country,
        issuer_country=issuer_country,
        phone_match=phone_match,
        sim_swap_detected=sim_swap,
        otp_attempts=otp_attempts,
    )
    assessment = engine.evaluate_provisioning(req)
    _save_wallet_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Assessment ID:    {assessment.assessment_id}")
        typer.echo(f"Path:             {ProvisioningPath(assessment.provisioning_path).value}")
        typer.echo(f"Risk Level:       {WalletRiskLevel(assessment.risk_level).value}")
        typer.echo(f"Risk Score:       {assessment.risk_score:.4f}")
        typer.echo(f"Token ID:         {assessment.token_id or 'none'}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("wallet-token-action")
def wallet_token_action(
    token_id: Annotated[str, typer.Option("--token-id", "-k", help="Network token ID.")],
    action: Annotated[
        str,
        typer.Option("--action", "-a", help="Action: verify_idv, fail_idv, suspend, deactivate."),
    ],
    reason: Annotated[
        str, typer.Option("--reason", help="Audit reason for lifecycle transition.")
    ] = "operator_action",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to wallet state JSON file."),
    ] = Path("wallet_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Apply a lifecycle transition to a provisioned digital wallet token."""
    engine, store = _load_wallet_state(store_file)
    norm_action = action.strip().lower()
    try:
        if norm_action == "verify_idv":
            tok = engine.complete_idv(token_id, verified=True)
        elif norm_action == "fail_idv":
            tok = engine.complete_idv(token_id, verified=False)
        elif norm_action == "suspend":
            tok = engine.suspend_token(token_id, reason=reason)
        elif norm_action == "deactivate":
            tok = engine.deactivate_token(token_id, reason=reason)
        else:
            _abort(f"Unsupported wallet token action '{action}'.")
    except KeyError as exc:
        _abort(str(exc))
    _save_wallet_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Token ID:         {tok.token_id}")
        typer.echo(f"Status:           {TokenStatus(tok.status).value}")
        typer.echo(f"Reason:           {tok.suspension_reason or 'none'}")
    else:
        typer.echo(json.dumps(tok.to_dict(), indent=2))


@app.command("wallet-inspect")
def wallet_inspect(
    token_id: Annotated[str, typer.Option("--token-id", "-k", help="Network token ID.")],
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to wallet state JSON file."),
    ] = Path("wallet_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Inspect a provisioned digital wallet token record."""
    _, store = _load_wallet_state(store_file)
    tok = store.get_token(token_id)
    if tok is None:
        _abort(f"Wallet token '{token_id}' not found in store.")
    if output_format.lower() == "table":
        typer.echo(f"Token ID:         {tok.token_id}")
        typer.echo(f"Card Hash:        {tok.card_hash}")
        typer.echo(f"Device ID:        {tok.device_id}")
        typer.echo(f"Provider:         {WalletProvider(tok.wallet_provider).value}")
        typer.echo(f"Status:           {TokenStatus(tok.status).value}")
        typer.echo(f"Total Spend:      ${tok.total_spend_amount:,.2f}")
    else:
        typer.echo(json.dumps(tok.to_dict(), indent=2))


@app.command("wallet-summary")
def wallet_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to wallet state JSON file."),
    ] = Path("wallet_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of digital wallet tokens and provisioning paths."""
    _, store = _load_wallet_state(store_file)
    summary_data = store.summary()
    if output_format.lower() == "table":
        typer.echo("Digital Wallet & Network Token Summary:")
        typer.echo(f"  Tokens:               {summary_data['token_count']}")
        typer.echo(f"  Assessments:          {summary_data['assessment_count']}")
        for path_key, cnt in summary_data["by_provisioning_path"].items():
            typer.echo(f"    {path_key:22s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_automation_state(
    store_file: Path,
) -> tuple[CrossEngineAutomationBridge, AutomationBridgeStore]:
    """Load persistent automation bridge dispatches from a JSON store file."""
    soar = SoarEngine()
    wallet = WalletFraudEngine()
    orchestrator = UnifiedRiskOrchestrator()
    mule = MuleDetectionEngine()
    card_testing = CardTestingDefenseEngine()
    if not store_file.exists():
        store = AutomationBridgeStore()
        return (
            CrossEngineAutomationBridge(
                store=store,
                orchestrator=orchestrator,
                soar_engine=soar,
                wallet_engine=wallet,
                mule_engine=mule,
                card_testing_engine=card_testing,
                promo_abuse_engine=PromoAbuseDefenseEngine(),
                bnpl_engine=BnplFraudDefenseEngine(),
                gift_card_engine=GiftCardFraudDefenseEngine(),
                refund_engine=RefundFraudDefenseEngine(),
            ),
            store,
        )
    try:
        data = json.loads(store_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            _abort("Invalid automation bridge store file format: expected JSON object.")
    except (OSError, json.JSONDecodeError) as exc:
        _abort(f"Could not read automation bridge store file: {exc}")
    store = AutomationBridgeStore.from_dict(data)
    return (
        CrossEngineAutomationBridge(
            store=store,
            orchestrator=orchestrator,
            soar_engine=soar,
            wallet_engine=wallet,
            mule_engine=mule,
            card_testing_engine=card_testing,
            promo_abuse_engine=PromoAbuseDefenseEngine(),
            bnpl_engine=BnplFraudDefenseEngine(),
            gift_card_engine=GiftCardFraudDefenseEngine(),
            refund_engine=RefundFraudDefenseEngine(),
        ),
        store,
    )


def _save_automation_state(store: AutomationBridgeStore, store_file: Path) -> None:
    """Persist automation bridge store atomically to disk."""
    _atomic_write_text(json.dumps(store.to_dict(), indent=2), store_file)


@app.command("automation-cascade")
def automation_cascade(
    entity_id: Annotated[str, typer.Option("--entity-id", "-e", help="Entity or card identifier.")],
    score: Annotated[float, typer.Option("--score", help="Composite risk score (0-1).")],
    risk_level: Annotated[
        UnifiedRiskLevel, typer.Option("--risk-level", "-r", help="Unified risk level.")
    ] = UnifiedRiskLevel.HIGH,
    pattern: Annotated[
        list[CrossSignalPattern] | None,
        typer.Option("--pattern", "-p", help="Detected cross-signal pattern(s)."),
    ] = None,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Trigger a cross-engine SOAR + Wallet containment cascade for an entity."""
    bridge, store = _load_automation_state(store_file)
    record = bridge.trigger_cascade(
        entity_id=entity_id,
        composite_score=score,
        risk_level=risk_level,
        patterns=list(pattern or []),
        tenant_id=tenant_id,
        source_event_type="cli.automation_cascade",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:      {record.dispatch_id}")
        typer.echo(f"Entity:           {record.entity_id}")
        typer.echo(f"Action:           {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:           {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:   {record.soar_execution_id or 'none'}")
        typer.echo(f"Suspended Tokens: {len(record.suspended_token_ids)}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("automation-dispatches")
def automation_dispatches(
    entity_id: Annotated[
        str | None, typer.Option("--entity-id", "-e", help="Optional entity filter.")
    ] = None,
    tenant_id: Annotated[
        str | None, typer.Option("--tenant-id", "-t", help="Optional tenant filter.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", "-l", help="Maximum dispatches to show.")] = 50,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """List recorded cross-engine automation bridge dispatches."""
    _, store = _load_automation_state(store_file)
    items = store.list_dispatches(entity_id=entity_id, tenant_id=tenant_id, limit=limit)
    if output_format.lower() == "table":
        typer.echo(f"Automation Dispatches ({len(items)}):")
        for item in items:
            typer.echo(
                f"  - {item.dispatch_id} | {item.entity_id} | "
                f"{BridgeRuleAction(item.action).value} | "
                f"{BridgeDispatchStatus(item.status).value}"
            )
    else:
        typer.echo(json.dumps([item.to_dict() for item in items], indent=2))


@app.command("automation-summary")
def automation_summary(
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of cross-engine automation bridge dispatches."""
    _, store = _load_automation_state(store_file)
    summary_data = store.summary()
    if output_format.lower() == "table":
        typer.echo("Cross-Engine Automation Bridge Summary:")
        typer.echo(f"  Dispatches:           {summary_data['dispatch_count']}")
        typer.echo(f"  SOAR Triggers:        {summary_data['soar_triggered_count']}")
        typer.echo(f"  Tokens Suspended:     {summary_data['tokens_suspended_count']}")
        typer.echo(f"  APP Scam Correlations:{summary_data['app_scam_correlations_count']:>2}")
        typer.echo(f"  Card-Testing Corr.:   {summary_data['card_testing_correlations_count']}")
        typer.echo(f"  Promo Abuse Corr.:    {summary_data['promo_abuse_correlations_count']}")
        typer.echo(f"  BNPL Corr.:           {summary_data['bnpl_correlations_count']}")
        typer.echo(f"  Gift Card Corr.:      {summary_data['gift_card_correlations_count']}")
        typer.echo(f"  Refund Corr.:         {summary_data['refund_correlations_count']}")
        for status_key, cnt in summary_data["by_status"].items():
            typer.echo(f"    {status_key:22s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


@app.command("automation-correlate-app-scam")
def automation_correlate_app_scam(
    sender_account_id: Annotated[str, typer.Option("--sender", help="Victim sender account ID.")],
    payee_account_id: Annotated[str, typer.Option("--payee", help="Beneficiary payee account ID.")],
    amount: Annotated[float, typer.Option("--amount", help="Transfer amount.")],
    score: Annotated[float, typer.Option("--score", help="APP scam risk score (0-1).")] = 0.88,
    typology: Annotated[str, typer.Option("--typology", help="APP scam typology.")] = "unknown",
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Correlate a confirmed APP scam with MuleDetectionEngine, Orchestrator, and SOAR."""
    if amount <= 0:
        _abort("amount must be greater than zero")
    bridge, store = _load_automation_state(store_file)
    record = bridge.correlate_app_scam_incident(
        sender_account_id=sender_account_id,
        payee_account_id=payee_account_id,
        amount=amount,
        risk_score=score,
        typology=typology,
        tenant_id=tenant_id,
        source_event_type="cli.automation_correlate_app_scam",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:       {record.dispatch_id}")
        typer.echo(f"Beneficiary:       {record.entity_id}")
        typer.echo(f"Action:            {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:            {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:    {record.soar_execution_id or 'none'}")
        patterns = record.metadata.get("patterns_detected", [])
        typer.echo(f"Patterns Detected: {', '.join(patterns) if patterns else 'none'}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("automation-correlate-card-testing")
def automation_correlate_card_testing(
    merchant_id: Annotated[str, typer.Option("--merchant", help="Targeted merchant gateway ID.")],
    bin_prefix: Annotated[str, typer.Option("--bin", help="Probed BIN prefix.")] = "unknown",
    ip_address: Annotated[str, typer.Option("--ip", help="Attacker client IP.")] = "unknown",
    score: Annotated[float, typer.Option("--score", help="Card-testing risk score (0-1).")] = 0.88,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Correlate a card-testing storm with merchant gateway throttling, Orchestrator, and SOAR."""
    if not 0.0 <= score <= 1.0:
        _abort("score must be between 0.0 and 1.0")
    bridge, store = _load_automation_state(store_file)
    record = bridge.correlate_card_testing_incident(
        merchant_id=merchant_id,
        bin_prefix=bin_prefix,
        ip_address=ip_address,
        risk_score=score,
        tenant_id=tenant_id,
        source_event_type="cli.automation_correlate_card_testing",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:       {record.dispatch_id}")
        typer.echo(f"Merchant:          {record.entity_id}")
        typer.echo(f"Action:            {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:            {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:    {record.soar_execution_id or 'none'}")
        typer.echo(f"Merchant Throttle: {record.metadata.get('merchant_throttle_id') or 'none'}")
        patterns = record.metadata.get("patterns_detected", [])
        typer.echo(f"Patterns Detected: {', '.join(patterns) if patterns else 'none'}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("automation-correlate-promo-abuse")
def automation_correlate_promo_abuse(
    account_id: Annotated[str, typer.Option("--account", help="Suspected abusive account ID.")],
    promo_code: Annotated[str, typer.Option("--code", help="Promo/coupon code.")] = "unknown",
    promo_value: Annotated[float, typer.Option("--value", help="Promo/loyalty value.")] = 0.0,
    score: Annotated[float, typer.Option("--score", help="Promo abuse risk score (0-1).")] = 0.86,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Correlate promo/loyalty abuse with wallet freeze, Orchestrator, and SOAR."""
    if not 0.0 <= score <= 1.0:
        _abort("score must be between 0.0 and 1.0")
    if promo_value < 0.0:
        _abort("value must be non-negative")
    bridge, store = _load_automation_state(store_file)
    record = bridge.correlate_promo_abuse_incident(
        account_id=account_id,
        promo_code=promo_code,
        promo_value=promo_value,
        risk_score=score,
        tenant_id=tenant_id,
        source_event_type="cli.automation_correlate_promo_abuse",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:       {record.dispatch_id}")
        typer.echo(f"Account:           {record.entity_id}")
        typer.echo(f"Action:            {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:            {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:    {record.soar_execution_id or 'none'}")
        typer.echo(f"Wallet Freeze:     {record.metadata.get('wallet_freeze_id') or 'none'}")
        patterns = record.metadata.get("patterns_detected", [])
        typer.echo(f"Patterns Detected: {', '.join(patterns) if patterns else 'none'}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("automation-correlate-bnpl")
def automation_correlate_bnpl(
    borrower_id: Annotated[str, typer.Option("--borrower", help="Suspected BNPL borrower ID.")],
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")] = (
        "unknown"
    ),
    principal_amount: Annotated[
        float, typer.Option("--principal", help="Installment principal amount.")
    ] = 0.0,
    score: Annotated[float, typer.Option("--score", help="BNPL risk score (0-1).")] = 0.87,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Correlate BNPL stacking/FPD with installment hold, Orchestrator, and SOAR."""
    if not 0.0 <= score <= 1.0:
        _abort("score must be between 0.0 and 1.0")
    if principal_amount < 0.0:
        _abort("principal must be non-negative")
    bridge, store = _load_automation_state(store_file)
    record = bridge.correlate_bnpl_incident(
        borrower_id=borrower_id,
        merchant_id=merchant_id,
        principal_amount=principal_amount,
        risk_score=score,
        tenant_id=tenant_id,
        source_event_type="cli.automation_correlate_bnpl",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:       {record.dispatch_id}")
        typer.echo(f"Borrower:          {record.entity_id}")
        typer.echo(f"Action:            {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:            {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:    {record.soar_execution_id or 'none'}")
        typer.echo(f"Installment Hold:  {record.metadata.get('plan_hold_id') or 'none'}")
        patterns = record.metadata.get("patterns_detected", [])
        typer.echo(f"Patterns Detected: {', '.join(patterns) if patterns else 'none'}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("automation-correlate-gift-card")
def automation_correlate_gift_card(
    account_id: Annotated[str, typer.Option("--account", help="Suspected gift-card account ID.")],
    card_id: Annotated[str, typer.Option("--card", help="Gift card identifier.")] = "unknown",
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")] = (
        "unknown"
    ),
    amount: Annotated[float, typer.Option("--amount", help="Gift card transaction amount.")] = 0.0,
    score: Annotated[float, typer.Option("--score", help="Gift-card risk score (0-1).")] = 0.88,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Correlate gift-card cash-out risk with card freeze, Orchestrator, and SOAR."""
    if not 0.0 <= score <= 1.0:
        _abort("score must be between 0.0 and 1.0")
    if amount < 0.0:
        _abort("amount must be non-negative")
    bridge, store = _load_automation_state(store_file)
    record = bridge.correlate_gift_card_incident(
        account_id=account_id,
        card_id=card_id,
        merchant_id=merchant_id,
        amount=amount,
        risk_score=score,
        tenant_id=tenant_id,
        source_event_type="cli.automation_correlate_gift_card",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:       {record.dispatch_id}")
        typer.echo(f"Account:           {record.entity_id}")
        typer.echo(f"Action:            {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:            {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:    {record.soar_execution_id or 'none'}")
        typer.echo(f"Card Freeze:       {record.metadata.get('freeze_id') or 'none'}")
        patterns = record.metadata.get("patterns_detected", [])
        typer.echo(f"Patterns Detected: {', '.join(patterns) if patterns else 'none'}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


@app.command("automation-correlate-refund")
def automation_correlate_refund(
    account_id: Annotated[str, typer.Option("--account", help="Suspected refund account ID.")],
    order_id: Annotated[str, typer.Option("--order", help="Order identifier.")] = "unknown",
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")] = (
        "unknown"
    ),
    amount: Annotated[float, typer.Option("--amount", help="Refund amount.")] = 0.0,
    score: Annotated[float, typer.Option("--score", help="Refund risk score (0-1).")] = 0.88,
    tenant_id: Annotated[str, typer.Option("--tenant-id", "-t", help="Tenant identifier.")] = (
        "default"
    ),
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to automation bridge state JSON file."),
    ] = Path("automation_bridge_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Correlate refund abuse risk with refund hold, Orchestrator, and SOAR."""
    if not 0.0 <= score <= 1.0:
        _abort("score must be between 0.0 and 1.0")
    if amount < 0.0:
        _abort("amount must be non-negative")
    bridge, store = _load_automation_state(store_file)
    record = bridge.correlate_refund_incident(
        account_id=account_id,
        order_id=order_id,
        merchant_id=merchant_id,
        refund_amount=amount,
        risk_score=score,
        tenant_id=tenant_id,
        source_event_type="cli.automation_correlate_refund",
    )
    _save_automation_state(store, store_file)
    if output_format.lower() == "table":
        typer.echo(f"Dispatch ID:       {record.dispatch_id}")
        typer.echo(f"Account:           {record.entity_id}")
        typer.echo(f"Action:            {BridgeRuleAction(record.action).value}")
        typer.echo(f"Status:            {BridgeDispatchStatus(record.status).value}")
        typer.echo(f"SOAR Execution:    {record.soar_execution_id or 'none'}")
        typer.echo(f"Refund Hold:       {record.metadata.get('hold_id') or 'none'}")
        patterns = record.metadata.get("patterns_detected", [])
        typer.echo(f"Patterns Detected: {', '.join(patterns) if patterns else 'none'}")
    else:
        typer.echo(json.dumps(record.to_dict(), indent=2))


def _load_app_scam_state(store_file: Path) -> tuple[AppScamDefenseEngine, AppScamStore]:
    if store_file.exists():
        try:
            raw = json.loads(store_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to read APP scam store '{store_file}': {exc}")
        if not isinstance(raw, dict):
            _abort(f"APP scam store '{store_file}' must contain a JSON object.")
        store = AppScamStore.load(store_file)
    else:
        store = AppScamStore()
    return AppScamDefenseEngine(store=store), store


@app.command("app-scam-evaluate")
def app_scam_evaluate(
    sender_account_id: Annotated[str, typer.Option("--sender", help="Sender account identifier.")],
    payee_account_id: Annotated[str, typer.Option("--payee", help="Payee account identifier.")],
    amount: Annotated[float, typer.Option("--amount", help="Transfer amount.")],
    currency: Annotated[str, typer.Option("--currency", help="ISO currency code.")] = "USD",
    payment_rail: Annotated[str, typer.Option("--rail", help="Payment rail.")] = "faster_payments",
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    new_payee: Annotated[
        bool, typer.Option("--new-payee/--known-payee", help="Whether payee is first-time.")
    ] = True,
    cop_match: Annotated[
        str, typer.Option("--cop-match", help="CoP result (match, close_match, no_match).")
    ] = "match",
    active_call: Annotated[
        bool, typer.Option("--active-call", help="Sender is on an active voice call.")
    ] = False,
    screen_share: Annotated[
        bool, typer.Option("--screen-share", help="Remote-access/screen-share detected.")
    ] = False,
    urgency: Annotated[
        bool, typer.Option("--urgency", help="Urgency/coercion keywords detected.")
    ] = False,
    purpose: Annotated[str, typer.Option("--purpose", help="Stated payment purpose.")] = "general",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to APP scam state JSON file."),
    ] = Path("app_scam_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate an authorized push payment for APP scam and social engineering risk."""
    engine, store = _load_app_scam_state(store_file)
    try:
        context = AppPaymentContext(
            sender_account_id=sender_account_id,
            payee_account_id=payee_account_id,
            amount=amount,
            currency=currency,
            payment_rail=payment_rail,
            tenant_id=tenant_id,
            is_new_payee=new_payee,
            cop_name_match=cop_match,
            active_phone_call=active_call,
            screen_share_or_rat_detected=screen_share,
            urgency_keywords_detected=urgency,
            stated_purpose=purpose,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_payment(context)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"APP Scam Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score:  {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level:  {ScamRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Typology:    {ScamTypology(assessment.typology).value}")
        typer.echo(f"  Action:      {ScamInterventionAction(assessment.action).value}")
        if assessment.hold_id:
            typer.echo(f"  Hold ID:     {assessment.hold_id}")
        if assessment.customer_warning:
            typer.echo(f"  Warning:     {assessment.customer_warning}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("app-scam-hold-resolve")
def app_scam_hold_resolve(
    hold_id: Annotated[str, typer.Option("--hold-id", help="Cooling-off hold identifier.")],
    outcome: Annotated[
        str,
        typer.Option(
            "--outcome", help="Resolution outcome (released or confirmed_scam_cancelled)."
        ),
    ],
    note: Annotated[str, typer.Option("--note", help="Resolution audit note.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to APP scam state JSON file."),
    ] = Path("app_scam_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Resolve an active APP scam cooling-off payment hold."""
    engine, store = _load_app_scam_state(store_file)
    try:
        hold = engine.resolve_hold(hold_id, outcome=outcome, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Cooling-Off Hold {hold.hold_id}: {hold.status}")
        if hold.resolution_note:
            typer.echo(f"  Note: {hold.resolution_note}")
    else:
        typer.echo(json.dumps(hold.to_dict(), indent=2))


@app.command("app-scam-summary")
def app_scam_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to APP scam state JSON file."),
    ] = Path("app_scam_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of APP scam evaluations and cooling-off holds."""
    _, store = _load_app_scam_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("APP Scam Defense Summary:")
        typer.echo(f"  Assessments:       {summary_data['total_assessments']}")
        typer.echo(f"  Cooling-Off Holds: {summary_data['total_holds']}")
        typer.echo(f"  Protected Amount:  {summary_data['protected_amount']:.2f}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_card_testing_state(store_file: Path) -> tuple[CardTestingDefenseEngine, CardTestingStore]:
    if store_file.exists():
        try:
            raw = json.loads(store_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to read card-testing store '{store_file}': {exc}")
        if not isinstance(raw, dict):
            _abort(f"Card-testing store '{store_file}' must contain a JSON object.")
        store = CardTestingStore.load(store_file)
    else:
        store = CardTestingStore()
    return CardTestingDefenseEngine(store=store), store


@app.command("card-testing-evaluate")
def card_testing_evaluate(
    card_hash: Annotated[str, typer.Option("--card-hash", help="Hashed card identifier.")],
    bin_prefix: Annotated[str, typer.Option("--bin", help="6-to-8 digit BIN prefix.")],
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")],
    ip_address: Annotated[str, typer.Option("--ip", help="Client IP address.")],
    amount: Annotated[float, typer.Option("--amount", help="Authorization probe amount.")],
    outcome: Annotated[
        AuthOutcome, typer.Option("--outcome", help="Authorization outcome.")
    ] = AuthOutcome.APPROVED,
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to card-testing state JSON file."),
    ] = Path("card_testing_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate an authorization probe for card-testing and BIN enumeration risk."""
    engine, store = _load_card_testing_state(store_file)
    try:
        event = AuthProbeEvent(
            card_hash=card_hash,
            bin_prefix=bin_prefix,
            merchant_id=merchant_id,
            ip_address=ip_address,
            amount=amount,
            outcome=outcome,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_probe(event)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Card-Testing Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score:  {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level:  {CardTestingRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Action:      {CardTestingAction(assessment.action).value}")
        if assessment.throttle_id:
            typer.echo(f"  Throttle ID: {assessment.throttle_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("card-testing-throttle-lift")
def card_testing_throttle_lift(
    throttle_id: Annotated[str, typer.Option("--throttle-id", help="Throttle rule identifier.")],
    note: Annotated[str, typer.Option("--note", help="Audit note for lifting throttle.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to card-testing state JSON file."),
    ] = Path("card_testing_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Lift an active BIN/IP/merchant card-testing throttle rule."""
    engine, store = _load_card_testing_state(store_file)
    try:
        rule = engine.lift_throttle(throttle_id, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Throttle {rule.throttle_id}: {rule.status}")
        if rule.lift_note:
            typer.echo(f"  Note: {rule.lift_note}")
    else:
        typer.echo(json.dumps(rule.to_dict(), indent=2))


@app.command("card-testing-summary")
def card_testing_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to card-testing state JSON file."),
    ] = Path("card_testing_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of card-testing evaluations and BIN/IP throttles."""
    _, store = _load_card_testing_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("Card-Testing Defense Summary:")
        typer.echo(f"  Assessments: {summary_data['total_assessments']}")
        typer.echo(f"  Throttles:   {summary_data['total_throttles']}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_promo_abuse_state(store_file: Path) -> tuple[PromoAbuseDefenseEngine, PromoAbuseStore]:
    if store_file.exists():
        try:
            raw = json.loads(store_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to read promo-abuse store '{store_file}': {exc}")
        if not isinstance(raw, dict):
            _abort(f"Promo-abuse store '{store_file}' must contain a JSON object.")
        store = PromoAbuseStore.load(store_file)
    else:
        store = PromoAbuseStore()
    return PromoAbuseDefenseEngine(store=store), store


@app.command("promo-abuse-evaluate")
def promo_abuse_evaluate(
    account_id: Annotated[str, typer.Option("--account", help="Account identifier.")],
    event_type: Annotated[
        PromoEventType, typer.Option("--event-type", help="Promo/loyalty event type.")
    ] = PromoEventType.COUPON_REDEMPTION,
    promo_value: Annotated[float, typer.Option("--value", help="Promo or loyalty value.")] = 25.0,
    promo_code: Annotated[str, typer.Option("--code", help="Promo/coupon code.")] = "",
    referrer_account_id: Annotated[
        str | None, typer.Option("--referrer", help="Optional referrer account identifier.")
    ] = None,
    device_id: Annotated[str, typer.Option("--device", help="Device identifier.")] = "",
    ip_address: Annotated[str, typer.Option("--ip", help="Client IP address.")] = "",
    email_domain: Annotated[str, typer.Option("--email-domain", help="Email domain.")] = "",
    account_age_hours: Annotated[
        float, typer.Option("--account-age-hours", help="Account age in hours.")
    ] = 720.0,
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to promo-abuse state JSON file."),
    ] = Path("promo_abuse_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a promo, referral, or loyalty burn event for abuse risk."""
    engine, store = _load_promo_abuse_state(store_file)
    try:
        event = PromoActivityEvent(
            account_id=account_id,
            event_type=event_type,
            promo_value=promo_value,
            promo_code=promo_code,
            referrer_account_id=referrer_account_id,
            device_id=device_id,
            ip_address=ip_address,
            email_domain=email_domain,
            account_age_hours=account_age_hours,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_activity(event)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Promo Abuse Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score: {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level: {PromoRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Action:     {PromoDefenseAction(assessment.action).value}")
        if assessment.freeze_id:
            typer.echo(f"  Freeze ID:  {assessment.freeze_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("promo-abuse-freeze-resolve")
def promo_abuse_freeze_resolve(
    freeze_id: Annotated[str, typer.Option("--freeze-id", help="Loyalty wallet freeze ID.")],
    outcome: Annotated[
        str,
        typer.Option(
            "--outcome", help="Resolution outcome (released or confirmed_abuse_forfeited)."
        ),
    ],
    note: Annotated[str, typer.Option("--note", help="Audit note.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to promo-abuse state JSON file."),
    ] = Path("promo_abuse_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Resolve an active loyalty wallet freeze."""
    engine, store = _load_promo_abuse_state(store_file)
    try:
        freeze = engine.resolve_freeze(freeze_id, outcome=outcome, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Loyalty Wallet Freeze {freeze.freeze_id}: {freeze.status}")
        if freeze.resolution_note:
            typer.echo(f"  Note: {freeze.resolution_note}")
    else:
        typer.echo(json.dumps(freeze.to_dict(), indent=2))


@app.command("promo-abuse-summary")
def promo_abuse_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to promo-abuse state JSON file."),
    ] = Path("promo_abuse_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of promo/loyalty abuse evaluations and wallet freezes."""
    _, store = _load_promo_abuse_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("Promo & Loyalty Abuse Defense Summary:")
        typer.echo(f"  Assessments:     {summary_data['total_assessments']}")
        typer.echo(f"  Wallet Freezes:  {summary_data['total_freezes']}")
        typer.echo(f"  Protected Value: {summary_data['protected_promo_value']:.2f}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_bnpl_state(store_file: Path) -> tuple[BnplFraudDefenseEngine, BnplFraudStore]:
    if store_file.exists():
        try:
            raw = json.loads(store_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _abort(f"Failed to read BNPL store '{store_file}': {exc}")
        if not isinstance(raw, dict):
            _abort(f"BNPL store '{store_file}' must contain a JSON object.")
        store = BnplFraudStore.load(store_file)
    else:
        store = BnplFraudStore()
    return BnplFraudDefenseEngine(store=store), store


@app.command("bnpl-evaluate")
def bnpl_evaluate(
    borrower_id: Annotated[str, typer.Option("--borrower", help="Borrower account identifier.")],
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")],
    principal_amount: Annotated[float, typer.Option("--amount", help="BNPL principal amount.")],
    plan_type: Annotated[
        BnplPlanType, typer.Option("--plan-type", help="BNPL plan type.")
    ] = BnplPlanType.PAY_IN_4,
    merchant_category: Annotated[
        str, typer.Option("--category", help="Merchant category.")
    ] = "general",
    device_id: Annotated[str, typer.Option("--device", help="Device identifier.")] = "",
    ip_address: Annotated[str, typer.Option("--ip", help="Client IP address.")] = "",
    account_age_hours: Annotated[
        float, typer.Option("--account-age-hours", help="Account age in hours.")
    ] = 720.0,
    credit_limit: Annotated[
        float, typer.Option("--credit-limit", help="Borrower credit limit.")
    ] = 1500.0,
    prior_fpd: Annotated[
        bool, typer.Option("--prior-fpd", help="Flag borrower as having prior FPD.")
    ] = False,
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to BNPL state JSON file."),
    ] = Path("bnpl_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a BNPL installment application for loan stacking and FPD risk."""
    engine, store = _load_bnpl_state(store_file)
    try:
        event = BnplApplicationEvent(
            borrower_id=borrower_id,
            merchant_id=merchant_id,
            principal_amount=principal_amount,
            plan_type=plan_type,
            merchant_category=merchant_category,
            device_id=device_id,
            ip_address=ip_address,
            account_age_hours=account_age_hours,
            credit_limit=credit_limit,
            prior_fpd_flag=prior_fpd,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_application(event)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"BNPL Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score: {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level: {BnplRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Action:     {BnplDefenseAction(assessment.action).value}")
        if assessment.hold_id:
            typer.echo(f"  Hold ID:    {assessment.hold_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("bnpl-hold-resolve")
def bnpl_hold_resolve(
    hold_id: Annotated[str, typer.Option("--hold-id", help="Installment plan hold ID.")],
    outcome: Annotated[
        str,
        typer.Option("--outcome", help="Resolution outcome (released or confirmed_fpd_cancelled)."),
    ],
    note: Annotated[str, typer.Option("--note", help="Audit note.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to BNPL state JSON file."),
    ] = Path("bnpl_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Resolve an active BNPL installment plan hold."""
    engine, store = _load_bnpl_state(store_file)
    try:
        hold = engine.resolve_hold(hold_id, outcome=outcome, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Installment Plan Hold {hold.hold_id}: {hold.status}")
        if hold.resolution_note:
            typer.echo(f"  Note: {hold.resolution_note}")
    else:
        typer.echo(json.dumps(hold.to_dict(), indent=2))


@app.command("bnpl-summary")
def bnpl_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to BNPL state JSON file."),
    ] = Path("bnpl_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of BNPL stacking/FPD evaluations and installment holds."""
    _, store = _load_bnpl_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("BNPL & Installment Stacking Defense Summary:")
        typer.echo(f"  Assessments:         {summary_data['total_assessments']}")
        typer.echo(f"  Installment Holds:   {summary_data['total_holds']}")
        typer.echo(f"  Protected Principal: {summary_data['protected_principal_amount']:.2f}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_gift_card_state(
    store_file: Path,
) -> tuple[GiftCardFraudDefenseEngine, GiftCardFraudStore]:
    """Load persisted GiftCardFraudStore or create an empty store."""
    store = GiftCardFraudStore.load(store_file) if store_file.exists() else GiftCardFraudStore()
    return GiftCardFraudDefenseEngine(store=store), store


@app.command("gift-card-evaluate")
def gift_card_evaluate(
    account_id: Annotated[str, typer.Option("--account", help="Account identifier.")],
    card_id: Annotated[str, typer.Option("--card", help="Gift-card identifier.")],
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")],
    amount: Annotated[float, typer.Option("--amount", help="Transaction amount.")],
    action_type: Annotated[
        GiftCardActionType, typer.Option("--action", help="Gift-card action type.")
    ] = GiftCardActionType.PURCHASE,
    card_type: Annotated[
        GiftCardType, typer.Option("--card-type", help="Gift-card instrument type.")
    ] = GiftCardType.DIGITAL_EGIFT,
    quantity: Annotated[int, typer.Option("--quantity", help="Number of cards.")] = 1,
    purchaser_email: Annotated[
        str, typer.Option("--purchaser-email", help="Purchaser email address.")
    ] = "",
    recipient_email: Annotated[
        str, typer.Option("--recipient-email", help="Recipient email address.")
    ] = "",
    device_id: Annotated[str, typer.Option("--device", help="Device identifier.")] = "",
    ip_address: Annotated[str, typer.Option("--ip", help="Client IP address.")] = "",
    pin_check_failed: Annotated[
        bool, typer.Option("--pin-failed", help="Whether a PIN verification failed.")
    ] = False,
    account_age_hours: Annotated[
        float, typer.Option("--account-age-hours", help="Account age in hours.")
    ] = 720.0,
    prior_fraud: Annotated[
        bool, typer.Option("--prior-fraud", help="Flag account/card as prior confirmed fraud.")
    ] = False,
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to gift-card state JSON file."),
    ] = Path("gift_card_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a gift-card or stored-value event for laundering, enumeration, or cash-out."""
    engine, store = _load_gift_card_state(store_file)
    try:
        event = GiftCardEvent(
            account_id=account_id,
            card_id=card_id,
            merchant_id=merchant_id,
            amount=amount,
            action_type=action_type,
            card_type=card_type,
            quantity=quantity,
            purchaser_email=purchaser_email,
            recipient_email=recipient_email,
            device_id=device_id,
            ip_address=ip_address,
            pin_check_failed=pin_check_failed,
            account_age_hours=account_age_hours,
            prior_fraud_flag=prior_fraud,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_event(event)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Gift-Card Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score: {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level: {GiftCardRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Action:     {GiftCardDefenseAction(assessment.defense_action).value}")
        if assessment.freeze_id:
            typer.echo(f"  Freeze ID:  {assessment.freeze_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("gift-card-freeze-resolve")
def gift_card_freeze_resolve(
    freeze_id: Annotated[str, typer.Option("--freeze-id", help="Gift-card freeze ID.")],
    outcome: Annotated[
        str,
        typer.Option("--outcome", help="Resolution outcome (released or confirmed_fraud_revoked)."),
    ],
    note: Annotated[str, typer.Option("--note", help="Audit note.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to gift-card state JSON file."),
    ] = Path("gift_card_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Resolve an active gift-card freeze."""
    engine, store = _load_gift_card_state(store_file)
    try:
        freeze = engine.resolve_freeze(freeze_id, outcome=outcome, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Gift-Card Freeze {freeze.freeze_id}: {freeze.status}")
        if freeze.resolution_note:
            typer.echo(f"  Note: {freeze.resolution_note}")
    else:
        typer.echo(json.dumps(freeze.to_dict(), indent=2))


@app.command("gift-card-summary")
def gift_card_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to gift-card state JSON file."),
    ] = Path("gift_card_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of gift-card fraud evaluations and freezes."""
    _, store = _load_gift_card_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("Gift-Card & Stored-Value Defense Summary:")
        typer.echo(f"  Assessments:      {summary_data['total_assessments']}")
        typer.echo(f"  Freezes:          {summary_data['total_freezes']}")
        typer.echo(f"  Protected Amount: {summary_data['protected_amount']:.2f}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_refund_state(
    store_file: Path,
) -> tuple[RefundFraudDefenseEngine, RefundFraudStore]:
    """Load persisted RefundFraudStore or create an empty store."""
    store = RefundFraudStore.load(store_file) if store_file.exists() else RefundFraudStore()
    return RefundFraudDefenseEngine(store=store), store


@app.command("refund-evaluate")
def refund_evaluate(
    account_id: Annotated[str, typer.Option("--account", help="Account identifier.")],
    order_id: Annotated[str, typer.Option("--order", help="Order identifier.")],
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")],
    refund_amount: Annotated[float, typer.Option("--amount", help="Refund amount.")],
    original_purchase_amount: Annotated[
        float, typer.Option("--purchase-amount", help="Original purchase amount.")
    ] = 0.0,
    action_type: Annotated[
        RefundActionType, typer.Option("--action", help="Refund action type.")
    ] = RefundActionType.FULL_REFUND,
    refund_method: Annotated[
        RefundMethod, typer.Option("--method", help="Refund payout method.")
    ] = RefundMethod.ORIGINAL_CARD,
    original_card_fingerprint: Annotated[
        str, typer.Option("--orig-card-fp", help="Original card fingerprint.")
    ] = "",
    payout_card_fingerprint: Annotated[
        str, typer.Option("--payout-card-fp", help="Payout card fingerprint.")
    ] = "",
    receipt_verified: Annotated[
        bool, typer.Option("--receipt-verified/--no-receipt", help="Receipt verified flag.")
    ] = True,
    item_returned: Annotated[
        bool, typer.Option("--item-returned/--no-item", help="Item physically returned flag.")
    ] = True,
    approving_employee_id: Annotated[
        str, typer.Option("--employee", help="Approving employee identifier.")
    ] = "",
    device_id: Annotated[str, typer.Option("--device", help="Device identifier.")] = "",
    ip_address: Annotated[str, typer.Option("--ip", help="Client IP address.")] = "",
    days_since_purchase: Annotated[
        float, typer.Option("--days-since-purchase", help="Days elapsed since purchase.")
    ] = 0.0,
    prior_fraud: Annotated[
        bool, typer.Option("--prior-fraud", help="Flag entity as prior confirmed fraud.")
    ] = False,
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to refund fraud state JSON file."),
    ] = Path("refund_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a refund, return, or credit-voucher event for abuse and collusion."""
    engine, store = _load_refund_state(store_file)
    try:
        event = RefundEvent(
            account_id=account_id,
            order_id=order_id,
            merchant_id=merchant_id,
            refund_amount=refund_amount,
            original_purchase_amount=original_purchase_amount,
            action_type=action_type,
            refund_method=refund_method,
            original_card_fingerprint=original_card_fingerprint,
            payout_card_fingerprint=payout_card_fingerprint,
            receipt_verified=receipt_verified,
            item_returned=item_returned,
            approving_employee_id=approving_employee_id,
            device_id=device_id,
            ip_address=ip_address,
            days_since_purchase=days_since_purchase,
            prior_fraud_flag=prior_fraud,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_event(event)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Refund Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score: {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level: {RefundRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Action:     {RefundDefenseAction(assessment.defense_action).value}")
        if assessment.hold_id:
            typer.echo(f"  Hold ID:    {assessment.hold_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("refund-hold-resolve")
def refund_hold_resolve(
    hold_id: Annotated[str, typer.Option("--hold-id", help="Refund hold ID.")],
    outcome: Annotated[
        str,
        typer.Option("--outcome", help="Resolution outcome (released or confirmed_fraud_denied)."),
    ],
    note: Annotated[str, typer.Option("--note", help="Audit note.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to refund fraud state JSON file."),
    ] = Path("refund_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Resolve an active refund payout hold."""
    engine, store = _load_refund_state(store_file)
    try:
        hold = engine.resolve_hold(hold_id, outcome=outcome, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Refund Hold {hold.hold_id}: {hold.status}")
        if hold.resolution_note:
            typer.echo(f"  Note: {hold.resolution_note}")
    else:
        typer.echo(json.dumps(hold.to_dict(), indent=2))


@app.command("refund-summary")
def refund_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to refund fraud state JSON file."),
    ] = Path("refund_fraud_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of refund fraud evaluations and payout holds."""
    _, store = _load_refund_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("Refund & Return Fraud Defense Summary:")
        typer.echo(f"  Assessments:      {summary_data['total_assessments']}")
        typer.echo(f"  Holds:            {summary_data['total_holds']}")
        typer.echo(f"  Protected Amount: {summary_data['protected_amount']:.2f}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _load_subscription_state(
    store_file: Path,
) -> tuple[SubscriptionAbuseDefenseEngine, SubscriptionAbuseStore]:
    """Load persisted SubscriptionAbuseStore or create an empty store."""
    store = (
        SubscriptionAbuseStore.load(store_file) if store_file.exists() else SubscriptionAbuseStore()
    )
    return SubscriptionAbuseDefenseEngine(store=store), store


@app.command("subscription-evaluate")
def subscription_evaluate(
    account_id: Annotated[str, typer.Option("--account", help="Account identifier.")],
    subscription_id: Annotated[str, typer.Option("--subscription", help="Subscription ID.")],
    merchant_id: Annotated[str, typer.Option("--merchant", help="Merchant identifier.")],
    amount: Annotated[float, typer.Option("--amount", help="Subscription amount.")],
    action_type: Annotated[
        SubscriptionActionType, typer.Option("--action", help="Subscription action type.")
    ] = SubscriptionActionType.TRIAL_SIGNUP,
    plan_tier: Annotated[
        PlanTier, typer.Option("--tier", help="Subscription plan tier.")
    ] = PlanTier.FREE_TRIAL,
    card_fingerprint: Annotated[str, typer.Option("--card-fp", help="Card fingerprint.")] = "",
    email: Annotated[str, typer.Option("--email", help="Subscriber email address.")] = "",
    device_id: Annotated[str, typer.Option("--device", help="Device identifier.")] = "",
    ip_address: Annotated[str, typer.Option("--ip", help="Client IP address.")] = "",
    virtual_card: Annotated[
        bool, typer.Option("--virtual-card", help="Virtual or prepaid card flag.")
    ] = False,
    rebill_failed: Annotated[
        bool, typer.Option("--rebill-failed", help="Failed re-bill attempt flag.")
    ] = False,
    prior_abuse: Annotated[
        bool, typer.Option("--prior-abuse", help="Prior confirmed abuse flag.")
    ] = False,
    tenant_id: Annotated[
        str, typer.Option("--tenant", "-t", help="Tenant identifier.")
    ] = "default",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to subscription abuse state JSON file."),
    ] = Path("subscription_abuse_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Evaluate a subscription or free-trial event for farming, cycling, or churn abuse."""
    engine, store = _load_subscription_state(store_file)
    try:
        event = SubscriptionEvent(
            account_id=account_id,
            subscription_id=subscription_id,
            merchant_id=merchant_id,
            amount=amount,
            action_type=action_type,
            plan_tier=plan_tier,
            card_fingerprint=card_fingerprint,
            email=email,
            device_id=device_id,
            ip_address=ip_address,
            is_virtual_or_prepaid_card=virtual_card,
            rebill_failed=rebill_failed,
            prior_abuse_flag=prior_abuse,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        _abort(str(exc))
    assessment = engine.evaluate_event(event)
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Subscription Assessment {assessment.assessment_id}:")
        typer.echo(f"  Risk Score: {assessment.risk_score:.4f}")
        typer.echo(f"  Risk Level: {SubscriptionRiskLevel(assessment.risk_level).value}")
        typer.echo(f"  Action:     {SubscriptionDefenseAction(assessment.defense_action).value}")
        if assessment.freeze_id:
            typer.echo(f"  Freeze ID:  {assessment.freeze_id}")
    else:
        typer.echo(json.dumps(assessment.to_dict(), indent=2))


@app.command("subscription-freeze-resolve")
def subscription_freeze_resolve(
    freeze_id: Annotated[str, typer.Option("--freeze-id", help="Subscription freeze ID.")],
    outcome: Annotated[
        str,
        typer.Option("--outcome", help="Resolution outcome (released or confirmed_abuse_revoked)."),
    ],
    note: Annotated[str, typer.Option("--note", help="Audit note.")] = "",
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to subscription abuse state JSON file."),
    ] = Path("subscription_abuse_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Resolve an active subscription freeze."""
    engine, store = _load_subscription_state(store_file)
    try:
        freeze = engine.resolve_freeze(freeze_id, outcome=outcome, note=note)
    except (KeyError, ValueError) as exc:
        _abort(str(exc))
    store.save(store_file)
    if output_format.lower() == "table":
        typer.echo(f"Subscription Freeze {freeze.freeze_id}: {freeze.status}")
        if freeze.resolution_note:
            typer.echo(f"  Note: {freeze.resolution_note}")
    else:
        typer.echo(json.dumps(freeze.to_dict(), indent=2))


@app.command("subscription-summary")
def subscription_summary(
    tenant_id: Annotated[
        str | None, typer.Option("--tenant", "-t", help="Optional tenant filter.")
    ] = None,
    store_file: Annotated[
        Path,
        typer.Option("--store-file", "-s", help="Path to subscription abuse state JSON file."),
    ] = Path("subscription_abuse_store.json"),
    output_format: Annotated[
        str, typer.Option("--format", "-f", help="Output format (table or json).")
    ] = "table",
) -> None:
    """Display summary metrics of subscription abuse evaluations and freezes."""
    _, store = _load_subscription_state(store_file)
    summary_data = store.summary(tenant_id=tenant_id)
    if output_format.lower() == "table":
        typer.echo("Subscription & Free-Trial Abuse Defense Summary:")
        typer.echo(f"  Assessments:      {summary_data['total_assessments']}")
        typer.echo(f"  Freezes:          {summary_data['total_freezes']}")
        typer.echo(f"  Protected Amount: {summary_data['protected_amount']:.2f}")
        for level_key, cnt in summary_data["by_risk_level"].items():
            typer.echo(f"    {level_key:16s}: {cnt}")
    else:
        typer.echo(json.dumps(summary_data, indent=2))


def _abort(message: str) -> NoReturn:

    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(code=2)


def _guard_output(output: Path | None, overwrite: bool) -> None:
    """Refuse to replace an existing report file without explicit opt-in."""
    if output is not None and output.exists() and not overwrite:
        _abort(f"Output already exists: {output}. Pass --overwrite to replace it.")


def _emit_report(report_json: str, output: Path | None) -> None:
    """Atomically persist a JSON report when requested, then print it."""
    if output is not None:
        _atomic_write_text(report_json + "\n", output)
    typer.echo(report_json)


def _atomic_write_csv(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        frame.to_csv(temporary, index=False)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(content: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    app()
