from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection import __version__
from fraud_detection.api import (
    API_KEYS_ENVIRONMENT_VARIABLE,
    AUDIT_LOG_ENVIRONMENT_VARIABLE,
    CANARY_AUTO_ROLLBACK_ENVIRONMENT_VARIABLE,
    CANARY_MAX_DISCREPANCY_ENVIRONMENT_VARIABLE,
    CANARY_MAX_DIVERGENCE_ENVIRONMENT_VARIABLE,
    CHALLENGER_MODEL_PATH_ENVIRONMENT_VARIABLE,
    CHALLENGER_WEIGHT_ENVIRONMENT_VARIABLE,
    CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE,
    CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE,
    CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE,
    CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE,
    DEGRADED_MODE_ENVIRONMENT_VARIABLE,
    ENABLE_CHAOS_HEADER_ENVIRONMENT_VARIABLE,
    FEATURE_STORE_PATH_ENVIRONMENT_VARIABLE,
    MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE,
    MAX_REQUEST_BODY_BYTES,
    MODEL_PATH_ENVIRONMENT_VARIABLE,
    PIPELINE_ENABLED_ENVIRONMENT_VARIABLE,
    PROCESS_TIME_HEADER,
    RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE,
    RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE,
    REQUEST_ID_HEADER,
    ROUTING_ENTITY_KEY_ENVIRONMENT_VARIABLE,
    ROUTING_STRATEGY_ENVIRONMENT_VARIABLE,
    SHADOW_MODEL_PATH_ENVIRONMENT_VARIABLE,
    CircuitBreaker,
    _api_key_is_valid,
    _drain_shadow_tasks,
    _RateLimiter,
    app_from_environment,
    create_app,
)
from fraud_detection.audit import JsonlAuditSink
from fraud_detection.data import ValidatedDataset, generate_synthetic_data, validate_frame
from fraud_detection.features import (
    FeatureDefinition,
    FeatureSnapshot,
    FeatureType,
    FeatureView,
    FileFeatureStore,
    InMemoryFeatureStore,
)
from fraud_detection.graph import (
    EntityGraph,
    FraudRingDetector,
    GraphConfig,
)
from fraud_detection.model import FraudModel, save_model, train_model, validate_artifact
from fraud_detection.recalibration import PlattRecalibrator
from fraud_detection.retraining import (
    ATTESTATION_FILENAME,
    ChallengerTrainer,
    RetrainingConfig,
    RetrainingError,
    export_certified_candidate,
)
from fraud_detection.routing import TrafficSplitStrategy
from fraud_detection.rules import (
    DecisionRule,
    RuleAction,
    RuleCondition,
    RuleOperator,
    RulePrecedence,
    RuleSet,
)
from fraud_detection.signing import load_private_key, load_public_key, write_keypair
from fraud_detection.telemetry import TraceContext, TraceSpan
from fraud_detection.trust import TrustBundle, write_trust_bundle
from fraud_detection.velocity import VelocityConfig, VelocityWindow


class _RecordingTraceExporter:
    def __init__(self) -> None:
        self.spans: list[TraceSpan] = []

    def export(self, span: TraceSpan) -> None:
        self.spans.append(span)


class _FailingTraceExporter:
    def export(self, _span: TraceSpan) -> None:
        raise RuntimeError("collector unavailable")


@pytest.fixture(scope="module")
def api_context() -> tuple[TestClient, FraudModel, ValidatedDataset]:
    dataset = validate_frame(generate_synthetic_data(rows=800, fraud_rate=0.1))
    model = train_model(dataset)
    return TestClient(create_app(model=model)), model, dataset


@pytest.fixture(scope="module")
def client(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> Iterator[TestClient]:
    test_client, _, _ = api_context
    with test_client:
        yield test_client


def test_health_reports_loaded_model(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "service_version": __version__,
        "model_created_at": model.metadata["created_at"],
        "feature_count": 30,
        "threshold": model.threshold,
    }


def test_live_reports_process_liveness(client: TestClient) -> None:
    response = client.get("/live")

    assert response.status_code == 200
    assert response.json() == {"status": "alive", "service_version": __version__}


def test_ready_reports_loaded_model(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context

    response = client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["service_version"] == __version__
    assert body["model_created_at"] == model.metadata["created_at"]
    assert body["feature_count"] == 30
    assert body["threshold"] == model.threshold


def test_ready_returns_503_when_circuit_open_with_raise_fallback(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    cb = CircuitBreaker(failure_threshold=1)
    cb.trip()
    app = create_app(model=model, circuit_breaker=cb, fallback_mode="raise")

    with TestClient(app) as test_client:
        response = test_client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert "Circuit breaker is open" in body["detail"]
    assert body["circuit_breaker"]["state"] == "open"


def test_ready_stays_available_with_open_circuit_and_constant_fallback(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    cb = CircuitBreaker(failure_threshold=1)
    cb.trip()
    app = create_app(model=model, circuit_breaker=cb, fallback_mode="constant")

    with TestClient(app) as test_client:
        response = test_client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["degraded_mode"] is True
    assert body["circuit_breaker"]["state"] == "open"


def test_traceparent_is_continued_and_span_is_exported(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    exporter = _RecordingTraceExporter()
    incoming = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"

    with TestClient(create_app(model=model, trace_exporter=exporter)) as trace_client:
        response = trace_client.get("/health", headers={"traceparent": incoming})

    assert response.status_code == 200
    returned_context = TraceContext.from_traceparent(response.headers["traceparent"])
    assert returned_context.trace_id == "0123456789abcdef0123456789abcdef"
    assert returned_context.span_id != "0123456789abcdef"
    assert len(exporter.spans) == 1
    span = exporter.spans[0]
    assert span.context == returned_context
    assert span.parent_span_id == "0123456789abcdef"
    assert span.attributes["http.response.status_code"] == 200
    assert span.attributes["fraud.model_version"] == model.metadata["dataset_fingerprint"][:12]


def test_invalid_traceparent_starts_new_trace_and_export_failure_is_isolated(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context

    with TestClient(create_app(model=model, trace_exporter=_FailingTraceExporter())) as client:
        response = client.get("/health", headers={"traceparent": "invalid"})

    assert response.status_code == 200
    context = TraceContext.from_traceparent(response.headers["traceparent"])
    assert context.trace_id != "invalid"


def test_otlp_environment_configures_optional_exporter(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    configured: dict[str, object] = {}

    class _ConfiguredExporter(_RecordingTraceExporter):
        def __init__(
            self,
            endpoint: str,
            *,
            service_name: str,
            timeout_seconds: float,
        ) -> None:
            super().__init__()
            configured.update(
                endpoint=endpoint,
                service_name=service_name,
                timeout_seconds=timeout_seconds,
            )

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector:4318")
    monkeypatch.setenv("OTEL_SERVICE_NAME", "fraud-api")
    monkeypatch.setenv("FRAUD_OTLP_TIMEOUT_SECONDS", "0.25")
    monkeypatch.setattr("fraud_detection.api.OTLPHttpTraceExporter", _ConfiguredExporter)

    with TestClient(create_app(model=model)) as configured_client:
        response = configured_client.get("/health")

    assert response.status_code == 200
    assert configured == {
        "endpoint": "http://collector:4318",
        "service_name": "fraud-api",
        "timeout_seconds": 0.25,
    }


def test_admission_gate_runs_before_model_load(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, model, _ = api_context
    signed_model = deepcopy(model)
    signed_model.metadata["lineage"].update(
        {"git_commit": "b" * 40, "git_repository": "https://example.test/admission.git"}
    )
    artifact_path = tmp_path / "artifact"
    save_model(signed_model, artifact_path)
    private_key_path = tmp_path / "private.pem"
    public_key_path = tmp_path / "public.pem"
    write_keypair(private_key_path, public_key_path)
    report = validate_artifact(artifact_path, strict=True)
    attestation_path = tmp_path / "attestation.json"
    attestation_path.write_text(
        json.dumps(
            report.to_attestation(signing_key=load_private_key(private_key_path)),
            indent=2,
        ),
        encoding="utf-8",
    )
    bundle_path = tmp_path / "trust-bundle.json"
    write_trust_bundle(
        bundle_path,
        TrustBundle.from_public_keys((load_public_key(public_key_path),)),
    )

    with TestClient(
        create_app(
            model_path=artifact_path,
            attestation_path=attestation_path,
            trust_bundle_path=bundle_path,
        )
    ) as admitted_client:
        assert admitted_client.get("/health").status_code == 200

    tampered = json.loads(attestation_path.read_text(encoding="utf-8"))
    tampered["status"] = "FAILED"
    attestation_path.write_text(json.dumps(tampered), encoding="utf-8")
    blocked_app = create_app(
        model_path=tmp_path / "missing-model",
        attestation_path=attestation_path,
        trust_bundle_path=bundle_path,
    )
    with pytest.raises(RuntimeError, match="Deployment admission failed"), TestClient(blocked_app):
        pass


def test_admission_paths_must_be_configured_together(api_context) -> None:
    _, model, _ = api_context
    with pytest.raises(ValueError, match="must be configured together"):
        create_app(model=model, attestation_path="attestation.json")


def test_predict_scores_ordered_batch(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:3].to_dict(orient="records")

    response = client.post("/v1/predict", json={"transactions": records})

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == model.metadata["dataset_fingerprint"][:12]
    assert body["threshold"] == model.threshold
    assert len(body["predictions"]) == 3
    assert all(0 <= item["fraud_probability"] <= 1 for item in body["predictions"])
    assert all(isinstance(item["is_fraud"], bool) for item in body["predictions"])


def test_predict_defaults_to_tuned_threshold(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:3].to_dict(orient="records")

    response = client.post("/v1/predict", json={"transactions": records})

    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == model.threshold
    assert body["model_threshold"] == model.threshold


def test_predict_supports_threshold_override(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:3].to_dict(orient="records")

    response = client.post("/v1/predict", json={"transactions": records, "threshold": 0.0})

    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == 0.0
    assert body["model_threshold"] == model.threshold
    assert all(item["is_fraud"] for item in body["predictions"])


@pytest.mark.parametrize("threshold", [-0.1, 1.5, "high"])
def test_predict_rejects_invalid_threshold_override(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    threshold: object,
) -> None:
    _, _, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")

    response = client.post("/v1/predict", json={"transactions": records, "threshold": threshold})

    assert response.status_code == 422


def test_score_returns_single_prediction(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    response = client.post("/v1/score", json={"transaction": record})

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == model.metadata["dataset_fingerprint"][:12]
    assert body["threshold"] == model.threshold
    assert body["model_threshold"] == model.threshold
    assert 0 <= body["prediction"]["fraud_probability"] <= 1
    assert isinstance(body["prediction"]["is_fraud"], bool)
    assert body["prediction"]["contributions"] is None


def test_score_supports_explain_and_threshold_override(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    response = client.post(
        "/v1/score",
        json={
            "transaction": record,
            "explain": True,
            "explain_llm": True,
            "threshold": 0.0,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["threshold"] == 0.0
    assert body["model_threshold"] == model.threshold
    assert body["prediction"]["is_fraud"] is True
    assert set(body["prediction"]["contributions"]) == set(model.feature_names)
    assert "Top contributing factors:" in body["prediction"]["explanation"]


def test_predict_supports_natural_language_explanation(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, _, dataset = api_context
    records = dataset.features.iloc[:2].to_dict(orient="records")

    response = client.post(
        "/v1/predict",
        json={"transactions": records, "explain_llm": True, "threshold": 0.0},
    )

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert all(item["is_fraud"] for item in predictions)
    assert all("Top contributing factors:" in item["explanation"] for item in predictions)
    assert all(item["contributions"] is None for item in predictions)


@pytest.mark.parametrize(
    "payload",
    [
        {"transaction": {"wrong": 1.0}},
        {"transaction": {}, "threshold": 1.5},
        {"transactions": []},
    ],
)
def test_score_rejects_invalid_requests(client: TestClient, payload: dict[str, object]) -> None:
    response = client.post("/v1/score", json=payload)

    assert response.status_code == 422


def test_score_counts_toward_prediction_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    single = dataset.features.iloc[:1].to_dict(orient="records")[0]
    isolated_app = create_app(model=model)

    with TestClient(isolated_app) as isolated_client:
        isolated_client.post("/v1/score", json={"transaction": single})
        response = isolated_client.get("/metrics")

    assert response.status_code == 200
    body = response.text
    assert 'http_requests_total{method="POST",path="/v1/score",status_code="200"} 1.0' in body
    fraud_count = float(
        next(
            line.rsplit(" ", 1)[1]
            for line in body.splitlines()
            if line.startswith('fraud_predictions_total{is_fraud="true"}')
        )
    )
    legitimate_count = float(
        next(
            line.rsplit(" ", 1)[1]
            for line in body.splitlines()
            if line.startswith('fraud_predictions_total{is_fraud="false"}')
        )
    )
    assert fraud_count + legitimate_count == 1


def test_predict_returns_actionable_schema_error(client: TestClient) -> None:
    response = client.post("/v1/predict", json={"transactions": [{"wrong": 1.0}]})

    assert response.status_code == 422
    assert "Input schema does not match" in response.json()["detail"]


@pytest.mark.parametrize("invalid_value", ["1.25", True, float("inf")])
def test_predict_rejects_coerced_or_non_finite_feature_values(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    invalid_value: object,
) -> None:
    _, _, dataset = api_context
    transaction = dataset.features.iloc[0].to_dict()
    transaction["V1"] = invalid_value

    payload = {"transactions": [transaction]}
    if invalid_value == float("inf"):
        response = client.post(
            "/v1/predict",
            content=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
    else:
        response = client.post("/v1/predict", json=payload)

    assert response.status_code == 422
    assert all("input" not in error for error in response.json()["detail"])


@pytest.mark.parametrize(
    "payload",
    [
        {"transactions": []},
        {"transactions": [{"V1": "not-a-number"}]},
        {"transactions": [{}]},
        {"transactions": [{"V1": 1.0}], "unexpected": True},
    ],
)
def test_predict_rejects_invalid_request_shape(client: TestClient, payload: object) -> None:
    response = client.post("/v1/predict", json=payload)

    assert response.status_code == 422


def test_api_rejects_declared_oversized_body_with_request_context(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/predict",
        content=b"{}",
        headers={
            "Content-Length": str(MAX_REQUEST_BODY_BYTES + 1),
            "Content-Type": "application/json",
            REQUEST_ID_HEADER: "oversized-request",
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"].endswith("-byte limit.")
    assert response.headers[REQUEST_ID_HEADER] == "oversized-request"
    assert float(response.headers[PROCESS_TIME_HEADER]) >= 0


@pytest.mark.parametrize("content_length", ["not-a-number", "-1"])
def test_api_rejects_malformed_content_length_header(
    client: TestClient,
    content_length: str,
) -> None:
    response = client.post(
        "/v1/predict",
        content=b"{}",
        headers={"Content-Length": content_length, "Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid Content-Length."


def test_api_logs_and_answers_unhandled_errors_with_correlation_headers(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, model, dataset = api_context

    class _BrokenModel:
        feature_names = model.feature_names
        threshold = model.threshold
        metadata = model.metadata

        def validate_features(self, features: pd.DataFrame) -> pd.DataFrame:
            return model.validate_features(features)

        def predict_probabilities(self, _features: object) -> None:
            raise RuntimeError("boom")

    broken_app = create_app(model=cast(FraudModel, _BrokenModel()))
    with (
        caplog.at_level(logging.ERROR, logger="fraud_detection.api"),
        TestClient(broken_app) as broken_client,
    ):
        response = broken_client.post(
            "/v1/predict",
            json={"transactions": dataset.features.iloc[:1].to_dict(orient="records")},
            headers={REQUEST_ID_HEADER: "failed-request"},
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert response.headers[REQUEST_ID_HEADER] == "failed-request"
    assert float(response.headers[PROCESS_TIME_HEADER]) >= 0
    assert response.headers["traceparent"].startswith("00-")
    assert "request_failed" in caplog.text
    assert "failed-request" in caplog.text
    assert "boom" not in response.text


def test_metrics_endpoint_reports_request_and_prediction_counters(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    isolated_app = create_app(model=model)

    with TestClient(isolated_app) as isolated_client:
        isolated_client.get("/health")
        isolated_client.post(
            "/v1/predict",
            json={"transactions": dataset.features.iloc[:5].to_dict(orient="records")},
        )
        response = isolated_client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert 'http_requests_total{method="GET",path="/health",status_code="200"} 1.0' in body
    assert 'http_requests_total{method="POST",path="/v1/predict",status_code="200"} 1.0' in body
    fraud_count = float(
        next(
            line.rsplit(" ", 1)[1]
            for line in body.splitlines()
            if line.startswith('fraud_predictions_total{is_fraud="true"}')
        )
    )
    legitimate_count = float(
        next(
            line.rsplit(" ", 1)[1]
            for line in body.splitlines()
            if line.startswith('fraud_predictions_total{is_fraud="false"}')
        )
    )
    assert fraud_count + legitimate_count == 5


def test_metrics_do_not_create_a_series_per_undeclared_path(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as test_client:
        for index in range(5):
            assert test_client.get(f"/nope-{index}-{'a' * 40}").status_code == 404
        body = test_client.get("/metrics").text

    assert 'http_requests_total{method="GET",path="unmatched",status_code="404"} 5.0' in body
    assert "nope-" not in body


def test_metrics_endpoint_records_unhandled_errors_as_500(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context

    class _BrokenModel:
        feature_names = model.feature_names
        threshold = model.threshold
        metadata = model.metadata

        def validate_features(self, features: pd.DataFrame) -> pd.DataFrame:
            return model.validate_features(features)

        def predict_probabilities(self, _features: object) -> None:
            raise RuntimeError("boom")

    broken_app = create_app(model=cast(FraudModel, _BrokenModel()))
    with TestClient(broken_app, raise_server_exceptions=False) as broken_client:
        broken_client.post(
            "/v1/predict",
            json={"transactions": dataset.features.iloc[:1].to_dict(orient="records")},
        )
        response = broken_client.get("/metrics")

    assert 'http_requests_total{method="POST",path="/v1/predict",status_code="500"} 1.0' in (
        response.text
    )


def test_api_rejects_chunked_body_that_crosses_limit(client: TestClient) -> None:
    def oversized_body() -> Iterator[bytes]:
        yield b'{"transactions":[{"x":"'
        yield b"x" * MAX_REQUEST_BODY_BYTES
        yield b'"}]}'

    response = client.post(
        "/v1/predict",
        content=oversized_body(),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413


def test_openapi_describes_versioned_prediction_endpoint(client: TestClient) -> None:
    document = client.get("/openapi.json").json()

    assert document["info"]["version"] == __version__
    assert "/v1/predict" in document["paths"]
    assert "/v1/score" in document["paths"]
    assert "/live" in document["paths"]
    assert "/ready" in document["paths"]


def test_request_context_propagates_safe_correlation_id(client: TestClient) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: "audit-request_123"})

    assert response.headers[REQUEST_ID_HEADER] == "audit-request_123"
    assert float(response.headers[PROCESS_TIME_HEADER]) >= 0


def test_request_context_replaces_unsafe_correlation_id(client: TestClient) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: "unsafe id value"})

    generated_request_id = response.headers[REQUEST_ID_HEADER]
    assert generated_request_id != "unsafe id value"
    assert len(generated_request_id) == 32
    assert generated_request_id.isalnum()


def test_environment_factory_loads_persisted_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    artifact_directory = tmp_path / "artifact"
    save_model(model, artifact_directory)
    monkeypatch.setenv(MODEL_PATH_ENVIRONMENT_VARIABLE, str(artifact_directory))

    with TestClient(app_from_environment()) as environment_client:
        response = environment_client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_created_at"] == model.metadata["created_at"]


def test_environment_factory_requires_model_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MODEL_PATH_ENVIRONMENT_VARIABLE, raising=False)

    with (
        pytest.raises(RuntimeError, match="No model configured"),
        TestClient(app_from_environment()),
    ):
        pass


def test_predict_endpoint_supports_explain_parameter(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:3].to_dict(orient="records")

    response = client.post("/v1/predict", json={"transactions": records, "explain": True})

    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 3
    for prediction in body["predictions"]:
        assert "contributions" in prediction
        assert prediction["contributions"] is not None
        assert isinstance(prediction["contributions"], dict)
        assert set(prediction["contributions"].keys()) == set(model.feature_names)


def test_predict_endpoint_works_without_explain_parameter(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, _model, dataset = api_context
    records = dataset.features.iloc[:3].to_dict(orient="records")

    response = client.post("/v1/predict", json={"transactions": records})

    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 3
    for prediction in body["predictions"]:
        assert "contributions" in prediction
        assert prediction["contributions"] is None


def test_api_key_middleware_allows_valid_key(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model, api_keys=["valid-key"])

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/predict",
            json={"transactions": records},
            headers={"X-API-Key": "valid-key"},
        )

    assert response.status_code == 200


def test_api_key_middleware_rejects_invalid_key(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model, api_keys=["valid-key"])

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/predict",
            json={"transactions": records},
            headers={"X-API-Key": "invalid-key"},
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_api_key_middleware_rejects_missing_key(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model, api_keys=["valid-key"])

    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": records})

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_api_key_middleware_exempts_operational_endpoints(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model, api_keys=["valid-key"])

    with TestClient(app) as test_client:
        health = test_client.get("/health")
        metrics = test_client.get("/metrics")
        live = test_client.get("/live")
        ready = test_client.get("/ready")

    assert health.status_code == 200
    assert metrics.status_code == 200
    assert live.status_code == 200
    assert ready.status_code == 200


def test_api_key_validation_semantics() -> None:
    accepted = {"first-key", "second-key"}

    assert _api_key_is_valid("first-key", accepted) is True
    assert _api_key_is_valid("second-key", accepted) is True
    assert _api_key_is_valid("wrong-key", accepted) is False
    assert _api_key_is_valid(None, accepted) is False
    assert _api_key_is_valid("", accepted) is False
    assert _api_key_is_valid("first-key", set()) is False


def test_api_key_comparison_checks_every_configured_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import secrets as real_secrets

    original_compare_digest = real_secrets.compare_digest
    comparisons: list[tuple[bytes, bytes]] = []

    def counting_compare_digest(a: bytes, b: bytes) -> bool:
        comparisons.append((a, b))
        return original_compare_digest(a, b)

    monkeypatch.setattr("fraud_detection.api.secrets.compare_digest", counting_compare_digest)

    assert _api_key_is_valid("second-key", {"first-key", "second-key", "third-key"}) is True
    assert len(comparisons) == 3


def _slow_wrapper(
    model: FraudModel,
    *,
    started: threading.Event | None = None,
    release: threading.Event | None = None,
    delay_seconds: float = 0.0,
) -> MagicMock:
    wrapped = MagicMock(wraps=model)
    wrapped.metadata = model.metadata
    wrapped.threshold = model.threshold
    wrapped.feature_names = model.feature_names

    def slow_predict(frame: Any) -> Any:
        if started is not None:
            started.set()
        if release is not None:
            assert release.wait(timeout=10), "scoring release event was never set"
        elif delay_seconds > 0:
            time.sleep(delay_seconds)
        return model.predict_probabilities(frame)

    wrapped.predict_probabilities.side_effect = slow_predict
    return wrapped


def test_operational_probes_stay_responsive_during_scoring(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()
    started = threading.Event()
    release = threading.Event()
    slow_model = _slow_wrapper(model, started=started, release=release)
    app = create_app(model=slow_model)

    with TestClient(app) as test_client, ThreadPoolExecutor(max_workers=1) as pool:
        scoring = pool.submit(
            test_client.post,
            "/v1/predict",
            json={"transactions": [record]},
        )
        assert started.wait(timeout=10), "scoring never started"
        live = test_client.get("/live")
        ready = test_client.get("/ready")
        health = test_client.get("/health")
        release.set()
        response = scoring.result(timeout=15)

    assert live.status_code == 200
    assert ready.status_code == 200
    assert health.status_code == 200
    assert response.status_code == 200


def test_concurrent_scoring_requests_overlap_in_threadpool(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()
    lock = threading.Lock()
    active = 0
    max_active = 0

    wrapped = MagicMock(wraps=model)
    wrapped.metadata = model.metadata
    wrapped.threshold = model.threshold
    wrapped.feature_names = model.feature_names

    def tracked_predict(frame: Any) -> Any:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.2)
        with lock:
            active -= 1
        return model.predict_probabilities(frame)

    wrapped.predict_probabilities.side_effect = tracked_predict
    app = create_app(model=wrapped)

    with TestClient(app) as test_client, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            test_client.post,
            "/v1/score",
            json={"transaction": record},
        )
        second = pool.submit(
            test_client.post,
            "/v1/score",
            json={"transaction": record},
        )
        responses = [first.result(timeout=15), second.result(timeout=15)]

    assert [r.status_code for r in responses] == [200, 200]
    assert max_active >= 2, "scoring requests did not overlap on the threadpool"


def test_slow_audit_emit_does_not_block_probes(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    from fraud_detection.audit import AuditEvent, AuditSink

    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()
    emit_started = threading.Event()
    emit_release = threading.Event()

    class SlowSink:
        def emit(self, _event: AuditEvent) -> None:
            emit_started.set()
            assert emit_release.wait(timeout=10), "audit emit release was never set"

        def close(self) -> None:
            return None

    sink = SlowSink()
    app = create_app(model=model, audit_sink=cast(AuditSink, sink))

    with TestClient(app) as test_client, ThreadPoolExecutor(max_workers=1) as pool:
        scoring = pool.submit(
            test_client.post,
            "/v1/predict",
            json={"transactions": [record]},
        )
        assert emit_started.wait(timeout=10), "audit emit never started"
        live = test_client.get("/live")
        emit_release.set()
        response = scoring.result(timeout=15)

    assert live.status_code == 200
    assert response.status_code == 200


def test_concurrency_cap_sheds_load_with_503(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()
    started = threading.Event()
    release = threading.Event()
    slow_model = _slow_wrapper(model, started=started, release=release)
    app = create_app(model=slow_model, max_concurrent_scoring=1)

    with TestClient(app) as test_client, ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            test_client.post,
            "/v1/predict",
            json={"transactions": [record]},
        )
        assert started.wait(timeout=10), "first scoring never started"
        rejected = test_client.post("/v1/predict", json={"transactions": [record]})
        live = test_client.get("/live")
        release.set()
        accepted = first.result(timeout=15)

    assert accepted.status_code == 200
    assert rejected.status_code == 503
    assert rejected.json()["detail"] == "Too many concurrent scoring requests."
    assert rejected.headers["Retry-After"] == "1"
    assert live.status_code == 200

    metrics = test_client.get("/metrics")
    assert 'fraud_scoring_rejected_total{reason="concurrency_cap"} 1.0' in metrics.text


def test_concurrency_cap_reads_environment(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()
    started = threading.Event()
    release = threading.Event()
    slow_model = _slow_wrapper(model, started=started, release=release)
    monkeypatch.setenv(MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE, "1")
    app = create_app(model=slow_model)

    with TestClient(app) as test_client, ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            test_client.post,
            "/v1/predict",
            json={"transactions": [record]},
        )
        assert started.wait(timeout=10), "first scoring never started"
        rejected = test_client.post("/v1/score", json={"transaction": record})
        release.set()
        accepted = first.result(timeout=15)

    assert accepted.status_code == 200
    assert rejected.status_code == 503


def test_invalid_concurrency_configuration_is_rejected(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context

    with pytest.raises(ValueError, match="max_concurrent_scoring must be >= 0"):
        create_app(model=model, max_concurrent_scoring=-1)

    monkeypatch.setenv(MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE, "not-a-number")
    with pytest.raises(ValueError, match=MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE):
        create_app(model=model)

    monkeypatch.setenv(MAX_CONCURRENT_SCORING_ENVIRONMENT_VARIABLE, "-2")
    with pytest.raises(ValueError, match=">= 0"):
        create_app(model=model)


def test_rate_limit_middleware_allows_within_limit(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model, rate_limit_requests=5, rate_limit_window_seconds=60)

    with TestClient(app) as test_client:
        for expected_remaining in (4, 3, 2, 1, 0):
            response = test_client.post("/v1/predict", json={"transactions": records})
            assert response.status_code == 200
            assert response.headers["X-RateLimit-Limit"] == "5"
            assert response.headers["X-RateLimit-Remaining"] == str(expected_remaining)


def test_rate_limit_middleware_rejects_over_limit(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model, rate_limit_requests=2, rate_limit_window_seconds=60)

    with TestClient(app) as test_client:
        response1 = test_client.post("/v1/predict", json={"transactions": records})
        assert response1.status_code == 200
        response2 = test_client.post("/v1/predict", json={"transactions": records})
        assert response2.status_code == 200
        response3 = test_client.post("/v1/predict", json={"transactions": records})
        assert response3.status_code == 429
        assert response3.json()["detail"] == "Rate limit exceeded"
        assert response3.headers["X-RateLimit-Limit"] == "2"
        assert response3.headers["X-RateLimit-Remaining"] == "0"
        assert int(response3.headers["Retry-After"]) >= 0

        metrics = test_client.get("/metrics")
        assert 'fraud_scoring_rejected_total{reason="rate_limited"} 1.0' in metrics.text


def test_rate_limiter_evicts_idle_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = {"now": 1_000.0}
    monkeypatch.setattr("fraud_detection.api.time.time", lambda: clock["now"])
    monkeypatch.setattr("fraud_detection.api.RATE_LIMIT_TRACKED_KEY_LIMIT", 5)
    limiter = _RateLimiter(5, 60.0)

    for index in range(8):
        limiter.check(f"10.0.0.{index}")
    # Every client is still inside the window, so nothing may be dropped.
    assert limiter.tracked_clients == 8

    clock["now"] += 3_600
    assert limiter.check("10.0.9.9").remaining == 4
    assert limiter.tracked_clients == 1


def test_rate_limit_meters_unauthenticated_requests(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model, api_keys=["secret"], rate_limit_requests=1)

    with TestClient(app) as test_client:
        first = test_client.post("/v1/predict", json={"transactions": records})
        second = test_client.post("/v1/predict", json={"transactions": records})
        authenticated = test_client.post(
            "/v1/predict",
            json={"transactions": records},
            headers={"X-API-Key": "secret"},
        )
        live = test_client.get("/live")

    assert first.status_code == 401
    # The unauthenticated request above consumed the single unit of budget.
    assert second.status_code == 429
    assert second.headers["X-RateLimit-Remaining"] == "0"
    assert int(second.headers["Retry-After"]) >= 0
    assert authenticated.status_code == 429
    assert live.status_code == 200


def test_rate_limit_middleware_exempts_operational_endpoints(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model, rate_limit_requests=1, rate_limit_window_seconds=60)

    with TestClient(app) as test_client:
        first = test_client.get("/health")
        second = test_client.get("/health")
        live = test_client.get("/live")
        ready = test_client.get("/ready")
        metrics = test_client.get("/metrics")

    assert first.status_code == 200
    assert second.status_code == 200
    assert live.status_code == 200
    assert ready.status_code == 200
    assert metrics.status_code == 200
    assert "X-RateLimit-Limit" not in first.headers


def test_environment_configures_api_keys(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    monkeypatch.setenv(API_KEYS_ENVIRONMENT_VARIABLE, "env-key-1, env-key-2")

    app = create_app(model=model)
    with TestClient(app) as test_client:
        rejected = test_client.post("/v1/predict", json={"transactions": records})
        accepted = test_client.post(
            "/v1/predict",
            json={"transactions": records},
            headers={"X-API-Key": "env-key-2"},
        )

    assert rejected.status_code == 401
    assert accepted.status_code == 200


def test_explicit_api_keys_override_environment(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    monkeypatch.setenv(API_KEYS_ENVIRONMENT_VARIABLE, "env-key")

    app = create_app(model=model, api_keys=["explicit-key"])
    with TestClient(app) as test_client:
        rejected = test_client.post(
            "/v1/predict",
            json={"transactions": records},
            headers={"X-API-Key": "env-key"},
        )
        accepted = test_client.post(
            "/v1/predict",
            json={"transactions": records},
            headers={"X-API-Key": "explicit-key"},
        )

    assert rejected.status_code == 401
    assert accepted.status_code == 200


def test_environment_configures_rate_limiting(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:1].to_dict(orient="records")
    monkeypatch.setenv(RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE, "1")
    monkeypatch.setenv(RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE, "60")

    app = create_app(model=model)
    with TestClient(app) as test_client:
        first = test_client.post("/v1/predict", json={"transactions": records})
        second = test_client.post("/v1/predict", json={"transactions": records})

    assert first.status_code == 200
    assert first.headers["X-RateLimit-Limit"] == "1"
    assert second.status_code == 429


def test_invalid_rate_limit_environment_is_rejected(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE, "not-a-number")

    with pytest.raises(ValueError, match=RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE):
        create_app(model=model)


def test_negative_rate_limit_requests_environment_is_rejected(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(RATE_LIMIT_REQUESTS_ENVIRONMENT_VARIABLE, "-1")

    with pytest.raises(ValueError, match=">= 0"):
        create_app(model=model)


def test_invalid_rate_limit_window_environment_is_rejected(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE, "not-a-number")

    with pytest.raises(ValueError, match=RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE):
        create_app(model=model)


def test_non_positive_rate_limit_window_environment_is_rejected(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE, "0")

    with pytest.raises(ValueError, match="> 0"):
        create_app(model=model)


def test_explicit_rate_limit_window_overrides_environment(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(RATE_LIMIT_WINDOW_SECONDS_ENVIRONMENT_VARIABLE, "not-a-number")

    app = create_app(model=model, rate_limit_requests=1, rate_limit_window_seconds=15.0)

    assert app is not None


def test_ready_returns_503_when_model_missing(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context

    with TestClient(create_app(model=model)) as test_client:
        del test_client.app.state.model
        response = test_client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["detail"] == "Model not loaded."


def test_health_returns_503_when_model_missing(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context

    with TestClient(create_app(model=model)) as test_client:
        del test_client.app.state.model
        response = test_client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"detail": "Model not loaded."}


def test_operational_endpoints_survive_metadata_without_a_fingerprint(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    shadow_without_fingerprint = MagicMock(wraps=model)
    shadow_without_fingerprint.metadata = {"created_at": "2026-09-20"}
    shadow_without_fingerprint.threshold = model.threshold
    shadow_without_fingerprint.feature_names = model.feature_names
    app = create_app(model=model, shadow_model=shadow_without_fingerprint)

    with TestClient(app) as test_client:
        health = test_client.get("/health")
        ready = test_client.get("/ready")

    assert health.status_code == 200
    assert health.json()["shadow_model_version"] == ""
    assert ready.status_code == 200
    assert ready.json()["shadow_model_version"] == ""


def test_predict_emits_audit_event_to_configured_sink(
    tmp_path: Path,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:2].to_dict(orient="records")
    audit_file = tmp_path / "audit" / "scoring.jsonl"
    sink = JsonlAuditSink(audit_file)
    app = create_app(model=model, audit_sink=sink)

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/predict",
            json={"transactions": records, "explain": True},
            headers={"X-Request-ID": "test-req-123"},
        )
        assert response.status_code == 200

    assert audit_file.exists()
    lines = audit_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["event_type"] == "scoring"
    assert event["model_version"] == str(model.metadata["dataset_fingerprint"])[:12]
    assert event["payload"]["batch_size"] == 2
    assert event["payload"]["request_id"] == "test-req-123"
    assert len(event["payload"]["predictions"]) == 2


def test_predict_emits_audit_event_via_environment_variable(
    tmp_path: Path,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    audit_file = tmp_path / "env_audit.jsonl"
    monkeypatch.setenv(AUDIT_LOG_ENVIRONMENT_VARIABLE, str(audit_file))
    records = dataset.features.iloc[:1].to_dict(orient="records")
    app = create_app(model=model)

    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": records})
        assert response.status_code == 200

    assert audit_file.exists()
    lines = audit_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["event_type"] == "scoring"
    assert event["payload"]["batch_size"] == 1


def test_score_emits_audit_event_to_configured_sink(
    tmp_path: Path,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()
    audit_file = tmp_path / "score_audit.jsonl"
    sink = JsonlAuditSink(audit_file)
    app = create_app(model=model, audit_sink=sink)

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/score",
            json={"transaction": record},
            headers={"X-Request-ID": "single-score-999"},
        )
        assert response.status_code == 200

    assert audit_file.exists()
    lines = audit_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["event_type"] == "scoring"
    assert event["payload"]["batch_size"] == 1
    assert event["payload"]["request_id"] == "single-score-999"


def test_predict_and_score_gracefully_handle_audit_sink_failure(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context

    class FailingAuditSink:
        def emit(self, _event: object) -> None:
            raise RuntimeError("Audit storage unavailable")

        def close(self) -> None:
            pass

    app = create_app(model=model, audit_sink=FailingAuditSink())
    record = dataset.features.iloc[0].to_dict()

    with TestClient(app) as test_client:
        pred_resp = test_client.post("/v1/predict", json={"transactions": [record]})
        assert pred_resp.status_code == 200
        score_resp = test_client.post("/v1/score", json={"transaction": record})
        assert score_resp.status_code == 200


def test_fallback_mode_constant_on_model_error(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    class FaultyModel:
        threshold = 0.5
        feature_names = model.feature_names
        metadata = model.metadata

        def validate_features(self, features: pd.DataFrame) -> pd.DataFrame:
            return model.validate_features(features)

        def predict_probabilities(self, _frame: Any) -> list[float]:
            raise RuntimeError("Underlying estimator corrupted")

    app = create_app(
        model=FaultyModel(),  # type: ignore[arg-type]
        fallback_mode="constant",
        fallback_score=0.75,
    )
    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": [record]})
        assert response.status_code == 200
        data = response.json()
        assert data["fallback_applied"] is True
        assert "model_exception: RuntimeError" in data["fallback_reason"]
        assert len(data["predictions"]) == 1
        assert data["predictions"][0]["fraud_probability"] == 0.75
        assert data["predictions"][0]["is_fraud"] is True

        # Check /metrics has fallback counter
        metrics_resp = test_client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "fraud_fallback_predictions_total" in metrics_resp.text


def test_fallback_mode_rule_based_on_amount(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    rec_low = dataset.features.iloc[0].to_dict()
    rec_low["Amount"] = 50.0
    rec_high = dataset.features.iloc[1].to_dict()
    rec_high["Amount"] = 1500.0

    app = create_app(
        model=model,
        fallback_mode="rule",
        fallback_amount_threshold=1000.0,
        degraded_mode=True,
    )
    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/predict",
            json={"transactions": [rec_low, rec_high]},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["fallback_applied"] is True
        assert data["fallback_reason"] == "degraded_mode_active"
        assert len(data["predictions"]) == 2
        # Low amount -> non-fraud
        assert data["predictions"][0]["fraud_probability"] == 0.0
        assert data["predictions"][0]["is_fraud"] is False
        assert "Amount (50.00) < 1000.00" in data["predictions"][0]["explanation"]
        # High amount -> fraud
        assert data["predictions"][1]["fraud_probability"] == 1.0
        assert data["predictions"][1]["is_fraud"] is True
        assert "Amount (1500.00) >= 1000.00" in data["predictions"][1]["explanation"]

        # Also test /v1/score single endpoint
        score_resp = test_client.post("/v1/score", json={"transaction": rec_high})
        assert score_resp.status_code == 200
        score_data = score_resp.json()
        assert score_data["fallback_applied"] is True
        assert score_data["prediction"]["is_fraud"] is True


def test_simulate_degraded_header_and_health_status(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    app = create_app(
        model=model,
        fallback_mode="constant",
        fallback_score=0.42,
        degraded_mode=False,
        enable_chaos_header=True,
    )
    with TestClient(app) as test_client:
        # Normal health
        h_ready = test_client.get("/health")
        assert h_ready.status_code == 200
        assert h_ready.json()["status"] == "ready"
        assert h_ready.json().get("fallback_mode") == "constant"

        # Normal predict (not degraded)
        p_normal = test_client.post("/v1/predict", json={"transactions": [record]})
        assert p_normal.json()["fallback_applied"] is False

        # Chaos testing via header
        p_chaos = test_client.post(
            "/v1/predict",
            json={"transactions": [record]},
            headers={"X-Simulate-Degraded": "true"},
        )
        assert p_chaos.status_code == 200
        assert p_chaos.json()["fallback_applied"] is True
        assert p_chaos.json()["predictions"][0]["fraud_probability"] == 0.42

        # Single-transaction endpoint honors it too.
        s_chaos = test_client.post(
            "/v1/score",
            json={"transaction": record},
            headers={"X-Simulate-Degraded": "true"},
        )
        assert s_chaos.json()["fallback_applied"] is True

    # Now with degraded_mode=True on app
    app_degraded = create_app(
        model=model,
        fallback_mode="constant",
        degraded_mode=True,
    )
    with TestClient(app_degraded) as test_client:
        h_deg = test_client.get("/health")
        assert h_deg.status_code == 200
        assert h_deg.json()["status"] == "degraded"
        assert h_deg.json()["degraded_mode"] is True


def test_simulate_degraded_header_is_ignored_unless_enabled(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    default_app = create_app(model=model, fallback_mode="constant", fallback_score=0.42)
    with TestClient(default_app) as test_client:
        response = test_client.post(
            "/v1/predict",
            json={"transactions": [record]},
            headers={"X-Simulate-Degraded": "true"},
        )
    assert response.status_code == 200
    assert response.json()["fallback_applied"] is False

    monkeypatch.setenv(ENABLE_CHAOS_HEADER_ENVIRONMENT_VARIABLE, "true")
    env_app = create_app(model=model, fallback_mode="constant", fallback_score=0.42)
    with TestClient(env_app) as test_client:
        response = test_client.post(
            "/v1/score",
            json={"transaction": record},
            headers={"X-Simulate-Degraded": "true"},
        )
    assert response.json()["fallback_applied"] is True
    assert response.json()["prediction"]["fraud_probability"] == 0.42


def test_fallback_configuration_validation(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    import pytest

    _, model, _ = api_context
    with pytest.raises(ValueError, match="Invalid fallback_mode"):
        create_app(model=model, fallback_mode="unsupported_mode")

    with pytest.raises(ValueError, match=r"fallback_score must be between 0\.0 and 1\.0"):
        create_app(model=model, fallback_score=1.5)

    with pytest.raises(ValueError, match="requires a fallback policy"):
        create_app(model=model, degraded_mode=True)

    with pytest.raises(ValueError, match="requires a fallback policy"):
        create_app(model=model, degraded_mode=True, fallback_mode="raise")


def test_degraded_mode_environment_requires_a_fallback_policy(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(DEGRADED_MODE_ENVIRONMENT_VARIABLE, "true")
    with pytest.raises(ValueError, match=DEGRADED_MODE_ENVIRONMENT_VARIABLE):
        create_app(model=model)


def test_primary_model_returns_none_probabilities(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    rec = dataset.features.iloc[0].to_dict()

    mock_model = MagicMock(wraps=model)
    mock_model.predict_probabilities.return_value = None

    app = create_app(model=mock_model)
    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": [rec]})

    # The default fallback mode is 'raise', so the model failure surfaces as a 500.
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}


def test_unknown_feature_is_rejected_without_touching_the_circuit_breaker(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    circuit_breaker = CircuitBreaker(failure_threshold=1)
    app = create_app(
        model=model,
        fallback_mode="constant",
        fallback_score=0.99,
        circuit_breaker=circuit_breaker,
    )

    with TestClient(app) as test_client:
        for _ in range(3):
            response = test_client.post("/v1/score", json={"transaction": {"NotAFeature": 1.0}})
            assert response.status_code == 422
            assert "NotAFeature" in response.json()["detail"]

        health = test_client.get("/health")
        assert health.json()["status"] == "ready"
        assert health.json()["circuit_breaker"]["state"] == "closed"

        scored = test_client.post(
            "/v1/score", json={"transaction": dataset.features.iloc[0].to_dict()}
        )
        assert scored.status_code == 200
        assert scored.json()["fallback_applied"] is False


def test_missing_feature_is_rejected_without_touching_the_circuit_breaker(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    partial = dict(dataset.features.iloc[0].drop("V1").to_dict())
    circuit_breaker = CircuitBreaker(failure_threshold=1)
    app = create_app(
        model=model,
        fallback_mode="constant",
        fallback_score=0.99,
        circuit_breaker=circuit_breaker,
    )

    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": [partial]})

    assert response.status_code == 422
    assert "V1" in response.json()["detail"]
    assert circuit_breaker.consecutive_failures == 0
    assert circuit_breaker.state == "closed"


def test_schema_violation_is_rejected_even_when_degraded_mode_is_active(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model, fallback_mode="constant", degraded_mode=True)

    with TestClient(app) as test_client:
        response = test_client.post("/v1/score", json={"transaction": {"NotAFeature": 1.0}})

    assert response.status_code == 422


def test_missing_probabilities_activate_the_fallback_and_record_a_failure(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    rec = dataset.features.iloc[0].to_dict()
    broken_model = MagicMock(wraps=model)
    broken_model.metadata = model.metadata
    broken_model.threshold = model.threshold
    broken_model.feature_names = model.feature_names
    broken_model.predict_probabilities.return_value = None
    circuit_breaker = CircuitBreaker(failure_threshold=5)
    app = create_app(
        model=broken_model,
        fallback_mode="constant",
        fallback_score=0.31,
        circuit_breaker=circuit_breaker,
    )

    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": [rec]})

    assert response.status_code == 200
    assert response.json()["fallback_applied"] is True
    assert response.json()["fallback_reason"] == "model_exception: RuntimeError"
    assert response.json()["predictions"][0]["fraud_probability"] == 0.31
    assert circuit_breaker.consecutive_failures == 1
    assert circuit_breaker.state == "closed"


def test_short_probability_array_activates_the_fallback(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    records = dataset.features.iloc[:3].to_dict(orient="records")
    short_model = MagicMock(wraps=model)
    short_model.metadata = model.metadata
    short_model.threshold = model.threshold
    short_model.feature_names = model.feature_names
    short_model.predict_probabilities.side_effect = lambda _frame: np.array([0.2, 0.4])
    app = create_app(model=short_model, fallback_mode="constant", fallback_score=0.6)

    with TestClient(app) as test_client:
        response = test_client.post("/v1/predict", json={"transactions": records})

    assert response.status_code == 200
    assert response.json()["fallback_applied"] is True
    assert response.json()["fallback_reason"] == "model_exception: RuntimeError"
    assert len(response.json()["predictions"]) == 3


def test_malformed_circuit_breaker_environment_is_rejected(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv(CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE, "true")

    monkeypatch.setenv(CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE, "many")
    with pytest.raises(
        ValueError, match=f"{CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE}"
    ):
        create_app(model=model)

    monkeypatch.setenv(CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE, "0")
    with pytest.raises(ValueError, match=">= 1"):
        create_app(model=model)

    monkeypatch.delenv(CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE)
    monkeypatch.setenv(CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE, "soon")
    with pytest.raises(
        ValueError, match=f"{CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE}"
    ):
        create_app(model=model)

    monkeypatch.delenv(CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE)
    monkeypatch.setenv(CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE, "-3")
    with pytest.raises(ValueError, match=f"{CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE}"):
        create_app(model=model)


def test_injected_circuit_breaker_adopts_the_latency_budget(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    circuit_breaker = CircuitBreaker(failure_threshold=99)
    create_app(model=model, circuit_breaker=circuit_breaker, latency_budget_ms=12.5)
    assert circuit_breaker.latency_budget_ms == 12.5

    env_breaker = CircuitBreaker(failure_threshold=99)
    monkeypatch.setenv(CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE, "7.5")
    create_app(model=model, circuit_breaker=env_breaker)
    assert env_breaker.latency_budget_ms == 7.5

    # The effective budget is reported so an operator can see what is enforced.
    app = create_app(model=model, circuit_breaker=env_breaker)
    with TestClient(app) as test_client:
        assert test_client.get("/health").json()["circuit_breaker"]["latency_budget_ms"] == 7.5


def test_injected_circuit_breaker_keeps_its_trip_callback(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    tripped: list[str] = []
    circuit_breaker = CircuitBreaker(failure_threshold=1, on_trip=lambda: tripped.append("trip"))

    app = create_app(model=model, circuit_breaker=circuit_breaker)
    with TestClient(app) as test_client:
        circuit_breaker.trip()
        metrics = test_client.get("/metrics").text

    assert tripped == ["trip"]
    assert "fraud_circuit_breaker_tripped_total 1.0" in metrics


def test_circuit_breaker_serializes_concurrent_state_transitions() -> None:
    trip_entered = threading.Event()
    release_trip = threading.Event()

    def on_trip() -> None:
        trip_entered.set()
        assert release_trip.wait(timeout=10), "circuit breaker trip was never released"

    circuit_breaker = CircuitBreaker(failure_threshold=1, on_trip=on_trip)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(circuit_breaker.record_failure)
        assert trip_entered.wait(timeout=10), "circuit breaker never tripped"
        second = pool.submit(circuit_breaker.record_failure)
        time.sleep(0.1)
        failures_while_tripping = circuit_breaker.consecutive_failures
        release_trip.set()
        first.result(timeout=10)
        second.result(timeout=10)

    # The second failure must not be applied while the first transition is in flight.
    assert failures_while_tripping == 1
    assert circuit_breaker.consecutive_failures == 2


def test_circuit_breaker_unit() -> None:
    tripped_count = 0

    def on_trip() -> None:
        nonlocal tripped_count
        tripped_count += 1

    cb = CircuitBreaker(
        failure_threshold=3,
        recovery_timeout=0.05,
        latency_budget_ms=10.0,
        half_open_success_threshold=2,
        on_trip=on_trip,
    )

    assert cb.state == "closed"
    assert cb.allow_request() is True

    cb.record_failure()
    assert cb.state == "closed"
    assert cb.consecutive_failures == 1

    cb.record_success()
    assert cb.consecutive_failures == 0

    cb.record_failure()
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "open"
    assert tripped_count == 1
    assert cb.allow_request() is False

    time.sleep(0.06)
    assert cb.allow_request() is True
    assert cb.state == "half_open"

    cb.record_failure()
    assert cb.state == "open"
    assert tripped_count == 2
    assert cb.allow_request() is False

    time.sleep(0.06)
    assert cb.allow_request() is True
    assert cb.state == "half_open"
    cb.record_success()
    assert cb.state == "half_open"
    cb.record_success()
    assert cb.state == "closed"
    assert cb.consecutive_failures == 0

    cb.trip()
    assert cb.state == "open"
    assert tripped_count == 3
    cb.reset()
    assert cb.state == "closed"

    with pytest.raises(ValueError, match="failure_threshold"):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ValueError, match="recovery_timeout"):
        CircuitBreaker(recovery_timeout=0)
    with pytest.raises(ValueError, match="latency_budget_ms"):
        CircuitBreaker(latency_budget_ms=0)
    with pytest.raises(ValueError, match="half_open_success_threshold"):
        CircuitBreaker(half_open_success_threshold=0)


def test_circuit_breaker_api_routing_and_health(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    rec = dataset.features.iloc[0].to_dict()

    mock_model = MagicMock(wraps=model)
    mock_model.metadata = model.metadata
    mock_model.threshold = model.threshold
    mock_model.feature_names = model.feature_names
    mock_model.predict_probabilities.side_effect = RuntimeError("simulated model crash")

    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.5)
    app = create_app(
        model=mock_model,
        circuit_breaker=cb,
        fallback_mode="constant",
        fallback_score=0.88,
    )

    with TestClient(app) as client:
        r1 = client.post("/v1/score", json={"transaction": rec})
        assert r1.status_code == 200
        assert r1.json()["fallback_applied"] is True
        assert "model_exception" in r1.json()["fallback_reason"]
        assert cb.state == "closed"

        r2 = client.post("/v1/score", json={"transaction": rec})
        assert r2.status_code == 200
        assert cb.state == "open"

        mock_model.predict_probabilities.reset_mock()
        r3 = client.post("/v1/score", json={"transaction": rec})
        assert r3.status_code == 200
        assert r3.json()["fallback_applied"] is True
        assert r3.json()["fallback_reason"] == "circuit_breaker_open"
        assert r3.json()["prediction"]["fraud_probability"] == 0.88
        mock_model.predict_probabilities.assert_not_called()

        h = client.get("/health")
        assert h.status_code == 200
        h_data = h.json()
        assert h_data["status"] == "degraded"
        assert h_data["circuit_breaker"]["state"] == "open"

        m = client.get("/metrics")
        assert "fraud_circuit_breaker_state 2.0" in m.text
        assert "fraud_circuit_breaker_tripped_total 1.0" in m.text

        time.sleep(0.55)
        mock_model.predict_probabilities.side_effect = None
        mock_model.predict_probabilities.return_value = np.array([0.05])

        r4 = client.post("/v1/score", json={"transaction": rec})
        assert r4.status_code == 200
        assert r4.json()["fallback_applied"] is False
        assert cb.state == "closed"

        h_ready = client.get("/health")
        assert h_ready.json()["status"] == "ready"
        assert h_ready.json()["circuit_breaker"]["state"] == "closed"


def test_circuit_breaker_raise_when_open(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    rec = dataset.features.iloc[0].to_dict()

    cb = CircuitBreaker(failure_threshold=1)
    cb.trip()

    app = create_app(model=model, circuit_breaker=cb, fallback_mode="raise")
    with TestClient(app) as client:
        response = client.post("/v1/predict", json={"transactions": [rec]})

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}


def test_circuit_breaker_latency_sla_breach(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    rec = dataset.features.iloc[0].to_dict()

    mock_model = MagicMock(wraps=model)
    mock_model.metadata = model.metadata
    mock_model.threshold = model.threshold
    mock_model.feature_names = model.feature_names

    def slow_predict(_frame: Any) -> np.ndarray:
        time.sleep(0.02)
        return np.array([0.1])

    mock_model.predict_probabilities.side_effect = slow_predict

    cb = CircuitBreaker(failure_threshold=1, latency_budget_ms=5.0)
    app = create_app(model=mock_model, circuit_breaker=cb)

    with TestClient(app) as client:
        client.post("/v1/score", json={"transaction": rec})
        assert cb.state == "open"


def test_shadow_evaluation_does_not_extend_the_request(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, primary_model, dataset = api_context
    rec = dataset.features.iloc[0].to_dict()

    slow_shadow = MagicMock(wraps=primary_model)
    slow_shadow.metadata = primary_model.metadata
    slow_shadow.threshold = primary_model.threshold
    slow_shadow.feature_names = primary_model.feature_names

    def slow_shadow_predict(frame: Any) -> Any:
        time.sleep(1.0)
        return np.full(len(frame), 0.99)

    slow_shadow.predict_probabilities.side_effect = slow_shadow_predict
    app = create_app(model=primary_model, shadow_model=slow_shadow)

    with TestClient(app) as test_client:
        started_at = time.perf_counter()
        response = test_client.post("/v1/score", json={"transaction": rec})
        elapsed = time.perf_counter() - started_at

    assert response.status_code == 200
    assert response.json()["prediction"]["is_fraud"] in {True, False}
    assert elapsed < 0.5, f"shadow evaluation held the request for {elapsed:.3f}s"


def test_shadow_drain_cancels_work_that_outlives_the_grace_period() -> None:
    async def scenario() -> None:
        started = asyncio.Event()

        async def never_finishes() -> None:
            started.set()
            await asyncio.sleep(30)

        task = asyncio.ensure_future(never_finishes())
        await started.wait()
        await _drain_shadow_tasks({task}, timeout_seconds=0.05)
        assert task.cancelled()

    asyncio.run(scenario())


def test_traffic_shadowing_and_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, primary_model, dataset = api_context
    recs = [dataset.features.iloc[i].to_dict() for i in range(5)]

    shadow_model = MagicMock(wraps=primary_model)
    shadow_model.metadata = {
        "created_at": "2026-09-20",
        "dataset_fingerprint": "shadow9876543210",
    }
    shadow_model.threshold = 0.5
    shadow_model.predict_probabilities.side_effect = lambda df: np.array([0.99] * len(df))

    sink = JsonlAuditSink(tmp_path / "audit_shadow.jsonl")
    app = create_app(
        model=primary_model,
        shadow_model=shadow_model,
        audit_sink=sink,
    )

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["shadow_model_version"] == "shadow987654"

        res = client.post("/v1/predict", json={"transactions": recs})
        assert res.status_code == 200

        res_single = client.post("/v1/score", json={"transaction": recs[0]})
        assert res_single.status_code == 200

        m = client.get("/metrics")
        assert "fraud_shadow_evaluations_total" in m.text

    sink.close()
    lines = [
        json.loads(line)
        for line in (tmp_path / "audit_shadow.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    shadow_events = [event for event in lines if event.get("event_type") == "shadow_scoring"]
    assert len(shadow_events) >= 2
    assert shadow_events[0]["payload"]["evaluated_count"] == 5
    assert shadow_events[0]["model_version"] == "shadow987654"


def test_create_app_with_circuit_breaker_and_shadow_env_vars(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, primary_model, _ = api_context
    shadow_path = tmp_path / "shadow_model.joblib"
    save_model(primary_model, shadow_path)

    monkeypatch.setenv(CIRCUIT_BREAKER_ENABLED_ENVIRONMENT_VARIABLE, "true")
    monkeypatch.setenv(CIRCUIT_BREAKER_FAILURE_THRESHOLD_ENVIRONMENT_VARIABLE, "3")
    monkeypatch.setenv(CIRCUIT_BREAKER_RECOVERY_TIMEOUT_ENVIRONMENT_VARIABLE, "2.5")
    monkeypatch.setenv(CIRCUIT_BREAKER_LATENCY_BUDGET_ENVIRONMENT_VARIABLE, "75.0")
    monkeypatch.setenv(SHADOW_MODEL_PATH_ENVIRONMENT_VARIABLE, str(shadow_path))

    app = create_app(model=primary_model)
    with TestClient(app) as test_client:
        h = test_client.get("/health")
        assert h.status_code == 200
        health_data = h.json()
        assert health_data["circuit_breaker"]["state"] == "closed"
        assert health_data["shadow_model_version"] is not None


def test_traffic_shadowing_exception_handling(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, primary_model, dataset = api_context
    recs = [dataset.features.iloc[i].to_dict() for i in range(2)]

    shadow_model = MagicMock(wraps=primary_model)
    shadow_model.metadata = {
        "created_at": "2026-09-20",
        "dataset_fingerprint": "err_fingerprint_123",
    }
    shadow_model.threshold = 0.5
    shadow_model.predict_probabilities.side_effect = RuntimeError("Shadow execution exploded")

    sink = JsonlAuditSink(tmp_path / "audit_shadow_err.jsonl")
    app = create_app(
        model=primary_model,
        shadow_model=shadow_model,
        audit_sink=sink,
    )

    with TestClient(app) as client:
        res = client.post("/v1/predict", json={"transactions": recs})
        assert res.status_code == 200
        assert len(res.json()["predictions"]) == 2

    sink.close()


def test_tiered_decisions_predict_and_score(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, _, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    # 1. /v1/predict with tiered thresholds
    predict_res = client.post(
        "/v1/predict",
        json={
            "transactions": [record],
            "review_threshold": 0.05,
            "deny_threshold": 0.95,
        },
    )
    assert predict_res.status_code == 200
    data = predict_res.json()
    assert data["review_threshold"] == 0.05
    assert data["deny_threshold"] == 0.95
    assert data["predictions"][0]["decision"] in ("ALLOW", "CHALLENGE", "DENY")

    # 2. /v1/score with tiered thresholds
    score_res = client.post(
        "/v1/score",
        json={
            "transaction": record,
            "review_threshold": 0.05,
            "deny_threshold": 0.95,
        },
    )
    assert score_res.status_code == 200
    s_data = score_res.json()
    assert s_data["review_threshold"] == 0.05
    assert s_data["deny_threshold"] == 0.95
    assert s_data["prediction"]["decision"] in ("ALLOW", "CHALLENGE", "DENY")


def test_tiered_decisions_validation_errors(
    client: TestClient,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, _, dataset = api_context
    record = dataset.features.iloc[0].to_dict()

    # Only review_threshold provided
    res1 = client.post(
        "/v1/predict",
        json={"transactions": [record], "review_threshold": 0.2},
    )
    assert res1.status_code == 422

    # Inverted thresholds
    res2 = client.post(
        "/v1/predict",
        json={"transactions": [record], "review_threshold": 0.8, "deny_threshold": 0.2},
    )
    assert res2.status_code == 422

    # Score only deny_threshold
    res3 = client.post(
        "/v1/score",
        json={"transaction": record, "deny_threshold": 0.8},
    )
    assert res3.status_code == 422


def test_tiered_decisions_metrics_and_audit(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, model, dataset = api_context
    sink_file = tmp_path / "audit_tiers.jsonl"
    sink = JsonlAuditSink(sink_file)
    app = create_app(model=model, audit_sink=sink)

    records = [dataset.features.iloc[i].to_dict() for i in range(5)]
    with TestClient(app) as test_client:
        res = test_client.post(
            "/v1/predict",
            json={
                "transactions": records,
                "review_threshold": 0.1,
                "deny_threshold": 0.9,
                "explain_llm": True,
            },
        )
        assert res.status_code == 200

        # Check Prometheus metrics
        metrics_res = test_client.get("/metrics")
        assert metrics_res.status_code == 200
        text = metrics_res.text
        assert "fraud_decisions_total" in text
        assert "fraud_output_score" in text

    sink.close()

    # Check Audit event payload
    event_data = json.loads(sink_file.read_text(encoding="utf-8").strip())
    assert event_data["payload"]["review_threshold"] == 0.1
    assert event_data["payload"]["deny_threshold"] == 0.9
    assert "decision" in event_data["payload"]["predictions"][0]
    assert "decision_counts" in event_data["payload"]


def test_tiered_decisions_model_metadata_defaults(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    tiered_model = deepcopy(model)
    tiered_model.metadata["tiered_thresholds"] = {
        "review_threshold": 0.12,
        "deny_threshold": 0.88,
    }
    app = create_app(model=tiered_model)
    rec = dataset.features.iloc[0].to_dict()

    with TestClient(app) as client:
        res = client.post("/v1/predict", json={"transactions": [rec]})
        assert res.status_code == 200
        data = res.json()
        assert data["review_threshold"] == 0.12
        assert data["deny_threshold"] == 0.88


def test_declarative_rules_in_predict_and_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, model, dataset = api_context
    sink_file = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(sink_file)

    rule_high = DecisionRule(
        rule_id="R_HIGH",
        name="High Amount Deny",
        priority=10,
        action=RuleAction.DENY,
        conditions=(
            RuleCondition(field="Amount", operator=RuleOperator.GREATER_THAN, value=500.0),
        ),
    )
    rule_low = DecisionRule(
        rule_id="R_LOW",
        name="Low Amount Allow",
        priority=20,
        action=RuleAction.ALLOW,
        conditions=(
            RuleCondition(field="Amount", operator=RuleOperator.LESS_THAN_OR_EQUAL, value=50.0),
        ),
    )
    rules = RuleSet(rules=(rule_high, rule_low))

    app = create_app(
        model=model,
        rules=rules,
        audit_sink=sink,
    )

    rec_high = dataset.features.iloc[0].to_dict()
    rec_high["Amount"] = 999.0

    rec_low = dataset.features.iloc[1].to_dict()
    rec_low["Amount"] = 15.0

    rec_mid = dataset.features.iloc[2].to_dict()
    rec_mid["Amount"] = 200.0

    with TestClient(app) as client:
        # Check health and ready include rules metadata
        h_res = client.get("/health")
        assert h_res.status_code == 200
        assert h_res.json()["rules_count"] == 2
        assert h_res.json()["rule_precedence"] == "rules_override_model"

        r_res = client.get("/ready")
        assert r_res.status_code == 200
        assert r_res.json()["rules_count"] == 2
        assert r_res.json()["rule_precedence"] == "rules_override_model"

        # Predict batch
        pred_res = client.post("/v1/predict", json={"transactions": [rec_high, rec_low, rec_mid]})
        assert pred_res.status_code == 200
        preds = pred_res.json()["predictions"]
        assert len(preds) == 3

        # rec_high matched R_HIGH
        assert preds[0]["decision"] == "DENY"
        assert preds[0]["is_fraud"] is True
        assert preds[0]["matched_rule"] == "R_HIGH"
        assert preds[0]["rule_action"] == "DENY"

        # rec_low matched R_LOW
        assert preds[1]["decision"] == "ALLOW"
        assert preds[1]["is_fraud"] is False
        assert preds[1]["matched_rule"] == "R_LOW"
        assert preds[1]["rule_action"] == "ALLOW"

        # rec_mid matched neither rule
        assert preds[2]["matched_rule"] is None
        assert preds[2]["rule_action"] is None

        # Check single-transaction /v1/score
        score_res = client.post("/v1/score", json={"transaction": rec_high})
        assert score_res.status_code == 200
        single_pred = score_res.json()["prediction"]
        assert single_pred["decision"] == "DENY"
        assert single_pred["matched_rule"] == "R_HIGH"
        assert single_pred["rule_action"] == "DENY"

        # Check Prometheus metrics
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        m_text = metrics_res.text
        assert 'fraud_rules_triggered_total{action="DENY",rule_id="R_HIGH"}' in m_text
        assert 'fraud_rules_triggered_total{action="ALLOW",rule_id="R_LOW"}' in m_text

    sink.close()

    # Check audit log contains rule_matches and matched_rule
    raw_lines = sink_file.read_text(encoding="utf-8").strip().splitlines()
    lines = [json.loads(line) for line in raw_lines]
    assert len(lines) == 2  # one from /v1/predict, one from /v1/score
    batch_event = lines[0]
    assert batch_event["payload"]["rule_matches"] == {"R_HIGH": 1, "R_LOW": 1}
    assert batch_event["payload"]["predictions"][0]["matched_rule"] == "R_HIGH"
    assert batch_event["payload"]["predictions"][0]["rule_action"] == "DENY"


def test_declarative_rules_file_and_precedence(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context

    rule_allow_all = DecisionRule(
        rule_id="R_ALLOW_ALL",
        name="Allow Low Amounts",
        priority=1,
        action=RuleAction.ALLOW,
        conditions=(
            RuleCondition(
                field="Amount",
                operator=RuleOperator.GREATER_THAN_OR_EQUAL,
                value=0.0,
            ),
        ),
    )
    rules_file = tmp_path / "test_rules.json"
    RuleSet(rules=(rule_allow_all,)).save_file(rules_file)

    monkeypatch.setenv("FRAUD_RULES_PATH", str(rules_file))
    monkeypatch.setenv("FRAUD_RULE_PRECEDENCE", "model_overrides_rules")

    app = create_app(model=model)
    with TestClient(app) as env_client:
        h_res = env_client.get("/health")
        assert h_res.json()["rules_count"] == 1
        assert h_res.json()["rule_precedence"] == "model_overrides_rules"

    rec = dataset.features.iloc[0].to_dict()
    # High score mock so model outputs DENY
    mock_model = MagicMock(wraps=model)
    mock_model.metadata = model.metadata
    mock_model.threshold = 0.5
    mock_model.feature_names = model.feature_names
    mock_model.predict_probabilities.return_value = np.array([0.99])

    app_override = create_app(
        model=mock_model,
        rules_path=rules_file,
        rule_precedence=RulePrecedence.MODEL_OVERRIDES_RULES,
    )

    with TestClient(app_override) as client:
        res = client.post("/v1/predict", json={"transactions": [rec]})
        assert res.status_code == 200
        pred = res.json()["predictions"][0]
        # In MODEL_OVERRIDES_RULES, model DENY takes precedence over rule ALLOW
        assert pred["decision"] == "DENY"
        assert pred["matched_rule"] is None


def test_velocity_endpoints_disabled(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    client, _, _ = api_context
    stats_res = client.get("/v1/velocity/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["enabled"] is False
    assert stats_res.json()["entities_tracked"] == 0

    prof_res = client.get("/v1/velocity/profile/card_test")
    assert prof_res.status_code == 404
    assert "Velocity tracking is not enabled" in prof_res.json()["detail"]


def test_velocity_endpoints_enabled_and_scoring(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    cfg = VelocityConfig(
        windows=(VelocityWindow(duration_seconds=300.0, name="5m"),),
    )
    app = create_app(model=model, velocity_config=cfg)

    with TestClient(app) as vel_client:
        h_res = vel_client.get("/health")
        assert h_res.json()["velocity_enabled"] is True
        assert h_res.json()["velocity_entities_count"] == 0

        stats_res = vel_client.get("/v1/velocity/stats")
        assert stats_res.status_code == 200
        assert stats_res.json()["enabled"] is True
        assert stats_res.json()["configured_windows"] == ["5m"]

        # Score single transaction with X-Entity-ID header
        single = dataset.features.iloc[0].to_dict()
        score_res = vel_client.post(
            "/v1/score",
            headers={"X-Entity-ID": "user_42"},
            json={"transaction": single},
        )
        assert score_res.status_code == 200

        # Check entity profile is now tracked
        prof_res = vel_client.get("/v1/velocity/profile/user_42")
        assert prof_res.status_code == 200
        assert prof_res.json()["tracked"] is True
        assert prof_res.json()["events_count"] == 1

        # Check metrics
        metrics_res = vel_client.get("/metrics")
        assert "fraud_velocity_enrichments_total 1.0" in metrics_res.text
        assert "fraud_velocity_entities_active 1.0" in metrics_res.text

        # Predict batch
        batch = dataset.features.iloc[:2].to_dict(orient="records")
        pred_res = vel_client.post(
            "/v1/predict",
            headers={"X-Entity-ID": "user_42"},
            json={"transactions": batch},
        )
        assert pred_res.status_code == 200

        prof_after = vel_client.get("/v1/velocity/profile/user_42")
        assert prof_after.json()["events_count"] == 3


def test_velocity_config_file_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    cfg_file = tmp_path / "velocity_test.json"
    cfg = VelocityConfig(
        windows=(
            VelocityWindow(duration_seconds=60.0, name="1m"),
            VelocityWindow(duration_seconds=600.0, name="10m"),
        )
    )
    cfg.save_file(cfg_file)

    monkeypatch.setenv("FRAUD_VELOCITY_CONFIG_PATH", str(cfg_file))
    app = create_app(model=model)

    with TestClient(app) as env_client:
        stats_res = env_client.get("/v1/velocity/stats")
        assert stats_res.status_code == 200
        assert stats_res.json()["configured_windows"] == ["1m", "10m"]


def test_recalibration_operational_probes_and_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    recal = PlattRecalibrator(a=1.5, b=-0.5, is_fitted=True)
    cal_model = deepcopy(base_model)
    cal_model.recalibrator = recal

    app = create_app(model=cal_model)
    with TestClient(app) as test_client:
        h_res = test_client.get("/health")
        assert h_res.status_code == 200
        assert h_res.json()["recalibration_enabled"] is True
        assert h_res.json()["recalibration_method"] == "sigmoid"

        r_res = test_client.get("/ready")
        assert r_res.status_code == 200
        assert r_res.json()["recalibration_enabled"] is True
        assert r_res.json()["recalibration_method"] == "sigmoid"

        # Predict batch
        batch = dataset.features.iloc[:3].to_dict(orient="records")
        p_res = test_client.post("/v1/predict", json={"transactions": batch})
        assert p_res.status_code == 200
        preds = p_res.json()["predictions"]
        assert len(preds) == 3
        for pred in preds:
            assert pred["raw_probability"] is not None
            assert 0.0 <= pred["raw_probability"] <= 1.0
            assert 0.0 <= pred["fraud_probability"] <= 1.0

        # Check metrics
        m_res = test_client.get("/metrics")
        assert m_res.status_code == 200
        assert 'fraud_recalibrated_predictions_total{method="sigmoid"} 3.0' in m_res.text


def test_recalibration_predictions_and_audit_event(
    tmp_path: Path,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    recal = PlattRecalibrator(a=2.0, b=0.1, is_fitted=True)
    cal_model = deepcopy(base_model)
    cal_model.recalibrator = recal

    sink_file = tmp_path / "audit_recal.jsonl"
    sink = JsonlAuditSink(sink_file)
    app = create_app(model=cal_model, audit_sink=sink)

    with TestClient(app) as test_client:
        rec = dataset.features.iloc[0].to_dict()
        s_res = test_client.post("/v1/score", json={"transaction": rec})
        assert s_res.status_code == 200
        data = s_res.json()
        assert data["prediction"]["raw_probability"] is not None
        assert data["prediction"]["fraud_probability"] is not None

    sink.close()
    raw_lines = sink_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == 1
    event = json.loads(raw_lines[0])
    pred_payload = event["payload"]["predictions"][0]
    assert "raw_probability" in pred_payload
    assert pred_payload["raw_probability"] is not None


def _make_challenger_model(base_model: FraudModel) -> FraudModel:
    challenger = deepcopy(base_model)
    challenger.metadata = dict(base_model.metadata)
    challenger.metadata["dataset_fingerprint"] = "c" * 64
    challenger.metadata["artifact_fingerprint"] = "challenger_sha256_abcdef123456"
    return challenger


def test_routing_status_endpoint_default(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    client, _, _ = api_context
    res = client.get("/v1/routing/status")
    assert res.status_code == 200
    data = res.json()
    assert data["routing_policy"]["strategy"] == "champion_only"
    assert data["challenger_model_version"] is None
    assert data["canary_status"] == "healthy"
    assert data["rollback_reason"] is None
    assert "metrics" in data
    assert data["metrics"]["champion_requests"] >= 0


def test_routing_status_endpoint_with_challenger(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, _ = api_context
    challenger = _make_challenger_model(base_model)
    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.CANARY,
        challenger_weight=0.1,
    )
    with TestClient(app) as test_client:
        res = test_client.get("/v1/routing/status")
        assert res.status_code == 200
        data = res.json()
        assert data["routing_policy"]["strategy"] == "canary"
        assert data["challenger_model_version"] == "c" * 12
        assert data["canary_status"] == "healthy"

        # Check /health and /ready operational status
        h_res = test_client.get("/health")
        assert h_res.status_code == 200
        h_data = h_res.json()
        assert h_data["routing_strategy"] == "canary"
        assert h_data["challenger_model_version"] == "c" * 12
        assert h_data["canary_status"] == "healthy"


def test_routing_status_503_when_no_model(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model)
    with TestClient(app) as test_client:
        del app.state.model
        del app.state.router
        res = test_client.get("/v1/routing/status")
        assert res.status_code == 503
        assert res.json()["detail"] == "Model not loaded."

        rb_res = test_client.post("/v1/routing/rollback")
        assert rb_res.status_code == 503

        rst_res = test_client.post("/v1/routing/reset")
        assert rst_res.status_code == 503


def test_routing_operational_rollback_and_reset(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    challenger = _make_challenger_model(base_model)
    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.PERCENTAGE,
        challenger_weight=0.5,
    )
    with TestClient(app) as test_client:
        # Initial status
        init_res = test_client.get("/v1/routing/status")
        assert init_res.status_code == 200
        assert init_res.json()["canary_status"] == "healthy"

        # Rollback
        rb_res = test_client.post("/v1/routing/rollback?reason=Manual%20safety%20trigger")
        assert rb_res.status_code == 200
        rb_data = rb_res.json()
        assert rb_data["canary_status"] == "rolled_back"
        assert rb_data["rollback_reason"] == "Manual safety trigger"
        assert rb_data["routing_policy"]["strategy"] == "percentage"

        # While rolled back, traffic routes exclusively to Champion
        batch = dataset.features.iloc[:2].to_dict(orient="records")
        p_res = test_client.post("/v1/predict", json={"transactions": batch})
        assert p_res.status_code == 200
        assert p_res.json()["model_role"] == "champion"

        # Reset
        rst_res = test_client.post("/v1/routing/reset")
        assert rst_res.status_code == 200
        rst_data = rst_res.json()
        assert rst_data["canary_status"] == "healthy"
        assert rst_data["rollback_reason"] is None
        assert rst_data["routing_policy"]["strategy"] == "percentage"


def test_routing_predictions_model_roles_and_versions(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    challenger = _make_challenger_model(base_model)
    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.CHALLENGER_ONLY,
    )
    with TestClient(app) as test_client:
        batch = dataset.features.iloc[:2].to_dict(orient="records")
        p_res = test_client.post("/v1/predict", json={"transactions": batch})
        assert p_res.status_code == 200
        p_data = p_res.json()
        assert p_data["model_role"] == "challenger"
        assert p_data["routed_model_version"] == "c" * 12

        # Score single
        s_res = test_client.post("/v1/score", json={"transaction": batch[0]})
        assert s_res.status_code == 200
        s_data = s_res.json()
        assert s_data["model_role"] == "challenger"
        assert s_data["routed_model_version"] == "c" * 12


def test_routing_predictions_hash_split(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    challenger = _make_challenger_model(base_model)
    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.HASH,
        challenger_weight=0.5,
        routing_entity_key="card_id",
    )
    with TestClient(app) as test_client:
        rec = dataset.features.iloc[0].to_dict()
        res_a = test_client.post(
            "/v1/score",
            headers={"X-Entity-ID": "card_fixed_entity_alpha"},
            json={"transaction": rec},
        )
        assert res_a.status_code == 200
        role_a = res_a.json()["model_role"]

        # Sending same entity produces deterministic role
        res_a2 = test_client.post(
            "/v1/score",
            headers={"X-Entity-ID": "card_fixed_entity_alpha"},
            json={"transaction": rec},
        )
        assert res_a2.status_code == 200
        assert res_a2.json()["model_role"] == role_a


def test_routing_synchronous_shadow_prediction(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    challenger = _make_challenger_model(base_model)
    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.CHAMPION_ONLY,
    )
    with TestClient(app) as test_client:
        batch = dataset.features.iloc[:3].to_dict(orient="records")
        p_res = test_client.post(
            "/v1/predict",
            json={"transactions": batch, "include_shadow": True},
        )
        assert p_res.status_code == 200
        p_data = p_res.json()
        assert p_data["shadow_predictions"] is not None
        assert len(p_data["shadow_predictions"]) == 3
        for sh in p_data["shadow_predictions"]:
            assert sh["shadow_model_version"] == "c" * 12
            assert "shadow_probability" in sh
            assert "shadow_decision" in sh

        s_res = test_client.post(
            "/v1/score",
            json={"transaction": batch[0], "include_shadow": True},
        )
        assert s_res.status_code == 200
        s_data = s_res.json()
        assert s_data["shadow_prediction"] is not None
        assert s_data["shadow_prediction"]["shadow_model_version"] == "c" * 12


def test_routing_synchronous_shadow_graceful_failure(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    challenger = MagicMock(wraps=base_model)
    challenger.metadata = {"artifact_fingerprint": "failing_challenger"}
    challenger.threshold = 0.5
    challenger.feature_names = base_model.feature_names
    challenger.predict_probabilities.side_effect = RuntimeError("Inference boom")

    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.CHAMPION_ONLY,
    )
    with TestClient(app) as test_client:
        rec = dataset.features.iloc[0].to_dict()
        s_res = test_client.post(
            "/v1/score",
            json={"transaction": rec, "include_shadow": True},
        )
        # Primary prediction succeeds despite challenger failure
        assert s_res.status_code == 200
        assert s_res.json()["shadow_prediction"] is None


def test_routing_canary_auto_rollback_on_discrepancy(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    divergent_challenger = MagicMock(wraps=base_model)
    divergent_challenger.metadata = {"artifact_fingerprint": "divergent_challenger"}
    divergent_challenger.threshold = 0.5
    divergent_challenger.feature_names = base_model.feature_names
    # Always return 1.0 (fraud), triggering high discrepancy and divergence
    divergent_challenger.predict_probabilities.side_effect = lambda df: np.array([1.0] * len(df))

    app = create_app(
        model=base_model,
        challenger_model=divergent_challenger,
        routing_strategy=TrafficSplitStrategy.CANARY,
        challenger_weight=0.0,
        canary_max_discrepancy=0.01,
        canary_max_divergence=0.05,
        canary_auto_rollback=True,
    )
    with TestClient(app) as test_client:
        batch = dataset.features.iloc[:10].to_dict(orient="records")
        for _ in range(3):
            p_res = test_client.post("/v1/predict", json={"transactions": batch})
            assert p_res.status_code == 200

        # Status should report rolled back due to divergence
        st_res = test_client.get("/v1/routing/status")
        assert st_res.status_code == 200
        st_data = st_res.json()
        assert st_data["canary_status"] == "rolled_back"
        assert st_data["rollback_reason"] is not None

        # Check prometheus metrics
        m_res = test_client.get("/metrics")
        assert m_res.status_code == 200
        assert "fraud_shadow_discrepancy_total" in m_res.text
        assert 'fraud_canary_status{status="rolled_back"} 1.0' in m_res.text


def test_routing_configuration_via_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, _ = api_context
    challenger = _make_challenger_model(base_model)
    chall_path = tmp_path / "challenger_model.joblib"
    save_model(challenger, chall_path)

    monkeypatch.setenv(CHALLENGER_MODEL_PATH_ENVIRONMENT_VARIABLE, str(chall_path))
    monkeypatch.setenv(ROUTING_STRATEGY_ENVIRONMENT_VARIABLE, "percentage")
    monkeypatch.setenv(CHALLENGER_WEIGHT_ENVIRONMENT_VARIABLE, "0.35")
    monkeypatch.setenv(ROUTING_ENTITY_KEY_ENVIRONMENT_VARIABLE, "user_id")
    monkeypatch.setenv(CANARY_MAX_DISCREPANCY_ENVIRONMENT_VARIABLE, "0.08")
    monkeypatch.setenv(CANARY_MAX_DIVERGENCE_ENVIRONMENT_VARIABLE, "0.18")
    monkeypatch.setenv(CANARY_AUTO_ROLLBACK_ENVIRONMENT_VARIABLE, "false")

    app = create_app(model=base_model)
    with TestClient(app) as test_client:
        res = test_client.get("/v1/routing/status")
        assert res.status_code == 200
        data = res.json()
        assert data["challenger_model_version"] == "c" * 12
        policy = data["routing_policy"]
        assert policy["strategy"] == "percentage"
        assert policy["challenger_weight"] == 0.35
        assert policy["entity_key"] == "user_id"
        assert policy["canary_config"]["max_discrepancy_rate"] == 0.08
        assert policy["canary_config"]["max_probability_divergence"] == 0.18
        assert policy["canary_config"]["auto_rollback"] is False


def test_routing_predictions_mixed_batch(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    challenger = _make_challenger_model(base_model)
    app = create_app(
        model=base_model,
        challenger_model=challenger,
        routing_strategy=TrafficSplitStrategy.HASH,
        challenger_weight=0.5,
        routing_entity_key="V1",
    )
    with TestClient(app) as test_client:
        # V1=1.0 hashes to 0.18 (< 0.5 -> challenger), V1=4.0 hashes to 0.57 (>= 0.5 -> champion)
        rec_challenger = dataset.features.iloc[0].to_dict()
        rec_challenger["V1"] = 1.0
        rec_champion = dataset.features.iloc[1].to_dict()
        rec_champion["V1"] = 4.0

        res = test_client.post(
            "/v1/predict",
            json={"transactions": [rec_challenger, rec_champion]},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["model_role"] == "mixed"
        assert "c" * 12 in data["routed_model_version"]
        preds = data["predictions"]
        assert len(preds) == 2


def test_routing_status_when_router_is_none(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, _ = api_context
    app = create_app(model=base_model)
    with TestClient(app) as test_client:
        del app.state.router
        res = test_client.get("/v1/routing/status")
        assert res.status_code == 200
        data = res.json()
        assert data["routing_policy"]["strategy"] == "champion_only"
        assert data["challenger_model_version"] is None


def test_feature_store_enrichment_predict_and_score(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, base_model, dataset = api_context
    view = FeatureView(
        name="user_view",
        entity_key="user_id",
        features=(
            FeatureDefinition(
                name="V1",
                feature_type=FeatureType.FLOAT,
                default_value=0.0,
            ),
        ),
    )
    store = InMemoryFeatureStore(views=[view])
    store.put_snapshot(
        "user_view",
        FeatureSnapshot(
            entity_id="99",
            timestamp=100.0,
            values={"V1": 5.5},
        ),
    )

    audit_path = tmp_path / "audit.jsonl"
    audit_sink = JsonlAuditSink(audit_path)
    app = create_app(
        model=base_model,
        feature_store=store,
        audit_sink=audit_sink,
    )

    rec1 = dataset.features.iloc[0].to_dict()
    rec1["user_id"] = 99.0
    rec1["Time"] = 105.0

    rec2 = dataset.features.iloc[1].to_dict()

    with TestClient(app) as test_client:
        resp = test_client.post("/v1/predict", json={"transactions": [rec1, rec2]})
        assert resp.status_code == 200

        rec_score = dataset.features.iloc[0].to_dict()
        resp_score = test_client.post(
            "/v1/score",
            headers={"X-Entity-ID": "99"},
            json={"transaction": rec_score},
        )
        assert resp_score.status_code == 200

    events = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(events) == 2

    # Predict request was enriched with user_view
    assert events[0]["payload"]["enriched_features"] == ["V1"]
    assert events[0]["payload"]["feature_views_applied"] == ["user_view"]

    # Score event was enriched via X-Entity-ID header
    assert events[1]["payload"]["enriched_features"] == ["V1"]
    assert events[1]["payload"]["feature_views_applied"] == ["user_view"]


def test_feature_store_endpoints_enabled_and_disabled(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, _ = api_context

    # Case 1: Disabled
    app_disabled = create_app(model=base_model)
    with TestClient(app_disabled) as client:
        stats_resp = client.get("/v1/features/stats")
        assert stats_resp.status_code == 200
        stats_data = stats_resp.json()
        assert stats_data["enabled"] is False
        assert stats_data["views_count"] == 0

        lookup_resp = client.get("/v1/features/lookup/user_id/user_99")
        assert lookup_resp.status_code == 404
        assert "not enabled" in lookup_resp.json()["detail"]

    # Case 2: Enabled
    view = FeatureView(
        name="merchant_view",
        entity_key="merchant_id",
        features=(
            FeatureDefinition(
                name="V2",
                feature_type=FeatureType.FLOAT,
                default_value=1.2,
            ),
        ),
    )
    store = InMemoryFeatureStore(views=[view])
    store.put_snapshot(
        "merchant_view",
        FeatureSnapshot(
            entity_id="m_42",
            timestamp=200.0,
            values={"V2": 3.4},
        ),
    )
    app_enabled = create_app(model=base_model, feature_store=store)
    with TestClient(app_enabled) as client:
        stats_resp = client.get("/v1/features/stats")
        assert stats_resp.status_code == 200
        stats_data = stats_resp.json()
        assert stats_data["enabled"] is True
        assert stats_data["views_count"] == 1
        assert stats_data["total_entities"] == 1
        assert len(stats_data["views_detail"]) == 1
        assert stats_data["views_detail"][0]["name"] == "merchant_view"

        lookup_found = client.get("/v1/features/lookup/merchant_id/m_42")
        assert lookup_found.status_code == 200
        lookup_data = lookup_found.json()
        assert lookup_data["found"] is True
        assert lookup_data["values"]["V2"] == 3.4

        lookup_not_found = client.get("/v1/features/lookup/merchant_id/m_unknown")
        assert lookup_not_found.status_code == 404
        assert "not found" in lookup_not_found.json()["detail"]


def test_feature_store_health_and_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, base_model, dataset = api_context
    view = FeatureView(
        name="account_view",
        entity_key="account_id",
        features=(
            FeatureDefinition(
                name="V1",
                feature_type=FeatureType.FLOAT,
                default_value=0.0,
            ),
        ),
    )
    store = InMemoryFeatureStore(views=[view])
    store.put_snapshot(
        "account_view",
        FeatureSnapshot(
            entity_id="acc_1",
            timestamp=50.0,
            values={"V1": 1.1},
        ),
    )
    app = create_app(model=base_model, feature_store=store)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["features_enabled"] is True
        assert health_data["features_views_count"] == 1
        assert health_data["features_entities_count"] == 1

        rec = dataset.features.iloc[0].to_dict()
        client.post(
            "/v1/score",
            headers={"X-Entity-ID": "acc_1"},
            json={"transaction": rec},
        )

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_feature_lookups_total" in metrics_text
        assert 'entity_key="account_id"' in metrics_text
        assert 'status="hit"' in metrics_text


def test_feature_store_from_file_environment(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, base_model, _ = api_context
    store_file = tmp_path / "features.json"
    view = FeatureView(
        name="env_view",
        entity_key="env_id",
        features=(
            FeatureDefinition(
                name="V3",
                feature_type=FeatureType.FLOAT,
                default_value=0.5,
            ),
        ),
    )
    file_store = FileFeatureStore(views=[view])
    file_store.put_snapshot(
        "env_view",
        FeatureSnapshot(
            entity_id="env_1",
            timestamp=10.0,
            values={"V3": 2.2},
        ),
    )
    file_store.save_to_file(store_file)

    monkeypatch.setenv(FEATURE_STORE_PATH_ENVIRONMENT_VARIABLE, str(store_file))
    app = create_app(model=base_model)
    with TestClient(app) as client:
        stats_resp = client.get("/v1/features/stats")
        assert stats_resp.status_code == 200
        data = stats_resp.json()
        assert data["enabled"] is True
        assert data["views_count"] == 1
        assert data["total_entities"] == 1


def test_pipeline_endpoints_disabled_by_default(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    app = create_app(model=model)
    with TestClient(app) as client:
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        assert "pipeline_enabled" not in h_resp.json()

        t_resp = client.get("/v1/pipeline/topology")
        assert t_resp.status_code == 404
        assert "not enabled" in t_resp.json()["detail"]

        rec = dataset.features.iloc[0].to_dict()
        s_resp = client.post("/v1/pipeline/score", json={"transaction": rec})
        assert s_resp.status_code == 404
        assert "not enabled" in s_resp.json()["detail"]


def test_pipeline_default_pipeline_execution_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    app = create_app(model=model, enable_pipeline=True)
    with TestClient(app) as client:
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["pipeline_enabled"] is True
        assert h_data["pipeline_nodes_count"] == 5

        t_resp = client.get("/v1/pipeline/topology")
        assert t_resp.status_code == 200
        t_data = t_resp.json()
        assert t_data["name"] == "production_fraud_pipeline"
        assert t_data["node_count"] == 5
        assert len(t_data["nodes"]) == 5
        assert "execution_plan" in t_data
        assert len(t_data["execution_plan"]["waves"]) >= 3

        rec = dataset.features.iloc[0].to_dict()
        score_resp = client.post("/v1/pipeline/score", json={"transaction": rec})
        assert score_resp.status_code == 200
        s_data = score_resp.json()
        assert "execution_id" in s_data
        assert s_data["decision"] in ("ALLOW", "REVIEW", "DENY")
        assert isinstance(s_data["is_fraud"], bool)
        assert 0.0 <= s_data["fraud_probability"] <= 1.0
        assert s_data["degraded"] is False
        assert len(s_data["execution_path"]) == 5
        assert "inference" in s_data["stage_results"]
        assert "action" in s_data["stage_results"]

        m_resp = client.get("/metrics")
        assert m_resp.status_code == 200
        m_text = m_resp.text
        assert "fraud_pipeline_executions_total" in m_text
        assert 'status="success"' in m_text
        assert "fraud_pipeline_stage_duration_seconds" in m_text
        assert 'stage="action"' in m_text


def test_pipeline_audit_event_emission(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    from fraud_detection.audit import AuditEvent, AuditSink

    _, model, dataset = api_context

    class MemoryAuditSink(AuditSink):
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []

        def emit(self, event: AuditEvent) -> None:
            self.events.append(event)

        def close(self) -> None:
            pass

    sink = MemoryAuditSink()
    app = create_app(model=model, enable_pipeline=True, audit_sink=sink)
    with TestClient(app) as client:
        rec = dataset.features.iloc[0].to_dict()
        client.post("/v1/pipeline/score", json={"transaction": rec})

    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.event_type == "scoring"
    assert "execution_trace" in event.payload
    assert "pipeline_stages" in event.payload
    assert len(event.payload["pipeline_stages"]) == 5


def test_pipeline_custom_graph_and_env_var(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fraud_detection.pipeline import DecisionGraph, PipelineNode, StageType

    _, model, dataset = api_context

    monkeypatch.setenv(PIPELINE_ENABLED_ENVIRONMENT_VARIABLE, "1")
    app_env = create_app(model=model)
    with TestClient(app_env) as client:
        h_resp = client.get("/health")
        assert h_resp.json().get("pipeline_enabled") is True

    custom_graph = DecisionGraph("custom_mini_graph")
    custom_graph.add_node(
        PipelineNode(
            name="custom_action",
            stage_type=StageType.ACTION,
            processor=lambda _ctx: {
                "decision": "DENY",
                "is_fraud": True,
                "fraud_probability": 0.99,
            },
            required=True,
        )
    )
    app_custom = create_app(model=model, pipeline=custom_graph)
    with TestClient(app_custom) as client:
        topo_resp = client.get("/v1/pipeline/topology")
        assert topo_resp.json()["name"] == "custom_mini_graph"
        assert topo_resp.json()["node_count"] == 1

        rec = dataset.features.iloc[0].to_dict()
        score_resp = client.post("/v1/pipeline/score", json={"transaction": rec})
        assert score_resp.status_code == 200
        res = score_resp.json()
        assert res["decision"] == "DENY"
        assert res["is_fraud"] is True
        assert res["fraud_probability"] == 0.99


def test_pipeline_cache_endpoints_disabled(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context

    # Case 1: Pipeline disabled entirely
    app_no_pipe = create_app(model=model, enable_pipeline=False)
    with TestClient(app_no_pipe) as client:
        stats_resp = client.get("/v1/pipeline/cache/stats")
        assert stats_resp.status_code == 404
        assert "not enabled" in stats_resp.json()["detail"]

        clear_resp = client.post("/v1/pipeline/cache/clear")
        assert clear_resp.status_code == 404
        assert "not enabled" in clear_resp.json()["detail"]

    # Case 2: Pipeline enabled, but cache disabled
    app_no_cache = create_app(model=model, enable_pipeline=True, enable_pipeline_cache=False)
    with TestClient(app_no_cache) as client:
        stats_resp = client.get("/v1/pipeline/cache/stats")
        assert stats_resp.status_code == 404
        assert "Pipeline caching is not enabled" in stats_resp.json()["detail"]

        clear_resp = client.post("/v1/pipeline/cache/clear")
        assert clear_resp.status_code == 404
        assert "Pipeline caching is not enabled" in clear_resp.json()["detail"]


def test_pipeline_cache_endpoints_lifecycle_and_prometheus_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context
    app = create_app(
        model=model,
        enable_pipeline=True,
        enable_pipeline_cache=True,
        enable_speculative_pipeline=True,
        pipeline_cache_ttl_seconds=120.0,
        pipeline_cache_max_size=500,
    )
    with TestClient(app) as client:
        # Initial stats
        init_stats = client.get("/v1/pipeline/cache/stats")
        assert init_stats.status_code == 200
        stats_data = init_stats.json()
        assert stats_data["hits"] == 0
        assert stats_data["misses"] == 0
        assert stats_data["size"] == 0
        assert stats_data["nodes"]["rules"]["max_size"] == 500
        assert stats_data["hit_ratio"] == 0.0

        rec = dataset.features.iloc[0].to_dict()

        # First score: fills cache
        score1 = client.post("/v1/pipeline/score", json={"transaction": rec})
        assert score1.status_code == 200

        after1_stats = client.get("/v1/pipeline/cache/stats").json()
        assert after1_stats["misses"] >= 1
        assert after1_stats["size"] >= 1

        # Second score: identical transaction hits cache
        score2 = client.post("/v1/pipeline/score", json={"transaction": rec})
        assert score2.status_code == 200

        after2_stats = client.get("/v1/pipeline/cache/stats").json()
        assert after2_stats["hits"] >= 1
        assert after2_stats["hit_ratio"] > 0.0

        # Clear cache
        clear_resp = client.post("/v1/pipeline/cache/clear")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["status"] == "cleared"

        after_clear_stats = client.get("/v1/pipeline/cache/stats").json()
        assert after_clear_stats["size"] == 0

        # Prometheus metrics
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_pipeline_cache_hits_total" in metrics_text
        assert "fraud_pipeline_cache_misses_total" in metrics_text
        assert "fraud_pipeline_speculative_executions_total" in metrics_text


def test_pipeline_cache_audit_event_emission(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    from fraud_detection.audit import AuditEvent, AuditSink

    _, model, dataset = api_context

    class TestAuditSink(AuditSink):
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []

        def emit(self, event: AuditEvent) -> None:
            self.events.append(event)

        def close(self) -> None:
            pass

    sink = TestAuditSink()
    app = create_app(
        model=model,
        enable_pipeline=True,
        enable_pipeline_cache=True,
        enable_speculative_pipeline=True,
        audit_sink=sink,
    )
    with TestClient(app) as client:
        rec = dataset.features.iloc[0].to_dict()
        client.post("/v1/pipeline/score", json={"transaction": rec})
        client.post("/v1/pipeline/score", json={"transaction": rec})

    assert len(sink.events) == 2
    ev1, ev2 = sink.events[0], sink.events[1]

    assert "cache_hits" in ev1.payload
    assert "cache_misses" in ev1.payload
    assert "speculative_executed" in ev1.payload
    assert "speculative_hit" in ev1.payload

    assert ev1.payload["cache_hits"] == 0
    assert ev1.payload["cache_misses"] >= 1

    assert ev2.payload["cache_hits"] >= 1
    assert isinstance(ev2.payload["speculative_executed"], bool)
    assert isinstance(ev2.payload["speculative_hit"], bool)


def test_pipeline_cache_configured_via_environment(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, dataset = api_context
    monkeypatch.setenv("FRAUD_PIPELINE_ENABLED", "1")
    monkeypatch.setenv("FRAUD_PIPELINE_CACHE_ENABLED", "true")
    monkeypatch.setenv("FRAUD_PIPELINE_SPECULATIVE_ENABLED", "yes")
    monkeypatch.setenv("FRAUD_PIPELINE_CACHE_TTL_SECONDS", "90")
    monkeypatch.setenv("FRAUD_PIPELINE_CACHE_MAX_SIZE", "321")
    app = create_app(model=model)
    with TestClient(app) as client:
        rec = dataset.features.iloc[0].to_dict()
        assert client.post("/v1/pipeline/score", json={"transaction": rec}).status_code == 200
        stats = client.get("/v1/pipeline/cache/stats")
        assert stats.status_code == 200
        assert stats.json()["nodes"]["rules"]["max_size"] == 321


def test_pipeline_replay_endpoint_and_metrics(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    from fraud_detection.audit import AuditEvent, AuditSink

    _, model, dataset = api_context

    class CaptureSink(AuditSink):
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []

        def emit(self, event: AuditEvent) -> None:
            self.events.append(event)

        def close(self) -> None:
            pass

    # Disabled pipeline returns 404
    app_disabled = create_app(model=model, enable_pipeline=False)
    with TestClient(app_disabled) as disabled_client:
        res_404 = disabled_client.post(
            "/v1/pipeline/replay",
            json={"audit_log_path": str(tmp_path / "nonexistent.jsonl")},
        )
        assert res_404.status_code == 404
        assert "not enabled" in res_404.json()["detail"]

    sink = CaptureSink()
    app = create_app(model=model, enable_pipeline=True, audit_sink=sink)

    rec1 = {str(k): float(v) for k, v in dataset.features.iloc[0].to_dict().items()}
    rec2 = {str(k): float(v) for k, v in dataset.features.iloc[1].to_dict().items()}

    audit_log_path = tmp_path / "replay_test.jsonl"
    events = [
        {
            "event_id": "api_rep_1",
            "event_type": "scoring",
            "payload": {
                "predictions": [
                    {"fraud_probability": 0.9999, "decision": "DENY"},
                    {"fraud_probability": 0.0001, "decision": "ALLOW"},
                ],
                "features": [rec1, rec2],
            },
        }
    ]
    with audit_log_path.open("w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")

    with TestClient(app) as client:
        # Missing audit log -> 404
        missing_res = client.post(
            "/v1/pipeline/replay",
            json={"audit_log_path": str(tmp_path / "does_not_exist.jsonl")},
        )
        assert missing_res.status_code == 404
        assert "Audit log file not found" in missing_res.json()["detail"]

        # Missing external data path -> 404
        missing_data_res = client.post(
            "/v1/pipeline/replay",
            json={
                "audit_log_path": str(audit_log_path),
                "data_path": str(tmp_path / "missing_data.csv"),
            },
        )
        assert missing_data_res.status_code == 404
        assert "External data file not found" in missing_data_res.json()["detail"]

        # Valid replay request
        ok_res = client.post(
            "/v1/pipeline/replay",
            json={
                "audit_log_path": str(audit_log_path),
                "tolerance": 1e-6,
                "max_discrepancies": 50,
            },
        )
        assert ok_res.status_code == 200
        body = ok_res.json()
        assert body["replayed_events"] == 1
        assert body["total_transactions"] == 2
        assert body["status"] in ("MATCH", "DIVERGENT")
        assert "transition_matrix" in body
        assert "stage_latencies" in body

        # Check Prometheus metrics
        m_res = client.get("/metrics")
        assert m_res.status_code == 200
        assert "fraud_pipeline_replay_evaluations_total" in m_res.text
        assert "fraud_pipeline_replay_discrepancies_total" in m_res.text

    assert any(ev.event_type == "pipeline_replay" for ev in sink.events)


def test_pipeline_counterfactual_endpoint(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    client, _, _ = api_context

    # Valid counterfactual evaluation with ground truth
    res = client.post(
        "/v1/pipeline/counterfactual",
        json={
            "probabilities": [0.1, 0.35, 0.65, 0.9],
            "candidate_review_threshold": 0.3,
            "candidate_deny_threshold": 0.75,
            "baseline_review_threshold": 0.5,
            "baseline_deny_threshold": 0.8,
            "y_true": [0, 0, 1, 1],
            "manual_review_cost": 5.0,
            "false_deny_cost": 50.0,
            "missed_fraud_cost": 200.0,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["rows"] == 4
    assert data["baseline_metrics"] is not None
    assert data["candidate_metrics"] is not None
    assert data["cost_delta"] is not None
    assert data["fraud_catch_delta"] is not None

    # Invalid candidate thresholds (review > deny) -> 422 Pydantic validation error
    bad_thresh = client.post(
        "/v1/pipeline/counterfactual",
        json={
            "probabilities": [0.1, 0.5],
            "candidate_review_threshold": 0.8,
            "candidate_deny_threshold": 0.4,
        },
    )
    assert bad_thresh.status_code == 422

    # Partial baseline threshold -> 422
    partial_base = client.post(
        "/v1/pipeline/counterfactual",
        json={
            "probabilities": [0.1, 0.5],
            "candidate_review_threshold": 0.3,
            "candidate_deny_threshold": 0.7,
            "baseline_review_threshold": 0.4,
        },
    )
    assert partial_base.status_code == 422

    # Mismatched y_true length -> 400
    bad_y = client.post(
        "/v1/pipeline/counterfactual",
        json={
            "probabilities": [0.1, 0.5, 0.9],
            "candidate_review_threshold": 0.3,
            "candidate_deny_threshold": 0.7,
            "y_true": [0, 1],
        },
    )
    assert bad_y.status_code == 400
    assert "Length of y_true" in bad_y.json()["detail"]


def test_pipeline_circuit_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, dataset = api_context

    # 1. Pipeline disabled -> 404
    app_disabled = create_app(model=model, enable_pipeline=False)
    with TestClient(app_disabled) as client:
        res = client.get("/v1/pipeline/circuits")
        assert res.status_code == 404
        assert "not enabled" in res.json()["detail"]
        reset_res = client.post("/v1/pipeline/circuits/reset", json={})
        assert reset_res.status_code == 404

    # 2. Pipeline enabled, circuit breakers disabled -> 404
    app_no_cb = create_app(
        model=model,
        enable_pipeline=True,
        enable_pipeline_circuit_breaker=False,
    )
    with TestClient(app_no_cb) as client:
        res = client.get("/v1/pipeline/circuits")
        assert res.status_code == 404
        assert "circuit breakers are not enabled" in res.json()["detail"]
        reset_res = client.post("/v1/pipeline/circuits/reset", json={})
        assert reset_res.status_code == 404

    # 3. Pipeline enabled with circuit breakers
    app_cb = create_app(
        model=model,
        enable_pipeline=True,
        enable_pipeline_circuit_breaker=True,
        pipeline_circuit_failure_threshold=2,
        pipeline_circuit_recovery_timeout_seconds=10.0,
    )
    with TestClient(app_cb) as client:
        status_res = client.get("/v1/pipeline/circuits")
        assert status_res.status_code == 200
        data = status_res.json()
        assert data["total_trips"] == 0
        assert data["total_short_circuits"] == 0
        assert "rules" in data["nodes"]

        # Trip the rules circuit breaker manually via executor
        executor = app_cb.state.pipeline_executor
        assert executor is not None
        executor.circuits.record_failure("rules", reason="chaos_error")
        executor.circuits.record_failure("rules", reason="chaos_error")

        status_after_trip = client.get("/v1/pipeline/circuits").json()
        assert status_after_trip["total_trips"] >= 1
        assert "rules" in status_after_trip["open_nodes"]

        # Scoring will fast-fail 'rules' node and record short circuit
        rec = dataset.features.iloc[0].to_dict()
        score_res = client.post("/v1/pipeline/score", json={"transaction": rec})
        assert score_res.status_code == 200
        score_data = score_res.json()
        assert "rules" in score_data["circuit_short_circuits"]
        assert score_data["degraded"] is True

        # Verify Prometheus metrics sync
        m_res = client.get("/metrics")
        assert m_res.status_code == 200
        assert 'fraud_pipeline_circuit_state{stage="rules"} 1.0' in m_res.text
        assert 'fraud_pipeline_circuit_short_circuits_total{stage="rules"}' in m_res.text

        # Reset specific node
        reset_res = client.post("/v1/pipeline/circuits/reset", json={"stage_name": "rules"})
        assert reset_res.status_code == 200
        assert reset_res.json()["reset_nodes"] == ["rules"]

        # Verify state is closed again
        status_after_reset = client.get("/v1/pipeline/circuits").json()
        assert "rules" not in status_after_reset["open_nodes"]

        # Reset all nodes
        reset_all = client.post("/v1/pipeline/circuits/reset", json={})
        assert reset_all.status_code == 200
        assert "rules" in reset_all.json()["reset_nodes"]


def test_pipeline_chaos_endpoint_and_audit(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    from fraud_detection.audit import AuditEvent, AuditSink

    class LocalCaptureSink(AuditSink):
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []

        def emit(self, event: AuditEvent) -> None:
            self.events.append(event)

        def close(self) -> None:
            pass

    _, model, dataset = api_context
    sink = LocalCaptureSink()
    app = create_app(
        model=model,
        enable_pipeline=True,
        enable_pipeline_circuit_breaker=True,
        audit_sink=sink,
    )
    records = dataset.features.iloc[:10].to_dict(orient="records")

    with TestClient(app) as client:
        # Invalid payload (unknown fault_type) -> 422
        bad_type_res = client.post(
            "/v1/pipeline/chaos",
            json={
                "records": records,
                "fault_specs": [{"node_name": "rules", "fault_type": "unknown_fault"}],
            },
        )
        assert bad_type_res.status_code == 422

        # Invalid indices (end < start) -> 422
        bad_idx_res = client.post(
            "/v1/pipeline/chaos",
            json={
                "records": records,
                "fault_specs": [
                    {
                        "node_name": "rules",
                        "fault_type": "exception",
                        "start_index": 5,
                        "end_index": 2,
                    }
                ],
            },
        )
        assert bad_idx_res.status_code == 422

        # Valid chaos simulation with circuit breaking
        ok_res = client.post(
            "/v1/pipeline/chaos",
            json={
                "records": records,
                "fault_specs": [
                    {
                        "node_name": "rules",
                        "fault_type": "exception",
                        "start_index": 0,
                        "end_index": 3,
                        "error_message": "Synthetic Chaos Error",
                    }
                ],
                "sla_budget_ms": 500.0,
                "enable_circuit_breaker": True,
                "circuit_failure_threshold": 2,
                "circuit_recovery_timeout_seconds": 0.01,
            },
        )
        assert ok_res.status_code == 200
        report = ok_res.json()
        assert report["total_transactions"] == 10
        assert report["circuit_breaker_enabled"] is True
        assert report["circuit_trips"] >= 1
        assert report["short_circuited_calls"] >= 1
        assert report["recovered"] is True
        assert "rules" in report["stage_metrics"]

        # Verify Prometheus metrics
        m_res = client.get("/metrics")
        assert m_res.status_code == 200
        assert "fraud_pipeline_chaos_simulations_total" in m_res.text

    # Verify chaos audit event was emitted
    chaos_events = [ev for ev in sink.events if ev.event_type == "pipeline_chaos"]
    assert len(chaos_events) == 1
    ch_ev = chaos_events[0]
    assert ch_ev.payload["circuit_breaker_enabled"] is True
    assert ch_ev.payload["circuit_trips"] >= 1


def test_pipeline_circuits_and_chaos_error_handling(
    api_context: tuple[Any, FraudModel, Any],
) -> None:
    _, model, _ = api_context
    # Standard app without pipeline enabled
    app_no_pipe = create_app(model=model)
    with TestClient(app_no_pipe) as client:
        res_c = client.get("/v1/pipeline/circuits")
        assert res_c.status_code == 404

        res_r = client.post("/v1/pipeline/circuits/reset", json={})
        assert res_r.status_code == 404

        res_ch = client.post("/v1/pipeline/chaos", json={"records": [{}], "fault_specs": []})
        assert res_ch.status_code == 404

    # Pipeline enabled app
    from fraud_detection.audit import AuditEvent, AuditSink

    class ChaosTestSink(AuditSink):
        def emit(self, event: AuditEvent) -> None:
            pass

        def close(self) -> None:
            pass

    sink = ChaosTestSink()
    app_pipe = create_app(model=model, enable_pipeline=True, audit_sink=sink)
    with TestClient(app_pipe) as client:
        # Non-existent node name
        bad_node = client.post(
            "/v1/pipeline/chaos",
            json={
                "records": [{}],
                "fault_specs": [{"node_name": "does_not_exist", "fault_type": "exception"}],
            },
        )
        assert bad_node.status_code == 400

        # Audit sink failure during chaos
        def exploding_emit(_ev: Any) -> None:
            raise RuntimeError("Disk write failed")

        sink.emit = exploding_emit  # type: ignore[assignment]
        ok_res = client.post(
            "/v1/pipeline/chaos",
            json={"records": [{}], "fault_specs": []},
        )
        assert ok_res.status_code == 200


def test_feedback_api_endpoints_and_telemetry(
    api_context: tuple[Any, FraudModel, Any],
    tmp_path: Path,
) -> None:
    from fraud_detection.audit import AuditEvent, AuditSink

    class FeedbackTestSink(AuditSink):
        def __init__(self) -> None:
            self.events: list[AuditEvent] = []

        def emit(self, event: AuditEvent) -> None:
            self.events.append(event)

        def close(self) -> None:
            pass

    _, model, _ = api_context
    sink = FeedbackTestSink()
    app = create_app(model=model, audit_sink=sink)

    with TestClient(app) as client:
        # 1. GET /v1/feedback/maturation on empty store
        res_mat = client.get("/v1/feedback/maturation")
        assert res_mat.status_code == 200
        mat_data = res_mat.json()
        assert mat_data["total_labels_observed"] == 0

        # 2. POST /v1/feedback/labels validation error
        bad_res = client.post(
            "/v1/feedback/labels",
            json={
                "labels": [
                    {
                        "transaction_id": "tx_bad",
                        "event_timestamp": 500.0,
                        "label_timestamp": 100.0,
                        "dispute_type": "chargeback",
                    }
                ]
            },
        )
        assert bad_res.status_code == 400

        # 3. POST /v1/feedback/labels valid batch
        valid_payload = {
            "labels": [
                {
                    "transaction_id": "tx_fb_1",
                    "event_timestamp": 1000.0,
                    "label_timestamp": 1000.0 + 86400.0,
                    "dispute_type": "chargeback",
                    "is_fraud": True,
                    "amount": 250.0,
                    "label_source": "network_report",
                    "entity_key": "card_fb_1",
                },
                {
                    "transaction_id": "tx_fb_2",
                    "event_timestamp": 1000.0,
                    "label_timestamp": 1000.0 + 172800.0,
                    "dispute_type": "merchant_inquiry",
                    "is_fraud": False,
                    "amount": 75.0,
                    "label_source": "merchant_feed",
                },
            ]
        }
        ingest_res = client.post("/v1/feedback/labels", json=valid_payload)
        assert ingest_res.status_code == 200
        ingest_data = ingest_res.json()
        assert ingest_data["status"] == "ingested"
        assert ingest_data["ingested_count"] == 2
        assert ingest_data["total_stored"] == 2

        # Verify audit events emitted for label ingestion
        label_events = [ev for ev in sink.events if ev.event_type == "delayed_label_ingestion"]
        assert len(label_events) == 2
        assert label_events[0].payload["transaction_id"] == "tx_fb_1"

        # Verify metrics updated
        m_res = client.get("/metrics")
        assert m_res.status_code == 200
        assert (
            'fraud_delayed_labels_ingested_total{dispute_type="chargeback",is_fraud="true"} 1.0'
            in m_res.text
        )

        # 4. GET /v1/feedback/maturation with data
        res_mat2 = client.get("/v1/feedback/maturation")
        assert res_mat2.status_code == 200
        mat_data2 = res_mat2.json()
        assert mat_data2["total_labels_observed"] == 2
        assert mat_data2["p50_delay_days"] == 1.5
        assert mat_data2["max_delay_days"] == 2.0

        # 5. GET /v1/feedback/surveillance with non-existent audit log
        res_surv_empty = client.get("/v1/feedback/surveillance?audit_log_path=nonexistent.jsonl")
        assert res_surv_empty.status_code == 200
        surv_data_empty = res_surv_empty.json()
        assert surv_data_empty["total_matured_transactions"] == 0
        assert surv_data_empty["realized_metrics"]["total_transactions"] == 0

        # 6. GET /v1/feedback/surveillance with valid matched audit log
        audit_file = tmp_path / "audit_feedback.jsonl"
        audit_lines = [
            json.dumps(
                {
                    "event_type": "scoring",
                    "timestamp": 1000.0,
                    "payload": {
                        "predictions": [
                            {
                                "transaction_id": "tx_fb_1",
                                "fraud_probability": 0.85,
                                "decision": "deny",
                                "amount": 250.0,
                            }
                        ]
                    },
                }
            ),
            json.dumps(
                {
                    "event_type": "scoring",
                    "timestamp": 1000.0,
                    "payload": {
                        "predictions": [
                            {
                                "transaction_id": "tx_fb_2",
                                "fraud_probability": 0.05,
                                "decision": "allow",
                                "amount": 75.0,
                            }
                        ]
                    },
                }
            ),
        ]
        audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

        surv_url = (
            f"/v1/feedback/surveillance?audit_log_path={audit_file.as_posix()}"
            f"&target_maturity_level=0.0"
        )
        res_surv = client.get(surv_url)
        assert res_surv.status_code == 200
        surv_data = res_surv.json()
        assert surv_data["total_matured_transactions"] == 2
        assert surv_data["realized_metrics"]["true_positives"] == 1
        assert surv_data["realized_metrics"]["true_negatives"] == 1
        assert surv_data["realized_metrics"]["realized_precision"] == 1.0

        # Verify gauges updated in /metrics
        m_res2 = client.get("/metrics")
        assert "fraud_realized_auprc" in m_res2.text
        assert "fraud_realized_precision 1.0" in m_res2.text

        # 7. Surveillance with trigger policy breach
        bad_pol_url = (
            f"/v1/feedback/surveillance?audit_log_path={audit_file.as_posix()}"
            f"&target_maturity_level=0.0&min_matured_transactions=1&min_precision=1.1"
        )
        res_surv_trig = client.get(bad_pol_url)
        assert res_surv_trig.status_code == 400

        # Ingest a false positive
        client.post(
            "/v1/feedback/labels",
            json={
                "labels": [
                    {
                        "transaction_id": "tx_fb_3",
                        "event_timestamp": 1000.0,
                        "label_timestamp": 1000.0 + 86400.0,
                        "dispute_type": "friendly_fraud",
                        "is_fraud": False,
                        "amount": 100.0,
                    }
                ]
            },
        )
        audit_lines.append(
            json.dumps(
                {
                    "event_type": "scoring",
                    "timestamp": 1000.0,
                    "payload": {
                        "predictions": [
                            {
                                "transaction_id": "tx_fb_3",
                                "fraud_probability": 0.9,
                                "decision": "deny",
                                "amount": 100.0,
                            }
                        ]
                    },
                }
            )
        )
        audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

        breach_url = (
            f"/v1/feedback/surveillance?audit_log_path={audit_file.as_posix()}"
            f"&target_maturity_level=0.0&min_matured_transactions=2&min_precision=0.7"
        )
        res_surv_breach = client.get(breach_url)
        assert res_surv_breach.status_code == 200
        breach_data = res_surv_breach.json()
        assert breach_data["trigger_event"] is not None
        assert "precision" in breach_data["trigger_event"]["breached_metrics"]

        # Verify trigger counter incremented
        m_res3 = client.get("/metrics")
        assert "fraud_retraining_triggers_total 1.0" in m_res3.text

        # Verify retraining trigger audit event emitted
        trig_events = [ev for ev in sink.events if ev.event_type == "retraining_trigger"]
        assert len(trig_events) == 1
        assert "precision" in trig_events[0].payload["breached_metrics"]


def test_api_models_reload_endpoint(tmp_path: Path) -> None:
    """Test POST /v1/models/reload with valid, attestation-verified, and invalid paths."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])

    trainer1 = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression", random_state=1))
    cand1 = trainer1.train(dataset)
    m1_path = tmp_path / "model_v1"
    export_certified_candidate(cand1, m1_path)

    trainer2 = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression", random_state=2))
    cand2 = trainer2.train(dataset)
    m2_path = tmp_path / "model_v2"
    key_dir = tmp_path / "keys"
    key_dir.mkdir()
    priv_pem = key_dir / "ed25519_private.pem"
    pub_pem = key_dir / "ed25519_public.pem"
    write_keypair(priv_pem, pub_pem)
    export_certified_candidate(cand2, m2_path, signing_key_path=priv_pem)

    app = create_app(model=cand1.model, model_path=m1_path)
    with TestClient(app) as client:
        # 1. Reload to model_v2 without attestation requirement
        res = client.post("/v1/models/reload", json={"model_path": str(m2_path)})
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "reloaded"
        expected_v2 = str(cand2.model.metadata.get("dataset_fingerprint", ""))[:12]
        assert data["new_model_version"] == expected_v2

        # 2. Reload with attestation and public key verification
        res_att = client.post(
            "/v1/models/reload",
            json={
                "model_path": str(m2_path),
                "require_attestation": True,
                "trusted_key_path": str(pub_pem),
            },
        )
        assert res_att.status_code == 200
        assert res_att.json()["verified"] is True

        # 3. Reload with non-existent path returns 400
        res_bad = client.post(
            "/v1/models/reload",
            json={"model_path": str(tmp_path / "nonexistent")},
        )
        assert res_bad.status_code == 400

        # 4. Check telemetry counter
        m_res = client.get("/metrics")
        assert "fraud_model_promotions_total" in m_res.text


def test_api_models_promote_endpoint(tmp_path: Path) -> None:
    """Test POST /v1/models/promote for Canary and Full champion promotion."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])

    trainer1 = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression", random_state=1))
    cand1 = trainer1.train(dataset)
    m1_path = tmp_path / "model_v1"
    export_certified_candidate(cand1, m1_path)

    trainer2 = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression", random_state=2))
    cand2 = trainer2.train(dataset)
    m2_path = tmp_path / "model_v2"
    export_certified_candidate(cand2, m2_path)
    expected_v2 = str(cand2.model.metadata.get("dataset_fingerprint", ""))[:12]

    app = create_app(model=cand1.model, model_path=m1_path)
    with TestClient(app) as client:
        # 1. Promote to canary with 25% traffic
        res_canary = client.post(
            "/v1/models/promote",
            json={
                "candidate_path": str(m2_path),
                "promotion_type": "canary",
                "canary_percentage": 25.0,
                "require_attestation": False,
            },
        )
        assert res_canary.status_code == 200
        c_data = res_canary.json()
        assert c_data["status"] == "promoted"
        assert c_data["promotion_type"] == "canary"
        assert c_data["canary_percentage"] == 25.0
        assert c_data["challenger_model_version"] == expected_v2

        # 2. Promote to full champion
        res_full = client.post(
            "/v1/models/promote",
            json={
                "candidate_path": str(m2_path),
                "promotion_type": "full",
                "require_attestation": False,
            },
        )
        assert res_full.status_code == 200
        f_data = res_full.json()
        assert f_data["status"] == "promoted"
        assert f_data["promotion_type"] == "full"
        assert f_data["champion_model_version"] == expected_v2

        # 3. Reject invalid path
        res_bad = client.post(
            "/v1/models/promote",
            json={"candidate_path": str(tmp_path / "missing")},
        )
        assert res_bad.status_code == 400


def test_api_retraining_trigger_endpoint(tmp_path: Path) -> None:
    """Test POST /v1/retraining/trigger with synthetic audit log and label store."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])

    trainer = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression"))
    base_cand = trainer.train(dataset)
    m_path = tmp_path / "base_model"
    export_certified_candidate(base_cand, m_path)

    audit_file = tmp_path / "scoring_audit.jsonl"
    audit_lines = []
    labels = []
    for i, row in raw_df.iterrows():
        tx_id = f"tx_{i:04d}"
        feat_dict = {c: float(row[c]) for c in raw_df.columns if c != "Class"}
        is_fraud = int(row["Class"])
        audit_lines.append(
            json.dumps(
                {
                    "event_type": "scoring",
                    "timestamp": 1000.0 + float(i),
                    "payload": {
                        "predictions": [
                            {
                                "transaction_id": tx_id,
                                "fraud_probability": 0.8 if is_fraud else 0.1,
                                "decision": "deny" if is_fraud else "allow",
                                "amount": 50.0,
                            }
                        ],
                        "features": [feat_dict],
                    },
                }
            )
        )
        labels.append(
            {
                "transaction_id": tx_id,
                "event_timestamp": 1000.0 + float(i),
                "label_timestamp": 1000.0 + float(i) + 3600.0,
                "dispute_type": "chargeback" if is_fraud else "friendly_fraud",
                "is_fraud": bool(is_fraud),
                "amount": 50.0,
            }
        )
    audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    app = create_app(model=base_cand.model, model_path=m_path)
    app.state.audit_log_path = str(audit_file)

    with TestClient(app) as client:
        # Ingest labels
        res_lbl = client.post("/v1/feedback/labels", json={"labels": labels})
        assert res_lbl.status_code == 200

        # Trigger retraining
        out_dir = tmp_path / "candidate_export"
        res_trig = client.post(
            "/v1/retraining/trigger",
            json={
                "trigger_reason": "scheduled_pipeline",
                "estimator": "logistic_regression",
                "output_dir": str(out_dir),
                "auto_promote": True,
                "promotion_type": "canary",
                "canary_percentage": 10.0,
                "audit_log_path": str(audit_file),
            },
        )
        assert res_trig.status_code == 200
        trig_data = res_trig.json()
        assert trig_data["status"] == "completed"
        assert trig_data["verification_passed"] is True
        assert trig_data["promoted"] is True
        assert "pr_auc" in trig_data["metrics"]

        # Check prometheus metrics
        m_res = client.get("/metrics")
        assert "fraud_retraining_runs_total" in m_res.text
        assert "fraud_challenger_verification_status" in m_res.text

        # Test failure on insufficient data / invalid log
        app.state.audit_log_path = str(tmp_path / "empty_log.jsonl")
        res_empty = client.post("/v1/retraining/trigger", json={"trigger_reason": "test_failure"})
        assert res_empty.status_code == 400


def test_api_models_reload_and_promote_error_branches(tmp_path: Path) -> None:
    """Test error handling in reload, promote, and trigger endpoints."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])
    trainer = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression"))
    cand = trainer.train(dataset)
    m_dir = tmp_path / "model"
    export_certified_candidate(cand, m_dir)

    app = create_app(model=cand.model, model_path=m_dir)
    with TestClient(app) as client:
        # 1. Attestation failure on reload
        res_reload_att = client.post(
            "/v1/models/reload",
            json={"model_path": str(m_dir), "require_attestation": True},
        )
        assert res_reload_att.status_code == 400
        assert "Attestation verification failed" in res_reload_att.json()["detail"]

        # 2. Corrupt model on reload
        corrupt_dir = tmp_path / "corrupt_model"
        corrupt_dir.mkdir()
        (corrupt_dir / "model.joblib").write_text("junk")
        (corrupt_dir / "manifest.json").write_text("{}")
        res_reload_corrupt = client.post(
            "/v1/models/reload",
            json={"model_path": str(corrupt_dir)},
        )
        assert res_reload_corrupt.status_code == 400

        # 3. Attestation failure on promote
        res_promote_att = client.post(
            "/v1/models/promote",
            json={"candidate_path": str(m_dir), "require_attestation": True},
        )
        assert res_promote_att.status_code == 400
        assert "Candidate verification gate failed" in res_promote_att.json()["detail"]

        # 4. Corrupt candidate on promote
        res_promote_corrupt = client.post(
            "/v1/models/promote",
            json={"candidate_path": str(corrupt_dir)},
        )
        assert res_promote_corrupt.status_code == 400


def test_api_models_promote_canary_creates_router(tmp_path: Path) -> None:
    """Test /v1/models/promote with canary creates router when router is None."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])
    cand = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression")).train(dataset)
    m_dir = tmp_path / "model_canary"
    export_certified_candidate(cand, m_dir)

    app = create_app(model=cand.model, model_path=m_dir)
    app.state.router = None  # Explicitly ensure router is None

    with TestClient(app) as client:
        res = client.post(
            "/v1/models/promote",
            json={
                "candidate_path": str(m_dir),
                "promotion_type": "canary",
                "canary_percentage": 20.0,
                "require_attestation": False,
            },
        )
        assert res.status_code == 200
        assert res.json()["canary_percentage"] == 20.0
        assert app.state.router is not None


def test_api_retraining_trigger_auto_promote_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test /v1/retraining/trigger handles auto_promote (canary & full) and candidate export."""
    raw_df = generate_synthetic_data(rows=300, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])
    champ = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression")).train(dataset)
    m_dir = tmp_path / "champ_model"
    export_certified_candidate(champ, m_dir)

    # Prepare audit log and labels
    audit_lines = []
    labels = []
    for idx, row in raw_df.iterrows():
        tx_id = f"tx_{idx:04d}"
        feat_dict = {c: float(row[c]) for c in raw_df.columns if c != "Class"}
        is_fraud = int(row["Class"])
        audit_lines.append(
            json.dumps(
                {
                    "event_type": "scoring",
                    "timestamp": 1000.0 + float(idx),
                    "payload": {
                        "predictions": [
                            {
                                "transaction_id": tx_id,
                                "fraud_probability": 0.8 if is_fraud else 0.1,
                                "decision": "deny" if is_fraud else "allow",
                                "amount": float(row["Amount"]),
                            }
                        ],
                        "features": [feat_dict],
                    },
                }
            )
        )
        labels.append(
            {
                "transaction_id": tx_id,
                "event_timestamp": 1000.0 + float(idx),
                "label_timestamp": 1000.0 + float(idx) + 3600.0,
                "dispute_type": "chargeback" if is_fraud else "friendly_fraud",
                "is_fraud": bool(is_fraud),
                "amount": float(row["Amount"]),
            }
        )
    audit_log = tmp_path / "audit_retrain.jsonl"
    audit_log.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    out_export = tmp_path / "cand_export"
    app = create_app(model=champ.model, model_path=m_dir)
    app.state.audit_log_path = str(audit_log)
    app.state.router = None

    with TestClient(app) as client:
        # Clear champion model so candidate verification passes unconditionally
        app.state.model = None

        # Ingest labels
        res_lbl = client.post("/v1/feedback/labels", json={"labels": labels})
        assert res_lbl.status_code == 200

        # 1. Trigger with auto_promote canary and output_dir
        res_canary = client.post(
            "/v1/retraining/trigger",
            json={
                "trigger_reason": "scheduled_weekly",
                "auto_promote": True,
                "promotion_type": "canary",
                "canary_percentage": 15.0,
                "output_dir": str(out_export),
            },
        )
        assert res_canary.status_code == 200
        data_canary = res_canary.json()
        assert data_canary["promoted"] is True
        assert data_canary["attestation_digest"] is not None
        assert (out_export / ATTESTATION_FILENAME).is_file()
        assert app.state.router is not None

        # 2. Trigger with auto_promote direct / full
        res_full = client.post(
            "/v1/retraining/trigger",
            json={
                "trigger_reason": "manual_ad_hoc",
                "auto_promote": True,
                "promotion_type": "full",
            },
        )
        assert res_full.status_code == 200
        assert res_full.json()["promoted"] is True

        # 3. Candidate export error during trigger is handled gracefully
        import fraud_detection.api as api_mod

        def mock_exp_fail(*_args: Any, **_kwargs: Any) -> Any:
            raise RetrainingError("Export failure in trigger")

        monkeypatch.setattr(api_mod, "export_certified_candidate", mock_exp_fail)
        res_exp_fail = client.post(
            "/v1/retraining/trigger",
            json={
                "trigger_reason": "test_export_err",
                "output_dir": str(out_export / "fail"),
            },
        )
        assert res_exp_fail.status_code == 200
        assert res_exp_fail.json()["attestation_digest"] is None


def test_api_retraining_trigger_trainer_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test /v1/retraining/trigger returns 400 when ChallengerTrainer raises an error."""
    raw_df = generate_synthetic_data(rows=250, fraud_rate=0.1, random_state=42)
    dataset = ValidatedDataset(features=raw_df.drop(columns=["Class"]), target=raw_df["Class"])
    champ = ChallengerTrainer(RetrainingConfig(estimator="logistic_regression")).train(dataset)
    m_dir = tmp_path / "champ_m"
    export_certified_candidate(champ, m_dir)

    audit_lines = []
    labels = []
    for idx, row in raw_df.iterrows():
        tx_id = f"tx_{idx:04d}"
        feat_dict = {c: float(row[c]) for c in raw_df.columns if c != "Class"}
        is_fraud = int(row["Class"])
        audit_lines.append(
            json.dumps(
                {
                    "event_type": "scoring",
                    "timestamp": 1000.0 + float(idx),
                    "payload": {
                        "predictions": [
                            {
                                "transaction_id": tx_id,
                                "fraud_probability": 0.8 if is_fraud else 0.1,
                                "decision": "deny" if is_fraud else "allow",
                                "amount": float(row["Amount"]),
                            }
                        ],
                        "features": [feat_dict],
                    },
                }
            )
        )
        labels.append(
            {
                "transaction_id": tx_id,
                "event_timestamp": 1000.0 + float(idx),
                "label_timestamp": 1000.0 + float(idx) + 3600.0,
                "dispute_type": "chargeback" if is_fraud else "friendly_fraud",
                "is_fraud": bool(is_fraud),
                "amount": float(row["Amount"]),
            }
        )
    audit_log = tmp_path / "audit_err.jsonl"
    audit_log.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    app = create_app(model=champ.model, model_path=m_dir)
    app.state.audit_log_path = str(audit_log)

    import fraud_detection.retraining as retrain_mod

    def mock_train_fail(*_args: Any, **_kwargs: Any) -> Any:
        raise RetrainingError("Simulated training crash")

    monkeypatch.setattr(retrain_mod.ChallengerTrainer, "train", mock_train_fail)

    with TestClient(app) as client:
        res_lbl = client.post("/v1/feedback/labels", json={"labels": labels})
        assert res_lbl.status_code == 200

        res = client.post("/v1/retraining/trigger", json={"trigger_reason": "failing_train"})
        assert res.status_code == 400
        assert "Challenger training failed" in res.json()["detail"]


def test_graph_endpoints_lifecycle(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    """Verify operational graph endpoints: stats, entity inspection, ring detection, and reset."""
    _, model, _ = api_context
    graph = EntityGraph(GraphConfig(window_seconds=3600.0, max_transactions=100))
    detector = FraudRingDetector(graph)
    app = create_app(
        model=model,
        entity_graph=graph,
        fraud_ring_detector=detector,
    )

    with TestClient(app) as client:
        # 1. Stats initially empty
        stats_resp = client.get("/v1/graph/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["enabled"] is True
        assert stats["total_transactions"] == 0
        assert stats["total_entities"] == 0

        # 2. Score transactions that ingest into graph
        sample_tx1: dict[str, float] = {
            "Time": 100.0,
            "Amount": 50.0,
        }
        for i in range(1, 29):
            sample_tx1[f"V{i}"] = 0.0

        score_resp1 = client.post(
            "/v1/score",
            json={
                "transaction": sample_tx1,
                "entities": {
                    "card_id": "card-alpha",
                    "device_id": "dev-1",
                    "ip_address": "10.0.0.1",
                },
            },
        )
        assert score_resp1.status_code == 200

        sample_tx2: dict[str, float] = {
            "Time": 110.0,
            "Amount": 75.0,
        }
        for i in range(1, 29):
            sample_tx2[f"V{i}"] = 0.0

        score_resp2 = client.post(
            "/v1/score",
            json={
                "transaction": sample_tx2,
                "entities": {
                    "card_id": "card-beta",
                    "device_id": "dev-1",
                    "ip_address": "10.0.0.1",
                },
            },
        )
        assert score_resp2.status_code == 200

        # 3. Stats after scoring
        stats_resp2 = client.get("/v1/graph/stats")
        assert stats_resp2.status_code == 200
        stats2 = stats_resp2.json()
        assert stats2["total_transactions"] == 2
        assert stats2["total_entities"] >= 3

        # 4. Entity lookup
        ent_resp = client.get("/v1/graph/entity/card_id/card-alpha")
        assert ent_resp.status_code == 200
        ent_data = ent_resp.json()
        assert ent_data["entity_type"] == "card_id"
        assert ent_data["entity_id"] == "card-alpha"
        assert ent_data["transaction_count"] == 1
        assert "device_id" in ent_data["two_hop_entity_counts"]

        # 5. Invalid entity type -> 400
        bad_type = client.get("/v1/graph/entity/invalid_type/foo")
        assert bad_type.status_code == 400
        assert "Invalid entity_type" in bad_type.json()["detail"]

        # 6. Non-existent entity -> 404
        missing_ent = client.get("/v1/graph/entity/card_id/does-not-exist")
        assert missing_ent.status_code == 404

        # 7. Ring detection endpoint
        rings_resp = client.get("/v1/graph/rings")
        assert rings_resp.status_code == 200
        rings_data = rings_resp.json()
        assert rings_data["enabled"] is True
        assert "rings" in rings_data
        assert "total_detected" in rings_data

        # 8. Metrics endpoint exports graph gauges
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_graph_nodes_total" in metrics_text
        assert "fraud_graph_edges_total" in metrics_text

        # 9. Reset endpoint
        reset_resp = client.post("/v1/graph/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["status"] == "ok"

        # Verify stats after reset
        stats_resp3 = client.get("/v1/graph/stats")
        assert stats_resp3.json()["total_transactions"] == 0


def test_graph_disabled_and_environment_defaults(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify behavior when graph is uninitialized or configured via env vars."""
    _, model, _ = api_context

    monkeypatch.setenv("FRAUD_GRAPH_WINDOW_SECONDS", "7200.0")
    monkeypatch.setenv("FRAUD_MAX_GRAPH_NODES", "250")

    app = create_app(model=model)
    with TestClient(app) as client:
        eg = getattr(app.state, "entity_graph", None)
        assert eg is not None
        assert eg.config.window_seconds == 7200.0
        assert eg.config.max_transactions == 250

        # Test when app.state.entity_graph is explicitly cleared
        app.state.entity_graph = None
        app.state.fraud_ring_detector = None

        stats_resp = client.get("/v1/graph/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["enabled"] is False

        ent_resp = client.get("/v1/graph/entity/card_id/c1")
        assert ent_resp.status_code == 404
        assert "not enabled" in ent_resp.json()["detail"]

        rings_resp = client.get("/v1/graph/rings")
        assert rings_resp.status_code == 200
        assert rings_resp.json()["enabled"] is False


def test_geo_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Initial stats
        stats_resp = client.get("/v1/geo/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["enabled"] is True
        assert stats["tracked_entities"] == 0
        assert stats["total_events"] == 0

        # 2. Non-existent trajectory -> 404
        missing_resp = client.get("/v1/geo/velocity/card_unknown_123")
        assert missing_resp.status_code == 404
        assert "no recorded geolocation trajectory" in missing_resp.json()["detail"]

        # 3. Assess without recording (read-only)
        assess1 = client.post(
            "/v1/geo/assess",
            json={
                "entity_id": "card_test_geo_api",
                "timestamp": 1000.0,
                "latitude": 51.5074,
                "longitude": -0.1278,
                "country_code": "GB",
                "city": "London",
                "record": False,
            },
        )
        assert assess1.status_code == 200
        data1 = assess1.json()
        assert data1["has_prior_location"] is False
        assert data1["is_impossible_travel"] is False

        # Verify nothing was recorded
        stats_check1 = client.get("/v1/geo/stats").json()
        assert stats_check1["total_events"] == 0

        # 4. Record first event in London
        assess2 = client.post(
            "/v1/geo/assess",
            json={
                "entity_id": "card_test_geo_api",
                "timestamp": 1000.0,
                "latitude": 51.5074,
                "longitude": -0.1278,
                "country_code": "GB",
                "city": "London",
                "record": True,
            },
        )
        assert assess2.status_code == 200

        # Check velocity endpoint with 1 event
        vel_resp1 = client.get("/v1/geo/velocity/card_test_geo_api")
        assert vel_resp1.status_code == 200
        vel_data1 = vel_resp1.json()
        assert vel_data1["event_count"] == 1
        assert vel_data1["latest_velocity"] is None
        assert len(vel_data1["trajectory"]) == 1

        # 5. Jump to New York 900 seconds later (impossible travel)
        assess3 = client.post(
            "/v1/geo/assess",
            json={
                "entity_id": "card_test_geo_api",
                "timestamp": 1900.0,
                "latitude": 40.7128,
                "longitude": -74.0060,
                "country_code": "US",
                "city": "New York",
                "record": True,
            },
        )
        assert assess3.status_code == 200
        data3 = assess3.json()
        assert data3["has_prior_location"] is True
        assert data3["is_impossible_travel"] is True
        assert data3["velocity_kmh"] > 900.0
        assert data3["is_cross_border"] is True

        # Check velocity endpoint with 2 events
        vel_resp2 = client.get("/v1/geo/velocity/card_test_geo_api")
        assert vel_resp2.status_code == 200
        vel_data2 = vel_resp2.json()
        assert vel_data2["event_count"] == 2
        assert vel_data2["latest_velocity"] is not None
        assert vel_data2["latest_velocity"]["is_impossible_travel"] is True

        # 6. Verify stats after 2 events
        stats_check2 = client.get("/v1/geo/stats").json()
        assert stats_check2["tracked_entities"] == 1
        assert stats_check2["total_events"] == 2

        # 7. Check /metrics endpoint
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_geo_impossible_travel_total" in metrics_text
        assert "fraud_geo_events_total" in metrics_text
        assert "fraud_geo_distance_kilometers" in metrics_text

        # 8. Test /v1/score geo ingestion
        sample_tx: dict[str, float] = {
            "Time": 2500.0,
            "Amount": 120.0,
        }
        for i in range(1, 29):
            sample_tx[f"V{i}"] = 0.0

        score_resp = client.post(
            "/v1/score",
            json={
                "transaction": sample_tx,
                "entities": {
                    "card_id": "card_scored_berlin",
                    "latitude": "52.5200",
                    "longitude": "13.4050",
                    "ip_address": "194.109.6.1",
                },
            },
        )
        assert score_resp.status_code == 200
        stats_check3 = client.get("/v1/geo/stats").json()
        assert stats_check3["tracked_entities"] == 2
        assert stats_check3["total_events"] == 3

        # 9. Test reset endpoint
        reset_resp = client.post("/v1/geo/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["status"] == "ok"
        stats_after_reset = client.get("/v1/geo/stats").json()
        assert stats_after_reset["tracked_entities"] == 0
        assert stats_after_reset["total_events"] == 0


def test_geo_disabled_and_environment_defaults(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context

    monkeypatch.setenv("FRAUD_GEO_WINDOW_SECONDS", "3600.0")
    monkeypatch.setenv("FRAUD_GEO_MAX_SPEED_KMH", "800.0")

    app = create_app(model=model)
    with TestClient(app) as client:
        tracker = getattr(app.state, "geo_tracker", None)
        assert tracker is not None
        assert tracker.window_seconds == 3600.0
        assert tracker.max_speed_kmh == 800.0

        # When geo_tracker is disabled
        app.state.geo_tracker = None
        stats_resp = client.get("/v1/geo/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["enabled"] is False

        vel_resp = client.get("/v1/geo/velocity/foo")
        assert vel_resp.status_code == 404
        assert "not enabled" in vel_resp.json()["detail"]

        assess_resp = client.post(
            "/v1/geo/assess",
            json={
                "entity_id": "foo",
                "timestamp": 1000.0,
                "latitude": 0.0,
                "longitude": 0.0,
            },
        )
        assert assess_resp.status_code == 404


def test_device_api_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, model, _ = api_context
    audit_file = tmp_path / "device_api_audit.jsonl"
    sink = JsonlAuditSink(audit_file)
    app = create_app(model=model, audit_sink=sink)

    with TestClient(app) as client:
        # 1. Initial stats check
        stats_resp = client.get("/v1/device/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["enabled"] is True
        assert stats["tracked_devices"] == 0
        assert stats["card_cycling_threshold"] == 3
        assert stats["device_cycling_threshold"] == 3

        # 2. Query unknown profile returns 404
        prof_404 = client.get("/v1/device/profile/dev_unknown_999")
        assert prof_404.status_code == 404
        assert "no recorded profile" in prof_404.json()["detail"]

        # 3. Invalid payload schema returns 422
        bad_assess = client.post("/v1/device/assess", json={"device": "not_a_dict"})
        assert bad_assess.status_code == 422

        # 4. Clean assessment with record=True
        clean_dev = {
            "device_id": "dev_phone_123",
            "user_agent": (
                "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15"
            ),
            "os_platform": "iOS",
            "browser_family": "Mobile Safari",
            "screen": {"width": 390, "height": 844, "pixel_ratio": 3.0},
            "language": "en-US",
            "timezone_offset_minutes": -300,
            "hardware_concurrency": 6,
            "device_memory_gb": 6,
            "webgl_vendor": "Apple Inc.",
            "webgl_renderer": "Apple GPU",
            "canvas_hash": "canvas_apple_ok_123",
            "audio_hash": "audio_apple_ok_123",
            "is_touch_capable": True,
            "has_webdriver": False,
        }
        pan_card1 = "4532015112830366"  # Luhn valid PAN
        assess1 = client.post(
            "/v1/device/assess",
            json={
                "device": clean_dev,
                "card_id": pan_card1,
                "timestamp": 1000.0,
                "record": True,
            },
        )
        assert assess1.status_code == 200
        data1 = assess1.json()
        assert data1["device_id"] == "dev_phone_123"
        assert len(data1["fingerprint_hash"]) == 64
        assert data1["is_emulator"] is False
        assert data1["is_card_cycling"] is False
        assert data1["distinct_cards_count"] == 1
        assert data1["severity"] == "LOW"
        assert data1["features"]["device_is_emulator"] == 0.0

        # Verify profile is now available with PAN masked
        prof_resp = client.get("/v1/device/profile/dev_phone_123")
        assert prof_resp.status_code == 200
        prof = prof_resp.json()
        assert prof["device_id"] == "dev_phone_123"
        assert prof["transaction_count"] == 1
        assert prof["distinct_cards_count"] == 1
        assert prof["has_emulator_signatures"] is False
        assert prof["cards"] == ["[REDACTED_PAN]"]
        assert prof["active_fingerprint"] is not None

        # 5. Card cycling attack: add card 2 and card 3 to reach threshold=3
        client.post(
            "/v1/device/assess",
            json={
                "device": clean_dev,
                "card_id": "card_user_two",
                "timestamp": 1050.0,
                "record": True,
            },
        )
        assess3 = client.post(
            "/v1/device/assess",
            json={
                "device": clean_dev,
                "card_id": "card_user_three",
                "timestamp": 1100.0,
                "record": True,
            },
        )
        assert assess3.status_code == 200
        data3 = assess3.json()
        assert data3["is_card_cycling"] is True
        assert data3["distinct_cards_count"] == 3
        assert data3["severity"] == "HIGH"

        # 6. Emulator attack: headless Chrome with webdriver
        bot_dev = {
            "device_id": "dev_botnet_999",
            "user_agent": "Mozilla/5.0 HeadlessChrome/120.0.0.0 Safari/537.36",
            "os_platform": "Linux",
            "browser_family": "HeadlessChrome",
            "screen": {"width": 800, "height": 600, "pixel_ratio": 1.0},
            "language": "en-US",
            "timezone_offset_minutes": 0,
            "hardware_concurrency": 128,
            "device_memory_gb": 0.5,
            "webgl_vendor": "",
            "webgl_renderer": "",
            "canvas_hash": "",
            "audio_hash": "",
            "is_touch_capable": False,
            "has_webdriver": True,
        }
        for i in range(3):
            client.post(
                "/v1/device/assess",
                json={
                    "device": bot_dev,
                    "card_id": f"card_bot_{i}",
                    "timestamp": 1200.0 + i,
                    "record": True,
                },
            )
        assess_bot = client.post(
            "/v1/device/assess",
            json={
                "device": bot_dev,
                "card_id": "card_bot_trigger",
                "timestamp": 1205.0,
                "record": True,
            },
        )
        assert assess_bot.status_code == 200
        bot_data = assess_bot.json()
        assert bot_data["is_emulator"] is True
        assert bot_data["is_card_cycling"] is True
        assert bot_data["severity"] == "CRITICAL"

        # 7. Check Prometheus metrics
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_device_anomalies_total" in metrics_text
        assert "fraud_device_evaluations_total" in metrics_text
        assert "fraud_device_tracked_devices_total" in metrics_text

        # 8. Check audit log event emitted for CRITICAL anomaly
        sink.close()
        assert audit_file.exists()
        lines = [
            json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line
        ]
        device_events = [
            ev for ev in lines if ev.get("event_type") == "fraud.device.anomaly_detected"
        ]
        assert len(device_events) >= 1
        assert device_events[-1]["payload"]["device_id"] == "dev_botnet_999"
        assert device_events[-1]["payload"]["is_emulator"] is True
        assert device_events[-1]["payload"]["is_card_cycling"] is True

        # 9. Test /v1/score integration with device metadata
        sample_row = model.feature_names
        sample_dict = dict.fromkeys(sample_row, 0.1)
        pred_resp = client.post(
            "/v1/score",
            json={
                "transaction": sample_dict,
                "entities": {"device_id": "dev_predict_test", "card_id": "card_pred_1"},
            },
        )
        assert pred_resp.status_code == 200
        stats_pred = client.get("/v1/device/stats").json()
        assert stats_pred["tracked_devices"] >= 3

        # 10. Test reset endpoint
        reset_resp = client.post("/v1/device/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["status"] == "ok"
        stats_after_reset = client.get("/v1/device/stats").json()
        assert stats_after_reset["tracked_devices"] == 0


def test_device_api_disabled_and_environment_defaults(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context

    monkeypatch.setenv("FRAUD_DEVICE_WINDOW_SECONDS", "7200.0")
    monkeypatch.setenv("FRAUD_DEVICE_CARD_CYCLING_THRESHOLD", "5")
    monkeypatch.setenv("FRAUD_DEVICE_CYCLING_THRESHOLD", "4")
    monkeypatch.setenv("FRAUD_DEVICE_MAX_DEVICES", "1000")

    app = create_app(model=model)
    with TestClient(app) as client:
        tracker = getattr(app.state, "device_tracker", None)
        assert tracker is not None
        assert tracker.config.window_seconds == 7200.0
        assert tracker.config.card_cycling_threshold == 5
        assert tracker.config.device_cycling_threshold == 4
        assert tracker.config.max_devices == 1000

        # When device_tracker is disabled
        app.state.device_tracker = None
        stats_resp = client.get("/v1/device/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["enabled"] is False

        prof_resp = client.get("/v1/device/profile/foo")
        assert prof_resp.status_code == 404
        assert "not enabled" in prof_resp.json()["detail"]

        assess_resp = client.post(
            "/v1/device/assess",
            json={
                "device": {
                    "device_id": "foo",
                    "user_agent": "test",
                    "os_platform": "Linux",
                    "browser_family": "Chrome",
                },
            },
        )
        assert assess_resp.status_code == 404
        assert "not enabled" in assess_resp.json()["detail"]


def test_device_api_metrics_and_reset_branches(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    _, model, _ = api_context
    app = create_app(model=model)
    with TestClient(app) as client:
        # Populate a device event
        client.post(
            "/v1/device/assess",
            json={
                "device": {
                    "device_id": "metrics_dev",
                    "user_agent": "Mozilla/5.0",
                },
                "card_id": "c_metrics",
            },
        )
        # 1. /metrics with device_tracker active
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "fraud_device_evaluations_total" in metrics_resp.text

        # 2. Reset when disabled
        app.state.device_tracker = None
        reset_resp = client.post("/v1/device/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["status"] == "ok"


def test_merchant_api_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    tmp_path: Path,
) -> None:
    _, model, _ = api_context
    audit_file = tmp_path / "merchant_api_audit.jsonl"
    sink = JsonlAuditSink(audit_file)
    app = create_app(model=model, audit_sink=sink)

    with TestClient(app) as client:
        # 1. Initial stats check
        stats_resp = client.get("/v1/merchant/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["enabled"] is True
        assert stats["tracked_merchants"] == 0

        # 2. Query unknown profile returns 404
        prof_404 = client.get("/v1/merchant/profile/m_unknown_999")
        assert prof_404.status_code == 404
        assert "no recorded profile" in prof_404.json()["detail"]

        # 3. Whitespace-only merchant_id raises MerchantRiskError -> 422
        bad_assess = client.post(
            "/v1/merchant/assess",
            json={"merchant_id": "   ", "mcc": "5411", "amount": 10.0},
        )
        assert bad_assess.status_code == 422

        # 4. Read-only assessment (record=False)
        ro_resp = client.post(
            "/v1/merchant/assess",
            json={
                "merchant_id": "m_readonly",
                "mcc": "5411",
                "amount": 25.0,
                "timestamp": 900.0,
                "record": False,
            },
        )
        assert ro_resp.status_code == 200
        assert client.get("/v1/merchant/profile/m_readonly").status_code == 404

        # 5. Record baseline and chargeback/bust-out events on m_collusion
        pan_card = "4532015112830366"
        for i in range(5):
            client.post(
                "/v1/merchant/assess",
                json={
                    "merchant_id": "m_collusion",
                    "mcc": "7995",
                    "amount": 20.0 + i,
                    "timestamp": 1000.0 + i * 10,
                    "card_id": f"card_{i}",
                    "is_fraud": True,
                    "is_chargeback": True,
                    "record": True,
                },
            )
        assess_crit = client.post(
            "/v1/merchant/assess",
            json={
                "merchant_id": "m_collusion",
                "mcc": "7995",
                "amount": 600.0,
                "timestamp": 1100.0,
                "card_id": pan_card,
                "is_fraud": True,
                "is_chargeback": True,
                "record": True,
            },
        )
        assert assess_crit.status_code == 200
        crit_data = assess_crit.json()
        assert crit_data["is_high_chargeback"] is True
        assert crit_data["is_bust_out_surge"] is True
        assert crit_data["severity"] == "CRITICAL"

        # 6. Profile check
        prof_resp = client.get("/v1/merchant/profile/m_collusion")
        assert prof_resp.status_code == 200
        prof_data = prof_resp.json()
        assert prof_data["merchant_id"] == "m_collusion"
        assert prof_data["transaction_count"] == 6
        assert prof_data["chargeback_count"] == 6

        # 7. Card testing anomaly on m_micro
        for idx in range(5):
            client.post(
                "/v1/merchant/assess",
                json={
                    "merchant_id": "m_micro",
                    "mcc": "5817",
                    "amount": 1.0,
                    "timestamp": 2000.0 + idx,
                    "card_id": f"c_micro_{idx}",
                    "record": True,
                },
            )

        # 8. Check Prometheus metrics
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "fraud_merchant_anomalies_total" in metrics_text
        assert "fraud_merchant_evaluations_total" in metrics_text
        assert "fraud_merchant_tracked_merchants_total" in metrics_text

        # 9. Check audit log event emitted with PAN masked
        sink.close()
        assert audit_file.exists()
        lines = [
            json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line
        ]
        merch_events = [
            ev for ev in lines if ev.get("event_type") == "fraud.merchant.anomaly_detected"
        ]
        assert len(merch_events) >= 1
        assert merch_events[-1]["payload"]["merchant_id"] in ("m_collusion", "m_micro")

        # 10. Reset endpoint
        reset_resp = client.post("/v1/merchant/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["cleared_merchants"] == 2
        assert client.get("/v1/merchant/stats").json()["tracked_merchants"] == 0


def test_merchant_api_disabled_and_environment_defaults(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, model, _ = api_context
    monkeypatch.setenv("FRAUD_MERCHANT_WINDOW_SECONDS", "3600.0")
    monkeypatch.setenv("FRAUD_MERCHANT_MAX_MERCHANTS", "500")
    monkeypatch.setenv("FRAUD_MERCHANT_CHARGEBACK_RATE_THRESHOLD", "0.025")

    app = create_app(model=model)
    with TestClient(app) as client:
        tracker = getattr(app.state, "merchant_tracker", None)
        assert tracker is not None
        assert tracker.config.window_seconds == 3600.0
        assert tracker.config.max_merchants == 500
        assert tracker.config.chargeback_rate_threshold == 0.025

        app.state.merchant_tracker = None
        assert client.get("/v1/merchant/stats").json()["enabled"] is False
        assert client.get("/v1/merchant/profile/m1").status_code == 404
        assert (
            client.post(
                "/v1/merchant/assess",
                json={"merchant_id": "m1", "mcc": "5411", "amount": 10.0},
            ).status_code
            == 404
        )
        assert client.post("/v1/merchant/reset").json()["cleared_merchants"] == 0


def test_tenant_api_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    """Validate /v1/tenants CRUD endpoints, X-Tenant-ID scoring resolution, and metrics."""
    _, model, dataset = api_context
    with TestClient(create_app(model=model)) as client:
        # 1. GET /v1/tenants: default tenant present
        res = client.get("/v1/tenants")
        assert res.status_code == 200
        data = res.json()
        assert data["total_count"] >= 1
        default_t = next(t for t in data["tenants"] if t["tenant_id"] == "default")
        assert default_t["tier"] == "standard"
        assert default_t["is_active"] is True

        # 2. POST /v1/tenants: register custom tenant
        reg_payload = {
            "tenant_id": "fintech_alpha",
            "tier": "enterprise",
            "status": "active",
            "rate_limit_rpm": 2500,
            "tags": ["tier1", "emea"],
            "risk_profile": {
                "decline_threshold": 0.90,
                "challenge_threshold": 0.65,
                "review_threshold": 0.40,
                "max_amount_per_tx": 10000.0,
                "velocity_tx_limit_1h": 50,
                "chargeback_rate_limit": 0.01,
                "rule_inheritance_mode": "inherit_and_override",
                "feature_overrides": {"geo_velocity": 0.2},
                "metadata": {"region": "EU"},
            },
        }
        create_res = client.post("/v1/tenants", json=reg_payload)
        assert create_res.status_code == 200
        created_data = create_res.json()
        assert created_data["tenant_id"] == "fintech_alpha"
        assert created_data["tier"] == "enterprise"
        assert created_data["risk_profile"]["decline_threshold"] == 0.90

        # 3. GET /v1/tenants/fintech_alpha: retrieve details
        get_res = client.get("/v1/tenants/fintech_alpha")
        assert get_res.status_code == 200
        assert get_res.json()["tenant_id"] == "fintech_alpha"
        assert get_res.json()["risk_profile"]["max_amount_per_tx"] == 10000.0

        # 4. Score with active tenant header X-Tenant-ID
        row = dataset.features.iloc[0].to_dict()
        score_res = client.post(
            "/v1/score",
            json={"transaction": row},
            headers={"X-Tenant-ID": "fintech_alpha"},
        )
        assert score_res.status_code == 200
        assert "prediction" in score_res.json()

        # 5. Check Prometheus metrics for tenant evaluation
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "fraud_tenant_evaluations_total{" in metrics_res.text
        assert 'tenant_id="fintech_alpha"' in metrics_res.text

        # 6. POST /v1/tenants/fintech_alpha/status: suspend tenant
        status_res = client.post(
            "/v1/tenants/fintech_alpha/status",
            json={"status": "suspended"},
        )
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "suspended"
        assert status_res.json()["is_active"] is False

        # 7. Score with suspended tenant -> 403 Forbidden
        suspended_score_res = client.post(
            "/v1/score",
            json={"transaction": row},
            headers={"X-Tenant-ID": "fintech_alpha"},
        )
        assert suspended_score_res.status_code == 403
        assert "suspended" in suspended_score_res.json()["detail"]

        # 8. DELETE /v1/tenants/fintech_alpha
        del_res = client.delete("/v1/tenants/fintech_alpha")
        assert del_res.status_code == 200

        # 9. Cannot delete default tenant
        del_def_res = client.delete("/v1/tenants/default")
        assert del_def_res.status_code == 400


def test_webhook_api_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    """Validate /v1/webhooks CRUD, test pings, DLQ endpoints, and telemetry."""
    from fraud_detection.events import (
        EventBus,
        WebhookDispatcher,
    )

    _, model, dataset = api_context
    dispatched_calls: list[tuple[str, bytes, dict[str, str]]] = []

    def mock_transport(
        url: str,
        payload_bytes: bytes,
        headers: dict[str, str],
        _timeout: float,
    ) -> tuple[int, bytes]:
        dispatched_calls.append((url, payload_bytes, headers))
        if "failing" in url:
            return (500, b'{"error": "internal"}')
        return (200, b'{"status": "ok"}')

    dispatcher = WebhookDispatcher(transport=mock_transport)
    custom_bus = EventBus(dispatcher=dispatcher)

    with TestClient(create_app(model=model, event_bus=custom_bus)) as client:
        # 1. GET /v1/webhooks: initially empty
        res = client.get("/v1/webhooks")
        assert res.status_code == 200
        assert res.json()["total_count"] == 0

        # 2. POST /v1/webhooks: register subscription
        sub_payload = {
            "tenant_id": "fintech_alpha",
            "target_url": "https://api.example.com/webhook",
            "subscribed_events": ["fraud.transaction.scored", "fraud.decision.denied"],
            "is_active": True,
            "max_retries": 1,
            "timeout_seconds": 2.0,
        }
        create_res = client.post("/v1/webhooks", json=sub_payload)
        assert create_res.status_code == 200
        created_data = create_res.json()
        sub_id = created_data["subscription_id"]
        assert sub_id.startswith("sub_")
        assert created_data["tenant_id"] == "fintech_alpha"
        assert created_data["target_url"] == "https://api.example.com/webhook"
        assert created_data["secret_token"] is not None
        assert len(created_data["secret_token"]) >= 16

        # 3. GET /v1/webhooks/{sub_id}: retrieve details (secret_token redacted)
        get_res = client.get(f"/v1/webhooks/{sub_id}")
        assert get_res.status_code == 200
        assert get_res.json()["subscription_id"] == sub_id
        assert get_res.json()["secret_token"] is None

        # 4. GET /v1/webhooks with tenant filter
        filter_res = client.get("/v1/webhooks?tenant_id=fintech_alpha")
        assert filter_res.status_code == 200
        assert filter_res.json()["total_count"] == 1

        filter_other = client.get("/v1/webhooks?tenant_id=other_tenant")
        assert filter_other.status_code == 200
        assert filter_other.json()["total_count"] == 0

        # 5. POST /v1/webhooks/{sub_id}/test: trigger test delivery
        test_res = client.post(f"/v1/webhooks/{sub_id}/test")
        assert test_res.status_code == 200
        assert test_res.json()["status"] == "delivered"
        assert test_res.json()["status_code"] == 200
        assert len(dispatched_calls) == 1

        # 6. Check DLQ when subscription fails
        fail_sub_payload = {
            "tenant_id": "fintech_alpha",
            "target_url": "https://failing.example.com/webhook",
            "max_retries": 0,
        }
        fail_sub_res = client.post("/v1/webhooks", json=fail_sub_payload)
        fail_sub_id = fail_sub_res.json()["subscription_id"]

        fail_test_res = client.post(f"/v1/webhooks/{fail_sub_id}/test")
        assert fail_test_res.status_code == 200
        assert fail_test_res.json()["status"] == "dead_letter"

        # 7. GET /v1/webhooks/dlq: verify DLQ record exists
        dlq_res = client.get("/v1/webhooks/dlq?tenant_id=fintech_alpha")
        assert dlq_res.status_code == 200
        dlq_records = dlq_res.json()["records"]
        assert len(dlq_records) >= 1
        assert dlq_records[0]["subscription_id"] == fail_sub_id

        # 8. POST /v1/webhooks/dlq/replay
        replay_res = client.post("/v1/webhooks/dlq/replay?tenant_id=fintech_alpha")
        assert replay_res.status_code == 200
        assert replay_res.json()["replayed_count"] >= 1

        # 9. Score a transaction: verify domain event published and metrics incremented
        row = dataset.features.iloc[0].to_dict()
        score_res = client.post(
            "/v1/score",
            json={"transaction": row},
            headers={"X-Tenant-ID": "fintech_alpha"},
        )
        assert score_res.status_code == 200

        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "fraud_event_bus_published_total{" in metrics_res.text
        assert "fraud_webhook_dispatches_total{" in metrics_res.text

        # 10. DELETE /v1/webhooks/{sub_id}
        del_res = client.delete(f"/v1/webhooks/{sub_id}")
        assert del_res.status_code == 200
        assert client.get(f"/v1/webhooks/{sub_id}").status_code == 404
        assert client.delete(f"/v1/webhooks/{sub_id}").status_code == 404
        assert client.post(f"/v1/webhooks/{sub_id}/test").status_code == 404

        # 11. Invalid webhook registration -> 400
        bad_res = client.post(
            "/v1/webhooks",
            json={"tenant_id": "bad#tenant", "target_url": "ftp://bad-url"},
        )
        assert bad_res.status_code == 400


def test_challenge_api_endpoints_and_telemetry(
    api_context: tuple[TestClient, FraudModel, ValidatedDataset],
) -> None:
    """Validate /v1/challenges CRUD, verification, cooldown, and telemetry."""
    from fraud_detection.challenge import (
        ChallengeManager,
        ChallengePolicy,
        InMemoryNotificationAdapter,
    )

    _, model, _ = api_context
    adapter = InMemoryNotificationAdapter()
    policy = ChallengePolicy(resend_cooldown_seconds=30)
    manager = ChallengeManager(policy=policy, adapter=adapter)

    with TestClient(create_app(model=model, challenge_manager=manager)) as client:
        # 1. GET /v1/challenges: initially empty
        res = client.get("/v1/challenges")
        assert res.status_code == 200
        assert res.json()["total_count"] == 0

        # 2. POST /v1/challenges: create challenge session
        req_payload = {
            "transaction_id": "tx_api_001",
            "user_id": "usr_api_42",
            "tenant_id": "fintech_alpha",
            "destination": "+14155552671",
            "method": "sms_otp",
            "metadata": {"risk_level": "high"},
        }
        create_res = client.post("/v1/challenges", json=req_payload)
        assert create_res.status_code == 201
        created = create_res.json()
        ch_id = created["challenge_id"]
        assert ch_id.startswith("ch_")
        assert created["status"] == "pending"
        assert created["method"] == "sms_otp"
        assert created["target_masked"] == "+1 ***-***-2671"
        assert len(adapter.dispatches) == 1
        raw_otp = adapter.dispatches[0]["raw_token"]

        # 3. GET /v1/challenges/{ch_id}: inspect session
        get_res = client.get(f"/v1/challenges/{ch_id}")
        assert get_res.status_code == 200
        assert get_res.json()["challenge_id"] == ch_id
        assert get_res.json()["attempts_count"] == 0

        # 4. POST /v1/challenges/{ch_id}/verify with invalid code -> 400
        verify_bad = client.post(
            f"/v1/challenges/{ch_id}/verify",
            json={"token": "000000"},
        )
        assert verify_bad.status_code == 400
        assert "Invalid token" in verify_bad.json()["detail"]

        # 5. POST /v1/challenges/{ch_id}/resend immediately -> 429
        resend_bad = client.post(
            f"/v1/challenges/{ch_id}/resend",
            json={},
        )
        assert resend_bad.status_code == 429
        assert "Resend cooldown active" in resend_bad.json()["detail"]

        # 6. POST /v1/challenges/{ch_id}/verify with valid code -> 200
        verify_good = client.post(
            f"/v1/challenges/{ch_id}/verify",
            json={"token": raw_otp},
        )
        assert verify_good.status_code == 200
        assert verify_good.json()["status"] == "verified"
        assert verify_good.json()["verified_at"] is not None

        # 7. Check Prometheus metrics
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "fraud_challenges_issued_total{" in metrics_res.text
        assert "fraud_challenges_verified_total{" in metrics_res.text

        # 8. GET /v1/challenges: list sessions
        list_res = client.get("/v1/challenges?tenant_id=fintech_alpha")
        assert list_res.status_code == 200
        assert list_res.json()["total_count"] == 1

        # 9. DELETE /v1/challenges/{ch_id}: cancel
        del_res = client.delete(f"/v1/challenges/{ch_id}")
        assert del_res.status_code == 200

        # 10. Nonexistent challenge -> 404
        assert client.get("/v1/challenges/ch_nonexistent").status_code == 404
        assert (
            client.post(
                "/v1/challenges/ch_nonexistent/verify", json={"token": "123456"}
            ).status_code
            == 404
        )
        assert client.post("/v1/challenges/ch_nonexistent/resend", json={}).status_code == 404
        assert client.delete("/v1/challenges/ch_nonexistent").status_code == 404


def test_challenge_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Test challenge API error branches, uninitialized manager, lockout, and expiration."""
    from datetime import UTC, datetime, timedelta

    from fraud_detection.challenge import (
        ChallengeManager,
        ChallengePolicy,
        InMemoryNotificationAdapter,
    )

    _, model, _ = api_context

    # 1. Uninitialized manager -> 500 on mutative / query routes, empty on list
    uninit_app = create_app(model=model)
    with TestClient(uninit_app) as uninit_client:
        uninit_client.app.state.challenge_manager = None
        assert uninit_client.get("/v1/challenges").json() == {"total_count": 0, "challenges": []}
        r_create = uninit_client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx1",
                "user_id": "u1",
                "tenant_id": "t1",
                "destination": "+14155551234",
                "method": "sms_otp",
            },
        )
        assert r_create.status_code == 500
        assert "ChallengeManager not initialized" in r_create.json()["detail"]
        assert uninit_client.get("/v1/challenges/ch_123").status_code == 500
        assert (
            uninit_client.post("/v1/challenges/ch_123/verify", json={"token": "123456"}).status_code
            == 500
        )
        assert uninit_client.post("/v1/challenges/ch_123/resend", json={}).status_code == 500
        assert uninit_client.delete("/v1/challenges/ch_123").status_code == 500

    # 2. Initialized manager with edge cases
    adapter = InMemoryNotificationAdapter()
    policy = ChallengePolicy(
        max_attempts=2, lockout_duration_seconds=300, resend_cooldown_seconds=10
    )
    manager = ChallengeManager(policy=policy, adapter=adapter)

    with TestClient(create_app(model=model, challenge_manager=manager)) as client:
        # 2a. Unsupported challenge method -> 400
        r_invalid_method = client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx1",
                "user_id": "u1",
                "tenant_id": "t1",
                "destination": "+14155551234",
                "method": "smoke_signal",
            },
        )
        assert r_invalid_method.status_code == 400
        assert "Unsupported challenge method" in r_invalid_method.json()["detail"]

        # 2b. ValueError (e.g. empty user_id) -> 400
        r_val_err = client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx1",
                "user_id": "",
                "tenant_id": "t1",
                "destination": "+14155551234",
                "method": "sms_otp",
            },
        )
        assert r_val_err.status_code == 400

        # 2c. Locked out user -> 429
        manager.store.set_user_lockout(
            "t1", "usr_locked", datetime.now(UTC) + timedelta(minutes=15)
        )
        r_locked = client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx1",
                "user_id": "usr_locked",
                "tenant_id": "t1",
                "destination": "+14155551234",
                "method": "sms_otp",
            },
        )
        assert r_locked.status_code == 429
        assert "locked out" in r_locked.json()["detail"]

        # 2d. Create normal session to test verify expiration & lockout
        r_ok = client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx_exp",
                "user_id": "usr_exp",
                "tenant_id": "t1",
                "destination": "user@example.com",
                "method": "email_otp",
            },
        )
        assert r_ok.status_code == 201
        ch_id = r_ok.json()["challenge_id"]

        # Simulate expiration
        sess = manager.get_session(ch_id)
        assert sess is not None
        sess.expires_at = datetime.now(UTC) - timedelta(seconds=60)
        manager.store.put(sess)

        r_exp_verify = client.post(f"/v1/challenges/{ch_id}/verify", json={"token": "123456"})
        assert r_exp_verify.status_code == 410

        # 2e. Create session and exceed max attempts -> 429 lockout
        r_attempts = client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx_att",
                "user_id": "usr_att",
                "tenant_id": "t1",
                "destination": "att@example.com",
                "method": "email_otp",
            },
        )
        ch_att_id = r_attempts.json()["challenge_id"]
        # Attempt 1 -> 400
        assert (
            client.post(f"/v1/challenges/{ch_att_id}/verify", json={"token": "000000"}).status_code
            == 400
        )
        # Attempt 2 -> 429 (max attempts exceeded / lockout)
        r_lock_verify = client.post(f"/v1/challenges/{ch_att_id}/verify", json={"token": "000000"})
        assert r_lock_verify.status_code == 429

        # 2f. Challenge already cancelled -> 400 on verify / resend
        r_canc = client.post(
            "/v1/challenges",
            json={
                "transaction_id": "tx_canc",
                "user_id": "usr_canc",
                "tenant_id": "t1",
                "destination": "+14155559999",
                "method": "sms_otp",
            },
        )
        ch_canc_id = r_canc.json()["challenge_id"]
        assert client.delete(f"/v1/challenges/{ch_canc_id}").status_code == 200

        # Verifying cancelled -> 400
        assert (
            client.post(f"/v1/challenges/{ch_canc_id}/verify", json={"token": "123456"}).status_code
            == 400
        )
        # Resending cancelled -> 400
        assert client.post(f"/v1/challenges/{ch_canc_id}/resend", json={}).status_code == 400


def test_case_api_endpoints_and_lifecycle(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/cases/* REST endpoints: creation, assignment, notes, and resolution."""
    from fraud_detection.cases import CaseManager

    _, model, _ = api_context
    case_mgr = CaseManager()

    with TestClient(create_app(model=model, case_manager=case_mgr)) as client:
        # 1. GET /v1/cases: initially empty
        res = client.get("/v1/cases")
        assert res.status_code == 200
        assert res.json()["total_count"] == 0

        # 2. POST /v1/cases: create case
        req_payload = {
            "transaction_id": "tx_api_case_001",
            "fraud_score": 0.82,
            "amount": 1400.0,
            "currency": "USD",
            "tenant_id": "fintech_gamma",
            "priority": "high",
            "sla_deadline_hours": 12.0,
        }
        create_res = client.post("/v1/cases", json=req_payload)
        assert create_res.status_code == 201
        created = create_res.json()
        case_id = created["case_id"]
        assert case_id.startswith("case_")
        assert created["status"] == "open"
        assert created["priority"] == "high"
        assert created["amount"] == 1400.0

        # 3. GET /v1/cases/{case_id}: retrieve case details
        get_res = client.get(f"/v1/cases/{case_id}")
        assert get_res.status_code == 200
        assert get_res.json()["case_id"] == case_id

        # 4. PATCH /v1/cases/{case_id}: assign analyst
        patch_res = client.patch(
            f"/v1/cases/{case_id}",
            json={"assigned_analyst": "analyst_dave", "actor": "manager"},
        )
        assert patch_res.status_code == 200
        assert patch_res.json()["assigned_analyst"] == "analyst_dave"
        assert patch_res.json()["status"] == "investigating"

        # 5. POST /v1/cases/{case_id}/notes: add analyst note
        note_res = client.post(
            f"/v1/cases/{case_id}/notes",
            json={"author": "analyst_dave", "text": "Customer confirmed device unrecognized."},
        )
        assert note_res.status_code == 201
        assert note_res.json()["author"] == "analyst_dave"

        # 6. POST /v1/cases/{case_id}/evidence: generate evidence package
        ev_payload = {
            "transaction_data": {"amount": 1400.0, "currency": "USD"},
            "device_data": {"device_id": "dev_test_99", "vpn_detected": True},
            "geo_data": {"country": "DE", "speed_kmh": 1450.0},
            "challenge_data": {"method": "sms_otp", "status": "failed"},
            "actor": "analyst_dave",
        }
        ev_res = client.post(f"/v1/cases/{case_id}/evidence", json=ev_payload)
        assert ev_res.status_code == 201
        pkg_data = ev_res.json()
        assert pkg_data["package_id"].startswith("evpkg_")
        assert len(pkg_data["sha256_fingerprint"]) == 64

        # 7. GET /v1/cases/{case_id}/evidence: list evidence packages
        list_ev_res = client.get(f"/v1/cases/{case_id}/evidence")
        assert list_ev_res.status_code == 200
        assert len(list_ev_res.json()) == 1

        # 8. POST /v1/cases/{case_id}/resolve: finalize case
        resolve_res = client.post(
            f"/v1/cases/{case_id}/resolve",
            json={
                "disposition": "confirmed_fraud",
                "actor": "analyst_dave",
                "notes": "Stolen credentials confirmed via travel & failed SMS challenge.",
            },
        )
        assert resolve_res.status_code == 200
        assert resolve_res.json()["status"] == "resolved"
        assert resolve_res.json()["disposition"] == "confirmed_fraud"

        # 9. GET /v1/cases/summary: check aggregate metrics
        sum_res = client.get("/v1/cases/summary?tenant_id=fintech_gamma")
        assert sum_res.status_code == 200
        assert sum_res.json()["total_cases"] == 1
        assert sum_res.json()["by_status"]["resolved"] == 1

        # 10. Check Prometheus metrics
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "fraud_cases_total{" in metrics_res.text
        assert "fraud_cases_resolved_total{" in metrics_res.text
        assert "fraud_evidence_packages_total{" in metrics_res.text


def test_case_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Verify error branches, 404s, 400s, and uninitialized manager for /v1/cases/*."""
    from unittest.mock import patch

    from fraud_detection.cases import CaseManager, EvidencePackagingError

    _, model, _ = api_context

    # 1. Uninitialized manager
    uninit_app = create_app(model=model)
    with TestClient(uninit_app) as uninit_client:
        uninit_client.app.state.case_manager = None
        assert uninit_client.get("/v1/cases").json() == {"total_count": 0, "cases": []}
        assert uninit_client.get("/v1/cases/summary").status_code == 500
        assert (
            uninit_client.post(
                "/v1/cases",
                json={"transaction_id": "tx1"},
            ).status_code
            == 500
        )
        assert uninit_client.get("/v1/cases/c1").status_code == 500
        assert uninit_client.patch("/v1/cases/c1", json={}).status_code == 500
        assert (
            uninit_client.post("/v1/cases/c1/notes", json={"author": "a", "text": "t"}).status_code
            == 500
        )
        assert (
            uninit_client.post(
                "/v1/cases/c1/resolve", json={"disposition": "confirmed_fraud", "actor": "a"}
            ).status_code
            == 500
        )
        assert uninit_client.post("/v1/cases/c1/evidence", json={}).status_code == 500
        assert uninit_client.get("/v1/cases/c1/evidence").status_code == 500

    # 2. Initialized manager with invalid inputs & 404s
    case_mgr = CaseManager()
    with TestClient(create_app(model=model, case_manager=case_mgr)) as client:
        # 404 on missing case
        assert client.get("/v1/cases/case_nonexistent").status_code == 404
        assert (
            client.patch("/v1/cases/case_nonexistent", json={"status": "closed"}).status_code == 404
        )
        assert (
            client.post(
                "/v1/cases/case_nonexistent/notes", json={"author": "a", "text": "t"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/cases/case_nonexistent/resolve",
                json={"disposition": "confirmed_fraud", "actor": "a"},
            ).status_code
            == 404
        )
        assert client.post("/v1/cases/case_nonexistent/evidence", json={}).status_code == 404
        assert client.get("/v1/cases/case_nonexistent/evidence").status_code == 404

        # 400 on invalid priority in create
        res_bad_prio = client.post(
            "/v1/cases", json={"transaction_id": "tx1", "priority": "ultra_extreme"}
        )
        assert res_bad_prio.status_code == 400

        # 400 on validation error in create (e.g. negative amount)
        res_bad_amt = client.post("/v1/cases", json={"transaction_id": "tx1", "amount": -50.0})
        assert res_bad_amt.status_code == 400

        # 400 on invalid status or priority query filters
        assert client.get("/v1/cases?status=invalid_st").status_code == 400
        assert client.get("/v1/cases?priority=invalid_prio").status_code == 400

        # Create valid case for patch and note error tests
        c_res = client.post("/v1/cases", json={"transaction_id": "tx_err_test"})
        c_id = c_res.json()["case_id"]

        # 400 on invalid status in patch
        assert (
            client.patch(f"/v1/cases/{c_id}", json={"status": "invalid_status"}).status_code == 400
        )
        # 400 on invalid priority in patch
        assert (
            client.patch(f"/v1/cases/{c_id}", json={"priority": "invalid_prio"}).status_code == 400
        )
        # 400 on illegal transition (OPEN directly to RESOLVED)
        assert client.patch(f"/v1/cases/{c_id}", json={"status": "resolved"}).status_code == 400
        # 400 on empty analyst assignment
        assert client.patch(f"/v1/cases/{c_id}", json={"assigned_analyst": "  "}).status_code == 400

        # 400 on empty note text
        assert (
            client.post(f"/v1/cases/{c_id}/notes", json={"author": "a", "text": "  "}).status_code
            == 400
        )

        # 400 on invalid disposition in resolve
        assert (
            client.post(
                f"/v1/cases/{c_id}/resolve", json={"disposition": "invalid_disp", "actor": "a"}
            ).status_code
            == 400
        )
        # 400 on UNRESOLVED disposition in resolve
        assert (
            client.post(
                f"/v1/cases/{c_id}/resolve", json={"disposition": "unresolved", "actor": "a"}
            ).status_code
            == 400
        )

        # Successful patch priority
        res_patch_prio = client.patch(
            f"/v1/cases/{c_id}",
            json={"priority": "critical", "actor": "lead_analyst", "reason": "VIP escalation"},
        )
        assert res_patch_prio.status_code == 200
        assert res_patch_prio.json()["priority"] == "critical"

        # EvidencePackagingError -> 400
        with patch.object(
            CaseManager,
            "generate_evidence_package",
            side_effect=EvidencePackagingError("Forced packaging failure"),
        ):
            res_ev_fail = client.post(
                f"/v1/cases/{c_id}/evidence",
                json={"transaction_data": {"amount": 100.0}},
            )
            assert res_ev_fail.status_code == 400
            assert "Forced packaging failure" in res_ev_fail.json()["detail"]


def test_chargeback_api_endpoints_and_lifecycle(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/chargebacks/* REST endpoints: ingest, webhook, represent, resolve."""
    from fraud_detection.chargeback import ChargebackManager

    _, model, _ = api_context
    mgr = ChargebackManager()

    with TestClient(create_app(model=model, chargeback_manager=mgr)) as client:
        # 1. GET /v1/chargebacks/summary: initially empty
        res = client.get("/v1/chargebacks/summary")
        assert res.status_code == 200
        summary = res.json()
        assert summary["total_disputes"] == 0
        assert summary["total_disputed_amount"] == 0.0

        # 2. GET /v1/chargebacks: initially empty
        res_list = client.get("/v1/chargebacks")
        assert res_list.status_code == 200
        assert res_list.json()["total_count"] == 0

        # 3. POST /v1/chargebacks: ingest card scheme chargeback
        ingest_payload = {
            "transaction_id": "tx_cb_api_001",
            "scheme": "visa",
            "reason_code": "10.4",
            "disputed_amount": 350.0,
            "currency": "USD",
            "tenant_id": "tenant_api_beta",
            "scheme_dispute_id": "vrol_disp_991",
            "transaction_context": {"eci": "05", "is_3ds_authenticated": True},
            "evidence_package": {"package_id": "pkg_api_01", "evidence_fingerprint": "a" * 64},
        }
        create_res = client.post("/v1/chargebacks", json=ingest_payload)
        assert create_res.status_code == 201
        created = create_res.json()
        dispute_id = created["dispute_id"]
        assert dispute_id.startswith("dsp_")
        assert created["scheme"] == "visa"
        assert created["category"] == "fraud_card_not_present"
        assert created["stage"] == "first_chargeback"
        assert created["winnability_score"] >= 0.70
        assert created["liability_shift_proven"] is True

        # 4. GET /v1/chargebacks/{dispute_id}: retrieve dispute details
        get_res = client.get(f"/v1/chargebacks/{dispute_id}")
        assert get_res.status_code == 200
        assert get_res.json()["dispute_id"] == dispute_id

        # 5. POST /v1/chargebacks/webhook: gateway webhook notification
        webhook_payload = {
            "event_type": "chargeback.created",
            "scheme": "mastercard",
            "scheme_dispute_id": "mcom_disp_772",
            "transaction_id": "tx_cb_api_002",
            "reason_code": "4853",
            "amount": 125.0,
            "currency": "USD",
            "tenant_id": "tenant_api_beta",
            "metadata": {"source": "webhook"},
        }
        webhook_res = client.post("/v1/chargebacks/webhook", json=webhook_payload)
        assert webhook_res.status_code == 201
        webhook_data = webhook_res.json()
        assert webhook_data["scheme"] == "mastercard"
        assert webhook_data["category"] == "consumer_dispute"
        dispute_id_mc = webhook_data["dispute_id"]

        # 6. Filter queries on GET /v1/chargebacks
        list_visa = client.get("/v1/chargebacks?scheme=visa")
        assert list_visa.status_code == 200
        assert list_visa.json()["total_count"] == 1

        list_cat = client.get("/v1/chargebacks?category=consumer_dispute")
        assert list_cat.status_code == 200
        assert list_cat.json()["total_count"] == 1

        # 7. POST /v1/chargebacks/{dispute_id}/represent: submit representment
        rep_payload = {
            "package_id": "pkg_rep_100",
            "evidence_fingerprint": "f" * 64,
            "notes": "3DS Liability shift evidence submitted",
            "actor": "senior_analyst",
        }
        rep_res = client.post(f"/v1/chargebacks/{dispute_id}/represent", json=rep_payload)
        assert rep_res.status_code == 200
        represented = rep_res.json()
        assert represented["stage"] == "represented"
        assert represented["representment_package_id"] == "pkg_rep_100"

        # 8. POST /v1/chargebacks/{dispute_id}/resolve: finalize dispute
        resolve_payload = {
            "outcome": "resolved_won",
            "actor": "scheme_gateway",
            "notes": "Arbitration concluded in merchant favor",
        }
        res_res = client.post(f"/v1/chargebacks/{dispute_id}/resolve", json=resolve_payload)
        assert res_res.status_code == 200
        resolved = res_res.json()
        assert resolved["stage"] == "resolved_won"
        assert resolved["is_terminal"] is True

        # Represent then resolve the second dispute as resolved_lost
        client.post(f"/v1/chargebacks/{dispute_id_mc}/represent", json={"notes": "Defended"})
        resolve_lost_payload = {
            "outcome": "resolved_lost",
            "actor": "scheme_gateway",
            "notes": "Issuer upheld dispute after representment",
        }
        res_lost = client.post(
            f"/v1/chargebacks/{dispute_id_mc}/resolve", json=resolve_lost_payload
        )
        assert res_lost.status_code == 200
        assert res_lost.json()["stage"] == "resolved_lost"

        # 9. GET /v1/chargebacks/summary: verify aggregate counts
        sum_after = client.get("/v1/chargebacks/summary?tenant_id=tenant_api_beta")
        assert sum_after.status_code == 200
        sum_data = sum_after.json()
        assert sum_data["total_disputes"] == 2
        assert sum_data["total_disputed_amount"] == 475.0
        assert sum_data["by_stage"]["resolved_won"] == 1
        assert sum_data["by_stage"]["resolved_lost"] == 1

        # 10. Check Prometheus metrics
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        metrics_text = metrics_res.text
        assert "fraud_chargebacks_received_total" in metrics_text
        assert "fraud_chargebacks_represented_total" in metrics_text
        assert "fraud_chargebacks_won_total" in metrics_text
        assert "fraud_chargebacks_lost_total" in metrics_text
        assert "fraud_chargeback_financial_exposure_amount" in metrics_text


def test_chargeback_api_error_branches_and_edge_cases(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Verify error branches, 404s, 400s, and uninitialized manager for /v1/chargebacks/*."""
    from unittest.mock import patch

    from fraud_detection.chargeback import CardScheme, ChargebackManager, DisputeValidationError

    _, model, _ = api_context

    # 1. Uninitialized manager returns 500 (or empty list)
    with TestClient(create_app(model=model, chargeback_manager=None)) as uninit_client:
        cast(Any, uninit_client.app).state.chargeback_manager = None
        assert uninit_client.get("/v1/chargebacks").json() == {"total_count": 0, "disputes": []}
        assert uninit_client.get("/v1/chargebacks/summary").status_code == 500
        assert (
            uninit_client.post(
                "/v1/chargebacks",
                json={
                    "transaction_id": "tx1",
                    "scheme": "visa",
                    "reason_code": "10.4",
                    "disputed_amount": 50.0,
                },
            ).status_code
            == 500
        )
        assert (
            uninit_client.post(
                "/v1/chargebacks/webhook",
                json={
                    "scheme": "visa",
                    "scheme_dispute_id": "d1",
                    "transaction_id": "tx1",
                    "reason_code": "10.4",
                    "amount": 50.0,
                },
            ).status_code
            == 500
        )
        assert uninit_client.get("/v1/chargebacks/disp_none").status_code == 500
        assert (
            uninit_client.post(
                "/v1/chargebacks/disp_none/represent",
                json={},
            ).status_code
            == 500
        )
        assert (
            uninit_client.post(
                "/v1/chargebacks/disp_none/resolve",
                json={"outcome": "resolved_won"},
            ).status_code
            == 500
        )

    mgr = ChargebackManager()
    with TestClient(create_app(model=model, chargeback_manager=mgr)) as client:
        # 2. 404 for nonexistent dispute
        assert client.get("/v1/chargebacks/disp_nonexistent").status_code == 404
        assert client.post("/v1/chargebacks/disp_nonexistent/represent", json={}).status_code == 404
        assert (
            client.post(
                "/v1/chargebacks/disp_nonexistent/resolve",
                json={"outcome": "resolved_won"},
            ).status_code
            == 404
        )

        # 3. 400 for invalid query parameters
        assert client.get("/v1/chargebacks?scheme=invalid_scheme").status_code == 400
        assert client.get("/v1/chargebacks?stage=invalid_stage").status_code == 400
        assert client.get("/v1/chargebacks?category=invalid_cat").status_code == 400

        # 4. 400 for invalid payload parameters in ingest
        res_bad_scheme = client.post(
            "/v1/chargebacks",
            json={
                "transaction_id": "tx_bad",
                "scheme": "unsupported_scheme",
                "reason_code": "10.4",
                "disputed_amount": 100.0,
            },
        )
        assert res_bad_scheme.status_code == 400

        res_bad_amt = client.post(
            "/v1/chargebacks",
            json={
                "transaction_id": "tx_bad",
                "scheme": "visa",
                "reason_code": "10.4",
                "disputed_amount": -100.0,
            },
        )
        assert res_bad_amt.status_code == 400

        # 5. 400 for invalid scheme in webhook
        res_bad_wh = client.post(
            "/v1/chargebacks/webhook",
            json={
                "scheme": "unknown_network",
                "scheme_dispute_id": "d1",
                "transaction_id": "tx1",
                "reason_code": "10.4",
                "amount": 50.0,
            },
        )
        assert res_bad_wh.status_code == 400

        # 6. Ingest valid dispute and test illegal transitions
        ingest_res = client.post(
            "/v1/chargebacks",
            json={
                "transaction_id": "tx_err_test",
                "scheme": "discover",
                "reason_code": "4837",
                "disputed_amount": 75.0,
            },
        )
        assert ingest_res.status_code == 201
        d_id = ingest_res.json()["dispute_id"]

        # Invalid outcome in resolve
        res_bad_out = client.post(
            f"/v1/chargebacks/{d_id}/resolve",
            json={"outcome": "invalid_outcome"},
        )
        assert res_bad_out.status_code == 400

        # Resolve to terminal accepted_liability
        res_term = client.post(
            f"/v1/chargebacks/{d_id}/resolve",
            json={"outcome": "accepted_liability"},
        )
        assert res_term.status_code == 200
        assert res_term.json()["stage"] == "accepted_liability"

        # Cannot represent a terminal dispute
        res_term_rep = client.post(f"/v1/chargebacks/{d_id}/represent", json={})
        assert res_term_rep.status_code == 400

        # 7. Mock DisputeValidationError in webhook
        with patch.object(
            mgr,
            "ingest_chargeback",
            side_effect=DisputeValidationError("Forced validation error"),
        ):
            res_wh_err = client.post(
                "/v1/chargebacks/webhook",
                json={
                    "scheme": "visa",
                    "scheme_dispute_id": "d_err",
                    "transaction_id": "tx_wh_err",
                    "reason_code": "10.4",
                    "amount": 50.0,
                },
            )
            assert res_wh_err.status_code == 400
            assert "Forced validation error" in res_wh_err.json()["detail"]

        # 8. Feedback label publishing error during resolve is handled gracefully
        d_res_lbl = mgr.ingest_chargeback(
            transaction_id="tx_lbl_err",
            scheme=CardScheme.VISA,
            reason_code="10.4",
            disputed_amount=80.0,
        )
        mgr.represent_dispute(d_res_lbl.dispute_id)
        with patch.object(
            mgr,
            "publish_feedback_label",
            side_effect=RuntimeError("Label store write failed"),
        ):
            res_resolve_lbl_err = client.post(
                f"/v1/chargebacks/{d_res_lbl.dispute_id}/resolve",
                json={"outcome": "resolved_won"},
            )
            assert res_resolve_lbl_err.status_code == 200
            assert res_resolve_lbl_err.json()["stage"] == "resolved_won"

        # 9. Illegal resolution transition (resolving already terminal dispute) returns 400
        res_already_term = client.post(
            f"/v1/chargebacks/{d_res_lbl.dispute_id}/resolve",
            json={"outcome": "resolved_lost"},
        )
        assert res_already_term.status_code == 400

        # 10. Operations when metrics counters/gauges are None on app.state
        cast(Any, client.app).state.chargebacks_received_counter = None
        cast(Any, client.app).state.chargebacks_represented_counter = None
        cast(Any, client.app).state.chargebacks_won_counter = None
        cast(Any, client.app).state.chargebacks_lost_counter = None
        cast(Any, client.app).state.chargeback_exposure_gauge = None
        cast(Any, client.app).state.label_store = None

        res_no_metric_ingest = client.post(
            "/v1/chargebacks",
            json={
                "transaction_id": "tx_no_metrics",
                "scheme": "visa",
                "reason_code": "10.4",
                "disputed_amount": 90.0,
            },
        )
        assert res_no_metric_ingest.status_code == 201
        d_no_metric_id = res_no_metric_ingest.json()["dispute_id"]

        res_no_metric_rep = client.post(
            f"/v1/chargebacks/{d_no_metric_id}/represent",
            json={"notes": "defended without metrics"},
        )
        assert res_no_metric_rep.status_code == 200

        res_no_metric_res = client.post(
            f"/v1/chargebacks/{d_no_metric_id}/resolve",
            json={"outcome": "resolved_lost"},
        )
        assert res_no_metric_res.status_code == 200


def test_ato_api_endpoints_and_lifecycle(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/ato/* REST endpoints: login, evaluate, profile, quarantine, release."""
    from fraud_detection.ato import AtoEngine

    _, model, _ = api_context
    ato_engine = AtoEngine(auto_quarantine=True)
    app = create_app(model=model, ato_engine=ato_engine)

    with TestClient(app) as client:
        # 1. Ingest normal login attempt
        login_res = client.post(
            "/v1/ato/login",
            json={
                "user_id": "usr_api_alice",
                "tenant_id": "corp_test",
                "ip_address": "198.51.100.25",
                "outcome": "success",
                "device_fingerprint": "dev_laptop_1",
                "latitude": 40.7128,
                "longitude": -74.0060,
            },
        )
        assert login_res.status_code == 200
        data1 = login_res.json()
        assert data1["assessment_id"].startswith("ato_")
        assert data1["user_id"] == "usr_api_alice"
        assert data1["recommended_action"] == "allow"
        assert not data1["quarantined"]
        assessment_id = data1["assessment_id"]

        # 2. Record sensitive mutation (password change)
        mut_res = client.post(
            "/v1/ato/accounts/usr_api_alice/mutations",
            json={
                "mutation_type": "password_change",
                "channel": "web_portal",
                "metadata": {"ip": "198.51.100.25"},
            },
        )
        assert mut_res.status_code == 200
        assert mut_res.json()["status"] == "recorded"
        assert mut_res.json()["user_id"] == "usr_api_alice"

        # 3. Inspect account profile
        prof_res = client.get("/v1/ato/accounts/usr_api_alice")
        assert prof_res.status_code == 200
        prof_data = prof_res.json()
        assert prof_data["user_id"] == "usr_api_alice"
        assert "dev_laptop_1" in prof_data["known_devices"]
        assert len(prof_data["mutations"]) == 1

        # 4. Evaluate high-risk transaction (impossible travel from Tokyo from new device)
        eval_res = client.post(
            "/v1/ato/evaluate",
            json={
                "user_id": "usr_api_alice",
                "tenant_id": "corp_test",
                "action_type": "high_value_wire",
                "ip_address": "203.0.113.88",
                "device_fingerprint": "dev_unknown_mobile",
                "latitude": 35.6762,
                "longitude": 139.6503,
                "transaction_amount": 5000.0,
            },
        )
        assert eval_res.status_code == 200
        eval_data = eval_res.json()
        assert eval_data["user_id"] == "usr_api_alice"
        assert "new_device" in eval_data["factors_triggered"]
        assert eval_data["risk_score"] > 0.40

        # 5. Administratively quarantine account
        q_res = client.post(
            "/v1/ato/accounts/usr_api_alice/quarantine",
            json={"reason": "Security operations center flag", "tenant_id": "corp_test"},
        )
        assert q_res.status_code == 200
        assert q_res.json()["status"] == "quarantined"

        # 6. Verify subsequent attempt returns BLOCK while quarantined
        blocked_res = client.post(
            "/v1/ato/login",
            json={"user_id": "usr_api_alice", "outcome": "success"},
        )
        assert blocked_res.status_code == 200
        assert blocked_res.json()["recommended_action"] == "block"
        assert blocked_res.json()["quarantined"] is True

        # 7. Release account
        rel_res = client.post(
            "/v1/ato/accounts/usr_api_alice/release",
            json={"reason": "User identity verified", "tenant_id": "corp_test"},
        )
        assert rel_res.status_code == 200
        assert rel_res.json()["status"] == "released"

        # 8. Query assessments list and inspect single assessment
        list_res = client.get("/v1/ato/assessments?user_id=usr_api_alice")
        assert list_res.status_code == 200
        assert list_res.json()["total_count"] >= 2

        single_res = client.get(f"/v1/ato/assessments/{assessment_id}")
        assert single_res.status_code == 200
        assert single_res.json()["assessment_id"] == assessment_id

        # 9. Verify Prometheus metrics
        metrics_res = client.get("/metrics")
        assert metrics_res.status_code == 200
        assert "fraud_ato_login_attempts_total" in metrics_res.text
        assert "fraud_ato_risk_assessments_total" in metrics_res.text
        assert "fraud_ato_quarantines_total" in metrics_res.text


def test_ato_api_error_branches_and_edge_cases(api_context: tuple[Path, Any, Path]) -> None:
    """Verify 400, 404, 500 error branches and metrics None handling for /v1/ato/* endpoints."""
    from fraud_detection.ato import AtoEngine

    _, model, _ = api_context
    ato_engine = AtoEngine()
    app = create_app(model=model, ato_engine=ato_engine)

    with TestClient(app) as client:
        # 1. Invalid login outcome -> 400
        res_bad_outcome = client.post(
            "/v1/ato/login",
            json={"user_id": "usr_err", "outcome": "nonexistent_outcome"},
        )
        assert res_bad_outcome.status_code == 400
        assert "Invalid login outcome" in res_bad_outcome.json()["detail"]

        # 2. Invalid mutation type -> 400
        res_bad_mut = client.post(
            "/v1/ato/accounts/usr_err/mutations",
            json={"mutation_type": "nonexistent_mutation"},
        )
        assert res_bad_mut.status_code == 400
        assert "Invalid mutation type" in res_bad_mut.json()["detail"]

        # 3. Missing assessment -> 404
        res_missing_assessment = client.get("/v1/ato/assessments/ato_does_not_exist")
        assert res_missing_assessment.status_code == 404
        assert "not found" in res_missing_assessment.json()["detail"]

        # 4. List assessments without user_id filter
        res_list_all = client.get("/v1/ato/assessments")
        assert res_list_all.status_code == 200

        # 5. When metrics counters are None on app.state
        cast(Any, client.app).state.ato_login_attempts_counter = None
        cast(Any, client.app).state.ato_evaluations_counter = None
        cast(Any, client.app).state.ato_quarantines_counter = None

        res_no_metric_login = client.post(
            "/v1/ato/login",
            json={"user_id": "usr_no_metrics", "outcome": "success"},
        )
        assert res_no_metric_login.status_code == 200

        res_no_metric_eval = client.post(
            "/v1/ato/evaluate",
            json={"user_id": "usr_no_metrics"},
        )
        assert res_no_metric_eval.status_code == 200

        res_no_metric_q = client.post(
            "/v1/ato/accounts/usr_no_metrics/quarantine",
            json={"reason": "test"},
        )
        assert res_no_metric_q.status_code == 200

        # 6. When engine is None on app.state -> 500
        cast(Any, client.app).state.ato_engine = None

        assert client.post("/v1/ato/login", json={"user_id": "u"}).status_code == 500
        assert client.post("/v1/ato/evaluate", json={"user_id": "u"}).status_code == 500
        assert client.get("/v1/ato/accounts/u").status_code == 500
        assert (
            client.post(
                "/v1/ato/accounts/u/mutations", json={"mutation_type": "password_change"}
            ).status_code
            == 500
        )
        assert client.post("/v1/ato/accounts/u/quarantine", json={"reason": "r"}).status_code == 500
        assert client.post("/v1/ato/accounts/u/release", json={"reason": "r"}).status_code == 500
        assert client.get("/v1/ato/assessments").status_code == 500
        assert client.get("/v1/ato/assessments/ato_123").status_code == 500


def test_aml_api_endpoints_and_lifecycle(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/aml/* REST endpoints for monitoring, screening, alerts, and SARs."""
    from fraud_detection.aml import AmlEngine, SarManager

    _, model, _ = api_context
    aml_engine = AmlEngine()
    sar_manager = SarManager(store=aml_engine.store)
    app = create_app(model=model, aml_engine=aml_engine, sar_manager=sar_manager)

    with TestClient(app) as client:
        # 1. Add entry to watchlist
        res_wl = client.post(
            "/v1/aml/watchlist/entries",
            json={
                "name": "Viktor Bout",
                "watchlist_type": "ofac_sdn",
                "country": "RU",
                "aliases": ["The Merchant", "Boris"],
                "notes": "Arms trafficking designation",
            },
        )
        assert res_wl.status_code == 201
        assert res_wl.json()["status"] == "created"
        assert res_wl.json()["entry"]["name"] == "Viktor Bout"

        # 2. Screen entity name against watchlist
        res_screen = client.post(
            "/v1/aml/watchlist/screen",
            json={"name": "Victor Bout", "threshold": 0.85},
        )
        assert res_screen.status_code == 200
        matches = res_screen.json()
        assert len(matches) == 1
        assert matches[0]["matched_entry"]["name"] == "Viktor Bout"
        assert matches[0]["similarity_score"] >= 0.88

        # 3. Monitor normal transaction -> PASS
        res_norm = client.post(
            "/v1/aml/transactions/monitor",
            json={
                "transaction_id": "tx-normal-1",
                "user_id": "usr-aml-1",
                "amount": 150.0,
                "direction": "outflow",
                "country": "US",
            },
        )
        assert res_norm.status_code == 200
        norm_data = res_norm.json()
        assert norm_data["recommended_action"] == "pass"
        assert norm_data["risk_level"] == "low"
        assert norm_data["alert_id"] is None

        # 4. Monitor structuring transactions (two sub-threshold bursts)
        res_str1 = client.post(
            "/v1/aml/transactions/monitor",
            json={
                "transaction_id": "tx-str-1",
                "user_id": "usr-aml-smurf",
                "amount": 9500.0,
                "direction": "outflow",
                "country": "US",
            },
        )
        assert res_str1.status_code == 200

        res_str2 = client.post(
            "/v1/aml/transactions/monitor",
            json={
                "transaction_id": "tx-str-2",
                "user_id": "usr-aml-smurf",
                "amount": 9200.0,
                "direction": "outflow",
                "country": "US",
            },
        )
        assert res_str2.status_code == 200
        str2_data = res_str2.json()
        assert "structuring_smurfing" in str2_data["triggered_typologies"]
        assert str2_data["alert_id"] is not None
        saved_alert_id = str2_data["alert_id"]

        # 5. Monitor sanctions hit -> FILE_SAR_BLOCK
        res_sanc = client.post(
            "/v1/aml/transactions/monitor",
            json={
                "transaction_id": "tx-sanc-1",
                "user_id": "usr-bad-actor",
                "amount": 50000.0,
                "counterparty_id": "Viktor Bout",
                "direction": "outflow",
                "country": "US",
            },
        )
        assert res_sanc.status_code == 200
        sanc_data = res_sanc.json()
        assert sanc_data["recommended_action"] == "file_sar_block"
        assert sanc_data["risk_level"] == "critical"
        sanc_alert_id = sanc_data["alert_id"]
        assert sanc_alert_id is not None

        # 6. Query alerts
        res_alerts = client.get("/v1/aml/alerts", params={"user_id": "usr-aml-smurf"})
        assert res_alerts.status_code == 200
        alerts_list = res_alerts.json()
        assert alerts_list["total_count"] >= 1
        assert alerts_list["alerts"][0]["alert_id"] == saved_alert_id

        # Filter by typology
        res_typ_alerts = client.get("/v1/aml/alerts", params={"typology": "structuring_smurfing"})
        assert res_typ_alerts.status_code == 200
        assert res_typ_alerts.json()["total_count"] >= 1

        # Retrieve single alert
        res_single_alert = client.get(f"/v1/aml/alerts/{saved_alert_id}")
        assert res_single_alert.status_code == 200
        assert res_single_alert.json()["alert_id"] == saved_alert_id

        # 7. Generate SAR dossier
        res_sar_gen = client.post(
            "/v1/aml/sar/generate",
            json={
                "user_id": "usr-aml-smurf",
                "alert_ids": [saved_alert_id],
                "suspect_name": "Smurf Master",
                "suspect_details": {"occupation": "Currency Courier"},
                "transactions": [
                    {"transaction_id": "tx-str-1", "user_id": "usr-aml-smurf", "amount": 9500.0},
                    {"transaction_id": "tx-str-2", "user_id": "usr-aml-smurf", "amount": 9200.0},
                ],
            },
        )
        assert res_sar_gen.status_code == 200
        sar_data = res_sar_gen.json()
        sar_id = sar_data["sar_id"]
        assert sar_data["status"] == "draft"
        assert "Smurf Master" in sar_data["narrative"]
        assert sar_data["summary_financials"]["total_suspicious_amount"] == 18700.0

        # 8. Query SAR dossiers
        res_sar_list = client.get("/v1/aml/sar", params={"user_id": "usr-aml-smurf"})
        assert res_sar_list.status_code == 200
        assert res_sar_list.json()["total_count"] == 1

        res_single_sar = client.get(f"/v1/aml/sar/{sar_id}")
        assert res_single_sar.status_code == 200
        assert res_single_sar.json()["sar_id"] == sar_id

        # 9. Export FinCEN XML
        res_xml = client.get(f"/v1/aml/sar/{sar_id}/xml")
        assert res_xml.status_code == 200
        assert res_xml.headers["content-type"].startswith("application/xml")
        assert "<FinCEN_BSA_SAR" in res_xml.text
        assert f"<SAR_ID>{sar_id}</SAR_ID>" in res_xml.text

        # 10. SAR status transition: DRAFT -> PENDING_REVIEW -> APPROVED -> FILED
        res_review = client.post(
            f"/v1/aml/sar/{sar_id}/status",
            json={"new_status": "pending_review", "notes": "Audited by BSA analyst"},
        )
        assert res_review.status_code == 200
        assert res_review.json()["status"] == "pending_review"

        res_appr = client.post(
            f"/v1/aml/sar/{sar_id}/status",
            json={"new_status": "approved", "notes": "Signed off by MLRO"},
        )
        assert res_appr.status_code == 200
        assert res_appr.json()["status"] == "approved"

        res_filed = client.post(
            f"/v1/aml/sar/{sar_id}/status",
            json={"new_status": "filed", "notes": "FinCEN e-file ack #99231"},
        )
        assert res_filed.status_code == 200
        assert res_filed.json()["status"] == "filed"
        assert res_filed.json()["filing_date"] != ""


def test_aml_api_error_branches_and_edge_cases(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 400, 404, 500 error branches and edge cases on /v1/aml/* endpoints."""
    from fraud_detection.aml import AmlEngine, SarManager

    _, model, _ = api_context
    aml_engine = AmlEngine()
    sar_manager = SarManager(store=aml_engine.store)
    app = create_app(model=model, aml_engine=aml_engine, sar_manager=sar_manager)

    with TestClient(app) as client:
        # 1. Invalid transaction direction -> 400
        res_bad_dir = client.post(
            "/v1/aml/transactions/monitor",
            json={
                "user_id": "u1",
                "amount": 100.0,
                "direction": "diagonal",
            },
        )
        assert res_bad_dir.status_code == 400
        assert "Invalid direction" in res_bad_dir.json()["detail"]

        # 2. Invalid watchlist type -> 400
        res_bad_wl = client.post(
            "/v1/aml/watchlist/entries",
            json={
                "name": "Test Entry",
                "watchlist_type": "invalid_type",
            },
        )
        assert res_bad_wl.status_code == 400
        assert "Invalid watchlist type" in res_bad_wl.json()["detail"]

        # 3. Alert not found -> 404
        assert client.get("/v1/aml/alerts/nonexistent-alert").status_code == 404

        # 4. SAR not found -> 404
        assert client.get("/v1/aml/sar/nonexistent-sar").status_code == 404
        assert client.get("/v1/aml/sar/nonexistent-sar/xml").status_code == 404

        # 5. Invalid SAR status string -> 400
        res_bad_stat = client.post(
            "/v1/aml/sar/some-sar/status",
            json={"new_status": "in_outer_space"},
        )
        assert res_bad_stat.status_code == 400
        assert "Invalid SAR status" in res_bad_stat.json()["detail"]

        # 6. Status update on non-existent SAR -> 404
        res_stat_404 = client.post(
            "/v1/aml/sar/missing-sar/status",
            json={"new_status": "draft"},
        )
        assert res_stat_404.status_code == 404

        # 7. Invalid transition rule on real SAR (e.g. DRAFT -> FILED directly) -> 400
        sar = sar_manager.generate_sar(user_id="u_err", alert_ids=[])
        res_invalid_trans = client.post(
            f"/v1/aml/sar/{sar.sar_id}/status",
            json={"new_status": "filed"},
        )
        assert res_invalid_trans.status_code == 400
        assert "Invalid SAR status transition" in res_invalid_trans.json()["detail"]

        # 8. Uninitialized engine / manager -> 500
        cast(Any, client.app).state.aml_engine = None
        cast(Any, client.app).state.sar_manager = None

        assert (
            client.post(
                "/v1/aml/transactions/monitor", json={"user_id": "u", "amount": 10.0}
            ).status_code
            == 500
        )
        assert client.post("/v1/aml/watchlist/screen", json={"name": "n"}).status_code == 500
        assert (
            client.post(
                "/v1/aml/watchlist/entries", json={"name": "n", "watchlist_type": "pep"}
            ).status_code
            == 500
        )
        assert client.get("/v1/aml/alerts").status_code == 500
        assert client.get("/v1/aml/alerts/alt_1").status_code == 500
        assert (
            client.post("/v1/aml/sar/generate", json={"user_id": "u", "alert_ids": []}).status_code
            == 500
        )
        assert client.get("/v1/aml/sar").status_code == 500
        assert client.get("/v1/aml/sar/s_1").status_code == 500
        assert client.get("/v1/aml/sar/s_1/xml").status_code == 500
        assert (
            client.post("/v1/aml/sar/s_1/status", json={"new_status": "draft"}).status_code == 500
        )


def test_sif_api_endpoints_and_lifecycle(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/sif/* endpoints, evaluation lifecycle, and Prometheus metrics."""
    from fraud_detection.synthetic_identity import SyntheticIdentityEngine

    _, model, _ = api_context
    sif_engine = SyntheticIdentityEngine()
    app = create_app(model=model, sif_engine=sif_engine)

    with TestClient(app) as client:
        # 1. Evaluate clean applicant -> APPROVE
        res_legit = client.post(
            "/v1/sif/evaluate",
            json={
                "applicant_id": "app_api_1",
                "ssn": "050-12-3456",
                "first_name": "Bruce",
                "last_name": "Wayne",
                "dob": "1980-02-19",
                "address": "1007 Mountain Drive, Gotham, NY",
                "phone": "+12125550001",
                "email": "bruce@wayneenterprises.com",
                "credit_line_requested": 50000.0,
                "tenant_id": "tenant_wayne",
            },
        )
        assert res_legit.status_code == 200
        body_legit = res_legit.json()
        assert body_legit["applicant_id"] == "app_api_1"
        assert body_legit["action"] == "approve"
        assert body_legit["risk_level"] == "low"
        ass_id = body_legit["assessment_id"]

        # 2. Evaluate deceased applicant -> DECLINE_BLOCK
        res_dec = client.post(
            "/v1/sif/evaluate",
            json={
                "applicant_id": "app_api_2",
                "ssn": "042-12-9999",  # Arthur Pendelton
                "first_name": "Arthur",
                "last_name": "Pendelton",
                "dob": "1950-01-01",
                "address": "10 Cemetery Rd, Hartford, CT",
                "phone": "+12035551212",
                "email": "arthur@example.com",
                "tenant_id": "tenant_wayne",
            },
        )
        assert res_dec.status_code == 200
        body_dec = res_dec.json()
        assert body_dec["action"] == "decline_block"
        assert body_dec["risk_level"] == "critical"
        assert body_dec["risk_score"] == 1.0

        # 3. Query assessment by ID
        res_get_ass = client.get(f"/v1/sif/assessments/{ass_id}")
        assert res_get_ass.status_code == 200
        assert res_get_ass.json()["assessment_id"] == ass_id

        # 4. List assessments with tenant filter
        res_list_ass = client.get("/v1/sif/assessments?tenant_id=tenant_wayne")
        assert res_list_ass.status_code == 200
        assert res_list_ass.json()["total_count"] == 2

        # 5. Create profile endpoint
        res_prof = client.post(
            "/v1/sif/profiles",
            json={
                "applicant_id": "app_api_3",
                "ssn": "111-22-3333",
                "first_name": "Clark",
                "last_name": "Kent",
                "dob": "1982-06-18",
                "address": "344 Clinton St, Metropolis, NY",
                "phone": "+12125553333",
                "email": "clark.kent@dailyplanet.com",
                "authorized_users": [
                    {"user_id": "u_lois", "name": "Lois Lane", "relationship": "spouse"}
                ],
                "tenant_id": "tenant_wayne",
            },
        )
        assert res_prof.status_code == 200
        body_prof = res_prof.json()
        assert body_prof["ssn"] == "XXX-XX-3333"
        assert len(body_prof["authorized_users"]) == 1

        # 6. Get profile by applicant_id
        res_get_prof = client.get("/v1/sif/applicants/app_api_3")
        assert res_get_prof.status_code == 200
        assert res_get_prof.json()["first_name"] == "Clark"

        # 7. List profiles
        res_list_prof = client.get("/v1/sif/profiles?tenant_id=tenant_wayne")
        assert res_list_prof.status_code == 200
        assert res_list_prof.json()["total_count"] >= 3

        # 8. SIF Summary metrics
        res_metrics = client.get("/v1/sif/metrics")
        assert res_metrics.status_code == 200
        assert res_metrics.json()["status"] == "operational"
        assert res_metrics.json()["total_assessments_recorded"] >= 2

        # 9. Prometheus metrics endpoint check
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "fraud_sif_evaluations_total" in metrics_resp.text
        assert "fraud_sif_blocks_total" in metrics_resp.text


def test_sif_api_error_branches_and_edge_cases(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/sif/* endpoints."""
    from fraud_detection.synthetic_identity import SyntheticIdentityEngine

    _, model, _ = api_context
    sif_engine = SyntheticIdentityEngine()
    app = create_app(model=model, sif_engine=sif_engine)

    with TestClient(app) as client:
        # 404 assessment
        assert client.get("/v1/sif/assessments/sif_nonexistent").status_code == 404
        # 404 applicant profile
        assert client.get("/v1/sif/applicants/app_nonexistent").status_code == 404

        # Null out sif_engine on app.state -> 500
        app.state.sif_engine = None
        eval_payload = {
            "ssn": "050-12-3456",
            "first_name": "F",
            "last_name": "L",
            "dob": "1990-01-01",
            "address": "1 A St",
            "phone": "+12125551212",
            "email": "test@example.com",
        }
        assert client.post("/v1/sif/evaluate", json=eval_payload).status_code == 500
        assert client.get("/v1/sif/assessments/sif_1").status_code == 500
        assert client.get("/v1/sif/assessments").status_code == 500
        assert client.post("/v1/sif/profiles", json=eval_payload).status_code == 500
        assert client.get("/v1/sif/applicants/app_1").status_code == 500
        assert client.get("/v1/sif/profiles").status_code == 500


def test_mule_api_endpoints_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/mule/* transfer ingestion, evaluation, retrieval, and Prometheus metrics."""
    from fraud_detection.mule_detection import MuleDetectionEngine

    _, model, _ = api_context
    mule_engine = MuleDetectionEngine()
    app = create_app(model=model, mule_engine=mule_engine)

    with TestClient(app) as client:
        # 1. Ingest inbound + rapid crypto outbound transfers
        r1 = client.post(
            "/v1/mule/transfers",
            json={
                "account_id": "acct_api_mule",
                "counterparty_id": "src_victim_1",
                "direction": "inbound",
                "amount": 5000.0,
                "channel": "p2p_wallet",
                "timestamp": "2026-11-12T10:00:00+00:00",
            },
        )
        assert r1.status_code == 200
        assert r1.json()["action"] == "allow"

        r2 = client.post(
            "/v1/mule/transfers",
            json={
                "account_id": "acct_api_mule",
                "counterparty_id": "crypto_1",
                "direction": "outbound",
                "amount": 4900.0,
                "channel": "crypto_exchange",
                "timestamp": "2026-11-12T10:30:00+00:00",
            },
        )
        assert r2.status_code == 200
        ass_data = r2.json()
        assert ass_data["risk_level"] in ("high", "critical")
        assert ass_data["pass_through_ratio"] >= 0.95
        ass_id = ass_data["assessment_id"]

        # 2. Evaluate on demand (existing + fresh account)
        ev1 = client.post("/v1/mule/evaluate", json={"account_id": "acct_api_mule"})
        assert ev1.status_code == 200
        ev2 = client.post("/v1/mule/evaluate", json={"account_id": "acct_api_fresh"})
        assert ev2.status_code == 200
        assert ev2.json()["action"] == "allow"

        # 3. Get assessment & list assessments
        get_ass = client.get(f"/v1/mule/assessments/{ass_id}")
        assert get_ass.status_code == 200
        assert get_ass.json()["assessment_id"] == ass_id

        list_ass = client.get("/v1/mule/assessments", params={"tenant_id": "default"})
        assert list_ass.status_code == 200
        assert list_ass.json()["total_count"] >= 3

        # 4. Get account profile
        get_acct = client.get("/v1/mule/accounts/acct_api_mule")
        assert get_acct.status_code == 200
        assert len(get_acct.json()["transfers"]) == 2

        # 5. Summary and Prometheus metrics
        summary = client.get("/v1/mule/metrics")
        assert summary.status_code == 200
        assert summary.json()["status"] == "operational"
        assert summary.json()["total_accounts_monitored"] >= 2

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_mule_evaluations_total" in prom.text
        assert "fraud_mule_flagged_total" in prom.text


def test_mule_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/mule/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/mule/assessments/mule_missing").status_code == 404
        assert client.get("/v1/mule/accounts/acct_missing").status_code == 404

        app.state.mule_engine = None
        xfer_payload = {
            "account_id": "acct_x",
            "counterparty_id": "cp_x",
            "direction": "inbound",
            "amount": 100.0,
        }
        assert client.post("/v1/mule/transfers", json=xfer_payload).status_code == 500
        assert client.post("/v1/mule/evaluate", json={"account_id": "acct_x"}).status_code == 500
        assert client.get("/v1/mule/assessments/mule_1").status_code == 500
        assert client.get("/v1/mule/assessments").status_code == 500
        assert client.get("/v1/mule/accounts/acct_x").status_code == 500


def test_first_party_api_endpoints_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Verify /v1/first-party/* endpoints and Prometheus metrics end to end."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        events = [
            {
                "event_id": "fp-e1",
                "account_id": "fp-acct-1",
                "claim_type": "purchase",
                "amount": 100.0,
                "timestamp": "2026-11-14T10:00:00+00:00",
                "merchant_category": "apparel",
            },
            {
                "event_id": "fp-e2",
                "account_id": "fp-acct-1",
                "claim_type": "refund_return",
                "amount": 100.0,
                "timestamp": "2026-11-14T11:00:00+00:00",
                "merchant_category": "apparel",
            },
            {
                "event_id": "fp-e3",
                "account_id": "fp-acct-1",
                "claim_type": "refund_return",
                "amount": 100.0,
                "timestamp": "2026-11-14T11:30:00+00:00",
                "merchant_category": "electronics",
            },
        ]
        last_resp = None
        for ev in events:
            last_resp = client.post("/v1/first-party/events", json=ev)
            assert last_resp.status_code == 200
        assert last_resp is not None
        data = last_resp.json()
        assert data["action"] == "restrict_instant_refund"
        assessment_id = data["assessment_id"]

        eval_resp = client.post("/v1/first-party/evaluate", json={"account_id": "fp-acct-1"})
        assert eval_resp.status_code == 200

        get_resp = client.get(f"/v1/first-party/assessments/{assessment_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["assessment_id"] == assessment_id

        list_resp = client.get("/v1/first-party/assessments", params={"account_id": "fp-acct-1"})
        assert list_resp.status_code == 200
        assert list_resp.json()["total_count"] >= 2

        acct_resp = client.get("/v1/first-party/accounts/fp-acct-1")
        assert acct_resp.status_code == 200
        assert len(acct_resp.json()["events"]) == 3

        metrics_resp = client.get("/v1/first-party/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["status"] == "operational"
        assert metrics_resp.json()["total_accounts"] >= 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_first_party_evaluations_total" in prom.text
        assert "fraud_first_party_restricted_total" in prom.text


def test_first_party_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/first-party/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert (
            client.post("/v1/first-party/evaluate", json={"account_id": "missing"}).status_code
            == 404
        )
        assert client.get("/v1/first-party/assessments/missing").status_code == 404
        assert client.get("/v1/first-party/accounts/missing").status_code == 404

        app.state.first_party_engine = None
        ev_payload = {
            "event_id": "fp-x",
            "account_id": "acct-x",
            "claim_type": "purchase",
            "amount": 50.0,
            "timestamp": "2026-11-14T10:00:00+00:00",
        }
        assert client.post("/v1/first-party/events", json=ev_payload).status_code == 500
        assert (
            client.post("/v1/first-party/evaluate", json={"account_id": "acct-x"}).status_code
            == 500
        )
        assert client.get("/v1/first-party/assessments/fp-1").status_code == 500
        assert client.get("/v1/first-party/assessments").status_code == 500
        assert client.get("/v1/first-party/accounts/acct-x").status_code == 500
        metrics_uninit = client.get("/v1/first-party/metrics")
        assert metrics_uninit.status_code == 200
        assert metrics_uninit.json()["status"] == "uninitialized"


def test_orchestrator_api_lifecycle_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Verify /v1/orchestrator/* signal ingestion, evaluation, case correlation, and metrics."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        sig_resp = client.post(
            "/v1/orchestrator/signals",
            json={
                "entity_id": "ent-api-1",
                "domain": "ato",
                "score": 0.78,
                "tenant_id": "default",
                "reason_codes": ["IMPOSSIBLE_TRAVEL"],
            },
        )
        assert sig_resp.status_code == 200
        assert sig_resp.json()["signal_count"] == 1

        eval_resp = client.post(
            "/v1/orchestrator/evaluate",
            json={
                "entity_id": "ent-api-1",
                "tenant_id": "default",
                "signals": [
                    {
                        "entity_id": "ent-api-1",
                        "domain": "mule",
                        "score": 0.82,
                        "tenant_id": "default",
                    }
                ],
            },
        )
        assert eval_resp.status_code == 200
        data = eval_resp.json()
        assert data["risk_level"] == "critical"
        assert data["action"] == "block_and_escalate"
        assert "ato_to_mule_exfiltration" in data["patterns_detected"]
        assert data["correlated_case_id"] is not None
        assert data["case_created"] is True
        aid = data["assessment_id"]

        get_resp = client.get(f"/v1/orchestrator/assessments/{aid}")
        assert get_resp.status_code == 200
        assert get_resp.json()["assessment_id"] == aid

        list_resp = client.get("/v1/orchestrator/assessments?entity_id=ent-api-1")
        assert list_resp.status_code == 200
        assert list_resp.json()["total_count"] == 1

        ent_resp = client.get("/v1/orchestrator/entities/ent-api-1")
        assert ent_resp.status_code == 200
        assert ent_resp.json()["signal_count"] == 2

        metrics_resp = client.get("/v1/orchestrator/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["status"] == "operational"
        assert metrics_resp.json()["correlated_assessments"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_orchestrator_evaluations_total" in prom.text
        assert "fraud_orchestrator_patterns_total" in prom.text
        assert "fraud_orchestrator_escalations_total" in prom.text


def test_orchestrator_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/orchestrator/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/orchestrator/assessments/missing").status_code == 404
        assert client.get("/v1/orchestrator/entities/missing").status_code == 404

        app.state.risk_orchestrator = None
        sig_payload = {"entity_id": "ent-x", "domain": "ato", "score": 0.5}
        assert client.post("/v1/orchestrator/signals", json=sig_payload).status_code == 500
        assert (
            client.post("/v1/orchestrator/evaluate", json={"entity_id": "ent-x"}).status_code == 500
        )
        assert client.get("/v1/orchestrator/assessments/ora-1").status_code == 500
        assert client.get("/v1/orchestrator/assessments").status_code == 500
        assert client.get("/v1/orchestrator/entities/ent-x").status_code == 500
        metrics_uninit = client.get("/v1/orchestrator/metrics")
        assert metrics_uninit.status_code == 200
        assert metrics_uninit.json()["status"] == "uninitialized"


def test_soar_api_lifecycle_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Verify /v1/soar/* execution, containments, playbooks, rollback, and metrics."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        pb_resp = client.get("/v1/soar/playbooks?enabled_only=true")
        assert pb_resp.status_code == 200
        assert pb_resp.json()["total_count"] == 5

        exec_resp = client.post(
            "/v1/soar/execute",
            json={
                "entity_id": "ent-soar-1",
                "tenant_id": "default",
                "composite_score": 0.89,
                "risk_level": "critical",
                "patterns_detected": ["ato_to_mule_exfiltration"],
            },
        )
        assert exec_resp.status_code == 200
        exec_data = exec_resp.json()
        assert exec_data["status"] == "completed"
        assert exec_data["playbook_id"] == "pb_ato_mule_exfiltration"
        assert exec_data["correlated_case_id"] is not None
        eid = exec_data["execution_id"]

        get_exec = client.get(f"/v1/soar/executions/{eid}")
        assert get_exec.status_code == 200
        assert get_exec.json()["execution_id"] == eid

        list_exec = client.get("/v1/soar/executions?entity_id=ent-soar-1")
        assert list_exec.status_code == 200
        assert list_exec.json()["total_count"] == 1

        cnt_resp = client.get("/v1/soar/containments/ent-soar-1?active_only=true")
        assert cnt_resp.status_code == 200
        assert cnt_resp.json()["total_count"] == 3

        metrics_resp = client.get("/v1/soar/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["status"] == "operational"
        assert metrics_resp.json()["active_containments"] == 3

        rb_resp = client.post(
            f"/v1/soar/executions/{eid}/rollback",
            json={"reason": "false_positive_cleared"},
        )
        assert rb_resp.status_code == 200
        assert rb_resp.json()["status"] == "rolled_back"

        cnt_after = client.get("/v1/soar/containments/ent-soar-1?active_only=true")
        assert cnt_after.status_code == 200
        assert cnt_after.json()["total_count"] == 0

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_soar_playbooks_executed_total" in prom.text
        assert "fraud_soar_containments_applied_total" in prom.text
        assert "fraud_soar_rollbacks_total" in prom.text


def test_soar_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/soar/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/soar/executions/missing").status_code == 404
        assert (
            client.post("/v1/soar/executions/missing/rollback", json={"reason": "x"}).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/soar/execute",
                json={
                    "entity_id": "ent-x",
                    "composite_score": 0.9,
                    "risk_level": "critical",
                    "playbook_id": "pb_nonexistent",
                },
            ).status_code
            == 404
        )

        app.state.soar_engine = None
        assert (
            client.post(
                "/v1/soar/execute",
                json={"entity_id": "ent-x", "composite_score": 0.8, "risk_level": "high"},
            ).status_code
            == 500
        )
        assert (
            client.post("/v1/soar/executions/soar-1/rollback", json={"reason": "x"}).status_code
            == 500
        )
        assert client.get("/v1/soar/executions/soar-1").status_code == 500
        assert client.get("/v1/soar/executions").status_code == 500
        assert client.get("/v1/soar/containments/ent-x").status_code == 500
        assert client.get("/v1/soar/playbooks").status_code == 500
        metrics_uninit = client.get("/v1/soar/metrics")
        assert metrics_uninit.status_code == 200
        assert metrics_uninit.json()["status"] == "uninitialized"


def test_wallet_api_lifecycle_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Verify /v1/wallet/* provisioning, ID&V actions, spend burst, and Prometheus metrics."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Yellow-path provisioning (phone mismatch + new account) -> PENDING_IDV
        prov_resp = client.post(
            "/v1/wallet/provision",
            json={
                "card_hash": "card-api-1",
                "device_id": "dev-api-1",
                "wallet_account_id": "wal-api-1",
                "wallet_provider": "apple_pay",
                "phone_match": False,
                "wallet_account_age_days": 3,
            },
        )
        assert prov_resp.status_code == 200
        prov_data = prov_resp.json()
        assert prov_data["provisioning_path"] == "yellow_path"
        tid = prov_data["token_id"]
        assert tid is not None

        # 2. Verify ID&V -> ACTIVE
        act_resp = client.post(
            f"/v1/wallet/tokens/{tid}/action",
            json={"action": "verify_idv", "reason": "otp_passed"},
        )
        assert act_resp.status_code == 200
        assert act_resp.json()["status"] == "active"

        # 3. Record high-value spend burst -> auto-suspended
        spend_resp = client.post(
            f"/v1/wallet/tokens/{tid}/spend",
            json={"amount": 2500.0},
        )
        assert spend_resp.status_code == 200
        assert "post_provisioning_high_value_burst" in spend_resp.json()["anomalies"]
        assert spend_resp.json()["correlated_case_id"] is not None

        # 4. Inspect token & list endpoints
        tok_resp = client.get(f"/v1/wallet/tokens/{tid}")
        assert tok_resp.status_code == 200
        assert tok_resp.json()["status"] == "suspended"

        list_tok = client.get("/v1/wallet/tokens?card_hash=card-api-1")
        assert list_tok.status_code == 200
        assert list_tok.json()["total_count"] == 1

        list_ass = client.get("/v1/wallet/assessments?card_hash=card-api-1")
        assert list_ass.status_code == 200
        assert list_ass.json()["total_count"] == 2

        # 5. Suspend / fail_idv / deactivate actions
        assert (
            client.post(
                f"/v1/wallet/tokens/{tid}/action",
                json={"action": "suspend", "reason": "review"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/v1/wallet/tokens/{tid}/action",
                json={"action": "fail_idv", "reason": "idv_rejected"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/v1/wallet/tokens/{tid}/action",
                json={"action": "deactivate", "reason": "card_reissued"},
            ).status_code
            == 200
        )

        # 6. Metrics & Prometheus
        metrics_resp = client.get("/v1/wallet/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["status"] == "operational"
        assert metrics_resp.json()["token_count"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_wallet_provisioning_evaluations_total" in prom.text
        assert "fraud_wallet_anomalies_total" in prom.text
        assert "fraud_wallet_token_suspensions_total" in prom.text


def test_wallet_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 400, 404, and 500 error branches on /v1/wallet/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/wallet/tokens/missing").status_code == 404
        assert (
            client.post(
                "/v1/wallet/tokens/missing/action",
                json={"action": "suspend"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/wallet/tokens/missing/action",
                json={"action": "unknown_op"},
            ).status_code
            == 400
        )
        assert (
            client.post("/v1/wallet/tokens/missing/spend", json={"amount": 100.0}).status_code
            == 404
        )

        app.state.wallet_engine = None
        assert (
            client.post(
                "/v1/wallet/provision",
                json={
                    "card_hash": "c1",
                    "device_id": "d1",
                    "wallet_account_id": "w1",
                },
            ).status_code
            == 500
        )
        assert (
            client.post("/v1/wallet/tokens/tok-1/action", json={"action": "suspend"}).status_code
            == 500
        )
        assert (
            client.post("/v1/wallet/tokens/tok-1/spend", json={"amount": 10.0}).status_code == 500
        )
        assert client.get("/v1/wallet/tokens/tok-1").status_code == 500
        assert client.get("/v1/wallet/tokens").status_code == 500
        assert client.get("/v1/wallet/assessments").status_code == 500
        metrics_uninit = client.get("/v1/wallet/metrics")
        assert metrics_uninit.status_code == 200
        assert metrics_uninit.json()["status"] == "uninitialized"


def test_automation_bridge_api_lifecycle_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Verify /v1/automation/* status, policy update, manual cascade, live EventBus, and metrics."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["status"] == "operational"
        assert st.json()["attached"] is True

        # 1. Provision an active wallet token for card-auto-1
        prov = client.post(
            "/v1/wallet/provision",
            json={
                "card_hash": "card-auto-1",
                "device_id": "dev-auto-1",
                "wallet_account_id": "wal-auto-1",
            },
        )
        assert prov.status_code == 200
        tid = prov.json()["token_id"]

        # 2. Trigger cross-engine cascade -> runs SOAR playbook + auto-suspends card-auto-1 token
        trig = client.post(
            "/v1/automation/trigger",
            json={
                "entity_id": "card-auto-1",
                "composite_score": 0.91,
                "risk_level": "critical",
                "patterns": ["ato_to_mule_exfiltration"],
            },
        )
        assert trig.status_code == 200
        data = trig.json()
        assert data["status"] == "executed"
        assert data["soar_execution_id"] is not None
        assert tid in data["suspended_token_ids"]
        did = data["dispatch_id"]

        # Verify token was actually suspended in WalletFraudEngine
        tok = client.get(f"/v1/wallet/tokens/{tid}")
        assert tok.status_code == 200
        assert tok.json()["status"] == "suspended"

        # 3. Get & list dispatches
        get_d = client.get(f"/v1/automation/dispatches/{did}")
        assert get_d.status_code == 200
        assert get_d.json()["dispatch_id"] == did

        list_d = client.get("/v1/automation/dispatches?entity_id=card-auto-1")
        assert list_d.status_code == 200
        assert list_d.json()["total_count"] == 1

        # 4. Update policy (pause bridge) -> next trigger is skipped_disabled
        pol = client.post(
            "/v1/automation/policy",
            json={
                "enabled": False,
                "auto_trigger_soar": True,
                "auto_suspend_wallet_tokens": True,
                "auto_forward_wallet_signals": True,
                "min_soar_risk_level": "high",
                "cooldown_seconds": 60,
            },
        )
        assert pol.status_code == 200
        assert pol.json()["policy"]["enabled"] is False

        # 5. Prometheus metrics
        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_automation_bridge_dispatches_total" in prom.text
        assert "fraud_automation_bridge_tokens_suspended_total" in prom.text
        assert "fraud_automation_bridge_soar_triggers_total" in prom.text


def test_automation_bridge_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/automation/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/automation/dispatches/missing").status_code == 404

        app.state.automation_bridge = None
        assert client.post("/v1/automation/policy", json={"enabled": True}).status_code == 500
        assert (
            client.post(
                "/v1/automation/trigger",
                json={"entity_id": "ent-x", "composite_score": 0.9},
            ).status_code
            == 500
        )
        assert client.get("/v1/automation/dispatches/ab-1").status_code == 500
        assert client.get("/v1/automation/dispatches").status_code == 500
        st_uninit = client.get("/v1/automation/status")
        assert st_uninit.status_code == 200
        assert st_uninit.json()["status"] == "uninitialized"


def test_app_scam_api_end_to_end_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/app-scam/* evaluation, holds, resolution, metrics, and Prometheus counters."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Evaluate a coached payment that triggers a cooling-off hold
        ev = client.post(
            "/v1/app-scam/evaluate",
            json={
                "sender_account_id": "acct-scam-1",
                "payee_account_id": "payee-new-1",
                "amount": 600.0,
                "is_new_payee": False,
                "active_phone_call": True,
                "tenant_id": "tenant-a",
            },
        )
        assert ev.status_code == 200
        data = ev.json()
        assert data["action"] == "cooling_off_hold"
        assert data["hold_id"] is not None
        assert data["case_id"] is not None
        aid = data["assessment_id"]
        hid = data["hold_id"]

        # 2. Get and list assessments
        get_a = client.get(f"/v1/app-scam/assessments/{aid}")
        assert get_a.status_code == 200
        assert get_a.json()["assessment_id"] == aid

        list_a = client.get("/v1/app-scam/assessments?tenant_id=tenant-a&risk_level=high")
        assert list_a.status_code == 200
        assert list_a.json()["total_count"] == 1

        # 3. List and resolve cooling-off hold
        list_h = client.get("/v1/app-scam/holds?status=active")
        assert list_h.status_code == 200
        assert list_h.json()["total_count"] == 1

        res = client.post(
            f"/v1/app-scam/holds/{hid}/resolve",
            json={
                "outcome": "confirmed_scam_cancelled",
                "note": "Confirmed bank impersonation",
            },
        )
        assert res.status_code == 200
        assert res.json()["status"] == "confirmed_scam_cancelled"

        # 4. Summary metrics & Prometheus /metrics
        met = client.get("/v1/app-scam/metrics?tenant_id=tenant-a")
        assert met.status_code == 200
        assert met.json()["status"] == "operational"
        assert met.json()["total_assessments"] == 1
        assert met.json()["holds_by_status"]["confirmed_scam_cancelled"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_app_scam_evaluations_total" in prom.text
        assert "fraud_app_scam_signals_total" in prom.text
        assert "fraud_app_scam_holds_total" in prom.text


def test_app_scam_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 400, 404, and 500 error branches on /v1/app-scam/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/app-scam/assessments/missing").status_code == 404
        assert (
            client.post(
                "/v1/app-scam/holds/missing/resolve",
                json={"outcome": "released"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/app-scam/holds/any/resolve",
                json={"outcome": "active"},
            ).status_code
            == 400
        )

        app.state.app_scam_engine = None
        assert (
            client.post(
                "/v1/app-scam/evaluate",
                json={"sender_account_id": "s1", "payee_account_id": "p1", "amount": 100.0},
            ).status_code
            == 500
        )
        assert client.get("/v1/app-scam/assessments").status_code == 500
        assert client.get("/v1/app-scam/assessments/a1").status_code == 500
        assert client.get("/v1/app-scam/holds").status_code == 500
        assert (
            client.post(
                "/v1/app-scam/holds/h1/resolve",
                json={"outcome": "released"},
            ).status_code
            == 500
        )
        uninit = client.get("/v1/app-scam/metrics")
        assert uninit.status_code == 200
        assert uninit.json()["status"] == "uninitialized"


def test_automation_bridge_app_scam_mule_correlation_api(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Validate /v1/automation/correlate-app-scam, live APP scam cascade, and Prometheus metric."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Manual correlation via POST /v1/automation/correlate-app-scam
        corr = client.post(
            "/v1/automation/correlate-app-scam",
            json={
                "sender_account_id": "victim-api-1",
                "payee_account_id": "mule-api-1",
                "amount": 6500.0,
                "risk_score": 0.91,
                "typology": "impersonation_bank",
                "tenant_id": "tenant-bridge",
            },
        )
        assert corr.status_code == 200
        body = corr.json()
        assert body["action"] == "correlate_app_scam_mule"
        assert body["status"] == "executed"
        assert body["soar_execution_id"] is not None
        assert "app_scam_to_mule_beneficiary" in body["metadata"]["patterns_detected"]

        # 2. Live critical APP scam block via /v1/app-scam/evaluate auto-correlates via EventBus
        ev = client.post(
            "/v1/app-scam/evaluate",
            json={
                "sender_account_id": "victim-api-2",
                "payee_account_id": "mule-api-2",
                "amount": 9200.0,
                "active_phone_call": True,
                "screen_share_or_rat_detected": True,
                "stated_purpose": "safe_account",
                "tenant_id": "tenant-bridge",
            },
        )
        assert ev.status_code == 200
        assert ev.json()["action"] == "block_and_escalate"

        disps = client.get(
            "/v1/automation/dispatches?entity_id=mule-api-2&action=correlate_app_scam_mule"
        )
        assert disps.status_code == 200
        assert disps.json()["total_count"] == 1

        # 3. Summary & Prometheus metric
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["app_scam_correlations_count"] == 2

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_automation_bridge_app_scam_correlations_total" in prom.text

        # 4. 500 error branch when automation_bridge is uninitialized
        app.state.automation_bridge = None
        err = client.post(
            "/v1/automation/correlate-app-scam",
            json={
                "sender_account_id": "v1",
                "payee_account_id": "m1",
                "amount": 100.0,
            },
        )
        assert err.status_code == 500


def test_card_testing_api_end_to_end_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/card-testing/* evaluation, BIN throttling, lifting, and Prometheus metrics."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # Trigger BIN sweep + micro-auth storm (3 distinct cards on same BIN)
        last_body: dict[str, Any] = {}
        for i in range(3):
            resp = client.post(
                "/v1/card-testing/evaluate",
                json={
                    "card_hash": f"card-ct-{i}",
                    "bin_prefix": "424242",
                    "merchant_id": "m-ct-1",
                    "ip_address": "203.0.113.20",
                    "amount": 0.50,
                    "outcome": "declined_cvv",
                    "tenant_id": "tenant-ct",
                },
            )
            assert resp.status_code == 200
            last_body = resp.json()

        assert last_body["risk_level"] == "critical"
        assert last_body["action"] == "block_and_escalate"
        assert last_body["throttle_id"] is not None
        assert last_body["case_id"] is not None
        aid = last_body["assessment_id"]
        tid = last_body["throttle_id"]

        # Get & list assessments
        get_a = client.get(f"/v1/card-testing/assessments/{aid}")
        assert get_a.status_code == 200
        assert get_a.json()["assessment_id"] == aid

        list_a = client.get(
            "/v1/card-testing/assessments?tenant_id=tenant-ct&bin_prefix=424242&risk_level=critical"
        )
        assert list_a.status_code == 200
        assert list_a.json()["total_count"] == 1

        # List & lift throttle (BIN throttle + bridge-applied merchant gateway throttle)
        list_t = client.get("/v1/card-testing/throttles?status=active&target_type=bin")
        assert list_t.status_code == 200
        assert list_t.json()["total_count"] == 1
        list_m = client.get("/v1/card-testing/throttles?status=active&target_type=merchant")
        assert list_m.status_code == 200
        assert list_m.json()["total_count"] == 1

        lifted = client.post(
            f"/v1/card-testing/throttles/{tid}/lift",
            json={"note": "Storm mitigated"},
        )
        assert lifted.status_code == 200
        assert lifted.json()["status"] == "lifted"

        # Already lifted -> 400
        assert client.post(f"/v1/card-testing/throttles/{tid}/lift", json={}).status_code == 400

        # Metrics & Prometheus
        met = client.get("/v1/card-testing/metrics?tenant_id=tenant-ct")
        assert met.status_code == 200
        assert met.json()["status"] == "operational"
        assert met.json()["total_assessments"] == 3
        assert met.json()["throttles_by_status"]["lifted"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_card_testing_evaluations_total" in prom.text
        assert "fraud_card_testing_signals_total" in prom.text
        assert "fraud_card_testing_throttles_total" in prom.text


def test_card_testing_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/card-testing/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/card-testing/assessments/missing").status_code == 404
        assert client.post("/v1/card-testing/throttles/missing/lift", json={}).status_code == 404

        app.state.card_testing_engine = None
        assert (
            client.post(
                "/v1/card-testing/evaluate",
                json={
                    "card_hash": "c1",
                    "bin_prefix": "411111",
                    "merchant_id": "m1",
                    "ip_address": "1.2.3.4",
                    "amount": 1.0,
                },
            ).status_code
            == 500
        )
        assert client.get("/v1/card-testing/assessments").status_code == 500
        assert client.get("/v1/card-testing/assessments/a1").status_code == 500
        assert client.get("/v1/card-testing/throttles").status_code == 500
        assert client.post("/v1/card-testing/throttles/t1/lift", json={}).status_code == 500
        uninit = client.get("/v1/card-testing/metrics")
        assert uninit.status_code == 200
        assert uninit.json()["status"] == "uninitialized"


def test_automation_bridge_card_testing_merchant_correlation_api(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Validate /v1/automation/correlate-card-testing, live cascade, and Prometheus metric."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Manual correlation via POST /v1/automation/correlate-card-testing
        corr = client.post(
            "/v1/automation/correlate-card-testing",
            json={
                "merchant_id": "merch-ct-api-1",
                "bin_prefix": "424242",
                "ip_address": "203.0.113.90",
                "risk_score": 0.92,
                "tenant_id": "tenant-ctb",
            },
        )
        assert corr.status_code == 200
        body = corr.json()
        assert body["action"] == "correlate_card_testing_merchant"
        assert body["status"] == "executed"
        assert body["soar_execution_id"] is not None
        assert body["metadata"]["merchant_throttle_id"] is not None
        assert "card_testing_to_merchant_bust_out" in body["metadata"]["patterns_detected"]

        # 2. Live card-testing storm via /v1/card-testing/evaluate auto-correlates via EventBus
        for i in range(3):
            resp = client.post(
                "/v1/card-testing/evaluate",
                json={
                    "card_hash": f"card-auto-ct-{i}",
                    "bin_prefix": "510510",
                    "merchant_id": "merch-ct-api-2",
                    "ip_address": "203.0.113.91",
                    "amount": 0.50,
                    "outcome": "declined_cvv",
                    "tenant_id": "tenant-ctb",
                },
            )
            assert resp.status_code == 200

        disps = client.get(
            "/v1/automation/dispatches?entity_id=merch-ct-api-2"
            "&action=correlate_card_testing_merchant"
        )
        assert disps.status_code == 200
        assert disps.json()["total_count"] == 1

        # 3. Summary & Prometheus metric
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["card_testing_correlations_count"] == 2

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_automation_bridge_card_testing_correlations_total" in prom.text

        # 4. 500 error branch when automation_bridge is uninitialized
        app.state.automation_bridge = None
        err = client.post(
            "/v1/automation/correlate-card-testing",
            json={"merchant_id": "m1"},
        )
        assert err.status_code == 500


def test_promo_abuse_api_end_to_end_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/promo-abuse/* evaluation, wallet freezes, resolution, and Prometheus metrics."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # Self-referral triggers CRITICAL + auto loyalty wallet freeze + CaseManager escalation
        ev = client.post(
            "/v1/promo-abuse/evaluate",
            json={
                "account_id": "acct-promo-1",
                "event_type": "referral_claim",
                "promo_value": 50.0,
                "referrer_account_id": "acct-promo-1",
                "device_id": "dev-promo-1",
                "tenant_id": "tenant-pa",
            },
        )
        assert ev.status_code == 200
        body = ev.json()
        assert body["risk_level"] == "critical"
        assert body["action"] == "block_and_escalate"
        assert body["freeze_id"] is not None
        assert body["case_id"] is not None
        aid = body["assessment_id"]
        fid = body["freeze_id"]

        # Get & list assessments
        get_a = client.get(f"/v1/promo-abuse/assessments/{aid}")
        assert get_a.status_code == 200
        assert get_a.json()["assessment_id"] == aid

        list_a = client.get(
            "/v1/promo-abuse/assessments?tenant_id=tenant-pa&event_type=referral_claim"
        )
        assert list_a.status_code == 200
        assert list_a.json()["total_count"] == 1

        # List & resolve freeze
        list_f = client.get("/v1/promo-abuse/freezes?status=active")
        assert list_f.status_code == 200
        assert list_f.json()["total_count"] == 1

        res = client.post(
            f"/v1/promo-abuse/freezes/{fid}/resolve",
            json={"outcome": "confirmed_abuse_forfeited", "note": "Self-referral ring"},
        )
        assert res.status_code == 200
        assert res.json()["status"] == "confirmed_abuse_forfeited"

        # Already resolved -> 400
        assert (
            client.post(
                f"/v1/promo-abuse/freezes/{fid}/resolve",
                json={"outcome": "released"},
            ).status_code
            == 400
        )

        # Metrics & Prometheus
        met = client.get("/v1/promo-abuse/metrics?tenant_id=tenant-pa")
        assert met.status_code == 200
        assert met.json()["status"] == "operational"
        assert met.json()["total_assessments"] == 1
        assert met.json()["freezes_by_status"]["confirmed_abuse_forfeited"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_promo_abuse_evaluations_total" in prom.text
        assert "fraud_promo_abuse_signals_total" in prom.text
        assert "fraud_promo_abuse_freezes_total" in prom.text


def test_promo_abuse_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 404 and 500 error branches on /v1/promo-abuse/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/promo-abuse/assessments/missing").status_code == 404
        assert (
            client.post(
                "/v1/promo-abuse/freezes/missing/resolve",
                json={"outcome": "released"},
            ).status_code
            == 404
        )

        app.state.promo_abuse_engine = None
        assert (
            client.post(
                "/v1/promo-abuse/evaluate",
                json={
                    "account_id": "a1",
                    "event_type": "coupon_redemption",
                    "promo_value": 10.0,
                },
            ).status_code
            == 500
        )
        assert client.get("/v1/promo-abuse/assessments").status_code == 500
        assert client.get("/v1/promo-abuse/assessments/a1").status_code == 500
        assert client.get("/v1/promo-abuse/freezes").status_code == 500
        assert (
            client.post(
                "/v1/promo-abuse/freezes/f1/resolve",
                json={"outcome": "released"},
            ).status_code
            == 500
        )
        uninit = client.get("/v1/promo-abuse/metrics")
        assert uninit.status_code == 200
        assert uninit.json()["status"] == "uninitialized"


def test_automation_bridge_promo_abuse_correlation_api(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Validate /v1/automation/correlate-promo-abuse, live cascade, and Prometheus metric."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Manual correlation via POST /v1/automation/correlate-promo-abuse
        corr = client.post(
            "/v1/automation/correlate-promo-abuse",
            json={
                "account_id": "acct-pa-bridge-1",
                "promo_code": "WELCOME50",
                "promo_value": 50.0,
                "risk_score": 0.91,
                "tenant_id": "tenant-pa-bridge",
            },
        )
        assert corr.status_code == 200
        body = corr.json()
        assert body["action"] == "correlate_promo_abuse_ring"
        assert body["status"] == "executed"
        assert body["soar_execution_id"] is not None
        assert body["metadata"]["wallet_freeze_id"] is not None
        assert "promo_abuse_to_first_party_ring" in body["metadata"]["patterns_detected"]

        # 2. Live self-referral via /v1/promo-abuse/evaluate auto-correlates via EventBus
        ev = client.post(
            "/v1/promo-abuse/evaluate",
            json={
                "account_id": "acct-pa-bridge-2",
                "event_type": "referral_claim",
                "promo_value": 85.0,
                "promo_code": "REF85",
                "referrer_account_id": "acct-pa-bridge-2",
                "tenant_id": "tenant-pa-bridge",
            },
        )
        assert ev.status_code == 200
        assert ev.json()["freeze_id"] is not None

        disps = client.get(
            "/v1/automation/dispatches?entity_id=acct-pa-bridge-2&action=correlate_promo_abuse_ring"
        )
        assert disps.status_code == 200
        assert disps.json()["total_count"] >= 1

        # 3. Status summary & Prometheus metric
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["promo_abuse_correlations_count"] == 2

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_automation_bridge_promo_abuse_correlations_total" in prom.text

        # 4. 500 error branch when automation_bridge is uninitialized
        app.state.automation_bridge = None
        err = client.post(
            "/v1/automation/correlate-promo-abuse",
            json={"account_id": "acct-x", "promo_code": "X", "promo_value": 10.0},
        )
        assert err.status_code == 500


def test_bnpl_api_end_to_end_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/bnpl/* evaluation, holds, resolution, metrics, and Prometheus counters."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Evaluate high-ticket electronics BNPL on fresh account -> HOLD_INSTALLMENT_PLAN
        ev = client.post(
            "/v1/bnpl/evaluate",
            json={
                "borrower_id": "bor-api-1",
                "merchant_id": "merch-elec-1",
                "principal_amount": 850.0,
                "plan_type": "pay_in_4",
                "merchant_category": "electronics",
                "account_age_hours": 5.0,
                "credit_limit": 2000.0,
                "tenant_id": "tenant-bnpl",
            },
        )
        assert ev.status_code == 200
        body = ev.json()
        assert body["risk_level"] == "high"
        assert body["action"] == "hold_installment_plan"
        assert body["hold_id"] is not None
        assert body["case_id"] is not None
        aid = body["assessment_id"]
        hid = body["hold_id"]

        # 2. Get and list assessments
        get_a = client.get(f"/v1/bnpl/assessments/{aid}")
        assert get_a.status_code == 200
        assert get_a.json()["assessment_id"] == aid

        list_a = client.get("/v1/bnpl/assessments?tenant_id=tenant-bnpl&risk_level=high")
        assert list_a.status_code == 200
        assert list_a.json()["total_count"] == 1

        # 3. List and resolve installment hold
        list_h = client.get("/v1/bnpl/holds?status=active")
        assert list_h.status_code == 200
        assert list_h.json()["total_count"] == 1

        res = client.post(
            f"/v1/bnpl/holds/{hid}/resolve",
            json={
                "outcome": "confirmed_fpd_cancelled",
                "note": "Confirmed synthetic FPD borrower",
            },
        )
        assert res.status_code == 200
        assert res.json()["status"] == "confirmed_fpd_cancelled"

        # 4. Operational metrics & Prometheus /metrics
        met = client.get("/v1/bnpl/metrics?tenant_id=tenant-bnpl")
        assert met.status_code == 200
        assert met.json()["status"] == "operational"
        assert met.json()["total_assessments"] == 1
        assert met.json()["holds_by_status"]["confirmed_fpd_cancelled"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_bnpl_evaluations_total" in prom.text
        assert "fraud_bnpl_signals_total" in prom.text
        assert "fraud_bnpl_holds_total" in prom.text


def test_bnpl_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 400, 404, and 500 error branches on /v1/bnpl/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert client.get("/v1/bnpl/assessments/missing").status_code == 404
        assert (
            client.post(
                "/v1/bnpl/holds/missing/resolve",
                json={"outcome": "released"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/bnpl/holds/any/resolve",
                json={"outcome": "active"},
            ).status_code
            == 400
        )

        app.state.bnpl_engine = None
        assert (
            client.post(
                "/v1/bnpl/evaluate",
                json={"borrower_id": "b1", "merchant_id": "m1", "principal_amount": 100.0},
            ).status_code
            == 500
        )
        assert client.get("/v1/bnpl/assessments").status_code == 500
        assert client.get("/v1/bnpl/assessments/a1").status_code == 500
        assert client.get("/v1/bnpl/holds").status_code == 500
        assert (
            client.post(
                "/v1/bnpl/holds/h1/resolve",
                json={"outcome": "released"},
            ).status_code
            == 500
        )
        uninit = client.get("/v1/bnpl/metrics")
        assert uninit.status_code == 200
        assert uninit.json()["status"] == "uninitialized"


def test_automation_bridge_bnpl_correlation_api(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Validate /v1/automation/correlate-bnpl, live cascade, policy toggles, and metric."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Manual correlation via POST /v1/automation/correlate-bnpl
        corr = client.post(
            "/v1/automation/correlate-bnpl",
            json={
                "borrower_id": "borrower-bnpl-bridge-1",
                "merchant_id": "merch-elec-1",
                "principal_amount": 1500.0,
                "risk_score": 0.92,
                "tenant_id": "tenant-bnpl-bridge",
            },
        )
        assert corr.status_code == 200
        body = corr.json()
        assert body["action"] == "correlate_bnpl_fpd_ring"
        assert body["status"] == "executed"
        assert body["soar_execution_id"] is not None
        assert body["metadata"]["plan_hold_id"] is not None
        assert "bnpl_stacking_to_synthetic_fpd_ring" in body["metadata"]["patterns_detected"]

        # 2. Live BNPL application with prior FPD auto-correlates via EventBus
        app.state.bnpl_engine.store.mark_first_payment_default("borrower-bnpl-bridge-2")
        ev = client.post(
            "/v1/bnpl/evaluate",
            json={
                "borrower_id": "borrower-bnpl-bridge-2",
                "merchant_id": "merch-elec-2",
                "plan_type": "pay_in_4",
                "principal_amount": 1800.0,
                "credit_limit": 2000.0,
                "merchant_category": "electronics",
                "account_age_hours": 2.0,
                "tenant_id": "tenant-bnpl-bridge",
            },
        )
        assert ev.status_code == 200
        assert ev.json()["hold_id"] is not None

        disps = client.get(
            "/v1/automation/dispatches?entity_id=borrower-bnpl-bridge-2"
            "&action=correlate_bnpl_fpd_ring"
        )
        assert disps.status_code == 200
        assert len(disps.json()) >= 1

        # 3. Status reports bnpl_correlations_count and policy toggles round-trip
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["bnpl_correlations_count"] >= 2

        pol = client.post(
            "/v1/automation/policy",
            json={
                "auto_forward_bnpl_signals": False,
                "auto_hold_bnpl_plans": False,
            },
        )
        assert pol.status_code == 200
        assert pol.json()["policy"]["auto_forward_bnpl_signals"] is False
        assert pol.json()["policy"]["auto_hold_bnpl_plans"] is False

        # 4. Prometheus metric recorded
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "fraud_automation_bridge_bnpl_correlations_total" in metrics.text

        # 5. Uninitialized bridge returns 500
        app.state.automation_bridge = None
        err = client.post(
            "/v1/automation/correlate-bnpl",
            json={"borrower_id": "b-missing"},
        )
        assert err.status_code == 500


def test_gift_card_api_end_to_end_and_metrics(api_context: tuple[Path, Any, Path]) -> None:
    """Validate /v1/gift-cards/* evaluation, freezes, resolution, metrics, and Prometheus."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. High-value mismatched recipient on new account -> FREEZE_CARD
        ev = client.post(
            "/v1/gift-cards/evaluate",
            json={
                "account_id": "gc-api-1",
                "card_id": "card-api-1",
                "merchant_id": "merch-gc-1",
                "amount": 500.0,
                "action_type": "purchase",
                "card_type": "digital_egift",
                "purchaser_email": "buyer@good.org",
                "recipient_email": "drain@burner.xyz",
                "account_age_hours": 2.0,
                "tenant_id": "tenant-gc",
            },
        )
        assert ev.status_code == 200
        body = ev.json()
        assert body["risk_level"] == "high"
        assert body["defense_action"] == "freeze_card"
        assert body["freeze_id"] is not None
        assert body["case_id"] is not None
        fid = body["freeze_id"]

        # 2. List assessments and freezes
        list_a = client.get("/v1/gift-cards/assessments?tenant_id=tenant-gc&risk_level=high")
        assert list_a.status_code == 200
        assert list_a.json()["total"] == 1

        list_f = client.get("/v1/gift-cards/freezes?status=active")
        assert list_f.status_code == 200
        assert list_f.json()["total"] == 1

        # 3. Resolve freeze
        res = client.post(
            f"/v1/gift-cards/freezes/{fid}/resolve",
            json={
                "outcome": "confirmed_fraud_revoked",
                "note": "Confirmed gift-card laundering",
            },
        )
        assert res.status_code == 200
        assert res.json()["status"] == "confirmed_fraud_revoked"

        # 4. Summary & Prometheus metrics
        met = client.get("/v1/gift-cards/metrics?tenant_id=tenant-gc")
        assert met.status_code == 200
        assert met.json()["status"] == "operational"
        assert met.json()["total_assessments"] == 1
        assert met.json()["freezes_by_status"]["confirmed_fraud_revoked"] == 1

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_gift_card_evaluations_total" in prom.text
        assert "fraud_gift_card_signals_total" in prom.text
        assert "fraud_gift_card_freezes_total" in prom.text


def test_gift_card_api_error_branches(api_context: tuple[Path, Any, Path]) -> None:
    """Validate 400, 404, and 500 error branches on /v1/gift-cards/* endpoints."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        assert (
            client.post(
                "/v1/gift-cards/freezes/missing/resolve",
                json={"outcome": "released"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/gift-cards/freezes/any/resolve",
                json={"outcome": "active"},
            ).status_code
            == 400
        )

        app.state.gift_card_engine = None
        assert (
            client.post(
                "/v1/gift-cards/evaluate",
                json={
                    "account_id": "a1",
                    "card_id": "c1",
                    "merchant_id": "m1",
                    "amount": 50.0,
                },
            ).status_code
            == 500
        )
        assert client.get("/v1/gift-cards/assessments").status_code == 500
        assert client.get("/v1/gift-cards/freezes").status_code == 500
        assert (
            client.post(
                "/v1/gift-cards/freezes/f1/resolve",
                json={"outcome": "released"},
            ).status_code
            == 500
        )
        uninit = client.get("/v1/gift-cards/metrics")
        assert uninit.status_code == 200
        assert uninit.json()["status"] == "uninitialized"


def test_automation_bridge_gift_card_correlation_api(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Validate /v1/automation/correlate-gift-card, live cascade, policy toggles, and metric."""
    _, model, _ = api_context
    app = create_app(model=model)

    with TestClient(app) as client:
        # 1. Manual correlation via POST /v1/automation/correlate-gift-card
        corr = client.post(
            "/v1/automation/correlate-gift-card",
            json={
                "account_id": "acct-gc-bridge-1",
                "card_id": "card-gc-bridge-1",
                "merchant_id": "merch-egift-1",
                "amount": 1200.0,
                "risk_score": 0.92,
                "tenant_id": "tenant-gc-bridge",
            },
        )
        assert corr.status_code == 200
        body = corr.json()
        assert body["action"] == "correlate_gift_card_cashout_ring"
        assert body["status"] == "executed"
        assert body["soar_execution_id"] is not None
        assert body["metadata"]["freeze_id"] is not None
        assert "gift_card_to_mule_cashout_ring" in body["metadata"]["patterns_detected"]

        # 2. Live gift-card event with prior fraud flag auto-correlates via EventBus
        app.state.gift_card_engine.store.mark_fraud_identifier("acct-gc-bridge-2")
        ev = client.post(
            "/v1/gift-cards/evaluate",
            json={
                "account_id": "acct-gc-bridge-2",
                "card_id": "card-gc-bridge-2",
                "merchant_id": "merch-egift-2",
                "action_type": "purchase",
                "card_type": "digital_egift",
                "amount": 1500.0,
                "quantity": 10,
                "purchaser_email": "buyer@example.com",
                "recipient_email": "cashout@throwaway.test",
                "account_age_hours": 1.5,
                "tenant_id": "tenant-gc-bridge",
            },
        )
        assert ev.status_code == 200
        assert ev.json()["freeze_id"] is not None

        disps = client.get(
            "/v1/automation/dispatches?entity_id=acct-gc-bridge-2"
            "&action=correlate_gift_card_cashout_ring"
        )
        assert disps.status_code == 200
        assert len(disps.json()) >= 1

        # 3. Status reports gift_card_correlations_count and policy toggles round-trip
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["gift_card_correlations_count"] >= 2

        pol = client.post(
            "/v1/automation/policy",
            json={
                "auto_forward_gift_card_signals": False,
                "auto_freeze_gift_cards": False,
            },
        )
        assert pol.status_code == 200
        assert pol.json()["policy"]["auto_forward_gift_card_signals"] is False
        assert pol.json()["policy"]["auto_freeze_gift_cards"] is False

        # 4. Prometheus metric recorded
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "fraud_automation_bridge_gift_card_correlations_total" in metrics.text

        # 5. Uninitialized bridge returns 500
        app.state.automation_bridge = None
        err = client.post(
            "/v1/automation/correlate-gift-card",
            json={"account_id": "a-missing"},
        )
        assert err.status_code == 500


def test_refund_endpoints_end_to_end(api_context: tuple[Path, Any, Path]) -> None:
    _, model, _ = api_context
    app = create_app(model=model)
    with TestClient(app) as client:
        # 1. Low-risk refund allowed
        low = client.post(
            "/v1/refunds/evaluate",
            json={
                "account_id": "acct-rf-ok",
                "order_id": "ord-rf-ok",
                "merchant_id": "merch-rf-1",
                "refund_amount": 25.0,
                "original_purchase_amount": 100.0,
                "action_type": "partial_refund",
                "refund_method": "original_card",
                "tenant_id": "tenant-rf",
            },
        )
        assert low.status_code == 200
        assert low.json()["risk_level"] == "low"
        assert low.json()["defense_action"] == "allow"
        assert low.json()["hold_id"] is None

        # 2. High/critical ghost refund with mismatched card triggers hold + case
        high = client.post(
            "/v1/refunds/evaluate",
            json={
                "account_id": "acct-rf-bad",
                "order_id": "ord-rf-bad",
                "merchant_id": "merch-rf-1",
                "refund_amount": 250.0,
                "original_purchase_amount": 250.0,
                "action_type": "full_refund",
                "refund_method": "different_card",
                "original_card_fingerprint": "fp_a",
                "payout_card_fingerprint": "fp_b",
                "receipt_verified": False,
                "item_returned": False,
                "tenant_id": "tenant-rf",
            },
        )
        assert high.status_code == 200
        high_body = high.json()
        assert high_body["risk_level"] == "critical"
        assert high_body["hold_id"] is not None
        assert high_body["case_id"] is not None
        hold_id = high_body["hold_id"]

        # 3. List assessments and holds
        assessments = client.get("/v1/refunds/assessments?tenant_id=tenant-rf")
        assert assessments.status_code == 200
        assert assessments.json()["total"] == 2

        holds = client.get("/v1/refunds/holds?tenant_id=tenant-rf&status=active")
        assert holds.status_code == 200
        assert holds.json()["total"] == 1

        # 4. Resolve hold (404, 400, 200)
        assert (
            client.post(
                "/v1/refunds/holds/rfh_missing/resolve",
                json={"outcome": "released"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/v1/refunds/holds/{hold_id}/resolve",
                json={"outcome": "active"},
            ).status_code
            == 400
        )
        resolved = client.post(
            f"/v1/refunds/holds/{hold_id}/resolve",
            json={"outcome": "confirmed_fraud_denied", "note": "Phantom refund confirmed"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["status"] == "confirmed_fraud_denied"

        # 5. Summary metrics & Prometheus counters
        summary = client.get("/v1/refunds/metrics?tenant_id=tenant-rf")
        assert summary.status_code == 200
        assert summary.json()["status"] == "operational"
        assert summary.json()["total_assessments"] == 2
        assert summary.json()["total_holds"] == 1
        assert summary.json()["active_holds"] == 0

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_refund_evaluations_total" in prom.text
        assert "fraud_refund_signals_total" in prom.text
        assert "fraud_refund_holds_total" in prom.text

        # 6. Uninitialized engine branches
        app.state.refund_engine = None
        assert (
            client.post(
                "/v1/refunds/evaluate",
                json={
                    "account_id": "a",
                    "order_id": "o",
                    "merchant_id": "m",
                    "refund_amount": 10.0,
                },
            ).status_code
            == 500
        )
        assert client.get("/v1/refunds/assessments").status_code == 500
        assert client.get("/v1/refunds/holds").status_code == 500
        assert (
            client.post(
                f"/v1/refunds/holds/{hold_id}/resolve",
                json={"outcome": "released"},
            ).status_code
            == 500
        )
        uninit_metrics = client.get("/v1/refunds/metrics")
        assert uninit_metrics.status_code == 200
        assert uninit_metrics.json()["status"] == "uninitialized"


def test_automation_bridge_refund_correlation_api(
    api_context: tuple[Path, Any, Path],
) -> None:
    """Validate /v1/automation/correlate-refund, live cascade, policy toggles, and metric."""
    _, model, _ = api_context
    app = create_app(model=model)
    with TestClient(app) as client:
        # 1. Manual correlation creates protective refund hold, Orchestrator pattern, and SOAR
        res = client.post(
            "/v1/automation/correlate-refund",
            json={
                "account_id": "acct-rf-bridge-1",
                "order_id": "ord-rf-bridge-1",
                "merchant_id": "merch-rf-1",
                "refund_amount": 320.0,
                "risk_score": 0.91,
                "tenant_id": "tenant-rf-bridge",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["action"] == "correlate_refund_abuse_ring"
        assert body["status"] == "executed"
        assert body["soar_execution_id"] is not None
        assert body["metadata"]["hold_id"] is not None
        assert "refund_to_first_party_abuse_ring" in body["metadata"]["patterns_detected"]

        # 2. Live refund event with prior fraud flag auto-correlates via EventBus
        app.state.refund_engine.store.mark_fraud_identifier("acct-rf-bridge-2")
        ev = client.post(
            "/v1/refunds/evaluate",
            json={
                "account_id": "acct-rf-bridge-2",
                "order_id": "ord-rf-bridge-2",
                "merchant_id": "merch-rf-2",
                "refund_amount": 450.0,
                "original_purchase_amount": 450.0,
                "refund_method": "different_card",
                "receipt_verified": False,
                "item_returned": False,
                "tenant_id": "tenant-rf-bridge",
            },
        )
        assert ev.status_code == 200
        assert ev.json()["hold_id"] is not None

        disps = client.get(
            "/v1/automation/dispatches?entity_id=acct-rf-bridge-2"
            "&action=correlate_refund_abuse_ring"
        )
        assert disps.status_code == 200
        assert len(disps.json()) >= 1

        # 3. Status reports refund_correlations_count and policy toggles round-trip
        st = client.get("/v1/automation/status")
        assert st.status_code == 200
        assert st.json()["refund_correlations_count"] >= 2

        pol = client.post(
            "/v1/automation/policy",
            json={
                "auto_forward_refund_signals": False,
                "auto_hold_refunds": False,
            },
        )
        assert pol.status_code == 200
        assert pol.json()["policy"]["auto_forward_refund_signals"] is False
        assert pol.json()["policy"]["auto_hold_refunds"] is False

        # 4. Prometheus metric recorded
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "fraud_automation_bridge_refund_correlations_total" in metrics.text

        # 5. Uninitialized bridge returns 500
        app.state.automation_bridge = None
        err = client.post(
            "/v1/automation/correlate-refund",
            json={"account_id": "a-missing"},
        )
        assert err.status_code == 500


def test_subscription_endpoints_end_to_end(api_context: tuple[Path, Any, Path]) -> None:
    _, model, _ = api_context
    app = create_app(model=model)
    with TestClient(app) as client:
        # 1. Low-risk paid signup allowed
        low = client.post(
            "/v1/subscriptions/evaluate",
            json={
                "account_id": "acct-sub-ok",
                "subscription_id": "sub-ok",
                "merchant_id": "merch-sub-1",
                "amount": 29.0,
                "action_type": "paid_signup",
                "plan_tier": "pro",
                "tenant_id": "tenant-sub",
            },
        )
        assert low.status_code == 200
        assert low.json()["risk_level"] == "low"
        assert low.json()["defense_action"] == "allow"
        assert low.json()["freeze_id"] is None

        # 2. Critical trial abuse with prior flag triggers freeze + case
        high = client.post(
            "/v1/subscriptions/evaluate",
            json={
                "account_id": "acct-sub-bad",
                "subscription_id": "sub-bad",
                "merchant_id": "merch-sub-1",
                "amount": 99.0,
                "action_type": "trial_signup",
                "plan_tier": "free_trial",
                "is_virtual_or_prepaid_card": True,
                "prior_abuse_flag": True,
                "tenant_id": "tenant-sub",
            },
        )
        assert high.status_code == 200
        high_body = high.json()
        assert high_body["risk_level"] == "critical"
        assert high_body["freeze_id"] is not None
        assert high_body["case_id"] is not None
        freeze_id = high_body["freeze_id"]

        # 3. List assessments and freezes
        assessments = client.get("/v1/subscriptions/assessments?tenant_id=tenant-sub")
        assert assessments.status_code == 200
        assert assessments.json()["total"] == 2

        freezes = client.get("/v1/subscriptions/freezes?tenant_id=tenant-sub&status=active")
        assert freezes.status_code == 200
        assert freezes.json()["total"] == 1

        # 4. Resolve freeze (404, 400, 200)
        assert (
            client.post(
                "/v1/subscriptions/freezes/subf_missing/resolve",
                json={"outcome": "released"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/v1/subscriptions/freezes/{freeze_id}/resolve",
                json={"outcome": "active"},
            ).status_code
            == 400
        )
        resolved = client.post(
            f"/v1/subscriptions/freezes/{freeze_id}/resolve",
            json={"outcome": "confirmed_abuse_revoked", "note": "Trial farm confirmed"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["status"] == "confirmed_abuse_revoked"

        # 5. Summary metrics & Prometheus counters
        summary = client.get("/v1/subscriptions/metrics?tenant_id=tenant-sub")
        assert summary.status_code == 200
        assert summary.json()["status"] == "operational"
        assert summary.json()["total_assessments"] == 2
        assert summary.json()["total_freezes"] == 1
        assert summary.json()["active_freezes"] == 0

        prom = client.get("/metrics")
        assert prom.status_code == 200
        assert "fraud_subscription_evaluations_total" in prom.text
        assert "fraud_subscription_signals_total" in prom.text
        assert "fraud_subscription_freezes_total" in prom.text

        # 6. Uninitialized engine branches
        app.state.subscription_engine = None
        assert (
            client.post(
                "/v1/subscriptions/evaluate",
                json={
                    "account_id": "a",
                    "subscription_id": "s",
                    "merchant_id": "m",
                    "amount": 10.0,
                },
            ).status_code
            == 500
        )
        assert client.get("/v1/subscriptions/assessments").status_code == 500
        assert client.get("/v1/subscriptions/freezes").status_code == 500
        assert (
            client.post(
                f"/v1/subscriptions/freezes/{freeze_id}/resolve",
                json={"outcome": "released"},
            ).status_code
            == 500
        )
        uninit = client.get("/v1/subscriptions/metrics")
        assert uninit.status_code == 200
        assert uninit.json()["status"] == "uninitialized"
