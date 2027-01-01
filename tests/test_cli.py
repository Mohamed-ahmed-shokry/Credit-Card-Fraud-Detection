from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import joblib
import pandas as pd
import pytest
from typer.testing import CliRunner

from fraud_detection import __version__
from fraud_detection.cli import _git_info, _resolve_report_costs, app
from fraud_detection.data import (
    DEFAULT_TARGET,
    generate_synthetic_data,
    validate_frame,
)
from fraud_detection.features import (
    FeatureDefinition,
    FeatureSnapshot,
    FeatureType,
    FeatureView,
    FileFeatureStore,
)
from fraud_detection.model import (
    MANIFEST_FILENAME,
    METADATA_FILENAME,
    MODEL_FILENAME,
    CalibrationMethod,
    EstimatorType,
    FraudModel,
    ModelArtifactError,
    TrainingConfig,
    load_model,
    save_model,
    train_model,
    verify_attestation,
)
from fraud_detection.recalibration import CalibrationDiagnostics
from fraud_detection.rules import (
    DecisionRule,
    RuleAction,
    RuleCondition,
    RuleOperator,
    RulePrecedence,
    RuleSet,
)
from fraud_detection.signing import write_keypair
from fraud_detection.velocity import VelocityConfig, VelocityWindow

runner = CliRunner()


@pytest.fixture(scope="module")
def trained_model() -> FraudModel:
    dataset = validate_frame(generate_synthetic_data(rows=300, random_state=3))
    return train_model(dataset)


@pytest.fixture(scope="module")
def trained_artifact(tmp_path_factory: pytest.TempPathFactory, trained_model: FraudModel) -> Path:
    artifact_directory = tmp_path_factory.mktemp("artifact")
    save_model(trained_model, artifact_directory)
    return artifact_directory


def test_export_edge_command_validates_and_protects_output(tmp_path: Path) -> None:
    dataset = validate_frame(generate_synthetic_data(rows=500, random_state=11))
    model = train_model(
        dataset,
        config=TrainingConfig(calibration_method=CalibrationMethod.NONE),
    )
    artifact_path = tmp_path / "artifact"
    save_model(model, artifact_path)
    validation_path = tmp_path / "validation.csv"
    validation = dataset.features.copy()
    validation[DEFAULT_TARGET] = dataset.target
    validation.to_csv(validation_path, index=False)
    edge_path = tmp_path / "edge-model.json"

    exported = runner.invoke(
        app,
        [
            "export-edge",
            str(artifact_path),
            "--output",
            str(edge_path),
            "--validation-data",
            str(validation_path),
        ],
    )

    assert exported.exit_code == 0, exported.output
    summary = json.loads(exported.stdout)
    assert summary["quantization_bits"] == 8
    assert summary["validation"]["rows"] == 500
    payload = json.loads(edge_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["validation"]["max_absolute_probability_error"] <= 0.01

    protected = runner.invoke(
        app,
        ["export-edge", str(artifact_path), "--output", str(edge_path)],
    )
    assert protected.exit_code == 2
    assert "Pass --overwrite" in protected.stderr


def test_export_edge_command_rejects_calibrated_artifact(
    trained_artifact: Path,
    tmp_path: Path,
) -> None:
    result = runner.invoke(
        app,
        ["export-edge", str(trained_artifact), "--output", str(tmp_path / "edge.json")],
    )

    assert result.exit_code == 2
    assert "calibration_method='none'" in result.stderr


def test_version_flag_prints_installed_version_and_exits() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_path = tmp_path / "transactions.csv"
    artifact_path = tmp_path / "artifact"
    predictions_path = tmp_path / "predictions.csv"
    drift_path = tmp_path / "reports" / "drift.json"

    generated = runner.invoke(
        app,
        [
            "generate-data",
            "--output",
            str(data_path),
            "--rows",
            "800",
            "--fraud-rate",
            "0.08",
            "--seed",
            "9",
        ],
    )
    assert generated.exit_code == 0, generated.output
    generated_summary = json.loads(generated.stdout)
    assert generated_summary["rows"] == 800
    assert data_path.is_file()

    artifact_path.mkdir()
    trained = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(artifact_path),
            "--seed",
            "9",
            "--threshold-strategy",
            "cost",
            "--false-negative-cost",
            "20",
            "--calibration-method",
            "sigmoid",
            "--calibration-folds",
            "4",
            "--split-strategy",
            "temporal",
        ],
    )
    assert trained.exit_code == 0, trained.output
    training_summary = json.loads(trained.stdout)
    assert training_summary["test_metrics"]["roc_auc"] > 0.7
    assert (artifact_path / MODEL_FILENAME).is_file()
    assert (artifact_path / METADATA_FILENAME).is_file()
    metadata = json.loads((artifact_path / METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["training_config"]["threshold_strategy"] == "cost"
    assert metadata["training_config"]["false_negative_cost"] == 20
    assert metadata["calibration"] == {"method": "sigmoid", "folds": 4, "jobs": 1}
    assert metadata["training_config"]["split_strategy"] == "temporal"
    assert len(metadata["lineage"]["git_commit"]) == 40
    assert metadata["lineage"]["git_repository"]
    assert (
        metadata["split_time_ranges"]["train"]["maximum"]
        <= metadata["split_time_ranges"]["validation"]["minimum"]
    )

    inspected = runner.invoke(app, ["inspect", str(artifact_path)])
    assert inspected.exit_code == 0, inspected.output
    assert json.loads(inspected.stdout)["row_count"] == 800

    explained = runner.invoke(app, ["explain", str(artifact_path), "--top", "5"])
    assert explained.exit_code == 0, explained.output
    explanation = json.loads(explained.stdout)
    assert len(explanation["effects"]) == 5
    assert [effect["rank"] for effect in explanation["effects"]] == [1, 2, 3, 4, 5]

    drifted = runner.invoke(
        app,
        [
            "drift",
            str(artifact_path),
            str(data_path),
            "--output",
            str(drift_path),
        ],
    )
    assert drifted.exit_code == 0, drifted.output
    drift_summary = json.loads(drifted.stdout)
    assert drift_summary["rows"] == 800
    assert len(drift_summary["features"]) == 30
    assert json.loads(drift_path.read_text(encoding="utf-8")) == drift_summary

    drifted_without_output = runner.invoke(app, ["drift", str(artifact_path), str(data_path)])
    assert drifted_without_output.exit_code == 0, drifted_without_output.output
    assert json.loads(drifted_without_output.stdout) == drift_summary

    predicted = runner.invoke(
        app,
        [
            "predict",
            str(artifact_path),
            str(data_path),
            "--output",
            str(predictions_path),
        ],
    )
    assert predicted.exit_code == 0, predicted.output
    prediction_summary = json.loads(predicted.stdout)
    assert prediction_summary["rows"] == 800
    scored = pd.read_csv(predictions_path)
    assert {"fraud_probability", "is_fraud"}.issubset(scored.columns)

    server_call: dict[str, Any] = {}

    def fake_run(application: object, *, host: str, port: int) -> None:
        server_call.update(application=application, host=host, port=port)

    monkeypatch.setattr("fraud_detection.cli.uvicorn.run", fake_run)
    served = runner.invoke(
        app,
        ["serve", str(artifact_path), "--host", "0.0.0.0", "--port", "9000"],
    )
    assert served.exit_code == 0, served.output
    assert server_call["host"] == "0.0.0.0"
    assert server_call["port"] == 9000

    protected = runner.invoke(
        app,
        ["train", str(data_path), "--output", str(artifact_path)],
    )
    assert protected.exit_code == 2
    assert "Pass --overwrite" in protected.stderr


def test_serve_passes_middleware_options_to_create_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_path = tmp_path / "artifact"
    artifact_path.mkdir()
    created: dict[str, Any] = {}

    def fake_load_model(_path: Path | str) -> object:
        return object()

    def fake_create_app(**kwargs: Any) -> object:
        created.update(kwargs)
        return object()

    def fake_run(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr("fraud_detection.cli.load_model", fake_load_model)
    monkeypatch.setattr("fraud_detection.api.create_app", fake_create_app)
    monkeypatch.setattr("fraud_detection.cli.uvicorn.run", fake_run)

    served = runner.invoke(
        app,
        [
            "serve",
            str(artifact_path),
            "--api-key",
            "key-one",
            "--api-key",
            "key-two",
            "--rate-limit-requests",
            "25",
            "--rate-limit-window-seconds",
            "15",
            "--max-concurrent-scoring",
            "4",
        ],
    )

    assert served.exit_code == 0, served.output
    assert created["api_keys"] == ["key-one", "key-two"]
    assert created["rate_limit_requests"] == 25
    assert created["rate_limit_window_seconds"] == 15.0
    assert created["max_concurrent_scoring"] == 4


def test_train_and_explain_support_random_forest_estimator(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    artifact_path = tmp_path / "artifact"
    generate_synthetic_data(rows=800, fraud_rate=0.08, random_state=5).to_csv(
        data_path, index=False
    )

    trained = runner.invoke(
        app,
        ["train", str(data_path), "--output", str(artifact_path), "--estimator", "random_forest"],
    )
    assert trained.exit_code == 0, trained.output
    training_summary = json.loads(trained.stdout)
    assert training_summary["estimator"] == "CalibratedClassifierCV(RandomForestClassifier)"

    explained = runner.invoke(app, ["explain", str(artifact_path), "--top", "3"])
    assert explained.exit_code == 0, explained.output
    effects = json.loads(explained.stdout)["effects"]
    assert all(effect["method"] == "feature_importance" for effect in effects)
    assert all(effect["direction"] is None for effect in effects)


def test_train_and_explain_support_hist_gradient_boosting_estimator(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    artifact_path = tmp_path / "artifact"
    generate_synthetic_data(rows=800, fraud_rate=0.08, random_state=5).to_csv(
        data_path, index=False
    )

    trained = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(artifact_path),
            "--estimator",
            "hist_gradient_boosting",
        ],
    )
    assert trained.exit_code == 0, trained.output
    training_summary = json.loads(trained.stdout)
    assert training_summary["estimator"] == "CalibratedClassifierCV(HistGradientBoostingClassifier)"

    explained = runner.invoke(app, ["explain", str(artifact_path), "--top", "3"])
    assert explained.exit_code == 0, explained.output
    effects = json.loads(explained.stdout)["effects"]
    assert all(effect["method"] == "permutation_importance" for effect in effects)
    assert all(effect["direction"] is None for effect in effects)


def test_train_honors_tree_hyperparameters(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    artifact_path = tmp_path / "artifact"
    generate_synthetic_data(rows=600, fraud_rate=0.1, random_state=18).to_csv(
        data_path, index=False
    )

    trained = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(artifact_path),
            "--estimator",
            "random_forest",
            "--n-estimators",
            "10",
            "--max-depth",
            "3",
            "--calibration-method",
            "none",
        ],
    )

    assert trained.exit_code == 0, trained.output
    metadata = json.loads((artifact_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["training_config"]["n_estimators"] == 10
    assert metadata["training_config"]["max_depth"] == 3


def test_compare_defaults_to_every_estimator_on_the_same_split(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=1200, fraud_rate=0.08, random_state=6).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(app, ["compare", str(data_path)])

    assert compared.exit_code == 0, compared.output
    results = json.loads(compared.stdout)["results"]
    assert {result["estimator"] for result in results} == {
        "CalibratedClassifierCV(LogisticRegression)",
        "CalibratedClassifierCV(RandomForestClassifier)",
        "CalibratedClassifierCV(HistGradientBoostingClassifier)",
    }
    actual_positives = {
        result["test_metrics"]["true_positives"] + result["test_metrics"]["false_negatives"]
        for result in results
    }
    actual_negatives = {
        result["test_metrics"]["true_negatives"] + result["test_metrics"]["false_positives"]
        for result in results
    }
    assert len(actual_positives) == 1, "every estimator must see the same test split"
    assert len(actual_negatives) == 1, "every estimator must see the same test split"


def test_compare_reports_dataset_errors(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=300, fraud_rate=0.1, random_state=8).to_csv(data_path, index=False)

    result = runner.invoke(app, ["compare", str(data_path), "--target", "missing_column"])

    assert result.exit_code == 2
    assert "missing_column" in result.stderr


def test_compare_supports_selecting_specific_estimators(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=7).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        ["compare", str(data_path), "--estimator", "logistic_regression"],
    )

    assert compared.exit_code == 0, compared.output
    results = json.loads(compared.stdout)["results"]
    assert len(results) == 1
    assert results[0]["estimator"] == "CalibratedClassifierCV(LogisticRegression)"


def test_compare_supports_hyperparameter_sweep_logistic_regression(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=800, fraud_rate=0.08, random_state=9).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--param-name",
            "regularization",
            "--param-values",
            "0.1,1.0,10.0",
        ],
    )

    assert compared.exit_code == 0, compared.output
    results = json.loads(compared.stdout)["results"]
    assert len(results) == 3
    for result in results:
        assert result["estimator"] == "CalibratedClassifierCV(LogisticRegression)"
        assert "hyperparameter" in result
        assert "regularization" in result["hyperparameter"]


def test_compare_supports_hyperparameter_sweep_hist_gradient_boosting(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=800, fraud_rate=0.08, random_state=10).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "hist_gradient_boosting",
            "--param-name",
            "learning_rate",
            "--param-values",
            "0.01,0.1,0.2",
        ],
    )

    assert compared.exit_code == 0, compared.output
    results = json.loads(compared.stdout)["results"]
    assert len(results) == 3
    for result in results:
        assert result["estimator"] == "CalibratedClassifierCV(HistGradientBoostingClassifier)"
        assert "hyperparameter" in result
        assert "learning_rate" in result["hyperparameter"]


def test_compare_rejects_hyperparameter_sweep_with_multiple_estimators(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=11).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--estimator",
            "random_forest",
            "--param-name",
            "regularization",
            "--param-values",
            "0.1,1.0",
        ],
    )

    assert compared.exit_code == 2
    assert "requires exactly one estimator" in compared.stderr


def test_compare_rejects_hyperparameter_sweep_with_missing_param(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=12).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--param-name",
            "regularization",
        ],
    )

    assert compared.exit_code == 2
    assert "Both --param-name and --param-values must be provided" in compared.stderr


def test_compare_rejects_empty_hyperparameter_values(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=17).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--param-name",
            "regularization",
            "--param-values",
            " , ",
        ],
    )

    assert compared.exit_code == 2
    assert "at least one value" in compared.stderr


def test_compare_rejects_unknown_hyperparameter(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=13).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--param-name",
            "not_a_param",
            "--param-values",
            "1,2",
        ],
    )

    assert compared.exit_code == 2
    assert "Unknown hyperparameter" in compared.stderr


def test_compare_rejects_incompatible_hyperparameter(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=14).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "random_forest",
            "--param-name",
            "regularization",
            "--param-values",
            "0.1,1.0",
        ],
    )

    assert compared.exit_code == 2
    assert "does not apply to" in compared.stderr


def test_compare_rejects_invalid_hyperparameter_value(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.08, random_state=15).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--param-name",
            "regularization",
            "--param-values",
            "0.1,not_a_number",
        ],
    )

    assert compared.exit_code == 2
    assert "Invalid value" in compared.stderr


def test_compare_supports_hyperparameter_sweep_random_forest(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=800, fraud_rate=0.08, random_state=16).to_csv(
        data_path, index=False
    )

    compared = runner.invoke(
        app,
        [
            "compare",
            str(data_path),
            "--estimator",
            "random_forest",
            "--param-name",
            "n_estimators",
            "--param-values",
            "10,25",
        ],
    )

    assert compared.exit_code == 0, compared.output
    results = json.loads(compared.stdout)["results"]
    assert len(results) == 2
    for result in results:
        assert result["estimator"] == "CalibratedClassifierCV(RandomForestClassifier)"
        assert "hyperparameter" in result
        assert "n_estimators" in result["hyperparameter"]


def _save_model_missing_metadata_key(
    model: FraudModel,
    destination: Path,
    remove_key: str,
) -> Path:
    mutated = deepcopy(model)
    del mutated.metadata[remove_key]
    save_model(mutated, destination)
    return destination


def test_predict_protects_existing_output(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    output = tmp_path / "predictions.csv"
    data_path.write_text("x\n1\n", encoding="utf-8")
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(
        app,
        ["predict", str(trained_artifact), str(data_path), "--output", str(output)],
    )

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_explain_reports_missing_feature_effects(tmp_path: Path, trained_model: FraudModel) -> None:
    artifact = _save_model_missing_metadata_key(
        trained_model,
        tmp_path / "artifact",
        remove_key="feature_effects",
    )

    result = runner.invoke(app, ["explain", str(artifact)])

    assert result.exit_code == 2
    assert "does not contain feature effects" in result.stderr


def test_drift_reports_missing_reference_profile(tmp_path: Path, trained_model: FraudModel) -> None:
    artifact = _save_model_missing_metadata_key(
        trained_model,
        tmp_path / "artifact",
        remove_key="reference_profile",
    )
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=4).to_csv(data_path, index=False)

    result = runner.invoke(app, ["drift", str(artifact), str(data_path)])

    assert result.exit_code == 2
    assert "does not contain a reference profile" in result.stderr


def test_promote_reports_missing_reference_profile(
    tmp_path: Path, trained_model: FraudModel
) -> None:
    artifact = _save_model_missing_metadata_key(
        trained_model,
        tmp_path / "artifact",
        remove_key="reference_profile",
    )
    heldout_path = tmp_path / "heldout.csv"
    recent_path = tmp_path / "recent.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=86).to_csv(
        heldout_path, index=False
    )
    generate_synthetic_data(rows=200, random_state=87).to_csv(recent_path, index=False)

    result = runner.invoke(app, ["promote", str(artifact), str(heldout_path), str(recent_path)])

    assert result.exit_code == 2
    assert "does not contain a reference profile" in result.stderr


@pytest.mark.parametrize("command", ["inspect", "explain", "serve"])
def test_commands_report_invalid_artifact_errors(tmp_path: Path, command: str) -> None:
    empty_artifact = tmp_path / "empty_artifact"
    empty_artifact.mkdir()

    result = runner.invoke(app, [command, str(empty_artifact)])

    assert result.exit_code == 2
    assert "Error:" in result.stderr


def test_generate_data_protects_existing_file(tmp_path: Path) -> None:
    output = tmp_path / "existing.csv"
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(app, ["generate-data", "--output", str(output)])

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_generate_data_preserves_existing_file_when_atomic_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "existing.csv"
    output.write_text("keep me", encoding="utf-8")

    def fail_after_partial_write(
        _frame: pd.DataFrame,
        path: Path,
        *,
        index: bool,
    ) -> None:
        assert index is False
        path.write_text("partial output", encoding="utf-8")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_after_partial_write)

    result = runner.invoke(
        app,
        ["generate-data", "--output", str(output), "--overwrite"],
    )

    assert result.exit_code == 2
    assert "simulated disk failure" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.parametrize("command", ["predict", "drift"])
def test_predict_and_drift_report_empty_transactions_file(
    tmp_path: Path,
    trained_artifact: Path,
    command: str,
) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    result = runner.invoke(app, [command, str(trained_artifact), str(empty_csv)])

    assert result.exit_code == 2
    assert "No columns to parse from file" in result.stderr


def _shifted_transactions(rows: int = 200, random_state: int = 91) -> pd.DataFrame:
    frame = generate_synthetic_data(rows=rows, fraud_rate=0.1, random_state=random_state)
    shifted = frame.copy()
    shifted[frame.columns.drop(DEFAULT_TARGET)] += 10.0
    return shifted


def test_drift_fail_on_trips_on_shifted_data(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "recent.csv"
    _shifted_transactions().to_csv(data_path, index=False)

    tripped = runner.invoke(
        app, ["drift", str(trained_artifact), str(data_path), "--fail-on", "drifted"]
    )

    assert tripped.exit_code == 1
    assert json.loads(tripped.stdout)["overall_status"] == "drifted"
    assert "tripped" in tripped.stderr

    silent = runner.invoke(app, ["drift", str(trained_artifact), str(data_path)])

    assert silent.exit_code == 0
    assert json.loads(silent.stdout)["overall_status"] == "drifted"


def test_drift_fail_on_passes_on_stable_data(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "recent.csv"
    generate_synthetic_data(rows=300, random_state=3).to_csv(data_path, index=False)

    result = runner.invoke(
        app, ["drift", str(trained_artifact), str(data_path), "--fail-on", "drifted"]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["overall_status"] == "stable"


def test_drift_fail_on_rejects_unknown_level(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "recent.csv"
    generate_synthetic_data(rows=200, random_state=92).to_csv(data_path, index=False)

    result = runner.invoke(
        app, ["drift", str(trained_artifact), str(data_path), "--fail-on", "bogus"]
    )

    assert result.exit_code == 2
    assert "surveillance level" in result.stderr


def test_drift_protects_existing_report(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    data_path = tmp_path / "transactions.csv"
    output = tmp_path / "drift.json"
    model_path.write_bytes(b"placeholder")
    data_path.write_text("x\n1\n", encoding="utf-8")
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "drift",
            str(model_path),
            str(data_path),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_calibration_reports_reliability(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    report_path = tmp_path / "reports" / "calibration.json"
    generate_synthetic_data(rows=300, fraud_rate=0.1, random_state=11).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "calibration",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(report_path),
            "--bins",
            "5",
        ],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["rows"] == 300
    assert body["bins"] == 5
    assert len(body["detail"]) == 5
    assert 0.0 <= body["expected_calibration_error"] <= 1.0
    assert "model_version" in body
    assert json.loads(report_path.read_text(encoding="utf-8")) == body


def test_calibration_protects_existing_report(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    data_path = tmp_path / "transactions.csv"
    output = tmp_path / "calibration.json"
    model_path.write_bytes(b"placeholder")
    data_path.write_text("x\n1\n", encoding="utf-8")
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "calibration",
            str(model_path),
            str(data_path),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_calibration_reports_missing_label_column(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=12).to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        ["calibration", str(trained_artifact), str(data_path), "--target", "missing_column"],
    )

    assert result.exit_code == 2
    assert "missing_column" in result.stderr


def test_stability_reports_metric_spread(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=600, fraud_rate=0.1, random_state=31).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "stability",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--repeats",
            "2",
            "--seed",
            "7",
            "--calibration-method",
            "none",
        ],
    )

    assert result.exit_code == 0, result.output
    results = json.loads(result.stdout)["results"]
    assert len(results) == 1
    summary = results[0]
    assert summary["estimator"] == "LogisticRegression"
    assert summary["repeats"] == 2
    assert [run["seed"] for run in summary["runs"]] == [7, 8]
    expected_metrics = {
        "roc_auc",
        "average_precision",
        "brier_score",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
    }
    assert set(summary["test_metrics_mean"]) == expected_metrics
    assert set(summary["test_metrics_std"]) == expected_metrics
    assert all(value >= 0 for value in summary["test_metrics_std"].values())
    for run in summary["runs"]:
        assert set(run["test_metrics"]) >= expected_metrics


def test_stability_reports_dataset_errors(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=300, fraud_rate=0.1, random_state=32).to_csv(
        data_path, index=False
    )

    result = runner.invoke(app, ["stability", str(data_path), "--target", "missing_column"])

    assert result.exit_code == 2
    assert "missing_column" in result.stderr


def test_benchmark_reports_throughput(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    report_path = tmp_path / "reports" / "benchmark.json"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=21).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "benchmark",
            str(trained_artifact),
            str(data_path),
            "--batch-sizes",
            "2,4",
            "--repeat",
            "2",
            "--output",
            str(report_path),
        ],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["rows_available"] == 200
    assert body["repeat"] == 2
    assert [item["batch_size"] for item in body["results"]] == [2, 4]
    for item in body["results"]:
        assert item["median_ms"] > 0
        assert item["ms_per_transaction"] > 0
        assert item["transactions_per_second"] > 0
    assert json.loads(report_path.read_text(encoding="utf-8")) == body


@pytest.mark.parametrize("batch_sizes", ["0,4", "2,abc", " , ", "200000"])
def test_benchmark_rejects_invalid_batch_sizes(
    tmp_path: Path, trained_artifact: Path, batch_sizes: str
) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=22).to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        ["benchmark", str(trained_artifact), str(data_path), "--batch-sizes", batch_sizes],
    )

    assert result.exit_code == 2
    assert "batch" in result.stderr.lower()


def test_thresholds_reports_tradeoffs(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    report_path = tmp_path / "reports" / "thresholds.json"
    generate_synthetic_data(rows=300, fraud_rate=0.1, random_state=41).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "thresholds",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(report_path),
        ],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["rows"] == 300
    assert [row["threshold"] for row in body["detail"]] == [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ]
    assert body["model_threshold_metrics"]["threshold"] == body["model_threshold"]
    assert body["false_positive_cost"] == 1.0
    assert body["false_negative_cost"] == 10.0
    assert body["cost_policy"] == {
        "name": "default",
        "false_positive_cost": 1.0,
        "false_negative_cost": 10.0,
    }
    assert json.loads(report_path.read_text(encoding="utf-8")) == body


def test_thresholds_supports_custom_candidates_and_costs(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "thresholds",
            str(trained_artifact),
            str(data_path),
            "--thresholds",
            "0.8,0.2",
            "--false-positive-cost",
            "2",
            "--false-negative-cost",
            "5",
        ],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert [row["threshold"] for row in body["detail"]] == [0.2, 0.8]
    assert body["false_positive_cost"] == 2.0
    assert body["false_negative_cost"] == 5.0
    assert body["cost_policy"]["name"] == "custom"


def test_train_records_named_cost_policy(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    artifact_path = tmp_path / "artifact"
    generate_synthetic_data(rows=600, fraud_rate=0.1, random_state=61).to_csv(
        data_path, index=False
    )

    trained = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(artifact_path),
            "--cost-policy",
            "strict-recall",
            "--false-negative-cost",
            "25",
            "--calibration-method",
            "none",
        ],
    )

    assert trained.exit_code == 0, trained.output
    metadata = json.loads((artifact_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["training_config"]["cost_policy"] == "strict-recall"
    assert metadata["cost_policy"] == {
        "name": "strict-recall",
        "false_positive_cost": 1.0,
        "false_negative_cost": 25.0,
    }


@pytest.mark.parametrize(
    ("thresholds", "message"),
    [
        ("0.5", "between 2 and 20"),
        ("0.2,high", "every entry must be a number"),
        ("0.2,1.5", "between 0 and 1"),
    ],
)
def test_thresholds_rejects_invalid_candidates(
    tmp_path: Path, trained_artifact: Path, thresholds: str, message: str
) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=43).to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        ["thresholds", str(trained_artifact), str(data_path), "--thresholds", thresholds],
    )

    assert result.exit_code == 2
    assert message in result.stderr


def test_thresholds_reports_missing_label_column(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=44).to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        ["thresholds", str(trained_artifact), str(data_path), "--target", "missing_column"],
    )

    assert result.exit_code == 2
    assert "missing_column" in result.stderr


def test_thresholds_protects_existing_report(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    data_path = tmp_path / "transactions.csv"
    output = tmp_path / "thresholds.json"
    model_path.write_bytes(b"placeholder")
    data_path.write_text("x\n1\n", encoding="utf-8")
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "thresholds",
            str(model_path),
            str(data_path),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


class _StubModel:
    def __init__(self, metadata: object) -> None:
        self.metadata = metadata


def test_resolve_report_costs_prefers_overrides() -> None:
    model = _StubModel({"training_config": {"false_positive_cost": 3.0}})

    assert _resolve_report_costs(model, 2.0, None) == ("custom", 2.0, 10.0)


def test_resolve_report_costs_reads_named_policy() -> None:
    model = _StubModel(
        {
            "cost_policy": {
                "name": "strict-recall",
                "false_positive_cost": 1,
                "false_negative_cost": 25,
            }
        }
    )

    assert _resolve_report_costs(model, None, None) == ("strict-recall", 1.0, 25.0)


def test_resolve_report_costs_tolerates_null_metadata_blocks() -> None:
    model = _StubModel({"cost_policy": None, "training_config": None})

    assert _resolve_report_costs(model, None, None) == ("default", 1.0, 10.0)


def test_resolve_report_costs_falls_back_to_training_config() -> None:
    model = _StubModel({"training_config": {"false_positive_cost": 2, "false_negative_cost": 7}})

    assert _resolve_report_costs(model, None, None) == ("default", 2.0, 7.0)


@pytest.mark.parametrize(
    "metadata",
    [
        {"cost_policy": "oops"},
        {"cost_policy": {"name": " ", "false_positive_cost": 1}},
        "oops",
    ],
)
def test_resolve_report_costs_rejects_malformed_policy(metadata: object) -> None:
    with pytest.raises(ValueError, match="artifact"):
        _resolve_report_costs(_StubModel(metadata), None, None)


def test_resolve_report_costs_rejects_malformed_training_config() -> None:
    with pytest.raises(ValueError, match="training_config is invalid"):
        _resolve_report_costs(_StubModel({"training_config": "oops"}), None, None)

    with pytest.raises(ValueError, match="Invalid classification costs"):
        _resolve_report_costs(
            _StubModel({"training_config": {"false_positive_cost": "high"}}), None, None
        )


def test_rolling_reports_metric_spread_over_prefixes(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=800, fraud_rate=0.1, random_state=71).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "rolling",
            str(data_path),
            "--estimator",
            "logistic_regression",
            "--origins",
            "2",
            "--calibration-method",
            "none",
        ],
    )

    assert result.exit_code == 0, result.output
    results = json.loads(result.stdout)["results"]
    assert len(results) == 1
    summary = results[0]
    assert summary["estimator"] == "LogisticRegression"
    assert summary["origins"] == 2
    assert [run["origin"] for run in summary["runs"]] == [0, 1]
    assert [run["rows"] for run in summary["runs"]] == [600, 800]
    assert (
        summary["runs"][0]["test_time_range"]["maximum"]
        <= summary["runs"][1]["test_time_range"]["maximum"]
    )
    expected_metrics = {
        "roc_auc",
        "average_precision",
        "brier_score",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
    }
    assert set(summary["test_metrics_mean"]) == expected_metrics
    assert set(summary["test_metrics_std"]) == expected_metrics
    assert all(value >= 0 for value in summary["test_metrics_std"].values())


def test_rolling_requires_time_feature(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=500, fraud_rate=0.1, random_state=72).drop(columns="Time").to_csv(
        data_path, index=False
    )

    result = runner.invoke(app, ["rolling", str(data_path)])

    assert result.exit_code == 2
    assert "requires feature column" in result.stderr


def test_rolling_reports_dataset_errors(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=300, fraud_rate=0.1, random_state=73).to_csv(
        data_path, index=False
    )

    result = runner.invoke(app, ["rolling", str(data_path), "--target", "missing_column"])

    assert result.exit_code == 2
    assert "missing_column" in result.stderr


def test_promote_assembles_evidence_bundle(tmp_path: Path, trained_artifact: Path) -> None:
    heldout_path = tmp_path / "heldout.csv"
    recent_path = tmp_path / "recent.csv"
    bundle_path = tmp_path / "reports" / "promotion.json"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=81).to_csv(
        heldout_path, index=False
    )
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=82).to_csv(
        recent_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "promote",
            str(trained_artifact),
            str(heldout_path),
            str(recent_path),
            "--thresholds",
            "0.2,0.8",
            "--bins",
            "4",
            "--batch-sizes",
            "2",
            "--output",
            str(bundle_path),
        ],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert set(body) == {
        "model_version",
        "model",
        "calibration",
        "thresholds",
        "drift",
        "benchmark",
    }
    assert body["model"]["cost_policy"]["name"] == "default"
    assert len(body["calibration"]["detail"]) == 4
    assert [row["threshold"] for row in body["thresholds"]["detail"]] == [0.2, 0.8]
    assert body["drift"]["rows"] == 200
    assert [item["batch_size"] for item in body["benchmark"]["results"]] == [2]
    assert json.loads(bundle_path.read_text(encoding="utf-8")) == body


def test_promote_reports_missing_heldout_label(tmp_path: Path, trained_artifact: Path) -> None:
    heldout_path = tmp_path / "heldout.csv"
    recent_path = tmp_path / "recent.csv"
    generate_synthetic_data(rows=200, random_state=83).to_csv(heldout_path, index=False)
    generate_synthetic_data(rows=200, random_state=84).to_csv(recent_path, index=False)

    result = runner.invoke(
        app,
        [
            "promote",
            str(trained_artifact),
            str(heldout_path),
            str(recent_path),
            "--target",
            "missing_column",
        ],
    )

    assert result.exit_code == 2
    assert "missing_column" in result.stderr


def test_promote_reports_recent_schema_mismatch(tmp_path: Path, trained_artifact: Path) -> None:
    heldout_path = tmp_path / "heldout.csv"
    recent_path = tmp_path / "recent.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=85).to_csv(
        heldout_path, index=False
    )
    pd.DataFrame({"wrong": [1.0, 2.0]}).to_csv(recent_path, index=False)

    result = runner.invoke(
        app, ["promote", str(trained_artifact), str(heldout_path), str(recent_path)]
    )

    assert result.exit_code == 2
    assert "Input schema does not match" in result.stderr


def test_promote_protects_existing_bundle(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    heldout_path = tmp_path / "heldout.csv"
    recent_path = tmp_path / "recent.csv"
    output = tmp_path / "promotion.json"
    model_path.write_bytes(b"placeholder")
    heldout_path.write_text("x\n1\n", encoding="utf-8")
    recent_path.write_text("x\n1\n", encoding="utf-8")
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "promote",
            str(model_path),
            str(heldout_path),
            str(recent_path),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_benchmark_reports_without_output_file(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=25).to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        ["benchmark", str(trained_artifact), str(data_path), "--batch-sizes", "3"],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert [item["batch_size"] for item in body["results"]] == [3]


def test_benchmark_protects_existing_report(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    data_path = tmp_path / "transactions.csv"
    output = tmp_path / "benchmark.json"
    model_path.write_bytes(b"placeholder")
    data_path.write_text("x\n1\n", encoding="utf-8")
    output.write_text("keep me", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "benchmark",
            str(model_path),
            str(data_path),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 2
    assert "Pass --overwrite" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_benchmark_reports_write_failures(
    tmp_path: Path, trained_artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=23).to_csv(data_path, index=False)

    def fail_write(_content: str, _destination: Path) -> None:
        raise OSError("simulated disk failure")

    monkeypatch.setattr("fraud_detection.cli._atomic_write_text", fail_write)

    result = runner.invoke(
        app,
        [
            "benchmark",
            str(trained_artifact),
            str(data_path),
            "--batch-sizes",
            "2",
            "--output",
            str(tmp_path / "benchmark.json"),
        ],
    )

    assert result.exit_code == 2
    assert "simulated disk failure" in result.stderr


def test_calibration_reports_without_output_file(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=24).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app, ["calibration", str(trained_artifact), str(data_path), "--bins", "4"]
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["rows"] == 200
    assert len(body["detail"]) == 4


def test_train_reports_invalid_output_directory_without_replacing_file(
    tmp_path: Path,
) -> None:
    data_path = tmp_path / "transactions.csv"
    output = tmp_path / "model"
    output.write_text("keep me", encoding="utf-8")
    generated = runner.invoke(
        app,
        [
            "generate-data",
            "--output",
            str(data_path),
            "--rows",
            "300",
            "--fraud-rate",
            "0.1",
        ],
    )
    assert generated.exit_code == 0, generated.output

    result = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(output),
            "--overwrite",
            "--calibration-method",
            "none",
        ],
    )

    assert result.exit_code == 2
    assert "Error:" in result.stderr
    assert output.read_text(encoding="utf-8") == "keep me"


def test_predict_reports_schema_error(tmp_path: Path) -> None:
    data_path = tmp_path / "training.csv"
    artifact_path = tmp_path / "artifact"
    invalid_path = tmp_path / "invalid.csv"
    runner.invoke(
        app,
        [
            "generate-data",
            "--output",
            str(data_path),
            "--rows",
            "600",
            "--fraud-rate",
            "0.1",
        ],
    )
    trained = runner.invoke(app, ["train", str(data_path), "--output", str(artifact_path)])
    assert trained.exit_code == 0, trained.output
    pd.DataFrame({"wrong": [1.0]}).to_csv(invalid_path, index=False)

    result = runner.invoke(app, ["predict", str(artifact_path), str(invalid_path)])

    assert result.exit_code == 2
    assert "Input schema does not match" in result.stderr


def test_predict_supports_threshold_override(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=51).to_csv(
        data_path, index=False
    )

    baseline = runner.invoke(
        app,
        ["predict", str(trained_artifact), str(data_path), "--output", str(tmp_path / "b.csv")],
    )
    assert baseline.exit_code == 0, baseline.output
    baseline_summary = json.loads(baseline.stdout)
    assert baseline_summary["threshold_overridden"] is False
    assert baseline_summary["threshold"] == baseline_summary["model_threshold"]

    overridden = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(tmp_path / "o.csv"),
            "--threshold",
            "0.0",
        ],
    )
    assert overridden.exit_code == 0, overridden.output
    override_summary = json.loads(overridden.stdout)
    assert override_summary["threshold"] == 0.0
    assert override_summary["model_threshold"] == baseline_summary["model_threshold"]
    assert override_summary["threshold_overridden"] is True
    assert override_summary["flagged"] == override_summary["rows"]
    assert override_summary["flagged"] >= baseline_summary["flagged"]


def test_predict_rejects_invalid_threshold_override(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    data_path = tmp_path / "transactions.csv"
    model_path.write_bytes(b"placeholder")
    data_path.write_text("x\n1\n", encoding="utf-8")

    result = runner.invoke(
        app,
        ["predict", str(model_path), str(data_path), "--threshold", "1.5"],
    )

    assert result.exit_code == 2
    assert "between 0 and 1" in result.stderr


def test_predict_supports_local_explanation(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    artifact_path = tmp_path / "artifact"
    output_path = tmp_path / "predictions.csv"
    runner.invoke(
        app,
        [
            "generate-data",
            "--output",
            str(data_path),
            "--rows",
            "300",
            "--fraud-rate",
            "0.1",
            "--seed",
            "42",
        ],
    )
    trained = runner.invoke(
        app, ["train", str(data_path), "--output", str(artifact_path), "--seed", "42"]
    )
    assert trained.exit_code == 0, trained.output

    predicted = runner.invoke(
        app,
        [
            "predict",
            str(artifact_path),
            str(data_path),
            "--output",
            str(output_path),
            "--explain",
            "--explain-llm",
        ],
    )
    assert predicted.exit_code == 0, predicted.output

    scored = pd.read_csv(output_path)
    assert {"fraud_probability", "is_fraud"}.issubset(scored.columns)
    contrib_cols = [c for c in scored.columns if c.startswith("contrib_")]
    assert len(contrib_cols) == 30
    assert scored["llm_explanation"].str.contains("Top contributing factors:").all()


def test_model_card_prints_compact_view(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        ["model-card", str(trained_artifact)],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    # model_version is the first 12 chars of dataset_fingerprint
    assert body["model_version"] == body["dataset_fingerprint"][:12]
    assert body["estimator"] == "CalibratedClassifierCV(LogisticRegression)"
    assert "threshold" in body
    assert "model_version" in body
    assert "dataset_fingerprint" in body
    assert body["lineage"]["content_hash"]


def test_model_card_verbose(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    result = runner.invoke(app, ["model-card", str(trained_artifact), "--verbose"])

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert "model_version" in body
    assert "dataset_fingerprint" in body
    assert "estimator" in body
    assert "threshold" in body
    assert "artifact_version" in body
    assert "training_config" in body
    assert "cost_policy" in body
    assert "drift_thresholds" in body
    assert "splits" in body
    assert "split_time_ranges" in body
    assert "test_metrics" in body
    assert "validation_metrics" in body
    assert "cost_policy" in body
    assert "feature_count" in body
    assert "row_count" in body
    assert "fraud_count" in body
    assert "fraud_rate" in body
    assert "feature_effects" in body
    assert "scaler_mean" in body
    assert "scaler_scale" in body
    assert body["lineage"]["dataset_fingerprint"] == body["dataset_fingerprint"]


def test_model_card_with_git_info(
    tmp_path: Path, trained_artifact: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    def fake_run(cmd: Any, **_kwargs: Any) -> Any:

        class Result:
            returncode = 0
            stdout = "abc123\n"

        class Result2:
            returncode = 0
            stdout = "2024-01-01 12:00:00 Initial commit\n"

        if cmd[1] == "rev-parse":
            return Result()
        return Result2()

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = runner.invoke(
        app,
        [
            "model-card",
            str(trained_artifact),
            "--git-info",
        ],
    )

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert "git" in body
    assert body["git"]["commit"] == "abc123"
    assert body["git"]["last_commit"] == "2024-01-01 12:00:00 Initial commit"
    assert body["git"]["repository"] == "2024-01-01 12:00:00 Initial commit"


def test_model_card_without_git_info(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_path, index=False)

    result = runner.invoke(app, ["model-card", str(trained_artifact), "--no-git-info"])

    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert "git" not in body


def test_git_info_returns_empty_for_non_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    class Result:
        returncode = 128
        stdout = ""

    monkeypatch.setattr("fraud_detection.cli.subprocess.run", lambda *_args, **_kwargs: Result())

    assert _git_info() == {}


def test_git_info_omits_failed_optional_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class Result:
        def __init__(self, returncode: int, stdout: str) -> None:
            self.returncode = returncode
            self.stdout = stdout

    def fake_run(command: list[str], **_kwargs: object) -> Result:
        if command[1] == "rev-parse":
            return Result(0, "abc123\n")
        return Result(1, "")

    monkeypatch.setattr("fraud_detection.cli.subprocess.run", fake_run)

    assert _git_info() == {"commit": "abc123"}


def test_git_info_handles_unavailable_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_run(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr("fraud_detection.cli.subprocess.run", fail_run)

    assert _git_info() == {}


def test_model_card_reports_missing_metadata(tmp_path: Path, trained_model: FraudModel) -> None:
    artifact = tmp_path / "artifact"
    save_model(trained_model, artifact)
    metadata_path = artifact / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    del metadata["cost_policy"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    result = runner.invoke(app, ["model-card", str(artifact), "--verbose"])

    assert result.exit_code == 2
    assert "Artifact integrity check failed" in result.stderr


def test_train_cli_supports_temporal_gap(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=800, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )
    artifact_path = tmp_path / "artifact"

    result = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(artifact_path),
            "--split-strategy",
            "temporal",
            "--temporal-gap",
            "3600",
            "--calibration-method",
            "none",
        ],
    )

    assert result.exit_code == 0, result.output
    metadata = json.loads((artifact_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["training_config"]["temporal_gap"] == 3600.0
    assert metadata["split_time_ranges"]["temporal_gap"] == 3600.0
    assert metadata["split_time_ranges"]["gaps"]["train_to_validation"] >= 3600.0
    assert metadata["split_time_ranges"]["gaps"]["validation_to_test"] >= 3600.0


def test_rolling_cli_supports_temporal_gap(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    generate_synthetic_data(rows=800, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "rolling",
            str(data_path),
            "--origins",
            "2",
            "--temporal-gap",
            "1800",
            "--calibration-method",
            "none",
            "--estimator",
            "logistic_regression",
        ],
    )

    assert result.exit_code == 0, result.output
    results = json.loads(result.stdout)["results"]
    assert len(results) == 1


def test_validate_artifact_cli_success(tmp_path: Path, trained_model: FraudModel) -> None:
    artifact_path = tmp_path / "artifact"
    save_model(trained_model, artifact_path)

    result = runner.invoke(app, ["validate-artifact", str(artifact_path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["valid"] is True
    assert report["errors"] == []


def test_validate_artifact_cli_attestation_output(
    tmp_path: Path, trained_model: FraudModel
) -> None:
    artifact_path = tmp_path / "artifact"
    save_model(trained_model, artifact_path)
    att_path = tmp_path / "attestation.json"

    # Generate attestation with custom signer
    result = runner.invoke(
        app,
        [
            "validate-artifact",
            str(artifact_path),
            "--attestation-output",
            str(att_path),
            "--signer",
            "release-bot-v1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert att_path.is_file()

    # Verify content and digest
    is_valid, msg = verify_attestation(att_path)
    assert is_valid is True
    assert "successfully" in msg
    att = json.loads(att_path.read_text(encoding="utf-8"))
    assert att["verifier"]["signer"] == "release-bot-v1"
    assert att["status"] == "PASSED"

    # Test overwrite protection
    res_no_ow = runner.invoke(
        app,
        [
            "validate-artifact",
            str(artifact_path),
            "--attestation-output",
            str(att_path),
        ],
    )
    assert res_no_ow.exit_code == 2
    assert "already exists" in res_no_ow.output

    # Test overwrite permitted
    res_ow = runner.invoke(
        app,
        [
            "validate-artifact",
            str(artifact_path),
            "--attestation-output",
            str(att_path),
            "--overwrite",
            "--signer",
            "release-bot-v2",
        ],
    )
    assert res_ow.exit_code == 0, res_ow.output
    att2 = json.loads(att_path.read_text(encoding="utf-8"))
    assert att2["verifier"]["signer"] == "release-bot-v2"


def test_signed_attestation_cli_workflow_and_admission(
    tmp_path: Path,
    trained_model: FraudModel,
) -> None:
    private_key = tmp_path / "keys" / "private.pem"
    public_key = tmp_path / "keys" / "public.pem"
    second_private = tmp_path / "keys" / "second-private.pem"
    second_public = tmp_path / "keys" / "second-public.pem"
    bundle_path = tmp_path / "keys" / "trust-bundle.json"
    rotated_bundle_path = tmp_path / "keys" / "trust-bundle-rotated.json"
    artifact_path = tmp_path / "artifact"
    attestation_path = tmp_path / "attestation.json"
    unsigned_path = tmp_path / "unsigned.json"

    generated = runner.invoke(
        app,
        [
            "generate-signing-key",
            "--private-key",
            str(private_key),
            "--public-key",
            str(public_key),
        ],
    )
    assert generated.exit_code == 0, generated.output
    assert "PRIVATE KEY" not in generated.stdout
    assert private_key.is_file() and public_key.is_file()
    write_keypair(second_private, second_public)
    bundle_generated = runner.invoke(
        app,
        [
            "generate-trust-bundle",
            "--output",
            str(bundle_path),
            "--public-key",
            str(public_key),
        ],
    )
    assert bundle_generated.exit_code == 0, bundle_generated.output
    old_key_id = json.loads(bundle_generated.stdout)["active_key_ids"][0]

    signed_model = deepcopy(trained_model)
    signed_model.metadata["lineage"].update(
        {"git_commit": "a" * 40, "git_repository": "https://example.test/repo.git"}
    )
    save_model(signed_model, artifact_path)
    signed = runner.invoke(
        app,
        [
            "validate-artifact",
            str(artifact_path),
            "--strict",
            "--attestation-output",
            str(attestation_path),
            "--signing-key",
            str(private_key),
            "--signer",
            "release-key-1",
        ],
    )
    assert signed.exit_code == 0, signed.output
    assert "signature" in json.loads(attestation_path.read_text(encoding="utf-8"))

    verified = runner.invoke(
        app,
        ["verify-attestation", str(attestation_path), "--trust-bundle", str(bundle_path)],
    )
    assert verified.exit_code == 0, verified.output
    assert json.loads(verified.stdout)["valid"] is True

    rotated = runner.invoke(
        app,
        [
            "rotate-trust-bundle",
            str(bundle_path),
            "--output",
            str(rotated_bundle_path),
            "--add-public-key",
            str(second_public),
            "--revoke-key-id",
            old_key_id,
        ],
    )
    assert rotated.exit_code == 0, rotated.output
    revoked_result = runner.invoke(
        app,
        ["verify-attestation", str(attestation_path), "--trust-bundle", str(rotated_bundle_path)],
    )
    assert revoked_result.exit_code == 1
    assert json.loads(revoked_result.stdout)["signature"]["key_status"] == "revoked"

    wrong_key = runner.invoke(
        app, ["verify-attestation", str(attestation_path), str(second_public)]
    )
    assert wrong_key.exit_code == 1
    assert json.loads(wrong_key.stdout)["valid"] is False

    tampered = json.loads(attestation_path.read_text(encoding="utf-8"))
    tampered["status"] = "FAILED"
    attestation_path.write_text(json.dumps(tampered), encoding="utf-8")
    tampered_result = runner.invoke(
        app, ["verify-attestation", str(attestation_path), str(public_key)]
    )
    assert tampered_result.exit_code == 1
    assert json.loads(tampered_result.stdout)["valid"] is False

    unsigned = runner.invoke(
        app,
        [
            "validate-artifact",
            str(artifact_path),
            "--attestation-output",
            str(unsigned_path),
            "--overwrite",
        ],
    )
    assert unsigned.exit_code == 0, unsigned.output
    unsigned_result = runner.invoke(
        app,
        ["verify-attestation", str(unsigned_path), str(public_key), "--allow-unsigned"],
    )
    assert unsigned_result.exit_code == 0, unsigned_result.output


def test_validate_artifact_cli_failure_on_corrupted_file(
    tmp_path: Path, trained_model: FraudModel
) -> None:
    artifact_path = tmp_path / "artifact"
    save_model(trained_model, artifact_path)
    (artifact_path / MODEL_FILENAME).write_bytes(b"tampered_content")

    result = runner.invoke(app, ["validate-artifact", str(artifact_path)])
    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert report["valid"] is False
    assert len(report["errors"]) > 0


def test_validate_artifact_cli_strict_fails_without_git(
    tmp_path: Path, trained_model: FraudModel
) -> None:
    artifact_path = tmp_path / "artifact"
    save_model(trained_model, artifact_path)
    # Strip git_commit from lineage
    meta_path = artifact_path / METADATA_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["lineage"].pop("git_commit", None)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    manifest_path = artifact_path / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][METADATA_FILENAME] = sha256(meta_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Non-strict should pass with warning
    normal_result = runner.invoke(app, ["validate-artifact", str(artifact_path)])
    assert normal_result.exit_code == 0
    normal_report = json.loads(normal_result.stdout)
    assert normal_report["valid"] is True
    assert len(normal_report["warnings"]) > 0

    # Strict mode should fail
    strict_result = runner.invoke(app, ["validate-artifact", str(artifact_path), "--strict"])
    assert strict_result.exit_code == 1
    strict_report = json.loads(strict_result.stdout)
    assert strict_report["valid"] is False


def test_predict_cli_with_audit_log(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    output_path = tmp_path / "predictions.csv"
    audit_log = tmp_path / "audit" / "predict_audit.jsonl"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(output_path),
            "--audit-log",
            str(audit_log),
        ],
    )
    assert result.exit_code == 0, result.output
    assert audit_log.is_file()
    lines = audit_log.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event_type"] == "scoring"
    assert record["payload"]["batch_size"] == 200
    assert len(record["payload"]["predictions"]) == 200


def test_promote_cli_with_audit_log(tmp_path: Path, trained_artifact: Path) -> None:
    heldout_path = tmp_path / "heldout.csv"
    recent_path = tmp_path / "recent.csv"
    audit_log = tmp_path / "audit" / "promote_audit.jsonl"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=81).to_csv(
        heldout_path, index=False
    )
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=82).to_csv(
        recent_path, index=False
    )

    result = runner.invoke(
        app,
        [
            "promote",
            str(trained_artifact),
            str(heldout_path),
            str(recent_path),
            "--audit-log",
            str(audit_log),
        ],
    )
    assert result.exit_code == 0, result.output
    assert audit_log.is_file()
    lines = audit_log.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event_type"] == "promotion"
    assert "bundle" in record["payload"]
    assert "estimator" in record["payload"]["bundle"]


def test_replay_audit_cli(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    output_path = tmp_path / "predictions.csv"
    audit_log = tmp_path / "audit" / "predict_audit.jsonl"
    replay_out = tmp_path / "audit" / "replay_report.json"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    # 1. Run predict with audit log to generate audit events containing inline features
    pred_res = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(output_path),
            "--audit-log",
            str(audit_log),
        ],
    )
    assert pred_res.exit_code == 0, pred_res.output

    # 2. Replay audit log against same model: should MATCH
    replay_res = runner.invoke(
        app,
        [
            "replay-audit",
            str(audit_log),
            str(trained_artifact),
            "--output",
            str(replay_out),
        ],
    )
    assert replay_res.exit_code == 0, replay_res.output
    assert replay_out.is_file()
    report = json.loads(replay_res.stdout)
    assert report["status"] == "MATCH"
    assert report["replayed_events"] == 1
    assert report["total_transactions"] == 200
    assert report["score_discrepancies"] == 0
    assert report["decision_flips"] == 0

    # 3. Replay with threshold override causing decision flips and --fail-on-divergence
    flip_res = runner.invoke(
        app,
        [
            "replay-audit",
            str(audit_log),
            str(trained_artifact),
            "--threshold",
            "0.9999",
            "--fail-on-divergence",
        ],
    )
    assert flip_res.exit_code == 1
    flip_report = json.loads(flip_res.stdout)
    assert flip_report["status"] == "DIVERGENT"
    assert flip_report["decision_flips"] > 0

    dup_res = runner.invoke(
        app,
        [
            "replay-audit",
            str(audit_log),
            str(trained_artifact),
            "--output",
            str(replay_out),
        ],
    )
    assert dup_res.exit_code != 0
    assert "Output already exists" in dup_res.output


def test_retrain_cli(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "fresh_data.csv"
    challenger_path = tmp_path / "challenger_model"
    report_path = tmp_path / "retrain_report.json"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=123).to_csv(
        data_path, index=False
    )

    # 1. Successful retrain run with promotion
    res = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(challenger_path),
            "--report-output",
            str(report_path),
            "--min-gain",
            "-1.0",  # Allow non-regressive / acceptable promotion
            "--temporal-gap",
            "0.0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert challenger_path.is_dir()
    assert report_path.is_file()
    report = json.loads(res.stdout)
    assert report["decision"] == "PROMOTED"
    assert report["primary_metric"] == "auprc"
    assert "champion" in report
    assert "challenger" in report
    assert report["dataset"]["total_rows"] == 200

    # 2. Rejection with --fail-on-rejection
    fail_res = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(tmp_path / "challenger_fail"),
            "--min-gain",
            "0.999",  # Unachievable gain requirement
            "--fail-on-rejection",
        ],
    )
    assert fail_res.exit_code == 1
    fail_report = json.loads(fail_res.stdout)
    assert fail_report["decision"] == "REJECTED"

    # 3. Retrain with --metric expected_cost
    cost_res = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(tmp_path / "challenger_cost"),
            "--metric",
            "expected_cost",
            "--min-gain",
            "-100.0",
        ],
    )
    assert cost_res.exit_code == 0, cost_res.output
    cost_report = json.loads(cost_res.stdout)
    assert cost_report["primary_metric"] == "expected_cost"

    # 4. Invalid metric
    bad_metric_res = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(data_path),
            "--metric",
            "nonexistent_metric",
        ],
    )
    assert bad_metric_res.exit_code == 2

    # 5. Retrain with --promote flag
    champ_copy = tmp_path / "champ_copy"
    shutil.copytree(trained_artifact, champ_copy)
    promote_res = runner.invoke(
        app,
        [
            "retrain",
            str(champ_copy),
            str(data_path),
            "--output",
            str(tmp_path / "challenger_promote"),
            "--min-gain",
            "-1.0",
            "--promote",
        ],
    )
    assert promote_res.exit_code == 0, promote_res.output
    promote_report = json.loads(promote_res.stdout)
    assert promote_report["decision"] == "PROMOTED"
    assert promote_report["promoted_to_champion"] is True


def test_retrain_cli_promote_rejects_file_champion(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "fresh_data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_path, index=False)
    file_champion = trained_artifact / "model.joblib"

    res = runner.invoke(
        app,
        [
            "retrain",
            str(file_champion),
            str(data_path),
            "--output",
            str(tmp_path / "challenger_out"),
            "--promote",
        ],
    )
    assert res.exit_code == 2
    assert "--promote requires champion to be an artifact directory" in res.output


def test_drift_cli_success(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "drift_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    result = runner.invoke(app, ["drift", str(trained_artifact), str(data_path)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["overall_status"] in ("stable", "warning", "drifted")
    assert "mean_psi" in report


def test_drift_cli_surveillance_tripped_and_webhooks(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "drift_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value = MagicMock()
        result = runner.invoke(
            app,
            [
                "drift",
                str(trained_artifact),
                str(data_path),
                "--fail-on",
                "stable",
                "--webhook-slack",
                "https://hooks.slack.com/services/test/123",
                "--webhook-pagerduty",
                "pd_key_abc",
            ],
        )
        assert result.exit_code == 1
        assert "Drift surveillance tripped" in result.output
        assert mock_urlopen.call_count == 2


def test_drift_cli_webhook_failure(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "drift_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.side_effect = urllib.error.URLError("connection refused")
        result = runner.invoke(
            app,
            [
                "drift",
                str(trained_artifact),
                str(data_path),
                "--fail-on",
                "stable",
                "--webhook-slack",
                "https://hooks.slack.com/services/test/123",
            ],
        )
        assert result.exit_code == 1
        assert "Warning: Failed to send webhook" in result.output


def test_replay_audit_cli_invalid_model_error(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    log_path.write_text("{}", encoding="utf-8")
    bad_model = tmp_path / "bad_model"
    bad_model.mkdir()
    result = runner.invoke(
        app,
        [
            "replay-audit",
            str(log_path),
            str(bad_model),
        ],
    )
    assert result.exit_code == 2
    assert "Error:" in result.output


def test_multi_window_drift_cli_success(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "drift_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)
    out_file = tmp_path / "mw_report.json"

    result = runner.invoke(
        app,
        [
            "multi-window-drift",
            str(trained_artifact),
            str(data_path),
            "--short-window-rows",
            "50",
            "--output",
            str(out_file),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["short_window_rows"] == 50
    assert report["long_window_rows"] == 250
    assert report["overall_status"] in ("stable", "warning", "drifted")
    assert "max_velocity" in report
    assert out_file.exists()


def test_multi_window_drift_cli_surveillance_tripped_and_webhooks(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "drift_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value = MagicMock()
        result = runner.invoke(
            app,
            [
                "multi-window-drift",
                str(trained_artifact),
                str(data_path),
                "--short-window-rows",
                "50",
                "--fail-on",
                "stable",
                "--webhook-slack",
                "https://hooks.slack.com/services/test/123",
                "--webhook-pagerduty",
                "pd_key_abc",
            ],
        )
        assert result.exit_code == 1
        assert "Multi-window drift surveillance tripped" in result.output
        assert mock_urlopen.call_count == 2


def test_multi_window_drift_cli_webhook_slack_only(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "drift_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value = MagicMock()
        result = runner.invoke(
            app,
            [
                "multi-window-drift",
                str(trained_artifact),
                str(data_path),
                "--short-window-rows",
                "50",
                "--fail-on",
                "stable",
                "--webhook-slack",
                "https://hooks.slack.com/services/test/123",
            ],
        )
        assert result.exit_code == 1
        assert mock_urlopen.call_count == 1


def test_multi_window_drift_cli_webhook_pagerduty_critical(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "drifted_heavy.csv"
    df = generate_synthetic_data(rows=250, random_state=42)
    df.loc[df.index[-50:], "Amount"] = 999999.0
    df.to_csv(data_path, index=False)

    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value = MagicMock()
        result = runner.invoke(
            app,
            [
                "multi-window-drift",
                str(trained_artifact),
                str(data_path),
                "--short-window-rows",
                "50",
                "--fail-on",
                "drifted",
                "--webhook-pagerduty",
                "pd_routing_key_123",
            ],
        )
        assert result.exit_code == 1
        assert mock_urlopen.call_count == 1


def test_multi_window_drift_cli_error_handling(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "short_data.csv"
    generate_synthetic_data(rows=250, random_state=42).iloc[:10].to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        [
            "multi-window-drift",
            str(trained_artifact),
            str(data_path),
            "--short-window-rows",
            "50",
        ],
    )
    assert result.exit_code == 2
    assert "less than short_window_rows" in result.output


def test_stream_profile_cli_csv(tmp_path: Path, trained_artifact: Path) -> None:
    csv_path = tmp_path / "stream_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(csv_path, index=False)
    out_profile = tmp_path / "profile.json"
    chk_path = tmp_path / "checkpoint.json"

    result = runner.invoke(
        app,
        [
            "stream-profile",
            str(csv_path),
            "-o",
            str(out_profile),
            "--model-path",
            str(trained_artifact),
            "--checkpoint-output",
            str(chk_path),
            "--batch-size",
            "100",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Successfully updated streaming profile" in result.output

    data = json.loads(out_profile.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert "Amount" in data
    assert "proportions" in data["Amount"]

    chk = json.loads(chk_path.read_text(encoding="utf-8"))
    assert "features" in chk
    assert chk["features"]["Amount"]["total_count"] == 250


def test_stream_profile_cli_resume_from_checkpoint(tmp_path: Path, trained_artifact: Path) -> None:
    csv_path = tmp_path / "stream_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(csv_path, index=False)
    out_profile1 = tmp_path / "p1.json"
    chk_path = tmp_path / "checkpoint.json"

    r1 = runner.invoke(
        app,
        [
            "stream-profile",
            str(csv_path),
            "-o",
            str(out_profile1),
            "--model-path",
            str(trained_artifact),
            "--checkpoint-output",
            str(chk_path),
        ],
    )
    assert r1.exit_code == 0, r1.output

    # Resume from checkpoint on another chunk
    out_profile2 = tmp_path / "p2.json"
    r2 = runner.invoke(
        app,
        [
            "stream-profile",
            str(csv_path),
            "-o",
            str(out_profile2),
            "--state-input",
            str(chk_path),
            "--checkpoint-output",
            str(chk_path),
            "--overwrite",
        ],
    )
    assert r2.exit_code == 0, r2.output
    chk2 = json.loads(chk_path.read_text(encoding="utf-8"))
    assert chk2["features"]["Amount"]["total_count"] == 500


def test_stream_profile_cli_jsonl(tmp_path: Path, trained_artifact: Path) -> None:
    jsonl_path = tmp_path / "audit.jsonl"
    frame = generate_synthetic_data(rows=250, random_state=42)
    records = frame.drop(columns="Class").to_dict(orient="records")

    with jsonl_path.open("w", encoding="utf-8") as f:
        # Write some scoring events
        event1 = {
            "event_type": "scoring",
            "payload": {"features": records[:100]},
        }
        event2 = {
            "event_type": "scoring",
            "payload": {"features": records[100:]},
        }
        f.write(json.dumps(event1) + "\n")
        f.write(json.dumps(event2) + "\n")

    out_profile = tmp_path / "profile_jsonl.json"
    result = runner.invoke(
        app,
        [
            "stream-profile",
            str(jsonl_path),
            "-o",
            str(out_profile),
            "--model-path",
            str(trained_artifact),
            "--batch-size",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(out_profile.read_text(encoding="utf-8"))
    assert "Amount" in data


def test_stream_profile_cli_error_empty_data(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    out_file = tmp_path / "out.json"

    result = runner.invoke(
        app,
        [
            "stream-profile",
            str(empty_file),
            "-o",
            str(out_file),
        ],
    )
    assert result.exit_code == 2


def test_stream_profile_cli_csv_auto_init(tmp_path: Path) -> None:
    csv_path = tmp_path / "stream_data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(csv_path, index=False)
    out_profile = tmp_path / "auto_profile.json"

    result = runner.invoke(
        app,
        [
            "stream-profile",
            str(csv_path),
            "-o",
            str(out_profile),
            "--batch-size",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(out_profile.read_text(encoding="utf-8"))
    assert "Amount" in data
    assert "proportions" in data["Amount"]


def test_stream_profile_cli_jsonl_auto_init_and_filtering(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "stream.jsonl"
    frame = generate_synthetic_data(rows=200, random_state=42)
    records = frame.drop(columns="Class").to_dict(orient="records")

    with jsonl_path.open("w", encoding="utf-8") as f:
        f.write("\n")
        f.write("not-a-valid-json\n")
        f.write('"just-a-string"\n')
        f.write(json.dumps({"event_type": "ignored"}) + "\n")
        f.write(json.dumps({"payload": {"features": records[:100]}}) + "\n")
        f.write(json.dumps({"payload": {"features": records[100:]}}) + "\n")

    out_profile = tmp_path / "auto_jsonl.json"
    result = runner.invoke(
        app,
        [
            "stream-profile",
            str(jsonl_path),
            "-o",
            str(out_profile),
            "--batch-size",
            "50",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(out_profile.read_text(encoding="utf-8"))
    assert "Amount" in data


def test_stream_profile_cli_errors(tmp_path: Path, trained_artifact: Path) -> None:
    csv_path = tmp_path / "stream_data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(csv_path, index=False)
    out_profile = tmp_path / "err_profile.json"

    res1 = runner.invoke(
        app,
        [
            "stream-profile",
            str(csv_path),
            "-o",
            str(out_profile),
            "--state-input",
            str(tmp_path / "non_existent_state.json"),
        ],
    )
    assert res1.exit_code == 2
    assert "State input file not found" in res1.output

    model = load_model(trained_artifact)
    model.metadata.pop("reference_profile", None)
    corrupted_model_path = tmp_path / "no_profile_model.joblib"
    save_model(model, corrupted_model_path)

    res2 = runner.invoke(
        app,
        [
            "stream-profile",
            str(csv_path),
            "-o",
            str(out_profile),
            "--model-path",
            str(corrupted_model_path),
        ],
    )
    assert res2.exit_code == 2
    assert "reference profile" in res2.output

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"empty": true}\n', encoding="utf-8")
    res3 = runner.invoke(
        app,
        [
            "stream-profile",
            str(bad_jsonl),
            "-o",
            str(out_profile),
        ],
    )
    assert res3.exit_code == 2
    assert "No valid transaction records" in res3.output


def test_simulate_drift_cli_success(tmp_path: Path) -> None:
    csv_path = tmp_path / "input.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(csv_path, index=False)
    drifted_path = tmp_path / "drifted.csv"

    result = runner.invoke(
        app,
        [
            "simulate-drift",
            str(csv_path),
            "-o",
            str(drifted_path),
            "--mean-offset",
            "10.0",
            "--variance-scale",
            "1.5",
            "--sample-fraction",
            "0.5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Successfully injected drift" in result.output
    assert drifted_path.is_file()

    drifted_df = pd.read_csv(drifted_path)
    assert len(drifted_df) == 250


def test_simulate_drift_cli_specific_features(tmp_path: Path) -> None:
    csv_path = tmp_path / "input.csv"
    orig_df = generate_synthetic_data(rows=250, random_state=42)
    orig_df.to_csv(csv_path, index=False)
    drifted_path = tmp_path / "drifted_amount.csv"

    result = runner.invoke(
        app,
        [
            "simulate-drift",
            str(csv_path),
            "-o",
            str(drifted_path),
            "--features",
            "Amount",
            "--mean-offset",
            "100.0",
        ],
    )
    assert result.exit_code == 0, result.output
    drifted_df = pd.read_csv(drifted_path)
    assert drifted_df["Amount"].mean() > orig_df["Amount"].mean() + 80.0
    pd.testing.assert_series_equal(drifted_df["V1"], orig_df["V1"])


def test_simulate_drift_cli_validation_error(tmp_path: Path) -> None:
    csv_path = tmp_path / "input.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(csv_path, index=False)
    drifted_path = tmp_path / "drifted.csv"

    result = runner.invoke(
        app,
        [
            "simulate-drift",
            str(csv_path),
            "-o",
            str(drifted_path),
            "--features",
            "non_existent",
        ],
    )
    assert result.exit_code == 2
    assert "Target features not found" in result.output


def test_simulate_drift_e2e_with_multi_window_surveillance(
    tmp_path: Path, trained_artifact: Path
) -> None:
    csv_path = tmp_path / "baseline.csv"
    generate_synthetic_data(rows=300, random_state=42).to_csv(csv_path, index=False)
    drifted_path = tmp_path / "chaos_drifted.csv"

    # Inject extreme tail drift in the last 50 rows
    sim_res = runner.invoke(
        app,
        [
            "simulate-drift",
            str(csv_path),
            "-o",
            str(drifted_path),
            "--mean-offset",
            "20.0",
            "--sample-fraction",
            "0.166",
        ],
    )
    assert sim_res.exit_code == 0, sim_res.output

    # Multi-window surveillance on the shifted dataset
    mw_res = runner.invoke(
        app,
        [
            "multi-window-drift",
            str(trained_artifact),
            str(drifted_path),
            "--short-window-rows",
            "50",
            "--fail-on",
            "warning",
        ],
    )
    assert mw_res.exit_code == 1
    assert "Multi-window drift surveillance tripped" in mw_res.output


def _sample_compliance_bundle() -> dict[str, Any]:
    return {
        "model_version": "abc123456789",
        "model": {
            "estimator": "LogisticRegression",
            "threshold": 0.42,
            "created_at": "2026-09-14T10:00:00+00:00",
            "cost_policy": {
                "name": "strict-recall",
                "false_positive_cost": 1.0,
                "false_negative_cost": 25.0,
            },
            "test_metrics": {
                "roc_auc": 0.91,
                "average_precision": 0.62,
                "brier_score": 0.04,
                "precision": 0.5,
                "recall": 0.8,
                "f1": 0.62,
                "balanced_accuracy": 0.88,
                "expected_cost_per_transaction": 0.12,
            },
        },
        "calibration": {
            "rows": 100,
            "bins": 2,
            "brier_score": 0.04,
            "expected_calibration_error": 0.03,
            "max_calibration_error": 0.08,
            "reliability": 0.01,
            "resolution": 0.12,
            "uncertainty": 0.09,
            "detail": [
                {
                    "bin_index": 0,
                    "lower": 0.0,
                    "upper": 0.5,
                    "count": 80,
                    "mean_predicted": 0.1,
                    "fraction_positive": 0.08,
                }
            ],
        },
        "thresholds": {
            "model_threshold_metrics": {
                "threshold": 0.42,
                "precision": 0.5,
                "recall": 0.8,
                "f1": 0.62,
                "expected_cost_per_transaction": 0.12,
                "flagged": 20,
                "flagged_rate": 0.2,
            },
            "detail": [
                {
                    "threshold": 0.5,
                    "precision": 0.6,
                    "recall": 0.7,
                    "f1": 0.65,
                    "expected_cost_per_transaction": 0.11,
                    "flagged": 15,
                    "flagged_rate": 0.15,
                }
            ],
        },
        "drift": {
            "rows": 100,
            "overall_status": "drifted",
            "mean_psi": 0.13,
            "max_psi": 0.31,
            "thresholds": {"warning_at": 0.1, "drift_at": 0.25},
            "features": [
                {"feature": "Amount", "psi": 0.31, "status": "drifted"},
                {"feature": "Time", "psi": 0.12, "status": "warning"},
            ],
        },
        "benchmark": {
            "results": [
                {
                    "batch_size": 1,
                    "median_ms": 1.2,
                    "ms_per_transaction": 1.2,
                    "transactions_per_second": 833.3,
                }
            ]
        },
    }


def test_compliance_cli_success_and_errors(tmp_path: Path, trained_artifact: Path) -> None:
    bundle_data = _sample_compliance_bundle()
    bundle_path = tmp_path / "promotion_bundle.json"
    bundle_path.write_text(json.dumps(bundle_data), encoding="utf-8")
    output_html = tmp_path / "compliance.html"

    # 1. Success without optional flags
    res = runner.invoke(app, ["compliance", str(bundle_path), "--output", str(output_html)])
    assert res.exit_code == 0, res.output
    assert output_html.is_file()
    assert "<!DOCTYPE html>" in output_html.read_text(encoding="utf-8")

    # 2. Success with stability and artifact manifest
    stab_path = tmp_path / "stability.json"
    stab_data = {
        "results": [
            {
                "start_date": "2026-01-01",
                "end_date": "2026-01-07",
                "train_rows": 100,
                "test_rows": 50,
                "test_fraud_rate": 0.05,
                "roc_auc": 0.92,
                "average_precision": 0.85,
                "brier_score": 0.04,
                "expected_cost_per_transaction": 0.12,
            }
        ]
    }
    stab_path.write_text(json.dumps(stab_data), encoding="utf-8")
    res_full = runner.invoke(
        app,
        [
            "compliance",
            str(bundle_path),
            "--stability",
            str(stab_path),
            "--artifact",
            str(trained_artifact),
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    assert "<!DOCTYPE html>" in res_full.output

    # 3. Invalid JSON in bundle
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    res_bad = runner.invoke(app, ["compliance", str(bad_json)])
    assert res_bad.exit_code == 2
    assert "Invalid promotion bundle JSON" in res_bad.output

    # 4. Non-dict JSON in bundle
    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    res_list = runner.invoke(app, ["compliance", str(list_json)])
    assert res_list.exit_code == 2
    assert "The promotion bundle must be a JSON object" in res_list.output


def test_export_edge_cli_max_error_exceeded(tmp_path: Path) -> None:
    uncalibrated_model = train_model(
        validate_frame(generate_synthetic_data(rows=300, fraud_rate=0.08, random_state=42)),
        config=TrainingConfig(calibration_method=CalibrationMethod.NONE),
    )
    uncal_art = tmp_path / "art_uncal"
    save_model(uncalibrated_model, uncal_art)

    data_path = tmp_path / "val.csv"
    generate_synthetic_data(rows=300, fraud_rate=0.08, random_state=42).to_csv(
        data_path, index=False
    )
    out_edge = tmp_path / "edge.json"

    res = runner.invoke(
        app,
        [
            "export-edge",
            str(uncal_art),
            "--output",
            str(out_edge),
            "--validation-data",
            str(data_path),
            "--max-error",
            "0.0",
        ],
    )
    assert res.exit_code == 2
    assert "exceeds the probability error tolerance" in res.output


def test_trust_bundle_cli_failure_paths(tmp_path: Path) -> None:
    # 1. generate-trust-bundle without --public-key
    res1 = runner.invoke(app, ["generate-trust-bundle"])
    assert res1.exit_code == 2
    assert "At least one --public-key is required" in res1.output

    # 2. generate-trust-bundle with invalid/corrupt public key
    corrupt_key = tmp_path / "corrupt_pub.pem"
    corrupt_key.write_text("not a pem", encoding="utf-8")
    res2 = runner.invoke(app, ["generate-trust-bundle", "--public-key", str(corrupt_key)])
    assert res2.exit_code == 2

    # 3. rotate-trust-bundle without --add-public-key or --revoke-key-id
    bundle_path = tmp_path / "bundle.json"
    valid_key = tmp_path / "key.pem"
    runner.invoke(
        app,
        [
            "generate-signing-key",
            "--private-key",
            str(tmp_path / "priv.pem"),
            "--public-key",
            str(valid_key),
        ],
    )
    res_gen = runner.invoke(
        app,
        ["generate-trust-bundle", "--output", str(bundle_path), "--public-key", str(valid_key)],
    )
    assert res_gen.exit_code == 0

    res3 = runner.invoke(app, ["rotate-trust-bundle", str(bundle_path)])
    assert res3.exit_code == 2
    assert "Provide --add-public-key or --revoke-key-id" in res3.output

    # 4. rotate-trust-bundle revoking an unknown key ID
    res4 = runner.invoke(
        app,
        [
            "rotate-trust-bundle",
            str(bundle_path),
            "--revoke-key-id",
            "unknown-key-1234567890abcdef",
        ],
    )
    assert res4.exit_code == 2


def test_verify_attestation_cli_failure_paths(tmp_path: Path) -> None:
    att_path = tmp_path / "att.json"
    att_path.write_text("{}", encoding="utf-8")
    pub_key = tmp_path / "pub.pem"
    pub_key.write_text("dummy", encoding="utf-8")
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text("{}", encoding="utf-8")

    # 1. Neither or both public_key and trust_bundle
    res_neither = runner.invoke(app, ["verify-attestation", str(att_path)])
    assert res_neither.exit_code == 2
    assert "Provide exactly one" in res_neither.output

    res_both = runner.invoke(
        app,
        ["verify-attestation", str(att_path), str(pub_key), "--trust-bundle", str(bundle_path)],
    )
    assert res_both.exit_code == 2
    assert "Provide exactly one" in res_both.output

    # 2. Corrupt JSON in attestation
    bad_att = tmp_path / "bad_att.json"
    bad_att.write_text("{corrupt", encoding="utf-8")
    res_corrupt = runner.invoke(app, ["verify-attestation", str(bad_att), str(pub_key)])
    assert res_corrupt.exit_code == 1
    assert "valid" in res_corrupt.output

    # 3. Non-dict root in attestation
    list_att = tmp_path / "list_att.json"
    list_att.write_text("[]", encoding="utf-8")
    keypair_priv = tmp_path / "k_priv.pem"
    keypair_pub = tmp_path / "k_pub.pem"
    runner.invoke(
        app,
        [
            "generate-signing-key",
            "--private-key",
            str(keypair_priv),
            "--public-key",
            str(keypair_pub),
        ],
    )
    res_list = runner.invoke(app, ["verify-attestation", str(list_att), str(keypair_pub)])
    assert res_list.exit_code == 1
    assert "Attestation root must be a JSON object" in res_list.output

    # 4. Attestation missing signature when require_signature is True
    no_sig_att = tmp_path / "no_sig_att.json"
    no_sig_att.write_text(json.dumps({"status": "PASSED"}), encoding="utf-8")
    res_no_sig = runner.invoke(app, ["verify-attestation", str(no_sig_att), str(keypair_pub)])
    assert res_no_sig.exit_code == 1
    assert "Attestation has no signature" in res_no_sig.output


def test_validate_artifact_cli_signing_flags(tmp_path: Path, trained_artifact: Path) -> None:
    priv_key = tmp_path / "sign_priv.pem"
    pub_key = tmp_path / "sign_pub.pem"
    runner.invoke(
        app,
        ["generate-signing-key", "--private-key", str(priv_key), "--public-key", str(pub_key)],
    )

    # 1. --signing-key without --attestation-output
    res1 = runner.invoke(
        app,
        ["validate-artifact", str(trained_artifact), "--strict", "--signing-key", str(priv_key)],
    )
    assert res1.exit_code == 2
    assert "--signing-key requires --attestation-output" in res1.output

    # 2. --signing-key without --strict
    res2 = runner.invoke(
        app,
        [
            "validate-artifact",
            str(trained_artifact),
            "--signing-key",
            str(priv_key),
            "--attestation-output",
            str(tmp_path / "att.json"),
        ],
    )
    assert res2.exit_code == 2
    assert "--signing-key requires --strict validation" in res2.output

    # 3. Corrupt private key
    corrupt_priv = tmp_path / "corrupt_priv.pem"
    corrupt_priv.write_text("bad key", encoding="utf-8")
    res3 = runner.invoke(
        app,
        [
            "validate-artifact",
            str(trained_artifact),
            "--strict",
            "--signing-key",
            str(corrupt_priv),
            "--attestation-output",
            str(tmp_path / "att.json"),
        ],
    )
    assert res3.exit_code == 2


def test_retrain_cli_more_branches(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "fresh_data.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )

    # 1. Retrain with --metric f1
    res_f1 = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(tmp_path / "chall_f1"),
            "--metric",
            "f1",
            "--min-gain",
            "-1.0",
        ],
    )
    assert res_f1.exit_code == 0, res_f1.output
    report_f1 = json.loads(res_f1.stdout)
    assert report_f1["primary_metric"] == "f1"

    # 2. Invalid training data causes DataValidationError / abort
    bad_data = tmp_path / "bad_data.csv"
    bad_data.write_text("invalid,csv\n1\n", encoding="utf-8")
    res_bad = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(bad_data),
            "--output",
            str(tmp_path / "chall_bad"),
        ],
    )
    assert res_bad.exit_code == 2


def test_stream_profile_cli_jsonl_fewer_than_batch_size(tmp_path: Path) -> None:
    frame = generate_synthetic_data(rows=200, random_state=42)
    jsonl_path = tmp_path / "small.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in frame.to_dict(orient="records"):
            f.write(json.dumps({"payload": {"features": [record]}}) + "\n")

    out_prof = tmp_path / "stream_out.json"
    res = runner.invoke(
        app,
        [
            "stream-profile",
            str(jsonl_path),
            "--output",
            str(out_prof),
            "--batch-size",
            "500",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_prof.is_file()


def test_multi_window_drift_missing_reference_profile(
    tmp_path: Path, trained_artifact: Path
) -> None:
    m = load_model(trained_artifact)
    m.metadata.pop("reference_profile", None)
    standalone_joblib = tmp_path / "model.joblib"
    joblib.dump(m, standalone_joblib)

    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_path, index=False)

    res = runner.invoke(app, ["multi-window-drift", str(standalone_joblib), str(data_path)])
    assert res.exit_code == 2
    assert "does not contain a reference profile" in res.output


def test_cli_main_module_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["fraud-detect", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("fraud_detection.cli", run_name="__main__")
    assert exc_info.value.code == 0


def test_retrain_cli_output_already_exists(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_path, index=False)
    existing_out = tmp_path / "existing_challenger"
    existing_out.mkdir()
    (existing_out / "file.txt").write_text("exists", encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "retrain",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(existing_out),
        ],
    )
    assert res.exit_code == 2
    assert "Output already exists" in res.output


def test_retrain_cli_fallback_champion_metadata(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "data.csv"
    data = generate_synthetic_data(rows=300, fraud_rate=0.08, random_state=42)
    data.to_csv(data_path, index=False)

    # 1. Champion with invalid config values triggers fallbacks
    m = load_model(trained_artifact)
    m.metadata["training_config"] = {
        "estimator": "invalid_est",
        "threshold_strategy": "invalid_thresh",
        "calibration_method": "invalid_calib",
        "split_strategy": "invalid_split",
    }
    champ_invalid = tmp_path / "champ_invalid.joblib"
    joblib.dump(m, champ_invalid)

    res1 = runner.invoke(
        app,
        [
            "retrain",
            str(champ_invalid),
            str(data_path),
            "--output",
            str(tmp_path / "out1"),
        ],
    )
    assert res1.exit_code == 0, res1.output

    # 2. Champion with no training_config triggers estimator name inference (e.g. 'forest')
    m2 = load_model(trained_artifact)
    m2.metadata.pop("training_config", None)
    m2.metadata["estimator"] = "RandomForestClassifier"
    champ_legacy = tmp_path / "champ_legacy.joblib"
    joblib.dump(m2, champ_legacy)

    res2 = runner.invoke(
        app,
        [
            "retrain",
            str(champ_legacy),
            str(data_path),
            "--output",
            str(tmp_path / "out2"),
        ],
    )
    assert res2.exit_code == 0, res2.output


def test_retrain_cli_recall_guardrail_failure(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "data.csv"
    data = generate_synthetic_data(rows=300, fraud_rate=0.08, random_state=42)
    data.to_csv(data_path, index=False)

    from fraud_detection.evaluation import ClassificationMetrics

    mock_champ_eval = ClassificationMetrics(
        threshold=0.5,
        roc_auc=0.9,
        average_precision=0.8,
        brier_score=0.05,
        precision=0.7,
        recall=0.8,
        f1=0.75,
        balanced_accuracy=0.85,
        true_positives=8,
        false_positives=3,
        true_negatives=87,
        false_negatives=2,
    )
    mock_chall_eval = ClassificationMetrics(
        threshold=0.5,
        roc_auc=0.9,
        average_precision=0.9,
        brier_score=0.04,
        precision=0.9,
        recall=0.01,
        f1=0.02,
        balanced_accuracy=0.5,
        true_positives=1,
        false_positives=0,
        true_negatives=90,
        false_negatives=9,
    )

    with patch(
        "fraud_detection.cli.evaluate_predictions",
        side_effect=[mock_chall_eval, mock_champ_eval],
    ):
        res = runner.invoke(
            app,
            [
                "retrain",
                str(trained_artifact),
                str(data_path),
                "--output",
                str(tmp_path / "out_guardrail"),
            ],
        )
    assert res.exit_code == 0
    report = json.loads(res.stdout)
    assert report["decision"] == "REJECTED"
    assert "collapsed below 0.05 guardrail" in report["decision_reason"]


def test_replay_audit_log_cli_write_error(tmp_path: Path, trained_artifact: Path) -> None:
    audit_file = tmp_path / "audit.jsonl"
    audit_file.write_text('{"event": "score"}\n', encoding="utf-8")
    rep_out = tmp_path / "report.json"

    with patch.object(Path, "write_text", side_effect=OSError("Disk write error")):
        res = runner.invoke(
            app,
            [
                "replay-audit",
                str(audit_file),
                str(trained_artifact),
                "--output",
                str(rep_out),
            ],
        )
    assert res.exit_code == 2
    assert "Failed to write replay report" in res.output


def test_generate_signing_key_cli_signing_error(tmp_path: Path) -> None:
    from fraud_detection.signing import SigningError

    with patch("fraud_detection.cli.write_keypair", side_effect=SigningError("Keygen failed")):
        res = runner.invoke(
            app,
            [
                "generate-signing-key",
                "--private-key",
                str(tmp_path / "priv.pem"),
                "--public-key",
                str(tmp_path / "pub.pem"),
            ],
        )
    assert res.exit_code == 2
    assert "Keygen failed" in res.output


def test_export_edge_cli_without_validation_data(tmp_path: Path) -> None:
    uncalibrated_model = train_model(
        validate_frame(generate_synthetic_data(rows=300, fraud_rate=0.08, random_state=42)),
        config=TrainingConfig(calibration_method=CalibrationMethod.NONE),
    )
    uncal_art = tmp_path / "art_uncal2"
    save_model(uncalibrated_model, uncal_art)
    out_edge = tmp_path / "edge_noval.json"

    res = runner.invoke(
        app,
        [
            "export-edge",
            str(uncal_art),
            "--output",
            str(out_edge),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_edge.is_file()


def test_predict_command_with_tiered_thresholds_and_audit(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "data.csv"
    data = generate_synthetic_data(rows=200, random_state=12)
    data.to_csv(data_path, index=False)
    out_csv = tmp_path / "preds.csv"
    audit_log = tmp_path / "audit.jsonl"

    res = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--output",
            str(out_csv),
            "--review-threshold",
            "0.15",
            "--deny-threshold",
            "0.85",
            "--audit-log",
            str(audit_log),
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.output)
    assert summary["review_threshold"] == 0.15
    assert summary["deny_threshold"] == 0.85
    assert "decision_counts" in summary
    assert "ALLOW" in summary["decision_counts"]
    assert "CHALLENGE" in summary["decision_counts"]
    assert "DENY" in summary["decision_counts"]

    df = pd.read_csv(out_csv)
    assert "decision" in df.columns
    assert set(df["decision"].unique()).issubset({"ALLOW", "CHALLENGE", "DENY"})

    audit_lines = audit_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(audit_lines) == 1
    event = json.loads(audit_lines[0])
    assert event["event_type"] == "scoring"
    assert event["payload"]["review_threshold"] == 0.15
    assert event["payload"]["deny_threshold"] == 0.85
    assert "decision" in event["payload"]["predictions"][0]


def test_predict_command_tiered_threshold_validation(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "data.csv"
    data = generate_synthetic_data(rows=200, random_state=1)
    data.to_csv(data_path, index=False)

    # Missing one threshold
    res1 = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--review-threshold",
            "0.2",
        ],
    )
    assert res1.exit_code == 2
    assert "Both --review-threshold and --deny-threshold must be supplied together" in res1.output

    # review > deny
    res2 = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--review-threshold",
            "0.8",
            "--deny-threshold",
            "0.2",
        ],
    )
    assert res2.exit_code == 2
    assert "--review-threshold cannot exceed --deny-threshold" in res2.output

    # out of bounds
    res3 = runner.invoke(
        app,
        [
            "predict",
            str(trained_artifact),
            str(data_path),
            "--review-threshold",
            "-0.1",
            "--deny-threshold",
            "0.5",
        ],
    )
    assert res3.exit_code == 2
    assert "Tiered thresholds must fall between 0.0 and 1.0" in res3.output


def test_score_drift_command_csv_and_reporting(tmp_path: Path, trained_model: FraudModel) -> None:
    art_path = tmp_path / "model_art"
    save_model(trained_model, art_path)

    # Generate predictions CSV
    df = pd.DataFrame({"fraud_probability": [0.01, 0.05, 0.02, 0.95, 0.12]})
    csv_path = tmp_path / "preds.csv"
    df.to_csv(csv_path, index=False)

    rep_out = tmp_path / "score_drift.json"
    res = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(csv_path),
            "--output",
            str(rep_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert rep_out.is_file()
    data = json.loads(rep_out.read_text(encoding="utf-8"))
    assert "psi" in data
    assert "status" in data
    assert "score_shift" in data


def test_score_drift_command_formats(tmp_path: Path, trained_model: FraudModel) -> None:
    art_path = tmp_path / "model_art"
    save_model(trained_model, art_path)

    # TSV format
    tsv_path = tmp_path / "preds.tsv"
    tsv_df = pd.DataFrame({"score": [0.02, 0.04, 0.03, 0.01]})
    tsv_df.to_csv(tsv_path, sep="\t", index=False)

    res_tsv = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(tsv_path),
            "--score-column",
            "score",
        ],
    )
    assert res_tsv.exit_code == 0, res_tsv.output

    # JSONL format with dicts
    jsonl_path = tmp_path / "preds.jsonl"
    jsonl_path.write_text(
        json.dumps({"fraud_probability": 0.05})
        + "\n"
        + json.dumps({"fraud_probability": 0.02})
        + "\n",
        encoding="utf-8",
    )
    res_jsonl = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(jsonl_path),
        ],
    )
    assert res_jsonl.exit_code == 0, res_jsonl.output

    # JSONL format with raw numbers
    jsonl_nums_path = tmp_path / "preds_nums.jsonl"
    jsonl_nums_path.write_text("0.1\n0.2\n0.05\n", encoding="utf-8")
    res_nums = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(jsonl_nums_path),
        ],
    )
    assert res_nums.exit_code == 0, res_nums.output

    # Plain text format
    txt_path = tmp_path / "preds.txt"
    txt_path.write_text("0.05\n0.12\n0.01\n", encoding="utf-8")
    res_txt = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(txt_path),
        ],
    )
    assert res_txt.exit_code == 0, res_txt.output


def test_score_drift_command_fail_on_and_alert_webhook(
    tmp_path: Path, trained_model: FraudModel
) -> None:
    art_path = tmp_path / "model_art"
    save_model(trained_model, art_path)

    # Heavily shifted predictions -> should cause drift
    shifted_df = pd.DataFrame({"fraud_probability": [0.99] * 50})
    csv_path = tmp_path / "shifted.csv"
    shifted_df.to_csv(csv_path, index=False)

    # Invalid fail-on
    res_inv = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(csv_path),
            "--fail-on",
            "critical",
        ],
    )
    assert res_inv.exit_code == 2
    assert "Invalid --fail-on 'critical'" in res_inv.output

    # Tripped fail-on with webhook
    with patch("fraud_detection.cli._post_webhook") as mock_post:
        res_trip = runner.invoke(
            app,
            [
                "score-drift",
                str(art_path),
                str(csv_path),
                "--fail-on",
                "warning",
                "--alert-webhook-url",
                "https://alerts.internal/drift",
            ],
        )
        assert res_trip.exit_code == 1
        assert "Score drift surveillance tripped" in res_trip.output
        mock_post.assert_called_once()
        call_args = mock_post.call_args[0]
        assert call_args[0] == "https://alerts.internal/drift"
        assert call_args[1]["alert"] == "SCORE_DRIFT"


def test_score_drift_command_errors(tmp_path: Path, trained_model: FraudModel) -> None:
    # Model without score profile
    meta = dict(trained_model.metadata)
    meta.pop("score_profile", None)
    model_no_prof = FraudModel(
        estimator=trained_model.estimator,
        threshold=trained_model.threshold,
        feature_names=trained_model.feature_names,
        metadata=meta,
        artifact_version=trained_model.artifact_version,
    )
    art_path = tmp_path / "no_prof"
    save_model(model_no_prof, art_path)

    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"fraud_probability": [0.1, 0.2]}).to_csv(csv_path, index=False)

    res_no_prof = runner.invoke(
        app,
        [
            "score-drift",
            str(art_path),
            str(csv_path),
        ],
    )
    assert res_no_prof.exit_code == 2
    assert "does not contain a baseline score_profile" in res_no_prof.output

    # Missing column in CSV
    art_with_prof = tmp_path / "with_prof"
    save_model(trained_model, art_with_prof)
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"unrelated_col": [1, 2]}).to_csv(bad_csv, index=False)

    res_bad_col = runner.invoke(
        app,
        [
            "score-drift",
            str(art_with_prof),
            str(bad_csv),
        ],
    )
    assert res_bad_col.exit_code == 2
    assert "Could not identify probability column" in res_bad_col.output

    # Empty scores
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame({"fraud_probability": []}).to_csv(empty_csv, index=False)
    res_empty = runner.invoke(
        app,
        [
            "score-drift",
            str(art_with_prof),
            str(empty_csv),
        ],
    )
    assert res_empty.exit_code == 2
    assert "No valid scores found" in res_empty.output


def test_score_edge_command(tmp_path: Path) -> None:
    dataset = validate_frame(generate_synthetic_data(rows=300, random_state=42))
    model = train_model(
        dataset,
        config=TrainingConfig(calibration_method=CalibrationMethod.NONE),
    )
    art_dir = tmp_path / "uncal_model"
    save_model(model, art_dir)

    edge_file = tmp_path / "edge_artifact.json"
    res_export = runner.invoke(
        app,
        [
            "export-edge",
            str(art_dir),
            "--output",
            str(edge_file),
        ],
    )
    assert res_export.exit_code == 0, res_export.output

    # Create input CSV
    in_csv = tmp_path / "input.csv"
    test_data = generate_synthetic_data(rows=200, random_state=99).head(20)
    test_data = test_data.drop(columns=["Class"], errors="ignore")
    test_data.to_csv(in_csv, index=False)

    out_jsonl = tmp_path / "edge_out.jsonl"
    res_score = runner.invoke(
        app,
        [
            "score-edge",
            str(edge_file),
            str(in_csv),
            "--output",
            str(out_jsonl),
            "--explain",
            "--top-k",
            "3",
            "--review-threshold",
            "0.2",
            "--deny-threshold",
            "0.8",
        ],
    )
    assert res_score.exit_code == 0, res_score.output
    summary = json.loads(res_score.output)
    assert summary["rows_processed"] == 20
    assert "decision_counts" in summary

    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 20
    first_record = json.loads(lines[0])
    assert "probability" in first_record
    assert "decision" in first_record
    assert first_record["decision"] in ("ALLOW", "CHALLENGE", "DENY")
    assert "explanation" in first_record
    assert "top_contributions" in first_record

    # Output already exists without overwrite
    res_dup = runner.invoke(
        app,
        [
            "score-edge",
            str(edge_file),
            str(in_csv),
            "--output",
            str(out_jsonl),
        ],
    )
    assert res_dup.exit_code == 2
    assert "Output already exists" in res_dup.output

    # With overwrite
    res_over = runner.invoke(
        app,
        [
            "score-edge",
            str(edge_file),
            str(in_csv),
            "--output",
            str(out_jsonl),
            "--overwrite",
        ],
    )
    assert res_over.exit_code == 0, res_over.output


def test_train_cli_tune_tiered_cost_minimization(tmp_path: Path) -> None:
    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )
    out_dir = tmp_path / "model_tuned_cost"

    res = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(out_dir),
            "--tune-tiered",
            "--tiered-objective",
            "cost_minimization",
            "--tiered-manual-review-cost",
            "3.0",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert "tiered_thresholds" in payload
    assert "tiered_tuning" in payload
    assert payload["tiered_tuning"]["objective"] == "cost_minimization"
    assert (
        payload["tiered_thresholds"]["review_threshold"]
        <= payload["tiered_thresholds"]["deny_threshold"]
    )

    loaded = load_model(out_dir)
    assert loaded.tiered_thresholds is not None
    assert loaded.tiered_tuning is not None


def test_train_cli_tune_tiered_capacity_constrained(tmp_path: Path) -> None:
    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42).to_csv(
        data_path, index=False
    )
    out_dir = tmp_path / "model_tuned_cap"

    res = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(out_dir),
            "--tune-tiered",
            "--tiered-objective",
            "capacity_constrained",
            "--tiered-max-review-rate",
            "0.15",
            "--tiered-min-deny-precision",
            "0.8",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert "tiered_thresholds" in payload
    assert payload["tiered_tuning"]["objective"] == "capacity_constrained"

    # Missing max-review-rate for capacity_constrained should fail
    res_err = runner.invoke(
        app,
        [
            "train",
            str(data_path),
            "--output",
            str(tmp_path / "fail"),
            "--tune-tiered",
            "--tiered-objective",
            "capacity_constrained",
        ],
    )
    assert res_err.exit_code == 2
    assert "tiered_max_review_rate is required" in res_err.output


def test_backtest_policy_cli_success_and_json(tmp_path: Path) -> None:
    log_file = tmp_path / "audit.jsonl"
    events = [
        json.dumps(
            {
                "event_type": "scoring",
                "payload": {
                    "review_threshold": 0.25,
                    "deny_threshold": 0.75,
                    "predictions": [
                        {"fraud_probability": 0.1, "is_fraud": False},
                        {"fraud_probability": 0.5, "is_fraud": False},
                        {"fraud_probability": 0.9, "is_fraud": True},
                    ],
                },
            }
        )
    ]
    log_file.write_text("\n".join(events) + "\n", encoding="utf-8")

    # 1. Text output
    res_text = runner.invoke(
        app,
        [
            "backtest-policy",
            str(log_file),
            "--candidate-review",
            "0.2",
            "--candidate-deny",
            "0.8",
        ],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "Policy Backtest: 3 records evaluated" in res_text.output
    assert "Transition Matrix (Baseline -> Candidate):" in res_text.output

    # 2. JSON output and file saving
    out_file = tmp_path / "backtest_report.json"
    res_json = runner.invoke(
        app,
        [
            "backtest-policy",
            str(log_file),
            "--candidate-review",
            "0.2",
            "--candidate-deny",
            "0.8",
            "--json",
            "--output",
            str(out_file),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["rows"] == 3
    assert data["candidate_thresholds"]["review_threshold"] == 0.2
    assert data["candidate_thresholds"]["deny_threshold"] == 0.8
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == data

    # 3. Explicit baseline options
    res_base = runner.invoke(
        app,
        [
            "backtest-policy",
            str(log_file),
            "--candidate-review",
            "0.3",
            "--candidate-deny",
            "0.7",
            "--baseline-review",
            "0.1",
            "--baseline-deny",
            "0.9",
        ],
    )
    assert res_base.exit_code == 0, res_base.output
    assert "Baseline: review=0.1000, deny=0.9000" in res_base.output


def test_backtest_policy_cli_errors(tmp_path: Path) -> None:
    log_file = tmp_path / "valid.jsonl"
    log_file.write_text(
        json.dumps(
            {
                "event_type": "scoring",
                "payload": {"predictions": [{"fraud_probability": 0.5}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Inverted candidate thresholds
    res_inv = runner.invoke(
        app,
        [
            "backtest-policy",
            str(log_file),
            "--candidate-review",
            "0.8",
            "--candidate-deny",
            "0.2",
        ],
    )
    assert res_inv.exit_code == 2
    assert "cannot exceed" in res_inv.output

    # Partial baseline thresholds (only one provided)
    res_part = runner.invoke(
        app,
        [
            "backtest-policy",
            str(log_file),
            "--candidate-review",
            "0.2",
            "--candidate-deny",
            "0.8",
            "--baseline-review",
            "0.3",
        ],
    )
    assert res_part.exit_code == 2
    assert "must be provided together" in res_part.output

    # Non-existent audit log
    res_missing = runner.invoke(
        app,
        [
            "backtest-policy",
            str(tmp_path / "nonexistent.jsonl"),
            "--candidate-review",
            "0.2",
            "--candidate-deny",
            "0.8",
        ],
    )
    assert res_missing.exit_code == 2

    # Output already exists without overwrite
    out_file = tmp_path / "out.json"
    out_file.write_text("{}", encoding="utf-8")
    res_exist = runner.invoke(
        app,
        [
            "backtest-policy",
            str(log_file),
            "--candidate-review",
            "0.2",
            "--candidate-deny",
            "0.8",
            "--output",
            str(out_file),
        ],
    )
    assert res_exist.exit_code == 2
    assert "Output already exists" in res_exist.output


def test_slice_metrics_cli_success_and_formatting(tmp_path: Path, trained_artifact: Path) -> None:
    data = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    data["channel"] = ["web" if i % 2 == 0 else "mobile" for i in range(len(data))]
    csv_path = tmp_path / "slice_data.csv"
    data.to_csv(csv_path, index=False)

    # 1. Text table output
    res_text = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "channel",
        ],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "Slice Disparity Analysis: 200 records across 2 slices" in res_text.output
    assert "web" in res_text.output
    assert "mobile" in res_text.output

    # 2. JSON output and file saving
    out_file = tmp_path / "slice_report.json"
    res_json = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "channel",
            "--json",
            "--output",
            str(out_file),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    report_dict = json.loads(res_json.output)
    assert report_dict["total_records"] == 200
    assert len(report_dict["slices"]) == 2
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == report_dict

    # 3. With tiered model / --use-tiered
    res_tiered = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "channel",
            "--use-tiered",
        ],
    )
    assert res_tiered.exit_code == 0, res_tiered.output


def test_slice_metrics_cli_disparity_flagging_and_errors(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    data["channel"] = ["web" if i < 180 else "mobile" for i in range(len(data))]
    csv_path = tmp_path / "slice_data.csv"
    data.to_csv(csv_path, index=False)

    # Force failure with strict disparity bounds
    res_fail = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "channel",
            "--min-recall-disparity",
            "1.5",  # Impossible ratio -> forces underperforming slice
            "--fail-on-disparity",
        ],
    )
    assert res_fail.exit_code == 1

    # Missing slice column
    res_no_col = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "nonexistent_column",
        ],
    )
    assert res_no_col.exit_code == 2
    assert "Slice column 'nonexistent_column' not found" in res_no_col.output

    # Missing target column
    res_no_target = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "channel",
            "--target",
            "nonexistent_target",
        ],
    )
    assert res_no_target.exit_code == 2
    assert "Target column 'nonexistent_target' not found" in res_no_target.output

    # Missing features in CSV
    bad_data = data[["channel", "Class"]].copy()
    bad_csv = tmp_path / "missing_features.csv"
    bad_data.to_csv(bad_csv, index=False)
    res_missing_feat = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(bad_csv),
            "--slice-column",
            "channel",
        ],
    )
    assert res_missing_feat.exit_code == 2
    assert "Missing required model features" in res_missing_feat.output

    # Output already exists without overwrite
    out_file = tmp_path / "existing.json"
    out_file.write_text("{}", encoding="utf-8")
    res_exist = runner.invoke(
        app,
        [
            "slice-metrics",
            str(trained_artifact),
            str(csv_path),
            "--slice-column",
            "channel",
            "--output",
            str(out_file),
        ],
    )
    assert res_exist.exit_code == 2
    assert "Output already exists" in res_exist.output


def test_slice_metrics_alert_webhook(tmp_path: Path, trained_artifact: Path) -> None:
    data = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    data["channel"] = ["web" if i < 180 else "mobile" for i in range(len(data))]
    csv_path = tmp_path / "slice_data.csv"
    data.to_csv(csv_path, index=False)

    # 1. Underperforming slice detected with webhook configured
    with patch("fraud_detection.cli._post_webhook") as mock_post:
        res = runner.invoke(
            app,
            [
                "slice-metrics",
                str(trained_artifact),
                str(csv_path),
                "--slice-column",
                "channel",
                "--min-recall-disparity",
                "1.5",
                "--alert-webhook-url",
                "https://alerts.internal/disparity",
            ],
        )
        assert res.exit_code == 0
        mock_post.assert_called_once()
        call_args = mock_post.call_args[0]
        assert call_args[0] == "https://alerts.internal/disparity"
        payload = call_args[1]
        assert payload["alert"] == "SLICE_DISPARITY"
        assert payload["slice_column"] == "channel"
        assert len(payload["underperforming_slices"]) > 0

    # 2. No underperforming slices -> webhook not called
    with patch("fraud_detection.cli._post_webhook") as mock_post_clean:
        res_clean = runner.invoke(
            app,
            [
                "slice-metrics",
                str(trained_artifact),
                str(csv_path),
                "--slice-column",
                "channel",
                "--min-recall-disparity",
                "0.01",
                "--max-fpr-disparity",
                "100.0",
                "--alert-webhook-url",
                "https://alerts.internal/disparity",
            ],
        )
        assert res_clean.exit_code == 0
        mock_post_clean.assert_not_called()


def test_serve_passes_rules_options_to_create_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_path = tmp_path / "artifact"
    artifact_path.mkdir()
    rules_path = tmp_path / "rules.json"
    rules_path.write_text("{}", encoding="utf-8")
    created: dict[str, Any] = {}

    def fake_load_model(_path: Path | str) -> object:
        return object()

    def fake_create_app(**kwargs: Any) -> object:
        created.update(kwargs)
        return object()

    def fake_run(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr("fraud_detection.cli.load_model", fake_load_model)
    monkeypatch.setattr("fraud_detection.api.create_app", fake_create_app)
    monkeypatch.setattr("fraud_detection.cli.uvicorn.run", fake_run)

    served = runner.invoke(
        app,
        [
            "serve",
            str(artifact_path),
            "--rules",
            str(rules_path),
            "--rule-precedence",
            "model_overrides_rules",
        ],
    )

    assert served.exit_code == 0, served.output
    assert created["rules_path"] == rules_path
    assert created["rule_precedence"] == RulePrecedence.MODEL_OVERRIDES_RULES


def test_rules_cli_success_and_json_output(tmp_path: Path) -> None:
    data = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    data["Amount"] = [600.0 if i < 20 else 20.0 for i in range(200)]
    csv_path = tmp_path / "data.csv"
    data.to_csv(csv_path, index=False)

    rule1 = DecisionRule(
        rule_id="R_HIGH",
        name="High Amount Deny",
        priority=10,
        action=RuleAction.DENY,
        conditions=(
            RuleCondition(field="Amount", operator=RuleOperator.GREATER_THAN, value=500.0),
        ),
    )
    rule2 = DecisionRule(
        rule_id="R_LOW",
        name="Low Amount Allow",
        priority=20,
        action=RuleAction.ALLOW,
        conditions=(
            RuleCondition(field="Amount", operator=RuleOperator.LESS_THAN_OR_EQUAL, value=50.0),
        ),
    )
    rules_path = tmp_path / "rules.json"
    RuleSet(rules=(rule1, rule2)).save_file(rules_path)

    # 1. Plain text table output
    res_table = runner.invoke(app, ["test-rules", str(rules_path), str(csv_path)])
    assert res_table.exit_code == 0
    assert "Rule Evaluation: 2 rules evaluated across 200 records" in res_table.output
    assert "R_HIGH" in res_table.output
    assert "R_LOW" in res_table.output

    # 2. JSON output with output file destination
    out_file = tmp_path / "out_report.json"
    res_json = runner.invoke(
        app,
        ["test-rules", str(rules_path), str(csv_path), "--json", "--output", str(out_file)],
    )
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.output)
    assert parsed["total_records"] == 200
    assert parsed["total_rules"] == 2
    assert parsed["matched_records"] == 200
    assert parsed["match_rate"] == 1.0

    file_parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert file_parsed["matched_records"] == 200


def test_rules_cli_errors(tmp_path: Path) -> None:
    data_path = tmp_path / "dummy.csv"
    pd.DataFrame({"Amount": [1.0, 2.0]}).to_csv(data_path, index=False)

    bad_rules = tmp_path / "bad_rules.json"
    bad_rules.write_text("{invalid json", encoding="utf-8")

    # Syntax error in rules file
    res_bad_rules = runner.invoke(app, ["test-rules", str(bad_rules), str(data_path)])
    assert res_bad_rules.exit_code == 2
    assert "Failed to load rules" in res_bad_rules.output

    # Nonexistent rules file
    res_missing_rules = runner.invoke(
        app, ["test-rules", str(tmp_path / "missing.json"), str(data_path)]
    )
    assert res_missing_rules.exit_code == 2

    # Nonexistent data file
    good_rules = tmp_path / "good.json"
    RuleSet(rules=()).save_file(good_rules)
    res_missing_data = runner.invoke(
        app, ["test-rules", str(good_rules), str(tmp_path / "missing.csv")]
    )
    assert res_missing_data.exit_code == 2

    # Output already exists without overwrite
    existing_out = tmp_path / "existing.json"
    existing_out.write_text("{}", encoding="utf-8")
    res_exist = runner.invoke(
        app,
        ["test-rules", str(good_rules), str(data_path), "--output", str(existing_out)],
    )
    assert res_exist.exit_code == 2
    assert "Output already exists" in res_exist.output


def test_compute_velocity_cli_success(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    df = pd.DataFrame(
        {
            "card_id": ["c1", "c2", "c1", "c1"],
            "Time": [10.0, 20.0, 50.0, 100.0],
            "Amount": [100.0, 50.0, 200.0, 150.0],
            "V1": [0.1, 0.2, 0.3, 0.4],
        }
    )
    df.to_csv(data_path, index=False)

    out_csv = tmp_path / "enriched.csv"
    result = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(data_path),
            "--output",
            str(out_csv),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    assert summary["rows_processed"] == 4
    assert summary["distinct_entities"] == 2
    assert summary["features_generated_count"] > 0
    assert out_csv.exists()

    enriched_df = pd.read_csv(out_csv)
    assert len(enriched_df) == 4
    assert "velocity_count_5m" in enriched_df.columns
    assert "velocity_sum_5m" in enriched_df.columns

    # Test table output
    out_table_csv = tmp_path / "enriched_table.csv"
    table_result = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(data_path),
            "--output",
            str(out_table_csv),
        ],
    )
    assert table_result.exit_code == 0
    assert "Velocity Feature Enrichment Complete" in table_result.output
    assert "Rows processed:       4" in table_result.output


def test_compute_velocity_cli_custom_config_and_windows(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    df = pd.DataFrame(
        {
            "card_id": ["c1", "c1"],
            "Time": [10.0, 50.0],
            "Amount": [100.0, 200.0],
        }
    )
    df.to_csv(data_path, index=False)

    config_path = tmp_path / "custom_velocity.json"
    cfg = VelocityConfig(
        windows=(VelocityWindow(duration_seconds=120.0, name="2m"),),
    )
    cfg.save_file(config_path)

    out_csv = tmp_path / "custom_enriched.csv"
    res = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(data_path),
            "--output",
            str(out_csv),
            "--config",
            str(config_path),
            "--windows",
            "60,300",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    summary = json.loads(res.stdout)
    assert summary["windows"] == ["1m", "5m"]
    enriched = pd.read_csv(out_csv)
    assert "velocity_count_1m" in enriched.columns
    assert "velocity_count_5m" in enriched.columns


def test_compute_velocity_cli_errors(tmp_path: Path) -> None:
    data_path = tmp_path / "transactions.csv"
    df = pd.DataFrame(
        {
            "Time": [10.0, 20.0],
            "Amount": [50.0, 100.0],
        }
    )
    df.to_csv(data_path, index=False)

    out_csv = tmp_path / "enriched.csv"
    out_csv.write_text("existing", encoding="utf-8")

    # Output already exists without overwrite
    res_exist = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(data_path),
            "--output",
            str(out_csv),
        ],
    )
    assert res_exist.exit_code == 2
    assert "Output already exists" in res_exist.output

    # Malformed config file
    bad_cfg = tmp_path / "malformed.json"
    bad_cfg.write_text("{invalid json", encoding="utf-8")
    res_bad_cfg = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(data_path),
            "--output",
            str(tmp_path / "out2.csv"),
            "--config",
            str(bad_cfg),
        ],
    )
    assert res_bad_cfg.exit_code == 2
    assert "Failed to load velocity configuration" in res_bad_cfg.output

    # Invalid windows string
    res_bad_win = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(data_path),
            "--output",
            str(tmp_path / "out3.csv"),
            "--windows",
            "not_numbers",
        ],
    )
    assert res_bad_win.exit_code == 2
    assert "Invalid window specification" in res_bad_win.output

    # Empty data
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(empty_csv, index=False)
    res_empty = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(empty_csv),
            "--output",
            str(tmp_path / "out4.csv"),
        ],
    )
    assert res_empty.exit_code == 2

    # Missing required timestamp column
    bad_cols_csv = tmp_path / "bad_cols.csv"
    pd.DataFrame({"V1": [1.0, 2.0]}).to_csv(bad_cols_csv, index=False)
    res_bad_cols = runner.invoke(
        app,
        [
            "compute-velocity",
            "--data",
            str(bad_cols_csv),
            "--output",
            str(tmp_path / "out5.csv"),
        ],
    )
    assert res_bad_cols.exit_code == 2
    assert "Velocity computation failed" in res_bad_cols.output


def test_cli_calibrate_eval_basic_and_json(
    trained_artifact: Path,
    tmp_path: Path,
) -> None:
    data_csv = tmp_path / "eval_data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_csv, index=False)

    # Human-readable table
    res_table = runner.invoke(
        app,
        ["calibrate-eval", str(trained_artifact), str(data_csv)],
    )
    assert res_table.exit_code == 0
    assert "Calibration Surveillance Diagnostics" in res_table.output
    assert "Expected Calibration Error:" in res_table.output
    assert "Brier Score:" in res_table.output

    # JSON output and output file saving
    report_file = tmp_path / "cal_report.json"
    res_json = runner.invoke(
        app,
        [
            "calibrate-eval",
            str(trained_artifact),
            str(data_csv),
            "--bins",
            "5",
            "--strategy",
            "quantile",
            "--output",
            str(report_file),
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.output)
    assert payload["strategy"] == "quantile"
    assert payload["bins"] >= 2
    assert len(payload["detail"]) == payload["bins"]
    assert "expected_calibration_error" in payload
    assert report_file.exists()

    # Re-running with existing output without overwrite fails
    res_no_ovw = runner.invoke(
        app,
        ["calibrate-eval", str(trained_artifact), str(data_csv), "--output", str(report_file)],
    )
    assert res_no_ovw.exit_code == 2

    # Re-running with --overwrite succeeds
    res_ovw = runner.invoke(
        app,
        [
            "calibrate-eval",
            str(trained_artifact),
            str(data_csv),
            "--output",
            str(report_file),
            "--overwrite",
        ],
    )
    assert res_ovw.exit_code == 0


def test_cli_calibrate_eval_baseline_and_drift(
    trained_artifact: Path,
    tmp_path: Path,
) -> None:
    data_csv = tmp_path / "eval_data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_csv, index=False)

    baseline_file = tmp_path / "baseline.json"
    res_base = runner.invoke(
        app,
        ["calibrate-eval", str(trained_artifact), str(data_csv), "--output", str(baseline_file)],
    )
    assert res_base.exit_code == 0

    # Compare against identical baseline -> no drift
    res_comp = runner.invoke(
        app,
        [
            "calibrate-eval",
            str(trained_artifact),
            str(data_csv),
            "--baseline",
            str(baseline_file),
            "--fail-on-drift",
        ],
    )
    assert res_comp.exit_code == 0
    assert "Calibration Drift:          STABLE" in res_comp.output

    # Compare against an altered baseline that trips drift
    base_data = json.loads(baseline_file.read_text(encoding="utf-8"))
    base_data["expected_calibration_error"] = 0.99
    base_data["max_calibration_error"] = 0.99
    drifted_base_file = tmp_path / "drifted_baseline.json"
    drifted_base_file.write_text(json.dumps(base_data), encoding="utf-8")

    res_drift = runner.invoke(
        app,
        [
            "calibrate-eval",
            str(trained_artifact),
            str(data_csv),
            "--baseline",
            str(drifted_base_file),
            "--fail-on-drift",
        ],
    )
    assert res_drift.exit_code == 2
    assert "Calibration drift detected" in res_drift.output


def test_cli_calibrate_eval_error_handling(
    trained_artifact: Path,
    tmp_path: Path,
) -> None:
    data_csv = tmp_path / "eval_data.csv"
    generate_synthetic_data(rows=200, random_state=42).to_csv(data_csv, index=False)

    # Missing model
    res_no_mod = runner.invoke(
        app,
        ["calibrate-eval", str(tmp_path / "missing_model"), str(data_csv)],
    )
    assert res_no_mod.exit_code != 0

    # Corrupt model directory
    corrupt_model = tmp_path / "corrupt_model"
    corrupt_model.mkdir()
    (corrupt_model / "model.joblib").write_bytes(b"garbage")
    res_corrupt_mod = runner.invoke(app, ["calibrate-eval", str(corrupt_model), str(data_csv)])
    assert res_corrupt_mod.exit_code == 2
    assert "Failed to load model" in res_corrupt_mod.output

    # Missing data
    res_no_dat = runner.invoke(
        app,
        ["calibrate-eval", str(trained_artifact), str(tmp_path / "missing.csv")],
    )
    assert res_no_dat.exit_code != 0

    # Corrupt CSV
    bad_csv = tmp_path / "bad_data.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [5, 6]}).to_csv(bad_csv, index=False)
    res_bad_csv = runner.invoke(app, ["calibrate-eval", str(trained_artifact), str(bad_csv)])
    assert res_bad_csv.exit_code == 2
    assert "Failed to load dataset" in res_bad_csv.output

    # Bad baseline file
    bad_base = tmp_path / "bad_baseline.json"
    bad_base.write_text("invalid json", encoding="utf-8")
    res_bad_base = runner.invoke(
        app,
        [
            "calibrate-eval",
            str(trained_artifact),
            str(data_csv),
            "--baseline",
            str(bad_base),
        ],
    )
    assert res_bad_base.exit_code == 2

    # Baseline with nested "diagnostics" payload
    base_file = tmp_path / "nested_base.json"
    base_diag = CalibrationDiagnostics(
        rows=100,
        bins=2,
        strategy="uniform",
        brier_score=0.1,
        expected_calibration_error=0.05,
        max_calibration_error=0.05,
        root_mean_squared_error=0.05,
        reliability=0.01,
        resolution=0.01,
        uncertainty=0.01,
        monotonicity_violations=0,
        detail=(),
    )
    base_file.write_text(json.dumps({"diagnostics": base_diag.to_dict()}), encoding="utf-8")
    res_nested = runner.invoke(
        app,
        [
            "calibrate-eval",
            str(trained_artifact),
            str(data_csv),
            "--baseline",
            str(base_file),
        ],
    )
    assert res_nested.exit_code == 0


def test_cli_recalibrate_basic_and_json(
    trained_artifact: Path,
    tmp_path: Path,
) -> None:
    cal_data_csv = tmp_path / "cal_data.csv"
    generate_synthetic_data(rows=250, random_state=123).to_csv(cal_data_csv, index=False)

    out_artifact = tmp_path / "recal_model"
    res_recal = runner.invoke(
        app,
        [
            "recalibrate",
            str(trained_artifact),
            str(cal_data_csv),
            "--output",
            str(out_artifact),
            "--method",
            "sigmoid",
            "--json",
        ],
    )
    assert res_recal.exit_code == 0
    summary = json.loads(res_recal.output)
    assert summary["method"] == "sigmoid"
    assert "pre_calibration" in summary
    assert "post_calibration" in summary
    assert (out_artifact / "model.joblib").exists()

    # Load and verify recalibrated artifact
    loaded_recal = load_model(out_artifact)
    assert loaded_recal.recalibrator is not None
    assert loaded_recal.recalibrator.method.value == "sigmoid"

    # Overwrite protection
    res_no_ovw = runner.invoke(
        app,
        [
            "recalibrate",
            str(trained_artifact),
            str(cal_data_csv),
            "--output",
            str(out_artifact),
        ],
    )
    assert res_no_ovw.exit_code == 2

    # Overwrite succeeds
    res_ovw = runner.invoke(
        app,
        [
            "recalibrate",
            str(trained_artifact),
            str(cal_data_csv),
            "--output",
            str(out_artifact),
            "--method",
            "isotonic",
            "--overwrite",
        ],
    )
    assert res_ovw.exit_code == 0
    assert "Post-Hoc Model Recalibration Complete" in res_ovw.output
    loaded_iso = load_model(out_artifact)
    assert loaded_iso.recalibrator is not None
    assert loaded_iso.recalibrator.method.value == "isotonic"

    # Temperature and no retune threshold
    out_temp = tmp_path / "temp_model"
    res_temp = runner.invoke(
        app,
        [
            "recalibrate",
            str(trained_artifact),
            str(cal_data_csv),
            "--output",
            str(out_temp),
            "--method",
            "temperature",
            "--no-retune-threshold",
            "--json",
        ],
    )
    assert res_temp.exit_code == 0
    loaded_temp = load_model(out_temp)
    assert loaded_temp.recalibrator is not None
    assert loaded_temp.recalibrator.method.value == "temperature"


def test_cli_recalibrate_error_handling(
    trained_artifact: Path,
    tmp_path: Path,
) -> None:
    cal_data_csv = tmp_path / "cal_data.csv"
    generate_synthetic_data(rows=250, random_state=123).to_csv(cal_data_csv, index=False)

    # Missing model
    res_bad_mod = runner.invoke(
        app,
        [
            "recalibrate",
            str(tmp_path / "nonexistent_model"),
            str(cal_data_csv),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert res_bad_mod.exit_code != 0

    # Corrupt model directory
    corrupt_model = tmp_path / "corrupt_model"
    corrupt_model.mkdir()
    (corrupt_model / "model.joblib").write_bytes(b"garbage")
    res_corrupt_mod = runner.invoke(
        app,
        [
            "recalibrate",
            str(corrupt_model),
            str(cal_data_csv),
            "--output",
            str(tmp_path / "out_corrupt"),
        ],
    )
    assert res_corrupt_mod.exit_code == 2
    assert "Failed to load model" in res_corrupt_mod.output

    # Missing data
    res_bad_dat = runner.invoke(
        app,
        [
            "recalibrate",
            str(trained_artifact),
            str(tmp_path / "nonexistent.csv"),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert res_bad_dat.exit_code != 0

    # Corrupt dataset
    bad_csv = tmp_path / "bad_data.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [5, 6]}).to_csv(bad_csv, index=False)
    res_corrupt_csv = runner.invoke(
        app,
        [
            "recalibrate",
            str(trained_artifact),
            str(bad_csv),
            "--output",
            str(tmp_path / "out_corrupt_csv"),
        ],
    )
    assert res_corrupt_csv.exit_code == 2
    assert "Failed to load dataset" in res_corrupt_csv.output

    # Recalibration failure
    with patch(
        "fraud_detection.cli.recalibrate_model",
        side_effect=ValueError("Simulated calibration failure"),
    ):
        res_fail = runner.invoke(
            app,
            [
                "recalibrate",
                str(trained_artifact),
                str(cal_data_csv),
                "--output",
                str(tmp_path / "out_fail"),
            ],
        )
        assert res_fail.exit_code == 2
        assert "Model recalibration failed" in res_fail.output

    # Save failure
    with patch(
        "fraud_detection.cli.save_model", side_effect=ModelArtifactError("Simulated save failure")
    ):
        res_save_fail = runner.invoke(
            app,
            [
                "recalibrate",
                str(trained_artifact),
                str(cal_data_csv),
                "--output",
                str(tmp_path / "out_save_fail"),
            ],
        )
        assert res_save_fail.exit_code == 2
        assert "Failed to save recalibrated model" in res_save_fail.output


def test_cli_route_eval_help() -> None:
    import re

    res = runner.invoke(app, ["route-eval", "--help"])
    assert res.exit_code == 0
    clean_output = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", res.output)
    assert "--champion" in clean_output
    assert "--challenger" in clean_output
    assert "--data" in clean_output
    assert "Evaluate decision discrepancies" in clean_output
    assert "--json" in clean_output
    assert "--output" in clean_output


def test_cli_route_eval_csv_and_json(
    tmp_path: Path,
    trained_artifact: Path,
) -> None:
    # Prepare challenger model
    base_model = load_model(trained_artifact)
    challenger = deepcopy(base_model)
    challenger.metadata["dataset_fingerprint"] = "c" * 64
    chall_path = tmp_path / "challenger_artifact"
    save_model(challenger, chall_path)

    # Prepare evaluation data CSV
    eval_df = generate_synthetic_data(rows=200, random_state=42)
    data_csv = tmp_path / "eval_data.csv"
    eval_df.to_csv(data_csv, index=False)

    # 1. Text output
    res_text = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(chall_path),
            "--data",
            str(data_csv),
        ],
    )
    assert res_text.exit_code == 0
    assert "Canary Multi-Model Divergence Evaluation Report" in res_text.output
    assert "Champion Version:" in res_text.output
    assert "Challenger Version:" in res_text.output
    assert "Decision Flips:" in res_text.output
    assert "Rollout Recommendation:" in res_text.output

    # 2. JSON output and file
    out_json = tmp_path / "report.json"
    res_json = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(chall_path),
            "--data",
            str(data_csv),
            "--json",
            "--output",
            str(out_json),
        ],
    )
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert data["total_samples"] == 200
    assert "flip_rate" in data
    assert "mean_probability_divergence" in data
    assert out_json.exists()


def test_cli_route_eval_jsonl_audit_input(
    tmp_path: Path,
    trained_artifact: Path,
) -> None:
    base_model = load_model(trained_artifact)
    challenger = deepcopy(base_model)
    challenger.metadata["dataset_fingerprint"] = "c" * 64
    chall_path = tmp_path / "challenger_audit_eval"
    save_model(challenger, chall_path)

    # Generate synthetic audit JSONL
    eval_df = generate_synthetic_data(rows=200, random_state=99)
    audit_file = tmp_path / "audit_events.jsonl"
    records = eval_df.drop(columns="Class", errors="ignore").to_dict(orient="records")
    with audit_file.open("w", encoding="utf-8") as f:
        for rec in records:
            event = {
                "event_type": "scoring",
                "payload": {"features": [rec]},
            }
            f.write(json.dumps(event) + "\n")

    res = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(chall_path),
            "--data",
            str(audit_file),
            "--json",
        ],
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["total_samples"] == 200


def test_cli_route_eval_fail_on_discrepancy(
    tmp_path: Path,
    trained_artifact: Path,
) -> None:
    base_model = load_model(trained_artifact)
    divergent = deepcopy(base_model)
    divergent.metadata["dataset_fingerprint"] = "d" * 64
    divergent.threshold = 0.01  # will trigger flips against normal threshold
    div_path = tmp_path / "divergent_artifact"
    save_model(divergent, div_path)

    eval_df = generate_synthetic_data(rows=200, random_state=12)
    data_csv = tmp_path / "eval_div.csv"
    eval_df.to_csv(data_csv, index=False)

    res = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(div_path),
            "--data",
            str(data_csv),
            "--max-discrepancy-rate",
            "0.01",
            "--min-evaluations",
            "5",
            "--fail-on-discrepancy",
        ],
    )
    assert res.exit_code == 1
    assert "Safeguard Tripped:           True" in res.output


def test_cli_route_eval_errors(
    tmp_path: Path,
    trained_artifact: Path,
) -> None:
    # 1. Invalid champion
    res1 = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(tmp_path / "nonexistent"),
            "--challenger",
            str(trained_artifact),
            "--data",
            str(tmp_path / "data.csv"),
        ],
    )
    assert res1.exit_code != 0

    # 2. Corrupt data
    bad_data = tmp_path / "bad.csv"
    bad_data.write_text("not,a,valid,csv\n1\n", encoding="utf-8")
    res2 = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(trained_artifact),
            "--data",
            str(bad_data),
        ],
    )
    assert res2.exit_code == 2

    # 3. Empty JSONL
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n\n", encoding="utf-8")
    res3 = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(trained_artifact),
            "--data",
            str(empty_jsonl),
        ],
    )
    assert res3.exit_code == 2
    assert "No valid transaction features" in res3.output

    # 4. Output exists without overwrite
    existing_out = tmp_path / "exists.json"
    existing_out.write_text("{}", encoding="utf-8")
    valid_data = tmp_path / "valid.csv"
    generate_synthetic_data(rows=200).to_csv(valid_data, index=False)
    res4 = runner.invoke(
        app,
        [
            "route-eval",
            "--champion",
            str(trained_artifact),
            "--challenger",
            str(trained_artifact),
            "--data",
            str(valid_data),
            "--output",
            str(existing_out),
        ],
    )
    assert res4.exit_code == 2
    assert "Output already exists" in res4.output


def test_cli_serve_routing_options(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_path = tmp_path / "artifact"
    artifact_path.mkdir()
    chall_path = tmp_path / "challenger"
    chall_path.mkdir()

    created: dict[str, Any] = {}

    def fake_load_model(_path: Path | str) -> object:
        return object()

    def fake_create_app(**kwargs: Any) -> object:
        created.update(kwargs)
        return object()

    def fake_run(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr("fraud_detection.cli.load_model", fake_load_model)
    monkeypatch.setattr("fraud_detection.api.create_app", fake_create_app)
    monkeypatch.setattr("fraud_detection.cli.uvicorn.run", fake_run)

    # Valid routing options
    served = runner.invoke(
        app,
        [
            "serve",
            str(artifact_path),
            "--challenger-model",
            str(chall_path),
            "--routing-strategy",
            "canary",
            "--challenger-weight",
            "0.15",
            "--routing-entity-key",
            "card_id",
            "--canary-max-discrepancy",
            "0.10",
            "--canary-max-divergence",
            "0.20",
        ],
    )
    assert served.exit_code == 0, served.output
    assert created["challenger_model_path"] == chall_path
    assert created["routing_strategy"].value == "canary"
    assert created["challenger_weight"] == 0.15
    assert created["routing_entity_key"] == "card_id"
    assert created["canary_max_discrepancy"] == 0.10
    assert created["canary_max_divergence"] == 0.20

    # Invalid routing strategy
    invalid = runner.invoke(
        app,
        [
            "serve",
            str(artifact_path),
            "--routing-strategy",
            "nonexistent_strategy",
        ],
    )
    assert invalid.exit_code == 2
    assert "Invalid --routing-strategy" in invalid.output


def test_cli_feature_join_command(tmp_path: Path) -> None:
    obs_df = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u1"],
            "Time": [10.0, 20.0, 30.0],
            "Amount": [100.0, 50.0, 75.0],
        }
    )
    obs_file = tmp_path / "obs.csv"
    obs_df.to_csv(obs_file, index=False)

    view = FeatureView(
        name="user_view",
        entity_key="user_id",
        features=(
            FeatureDefinition(
                name="user_risk",
                feature_type=FeatureType.FLOAT,
                default_value=0.1,
            ),
        ),
    )
    store = FileFeatureStore(views=[view])
    store.put_snapshot(
        "user_view",
        FeatureSnapshot(entity_id="u1", timestamp=5.0, values={"user_risk": 0.9}),
    )
    store_file = tmp_path / "store.json"
    store.save_to_file(store_file)

    out_file = tmp_path / "enriched.csv"
    result = runner.invoke(
        app,
        [
            "feature-join",
            str(obs_file),
            "--store",
            str(store_file),
            "--output",
            str(out_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Point-in-Time Feature Join Completed" in result.output
    assert out_file.exists()
    enriched = pd.read_csv(out_file)
    assert "user_risk" in enriched.columns
    assert enriched.loc[0, "user_risk"] == 0.9
    assert enriched.loc[1, "user_risk"] == 0.1

    # Overwrite protection
    blocked = runner.invoke(
        app,
        [
            "feature-join",
            str(obs_file),
            "--store",
            str(store_file),
            "--output",
            str(out_file),
        ],
    )
    assert blocked.exit_code == 2

    # Invalid file
    bad = runner.invoke(
        app,
        [
            "feature-join",
            str(tmp_path / "missing.csv"),
            "--store",
            str(store_file),
        ],
    )
    assert bad.exit_code == 2


def test_cli_feature_check_command(tmp_path: Path) -> None:
    import numpy as np

    np.random.seed(42)
    ref_df = pd.DataFrame(
        {
            "feat_a": np.random.normal(0, 1, 200),
            "feat_b": np.random.normal(5, 2, 200),
        }
    )
    curr_df = pd.DataFrame(
        {
            "feat_a": np.random.normal(0, 1, 200),
            "feat_b": np.random.normal(25, 2, 200),
        }
    )
    ref_file = tmp_path / "ref.csv"
    curr_file = tmp_path / "curr.csv"
    ref_df.to_csv(ref_file, index=False)
    curr_df.to_csv(curr_file, index=False)

    # Standard human-readable output
    res = runner.invoke(
        app,
        [
            "feature-check",
            "--reference",
            str(ref_file),
            "--current",
            str(curr_file),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Training-Serving Feature Skew Report" in res.output
    assert "feat_b" in res.output

    # JSON output with file export
    json_out = tmp_path / "skew_report.json"
    res_json = runner.invoke(
        app,
        [
            "feature-check",
            "--reference",
            str(ref_file),
            "--current",
            str(curr_file),
            "--json",
            "--output",
            str(json_out),
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    report = json.loads(res_json.output)
    assert report["overall_status"] in ("drifted", "warning")
    assert json_out.exists()

    # Fail on skew option when critical drift occurs
    res_fail = runner.invoke(
        app,
        [
            "feature-check",
            "--reference",
            str(ref_file),
            "--current",
            str(curr_file),
            "--fail-on-skew",
        ],
    )
    assert res_fail.exit_code == 1


def test_cli_serve_feature_store_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact_path = tmp_path / "artifact"
    artifact_path.mkdir()
    store_path = tmp_path / "store.json"
    store_path.write_text("{}", encoding="utf-8")
    created: dict[str, Any] = {}

    def fake_load_model(_p: Path | str) -> object:
        return object()

    def fake_create_app(**kwargs: Any) -> object:
        created.update(kwargs)
        return object()

    def fake_run(*_a: Any, **_kw: Any) -> None:
        return None

    monkeypatch.setattr("fraud_detection.cli.load_model", fake_load_model)
    monkeypatch.setattr("fraud_detection.api.create_app", fake_create_app)
    monkeypatch.setattr("fraud_detection.cli.uvicorn.run", fake_run)

    res = runner.invoke(
        app,
        [
            "serve",
            str(artifact_path),
            "--feature-store",
            str(store_path),
        ],
    )
    assert res.exit_code == 0, res.output
    assert created["feature_store_path"] == store_path


def test_cli_pipeline_eval_success(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "eval_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    result = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["total_evaluated"] == 250
    assert report["pipeline_name"] == "production_fraud_pipeline"
    assert report["node_count"] == 5
    assert "decisions" in report
    assert "ALLOW" in report["decisions"]
    assert "latency_ms" in report
    assert "mean" in report["latency_ms"]
    assert "stage_latency_ms" in report
    assert "inference" in report["stage_latency_ms"]
    assert "action" in report["stage_latency_ms"]


def test_cli_pipeline_eval_table_output_and_file(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "eval_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)
    out_file = tmp_path / "pipeline_report.json"

    result = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--max-records",
            "50",
            "--output",
            str(out_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Decision Graph Pipeline Evaluation Report:" in result.output
    assert "Evaluated: 50 transactions" in result.output
    assert "Stage Latencies" in result.output
    assert out_file.exists()

    saved_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved_data["total_evaluated"] == 50


def test_cli_pipeline_eval_with_rules_and_velocity(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "eval_data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "rule_id": "rule_high_amount",
                        "name": "High Amount Deny",
                        "description": "Deny amounts over 5000",
                        "action": "DENY",
                        "priority": 100,
                        "conditions": [{"field": "Amount", "operator": ">", "value": 5000.0}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    vel_path = tmp_path / "velocity.json"
    vel_path.write_text(
        json.dumps(
            {
                "entity_key": "card_id",
                "windows": [
                    {
                        "duration_seconds": 3600.0,
                        "aggregations": ["count", "sum"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--rules",
            str(rules_path),
            "--velocity-config",
            str(vel_path),
            "--json",
            "--fail-on-degraded",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["total_evaluated"] == 250
    assert data["degraded_count"] == 0


def test_cli_pipeline_eval_missing_model_or_input(tmp_path: Path) -> None:
    missing_model = tmp_path / "non_existent_model"
    data_path = tmp_path / "data.csv"
    data_path.write_text("Time,Amount\n0,10.0\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(missing_model),
            "--input",
            str(data_path),
        ],
    )
    assert result.exit_code != 0


def test_cli_pipeline_eval_corrupt_configs(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{corrupt json", encoding="utf-8")

    # Bad rules
    res_r = runner.invoke(
        app,
        ["pipeline-eval", "-m", str(trained_artifact), "-i", str(data_path), "-r", str(bad_file)],
    )
    assert res_r.exit_code == 2
    assert "Failed to load rules" in res_r.output

    # Bad feature store
    res_fs = runner.invoke(
        app,
        ["pipeline-eval", "-m", str(trained_artifact), "-i", str(data_path), "-fs", str(bad_file)],
    )
    assert res_fs.exit_code == 2
    assert "Failed to load feature store" in res_fs.output

    # Bad velocity
    res_vc = runner.invoke(
        app,
        ["pipeline-eval", "-m", str(trained_artifact), "-i", str(data_path), "-vc", str(bad_file)],
    )
    assert res_vc.exit_code == 2
    assert "Failed to load velocity config" in res_vc.output


def test_cli_pipeline_eval_with_cache_and_speculation(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    # 1. JSON report with cache and speculative evaluation enabled
    res_json = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--enable-cache",
            "--cache-size",
            "200",
            "--cache-ttl",
            "120.0",
            "--speculative",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    report = json.loads(res_json.stdout)
    assert report["total_evaluated"] == 250
    assert "cache" in report
    assert report["cache"]["enabled"] is True
    assert report["cache"]["max_size"] == 200
    assert report["cache"]["misses"] >= 1
    assert "hit_ratio" in report["cache"]
    assert "speculative" in report
    assert report["speculative"]["enabled"] is True
    assert "executed" in report["speculative"]
    assert "hits" in report["speculative"]

    # 2. Text table report displaying cache and speculative telemetry
    res_text = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--max-records",
            "20",
            "--enable-cache",
            "--speculative",
        ],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "Cache: Hits=" in res_text.output
    assert "Speculative Inference: Executed=" in res_text.output


def test_cli_pipeline_eval_rejects_corrupt_model_and_empty_input(
    tmp_path: Path, trained_artifact: Path
) -> None:
    data_path = tmp_path / "data.csv"
    generate_synthetic_data(rows=250, random_state=42).to_csv(data_path, index=False)

    corrupt_model_dir = tmp_path / "corrupt_model"
    corrupt_model_dir.mkdir()
    res_model = runner.invoke(
        app,
        ["pipeline-eval", "-m", str(corrupt_model_dir), "-i", str(data_path)],
    )
    assert res_model.exit_code == 2
    assert "Failed to load model" in res_model.output

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    res_csv = runner.invoke(
        app,
        ["pipeline-eval", "-m", str(trained_artifact), "-i", str(empty_csv)],
    )
    assert res_csv.exit_code == 2
    assert "Failed to read input dataset" in res_csv.output


def test_cli_pipeline_replay_and_counterfactual(tmp_path: Path, trained_artifact: Path) -> None:
    df = generate_synthetic_data(rows=250, random_state=42)
    feature_cols = [c for c in df.columns if c != "Class"]
    rec1 = {str(k): float(v) for k, v in df[feature_cols].iloc[0].to_dict().items()}
    rec2 = {str(k): float(v) for k, v in df[feature_cols].iloc[1].to_dict().items()}

    audit_log = tmp_path / "audit_replay.jsonl"
    ev = {
        "event_id": "cli_ev_1",
        "event_type": "scoring",
        "payload": {
            "review_threshold": 0.3,
            "deny_threshold": 0.7,
            "predictions": [
                {"fraud_probability": 0.95, "decision": "DENY", "is_fraud": True},
                {"fraud_probability": 0.05, "decision": "ALLOW", "is_fraud": False},
            ],
            "features": [rec1, rec2],
        },
    }
    audit_log.write_text(json.dumps(ev) + "\n", encoding="utf-8")

    report_out = tmp_path / "replay_report.json"
    audit_sink_out = tmp_path / "replay_events.jsonl"

    # 1. pipeline-replay JSON output + file output + audit sink output
    res_json = runner.invoke(
        app,
        [
            "pipeline-replay",
            str(audit_log),
            "--model",
            str(trained_artifact),
            "--output",
            str(report_out),
            "--audit-log",
            str(audit_sink_out),
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    rep_data = json.loads(res_json.stdout)
    assert rep_data["total_transactions"] == 2
    assert report_out.is_file()
    assert audit_sink_out.is_file()

    # 2. pipeline-replay text output + fail-on-divergence
    res_text = runner.invoke(
        app,
        [
            "pipeline-replay",
            str(audit_log),
            "--model",
            str(trained_artifact),
            "--tolerance",
            "0.0",
            "--fail-on-divergence",
        ],
    )
    assert res_text.exit_code == 1
    assert "Decision Graph Pipeline Replay Report:" in res_text.output
    assert "Transition Matrix (Logged -> Replayed):" in res_text.output

    # 3. pipeline-replay validation errors
    bad_prec = runner.invoke(
        app,
        [
            "pipeline-replay",
            str(audit_log),
            "--model",
            str(trained_artifact),
            "--rule-precedence",
            "invalid_prec",
        ],
    )
    assert bad_prec.exit_code == 2
    assert "Invalid --rule-precedence" in bad_prec.output

    bad_rules = tmp_path / "corrupt_rules.json"
    bad_rules.write_text("{bad", encoding="utf-8")
    res_bad_rules = runner.invoke(
        app,
        [
            "pipeline-replay",
            str(audit_log),
            "--model",
            str(trained_artifact),
            "--rules",
            str(bad_rules),
        ],
    )
    assert res_bad_rules.exit_code == 2
    assert "Failed to load rules" in res_bad_rules.output

    # 4. pipeline-counterfactual JSON and text output
    cf_out = tmp_path / "cf_report.json"
    res_cf_json = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(audit_log),
            "--candidate-review",
            "0.25",
            "--candidate-deny",
            "0.65",
            "--output",
            str(cf_out),
            "--json",
        ],
    )
    assert res_cf_json.exit_code == 0, res_cf_json.output
    cf_data = json.loads(res_cf_json.stdout)
    assert cf_data["rows"] == 2
    assert cf_out.is_file()

    res_cf_text = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(audit_log),
            "--candidate-review",
            "0.25",
            "--candidate-deny",
            "0.65",
            "--baseline-review",
            "0.4",
            "--baseline-deny",
            "0.8",
        ],
    )
    assert res_cf_text.exit_code == 0, res_cf_text.output
    assert "Pipeline Counterfactual Evaluation:" in res_cf_text.output
    assert "Transition Matrix (Baseline -> Candidate):" in res_cf_text.output

    # 5. pipeline-counterfactual validation errors
    bad_cf_1 = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(audit_log),
            "--candidate-review",
            "0.8",
            "--candidate-deny",
            "0.4",
        ],
    )
    assert bad_cf_1.exit_code == 2
    assert "--candidate-review cannot exceed --candidate-deny" in bad_cf_1.output

    bad_cf_2 = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(audit_log),
            "--candidate-review",
            "0.3",
            "--candidate-deny",
            "0.7",
            "--baseline-review",
            "0.4",
        ],
    )
    assert bad_cf_2.exit_code == 2
    assert "Both --baseline-review and --baseline-deny" in bad_cf_2.output

    bad_cf_3 = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(audit_log),
            "--candidate-review",
            "0.3",
            "--candidate-deny",
            "0.7",
            "--baseline-review",
            "0.9",
            "--baseline-deny",
            "0.4",
        ],
    )
    assert bad_cf_3.exit_code == 2
    assert "--baseline-review cannot exceed --baseline-deny" in bad_cf_3.output

    empty_log = tmp_path / "empty_log.jsonl"
    empty_log.write_text("", encoding="utf-8")
    bad_cf_4 = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(empty_log),
            "--candidate-review",
            "0.3",
            "--candidate-deny",
            "0.7",
        ],
    )
    assert bad_cf_4.exit_code == 2
    assert "No valid scoring transactions" in bad_cf_4.output

    # 6. Additional branches: text output with --output, corrupt model, and noisy log
    text_rep_out = tmp_path / "text_rep.json"
    res_text_out = runner.invoke(
        app,
        [
            "pipeline-replay",
            str(audit_log),
            "--model",
            str(trained_artifact),
            "--output",
            str(text_rep_out),
        ],
    )
    assert res_text_out.exit_code == 0, res_text_out.output
    assert "Report written to:" in res_text_out.output

    corrupt_dir = tmp_path / "corrupt_m"
    corrupt_dir.mkdir()
    res_corrupt = runner.invoke(
        app,
        ["pipeline-replay", str(audit_log), "--model", str(corrupt_dir)],
    )
    assert res_corrupt.exit_code == 2
    assert "Failed to load model" in res_corrupt.output

    noisy_log = tmp_path / "noisy.jsonl"
    noisy_lines = [
        "",
        "{invalid json",
        "[]",
        json.dumps({"event_type": "other"}),
        json.dumps({"event_type": "scoring", "payload": "not_a_dict"}),
        json.dumps(
            {
                "event_type": "scoring",
                "payload": {
                    "review_threshold": "bad",
                    "deny_threshold": "bad",
                    "predictions": "bad",
                },
            }
        ),
        json.dumps(
            {
                "event_type": "scoring",
                "payload": {
                    "review_threshold": 0.4,
                    "deny_threshold": 0.8,
                    "predictions": [
                        "not_a_dict",
                        {"fraud_probability": None},
                        {"fraud_probability": "bad_float"},
                        {"fraud_probability": 1.5},
                        {"fraud_probability": 0.75, "is_fraud": True},
                        {"fraud_probability": 0.15, "is_fraud": False},
                    ],
                },
            }
        ),
    ]
    noisy_log.write_text("\n".join(noisy_lines) + "\n", encoding="utf-8")

    cf_text_out = tmp_path / "cf_text_out.json"
    res_noisy_cf = runner.invoke(
        app,
        [
            "pipeline-counterfactual",
            str(noisy_log),
            "--candidate-review",
            "0.3",
            "--candidate-deny",
            "0.7",
            "--output",
            str(cf_text_out),
        ],
    )
    assert res_noisy_cf.exit_code == 0, res_noisy_cf.output
    assert "Report written to:" in res_noisy_cf.output


def test_pipeline_eval_cli_circuit_breaker_options(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "tx.csv"
    generate_synthetic_data(rows=200, random_state=42).iloc[:20].to_csv(data_path, index=False)
    out_file = tmp_path / "eval_cb.json"

    res = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--enable-circuit-breaker",
            "--cb-failure-threshold",
            "3",
            "--cb-recovery-timeout",
            "15.0",
            "--output",
            str(out_file),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["circuit_breaker"]["enabled"] is True
    assert "short_circuits_count" in data["circuit_breaker"]
    assert "summary" in data["circuit_breaker"]

    # Also test text output display
    res_text = runner.invoke(
        app,
        [
            "pipeline-eval",
            "--model",
            str(trained_artifact),
            "--input",
            str(data_path),
            "--enable-circuit-breaker",
        ],
    )
    assert res_text.exit_code == 0
    assert "Circuit Breaker: Short Circuits=" in res_text.output


def test_pipeline_chaos_cli_workflow(tmp_path: Path, trained_artifact: Path) -> None:
    data_path = tmp_path / "tx_chaos.csv"
    generate_synthetic_data(rows=200, random_state=42).iloc[:25].to_csv(data_path, index=False)

    faults_path = tmp_path / "faults.json"
    faults = [
        {
            "node_name": "rules",
            "fault_type": "exception",
            "start_index": 0,
            "end_index": 5,
            "error_message": "CLI Test Injected Chaos",
        }
    ]
    faults_path.write_text(json.dumps(faults), encoding="utf-8")

    out_json = tmp_path / "chaos_out.json"
    audit_path = tmp_path / "chaos_audit.jsonl"

    # Successful run with JSON output and audit logging
    res = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--model",
            str(trained_artifact),
            "--sla-budget-ms",
            "500.0",
            "--enable-circuit-breaker",
            "--cb-failure-threshold",
            "2",
            "--cb-recovery-timeout",
            "0.01",
            "--audit-log",
            str(audit_path),
            "--output",
            str(out_json),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    report = json.loads(res.stdout)
    assert report["total_transactions"] == 25
    assert report["circuit_breaker_enabled"] is True
    assert report["circuit_trips"] >= 1
    assert "rules" in report["stage_metrics"]
    assert out_json.is_file()

    # Check audit log written
    assert audit_path.is_file()
    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    ev = json.loads(lines[0])
    assert ev["event_type"] == "pipeline_chaos"
    assert ev["payload"]["circuit_trips"] >= 1

    # Text output check
    res_text = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--model",
            str(trained_artifact),
        ],
    )
    assert res_text.exit_code == 0
    assert "Pipeline Chaos Resilience Report:" in res_text.output
    assert "Status:" in res_text.output

    # Default model fallback when --model is omitted
    res_default_model = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--max-records",
            "5",
            "--json",
        ],
    )
    assert res_default_model.exit_code == 0, res_default_model.output

    # Failure exits: invalid faults file
    bad_faults = tmp_path / "bad_faults.json"
    bad_faults.write_text('{"not": "a list"}', encoding="utf-8")
    res_bad_faults = runner.invoke(
        app,
        ["pipeline-chaos", "--input", str(data_path), "--faults", str(bad_faults)],
    )
    assert res_bad_faults.exit_code == 2

    # Failure exits: --fail-on-sla-breach
    res_sla_fail = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--sla-budget-ms",
            "0.001",
            "--fail-on-sla-breach",
        ],
    )
    assert res_sla_fail.exit_code == 1

    # Failure exits: --fail-on-unrecovered
    unrecovered_faults = tmp_path / "unrec_faults.json"
    unrec = [
        {
            "node_name": "rules",
            "fault_type": "exception",
            "start_index": 0,
            "end_index": 25,
        }
    ]
    unrecovered_faults.write_text(json.dumps(unrec), encoding="utf-8")
    res_unrec_fail = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(unrecovered_faults),
            "--cb-recovery-timeout",
            "60.0",
            "--fail-on-unrecovered",
        ],
    )
    assert res_unrec_fail.exit_code == 1

    # Text output check with --output option
    res_text_out = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--model",
            str(trained_artifact),
            "--output",
            str(tmp_path / "text_chaos_out.json"),
        ],
    )
    assert res_text_out.exit_code == 0
    assert "Report written to:" in res_text_out.output

    # Error handling: non-existent model
    res_bad_model = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--model",
            str(tmp_path / "non_existent_model_dir"),
        ],
    )
    assert res_bad_model.exit_code == 2
    assert "Failed to load model" in res_bad_model.output

    # Error handling: non-existent rules
    res_bad_rules = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(faults_path),
            "--rules",
            str(tmp_path / "non_existent_rules.json"),
        ],
    )
    assert res_bad_rules.exit_code == 2
    assert "Failed to load rules" in res_bad_rules.output

    # Error handling: empty input dataset triggering pd.read_csv EmptyDataError
    empty_csv = tmp_path / "empty_input.csv"
    empty_csv.write_text("", encoding="utf-8")
    res_bad_input = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(empty_csv),
            "--faults",
            str(faults_path),
        ],
    )
    assert res_bad_input.exit_code == 2
    assert "Failed to read input dataset" in res_bad_input.output

    # Error handling: malformed JSON faults file
    corrupt_faults = tmp_path / "corrupt_faults.json"
    corrupt_faults.write_text("{malformed json", encoding="utf-8")
    res_corrupt_faults = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(corrupt_faults),
        ],
    )
    assert res_corrupt_faults.exit_code == 2
    assert "Failed to read/parse fault specifications" in res_corrupt_faults.output

    # Error handling: simulation failure from unknown target node
    bad_node_faults = tmp_path / "bad_node_faults.json"
    bad_node_faults.write_text(
        json.dumps([{"node_name": "unknown_node", "fault_type": "exception"}]),
        encoding="utf-8",
    )
    res_sim_fail = runner.invoke(
        app,
        [
            "pipeline-chaos",
            "--input",
            str(data_path),
            "--faults",
            str(bad_node_faults),
        ],
    )
    assert res_sim_fail.exit_code == 2
    assert "Chaos simulation failed" in res_sim_fail.output


def test_ingest_labels_cli_workflows(tmp_path: Path) -> None:
    # 1. Ingest from CSV
    csv_path = tmp_path / "delayed_labels.csv"
    csv_content = (
        "transaction_id,event_timestamp,label_timestamp,dispute_type,is_fraud,amount\n"
        "tx_cli_1,1000.0,87400.0,chargeback,True,150.0\n"
        "tx_cli_2,1000.0,90000.0,fraud_dispute,True,200.0\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8")
    out_json = tmp_path / "ingest_report.json"

    res_csv = runner.invoke(
        app,
        ["ingest-labels", "--labels-path", str(csv_path), "--output", str(out_json)],
    )
    assert res_csv.exit_code == 0
    assert "Successfully ingested 2 delayed label(s)" in res_csv.output
    assert out_json.is_file()
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["ingested_count"] == 2
    assert rep["status"] == "success"

    # 2. Ingest from JSONL with --json flag
    jsonl_path = tmp_path / "delayed_labels.jsonl"
    jsonl_content = (
        json.dumps(
            {
                "transaction_id": "tx_cli_3",
                "event_timestamp": 1000.0,
                "label_timestamp": 88000.0,
                "dispute_type": "merchant_inquiry",
                "is_fraud": False,
                "amount": 50.0,
            }
        )
        + "\n"
    )
    jsonl_path.write_text(jsonl_content, encoding="utf-8")

    res_jsonl = runner.invoke(
        app,
        ["ingest-labels", "--labels-path", str(jsonl_path), "--json"],
    )
    assert res_jsonl.exit_code == 0
    parsed = json.loads(res_jsonl.output)
    assert parsed["ingested_count"] == 1

    # 3. Unsupported file extension error handling
    txt_path = tmp_path / "delayed_labels.txt"
    txt_path.write_text("dummy", encoding="utf-8")
    res_unsupported = runner.invoke(
        app,
        ["ingest-labels", "--labels-path", str(txt_path)],
    )
    assert res_unsupported.exit_code == 2
    assert "Unsupported labels file extension" in res_unsupported.output


def test_feedback_surveillance_cli_workflows(tmp_path: Path) -> None:
    # Build audit log and labels
    audit_file = tmp_path / "audit_cli.jsonl"
    audit_lines = [
        json.dumps(
            {
                "event_type": "scoring",
                "timestamp": 1000.0,
                "payload": {
                    "predictions": [
                        {
                            "transaction_id": "tx_c1",
                            "fraud_probability": 0.9,
                            "decision": "deny",
                            "amount": 300.0,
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
                            "transaction_id": "tx_c2",
                            "fraud_probability": 0.05,
                            "decision": "allow",
                            "amount": 80.0,
                        }
                    ]
                },
            }
        ),
    ]
    audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    labels_file = tmp_path / "labels_cli.jsonl"
    labels_lines = [
        json.dumps(
            {
                "transaction_id": "tx_c1",
                "event_timestamp": 1000.0,
                "label_timestamp": 87400.0,
                "dispute_type": "chargeback",
                "is_fraud": True,
                "amount": 300.0,
            }
        ),
        json.dumps(
            {
                "transaction_id": "tx_c2",
                "event_timestamp": 1000.0,
                "label_timestamp": 90000.0,
                "dispute_type": "merchant_inquiry",
                "is_fraud": False,
                "amount": 80.0,
            }
        ),
    ]
    labels_file.write_text("\n".join(labels_lines) + "\n", encoding="utf-8")

    out_surv = tmp_path / "surv_report.json"

    # 1. Normal surveillance run
    res_normal = runner.invoke(
        app,
        [
            "feedback-surveillance",
            "--audit-log",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--target-maturity-level",
            "0.0",
            "--min-transactions",
            "2",
            "--output",
            str(out_surv),
        ],
    )
    assert res_normal.exit_code == 0
    assert "Realized Precision: 1.0000" in res_normal.output
    assert "[POLICY OK]" in res_normal.output
    assert out_surv.is_file()

    # 2. JSON stdout output
    res_json = runner.invoke(
        app,
        [
            "feedback-surveillance",
            "--audit-log",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--target-maturity-level",
            "0.0",
            "--min-transactions",
            "2",
            "--json",
        ],
    )
    assert res_json.exit_code == 0
    parsed = json.loads(res_json.output)
    assert parsed["policy_breached"] is False
    assert parsed["total_matured_transactions"] == 2

    # 3. Retraining trigger gate breach exit code 1
    # Add a false positive to trigger precision drop
    audit_lines.append(
        json.dumps(
            {
                "event_type": "scoring",
                "timestamp": 1000.0,
                "payload": {
                    "predictions": [
                        {
                            "transaction_id": "tx_c3",
                            "fraud_probability": 0.85,
                            "decision": "deny",
                            "amount": 100.0,
                        }
                    ]
                },
            }
        )
    )
    audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    labels_lines.append(
        json.dumps(
            {
                "transaction_id": "tx_c3",
                "event_timestamp": 1000.0,
                "label_timestamp": 88000.0,
                "dispute_type": "friendly_fraud",
                "is_fraud": False,
                "amount": 100.0,
            }
        )
    )
    labels_file.write_text("\n".join(labels_lines) + "\n", encoding="utf-8")

    # Realized precision is now 1/2 = 0.5. With min_precision=0.7 and gate=True, exit code 1
    res_gate = runner.invoke(
        app,
        [
            "feedback-surveillance",
            "--audit-log",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--target-maturity-level",
            "0.0",
            "--min-transactions",
            "2",
            "--min-precision",
            "0.70",
            "--gate",
        ],
    )
    assert res_gate.exit_code == 1
    assert "[RETRAINING TRIGGERED]" in res_gate.output

    # 4. Error handling on invalid parameter
    res_invalid_param = runner.invoke(
        app,
        [
            "feedback-surveillance",
            "--audit-log",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--min-precision",
            "1.5",
        ],
    )
    assert res_invalid_param.exit_code == 2
    assert "Feedback surveillance failed" in res_invalid_param.output


def test_cli_auto_retrain_workflow_and_exit_codes(tmp_path: Path) -> None:
    """Test fraud-detect auto-retrain command end-to-end including exit code gating."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    features_df = raw_df.drop(columns=["Class"])

    # 1. Train and save champion model
    dataset = validate_frame(raw_df)
    champ_cfg = TrainingConfig(estimator=EstimatorType.LOGISTIC_REGRESSION, random_state=42)
    champ_model = train_model(dataset, config=champ_cfg)
    champ_dir = tmp_path / "champion_model"
    save_model(champ_model, champ_dir)

    # 2. Prepare audit log and labels files
    audit_file = tmp_path / "scoring_audit.jsonl"
    labels_file = tmp_path / "labels.jsonl"
    audit_lines = []
    labels_lines = []
    for i, row in raw_df.iterrows():
        tx_id = f"tx_retrain_{i:04d}"
        feat_dict = {c: float(row[c]) for c in features_df.columns}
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
                                "fraud_probability": 0.85 if is_fraud else 0.05,
                                "decision": "deny" if is_fraud else "allow",
                                "amount": float(feat_dict.get("Amount", 50.0)),
                            }
                        ],
                        "features": [feat_dict],
                    },
                }
            )
        )
        labels_lines.append(
            json.dumps(
                {
                    "transaction_id": tx_id,
                    "event_timestamp": 1000.0 + float(i),
                    "label_timestamp": 1000.0 + float(i) + 1800.0,
                    "dispute_type": "chargeback" if is_fraud else "friendly_fraud",
                    "is_fraud": bool(is_fraud),
                    "amount": float(feat_dict.get("Amount", 50.0)),
                }
            )
        )
    audit_file.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    labels_file.write_text("\n".join(labels_lines) + "\n", encoding="utf-8")

    # Keypair for cryptographic attestation
    key_dir = tmp_path / "keys"
    key_dir.mkdir()
    priv_key = key_dir / "ed25519.pem"
    pub_key = key_dir / "ed25519.pub"
    write_keypair(priv_key, pub_key)

    # 3. Success run with --json (exit code 0)
    cand_dir = tmp_path / "candidate_model"
    res_success = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(cand_dir),
            "--estimator",
            "logistic_regression",
            "--signing-key-path",
            str(priv_key),
            "--promote",
            "canary",
            "--canary-percentage",
            "20.0",
            "--min-pr-auc-delta",
            "-0.10",
            "--json",
        ],
    )
    assert res_success.exit_code == 0
    report_data = json.loads(res_success.output)
    assert report_data["status"] == "completed"
    assert report_data["verification_status"] == "passed"
    assert report_data["promoted"] is True
    assert report_data["promotion_type"] == "canary"
    assert (cand_dir / "attestation.json").is_file()

    # 4. Text output run without json flag
    cand_dir_text = tmp_path / "candidate_model_text"
    res_text = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(cand_dir_text),
            "--estimator",
            "logistic_regression",
            "--min-pr-auc-delta",
            "-0.10",
        ],
    )
    assert res_text.exit_code == 0
    assert "Candidate Retraining Complete:" in res_text.output
    assert "PASSED" in res_text.output

    # 5. Candidate safety verification rejection (exit code 3)
    cand_dir_reject = tmp_path / "candidate_rejected"
    res_reject = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(cand_dir_reject),
            "--min-pr-auc-delta",
            "0.99",  # Impossible requirement to trigger safety gate failure
        ],
    )
    assert res_reject.exit_code == 3
    assert "FAILED" in res_reject.output
    # Artifact bundle is preserved for audit trail even when rejected
    assert (cand_dir_reject / "attestation.json").is_file()

    # 6. Exit code 2 on configuration/argument errors
    # Invalid promote option
    res_bad_promote = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(tmp_path / "out"),
            "--promote",
            "invalid_option",
        ],
    )
    assert res_bad_promote.exit_code == 2

    # Invalid canary percentage
    res_bad_pct = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(tmp_path / "out"),
            "--canary-percentage",
            "150.0",
        ],
    )
    assert res_bad_pct.exit_code == 2

    # Malformed hyperparameters json
    res_bad_hparams = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(tmp_path / "out"),
            "--hyperparameters-json",
            "{not_valid_json",
        ],
    )
    assert res_bad_hparams.exit_code == 2

    # Invalid labels extension
    bad_labels_file = tmp_path / "labels.txt"
    bad_labels_file.write_text("dummy")
    res_bad_ext = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(bad_labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert res_bad_ext.exit_code == 2

    # 7. Exit code 1 on dataset materialization failure (empty audit log)
    empty_log = tmp_path / "empty_audit.jsonl"
    empty_log.write_text("")
    res_dataset_err = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(empty_log),
            "--labels-path",
            str(labels_file),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert res_dataset_err.exit_code == 1

    # 8. Promotion via API URL
    cand_dir_api = tmp_path / "candidate_api"
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(
            {"status": "promoted", "message": "Promoted via mock API"}
        ).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        res_api_promo = runner.invoke(
            app,
            [
                "auto-retrain",
                "--audit-log-path",
                str(audit_file),
                "--labels-path",
                str(labels_file),
                "--champion-model-path",
                str(champ_dir),
                "--output-dir",
                str(cand_dir_api),
                "--promote",
                "canary",
                "--min-pr-auc-delta",
                "-0.10",
                "--api-url",
                "http://localhost:8000",
                "--json",
            ],
        )
        assert res_api_promo.exit_code == 0
        parsed_api = json.loads(res_api_promo.output)
        assert parsed_api["promoted"] is True
        assert "Promoted via mock API" in parsed_api["promotion_message"]


def test_cli_auto_retrain_additional_branches(tmp_path: Path) -> None:
    """Test hyperparameters-file, csv labels, report-output, human formatting, and API errors."""
    raw_df = generate_synthetic_data(rows=200, fraud_rate=0.1, random_state=42)
    raw_df["channel"] = [0.0 if i % 2 == 0 else 1.0 for i in range(len(raw_df))]
    champ_dir = tmp_path / "champ_cli2"
    champ_dataset = validate_frame(raw_df)
    champ_cfg = TrainingConfig(estimator=EstimatorType.LOGISTIC_REGRESSION, random_state=42)
    champ_model = train_model(champ_dataset, config=champ_cfg)
    save_model(champ_model, champ_dir)

    # 1. Prepare CSV labels
    labels_csv = tmp_path / "labels.csv"
    with labels_csv.open("w", encoding="utf-8") as f:
        f.write("transaction_id,event_timestamp,label_timestamp,dispute_type,is_fraud,amount\n")
        for idx in range(150):
            is_f = 1 if raw_df.iloc[idx]["Class"] == 1 else 0
            f.write(
                f"tx_{idx},1700000000.0,1700003600.0,chargeback,{is_f},{raw_df.iloc[idx]['Amount']}\n"
            )

    # Prepare audit log with slice column "channel"
    audit_file = tmp_path / "audit2.jsonl"
    with audit_file.open("w", encoding="utf-8") as f:
        for idx in range(150):
            row = raw_df.iloc[idx].to_dict()
            rec = {
                "event_type": "scoring",
                "timestamp": 1700000000.0 + float(idx),
                "payload": {
                    "request_id": f"req_{idx}",
                    "predictions": [
                        {"transaction_id": f"tx_{idx}", "amount": float(row["Amount"])}
                    ],
                    "features": [row],
                },
            }
            f.write(json.dumps(rec) + "\n")

    # Hyperparameters file
    hp_file = tmp_path / "hparams.json"
    hp_file.write_text(json.dumps({"regularization": 0.5}), encoding="utf-8")

    # 2. Run with hyperparameters-file, csv labels, report-output, and human formatting
    rep_file = tmp_path / "out_report.json"
    cand_dir = tmp_path / "cand_out2"
    res_human = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_csv),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(cand_dir),
            "--hyperparameters-file",
            str(hp_file),
            "--slice-column",
            "channel",
            "--promote",
            "full",
            "--report-output",
            str(rep_file),
        ],
    )
    assert res_human.exit_code == 0, res_human.output
    assert "Candidate Retraining Complete:" in res_human.output
    assert rep_file.is_file()
    saved_rep = json.loads(rep_file.read_text(encoding="utf-8"))
    assert saved_rep["status"] == "completed"

    # 3. Corrupt hyperparameters file
    bad_hp = tmp_path / "bad_hp.json"
    bad_hp.write_text("invalid json {{{", encoding="utf-8")
    res_bad_hp = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_csv),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(cand_dir),
            "--hyperparameters-file",
            str(bad_hp),
        ],
    )
    assert res_bad_hp.exit_code == 2
    assert "Failed to read hyperparameters file" in res_bad_hp.output

    # 4. Corrupt champion model
    bad_champ = tmp_path / "bad_champ"
    bad_champ.mkdir()
    res_bad_champ = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_csv),
            "--champion-model-path",
            str(bad_champ),
            "--output-dir",
            str(cand_dir),
        ],
    )
    assert res_bad_champ.exit_code == 2
    assert "Failed to load champion model" in res_bad_champ.output

    # 5. Invalid api-url scheme (not http/https)
    res_bad_url = runner.invoke(
        app,
        [
            "auto-retrain",
            "--audit-log-path",
            str(audit_file),
            "--labels-path",
            str(labels_csv),
            "--champion-model-path",
            str(champ_dir),
            "--output-dir",
            str(cand_dir),
            "--promote",
            "canary",
            "--api-url",
            "ftp://localhost:8000",
        ],
    )
    assert res_bad_url.exit_code == 2
    assert "Invalid api-url" in res_bad_url.output

    # 6. API call network failure raises exit code 1
    with patch("urllib.request.urlopen") as mock_url:
        mock_url.side_effect = urllib.error.URLError("Connection refused")
        res_promo_fail = runner.invoke(
            app,
            [
                "auto-retrain",
                "--audit-log-path",
                str(audit_file),
                "--labels-path",
                str(labels_csv),
                "--champion-model-path",
                str(champ_dir),
                "--output-dir",
                str(cand_dir),
                "--promote",
                "canary",
                "--api-url",
                "http://localhost:8000",
            ],
        )
        assert res_promo_fail.exit_code == 1
        assert "API promotion call failed" in res_promo_fail.output

    # 7. ChallengerTrainer failure
    with patch("fraud_detection.cli.ChallengerTrainer.train") as mock_tr:
        from fraud_detection.retraining import RetrainingError

        mock_tr.side_effect = RetrainingError("Synthetic train failure")
        res_tr_fail = runner.invoke(
            app,
            [
                "auto-retrain",
                "--audit-log-path",
                str(audit_file),
                "--labels-path",
                str(labels_csv),
                "--champion-model-path",
                str(champ_dir),
                "--output-dir",
                str(cand_dir),
            ],
        )
        assert res_tr_fail.exit_code == 1
        assert "Challenger model training failed" in res_tr_fail.output

    # 8. ChallengerSafetyVerifier failure
    with patch("fraud_detection.cli.ChallengerSafetyVerifier.verify_candidate") as mock_vf:
        mock_vf.side_effect = RetrainingError("Synthetic verify failure")
        res_vf_fail = runner.invoke(
            app,
            [
                "auto-retrain",
                "--audit-log-path",
                str(audit_file),
                "--labels-path",
                str(labels_csv),
                "--champion-model-path",
                str(champ_dir),
                "--output-dir",
                str(cand_dir),
            ],
        )
        assert res_vf_fail.exit_code == 1
        assert "Candidate verification error" in res_vf_fail.output

    # 9. export_certified_candidate failure
    with patch("fraud_detection.cli.export_certified_candidate") as mock_exp:
        mock_exp.side_effect = RetrainingError("Synthetic export failure")
        res_exp_fail = runner.invoke(
            app,
            [
                "auto-retrain",
                "--audit-log-path",
                str(audit_file),
                "--labels-path",
                str(labels_csv),
                "--champion-model-path",
                str(champ_dir),
                "--output-dir",
                str(cand_dir),
            ],
        )
        assert res_exp_fail.exit_code == 1
        assert "Failed to export candidate artifact" in res_exp_fail.output


def test_cli_graph_rings_workflow(tmp_path: Path) -> None:
    """Verify graph-rings CLI command with CSV, JSON options, and failure thresholds."""
    runner = CliRunner()

    rows = [
        {
            "transaction_id": f"tx_bot_{i}",
            "Time": 100.0 + i * 10.0,
            "Amount": 1.50,
            "card_id": f"card_bot_{i}",
            "device_id": "dev_bot",
            "ip_address": "192.168.1.10",
            "Class": 1,
            "risk_score": 0.95,
        }
        for i in range(5)
    ] + [
        {
            "transaction_id": f"tx_legit_{i}",
            "Time": 500.0 + i * 20.0,
            "Amount": 45.0,
            "card_id": f"card_legit_{i}",
            "device_id": f"dev_legit_{i}",
            "ip_address": f"10.0.0.{i}",
            "Class": 0,
            "risk_score": 0.05,
        }
        for i in range(3)
    ]

    tx_csv = tmp_path / "transactions.csv"
    pd.DataFrame(rows).to_csv(tx_csv, index=False)

    out_json = tmp_path / "rings_report.json"

    # 1. Successful run with json flag and output persistence
    res = runner.invoke(
        app,
        [
            "graph-rings",
            "--input-file",
            str(tx_csv),
            "--output",
            str(out_json),
            "--json",
            "--min-risk",
            "0.5",
        ],
    )
    assert res.exit_code == 0
    assert out_json.exists()
    report_data = json.loads(res.output)
    assert report_data["total_clusters"] >= 1
    assert report_data["critical_count"] >= 1

    # 2. Refuse overwrite without flag
    res_overwrite_err = runner.invoke(
        app,
        [
            "graph-rings",
            "--input-file",
            str(tx_csv),
            "--output",
            str(out_json),
        ],
    )
    assert res_overwrite_err.exit_code == 2
    assert "Output already exists" in res_overwrite_err.output

    # 3. Allow overwrite with flag and test human-readable output
    res_table = runner.invoke(
        app,
        [
            "graph-rings",
            "--input-file",
            str(tx_csv),
            "--output",
            str(out_json),
            "--overwrite",
        ],
    )
    assert res_table.exit_code == 0
    assert "Fraud Ring Link Analysis Report:" in res_table.output
    assert "Critical Severity:" in res_table.output

    # 4. Fail on rings when critical or high detected
    res_fail = runner.invoke(
        app,
        [
            "graph-rings",
            "--input-file",
            str(tx_csv),
            "--fail-on-rings",
        ],
    )
    assert res_fail.exit_code == 3
    assert "Fraud rings detected" in res_fail.output

    # 5. Missing input file
    res_missing = runner.invoke(
        app,
        [
            "graph-rings",
            "--input-file",
            str(tmp_path / "missing.csv"),
        ],
    )
    assert res_missing.exit_code == 2
    assert "Input file not found" in res_missing.output


def test_cli_graph_rings_json_input(tmp_path: Path) -> None:
    """Verify graph-rings with JSON input format."""
    runner = CliRunner()
    tx_json = tmp_path / "transactions.json"
    records = [
        {
            "transaction_id": "tx1",
            "Time": 10.0,
            "Amount": 10.0,
            "card_id": "card_a",
            "device_id": "dev_shared",
            "ip_address": "1.1.1.1",
        },
        {
            "transaction_id": "tx2",
            "Time": 20.0,
            "Amount": 15.0,
            "card_id": "card_b",
            "device_id": "dev_shared",
            "ip_address": "1.1.1.1",
        },
    ]
    tx_json.write_text(json.dumps(records), encoding="utf-8")

    res = runner.invoke(
        app,
        [
            "graph-rings",
            "--input-file",
            str(tx_json),
            "--json",
        ],
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert "total_clusters" in data


def test_cli_graph_enrich_workflow(tmp_path: Path) -> None:
    """Verify graph-enrich CLI command and streaming feature column creation."""
    runner = CliRunner()

    df_in = pd.DataFrame(
        [
            {
                "transaction_id": "tx1",
                "Time": 100.0,
                "Amount": 25.0,
                "card_id": "card_1",
                "device_id": "dev_1",
                "ip_address": "10.0.0.1",
                "V1": 0.5,
                "Class": 0,
            },
            {
                "transaction_id": "tx2",
                "Time": 200.0,
                "Amount": 125.0,
                "card_id": "card_2",
                "device_id": "dev_1",
                "ip_address": "10.0.0.1",
                "V1": -0.2,
                "Class": 1,
            },
            {
                "transaction_id": "tx3",
                "Time": 300.0,
                "Amount": 300.0,
                "card_id": "card_1",
                "device_id": "dev_2",
                "ip_address": "10.0.0.2",
                "V1": 1.2,
                "Class": 0,
            },
        ]
    )
    in_csv = tmp_path / "raw_tx.csv"
    df_in.to_csv(in_csv, index=False)
    out_csv = tmp_path / "enriched_tx.csv"

    # 1. Successful enrichment
    res = runner.invoke(
        app,
        [
            "graph-enrich",
            "--input-file",
            str(in_csv),
            "--output-file",
            str(out_csv),
            "--window-seconds",
            "3600.0",
        ],
    )
    assert res.exit_code == 0
    assert "Successfully enriched 3 transactions" in res.output
    assert out_csv.exists()

    df_out = pd.read_csv(out_csv)
    assert len(df_out) == len(df_in)
    assert len(df_out.columns) > len(df_in.columns)
    assert "graph_card_id_tx_count_3600s" in df_out.columns
    assert "graph_risk_diffusion" in df_out.columns

    # 2. Refuse overwrite without flag
    res_ov = runner.invoke(
        app,
        [
            "graph-enrich",
            "--input-file",
            str(in_csv),
            "--output-file",
            str(out_csv),
        ],
    )
    assert res_ov.exit_code == 2
    assert "Output already exists" in res_ov.output

    # 3. Missing input file
    res_miss = runner.invoke(
        app,
        [
            "graph-enrich",
            "--input-file",
            str(tmp_path / "no_such_file.csv"),
            "--output-file",
            str(tmp_path / "out.csv"),
        ],
    )
    assert res_miss.exit_code == 2
    assert "Input file not found" in res_miss.output


def test_cli_geo_velocity_csv_workflow(tmp_path: Path) -> None:
    """Verify geo-velocity command evaluating CSV transactions and detecting impossible travel."""
    runner = CliRunner()

    df_in = pd.DataFrame(
        [
            {
                "transaction_id": "tx1",
                "card_id": "card_99",
                "Time": 100.0,
                "Amount": 50.0,
                "latitude": 51.5074,
                "longitude": -0.1278,
                "country_code": "GB",
            },
            {
                "transaction_id": "tx2",
                "card_id": "card_99",
                "Time": 200.0,
                "Amount": 150.0,
                "latitude": 40.7128,
                "longitude": -74.0060,
                "country_code": "US",
            },
        ]
    )
    in_csv = tmp_path / "geo_tx.csv"
    df_in.to_csv(in_csv, index=False)
    out_json = tmp_path / "velocity_report.json"

    # 1. Successful evaluation with JSON output
    res = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(in_csv),
            "--as-json",
            "--output",
            str(out_json),
        ],
    )
    assert res.exit_code == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_entities"] == 1
    assert data["evaluated_transitions_count"] == 1
    assert data["impossible_travel_count"] == 1
    assert data["max_speed_kmh"] > 900.0
    assert len(data["impossible_anomalies"]) == 1

    # 2. Text report format
    res_text = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(in_csv),
        ],
    )
    assert res_text.exit_code == 0
    assert "Geolocation Travel Velocity Analysis Report:" in res_text.output
    assert "IMPOSSIBLE TRAVEL" in res_text.output

    # 3. Fail on impossible travel
    res_fail = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(in_csv),
            "--fail-on-impossible",
        ],
    )
    assert res_fail.exit_code == 3
    assert "Error: Impossible travel detected" in res_fail.output

    # 4. Overwrite guard
    res_ov = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(in_csv),
            "--output",
            str(out_json),
        ],
    )
    assert res_ov.exit_code == 2
    assert "Output already exists" in res_ov.output

    # 5. Overwrite success
    res_ov_ok = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(in_csv),
            "--output",
            str(out_json),
            "--overwrite",
        ],
    )
    assert res_ov_ok.exit_code == 0

    # 6. Missing input file
    res_miss = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(tmp_path / "missing.csv"),
        ],
    )
    assert res_miss.exit_code == 2
    assert "Input file not found" in res_miss.output

    # 7. Empty CSV
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame().to_csv(empty_csv, index=False)
    res_empty = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(empty_csv),
        ],
    )
    assert res_empty.exit_code == 2


def test_cli_geo_velocity_json_and_ip_workflow(tmp_path: Path) -> None:
    """Verify geo-velocity parsing JSON array and JSONL with IP address resolution."""
    runner = CliRunner()

    records = [
        {
            "transaction_id": "tx1",
            "entity_id": "user_42",
            "timestamp": 1000.0,
            "ip_address": "185.86.151.25",
        },
        {
            "transaction_id": "tx2",
            "entity_id": "user_42",
            "timestamp": 1500.0,
            "ip_address": "198.51.100.12",
        },
    ]

    # Test JSON array
    json_path = tmp_path / "events.json"
    json_path.write_text(json.dumps(records), encoding="utf-8")

    res_json = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(json_path),
            "--as-json",
        ],
    )
    assert res_json.exit_code == 0
    report = json.loads(res_json.output)
    assert report["total_entities"] == 1
    assert report["impossible_travel_count"] == 1

    # Test JSONL
    jsonl_path = tmp_path / "events.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    res_jsonl = runner.invoke(
        app,
        [
            "geo-velocity",
            "--input-file",
            str(jsonl_path),
            "--as-json",
        ],
    )
    assert res_jsonl.exit_code == 0
    report_jsonl = json.loads(res_jsonl.output)
    assert report_jsonl["total_entities"] == 1
    assert report_jsonl["impossible_travel_count"] == 1

    # Test empty JSON
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("", encoding="utf-8")
    res_empty = runner.invoke(app, ["geo-velocity", "-i", str(empty_json)])
    assert res_empty.exit_code == 2

    # Test malformed JSON array
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[{invalid", encoding="utf-8")
    res_bad_json = runner.invoke(app, ["geo-velocity", "-i", str(bad_json)])
    assert res_bad_json.exit_code == 2

    # Test malformed JSONL line
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"a": 1}\n{bad_line\n', encoding="utf-8")
    res_bad_jsonl = runner.invoke(app, ["geo-velocity", "-i", str(bad_jsonl)])
    assert res_bad_jsonl.exit_code == 2

    # Test empty array JSON
    empty_arr = tmp_path / "empty_arr.json"
    empty_arr.write_text("[]", encoding="utf-8")
    res_empty_arr = runner.invoke(app, ["geo-velocity", "-i", str(empty_arr)])
    assert res_empty_arr.exit_code == 2


def test_cli_geo_enrich_workflow(tmp_path: Path) -> None:
    """Verify geo-enrich command enriching dataset with 7 geolocation features."""
    runner = CliRunner()

    df_in = pd.DataFrame(
        [
            {
                "transaction_id": "tx_a",
                "card_id": "card_10",
                "timestamp": 1000.0,
                "latitude": 51.5074,
                "longitude": -0.1278,
                "billing_country": "GB",
                "ip_address": "185.86.151.1",
            },
            {
                "transaction_id": "tx_b",
                "card_id": "card_10",
                "timestamp": 2000.0,
                "latitude": 40.7128,
                "longitude": -74.0060,
                "billing_country": "GB",
                "ip_address": "198.51.100.1",
            },
        ]
    )
    in_csv = tmp_path / "in.csv"
    df_in.to_csv(in_csv, index=False)
    out_csv = tmp_path / "out_enriched.csv"

    # 1. CSV enrichment
    res = runner.invoke(
        app,
        [
            "geo-enrich",
            "--input-file",
            str(in_csv),
            "--output-file",
            str(out_csv),
        ],
    )
    assert res.exit_code == 0
    assert "Successfully enriched 2 transactions with 7 geolocation features" in res.output
    assert out_csv.exists()

    df_out = pd.read_csv(out_csv)
    assert len(df_out) == 2
    assert "geo_distance_km" in df_out.columns
    assert "geo_speed_kmh" in df_out.columns
    assert "geo_time_delta_seconds" in df_out.columns
    assert "geo_is_impossible_travel" in df_out.columns
    assert "geo_is_cross_border" in df_out.columns
    assert "geo_is_proxy" in df_out.columns
    assert "geo_country_mismatch" in df_out.columns

    assert df_out["geo_is_impossible_travel"].iloc[1] == 1.0

    # 2. JSON format export
    out_json = tmp_path / "out_enriched.json"
    res_json = runner.invoke(
        app,
        [
            "geo-enrich",
            "-i",
            str(in_csv),
            "-o",
            str(out_json),
            "--format",
            "json",
        ],
    )
    assert res_json.exit_code == 0
    assert out_json.exists()
    json_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(json_data) == 2
    assert "geo_is_impossible_travel" in json_data[1]

    # 3. Guard overwrite
    res_ov = runner.invoke(
        app,
        [
            "geo-enrich",
            "-i",
            str(in_csv),
            "-o",
            str(out_csv),
        ],
    )
    assert res_ov.exit_code == 2
    assert "Output already exists" in res_ov.output

    # 4. Overwrite allowed
    res_ov_ok = runner.invoke(
        app,
        [
            "geo-enrich",
            "-i",
            str(in_csv),
            "-o",
            str(out_csv),
            "--overwrite",
        ],
    )
    assert res_ov_ok.exit_code == 0

    # 5. Missing input file
    res_miss = runner.invoke(
        app,
        [
            "geo-enrich",
            "-i",
            str(tmp_path / "missing.csv"),
            "-o",
            str(tmp_path / "dummy.csv"),
        ],
    )
    assert res_miss.exit_code == 2


def test_geo_velocity_cli_empty_csv(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty_with_headers.csv"
    empty_csv.write_text("card_id,lat,lon,timestamp\n", encoding="utf-8")
    res = runner.invoke(app, ["geo-velocity", "-i", str(empty_csv)])
    assert res.exit_code == 2
    assert "Input file contains no transactions" in res.output


def test_geo_enrich_cli_empty_csv(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty_with_headers.csv"
    empty_csv.write_text("card_id,lat,lon,timestamp\n", encoding="utf-8")
    out_csv = tmp_path / "out.csv"
    res = runner.invoke(app, ["geo-enrich", "-i", str(empty_csv), "-o", str(out_csv)])
    assert res.exit_code == 2
    assert "Input file contains no transactions" in res.output


def test_geo_velocity_cli_edge_branches(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "edges.jsonl"
    jsonl_path.write_text(
        "\n"
        '{"card_id": null, "lat": 40.0, "lon": -74.0}\n'
        '{"card_id": "nan", "lat": 40.0, "lon": -74.0}\n'
        '{"card_id": "c1", "timestamp": "invalid_ts", "lat": 40.0, "lon": -74.0}\n'
        '{"card_id": "c1", "timestamp": 10.0, "lat": 999.0, "lon": -74.0}\n'
        '{"card_id": "c1", "timestamp": 20.0, "ip": "10.0.0.1"}\n'
        '{"card_id": "c1", "timestamp": 30.0, "lat": 40.7128, "lon": -74.0060}\n'
        '{"card_id": "c1", "timestamp": 35.0, "lat": 48.8566, "lon": 2.3522}\n',
        encoding="utf-8",
    )
    res = runner.invoke(app, ["geo-velocity", "-i", str(jsonl_path), "--as-json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["total_entities"] == 1
    assert data["impossible_travel_count"] == 2


def test_device_clusters_cli_happy_path(tmp_path: Path) -> None:
    csv_path = tmp_path / "transactions.csv"
    csv_path.write_text(
        "device_id,card_id,timestamp,user_agent,screen_width,screen_height\n"
        "d_normal,c1,1000.0,Mozilla/5.0,1920,1080\n"
        "d_normal,c1,1010.0,Mozilla/5.0,1920,1080\n"
        "d_cycling,c2,1020.0,Mozilla/5.0,1920,1080\n"
        "d_cycling,c3,1030.0,Mozilla/5.0,1920,1080\n"
        "d_cycling,c4,1040.0,Mozilla/5.0,1920,1080\n"
        "d_emu,c5,1050.0,HeadlessChrome/91.0,1920,1080\n",
        encoding="utf-8",
    )
    rep_path = tmp_path / "report.json"

    # 1. JSON output and file emission
    res_json = runner.invoke(
        app,
        [
            "device-clusters",
            "-i",
            str(csv_path),
            "-o",
            str(rep_path),
            "--json",
            "--card-cycling-threshold",
            "2",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["total_events_processed"] == 6
    assert data["total_devices_tracked"] == 3
    assert data["card_cycling_anomalies_count"] >= 1
    assert data["emulator_anomalies_count"] >= 1
    assert rep_path.exists()
    file_data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert file_data["total_devices_tracked"] == 3

    # 2. Human readable summary output
    res_text = runner.invoke(
        app,
        [
            "device-clusters",
            "-i",
            str(csv_path),
            "--card-cycling-threshold",
            "2",
        ],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "Device Fingerprinting & Anomaly Clustering Report:" in res_text.output
    assert "Total Devices Tracked:" in res_text.output


def test_device_clusters_cli_fail_on_anomaly(tmp_path: Path) -> None:
    csv_path = tmp_path / "transactions_emu.csv"
    csv_path.write_text(
        "device_id,card_id,timestamp,user_agent\n"
        "d_bot,c1,1000.0,HeadlessChrome/91.0\n"
        "d_bot,c2,1010.0,HeadlessChrome/91.0\n",
        encoding="utf-8",
    )
    res = runner.invoke(
        app,
        [
            "device-clusters",
            "-i",
            str(csv_path),
            "--fail-on-anomaly",
            "--card-cycling-threshold",
            "2",
        ],
    )
    assert res.exit_code == 3
    assert "Failing per --fail-on-anomaly" in res.output


def test_device_clusters_cli_guard_and_errors(tmp_path: Path) -> None:
    # 1. Missing input file
    res_miss = runner.invoke(app, ["device-clusters", "-i", str(tmp_path / "missing.csv")])
    assert res_miss.exit_code == 2

    # 2. Empty CSV
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("device_id,card_id,timestamp\n", encoding="utf-8")
    res_empty = runner.invoke(app, ["device-clusters", "-i", str(empty_csv)])
    assert res_empty.exit_code == 2
    assert "Input file contains no transactions" in res_empty.output

    # 3. Output exists without overwrite
    in_csv = tmp_path / "in.csv"
    in_csv.write_text("device_id,card_id,timestamp\nd1,c1,1000.0\n", encoding="utf-8")
    out_rep = tmp_path / "rep.json"
    out_rep.write_text("{}", encoding="utf-8")

    res_ov = runner.invoke(app, ["device-clusters", "-i", str(in_csv), "-o", str(out_rep)])
    assert res_ov.exit_code == 2
    assert "Output already exists" in res_ov.output

    # 4. Output exists with overwrite
    res_ov_ok = runner.invoke(
        app, ["device-clusters", "-i", str(in_csv), "-o", str(out_rep), "--overwrite"]
    )
    assert res_ov_ok.exit_code == 0


def test_device_enrich_cli_happy_path(tmp_path: Path) -> None:
    in_csv = tmp_path / "tx_enrich.csv"
    in_csv.write_text(
        "device_id,card_id,timestamp,screen_width,screen_height,user_agent\n"
        "d1,c1,1000.0,1920,1080,Mozilla/5.0\n"
        "d1,c2,1010.0,1920,1080,Mozilla/5.0\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "tx_enriched.csv"

    # CSV output
    res = runner.invoke(
        app,
        [
            "device-enrich",
            "-i",
            str(in_csv),
            "-o",
            str(out_csv),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Successfully enriched" in res.output
    df_res = pd.read_csv(out_csv)
    for col in (
        "device_seen_count",
        "device_distinct_cards_24h",
        "device_card_distinct_devices_24h",
        "device_is_emulator",
        "device_entropy_score",
        "device_is_card_cycling",
        "device_is_device_cycling",
    ):
        assert col in df_res.columns

    # JSON output format
    out_json = tmp_path / "tx_enriched.json"
    res_json = runner.invoke(
        app,
        [
            "device-enrich",
            "-i",
            str(in_csv),
            "-o",
            str(out_json),
            "--format",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    json_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(json_data) == 2
    assert "device_distinct_cards_24h" in json_data[0]


def test_device_enrich_cli_guard_and_errors(tmp_path: Path) -> None:
    # 1. Missing input file
    res_miss = runner.invoke(
        app,
        ["device-enrich", "-i", str(tmp_path / "missing.csv"), "-o", str(tmp_path / "out.csv")],
    )
    assert res_miss.exit_code == 2

    # 2. Empty CSV
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("device_id,card_id,timestamp\n", encoding="utf-8")
    res_empty = runner.invoke(
        app, ["device-enrich", "-i", str(empty_csv), "-o", str(tmp_path / "out.csv")]
    )
    assert res_empty.exit_code == 2

    # 3. Output exists without overwrite
    in_csv = tmp_path / "in.csv"
    in_csv.write_text("device_id,card_id,timestamp\nd1,c1,1000.0\n", encoding="utf-8")
    out_file = tmp_path / "out.csv"
    out_file.write_text("dummy", encoding="utf-8")

    res_ov = runner.invoke(app, ["device-enrich", "-i", str(in_csv), "-o", str(out_file)])
    assert res_ov.exit_code == 2
    assert "Output already exists" in res_ov.output

    # 4. Output exists with overwrite
    res_ov_ok = runner.invoke(
        app, ["device-enrich", "-i", str(in_csv), "-o", str(out_file), "--overwrite"]
    )
    assert res_ov_ok.exit_code == 0


def test_device_clusters_and_enrich_advanced_branches(tmp_path: Path) -> None:
    csv_path = tmp_path / "advanced.csv"
    csv_path.write_text(
        "device_id,card_id,timestamp,user_agent,screen_width,screen_height,hardware_concurrency,device_memory_gb,canvas_hash,audio_hash\n"
        "d_base,c_shared,1000.0,Mozilla/5.0,1920,1080,8,16.0,c1,a1\n"
        "d_other,c_shared,1005.0,Mozilla/5.0,1920,1080,8,16.0,c1,a1\n"
        "d_drift,c_drift,1010.0,Mozilla/5.0,1920,1080,8,16.0,c1,a1\n"
        "d_drift,c_drift,1015.0,DifferentUA/2.0,100,100,2,2.0,c2,a2\n"
        ",c_auto,1020.0,AutoDevice/1.0,1920,1080,4,8.0,,\n"
        ",,1025.0,,,,,,,\n"
        "d_bad_scr,c_bad,1030.0,Mozilla/5.0,-10,not_int,4,8.0,,\n",
        encoding="utf-8",
    )
    res = runner.invoke(
        app,
        [
            "device-clusters",
            "-i",
            str(csv_path),
            "--device-cycling-threshold",
            "2",
            "--similarity-threshold",
            "0.8",
            "--json",
        ],
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["device_cycling_anomalies_count"] >= 1
    assert data["drift_anomalies_count"] >= 1

    # EmptyDataError check (completely empty file without headers)
    zero_file = tmp_path / "zero.csv"
    zero_file.write_text("", encoding="utf-8")
    res_zero_clusters = runner.invoke(app, ["device-clusters", "-i", str(zero_file)])
    assert res_zero_clusters.exit_code == 2

    res_zero_enrich = runner.invoke(
        app, ["device-enrich", "-i", str(zero_file), "-o", str(tmp_path / "out.csv")]
    )
    assert res_zero_enrich.exit_code == 2


def test_merchant_surveillance_cli_happy_path_and_fail_on_anomaly(tmp_path: Path) -> None:
    csv_path = tmp_path / "merchant_tx.csv"
    csv_path.write_text(
        "merchant_id,mcc,amount,timestamp,card_id,is_fraud,is_chargeback\n"
        "m_cb,7995,20.0,1000.0,c1,true,true\n"
        "m_cb,7995,21.0,1010.0,c2,true,true\n"
        "m_cb,7995,22.0,1020.0,c3,true,true\n"
        "m_cb,7995,23.0,1030.0,c4,false,false\n"
        "m_cb,7995,24.0,1040.0,c5,false,false\n"
        "m_cb,7995,5000.0,1050.0,c6,false,false\n"
        "m_test,5734,1.0,2000.0,tc1,false,false\n"
        "m_test,5734,1.5,2010.0,tc2,false,false\n"
        "m_test,5734,2.0,2020.0,tc3,false,false\n",
        encoding="utf-8",
    )
    rep_path = tmp_path / "merchant_report.json"

    # 1. JSON output + report file
    res_json = runner.invoke(
        app,
        [
            "merchant-surveillance",
            "-i",
            str(csv_path),
            "-o",
            str(rep_path),
            "--json",
            "--min-chargeback-count",
            "2",
            "--min-distinct-cards-for-testing",
            "3",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    data = json.loads(res_json.output)
    assert data["total_events_processed"] == 9
    assert data["total_merchants_tracked"] == 2
    assert data["chargeback_anomalies_count"] >= 1
    assert data["bust_out_anomalies_count"] >= 1
    assert data["card_testing_anomalies_count"] >= 1
    assert data["ticket_outlier_anomalies_count"] >= 1
    assert rep_path.exists()

    # 2. Human-readable summary + --fail-on-anomaly exit code 3
    res_fail = runner.invoke(
        app,
        [
            "merchant-surveillance",
            "-i",
            str(csv_path),
            "--min-chargeback-count",
            "2",
            "--fail-on-anomaly",
        ],
    )
    assert res_fail.exit_code == 3
    assert "Merchant Risk Profiling & Chargeback Surveillance Report:" in res_fail.output
    assert "Failing per --fail-on-anomaly" in res_fail.output


def test_merchant_enrich_and_input_validation_branches(tmp_path: Path) -> None:
    # 1. JSON input file for merchant-enrich -> CSV and JSON outputs
    json_in = tmp_path / "merchant_in.json"
    json_in.write_text(
        json.dumps(
            [
                {
                    "merchant": "m_json",
                    "merchant_category_code": "5411",
                    "amt": 15.0,
                    "unix_time": 1000.0,
                    "cc_num": "card_a",
                },
                {
                    "merchant": "m_json",
                    "merchant_category_code": "invalid_mcc",
                    "amt": "bad_amt",
                    "unix_time": "bad_ts",
                },
            ]
        ),
        encoding="utf-8",
    )
    out_csv = tmp_path / "merchant_enriched.csv"
    res_csv = runner.invoke(
        app,
        ["merchant-enrich", "-i", str(json_in), "-o", str(out_csv)],
    )
    assert res_csv.exit_code == 0, res_csv.output
    assert "Successfully enriched 2 transactions with 8 merchant features" in res_csv.output
    df_out = pd.read_csv(out_csv)
    assert "merchant_smoothed_fraud_rate" in df_out.columns
    assert "merchant_is_high_chargeback" in df_out.columns

    out_json = tmp_path / "merchant_enriched.json"
    res_json = runner.invoke(
        app,
        ["merchant-enrich", "-i", str(json_in), "-o", str(out_json), "--format", "json"],
    )
    assert res_json.exit_code == 0, res_json.output
    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(parsed_json) == 2
    assert "merchant_mcc_risk_score" in parsed_json[0]

    # 2. Missing file, non-list JSON, and empty CSV error branches
    res_missing = runner.invoke(
        app, ["merchant-surveillance", "-i", str(tmp_path / "does_not_exist.csv")]
    )
    assert res_missing.exit_code == 2

    non_list_json = tmp_path / "non_list.json"
    non_list_json.write_text('{"not": "a list"}', encoding="utf-8")
    res_non_list = runner.invoke(app, ["merchant-surveillance", "-i", str(non_list_json)])
    assert res_non_list.exit_code == 2
    assert "must contain a list of records" in res_non_list.output

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    res_bad_json = runner.invoke(app, ["merchant-surveillance", "-i", str(bad_json)])
    assert res_bad_json.exit_code == 2

    empty_csv = tmp_path / "empty_merch.csv"
    empty_csv.write_text("merchant_id,amount\n", encoding="utf-8")
    res_empty = runner.invoke(app, ["merchant-surveillance", "-i", str(empty_csv)])
    assert res_empty.exit_code == 2
    assert "Input file contains no transactions" in res_empty.output

    # 3. Also exercise _row_to_merchant_event fallback branches via merchant-surveillance
    fallback_csv = tmp_path / "fallback.csv"
    fallback_csv.write_text(
        "merchant,category_code,Amount,Time,account_id\n,bad_mcc,bad_amt,bad_ts,\n",
        encoding="utf-8",
    )
    res_fb = runner.invoke(app, ["merchant-surveillance", "-i", str(fallback_csv), "--json"])
    assert res_fb.exit_code == 0, res_fb.output


def test_tenant_cli_commands(tmp_path: Path) -> None:
    """Validate tenant-list, tenant-validate, and tenant-eval CLI workflows."""
    # 1. tenant-list default
    res_list_default = runner.invoke(app, ["tenant-list"])
    assert res_list_default.exit_code == 0, res_list_default.output
    data_def = json.loads(res_list_default.output)
    assert data_def["total_count"] >= 1
    assert any(t["tenant_id"] == "default" for t in data_def["tenants"])

    # Table format
    res_list_tbl = runner.invoke(app, ["tenant-list", "--format", "table"])
    assert res_list_tbl.exit_code == 0, res_list_tbl.output
    assert "Tenant ID" in res_list_tbl.output
    assert "default" in res_list_tbl.output

    # List with custom registry file
    reg_file = tmp_path / "tenants_registry.json"
    manifest_data = {
        "config": {"max_tenants": 1000, "default_tenant_id": "default"},
        "tenants": [
            {
                "tenant_id": "tenant_alpha",
                "tier": "enterprise",
                "status": "active",
                "rate_limit_rpm": 2500,
                "tags": ["corp"],
                "risk_profile": {
                    "decline_threshold": 0.90,
                    "challenge_threshold": 0.65,
                    "review_threshold": 0.40,
                },
            },
            {
                "tenant_id": "tenant_beta",
                "tier": "free",
                "status": "suspended",
                "rate_limit_rpm": 500,
                "tags": ["trial"],
                "risk_profile": {
                    "decline_threshold": 0.85,
                    "challenge_threshold": 0.60,
                    "review_threshold": 0.35,
                },
            },
        ],
    }
    reg_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    res_list_custom = runner.invoke(
        app, ["tenant-list", "-r", str(reg_file), "--tier", "enterprise"]
    )
    assert res_list_custom.exit_code == 0, res_list_custom.output
    data_custom = json.loads(res_list_custom.output)
    assert data_custom["total_count"] == 1
    assert data_custom["tenants"][0]["tenant_id"] == "tenant_alpha"

    # Missing registry file -> exit 2
    res_list_missing = runner.invoke(
        app, ["tenant-list", "-r", str(tmp_path / "non_existent.json")]
    )
    assert res_list_missing.exit_code == 2

    # 2. tenant-validate
    valid_manifest = tmp_path / "valid_manifest.json"
    valid_manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    res_val_ok = runner.invoke(app, ["tenant-validate", "-m", str(valid_manifest)])
    assert res_val_ok.exit_code == 0, res_val_ok.output
    val_out = json.loads(res_val_ok.output)
    assert val_out["status"] == "VALID"
    assert val_out["valid_count"] == 2

    # Strict mode failure (tenant missing tags)
    untagged_manifest = tmp_path / "untagged_manifest.json"
    untagged_manifest.write_text(
        json.dumps([{"tenant_id": "tenant_no_tags", "tags": []}]),
        encoding="utf-8",
    )
    res_val_strict = runner.invoke(
        app, ["tenant-validate", "-m", str(untagged_manifest), "--strict"]
    )
    assert res_val_strict.exit_code == 2
    assert "Strict mode requires at least one tag" in res_val_strict.output

    # Invalid threshold order
    invalid_manifest = tmp_path / "invalid_manifest.json"
    invalid_manifest.write_text(
        json.dumps(
            [
                {
                    "tenant_id": "tenant_bad_thresh",
                    "risk_profile": {
                        "decline_threshold": 0.20,
                        "review_threshold": 0.80,
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    res_val_bad = runner.invoke(app, ["tenant-validate", "-m", str(invalid_manifest)])
    assert res_val_bad.exit_code == 2
    assert "Threshold order constraint violated" in res_val_bad.output

    # Missing manifest file -> exit 2
    assert (
        runner.invoke(app, ["tenant-validate", "-m", str(tmp_path / "missing.json")]).exit_code == 2
    )

    # 3. tenant-eval
    csv_file = tmp_path / "transactions.csv"
    csv_file.write_text(
        "Time,Amount,V1,V2,V3\n10.0,50.0,-0.5,0.2,0.1\n20.0,1200.0,2.5,-1.2,0.8\n",
        encoding="utf-8",
    )

    out_eval = tmp_path / "eval_out.csv"
    res_eval = runner.invoke(
        app,
        [
            "tenant-eval",
            "-i",
            str(csv_file),
            "-t",
            "default",
            "-o",
            str(out_eval),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    eval_json = json.loads(res_eval.output)
    assert eval_json["tenant_id"] == "default"
    assert eval_json["total_evaluated"] == 2
    assert "decisions" in eval_json
    assert out_eval.is_file()

    # Table format
    res_eval_tbl = runner.invoke(
        app,
        ["tenant-eval", "-i", str(csv_file), "-t", "default", "--format", "table"],
    )
    assert res_eval_tbl.exit_code == 0, res_eval_tbl.output
    assert "Tenant Policy Evaluation: default" in res_eval_tbl.output

    # Eval under suspended tenant -> exit 2
    res_eval_suspended = runner.invoke(
        app,
        [
            "tenant-eval",
            "-i",
            str(csv_file),
            "-r",
            str(reg_file),
            "-t",
            "tenant_beta",
        ],
    )
    assert res_eval_suspended.exit_code == 2
    assert "cannot process requests" in res_eval_suspended.output


def test_webhook_cli_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate webhook-list, webhook-test, and webhook-replay-dlq CLI workflows."""
    from fraud_detection.events import (
        EventType,
        FraudDomainEvent,
        WebhookDispatcher,
        WebhookSubscription,
    )

    # 1. webhook-list default (empty registry)
    res_list_def = runner.invoke(app, ["webhook-list"])
    assert res_list_def.exit_code == 0, res_list_def.output
    data_def = json.loads(res_list_def.output)
    assert data_def["total_count"] == 0

    # Table format
    res_list_tbl = runner.invoke(app, ["webhook-list", "--format", "table"])
    assert res_list_tbl.exit_code == 0, res_list_tbl.output
    assert "Subscription ID" in res_list_tbl.output

    # Missing manifest file -> exit 2
    res_list_missing = runner.invoke(
        app, ["webhook-list", "-m", str(tmp_path / "non_existent.json")]
    )
    assert res_list_missing.exit_code == 2

    # Manifest file with subscriptions
    sub1 = WebhookSubscription(
        subscription_id="sub_alpha_001",
        tenant_id="fintech_alpha",
        target_url="https://alpha.example.com/webhook",
        secret_token="tok_" + "a" * 20,
    )
    sub2 = WebhookSubscription(
        subscription_id="sub_beta_002",
        tenant_id="fintech_beta",
        target_url="https://beta.example.com/webhook",
        secret_token="tok_" + "b" * 20,
    )
    manifest_data = {
        "version": "1.0",
        "subscriptions": [
            sub1.to_dict(include_secret=True),
            sub2.to_dict(include_secret=True),
        ],
    }
    manifest_file = tmp_path / "webhooks_manifest.json"
    manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

    res_list_filtered = runner.invoke(
        app, ["webhook-list", "-m", str(manifest_file), "-t", "fintech_alpha"]
    )
    assert res_list_filtered.exit_code == 0, res_list_filtered.output
    filtered_data = json.loads(res_list_filtered.output)
    assert filtered_data["total_count"] == 1
    assert filtered_data["subscriptions"][0]["subscription_id"] == "sub_alpha_001"

    # 2. webhook-test
    # Invalid event type -> exit 2
    res_test_invalid_ev = runner.invoke(
        app, ["webhook-test", "-u", "https://api.example.com/wh", "-e", "non.existent.event"]
    )
    assert res_test_invalid_ev.exit_code == 2
    assert "Unknown event type" in res_test_invalid_ev.output

    # Invalid URL scheme -> exit 2
    res_test_invalid_url = runner.invoke(app, ["webhook-test", "-u", "ftp://invalid.com/wh"])
    assert res_test_invalid_url.exit_code == 2

    # Successful test delivery via monkeypatched transport
    monkeypatch.setattr(
        WebhookDispatcher,
        "_default_http_transport",
        staticmethod(lambda _url, _body, _headers, _timeout: (200, b'{"received": true}')),
    )
    res_test_ok = runner.invoke(
        app,
        [
            "webhook-test",
            "-u",
            "https://api.example.com/wh",
            "-t",
            "fintech_alpha",
            "-s",
            "tok_" + "c" * 20,
        ],
    )
    assert res_test_ok.exit_code == 0, res_test_ok.output
    test_data = json.loads(res_test_ok.output)
    assert test_data["status"] == "delivered"
    assert test_data["status_code"] == 200

    # Failing delivery via monkeypatched transport -> exit 1
    monkeypatch.setattr(
        WebhookDispatcher,
        "_default_http_transport",
        staticmethod(lambda _url, _body, _headers, _timeout: (500, b"Server Error")),
    )
    res_test_fail = runner.invoke(
        app,
        [
            "webhook-test",
            "-u",
            "https://api.example.com/wh",
            "-t",
            "fintech_alpha",
            "-s",
            "tok_" + "c" * 20,
        ],
    )
    assert res_test_fail.exit_code == 1
    fail_data = json.loads(res_test_fail.output)
    assert fail_data["status"] == "dead_letter"

    # 3. webhook-replay-dlq
    # Missing DLQ file -> exit 2
    res_dlq_missing = runner.invoke(
        app, ["webhook-replay-dlq", "-d", str(tmp_path / "missing_dlq.json")]
    )
    assert res_dlq_missing.exit_code == 2

    # Prepare DLQ file
    dlq_event1 = FraudDomainEvent(
        event_type=EventType.TRANSACTION_SCORED,
        tenant_id="fintech_alpha",
        payload={"amount": 100.0},
    )
    dlq_event2 = FraudDomainEvent(
        event_type=EventType.DECISION_DENIED,
        tenant_id="fintech_beta",
        payload={"amount": 5000.0},
    )
    dlq_file = tmp_path / "dlq_dump.json"
    dlq_data = {
        "records": [
            {
                "record_id": "rec_001",
                "subscription_id": "sub_alpha_001",
                "target_url": "https://alpha.example.com/webhook",
                "error_reason": "HTTP 500 Server error",
                "attempt_count": 3,
                "event": dlq_event1.to_dict(),
                "payload": {},
            },
            {
                "record_id": "rec_002",
                "subscription_id": "sub_beta_002",
                "target_url": "https://beta.example.com/webhook",
                "error_reason": "Connection timeout",
                "attempt_count": 3,
                "event": dlq_event2.to_dict(),
                "payload": {},
            },
        ]
    }
    dlq_file.write_text(json.dumps(dlq_data), encoding="utf-8")

    # Dry-run
    res_dlq_dry = runner.invoke(app, ["webhook-replay-dlq", "-d", str(dlq_file), "--dry-run"])
    assert res_dlq_dry.exit_code == 0, res_dlq_dry.output
    dry_out = json.loads(res_dlq_dry.output)
    assert dry_out["total_matched"] == 2
    assert dry_out["dry_run"] is True
    assert dry_out["replayed_count"] == 0

    # Actual replay filtered by tenant fintech_alpha with successful transport
    monkeypatch.setattr(
        WebhookDispatcher,
        "_default_http_transport",
        staticmethod(lambda _url, _body, _headers, _timeout: (200, b"replayed")),
    )
    res_dlq_replay = runner.invoke(
        app,
        ["webhook-replay-dlq", "-d", str(dlq_file), "-t", "fintech_alpha"],
    )
    assert res_dlq_replay.exit_code == 0, res_dlq_replay.output
    replay_out = json.loads(res_dlq_replay.output)
    assert replay_out["total_matched"] == 1
    assert replay_out["replayed_count"] == 1
    assert replay_out["succeeded_count"] == 1
    assert replay_out["failed_count"] == 0

    # Replay with failing transport
    monkeypatch.setattr(
        WebhookDispatcher,
        "_default_http_transport",
        staticmethod(lambda _url, _body, _headers, _timeout: (500, b"fail")),
    )
    res_dlq_fail = runner.invoke(
        app,
        ["webhook-replay-dlq", "-d", str(dlq_file), "-t", "fintech_alpha"],
    )
    assert res_dlq_fail.exit_code == 0, res_dlq_fail.output
    fail_replay_out = json.loads(res_dlq_fail.output)
    assert fail_replay_out["failed_count"] == 1

    # Corrupt DLQ JSON
    corrupt_dlq = tmp_path / "corrupt_dlq.json"
    corrupt_dlq.write_text("{invalid_json", encoding="utf-8")
    assert runner.invoke(app, ["webhook-replay-dlq", "-d", str(corrupt_dlq)]).exit_code == 2

    # DLQ without records array
    no_records_dlq = tmp_path / "no_records_dlq.json"
    no_records_dlq.write_text(json.dumps({"wrong_key": []}), encoding="utf-8")
    assert runner.invoke(app, ["webhook-replay-dlq", "-d", str(no_records_dlq)]).exit_code == 2

    # DLQ with corrupted record inside records
    bad_item_dlq = tmp_path / "bad_item_dlq.json"
    bad_item_dlq.write_text(json.dumps({"records": [{"bad": "data"}]}), encoding="utf-8")
    assert runner.invoke(app, ["webhook-replay-dlq", "-d", str(bad_item_dlq)]).exit_code == 2


def test_challenge_cli_commands(tmp_path: Path) -> None:
    """Validate challenge-create, challenge-verify, and challenge-inspect CLI workflows."""
    runner = CliRunner()
    store_file = tmp_path / "challenge_sessions.json"

    # 1. challenge-create (JSON format)
    res_create = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_cli_101",
            "-u",
            "usr_bob",
            "-d",
            "+15551234567",
            "-t",
            "fintech_alpha",
            "-m",
            "sms_otp",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_create.exit_code == 0, res_create.output
    created_data = json.loads(res_create.output)
    ch_id = created_data["challenge_id"]
    raw_token = created_data["raw_token"]
    assert ch_id.startswith("ch_")
    assert created_data["status"] == "pending"
    assert created_data["target_masked"] == "+1 ***-***-4567"

    # 2. challenge-create (Table format)
    res_create_table = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_cli_102",
            "-u",
            "usr_alice",
            "-d",
            "alice@example.com",
            "-m",
            "email_otp",
            "-f",
            "table",
        ],
    )
    assert res_create_table.exit_code == 0, res_create_table.output
    assert "Challenge ID:" in res_create_table.output

    # Invalid method -> exit 2
    res_bad_method = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_1",
            "-u",
            "u1",
            "-d",
            "d1",
            "-m",
            "carrier_pigeon",
        ],
    )
    assert res_bad_method.exit_code == 2

    # 3. challenge-inspect
    res_inspect = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(store_file), "-c", ch_id],
    )
    assert res_inspect.exit_code == 0, res_inspect.output
    inspect_data = json.loads(res_inspect.output)
    assert inspect_data["total_count"] == 1
    assert inspect_data["challenges"][0]["challenge_id"] == ch_id

    # Table format inspect
    res_inspect_table = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(store_file), "-f", "table"],
    )
    assert res_inspect_table.exit_code == 0
    assert "CHALLENGE ID" in res_inspect_table.output

    # Missing challenge in inspect -> exit 2
    res_inspect_missing = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(store_file), "-c", "ch_nonexistent"],
    )
    assert res_inspect_missing.exit_code == 2

    # 4. challenge-verify with wrong token -> exit 1
    res_verify_fail = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(store_file),
            "-c",
            ch_id,
            "--token",
            "000000",
        ],
    )
    assert res_verify_fail.exit_code == 1
    verify_fail_data = json.loads(res_verify_fail.output)
    assert verify_fail_data["verified"] is False

    # 5. challenge-verify with correct token -> exit 0
    res_verify_ok = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(store_file),
            "-c",
            ch_id,
            "--token",
            raw_token,
        ],
    )
    assert res_verify_ok.exit_code == 0, res_verify_ok.output
    verify_ok_data = json.loads(res_verify_ok.output)
    assert verify_ok_data["verified"] is True
    assert verify_ok_data["status"] == "verified"


def test_challenge_cli_error_and_edge_cases(tmp_path: Path) -> None:
    """Test challenge CLI error branches, filters, table formatting, and invalid inputs."""
    runner = CliRunner()

    # 1. challenge-create with invalid method -> exit 2
    res_bad_method = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_bad",
            "-u",
            "usr_bad",
            "-d",
            "+14155551234",
            "-m",
            "smoke_signal",
        ],
    )
    assert res_bad_method.exit_code == 2
    assert "Invalid challenge method" in res_bad_method.output

    # 2. challenge-create with table format output
    store_file = tmp_path / "challenges.json"
    res_table = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_tbl",
            "-u",
            "usr_tbl",
            "--tenant-id",
            "fintech_gamma",
            "-d",
            "gamma@example.com",
            "-m",
            "email_otp",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_table.exit_code == 0
    assert "Challenge ID:" in res_table.output
    assert "Issued OTP:" in res_table.output

    # 3. challenge-create store file write failure -> exit 2
    bad_store_dir = tmp_path / "as_dir"
    bad_store_dir.mkdir()
    res_store_fail = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_fail",
            "-u",
            "usr_fail",
            "-d",
            "+14155551234",
            "-s",
            str(bad_store_dir),
        ],
    )
    assert res_store_fail.exit_code == 2
    assert "Failed to persist challenge session" in res_store_fail.output

    # 4. challenge-verify store file not found -> exit 2
    res_v_missing_store = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(tmp_path / "nonexistent.json"),
            "-c",
            "ch_xyz",
            "--token",
            "123456",
        ],
    )
    assert res_v_missing_store.exit_code == 2
    assert "Store file not found" in res_v_missing_store.output

    # 5. challenge-verify store file corrupt JSON / non-list -> exit 2
    corrupt_store = tmp_path / "corrupt.json"
    corrupt_store.write_text("{not json}", encoding="utf-8")
    res_v_corrupt = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(corrupt_store),
            "-c",
            "ch_xyz",
            "--token",
            "123456",
        ],
    )
    assert res_v_corrupt.exit_code == 2
    assert "Could not read store file" in res_v_corrupt.output

    non_list_store = tmp_path / "non_list.json"
    non_list_store.write_text('{"key": "val"}', encoding="utf-8")
    res_v_non_list = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(non_list_store),
            "-c",
            "ch_xyz",
            "--token",
            "123456",
        ],
    )
    assert res_v_non_list.exit_code == 2
    assert "expected a JSON array" in res_v_non_list.output

    # 6. challenge-verify missing challenge_id in store -> exit 2
    res_v_not_found = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(store_file),
            "-c",
            "ch_nonexistent",
            "--token",
            "123456",
        ],
    )
    assert res_v_not_found.exit_code == 2
    assert "not found in store file" in res_v_not_found.output

    # 7. challenge-verify table format with error -> exit 1
    # Get the challenge ID from store_file
    stored_records = json.loads(store_file.read_text(encoding="utf-8"))
    ch_id = stored_records[0]["challenge_id"]
    res_v_table_err = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(store_file),
            "-c",
            ch_id,
            "--token",
            "000000",
            "-f",
            "table",
        ],
    )
    assert res_v_table_err.exit_code == 1
    assert "Error:" in res_v_table_err.output
    assert "Verified:      False" in res_v_table_err.output

    # 7b. challenge-verify table format on SUCCESS -> exit 0
    # Create another challenge with known OTP to verify via table format
    res_create_succ = runner.invoke(
        app,
        [
            "challenge-create",
            "-x",
            "tx_tbl_succ",
            "-u",
            "usr_tbl_succ",
            "-d",
            "succ@example.com",
            "-s",
            str(store_file),
        ],
    )
    assert res_create_succ.exit_code == 0
    succ_data = json.loads(res_create_succ.output)
    ch_succ_id = succ_data["challenge_id"]
    otp_succ = succ_data["raw_token"]
    res_v_table_ok = runner.invoke(
        app,
        [
            "challenge-verify",
            "-s",
            str(store_file),
            "-c",
            ch_succ_id,
            "--token",
            otp_succ,
            "-f",
            "table",
        ],
    )
    assert res_v_table_ok.exit_code == 0
    assert "Verified:      True" in res_v_table_ok.output

    # 8. challenge-inspect store file not found -> exit 2
    res_i_missing = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(tmp_path / "nonexistent.json")],
    )
    assert res_i_missing.exit_code == 2

    # 9. challenge-inspect corrupt store file -> exit 2
    res_i_corrupt = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(corrupt_store)],
    )
    assert res_i_corrupt.exit_code == 2

    # 10. challenge-inspect non-list store file -> exit 2
    res_i_non_list = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(non_list_store)],
    )
    assert res_i_non_list.exit_code == 2

    # 11. challenge-inspect with tenant-id filter matching and skipping
    # Also inject a non-dict element to verify non-dict item skip (line 8862)
    records_with_non_dict = json.loads(store_file.read_text(encoding="utf-8"))
    records_with_non_dict.append("invalid_record_string")
    store_file.write_text(json.dumps(records_with_non_dict), encoding="utf-8")

    res_i_tenant_match = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(store_file), "-t", "fintech_gamma"],
    )
    assert res_i_tenant_match.exit_code == 0
    match_data = json.loads(res_i_tenant_match.output)
    assert match_data["total_count"] == 1

    res_i_tenant_skip = runner.invoke(
        app,
        ["challenge-inspect", "-s", str(store_file), "-t", "nonexistent_tenant"],
    )
    assert res_i_tenant_skip.exit_code == 0
    skip_data = json.loads(res_i_tenant_skip.output)
    assert skip_data["total_count"] == 0

    # 12. challenge-inspect table format with empty matched -> "No challenge sessions found."
    res_i_table_empty = runner.invoke(
        app,
        [
            "challenge-inspect",
            "-s",
            str(store_file),
            "-t",
            "nonexistent_tenant",
            "-f",
            "table",
        ],
    )
    assert res_i_table_empty.exit_code == 0
    assert "No challenge sessions found." in res_i_table_empty.output


def test_case_management_cli(tmp_path: Path) -> None:
    store_file = tmp_path / "cases.json"
    corrupt_store = tmp_path / "corrupt_cases.json"
    corrupt_store.write_text("{not valid json", encoding="utf-8")
    non_list_store = tmp_path / "non_list_cases.json"
    non_list_store.write_text('{"error": "not a list"}', encoding="utf-8")

    # 1. case-create invalid priority -> exit 2
    res_c_bad_prio = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_001",
            "-p",
            "invalid_priority",
        ],
    )
    assert res_c_bad_prio.exit_code == 2
    assert "Invalid case priority" in res_c_bad_prio.output

    # 1b. case-create validation error (negative amount) -> exit 2
    res_c_bad_amt = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_bad_amt",
            "-a",
            "-50.0",
        ],
    )
    assert res_c_bad_amt.exit_code == 2
    assert "Failed to create case" in res_c_bad_amt.output

    # 1c. case-create without store_file -> exit 0
    res_c_no_store = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_no_store",
            "-a",
            "100.0",
        ],
    )
    assert res_c_no_store.exit_code == 0
    assert "case_id" in json.loads(res_c_no_store.output)

    # 2. case-create store persistence failure -> exit 2
    bad_dir = tmp_path / "bad_store_dir"
    bad_dir.mkdir()
    res_c_fail_persist = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_001",
            "-s",
            str(bad_dir),
        ],
    )
    assert res_c_fail_persist.exit_code == 2
    assert "Failed to persist case to store file" in res_c_fail_persist.output

    # 3. case-create valid JSON output & write to store_file
    res_c1 = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_1001",
            "-a",
            "2500.50",
            "-c",
            "USD",
            "-s",
            str(store_file),
            "-t",
            "fintech_a",
            "-p",
            "high",
            "-u",
            "analyst_alice",
            "--fraud-score",
            "0.92",
        ],
    )
    assert res_c1.exit_code == 0
    c1_data = json.loads(res_c1.output)
    case_1_id = c1_data["case_id"]
    assert c1_data["transaction_id"] == "tx_1001"
    assert c1_data["priority"] == "high"
    assert c1_data["assigned_analyst"] == "analyst_alice"

    # 4. case-create table output on existing store file
    res_c2 = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_1002",
            "-a",
            "50.00",
            "-c",
            "EUR",
            "-s",
            str(store_file),
            "-t",
            "fintech_b",
            "-p",
            "low",
            "-u",
            "analyst_bob",
            "--fraud-score",
            "0.25",
            "-f",
            "table",
        ],
    )
    assert res_c2.exit_code == 0
    assert "Case ID:" in res_c2.output
    assert "Transaction ID: tx_1002" in res_c2.output

    # Parse case_2_id from store_file
    stored_cases = json.loads(store_file.read_text(encoding="utf-8"))
    assert len(stored_cases) == 2
    case_2_id = stored_cases[1]["case_id"]

    # 4b. case-create with non-list existing store file (recovers cleanly)
    recover_store = tmp_path / "recover_store.json"
    recover_store.write_text('{"broken": true}', encoding="utf-8")
    res_c_recover = runner.invoke(
        app,
        [
            "case-create",
            "-x",
            "tx_rec",
            "-s",
            str(recover_store),
        ],
    )
    assert res_c_recover.exit_code == 0
    rec_cases = json.loads(recover_store.read_text(encoding="utf-8"))
    assert len(rec_cases) == 1

    # 5. case-list missing store file -> exit 2
    res_l_missing = runner.invoke(
        app,
        ["case-list", "-s", str(tmp_path / "nonexistent.json")],
    )
    assert res_l_missing.exit_code == 2

    # 6. case-list corrupt store file -> exit 2
    res_l_corrupt = runner.invoke(
        app,
        ["case-list", "-s", str(corrupt_store)],
    )
    assert res_l_corrupt.exit_code == 2

    # 7. case-list non-list store file -> exit 2
    res_l_non_list = runner.invoke(
        app,
        ["case-list", "-s", str(non_list_store)],
    )
    assert res_l_non_list.exit_code == 2

    # 8. case-list table format empty store
    empty_store = tmp_path / "empty_cases.json"
    empty_store.write_text("[]", encoding="utf-8")
    res_l_empty_tbl = runner.invoke(
        app,
        ["case-list", "-s", str(empty_store), "-f", "table"],
    )
    assert res_l_empty_tbl.exit_code == 0
    assert "No fraud cases found." in res_l_empty_tbl.output

    # Add a non-dict item and an SLA breached case to store_file
    stored_cases.append("not_a_dict_case")
    # Mark case 2 as SLA breached in stored data for filter testing
    stored_cases[1]["is_sla_breached"] = True
    store_file.write_text(json.dumps(stored_cases), encoding="utf-8")

    # 9. case-list json format without filters
    res_l_all = runner.invoke(
        app,
        ["case-list", "-s", str(store_file)],
    )
    assert res_l_all.exit_code == 0
    all_data = json.loads(res_l_all.output)
    assert all_data["total_count"] == 2

    # 10. case-list table format
    res_l_tbl = runner.invoke(
        app,
        ["case-list", "-s", str(store_file), "-f", "table"],
    )
    assert res_l_tbl.exit_code == 0
    assert "CASE ID" in res_l_tbl.output
    assert "TENANT" in res_l_tbl.output
    assert "YES" in res_l_tbl.output

    # 11. case-list filters: tenant, status, priority, analyst, sla_breached
    res_l_tenant = runner.invoke(
        app,
        ["case-list", "-s", str(store_file), "-t", "fintech_a"],
    )
    assert json.loads(res_l_tenant.output)["total_count"] == 1

    res_l_status = runner.invoke(
        app,
        ["case-list", "-s", str(store_file), "--status", "investigating"],
    )
    assert json.loads(res_l_status.output)["total_count"] == 2

    res_l_prio = runner.invoke(
        app,
        ["case-list", "-s", str(store_file), "-p", "low"],
    )
    assert json.loads(res_l_prio.output)["total_count"] == 1

    res_l_analyst = runner.invoke(
        app,
        ["case-list", "-s", str(store_file), "-u", "analyst_bob"],
    )
    assert json.loads(res_l_analyst.output)["total_count"] == 1

    res_l_breached = runner.invoke(
        app,
        ["case-list", "-s", str(store_file), "--sla-breached-only"],
    )
    assert json.loads(res_l_breached.output)["total_count"] == 1

    # 12. case-inspect errors
    res_i_missing = runner.invoke(
        app,
        ["case-inspect", "-s", str(tmp_path / "none.json"), "-c", "c_1"],
    )
    assert res_i_missing.exit_code == 2

    res_i_corrupt = runner.invoke(
        app,
        ["case-inspect", "-s", str(corrupt_store), "-c", "c_1"],
    )
    assert res_i_corrupt.exit_code == 2

    res_i_non_list = runner.invoke(
        app,
        ["case-inspect", "-s", str(non_list_store), "-c", "c_1"],
    )
    assert res_i_non_list.exit_code == 2

    res_i_not_found = runner.invoke(
        app,
        ["case-inspect", "-s", str(store_file), "-c", "nonexistent_case"],
    )
    assert res_i_not_found.exit_code == 2
    assert "not found in store file" in res_i_not_found.output

    # 13. case-inspect success (json and table)
    res_i_json = runner.invoke(
        app,
        ["case-inspect", "-s", str(store_file), "-c", case_1_id],
    )
    assert res_i_json.exit_code == 0
    assert json.loads(res_i_json.output)["case_id"] == case_1_id

    res_i_tbl = runner.invoke(
        app,
        ["case-inspect", "-s", str(store_file), "-c", case_1_id, "-f", "table"],
    )
    assert res_i_tbl.exit_code == 0
    assert f"Case ID:        {case_1_id}" in res_i_tbl.output

    # 14. case-resolve errors
    res_r_bad_disp = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(store_file),
            "-c",
            case_1_id,
            "-d",
            "invalid_disp",
        ],
    )
    assert res_r_bad_disp.exit_code == 2
    assert "Invalid disposition" in res_r_bad_disp.output

    res_r_missing = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(tmp_path / "none.json"),
            "-c",
            case_1_id,
            "-d",
            "confirmed_fraud",
        ],
    )
    assert res_r_missing.exit_code == 2

    res_r_corrupt = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(corrupt_store),
            "-c",
            case_1_id,
            "-d",
            "confirmed_fraud",
        ],
    )
    assert res_r_corrupt.exit_code == 2

    res_r_non_list = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(non_list_store),
            "-c",
            case_1_id,
            "-d",
            "confirmed_fraud",
        ],
    )
    assert res_r_non_list.exit_code == 2

    res_r_not_found = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(store_file),
            "-c",
            "nonexistent_case",
            "-d",
            "confirmed_fraud",
        ],
    )
    assert res_r_not_found.exit_code == 2

    # 14b. case-resolve CaseError exception handling -> exit 2
    from fraud_detection.cases import CaseValidationError

    with patch(
        "fraud_detection.cli.CaseManager.resolve_case",
        side_effect=CaseValidationError("Forced resolution failure"),
    ):
        res_r_fail = runner.invoke(
            app,
            [
                "case-resolve",
                "-s",
                str(store_file),
                "-c",
                case_1_id,
                "-d",
                "confirmed_fraud",
            ],
        )
        assert res_r_fail.exit_code == 2
        assert "Failed to resolve case" in res_r_fail.output

    # 15. case-resolve success (json and table)
    res_r_json = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(store_file),
            "-c",
            case_1_id,
            "-d",
            "confirmed_fraud",
            "--actor",
            "lead_analyst",
            "-n",
            "Confirmed account takeover.",
        ],
    )
    assert res_r_json.exit_code == 0
    r_json_data = json.loads(res_r_json.output)
    assert r_json_data["status"] == "resolved"
    assert r_json_data["disposition"] == "confirmed_fraud"

    res_r_tbl = runner.invoke(
        app,
        [
            "case-resolve",
            "-s",
            str(store_file),
            "-c",
            case_2_id,
            "-d",
            "false_positive",
            "-f",
            "table",
        ],
    )
    assert res_r_tbl.exit_code == 0
    assert "Disposition: false_positive" in res_r_tbl.output

    # 16. case-evidence errors
    res_e_missing = runner.invoke(
        app,
        ["case-evidence", "-s", str(tmp_path / "none.json"), "-c", case_1_id],
    )
    assert res_e_missing.exit_code == 2

    res_e_corrupt = runner.invoke(
        app,
        ["case-evidence", "-s", str(corrupt_store), "-c", case_1_id],
    )
    assert res_e_corrupt.exit_code == 2

    res_e_non_list = runner.invoke(
        app,
        ["case-evidence", "-s", str(non_list_store), "-c", case_1_id],
    )
    assert res_e_non_list.exit_code == 2

    res_e_not_found = runner.invoke(
        app,
        ["case-evidence", "-s", str(store_file), "-c", "unknown_c"],
    )
    assert res_e_not_found.exit_code == 2

    # 17. case-evidence success (json, table, output file)
    evidence_file = tmp_path / "evidence_export.json"
    res_e_json = runner.invoke(
        app,
        [
            "case-evidence",
            "-s",
            str(store_file),
            "-c",
            case_1_id,
            "-o",
            str(evidence_file),
        ],
    )
    assert res_e_json.exit_code == 0
    e_data = json.loads(res_e_json.output)
    assert e_data["case_id"] == case_1_id
    assert "sha256_fingerprint" in e_data
    assert evidence_file.is_file()
    assert (
        json.loads(evidence_file.read_text(encoding="utf-8"))["package_id"] == e_data["package_id"]
    )

    res_e_tbl = runner.invoke(
        app,
        [
            "case-evidence",
            "-s",
            str(store_file),
            "-c",
            case_1_id,
            "-f",
            "table",
        ],
    )
    assert res_e_tbl.exit_code == 0
    assert f"Case ID:      {case_1_id}" in res_e_tbl.output
    assert "Integrity:    True" in res_e_tbl.output


def test_chargeback_cli_commands(tmp_path: Path) -> None:
    """Validate all chargeback-* CLI commands: ingest, list, inspect, represent, resolve."""
    from fraud_detection.cli import app

    runner = CliRunner()
    store_file = tmp_path / "chargebacks.json"

    # 1. chargeback-ingest: invalid scheme -> exit 2
    res_bad_scheme = runner.invoke(
        app,
        [
            "chargeback-ingest",
            "-x",
            "tx1",
            "--scheme",
            "invalid_scheme",
            "-r",
            "10.4",
        ],
    )
    assert res_bad_scheme.exit_code == 2
    assert "Invalid card scheme" in res_bad_scheme.output

    # 1b. chargeback-ingest: validation error (negative amount) -> exit 2
    res_bad_amt = runner.invoke(
        app,
        [
            "chargeback-ingest",
            "-x",
            "tx1",
            "--scheme",
            "visa",
            "-r",
            "10.4",
            "-a",
            "-50.0",
        ],
    )
    assert res_bad_amt.exit_code == 2
    assert "Failed to ingest chargeback" in res_bad_amt.output

    # 1c. chargeback-ingest: without store_file -> exit 0
    res_no_store = runner.invoke(
        app,
        [
            "chargeback-ingest",
            "-x",
            "tx_no_store",
            "--scheme",
            "visa",
            "-r",
            "10.4",
            "-a",
            "200.0",
        ],
    )
    assert res_no_store.exit_code == 0
    parsed_no_store = json.loads(res_no_store.output)
    assert parsed_no_store["transaction_id"] == "tx_no_store"
    assert parsed_no_store["dispute_id"].startswith("dsp_")

    # 2. chargeback-ingest: valid ingest writing to store_file
    res_ingest_1 = runner.invoke(
        app,
        [
            "chargeback-ingest",
            "-x",
            "tx_cli_001",
            "--scheme",
            "visa",
            "-r",
            "10.4",
            "-a",
            "450.0",
            "-c",
            "USD",
            "-t",
            "tenant_omega",
            "--scheme-dispute-id",
            "vrol_99",
            "-s",
            str(store_file),
        ],
    )
    assert res_ingest_1.exit_code == 0
    d1 = json.loads(res_ingest_1.output)
    d1_id = d1["dispute_id"]
    assert d1_id.startswith("dsp_")
    assert store_file.is_file()

    # 3. chargeback-ingest: table format
    res_ingest_2 = runner.invoke(
        app,
        [
            "chargeback-ingest",
            "-x",
            "tx_cli_002",
            "--scheme",
            "mastercard",
            "-r",
            "4853",
            "-a",
            "120.0",
            "-t",
            "tenant_omega",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_ingest_2.exit_code == 0
    assert "Dispute ID:" in res_ingest_2.output
    assert "Scheme:         mastercard" in res_ingest_2.output
    assert "Category:       consumer_dispute" in res_ingest_2.output

    # Read back records from store_file
    stored_records = json.loads(store_file.read_text(encoding="utf-8"))
    assert len(stored_records) == 2
    d2_id = stored_records[1]["dispute_id"]

    # 4. chargeback-list: invalid / missing store file -> exit 2
    res_l_missing = runner.invoke(app, ["chargeback-list", "-s", str(tmp_path / "none.json")])
    assert res_l_missing.exit_code == 2

    corrupt_store = tmp_path / "corrupt.json"
    corrupt_store.write_text("{corrupt", encoding="utf-8")
    res_l_corrupt = runner.invoke(app, ["chargeback-list", "-s", str(corrupt_store)])
    assert res_l_corrupt.exit_code == 2

    non_list_store = tmp_path / "non_list.json"
    non_list_store.write_text('{"key": "val"}', encoding="utf-8")
    res_l_non_list = runner.invoke(app, ["chargeback-list", "-s", str(non_list_store)])
    assert res_l_non_list.exit_code == 2

    # 5. chargeback-list: filters
    res_l_all = runner.invoke(app, ["chargeback-list", "-s", str(store_file)])
    assert res_l_all.exit_code == 0
    assert json.loads(res_l_all.output)["total_count"] == 2

    res_l_visa = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "--scheme", "visa"],
    )
    assert res_l_visa.exit_code == 0
    assert json.loads(res_l_visa.output)["total_count"] == 1

    res_l_cat = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "--category", "consumer_dispute"],
    )
    assert res_l_cat.exit_code == 0
    assert json.loads(res_l_cat.output)["total_count"] == 1

    res_l_tenant = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "-t", "tenant_omega"],
    )
    assert res_l_tenant.exit_code == 0
    assert json.loads(res_l_tenant.output)["total_count"] == 2

    res_l_stage = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "--stage", "first_chargeback"],
    )
    assert res_l_stage.exit_code == 0
    assert json.loads(res_l_stage.output)["total_count"] == 2

    res_l_exp = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "--expired-only"],
    )
    assert res_l_exp.exit_code == 0
    assert json.loads(res_l_exp.output)["total_count"] == 0

    # Table format list
    res_l_tbl = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "-f", "table"],
    )
    assert res_l_tbl.exit_code == 0
    assert "DISPUTE ID" in res_l_tbl.output
    assert "WINNABILITY" in res_l_tbl.output

    # Table format empty match
    res_l_empty = runner.invoke(
        app,
        ["chargeback-list", "-s", str(store_file), "-t", "nonexistent_tenant", "-f", "table"],
    )
    assert res_l_empty.exit_code == 0
    assert "No chargeback disputes found." in res_l_empty.output

    # 6. chargeback-inspect: missing / not found / valid
    res_i_missing = runner.invoke(
        app,
        ["chargeback-inspect", "-s", str(tmp_path / "none.json"), "-d", d1_id],
    )
    assert res_i_missing.exit_code == 2

    res_i_not_found = runner.invoke(
        app,
        ["chargeback-inspect", "-s", str(store_file), "-d", "dsp_nonexistent"],
    )
    assert res_i_not_found.exit_code == 2
    assert "not found in store file" in res_i_not_found.output

    res_i_json = runner.invoke(
        app,
        ["chargeback-inspect", "-s", str(store_file), "-d", d1_id],
    )
    assert res_i_json.exit_code == 0
    assert json.loads(res_i_json.output)["dispute_id"] == d1_id

    res_i_tbl = runner.invoke(
        app,
        ["chargeback-inspect", "-s", str(store_file), "-d", d1_id, "-f", "table"],
    )
    assert res_i_tbl.exit_code == 0
    assert f"Dispute ID:      {d1_id}" in res_i_tbl.output
    assert "Scheme:          visa" in res_i_tbl.output

    # 7. chargeback-represent: missing / not found / valid
    res_rep_missing = runner.invoke(
        app,
        ["chargeback-represent", "-s", str(tmp_path / "none.json"), "-d", d1_id],
    )
    assert res_rep_missing.exit_code == 2

    res_rep_not_found = runner.invoke(
        app,
        ["chargeback-represent", "-s", str(store_file), "-d", "dsp_nonexistent"],
    )
    assert res_rep_not_found.exit_code == 2

    res_rep_valid = runner.invoke(
        app,
        [
            "chargeback-represent",
            "-s",
            str(store_file),
            "-d",
            d1_id,
            "-p",
            "pkg_cli_01",
            "--fingerprint",
            "f" * 64,
            "-n",
            "Compelling evidence attached",
            "--actor",
            "analyst_bob",
            "-f",
            "table",
        ],
    )
    assert res_rep_valid.exit_code == 0
    assert "Stage:          represented" in res_rep_valid.output
    assert "Package ID:     pkg_cli_01" in res_rep_valid.output

    # Represent second dispute with JSON format
    res_rep_d2 = runner.invoke(
        app,
        [
            "chargeback-represent",
            "-s",
            str(store_file),
            "-d",
            d2_id,
            "-p",
            "pkg_cli_02",
        ],
    )
    assert res_rep_d2.exit_code == 0
    assert json.loads(res_rep_d2.output)["stage"] == "represented"

    # 8. chargeback-resolve: invalid outcome / missing / not found / valid
    res_res_bad_outcome = runner.invoke(
        app,
        [
            "chargeback-resolve",
            "-s",
            str(store_file),
            "-d",
            d1_id,
            "-o",
            "invalid_stage",
        ],
    )
    assert res_res_bad_outcome.exit_code == 2
    assert "Invalid outcome" in res_res_bad_outcome.output

    res_res_missing = runner.invoke(
        app,
        [
            "chargeback-resolve",
            "-s",
            str(tmp_path / "none.json"),
            "-d",
            d1_id,
            "-o",
            "resolved_won",
        ],
    )
    assert res_res_missing.exit_code == 2

    res_res_not_found = runner.invoke(
        app,
        [
            "chargeback-resolve",
            "-s",
            str(store_file),
            "-d",
            "dsp_nonexistent",
            "-o",
            "resolved_won",
        ],
    )
    assert res_res_not_found.exit_code == 2

    # Resolve d1 as resolved_won
    res_res_won = runner.invoke(
        app,
        [
            "chargeback-resolve",
            "-s",
            str(store_file),
            "-d",
            d1_id,
            "-o",
            "resolved_won",
            "--actor",
            "scheme_gateway",
            "-n",
            "Merchant victory",
            "-f",
            "table",
        ],
    )
    assert res_res_won.exit_code == 0
    assert "Stage:       resolved_won" in res_res_won.output
    assert "Terminal:    True" in res_res_won.output

    # Cannot represent an already resolved dispute
    res_rep_resolved = runner.invoke(
        app,
        [
            "chargeback-represent",
            "-s",
            str(store_file),
            "-d",
            d1_id,
        ],
    )
    assert res_rep_resolved.exit_code == 2
    assert "Failed to represent dispute" in res_rep_resolved.output

    # Resolve d2 as resolved_lost
    res_res_lost = runner.invoke(
        app,
        [
            "chargeback-resolve",
            "-s",
            str(store_file),
            "-d",
            d2_id,
            "-o",
            "resolved_lost",
        ],
    )
    assert res_res_lost.exit_code == 0
    d2_resolved = json.loads(res_res_lost.output)
    assert d2_resolved["stage"] == "resolved_lost"
    assert d2_resolved["is_terminal"] is True

    # 9. chargeback-ingest when store_file already has non-list content (line 9517)
    non_list_file = tmp_path / "cb_non_list.json"
    non_list_file.write_text('{"not": "a list"}', encoding="utf-8")
    res_ingest_nl = runner.invoke(
        app,
        [
            "chargeback-ingest",
            "-x",
            "tx_nl_01",
            "--scheme",
            "visa",
            "-r",
            "10.4",
            "-s",
            str(non_list_file),
        ],
    )
    assert res_ingest_nl.exit_code == 0
    nl_content = json.loads(non_list_file.read_text(encoding="utf-8"))
    assert isinstance(nl_content, list)
    assert len(nl_content) == 1

    # 10. Corrupt / non-list store handling in inspect, represent, and resolve
    assert (
        runner.invoke(app, ["chargeback-inspect", "-s", str(corrupt_store), "-d", d1_id]).exit_code
        == 2
    )
    assert (
        runner.invoke(app, ["chargeback-inspect", "-s", str(non_list_store), "-d", d1_id]).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app, ["chargeback-represent", "-s", str(corrupt_store), "-d", d1_id]
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app, ["chargeback-represent", "-s", str(non_list_store), "-d", d1_id]
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            ["chargeback-resolve", "-s", str(corrupt_store), "-d", d1_id, "-o", "resolved_won"],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            ["chargeback-resolve", "-s", str(non_list_store), "-d", d1_id, "-o", "resolved_won"],
        ).exit_code
        == 2
    )

    # 11. chargeback-list with non-dict records in store (line 9608) and stage mismatch (line 9614)
    mixed_store = tmp_path / "mixed.json"
    mixed_store.write_text(json.dumps(["string_item", 42, stored_records[0]]), encoding="utf-8")
    res_l_mixed = runner.invoke(app, ["chargeback-list", "-s", str(mixed_store)])
    assert res_l_mixed.exit_code == 0
    assert json.loads(res_l_mixed.output)["total_count"] == 1

    res_l_stage_mismatch = runner.invoke(
        app, ["chargeback-list", "-s", str(mixed_store), "--stage", "arbitration"]
    )
    assert res_l_stage_mismatch.exit_code == 0
    assert json.loads(res_l_stage_mismatch.output)["total_count"] == 0


def test_cli_ato_workflow_and_edge_cases(tmp_path: Path) -> None:
    """Validate ato-* CLI commands: login, eval, mutation, inspect, quarantine, release."""
    store_file = tmp_path / "ato_store.json"

    # 1. ato-login with table output (no store file)
    res_lgn_tbl = runner.invoke(
        app,
        ["ato-login", "-u", "usr_cli_1", "-i", "192.0.2.1", "-f", "table"],
    )
    assert res_lgn_tbl.exit_code == 0
    assert "Assessment ID:" in res_lgn_tbl.output
    assert "User ID:       usr_cli_1" in res_lgn_tbl.output

    # 2. ato-login with json output and persistence
    res_lgn_json = runner.invoke(
        app,
        [
            "ato-login",
            "-u",
            "usr_cli_1",
            "-i",
            "192.0.2.1",
            "-d",
            "dev_cli_laptop",
            "--latitude",
            "40.7128",
            "--longitude",
            "-74.0060",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_lgn_json.exit_code == 0
    lgn_data = json.loads(res_lgn_json.output)
    assert lgn_data["user_id"] == "usr_cli_1"
    assert lgn_data["recommended_action"] == "allow"
    assert store_file.exists()

    # 3. ato-mutation
    res_mut = runner.invoke(
        app,
        [
            "ato-mutation",
            "-u",
            "usr_cli_1",
            "-m",
            "password_change",
            "-c",
            "web",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_mut.exit_code == 0
    assert "Mutation ID:" in res_mut.output
    assert "Type:        password_change" in res_mut.output

    # 4. ato-inspect (table & json)
    res_insp_tbl = runner.invoke(
        app,
        ["ato-inspect", "-u", "usr_cli_1", "-s", str(store_file), "-f", "table"],
    )
    assert res_insp_tbl.exit_code == 0
    assert "User ID:        usr_cli_1" in res_insp_tbl.output
    assert "dev_cli_laptop" in res_insp_tbl.output

    res_insp_json = runner.invoke(
        app,
        ["ato-inspect", "-u", "usr_cli_1", "-s", str(store_file), "-f", "json"],
    )
    assert res_insp_json.exit_code == 0
    prof = json.loads(res_insp_json.output)
    assert prof["user_id"] == "usr_cli_1"
    assert "dev_cli_laptop" in prof["known_devices"]
    assert len(prof["mutations"]) == 1

    # 5. ato-eval
    res_eval = runner.invoke(
        app,
        [
            "ato-eval",
            "-u",
            "usr_cli_1",
            "-a",
            "checkout",
            "--amount",
            "150.0",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_eval.exit_code == 0
    eval_res = json.loads(res_eval.output)
    assert eval_res["user_id"] == "usr_cli_1"

    # ato-eval with table output
    res_eval_tbl = runner.invoke(
        app,
        ["ato-eval", "-u", "usr_cli_1", "-f", "table"],
    )
    assert res_eval_tbl.exit_code == 0
    assert "Assessment ID:" in res_eval_tbl.output

    # 6. ato-quarantine (table & json)
    res_q_tbl = runner.invoke(
        app,
        [
            "ato-quarantine",
            "-u",
            "usr_cli_1",
            "-r",
            "Security incident 404",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_q_tbl.exit_code == 0
    assert "Status:      QUARANTINED" in res_q_tbl.output

    res_q_json = runner.invoke(
        app,
        [
            "ato-quarantine",
            "-u",
            "usr_cli_1",
            "-r",
            "Suspicious API usage",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_q_json.exit_code == 0
    assert json.loads(res_q_json.output)["status"] == "quarantined"

    # Verify quarantine state in inspection
    res_insp_q = runner.invoke(
        app,
        ["ato-inspect", "-u", "usr_cli_1", "-s", str(store_file), "-f", "table"],
    )
    assert res_insp_q.exit_code == 0
    assert "Quarantined:    True" in res_insp_q.output

    # 7. ato-release (table & json)
    res_rel_tbl = runner.invoke(
        app,
        [
            "ato-release",
            "-u",
            "usr_cli_1",
            "-r",
            "Identity verified by tier 2",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_rel_tbl.exit_code == 0
    assert "Status:      RELEASED" in res_rel_tbl.output

    res_rel_json = runner.invoke(
        app,
        [
            "ato-release",
            "-u",
            "usr_cli_1",
            "-r",
            "Verified via MFA challenge",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_rel_json.exit_code == 0
    assert json.loads(res_rel_json.output)["status"] == "released"

    # 8. ato-mutation with json output
    res_mut_json = runner.invoke(
        app,
        [
            "ato-mutation",
            "-u",
            "usr_cli_1",
            "-m",
            "email_change",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_mut_json.exit_code == 0
    assert json.loads(res_mut_json.output)["mutation_type"] == "email_change"

    # 9. Error edge cases
    # Invalid outcome -> exit code 2
    res_err_outcome = runner.invoke(
        app,
        ["ato-login", "-u", "u1", "-o", "invalid_outcome"],
    )
    assert res_err_outcome.exit_code == 2

    # Invalid mutation type -> exit code 2
    res_err_mut = runner.invoke(
        app,
        ["ato-mutation", "-u", "u1", "-m", "invalid_mutation", "-s", str(store_file)],
    )
    assert res_err_mut.exit_code == 2

    # Corrupt store file -> exit code 2
    corrupt_file = tmp_path / "corrupt_ato.json"
    corrupt_file.write_text("{not valid json", encoding="utf-8")
    assert runner.invoke(app, ["ato-inspect", "-u", "u1", "-s", str(corrupt_file)]).exit_code == 2

    # Non-dict store file -> exit code 2
    non_dict_file = tmp_path / "non_dict_ato.json"
    non_dict_file.write_text(json.dumps(["just", "a", "list"]), encoding="utf-8")
    assert runner.invoke(app, ["ato-inspect", "-u", "u1", "-s", str(non_dict_file)]).exit_code == 2


def test_aml_cli_workflows(tmp_path: Path) -> None:
    """Validate aml-* CLI commands: screen, monitor, alerts, sar-generate, sar-list, sar-status."""
    runner = CliRunner()
    store_file = tmp_path / "aml_store.json"

    # 1. aml-screen against default watchlists (table & json)
    res_scr_tbl = runner.invoke(
        app,
        ["aml-screen", "-n", "Sergei Ivanov", "-t", "0.80", "-f", "table"],
    )
    assert res_scr_tbl.exit_code == 0
    assert "Screening Query: Sergei Ivanov" in res_scr_tbl.stdout
    assert "Matches Found:" in res_scr_tbl.stdout

    res_scr_json = runner.invoke(
        app,
        ["aml-screen", "-n", "Vladimir Putin", "-t", "0.85", "-f", "json"],
    )
    assert res_scr_json.exit_code == 0
    matches_data = json.loads(res_scr_json.stdout)
    assert isinstance(matches_data, list)
    assert len(matches_data) > 0
    assert matches_data[0]["matched_entry"]["watchlist_type"] == "ofac_sdn"

    # aml-screen with custom watchlist file
    custom_wl_file = tmp_path / "custom_wl.json"
    custom_wl_file.write_text(
        json.dumps(
            [
                {
                    "entity_id": "wl_custom_001",
                    "name": "Tony Montana",
                    "aliases": ["Scarface"],
                    "watchlist_type": "pep",
                    "country": "CU",
                }
            ]
        ),
        encoding="utf-8",
    )
    res_custom_scr = runner.invoke(
        app,
        ["aml-screen", "-n", "Tony Montana", "-w", str(custom_wl_file), "-f", "table"],
    )
    assert res_custom_scr.exit_code == 0
    assert "Matches Found:   1" in res_custom_scr.stdout

    # 2. aml-monitor: low-risk transaction with table output (default aml_store.json fallback)
    res_mon_low = runner.invoke(
        app,
        [
            "aml-monitor",
            "-u",
            "usr_aml_1",
            "-a",
            "150.0",
            "-c",
            "merch_groceries",
            "--country",
            "US",
            "-d",
            "outbound",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_mon_low.exit_code == 0
    assert "User ID:        usr_aml_1" in res_mon_low.stdout
    assert "Policy Action:  pass" in res_mon_low.stdout

    # 3. aml-monitor: high-risk sanction entity with json output and persistence
    res_mon_sanction = runner.invoke(
        app,
        [
            "aml-monitor",
            "-u",
            "usr_aml_bad",
            "-a",
            "75000.0",
            "-c",
            "entity_suspicious",
            "-n",
            "Sergei Ivanov",
            "--country",
            "RU",
            "-d",
            "outbound",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_mon_sanction.exit_code == 0
    assess_data = json.loads(res_mon_sanction.stdout)
    assert assess_data["risk_level"] in ("high", "critical")
    assert assess_data["recommended_action"] == "file_sar_block"
    assert "sanction_pep_match" in assess_data["score_breakdown"]
    assert assess_data["alert"] is not None
    sanction_alert_id = assess_data["alert"]["alert_id"]

    # 4. aml-monitor: structuring pattern (3 sub-threshold transactions)
    for _ in range(3):
        runner.invoke(
            app,
            [
                "aml-monitor",
                "-u",
                "usr_aml_structurer",
                "-a",
                "9500.0",
                "-s",
                str(store_file),
            ],
        )

    # 5. aml-alerts (table and json output with filtering)
    res_alerts_tbl = runner.invoke(
        app,
        ["aml-alerts", "-s", str(store_file), "-f", "table"],
    )
    assert res_alerts_tbl.exit_code == 0
    assert "Alerts (" in res_alerts_tbl.stdout

    res_alerts_json = runner.invoke(
        app,
        [
            "aml-alerts",
            "-u",
            "usr_aml_bad",
            "-t",
            "sanction_pep_match",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_alerts_json.exit_code == 0
    filtered_alerts = json.loads(res_alerts_json.stdout)
    assert len(filtered_alerts) > 0
    assert filtered_alerts[0]["alert_id"] == sanction_alert_id

    # 6. aml-sar-generate: compile SAR dossier from sanction alert
    res_sar_gen = runner.invoke(
        app,
        [
            "aml-sar-generate",
            "-u",
            "usr_aml_bad",
            "-a",
            sanction_alert_id,
            "-n",
            "Sergei Ivanov",
            "--narrative",
            "High confidence OFAC sanctions match on international wire transfer.",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_sar_gen.exit_code == 0
    assert "SAR ID:" in res_sar_gen.stdout
    assert "Filing Status: draft" in res_sar_gen.stdout

    # aml-sar-generate with json output
    res_sar_gen_json = runner.invoke(
        app,
        [
            "aml-sar-generate",
            "-u",
            "usr_aml_bad",
            "-a",
            sanction_alert_id,
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_sar_gen_json.exit_code == 0
    sar_data = json.loads(res_sar_gen_json.stdout)
    sar_id = sar_data["sar_id"]
    assert sar_data["status"] == "draft"

    # 7. aml-sar-list (table & json)
    res_sar_list_tbl = runner.invoke(
        app,
        ["aml-sar-list", "-s", str(store_file), "-f", "table"],
    )
    assert res_sar_list_tbl.exit_code == 0
    assert "SAR Dossiers (" in res_sar_list_tbl.stdout

    res_sar_list_json = runner.invoke(
        app,
        ["aml-sar-list", "--status", "draft", "-s", str(store_file), "-f", "json"],
    )
    assert res_sar_list_json.exit_code == 0
    sars_list = json.loads(res_sar_list_json.stdout)
    assert len(sars_list) >= 2

    # 8. aml-sar-status: transition draft -> pending_review -> approved -> filed
    res_st1 = runner.invoke(
        app,
        [
            "aml-sar-status",
            "--sar-id",
            sar_id,
            "--status",
            "pending_review",
            "-r",
            "officer_alice",
            "-c",
            "Escalated for senior compliance officer review.",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_st1.exit_code == 0
    assert "New Status:    pending_review" in res_st1.stdout

    res_st2 = runner.invoke(
        app,
        [
            "aml-sar-status",
            "--sar-id",
            sar_id,
            "--status",
            "approved",
            "-r",
            "officer_bob",
            "-c",
            "Approved for regulatory submission to FinCEN.",
            "-s",
            str(store_file),
        ],
    )
    assert res_st2.exit_code == 0
    assert "New Status:    approved" in res_st2.stdout

    res_st3 = runner.invoke(
        app,
        [
            "aml-sar-status",
            "--sar-id",
            sar_id,
            "--status",
            "filed",
            "-r",
            "officer_bob",
            "-c",
            "Submitted via FinCEN BSA Direct.",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_st3.exit_code == 0
    filed_data = json.loads(res_st3.stdout)
    assert filed_data["status"] == "filed"
    assert filed_data["filing_date"] != ""


def test_aml_cli_error_branches(tmp_path: Path) -> None:
    """Validate error branches and exit code 2 handling in aml-* CLI commands."""
    runner = CliRunner()
    store_file = tmp_path / "aml_store.json"

    # Invalid direction
    res_dir = runner.invoke(
        app,
        ["aml-monitor", "-u", "u1", "-a", "100.0", "-d", "invalid_dir"],
    )
    assert res_dir.exit_code == 2
    assert "Invalid transaction direction" in res_dir.stderr

    # Non-existent watchlist file
    res_missing_wl = runner.invoke(
        app,
        ["aml-screen", "-n", "Target", "-w", str(tmp_path / "missing.json")],
    )
    assert res_missing_wl.exit_code == 2
    assert "Watchlist file not found" in res_missing_wl.stderr

    # Corrupt watchlist file
    corrupt_wl = tmp_path / "corrupt_wl.json"
    corrupt_wl.write_text("{invalid json", encoding="utf-8")
    res_corrupt_wl = runner.invoke(
        app,
        ["aml-screen", "-n", "Target", "-w", str(corrupt_wl)],
    )
    assert res_corrupt_wl.exit_code == 2

    # Invalid typology in aml-alerts
    res_bad_typ = runner.invoke(
        app,
        ["aml-alerts", "-t", "unknown_typology", "-s", str(store_file)],
    )
    assert res_bad_typ.exit_code == 2

    # Invalid risk level in aml-alerts
    res_bad_rl = runner.invoke(
        app,
        ["aml-alerts", "-r", "ultra_extreme", "-s", str(store_file)],
    )
    assert res_bad_rl.exit_code == 2

    # Corrupt store file
    corrupt_store = tmp_path / "corrupt_store.json"
    corrupt_store.write_text("{bad json", encoding="utf-8")
    assert runner.invoke(app, ["aml-alerts", "-s", str(corrupt_store)]).exit_code == 2

    # Non-dict store file
    non_dict = tmp_path / "non_dict.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    assert runner.invoke(app, ["aml-alerts", "-s", str(non_dict)]).exit_code == 2

    # aml-sar-generate with empty alert IDs
    res_empty_alerts = runner.invoke(
        app,
        ["aml-sar-generate", "-u", "u1", "-a", " , ", "-s", str(store_file)],
    )
    assert res_empty_alerts.exit_code == 2

    # aml-sar-status with non-existent SAR ID
    res_no_sar = runner.invoke(
        app,
        [
            "aml-sar-status",
            "--sar-id",
            "non_existent_sar",
            "--status",
            "pending_review",
            "-s",
            str(store_file),
        ],
    )
    assert res_no_sar.exit_code == 2
    assert "not found" in res_no_sar.stderr

    # aml-sar-status with invalid status string
    res_bad_st = runner.invoke(
        app,
        [
            "aml-sar-status",
            "--sar-id",
            "sar_123",
            "--status",
            "invalid_status",
            "-s",
            str(store_file),
        ],
    )
    assert res_bad_st.exit_code == 2

    # aml-sar-list with invalid status string
    res_bad_list_st = runner.invoke(
        app,
        ["aml-sar-list", "--status", "invalid_status", "-s", str(store_file)],
    )
    assert res_bad_list_st.exit_code == 2


def test_sif_cli_workflows(tmp_path: Path) -> None:
    """Validate sif-check-ssn, sif-eval, sif-inspect, and sif-summary CLI workflows."""
    runner = CliRunner()
    store_file = tmp_path / "sif_state.json"

    # 1. sif-check-ssn (table)
    res_ssn_tbl = runner.invoke(
        app,
        ["sif-check-ssn", "--ssn", "050-12-3456", "--dob", "1980-01-01"],
    )
    assert res_ssn_tbl.exit_code == 0
    assert "SSN Valid:        True" in res_ssn_tbl.stdout
    assert "New York" in res_ssn_tbl.stdout

    # 2. sif-check-ssn (json) for deceased SSN
    res_ssn_json = runner.invoke(
        app,
        ["sif-check-ssn", "--ssn", "042-12-9999", "--format", "json"],
    )
    assert res_ssn_json.exit_code == 0
    data_ssn = json.loads(res_ssn_json.stdout)
    assert data_ssn["is_valid"] is False
    assert data_ssn["is_deceased"] is True

    # 3. sif-eval (legitimate, table)
    res_eval_tbl = runner.invoke(
        app,
        [
            "sif-eval",
            "--ssn",
            "050-12-3456",
            "--first-name",
            "Tony",
            "--last-name",
            "Stark",
            "--dob",
            "1970-05-29",
            "--address",
            "10880 Malibu Point, Malibu, CA",
            "--phone",
            "+13105554321",
            "--email",
            "tony@starkindustries.com",
            "--applicant-id",
            "app_stark",
            "--credit-line",
            "100000.0",
            "-s",
            str(store_file),
        ],
    )
    assert res_eval_tbl.exit_code == 0
    assert "Applicant ID:     app_stark" in res_eval_tbl.stdout
    assert "Policy Action:    approve" in res_eval_tbl.stdout
    assert store_file.exists()

    # 4. sif-eval (deceased, json)
    res_eval_dec = runner.invoke(
        app,
        [
            "sif-eval",
            "--ssn",
            "042-12-9999",
            "--first-name",
            "Arthur",
            "--last-name",
            "Pendelton",
            "--dob",
            "1950-01-01",
            "--address",
            "10 Ghost St, Hartford, CT",
            "--phone",
            "+12035551212",
            "--email",
            "arthur@example.com",
            "--applicant-id",
            "app_dec",
            "-s",
            str(store_file),
            "--format",
            "json",
        ],
    )
    assert res_eval_dec.exit_code == 0
    data_dec = json.loads(res_eval_dec.stdout)
    assert data_dec["action"] == "decline_block"
    assert data_dec["risk_score"] == 1.0
    ass_id_dec = data_dec["assessment_id"]

    # 5. sif-inspect by applicant-id (table)
    res_insp_app = runner.invoke(
        app,
        ["sif-inspect", "-a", "app_stark", "-s", str(store_file)],
    )
    assert res_insp_app.exit_code == 0
    assert "Applicant ID:     app_stark" in res_insp_app.stdout
    assert "Tony Stark" in res_insp_app.stdout

    # 6. sif-inspect by assessment-id (json)
    res_insp_ass = runner.invoke(
        app,
        ["sif-inspect", "-i", ass_id_dec, "-s", str(store_file), "--format", "json"],
    )
    assert res_insp_ass.exit_code == 0
    data_insp_ass = json.loads(res_insp_ass.stdout)
    assert data_insp_ass["assessment_id"] == ass_id_dec

    # 7. sif-summary (table)
    res_sum_tbl = runner.invoke(
        app,
        ["sif-summary", "-s", str(store_file)],
    )
    assert res_sum_tbl.exit_code == 0
    assert "Total Profiles:     2" in res_sum_tbl.stdout
    assert "Total Assessments:  2" in res_sum_tbl.stdout

    # 8. sif-summary (json)
    res_sum_json = runner.invoke(
        app,
        ["sif-summary", "-s", str(store_file), "--format", "json"],
    )
    assert res_sum_json.exit_code == 0
    data_sum = json.loads(res_sum_json.stdout)
    assert data_sum["total_profiles"] == 2
    assert data_sum["total_assessments"] == 2


def test_sif_cli_error_branches(tmp_path: Path) -> None:
    """Validate error branches and exit code 2 in sif-* CLI commands."""
    runner = CliRunner()
    store_file = tmp_path / "sif_state.json"

    # sif-inspect without any ID
    res_no_id = runner.invoke(app, ["sif-inspect", "-s", str(store_file)])
    assert res_no_id.exit_code == 2
    assert "Must provide either --applicant-id or --assessment-id" in res_no_id.stderr

    # sif-inspect with non-existent applicant
    res_no_app = runner.invoke(app, ["sif-inspect", "-a", "unknown_app", "-s", str(store_file)])
    assert res_no_app.exit_code == 2
    assert "not found in store" in res_no_app.stderr

    # sif-inspect with non-existent assessment
    res_no_ass = runner.invoke(app, ["sif-inspect", "-i", "unknown_ass", "-s", str(store_file)])
    assert res_no_ass.exit_code == 2
    assert "not found in store" in res_no_ass.stderr

    # Corrupt store file
    corrupt_store = tmp_path / "corrupt.json"
    corrupt_store.write_text("{bad json", encoding="utf-8")
    res_corrupt = runner.invoke(app, ["sif-inspect", "-a", "app1", "-s", str(corrupt_store)])
    assert res_corrupt.exit_code == 2

    # Non-dict store file
    nondict_store = tmp_path / "nondict.json"
    nondict_store.write_text("[]", encoding="utf-8")
    res_nondict = runner.invoke(app, ["sif-inspect", "-a", "app1", "-s", str(nondict_store)])
    assert res_nondict.exit_code == 2


def test_mule_cli_workflows_and_errors(tmp_path: Path) -> None:
    """Validate mule-ingest, mule-eval, mule-inspect, mule-summary, and error paths."""
    runner = CliRunner()
    store_file = tmp_path / "mule_state.json"

    # 1. Ingest inbound + rapid crypto outbound
    r1 = runner.invoke(
        app,
        [
            "mule-ingest",
            "-a",
            "acct_cli_1",
            "-c",
            "src_1",
            "-d",
            "inbound",
            "-m",
            "5000",
            "-t",
            "2026-11-12T10:00:00+00:00",
            "-s",
            str(store_file),
        ],
    )
    assert r1.exit_code == 0
    assert "Account ID:       acct_cli_1" in r1.stdout

    r2 = runner.invoke(
        app,
        [
            "mule-ingest",
            "-a",
            "acct_cli_1",
            "-c",
            "crypto_1",
            "-d",
            "outbound",
            "-m",
            "4900",
            "--channel",
            "crypto_exchange",
            "-t",
            "2026-11-12T10:30:00+00:00",
            "-s",
            str(store_file),
            "--format",
            "json",
        ],
    )
    assert r2.exit_code == 0
    data_r2 = json.loads(r2.stdout)
    ass_id = data_r2["assessment_id"]
    assert data_r2["pass_through_ratio"] >= 0.95

    # 2. mule-eval (table + json)
    r_eval = runner.invoke(app, ["mule-eval", "-a", "acct_cli_1", "-s", str(store_file)])
    assert r_eval.exit_code == 0
    assert "Account ID:       acct_cli_1" in r_eval.stdout

    r_eval_json = runner.invoke(
        app, ["mule-eval", "-a", "acct_cli_2", "-s", str(store_file), "--format", "json"]
    )
    assert r_eval_json.exit_code == 0
    assert json.loads(r_eval_json.stdout)["action"] == "allow"

    # 3. mule-inspect by account & assessment (table + json)
    r_insp_acct = runner.invoke(app, ["mule-inspect", "-a", "acct_cli_1", "-s", str(store_file)])
    assert r_insp_acct.exit_code == 0
    assert "Transfers:        2" in r_insp_acct.stdout

    r_insp_ass = runner.invoke(
        app, ["mule-inspect", "-i", ass_id, "-s", str(store_file), "--format", "json"]
    )
    assert r_insp_ass.exit_code == 0
    assert json.loads(r_insp_ass.stdout)["assessment_id"] == ass_id

    # 4. mule-summary (table + json)
    r_sum = runner.invoke(app, ["mule-summary", "-s", str(store_file)])
    assert r_sum.exit_code == 0
    assert "Total Accounts:     2" in r_sum.stdout

    r_sum_json = runner.invoke(app, ["mule-summary", "-s", str(store_file), "--format", "json"])
    assert r_sum_json.exit_code == 0
    assert json.loads(r_sum_json.stdout)["total_assessments"] >= 3

    # 5. Error branches
    assert (
        runner.invoke(
            app,
            [
                "mule-ingest",
                "-a",
                "x",
                "-c",
                "y",
                "-d",
                "bad_dir",
                "-m",
                "10",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert runner.invoke(app, ["mule-inspect", "-s", str(store_file)]).exit_code == 2
    assert (
        runner.invoke(app, ["mule-inspect", "-a", "missing", "-s", str(store_file)]).exit_code == 2
    )
    assert (
        runner.invoke(app, ["mule-inspect", "-i", "missing", "-s", str(store_file)]).exit_code == 2
    )

    bad_store = tmp_path / "bad_mule.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["mule-summary", "-s", str(bad_store)]).exit_code == 2
    nondict = tmp_path / "nondict_mule.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["mule-summary", "-s", str(nondict)]).exit_code == 2


def test_first_party_cli_workflows_and_errors(tmp_path: Path) -> None:
    """Validate first-party-ingest, eval, inspect, summary, and error paths."""
    runner = CliRunner()
    store_file = tmp_path / "fp_state.json"

    r1 = runner.invoke(
        app,
        [
            "first-party-ingest",
            "-a",
            "fp_cli_1",
            "-c",
            "purchase",
            "-m",
            "100",
            "--category",
            "apparel",
            "-t",
            "2026-11-14T10:00:00+00:00",
            "-s",
            str(store_file),
        ],
    )
    assert r1.exit_code == 0
    assert "Account ID:       fp_cli_1" in r1.stdout

    r2 = runner.invoke(
        app,
        [
            "first-party-ingest",
            "-a",
            "fp_cli_1",
            "-c",
            "refund_return",
            "-m",
            "100",
            "--category",
            "apparel",
            "-t",
            "2026-11-14T11:00:00+00:00",
            "-s",
            str(store_file),
        ],
    )
    assert r2.exit_code == 0

    r3 = runner.invoke(
        app,
        [
            "first-party-ingest",
            "-a",
            "fp_cli_1",
            "-c",
            "refund_return",
            "-m",
            "100",
            "--category",
            "electronics",
            "-t",
            "2026-11-14T11:30:00+00:00",
            "-s",
            str(store_file),
            "--format",
            "json",
        ],
    )
    assert r3.exit_code == 0
    data_r3 = json.loads(r3.stdout)
    ass_id = data_r3["assessment_id"]
    assert data_r3["action"] == "restrict_instant_refund"

    r_eval = runner.invoke(app, ["first-party-eval", "-a", "fp_cli_1", "-s", str(store_file)])
    assert r_eval.exit_code == 0
    assert "Account ID:       fp_cli_1" in r_eval.stdout

    r_eval_json = runner.invoke(
        app,
        ["first-party-eval", "-a", "fp_cli_1", "-s", str(store_file), "--format", "json"],
    )
    assert r_eval_json.exit_code == 0

    r_insp_acct = runner.invoke(
        app, ["first-party-inspect", "-a", "fp_cli_1", "-s", str(store_file)]
    )
    assert r_insp_acct.exit_code == 0
    assert "Events:           3" in r_insp_acct.stdout

    r_insp_ass = runner.invoke(
        app,
        ["first-party-inspect", "-i", ass_id, "-s", str(store_file), "--format", "json"],
    )
    assert r_insp_ass.exit_code == 0
    assert json.loads(r_insp_ass.stdout)["assessment_id"] == ass_id

    r_sum = runner.invoke(app, ["first-party-summary", "-s", str(store_file)])
    assert r_sum.exit_code == 0
    assert "Total Accounts:     1" in r_sum.stdout

    r_sum_json = runner.invoke(
        app, ["first-party-summary", "-s", str(store_file), "--format", "json"]
    )
    assert r_sum_json.exit_code == 0
    assert json.loads(r_sum_json.stdout)["total_assessments"] >= 4

    # Error branches
    assert (
        runner.invoke(
            app,
            [
                "first-party-ingest",
                "-a",
                "x",
                "-c",
                "bad_claim",
                "-m",
                "10",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(app, ["first-party-eval", "-a", "missing", "-s", str(store_file)]).exit_code
        == 2
    )
    assert runner.invoke(app, ["first-party-inspect", "-s", str(store_file)]).exit_code == 2
    assert (
        runner.invoke(
            app, ["first-party-inspect", "-a", "missing", "-s", str(store_file)]
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app, ["first-party-inspect", "-i", "missing", "-s", str(store_file)]
        ).exit_code
        == 2
    )

    bad_store = tmp_path / "bad_fp.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["first-party-summary", "-s", str(bad_store)]).exit_code == 2
    nondict = tmp_path / "nondict_fp.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["first-party-summary", "-s", str(nondict)]).exit_code == 2


def test_orchestrator_cli_end_to_end(tmp_path: Path) -> None:
    """Exercise orchestrator-* CLI commands end to end."""
    store_file = tmp_path / "orch_store.json"

    res1 = runner.invoke(
        app,
        [
            "orchestrator-ingest",
            "-e",
            "ent-cli-1",
            "-d",
            "ato",
            "--score",
            "0.78",
            "-r",
            "IMPOSSIBLE_TRAVEL",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res1.exit_code == 0
    assert "ent-cli-1" in res1.stdout

    res2 = runner.invoke(
        app,
        [
            "orchestrator-ingest",
            "-e",
            "ent-cli-1",
            "-d",
            "mule",
            "--score",
            "0.84",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res2.exit_code == 0
    assert json.loads(res2.stdout)["signal_count"] == 2

    ev_res = runner.invoke(
        app,
        ["orchestrator-eval", "-e", "ent-cli-1", "-s", str(store_file), "-f", "table"],
    )
    assert ev_res.exit_code == 0
    assert "ato_to_mule_exfiltration" in ev_res.stdout

    ev_json = runner.invoke(
        app,
        ["orchestrator-eval", "-e", "ent-cli-1", "-s", str(store_file), "-f", "json"],
    )
    assert ev_json.exit_code == 0
    assert json.loads(ev_json.stdout)["risk_level"] == "critical"

    insp_tbl = runner.invoke(
        app,
        ["orchestrator-inspect", "-e", "ent-cli-1", "-s", str(store_file), "-f", "table"],
    )
    assert insp_tbl.exit_code == 0
    assert "ent-cli-1" in insp_tbl.stdout

    insp_json = runner.invoke(
        app,
        ["orchestrator-inspect", "-e", "ent-cli-1", "-s", str(store_file), "-f", "json"],
    )
    assert insp_json.exit_code == 0
    assert json.loads(insp_json.stdout)["entity_id"] == "ent-cli-1"

    sum_tbl = runner.invoke(
        app,
        ["orchestrator-summary", "-s", str(store_file), "-f", "table"],
    )
    assert sum_tbl.exit_code == 0
    assert "Unified Risk Orchestrator Summary" in sum_tbl.stdout

    sum_json = runner.invoke(
        app,
        ["orchestrator-summary", "-s", str(store_file), "-f", "json"],
    )
    assert sum_json.exit_code == 0
    assert json.loads(sum_json.stdout)["assessment_count"] == 2

    # Single-domain entity evaluation in table format (no compound patterns)
    runner.invoke(
        app,
        [
            "orchestrator-ingest",
            "-e",
            "ent-single",
            "-d",
            "ato",
            "--score",
            "0.25",
            "-s",
            str(store_file),
        ],
    )
    single_eval = runner.invoke(
        app,
        ["orchestrator-eval", "-e", "ent-single", "-s", str(store_file), "-f", "table"],
    )
    assert single_eval.exit_code == 0
    assert "Patterns:" not in single_eval.stdout


def test_orchestrator_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling in orchestrator-* CLI commands."""
    store_file = tmp_path / "orch_missing.json"
    assert (
        runner.invoke(app, ["orchestrator-eval", "-e", "missing", "-s", str(store_file)]).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app, ["orchestrator-inspect", "-e", "missing", "-s", str(store_file)]
        ).exit_code
        == 2
    )

    bad_store = tmp_path / "bad_orch.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["orchestrator-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_orch.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["orchestrator-summary", "-s", str(nondict)]).exit_code == 2


def test_soar_cli_workflows(tmp_path: Path) -> None:
    """Verify soar-execute, soar-inspect, soar-rollback, and soar-summary CLI workflows."""
    store_file = tmp_path / "soar_store.json"

    ex_tbl = runner.invoke(
        app,
        [
            "soar-execute",
            "-e",
            "ent-soar-cli-1",
            "--score",
            "0.88",
            "-r",
            "critical",
            "-p",
            "ato_to_mule_exfiltration",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert ex_tbl.exit_code == 0, ex_tbl.stdout
    assert "pb_ato_mule_exfiltration" in ex_tbl.stdout

    ex_json = runner.invoke(
        app,
        [
            "soar-execute",
            "-e",
            "ent-soar-cli-2",
            "--score",
            "0.75",
            "-r",
            "high",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert ex_json.exit_code == 0, ex_json.stdout
    exec_data = json.loads(ex_json.stdout)
    assert exec_data["playbook_id"] == "pb_high_risk_step_up"
    eid = exec_data["execution_id"]

    insp_tbl = runner.invoke(
        app,
        ["soar-inspect", "-e", "ent-soar-cli-2", "-s", str(store_file), "-f", "table"],
    )
    assert insp_tbl.exit_code == 0
    assert "ent-soar-cli-2" in insp_tbl.stdout

    insp_json = runner.invoke(
        app,
        ["soar-inspect", "-e", "ent-soar-cli-2", "-s", str(store_file), "-f", "json"],
    )
    assert insp_json.exit_code == 0
    assert len(json.loads(insp_json.stdout)) == 2

    rb_tbl = runner.invoke(
        app,
        [
            "soar-rollback",
            "-x",
            eid,
            "--reason",
            "analyst_cleared",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert rb_tbl.exit_code == 0
    assert "rolled_back" in rb_tbl.stdout

    rb_json = runner.invoke(
        app,
        [
            "soar-rollback",
            "-x",
            eid,
            "--reason",
            "repeat_rollback",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert rb_json.exit_code == 0
    assert json.loads(rb_json.stdout)["status"] == "rolled_back"

    sum_tbl = runner.invoke(
        app,
        ["soar-summary", "-s", str(store_file), "-f", "table"],
    )
    assert sum_tbl.exit_code == 0
    assert "SOAR Response Playbook Summary" in sum_tbl.stdout

    sum_json = runner.invoke(
        app,
        ["soar-summary", "-s", str(store_file), "-f", "json"],
    )
    assert sum_json.exit_code == 0
    assert json.loads(sum_json.stdout)["execution_count"] == 2


def test_soar_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling in soar-* CLI commands."""
    store_file = tmp_path / "soar_err.json"
    assert (
        runner.invoke(
            app,
            [
                "soar-execute",
                "-e",
                "ent-err",
                "--score",
                "0.9",
                "--playbook-id",
                "pb_missing",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            ["soar-rollback", "-x", "soar_missing", "-s", str(store_file)],
        ).exit_code
        == 2
    )

    bad_store = tmp_path / "bad_soar.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["soar-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_soar.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["soar-summary", "-s", str(nondict)]).exit_code == 2


def test_wallet_cli_workflows(tmp_path: Path) -> None:
    """Verify wallet-provision, wallet-token-action, wallet-inspect, and wallet-summary CLI."""
    store_file = tmp_path / "wallet_store.json"

    prov_tbl = runner.invoke(
        app,
        [
            "wallet-provision",
            "-c",
            "card-cli-1",
            "-d",
            "dev-cli-1",
            "-w",
            "wal-cli-1",
            "-p",
            "apple_pay",
            "--phone-mismatch",
            "--account-age-days",
            "3",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert prov_tbl.exit_code == 0, prov_tbl.stdout
    assert "yellow_path" in prov_tbl.stdout

    prov_json = runner.invoke(
        app,
        [
            "wallet-provision",
            "-c",
            "card-cli-2",
            "-d",
            "dev-cli-2",
            "-w",
            "wal-cli-2",
            "-p",
            "google_pay",
            "--phone-mismatch",
            "--account-age-days",
            "3",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert prov_json.exit_code == 0, prov_json.stdout
    prov_data = json.loads(prov_json.stdout)
    tid = prov_data["token_id"]
    assert tid is not None

    act_tbl = runner.invoke(
        app,
        [
            "wallet-token-action",
            "-k",
            tid,
            "-a",
            "verify_idv",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert act_tbl.exit_code == 0
    assert "active" in act_tbl.stdout

    act_susp = runner.invoke(
        app,
        [
            "wallet-token-action",
            "-k",
            tid,
            "-a",
            "suspend",
            "--reason",
            "manual_hold",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert act_susp.exit_code == 0
    assert json.loads(act_susp.stdout)["status"] == "suspended"

    act_fail = runner.invoke(
        app,
        ["wallet-token-action", "-k", tid, "-a", "fail_idv", "-s", str(store_file), "-f", "json"],
    )
    assert act_fail.exit_code == 0
    assert json.loads(act_fail.stdout)["status"] == "deactivated"

    act_deact = runner.invoke(
        app,
        ["wallet-token-action", "-k", tid, "-a", "deactivate", "-s", str(store_file), "-f", "json"],
    )
    assert act_deact.exit_code == 0

    insp_tbl = runner.invoke(
        app,
        ["wallet-inspect", "-k", tid, "-s", str(store_file), "-f", "table"],
    )
    assert insp_tbl.exit_code == 0
    assert "card-cli-2" in insp_tbl.stdout

    insp_json = runner.invoke(
        app,
        ["wallet-inspect", "-k", tid, "-s", str(store_file), "-f", "json"],
    )
    assert insp_json.exit_code == 0
    assert json.loads(insp_json.stdout)["token_id"] == tid

    sum_tbl = runner.invoke(
        app,
        ["wallet-summary", "-s", str(store_file), "-f", "table"],
    )
    assert sum_tbl.exit_code == 0
    assert "Digital Wallet & Network Token Summary" in sum_tbl.stdout

    sum_json = runner.invoke(
        app,
        ["wallet-summary", "-s", str(store_file), "-f", "json"],
    )
    assert sum_json.exit_code == 0
    assert json.loads(sum_json.stdout)["token_count"] == 2


def test_wallet_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling in wallet-* CLI commands."""
    store_file = tmp_path / "wallet_err.json"
    assert (
        runner.invoke(
            app,
            ["wallet-token-action", "-k", "tok_missing", "-a", "suspend", "-s", str(store_file)],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            ["wallet-token-action", "-k", "tok_missing", "-a", "invalid", "-s", str(store_file)],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            ["wallet-inspect", "-k", "tok_missing", "-s", str(store_file)],
        ).exit_code
        == 2
    )

    bad_store = tmp_path / "bad_wallet.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["wallet-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_wallet.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["wallet-summary", "-s", str(nondict)]).exit_code == 2


def test_automation_bridge_cli_workflows(tmp_path: Path) -> None:
    """Verify automation-cascade, automation-dispatches, and automation-summary CLI."""
    store_file = tmp_path / "automation_store.json"

    cas_tbl = runner.invoke(
        app,
        [
            "automation-cascade",
            "-e",
            "ent-auto-1",
            "--score",
            "0.91",
            "-r",
            "critical",
            "-p",
            "ato_to_mule_exfiltration",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert cas_tbl.exit_code == 0, cas_tbl.stdout
    assert "full_containment_cascade" in cas_tbl.stdout

    cas_json = runner.invoke(
        app,
        [
            "automation-cascade",
            "-e",
            "ent-auto-2",
            "--score",
            "0.80",
            "-r",
            "high",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert cas_json.exit_code == 0, cas_json.stdout
    assert json.loads(cas_json.stdout)["status"] == "executed"

    disp_tbl = runner.invoke(
        app,
        ["automation-dispatches", "-s", str(store_file), "-f", "table"],
    )
    assert disp_tbl.exit_code == 0
    assert "Automation Dispatches (2):" in disp_tbl.stdout

    disp_json = runner.invoke(
        app,
        ["automation-dispatches", "-e", "ent-auto-1", "-s", str(store_file), "-f", "json"],
    )
    assert disp_json.exit_code == 0
    assert len(json.loads(disp_json.stdout)) == 1

    sum_tbl = runner.invoke(
        app,
        ["automation-summary", "-s", str(store_file), "-f", "table"],
    )
    assert sum_tbl.exit_code == 0
    assert "Cross-Engine Automation Bridge Summary" in sum_tbl.stdout

    sum_json = runner.invoke(
        app,
        ["automation-summary", "-s", str(store_file), "-f", "json"],
    )
    assert sum_json.exit_code == 0
    assert json.loads(sum_json.stdout)["dispatch_count"] == 2


def test_automation_bridge_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling in automation-* CLI commands."""
    bad_store = tmp_path / "bad_auto.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["automation-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_auto.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["automation-summary", "-s", str(nondict)]).exit_code == 2


def test_app_scam_cli_workflows(tmp_path: Path) -> None:
    """Validate app-scam-evaluate, app-scam-hold-resolve, and app-scam-summary CLI commands."""
    store_file = tmp_path / "app_scam_store.json"

    ev_tbl = runner.invoke(
        app,
        [
            "app-scam-evaluate",
            "--sender",
            "acct-cli-1",
            "--payee",
            "payee-cli-1",
            "--amount",
            "600",
            "--known-payee",
            "--active-call",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert ev_tbl.exit_code == 0, ev_tbl.stdout
    assert "cooling_off_hold" in ev_tbl.stdout
    assert "Hold ID:" in ev_tbl.stdout

    ev_json = runner.invoke(
        app,
        [
            "app-scam-evaluate",
            "--sender",
            "acct-cli-2",
            "--payee",
            "payee-cli-2",
            "--amount",
            "500",
            "--known-payee",
            "--active-call",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert ev_json.exit_code == 0, ev_json.stdout
    ev_data = json.loads(ev_json.stdout)
    hold_id = ev_data["hold_id"]
    assert hold_id is not None

    res_tbl = runner.invoke(
        app,
        [
            "app-scam-hold-resolve",
            "--hold-id",
            hold_id,
            "--outcome",
            "confirmed_scam_cancelled",
            "--note",
            "Customer confirmed impersonation",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.stdout
    assert "confirmed_scam_cancelled" in res_tbl.stdout

    # Evaluate a second hold and resolve in JSON format
    ev2 = runner.invoke(
        app,
        [
            "app-scam-evaluate",
            "--sender",
            "acct-cli-3",
            "--payee",
            "payee-cli-3",
            "--amount",
            "500",
            "--known-payee",
            "--active-call",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    hold_id_2 = json.loads(ev2.stdout)["hold_id"]
    res_json = runner.invoke(
        app,
        [
            "app-scam-hold-resolve",
            "--hold-id",
            hold_id_2,
            "--outcome",
            "released",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.stdout
    assert json.loads(res_json.stdout)["status"] == "released"

    sum_tbl = runner.invoke(
        app,
        ["app-scam-summary", "-s", str(store_file), "-f", "table"],
    )
    assert sum_tbl.exit_code == 0
    assert "APP Scam Defense Summary:" in sum_tbl.stdout

    sum_json = runner.invoke(
        app,
        ["app-scam-summary", "-s", str(store_file), "-f", "json"],
    )
    assert sum_json.exit_code == 0
    assert json.loads(sum_json.stdout)["total_assessments"] == 3


def test_app_scam_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling in app-scam-* CLI commands."""
    store_file = tmp_path / "app_scam_err.json"
    assert (
        runner.invoke(
            app,
            [
                "app-scam-evaluate",
                "--sender",
                "s1",
                "--payee",
                "p1",
                "--amount",
                "0",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            [
                "app-scam-hold-resolve",
                "--hold-id",
                "missing",
                "--outcome",
                "released",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )

    bad_store = tmp_path / "bad_app_scam.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["app-scam-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_app_scam.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["app-scam-summary", "-s", str(nondict)]).exit_code == 2


def test_automation_correlate_app_scam_cli(tmp_path: Path) -> None:
    """Validate automation-correlate-app-scam CLI command and summary counter."""
    store_file = tmp_path / "auto_app_scam.json"

    tbl = runner.invoke(
        app,
        [
            "automation-correlate-app-scam",
            "--sender",
            "victim-cli-1",
            "--payee",
            "mule-cli-1",
            "--amount",
            "5500",
            "--score",
            "0.91",
            "--typology",
            "impersonation_bank",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert tbl.exit_code == 0, tbl.stdout
    assert "correlate_app_scam_mule" in tbl.stdout
    assert "app_scam_to_mule_beneficiary" in tbl.stdout

    js = runner.invoke(
        app,
        [
            "automation-correlate-app-scam",
            "--sender",
            "victim-cli-2",
            "--payee",
            "mule-cli-2",
            "--amount",
            "3200",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert js.exit_code == 0, js.stdout
    data = json.loads(js.stdout)
    assert data["status"] == "executed"
    assert data["soar_execution_id"] is not None

    sum_tbl = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0
    assert "APP Scam Correlations:" in sum_tbl.stdout

    bad_amt = runner.invoke(
        app,
        [
            "automation-correlate-app-scam",
            "--sender",
            "v1",
            "--payee",
            "m1",
            "--amount",
            "0",
            "-s",
            str(store_file),
        ],
    )
    assert bad_amt.exit_code == 2


def test_card_testing_cli_workflows(tmp_path: Path) -> None:
    """Validate card-testing-evaluate, card-testing-throttle-lift, and card-testing-summary."""
    store_file = tmp_path / "card_testing_cli.json"

    for i in range(2):
        res = runner.invoke(
            app,
            [
                "card-testing-evaluate",
                "--card-hash",
                f"c_cli_{i}",
                "--bin",
                "424242",
                "--merchant",
                "m_cli",
                "--ip",
                "203.0.113.30",
                "--amount",
                "0.5",
                "--outcome",
                "declined_cvv",
                "-s",
                str(store_file),
                "-f",
                "table",
            ],
        )
        assert res.exit_code == 0, res.stdout

    # 3rd probe triggers BIN sweep + auto throttle
    ev_json = runner.invoke(
        app,
        [
            "card-testing-evaluate",
            "--card-hash",
            "c_cli_2",
            "--bin",
            "424242",
            "--merchant",
            "m_cli",
            "--ip",
            "203.0.113.30",
            "--amount",
            "0.5",
            "--outcome",
            "declined_cvv",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert ev_json.exit_code == 0, ev_json.stdout
    throttle_id = json.loads(ev_json.stdout)["throttle_id"]
    assert throttle_id is not None

    lift_tbl = runner.invoke(
        app,
        [
            "card-testing-throttle-lift",
            "--throttle-id",
            throttle_id,
            "--note",
            "Resolved",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert lift_tbl.exit_code == 0, lift_tbl.stdout
    assert "lifted" in lift_tbl.stdout

    sum_tbl = runner.invoke(app, ["card-testing-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0
    assert "Card-Testing Defense Summary:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["card-testing-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0
    assert json.loads(sum_json.stdout)["total_assessments"] == 3


def test_card_testing_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling in card-testing-* CLI commands."""
    store_file = tmp_path / "ct_err.json"
    assert (
        runner.invoke(
            app,
            [
                "card-testing-evaluate",
                "--card-hash",
                "c1",
                "--bin",
                "411111",
                "--merchant",
                "m1",
                "--ip",
                "1.2.3.4",
                "--amount",
                "-5",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            [
                "card-testing-throttle-lift",
                "--throttle-id",
                "missing",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    bad_store = tmp_path / "bad_ct.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["card-testing-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_ct.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["card-testing-summary", "-s", str(nondict)]).exit_code == 2


def test_automation_correlate_card_testing_cli(tmp_path: Path) -> None:
    """Validate automation-correlate-card-testing CLI command and summary counter."""
    store_file = tmp_path / "auto_ct.json"

    tbl = runner.invoke(
        app,
        [
            "automation-correlate-card-testing",
            "--merchant",
            "merch-cli-1",
            "--bin",
            "424242",
            "--ip",
            "203.0.113.70",
            "--score",
            "0.92",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert tbl.exit_code == 0, tbl.stdout
    assert "correlate_card_testing_merchant" in tbl.stdout
    assert "card_testing_to_merchant_bust_out" in tbl.stdout

    js = runner.invoke(
        app,
        [
            "automation-correlate-card-testing",
            "--merchant",
            "merch-cli-2",
            "--bin",
            "510510",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert js.exit_code == 0, js.stdout
    data = json.loads(js.stdout)
    assert data["status"] == "executed"
    assert data["soar_execution_id"] is not None
    assert data["metadata"]["merchant_throttle_id"] is not None

    sum_tbl = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0
    assert "Card-Testing Corr.:" in sum_tbl.stdout

    bad_score = runner.invoke(
        app,
        [
            "automation-correlate-card-testing",
            "--merchant",
            "m1",
            "--score",
            "1.5",
            "-s",
            str(store_file),
        ],
    )
    assert bad_score.exit_code == 2


def test_promo_abuse_cli_workflows(tmp_path: Path) -> None:
    """Validate promo-abuse-evaluate, promo-abuse-freeze-resolve, and promo-abuse-summary."""
    store_file = tmp_path / "promo_abuse.json"

    res_tbl = runner.invoke(
        app,
        [
            "promo-abuse-evaluate",
            "--account",
            "acct-pa-1",
            "--event-type",
            "coupon_redemption",
            "--value",
            "15.0",
            "--code",
            "WELCOME15",
            "--device",
            "dev-pa-1",
            "--ip",
            "198.51.100.20",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "Promo Abuse Assessment " in res_tbl.stdout
    assert "Risk Score:" in res_tbl.stdout

    # Trigger wallet freeze in table mode (covers Freeze ID: branch)
    res_tbl_freeze = runner.invoke(
        app,
        [
            "promo-abuse-evaluate",
            "--account",
            "acct-pa-ring-tbl",
            "--event-type",
            "referral_claim",
            "--value",
            "75.0",
            "--referrer",
            "acct-pa-ring-tbl",
            "--device",
            "dev-ring-tbl",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl_freeze.exit_code == 0, res_tbl_freeze.output
    assert "Freeze ID:" in res_tbl_freeze.stdout

    # Trigger wallet freeze in json mode via self-referral
    res_freeze = runner.invoke(
        app,
        [
            "promo-abuse-evaluate",
            "--account",
            "acct-pa-ring",
            "--event-type",
            "referral_claim",
            "--value",
            "75.0",
            "--referrer",
            "acct-pa-ring",
            "--device",
            "dev-ring-1",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_freeze.exit_code == 0, res_freeze.output
    freeze_data = json.loads(res_freeze.stdout)
    assert freeze_data["freeze_id"] is not None
    freeze_id = freeze_data["freeze_id"]

    # Resolve wallet freeze in table mode (with note)
    res_resolve = runner.invoke(
        app,
        [
            "promo-abuse-freeze-resolve",
            "--freeze-id",
            freeze_id,
            "--outcome",
            "confirmed_abuse_forfeited",
            "--note",
            "confirmed self-referral",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_resolve.exit_code == 0, res_resolve.output
    assert "confirmed_abuse_forfeited" in res_resolve.stdout
    assert "Note: confirmed self-referral" in res_resolve.stdout

    # Trigger a third freeze to test JSON resolution output
    res_freeze2 = runner.invoke(
        app,
        [
            "promo-abuse-evaluate",
            "--account",
            "acct-pa-ring-2",
            "--event-type",
            "referral_claim",
            "--value",
            "60.0",
            "--referrer",
            "acct-pa-ring-2",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_freeze2.exit_code == 0, res_freeze2.output
    freeze_id2 = json.loads(res_freeze2.stdout)["freeze_id"]
    assert freeze_id2 is not None

    res_resolve_json = runner.invoke(
        app,
        [
            "promo-abuse-freeze-resolve",
            "--freeze-id",
            freeze_id2,
            "--outcome",
            "released",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_resolve_json.exit_code == 0, res_resolve_json.output
    assert json.loads(res_resolve_json.stdout)["status"] == "released"

    # Summary in table and JSON formats
    sum_tbl = runner.invoke(app, ["promo-abuse-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Promo & Loyalty Abuse Defense Summary:" in sum_tbl.stdout
    assert "Assessments:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["promo-abuse-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    sdata = json.loads(sum_json.stdout)
    assert sdata["total_assessments"] == 4
    assert sdata["total_freezes"] == 3


def test_promo_abuse_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling for promo-abuse-* CLI commands."""
    store_file = tmp_path / "pa_err.json"

    bad_val = runner.invoke(
        app,
        [
            "promo-abuse-evaluate",
            "--account",
            "a1",
            "--event-type",
            "coupon_redemption",
            "--value",
            "0",
            "-s",
            str(store_file),
        ],
    )
    assert bad_val.exit_code == 2

    bad_type = runner.invoke(
        app,
        [
            "promo-abuse-evaluate",
            "--account",
            "a1",
            "--event-type",
            "unknown_type",
            "--value",
            "10",
            "-s",
            str(store_file),
        ],
    )
    assert bad_type.exit_code == 2

    missing_freeze = runner.invoke(
        app,
        [
            "promo-abuse-freeze-resolve",
            "--freeze-id",
            "frz_missing",
            "--outcome",
            "released",
            "-s",
            str(store_file),
        ],
    )
    assert missing_freeze.exit_code == 2

    bad_store = tmp_path / "bad_pa.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["promo-abuse-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_pa.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["promo-abuse-summary", "-s", str(nondict)]).exit_code == 2


def test_automation_correlate_promo_abuse_cli(tmp_path: Path) -> None:
    """Validate automation-correlate-promo-abuse CLI command and summary counter."""
    store_file = tmp_path / "auto_pa.json"

    tbl = runner.invoke(
        app,
        [
            "automation-correlate-promo-abuse",
            "--account",
            "acct-pa-cli-1",
            "--code",
            "WELCOME50",
            "--value",
            "50.0",
            "--score",
            "0.91",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert tbl.exit_code == 0, tbl.output
    assert "correlate_promo_abuse_ring" in tbl.stdout
    assert "promo_abuse_to_first_party_ring" in tbl.stdout

    js = runner.invoke(
        app,
        [
            "automation-correlate-promo-abuse",
            "--account",
            "acct-pa-cli-2",
            "--code",
            "REF75",
            "--value",
            "75.0",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert js.exit_code == 0, js.output
    data = json.loads(js.stdout)
    assert data["status"] == "executed"
    assert data["soar_execution_id"] is not None
    assert data["metadata"]["wallet_freeze_id"] is not None

    sum_tbl = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Promo Abuse Corr.:" in sum_tbl.stdout

    bad_score = runner.invoke(
        app,
        [
            "automation-correlate-promo-abuse",
            "--account",
            "a1",
            "--score",
            "1.5",
            "-s",
            str(store_file),
        ],
    )
    assert bad_score.exit_code == 2

    bad_val = runner.invoke(
        app,
        [
            "automation-correlate-promo-abuse",
            "--account",
            "a1",
            "--value",
            "-5.0",
            "-s",
            str(store_file),
        ],
    )
    assert bad_val.exit_code == 2


def test_bnpl_cli_workflows(tmp_path: Path) -> None:
    """Validate bnpl-evaluate, bnpl-hold-resolve, and bnpl-summary CLI commands."""
    store_file = tmp_path / "bnpl.json"

    res_low = runner.invoke(
        app,
        [
            "bnpl-evaluate",
            "--borrower",
            "bor-cli-1",
            "--merchant",
            "merch-1",
            "--amount",
            "120.0",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_low.exit_code == 0, res_low.output
    assert "BNPL Assessment " in res_low.stdout
    assert "approve" in res_low.stdout

    # Trigger hold in table mode (covers Hold ID: line)
    res_tbl_hold = runner.invoke(
        app,
        [
            "bnpl-evaluate",
            "--borrower",
            "bor-cli-hold-tbl",
            "--merchant",
            "merch-elec",
            "--amount",
            "850.0",
            "--category",
            "electronics",
            "--account-age-hours",
            "4.0",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl_hold.exit_code == 0, res_tbl_hold.output
    assert "Hold ID:" in res_tbl_hold.stdout

    # Trigger hold in JSON mode
    res_hold = runner.invoke(
        app,
        [
            "bnpl-evaluate",
            "--borrower",
            "bor-cli-2",
            "--merchant",
            "merch-lux",
            "--amount",
            "900.0",
            "--category",
            "luxury",
            "--account-age-hours",
            "6.0",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_hold.exit_code == 0, res_hold.output
    hold_id = json.loads(res_hold.stdout)["hold_id"]
    assert hold_id is not None

    # Resolve hold in table mode (with note)
    res_resolve = runner.invoke(
        app,
        [
            "bnpl-hold-resolve",
            "--hold-id",
            hold_id,
            "--outcome",
            "confirmed_fpd_cancelled",
            "--note",
            "confirmed FPD",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_resolve.exit_code == 0, res_resolve.output
    assert "confirmed_fpd_cancelled" in res_resolve.stdout
    assert "Note: confirmed FPD" in res_resolve.stdout

    # Trigger a second hold and resolve in JSON mode
    res_hold2 = runner.invoke(
        app,
        [
            "bnpl-evaluate",
            "--borrower",
            "bor-cli-3",
            "--merchant",
            "merch-lux",
            "--amount",
            "700.0",
            "--prior-fpd",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_hold2.exit_code == 0, res_hold2.output
    hold_id2 = json.loads(res_hold2.stdout)["hold_id"]
    assert hold_id2 is not None

    res_resolve_json = runner.invoke(
        app,
        [
            "bnpl-hold-resolve",
            "--hold-id",
            hold_id2,
            "--outcome",
            "released",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_resolve_json.exit_code == 0, res_resolve_json.output
    assert json.loads(res_resolve_json.stdout)["status"] == "released"

    # Summary in table and JSON formats
    sum_tbl = runner.invoke(app, ["bnpl-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "BNPL & Installment Stacking Defense Summary:" in sum_tbl.stdout
    assert "Assessments:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["bnpl-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    sdata = json.loads(sum_json.stdout)
    assert sdata["total_assessments"] == 4
    assert sdata["total_holds"] == 3


def test_bnpl_cli_error_branches(tmp_path: Path) -> None:
    """Validate error handling for bnpl-* CLI commands."""
    store_file = tmp_path / "bnpl_err.json"

    bad_amt = runner.invoke(
        app,
        [
            "bnpl-evaluate",
            "--borrower",
            "b1",
            "--merchant",
            "m1",
            "--amount",
            "0",
            "-s",
            str(store_file),
        ],
    )
    assert bad_amt.exit_code == 2

    missing_hold = runner.invoke(
        app,
        [
            "bnpl-hold-resolve",
            "--hold-id",
            "bph_missing",
            "--outcome",
            "released",
            "-s",
            str(store_file),
        ],
    )
    assert missing_hold.exit_code == 2

    bad_store = tmp_path / "bad_bnpl.json"
    bad_store.write_text("{invalid", encoding="utf-8")
    assert runner.invoke(app, ["bnpl-summary", "-s", str(bad_store)]).exit_code == 2

    nondict = tmp_path / "nondict_bnpl.json"
    nondict.write_text("[]", encoding="utf-8")
    assert runner.invoke(app, ["bnpl-summary", "-s", str(nondict)]).exit_code == 2


def test_automation_correlate_bnpl_cli_and_summary(tmp_path: Path) -> None:
    """Validate automation-correlate-bnpl (table/json/errors) and automation-summary."""
    store_file = tmp_path / "automation_bnpl.json"

    # Validation errors
    bad_score = runner.invoke(
        app,
        [
            "automation-correlate-bnpl",
            "--borrower",
            "b-err",
            "--score",
            "1.5",
            "-s",
            str(store_file),
        ],
    )
    assert bad_score.exit_code == 2

    bad_principal = runner.invoke(
        app,
        [
            "automation-correlate-bnpl",
            "--borrower",
            "b-err",
            "--principal",
            "-50",
            "-s",
            str(store_file),
        ],
    )
    assert bad_principal.exit_code == 2

    # Table output on cold-start store
    res_tbl = runner.invoke(
        app,
        [
            "automation-correlate-bnpl",
            "--borrower",
            "borrower-cli-1",
            "--merchant",
            "merch-cli-1",
            "--principal",
            "1450.0",
            "--score",
            "0.91",
            "-t",
            "tenant-bnpl-cli",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "correlate_bnpl_fpd_ring" in res_tbl.stdout
    assert "Installment Hold:" in res_tbl.stdout
    assert "bph_" in res_tbl.stdout

    # JSON output on warm-start store
    res_json = runner.invoke(
        app,
        [
            "automation-correlate-bnpl",
            "--borrower",
            "borrower-cli-2",
            "--merchant",
            "merch-cli-2",
            "--principal",
            "980.0",
            "--score",
            "0.88",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["action"] == "correlate_bnpl_fpd_ring"
    assert payload["status"] == "executed"
    assert payload["metadata"]["plan_hold_id"] is not None
    assert "bnpl_stacking_to_synthetic_fpd_ring" in payload["metadata"]["patterns_detected"]

    # Summary reports BNPL Corr. in table and JSON
    sum_tbl = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "BNPL Corr.:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    assert json.loads(sum_json.stdout)["bnpl_correlations_count"] == 2


def test_cli_gift_card_commands(tmp_path: Path) -> None:
    """Validate gift-card-evaluate, gift-card-freeze-resolve, and gift-card-summary CLI flows."""
    store_file = tmp_path / "gc_store.json"

    # 1. Invalid amount -> exit 2
    bad = runner.invoke(
        app,
        [
            "gift-card-evaluate",
            "--account",
            "acct-bad",
            "--card",
            "gc-bad",
            "--merchant",
            "m1",
            "--amount",
            "-10",
            "-s",
            str(store_file),
        ],
    )
    assert bad.exit_code == 2

    # 2. High-risk mismatched recipient -> freeze created (JSON)
    res_json = runner.invoke(
        app,
        [
            "gift-card-evaluate",
            "--account",
            "acct-gc-cli",
            "--card",
            "gc-cli-1",
            "--merchant",
            "m-elec",
            "--amount",
            "450.0",
            "--purchaser-email",
            "alice@good.org",
            "--recipient-email",
            "bob@burner.xyz",
            "--account-age-hours",
            "2.0",
            "-t",
            "tenant-gc-cli",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    assessment = json.loads(res_json.stdout)
    assert assessment["risk_level"] == "high"
    assert assessment["defense_action"] == "freeze_card"
    freeze_id = assessment["freeze_id"]
    assert freeze_id is not None

    # 3. Table output on follow-up evaluate
    res_tbl = runner.invoke(
        app,
        [
            "gift-card-evaluate",
            "--account",
            "acct-gc-ok",
            "--card",
            "gc-cli-2",
            "--merchant",
            "m-elec",
            "--amount",
            "25.0",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "Gift-Card Assessment" in res_tbl.stdout

    # 4. Resolve freeze (table + missing error)
    res_miss = runner.invoke(
        app,
        [
            "gift-card-freeze-resolve",
            "--freeze-id",
            "gcf_missing",
            "--outcome",
            "released",
            "-s",
            str(store_file),
        ],
    )
    assert res_miss.exit_code == 2

    res_fix = runner.invoke(
        app,
        [
            "gift-card-freeze-resolve",
            "--freeze-id",
            freeze_id,
            "--outcome",
            "confirmed_fraud_revoked",
            "--note",
            "Confirmed laundering",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_fix.exit_code == 0, res_fix.output
    assert "confirmed_fraud_revoked" in res_fix.stdout

    # 5. Summary (table + JSON)
    sum_tbl = runner.invoke(app, ["gift-card-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Gift-Card & Stored-Value Defense Summary:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["gift-card-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    summary = json.loads(sum_json.stdout)
    assert summary["total_assessments"] == 2
    assert summary["total_freezes"] == 1
    assert summary["fraud_markers_count"] == 2


def test_automation_correlate_gift_card_cli_and_summary(tmp_path: Path) -> None:
    """Validate automation-correlate-gift-card (table/json/errors) and automation-summary."""
    store_file = tmp_path / "automation_gc.json"

    # Validation errors
    bad_score = runner.invoke(
        app,
        [
            "automation-correlate-gift-card",
            "--account",
            "a-err",
            "--score",
            "1.5",
            "-s",
            str(store_file),
        ],
    )
    assert bad_score.exit_code == 2

    bad_amount = runner.invoke(
        app,
        [
            "automation-correlate-gift-card",
            "--account",
            "a-err",
            "--amount",
            "-50",
            "-s",
            str(store_file),
        ],
    )
    assert bad_amount.exit_code == 2

    # Table output on cold-start store
    res_tbl = runner.invoke(
        app,
        [
            "automation-correlate-gift-card",
            "--account",
            "acct-gc-cli-1",
            "--card",
            "card-gc-cli-1",
            "--merchant",
            "merch-cli-1",
            "--amount",
            "1200.0",
            "--score",
            "0.91",
            "-t",
            "tenant-gc-cli",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "correlate_gift_card_cashout_ring" in res_tbl.stdout
    assert "Card Freeze:" in res_tbl.stdout
    assert "gcf_" in res_tbl.stdout

    # JSON output on warm-start store
    res_json = runner.invoke(
        app,
        [
            "automation-correlate-gift-card",
            "--account",
            "acct-gc-cli-2",
            "--card",
            "card-gc-cli-2",
            "--merchant",
            "merch-cli-2",
            "--amount",
            "950.0",
            "--score",
            "0.89",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["action"] == "correlate_gift_card_cashout_ring"
    assert payload["status"] == "executed"
    assert payload["metadata"]["freeze_id"] is not None
    assert "gift_card_to_mule_cashout_ring" in payload["metadata"]["patterns_detected"]

    # Summary reports Gift Card Corr. in table and JSON
    sum_tbl = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Gift Card Corr.:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    assert json.loads(sum_json.stdout)["gift_card_correlations_count"] == 2


def test_refund_cli_commands_end_to_end(tmp_path: Path) -> None:
    store_file = tmp_path / "refund_store.json"

    # Evaluate high-risk ghost refund in JSON
    eval_res = runner.invoke(
        app,
        [
            "refund-evaluate",
            "--account",
            "acct-rf-cli",
            "--order",
            "ord-rf-cli",
            "--merchant",
            "merch-rf-cli",
            "--amount",
            "300.0",
            "--purchase-amount",
            "300.0",
            "--method",
            "different_card",
            "--orig-card-fp",
            "fp_1",
            "--payout-card-fp",
            "fp_2",
            "--no-receipt",
            "--no-item",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    payload = json.loads(eval_res.stdout)
    assert payload["risk_level"] == "critical"
    assert payload["hold_id"] is not None
    hold_id = payload["hold_id"]

    # Table output for low-risk refund
    low_res = runner.invoke(
        app,
        [
            "refund-evaluate",
            "--account",
            "acct-rf-ok",
            "--order",
            "ord-rf-ok",
            "--merchant",
            "merch-rf-cli",
            "--amount",
            "20.0",
            "--purchase-amount",
            "100.0",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert low_res.exit_code == 0, low_res.output
    assert "Refund Assessment" in low_res.stdout

    # Validation error branch
    bad_eval = runner.invoke(
        app,
        [
            "refund-evaluate",
            "--account",
            "a",
            "--order",
            "o",
            "--merchant",
            "m",
            "--amount",
            "-5.0",
            "-s",
            str(store_file),
        ],
    )
    assert bad_eval.exit_code == 2

    # Resolve hold (error + success table + JSON)
    bad_res = runner.invoke(
        app,
        [
            "refund-hold-resolve",
            "--hold-id",
            "rfh_missing",
            "--outcome",
            "released",
            "-s",
            str(store_file),
        ],
    )
    assert bad_res.exit_code == 2

    ok_res = runner.invoke(
        app,
        [
            "refund-hold-resolve",
            "--hold-id",
            hold_id,
            "--outcome",
            "confirmed_fraud_denied",
            "--note",
            "Confirmed ghost refund",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert "confirmed_fraud_denied" in ok_res.stdout

    # Summary table and JSON
    sum_tbl = runner.invoke(app, ["refund-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Refund & Return Fraud Defense Summary:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["refund-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    data = json.loads(sum_json.stdout)
    assert data["total_assessments"] == 2
    assert data["total_holds"] == 1
    assert data["active_holds"] == 0


def test_automation_correlate_refund_and_summary_cli(tmp_path: Path) -> None:
    store_file = tmp_path / "automation_refund_store.json"

    # Error validation branches
    assert (
        runner.invoke(
            app,
            [
                "automation-correlate-refund",
                "--account",
                "acct-err",
                "--score",
                "1.5",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            [
                "automation-correlate-refund",
                "--account",
                "acct-err",
                "--amount",
                "-10",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )

    # Table output on cold-start store
    res_tbl = runner.invoke(
        app,
        [
            "automation-correlate-refund",
            "--account",
            "acct-rf-cli-1",
            "--order",
            "ord-rf-cli-1",
            "--merchant",
            "merch-cli-1",
            "--amount",
            "320.0",
            "--score",
            "0.91",
            "-t",
            "tenant-rf-cli",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.output
    assert "correlate_refund_abuse_ring" in res_tbl.stdout
    assert "Refund Hold:" in res_tbl.stdout
    assert "rfh_" in res_tbl.stdout

    # JSON output on warm-start store
    res_json = runner.invoke(
        app,
        [
            "automation-correlate-refund",
            "--account",
            "acct-rf-cli-2",
            "--order",
            "ord-rf-cli-2",
            "--merchant",
            "merch-cli-2",
            "--amount",
            "450.0",
            "--score",
            "0.89",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.stdout)
    assert payload["action"] == "correlate_refund_abuse_ring"
    assert payload["status"] == "executed"
    assert payload["metadata"]["hold_id"] is not None
    assert "refund_to_first_party_abuse_ring" in payload["metadata"]["patterns_detected"]

    # Summary reports Refund Corr. in table and JSON
    sum_tbl = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Refund Corr.:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["automation-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    assert json.loads(sum_json.stdout)["refund_correlations_count"] == 2


def test_subscription_cli_commands_end_to_end(tmp_path: Path) -> None:
    store_file = tmp_path / "subscription_store.json"

    eval_res = runner.invoke(
        app,
        [
            "subscription-evaluate",
            "--account",
            "acct-sub-cli",
            "--subscription",
            "sub-cli",
            "--merchant",
            "merch-sub-cli",
            "--amount",
            "99.0",
            "--virtual-card",
            "--prior-abuse",
            "-s",
            str(store_file),
            "-f",
            "json",
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    payload = json.loads(eval_res.stdout)
    assert payload["risk_level"] == "critical"
    assert payload["freeze_id"] is not None
    freeze_id = payload["freeze_id"]

    low_res = runner.invoke(
        app,
        [
            "subscription-evaluate",
            "--account",
            "acct-sub-ok",
            "--subscription",
            "sub-ok",
            "--merchant",
            "merch-sub-cli",
            "--amount",
            "29.0",
            "--action",
            "paid_signup",
            "--tier",
            "pro",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert low_res.exit_code == 0, low_res.output
    assert "Subscription Assessment" in low_res.stdout

    assert (
        runner.invoke(
            app,
            [
                "subscription-evaluate",
                "--account",
                "a",
                "--subscription",
                "s",
                "--merchant",
                "m",
                "--amount",
                "-1",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )
    assert (
        runner.invoke(
            app,
            [
                "subscription-freeze-resolve",
                "--freeze-id",
                "subf_missing",
                "--outcome",
                "released",
                "-s",
                str(store_file),
            ],
        ).exit_code
        == 2
    )

    ok_res = runner.invoke(
        app,
        [
            "subscription-freeze-resolve",
            "--freeze-id",
            freeze_id,
            "--outcome",
            "confirmed_abuse_revoked",
            "--note",
            "Trial farm confirmed",
            "-s",
            str(store_file),
            "-f",
            "table",
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    assert "confirmed_abuse_revoked" in ok_res.stdout

    sum_tbl = runner.invoke(app, ["subscription-summary", "-s", str(store_file), "-f", "table"])
    assert sum_tbl.exit_code == 0, sum_tbl.output
    assert "Subscription & Free-Trial Abuse Defense Summary:" in sum_tbl.stdout

    sum_json = runner.invoke(app, ["subscription-summary", "-s", str(store_file), "-f", "json"])
    assert sum_json.exit_code == 0, sum_json.output
    data = json.loads(sum_json.stdout)
    assert data["total_assessments"] == 2
    assert data["total_freezes"] == 1
    assert data["active_freezes"] == 0
