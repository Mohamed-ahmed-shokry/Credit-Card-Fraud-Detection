# Credit Card Fraud Detection

[![CI](https://github.com/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection)](https://github.com/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection/releases)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A reproducible, leakage-safe credit-card fraud detection system with a tested
training pipeline, tuned decision threshold, batch CLI, versioned HTTP API, model
metadata, and hardened container deployment.

The project works with the common anonymized credit-card dataset schema
(`Time`, `V1`…`V28`, `Amount`, `Class`) and with any all-numeric feature set whose
binary target contains exactly `0` (legitimate) and `1` (fraud).

## Why this project is different

- **Honest evaluation:** stratified or chronological train, validation, and untouched
  test splits.
- **Imbalance-aware decisions:** class-balanced logistic regression and a threshold
  selected on validation F1 or weighted business cost—not a hard-coded `0.5`.
- **Relevant metrics:** average precision, ROC AUC, precision, recall, F1, balanced
  accuracy, Brier score, and the complete confusion matrix.
- **Probability calibration:** three-fold sigmoid calibration is fitted inside the
  training split before validation threshold selection.
- **Reproducible artifacts:** dataset fingerprint, dependency version, split sizes,
  configuration, metrics, threshold, and feature contract travel with the model.
- **Safe inference boundary:** missing, extra, non-numeric, null, and infinite
  features fail with actionable errors.
- **Two serving modes:** batch CSV scoring through the CLI and bounded online batches
  through FastAPI.
- **Multi-tier decision policies:** automated routing into `ALLOW`, `CHALLENGE` (manual
  review), and `DENY` actions based on dual review and deny thresholds.
- **Output score surveillance:** Population Stability Index (PSI) tracking over prediction
  score distributions with automated alerting webhooks.
- **Edge explanation parity:** quantized int8 linear explanations and streaming batch scoring
  in pure Python with zero external machine-learning dependencies.
- **Real-time geolocation anomaly detection & velocity tracking:** in-process spherical Haversine
  geodesic displacement math ($R = 6371.0\text{ km}$), sliding-window entity trajectory tracking,
  in-process IP geocoding with CIDR matching and proxy/VPN/Tor classification, impossible travel
  detection ($v > 900\text{ km/h}$), and decision rule integration.
- **Quality gates:** formatting, linting, strict type checking, branch coverage of at
  least 97%, package builds, and Python 3.12/3.14 CI.

## Architecture

The detailed module boundaries, artifact contract, serving boundary, and
extension invariants are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

```mermaid
flowchart LR
    A[CSV transactions] --> B[Schema and value validation]
    B --> C[Past or stratified train split]
    B --> D[Next validation window]
    B --> E[Untouched newest test window]
    C --> F[Fit selected calibrated classifier]
    F --> G[Select F1 threshold on validation]
    G --> H[Evaluate once on test]
    H --> I[Model artifact + JSON model card]
    I --> J[Batch CLI and governance reports]
    I --> K[FastAPI /v1/predict and /v1/score]
```

## Quick start

Python 3.12 or newer is required.

```bash
python -m venv .venv
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

On PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Run the complete workflow without downloading private data:

```bash
fraud-detect generate-data --output data/demo.csv --rows 5000
fraud-detect train data/demo.csv --output artifacts/model
fraud-detect inspect artifacts/model
fraud-detect model-card artifacts/model
fraud-detect explain artifacts/model --top 10
fraud-detect drift artifacts/model data/demo.csv
fraud-detect predict artifacts/model data/demo.csv --output predictions.csv
```

Synthetic data exists for demos and smoke tests only. It must not be used to claim
real-world model performance.

## Export an edge runtime

The dependency-light edge runtime supports the uncalibrated logistic-regression
artifact contract. Train that contract explicitly, then export the versioned JSON
artifact:

```bash
fraud-detect train data/demo.csv \
  --output artifacts/model-uncalibrated \
  --calibration-method none
fraud-detect export-edge artifacts/model-uncalibrated \
  --output artifacts/edge-model.json \
  --validation-data data/demo.csv
```

`export-edge` quantizes standardized logistic coefficients to signed int8, persists
the feature order, scaler statistics, threshold, quantization scale, and any pruned
features, and records maximum and mean probability error when validation data is
provided. The default maximum error tolerance is `0.01`; use `--max-error` to set a
stricter or looser bound. `--prune-epsilon` can zero small coefficients, but export
is refused if the resulting validation error exceeds the configured tolerance.

The runtime scorer does not import scikit-learn:

```python
from fraud_detection.edge import load_edge_model

edge_model = load_edge_model("artifacts/edge-model.json")
transaction = {feature: 0.0 for feature in edge_model.feature_names}
probability = edge_model.score_record(transaction)
is_fraud = edge_model.predict_record(transaction)
decision = edge_model.predict_decision_record(transaction, review_threshold=0.2, deny_threshold=0.8)
explanation = edge_model.explain_record(transaction, top_k=3)
```

Batch-score transactions and export explanations without Python dependencies:

```bash
fraud-detect score-edge artifacts/edge-model.json transactions.csv \
  --output edge_predictions.jsonl \
  --explain \
  --top-k 3 \
  --review-threshold 0.2 \
  --deny-threshold 0.8
```

The example abbreviates the feature mapping; every exported feature is required and
extra or non-finite values are rejected. Calibrated logistic, random-forest, and
histogram-gradient-boosting artifacts are rejected because this runtime does not
silently approximate their probability transformations.

## Explain individual predictions

Show per-transaction feature contributions to understand why a specific transaction
was scored as fraud or legitimate:

```bash
fraud-detect predict artifacts/model data/demo.csv --output predictions.csv --explain
```

The output CSV will include `contrib_<feature>` columns showing each feature's
contribution to the fraud score. For logistic regression, contributions are
standardized coefficients multiplied by the scaled feature values. For random
forest, a simplified approximation based on feature importance is used.

Via the API, include `"explain": true` in the request body to receive
`contributions` in each prediction:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [{"Time": 12345.0, "V1": -1.2, ...}],
    "explain": true
  }'
```

For a deterministic natural-language explanation of individual predictions, add
`"explain_llm": true` (CLI: `--explain-llm`). Despite the historical flag name,
this reference implementation does not call an external language-model service;
it renders an auditable template from the model's local contributions:

```bash
fraud-detect predict artifacts/model data/demo.csv \
  --output predictions.csv --explain --explain-llm
```

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [{"Time": 12345.0, "V1": -1.2, ...}],
    "explain": true,
    "explain_llm": true
  }'
```

The CLI output includes an `llm_explanation` column and the API response includes
an `explanation` field. Both cite the top contributing features and their direction.

## Override the decision threshold for audits

For audit and backtest scoring, both the CLI and the API accept an explicit
threshold instead of the model's tuned one. The override is always recorded
next to the tuned value so the two are never confused:

```bash
fraud-detect predict artifacts/model data/demo.csv \
  --output predictions.csv \
  --threshold 0.5
```

The summary reports the applied `threshold`, the tuned `model_threshold`, and
whether `threshold_overridden` is true. Via the API, include `"threshold": 0.5`
in the request body; the response carries the applied `threshold` plus the
unchanged `model_threshold`.

## Multi-tier decision policies

Real-world financial systems rarely rely on binary allow/deny decisions alone. Transactions in an ambiguous risk zone often require secondary authentication or manual analyst review.

The system supports a 3-tier operational decision policy:
- `ALLOW`: probability $< review\_threshold$ (transaction proceeds immediately)
- `CHALLENGE`: $review\_threshold \le \text{probability} < deny\_threshold$ (routed to step-up authentication or manual review)
- `DENY`: probability $\ge deny\_threshold$ (blocked outright)

In the CLI:

```bash
fraud-detect predict artifacts/model data/demo.csv \
  --output predictions.csv \
  --review-threshold 0.15 \
  --deny-threshold 0.85
```

The output CSV will include a `decision` column (`ALLOW`, `CHALLENGE`, or `DENY`), and the summary reports aggregate counts across all tiers.

Via the API, pass `review_threshold` and `deny_threshold` in `/v1/predict` or `/v1/score`:

```bash
curl -X POST http://localhost:8000/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {"Time": 100.0, "V1": 0.5, ...},
    "review_threshold": 0.15,
    "deny_threshold": 0.85
  }'
```

The response includes the assigned `decision` along with `review_threshold` and `deny_threshold`. Decisions are also recorded in structured JSONL audit logs.

## Prediction score drift surveillance

To detect silent model degradation or macroeconomic shifts before labeled chargebacks arrive, the system tracks drift directly on predicted probability distributions using Population Stability Index (PSI):

```bash
fraud-detect score-drift artifacts/model current_predictions.csv \
  --fail-on warning \
  --alert-webhook-url https://hooks.slack.com/services/...
```

The command:
- Compares operational prediction scores against the baseline validation score profile persisted during model training.
- Computes overall Score PSI, mean probability shift, and flagged-rate changes.
- Automatically sends structured alert payloads to configured webhooks when drift is detected.
- Exits with code `1` when `--fail-on` is tripped, enabling automated CI/CD and cron surveillance gates.

## Decision policy tier optimization

Automate the discovery of optimal review and denial boundaries during training instead of guessing manual cutoffs:

```bash
# Cost-minimization objective balancing manual reviews, false denials, and fraud losses
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --tune-tiered \
  --tiered-objective cost_minimization \
  --tiered-manual-review-cost 5.0

# Capacity-constrained objective maximizing catch rate within an analyst review budget
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --tune-tiered \
  --tiered-objective capacity_constrained \
  --tiered-max-review-rate 0.05 \
  --tiered-min-deny-precision 0.85
```

## Counterfactual policy backtesting

Before migrating decision thresholds in production, simulate how historical transactions would migrate across tiers using audit logs:

```bash
fraud-detect backtest-policy audit.jsonl \
  --candidate-review 0.15 \
  --candidate-deny 0.80 \
  --output reports/backtest.json
```

Evaluates $3 \times 3$ action transition matrices (`ALLOW`, `CHALLENGE`, `DENY`), action turnover rates, review workload deltas, and net cost changes.

## Sub-population slice disparity diagnostics

Audit model equity and vulnerability across operational segments (e.g. channel, card brand, merchant category):

```bash
fraud-detect slice-metrics artifacts/model Dataset/eval.csv \
  --slice-column channel \
  --use-tiered \
  --min-recall-disparity 0.80 \
  --max-fpr-disparity 1.50 \
  --fail-on-disparity \
  --alert-webhook-url https://alerts.internal/disparity
```

Flags underperforming slices where fraud catch rate drops below 80% of global recall or false-positive rate exceeds 150% of global FPR, dispatches structured webhook alerts when disparities are detected, and exits with code `1` for automated CI/CD deployment gating.

## Declarative decision rules and priority overrides

Complement machine learning scoring with deterministic, auditable business rules for regulatory mandates, velocity cutoffs, VIP allow-lists, and high-risk blacklists:

```bash
# Validate rules file syntax and preview match rates against evaluation data
fraud-detect test-rules rules.json Dataset/eval.csv --json --output reports/rule_matches.json

# Serve predictions with declarative rules and priority routing
fraud-detect serve artifacts/model \
  --rules rules.json \
  --rule-precedence rules_override_model
```

### Rule syntax

Rule files are stored in clean JSON format:

```json
{
  "rules": [
    {
      "rule_id": "R_VIP_ALLOW",
      "name": "VIP Transaction Allow",
      "priority": 10,
      "action": "ALLOW",
      "conditions": [
        {"field": "Amount", "operator": "<=", "value": 50.0}
      ],
      "reason": "Low-risk transaction VIP fast-path"
    },
    {
      "rule_id": "R_HARD_STOP",
      "name": "High Amount Hard Stop",
      "priority": 20,
      "action": "DENY",
      "conditions": [
        {"field": "Amount", "operator": ">", "value": 5000.0}
      ],
      "reason": "Exceeds maximum allowable transaction ceiling"
    }
  ]
}
```

### Precedence modes

- `rules_override_model` (default): Matching rule action unconditionally overrides the model decision.
- `model_overrides_rules`: If the model triggers a `DENY` decision, the model denial takes precedence; otherwise, the matching rule action is applied.

### Observability and audit logging

- **Prometheus metrics**: Triggered rules increment `fraud_rules_triggered_total{rule_id="...", action="..."}`.
- **Operational probes**: `/health` and `/ready` report `rules_count` and active `rule_precedence`.
- **Structured audit logging**: Every scoring event records `matched_rule` and `rule_action` per prediction and summarizes batch matches in `rule_matches`.

## Transaction velocity profiling and sliding feature windows

Dynamic behavioral velocity metrics capture frequency, amount spikes, and abnormal transaction acceleration across cards, accounts, and entities over time:

```bash
# Offline dataset enrichment with behavioral velocity features
fraud-detect compute-velocity \
  --data Dataset/transactions.csv \
  --output Dataset/transactions_enriched.csv \
  --windows 300,3600,86400 \
  --entity-col card_id

# Serve predictions with live sliding-window velocity profiling
fraud-detect serve artifacts/model \
  --velocity-config configs/velocity.json
```

### Velocity features generated

For each configured time window (e.g. `5m` [300s], `1h` [3600s], `24h` [86400s]):
- **Window aggregations**: `velocity_count_{win}`, `velocity_sum_{win}`, `velocity_min_{win}`, `velocity_max_{win}`, `velocity_mean_{win}`, `velocity_std_{win}`, `velocity_ema_{win}`.
- **Ratios & Deltas**: `velocity_amount_to_mean_{win}` (instantaneous anomaly ratio), `velocity_count_ratio_{short}_{long}` (window acceleration ratio), `velocity_time_delta_prev` (seconds since entity's previous transaction), and `velocity_amount_delta_prev`.

### Strict temporal causality

- **Zero lookahead bias**: When enriching record $i$ at $(t_i, \text{amount}_i)$, window aggregations strictly incorporate prior transactions $j < i$ with $t_j \le t_i$.
- **Amortized $O(1)$ operations**: Stateful `SlidingWindow` buffers use bounded double-ended queues with amortized $O(1)$ insertion and window eviction.
- **Bounded memory & LRU eviction**: Thread-safe `VelocityWindowBuffer` limits max tracked entities (`max_entities`) and events per entity (`max_events_per_entity`), evicting least-recently-used records to maintain fixed memory footprints.

### Observability and endpoints

- **Operational endpoints**: `GET /v1/velocity/stats` returns buffer capacity and entity counts; `GET /v1/velocity/profile/{entity_id}` returns real-time sliding window activity for an entity.
- **Prometheus metrics**: `fraud_velocity_enrichments_total` counts enriched inbound transactions; `fraud_velocity_entities_active` tracks currently active entities.
- **Service health probes**: `/health` and `/ready` report `velocity_enabled` and `velocity_entities_count`.

## Model calibration surveillance and post-hoc recalibration

Probability calibration aligns predicted fraud probabilities with true empirical risk. When models exhibit miscalibration or drift under changing base rates or class imbalance, calibration surveillance detects divergence and post-hoc recalibration restores statistical reliability without requiring costly full model retraining:

```bash
# Evaluate calibration diagnostics and reliability curves (uniform, quantile, or tiered binning)
fraud-detect calibrate-eval artifacts/model Dataset/eval.csv \
  --bins 10 \
  --strategy quantile \
  --output reports/calibration_eval.json

# Assess calibration drift against a reference baseline and fail if degraded
fraud-detect calibrate-eval artifacts/model Dataset/recent.csv \
  --baseline reports/baseline_calibration.json \
  --fail-on-drift

# Fit a post-hoc recalibrator (sigmoid, isotonic, or temperature) and export updated model
fraud-detect recalibrate artifacts/model Dataset/calibration.csv \
  --output artifacts/recalibrated_model \
  --method sigmoid \
  --retune-threshold
```

### Surveillance metrics and reliability diagnostics

- **Expected Calibration Error (ECE)**: Sample-weighted mean gap across probability bins: $\text{ECE} = \sum_{b=1}^B \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$.
- **Maximum Calibration Error (MCE)**: Worst-case probability error across all bins: $\text{MCE} = \max_b |\text{acc}(B_b) - \text{conf}(B_b)|$.
- **Root Mean Squared Calibration Error (RMSCE)**: Penalizes larger probability errors quadratically: $\text{RMSCE} = \sqrt{\sum_{b=1}^B \frac{|B_b|}{N} (\text{acc}(B_b) - \text{conf}(B_b))^2}$.
- **Brier Score Decomposition**: Decomposes total Brier score into $\text{Reliability} - \text{Resolution} + \text{Uncertainty}$.
- **Imbalance-Aware Quantile Binning**: Generates equal-frequency quantile partitions, preventing sparse or collapsed upper bins on highly imbalanced fraud distributions (e.g. 0.17% fraud rate).
- **Calibration Drift Detection**: Compares current reliability curves against reference baselines, tracking ECE shift, Brier shift, and maximum bin divergence with `STABLE`, `WARNING`, and `DEGRADED` operational statuses.

### Post-hoc recalibration algorithms

- **Platt Scaling (`sigmoid`)**: Logistic sigmoid on uncalibrated log-odds with monotonic constraint $A \ge 0$ and Bayesian Laplace smoothing targets ($t_+ = \frac{N_+ + 1}{N_+ + 2}$, $t_- = \frac{1}{N_- + 2}$).
- **Isotonic Regression (`isotonic`)**: Non-parametric piecewise constant isotonic regression with boundary clipping, strictly preserving non-decreasing probability ordering.
- **Temperature Scaling (`temperature`)**: Single-parameter log-odds temperature scaling $\sigma(\text{logit}(p) / T)$ with $T > 0$, strictly preserving AUC-ROC and decision ranking while calibrating confidence.
- **Automated Threshold Retuning**: Updates operational decision thresholds (cost-optimal or F1-optimal) on the recalibrated scale to maintain target recall and false positive rates.

### Operational serving and telemetry

- **Health Probes**: `/health` and `/ready` report `recalibration_enabled: true` and `recalibration_method: "sigmoid" | "isotonic" | "temperature"` when an attached recalibrator is serving.
- **Prometheus Metrics**: Inbound predictions scored with post-hoc recalibration increment `fraud_recalibrated_predictions_total{method="..."}`.
- **Dual Probabilities**: Scored predictions and structured audit events expose both calibrated `fraud_probability` and uncalibrated `raw_probability`.

## Champion/Challenger Multi-Model Routing, Shadow Inference, and Canary Governance

Deploy, evaluate, and safely roll out candidate models using deterministic traffic splitting, non-blocking shadow inference, and automated canary divergence safeguards with zero-latency rollback:

```bash
# Offline evaluation of Champion vs Challenger models on CSV or JSONL audit event logs
fraud-detect route-eval \
  --champion artifacts/champion \
  --challenger artifacts/challenger \
  --data Dataset/eval.csv \
  --max-discrepancy-rate 0.10 \
  --max-divergence 0.20 \
  --output reports/route_eval.json

# Fail with exit code 1 if divergence exceeds thresholds (for CI/CD gating)
fraud-detect route-eval \
  -c artifacts/champion \
  -k artifacts/challenger \
  -d logs/audit_events.jsonl \
  --fail-on-discrepancy

# Run production API with 10% canary traffic routed to Challenger with deterministic entity stickiness
fraud-detect serve artifacts/champion \
  --challenger-model artifacts/challenger \
  --routing-strategy canary \
  --challenger-weight 0.10 \
  --routing-entity-key card_id \
  --canary-max-discrepancy 0.15 \
  --canary-auto-rollback
```

### Routing strategies

- **Champion-Only (`champion_only`)**: 100% of live inference traffic routes to the production Champion model.
- **Challenger-Only (`challenger_only`)**: 100% of live traffic routes to the candidate Challenger model.
- **Random Split (`random_split`)**: Statistical Bernoulli split with configurable `--challenger-weight` ($0.0 \le w \le 1.0$).
- **Deterministic Entity Hash (`canary` / `hash_split`)**: Deterministic SHA-256 hash modulo partitioning over entity identifiers (`card_id`, `user_id`, or `transaction_id`), guaranteeing model stickiness across transactions for the same entity during rolling migrations.
- **Shadow Inference (`shadow`)**: Live traffic is scored by Champion; Challenger asynchronously evaluates transactions in the background without affecting latency, availability, or error codes.

### Canary divergence safeguards and automated rollback

- **Decision Flip Surveillance**: Measures the fraction of transactions where Champion and Challenger disagree on fraud decisions (`is_fraud` or tiered action `ALLOW`/`CHALLENGE`/`DENY`).
- **Probability Divergence Tracking**: Calculates mean absolute difference across predicted fraud probabilities: $\frac{1}{N} \sum |p_{\text{champ}} - p_{\text{chall}}|$.
- **Automatic Rollback**: If discrepancy rate or mean divergence exceeds configured tolerances after `--min-evaluations`, the router automatically trips to `ROLLED_BACK` status, routing 100% of traffic back to the Champion with zero downtime.
- **Operational Endpoints**:
  - `GET /v1/routing/status`: Inspect live canary metrics, divergence stats, evaluated sample counts, and rollback status.
  - `POST /v1/routing/rollback`: Manual operational killswitch forcing immediate zero-latency fallback to Champion.
  - `POST /v1/routing/reset`: Reset discrepancy metrics and restore active canary traffic splitting.
- **Prometheus Metrics**:
  - `fraud_routing_predictions_total{role="champion|challenger",strategy="..."}`: Counter tracking routed inferences.
  - `fraud_shadow_discrepancy_total{discrepancy="match|decision_flip"}`: Discrepancy counter for shadow evaluations.
  - `fraud_canary_status`: Gauge reflecting canary state (0: Champion Only, 1: Active, 2: Warning, 3: Rolled Back).
- **Audit Lineage**: Scored transactions and audit event logs expose `model_role` and `routed_model_version`, providing tamper-evident traceability during canary rollouts.

## Feature store & consistency governance

Offline training and online inference often diverge due to temporal leakage (using future data to predict the past) or distribution drift (training-serving skew). `fraud-detect` provides a point-in-time time-travel join engine and feature skew surveillance suite:

```bash
# Execute point-in-time time-travel feature join strictly enforcing t_feature <= t_obs
fraud-detect feature-join data/transactions.csv \
  --store features/store.json \
  --timestamp-col Time \
  --output data/enriched_train.csv

# Surveillance of training-serving feature distribution skew (PSI, KS, Wasserstein)
fraud-detect feature-check \
  --reference data/baseline_train.csv \
  --current logs/serving_inferences.csv \
  --warning-psi 0.10 \
  --drift-psi 0.25 \
  --output reports/feature_skew.json

# Enforce CI/CD safety: exit code 1 if critical feature drift (DRIFTED) occurs
fraud-detect feature-check \
  --reference data/baseline_train.csv \
  --current logs/serving_inferences.csv \
  --fail-on-skew

# Run production API with online feature store enrichment
fraud-detect serve artifacts/model \
  --feature-store features/store.json
```

### Feature store capabilities

- **Temporal As-Of Joins**: `point_in_time_join` performs exact historical time-travel joins where every observation at $t_{\text{obs}}$ only matches feature snapshots with $t_{\text{feature}} \le t_{\text{obs}}$, guaranteeing zero lookahead leakage.
- **TTL Staleness & Fallback**: Snapshots exceeding feature view `ttl_seconds` are marked stale and fall back to schema defaults.
- **Statistical Skew Surveillance**: `FeatureSkewAnalyzer` evaluates:
  - **Population Stability Index (PSI)**: Quantifies aggregate population distribution shift.
  - **Two-Sample Kolmogorov-Smirnov (KS)**: Measures maximum empirical CDF divergence.
  - **1D Wasserstein Distance**: Calculates optimal transport earth mover's distance for shift severity.
  - **Null Rate Disparity**: Tracks missing value frequency deviations between training and serving.
- **Online Serving Enrichment**: The API dynamically enriches inbound transactions using entity keys (e.g. `card_id`, `user_id`) or `X-Entity-ID` headers.
- **Operational Endpoints**:
  - `GET /v1/features/stats`: Returns store status, entity counts, registered views, and cache hit rates.
  - `GET /v1/features/lookup/{entity_key}/{entity_id}`: Inspects live feature values and staleness for a given entity.
- **Prometheus Telemetry**: `fraud_feature_lookups_total{entity_key="...", status="hit|miss"}` monitors online retrieval performance.

## Real-Time Streaming Decision Graph & Adaptive Execution Pipeline

Orchestrate complex online fraud decisioning with directed acyclic graph (DAG) pipelines, parallel topological wave scheduling, per-stage latency budgets, and fail-soft degradation:

```bash
# Evaluate a transaction dataset through the decision graph pipeline with stage latency telemetry
fraud-detect pipeline-eval \
  --model artifacts/model \
  --input Dataset/eval.csv \
  --rules rules/fraud_rules.json \
  --velocity-config config/velocity.json \
  --output reports/pipeline_eval.json

# Enforce strict SLA in CI/CD: fail if any transaction executes in degraded mode
fraud-detect pipeline-eval \
  --model artifacts/model \
  --input Dataset/eval.csv \
  --fail-on-degraded \
  --json

# Enable node caching and speculative model inference, reporting cache hit ratio
fraud-detect pipeline-eval \
  --model artifacts/model \
  --input Dataset/eval.csv \
  --enable-cache --cache-size 2000 --cache-ttl 120 \
  --speculative \
  --json

# Serve API with real-time decision graph pipeline enabled
fraud-detect serve artifacts/model \
  --rules rules/fraud_rules.json \
  --feature-store features/store.json \
  --velocity-config config/velocity.json
```

Or enable via environment variable:
```bash
export FRAUD_PIPELINE_ENABLED="true"
```

### Decision graph architecture

- **Topological Wave Scheduling**: `DecisionGraph` models dependencies across enrichment, rules, inference, calibration, and action arbitration. Independent stages execute concurrently in parallel waves via `asyncio.gather()`.
- **Per-Stage Latency Budgets & Fail-Soft Degradation**: Non-critical stages (enrichment, recalibration, explainability) operate within strict millisecond timeout budgets. If an optional stage times out or experiences transient errors, it returns pre-configured fallback values and flags `degraded=True`, allowing final action arbitration to complete without client timeouts.
- **Pluggable Stage Processors**:
  - `EnrichmentStageProcessor`: Lookahead-safe feature store snapshots and sliding-window entity velocity features.
  - `RuleStageProcessor`: Deterministic business rules with short-circuit evaluation.
  - `InferenceStageProcessor`: Model risk scoring and SHAP/Tree feature contributions.
  - `CalibrationStageProcessor`: Post-hoc probability recalibration (Platt scaling, isotonic regression, temperature scaling).
  - `ActionAggregatorStageProcessor`: Precedence arbitration and tiered thresholding (`ALLOW`, `REVIEW`, `DENY`).
- **Node Caching**: Opt-in (`enable_pipeline_cache`, `FRAUD_PIPELINE_CACHE_ENABLED`) deterministic in-memory cache for pure stages with per-stage TTL (`FRAUD_PIPELINE_CACHE_TTL_SECONDS`) and LRU bounds (`FRAUD_PIPELINE_CACHE_MAX_SIZE`).
- **Speculative Inference**: Opt-in (`enable_speculative_pipeline`, `FRAUD_PIPELINE_SPECULATIVE_ENABLED`) model inference that runs concurrently with enrichment; the result is adopted only if the model's features are unchanged after enrichment, and discarded and recomputed on feature changes or rule short-circuits.
- **Operational Endpoints**:
  - `GET /v1/pipeline/topology`: Inspect registered graph DAG topology, node dependencies, stage types, and parallel execution wave plans.
  - `POST /v1/pipeline/score`: Execute real-time decision graph for an incoming transaction with full stage-by-stage latency breakdowns and lineage traces.
  - `GET /v1/pipeline/circuits`: Inspect status, state (`CLOSED`, `OPEN`, `HALF_OPEN`), failure counts, short-circuit counts, and breaker policies for all graph stages.
  - `POST /v1/pipeline/circuits/reset`: Reset all stage circuit breakers to `CLOSED` state.
  - `GET /v1/pipeline/cache/stats`: Aggregate and per-node cache hits, misses, hit ratio, evictions, and size (404 when caching is disabled).
  - `POST /v1/pipeline/cache/clear`: Drop all cached stage outputs.
  - `POST /v1/pipeline/replay`: Replay historical scoring audit logs (`JSONL`) through the active decision graph, returning probability discrepancies, 3×3 decision turnover matrices (`ALLOW`, `CHALLENGE`, `DENY`), and stage-by-stage latency distributions.
  - `POST /v1/pipeline/counterfactual`: Evaluate candidate tiered decision thresholds against baseline decisions or thresholds with optional ground-truth cost modeling.
  - `POST /v1/pipeline/chaos`: Simulate deterministic stage faults (latency spikes, exceptions, corruption, timeouts) against a transaction batch with SLA verification.
- **Prometheus Telemetry**:
  - `fraud_pipeline_stage_duration_seconds{stage="...", status="..."}`: Histogram monitoring per-stage execution durations.
  - `fraud_pipeline_executions_total{status="...", degraded="true|false"}`: Counter tracking total and degraded graph executions.
  - `fraud_pipeline_circuit_state{stage="...", state="CLOSED|OPEN|HALF_OPEN"}`: Gauge tracking circuit breaker state per stage.
  - `fraud_pipeline_circuit_short_circuits_total{stage="..."}`: Counter tracking executions short-circuited by tripped circuit breakers.
  - `fraud_pipeline_chaos_injections_total{stage="...", fault_type="..."}`: Counter tracking simulated chaos faults injected per stage.
  - `fraud_pipeline_cache_hits_total{stage="..."}` / `fraud_pipeline_cache_misses_total{stage="..."}`: Per-stage cache outcomes.
  - `fraud_pipeline_speculative_executions_total` / `fraud_pipeline_speculative_hits_total`: Speculative launches and adopted results.
  - `fraud_pipeline_replay_evaluations_total{status="..."}` / `fraud_pipeline_replay_discrepancies_total`: Pipeline replay evaluations and detected score discrepancies.
- **Offline CLI Replay, Chaos & Counterfactual Analysis**:
  - `fraud-detect pipeline-eval <input.csv> --model <artifact> [--enable-circuit-breakers] [--circuit-failure-threshold 5] [--circuit-recovery-timeout-seconds 30.0] [--fail-on-degraded] [--json]`
  - `fraud-detect pipeline-chaos <input.csv> --model <artifact> [--fault-stage rules] [--fault-type latency_spike|transient_exception|payload_corruption|timeout] [--fault-rate 0.5] [--latency-spike-ms 50.0] [--sla-budget-ms 100.0] [--output reports/chaos.json] [--json]`
  - `fraud-detect pipeline-replay <audit_log.jsonl> --model <artifact> [--rules <rules.json>] [--tolerance 1e-4] [--fail-on-divergence] [--json]`
  - `fraud-detect pipeline-counterfactual <audit_log.jsonl> --candidate-review 0.3 --candidate-deny 0.75 [--baseline-review 0.5 --baseline-deny 0.8] [--json]`

## Delayed Ground-Truth Ingestion, Label Maturation & Retraining Surveillance

Production fraud detection suffers from chargeback and dispute lag (often 30–90+ days). Prematurely computing realized metrics on immature transaction cohorts introduces severe survivor bias (unreported frauds look like false positives or unconfirmed negatives). `fraud-detect` provides empirical label delay maturation modeling, cohort maturity gating, realized performance and financial cost tracking, and automated retraining triggers:

```bash
# Ingest delayed ground-truth labels (chargebacks, reviews, clearing logs) into a thread-safe store
fraud-detect ingest-labels \
  --labels-file data/chargebacks.jsonl \
  --store-path data/labels_store.jsonl

# Ingest an individual label directly from the CLI
fraud-detect ingest-labels \
  --transaction-id tx_1001 \
  --ground-truth-label 1 \
  --label-type chargeback \
  --source issuer_network \
  --timestamp 1718000000.0 \
  --store-path data/labels_store.jsonl

# Run feedback surveillance against historical scoring audit logs with empirical maturity gating
fraud-detect feedback-surveillance \
  --labels-file data/labels_store.jsonl \
  --audit-log logs/scoring_audit.jsonl \
  --maturation-days 90 \
  --min-cohort-maturity 0.90 \
  --output reports/feedback_surveillance.json

# Gate CI/CD or automated orchestration: exits with code 3 if retraining triggers fire
fraud-detect feedback-surveillance \
  --labels-file data/labels_store.jsonl \
  --audit-log logs/scoring_audit.jsonl \
  --fail-on-retrain
```

### Delayed feedback architecture & capabilities

- **Multi-Source Label Ingestion**: `DelayedLabelRecord` and thread-safe `LabelIngestionStore` support chargebacks, merchant disputes, manual analyst reviews, and confirmed non-fraud clears with monotonic timestamp validation.
- **As-Of Audit Log Matching**: `match_feedback_with_audit_log` joins delayed labels with immutable JSONL scoring audit records via transaction ID, extracting decision, score probability, transaction amount, and inference timestamp to create `MatchedFeedbackRecord`.
- **Empirical Label Maturation Curve**: `LabelMaturationCurve` fits empirical CDFs of reporting delay ($\Delta t = t_{\text{feedback}} - t_{\text{inference}}$), computing delay quantiles ($p_{50}, p_{75}, p_{90}, p_{95}, p_{99}$, max delay) and filtering immature transaction cohorts to eliminate survivor bias.
- **Realized Metrics & Business Cost Surveillance**:
  - `compute_realized_metrics` calculates precision, recall, specificity, F1, PR-AUC, ROC-AUC, and Brier score strictly on mature cohorts.
  - Financial cost accounting models net financial loss ($C_{\text{FN}} \cdot \text{amount} + C_{\text{FP}} \cdot \text{amount} + C_{\text{review}} \cdot N_{\text{review}}$), fraud loss avoided, false positive friction cost, and net surveillance ROI.
- **Automated Retraining Triggers**: `RetrainingTriggerPolicy` and `FeedbackSurveillanceAnalyzer` evaluate composite trigger criteria (requiring configurable minimum mature transactions and fraud incidents) across recall degradation, PR-AUC drops, net financial loss surges, and sustained feature drift. Emits exit code 3 (`EXIT_CODE_RETRAIN_TRIGGERED = 3`) for downstream orchestration.
- **Operational API Endpoints**:
  - `POST /v1/feedback/labels`: Ingest single or batch delayed labels.
  - `GET /v1/feedback/maturation`: Retrieve fitted maturation curve percentiles and delay CDF points.
  - `POST /v1/feedback/surveillance`: Evaluate realized metrics, financial costs, and retraining trigger conditions against audit log scoring data.
- **Prometheus Telemetry**:
  - `fraud_feedback_labels_ingested_total{label_type="...", source="..."}`: Ingested ground-truth labels.
  - `fraud_feedback_matched_total` / `fraud_feedback_unmatched_total`: As-of audit log matching outcomes.
  - `fraud_feedback_retraining_triggers_total{trigger_type="..."}`: Retraining triggers tripped by type.
  - `fraud_feedback_realized_recall`, `fraud_feedback_realized_pr_auc`, `fraud_feedback_realized_net_financial_loss`: Realized surveillance gauges.

## Automated Closed-Loop Retraining, Candidate Verification & Safe Promotion

Phase 37 introduces end-to-end automated closed-loop model retraining, multi-metric challenger safety verification gating, cryptographic attestation, zero-downtime hot-reloading, and safe canary traffic promotion.

```bash
# Execute end-to-end closed-loop retraining and safety verification
fraud-detect auto-retrain \
  --audit-log-path logs/scoring_audit.jsonl \
  --labels-path data/labels_store.jsonl \
  --champion-model-path artifacts/model \
  --output-dir artifacts/candidate \
  --estimator logistic_regression \
  --promote canary \
  --canary-percentage 10.0 \
  --json

# Sign certified candidate artifact with Ed25519 private key
fraud-detect auto-retrain \
  --audit-log-path logs/scoring_audit.jsonl \
  --labels-path data/labels_store.jsonl \
  --champion-model-path artifacts/model \
  --output-dir artifacts/candidate \
  --signing-key-path keys/ed25519_private.pem \
  --promote full

# Trigger hot-reload / canary promotion directly on a running production API service
fraud-detect auto-retrain \
  --audit-log-path logs/scoring_audit.jsonl \
  --labels-path data/labels_store.jsonl \
  --champion-model-path artifacts/model \
  --output-dir artifacts/candidate \
  --promote canary \
  --canary-percentage 20.0 \
  --api-url http://localhost:8000
```

### Closed-Loop Retraining Architecture & Capabilities

- **Dataset Materialization**: `RetrainingDatasetBuilder` joins mature feedback labels with production scoring audit logs, enforcing temporal holdout purge gaps, minimum sample and fraud count thresholds, and multi-class target assertions.
- **Automated Challenger Training**: `ChallengerTrainer` supports Logistic Regression, Random Forest, and LightGBM with hyperparameter mapping, stratified/temporal CV splitting, decision threshold optimization, and training duration capture.
- **Multi-Faceted Challenger Verification**: `ChallengerSafetyVerifier` evaluates candidate models against production champions on identical holdout data across five safety gates:
  - Minimum PR-AUC delta ($\ge -0.02$)
  - Recall non-regression ($\ge -0.03$)
  - Expected Calibration Error increase ($\Delta \text{ECE} \le 0.03$)
  - Net expected financial fraud cost change ($\le 5\%$)
  - Sub-population slice disparity ($\le 0.25$)
- **Cryptographic Attestation & Lineage Signing**: `export_certified_candidate` bundles model weights, metadata, verification reports, and SHA-256 manifests into an `attestation.json` signed with Ed25519; `verify_certified_candidate` validates file integrity and signatures.
- **Zero-Downtime Hot-Reload & Safe Canary Promotion**:
  - `POST /v1/models/reload`: Atomically swaps model in memory with optional cryptographic attestation verification.
  - `POST /v1/models/promote`: Deploys candidate as canary with configurable traffic percentage (`0.0% - 100.0%`) or promotes to full primary champion.
  - `POST /v1/retraining/trigger`: Programmatically triggers automated retraining, safety verification, and canary promotion from the API.
- **CLI Workflow & Deterministic Exit Codes**: `fraud-detect auto-retrain` emits:
  - `0`: Retraining and verification passed; candidate exported / promoted.
  - `1`: Runtime failure (dataset materialization, training exception, promotion network error).
  - `2`: Configuration or argument error (missing file, invalid percentage).
  - `3`: Candidate rejected by safety verification gating (differentiates safety rejections from operational pipeline crashes in CI/CD, Airflow, or Kubeflow).
- **Prometheus Telemetry & Structured Audit Events**:
  - `fraud_retraining_runs_total{status="...", trigger_reason="..."}`
  - `fraud_challenger_verification_status{status="..."}`
  - `fraud_model_promotions_total{promotion_type="...", status="..."}`
  - `challenger_retrained` and `model_promoted` structured audit events.

## Real-Time Entity Link Analysis, Fraud Ring Detection & Graph Feature Aggregation

Uncover organized fraud syndicates, botnet card-testing attacks, and collusion rings in real time using a streaming bipartite entity-transaction link graph engine:

```bash
# Detect organized fraud rings and card-testing syndicates from transaction data
fraud-detect graph-rings \
  --input-file data/transactions.csv \
  --output reports/fraud_rings.json \
  --window-seconds 86400 \
  --min-cards-per-device 3 \
  --min-devices-per-card 2 \
  --card-testing-window-seconds 300 \
  --card-testing-min-cards 4 \
  --fail-on-rings

# Output as raw JSON for automated downstream alert orchestration
fraud-detect graph-rings \
  --input-file data/transactions.json \
  --json

# Stream-enrich transactions with 26+ graph topological features without lookahead bias
fraud-detect graph-enrich \
  --input-file data/raw_transactions.csv \
  --output-file data/enriched_transactions.csv \
  --window-seconds 86400 \
  --diffusion-damping 0.85 \
  --diffusion-iterations 5
```

### Graph link analysis capabilities

- **Streaming Bipartite Topology (`EntityGraph`)**: In-memory bipartite link graph with thread-safe operations (`RLock`), sliding temporal lookback windows, $O(1)$ adjacency lookups, and hard capacity capping. Connects discrete entities (`card_id`, `device_id`, `ip_address`, `merchant_id`, `user_id`, `session_id`, `terminal_id`) to transaction nodes.
- **Lookahead-Safe Feature Extraction (`GraphFeatureExtractor`)**: Computes 26+ link features strictly before candidate transaction ingestion:
  - Degree centrality across sliding time windows (e.g. 1h, 24h)
  - 2-hop entity sharing (distinct cards sharing a device or IP, distinct devices per card)
  - Connected syndicate network size and bipartite density
  - Personalized PageRank risk diffusion scores ($\alpha=0.85, k=5$)
  - Neighborhood average risk and confirmed fraud propagation
- **Automated Fraud Ring Detection (`FraudRingDetector`)**: Discovers attack archetypes:
  - **Dense Bicliques**: High-degree card-device/IP sharing clusters indicating organized fraud syndicates.
  - **Star Card-Testing Botnets**: Rapid bursts of distinct cards tested on single merchant terminals, IPs, or devices within short windows ($\le 300\text{s}$).
  - **Circular Flow Cycles**: Alternating cycles of cards and shared infrastructure.
- **Pipeline & Rule Integration**:
  - `GraphEnrichmentStageProcessor` wires the entity graph into the real-time decision graph DAG.
  - `build_fraud_ring_rule` enforces automatic `CHALLENGE` or `DENY` policies on detected syndicate clusters.
- **Operational Endpoints**:
  - `GET /v1/graph/stats`: Live graph topology metrics (active nodes, edges, entity breakdown, timestamps).
  - `GET /v1/graph/entity/{entity_type}/{entity_id}`: Inspects entity node degree, 2-hop reachability, and recent transactions.
  - `GET /v1/graph/rings`: Discovers and returns active fraud rings and botnet clusters with severity breakdown.
  - `POST /v1/graph/reset`: Resets link graph topology and clears active in-memory state.
- **Prometheus Telemetry & Auditing**:
  - `fraud_graph_nodes_total{entity_type="..."}`: Active entity nodes by type.
  - `fraud_graph_edges_total`: Active bipartite graph edges.
  - `fraud_graph_rings_detected_total{severity="..."}`: Detected fraud rings by severity.
  - `fraud_graph_ring_detection_seconds`: Latency histogram for community ring detection.
  - `fraud_ring_detected` structured audit events with automated Luhn PAN redaction.

## Train on the anonymized dataset

Place the downloaded CSV under the ignored `Dataset/` directory; raw financial data
must never be committed.

```bash
fraud-detect train Dataset/creditcard.csv --output artifacts/model
```

Training refuses to replace a non-empty artifact directory. Pass `--overwrite` only
after confirming the existing model can be replaced.

The default estimator is class-balanced logistic regression: interpretable and
well-calibrated. Opt-in random forest and histogram gradient boosting models are
available for callers who have validated them against the baseline on their own
data; they share the same leakage-safe split, calibration, and
threshold-selection pipeline:

```bash
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --estimator random_forest
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --estimator hist_gradient_boosting \
  --learning-rate 0.05 \
  --max-depth 5
```

Tree hyperparameters are settable on `train`: `--regularization` and
`--max-iterations` for logistic regression, `--n-estimators` and `--max-depth`
for random forest, and `--max-iterations`, `--learning-rate`,
`--l2-regularization`, `--max-bins`, plus `--max-depth` for histogram gradient
boosting.

`explain` reports feature importances instead of standardized coefficients for
tree models: non-negative magnitudes with no `direction`, unlike the signed
coefficients a logistic regression reports. Random forest uses native
importances; histogram gradient boosting uses deterministic training-data
permutation importance (the pinned scikit-learn runtime exposes no native
importance for it). The model card's `feature_effects` entries record which
kind of value they hold in a `method` field.

Gather the evidence for that choice before committing to it. `compare` trains
every estimator (or a specific subset) on the exact same split and reports
validation and test metrics side by side without saving anything:

```bash
fraud-detect compare Dataset/creditcard.csv
fraud-detect compare Dataset/creditcard.csv --estimator logistic_regression
```

To compare hyperparameters within one estimator on that same split, sweep a
single allow-listed parameter (the parameter must apply to the chosen
estimator):

```bash
fraud-detect compare Dataset/creditcard.csv \
  --estimator random_forest \
  --param-name n_estimators \
  --param-values 50,100,200
```

Before trusting one `train` run, measure how sensitive holdout metrics are to
the random split. `stability` repeats training with successive seeds and
reports mean and standard deviation per test metric, without saving anything:

```bash
fraud-detect stability Dataset/creditcard.csv \
  --estimator logistic_regression \
  --repeats 5
```

Wide spreads mean the headline metrics depend on split luck; narrow spreads
mean the comparison is trustworthy. Repeats are stratified-only, since
chronological windows are deterministic.

The default split is reproducible and stratified. When the data includes transaction
order, evaluate chronologically to train on the past and test on the newest window:

```bash
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --split-strategy temporal \
  --time-column Time \
  --temporal-gap 86400
```

Chronological training records each split's minimum and maximum time in the model
card. To account for chargeback maturation and label delay in fraud operations,
pass `--temporal-gap <seconds>`. The split enforces an untouched buffer window
between train, validation, and test splits so recent unconfirmed transactions do
not leak into earlier training windows. Every window must contain legitimate and
fraudulent examples; otherwise training stops with an actionable error rather
than publishing invalid metrics.

To minimize an explicit business-cost policy on validation data:

```bash
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --threshold-strategy cost \
  --false-positive-cost 1 \
  --false-negative-cost 25
```

The costs are relative weights, not currency. For example, `25` says a missed fraud
is treated as costly as 25 false alerts. The chosen policy and holdout expected cost
per transaction are persisted in `metadata.json`.

Give the policy a name so retraining runs and reports can reference one shared
business-cost definition instead of repeating raw weights:

```bash
fraud-detect train Dataset/creditcard.csv \
  --output artifacts/model \
  --threshold-strategy cost \
  --cost-policy strict-recall \
  --false-positive-cost 1 \
  --false-negative-cost 25
```

The model card records the policy as `cost_policy` (name plus both weights).
The `thresholds` report echoes the effective policy — the recorded one by
default, or `"custom"` when `--false-positive-cost`/`--false-negative-cost`
override it ad hoc.

Before accepting the tuned operating point, compare candidates side by side on
held-out labeled data (never the threshold-tuning validation split):

```bash
fraud-detect thresholds artifacts/model heldout_transactions.csv \
  --thresholds 0.3,0.5,0.7,0.9 \
  --output reports/thresholds.json
```

The report lists precision, recall, F1, and expected cost per candidate, plus
the same row for the model's tuned threshold, using the model's training cost
policy unless `--false-positive-cost`/`--false-negative-cost` override it.

Scores use three-fold sigmoid calibration by default. Larger representative datasets
can opt into isotonic calibration, while `none` exposes the underlying classifier
scores:

```bash
fraud-detect train Dataset/creditcard.csv \
  --calibration-method isotonic \
  --calibration-folds 5
```

Calibration is learned only from training folds. Brier score is reported on
validation and untouched test data; lower is better. Calibration improves probability
interpretation but cannot correct unrepresentative or shifted data.

Calibration folds use one worker by default to avoid multiplying memory use,
especially on Windows. A resource-controlled training host can opt into all
processors explicitly:

```bash
fraud-detect train Dataset/creditcard.csv --calibration-jobs -1
```

Training writes:

```text
artifacts/model/
├── manifest.json   # SHA-256 integrity hashes for the artifact files
├── metadata.json   # readable model card, metrics, fingerprint, and schema
└── model.joblib    # fitted preprocessing/model pipeline and threshold
```

### Inspect model lineage

Display a compact model identity and its content-addressable lineage:

```bash
fraud-detect model-card artifacts/model
fraud-detect model-card artifacts/model --verbose --no-git-info
```

New artifacts persist a lineage block containing the dataset fingerprint, a
SHA-256 hash of the canonical training configuration, the package version, and a
content hash over those values. CLI-trained artifacts also record the Git commit
and origin URL when Git metadata is available. The existing short
`model_version` remains the first 12 characters of the dataset fingerprint for
backward-compatible API and report identifiers. Older artifacts without lineage
remain loadable.

Model cards record the Python, joblib, NumPy, pandas, scikit-learn, and SciPy
versions used for training. The loader requires the recorded scikit-learn version
to exactly match the serving runtime. Cross-version pickle/joblib loading is
unsupported; retrain the model after dependency upgrades instead of bypassing this
check.

### Validate artifact integrity and lineage

Before a promotion gate or production container consumes an artifact, run
`validate-artifact` to verify manifest SHA-256 digests, runtime version compatibility,
lineage completeness, and report readiness without unpickling untrusted code:

```bash
fraud-detect validate-artifact artifacts/model
fraud-detect validate-artifact artifacts/model --strict
```

The command checks that:
- `manifest.json` correctly signs `model.joblib` and `metadata.json`;
- The artifact was created with the currently installed scikit-learn runtime;
- The lineage block contains complete dataset fingerprint, configuration hash,
  and content hash;
- All metrics, reference profiles, and cost policy parameters required for
  reporting and drift surveillance are present.

Pass `--strict` in deployment CI/CD pipelines to fail if Git commit provenance is missing.

To export a machine-readable, tamper-evident attestation manifest for deployment admission gates:

```bash
fraud-detect generate-signing-key \
  --private-key secrets/release-signing-private.pem \
  --public-key config/release-signing-public.pem
fraud-detect validate-artifact artifacts/model \
  --strict \
  --attestation-output reports/attestation.json \
  --signer release-bot-v1 \
  --signing-key secrets/release-signing-private.pem
fraud-detect verify-attestation reports/attestation.json \
  config/release-signing-public.pem
```

The resulting manifest contains the validation checks, runtime environment, a canonical
SHA-256 digest, and an Ed25519 signature over the digest-bearing payload. The verification
command requires the independently distributed public key and exits `1` for a failed
digest, failed validation status, missing signature, modified payload, or wrong key.
Use `--allow-unsigned` only for legacy attestations during migration; it does not bypass
digest or `PASSED` status checks. The private key is never embedded in the attestation
or printed by the CLI. Keep it in a restricted CI secret store, rotate it through an
operator-controlled process, and pin the public key in deployment configuration.

### Create a trust bundle

Combine one or more public keys into an immutable trust bundle for deployment verification:

```bash
fraud-detect generate-trust-bundle \
  --output config/trust-bundle.json \
  --public-key config/release-signing-public.pem
```

### Rotate verification keys

Keep the old key active while introducing the replacement, then revoke the old key
after all signing jobs and deployments have moved to the new key:

```bash
fraud-detect generate-signing-key \
  --private-key secrets/next-private.pem \
  --public-key config/next-public.pem
fraud-detect rotate-trust-bundle config/trust-bundle.json \
  --output config/trust-bundle-next.json \
  --add-public-key config/next-public.pem \
  --revoke-key-id OLD_KEY_ID
```

The bundle records active and revoked key IDs. Verification selects the signing
key by the attestation's key ID and rejects revoked or unknown keys. A legacy
Phase 18 signature without a key ID remains verifiable with the original single
`--public-key` mode, but is intentionally rejected by rotation-aware bundles.

### Enforce admission at startup

Pass both paths to `serve`, `create_app`, or the container environment to verify
the attestation before the model is loaded:

```bash
fraud-detect serve artifacts/model \
  --attestation reports/attestation.json \
  --trust-bundle config/trust-bundle.json
```

The equivalent environment variables are `FRAUD_ATTESTATION_PATH` and
`FRAUD_TRUST_BUNDLE_PATH`. They must be configured together. A missing, failed,
tampered, revoked, or unknown-key attestation prevents startup; leaving both
unset preserves the existing local-development behavior. Compose includes the
corresponding read-only mount example.

Keep superseded artifact directories (for example `artifacts/model-2026-09-01/`)
until the replacement has proven itself: reproducible `compare`, `stability`,
and `drift` runs are only possible while the old model card, reference profile,
and metrics still exist. A practical policy is to retain the currently serving
artifact plus the two most recent predecessors, with their reports, and archive
anything older alongside the dataset fingerprint it was trained on. Never delete
the serving artifact before its replacement passes the container `/health` smoke
test.

Use a different target name when needed:

```bash
fraud-detect train transactions.csv --target is_fraud --output artifacts/model
```

Every feature column must be numeric and finite. The target must contain both `0`
and `1`, with enough examples of each class for all three stratified splits.

## Explain global feature effects

Show the strongest global feature effects:

```bash
fraud-detect explain artifacts/model --top 10
```

The report ranks features by absolute magnitude. For the default logistic
regression, that is a standardized coefficient, and each entry labels whether
increasing the feature is associated with higher or lower fraud risk. For tree
models, it is a non-negative importance with no direction: native importances
for random forest, and training-data permutation importance for histogram
gradient boosting. Each entry's `method` field says which kind of value it
holds. For calibrated models, values are averaged across the fitted
calibration folds.

These are global associations, not causal claims or explanations of an individual
transaction. In the common anonymized dataset, `V1`…`V28` are transformed components,
so their operational interpretation is intentionally limited.

## Serve predictions

Run the service directly:

```bash
fraud-detect serve artifacts/model --host 0.0.0.0 --port 8000
```

Interactive OpenAPI documentation is available at `http://localhost:8000/docs`,
operational health at `GET /health` (returns `503` if model is unready or absent, matching `/ready`),
liveness at `GET /live`, readiness at `GET /ready`, and Prometheus metrics at `GET /metrics`.
Probes and metrics stay reachable without an API key when the optional middleware is enabled.

Score one or more transactions (all trained features are required):

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {
        "Time": 12345.0,
        "V1": -1.2,
        "V2": 0.4,
        "V3": 0.1,
        "V4": 0.2,
        "V5": 0.3,
        "V6": 0.0,
        "V7": -0.2,
        "V8": 0.1,
        "V9": 0.0,
        "V10": -0.4,
        "V11": 0.1,
        "V12": 0.2,
        "V13": 0.0,
        "V14": -0.1,
        "V15": 0.3,
        "V16": 0.0,
        "V17": -0.2,
        "V18": 0.1,
        "V19": 0.0,
        "V20": 0.2,
        "V21": 0.1,
        "V22": 0.0,
        "V23": -0.1,
        "V24": 0.1,
        "V25": 0.2,
        "V26": 0.0,
        "V27": -0.1,
        "V28": 0.0,
        "Amount": 49.99
      }
    ]
  }'
```

Example response:

```json
{
  "model_version": "71dcb1da2d78",
  "threshold": 0.73,
  "model_threshold": 0.73,
  "predictions": [
    {
      "fraud_probability": 0.18,
      "is_fraud": false
    }
  ]
}
```

`threshold` is the operating point actually applied; `model_threshold` is the
tuned value from training. They differ only when the request overrides the
threshold explicitly (see audit scoring above).

To receive per-transaction feature contributions, include `"explain": true`:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [{"Time": 12345.0, "V1": -1.2, ...}],
    "explain": true
  }'
```

Response with explanations:

```json
{
  "model_version": "71dcb1da2d78",
  "threshold": 0.73,
  "model_threshold": 0.73,
  "predictions": [
    {
      "fraud_probability": 0.18,
      "is_fraud": false,
      "contributions": {
        "Time": 0.001,
        "V1": -0.045,
        "V2": 0.012,
        "Amount": 0.003
      }
    }
  ]
}
```

The service accepts at most 1,000 transactions and 2 MiB of request body data per
request. Both declared and streamed/chunked oversized bodies receive `413` before
schema validation.
Feature values must be finite JSON numbers; numeric strings and booleans are not
coerced. Validation errors describe the failing location and rule without echoing
the submitted transaction value.

Every HTTP response (including unhandled `500` server errors and rejection responses) includes:

- `X-Request-ID`, which propagates a safe caller-supplied identifier or generates one;
- `X-Process-Time-Ms`, the server-side request duration.
- `traceparent`, a W3C trace context. A valid incoming context is continued with a
  new server span; malformed or absent input starts a new trace.

Completion and failure logs carry the same request ID for correlation. Request IDs
are operational labels only and must not contain cardholder or personal data.

### Optional distributed tracing

Tracing is disabled by default. Configure an OTLP/HTTP collector either on the
`serve` command or with environment variables:

```bash
fraud-detect serve artifacts/model \
  --otlp-endpoint http://otel-collector:4318 \
  --otlp-service-name fraud-detection-api \
  --otlp-timeout-seconds 0.5
```

Equivalent environment configuration is `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`,
`OTEL_SERVICE_NAME`, and `FRAUD_OTLP_TIMEOUT_SECONDS`. An endpoint without
`/v1/traces` receives that path automatically. The exporter sends best-effort JSON
OTLP spans asynchronously; collector timeouts and network failures are logged and
cannot fail a scoring request. Span attributes contain the HTTP method/path/status,
request ID, and model version, but never transaction feature values.

Use HTTPS or a private collector network when traces cross a trust boundary. This
reference exporter does not configure collector authentication or durable trace
storage, and it rejects endpoints with embedded credentials; those controls belong
to the deployment gateway or collector.

`GET /metrics` reports Prometheus-format counters and a histogram: total requests
and request duration labeled by method, matched route template (collapsing undeclared
paths into `'unmatched'`), and status code; total scored transactions labeled by decision;
and `fraud_scoring_rejected_total` counting requests rejected by rate limiting or
scoring concurrency caps labeled by reason. Restrict it to a trusted scrape network like
any other operational endpoint; it carries counts and labels only, never transaction
values.

### Optional API key authentication

Enable API key validation by configuring the `api_keys` parameter when creating the
FastAPI app, passing `--api-key` to `fraud-detect serve`, or setting the
comma-separated `FRAUD_API_KEYS` environment variable. This is a reference
implementation for defense in depth—not a substitute for a proper authentication
layer at the gateway level. Operational endpoints (`/health`, `/live`, `/ready`,
and `/metrics`) stay unauthenticated so probes and scrapes keep working.

```python
from fraud_detection.api import create_app
from fraud_detection.model import load_model

model = load_model("artifacts/model")
app = create_app(model=model, api_keys=["your-secret-key-1", "your-secret-key-2"])
```

```bash
fraud-detect serve artifacts/model --api-key your-secret-key-1 --api-key your-secret-key-2
# or
FRAUD_API_KEYS=your-secret-key-1,your-secret-key-2 fraud-detect serve artifacts/model
```

Clients must include the `X-API-Key` header:

```bash
curl -X POST http://localhost:8000/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-key-1" \
  -d '{"transactions": [...]}'
```

Invalid or missing keys return `401 Unauthorized`.

### Optional rate limiting

Enable per-client-IP rate limiting with the `rate_limit_requests` and
`rate_limit_window_seconds` parameters, the matching `fraud-detect serve`
options, or the `FRAUD_RATE_LIMIT_REQUESTS` and
`FRAUD_RATE_LIMIT_WINDOW_SECONDS` environment variables. This is a reference
implementation using an in-memory fixed-window algorithm—not a substitute for a
proper rate limiter at the gateway level. Rate limiting meters both authenticated
and unauthenticated traffic (including brute-force attempts) and bounds tracked
client keys to avoid unbounded memory growth. Operational endpoints are never rate
limited.

```python
app = create_app(
    model=model,
    rate_limit_requests=100,
    rate_limit_window_seconds=60.0,  # 100 requests per minute per IP
)
```

```bash
fraud-detect serve artifacts/model \
  --rate-limit-requests 100 \
  --rate-limit-window-seconds 60
```

Excess requests return `429 Too Many Requests` with `Retry-After`,
`X-RateLimit-Limit`, and `X-RateLimit-Remaining` headers. Allowed responses
carry `X-RateLimit-Limit` and `X-RateLimit-Remaining` so clients can back off
before hitting the cap.

### Optional scoring concurrency cap

Scoring runs on a worker threadpool, so probes and other requests stay
responsive while a batch is in flight. To shed overload instead of queueing
unboundedly, set `max_concurrent_scoring` on `create_app`, pass
`--max-concurrent-scoring` to `fraud-detect serve`, or set
`FRAUD_MAX_CONCURRENT_SCORING`. The cap is disabled by default and, like rate
limiting, is defense in depth rather than a replacement for gateway
concurrency limits.

```bash
fraud-detect serve artifacts/model --max-concurrent-scoring 8
```

When the cap is reached, `/v1/predict` and `/v1/score` return
`503 Service Unavailable` with `Retry-After` while `/health`, `/live`,
`/ready`, and `/metrics` continue to answer.

### Serving guardrails and degraded-state fallback

Configure resilient fallback policies when runtime exceptions occur or during degraded upstream conditions:

- `fallback_mode`: `"constant"` (returns fixed calibrated score, default 0.5), `"rule"` (heuristic based on transaction amount threshold), or `"raise"` (fails with 500 error). Note that `degraded_mode=True` requires a non-raise fallback policy (`"constant"` or `"rule"`).
- Environment variables: `FRAUD_FALLBACK_MODE`, `FRAUD_FALLBACK_SCORE`, `FRAUD_FALLBACK_AMOUNT_THRESHOLD`, `FRAUD_DEGRADED_MODE`, `FRAUD_CIRCUIT_BREAKER_FAILURES`, `FRAUD_CIRCUIT_BREAKER_RESET_TIMEOUT`, `FRAUD_CIRCUIT_BREAKER_RECOVERY_TIMEOUT`.
- Chaos testing header: Pass `X-Simulate-Degraded: true` on `/v1/predict` or `/v1/score` requests to simulate degraded-state fallback scoring. This header is honored only when `FRAUD_ENABLE_CHAOS_HEADER=true` (or `enable_chaos_header=True`) is explicitly configured (disabled by default).
- Observability: Fallback activations are tracked via Prometheus metric `fraud_fallback_predictions_total` with `mode` and `reason` labels, and circuit breaker transitions update `fraud_circuit_breaker_state`.

### Structured audit event export

Export structured, thread-safe JSONL audit events for scoring decisions and promotion
evidence without sending raw cardholder data or sensitive credentials into audit storage:

- In FastAPI, configure `FRAUD_AUDIT_LOG_PATH=/path/to/audit.jsonl` or pass `audit_sink=JsonlAuditSink(...)` to `create_app`.
- In the CLI, pass `--audit-log audit.jsonl` to `fraud-detect predict` or `fraud-detect promote`.

**Redaction guarantees:**
Audit payloads automatically mask any field matching sensitive key patterns (`card`,
`pan`, `token`, `secret`, `password`, `key`, `cvv`, etc.) and sanitize any string
containing a Luhn-validated 13–19 digit payment card number into `[REDACTED_PAN]`.

### Replay audit logs and backtest divergence

Stream historical JSONL scoring audit logs through a model to backtest candidate thresholds or compare model versions:

```bash
fraud-detect replay-audit logs/audit.jsonl artifacts/model \
  --tolerance 0.05 \
  --output reports/replay.json \
  --fail-on-divergence
```

The replay engine streams events line by line without holding full logs in memory, recalculates probability predictions, flags decision flips, and records maximum absolute probability discrepancies.

### Explanation provider interface

The system provides an explicit provider boundary (`ExplanationProvider`) for
natural-language risk explanations:

- **Offline deterministic template (default):** `TemplateExplanationProvider` renders
  reproducible, auditable factor rationales without external dependencies or network overhead.
- **External LLM provider boundary:** `ExternalExplanationProvider` allows delegating
  explanations to language model endpoints while protecting operations with:
  - Strict timeouts (`timeout_seconds`);
  - Input redaction scrubbed of card numbers and tokens;
  - Cost controls (`CostController` with requests-per-minute and token budgets);
  - Deterministic fallback to the template provider if an error or timeout occurs.

Configure a custom provider in `create_app(explanation_provider=...)` or pass it to
`FraudModel.explain_local_natural_language()`.

## Monitor feature drift

Compare recent transactions with the training distribution:

```bash
fraud-detect drift artifacts/model recent_transactions.csv \
  --output reports/drift.json
```

Existing report files are protected by default; pass `--overwrite` only after
confirming the report can be replaced. Generated datasets, prediction CSVs, and
drift reports use same-directory atomic replacement so a failed write does not
truncate the previous output.

The report ranks every feature by Population Stability Index (PSI):

- `stable`: PSI below `0.10`
- `warning`: PSI from `0.10` to below `0.25`
- `drifted`: PSI `0.25` or higher

These cutoffs are persisted in each model card (`drift_thresholds`) so reports
share one source of truth; artifacts trained before they were persisted fall
back to the same reference defaults.

PSI is a diagnostic signal, not proof that model quality changed. Investigate alerts
alongside label-based performance, calibration, traffic changes, and business context.
Malformed reference profiles are rejected before PSI calculation, including invalid
bin ordering, proportions, feature names, and non-finite statistics.

For scheduled surveillance, `--fail-on warning` (or `drifted`) exits 1 once the
overall status reaches that level, so cron jobs can alert without parsing JSON:

```bash
fraud-detect drift artifacts/model recent_transactions.csv --fail-on drifted
```

The JSON report is still printed to stdout before the non-zero exit.

For real-time alerting, integrate with Slack or PagerDuty:

```bash
fraud-detect drift artifacts/model recent_transactions.csv \
  --fail-on drifted \
  --webhook-slack https://hooks.slack.com/services/... \
  --webhook-pagerduty <pagerduty-integration-key>
```

The `--fail-on` flag still controls the exit code, while webhooks deliver
real-time notifications to your incident management system.

## Check probability calibration

Judge whether predicted probabilities mean what they say on held-out labeled
data (never the threshold-tuning validation split):

```bash
fraud-detect calibration artifacts/model heldout_transactions.csv \
  --output reports/calibration.json
```

The report bins predictions into equal-width reliability bins and reports the
expected and maximum calibration errors plus a Brier-score decomposition
(reliability, resolution, uncertainty). Lower Brier score, calibration errors,
and reliability are better; higher resolution is better. A well-calibrated
model still needs representative, unshifted data — see drift monitoring above.

## Benchmark batch scoring

Time offline batch scoring on this host for capacity planning:

```bash
fraud-detect benchmark artifacts/model data/demo.csv \
  --batch-sizes 1,10,100,1000 \
  --output reports/benchmark.json
```

The report gives median latency and throughput per batch size. It measures this
host only; production throughput also depends on the serving stack,
concurrency, and hardware.

## Evaluate rolling time prefixes

When transactions carry order, check how holdout quality evolves as history
grows. `rolling` trains, tunes, and tests on expanding chronological prefixes
and reports metric spread across origins, without saving anything:

```bash
fraud-detect rolling Dataset/creditcard.csv \
  --estimator logistic_regression \
  --origins 3
```

Later origins strictly extend earlier ones. Degrading recent origins suggest
the fraud pattern is shifting and the model should be retrained on newer data
rather than trusted on age alone.

## Retraining runbook

Retrain when any of these fire:

- `drift` reports `drifted` overall status on recent traffic.
- `calibration` on recent labeled data shows materially worse expected
  calibration error or Brier score than the model card's test metrics.
- Fraud rate, volume, or feature mix moved well outside the training window.
- Runtime dependencies changed (the loader pins the training scikit-learn
  version, so upgrades require retraining anyway).

Promote a challenger in order, keeping every report:

1. `train` the challenger into a new directory (never overwrite serving).
2. `compare` and `stability` (or `rolling` for ordered data) for evidence the
   challenger beats the incumbent off-sample.
3. `calibration` and `thresholds` on held-out labeled data to confirm the
   probabilities and the operating point still hold.
4. `benchmark` if traffic or batch sizes changed.
5. Swap the container's read-only model volume to the challenger and confirm
   `/health` plus `GET /metrics` before sending traffic.

Roll back by re-pointing the volume at the retained artifact from the previous
step (see the retention policy under training) and re-running the `/health`
smoke test. Keep the losing challenger's reports: they document why the
decision was made.

### Automated champion-challenger retraining pipeline

For automated MLOps workflows, `retrain` automates challenger training, off-sample benchmarking against the incumbent champion, and guardrailed promotion:

```bash
fraud-detect retrain artifacts/champion data/fresh_batch.csv \
  --output artifacts/challenger \
  --metric auprc \
  --min-gain 0.005 \
  --report-output reports/retrain_decision.json \
  --promote \
  --fail-on-rejection
```

The retraining pipeline:
1. Re-uses the champion's estimator type, hyperparameters, and cost policy unless overridden;
2. Enforces configured `--temporal-gap` buffer windows across train, validation, and test splits;
3. Evaluates both champion and challenger on the identical untouched holdout test partition;
4. Requires the challenger to meet the `--min-gain` threshold over the champion;
5. When `--promote` is supplied and the challenger wins, atomically updates the champion artifact directory.

Assemble the promotion evidence for a challenger into one reviewable document
with `promote`, which runs calibration, threshold, drift, and benchmark
evidence and packs them with the model card summary:

```bash
fraud-detect promote artifacts/challenger heldout_transactions.csv \
  recent_transactions.csv \
  --output reports/promotion.json
```

The bundle states facts, not a verdict: promoting stays a human decision
against the runbook checklist above.

Render that bundle as a self-contained HTML compliance report. Optional
stability evidence and the artifact integrity manifest can be included:

```bash
fraud-detect compliance reports/promotion.json \
  --stability reports/stability.json \
  --artifact artifacts/challenger \
  --output reports/compliance.html
```

The report is dependency-free, escapes evidence values before rendering, and
states evidence rather than making an automated promotion decision. The HTML
contains model identity, holdout metrics, calibration, threshold tradeoffs,
tiered decision routing policies, slice disparity diagnostics, drift, serving
benchmarks, optional stability, and artifact SHA-256 digests.

## Container deployment

Train the model on the host first, then mount it read-only:

```bash
fraud-detect train Dataset/creditcard.csv --output artifacts/model
docker compose up --build
```

The container runs as an unprivileged user with a read-only root filesystem, no
Linux capabilities, and `no-new-privileges`. The model is supplied through the
read-only `./artifacts/model` volume.

Each GitHub Release also publishes a prebuilt image to the GitHub Container
Registry, signed keylessly with Sigstore/cosign. Pull it instead of building
locally, and verify the signature before deploying:

```bash
cosign verify ghcr.io/mohamed-ahmed-shokry/credit-card-fraud-detection:vX.Y.Z \
  --certificate-identity-regexp 'https://github.com/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection/.github/workflows/publish.yml@.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Mount the trained model read-only the same way regardless of image source.

## Package releases and SBOMs

Every CI run builds the wheel and source distribution, checks their metadata, and
installs the wheel in a clean environment outside the checkout before reporting
the package version. The TestPyPI workflow repeats the build and CycloneDX SBOM
generation on `main`; its `skip-existing` setting makes reruns of the immutable
development version safe without hiding build or metadata failures.

Release builds write `sbom/sbom.cdx.json` and retain it as a workflow artifact
alongside the exact distributions sent to PyPI. Both publishing workflows use
OIDC trusted publishing rather than long-lived upload tokens. A maintainer must
link the repository and workflow to trusted publishers on TestPyPI and PyPI
before either external upload can succeed; see the release checklist in
`CONTRIBUTING.md` and the comments at the top of the workflow files.

## Streaming surveillance and traffic shadowing

### Dual-window drift surveillance

Detect sudden distribution shifts before batch metrics trip by computing short-window PSI (recent traffic) and long-window baseline PSI with velocity and acceleration tracking:

```bash
fraud-detect multi-window-drift artifacts/model data/recent.csv \
  --short-window-rows 200 \
  --fail-on warning \
  --webhook-slack https://hooks.slack.com/services/... \
  --webhook-pagerduty pd_service_key \
  --output reports/multi_window_drift.json
```

### Traffic shadowing and circuit breaker serving

Deploy canary or challenger models alongside champions with zero impact on user-facing latency. Background asynchronous tasks evaluate shadowed transactions and record divergence events to audit logs and Prometheus metrics:

```bash
FRAUD_MODEL_PATH=artifacts/champion \
FRAUD_SHADOW_MODEL_PATH=artifacts/challenger \
FRAUD_CIRCUIT_BREAKER_ENABLED=true \
FRAUD_CIRCUIT_BREAKER_FAILURE_THRESHOLD=5 \
FRAUD_CIRCUIT_BREAKER_LATENCY_BUDGET_MS=25.0 \
uvicorn --factory fraud_detection.api:app_from_environment --host 0.0.0.0 --port 8000
```

When latency budgets or failure thresholds are breached, the circuit breaker trips from `CLOSED` to `OPEN` and executes configured safe fallback policies (`constant` or `rule`) to protect upstream callers.

### Streaming distribution profiler

Accumulate online reference distributions incrementally across streaming CSV batches or JSONL audit logs using Welford's algorithm without holding raw historical transactions in memory:

```bash
fraud-detect stream-profile data/stream.csv \
  --output profiles/streaming_reference.json \
  --checkpoint-output profiles/checkpoint.json \
  --batch-size 500
```

### Surveillance simulation & chaos testing

Inject controlled synthetic shifts (mean offsets, variance scaling, anomaly spikes) to validate surveillance webhooks and circuit breakers in staging environments:

```bash
fraud-detect simulate-drift data/demo.csv \
  --output data/chaos_drifted.csv \
  --features Amount \
  --mean-offset 50.0 \
  --variance-scale 2.0 \
  --anomaly-fraction 0.05
```

### Real-time geolocation anomaly detection & travel velocity

Detect credential stuffing, account takeover, and impossible travel ($v > 900\text{ km/h}$) across consecutive transactions using thread-safe sliding-window entity trajectory tracking and spherical Haversine geodesic displacement math ($R = 6371.0\text{ km}$):

```bash
# Evaluate impossible travel velocity across sequential transactions
fraud-detect geo-velocity \
  --input-file transactions.csv \
  --speed-threshold 900.0 \
  --fail-on-impossible \
  --as-json \
  --output reports/geo_velocity.json

# Enrich transaction datasets with 7 streaming geolocation features
fraud-detect geo-enrich \
  --input-file data/transactions.csv \
  --output-file data/enriched_geo.csv \
  --format csv
```

Enriched features include:
- `geo_distance_km`: Spherical Haversine geodesic displacement from previous event.
- `geo_speed_kmh`: Physical travel velocity between sequential transactions.
- `geo_time_delta_seconds`: Elapsed time between entity transactions.
- `geo_is_impossible_travel`: Flag indicating velocity exceeding speed threshold ($v > 900\text{ km/h}$).
- `geo_is_cross_border`: Flag indicating destination country differing from origin country.
- `geo_is_proxy`: Flag indicating egress through anonymous proxy, VPN, or Tor exit node.
- `geo_country_mismatch`: Flag indicating transaction country differing from billing country.

FastAPI endpoints surface real-time trajectory velocity and operational status:
- `GET /v1/geo/velocity/{entity_id}`: Retrieve current travel velocity from entity's latest trajectory.
- `GET /v1/geo/stats`: Return operational capacity, tracked entities, and processed events.
- `POST /v1/geo/assess`: Evaluate candidate location event without updating entity history.
- `POST /v1/geo/reset`: Reset tracked entity trajectories.

## Adaptive device and browser fingerprinting with anomaly clustering

Online payments and account takeovers frequently involve credential stuffing, automated bots, card cycling, and device spoofing. The adaptive device fingerprinting subsystem captures client hardware attributes (screen geometry, concurrency, memory), rendering contexts (Canvas and WebGL hashes), audio contexts, and platform metadata without storing raw identifiers. It computes deterministic canonical SHA-256 hashes for identity and 64/128-bit SimHash bit-vectors for fuzzy clustering and device drift detection:

```bash
# Analyze transaction datasets for device card cycling, emulator bots, and fingerprint drift
fraud-detect device-clusters \
  --input-file data/transactions.csv \
  --output reports/device_clusters.json \
  --card-cycling-threshold 3 \
  --device-cycling-threshold 3 \
  --window-seconds 86400 \
  --fail-on-anomaly \
  --json

# Enrich transaction datasets with 7 streaming device features sequentially without lookahead bias
fraud-detect device-enrich \
  --input-file data/transactions.csv \
  --output-file data/enriched_device.csv \
  --format csv
```

Enriched features include:
- `device_seen_count`: Cumulative transactions recorded for this device profile.
- `device_distinct_cards_24h`: Number of distinct payment cards associated with this device in the sliding window.
- `device_card_distinct_devices_24h`: Number of distinct devices associated with this card in the sliding window.
- `device_is_emulator`: Binary indicator for automated webdriver or headless emulator runtime signatures.
- `device_entropy_score`: Shannon entropy metric measuring the information diversity of client attributes.
- `device_is_card_cycling`: Flag indicating distinct cards exceeding the threshold on a single device.
- `device_is_device_cycling`: Flag indicating distinct devices exceeding the threshold on a single card.

FastAPI endpoints surface real-time device tracking and anomaly assessment:
- `GET /v1/device/stats`: Return operational capacity, tracked devices, cards, and detected anomalies.
- `GET /v1/device/profile/{device_id}`: Retrieve current device profile, baseline fingerprint, and card associations.
- `POST /v1/device/assess`: Evaluate candidate transaction fingerprint without updating tracker state.
- `POST /v1/device/reset`: Reset tracked device profiles and sliding windows.

## Real-time merchant & MCC risk profiling, chargeback surveillance & bust-out detection

Acquirers and payment processors face merchant collusion, high-chargeback rogue terminals, sudden bust-out ticket surges, and micro-transaction card-testing enumeration. The merchant surveillance subsystem maps ISO 18245 Merchant Category Codes (`MCC`) to baseline prior fraud rates and computes Empirical Bayes (Beta-Binomial) credibility-smoothed fraud rates ($\hat{p} = \frac{f + m \cdot p_0}{n + m}$), 95% Wilson score upper confidence bounds, and online Welford ticket-size Z-scores across sliding temporal windows:

```bash
# Analyze transaction datasets for merchant chargeback breaches, bust-outs, and card testing
fraud-detect merchant-surveillance \
  --input-file data/transactions.csv \
  --output reports/merchant_surveillance.json \
  --chargeback-rate-threshold 0.015 \
  --min-chargeback-count 3 \
  --bust-out-zscore-threshold 3.0 \
  --window-seconds 86400 \
  --fail-on-anomaly \
  --json

# Enrich transaction datasets with 8 streaming merchant risk features sequentially without lookahead bias
fraud-detect merchant-enrich \
  --input-file data/transactions.csv \
  --output-file data/enriched_merchant.csv \
  --format csv
```

Enriched features include:
- `merchant_tx_count_24h`: Sliding-window transaction count for the merchant over the lookback window.
- `merchant_smoothed_fraud_rate`: Empirical Bayes (Beta-Binomial) credibility-smoothed merchant fraud/chargeback rate anchored on the MCC prior.
- `merchant_mcc_risk_score`: Intrinsic ISO 18245 Merchant Category Code risk score in $[0.0, 1.0]$.
- `merchant_amount_zscore`: Online Welford ticket-size Z-score comparing the transaction amount against the merchant's historical mean and standard deviation.
- `merchant_distinct_cards_24h`: Distinct payment cards transacting at the merchant within the sliding window.
- `merchant_micro_tx_ratio`: Fraction of sliding-window transactions below the micro-transaction cutoff ($\le \$5.00$).
- `merchant_is_high_chargeback`: Binary flag indicating merchant chargeback count and smoothed fraud rate breaching network monitoring thresholds.
- `merchant_is_bust_out_surge`: Binary flag indicating a sudden ticket-size Z-score surge combined with elevated velocity.

FastAPI endpoints surface real-time merchant risk profiling and surveillance:
- `GET /v1/merchant/stats`: Return operational capacity, tracked merchants, total evaluations, and detected anomalies.
- `GET /v1/merchant/profile/{merchant_id}`: Retrieve current merchant profile, Empirical Bayes smoothed fraud rate, Wilson upper bound, and Welford ticket statistics.
- `POST /v1/merchant/assess`: Evaluate candidate merchant transaction event (optionally recording state via `"record": true` and emitting redacted audit events on anomaly).
- `POST /v1/merchant/reset`: Reset tracked merchant profiles and sliding windows.

## Multi-tenant policy partitioning, dynamic rule federation & account isolation

Payment gateways and multi-client fraud management platforms require strict account isolation and custom risk thresholds without deploying redundant model instances. The multi-tenant policy subsystem (`tenant.py`) partitions transaction evaluations by client identity (`X-Tenant-ID`), enforces tenant-specific risk profiles (`decline_threshold`, `challenge_threshold`, `review_threshold`, `max_amount_per_tx`), dynamic rule federation (`OVERRIDE_ONLY`, `INHERIT_AND_OVERRIDE`, `ISOLATED`), thread-safe capacity bounding with LRU eviction, and PCI-DSS redacted audit logs:

```bash
# List registered tenant partitions and operational statuses
fraud-detect tenant-list --format table

# Validate a tenant manifest or configuration file against semantic and threshold constraints
fraud-detect tenant-validate --manifest-file config/tenants.json --strict

# Score a transaction batch under an explicit tenant policy partition and thresholds
fraud-detect tenant-eval \
  --input-file data/transactions.csv \
  --tenant-id fintech_alpha \
  --output-file reports/tenant_eval.csv \
  --format table
```

FastAPI multi-tenant REST endpoints and telemetry:
- `GET /v1/tenants`: List registered tenant partitions, rate limits, tiers, and operational statuses.
- `GET /v1/tenants/{tenant_id}`: Retrieve full runtime context and custom risk profiles for a tenant.
- `POST /v1/tenants`: Dynamically register a new tenant context with thread-safe LRU capacity bounding.
- `POST /v1/tenants/{tenant_id}/status`: Transition tenant lifecycle state (`active`, `suspended`, `deprecated`). Requests from suspended tenants receive `403 Forbidden`.
- `DELETE /v1/tenants/{tenant_id}`: Unregister a tenant partition (protected against deleting default tenant).
- `X-Tenant-ID` header: Evaluates `/score` and `/predict` transactions against the designated tenant's federated rules and decision thresholds, recording Prometheus metrics (`fraud_tenant_evaluations_total`, `fraud_tenant_rule_overrides_total`).

## Asynchronous Webhooks & Real-Time Event Bus

Decoupled streaming domain events and outbound webhook notifications (`events.py`):

```bash
# List registered webhook subscriptions
fraud-detect webhook-list --format table

# Send a signed test notification ping with HMAC verification
fraud-detect webhook-test --target-url https://api.example.com/webhook --tenant-id fintech_alpha

# Inspect or replay undelivered dead-letter notifications
fraud-detect webhook-replay-dlq --dlq-file dlq_dump.json --dry-run
fraud-detect webhook-replay-dlq --dlq-file dlq_dump.json --tenant-id fintech_alpha
```

FastAPI webhook REST endpoints:
- `GET /v1/webhooks`: List registered webhook subscriptions with optional `?tenant_id=` filter.
- `POST /v1/webhooks`: Register a webhook notification endpoint with subscribed events, retry limits, and secret tokens.
- `GET /v1/webhooks/{subscription_id}`: Retrieve subscription metadata (with secret tokens safely redacted).
- `DELETE /v1/webhooks/{subscription_id}`: Unregister an active webhook subscription.
- `POST /v1/webhooks/{subscription_id}/test`: Trigger an on-demand signed ping to test connectivity and latency.
- `GET /v1/webhooks/dlq`: Inspect failed delivery records preserved in the Dead-Letter Queue.
- `POST /v1/webhooks/dlq/replay`: Replay undelivered dead-letter events through the webhook dispatcher.
- Prometheus metrics: `fraud_event_bus_published_total`, `fraud_webhook_dispatches_total`, and `fraud_webhook_dlq_size`.

## Step-Up Authentication & Challenge Orchestration (Phase 44)

Orchestrate Strong Customer Authentication (SCA) step-up challenges and 3-D Secure (3DS 2.3) workflows for friction decisions (`challenge.py`):

```bash
# Issue a step-up challenge session for a high-risk transaction
fraud-detect challenge-create \
  --transaction-id tx_88492 \
  --user-id usr_42 \
  --destination "+14155552671" \
  --method sms_otp \
  --store-file sessions.json \
  --format table

# Inspect stored challenge sessions
fraud-detect challenge-inspect --store-file sessions.json --format table

# Verify an entered OTP code
fraud-detect challenge-verify --store-file sessions.json --challenge-id ch_0c39d3 --token 492018
```

FastAPI step-up challenge REST endpoints:
- `POST /v1/challenges`: Create a new step-up friction challenge session with cryptographic OTP generation and destination masking.
- `GET /v1/challenges`: List active and historical challenge sessions with optional `?tenant_id=` filter.
- `GET /v1/challenges/{challenge_id}`: Retrieve challenge details, lifecycle status, attempts, and masked destination.
- `POST /v1/challenges/{challenge_id}/verify`: Verify candidate OTP token with constant-time comparison, updating session status or enforcing brute-force lockouts.
- `POST /v1/challenges/{challenge_id}/resend`: Request a fresh token subject to rate-limiting cooldown periods.
- `DELETE /v1/challenges/{challenge_id}`: Cancel a pending challenge session.
- Prometheus metrics: `fraud_challenges_issued_total`, `fraud_challenges_verified_total`, and `fraud_challenges_failed_total`.

## Fraud Case Management & Dispute Evidence Packaging Engine (Phase 45)

Manage operational investigation queues, analyst notes, SLA timers, and generate tamper-evident dispute evidence dossiers for card network representment (`cases.py`):

```bash
# Create a new fraud investigation case
fraud-detect case-create \
  --transaction-id tx_90412 \
  --amount 1450.00 \
  --currency USD \
  --priority high \
  --assign analyst_alice \
  --fraud-score 0.94 \
  --store-file cases.json \
  --format table

# List stored cases with multi-criteria filters
fraud-detect case-list --store-file cases.json --status investigating --priority high --format table

# Inspect full case details, notes, and audit trail
fraud-detect case-inspect --store-file cases.json --case-id case_83f2a1b9 --format table

# Resolve an investigation case with an analyst conclusion
fraud-detect case-resolve \
  --store-file cases.json \
  --case-id case_83f2a1b9 \
  --disposition confirmed_fraud \
  --actor analyst_alice \
  --notes "Cardholder confirmed stolen credentials." \
  --format table

# Compile and export a tamper-evident dispute evidence dossier
fraud-detect case-evidence \
  --store-file cases.json \
  --case-id case_83f2a1b9 \
  --output dispute_evidence.json \
  --format table
```

FastAPI Case Management REST endpoints:
- `POST /v1/cases`: Manually create a new fraud investigation case with SLA timers.
- `GET /v1/cases`: Query stored cases with multi-criteria filtering (`tenant_id`, `status`, `priority`, `assigned_analyst`, `sla_breached_only`).
- `GET /v1/cases/summary`: Aggregate metrics breakdown (total, open, resolved, breached counts).
- `GET /v1/cases/{case_id}`: Retrieve full case record with audit log and analyst notes.
- `PATCH /v1/cases/{case_id}`: Update case status or assign/reassign to an analyst.
- `POST /v1/cases/{case_id}/notes`: Append an immutable investigation note to the audit trail.
- `POST /v1/cases/{case_id}/resolve`: Close a case with a final disposition and conclusion notes.
- `GET /v1/cases/{case_id}/evidence`: Compile and export a canonicalized SHA-256 fingerprinted dispute evidence dossier (Visa CE3.0 / Mastercard First-Party Trust ready).
- Prometheus metrics: `fraud_cases_total`, `fraud_cases_resolved_total`, `fraud_case_sla_breaches_total`, `fraud_evidence_packages_generated_total`.

## Card Scheme Chargeback & Automated Representment Gateway (Phase 46)

Ingest inbound card scheme chargebacks, normalize network reason codes (Visa, Mastercard, Amex, Discover), evaluate representment viability (3DS liability shift and CE3.0 / First-Party Trust rules), defend disputes, and forward realized labels to continuous learning (`chargeback.py`):

```bash
# Ingest an incoming Visa chargeback dispute
fraud-detect chargeback-ingest \
  --transaction-id tx_88129 \
  --scheme visa \
  --reason-code 10.4 \
  --amount 350.00 \
  --currency USD \
  --tenant-id default \
  --scheme-dispute-id vrol_9812 \
  --store-file chargebacks.json \
  --format table

# List stored disputes with multi-criteria filters
fraud-detect chargeback-list --store-file chargebacks.json --scheme visa --stage first_chargeback --format table

# Inspect full dispute details, viability score, liability shift, and audit history
fraud-detect chargeback-inspect --store-file chargebacks.json --dispute-id dsp_38f2a1b9 --format table

# Submit dispute representment with evidence package and cryptographic fingerprint
fraud-detect chargeback-represent \
  --store-file chargebacks.json \
  --dispute-id dsp_38f2a1b9 \
  --package-id pkg_rep_101 \
  --fingerprint a4b8c9...64chars \
  --notes "Visa CE3.0 compelling evidence attached: 2 prior undisputed matching transactions." \
  --actor senior_analyst \
  --format table

# Finalize dispute resolution with terminal outcome
fraud-detect chargeback-resolve \
  --store-file chargebacks.json \
  --dispute-id dsp_38f2a1b9 \
  --outcome resolved_won \
  --actor scheme_gateway \
  --notes "Issuer arbitration concluded in merchant favor." \
  --format table
```

FastAPI Chargeback Gateway REST endpoints:
- `POST /v1/chargebacks`: Ingest, validate, and evaluate an incoming dispute with 3DS/CE3.0 viability engine.
- `POST /v1/chargebacks/webhook`: Automated inbound webhook receiver from card scheme APIs or payment gateways.
- `GET /v1/chargebacks`: Multi-criteria query interface (`tenant_id`, `scheme`, `stage`, `category`, `expired_only`).
- `GET /v1/chargebacks/summary`: Portfolio-level aggregation (dispute counts, disputed amounts, stage & category breakdowns).
- `GET /v1/chargebacks/{dispute_id}`: Retrieve detailed dispute state, deadlines, liability shift status, and audit trail.
- `POST /v1/chargebacks/{dispute_id}/represent`: Submit representment evidence package and transition to `represented`.
- `POST /v1/chargebacks/{dispute_id}/resolve`: Terminal dispute finalization (`resolved_won`, `resolved_lost`, `accepted_liability`) with automatic feedback label publication to `feedback.py`.
- Prometheus metrics: `fraud_chargebacks_received_total`, `fraud_chargebacks_represented_total`, `fraud_chargebacks_won_total`, `fraud_chargebacks_lost_total`, `fraud_chargeback_financial_exposure_amount`.

## Account Takeover (ATO) Detection & Credential Stuffing Defense (Phase 47)

Ingest authentication events, track user behavioral baselines (known devices, locations, dormancy), detect distributed credential stuffing and password spraying attacks, calculate impossible travel velocities, and enforce automated account defense actions (`ato.py`):

```bash
# Ingest and evaluate an authentication attempt
fraud-detect ato-login \
  --user-id usr_9012 \
  --ip-address 198.51.100.42 \
  --outcome success \
  --device dev_trusted_laptop \
  --latitude 40.7128 \
  --longitude -74.0060 \
  --store-file data/ato_store.json \
  --format table

# Record a sensitive account mutation (password, email, or MFA reset)
fraud-detect ato-mutation \
  --user-id usr_9012 \
  --type password_change \
  --channel web \
  --store-file data/ato_store.json \
  --format table

# Inspect account profile, known devices, locations, and quarantine state
fraud-detect ato-inspect \
  --user-id usr_9012 \
  --store-file data/ato_store.json \
  --format table

# Evaluate an ongoing transaction or session action
fraud-detect ato-eval \
  --user-id usr_9012 \
  --action-type checkout \
  --amount 850.00 \
  --ip-address 203.0.113.15 \
  --device dev_unrecognized_device \
  --store-file data/ato_store.json \
  --format table

# Administratively quarantine a compromised account
fraud-detect ato-quarantine \
  --user-id usr_9012 \
  --reason "SOC flagged credential stuffing burst" \
  --store-file data/ato_store.json \
  --format table

# Administratively release a verified account
fraud-detect ato-release \
  --user-id usr_9012 \
  --reason "User identity verified via secondary phone challenge" \
  --store-file data/ato_store.json \
  --format table
```

FastAPI Account Takeover REST endpoints:
- `POST /v1/ato/login`: Ingest authentication event and evaluate takeover risk.
- `POST /v1/ato/evaluate`: Evaluate transaction or session action context for takeover indicators.
- `GET /v1/ato/accounts/{user_id}`: Retrieve account behavioral profile, known devices, and security state.
- `POST /v1/ato/accounts/{user_id}/mutations`: Log sensitive profile mutations for time-decay surveillance.
- `POST /v1/ato/accounts/{user_id}/quarantine`: Place an account under security quarantine.
- `POST /v1/ato/accounts/{user_id}/release`: Release an account from security quarantine.
- `GET /v1/ato/assessments`: Query and filter historical ATO risk assessments.
- `GET /v1/ato/assessments/{assessment_id}`: Retrieve detailed risk score breakdown, impossible travel speed, and factor telemetry.
- Prometheus metrics: `fraud_ato_login_attempts_total`, `fraud_ato_risk_assessments_total`, `fraud_ato_quarantines_total`.

### Anti-Money Laundering (AML) Transaction Monitoring & Regulatory SAR Engine

Phase 48 introduces autonomous AML transaction monitoring, sub-CTR structuring/smurfing detection, rapid layering flow-through analysis, round-trip circular flow detection, phonetic/fuzzy OFAC/PEP watchlist screening, and FinCEN BSA Suspicious Activity Report (SAR) dossier management:

```bash
# Screen an individual or entity against OFAC SDN and PEP watchlists
fraud-detect aml-screen \
  --name "Vladimir Putin" \
  --threshold 0.85 \
  --format table

# Monitor a transaction against all AML typologies and high-risk corridors
fraud-detect aml-monitor \
  --user-id usr_aml_101 \
  --amount 9500.00 \
  --counterparty-id entity_99 \
  --country US \
  --direction outbound \
  --store-file data/aml_store.json \
  --format table

# List and filter AML alerts by typology or severity
fraud-detect aml-alerts \
  --typology structuring_smurfing \
  --risk-level high \
  --store-file data/aml_store.json \
  --format table

# Compile and package a regulatory SAR filing dossier
fraud-detect aml-sar-generate \
  --user-id usr_aml_101 \
  --alert-ids "alt_structuring_01,alt_structuring_02" \
  --suspect-name "John Doe" \
  --narrative "Repeated structured withdrawals under currency transaction reporting threshold." \
  --store-file data/aml_store.json \
  --format table

# Query regulatory SAR filing dossiers
fraud-detect aml-sar-list \
  --status draft \
  --store-file data/aml_store.json \
  --format table

# Transition SAR dossier through compliance review lifecycle
fraud-detect aml-sar-status \
  --sar-id sar_84920 \
  --status pending_review \
  --reviewer "compliance_officer_jane" \
  --comment "Escalated for principal officer approval." \
  --store-file data/aml_store.json \
  --format table
```

FastAPI Anti-Money Laundering REST endpoints:
- `POST /v1/aml/monitor`: Ingest financial transaction and evaluate across structuring, layering, circular flows, sanctions, and FATF corridors.
- `POST /v1/aml/watchlist/screen`: Screen entity names against watchlists using Soundex, Levenshtein, and Jaro-Winkler fuzzy matching.
- `GET /v1/aml/alerts`: Query and filter AML surveillance alerts by user, typology, or risk level.
- `GET /v1/aml/alerts/{alert_id}`: Retrieve detailed AML alert telemetry, evidence transactions, and trigger diagnostics.
- `POST /v1/aml/sar`: Package and compile a formal FinCEN BSA SAR dossier from verified alerts.
- `GET /v1/aml/sar`: List and filter SAR filing packages by status or subject user.
- `GET /v1/aml/sar/{sar_id}`: Retrieve complete SAR dossier, narrative, financials, and audit history.
- `GET /v1/aml/sar/{sar_id}/xml`: Export SAR dossier into standard FinCEN BSA XML compliant schema.
- `POST /v1/aml/sar/{sar_id}/status`: Execute validated SAR state transition (`draft` -> `pending_review` -> `approved` -> `filed` / `rejected`).
- Prometheus metrics: `fraud_aml_transactions_monitored_total`, `fraud_aml_alerts_total`, `fraud_aml_sanction_hits_total`, `fraud_aml_sars_created_total`, `fraud_aml_sars_filed_total`.

### Synthetic Identity Fraud (SIF) Detection & Identity Verification Engine

Phase 49 introduces autonomous Synthetic Identity Fraud (SIF) detection, SSA historical allocation verification, Death Master File screening, PII element fragmentation analysis, drop address and burner phone detection, and credit piggybacking defense:

```bash
# Audit an SSN against SSA allocation tables, deceased registries, and birth year
fraud-detect sif-check-ssn \
  --ssn 050-12-3456 \
  --dob 1980-01-01 \
  --format table

# Evaluate an applicant credit profile for synthetic identity risk
fraud-detect sif-eval \
  --ssn 050-12-3456 \
  --first-name "Tony" \
  --last-name "Stark" \
  --dob 1970-05-29 \
  --address "10880 Malibu Point, Malibu, CA" \
  --phone "+13105554321" \
  --email "tony@starkindustries.com" \
  --credit-line 50000.0 \
  --store-file data/sif_store.json \
  --format table

# Inspect stored applicant profiles or risk assessments
fraud-detect sif-inspect \
  --applicant-id app_stark \
  --store-file data/sif_store.json \
  --format table

# View summary of tracked identities, assessments, and policy actions
fraud-detect sif-summary \
  --store-file data/sif_store.json \
  --format table
```

FastAPI Synthetic Identity REST endpoints:
- `POST /v1/sif/evaluate`: Evaluate credit applicant profile against SSN issuance history, DMF registry, PII fragmentation, and synthetic velocity.
- `GET /v1/sif/assessments/{assessment_id}`: Fetch detailed synthetic identity risk assessment report.
- `GET /v1/sif/assessments`: Query and filter assessments with optional tenant filter.
- `POST /v1/sif/profiles`: Store applicant identity profile in thread-safe registry.
- `GET /v1/sif/applicants/{applicant_id}`: Retrieve stored applicant profile by ID.
- `GET /v1/sif/profiles`: Query applicant profiles.
- `GET /v1/sif/metrics`: Summary of tracked profiles and recorded assessments.
- Prometheus metrics: `fraud_sif_evaluations_total`, `fraud_sif_anomalies_total`, `fraud_sif_high_risk_total`, `fraud_sif_blocks_total`.

### Money Mule Account & Rapid Exfiltration Detection Engine

Phase 50 introduces real-time Money Mule detection (`mule_detection.py`), identifying pass-through conduit behavior, rapid dwell-time compression, fan-in/fan-out concentration, dormancy wake-up bursts, and high-risk off-ramp cash-outs:

```bash
# Ingest an inbound/outbound transfer and evaluate mule risk
fraud-detect mule-ingest \
  --account-id acct_100 \
  --counterparty-id crypto_offramp \
  --direction outbound \
  --amount 4900 \
  --channel crypto_exchange \
  --format json

# Evaluate an existing account, inspect history, or view store summary
fraud-detect mule-eval --account-id acct_100
fraud-detect mule-inspect --account-id acct_100
fraud-detect mule-summary --format table
```

FastAPI Money Mule REST endpoints:
- `POST /v1/mule/transfers`: Ingest a transfer and evaluate the account for mule activity.
- `POST /v1/mule/evaluate`: Evaluate a monitored account's mule risk on demand.
- `GET /v1/mule/assessments/{assessment_id}`: Fetch a specific mule risk assessment.
- `GET /v1/mule/assessments`: Query mule assessments with optional tenant filter.
- `GET /v1/mule/accounts/{account_id}`: Inspect a monitored account's profile and transfers.
- `GET /v1/mule/metrics`: Summary metrics of monitored accounts and recorded assessments.
- Prometheus metrics: `fraud_mule_evaluations_total`, `fraud_mule_anomalies_total`, `fraud_mule_flagged_total`.

### First-Party Fraud, Refund Abuse & Friendly Fraud Detection (Phase 51)

```bash
# Ingest a purchase, refund/wardrobing return, INR claim, or friendly-fraud dispute
fraud-detect first-party-ingest \
  --account-id acct_200 \
  --claim-type purchase \
  --amount 100 \
  --category apparel

fraud-detect first-party-ingest \
  --account-id acct_200 \
  --claim-type refund_return \
  --amount 100 \
  --category apparel \
  --format json

# Evaluate an existing account, inspect history, or view store summary
fraud-detect first-party-eval --account-id acct_200
fraud-detect first-party-inspect --account-id acct_200
fraud-detect first-party-summary --format table
```

FastAPI First-Party Fraud REST endpoints:
- `POST /v1/first-party/events`: Ingest an order/refund/INR/dispute/promo event and evaluate first-party risk.
- `POST /v1/first-party/evaluate`: Evaluate a monitored account's first-party abuse risk on demand.
- `GET /v1/first-party/assessments/{assessment_id}`: Fetch a specific first-party assessment.
- `GET /v1/first-party/assessments`: Query first-party assessments with optional account/risk/tenant filters.
- `GET /v1/first-party/accounts/{account_id}`: Inspect a monitored account's profile and event history.
- `GET /v1/first-party/metrics`: Summary metrics of monitored accounts and recorded assessments.
- Prometheus metrics: `fraud_first_party_evaluations_total`, `fraud_first_party_anomalies_total`, `fraud_first_party_restricted_total`.

### Unified Cross-Engine Risk Orchestrator & Entity Case Correlation (Phase 53)

```bash
# Ingest domain risk signals for a shared entity
fraud-detect orchestrator-ingest --entity-id ent_100 --domain ato --score 0.78
fraud-detect orchestrator-ingest --entity-id ent_100 --domain mule --score 0.84

# Evaluate cross-engine risk, inspect profile, or view store summary
fraud-detect orchestrator-eval --entity-id ent_100
fraud-detect orchestrator-inspect --entity-id ent_100
fraud-detect orchestrator-summary --format table
```

FastAPI Unified Risk Orchestrator REST endpoints:
- `POST /v1/orchestrator/signals`: Ingest a domain risk signal (`ato`, `aml`, `synthetic_identity`, `mule`, `first_party`, `transaction`, `custom`).
- `POST /v1/orchestrator/evaluate`: Evaluate an entity's cross-engine unified risk, detect compound patterns, and correlate `CaseManager` cases.
- `GET /v1/orchestrator/assessments/{assessment_id}`: Fetch a specific unified risk assessment.
- `GET /v1/orchestrator/assessments`: Query unified risk assessments with optional entity/risk/tenant filters.
- `GET /v1/orchestrator/entities/{entity_id}`: Inspect an entity's cross-domain risk profile and ingested signals.
- `GET /v1/orchestrator/metrics`: Summary metrics of orchestrated entities, assessments, and correlated cases.
- Prometheus metrics: `fraud_orchestrator_evaluations_total`, `fraud_orchestrator_patterns_total`, `fraud_orchestrator_escalations_total`.

### Automated SOAR Incident Response Playbooks & Containment Engine (Phase 54)

```bash
# Execute a matching SOAR containment playbook for a high-risk entity
fraud-detect soar-execute \
  --entity-id ent_100 \
  --score 0.91 \
  --risk-level critical \
  --pattern ato_to_mule_exfiltration \
  --format json

# Inspect active entity containments, roll back an execution, or view summary
fraud-detect soar-inspect --entity-id ent_100
fraud-detect soar-rollback --execution-id soar_1234567890ab --reason false_positive_cleared
fraud-detect soar-summary --format table
```

FastAPI SOAR Response Playbooks REST endpoints:
- `POST /v1/soar/execute`: Match and execute a deterministic containment playbook (`LOCK_ACCOUNT`, `FREEZE_CARD`, `HOLD_PAYOUTS`, `REVOKE_SESSIONS`, `REQUIRE_STEP_UP`, `QUARANTINE_DEVICE`, `ESCALATE_CASE`).
- `POST /v1/soar/executions/{execution_id}/rollback`: Roll back an execution and release all active compensating controls it applied.
- `GET /v1/soar/executions/{execution_id}`: Fetch a specific SOAR playbook execution record.
- `GET /v1/soar/executions`: Query SOAR playbook executions with optional entity/tenant/status filters.
- `GET /v1/soar/containments/{entity_id}`: Inspect active or historical compensating controls for an entity.
- `GET /v1/soar/playbooks`: List registered SOAR playbooks and their trigger criteria.
- `GET /v1/soar/metrics`: Summary metrics of playbook executions and active containments.
- Prometheus metrics: `fraud_soar_playbooks_executed_total`, `fraud_soar_containments_applied_total`, `fraud_soar_rollbacks_total`.

### Digital Wallet Provisioning & Network Token Fraud Defense (Phase 55)

```bash
# Evaluate a digital wallet provisioning request (VTS/MDES GREEN/YELLOW/RED path)
fraud-detect wallet-provision \
  --card-hash card_abc \
  --device-id dev_100 \
  --wallet-account-id wal_100 \
  --provider apple_pay \
  --phone-mismatch \
  --account-age-days 3 \
  --format json

# Complete ID&V, suspend/deactivate a token, inspect token state, or view summary
fraud-detect wallet-token-action --token-id tok_1234567890ab --action verify_idv
fraud-detect wallet-inspect --token-id tok_1234567890ab
fraud-detect wallet-summary --format table
```

FastAPI Digital Wallet & Network Token REST endpoints:
- `POST /v1/wallet/provision`: Score a wallet tokenization request and route into `green_path`, `yellow_path`, or `red_path`.
- `POST /v1/wallet/tokens/{token_id}/action`: Execute lifecycle transitions (`verify_idv`, `fail_idv`, `suspend`, `deactivate`).
- `POST /v1/wallet/tokens/{token_id}/spend`: Record spend on a provisioned token and auto-suspend on post-provisioning high-value bursts.
- `GET /v1/wallet/tokens/{token_id}`: Fetch a specific provisioned network token.
- `GET /v1/wallet/tokens`: List provisioned tokens with optional card/device/tenant/status filters.
- `GET /v1/wallet/assessments`: List wallet provisioning and spend risk assessments.
- `GET /v1/wallet/metrics`: Summary metrics of network tokens and provisioning paths.
- Prometheus metrics: `fraud_wallet_provisioning_evaluations_total`, `fraud_wallet_anomalies_total`, `fraud_wallet_token_suspensions_total`.

### Event-Driven Cross-Engine Automation Bridge (Phase 56)

```bash
# Trigger a cross-engine SOAR + Wallet containment cascade for a high-risk entity
fraud-detect automation-cascade \
  --entity-id card_100 \
  --score 0.92 \
  --risk-level critical \
  --pattern ato_to_mule_exfiltration \
  --format json

# Inspect recorded cross-engine dispatches or view bridge summary
fraud-detect automation-dispatches --entity-id card_100 --format table
fraud-detect automation-summary --format table
```

FastAPI Cross-Engine Automation Bridge REST endpoints:
- `GET /v1/automation/status`: Inspect bridge attachment state, active `BridgePolicy`, and summary counts.
- `POST /v1/automation/policy`: Dynamically toggle automation rules (`enabled`, `auto_trigger_soar`, `auto_suspend_wallet_tokens`, `auto_forward_wallet_signals`) and cooldown windows.
- `POST /v1/automation/trigger`: Manually trigger a cooldown-guarded SOAR + Wallet containment cascade.
- `GET /v1/automation/dispatches`: List automated cross-engine dispatch audit records with optional entity/tenant/action/status filters.
- `GET /v1/automation/dispatches/{dispatch_id}`: Fetch a specific bridge dispatch audit record.
- Prometheus metrics: `fraud_automation_bridge_dispatches_total`, `fraud_automation_bridge_tokens_suspended_total`, `fraud_automation_bridge_soar_triggers_total`.

### Authorized Push Payment (APP) Scam & Social Engineering Defense (Phase 57)

```bash
# Evaluate an authorized push payment for social engineering coaching and payee scam cues
fraud-detect app-scam-evaluate \
  --sender acct_101 \
  --payee payee_909 \
  --amount 4500 \
  --active-call \
  --cop-match no_match \
  --purpose safe_account \
  --format json

# Resolve an active cooling-off hold or inspect APP scam defense summary metrics
fraud-detect app-scam-hold-resolve \
  --hold-id hold_1234567890ab \
  --outcome confirmed_scam_cancelled \
  --note "Customer confirmed bank impersonation call"
fraud-detect app-scam-summary --format table
```

FastAPI APP Scam Defense REST endpoints:
- `POST /v1/app-scam/evaluate`: Evaluate an authorized push payment for behavioral coaching, CoP mismatch, high-risk rail, and transfer escalation signals.
- `GET /v1/app-scam/assessments`: List APP scam assessments with optional tenant, sender, risk-level, and typology filters.
- `GET /v1/app-scam/assessments/{assessment_id}`: Retrieve a specific APP scam assessment record.
- `GET /v1/app-scam/holds`: List APP scam cooling-off payment holds.
- `POST /v1/app-scam/holds/{hold_id}/resolve`: Resolve an active cooling-off hold (`released` or `confirmed_scam_cancelled`).
- `GET /v1/app-scam/metrics`: Inspect operational APP scam counts and protected-amount metrics.
- Prometheus metrics: `fraud_app_scam_evaluations_total`, `fraud_app_scam_signals_total`, `fraud_app_scam_holds_total`.

### APP Scam ↔ Mule Beneficiary Correlation (Phase 58)

```bash
# Correlate a confirmed APP scam with MuleDetectionEngine, UnifiedRiskOrchestrator, and SOAR
fraud-detect automation-correlate-app-scam \
  --sender acct_101 \
  --payee mule_payee_909 \
  --amount 6500 \
  --score 0.91 \
  --typology impersonation_bank \
  --format table

# View bridge summary including APP scam correlations
fraud-detect automation-summary --format table
```

FastAPI & EventBus APP Scam ↔ Mule Correlation additions:
- `POST /v1/automation/correlate-app-scam`: Correlate a confirmed APP scam incident with `MuleDetectionEngine`, `UnifiedRiskOrchestrator` (`APP_SCAM_TO_MULE_BENEFICIARY`), and `SoarEngine`.
- `POST /v1/automation/policy`: Supports `auto_forward_app_scam_signals` and `auto_correlate_mule_beneficiaries` toggles.
- Prometheus metric: `fraud_automation_bridge_app_scam_correlations_total`.

### Real-Time Card-Testing & BIN Enumeration Defense (Phase 59)

```bash
# Evaluate an authorization probe for micro-auth storms, BIN sweeps, and CVV brute-force
fraud-detect card-testing-evaluate \
  --card-hash card_abc \
  --bin 424242 \
  --merchant m_shop_1 \
  --ip 203.0.113.40 \
  --amount 0.50 \
  --outcome declined_cvv \
  --format json

# Lift an active BIN/IP throttle rule or view summary metrics
fraud-detect card-testing-throttle-lift \
  --throttle-id thr_1234567890ab \
  --note "Card-testing storm subsided"
fraud-detect card-testing-summary --format table
```

FastAPI Card-Testing Defense REST endpoints:
- `POST /v1/card-testing/evaluate`: Evaluate an inbound authorization probe for micro-auth storms, `$0` verification abuse, BIN sweeps, gateway stuffing, and CVV/expiry brute-force.
- `GET /v1/card-testing/assessments`: List card-testing assessments with optional tenant, merchant, BIN prefix, and risk-level filters.
- `GET /v1/card-testing/assessments/{assessment_id}`: Retrieve a specific card-testing assessment record.
- `GET /v1/card-testing/throttles`: List active or lifted BIN/IP/merchant throttle rules.
- `POST /v1/card-testing/throttles/{throttle_id}/lift`: Lift an active throttle rule with an audit note.
- `GET /v1/card-testing/metrics`: Inspect operational card-testing counts and throttle statuses.
- Prometheus metrics: `fraud_card_testing_evaluations_total`, `fraud_card_testing_signals_total`, `fraud_card_testing_throttles_total`.

### Card-Testing ↔ Merchant Gateway Correlation (Phase 60)

```bash
# Correlate a card-testing storm with merchant gateway throttling, Orchestrator, and SOAR
fraud-detect automation-correlate-card-testing \
  --merchant m_shop_1 \
  --bin 424242 \
  --ip 203.0.113.88 \
  --score 0.92 \
  --format table

# View bridge summary including Card-Testing correlations
fraud-detect automation-summary --format table
```

FastAPI & EventBus Card-Testing ↔ Merchant Correlation additions:
- `POST /v1/automation/correlate-card-testing`: Correlate a card-testing attack with merchant gateway throttle protection, `UnifiedRiskOrchestrator` (`CARD_TESTING_TO_MERCHANT_BUST_OUT`), and `SoarEngine`.
- `POST /v1/automation/policy`: Supports `auto_forward_card_testing_signals` and `auto_protect_merchant_gateways` toggles.
- Prometheus metric: `fraud_automation_bridge_card_testing_correlations_total`.

### Promo, Referral & Loyalty Points Abuse Defense (Phase 61)

```bash
# Evaluate a promo, referral, or loyalty points redemption event
fraud-detect promo-abuse-evaluate \
  --account acct_promo_1 \
  --event-type referral_claim \
  --value 75.0 \
  --referrer acct_promo_1 \
  --device dev_farm_1 \
  --format table

# Resolve an active loyalty wallet freeze (released or confirmed_abuse_forfeited)
fraud-detect promo-abuse-freeze-resolve \
  --freeze-id lwf_1234567890ab \
  --outcome confirmed_abuse_forfeited \
  --note "Confirmed self-referral ring" \
  --format table

# View promo/loyalty abuse defense summary
fraud-detect promo-abuse-summary --format table
```

FastAPI Promo, Referral & Loyalty Abuse Defense REST endpoints:
- `POST /v1/promo-abuse/evaluate`: Evaluate a promo/coupon redemption, referral claim, or loyalty burn event and automatically freeze wallets on high/critical risk.
- `GET /v1/promo-abuse/assessments`: List promo-abuse risk assessments with optional `?tenant_id=` and `?risk_level=` filters.
- `GET /v1/promo-abuse/assessments/{assessment_id}`: Retrieve a specific promo-abuse assessment and its triggered signals.
- `GET /v1/promo-abuse/freezes`: List active or resolved loyalty wallet freezes.
- `POST /v1/promo-abuse/freezes/{freeze_id}/resolve`: Resolve an active wallet freeze (`released` or `confirmed_abuse_forfeited`) with an audit note.
- `GET /v1/promo-abuse/metrics`: Inspect operational promo-abuse counts, protected value, and wallet freeze statuses.
- Prometheus metrics: `fraud_promo_abuse_evaluations_total`, `fraud_promo_abuse_signals_total`, `fraud_promo_abuse_freezes_total`.

### Promo/Loyalty Abuse ↔ First-Party & SOAR Bridge Correlation (Phase 62)

```bash
# Correlate a promo/loyalty abuse ring with wallet freeze, Orchestrator, and SOAR
fraud-detect automation-correlate-promo-abuse \
  --account acct_promo_1 \
  --code WELCOME50 \
  --value 50.0 \
  --score 0.91 \
  --format table

# View bridge summary including Promo Abuse correlations
fraud-detect automation-summary --format table
```

FastAPI & EventBus Promo/Loyalty Abuse Bridge Correlation additions:
- `POST /v1/automation/correlate-promo-abuse`: Correlate promo/loyalty abuse with protective wallet freeze, `UnifiedRiskOrchestrator` (`PROMO_ABUSE_TO_FIRST_PARTY_RING`), and `SoarEngine`.
- `POST /v1/automation/policy`: Supports `auto_forward_promo_abuse_signals` and `auto_freeze_promo_wallets` toggles.
- Prometheus metric: `fraud_automation_bridge_promo_abuse_correlations_total`.

### BNPL & Installment Stacking / First-Payment Default Defense (Phase 63)

```bash
# Evaluate a BNPL installment checkout application
fraud-detect bnpl-evaluate \
  --borrower bor_101 \
  --merchant merch_elec_1 \
  --amount 850.0 \
  --category electronics \
  --account-age-hours 5.0 \
  --format table

# Resolve an active installment plan hold (released or confirmed_fpd_cancelled)
fraud-detect bnpl-hold-resolve \
  --hold-id bph_1234567890ab \
  --outcome confirmed_fpd_cancelled \
  --note "Confirmed synthetic FPD borrower" \
  --format table

# View BNPL stacking & FPD defense summary
fraud-detect bnpl-summary --format table
```

FastAPI BNPL & FPD Defense REST endpoints:
- `POST /v1/bnpl/evaluate`: Evaluate a BNPL application and automatically place installment plan holds on high/critical stacking or FPD risk.
- `GET /v1/bnpl/assessments`: List BNPL risk assessments with optional `?tenant_id=`, `?borrower_id=`, and `?risk_level=` filters.
- `GET /v1/bnpl/assessments/{assessment_id}`: Retrieve a specific BNPL assessment and its triggered signals.
- `GET /v1/bnpl/holds`: List active or resolved installment plan holds.
- `POST /v1/bnpl/holds/{hold_id}/resolve`: Resolve an active hold (`released` or `confirmed_fpd_cancelled`) with an audit note and automatic FPD marker registration.
- `GET /v1/bnpl/metrics`: Inspect operational BNPL counts, protected principal, and hold statuses.
- Prometheus metrics: `fraud_bnpl_evaluations_total`, `fraud_bnpl_signals_total`, `fraud_bnpl_holds_total`.

### BNPL Installment Stacking & FPD ↔ Synthetic Identity & SOAR Bridge Correlation (Phase 64)

```bash
# Correlate a BNPL stacking/FPD ring with installment hold, Orchestrator, and SOAR
fraud-detect automation-correlate-bnpl \
  --borrower bor_101 \
  --merchant merch_elec_1 \
  --principal 1500.0 \
  --score 0.92 \
  --format table

# View bridge summary including BNPL correlations
fraud-detect automation-summary --format table
```

FastAPI BNPL Bridge Correlation REST endpoint:
- `POST /v1/automation/correlate-bnpl`: Correlate a BNPL installment stacking or FPD ring with protective `InstallmentPlanHold`, `UnifiedRiskOrchestrator` (`BNPL_STACKING_TO_SYNTHETIC_FPD_RING`), and `SoarEngine` containment playbooks.
- `POST /v1/automation/policy`: Supports `auto_forward_bnpl_signals` and `auto_hold_bnpl_plans` runtime policy toggles.
- Prometheus metric: `fraud_automation_bridge_bnpl_correlations_total`.

### Gift Card, Stored-Value & Prepaid Cash-Out Fraud Defense (Phase 65)

```bash
# Evaluate a gift-card purchase, reload, balance check, transfer, or redemption
fraud-detect gift-card-evaluate \
  --account acct_101 \
  --card gc_909 \
  --merchant merch_gc_1 \
  --amount 500.0 \
  --purchaser-email buyer@good.org \
  --recipient-email drain@burner.xyz \
  --account-age-hours 2.0 \
  --format table

# Resolve an active gift-card freeze (released or confirmed_fraud_revoked)
fraud-detect gift-card-freeze-resolve \
  --freeze-id gcf_1234567890ab \
  --outcome confirmed_fraud_revoked \
  --note "Confirmed gift-card laundering" \
  --format table

# View gift-card & stored-value defense summary
fraud-detect gift-card-summary --format table
```

FastAPI Gift-Card Fraud Defense REST endpoints:
- `POST /v1/gift-cards/evaluate`: Evaluate a gift-card/stored-value event and automatically freeze cards on high/critical laundering, enumeration, or rapid cash-out risk.
- `GET /v1/gift-cards/assessments`: List gift-card fraud assessments with optional `?tenant_id=`, `?account_id=`, and `?risk_level=` filters.
- `GET /v1/gift-cards/freezes`: List active or resolved gift-card freezes.
- `POST /v1/gift-cards/freezes/{freeze_id}/resolve`: Resolve an active freeze (`released` or `confirmed_fraud_revoked`) with an audit note and automatic fraud-marker registration.
- `GET /v1/gift-cards/metrics`: Inspect operational gift-card counts, protected amount, and freeze statuses.
- Prometheus metrics: `fraud_gift_card_evaluations_total`, `fraud_gift_card_signals_total`, `fraud_gift_card_freezes_total`.

### Gift Card & Stored-Value ↔ Mule / AML & SOAR Bridge Correlation (Phase 66)

```bash
# Correlate gift-card cash-out risk with protective card freeze, Orchestrator, and SOAR
fraud-detect automation-correlate-gift-card \
  --account acct_gc_101 \
  --card card_gc_909 \
  --merchant merch_egift_1 \
  --amount 1200.0 \
  --score 0.91 \
  --format table

# View cross-engine automation bridge summary (includes Gift Card Corr.)
fraud-detect automation-summary --format table
```

FastAPI Gift-Card Bridge Correlation REST endpoint:
- `POST /v1/automation/correlate-gift-card`: Correlate gift-card cash-out risk into a protective `GiftCardFreezeRecord`, `UnifiedRiskOrchestrator` (`GIFT_CARD_TO_MULE_CASHOUT_RING`) assessment, and `SoarEngine` containment playbook.
- Policy toggles on `POST /v1/automation/policy`: `auto_forward_gift_card_signals`, `auto_freeze_gift_cards`.
- Prometheus metric: `fraud_automation_bridge_gift_card_correlations_total`.

### Refund, Return & Credit-Voucher Fraud Defense (Phase 67)

```bash
# Evaluate a refund, return, or credit-voucher event for abuse and collusion
fraud-detect refund-evaluate \
  --account acct_rf_101 \
  --order ord_rf_909 \
  --merchant merch_retail_1 \
  --amount 250.0 \
  --purchase-amount 250.0 \
  --method different_card \
  --orig-card-fp fp_orig \
  --payout-card-fp fp_new \
  --no-receipt \
  --no-item \
  --format table

# Resolve an active refund payout hold (released or confirmed_fraud_denied)
fraud-detect refund-hold-resolve \
  --hold-id rfh_xxxxxxxxxxxx \
  --outcome confirmed_fraud_denied \
  --note "Confirmed ghost refund"

# Display refund fraud defense summary
fraud-detect refund-summary --format table
```

FastAPI Refund Fraud Defense REST endpoints:
- `POST /v1/refunds/evaluate`: Evaluate a refund/return event and place reversible holds or escalate to `CaseManager`.
- `GET /v1/refunds/assessments`: List refund fraud assessments with optional tenant/account/risk filters.
- `GET /v1/refunds/holds`: List reversible refund payout holds.
- `POST /v1/refunds/holds/{hold_id}/resolve`: Resolve an active refund payout hold.
- `GET /v1/refunds/metrics`: Return operational summary metrics.
- Prometheus metrics: `fraud_refund_evaluations_total`, `fraud_refund_signals_total`, `fraud_refund_holds_total`.

### Refund & Return ↔ First-Party / Merchant / ATO Bridge Correlation (Phase 68)

```bash
# Correlate refund abuse risk with protective refund hold, Orchestrator, and SOAR
fraud-detect automation-correlate-refund \
  --account acct_rf_101 \
  --order ord_rf_909 \
  --merchant merch_retail_1 \
  --amount 320.0 \
  --score 0.91 \
  --format table

# View cross-engine automation bridge summary (includes Refund Corr.)
fraud-detect automation-summary --format table
```

FastAPI Refund Bridge Correlation REST endpoint:
- `POST /v1/automation/correlate-refund`: Correlate refund abuse risk into a protective `RefundHoldRecord`, `UnifiedRiskOrchestrator` (`REFUND_TO_FIRST_PARTY_ABUSE_RING`) assessment, and `SoarEngine` containment playbook.
- Policy toggles on `POST /v1/automation/policy`: `auto_forward_refund_signals`, `auto_hold_refunds`.
- Prometheus metric: `fraud_automation_bridge_refund_correlations_total`.

### Subscription, Free-Trial & Recurring Billing Abuse Defense (Phase 69)

```bash
# Evaluate a subscription or free-trial signup/rebill event
fraud-detect subscription-evaluate \
  --account acct_sub_101 \
  --subscription sub_909 \
  --merchant merch_saas_1 \
  --amount 99.0 \
  --virtual-card \
  --prior-abuse \
  --format table

# Resolve an active subscription freeze (released or confirmed_abuse_revoked)
fraud-detect subscription-freeze-resolve \
  --freeze-id subf_xxxxxxxxxxxx \
  --outcome confirmed_abuse_revoked \
  --note "Trial farm confirmed"

# Display subscription abuse defense summary
fraud-detect subscription-summary --format table
```

FastAPI Subscription Abuse Defense REST endpoints:
- `POST /v1/subscriptions/evaluate`: Evaluate a subscription/trial event and place reversible freezes or escalate to `CaseManager`.
- `GET /v1/subscriptions/assessments`: List subscription abuse assessments with optional filters.
- `GET /v1/subscriptions/freezes`: List reversible subscription freezes.
- `POST /v1/subscriptions/freezes/{freeze_id}/resolve`: Resolve an active subscription freeze.
- `GET /v1/subscriptions/metrics`: Return operational summary metrics.
- Prometheus metrics: `fraud_subscription_evaluations_total`, `fraud_subscription_signals_total`, `fraud_subscription_freezes_total`.

## Reference label-delay analysis


Chargeback and fraud labels often arrive days or weeks after the transaction
date. If a hold-out evaluation uses a naive random split, late-arriving labels
can silently leak into the training set, inflating performance estimates.
A sound evaluation must respect label availability timing:

1. Define a maximum label delay (e.g., 60 days) from domain knowledge.
2. When assembling the evaluation window, exclude transactions within
   that delay from the test set, or accept that their labels are unreliable.
3. In temporal splits, ensure the gap between the validation cutoff and
   the test start exceeds the maximum label delay.

The `stability` and `rolling` commands help quantify how much performance
fluctuates across time windows, which is the practical symptom of label
delay bias.

## Development

Run the same gates used in CI:

```bash
python -m ruff format --check src tests
python -m ruff check src tests
python -m mypy src
python -m pip_audit --skip-editable
python -m pytest --cov=fraud_detection --cov-report=term-missing
python -m build
python -m twine check dist/*
```

Project layout:

```text
src/fraud_detection/
├── api.py            # versioned online prediction service, circuit breakers, and traffic shadowing
├── ato.py            # account takeover detection, credential stuffing defense, and identity session anomalies
├── audit.py          # structured JSONL audit logs with Luhn PAN redaction and log replay
├── cases.py          # fraud case management, SLA tracking, and dispute evidence packaging
├── chargeback.py     # card scheme dispute ingestion, reason code taxonomy, and automated representment
├── challenge.py      # step-up authentication, 3DS challenge orchestration, and token verification
├── cli.py            # training, comparison, surveillance, profiling, simulation, and serving CLI
├── data.py           # ingestion, schema validation, and synthetic data
├── device.py         # adaptive browser/device fingerprinting, simhash clustering, and bot detection
├── drift.py          # multi-window drift surveillance and streaming quantile profiler

├── edge.py           # dependency-light quantized logistic runtime
├── evaluation.py     # threshold tuning, imbalance-aware metrics, and calibration reports
├── explanations.py   # isolated explanation provider protocols and cost controls
├── features.py       # feature store contracts, point-in-time join, and skew surveillance
├── feedback.py       # delayed ground truth ingestion, label maturation modeling, and retraining triggers
├── geolocation.py    # real-time geographic anomaly detection, speed-of-travel velocity, and IP geocoding
├── graph.py          # real-time bipartite entity link analysis, fraud ring detection, and risk diffusion
├── merchant.py       # real-time merchant & MCC risk profiling, Empirical Bayes smoothing, and bust-out detection
├── model.py          # training, model card, inference, and cryptographic attestation
├── pipeline.py       # decision graph execution, stage circuit breakers, and chaos simulation
├── recalibration.py  # ECE diagnostics, reliability curves, and post-hoc recalibration
├── reporting.py      # self-contained HTML compliance report rendering
├── routing.py        # champion/challenger multi-model routing and canary governance
├── rules.py          # declarative rule engine and expert override policies
├── signing.py        # Ed25519 signing and trusted public-key verification
├── telemetry.py      # trace propagation and optional OTLP export
├── tenant.py         # multi-tenant policy partitioning, dynamic rule federation, and account isolation
├── trust.py          # rotating trust bundles and deployment admission
└── velocity.py       # sliding-window behavioral aggregations and feature enrichment
tests/                # unit, integration, CLI, and API tests
```

## Responsible use and limitations

This is a reference implementation, not an autonomous financial decision-maker.
Real deployments need representative temporal data, validated business-cost inputs,
monitoring for data/concept drift, ongoing calibration analysis, access controls, audit
logging, incident response, and human review for consequential decisions.

The anonymized public dataset does not represent every geography, merchant type,
attack pattern, or future fraud strategy. A good holdout score does not prove
production performance.

Joblib uses Python pickle semantics and can execute code during loading. **Only load
model artifacts produced by a trusted training process.**

## Roadmap

See [ROADMAP.md](ROADMAP.md) for what's planned beyond `v0.1.0`, including the
release-engineering status and the maintainer-only PyPI publisher setup.

## License

Released under the [MIT License](LICENSE).
