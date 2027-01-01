# Roadmap

This is a living plan for where the project goes after `v0.1.0`. It exists
because "reference implementation" is not a finished state — it is a starting
point that [Responsible use and limitations](README.md#responsible-use-and-limitations)
already names honestly: representative temporal data, validated business-cost
inputs, ongoing calibration analysis, and monitoring for drift are all things
a real deployment needs beyond what ships here today.

Each phase is scoped to stay inside this project's actual mission — a
reproducible, leakage-safe reference implementation and its tooling — not a
general-purpose production security stack. Authentication, rate limiting, and
network isolation remain the deploying operator's responsibility, as
[SECURITY.md](SECURITY.md) already states; where this roadmap touches that
territory, it is to ship an optional, clearly-labeled reference pattern, not a
replacement for a real gateway.

Status legend: `Proposed` (not started), `In progress`, `Done`.

## Current state

The project is a production-grade reference implementation with the implementation work in
Phases 2 through 35 complete. Phase 1's workflows are in place, but the first
real PyPI release still requires maintainer-side trusted-publisher setup. The
shipped system covers leakage-safe training, multiple calibrated estimators,
threshold and calibration analysis, label-delay temporal gaps, drift surveillance,
promotion evidence, artifact integrity and lineage validation, signed release
artifacts and rotation-aware admission, online scoring, structured audit event
export, an isolated explanation provider boundary with deterministic fallback,
persisted lineage, HTML compliance reports, historical audit log replay, degraded
serving fallback guardrails, an automated champion-challenger retraining pipeline,
edge runtime export, distributed telemetry, continuous operational
surveillance, an operational serving contract with liveness/readiness probes,
deployable reference middleware, an optional scoring concurrency cap, synchronized
circuit-breaker safety, detached traffic shadowing, honest schema error responses,
bounded operational metrics, declarative rule sets with priority overrides,
sliding-window velocity behavioral profiles, post-hoc probability recalibration
(Platt, isotonic, temperature scaling) with calibration drift surveillance,
champion/challenger multi-model routing with deterministic entity stickiness and
automated canary divergence safeguards, feature store integration with
point-in-time time-travel as-of joins and training-serving skew surveillance,
real-time streaming decision graph DAG pipelines with topological wave scheduling,
deterministic stage node caching with speculative asynchronous model inference,
dynamic decision graph replay with counterfactual policy optimization,
per-stage circuit breakers with zero-latency fast-fail isolation, deterministic
chaos fault injection, and delayed feedback ingestion with empirical label maturation
curve modeling, realized performance and financial cost surveillance, automated
retraining triggers, automated closed-loop champion-challenger retraining with multi-dimensional
candidate verification safety gating, cryptographic attestation signing, zero-downtime safe
canary promotion (Phase 37), real-time streaming bipartite entity link analysis,
Personalized PageRank risk diffusion, automated fraud ring and card-testing botnet detection,
and graph feature aggregation (Phase 38), real-time geographic geolocation anomaly detection,
velocity speed-of-travel calculations, and in-process IP geocoding (Phase 39), adaptive
device and browser fingerprinting with anomaly clustering (Phase 40), real-time merchant
and MCC risk profiling, chargeback surveillance, and bust-out anomaly detection (Phase 41),
and multi-tenant policy partitioning, dynamic rule federation, and account isolation (Phase 42),
and account takeover (ATO) detection, credential stuffing defense, and identity session anomaly scoring (Phase 47),
anti-money laundering transaction monitoring, structuring/smurfing detection, and regulatory SAR engine (Phase 48),
and synthetic identity fraud (SIF) detection, PII inconsistency, and identity verification engine (Phase 49),
and money mule account & rapid fund exfiltration detection engine (Phase 50),
and first-party fraud, refund abuse & friendly fraud detection engine (Phase 51).

## Phase 1 — Distribution

The package already builds cleanly and passes `twine check` in CI. Nothing
publishes it anywhere yet.

- **Automated PyPI publishing on release** (`In progress`) — a GitHub Actions
  workflow triggered by publishing a GitHub Release, using PyPI's trusted
  publishing (OIDC) so no long-lived API token has to live in repository
  secrets. Requires the maintainer to link the trusted publisher on pypi.org
  before it can actually run; see the workflow file for the exact steps.
- **TestPyPI dry run** (`Done`) — publish to TestPyPI on every push to
  `main` so a metadata or packaging regression is visible before it ever
  reaches a real release.

## Phase 2 — Model flexibility

The trained model is a class-balanced logistic regression by design — an
honest, interpretable baseline. That should stay the default, but power users
training on their own data may want more expressive options.

- **Opt-in alternative estimators** (`Done`) — `--estimator random_forest`
  and `--estimator hist_gradient_boosting` alongside the default logistic
  regression, sharing the same leakage-safe split, calibration, and
  threshold-selection pipeline. `explain` reports native feature importances
  for random forest, and deterministic training-data permutation importance
  (new `permutation_importance` method label) for histogram gradient boosting,
  which exposes no native importances in the pinned scikit-learn runtime.
- **Model comparison** (`Done`) — `compare` trains every requested estimator
  against the same split and reports validation and test metrics side by
  side, so a choice between estimators is evidence-based rather than a single
  trained artifact taken on faith.
- **Hyperparameter comparison within one estimator** (`Done`) — `compare`
  accepts `--param-name`/`--param-values` to sweep one hyperparameter for a
  single estimator on the same split (e.g. `--estimator random_forest
  --param-name n_estimators --param-values 50,100,200`). Sweepable parameters
  are allow-listed per estimator and validated before training, and every
  swept parameter is also settable on `train`, so a sweep winner can be
  reproduced in a real artifact.

## Phase 3 — Explainability and observability depth

`explain` already reports global, standardized feature effects. Two natural
extensions:

- **Per-transaction local explanation** (`Done`) — extend `predict` (CLI
  and API) with an optional per-transaction contribution breakdown, so a
  flagged transaction's score is traceable to specific feature values, not
  just the global ranking. The CLI uses `--explain` flag; the API accepts
  `"explain": true` in the request body. Contributions are included in the
  output CSV (`contrib_<feature>` columns) or as `contributions` in each
  prediction object.
- **Prometheus-compatible metrics endpoint** (`Done`) — `GET /metrics` reports
  request counts, request duration, and scored-transaction decision counts,
  built from data the existing request-logging middleware already computed.
  Each app instance owns an isolated registry rather than sharing
  `prometheus_client`'s global default, which would otherwise raise on the
  second `create_app()` call in the same process.

## Phase 4 — Optional reference hardening patterns

Explicitly optional and off by default. SECURITY.md is correct that a
production operator owns authentication and rate limiting; these exist so
someone standing this project up has a documented, tested starting point
instead of building it from nothing.

- **Optional API key middleware** (`Done`) — a reference implementation,
  disabled unless configured, documented as defense in depth rather than a
  substitute for a real authentication layer. Enabled via `api_keys` parameter
  in `create_app()`. Validates the `X-API-Key` header.
- **Optional rate-limiting middleware** (`Done`) — same framing as above,
  for request-rate limiting ahead of the existing body-size limit. Enabled via
  `rate_limit_requests` and `rate_limit_window_seconds` parameters in
  `create_app()`. Uses a fixed-window in-memory algorithm keyed by client IP.

## Phase 5 — Calibration and operations depth (next)

Scoped, proposed next steps that stay inside the reference-implementation
mission:

- **Calibration analysis report** (`Done`) — a `calibration` command reporting
  reliability bins plus a Brier-score decomposition for held-out labeled data,
  so operators can judge whether predicted probabilities mean what they say
  before wiring them to thresholds.
- **Drift-alert thresholds in the model card** (`Done`) — the PSI
  warning/drift cutoffs travel in `drift_thresholds` next to the reference
  profile, and drift reports honor (and echo) them instead of hardcoding
  `0.10`/`0.25` in two places.
- **Serving latency benchmark** (`Done`) — an offline `benchmark` command
  that times batch scoring for representative batch sizes and reports
  throughput, giving operators evidence for capacity planning without touching
  production traffic.
- **First PyPI release** (`In progress`) — the TestPyPI dry run is live and a
  release checklist is documented in `CONTRIBUTING.md`; remaining is a
  maintainer action: link the trusted publisher on pypi.org (see Phase 1),
  then cut the first real release once the dry-run workflow is green.

## Phase 6 — Evaluation rigor and serving polish

- **Repeated-seed stability report** (`Done`) — a `stability` command that
  repeats training with successive seeds and reports mean/standard-deviation
  per test metric, so split luck is visible before trusting one `train` run.
- **Rate-limit client headers** (`Done`) — `Retry-After`, `X-RateLimit-Limit`,
  and `X-RateLimit-Remaining` on `429` responses (plus limit/remaining on
  allowed responses) so clients can back off before hitting the cap.
- **Threshold tradeoff report** (`Done`) — a `thresholds` command scoring
  candidate thresholds on held-out labeled data, reporting precision/recall/F1
  and expected cost per candidate next to the model's tuned operating point,
  with costs defaulting to the training policy.
- **Artifact retention policy** (`Done`) — documented in the README: keep the
  serving artifact plus the two most recent predecessors so `compare`,
  `stability`, and `drift` stay reproducible.

## Phase 7 — Decision-policy flexibility

- **Predict-time threshold override** (`Done`) — an opt-in `--threshold`
  flag on `predict` (and matching API field) for audit and backtest scenarios,
  recorded next to the tuned `model_threshold` in the CLI summary and API
  response so the two are never confused.
- **Cost-policy presets** (`Done`) — a named cost policy (`--cost-policy`)
  recorded as a `cost_policy` block in the model card, so `train`, `compare`,
  `stability`, and `thresholds` can reference one shared business-cost
  definition instead of repeating raw weights. Ad-hoc overrides are labeled
  `"custom"` in reports.

## Phase 8 — Operations runbook and temporal rigor

- **Retraining runbook** (`Done`) — documented in the README: drift and
  calibration triggers, the promotion checklist (`compare` → `stability` or
  `rolling` → `calibration` → `thresholds` → `benchmark`), and rollback to
  retained artifacts.
- **Rolling-origin temporal evaluation** (`Done`) — a `rolling` command that
  trains, tunes, and tests on expanding chronological prefixes, reporting
  metric spread across origins the way `stability` does for random splits.

## Phase 9 — Promotion evidence and surveillance

- **Promotion bundle** (`Done`) — a `promote` command assembling the
  `calibration`, `thresholds`, `drift`, and `benchmark` evidence plus the
  model card summary into a single reviewable JSON document, matching the
  runbook's promotion checklist. Built on shared payload builders so the
  bundle and the standalone commands cannot drift apart.
- **Drift surveillance exit codes** (`Done`) — an opt-in `drift --fail-on`
  flag returning exit status 1 when the overall status reaches `warning` or
  `drifted`, for cron and scheduled-job alerting without parsing JSON (the
  report is still printed first).

## Phase 10 — Release hardening

- **Release SBOM** (`Done`) — the publish workflow installs the built wheel,
  inventories the shipping environment with `cyclonedx-bom`, and uploads the
  validated CycloneDX SBOM as a workflow artifact; the TestPyPI dry run
  exercises the same mechanism on every push so tool drift surfaces early.
- **Signed container images** (`Done`) — the release workflow publishes the
  API image to GHCR and signs it keylessly with Sigstore/cosign (no stored
  keys; least-privilege job permissions), with README verification
  instructions. Like every release-gated workflow here, the first real
  release exercises it.

## Phase 11 — Serving and data frontiers

- **Streaming prediction endpoint** (`Done`) — a single-transaction `POST /v1/score`
  route alongside the batch endpoint, returning the applied threshold, the
  model's tuned threshold, and the per-transaction prediction with optional
  explanations. Shares the scoring helper with the batch endpoint so both
  paths stay consistent.
- **Reference label-delay analysis** (`Done`) — documented in the README: how
  to reason about chargeback label delays when assembling held-out evaluation
  sets, since fraud labels arrive late and naive random splits overstate
  quality. The `stability` and `rolling` commands help quantify how much
  performance fluctuates across time windows.

## Phase 12 — Prompt engineering and governance

- **Per-transaction natural-language explanations** (`Done`) — `predict` and
  the API accept the historical `--explain-llm`/`explain_llm` flag and render a
  deterministic, offline rationale from local model contributions, citing the
  top contributing features and their direction. The response records the
  applied threshold and remains auditable without an external provider.
- **Model card drift alerts** (`Done`) — extend `drift` with an optional
  `--fail-on warning|drifted` flag and Slack/PagerDuty webhook options. Alerts
  include the top drifted features and their PSI values; deployment-specific
  minimum-feature policies remain an operator concern.

## Phase 13 — Model governance and compliance

- **Model versioning and lineage** (`Done`) — newly trained artifacts persist
  SHA-256 dataset and configuration fingerprints, package version, a combined
  content hash, and best-effort Git commit/origin provenance from CLI training.
  The `model-card` command exposes compact and verbose views while preserving
  loading compatibility for older artifacts.
- **Automated compliance reporting** (`Done`) — `compliance` renders a
  self-contained, escaped HTML report from a `promote` bundle, with optional
  stability evidence and artifact manifest hashes. It records evidence and
  explicitly does not make an automated promotion decision.

## Phase 14 — Evaluation realism and operational integration

The next phase closes the remaining gap between this reference workflow
and a deployment team's data/operations process without turning the project
into a general-purpose platform:

- **Label-delay-aware temporal gaps** (`Done`) — add a configured gap
  between training, validation, and test windows so chargeback latency is
  enforced by the split implementation rather than documented only in the
  runbook.
- **Artifact lineage validation command** (`Done`) — add a read-only
  validator that checks artifact integrity, runtime compatibility, lineage
  completeness, and report compatibility before a deployment job consumes an
  artifact.
- **Structured audit event export** (`Done`) — provide an opt-in JSONL
  sink for scoring and promotion events with redaction guarantees, leaving
  durable storage, retention, and access control to the deploying operator.
- **Optional explanation provider interface** (`Done`) — if external
  language models are added, isolate them behind an explicit provider boundary
  with timeouts, redaction, cost controls, and a deterministic fallback; the
  current offline template remains the default.

## Phase 15 — Continuous Surveillance, Audit Replay, and Serving Guardrails

This phase strengthens operational reliability, auditability, and automated model lifecycles:

- **Audit log replay and divergence backtesting** (`Done`) — a `replay-audit`
  command and replay engine to stream historical JSONL scoring audit logs through a
  model, reporting decision flips, score divergence rates, and maximum discrepancy metrics.
- **Serving guardrails and degraded-state fallback** (`Done`) — resilient runtime
  fallback policies (rule-based heuristic or constant-score fallback) in the FastAPI serving
  layer when estimators encounter runtime exceptions or when degraded operations are signaled.
- **Automated champion-challenger retraining pipeline** (`Done`) — a `retrain`
  command that ingests fresh labeled transactions with temporal gaps, trains a challenger,
  evaluates both champion and challenger on identical held-out test data, and assesses
  metric improvements against strict promotion guardrails.
- **Machine-readable lineage attestation export** (`Done`) — extend
  `validate-artifact` with `--attestation-output` to emit cryptographically verifiable,
  tamper-evident JSON attestation manifests for CI/CD gates and deployment admission controllers.

## Phase 16 — Dual-Window Streaming Surveillance, Traffic Shadowing, and Operational Circuit Breakers (Done)

This phase strengthens online operational safety, real-time diagnostic surveillance, and canary shadowing:

- **Dual-window streaming drift surveillance** (`Done`) — an `assess_multi_window_drift()`
  engine and `multi-window-drift` CLI command that computes short-window PSI (recent transactions)
  and long-window PSI against reference profiles, calculating drift velocity and acceleration to
  catch sudden distribution shocks before aggregate batch metrics trip.
- **Traffic shadowing & latency circuit breaker in FastAPI serving** (`Done`) — asynchronous
  challenger traffic shadowing via `shadow_model_path` without adding latency to primary response
  paths, paired with an automated `CircuitBreaker` that tracks consecutive failures and latency SLA
  breaches, automatically tripping to safe fallback modes (`constant` or `rule`) when models degrade.
- **Streaming distribution and quantile profiler** (`Done`) — an incremental
  `StreamingProfile` class and `stream-profile` CLI command to update reference profile bins and
  distribution statistics online from streaming CSV batches or JSONL audit logs without keeping
  historical transactions in memory.
- **Surveillance simulation and chaos harness** (`Done`) — a `simulate-drift` CLI command
  to inject synthetic distribution shifts (mean offsets, variance scaling, anomaly spikes) into
  validation datasets to test alerting webhooks, fallback behavior, and circuit breakers in staging.

## Phase 17 — Edge Runtime Optimization and Distributed Telemetry (Done)

### Objective

Make a validated model usable at constrained edge boundaries and make online
requests traceable across gateway and scoring services without imposing a new
mandatory runtime dependency or changing the default serving path.

### Scope

- **Quantized and pruned edge runtime export** — add an `export-edge` command
  and versioned JSON runtime format for the supported logistic-regression
  artifact contract. The format stores int8 weights, a quantization scale,
  optional coefficient pruning, the feature schema, scaler statistics, and
  decision threshold. A small runtime scorer validates the format without
  importing scikit-learn and reports source-model agreement when validation
  data is supplied.
- **Distributed OTLP trace propagation** — add W3C `traceparent` parsing and
  response propagation plus optional OTLP/HTTP span export for API request
  lifecycles. Export is disabled by default, injectable for tests, and must
  never make scoring fail when a collector is unavailable.
- **Integration and documentation** — expose configuration through
  `create_app`, `serve`, and environment variables; document the edge format,
  approximation limits, trace configuration, collector expectations, and
  security boundaries.

### Acceptance criteria

- `export-edge` rejects unsupported estimator/calibration contracts with an
  actionable error and produces a schema-versioned artifact for supported
  logistic models.
- The edge runtime validates schemas, scores finite numeric records, applies
  the persisted threshold, and records quantization/pruning metadata.
- Export can measure maximum and mean probability error against supplied
  validation data and refuses output when the configured error tolerance is
  exceeded.
- Valid incoming `traceparent` headers are continued, invalid headers create a
  fresh trace, and responses return a valid trace context.
- Optional OTLP export emits request spans with timing, route, status, and
  model attributes; exporter/network failures are isolated from requests.
- Focused unit/API/CLI tests cover success, unsupported contracts, malformed
  edge artifacts, trace propagation, exporter payloads, and collector failure.
- Full project quality gates, package build, documentation, and roadmap status
  are updated before the phase is marked `Done`.

### Explicit exclusions

This phase does not add ONNX/TensorFlow Lite conversion, automatic model
architecture rewriting, a mandatory OpenTelemetry SDK, a collector deployment,
or durable trace storage. Those require deployment-specific runtime and
infrastructure decisions and remain later work.

### Delivery record

- Delivered `fraud-detect export-edge`, the schema-versioned dependency-light int8
  runtime, source-model validation error reporting, pruning metadata, and strict
  contract rejection for calibrated and tree artifacts.
- Delivered W3C `traceparent` continuation/fresh-trace behavior, response headers,
  injectable exporters, optional asynchronous OTLP/HTTP JSON spans, `create_app`
  configuration, `serve` options, and environment configuration.
- Added focused edge, telemetry, API, and CLI tests covering success, malformed
  artifacts, unsupported contracts, schema failures, trace payloads, propagation,
  and collector failure isolation.
- Updated `README.md`, `ARCHITECTURE.md`, and `CHANGELOG.md` with usage, limits,
  security boundaries, and deployment expectations.
- Final validation: 451 tests passed with 97.90% branch coverage; Ruff formatting
  and linting passed; strict mypy passed; package build and Twine metadata checks
  passed; isolated project dependency audit passed after upgrading the audit
  environment's pip to 26.2.1.
- Docker validation could not run in this Windows environment because the Docker
  executable is unavailable; CI remains responsible for Compose, image, and
  container smoke validation.

## Phase 18 — Artifact Trust and Deployment Admission (Done)

### Objective

Turn the existing integrity and validation reports into verifiable deployment
evidence. Operators must be able to sign a validated artifact attestation with
an Ed25519 key, verify it against an independently trusted public key, and use
that result as an explicit admission decision without changing model scoring.

### Scope

- **Signing primitive** — add a small PyNaCl-backed Ed25519 boundary with
  self-describing PEM key loading, raw public-key encoding, canonical JSON
  signing, and actionable failures. Private keys are accepted only as explicit
  signing inputs and are never written into artifacts or logs.
- **Attestation signatures** — extend the existing digest attestation with a
  versioned signature envelope covering the complete digest-bearing payload,
  while preserving verification of unsigned legacy attestations.
- **CLI workflows** — add `generate-signing-key` for controlled keypair
  creation, add signing options to `validate-artifact`, and add
  `verify-attestation` with required public-key and passed-status checks for
  deployment admission.
- **Deployment guidance** — document key custody, rotation, public-key pinning,
  CI admission behavior, failure modes, and the distinction between artifact
  integrity hashes and authenticity signatures.

### Acceptance criteria

- Ed25519 keypairs can be generated into caller-selected files with overwrite
  protection and never expose private key material in command output.
- A valid strict artifact validation can emit a signed attestation whose
  signature covers the canonical payload and whose embedded public key is
  independently checkable.
- Signature verification rejects modified payloads, wrong public keys,
  malformed envelopes, unsupported algorithms, and unsigned attestations when
  `--require-signature` is supplied.
- `verify-attestation` exits non-zero for failed validation status, invalid
  digest, invalid signature, or an untrusted public key, and emits a concise
  machine-readable result.
- Existing unsigned attestation verification and all model/API/edge behavior
  remain backward compatible.
- Focused unit/CLI tests cover key generation, permissions-safe output,
  canonical signing, tampering, wrong-key rejection, legacy compatibility, and
  admission exit codes.
- README, SECURITY, ARCHITECTURE, CHANGELOG, and this roadmap document the
  trust model and deployment workflow.
- Full quality gates, package build, dependency audit, and available smoke
  checks pass before this phase is marked `Done`.

### Explicit exclusions

This phase does not provide a hosted key-management service, automatic key
rotation, remote signature transparency logs, hardware-backed signing, or
automatic deployment orchestration. Operators remain responsible for protecting
private keys, distributing and pinning public keys, and integrating the CLI
admission result into their deployment system.

### Delivery record

- Added PyNaCl-backed Ed25519 key generation, PEM loading, canonical JSON
  signing, trusted public-key matching, and actionable verification failures.
- Extended validation attestations with an optional signature envelope while
  preserving digest verification for unsigned legacy attestations.
- Added `generate-signing-key`, signed `validate-artifact`, and fail-closed
  `verify-attestation` CLI workflows with overwrite protection and machine-readable
  admission results.
- Added focused signing, model, and CLI tests for key generation, tampering,
  wrong keys, malformed envelopes, legacy compatibility, and admission exits.
- Updated README, SECURITY, ARCHITECTURE, and CHANGELOG with key custody,
  trust-anchor, migration, and deployment guidance.
- Final validation: 461 tests passed with 97.45% branch coverage; Ruff formatting
  and linting passed; strict mypy passed; package build and Twine checks passed;
  isolated project dependency audit passed after upgrading the temporary audit
  environment's pip to 26.2.1.
- Docker validation remains unavailable in this environment because the Docker
  executable is not installed; CI remains responsible for container smoke checks.

## Phase 19 — Key Rotation and Automated Admission Enforcement (Done)

### Objective

Make signed artifact trust operable beyond a single pinned key. Operators must
be able to introduce and revoke verification keys without rewriting attestations,
and configured API/container startup must reject an artifact before model
deserialization when its signed validation evidence is absent or untrusted.

### Scope

- **Versioned trust bundles** — add a validated JSON trust-bundle format holding
  multiple Ed25519 public keys, stable key IDs, active/revoked status, and
  rotation metadata. Add CLI workflows to create a bundle and atomically add or
  revoke keys without exposing private material.
- **Rotation-aware signatures** — include the signing key ID in new signature
  envelopes, preserve verification of Phase 18 envelopes without key IDs, and
  select the trusted bundle key by ID. Revoked, unknown, mismatched, and
  ambiguous keys must fail closed.
- **Serving admission gate** — add optional `create_app`, `serve`, and
  environment configuration for an attestation plus trust bundle. Verify the
  digest, `PASSED` status, signature, and key status before loading the model;
  reject partial configuration and startup verification failures.
- **CI and deployment integration** — add a GitHub Actions admission smoke job,
  Compose/Docker configuration examples, and operator documentation for staged
  rotation: add new key, deploy trust bundle, sign with new key, revoke old key.

### Acceptance criteria

- Trust bundles reject malformed schemas, duplicate IDs, duplicate public keys,
  invalid key material, unknown statuses, and bundles with no active key.
- A bundle can be generated, atomically rotated by adding a key, and rotated by
  revoking an existing key; output overwrite protection remains explicit.
- New attestations identify their signing key; verification accepts active bundle
  keys and rejects revoked or unknown keys, wrong embedded IDs, and Phase 18
  signature envelopes only when the required legacy single-key mode is used.
- `verify-attestation` supports either the existing single public key or a trust
  bundle and emits machine-readable key ID/status details with non-zero admission
  exits on failure.
- Configured `create_app`/`serve` startup verifies admission before model loading,
  requires attestation and trust-bundle paths together, and leaves existing
  unconfigured development behavior unchanged.
- CI executes a real generate, sign, rotate, and verify admission workflow on a
  supported Python version; Compose documents the read-only attestation and
  trust-bundle mounts.
- Focused unit/API/CLI/workflow tests cover rotation, revocation, legacy mode,
  startup failure, startup success, and model-load ordering.
- README, SECURITY, ARCHITECTURE, CHANGELOG, and roadmap progress document key
  rotation and enforcement boundaries.
- Full quality gates, package build, dependency audit, and available smoke checks
  pass before this phase is marked `Done`.

### Explicit exclusions

This phase does not implement a hosted KMS, remote trust-bundle distribution,
hardware-backed keys, transparency logs, or automatic key generation in
production deployments. Private-key custody, bundle distribution, and rotation
authorization remain operator responsibilities.

### Delivery record

- Added schema-validated, atomic Ed25519 trust bundles with stable key IDs,
  active/revoked lifecycle status, duplicate detection, and staged add/revoke
  rotation operations.
- Added key IDs to new signature envelopes while preserving the Phase 18
  single-public-key verification path; bundle verification fails closed for
  unknown, revoked, mismatched, and legacy-without-key-ID signatures.
- Added `generate-trust-bundle`, `rotate-trust-bundle`, bundle-aware
  `verify-attestation`, and startup admission enforcement before API model
  deserialization, including `serve` and environment configuration.
- Added Compose read-only mount guidance, a GitHub Actions generate/sign/rotate/
  revoke admission smoke job, and operator documentation across README,
  SECURITY, ARCHITECTURE, and CHANGELOG.
- Added trust, CLI, API, and workflow coverage for rotation, revocation, malformed
  bundles, legacy mode, startup success/failure, and model-load ordering.
- Final validation: 476 tests passed with 97.29% branch coverage; Ruff checks and
  formatting passed; strict mypy passed; package build and Twine checks passed;
  isolated project dependency audit reported no known vulnerabilities; the local
  generate/sign/rotate/revoke admission smoke sequence passed.
- Docker validation remains unavailable in this environment because the Docker
  executable is not installed; CI remains responsible for container smoke checks.

## Phase 20 — Reproducible Release Engineering (Done)

### Objective

Make the package distribution path reliable enough for every verified commit and
for the first real release. Release workflows must build the same artifacts they
publish, produce their promised SBOM, tolerate the repository's immutable
`0.1.0` development version on repeated TestPyPI runs, and prove that the wheel
works outside the source checkout.

### Scope

- **Release workflow repair** — fix the currently failing TestPyPI and release
  SBOM steps, make missing SBOM output fail clearly, and keep the TestPyPI dry run
  idempotent when an unchanged version already exists.
- **Action dependency maintenance** — consume the verified Dependabot updates for
  `actions/download-artifact` and `actions/upload-artifact`, keeping the release
  workflow on the current supported major versions.
- **Wheel installation smoke test** — install the built wheel into a clean virtual
  environment in CI, run the installed `fraud-detect --version` entry point from
  outside the repository, and fail if the package is only working because of the
  source checkout.
- **Release documentation** — align README, CONTRIBUTING, SECURITY, CHANGELOG,
  and this roadmap with the repaired workflow, SBOM location, repeat-upload
  behavior, and maintainer-only trusted-publisher setup.

### Acceptance criteria

- The TestPyPI workflow creates and validates its SBOM output before invoking the
  publisher; the release workflow applies the same guarantee and uploads a
  non-empty SBOM artifact.
- Re-running the TestPyPI workflow for an already published `0.1.0` artifact does
  not fail solely because the file exists, while new build and metadata failures
  remain fatal.
- The release workflow uses `actions/download-artifact@v8` and
  `actions/upload-artifact@v7`, and both existing Dependabot action updates are
  resolved without bypassing CI.
- CI installs the wheel into a clean environment outside the checkout and the
  installed CLI reports the package version successfully.
- Build, Twine metadata, SBOM generation, and package-install smoke behavior are
  covered by workflow checks or deterministic local equivalents.
- README, CONTRIBUTING, SECURITY, CHANGELOG, and this roadmap accurately describe
  the release path and identify trusted-publisher account linking as the only
  maintainer-side prerequisite for an external PyPI/TestPyPI upload.
- Full project quality gates pass and every implementation/documentation change is
  committed and pushed before this phase is marked `Done`.

### Explicit exclusions

This phase does not create or configure PyPI/TestPyPI accounts, trusted publishers,
GitHub environments, or release credentials. Those require maintainer ownership of
external services. It does not change the package version, publish a real release,
or introduce a dependency lockfile; dependency freshness remains Dependabot's job.

### Delivery record

- Repaired TestPyPI and release SBOM generation by creating the output directory,
  requiring a non-empty CycloneDX file, and failing before publication when the
  inventory is missing. TestPyPI repeated uploads now use `skip-existing` for the
  immutable development version.
- Updated release artifact actions to `download-artifact@v8` and
  `upload-artifact@v7`; the two superseded Dependabot PRs were resolved after the
  changes passed CI.
- Added a CI wheel-install smoke gate that builds the package, installs the wheel
  into a clean environment outside the checkout, and verifies the installed
  `fraud-detect --version` entry point against package metadata.
- Updated README, CONTRIBUTING, SECURITY, ARCHITECTURE, CHANGELOG, and the source
  module map with SBOM, repeat-upload, wheel verification, and trusted-publisher
  guidance.
- Final validation: 476 tests passed with 97.29% branch coverage; Ruff checks and
  formatting passed; strict mypy passed; package build and Twine checks passed;
  isolated project dependency audit reported no known vulnerabilities; the local
  wheel-install smoke and 133402-byte CycloneDX SBOM generation checks passed; and
  remote CI run `35804224031` passed Python 3.12/3.14 quality, admission, container,
  and wheel smoke jobs.
- The pushed TestPyPI run reached and passed build, metadata, wheel installation,
  and SBOM generation, then stopped at the external OIDC publisher with
  `invalid-publisher`; configuring the TestPyPI trusted publisher remains the
  documented maintainer-only prerequisite.

## Phase 21 — Operational Serving Contract (Done)

### Objective

Make the serving HTTP surface match what SECURITY.md, README, and container
tooling already claim. Operational probes and scrapes must work without gateway
credentials, dedicated liveness/readiness endpoints must distinguish process
health from service readiness, the optional API-key and rate-limit middleware
must be usable from `serve` and the container without Python embeds, and every
documented run command must actually work.

### Scope

- **Operational endpoint exemption** — exempt `GET /health`, `GET /metrics`,
  `GET /live`, and `GET /ready` from the optional API-key middleware and from
  per-client rate limiting so probes, scrapes, and healthchecks are never
  rejected with `401`/`429` when those defenses are enabled, matching
  [SECURITY.md](SECURITY.md)'s statement that operational endpoints are
  unauthenticated.
- **Liveness and readiness probes** — add `GET /live` (process is accepting
  requests) and `GET /ready` (model loaded and scoring path able to serve);
  readiness returns `503` when the model is absent or the circuit is open with
  `fallback_mode=raise`, and `200` with health detail otherwise (including
  degraded-but-serving states). Keep `/health` behavior for existing callers.
- **Deployable middleware configuration** — resolve optional API keys and rate
  limits from `FRAUD_API_KEYS`, `FRAUD_RATE_LIMIT_REQUESTS`, and
  `FRAUD_RATE_LIMIT_WINDOW_SECONDS`, and expose matching `serve` options, so
  container and CLI deployments can enable the reference defenses without
  calling `create_app` from Python.
- **Container and CI probes** — point the Docker `HEALTHCHECK` at readiness,
  add a Compose healthcheck, and extend the CI container smoke to verify
  liveness and readiness endpoints.
- **Run-command and documentation repair** — replace the broken
  `uvicorn fraud_detection.api:app` README example with the working factory
  invocation, and update README, SECURITY, ARCHITECTURE, CHANGELOG, and this
  roadmap for probes, exemptions, and configuration.

### Acceptance criteria

- With `api_keys` configured, unauthenticated `GET /health`, `/metrics`,
  `/live`, and `/ready` are not rejected with `401`, while `POST /v1/predict`
  without a key still returns `401`.
- With rate limiting configured, operational endpoints do not consume the
  client budget and never return `429`; scoring endpoints still return `429`
  over the limit with `Retry-After` and `X-RateLimit-*` headers.
- `GET /live` returns `200` with the service version whenever the app accepts
  requests.
- `GET /ready` returns `200` with model/health detail when scoring can proceed
  (including degraded fallback serving), and `503` when the model is missing or
  the circuit is open with `fallback_mode=raise`.
- `FRAUD_API_KEYS` and rate-limit environment variables, and the corresponding
  `serve` options, enable the middleware end to end; invalid configuration is
  rejected clearly rather than silently ignored.
- The README documents working `uvicorn --factory
  fraud_detection.api:app_from_environment` startup and the probe endpoints;
  SECURITY.md remains accurate for operational endpoint exposure.
- Docker `HEALTHCHECK` and Compose healthcheck probe readiness; CI container
  smoke verifies `/live` and `/ready`.
- Full test suite, Ruff format/check, strict mypy, package build, and Twine
  checks pass; every change is committed and pushed before the phase is marked
  `Done`.

### Explicit exclusions

This phase does not add TLS, replace the gateway with a real auth product,
publicize OpenAPI/docs endpoints, change scoring request/response contracts,
bump the package version, publish a release, or configure external publishers.
Authentication, durable rate limiting, and network isolation remain the
deploying operator's responsibility as SECURITY.md already states.

### Delivery record

- Exempted `/health`, `/metrics`, `/live`, and `/ready` from the optional
  API-key and per-client rate-limit middleware, matching SECURITY.md's statement
  that operational endpoints are unauthenticated and keeping probes/scrapes from
  receiving `401`/`429` when those defenses are enabled.
- Added `GET /live` (always `200` while serving) and `GET /ready` (`200` with
  model/health detail when scoring can proceed, `503` when the model is missing
  or the circuit is open with `fallback_mode=raise`), with OpenAPI responses and
  failure-path tests; `/health` behavior is unchanged for existing callers.
- Made the reference middleware deployable without Python embeds: API keys and
  rate limits resolve from `FRAUD_API_KEYS`, `FRAUD_RATE_LIMIT_REQUESTS`, and
  `FRAUD_RATE_LIMIT_WINDOW_SECONDS` with clear rejection of invalid values, and
  `fraud-detect serve` gained `--api-key`, `--rate-limit-requests`, and
  `--rate-limit-window-seconds` options that flow into `create_app`.
- Pointed the Docker `HEALTHCHECK` at `/ready`, added a matching Compose
  healthcheck, and extended the CI container smoke to verify `/ready`, `/live`,
  `/health`, and `/metrics`.
- Fixed the broken `uvicorn fraud_detection.api:app` README example to the
  working `uvicorn --factory fraud_detection.api:app_from_environment` form and
  updated README, SECURITY, ARCHITECTURE, and CHANGELOG for probes, exemptions,
  and configuration.
- Final validation: 492 tests passed with 97.36% branch coverage; Ruff format
  and check passed; strict mypy passed on 14 source files; package build and
  Twine checks passed; remote CI run `35953894857` succeeded. The TestPyPI dry
  run still stops only at the external trusted-publisher step (`environment`
  missing), the documented maintainer-only prerequisite.

## Phase 22 — Serving Concurrency and Credential Hardening (Done)

### Objective

Keep the async scoring service honest under load. Scoring is CPU- and
I/O-bound work that currently runs directly on the event loop inside
`async def` handlers, so one slow batch freezes probes, middleware, and every
other in-flight request. Verification of that path, add an optional reference
backpressure guard so operators can shed overload instead of queueing
unboundedly, and make API-key verification timing-safe.

### Scope

- **Event-loop offload** — execute `score_frame` (model inference, fallback,
  explanation providers) and the synchronous audit-sink emit through Starlette's
  threadpool in both `POST /v1/predict` and `POST /v1/score`, so liveness,
  readiness, health, metrics, and concurrent scoring requests stay responsive
  while a batch is in flight. Shadow evaluation stays in background tasks.
- **Timing-safe API-key verification** — replace set membership (`in`) with a
  `secrets.compare_digest` check across all configured keys without early exit,
  preserving current accept/reject semantics including missing or empty headers.
- **Optional concurrency guard** — a `max_concurrent_scoring` cap (default
  disabled), configurable through `create_app`, `FRAUD_MAX_CONCURRENT_SCORING`,
  and `fraud-detect serve --max-concurrent-scoring`. When the cap is reached,
  scoring endpoints return `503` with `Retry-After` while operational endpoints
  remain unaffected. This is defense in depth, not a substitute for gateway
  concurrency limits.
- **Documentation** — README (serving/concurrency notes and configuration),
  SECURITY (timing-safe comparison and backpressure framing), ARCHITECTURE
  (serving boundary), CHANGELOG, and this roadmap.

### Acceptance criteria

- While a scoring request is blocked in a deliberately slow model, `GET /live`
  (and `GET /ready`) complete promptly, proving scoring no longer blocks the
  event loop.
- Two scoring requests run concurrently through the threadpool (their
  slow-model sections overlap) instead of serializing on the event loop.
- API-key middleware still accepts valid keys and rejects invalid or missing
  keys; verification goes through `secrets.compare_digest` over every
  configured key.
- With `max_concurrent_scoring=1` (or `FRAUD_MAX_CONCURRENT_SCORING=1`), a
  second concurrent scoring request receives `503` with `Retry-After` while
  `/health`/`/live` still return `200`; the default configuration caps nothing
  and behaves as before.
- The cap is settable from `serve` and the environment with clear validation
  of invalid values.
- Scoring response contracts, audit event content, circuit-breaker behavior,
  and rate-limit/API-key exemptions for operational endpoints are unchanged.
- Full test suite, Ruff format/check, strict mypy, package build, and Twine
  checks pass; every change is committed and pushed before the phase is marked
  `Done`.

### Explicit exclusions

This phase does not add TLS, replace the gateway with a real auth product,
change scoring request/response schemas, introduce per-feature CPU quotas or
autoscaling, or publish a release. Gateway authentication, durable rate
limiting, and network-level concurrency limits remain the deploying
operator's responsibility as SECURITY.md already states.

### Delivery record

- Moved `score_frame` and the synchronous audit-sink `emit` off the event loop in
  `POST /v1/predict` and `POST /v1/score` via Starlette's threadpool, so probes,
  health, metrics, and concurrent scoring requests stay responsive while a batch
  is in flight; shadow evaluation still runs as a background task.
- Replaced API-key set membership with a `secrets.compare_digest` check across
  every configured key with no early exit, preserving accept/reject semantics for
  valid, invalid, missing, and empty headers, and added a test asserting the
  comparison runs once per configured key.
- Added the optional `max_concurrent_scoring` overload guard, settable through
  `create_app`, `FRAUD_MAX_CONCURRENT_SCORING`, and
  `fraud-detect serve --max-concurrent-scoring`, with clear rejection of invalid
  values. When the cap is reached, scoring endpoints return `503` with
  `Retry-After` while `/health`, `/live`, and `/ready` are unaffected; the
  default configuration caps nothing and behaves exactly as before.
- Added tests for probe responsiveness during blocked scoring, threadpool
  overlap of two concurrent scoring requests, a slow audit emit, the `503` shed
  path, environment resolution, and invalid-cap rejection.
- Documented the threadpool boundary, the timing-safe comparison, and the
  overload-shedding framing in README, SECURITY (defense in depth, not a
  substitute for gateway concurrency limits), ARCHITECTURE, and CHANGELOG.
- Final validation: 500 tests passed with 97.32% total branch coverage; Ruff
  format and check passed; strict mypy passed on 14 source files; package build
  and Twine checks passed.

## Phase 23 — Serving Correctness and Defense-in-Depth Hardening (Done)

### Objective

Make the serving surface report failures honestly and keep the optional defenses
effective under load, failure, and hostile input. An audit of the Phase 21/22
serving layer found, and reproduced against the running app, that several failure
paths currently fabricate results, hide from operators, or contradict documented
contracts:

- A request whose feature schema does not match the artifact is treated as a
  *model* failure. It records a circuit-breaker failure and, under any non-`raise`
  fallback, returns `200` with a fabricated constant score instead of `422`.
- A model that returns no probabilities raises `500` *after* the fallback block
  and records a breaker *success*, so the fallback policy is bypassed while the
  breaker looks healthy.
- Unhandled `500` responses carry no `X-Request-ID`, `X-Process-Time-Ms`, or
  `traceparent`, contradicting the README's "every HTTP response" guarantee and
  making the `request_failed` log line uncorrelatable with the client.
- Shadow evaluation runs as a `BackgroundTasks` entry, which still holds the ASGI
  request open: a 1s shadow model makes a 0s primary request take 1.017s,
  contradicting ARCHITECTURE's and README's "never blocks" / "zero impact" claims.
- Rate limiting runs inside API-key verification, so unauthenticated traffic
  (including key brute force) consumes no budget at all.
- The chaos header `X-Simulate-Degraded` is compiled in and unauthenticated: any
  client can force fallback scoring (`0.3335` model score → `0.5` fabricated) and
  there is no switch to disable it.
- Prometheus `path` labels come from the raw request path, so any client can
  create unbounded series (`/nope-<random>`), which is both a memory-growth path
  and a caller-controlled label.
- The circuit breaker is mutated from threadpool workers without a lock, an
  injected breaker's `on_trip` callback is silently replaced, and
  `latency_budget_ms` is silently dropped when a breaker instance is injected.
- `degraded_mode=True` with `fallback_mode="raise"` is a no-op that still reports
  `status: degraded` on `/health` while scoring the primary model.
- `/health` raises `500` when the model is absent while `/ready` correctly `503`s.
- The in-memory rate limiter never evicts idle client keys, so memory grows with
  the number of distinct client IPs seen for the process lifetime.

### Scope

- **Shared scoring path** — extract the duplicated `POST /v1/predict` /
  `POST /v1/score` guardrail sequence (state reads, concurrency cap, threadpool
  scoring, audit event build/emit) into one internal coroutine and share the
  health/readiness status computation, with no behavior change.
- **Caller-input errors are not model failures** — validate request features
  against the artifact schema before the circuit breaker is consulted; a
  `ModelArtifactError` caused by caller input is re-raised (existing `422`
  handler) and never records a breaker failure or activates the fallback policy.
- **Model contract violations use the fallback policy** — missing or
  length-mismatched probabilities are detected inside the guarded block, so they
  record a breaker failure and route through the configured fallback instead of
  raising `500` after the fallback decision was made.
- **Circuit-breaker hardening** — guard breaker state with a lock now that
  scoring runs concurrently, chain rather than replace a caller-supplied
  `on_trip`, honor `latency_budget_ms` with an injected breaker, and parse the
  circuit-breaker environment variables through named validation errors like
  every other resolver.
- **Honest error responses** — unhandled `500`s return a sanitized JSON body
  carrying `X-Request-ID`, `X-Process-Time-Ms`, and `traceparent`, so the
  documented correlation contract holds for failures too.
- **Chaos header opt-in** — `X-Simulate-Degraded` is honored only when
  `FRAUD_ENABLE_CHAOS_HEADER` is enabled (default off), and `degraded_mode=True`
  combined with `fallback_mode="raise"` is rejected at startup instead of
  silently doing nothing.
- **Shadow evaluation off the request lifecycle** — run shadow evaluation on a
  detached, reference-held task so it cannot extend the request or hold the
  connection, matching the documented guarantee.
- **Rate limiting that meters unauthenticated traffic** — order the rate-limit
  middleware outside API-key verification, and evict idle client keys so the
  in-memory window cannot grow without bound.
- **Bounded, useful metrics** — label request metrics with the matched route
  template instead of the raw path, and add counters for shed and rate-limited
  requests.
- **Operational endpoint agreement** — `/health` returns `503` with a reason
  instead of raising when the model is absent, and shadow-model metadata is read
  defensively.
- **CI container smoke** — exercise `/v1/predict` and `/v1/score` in the image
  smoke test, not only the operational endpoints.
- **Documentation** — README (correlation contract, chaos-header switch, rate
  limiting scope, metric labels, the previously undocumented
  `FRAUD_CIRCUIT_BREAKER_RECOVERY_TIMEOUT`), SECURITY, ARCHITECTURE, CHANGELOG,
  and this roadmap.

### Acceptance criteria

- A request with an unknown, missing, or extra feature returns `422` and leaves
  the circuit breaker untouched (no failure recorded, no fallback activated),
  while a genuine model exception still trips the breaker as before.
- With `fallback_mode="constant"`, a model returning no probabilities (or a
  wrong-length array) activates the fallback with `fallback_applied=true` and
  records a breaker failure instead of returning `500`.
- An unhandled `500` response carries `X-Request-ID` (echoing a caller-supplied
  one), `X-Process-Time-Ms`, and `traceparent`.
- A scoring request whose primary model returns immediately completes in well
  under the duration of a deliberately slow shadow model.
- `X-Simulate-Degraded` is ignored unless `FRAUD_ENABLE_CHAOS_HEADER` is enabled;
  with it enabled the documented simulation still works; `degraded_mode=True`
  plus `fallback_mode="raise"` fails fast with a clear configuration error.
- With `api_keys` and `rate_limit_requests=1` configured, unauthenticated
  requests consume the client budget and eventually return `429` with
  `Retry-After`, while `/health`, `/live`, and `/ready` remain exempt.
- A request to an undeclared path does not create a new `path` label series; all
  `404`s share one label. `fraud_scoring_rejected_total` counts shed and
  rate-limited requests.
- The circuit breaker records state transitions safely under concurrent scoring;
  an injected breaker's `on_trip` still runs alongside the metrics counter; and
  `latency_budget_ms` applies to an injected breaker.
- `GET /health` returns `503` with `{"detail": "Model not loaded."}` when the
  model is absent, matching `/ready`.
- Scoring request/response schemas, audit event content, `/live`, `/ready`,
  `/metrics` success shape, and the Phase 22 concurrency cap are unchanged.
- Full test suite, Ruff format/check, strict mypy, package build, and Twine checks
  pass; every change is committed and pushed before the phase is marked `Done`.

### Explicit exclusions

This phase does not move the request-body size limit ahead of authentication
(the outermost middleware buffers before verifying credentials; that needs a
pure-ASGI middleware rewrite), add TLS, replace the gateway with a real auth
product, change scoring request/response schemas, add durable or distributed
rate limiting, change the package version, or publish a release. Findings from
the same audit outside the serving layer (compliance-report escaping, audit
replay validation, explanation-provider timeouts, artifact validation
robustness, and CLI documentation errors) are recorded as Phase 24.

### Delivery record

- Extracted the shared scoring guardrail sequence (`_score_request`) across
  `/v1/predict` and `/v1/score` and aligned health/readiness status resolution.
- Validated request feature schemas before consulting the circuit breaker;
  schema-invalid inputs return `422` immediately without recording breaker failures
  or triggering fallback policies.
- Guarded model contract violations (missing, empty, or mismatched probabilities)
  inside the inference block so they record breaker failures and route through
  the configured fallback policy instead of raising `500` after fallback checks.
- Synchronized circuit breaker state transitions with a reentrant lock, chained
  caller-provided `on_trip` callbacks with Prometheus metrics counters, applied
  `latency_budget_ms` to injected breakers, and added named validation errors for
  circuit breaker environment settings.
- Added structured JSON `500` server error responses carrying `X-Request-ID`,
  `X-Process-Time-Ms`, and `traceparent` correlation headers.
- Added explicit `FRAUD_ENABLE_CHAOS_HEADER` opt-in (default disabled) for
  `X-Simulate-Degraded` and fail-fast startup rejection for `degraded_mode=True`
  with `fallback_mode="raise"`.
- Moved asynchronous shadow evaluation to detached, reference-held background
  tasks outside the ASGI request lifecycle.
- Positioned rate limiting ahead of API-key verification to meter unauthenticated
  traffic and added window-based client tracking eviction to bound memory growth.
- Switched Prometheus request metrics to matched route templates (`unmatched` for
  undeclared paths) and added `fraud_scoring_rejected_total` counters labeled by reason.
- Updated `GET /health` to return `503 Service Unavailable` when the model is absent,
  matching `GET /ready`.
- Extended CI container smoke testing to validate `/v1/predict`, `/v1/score`, and
  `422` schema rejection on the running container image.
- Updated README, SECURITY, ARCHITECTURE, and CHANGELOG documentation.
- Final validation: 518 tests passed with 97.49% branch coverage; Ruff formatting
  and linting passed; strict mypy passed across 14 source files; package build and
  Twine checks passed; CI container smoke checks added.

## Phase 24 — Evidence Rendering, Replay, and Documentation Correctness (Done)

### Objective

Eliminate silent failures, security escaping vulnerabilities, latency leaks, and
documentation discrepancies across compliance evidence rendering, historical audit
log replay, explanation providers, artifact validation, streaming profiling, and CLI
MLOps workflows. Ensure all failure paths are reported honestly, contracts are strictly
enforced, and operational documentation matches the code.

### Scope

- **Compliance report escaping** — HTML-escape `overall_status` in drift summary tables
  and strictly sanitize/escape per-feature status classes on drift badge tags in
  `reporting.py`, preventing HTML/script injection from crafted model metadata or
  evidence bundles.
- **Audit replay validation** — validate `tolerance` (finite, >= 0) and
  `max_discrepancies_to_record` (>= 0) in `replay_audit_log`; handle non-numeric or
  missing probabilities and null thresholds defensively without crashing; verify
  feature and prediction list lengths match strictly to prevent silent truncation;
  and report `status="EMPTY"` when zero transactions are evaluated.
- **Explanation-provider timeouts and contracts** — prevent the threadpool executor in
  `ExternalExplanationProvider.explain()` from blocking on shutdown upon timeout by
  terminating without waiting (`wait=False, cancel_futures=True`); enforce token
  consumption tracking in `CostController`; and honor caller-specified
  `ExplanationRequest.decision` in `TemplateExplanationProvider`.
- **Artifact validation robustness** — gracefully catch unpickling errors (including
  `_pickle.UnpicklingError` and corrupted pickle payloads) during `validate_artifact()`
  and report them as validation errors instead of raising unhandled exceptions; validate
  that `manifest["files"]` is a mapping before performing key lookups.
- **Streaming profiler validation and atomicity** — pre-validate all features and compute
  distributions before committing state in `StreamingProfile.update()`, guaranteeing
  that invalid batches leave the profile state completely unmodified; validate schema
  structure, edge sorting, count lengths, and finite statistics in `from_dict()`.
- **Local explanation consistency** — use baseline training feature distributions
  (from feature profiles or scaler statistics) rather than transient batch means for
  tree estimators in `_explain_local_importance()`, making per-transaction contributions
  batch-invariant; adjust sigmoid-calibrated logistic contributions to reflect the
  calibrator's slope.
- **Retrain champion promotion safety and README corrections** — validate that the champion
  is an artifact directory before retraining with `--promote` (refusing promotion with
  an actionable error when champion is a standalone file); correct README examples for
  `retrain` (`--report-output`, valid `--metric` options: `auprc`, `f1`, `expected_cost`)
  and `simulate-drift` (`--features`, `--anomaly-fraction`); and document
  `generate-trust-bundle` for initial key bundle creation.
- **Test debt reduction in CLI** — add comprehensive CLI tests covering untested failure
  paths in `retrain`, `export-edge --max-error`, `generate-trust-bundle`,
  `rotate-trust-bundle`, and `verify-attestation`.

### Acceptance criteria

- `render_compliance_report()` escapes `overall_status` and sanitizes/escapes status CSS
  classes, neutralizing injected script and HTML markup in evidence bundles.
- `replay_audit_log()` raises `ValueError` for NaN or negative `tolerance` or negative
  discrepancy caps; gracefully handles missing/null thresholds and non-numeric
  probabilities; raises or skips mismatched feature/prediction counts without silent
  truncation; and returns `status="EMPTY"` when no transactions are evaluated.
- `ExternalExplanationProvider.explain()` returns within `timeout_seconds` plus worker
  spawn overhead without waiting for long-running functions on shutdown; `CostController`
  enforces token budgets; and `TemplateExplanationProvider` preserves custom decisions.
- `validate_artifact()` returns `valid=False` with descriptive errors for corrupt model
  files and list-shaped manifest files without crashing.
- `StreamingProfile.update()` is atomic: an invalid feature in a batch raises `DriftError`
  and leaves all feature counts and moments unchanged; `from_dict()` validates schema
  integrity and finite values.
- `FraudModel.explain_local()` produces identical contributions for a transaction
  regardless of batch size or neighboring transactions; calibrated logistic contributions
  incorporate calibration slope.
- `fraud-detect retrain --promote` fails fast with an actionable error if champion is not
  an artifact directory; README examples for `retrain` and `simulate-drift` execute
  successfully; and `generate-trust-bundle` is documented in README and SECURITY.
- `src/fraud_detection/cli.py` branch coverage reaches >= 97%, and full test suite,
  Ruff checks/formatting, and strict mypy pass with zero findings.

### Explicit exclusions

This phase does not replace Platt scaling with other calibration algorithms, add
remote distributed audit replay engines or external database storage, change
the package version, or publish a release.

### Delivery record

- **HTML-escaped compliance reports**: HTML-escaped `overall_status` in drift summary tables and sanitized status CSS class names on badges in `render_compliance_report()`, neutralizing script and HTML markup injection from crafted model metadata (`b7e7f81`).
- **Defensive audit replay validation**: validated `tolerance` and `max_discrepancies_to_record` inputs, handled null thresholds and non-numeric probabilities, prevented silent length truncation across feature and prediction arrays, and returned `status="EMPTY"` when 0 transactions are evaluated in `replay_audit_log()` (`ab8b479`).
- **Bounded explanation provider contracts**: prevented threadpool executor blocking on shutdown upon timeout (`wait=False, cancel_futures=True`) in `ExternalExplanationProvider.explain()`, enforced token budget consumption caps in `CostController`, and honored caller custom decisions in `TemplateExplanationProvider` (`59533de`).
- **Hardened artifact validation**: caught all model loading exceptions (including `_pickle.UnpicklingError` and corrupted pickle payloads) during `validate_artifact()`, validated that `manifest["files"]` is a mapping, and reported structured validation failures without crashing (`89e6030`).
- **Atomic streaming profile updates**: pre-validated all batch features before updating profile state in `StreamingProfile.update()`, guaranteeing state immutability on invalid batches; strictly validated schema structure, bin edge monotonicity, bin count lengths, and finite statistics in `from_dict()` (`12efc77`).
- **Batch-invariant local explanations**: benchmarked tree-estimator feature contributions against baseline training feature distributions (from profiles/scaler statistics) rather than transient batch means in `FraudModel.explain_local()`, guaranteeing batch-invariant contributions; scaled sigmoid-calibrated logistic contributions by Platt calibrator slope (`f5c8a99`).
- **Retrain champion directory safety**: enforced that `fraud-detect retrain --promote` strictly requires the champion target to be a directory artifact, failing fast with an actionable error for standalone files (`271de74`).
- **CLI documentation corrections**: corrected `README.md` and `SECURITY.md` for `retrain` (`--report-output`, valid `--metric` options: `auprc`, `f1`, `expected_cost`), `simulate-drift` (`--features`, `--anomaly-fraction`), and documented `generate-trust-bundle` for initial key bundle creation (`92db49d`).
- **CLI test coverage reduction**: added comprehensive CLI test suites covering error and branch paths across `retrain`, `export-edge`, `generate-trust-bundle`, `rotate-trust-bundle`, `verify-attestation`, `compliance`, and `replay-audit`, elevating `src/fraud_detection/cli.py` branch coverage to 98.63% (`ec89cff`).
- **Quality gate verification**: 545 tests passed (100% pass rate); global branch coverage reached 98.33% (well exceeding the 97.0% floor); Ruff lint and formatting passed with zero findings; strict mypy passed across all 14 source files; wheel and sdist built cleanly and passed Twine check (`6eaf8b3`).

## Phase 25 — Decision Policy Tiers, Output Score Surveillance, and Edge Explanation Parity (Done)

### Objective

Bridge the gap between binary model scores and real-world fraud decisioning by introducing three-tier risk routing (`ALLOW`, `CHALLENGE`, `DENY`), output prediction score drift surveillance, and edge runtime feature explanation parity.

### Scope

- **Multi-tier decision policies & evaluation** — define `DecisionAction` (`ALLOW`, `CHALLENGE`, `DENY`), `TieredThresholds` ($0 \le review\_threshold \le deny\_threshold \le 1.0$), and `evaluate_tiered_policy()` in `evaluation.py` measuring allow/review/deny rates, review/deny precisions, overall fraud catch rate, and weighted operational costs; add `predict_decisions()` to `FraudModel` in `model.py`.
- **Serving & audit integration** — expose `decision`, `review_threshold`, and `deny_threshold` on `/v1/predict` and `/v1/score` endpoints, request schemas, and prediction responses in `api.py`; record decisions and tiered thresholds in structured audit events in `audit.py`; pass decisions to `TemplateExplanationProvider` in `explanations.py`.
- **Output score surveillance** — compute baseline validation score distribution profiles (`ScoreProfile`) during training; implement `calculate_score_drift()` in `drift.py` calculating Score Population Stability Index (PSI), mean score shift, and flagged-rate delta; add `fraud-detect score-drift` command in `cli.py` with exit code triggers and alerting webhooks (Slack, PagerDuty).
- **Edge runtime explanation parity & standalone scoring** — implement `EdgeModel.explain_record()` in `edge.py` computing quantized linear feature contributions in pure Python without scikit-learn or pandas; add `EdgeModel.predict_decision_record()` for tiered decisions; add `EdgeModel.score_batch_file()` and `fraud-detect score-edge` CLI command for dependency-free batch scoring and explanations.

### Acceptance criteria

- `TieredThresholds` enforces $0 \le review\_threshold \le deny\_threshold \le 1.0$ and rejects non-finite or inverted thresholds.
- `evaluate_tiered_policy()` computes exact allow/review/deny counts, rates, precisions, catch rates, and expected operational costs.
- `FraudModel.predict_decisions()` routes transactions correctly into `ALLOW`, `CHALLENGE`, and `DENY` actions; legacy models and calls without tiered thresholds preserve binary behavior where `is_fraud` maps to `DENY` / `ALLOW`.
- `/v1/predict` and `/v1/score` return the `decision` field and tiered thresholds; audit events log the decision and tiered threshold fields.
- `train_model()` saves a baseline `score_profile` in model metadata; legacy artifacts without `score_profile` remain loadable and fall back gracefully.
- `calculate_score_drift()` computes valid Score PSI, probability shifts, and flagged-rate shifts; raises `DriftError` on empty or invalid probability arrays.
- `fraud-detect score-drift` command parses predictions/audit logs, computes score drift against the model artifact, and respects `--fail-on` and webhook alerting.
- `EdgeModel.explain_record()` computes accurate linear contributions in pure Python matching full model logistic explanations within int8 quantization tolerance.
- `EdgeModel.score_batch_file()` and `fraud-detect score-edge` CLI command score CSV and JSONL files without requiring scikit-learn or pandas.
- All existing tests pass, branch coverage remains >= 97.0%, Ruff and strict mypy pass with zero findings, and packages build cleanly.

### Explicit exclusions

This phase does not implement dynamic rule graph execution (AST evaluation of arbitrary Python expressions), automated online Bayesian threshold updating, external database sinks for drift profiles, or web-based UI dashboards.

### Delivery record

- **Multi-tier decision policies & evaluation metrics**: defined `DecisionAction` (`ALLOW`, `CHALLENGE`, `DENY`), `TieredThresholds`, and `evaluate_tiered_policy()` in `evaluation.py`, providing comprehensive tiered metrics (allow/challenge/deny rates, review/deny precisions, catch rates, operational cost) (`323b5d1`).
- **Score distribution profiling & drift surveillance**: implemented `ScoreProfile`, `build_score_profile()`, `calculate_score_drift()`, and `ScoreDriftReport` in `drift.py`, persisted baseline score profiles in model metadata, and added `predict_decisions()` on `FraudModel` with backward compatibility (`f7396d9`).
- **Edge explanation parity & streaming scoring**: implemented pure-Python quantized linear feature explanations (`EdgeModel.explain_record`), multi-tier decision routing (`EdgeModel.predict_decision_record`), and streaming batch file scoring (`score_batch_file`) with zero external ML dependencies (`9f05a25`).
- **API scoring & audit log integration**: extended `/v1/predict` and `/v1/score` endpoints to accept optional tiered thresholds and return `decision` actions; persisted decisions and tiered thresholds in structured JSONL audit logs; added `fraud_decisions_total` and `fraud_output_score` Prometheus metrics (`25042bb`).
- **CLI commands for score surveillance, edge scoring, and tiered predict**: added `--review-threshold` and `--deny-threshold` to `predict`, implemented `fraud-detect score-drift` with `--fail-on` and webhook alerting, and added `fraud-detect score-edge` with `--explain` (`141ce76`).
- **Documentation & architecture alignment**: documented multi-tier decision policies, prediction score drift surveillance, and edge explanation workflows across `README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, and marked Phase 25 as completed in `ROADMAP.md`.

## Phase 26 — Decision Policy Optimization, Counterfactual Backtesting, and Slice Disparity Profiling (Done)

### Objective

Equip operators with automated decision tier calibration, counterfactual policy backtesting on historical audits, and granular sub-population slice disparity diagnostics, transforming raw model risk scores into audited, cost-optimal business decisions.

### Scope

- **Automated decision tier calibration** — implement `tune_tiered_thresholds()` in `evaluation.py` supporting both cost-minimization objectives (balancing manual review cost, false deny friction, and missed fraud losses) and capacity-constrained objectives (maximizing fraud catch rate under an analyst review capacity budget); integrate tiered threshold optimization into `TrainingConfig` and `train_model()` in `model.py`.
- **Counterfactual policy backtesting & transition simulation** — implement `PolicyTransitionMatrix`, `PolicyBacktestReport`, and `backtest_policy_transition()` in `evaluation.py` measuring turnover rates and decision migrations across tiers; implement `backtest_audit_policy()` in `audit.py` for streaming counterfactual evaluation of historical JSONL audit logs.
- **Slice disparity & sub-population risk profiling** — implement `SliceMetricRow`, `SliceDisparityReport`, and `evaluate_slices()` in `evaluation.py` calculating slice fraud rates, catch rates, false-positive rates, and disparity ratios relative to the global population, flagging under-performing segments.
- **CLI workflows & compliance evidence rendering** — add `fraud-detect backtest-policy` and `fraud-detect slice-metrics` commands in `cli.py`; add tiered tuning options to `fraud-detect train`; extend `render_compliance_report()` in `reporting.py` to display tiered decision policies, score distribution quantiles, and slice disparity tables.

### Acceptance criteria

- `tune_tiered_thresholds()` discovers optimal $(review\_threshold, deny\_threshold)$ satisfying $0 \le review\_threshold \le deny\_threshold \le 1.0$ under cost-minimization and review-capacity constraints.
- `train_model()` with `tune_tiered=True` persists `tuned_tiered_thresholds` and tuning metadata into `model.metadata` and model artifacts.
- `backtest_policy_transition()` computes exact $3 \times 3$ transition matrices, action turnover rates, review workload deltas, and net cost deltas.
- `backtest_audit_policy()` streams JSONL audit logs, accurately backtesting candidate policies against historically recorded decisions.
- `evaluate_slices()` computes per-slice metrics (precision, recall, allow/review/deny rates, disparity ratios) and correctly flags underperforming slices where recall disparity drops below 0.8 or false positive disparity exceeds 1.5.
- CLI commands `backtest-policy` and `slice-metrics` execute cleanly, validate options, and output structured JSON and formatted tables.
- `render_compliance_report()` includes tiered decision policies and slice disparity tables with proper HTML escaping.
- Full test suite passes, branch coverage $\ge 97.0\%$, Ruff and strict mypy pass with zero errors, and packages build cleanly.

### Explicit exclusions

This phase does not implement dynamic rule graph execution (AST evaluation of arbitrary Python expressions), automated online Bayesian threshold updating, external database sinks for drift profiles, or web-based UI dashboards.

### Delivery record

- **Automated decision tier threshold tuning**: implemented `tune_tiered_thresholds()` in `evaluation.py`, supporting grid search optimization over $(review\_threshold, deny\_threshold)$ space under both cost-minimization and review-capacity-constrained objectives (`3de6dc8`).
- **Model training tier tuning integration**: added `tune_tiered`, `tiered_objective`, `tiered_manual_review_cost`, `tiered_max_review_rate`, and `tiered_min_deny_precision` to `TrainingConfig` and `train_model()`, persisting optimized boundaries and full optimization metadata into model artifacts (`30bb48f`).
- **Counterfactual policy transition backtesting**: implemented `PolicyTransitionMatrix`, `PolicyBacktestReport`, and `backtest_policy_transition()` in `evaluation.py`, and `backtest_audit_policy()` in `audit.py` for streaming counterfactual simulation of historical audit logs against candidate decision policies (`09b4252`).
- **Sub-population slice disparity diagnostics**: implemented `SliceMetricRow`, `SliceDisparityReport`, and `evaluate_slices()` in `evaluation.py` measuring per-slice fraud rates, catch rates, FPRs, and disparity ratios relative to global metrics, flagging underperforming segments (`177059c`).
- **Compliance reporting integration**: extended `render_compliance_report()` in `reporting.py` to render active tiered decision policies, score distribution quantiles, and sub-population slice disparity tables with strict HTML escaping (`acb8331`, `1dc0f17`).
- **CLI commands & training flags**: added `fraud-detect backtest-policy` and `fraud-detect slice-metrics` commands, added `--tune-tiered` and tiered tuning options to `fraud-detect train`, and implemented comprehensive CLI integration tests (`d3647b4`).
- **Documentation & quality gate verification**: documented all new commands and capabilities across `README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, and `ROADMAP.md`; verified 602 passing tests, 97.64% branch coverage, clean Ruff formatting and linting, and strict mypy verification.

## Phase 27 — Declarative Decision Rules, Priority Overrides, and Sub-population Disparity Alerting (Done)

### Objective

Complement statistical machine learning scores with deterministic declarative business rules, enabling operators to enforce immediate regulatory hard stops, VIP exemptions, and automated webhook alerts when segment disparities breach production tolerance.

### Scope

- **Declarative rule engine** — define typed, deterministic predicate rules (`RuleCondition`, `RuleAction`, `RuleSet`) supporting feature equality, numerical comparisons, set membership, and logical conjunctions without arbitrary code execution.
- **Rule-model decision pipeline** — integrate rule evaluation into `FraudModel.predict_decisions()` and `/v1/predict` / `/v1/score` serving pipelines with configurable precedence (rules override model score vs. model score overrides rules).
- **Rule execution audit logging** — record matched rule identifiers, triggered actions, and execution latencies in structured audit events and Prometheus counters (`fraud_rules_triggered_total`).
- **Slice disparity alerting webhooks** — add automated Slack and PagerDuty alert dispatching to `fraud-detect slice-metrics` when underperforming sub-populations are identified.
- **CLI & documentation** — add `fraud-detect test-rules` command to validate rule syntax and preview match rates against historical data.

### Acceptance criteria

- Declarative rules evaluate safely in bounded linear time without `eval()` or unsafe AST execution.
- Rule overrides execute with deterministic priority and record matched rule IDs in scoring responses and audit logs.
- `slice-metrics` dispatches structured alert notifications to configured webhook URLs upon disparity gate failures.
- Full test suite passes, branch coverage remains $\ge 97.0\%$, Ruff and strict mypy pass with zero errors.

### Explicit exclusions

This phase does not implement distributed stateful CEP (complex event processing) engines, graphical rule builders, or live hot-reloading rule databases.

### Delivery Record

- `0795289`: docs: define Phase 27 declarative decision rules and disparity alerting
- `cc01642`: feat: add declarative decision rules engine and priority evaluation
- `cd262df`: feat: integrate declarative rules and precedence into FraudModel decision pipeline
- `9f3e3a2`: feat: integrate declarative rules into serving API, metrics, and audit events
- `79e4f33`: feat: add automated webhook alerting to slice disparity CLI
- `a814a96`: feat: add test-rules CLI command for rule syntax and match verification
- `e6e4fb2`: docs: document declarative decision rules, priority routing, and disparity alerting

## Phase 28 — Transaction Velocity Profiling, Sliding Feature Windows, and Stream Enrichment (Done)

### Objective

Bridge raw instantaneous transaction features with dynamic behavioral velocity metrics, calculating in-memory sliding window frequency and aggregation features (e.g. transaction counts, cumulative amounts, velocity ratios across cards/devices/entities) for richer fraud signal extraction.

### Scope

- **Sliding window velocity buffer** — implement typed, bounded in-memory sliding window accumulators (`VelocityWindowBuffer`, `SlidingWindow`, `VelocityConfig` in `velocity.py`) tracking count, sum, min, max, and exponential moving averages over configurable intervals (e.g. 5m, 1h, 24h).
- **Velocity feature transformer** — provide streaming record enrichment (`enrich_record_velocity`) and vectorized offline dataset computation (`compute_batch_velocity`) computing delta features and velocity ratios without lookahead bias.
- **Serving API stream integration** — optionally attach stateful sliding window accumulators to `create_app(velocity_config=...)` for real-time velocity calculation on inbound transactions.
- **CLI & offline feature engineering** — implement `fraud-detect compute-velocity` CLI command generating enriched training sets with sliding window behavioral signals.

### Acceptance criteria

- Sliding window updates execute with bounded $O(1)$ amortized insertion and eviction latency.
- Feature enrichment guarantees strict temporal causality without future-data leakage.
- Serving API and CLI pipelines validate velocity schema consistency and handle cold-start entities gracefully.
- Test suite achieves 100% pass rate, branch coverage remains $\ge 97.0\%$, Ruff and strict mypy pass with zero errors.

### Explicit exclusions

This phase does not implement distributed Redis / Kafka state stores, distributed stream engines (Flink/Spark Streaming), or asynchronous event-bus brokers.

### Delivery Record

- `3a742f1`: docs: set Phase 28 transaction velocity profiling in progress
- `68975a0`: feat: add transaction velocity profiling and sliding feature window engine
- `e5c66ab`: feat: integrate sliding window velocity profiling into serving API
- `9ca8140`: feat: add compute-velocity CLI command for batch feature engineering
- `d3ef9b8`: docs: document transaction velocity profiling, sliding windows, and CLI workflows

## Phase 29 — Model Calibration Surveillance, Post-Hoc Recalibration, and Reliability Diagnostics (Done)

### Objective

Continuously monitor probability calibration in production, detect score distortion and confidence drift across decision tiers, provide post-hoc recalibration transformations (Platt scaling, Isotonic regression, and Temperature scaling), and verify calibrated risk intervals for risk-sensitive operational routing.

### Scope

- **Calibration diagnostics & surveillance** — compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Root Mean Squared Calibration Error (RMSCE), Brier score decomposition (reliability, resolution, uncertainty), and adaptive quantile-binned reliability curves for imbalanced fraud distributions.
- **Post-hoc recalibrator suite** — implement Platt scaling (monotonic logistic sigmoid fit with Laplace smoothing), non-parametric isotonic regression, and rank-preserving temperature scaling recalibrators.
- **Artifact & serving integration** — serialize recalibrator checkpoints within model artifacts, enabling transparent runtime score adjustment in `FraudModel.predict_probabilities(raw=...)` and API serving with `/health` and `/ready` telemetry and Prometheus instrumentation.
- **CLI diagnostic commands** — add `fraud-detect calibrate-eval` and `fraud-detect recalibrate` commands generating calibration reports, drift surveillance gating, and recalibrated model artifacts with retuned decision thresholds.

### Acceptance criteria

- ECE and binned calibration metrics compute deterministically with zero division or empty-bin failure modes across uniform, quantile, and tiered binning strategies.
- Recalibrated probabilities are monotonically non-decreasing and bounded strictly within $[0, 1]$.
- Recalibrators serialize and deserialize seamlessly within artifact bundles without breaking model card schemas or backward compatibility.
- Test suite achieves 100% pass rate, branch coverage remains $\ge 97.0\%$, Ruff and strict mypy pass with zero errors.

### Explicit exclusions

This phase does not implement online gradient-based temperature scaling or Bayesian neural network calibration.

### Delivery Record

- `55bf888`: docs: set Phase 29 model calibration surveillance and recalibration in progress
- `47ee93c`: feat: add model calibration surveillance and post-hoc recalibration engine
- `0974587`: feat: integrate post-hoc recalibration into FraudModel and artifact pipeline
- `571e42a`: feat: integrate model recalibration status and metrics into serving API
- `d4f6cba`: feat: add calibrate-eval and recalibrate CLI commands
- `ac591e4`: docs: document calibration surveillance and post-hoc recalibration workflows

## Phase 30 — Champion/Challenger Multi-Model Routing, Shadow Inference, and Canary Rollout Governance (Done)

### Objective

Enable safe production model deployment, continuous model comparison, and zero-downtime cutovers by supporting multi-model serving topologies: Champion/Challenger routing with deterministic traffic splitting (hash-based or percentage-based), non-blocking shadow traffic evaluation (mirroring requests asynchronously to candidate challenger models without impacting champion latency or availability), and automated canary evaluation with rollback safeguards based on divergence thresholds.

### Scope

- **Multi-model routing engine** — implement typed routing policies (`ChampionChallengerRouter`, `RoutingPolicy`, `TrafficSplitStrategy`) supporting sticky hash-partitioned or percentage-weighted distribution between active Champion and candidate Challenger models.
- **Non-blocking shadow inference** — support asynchronous shadow mirroring in serving requests, scoring challenger candidates concurrently without impacting champion latency, availability, or error responses.
- **Discrepancy surveillance & telemetry** — compute real-time decision flip rates, probability divergences, and score disparity metrics between Champion and Challenger runs, exposed via Prometheus metrics (`fraud_routing_predictions_total`, `fraud_shadow_discrepancy_total`) and `/v1/routing/status` endpoint.
- **Canary evaluation CLI** — add `fraud-detect route-eval` CLI command to evaluate traffic splitting and shadow divergence against historical datasets or streaming audit logs.

### Acceptance criteria

- Champion responses remain unaffected by challenger latency, timeout, or execution failures during shadow mode.
- Hash-based traffic splitting guarantees stable entity stickiness without session state stores.
- Scoring endpoints and audit logs record routed model versions, roles (`champion` vs `challenger`), and shadow prediction outputs.
- Test suite achieves 100% pass rate, branch coverage remains $\ge 97.0\%$, Ruff and strict mypy pass with zero errors.

### Explicit exclusions

This phase does not implement external service meshes (Istio/Envoy), Kubernetes CRDs, or distributed message queues.

### Delivery Record

- `49e92fe`: fix(test): replace constant getattr calls with direct attribute access in test_recalibration
- `7dd60fd`: docs: set Phase 30 multi-model routing and canary governance in progress
- `98bdd56`: feat: add multi-model routing engine and canary divergence safeguards
- `28ea5f1`: feat(audit): record model role, routed model version, and shadow divergence in audit events
- `8d77d0f`: feat(api): integrate multi-model routing, canary status endpoints, and shadow telemetry
- `d57e211`: feat(cli): add route-eval command and multi-model routing serve options
- `1f3c122`: docs: document multi-model routing, canary governance, and complete Phase 30

## Phase 31 — Feature Store Integration & Point-in-Time Offline/Online Consistency Governance (Done)

### Objective

Provide feature store integration abstractions and point-in-time join consistency guarantees between offline model training and real-time inference, preventing training-serving skew, offline target leakage, and uncoordinated entity state drift.

### Scope

- **Feature store entity contract** (`features.py`): Typed feature view definitions, entity key specifications (`card_id`, `user_id`, `merchant_id`), feature value schemas, and offline/online storage interfaces with TTL support.
- **Point-in-time historical join engine**: Time-travel join semantics joining transaction timestamps with historical feature snapshots without future-feature leakage ($t_{\text{feature}} \le t_{\text{tx}}$) and configurable max staleness.
- **Training-serving skew surveillance**: Quantify statistical feature divergence (PSI, Kolmogorov-Smirnov test, Wasserstein distance, null rate disparity) between online request features and offline reference feature views.
- **API serving integration & telemetry**: Online feature store enrichment in `create_app` scoring flow, lookup and stats endpoints (`/v1/features/lookup/{entity_key}/{entity_id}`, `/v1/features/stats`), and Prometheus metrics (`fraud_feature_lookups_total`).
- **Offline / Online consistency validation CLI**: `fraud-detect feature-join` (point-in-time enrichment) and `fraud-detect feature-check` (training-serving skew surveillance with `--fail-on-skew`).

### Acceptance criteria

- Historical joins strictly satisfy $t_{\text{feature}} \le t_{\text{tx}}$ without lookahead bias or future-data contamination.
- Missing feature snapshots within TTL fall back to configured default values gracefully.
- Real-time online feature lookup integrates cleanly into `create_app` scoring lifecycle, enriching inbound transactions prior to model inference.
- Feature skew analyzer computes distribution drift metrics with clear operational status (`STABLE`, `WARNING`, `DRIFTED`).
- CLI commands support both CSV and JSON formats, with `--fail-on-skew` exit code gating for CI/CD pipelines.
- Test suite achieves 100% pass rate, branch coverage remains $\ge 97.0\%$, Ruff and strict mypy pass with zero errors.

### Explicit exclusions

This phase does not implement external cloud database drivers (Feast, Snowflake, BigQuery, Redis) as hard dependencies; it provides an in-memory/file-backed canonical reference implementation with pluggable store protocols.

### Delivery history

- `42da1a7`: docs: set Phase 31 feature store and consistency governance in progress
- `0ea99b7`: feat(features): implement feature store, point-in-time join engine, and skew surveillance
- `7b4ce61`: feat(audit): record feature enrichment metadata in scoring audit events
- `1895daa`: feat(api): integrate online feature store enrichment, telemetry, and lookup endpoints
- `a97bf75`: feat(cli): add feature-join and feature-check commands and serve feature store option
- `a312096`: docs: document feature store integration, consistency governance, and complete Phase 31

## Phase 32 — Real-Time Streaming Decision Graph & Adaptive Execution Pipeline (Done)

### Objective

Orchestrate complex, multi-stage fraud evaluation workflows as a directed acyclic execution graph (DAG), enabling parallel feature retrieval, asynchronous rule evaluation, conditional model inference, post-hoc recalibration, and tiered actions with strict stage-level latency budgets and adaptive fail-soft degradation.

### Scope

- **Typed execution graph primitives** (`pipeline.py`): Define `StageType`, `PipelineNode`, `PipelineEdge`, `DecisionGraph`, `ExecutionPlan`, and `StageExecutionResult` with static cycle validation and topological sort ordering.
- **Pluggable stage processors**:
  - *Feature Enrichment Stage*: Concurrent online feature store and velocity buffer lookup.
  - *Rule Evaluation Stage*: Short-circuiting high-confidence deterministic business rules (`ALLOW` / `DENY`).
  - *Inference Stage*: Conditional primary or champion/challenger model execution.
  - *Calibration Stage*: Post-hoc probability recalibration.
  - *Action Aggregator Stage*: Tiered thresholding, consensus voting, or cost-minimizing decision arbitration.
  - *Default Fraud Pipeline Factory*: `create_default_fraud_pipeline(...)` constructing standard production topologies.
- **Asynchronous parallel scheduling & latency budgets**: Concurrent execution of independent pipeline branches with per-stage deadline enforcement (e.g. 5ms feature fetch timeout, 10ms model timeout) and deterministic fallback defaults on timeout.
- **Audit lineage & execution tracing**: Emit structured node-by-node execution paths, per-node latency measurements, and degraded branch annotations in scoring audit events.
- **Operational telemetry & CLI evaluation**: Prometheus histogram `fraud_pipeline_stage_duration_seconds{stage="..."}`, `/v1/pipeline/topology` and `/v1/pipeline/score` endpoints, and `fraud-detect pipeline-eval` command.

### Acceptance criteria

- DAG execution strictly obeys topological dependencies; independent branches run concurrently in asyncio task pools without thread contention.
- Breached stage latency budgets fail fast to fallback defaults without hanging client scoring requests.
- Scoring audit events record complete node-by-node execution paths, per-node latency measurements, and degraded branch annotations.
- API serves `/v1/pipeline/topology` and `/v1/pipeline/score` with full operational telemetry and Prometheus instrumentation.
- CLI provides `pipeline-eval` command supporting CSV evaluation, stage latency breakdown, and `--fail-on-degraded` gating.
- Full test suite maintains 100% pass rate, branch coverage remains $\ge 97.0\%$, Ruff and strict mypy pass with zero errors.

### Explicit exclusions

This phase does not implement heavy distributed workflow engines (Airflow, Celery, Temporal, Prefect) or distributed multi-node message brokers; it provides a high-throughput, asynchronous, in-process DAG execution pipeline.

### Delivery Record

- `90c2c56`: docs(roadmap): set Phase 32 real-time decision graph in progress
- `fdf9291`: feat(pipeline): define typed execution graph primitives, static cycle validation, and topological sorting
- `b228ec0`: feat(pipeline): implement stage processors, asynchronous DAG executor, and default fraud pipeline
- `28b87e8`: feat(audit): record pipeline execution traces and degraded stage annotations in scoring audit events
- `72af427`: feat(api): integrate decision graph pipeline execution, topology endpoint, and telemetry
- `c73631a`: feat(cli): add pipeline-eval command for decision graph evaluation
- `c984ea4`: test(pipeline): expand branch coverage for precedence, edge cases, and CLI configs

## Phase 33 — Real-Time Graph Node Cache & Speculative Model Evaluation (Done)

### Objective

Accelerate decision pipeline throughput and reduce P99 evaluation latencies by introducing deterministic in-memory node caching for pure stage computations and speculative asynchronous model inference execution during upstream enrichment phases.

### Scope

1. **Baseline defect fixes & resilience**:
   - Correct typing in `InferenceStageProcessor.__init__` (`model: FraudModel | None = None`) to eliminate unreachable statement errors under strict mypy.
   - Adjust default stage timeouts in `create_default_fraud_pipeline` and `pipeline-eval` to eliminate thread-pool scheduling jitter under concurrent evaluation.
2. **Deterministic graph node caching engine** (`pipeline.py`):
   - Define `NodeCachePolicy`, `NodeCacheKeyBuilder`, and thread-safe, asyncio-safe `StageExecutionCache` with TTL-based expiration and LRU capacity bounds.
   - Support custom or automatic cache keys derived from transaction subsets, explicit key columns, or whole record inputs.
   - Integrate caching directly into `DecisionGraphExecutor._execute_node`, bypassing processor invocation on cache hits while maintaining trace telemetry.
3. **Speculative asynchronous model inference**:
   - Provide opt-in speculative inference execution running model prediction concurrently alongside upstream stages (e.g., `enrichment`).
   - Validate speculative feature consistency against actual post-enrichment feature deltas: reuse speculative output on feature consistency (speculative hit), or safely discard and re-evaluate on feature mutations or rule short-circuits.
   - Track speculative outcomes (`speculative_executed`, `speculative_hit`, `speculative_discarded`) in `StageExecutionResult` and `PipelineExecutionResult`.
4. **Structured audit logging** (`audit.py`):
   - Export node-level cache hits/misses, cache hit ratios, and speculative inference flags in scoring audit events.
5. **API serving & operational telemetry** (`api.py`):
   - Expose cache statistics and management via `GET /v1/pipeline/cache/stats` and `POST /v1/pipeline/cache/clear`.
   - Export Prometheus metrics: `fraud_pipeline_cache_hits_total`, `fraud_pipeline_cache_misses_total`, `fraud_pipeline_speculative_executions_total`, and `fraud_pipeline_speculative_hits_total`.
6. **CLI evaluation suite** (`cli.py`):
   - Add `--enable-cache`, `--cache-size`, `--cache-ttl`, and `--speculative/--no-speculative` flags to `fraud-detect pipeline-eval`.
   - Surface cache efficiency and speculative acceleration in tabular and JSON reports.

### Acceptance criteria

1. **AC-1 (Baseline resilience)**: Strict mypy passes with 0 unreachable statement errors; `pipeline-eval` tests execute reliably without spurious threadpool timeout degradation. (Verified via `mypy` and `pytest tests/test_cli.py -k pipeline_eval`).
2. **AC-2 (Node cache semantics)**: Pure stage executions hit cache on identical cache keys within TTL, avoid stale hits after TTL expiration, and respect max LRU capacity limits. (Verified via `tests/test_pipeline.py`).
3. **AC-3 (Speculative inference correctness)**: When enrichment does not alter required model features, speculative inference output is adopted without re-computation; when enrichment modifies features or rules short-circuit, speculative output is safely discarded and re-computed or skipped. (Verified via `tests/test_pipeline.py`).
4. **AC-4 (Audit & telemetry fidelity)**: Scoring audit events and pipeline results accurately annotate `cached`, `speculative`, and `speculative_hit` flags without leaking un-redacted PANs or modifying existing audit schemas. (Verified via `tests/test_audit.py`).
5. **AC-5 (API serving integration)**: `/v1/pipeline/cache/stats` and `/v1/pipeline/cache/clear` endpoints return accurate operational metrics and clear cache safely; Prometheus counters record cache hits/misses and speculative invocations. (Verified via `tests/test_api.py`).
6. **AC-6 (CLI workflow)**: `fraud-detect pipeline-eval` supports `--enable-cache` and `--speculative` flags in both text and JSON outputs, reporting cache hits, hit ratio, and speculative hits. (Verified via `tests/test_cli.py`).
7. **AC-7 (Quality & coverage standards)**: 100% test pass rate across entire test suite, branch coverage $\ge 97.0\%$, Ruff lint clean, and strict mypy clean. (Verified via `pytest --cov`, `ruff check`, and `mypy`).

### Explicit exclusions

This phase does not implement external distributed cache brokers (Redis, Memcached, Dragonfly); it provides a robust, high-performance in-memory cache and async speculative scheduler suitable for low-latency scoring processes.

### Validation plan

- Unit tests for `StageExecutionCache` (hits, misses, TTL expiry, LRU eviction, concurrency).
- Graph execution tests for node caching with pure processors.
- Speculative inference tests comparing execution paths and results with and without speculation.
- Audit event structure and redaction verification for cache and speculative fields.
- FastAPI endpoint tests for `/v1/pipeline/cache/stats` and `/v1/pipeline/cache/clear` with authentication and error handling.
- Prometheus metric increment tests.
- CLI end-to-end tests evaluating CSV inputs with cache and speculative options.
- Full test suite, Ruff check, and strict mypy verification.

### Task list

- [x] Task 1: Fix baseline mypy unreachable code in `InferenceStageProcessor` and tighten batch evaluation timeout robustness.
- [x] Task 2: Implement `NodeCachePolicy`, `NodeCacheStats`, and `StageExecutionCache` in `pipeline.py`.
- [x] Task 3: Integrate node caching into `DecisionGraphExecutor` and `StageExecutionResult`.
- [x] Task 4: Implement speculative asynchronous model inference execution in `DecisionGraphExecutor`.
- [x] Task 5: Enhance `create_default_fraud_pipeline` with cache and speculative evaluation options.
- [x] Task 6: Update audit event export in `audit.py` with cache and speculative execution metadata.
- [x] Task 7: Integrate cache endpoints (`/v1/pipeline/cache/stats`, `/v1/pipeline/cache/clear`) and Prometheus metrics in `api.py`.
- [x] Task 8: Add cache and speculative evaluation options to `pipeline-eval` CLI command in `cli.py`.
- [x] Task 9: Implement comprehensive unit and integration tests across pipeline, audit, API, and CLI.
- [x] Task 10: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`).

### Outcome

- `StageExecutionCache` with TTL and LRU bounds, integrated into `DecisionGraphExecutor`; speculative inference with feature-delta verification and short-circuit discard.
- Cache and speculative flags surfaced in audit events, `/v1/pipeline/cache/stats`, `/v1/pipeline/cache/clear`, Prometheus counters, and `fraud-detect pipeline-eval`.
- Verified: 790 tests passing, branch coverage 97.04%, `ruff check .` and strict `mypy` clean.

### Commits

- `b2f68b7`: docs(roadmap): set Phase 33 in progress and define scope and validation plan
- `daded34`: fix(pipeline): resolve unreachable model check under strict typing and stabilize stage timeouts
- `62a1837`: feat(pipeline): implement StageExecutionCache, NodeCachePolicy, and NodeCacheStats
- `0da18ec`: feat(pipeline): integrate node caching and hit/miss telemetry into DecisionGraphExecutor
- `bcc780e`: feat(pipeline): implement speculative asynchronous model inference execution
- `5bde938`: feat(pipeline): expose cache and speculative evaluation options in create_default_fraud_pipeline
- `cc7897f`: feat(audit): record node cache hits and speculative inference metadata in scoring audit events
- `7a0b926`: feat(api): expose pipeline cache endpoints and Prometheus telemetry
- `33c179d`: feat(cli): add node cache and speculative inference flags to pipeline-eval
- `6e5f381`, `90b750e`, `77080f3`: coverage tests for CLI error paths, API env config, and speculative paths
## Phase 34 — Dynamic Decision Graph Replay & Counterfactual Policy Optimization (Done)

### Objective

Enable offline replay of historical streaming audit events through alternative decision graph configurations to benchmark latency, cost, and accuracy trade-offs prior to production deployment.

### Scope

1. **Graph Replay Engine Core (`pipeline.py`)**:
   - `replay_audit_log_through_pipeline(audit_log_path, candidate_pipeline, ...)`: Replay historical scoring events through candidate decision graph configurations.
   - Support both inline recorded features and external observations DataFrame join.
   - Capture per-transaction decision shifts (`ALLOW` / `CHALLENGE` / `DENY`), score discrepancies, latency comparisons, and degraded execution flags.
   - Return structured `PipelineReplayReport` with turnover counts, flip rates, stage latency distributions, and discrepancy details.
2. **Counterfactual Policy Optimization (`pipeline.py` & `evaluation.py`)**:
   - `optimize_counterfactual_pipeline(events_or_records, candidate_thresholds, candidate_rules, cost_policy, ...)`: Evaluate counterfactual configurations against baseline decisions and ground truth labels.
   - Calculate transition matrices (`PolicyTransitionMatrix`), workload shifts (review count/rate delta, deny count/rate delta), and expected cost per transaction.
   - Support automated threshold tuning across candidate graph configurations with capacity constraints.
3. **Audit Event Fidelity (`audit.py`)**:
   - `build_pipeline_replay_audit_event(...)`: Structured audit event recording pipeline replay runs, divergence metrics, and counterfactual policy outcomes.
4. **Operational API Serving (`api.py`)**:
   - `POST /v1/pipeline/replay`: Endpoint to execute replay against historical audit logs or recorded batches.
   - `POST /v1/pipeline/counterfactual`: Endpoint to simulate policy shifts and cost impacts on candidate thresholds.
   - Expose Prometheus metrics for replay evaluations (`fraud_pipeline_replay_evaluations_total`, `fraud_pipeline_replay_discrepancies_total`).
5. **CLI Evaluation Suite (`cli.py`)**:
   - Add `pipeline-replay` command supporting audit log replay, `--candidate-rules`, `--candidate-threshold`, `--fail-on-divergence`, and tabular/JSON reporting.
   - Add `pipeline-counterfactual` command calculating decision migrations and cost tradeoffs against baseline logs.
6. **Integration, Test Coverage & Documentation**:
   - Unit and integration tests covering pipeline replay, counterfactual optimization, API endpoints, and CLI commands.
   - Documentation updates in `ARCHITECTURE.md`, `README.md`, and `ROADMAP.md`.

### Acceptance criteria

1. **AC-1 (Audit Replay Fidelity)**: `replay_audit_log_through_pipeline` accurately replays historical scoring audit logs through candidate decision graphs, reporting score difference distributions, decision flips, and latency comparison without data leakage or PAN exposure.
2. **AC-2 (Counterfactual Transition & Cost Evaluation)**: Replay against ground truth computes accurate 3x3 transition matrices (`ALLOW`, `CHALLENGE`, `DENY`), turnover rates, review/deny workload deltas, and net financial cost impact under configurable business cost policies.
3. **AC-3 (Audit Trail Tracing)**: Replay runs emit structured audit events via `build_pipeline_replay_audit_event` with SHA-256 fingerprinting, parameter tracking, and redacted payloads.
4. **AC-4 (API Serving Contract)**: `/v1/pipeline/replay` and `/v1/pipeline/counterfactual` endpoints return complete schemas with latency benchmarks, decision shift summaries, and Prometheus telemetry.
5. **AC-5 (CLI Evaluation Suite)**: `fraud-detect pipeline-replay` and `fraud-detect pipeline-counterfactual` execute cleanly, support `--json` and text summaries, and enforce `--fail-on-divergence` exit codes.
6. **AC-6 (Quality Standards & Zero Regressions)**: Full test suite passes 100%, branch coverage remains $\ge 97.0\%$, Ruff clean, and strict mypy clean with zero errors.

### Validation plan

- Unit tests for `PipelineReplayReport`, `replay_audit_log_through_pipeline`, and `optimize_counterfactual_pipeline` in `tests/test_pipeline.py`.
- Audit event generation and redaction tests in `tests/test_audit.py`.
- API endpoint integration tests in `tests/test_api.py`.
- CLI end-to-end tests for `pipeline-replay` and `pipeline-counterfactual` in `tests/test_cli.py`.
- Full regression test run with coverage, lint, and type checking.

### Task list

- [x] Task 1: Define `PipelineReplayReport`, `PipelineDiscrepancyDetail`, and `replay_audit_log_through_pipeline` in `pipeline.py`.
- [x] Task 2: Implement counterfactual policy evaluation and threshold optimization helpers in `pipeline.py`.
- [x] Task 3: Add `build_pipeline_replay_audit_event` in `audit.py`.
- [x] Task 4: Expose `/v1/pipeline/replay` and `/v1/pipeline/counterfactual` endpoints with Prometheus telemetry in `api.py`.
- [x] Task 5: Implement `pipeline-replay` and `pipeline-counterfactual` CLI commands in `cli.py`.
- [x] Task 6: Add comprehensive unit and integration tests across pipeline, audit, API, and CLI suites.
- [x] Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`) and verify Completion Gate.

### Explicit exclusions

This phase does not implement multi-cluster distributed event replay systems or streaming message brokers (Kafka/Flink); it provides high-throughput, repeatable, asynchronous in-process graph replay and counterfactual simulation.

### Outcome

- Implemented `PipelineDiscrepancyDetail`, `PipelineReplayReport`, `replay_audit_log_through_pipeline`, `PipelineCounterfactualEvaluation`, and `optimize_counterfactual_pipeline` in `src/fraud_detection/pipeline.py`.
- Added structured audit event builder `build_pipeline_replay_audit_event` in `src/fraud_detection/audit.py`.
- Exposed `POST /v1/pipeline/replay` and `POST /v1/pipeline/counterfactual` endpoints with `fraud_pipeline_replay_evaluations_total` and `fraud_pipeline_replay_discrepancies_total` Prometheus counters in `src/fraud_detection/api.py`.
- Added `fraud-detect pipeline-replay` and `fraud-detect pipeline-counterfactual` CLI commands in `src/fraud_detection/cli.py`.
- Verified: 798 tests passing (100%), branch coverage 97.05%, `ruff check .` clean, and strict `mypy` clean across 20 source files.

### Commits

- `2611edf`: docs(roadmap): set Phase 34 dynamic graph replay in progress and initialize progress record
- `e75a1fd`: feat(pipeline): implement dynamic pipeline replay engine and counterfactual policy optimization
- `a290ad8`: feat(audit): add pipeline replay structured audit event builder
- `26ff43b`: feat(api): expose pipeline replay and counterfactual endpoints with Prometheus telemetry
- `3f3f35d`: feat(cli): add pipeline-replay and pipeline-counterfactual commands
- `dbecd08`, `7b207a3`: test(audit): unit tests for pipeline replay audit event builder and redaction
- `e8e717f`: test(pipeline): add unit tests for pipeline replay engine and counterfactual optimization
- `98ed5aa`: test(api): add endpoint and telemetry tests for pipeline replay and counterfactual routes
- `d19832f`, `1e6517c`: test(cli): end-to-end and edge-case tests for pipeline-replay and pipeline-counterfactual
- `a358934`, `8e0cd7d`: docs: document pipeline replay and counterfactual capabilities in ARCHITECTURE.md and README.md

## Phase 35 — Decision Graph Stage Circuit Breakers, Fast-Fail Isolation & Chaos Fault Injection (Done)

### Objective

Harden real-time decision graph execution (`DecisionGraphExecutor`) against cascading upstream latency spikes and partial subsystem outages by introducing per-stage stateful circuit breakers (`StageCircuitPolicy`, `StageCircuitState`, `StageCircuitBreaker`, `StageCircuitRegistry`), zero-latency fast-fail fallback isolation (`StageStatus.CIRCUIT_OPEN`), and a deterministic stage chaos fault-injection and resilience verification engine (`StageFaultType`, `StageFaultSpec`, `StageChaosMetrics`, `PipelineChaosReport`, `simulate_pipeline_chaos`), complete with structured audit logging, FastAPI operational endpoints, Prometheus telemetry, and CLI workflows.

### Scope

1. **Stage-Level Circuit Breaker Engine (`pipeline.py`)**:
   - Define `PipelineCircuitOpenError`, `StageCircuitState` (`CLOSED`, `OPEN`, `HALF_OPEN`), `StageCircuitPolicy`, `StageCircuitStats`, `StageCircuitBreaker`, and thread-safe `StageCircuitRegistry`.
   - Extend `StageStatus` with `CIRCUIT_OPEN = "circuit_open"` and `StageExecutionResult` with `short_circuited_by_breaker: bool = False`.
   - Extend `PipelineNode` with `circuit_policy: StageCircuitPolicy | None = None` and serialize it in `PipelineNode.to_dict()`.
   - Integrate `StageCircuitRegistry` into `DecisionGraphExecutor`:
     - Check `allow_execution(node_name)` before invoking a stage processor; when blocked, short-circuit immediately in $O(1)$ zero-latency (`0.0 ms`) with `StageStatus.CIRCUIT_OPEN`, `degraded=True`, `short_circuited_by_breaker=True`, and `node.fallback_value` (or raise `PipelineCircuitOpenError` if `node.required=True`).
     - Record stage `SUCCESS` (`HALF_OPEN -> CLOSED` after `half_open_max_calls`) and stage `TIMEOUT` / `FALLBACK` / `FAILED` (`CLOSED -> OPEN` at `failure_threshold`, or `HALF_OPEN -> OPEN` immediately).
   - Track `circuit_short_circuits: list[str]` in `PipelineExecutionResult`.
   - Expose `enable_circuit_breaker: bool = False`, `circuit_failure_threshold: int = 5`, and `circuit_recovery_timeout_seconds: float = 30.0` in `create_default_fraud_pipeline(...)`.
2. **Stage Chaos Fault-Injection & Resilience Simulator (`pipeline.py`)**:
   - Define `StageFaultType` (`EXCEPTION`, `TIMEOUT`, `LATENCY_SPIKE`), `StageFaultSpec`, `StageChaosMetrics`, and `PipelineChaosReport`.
   - Implement `simulate_pipeline_chaos(records, graph, fault_specs, *, sla_budget_ms=..., enable_circuit_breaker=True, ...)` to execute transactions through a fault-injected `DecisionGraphExecutor`, measuring degraded executions, unhandled errors, SLA budget breaches, circuit breaker trips, fast-fail short-circuits, latency distributions, and post-fault circuit recovery (`recovered: bool`).
3. **Structured Audit Trail Integration (`audit.py`)**:
   - Extend `build_scoring_audit_event` with `circuit_short_circuits: Sequence[str] | None = None`.
   - Add `build_pipeline_chaos_audit_event(...)` emitting a redacted `pipeline_chaos` audit event summarizing chaos simulation parameters, fault specs, circuit breaker trips, SLA compliance, and recovery status.
4. **Operational API Serving & Prometheus Telemetry (`api.py`)**:
   - Support pipeline circuit breaker configuration in `create_app` (`enable_pipeline_circuit_breaker`, `pipeline_circuit_failure_threshold`, `pipeline_circuit_recovery_timeout_seconds` and environment variables `FRAUD_PIPELINE_CIRCUIT_BREAKER_ENABLED`, `FRAUD_PIPELINE_CIRCUIT_FAILURE_THRESHOLD`, `FRAUD_PIPELINE_CIRCUIT_RECOVERY_TIMEOUT_SECONDS`).
   - Expose `GET /v1/pipeline/circuits`, `POST /v1/pipeline/circuits/reset`, and `POST /v1/pipeline/chaos`.
   - Export Prometheus metrics: `fraud_pipeline_circuit_short_circuits_total{stage="..."}`, `fraud_pipeline_circuit_state{stage="..."}`, and `fraud_pipeline_chaos_simulations_total{status="..."}`.
5. **CLI Evaluation & Chaos Suite (`cli.py`)**:
   - Add `--enable-circuit-breaker/--no-circuit-breaker`, `--cb-failure-threshold`, and `--cb-recovery-timeout` flags to `fraud-detect pipeline-eval`.
   - Add `fraud-detect pipeline-chaos` command supporting `--model`, `--input`, `--fault-stage`, `--fault-type`, `--fault-start`, `--fault-end`, `--fault-latency-ms`, `--cb-failure-threshold`, `--cb-recovery-timeout`, `--sla-budget-ms`, `--fail-on-sla-breach`, `--fail-on-unrecovered`, `--audit-log`, `--output`, `--json`, and `--overwrite`.
6. **Integration, Test Coverage & Documentation**:
   - Comprehensive unit and integration tests across `tests/test_pipeline.py`, `tests/test_audit.py`, `tests/test_api.py`, and `tests/test_cli.py`.
   - Documentation updates in `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance criteria

1. **AC-1 (Stage Circuit Breaker State Machine & Fast-Fail Isolation)**: Consecutive stage failures or timeouts trip a node's `StageCircuitBreaker` from `CLOSED` to `OPEN` at `failure_threshold`; while `OPEN`, `DecisionGraphExecutor` short-circuits optional nodes in $O(1)$ without invoking the processor (`status=CIRCUIT_OPEN`, `degraded=True`, `short_circuited_by_breaker=True`), transitions to `HALF_OPEN` after `recovery_timeout_seconds`, and closes after `half_open_max_calls` successes (or re-opens on failure). Required nodes raise `PipelineCircuitOpenError` when open.
2. **AC-2 (Deterministic Stage Chaos Fault Injection & SLA Verification)**: `simulate_pipeline_chaos` injects deterministic `EXCEPTION`, `TIMEOUT`, and `LATENCY_SPIKE` faults over configured transaction index windows, accurately reporting SLA budget breaches, circuit trips, fast-fail short-circuits, latency distributions, and post-fault recovery status (`RESILIENT`, `DEGRADED`, `SLA_BREACHED`).
3. **AC-3 (Audit Trail Fidelity & Redaction)**: Scoring audit events record `circuit_short_circuits`, and `build_pipeline_chaos_audit_event` produces structured `pipeline_chaos` JSONL events with full PAN/secret redaction guarantees.
4. **AC-4 (API Serving & Prometheus Telemetry)**: `GET /v1/pipeline/circuits`, `POST /v1/pipeline/circuits/reset`, and `POST /v1/pipeline/chaos` enforce schema contracts, return 404 when pipeline or circuit breakers are disabled, and update Prometheus metrics (`fraud_pipeline_circuit_short_circuits_total`, `fraud_pipeline_circuit_state`, `fraud_pipeline_chaos_simulations_total`).
5. **AC-5 (CLI Evaluation & Chaos Workflows)**: `fraud-detect pipeline-eval` supports stage circuit breaker flags and `fraud-detect pipeline-chaos` runs end-to-end fault injection simulations with tabular and `--json` output, `--fail-on-sla-breach`, and `--fail-on-unrecovered` exit code gating.
6. **AC-6 (Quality Standards & Zero Regressions)**: Full test suite passes 100%, branch coverage remains $\ge 97.0\%$, Ruff format/lint clean, and strict mypy clean with zero errors.

### Validation plan

- Unit tests for `StageCircuitPolicy`, `StageCircuitBreaker`, `StageCircuitRegistry`, and `DecisionGraphExecutor` fast-fail and half-open recovery in `tests/test_pipeline.py`.
- Unit tests for `StageFaultSpec` and `simulate_pipeline_chaos` across exception, timeout, and latency spike faults in `tests/test_pipeline.py`.
- Audit event serialization and redaction tests for `circuit_short_circuits` and `build_pipeline_chaos_audit_event` in `tests/test_audit.py`.
- FastAPI endpoint and Prometheus telemetry tests for `/v1/pipeline/circuits`, `/v1/pipeline/circuits/reset`, and `/v1/pipeline/chaos` in `tests/test_api.py`.
- CLI end-to-end and error-path tests for `pipeline-eval` circuit breaker flags and `pipeline-chaos` in `tests/test_cli.py`.
- Full quality gate verification (`ruff`, `mypy`, `pytest --cov`, `build`, `twine check`).

### Explicit exclusions

This phase does not implement external service-mesh circuit breaking (Istio/Envoy) or kernel-level network chaos tools (tc/ebpf); it provides deterministic, in-process DAG stage circuit breaking and fault-injection verification.

### Task list

- [x] Task 1: Define stage circuit breaker primitives (`PipelineCircuitOpenError`, `StageCircuitState`, `StageCircuitPolicy`, `StageCircuitStats`, `StageCircuitBreaker`, `StageCircuitRegistry`) in `pipeline.py`.
- [x] Task 2: Integrate stage circuit breaking into `StageStatus`, `StageExecutionResult`, `PipelineNode`, `PipelineExecutionResult`, `DecisionGraphExecutor`, and `create_default_fraud_pipeline` in `pipeline.py`.
- [x] Task 3: Implement stage chaos fault-injection primitives (`StageFaultType`, `StageFaultSpec`, `StageChaosMetrics`, `PipelineChaosReport`) and `simulate_pipeline_chaos` in `pipeline.py`.
- [x] Task 4: Add `circuit_short_circuits` to `build_scoring_audit_event` and implement `build_pipeline_chaos_audit_event` in `audit.py` with unit tests in `tests/test_audit.py`.
- [x] Task 5: Expose `/v1/pipeline/circuits`, `/v1/pipeline/circuits/reset`, and `/v1/pipeline/chaos` endpoints and Prometheus metrics in `api.py` with tests in `tests/test_api.py`.
- [x] Task 6: Add circuit breaker flags to `pipeline-eval` and implement `pipeline-chaos` CLI command in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.

### Delivery record

- Implemented per-stage circuit breakers with three-state finite state machine (`CLOSED`, `OPEN`, `HALF_OPEN`), thread-safe `StageCircuitRegistry`, failure thresholds, and recovery timeout cooldowns in `src/fraud_detection/pipeline.py`.
- Integrated stage fast-fail isolation into `DecisionGraphExecutor` and `create_default_fraud_pipeline`, achieving zero-latency short-circuiting to fallback values (`StageStatus.CIRCUIT_OPEN`) and tracking `circuit_short_circuits`.
- Built deterministic stage chaos fault injection engine (`simulate_pipeline_chaos`) supporting synthetic latency spikes, transient exceptions, timeouts, and SLA breach budget analysis.
- Integrated audit logging in `src/fraud_detection/audit.py` with `build_pipeline_chaos_audit_event` and `circuit_short_circuits` in scoring audit events.
- Wired operational endpoints (`GET /v1/pipeline/circuits`, `POST /v1/pipeline/circuits/reset`, `POST /v1/pipeline/chaos`) and Prometheus telemetry (`fraud_pipeline_circuit_state`, `fraud_pipeline_circuit_short_circuits_total`, `fraud_pipeline_chaos_simulations_total`) in `src/fraud_detection/api.py`.
- Added circuit breaker flags to `pipeline-eval` and implemented the `fraud-detect pipeline-chaos` CLI command in `src/fraud_detection/cli.py`.
- Final validation: 817 tests passed with 97.15% branch coverage (exceeding 97.0% gate); Ruff format and check clean; strict mypy clean (0 issues); pip-audit passed with 0 vulnerabilities; build and twine check clean.

## Phase 36 — Delayed Feedback Ingestion, Realized Performance Surveillance & Automated Retraining Trigger (Done)

### Objective

Close the continuous learning feedback loop in production fraud detection by implementing an asynchronous delayed feedback ingestion and surveillance engine (`DelayedLabelRecord`, `LabelIngestionStore`, `FeedbackSurveillanceAnalyzer`, `LabelMaturationCurve`, `RealizedMetricsReport`, `RetrainingTriggerPolicy`). This engine matches delayed ground-truth chargeback and fraud dispute events against historical scoring audit logs, estimates label maturation curves across cohort observation windows ($t_{\text{label}} - t_{\text{tx}}$), computes realized performance metrics (realized precision, realized recall, realized AUPRC, cost loss avoided) on matured cohorts, continuously monitors for performance degradation against strict policy thresholds, and issues automated retraining trigger signals (`RetrainingTriggerEvent`) to initiate champion-challenger model retraining (`fraud-detect retrain`), backed by structured audit logs, FastAPI endpoints, Prometheus telemetry, and CLI workflows.

### Scope

1. **Delayed Label Data Contracts & Ingestion Store (`feedback.py`)**:
   - Define `DisputeType` (`CHARGEBACK`, `FRAUD_DISPUTE`, `MERCHANT_INQUIRY`, `FRIENDLY_FRAUD`), `LabelSource` (`NETWORK_REPORT`, `MANUAL_REVIEW`, `MERCHANT_FEED`), and `DelayedLabelRecord` (with transaction/audit reference ID, event timestamp, label timestamp, dispute type, actual loss amount, label source, optional entity key).
   - Implement `LabelIngestionStore` with thread-safe in-memory or persisted append-only storage, deduplication on `(transaction_id, dispute_type)`, and label conflict resolution (fraud priority).
   - Ingest labels from tabular CSV, JSONL, or dict payloads with validation and time consistency assertions ($t_{\text{label}} \ge t_{\text{event}}$).
2. **Audit Log As-Of Matching & Cohort Analysis (`feedback.py`)**:
   - Match ingested ground-truth labels against historical JSONL scoring audit logs by `transaction_id` (or audit `event_id`), attaching model predictions, probability scores, decision actions (`ALLOW`, `CHALLENGE`, `DENY`), and transaction timestamps.
   - Cohort builder: partition matched transactions into temporal cohorts (e.g., daily, weekly) and calculate elapsed observation duration.
3. **Empirical Label Maturation Curve & Maturation Filter (`feedback.py`)**:
   - Define `LabelMaturationCurve`: compute empirical cumulative delay distributions $F(\Delta t) = P(t_{\text{label}} - t_{\text{event}} \le \Delta t)$ across historical resolved fraud labels.
   - Maturation filtering: determine the minimum maturity threshold (e.g. 90% or 95% maturation cutoff, or explicit `maturation_days`) before an evaluation cohort is considered mature enough for unbiased performance evaluation, preventing deceptive label-delay bias.
4. **Realized Performance Metrics & Cost Analysis (`feedback.py`)**:
   - Compute `RealizedMetricsReport`: realized Precision, Recall, F1, AUPRC, False Positive Rate (FPR), False Discovery Rate (FDR), and financial metrics (Total Fraud Loss, Prevented Fraud Amount, False Positive Review Cost, Net Cost Saved) comparing pipeline/model decisions against delayed ground-truth labels on matured cohorts.
   - Support slicing by dispute type, model version, and decision action.
5. **Automated Retraining Trigger Policy & Event Dispatch (`feedback.py`)**:
   - Define `RetrainingTriggerPolicy` with configurable degradation thresholds (`min_precision`, `min_auprc`, `max_fpr`, `max_cost_loss_rate`, `min_matured_transactions`).
   - Define `RetrainingTriggerEvent` specifying trigger reason, breached metrics, cohort time range, recommended retraining dataset time window, and suggested holdout test split gap.
   - Trigger evaluator: evaluate matured cohorts against policy; issue a structured trigger event when performance drops below threshold.
6. **Structured Audit Trail & Redaction (`audit.py`)**:
   - Implement `build_delayed_label_audit_event(...)` emitting structured `delayed_label_ingested` events with PAN redaction.
   - Implement `build_retraining_trigger_audit_event(...)` emitting structured `retraining_trigger` events with full trigger payload.
7. **FastAPI Serving & Prometheus Telemetry (`api.py`)**:
   - Operational endpoints:
     - `POST /v1/feedback/labels`: Ingest a batch of delayed ground-truth labels.
     - `GET /v1/feedback/surveillance`: Inspect current realized performance metrics and trigger status across active cohorts.
     - `GET /v1/feedback/maturation`: Inspect empirical label delay maturation percentiles (P50, P90, P95, P99).
   - Prometheus metrics:
     - `fraud_delayed_labels_ingested_total{dispute_type="...", source="..."}`: Counter tracking ingested labels.
     - `fraud_realized_auprc`: Gauge tracking latest matured cohort AUPRC.
     - `fraud_realized_precision`: Gauge tracking latest matured cohort Precision.
     - `fraud_realized_recall`: Gauge tracking latest matured cohort Recall.
     - `fraud_retraining_triggers_total{reason="..."}`: Counter tracking automated retraining trigger signals.
8. **CLI Feedback & Surveillance Suite (`cli.py`)**:
   - `fraud-detect ingest-labels <audit_log.jsonl> <labels.csv> --output <matched.jsonl>`: Matches audit log events with delayed labels and outputs joined dataset.
   - `fraud-detect feedback-surveillance <matched.jsonl>`: Computes maturation curves and realized metrics, with options `--maturation-days`, `--min-precision`, `--min-auprc`, `--trigger-retraining`, `--output-trigger <trigger.json>`, `--fail-on-trigger`, `--output <report.json>`, and `--json`.
9. **Integration, Test Coverage & Quality Gates**:
   - Unit tests covering `LabelIngestionStore`, as-of matching, maturation curves, realized metrics calculation, and trigger evaluation in `tests/test_feedback.py`.
   - Unit tests for audit events in `tests/test_audit.py`.
   - Endpoint and telemetry tests in `tests/test_api.py`.
   - CLI workflow and gate tests in `tests/test_cli.py`.
   - Zero lint errors, strict mypy 0 issues, branch coverage $\ge 97.0\%$, packaging and build verification.

### Acceptance criteria

1. **AC-1 (Delayed Label Ingestion & As-Of Matching)**: `LabelIngestionStore` ingests valid delayed label records, enforces deduplication and timestamp sanity ($t_{\text{label}} \ge t_{\text{event}}$), and correctly matches historical scoring audit logs by transaction/event ID, producing unified records with predictions, decisions, and actual dispute outcomes. (Verified)
2. **AC-2 (Label Maturation Curve Modeling)**: `FeedbackSurveillanceAnalyzer` calculates empirical label delay percentiles and maturation fractions, correctly filtering immature cohorts from performance calculations to prevent label-delay bias. (Verified)
3. **AC-3 (Realized Performance & Financial Cost Metrics)**: `RealizedMetricsReport` accurately computes realized precision, recall, AUPRC, FPR, and net financial cost saved on matured cohorts against actual fraud labels. (Verified)
4. **AC-4 (Automated Retraining Trigger Policy)**: When realized metrics breach configured `RetrainingTriggerPolicy` thresholds (e.g. AUPRC < 0.65 or Precision < 0.70), `FeedbackSurveillanceAnalyzer` emits a valid `RetrainingTriggerEvent` specifying recommended retraining window boundaries and holdout gaps. (Verified)
5. **AC-5 (Audit Trail & Telemetry Integration)**: `audit.py` generates redacted `delayed_label_ingested` and `retraining_trigger` audit events; `api.py` exposes `/v1/feedback/labels`, `/v1/feedback/surveillance`, and `/v1/feedback/maturation` with Prometheus gauges and counters. (Verified)
6. **AC-6 (CLI Workflows & Exit Code Gating)**: `fraud-detect ingest-labels` joins audit logs with dispute feeds, and `fraud-detect feedback-surveillance` evaluates performance with optional `--fail-on-trigger` exit gating and `--output-trigger` serialization. (Verified)
7. **AC-7 (Quality Standards & Zero Regressions)**: Full test suite passes 100%, branch coverage remains $\ge 97.0\%$, Ruff format and check pass cleanly, strict mypy reports 0 errors in 21 source files, and build/twine checks pass. (Verified)

### Explicit exclusions

This phase does not implement live webhook callbacks to external payment card network APIs (e.g. Visa Resolve Online or Mastercard Dispute Administration) or direct cloud data warehouse connectors (Snowflake/BigQuery); it provides standard, high-performance in-process label ingestion, maturation modeling, and retraining triggers suitable for local and containerized production environments.

### Task list

- [x] Task 1: Create `src/fraud_detection/feedback.py` with domain data models (`DisputeType`, `LabelSource`, `DelayedLabelRecord`, `FeedbackError`) and `LabelIngestionStore` with unit tests in `tests/test_feedback.py`.
- [x] Task 2: Implement audit log matching and cohort partitioning (`match_labels_with_audit_log`, `FeedbackCohort`) in `feedback.py` with tests in `tests/test_feedback.py`.
- [x] Task 3: Implement `LabelMaturationCurve` empirical delay distribution and cohort maturity filtering in `feedback.py` with tests in `tests/test_feedback.py`.
- [x] Task 4: Implement `RealizedMetricsReport` and realized precision/recall/AUPRC/cost calculation in `feedback.py` with tests in `tests/test_feedback.py`.
- [x] Task 5: Implement `RetrainingTriggerPolicy`, `RetrainingTriggerEvent`, and trigger evaluation logic in `feedback.py` with tests in `tests/test_feedback.py`.
- [x] Task 6: Implement audit event builders (`build_delayed_label_audit_event`, `build_retraining_trigger_audit_event`) in `audit.py` with tests in `tests/test_audit.py`.
- [x] Task 7: Wire feedback endpoints (`POST /v1/feedback/labels`, `GET /v1/feedback/surveillance`, `GET /v1/feedback/maturation`) and Prometheus telemetry in `api.py` with tests in `tests/test_api.py`.
- [x] Task 8: Implement CLI commands `ingest-labels` and `feedback-surveillance` in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 9: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.

### Delivery Record

- **Status**: Completed across 27 micro-commits.
- **Verification**: 100% test pass rate (848+ tests), branch coverage $\ge 97.0\%$, strict mypy 0 issues across 21 source files, Ruff format and check clean, pip-audit 0 vulnerabilities, wheel build and twine check valid.

## Phase 37 — Automated Closed-Loop Retraining, Candidate Verification & Zero-Downtime Safe Promotion (Done)

### Objective

Close the autonomous continuous learning and model adaptation lifecycle by implementing an end-to-end retraining and zero-downtime canary promotion pipeline (`RetrainingDatasetBuilder`, `ChallengerTrainer`, `ChallengerSafetyVerifier`, `ChallengerVerificationReport`). When triggered by surveillance degradation events (`RetrainingTriggerEvent`) or operational CLI commands, this pipeline materializes leakage-safe holdout-separated datasets from matured feedback labels and feature views, automatically trains and tunes candidate challenger models, verifies candidates against multi-dimensional safety criteria (PR-AUC non-regression, calibration ECE bounds, slice disparity parity, net financial cost savings), exports cryptographically signed attestation manifests, and enables zero-downtime canary hot-reloading with automated divergence rollback.

### Scope

1. **Retraining Dataset Materialization (`retraining.py`)**:
   - `RetrainingDatasetBuilder`: joins mature ground-truth feedback records (`MatchedFeedbackRecord` / `DelayedLabelRecord`) with point-in-time feature snapshots (`features.py`) or historical scoring features (`audit.py`).
   - Temporal windowing: strictly applies recommended retraining start/end timestamps and enforces the required holdout temporal gap (`recommended_holdout_gap_seconds`) to guarantee zero future-data leakage.
   - Class balance and minimum sample validation: asserts minimum training instances and minimum confirmed fraud events.
2. **Automated Challenger Training & Tuning (`retraining.py`)**:
   - `ChallengerTrainer`: automatically trains candidate model estimators (`FraudModel` using logistic regression, random forest, or histogram gradient boosting) on the materialized dataset.
   - Evaluates validation split metrics and tunes decision thresholds (`tune_threshold`, `TieredThresholds`).
   - Records full training lineage, dataset fingerprints, hyperparameter configurations, and model metadata.
3. **Multi-Faceted Challenger Verification & Safety Gating (`retraining.py`)**:
   - `ChallengerSafetyVerifier`: compares candidate against champion across rigorous safety gates:
     - Holdout PR-AUC non-regression ($\text{PR-AUC}_{\text{candidate}} \ge \text{PR-AUC}_{\text{champion}} - \epsilon$).
     - Holdout Recall non-regression at target precision or threshold.
     - Expected Calibration Error (ECE) drift check ($\text{ECE} \le \text{tolerance}$).
     - Sub-population slice disparity parity: maximum F1 disparity across transaction slices $\le$ threshold.
     - Expected financial net loss differential: $\Delta \text{Cost} \le 0$.
   - Produces `ChallengerVerificationReport` with overall admission status (`PASSED`, `WARNING`, `FAILED`).
4. **Cryptographic Attestation & Lineage Signing (`retraining.py`, `signing.py`, `trust.py`)**:
   - `export_certified_candidate`: writes artifact directory (`manifest.json`, `metadata.json`, `model.joblib`), signs artifact attestation using a configured Ed25519 signing key, and validates admission readiness via `verify_attestation`.
5. **Zero-Downtime Hot-Reload & Safe Canary Promotion (`api.py`, `routing.py`)**:
   - Dynamic hot-reload: API endpoints to safely load newly trained certified artifacts without restarting the server or dropping in-flight scoring requests.
   - Dynamic canary staging: promotes certified candidate to Challenger status with configurable starting traffic split (e.g. 10%) and active discrepancy safeguards with automatic rollback.
6. **Structured Audit Trail & Redaction (`audit.py`)**:
   - `build_challenger_retrained_audit_event`: logs training metrics, candidate version, dataset fingerprint, and verification report.
   - `build_model_promoted_audit_event`: logs champion-to-challenger promotion, traffic split ratio, and admission signature.
7. **FastAPI Serving & Prometheus Telemetry (`api.py`)**:
   - `POST /v1/retraining/trigger`: accept a `RetrainingTriggerEvent` or trigger retraining on demand.
   - `GET /v1/retraining/status`: inspect active and past retraining jobs, candidate evaluation reports, and admission results.
   - `POST /v1/models/promote`: promote verified candidate to active canary or champion.
   - Prometheus metrics:
     - `fraud_retraining_runs_total{status="success|failed|rejected"}`: counter tracking retraining attempts.
     - `fraud_challenger_verification_status{status="passed|failed"}`: gauge tracking verification outcomes.
     - `fraud_model_promotions_total{promotion_type="canary|champion"}`: counter tracking promotion events.
8. **CLI Orchestration (`cli.py`)**:
   - `fraud-detect auto-retrain`: coordinates end-to-end dataset materialization, candidate training, verification gating, signed attestation export, and optional promotion report generation.
   - Flags: `--trigger-file`, `--audit-log`, `--labels-file`, `--feature-store`, `--candidate-dir`, `--signing-key`, `--fail-on-rejected`, `--output-report`, `--json`.
   - Exit codes: 0 on successful certified promotion, 3 if candidate is rejected by safety gates, 1 on fatal error.
9. **Integration, Test Coverage & Quality Gates**:
   - Comprehensive unit and integration tests across `retraining.py`, `audit.py`, `api.py`, and `cli.py`.
   - Zero lint errors, strict mypy 0 issues, branch coverage $\ge 97.0\%$, packaging and build verification.

### Acceptance Criteria

1. **AC-1 (Retraining Dataset Materialization)**: `RetrainingDatasetBuilder` materializes leak-free tabular datasets from feedback labels and audit logs / feature store adhering strictly to temporal holdout separation and class balance checks.
2. **AC-2 (Automated Challenger Training & Tuning)**: `ChallengerTrainer` fits candidate models on materialized datasets, performs threshold tuning, and records complete training metadata and dataset fingerprints.
3. **AC-3 (Multi-Faceted Challenger Verification & Safety Gating)**: `ChallengerSafetyVerifier` evaluates candidate against champion across PR-AUC, recall, calibration ECE, slice disparity, and financial cost, rejecting candidates that regress beyond configured tolerances.
4. **AC-4 (Cryptographic Attestation & Lineage Signing)**: Certified candidates generate valid, verifiable Ed25519-signed attestation manifests satisfying deployment admission policies.
5. **AC-5 (Zero-Downtime Hot-Reload & Safe Canary Promotion)**: API enables runtime reloading of model artifacts and safe staging of canary traffic without server restart or dropped requests.
6. **AC-6 (Audit Trail, API Endpoints & Telemetry)**: Structured audit events (`challenger_retrained`, `model_promoted`) and Prometheus metrics track retraining executions, safety evaluations, and promotions.
7. **AC-7 (CLI Workflow & Exit Code Gating)**: `fraud-detect auto-retrain` coordinates the closed-loop retraining pipeline with exit code 3 gating on candidate rejection and structured JSON output.
8. **AC-8 (Quality Standards & Zero Regressions)**: Full test suite passes 100%, branch coverage remains $\ge 97.0\%$, Ruff format and check pass cleanly, strict mypy reports 0 errors in all source files, and build/twine checks pass.

### Task List

- [x] Task 1: Create `src/fraud_detection/retraining.py` with domain data models (`RetrainingConfig`, `ChallengerVerificationReport`, `RetrainingStatus`, `RetrainingError`) and `RetrainingDatasetBuilder` with unit tests in `tests/test_retraining.py`.
- [x] Task 2: Implement `ChallengerTrainer` with hyperparameter configuration and threshold tuning in `retraining.py` with tests in `tests/test_retraining.py`.
- [x] Task 3: Implement `ChallengerSafetyVerifier` evaluating PR-AUC, recall, ECE, slice disparity, and cost vs. champion with tests in `tests/test_retraining.py`.
- [x] Task 4: Implement certified artifact export and attestation signing (`export_certified_candidate`) in `retraining.py` with tests in `tests/test_retraining.py`.
- [x] Task 5: Implement audit event builders (`build_challenger_retrained_audit_event`, `build_model_promoted_audit_event`) in `audit.py` with tests in `tests/test_audit.py`.
- [x] Task 6: Implement zero-downtime hot-reload and dynamic canary promotion endpoints and telemetry in `api.py` with tests in `tests/test_api.py`.
- [x] Task 7: Implement CLI command `auto-retrain` in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.


## Phase 38 — Real-Time Entity Link Analysis, Fraud Ring Detection & Graph Feature Aggregation (Done)

### Objective

Detect coordinated fraud syndicates, card-testing botnets, and synthetic identity rings by introducing a real-time in-memory bipartite Entity-Transaction Link Graph (`EntityGraph`), structural graph feature extraction (`GraphFeatureExtractor`), and automated graph community / fraud ring detection algorithms (`FraudRingDetector`, `FraudRingCluster`, `FraudRingReport`). By tracking relationships across cards, devices, IP addresses, merchants, and user identifiers with bounded temporal memory and zero future-data leakage, this phase empowers the scoring pipeline and declarative rules engine to identify multi-entity collusion patterns that evade single-entity velocity thresholds.

### Scope

1. **Domain Data Models & Bipartite Graph Engine (`graph.py`)**:
   - `EntityType` enum: `CARD_ID`, `DEVICE_ID`, `IP_ADDRESS`, `MERCHANT_ID`, `USER_ID`.
   - Typed dataclasses: `EntityNode`, `TransactionNode`, `GraphEdge`, `GraphMetrics`.
   - `EntityGraph`: High-throughput, thread-safe in-memory bipartite transaction-entity graph with temporal sliding window eviction (TTL-based cleanup), edge weights, and strict temporal causality ($t_{\text{link}} \le t_{\text{transaction}}$ without lookahead bias).
   - Inverted adjacency indexing: $O(1)$ amortized lookup from entity to linked transactions and from transaction to linked entities.
2. **Graph Feature Extractor (`graph.py`)**:
   - `GraphFeatureConfig`: configuration for graph feature computation (window durations, target entity types, max hops).
   - Structural graph features for scoring requests:
     - Entity degree centrality: `graph_device_card_count_1h`, `graph_ip_distinct_cards_24h`.
     - 2-hop entity sharing: distinct peer cards sharing any device/IP within window.
     - Graph risk diffusion score: localized personal PageRank / risk score propagation diffusing known fraud risk from chargebacks/historical flags to connected neighborhood nodes.
3. **Automated Fraud Ring & Attack Syndicate Detector (`graph.py`)**:
   - `FraudRingCluster`: detected syndicate ring dataclass with entity cluster members, transaction count, total monetary volume, link density, and ring risk severity (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
   - `FraudRingDetector`:
     - Detects dense bipartite subgraphs (card-device clusters).
     - Detects rapid star-topology card-testing attacks (single device/IP hitting many distinct cards/merchants within seconds).
     - Detects circular transaction cycles (closed payment loops).
     - Generates `FraudRingReport` with detected rings, summary statistics, and recommended actions (`ALLOW`, `CHALLENGE`, `DENY`).
4. **Integration with Decision Pipeline & Rules Engine (`pipeline.py`, `rules.py`)**:
   - Graph feature enrichment integrated with `DecisionPipeline` stage execution (`GraphEnrichmentStageProcessor`).
   - Declarative decision rule condition support for graph attributes (e.g. `graph_ring_size >= 5`, `graph_device_card_count > 10`, `graph_risk_diffusion >= 0.75`).
5. **FastAPI Serving & Operational Telemetry (`api.py`)**:
   - Attach `EntityGraph` and `FraudRingDetector` to `create_app` with configurable parameters (`graph_window_seconds`, `max_graph_nodes`).
   - Dynamic graph updates on transaction ingestion and scoring.
   - Operational endpoints:
     - `GET /v1/graph/stats`: total nodes, edges, active entities, memory footprints.
     - `GET /v1/graph/entity/{entity_type}/{entity_id}`: query entity neighborhood and linked transactions.
     - `GET /v1/graph/rings`: inspect currently detected active fraud rings and severity.
     - `POST /v1/graph/reset`: operational reset for testing/maintenance.
   - Prometheus metrics:
     - `fraud_graph_nodes_total{entity_type=...}`
     - `fraud_graph_edges_total`
     - `fraud_graph_rings_detected_total{severity=...}`
     - `fraud_graph_ring_detection_seconds`
6. **Structured Audit Trail (`audit.py`)**:
   - `build_fraud_ring_detected_audit_event`: audit record when a transaction triggers or belongs to a detected fraud ring.
   - Redaction guarantees (PAN masking for card numbers in graph audit logs).
7. **CLI Orchestration (`cli.py`)**:
   - `fraud-detect graph-rings`: analyzes transaction files or live audit logs to detect fraud rings and card-testing botnets, outputting structured JSON reports or table views.
   - `fraud-detect graph-enrich`: enriches offline datasets with graph-based features for training and evaluation.
8. **Testing, Quality Gates & Zero Regressions**:
   - Full test suite passes 100%, branch coverage remains $\ge 97.0\%$, Ruff format and check pass cleanly, strict mypy reports 0 errors in all source files, and build/twine checks pass.

### Acceptance Criteria

1. **AC-1 (Bipartite Entity-Transaction Graph Engine)**: `EntityGraph` stores and queries bipartite relationships between transactions and heterogeneous entity types (`card_id`, `device_id`, `ip_address`, `merchant_id`, `user_id`) with $O(1)$ indexed neighbor lookups, TTL temporal window eviction, and zero future-data leakage.
2. **AC-2 (Graph Feature Extraction & Risk Diffusion)**: `GraphFeatureExtractor` computes degree centrality, 2-hop shared entity counts, and localized fraud risk diffusion scores without lookahead bias.
3. **AC-3 (Automated Fraud Ring & Attack Detection)**: `FraudRingDetector` detects dense card-device clusters, rapid star-topology card-testing attacks, and circular payment loops, classifying severity and generating structured `FraudRingReport`s.
4. **AC-4 (Pipeline & Decision Rule Integration)**: `DecisionPipeline` supports graph enrichment stage and `RuleSet` conditions evaluate graph metrics (`graph_ring_size`, `graph_device_card_count`, `graph_risk_diffusion`) to drive priority actions.
5. **AC-5 (API Serving & Operational Telemetry)**: FastAPI exposes `/v1/graph/stats`, `/v1/graph/entity/{entity_type}/{entity_id}`, `/v1/graph/rings`, and `/v1/graph/reset` with Prometheus metrics tracking nodes, edges, detected rings, and detection latency.
6. **AC-6 (Structured Audit Trail & Redaction)**: Structured audit events (`fraud_ring_detected`) record detected rings with Luhn-validated PAN masking for card entities.
7. **AC-7 (CLI Workflows)**: `fraud-detect graph-rings` detects fraud rings from transaction data/audit logs with exit code gating, and `fraud-detect graph-enrich` enriches CSV datasets with graph features.
8. **AC-8 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues across all source files, Ruff format and check clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh run view`.

### Exclusions

This phase does not implement distributed graph databases (Neo4j, TigerGraph, Amazon Neptune) or distributed graph neural networks (PyG/DGL); it provides an optimized, thread-safe, in-memory streaming bipartite graph engine and feature extractor suitable for real-time scoring and batch evaluation.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/graph.py` with domain data models (`EntityType`, `EntityNode`, `TransactionNode`, `GraphEdge`, `GraphMetrics`) and `EntityGraph` bipartite engine with unit tests in `tests/test_graph.py`.
- [x] Task 2: Implement `GraphFeatureConfig` and `GraphFeatureExtractor` (degree centrality, 2-hop entity sharing, risk diffusion) in `graph.py` with tests in `tests/test_graph.py`.
- [x] Task 3: Implement `FraudRingCluster`, `FraudRingReport`, and `FraudRingDetector` (bicliques, star card-testing, cycles) in `graph.py` with tests in `tests/test_graph.py`.
- [x] Task 4: Integrate graph features with `rules.py` and `pipeline.py` (`GraphEnrichmentStageProcessor`) with tests in `tests/test_rules.py` and `tests/test_pipeline.py`.
- [x] Task 5: Implement audit event builder `build_fraud_ring_detected_audit_event` in `audit.py` with tests in `tests/test_audit.py`.
- [x] Task 6: Implement graph API endpoints (`/v1/graph/stats`, `/v1/graph/entity/{entity_type}/{entity_id}`, `/v1/graph/rings`, `/v1/graph/reset`) and Prometheus metrics in `api.py` with tests in `tests/test_api.py`.
- [x] Task 7: Implement CLI commands `graph-rings` and `graph-enrich` in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.


## Phase 39 — Real-Time Geographic Geolocation Anomaly Detection, Velocity Speed-of-Travel & IP Geocoding (Done)

### Objective

Defend against cross-border credential stuffing, impossible travel anomalies, and anonymous proxy masking by introducing an in-process, zero-dependency streaming geolocation engine. Calculate geodesic distances (Haversine formula) and apparent physical speed of travel (km/h) between consecutive card or user events, detect physically impossible transit events (e.g. card used in London and New York within 30 minutes), and enrich decision pipelines with geolocation risk factors, proxy detection heuristics, and autonomous mitigation rules.

### Scope

1. **Domain Data Models & Engine (`geolocation.py`)**:
   - `GeoLocationError`: Dedicated exception for coordinates, tracking, and velocity computation errors.
   - `GeoCoordinates`: Latitude, longitude, accuracy radius, country code (ISO 3166-1 alpha-2), city, and postal code.
   - `GeoLocationEvent`: Transaction event with timestamp, entity ID, coordinates, IP address, ASN, and proxy/VPN/Tor flags.
   - `TravelVelocity`: Distance ($d$ km), elapsed time ($\Delta t$ seconds), speed of travel ($v$ km/h), impossible travel flag, cross-border flag, and route metadata.
   - Mathematical functions: `haversine_distance` using spherical WGS 84 mean Earth radius ($R = 6371.0088\text{ km}$), edge clipping against float domain errors; `calculate_travel_velocity` with strict temporal causality ($t_{\text{curr}} \ge t_{\text{prev}}$).
   - In-memory streaming tracker `GeoLocationTracker`: High-throughput, thread-safe sliding window tracking entity movement trajectories, temporal TTL window eviction, capacity bounding, and read-only trajectory assessment.
   - Zero-dependency built-in `IPGeoResolver`: High-performance subnet prefix lookup mapping IP addresses to geographic coordinates, ISO country codes, cities, and proxy/VPN classifications.
   - `GeoFeatureExtractor`: Extracts structured geolocation features (`geo_distance_km`, `geo_speed_kmh`, `geo_time_delta_seconds`, `geo_is_impossible_travel`, `geo_is_cross_border`, `geo_is_proxy`, `geo_country_mismatch`).
2. **Decision Pipeline & Rules Engine Integration (`pipeline.py`, `rules.py`)**:
   - `GeoEnrichmentStageProcessor`: Pluggable stage processor for decision graphs enriching transactions with geolocation telemetry and speed-of-travel metrics.
   - Declarative decision rules: `build_impossible_travel_rule` and condition attributes for `geo_is_impossible_travel`, `geo_speed_kmh`, `geo_is_cross_border`, and `geo_is_proxy`.
3. **Structured Audit Trail & Redaction (`audit.py`)**:
   - `build_impossible_travel_audit_event`: Structured audit record when impossible travel or cross-border velocity threshold is exceeded, including Luhn PAN masking for card entities.
4. **FastAPI Serving & Operational Telemetry (`api.py`)**:
   - Attach `GeoLocationTracker` and `IPGeoResolver` to `create_app` with configurable parameters (`geo_window_seconds`, `geo_max_speed_kmh`).
   - Dynamic location tracking during transaction scoring and evaluation.
   - Operational REST endpoints:
     - `GET /v1/geo/velocity/{entity_id}`: Query recent trajectory, distance, and speed of travel for an entity.
     - `GET /v1/geo/stats`: Summary statistics on tracked entities, recorded events, and detected impossible travel anomalies.
     - `POST /v1/geo/assess`: Read-only velocity and impossible travel risk assessment for candidate events.
     - `POST /v1/geo/reset`: Reset tracker state for testing and operations.
   - Prometheus metrics:
     - `fraud_geo_impossible_travel_total`
     - `fraud_geo_events_total`
     - `fraud_geo_distance_kilometers`
5. **CLI Orchestration (`cli.py`)**:
   - `fraud-detect geo-velocity`: Analyzes transaction files or audit logs to detect impossible travel and cross-border hops, outputting formatted tables or JSON reports with `--fail-on-impossible` exit code gating (code 3).
   - `fraud-detect geo-enrich`: Enriches datasets with geolocation distance, speed, and anomaly features for offline training.
6. **Testing, Quality Gates & Zero Regressions**:
   - Comprehensive unit and integration test coverage across all new modules, preserving $\ge 97.0\%$ branch coverage, clean Ruff format/lint, and strict mypy compliance with zero issues.

### Acceptance Criteria

1. **AC-1 (Domain Models & Haversine Geodesic Engine)**: `GeoCoordinates`, `GeoLocationEvent`, `TravelVelocity`, and `haversine_distance` accurately compute great-circle distances across coordinate edge cases (antipodal, identical, poles) with validated inputs.
2. **AC-2 (Streaming Geolocation Tracker & IP Resolution)**: `GeoLocationTracker` maintains thread-safe sliding window trajectories with temporal eviction, and `IPGeoResolver` performs zero-dependency prefix matching for private/public IP classification and proxy detection.
3. **AC-3 (Geo Feature Extraction & Anomaly Detection)**: `GeoFeatureExtractor` and `calculate_travel_velocity` detect impossible travel ($v > 900\text{ km/h}$) and cross-border transitions without lookahead bias.
4. **AC-4 (Pipeline & Decision Rule Integration)**: `GeoEnrichmentStageProcessor` integrates with `DecisionPipeline` and `build_impossible_travel_rule` evaluates geolocation conditions to trigger priority actions (`DENY`, `CHALLENGE`).
5. **AC-5 (API Serving & Operational Telemetry)**: FastAPI exposes `/v1/geo/velocity/{entity_id}`, `/v1/geo/stats`, `/v1/geo/assess`, and `/v1/geo/reset`, while tracking Prometheus metrics on impossible travel and processed events.
6. **AC-6 (Structured Audit Trail & Redaction)**: Structured audit events (`impossible_travel_detected`) record geolocation anomalies with PCI-DSS compliant Luhn PAN masking.
7. **AC-7 (CLI Workflows)**: `fraud-detect geo-velocity` detects impossible travel with `--fail-on-impossible` exit code gating, and `fraud-detect geo-enrich` enriches CSV datasets with geolocation features.
8. **AC-8 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues across all source files, Ruff format and check clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh run view`.

### Exclusions

This phase does not bundle heavy external multi-gigabyte MaxMind GeoIP binary databases or require third-party paid geolocation API services; it provides an optimized, thread-safe, zero-dependency in-process geolocation and speed-of-travel engine with built-in reference subnet resolution and extensible interface.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/geolocation.py` with domain data models (`GeoLocationError`, `GeoCoordinates`, `GeoLocationEvent`, `TravelVelocity`), Haversine geodesic math, and unit tests in `tests/test_geolocation.py`.
- [x] Task 2: Implement `GeoLocationTracker` (thread-safe sliding window trajectory tracking, temporal TTL eviction, assessment) and `IPGeoResolver` in `geolocation.py` with tests in `tests/test_geolocation.py`.
- [x] Task 3: Implement `GeoFeatureExtractor` and anomaly detection heuristics in `geolocation.py` with tests in `tests/test_geolocation.py`.
- [x] Task 4: Integrate geolocation enrichment with `rules.py` (`build_impossible_travel_rule`) and `pipeline.py` (`GeoEnrichmentStageProcessor`) with tests in `tests/test_rules.py` and `tests/test_pipeline.py`.
- [x] Task 5: Implement audit event builder `build_impossible_travel_audit_event` in `audit.py` with tests in `tests/test_audit.py`.
- [x] Task 6: Implement geolocation API endpoints (`/v1/geo/velocity/{entity_id}`, `/v1/geo/stats`, `/v1/geo/assess`, `/v1/geo/reset`) and Prometheus metrics in `api.py` with tests in `tests/test_api.py`.
- [x] Task 7: Implement CLI commands `geo-velocity` and `geo-enrich` in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.


## Phase 40 — Adaptive Device & Browser Fingerprinting with Anomaly Clustering (Done)

### Objective

Detect advanced bot attacks, automated credential testing, emulator spoofing, and card-cycling fraud syndicates by introducing an in-process, zero-dependency streaming device and browser fingerprinting engine. Extract stable hardware and browser attributes (screen geometry, WebGL capabilities, audio context hashes, platform architecture, user agent consistency), compute adaptive similarity distance metrics (fuzzy hashing, component stability weights, and Jaccard distance), track card-device bipartite associations in thread-safe sliding temporal windows, and detect device spoofing anomalies (headless browsers, emulator environments, high-frequency card cycling across identical hardware, and rapid device cycling on single accounts).

### Scope

1. **Domain Data Models & Fingerprinting Engine (`device.py`)**:
   - `DeviceFingerprintError`: Dedicated exception hierarchy for fingerprint validation, parsing, and tracking errors.
   - `ScreenGeometry`: Normalized screen resolution, color depth, and device pixel ratio dataclass.
   - `DeviceFingerprint`: Canonical attributes representing browser and hardware environment (device ID, user agent, OS platform, browser family, screen geometry, language, timezone offset, hardware concurrency, device memory, WebGL vendor/renderer, canvas hash, audio hash, touch capability, webdriver flag, plugins count).
   - `DeviceHasher`: Normalization and cryptographic fuzzy hashing of client signatures (canonical SHA-256 fingerprint hash and stability-weighted bit-vectors).
   - `calculate_fingerprint_similarity`: Composite similarity score $[0.0, 1.0]$ weighted by attribute stability (hardware > screen > browser/UA).
   - `calculate_jaccard_similarity` & `calculate_hamming_distance`.
2. **In-Memory Streaming Device Tracker & Anomaly Heuristics (`device.py`)**:
   - `DeviceTrackerConfig`: Configurable parameters (`window_seconds`, `max_devices`, `card_cycling_threshold`, `device_cycling_threshold`, `min_entropy_threshold`).
   - `DeviceProfile`: Thread-safe tracking of observed cards, transaction count, first/last seen timestamps, known fingerprints, and emulator flags.
   - `DeviceTracker`: Thread-safe sliding temporal window tracking card-to-device and device-to-card mappings with TTL eviction and bounded capacity.
   - `DeviceAnomalyReport`: Structure holding anomaly classification (`is_emulator`, `is_card_cycling`, `is_device_cycling`, `is_spoofed`), severity (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and risk details.
   - `detect_emulator_signatures`: Heuristics checking webdriver presence, headless user-agents, impossible screen geometry, unrealistic concurrency/memory, and missing canvas/WebGL with desktop UA.
   - `calculate_fingerprint_entropy`: Shannon entropy calculation across discrete fingerprint components.
   - `DeviceFeatureExtractor`: Extracts structured device features (`device_seen_count`, `device_distinct_cards_24h`, `device_card_distinct_devices_24h`, `device_is_emulator`, `device_entropy_score`, `device_is_card_cycling`, `device_is_device_cycling`).
3. **Decision Pipeline & Rules Engine Integration (`rules.py`, `pipeline.py`)**:
   - `build_device_emulator_rule`: Declarative rule denying or challenging transactions from headless/emulator devices.
   - `build_device_card_cycling_rule`: Declarative rule denying transactions originating from devices with $\ge N$ distinct cards.
   - `DeviceEnrichmentStageProcessor`: Stage processor in `pipeline.py` executing device enrichment within the Decision DAG.
   - Integration into `create_default_fraud_pipeline`.
4. **Structured Audit Trail & Redaction (`audit.py`)**:
   - `build_device_anomaly_audit_event`: Structured audit record with sanitized hardware profiles (redacting raw PII/card numbers with Luhn PAN masking, hashing sensitive identifiers).
5. **FastAPI Serving & Operational Telemetry (`api.py`)**:
   - Wire `DeviceTracker` and `DeviceFeatureExtractor` into `create_app`.
   - Operational endpoints (`GET /v1/device/stats`, `GET /v1/device/profile/{device_id}`, `POST /v1/device/assess`, `POST /v1/device/reset`).
   - Prometheus metrics (`fraud_device_anomalies_total`, `fraud_device_tracked_devices_total`, `fraud_device_evaluations_total`).
6. **CLI Workflows (`cli.py`)**:
   - `fraud-detect device-clusters`: Analyzes transactions/audit logs to detect device clusters, emulator bot attacks, and card-cycling rings with `--fail-on-anomaly` exit code gating (code 3).
   - `fraud-detect device-enrich`: Enriches transaction datasets with device fingerprinting features for offline training and evaluation.
7. **Testing, Quality Gates & Zero Regressions**:
   - Comprehensive unit and integration test coverage across `tests/test_device.py`, `tests/test_rules.py`, `tests/test_pipeline.py`, `tests/test_audit.py`, `tests/test_api.py`, `tests/test_cli.py`.
   - 100% test pass rate, branch coverage $\ge 97.0\%$, Ruff format and check clean, strict mypy 0 issues across all source files, build and twine valid.

### Acceptance Criteria

1. **AC-1 (Domain Models & Hash Normalization)**: `DeviceFingerprint` models client hardware/software attributes with robust fuzzy hashing, canonical normalization, and bounded similarity metrics.
2. **AC-2 (Streaming Device Tracker & Anomaly Heuristics)**: `DeviceTracker` tracks card-to-device and device-to-card linkages with sliding window TTL eviction and detects emulator, card-cycling, and device-cycling anomalies.
3. **AC-3 (Feature Extraction & Entropy Scoring)**: `DeviceFeatureExtractor` computes 7 structured features (`device_seen_count`, `device_distinct_cards_24h`, `device_card_distinct_devices_24h`, `device_is_emulator`, `device_entropy_score`, `device_is_card_cycling`, `device_is_device_cycling`) and Shannon entropy without lookahead bias.
4. **AC-4 (Pipeline & Decision Rule Integration)**: `DeviceEnrichmentStageProcessor` wires device risk features into decision graphs and evaluates declarative emulator and card-cycling rules (`build_device_emulator_rule`, `build_device_card_cycling_rule`).
5. **AC-5 (Audit Trail & Sanitization)**: Emits structured device audit events (`build_device_anomaly_audit_event`) with privacy-compliant Luhn PAN masking.
6. **AC-6 (API Serving & Telemetry)**: FastAPI surfaces `/v1/device/*` operational endpoints and exports Prometheus counters/gauges tracking tracked devices, evaluations, and anomaly types.
7. **AC-7 (CLI Workflows & Gating)**: `fraud-detect device-clusters` and `fraud-detect device-enrich` CLI commands execute with CSV/JSON support and `--fail-on-anomaly` exit code 3 gating.
8. **AC-8 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues across all source files, Ruff format and check clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh run view`.

### Exclusions

This phase does not embed client-side JavaScript injection libraries or heavy browser automation frameworks (e.g. Playwright / Selenium); it provides an optimized, thread-safe, zero-dependency in-process device fingerprint normalization, similarity clustering, and anomaly detection engine.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/device.py` with domain data models (`DeviceFingerprintError`, `ScreenGeometry`, `DeviceFingerprint`) and unit tests in `tests/test_device.py`.
- [x] Task 2: Implement `DeviceHasher`, canonical hashing, and similarity/distance metrics (`calculate_fingerprint_similarity`, `calculate_jaccard_similarity`, `calculate_hamming_distance`) in `device.py` with tests in `tests/test_device.py`.
- [x] Task 3: Implement `DeviceTrackerConfig`, `DeviceProfile`, `DeviceAnomalyReport`, and `DeviceTracker` in `device.py` with tests in `tests/test_device.py`.
- [x] Task 4: Implement `detect_emulator_signatures`, `calculate_fingerprint_entropy`, and `DeviceFeatureExtractor` in `device.py` with tests in `tests/test_device.py`.
- [x] Task 5: Integrate device features with `rules.py` (`build_device_emulator_rule`, `build_device_card_cycling_rule`) and `pipeline.py` (`DeviceEnrichmentStageProcessor`) with tests in `tests/test_rules.py` and `tests/test_pipeline.py`.
- [x] Task 6: Implement audit event builder `build_device_anomaly_audit_event` in `audit.py` with tests in `tests/test_audit.py`.
- [x] Task 7: Implement device API endpoints (`/v1/device/stats`, `/v1/device/profile/{device_id}`, `/v1/device/assess`, `/v1/device/reset`) and Prometheus metrics in `api.py` with tests in `tests/test_api.py`.
- [x] Task 8: Implement CLI commands `device-clusters` and `device-enrich` in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 9: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.


## Phase 41 — Real-Time Merchant & MCC Risk Profiling, Chargeback Surveillance & Bust-Out Anomaly Detection (Done)

### Objective

Detect merchant collusion, excessive chargeback breaches, terminal bust-out surges, and micro-transaction card-testing enumeration by introducing an in-process, zero-dependency streaming merchant and ISO 18245 Merchant Category Code (`MCC`) risk profiling engine (`merchant.py`). Compute Empirical Bayes (Beta-Binomial) credibility-smoothed merchant fraud rates, Wilson score upper confidence bounds, online Welford ticket-size Z-scores, and sliding-window merchant velocity profiles, wired into the Decision DAG, declarative rules, structured audit trail, FastAPI endpoints, Prometheus metrics, and CLI workflows.

### Scope

1. **Domain Models, MCC Taxonomy & Empirical Bayes Smoothing (`merchant.py`)**:
   - `MerchantRiskError`, `MCCCategory`, `MCCRiskProfile`, `resolve_mcc_profile`.
   - `calculate_empirical_bayes_fraud_rate` and `calculate_wilson_upper_bound`.
   - `MerchantTransactionEvent`, `MerchantTrackerConfig`, `MerchantProfile`, `MerchantAnomalyReport`, and thread-safe `MerchantTracker` with sliding temporal window eviction, LRU capacity bounding, and Welford online ticket statistics.
   - `MerchantFeatureExtractor`: Sequential zero-lookahead extraction of 8 merchant risk features (`merchant_tx_count_24h`, `merchant_smoothed_fraud_rate`, `merchant_mcc_risk_score`, `merchant_amount_zscore`, `merchant_distinct_cards_24h`, `merchant_micro_tx_ratio`, `merchant_is_high_chargeback`, `merchant_is_bust_out_surge`).
2. **Decision Pipeline & Declarative Rules Integration (`rules.py`, `pipeline.py`)**:
   - `build_merchant_chargeback_rule` and `build_merchant_bust_out_rule` in `rules.py`.
   - `MerchantEnrichmentStageProcessor` in `pipeline.py` and integration with `create_default_fraud_pipeline`.
3. **Structured Audit Trail & PCI-DSS Redaction (`audit.py`)**:
   - `build_merchant_anomaly_audit_event` emitting `fraud.merchant.anomaly_detected` with Luhn PAN masking.
4. **FastAPI Serving & Prometheus Telemetry (`api.py`)**:
   - Endpoints `GET /v1/merchant/stats`, `GET /v1/merchant/profile/{merchant_id}`, `POST /v1/merchant/assess`, and `POST /v1/merchant/reset`.
   - Prometheus metrics `fraud_merchant_anomalies_total`, `fraud_merchant_evaluations_total`, and `fraud_merchant_tracked_merchants_total`.
5. **CLI Orchestration (`cli.py`)**:
   - `fraud-detect merchant-surveillance` (with `--fail-on-anomaly` exit code 3) and `fraud-detect merchant-enrich`.

### Acceptance Criteria

1. **AC-1 (MCC Taxonomy & Empirical Bayes Smoothing)**: `resolve_mcc_profile`, `calculate_empirical_bayes_fraud_rate`, and `calculate_wilson_upper_bound` compute validated risk scores and smoothed rates across edge cases.
2. **AC-2 (Streaming Merchant Tracker & Anomaly Heuristics)**: `MerchantTracker` tracks sliding-window events, Welford ticket stats, distinct cards, micro-tx ratios, chargeback breaches, and bust-out surges with TTL and LRU bounds.
3. **AC-3 (Zero-Lookahead Feature Extraction)**: `MerchantFeatureExtractor` extracts 8 structured merchant features sequentially without future-data leakage.
4. **AC-4 (Pipeline & Decision Rule Integration)**: `MerchantEnrichmentStageProcessor` and `build_merchant_chargeback_rule` / `build_merchant_bust_out_rule` integrate with the Decision DAG and `RuleSet`.
5. **AC-5 (Structured Audit Trail & Redaction)**: `build_merchant_anomaly_audit_event` emits redacted `fraud.merchant.anomaly_detected` events with Luhn PAN masking.
6. **AC-6 (API Serving & Operational Telemetry)**: FastAPI exposes `/v1/merchant/*` endpoints and updates Prometheus counters/gauges.
7. **AC-7 (CLI Workflows & Gating)**: `fraud-detect merchant-surveillance` and `fraud-detect merchant-enrich` support CSV/JSON inputs and `--fail-on-anomaly` exit code 3 gating.
8. **AC-8 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `build`, `twine check dist/*`.
- Remote CI workflow runs monitored via `gh run list` and `gh run view`.

### Exclusions

Does not integrate external commercial merchant onboarding KYB APIs or card-network Master Alert systems (MATCH/TMF); provides a self-contained, in-process streaming merchant risk and chargeback surveillance engine.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/merchant.py` with `MerchantRiskError`, `MCCCategory`, `MCCRiskProfile`, `resolve_mcc_profile`, and unit tests in `tests/test_merchant.py`.
- [x] Task 2: Implement `calculate_empirical_bayes_fraud_rate`, `calculate_wilson_upper_bound`, and `MerchantTransactionEvent` in `merchant.py` with tests in `tests/test_merchant.py`.
- [x] Task 3: Implement `MerchantTrackerConfig`, `MerchantProfile`, `MerchantAnomalyReport`, and `MerchantTracker` in `merchant.py` with tests in `tests/test_merchant.py`.
- [x] Task 4: Implement `MerchantFeatureExtractor` in `merchant.py` with sequential batch/single extraction and tests in `tests/test_merchant.py`.
- [x] Task 5: Integrate merchant rules (`build_merchant_chargeback_rule`, `build_merchant_bust_out_rule`) in `rules.py` and `MerchantEnrichmentStageProcessor` in `pipeline.py` with tests.
- [x] Task 6: Implement `build_merchant_anomaly_audit_event` in `audit.py` with tests in `tests/test_audit.py`.
- [x] Task 7: Implement `/v1/merchant/*` API endpoints and Prometheus telemetry in `api.py` with tests in `tests/test_api.py`.
- [x] Task 8: Implement `merchant-surveillance` and `merchant-enrich` CLI commands in `cli.py` with tests in `tests/test_cli.py`.
- [x] Task 9: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.

### Delivery Record

- **Status**: Completed across 23 micro-commits.
- **Verification**: 100% test pass rate (1,045 tests passed), branch coverage 97.04% (exceeding 97.0% gate), strict mypy 0 issues across 26 source files, Ruff format and check clean, pip-audit 0 vulnerabilities, wheel build and twine check valid, signed admission verification passed.
- **Artifacts Delivered**:
  - `src/fraud_detection/merchant.py`: ISO 18245 MCC risk taxonomy, Beta-Binomial Empirical Bayes smoothing, Wilson score confidence bounds, sliding-window `MerchantTracker` with online Welford ticket-size statistics, and zero-lookahead `MerchantFeatureExtractor`.
  - `src/fraud_detection/rules.py` & `src/fraud_detection/pipeline.py`: Declarative merchant rules (`build_merchant_chargeback_rule`, `build_merchant_bust_out_rule`) and Decision DAG stage processor (`MerchantEnrichmentStageProcessor`).
  - `src/fraud_detection/audit.py`: `build_merchant_anomaly_audit_event` with Luhn PAN masking.
  - `src/fraud_detection/api.py`: Endpoints `/v1/merchant/stats`, `/v1/merchant/profile/{merchant_id}`, `/v1/merchant/assess`, `/v1/merchant/reset`, and Prometheus telemetry.
  - `src/fraud_detection/cli.py`: CLI commands `merchant-surveillance` and `merchant-enrich` with `--fail-on-anomaly` gate.


## Phase 42 — Multi-Tenant Policy Partitioning, Dynamic Rule Federation & Account Isolation (Done)

### Objective

Enable secure multi-organization payment processing and SaaS fraud gateway hosting by introducing an in-process, zero-dependency multi-tenant policy partitioning and dynamic rule federation subsystem (`tenant.py`). Provide tenant-scoped risk profiles with customizable decision thresholds, federated declarative rule inheritance (`OVERRIDE_ONLY`, `INHERIT_AND_OVERRIDE`, `ISOLATED`), isolated DAG stage processing without cross-tenant state leakage, tenant-partitioned structured audit logs, FastAPI request resolution (`X-Tenant-ID`), Prometheus multi-tenant telemetry, and CLI tenant validation and evaluation workflows.

### Scope

1. **Domain Models, Tenant Taxonomy & Profiles (`tenant.py`)**:
   - `TenantError`: Root exception hierarchy for tenant validation, resolution, and authorization failures.
   - `TenantTier` (`FREE`, `STANDARD`, `PREMIUM`, `ENTERPRISE`), `RuleInheritanceMode` (`OVERRIDE_ONLY`, `INHERIT_AND_OVERRIDE`, `ISOLATED`), and `TenantStatus` (`ACTIVE`, `SUSPENDED`, `DEPRECATED`).
   - `TenantRiskProfile`: Custom score thresholds (`decline_threshold`, `challenge_threshold`, `review_threshold`), custom velocity limits, feature overrides, and tenant metadata.
   - `TenantContext`: Scoped runtime execution context (`tenant_id`, `tier`, `status`, `risk_profile`, `rate_limit_rpm`, `created_at`).
2. **Tenant Registry & Rule Federation Engine (`tenant.py`)**:
   - `TenantRegistryConfig` and thread-safe `TenantRegistry` with LRU eviction, fallback tenant configuration, registration, lifecycle updates, and serialized export/import.
   - `resolve_tenant_ruleset`: Dynamically compiles federated rule sets by merging baseline system rules with tenant-specific overrides according to `RuleInheritanceMode`.
3. **Pipeline & Decision DAG Stage Processor (`pipeline.py`)**:
   - `TenantPartitionStageProcessor`: Context-aware pipeline stage processor binding the active `TenantContext` to the transaction evaluation graph, evaluating tenant rules and applying tenant decision thresholds.
4. **Structured Audit Trail & Tenant Namespacing (`audit.py`)**:
   - `build_tenant_audit_event`: Emits `fraud.tenant.policy_evaluated` and enriches decision audit records with `tenant_id` and `tenant_tier`.
5. **FastAPI Serving & Multi-Tenant Telemetry (`api.py`)**:
   - Dependency header resolution (`X-Tenant-ID`, `X-Tenant-Tier`) with fallback to default tenant.
   - Endpoints `GET /v1/tenants`, `GET /v1/tenants/{tenant_id}`, `POST /v1/tenants`, `POST /v1/tenants/{tenant_id}/status`.
   - Prometheus metrics `fraud_tenant_evaluations_total` and `fraud_tenant_rule_overrides_total`.
6. **CLI Orchestration (`cli.py`)**:
   - `fraud-detect tenant-list`, `fraud-detect tenant-validate`, and `fraud-detect tenant-eval`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Validation)**: `TenantContext`, `TenantRiskProfile`, and validation logic correctly handle valid and invalid configurations, boundary thresholds, and status transitions.
2. **AC-2 (Thread-Safe Tenant Registry)**: `TenantRegistry` supports concurrent registration, lookup, fallback handling, capacity bounding, and serialization with zero race conditions.
3. **AC-3 (Dynamic Rule Federation)**: `resolve_tenant_ruleset` correctly federates rules under `OVERRIDE_ONLY`, `INHERIT_AND_OVERRIDE`, and `ISOLATED` modes with deterministic precedence.
4. **AC-4 (Pipeline Stage Integration)**: `TenantPartitionStageProcessor` integrates with the Decision DAG, enforces tenant thresholds, and isolates evaluation without state contamination.
5. **AC-5 (Tenant Audit Trail)**: Emits structured `fraud.tenant.policy_evaluated` audit records with tenant metadata.
6. **AC-6 (API Serving & Multi-Tenant Telemetry)**: FastAPI resolves tenant headers, exposes tenant CRUD endpoints, and updates Prometheus tenant metrics.
7. **AC-7 (CLI Tenant Workflows)**: `fraud-detect tenant-list`, `tenant-validate`, and `tenant-eval` run with standard exits and JSON/table reporting.
8. **AC-8 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not implement external identity providers (OAuth2/SAML/OIDC JWT validation is left to gateway layer per SECURITY.md); focuses on in-process tenant context isolation, policy federation, and execution safety.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/tenant.py` with domain data models (`TenantError`, `TenantTier`, `RuleInheritanceMode`, `TenantStatus`, `TenantContext`, `TenantRiskProfile`) and unit tests in `tests/test_tenant.py`.
- [x] Task 2: Implement `TenantRegistryConfig`, `TenantRegistry`, and thread-safe registry operations in `src/fraud_detection/tenant.py` with unit tests.
- [x] Task 3: Implement `resolve_tenant_ruleset` and dynamic rule federation in `src/fraud_detection/tenant.py` with unit tests.
- [x] Task 4: Implement `TenantPartitionStageProcessor` in `src/fraud_detection/pipeline.py` and integrate with decision pipeline with unit tests in `tests/test_pipeline.py`.
- [x] Task 5: Implement `build_tenant_audit_event` in `src/fraud_detection/audit.py` with unit tests in `tests/test_audit.py`.
- [x] Task 6: Implement tenant resolution dependency, `/v1/tenants/*` endpoints, and Prometheus metrics in `src/fraud_detection/api.py` with tests in `tests/test_api.py`.
- [x] Task 7: Implement `tenant-list`, `tenant-validate`, and `tenant-eval` CLI commands in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.

### Delivery Record

- **Delivered Deliverables**:
  - `src/fraud_detection/tenant.py`: Domain data models (`TenantContext`, `TenantRiskProfile`, `TenantRegistry`, `TenantRegistryConfig`, `TenantTier`, `TenantStatus`, `RuleInheritanceMode`, `TenantError` hierarchy) and dynamic rule federation engine (`resolve_tenant_ruleset`).
  - `src/fraud_detection/pipeline.py`: `TenantPartitionStageProcessor` stage node binding tenant context to Decision DAG execution without cross-tenant leakage, dynamically injecting tenant decision thresholds into `ActionAggregatorStageProcessor`.
  - `src/fraud_detection/audit.py`: `build_tenant_audit_event` generating structured `fraud.tenant.policy_evaluated` records with automated PCI-DSS compliant Luhn PAN masking.
  - `src/fraud_detection/api.py`: FastAPI endpoints (`GET /v1/tenants`, `GET /v1/tenants/{id}`, `POST /v1/tenants`, `POST /v1/tenants/{id}/status`, `DELETE /v1/tenants/{id}`), `X-Tenant-ID` header resolution in `/score` and `/predict`, 403 enforcement for suspended tenants, and Prometheus metrics (`fraud_tenant_evaluations_total`, `fraud_tenant_rule_overrides_total`).
  - `src/fraud_detection/cli.py`: Typer CLI commands `tenant-list`, `tenant-validate`, and `tenant-eval` supporting JSON and ASCII table output.
  - Test suites: `tests/test_tenant.py` (16 unit tests), `tests/test_pipeline.py` (2 integration tests), `tests/test_audit.py` (1 unit test), `tests/test_api.py` (tenant endpoint integration test), `tests/test_cli.py` (tenant CLI workflow test).
- **Verification Evidence**:
  - Ruff format & lint: 0 issues across all files.
  - Mypy: 0 type errors across strict typing.
  - Test coverage: $\ge 97.0\%$ branch coverage across package.
  - Artifact build: wheel and sdist cleanly validated with twine.


## Phase 43 — Asynchronous Real-Time Event Bus & Streaming Webhook Dispatcher (Done)

### Objective

Deliver an in-process, zero-dependency asynchronous streaming event bus and resilient webhook dispatch engine (`events.py`) for multi-tenant payment gateways and external fraud alert consumers. Support decoupled publish-subscribe semantics, tenant-isolated event queues, HMAC-SHA256 request signing, exponential backoff with full jitter, circuit breaking against unresponsive webhook endpoints, dead-letter queue (DLQ) persistent retention and replay, Decision DAG event emission, FastAPI webhook subscription management endpoints (`/v1/webhooks/*`), Prometheus event metrics, and CLI inspection and replay tools (`webhook-list`, `webhook-test`, `webhook-replay-dlq`).

### Scope

1. **Domain Event Models, Taxonomy & Subscriptions (`events.py`)**:
   - `EventError` hierarchy (`SubscriptionError`, `DispatchError`, `SignatureVerificationError`, `DeadLetterQueueError`).
   - `EventType` (`TRANSACTION_SCORED`, `DECISION_DENIED`, `DECISION_CHALLENGED`, `DECISION_REVIEW`, `FRAUD_RING_DETECTED`, `MERCHANT_ANOMALY_DETECTED`, `GEOGRAPHIC_ANOMALY_DETECTED`, `MODEL_PROMOTED`, `TENANT_STATUS_CHANGED`).
   - `EventDeliveryStatus` (`PENDING`, `DELIVERED`, `FAILED`, `DEAD_LETTER`, `FILTERED`).
   - `FraudDomainEvent`: Immutable event record (`event_id`, `event_type`, `tenant_id`, `timestamp`, `payload`, `traceparent`).
   - `WebhookSubscription`: Webhook endpoint registration (`subscription_id`, `tenant_id`, `target_url`, `secret_token`, `subscribed_events`, `is_active`, `max_retries`, `timeout_seconds`, `created_at`).
2. **HMAC-SHA256 Payload Signing & Redaction (`events.py`)**:
   - Standardized `X-Fraud-Signature: t={timestamp},v1={hmac_hex}` signature generation and verification with timestamp tolerance.
   - Payload sanitization guaranteeing PCI-DSS compliant Luhn PAN masking and credential redaction.
3. **Resilient Webhook Dispatcher & Dead-Letter Queue (`events.py`)**:
   - `DispatchConfig`: Retry policy parameters (`max_retries=3`, `initial_backoff_seconds=1.0`, `backoff_multiplier=2.0`, `max_backoff_seconds=30.0`, `jitter=True`, `dlq_max_size=10_000`).
   - `DeadLetterQueue`: Thread-safe, bounded DLQ recording delivery failures with cause, timestamp, and replay capabilities.
   - `WebhookDispatcher`: Asynchronous/threaded delivery worker with per-endpoint circuit breaking and backoff retry loop.
4. **Pipeline & DAG Integration (`events.py`, `pipeline.py`)**:
   - `EventBus`: Thread-safe publish-subscribe bus supporting synchronous and asynchronous subscribers, topic/event filtering, and tenant partitioning.
   - Decision DAG event emission hook publishing transaction outcomes without latency impact on scoring.
5. **FastAPI Serving & Telemetry (`api.py`)**:
   - Endpoints `GET /v1/webhooks`, `POST /v1/webhooks`, `GET /v1/webhooks/{subscription_id}`, `DELETE /v1/webhooks/{subscription_id}`, `POST /v1/webhooks/{subscription_id}/test`, `GET /v1/webhooks/dlq`, `POST /v1/webhooks/dlq/replay`.
   - Prometheus metrics `fraud_event_bus_published_total`, `fraud_webhook_dispatches_total`, `fraud_webhook_dispatch_duration_seconds`, `fraud_webhook_dlq_size`.
6. **CLI Workflows (`cli.py`)**:
   - `fraud-detect webhook-list`, `fraud-detect webhook-test`, `fraud-detect webhook-replay-dlq`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Validation)**: `FraudDomainEvent`, `WebhookSubscription`, and event taxonomy validate types, URIs, and field constraints with complete exception hierarchy.
2. **AC-2 (HMAC-SHA256 Webhook Signing & Sanitization)**: Webhook payloads generate valid `X-Fraud-Signature` headers with replay-attack protection, verification against secret tokens, and automated Luhn PAN masking.
3. **AC-3 (Resilient Webhook Dispatcher & DLQ)**: Dispatcher retries failures with exponential backoff and jitter, tracks circuit breaking on failing endpoints, and routes exhausted attempts to bounded `DeadLetterQueue`.
4. **AC-4 (Event Bus & DAG Integration)**: `EventBus` broadcasts domain events to registered subscribers by topic and tenant; Decision DAG pipeline optionally publishes scoring and decision outcomes.
5. **AC-5 (API Serving & Prometheus Telemetry)**: FastAPI surfaces `/v1/webhooks/*` CRUD and DLQ endpoints, executes test pings, and records Prometheus delivery and publication counters.
6. **AC-6 (CLI Webhook Workflows)**: CLI commands `webhook-list`, `webhook-test`, and `webhook-replay-dlq` run with standard exit codes and JSON/table reporting.
7. **AC-7 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not implement external message brokers (Kafka/RabbitMQ/Redis Streams) as external server dependencies; delivers an in-process, zero-dependency streaming bus and HTTP dispatcher that operates natively within single or horizontally scaled gateway nodes.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/events.py` with domain event models (`EventType`, `EventDeliveryStatus`, `FraudDomainEvent`, `WebhookSubscription`, `EventError` hierarchy) and unit tests in `tests/test_events.py`.
- [x] Task 2: Implement HMAC-SHA256 signature generation/verification and PCI-DSS payload sanitization in `src/fraud_detection/events.py` with unit tests.
- [x] Task 3: Implement `DeadLetterQueue`, `DispatchConfig`, and `WebhookDispatcher` with jittered exponential backoff and circuit breaking in `src/fraud_detection/events.py` with unit tests.
- [x] Task 4: Implement in-memory thread-safe `EventBus` and Decision DAG event publisher in `src/fraud_detection/events.py` and `src/fraud_detection/pipeline.py` with unit tests.
- [x] Task 5: Implement `/v1/webhooks/*` endpoints, test ping dispatcher, and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 6: Implement CLI commands `webhook-list`, `webhook-test`, and `webhook-replay-dlq` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate.

### Delivery Record

- **Delivered**: 2026-10-31
- **Branch**: `phase/webhook-event-dispatcher`
- **Pull Request**: [#24](https://github.com/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection/pull/24)
- **Primary Modules**: `src/fraud_detection/events.py`, `src/fraud_detection/pipeline.py`, `src/fraud_detection/api.py`, `src/fraud_detection/cli.py`
- **Test Modules**: `tests/test_events.py`, `tests/test_pipeline.py`, `tests/test_api.py`, `tests/test_cli.py`
- **Verification Gates**: 100% Green local CI parity, $\ge 97.0\%$ branch coverage, 0 mypy issues, Ruff formatted, pip-audit clean, wheel build and twine valid.


## Phase 44 — Risk-Based Step-Up Authentication & Challenge Orchestration (Done)

### Objective

Deliver an in-process, zero-dependency strong customer authentication (SCA) step-up challenge and 3-D Secure (3DS 2.3) orchestration engine (`challenge.py`) for fraud mitigation friction. Support risk-based friction triggers, cryptographically secure OTP generation, constant-time verification, multi-channel challenge methods (`SMS_OTP`, `EMAIL_OTP`, `TOTP`, `BIOMETRIC_PUSH`, `KBA_SECURITY_QUESTIONS`, `OUT_OF_BAND`), brute-force lockout, rate-limited resends, Decision DAG challenge stage node, EventBus challenge event emission, REST API management (`/v1/challenges/*`), Prometheus telemetry metrics, and CLI inspection tools (`challenge-create`, `challenge-verify`, `challenge-inspect`).

### Scope

1. **Domain Models, Challenge Methods & Status Taxonomy (`challenge.py`)**:
   - `ChallengeError` hierarchy (`ChallengeSessionNotFoundError`, `ChallengeExpiredError`, `ChallengeLockedOutError`, `ChallengeMaxAttemptsExceededError`, `InvalidChallengeTokenError`, `RateLimitExceededError`).
   - `ChallengeMethod` (`SMS_OTP`, `EMAIL_OTP`, `TOTP`, `BIOMETRIC_PUSH`, `KBA_SECURITY_QUESTIONS`, `OUT_OF_BAND`).
   - `ChallengeStatus` (`PENDING`, `VERIFIED`, `FAILED`, `EXPIRED`, `LOCKED_OUT`, `CANCELLED`).
   - `ChallengeSession`: Immutable record tracking `challenge_id`, `transaction_id`, `user_id`, `tenant_id`, `method`, `target_masked`, `token_hash`, `token_salt`, `attempts_count`, `max_attempts`, `status`, `expires_at`, `created_at`, `verified_at`, `metadata`.
2. **Cryptographic OTP Generation & Timing-Attack Proof Verification (`challenge.py`)**:
   - Cryptographically secure pseudorandom token/OTP generation (`secrets.SystemRandom`).
   - Constant-time HMAC-SHA256 token hashing and verification protecting against side-channel and timing attacks.
   - Channel destination redaction/masking (e.g., `+1 ***-***-1234` or `u***@example.com`).
3. **Challenge Policy & Thread-Safe Challenge Manager (`challenge.py`)**:
   - `ChallengePolicy`: Configurable per-tenant TTL, max attempts, lockout duration, and resend cooldown.
   - `ChallengeStore`: Bounded, thread-safe session store with multi-index lookup (by session, transaction, and user).
   - `ChallengeManager`: Session lifecycle management (`create_challenge`, `verify_challenge`, `resend_challenge`, `cancel_challenge`, `prune_expired`).
4. **Decision DAG & EventBus Integration (`pipeline.py`, `events.py`)**:
   - Extended `EventType` with `CHALLENGE_ISSUED`, `CHALLENGE_VERIFIED`, `CHALLENGE_FAILED`, `CHALLENGE_EXPIRED`.
   - `ActionAggregatorStageProcessor` / `ChallengeOrchestratorStageProcessor` issuing challenges when pipeline decision action is `CHALLENGE` or `STEP_UP`.
   - Automated event broadcasting over `EventBus`.
5. **FastAPI Serving & Observability (`api.py`)**:
   - REST endpoints: `POST /v1/challenges`, `GET /v1/challenges/{challenge_id}`, `POST /v1/challenges/{challenge_id}/verify`, `POST /v1/challenges/{challenge_id}/resend`.
   - Prometheus metrics: `fraud_challenges_issued_total`, `fraud_challenges_verified_total`, `fraud_challenges_failed_total`, `fraud_challenge_verification_duration_seconds`.
6. **CLI Workflows (`cli.py`)**:
   - `fraud-detect challenge-create`, `fraud-detect challenge-verify`, `fraud-detect challenge-inspect`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomy)**: `ChallengeSession`, `ChallengeMethod`, and `ChallengeStatus` validate invariants, payload schema, and raise descriptive domain exceptions on bounds violations.
2. **AC-2 (Cryptographic OTP & Constant-Time Verification)**: Token generation is cryptographically secure, target destinations are masked, and token verification utilizes constant-time comparison immune to timing attacks.
3. **AC-3 (Thread-Safe Challenge Manager & Policy Lifecycle)**: `ChallengeManager` enforces TTL expiration, max attempts thresholding, brute-force lockout, and resend cooldown periods across concurrent requests.
4. **AC-4 (Decision DAG & EventBus Integration)**: Pipeline DAG triggers challenge session generation on `CHALLENGE` actions, attaching challenge metadata to decisions and broadcasting `CHALLENGE_*` events to `EventBus`.
5. **AC-5 (REST API Endpoints & Telemetry)**: FastAPI exposes `/v1/challenges/*` endpoints for issuance, inspection, verification, and resend, exporting Prometheus metrics and adhering to tenant isolation.
6. **AC-6 (CLI Workflows)**: CLI commands `challenge-create`, `challenge-verify`, and `challenge-inspect` provide deterministic ASCII table and JSON formatting with standard exit codes.
7. **AC-7 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not implement telecom SMS/Email carrier gateways (Twilio, SendGrid, etc.) as hard runtime dependencies; provides an in-process, pluggable notification adapter interface with built-in mock/memory carrier for hermetic testing and deterministic verification.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/challenge.py` with domain data models (`ChallengeError` hierarchy, `ChallengeMethod`, `ChallengeStatus`, `ChallengeSession`) and unit tests in `tests/test_challenge.py`.
- [x] Task 2: Implement cryptographic token generation, masking, and constant-time verification in `src/fraud_detection/challenge.py` with unit tests.
- [x] Task 3: Implement `ChallengePolicy`, `ChallengeStore`, and `ChallengeManager` with lifecycle enforcement in `src/fraud_detection/challenge.py` with unit tests.
- [x] Task 4: Integrate Challenge Orchestration into Decision DAG (`pipeline.py`) and EventBus (`events.py`) with unit/integration tests.
- [x] Task 5: Implement `/v1/challenges/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 6: Implement CLI commands `challenge-create`, `challenge-verify`, and `challenge-inspect` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Delivery Record

- **Delivered**: 2026-11-01
- **Branch**: `phase/challenge-orchestrator`
- **Pull Request**: [#25](https://github.com/Mohamed-ahmed-shokry/Credit-Card-Fraud-Detection/pull/25)
- **Primary Modules**: `src/fraud_detection/challenge.py`, `src/fraud_detection/pipeline.py`, `src/fraud_detection/events.py`, `src/fraud_detection/api.py`, `src/fraud_detection/cli.py`
- **Test Modules**: `tests/test_challenge.py`, `tests/test_api.py`, `tests/test_cli.py`
- **Verification Gates**: 100% Green local CI parity, $\ge 97.0\%$ branch coverage, 0 mypy issues, Ruff formatted, pip-audit clean, wheel build and twine valid.


## Phase 45 — Fraud Case Management, Investigation SLA Tracking & Dispute Evidence Packaging Engine (Done)

### Objective

Deliver an in-process, zero-dependency Fraud Case Management, Analyst Workflow, SLA Tracking, and Dispute Evidence Packaging Engine (`cases.py`) for operational investigation of suspicious transactions and chargeback representment. Support automated case creation on `REVIEW` or high-friction decisions, case prioritization and SLA timers, analyst assignment, status workflows, audit notes trail, cryptographic dispute evidence packaging (`DisputeEvidencePackage` with SHA-256 fingerprint), Decision DAG and EventBus integration, REST API endpoints (`/v1/cases/*`), Prometheus metrics, and CLI investigation tools (`case-create`, `case-list`, `case-inspect`, `case-resolve`, `case-evidence`).

### Scope

1. **Domain Models, Case Taxonomy & Invariant Lifecycle (`cases.py`)**:
   - `CasePriority` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) with automatic severity calculation.
   - `CaseStatus` (`OPEN`, `INVESTIGATING`, `PENDING_CUSTOMER`, `REPRESENTED`, `RESOLVED_FRAUD`, `RESOLVED_LEGITIMATE`, `AUTO_CLOSED`).
   - `CaseDisposition` (`CONFIRMED_FRAUD`, `FALSE_POSITIVE`, `MERCHANT_ERROR`, `ACCOUNT_TAKEOVER`, `FRIENDLY_FRAUD`, `UNRESOLVED`).
   - `CaseNote`: Immutable analyst note with `note_id`, `author`, `text`, `timestamp`.
   - `FraudCase`: Complete data model with `case_id`, `transaction_id`, `tenant_id`, `assigned_analyst`, `status`, `priority`, `fraud_score`, `disposition`, `notes`, `audit_trail`, `created_at`, `updated_at`, `sla_deadline_hours`, `sla_expires_at`, `is_sla_breached`, `metadata`.
2. **Dispute Evidence Packaging & Cryptographic Hashing (`cases.py`)**:
   - `DisputeEvidencePackage`: Structured evidence bundle aggregating transaction context, model score, device fingerprint indicators (from `device.py`), geolocation speed-of-travel metrics (from `geolocation.py`), 3DS challenge session verification proof (from `challenge.py`), and customer history.
   - Deterministic JSON canonicalization and SHA-256 evidence fingerprint generation ensuring tamper-evident integrity for network dispute submission (Visa CE3.0 / Mastercard First-Party Trust).
3. **Thread-Safe Case Store & Case Manager (`cases.py`)**:
   - `CaseStore`: Bounded, thread-safe session store with multi-index lookup (by `case_id`, `transaction_id`, `tenant_id`, `status`, `priority`, `assigned_analyst`, and SLA breach).
   - `CaseManager`: Lifecycle operations: `create_case`, `assign_case`, `update_status`, `add_note`, `resolve_case`, `generate_evidence_package`, `query_sla_breaches`, `get_case_summary`.
4. **Decision DAG & EventBus Integration (`pipeline.py`, `events.py`)**:
   - Extended `EventType` with `CASE_CREATED`, `CASE_ASSIGNED`, `CASE_STATUS_CHANGED`, `CASE_RESOLVED`, `EVIDENCE_PACKAGED`.
   - `ActionAggregatorStageProcessor` issuing automated fraud cases when pipeline decision action is `REVIEW` or friction is triggered and `case_manager` is configured in context metadata.
   - Automated event broadcasting over `EventBus`.
5. **FastAPI Serving & Observability (`api.py`)**:
   - REST endpoints: `POST /v1/cases`, `GET /v1/cases`, `GET /v1/cases/{case_id}`, `PATCH /v1/cases/{case_id}`, `POST /v1/cases/{case_id}/notes`, `POST /v1/cases/{case_id}/resolve`, `GET /v1/cases/{case_id}/evidence`.
   - Prometheus metrics: `fraud_cases_total`, `fraud_cases_resolved_total`, `fraud_case_sla_breaches_total`, `fraud_evidence_packages_generated_total`.
6. **CLI Workflows (`cli.py`)**:
   - `fraud-detect case-create`, `fraud-detect case-list`, `fraud-detect case-inspect`, `fraud-detect case-resolve`, `fraud-detect case-evidence`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomy)**: `FraudCase`, `CasePriority`, `CaseStatus`, and `CaseDisposition` enforce strict invariants, SLA deadline timestamps, and JSON serialization.
2. **AC-2 (Dispute Evidence Packaging & SHA-256 Digest)**: `DisputeEvidencePackage` compiles multi-modal evidence across device, geo, 3DS challenge, and model scores into a canonicalized SHA-256 fingerprinted payload.
3. **AC-3 (Thread-Safe Case Store & Case Manager)**: `CaseManager` and `CaseStore` safely manage concurrent lifecycle state transitions, analyst assignments, notes, resolution dispositions, and SLA breach querying.
4. **AC-4 (Decision DAG & EventBus Integration)**: Pipeline DAG triggers case creation on `REVIEW` actions and broadcasts domain events (`CASE_CREATED`, `CASE_RESOLVED`, etc.) across `EventBus`.
5. **AC-5 (REST API Endpoints & Observability)**: FastAPI exposes `/v1/cases/*` endpoints for listing, inspection, status update, note creation, resolution, and evidence dossier export with Prometheus metrics.
6. **AC-6 (CLI Workflows)**: CLI commands provide robust ASCII table and JSON formatting with standard exit codes for case operations.
7. **AC-7 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage $\ge 97.0\%$, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not implement direct merchant payment processor API webhooks for card network portals (e.g. Visa Resolve Online / VROL or Mastercard MasterCom); provides complete, standards-compliant evidence dossiers ready for ingest and transmission by payment adapters.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/cases.py` with domain data models (`CaseError` hierarchy, `CasePriority`, `CaseStatus`, `CaseDisposition`, `CaseNote`, `FraudCase`) and unit tests in `tests/test_cases.py`.
- [x] Task 2: Implement `DisputeEvidencePackage` compiler and canonical SHA-256 fingerprint generation in `src/fraud_detection/cases.py` with unit tests.
- [x] Task 3: Implement `CaseStore` and `CaseManager` with lifecycle enforcement, note auditing, and SLA query in `src/fraud_detection/cases.py` with unit tests.
- [x] Task 4: Integrate Case Management into Decision DAG (`pipeline.py`) and EventBus (`events.py`) with unit/integration tests.
- [x] Task 5: Implement `/v1/cases/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 6: Implement CLI commands `case-create`, `case-list`, `case-inspect`, `case-resolve`, and `case-evidence` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Delivery record

- Delivered an in-process, zero-dependency Fraud Case Management, Analyst Workflow, SLA Tracking, and Dispute Evidence Packaging Engine (`cases.py`).
- Implemented `FraudCase`, `CasePriority` (dynamic severity calculation), `CaseStatus` (invariant state machine), `CaseDisposition`, and append-only `CaseNote` models with audit logging.
- Implemented `DisputeEvidencePackage` with deterministic RFC 8785 canonical JSON formatting and SHA-256 tamper-evident fingerprinting for card network chargeback representment (Visa CE3.0 / Mastercard First-Party Trust).
- Implemented thread-safe, bounded, multi-index `CaseStore` and `CaseManager` supporting concurrent lifecycle mutations and SLA breach monitoring.
- Integrated automated case generation into Decision DAG (`ActionAggregatorStageProcessor` in `pipeline.py`) on `REVIEW` decisions and broadcasted domain events (`CASE_CREATED`, `CASE_ASSIGNED`, `CASE_STATUS_CHANGED`, `CASE_RESOLVED`, `EVIDENCE_PACKAGED`) over `EventBus`.
- Added FastAPI REST endpoints under `/v1/cases/*` for case CRUD, status/priority patching, note logging, resolution, and evidence dossier export with Prometheus metrics.
- Added Typer CLI commands: `case-create`, `case-list`, `case-inspect`, `case-resolve`, `case-evidence` supporting both JSON and ASCII table outputs.
- Comprehensive unit and integration test coverage across `tests/test_cases.py`, `tests/test_api.py`, `tests/test_cli.py`, and `tests/test_pipeline.py`.


## Phase 46 — Card Scheme Chargeback Ingestion, Reason Code Taxonomy & Automated Representment Gateway (Done)

### Objective

Deliver an in-process, zero-dependency Card Scheme Chargeback Ingestion, Reason Code Taxonomy, and Automated Representment Gateway (`chargeback.py`). Ingest disputes from major card schemes (Visa, Mastercard, Amex, Discover), map scheme-specific dispute reason codes into unified fraud/operational categories, evaluate dispute winnability and liability shift (ECI indicators, 3DS proofs from `challenge.py`, CE3.0 / First-Party Trust qualification), link directly with `CaseManager` and `DisputeEvidencePackage` (`cases.py`), feed verified fraud outcomes into `feedback.py` for model retraining surveillance, broadcast lifecycle events across `EventBus` (`events.py`), expose REST management and webhook endpoints (`api.py`), and provide CLI dispute operations (`cli.py`).

### Scope

1. **Card Scheme Taxonomy & Standardized Reason Code Mappings (`chargeback.py`)**:
   - `CardScheme`: `VISA`, `MASTERCARD`, `AMEX`, `DISCOVER`, `JCB`.
   - `ChargebackCategory`: `FRAUD_CARD_NOT_PRESENT`, `FRAUD_CARD_PRESENT`, `FRIENDLY_FRAUD_FIRST_PARTY`, `UNRECOGNIZED_TRANSACTION`, `AUTHORIZATION_ERROR`, `PROCESSING_ERROR`, `CONSUMER_DISPUTE`.
   - `ChargebackStage`: `RETRIEVAL_REQUEST`, `FIRST_CHARGEBACK`, `PRE_ARBITRATION`, `ARBITRATION`, `REPRESENTED`, `RESOLVED_WON`, `RESOLVED_LOST`, `ACCEPTED_LIABILITY`, `EXPIRED`.
   - `ReasonCodeRegistry`: Mappings for Visa (e.g. 10.4, 10.5, 13.1), Mastercard (e.g. 4837, 4863, 4853), Amex (e.g. FR2, F29, C08), and Discover (e.g. 7030, 4755) to canonical categories, default deadlines, and evidence requirements.
2. **Dispute Domain Models & Financial Exposure Tracking (`chargeback.py`)**:
   - `ChargebackDispute`: Complete record with `dispute_id`, `transaction_id`, `tenant_id`, `scheme`, `scheme_dispute_id`, `reason_code`, `category`, `disputed_amount`, `currency`, `stage`, `filing_date`, `response_deadline`, `is_expired`, `liability_shift_proven`, `winnability_score`, `representment_package_id`, `evidence_fingerprint`, `audit_trail`, `created_at`, `updated_at`.
   - Representment Viability Engine (`evaluate_representment_viability`): Evaluates winnability score (0.0 to 1.0) and recommended representment action (`SUBMIT_REPRESENTMENT`, `ACCEPT_LIABILITY`, `REQUEST_MORE_INFO`) by assessing:
     - 3DS liability shift proofs from `challenge.py` (ECI 05/02 or verified session).
     - Prior customer history (Visa CE3.0 / Mastercard First-Party Trust qualification: >=2 prior undisputed transactions matching device/IP/customer within 120 days).
     - Compelling evidence availability from `cases.py` (`DisputeEvidencePackage`).
3. **Thread-Safe Chargeback Store & Gateway Engine (`chargeback.py`)**:
   - `ChargebackStore`: Bounded in-memory store with indexing by `dispute_id`, `transaction_id`, `tenant_id`, `scheme`, `category`, `stage`, and response deadline expiration.
   - `ChargebackManager`: Ingestion (`ingest_chargeback`), liability assessment, automated representment compilation (`represent_dispute`), resolution (`resolve_dispute`), and summary metrics.
4. **Integration with Feedback Ingestion (`feedback.py`) & EventBus (`events.py`)**:
   - Automated ground-truth feedback ingestion into `feedback.py` (`FeedbackCollector` / `FeedbackIngestion`) on confirmed fraud disputes (`label=1`) or won disputes (`label=0`), updating realized performance surveillance and triggering retraining when drift thresholds are exceeded.
   - `EventType` extensions: `CHARGEBACK_RECEIVED`, `CHARGEBACK_REPRESENTED`, `CHARGEBACK_RESOLVED_WON`, `CHARGEBACK_RESOLVED_LOST`, `LIABILITY_SHIFT_PROVEN`.
5. **FastAPI Endpoints & Prometheus Observability (`api.py`)**:
   - Endpoints: `POST /v1/chargebacks`, `GET /v1/chargebacks`, `GET /v1/chargebacks/summary`, `GET /v1/chargebacks/{dispute_id}`, `POST /v1/chargebacks/{dispute_id}/represent`, `POST /v1/chargebacks/{dispute_id}/resolve`, `POST /v1/chargebacks/webhook`.
   - Prometheus metrics: `fraud_chargebacks_received_total`, `fraud_chargebacks_represented_total`, `fraud_chargebacks_won_total`, `fraud_chargebacks_lost_total`, `fraud_chargeback_exposure_gauge`.
6. **CLI Workflows (`cli.py`)**:
   - `fraud-detect chargeback-ingest`, `fraud-detect chargeback-list`, `fraud-detect chargeback-inspect`, `fraud-detect chargeback-represent`, `fraud-detect chargeback-resolve`.

### Acceptance Criteria

1. **AC-1 (Scheme Taxonomy & Reason Code Registry)**: `CardScheme`, `ChargebackCategory`, `ChargebackStage`, and `ReasonCodeRegistry` correctly parse network-specific reason codes into unified categories and validation rules.
2. **AC-2 (Dispute Models & Representment Viability Engine)**: `ChargebackDispute` tracks financial exposure and deadlines; `evaluate_representment_viability` accurately calculates winnability score and liability shift based on 3DS verification and CE3.0/First-Party Trust conditions.
3. **AC-3 (Thread-Safe Chargeback Store & Gateway)**: `ChargebackStore` and `ChargebackManager` safely manage concurrent ingestion, status transitions, evidence linking, and dispute resolution.
4. **AC-4 (Feedback Ingestion & EventBus Integration)**: Confirmed fraud chargebacks automatically submit realized ground-truth labels to `feedback.py`, and lifecycle transitions publish domain events across `EventBus`.
5. **AC-5 (REST API Endpoints & Observability)**: FastAPI exposes `/v1/chargebacks/*` and `/v1/chargebacks/webhook` with Prometheus metrics and rate-limiting bypass.
6. **AC-6 (CLI Workflows)**: Typer CLI exposes `chargeback-*` commands with JSON and table formats and standard exit codes.
7. **AC-7 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage >= 97.0%, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not implement proprietary mTLS VPN connections to Visa VROL or Mastercard MasterCom APIs; implements the scheme-compliant data structures, reason code logic, representment decisioning, and webhook receiver ready for production gateway adapters.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/chargeback.py` with domain data models, scheme reason code registry, and unit tests in `tests/test_chargeback.py`.
- [x] Task 2: Implement representment viability engine (liability shift and CE3.0 / First-Party Trust evaluation) in `src/fraud_detection/chargeback.py` with unit tests.
- [x] Task 3: Implement `ChargebackStore` and `ChargebackManager` lifecycle engine in `src/fraud_detection/chargeback.py` with unit tests.
- [x] Task 4: Integrate Chargeback Engine with `feedback.py` (ground truth ingestion) and `events.py` (domain event publishing) with unit/integration tests.
- [x] Task 5: Implement `/v1/chargebacks/*` REST endpoints, webhook ingestion, and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 6: Implement CLI commands `chargeback-ingest`, `chargeback-list`, `chargeback-inspect`, `chargeback-represent`, and `chargeback-resolve` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Delivered Summary

- Implemented `CardScheme`, `ChargebackCategory`, `ChargebackStage`, `RepresentmentAction`, `ReasonCodeDefinition`, and `ReasonCodeRegistry` in `src/fraud_detection/chargeback.py` covering Visa, Mastercard, American Express, and Discover taxonomies.
- Implemented `ChargebackDispute` tracking financial exposures, deadlines, audit trail, and `evaluate_representment_viability` decisioning 3DS liability shift and Visa CE3.0 / First-Party Trust qualification with winnability scoring.
- Implemented thread-safe `ChargebackStore` (with secondary indexing and capacity eviction) and `ChargebackManager` lifecycle transition and financial exposure aggregation engine.
- Integrated dispute events (`CHARGEBACK_INGESTED`, `CHARGEBACK_REPRESENTED`, `CHARGEBACK_RESOLVED`) into `EventType` and `EventBus` (`events.py`), and wired terminal dispute resolution outcomes directly into feedback `LabelIngestionStore` (`feedback.py`) as `DelayedLabelRecord`.
- Implemented FastAPI REST endpoints under `/v1/chargebacks/*` and `/v1/chargebacks/webhook` with rate-limiting bypass and Prometheus telemetry (`fraud_chargebacks_received_total`, `fraud_chargebacks_represented_total`, `fraud_chargebacks_won_total`, `fraud_chargebacks_lost_total`, `fraud_chargeback_financial_exposure_amount`).
- Implemented Typer CLI commands (`chargeback-ingest`, `chargeback-list`, `chargeback-inspect`, `chargeback-represent`, `chargeback-resolve`) with JSON and ASCII table outputs, persistent store support, and standard error handling.
- Comprehensive test coverage across `tests/test_chargeback.py`, `tests/test_api.py`, and `tests/test_cli.py` with $\ge 97.0\%$ branch coverage.


## Phase 47 — Account Takeover (ATO) Detection, Credential Stuffing Defense & Identity Session Anomaly Engine (Done)

### Objective

Deliver an in-process, zero-dependency Account Takeover (ATO) Detection, Credential Stuffing Defense, and Identity Session Anomaly Engine (`ato.py`). Evaluate login attempts, sensitive account profile mutations (password, email, MFA resets), and high-velocity transactional behaviors for compromise indicators. Detect distributed credential stuffing and password spraying attacks across sliding time windows, track account historical baselines (known devices, geolocation centroids, dormancy), enforce automated defense actions (`ALLOW`, `CHALLENGE`, `QUARANTINE_ACCOUNT`, `BLOCK`), integrate with `challenge.py` (step-up MFA orchestration), `cases.py` (automated ATO case investigation), and `events.py` (asynchronous event streaming), expose REST API endpoints with Prometheus metrics (`api.py`), and provide CLI commands (`cli.py`).

### Scope

1. **ATO Domain Models & Risk Factor Taxonomy (`ato.py`)**:
   - `AtoRiskFactor`: `NEW_DEVICE`, `IMPOSSIBLE_TRAVEL`, `RECENT_CREDENTIAL_CHANGE`, `RECENT_MFA_RESET`, `CREDENTIAL_STUFFING_BURST`, `PASSWORD_SPRAYING`, `DORMANT_ACCOUNT_REACTIVE`, `VELOCITY_SPIKE`.
   - `AtoAction`: `ALLOW`, `CHALLENGE`, `QUARANTINE_ACCOUNT`, `BLOCK`.
   - `LoginOutcome`: `SUCCESS`, `FAILED_CREDENTIALS`, `FAILED_MFA`, `BLOCKED`.
   - `AccountMutationType`: `PASSWORD_CHANGE`, `EMAIL_CHANGE`, `PHONE_CHANGE`, `MFA_RESET`, `SHIPPING_ADDRESS_CHANGE`.
   - `AccountMutationRecord`: Immutable record of sensitive profile changes with timestamp and channel.
   - `LoginEvent`: Record of authentication attempts with IP, location, device fingerprint, and outcome.
   - `AtoRiskAssessment`: Comprehensive evaluation record including calibrated risk score (0.0 to 1.0), recommended action, triggered risk factors, factor breakdown, impossible travel velocity ($km/h$), and quarantine status.
2. **Credential Stuffing & Password Spraying Detector (`CredentialStuffingDetector` in `ato.py`)**:
   - Sliding-window tracking of authentication failures across IPs and user accounts.
   - Distributed spray detection: Single IP failing across $>M$ user accounts within window.
   - Distributed brute force detection: Single user targeted by $>K$ distinct IPs within window.
   - Subnet aggregation (`/24` CIDR prefix) for IP rotation botnet defense.
   - Computes credential stuffing risk contribution ($[0.0, 1.0]$).
3. **Account Profile & Baseline Tracker (`AccountProfileTracker` in `ato.py`)**:
   - Maintains user baseline profile: known device fingerprints, historical geo centroids, sensitive mutation history, dormant state, and quarantine lock.
   - Calculates time-decayed mutation risk (e.g. transaction $<1\text{h}$ after password change $\to$ severe risk penalty).
   - Manages administrative and automated account quarantine and release lifecycle.
4. **ATO Scoring Engine & Policy Decisioning (`AtoEngine` in `ato.py`)**:
   - Synthesizes device recognition (`device.py`), impossible travel speed (`geolocation.py`), mutation decay, dormant reactivation, and stuffing burst indicators.
   - Deterministic policy routing: low risk $\to$ `ALLOW`, medium risk $\to$ `CHALLENGE`, high risk $\to$ `QUARANTINE_ACCOUNT` / `BLOCK`.
   - Account quarantine enforcement: immediately blocks transactions from compromised accounts.
5. **Thread-Safe In-Memory Store & Ecosystem Integration (`AtoStore` in `ato.py`)**:
   - Thread-safe storage with `threading.RLock()` and secondary indexes by `user_id`, `ip_address`, `tenant_id`, and quarantine status.
   - EventBus streaming (`events.py`): publishes `ATO_LOGIN_EVALUATED`, `ATO_ACCOUNT_QUARANTINED`, `ATO_ACCOUNT_RELEASED`, `ATO_CREDENTIAL_STUFFING_BURST`.
   - Case & Challenge triggering: triggers `ChallengeManager` (`challenge.py`) on `CHALLENGE` and `CaseManager` (`cases.py`) on `QUARANTINE_ACCOUNT`.
6. **FastAPI Endpoints & Prometheus Observability (`api.py`)**:
   - `POST /v1/ato/login`, `POST /v1/ato/evaluate`, `GET /v1/ato/accounts/{user_id}`, `POST /v1/ato/accounts/{user_id}/quarantine`, `POST /v1/ato/accounts/{user_id}/release`, `POST /v1/ato/accounts/{user_id}/mutations`.
   - Prometheus metrics: `fraud_ato_login_attempts_total`, `fraud_ato_risk_assessments_total`, `fraud_ato_quarantines_total`, `fraud_ato_stuffing_bursts_total`.
7. **Typer CLI Workflows (`cli.py`)**:
   - `fraud-detect ato-login`, `fraud-detect ato-eval`, `fraud-detect ato-inspect`, `fraud-detect ato-quarantine`, `fraud-detect ato-release`, `fraud-detect ato-mutation`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Risk Factor Taxonomy)**: `AtoRiskFactor`, `AtoAction`, `LoginOutcome`, `AccountMutationRecord`, `LoginEvent`, and `AtoRiskAssessment` correctly serialize, validate, and track risk factors.
2. **AC-2 (Credential Stuffing & Spraying Detection)**: `CredentialStuffingDetector` detects high-frequency distributed spraying across users and brute-force targeting across IPs within configured sliding windows.
3. **AC-3 (Account Baseline & Mutation Tracking)**: `AccountProfileTracker` tracks known devices, geo centroids, dormant reactivation, and computes time-decayed mutation risk penalties.
4. **AC-4 (ATO Engine & Policy Decisioning)**: `AtoEngine` calculates calibrated aggregate risk score with explainable breakdown, correctly enforces `ALLOW`, `CHALLENGE`, `QUARANTINE_ACCOUNT`, and `BLOCK` policies, and integrates with `challenge.py` and `cases.py`.
5. **AC-5 (Thread-Safe Store & EventBus Streaming)**: `AtoStore` provides thread-safe queries and mutations with capacity eviction, and lifecycle transitions publish domain events on `EventBus`.
6. **AC-6 (REST API & Observability)**: FastAPI exposes `/v1/ato/*` endpoints with Prometheus metrics and rate-limiting enforcement.
7. **AC-7 (CLI Workflows)**: Typer CLI exposes `ato-*` commands supporting JSON and table formats with standard exit codes.
8. **AC-8 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage >= 97.0%, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pip_audit --skip-editable`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not implement biometric keystroke dynamics machine learning models; provides deterministic behavioral velocity, impossible travel, device trust scoring, credential stuffing analysis, and profile mutation risk tracking ready for production deployment.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/ato.py` with domain data models, enums, mutation records, and unit tests in `tests/test_ato.py`.
- [x] Task 2: Implement `CredentialStuffingDetector` (sliding-window IP spraying and distributed brute-force detection) in `src/fraud_detection/ato.py` with unit tests.
- [x] Task 3: Implement `AccountProfileTracker` (baselines, known devices/locations, mutation decay, quarantine) in `src/fraud_detection/ato.py` with unit tests.
- [x] Task 4: Implement `AtoEngine` (multi-factor risk scoring, policy evaluation, challenge & case integration) and thread-safe `AtoStore` in `src/fraud_detection/ato.py` with unit tests.
- [x] Task 5: Integrate ATO Engine with `events.py` (domain events) with unit/integration tests.
- [x] Task 6: Implement `/v1/ato/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 7: Implement CLI commands `ato-login`, `ato-eval`, `ato-inspect`, `ato-quarantine`, `ato-release`, and `ato-mutation` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.


## Phase 48 — Anti-Money Laundering (AML) Transaction Monitoring, Structuring/Smurfing Detection & Regulatory SAR Engine (Done)

Phase 48 implements an in-process, zero-external-dependency Anti-Money Laundering (AML) transaction monitoring and regulatory compliance engine (`aml.py`). It detects money laundering typologies—including structuring/smurfing (amounts just below reporting thresholds), rapid flow-through layering, circular fund movement, and high-risk FATF corridors—screens entities against OFAC/PEP watchlists using phonetic and fuzzy distance algorithms, computes composite AML risk scores, orchestrates compliance case escalation, and automates FinCEN/FATF Suspicious Activity Report (SAR) packaging with audit trails.

### Objective

Provide deterministic, high-throughput AML transaction monitoring, typology detection, sanctions/PEP screening, and automated SAR dossier generation with zero external services.

### Scope

1. **AML Domain Models & Typology Taxonomies (`aml.py`)**:
   - `AmlTypology`: `STRUCTURING_SMURFING`, `RAPID_MOVEMENT_LAYERING`, `ROUND_TRIP_CIRCULAR`, `SANCTION_PEP_MATCH`, `HIGH_RISK_JURISDICTION`, `HIGH_VELOCITY_BURST`.
   - `AmlRiskLevel`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
   - `AmlAction`: `PASS`, `MONITOR`, `ENHANCED_DUE_DILIGENCE`, `FILE_SAR_BLOCK`.
   - `SarStatus`: `DRAFT`, `PENDING_REVIEW`, `APPROVED`, `FILED`, `REJECTED`.
   - `WatchlistType`: `OFAC_SDN`, `PEP`, `FATF_HIGH_RISK`, `LAW_ENFORCEMENT`.
   - `WatchlistEntry`: In-memory entity with name, aliases, country, and risk tier.
   - `ScreeningMatch`: Match report with Jaro-Winkler/Levenshtein/Soundex phonetic scores.
   - `AmlTransactionEvent`: Financial transaction model with direction, counterparty, and currency.
   - `StructuringAlert`: Sub-threshold aggregation report with sliding window metrics.
   - `AmlAlert`: Comprehensive detection record with triggered typologies, calibrated risk score, and recommended action.
   - `SarDossier`: Structured regulatory filing dossier with narrative, suspects, and financial summaries.
2. **Watchlist & Sanction Screening Engine (`WatchlistScreeningEngine` in `aml.py`)**:
   - In-memory fuzzy and phonetic matching (Jaro-Winkler, Levenshtein, Soundex) with configurable thresholds.
   - Support for dynamic addition, removal, and querying of watchlist entities.
3. **Typology Detection Suite (`StructuringDetector`, `LayeringDetector`, `CircularFlowDetector`, `HighRiskJurisdictionDetector` in `aml.py`)**:
   - Structuring/Smurfing detector: Sliding window detection of sub-CTR transactions ($8,000–$9,999).
   - Rapid fund flow / Layering detector: Turnover ratio and dwell-time calculation.
   - Circular fund flow detector: Direct and intermediary fund loops.
   - High-risk jurisdiction corridor detector: FATF gray/black list matching.
4. **AML Scoring Engine & Policy Decisioning (`AmlEngine` in `aml.py`)**:
   - Calibrated multi-typology composite scoring in $[0.0, 1.0]$.
   - Deterministic policy routing: `PASS`, `MONITOR`, `ENHANCED_DUE_DILIGENCE`, `FILE_SAR_BLOCK`.
   - Automatic case escalation with `CaseManager` (`cases.py`).
5. **SAR Packaging & Compliance Workflow (`SarManager` in `aml.py`)**:
   - Automated narrative drafting and structured regulatory dossier export.
   - Compliance review lifecycle state machine (`DRAFT` -> `PENDING_REVIEW` -> `APPROVED` -> `FILED` / `REJECTED`).
6. **Thread-Safe Store & EventBus Streaming (`AmlStore` in `aml.py`)**:
   - Concurrently indexed storage with thread locks and bounded capacity eviction.
   - EventBus domain events: `AML_TRANSACTION_MONITORED`, `AML_ALERT_TRIGGERED`, `AML_SANCTION_MATCH_DETECTED`, `AML_SAR_CREATED`, `AML_SAR_STATUS_UPDATED`.
7. **FastAPI Endpoints & Prometheus Observability (`api.py`)**:
   - `/v1/aml/transactions/monitor`, `/v1/aml/watchlist/screen`, `/v1/aml/watchlist/entries`, `/v1/aml/alerts`, `/v1/aml/alerts/{alert_id}`, `/v1/aml/sar/generate`, `/v1/aml/sar`, `/v1/aml/sar/{sar_id}`, `/v1/aml/sar/{sar_id}/status`.
   - Prometheus metrics: `fraud_aml_transactions_monitored_total`, `fraud_aml_alerts_total`, `fraud_aml_sanction_hits_total`, `fraud_aml_sars_created_total`, `fraud_aml_sars_filed_total`.
8. **Typer CLI Workflows (`cli.py`)**:
   - `fraud-detect aml-monitor`, `fraud-detect aml-screen`, `fraud-detect aml-alerts`, `fraud-detect aml-sar-generate`, `fraud-detect aml-sar-list`, `fraud-detect aml-sar-status`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `AmlTypology`, `AmlRiskLevel`, `AmlAction`, `SarStatus`, `WatchlistType`, `WatchlistEntry`, `ScreeningMatch`, `AmlTransactionEvent`, `AmlAlert`, and `SarDossier` serialize and validate cleanly.
2. **AC-2 (Watchlist & Sanction Fuzzy Screening)**: `WatchlistScreeningEngine` accurately identifies exact, typo, and phonetic matches against OFAC/PEP lists with configurable confidence thresholds.
3. **AC-3 (Typology Detectors)**: `StructuringDetector`, `LayeringDetector`, `CircularFlowDetector`, and `HighRiskJurisdictionDetector` flag structured sub-threshold bursts, rapid pass-throughs, and looping funds.
4. **AC-4 (AML Scoring Engine & Case Escalation)**: `AmlEngine` computes calibrated risk scores, enforces action policies, and automatically escalates high-risk alerts to `CaseManager`.
5. **AC-5 (Regulatory SAR Packaging & Lifecycle)**: `SarManager` compiles narrative dossiers and manages review/filing status transitions with immutable audit history.
6. **AC-6 (Thread-Safe Store & EventBus Streaming)**: `AmlStore` provides multi-index thread-safe queries, and domain events stream over `EventBus`.
7. **AC-7 (REST API & Observability)**: FastAPI exposes `/v1/aml/*` endpoints with Prometheus metrics and rate limits.
8. **AC-8 (CLI Workflows)**: Typer CLI exposes `aml-*` commands supporting table and JSON formats with standard exit codes.
9. **AC-9 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage >= 97.0%, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not connect to external live FinCEN BSA E-Filing REST APIs or real-time paid Swift networks; provides zero-external-dependency self-contained matching algorithms, sliding-window monitoring, and standardized exportable SAR packages.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/aml.py` with domain data models, enums, serialization, and unit tests in `tests/test_aml.py`.
- [x] Task 2: Implement `WatchlistScreeningEngine` with phonetic (Soundex) and fuzzy distance algorithms (Jaro-Winkler, Levenshtein) in `src/fraud_detection/aml.py` with unit tests.
- [x] Task 3: Implement AML typology detectors (`StructuringDetector`, `LayeringDetector`, `CircularFlowDetector`, `HighRiskJurisdictionDetector`) in `src/fraud_detection/aml.py` with unit tests.
- [x] Task 4: Implement `AmlEngine` (scoring, policy routing, case escalation) and thread-safe `AmlStore` in `src/fraud_detection/aml.py` with unit tests.
- [x] Task 5: Implement `SarManager` (narrative generator, FinCEN/FATF SAR dossier compiler, lifecycle state machine) in `src/fraud_detection/aml.py` with unit tests.
- [x] Task 6: Integrate AML Engine with `events.py` (domain events) with unit and integration tests.
- [x] Task 7: Implement `/v1/aml/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 8: Implement CLI commands `aml-monitor`, `aml-screen`, `aml-alerts`, `aml-sar-generate`, `aml-sar-list`, and `aml-sar-status` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 9: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Delivery Record

- `6416b3d`: docs(roadmap): define Phase 48 AML transaction monitoring and SAR engine scope
- `c8bd1c6`: docs(progress): initialize Phase 48 living progress record and decision log
- `49852b0`: feat(aml): add core AML domain enums and taxonomy models in aml.py
- `209e9cd`: feat(aml): add domain models and serialization for transactions, alerts, and SAR dossiers
- `a5fcae2`: test(aml): add unit tests for aml domain models serialization and roundtrips
- `652735c`: feat(aml): add deserialization methods from_dict for all AML domain models
- `b277040`: test(aml): add comprehensive roundtrip tests for domain models deserialization
- `3cf2a56`: feat(aml): implement Soundex phonetic algorithm in aml.py
- `ab03c08`: feat(aml): implement Levenshtein distance and similarity ratio in aml.py
- `5646abf`: feat(aml): implement Jaro and Jaro-Winkler string similarity algorithms in aml.py
- `341146b`: feat(aml): implement thread-safe WatchlistScreeningEngine in aml.py
- `b912f09`: test(aml): add comprehensive tests for Soundex, Levenshtein, and Jaro-Winkler
- `9b2d9cf`: test(aml): add unit tests for WatchlistScreeningEngine matching algorithms
- `44ede43`: feat(aml): implement StructuringDetector for sub-CTR smurfing detection
- `41d3d31`: feat(aml): implement LayeringDetector for rapid flow-through turnover detection
- `5065e30`: feat(aml): implement CircularFlowDetector for round-trip counterparty loops
- `bc83b72`: feat(aml): implement HighRiskJurisdictionDetector for FATF corridors
- `54d6a16`: test(aml): add unit tests for StructuringDetector, LayeringDetector, CircularFlowDetector, and HighRiskJurisdictionDetector
- `b820c25`: test(aml): add unit tests for typology alert models serialization and deserialization
- `d0706cd`: feat(aml): implement thread-safe AmlStore with secondary indexing and capacity eviction
- `94ab4c9`: feat(events): register AML domain event types in events.py
- `1f10d8c`: feat(aml): implement AmlEngine composite risk scoring and policy actions
- `eaad2da`: feat(aml): add automated CaseManager escalation for high-risk AML alerts
- `477303e`: test(aml): add unit tests for AmlStore, AmlEngine scoring, and case escalation
- `05391c8`: feat(aml): implement FinCEN/FATF SAR narrative generator in aml.py
- `62e2863`: feat(aml): implement SarManager lifecycle state machine and FinCEN XML export
- `f79fc5d`: test(aml): add unit tests for SarManager lifecycle, XML export, and audit trails
- `bd06625`: test(aml): add unit tests for standalone generate_sar_narrative and transition errors
- `c8081c1`: test(events): add EventBus integration test for AML domain events
- `5591793`: docs(progress): mark Task 6 and AC-6 complete in PROGRESS.md
- `3a5db4c`: feat(api): implement /v1/aml/* REST endpoints and Prometheus metrics
- `4c7a1e4`: fix(api): specify response_model=None on aml XML endpoint
- `2af273e`: test(api): add comprehensive integration tests for /v1/aml/* endpoints
- `73c3267`: docs(progress): mark Task 7 and AC-7 complete in PROGRESS.md
- `cc0dba9`: feat(cli): add aml-monitor, aml-screen, aml-alerts, aml-sar-* commands
- `8ecdde3`: feat(aml): add DEFAULT_WATCHLIST_ENTRIES and narrative_summary support in SarManager
- `1ac7365`: fix(cli): align aml CLI commands with aml domain model attributes and enum values
- `9b1519c`: test(cli): add comprehensive CLI tests for all aml-* commands and error branches
- `32149c3`: docs(progress): mark Task 8 and AC-8 complete in PROGRESS.md
- `39ec6ba`: docs(architecture): document Phase 48 AML engine, typology detectors, and SAR management
- `cd1ada8`: docs(readme): add Phase 48 AML CLI commands and REST API documentation


## Phase 49 — Synthetic Identity Fraud (SIF) Detection, PII Inconsistency & Identity Verification Engine (Done)

Phase 49 implements an in-process, zero-external-dependency Synthetic Identity Fraud (SIF) detection, PII inconsistency, and identity verification engine (`synthetic_identity.py`). It detects synthetic identities fabricated by splicing authentic PII (e.g. dormant or minor SSNs) with synthetic personal details, flags SSN-DOB issuance anomalies against historical SSA issuance tables, detects Death Master File (DMF) deceased identifier matches, identifies rapid PII fragmentation and synthetic velocity clusters across applications, flags credit piggybacking and authorized user exploitation, scores composite SIF risk, and orchestrates identity proofing challenges (`challenge.py`) and compliance case investigations (`cases.py`).

### Objective

Provide deterministic, high-throughput Synthetic Identity Fraud detection, SSN/PII anomaly verification, credit bust-out defense, and policy routing with zero external services.

### Scope

1. **SIF Domain Models & Taxonomies (`synthetic_identity.py`)**:
   - `SifRiskLevel`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
   - `SifAction`: `APPROVE`, `STEP_UP_IDENTITY_PROOFING`, `MANUAL_REVIEW`, `DECLINE_BLOCK`.
   - `SifAnomalyType`: `SSN_DOB_MISMATCH`, `DECEASED_SSN_MATCH`, `SYNTHETIC_VELOCITY_BURST`, `PII_ELEMENT_FRAGMENTATION`, `AUTHORIZED_USER_ABUSE`, `HIGH_RISK_ADDRESS_DROP`, `BURNER_PHONE_DETECTED`.
   - `IdentityProfile`: Applicant profile with `applicant_id`, `ssn` (masked/hashed), `first_name`, `last_name`, `dob`, `address`, `phone`, `email`, `authorized_users`, `credit_line_requested`, `metadata`.
   - `SifAssessment`: Comprehensive assessment with `assessment_id`, `applicant_id`, `risk_score` ($[0.0, 1.0]$), `risk_level`, `action`, `triggered_anomalies`, `anomaly_breakdown`, `identity_fragmentation_score`, `ssn_verification_result`, `timestamp`, `metadata`.
   - `SsnIssuanceRecord`: Pre-2011 SSA geographical area/group allocation rules and simulated deceased registry.
2. **SSN & PII Inconsistency Engine (`SsnValidator`, `PiiInconsistencyEngine` in `synthetic_identity.py`)**:
   - SSA High Group table validation and issuance year vs. applicant birth year consistency checking (detecting impossible SSNs issued before applicant was born or issued after 2011 randomization).
   - Death Master File (DMF) deceased identifier verification.
   - PII element fragmentation and pairwise similarity distance (Levenshtein/Jaro-Winkler) across multiple applicant records.
3. **Synthetic Velocity & Link Cluster Tracker (`SyntheticIdentityTracker` in `synthetic_identity.py`)**:
   - Sliding-window tracking of PII attributes (SSN, phone, address, email) across applications.
   - Authorized user abuse ("piggybacking") detection: excessive disparate authorized users on new accounts.
   - High-risk address drop (commercial mail receiving agencies, PO Boxes) and disposable/burner phone detection.
4. **Synthetic Identity Scoring Engine & Policy Decisioning (`SyntheticIdentityEngine` in `synthetic_identity.py`)**:
   - Calibrated multi-factor composite risk scoring in $[0.0, 1.0]$ with explainable contribution breakdown.
   - Deterministic policy routing: `APPROVE`, `STEP_UP_IDENTITY_PROOFING`, `MANUAL_REVIEW`, `DECLINE_BLOCK`.
   - Automated case escalation to `CaseManager` (`cases.py`) and step-up challenge to `ChallengeManager` (`challenge.py`).
5. **Thread-Safe Store & EventBus Streaming (`SyntheticIdentityStore` in `synthetic_identity.py`)**:
   - Concurrently indexed storage with thread locks, secondary indexes (`applicant_id`, `ssn_hash`, `phone`, `email`), and capacity eviction.
   - EventBus domain events (`events.py`): `SIF_APPLICATION_EVALUATED`, `SIF_ANOMALY_DETECTED`, `SIF_IDENTITY_CONFIRMED`, `SIF_APPLICATION_DECLINED`.
6. **FastAPI Endpoints & Prometheus Observability (`api.py`)**:
   - `/v1/sif/evaluate`, `/v1/sif/assessments/{assessment_id}`, `/v1/sif/applicants/{applicant_id}`, `/v1/sif/profiles`, `/v1/sif/metrics`.
   - Prometheus metrics: `fraud_sif_evaluations_total`, `fraud_sif_anomalies_total`, `fraud_sif_high_risk_total`, `fraud_sif_blocks_total`.
7. **Typer CLI Workflows (`cli.py`)**:
   - `fraud-detect sif-eval`, `fraud-detect sif-inspect`, `fraud-detect sif-check-ssn`, `fraud-detect sif-summary`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `SifRiskLevel`, `SifAction`, `SifAnomalyType`, `IdentityProfile`, and `SifAssessment` validate schemas and serialize/deserialize cleanly with roundtrip fidelity.
2. **AC-2 (SSN Validation & DMF Screening)**: `SsnValidator` accurately validates SSA area/group rules, flags birth-year vs issuance-year impossibilities, and matches deceased registries.
3. **AC-3 (PII Inconsistency & Fragmentation)**: `PiiInconsistencyEngine` detects fragmented identities, cross-matched PII elements, and subtle typographical variations across multiple applications.
4. **AC-4 (Synthetic Velocity & Abuse Tracking)**: `SyntheticIdentityTracker` tracks sliding-window velocity bursts, detects burner phones and address drops, and flags authorized user piggybacking.
5. **AC-5 (SIF Scoring Engine & Policy Routing)**: `SyntheticIdentityEngine` computes calibrated composite risk scores and routes decisions to `APPROVE`, `STEP_UP_IDENTITY_PROOFING`, `MANUAL_REVIEW`, and `DECLINE_BLOCK` with automated `cases.py` and `challenge.py` escalation.
6. **AC-6 (Thread-Safe Store & EventBus Streaming)**: `SyntheticIdentityStore` provides concurrent multi-index lookups with capacity eviction, and lifecycle transitions emit events over `EventBus`.
7. **AC-7 (REST API & Observability)**: FastAPI exposes `/v1/sif/*` endpoints with Prometheus metrics and rate limits.
8. **AC-8 (CLI Workflows)**: Typer CLI exposes `sif-*` commands supporting table and JSON formats with standard exit codes.
9. **AC-9 (Quality Standards & 100% Green CI)**: All local CI-parity checks and remote CI workflow runs pass 100%, branch coverage >= 97.0%, strict mypy 0 issues, Ruff clean, and build/twine valid.

### Validation & CI Plan

- Local CI-parity commands:
  - `python -m ruff format --check src tests`
  - `python -m ruff check src tests`
  - `python -m mypy src`
  - `python -m pytest --cov=fraud_detection --cov-report=term-missing`
  - `python -m build` & `python -m twine check dist/*`
- Remote CI workflow runs monitored via `gh run list` and `gh pr checks`.

### Exclusions

Does not query live paid credit bureau APIs (Experian, TransUnion, Equifax) or federal e-Verify APIs requiring live government credentials; provides an in-process, zero-external-dependency algorithmic engine, SSA issuance tables, and simulated DMF database with deterministic verification.

### Micro-Task Breakdown

- [x] Task 1: Create `src/fraud_detection/synthetic_identity.py` with domain data models, enums, serialization, and unit tests in `tests/test_synthetic_identity.py`.
- [x] Task 2: Implement `SsnValidator` (SSA issuance table, DOB mismatch, Death Master File checking) in `src/fraud_detection/synthetic_identity.py` with unit tests.
- [x] Task 3: Implement `PiiInconsistencyEngine` (PII element fragmentation, cross-element similarity) in `src/fraud_detection/synthetic_identity.py` with unit tests.
- [x] Task 4: Implement `SyntheticIdentityTracker` (sliding-window velocity, burner phone/drop address detection, authorized user piggybacking) in `src/fraud_detection/synthetic_identity.py` with unit tests.
- [x] Task 5: Implement `SyntheticIdentityEngine` (composite scoring, policy routing, case/challenge escalation) and thread-safe `SyntheticIdentityStore` in `src/fraud_detection/synthetic_identity.py` with unit tests.
- [x] Task 6: Integrate SIF Engine with `events.py` (domain events) with unit and integration tests.
- [x] Task 7: Implement `/v1/sif/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` with integration tests in `tests/test_api.py`.
- [x] Task 8: Implement CLI commands `sif-eval`, `sif-inspect`, `sif-check-ssn`, and `sif-summary` in `src/fraud_detection/cli.py` with tests in `tests/test_cli.py`.
- [x] Task 9: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Delivery Record

- `a3b67fc`: docs(roadmap): define Phase 49 synthetic identity fraud detection scope
- `e79ff9b`: docs(progress): initialize Phase 49 living progress record and decision log
- `c213ac3`: feat(sif): add core domain enums for synthetic identity detection
- `07a9fa1`: feat(sif): add domain models and serialization for profiles, assessments, and ssn results
- `6846548`: docs(progress): mark Task 1 and AC-1 complete in PROGRESS.md
- `17884aa`: feat(sif): implement SsnValidator with SSA allocation history and death registries
- `62c1d39`: docs(progress): mark Task 2 and AC-2 complete in PROGRESS.md
- `f12c6fb`: feat(sif): implement PiiInconsistencyEngine for element fragmentation and cross-profile similarity
- `ab44ee7`: docs(progress): mark Task 3 and AC-3 complete in PROGRESS.md
- `4293932`: feat(sif): implement SyntheticIdentityTracker for velocity bursts, drop addresses, and piggybacking
- `4f5ad86`: docs(progress): mark Task 4 and AC-4 complete in PROGRESS.md
- `84419d5`: feat(sif): implement SyntheticIdentityStore and SyntheticIdentityEngine with policy routing
- `b38c1cf`: docs(progress): mark Task 5 and AC-5 complete in PROGRESS.md
- `467a2d8`: feat(sif): integrate synthetic identity engine with EventBus and register domain events
- `a4e14a6`: docs(progress): mark Task 6 and AC-6 complete in PROGRESS.md
- `c8aad10`: feat(api): implement /v1/sif/* REST endpoints and Prometheus metrics
- `62576e0`: docs(progress): mark Task 7 and AC-7 complete in PROGRESS.md
- `2c62ed0`: feat(cli): add sif-eval, sif-check-ssn, sif-inspect, and sif-summary commands
- `e053a3c`: docs(progress): mark Task 8 and AC-8 complete in PROGRESS.md
- `15030be`: docs: document Phase 49 synthetic identity engine architecture and CLI/API workflows
- `e489a58`: docs(roadmap): mark Phase 49 completed and record micro-commits
- `c392ca4`: test(sif): expand branch coverage for edge cases, store eviction, and drop addresses


## Phase 50 — Mule Account & Rapid Fund Exfiltration Detection Engine (Done)

Phase 50 implements an in-process, zero-external-dependency Money Mule & Rapid Fund Exfiltration Detection Engine (`mule_detection.py`). It detects accounts acting as pass-through conduits or money-mule hubs for stolen cards and fraudulent transfers by analyzing inflow-to-outflow pass-through ratios, dwell-time compression, fan-in/fan-out counterparty topology, dormancy-to-burst behavioral shifts, and high-risk cash-out off-ramps (crypto exchanges, P2P wallets, international wires, prepaid loads, ATM cash-outs).

### Objective

Provide deterministic, real-time mule account detection, fund exfiltration scoring, automated hold/freeze policy routing, REST API endpoints, and CLI workflows with zero external services.

### Scope

1. **Domain Models & Taxonomies (`mule_detection.py`)**:
   - `MuleRiskLevel`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
   - `MuleAction`: `ALLOW`, `STEP_UP_VERIFICATION`, `HOLD_FUNDS`, `FREEZE_ACCOUNT`, `ESCALATE_AML_SAR`.
   - `MuleAnomalyType`: `HIGH_PASS_THROUGH_RATIO`, `RAPID_DWELL_COMPRESSION`, `FAN_IN_COLLECTION`, `FAN_OUT_DISPERSION`, `DORMANCY_BURST`, `HIGH_RISK_OFF_RAMP`, `NEW_COUNTERPARTY_FLOOD`.
   - `TransferDirection` (`INBOUND`, `OUTBOUND`) and `ExfiltrationChannel` (`ACH`, `CARD`, `P2P_WALLET`, `CRYPTO_EXCHANGE`, `WIRE_INTERNATIONAL`, `PREPAID_LOAD`, `ATM_CASH_OUT`).
   - `MuleTransferRecord`, `MuleAccountProfile`, `MuleAssessment` with lossless dict/JSON serialization.
2. **Pass-Through & Dwell-Time Analyzer (`PassThroughAnalyzer`)**:
   - Computes inbound vs outbound volume, net retention ratio, pass-through ratio (`min(outbound, inbound) / inbound`), and median/minimum dwell time between inbound funding and outbound exfiltration.
3. **Fan-In / Fan-Out Network Topology & Dormancy Analyzers (`MuleNetworkAnalyzer`, `DormancyBurstDetector`)**:
   - Detects many-to-one collection (`unique_senders >= threshold`), one-to-many dispersion (`unique_recipients >= threshold`), rapid new-counterparty bursts, and dormant accounts waking up into sudden high-velocity transfer bursts.
4. **Composite Mule Scoring Engine & Thread-Safe Store (`MuleDetectionEngine`, `MuleAccountStore`)**:
   - Aggregates pass-through velocity, dwell compression, network concentration, dormancy burst, and high-risk off-ramp channels into calibrated risk scores (`0.0`–`1.0`) and policy actions.
   - Integrates optionally with `CaseManager` (auto-creating compliance cases on `FREEZE_ACCOUNT` / `ESCALATE_AML_SAR`) and `EventBus` (`MULE_ACTIVITY_EVALUATED`, `MULE_ACCOUNT_FLAGGED`, `MULE_FUNDS_HELD`, `MULE_NETWORK_DETECTED`).
5. **REST API (`/v1/mule/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/mule/transfers`, `POST /v1/mule/evaluate`, `GET /v1/mule/assessments`, `GET /v1/mule/assessments/{assessment_id}`, `GET /v1/mule/accounts/{account_id}`, `GET /v1/mule/metrics`.
6. **CLI Workflows (`cli.py`)**:
   - `mule-ingest`, `mule-eval`, `mule-inspect`, `mule-summary` with table/JSON formatting and store persistence.
7. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `MuleRiskLevel`, `MuleAction`, `MuleAnomalyType`, `TransferDirection`, `ExfiltrationChannel`, `MuleTransferRecord`, `MuleAccountProfile`, and `MuleAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Pass-Through & Dwell Compression)**: `PassThroughAnalyzer` accurately computes pass-through ratios and dwell-time compression on rapid cash-out sequences.
3. **AC-3 (Network Topology & Dormancy Burst)**: `MuleNetworkAnalyzer` and `DormancyBurstDetector` flag fan-in collection, fan-out dispersion, and dormancy-to-burst transitions.
4. **AC-4 (Mule Engine, Store & Escalation)**: `MuleDetectionEngine` and `MuleAccountStore` compute calibrated scores, enforce policy routing, evict cleanly at capacity, and auto-create `CaseManager` cases on high-severity findings.
5. **AC-5 (EventBus Streaming)**: Lifecycle transitions emit `MULE_ACTIVITY_EVALUATED`, `MULE_ACCOUNT_FLAGGED`, `MULE_FUNDS_HELD`, and `MULE_NETWORK_DETECTED` events.
6. **AC-6 (REST API & Metrics)**: `/v1/mule/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
7. **AC-7 (CLI Workflows)**: `mule-ingest`, `mule-eval`, `mule-inspect`, and `mule-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
8. **AC-8 (All CI-Parity Checks & Remote CI Green)**: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`, and all remote GitHub Actions CI jobs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_mule_detection.py -v`
- API & CLI & Event integration tests: `python -m pytest tests/test_events.py tests/test_api.py tests/test_cli.py -k "mule"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/mule-account-detection` PR.

### Exclusions

- External bank/SWIFT/FedNow network connectors, external blockchain analytics APIs, and distributed graph database persistence (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 50 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/mule_detection.py` domain enums and data models + tests.
- Task 3: Implement `PassThroughAnalyzer` + tests.
- Task 4: Implement `MuleNetworkAnalyzer` & `DormancyBurstDetector` + tests.
- Task 5: Implement `MuleAccountStore` & `MuleDetectionEngine` + tests.
- Task 6: Register `MULE_*` events in `events.py` and wire `EventBus` into `MuleDetectionEngine` + tests.
- Task 7: Add `/v1/mule/*` REST endpoints and Prometheus metrics in `api.py` + tests.
- Task 8: Add `mule-*` CLI commands in `cli.py` + tests.
- Task 9: Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md` and verify 100% green local & remote CI.

### Micro-Commits
- `2a75fa2`..`9db5893`: Implemented `first_party_fraud.py` (`RefundAbuseAnalyzer`, `FriendlyFraudAnalyzer`, `PromoAbuseDetector`, `FirstPartyAccountStore`, `FirstPartyFraudEngine`), registered `FIRST_PARTY_*` / `REFUND_RESTRICTED` / `ACCOUNT_PRIVILEGES_REVOKED` events in `events.py`, added `/v1/first-party/*` endpoints and Prometheus metrics in `api.py`, added `first-party-*` CLI commands in `cli.py`, achieved 99.23% unit branch coverage, added API & CLI integration tests, and documented architecture and usage.

### Micro-Commits
- `1818507`..`ded7e8a`: Implemented `mule_detection.py` (`PassThroughAnalyzer`, `MuleNetworkAnalyzer`, `DormancyBurstDetector`, `MuleAccountStore`, `MuleDetectionEngine`), registered `MULE_*` events in `events.py`, added `/v1/mule/*` endpoints and Prometheus metrics in `api.py`, added `mule-*` CLI commands in `cli.py`, added full unit/integration tests, and documented architecture and usage.


## Phase 51 — First-Party Fraud, Refund Abuse & Friendly Fraud Detection Engine (Done)

Phase 51 implements an in-process, zero-external-dependency First-Party Fraud, Refund Abuse & Friendly Fraud Detection Engine (`first_party_fraud.py`). It detects legitimate cardholders and account owners exploiting merchant refund, chargeback, and promotional policies via serial friendly-fraud disputes ("cyber shoplifting"), high-ratio wardrobing/return abuse, Item-Not-Received (INR) / empty-box claim bursts, and multi-account promo/referral cycling.

### Objective

Provide deterministic, real-time first-party fraud scoring, refund/dispute abuse analytics, automated policy routing (`ALLOW`, `REQUIRE_SIGNATURE_DELIVERY`, `RESTRICT_INSTANT_REFUND`, `DENY_REFUND_MANUAL_REVIEW`, `REVOKE_PRIVILEGES_AND_BLOCK`), REST API endpoints, and CLI workflows with zero external services.

### Scope

1. **Domain Models & Taxonomies (`first_party_fraud.py`)**:
   - `FirstPartyRiskLevel`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
   - `FirstPartyAction`: `ALLOW`, `REQUIRE_SIGNATURE_DELIVERY`, `RESTRICT_INSTANT_REFUND`, `DENY_REFUND_MANUAL_REVIEW`, `REVOKE_PRIVILEGES_AND_BLOCK`.
   - `FirstPartyAnomalyType`: `SERIAL_FRIENDLY_FRAUD`, `HIGH_RETURN_RATIO`, `WARDROBING_PATTERN`, `INR_CLAIM_BURST`, `HIGH_VALUE_REFUND_SKEW`, `PROMO_BONUS_ABUSE`, `LINKED_ACCOUNT_CYCLING`, `PRE_DISPUTE_VELOCITY`.
   - `OrderClaimType` (`PURCHASE`, `REFUND_RETURN`, `INR_CLAIM`, `FRIENDLY_DISPUTE`, `PROMO_REDEMPTION`) and `ClaimOutcome` (`APPROVED`, `PENDING`, `DENIED`, `REVERSED`).
   - `FirstPartyEventRecord`, `FirstPartyAccountProfile`, `FirstPartyAssessment` with lossless dict/JSON serialization.
2. **Refund & Return Abuse Analyzer (`RefundAbuseAnalyzer`)**:
   - Computes total purchase vs. refund/return volume, return-to-purchase ratio, high-value refund skew (average refund amount exceeding average purchase amount), wardrobing patterns (rapid post-delivery returns on high-value/apparel/electronics categories), and INR claim bursts.
3. **Friendly Fraud & Promo Cycling Analyzer (`FriendlyFraudAnalyzer`, `PromoAbuseDetector`)**:
   - Detects serial "unauthorized" or "goods not received" disputes on accounts with authenticated/verified delivery history (3DS/AVS/CVV/signature/matching device), promo/referral redemption ratios, and linked-account cycling across shared payment/shipping fingerprints.
4. **Composite Scoring Engine & Thread-Safe Store (`FirstPartyFraudEngine`, `FirstPartyAccountStore`)**:
   - Aggregates refund abuse, friendly fraud, and promo cycling signals into calibrated risk scores (`0.0`–`1.0`) and policy actions.
   - Integrates optionally with `CaseManager` (auto-creating compliance/dispute cases on `DENY_REFUND_MANUAL_REVIEW` / `REVOKE_PRIVILEGES_AND_BLOCK`) and `EventBus` (`FIRST_PARTY_EVALUATED`, `FIRST_PARTY_ABUSE_DETECTED`, `REFUND_RESTRICTED`, `ACCOUNT_PRIVILEGES_REVOKED`).
5. **REST API (`/v1/first-party/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/first-party/events`, `POST /v1/first-party/evaluate`, `GET /v1/first-party/assessments`, `GET /v1/first-party/assessments/{assessment_id}`, `GET /v1/first-party/accounts/{account_id}`, `GET /v1/first-party/metrics`.
6. **CLI Workflows (`cli.py`)**:
   - `first-party-ingest`, `first-party-eval`, `first-party-inspect`, `first-party-summary` with table/JSON formatting and store persistence.
7. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `FirstPartyRiskLevel`, `FirstPartyAction`, `FirstPartyAnomalyType`, `OrderClaimType`, `ClaimOutcome`, `FirstPartyEventRecord`, `FirstPartyAccountProfile`, and `FirstPartyAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Refund & Return Abuse)**: `RefundAbuseAnalyzer` accurately computes return-to-purchase ratios, high-value refund skew, wardrobing patterns, and INR claim bursts.
3. **AC-3 (Friendly Fraud & Promo Cycling)**: `FriendlyFraudAnalyzer` and `PromoAbuseDetector` flag serial verified-delivery disputes, promo redemption abuse, and linked-account cycling.
4. **AC-4 (Engine, Store & Escalation)**: `FirstPartyFraudEngine` and `FirstPartyAccountStore` compute calibrated scores, enforce policy routing, evict cleanly at capacity, and auto-create `CaseManager` cases on high-severity findings.
5. **AC-5 (EventBus Streaming)**: Lifecycle transitions emit `FIRST_PARTY_EVALUATED`, `FIRST_PARTY_ABUSE_DETECTED`, `REFUND_RESTRICTED`, and `ACCOUNT_PRIVILEGES_REVOKED` events.
6. **AC-6 (REST API & Metrics)**: `/v1/first-party/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
7. **AC-7 (CLI Workflows)**: `first-party-ingest`, `first-party-eval`, `first-party-inspect`, and `first-party-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
8. **AC-8 (All CI-Parity Checks & Remote CI Green)**: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`, and all remote GitHub Actions CI jobs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_first_party_fraud.py -v`
- API & CLI & Event integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "first_party"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/first-party-fraud-detection` PR.

### Exclusions

- External carrier proof-of-delivery webhooks, third-party consortium return-history networks, and distributed SQL/graph persistence (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 51 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/first_party_fraud.py` domain enums and data models + tests.
- Task 3: Implement `RefundAbuseAnalyzer` + tests.
- Task 4: Implement `FriendlyFraudAnalyzer` & `PromoAbuseDetector` + tests.
- Task 5: Implement `FirstPartyAccountStore` & `FirstPartyFraudEngine` + tests.
- Task 6: Register `FIRST_PARTY_*` / `REFUND_RESTRICTED` / `ACCOUNT_PRIVILEGES_REVOKED` events in `events.py` and wire `EventBus` into `FirstPartyFraudEngine` + tests.
- Task 7: Add `/v1/first-party/*` REST endpoints and Prometheus metrics in `api.py` + tests.
- Task 8: Add `first-party-*` CLI commands in `cli.py` + tests.
- Task 9: Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md` and verify 100% green local & remote CI.

### Micro-Commits
- `2a75fa2`..`9db5893`: Implemented `first_party_fraud.py` (`RefundAbuseAnalyzer`, `FriendlyFraudAnalyzer`, `PromoAbuseDetector`, `FirstPartyAccountStore`, `FirstPartyFraudEngine`), registered `FIRST_PARTY_*` / `REFUND_RESTRICTED` / `ACCOUNT_PRIVILEGES_REVOKED` events in `events.py`, added `/v1/first-party/*` endpoints and Prometheus metrics in `api.py`, added `first-party-*` CLI commands in `cli.py`, achieved 99.23% unit branch coverage, added API & CLI integration tests, and documented architecture and usage.


## Phase 53 — Unified Cross-Engine Risk Orchestrator & Entity Case Correlation (Done)

Phase 53 implements an in-process, zero-external-dependency Unified Cross-Engine Risk Orchestrator & Entity Case Correlation Engine (`risk_orchestrator.py`). It aggregates domain risk signals across specialized fraud engines (`ATO`, `AML`, `SYNTHETIC_IDENTITY`, `MULE`, `FIRST_PARTY`, `TRANSACTION`), detects compound multi-vector attack patterns, computes calibrated composite entity risk scores, and correlates/deduplicates investigation cases in `CaseManager`.

### Objective

Provide deterministic cross-engine entity risk orchestration, compound pattern detection, automated policy routing (`ALLOW`, `STEP_UP_CHALLENGE`, `HOLD_AND_REVIEW`, `RESTRICT_ENTITY`, `BLOCK_AND_ESCALATE`), unified `CaseManager` case correlation, `EventBus` streaming, REST API endpoints, and CLI workflows with zero external services.

### Scope

1. **Domain Models & Taxonomies (`risk_orchestrator.py`)**:
   - `RiskDomain`: `ATO`, `AML`, `SYNTHETIC_IDENTITY`, `MULE`, `FIRST_PARTY`, `TRANSACTION`, `CUSTOM`.
   - `UnifiedRiskLevel`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
   - `OrchestratorAction`: `ALLOW`, `STEP_UP_CHALLENGE`, `HOLD_AND_REVIEW`, `RESTRICT_ENTITY`, `BLOCK_AND_ESCALATE`.
   - `CrossSignalPattern`: `ATO_TO_MULE_EXFILTRATION`, `SYNTHETIC_TO_AML_LAYERING`, `SYNTHETIC_BUST_OUT`, `MULTI_VECTOR_SYNDICATE`, `ESCALATED_REPEAT_OFFENDER`.
   - `DomainRiskSignal`, `OrchestratorPolicy`, `EntityRiskProfile`, `UnifiedRiskAssessment` with lossless dict/JSON serialization.
2. **Cross-Signal Pattern Analyzer (`CrossSignalAnalyzer`)**:
   - Evaluates per-domain latest/peak risk scores for an entity and detects compound cross-engine patterns (`ATO_TO_MULE_EXFILTRATION`, `SYNTHETIC_TO_AML_LAYERING`, `SYNTHETIC_BUST_OUT`, `MULTI_VECTOR_SYNDICATE`, `ESCALATED_REPEAT_OFFENDER`) with deterministic pattern uplift.
3. **Case Correlation & Engine (`EntityCaseCorrelator`, `UnifiedRiskStore`, `UnifiedRiskOrchestrator`)**:
   - Thread-safe entity signal & assessment store with capacity eviction.
   - Calibrated composite risk scoring (max-domain dominance + weighted blend + compound pattern uplift) and policy action mapping.
   - Correlates high-risk assessments with `CaseManager` (reusing/updating an active entity case or creating a unified case to prevent duplicate alert fatigue).
   - Emits `ENTITY_RISK_ORCHESTRATED`, `CROSS_SIGNAL_PATTERN_DETECTED`, `UNIFIED_CASE_CORRELATED`, and `ENTITY_ESCALATION_TRIGGERED` events on `EventBus`.
4. **REST API (`/v1/orchestrator/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/orchestrator/signals`, `POST /v1/orchestrator/evaluate`, `GET /v1/orchestrator/assessments`, `GET /v1/orchestrator/assessments/{assessment_id}`, `GET /v1/orchestrator/entities/{entity_id}`, `GET /v1/orchestrator/metrics`.
5. **CLI Workflows (`cli.py`)**:
   - `orchestrator-ingest`, `orchestrator-eval`, `orchestrator-inspect`, `orchestrator-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `RiskDomain`, `UnifiedRiskLevel`, `OrchestratorAction`, `CrossSignalPattern`, `DomainRiskSignal`, `OrchestratorPolicy`, `EntityRiskProfile`, and `UnifiedRiskAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Cross-Signal Pattern Detection)**: `CrossSignalAnalyzer` accurately detects compound attack patterns (`ATO_TO_MULE_EXFILTRATION`, `SYNTHETIC_TO_AML_LAYERING`, `SYNTHETIC_BUST_OUT`, `MULTI_VECTOR_SYNDICATE`, `ESCALATED_REPEAT_OFFENDER`).
3. **AC-3 (Orchestrator, Store & Case Correlation)**: `UnifiedRiskOrchestrator`, `UnifiedRiskStore`, and `EntityCaseCorrelator` compute calibrated scores, enforce capacity eviction, and correlate/deduplicate `CaseManager` cases.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `ENTITY_RISK_ORCHESTRATED`, `CROSS_SIGNAL_PATTERN_DETECTED`, `UNIFIED_CASE_CORRELATED`, and `ENTITY_ESCALATION_TRIGGERED`.
5. **AC-5 (REST API & Metrics)**: `/v1/orchestrator/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `orchestrator-ingest`, `orchestrator-eval`, `orchestrator-inspect`, and `orchestrator-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`, and all remote GitHub Actions CI jobs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_risk_orchestrator.py -v`
- API & CLI & Event integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "orchestrator"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/unified-risk-orchestrator` PR.

### Exclusions

- External SOAR/SIEM webhook dispatchers and distributed streaming brokers (out of scope for in-process zero-dependency reference orchestrator).

### Micro-Task Breakdown

- Task 1: Define Phase 53 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/risk_orchestrator.py` domain enums and data models + tests.
- Task 3: Implement `CrossSignalAnalyzer` + tests.
- Task 4: Implement `EntityCaseCorrelator`, `UnifiedRiskStore`, and `UnifiedRiskOrchestrator` + tests.
- Task 5: Register `ENTITY_RISK_ORCHESTRATED` / `CROSS_SIGNAL_PATTERN_DETECTED` / `UNIFIED_CASE_CORRELATED` / `ENTITY_ESCALATION_TRIGGERED` events in `events.py` and wire `EventBus` into `UnifiedRiskOrchestrator` + tests.
- Task 6: Add `/v1/orchestrator/*` REST endpoints and Prometheus metrics in `api.py` + tests.
- Task 7: Add `orchestrator-*` CLI commands in `cli.py` + tests.
- Task 8: Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md` and verify 100% green local & remote CI.

### Micro-Commits
- `0492397`..`6f6bf62`: Implemented `risk_orchestrator.py` (`RiskDomain`, `UnifiedRiskLevel`, `OrchestratorAction`, `CrossSignalPattern`, `CrossSignalAnalyzer`, `EntityCaseCorrelator`, `UnifiedRiskStore`, `UnifiedRiskOrchestrator`), registered `ENTITY_RISK_ORCHESTRATED` / `CROSS_SIGNAL_PATTERN_DETECTED` / `UNIFIED_CASE_CORRELATED` / `ENTITY_ESCALATION_TRIGGERED` events in `events.py`, added `/v1/orchestrator/*` endpoints and Prometheus metrics in `api.py`, added `orchestrator-*` CLI commands in `cli.py`, achieved 100% branch coverage on `risk_orchestrator.py` (`1232 passed`, `97.01%` total branch coverage), and documented architecture and usage.


## Phase 54 — Automated SOAR Incident Response Playbooks & Compensating Control Containment Engine (Done)

Phase 54 implements an in-process, zero-external-dependency Automated SOAR (Security Orchestration, Automation, and Response) Incident Response Playbooks & Compensating Control Containment Engine (`soar.py`). It converts high-severity cross-engine risk assessments (`UnifiedRiskAssessment`) and compound fraud patterns into deterministic, auditable, reversible containment playbooks—issuing active entity holds (`LOCK_ACCOUNT`, `FREEZE_CARD`, `HOLD_PAYOUTS`, `REVOKE_SESSIONS`, `REQUIRE_STEP_UP`, `QUARANTINE_DEVICE`, `ESCALATE_CASE`) with TTL expiration and full operator rollback.

### Objective

Provide deterministic SOAR incident response playbook matching, automated compensating control execution, active containment ledger management with TTL expiration and rollback, `CaseManager` & `EventBus` integration, REST API endpoints (`/v1/soar/*`), Prometheus observability, and CLI workflows (`soar-*`) with zero external service dependencies.

### Scope

1. **Domain Models & Taxonomies (`soar.py`)**:
   - `ContainmentControlType`: `LOCK_ACCOUNT`, `FREEZE_CARD`, `HOLD_PAYOUTS`, `REVOKE_SESSIONS`, `REQUIRE_STEP_UP`, `QUARANTINE_DEVICE`, `ESCALATE_CASE`.
   - `PlaybookRunStatus`: `COMPLETED`, `PARTIAL`, `ROLLED_BACK`, `SKIPPED`.
   - `ContainmentState`: `ACTIVE`, `RELEASED`, `EXPIRED`.
   - `PlaybookStepSpec`, `ResponsePlaybook`, `ActiveContainmentRecord`, `PlaybookStepResult`, `PlaybookExecutionRecord` with lossless dict/JSON serialization.
2. **Default Playbook Catalog & Matcher (`PlaybookCatalog`, `build_default_playbooks`)**:
   - Built-in deterministic playbooks for `ATO_TO_MULE_EXFILTRATION`, `SYNTHETIC_TO_AML_LAYERING`, `SYNTHETIC_BUST_OUT`, `MULTI_VECTOR_SYNDICATE`, and critical-score fallback containment.
   - Matches assessments by risk level, composite score threshold, and detected `CrossSignalPattern`.
3. **Containment Ledger & SOAR Engine (`SoarStore`, `SoarEngine`)**:
   - Thread-safe store for playbooks, execution records, and active entity containments with capacity eviction and JSON persistence.
   - Executes playbook steps idempotently, records active containments with optional TTL expiry, enriches or opens `CaseManager` cases on `ESCALATE_CASE`, and supports full playbook rollback (`rollback_execution`) and individual containment release (`release_containment`).
   - Emits `SOAR_PLAYBOOK_TRIGGERED`, `SOAR_CONTAINMENT_APPLIED`, `SOAR_PLAYBOOK_COMPLETED`, and `SOAR_CONTAINMENT_ROLLED_BACK` events on `EventBus`.
4. **REST API (`/v1/soar/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/soar/execute`, `POST /v1/soar/executions/{execution_id}/rollback`, `GET /v1/soar/executions`, `GET /v1/soar/executions/{execution_id}`, `GET /v1/soar/containments/{entity_id}`, `GET /v1/soar/playbooks`, `GET /v1/soar/metrics`.
   - Prometheus counters: `fraud_soar_playbooks_executed_total`, `fraud_soar_containments_applied_total`, `fraud_soar_rollbacks_total`.
5. **CLI Workflows (`cli.py`)**:
   - `soar-execute`, `soar-rollback`, `soar-inspect`, `soar-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `ContainmentControlType`, `PlaybookRunStatus`, `ContainmentState`, `PlaybookStepSpec`, `ResponsePlaybook`, `ActiveContainmentRecord`, `PlaybookStepResult`, and `PlaybookExecutionRecord` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Playbook Catalog & Pattern Matching)**: `PlaybookCatalog` and `build_default_playbooks` deterministically match cross-signal patterns and risk thresholds.
3. **AC-3 (SOAR Engine, Containment Store & Rollback)**: `SoarEngine` and `SoarStore` apply idempotent containments, enforce TTL expiry and capacity eviction, correlate `CaseManager` cases, and cleanly roll back executions.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `SOAR_PLAYBOOK_TRIGGERED`, `SOAR_CONTAINMENT_APPLIED`, `SOAR_PLAYBOOK_COMPLETED`, and `SOAR_CONTAINMENT_ROLLED_BACK`.
5. **AC-5 (REST API & Metrics)**: `/v1/soar/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `soar-execute`, `soar-rollback`, `soar-inspect`, and `soar-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_soar.py -v`
- API & CLI & Event integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "soar"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/soar-response-playbooks` PR.

### Exclusions

- External third-party ticketing/SOAR SaaS connectors (ServiceNow, PagerDuty, Splunk SOAR) and distributed message brokers (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 54 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/soar.py` domain enums and data models + unit tests in `tests/test_soar.py`.
- Task 3: Implement `PlaybookCatalog` and `build_default_playbooks` + unit tests.
- Task 4: Implement `SoarStore` and `SoarEngine` (execution, TTL expiry, rollback, `CaseManager` escalation) + unit tests.
- Task 5: Register `SOAR_PLAYBOOK_TRIGGERED` / `SOAR_CONTAINMENT_APPLIED` / `SOAR_PLAYBOOK_COMPLETED` / `SOAR_CONTAINMENT_ROLLED_BACK` events in `src/fraud_detection/events.py` and wire `EventBus` into `SoarEngine` + tests.
- Task 6: Add `/v1/soar/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `soar-execute`, `soar-rollback`, `soar-inspect`, and `soar-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `83a9f20`..`7267ed7`: Implemented `soar.py` (`ContainmentControlType`, `PlaybookRunStatus`, `ContainmentState`, `PlaybookStepSpec`, `ResponsePlaybook`, `ActiveContainmentRecord`, `PlaybookStepResult`, `PlaybookExecutionRecord`, `build_default_playbooks`, `PlaybookCatalog`, `SoarStore`, `SoarEngine`), registered `SOAR_PLAYBOOK_TRIGGERED` / `SOAR_CONTAINMENT_APPLIED` / `SOAR_PLAYBOOK_COMPLETED` / `SOAR_CONTAINMENT_ROLLED_BACK` events in `events.py`, added `/v1/soar/*` endpoints and Prometheus metrics in `api.py`, added `soar-*` CLI commands in `cli.py`, achieved 100% branch coverage on `soar.py` (`1241 passed`, `97.07%` total branch coverage), passed remote GitHub Actions CI (`44166162216`), and documented architecture and usage.


## Phase 55 — Digital Wallet Provisioning & Network Token Fraud Defense Engine (Done)

Phase 55 implements an in-process, zero-external-dependency Digital Wallet Provisioning & Network Token Fraud Defense Engine (`wallet_fraud.py`). Modeled on Visa Token Service (VTS) and Mastercard Digital Enablement Service (MDES) issuer decisioning, it scores digital wallet tokenization requests (Apple Pay, Google Pay, Samsung Pay, Click-to-Pay, Merchant Tokens), routes provisioning into `GREEN_PATH` / `YELLOW_PATH` / `RED_PATH`, manages network token lifecycles (`PENDING_IDV`, `ACTIVE`, `SUSPENDED`, `DEACTIVATED`), and detects post-provisioning high-value spend bursts.

### Objective

Provide deterministic digital wallet provisioning risk scoring, VTS/MDES path routing, token lifecycle management (ID&V completion, suspension, deactivation, post-provisioning spend surveillance), `CaseManager` & `EventBus` integration, REST API endpoints (`/v1/wallet/*`), Prometheus metrics, and CLI workflows (`wallet-*`) with zero external service dependencies.

### Scope

1. **Domain Models & Taxonomies (`wallet_fraud.py`)**:
   - `WalletProvider`: `APPLE_PAY`, `GOOGLE_PAY`, `SAMSUNG_PAY`, `CLICK_TO_PAY`, `MERCHANT_TOKEN`.
   - `ProvisioningPath`: `GREEN_PATH`, `YELLOW_PATH`, `RED_PATH`.
   - `WalletRiskLevel`: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
   - `TokenStatus`: `PENDING_IDV`, `ACTIVE`, `SUSPENDED`, `DEACTIVATED`.
   - `WalletAnomalyType`: `DEVICE_PROVISIONING_VELOCITY`, `CARD_WALLET_FAN_OUT`, `PHONE_MISMATCH_SIM_SWAP`, `OTP_INTERCEPTION_BURST`, `GEO_ISSUER_MISMATCH`, `LOW_WALLET_ACCOUNT_TENURE`, `POST_PROVISIONING_HIGH_VALUE_BURST`, `COMPROMISED_DEVICE_REUSE`.
   - `WalletProvisioningRequest`, `WalletTokenRecord`, `WalletRiskAssessment` with lossless dict/JSON serialization.
2. **Analyzers (`ProvisioningVelocityAnalyzer`, `IdentityTelemetryAnalyzer`, `TokenLifecycleAnalyzer`)**:
   - Detects multi-card provisioning onto a single device, single-card fan-out across excessive devices/wallets, prior suspended/compromised device reuse, phone/SIM-swap anomalies, OTP retry bursts, low wallet account tenure, geo/issuer country mismatches, and rapid post-provisioning high-value spend bursts.
3. **Token Store & Defense Engine (`WalletTokenStore`, `WalletFraudEngine`)**:
   - Thread-safe token and assessment ledger with capacity eviction and JSON persistence.
   - Calibrated risk scoring (`0.0`–`1.0`), deterministic `GREEN_PATH` / `YELLOW_PATH` / `RED_PATH` decisioning, `complete_idv`, `suspend_token`, `deactivate_token`, and `record_token_spend`.
   - Escalates `RED_PATH` and post-provisioning bursts to `CaseManager` and emits `WALLET_PROVISIONING_EVALUATED`, `WALLET_TOKEN_ACTIVATED`, `WALLET_TOKEN_SUSPENDED`, and `WALLET_PROVISIONING_DECLINED` events on `EventBus`.
4. **REST API (`/v1/wallet/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/wallet/provision`, `POST /v1/wallet/tokens/{token_id}/action`, `POST /v1/wallet/tokens/{token_id}/spend`, `GET /v1/wallet/tokens/{token_id}`, `GET /v1/wallet/tokens`, `GET /v1/wallet/assessments`, `GET /v1/wallet/metrics`.
   - Prometheus counters: `fraud_wallet_provisioning_evaluations_total`, `fraud_wallet_anomalies_total`, `fraud_wallet_token_suspensions_total`.
5. **CLI Workflows (`cli.py`)**:
   - `wallet-provision`, `wallet-token-action`, `wallet-inspect`, `wallet-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `WalletProvider`, `ProvisioningPath`, `WalletRiskLevel`, `TokenStatus`, `WalletAnomalyType`, `WalletProvisioningRequest`, `WalletTokenRecord`, and `WalletRiskAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Provisioning & Identity Telemetry Analyzers)**: `ProvisioningVelocityAnalyzer`, `IdentityTelemetryAnalyzer`, and `TokenLifecycleAnalyzer` accurately detect all 8 wallet fraud anomalies.
3. **AC-3 (Wallet Engine, Store & Token Lifecycle)**: `WalletFraudEngine` and `WalletTokenStore` route `GREEN_PATH` / `YELLOW_PATH` / `RED_PATH`, enforce capacity eviction and JSON persistence, manage token lifecycle transitions, and escalate high-risk cases to `CaseManager`.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `WALLET_PROVISIONING_EVALUATED`, `WALLET_TOKEN_ACTIVATED`, `WALLET_TOKEN_SUSPENDED`, and `WALLET_PROVISIONING_DECLINED`.
5. **AC-5 (REST API & Metrics)**: `/v1/wallet/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `wallet-provision`, `wallet-token-action`, `wallet-inspect`, and `wallet-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_wallet_fraud.py -v`
- API & CLI & Event integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "wallet"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/wallet-token-fraud-defense` PR.

### Exclusions

- Live Visa VTS / Mastercard MDES network TSP webhook connectivity and carrier HLR/SS7 SIM-swap lookup APIs (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 55 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/wallet_fraud.py` domain enums and data models + unit tests in `tests/test_wallet_fraud.py`.
- Task 3: Implement `ProvisioningVelocityAnalyzer`, `IdentityTelemetryAnalyzer`, and `TokenLifecycleAnalyzer` + unit tests.
- Task 4: Implement `WalletTokenStore` and `WalletFraudEngine` (provisioning, ID&V, suspend/deactivate, post-provisioning spend surveillance, `CaseManager` escalation) + unit tests.
- Task 5: Register `WALLET_PROVISIONING_EVALUATED` / `WALLET_TOKEN_ACTIVATED` / `WALLET_TOKEN_SUSPENDED` / `WALLET_PROVISIONING_DECLINED` events in `src/fraud_detection/events.py` and wire `EventBus` into `WalletFraudEngine` + tests.
- Task 6: Add `/v1/wallet/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `wallet-provision`, `wallet-token-action`, `wallet-inspect`, and `wallet-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `ae4e0b0`..`64e6ba0`: Implemented `wallet_fraud.py` (`WalletProvider`, `ProvisioningPath`, `WalletRiskLevel`, `TokenStatus`, `WalletAnomalyType`, `WalletProvisioningRequest`, `WalletTokenRecord`, `WalletRiskAssessment`, `ProvisioningVelocityAnalyzer`, `IdentityTelemetryAnalyzer`, `TokenLifecycleAnalyzer`, `WalletTokenStore`, `WalletFraudEngine`), registered `WALLET_PROVISIONING_EVALUATED` / `WALLET_TOKEN_ACTIVATED` / `WALLET_TOKEN_SUSPENDED` / `WALLET_PROVISIONING_DECLINED` events in `events.py`, added `/v1/wallet/*` endpoints and Prometheus metrics in `api.py`, added `wallet-*` CLI commands in `cli.py`, achieved 100% branch coverage on `wallet_fraud.py` (`1249 passed`, `97.13%` total branch coverage), passed remote GitHub Actions CI (`44624203720`), and documented architecture and usage.


## Phase 56 — Event-Driven Cross-Engine Automation Bridge (Orchestrator ↔ SOAR ↔ Wallet Cascade) (Done)

Phase 56 implements an in-process, zero-external-dependency Event-Driven Cross-Engine Automation Bridge (`automation_bridge.py`) that connects `UnifiedRiskOrchestrator` (Phase 53), `SoarEngine` (Phase 54), and `WalletFraudEngine` (Phase 55) over `EventBus`. High-severity entity escalations and compound patterns automatically trigger reversible SOAR containment playbooks and suspend active digital wallet tokens, while declined wallet provisioning and post-provisioning bursts feed normalized risk signals back into `UnifiedRiskOrchestrator`—all protected by per-entity cooldown guards and zero-recursion guarantees.

### Objective

Close the autonomous detection-to-containment loop across specialized fraud engines via deterministic `EventBus` subscriptions, cooldown-protected cascade execution, auditable dispatch persistence, `/v1/automation/*` REST endpoints, Prometheus metrics, and `automation-*` CLI workflows with zero external services.

### Scope

1. **Domain Models & Taxonomies (`automation_bridge.py`)**:
   - `BridgeRuleAction`: `TRIGGER_SOAR_PLAYBOOK`, `SUSPEND_ENTITY_WALLET_TOKENS`, `INGEST_ORCHESTRATOR_SIGNAL`, `FULL_CONTAINMENT_CASCADE`.
   - `BridgeDispatchStatus`: `EXECUTED`, `SKIPPED_COOLDOWN`, `SKIPPED_DISABLED`, `FAILED`.
   - `BridgePolicy` and `BridgeDispatchRecord` with lossless dict/JSON serialization.
2. **Audit Store & Cooldown Ledger (`AutomationBridgeStore`)**:
   - Thread-safe bounded ledger of automated cross-engine dispatches with per-entity/action cooldown tracking, capacity eviction, filtering, summary metrics, and JSON persistence.
3. **Event-Driven Bridge Engine (`CrossEngineAutomationBridge`)**:
   - Idempotent `attach()` / `detach()` lifecycle on `EventBus`, plus `pause()` / `resume()` and `update_policy()`.
   - Reacts to `ENTITY_ESCALATION_TRIGGERED` / `CROSS_SIGNAL_PATTERN_DETECTED` by executing matching SOAR playbooks and suspending active wallet tokens for the target entity/card.
   - Reacts to `WALLET_PROVISIONING_DECLINED` / `WALLET_TOKEN_SUSPENDED` by ingesting normalized `DomainRiskSignal` records into `UnifiedRiskOrchestrator`.
   - Supports manual operator cascade via `trigger_cascade(...)` and emits `AUTOMATION_BRIDGE_EXECUTED` / `AUTOMATION_BRIDGE_SKIPPED` events with strict loop prevention.
4. **REST API (`/v1/automation/*`) & Prometheus Metrics (`api.py`)**:
   - `GET /v1/automation/status`, `POST /v1/automation/policy`, `POST /v1/automation/trigger`, `GET /v1/automation/dispatches`, `GET /v1/automation/dispatches/{dispatch_id}`.
   - Prometheus counters: `fraud_automation_bridge_dispatches_total`, `fraud_automation_bridge_tokens_suspended_total`, `fraud_automation_bridge_soar_triggers_total`.
5. **CLI Workflows (`cli.py`)**:
   - `automation-cascade`, `automation-dispatches`, `automation-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `BridgeRuleAction`, `BridgeDispatchStatus`, `BridgePolicy`, and `BridgeDispatchRecord` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Audit Store & Cooldown Ledger)**: `AutomationBridgeStore` enforces capacity eviction, cooldown windows, filtering, summary metrics, and JSON persistence.
3. **AC-3 (Event-Driven Cascade & Loop Prevention)**: `CrossEngineAutomationBridge` bridges `UnifiedRiskOrchestrator`, `SoarEngine`, and `WalletFraudEngine` via `EventBus` without infinite recursion, supporting `attach`/`detach`, `pause`/`resume`, and manual `trigger_cascade`.
4. **AC-4 (EventBus Streaming)**: Bridge dispatches emit `AUTOMATION_BRIDGE_EXECUTED` and `AUTOMATION_BRIDGE_SKIPPED` events registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/automation/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `automation-cascade`, `automation-dispatches`, and `automation-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_automation_bridge.py -v`
- API & CLI & Event integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "automation"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/cross-engine-automation-bridge` PR.

### Exclusions

- External Kafka/RabbitMQ distributed event brokers and multi-region consensus locks (out of scope for in-process zero-dependency reference bridge).

### Micro-Task Breakdown

- Task 1: Define Phase 56 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/automation_bridge.py` domain enums and data models + unit tests in `tests/test_automation_bridge.py`.
- Task 3: Implement `AutomationBridgeStore` + unit tests.
- Task 4: Register `AUTOMATION_BRIDGE_EXECUTED` / `AUTOMATION_BRIDGE_SKIPPED` events in `src/fraud_detection/events.py` and implement `CrossEngineAutomationBridge` + unit tests (100% branch coverage).
- Task 5: Wire `CrossEngineAutomationBridge` into `create_app`, add `/v1/automation/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 6: Add `automation-cascade`, `automation-dispatches`, and `automation-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `459e8a0`..`ce44d91`: Implemented `automation_bridge.py` (`BridgeRuleAction`, `BridgeDispatchStatus`, `BridgePolicy`, `BridgeDispatchRecord`, `AutomationBridgeStore`, `CrossEngineAutomationBridge`), registered `AUTOMATION_BRIDGE_EXECUTED` / `AUTOMATION_BRIDGE_SKIPPED` events in `events.py`, wired `CrossEngineAutomationBridge` into `create_app` with `/v1/automation/*` REST endpoints and Prometheus metrics in `api.py`, added `automation-*` CLI commands in `cli.py`, achieved 100% branch coverage on `automation_bridge.py` (`1257 passed`, `97.17%` total branch coverage), passed remote GitHub Actions CI (`45031257239`), and documented architecture and usage.


## Phase 57 — Authorized Push Payment (APP) Scam & Social Engineering Defense Engine (Done)

Status: Done.

### Objective

Deliver an in-process, zero-dependency **Authorized Push Payment (APP) Scam & Social Engineering Defense Engine** (`src/fraud_detection/app_scam.py`) that detects genuine-customer payments initiated under social engineering coercion or deception (impersonation, investment/crypto, romance/pig-butchering, invoice redirection/BEC, remote-access coaching), applies graduated behavioral friction and cooling-off holds, escalates high-risk scams to `CaseManager`, streams lifecycle events to `EventBus`, and exposes full REST API (`/v1/app-scam/*`), Prometheus metrics, and CLI (`app-scam-*`) workflows.

### Scope

1. **Domain Models & Taxonomies (`src/fraud_detection/app_scam.py`)**:
   - `ScamTypology`, `ScamRiskLevel`, `ScamInterventionAction`, `ScamSignalType`, `CoolingOffHoldStatus`.
   - `AppPaymentContext`, `ScamSignal`, `ScamCoolingOffHold`, `AppScamAssessment` with strict validation and JSON serialization/deserialization.
2. **Specialized Social Engineering & Payee Analyzers**:
   - `BehavioralCoachingAnalyzer`: detects active voice call / remote-access tool (RAT) / screen-sharing during payment initiation, copy-paste payee entry, session hesitation/scripted velocity, and elder/vulnerable account anomalies.
   - `PayeeBeneficiaryAnalyzer`: detects first-time payee high-value transfers, Confirmation of Payee (CoP) name mismatch, crypto/high-risk rail usage, and invoice redirection / BEC signals.
   - `TransferEscalationAnalyzer`: detects pig-butchering / investment test-then-escalate transfer sequences and rapid balance-drain sequences to newly added payees.
3. **Store & Defense Engine (`AppScamStore`, `AppScamDefenseEngine`)**:
   - Thread-safe ledger with capacity eviction, cooling-off hold lifecycle (`resolve_hold`: `RELEASED` or `CONFIRMED_SCAM_CANCELLED`), per-sender transfer history, summary metrics, and JSON persistence.
   - Calibrated risk scoring (`0.0`–`1.0`), deterministic typology classification, graduated intervention routing (`ALLOW`, `DYNAMIC_WARNING`, `COOLING_OFF_HOLD`, `CALLBACK_VERIFICATION`, `BLOCK_AND_ESCALATE`), tailored customer warning messages, `CaseManager` escalation, and `EventBus` streaming (`APP_SCAM_ASSESSED`, `APP_SCAM_HOLD_PLACED`, `APP_SCAM_BLOCKED`, `APP_SCAM_HOLD_RESOLVED`).
4. **REST API (`/v1/app-scam/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/app-scam/evaluate`, `GET /v1/app-scam/assessments`, `GET /v1/app-scam/assessments/{assessment_id}`, `GET /v1/app-scam/holds`, `POST /v1/app-scam/holds/{hold_id}/resolve`, `GET /v1/app-scam/metrics`.
   - Prometheus counters: `fraud_app_scam_evaluations_total`, `fraud_app_scam_signals_total`, `fraud_app_scam_holds_total`.
5. **CLI Workflows (`cli.py`)**:
   - `app-scam-evaluate`, `app-scam-hold-resolve`, `app-scam-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `ScamTypology`, `ScamRiskLevel`, `ScamInterventionAction`, `ScamSignalType`, `CoolingOffHoldStatus`, `AppPaymentContext`, `ScamSignal`, `ScamCoolingOffHold`, and `AppScamAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Social Engineering & Payee Analyzers)**: `BehavioralCoachingAnalyzer`, `PayeeBeneficiaryAnalyzer`, and `TransferEscalationAnalyzer` accurately detect all 8 APP scam signal types.
3. **AC-3 (Store, Cooling-Off Holds & Defense Engine)**: `AppScamStore` and `AppScamDefenseEngine` enforce capacity eviction, JSON persistence, calibrated scoring, typology classification, cooling-off hold resolution, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `APP_SCAM_ASSESSED`, `APP_SCAM_HOLD_PLACED`, `APP_SCAM_BLOCKED`, and `APP_SCAM_HOLD_RESOLVED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/app-scam/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `app-scam-evaluate`, `app-scam-hold-resolve`, and `app-scam-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_app_scam.py -v`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "app_scam"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/app-scam-defense` PR.

### Exclusions

- Live UK Confirmation of Payee (CoP) / Open Banking directory APIs and telco real-time call-state webhooks (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 57 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/app_scam.py` domain enums and data models + unit tests in `tests/test_app_scam.py`.
- Task 3: Implement `BehavioralCoachingAnalyzer`, `PayeeBeneficiaryAnalyzer`, and `TransferEscalationAnalyzer` + unit tests.
- Task 4: Implement `AppScamStore` and `AppScamDefenseEngine` (assessment, typology classification, cooling-off holds, `CaseManager` escalation) + unit tests.
- Task 5: Register `APP_SCAM_ASSESSED`, `APP_SCAM_HOLD_PLACED`, `APP_SCAM_BLOCKED`, and `APP_SCAM_HOLD_RESOLVED` events in `src/fraud_detection/events.py` and wire `EventBus` into `AppScamDefenseEngine` + tests.
- Task 6: Wire `AppScamDefenseEngine` into `create_app`, add `/v1/app-scam/*` REST endpoints and Prometheus metrics in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `app-scam-evaluate`, `app-scam-hold-resolve`, and `app-scam-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `7ab6a35`..`b67fdbc`: Implemented `app_scam.py` (`ScamTypology`, `ScamRiskLevel`, `ScamInterventionAction`, `ScamSignalType`, `CoolingOffHoldStatus`, `AppPaymentContext`, `ScamSignal`, `ScamCoolingOffHold`, `AppScamAssessment`, `BehavioralCoachingAnalyzer`, `PayeeBeneficiaryAnalyzer`, `TransferEscalationAnalyzer`, `AppScamStore`, `classify_scam_typology`, `AppScamDefenseEngine`), registered `APP_SCAM_ASSESSED` / `APP_SCAM_HOLD_PLACED` / `APP_SCAM_BLOCKED` / `APP_SCAM_HOLD_RESOLVED` events in `events.py`, wired `AppScamDefenseEngine` into `create_app` with `/v1/app-scam/*` REST endpoints and Prometheus counters in `api.py`, added `app-scam-*` CLI commands in `cli.py`, achieved 100% branch coverage on `app_scam.py` (`1270 passed`, `97.21%` total branch coverage), passed remote GitHub Actions CI (`45668200521`), and documented architecture and usage.


## Phase 58 — APP Scam ↔ Mule Beneficiary Correlation & Cross-Engine Automation Bridge Integration (In Progress)

Status: In Progress.

### Objective

Connect `AppScamDefenseEngine` (Phase 57) with `MuleDetectionEngine` (Phase 50), `UnifiedRiskOrchestrator` (Phase 53), `SoarEngine` (Phase 54), and `CrossEngineAutomationBridge` (Phase 56) so confirmed APP scam blocks and cancelled cooling-off holds automatically feed `APP_SCAM` domain signals into `UnifiedRiskOrchestrator`, evaluate beneficiary mule risk, detect the compound `APP_SCAM_TO_MULE_BENEFICIARY` cross-signal pattern, and trigger cooldown-guarded reversible SOAR containment.

### Scope

1. **UnifiedRiskOrchestrator Extension (`src/fraud_detection/risk_orchestrator.py`)**:
   - Add `RiskDomain.APP_SCAM = "app_scam"` with default weight `1.15`.
   - Add `CrossSignalPattern.APP_SCAM_TO_MULE_BENEFICIARY = "app_scam_to_mule_beneficiary"` detected in `CrossSignalAnalyzer` when `APP_SCAM` co-occurs with elevated `MULE` or `AML` risk.
2. **Cross-Engine Automation Bridge Extension (`src/fraud_detection/automation_bridge.py`)**:
   - Add `BridgeRuleAction.CORRELATE_APP_SCAM_MULE` and additive policy flags `BridgePolicy.auto_forward_app_scam_signals` and `BridgePolicy.auto_correlate_mule_beneficiaries`.
   - Subscribe `CrossEngineAutomationBridge` to `APP_SCAM_BLOCKED` and `APP_SCAM_HOLD_RESOLVED` (confirmed scam cancellations) with zero-recursion and cooldown guards.
   - Add `correlate_app_scam_incident(...)` method that ingests `APP_SCAM` signals into `UnifiedRiskOrchestrator`, evaluates beneficiary inbound transfer risk via `MuleDetectionEngine` (when attached), triggers SOAR containment when beneficiary risk exceeds threshold, and tracks `app_scam_correlations_count` in `AutomationBridgeStore.summary()`.
3. **REST API & Prometheus Metrics (`src/fraud_detection/api.py`)**:
   - Wire `mule_engine` into `CrossEngineAutomationBridge` inside `create_app`.
   - Extend `AutomationPolicyRequest` with optional `auto_forward_app_scam_signals` and `auto_correlate_mule_beneficiaries`.
   - Add `POST /v1/automation/correlate-app-scam` endpoint and `fraud_automation_bridge_app_scam_correlations_total` Prometheus counter.
4. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Add `automation-correlate-app-scam` CLI command (table & JSON output, store persistence) and display `APP Scam Correlations` in `automation-summary`.
5. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Orchestrator APP_SCAM Domain & Cross-Signal Pattern)**: `RiskDomain.APP_SCAM` and `CrossSignalPattern.APP_SCAM_TO_MULE_BENEFICIARY` serialize/deserialize cleanly and trigger in `CrossSignalAnalyzer` with unit tests in `tests/test_risk_orchestrator.py`.
2. **AC-2 (Automation Bridge Policy, Action & Summary)**: `BridgeRuleAction.CORRELATE_APP_SCAM_MULE`, `BridgePolicy` APP scam toggles, and `AutomationBridgeStore.summary()["app_scam_correlations_count"]` work with backward-compatible defaults in `tests/test_automation_bridge.py`.
3. **AC-3 (Event-Driven & Manual APP Scam ↔ Mule ↔ SOAR Correlation)**: `CrossEngineAutomationBridge` handles `APP_SCAM_BLOCKED` and confirmed `APP_SCAM_HOLD_RESOLVED` events and manual `correlate_app_scam_incident(...)` calls without recursion loops, correlating `MuleDetectionEngine`, `UnifiedRiskOrchestrator`, and `SoarEngine`.
4. **AC-4 (REST API & Prometheus Metrics)**: `POST /v1/automation/correlate-app-scam`, updated `POST /v1/automation/policy`, and `fraud_automation_bridge_app_scam_correlations_total` work end to end and are verified in `tests/test_api.py`.
5. **AC-5 (CLI Workflow)**: `automation-correlate-app-scam` and updated `automation-summary` work end to end and are verified in `tests/test_cli.py` and live CLI execution.
6. **AC-6 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_risk_orchestrator.py tests/test_automation_bridge.py -v`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "automation"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/app-scam-bridge-correlation` PR.

### Exclusions

- External inter-bank mule registry APIs and real-time Confirmation of Payee (CoP) directory writes (out of scope for in-process reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 58 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Add `RiskDomain.APP_SCAM` and `CrossSignalPattern.APP_SCAM_TO_MULE_BENEFICIARY` in `src/fraud_detection/risk_orchestrator.py` + unit tests in `tests/test_risk_orchestrator.py`.
- Task 3: Extend `BridgeRuleAction`, `BridgePolicy`, `AutomationBridgeStore`, and `CrossEngineAutomationBridge` in `src/fraud_detection/automation_bridge.py` for APP Scam ↔ Mule ↔ SOAR correlation + unit tests in `tests/test_automation_bridge.py`.
- Task 4: Wire `mule_engine` into `CrossEngineAutomationBridge`, add `POST /v1/automation/correlate-app-scam`, policy flags, and Prometheus counter in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 5: Add `automation-correlate-app-scam` CLI command and `automation-summary` correlation output in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 6: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.


## Phase 59 — Real-Time Card-Testing & BIN Enumeration Defense Engine (Done)

Status: Done.

### Objective

Deliver an in-process, zero-dependency **Real-Time Card-Testing & BIN Enumeration Defense Engine** (`src/fraud_detection/card_testing.py`) that detects automated card-testing storms (sub-dollar micro-authorization probes, `$0` verification abuse, sequential PAN/BIN sweeps, CVV/expiry/AVS brute-force bursts, gateway stuffing, and decline-ratio spikes), applies reversible BIN/IP throttle rules, escalates high-severity attacks to `CaseManager`, streams lifecycle events to `EventBus`, and exposes full REST API (`/v1/card-testing/*`), Prometheus metrics, and CLI (`card-testing-*`) workflows.

### Scope

1. **Domain Models & Taxonomies (`src/fraud_detection/card_testing.py`)**:
   - `CardTestingSignalType`, `CardTestingRiskLevel`, `CardTestingAction`, `AuthOutcome`, `ThrottleStatus`.
   - `AuthProbeEvent`, `CardTestingSignal`, `BinThrottleRule`, `CardTestingAssessment` with strict validation and JSON serialization/deserialization.
2. **Specialized Card-Testing & BIN Enumeration Analyzers**:
   - `MicroAuthStormAnalyzer`: detects sub-dollar/micro-amount probe bursts and `$0` card-on-file verification abuse per IP/merchant.
   - `BinEnumerationAnalyzer`: detects multi-PAN BIN sweeps sharing the same 6-digit BIN prefix and rapid multi-card gateway stuffing velocity.
   - `DeclineBruteForceAnalyzer`: detects repeated CVV/expiry/AVS mismatch brute-force attempts and high decline-ratio spikes.
3. **Store & Defense Engine (`CardTestingStore`, `CardTestingDefenseEngine`)**:
   - Thread-safe probe, assessment, and throttle ledger with capacity eviction, active throttle checks, `lift_throttle`, summary metrics, and JSON persistence.
   - Calibrated Noisy-OR scoring (`0.0`–`1.0`), deterministic action routing (`ALLOW`, `CHALLENGE_CAPTCHA_3DS`, `RATE_LIMIT_GATEWAY`, `BLOCK_IP_OR_BIN`, `BLOCK_AND_ESCALATE`), automatic BIN/IP throttling, `CaseManager` escalation, and `EventBus` streaming (`CARD_TESTING_EVALUATED`, `CARD_TESTING_ATTACK_DETECTED`, `BIN_THROTTLE_APPLIED`, `BIN_THROTTLE_LIFTED`).
4. **REST API (`/v1/card-testing/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/card-testing/evaluate`, `GET /v1/card-testing/assessments`, `GET /v1/card-testing/assessments/{assessment_id}`, `GET /v1/card-testing/throttles`, `POST /v1/card-testing/throttles/{throttle_id}/lift`, `GET /v1/card-testing/metrics`.
   - Prometheus counters: `fraud_card_testing_evaluations_total`, `fraud_card_testing_signals_total`, `fraud_card_testing_throttles_total`.
5. **CLI Workflows (`cli.py`)**:
   - `card-testing-evaluate`, `card-testing-throttle-lift`, `card-testing-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `CardTestingSignalType`, `CardTestingRiskLevel`, `CardTestingAction`, `AuthOutcome`, `ThrottleStatus`, `AuthProbeEvent`, `CardTestingSignal`, `BinThrottleRule`, and `CardTestingAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Card-Testing & BIN Analyzers)**: `MicroAuthStormAnalyzer`, `BinEnumerationAnalyzer`, and `DeclineBruteForceAnalyzer` accurately detect all 6 card-testing signal types.
3. **AC-3 (Store, Throttles & Defense Engine)**: `CardTestingStore` and `CardTestingDefenseEngine` enforce capacity eviction, JSON persistence, calibrated scoring, automatic BIN/IP throttling, throttle lifting, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `CARD_TESTING_EVALUATED`, `CARD_TESTING_ATTACK_DETECTED`, `BIN_THROTTLE_APPLIED`, and `BIN_THROTTLE_LIFTED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/card-testing/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `card-testing-evaluate`, `card-testing-throttle-lift`, and `card-testing-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_card_testing.py -v`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "card_testing"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/card-testing-bin-defense` PR.

### Exclusions

- External WAF/CDN BGP IP blackholing and live Visa/Mastercard scheme BIN-blocking feeds (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 59 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/card_testing.py` domain enums and data models + unit tests in `tests/test_card_testing.py`.
- Task 3: Implement `MicroAuthStormAnalyzer`, `BinEnumerationAnalyzer`, and `DeclineBruteForceAnalyzer` + unit tests.
- Task 4: Implement `CardTestingStore` and `CardTestingDefenseEngine` (scoring, throttling, lifting, `CaseManager` escalation) + unit tests.
- Task 5: Register `CARD_TESTING_EVALUATED`, `CARD_TESTING_ATTACK_DETECTED`, `BIN_THROTTLE_APPLIED`, and `BIN_THROTTLE_LIFTED` events in `src/fraud_detection/events.py` and wire `EventBus` into `CardTestingDefenseEngine` + tests.
- Task 6: Wire `CardTestingDefenseEngine` into `create_app`, add `/v1/card-testing/*` REST endpoints and Prometheus counters in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `card-testing-evaluate`, `card-testing-throttle-lift`, and `card-testing-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `89bcb7a`..`5821c78`: Implemented `card_testing.py` (`CardTestingSignalType`, `CardTestingRiskLevel`, `CardTestingAction`, `AuthOutcome`, `ThrottleStatus`, `AuthProbeEvent`, `CardTestingSignal`, `BinThrottleRule`, `CardTestingAssessment`, `MicroAuthStormAnalyzer`, `BinEnumerationAnalyzer`, `DeclineBruteForceAnalyzer`, `CardTestingStore`, `CardTestingDefenseEngine`), registered `CARD_TESTING_EVALUATED` / `CARD_TESTING_ATTACK_DETECTED` / `BIN_THROTTLE_APPLIED` / `BIN_THROTTLE_LIFTED` events in `events.py`, wired `CardTestingDefenseEngine` into `create_app` with `/v1/card-testing/*` REST endpoints and Prometheus counters in `api.py`, added `card-testing-*` CLI commands in `cli.py`, stabilized default pipeline stage timeout (`1.0s`) for Python 3.12 coverage runners in `pipeline.py`, passed full local CI (`1284 passed`, `97.24%` total branch coverage) and remote GitHub Actions CI (`46190876737`), and documented architecture and usage.


## Phase 60 — Card-Testing ↔ Merchant Bust-Out Correlation & Cross-Engine Automation Bridge Integration (Done)

Status: Done.

### Objective

Connect `CardTestingDefenseEngine` (Phase 59) with `UnifiedRiskOrchestrator` (Phase 53), `SoarEngine` (Phase 54), and `CrossEngineAutomationBridge` (Phase 56) so automated BIN/IP card-testing storms automatically feed `CARD_TESTING` domain signals into `UnifiedRiskOrchestrator`, detect the compound `CARD_TESTING_TO_MERCHANT_BUST_OUT` cross-signal pattern, apply merchant-level gateway throttle protection, and trigger cooldown-guarded reversible SOAR containment.

### Scope

1. **UnifiedRiskOrchestrator Extension (`src/fraud_detection/risk_orchestrator.py`)**:
   - Add `RiskDomain.CARD_TESTING = "card_testing"` with default weight `1.15`.
   - Add `CrossSignalPattern.CARD_TESTING_TO_MERCHANT_BUST_OUT = "card_testing_to_merchant_bust_out"` detected in `CrossSignalAnalyzer` when `CARD_TESTING` co-occurs with elevated `TRANSACTION`, `AML`, or `FIRST_PARTY` risk.
2. **Cross-Engine Automation Bridge Extension (`src/fraud_detection/automation_bridge.py`)**:
   - Add `BridgeRuleAction.CORRELATE_CARD_TESTING_MERCHANT` and additive policy flags `BridgePolicy.auto_forward_card_testing_signals` and `BridgePolicy.auto_protect_merchant_gateways`.
   - Subscribe `CrossEngineAutomationBridge` to `CARD_TESTING_ATTACK_DETECTED` and `BIN_THROTTLE_APPLIED` with zero-recursion and cooldown guards.
   - Add `correlate_card_testing_incident(...)` method that ingests `CARD_TESTING` signals into `UnifiedRiskOrchestrator`, applies merchant gateway throttle protection via `CardTestingDefenseEngine` (when attached), triggers SOAR containment, and tracks `card_testing_correlations_count` in `AutomationBridgeStore.summary()`.
3. **REST API & Prometheus Metrics (`src/fraud_detection/api.py`)**:
   - Wire `card_testing_engine` into `CrossEngineAutomationBridge` inside `create_app`.
   - Extend `AutomationPolicyRequest` with optional `auto_forward_card_testing_signals` and `auto_protect_merchant_gateways`.
   - Add `POST /v1/automation/correlate-card-testing` endpoint and `fraud_automation_bridge_card_testing_correlations_total` Prometheus counter.
4. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Add `automation-correlate-card-testing` CLI command (table & JSON output, store persistence) and display `Card-Testing Corr.` in `automation-summary`.
5. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Orchestrator `CARD_TESTING` Domain & Cross-Signal Pattern)**: `RiskDomain.CARD_TESTING` and `CrossSignalPattern.CARD_TESTING_TO_MERCHANT_BUST_OUT` serialize/deserialize cleanly and trigger in `CrossSignalAnalyzer` with unit tests in `tests/test_risk_orchestrator.py`.
2. **AC-2 (Automation Bridge Policy, Action & Summary)**: `BridgeRuleAction.CORRELATE_CARD_TESTING_MERCHANT`, `BridgePolicy` card-testing toggles, and `AutomationBridgeStore.summary()["card_testing_correlations_count"]` work with backward-compatible defaults in `tests/test_automation_bridge.py`.
3. **AC-3 (Event-Driven & Manual Card-Testing ↔ Merchant ↔ SOAR Correlation)**: `CrossEngineAutomationBridge` handles `CARD_TESTING_ATTACK_DETECTED` and `BIN_THROTTLE_APPLIED` events and manual `correlate_card_testing_incident(...)` calls without recursion loops, applying merchant gateway throttles and triggering SOAR containment.
4. **AC-4 (REST API & Prometheus Metrics)**: `POST /v1/automation/correlate-card-testing`, updated `POST /v1/automation/policy`, and `fraud_automation_bridge_card_testing_correlations_total` work end to end and are verified in `tests/test_api.py`.
5. **AC-5 (CLI Workflow)**: `automation-correlate-card-testing` and updated `automation-summary` work end to end and are verified in `tests/test_cli.py` and live CLI execution.
6. **AC-6 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_risk_orchestrator.py tests/test_automation_bridge.py -v`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "automation"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/card-testing-bridge-correlation` PR.

### Exclusions

- Live payment-processor merchant-account suspension APIs and external WAF rule pushes (out of scope for in-process reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 60 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Add `RiskDomain.CARD_TESTING` and `CrossSignalPattern.CARD_TESTING_TO_MERCHANT_BUST_OUT` in `src/fraud_detection/risk_orchestrator.py` + unit tests in `tests/test_risk_orchestrator.py`.
- Task 3: Extend `BridgeRuleAction`, `BridgePolicy`, `AutomationBridgeStore`, and `CrossEngineAutomationBridge` in `src/fraud_detection/automation_bridge.py` for Card-Testing ↔ Merchant ↔ SOAR correlation + unit tests in `tests/test_automation_bridge.py`.
- Task 4: Wire `card_testing_engine` into `CrossEngineAutomationBridge`, add `POST /v1/automation/correlate-card-testing`, policy flags, and Prometheus counter in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 5: Add `automation-correlate-card-testing` CLI command and `automation-summary` correlation output in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 6: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `9bdd5aa`..`0727735`: Added `RiskDomain.CARD_TESTING` and `CrossSignalPattern.CARD_TESTING_TO_MERCHANT_BUST_OUT` in `risk_orchestrator.py`, extended `CrossEngineAutomationBridge` (`BridgeRuleAction.CORRELATE_CARD_TESTING_MERCHANT`, `BridgePolicy` card-testing toggles, `correlate_card_testing_incident`, `CARD_TESTING_ATTACK_DETECTED` / `BIN_THROTTLE_APPLIED` EventBus handlers, `card_testing_correlations_count`), wired `card_testing_engine` into `CrossEngineAutomationBridge` in `api.py` with `POST /v1/automation/correlate-card-testing` and `fraud_automation_bridge_card_testing_correlations_total`, added `automation-correlate-card-testing` CLI command in `cli.py`, passed full local CI (`1288 passed`, `97.23%` total branch coverage) and remote GitHub Actions CI (`46544484343`), and documented architecture and usage.


## Phase 61 — Promo, Referral & Loyalty Points Abuse Defense Engine (Done)

Status: Done.

### Objective

Deliver an in-process, zero-dependency **Promo, Referral & Loyalty Points Abuse Defense Engine** (`src/fraud_detection/promo_abuse.py`) that detects multi-account coupon farming, self-referral rings, loyalty point liquidation bursts, voucher velocity spikes, and new-account bonus harvesting, applies reversible loyalty wallet freezes, escalates high-risk abuse to `CaseManager`, streams lifecycle events to `EventBus`, and exposes full REST API (`/v1/promo-abuse/*`), Prometheus metrics, and CLI (`promo-abuse-*`) workflows.

### Scope

1. **Domain Models & Taxonomies (`src/fraud_detection/promo_abuse.py`)**:
   - `PromoEventType`, `PromoAbuseSignalType`, `PromoRiskLevel`, `PromoDefenseAction`, `WalletFreezeStatus`.
   - `PromoActivityEvent`, `PromoAbuseSignal`, `LoyaltyWalletFreeze`, `PromoAbuseAssessment` with strict validation and JSON serialization/deserialization.
2. **Specialized Promo & Loyalty Abuse Analyzers**:
   - `CouponFarmingAnalyzer`: detects `MULTI_ACCOUNT_COUPON_FARMING` (multiple accounts sharing a device/IP redeeming the same promo code) and `VOUCHER_VELOCITY_SPIKE`.
   - `ReferralRingAnalyzer`: detects `SELF_REFERRAL_RING` (self-referral, reciprocal A↔B rings, shared device/IP/payment instrument) and `NEW_ACCOUNT_BONUS_HARVESTING`.
   - `LoyaltyLiquidationAnalyzer`: detects `LOYALTY_POINT_LIQUIDATION_BURST` (high balance-drain ratio or rapid multi-burn point liquidation).
3. **Store & Defense Engine (`PromoAbuseStore`, `PromoAbuseDefenseEngine`)**:
   - Thread-safe ledger with capacity eviction, active wallet freeze lookup and resolution (`resolve_freeze`: `RELEASED` or `CONFIRMED_ABUSE_FORFEITED`), summary metrics (`protected_promo_value`), and JSON persistence.
   - Calibrated Noisy-OR scoring (`0.0`–`1.0`), deterministic action routing (`ALLOW`, `REQUIRE_IDENTITY_VERIFICATION`, `REVOKE_PROMO_CREDIT`, `FREEZE_LOYALTY_WALLET`, `BLOCK_AND_ESCALATE`), `CaseManager` escalation, and `EventBus` streaming (`PROMO_ABUSE_EVALUATED`, `PROMO_ABUSE_DETECTED`, `LOYALTY_WALLET_FROZEN`, `LOYALTY_WALLET_RESOLVED`).
4. **REST API (`/v1/promo-abuse/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/promo-abuse/evaluate`, `GET /v1/promo-abuse/assessments`, `GET /v1/promo-abuse/assessments/{assessment_id}`, `GET /v1/promo-abuse/freezes`, `POST /v1/promo-abuse/freezes/{freeze_id}/resolve`, `GET /v1/promo-abuse/metrics`.
   - Prometheus counters: `fraud_promo_abuse_evaluations_total`, `fraud_promo_abuse_signals_total`, `fraud_promo_abuse_freezes_total`.
5. **CLI Workflows (`cli.py`)**:
   - `promo-abuse-evaluate`, `promo-abuse-freeze-resolve`, `promo-abuse-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `PromoEventType`, `PromoAbuseSignalType`, `PromoRiskLevel`, `PromoDefenseAction`, `WalletFreezeStatus`, `PromoActivityEvent`, `PromoAbuseSignal`, `LoyaltyWalletFreeze`, and `PromoAbuseAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (Promo & Loyalty Analyzers)**: `CouponFarmingAnalyzer`, `ReferralRingAnalyzer`, and `LoyaltyLiquidationAnalyzer` accurately detect all 5 promo/loyalty abuse signal types.
3. **AC-3 (Store, Wallet Freezes & Defense Engine)**: `PromoAbuseStore` and `PromoAbuseDefenseEngine` enforce capacity eviction, JSON persistence, calibrated scoring, automatic loyalty wallet freezing, freeze resolution, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `PROMO_ABUSE_EVALUATED`, `PROMO_ABUSE_DETECTED`, `LOYALTY_WALLET_FROZEN`, and `LOYALTY_WALLET_RESOLVED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/promo-abuse/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `promo-abuse-evaluate`, `promo-abuse-freeze-resolve`, and `promo-abuse-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_promo_abuse.py -v`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "promo_abuse"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/promo-loyalty-abuse-defense` PR.

### Exclusions

- External marketing-automation CRM coupon revocation webhooks and third-party airline/hotel loyalty clearinghouse integrations (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 61 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/promo_abuse.py` domain enums and data models + unit tests in `tests/test_promo_abuse.py`.
- Task 3: Implement `CouponFarmingAnalyzer`, `ReferralRingAnalyzer`, and `LoyaltyLiquidationAnalyzer` + unit tests.
- Task 4: Implement `PromoAbuseStore` and `PromoAbuseDefenseEngine` (scoring, wallet freezes, resolution, `CaseManager` escalation) + unit tests.
- Task 5: Register `PROMO_ABUSE_EVALUATED`, `PROMO_ABUSE_DETECTED`, `LOYALTY_WALLET_FROZEN`, and `LOYALTY_WALLET_RESOLVED` events in `src/fraud_detection/events.py` and wire `EventBus` into `PromoAbuseDefenseEngine` + tests.
- Task 6: Wire `PromoAbuseDefenseEngine` into `create_app`, add `/v1/promo-abuse/*` REST endpoints and Prometheus counters in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `promo-abuse-evaluate`, `promo-abuse-freeze-resolve`, and `promo-abuse-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `8eda5c7`..`68cc911`: Implemented `src/fraud_detection/promo_abuse.py` (`PromoEventType`, `PromoAbuseSignalType`, `PromoRiskLevel`, `PromoDefenseAction`, `WalletFreezeStatus`, `PromoActivityEvent`, `PromoAbuseSignal`, `LoyaltyWalletFreeze`, `PromoAbuseAssessment`, `CouponFarmingAnalyzer`, `ReferralRingAnalyzer`, `LoyaltyLiquidationAnalyzer`, `PromoAbuseStore`, `PromoAbuseDefenseEngine`), registered `PROMO_ABUSE_*` and `LOYALTY_WALLET_*` events in `events.py`, added `/v1/promo-abuse/*` REST endpoints and Prometheus counters in `api.py`, added `promo-abuse-evaluate`, `promo-abuse-freeze-resolve`, and `promo-abuse-summary` CLI commands in `cli.py`, added unit/API/CLI tests (`tests/test_promo_abuse.py`, `tests/test_api.py`, `tests/test_cli.py`), documented architecture and usage in `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1298 passed`, `97.28%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `47012211426`).


## Phase 62 — Promo/Loyalty Abuse ↔ First-Party & SOAR Cross-Engine Automation Bridge Integration (Done)

Status: Done.

### Objective

Connect `PromoAbuseDefenseEngine` (Phase 61) with `UnifiedRiskOrchestrator` (Phase 53), `SoarEngine` (Phase 54), and `CrossEngineAutomationBridge` (Phase 56) over `EventBus` so confirmed promo/referral farming rings and loyalty wallet freezes automatically correlate into compound `PROMO_ABUSE_TO_FIRST_PARTY_RING` risk assessments, protective wallet freezes, and reversible SOAR containment playbooks under per-account cooldowns and zero-recursion guards.

### Scope

1. **Unified Risk Orchestrator Extensions (`src/fraud_detection/risk_orchestrator.py`)**:
   - Add `RiskDomain.PROMO_ABUSE = "promo_abuse"` and `CrossSignalPattern.PROMO_ABUSE_TO_FIRST_PARTY_RING = "promo_abuse_to_first_party_ring"`.
   - Extend `CrossSignalAnalyzer` to detect `PROMO_ABUSE_TO_FIRST_PARTY_RING` when promo/loyalty abuse signals correlate with first-party or ATO signals.
2. **Cross-Engine Automation Bridge Extensions (`src/fraud_detection/automation_bridge.py`)**:
   - Add `BridgeRuleAction.CORRELATE_PROMO_ABUSE_RING = "correlate_promo_abuse_ring"`.
   - Extend `BridgePolicy` with `auto_forward_promo_abuse_signals` and `auto_freeze_promo_wallets` flags.
   - Extend `AutomationBridgeStore` summary with `promo_abuse_correlations_count`.
   - Wire `promo_abuse_engine` into `CrossEngineAutomationBridge`, subscribe to `PROMO_ABUSE_DETECTED` and `LOYALTY_WALLET_FROZEN` events, and implement `correlate_promo_abuse_incident(...)` with per-account cooldowns, zero-recursion guard, protective wallet freeze, orchestrator ingestion, and SOAR containment execution.
3. **REST API & Prometheus Metrics (`src/fraud_detection/api.py`)**:
   - Wire `promo_abuse_engine` into `CrossEngineAutomationBridge` in `create_app`.
   - Add `POST /v1/automation/correlate-promo-abuse`, extend `POST /v1/automation/policy` toggles, and record `fraud_automation_bridge_promo_abuse_correlations_total`.
4. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Add `automation-correlate-promo-abuse` command and surface `Promo Abuse Corr.` in `automation-summary`.
5. **Documentation**:
   - Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Orchestrator Domain & Pattern)**: `RiskDomain.PROMO_ABUSE` and `CrossSignalPattern.PROMO_ABUSE_TO_FIRST_PARTY_RING` are detected and scored in `tests/test_risk_orchestrator.py`.
2. **AC-2 (Automation Bridge Correlation & EventBus)**: `CrossEngineAutomationBridge` correlates `PROMO_ABUSE_DETECTED` / `LOYALTY_WALLET_FROZEN` events and explicit `correlate_promo_abuse_incident(...)` calls into protective wallet freezes, Orchestrator assessments, and SOAR containment playbooks with cooldown and recursion safety in `tests/test_automation_bridge.py`.
3. **AC-3 (REST API & Metrics)**: `POST /v1/automation/correlate-promo-abuse`, policy toggles, and `fraud_automation_bridge_promo_abuse_correlations_total` work end to end in `tests/test_api.py`.
4. **AC-4 (CLI Workflows)**: `automation-correlate-promo-abuse` and `automation-summary` work end to end in `tests/test_cli.py` and live `fraud-detect.exe` execution.
5. **AC-5 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_risk_orchestrator.py tests/test_automation_bridge.py -q --no-cov`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "promo_abuse" -q --no-cov`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/promo-abuse-bridge-correlation` Draft PR.

### Exclusions

- External marketing CRM / loyalty ledger revocation webhooks (out of scope for in-process zero-dependency bridge).

### Micro-Task Breakdown

- Task 1: Define Phase 62 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Add `RiskDomain.PROMO_ABUSE` and `CrossSignalPattern.PROMO_ABUSE_TO_FIRST_PARTY_RING` in `src/fraud_detection/risk_orchestrator.py` + unit tests in `tests/test_risk_orchestrator.py`.
- Task 3: Extend `BridgeRuleAction`, `BridgePolicy`, `AutomationBridgeStore`, and `CrossEngineAutomationBridge` in `src/fraud_detection/automation_bridge.py` for Promo Abuse ↔ Orchestrator ↔ SOAR correlation + unit tests in `tests/test_automation_bridge.py`.
- Task 4: Wire `promo_abuse_engine` into `CrossEngineAutomationBridge`, add `POST /v1/automation/correlate-promo-abuse`, policy flags, and Prometheus counter in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 5: Add `automation-correlate-promo-abuse` CLI command and `automation-summary` correlation output in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 6: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `5d8bcc9`..`191b5b3`: Added `RiskDomain.PROMO_ABUSE` and `CrossSignalPattern.PROMO_ABUSE_TO_FIRST_PARTY_RING` in `risk_orchestrator.py`, extended `CrossEngineAutomationBridge` (`BridgeRuleAction.CORRELATE_PROMO_ABUSE_RING`, `BridgePolicy` promo-abuse toggles, `correlate_promo_abuse_incident`, `PROMO_ABUSE_DETECTED` / `LOYALTY_WALLET_FROZEN` EventBus handlers, `promo_abuse_correlations_count`), wired `promo_abuse_engine` into `CrossEngineAutomationBridge` in `api.py` with `POST /v1/automation/correlate-promo-abuse` and `fraud_automation_bridge_promo_abuse_correlations_total`, added `automation-correlate-promo-abuse` CLI command and fixed cold-start `PromoAbuseDefenseEngine` wiring in `cli.py`, documented architecture and usage, and verified full local CI (`1302 passed`, `97.29%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `47233768686`).


## Phase 63 — Buy Now Pay Later (BNPL) & Installment Stacking / First-Payment Default Defense Engine (Done)

Status: Done.

### Objective

Deliver an in-process, zero-dependency **Buy Now Pay Later (BNPL) & Installment Stacking / First-Payment Default Defense Engine** (`src/fraud_detection/bnpl_fraud.py`) that detects cross-merchant loan stacking, synthetic-borrower first-payment default (FPD) rings, prior FPD history, debt-to-limit velocity spikes, and high-ticket resalable-goods bursts on new accounts, places reversible installment plan holds, escalates high-risk applications to `CaseManager`, streams lifecycle events to `EventBus`, and exposes full REST API (`/v1/bnpl/*`), Prometheus metrics, and CLI (`bnpl-*`) workflows.

### Scope

1. **Domain Models & Taxonomies (`src/fraud_detection/bnpl_fraud.py`)**:
   - `BnplPlanType`, `BnplSignalType`, `BnplRiskLevel`, `BnplDefenseAction`, `InstallmentHoldStatus`.
   - `BnplApplicationEvent`, `BnplRiskSignal`, `InstallmentPlanHold`, `BnplAssessment` with strict validation and JSON serialization/deserialization.
2. **Specialized BNPL & FPD Analyzers**:
   - `LoanStackingAnalyzer`: detects `CROSS_MERCHANT_LOAN_STACKING` and `DEBT_TO_LIMIT_VELOCITY_SPIKE`.
   - `FirstPaymentDefaultAnalyzer`: detects `SYNTHETIC_FPD_RING` and `PRIOR_FIRST_PAYMENT_DEFAULT`.
   - `ResalableGoodsAnalyzer`: detects `HIGH_TICKET_RESALABLE_BURST`.
3. **Store & Defense Engine (`BnplFraudStore`, `BnplFraudDefenseEngine`)**:
   - Thread-safe ledger with capacity eviction, active hold lookup and resolution (`resolve_hold`: `RELEASED` or `CONFIRMED_FPD_CANCELLED`), FPD marker registry, summary metrics (`protected_principal_amount`), and JSON persistence.
   - Calibrated Noisy-OR scoring (`0.0`–`1.0`), deterministic action routing (`APPROVE`, `REQUIRE_HIGHER_DOWN_PAYMENT`, `STEP_UP_INCOME_VERIFICATION`, `HOLD_INSTALLMENT_PLAN`, `DECLINE_AND_ESCALATE`), `CaseManager` escalation, and `EventBus` streaming (`BNPL_APPLICATION_EVALUATED`, `BNPL_ABUSE_DETECTED`, `BNPL_PLAN_HELD`, `BNPL_HOLD_RESOLVED`).
4. **REST API (`/v1/bnpl/*`) & Prometheus Metrics (`api.py`)**:
   - `POST /v1/bnpl/evaluate`, `GET /v1/bnpl/assessments`, `GET /v1/bnpl/assessments/{assessment_id}`, `GET /v1/bnpl/holds`, `POST /v1/bnpl/holds/{hold_id}/resolve`, `GET /v1/bnpl/metrics`.
   - Prometheus counters: `fraud_bnpl_evaluations_total`, `fraud_bnpl_signals_total`, `fraud_bnpl_holds_total`.
5. **CLI Workflows (`cli.py`)**:
   - `bnpl-evaluate`, `bnpl-hold-resolve`, `bnpl-summary` with table/JSON formatting and store persistence.
6. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: `BnplPlanType`, `BnplSignalType`, `BnplRiskLevel`, `BnplDefenseAction`, `InstallmentHoldStatus`, `BnplApplicationEvent`, `BnplRiskSignal`, `InstallmentPlanHold`, and `BnplAssessment` serialize/deserialize cleanly with unit tests.
2. **AC-2 (BNPL & FPD Analyzers)**: `LoanStackingAnalyzer`, `FirstPaymentDefaultAnalyzer`, and `ResalableGoodsAnalyzer` accurately detect all 5 BNPL/FPD signal types.
3. **AC-3 (Store, Installment Holds & Defense Engine)**: `BnplFraudStore` and `BnplFraudDefenseEngine` enforce capacity eviction, JSON persistence, calibrated scoring, automatic installment holds, hold resolution, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `BNPL_APPLICATION_EVALUATED`, `BNPL_ABUSE_DETECTED`, `BNPL_PLAN_HELD`, and `BNPL_HOLD_RESOLVED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/bnpl/*` endpoints and Prometheus metrics work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `bnpl-evaluate`, `bnpl-hold-resolve`, and `bnpl-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_bnpl_fraud.py -v`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "bnpl"`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/bnpl-installment-stacking-defense` Draft PR.

### Exclusions

- External credit-bureau soft-pull APIs and third-party open-banking cashflow aggregators (out of scope for in-process zero-dependency reference engine).

### Micro-Task Breakdown

- Task 1: Define Phase 63 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/bnpl_fraud.py` domain enums and data models + unit tests in `tests/test_bnpl_fraud.py`.
- Task 3: Implement `LoanStackingAnalyzer`, `FirstPaymentDefaultAnalyzer`, and `ResalableGoodsAnalyzer` + unit tests.
- Task 4: Implement `BnplFraudStore` and `BnplFraudDefenseEngine` (scoring, installment holds, resolution, `CaseManager` escalation) + unit tests.
- Task 5: Register `BNPL_APPLICATION_EVALUATED`, `BNPL_ABUSE_DETECTED`, `BNPL_PLAN_HELD`, and `BNPL_HOLD_RESOLVED` events in `src/fraud_detection/events.py` and wire `EventBus` into `BnplFraudDefenseEngine` + tests.
- Task 6: Wire `BnplFraudDefenseEngine` into `create_app`, add `/v1/bnpl/*` REST endpoints and Prometheus counters in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `bnpl-evaluate`, `bnpl-hold-resolve`, and `bnpl-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `9835bfb`..`313de0b`: Implemented `src/fraud_detection/bnpl_fraud.py` (`BnplPlanType`, `BnplSignalType`, `BnplRiskLevel`, `BnplDefenseAction`, `InstallmentHoldStatus`, `BnplApplicationEvent`, `BnplRiskSignal`, `InstallmentPlanHold`, `BnplAssessment`, `LoanStackingAnalyzer`, `FirstPaymentDefaultAnalyzer`, `ResalableGoodsAnalyzer`, `BnplFraudStore`, `BnplFraudDefenseEngine`), registered `BNPL_APPLICATION_EVALUATED` / `BNPL_ABUSE_DETECTED` / `BNPL_PLAN_HELD` / `BNPL_HOLD_RESOLVED` events in `events.py`, added `/v1/bnpl/*` REST endpoints and Prometheus counters in `api.py`, added `bnpl-evaluate`, `bnpl-hold-resolve`, and `bnpl-summary` CLI commands in `cli.py`, added unit/API/CLI tests (`tests/test_bnpl_fraud.py`, `tests/test_api.py`, `tests/test_cli.py`), documented architecture and usage in `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1310 passed`, `97.32%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `47459989131`).


## Phase 64 — BNPL Installment Stacking & FPD ↔ Synthetic Identity & SOAR Cross-Engine Automation Bridge Integration (Done)

Status: Done.

### Objective

Connect `BnplFraudDefenseEngine` (Phase 63) with `UnifiedRiskOrchestrator` (Phase 53), `SoarEngine` (Phase 54), and `CrossEngineAutomationBridge` (Phase 56) over `EventBus` so confirmed BNPL installment stacking and synthetic-borrower first-payment default (FPD) rings automatically correlate into compound `BNPL_STACKING_TO_SYNTHETIC_FPD_RING` risk assessments, protective installment plan holds, and reversible SOAR containment playbooks under per-account cooldowns and zero-recursion guards—while also stabilizing the flaky circuit breaker timing test observed on `main` CI.

### Scope

1. **CI Reliability Stabilization (`tests/test_api.py`)**:
   - Stabilize `test_circuit_breaker_api_routing_and_health` by widening the `recovery_timeout` window so busy CI runners do not prematurely transition the circuit breaker to `half_open` before asserting `circuit_breaker_open`.
2. **Unified Risk Orchestrator Extensions (`src/fraud_detection/risk_orchestrator.py`)**:
   - Add `RiskDomain.BNPL_FRAUD = "bnpl_fraud"` and `CrossSignalPattern.BNPL_STACKING_TO_SYNTHETIC_FPD_RING = "bnpl_stacking_to_synthetic_fpd_ring"`.
   - Extend `CrossSignalAnalyzer` to detect `BNPL_STACKING_TO_SYNTHETIC_FPD_RING` when BNPL fraud signals correlate with synthetic identity, first-party fraud, or ATO signals.
3. **Cross-Engine Automation Bridge Extensions (`src/fraud_detection/automation_bridge.py`)**:
   - Add `BridgeRuleAction.CORRELATE_BNPL_FPD_RING = "correlate_bnpl_fpd_ring"`.
   - Extend `BridgePolicy` with `auto_forward_bnpl_signals` and `auto_hold_bnpl_plans` flags.
   - Extend `AutomationBridgeStore` summary with `bnpl_correlations_count`.
   - Wire `bnpl_engine` into `CrossEngineAutomationBridge`, subscribe to `BNPL_ABUSE_DETECTED` and `BNPL_PLAN_HELD` events, and implement `correlate_bnpl_incident(...)` with per-account cooldowns, zero-recursion guard, protective installment plan hold, orchestrator ingestion, and SOAR containment execution.
4. **REST API & Prometheus Metrics (`src/fraud_detection/api.py`)**:
   - Wire `bnpl_engine` into `CrossEngineAutomationBridge` in `create_app`.
   - Add `POST /v1/automation/correlate-bnpl`, extend `POST /v1/automation/policy` toggles, and record `fraud_automation_bridge_bnpl_correlations_total`.
5. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Wire `BnplFraudDefenseEngine` on cold-start automation store load, add `automation-correlate-bnpl` command, and surface `BNPL Corr.` in `automation-summary`.
6. **Documentation**:
   - Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (CI Circuit Breaker Test Stabilization)**: `tests/test_api.py::test_circuit_breaker_api_routing_and_health` uses a non-flaky recovery timeout window and passes reliably.
2. **AC-2 (Orchestrator Domain & Pattern)**: `RiskDomain.BNPL_FRAUD` and `CrossSignalPattern.BNPL_STACKING_TO_SYNTHETIC_FPD_RING` are detected and scored in `tests/test_risk_orchestrator.py`.
3. **AC-3 (Automation Bridge Correlation & EventBus)**: `CrossEngineAutomationBridge` correlates `BNPL_ABUSE_DETECTED` / `BNPL_PLAN_HELD` events and explicit `correlate_bnpl_incident(...)` calls into protective installment plan holds, Orchestrator assessments, and SOAR containment playbooks with cooldown and recursion safety in `tests/test_automation_bridge.py`.
4. **AC-4 (REST API & Metrics)**: `POST /v1/automation/correlate-bnpl`, policy toggles, and `fraud_automation_bridge_bnpl_correlations_total` work end to end in `tests/test_api.py`.
5. **AC-5 (CLI Workflows)**: `automation-correlate-bnpl` and `automation-summary` work end to end in `tests/test_cli.py` and live `fraud-detect.exe` execution.
6. **AC-6 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_risk_orchestrator.py tests/test_automation_bridge.py -q --no-cov`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "bnpl or circuit_breaker" -q --no-cov`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/bnpl-bridge-correlation` Draft PR.

### Exclusions

- External credit-bureau tradeline dispute reporting and third-party BNPL lender consortium webhooks (out of scope for in-process zero-dependency bridge).

### Micro-Task Breakdown

- Task 1: Define Phase 64 roadmap, initialize `docs/PROGRESS.md`, and stabilize flaky `test_circuit_breaker_api_routing_and_health`.
- Task 2: Add `RiskDomain.BNPL_FRAUD` and `CrossSignalPattern.BNPL_STACKING_TO_SYNTHETIC_FPD_RING` in `src/fraud_detection/risk_orchestrator.py` + unit tests in `tests/test_risk_orchestrator.py`.
- Task 3: Extend `BridgeRuleAction`, `BridgePolicy`, `AutomationBridgeStore`, and `CrossEngineAutomationBridge` in `src/fraud_detection/automation_bridge.py` for BNPL ↔ Orchestrator ↔ SOAR correlation + unit tests in `tests/test_automation_bridge.py`.
- Task 4: Wire `bnpl_engine` into `CrossEngineAutomationBridge`, add `POST /v1/automation/correlate-bnpl`, policy flags, and Prometheus counter in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 5: Add `automation-correlate-bnpl` CLI command and `automation-summary` correlation output in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 6: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `9e84714`..`c80c529`: Stabilized flaky `test_circuit_breaker_api_routing_and_health` in `tests/test_api.py`, added `RiskDomain.BNPL_FRAUD` and `CrossSignalPattern.BNPL_STACKING_TO_SYNTHETIC_FPD_RING` in `risk_orchestrator.py`, extended `CrossEngineAutomationBridge` (`BridgeRuleAction.CORRELATE_BNPL_FPD_RING`, `BridgePolicy` BNPL toggles, `bnpl_correlations_count`, `bnpl_engine` wiring, `BNPL_ABUSE_DETECTED`/`BNPL_PLAN_HELD` EventBus subscriptions, `_handle_bnpl_event`, `correlate_bnpl_incident`), wired `bnpl_engine` into `CrossEngineAutomationBridge` in `api.py` with `POST /v1/automation/correlate-bnpl` and `fraud_automation_bridge_bnpl_correlations_total`, added `automation-correlate-bnpl` CLI command and `BNPL Corr.` summary counter in `cli.py`, added unit/API/CLI tests, documented architecture and usage in `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1314 passed`, `97.33%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `49537751730`).


## Phase 65 — Gift Card, Stored-Value & Prepaid Cash-Out Fraud Defense Engine (Done)

Status: Done.

### Objective

Ship an in-process, zero-dependency Gift Card, Stored-Value & Prepaid Cash-Out Fraud Defense Engine (`src/fraud_detection/gift_card_fraud.py`) that detects bulk e-gift laundering, reload-velocity stacking, balance-check enumeration/brute-forcing, mismatched purchaser/recipient draining, and rapid redeem-after-purchase cash-out—complete with reversible card freezes, `CaseManager` escalation, `EventBus` lifecycle streaming, `/v1/gift-cards/*` REST API + Prometheus metrics, CLI workflows, and full unit/integration test coverage.

### Scope

1. **Domain Models & Taxonomies (`src/fraud_detection/gift_card_fraud.py`)**:
   - `GiftCardType`, `GiftCardActionType`, `GiftCardSignalType`, `GiftCardRiskLevel`, `GiftCardDefenseAction`, `GiftCardFreezeStatus`.
   - `GiftCardEvent`, `GiftCardRiskSignal`, `GiftCardFreezeRecord`, `GiftCardAssessment` with strict validation and `to_dict()` / `from_dict()`.
2. **Stored-Value Fraud Analyzers (`src/fraud_detection/gift_card_fraud.py`)**:
   - `BulkPurchaseLaunderingAnalyzer`: detects bulk e-gift laundering and reload-velocity stacking across sliding windows.
   - `BalanceEnumerationAnalyzer`: detects balance-check enumeration / PIN brute-forcing bursts and prior confirmed-fraud markers.
   - `RapidCashOutAnalyzer`: detects rapid redeem-after-purchase cash-out and cross-email / digital-wallet draining on high-value cards.
3. **Store, Freezes & Defense Engine (`src/fraud_detection/gift_card_fraud.py`)**:
   - `GiftCardFraudStore`: thread-safe bounded store with JSON persistence, confirmed-fraud marker tracking, and operational summary metrics.
   - `GiftCardFraudDefenseEngine`: noisy-OR risk scoring, automated action routing, reversible card freeze creation/resolution, `CaseManager` escalation, and `EventBus` publishing.
4. **EventBus Integration (`src/fraud_detection/events.py`)**:
   - Register `GIFT_CARD_EVALUATED`, `GIFT_CARD_ABUSE_DETECTED`, `GIFT_CARD_FROZEN`, and `GIFT_CARD_FREEZE_RESOLVED`.
5. **REST API & Prometheus Metrics (`src/fraud_detection/api.py`)**:
   - `POST /v1/gift-cards/evaluate`, `GET /v1/gift-cards/assessments`, `GET /v1/gift-cards/freezes`, `POST /v1/gift-cards/freezes/{freeze_id}/resolve`, `GET /v1/gift-cards/summary`.
   - Counters: `fraud_gift_card_evaluations_total`, `fraud_gift_card_abuse_detected_total`, `fraud_gift_card_freezes_total`, `fraud_gift_card_freeze_resolutions_total`.
6. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - `gift-card-evaluate`, `gift-card-freeze-resolve`, `gift-card-summary` with table/JSON formatting and store persistence.
7. **Documentation**:
   - `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Models & Taxonomies)**: All enums and dataclasses serialize/deserialize cleanly with validation tests in `tests/test_gift_card_fraud.py`.
2. **AC-2 (Stored-Value Fraud Analyzers)**: `BulkPurchaseLaunderingAnalyzer`, `BalanceEnumerationAnalyzer`, and `RapidCashOutAnalyzer` accurately detect all 6 gift-card fraud signal types.
3. **AC-3 (Store, Freezes & Defense Engine)**: `GiftCardFraudStore` and `GiftCardFraudDefenseEngine` enforce bounded capacity eviction, JSON persistence, calibrated scoring, automatic card freezes, freeze resolution, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `GIFT_CARD_EVALUATED`, `GIFT_CARD_ABUSE_DETECTED`, `GIFT_CARD_FROZEN`, and `GIFT_CARD_FREEZE_RESOLVED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/gift-cards/*` endpoints and Prometheus counters work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `gift-card-evaluate`, `gift-card-freeze-resolve`, and `gift-card-summary` work end to end and are verified in `tests/test_cli.py` and real CLI execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_gift_card_fraud.py -q --no-cov`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "gift_card" -q --no-cov`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/gift-card-fraud-defense` Draft PR.

### Exclusions

- External gift-card processor network webhooks and live prepaid issuer ledger APIs (out of scope for in-process zero-dependency reference engine).
- Cross-engine `AutomationBridge` correlation wiring (deferred to follow-up Phase 66, mirroring Phases 58, 60, 62, and 64).

### Micro-Task Breakdown

- Task 1: Define Phase 65 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/gift_card_fraud.py` domain enums and data models + unit tests in `tests/test_gift_card_fraud.py`.
- Task 3: Register `GIFT_CARD_*` events in `src/fraud_detection/events.py` + tests.
- Task 4: Implement `BulkPurchaseLaunderingAnalyzer`, `BalanceEnumerationAnalyzer`, and `RapidCashOutAnalyzer` + unit tests.
- Task 5: Implement `GiftCardFraudStore` and `GiftCardFraudDefenseEngine` + unit tests.
- Task 6: Wire `GiftCardFraudDefenseEngine` into `create_app`, add `/v1/gift-cards/*` REST endpoints and Prometheus counters in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `gift-card-evaluate`, `gift-card-freeze-resolve`, and `gift-card-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `0377c80`..`2b2233e`: Implemented `src/fraud_detection/gift_card_fraud.py` (`GiftCardType`, `GiftCardActionType`, `GiftCardSignalType`, `GiftCardRiskLevel`, `GiftCardDefenseAction`, `GiftCardFreezeStatus`, `GiftCardEvent`, `GiftCardRiskSignal`, `GiftCardFreezeRecord`, `GiftCardAssessment`, `BulkPurchaseLaunderingAnalyzer`, `BalanceEnumerationAnalyzer`, `RapidCashOutAnalyzer`, `GiftCardFraudStore`, `GiftCardFraudDefenseEngine`), registered `GIFT_CARD_EVALUATED` / `GIFT_CARD_ABUSE_DETECTED` / `GIFT_CARD_FROZEN` / `GIFT_CARD_FREEZE_RESOLVED` in `events.py`, wired `/v1/gift-cards/*` REST endpoints and Prometheus counters in `api.py`, added `gift-card-evaluate` / `gift-card-freeze-resolve` / `gift-card-summary` CLI commands in `cli.py`, added unit/API/CLI tests (`tests/test_gift_card_fraud.py`, `tests/test_api.py`, `tests/test_cli.py`), updated `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1324 passed`, `97.33%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `52005994659`).


## Phase 66 — Gift Card & Stored-Value ↔ Mule / AML & SOAR Cross-Engine Automation Bridge Integration

### Status: Completed

### Objective & Demonstrable Outcome

Integrate the Phase 65 `GiftCardFraudDefenseEngine` into `UnifiedRiskOrchestrator` and `CrossEngineAutomationBridge` (mirroring Phases 58, 60, 62, and 64) so high-risk gift-card laundering, balance enumeration, and rapid cash-out events automatically correlate into `GIFT_CARD_TO_MULE_CASHOUT_RING` orchestrator assessments, reversible protective card freezes, and SOAR containment playbooks via `EventBus`, REST API, and CLI.

### Scope

1. **Unified Risk Orchestrator (`src/fraud_detection/risk_orchestrator.py`)**:
   - Add `RiskDomain.GIFT_CARD_FRAUD = "gift_card_fraud"` and default domain weight (`1.10`).
   - Add `CrossSignalPattern.GIFT_CARD_TO_MULE_CASHOUT_RING = "gift_card_to_mule_cashout_ring"` and `CrossSignalAnalyzer` detection rule.
2. **Cross-Engine Automation Bridge (`src/fraud_detection/automation_bridge.py`)**:
   - Add `BridgeRuleAction.CORRELATE_GIFT_CARD_CASHOUT_RING = "correlate_gift_card_cashout_ring"`.
   - Extend `BridgePolicy` with `auto_forward_gift_card_signals` and `auto_freeze_gift_cards` flags.
   - Extend `AutomationBridgeStore` summary with `gift_card_correlations_count`.
   - Wire `gift_card_engine` into `CrossEngineAutomationBridge`, subscribe to `GIFT_CARD_ABUSE_DETECTED` and `GIFT_CARD_FROZEN` events, and implement `_handle_gift_card_event` and `correlate_gift_card_incident(...)` with per-account cooldowns, zero-recursion guard, protective card freeze, orchestrator ingestion, and SOAR containment execution.
3. **REST API & Prometheus Metrics (`src/fraud_detection/api.py`)**:
   - Wire `gift_card_engine` into `CrossEngineAutomationBridge` in `create_app`.
   - Extend `AutomationPolicyRequest` with gift-card toggles, add `POST /v1/automation/correlate-gift-card`, and record `fraud_automation_bridge_gift_card_correlations_total`.
4. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Wire `GiftCardFraudDefenseEngine` into `_load_automation_state`, add `automation-correlate-gift-card` command, and surface `Gift Card Corr.` in `automation-summary`.
5. **Documentation**:
   - Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Orchestrator Domain & Pattern)**: `RiskDomain.GIFT_CARD_FRAUD` and `CrossSignalPattern.GIFT_CARD_TO_MULE_CASHOUT_RING` are detected and scored in `tests/test_risk_orchestrator.py`.
2. **AC-2 (Automation Bridge Correlation & EventBus)**: `CrossEngineAutomationBridge` correlates `GIFT_CARD_ABUSE_DETECTED` / `GIFT_CARD_FROZEN` events and explicit `correlate_gift_card_incident(...)` calls into protective card freezes, Orchestrator assessments, and SOAR containment playbooks with cooldown and recursion safety in `tests/test_automation_bridge.py`.
3. **AC-3 (REST API & Metrics)**: `POST /v1/automation/correlate-gift-card`, policy toggles, and `fraud_automation_bridge_gift_card_correlations_total` work end to end in `tests/test_api.py`.
4. **AC-4 (CLI Workflows)**: `automation-correlate-gift-card` and `automation-summary` work end to end in `tests/test_cli.py` and live `fraud-detect.exe` execution.
5. **AC-5 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_risk_orchestrator.py tests/test_automation_bridge.py -q --no-cov`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "gift_card or automation" -q --no-cov`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/gift-card-bridge-correlation` Draft PR.

### Exclusions

- External gift-card processor webhooks and live prepaid issuer revocation APIs (out of scope for in-process zero-dependency bridge).

### Micro-Task Breakdown

- Task 1: Define Phase 66 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Add `RiskDomain.GIFT_CARD_FRAUD` and `CrossSignalPattern.GIFT_CARD_TO_MULE_CASHOUT_RING` in `src/fraud_detection/risk_orchestrator.py` + unit tests in `tests/test_risk_orchestrator.py`.
- Task 3: Extend `BridgeRuleAction`, `BridgePolicy`, `AutomationBridgeStore`, and `CrossEngineAutomationBridge` in `src/fraud_detection/automation_bridge.py` for Gift Card ↔ Orchestrator ↔ SOAR correlation + unit tests in `tests/test_automation_bridge.py`.
- Task 4: Wire `gift_card_engine` into `CrossEngineAutomationBridge`, add `POST /v1/automation/correlate-gift-card`, policy flags, and Prometheus counter in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 5: Add `automation-correlate-gift-card` CLI command and `automation-summary` correlation output in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 6: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `f86a50b`..`9606252`: Defined Phase 66 roadmap and progress record, added `RiskDomain.GIFT_CARD_FRAUD` (weight `1.10`) and `CrossSignalPattern.GIFT_CARD_TO_MULE_CASHOUT_RING` in `risk_orchestrator.py`, extended `CrossEngineAutomationBridge` (`BridgeRuleAction.CORRELATE_GIFT_CARD_CASHOUT_RING`, `BridgePolicy` gift-card toggles, `gift_card_correlations_count`, `gift_card_engine` wiring, EventBus subscriptions totaling `14`, `_handle_gift_card_event`, and `correlate_gift_card_incident`), wired `POST /v1/automation/correlate-gift-card` and `fraud_automation_bridge_gift_card_correlations_total` in `api.py`, added `automation-correlate-gift-card` and `Gift Card Corr.` summary output in `cli.py`, added unit/API/CLI tests, updated `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1328 passed`, `97.34%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `53035158491`).


## Phase 67 — Refund, Return & Credit-Voucher Fraud Defense Engine

### Status: Completed

### Objective & Demonstrable Outcome

Build an in-process, zero-dependency `RefundFraudDefenseEngine` (`src/fraud_detection/refund_fraud.py`) that detects excessive/wardrobing returns, return-to-different-card payouts, phantom/ghost refund manipulation, merchant employee refund collusion, cross-account return cycling, and prior confirmed refund fraud markers. Place reversible refund holds, escalate high-risk cases to `CaseManager`, stream `REFUND_*` lifecycle events to `EventBus`, and expose full REST API (`/v1/refunds/*`), Prometheus metrics, and CLI (`refund-evaluate`, `refund-hold-resolve`, `refund-summary`) workflows.

### Scope

1. **Domain Models (`src/fraud_detection/refund_fraud.py`)**:
   - Enums: `RefundMethod`, `RefundActionType`, `RefundSignalType`, `RefundRiskLevel`, `RefundDefenseAction`, `RefundHoldStatus`.
   - Dataclasses: `RefundEvent`, `RefundRiskSignal`, `RefundHoldRecord`, `RefundAssessment`.
2. **EventBus Registration (`src/fraud_detection/events.py`)**:
   - Add `REFUND_EVALUATED`, `REFUND_ABUSE_DETECTED`, `REFUND_HELD`, and `REFUND_HOLD_RESOLVED`.
3. **Analyzers, Store & Engine (`src/fraud_detection/refund_fraud.py`)**:
   - `ExcessiveReturnAnalyzer` (wardrobing/return velocity & high refund-to-spend ratio).
   - `PayoutMismatchAnalyzer` (return-to-different-card & cross-account return cycling).
   - `CollusionAndGhostRefundAnalyzer` (no-receipt/ghost refunds & employee refund collusion).
   - `RefundFraudStore` (bounded capacity, JSON persistence) and `RefundFraudDefenseEngine` (calibrated scoring, automatic reversible holds, hold resolution, `CaseManager` escalation, `EventBus` emission).
4. **REST API & Metrics (`src/fraud_detection/api.py`)**:
   - Wire `RefundFraudDefenseEngine` into `create_app`, add `/v1/refunds/evaluate`, `/v1/refunds/holds`, `/v1/refunds/holds/{hold_id}/resolve`, `/v1/refunds/summary`, and Prometheus counters.
5. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Add `refund-evaluate`, `refund-hold-resolve`, and `refund-summary` commands.
6. **Documentation**:
   - Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Enums & Models)**: `RefundEvent`, `RefundRiskSignal`, `RefundHoldRecord`, and `RefundAssessment` validate inputs and round-trip via `to_dict()` / `from_dict()` in `tests/test_refund_fraud.py`.
2. **AC-2 (Refund Fraud Analyzers)**: `ExcessiveReturnAnalyzer`, `PayoutMismatchAnalyzer`, and `CollusionAndGhostRefundAnalyzer` accurately detect all 6 refund fraud signal types.
3. **AC-3 (Store, Holds & Defense Engine)**: `RefundFraudStore` and `RefundFraudDefenseEngine` enforce bounded capacity eviction, JSON persistence, calibrated scoring, automatic refund holds, hold resolution, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `REFUND_EVALUATED`, `REFUND_ABUSE_DETECTED`, `REFUND_HELD`, and `REFUND_HOLD_RESOLVED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/refunds/*` endpoints and Prometheus counters work end to end and are verified in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `refund-evaluate`, `refund-hold-resolve`, and `refund-summary` work end to end and are verified in `tests/test_cli.py` and live `fraud-detect.exe` execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_refund_fraud.py -q --no-cov`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "refund" -q --no-cov`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/refund-fraud-defense` Draft PR.

### Exclusions

- External payment-processor refund settlement APIs and ERP return-merchandise-authorization (RMA) webhooks (out of scope for in-process zero-dependency reference engine).
- Cross-engine `AutomationBridge` correlation wiring (deferred to follow-up Phase 68, mirroring Phases 58, 60, 62, 64, and 66).

### Micro-Task Breakdown

- Task 1: Define Phase 67 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/refund_fraud.py` domain enums and data models + unit tests in `tests/test_refund_fraud.py`.
- Task 3: Register `REFUND_*` events in `src/fraud_detection/events.py` + tests.
- Task 4: Implement `ExcessiveReturnAnalyzer`, `PayoutMismatchAnalyzer`, and `CollusionAndGhostRefundAnalyzer` + unit tests.
- Task 5: Implement `RefundFraudStore` and `RefundFraudDefenseEngine` + unit tests.
- Task 6: Wire `RefundFraudDefenseEngine` into `create_app`, add `/v1/refunds/*` REST endpoints and Prometheus counters in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 7: Add `refund-evaluate`, `refund-hold-resolve`, and `refund-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 8: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `108438f`..`cc32abc`: Defined Phase 67 roadmap and progress record, implemented `src/fraud_detection/refund_fraud.py` (`RefundMethod`, `RefundActionType`, `RefundSignalType`, `RefundRiskLevel`, `RefundDefenseAction`, `RefundHoldStatus`, `RefundEvent`, `RefundRiskSignal`, `RefundHoldRecord`, `RefundAssessment`, `ExcessiveReturnAnalyzer`, `PayoutMismatchAnalyzer`, `CollusionAndGhostRefundAnalyzer`, `RefundFraudStore`, `RefundFraudDefenseEngine`), registered `REFUND_EVALUATED` / `REFUND_ABUSE_DETECTED` / `REFUND_HELD` / `REFUND_HOLD_RESOLVED` in `events.py`, wired `/v1/refunds/*` REST endpoints and Prometheus counters in `api.py`, added `refund-evaluate` / `refund-hold-resolve` / `refund-summary` CLI commands in `cli.py`, added unit/API/CLI tests (`tests/test_refund_fraud.py`, `tests/test_api.py`, `tests/test_cli.py`), updated `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1337 passed`, `97.35%` total branch coverage, `refund_fraud.py` at `99%`, `pip_audit` 0 vulnerabilities, `mypy` 0 issues across 46 source files) and 100% green remote GitHub Actions CI (run `53042889245`, Draft PR #52).


## Phase 68 — Refund & Return ↔ First-Party / Merchant / ATO Cross-Engine Automation Bridge Integration

### Status: Completed

### Objective & Demonstrable Outcome

Integrate the Phase 67 `RefundFraudDefenseEngine` into `UnifiedRiskOrchestrator` and `CrossEngineAutomationBridge` (mirroring Phases 58, 60, 62, 64, and 66) so high-risk wardrobing, return-to-different-card, ghost refund, and employee collusion events automatically correlate into `REFUND_TO_FIRST_PARTY_ABUSE_RING` orchestrator assessments, reversible protective refund holds, and SOAR containment playbooks via `EventBus`, REST API, and CLI.

### Scope

1. **Unified Risk Orchestrator (`src/fraud_detection/risk_orchestrator.py`)**:
   - Add `RiskDomain.REFUND_FRAUD` (weight `1.10`) and `CrossSignalPattern.REFUND_TO_FIRST_PARTY_ABUSE_RING` (`refund_fraud >= thr` combined with elevated `first_party`, `merchant`, or `ato`).
2. **Cross-Engine Automation Bridge (`src/fraud_detection/automation_bridge.py`)**:
   - Add `BridgeRuleAction.CORRELATE_REFUND_ABUSE_RING`.
   - Extend `BridgePolicy` with `auto_forward_refund_signals` and `auto_hold_refunds`.
   - Track `refund_correlations_count` in `AutomationBridgeStore.summary()`.
   - Wire `refund_engine`, subscribe to `REFUND_ABUSE_DETECTED` and `REFUND_HELD` (total `16` EventBus subscriptions), and add `_handle_refund_event` / `correlate_refund_incident(...)`.
3. **REST API & Metrics (`src/fraud_detection/api.py`)**:
   - Wire `refund_engine` into `CrossEngineAutomationBridge` in `create_app`.
   - Extend `AutomationPolicyRequest` with refund toggles, add `POST /v1/automation/correlate-refund`, and record `fraud_automation_bridge_refund_correlations_total`.
4. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Wire `RefundFraudDefenseEngine` into `_load_automation_state`, add `automation-correlate-refund` command, and surface `Refund Corr.` in `automation-summary`.
5. **Documentation**:
   - Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Orchestrator Domain & Pattern)**: `RiskDomain.REFUND_FRAUD` and `CrossSignalPattern.REFUND_TO_FIRST_PARTY_ABUSE_RING` are detected and scored in `tests/test_risk_orchestrator.py`.
2. **AC-2 (Automation Bridge Correlation & EventBus)**: `CrossEngineAutomationBridge` correlates `REFUND_ABUSE_DETECTED` / `REFUND_HELD` events and explicit `correlate_refund_incident(...)` calls into protective refund holds, Orchestrator assessments, and SOAR containment playbooks with cooldown and recursion safety in `tests/test_automation_bridge.py`.
3. **AC-3 (REST API & Metrics)**: `POST /v1/automation/correlate-refund`, policy toggles, and `fraud_automation_bridge_refund_correlations_total` work end to end in `tests/test_api.py`.
4. **AC-4 (CLI Workflows)**: `automation-correlate-refund` and `automation-summary` work end to end in `tests/test_cli.py` and live `fraud-detect.exe` execution.
5. **AC-5 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks (`ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`) and remote CI workflow runs pass 100%.

### Micro-Task Breakdown

- Task 1: Define Phase 68 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Add `RiskDomain.REFUND_FRAUD` and `CrossSignalPattern.REFUND_TO_FIRST_PARTY_ABUSE_RING` in `src/fraud_detection/risk_orchestrator.py` + unit tests in `tests/test_risk_orchestrator.py`.
- Task 3: Extend `BridgeRuleAction`, `BridgePolicy`, `AutomationBridgeStore`, and `CrossEngineAutomationBridge` in `src/fraud_detection/automation_bridge.py` + unit tests in `tests/test_automation_bridge.py`.
- Task 4: Wire `refund_engine` into `CrossEngineAutomationBridge`, add `POST /v1/automation/correlate-refund`, policy flags, and Prometheus counter in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 5: Add `automation-correlate-refund` CLI command and `automation-summary` correlation output in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 6: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`) and verify Completion Gate with 100% Green CI.

### Micro-Commits
- `b7189ca`..`50fee4f`: Defined Phase 68 roadmap and progress record, added `RiskDomain.REFUND_FRAUD` (weight `1.10`) and `CrossSignalPattern.REFUND_TO_FIRST_PARTY_ABUSE_RING` in `risk_orchestrator.py`, extended `CrossEngineAutomationBridge` (`BridgeRuleAction.CORRELATE_REFUND_ABUSE_RING`, `BridgePolicy` refund toggles, `refund_correlations_count`, `refund_engine` wiring, EventBus subscriptions totaling `16`, `_handle_refund_event`, and `correlate_refund_incident`), wired `POST /v1/automation/correlate-refund` and `fraud_automation_bridge_refund_correlations_total` in `api.py`, added `automation-correlate-refund` and `Refund Corr.` summary output in `cli.py`, added unit/API/CLI tests, updated `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1341 passed`, `97.36%` total branch coverage, `build` + `twine check` passed) and 100% green remote GitHub Actions CI (run `53154876401`, Draft PR #53).


## Phase 69 — Subscription, Free-Trial & Recurring Billing Abuse Defense Engine

### Status: Completed

### Objective & Demonstrable Outcome

Build an in-process, zero-dependency `SubscriptionAbuseDefenseEngine` (`src/fraud_detection/subscription_abuse.py`) that detects multi-account free-trial farming, virtual/prepaid card-cycling evasion, rapid cancel-and-re-signup churn, failed re-bill velocity spikes, shared-identity trial rings, and prior confirmed subscription abuse markers. Place reversible subscription freezes, escalate high-risk cases to `CaseManager`, stream `SUBSCRIPTION_*` lifecycle events to `EventBus`, and expose full REST API (`/v1/subscriptions/*`), Prometheus metrics, and CLI (`subscription-evaluate`, `subscription-freeze-resolve`, `subscription-summary`) workflows.

### Scope

1. **Domain Models (`src/fraud_detection/subscription_abuse.py`)**:
   - Enums: `PlanTier`, `SubscriptionActionType`, `SubscriptionSignalType`, `SubscriptionRiskLevel`, `SubscriptionDefenseAction`, `SubscriptionFreezeStatus`.
   - Dataclasses: `SubscriptionEvent`, `SubscriptionRiskSignal`, `SubscriptionFreezeRecord`, `SubscriptionAssessment`.
2. **EventBus Registration (`src/fraud_detection/events.py`)**:
   - Add `SUBSCRIPTION_EVALUATED`, `SUBSCRIPTION_ABUSE_DETECTED`, `SUBSCRIPTION_FROZEN`, and `SUBSCRIPTION_FREEZE_RESOLVED`.
3. **Analyzers, Store & Engine (`src/fraud_detection/subscription_abuse.py`)**:
   - `TrialFarmingAnalyzer` (shared device/IP/email-alias free-trial farming & virtual/prepaid trial abuse).
   - `CardCyclingAnalyzer` (card-fingerprint cycling across accounts & failed re-bill velocity).
   - `ChurnAndPriorAbuseAnalyzer` (rapid cancel-and-resubscribe churning & prior confirmed fraud markers).
   - `SubscriptionAbuseStore` (bounded capacity, JSON persistence, `list_assessments`, `list_freezes`, `summary`) and `SubscriptionAbuseDefenseEngine` (calibrated scoring, automatic reversible freezes, freeze resolution, `CaseManager` escalation, `EventBus` emission).
4. **REST API & Metrics (`src/fraud_detection/api.py`)**:
   - Wire `SubscriptionAbuseDefenseEngine` into `create_app`, add `/v1/subscriptions/evaluate`, `/v1/subscriptions/assessments`, `/v1/subscriptions/freezes`, `/v1/subscriptions/freezes/{freeze_id}/resolve`, `/v1/subscriptions/metrics`, and Prometheus counters.
5. **CLI Workflows (`src/fraud_detection/cli.py`)**:
   - Add `subscription-evaluate`, `subscription-freeze-resolve`, and `subscription-summary` commands.
6. **Documentation**:
   - Update `ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, and `docs/PROGRESS.md`.

### Acceptance Criteria

1. **AC-1 (Domain Enums & Models)**: `SubscriptionEvent`, `SubscriptionRiskSignal`, `SubscriptionFreezeRecord`, and `SubscriptionAssessment` validate inputs and round-trip via `to_dict()` / `from_dict()` in `tests/test_subscription_abuse.py`.
2. **AC-2 (Subscription Abuse Analyzers)**: `TrialFarmingAnalyzer`, `CardCyclingAnalyzer`, and `ChurnAndPriorAbuseAnalyzer` accurately detect all 6 signal types.
3. **AC-3 (Store, Freezes & Defense Engine)**: `SubscriptionAbuseStore` and `SubscriptionAbuseDefenseEngine` enforce bounded eviction, JSON persistence, `list_assessments`/`list_freezes`, calibrated scoring, automatic freezes, freeze resolution, and `CaseManager` escalation.
4. **AC-4 (EventBus Streaming)**: Lifecycle transitions emit `SUBSCRIPTION_EVALUATED`, `SUBSCRIPTION_ABUSE_DETECTED`, `SUBSCRIPTION_FROZEN`, and `SUBSCRIPTION_FREEZE_RESOLVED` registered in `events.py`.
5. **AC-5 (REST API & Metrics)**: `/v1/subscriptions/*` endpoints and Prometheus counters work end to end in `tests/test_api.py`.
6. **AC-6 (CLI Workflows)**: `subscription-evaluate`, `subscription-freeze-resolve`, and `subscription-summary` work end to end in `tests/test_cli.py` and live `fraud-detect.exe` execution.
7. **AC-7 (All CI-Parity Checks & Remote CI Green)**: All local CI-parity checks and remote GitHub Actions CI runs pass 100%.

### Validation & CI Plan

- Focused unit tests: `python -m pytest tests/test_subscription_abuse.py -q --no-cov`
- API & CLI integration tests: `python -m pytest tests/test_api.py tests/test_cli.py -k "subscription" -q --no-cov`
- Full local CI parity: `ruff format --check src tests`, `ruff check src tests`, `mypy src`, `pip_audit --skip-editable`, `pytest --cov=fraud_detection --cov-report=term-missing`, `python -m build`, `twine check dist/*`
- Remote CI: GitHub Actions `CI` workflow on `phase/subscription-abuse-defense` Draft PR.

### Exclusions

- External billing gateway webhooks (Stripe/Recurly/Chargebee) and dunning retry schedulers (out of scope for in-process zero-dependency reference engine).
- Cross-engine `AutomationBridge` correlation wiring (deferred to follow-up Phase 70, mirroring Phases 58, 60, 62, 64, 66, and 68).

### Micro-Task Breakdown

- Task 1: Define Phase 69 roadmap & initialize `docs/PROGRESS.md`.
- Task 2: Create `src/fraud_detection/subscription_abuse.py` domain enums and data models + unit tests in `tests/test_subscription_abuse.py`.
- Task 3: Register `SUBSCRIPTION_*` events in `src/fraud_detection/events.py`.
- Task 4: Implement `TrialFarmingAnalyzer`, `CardCyclingAnalyzer`, `ChurnAndPriorAbuseAnalyzer`, `SubscriptionAbuseStore`, and `SubscriptionAbuseDefenseEngine` + unit tests.
- Task 5: Wire `SubscriptionAbuseDefenseEngine` into `create_app`, add `/v1/subscriptions/*` REST endpoints and Prometheus counters in `src/fraud_detection/api.py` + tests in `tests/test_api.py`.
- Task 6: Add `subscription-evaluate`, `subscription-freeze-resolve`, and `subscription-summary` CLI commands in `src/fraud_detection/cli.py` + tests in `tests/test_cli.py`.
- Task 7: Update documentation (`ARCHITECTURE.md`, `README.md`, `ROADMAP.md`, `docs/PROGRESS.md`), verify full local CI, push Draft PR #54, and confirm 100% Green remote CI.

### Micro-Commits
- `fa46fd8`..`8c80ef7`: Defined Phase 69 roadmap and progress record, implemented `src/fraud_detection/subscription_abuse.py` (`PlanTier`, `SubscriptionActionType`, `SubscriptionSignalType`, `SubscriptionRiskLevel`, `SubscriptionDefenseAction`, `SubscriptionFreezeStatus`, `SubscriptionEvent`, `SubscriptionRiskSignal`, `SubscriptionFreezeRecord`, `SubscriptionAssessment`, `TrialFarmingAnalyzer`, `CardCyclingAnalyzer`, `ChurnAndPriorAbuseAnalyzer`, `SubscriptionAbuseStore`, `SubscriptionAbuseDefenseEngine`), registered `SUBSCRIPTION_EVALUATED` / `SUBSCRIPTION_ABUSE_DETECTED` / `SUBSCRIPTION_FROZEN` / `SUBSCRIPTION_FREEZE_RESOLVED` in `events.py`, wired `/v1/subscriptions/*` REST endpoints and Prometheus counters in `api.py`, added `subscription-evaluate` / `subscription-freeze-resolve` / `subscription-summary` CLI commands in `cli.py`, added unit/API/CLI tests (`tests/test_subscription_abuse.py`, `tests/test_api.py`, `tests/test_cli.py`), updated `ARCHITECTURE.md` and `README.md`, and verified full local CI (`1351 passed`, `97.36%` total branch coverage, `subscription_abuse.py` at `98%`, `mypy` 0 issues across 47 source files, `build` + `twine check` passed).


## Contributing to the roadmap

Open an issue or a pull request that references the relevant phase item.
Proposing a new item is welcome; keep it scoped to this project's stated
mission rather than general production-readiness concerns already assigned
to the deploying operator in SECURITY.md.


