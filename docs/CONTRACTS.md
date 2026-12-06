# Model Evaluation Protocol

This document defines the data handling, temporal rules, evaluation methodology, and output requirements that every model in this project follows. Following one shared protocol makes the results of different models directly comparable.

## 1. Scope

The protocol covers the data pipeline, the temporal rule, model inputs and outputs, evaluation, run outputs, and the model package format consumed by the scoring engine.

Model-specific details including architecture, layer sizes, and hyperparameter sare all documented in `docs/models/`.

## 2. Data

**Source:** the IBM AML transaction dataset (synthetic). The HI-Small subset is used to train the initial models.

**Pipeline outputs per dataset** (stored under `artifacts/<dataset>/`):
- `canonical/transactions.parquet`: cleaned transactions with timestamp, day index, and time features. This is the single source of truth for every model.
- `canonical/splits.parquet`: split assignment and day index for each transaction.
- `canonical/feature_scalers.json`: scaler parameters, fit on training data only.
- `canonical/categorical_maps.json`: category-to-ID maps, saved so other datasets can reuse them.
- `gnn_static/`: per-day windows for GraphSAGE and GAT. Each scored day has its message edges (from earlier days only) and its target edges. Every edge carries `edge_day`.
- `temporal/`: TemporalGINE input as an ordered event sequence with timestamps. Events are ordered by timestamp, then by edge ID as a deterministic tie-break.
- `gbt/`: Gradient Boosted Trees (GBT) train, validation, and test tables. Each row's historical features are computed from earlier days only.
- `manifest.json`: dataset name, causal rule version (currently `causal-day-v1`), day definition, time origin (timestamp of the first transaction), split ratios, and code commit.

Threshold files are not pipeline outputs. Each trained model package stores its own threshold, see section 7.

**Transaction IDs:** `edge_id` is the transaction's rank when transactions are sorted by timestamp and then by every remaining transaction column, so the same input always produces the same IDs. Many transactions share a timestamp, sender, and receiver; without the remaining columns their order, and therefore their IDs, can differ between pipeline runs. Scores from different models are joined on `edge_id` only when both models were built from the same `edges.parquet`, identified by its SHA-256 checksum. This applies to model comparisons, combined models, and the scoring engine.

**Splits:** transactions are sorted by timestamp and assigned by rank: first **60%** train, next **20%** validation, last **20%** test. Split ratios are defined in `ml/config.py`.

**Node features:** the list in `ml/config.py` (`NODE_FEATURE_COLS`). Node features are computed from **training edges only**. Heavy-tailed counts are log-transformed (`NODE_LOG1P_COLS`).

**Edge features:** `EDGE_CONTINUOUS_COLS` plus the categorical columns `EDGE_CATEGORICAL_COLS`. The raw timestamp is excluded from model inputs because test-period values fall outside the training range.

**Labels:** `is_laundering` (1 = suspicious, 0 = normal). Labels are never model inputs.

## 3. Model input and output

**Inputs by model family:**

| Model family | Models | Input for a scored day `d` |
|---|---|---|
| Static GNN | GraphSAGE, GAT | Node feature matrix, message edges from days before `d` with their edge attributes, and day `d`'s transactions as target edges |
| Temporal GNN | TemporalGINE | Node feature matrix, the ordered event sequence for days before `d`, the state carried over from the previous day, and day `d`'s transactions as target events |
| Baseline | GBT | One row per day `d` transaction: its edge features plus historical features computed from days before `d` |

**Output:** one logit per transaction. The GBT baseline outputs log-odds, so its output has the same form. The engine converts logits to probabilities with a sigmoid before applying the threshold.

**Scoring rule:** logits are computed only for the transactions being scored, not for the whole graph.

## 4. Temporal rule

This is the most important rule: every model must follow the same message-passing rule, so the comparison is fair.

| Phase | Edges used for message passing | Edges scored | Labels visible to model |
|---|---|---|---|
| Train | train edges (full train graph) | train | train |
| Validate | train edges + validation edges from earlier days, for each scored day | validation | none |
| Test | train + validation edges + test edges from earlier days, for each scored day | test | none |

**Day definition:** `day = floor(Timestamp / 86400)`, where `Timestamp` is seconds from the time origin recorded in `manifest.json` (the first transaction in the training dataset), as stored in `canonical/transactions.parquet`.

Rules:
- **Causal scoring:** a transaction on day `d` is scored using only edges from days before `d`. Edges on the same day are not used for message passing. This is the causal rule for validation and test, and it applies to every model.
- **Training:** training uses the full train graph, not day windows. Training edges can therefore see later training edges. This is a known limitation, and every report must state it.
- Training never uses validation or test edges for message passing.
- Test-phase scoring uses no test labels, and no test edge from the scored day or any later day.
- Node features always come from training edges only.
- **TemporalGINE:** processes events in the stored order, but its state is updated only at day boundaries. It therefore sees the same information as the GNNs for each scored day.
- **GBT baseline:** each row's historical features use only edges from earlier days, under the same causal rule as the GNNs.
- Node IDs and categorical vocabularies are built over the full dataset. This is a transductive setup and must be stated in every report.
- Results produced before this rule (test scoring over all edges) are superseded and must not be compared with results under this rule.
- The pipeline verifier checks that every message edge used for a scored day comes from an earlier day.

## 5. Evaluation

**Primary metric:** PR-AUC on validation, computed as average precision with `sklearn.metrics.average_precision_score`, used for early stopping and checkpoint selection. Accuracy and ROC-AUC are reported for context only. Trapezoidal integration of the precision-recall curve is not used.

**Alert budget:** 10 alerts per 10,000 transactions. This is a rate applied to the test period. For example, on HI-Small, it is about 290 alerts per day.

**Operational metric (headline):** precision and recall at the alert budget, reported on test.

**Threshold (headline operating point):** the threshold is set on validation so that the share of flagged transactions equals the alert budget. This threshold is written to `threshold.json`, applied unchanged to test, and never tuned on test. The F1-optimal threshold (the validation cutoff that maximizes F1) is reported for context only.

**Test evaluation:** run once per trained model (one per seed, see section 6), after the final configuration is fixed. Results from repeated test runs of the same checkpoint are not reported.

**Required reports for every model:**
- PR-AUC (validation and test)
- Precision and recall at the alert budget (test)
- Best possible recall at the alert budget (test): the recall a perfect ranking would reach with the same number of alerts. It shows the ceiling imposed by the test set's suspicious rate.
- Daily alert counts on test: the number of alerts per day under the threshold, so workload swings are visible.
- Suspicious rate per split (train, validation, test), so readers can interpret precision and recall.
- Score-distribution shift from validation to test, so drift is measured rather than assumed.
- Threshold value and how it was chosen, plus the F1-optimal threshold and its F1 as context.
- Baseline comparison (gradient-boosted tree model, same splits and rules)
- Scheme detection at the alert budget (test), reported as a secondary metric. A scheme is one laundering attempt in the dataset's patterns file (for HI-Small, `HI-Small_Patterns.txt`), matched to transactions by time, sender, receiver, amounts, and payment format. A scheme counts as detected when at least one of its test transactions is flagged, since an investigation opens on the whole scheme. Reports give the share of test schemes detected, overall and by pattern type, and state the share of laundering transactions that belong to a recorded scheme. `ml/eval/compare_models.py` computes this report.

**Class imbalance:** loss weights come from training labels only.

## 6. Training runs

Every training run writes one output folder, named by dataset and run ID. It contains:

- `config.yaml`: a copy of the exact settings used.
- `run.json`: git commit hash, random seed, library versions, dataset name, row counts, start and end times, and the SHA-256 checksum of the `edges.parquet` the run's inputs were built from.
- `checkpoint.pt`: the best model by validation PR-AUC.
- `metrics.json`: the required reports from section 5.
- `threshold.json`: the threshold and how it was chosen.
- `train.log`: the training log.

### Seeds

**Seed list:** `[0, 1, 2, 3, 4]`. Every model is trained once per seed in this list: GraphSAGE, GAT, and TemporalGINE. That is 15 training runs in total (3 models × 5 seeds).

**Seed scope:** the seed controls model initialization, neighbor sampling, data order, and dropout. Each run sets the seed for Python `random`, NumPy, and PyTorch (CPU and CUDA). Each run enables deterministic algorithms where the library supports them, and records in `run.json` any operation that could not be made deterministic.

**Reporting:** each model's result is the mean and standard deviation across the five seeds, for PR-AUC (validation and test) and for precision and recall at the alert budget. `metrics.json` also stores the per-seed values.

**Comparison:** models are compared seed by seed, using the same seed for each model. A claim that one model beats another must be supported by the mean and standard deviation across seeds, not by a single run.

**Test rule:** each seed's trained checkpoint is evaluated on test once, after the configuration is fixed. Repeated test evaluation of the same checkpoint is not reported.

**Changing the list:** the seed list is part of this protocol. Changing it requires agreement from the maintainer of every model.

**Dataset paths:** runs take the dataset and output locations as arguments. No path is hardcoded in model code.

## 7. Model package

The engine loads a model from a package folder that contains:

- `checkpoint.pt`
- `threshold.json`
- `config.yaml` (including the feature settings needed to reproduce scoring)
- `feature_scalers.json` and `categorical_maps.json`: copies of the files the model was trained with.
- `manifest.json`: a copy of the training data's manifest, including the causal rule version and time origin.
- `version.json`: a model version string, the source run ID, the training dataset name, and the model family (`static_gnn`, `temporal_gnn`, or `gbt`).

The engine never retrains. It only loads a package and scores transactions. A package that is missing any file is rejected at startup.

## 8. Scoring engine and API

The scoring engine applies the same day cycle as evaluation (section 4), so a model scores transactions the same way in testing and in serving.

### 8.1 Scoring cycle

For every model:
1. **Before day `d`:** the history store holds every transaction from days before `d`.
2. **During day `d`:** the engine builds the model's input from that history, scores day `d`'s transactions, and flags every transaction whose probability is at or above the package threshold.
3. **After day `d`:** day `d`'s transactions are appended to the history store.

### 8.2 Model adapters

Each model family has one adapter that turns the history store into model input. Every adapter returns one logit per scored transaction.

- **Static GNN (GraphSAGE, GAT):** builds the message graph from edges with day < `d`, uses the fixed training-period node features, and scores day `d`'s transactions as target edges.
- **Temporal GNN (TemporalGINE):** keeps its state between days. At the start of day `d`, it updates its state with day `d − 1`'s events, then scores day `d`'s transactions against that state. The state is never updated during a day.
- **Baseline (GBT):** computes each transaction's historical features from the history store and outputs log-odds.

### 8.3 Input handling

- The engine applies the scalers and categorical maps from the package. It never recomputes them.
- The day of each transaction is computed from the package's time origin, using the day definition in section 4.
- **Unseen accounts:** an account with no training-period activity gets cold-start node features (zeros), as in the pipeline.
- **Unseen categories:** a transaction whose currency or payment format is not in `categorical_maps.json` is rejected and reported in the response. The categorical encoding is fixed at training time, so unseen values cannot be scored safely.
- **Labels:** a request containing a label field is rejected.
