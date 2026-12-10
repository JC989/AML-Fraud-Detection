# AML Fraud Detection

Current work includes a verified AML transaction-graph preprocessing
pipeline, a FastAPI scoring backend, and a plain HTML, CSS, and JavaScript
transaction-review frontend. Trained packages are available for GraphSAGE,
GAT, XGBoost GBT, and TemporalGINE, with five seeds for each family.

## Setup

For Bash:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Powershell:
```powershell
python3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```


The pipeline uses the Kaggle IBM AML dataset and downloads
`HI-Small_Trans.csv` through KaggleHub when it is not already in `data/`.

## Get the data

Trained packages are compared on one shared `edges.parquet` (SHA-256
`e87266dda9437aeede4d931a8af8348dd3110f243b32772027775a7076920483`). Download
it, the other pipeline outputs, and the saved model scores from the `data-v1`
release instead of rebuilding them:

```bash
gh release download data-v1 -D data/parquet -p '*.parquet' -p '*.pt'
gh release download data-v1 -p scores.zip && unzip scores.zip && rm scores.zip
shasum -a 256 data/parquet/edges.parquet
```

`scores.zip` extracts `scores_val.parquet` and `scores_test.parquet` into each
GBT, GraphSAGE, and GAT package folder. Rebuilding with the pipeline below
assigns different `edge_id` values to transactions that share a timestamp,
sender, and receiver, so saved scores no longer join to the rebuilt file.

## Run the pipeline

```bash
python -m ml.pipeline.01_ingest_clean
python -m ml.pipeline.02_build_graph
python -m ml.pipeline.03_to_pyg
```

Outputs are written to `data/parquet/`:

- `clean_tx.parquet` — cleaned transactions and engineered time features
- `nodes.parquet` — bank/account nodes with train-only behavioral features
- `edges.parquet` — chronological directed edges, labels, and split assignments
- `split_stats.json` — class-balance and split metrics
- `graph_data.pt` — PyTorch Geometric graph data

## Verify

```bash
python -m ml.verify_pipeline
```

The verifier checks cleaning rules, duplicate preservation, node and edge
integrity, leakage prevention, class imbalance, split statistics, and the PyG
tensor contract.

## Run the backend

From this directory, install the requirements and start the API:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.server:app --reload
```

The API loads packages from `artifacts/static/`, `artifacts/gbt/`, and
`artifacts/temporal/`. The default scorer is `graphsage-seed-0`; set
`AML_DEFAULT_MODEL` and `AML_DEFAULT_SEED` to change it. `GET /models` lists all
ready packages and reports any device-specific scoring limitations.
`GET /models/{model_id}/artifacts` returns the package metadata,
and `GET /model-results` returns the saved across-seed evaluation summaries.
`GET /score` scores one model's test transactions for a day; the `model`
parameter accepts a family (`gbt`, `graphsage`, `gat`, or `temporal-gine`) or a
full package ID such as `gbt-seed-0`. `GET /score/compare` scores the same
test-split transaction IDs for multiple packages and aligns their outputs by
`edge_id`. Scores are persisted in `artifacts/scoring/scores.sqlite3`.

Set `STATIC_GNN_ROOT` and `TEMPORAL_GINE_ROOT` to the model source folders.
Package roots can be overridden with `STATIC_GNN_PACKAGES_DIR`,
`GBT_MODEL_PACKAGES_DIR`, and `TEMPORAL_GINE_PACKAGES_DIR`; the older
`MODEL_PACKAGES_DIR` setting remains an alias for the static package root. Set
`AML_PARQUET_DIR` (or `AML_EDGES_PATH`, `AML_NODES_PATH`, `AML_CLEAN_TX_PATH`,
and `AML_GRAPH_DATA_PATH`) to override data locations. `AML_MODEL_DEVICE`
accepts `cpu`, `cuda`, or a CUDA device name. TemporalGINE uses the trained
checkpoint with the same causal history and graph features as the static
models. GAT inference on large histories requires CUDA. `AML_CORS_ORIGINS`
lists the browser origins allowed to call the API, comma-separated (default
`http://localhost:5500,http://127.0.0.1:5500`). On macOS, set
`OMP_NUM_THREADS=1` when serving GBT and a GNN in the same process; PyTorch and
XGBoost load separate OpenMP runtimes, which otherwise crash.


## Frontend

Start the static review frontend from the repository root:

```bash
python -m http.server 5500 --directory frontend
```

Then visit `http://localhost:5500`. Set the API endpoint in the sidebar
(defaults to `http://localhost:8000`); the endpoint is saved in browser storage.
Alternatively, open the page with `?api=http%3A%2F%2Flocalhost%3A8000`.
Because the frontend and API are separate origins, the API allows
cross-origin requests from the origins listed in `AML_CORS_ORIGINS`. The UI does not read
model artifacts directly or fabricate sample alerts. It includes the ranked
alert queue and its filters, score distribution and sent-vs-received charts,
transaction context, causal party-activity charts, a directed counterparty
network, case-action form, and an unscored-transaction list.

The frontend expects these backend routes:

- `GET /alerts` — flagged rows ordered by descending score; accepts optional `day`,
  `score_min`, `score_max`, `amount_min`, `amount_max`, `payment_format`,
  `currency`, and `bank` query parameters. Currency and bank filters should
  match either transaction party. Return `{"day": ..., "items": [...]}`. Each
  item should include `edge_id`, `score`, amount/currency fields,
  `payment_format`, `sender`, and `receiver`.
- `GET /transactions/{edge_id}?day=...` — return transaction details plus
  `amount_paid`, `amount_received`, `payment_currency`, `receiving_currency`,
  `payment_format`, `sender`, `receiver`, `signals` (for example,
  cross-currency or cross-bank), and sender/receiver node IDs. Signals describe
  attributes, not model explanations.
- `GET /accounts/{node_id}/activity?before_day=...` — return `daily_activity`
  with `day`, `sent_amount`, and `received_amount` fields per day,
  `counterparties`, `burst_days`, `pass_through_count`, and
  `pass_through_events`; the backend must use only transactions from days
  before the scored day.
- `GET /transactions/{edge_id}/network?day=...` — return directed `edges`
  with `sender_node_id`, `receiver_node_id`, `edge_id`, `score`, and `flagged`
  fields so the UI can draw counterparties and highlight flagged links.
- `POST /transactions/{edge_id}/case-actions` — accept `decision`, `reviewer`,
  and `notes`; persist the reviewer and decision timestamp server-side.
- `GET /unscored?day=...` — return transactions rejected for unseen currency
  or payment format.
- `GET /score?day=...&model=graphsage&seed=0` — return paginated ranking scores
  for test-split transactions on the requested day.
- `GET /score/compare?day=...&models=gbt-seed-0&models=graphsage-seed-0` —
  return paginated scores aligned by test transaction ID.
- `GET /model-results` — return saved across-seed metric summaries for each
  model family; TemporalGINE test metrics are `null` until evaluated.
- `GET /models/{model_id}/artifacts` — return the selected package's metadata,
  feature transforms, category maps, and evaluation metrics (not the checkpoint).

Scores must be presented as a ranking aid, not as probabilities or verdicts.
The queue and network use scoring results joined by `edge_id`; transaction
history must not include the scored day or later activity.
