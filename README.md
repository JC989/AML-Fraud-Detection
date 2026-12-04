# AML Fraud Detection

Current work includes a verified AML transaction-graph preprocessing
pipeline, a FastAPI static-GNN scoring backend, and a Streamlit review
dashboard. Ten trained GraphSAGE/GAT packages are available; TemporalGINE
serving remains unavailable until its trained package and event export exist.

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

The API loads complete GraphSAGE and GAT packages from `artifacts/static/`.
The default scorer is `graphsage-seed-0`; set `STATIC_GNN_MODEL` and
`STATIC_GNN_SEED` to choose another package. `GET /models` lists package
readiness and `GET /models/{model_id}/artifacts` returns its JSON/YAML metadata.
`GET /score` scores a selected test day, uses only earlier days for message
passing, and persists scores in `artifacts/scoring/scores.sqlite3`. The first
score request loads `graph_data.pt` and can take longer than subsequent cached
requests.

Set `STATIC_GNN_ROOT` to the static model source folder,
`MODEL_PACKAGES_DIR` to the package directory, `TEMPORAL_GINE_ROOT` to the
TemporalGINE source/data folder, and `AML_PARQUET_DIR` (or the individual
`AML_EDGES_PATH`, `AML_NODES_PATH`, `AML_CLEAN_TX_PATH`, and
`AML_GRAPH_DATA_PATH`) to override data locations. `AML_MODEL_DEVICE` accepts
`cpu`, `cuda`, or a CUDA device name. TemporalGINE is reported as unavailable
until its trained package, event export, and serving adapter are present.


## Frontend shell

Install dependencies from `requirements.txt`, then start the dashboard:

```powershell
streamlit run frontend\streamlit_app.py
```

Set `AML_API_URL` to the FastAPI base URL when it is not
`http://localhost:8000`. The UI stays empty until the backend is available; it
does not read model artifacts directly or fabricate sample alerts.

The frontend expects these backend routes:

- `GET /alerts` — flagged rows ordered by descending score; accepts optional `day`,
  `score_min`, `score_max`, `amount_min`, `amount_max`, `payment_format`,
  `currency`, and `bank` query parameters. Currency and bank filters should
  match either transaction party. Return `{"day": ..., "items": [...]}`. Each
  item should include `edge_id`, `score`, amount/currency fields,
  `payment_format`, `sender`, and `receiver`.
- `GET /transactions/{edge_id}?day=...` — return transaction details plus
  `signals` (for example, cross-currency or cross-bank) and sender/receiver
  node IDs. Signals describe attributes, not model explanations.
- `GET /accounts/{node_id}/activity?before_day=...` — return `daily_activity`
  with `day`, `sent_amount`, and `received_amount` fields per day,
  `counterparties`, `burst_days`, `pass_through_count`, and
  `pass_through_events`; the backend must use only transactions from days
  before the scored day.
- `GET /transactions/{edge_id}/network?day=...` — return directed `edges`
  with counterparties and each edge's flagged status.
- `POST /transactions/{edge_id}/case-actions` — accept `decision`, `reviewer`,
  and `notes`; persist the reviewer and decision timestamp server-side.
- `GET /unscored?day=...` — return transactions rejected for unseen currency
  or payment format.
- `GET /score?day=...&model=graphsage&seed=0` — return paginated ranking scores
  for test-split transactions on the requested day.
- `GET /models/{model_id}/artifacts` — return the selected package's metadata,
  feature transforms, category maps, and evaluation metrics (not the checkpoint).

Scores must be presented as a ranking aid, not as probabilities or verdicts.
The queue and network use scoring results joined by `edge_id`; transaction
history must not include the scored day or later activity.
