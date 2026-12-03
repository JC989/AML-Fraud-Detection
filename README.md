# AML Fraud Detection

Current work includes a verified, three-stage AML transaction-graph
preprocessing pipeline, a FastAPI backend scaffold, and a Streamlit dashboard.
The backend reports model availability, but real scoring is not available until
the model serving adapters and trained model packages are added.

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
uvicorn server:app --reload
```

`GET /health` and `GET /models` report model readiness. The dashboard routes
return HTTP 503 with the missing model requirements until a serving adapter and
complete model package are configured. Set `STATIC_GNN_ROOT`,
`STATIC_GNN_CHECKPOINT`, `TEMPORAL_GINE_ROOT`, `TEMPORAL_GNN_CHECKPOINT`, and
`TEMPORAL_GINE_EVENTS` to override the default model locations.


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

Scores must be presented as a ranking aid, not as probabilities or verdicts.
The queue and network use scoring results joined by `edge_id`; transaction
history must not include the scored day or later activity.
