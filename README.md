# AML Fraud Detection

Current work includes a verified, three-stage AML transaction-graph
preprocessing pipeline, a TemporalGINE model and training workflow, and a
plain HTML, CSS, and JavaScript transaction-review frontend. The FastAPI
backend is not included yet.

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

## Frontend

Start the static review frontend from the repository root:

```powershell
python -m http.server 8080 --directory frontend
```

Then visit `http://localhost:8080`. Set the API endpoint in the sidebar
(defaults to `http://localhost:8000`); the endpoint is saved in browser storage.
Alternatively, open the page with `?api=http%3A%2F%2Flocalhost%3A8000`.
Because the frontend and API are separate origins, the API must allow
cross-origin requests from the frontend origin. This repository provides the
frontend only; the backend must serve the routes below. The UI does not read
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

Scores must be presented as a ranking aid, not as probabilities or verdicts.
The queue and network use scoring results joined by `edge_id`; transaction
history must not include the scored day or later activity.
