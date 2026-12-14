[![Contributors][contributors-shield]][contributors-url]
[![MIT License][license-shield]][license-url]
[![Data release][release-shield]][release-url]

# AML Fraud Detection

## About

<p align="justify">
Money laundering hides illicit funds inside ordinary financial activity, and it is hard to catch because the evidence is spread across many transactions and accounts.
</p>

<p align="justify">
This project compares a gradient-boosted tree model (XGBoost) with three graph neural networks (GNN's): GraphSAGE, GAT, and TemporalGINE on IBM's synthetic AML transactions (HI-Small).
</p>

<p align="justify">
Every model is evaluated under the same rule, it only sees transaction history from before the day it scores.
</p>

<p align="justify">
The gradient-boosted tree is the strongest live scorer (test PR-AUC 0.372, against 0.047–0.080 for the GNNs). GAT is better at ranking the transactions related to an alert, so the review app uses it to suggest leads for investigation.
</p>

## Tech Stack

[![Python][Python]][Python-url]
[![PyTorch][PyTorch]][PyTorch-url]
[![PyTorch Geometric][PyG]][PyG-url]
[![XGBoost][XGBoost]][XGBoost-url]
[![scikit-learn][scikit-learn]][scikit-learn-url]
[![DuckDB][DuckDB]][DuckDB-url]
[![pandas][pandas]][pandas-url]
[![NumPy][NumPy]][NumPy-url]
[![FastAPI][FastAPI]][FastAPI-url]
[![HTML5][HTML5]][HTML5-url]
[![CSS][CSS]][CSS-url]
[![JavaScript][JavaScript]][JavaScript-url]
[![Cytoscape.js][Cytoscape]][Cytoscape-url]

## Setup

For Bash:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For PowerShell:
```powershell
python3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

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

```powershell
New-Item -ItemType Directory -Force data\parquet | Out-Null
gh release download data-v1 --repo JC989/AML-Fraud-Detection --dir data/parquet --pattern '*.parquet' --pattern '*.pt'
gh release download data-v1 --repo JC989/AML-Fraud-Detection --pattern scores.zip
Expand-Archive -Path scores.zip -DestinationPath . -Force
Remove-Item scores.zip
Get-FileHash data\parquet\edges.parquet -Algorithm SHA256
```

`scores.zip` extracts `scores_val.parquet` and `scores_test.parquet` into each
GBT, GraphSAGE, and GAT package folder. Rebuilding with the pipeline (see
[Rebuild the pipeline](#rebuild-the-pipeline)) assigns different `edge_id`
values to transactions that share a timestamp, sender, and receiver, so saved
scores no longer join to the rebuilt file.

## Run the app

Start the API with GBT as the live scorer, then serve the frontend from a second
terminal. Both commands run from the repository root.

For Bash:
```bash
OMP_NUM_THREADS=1 AML_DEFAULT_MODEL=gbt AML_MODEL_DEVICE=cpu \
STATIC_GNN_ROOT=$PWD TEMPORAL_GINE_ROOT=$PWD AML_PARQUET_DIR=$PWD/data/parquet \
uvicorn backend.server:app --host 127.0.0.1 --port 8000

python -m http.server 5500 --directory frontend
```

For PowerShell:
```powershell
$env:OMP_NUM_THREADS = "1"; $env:AML_DEFAULT_MODEL = "gbt"; $env:AML_MODEL_DEVICE = "cpu"
$env:STATIC_GNN_ROOT = "$PWD"; $env:TEMPORAL_GINE_ROOT = "$PWD"; $env:AML_PARQUET_DIR = "$PWD\data\parquet"
uvicorn backend.server:app --host 127.0.0.1 --port 8000

python -m http.server 5500 --directory frontend
```

Open `http://localhost:5500/?api=http://127.0.0.1:8000`. The review queue opens
on test day 9; add `&day=N` to start on another day. The first request for a day
computes GBT scores (a few seconds) and caches them; later requests are served
from the cache.

### Run with Docker Compose

Build and start both services from the repository root:

```bash
docker compose up --build
```

The backend image installs CPU-only PyTorch and downloads the required parquet
files and saved model scores from the public `data-v1` release. It verifies the
`edges.parquet` checksum during the build. Open
`http://localhost:5500/?api=http://localhost:8000`. The score cache persists in
a Docker volume. Stop the services with `docker compose down`.

The image intentionally omits the 1.19 GB `graph_data.pt`. GBT live scoring
and the network view's saved GAT scores work without it; live GraphSAGE, GAT,
and TemporalGINE scoring require that file and will be reported as unavailable.

### Deploy with Render and Vercel

The backend Dockerfile downloads its serving data during the image build, so
Render does not need GitHub CLI credentials. The model checkpoints and package
metadata are copied from the repository's `artifacts/` directories.

Create a Render Web Service for this repository using the Docker runtime and
`backend/Dockerfile`. The image command binds to Render's `PORT` automatically.
Set these environment variables in Render:

```text
OMP_NUM_THREADS=1
AML_DEFAULT_MODEL=gbt
AML_MODEL_DEVICE=cpu
STATIC_GNN_ROOT=/app
TEMPORAL_GINE_ROOT=/app
AML_PARQUET_DIR=/app/data/parquet
AML_CORS_ORIGINS=https://<your-vercel-domain>
```

Set `AML_CORS_ORIGINS` to the exact deployed frontend origin (no trailing
slash). The first request for a day computes and caches scores; restarting the
service clears that cache. Prewarming days reduces demo wait time, but does not
reduce the memory required for a cold score. The observed cold-score peak is
about 2.5 GB, so select a Render plan with adequate memory headroom and verify
its current limits before deploying.

Deploy `frontend/` as a static Vercel project with no build step. Open
`https://<your-vercel-domain>/?api=https://<your-render-domain>` to connect it
to the API. Before the demo, request `/alerts?day=7`, `/alerts?day=8`, and
`/alerts?day=9` on the Render API to warm the score cache.

The frontend includes:

- **Overview** — the ranked alert queue with filters, score distribution and
  sent-vs-received charts, and a review panel with transaction context,
  prior-day party activity, a network view, and a case-action form.
- **Network view** — same-day transactions within two shared accounts of the
  selected alert, ranked by a selectable GNN (GAT by default). Requires the
  extracted `scores.zip`.
- **Model results** — test metrics for all four model families across five seeds.
- **Compare models** — scheme detection by pattern type, the result of combining
  each GNN with GBT, and how well each GNN ranks transactions related to an alert.
- **Unscored** — transactions whose currency or payment format was not in the
  training data.

Scores are ranking aids, not probabilities or verdicts.

## Rebuild the pipeline

Optional: the `data-v1` release already contains these outputs. Rebuilding
overwrites `data/parquet/` and changes `edge_id` values, so the saved model
scores no longer match. The pipeline uses the Kaggle IBM AML dataset and
downloads `HI-Small_Trans.csv` through KaggleHub when it is not already in
`data/`.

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

### Verify

```bash
python -m ml.verify_pipeline
```

The verifier checks cleaning rules, duplicate preservation, node and edge
integrity, leakage prevention, class imbalance, split statistics, and the PyG
tensor contract.

## API reference

### Configuration

The API loads packages from `artifacts/static/`, `artifacts/gbt/`, and
`artifacts/temporal/`. The built-in default scorer is `graphsage-seed-0`; set
`AML_DEFAULT_MODEL` and `AML_DEFAULT_SEED` to change it (the app uses `gbt`).
Set `STATIC_GNN_ROOT` and `TEMPORAL_GINE_ROOT` to the model source folders.
Package roots can be overridden with `STATIC_GNN_PACKAGES_DIR`,
`GBT_MODEL_PACKAGES_DIR`, and `TEMPORAL_GINE_PACKAGES_DIR`; the older
`MODEL_PACKAGES_DIR` setting remains an alias for the static package root. Set
`AML_PARQUET_DIR` (or `AML_EDGES_PATH`, `AML_NODES_PATH`, `AML_CLEAN_TX_PATH`,
and `AML_GRAPH_DATA_PATH`) to override data locations. `AML_MODEL_DEVICE`
accepts `cpu`, `cuda`, or a CUDA device name; GAT inference on large histories
requires CUDA. Scores are cached in `artifacts/scoring/scores.sqlite3`
(override with `AML_SCORE_CACHE`). `AML_RELATED_LEAD_MODEL` sets the default
GNN for the network view (`gat-seed-0`), and `AML_COMPARE_DIR` sets the folder of
saved model comparisons (`artifacts/compare/`). `AML_CORS_ORIGINS` lists the
browser origins allowed to call the API, comma-separated (default
`http://localhost:5500,http://127.0.0.1:5500`). On macOS, set
`OMP_NUM_THREADS=1`; PyTorch and XGBoost load separate OpenMP runtimes, which
otherwise crash.

### Routes

Model parameters accept a family (`gbt`, `graphsage`, `gat`, or
`temporal-gine`) or a full package ID such as `gbt-seed-0`.

- `GET /alerts` — flagged rows for one day, ordered by descending score. Accepts
  optional `day`, `score_min`, `score_max`, `amount_min`, `amount_max`,
  `payment_format`, `currency`, and `bank`; currency and bank filters match
  either party. Returns `{"model": ..., "day": ..., "items": [...]}`.
- `GET /transactions/{edge_id}?day=...` — transaction details, sender and
  receiver node IDs, and `signals` (for example, cross-currency or cross-bank).
  Signals describe attributes, not model explanations.
- `GET /transactions/{edge_id}/related?day=...&lead_model=gat` — same-day
  transactions within `hops` shared accounts (default 2, at most `limit`, default
  60), with GBT and lead-model scores and a `lead` flag for transactions the lead
  model flags and GBT does not. Uses the saved GNN test scores.
- `GET /transactions/{edge_id}/network?day=...` — directed counterparty edges
  with scores and flags.
- `GET /accounts/{node_id}/activity?before_day=...` — daily sent and received
  amounts, counterparties, burst days, and pass-through events, using only
  transactions before the scored day.
- `POST /transactions/{edge_id}/case-actions` — records `decision`, `reviewer`,
  and `notes` with a server-side timestamp.
- `GET /unscored?day=...` — transactions with a currency or payment format
  outside the model's training vocabulary.
- `GET /score?day=...&model=...` — paginated ranking scores for a day's
  test-split transactions.
- `GET /score/compare?day=...&models=...&models=...` — paginated scores for
  several packages, aligned by `edge_id`.
- `GET /models` — ready packages and any device-specific scoring limits.
- `GET /models/{model_id}/artifacts` — package metadata, feature transforms,
  category maps, and evaluation metrics (not the checkpoint).
- `GET /model-results` — across-seed metric summaries for each model family.
- `GET /model-comparison` — saved test comparisons of GBT against each GNN.

Transaction history never includes the scored day or later activity.

## Team

<table align="center">
  <tr>
    <td align="center" width="25%"><a href="https://github.com/JC989"><img src="https://github.com/JC989.png?size=200" width="100" alt="JeanCarlo Chajon"></a></td>
    <td align="center" width="25%"><a href="https://github.com/smahmood-data"><img src="https://github.com/smahmood-data.png?size=200" width="100" alt="Syed Faisal Mahmood"></a></td>
    <td align="center" width="25%"><a href="https://github.com/axylf"><img src="https://github.com/axylf.png?size=200" width="100" alt="Axyl Fredrick"></a></td>
    <td align="center" width="25%"><a href="https://github.com/jing454"><img src="https://github.com/jing454.png?size=200" width="100" alt="Jing Han Lin"></a></td>
  </tr>
  <tr>
    <td align="center" valign="top"><b>JeanCarlo Chajon</b></td>
    <td align="center" valign="top"><b>Syed Faisal Mahmood</b></td>
    <td align="center" valign="top"><b>Axyl Fredrick</b></td>
    <td align="center" valign="top"><b>Jing Han Lin</b></td>
  </tr>
  <tr>
    <td align="center"><a href="https://www.linkedin.com/in/jeancarlochajon2869/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat" alt="LinkedIn"></a> <a href="https://github.com/JC989"><img src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white" alt="GitHub"></a></td>
    <td align="center"><a href="https://www.linkedin.com/in/syedfmahmood1/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat" alt="LinkedIn"></a> <a href="https://github.com/smahmood-data"><img src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white" alt="GitHub"></a></td>
    <td align="center"><a href="https://www.linkedin.com/in/axyl-fredrick"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat" alt="LinkedIn"></a> <a href="https://github.com/axylf"><img src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white" alt="GitHub"></a></td>
    <td align="center"><a href="https://www.linkedin.com/in/jing-lin1/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat" alt="LinkedIn"></a> <a href="https://github.com/jing454"><img src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white" alt="GitHub"></a></td>
  </tr>
</table>

## Acknowledgments

- Dataset: E. Altman et al., *Realistic Synthetic Financial Transactions for
  Anti-Money Laundering Models*, NeurIPS 2023 Datasets and Benchmarks track.
  Data from [IBM Transactions for Anti Money Laundering (AML)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
  on Kaggle (HI-Small).
- [Cytoscape.js](https://js.cytoscape.org/) (MIT) is bundled in
  `frontend/vendor/` for the network view.

## License

Distributed under the MIT License. See [LICENSE](LICENSE).

<!-- Badge links -->
[contributors-shield]: https://img.shields.io/github/contributors/JC989/AML-Fraud-Detection.svg?style=for-the-badge
[contributors-url]: https://github.com/JC989/AML-Fraud-Detection/graphs/contributors
[license-shield]: https://img.shields.io/github/license/JC989/AML-Fraud-Detection.svg?style=for-the-badge
[license-url]: https://github.com/JC989/AML-Fraud-Detection/blob/main/LICENSE
[release-shield]: https://img.shields.io/github/v/release/JC989/AML-Fraud-Detection?style=for-the-badge&label=data
[release-url]: https://github.com/JC989/AML-Fraud-Detection/releases/tag/data-v1
[Python]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[Python-url]: https://www.python.org/
[PyTorch]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[PyTorch-url]: https://pytorch.org/
[PyG]: https://img.shields.io/badge/PyTorch_Geometric-3C2179?style=for-the-badge&logo=pyg&logoColor=white
[PyG-url]: https://pyg.org/
[XGBoost]: https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge
[XGBoost-url]: https://xgboost.ai/
[scikit-learn]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[scikit-learn-url]: https://scikit-learn.org/
[DuckDB]: https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black
[DuckDB-url]: https://duckdb.org/
[pandas]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[NumPy]: https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white
[NumPy-url]: https://numpy.org/
[FastAPI]: https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white
[FastAPI-url]: https://fastapi.tiangolo.com/
[HTML5]: https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white
[HTML5-url]: https://developer.mozilla.org/en-US/docs/Web/HTML
[CSS]: https://img.shields.io/badge/CSS-1572B6?style=for-the-badge&logo=css&logoColor=white
[CSS-url]: https://developer.mozilla.org/en-US/docs/Web/CSS
[JavaScript]: https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black
[JavaScript-url]: https://developer.mozilla.org/en-US/docs/Web/JavaScript
[Cytoscape]: https://img.shields.io/badge/Cytoscape.js-0B94B1?style=for-the-badge
[Cytoscape-url]: https://js.cytoscape.org/
