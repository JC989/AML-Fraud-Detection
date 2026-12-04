# Static GNN pipeline

This directory is a self-contained static-GNN pipeline for GraphSAGE and GAT
following `docs/CONTRACTS.md`.

## 1. Build artifacts locally

Run the three stages and the static verifier in order from the repository root:

```bash
python ml/static-pipeline/01_ingest_clean.py
python ml/static-pipeline/02_build_graph.py
python ml/static-pipeline/03_build_static.py
python ml/static-pipeline/verify_static.py
```

Outputs:
- `data/parquet/`: `clean_tx.parquet`, `nodes.parquet`, `edges.parquet`, `split_stats.json`, `categorical_maps.json`, `feature_scalers.json`, `manifest.json`
- `data/static-pipeline/`: `train.pt`, `val.pt`, `test.pt` (`static-gnn-causal-v2` compact causal windows)

## 2. Train on Colab (or GPU)

Upload these 6 files to Colab / Google Drive:
- From `data/static-pipeline/`: `train.pt`, `val.pt`, `test.pt`
- From `data/parquet/`: `feature_scalers.json`, `categorical_maps.json`, `manifest.json`

Then run the 5 protocol seeds (`0..4`) for each model:

```bash
for seed in 0 1 2 3 4; do
  python ml/static-pipeline/train_graphsage.py --seed "$seed" --data-dir /path/to/static-pt --preprocessing-dir /path/to/preprocessing
  python ml/static-pipeline/train_gat.py --seed "$seed" --data-dir /path/to/static-pt --preprocessing-dir /path/to/preprocessing
done
```

Aggregate the 5-seed summary (`mean` and `std`) into `metrics.json`:

```bash
python ml/static-pipeline/aggregate_runs.py --model-family graphsage
python ml/static-pipeline/aggregate_runs.py --model-family gat
```
