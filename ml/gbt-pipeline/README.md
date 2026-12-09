# XGBoost GBT Baseline Pipeline

This directory implements the self-contained Gradient Boosted Trees (XGBoost)
baseline following `docs/CONTRACTS.md` and matching the conventions of
`ml/static-pipeline/`.

## 1. Build artifacts locally

First ensure the canonical graph preprocessing outputs exist (via
`ml/static-pipeline/01_ingest_clean.py` and `ml/static-pipeline/02_build_graph.py`),
then build and verify the causal GBT tabular datasets:

```bash
python ml/gbt-pipeline/01_build_gbt_tables.py
python ml/gbt-pipeline/verify_gbt.py
```

Outputs:
- `data/gbt-pipeline/`: `train.parquet`, `val.parquet`, `test.parquet`, `feature_scalers.json`
- Uses `data/parquet/categorical_maps.json` and `data/parquet/manifest.json` (and creates `data/parquet/feature_scalers.json` if not already written by `03_build_static.py`)

## 2. Train across the 5 protocol seeds (`0..4`)

```bash
for seed in 0 1 2 3 4; do
  python ml/gbt-pipeline/train_gbt.py --seed "$seed"
done
```

## 3. Aggregate the 5-seed summary

```bash
python ml/gbt-pipeline/aggregate_runs.py
```

This writes `artifacts/gbt/gbt-summary/metrics.json` with `mean` and `std` across
seeds plus `per_seed` details.
