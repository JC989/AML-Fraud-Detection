# XGBoost GBT Baseline Model

## Architecture & Inputs

- **Model:** Gradient Boosted Decision Trees using `xgboost.train` with `objective="binary:logistic"` and `tree_method="hist"`.
- **Feature vector (57 features per transaction):**
  - **Edge continuous features (14):** `EDGE_CONTINUOUS_COLS` from `ml/config.py` (`log_amount`, `log_amount_received`, `is_cross_currency`, `is_cross_bank`, `is_self_loop`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `log_gap_src_prev_out`, `log_gap_src_prev_in`, `log_gap_dst_prev_in`, `log_src_out_24h`, `log_dst_in_24h`).
  - **Edge categorical features (3):** `EDGE_CATEGORICAL_COLS` (`payment_format_id`, `currency_id`, `receiving_currency_id`) represented as fixed integer category IDs matching `categorical_maps.json` and passed with `enable_categorical=True`. Continuous features are left unscaled (`scaling: "none"`) because tree splits are invariant to monotonic transformations.
  - **Causal historical node features (40):** All 20 `NODE_FEATURE_COLS` from `ml/config.py` computed strictly over earlier days (`event_day < d`, where `edge_day = Timestamp // 86400`) for both `src_node_id` (`src_*`) and `dst_node_id` (`dst_*`). All day-0 rows receive exact zeros.
- **Excluded fields:** Raw `Timestamp`, labels (`is_laundering` / `y`), and node IDs (`src_node_id`, `dst_node_id`) are never model features.
- **Transductive setup note:** Node IDs and categorical vocabularies (`categorical_maps.json`) are built over the full dataset, matching the static and temporal GNN baselines.
- **Output:** Raw log-odds (`output_margin=True`), converted to probabilities via sigmoid only for thresholding and metric computation.

## Default Hyperparameters

- `tree_method`: `"hist"`
- `n_estimators`: `1000`
- `early_stopping_rounds`: `50` (early stopping and best iteration selected on validation PR-AUC via `sklearn.metrics.average_precision_score`)
- `max_depth`: `6`
- `learning_rate`: `0.05`
- `subsample`: `0.8`
- `colsample_bytree`: `0.8`
- `scale_pos_weight`: `negatives / positives` computed from training labels only
- `seeds`: `[0, 1, 2, 3, 4]`
- `alert_rate`: `10 / 10000`
