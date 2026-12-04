# GraphSAGE Static Model

## Architecture

- **Inputs:** Node feature matrix (`in_dim=20`, from training edges only) and edge attributes (`edge_dim=51`: 14 continuous features + one-hot `payment_format_id`, `currency_id`, `receiving_currency_id`).
- **Encoder:** Two `SAGEConv` layers (`in_dim -> hidden -> hidden`) with ReLU activations over the message-passing graph. `SAGEConv` does not consume `message_edge_attr` during neighborhood aggregation.
- **Edge scorer:** Concatenates source node embedding, destination node embedding, and `target_edge_attr` (`2 * hidden + edge_dim`), followed by `Linear(2 * hidden + edge_dim, hidden) -> ReLU -> Dropout(0.2) -> Linear(hidden, 1)`.
- **Output:** One raw logit per scored target edge.

## Hyperparameters

- `hidden`: `64`
- `dropout`: `0.2`
- `epochs`: `500`
- `patience`: `30` on validation PR-AUC
- `optimizer`: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`)
- `loss`: `BCEWithLogitsLoss` with `pos_weight = clamp(negatives / positives, min=1)` computed from training labels only
- `seeds`: `[0, 1, 2, 3, 4]`
- `alert_rate`: `10 / 10000`

> **Note on current `artifacts/static/` run:** Seeds `1–4` ran with `epochs=500, patience=30, device=cuda`, while `graphsage-seed-0` in `artifacts/static/` has `epochs=150, patience=15, device=cpu` in its `config.yaml`.

## HI-Small Evaluation Summary (5 seeds)

| Metric | Mean ± Std |
|---|---:|
| Validation PR-AUC | `0.084792 ± 0.011536` |
| Test PR-AUC | `0.055148 ± 0.003258` |
| Test Precision @ Alert Budget | `0.160709 ± 0.009515` |
| Test Recall @ Alert Budget | `0.143461 ± 0.005986` |
