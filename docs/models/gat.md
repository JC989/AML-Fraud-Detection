# GAT Static Model

## Architecture

- **Inputs:** Node feature matrix (`in_dim=20`, from training edges only) and edge attributes (`edge_dim=51`: 14 continuous features + one-hot `payment_format_id`, `currency_id`, `receiving_currency_id`).
- **Encoder:** Two `GATConv` layers (`in_dim -> hidden`, `hidden -> hidden`) with multi-head attention (`heads=4`, `hidden // heads` channels per head), ReLU activations, and `edge_dim=edge_dim` so attention incorporates message-edge attributes.
- **Edge scorer:** Concatenates source node embedding, destination node embedding, and `target_edge_attr` (`2 * hidden + edge_dim`), followed by `Linear(2 * hidden + edge_dim, hidden) -> ReLU -> Dropout(0.2) -> Linear(hidden, 1)`.
- **Output:** One raw logit per scored target edge.

## Hyperparameters

- `hidden`: `64` (must be divisible by `heads`)
- `heads`: `4`
- `dropout`: `0.2`
- `epochs`: `500`
- `patience`: `30` on validation PR-AUC
- `optimizer`: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`)
- `loss`: `BCEWithLogitsLoss` with `pos_weight = clamp(negatives / positives, min=1)` computed from training labels only
- `seeds`: `[0, 1, 2, 3, 4]`
- `alert_rate`: `10 / 10000`

## HI-Small Evaluation Summary (5 seeds)

| Metric | Mean ± Std |
|---|---:|
| Validation PR-AUC | `0.064608 ± 0.016354` |
| Test PR-AUC | `0.046681 ± 0.011321` |
| Test Precision @ Alert Budget | `0.129543 ± 0.011692` |
| Test Recall @ Alert Budget | `0.134891 ± 0.015121` |
