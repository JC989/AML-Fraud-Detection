# GraphSAGE Static Model

## Architecture

- **Encoder:** Two `SAGEConv` layers (`in_dim -> hidden -> hidden`) with ReLU activations over the message-passing graph. `SAGEConv` does not consume `message_edge_attr` during neighborhood aggregation.
- **Edge scorer:** Concatenates source node embedding, destination node embedding, and `target_edge_attr` (`2 * hidden + edge_dim`), followed by `Linear(2 * hidden + edge_dim, hidden) -> ReLU -> Dropout(0.2) -> Linear(hidden, 1)`.
- **Output:** One raw logit per scored target edge.

## Default Hyperparameters

- `hidden`: `64`
- `dropout`: `0.2`
- `epochs`: `50` (early stopping `patience`: `8` on validation PR-AUC)
- `optimizer`: `AdamW` (`lr=1e-3`, `weight_decay=1e-4`)
- `loss`: `BCEWithLogitsLoss` with `pos_weight = clamp(negatives / positives, min=1)` computed from training labels only
- `seeds`: `[0, 1, 2, 3, 4]`
- `alert_rate`: `10 / 10000`
