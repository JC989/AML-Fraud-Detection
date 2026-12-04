"""TemporalGINE: GINE message passing over the event history.

The state is the history of events from earlier days (``EventHistory``). It
has no learned parameters and changes only when ``stream.iter_days`` calls
``update`` at a day boundary (docs/CONTRACTS.md, section 4). For each scored
day, the model:

1. builds the history graph, with reverse edges and each edge's age at the
   reference time (the start of the scored day);
2. runs GINE layers whose edge features are the event features, a learned
   encoding of the age, and a direction flag;
3. scores each target transaction from its sender and receiver embeddings and
   its own event features.

The model has no per-account parameters, so it can score accounts that were
not seen in training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch_geometric.nn import GINEConv

from ml.models.temporal_gnn.stream import EventBatch

DAY_SECONDS = 86400
AGGREGATIONS = ("add", "mean")
CHECKPOINT_FORMAT = 1


class EventHistory:
    """Events from earlier days. Implements the ``DayState`` interface."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._chunks: list[EventBatch] = []
        self._cache: tuple | None = None

    def update(self, batch: EventBatch) -> None:
        if len(batch):
            self._chunks.append(batch)
            self._cache = None

    def __len__(self) -> int:
        return sum(len(c) for c in self._chunks)

    def _joined(self, msg_dim: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        # Joined once per device and reused until the next update.
        if self._cache is None or self._cache[0] != device:
            if self._chunks:
                parts = [torch.cat([getattr(c, f) for c in self._chunks]).to(device) for f in ("src", "dst", "t", "msg")]
            else:
                empty = torch.empty(0, dtype=torch.long, device=device)
                parts = [empty, empty, empty, torch.empty(0, msg_dim, device=device)]
            self._cache = (device, *parts)
        return self._cache[1:]

    def graph(
        self,
        ref_time: int,
        msg_dim: int,
        bidirectional: bool,
        device: torch.device,
        window_seconds: int | None = None,
    ):
        """Return ``edge_index``, ``msg``, age in seconds, and a direction flag (1 = reverse).

        With ``window_seconds``, only events at most that old at ``ref_time`` are kept.
        """
        src, dst, t, msg = self._joined(msg_dim, device)
        if len(t) and int(t.max()) > ref_time:
            raise ValueError(f"history contains events after ref_time={ref_time}")
        if window_seconds is not None and len(t):
            keep = t >= ref_time - window_seconds
            src, dst, t, msg = src[keep], dst[keep], t[keep], msg[keep]
        age = (ref_time - t).float()
        direction = torch.zeros(len(t), 1, device=device)
        edge_index = torch.stack([src, dst])
        if bidirectional:
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            msg, age = torch.cat([msg, msg]), torch.cat([age, age])
            direction = torch.cat([direction, torch.ones_like(direction)])
        return edge_index, msg, age, direction


class TimeEncoder(nn.Module):
    """Encode an edge's age as ``cos(w * log1p(age_hours) + b)``, learning ``w`` and ``b``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(1, dim)

    def forward(self, age_seconds: Tensor) -> Tensor:
        return torch.cos(self.lin(torch.log1p(age_seconds / 3600.0).unsqueeze(-1)))


class TemporalGINE(nn.Module):
    def __init__(
        self,
        node_dim: int,
        msg_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        time_dim: int = 16,
        dropout: float = 0.2,
        bidirectional: bool = True,
        aggr: str = "add",
        max_history_days: int | None = None,
    ) -> None:
        super().__init__()
        if aggr not in AGGREGATIONS:
            raise ValueError(f"aggr must be one of {AGGREGATIONS}, got {aggr!r}")
        self.msg_dim, self.bidirectional, self.dropout = msg_dim, bidirectional, dropout
        self.window_seconds = None if max_history_days is None else int(max_history_days) * DAY_SECONDS
        # Largest edge age seen in training. Ages are capped at it when scoring, so the
        # time encoder is never asked about ages outside its training range.
        self.register_buffer("max_age_seconds", torch.tensor(0.0))
        edge_dim = msg_dim + time_dim + 1
        self.node_in = nn.Linear(node_dim, hidden_dim)
        self.time_enc = TimeEncoder(time_dim)
        self.convs = nn.ModuleList(
            GINEConv(
                nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)),
                edge_dim=edge_dim,
                aggr=aggr,
            )
            for _ in range(num_layers)
        )
        # LayerNorm rather than BatchNorm: no batch statistics carried from the full
        # train graph to the smaller day graphs used in validation and test.
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in range(num_layers))
        # Same form as the static GNN edge head, so differences come from message passing.
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + msg_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: Tensor, history: EventHistory, ref_time: int, edge_chunk_size: int | None = None) -> Tensor:
        """Node embeddings from the history graph at ``ref_time``.

        With ``edge_chunk_size`` (scoring only), messages are computed over that
        many edges at a time. The result is the same up to float rounding, and
        peak memory no longer grows with the full edge count.
        """
        if edge_chunk_size is not None:
            if self.training:
                raise ValueError("edge_chunk_size is for scoring; call net.eval() first")
            return self._encode_chunked(x, history, ref_time, edge_chunk_size)
        edge_index, msg, age, direction = history.graph(
            ref_time, self.msg_dim, self.bidirectional, x.device, self.window_seconds
        )
        if self.training:
            if len(age):
                self.max_age_seconds.fill_(max(float(self.max_age_seconds), float(age.max())))
        elif float(self.max_age_seconds) > 0:
            age = age.clamp(max=float(self.max_age_seconds))
        edge_attr = torch.cat([msg, self.time_enc(age), direction], dim=-1)
        h = torch.relu(self.node_in(x))
        for conv, norm in zip(self.convs, self.norms):
            # Residual update; sum aggregation can be large for hub accounts, so normalize.
            h = norm(h + conv(h, edge_index, edge_attr))
            h = nn.functional.dropout(torch.relu(h), p=self.dropout, training=self.training)
        return h

    def _encode_chunked(self, x: Tensor, history: EventHistory, ref_time: int, chunk: int) -> Tensor:
        """Same computation as GINEConv, without materializing per-edge tensors for every edge."""
        edge_index, msg, age, _ = history.graph(ref_time, self.msg_dim, False, x.device, self.window_seconds)
        if float(self.max_age_seconds) > 0:
            age = age.clamp(max=float(self.max_age_seconds))
        src, dst = edge_index
        # Reverse edges reuse the same event features with the direction flag set to 1.
        passes = [(src, dst, 0.0)] + ([(dst, src, 1.0)] if self.bidirectional else [])
        h = torch.relu(self.node_in(x))
        for conv, norm in zip(self.convs, self.norms):
            agg = torch.zeros_like(h)
            count = torch.zeros(len(h), device=h.device) if conv.aggr == "mean" else None
            for s_idx, d_idx, flag in passes:
                for start in range(0, len(s_idx), chunk):
                    sl = slice(start, start + chunk)
                    n = len(s_idx[sl])
                    edge_attr = torch.cat(
                        [msg[sl], self.time_enc(age[sl]), torch.full((n, 1), flag, device=h.device)], dim=-1
                    )
                    m = (h[s_idx[sl]] + conv.lin(edge_attr)).relu()
                    agg.scatter_add_(0, d_idx[sl].unsqueeze(-1).expand_as(m), m)
                    if count is not None:
                        count.scatter_add_(0, d_idx[sl], torch.ones(n, device=h.device))
            if count is not None:
                agg = agg / count.clamp(min=1).unsqueeze(-1)
            h = norm(h + conv.nn(agg + (1 + conv.eps) * h))
            h = torch.relu(h)
        return h

    def score(self, h: Tensor, targets: EventBatch) -> Tensor:
        """One logit per target transaction."""
        src, dst, msg = (getattr(targets, f).to(h.device) for f in ("src", "dst", "msg"))
        return self.head(torch.cat([h[src], h[dst], msg], dim=-1)).squeeze(-1)

    def forward(self, x: Tensor, history: EventHistory, targets: EventBatch, ref_time: int) -> Tensor:
        return self.score(self.encode(x, history, ref_time), targets)


MODEL_KEYS = ("hidden_dim", "num_layers", "time_dim", "dropout", "bidirectional", "aggr", "max_history_days")


def build_model(cfg: dict, node_dim: int, msg_dim: int) -> TemporalGINE:
    """Build the model from the ``model`` section of the config."""
    unknown = set(cfg) - set(MODEL_KEYS)
    if unknown:
        raise ValueError(f"unknown model settings: {sorted(unknown)}")
    return TemporalGINE(node_dim, msg_dim, **cfg)


def layout_hash(layout: dict) -> str:
    """Stable hash of a feature layout, for provenance and load checks."""
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def save_checkpoint(path: Path, net: TemporalGINE, model_cfg: dict, layout: dict, **extra) -> None:
    """Save weights with everything needed to rebuild the model and check its inputs."""
    torch.save({
        "format": CHECKPOINT_FORMAT,
        "model_state": net.state_dict(),
        "model_config": dict(model_cfg),
        "node_dim": net.node_in.in_features,
        "msg_dim": net.msg_dim,
        "feature_layout": layout,
        "layout_hash": layout_hash(layout),
        **extra,
    }, path)


def load_checkpoint(path: Path, layout: dict, device: torch.device | str = "cpu") -> tuple[TemporalGINE, dict]:
    """Rebuild the model and refuse inputs whose feature layout differs from training."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: checkpoint format {ckpt.get('format')}, expected {CHECKPOINT_FORMAT}")
    if layout_hash(layout) != ckpt["layout_hash"]:
        raise ValueError(
            f"{path}: feature layout differs from the one the model was trained with; "
            "columns, order, or category widths changed"
        )
    net = build_model(ckpt["model_config"], ckpt["node_dim"], ckpt["msg_dim"]).to(device)
    net.load_state_dict(ckpt["model_state"])
    return net.eval(), ckpt
