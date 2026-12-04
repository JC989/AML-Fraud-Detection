"""Tests for temporal_gnn's model.py."""
from __future__ import annotations
import pytest
import torch
from ml.models.temporal_gnn import model as tm
from ml.models.temporal_gnn import stream


@pytest.fixture
def saved(temporal_outputs):
    return temporal_outputs[0]


def _model(saved, seed: int = 0, **cfg) -> tm.TemporalGINE:
    torch.manual_seed(seed)
    net = tm.build_model(cfg, saved["x"].shape[1], saved["events"].msg.shape[1])
    return net.eval()


def _day_logits(net, data, phase) -> dict[int, torch.Tensor]:
    history = tm.EventHistory()
    with torch.no_grad():
        return {
            step.day: net(data["x"], history, step.targets, step.day * data["day_seconds"])
            for step in stream.iter_days(data, phase, history)
        }


def _batch(events, index) -> stream.EventBatch:
    return stream.EventBatch(*(getattr(events, f)[index] for f in ("src", "dst", "t", "msg", "edge_id", "day")))


def test_one_logit_per_target(saved):
    net = _model(saved)
    for phase in ("val", "test"):
        for day, logits in _day_logits(net, saved, phase).items():
            n = int(((saved["events"].day == day) & (saved["events"].split == saved["split_codes"][phase])).sum())
            assert logits.shape == (n,) and logits.dtype == torch.float32
            assert bool(torch.isfinite(logits).all())


@pytest.mark.parametrize("phase", ["val", "test"])
def test_scores_ignore_same_day_and_later_events(saved, phase):
    net = _model(saved)
    baseline = _day_logits(net, saved, phase)
    ev = saved["events"]
    for day, logits in baseline.items():
        # Change every event that must not reach day `day`'s state, except the targets themselves.
        targets = (ev.day == day) & (ev.split == saved["split_codes"][phase])
        hidden = (ev.day >= day) & ~targets
        changed = ev.clone()
        changed.msg[hidden] = torch.randn_like(changed.msg[hidden]) * 100
        changed.src[hidden] = changed.src[hidden].flip(0)
        changed_logits = _day_logits(net, {**saved, "events": changed}, phase)[day]
        assert torch.equal(changed_logits, logits), f"day {day} scores changed"


def test_history_graph_has_events_in_order_with_reverse_edges(saved):
    ev = saved["events"]
    history = tm.EventHistory()
    history.update(_batch(ev, slice(0, 3)))
    history.update(_batch(ev, slice(3, 5)))
    ref = int(ev.t[4]) + 3600
    edge_index, msg, age, direction = history.graph(ref, ev.msg.shape[1], True, torch.device("cpu"))
    assert len(history) == 5
    assert torch.equal(edge_index[:, :5], torch.stack([ev.src[:5], ev.dst[:5]]))
    assert torch.equal(edge_index[:, 5:], torch.stack([ev.dst[:5], ev.src[:5]]))
    assert torch.equal(msg, torch.cat([ev.msg[:5], ev.msg[:5]]))
    assert torch.equal(age[:5], (ref - ev.t[:5]).float()) and bool((age >= 0).all())
    assert direction.flatten().tolist() == [0.0] * 5 + [1.0] * 5
    history.reset()
    assert len(history) == 0


def test_history_rejects_events_after_ref_time(saved):
    ev = saved["events"]
    history = tm.EventHistory()
    history.update(_batch(ev, slice(0, 3)))
    with pytest.raises(ValueError, match="after ref_time"):
        history.graph(int(ev.t[2]) - 1, ev.msg.shape[1], True, torch.device("cpu"))


def test_empty_history_still_scores(saved):
    net = _model(saved)
    targets = _batch(saved["events"], slice(0, 4))
    with torch.no_grad():
        logits = net(saved["x"], tm.EventHistory(), targets, ref_time=0)
    assert logits.shape == (4,) and bool(torch.isfinite(logits).all())


def test_target_order_does_not_change_scores(saved):
    net = _model(saved)
    ev = saved["events"]
    history = tm.EventHistory()
    history.update(_batch(ev, slice(0, 6)))
    idx = torch.arange(6, ev.num_events)
    perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))
    ref = int(ev.t.max())
    with torch.no_grad():
        h = net.encode(saved["x"], history, ref)
        logits = net.score(h, _batch(ev, idx))
        shuffled = net.score(h, _batch(ev, idx[perm]))
    assert torch.allclose(shuffled, logits[perm])


def test_gradients_reach_every_parameter(saved):
    net = _model(saved).train()
    ev = saved["events"]
    history = tm.EventHistory()
    history.update(_batch(ev, slice(None)))
    logits = net(saved["x"], history, _batch(ev, slice(None)), int(ev.t.max()))
    torch.nn.functional.binary_cross_entropy_with_logits(logits, ev.y).backward()
    missing = [name for name, p in net.named_parameters() if p.grad is None or not bool(p.grad.abs().sum() > 0)]
    assert not missing, f"no gradient for {missing}"


def test_same_seed_gives_same_scores(saved):
    a = _day_logits(_model(saved, seed=3), saved, "test")
    b = _day_logits(_model(saved, seed=3), saved, "test")
    assert a.keys() == b.keys() and all(torch.equal(a[d], b[d]) for d in a)


def test_build_model_rejects_unknown_settings(saved):
    with pytest.raises(ValueError, match="unknown model settings"):
        tm.build_model({"hidden": 32}, 4, 4)


def test_history_window_drops_older_events(saved):
    ev = saved["events"]
    history = tm.EventHistory()
    history.update(_batch(ev, slice(None)))
    ref = int(ev.t.max())
    window = 2 * tm.DAY_SECONDS
    edge_index, _, age, _ = history.graph(ref, ev.msg.shape[1], False, torch.device("cpu"), window)
    assert edge_index.shape[1] == int((ev.t >= ref - window).sum())
    assert bool((age <= window).all())


@pytest.mark.parametrize("aggr", ["add", "mean"])
def test_aggregation_setting(saved, aggr):
    net = _model(saved, aggr=aggr)
    assert all(conv.aggr == aggr for conv in net.convs)
    assert all(torch.isfinite(v).all() for v in _day_logits(net, saved, "test").values())
    with pytest.raises(ValueError, match="aggr"):
        _model(saved, aggr="max")


def test_ages_capped_at_training_maximum(saved):
    ev = saved["events"]
    net = _model(saved).train()
    history = tm.EventHistory()
    history.update(_batch(ev, slice(0, 3)))
    net.encode(saved["x"], history, int(ev.t[2]))
    assert float(net.max_age_seconds) == float(ev.t[2] - ev.t[0])
    net.eval()
    # Every age is past the training maximum in both cases, so both are capped to it.
    with torch.no_grad():
        a = net.encode(saved["x"], history, int(ev.t[2]) + 30 * tm.DAY_SECONDS)
        b = net.encode(saved["x"], history, int(ev.t[2]) + 31 * tm.DAY_SECONDS)
    assert torch.equal(a, b)


@pytest.mark.parametrize("aggr", ["add", "mean"])
@pytest.mark.parametrize("bidirectional", [True, False])
@pytest.mark.parametrize("chunk", [1, 3, 10_000])
def test_chunked_encoding_matches_full(saved, aggr, bidirectional, chunk):
    ev = saved["events"]
    net = _model(saved, aggr=aggr, bidirectional=bidirectional, max_history_days=3)
    net.max_age_seconds.fill_(2 * tm.DAY_SECONDS)  # exercise the age cap too
    history = tm.EventHistory()
    history.update(_batch(ev, slice(0, 9)))
    ref = int(ev.t[8]) + 3600
    with torch.no_grad():
        full = net.encode(saved["x"], history, ref)
        chunked = net.encode(saved["x"], history, ref, edge_chunk_size=chunk)
    assert torch.allclose(full, chunked, atol=1e-5)


def test_chunked_encoding_refused_in_training_mode(saved):
    net = _model(saved).train()
    with pytest.raises(ValueError, match="scoring"):
        net.encode(saved["x"], tm.EventHistory(), 0, edge_chunk_size=10)
