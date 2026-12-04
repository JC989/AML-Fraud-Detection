"""Tests for temporal_gnn's stream.py.

The key check fails if any event from day d or later is
in the state when day d is scored. 
"""
from __future__ import annotations

import dataclasses

import pytest
import torch
from torch_geometric.data import TemporalData

from ml.models.temporal_gnn import stream

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
TRAIN, VAL, TEST = 0, 1, 2
# (day, split) per event, in stored order. Day 1 mixes train/val, day 3 mixes
# val/test, and day 2 has no events. 
EVENTS = [
    (0, TRAIN), (0, TRAIN), (0, TRAIN),
    (1, TRAIN), (1, TRAIN), (1, VAL),
    (3, VAL), (3, VAL), (3, TEST),
    (4, TEST), (4, TEST),
]


@pytest.fixture
def data() -> dict:
    """Hand-built event file in the format written by 03b_to_temporal.py."""
    day = torch.tensor([d for d, _ in EVENTS])
    n = len(EVENTS)
    events = TemporalData(
        src=torch.arange(n) % 4,
        dst=(torch.arange(n) + 1) % 4,
        t=day * 86400 + torch.arange(n) * 60,
        msg=torch.randn(n, 3, generator=torch.Generator().manual_seed(0)),
        y=torch.tensor([float(i % 2) for i in range(n)]),
        day=day,
        split=torch.tensor([s for _, s in EVENTS]),
        edge_id=torch.arange(n),
    )
    return {
        "events": events,
        "x": torch.zeros(4, 2),
        "day_ptr": torch.searchsorted(day, torch.arange(int(day.max()) + 2)),
        "num_nodes": 4,
        "split_codes": SPLIT_CODES,
        "day_seconds": 86400,
        "format_version": stream.SUPPORTED_FORMAT_VERSION,
    }


class SpyState:
    """Records every event the stream adds to the state."""

    def __init__(self) -> None:
        self.days: list[int] = []
        self.edge_ids: list[int] = []
        self.resets = 0

    def reset(self) -> None:
        self.days.clear()
        self.edge_ids.clear()
        self.resets += 1

    def update(self, batch: stream.EventBatch) -> None:
        self.days.extend(batch.day.tolist())
        self.edge_ids.extend(batch.edge_id.tolist())


@dataclasses.dataclass
class StepRecord:
    """What the state held, and what was scored, at one step."""

    day: int
    history_end: int
    history: list[int]
    scored: list[int]


def _score_and_check(steps, state: SpyState, data: dict, phase: str) -> list[StepRecord]:
    """Consume a val/test stream, checking the state at each scoring step."""
    events, code = data["events"], data["split_codes"][phase]
    records = []
    for step in steps:
        future = [d for d in state.days if d >= step.day]
        assert not future, f"day {step.day} scored with events from days {sorted(set(future))} in the state"
        assert bool((step.targets.day == step.day).all())
        assert bool((events.split[step.target_index] == code).all())
        assert len(state.days) == step.history_end
        records.append(StepRecord(step.day, step.history_end, list(state.edge_ids), step.target_index.tolist()))
    return records


@pytest.mark.parametrize("phase", ["val", "test"])
def test_state_holds_only_earlier_days_when_scoring(data, phase):
    state = SpyState()
    records = _score_and_check(stream.iter_days(data, phase, state), state, data, phase)
    assert records, "no steps were yielded"
    assert state.resets == 1


def test_check_catches_a_leaky_stream(data):
    def leaky(data, phase, state):
        # Wrong order on purpose: adds day d's events before day d is scored.
        for step in stream.iter_days(data, phase, state):
            state.update(step.targets)
            yield step

    state = SpyState()
    with pytest.raises(AssertionError, match="scored with events from days"):
        _score_and_check(leaky(data, "val", state), state, data, "val")


def test_same_day_train_events_are_not_in_state_for_val(data):
    state = SpyState()
    records = _score_and_check(stream.iter_days(data, "val", state), state, data, "val")
    day1 = next(r for r in records if r.day == 1)
    # Events 3 and 4 are train events on day 1; only day 0 may be in the state.
    assert day1.history == [0, 1, 2]
    assert day1.scored == [5]


@pytest.mark.parametrize("phase", ["val", "test"])
def test_every_event_scored_once_and_history_in_order(data, phase):
    state = SpyState()
    records = _score_and_check(stream.iter_days(data, phase, state), state, data, phase)
    code = data["split_codes"][phase]
    scored = [i for r in records for i in r.scored]
    expected = torch.nonzero(data["events"].split == code).flatten().tolist()
    assert sorted(scored) == expected and len(scored) == len(set(scored))
    for r in records:
        # History is the stored-order prefix: every earlier event, once each.
        assert r.history == list(range(len(r.history)))


def test_test_phase_history_includes_earlier_val_and_test_days(data):
    state = SpyState()
    records = _score_and_check(stream.iter_days(data, "test", state), state, data, "test")
    day4 = next(r for r in records if r.day == 4)
    # Day 3's val (6, 7) and test (8) events are in the state for day 4.
    assert day4.history == list(range(9))


def test_train_phase_uses_only_train_events(data):
    state = SpyState()
    steps = list(stream.iter_days(data, "train", state))
    train_idx = torch.nonzero(data["events"].split == TRAIN).flatten().tolist()
    assert len(steps) == 1
    step = steps[0]
    assert step.day is None and step.history_end is None
    assert state.edge_ids == train_idx
    assert step.target_index.tolist() == train_idx


def test_labels_are_not_exposed_to_the_model(data):
    names = {f.name for f in dataclasses.fields(stream.EventBatch)} | {
        f.name for f in dataclasses.fields(stream.DayStep)
    }
    assert not names & {"y", "label", "is_laundering", "split"}
    step = next(stream.iter_days(data, "val", SpyState()))
    assert not hasattr(step.targets, "y")


def test_unknown_phase_is_rejected(data):
    with pytest.raises(ValueError, match="unknown phase"):
        next(stream.iter_days(data, "holdout", SpyState()))


def test_load_events_checks_format_version(data, tmp_path):
    path = tmp_path / "events.pt"
    torch.save(data, path)
    assert stream.load_events(path)["events"].num_events == len(EVENTS)
    torch.save({**data, "format_version": 0}, path)
    with pytest.raises(ValueError, match="format_version"):
        stream.load_events(path)


@pytest.mark.parametrize("phase", ["val", "test"])
def test_exported_file_follows_causal_rule(temporal_outputs, phase):
    saved, _, _ = temporal_outputs
    state = SpyState()
    records = _score_and_check(stream.iter_days(saved, phase, state), state, saved, phase)
    code = saved["split_codes"][phase]
    assert len(records) == len(torch.unique(saved["events"].day[saved["events"].split == code]))
    for r in records:
        assert r.history_end == int(saved["day_ptr"][r.day])
