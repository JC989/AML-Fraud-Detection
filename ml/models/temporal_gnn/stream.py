"""Day-by-day event stream for TemporalGINE.

Implements the causal day rule outlined in the CONTRACTS.md.
The model sees only events from earlier days when scoring a day d. 
It never sees validation or test events, 
and it sees all train events before scoring the train graph in one step.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal, Protocol

import torch
from torch import Tensor

# Must match FORMAT_VERSION in ml/pipeline/03b_to_temporal.py.
SUPPORTED_FORMAT_VERSION = 2
Phase = Literal["train", "val", "test"]


@dataclass(frozen=True)
class EventBatch:
    """Events passed to the model. Labels are left out on purpose."""

    src: Tensor
    dst: Tensor
    t: Tensor
    msg: Tensor
    edge_id: Tensor
    day: Tensor

    def __len__(self) -> int:
        return int(self.src.numel())


class DayState(Protocol):
    """State interface the stream drives; implemented by the model."""

    def reset(self) -> None: ...

    def update(self, batch: EventBatch) -> None: ...


@dataclass(frozen=True)
class DayStep:
    """One scoring step.

    ``day`` and ``history_end`` are None in the train phase, which scores the
    full train graph in one step. Otherwise the state holds exactly the events
    at positions ``[0, history_end)``.
    """

    day: int | None
    history_end: int | None
    targets: EventBatch
    # Positions in the event file, for looking up labels and edge IDs.
    target_index: Tensor


def load_events(path: Path) -> dict:
    """Load the file written by 03b_to_temporal.py and check its format."""
    # weights_only=False is required for TemporalData; load trusted files only.
    data = torch.load(path, map_location="cpu", weights_only=False)
    version = data.get("format_version")
    if version != SUPPORTED_FORMAT_VERSION:
        raise ValueError(
            f"{path}: format_version {version}, expected {SUPPORTED_FORMAT_VERSION}; rerun 03b_to_temporal.py"
        )
    if int(data["day_ptr"][-1]) != data["events"].num_events:
        raise ValueError(f"{path}: day_ptr does not cover every event")
    return data


def _take(events, index: Tensor | slice) -> EventBatch:
    return EventBatch(
        src=events.src[index], dst=events.dst[index], t=events.t[index],
        msg=events.msg[index], edge_id=events.edge_id[index], day=events.day[index],
    )


def iter_days(data: dict, phase: Phase, state: DayState) -> Iterator[DayStep]:
    """Yield scoring steps for one phase and update ``state`` between them.

    val/test: one step per day d with events in that split. While the step is
    being scored, the state holds every event (all splits) from days before d.
    Day d is added to the state only when the next step is requested.

    train: the state receives every train event, then one step scores all train
    events (full train graph, docs/CONTRACTS.md section 4). Validation and test
    events never enter the state.
    """
    codes = data["split_codes"]
    if phase not in codes:
        raise ValueError(f"unknown phase {phase!r}; expected one of {sorted(codes)}")
    events, day_ptr = data["events"], data["day_ptr"]
    code = codes[phase]
    num_days = len(day_ptr) - 1
    state.reset()

    if phase == "train":
        # Fed one day at a time to keep batches small; all of it precedes the yield.
        for d in range(num_days):
            start, end = int(day_ptr[d]), int(day_ptr[d + 1])
            idx = start + torch.nonzero(events.split[start:end] == code).flatten()
            if len(idx):
                state.update(_take(events, idx))
        target_index = torch.nonzero(events.split == code).flatten()
        if len(target_index):
            yield DayStep(day=None, history_end=None, targets=_take(events, target_index), target_index=target_index)
        return

    scored_days = events.day[events.split == code]
    if not len(scored_days):
        return
    last_day = int(scored_days.max())
    for d in range(last_day + 1):
        start, end = int(day_ptr[d]), int(day_ptr[d + 1])
        if start == end:
            continue
        idx = start + torch.nonzero(events.split[start:end] == code).flatten()
        if len(idx):
            yield DayStep(day=d, history_end=start, targets=_take(events, idx), target_index=idx)
        # Runs only after the consumer has finished with day d.
        if d < last_day:
            state.update(_take(events, slice(start, end)))
