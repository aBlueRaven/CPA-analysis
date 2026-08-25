from __future__ import annotations

import os
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np


def _entry_for_segment(Yem: Any, Ng_best: int, segment_index: int):
    try:
        return Yem[Ng_best - 1][segment_index]
    except Exception:
        return Yem[segment_index][Ng_best - 1]


def _weighted_density(durations: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(durations, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    x, counts = np.unique(values, return_counts=True)
    total = float(values.size)

    if x.size == 1:
        widths = np.array([1.0], dtype=float)
    elif x.size == 2:
        widths = np.full(2, x[1] - x[0], dtype=float)
    else:
        widths = np.empty_like(x, dtype=float)
        widths[0] = x[1] - x[0]
        widths[-1] = x[-1] - x[-2]
        widths[1:-1] = 0.5 * (x[2:] - x[:-2])

    valid = np.isfinite(widths) & (widths > 0)
    return x[valid], counts[valid].astype(float) / (total * widths[valid])


def _full_segments(trace_length: int, change_points: Sequence[int]) -> list[tuple[int, int]]:
    cps = [int(cp) for cp in change_points]
    segments: list[tuple[int, int]] = []
    start = 0
    for cp in cps:
        segments.append((start, cp))
        start = cp + 1
    segments.append((start, int(trace_length) - 1))
    return segments


def _assigned_full_segments(
    trace_length: int,
    change_points: Sequence[int],
    Yem: Any,
    Ng_best: int,
    Yi_struct: Sequence[Any],
    trace: Sequence[float] | None = None,
) -> tuple[list[tuple[int, int]], list[int | None], dict[int, float]]:
    full_segments = _full_segments(trace_length, change_points)
    state_means: dict[int, float] = {}
    segment_classes: list[int | None] = [None] * len(full_segments)

    for i in range(len(Yi_struct)):
        entry = _entry_for_segment(Yem, Ng_best, i)
        state = int(entry.state)
        state_means.setdefault(state, float(entry.intensity))

        yi_start = int(Yi_struct[i].idx_start)
        yi_end = int(Yi_struct[i].idx_end)
        for j, (full_start, full_end) in enumerate(full_segments):
            if full_start <= yi_start and yi_end <= full_end:
                segment_classes[j] = state
                break

    missing = [i for i, state in enumerate(segment_classes) if state is None]
    if missing:
        if trace is None:
            raise ValueError(
                "CPA dropped at least one short segment after edge trimming, "
                "and no raw trace was provided for fallback assignment."
            )
        arr = np.asarray(trace, dtype=float).ravel()
        labels = np.asarray(list(state_means.keys()), dtype=int)
        means = np.asarray([state_means[int(label)] for label in labels], dtype=float)
        for i in missing:
            idx_start, idx_end = full_segments[i]
            segment = arr[max(0, idx_start):min(arr.size, idx_end + 1)]
            segment = segment[np.isfinite(segment)]
            if segment.size == 0:
                raise ValueError("Dropped segment has no finite samples.")
            segment_mean = float(np.mean(segment))
            segment_classes[i] = int(labels[int(np.argmin(np.abs(means - segment_mean)))])

    return full_segments, segment_classes, state_means


def cpa_state_occupancy_percentages(
    trace_length: int,
    change_points: Sequence[int],
    Yem: Any,
    Ng_best: int,
    Yi_struct: Sequence[Any],
    trace: Sequence[float] | None = None,
) -> list[tuple[int, float, int, float]]:
    full_segments, segment_classes, state_means = _assigned_full_segments(
        trace_length=trace_length,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )

    frames_by_state = {state: 0 for state in state_means}
    for (idx_start, idx_end), state in zip(full_segments, segment_classes):
        if state is None:
            continue
        duration = int(idx_end) - int(idx_start) + 1
        if duration > 0:
            frames_by_state[state] = frames_by_state.get(state, 0) + duration

    total_frames = float(sum(frames_by_state.values()))
    if total_frames <= 0.0:
        return []

    sorted_states = sorted(state_means, key=state_means.get)
    return [
        (rank, float(state_means[state]), int(frames_by_state.get(state, 0)), 100.0 * frames_by_state.get(state, 0) / total_frames)
        for rank, state in enumerate(sorted_states, start=1)
    ]


def cpa_state_segment_lengths(
    trace_length: int,
    change_points: Sequence[int],
    Yem: Any,
    Ng_best: int,
    Yi_struct: Sequence[Any],
    trace: Sequence[float] | None = None,
) -> dict[str, list[int]]:
    """Return full CPA segment durations grouped by selected EM state.

    Keys are zero-based and sorted by state intensity, for example
    ``segment_state_0`` for the lowest-intensity state.
    """
    full_segments, segment_classes, state_means = _assigned_full_segments(
        trace_length=trace_length,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )

    sorted_states = sorted(state_means, key=state_means.get)
    key_by_state = {state: f"segment_state_{rank}" for rank, state in enumerate(sorted_states)}
    lengths_by_state = {key: [] for key in key_by_state.values()}

    for (idx_start, idx_end), state in zip(full_segments, segment_classes):
        if state is None:
            continue
        duration = int(idx_end) - int(idx_start) + 1
        if duration > 0:
            lengths_by_state[key_by_state[state]].append(duration)

    return lengths_by_state


def cpa_on_off_durations(
    trace_length: int,
    change_points: Sequence[int],
    Yem: Any,
    Ng_best: int,
    Yi_struct: Sequence[Any],
    trace: Sequence[float] | None = None,
) -> tuple[list[int], list[int]]:
    full_segments, segment_classes, state_means = _assigned_full_segments(
        trace_length=trace_length,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )

    if len(state_means) < 2:
        raise ValueError("Cannot build probability density: fewer than two CPA states were assigned.")

    off_state = min(state_means, key=state_means.get)

    on_durations: list[int] = []
    off_durations: list[int] = []
    current_is_on: bool | None = None
    current_duration = 0

    for (idx_start, idx_end), state in zip(full_segments, segment_classes):
        if state is None:
            continue
        duration = int(idx_end) - int(idx_start) + 1
        if duration <= 0:
            continue

        is_on = state != off_state
        if current_is_on is None:
            current_is_on = is_on
            current_duration = duration
            continue

        if is_on == current_is_on:
            current_duration += duration
        else:
            if current_is_on:
                on_durations.append(current_duration)
            else:
                off_durations.append(current_duration)
            current_is_on = is_on
            current_duration = duration

    if current_is_on is not None and current_duration > 0:
        if current_is_on:
            on_durations.append(current_duration)
        else:
            off_durations.append(current_duration)

    return on_durations, off_durations


def save_probability_density_plot(
    on_durations: Sequence[int],
    off_durations: Sequence[int],
    dot_label: str,
    save_path: str | None,
    show: bool = False,
) -> str | None:
    on_x, on_y = _weighted_density(on_durations)
    off_x, off_y = _weighted_density(off_durations)

    fig, (ax_on, ax_off) = plt.subplots(2, 1, figsize=(7, 8), constrained_layout=True)

    if on_x.size:
        ax_on.loglog(on_x, on_y, "o", markersize=4, label="P(t_on)")
    if off_x.size:
        ax_off.loglog(off_x, off_y, "o", markersize=4, markerfacecolor="none", label="P(t_off)")

    ax_on.set_title(f"{dot_label} CPA on-time probability density")
    ax_off.set_title(f"{dot_label} CPA off-time probability density")

    for label, ax in (("A", ax_on), ("B", ax_off)):
        ax.set_xlabel("Duration (frames)")
        ax.set_ylabel("Probability density (1/frame)")
        ax.text(
            0.02,
            0.95,
            label,
            transform=ax.transAxes,
            fontsize=18,
            fontweight="bold",
            va="top",
            ha="left",
        )
        ax.legend(loc="best")
        ax.grid(True, which="both", alpha=0.25)

    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fig.savefig(save_path, dpi=150)

    if show:
        plt.draw()
        plt.pause(0.001)
        plt.show()

    plt.close(fig)
    return save_path


def save_cpa_probability_density_plot(
    trace_length: int,
    change_points: Sequence[int],
    Yem: Any,
    Ng_best: int,
    Yi_struct: Sequence[Any],
    dot_label: str,
    save_path: str | None,
    trace: Sequence[float] | None = None,
    show: bool = False,
) -> str | None:
    on_durations, off_durations = cpa_on_off_durations(
        trace_length=trace_length,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )
    return save_probability_density_plot(on_durations, off_durations, dot_label, save_path, show=show)
