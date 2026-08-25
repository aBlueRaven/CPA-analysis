from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Callable, Optional

import numpy as np


from .cpbic_analysis import cpbic_analysis
from .csv_utils import load_numeric, read_header
from .paths import BATCH_RESULTS_DIR, ensure_dir
from .probability_density import (
    _assigned_full_segments,
    cpa_on_off_durations,
    cpa_state_occupancy_percentages,
    save_cpa_probability_density_plot,
)


from . import batch_analyze_qdots_base as _BASE_BATCH


_POWERLAW_SUMMARY_FIELDS = [
    "trace",
    "column_index",
    "n_states",
    "n_frames",
    "frame_time",
    "n_on_dwells",
    "n_off_dwells",
    "total_on",
    "total_off",
    "off_fraction",
    "median_on",
    "median_off",
    "mean_on",
    "mean_off",
]

_ON_OFF_DWELL_FIELDS = [
    "sample",
    "trace",
    "kind",
    "i_start",
    "i_end",
    "n_frames",
    "duration",
    "censored",
    "state_rank_sequence",
]

_PLOT_DATA_FIELDS = [
    "trace",
    "series",
    "source_column_index",
    "sample_index",
    "source_row_index",
    "time",
    "intensity",
    "is_change_point",
    "fit_segment_index",
    "fit_state_index",
    "fit_intensity",
    "bic_model_weight",
]


def _median_frame_time(time: np.ndarray) -> float:
    diffs = np.diff(np.asarray(time, dtype=float))
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return 1.0
    return float(np.median(diffs))


def _powerlaw_summary_row(
    dot_label: str,
    col_idx: int,
    Ns: int,
    trace_length: int,
    frame_time: float,
    change_points,
    Yem,
    Ng_best: int,
    Yi_struct,
    trace: np.ndarray,
) -> dict[str, float | int | str]:
    on_frames, off_frames = cpa_on_off_durations(
        trace_length=trace_length,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )
    on = np.asarray(on_frames, dtype=float) * frame_time
    off = np.asarray(off_frames, dtype=float) * frame_time
    total_on = float(np.sum(on))
    total_off = float(np.sum(off))
    total = total_on + total_off

    return {
        "trace": dot_label,
        "column_index": int(col_idx),
        "n_states": int(Ns),
        "n_frames": int(trace_length),
        "frame_time": float(frame_time),
        "n_on_dwells": int(on.size),
        "n_off_dwells": int(off.size),
        "total_on": total_on,
        "total_off": total_off,
        "off_fraction": total_off / total if total > 0.0 else np.nan,
        "median_on": float(np.median(on)) if on.size else np.nan,
        "median_off": float(np.median(off)) if off.size else np.nan,
        "mean_on": float(np.mean(on)) if on.size else np.nan,
        "mean_off": float(np.mean(off)) if off.size else np.nan,
    }


def _write_powerlaw_summary(path: str, rows: list[dict[str, float | int | str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_POWERLAW_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _dwell_rows(
    sample: str,
    dot_label: str,
    trace_length: int,
    frame_time: float,
    change_points,
    Yem,
    Ng_best: int,
    Yi_struct,
    trace: np.ndarray,
) -> list[dict[str, float | int | str | bool]]:
    full_segments, segment_states, state_means = _assigned_full_segments(
        trace_length=trace_length,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )
    sorted_states = sorted(state_means, key=state_means.get)
    state_rank = {state: rank for rank, state in enumerate(sorted_states)}
    off_state = sorted_states[0]

    state_rows = []
    current = None
    for (i_start, i_end), state in zip(full_segments, segment_states):
        if state is None:
            continue
        if current is not None and current["state"] == state and current["i_end"] + 1 == i_start:
            current["i_end"] = int(i_end)
            continue
        if current is not None:
            state_rows.append(_format_state_dwell(current, state_means, state_rank, off_state, trace_length, frame_time))
        current = {"state": int(state), "i_start": int(i_start), "i_end": int(i_end)}
    if current is not None:
        state_rows.append(_format_state_dwell(current, state_means, state_rank, off_state, trace_length, frame_time))

    on_off_rows = []
    current = None
    for row in state_rows:
        if current is not None and current["kind"] == row["kind"] and current["i_end"] + 1 == row["i_start"]:
            current["i_end"] = row["i_end"]
            current["state_ranks"].append(row["state_rank"])
            continue
        if current is not None:
            on_off_rows.append(_format_on_off_dwell(sample, dot_label, current, trace_length, frame_time))
        current = {
            "kind": row["kind"],
            "i_start": row["i_start"],
            "i_end": row["i_end"],
            "state_ranks": [row["state_rank"]],
        }
    if current is not None:
        on_off_rows.append(_format_on_off_dwell(sample, dot_label, current, trace_length, frame_time))

    return on_off_rows


def _format_state_dwell(dwell, state_means, state_rank, off_state, trace_length, frame_time):
    i_start = int(dwell["i_start"])
    i_end = int(dwell["i_end"])
    n_frames = i_end - i_start + 1
    state = int(dwell["state"])
    return {
        "kind": "off" if state == off_state else "on",
        "state": state,
        "state_rank": int(state_rank[state]),
        "i_start": i_start,
        "i_end": i_end,
        "n_frames": n_frames,
        "duration": float(n_frames * frame_time),
        "censored": bool(i_start == 0 or i_end == trace_length - 1),
    }


def _format_on_off_dwell(sample, dot_label, dwell, trace_length, frame_time):
    i_start = int(dwell["i_start"])
    i_end = int(dwell["i_end"])
    n_frames = i_end - i_start + 1
    state_ranks = [str(rank) for rank in dwell["state_ranks"]]
    return {
        "sample": sample,
        "trace": dot_label,
        "kind": dwell["kind"],
        "i_start": i_start,
        "i_end": i_end,
        "n_frames": n_frames,
        "duration": float(n_frames * frame_time),
        "censored": bool(i_start == 0 or i_end == trace_length - 1),
        "state_rank_sequence": ";".join(state_ranks),
    }


def _write_rows(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_data_rows(
    dot_label: str,
    series_name: str,
    col_idx: int,
    source_row_indices: np.ndarray,
    time: np.ndarray,
    trace: np.ndarray,
    change_points,
    Yem,
    Ng_best: int,
    Yi_struct,
    bic_model_weight: float | None = None,
) -> list[dict]:
    n_samples = len(trace)
    if len(time) != n_samples or len(source_row_indices) != n_samples:
        raise ValueError("Plot-data arrays must have the same length.")

    fit_segments = np.full(n_samples, -1, dtype=int)
    fit_states = np.full(n_samples, -1, dtype=int)
    fit_intensities = np.full(n_samples, np.nan, dtype=float)
    for segment_index, seg in enumerate(Yi_struct):
        idx_start = max(0, int(seg.idx_start))
        idx_end = min(n_samples - 1, int(seg.idx_end))
        if idx_end < idx_start:
            continue
        fit = Yem[Ng_best - 1][segment_index]
        fit_segments[idx_start:idx_end + 1] = segment_index
        fit_states[idx_start:idx_end + 1] = int(fit.state)
        fit_intensities[idx_start:idx_end + 1] = float(fit.intensity)

    valid_change_points = {
        int(cp) for cp in change_points if 0 <= int(cp) < n_samples
    }
    rows = []
    for sample_index in range(n_samples):
        has_fit = fit_segments[sample_index] >= 0
        rows.append(
            {
                "trace": dot_label,
                "series": series_name,
                "source_column_index": int(col_idx),
                "sample_index": sample_index,
                "source_row_index": int(source_row_indices[sample_index]),
                "time": float(time[sample_index]),
                "intensity": float(trace[sample_index]),
                "is_change_point": int(sample_index in valid_change_points),
                "fit_segment_index": int(fit_segments[sample_index]) if has_fit else "",
                "fit_state_index": int(fit_states[sample_index]) if has_fit else "",
                "fit_intensity": float(fit_intensities[sample_index]) if has_fit else "",
                "bic_model_weight": float(bic_model_weight) if bic_model_weight is not None else "",
            }
        )
    return rows


def run_batch(
    input_path: str,
    out_dir: Optional[str] = None,
    has_truth: bool = False,
    has_time: bool = True,
    use_em: bool = True,
    plots_dir: Optional[str] = None,
    show_plots: bool = False,
    max_dots_per_file: Optional[int] = None,
    no_header: bool = False,
    experimental: bool = True,
    show_bic_weight_in_plot: bool = False,
    analyze_probability_density: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    stop_cb: Optional[Callable[[], bool]] = None,
    plot_cb: Optional[Callable[[str], None]] = None,
):
    if out_dir is None:
        out_dir = BATCH_RESULTS_DIR
    out_dir = ensure_dir(out_dir)

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    run_root = ensure_dir(os.path.join(out_dir, base_name))
    plots_root = ensure_dir(os.path.join(run_root, "saved_plots") if plots_dir is None else plots_dir)
    csv_root = ensure_dir(os.path.join(run_root, "csv_data"))
    probability_density_root = ensure_dir(os.path.join(run_root, "probability_density")) if analyze_probability_density else None
    powerlaw_summary_path = os.path.join(run_root, f"summary_{base_name}.csv")
    on_off_dwells_path = os.path.join(run_root, f"dwells_{base_name}.csv")

    if no_header:
        headers = None
        data = load_numeric(input_path, skip_header=0)
    else:
        headers = read_header(input_path)
        data = load_numeric(input_path, skip_header=1)

    inferred_has_time = _BASE_BATCH._infer_has_time_column(headers, has_time, data)
    if inferred_has_time != has_time:
        print(
            "[batch] Numeric CSV header detected without an explicit time column; "
            "using row index as time."
        )
        has_time = inferred_has_time

    n_rows, n_cols = data.shape
    if n_cols == 0:
        raise ValueError(f"CSV '{input_path}' appears to have no data columns.")

    if has_time:
        time = data[:, 0]
        first_dot_col = 1
    else:
        time = np.arange(n_rows, dtype=float)
        first_dot_col = 0

    n_dot_cols = n_cols - first_dot_col
    if n_dot_cols <= 0:
        raise ValueError("No dot columns detected in experimental CSV.")

    total_dots = n_dot_cols if max_dots_per_file is None else min(n_dot_cols, max_dots_per_file)

    print(f"[batch] Input: {input_path}")
    print(f"[batch] Shape: {n_rows} x {n_cols}, time column: {has_time}")
    print(f"[batch] Dots to analyze: {total_dots}")

    summary = {
        "input_path": input_path,
        "out_dir": out_dir,
        "run_root": run_root,
        "total_dots": int(total_dots),
        "processed": 0,
        "saved": 0,
        "skipped": 0,
        "failed": 0,
        "stopped": False,
        "powerlaw_summary_path": powerlaw_summary_path,
        "on_off_dwells_path": on_off_dwells_path,
        "failures": [],
        "skipped_dots": [],
    }
    powerlaw_summary_rows = []
    on_off_dwell_rows = []

    for i in range(total_dots):
        if stop_cb is not None and stop_cb():
            print("[batch] Stop requested; aborting batch before dot", i + 1)
            summary["stopped"] = True
            break

        col_idx = first_dot_col + i
        dot_index = i + 1
        dot_label = f"dot_{dot_index}"

        trace_raw = data[:, col_idx]
        mask = np.isfinite(trace_raw)
        trace = trace_raw[mask]
        t = time[mask]
        source_row_indices = np.flatnonzero(mask)
        series_name = headers[col_idx] if headers and col_idx < len(headers) else dot_label

        print(f"[batch] Analyzing {dot_label} (column {col_idx}) ...")
        summary["processed"] += 1

        try:
            analysis_result = cpbic_analysis(
                trace,
                use_em=use_em,
                experimental=experimental,
                return_diagnostics=show_bic_weight_in_plot,
            )
            bic_model_weight = None
            if show_bic_weight_in_plot:
                Ns, state_params, change_points, Yem, Ng_best, Yi_struct, diagnostics = analysis_result
                bic_model_weight = diagnostics.get("bic_weight_half")
            else:
                Ns, state_params, change_points, Yem, Ng_best, Yi_struct = analysis_result

            try:
                occupancies = cpa_state_occupancy_percentages(
                    trace_length=len(trace),
                    change_points=change_points,
                    Yem=Yem,
                    Ng_best=Ng_best,
                    Yi_struct=Yi_struct,
                    trace=trace,
                )
                for state_rank, _mu, _frames, percent in occupancies:
                    print(f"[batch]   State {state_rank}: {percent:.2f}%")
            except ValueError as exc:
                print(f"[batch]   State occupancy unavailable for {dot_label}: {exc}")

            if Ns < 2:
                print(f"[batch]   Skipping {dot_label}: only {Ns} state(s) detected")
                summary["skipped"] += 1
                summary["skipped_dots"].append({"dot": dot_label, "reason": f"only {Ns} state(s) detected"})
            else:
                levels_path = os.path.join(csv_root, f"{dot_label}_levels.csv")
                cps_path = os.path.join(csv_root, f"{dot_label}_change_points.csv")
                plot_data_path = os.path.join(csv_root, f"{dot_label}_plot_data.csv")

                np.savetxt(levels_path, state_params, delimiter=",", header="mu,sigma,weight", comments="")
                cp_arr = np.asarray(change_points, dtype=int).reshape(-1, 1)
                np.savetxt(cps_path, cp_arr, delimiter=",", header="change_point_index", comments="")
                plot_data_rows = _plot_data_rows(
                    dot_label=dot_label,
                    series_name=series_name,
                    col_idx=col_idx,
                    source_row_indices=source_row_indices,
                    time=t,
                    trace=trace,
                    change_points=change_points,
                    Yem=Yem,
                    Ng_best=Ng_best,
                    Yi_struct=Yi_struct,
                    bic_model_weight=bic_model_weight,
                )
                _write_rows(plot_data_path, plot_data_rows, _PLOT_DATA_FIELDS)

                print(f"[batch]   Saved levels -> {levels_path}")
                print(f"[batch]   Saved change points -> {cps_path}")
                print(f"[batch]   Saved plot data -> {plot_data_path}")

                try:
                    frame_time = _median_frame_time(t)
                    powerlaw_summary_rows.append(
                        _powerlaw_summary_row(
                            dot_label=dot_label,
                            col_idx=col_idx,
                            Ns=Ns,
                            trace_length=len(trace),
                            frame_time=frame_time,
                            change_points=change_points,
                            Yem=Yem,
                            Ng_best=Ng_best,
                            Yi_struct=Yi_struct,
                            trace=trace,
                        )
                    )
                    dot_on_off_rows = _dwell_rows(
                        sample=base_name,
                        dot_label=dot_label,
                        trace_length=len(trace),
                        frame_time=frame_time,
                        change_points=change_points,
                        Yem=Yem,
                        Ng_best=Ng_best,
                        Yi_struct=Yi_struct,
                        trace=trace,
                    )
                    on_off_dwell_rows.extend(dot_on_off_rows)
                except ValueError as exc:
                    print(f"[batch]   Dwell export unavailable for {dot_label}: {exc}")

                plot_path = os.path.join(plots_root, f"{dot_label}.pdf")
                _BASE_BATCH._plot_experimental_dot(
                    time=t,
                    trace=trace,
                    dot_label=dot_label,
                    Ns=Ns,
                    state_parameters=state_params,
                    change_points=change_points,
                    Yem=Yem,
                    Ng_best=Ng_best,
                    Yi_struct=Yi_struct,
                    save_path=plot_path,
                    show=show_plots,
                    bic_model_weight=bic_model_weight,
                )
                if plot_cb is not None:
                    plot_cb(plot_path)

                if probability_density_root is not None:
                    density_path = os.path.join(probability_density_root, f"{dot_label}_probability_density.pdf")
                    try:
                        save_cpa_probability_density_plot(
                            trace_length=len(trace),
                            change_points=change_points,
                            Yem=Yem,
                            Ng_best=Ng_best,
                            Yi_struct=Yi_struct,
                            dot_label=dot_label,
                            save_path=density_path,
                            trace=trace,
                        )
                        print(f"[batch]   Saved probability density -> {density_path}")
                    except ValueError as exc:
                        print(f"[batch]   Skipping probability density for {dot_label}: {exc}")
                summary["saved"] += 1

        except Exception as exc:
            print(f"[batch]   ERROR analyzing {dot_label}: {exc}")
            summary["failed"] += 1
            summary["failures"].append({"dot": dot_label, "error": str(exc)})

        if progress_cb is not None:
            progress_cb(dot_index, total_dots)

        if stop_cb is not None and stop_cb():
            print("[batch] Stop requested; aborting batch after dot", dot_index)
            summary["stopped"] = True
            break

    _write_powerlaw_summary(powerlaw_summary_path, powerlaw_summary_rows)
    print(f"[batch] Saved power-law summary -> {powerlaw_summary_path}")
    _write_rows(on_off_dwells_path, on_off_dwell_rows, _ON_OFF_DWELL_FIELDS)
    print(f"[batch] Saved on/off dwell table -> {on_off_dwells_path}")

    print(
        "[batch] Summary: "
        f"processed={summary['processed']}/{summary['total_dots']}, "
        f"saved={summary['saved']}, skipped={summary['skipped']}, failed={summary['failed']}"
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Batch analyze experimental CSV of multiple quantum dot traces.")
    ap.add_argument("--csv", required=True, help="Path to experimental CSV file.")
    ap.add_argument("--out-dir", default=BATCH_RESULTS_DIR)
    ap.add_argument("--no-time", action="store_true", default=False)
    ap.add_argument("--no-header", action="store_true", default=False)
    ap.add_argument("--max-dots", type=int, default=None)
    ap.add_argument("--show-plots", action="store_true", default=False)
    ap.add_argument("--show-bic-weight-in-plot", action="store_true", default=False)
    ap.add_argument("--analyze-probability-density", action="store_true", default=False)
    args = ap.parse_args()

    result = run_batch(
        input_path=args.csv,
        out_dir=args.out_dir,
        has_time=not args.no_time,
        use_em=True,
        show_plots=args.show_plots,
        max_dots_per_file=args.max_dots,
        no_header=args.no_header,
        experimental=True,
        show_bic_weight_in_plot=args.show_bic_weight_in_plot,
        analyze_probability_density=args.analyze_probability_density,
    )
    if result["failed"]:
        sys.exit(1)
