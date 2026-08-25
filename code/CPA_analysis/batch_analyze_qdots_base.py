# batch_analyze_qdots.py
from __future__ import annotations

import os
import sys
import argparse
from typing import Optional, Callable

import numpy as np
import matplotlib.pyplot as plt

from .paths import BATCH_RESULTS_DIR, ensure_dir
from .cpbic_analysis import cpbic_analysis
from .csv_utils import load_numeric, read_header
from matplotlib.lines import Line2D


_TIME_COLUMN_NAMES = {"time", "t", "frame", "frames", "index", "[inch]", "inch"}


def _is_numeric_sequence_header(headers: list[str] | None) -> bool:
    if not headers:
        return False

    values = []
    for header in headers:
        try:
            value = float(str(header).strip())
        except ValueError:
            return False
        if not np.isfinite(value) or not np.isclose(value, round(value)):
            return False
        values.append(int(round(value)))

    arr = np.asarray(values, dtype=int)
    return bool(
        np.array_equal(arr, np.arange(len(arr), dtype=int))
        or np.array_equal(arr, np.arange(1, len(arr) + 1, dtype=int))
    )


def _first_column_looks_like_time(data: np.ndarray) -> bool:
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 1:
        return False

    first_col = data[:, 0]
    if not np.all(np.isfinite(first_col)):
        return False

    row_index = np.arange(first_col.size, dtype=float)
    if np.allclose(first_col, row_index):
        return True

    diffs = np.diff(first_col)
    return bool(np.all(diffs > 0) and np.isclose(np.std(diffs), 0.0))


def _infer_has_time_column(
    headers: list[str] | None,
    has_time: bool,
    data: np.ndarray | None = None,
) -> bool:
    if not has_time or not headers:
        return has_time

    first = str(headers[0]).strip().lower()
    if first in _TIME_COLUMN_NAMES:
        return True

    # Direct experimental CSV exports can use numeric dot labels (0,1,2,...)
    # without an explicit time column; TIFF-derived CSVs label the first column as time.
    if _is_numeric_sequence_header(headers):
        if data is not None and _first_column_looks_like_time(data):
            return True
        return False

    return has_time


def _palette(n: int) -> np.ndarray:
    base = np.array([
        [0.9290, 0.6940, 0.1250],
        [0.4940, 0.1840, 0.5560],
        [0.4660, 0.6740, 0.1880],
        [0.8500, 0.3250, 0.0980],
        [0.6350, 0.0780, 0.1840],
        [0.3010, 0.7450, 0.9330],
    ])
    if n <= base.shape[0]:
        return base[:n]
    reps = int(np.ceil(n / base.shape[0]))
    return np.vstack([base] * reps)[:n]


def _plot_experimental_dot(
    time: np.ndarray,
    trace: np.ndarray,
    dot_label: str,
    Ns: int,
    state_parameters: np.ndarray,
    change_points: list[int],
    Yem,
    Ng_best: int,
    Yi_struct,
    save_path: str | None,
    show: bool = False,
    bic_model_weight: float | None = None,
):
    """
    Experimental plot: trace + change points + fitted levels + histogram.
    Colors and legends are consistent with simulated analysis plots.
    """
  
    if Ns > 0:
        levels = state_parameters[:, 0]
        sigmas = state_parameters[:, 1]
        weights = state_parameters[:, 2]

        # --- sort by intensity ---
        order = np.argsort(levels)

        rank_of_state = np.empty(Ns, dtype=int)
        rank_of_state[order] = np.arange(Ns)

        base_colors = _palette(Ns)
        colors_by_state = base_colors[rank_of_state]

        state_labels = [
            f"Stan {rank + 1} ({levels[idx]:.1f})"
            for rank, idx in enumerate(order)
        ]
    else:
        levels = np.array([])
        sigmas = np.array([])
        weights = np.array([])
        base_colors = _palette(1)
        colors_by_state = base_colors.copy()
        order = np.arange(0)
        state_labels = []

    fig = plt.figure(figsize=(12, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.0])

    # ---- top: trace + overlays ----
    ax1 = fig.add_subplot(gs[0, 0])
    raw_line, = ax1.plot(time, trace, linewidth=1.0)

    if Ns > 0:
        for i, seg in enumerate(Yi_struct):
            idx_start = max(0, int(seg.idx_start))
            idx_end = min(len(time) - 1, int(seg.idx_end))
            if idx_end < idx_start:
                continue
            e = Yem[Ng_best - 1][i]
            state_idx = max(1, min(int(e.state), Ns))
            mu = float(e.intensity)
            tseg = time[idx_start:idx_end + 1]
            ax1.plot(
                tseg,
                np.full_like(tseg, mu, dtype=float),
                linewidth=2.5,
                color=colors_by_state[state_idx - 1],
            )

    cp_line = None
    if len(change_points) > 0:
        valid_cp = [cp for cp in change_points if 0 <= cp < len(time)]
        if valid_cp:
            cp_line, = ax1.plot(
                time[valid_cp],
                trace[valid_cp],
                "x",
                markersize=5,
                linewidth=1.0,
            )

   # ax1.set_title(f"{dot_label} — {Ns} State{'s' if Ns != 1 else ''}")
    ax1.set_xlabel("Czas (s)")
    ax1.set_ylabel("Intensywność (a.u.)")
    ax1.text(
        0.02, 0.95, "A",
        transform=ax1.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
        ha="left"
            )
    # Legend for top panel
    handles = [raw_line]
    labels = ["Przebieg"]

    if cp_line is not None:
        handles.append(cp_line)
        labels.append("Punkty zmiany")


    state_handles = []
    for rank, idx in enumerate(order):
        state_handles.append(
            Line2D([0], [0], color=base_colors[rank], linewidth=2.5)
        )
    handles.extend(state_handles)
    labels.extend(state_labels)

    ax1.legend(handles, labels, loc="upper right")

    # ---- bottom: histogram + Gaussian fits ----
    ax2 = fig.add_subplot(gs[1, 0])
    counts, edges = np.histogram(trace, bins=100, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bars = ax2.bar(
        centers,
        counts,
        width=(edges[1] - edges[0]),
        alpha=0.5,
        edgecolor="none",
    )

    gaussian_sum_line = None
    if Ns > 0:
        xvals = np.linspace(np.min(trace), np.max(trace), 1000)
        gaussian_sum = np.zeros_like(xvals)
        gaussian_curves = []
        for s in range(Ns):
            mu = levels[s]
            sd = max(sigmas[s], 1e-12)
            pk = weights[s]
            y = (pk / (np.sqrt(2 * np.pi) * sd)) * np.exp(-0.5 * ((xvals - mu) / sd) ** 2)
            gaussian_sum += y
            gaussian_curves.append((s, y))
        gaussian_sum_line, = ax2.plot(
            xvals,
            gaussian_sum,
            linewidth=5.0,
            color="gray",
            alpha=0.35,
            zorder=1,
        )
        for s, y in gaussian_curves:
            ax2.plot(xvals, y, linewidth=2.0, color=colors_by_state[s], zorder=2)

    #ax2.set_title("Intensity Histogram with Gaussian Fits")
    ax2.set_xlabel("Intensywność (a.u.)")
    ax2.set_ylabel("Gęstość prawdopodobieństwa")
    ax2.text(

        0.02, 0.95, "B",
        transform=ax2.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
        ha="left"
            )
    handles2 = [bars[0]]
    labels2 = ["Histogram"]

    
    state_handles2 = []
    for rank, idx in enumerate(order):
        state_handles2.append(
            Line2D([0], [0], color=base_colors[rank], linewidth=2.0)
        )
    handles2.extend(state_handles2)
    labels2.extend(state_labels)
    if gaussian_sum_line is not None:
        handles2.append(gaussian_sum_line)
        labels2.append("suma wszystkich stanów")
    if bic_model_weight is not None and np.isfinite(bic_model_weight):
        handles2.append(Line2D([0], [0], linestyle="none", marker="", color="none"))
        labels2.append(f"BIC model weight {bic_model_weight:.7f}")
    ax2.legend(handles2, labels2, loc="upper right")

    # ---- save / show ----
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[batch] Saved plot -> {save_path}")

    if show:
        plt.draw()
        plt.pause(0.001)
        plt.show()

    plt.close(fig)
    return save_path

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
    noise_scale: float = 1.0,
    sigma_floor: float = 0.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    stop_cb: Optional[Callable[[], bool]] = None,
    plot_cb: Optional[Callable[[str], None]] = None,
):
    """
    Batch-analyze an experimental CSV containing multiple dots.

    Parameters are kept compatible with main_gui.py.

    Layout:
        out_dir (or BATCH_RESULTS_DIR) /
            <basename_of_input_csv> /
                csv_data /
                    dot_1_levels.csv
                    dot_1_change_points.csv
                    ...
                saved_plots /
                    dot_1.pdf
                    ...
    """
    if out_dir is None:
        out_dir = BATCH_RESULTS_DIR
    out_dir = ensure_dir(out_dir)

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    run_root = ensure_dir(os.path.join(out_dir, base_name))

    # Allow an explicit plots_dir override (CLI use); GUI passes plots_dir=None.
    if plots_dir is None:
        plots_root = ensure_dir(os.path.join(run_root, "saved_plots"))
    else:
        plots_root = ensure_dir(plots_dir)

    csv_root = ensure_dir(os.path.join(run_root, "csv_data"))

    # ---- load data ----
    if no_header:
        headers = None
        data = load_numeric(input_path, skip_header=0)
    else:
        headers = read_header(input_path)
        data = load_numeric(input_path, skip_header=1)

    inferred_has_time = _infer_has_time_column(headers, has_time, data)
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
        "failures": [],
        "skipped_dots": [],
    }

    for i in range(total_dots):

        # Early exit if stop requested before starting next dot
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

        print(f"[batch] Analyzing {dot_label} (column {col_idx}) …")
        summary["processed"] += 1

        try:
            # cpbic_analysis should accept noise_scale & sigma_floor for experimental runs.
            Ns, state_params, change_points, Yem, Ng_best, Yi_struct = cpbic_analysis(
                trace,
                use_em=use_em,
                experimental=experimental,
                noise_scale=noise_scale,
                sigma_floor=sigma_floor,
            )
            # --- skip dots with fewer than 2 states ---
            if Ns < 2:
                print(f"[batch]   Skipping {dot_label}: only {Ns} state(s) detected")
                summary["skipped"] += 1
                summary["skipped_dots"].append({"dot": dot_label, "reason": f"only {Ns} state(s) detected"})
            else:

            # ---- save CSV data for this dot ----
                levels_path = os.path.join(csv_root, f"{dot_label}_levels.csv")
                cps_path = os.path.join(csv_root, f"{dot_label}_change_points.csv")

            # state_params columns: [mu, sigma, weight]
                np.savetxt(
                    levels_path,
                    state_params,
                    delimiter=",",
                    header="mu,sigma,weight",
                    comments="",
                    )
                cp_arr = np.asarray(change_points, dtype=int).reshape(-1, 1)
                np.savetxt(
                    cps_path,
                    cp_arr,
                    delimiter=",",
                    header="change_point_index",
                    comments="",
                )

                print(f"[batch]   Saved levels -> {levels_path}")
                print(f"[batch]   Saved change points -> {cps_path}")

                # ---- save plot ----
                plot_path = os.path.join(plots_root, f"{dot_label}.pdf")
                _plot_experimental_dot(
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
                )
                if plot_cb is not None:
                    plot_cb(plot_path)
                summary["saved"] += 1

        except Exception as exc:
            print(f"[batch]   ERROR analyzing {dot_label}: {exc}")
            summary["failed"] += 1
            summary["failures"].append({"dot": dot_label, "error": str(exc)})

        # progress callback from GUI
        if progress_cb is not None:
            progress_cb(dot_index, total_dots)
        
        # Check stop after updating progress
        if stop_cb is not None and stop_cb():
            print("[batch] Stop requested; aborting batch after dot", dot_index)
            summary["stopped"] = True
            break

    print(
        "[batch] Summary: "
        f"processed={summary['processed']}/{summary['total_dots']}, "
        f"saved={summary['saved']}, skipped={summary['skipped']}, failed={summary['failed']}"
    )
    return summary
# -------------- CLI --------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Batch analyze experimental CSV of multiple quantum dot traces."
    )
    ap.add_argument("--csv", required=True, help="Path to experimental CSV file.")
    ap.add_argument(
        "--out-dir",
        default=BATCH_RESULTS_DIR,
        help="Base output directory (default: BATCH_RESULTS_DIR from paths.py).",
    )
    ap.add_argument("--no-time", action="store_true", default=False,
                    help="CSV has no time column; use row index as time.")
    ap.add_argument("--no-header", action="store_true", default=False,
                    help="CSV has no header row.")
    ap.add_argument("--max-dots", type=int, default=None,
                    help="Maximum number of dot columns to analyze.")
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="Experimental noise σ multiplier.")
    ap.add_argument("--sigma-floor", type=float, default=0.0,
                    help="Experimental additive σ floor (intensity units).")
    ap.add_argument("--show-plots", action="store_true", default=False,
                    help="Show plots interactively as well as saving them.")

    args = ap.parse_args()

    summary = run_batch(
        input_path=args.csv,
        out_dir=args.out_dir,
        has_truth=False,
        has_time=not args.no_time,
        use_em=True,
        plots_dir=None,
        show_plots=args.show_plots,
        max_dots_per_file=args.max_dots,
        no_header=args.no_header,
        experimental=True,
        noise_scale=args.noise_scale,
        sigma_floor=args.sigma_floor,
        progress_cb=None,
    )
    if summary["failed"]:
        print("[batch] Failures:")
        for failure in summary["failures"]:
            print(f"  {failure['dot']}: {failure['error']}")
        sys.exit(1)
