from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from typing import Callable, Optional

import numpy as np


THIS_DIR = os.path.dirname(os.path.abspath(__file__))

from cpbic_analysis import cpbic_analysis
from csv_utils import load_numeric, read_header
from paths import BATCH_RESULTS_DIR, ensure_dir
from probability_density import cpa_state_occupancy_percentages, save_cpa_probability_density_plot


def _load_batch_helpers():
    path = os.path.join(THIS_DIR, "batch_analyze_qdots_base.py")
    spec = importlib.util.spec_from_file_location("_base_batch_analyze_qdots", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load old batch helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BASE_BATCH = _load_batch_helpers()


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
        "failures": [],
        "skipped_dots": [],
    }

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

                np.savetxt(levels_path, state_params, delimiter=",", header="mu,sigma,weight", comments="")
                cp_arr = np.asarray(change_points, dtype=int).reshape(-1, 1)
                np.savetxt(cps_path, cp_arr, delimiter=",", header="change_point_index", comments="")

                print(f"[batch]   Saved levels -> {levels_path}")
                print(f"[batch]   Saved change points -> {cps_path}")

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
