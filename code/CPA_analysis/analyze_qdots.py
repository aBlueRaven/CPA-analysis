# analyze_qdots.py
from __future__ import annotations
import os, re, argparse, sys
from dataclasses import dataclass
from typing import Callable, List, Optional, Dict
import numpy as np
import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .benchmark_cp import benchmark_change_points, benchmark_state_levels
from .csv_utils import load_numeric, read_header
from .paths import SIM_CSV_DIR, SIM_RESULTS_DIR, SIM_BENCHMARK_DIR, ensure_dir
from .probability_density import cpa_state_occupancy_percentages, save_cpa_probability_density_plot
# ---------- Utilities ----------

@dataclass
class DotColumns:
    name: str
    obs_idx: int
    truth_idx: Optional[int]  # None if --has-truth is False

def _detect_dots_from_headers(headers: List[str], has_truth: bool, has_time: bool) -> List[DotColumns]:
    first_data_col = 1 if has_time else 0
    names = headers
    pattern = re.compile(r"^dot[_-]?(\d+)_(observed|truth)$", re.IGNORECASE)
    dots: Dict[int, Dict[str, int]] = {}

    for idx, name in enumerate(names[first_data_col:], start=first_data_col):
        m = pattern.match(name.strip())
        if m:
            di = int(m.group(1)); kind = m.group(2).lower()
            dots.setdefault(di, {})[kind] = idx

    dot_list: List[DotColumns] = []
    if dots:
        for di in sorted(dots.keys()):
            ent = dots[di]
            obs = ent.get("observed")
            tru = ent.get("truth") if has_truth else None
            if obs is not None:
                dot_list.append(DotColumns(name=f"dot_{di}", obs_idx=obs, truth_idx=tru))
        if dot_list:
            return dot_list

    obs_idxs = [i for i, n in enumerate(names[first_data_col:], start=first_data_col)
                if "_observed" in n.lower()]
    truth_map = {i: None for i in obs_idxs}
    if has_truth:
        for oi in obs_idxs:
            cand = names[oi].lower().replace("observed", "truth")
            truth_map[oi] = next((j for j, n in enumerate(names) if n.lower() == cand), None)
    if obs_idxs:
        return [DotColumns(name=names[oi], obs_idx=oi, truth_idx=truth_map[oi]) for oi in obs_idxs]

    return [DotColumns(name=names[i], obs_idx=i, truth_idx=None)
            for i in range(first_data_col, len(names))]

# ---------- Plotting helpers ----------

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

def _plot_one_dot(time: np.ndarray,
                  trace: np.ndarray,
                  truth: Optional[np.ndarray],
                  result: Dict,
                  dot_label: str,
                  save_dir: Optional[str],
                  show: bool):
  

    Ns = int(result["Ns"])
    state_parameters = result["state_parameters"]
    change_points = result["change_points"]
    Yi_struct = result["Yi"]
    Yem = result["Yem"]
    Ng_best = int(result["Ng_best"])

    if Ns > 0:
        levels = state_parameters[:, 0]
        sigmas = state_parameters[:, 1]
        weights = state_parameters[:, 2]

        # --- sort states by intensity (μ) ---
        order = np.argsort(levels)  # indices of states, ascending by μ

        # rank_of_state[j] = rank (0..Ns-1) of EM state j
        rank_of_state = np.empty(Ns, dtype=int)
        rank_of_state[order] = np.arange(Ns)

        # colors indexed by rank (0..Ns-1)
        base_colors = _palette(Ns)

        # colors_by_state[j] = color for EM state j
        colors_by_state = base_colors[rank_of_state]

        # legend labels in intensity order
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

    
    # Top: trace + overlays
    ax1 = fig.add_subplot(gs[0, 0])
    raw_line, = ax1.plot(time, trace, linewidth=1.0)
    truth_line = None
    if truth is not None:
        truth_line, = ax1.plot(time, truth, linewidth=1.0, label="True Intensity")

    #ax1.set_title(f"{dot_label} — {Ns} State{'s' if Ns != 1 else ''}")
    #ax1.set_xlabel("Time")
    #ax1.set_ylabel("Intensity")
    
    ax1.text(
        0.02, 0.95, "A",
        transform=ax1.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
        ha="left"
            )
    ax1.set_xlabel("Czas (a.u.)")
    
    ax1.set_ylabel("Intensywność (a.u.)")
    cp_line = None

    if Ns > 0:
        for i, seg in enumerate(Yi_struct):
            idx_start = max(0, int(seg.idx_start))
            idx_end   = min(len(time) - 1, int(seg.idx_end))
            if idx_end < idx_start:
                continue
            e = Yem[Ng_best - 1][i]
            state_idx = max(1, min(int(e.state), Ns))
            mu = float(e.intensity)
            tt = time[idx_start:idx_end + 1]
            ax1.plot(
                tt,
                np.full_like(tt, mu, float),
                linewidth=2.5,
                color=colors_by_state[state_idx - 1],
            )


    if change_points:
        valid_cp = [cp for cp in change_points if 0 <= cp < len(time)]
        if valid_cp:
            cp_line, = ax1.plot(
                time[valid_cp],
                trace[valid_cp],
                "x",
                markersize=5,
                linewidth=1.0,
            )

    # ---------- Build legend for top panel ----------
    handles = []
    labels = []

    handles.append(raw_line)
    labels.append("Przebieg")

    if truth_line is not None:
        handles.append(truth_line)
        labels.append("True Intensity")

    if cp_line is not None:
        handles.append(cp_line)
        labels.append("Punkty Zmiany")

    # Proxy lines for each state, in intensity order
    for rank, idx in enumerate(order):
        handles.append(
            Line2D([0], [0], color=base_colors[rank], linewidth=2.5)
        )
    labels.extend(state_labels)

    ax1.legend(handles=handles, labels=labels, loc="upper right")

    # Bottom: histogram + Gaussian fits
    ax2 = fig.add_subplot(gs[1, 0])
    counts, edges = np.histogram(trace, bins=100, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist_container = ax2.bar(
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
            y = (pk / (np.sqrt(2 * np.pi) * sd)) * np.exp(
                -0.5 * ((xvals - mu) / sd) ** 2
            )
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
    #ax2.set_xlabel("Intensity")
    #ax2.set_ylabel("Probability Density")
   
    ax2.text(

        0.02, 0.95, "B",
        transform=ax2.transAxes,
        fontsize=18,
        fontweight="bold",
        va="top",
        ha="left"
            )

    ax2.set_xlabel("Intensywność (a.u.)")
    ax2.set_ylabel(" Gęstość prawdopodobieństwa")
    # ---------- Build legend for bottom panel ----------
    handles2 = [hist_container]
    labels2 = ["Histogram"]

    # Proxy lines in intensity order again
    for rank, idx in enumerate(order):
        handles2.append(
            Line2D([0], [0], color=base_colors[rank], linewidth=2.0)
        )
    labels2.extend(state_labels)
    if gaussian_sum_line is not None:
        handles2.append(gaussian_sum_line)
        labels2.append("suma wszystkich stanów")

    ax2.legend(handles=handles2, labels=labels2, loc="upper right")
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, f"{dot_label}.pdf")
        fig.savefig(out_path, dpi=150)
        print(f"  Saved plot -> {out_path}")
    if show:
        # Try to ensure draw on some backends
        plt.draw(); plt.pause(0.001); plt.show()
    plt.close(fig)
    return out_path if save_dir is not None else None


# ------ saving benchmarks as csv files --------- 
def _save_cp_benchmark_csv(out_dir: str,
                           base_name: str,
                           dot_name: str,
                           cp_bench: dict):
    """
    Save CP benchmark summary as a one-row CSV.
    """
    filename = f"{base_name}_{dot_name}_cp_benchmark.csv"
    path = os.path.join(out_dir, filename)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dot_name",
            "tolerance_frames",
            "n_true_cps",
            "n_detected_cps",
            "TP",
            "FP",
            "FN",
            "precision",
            "recall",
            "F1",
        ])
        w.writerow([
            dot_name,
            cp_bench.get("tolerance", 0),
            len(cp_bench.get("true_cps", [])),
            len(cp_bench.get("detected_cps", [])),
            cp_bench.get("tp", 0),
            cp_bench.get("fp", 0),
            cp_bench.get("fn", 0),
            f"{cp_bench.get('precision', 0.0):.6f}",
            f"{cp_bench.get('recall', 0.0):.6f}",
            f"{cp_bench.get('f1', 0.0):.6f}",
        ])
    print(f"  Saved CP benchmark CSV -> {path}")


def _save_state_benchmark_csv(out_dir: str,
                              base_name: str,
                              dot_name: str,
                              state_bench: dict):
    """
    Save state-level benchmark as CSV, one row per level, plus a mean-error row.
    """
    filename = f"{base_name}_{dot_name}_state_benchmark.csv"
    path = os.path.join(out_dir, filename)

    truth_levels = state_bench.get("truth_levels", [])
    det_levels = state_bench.get("detected_levels_used", [])
    errors = state_bench.get("level_errors_pct", [])
    mean_err = state_bench.get("mean_abs_error_pct", 0.0)
    too_few = state_bench.get("too_few_states", False)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dot_name",
            "level_index",
            "truth_level",
            "detected_level",
            "error_pct",
        ])

        if too_few:
            # No detailed per-level comparison possible
            w.writerow([dot_name, "WARNING_TOO_FEW_STATES", "", "", ""])
        else:
            for idx, (mu_t, mu_d, err) in enumerate(zip(truth_levels, det_levels, errors), start=1):
                w.writerow([
                    dot_name,
                    idx,
                    f"{mu_t:.6f}",
                    f"{mu_d:.6f}",
                    f"{float(err):.3f}",
                ])

            # Add summary row
            w.writerow([
                dot_name,
                "mean_abs_error",
                "",
                "",
                f"{float(mean_err):.3f}",
            ])

    print(f"  Saved state benchmark CSV -> {path}")
# ---------- Main routine ----------

def analyze_qdots(csv_path: str,
                  has_truth: bool = True,
                  has_time: bool = True,
                  use_em: bool = True,
                  max_dots: Optional[int] = None,
                  force_obs_col: Optional[str] = None,
                  force_truth_col: Optional[str] = None,
                  save_dir: Optional[str] = None, 
                  run_benchmarks: bool = False,
                  show_plots: bool = True,
                  cp_tolerance: int = 0,
                  save_benchmarks: bool = False,
                  save_plots: bool = True,
                  analyze_probability_density: bool = False,
                  progress_cb: Optional[Callable[[int, int], None]] = None,
                  stop_cb: Optional[Callable[[], bool]] = None,
                  plot_cb: Optional[Callable[[str], None]] = None):
        
    # Defer import to avoid any circular init issues
    from .cpbic_analysis import cpbic_analysis as _run_cpa

    headers = read_header(csv_path)
    data = load_numeric(csv_path)

    if force_obs_col is not None:
        try:
            obs_idx = headers.index(force_obs_col)
        except ValueError:
            raise ValueError(f"Column '{force_obs_col}' not found in CSV header.")
        truth_idx = None
        if has_truth and force_truth_col is not None:
            try:
                truth_idx = headers.index(force_truth_col)
            except ValueError:
                raise ValueError(f"Column '{force_truth_col}' not found in CSV header.")
        dots = [DotColumns(name=force_obs_col, obs_idx=obs_idx, truth_idx=truth_idx)]
    else:
        dots = _detect_dots_from_headers(headers, has_truth=has_truth, has_time=has_time)

    if max_dots is not None:
        dots = dots[:max_dots]

    time_full = data[:, 0] if has_time else np.arange(data.shape[0])
    

    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    if save_plots and save_dir is None:
        # e.g. data/analyzed/analyzed_simulated/simulated_results/<csv_name>/
        save_dir = ensure_dir(os.path.join(SIM_RESULTS_DIR, base_name))
    elif not save_plots:
        save_dir = None

    probability_density_dir = None
    if analyze_probability_density:
        density_root = save_dir if save_dir is not None else ensure_dir(os.path.join(SIM_RESULTS_DIR, base_name))
        probability_density_dir = ensure_dir(os.path.join(density_root, "probability_density"))

    # Decide benchmark output directory (if saving enabled)
    bench_dir = None
    if save_benchmarks and run_benchmarks:
        # e.g. data/analyzed/analyzed_simulated/benchmarks/<csv_name>/
        bench_dir = ensure_dir(os.path.join(SIM_BENCHMARK_DIR, base_name))


    print(f"filename = {os.path.basename(csv_path)}")
    print(tuple(data.shape))
    print("shape of uploaded csv file")
    print(f"Detected {len(dots)} dot(s).")

    summary = {
        "total_dots": len(dots),
        "processed": 0,
        "succeeded": 0,
        "failed": 0,
        "stopped": False,
        "failures": [],
    }
    results = []
    for idx, dot in enumerate(dots, start=1):
        if stop_cb is not None and stop_cb():
            print(f"Stop requested; aborting before Quantum Dot #{idx} ({dot.name}).")
            summary["stopped"] = True
            break

        print(f"\nAnalyzing Quantum Dot #{idx} ({dot.name})…")
        summary["processed"] += 1
        trace_raw = data[:, dot.obs_idx]
        mask = np.isfinite(trace_raw)
        trace = trace_raw[mask]
        time = time_full[mask]
        truth = None
        if has_truth and dot.truth_idx is not None and dot.truth_idx < data.shape[1]:
            truth_raw = data[:, dot.truth_idx]
            truth = truth_raw[mask]

        try:
            Ns, state_parameters, change_points, Yem, Ng_best, Yi_struct = _run_cpa(trace, use_em=use_em)
            res = {
                "name": dot.name,
                "Ns": Ns,
                "state_parameters": state_parameters,
                "change_points": change_points,
                "Ng_best": Ng_best,
                "Yem": Yem,
                "Yi": Yi_struct,
            }
            results.append(res)

            print(f"  Ns={Ns}, Ng_best={Ng_best}, #CP={len(change_points)}")
            if Ns > 0:
                means = " ".join(f"{v:.4e}" for v in state_parameters[:, 0])
                print(f"  state means: {means}")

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
                    print(f"  State {state_rank}: {percent:.2f}%")
            except ValueError as exc:
                print(f"  State occupancy unavailable for {dot.name}: {exc}")

            # ---------- Benchmark(s) – only if explicitly requested ----------
            if run_benchmarks and has_truth and (truth is not None):

                tol = max(0, int(cp_tolerance))

                # Benchmark #1: change-point detection
                cp_bench_obj = benchmark_change_points(
                    detected_cps=change_points,
                    truth_trace=truth,
                    tolerance=tol,
                )
                cp_bench = cp_bench_obj.as_dict()   # dict for saving / GUI

                print("\n  [Benchmark #1 — change points]")
                print(f"    tolerance      : ±{cp_bench_obj.tolerance} frame(s)")
                print(f"    # true CPs     : {len(cp_bench_obj.true_cps)}")
                print(f"    # detected CPs : {len(cp_bench_obj.detected_cps)}")
                print(f"    TP={cp_bench_obj.tp}, FP={cp_bench_obj.fp}, FN={cp_bench_obj.fn}")
                print(f"    precision={cp_bench_obj.precision:.3f}, "
                      f"recall={cp_bench_obj.recall:.3f}, F1={cp_bench_obj.f1:.3f}")

                res["cp_benchmark"] = cp_bench   # store dict in results

                # Benchmark #2: state levels vs truth
                state_bench_obj = benchmark_state_levels(
                    state_parameters=state_parameters,
                    truth_trace=truth,
                )
                state_bench = state_bench_obj.as_dict()  # dict for saving / GUI

                print("\n  [Benchmark #2 — state intensities]")
                print(f"    truth levels (n={state_bench_obj.n_truth}): {state_bench_obj.truth_levels}")
                print(f"    detected states total: {state_bench_obj.n_detected_total}")
                if state_bench_obj.too_few_states:
                    print("    WARNING: fewer detected states than truth; "
                          "state-level benchmark not fully evaluated.")
                else:
                    print(f"    used detected states: {state_bench_obj.detected_levels_used}")
                    print(f"    per-level errors [%]: {state_bench_obj.level_errors_pct}")
                    print(f"    mean abs error [%]  : {state_bench_obj.mean_abs_error_pct:.3f}")

                res["state_benchmark"] = state_bench

                # --- Optional saving to CSV ---
                if bench_dir is not None:
                    safe_dot = dot.name.replace(" ", "_")
                    _save_cp_benchmark_csv(bench_dir, base_name, safe_dot, cp_bench)
                    _save_state_benchmark_csv(bench_dir, base_name, safe_dot, state_bench)

            plot_path = _plot_one_dot(
                time=time, trace=trace, truth=truth,
                result=res, dot_label=dot.name,
                save_dir=save_dir, show=show_plots,
            )
            if plot_path is not None and plot_cb is not None:
                plot_cb(plot_path)

            if probability_density_dir is not None:
                safe_dot = dot.name.replace(" ", "_")
                density_path = os.path.join(probability_density_dir, f"{safe_dot}_probability_density.pdf")
                try:
                    save_cpa_probability_density_plot(
                        trace_length=len(trace),
                        change_points=change_points,
                        Yem=Yem,
                        Ng_best=Ng_best,
                        Yi_struct=Yi_struct,
                        dot_label=dot.name,
                        save_path=density_path,
                        trace=trace,
                    )
                    print(f"  Saved probability density -> {density_path}")
                except ValueError as exc:
                    print(f"  Skipping probability density for {dot.name}: {exc}")
            summary["succeeded"] += 1
        except Exception as e:
            print(f"  Error analyzing {dot.name}: {e}")
            summary["failed"] += 1
            summary["failures"].append({"dot": dot.name, "error": str(e)})
            results.append(None)

        if progress_cb is not None:
            progress_cb(idx, len(dots))

        if stop_cb is not None and stop_cb():
            print(f"Stop requested; aborting after Quantum Dot #{idx} ({dot.name}).")
            summary["stopped"] = True
            break

    print(
        "Analysis summary: "
        f"succeeded={summary['succeeded']}, failed={summary['failed']}, total={summary['total_dots']}"
    )
    return {"headers": headers, "time": time_full, "results": results, "summary": summary}

# ---------- CLI ----------


if __name__ == "__main__":
    filename = "trace_data_with_true_value.csv"
    default_csv = os.path.join(SIM_CSV_DIR, filename)

    p = argparse.ArgumentParser(
        description="Analyze all quantum dot traces in a CSV and plot results."
    )
    p.add_argument("--csv", default=default_csv)
    p.add_argument("--has-truth", action="store_true", default=True)
    p.add_argument("--no-truth", dest="has_truth", action="store_false")
    p.add_argument("--has-time", action="store_true", default=True)
    p.add_argument("--no-time", dest="has_time", action="store_false")
    p.add_argument("--max-dots", type=int, default=None)
    p.add_argument("--obs-col", default=None)
    p.add_argument("--truth-col", default=None)
    p.add_argument("--save-dir", default=None,
                   help="Save per-dot plots as PDFs to this folder")
    p.add_argument("--no-save-plots", dest="save_plots", action="store_false",
                   help="Do not save per-dot plot PDFs")
    p.add_argument("--no-show", dest="show_plots", action="store_false")
    p.add_argument("--run-benchmarks", action="store_true", default=False,
                   help="Run benchmark tests (requires truth columns)")
    p.add_argument("--cp-tolerance", type=int, default=0,
                   help="CP matching tolerance in frames (|d - t| <= tol)")
    p.add_argument("--save-benchmarks", action="store_true", default=False,
                   help="Save benchmark results as CSVs in a 'benchmarks' folder")
    p.add_argument("--analyze-probability-density", action="store_true", default=False,
                   help="Save CPA on/off probability density plots using frame durations")

    args = p.parse_args()

    result_bundle = analyze_qdots(
        csv_path=args.csv,
        has_truth=args.has_truth,
        has_time=args.has_time,
        use_em=True,
        max_dots=args.max_dots,
        force_obs_col=args.obs_col,
        force_truth_col=args.truth_col,
        save_dir=args.save_dir,
        show_plots=args.show_plots,
        run_benchmarks=args.run_benchmarks,
        cp_tolerance=args.cp_tolerance,
        save_benchmarks=args.save_benchmarks,
        save_plots=args.save_plots,
        analyze_probability_density=args.analyze_probability_density,
        progress_cb=None,
        stop_cb=None,
    )
    summary = result_bundle.get("summary", {})
    if summary.get("failed", 0):
        print("Analysis failures:")
        for failure in summary.get("failures", []):
            print(f"  {failure['dot']}: {failure['error']}")
        sys.exit(1)
