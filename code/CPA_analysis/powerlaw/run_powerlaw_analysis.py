from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import powerlaw_dwells as pw


REQUIRED_DWELL_COLUMNS = {"trace", "kind", "duration", "censored", "i_end", "n_frames"}
SUMMARY_COLUMNS_FOR_PLOTS = ["off_fraction", "median_on", "median_off"]


def analyze_gui_powerlaw_runs(
    inputs: Iterable[str | os.PathLike],
    *,
    sample_names: Iterable[str] | None = None,
    output_dir: str | os.PathLike = "powerlaw_results",
    t_min_on: float = 12.0,
    t_min_off: float = 15.0,
    grid: Iterable[float] | None = None,
    min_k: int = 20,
    n_boot_grid: int = 300,
    n_sim: int = 300,
    drop_single_dwell_traces: bool = True,
    make_plots: bool = True,
    frame_time: float | None = None,
) -> dict[str, object]:
    """Run the CS/CSS notebook-style power-law analysis from regular Python.

    Each input may be either a GUI batch result directory containing files named
    ``dwells_<run>.csv`` and ``summary_<run>.csv``, or an explicit dwell CSV.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    samples = _resolve_samples(list(inputs), list(sample_names) if sample_names is not None else None)
    dwells = _load_dwells(samples, frame_time=frame_time)
    summaries = _load_summaries(samples, frame_time=frame_time)
    if dwells.empty:
        metadata_path = output / "analysis_info.txt"
        metadata_path.write_text(
            "No eligible on/off dwell rows were produced by CPA.\n"
            "Power-law fits and CCDF plots were not generated.\n",
            encoding="utf-8",
        )
        return {
            "status": "no_dwells",
            "bookkeeping": pd.DataFrame(),
            "alpha_vs_tmin": pd.DataFrame(),
            "model_fits": pd.DataFrame(),
            "superposition_fits": pd.DataFrame(),
            "sample_dwell_summary": pd.DataFrame(),
            "summaries_combined": pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame(),
            "paths": {"analysis_info": str(metadata_path)},
        }

    t_min = {"on": float(t_min_on), "off": float(t_min_off)}
    t_min_grid = np.geomspace(0.6, 60.0, 25) if grid is None else np.asarray(list(grid), dtype=float)
    t_movie = _movie_lengths(dwells)

    if drop_single_dwell_traces:
        clean, removed = _drop_single_dwell_traces(dwells)
    else:
        clean = dwells.copy()
        removed = {sample: 0.0 for sample in sorted(dwells["sample"].unique())}

    sample_dwell_summary = _sample_dwell_summary(clean)
    sample_dwell_summary_path = output / "sample_dwell_summary.csv"
    sample_dwell_summary.to_csv(sample_dwell_summary_path, index=False)
    paths["sample_dwell_summary"] = str(sample_dwell_summary_path)

    sets = [
        (sample, kind, clean[(clean["sample"] == sample) & (clean["kind"] == kind)])
        for sample in sorted(clean["sample"].unique())
        for kind in ("on", "off")
    ]

    bookkeeping = pd.concat(
        [pw.bookkeeping(d.assign(sample=sample), t_min=t_min[kind], T_movie=t_movie) for sample, kind, d in sets],
        ignore_index=True,
    )
    bookkeeping_path = output / "bookkeeping.csv"
    bookkeeping.to_csv(bookkeeping_path, index=False)
    paths["bookkeeping"] = str(bookkeeping_path)

    alpha_grid = _alpha_vs_tmin_table(sets, t_min_grid, n_boot_grid)
    alpha_grid_path = output / "alpha_vs_tmin.csv"
    alpha_grid.to_csv(alpha_grid_path, index=False)
    paths["alpha_vs_tmin"] = str(alpha_grid_path)

    model_fits = _model_fit_table(sets, t_min, t_movie, n_sim)
    model_fits_path = output / "model_fits.csv"
    model_fits.to_csv(model_fits_path, index=False)
    paths["model_fits"] = str(model_fits_path)

    superposition = _superposition_table(sets, t_min, t_movie, n_sim)
    superposition_path = output / "superposition_fits.csv"
    superposition.to_csv(superposition_path, index=False)
    paths["superposition_fits"] = str(superposition_path)

    summaries_combined = pd.DataFrame()
    if summaries:
        summaries_combined = pd.concat(summaries, ignore_index=True)
        summaries_path = output / "summaries_combined.csv"
        summaries_combined.to_csv(summaries_path, index=False)
        paths["summaries_combined"] = str(summaries_path)

    metadata_path = output / "analysis_info.txt"
    _write_metadata(metadata_path, samples, t_min, t_movie, removed, sample_dwell_summary, frame_time)
    paths["analysis_info"] = str(metadata_path)

    if make_plots:
        paths.update(_save_plots(output, summaries_combined, alpha_grid, sets, model_fits, t_min, min_k))

    return {
        "bookkeeping": bookkeeping,
        "alpha_vs_tmin": alpha_grid,
        "model_fits": model_fits,
        "superposition_fits": superposition,
        "sample_dwell_summary": sample_dwell_summary,
        "summaries_combined": summaries_combined,
        "paths": paths,
    }


def _resolve_samples(inputs: list[str | os.PathLike], sample_names: list[str] | None) -> list[dict[str, str]]:
    if sample_names is not None and len(sample_names) != len(inputs):
        raise ValueError("sample_names must have the same length as inputs.")

    samples = []
    for i, value in enumerate(inputs):
        path = Path(value).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        name = sample_names[i] if sample_names is not None else _sample_name_from_input(path)
        dwells_path, summary_path = _resolve_input_files(path)
        samples.append({"name": name, "dwells": str(dwells_path), "summary": str(summary_path) if summary_path else ""})
    return samples


def _sample_name_from_input(path: Path) -> str:
    stem = path.name if path.is_dir() else path.stem
    for prefix in ("dwells_", "summary_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
    return stem


def _resolve_input_files(path: Path) -> tuple[Path, Path | None]:
    if path.is_file():
        if path.name.startswith("summary_"):
            dwells = path.with_name("dwells_" + path.name[len("summary_"):])
            if not dwells.exists():
                raise FileNotFoundError(f"Could not find matching dwell CSV: {dwells}")
            return dwells, path
        summary = None
        if path.name.startswith("dwells_"):
            candidate = path.with_name("summary_" + path.name[len("dwells_"):])
            summary = candidate if candidate.exists() else None
        return path, summary

    base = path.name
    dwells = path / f"dwells_{base}.csv"
    summary = path / f"summary_{base}.csv"

    if not dwells.exists():
        matches = sorted(path.glob("dwells_*.csv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected {dwells} or exactly one dwells_*.csv in {path}.")
        dwells = matches[0]

    if not summary.exists():
        matches = sorted(path.glob("summary_*.csv"))
        summary = matches[0] if len(matches) == 1 else None

    return dwells, summary


def _load_dwells(samples: list[dict[str, str]], frame_time: float | None = None) -> pd.DataFrame:
    if frame_time is not None and frame_time <= 0.0:
        raise ValueError("frame_time must be positive.")

    frames = []
    for sample in samples:
        d = pd.read_csv(sample["dwells"])
        missing = sorted(REQUIRED_DWELL_COLUMNS - set(d.columns))
        if missing:
            raise ValueError(f"{sample['dwells']} is missing required columns: {', '.join(missing)}")
        d = d.copy()
        d["sample"] = sample["name"]
        d["censored"] = _as_bool(d["censored"])
        d["duration"] = pd.to_numeric(d["duration"], errors="coerce")
        d["n_frames"] = pd.to_numeric(d["n_frames"], errors="coerce")
        d["i_end"] = pd.to_numeric(d["i_end"], errors="coerce")
        if frame_time is not None:
            d["duration"] = d["n_frames"] * float(frame_time)
        d = d[d["kind"].isin(["on", "off"])]
        d = d[np.isfinite(d["duration"]) & np.isfinite(d["n_frames"]) & np.isfinite(d["i_end"])]
        frames.append(d)
    if not frames:
        raise ValueError("No dwell tables were loaded.")
    return pd.concat(frames, ignore_index=True)


def _load_summaries(samples: list[dict[str, str]], frame_time: float | None = None) -> list[pd.DataFrame]:
    time_columns = ["total_on", "total_off", "median_on", "median_off", "mean_on", "mean_off"]
    frames = []
    for sample in samples:
        if not sample["summary"]:
            continue
        d = pd.read_csv(sample["summary"])
        d = d.copy()
        if frame_time is not None and "frame_time" in d.columns:
            old_frame_time = pd.to_numeric(d["frame_time"], errors="coerce")
            scale = float(frame_time) / old_frame_time
            for col in time_columns:
                if col in d.columns:
                    d[col] = pd.to_numeric(d[col], errors="coerce") * scale
            d["frame_time"] = float(frame_time)
        d["sample"] = sample["name"]
        frames.append(d)
    return frames


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y", "t"})


def _movie_lengths(dwells: pd.DataFrame) -> dict[str, float]:
    out = {}
    for sample, d in dwells.groupby("sample"):
        dt = (d["duration"] / d["n_frames"]).replace([np.inf, -np.inf], np.nan).dropna().median()
        out[sample] = float((d["i_end"].max() + 1) * dt)
    return out


def _drop_single_dwell_traces(dwells: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    clean = []
    removed = {}
    for sample, d in dwells.groupby("sample"):
        counts = d.groupby("trace").size()
        good = counts[counts >= 2].index
        clean.append(d[d["trace"].isin(good)])
        removed[sample] = 1.0 - len(good) / d["trace"].nunique() if d["trace"].nunique() else np.nan
    return pd.concat(clean, ignore_index=True), removed


def _sample_dwell_summary(dwells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, d in dwells.groupby("sample"):
        on = d.loc[d["kind"] == "on", "duration"]
        off = d.loc[d["kind"] == "off", "duration"]
        trace_totals = d.pivot_table(index="trace", columns="kind", values="duration", aggfunc="sum", fill_value=0.0)
        if "on" not in trace_totals:
            trace_totals["on"] = 0.0
        if "off" not in trace_totals:
            trace_totals["off"] = 0.0
        total = trace_totals["on"] + trace_totals["off"]
        off_fraction = trace_totals.loc[total > 0, "off"] / total[total > 0]

        rows.append({
            "sample": sample,
            "n_traces": int(d["trace"].nunique()),
            "n_on_dwells": int(on.size),
            "n_off_dwells": int(off.size),
            "mean_on_dwell": float(on.mean()) if on.size else np.nan,
            "mean_off_dwell": float(off.mean()) if off.size else np.nan,
            "median_on_dwell": float(on.median()) if on.size else np.nan,
            "median_off_dwell": float(off.median()) if off.size else np.nan,
            "mean_off_fraction": float(off_fraction.mean()) if off_fraction.size else np.nan,
            "median_off_fraction": float(off_fraction.median()) if off_fraction.size else np.nan,
        })
    return pd.DataFrame(rows)


def _alpha_vs_tmin_table(sets, grid, n_boot):
    rows = []
    for sample, kind, d in sets:
        tab = pw.alpha_vs_tmin(d["duration"], d["censored"], d["trace"], grid, n_boot=n_boot)
        tab.insert(0, "kind", kind)
        tab.insert(0, "sample", sample)
        rows.append(tab)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _model_fit_table(sets, t_min, t_movie, n_sim):
    rows = []
    for sample, kind, d in sets:
        tm = t_min[kind]
        tr = pw.fit_truncated(d["duration"], d["censored"], tm, t_movie[sample])
        sd = pw.fit_cutoff_spread(d["duration"], d["censored"], tm, t_movie[sample])
        _, p_pure = pw.gof_pvalue(d["duration"], d["censored"], tr["alpha_pure"], tm, t_movie[sample], n_sim=n_sim)
        _, p_tr = pw.gof_pvalue_truncated(d["duration"], d["censored"], tr["alpha"], tr["tau"], tm, t_movie[sample], n_sim=n_sim)
        _, p_sd = pw.gof_pvalue_cutoff_spread(
            d["duration"], d["censored"], sd["alpha"], sd["tau"], sd["theta"], tm, t_movie[sample], n_sim=n_sim
        )

        cutoff_ok = (
            np.isfinite(tr.get("p_lrt", np.nan))
            and np.isfinite(tr.get("tau_over_movie", np.nan))
            and np.isfinite(tr.get("tau", np.nan))
            and tr["p_lrt"] < 0.05
            and tr["tau_over_movie"] < 0.5
            and tr["tau"] / tm > 3.0
            and not bool(tr.get("at_bound", True))
        )
        spread_ok = (
            cutoff_ok
            and np.isfinite(sd.get("p_lrt", np.nan))
            and sd["p_lrt"] < 0.05
            and not bool(sd.get("at_bound", True))
        )
        model = "cutoff spread" if spread_ok else "truncated" if cutoff_ok else "pure"

        rows.append({
            "sample": sample,
            "kind": kind,
            "t_min": tm,
            "alpha_pure": tr["alpha_pure"],
            "p_pure": p_pure,
            "alpha_tr": tr["alpha"],
            "tau_tr": tr["tau"],
            "tau_over_tmin": tr["tau"] / tm,
            "tau_over_movie": tr["tau_over_movie"],
            "p_lrt_cutoff": tr["p_lrt"],
            "p_tr": p_tr,
            "bound_tr": tr.get("at_bound", np.nan),
            "alpha_sd": sd["alpha"],
            "tau_sd": sd["tau"],
            "theta": sd["theta"],
            "cv_lambda": sd["cv_lambda"],
            "p_lrt_spread": sd["p_lrt"],
            "p_sd": p_sd,
            "bound_sd": sd.get("at_bound", np.nan),
            "model": model,
        })
    return pd.DataFrame(rows)


def _superposition_table(sets, t_min, t_movie, n_sim):
    rows = []
    for sample, kind, d in sets:
        tm = t_min[kind]
        r = pw.fit_superposition(d["duration"], d["censored"], tm)
        dist, p = pw.gof_pvalue_superposition(d["duration"], d["censored"], r["m"], r["cv"], tm, t_movie[sample], n_sim=n_sim)
        rows.append({
            "sample": sample,
            "kind": kind,
            "t_min": tm,
            "alpha_bar": r["alpha_bar"],
            "sigma_alpha": r["sigma_alpha"],
            "alpha_pure": r["alpha_pl"],
            "lrt": r["lrt"],
            "p_lrt": r["p_lrt"],
            "d_ks": dist,
            "p_gof": p,
        })
    return pd.DataFrame(rows)


def _write_metadata(path: Path, samples, t_min, t_movie, removed, sample_dwell_summary, frame_time=None) -> None:
    lines = ["Power-law analysis inputs", ""]
    for sample in samples:
        stats = sample_dwell_summary[sample_dwell_summary["sample"] == sample["name"]]
        lines.append(f"sample: {sample['name']}")
        lines.append(f"dwells: {sample['dwells']}")
        lines.append(f"summary: {sample['summary'] or 'not found'}")
        lines.append(f"movie_length_s: {t_movie.get(sample['name'], np.nan):.6g}")
        lines.append(f"single_dwell_traces_removed: {removed.get(sample['name'], np.nan):.3%}")
        if not stats.empty:
            row = stats.iloc[0]
            lines.append(f"mean_on_dwell: {row['mean_on_dwell']:.6g}")
            lines.append(f"mean_off_dwell: {row['mean_off_dwell']:.6g}")
            lines.append(f"mean_off_fraction: {row['mean_off_fraction']:.6g}")
        lines.append("")
    lines.append(f"t_min_on: {t_min['on']}")
    lines.append(f"t_min_off: {t_min['off']}")
    if frame_time is not None:
        lines.append(f"frame_time_override_s: {frame_time}")
    path.write_text("\n".join(lines), encoding="utf-8")


def _save_plots(output, summaries, alpha_grid, sets, model_fits, t_min, min_k):
    paths = {}
    if not summaries.empty and all(col in summaries.columns for col in SUMMARY_COLUMNS_FOR_PLOTS):
        path = output / "summary_histograms.pdf"
        _plot_summary_histograms(summaries, path)
        paths["summary_histograms_plot"] = str(path)
        png_path = output / "summary_histograms.png"
        _plot_summary_histograms(summaries, png_path)
        paths["summary_histograms_png"] = str(png_path)

    path = output / "alpha_vs_tmin.pdf"
    _plot_alpha_vs_tmin(alpha_grid, min_k, path)
    paths["alpha_vs_tmin_plot"] = str(path)

    path = output / "ccdf_model_fits.pdf"
    _plot_ccdf_model_fits(sets, model_fits, t_min, path)
    paths["ccdf_model_fits_plot"] = str(path)
    png_path = output / "ccdf_model_fits.png"
    _plot_ccdf_model_fits(sets, model_fits, t_min, png_path)
    paths["ccdf_model_fits_png"] = str(png_path)
    return paths


def _plot_summary_histograms(summaries, path):
    labels = {
        "off_fraction": "Off fraction per dot",
        "median_on": "Median on dwell",
        "median_off": "Median off dwell",
    }
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fig.suptitle("Per-dot blinking summary", fontsize=15, fontweight="bold")
    for ax, col in zip(axes, SUMMARY_COLUMNS_FOR_PLOTS):
        groups = [(sample, g[col].dropna()) for sample, g in summaries.groupby("sample") if col in g]
        values = [v for _, v in groups if len(v)]
        if not values:
            continue
        all_values = pd.concat(values, ignore_index=True)
        bins = _histogram_bins(all_values, col)
        for i, (sample, vals) in enumerate(groups):
            if len(vals):
                ax.hist(
                    vals,
                    bins=bins,
                    density=True,
                    alpha=0.45,
                    label=f"{sample} (n={len(vals)})",
                    color=colors[i % len(colors)],
                    edgecolor="white",
                    linewidth=0.8,
                )
        ax.set_yscale("log")
        ax.set_xlabel(labels[col])
        ax.set_ylabel("Density")
        ax.grid(True, axis="y", which="both", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col == "off_fraction":
            ax.set_xlim(0.0, 1.0)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _histogram_bins(values, col):
    values = pd.Series(values).dropna().to_numpy(float)
    if values.size <= 1:
        return 10
    if col == "off_fraction":
        return np.linspace(0.0, 1.0, 31)
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi <= lo:
        return 10
    q25, q75 = np.percentile(values, [25, 75])
    iqr = q75 - q25
    if iqr > 0:
        width = 2.0 * iqr / np.cbrt(values.size)
        n_bins = int(np.ceil((hi - lo) / width)) if width > 0 else 30
    else:
        n_bins = 30
    n_bins = int(np.clip(n_bins, 20, 80))
    return np.linspace(lo, hi, n_bins + 1)


def _plot_alpha_vs_tmin(alpha_grid, min_k, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind in zip(axes, ("on", "off")):
        sub = alpha_grid[(alpha_grid["kind"] == kind) & (alpha_grid["k"] >= min_k)]
        for sample, g in sub.groupby("sample"):
            ax.fill_between(g["t_min"], g["lo"], g["hi"], alpha=0.2)
            ax.plot(g["t_min"], g["alpha"], "o-", ms=4, label=sample)
        ax.set_xscale("log")
        ax.set_xlabel(r"$t_{\min}$")
        ax.set_ylabel(r"$\alpha$")
        ax.set_title(f"{kind} dwells")
        ax.grid(alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_ccdf_model_fits(sets, model_fits, t_min, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3"])
    for ax, kind in zip(axes, ("on", "off")):
        model_color_index = 1
        for sample, kk, d in sets:
            if kk != kind:
                continue
            tm = t_min[kind]
            g = d[d["duration"] >= tm]
            if g.empty:
                continue
            x, surv = pw.kaplan_meier(g["duration"], g["censored"])
            ax.scatter(x, surv, s=8, alpha=0.7, linewidths=0, color=colors[0], label=f"{sample} data")
            row = model_fits[(model_fits["sample"] == sample) & (model_fits["kind"] == kind)]
            if row.empty:
                continue
            r = row.iloc[0]
            xx = np.geomspace(tm, x.max(), 300)
            if kind == "on":
                model_specs = [
                    ("pure", pw.model_ccdf(xx, r["alpha_pure"], tm), ":"),
                    ("truncated", pw.truncated_ccdf(xx, r["alpha_tr"], r["tau_tr"], tm), "--"),
                    (
                        "cutoff spread",
                        pw.cutoff_spread_ccdf(xx, r["alpha_sd"], r["tau_sd"], r["theta"], tm),
                        "-.",
                    ),
                ]
            elif r["model"] == "cutoff spread":
                model_specs = [("cutoff spread", pw.cutoff_spread_ccdf(xx, r["alpha_sd"], r["tau_sd"], r["theta"], tm), "--")]
            elif r["model"] == "truncated":
                model_specs = [("truncated", pw.truncated_ccdf(xx, r["alpha_tr"], r["tau_tr"], tm), "--")]
            else:
                model_specs = [("pure", pw.model_ccdf(xx, r["alpha_pure"], tm), "--")]
            for name, yy, linestyle in model_specs:
                valid = np.isfinite(yy) & (yy > 0)
                if np.any(valid):
                    ax.plot(
                        xx[valid],
                        yy[valid],
                        linestyle,
                        lw=1.6,
                        color=colors[model_color_index % len(colors)],
                        label=f"{sample} {name}",
                    )
                    model_color_index += 1
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("dwell time")
        ax.set_title(f"{kind} dwells")
        ax.grid(alpha=0.3, which="both")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel(r"$S(t) = P(T \geq t)$")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run power-law dwell analysis on GUI-exported dwells_*.csv files.")
    parser.add_argument("inputs", nargs="+", help="GUI result folders or explicit dwells_*.csv/summary_*.csv files.")
    parser.add_argument("--sample", dest="samples", action="append", help="Sample name for each input, in the same order.")
    parser.add_argument("--out", default="powerlaw_results", help="Output directory for result tables and plots.")
    parser.add_argument("--t-min-on", type=float, default=12.0)
    parser.add_argument("--t-min-off", type=float, default=15.0)
    parser.add_argument("--n-boot-grid", type=int, default=300)
    parser.add_argument("--n-sim", type=int, default=300)
    parser.add_argument("--min-k", type=int, default=20)
    parser.add_argument("--frame-time", type=float, default=None, help="Override dwell durations as n_frames * frame_time.")
    parser.add_argument("--keep-single-dwell-traces", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    result = analyze_gui_powerlaw_runs(
        args.inputs,
        sample_names=args.samples,
        output_dir=args.out,
        t_min_on=args.t_min_on,
        t_min_off=args.t_min_off,
        min_k=args.min_k,
        n_boot_grid=args.n_boot_grid,
        n_sim=args.n_sim,
        drop_single_dwell_traces=not args.keep_single_dwell_traces,
        make_plots=not args.no_plots,
        frame_time=args.frame_time,
    )
    print("Saved outputs:")
    for name, path in result["paths"].items():
        print(f"  {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
