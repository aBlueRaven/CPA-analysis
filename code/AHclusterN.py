# AHclusterN.py (0-based indices, faithful to MATLAB logic)
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

# --------------------------- Data structures ---------------------------

@dataclass
class YiEntry:
    tr: np.ndarray           # segment samples
    idx_start: int           # 0-based inclusive
    idx_end: int             # 0-based inclusive
    intensity: float         # mean of segment
    t: int                   # length of segment
    group: List[int]         # cluster label history (1-based labels as in MATLAB)
    std: float               # std of segment (ddof=1, like MATLAB)

@dataclass
class _Cluster:
    tr: np.ndarray           # concatenated samples of the cluster
    t: int                   # total length
    m: int                   # number of member segments
    member: List[int]        # indices (0-based) of original Yi entries in this cluster


# --------------------------- Core functions ---------------------------


def AHclusterN(traj: np.ndarray, cp: List[int], err_reg: int = 1) -> List[YiEntry]:
    """
    Agglomerative hierarchical clustering of intensity trajectory with Gaussian noise.

    Parameters
    ----------
    traj : 1D array-like
        Raw intensity trajectory (one value per sample).
    cp   : list[int]
        0-based change points (each cp=j splits between traj[j] and traj[j+1]).
    err_reg : int
        Frames trimmed off each side of every segment (edge guard).

    Returns
    -------
    Yi : list[YiEntry]
        Per-segment info with 0-based inclusive idx_start/idx_end and group label history.
        NOTE: group labels remain 1-based (to mirror MATLAB), which are identifiers, not indices.
    """
    x = np.asarray(traj, dtype=float).ravel()
    N = int(x.size)

    # Edge trim and implicit minimum post-trim length
    err_reg = int(max(0, err_reg))
    min_len = max(1, 2 * err_reg + 1)

    # --- Build 'cp_sec' in 1-based terms (to mirror MATLAB logic) ---
    cp_1based = [int(c) + 1 for c in cp]  # our cp are 0-based "last-left" indices
    cp_sec_1 = [1] + cp_1based + [N]      # segment boundaries in 1-based indexing

    # -------- Compute post-trim ranges and filter by min_len --------
    ranges_0based: List[tuple[int, int]] = []  # (start0_inclusive, end0_inclusive)
    for i in range(1, len(cp_sec_1)):
        if i == 1:
            start_1 = cp_sec_1[i - 1]
            end_1   = cp_sec_1[i] - err_reg
        else:
            start_1 = cp_sec_1[i - 1] + err_reg
            end_1   = cp_sec_1[i] - err_reg

        # Convert to 0-based inclusive [start0, end0]
        start0 = max(0, start_1 - 1)
        end0   = min(N - 1, max(-1, end_1 - 1))  # -1 => empty if end before start

        # Skip empty or too-short after trimming
        if end0 < start0:
            continue
        t = end0 - start0 + 1
        if t < min_len:
            continue

        ranges_0based.append((start0, end0))

    # If nothing survives, return empty
    Ng0 = len(ranges_0based)
    if Ng0 == 0:
        return []

    # ----------------- Build initial Yi and cluster list from kept ranges -----------------
    Yi: List[YiEntry] = []
    g: List[_Cluster] = []

    for i, (start0, end0) in enumerate(ranges_0based, start=1):  # i = 1..Ng0
        seg = x[start0:end0 + 1]
        t = int(seg.size)

        # MATLAB std uses ddof=1; for t<2 -> NaN
        seg_std = float(np.std(seg, ddof=1)) if t > 1 else float("nan")
        seg_mean = float(np.mean(seg)) if t > 0 else float("nan")

        # Group label history length equals Ng0; init with ones and final position = i
        group = [1] * (Ng0 - 1) + [i]  # keep 1-based labels

        Yi.append(
            YiEntry(
                tr=seg,
                idx_start=start0,
                idx_end=end0,
                intensity=seg_mean,
                t=t,
                group=group,
                std=seg_std,
            )
        )

        g.append(_Cluster(tr=seg.copy(), t=t, m=1, member=[i - 1]))  # member = 0-based index of Yi

    # ----------------- Agglomerative hierarchical clustering -----------------
    Ng = len(g)
    while Ng > 1:
        # Update Yi group labels for the current Ng (position Ng in MATLAB => Ng-1 in Python)
        for j in range(Ng):
            cl = g[j]
            for mem_idx in cl.member:
                Yi[mem_idx].group[Ng - 1] = j + 1  # keep 1-based labels

        ii, jj = _delta(g)  # indices of merging pair (0-based)

        # Merge jj into ii
        g[ii].member.extend(g[jj].member)
        if g[ii].tr.size == 0:
            g[ii].tr = g[jj].tr.copy()
        elif g[jj].tr.size > 0:
            g[ii].tr = np.concatenate([g[ii].tr, g[jj].tr])
        g[ii].t += g[jj].t
        g[ii].m += g[jj].m

        # Remove cluster jj
        del g[jj]
        Ng -= 1

    return Yi


def _delta(g: List[_Cluster]) -> Tuple[int, int]:
    """
    Find the merging pair with minimum distance (likelihood-based), mirroring MATLAB 'delta'.
    Returns zero-based indices (ii, jj), with ii < jj.
    """
    Ng = len(g)
    dta_min = np.inf
    ii_sel, jj_sel = 0, 1 if Ng >= 2 else (0, 0)

    # Small epsilon to avoid log(0) / divide-by-zero; MATLAB would yield inf/NaN,
    # which simply won't be selected since we're minimizing.
    eps = 1e-12

    for i in range(Ng):
        tr_i = g[i].tr.reshape(-1)
        std_i = float(np.std(tr_i, ddof=1)) if tr_i.size > 0 else float("nan")
        int_i = float(np.mean(tr_i)) if tr_i.size > 0 else float("nan")

        for j in range(i + 1, Ng):
            tr_j = g[j].tr.reshape(-1)
            std_j = float(np.std(tr_j, ddof=1)) if tr_j.size > 0 else float("nan")
            int_j = float(np.mean(tr_j)) if tr_j.size > 0 else float("nan")

            tr_ij = np.concatenate([tr_i, tr_j])
            std_ij = float(np.std(tr_ij, ddof=1)) if tr_ij.size > 0 else float("nan")
            int_ij = float(np.mean(tr_ij)) if tr_ij.size > 0 else float("nan")

            # Distance (lower is better)
            s_i = std_i if np.isfinite(std_i) and std_i > 0 else eps
            s_j = std_j if np.isfinite(std_j) and std_j > 0 else eps
            s_ij = std_ij if np.isfinite(std_ij) and std_ij > 0 else eps

            num = (int_i - int_ij) ** 2 + (int_j - int_ij) ** 2 if (np.isfinite(int_i) and np.isfinite(int_j) and np.isfinite(int_ij)) else np.inf
            dta = -np.log(2 * np.pi * s_i * s_j) + np.log(2 * np.pi * (s_ij ** 2)) + (num / (2 * (s_ij ** 2)))

            if np.isfinite(dta) and dta < dta_min:
                dta_min = dta
                ii_sel, jj_sel = i, j

    return (ii_sel, jj_sel)


# --------------------------- Debug harness ---------------------------

if __name__ == "__main__":
    import os
    import re
    import argparse
    import numpy as np
    import matplotlib.pyplot as plt

    from paths import SIM_CSV_DIR
    from findcp import findcp  # 0-based CP detector
    from AHclusterN import AHclusterN  # in case this file is imported as a module

    # ---- mplstyle (optional) ----
    _STYLE = os.path.join(os.path.dirname(__file__), "plot_style.mplstyle")
    if os.path.exists(_STYLE):
        plt.style.use(_STYLE)

    # ---------- CSV helpers (same style as findcp raport) ----------

    def _read_header(csv_path: str):
        with open(csv_path, "r", encoding="utf-8") as f:
            first = f.readline().rstrip("\r\n")
        return [h.strip() for h in first.split(",")]

    def _load_numeric(csv_path: str, skip_header: int = 1):
        data = np.genfromtxt(csv_path, delimiter=",", dtype=float, skip_header=skip_header)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        return data

    def _find_observed_dot_columns(headers):
        """
        Return list of (dot_number, header_index) for columns named like:
            Dot_0_observed, dot-1-observed, etc.
        """
        dots = []
        pat = re.compile(r"^dot[_-]?(\d+)[_-]observed$", re.IGNORECASE)
        for idx, h in enumerate(headers):
            m = pat.match(h)
            if m:
                dot_num = int(m.group(1))
                dots.append((dot_num, idx))
        dots.sort(key=lambda x: x[0])
        return dots

    def _palette(n: int) -> np.ndarray:
        """
        Simple qualitative palette for segment colors.
        """
        base = np.array([
            [0.9290, 0.6940, 0.1250],
            [0.4940, 0.1840, 0.5560],
            [0.4660, 0.6740, 0.1880],
            [0.8500, 0.3250, 0.0980],
            [0.3010, 0.7450, 0.9330],
            [0.6350, 0.0780, 0.1840],
        ])
        if n <= base.shape[0]:
            return base[:n]
        reps = int(np.ceil(n / base.shape[0]))
        return np.vstack([base] * reps)[:n]

    # ---------- plotting helper ----------

    def _draw_ahcluster_plot(ax, t, y, Yi, *, args, dot_num: int):
        # Raw trace (background)
        raw_line, = ax.plot(t, y, linewidth=1.0, color="tab:blue")

        n_seg = len(Yi)
        if n_seg > 0:
            colors = _palette(n_seg)
            boundary_x = []

            # Draw horizontal segment means and remember boundaries
            for k, seg in enumerate(Yi):
                start0 = int(seg.idx_start)
                end0 = int(seg.idx_end)
                if end0 < start0:
                    continue

                tt = t[start0:end0 + 1]
                yy = np.full_like(tt, seg.intensity, float)

                ax.plot(
                    tt,
                    yy,
                    linewidth=2.0,
                    color=colors[k],
                )

                boundary_x.append(tt[-1])

            # Vertical lines at segment boundaries (except after the last)
            if boundary_x:
                for x in sorted(set(boundary_x[:-1])):
                    ax.axvline(x, linestyle="--", color="red", alpha=0.4)

            # Legend (proxy for segments to avoid clutter)
            seg_proxy = plt.Line2D([0], [0], linewidth=2.0, color=colors[0])
            handles = [raw_line, seg_proxy]
            labels = ["Raw Trace", "AHcluster Segments"]
        else:
            handles = [raw_line]
            labels = ["Raw Trace"]

        # Keep your current axis naming behavior
       # ax.set_title(f"AHclusterN — Dot {dot_num}: Segments / 'Clusters'")
        ax.set_xlabel("Jednostka czasu")
        ax.set_ylabel(f"Inensywność (a.u.)")
        ax.legend(handles, labels, loc="upper right")

    # ---------- CLI ----------

    p = argparse.ArgumentParser(
        description="AHclusterN raport: show clustered segments for all dots in a CSV."
    )
    p.add_argument(
        "--csv",
        default=os.path.join(SIM_CSV_DIR, "trace_data_with_true_value.csv"),
        help="Simulated CSV with time + Dot_N_observed columns "
             "(default: data/simulated/simulated_csv/trace_data_with_true_value.csv)",
    )
    p.add_argument(
        "--has-time",
        action="store_true",
        default=True,
        help="First column is time / bin index (default: True).",
    )
    p.add_argument(
        "--no-time",
        dest="has_time",
        action="store_false",
        help="Use integer bin index instead of reading time column.",
    )
    p.add_argument(
        "--err-reg",
        type=int,
        default=1,
        help="err_reg parameter for AHclusterN (frames trimmed on each side).",
    )
    p.add_argument(
        "--raport",
        action="store_true",
        help="Enable report mode: for every Dot_N_observed, plot clustered segments.",
    )
    args = p.parse_args()

    # ---------- RAPORT MODE: plot all dots with AHcluster segments ----------

    if args.raport:
        csv_path = args.csv
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"CSV file '{csv_path}' not found. "
                "Run from the project root or pass --csv explicitly."
            )

        headers = _read_header(csv_path)
        data = _load_numeric(csv_path, skip_header=1)

        if data.shape[1] != len(headers):
            raise RuntimeError(
                f"Header length ({len(headers)}) and data columns ({data.shape[1]}) differ; "
                "check the CSV format."
            )

        # Time / bin axis
        if args.has_time:
            time = data[:, 0]
        else:
            time = np.arange(data.shape[0])

        # Find all Dot_N_observed columns
        dot_cols = _find_observed_dot_columns(headers)
        if not dot_cols:
            raise RuntimeError(
                "No columns matching 'Dot_N_observed' pattern were found in the header.\n"
                f"Headers: {headers}"
            )

        print(f"[RAPORT | AHclusterN] Using CSV: {csv_path}")
        print(f"[RAPORT | AHclusterN] Found observed columns for dots: {[d for d, _ in dot_cols]}")

        # ---- PASS 0: compute + store everything once ----
        items = []  # {dot_num, t, y, cp0, Yi}
        for dot_num, col_idx in dot_cols:
            trace = data[:, col_idx]

            mask = np.isfinite(trace) & np.isfinite(time)
            if not np.all(mask):
                print(f"[RAPORT | AHclusterN] Dot {dot_num}: masking {np.sum(~mask)} non-finite samples")
                t = time[mask]
                y = trace[mask]
            else:
                t = time
                y = trace

            print(f"\n[RAPORT | AHclusterN] Dot {dot_num}: {len(y)} valid points")

            cp0 = findcp(y)
            print(f"[RAPORT | AHclusterN]  Change points (0-based indices in this trace): {cp0}")

            Yi = AHclusterN(y, cp0, err_reg=args.err_reg)
            print(f"[RAPORT | AHclusterN]  Number of segments after AHclusterN: {len(Yi)}")

            items.append({"dot_num": dot_num, "t": t, "y": y, "cp0": cp0, "Yi": Yi})

        # ---- PASS 1: show ALL full plots first ----
        for it in items:
            fig, ax = plt.subplots(figsize=(10, 4))
            _draw_ahcluster_plot(ax, it["t"], it["y"], it["Yi"], args=args, dot_num=it["dot_num"])
            plt.tight_layout()
            plt.show()

        # ---- PASS 2: then show ALL zoom plots ----
        for it in items:
            fig, ax = plt.subplots(figsize=(10, 4))
            _draw_ahcluster_plot(ax, it["t"], it["y"], it["Yi"], args=args, dot_num=it["dot_num"])
            ax.set_xlim(1050, 1600)
            plt.tight_layout()
            plt.show()

    else:
        print(
            "Run with --raport to generate AHclusterN plots for all Dot_N_observed traces.\n"
            "Example:\n"
            "  python AHclusterN.py --raport\n"
            "  python AHclusterN.py --raport --csv path/to/your_file.csv"
        )

