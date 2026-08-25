from __future__ import annotations

'''
Sposob uzycia w Jupyterze:
nalezy zaimportowac modul, nastepnie przywolac funkcje "analyze_dot"
jako argumenty przyjumje ona:
- macierz danych (macierz numpy, plik csv, dataframe pandasowy)
- numer kropki (dotyczy tylko plikow/macierzy majacych wiecej niz jedna kolumne)
poprawne przywolanie funkcji:

pierog = analyze_dot(numpy_array)
twarog = analyze_dot(plik_z_wieloma_kolumnami, dot=2)
chlebek = analyze_dot(pandas_DF, dot="nazwa_kolumny")

'''

import os
import re
import sys
from typing import Any

import numpy as np


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(ROOT_DIR, "code")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

_TIME_COLUMN_NAMES = {"time", "t", "frame", "frames", "index", "[inch]", "inch"}

from CPA_analysis.batch_analyze_qdots_base import (  # noqa: E402
    _first_column_looks_like_time,
    _infer_has_time_column,
    _is_numeric_sequence_header,
    _plot_experimental_dot,
)
from CPA_analysis.cpbic_analysis import cpbic_analysis  # noqa: E402
from CPA_analysis.csv_utils import load_numeric, read_header  # noqa: E402
from CPA_analysis.paths import BATCH_RESULTS_DIR, EXP_CSV_DIR, ensure_dir  # noqa: E402
from CPA_analysis.probability_density import (  # noqa: E402
    cpa_state_occupancy_percentages,
    cpa_state_segment_lengths,
    save_cpa_probability_density_plot,
)


def analyze_dot(
    csv_file: Any,
    dot: int | str | None = None,
    *,
    has_time: bool | None = None,
    no_header: bool = False,
    use_em: bool = True,
    output_dir: str | None = None,
    show_plots: bool = True,
    save_plots: bool = False,
) -> dict[str, Any]:
    """
    Analyze one quantum dot CSV from a notebook.

    Example:
        from notebook_analysis import analyze_dot
        result = analyze_dot("leeps_dot_1.csv", dot=1)
        result = analyze_dot(my_dataframe, dot="Mean4")
        result = analyze_dot(my_numpy_array, dot=1)

    If csv_file is not an existing path, it is looked up in
    data/experimental/experimental_csv. It can also be an already-loaded pandas
    DataFrame or NumPy-like array. dot is 1-based for numeric selection.
    By default, plots are displayed one after another and are not saved.
    The returned dictionary includes reusable analysis results such as
    change_points, bic_value, em_state_parameters, and state_segment_lengths.
    """
    input_name, csv_path, headers, data = _load_input_data(csv_file, no_header=no_header)

    if has_time is None:
        has_time = _auto_has_time(headers, data)
    elif headers is not None:
        has_time = _infer_has_time_column(headers, has_time, data)

    n_rows, n_cols = data.shape
    if n_cols == 0:
        raise ValueError(f"Input '{input_name}' appears to have no data columns.")

    if has_time:
        if n_cols < 2:
            raise ValueError("has_time=True requires at least one time column and one dot column.")
        time_full = data[:, 0]
        first_dot_col = 1
    else:
        time_full = np.arange(n_rows, dtype=float)
        first_dot_col = 0

    col_idx, dot_label = _select_dot_column(headers, n_cols, first_dot_col, dot)
    trace_raw = data[:, col_idx]
    mask = np.isfinite(trace_raw) & np.isfinite(time_full)
    trace = trace_raw[mask]
    time = time_full[mask]
    if trace.size == 0:
        raise ValueError(f"Selected dot '{dot_label}' has no finite intensity values.")

    print(f"Input: {input_name}")
    print(f"Dot: {dot_label} (column {col_idx})")
    print(f"Samples analyzed: {trace.size}")

    Ns, state_parameters, change_points, Yem, Ng_best, Yi_struct, diagnostics = cpbic_analysis(
        trace,
        use_em=use_em,
        experimental=True,
        return_diagnostics=True,
    )
    bic_value = diagnostics["bic_value"]

    print(f"Detected states: {Ns}")
    print(f"Change points: {len(change_points)}")
    if np.isfinite(bic_value):
        print(f"Selected model BIC: {bic_value:.7g}")

    occupancies = cpa_state_occupancy_percentages(
        trace_length=len(trace),
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )
    print("State occupancy:")
    for state_rank, mu, frames, percent in occupancies:
        print(f"  State {state_rank}: {percent:.2f}% ({frames} frames, mean={mu:.4g})")

    state_segment_lengths = cpa_state_segment_lengths(
        trace_length=len(trace),
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        trace=trace,
    )
    for state_name, segment_lengths in state_segment_lengths.items():
        print(f"{state_name}: {segment_lengths}")

    em_state_parameters = _selected_em_state_parameters(Yem, Ng_best, Yi_struct)

    base_name = os.path.splitext(os.path.basename(csv_path))[0] if csv_path else _safe_name(input_name)
    safe_dot = _safe_name(dot_label)
    states_plot_path = None
    density_plot_path = None
    if save_plots:
        if output_dir is None:
            output_dir = os.path.join(BATCH_RESULTS_DIR, base_name, "notebook", safe_dot)
        output_dir = ensure_dir(output_dir)
        states_plot_path = os.path.join(output_dir, f"{safe_dot}_states_histogram.pdf")
        density_plot_path = os.path.join(output_dir, f"{safe_dot}_probability_density.pdf")

    _plot_experimental_dot(
        time=time,
        trace=trace,
        dot_label=dot_label,
        Ns=Ns,
        state_parameters=state_parameters,
        change_points=change_points,
        Yem=Yem,
        Ng_best=Ng_best,
        Yi_struct=Yi_struct,
        save_path=states_plot_path,
        show=show_plots,
    )

    try:
        save_cpa_probability_density_plot(
            trace_length=len(trace),
            change_points=change_points,
            Yem=Yem,
            Ng_best=Ng_best,
            Yi_struct=Yi_struct,
            dot_label=dot_label,
            save_path=density_plot_path,
            trace=trace,
            show=show_plots,
        )
    except ValueError as exc:
        density_plot_path = None
        print(f"Probability density plot unavailable: {exc}")

    if save_plots:
        print(f"States/histogram plot: {states_plot_path}")
        if density_plot_path is not None:
            print(f"Probability density plot: {density_plot_path}")

    return {
        "csv_path": csv_path,
        "input_name": input_name,
        "dot_label": dot_label,
        "has_time": has_time,
        "Ns": Ns,
        "Ng_best": Ng_best,
        "state_parameters": state_parameters,
        "em_state_parameters": em_state_parameters,
        "change_points": change_points,
        "bic_value": bic_value,
        "bic_values": diagnostics["bic_values"],
        "bic_weight_half": diagnostics["bic_weight_half"],
        "state_segment_lengths": state_segment_lengths,
        "state_occupancy": occupancies,
        "plots": {
            "states_histogram": states_plot_path,
            "probability_density": density_plot_path,
        },
    }


def _selected_em_state_parameters(Yem: Any, Ng_best: int, Yi_struct: list[Any]) -> list[dict[str, float | int]]:
    states: dict[int, dict[str, float | int]] = {}
    for i in range(len(Yi_struct)):
        try:
            entry = Yem[Ng_best - 1][i]
        except Exception:
            entry = Yem[i][Ng_best - 1]
        em_state = int(entry.state)
        states.setdefault(
            em_state,
            {
                "state": em_state,
                "intensity": float(entry.intensity),
                "sigma": float(entry.sigma),
                "pk": float(entry.pk),
                "nos": int(entry.nos),
            },
        )

    ordered = sorted(states.values(), key=lambda state: float(state["intensity"]))
    for state_index, state in enumerate(ordered):
        state["state_index"] = state_index
    return ordered


def _load_input_data(input_data: Any, no_header: bool) -> tuple[str, str | None, list[str] | None, np.ndarray]:
    if _is_path_input(input_data):
        csv_path = _resolve_csv_path(os.fspath(input_data))
        headers = None if no_header else read_header(csv_path)
        data = load_numeric(csv_path, skip_header=0 if no_header else 1)
        return csv_path, csv_path, headers, data

    headers = None
    input_name = type(input_data).__name__

    if hasattr(input_data, "columns") and hasattr(input_data, "to_numpy"):
        if not no_header:
            headers = [str(col).strip() for col in input_data.columns]
        input_name = "in-memory DataFrame"
        data = np.asarray(input_data.to_numpy(), dtype=float)
    else:
        data = np.asarray(input_data, dtype=float)
        input_name = "in-memory array"

    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2:
        raise ValueError("Input data must be a 1D trace or a 2D table of numeric values.")
    return input_name, None, headers, data


def _is_path_input(value: Any) -> bool:
    return isinstance(value, (str, bytes, os.PathLike))


def _resolve_csv_path(csv_file: str) -> str:
    candidates = [csv_file]
    if not csv_file.lower().endswith(".csv"):
        candidates.append(f"{csv_file}.csv")

    for candidate in list(candidates):
        candidates.append(os.path.join(EXP_CSV_DIR, candidate))

    for candidate in candidates:
        path = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        f"Could not find '{csv_file}'. Use a full path or a file from {EXP_CSV_DIR}."
    )


def _auto_has_time(headers: list[str] | None, data: np.ndarray) -> bool:
    if data.shape[1] <= 1:
        return False

    if headers is None:
        return _first_column_looks_like_time(data)

    first_header = str(headers[0]).strip().lower()
    if first_header in _TIME_COLUMN_NAMES:
        return True
    if first_header == "":
        return _first_column_looks_like_time(data)
    if _is_numeric_sequence_header(headers):
        return _first_column_looks_like_time(data)
    return _first_column_looks_like_time(data)


def _select_dot_column(
    headers: list[str] | None,
    n_cols: int,
    first_dot_col: int,
    dot: int | str | None,
) -> tuple[int, str]:
    dot_cols = list(range(first_dot_col, n_cols))
    if not dot_cols:
        raise ValueError("No dot/intensity columns were found in the CSV.")

    if dot is None:
        col_idx = dot_cols[0]
    elif isinstance(dot, int):
        if dot < 1 or dot > len(dot_cols):
            raise ValueError(f"dot={dot} is outside the available range 1..{len(dot_cols)}.")
        col_idx = dot_cols[dot - 1]
    else:
        if headers is None:
            raise ValueError("Selecting dot by name requires a CSV header.")
        normalized = str(dot).strip()
        matches = [idx for idx, header in enumerate(headers) if str(header).strip() == normalized]
        matches = [idx for idx in matches if idx in dot_cols]
        if not matches:
            available = ", ".join(_column_label(headers, idx, first_dot_col) for idx in dot_cols)
            raise ValueError(f"Dot column '{dot}' was not found. Available dot columns: {available}")
        col_idx = matches[0]

    return col_idx, _column_label(headers, col_idx, first_dot_col)


def _column_label(headers: list[str] | None, col_idx: int, first_dot_col: int) -> str:
    if headers is not None and col_idx < len(headers):
        label = str(headers[col_idx]).strip()
        if label:
            return label
    return f"dot_{col_idx - first_dot_col + 1}"


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return safe.strip("_") or "dot"


__all__ = ["analyze_dot"]

#### Troubleshooting test ###
if __name__ == "__main__": 
    result = analyze_dot("leeps_dot_1.csv",dot=1)
    change_points = result["change_points"]
    print('change points:', change_points)
    print(result["state_segment_lengths"]["segment_state_0"])
