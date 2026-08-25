# benchmark_cp.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Sequence, List, Dict
import numpy as np


@dataclass
class CPBenchmark:
    """
    Benchmark result for change-point detection.
    All indices are 0-based and refer to the masked/cleaned trace
    (i.e. same convention as findcp and cpbic_analysis).
    """
    tolerance: int
    true_cps: List[int]
    detected_cps: List[int]
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> Dict:
        return asdict(self)


def true_cps_from_truth(truth: np.ndarray) -> List[int]:
    """
    Compute ground-truth change points from a truth trace.

    A change point at index j means truth[j] != truth[j+1],
    so the split is between sample j and j+1 (0-based), which
    matches the convention used in findcp.py.
    """
    arr = np.asarray(truth, dtype=float).ravel()
    if arr.size < 2:
        return []

    # Optional: guard against NaNs (should already be masked in analyze_qdots)
    mask = np.isfinite(arr)
    arr = arr[mask]
    if arr.size < 2:
        return []

    diff = np.diff(arr)
    cps = np.where(diff != 0)[0].astype(int)
    return cps.tolist()


def benchmark_change_points(
    detected_cps: Sequence[int],
    truth_trace: np.ndarray,
    tolerance: int = 0,
) -> CPBenchmark:
    """
    Compare detected change points against ground-truth CPs derived
    from the truth trace.

    Parameters
    ----------
    detected_cps : list/array of int
        0-based CP indices from findcp / cpbic_analysis
        (cp=j ⇒ split between j and j+1).
    truth_trace : 1D array-like
        Truth intensity trace for the *same masked samples*
        that were used to detect CPs.
    tolerance : int
        CP matching tolerance: a detected cp d matches a true cp t if
        |d - t| <= tolerance. Defaults to 0 (exact match).

    Returns
    -------
    CPBenchmark dataclass with TP / FP / FN and precision/recall/F1.
    """
    tol = int(max(0, tolerance))

    detected = sorted(int(c) for c in detected_cps)
    true_cps = true_cps_from_truth(truth_trace)

    used_true = [False] * len(true_cps)
    tp = 0
    fp = 0

    # Match each detected CP to at most one true CP within ±tol
    for d in detected:
        match_idx = None
        for i, t in enumerate(true_cps):
            if used_true[i]:
                continue
            if abs(d - t) <= tol:
                match_idx = i
                break
        if match_idx is not None:
            used_true[match_idx] = True
            tp += 1
        else:
            fp += 1

    fn = used_true.count(False)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return CPBenchmark(
        tolerance=tol,
        true_cps=true_cps,
        detected_cps=detected,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )

@dataclass
class StateLevelBenchmark:
    """
    Benchmark comparing detected state intensities to ground-truth levels.
    Intensities are compared as relative percentage errors.

    We:
      - extract unique truth levels from the truth trace
      - compare against detected state intensities
      - if more detected than truth, keep the most probable (largest pk)
      - if fewer detected than truth, we flag too_few_states=True and skip errors.
    """
    n_truth: int
    n_detected_total: int
    n_used: int
    too_few_states: bool
    truth_levels: List[float]
    detected_levels_used: List[float]
    level_errors_pct: List[float]
    mean_abs_error_pct: float

    def as_dict(self) -> Dict:
        return asdict(self)


def _truth_levels_from_trace(truth: np.ndarray) -> np.ndarray:
    arr = np.asarray(truth, dtype=float).ravel()
    mask = np.isfinite(arr)
    arr = arr[mask]
    if arr.size == 0:
        return np.array([], dtype=float)
    # unique sorted truth levels (simulated intensities)
    return np.unique(arr)


def benchmark_state_levels(state_parameters: np.ndarray,
                           truth_trace: np.ndarray) -> StateLevelBenchmark:
    """
    Compare detected state intensities (state_parameters[:,0]) with
    the true intensity levels found in the truth trace.

    Rules:
      - if Ns == n_truth: use all detected states
      - if Ns > n_truth: keep the n_truth states with largest pk (most probable)
      - if Ns < n_truth: stop benchmark with too_few_states=True
      - errors are |mu_detected - mu_truth| / |mu_truth| * 100 [%],
        pairing states by sorted intensity.
    """
    if state_parameters is None or state_parameters.size == 0:
        return StateLevelBenchmark(
            n_truth=0,
            n_detected_total=0,
            n_used=0,
            too_few_states=True,
            truth_levels=[],
            detected_levels_used=[],
            level_errors_pct=[],
            mean_abs_error_pct=0.0,
        )

    truth_levels = _truth_levels_from_trace(truth_trace)
    n_truth = int(truth_levels.size)
    Ns = int(state_parameters.shape[0])

    if n_truth == 0:
        # No meaningful truth levels
        return StateLevelBenchmark(
            n_truth=0,
            n_detected_total=Ns,
            n_used=0,
            too_few_states=True,
            truth_levels=[],
            detected_levels_used=[],
            level_errors_pct=[],
            mean_abs_error_pct=0.0,
        )

    mu_det_all = np.asarray(state_parameters[:, 0], dtype=float)
    pk_all = np.asarray(state_parameters[:, 2], dtype=float)

    if Ns < n_truth:
        # Not enough detected states to compare meaningfully
        return StateLevelBenchmark(
            n_truth=n_truth,
            n_detected_total=Ns,
            n_used=Ns,
            too_few_states=True,
            truth_levels=truth_levels.tolist(),
            detected_levels_used=mu_det_all.tolist(),
            level_errors_pct=[],
            mean_abs_error_pct=0.0,
        )

    # If more detected than truth, keep the n_truth most probable states (largest pk)
    if Ns > n_truth:
        idx_sorted_by_pk = np.argsort(-pk_all)  # descending by pk
        idx_use = idx_sorted_by_pk[:n_truth]
    else:
        idx_use = np.arange(Ns)

    mu_det_used = mu_det_all[idx_use]
    n_used = len(mu_det_used)

    # Pair by sorted intensity (ascending)
    mu_det_sorted = np.sort(mu_det_used)
    truth_sorted = np.sort(truth_levels)[:n_used]  # just in case

    errors_pct = []
    for mu_d, mu_t in zip(mu_det_sorted, truth_sorted):
        if mu_t == 0:
            # avoid division by zero, treat as 0% if both zero, 100% otherwise
            err = 0.0 if mu_d == 0 else 100.0
        else:
            err = abs(mu_d - mu_t) / abs(mu_t) * 100.0

        # ROUND to 3 decimal places
        err = round(float(err), 3)
        errors_pct.append(err)

    mean_abs_err = round(float(np.mean(errors_pct)), 3) if errors_pct else 0.0

    return StateLevelBenchmark(
        n_truth=n_truth,
        n_detected_total=Ns,
        n_used=n_used,
        too_few_states=False,
        truth_levels=truth_levels.tolist(),
        detected_levels_used=mu_det_used.tolist(),
        level_errors_pct=errors_pct,
        mean_abs_error_pct=mean_abs_err,
    )
