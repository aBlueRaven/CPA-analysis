from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from .analysis_params import get_int


from .findcp import findcp
from .AHclusterN import AHclusterN
from .EMclusterN import EMclusterN, DELTA_SECONDS
from .BICtestN import BICtestN


ERR_REG = get_int("SEGMENT_EDGE_TRIM")


def _get_entry(Yem: Any, Ng: int, i: int):
    try:
        e = Yem[Ng - 1][i]
        _ = e.state; _ = e.intensity; _ = e.sigma; _ = e.pk; _ = e.nos
        return e
    except Exception:
        pass

    try:
        e = Yem[i][Ng - 1]
        _ = e.state; _ = e.intensity; _ = e.sigma; _ = e.pk; _ = e.nos
        return e
    except Exception as ex:
        raise TypeError("Unrecognized Yem container layout or missing fields.") from ex


def _unique_states_for_Ng(Yem: Any, Ng: int, Ns_max: int) -> Tuple[int, List[Tuple[float, float, float]]]:
    seen = []
    params = []
    for i in range(Ns_max):
        e = _get_entry(Yem, Ng, i)
        mu = float(e.intensity)
        if not any(abs(mu - s) == 0.0 for s in seen):
            seen.append(mu)
            params.append((mu, float(e.sigma), float(e.pk)))
    return len(seen), params


def _selected_bic_weight_half(bic_vals: List[float]) -> float:
    if not bic_vals:
        return float("nan")

    scores = 0.5 * np.asarray(bic_vals, dtype=float)
    best_score = float(np.max(scores))
    weights = np.exp(scores - best_score)
    total = float(np.sum(weights))
    if total <= 0.0 or not np.isfinite(total):
        return float("nan")
    return float(np.max(weights) / total)


def cpbic_analysis(
    data: np.ndarray,
    use_em: bool = True,
    experimental: bool = False,
    return_diagnostics: bool = False,
):
    """
    CP -> AH -> MATLAB-style EM parameter estimation -> BIC selection.

    The experimental flag is accepted to keep simulated/experimental callers
    aligned, but the parameter calculation always follows MATLAB EMclusterN.m.
    """
    if not use_em:
        raise NotImplementedError("use_em=False is not implemented; EM clustering is currently required.")

    x = np.asarray(data, dtype=float).ravel()

    cp = findcp(x)
    Yi = AHclusterN(x, cp, err_reg=ERR_REG)
    for i in range(len(Yi)):
        Yi[i].len = Yi[i].t

    Yem = EMclusterN(Yi)

    bic_vals = BICtestN(Yi, Yem)
    if not bic_vals:
        Ng_best = 1
        bic_value = float("nan")
    else:
        Ng_best = int(np.argmax(bic_vals) + 1)
        bic_value = float(bic_vals[Ng_best - 1])

    bic_weight_half = _selected_bic_weight_half(bic_vals)
    if np.isfinite(bic_weight_half):
        print(f"  BIC selected-model weight (0.5 scaling): {bic_weight_half:.7f}")
    else:
        print("  BIC selected-model weight (0.5 scaling): unavailable")

    Ns_max = len(Yi)
    Ns, params = _unique_states_for_Ng(Yem, Ng_best, Ns_max)

    state_para = np.zeros((Ns, 3), dtype=float)
    for s, (mu, sig, pk) in enumerate(params[:Ns]):
        state_para[s, 0] = mu
        state_para[s, 1] = sig
        state_para[s, 2] = pk

    result = Ns, state_para, cp, Yem, Ng_best, Yi
    if return_diagnostics:
        return result + ({
            "bic_value": bic_value,
            "bic_values": [float(v) for v in bic_vals],
            "bic_weight_half": bic_weight_half,
        },)
    return result
