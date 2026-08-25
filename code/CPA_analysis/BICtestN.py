from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .analysis_params import get_int


MAX_STATES_TO_TEST = get_int("MAX_STATES_TO_TEST")

# Safety-only numerical floor. This is intentionally not user-tunable.
_EPS = 1e-12


def _get_entry(Yem: Any, Ng: int, i: int):
    try:
        entry = Yem[Ng - 1][i]
        _ = entry.state; _ = entry.intensity; _ = entry.sigma; _ = entry.pk; _ = entry.prob
        return entry, "py"
    except Exception:
        pass

    try:
        entry = Yem[i][Ng - 1]
        _ = entry.state; _ = entry.intensity; _ = entry.sigma; _ = entry.pk; _ = entry.prob
        return entry, "mat"
    except Exception as e:
        raise TypeError("Unrecognized Yem container layout or missing fields.") from e


def _reconstruct_state_params(Yem: Any, Ng: int, Ns_max: int) -> Dict[int, Tuple[float, float, float]]:
    states: Dict[int, Tuple[float, float, float]] = {}
    for i in range(Ns_max):
        e, _ = _get_entry(Yem, Ng, i)
        s = int(e.state)
        if s not in states:
            states[s] = (float(e.intensity), float(e.sigma), float(e.pk))
    return states


def _segment_prob_from_states(mu_i: float, states: Dict[int, Tuple[float, float, float]], eps: float) -> float:
    val = 0.0
    for yk, stdk, pk in states.values():
        s = max(float(stdk), eps)
        v = (mu_i - yk) / s
        gaus = (1.0 / (np.sqrt(2.0 * np.pi) * s)) * np.exp(-0.5 * v * v)
        val += pk * gaus
    return max(float(val), eps)


def BICtestN(Yi: List[Any], Yem: Any) -> List[float]:
    N = int(sum(seg.t for seg in Yi))
    Ns_max = len(Yi)
    Nst = min(MAX_STATES_TO_TEST, Ns_max)
    bic = np.zeros(Nst, dtype=float)
    eps = _EPS

    G = 1
    ll = 0.0
    llc = 0.0
    states_G = _reconstruct_state_params(Yem, G, Ns_max)

    for i in range(Ns_max):
        e, _ = _get_entry(Yem, G, i)
        mu = float(e.intensity)
        sd = max(float(e.sigma), eps)
        pk = max(float(e.pk), eps)

        xi = np.asarray(Yi[i].tr, dtype=float).ravel()
        v = (xi - mu) / sd
        log_gaus = -0.5 * v * v - np.log(sd) - 0.5 * np.log(2.0 * np.pi)
        ll += float(log_gaus.sum()) + Yi[i].t * np.log(pk)

        prob_i = float(e.prob)
        if not np.isfinite(prob_i) or prob_i <= 0.0 or abs(prob_i - 1.0) < 1e-9:
            prob_i = _segment_prob_from_states(float(Yi[i].intensity), states_G, eps=eps)
        llc += np.log(max(prob_i, eps))

    bic[G - 1] = ll + llc - (3.0 / 2.0) * G * np.log(max(Ns_max, 1))

    for G in range(2, Nst + 1):
        ll = 0.0
        llc = 0.0
        Ncp = 0
        states_G = _reconstruct_state_params(Yem, G, Ns_max)

        for i in range(Ns_max):
            e, _ = _get_entry(Yem, G, i)
            mu = float(e.intensity)
            sd = max(float(e.sigma), eps)
            pk = max(float(e.pk), eps)

            xi = np.asarray(Yi[i].tr, dtype=float).ravel()
            v = (xi - mu) / sd
            log_gaus = -0.5 * v * v - np.log(sd) - 0.5 * np.log(2.0 * np.pi)
            ll += float(log_gaus.sum()) + Yi[i].t * np.log(pk)

            prob_i = float(e.prob)
            if not np.isfinite(prob_i) or prob_i <= 0.0 or abs(prob_i - 1.0) < 1e-9:
                prob_i = _segment_prob_from_states(float(Yi[i].intensity), states_G, eps=eps)
            llc += np.log(max(prob_i, eps))

        prev_state = None
        for k in range(Ns_max):
            e, _ = _get_entry(Yem, G, k)
            s = int(e.state)
            if prev_state is not None and s != prev_state:
                Ncp += 1
            prev_state = s

        if Ncp > 0:
            bic[G - 1] = ll + llc - (3.0 / 2.0) * G * np.log(Ncp) - (Ncp / 2.0) * np.log(max(N, 1))

    return [float(v) for v in bic if v != 0.0]
