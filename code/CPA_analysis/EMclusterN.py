from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .analysis_params import get_float, get_int


DELTA_SECONDS = 1
TOL = get_float("EM_TOLERANCE")
MAX_STATES_TO_TEST = get_int("MAX_STATES_TO_TEST")

# Safety-only constants. These are intentionally not user-tunable parameters.
_MAX_ITERS = 10000
_EPS = 1e-12


@dataclass
class YemEntry:
    state: int
    intensity: float
    sigma: float
    prob: float
    pk: float
    nos: int


def _normal_pdf(x: float, mu: float, sigma: float) -> float:
    sd = max(float(sigma), _EPS)
    v = (float(x) - float(mu)) / sd
    return float((1.0 / (np.sqrt(2.0 * np.pi) * sd)) * np.exp(-0.5 * v * v))


def EMclusterN(Yi: List) -> List[List[YemEntry]]:
    """
    MATLAB-equivalent EM parameter estimation for GaussianEMBIC.

    MATLAB EMclusterN.m estimates yk, stdk, pk, and prob directly from
    segment responsibilities. No extra noise model is applied here.
    """
    Ng_max = len(Yi)
    T = float(sum(seg.t for seg in Yi))
    if T <= 0 or Ng_max == 0:
        return [[]]

    Ngt = min(MAX_STATES_TO_TEST, Ng_max)
    Yem: List[List[YemEntry]] = [[] for _ in range(Ngt)]
    group_hist = [list(seg.group) for seg in Yi]

    for Ng in range(1, Ngt + 1):
        pki = np.zeros((Ng_max, Ng), dtype=float)

        for i in range(Ng_max):
            lab = int(group_hist[i][Ng - 1])
            if 1 <= lab <= Ng:
                pki[i, lab - 1] = 1.0

        old_pki = pki.copy()
        delta_pki = 1.0
        iters = 0
        yk = np.zeros(Ng, dtype=float)
        stdk = np.zeros(Ng, dtype=float)
        pk = np.zeros(Ng, dtype=float)
        prob = np.zeros(Ng_max, dtype=float)
        k_final = np.ones(Ng_max, dtype=int)

        while delta_pki > TOL and iters < _MAX_ITERS:
            for k in range(Ng):
                weights = pki[:, k]
                weight_sum = float(np.sum(weights))
                duration_weight_sum = float(sum(weights[i] * Yi[i].t for i in range(Ng_max)))

                pk[k] = duration_weight_sum / T
                if weight_sum <= _EPS:
                    yk[k] = _EPS
                    stdk[k] = _EPS
                    continue

                # Estimate the state level from raw-point contribution, not one vote per segment.
                yk[k] = float(
                    sum(weights[i] * Yi[i].t * float(Yi[i].intensity) for i in range(Ng_max))
                    / duration_weight_sum
                )

                # MATLAB: stdk(k) is computed from within-segment residuals around each segment mean.
                residual_sum = 0.0
                residual_weight_sum = 0.0
                for i in range(Ng_max):
                    xi = np.asarray(Yi[i].tr, dtype=float).ravel()
                    residual_sum += float(np.sum(weights[i] * (xi - float(Yi[i].intensity)) ** 2))
                    residual_weight_sum += float(weights[i] * xi.size)

                if residual_weight_sum <= _EPS:
                    stdk[k] = _EPS
                else:
                    stdk[k] = float(np.sqrt(max(residual_sum / residual_weight_sum, _EPS)))

            for i in range(Ng_max):
                for k in range(Ng):
                    pki[i, k] = pk[k] * _normal_pdf(float(Yi[i].intensity), yk[k], stdk[k])

                k_class = int(np.argmax(pki[i, :Ng]))
                k_norm = float(np.sum(pki[i, :Ng]))
                prob[i] = max(k_norm, _EPS)
                if k_norm <= _EPS:
                    pki[i, :Ng] = 1.0 / Ng
                else:
                    pki[i, :Ng] /= k_norm
                k_final[i] = k_class + 1

            delta_pki = float(np.sum(np.abs(pki[:, :Ng] - old_pki[:, :Ng])))
            old_pki[:, :Ng] = pki[:, :Ng]
            iters += 1

        nos_val = int(len(np.unique(k_final)))
        Ng_entries: List[YemEntry] = []
        for i in range(Ng_max):
            cls = int(k_final[i]) - 1
            Ng_entries.append(
                YemEntry(
                    state=cls + 1,
                    intensity=float(yk[cls]),
                    sigma=float(max(stdk[cls], _EPS)),
                    prob=float(max(prob[i], _EPS)),
                    pk=float(max(pk[cls], _EPS)),
                    nos=nos_val,
                )
            )

        Yem[Ng - 1] = Ng_entries

    return Yem
