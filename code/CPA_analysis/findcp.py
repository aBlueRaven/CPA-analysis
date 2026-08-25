from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .analysis_params import get_float, get_int


CHANGE_POINT_ALPHA = get_float("CHANGE_POINT_ALPHA")
CHANGE_POINT_MIN_SPACING = get_int("CHANGE_POINT_MIN_SPACING")


def _cri_val(N: int, alpha: float) -> float:
    if N < 3:
        return float("inf")

    yd = -math.log(-0.5 * math.log(alpha))
    x = math.log(N)
    lx = math.log(x)
    a = math.sqrt(2.0 * lx)
    b = 2.0 * lx + math.log(lx)
    return (yd + b) / a


def _lr(k: int, N: int, x: np.ndarray, wvar: float) -> float:
    if k <= 0 or k >= N:
        return float("inf")
    lseg = x[:k]
    rseg = x[k:]
    lvar = np.var(lseg, ddof=1) if lseg.size > 1 else np.nan
    rvar = np.var(rseg, ddof=1) if rseg.size > 1 else np.nan
    try:
        term = N * math.log(wvar) - k * math.log(lvar) - (N - k) * math.log(rvar)
        if not np.isfinite(term) or term < 0:
            return float("inf")
        return abs(math.sqrt(term))
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return float("inf")


def _CPcall(x: np.ndarray) -> Tuple[float, int]:
    N = x.size
    if N < 2:
        return 0.0, 1
    wvar = np.var(x, ddof=1) if N > 1 else np.nan
    ks = np.arange(1, N, dtype=int)
    llrt_vals = np.array([_lr(int(k), N, x, wvar) for k in ks], dtype=float)
    llrt_vals[~np.isfinite(llrt_vals)] = 0.0
    idx = int(np.argmax(llrt_vals))
    return float(llrt_vals[idx]), int(ks[idx])


@dataclass
class _Seg:
    x: np.ndarray
    start0: int
    active: bool


def findcp(data: np.ndarray) -> List[int]:
    x = np.asarray(data, dtype=float).ravel()
    N_total = x.size
    traj: List[_Seg] = [_Seg(x=x, start0=0, active=True)]
    cp: List[int] = []

    change_found = True
    while change_found:
        change_found = False
        i = 0
        while i < len(traj):
            seg = traj[i]
            if seg.active:
                llr_out, k_best = _CPcall(seg.x)
                if llr_out > _cri_val(len(seg.x), 1.0 - CHANGE_POINT_ALPHA):
                    change_found = True
                    cp_idx0 = seg.start0 + (k_best - 1)
                    cp.append(cp_idx0)

                    seg.active = False
                    left_x = seg.x[:k_best]
                    right_x = seg.x[k_best:]
                    traj.append(_Seg(x=left_x, start0=seg.start0, active=True))
                    traj.append(_Seg(x=right_x, start0=seg.start0 + k_best, active=True))
                elif i + 1 < len(traj):
                    nxt = traj[i + 1]
                    if nxt.active:
                        llr_out2, k_best2 = _CPcall(nxt.x)
                        if llr_out2 > _cri_val(len(nxt.x), 1.0 - CHANGE_POINT_ALPHA):
                            cp_idx0 = nxt.start0 + (k_best2 - 1)
                            cp.append(cp_idx0)
                            nxt.active = False
                            left_x = nxt.x[:k_best2]
                            right_x = nxt.x[k_best2:]
                            traj.append(_Seg(x=left_x, start0=nxt.start0, active=True))
                            traj.append(_Seg(x=right_x, start0=nxt.start0 + k_best2, active=True))
                            change_found = True
            i += 1

    cp = sorted(set(cp))
    if not cp:
        return cp

    low_lim = max(1, CHANGE_POINT_MIN_SPACING)
    diffs = np.diff(cp)
    keep = np.ones(len(cp), dtype=bool)
    keep[1:] &= diffs >= low_lim
    cp = [c for c, k in zip(cp, keep) if k]

    return [c for c in cp if (c >= (low_lim - 1)) and (c <= (N_total - low_lim - 1))]
