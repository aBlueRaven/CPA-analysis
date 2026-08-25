"""
Power-law exponents from blinking dwell times - calculations only.

This module contains no plotting and no file loading. Every function takes
plain arrays (or a DataFrame, for the bookkeeping table) and returns numbers,
arrays, or a DataFrame you can inspect. Plot them yourself.

THE MODEL
---------
A pure power law with no cutoff:

    p(t) proportional to t^(-alpha)      for t >= t_min

The downward bend in raw dwell-time histograms comes from the finite movie
length, not from the dots, and it disappears once censored dwells are handled
properly.

CENSORED DWELLS - KEEP THEM
---------------------------
A dwell still running when the movie starts or stops has an unknown true
length: you only know it lasted AT LEAST as long as what you saw. These are
mostly the LONG dwells, so deleting them chops off the tail and fakes a cutoff.

Pass the full set of dwells together with the boolean 'censored' flag. Do not
filter on it. The two kinds of dwell enter the estimator differently:

    fully observed  ->  counts in k AND in the sum
    censored        ->  counts ONLY in the sum

    alpha_hat = 1 + k / sum over ALL dwells above t_min of ln(t / t_min)

So a long censored dwell enlarges the denominator without adding to k, pulling
alpha down - correct, since it is evidence for a fat tail.

t_min
-----
The shortest dwell included. Short dwells are missed by change-point analysis
(too few photons to detect), so that region is not trustworthy. Choose t_min
from the alpha-vs-t_min curve: where it is flat, the answer does not depend on
where you start, and that plateau is the exponent.

Dwell times are treated as continuous. The frame graininess only matters if
t_min is a few frames.

FUNCTIONS
---------
    fit_alpha         point estimate
    bootstrap_alpha   full array of bootstrap replicates (resamples DOTS)
    alpha_vs_tmin     table of alpha against t_min
    kaplan_meier      measured CCDF, including censored dwells
    model_ccdf        fitted power-law CCDF
    ks_distance       largest gap between the two
    gof_pvalue        that gap, calibrated by simulation
    bookkeeping       how much data there is
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Point estimate
# ---------------------------------------------------------------------------

def fit_alpha(t, censored, t_min):
    """Maximum-likelihood power-law exponent, keeping censored dwells.

    t         array of dwell times (s), censored and uncensored together
    censored  boolean array, True if the dwell ran into a movie edge
    t_min     lower cutoff (s)

    Returns a dict with:
        alpha      the exponent
        se_naive   textbook error, (alpha-1)/sqrt(k). Assumes dwells are
                   independent, which they are not - use bootstrap_alpha.
        k          number of fully observed dwells above t_min
        n_used     total dwells above t_min, censored included
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)

    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    k = int(np.sum(~censored))
    n_used = int(t.size)

    if k < 2:
        return {"alpha": np.nan, "se_naive": np.nan, "k": k, "n_used": n_used}

    denom = float(np.sum(np.log(t / t_min)))
    if denom <= 0:
        return {"alpha": np.nan, "se_naive": np.nan, "k": k, "n_used": n_used}

    alpha = 1.0 + k / denom
    return {"alpha": alpha, "se_naive": (alpha - 1.0) / np.sqrt(k),
            "k": k, "n_used": n_used}


# ---------------------------------------------------------------------------
# Error bars
# ---------------------------------------------------------------------------

def bootstrap_alpha(t, censored, trace, t_min, n_boot=500, seed=0):
    """Bootstrap replicates of alpha, resampling DOTS with replacement.

    trace  array of dot identifiers, same length as t

    Draws N dot labels at random with replacement (N = number of dots), pools
    all dwells belonging to the drawn dots, and refits. Repeats n_boot times.

    Dots are resampled rather than individual dwells because dwells from one
    dot are correlated; resampling dwells would treat each as independent
    evidence and give an error bar that is too small.

    Returns the full array of replicates, so you can histogram it. For a 95%
    interval take np.percentile(reps, [2.5, 97.5]).
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    trace = np.asarray(trace)

    keys, inverse = np.unique(trace, return_inverse=True)
    if keys.size < 2:
        return np.array([])

    # Pre-group so the loop does no searching.
    groups = [np.flatnonzero(inverse == i) for i in range(keys.size)]

    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, keys.size, size=keys.size)
        idx = np.concatenate([groups[i] for i in pick])
        a = fit_alpha(t[idx], censored[idx], t_min)["alpha"]
        if np.isfinite(a):
            reps.append(a)
    return np.array(reps)


# ---------------------------------------------------------------------------
# Choosing t_min
# ---------------------------------------------------------------------------

def alpha_vs_tmin(t, censored, trace, t_min_grid, n_boot=300, seed=0):
    """Table of alpha against t_min for one sample and one dwell kind.

    Returns a DataFrame with columns:
        t_min, alpha, lo, hi, k, n_used
    where lo/hi are the 2.5 and 97.5 percentiles of the dot bootstrap.

    Reading the curve: a flat stretch means the answer does not depend on where
    the fit starts, and that plateau value is the exponent. A steady drift with
    no flat region means a pure power law is not describing the data there.
    Widening error bars at large t_min are just the shrinking number of dwells.
    """
    rows = []
    for tm in np.asarray(t_min_grid, dtype=float):
        pt = fit_alpha(t, censored, tm)
        reps = bootstrap_alpha(t, censored, trace, tm,
                               n_boot=n_boot, seed=seed)
        if reps.size:
            lo, hi = np.percentile(reps, [2.5, 97.5])
        else:
            lo = hi = np.nan
        rows.append({"t_min": tm, "alpha": pt["alpha"], "lo": lo, "hi": hi,
                     "k": pt["k"], "n_used": pt["n_used"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def kaplan_meier(t, censored):
    """Measured CCDF: the fraction of dwells lasting at least t.

    The Kaplan-Meier form is used because it can include censored dwells - a
    dwell known only to exceed some length still constrains the curve up to
    that length.

    Returns (x, S), both arrays, suitable for a step plot with where='post'.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    order = np.argsort(t)
    t, censored = t[order], censored[order]

    x = np.unique(t)
    S = np.empty(x.size)
    running = 1.0
    for i, u in enumerate(x):
        at_risk = int(np.sum(t >= u))
        d = int(np.sum((t == u) & (~censored)))
        if at_risk > 0 and d > 0:
            running *= 1.0 - d / at_risk
        S[i] = running
    return x, S


def model_ccdf(x, alpha, t_min):
    """Fitted power-law CCDF, S(t) = (t / t_min)^(-(alpha - 1))."""
    x = np.asarray(x, dtype=float)
    return (x / t_min) ** (-(alpha - 1.0))


# ---------------------------------------------------------------------------
# Goodness of fit
# ---------------------------------------------------------------------------

def ks_distance(t, censored, alpha, t_min):
    """Largest vertical gap between the measured and fitted CCDFs.

        D = max over t >= t_min of | S_measured(t) - S_model(t) |

    On its own D is not interpretable - D = 0.05 may be fine or terrible
    depending on how many dwells there are. Calibrate it with gof_pvalue.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    if np.sum(~censored[keep]) < 2:
        return np.nan
    x, S = kaplan_meier(t[keep], censored[keep])
    return float(np.max(np.abs(S - model_ccdf(x, alpha, t_min))))


def gof_pvalue(t, censored, alpha, t_min, T_movie, n_sim=500, seed=0):
    """Is a straight line an acceptable description?

    Fake datasets are generated that genuinely ARE pure power laws with the
    fitted alpha, with the same number of dwells, each placed at a random point
    in a movie of length T_movie and cut off at the edge, so they suffer the
    same censoring. Each fake dataset gets its own D.

        p = fraction of fake datasets with D_fake >= D_measured

    Read as: how often would real power-law data look at least this bad?
        p above ~0.1   a straight line is acceptable
        p below ~0.05  the data are visibly bent

    Caveat: the simulation can censor any dwell, whereas in real traces only
    the first and last dwell of each movie can be censored. Treat p as a rough
    guide, not a precise number.

    Returns (D_measured, p).
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    n = t.size
    if n < 20 or not np.isfinite(alpha) or alpha <= 1.0:
        return np.nan, np.nan

    D_obs = ks_distance(t, censored, alpha, t_min)
    rng = np.random.default_rng(seed)

    D_sim = []
    for _ in range(n_sim):
        u = rng.random(n)
        t_true = t_min * (1.0 - u) ** (-1.0 / (alpha - 1.0))
        room = T_movie * rng.random(n)          # time left before the edge
        cens = t_true > room
        t_obs = np.where(cens, room, t_true)
        sel = t_obs >= t_min
        if np.sum(~cens[sel]) < 5:
            continue
        d = ks_distance(t_obs[sel], cens[sel], alpha, t_min)
        if np.isfinite(d):
            D_sim.append(d)

    if not D_sim:
        return D_obs, np.nan
    return D_obs, float(np.mean(np.asarray(D_sim) >= D_obs))


# ---------------------------------------------------------------------------
# Bookkeeping
# ---------------------------------------------------------------------------

def bookkeeping(df, t_min=None, T_movie=None, sample_col="sample",
                kind_col="kind", trace_col="trace", t_col="duration",
                censored_col="censored"):
    """How much data there is, and how much survives the t_min cut.

    Worth checking before trusting any exponent: a sample with 40 dwells left
    after the cut carries far less weight than one with 400.

    df        table of dwells; may contain several samples and both kinds
    t_min     optional, adds the columns describing what survives the cut
    T_movie   optional, scalar or {sample_name: seconds}, echoed back so you
              can confirm the movie lengths are what you think they are

    Returns a DataFrame, one row per (sample, kind).
    """
    group_cols = [c for c in (sample_col, kind_col) if c in df.columns]
    rows = []
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(group_cols, key))
        n_all = len(g)
        rec["n_dots"] = g[trace_col].nunique()
        rec["n_dwells"] = n_all
        rec["frac_censored"] = (g[censored_col].sum() / n_all
                                if n_all else np.nan)
        rec["longest_dwell_s"] = g[t_col].max()

        if T_movie is not None:
            if isinstance(T_movie, dict):
                rec["T_movie_s"] = T_movie.get(rec.get(sample_col), np.nan)
            else:
                rec["T_movie_s"] = T_movie

        if t_min is not None:
            sel = g[g[t_col] >= t_min]
            rec["n_above_tmin"] = len(sel)
            rec["n_dots_above_tmin"] = sel[trace_col].nunique()
            rec["frac_kept"] = len(sel) / n_all if n_all else np.nan
        rows.append(rec)

    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)


# ===========================================================================
# Superposition model: dots sharing a distribution of exponents
# ===========================================================================
#
# WHY
# ---
# If every dot has its own exponent alpha_i, the pooled distribution is NOT a
# power law with the average exponent. At long times it drifts towards the
# SMALLEST exponent present, with a slow logarithmic bend on the way. Measured
# with a sliding t_min this shows up as alpha falling and never settling -
# exactly what the on-dwells do.
#
# THE MODEL
# ---------
# Write s = alpha - 1 and let s vary from dot to dot as a Gamma distribution
# with shape a and rate b. A single dot has survival
#
#     S_dot(t) = (t / t_min)^(-s) = exp(-s * u),      u = ln(t / t_min)
#
# Averaging exp(-s u) over the Gamma density gives a closed form:
#
#     S(t) = (1 + u / b)^(-a)
#
# Two fitted numbers, with a direct reading:
#
#     mean exponent   alpha_bar = 1 + a / b
#     spread          sigma_alpha = sqrt(a) / b
#
# STABLE COORDINATES
# ------------------
# Fitting (a, b) directly is badly conditioned, because a -> inf and b -> inf
# at fixed a/b is the pure power law, i.e. the interesting null sits at
# infinity. So the fit is done in
#
#     m  = a / b        (so alpha_bar = 1 + m)
#     cv = 1 / sqrt(a)  (relative spread, sigma_alpha = m * cv)
#
# which puts the pure power law at cv = 0. Then
#
#     S(t) = (1 + m * cv^2 * u)^(-1/cv^2)   ->   (t/t_min)^(-m)  as cv -> 0
#
# CENSORING is handled exactly as for the pure power law: a fully observed
# dwell contributes its density, a censored one contributes its survival.


def superposition_ccdf(x, m, cv, t_min):
    """Ensemble CCDF, S(t) = (1 + m*cv^2*ln(t/t_min))^(-1/cv^2).

    m  = alpha_bar - 1, the mean exponent minus one
    cv = relative spread of the exponent across dots (cv = 0 is a pure
         power law with alpha = 1 + m)
    """
    x = np.asarray(x, dtype=float)
    u = np.log(np.maximum(x, t_min) / t_min)
    if cv <= 0:
        return np.exp(-m * u)
    return np.exp(-np.log1p(m * cv**2 * u) / cv**2)


def _nll_superposition(m, cv, t, censored, t_min):
    """Negative log-likelihood of the superposition model."""
    # Bounds keep the optimizer inside the physically sensible region. Without
    # them it can wander to m -> huge with cv -> 0, where the likelihood is
    # numerically meaningless.
    if not (1e-3 < m < 50.0) or not (1e-3 < cv < 10.0):
        return np.inf
    u = np.log(t / t_min)
    w = m * cv**2 * u
    if np.any(w <= -1.0):
        return np.inf
    # log1p, not log(1 + w): w can be tiny and log(1 + tiny) loses all
    # precision, which is then multiplied by the large factor 1/cv**2.
    lz = np.log1p(w)
    # uncensored: ln p = ln m - ln t - (1/cv^2 + 1) * ln z
    ll = np.sum(np.log(m) - np.log(t[~censored])
                - (1.0 / cv**2 + 1.0) * lz[~censored])
    # censored: ln S = -(1/cv^2) * ln z
    ll += np.sum(-(1.0 / cv**2) * lz[censored])
    return -ll if np.isfinite(ll) else np.inf


def _nll_powerlaw(alpha, t, censored, t_min):
    """Negative log-likelihood of the pure power law, for the LRT."""
    if alpha <= 1.0:
        return np.inf
    u = np.log(t / t_min)
    s = alpha - 1.0
    ll = np.sum(np.log(s) - np.log(t[~censored]) - s * u[~censored])
    ll += np.sum(-s * u[censored])
    return -ll if np.isfinite(ll) else np.inf


def fit_superposition(t, censored, t_min):
    """Fit the superposition model by maximum likelihood.

    Returns a dict with:
        alpha_bar    mean exponent across dots
        sigma_alpha  spread of the exponent across dots
        m, cv        the fitted coordinates (alpha_bar = 1 + m,
                     sigma_alpha = m * cv)
        a, b         the Gamma shape and rate, if you want them
        nll          negative log-likelihood at the optimum
        nll_pl       same for the pure power law
        alpha_pl     the pure power-law exponent
        lrt          2 * (nll_pl - nll), how much the extra parameter buys
        p_lrt        p-value for "the dots all share one exponent"

    The p-value uses the half-chi-square rule appropriate to a null sitting on
    the edge of the allowed range (cv cannot be negative). Small p means the
    spread is real; large p means one common exponent is enough.
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2

    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    k = int(np.sum(~censored))
    if k < 10:
        return {key: np.nan for key in
                ("alpha_bar", "sigma_alpha", "m", "cv", "a", "b",
                 "nll", "nll_pl", "alpha_pl", "lrt", "p_lrt")}

    # pure power law reference (closed form)
    alpha_pl = 1.0 + k / float(np.sum(np.log(t / t_min)))
    nll_pl = _nll_powerlaw(alpha_pl, t, censored, t_min)

    def obj(p):
        return _nll_superposition(np.exp(p[0]), np.exp(p[1]),
                                  t, censored, t_min)

    best = None
    for m0 in (0.2, alpha_pl - 1.0, 1.0):
        for cv0 in (0.1, 0.4, 1.0):
            if m0 <= 0:
                continue
            r = minimize(obj, [np.log(m0), np.log(cv0)],
                         method="Nelder-Mead",
                         options={"xatol": 1e-6, "fatol": 1e-8,
                                  "maxiter": 4000})
            if best is None or r.fun < best.fun:
                best = r

    m, cv = float(np.exp(best.x[0])), float(np.exp(best.x[1]))
    a = 1.0 / cv**2
    b = a / m
    lrt = max(2.0 * (nll_pl - best.fun), 0.0)
    p_lrt = 0.5 * chi2.sf(max(lrt, 0.0), 1)

    return {"alpha_bar": 1.0 + m, "sigma_alpha": m * cv,
            "m": m, "cv": cv, "a": a, "b": b,
            "nll": float(best.fun), "nll_pl": float(nll_pl),
            "alpha_pl": alpha_pl, "lrt": lrt, "p_lrt": p_lrt,
            "k": k, "n_used": int(t.size)}


def bootstrap_superposition(t, censored, trace, t_min, n_boot=200, seed=0):
    """Bootstrap replicates of (alpha_bar, sigma_alpha), resampling DOTS.

    Returns an array of shape (n_replicates, 2): column 0 is alpha_bar,
    column 1 is sigma_alpha. Slower than the power-law bootstrap, since each
    replicate needs a numerical fit - reduce n_boot while exploring.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    trace = np.asarray(trace)

    keys, inverse = np.unique(trace, return_inverse=True)
    if keys.size < 2:
        return np.empty((0, 2))
    groups = [np.flatnonzero(inverse == i) for i in range(keys.size)]

    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, keys.size, size=keys.size)
        idx = np.concatenate([groups[i] for i in pick])
        r = fit_superposition(t[idx], censored[idx], t_min)
        if np.isfinite(r["alpha_bar"]) and np.isfinite(r["sigma_alpha"]):
            reps.append([r["alpha_bar"], r["sigma_alpha"]])
    return np.array(reps)


def ks_distance_superposition(t, censored, m, cv, t_min):
    """Largest gap between the measured CCDF and the superposition model."""
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    if np.sum(~censored[keep]) < 2:
        return np.nan
    x, S = kaplan_meier(t[keep], censored[keep])
    return float(np.max(np.abs(S - superposition_ccdf(x, m, cv, t_min))))


def gof_pvalue_superposition(t, censored, m, cv, t_min, T_movie,
                             n_sim=300, seed=0):
    """Goodness of fit for the superposition model.

    Same idea as gof_pvalue: fake datasets are generated that genuinely ARE
    superpositions with the fitted (m, cv), given the same number of dwells and
    the same movie length, and their deviation is compared with yours.

    Each fake dwell gets its own exponent drawn from the fitted Gamma spread,
    then a dwell time drawn from that dot's power law.

    Returns (D_measured, p). Large p means the model is acceptable.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    n = t.size
    if n < 20 or not np.isfinite(m) or not np.isfinite(cv):
        return np.nan, np.nan

    D_obs = ks_distance_superposition(t, censored, m, cv, t_min)
    rng = np.random.default_rng(seed)
    a = 1.0 / cv**2
    b = a / m

    D_sim = []
    for _ in range(n_sim):
        s = rng.gamma(shape=a, scale=1.0 / b, size=n)   # exponent minus one
        s = np.maximum(s, 1e-6)
        u = rng.exponential(size=n) / s
        # Cap u: dwells far beyond the movie are censored anyway, and exp of a
        # large number overflows.
        u = np.minimum(u, np.log(1e6 * T_movie / t_min))
        t_true = t_min * np.exp(u)
        room = T_movie * rng.random(n)
        cens = t_true > room
        t_obs = np.where(cens, room, t_true)
        sel = t_obs >= t_min
        if np.sum(~cens[sel]) < 5:
            continue
        d = ks_distance_superposition(t_obs[sel], cens[sel], m, cv, t_min)
        if np.isfinite(d):
            D_sim.append(d)

    if not D_sim:
        return D_obs, np.nan
    return D_obs, float(np.mean(np.asarray(D_sim) >= D_obs))


# ===========================================================================
# Truncated power law: a power law with a genuine cutoff
# ===========================================================================
#
# WHY
# ---
# Some dwell distributions really do have a cutoff. On-times often do: a
# competing process terminates the bright period, so long on-dwells are
# suppressed. Off-times usually do not.
#
# A cutoff shows up in the alpha-vs-t_min curve as a steady RISE that never
# flattens - the distribution gets steeper the further out you look. That curve
# will never plateau, because there is nothing flat to find.
#
# THE MODEL
# ---------
#     p(t) proportional to t^(-alpha) * exp(-t / tau)      for t >= t_min
#
# The pure power law is the tau -> infinity limit, so the two are nested and
# the likelihood-ratio test on 1/tau = 0 asks directly whether a cutoff is
# needed. As before this null sits on the edge of the allowed range, so the
# p-value uses the half-chi-square rule.
#
# IDENTIFIABILITY
# ---------------
# A fitted tau comparable to or larger than the movie length T_movie is NOT a
# measurement - it means no cutoff was resolved within the observable range.
# Report it as such rather than quoting the number. fit_truncated returns
# 'tau_over_movie' to make this easy to check.
#
# Censoring is handled exactly as for the other models.


def _truncated_tables(alpha, tau, t_min, t_max, n_grid=4000):
    """Grid, survival values and log-normalization for the truncated model.

    Everything is computed in log space, because t^(-alpha)*exp(-t/tau) spans
    many orders of magnitude and would otherwise overflow.
    """
    grid = np.geomspace(t_min, t_max, n_grid)
    g = -alpha * np.log(grid) - grid / tau
    g_max = float(np.max(g))
    f = np.exp(g - g_max)

    seg = 0.5 * (f[:-1] + f[1:]) * np.diff(grid)
    upper = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    total = upper[0]
    if not np.isfinite(total) or total <= 0:
        return None
    return grid, upper / total, g_max + np.log(total)


def truncated_ccdf(x, alpha, tau, t_min, t_max=None):
    """Fitted truncated power-law CCDF, S(t) = P(T >= t | T >= t_min)."""
    x = np.asarray(x, dtype=float)
    if t_max is None:
        t_max = max(60.0 * tau, 2.0 * float(np.max(x)), 100.0 * t_min)
    tab = _truncated_tables(alpha, tau, t_min, t_max)
    if tab is None:
        return np.full(x.shape, np.nan)
    grid, s_grid, _ = tab
    out = np.interp(np.log(np.clip(x, t_min, t_max)), np.log(grid), s_grid)
    return np.where(x <= t_min, 1.0, out)


def _nll_truncated(alpha, tau, t, censored, t_min, t_max):
    """Negative log-likelihood of the truncated power law."""
    if tau <= 0 or alpha < -5.0 or alpha > 10.0:
        return np.inf
    tab = _truncated_tables(alpha, tau, t_min, t_max)
    if tab is None:
        return np.inf
    grid, s_grid, log_norm = tab

    tu = t[~censored]
    # uncensored: ln p = -alpha*ln t - t/tau - ln(normalization)
    ll = float(np.sum(-alpha * np.log(tu) - tu / tau - log_norm))

    tc = t[censored]
    if tc.size:
        s = np.interp(np.log(np.clip(tc, t_min, t_max)), np.log(grid), s_grid)
        if np.any(s <= 0):
            return np.inf
        ll += float(np.sum(np.log(s)))

    return -ll if np.isfinite(ll) else np.inf


def fit_truncated(t, censored, t_min, t_movie=None):
    """Fit a truncated power law by maximum likelihood, keeping censored dwells.

    Returns a dict with:
        alpha, tau        the fitted exponent and cutoff time (s)
        alpha_pure        the pure power-law exponent, for reference
        nll, nll_pure     negative log-likelihoods
        lrt               2 * (nll_pure - nll), what the cutoff buys
        p_lrt             p-value for "there is no cutoff".
                          Small p means the cutoff is real.
        tau_over_movie    tau / t_movie, if t_movie was given. Above ~1 the
                          cutoff is outside the observable range and should be
                          reported as "not resolved" rather than quoted.
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2

    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    k = int(np.sum(~censored))

    blank = {key: np.nan for key in
             ("alpha", "tau", "alpha_pure", "nll", "nll_pure",
              "lrt", "p_lrt", "tau_over_movie")}
    if k < 10:
        return blank

    alpha_pure = 1.0 + k / float(np.sum(np.log(t / t_min)))
    nll_pure = _nll_powerlaw(alpha_pure, t, censored, t_min)

    t_data_max = float(np.max(t))
    # Bounds keep the fit inside the identifiable region. alpha < 0 would mean
    # a density rising with t, and tau below t_min means the cutoff sits inside
    # the discarded range, where alpha has nothing to constrain it.
    a_lo, a_hi = 0.0, 5.0
    tau_lo, tau_hi = t_min, 1e4 * t_data_max

    def obj(p):
        alpha, tau = p[0], np.exp(p[1])
        if not (a_lo <= alpha <= a_hi) or not (tau_lo <= tau <= tau_hi):
            return np.inf
        t_max = max(60.0 * tau, 2.0 * t_data_max, 100.0 * t_min)
        return _nll_truncated(alpha, tau, t, censored, t_min, t_max)

    best = None
    for a0 in (0.5, 1.0, alpha_pure):
        for tau0 in (3.0 * t_min, 30.0 * t_min, 300.0 * t_min):
            r = minimize(obj, [min(max(a0, a_lo + 1e-3), a_hi - 1e-3),
                               np.log(min(max(tau0, tau_lo * 1.01),
                                          tau_hi * 0.99))],
                         method="Nelder-Mead",
                         options={"xatol": 1e-5, "fatol": 1e-7,
                                  "maxiter": 3000})
            if best is None or r.fun < best.fun:
                best = r

    alpha, tau = float(best.x[0]), float(np.exp(best.x[1]))
    lrt = max(2.0 * (nll_pure - best.fun), 0.0)
    at_bound = bool(alpha < a_lo + 0.01 or alpha > a_hi - 0.01
                    or tau < tau_lo * 1.02 or tau > tau_hi * 0.98)

    return {"alpha": alpha, "tau": tau, "alpha_pure": alpha_pure,
            "nll": float(best.fun), "nll_pure": float(nll_pure),
            "lrt": lrt, "p_lrt": 0.5 * chi2.sf(lrt, 1),
            "tau_over_movie": tau / t_movie if t_movie else np.nan,
            "at_bound": at_bound,
            "k": k, "n_used": int(t.size)}


def profile_tau(t, censored, t_min, tau_grid):
    """Likelihood as a function of the cutoff time, alpha refitted at each tau.

    Use this to see whether the cutoff is a sharp minimum or a shallow dip.
    A curve that simply falls all the way to the largest tau means no cutoff.

    Returns a DataFrame with columns tau, nll, delta_nll, alpha.
    delta_nll is measured from the best point: a rise of about 2 units marks
    the edge of a rough 95% interval for tau.
    """
    from scipy.optimize import minimize_scalar

    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    t_data_max = float(np.max(t))

    rows = []
    for tau in np.asarray(tau_grid, dtype=float):
        t_max = max(60.0 * tau, 2.0 * t_data_max, 100.0 * t_min)
        r = minimize_scalar(
            lambda a: _nll_truncated(a, tau, t, censored, t_min, t_max),
            bounds=(-2.0, 5.0), method="bounded",
            options={"xatol": 1e-5})
        rows.append({"tau": tau, "nll": float(r.fun), "alpha": float(r.x)})

    out = pd.DataFrame(rows)
    out["delta_nll"] = out["nll"] - out["nll"].min()
    return out


def bootstrap_truncated(t, censored, trace, t_min, n_boot=200, seed=0):
    """Bootstrap replicates of (alpha, tau), resampling DOTS.

    Returns an array of shape (n_replicates, 2): column 0 alpha, column 1 tau.
    Slower than the power-law bootstrap - reduce n_boot while exploring.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    trace = np.asarray(trace)

    keys, inverse = np.unique(trace, return_inverse=True)
    if keys.size < 2:
        return np.empty((0, 2))
    groups = [np.flatnonzero(inverse == i) for i in range(keys.size)]

    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, keys.size, size=keys.size)
        idx = np.concatenate([groups[i] for i in pick])
        r = fit_truncated(t[idx], censored[idx], t_min)
        if np.isfinite(r["alpha"]) and np.isfinite(r["tau"]):
            reps.append([r["alpha"], r["tau"]])
    return np.array(reps)


def ks_distance_truncated(t, censored, alpha, tau, t_min):
    """Largest gap between the measured CCDF and the truncated power law."""
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    if np.sum(~censored[keep]) < 2:
        return np.nan
    x, S = kaplan_meier(t[keep], censored[keep])
    return float(np.max(np.abs(S - truncated_ccdf(x, alpha, tau, t_min))))


def gof_pvalue_truncated(t, censored, alpha, tau, t_min, T_movie,
                         n_sim=300, seed=0):
    """Goodness of fit for the truncated power law.

    Same idea as the other goodness-of-fit tests: fake datasets that genuinely
    ARE truncated power laws with the fitted alpha and tau, same number of
    dwells, same movie length and so the same edge effects.

    Sampling uses rejection against the pure power law, which is valid because
    exp(-t/tau) <= 1.

    Returns (D_measured, p). Large p means the model is acceptable.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    n = t.size
    if n < 20 or not np.isfinite(alpha) or not np.isfinite(tau):
        return np.nan, np.nan
    if alpha <= 1.0:
        # the pure power law used as the proposal needs alpha > 1
        alpha_prop = 1.05
    else:
        alpha_prop = alpha

    D_obs = ks_distance_truncated(t, censored, alpha, tau, t_min)
    rng = np.random.default_rng(seed)

    def draw(n_draw):
        out = []
        while len(out) < n_draw:
            u = rng.random(4 * n_draw)
            cand = t_min * (1.0 - u) ** (-1.0 / (alpha_prop - 1.0))
            w = cand ** (alpha_prop - alpha) * np.exp(-cand / tau)
            w = w / np.max(w)
            acc = cand[rng.random(cand.size) < w]
            out.extend(acc.tolist())
        return np.array(out[:n_draw])

    D_sim = []
    for _ in range(n_sim):
        t_true = draw(n)
        room = T_movie * rng.random(n)
        cens = t_true > room
        t_obs = np.where(cens, room, t_true)
        sel = t_obs >= t_min
        if np.sum(~cens[sel]) < 5:
            continue
        d = ks_distance_truncated(t_obs[sel], cens[sel], alpha, tau, t_min)
        if np.isfinite(d):
            D_sim.append(d)

    if not D_sim:
        return D_obs, np.nan
    return D_obs, float(np.mean(np.asarray(D_sim) >= D_obs))


# ===========================================================================
# Cutoff superposition: dots sharing a distribution of cutoff times
# ===========================================================================
#
# WHY
# ---
# fit_truncated gives every dot the SAME cutoff time. If instead each dot has
# its own cutoff - say because it has its own number of surface traps - then
# pooling them smears the sharp exponential knee into a second, gentler power
# law. The measured tail is then heavier than any single exponential allows,
# and fit_truncated will be rejected while under-predicting the long dwells.
#
# THE MODEL
# ---------
# Let lambda = 1/tau_dot be one dot's cutoff rate, varying across dots as a
# Gamma distribution. Averaging exp(-lambda*t) over that spread is a Laplace
# transform and closes:
#
#     p(t) proportional to t^(-alpha) * (1 + t/t_c)^(-beta)
#
# Slope -alpha below t_c, slope -(alpha + beta) above it, with a gradual
# crossover instead of a knee.
#
# STABLE COORDINATES
# ------------------
# Fitting (t_c, beta) directly is badly conditioned: the single-cutoff model is
# the corner t_c -> inf, beta -> inf at fixed t_c/beta, i.e. the interesting
# null sits at infinity. So the fit uses
#
#     tau   = t_c / beta      the cutoff time of the average dot, 1/<lambda>
#     theta = 1 / beta        the spread; theta = 0 means all dots identical
#
#     p(t) proportional to t^(-alpha) * (1 + theta*t/tau)^(-1/theta)
#
# which tends to t^(-alpha)*exp(-t/tau) as theta -> 0. So fit_truncated is
# nested at theta = 0 and the likelihood-ratio test asks directly whether a
# SPREAD of cutoffs is needed. Boundary null again, so the half-chi-square
# rule applies.
#
# The relative spread of cutoff rates across dots is
#
#     CV(lambda) = 1 / sqrt(beta) = sqrt(theta)
#
# WHAT IT DOES NOT TELL YOU
# -------------------------
# This model assumes the spread is BETWEEN dots. A single dot whose own
# termination kinetics are non-exponential produces the same pooled shape.
# To tell those apart, check whether long dwells concentrate in a subset of
# traces or are spread evenly across them - the model cannot do it for you.


def _cutoff_spread_tables(alpha, tau, theta, t_min, t_max, n_grid=4000):
    """Grid, survival values and log-normalization, all in log space."""
    if theta <= 0:
        return _truncated_tables(alpha, tau, t_min, t_max, n_grid)
    if alpha + 1.0 / theta <= 1.05:
        return None                      # tail integral does not converge

    grid = np.geomspace(t_min, t_max, n_grid)
    g = -alpha * np.log(grid) - np.log1p(theta * grid / tau) / theta
    g_max = float(np.max(g))
    f = np.exp(g - g_max)

    seg = 0.5 * (f[:-1] + f[1:]) * np.diff(grid)
    # beyond the grid the density is a power law with exponent alpha + 1/theta
    tail = f[-1] * grid[-1] / (alpha + 1.0 / theta - 1.0)
    upper = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + tail
    total = upper[0]
    if not np.isfinite(total) or total <= 0:
        return None
    return grid, upper / total, g_max + np.log(total)


def cutoff_spread_ccdf(x, alpha, tau, theta, t_min, t_max=None):
    """Fitted CCDF of the cutoff-superposition model."""
    x = np.asarray(x, dtype=float)
    if t_max is None:
        t_max = max(1e4 * t_min, 1e3 * tau, 10.0 * float(np.max(x)))
    tab = _cutoff_spread_tables(alpha, tau, theta, t_min, t_max)
    if tab is None:
        return np.full(x.shape, np.nan)
    grid, s_grid, _ = tab
    out = np.interp(np.log(np.clip(x, t_min, t_max)), np.log(grid), s_grid)
    return np.where(x <= t_min, 1.0, out)


def _nll_cutoff_spread(alpha, tau, theta, t, censored, t_min, t_max):
    """Negative log-likelihood of the cutoff-superposition model."""
    if tau <= 0 or theta < 0 or alpha < -5.0 or alpha > 10.0:
        return np.inf
    tab = _cutoff_spread_tables(alpha, tau, theta, t_min, t_max)
    if tab is None:
        return np.inf
    grid, s_grid, log_norm = tab

    tu = t[~censored]
    if theta <= 0:
        ll = float(np.sum(-alpha * np.log(tu) - tu / tau - log_norm))
    else:
        ll = float(np.sum(-alpha * np.log(tu)
                          - np.log1p(theta * tu / tau) / theta - log_norm))

    tc = t[censored]
    if tc.size:
        s = np.interp(np.log(np.clip(tc, t_min, t_max)), np.log(grid), s_grid)
        if np.any(s <= 0):
            return np.inf
        ll += float(np.sum(np.log(s)))

    return -ll if np.isfinite(ll) else np.inf


def fit_cutoff_spread(t, censored, t_min, t_movie=None):
    """Fit the cutoff-superposition model, keeping censored dwells.

    Returns a dict with:
        alpha, tau      exponent and the average dot's cutoff time, 1/<lambda>
        theta           spread of cutoff rates; 0 means all dots identical
        cv_lambda       relative spread across dots, sqrt(theta)
        beta, t_c       the same thing in the (t_c, beta) form, if wanted
        alpha_tr, tau_tr    the single-cutoff fit, for reference
        nll, nll_tr     negative log-likelihoods
        lrt             2 * (nll_tr - nll), what the spread buys
        p_lrt           p-value for "all dots share one cutoff".
                        Small p means the spread is real.
        tau_over_movie  as in fit_truncated: above ~0.5 the cutoff is not
                        resolvable within the movie
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2

    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    k = int(np.sum(~censored))

    blank = {key: np.nan for key in
             ("alpha", "tau", "theta", "cv_lambda", "beta", "t_c",
              "alpha_tr", "tau_tr", "nll", "nll_tr", "lrt", "p_lrt",
              "tau_over_movie")}
    if k < 10:
        return blank

    tr = fit_truncated(t, censored, t_min, t_movie)
    nll_tr = tr["nll"]
    t_data_max = float(np.max(t))

    # Same reasoning as fit_truncated, plus a bound on theta: with no cutoff at
    # all the model is unidentifiable and theta runs away.
    a_lo, a_hi = 0.0, 5.0
    tau_lo, tau_hi = t_min, 1e4 * t_data_max
    th_lo, th_hi = 1e-4, 20.0

    def obj(p):
        alpha, tau, theta = p[0], np.exp(p[1]), np.exp(p[2])
        if not (a_lo <= alpha <= a_hi) or not (tau_lo <= tau <= tau_hi) \
                or not (th_lo <= theta <= th_hi):
            return np.inf
        t_max = max(1e4 * t_min, 1e3 * tau, 10.0 * t_data_max)
        return _nll_cutoff_spread(alpha, tau, theta, t, censored,
                                  t_min, t_max)

    best = None
    for a0 in (0.5, 1.0, tr["alpha"]):
        for tau0 in (tr["tau"], 10.0 * t_min):
            for th0 in (0.05, 0.3, 1.0):
                if not np.isfinite(tau0) or tau0 <= 0:
                    continue
                start = [min(max(a0, a_lo + 1e-3), a_hi - 1e-3),
                         np.log(min(max(tau0, tau_lo * 1.01), tau_hi * 0.99)),
                         np.log(th0)]
                r = minimize(obj, start, method="Nelder-Mead",
                             options={"xatol": 1e-5, "fatol": 1e-7,
                                      "maxiter": 4000})
                if best is None or r.fun < best.fun:
                    best = r

    alpha = float(best.x[0])
    tau = float(np.exp(best.x[1]))
    theta = float(np.exp(best.x[2]))
    lrt = max(2.0 * (nll_tr - best.fun), 0.0)
    at_bound = bool(alpha < a_lo + 0.01 or alpha > a_hi - 0.01
                    or tau < tau_lo * 1.02 or tau > tau_hi * 0.98
                    or theta > th_hi * 0.98)

    return {"alpha": alpha, "tau": tau, "theta": theta,
            "cv_lambda": np.sqrt(theta),
            "beta": 1.0 / theta, "t_c": tau / theta,
            "alpha_tr": tr["alpha"], "tau_tr": tr["tau"],
            "nll": float(best.fun), "nll_tr": float(nll_tr),
            "lrt": lrt, "p_lrt": 0.5 * chi2.sf(lrt, 1),
            "tau_over_movie": tau / t_movie if t_movie else np.nan,
            "at_bound": at_bound,
            "k": k, "n_used": int(t.size)}


def bootstrap_cutoff_spread(t, censored, trace, t_min, n_boot=200, seed=0):
    """Bootstrap replicates, resampling DOTS.

    Returns an array of shape (n_replicates, 3): alpha, tau, theta.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    trace = np.asarray(trace)

    keys, inverse = np.unique(trace, return_inverse=True)
    if keys.size < 2:
        return np.empty((0, 3))
    groups = [np.flatnonzero(inverse == i) for i in range(keys.size)]

    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        pick = rng.integers(0, keys.size, size=keys.size)
        idx = np.concatenate([groups[i] for i in pick])
        r = fit_cutoff_spread(t[idx], censored[idx], t_min)
        if np.isfinite(r["alpha"]) and np.isfinite(r["tau"]):
            reps.append([r["alpha"], r["tau"], r["theta"]])
    return np.array(reps)


def ks_distance_cutoff_spread(t, censored, alpha, tau, theta, t_min):
    """Largest gap between the measured CCDF and the fitted model."""
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    if np.sum(~censored[keep]) < 2:
        return np.nan
    x, S = kaplan_meier(t[keep], censored[keep])
    return float(np.max(np.abs(S - cutoff_spread_ccdf(x, alpha, tau,
                                                      theta, t_min))))


def gof_pvalue_cutoff_spread(t, censored, alpha, tau, theta, t_min, T_movie,
                             n_sim=300, seed=0):
    """Goodness of fit for the cutoff-superposition model.

    Fake datasets are drawn from the fitted model by rejection against a pure
    power law, which is valid because (1 + theta*t/tau)^(-1/theta) <= 1, then
    given the same movie length so they suffer the same edge effects.

    Returns (D_measured, p). Large p means the model is acceptable.
    """
    t = np.asarray(t, dtype=float)
    censored = np.asarray(censored, dtype=bool)
    keep = t >= t_min
    t, censored = t[keep], censored[keep]
    n = t.size
    if n < 20 or not np.isfinite(alpha) or not np.isfinite(tau):
        return np.nan, np.nan

    D_obs = ks_distance_cutoff_spread(t, censored, alpha, tau, theta, t_min)
    rng = np.random.default_rng(seed)
    alpha_prop = alpha if alpha > 1.0 else 1.05

    def draw(n_draw):
        out = []
        while len(out) < n_draw:
            u = rng.random(4 * n_draw)
            cand = t_min * (1.0 - u) ** (-1.0 / (alpha_prop - 1.0))
            w = cand ** (alpha_prop - alpha) * np.exp(
                -np.log1p(theta * cand / tau) / theta)
            w = w / np.max(w)
            out.extend(cand[rng.random(cand.size) < w].tolist())
        return np.array(out[:n_draw])

    D_sim = []
    for _ in range(n_sim):
        t_true = draw(n)
        room = T_movie * rng.random(n)
        cens = t_true > room
        t_obs = np.where(cens, room, t_true)
        sel = t_obs >= t_min
        if np.sum(~cens[sel]) < 5:
            continue
        d = ks_distance_cutoff_spread(t_obs[sel], cens[sel], alpha, tau,
                                      theta, t_min)
        if np.isfinite(d):
            D_sim.append(d)

    if not D_sim:
        return D_obs, np.nan
    return D_obs, float(np.mean(np.asarray(D_sim) >= D_obs))
