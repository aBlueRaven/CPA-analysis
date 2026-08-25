"""
emitter_finder.py
=================

Sub-pixel localization of blinking single emitters in an EMCCD image stack,
and extraction of their intensity time traces for downstream change-point
analysis (CPA).

Pipeline
--------
    Stage 1  six detection images: mean, temporal std, four temporal percentiles
    Stage 2  difference-of-Gaussians filter applied to each
    Stage 3  candidate detection on the per-pixel max z-score across channels
    Stage 4  sub-pixel Gaussian fit for position and width
    Stage 5  quality flags (nothing is deleted)
    Stage 6  per-frame polynomial background model
    Stage 7  PSF-weighted trace extraction

Constraints imposed by the downstream CPA
-----------------------------------------
The CPA treats each trace sample as an independent Gaussian draw.  Therefore:

  * every frame is processed independently -- no temporal filtering, smoothing,
    or interpolation anywhere in the pipeline;
  * traces are returned in raw ADU -- no normalization, no conversion to
    photoelectrons;
  * drift, if corrected, is handled by translating the extraction *weights*,
    never by resampling the pixel data (resampling correlates the noise).

Input
-----
`emitter_finder` takes an in-memory (T, Y, X) array.  File I/O and any spatial
cropping are the caller's responsibility; see `square_crop`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

__all__ = ["emitter_finder", "EmitterFinderResult", "square_crop"]


# =============================================================================
# helpers
# =============================================================================

def _pbar(iterable, desc, total=None, enable=True):
    """Wrap an iterable in a tqdm progress bar when tqdm is importable.

    tqdm is an optional dependency; the pipeline is functionally identical
    without it.
    """
    if not enable:
        return iterable
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc, total=total, leave=False,
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                           "[{elapsed}<{remaining}]")


def _mad_sigma(x: np.ndarray) -> float:
    """Robust standard deviation from the median absolute deviation.

        sigma = 1.4826 * median(|x - median(x)|)

    The MAD is used in preference to the sample standard deviation because
    every image in this pipeline contains bright outliers (the emitters),
    which would inflate a non-robust estimator.
    """
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))


def _poly_terms(order: int):
    """Exponent pairs (i, j) of a 2-D polynomial basis of total degree <= order."""
    return [(i, j) for i in range(order + 1)
            for j in range(order + 1) if i + j <= order]


def _poly_design(shape, order: int, sel: Optional[np.ndarray] = None):
    """Design matrix of a 2-D polynomial evaluated on a pixel grid.

    Pixel coordinates are mapped to [-1, 1] before evaluation so the normal
    equations stay well conditioned at higher order.
    """
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    xn = (xx - nx / 2.0) / (nx / 2.0)
    yn = (yy - ny / 2.0) / (ny / 2.0)
    terms = _poly_terms(order)
    if sel is None:
        A = np.stack([(xn ** i) * (yn ** j) for i, j in terms], axis=-1)
        return A.reshape(-1, len(terms))
    xs, ys = xn[sel], yn[sel]
    return np.stack([(xs ** i) * (ys ** j) for i, j in terms], axis=-1)


def _fit_smooth_background(img: np.ndarray, order: int = 3, n_iter: int = 6,
                           clip: float = 3.0) -> np.ndarray:
    """Iteratively sigma-clipped 2-D polynomial fit; returns the fitted surface."""
    mask = np.ones(img.shape, bool)
    A_all = _poly_design(img.shape, order)
    for _ in range(n_iter):
        A = A_all[mask.ravel()]
        coef, *_ = np.linalg.lstsq(A, img[mask], rcond=None)
        bg = (A_all @ coef).reshape(img.shape)
        resid = img - bg
        s = _mad_sigma(resid)
        if s <= 0:
            break
        mask = resid < clip * s
    return bg


def _dog(img: np.ndarray, s_short: float, s_long: float) -> np.ndarray:
    """Difference of Gaussians, D = [G(s_short) - G(s_long)] * I.

    The composite kernel K = G(s_short) - G(s_long) has zero integral and is
    centrosymmetric, so constant and linearly sloping backgrounds are both
    annihilated exactly.  The leading surviving term is proportional to the
    background Laplacian,

        D_bg ~= -(s_long^2 - s_short^2)/2 * grad^2 B

    The G(s_short) term simultaneously acts as a matched filter for a Gaussian
    PSF of width s_short.
    """
    return (ndi.gaussian_filter(img, s_short, mode="reflect")
            - ndi.gaussian_filter(img, s_long, mode="reflect"))


def _gauss2d(x, y, x0, y0, sigma):
    """Unit-peak circular 2-D Gaussian."""
    return np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2.0 * sigma ** 2))


def square_crop(stack: np.ndarray, y0: int = 0, x0: int = 0,
                size: Optional[int] = None) -> np.ndarray:
    """Return a square (T, size, size) sub-volume of a (T, Y, X) stack.

    If `size` is None the largest square fitting inside the frame at the given
    origin is used and the surplus rows or columns are discarded.
    """
    if stack.ndim != 3:
        raise ValueError(f"expected (T, Y, X), got shape {stack.shape}")
    _, ny, nx = stack.shape
    if size is None:
        size = min(ny - y0, nx - x0)
    if y0 + size > ny or x0 + size > nx:
        raise ValueError(f"square of size {size} at ({y0}, {x0}) exceeds "
                         f"the frame ({ny}, {nx})")
    return stack[:, y0:y0 + size, x0:x0 + size]


# =============================================================================
# result container
# =============================================================================

@dataclass
class EmitterFinderResult:
    """Container for the pipeline output.  See PIPELINE.md for full field docs.

    Attributes
    ----------
    catalogue : structured ndarray, shape (N,)
        One record per detected candidate, in detection order.  Row i of
        `catalogue` corresponds to row i of `traces`.
    traces : ndarray, shape (N, T), float32
        PSF-weighted flux in ADU.  Every candidate is extracted, including
        those failing quality flags; rows that could not be extracted are NaN.
    diagnostics : dict
        Intermediate products; see PIPELINE.md.
    """
    catalogue: np.ndarray
    traces: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    def _sorted_index(self) -> np.ndarray:
        """Row indices of extractable candidates, ordered by label `id`."""
        ids = self.catalogue["id"]
        idx = np.argsort(ids, kind="stable")
        return idx[ids[idx] >= 0]

    @property
    def extractable(self) -> np.ndarray:
        """(K, T) traces of extractable candidates, sorted by descending total
        integrated intensity.  Row j corresponds to label `id == j`."""
        return self.traces[self._sorted_index()]

    @property
    def extractable_catalogue(self) -> np.ndarray:
        """Catalogue records of extractable candidates, in the same order as
        `extractable`."""
        return self.catalogue[self._sorted_index()]

    def __repr__(self):
        n = len(self.catalogue)
        k = int(self.catalogue["extractable"].sum())
        return (f"<EmitterFinderResult: {n} candidates, {k} extractable, "
                f"{self.traces.shape[1]} frames>")


# =============================================================================
# Stage 1 -- detection images
# =============================================================================

def _stage1_detection_images(stack, percentiles, chunk_px=4000,
                             verbose=False, progress=True):
    """Collapse the time axis into six 2-D detection images.

    Mean and std come from streaming accumulators in float64 (raw values sit
    near 2000 ADU so the sum of squares reaches ~1e10; float32 would lose
    precision to cancellation).  Percentiles require the whole time axis per
    pixel and are computed in pixel blocks to bound the float64 upcast that
    np.percentile performs internally.
    """
    T, ny, nx = stack.shape
    npix = ny * nx
    flat = stack.reshape(T, npix)

    s1 = np.zeros(npix, np.float64)
    s2 = np.zeros(npix, np.float64)
    for t0 in _pbar(range(0, T, 200), "Stage 1  mean/std",
                    total=(T + 199) // 200, enable=progress):
        blk = flat[t0:t0 + 200].astype(np.float64)
        s1 += blk.sum(axis=0)
        s2 += (blk ** 2).sum(axis=0)
    mean = (s1 / T).reshape(ny, nx)
    var = np.maximum(s2 / T - (s1 / T) ** 2, 0.0)
    std = np.sqrt(var).reshape(ny, nx)

    pct = np.empty((len(percentiles), npix), np.float64)
    for p0 in _pbar(range(0, npix, chunk_px), "Stage 1  percentiles",
                    total=(npix + chunk_px - 1) // chunk_px, enable=progress):
        sl = slice(p0, min(p0 + chunk_px, npix))
        pct[:, sl] = np.percentile(flat[:, sl].astype(np.float64),
                                   percentiles, axis=0)
    pct = pct.reshape(len(percentiles), ny, nx)

    names = ["mean", "std"] + [f"p{p:g}" for p in percentiles]
    images = [mean.astype(np.float32), std.astype(np.float32)] + \
             [p.astype(np.float32) for p in pct]
    if verbose:
        print(f"  Stage 1: {len(images)} detection images "
              f"({', '.join(names)})")
    return names, images


# =============================================================================
# Stages 2-3 -- filtering and candidate detection
# =============================================================================

def _stage23_detect(images, names, sigma_psf, sigma_long, threshold,
                    footprint, verbose=False):
    """DoG-filter each channel, z-normalize per channel, merge by per-pixel
    maximum, extract local maxima above threshold.

    The local-maximum footprint must be strictly smaller than d_min.  A larger
    footprint merges close pairs into a single detection; that blend is then
    never proximity-tested and passes as an isolated emitter.
    """
    zmaps, sigmas = [], []
    for img in images:
        d = _dog(img.astype(np.float64), sigma_psf, sigma_long)
        s = _mad_sigma(d)
        sigmas.append(s)
        zmaps.append((d - np.median(d)) / max(s, 1e-12))
    Z = np.stack(zmaps, axis=0)
    zmax = Z.max(axis=0)
    zarg = Z.argmax(axis=0)

    mx = ndi.maximum_filter(zmax, size=footprint, mode="nearest")
    peaks = (zmax == mx) & (zmax > threshold)
    ys, xs = np.nonzero(peaks)

    if verbose:
        print("  Stage 2: sigma_D per channel = " +
              ", ".join(f"{n}:{s:.2f}" for n, s in zip(names, sigmas)))
        print(f"  Stage 3: {len(ys)} candidates at z > {threshold}")
    return ys, xs, zmax, zarg, sigmas


# =============================================================================
# Stage 4 -- sub-pixel localization
# =============================================================================

def _stage4_fit(mean_img, std_img, ys, xs, sigma_psf, roi, mask_radius,
                bg_order, verbose=False, progress=True):
    """Four-parameter Gaussian fit (amplitude, x0, y0, sigma) per candidate.

    The smooth background is removed globally before fitting, so no local
    background plane is required and the model has four parameters rather than
    seven.  A local plane would be estimated from the dozen corner pixels of
    the ROI, whereas the global fit uses ~1e5 pixels.

    Each candidate is fitted on whichever of

        M = mean image, background-subtracted            profile width sigma_p
        V = S^2 - sigma_pix^2 (excess temporal variance)  width sigma_p/sqrt(2)

    carries more signal.  V is the more sensitive channel for low-duty-cycle
    emitters, since the variance contribution scales as a^2 f(1-f) rather than
    f*a.  Its profile is the SQUARE of the PSF, hence narrower by sqrt(2); the
    fitted width is converted back.

    The percentile images are deliberately excluded from fitting: a percentile
    tracks the ON level only while the local ON contrast exceeds the background
    quantile z_p * sigma_pix, so its radial profile flattens at ~1.4 px and a
    Gaussian fit returns a strongly biased width.
    """
    n = len(ys)
    h = roi // 2
    ny, nx = mean_img.shape

    M = mean_img.astype(np.float64) - _fit_smooth_background(
        mean_img.astype(np.float64), bg_order)

    S2 = std_img.astype(np.float64) ** 2
    src_mask = np.ones(S2.shape, bool)
    src_mask[ys, xs] = False
    src_mask = ndi.binary_erosion(src_mask, np.ones((5, 5), bool))
    num = ndi.uniform_filter(np.where(src_mask, S2, 0.0), 31, mode="reflect")
    den = ndi.uniform_filter(src_mask.astype(float), 31, mode="reflect")
    sigma_pix2 = num / np.maximum(den, 1e-6)
    V = S2 - sigma_pix2

    noise_M = _mad_sigma(M)
    noise_V = _mad_sigma(V)
    tree = cKDTree(np.column_stack([ys, xs]))

    out = dict(x0=np.full(n, np.nan), y0=np.full(n, np.nan),
               sigma=np.full(n, np.nan), amplitude=np.full(n, np.nan),
               resid=np.full(n, np.nan), converged=np.zeros(n, bool),
               n_masked=np.zeros(n, int), fit_image=np.zeros(n, "U1"))

    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(float)

    for k in _pbar(range(n), "Stage 4  fitting", total=n, enable=progress):
        yc, xc = ys[k], xs[k]
        if yc - h < 0 or yc + h >= ny or xc - h < 0 or xc + h >= nx:
            continue

        roiM = M[yc - h:yc + h + 1, xc - h:xc + h + 1]
        roiV = V[yc - h:yc + h + 1, xc - h:xc + h + 1]

        good = np.ones(roiM.shape, bool)
        for j in tree.query_ball_point([yc, xc], r=h + mask_radius + 1):
            if j == k:
                continue
            dy, dx = ys[j] - yc, xs[j] - xc
            good &= ((yy - dy) ** 2 + (xx - dx) ** 2) > mask_radius ** 2
        out["n_masked"][k] = int((~good).sum())
        if good.sum() < 12:
            continue

        use_V = (roiV.max() / max(noise_V, 1e-9)) > \
                (roiM.max() / max(noise_M, 1e-9))
        data = roiV if use_V else roiM
        sig0 = sigma_psf / np.sqrt(2.0) if use_V else sigma_psf
        out["fit_image"][k] = "V" if use_V else "M"

        def resid(p):
            A, x0, y0, s = p
            return (A * _gauss2d(xx, yy, x0, y0, s) - data)[good]

        p0 = [max(data[good].max(), 1e-6), 0.0, 0.0, sig0]
        lo = [0.0, -h / 2.0, -h / 2.0, 0.3 * sig0]
        hi = [np.inf, h / 2.0, h / 2.0, 4.0 * sig0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = least_squares(
                    resid, p0, bounds=(lo, hi), loss="soft_l1",
                    f_scale=max(noise_V if use_V else noise_M, 1e-6),
                    max_nfev=200)
        except Exception:
            continue
        if not r.success:
            continue

        _, dx0, dy0, sfit = r.x
        sigma_p = sfit * np.sqrt(2.0) if use_V else sfit

        out["converged"][k] = True
        out["x0"][k] = xc + dx0
        out["y0"][k] = yc + dy0
        out["sigma"][k] = sigma_p
        out["resid"][k] = np.sqrt(np.mean(r.fun ** 2))

        # descriptive amplitude on the mean image, position and width fixed
        gM = _gauss2d(xx, yy, dx0, dy0, sigma_p)
        out["amplitude"][k] = (np.sum(roiM[good] * gM[good])
                               / np.sum(gM[good] ** 2))

    if verbose:
        print(f"  Stage 4: {int(out['converged'].sum())}/{n} fits converged")
    return out, sigma_pix2


# =============================================================================
# Stage 5 -- quality flags
# =============================================================================

def _stage5_flags(cat, d_min, sigma_bounds, edge_margin, shape,
                  roi_frac_max=0.30, verbose=False):
    """Compute per-criterion boolean flags.  Nothing is removed.

    Proximity rejection is a plain distance cut: any candidate having another
    catalogue entry within d_min loses `isolated`.  BOTH members of an
    offending pair are flagged, since each trace contains part of the other's
    signal and there is no basis for preferring one.

    The test is evaluated against every catalogue entry, including entries
    that themselves fail other flags -- a faint emitter still radiates into
    its neighbour's extraction aperture.
    """
    n = len(cat)
    ny, nx = shape
    xy = np.column_stack([cat["x0"], cat["y0"]])
    finite = np.isfinite(xy).all(axis=1)

    isolated = np.zeros(n, bool)
    isolated[finite] = True
    if finite.sum() > 1:
        idx = np.nonzero(finite)[0]
        tree = cKDTree(xy[idx])
        pairs = tree.query_pairs(r=d_min, output_type="ndarray")
        if len(pairs):
            isolated[idx[np.unique(pairs)]] = False

    cat["isolated"] = isolated
    cat["in_field"] = (finite
                       & (cat["x0"] > edge_margin)
                       & (cat["x0"] < nx - edge_margin)
                       & (cat["y0"] > edge_margin)
                       & (cat["y0"] < ny - edge_margin))
    cat["shape_ok"] = ((cat["sigma"] > sigma_bounds[0])
                       & (cat["sigma"] < sigma_bounds[1]))
    cat["roi_clean"] = cat["n_masked"] < roi_frac_max * cat["roi_npix"]
    cat["extractable"] = (cat["converged"] & cat["isolated"] & cat["in_field"]
                          & cat["shape_ok"] & cat["roi_clean"])

    if verbose:
        print("  Stage 5: flag survival")
        for name in ["converged", "roi_clean", "in_field", "shape_ok",
                     "isolated"]:
            print(f"           {name:<14s} {int(cat[name].sum()):5d}/{n}")
        print(f"           {'EXTRACTABLE':<14s} "
              f"{int(cat['extractable'].sum()):5d}/{n}")
    return cat


# =============================================================================
# Stage 6 -- per-frame background model
# =============================================================================

def _stage6_background(stack, ys, xs, order, mask_radius, chunk=200,
                       verbose=False, progress=True):
    """Fit a smooth polynomial surface independently to every frame.

    The source mask is frame-invariant, so the least-squares solution reduces
    to a single precomputed linear operator applied T times:

        c_t = P f_t ,    P = (A^T A)^-1 A^T

    Fitting ~10 coefficients to ~1e5 unmasked pixels gives an average leverage
    of order 1e-4, so the background estimate contributes under 1% of one
    pixel's noise to a trace.  A local annulus (~100 px) would contribute ~12%
    and would additionally be contaminated by neighbours at high density.

    Each frame is fitted alone.  The coefficient series is never smoothed:
    temporal smoothing would correlate adjacent trace samples and violate the
    independence assumed by the CPA.
    """
    T, ny, nx = stack.shape
    keep = np.ones((ny, nx), bool)
    keep[ys, xs] = False
    r = int(np.ceil(mask_radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (yy ** 2 + xx ** 2) <= mask_radius ** 2
    keep = ndi.binary_erosion(keep, disc, border_value=1)

    A = _poly_design((ny, nx), order, sel=keep)
    P = np.linalg.pinv(A)
    idx = np.nonzero(keep.ravel())[0]

    coeffs = np.empty((T, A.shape[1]), np.float64)
    flat = stack.reshape(T, ny * nx)
    for t0 in _pbar(range(0, T, chunk), "Stage 6  background",
                    total=(T + chunk - 1) // chunk, enable=progress):
        blk = flat[t0:t0 + chunk][:, idx].astype(np.float64)
        coeffs[t0:t0 + chunk] = blk @ P.T

    if verbose:
        print(f"  Stage 6: background fitted on {keep.sum()} px "
              f"({100 * keep.mean():.0f}% of field), {A.shape[1]} terms")
    return coeffs, keep


def _background_at(coeffs, pix_y, pix_x, order, shape):
    """Evaluate the per-frame background surface at fixed pixels -> (T, n_pix)."""
    ny, nx = shape
    xn = (np.asarray(pix_x, float) - nx / 2.0) / (nx / 2.0)
    yn = (np.asarray(pix_y, float) - ny / 2.0) / (ny / 2.0)
    B = np.stack([(xn ** i) * (yn ** j) for i, j in _poly_terms(order)],
                 axis=-1)
    return coeffs @ B.T


# =============================================================================
# drift measurement
# =============================================================================

def _measure_drift(stack, n_blocks, verbose=False):
    """Block-wise rigid shift relative to the global mean, by phase correlation.

    Drift is slow, so a block-constant trajectory is both physically adequate
    and computationally convenient: only n_blocks distinct weight arrays are
    required per emitter.
    """
    T = stack.shape[0]
    edges = np.linspace(0, T, n_blocks + 1).astype(int)
    ref = stack.mean(axis=0).astype(np.float64)
    ref -= ref.mean()
    Fref = np.fft.rfft2(ref)
    ny, nx = ref.shape
    shifts = np.zeros((n_blocks, 2))
    for b in range(n_blocks):
        blk = stack[edges[b]:edges[b + 1]].mean(axis=0).astype(np.float64)
        blk -= blk.mean()
        cc = np.fft.irfft2(np.fft.rfft2(blk) * np.conj(Fref), s=ref.shape)
        pk = np.unravel_index(np.argmax(cc), cc.shape)
        dy = pk[0] - ny if pk[0] > ny // 2 else pk[0]
        dx = pk[1] - nx if pk[1] > nx // 2 else pk[1]
        shifts[b] = (dy, dx)
    if verbose:
        print(f"  drift: y range {np.ptp(shifts[:, 0]):.1f} px, "
              f"x range {np.ptp(shifts[:, 1]):.1f} px over {n_blocks} blocks")
    return edges, shifts


# =============================================================================
# Stage 7 -- trace extraction
# =============================================================================

def _stage7_extract(stack, coeffs, cat, sigma_w, roi, bg_order,
                    drift_edges=None, drift_shifts=None, verbose=False,
                    progress=True):
    """PSF-weighted flux estimator, one value per frame per candidate.

        F_t = sum_i w_i (I_it - B_it) / sum_i w_i^2

    w_i is a normalized Gaussian of width sigma_w evaluated at each pixel's
    offset from the sub-pixel centre (x0, y0).  F_t estimates the emitter's
    total flux in ADU.

    ROI size: the weights taper, so signal-to-noise is flat above 5x5 (9.69
    versus 9.70 for 9x9 at sigma_w = 1.5).  Larger ROIs collect additional
    neighbour contamination asymmetrically, since a neighbour lies to one side
    and is therefore sampled by the outer pixels: at 5 px separation an
    equal-brightness neighbour leaks 0.14 sigma_F through a 5x5 ROI but 0.39
    sigma_F through 9x9.
    """
    T, ny, nx = stack.shape
    n = len(cat)
    h = roi // 2
    traces = np.full((n, T), np.nan, np.float32)
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(float)
    use_drift = drift_shifts is not None

    for k in _pbar(range(n), "Stage 7  traces", total=n, enable=progress):
        if not np.isfinite(cat["x0"][k]):
            continue
        xc, yc = int(round(cat["x0"][k])), int(round(cat["y0"][k]))
        if yc - h < 0 or yc + h >= ny or xc - h < 0 or xc + h >= nx:
            continue
        dx0 = cat["x0"][k] - xc
        dy0 = cat["y0"][k] - yc

        patch = stack[:, yc - h:yc + h + 1, xc - h:xc + h + 1] \
            .reshape(T, -1).astype(np.float64)
        bg = _background_at(coeffs, (yc + yy).ravel(), (xc + xx).ravel(),
                            bg_order, (ny, nx))
        sig = patch - bg

        if not use_drift:
            w = np.exp(-((xx - dx0) ** 2 + (yy - dy0) ** 2)
                       / (2.0 * sigma_w ** 2)) / (2 * np.pi * sigma_w ** 2)
            w = w.ravel()
            traces[k] = (sig @ w) / np.sum(w ** 2)
        else:
            for b in range(len(drift_shifts)):
                t0, t1 = drift_edges[b], drift_edges[b + 1]
                sy, sx = drift_shifts[b]
                w = np.exp(-((xx - dx0 - sx) ** 2 + (yy - dy0 - sy) ** 2)
                           / (2.0 * sigma_w ** 2)) / (2 * np.pi * sigma_w ** 2)
                w = w.ravel()
                traces[k, t0:t1] = (sig[t0:t1] @ w) / np.sum(w ** 2)

    if verbose:
        print(f"  Stage 7: {int(np.isfinite(traces[:, 0]).sum())} traces "
              f"x {T} frames extracted")
    return traces


# =============================================================================
# quality control
# =============================================================================

def _blank_aperture_test(stack, coeffs, ys, xs, bg_order, sigma_w, roi,
                         sigma_F, n_blank=40, win=50, min_sep=10.0, seed=0):
    """End-to-end check on Stage 6, using traces at source-free positions.

    A blank aperture contains background only, so after subtraction its trace
    must be white noise; boxcar-smoothing over `win` frames should reduce its
    variance by exactly `win`.  The statistic returned is

        var(smoothed blank) / (sigma_F^2 / win)

    which equals 1 for a fully captured background.  Values above ~3 indicate
    time-varying background surviving into the traces, and bg_poly_order should
    be raised.  Validated against a deliberately unmodellable moving
    background: 37 at order 0, 4.4 at order 6.

    The statistic is intentionally blind to STATIC background error, which
    offsets a trace by a constant and is invisible to change-point analysis.
    """
    T, ny, nx = stack.shape
    rng = np.random.default_rng(seed)
    tree = cKDTree(np.column_stack([xs, ys]))
    pts, guard = [], 0
    while len(pts) < n_blank and guard < 50 * n_blank:
        guard += 1
        p = rng.uniform(roi + 5, min(ny, nx) - roi - 5, 2)
        if tree.query(p)[0] > min_sep:
            pts.append(p)
    if len(pts) < 5 or T <= win:
        return np.nan

    cat = np.zeros(len(pts), dtype=[("x0", "f8"), ("y0", "f8")])
    cat["x0"] = [p[0] for p in pts]
    cat["y0"] = [p[1] for p in pts]
    Tr = _stage7_extract(stack, coeffs, cat, sigma_w, roi, bg_order,
                         verbose=False, progress=False)
    Tr = Tr[np.isfinite(Tr).all(axis=1)]
    if len(Tr) < 5:
        return np.nan
    k = np.ones(win) / win
    sm = np.stack([np.convolve(t, k, mode="valid") for t in Tr])
    return float(np.median(sm.var(axis=1)) / (sigma_F ** 2 / win))


# =============================================================================
# main entry point
# =============================================================================

def emitter_finder(
    stack: np.ndarray,
    *,
    # --- optics -----------------------------------------------------------
    sigma_psf: float = 1.3,
    pixel_size_nm: float = 86.67,
    # --- Stage 1 ----------------------------------------------------------
    percentiles: Sequence[float] = (90.0, 97.0, 99.0, 99.5),
    # --- Stage 2 ----------------------------------------------------------
    dog_sigma_long: float = 8.0,
    edge_margin: int = 16,
    # --- Stage 3 ----------------------------------------------------------
    detect_threshold: float = 3.5,
    detect_footprint: int = 3,
    # --- Stage 4 ----------------------------------------------------------
    fit_roi: int = 9,
    fit_mask_radius: Optional[float] = None,
    bg_poly_order: int = 3,
    # --- Stage 5 ----------------------------------------------------------
    d_min: float = 5.0,
    sigma_bounds: tuple = (1.0, 2.0),
    # --- Stage 6 ----------------------------------------------------------
    bg_mask_radius: float = 5.0,
    # --- Stage 7 ----------------------------------------------------------
    extract_roi: int = 5,
    sigma_weight: float = 1.5,
    drift_correct: bool = False,
    drift_blocks: int = 25,
    # --- misc -------------------------------------------------------------
    return_diagnostics: bool = True,
    verbose: bool = True,
    progress: bool = True,
) -> EmitterFinderResult:
    """Localize blinking emitters and extract PSF-weighted intensity traces.

    Parameters
    ----------
    stack : ndarray, shape (T, Y, X)
        In-memory image stack.  File reading and spatial cropping are the
        caller's responsibility; see `square_crop`.
    sigma_psf : float
        Expected PSF standard deviation in pixels.  Matched filtering is
        second order in this parameter: any value within ~15% of the truth
        costs under 1% in detection SNR.
    pixel_size_nm : float
        Sample-plane pixel size.  Recorded in diagnostics; not used in the
        computation.
    percentiles : sequence of float
        Temporal percentile bank for Stage 1.  A percentile image is
        independent of duty cycle for f > 1 - p/100, which is what makes
        low-duty emitters detectable; the bank exists because f is unknown
        a priori.
    dog_sigma_long : float
        Long Gaussian of the DoG.  8.0 retains 95% of the signal and costs
        1.3% in SNR relative to an infinitely wide second kernel, while
        holding background leakage to ~6% of the detection threshold.
    edge_margin : int
        Candidates closer than this to the border lose `in_field`.  Set by the
        DoG boundary bias, which reaches -1 sigma_D in the outermost 4 px.
    detect_threshold : float
        In units of each channel's own MAD-based sigma.  In a
        confusion-limited field this is a selection criterion, not a
        significance test: the floor is set by overlapping faint sources
        rather than photon statistics, so increasing T does not lower the
        detection limit.
    detect_footprint : int
        Local-maximum footprint.  Must be strictly smaller than d_min.
    fit_roi : int
        Stage 4 fitting ROI (odd).  9x9 spans +/-3.08 sigma_p and encloses
        99.6% of the flux.  Unlike the extraction ROI this must be large,
        because least squares weights every included pixel equally in the
        residual and needs pixels at 2-3 sigma_p to constrain the width.
    fit_mask_radius : float or None
        Radius around catalogued neighbours excluded from the Stage 4 fit.
        Defaults to 2.5 * sigma_psf.
    bg_poly_order : int
        Degree of the 2-D polynomial background, used both for the static
        Stage 4 subtraction and the per-frame Stage 6 model.
    d_min : float
        Minimum permitted separation in pixels.  Both members of a closer pair
        lose `isolated`.  With a 5x5 extraction ROI an equal-brightness
        neighbour leaks 0.14 sigma_F at 5 px and 0.75 sigma_F at 4 px --
        respectively 2% and 9% of a typical ON/OFF step.
    sigma_bounds : tuple
        Accepted range of fitted PSF width in pixels.  Principally a blend
        detector: two comparable emitters at separation d fit to
        sqrt(sigma_p^2 + d^2/4).
    bg_mask_radius : float
        Radius around each catalogue entry excluded from the Stage 6 fit.
    extract_roi : int
        Stage 7 extraction ROI (odd).  5 is recommended; see _stage7_extract.
    sigma_weight : float
        Width of the extraction weight function, slightly broader than
        sigma_psf to tolerate residual drift.
    drift_correct : bool
        If True, measure a block-wise drift trajectory and translate the
        extraction WEIGHTS accordingly.  Pixel data is never resampled.
    drift_blocks : int
        Number of blocks in the drift trajectory.

    Returns
    -------
    EmitterFinderResult
        `.catalogue`, `.traces`, `.extractable`, `.extractable_catalogue`,
        `.diagnostics`.  See PIPELINE.md for the full field description.

    Notes
    -----
    Every candidate is extracted regardless of its flags, so thresholds can be
    revised from the catalogue without re-running the pipeline.  Extractable
    candidates are labelled `id` = 0, 1, 2, ... in order of decreasing total
    integrated trace intensity; non-extractable candidates carry `id` = -1.
    """
    stack = np.asarray(stack)
    if stack.ndim != 3:
        raise ValueError(f"expected a (T, Y, X) stack, got shape {stack.shape}")
    if extract_roi % 2 == 0 or fit_roi % 2 == 0:
        raise ValueError("ROI sizes must be odd so they can be centred")
    if detect_footprint >= d_min:
        raise ValueError(
            f"detect_footprint ({detect_footprint}) must be smaller than "
            f"d_min ({d_min}); otherwise close pairs merge into a single "
            f"detection, are never proximity-tested, and pass as isolated.")
    if fit_mask_radius is None:
        fit_mask_radius = 2.5 * sigma_psf

    T, ny, nx = stack.shape
    if verbose:
        print(f"emitter_finder: {T} frames of {ny}x{nx}")

    # ---- Stage 1 ---------------------------------------------------------
    names, images = _stage1_detection_images(stack, percentiles,
                                             verbose=verbose,
                                             progress=progress)
    mean_img, std_img = images[0], images[1]

    # ---- Stages 2-3 ------------------------------------------------------
    ys, xs, zmax, zarg, sigmas_D = _stage23_detect(
        images, names, sigma_psf, dog_sigma_long, detect_threshold,
        detect_footprint, verbose=verbose)
    n = len(ys)
    if n == 0:
        raise RuntimeError("no candidates detected; lower detect_threshold")

    # ---- Stage 4 ---------------------------------------------------------
    fit, sigma_pix2 = _stage4_fit(mean_img, std_img, ys, xs, sigma_psf,
                                  fit_roi, fit_mask_radius, bg_poly_order,
                                  verbose=verbose, progress=progress)

    sigma_pix = float(np.sqrt(np.median(sigma_pix2)))
    sum_w2 = 1.0 / (4.0 * np.pi * sigma_weight ** 2)
    sigma_F = sigma_pix / np.sqrt(sum_w2)

    # ---- catalogue -------------------------------------------------------
    dtype = [("id", "i4"), ("y_pix", "i4"), ("x_pix", "i4"),
             ("x0", "f8"), ("y0", "f8"), ("sigma", "f8"),
             ("amplitude", "f8"), ("resid", "f8"),
             ("n_masked", "i4"), ("roi_npix", "i4"), ("fit_image", "U1"),
             ("z_max", "f8"), ("z_channel", "U8"),
             ("converged", "?"), ("isolated", "?"), ("in_field", "?"),
             ("shape_ok", "?"), ("roi_clean", "?"), ("extractable", "?"),
             ("total_intensity", "f8"), ("sigma_noise", "f8"),
             ("sigma_pred", "f8"), ("qc_ratio", "f8")]
    cat = np.zeros(n, dtype=dtype)
    cat["id"] = -1
    cat["y_pix"], cat["x_pix"] = ys, xs
    for key in ["x0", "y0", "sigma", "amplitude", "resid", "n_masked",
                "converged", "fit_image"]:
        cat[key] = fit[key]
    cat["roi_npix"] = fit_roi * fit_roi
    cat["z_max"] = zmax[ys, xs]
    cat["z_channel"] = np.array(names, dtype="U8")[zarg[ys, xs]]

    # ---- Stage 5 ---------------------------------------------------------
    cat = _stage5_flags(cat, d_min, sigma_bounds, edge_margin, (ny, nx),
                        verbose=verbose)

    # ---- Stage 6 ---------------------------------------------------------
    coeffs, bg_keep = _stage6_background(stack, ys, xs, bg_poly_order,
                                         bg_mask_radius, verbose=verbose,
                                         progress=progress)

    d_edges = d_shifts = None
    if drift_correct:
        d_edges, d_shifts = _measure_drift(stack, drift_blocks,
                                           verbose=verbose)

    # ---- Stage 7 ---------------------------------------------------------
    traces = _stage7_extract(stack, coeffs, cat, sigma_weight, extract_roi,
                             bg_poly_order, d_edges, d_shifts,
                             verbose=verbose, progress=progress)

    # ---- per-trace statistics -------------------------------------------
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cat["total_intensity"] = np.nansum(traces, axis=1)
        d1 = np.diff(traces, axis=1)
        med = np.nanmedian(d1, axis=1, keepdims=True)
        cat["sigma_noise"] = (1.4826 * np.nanmedian(np.abs(d1 - med), axis=1)
                              / np.sqrt(2.0))
    cat["sigma_pred"] = sigma_F
    cat["qc_ratio"] = cat["sigma_noise"] / sigma_F

    # ---- label extractable candidates by descending total intensity ------
    extracted = np.isfinite(traces).all(axis=1)
    ok = np.nonzero(cat["extractable"] & extracted)[0]
    order = ok[np.argsort(-cat["total_intensity"][ok], kind="stable")]
    cat["id"][order] = np.arange(len(order))
    cat["extractable"] = cat["id"] >= 0

    blank_excess = _blank_aperture_test(stack, coeffs, ys, xs, bg_poly_order,
                                        sigma_weight, extract_roi, sigma_F)
    if verbose:
        verdict = "OK" if blank_excess < 3 else "BACKGROUND NOT CAPTURED"
        print(f"  QC: blank-aperture excess variance = {blank_excess:.2f} "
              f"({verdict})")
        print(f"  {len(order)} extractable traces labelled id = 0 ... "
              f"{max(len(order) - 1, 0)}")

    diag = {}
    if return_diagnostics:
        diag = dict(
            detection_images=dict(zip(names, images)),
            sigma_D=dict(zip(names, sigmas_D)),
            bg_coeffs=coeffs,
            bg_mask=bg_keep,
            sigma_pix=sigma_pix,
            sigma_F=sigma_F,
            drift_shifts=d_shifts,
            blank_excess_variance=blank_excess,
            pixel_size_nm=pixel_size_nm,
            params=dict(sigma_psf=sigma_psf, dog_sigma_long=dog_sigma_long,
                        detect_threshold=detect_threshold,
                        detect_footprint=detect_footprint, d_min=d_min,
                        fit_roi=fit_roi, extract_roi=extract_roi,
                        sigma_weight=sigma_weight,
                        bg_poly_order=bg_poly_order,
                        edge_margin=edge_margin,
                        sigma_bounds=sigma_bounds),
        )

    return EmitterFinderResult(catalogue=cat, traces=traces, diagnostics=diag)
