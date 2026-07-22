from __future__ import annotations

import importlib.util
import os

import numpy as np
import pandas as pd

from analysis_params import get_float, get_int


THIS_DIR = os.path.dirname(os.path.abspath(__file__))

from paths import OVERLAYS_DIR, TIF_CSV_DIR, TIF_DATA_DIR, ensure_dir


def _load_tiff_base_module():
    path = os.path.join(THIS_DIR, "tif_dot_detection_base.py")
    spec = importlib.util.spec_from_file_location("_base_tif_dot_detection", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load old TIFF helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BASE_TIFF = _load_tiff_base_module()


def process_one(
    name: str,
    input_dir: str = TIF_DATA_DIR,
    out_dir: str = TIF_CSV_DIR,
    y_dim: tuple[int, int] = (0, -1),
    x_dim: tuple[int, int] = (0, -1),
    min_sigma: float | None = None,
    max_sigma: float | None = None,
    threshold: float | None = None,
    overlap: float | None = None,
    radius: int | None = None,
    spec_window_size: int | None = None,
    im_window_size: int | None = None,
    with_header: bool = True,
    include_time: bool = True,
    track_drift: bool = False,
    drift_reference_frames: int | None = None,
    drift_max_shift: float | None = None,
) -> str:
    min_sigma = get_float("TIFF_MIN_SIGMA") if min_sigma is None else min_sigma
    max_sigma = get_float("TIFF_MAX_SIGMA") if max_sigma is None else max_sigma
    threshold = get_float("TIFF_THRESHOLD") if threshold is None else threshold
    overlap = get_float("TIFF_OVERLAP") if overlap is None else overlap
    radius = get_int("TIFF_BIG_BLOB_MASK_RADIUS") if radius is None else radius
    spec_window_size = get_int("TIFF_SPECTRA_WINDOW_SIZE") if spec_window_size is None else spec_window_size
    im_window_size = get_int("TIFF_IMAGE_WINDOW_SIZE") if im_window_size is None else im_window_size
    drift_reference_frames = get_int("TIFF_DRIFT_REFERENCE_FRAMES") if drift_reference_frames is None else drift_reference_frames
    drift_max_shift = get_float("TIFF_DRIFT_MAX_SHIFT") if drift_max_shift is None else drift_max_shift
    background_multiplier = get_float("TIFF_BACKGROUND_STD_MULTIPLIER")
    background_stride = max(1, get_int("TIFF_BACKGROUND_SAMPLE_STRIDE"))

    tif_path = os.path.join(input_dir, f"{name}.tif")
    if not os.path.isfile(tif_path):
        raise FileNotFoundError(f"TIFF not found: {tif_path}")

    if _BASE_TIFF._HAS_AICS:
        img = _BASE_TIFF.AICSImage(tif_path)
        img_video = img.data.squeeze()
    else:
        arr = np.asarray(_BASE_TIFF.tif_imread(tif_path))
        img_video = np.squeeze(arr)
        if img_video.ndim == 2:
            img_video = img_video[np.newaxis, ...]

    if img_video.shape[1] != img_video.shape[2]:
        crop = min(img_video.shape[1], img_video.shape[2])
        img_video = img_video[:, 0:crop, 0:crop]

    if track_drift:
        img_video, shifts = _BASE_TIFF.correct_global_drift_stack(
            img_video,
            reference_frames=drift_reference_frames,
            max_shift=drift_max_shift,
        )
        med_dx, med_dy = np.median(shifts, axis=0)
        max_abs = np.max(np.abs(shifts), axis=0)
        print(
            "[tiff] Applied global drift correction "
            f"(median dx={med_dx:.2f}, dy={med_dy:.2f}; "
            f"max |dx|={max_abs[0]:.2f}, |dy|={max_abs[1]:.2f})"
        )

    y0, y1 = y_dim
    x0, x1 = x_dim
    if y1 == -1:
        y1 = img_video.shape[1]
    if x1 == -1:
        x1 = img_video.shape[2]

    temp_avg = img_video.mean(axis=0)
    start_val = min(x0, y0)
    end_val = max(x1, y1)
    if end_val <= start_val:
        start_val, end_val = 0, min(img_video.shape[1], img_video.shape[2])

    f_list = np.arange(start_val, end_val, background_stride, dtype=int)
    j = np.zeros(temp_avg.shape[0], dtype=float)
    for f in f_list:
        j += temp_avg[:, f]
        j += temp_avg[f, :].T
    denom = max(1, len(f_list) * 2)
    j /= denom
    background_val = float(np.mean(j) + background_multiplier * np.std(j))

    zcol = np.zeros(img_video.shape[0], dtype=img_video.dtype)
    for r in range(y0, y1):
        for c in range(x0, x1):
            if temp_avg[r, c] < background_val:
                img_video[:, r, c] = zcol

    selected_area = img_video[:, y0:y1, x0:x1]
    loc_particles = _BASE_TIFF.particle_finder_oem_data(
        selected_area,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        threshold=threshold,
        overlap=overlap,
        radius=radius,
    )
    image_par = selected_area.mean(axis=0)

    overlay_dir = ensure_dir(OVERLAYS_DIR)
    _BASE_TIFF.save_overlay_png(image_par, loc_particles, os.path.join(overlay_dir, f"{name}.png"))

    spectra_stack, _coords = _BASE_TIFF.particle_info_stack(
        selected_area,
        loc_particles,
        spec_window_size=spec_window_size,
        im_window_size=im_window_size,
    )
    traces_TxN = spectra_stack.T
    T, N = traces_TxN.shape if traces_TxN.ndim == 2 else (traces_TxN.shape[0], 0)

    ensure_dir(out_dir)
    out_csv = os.path.join(out_dir, f"{name}.csv")

    if with_header:
        col_names = [str(i) for i in range(1, N + 1)]
        df = pd.DataFrame(traces_TxN, columns=col_names)
        if include_time:
            df.insert(0, "time", np.arange(T, dtype=int))
        df.to_csv(out_csv, index=False)
    else:
        arr = traces_TxN
        if include_time:
            time = np.arange(T, dtype=int).reshape(-1, 1)
            arr = np.hstack([time, traces_TxN]) if N > 0 else time
        np.savetxt(out_csv, arr, delimiter=",", fmt="%.6g")

    return out_csv
