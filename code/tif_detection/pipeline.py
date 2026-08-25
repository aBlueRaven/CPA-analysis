from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile

from CPA_analysis.analysis_params import get_float, get_int
from CPA_analysis.paths import TIF_CSV_DIR, TIF_DATA_DIR, ensure_dir

from .emitter_finder import EmitterFinderResult, emitter_finder, square_crop


def _default_detector_options() -> dict[str, Any]:
    return {
        "sigma_psf": get_float("TIFF_SIGMA_PSF"),
        "pixel_size_nm": get_float("TIFF_PIXEL_SIZE_NM"),
        "dog_sigma_long": get_float("TIFF_DOG_SIGMA_LONG"),
        "edge_margin": get_int("TIFF_EDGE_MARGIN"),
        "detect_threshold": get_float("TIFF_DETECT_THRESHOLD"),
        "detect_footprint": get_int("TIFF_DETECT_FOOTPRINT"),
        "fit_roi": get_int("TIFF_FIT_ROI"),
        "bg_poly_order": get_int("TIFF_BACKGROUND_POLY_ORDER"),
        "d_min": get_float("TIFF_MIN_SEPARATION"),
        "sigma_bounds": (get_float("TIFF_SIGMA_MIN"), get_float("TIFF_SIGMA_MAX")),
        "bg_mask_radius": get_float("TIFF_BACKGROUND_MASK_RADIUS"),
        "extract_roi": get_int("TIFF_EXTRACT_ROI"),
        "sigma_weight": get_float("TIFF_SIGMA_WEIGHT"),
        "drift_blocks": get_int("TIFF_DRIFT_BLOCKS"),
    }


def _read_tiff_stack(path: Path) -> np.ndarray:
    try:
        stack = tifffile.memmap(path)
    except (ValueError, OSError, TypeError):
        try:
            stack = tifffile.imread(path)
        except AttributeError as exc:
            if "newbyteorder" not in str(exc):
                raise
            from PIL import Image, ImageSequence

            with Image.open(path) as image:
                stack = np.stack([np.asarray(frame) for frame in ImageSequence.Iterator(image)])

    stack = np.squeeze(np.asarray(stack))
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    if stack.ndim != 3:
        raise ValueError(
            f"TIFF must contain a single grayscale (frames, y, x) stack; got shape {stack.shape}."
        )
    if stack.shape[-1] in (3, 4):
        raise ValueError("RGB/RGBA TIFF stacks are not supported; select a single grayscale channel.")
    return stack


def _catalogue_frame(result: EmitterFinderResult) -> pd.DataFrame:
    return pd.DataFrame.from_records(result.catalogue)


def _save_overlay(result: EmitterFinderResult, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    mean_image = result.diagnostics.get("detection_images", {}).get("mean")
    if mean_image is None:
        return

    catalogue = result.catalogue
    accepted = catalogue["extractable"]
    fig, ax = plt.subplots(figsize=(8, 8), constrained_layout=True)
    ax.imshow(mean_image, cmap="gray")
    if np.any(~accepted):
        ax.scatter(
            catalogue["x0"][~accepted],
            catalogue["y0"][~accepted],
            s=24,
            facecolors="none",
            edgecolors="tab:red",
            linewidths=0.8,
            label="Rejected candidate",
        )
    if np.any(accepted):
        ax.scatter(
            catalogue["x0"][accepted],
            catalogue["y0"][accepted],
            s=34,
            facecolors="none",
            edgecolors="lime",
            linewidths=1.2,
            label="Extracted emitter",
        )
        for emitter in catalogue[accepted]:
            ax.text(emitter["x0"] + 2, emitter["y0"] + 2, str(emitter["id"] + 1), color="white", fontsize=7)
    ax.set_title("Emitter detection")
    ax.set_axis_off()
    if len(catalogue):
        ax.legend(loc="upper right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def process_tiff(
    tif_path: str | os.PathLike,
    out_dir: str | os.PathLike = TIF_CSV_DIR,
    *,
    include_time: bool = True,
    drift_correct: bool = False,
    save_catalogue: bool = True,
    save_overlay: bool = True,
    detector_options: dict[str, Any] | None = None,
) -> str:
    """Detect emitters in one TIFF and export traces ready for CPA analysis."""
    path = Path(tif_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"TIFF not found: {path}")
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Expected a .tif or .tiff file, got: {path}")

    output_dir = Path(ensure_dir(os.fspath(out_dir))).resolve()
    print(f"[tiff] Reading {path}")
    stack = square_crop(_read_tiff_stack(path))
    print(f"[tiff] Processing {stack.shape[0]} frames of {stack.shape[1]}x{stack.shape[2]}")

    options = _default_detector_options()
    options.update(detector_options or {})
    options["drift_correct"] = drift_correct
    if drift_correct:
        options["drift_blocks"] = min(max(1, int(options["drift_blocks"])), stack.shape[0])
    options.setdefault("return_diagnostics", save_overlay)
    result = emitter_finder(stack, **options)

    if save_catalogue:
        catalogue_path = output_dir / f"{path.stem}_emitters.csv"
        _catalogue_frame(result).to_csv(catalogue_path, index=False)
        print(f"[tiff] Saved emitter catalogue -> {catalogue_path}")
    if save_overlay:
        overlay_path = output_dir / f"{path.stem}_emitters.png"
        _save_overlay(result, overlay_path)
        print(f"[tiff] Saved emitter overlay -> {overlay_path}")

    traces = np.asarray(result.extractable)
    if traces.ndim != 2 or traces.shape[0] == 0:
        raise RuntimeError(
            "Emitter detection completed, but no extractable traces passed quality control. "
            f"Inspect diagnostics in {output_dir}."
        )

    trace_frame = pd.DataFrame(
        traces.T,
        columns=[f"dot_{index}" for index in range(1, traces.shape[0] + 1)],
    )
    if include_time:
        trace_frame.insert(0, "time", np.arange(traces.shape[1], dtype=int))

    trace_path = output_dir / f"{path.stem}.csv"
    trace_frame.to_csv(trace_path, index=False)
    print(f"[tiff] Saved {traces.shape[0]} traces -> {trace_path}")
    return os.fspath(trace_path)


def process_one(
    name: str,
    input_dir: str | os.PathLike = TIF_DATA_DIR,
    out_dir: str | os.PathLike = TIF_CSV_DIR,
    *,
    with_header: bool = True,
    include_time: bool = True,
    track_drift: bool = False,
) -> str:
    """Compatibility wrapper for callers using the former name/input-dir API."""
    if not with_header:
        raise ValueError("The integrated TIFF workflow requires a header for reliable CPA column detection.")
    candidate = Path(input_dir) / name
    if candidate.suffix.lower() not in {".tif", ".tiff"}:
        tif_candidate = candidate.with_suffix(".tif")
        tiff_candidate = candidate.with_suffix(".tiff")
        candidate = tif_candidate if tif_candidate.is_file() else tiff_candidate
    return process_tiff(
        candidate,
        out_dir,
        include_time=include_time,
        drift_correct=track_drift,
    )
