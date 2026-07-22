# tif_dot_detection.py
from __future__ import annotations
import os, argparse
from math import sqrt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from paths import TIF_DATA_DIR, TIF_CSV_DIR, OVERLAYS_DIR, ensure_dir

# Prefer AICSImage (as in notebook); fallback to tifffile
try:
    from aicsimageio import AICSImage
    _HAS_AICS = True
except Exception:
    _HAS_AICS = False
    from tifffile import imread as tif_imread

import cv2
from skimage.feature import blob_log
from skimage.draw import disk  # (kept if you later add ROI masks)

# ---------------- notebook-equivalent helpers ----------------

def particle_finder_oem_data(oem_data: np.ndarray,
                             min_sigma=2, max_sigma=30,
                             threshold=0.01, overlap=0.05,
                             radius=50) -> dict[int, list[float]]:
    """
    Notebook-matched detector:
      1) mean projection → 8-bit
      2) detect very big blobs to mask them out
      3) LoG in [min_sigma, max_sigma] and keep centers not in big-mask
    Returns {idx: [y, x]}.
    """
    # mean projection → uint8
    mean_img = oem_data.mean(axis=0)
    norm = mean_img.max() - mean_img.min() + 1e-12
    image_gray = (255.0 * (mean_img - mean_img.min()) / norm).astype("uint8")

    # mask bigger particles
    big = blob_log(image_gray, min_sigma=max_sigma, threshold=threshold, overlap=overlap)
    mask = np.zeros(image_gray.shape, dtype=np.uint8)
    for i in range(len(big)):
        xc, yc = int(big[i, 1]), int(big[i, 0])
        cv2.circle(mask, (xc, yc), radius, 255, -1)

    # detect targets
    blobs = blob_log(image_gray, min_sigma=min_sigma, max_sigma=max_sigma,
                     threshold=threshold, overlap=overlap)
    if blobs.size == 0:
        return {}
    blobs[:, 2] = blobs[:, 2] * sqrt(2)  # keep notebook step

    out, j = {}, 0
    for c in range(blobs.shape[0]):
        y, x = float(blobs[c][0]), float(blobs[c][1])
        if mask[int(y), int(x)] != 255:
            out[j] = [y, x]
            j += 1
    return out

def Spectra_Window(hyper_image: np.ndarray, xpos: float, ypos: float, spec_window_size: int = 2):
    # Match notebook indexing: hyper_image[:, int(x-..):int(x+..), int(y-..):int(y+..)]
    x0 = int(xpos - spec_window_size / 2)
    x1 = int(xpos + spec_window_size / 2)
    y0 = int(ypos - spec_window_size / 2)
    y1 = int(ypos + spec_window_size / 2)
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(hyper_image.shape[1], x1)
    y1 = min(hyper_image.shape[2], y1)
    return hyper_image[:, x0:x1, y0:y1].mean(axis=(1, 2))

def Image_Window(image_2d: np.ndarray, xpos: float, ypos: float, im_window_size: int = 16):
    x0 = int(xpos - im_window_size / 2)
    x1 = int(xpos + im_window_size / 2)
    y0 = int(ypos - im_window_size / 2)
    y1 = int(ypos + im_window_size / 2)
    x0 = max(0, x0); y0 = max(0, y0)
    x1 = min(image_2d.shape[0], x1)
    y1 = min(image_2d.shape[1], y1)
    return image_2d[x0:x1, y0:y1]

def particle_info_stack(hyper_img: np.ndarray,
                        loc_particles: dict[int, list[float]],
                        spec_window_size: int = 2,
                        im_window_size: int = 16):
    """
    Returns spectra_stack (N, T) and coords (N, 2) like the notebook; later we save spectra_stack.T.
    """
    image_mean = hyper_img.mean(axis=0)
    T = hyper_img.shape[0]
    spectra_rows, coords = [], []

    for j in range(len(loc_particles)):
        xc, yc = loc_particles[j]
        one_spec = Spectra_Window(hyper_img, xc, yc, spec_window_size=spec_window_size)  # (T,)
        stamp = Image_Window(image_mean, xc, yc, im_window_size=im_window_size)
        if stamp.shape == (im_window_size, im_window_size):
            spectra_rows.append(one_spec)
            coords.append([xc, yc])

    if not spectra_rows:
        return np.zeros((0, T), dtype=float), np.zeros((0, 2), dtype=float)

    return np.vstack(spectra_rows), np.vstack(coords)

def save_overlay_png(image_par: np.ndarray, loc_particles: dict[int, list[float]], out_png: str):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)
    for ax in (ax0, ax1):
        ax.imshow(image_par, cmap="gray")
    ax0.set_title("Original Image", fontsize=18)
    ax1.set_title("Particle Finder", fontsize=18)
    for idx in range(len(loc_particles)):
        y, x = loc_particles[idx]
        circ = plt.Circle((x, y), 2, color='red', linewidth=2, fill=False)
        ax1.add_patch(circ)
        ax1.text(x + 5, y + 5, str(idx), color='white', fontsize=10)
    # mimic clim(100,120)
    for im in ax1.get_images() + ax0.get_images():
        im.set_clim(100, 120)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close(fig)


def _registration_image(frame: np.ndarray) -> np.ndarray:
    img = np.asarray(frame, dtype=np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(img, [1, 99])
    if hi > lo:
        img = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
    else:
        img = img - float(np.mean(img))
    img = cv2.GaussianBlur(img.astype(np.float32, copy=False), (0, 0), 2.0)
    return np.ascontiguousarray(img, dtype=np.float32)


def correct_global_drift_stack(
    stack: np.ndarray,
    reference_frames: int = 20,
    max_shift: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align a TIFF stack for global XY drift using phase correlation.

    This handles stage/sample drift where the whole field translates. It does
    not model non-rigid background motion; that would need local optical flow.
    """
    video = np.asarray(stack)
    if video.ndim != 3 or video.shape[0] < 2:
        return video, np.zeros((video.shape[0] if video.ndim > 0 else 0, 2), dtype=float)

    n_ref = max(1, min(int(reference_frames), video.shape[0]))
    reference = _registration_image(np.mean(video[:n_ref], axis=0))
    window = cv2.createHanningWindow((reference.shape[1], reference.shape[0]), cv2.CV_32F)

    corrected = np.empty_like(video)
    shifts = np.zeros((video.shape[0], 2), dtype=float)

    for idx, frame in enumerate(video):
        moving = _registration_image(frame)
        (dx, dy), response = cv2.phaseCorrelate(reference, moving, window)

        if not np.isfinite(dx) or not np.isfinite(dy) or response <= 0:
            dx = dy = 0.0

        dx = float(np.clip(dx, -max_shift, max_shift))
        dy = float(np.clip(dy, -max_shift, max_shift))
        shifts[idx] = (dx, dy)

        matrix = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        corrected[idx] = cv2.warpAffine(
            frame,
            matrix,
            (frame.shape[1], frame.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    return corrected, shifts

# ---------------- main pipeline ----------------

def process_one(
    name: str,
    input_dir: str = TIF_DATA_DIR,
    out_dir: str = TIF_CSV_DIR,
    y_dim: tuple[int, int] = (0, -1),
    x_dim: tuple[int, int] = (0, -1),
    min_sigma: float = 2,
    max_sigma: float = 30,
    threshold: float = 0.02,
    overlap: float = 0.1,
    radius: int = 50,
    spec_window_size: int = 1,
    im_window_size: int = 16,
    with_header: bool = True,
    include_time: bool = True,
    track_drift: bool = False,
    drift_reference_frames: int = 20,
    drift_max_shift: float = 50.0,
) -> str:
    """
    Load ./tif_data/<name>.tif, run notebook-equivalent detection & extraction,
    save CSV to ./data_folder/<name>.csv.
    Defaults:
      - with_header=True  → header row "time,1,2,...,N"
      - include_time=True → first column is 'time' (0..T-1)
    Also saves overlay PNG to ./data_folder/overlays/<name>.png.
    Returns path to CSV.
    """
    tif_path = os.path.join(input_dir, f"{name}.tif")
    if not os.path.isfile(tif_path):
        raise FileNotFoundError(f"TIFF not found: {tif_path}")

    # load stack (T, Y, X)
    if _HAS_AICS:
        img = AICSImage(tif_path)
        img_video = img.data.squeeze()
    else:
        arr = np.asarray(tif_imread(tif_path))
        img_video = np.squeeze(arr)
        if img_video.ndim == 2:
            img_video = img_video[np.newaxis, ...]

    # crop to square if needed (notebook step)
    if img_video.shape[1] != img_video.shape[2]:
        crop = min(img_video.shape[1], img_video.shape[2])
        img_video = img_video[:, 0:crop, 0:crop]

    if track_drift:
        img_video, shifts = correct_global_drift_stack(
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

    # ROI bounds
    y0, y1 = y_dim
    x0, x1 = x_dim
    if y1 == -1: y1 = img_video.shape[1]
    if x1 == -1: x1 = img_video.shape[2]

    # background from mean slices (mean + 3*std), same as notebook
    temp_avg = img_video.mean(axis=0)
    start_val = min(x0, y0)
    end_val = max(x1, y1)
    if end_val <= start_val:
        start_val, end_val = 0, min(img_video.shape[1], img_video.shape[2])
    f_list = np.arange(start_val, end_val, 25, dtype=int)
    j = np.zeros(temp_avg.shape[0], dtype=float)
    for f in f_list:
        j += temp_avg[:, f]
        j += temp_avg[f, :].T
    denom = max(1, len(f_list) * 2)
    j /= denom
    background_val = float(np.mean(j) + 3.0 * np.std(j))

    # zero pixels below background across ALL frames in ROI
    zcol = np.zeros(img_video.shape[0], dtype=img_video.dtype)
    for r in range(y0, y1):
        for c in range(x0, x1):
            if temp_avg[r, c] < background_val:
                img_video[:, r, c] = zcol

    # select area & detect
    selected_area = img_video[:, y0:y1, x0:x1]
    loc_particles = particle_finder_oem_data(
        selected_area,
        min_sigma=min_sigma, max_sigma=max_sigma,
        threshold=threshold, overlap=overlap, radius=radius
    )
    image_par = selected_area.mean(axis=0)

   
    # save overlay PNG under data/experimental/tif/overlays
    overlay_dir = ensure_dir(OVERLAYS_DIR)
    save_overlay_png(image_par, loc_particles, os.path.join(overlay_dir, f"{name}.png"))

    # build spectra stack (N, T) then transpose to (T, N)
    spectra_stack, coords = particle_info_stack(
        selected_area, loc_particles,
        spec_window_size=spec_window_size, im_window_size=im_window_size
    )
    traces_TxN = spectra_stack.T  # rows=time, cols=dot
    T, N = traces_TxN.shape if traces_TxN.ndim == 2 else (traces_TxN.shape[0], 0)

    # write CSV to data_folder
    ensure_dir(out_dir)
    out_csv = os.path.join(out_dir, f"{name}.csv")

    if with_header:
        # Header: time (optional) + dot columns labeled 1..N
        col_names = [str(i) for i in range(1, N + 1)]
        df = pd.DataFrame(traces_TxN, columns=col_names)
        if include_time:
            df.insert(0, "time", np.arange(T, dtype=int))
        df.to_csv(out_csv, index=False)
    else:
        # Headerless; optionally prepend time column
        arr = traces_TxN
        if include_time:
            time = np.arange(T, dtype=int).reshape(-1, 1)
            arr = np.hstack([time, traces_TxN]) if N > 0 else time
        np.savetxt(out_csv, arr, delimiter=",", fmt="%.6g")

    return out_csv

# ---------------- CLI ----------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TIFF → CSV dot traces (notebook-equivalent).")
    ap.add_argument("--name", required=True, help="Base name (without .tif) in ./tif_data/")
    ap.add_argument("--input-dir", default=TIF_DATA_DIR, help="Folder with .tif files")
    ap.add_argument("--out-dir", default=TIF_CSV_DIR, help="Folder to write extracted CSV files")
    ap.add_argument("--y0", type=int, default=0)
    ap.add_argument("--y1", type=int, default=-1)
    ap.add_argument("--x0", type=int, default=0)
    ap.add_argument("--x1", type=int, default=-1)
    ap.add_argument("--min-sigma", type=float, default=2.0)
    ap.add_argument("--max-sigma", type=float, default=30.0)
    ap.add_argument("--threshold", type=float, default=0.02)
    ap.add_argument("--overlap", type=float, default=0.1)
    ap.add_argument("--radius", type=int, default=50)
    ap.add_argument("--spec-window", type=int, default=2)
    ap.add_argument("--im-window", type=int, default=16)
    ap.add_argument("--track-drift", action="store_true", default=False,
                    help="Align frames for global XY drift before particle detection/extraction")
    ap.add_argument("--drift-reference-frames", type=int, default=20,
                    help="Number of initial frames averaged as drift reference")
    ap.add_argument("--drift-max-shift", type=float, default=50.0,
                    help="Maximum allowed drift correction in pixels per axis")

    # Defaults: WITH header, WITH time
    ap.add_argument("--no-header", action="store_true", default=False,
                    help="Write CSV without header row")
    ap.add_argument("--no-time", action="store_true", default=False,
                    help="Do not include time column")

    args = ap.parse_args()

    y_dim = (args.y0, args.y1)
    x_dim = (args.x0, args.x1)

    out_csv = process_one(
        name=args.name,
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        y_dim=y_dim, x_dim=x_dim,
        min_sigma=args.min_sigma, max_sigma=args.max_sigma,
        threshold=args.threshold, overlap=args.overlap, radius=args.radius,
        spec_window_size=args.spec_window, im_window_size=args.im_window,
        with_header=not args.no_header,
        include_time=not args.no_time,
        track_drift=args.track_drift,
        drift_reference_frames=args.drift_reference_frames,
        drift_max_shift=args.drift_max_shift,
    )
    print(f"[OK] Saved CSV → {out_csv}")
    print(f"[OK] Overlay → {os.path.join(OVERLAYS_DIR, args.name + '.png')}")
