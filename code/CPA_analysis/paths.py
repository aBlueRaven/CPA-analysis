# paths.py
from __future__ import annotations
import os

# Root: .../CPA_python_analysis
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))

# Top-level data dir
DATA_DIR = os.path.join(ROOT_DIR, "data")

# ---------- SIMULATED ----------
SIM_DIR = os.path.join(DATA_DIR, "simulated")
SIM_CSV_DIR = os.path.join(SIM_DIR, "simulated_csv")

ANALYZED_DIR = os.path.join(DATA_DIR, "analyzed")
ANALYZED_SIM_DIR = os.path.join(ANALYZED_DIR, "analyzed_simulated")
SIM_BENCHMARK_DIR = os.path.join(ANALYZED_SIM_DIR, "benchmarks")
SIM_RESULTS_DIR = os.path.join(ANALYZED_SIM_DIR, "simulated_results")

# ---------- EXPERIMENTAL ----------
EXP_DIR = os.path.join(DATA_DIR, "experimental")

# TIFF side
EXP_TIF_ROOT = os.path.join(EXP_DIR, "tif")
TIF_DATA_DIR = os.path.join(EXP_TIF_ROOT, "tif_data")
TIF_CSV_DIR = os.path.join(EXP_TIF_ROOT, "tif_csv")
OVERLAYS_DIR = os.path.join(EXP_TIF_ROOT, "overlays")

# Experimental CSV directly
EXP_CSV_DIR = os.path.join(EXP_DIR, "experimental_csv")

# ---------- ANALYZED EXPERIMENTAL ----------
ANALYZED_EXP_DIR = os.path.join(ANALYZED_DIR, "analyzed_experimental")
BATCH_RESULTS_DIR = os.path.join(ANALYZED_EXP_DIR, "batch_results")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
