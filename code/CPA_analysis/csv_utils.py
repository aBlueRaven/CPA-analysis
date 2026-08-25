from __future__ import annotations

from typing import List

import numpy as np


def read_header(csv_path: str) -> List[str]:
    with open(csv_path, "r", encoding="utf-8") as f:
        first = f.readline().rstrip("\n\r")
    return [h.strip() for h in first.split(",")]


def load_numeric(csv_path: str, skip_header: int = 1) -> np.ndarray:
    data = np.genfromtxt(csv_path, delimiter=",", dtype=float, skip_header=skip_header)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    return data
