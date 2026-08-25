from __future__ import annotations

import os
from functools import lru_cache


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
PARAMETER_FILE = os.path.join(ROOT_DIR, "analysis_parameters.txt")


@lru_cache(maxsize=1)
def load_parameters() -> dict[str, str]:
    values: dict[str, str] = {}
    with open(PARAMETER_FILE, "r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            if "#" in line:
                line = line.split("#", 1)[0].strip()
            if not line:
                continue

            if "=" not in line:
                raise ValueError(f"Invalid parameter line {line_number}: {raw_line.rstrip()}")

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key or not value:
                raise ValueError(f"Invalid parameter line {line_number}: {raw_line.rstrip()}")
            values[key] = value

    return values


def get_str(name: str) -> str:
    values = load_parameters()
    if name not in values:
        raise KeyError(f"Missing analysis parameter: {name}")
    return values[name]


def get_int(name: str) -> int:
    return int(float(get_str(name)))


def get_float(name: str) -> float:
    return float(get_str(name))


def clear_parameter_cache() -> None:
    load_parameters.cache_clear()
