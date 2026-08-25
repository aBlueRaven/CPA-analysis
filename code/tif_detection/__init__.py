"""TIFF emitter detection and CPA trace-export workflow."""

from .emitter_finder import EmitterFinderResult, emitter_finder, square_crop
from .pipeline import process_one, process_tiff

__all__ = [
    "EmitterFinderResult",
    "emitter_finder",
    "square_crop",
    "process_one",
    "process_tiff",
]
