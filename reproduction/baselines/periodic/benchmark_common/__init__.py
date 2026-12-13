"""Shared Thermal-UAV adapters and evaluation protocol for comparison methods."""

from .dataset import CameraCalibration, FrameRecord, RasterPair, SequenceData, load_sequence
from .metrics import Prediction, evaluate_sequence, summarize_comparison_root, summarize_result_root

__all__ = [
    "CameraCalibration",
    "FrameRecord",
    "Prediction",
    "RasterPair",
    "SequenceData",
    "evaluate_sequence",
    "load_sequence",
    "summarize_comparison_root",
    "summarize_result_root",
]
