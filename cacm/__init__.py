"""CACM: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping."""

from .estimator import AngularErrorLoss, IlluminantEstimator, load_estimator_checkpoint
from .geometry import angular_error_deg_np, normalize_illuminant_np, summarize_angular_errors
from .inference import evaluate_dataset, iterative_predict
from .mapping import ColorMappingMLP, ColorMappingPredictor
from .sampling import ConeIlluminantSampler, OnlineCameraAugmentor

__all__ = [
    "AngularErrorLoss",
    "ColorMappingMLP",
    "ColorMappingPredictor",
    "ConeIlluminantSampler",
    "IlluminantEstimator",
    "OnlineCameraAugmentor",
    "angular_error_deg_np",
    "evaluate_dataset",
    "iterative_predict",
    "load_estimator_checkpoint",
    "normalize_illuminant_np",
    "summarize_angular_errors",
]
