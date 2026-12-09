"""Target illuminant sampling and online cross-camera augmentation."""
from __future__ import annotations

import math

import numpy as np

from .geometry import normalize_illuminant_np
from .mapping import ColorMappingPredictor


def rodrigues_rotate(v: np.ndarray, axis: np.ndarray, theta_rad: float) -> np.ndarray:
    """Rotate vector v around unit axis by theta_rad radians."""
    ct, st = math.cos(theta_rad), math.sin(theta_rad)
    return v * ct + np.cross(axis, v) * st + axis * np.dot(axis, v) * (1.0 - ct)


def sample_illuminant_at_angle(center: np.ndarray, theta_deg: float) -> np.ndarray:
    """Sample a unit illuminant uniformly on the cone at angle theta_deg around center."""
    center_u = center / (float(np.linalg.norm(center)) + 1e-9)
    if theta_deg < 1e-6:
        return center_u.astype(np.float32)
    while True:
        rand = np.random.randn(3).astype(np.float32)
        axis = np.cross(center_u, rand)
        norm = float(np.linalg.norm(axis))
        if norm > 1e-6:
            axis = axis / norm
            break
    rotated = rodrigues_rotate(center_u, axis, math.radians(theta_deg))
    return (rotated / (float(np.linalg.norm(rotated)) + 1e-9)).astype(np.float32)


class ConeIlluminantSampler:
    """Sample target illuminants on a cone around neutral white with small-angle preference."""

    def __init__(
        self,
        angle_bins: tuple[float, ...] = (0.0, 1.0, 3.0, 18.0),
        angle_probs: tuple[float, ...] = (0.55, 0.35, 0.10),
    ) -> None:
        if len(angle_bins) < 2 or len(angle_probs) != len(angle_bins) - 1:
            raise ValueError("angle_probs length must equal len(angle_bins) - 1")
        probs = np.asarray(angle_probs, dtype=np.float64)
        self.angle_bins = tuple(float(x) for x in angle_bins)
        self.angle_probs = probs / float(probs.sum())
        self.white = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    def sample(self) -> np.ndarray:
        bin_idx = int(np.random.choice(len(self.angle_probs), p=self.angle_probs))
        theta = float(np.random.uniform(self.angle_bins[bin_idx], self.angle_bins[bin_idx + 1]))
        illum = sample_illuminant_at_angle(self.white, theta)
        return normalize_illuminant_np(illum)


class OnlineCameraAugmentor:
    """Sample a target camera and target illuminant and predict the cross-camera mapping."""

    def __init__(
        self,
        predictor: ColorMappingPredictor,
        target_pool: list[tuple[str, str]],
        target_probs: np.ndarray | None = None,
        illum_sampler: ConeIlluminantSampler | None = None,
    ) -> None:
        if not target_pool:
            raise ValueError("target_pool must not be empty")
        self.predictor = predictor
        self.target_pool = [(str(ds), str(cam)) for ds, cam in target_pool]
        if target_probs is None:
            self.target_probs = np.full(len(self.target_pool), 1.0 / len(self.target_pool), dtype=np.float64)
        else:
            probs = np.asarray(target_probs, dtype=np.float64)
            self.target_probs = probs / float(probs.sum())
        self.illum_sampler = illum_sampler or ConeIlluminantSampler()

    def sample(
        self,
        illum_a: np.ndarray,
        source_dataset: str,
        source_camera: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        idx = int(np.random.choice(len(self.target_pool), p=self.target_probs))
        target_dataset, target_camera = self.target_pool[idx]
        illum_b = self.illum_sampler.sample()
        mat = self.predictor.predict_matrix(
            illum_a=illum_a,
            illum_b=illum_b,
            source_dataset=source_dataset,
            source_camera=source_camera,
            target_dataset=target_dataset,
            target_camera=target_camera,
        )
        return mat, illum_b
