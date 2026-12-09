"""Benchmark dataset loaders for Gehler-Shi, NUS-8, Intel-TAU, and Cube+."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from .geometry import (
    apply_mapping_matrix_np,
    normalize_illuminant_np,
    normalize_linear_image_np,
)
from .inference import IMAGENET_MEAN, IMAGENET_STD
from .sampling import OnlineCameraAugmentor

GEHLER_CAMERAS = {
    "canon1d": {"darkness_level": 0.0, "saturation_level": 3588.0, "gt_start": 0, "gt_end": 86},
    "canon5d": {"darkness_level": 128.0, "saturation_level": 3650.0, "gt_start": 86, "gt_end": 568},
}

NUS8_CAMERAS = (
    "Canon1DsMkIII",
    "Canon600D",
    "FujifilmXM1",
    "NikonD5200",
    "OlympusEPL6",
    "PanasonicGX1",
    "SamsungNX2000",
    "SonyA57",
)

INTEL_TAU_CAMERAS = ("Canon_5DSR", "Nikon_D810")
INTEL_TAU_SUBDIRS = ("field_1_cameras", "field_3_cameras", "lab_printouts", "lab_realscene")

CUBEPLUS_BLACK_LEVEL = 2048.0
CUBEPLUS_MASK_RATIO = np.asarray([0.6, 1.0, 28.0 / 37.5, 1.0], dtype=np.float32)


class LinearImageCache:
    """Optional memory-mapped cache of preprocessed linear RGB images."""

    def __init__(self, cache_dir: str | Path) -> None:
        root = Path(cache_dir)
        self.arrays: dict[str, np.ndarray] = {}
        self.index: dict[str, tuple[str, int]] = {}
        for name in ("nus8", "inteltau", "cubeplus", "gehler"):
            npy_path = root / f"{name}.npy"
            js_path = root / f"{name}_paths.json"
            if npy_path.is_file() and js_path.is_file():
                self.arrays[name] = np.load(npy_path, mmap_mode="r")
                with open(js_path, "r", encoding="utf-8") as f:
                    paths = json.load(f)
                for idx, p in enumerate(paths):
                    self.index[str(p)] = (name, idx)
        self.img_size = int(next(iter(self.arrays.values())).shape[1]) if self.arrays else -1

    def get(self, path: str, img_size: int) -> np.ndarray | None:
        if img_size != self.img_size:
            return None
        hit = self.index.get(str(Path(path).resolve()))
        if hit is None:
            return None
        ds_name, idx = hit
        return np.array(self.arrays[ds_name][idx], dtype=np.float32, copy=True)


def _mask_bbox(img: np.ndarray, cc_coords: np.ndarray) -> None:
    """Zero out the ColorChecker region [y0, y1, x0, x1] (normalized or pixel coordinates)."""
    h, w = img.shape[:2]
    y0, y1, x0, x1 = np.asarray(cc_coords, dtype=np.float32).reshape(4).tolist()
    if max(abs(y0), abs(y1), abs(x0), abs(x1)) <= 1.5:
        y0, y1 = y0 * h, y1 * h
        x0, x1 = x0 * w, x1 * w
    y0_i, y1_i = max(0, min(int(y0), h - 1)), max(0, min(int(y1), h))
    x0_i, x1_i = max(0, min(int(x0), w - 1)), max(0, min(int(x1), w))
    if y1_i > y0_i and x1_i > x0_i:
        img[y0_i:y1_i, x0_i:x1_i, :] = 0.0


def read_gehler_image(
    path: str,
    darkness_level: float,
    saturation_level: float,
    cc_coords: np.ndarray,
    img_size: int,
) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.minimum(img, saturation_level) - darkness_level
    denom = max(saturation_level - darkness_level, 1.0)
    img = np.clip(img, 0.0, denom)
    _mask_bbox(img, cc_coords)
    img = np.clip(img / denom, 0.0, 1.0)
    return cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)


def read_nus_image(
    path: str,
    darkness_level: float,
    saturation_level: float,
    cc_coords: np.ndarray,
    img_size: int,
) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.minimum(img, saturation_level) - darkness_level
    denom = max(saturation_level - darkness_level, 1.0)
    img = np.clip(img, 0.0, denom)
    _mask_bbox(img, cc_coords)
    img = np.clip(img / denom, 0.0, 1.0)
    return cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)


def read_inteltau_image(path: str, img_size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.clip(img / 65535.0, 0.0, 1.0)
    return cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)


def read_cubeplus_image(path: str, img_size: int) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = np.clip((img - CUBEPLUS_BLACK_LEVEL) / max(65535.0 - CUBEPLUS_BLACK_LEVEL, 1.0), 0.0, 1.0)
    h, w = img.shape[:2]
    y0, y1, x0, x1 = [int(v) for v in (CUBEPLUS_MASK_RATIO * np.asarray([h, h, w, w], dtype=np.float32)).tolist()]
    img[y0:y1, x0:x1] = 0.0
    return cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)


def get_gehler_fold_split(
    samples: list[dict[str, Any]],
    fold_index: int,
    num_folds: int = 3,
    fold_seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified per-camera k-fold split for Gehler-Shi."""
    test_indices: set[int] = set()
    for cam_idx, camera in enumerate(sorted({str(s["camera"]) for s in samples})):
        cam_indices = sorted(int(s["global_idx"]) for s in samples if str(s["camera"]) == camera)
        rng = np.random.default_rng(int(fold_seed) + cam_idx)
        shuffled = np.asarray(cam_indices, dtype=np.int64)
        rng.shuffle(shuffled)
        fold_test = np.array_split(shuffled, num_folds)[fold_index].tolist()
        test_indices.update(int(x) for x in fold_test)

    train_samples = [s for s in samples if int(s["global_idx"]) not in test_indices]
    test_samples = [s for s in samples if int(s["global_idx"]) in test_indices]
    return train_samples, test_samples


def list_gehler_samples(dataset_root: str | Path) -> list[dict[str, Any]]:
    root = Path(dataset_root)
    mat = scipy.io.loadmat(root / "gehler_gt_aligned.mat")
    filenames = [str(f[0]) for f in mat["filenames"].flatten()]
    gt_illum = np.asarray(mat["gt_illum"], dtype=np.float32)
    cc_coords = np.asarray(mat["cc_coords"], dtype=np.float32)

    samples: list[dict[str, Any]] = []
    for cam, params in GEHLER_CAMERAS.items():
        png_dir = root / "cs" / cam
        for gidx in range(params["gt_start"], params["gt_end"]):
            png_path = png_dir / filenames[gidx]
            if png_path.is_file():
                samples.append(
                    {
                        "dataset": "gehler",
                        "camera": cam,
                        "path": str(png_path),
                        "filename": filenames[gidx],
                        "global_idx": gidx,
                        "illum": normalize_illuminant_np(gt_illum[gidx]),
                        "cc_coords": cc_coords[gidx],
                        "darkness_level": params["darkness_level"],
                        "saturation_level": params["saturation_level"],
                    }
                )
    if not samples:
        raise RuntimeError(f"No Gehler-Shi samples found under {root}")
    return samples


def list_nus8_samples(dataset_root: str | Path) -> list[dict[str, Any]]:
    root = Path(dataset_root)
    samples: list[dict[str, Any]] = []
    for cam in NUS8_CAMERAS:
        mat_path = root / f"{cam}_gt.mat"
        png_dir = root / f"{cam}_PNG"
        if not png_dir.is_dir():
            png_dir = root / cam
        if not mat_path.is_file() or not png_dir.is_dir():
            continue
        mat = scipy.io.loadmat(mat_path)
        gt = np.asarray(mat["groundtruth_illuminants"], dtype=np.float32)
        darkness = float(np.asarray(mat["darkness_level"]).squeeze())
        saturation = float(np.asarray(mat["saturation_level"]).squeeze())
        coords = np.asarray(mat["CC_coords"], dtype=np.float32)
        pngs = sorted(
            str(png_dir / f)
            for f in os.listdir(png_dir)
            if f.lower().endswith(".png")
            and not f.lower().endswith("_mask.png")
            and not f.lower().endswith("_preview.png")
        )
        if len(pngs) != len(gt):
            raise ValueError(f"NUS-8 {cam}: PNG count ({len(pngs)}) != GT count ({len(gt)})")
        for idx, png_path in enumerate(pngs):
            samples.append(
                {
                    "dataset": "nus8",
                    "camera": cam,
                    "path": png_path,
                    "filename": os.path.basename(png_path),
                    "global_idx": idx,
                    "illum": normalize_illuminant_np(gt[idx]),
                    "cc_coords": coords[idx],
                    "darkness_level": darkness,
                    "saturation_level": saturation,
                }
            )
    if not samples:
        raise RuntimeError(f"No NUS-8 samples found under {root}")
    return samples


def list_inteltau_samples(dataset_root: str | Path) -> list[dict[str, Any]]:
    root = Path(dataset_root)
    samples: list[dict[str, Any]] = []
    for cam in INTEL_TAU_CAMERAS:
        for subdir in INTEL_TAU_SUBDIRS:
            folder = root / cam / subdir
            if not folder.is_dir():
                continue
            for path in sorted(folder.glob("*.tiff")):
                wp_path = path.with_suffix(".wp")
                if not wp_path.is_file():
                    continue
                vals = np.asarray(
                    [float(x) for x in wp_path.read_text(encoding="utf-8").strip().split()],
                    dtype=np.float32,
                )
                illum = np.asarray([vals[0], 1.0, vals[1]], dtype=np.float32) if vals.shape == (2,) else vals
                if illum.shape == (3,) and np.isfinite(illum).all():
                    samples.append(
                        {
                            "dataset": "intel_tau",
                            "camera": cam,
                            "path": str(path),
                            "filename": path.name,
                            "illum": normalize_illuminant_np(illum),
                        }
                    )
    if not samples:
        raise RuntimeError(f"No Intel-TAU samples found under {root}")
    return samples


def list_cubeplus_samples(dataset_root: str | Path) -> list[dict[str, Any]]:
    root = Path(dataset_root)
    mat = scipy.io.loadmat(root / "gt_file" / "ground_truth.mat")
    filenames = [str(np.asarray(x).squeeze()) for x in np.asarray(mat["filenames"]).squeeze()]
    gt = np.asarray(mat["gt"], dtype=np.float32)
    samples: list[dict[str, Any]] = []
    for idx, (fname, illum) in enumerate(zip(filenames, gt)):
        path = root / "png_file" / fname
        if path.is_file() and np.isfinite(illum).all():
            samples.append(
                {
                    "dataset": "cubeplus",
                    "camera": "Canon_550D",
                    "path": str(path),
                    "filename": fname,
                    "global_idx": idx,
                    "illum": normalize_illuminant_np(illum),
                }
            )
    if not samples:
        raise RuntimeError(f"No Cube+ samples found under {root}")
    return samples


def load_sample_linear_image(
    sample: dict[str, Any],
    img_size: int,
    cache: LinearImageCache | None = None,
) -> np.ndarray:
    """Read a preprocessed linear RGB image for any supported benchmark dataset."""
    if cache is not None:
        hit = cache.get(str(sample["path"]), img_size)
        if hit is not None:
            return hit
    ds = sample["dataset"]
    if ds == "gehler":
        return read_gehler_image(
            sample["path"],
            sample["darkness_level"],
            sample["saturation_level"],
            sample["cc_coords"],
            img_size,
        )
    if ds == "nus8":
        return read_nus_image(
            sample["path"],
            sample["darkness_level"],
            sample["saturation_level"],
            sample["cc_coords"],
            img_size,
        )
    if ds == "intel_tau":
        return read_inteltau_image(sample["path"], img_size)
    if ds == "cubeplus":
        return read_cubeplus_image(sample["path"], img_size)
    raise ValueError(f"Unsupported dataset: {ds}")


def preload_linear_eval_set(
    samples: list[dict[str, Any]],
    img_size: int,
    cache: LinearImageCache | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Preload linear RGB images and ground-truth illuminants for fast iterative evaluation."""
    imgs = np.empty((len(samples), img_size, img_size, 3), dtype=np.float32)
    gts = np.empty((len(samples), 3), dtype=np.float32)
    for i, sample in enumerate(samples):
        imgs[i] = load_sample_linear_image(sample, img_size=img_size, cache=cache)
        gts[i] = sample["illum"]
    return imgs, gts


class ColorConstancyDataset(Dataset):
    """Unified training/evaluation dataset with optional online cross-camera color mapping."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        img_size: int = 224,
        augmentor: OnlineCameraAugmentor | None = None,
        cache: LinearImageCache | None = None,
    ) -> None:
        self.samples = samples
        self.img_size = int(img_size)
        self.augmentor = augmentor
        self.cache = cache

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        img = load_sample_linear_image(sample, img_size=self.img_size, cache=self.cache)
        illum = sample["illum"]

        if self.augmentor is not None:
            mat, illum = self.augmentor.sample(
                illum_a=illum,
                source_dataset=sample["dataset"],
                source_camera=sample["camera"],
            )
            img = np.clip(apply_mapping_matrix_np(img, mat), 0.0, None)

        img = normalize_linear_image_np(img)
        tensor = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()
        tensor = T.functional.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
        return tensor, torch.from_numpy(illum).float()
