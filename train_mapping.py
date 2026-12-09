#!/usr/bin/env python3
"""Stage 1: Train the cross-camera color mapping MLP from paired ColorChecker observations."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from cacm.geometry import illum_rgb_to_rb_np, root_poly_features_np
from cacm.mapping import (
    DATASET_CAMERA_TO_MATRIX_KEY,
    INPUT_DIM,
    MATRIX_NAMES,
    ColorMappingMLP,
    load_camera_matrices,
)

EXCLUDED_DARK_PATCHES = (22, 23)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_colorchecker_npz(
    npz_path: str | Path,
    dataset: str,
    matrices: dict[str, dict[str, np.ndarray]],
    fold_index: int | None = None,
    num_folds: int = 3,
    fold_seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Load ColorChecker patch observations and attach per-image DNG matrices."""
    data = np.load(npz_path, allow_pickle=False)
    patch_rgb = np.asarray(data["patch_rgb"], dtype=np.float32)
    illum_rgb = np.asarray(data["illum_rgb"], dtype=np.float32)
    valid_mask = np.asarray(data["valid_patch_mask"], dtype=bool).copy()
    cameras = np.asarray(data["cameras"], dtype=str)
    global_indices = np.asarray(data["global_indices"], dtype=np.int64)

    # Exclude the two darkest neutral patches as described in the paper.
    for p_idx in EXCLUDED_DARK_PATCHES:
        valid_mask[:, p_idx] = False

    if dataset == "gehler" and fold_index is not None:
        test_indices: set[int] = set()
        for cam_idx, cam in enumerate(sorted(set(cameras.tolist()))):
            cam_gids = sorted(int(g) for g, c in zip(global_indices, cameras) if str(c) == cam)
            rng = np.random.default_rng(int(fold_seed) + cam_idx)
            shuffled = np.asarray(cam_gids, dtype=np.int64)
            rng.shuffle(shuffled)
            test_indices.update(int(x) for x in np.array_split(shuffled, num_folds)[fold_index].tolist())
        keep = np.asarray([int(g) not in test_indices for g in global_indices], dtype=bool)
        patch_rgb = patch_rgb[keep]
        illum_rgb = illum_rgb[keep]
        valid_mask = valid_mask[keep]
        cameras = cameras[keep]

    mat_flat = np.stack(
        [
            np.concatenate(
                [matrices[DATASET_CAMERA_TO_MATRIX_KEY[(dataset, str(cam))]][m].reshape(-1) for m in MATRIX_NAMES],
                axis=0,
            )
            for cam in cameras
        ],
        axis=0,
    ).astype(np.float32)

    return {
        "patch_rgb": patch_rgb,
        "phi_rgb": root_poly_features_np(patch_rgb),
        "illum_rb": illum_rgb_to_rb_np(illum_rgb),
        "valid_mask": valid_mask,
        "mat_flat": mat_flat,
    }


def build_unordered_pairs(valid_mask: np.ndarray, min_valid_patches: int = 5) -> np.ndarray:
    """Build all unordered image pairs (i, j) with sufficient mutually valid ColorChecker patches."""
    n = len(valid_mask)
    idx_a, idx_b = np.triu_indices(n, k=1)
    mutual_valid = (valid_mask[idx_a] & valid_mask[idx_b]).sum(axis=1)
    keep = mutual_valid > min_valid_patches
    return np.stack([idx_a[keep], idx_b[keep]], axis=1).astype(np.int32)


def compute_input_stats(chart: dict[str, np.ndarray], pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and standard deviation over training pairs."""
    chunk = 65536
    total = 0
    sum_x = np.zeros(INPUT_DIM, dtype=np.float64)
    sum_x2 = np.zeros(INPUT_DIM, dtype=np.float64)
    illum_rb = chart["illum_rb"]
    mat_flat = chart["mat_flat"]
    for start in range(0, len(pairs), chunk):
        batch = pairs[start : start + chunk]
        ia, ib = batch[:, 0], batch[:, 1]
        x = np.concatenate([illum_rb[ia], illum_rb[ib], mat_flat[ia], mat_flat[ib]], axis=1).astype(np.float64)
        sum_x += x.sum(axis=0)
        sum_x2 += (x * x).sum(axis=0)
        total += len(batch)
    mean = (sum_x / max(total, 1)).astype(np.float32)
    var = np.maximum(sum_x2 / max(total, 1) - mean.astype(np.float64) ** 2, 1e-12)
    std = np.sqrt(var).astype(np.float32)
    return mean, std


class ColorCheckerPairDataset(Dataset):
    def __init__(
        self,
        chart: dict[str, np.ndarray],
        pairs: np.ndarray,
        x_mean: np.ndarray,
        x_std: np.ndarray,
    ) -> None:
        self.patch_rgb = chart["patch_rgb"]
        self.phi_rgb = chart["phi_rgb"]
        self.illum_rb = chart["illum_rb"]
        self.valid_mask = chart["valid_mask"]
        self.mat_flat = chart["mat_flat"]
        self.pairs = pairs
        self.x_mean = x_mean.astype(np.float32)
        self.x_std = np.maximum(x_std.astype(np.float32), 1e-6)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        ia, ib = int(self.pairs[idx, 0]), int(self.pairs[idx, 1])
        x = np.concatenate(
            [self.illum_rb[ia], self.illum_rb[ib], self.mat_flat[ia], self.mat_flat[ib]],
            axis=0,
        ).astype(np.float32)
        x = (x - self.x_mean) / self.x_std
        valid = (self.valid_mask[ia] & self.valid_mask[ib]).astype(np.float32)
        return (
            torch.from_numpy(x),
            torch.from_numpy(self.phi_rgb[ia]),
            torch.from_numpy(self.patch_rgb[ib]),
            torch.from_numpy(valid),
            torch.from_numpy(self.illum_rb[ia]),
            torch.from_numpy(self.illum_rb[ib]),
        )


def patch_cosine_loss(
    pred_patches: torch.Tensor,
    target_patches: torch.Tensor,
    valid: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean cosine reconstruction loss over valid ColorChecker patches."""
    pred_u = F.normalize(pred_patches, dim=-1, eps=eps)
    tgt_u = F.normalize(target_patches, dim=-1, eps=eps)
    cos = (pred_u * tgt_u).sum(dim=-1).clamp(-1.0, 1.0)
    loss = (1.0 - cos) * valid
    return loss.sum() / valid.sum().clamp_min(1.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CACM cross-camera color mapping MLP.")
    p.add_argument("--dataset", choices=["nus8", "gehler"], default="nus8", help="Training ColorChecker dataset.")
    p.add_argument("--patches_npz", type=str, default=None, help="Path to ColorChecker patch .npz file.")
    p.add_argument("--matrix_json", type=str, default="data/camera_matrices.json", help="Camera DNG matrices JSON.")
    p.add_argument("--fold", type=int, default=None, help="Fold index (0..2) when training on Gehler-Shi 3-fold.")
    p.add_argument("--num_folds", type=int, default=3, help="Number of folds for Gehler-Shi cross-validation.")
    p.add_argument("--fold_seed", type=int, default=2026, help="Random seed for stratified fold splitting.")
    p.add_argument("--hidden_dims", type=str, default="128,64", help="MLP hidden layer widths.")
    p.add_argument("--dropout", type=float, default=0.05, help="Dropout rate.")
    p.add_argument("--batch_size", type=int, default=4096, help="Training batch size.")
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate.")
    p.add_argument("--weight_decay", type=float, default=1e-5, help="AdamW weight decay.")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader workers.")
    p.add_argument("--seed", type=int, default=2026, help="Random seed.")
    p.add_argument("--output_dir", type=str, default="outputs/mapping_nus8", help="Output directory.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    npz_path = args.patches_npz or f"data/colorchecker/{args.dataset}_patches.npz"
    hidden_dims = [int(x.strip()) for x in args.hidden_dims.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    matrices = load_camera_matrices(args.matrix_json)
    chart = load_colorchecker_npz(
        npz_path=npz_path,
        dataset=args.dataset,
        matrices=matrices,
        fold_index=args.fold,
        num_folds=args.num_folds,
        fold_seed=args.fold_seed,
    )
    pairs = build_unordered_pairs(chart["valid_mask"])
    x_mean, x_std = compute_input_stats(chart, pairs)

    dataset = ColorCheckerPairDataset(chart, pairs, x_mean, x_std)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = ColorMappingMLP(
        input_dim=INPUT_DIM,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"Training ColorMappingMLP on {args.dataset} "
        f"({len(chart['patch_rgb'])} charts, {len(pairs)} pairs, "
        f"{sum(p.numel() for p in model.parameters())} params)"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for x, phi_a, chart_b, valid, illum_a_rb, illum_b_rb in loader:
            x = x.to(device, non_blocking=True)
            phi_a = phi_a.to(device, non_blocking=True)
            chart_b = chart_b.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            illum_a_rb = illum_a_rb.to(device, non_blocking=True)
            illum_b_rb = illum_b_rb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            mat = model(x, illum_a_rb, illum_b_rb)
            pred_b = torch.bmm(phi_a, mat)
            loss = patch_cosine_loss(pred_b, chart_b, valid)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1
        print(f"Epoch {epoch:02d}/{args.epochs} | cosine_loss={total_loss / max(steps, 1):.6f}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": args.dataset,
        "fold": args.fold,
        "input_dim": INPUT_DIM,
        "hidden_dims": hidden_dims,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    }
    ckpt_path = out_dir / "last.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "config": config,
        },
        ckpt_path,
    )
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved mapping checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
