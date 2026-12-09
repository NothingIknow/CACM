#!/usr/bin/env python3
"""Stage 2: Train the CACM illuminant estimator with online cross-camera color mapping."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cacm.datasets import (
    ColorConstancyDataset,
    LinearImageCache,
    get_gehler_fold_split,
    list_cubeplus_samples,
    list_gehler_samples,
    list_inteltau_samples,
    list_nus8_samples,
    preload_linear_eval_set,
)
from cacm.estimator import AngularErrorLoss, IlluminantEstimator
from cacm.inference import evaluate_dataset
from cacm.mapping import ColorMappingPredictor, get_adobe_camera_keys
from cacm.sampling import ConeIlluminantSampler, OnlineCameraAugmentor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_samples_for_dataset(name: str, roots: dict[str, str | None]) -> list[dict[str, Any]]:
    root = roots.get(name)
    if not root:
        raise ValueError(f"Dataset root for '{name}' was not provided")
    if name == "gehler":
        return list_gehler_samples(root)
    if name == "nus8":
        return list_nus8_samples(root)
    if name == "intel_tau":
        return list_inteltau_samples(root)
    if name == "cubeplus":
        return list_cubeplus_samples(root)
    raise ValueError(f"Unsupported dataset: {name}")


def cosine_lr_factor(epoch: int, total_epochs: int, warmup_epochs: int, base_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine annealing down to min_lr."""
    min_factor = min_lr / max(base_lr, 1e-12)
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return epoch / float(warmup_epochs)
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    progress = min(max(progress, 0.0), 1.0)
    cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_factor + (1.0 - min_factor) * cos_val


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CACM illuminant estimator.")
    p.add_argument(
        "--train_datasets",
        type=str,
        default="nus8,intel_tau,cubeplus",
        help="Comma-separated training datasets: gehler, nus8, intel_tau, cubeplus.",
    )
    p.add_argument("--test_dataset", choices=["gehler", "cubeplus", "nus8", "intel_tau"], default="gehler")
    p.add_argument("--gehler_root", type=str, default=None, help="Path to Gehler-Shi dataset root.")
    p.add_argument("--nus8_root", type=str, default=None, help="Path to NUS-8 dataset root.")
    p.add_argument("--intel_tau_root", type=str, default=None, help="Path to Intel-TAU dataset root.")
    p.add_argument("--cubeplus_root", type=str, default=None, help="Path to Cube+ dataset root.")
    p.add_argument("--fold", type=int, default=None, help="Fold index (0..2) for Gehler-Shi 3-fold CV.")
    p.add_argument("--num_folds", type=int, default=3, help="Number of folds for Gehler-Shi CV.")
    p.add_argument("--fold_seed", type=int, default=2026, help="Random seed for stratified fold splitting.")

    p.add_argument("--mapping_checkpoint", type=str, default=None, help="Trained Stage 1 mapping checkpoint.")
    p.add_argument("--matrix_json", type=str, default="data/camera_matrices.json", help="Camera DNG matrices JSON.")
    p.add_argument(
        "--pool_mode",
        choices=["adobe", "test_camera"],
        default="adobe",
        help="Target camera pool: 804 Adobe Standard DNG profiles (default) or test dataset cameras.",
    )
    p.add_argument("--alpha", type=float, default=0.01, help="Stochastic perturbation scale on residual W.")
    p.add_argument("--diagonal_only", action="store_true", help="Use diagonal relighting only (W = 0).")

    p.add_argument("--backbone", type=str, default="vit_large_patch16_dinov3.lvd1689m", help="timm backbone name.")
    p.add_argument("--img_size", type=int, default=224, help="Input resolution.")
    p.add_argument("--epochs", type=int, default=60, help="Total training epochs.")
    p.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    p.add_argument("--lr", type=float, default=1e-5, help="Peak learning rate.")
    p.add_argument("--min_lr", type=float, default=1e-6, help="Minimum cosine learning rate.")
    p.add_argument("--warmup_epochs", type=int, default=3, help="Linear warmup epochs.")
    p.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--iterations", type=int, default=3, help="Inference refinement iterations T.")
    p.add_argument("--eval_batch_size", type=int, default=64, help="Batch size for iterative evaluation.")
    p.add_argument("--cache_dir", type=str, default=None, help="Optional mmap linear RGB cache directory.")
    p.add_argument("--num_workers", type=int, default=8, help="DataLoader workers.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--output_dir", type=str, default="outputs/estimator", help="Output directory.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    roots = {
        "gehler": args.gehler_root,
        "nus8": args.nus8_root,
        "intel_tau": args.intel_tau_root,
        "cubeplus": args.cubeplus_root,
    }
    train_names = [x.strip() for x in args.train_datasets.split(",") if x.strip()]

    if args.fold is not None:
        if train_names != ["gehler"] or args.test_dataset != "gehler":
            raise ValueError("--fold is only supported for Gehler-Shi 3-fold evaluation.")
        all_gehler = load_samples_for_dataset("gehler", roots)
        train_samples, test_samples = get_gehler_fold_split(
            all_gehler, fold_index=args.fold, num_folds=args.num_folds, fold_seed=args.fold_seed
        )
    else:
        train_samples = []
        for ds_name in train_names:
            train_samples.extend(load_samples_for_dataset(ds_name, roots))
        test_samples = load_samples_for_dataset(args.test_dataset, roots)

    predictor = ColorMappingPredictor(
        checkpoint_path=args.mapping_checkpoint,
        matrix_json=args.matrix_json,
        alpha=args.alpha,
        diagonal_only=args.diagonal_only,
    )

    if args.pool_mode == "adobe":
        adobe_keys = get_adobe_camera_keys(predictor.matrices)
        target_pool = [("adobe", key) for key in adobe_keys]
        target_probs = None
        print(f"Target camera pool: {len(target_pool)} Adobe DNG profiles (uniform sampling)")
    else:
        counts = Counter((s["dataset"], s["camera"]) for s in test_samples)
        target_pool = sorted(counts.keys())
        target_probs = np.asarray([counts[k] for k in target_pool], dtype=np.float64)
        print(f"Target camera pool: {len(target_pool)} test-dataset cameras")

    augmentor = OnlineCameraAugmentor(
        predictor=predictor,
        target_pool=target_pool,
        target_probs=target_probs,
        illum_sampler=ConeIlluminantSampler(),
    )

    cache = LinearImageCache(args.cache_dir) if args.cache_dir else None
    train_ds = ColorConstancyDataset(
        samples=train_samples,
        img_size=args.img_size,
        augmentor=augmentor,
        cache=cache,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    model = IlluminantEstimator(
        backbone=args.backbone,
        pretrained=True,
        img_size=args.img_size,
    ).to(device)
    criterion = AngularErrorLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"Training {args.backbone} | train={len(train_samples)} | test={len(test_samples)} | "
        f"epochs={args.epochs} | bs={args.batch_size} | lr={args.lr:.1e}->{args.min_lr:.1e}"
    )

    for epoch in range(1, args.epochs + 1):
        factor = cosine_lr_factor(epoch, args.epochs, args.warmup_epochs, args.lr, args.min_lr)
        current_lr = args.lr * factor
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        model.train()
        loss_sum = 0.0
        steps = 0
        for imgs, gt_illum in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            gt_illum = gt_illum.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(imgs)
            loss = criterion(pred, gt_illum)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item())
            steps += 1

        print(
            f"Epoch {epoch:03d}/{args.epochs} | lr={current_lr:.3e} | train_angle={loss_sum / max(steps, 1):.3f} deg",
            flush=True,
        )

    eval_imgs, eval_gt = preload_linear_eval_set(test_samples, img_size=args.img_size, cache=cache)
    metrics = evaluate_dataset(
        model=model,
        imgs_linear=eval_imgs,
        gt_illum=eval_gt,
        iterations=args.iterations,
        batch_size=args.eval_batch_size,
        device=device,
    )
    final = metrics["final"]
    print(
        f"Final evaluation (T={args.iterations}) | "
        f"Mean={final['mean']:.2f} | Med={final['median']:.2f} | "
        f"Tri={final['trimean']:.2f} | B25={final['best_25']:.2f} | W25={final['worst_25']:.2f}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        out_dir / "last.pt",
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved checkpoint and metrics to {out_dir}")


if __name__ == "__main__":
    main()
