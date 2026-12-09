#!/usr/bin/env python3
"""Stage 3: Evaluate a trained CACM illuminant estimator with iterative refinement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cacm.datasets import (
    get_gehler_fold_split,
    list_cubeplus_samples,
    list_gehler_samples,
    list_inteltau_samples,
    list_nus8_samples,
    preload_linear_eval_set,
)
from cacm.estimator import load_estimator_checkpoint
from cacm.inference import evaluate_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a CACM checkpoint with iterative refinement.")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained estimator checkpoint (.pt).")
    p.add_argument("--dataset", choices=["gehler", "cubeplus", "nus8", "intel_tau"], required=True)
    p.add_argument("--dataset_root", type=str, required=True, help="Path to evaluation dataset root.")
    p.add_argument("--fold", type=int, default=None, help="Optional fold index (0..2) for Gehler-Shi 3-fold CV.")
    p.add_argument("--num_folds", type=int, default=3, help="Number of folds for Gehler-Shi CV.")
    p.add_argument("--fold_seed", type=int, default=2026, help="Random seed for stratified fold splitting.")
    p.add_argument("--backbone", type=str, default=None, help="Optional backbone override.")
    p.add_argument("--img_size", type=int, default=None, help="Optional input resolution override.")
    p.add_argument("--iterations", type=int, default=3, help="Number of iterative refinement steps T.")
    p.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size.")
    p.add_argument("--output_json", type=str, default=None, help="Optional path to save evaluation JSON.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, meta = load_estimator_checkpoint(
        checkpoint_path=args.checkpoint,
        backbone=args.backbone,
        img_size=args.img_size,
        device=device,
    )
    img_size = int(args.img_size) if args.img_size is not None else int(meta.get("img_size", 224))

    if args.dataset == "gehler":
        samples = list_gehler_samples(args.dataset_root)
        if args.fold is not None:
            _, samples = get_gehler_fold_split(
                samples, fold_index=args.fold, num_folds=args.num_folds, fold_seed=args.fold_seed
            )
    elif args.dataset == "cubeplus":
        samples = list_cubeplus_samples(args.dataset_root)
    elif args.dataset == "nus8":
        samples = list_nus8_samples(args.dataset_root)
    else:
        samples = list_inteltau_samples(args.dataset_root)

    imgs, gt = preload_linear_eval_set(samples, img_size=img_size)
    metrics = evaluate_dataset(
        model=model,
        imgs_linear=imgs,
        gt_illum=gt,
        iterations=args.iterations,
        batch_size=args.batch_size,
        device=device,
    )

    print(f"Dataset: {args.dataset} ({metrics['num_images']} images) | img_size={img_size}")
    for it_idx, m in enumerate(metrics["by_iteration"], start=1):
        print(
            f"  T={it_idx:2d} | Mean={m['mean']:.2f} | Med={m['median']:.2f} | "
            f"Tri={m['trimean']:.2f} | B25={m['best_25']:.2f} | W25={m['worst_25']:.2f}"
        )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
