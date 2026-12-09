#!/usr/bin/env python3
"""Single-image iterative illuminant estimation using a trained CACM estimator."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from cacm.estimator import load_estimator_checkpoint
from cacm.inference import iterative_predict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Estimate scene illuminant from a linear RGB image.")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained CACM checkpoint (.pt).")
    p.add_argument("--image", type=str, required=True, help="Path to linear RGB input image (PNG/TIFF).")
    p.add_argument("--black_level", type=float, default=0.0, help="Sensor black level to subtract.")
    p.add_argument("--saturation_level", type=float, default=65535.0, help="Sensor saturation level.")
    p.add_argument("--iterations", type=int, default=3, help="Number of iterative refinement steps T.")
    p.add_argument("--img_size", type=int, default=None, help="Optional input resolution override.")
    p.add_argument("--save_wb", type=str, default=None, help="Optional path to save white-balanced preview PNG.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_estimator_checkpoint(args.checkpoint, img_size=args.img_size, device=device)
    img_size = int(args.img_size) if args.img_size is not None else int(meta.get("img_size", 224))

    raw = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(args.image)
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32)
    denom = max(args.saturation_level - args.black_level, 1.0)
    rgb_norm = np.clip((np.minimum(rgb, args.saturation_level) - args.black_level) / denom, 0.0, 1.0)
    rgb_resized = cv2.resize(rgb_norm, (img_size, img_size), interpolation=cv2.INTER_AREA)

    pred, _ = iterative_predict(model, rgb_resized, iterations=args.iterations, device=device)
    illum = pred[0].cpu().numpy()
    print(f"Estimated illuminant (R, G, B): [{illum[0]:.6f}, {illum[1]:.6f}, {illum[2]:.6f}]")

    if args.save_wb:
        wb = rgb_norm / np.clip(illum[None, None, :], 1e-6, None)
        wb = np.clip(wb / max(float(wb.max()), 1e-6), 0.0, 1.0)
        wb_gamma = np.power(wb, 1.0 / 2.2)
        out_path = Path(args.save_wb)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), cv2.cvtColor((wb_gamma * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"Saved white-balanced image to {out_path}")


if __name__ == "__main__":
    main()
