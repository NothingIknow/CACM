#!/usr/bin/env bash
# Table 2: Leave-one-out cross-camera evaluation on Cube+
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-datasets}"
MAPPING_CKPT="${MAPPING_CKPT:-outputs/mapping_nus8/last.pt}"
OUT_DIR="${OUT_DIR:-outputs/cubeplus_loo}"
SEED="${SEED:-42}"

if [ ! -f "$MAPPING_CKPT" ]; then
  python train_mapping.py \
    --dataset nus8 \
    --matrix_json data/camera_matrices.json \
    --output_dir "$(dirname "$MAPPING_CKPT")"
fi

python train_estimator.py \
  --train_datasets gehler,nus8,intel_tau \
  --test_dataset cubeplus \
  --gehler_root "$DATA_ROOT/Gehler" \
  --nus8_root "$DATA_ROOT/NUS-8" \
  --intel_tau_root "$DATA_ROOT/intel-tau" \
  --cubeplus_root "$DATA_ROOT/Cube+" \
  --mapping_checkpoint "$MAPPING_CKPT" \
  --matrix_json data/camera_matrices.json \
  --pool_mode adobe \
  --alpha 0.01 \
  --backbone vit_large_patch16_dinov3.lvd1689m \
  --img_size 224 \
  --batch_size 32 \
  --epochs 60 \
  --lr 1e-5 \
  --min_lr 1e-6 \
  --warmup_epochs 3 \
  --weight_decay 1e-4 \
  --iterations 3 \
  --seed "$SEED" \
  --output_dir "$OUT_DIR"
