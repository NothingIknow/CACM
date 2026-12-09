#!/usr/bin/env bash
# Table 4: Three-fold cross-validation on Gehler-Shi
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-datasets}"
OUT_ROOT="${OUT_ROOT:-outputs/gehler_3fold}"
SEED="${SEED:-42}"

for FOLD in 0 1 2; do
  MAP_DIR="$OUT_ROOT/mapping_fold_${FOLD}"
  if [ ! -f "$MAP_DIR/last.pt" ]; then
    python train_mapping.py \
      --dataset gehler \
      --fold "$FOLD" \
      --matrix_json data/camera_matrices.json \
      --output_dir "$MAP_DIR"
  fi

  python train_estimator.py \
    --train_datasets gehler \
    --test_dataset gehler \
    --gehler_root "$DATA_ROOT/Gehler" \
    --fold "$FOLD" \
    --mapping_checkpoint "$MAP_DIR/last.pt" \
    --matrix_json data/camera_matrices.json \
    --pool_mode adobe \
    --alpha 0.01 \
    --backbone vit_large_patch16_dinov3.lvd1689m \
    --img_size 224 \
    --batch_size 8 \
    --epochs 120 \
    --lr 1e-5 \
    --min_lr 1e-6 \
    --warmup_epochs 3 \
    --weight_decay 1e-4 \
    --iterations 3 \
    --seed "$SEED" \
    --output_dir "$OUT_ROOT/fold_${FOLD}"
done
