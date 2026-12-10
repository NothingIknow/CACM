# CACM: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping

Official implementation of **Beyond Achromatic Pixels: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping** (AAAI 2027).

[Shuwei Li](https://nothingiknow.github.io)*, [Kun Tan](https://github.com/kuntank)*, [Xin Zhang](https://devinxzhang.github.io/), Xuanhao Qi, Jianxin Lin, [Lei Tan](https://stone96123.github.io/)†

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-blue)](https://github.com/NothingIknow/CACM)
[![arXiv](https://img.shields.io/badge/arXiv-2612.14336-b31b1b)](https://arxiv.org/pdf/2612.14336)
[![Project Page](https://img.shields.io/badge/Project-Page-1D4ED8)](https://nothingiknow.github.io/CACM/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-v1.0-orange)](https://github.com/NothingIknow/CACM/releases/tag/v1.0)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 1. 📖 Overview

Learning-based color constancy models often degrade on unseen cameras because chromatic surface responses depend jointly on surface reflectance and camera spectral sensitivities. **CACM** addresses this without requiring any target-camera images or calibration metadata at test time:

1. **Cross-Camera Color Mapping (Stage 1):** A lightweight 2-layer MLP (~21K parameters) predicts an illuminant-preserving $6 \times 3$ root-polynomial mapping $\mathbf{M} = \mathbf{M}_0 + \mathbf{P}\mathbf{W}$ from source/target DNG camera matrices ($\mathbf{CM}_1, \mathbf{CM}_2, \mathbf{FM}_1, \mathbf{FM}_2$) and illuminants.
2. **Online Camera Augmentation (Stage 2):** During illuminant estimator training (DINOv3 ViT-L), each image is re-rendered online to a randomly sampled camera from a pool of 804 public Adobe Standard DNG profiles (disjoint from all evaluation cameras) with stochastic residual perturbation ($\alpha = 0.01$) and cone-sampled target illuminants.
3. **Iterative Inference (Stage 3):** At test time, the trained estimator refines the illuminant estimate over $T = 3$ steps by progressively white-balancing the input image.

### Why Cross-Camera Models Struggle Beyond Achromatic Pixels

In log-chromaticity space, observed pixel color decomposes as $\mathbf{y} = \boldsymbol{\theta} + \mathbf{m}(S, R_c) + \boldsymbol{\varepsilon}$. Achromatic surfaces satisfy $\mathbf{m} = \mathbf{0}$ regardless of the camera, whereas chromatic surfaces shift by $\Delta\mathbf{m} = \mathbf{m}(S, R_{c'}) - \mathbf{m}(S, R_c)$ with sensor spectral sensitivities $R_c$. Without cross-camera color mapping, mean angular error on Gehler-Shi rises from `1.12°` (High) to `2.25°` (Low) as neutral surfaces become scarcer; CACM yields larger reductions precisely where achromatic cues are scarce (`−0.20° / −9.1%` in the Low tertile).

<p align="center">
  <img src="assets/beyond_achromatic.png" width="100%" alt="Why cross-camera models struggle beyond achromatic pixels">
</p>

See [assets/overview.pdf](assets/overview.pdf) for the full framework diagram.

> **Related Work:** This work builds upon our prior CVPR 2026 study [**VLM-CC**](https://github.com/NothingIknow/VLM-CC) (*White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation*) — check it out if you are interested in vision-language-guided cross-camera color constancy!

## 2. 🎯 Main Results & Pretrained Weights

Angular error in degrees (lower is better), evaluated at $224 \times 224$ with $T = 3$ iterations:

| Benchmark | Mean | Median | Trimean | Best-25% | Worst-25% | Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Leave-One-Out → Gehler-Shi** (Table 1) | **1.47** | **1.14** | **1.18** | 0.40 | **3.15** | [GitHub Release](https://github.com/NothingIknow/CACM/releases/download/v1.0/cacm_gehler_loo.pt) |
| **Leave-One-Out → Cube+** (Table 2) | **1.53** | 1.19 | **1.25** | 0.44 | **3.22** | [GitHub Release](https://github.com/NothingIknow/CACM/releases/download/v1.0/cacm_cubeplus_loo.pt) |
| **NUS-8 → Gehler-Shi** (Table 3) | **2.14** | 1.89 | 1.92 | 0.68 | **4.04** | [GitHub Release](https://github.com/NothingIknow/CACM/releases/download/v1.0/cacm_nus2gehler.pt) |
| **Gehler-Shi 3-Fold CV** (Table 4) | 1.38 | 0.91 | 1.01 | 0.30 | 3.26 | — |

> The Stage 1 NUS-8 cross-camera color mapping checkpoint is also available: [`cacm_mapping_nus8.pt`](https://github.com/NothingIknow/CACM/releases/download/v1.0/cacm_mapping_nus8.pt). All release assets can be browsed at [GitHub Releases (`v1.0`)](https://github.com/NothingIknow/CACM/releases/tag/v1.0).

## 3. ⚙️ Installation

```bash
conda create -n cacm python=3.10 -y
conda activate cacm
pip install -r requirements.txt
```

## 4. 📊 Dataset Preparation

Organize the public RAW color constancy benchmarks as follows:

```text
datasets/
├── Gehler/
│   ├── gehler_gt_aligned.mat
│   └── cs/
│       ├── canon1d/*.png
│       └── canon5d/*.png
├── NUS-8/
│   ├── Canon1DsMkIII_PNG/*.png
│   ├── Canon1DsMkIII_gt.mat
│   └── ... (8 cameras)
├── intel-tau/
│   ├── Canon_5DSR/{field_1_cameras,field_3_cameras,lab_printouts,lab_realscene}/*.{tiff,wp}
│   └── Nikon_D810/{field_1_cameras,field_3_cameras,lab_printouts,lab_realscene}/*.{tiff,wp}
└── Cube+/
    ├── gt_file/ground_truth.mat
    └── png_file/*.png
```

Camera DNG calibration matrices (`data/camera_matrices.json`, containing the 13 dataset cameras and 804 disjoint Adobe Standard DNG profiles) and paired ColorChecker observations (`data/colorchecker/{nus8,gehler}_patches.npz`) are included directly in this repository.

## 5. 🚀 Training

### 5.1 Stage 1: Cross-Camera Color Mapping MLP

Train the color mapping network on NUS-8 ColorChecker observations (used for all cross-dataset benchmarks):

```bash
python train_mapping.py \
  --dataset nus8 \
  --matrix_json data/camera_matrices.json \
  --output_dir outputs/mapping_nus8
```

For Gehler-Shi 3-fold cross-validation, train a separate mapping MLP per fold (`--fold 0`, `1`, `2`):

```bash
python train_mapping.py \
  --dataset gehler \
  --fold 0 \
  --matrix_json data/camera_matrices.json \
  --output_dir outputs/mapping_gehler_fold0
```

### 5.2 Stage 2: Illuminant Estimator

Run any benchmark via the provided scripts (set `DATA_ROOT` to your datasets directory):

```bash
# Table 1: Cube+, NUS-8, Intel-TAU -> Gehler-Shi
DATA_ROOT=datasets bash scripts/run_gehler_loo.sh

# Table 2: Gehler-Shi, NUS-8, Intel-TAU -> Cube+
DATA_ROOT=datasets bash scripts/run_cubeplus_loo.sh

# Table 3: NUS-8 -> Gehler-Shi
DATA_ROOT=datasets bash scripts/run_nus2gehler.sh

# Table 4: Gehler-Shi 3-fold cross-validation
DATA_ROOT=datasets bash scripts/run_gehler_3fold.sh
```

Or invoke `train_estimator.py` directly (e.g., for ablations such as `--diagonal_only`, `--alpha 0.0`, `--alpha 0.02`, `--pool_mode test_camera`, `--backbone vit_small`, `--backbone convnext_large`, or `--img_size 448`):

```bash
python train_estimator.py \
  --train_datasets nus8,intel_tau,cubeplus \
  --test_dataset gehler \
  --nus8_root datasets/NUS-8 \
  --intel_tau_root datasets/intel-tau \
  --cubeplus_root datasets/Cube+ \
  --gehler_root datasets/Gehler \
  --mapping_checkpoint outputs/mapping_nus8/last.pt \
  --matrix_json data/camera_matrices.json \
  --backbone vit_large_patch16_dinov3.lvd1689m \
  --alpha 0.01 \
  --img_size 224 \
  --batch_size 32 \
  --epochs 60 \
  --lr 1e-5 \
  --min_lr 1e-6 \
  --warmup_epochs 3 \
  --weight_decay 1e-4 \
  --iterations 3 \
  --seed 42 \
  --output_dir outputs/gehler_loo
```

## 6. 🧪 Evaluation & Inference

### 6.1 Benchmark Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/gehler_loo/last.pt \
  --dataset gehler \
  --dataset_root datasets/Gehler \
  --iterations 3
```

### 6.2 Single-Image Inference

```bash
python infer.py \
  --checkpoint outputs/gehler_loo/last.pt \
  --image path/to/linear_raw.png \
  --black_level 128 \
  --saturation_level 3650 \
  --iterations 3 \
  --save_wb output_wb.png
```

## 7. 📚 Citation

```bibtex
@inproceedings{li2027cacm,
  title     = {Beyond Achromatic Pixels: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping},
  author    = {Li, Shuwei and Tan, Kun and Zhang, Xin and Qi, Xuanhao and Lin, Jianxin and Tan, Lei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## 8. 📄 License

This codebase is released under the [MIT License](LICENSE). Pretrained backbone weights (DINOv3) are subject to their original release license.
