# LDST-ChangeNet
# LDST-ChangeNet

Lightweight remote sensing change detection based on a dual spatio-temporal attention mechanism and multi-scale decoding.

## Overview

This repository contains the core experimental materials related to **LDST-ChangeNet**, a lightweight remote sensing image change detection framework designed for bi-temporal building change detection. The uploaded files include:

- the manuscript describing the method and reported experimental results;
- a training script used for LEVIR-CD experiments and baseline comparison;
- a single-image inference script;
- a TP/FP/TN/FN visualization script;
- utility code for training loops and random seed control;

> **Note**  
> The current file snapshot is closer to an **experimental code bundle** than a fully cleaned public release. Some scripts still use absolute local Windows paths, and the uploaded files do not include a complete top-level `LDST-ChangeNet` model definition file. Before publishing the repository, please rename files properly, clean paths, and organize the project structure.

## Method Highlights

LDST-ChangeNet is designed to improve pseudo-change suppression, small-object sensitivity, and boundary delineation while keeping the model lightweight.

Main ideas:

- **Siamese EfficientNet-B1 dual encoder** for efficient bi-temporal feature extraction;
- **Diff-based feature fusion** to explicitly model cross-temporal differences and reduce background redundancy;
- **PAM (Position Attention Module)** at the encoder bottleneck for long-range dependency modeling and pseudo-change suppression;
- **PPM-lite + UNet++-style decoder** for multi-scale context aggregation and better reconstruction of complex changed regions;
- **BAM (Boundary Attention Module)** at the decoder output for improved boundary refinement and small-target detection.

According to the manuscript, the method achieves **90.67 F1-score**, **93.03 Precision**, and **88.43 Recall** on **LEVIR-CD**, with **11.72M parameters** and **10.03G FLOPs**.


## Requirements

The uploaded scripts indicate that the project depends mainly on:

- Python 3.x
- PyTorch
- OpenCV
- NumPy
- Albumentations
- tqdm
- thop
- `change_detection_pytorch`

A minimal installation example:

```bash
pip install torch torchvision opencv-python numpy albumentations tqdm thop
```

Then install your local or customized version of `change_detection_pytorch`.

## Dataset Preparation

The scripts are configured for the **LEVIR-CD** dataset.


## Training

The current training script is an experimental baseline-style script. It:

- builds a model;
- loads LEVIR-CD training and validation sets;
- uses **CrossEntropyLoss**;
- evaluates **Fscore / Precision / Recall**;
- optimizes with **Adam** and a multi-step learning rate schedule;
- saves the best checkpoint according to validation F-score.



Important notes before running:

1. Update dataset paths.
2. Update the selected model.
3. Update save paths for checkpoints and predictions.
4. Confirm CUDA device settings.

The uploaded script currently saves the best checkpoint as:

```text
./best_model1226FPN.pth
```

Before running, edit:

- `model_path`
- `path1` (T1 image)
- `path2` (T2 image)
- output save path

## Visualization of TP / FP / TN / FN

The provided visualization script compares a predicted binary mask with the ground-truth label and generates a color-coded error map:

- **White**: True Positive (TP)
- **Red**: False Positive (FP)
- **Black**: True Negative (TN)
- **Blue**: False Negative (FN)


This is useful for qualitative comparison among methods and for preparing paper figures.

## Reported Results on LEVIR-CD

The manuscript reports the following comparison results:

| Method | Params (M) | FLOPs (G) | F1 (%) | Precision (%) | Recall (%) |
|---|---:|---:|---:|---:|---:|
| FPN | 21.50 | 10.43 | 85.31 | 86.01 | 84.62 |
| SNUNet-CD | 2.15 | 32.87 | 86.46 | 85.03 | 87.94 |
| U-Net++ MSOF | 9.87 | 9.12 | 86.18 | 86.33 | 86.03 |
| DASNet | 14.62 | 30.18 | 89.65 | 90.98 | 88.36 |
| STANet | 16.23 | 32.54 | 87.30 | 86.54 | 88.07 |
| **LDST-ChangeNet (Ours)** | **11.72** | **10.03** | **90.67** | **93.03** | **88.43** |

The ablation study in the manuscript also shows a progressive gain from the baseline U-Net to the full model by introducing EfficientNet-B1, Diff fusion, PPM-lite, PAM, and BAM.

## Acknowledgements

This project is built around PyTorch-based remote sensing change detection experiments and uses utilities compatible with `change_detection_pytorch`.


## Contact

Please replace this section with the corresponding author information before making the repository public.
