# Uncertainty-Aware Post-Training Quantization for Edge Clinical AI

Study Project (CS F266), BITS Pilani Hyderabad Campus, Semester 1 2026–27.
Supervisor: Dr. Jabez Christopher · Co-supervisor: Shubhobrata Dutta Choudhury.

This repository contains the notebooks, results and reports of two connected projects on INT8 post-training
quantization (PTQ) of MobileNetV3-based clinical models with ONNX Runtime. Both projects look at calibration and
uncertainty, not only accuracy. The full write-up is in [`reports/end_semester_report.pdf`](reports/end_semester_report.pdf).

| Project | Task | Datasets |
|---|---|---|
| **1. Uncertainty-aware PTQ for lesion segmentation** | MobileNetV3-UNet, INT8 PTQ, calibration, conformal prediction / Conformal Risk Control | ISIC 2018 Task 1, BUSI |
| **2. Multi-input clinical decision systems under quantization** | image + clinical-metadata classifier, gated fusion, dual-input INT8 PTQ, backbone sensitivity analysis | ISIC 2019, CheXpert-small |

## Key results

**Project 1** (per-image Dice on the evaluation split, 95% CI)

| | ISIC 2018 | BUSI |
|---|---|---|
| FP32 (14.05 MB) | 0.883 [0.869, 0.896] | 0.739 [0.676, 0.798] |
| INT8 MinMax (4.01 MB) | 0.827 [0.806, 0.846] | 0.447 [0.369, 0.525] |
| INT8 best observer (3.71 MB) | 0.864 [0.849, 0.878] | 0.698 [0.632, 0.760] |
| Lesion coverage with CRC (FP32 / best INT8) | 0.877 / 0.876 | 0.899 / 0.893 |

- Pixel-level conformal prediction covers only 34–48% of BUSI lesion pixels. Conformal Risk Control brings lesion
  coverage back to about 90% for both FP32 and INT8.
- Temperature scaling lowers ECE by 2.6–7.5×, but the CRC sets stay pixel-identical.

**Project 2** (change vs FP32 on the test split, AUC points, 95% CI)

| | CheXpert (uncertainty gate) | ISIC 2019 (concat) |
|---|---|---|
| FP32 (17.7 MB) | mean AUC 0.802 | macro AUC 0.941, accuracy 0.752 |
| Full INT8, best observer (4.8 MB) | −1.38 [−1.56, −1.19] | −3.14 [−4.11, −2.16] |
| INT8 + FP32 metadata branch / fusion head | −1.36 | −3.27 |
| INT8 + 3–4 early backbone blocks at higher precision (4.8 MB) | **−0.21** [−0.28, −0.12] | **−0.35** [−0.72, −0.04] |

- On ISIC 2019, adding the metadata significantly improves on the image-only model.
- On CheXpert, the weak metadata (age, sex, view) gives no fusion gain. Even so, the uncertainty-gated head is the
  only fusion model that is unaffected by corrupted metadata, and this still holds after INT8.
- The INT8 loss comes from 8-bit activations in the first backbone layers, not from the metadata or fusion part.

## Repository structure

```
ptq_project_2026_sem1/
├── reports/
│   └── end_semester_report.pdf              consolidated report (both projects)
├── project1_segmentation_ptq/
│   ├── notebooks/
│   │   ├── isic2018_fp32_baseline.ipynb     FP32 MobileNetV3-UNet training (sorted split, 10 epochs)
│   │   ├── isic2018_ptq_conformal.ipynb     ONNX export, observer sweep, mixed precision, CP + CRC,
│   │   │                                    re-splits, temperature/Platt scaling, latency, figures
│   │   └── busi_ptq_conformal.ipynb         the same pipeline for BUSI, incl. FP32 training (15 epochs)
│   ├── results/                             tables.tex, per-dataset JSON/CSV (sweep, per-image coverage,
│   │                                        calibration ranges), summary report for the supervisor
│   └── figures/                             vector figures (cross-modality degradation, FP32-vs-INT8 panels)
└── project2_multimodal/
    ├── notebooks/
    │   ├── isic2019_fp32_run1.ipynb         ISIC 2019 two-input baselines (reported run)
    │   ├── isic2019_fp32_run2.ipynb         class-weighted 15-epoch run (did not help)
    │   ├── chexpert_fp32_run1.ipynb         CheXpert-small, first 4-epoch run
    │   ├── chexpert_v2_gated_fusion.ipynb   re-run with early stopping, variance filter, uncertainty gate,
    │   │                                    GMU, FiLM, metadata-robustness tests
    │   ├── ptq_int8_dual_input.ipynb        dual-input INT8 run 1 (observers, mixed precision, activation
    │   │                                    profiling, gate drift, latency)
    │   └── ptq_backbone_fix.ipynb           INT8 run 2 (diagnostics, block sensitivity scan, recovery)
    ├── results/                             JSON/CSV of every run (metrics, bootstrap CIs, robustness,
    │                                        convergence, activation ranges, sensitivity scans, split manifests)
    ├── figures/
    └── reports/                             progress report sent to the supervisor
```

## Running the notebooks

All notebooks were run on Kaggle. They find their inputs under `/kaggle/input` automatically. Attach these
datasets to the notebook:

- **ISIC 2018 Task 1** (images + masks) and **BUSI** (Breast Ultrasound Images) for Project 1.
- **ISIC 2019** (images + `ISIC_2019_Training_GroundTruth.csv` + `ISIC_2019_Training_Metadata.csv`) and
  **CheXpert-v1.0-small** for Project 2.
- The PTQ notebooks of Project 2 also need the trained FP32 models (`fp32_*.onnx` plus the results JSON files).
  The training notebooks write these to `/kaggle/working/`, and they can then be uploaded as a private Kaggle dataset.

GPU settings:

- Training notebooks need a GPU (T4).
- The quantization notebooks run on CPU only (Accelerator: None), because latency is measured on CPU.

Other notes:

- Splits are fixed by a seed and saved as `split_manifest.csv` files, which are included in `results/`.
- Datasets and trained weights are not included, because of dataset licences and GitHub's 100 MB file limit.
- `ptq_int8_dual_input.ipynb` is the source version. Its outputs were saved as files, which are in
  `project2_multimodal/results/ptq_int8_run1/`.

Local environment (optional): `pip install -r requirements.txt`.
