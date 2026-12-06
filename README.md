# Mitigating Catastrophic Forgetting in Full-Disk Solar Flare Forecasting via Stage-Wise Elastic Weight Consolidation

This repository contains the code, data-labeling pipeline, and experimental configurations for the Data Mining final project: **Mitigating Catastrophic Forgetting in Full-Disk Solar Flare Forecasting via Stage-Wise Elastic Weight Consolidation**.


---

## 1. Project Overview

We formulate operational 24-hour solar flare prediction ($\ge\mathrm{M}1.0$) as a chronological continual learning problem across 16 years of hourly full-disk line-of-sight (LoS) magnetograms (**127,935** audited images, Dec. 2010 – Jul. 2026). We compare:
- **Baseline:** Naive Sequential Fine-Tuning ($\lambda = 0.0$)
- **Proposed:** Stage-Wise Elastic Weight Consolidation (EWC, $\lambda = 134.14$) with diagonal Fisher Information regularization

---

## 2. Dependencies & Environment Setup

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended for training and Fisher Information computation)

### Installation
```bash
git clone https://github.com/PiyushLuitel-07/Full-Disk-Attention---Continual-Learning-.git
cd Full-Disk-Attention---Continual-Learning-

python3 -m venv .venv
source .venv/bin/activate

pip install torch torchvision numpy pandas pillow scikit-learn pyyaml wandb
```

If using Weights & Biases (W&B) for experiment tracking and Bayesian sweeps:
```bash
wandb login
```

---

## 3. Dataset Access, Labeling & Leakage Control

1. **Download Full-Disk Magnetograms (SDO/HMI via Helioviewer):**
   - Script: [`download_mag/scripts/download_jp2_safely_till_2026_july.py`](download_mag/scripts/download_jp2_safely_till_2026_july.py)
   - Downloads hourly compressed JPEG 2000 (`.jp2`) full-disk LoS magnetograms from **Dec. 2010 – Jul. 2026** (128,117 raw images).

2. **Create Binary 24-Hour Flare Labels (NOAA SWPC):**
   - Event Catalog: [`data_labeling/Catalogue/noaa_events_2010_2026.csv`](data_labeling/Catalogue/noaa_events_2010_2026.csv)
   - Labeling Scripts: [`data_labeling/scripts/create_noaa_labels_2010_2026.py`](data_labeling/scripts/create_noaa_labels_2010_2026.py) and [`data_labeling/scripts/create_noaa_binary_labels.py`](data_labeling/scripts/create_noaa_binary_labels.py)
   - Assigns `FL = 1` if at least one $\ge\mathrm{M}1.0$ flare starts within $(t,\, t + 24\,\mathrm{h}]$, else `NF = 0`.

3. **Audit & Enforce 24-Hour Purge Gaps:**
   - Audit Script: [`data_labeling/scripts/audit_noaa_stage1.py`](data_labeling/scripts/audit_noaa_stage1.py)
   - Removes 182 boundary images to carve out 24-hour `NF`-only purge windows between all splits, yielding **127,935** audited images across 8 chronological partitions (Stage 1: 18.54% FL $\rightarrow$ Stage 2: 8.49% FL $\rightarrow$ Stage 3: 42.36% FL).

---

## 4. Exact Project Files & Model Configurations

### Core Model & Training Pipeline (`modeling_phase1/`)
- **Attention CNN Architecture:** [`modeling_phase1/attention_model.py`](modeling_phase1/attention_model.py) & [`modeling_phase1/blocks.py`](modeling_phase1/blocks.py) (6 conv blocks + 3 linear attention estimators; $256\times 256\times 1$ input)
- **Data Loader & Training-Only Balancing:** [`modeling_phase1/dataloader.py`](modeling_phase1/dataloader.py) (geometric augmentations + minority oversampling applied strictly to training splits)
- **EWC & Fisher Information:** [`modeling_phase1/ewc.py`](modeling_phase1/ewc.py)
- **Stage-Wise Training Entrypoint:** [`modeling_phase1/ewc_train.py`](modeling_phase1/ewc_train.py)
- **Naive Sequential Fine-Tuning Baseline ($\lambda = 0$):** [`modeling_phase1/run_sequential_finetuning.py`](modeling_phase1/run_sequential_finetuning.py)
- **Evaluation & Future-Split Scoring (TSS, HSS, CSS):** [`modeling_phase1/evaluation.py`](modeling_phase1/evaluation.py) & [`modeling_phase1/evaluate_future.py`](modeling_phase1/evaluate_future.py)

### Hyperparameter Configurations Used in the Report
- **Optimizer & Schedule:** SGD (momentum `0.9`), `ReduceLROnPlateau` (factor `0.3`, patience `3`), early stopping (patience `12`, `min_delta=0.001`, max `100` epochs).
- **Stage 1 (25-trial W&B Bayesian Sweep — [`sweeps/stage1_bayesian.yaml`](sweeps/stage1_bayesian.yaml)):**
  - Learning rate: `1.43268e-3` | Weight decay: `2.762e-5` | Batch size: `64` (best holdout CSS `0.5329` at epoch 5)
- **Stage 2 (10-trial W&B Bayesian Sweep — [`sweeps/stage2_lambda_bayesian.yaml`](sweeps/stage2_lambda_bayesian.yaml)):**
  - EWC $\lambda$: `134.13616` | Stage 1 LR, WD, and batch size held fixed
- **Stage 3:**
  - EWC $\lambda$: `134.13616` | Stability-adjusted LR: `4.29803e-4` ($1.43268\times 10^{-3} \times 0.3$)

---

## 5. Reproducing the Main Experimental Results

### A. Naive Sequential Fine-Tuning Baseline ($\lambda = 0.0$)
Runs Stage 2 and Stage 3 sequentially from the Stage 1 winner checkpoint without EWC regularization:
```bash
python -m modeling_phase1.run_sequential_finetuning
```
- **Recorded Output:** [`results/noaa_sequential_finetuning_baseline/summary_metrics.json`](results/noaa_sequential_finetuning_baseline/summary_metrics.json)
  - Stage 2 $\rightarrow$ Stage 1 holdout CSS: `0.4440` (`83.32%` retention)
  - Stage 3 $\rightarrow$ Stage 1 holdout CSS: `0.1838` (`34.49%` retention), Test CSS: `0.0000` (catastrophic forgetting)

### B. Stage-Wise EWC ($\lambda = 134.13616$)
Run W&B Bayesian sweeps or stage-wise EWC training via [`modeling_phase1/ewc_train.py`](modeling_phase1/ewc_train.py):
```bash
# Stage 1 Bayesian sweep (or run ewc_train.py directly with Stage 1 winning hparams)
wandb sweep sweeps/stage1_bayesian.yaml

# Stage 2 EWC lambda sweep
wandb sweep sweeps/stage2_lambda_bayesian.yaml
```
- **Key Reported Results (EWC):**
  - Stage 2 $\rightarrow$ Stage 1 holdout CSS: `0.4820` (`90.45%` retention), Stage 2 holdout CSS: `0.1238`, Val CSS: `0.1404`
  - Stage 3 $\rightarrow$ Stage 1 holdout CSS: `0.3848` (`72.21%` retention), Test CSS: `0.0686`

### C. Evaluate Checkpoints on Future Splits
```bash
python -m modeling_phase1.evaluate_future
```