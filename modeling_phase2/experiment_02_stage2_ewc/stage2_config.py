"""Configuration for Phase 2 Experiment 2: Stage 2 EWC continual learning."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LABELS_DIR = ROOT / "data_labeling" / "data_labels" / "continual_stages_dec7_revised"
IMAGE_DIR = ROOT / "downloaded_data" / "hmi_jpgs"
RESULTS_DIR = ROOT / "results_phase2" / "stage2_ewc" / "runs"

DEFAULT_ANCHOR = ROOT / "results_phase2" / "stage2_ewc" / "anchors" / "stage1_dec9_best_ep2_ewc_ready.pt"

STAGE1_HOLDOUT_CSV = LABELS_DIR / "Stage1_holdout.csv"  # V1 (2015-03 .. 2018-12)
STAGE2_TRAIN_CSV = LABELS_DIR / "Stage2_train.csv"      # 2020-01 .. 2023-03
STAGE2_HOLDOUT_CSV = LABELS_DIR / "Stage2_holdout.csv"  # V2 (2023-03 .. 2023-06)
TEST_CSV = LABELS_DIR / "test_2025_2026_8m.csv"          # Untouched final test


CONFIG = {
    "experiment": "phase2_stage2_ewc",
    "ewc_lambda": 10.0,

    # Stage 2 optimization (architecture/normalization inherited from Stage 1 anchor).
    "train_min_year": None,
    "sampling": "full_training_data",
    "augmentation": "fl_expand_sep",  # FL-only: original + hflip + vflip + rot+5° copies; NF unchanged
    "loss": "sqrt_inverse_weighted_cross_entropy",
    "nf_class_weight": 1.0,
    "fl_class_weight": None,  # Computed as sqrt(NF / FL) unless --fl-weight is provided.

    "optimizer": "adamw",
    "backbone_learning_rate": 2e-6,
    "classifier_learning_rate": 1.5e-5,
    "min_backbone_learning_rate": 1e-8,
    "min_classifier_learning_rate": 1e-7,
    "weight_decay": 0.1,
    "batch_size": 64,
    "replay_csv": None,
    "replay_batch_size": 8,
    "replay_loss_weight": 1.0,
    "max_gradient_norm": 5.0,
    # Preserve Stage 1 feature normalization during Stage 2 adaptation.
    "adapt_batchnorm_running_stats": False,

    "epochs": 35,
    "scheduler": "reduce_lr_on_plateau",
    # Default protocol: pooled V1+V2 CSS. A macro V1/V2 diagnostic is opt-in.
    "selection_metric": "combined_v1v2_css",
    "scheduler_patience": 5,
    "scheduler_factor": 0.3,

    "num_workers": 8,
    "random_seed": 42,
}

WANDB_ENTITY = "piyush-luitel-texas-christian-university"
WANDB_PROJECT = "Full disk attention solar flare prediction with continual learning"
WANDB_TAGS = [
    "MobileNetV3-Large",
    "Phase-2",
    "Hybrid-GOES-NOAA",
    "Stage-2",
    "EWC",
    "continual-learning",
]
