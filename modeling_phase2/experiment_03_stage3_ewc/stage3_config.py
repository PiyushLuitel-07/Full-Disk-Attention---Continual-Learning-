"""Paths and defaults for reproducible Stage 3 continual-learning trials."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LABELS_DIR = ROOT / "data_labeling" / "data_labels" / "GOES_2010_2018_NOAA_2019_2026" / "CL_Labels_noaa_dates"
IMAGE_DIR = ROOT / "downloaded_data" / "hmi_jpgs"
RESULTS_DIR = ROOT / "results_phase2" / "stage3_ewc" / "runs"

# The final Stage-3 sweep should explicitly pass the Fisher anchor made from
# the selected Stage-2 Top-1 checkpoint.  This legacy pilot default remains
# only for backwards compatibility with earlier exploratory runs.
DEFAULT_ANCHOR = ROOT / "results_phase2" / "stage3_ewc" / "anchors" / "stage2_mature_epoch20_ewc_ready.pt"
STAGE1_HOLDOUT_CSV = LABELS_DIR / "Stage1_holdout.csv"
STAGE2_HOLDOUT_CSV = LABELS_DIR / "Stage2_holdout.csv"
STAGE3_TRAIN_CSV = LABELS_DIR / "Stage3_train.csv"
STAGE3_HOLDOUT_CSV = LABELS_DIR / "Stage3_holdout.csv"
TEST_CSV = LABELS_DIR / "test_2025_2026_8m.csv"
STAGE1_REPLAY_CSV = LABELS_DIR / "stage1_balanced_replay.csv"
STAGE2_REPLAY_CSV = LABELS_DIR / "stage2_balanced_replay.csv"
STAGE1_FL_REPLAY_CSV = LABELS_DIR / "stage1_fl_replay.csv"
STAGE2_FL_REPLAY_CSV = LABELS_DIR / "stage2_fl_replay.csv"

CONFIG = {
    "experiment": "phase2_stage3_ewc",
    "batch_size": 64,
    "stage1_replay_batch_size": 4,
    "stage2_replay_batch_size": 4,
    "cl_mode": "ewc_replay_balanced",
    "replay_mode": "balanced",
    "replay_per_stage": 4,
    "ewc_lambda_stage1": 25.0,
    "ewc_lambda_stage2": 50.0,
    "backbone_learning_rate": 2e-6,
    "classifier_learning_rate": 1.5e-5,
    "weight_decay": 0.1,
    "max_gradient_norm": 5.0,
    "epochs": 20,
    "scheduler_patience": 5,
    "scheduler_factor": 0.3,
    "num_workers": 8,
    "random_seed": 42,
    "adapt_batchnorm_running_stats": False,
}

WANDB_ENTITY = "piyush-luitel-texas-christian-university"
WANDB_PROJECT = "Full disk attention solar flare prediction with continual learning"
WANDB_TAGS = ["Phase-2", "Stage-3", "EWC", "balanced-replay", "MobileNetV3-Large"]
