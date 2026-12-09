"""Configuration for Phase 2 Experiment 1: Stage 1 full fine-tuning with single LR."""

from pathlib import Path


# Repository and Dec-7 chronological-split data/output locations.
ROOT = Path(__file__).resolve().parents[2]
LABELS_DIR = ROOT / "data_labeling" / "data_labels" / "continual_stages_dec7_revised"
IMAGE_DIR = ROOT / "downloaded_data" / "hmi_jpgs"
RESULTS_DIR = ROOT / "results_phase2" / "stage1_full_ft"

# Dec-7 protocol: Stage 1 train through Feb-2015; V1 begins after an exact 24-hour gap.
TRAIN_CSV = LABELS_DIR / "Stage1_train.csv"
HOLDOUT_CSV = LABELS_DIR / "Stage1_holdout.csv"
TEST_CSV = LABELS_DIR / "test_2025_2026_8m.csv"


CONFIG = {
    # Architecture: ImageNet weights are used only as the starting point; all layers update.
    "model": "mobilenet_v3_large",
    "pretrained": True,
    "freeze_backbone": False,
    "trainable_backbone_blocks": 2,
    "classifier_hidden_dim": 1280,
    "dropout": 0.2,
    "bn_momentum": 0.1,

    # Input preprocessing: ImageNet statistics matching the pretrained MobileNetV3 weights.
    "image_size": 512,
    "normalization": "imagenet",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],

    # Sampling & loss: full training data with sqrt(NF / FL) class weight.
    "sampling": "full_training_data",
    "loss": "sqrt_inverse_weighted_cross_entropy",
    "nf_class_weight": 1.0,
    "fl_class_weight": None,
    "augmentation": "none",

    # Optimization: differential LR with enough backbone speed to reach 0.93-0.95 train CSS.
    "optimizer": "adamw",
    "backbone_learning_rate": 5e-6,
    "classifier_learning_rate": 3e-5,
    "min_backbone_learning_rate": 1e-8,
    "min_classifier_learning_rate": 1e-7,
    "weight_decay": 0.1,
    "batch_size": 64,

    # Schedule & training length: fixed 35 epochs with patience=5 (matching exp 09/10).
    "epochs": 35,
    "scheduler": "reduce_lr_on_plateau",
    "scheduler_patience": 5,
    "scheduler_factor": 0.3,
    "cosine_eta_min": 1e-8,
    # ``css_at_0_5`` preserves the original protocol.  Exploratory sweeps
    # may select ``css_tuned`` or ``roc_auc`` on V1 only.
    "selection_metric": "css_at_0_5",

    # Mature checkpoint selection: best V1 holdout CSS after warmup and strong (>=0.90) training fit.
    "mature_min_epoch": 5,
    "mature_min_train_css": 0.90,

    "num_workers": 8,
    "random_seed": 42,
}


WANDB_ENTITY = "piyush-luitel-texas-christian-university"
WANDB_PROJECT = "Full disk attention solar flare prediction with continual learning"
WANDB_TAGS = [
    "MobileNetV3-Large",
    "Phase-2",
    "Hybrid-GOES-NOAA",
    "Stage-1",
    "full-finetuning",
    "differential-lr",
    "full-training-data",
    "imagenet-norm",
]
