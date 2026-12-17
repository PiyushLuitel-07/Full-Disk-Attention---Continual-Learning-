"""Offline joint baseline on the exact splits used by the December 14 Stage 3 runs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABEL_DIR = ROOT / "data_labeling/data_labels/joint_dec14"
IMAGE_DIR = ROOT / "downloaded_data/hmi_jpgs"
RESULTS_DIR = ROOT / "results_phase2/joint_dec14"
JOINT_TRAIN_CSV = LABEL_DIR / "joint_train.csv"
HOLDOUT_CSVS = {
    "stage1": LABEL_DIR / "v1.csv",
    "stage2": LABEL_DIR / "v2.csv",
    "stage3": LABEL_DIR / "v3.csv",
}
VALIDATION_CSV = LABEL_DIR / "pooled_v1_v2_v3.csv"
TEST_CSV = LABEL_DIR / "test.csv"

CONFIG = {
    "model": "mobilenet_v3_large", "pretrained": True,
    "input_channels": 3,
    "classifier_hidden_dim": 1280, "dropout": 0.22390435199863215,
    "bn_momentum": 0.1, "batch_size": 64, "epochs": 35,
    "backbone_learning_rate": 5e-6,
    "classifier_learning_rate": 3e-5,
    "weight_decay": 0.1965771535821511,
    "nf_class_weight": 1.0, "fl_class_weight": 1.0,
    "flare_weight_mode": "none",
    "loss": "ordinary_cross_entropy",
    "optimizer": "adamw", "scheduler": "reduce_on_plateau",
    "scheduler_patience": 3, "scheduler_factor": 0.3,
    "min_backbone_learning_rate": 1e-8,
    "min_classifier_learning_rate": 1e-7,
    "normalization": "shared_grayscale", "augmentation": "flare_hflip_rot5_copies",
    "grayscale_mean": 0.5, "grayscale_std": 0.5,
    "preserve_pretrained_bn_stats": True,
    "num_workers": 8, "random_seed": 42,
    "checkpoint_selection": "maximum_pooled_v1_v2_v3_css",
}
WANDB_ENTITY = "piyush-luitel-texas-christian-university"
WANDB_PROJECT = "Full disk attention solar flare prediction with continual learning"
WANDB_TAGS = ["MobileNetV3-Large", "offline-joint", "dec14-splits"]
