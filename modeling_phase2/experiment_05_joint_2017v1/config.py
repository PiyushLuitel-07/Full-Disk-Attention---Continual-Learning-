"""Offline joint baseline with the 2017 V1 and current V2/V3 splits."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABEL_DIR = ROOT / "data_labeling/data_labels/joint_2017v1"
IMAGE_DIR = ROOT / "downloaded_data/hmi_jpgs"
RESULTS_DIR = ROOT / "results_phase2/joint_2017v1"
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
    "classifier_hidden_dim": 1280, "dropout": 0.2,
    "bn_momentum": 0.1, "batch_size": 64, "epochs": 10,
    "backbone_learning_rate": 5e-6,
    "classifier_learning_rate": 3e-5,
    "weight_decay": 0.1,
    "nf_class_weight": 1.0, "fl_class_weight": None,
    "loss": "sqrt_inverse_weighted_cross_entropy",
    "optimizer": "adamw", "scheduler": "reduce_lr_on_plateau",
    "scheduler_patience": 2, "scheduler_factor": 0.3,
    "min_backbone_learning_rate": 1e-8,
    "min_classifier_learning_rate": 1e-7,
    "normalization": "imagenet", "augmentation": "none",
    "num_workers": 8, "random_seed": 42,
    "checkpoint_selection": "maximum_pooled_v1_v2_v3_css",
}
WANDB_ENTITY = "piyush-luitel-texas-christian-university"
WANDB_PROJECT = "Full disk attention solar flare prediction with continual learning"
WANDB_TAGS = ["MobileNetV3-Large", "offline-joint", "2017-v1", "2020-stage2"]
