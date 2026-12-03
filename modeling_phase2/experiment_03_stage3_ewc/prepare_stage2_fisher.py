"""Create a cumulative Stage 1 + Stage 2 EWC anchor for Stage 3 training.

The selected Stage 2 checkpoint already contains the immutable Stage 1 Fisher
history.  This script estimates a second, per-example empirical Fisher on the
original (unaugmented) Stage 2 training images and saves both anchors together.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import wandb


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE1_DIR = ROOT / "modeling_phase2" / "experiment_01_stage1_full_ft"
STAGE2_DIR = ROOT / "modeling_phase2" / "experiment_02_stage2_ewc"
sys.path[:0] = [str(STAGE1_DIR), str(STAGE2_DIR)]

from dataloader import IMAGENET_MEAN, IMAGENET_STD, MagnetogramDataset, _loader  # noqa: E402
from ewc import (  # noqa: E402
    calculate_per_example_empirical_fisher,
    fisher_statistics,
    save_parameter_snapshot,
    validate_fisher,
)
from model import build_model  # noqa: E402


LABELS_DIR = (
    ROOT / "data_labeling" / "data_labels" / "GOES_2010_2018_NOAA_2019_2026"
    / "CL_Labels_noaa_dates"
)
IMAGE_DIR = ROOT / "downloaded_data" / "hmi_jpgs"
STAGE2_TRAIN_CSV = LABELS_DIR / "Stage2_train.csv"
DEFAULT_CHECKPOINT = (
    ROOT / "results_phase2" / "stage2_ewc" / "runs"
    / "mobilenet_stage2_ewc_20261202_105319_stage2_tune_lam50_replay8_e20"
    / "stage2_last.pt"
)
DEFAULT_OUTPUT = (
    ROOT / "results_phase2" / "stage3_ewc" / "anchors"
    / "stage2_mature_epoch20_ewc_ready.pt"
)

WANDB_ENTITY = "piyush-luitel-texas-christian-university"
WANDB_PROJECT = "Full disk attention solar flare prediction with continual learning"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--train-csv", type=Path, default=STAGE2_TRAIN_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fisher-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-wandb", action="store_true")
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_stage2_checkpoint(checkpoint, path):
    required = {"completed_stage", "model_state_dict", "config", "ewc_history"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"{path} is missing checkpoint keys: {sorted(missing)}")
    if checkpoint["completed_stage"] != 2:
        raise ValueError("Fisher source must be a selected Stage 2 checkpoint.")
    if not checkpoint["ewc_history"]:
        raise ValueError("Stage 2 checkpoint has no inherited Stage 1 EWC history.")
    if checkpoint.get("architecture", "mobilenet_v3_large") != "mobilenet_v3_large":
        raise ValueError("Only MobileNetV3-Large checkpoints are supported.")


def main():
    args = parse_args()
    if args.fisher_batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Fisher batch size must be positive and workers nonnegative.")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {args.checkpoint}")
    if not args.train_csv.is_file():
        raise FileNotFoundError(f"Stage 2 training CSV not found: {args.train_csv}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Anchor already exists: {args.output}; use --overwrite to replace it.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    require_stage2_checkpoint(checkpoint, args.checkpoint)
    cfg = checkpoint["config"]
    model = build_model(
        pretrained=False,
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        trainable_backbone_blocks=int(cfg.get("trainable_backbone_blocks", 2)),
        hidden_dim=int(cfg.get("classifier_hidden_dim", 1280)),
        dropout=float(cfg.get("dropout", 0.2)),
        bn_momentum=cfg.get("bn_momentum", 0.1),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    mean = tuple(cfg.get("mean", IMAGENET_MEAN))
    std = tuple(cfg.get("std", IMAGENET_STD))
    dataset = MagnetogramDataset(args.train_csv, IMAGE_DIR, mean=mean, std=std, augmentation="none")
    loader = _loader(dataset, batch_size=args.fisher_batch_size, num_workers=args.num_workers, shuffle=False)
    fl_count = sum(dataset.targets)
    nf_count = len(dataset.targets) - fl_count

    run = None
    if not args.skip_wandb:
        run = wandb.init(
            entity=WANDB_ENTITY,
            project=WANDB_PROJECT,
            name=f"phase2_stage2_fisher_prep_{datetime.now():%Y%m%d_%H%M%S}",
            tags=["Phase-2", "Stage-2", "Stage-3", "EWC", "fisher-preparation"],
            job_type="fisher-preparation",
            config={
                "source_stage2_checkpoint": str(args.checkpoint),
                "source_selected_epoch": checkpoint.get("epoch"),
                "fisher_batch_size": args.fisher_batch_size,
                "fisher_samples": len(dataset),
                "fisher_estimator": "per_example_empirical_fisher_vmap",
                "augmentation": "none",
            },
        )

    print(f"Device: {device}")
    print(f"Source Stage 2 checkpoint: {args.checkpoint}")
    print(f"Source Stage 2 selected epoch: {checkpoint.get('epoch')}")
    print(f"Inherited EWC stages: {[item['stage'] for item in checkpoint['ewc_history']]}")
    print(f"Fisher data: NF={nf_count:,}, FL={fl_count:,}, total={len(dataset):,}")
    print(f"Fisher batch size: {args.fisher_batch_size}")
    print("Estimator: per-example empirical Fisher, model.eval(), no augmentation")

    started = time.perf_counter()
    fisher = calculate_per_example_empirical_fisher(model, loader, device)
    elapsed = time.perf_counter() - started
    parameters = save_parameter_snapshot(model)
    validate_fisher(fisher, expected_names=set(parameters))
    statistics = fisher_statistics(fisher)

    history = checkpoint["ewc_history"] + [{
        "stage": 2,
        "fisher": fisher,
        "parameters": parameters,
    }]
    metadata = {
        "schema_version": 1,
        "completed_stage": 2,
        "source_stage2_checkpoint": str(args.checkpoint.resolve()),
        "source_stage2_checkpoint_sha256": sha256(args.checkpoint),
        "source_selected_epoch": int(checkpoint["epoch"]),
        "data_csv": str(args.train_csv.resolve()),
        "samples": len(dataset),
        "class_counts": {"NF": nf_count, "FL": fl_count},
        "estimator": "per_example_empirical_fisher_vmap",
        "formula": "mean_i(square(gradient_i(negative_log_likelihood)))",
        "uses_ground_truth_labels": True,
        "model_mode": "eval",
        "augmentation": "none",
        "batch_size": args.fisher_batch_size,
        "num_workers": args.num_workers,
        "seconds": elapsed,
        "statistics": statistics,
    }
    anchor = {
        "completed_stage": 2,
        "architecture": "mobilenet_v3_large",
        "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "source_stage2_config": cfg,
        "ewc_history": history,
        "stage2_fisher_metadata": metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(anchor, args.output)
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Fisher calculation completed in {elapsed:.1f}s")
    print(f"Fisher statistics | mean={statistics['mean']:.6g} | p99={statistics['p99']:.6g} | max={statistics['max']:.6g}")
    print(f"Cumulative Stage 1+2 EWC anchor: {args.output}")
    if run is not None:
        run.log({"fisher/seconds": elapsed, **{f"fisher/{key}": value for key, value in statistics.items()}})
        run.finish()


if __name__ == "__main__":
    main()
