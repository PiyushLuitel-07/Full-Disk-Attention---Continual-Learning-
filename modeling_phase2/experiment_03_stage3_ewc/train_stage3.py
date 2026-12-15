"""Stage 3 CL sweep: naive FT, EWC, FL-only replay, balanced replay, or both.

The primary checkpoint metric is pooled CSS on the direct concatenation of
V1+V2+V3.  Equal-stage macro CSS is logged as a diagnostic.  The final
chronological test is opt-in and must never be used while tuning.
"""

import argparse
import csv
import json
import logging
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import wandb
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import ConcatDataset


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE1_DIR = ROOT / "modeling_phase2" / "experiment_01_stage1_full_ft"
STAGE2_DIR = ROOT / "modeling_phase2" / "experiment_02_stage2_ewc"
sys.path[:0] = [str(HERE), str(STAGE1_DIR), str(STAGE2_DIR), str(ROOT / "modeling_phase1")]

from dataloader import IMAGENET_MEAN, IMAGENET_STD, dataset, loader, build_stage3_loaders  # noqa: E402
from diagnose_v2 import compute_roc_auc  # noqa: E402
from evaluation import calculate_classification_metrics  # noqa: E402
from ewc import move_ewc_anchor_to_device  # noqa: E402
from model import build_model  # noqa: E402
from stage3_config import (  # noqa: E402
    CONFIG, DEFAULT_ANCHOR, IMAGE_DIR, RESULTS_DIR, STAGE1_HOLDOUT_CSV,
    STAGE2_HOLDOUT_CSV, STAGE3_HOLDOUT_CSV, STAGE3_TRAIN_CSV,
    STAGE1_REPLAY_CSV, STAGE2_REPLAY_CSV, STAGE1_FL_REPLAY_CSV, STAGE2_FL_REPLAY_CSV,
    TEST_CSV, WANDB_ENTITY, WANDB_PROJECT, WANDB_TAGS,
)

# A small, complete screening design. It includes every ablation family,
# low/moderate cumulative EWC, the Stage-2 lambda=500 reference, both replay
# buffers, and both practical replay amounts. Seed confirmation comes later.
TRIAL_PRESETS = {
    "01_naive": ("naive", 0, 0, 0),
    "02_replay_fl_r2": ("replay_fl", 0, 0, 2),
    "03_replay_fl_r4": ("replay_fl", 0, 0, 4),
    "04_replay_balanced_r2": ("replay_balanced", 0, 0, 2),
    "05_replay_balanced_r4": ("replay_balanced", 0, 0, 4),
    "06_ewc_5_10": ("ewc_only", 5, 10, 0),
    "07_ewc_10_20": ("ewc_only", 10, 20, 0),
    "08_ewc_25_50": ("ewc_only", 25, 50, 0),
    "09_ewc_50_100": ("ewc_only", 50, 100, 0),
    "10_ewc_500_500": ("ewc_only", 500, 500, 0),
    "11_ewc_replay_fl_10_20_r2": ("ewc_replay_fl", 10, 20, 2),
    "12_ewc_replay_fl_10_20_r4": ("ewc_replay_fl", 10, 20, 4),
    "13_ewc_replay_fl_50_100_r2": ("ewc_replay_fl", 50, 100, 2),
    "14_ewc_replay_fl_500_500_r2": ("ewc_replay_fl", 500, 500, 2),
    "15_ewc_replay_balanced_10_20_r2": ("ewc_replay_balanced", 10, 20, 2),
    "16_ewc_replay_balanced_10_20_r4": ("ewc_replay_balanced", 10, 20, 4),
    "17_ewc_replay_balanced_50_100_r2": ("ewc_replay_balanced", 50, 100, 2),
    "18_ewc_replay_balanced_500_500_r2": ("ewc_replay_balanced", 500, 500, 2),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=DEFAULT_ANCHOR)
    parser.add_argument("--stage3-train-csv", type=Path, default=STAGE3_TRAIN_CSV)
    parser.add_argument("--stage2-holdout-csv", type=Path, default=STAGE2_HOLDOUT_CSV)
    parser.add_argument("--stage1-replay-csv", type=Path, default=STAGE1_REPLAY_CSV)
    parser.add_argument("--stage2-replay-csv", type=Path, default=STAGE2_REPLAY_CSV)
    parser.add_argument("--stage1-replay-batch-size", type=int, default=None)
    parser.add_argument("--stage2-replay-batch-size", type=int, default=None)
    parser.add_argument("--trial-preset", "--trial_preset", choices=TRIAL_PRESETS, default=None,
                        help="One fixed Stage-3 screening configuration.")
    parser.add_argument(
        "--cl-mode", "--cl_mode",
        choices=["naive", "replay_fl", "replay_balanced", "ewc_only", "ewc_replay_fl", "ewc_replay_balanced"],
        default="ewc_replay_balanced",
        help="Controls whether the trial uses EWC and/or the selected replay type.",
    )
    parser.add_argument("--replay-per-stage", "--replay_per_stage", type=int, default=None, help="Replay examples from each old stage; ignored by no-replay modes.")
    parser.add_argument("--ewc-lambda-stage1", "--ewc_lambda_stage1", type=float, default=None)
    parser.add_argument("--ewc-lambda-stage2", "--ewc_lambda_stage2", type=float, default=None)
    parser.add_argument("--backbone-lr", "--backbone_lr", type=float, default=None)
    parser.add_argument("--classifier-lr", "--classifier_lr", type=float, default=None)
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=None)
    parser.add_argument("--loss", choices=["sqrt_inverse_weighted_cross_entropy", "mild_weighted_cross_entropy", "ordinary_cross_entropy"], default=None)
    parser.add_argument("--nf-weight", "--nf_class_weight", dest="nf_weight", type=float, default=None)
    parser.add_argument("--fl-weight", "--fl_class_weight", dest="fl_weight", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=None)
    parser.add_argument("--scheduler-patience", "--scheduler_patience", type=int, default=None)
    parser.add_argument("--scheduler-factor", "--scheduler_factor", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=None)
    parser.add_argument("--adapt-bn", action="store_true", help="Update BatchNorm running statistics.")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate untouched final test; never use during tuning.")
    parser.add_argument("--skip-wandb", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def config_from(anchor, args):
    cfg = dict(CONFIG)
    if args.trial_preset:
        args.cl_mode, args.ewc_lambda_stage1, args.ewc_lambda_stage2, args.replay_per_stage = TRIAL_PRESETS[args.trial_preset]
    source = anchor.get("source_stage2_config", anchor.get("config", anchor.get("source_stage1_config", {})))
    for key in ("model", "classifier_hidden_dim", "dropout", "bn_momentum", "freeze_backbone", "trainable_backbone_blocks", "image_size", "normalization", "loss", "nf_class_weight", "fl_class_weight"):
        if key in source:
            cfg[key] = source[key]
    cfg["mean"] = list(source.get("mean", IMAGENET_MEAN))
    cfg["std"] = list(source.get("std", IMAGENET_STD))
    for key, value in {
        "stage1_replay_batch_size": args.stage1_replay_batch_size,
        "stage2_replay_batch_size": args.stage2_replay_batch_size,
        "ewc_lambda_stage1": args.ewc_lambda_stage1,
        "ewc_lambda_stage2": args.ewc_lambda_stage2,
        "backbone_learning_rate": args.backbone_lr,
        "classifier_learning_rate": args.classifier_lr,
        "weight_decay": args.weight_decay,
        "loss": args.loss,
        "nf_class_weight": args.nf_weight,
        "fl_class_weight": args.fl_weight,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "scheduler_patience": args.scheduler_patience,
        "scheduler_factor": args.scheduler_factor,
        "random_seed": args.seed,
        "num_workers": args.num_workers,
    }.items():
        if value is not None:
            cfg[key] = value
    uses_ewc = args.cl_mode.startswith("ewc")
    replay_mode = "fl_only" if args.cl_mode.endswith("_fl") else "balanced" if args.cl_mode.endswith("_balanced") else "none"
    replay_per_stage = int(args.replay_per_stage if args.replay_per_stage is not None else cfg["replay_per_stage"])
    if replay_per_stage < 0:
        raise ValueError("Replay examples per stage must be nonnegative.")
    cfg["requested_ewc_lambda_stage1"] = cfg["ewc_lambda_stage1"]
    cfg["requested_ewc_lambda_stage2"] = cfg["ewc_lambda_stage2"]
    cfg["cl_mode"] = args.cl_mode
    cfg["trial_preset"] = args.trial_preset
    cfg["replay_mode"] = replay_mode
    cfg["replay_per_stage"] = replay_per_stage if replay_mode != "none" else 0
    if not uses_ewc:
        cfg["ewc_lambda_stage1"] = cfg["ewc_lambda_stage2"] = 0.0
    if replay_mode == "none":
        cfg["stage1_replay_batch_size"] = cfg["stage2_replay_batch_size"] = 0
        cfg["stage1_replay_csv"] = cfg["stage2_replay_csv"] = None
    else:
        cfg["stage1_replay_batch_size"] = cfg["stage2_replay_batch_size"] = cfg["replay_per_stage"]
        if replay_mode == "fl_only":
            cfg["stage1_replay_csv"], cfg["stage2_replay_csv"] = str(STAGE1_FL_REPLAY_CSV), str(STAGE2_FL_REPLAY_CSV)
        else:
            cfg["stage1_replay_csv"], cfg["stage2_replay_csv"] = str(STAGE1_REPLAY_CSV), str(STAGE2_REPLAY_CSV)
    cfg["adapt_batchnorm_running_stats"] = bool(args.adapt_bn)
    cfg["evaluate_test"] = bool(args.evaluate_test)
    if args.stage1_replay_csv != STAGE1_REPLAY_CSV or args.stage2_replay_csv != STAGE2_REPLAY_CSV:
        cfg["stage1_replay_csv"], cfg["stage2_replay_csv"] = str(args.stage1_replay_csv), str(args.stage2_replay_csv)
    if min(cfg["ewc_lambda_stage1"], cfg["ewc_lambda_stage2"]) < 0:
        raise ValueError("EWC lambdas must be nonnegative.")
    return cfg


def setup_logger(path):
    logger = logging.getLogger("phase2_stage3_ewc")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def rates(metrics):
    total = metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"]
    negatives = metrics["tn"] + metrics["fp"]
    metrics["predicted_fl_rate"] = (metrics["tp"] + metrics["fp"]) / total if total else 0.0
    metrics["false_positive_rate"] = metrics["fp"] / negatives if negatives else 0.0
    return metrics


def evaluate(model, data_loader, criterion, device):
    model.eval()
    loss_sum, predictions, probabilities, targets = 0.0, [], [], []
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * len(labels)
            predictions.extend(logits.argmax(1).cpu().tolist())
            probabilities.extend(torch.softmax(logits, 1)[:, 1].cpu().tolist())
            targets.extend(labels.cpu().tolist())
    metrics = rates(calculate_classification_metrics(predictions, targets))
    metrics.update(loss=loss_sum / len(targets), roc_auc=compute_roc_auc(probabilities, targets))
    return metrics


def ewc_terms(model, anchors):
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    values = {}
    for anchor in anchors:
        penalty = next(iter(parameters.values())).new_zeros(())
        if set(anchor["fisher"]) != set(parameters):
            raise ValueError("EWC parameter names do not match the Stage 3 model.")
        for name, parameter in parameters.items():
            penalty += (anchor["fisher"][name] * (parameter - anchor["parameters"][name]).square()).sum()
        values[anchor["stage"]] = penalty
    return values


def train_epoch(model, loaders, criterion, optimizer, anchors, cfg, device):
    model.train()
    if not cfg["adapt_batchnorm_running_stats"]:
        for module in model.modules():
            if isinstance(module, _BatchNorm):
                module.eval()
    def repeat(data_loader):
        while True:
            yield from data_loader
    r1_iter = repeat(loaders["stage1_replay"]) if loaders["stage1_replay"] is not None else None
    r2_iter = repeat(loaders["stage2_replay"]) if loaders["stage2_replay"] is not None else None
    sums = {key: 0.0 for key in ("loss", "classification_loss", "ewc_stage1_loss", "ewc_stage2_loss")}
    count, predictions, targets = 0, [], []
    for images, labels in loaders["stage3_train"]:
        batches = [(images, labels)]
        if r1_iter is not None:
            batches.extend([next(r1_iter), next(r2_iter)])
        images = torch.cat([batch[0] for batch in batches]).to(device, non_blocking=True)
        labels = torch.cat([batch[1] for batch in batches]).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        classification_loss = criterion(logits, labels)
        zero = classification_loss.new_zeros(())
        raw = ewc_terms(model, anchors) if anchors else {}
        ewc1 = 0.5 * cfg["ewc_lambda_stage1"] * raw.get(1, zero)
        ewc2 = 0.5 * cfg["ewc_lambda_stage2"] * raw.get(2, zero)
        loss = classification_loss + ewc1 + ewc2
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Stage 3 loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_gradient_norm"])
        optimizer.step()
        batch_size = len(labels)
        count += batch_size
        sums["loss"] += loss.detach().item() * batch_size
        sums["classification_loss"] += classification_loss.detach().item() * batch_size
        sums["ewc_stage1_loss"] += ewc1.detach().item() * batch_size
        sums["ewc_stage2_loss"] += ewc2.detach().item() * batch_size
        predictions.extend(logits.argmax(1).detach().cpu().tolist())
        targets.extend(labels.cpu().tolist())
    metrics = rates(calculate_classification_metrics(predictions, targets))
    metrics.update({key: value / count for key, value in sums.items()})
    return metrics


def optimizer_for(model, cfg):
    groups = {(part, decay): [] for part in ("backbone", "classifier") for decay in (0, 1)}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            part = "classifier" if name.startswith("classifier.") else "backbone"
            decay = int(not (name.endswith(".bias") or parameter.ndim == 1))
            groups[part, decay].append(parameter)
    rates_by_part = {"backbone": cfg["backbone_learning_rate"], "classifier": cfg["classifier_learning_rate"]}
    return AdamW([
        {"params": groups[part, decay], "lr": rates_by_part[part], "weight_decay": cfg["weight_decay"] if decay else 0.0}
        for part in ("backbone", "classifier") for decay in (1, 0) if groups[part, decay]
    ])


def criterion_for(cfg, device):
    """Use the Stage-1/2 class-weighted CE recipe without changing the data prior."""
    if cfg["loss"] == "ordinary_cross_entropy":
        weights = (1.0, 1.0)
    else:
        weights = (float(cfg["nf_class_weight"]), float(cfg["fl_class_weight"]))
    cfg["nf_class_weight"], cfg["fl_class_weight"] = weights
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))


def save(path, model, epoch, metrics, anchor, cfg):
    torch.save({
        "completed_stage": 3,
        "architecture": "mobilenet_v3_large",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
        "config": cfg,
        "ewc_history": anchor["ewc_history"],
    }, path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def log_metrics(logger, name, metrics):
    logger.info(
        f"  {name:<24} | CSS={metrics['css']:.4f} AUC={metrics['roc_auc']:.4f} "
        f"TSS={metrics['tss']:.4f} HSS={metrics['hss']:.4f} "
        f"Rec={metrics['recall']:.4f} FPR={metrics['false_positive_rate']:.4f}"
    )


def macro_css(metrics):
    """Equal-stage CSS: each of V1, V2, and V3 contributes one third."""
    return sum(metrics[split]["css"] for split in ("v1", "v2", "v3")) / 3.0


def main():
    args = parse_args()
    required = [args.anchor, args.stage3_train_csv, STAGE1_HOLDOUT_CSV, args.stage2_holdout_csv, STAGE3_HOLDOUT_CSV]
    missing = [str(path) for path in required if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
    def times(path):
        with path.open(newline="") as handle:
            return [datetime.strptime(Path(row["label"]).name[5:24], "%Y.%m.%d_%H.%M.%S")
                    for row in csv.DictReader(handle)]
    from datetime import timedelta
    if min(times(args.stage3_train_csv)) - max(times(args.stage2_holdout_csv)) < timedelta(hours=24):
        raise ValueError("Stage 3 training must start at least 24 hours after V2 ends.")
    anchor = torch.load(args.anchor, map_location="cpu", weights_only=False)
    if anchor.get("completed_stage") != 2:
        raise ValueError("Anchor must be a Stage 2 checkpoint.")
    cfg = config_from(anchor, args)
    source_config = anchor.get("source_stage2_config", anchor.get("config", {}))
    if source_config.get("holdout_csv") and Path(source_config["holdout_csv"]).resolve() != args.stage2_holdout_csv.resolve():
        raise ValueError("Stage 2 checkpoint was selected using a different V2 holdout.")
    history_stages = [item["stage"] for item in anchor.get("ewc_history", [])]
    if cfg["ewc_lambda_stage1"] or cfg["ewc_lambda_stage2"]:
        if history_stages != [1, 2]:
            raise ValueError("EWC trials require ordered Stage 1 and Stage 2 Fisher anchors.")
    elif history_stages not in ([1], [1, 2]):
        raise ValueError("Stage 2 checkpoint must retain its Stage 1 history.")
    cfg["stage3_train_csv"] = str(args.stage3_train_csv)
    cfg["stage2_holdout_csv"] = str(args.stage2_holdout_csv)
    if cfg["stage1_replay_batch_size"]:
        replay_required = [Path(cfg["stage1_replay_csv"]), Path(cfg["stage2_replay_csv"])]
        missing = [str(path) for path in replay_required if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing replay CSV files:\n" + "\n".join(missing))
    random.seed(cfg["random_seed"]); torch.manual_seed(cfg["random_seed"]); torch.cuda.manual_seed_all(cfg["random_seed"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.cuda.set_device(0)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.run_name}" if args.run_name else "_pilot"
    run_dir = RESULTS_DIR / f"mobilenet_stage3_ewc_{stamp}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = setup_logger(run_dir / "training.log")
    mean, std = tuple(cfg["mean"]), tuple(cfg["std"])
    replay_paths = (cfg["stage1_replay_csv"], cfg["stage2_replay_csv"])
    if any(path is None for path in replay_paths) and any((cfg["stage1_replay_batch_size"], cfg["stage2_replay_batch_size"])):
        raise ValueError("Replay batches require both replay CSV paths.")
    loaders = build_stage3_loaders(
        cfg, IMAGE_DIR, args.stage3_train_csv,
        Path(cfg["stage1_replay_csv"]) if cfg["stage1_replay_csv"] else None,
        Path(cfg["stage2_replay_csv"]) if cfg["stage2_replay_csv"] else None,
        mean, std,
    )
    v1 = loader(dataset(STAGE1_HOLDOUT_CSV, IMAGE_DIR, mean, std), cfg["batch_size"], cfg["num_workers"])
    v2 = loader(dataset(args.stage2_holdout_csv, IMAGE_DIR, mean, std), cfg["batch_size"], cfg["num_workers"])
    v3 = loader(dataset(STAGE3_HOLDOUT_CSV, IMAGE_DIR, mean, std), cfg["batch_size"], cfg["num_workers"])
    combined = loader(ConcatDataset([v1.dataset, v2.dataset, v3.dataset]), cfg["batch_size"], cfg["num_workers"])
    test = loader(dataset(TEST_CSV, IMAGE_DIR, mean, std), cfg["batch_size"], cfg["num_workers"]) if cfg["evaluate_test"] else None
    model = build_model(pretrained=False, freeze_backbone=bool(cfg.get("freeze_backbone", False)), trainable_backbone_blocks=int(cfg.get("trainable_backbone_blocks", 2)), hidden_dim=int(cfg.get("classifier_hidden_dim", 1280)), dropout=float(cfg.get("dropout", 0.2)), bn_momentum=cfg.get("bn_momentum", 0.1)).to(device)
    model.load_state_dict(anchor["model_state_dict"], strict=True)
    anchors = [move_ewc_anchor_to_device(item, device) for item in anchor["ewc_history"]] if any((cfg["ewc_lambda_stage1"], cfg["ewc_lambda_stage2"])) else []
    criterion = criterion_for(cfg, device)
    optimizer = optimizer_for(model, cfg)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=cfg["scheduler_factor"], patience=cfg["scheduler_patience"])
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    run = None
    if not args.skip_wandb:
        run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=run_dir.name, dir=str(run_dir), tags=WANDB_TAGS, config=cfg)
        run.define_metric("epoch")
        for group in ("stage3_train", "v1", "v2", "v3", "combined", "macro_holdout"): run.define_metric(f"{group}/*", step_metric="epoch")
    logger.info(f"Stage 3 run: {run_dir}")
    logger.info(f"Anchor: {args.anchor} | CL mode={cfg['cl_mode']} | EWC lambdas: S1={cfg['ewc_lambda_stage1']:g}, S2={cfg['ewc_lambda_stage2']:g}")
    logger.info(f"Mixed batch: Stage3={loaders['stage3_batch_size']} | S1 replay={cfg['stage1_replay_batch_size']} | S2 replay={cfg['stage2_replay_batch_size']} | total={cfg['batch_size']} | replay={cfg['replay_mode']}")
    logger.info(f"BN running stats: {'adapt' if cfg['adapt_batchnorm_running_stats'] else 'frozen'} | Test: {'ENABLED' if test else 'SKIPPED'}")
    logger.info(f"Loss: {cfg['loss']} | Loss weights: NF={cfg['nf_class_weight']:.4f}, FL={cfg['fl_class_weight']:.4f}")
    ep0 = {"v1": evaluate(model, v1, criterion, device), "v2": evaluate(model, v2, criterion, device), "v3": evaluate(model, v3, criterion, device), "combined": evaluate(model, combined, criterion, device)}
    logger.info("Epoch 00 (Stage 2 mature zero-shot):")
    for name, metrics in ep0.items(): log_metrics(logger, name.upper(), metrics)
    logger.info(f"  MACRO V1+V2+V3 | CSS={macro_css(ep0):.4f}")
    best_css, rows = float("-inf"), []
    best_path, last_path = run_dir / "stage3_best_combined.pt", run_dir / "stage3_last.pt"
    for epoch in range(1, cfg["epochs"] + 1):
        started = time.perf_counter()
        online = train_epoch(model, loaders, criterion, optimizer, anchors, cfg, device)
        metrics = {"stage3_train": evaluate(model, loaders["stage3_train_eval"], criterion, device), "v1": evaluate(model, v1, criterion, device), "v2": evaluate(model, v2, criterion, device), "v3": evaluate(model, v3, criterion, device), "combined": evaluate(model, combined, criterion, device)}
        macro = macro_css(metrics)
        scheduler.step(metrics["combined"]["css"])
        saved = []
        if metrics["combined"]["css"] > best_css:
            best_css = metrics["combined"]["css"]
            save(best_path, model, epoch, metrics, anchor, cfg); saved.append("best_combined")
        if epoch == cfg["epochs"]:
            save(last_path, model, epoch, metrics, anchor, cfg); saved.append("last_epoch")
        logger.info(f"Epoch {epoch:02d}/{cfg['epochs']} | time={time.perf_counter()-started:.1f}s | online loss={online['loss']:.4f} CE={online['classification_loss']:.4f} EWC1={online['ewc_stage1_loss']:.4f} EWC2={online['ewc_stage2_loss']:.4f}")
        for name, value in metrics.items(): log_metrics(logger, name.upper() + (" [PRIMARY]" if name == "combined" else ""), value)
        logger.info(f"  MACRO V1+V2+V3 [equal-stage] | CSS={macro:.4f}")
        if saved: logger.info(f"  [SAVED] {', '.join(saved)} | best combined CSS={best_css:.4f}")
        row = {"epoch": epoch, "macro_v1v2v3_css": macro, **{f"online_{k}": v for k, v in online.items()}}
        for name, value in metrics.items(): row.update({f"{name}_{k}": v for k, v in value.items()})
        rows.append(row); write_csv(run_dir / "epoch_metrics.csv", rows)
        if run is not None:
            payload = {"epoch": epoch, "best_combined/css": best_css, "macro_holdout/css": macro, **{f"online/{k}": v for k, v in online.items()}}
            for name, value in metrics.items(): payload.update({f"{name}/{k}": v for k, v in value.items()})
            run.log(payload)
    final_rows = []
    checkpoints = [("epoch0_stage2", 0, None), ("best_combined", None, best_path), ("last_epoch", None, last_path)]
    logger.info("=" * 85)
    logger.info("FINAL CHECKPOINT EVALUATIONS")
    for name, epoch, path in checkpoints:
        if path is None:
            model.load_state_dict(anchor["model_state_dict"], strict=True)
        else:
            state = torch.load(path, map_location=device, weights_only=False); model.load_state_dict(state["model_state_dict"]); epoch = state["epoch"]
        all_metrics = {"v1": evaluate(model, v1, criterion, device), "v2": evaluate(model, v2, criterion, device), "v3": evaluate(model, v3, criterion, device), "combined_v1v2v3": evaluate(model, combined, criterion, device)}
        macro = sum(all_metrics[split]["css"] for split in ("v1", "v2", "v3")) / 3.0
        if test is not None: all_metrics["test"] = evaluate(model, test, criterion, device)
        logger.info(f"Checkpoint [{name}] | epoch={epoch} | Macro V1+V2+V3 CSS={macro:.4f}")
        for split, value in all_metrics.items():
            log_metrics(logger, split.upper(), value)
        for split, value in all_metrics.items(): final_rows.append({"checkpoint": name, "epoch": epoch, "split": split, "macro_v1v2v3_css": macro, **value})
        if run is not None:
            payload = {f"final/{name}/epoch": epoch, f"final/{name}/macro_v1v2v3_css": macro}
            for split, value in all_metrics.items():
                payload.update({f"final/{name}/{split}/{key}": metric for key, metric in value.items()})
            run.log(payload)
    write_csv(run_dir / "final_metrics.csv", final_rows)
    if run is not None: run.finish()


if __name__ == "__main__":
    main()
