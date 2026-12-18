"""Run one three-stage NOAA joint-training Bayesian-sweep trial."""

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import torch
import wandb
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import (
    CONFIG,
    HOLDOUT_CSVS,
    IMAGE_DIR,
    JOINT_TRAIN_CSV,
    RESULTS_DIR,
    VALIDATION_CSV,
    TEST_CSV,
    WANDB_ENTITY,
    WANDB_PROJECT,
    WANDB_TAGS,
)
from dataloader import build_loader, class_counts, validate_csv_splits
from evaluation import classification_metrics
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--scheduler-patience", type=int, default=None)
    parser.add_argument("--input-channels", type=int, choices=(1, 3), default=None)
    parser.add_argument("--augmentation", choices=("none", "flare_hflip_rot5_copies"), default=None)
    parser.add_argument("--flare-weight-mode", choices=("none", "sqrt_inverse"), default=None)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Directory containing train.csv, validation.csv, and test.csv")
    parser.add_argument("--results-dir", type=Path, default=None)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    predictions, targets, scores, loss_sum, count = [], [], [], 0.0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += labels.numel()
            loss_sum += loss.item() * labels.numel()
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
            scores.extend(logits.softmax(1)[:, 1].detach().cpu().tolist())
            targets.extend(labels.cpu().tolist())
    metrics = classification_metrics(predictions, targets, scores)
    metrics["loss"] = loss_sum / count
    return metrics


def build_optimizer(model, config):
    groups = {(part, decay): [] for part in ("backbone", "classifier") for decay in (0, 1)}
    for name, parameter in model.named_parameters():
        part = "classifier" if name.startswith("classifier.") else "backbone"
        decay = int(not (name.endswith(".bias") or parameter.ndim == 1))
        groups[part, decay].append(parameter)
    backbone_lr = config["backbone_learning_rate"]
    classifier_lr = config["classifier_learning_rate"]
    rates = {"backbone": backbone_lr, "classifier": classifier_lr}
    parameters = [
        {
            "params": groups[part, decay],
            "lr": rates[part],
            "weight_decay": config["weight_decay"] if decay else 0.0,
        }
        for part in ("backbone", "classifier")
        for decay in (1, 0)
    ]
    return AdamW(parameters), classifier_lr


def checkpoint(model, epoch, train_metrics, holdout, config):
    return {
        "architecture": "mobilenet_v3_large",
        "experiment": "noaa_joint_training_experiment_19",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "train_metrics": train_metrics,
        "pooled_holdout_metrics": holdout,
        "config": config,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint_metrics(model, path, loaders, criterion, device):
    saved = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    return {
        name: run_epoch(model, loader, criterion, device)
        for name, loader in loaders.items()
    }


def log_curves(run, rows):
    epochs = [row["epoch"] for row in rows]
    series = {
        "css": ["train_eval_css", "holdout_css"],
        "loss": ["train_eval_loss", "holdout_loss"],
        "recall": ["train_eval_recall", "holdout_recall"],
        "false_positive_rate": ["train_eval_false_positive_rate", "holdout_false_positive_rate"],
        "roc_auc": ["train_eval_roc_auc", "holdout_roc_auc"],
    }
    for metric, columns in series.items():
        run.log({
            f"learning_curves/{metric}": wandb.plot.line_series(
                xs=epochs,
                ys=[[row[column] for row in rows] for column in columns],
                keys=[column.replace("_", " ") for column in columns],
                title=f"Joint training and stage holdout {metric} across epochs",
                xname="Epoch",
            )
        })


def validate_config(config):
    if config["epochs"] <= 0 or config["batch_size"] <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if config["backbone_learning_rate"] <= 0 or config["classifier_learning_rate"] <= 0:
        raise ValueError("learning rates and multiplier must be positive")
    if config["weight_decay"] < 0 or config["nf_class_weight"] <= 0:
        raise ValueError("weight decay must be nonnegative and NF weight positive")
    if config["flare_weight_mode"] not in {"none", "sqrt_inverse"}:
        raise ValueError("Unsupported flare weight mode")
    if config["nf_class_weight"] != 1.0:
        raise ValueError("This comparison keeps NF weight at 1")
    if config["flare_weight_mode"] == "none" and (
        config["loss"] != "ordinary_cross_entropy" or config["fl_class_weight"] != 1.0
    ):
        raise ValueError("Unweighted mode requires ordinary cross-entropy with FL weight 1")
    if config["augmentation"] not in {"none", "flare_hflip_rot5_copies"}:
        raise ValueError("Unsupported augmentation")
    if config["normalization"] not in {"imagenet", "shared_grayscale"}:
        raise ValueError("Unsupported normalization")
    if config["augmentation"] == "flare_hflip_rot5_copies" and config["normalization"] != "shared_grayscale":
        raise ValueError("Neutral rotation fill requires shared grayscale normalization")
    if config["grayscale_std"] <= 0:
        raise ValueError("Grayscale normalization std must be positive")
    if config["input_channels"] not in (1, 3):
        raise ValueError("input_channels must be 1 or 3")
    if config["input_channels"] == 1 and config["normalization"] != "shared_grayscale":
        raise ValueError("One-channel input requires shared grayscale normalization")


def main():
    args = parse_args()
    if args.data_dir is None:
        train_csv, validation_csv, test_csv = JOINT_TRAIN_CSV, VALIDATION_CSV, TEST_CSV
        holdout_csvs = HOLDOUT_CSVS
        validation_role = "pooled_v1_v2_v3_checkpoint_selection"
    else:
        train_csv = args.data_dir / "train.csv"
        validation_csv = args.data_dir / "validation.csv"
        test_csv = args.data_dir / "test.csv"
        holdout_csvs = {"chronological_validation": validation_csv}
        validation_role = "chronological_2024_2025_checkpoint_selection"
    results_dir = args.results_dir if args.results_dir is not None else RESULTS_DIR
    config_overrides = {}
    if args.epochs is not None:
        config_overrides["epochs"] = args.epochs
    if args.scheduler_patience is not None:
        config_overrides["scheduler_patience"] = args.scheduler_patience
    if args.input_channels is not None:
        config_overrides["input_channels"] = args.input_channels
    if args.augmentation is not None:
        config_overrides["augmentation"] = args.augmentation
    if args.flare_weight_mode is not None:
        config_overrides["flare_weight_mode"] = args.flare_weight_mode
    if config_overrides.get("epochs", 1) < 1 or config_overrides.get("scheduler_patience", 0) < 0:
        raise ValueError("epochs must be positive and scheduler patience nonnegative")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = results_dir / f"mobilenet_joint_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    run = wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=args.run_name,
        tags=WANDB_TAGS,
        config={**CONFIG, **config_overrides},
        dir=str(run_dir),
        job_type="joint-training-sweep-trial",
    )
    config = dict(run.config)
    validate_config(config)
    set_seed(int(config["random_seed"]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # The pooled CSV intentionally repeats the three holdouts; check each
    # partition independently against training and the final test instead.
    frames = validate_csv_splits(train_csv, holdout_csvs, test_csv)
    norm = (
        {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
        if config["normalization"] == "imagenet" else
        {"mean": config["grayscale_mean"], "std": config["grayscale_std"]}
    )
    train_loader = build_loader(
        train_csv, IMAGE_DIR, config["batch_size"], config["num_workers"],
        shuffle=True, augmentation=config["augmentation"],
        input_channels=config["input_channels"], **norm,
    )
    train_eval_loader = build_loader(
        train_csv, IMAGE_DIR, config["batch_size"], config["num_workers"],
        input_channels=config["input_channels"], **norm,
    )
    holdout_loader = build_loader(
        validation_csv, IMAGE_DIR, config["batch_size"], config["num_workers"],
        input_channels=config["input_channels"], **norm,
    )

    counts = class_counts(train_loader)
    nf_count, fl_count = int(counts[0]), int(counts[1])
    original_counts = class_counts(train_eval_loader)
    original_nf, original_fl = int(original_counts[0]), int(original_counts[1])
    if fl_count == 0:
        raise ValueError("Joint training data has no flare examples")
    if config["flare_weight_mode"] == "sqrt_inverse":
        if config["augmentation"] != "none":
            raise ValueError("The weighted comparison arm must have no augmentation")
        config["fl_class_weight"] = (nf_count / fl_count) ** 0.5
        config["loss"] = "sqrt_inverse_weighted_cross_entropy"
    config.update({
        "original_joint_nf_samples": original_nf,
        "original_joint_fl_samples": original_fl,
        "joint_nf_samples": nf_count,
        "joint_fl_samples": fl_count,
        "joint_samples": nf_count + fl_count,
        "exact_inverse_fl_weight": nf_count / fl_count,
        "sqrt_inverse_fl_weight": (nf_count / fl_count) ** 0.5,
        "run_name": run.name,
        "validation_role": validation_role,
        "train_csv": str(train_csv),
        "validation_csv": str(validation_csv),
        "test_csv": str(test_csv),
        "test_used": True,
    })
    run.config.update({
        key: config[key]
        for key in (
            "classifier_learning_rate", "joint_nf_samples", "joint_fl_samples",
            "original_joint_nf_samples", "original_joint_fl_samples",
            "joint_samples", "exact_inverse_fl_weight", "sqrt_inverse_fl_weight",
            "fl_class_weight", "loss", "flare_weight_mode",
            "validation_role", "test_used", "train_csv", "validation_csv", "test_csv",
        )
    }, allow_val_change=True)
    with (run_dir / "resolved_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
        file.write("\n")

    test_loader = build_loader(test_csv, IMAGE_DIR, config["batch_size"], config["num_workers"],
                               input_channels=config["input_channels"], **norm)
    model = build_model(
        pretrained=config["pretrained"],
        input_channels=config["input_channels"],
        hidden_dim=config["classifier_hidden_dim"],
        dropout=config["dropout"],
        bn_momentum=config["bn_momentum"],
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(
        [config["nf_class_weight"], config["fl_class_weight"]],
        dtype=torch.float32, device=device,
    ))
    optimizer, classifier_lr = build_optimizer(model, config)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=config["scheduler_factor"],
        patience=config["scheduler_patience"], threshold=1e-3,
        threshold_mode="abs",
        min_lr=[config["min_backbone_learning_rate"]] * 2
        + [config["min_classifier_learning_rate"]] * 2,
    )

    run.define_metric("epoch")
    for group in (
        "train_online", "train_eval", "holdout_pooled", "diagnostics", "selection",
        "learning_rate", "timing",
    ):
        run.define_metric(f"{group}/*", step_metric="epoch")

    best_path = run_dir / "joint_best_pooled_holdout.pt"
    last_path = run_dir / "joint_last.pt"
    rows, best_css, best_epoch = [], float("-inf"), 0

    print(f"Device: {device}")
    print(f"Results: {run_dir}")
    print(f"Joint originals: NF={original_nf:,} | FL={original_fl:,} | total={original_nf + original_fl:,}")
    print(f"Effective per epoch: NF={nf_count:,} | FL={fl_count:,} | total={nf_count + fl_count:,}")
    print(f"Validation ({validation_role}): {len(frames[next(iter(holdout_csvs))]):,}")
    print(f"Loss weights: NF={config['nf_class_weight']:.4f} | FL={config['fl_class_weight']:.6f}")
    print(f"Input channels={config['input_channels']} | Augmentation={config['augmentation']} (flare training images only) | Normalization={config['normalization']} | pretrained BN stats preserved={config['preserve_pretrained_bn_stats']}")
    print(f"ReduceLROnPlateau: patience={config['scheduler_patience']} | factor={config['scheduler_factor']} | backbone LR={config['backbone_learning_rate']:.2e} | classifier LR={classifier_lr:.2e}")
    print(f"Checkpoint selection: maximum CSS on {validation_csv}")
    print("Test is evaluated only after checkpoint selection.")

    for epoch in range(1, config["epochs"] + 1):
        started = time.perf_counter()
        train_online = run_epoch(model, train_loader, criterion, device, optimizer)
        train_eval = run_epoch(model, train_eval_loader, criterion, device)
        pooled = run_epoch(model, holdout_loader, criterion, device)
        scheduler.step(pooled["css"])
        improved = pooled["css"] > best_css
        if improved:
            best_css, best_epoch = pooled["css"], epoch
            torch.save(checkpoint(model, epoch, train_eval, pooled, config), best_path)
        if epoch == config["epochs"]:
            torch.save(checkpoint(model, epoch, train_eval, pooled, config), last_path)

        elapsed = time.perf_counter() - started
        logged = {
            "epoch": epoch,
            "learning_rate/backbone": optimizer.param_groups[0]["lr"],
            "learning_rate/classifier": optimizer.param_groups[2]["lr"],
            "selection/best_pooled_css": best_css,
            "selection/best_epoch": best_epoch,
            "selection/is_new_best": int(improved),
            **{f"holdout_pooled/{k}": v for k, v in pooled.items()},
            "timing/epoch_seconds": elapsed,
            "diagnostics/train_holdout_css_gap": train_eval["css"] - pooled["css"],
            **{f"train_online/{k}": v for k, v in train_online.items()},
            **{f"train_eval/{k}": v for k, v in train_eval.items()},
        }
        run.log(logged)
        row = {key.replace("/", "_"): value for key, value in logged.items()}
        row.update({f"holdout_{key}": value for key, value in pooled.items()})
        rows.append(row)
        write_csv(run_dir / "epoch_metrics.csv", rows)

        print(f"Epoch {epoch:03d}/{config['epochs']}")
        print(
            f"  Train | loss={train_eval['loss']:.4f} | CSS={train_eval['css']:.4f} | "
            f"TSS={train_eval['tss']:.4f} | HSS={train_eval['hss']:.4f} | "
            f"recall={train_eval['recall']:.4f} | FPR={train_eval['false_positive_rate']:.4f} | "
            f"AUC={train_eval['roc_auc']:.4f} | AP={train_eval['average_precision']:.4f}"
        )
        print(
            f"  Validation | CSS={pooled['css']:.4f} | TSS={pooled['tss']:.4f} | "
            f"HSS={pooled['hss']:.4f} | recall={pooled['recall']:.4f} | "
            f"FPR={pooled['false_positive_rate']:.4f} | AUC={pooled['roc_auc']:.4f} | "
            f"AP={pooled['average_precision']:.4f} | "
            f"best CSS={best_css:.4f} at epoch {best_epoch} | time={elapsed:.1f}s"
        )

    log_curves(run, rows)
    evaluation_loaders = {"holdout": holdout_loader, "test": test_loader}
    selected_metrics = load_checkpoint_metrics(
        model, best_path, evaluation_loaders, criterion, device
    )
    saved = torch.load(best_path, map_location="cpu", weights_only=False)
    final = {
        "selected_epoch": saved["epoch"],
        "selected_pooled_holdout_css": selected_metrics["holdout"]["css"],
        **{
            f"selected_{name}/{k}": v
            for name, metrics in selected_metrics.items() for k, v in metrics.items()
        },
    }
    run.log(final)
    run.summary.update(final)
    write_csv(
        run_dir / "final_metrics.csv",
        [{"metric": key, "value": value} for key, value in final.items()],
    )
    artifact = wandb.Artifact(f"{run.name}-joint-checkpoints", type="model")
    artifact.add_file(str(best_path))
    artifact.add_file(str(last_path))
    run.log_artifact(artifact)
    run.finish()

    validation = selected_metrics["holdout"]
    print(f"Selected epoch: {saved['epoch']} | validation CSS={validation['css']:.4f} | test CSS={selected_metrics['test']['css']:.4f}")
    print(
        f"Validation | loss={validation['loss']:.4f} | CSS={validation['css']:.4f} | "
        f"TSS={validation['tss']:.4f} | HSS={validation['hss']:.4f} | "
        f"recall={validation['recall']:.4f} | FPR={validation['false_positive_rate']:.4f} | "
        f"AUC={validation['roc_auc']:.4f} | AP={validation['average_precision']:.4f}"
    )
    test = selected_metrics["test"]
    print(
        f"Final test | loss={test['loss']:.4f} | CSS={test['css']:.4f} | "
        f"TSS={test['tss']:.4f} | HSS={test['hss']:.4f} | "
        f"recall={test['recall']:.4f} | FPR={test['false_positive_rate']:.4f} | "
        f"precision={test['precision']:.4f} | AUC={test['roc_auc']:.4f} | "
        f"AP={test['average_precision']:.4f}"
    )
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
