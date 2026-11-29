"""Diagnose V2 separability (ROC-AUC, threshold sweep, GOES-bucket probabilities) and JPEG pixel consistency."""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE1_DIR = ROOT / "modeling_phase2" / "experiment_01_stage1_full_ft"
sys.path[:0] = [str(HERE), str(STAGE1_DIR)]

from dataloader import IMAGENET_MEAN, IMAGENET_STD, build_evaluation_loader  # noqa: E402
from model import build_model  # noqa: E402
from stage2_config import (  # noqa: E402
    DEFAULT_ANCHOR,
    IMAGE_DIR,
    LABELS_DIR,
    RESULTS_DIR,
    STAGE1_HOLDOUT_CSV,
    STAGE2_HOLDOUT_CSV,
    STAGE2_TRAIN_CSV,
    TEST_CSV,
)


LOC_CSV = ROOT / "data_labeling" / "data_labels" / "GOES_2010_2018_NOAA_2019_2026" / "labels_goes_2010_2018_noaa_2019_2026_complete_with_loc.csv"
STAGE3_HOLDOUT_CSV = LABELS_DIR / "Stage3_holdout.csv"
STAGE1_MATURE_CKPT = ROOT / "results_phase2" / "stage1_full_ft" / "mobilenet_stage1_full_ft_20261127_141626_drop02_wd01_ep35" / "stage1_selected_mature.pt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpts", nargs="*", type=Path, default=None, help="Checkpoints to evaluate (default: auto-discover).")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pixel-samples", type=int, default=300, help="Evenly spaced images per period for JPEG pixel audit.")
    parser.add_argument("--skip-pixels", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    return parser.parse_args()


def compute_roc_auc(scores, targets):
    """Exact tie-aware ROC-AUC via average ranks."""
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    n_pos = int((targets == 1).sum())
    n_neg = int((targets == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = ranks[targets[order] == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(scores, targets):
    """Exact average precision over descending probability order."""
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    n_pos = int((targets == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_t = targets[order]
    tp = np.cumsum(sorted_t)
    ranks = np.arange(1, len(sorted_t) + 1)
    precisions = tp / ranks
    return float(precisions[sorted_t == 1].sum() / n_pos)


def metrics_at_threshold(probs, targets, threshold):
    """Compute CSS, TSS, HSS, Precision, Recall, FPR at one probability threshold."""
    preds = probs >= threshold
    pos = targets == 1
    neg = ~pos
    tp = int((preds & pos).sum())
    tn = int((~preds & neg).sum())
    fp = int((preds & neg).sum())
    fn = int((~preds & pos).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    tss = recall - fpr
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = 2.0 * (tp * tn - fn * fp) / denom if denom else 0.0
    css = math.sqrt(tss * hss) if (tss > 0.0 and hss > 0.0) else 0.0
    return {
        "threshold": float(threshold),
        "css": float(css),
        "tss": float(tss),
        "hss": float(hss),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "pred_fl_rate": float(preds.mean()),
    }


def sweep_thresholds(probs, targets, num_steps=181):
    """Sweep probability thresholds in [0.05, 0.95] to separate ranking from calibration."""
    best = None
    for thr in np.linspace(0.05, 0.95, num_steps):
        m = metrics_at_threshold(probs, targets, float(thr))
        if best is None or m["css"] > best["css"]:
            best = m
    return best


def load_goes_buckets(csv_path):
    """Map V2 rows to fine GOES intensity buckets if the location/class file is present."""
    if not LOC_CSV.is_file():
        return None
    goes_map = {}
    with LOC_CSV.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            goes_map[row["label"]] = row["goes_class"].strip().upper()
    buckets = []
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            gc = goes_map.get(row["label"], "")
            if gc in ("NF", "") or gc.startswith(("A", "B")):
                buckets.append("NF/A/B")
            elif gc.startswith("C"):
                buckets.append("C5.0-C9.9" if float(gc[1:]) >= 5.0 else "C1.0-C4.9")
            elif gc.startswith("M"):
                mag = float(gc[1:])
                if mag < 1.0:
                    buckets.append("NF/A/B")
                elif mag < 2.0:
                    buckets.append("M1.0-M1.9")
                else:
                    buckets.append("M2.0-M9.9")
            elif gc.startswith("X"):
                buckets.append("X")
            else:
                buckets.append("Other")
    return np.array(buckets)


def predict_probs(model, loader, device):
    """Run eval-mode inference and return (P(FL), targets)."""
    model.eval()
    probs, targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            p_fl = torch.softmax(logits, dim=1)[:, 1]
            probs.append(p_fl.cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def load_checkpoint_model(ckpt_path, device):
    """Load Stage 1, anchor, or Stage 2 checkpoint safely."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or ckpt.get("source_stage1_config") or {}
    model = build_model(
        pretrained=False,
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        trainable_backbone_blocks=int(cfg.get("trainable_backbone_blocks", 2)),
        hidden_dim=int(cfg.get("classifier_hidden_dim", 1280)),
        dropout=float(cfg.get("dropout", 0.2)),
        bn_momentum=cfg.get("bn_momentum", 0.1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    epoch = ckpt.get("epoch")
    if epoch is None:
        epoch = ckpt.get("fisher_metadata", {}).get("source_selected_epoch", "?")
    mean = tuple(cfg.get("mean", IMAGENET_MEAN))
    std = tuple(cfg.get("std", IMAGENET_STD))
    return model, mean, std, epoch


def discover_checkpoints(explicit_ckpts):
    """Collect default Stage 1 anchor, mature checkpoint, and Stage 2 checkpoints."""
    if explicit_ckpts:
        return [(p.name, p) for p in explicit_ckpts]
    candidates = [("stage1_anchor_ep6", DEFAULT_ANCHOR)]
    if STAGE1_MATURE_CKPT.is_file():
        candidates.append(("stage1_mature", STAGE1_MATURE_CKPT))
    if RESULTS_DIR.is_dir():
        for run_dir in sorted(RESULTS_DIR.glob("mobilenet_stage2_ewc_*")):
            best_v2 = run_dir / "stage2_best_v2.pt"
            last_pt = run_dir / "stage2_last.pt"
            tag = run_dir.name.replace("mobilenet_stage2_ewc_", "")
            if best_v2.is_file():
                candidates.append((f"{tag}/best_v2", best_v2))
            if last_pt.is_file():
                candidates.append((f"{tag}/last", last_pt))
    return [(label, path) for label, path in candidates if path.is_file()]


def report_split(split_name, probs, targets):
    """Print AUC, probability spread, @0.50 metrics, and oracle best-threshold metrics."""
    roc_auc = compute_roc_auc(probs, targets)
    pr_auc = compute_pr_auc(probs, targets)
    m50 = metrics_at_threshold(probs, targets, 0.50)
    mbest = sweep_thresholds(probs, targets)
    p_nf = probs[targets == 0]
    p_fl = probs[targets == 1]
    print(
        f"  {split_name:<4s} | ROC-AUC={roc_auc:.4f} PR-AUC={pr_auc:.4f} | "
        f"P(FL|NF)={p_nf.mean():.3f} P(FL|FL)={p_fl.mean():.3f} "
        f"[q10={np.quantile(probs, 0.1):.3f}, med={np.median(probs):.3f}, q90={np.quantile(probs, 0.9):.3f}]"
    )
    print(
        f"       | @0.50  : CSS={m50['css']:.4f} TSS={m50['tss']:.4f} HSS={m50['hss']:.4f} "
        f"Prec={m50['precision']:.4f} Rec={m50['recall']:.4f} FPR={m50['fpr']:.4f}"
    )
    print(
        f"       | Best@{mbest['threshold']:.3f}: CSS={mbest['css']:.4f} TSS={mbest['tss']:.4f} HSS={mbest['hss']:.4f} "
        f"Prec={mbest['precision']:.4f} Rec={mbest['recall']:.4f} FPR={mbest['fpr']:.4f}"
    )


def report_v2_buckets(probs, buckets):
    """Break down predicted flare probabilities by GOES magnitude bucket on V2."""
    if buckets is None:
        return
    ordered = ["NF/A/B", "C1.0-C4.9", "C5.0-C9.9", "M1.0-M1.9", "M2.0-M9.9", "X"]
    parts = []
    for name in ordered:
        mask = buckets == name
        if mask.any():
            p_sub = probs[mask]
            parts.append(f"{name}(n={mask.sum()}): meanP={p_sub.mean():.3f}, >=0.5={100*(p_sub>=0.5).mean():.1f}%")
    if parts:
        print("       | V2 Buckets -> " + " | ".join(parts))


def read_labels(csv_path, year_min=None, year_max=None):
    """Read image relative paths from a label CSV filtered optionally by year."""
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        rows = [row["label"] for row in csv.DictReader(file)]
    if year_min is not None:
        rows = [r for r in rows if int(r[:4]) >= year_min]
    if year_max is not None:
        rows = [r for r in rows if int(r[:4]) <= year_max]
    return rows


def run_pixel_audit(samples_per_group):
    """Measure JPEG pixel brightness/contrast distributions across epochs (no model/labels)."""
    print("=" * 95)
    print(f"RAW JPEG PIXEL AUDIT (evenly sampled up to {samples_per_group} images per period)")
    groups = [
        ("V1 (2017)", read_labels(STAGE1_HOLDOUT_CSV)),
        ("Stage2_train (2018-2020)", read_labels(STAGE2_TRAIN_CSV, year_min=2018, year_max=2020)),
        ("Stage2_train (2021-2022)", read_labels(STAGE2_TRAIN_CSV, year_min=2021, year_max=2022)),
        ("Stage2_train (2023 Jan-Mar)", read_labels(STAGE2_TRAIN_CSV, year_min=2023, year_max=2023)),
        ("V2 (2023 Mar-Jun)", read_labels(STAGE2_HOLDOUT_CSV)),
        ("V3 (2025 Jul-Nov)", read_labels(STAGE3_HOLDOUT_CSV) if STAGE3_HOLDOUT_CSV.is_file() else []),
        ("Test (2025-2026 8m)", read_labels(TEST_CSV) if TEST_CSV.is_file() else []),
    ]
    for name, rel_paths in groups:
        if not rel_paths:
            continue
        idx = np.linspace(0, len(rel_paths) - 1, min(samples_per_group, len(rel_paths)), dtype=int)
        chosen = [rel_paths[i] for i in idx]
        means, stds, black_fracs, sat_fracs, shapes, bad = [], [], [], [], set(), 0
        for rel in chosen:
            path = IMAGE_DIR / rel
            try:
                with Image.open(path) as img:
                    arr = np.asarray(img.convert("L"), dtype=np.float32)
                shapes.add(arr.shape)
                means.append(float(arr.mean()))
                stds.append(float(arr.std()))
                black_fracs.append(float((arr <= 5.0).mean()))
                sat_fracs.append(float((arr >= 250.0).mean()))
            except Exception:
                bad += 1
        if not means:
            print(f"  {name:<27s} | ALL FAILED ({bad}/{len(chosen)})")
            continue
        print(
            f"  {name:<27s} | n={len(chosen):3d} (bad={bad}) shapes={sorted(shapes)} | "
            f"mean={np.mean(means):5.1f}±{np.std(means):4.1f} std={np.mean(stds):5.1f} | "
            f"<=5: {100*np.mean(black_fracs):4.1f}% >=250: {100*np.mean(sat_fracs):4.2f}%"
        )


def main():
    args = parse_args()
    if not args.skip_models:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpts = discover_checkpoints(args.ckpts)
        if not ckpts:
            print("No checkpoints found to evaluate.")
        else:
            v2_buckets = load_goes_buckets(STAGE2_HOLDOUT_CSV)
            cached_loaders = {}
            print("=" * 95)
            print(f"CHECKPOINT V1/V2 ROC-AUC & THRESHOLD SWEEP (device={device})")
            for label, path in ckpts:
                model, mean, std, epoch = load_checkpoint_model(path, device)
                key = (mean, std)
                if key not in cached_loaders:
                    cached_loaders[key] = (
                        build_evaluation_loader(STAGE1_HOLDOUT_CSV, IMAGE_DIR, args.batch_size, args.num_workers, mean=mean, std=std),
                        build_evaluation_loader(STAGE2_HOLDOUT_CSV, IMAGE_DIR, args.batch_size, args.num_workers, mean=mean, std=std),
                    )
                v1_loader, v2_loader = cached_loaders[key]
                print(f"[{label}] (epoch={epoch}) -> {path.name}")
                v1_probs, v1_targets = predict_probs(model, v1_loader, device)
                v2_probs, v2_targets = predict_probs(model, v2_loader, device)
                report_split("V1", v1_probs, v1_targets)
                report_split("V2", v2_probs, v2_targets)
                report_v2_buckets(v2_probs, v2_buckets)
    if not args.skip_pixels:
        run_pixel_audit(args.pixel_samples)


if __name__ == "__main__":
    main()
