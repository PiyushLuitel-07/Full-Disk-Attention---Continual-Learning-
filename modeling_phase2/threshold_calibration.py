"""Calibrate a fixed decision threshold on validation data, then audit once on test.

Examples
--------
# Stage 1: choose threshold on V1, then apply it once to the final test set.
python modeling_phase2/threshold_calibration.py --stage 1 --checkpoint PATH/stage1_best_holdout.pt

# Stage 2: choose threshold on pooled V1+V2, then apply it once to test.
python modeling_phase2/threshold_calibration.py --stage 2 --checkpoint PATH/stage2_best_combined.pt
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S1 = HERE / "experiment_01_stage1_full_ft"
sys.path[:0] = [str(S1)]

from dataloader import IMAGENET_MEAN, IMAGENET_STD, build_evaluation_loader  # noqa: E402
from model import build_model  # noqa: E402

LABELS = ROOT / "data_labeling" / "data_labels" / "continual_stages_dec7_revised"
IMAGES = ROOT / "downloaded_data" / "hmi_jpgs"


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--min-threshold", type=float, default=0.05)
    p.add_argument("--max-threshold", type=float, default=0.95)
    p.add_argument("--step", type=float, default=0.05)
    return p.parse_args()


def metrics(probs, targets, threshold):
    pred, pos = probs >= threshold, targets == 1
    neg = ~pos
    tp, tn = int((pred & pos).sum()), int((~pred & neg).sum())
    fp, fn = int((pred & neg).sum()), int((~pred & pos).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    tss = recall - fpr
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = 2 * (tp * tn - fp * fn) / denom if denom else 0.0
    return {"threshold": threshold, "css": math.sqrt(tss * hss) if tss > 0 and hss > 0 else 0.0,
            "tss": tss, "hss": hss, "recall": recall, "false_positive_rate": fpr,
            "precision": precision, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "accuracy": (tp + tn) / len(targets), "predicted_flare_rate": float(pred.mean()),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def probabilities(model, loader, device):
    model.eval(); probs, targets = [], []
    with torch.no_grad():
        for images, labels in loader:
            probs.append(torch.softmax(model(images.to(device, non_blocking=True)), 1)[:, 1].cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(probs), np.concatenate(targets)


def main():
    a = args()
    if not a.checkpoint.is_file():
        raise FileNotFoundError(a.checkpoint)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or ckpt.get("source_stage1_config") or {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False, freeze_backbone=bool(cfg.get("freeze_backbone", False)),
                        trainable_backbone_blocks=int(cfg.get("trainable_backbone_blocks", 2)),
                        hidden_dim=int(cfg.get("classifier_hidden_dim", 1280)),
                        dropout=float(cfg.get("dropout", 0.2)), bn_momentum=cfg.get("bn_momentum", 0.1)).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    mean, std = tuple(cfg.get("mean", IMAGENET_MEAN)), tuple(cfg.get("std", IMAGENET_STD))
    loader = lambda name: build_evaluation_loader(LABELS / name, IMAGES, a.batch_size, a.num_workers, mean, std)
    v1, test = loader("Stage1_holdout.csv"), loader("test_2025_2026_8m.csv")
    if a.stage == 1:
        calibration_loader, calibration_name = v1, "V1"
    else:
        v2 = loader("Stage2_holdout.csv")
        calibration_loader = DataLoader(ConcatDataset([v1.dataset, v2.dataset]), batch_size=a.batch_size,
                                        num_workers=a.num_workers, pin_memory=True)
        calibration_name = "pooled V1+V2"
    val_probs, val_targets = probabilities(model, calibration_loader, device)
    thresholds = np.round(np.arange(a.min_threshold, a.max_threshold + a.step / 2, a.step), 10)
    rows = [metrics(val_probs, val_targets, float(t)) for t in thresholds]
    best = max(rows, key=lambda x: x["css"])
    out = a.checkpoint.parent / ("v1_css_threshold_sweep_to_test.csv" if a.stage == 1 else "v1v2_css_threshold_sweep_to_test.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split"] + list(rows[0])); w.writeheader()
        for row in rows: w.writerow({"split": calibration_name, **row})
        test_probs, test_targets = probabilities(model, test, device)
        test_row = metrics(test_probs, test_targets, best["threshold"])
        w.writerow({"split": "TEST_AT_VALIDATION_SELECTED_THRESHOLD", **test_row})
    print(f"\n{calibration_name} CSS threshold sweep | checkpoint={a.checkpoint.name}")
    print(" threshold    CSS     TSS     HSS  recall     FPR  precision")
    for row in rows:
        print(f" {row['threshold']:9.2f} {row['css']:6.4f} {row['tss']:7.4f} {row['hss']:7.4f} {row['recall']:7.4f} {row['false_positive_rate']:7.4f} {row['precision']:9.4f}")
    print(f"\nSelected by {calibration_name} CSS: threshold={best['threshold']:.2f} | CSS={best['css']:.4f} | HSS={best['hss']:.4f} | TSS={best['tss']:.4f}")
    print(f"Test at that fixed threshold: CSS={test_row['css']:.4f} | HSS={test_row['hss']:.4f} | TSS={test_row['tss']:.4f} | Recall={test_row['recall']:.4f} | FPR={test_row['false_positive_rate']:.4f}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
