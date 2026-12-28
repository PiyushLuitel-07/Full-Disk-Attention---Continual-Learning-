"""Evaluate the paper's selected checkpoints on the 2026 test extension.

Run from the repository root on Nova after the extension CSV and images exist:

CUDA_VISIBLE_DEVICES=1 python modeling_phase2/evaluate_selected_aug_nov_2026.py \
    --extension-csv PATH/TO/aug_nov_2026.csv

The original test is re-evaluated first as a checkpoint and preprocessing check.
No checkpoint selection or threshold tuning occurs here.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
S1_CODE = ROOT / "modeling_phase2/experiment_01_stage1_full_ft"
sys.path.insert(0, str(S1_CODE))
from dataloader import IMAGENET_MEAN, IMAGENET_STD, build_evaluation_loader  # noqa: E402
from model import build_model  # noqa: E402


# Run identities were matched against BOTH selected pooled CSS and the original
# test CSS in the saved final_metrics.csv files. Do not replace with last.pt.
CHECKPOINTS = {
    "S1_common": ("results_phase2/stage1_full_ft/mobilenet_stage1_full_ft_20261209_114553/stage1_best_holdout.pt", 2, 0.21791556077849725),
    "S2_sequential": ("results_phase2/stage2_ewc/runs/mobilenet_stage2_ewc_20261213_084909_dec13_stage1_to_new_stage2_sqrt_weight/stage2_best_combined.pt", 1, 0.17217973328939615),
    "S2_EWC": ("results_phase2/stage2_ewc/runs/mobilenet_stage2_ewc_20261213_132058_lam2.5/stage2_best_combined.pt", 1, 0.1561405288387395),
    "S2_replay": ("results_phase2/stage2_ewc/runs/mobilenet_stage2_ewc_20261213_092516_lam0/stage2_best_combined.pt", 1, 0.12800622565449898),
    "S2_EWC_replay": ("results_phase2/stage2_ewc/runs/mobilenet_stage2_ewc_20261214_144640_lam25/stage2_best_combined.pt", 1, 0.13544932954885475),
    "S3_sequential": ("results_phase2/stage3_ewc/runs/mobilenet_stage3_ewc_20261214_195603_dec14_naive_revised_v2/stage3_best_combined.pt", 8, 0.2145765234729154),
    "S3_EWC": ("results_phase2/stage3_ewc/runs/mobilenet_stage3_ewc_20261215_045448_dec14_stage3_ewc_sweep/stage3_best_combined.pt", 2, 0.23177934230835248),
    "S3_replay": ("results_phase2/stage3_ewc/runs/mobilenet_stage3_ewc_20261214_195852_dec14_stage3_replay_sweep/stage3_best_combined.pt", 1, 0.23735707636062883),
    "S3_EWC_replay": ("results_phase2/stage3_ewc/runs/mobilenet_stage3_ewc_20261215_015255_dec14_stage3_combo_sweep/stage3_best_combined.pt", 1, 0.23675259060754503),
}


def score(probabilities, labels):
    predicted = probabilities >= 0.5
    positive = labels == 1
    tp = int((predicted & positive).sum())
    fp = int((predicted & ~positive).sum())
    tn = int((~predicted & ~positive).sum())
    fn = int((~predicted & positive).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    tss = recall - fpr
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = 2 * (tp * tn - fp * fn) / denom if denom else 0.0
    css = math.sqrt(tss * hss) if tss > 0 and hss > 0 else 0.0
    return dict(n=len(labels), nf=int((~positive).sum()), fl=int(positive.sum()),
                tp=tp, tn=tn, fp=fp, fn=fn, tss=tss, hss=hss, css=css,
                recall=recall, false_positive_rate=fpr)


def predict(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            logits = model(images.to(device, non_blocking=True))
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def load_rows(path):
    frame = pd.read_csv(path)
    if not {"label", "goes_class"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain label and goes_class columns")
    if frame["label"].duplicated().any():
        raise ValueError(f"Duplicate image paths in {path}")
    if not frame["goes_class"].isin([0, 1]).all():
        raise ValueError(f"Nonbinary labels in {path}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-csv", required=True, type=Path)
    parser.add_argument("--original-test-csv", type=Path,
                        default=ROOT / "data_labeling/data_labels/joint_dec14/test.csv")
    parser.add_argument("--image-root", type=Path,
                        default=ROOT / "downloaded_data/hmi_jpgs")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results_phase2/aug_nov_2026_selected_checkpoints")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    original = load_rows(args.original_test_csv)
    extension = load_rows(args.extension_csv)
    if set(original.label) & set(extension.label):
        raise ValueError("Original and extension tests overlap")
    if len(original) != 5557 or len(extension) != 2893 or int(extension.goes_class.sum()) != 513:
        raise ValueError("Test counts differ from the reported 5,557 original and 2,893 extension (513 FL)")
    if (extension.label.min() != "2026/08/01/HMI.m2026.08.01_00.00.00.jpg"
            or extension.label.max() != "2026/11/29/HMI.m2026.11.29_23.00.00.jpg"):
        raise ValueError("Extension endpoints differ from the reported August 1 to November 29 interval")
    missing = [str(args.image_root / name) for name in extension.label
               if not (args.image_root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} extension images are missing; first: {missing[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for name, (relative_path, expected_epoch, expected_original_css) in CHECKPOINTS.items():
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Selected checkpoint is missing: {path}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if int(state["epoch"]) != expected_epoch:
            raise ValueError(f"{name}: expected epoch {expected_epoch}, found {state['epoch']}")
        cfg = state.get("config") or state.get("source_stage1_config") or {}
        if cfg.get("normalization", "imagenet") != "imagenet":
            raise ValueError(f"{name}: unexpected normalization: {cfg.get('normalization')}")
        model = build_model(
            pretrained=False,
            freeze_backbone=bool(cfg.get("freeze_backbone", False)),
            trainable_backbone_blocks=int(cfg.get("trainable_backbone_blocks", 2)),
            hidden_dim=int(cfg.get("classifier_hidden_dim", 1280)),
            dropout=float(cfg.get("dropout", 0.2)),
            bn_momentum=cfg.get("bn_momentum", 0.1),
        )
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.to(device)
        mean = tuple(cfg.get("mean", IMAGENET_MEAN))
        std = tuple(cfg.get("std", IMAGENET_STD))
        loader_args = (args.image_root, args.batch_size, args.num_workers, mean, std)
        old_probs, old_labels = predict(model, build_evaluation_loader(args.original_test_csv, *loader_args), device)
        old_result = score(old_probs, old_labels)
        if abs(old_result["css"] - expected_original_css) > 0.001:
            raise ValueError(f"{name}: original test CSS {old_result['css']:.6f} does not reproduce {expected_original_css:.6f}; do not report extension results")
        new_probs, new_labels = predict(model, build_evaluation_loader(args.extension_csv, *loader_args), device)
        for split, probs, labels in (
            ("original_dec2025_jul2026", old_probs, old_labels),
            ("extension_aug_nov2026", new_probs, new_labels),
            ("combined_dec2025_nov2026", np.concatenate([old_probs, new_probs]), np.concatenate([old_labels, new_labels])),
        ):
            result = dict(method=name, split=split, checkpoint=relative_path, epoch=expected_epoch,
                          threshold=0.5, **score(probs, labels))
            results.append(result)
            print(f"{name:16s} {split:26s} n={result['n']:4d} CSS={result['css']:.4f} TSS={result['tss']:.4f} HSS={result['hss']:.4f}", flush=True)
        del model

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "selected_checkpoint_extended_test_metrics.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.output_dir / "selected_checkpoint_extended_test_manifest.json").write_text(
        json.dumps({"extension_csv": str(args.extension_csv), "original_test_csv": str(args.original_test_csv),
                    "image_root": str(args.image_root), "checkpoints": CHECKPOINTS}, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
