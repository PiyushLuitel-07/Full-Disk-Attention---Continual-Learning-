"""Train the supplied 256-pixel attention CNN on the selected joint splits.

The architecture, Kaiming initialization, SGD, and unweighted CE follow the
supplied implementation. Its fold-specific 5x/6x flare expansion cannot be
used unchanged with this joint split, so the optional balanced sampler makes
one flare entry per nonflare entry with original and augmented copies.
Checkpoint selection follows this project's pooled V1+V2+V3 CSS protocol.
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model import AttnNet

ROOT = Path(__file__).resolve().parents[2]
JOINT = ROOT / "data_labeling/data_labels/joint_dec14"
IMAGES = ROOT / "downloaded_data/hmi_jpgs"
RESULTS = ROOT / "results_phase2/attention_joint_dec14"
sys.path.insert(0, str(ROOT / "modeling_phase2/experiment_04_joint_baseline"))
from evaluation import classification_metrics  # noqa: E402
from dataloader import validate_csv_splits  # noqa: E402


class Magnetograms(Dataset):
    def __init__(self, csv_path, balanced=False):
        rows = pd.read_csv(csv_path)
        self.paths = [IMAGES / value for value in rows["label"]]
        self.targets = rows["goes_class"].astype(int).tolist()
        self.entries = [(index, "original") for index in range(len(rows))]
        self.resize = transforms.Resize((256, 256))
        self.to_tensor = transforms.ToTensor()
        if balanced:
            flare = [i for i, target in enumerate(self.targets) if target == 1]
            nonflare_count = len(self.targets) - len(flare)
            if not flare or len(flare) > nonflare_count:
                raise ValueError("Balanced flare expansion requires 0 < FL <= NF")
            extras = nonflare_count - len(flare)
            variants = ("hflip", "vflip", "rotation", "hflip", "original")
            for extra in range(extras):
                self.entries.append((flare[extra % len(flare)],
                                     variants[(extra + extra // len(flare)) % len(variants)]))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        source_index, variant = self.entries[index]
        with Image.open(self.paths[source_index]) as opened:
            image = self.resize(opened.convert("L"))
        if variant == "hflip":
            image = transforms.functional.hflip(image)
        elif variant == "vflip":
            image = transforms.functional.vflip(image)
        elif variant == "rotation":
            image = transforms.functional.rotate(image, random.uniform(-5.0, 5.0), fill=0)
        return self.to_tensor(image), self.targets[source_index]


def evaluate(model, loader, criterion, device):
    model.eval()
    targets, predictions, scores = [], [], []
    loss_total = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)[0]
            loss_total += criterion(logits, labels).item() * len(labels)
            scores.extend(logits.softmax(1)[:, 1].cpu().tolist())
            predictions.extend(logits.argmax(1).cpu().tolist())
            targets.extend(labels.cpu().tolist())
    result = classification_metrics(predictions, targets, scores)
    result["loss"] = loss_total / len(targets)
    return result


def save_metrics(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--no-balance", action="store_true")
    parser.add_argument("--run-name", default="attention_joint_dec14")
    parser.add_argument("--data-dir", type=Path, default=JOINT)
    parser.add_argument("--train-file", default="joint_train.csv")
    parser.add_argument("--validation-file", default="pooled_v1_v2_v3.csv")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("epochs, batch size, and LR must be positive; workers and weight decay nonnegative")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_csv = args.data_dir / args.train_file
    validation_csv = args.data_dir / args.validation_file
    test_csv = args.data_dir / "test.csv"
    validate_csv_splits(
        train_csv,
        {"holdout": validation_csv},
        test_csv,
    )
    train_data = Magnetograms(train_csv, balanced=not args.no_balance)
    holdout_data = Magnetograms(validation_csv)
    test_data = Magnetograms(test_csv)
    loader_options = {"batch_size": args.batch_size, "num_workers": args.workers,
                      "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    holdout_loader = DataLoader(holdout_data, shuffle=False, **loader_options)
    test_loader = DataLoader(test_data, shuffle=False, **loader_options)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    output = args.results_dir / datetime.now().strftime("attention_joint_%Y%m%d_%H%M%S_%f")
    output.mkdir()
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()} | {"architecture": "AttnNet", "image_size": 256,
                           "input_channels": 1, "normalization": "ToTensor only",
                           "train_entries": len(train_data), "holdout_entries": len(holdout_data),
                           "test_entries": len(test_data), "selection": "validation_css",
                           "train_csv": str(train_csv), "validation_csv": str(validation_csv),
                           "test_csv": str(test_csv)}
    (output / "config.json").write_text(json.dumps(config, indent=2))

    model = AttnNet(num_classes=2, attention=True, normalize_attn=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_css = float("-inf")
    best_epoch = 0
    history = []
    print(f"Device={device} | run={output} | train entries={len(train_data):,} | pooled holdout={len(holdout_data):,}", flush=True)
    for epoch in range(1, args.epochs + 1):
        if epoch > 1 and (epoch - 1) % 3 == 0:
            for group in optimizer.param_groups:
                group["lr"] /= 2
        model.train()
        online_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)[0]
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            online_loss += loss.item() * len(labels)
        holdout = evaluate(model, holdout_loader, criterion, device)
        if holdout["css"] > best_css:
            best_css, best_epoch = holdout["css"], epoch
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "config": config, "holdout_metrics": holdout},
                       output / "attention_best_pooled.pt")
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_online_loss": online_loss / len(train_data),
               **{f"holdout_{key}": value for key, value in holdout.items()}}
        history.append(row)
        save_metrics(output / "epoch_metrics.csv", history)
        print(f"epoch={epoch}/{args.epochs} train_loss={row['train_online_loss']:.4f} "
              f"pooled_CSS={holdout['css']:.4f} AUC={holdout['roc_auc']:.4f} "
              f"best={best_css:.4f}@{best_epoch}", flush=True)

    saved = torch.load(output / "attention_best_pooled.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    final = {"selected_epoch": best_epoch, "pooled": evaluate(model, holdout_loader, criterion, device),
             "test": evaluate(model, test_loader, criterion, device)}
    (output / "final_metrics.json").write_text(json.dumps(final, indent=2))
    print(f"SELECTED epoch={best_epoch} pooled_CSS={final['pooled']['css']:.4f} "
          f"test_CSS={final['test']['css']:.4f} test_AUC={final['test']['roc_auc']:.4f}", flush=True)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
