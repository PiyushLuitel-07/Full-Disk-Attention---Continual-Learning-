"""DataLoader helpers for Phase 2 Experiment 2: Stage 2 EWC + optional replay.

Augmentation strategies:
  - Stage2 TRAINING data only:
      fl_expand_sep → original, hflip, vflip, rot+5°
      fl_expand_hflip_rot5 → original, hflip, rot+5°
      NF images → 1 entry: original only
  - Replay buffer: always original images, NO augmentation.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

_STAGE1_DL_PATH = Path(__file__).resolve().parents[1] / "experiment_01_stage1_full_ft" / "dataloader.py"
_spec = importlib.util.spec_from_file_location("stage1_dataloader", _STAGE1_DL_PATH)
_stage1_dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stage1_dl)

IMAGENET_MEAN = _stage1_dl.IMAGENET_MEAN
IMAGENET_STD = _stage1_dl.IMAGENET_STD
MagnetogramDataset = _stage1_dl.MagnetogramDataset
build_evaluation_loader = _stage1_dl.build_evaluation_loader
build_loaders = _stage1_dl.build_loaders


# ---------------------------------------------------------------------------
# FL-expanded dataset: separate deterministic augmented copies per FL image.
# ---------------------------------------------------------------------------

def _apply_transform(image, transform_id):
    """Apply one deterministic transform by ID. 0=none, 1=hflip, 2=vflip, 3=rot+5."""
    if transform_id == 1:
        return TF.hflip(image)
    if transform_id == 2:
        return TF.vflip(image)
    if transform_id == 3:
        return TF.rotate(image, angle=5)
    return image  # 0: original, no-op


class FLExpandedDataset(Dataset):
    """Stage2 FL-only deterministic augmentation expansion.

    The legacy recipe produces 4 entries per FL image:
        entry 0  — original
        entry 1  — horizontal flip
        entry 2  — vertical flip
        entry 3  — rotation +5°

    Each NF image produces 1 entry (original only).

    The no-vflip recipe produces original, hflip, and rotation +5° only.
    """

    def __init__(self, csv_file, image_directory, mean=IMAGENET_MEAN, std=IMAGENET_STD, include_vflip=True):
        rows = pd.read_csv(csv_file)
        all_paths = [Path(image_directory) / v for v in rows["label"]]
        all_targets = rows["goes_class"].astype(int).tolist()

        # Build flat entry list: (path, target, transform_id)
        self.entries = []
        for path, target in zip(all_paths, all_targets):
            self.entries.append((path, target, 0))      # original always present
            if target == 1:                              # FL-only augmented copies
                self.entries.append((path, target, 1))  # hflip
                if include_vflip:
                    self.entries.append((path, target, 2))  # vflip
                self.entries.append((path, target, 3))  # rot+5°

        self.mean = tuple(mean)
        self.std = tuple(std)

        # Count for logging
        self.n_fl_original = sum(1 for t in all_targets if t == 1)
        self.n_nf = sum(1 for t in all_targets if t == 0)
        self.fl_copies_per_original = 4 if include_vflip else 3

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, target, transform_id = self.entries[index]
        with Image.open(path) as img:
            image = img.convert("L")
            image = _apply_transform(image, transform_id)
            tensor = TF.to_tensor(image).repeat(3, 1, 1)
        tensor = TF.normalize(tensor, self.mean, self.std)
        return tensor, torch.tensor(target, dtype=torch.long)


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------

def build_stage2_loaders(train_csv, holdout_csv, image_dir, cfg, mean, std):
    """Build Stage 2 train/holdout loaders and an optional Stage 1 replay loader.

    When cfg["augmentation"] is an FL expansion mode:
      - Training uses deterministic FL expansion and NF originals only.
      - Replay loader always uses MagnetogramDataset with augmentation="none".
    Otherwise falls back to build_loaders (original behaviour).
    """
    use_replay = cfg.get("replay_csv") is not None and int(cfg.get("replay_batch_size", 0)) > 0
    s2_batch_size = (
        max(1, int(cfg["batch_size"]) - int(cfg["replay_batch_size"]))
        if use_replay else int(cfg["batch_size"])
    )
    num_workers = int(cfg["num_workers"])

    # --- Stage2 training loader ---
    if cfg["augmentation"] in {"fl_expand_sep", "fl_expand_hflip_rot5"}:
        train_ds = FLExpandedDataset(
            train_csv, image_dir, mean=mean, std=std,
            include_vflip=cfg["augmentation"] == "fl_expand_sep",
        )
        holdout_ds = MagnetogramDataset(
            Path(holdout_csv), image_dir, mean=mean, std=std, augmentation="none"
        )
        train_kw = {
            "dataset": train_ds,
            "batch_size": s2_batch_size,
            "shuffle": True,
            "num_workers": num_workers,
            "pin_memory": True,
        }
        if num_workers > 0:
            train_kw.update(persistent_workers=True, prefetch_factor=2)
        holdout_kw = {
            "dataset": holdout_ds,
            "batch_size": int(cfg["batch_size"]),
            "shuffle": False,
            "num_workers": num_workers,
            "pin_memory": True,
        }
        if num_workers > 0:
            holdout_kw.update(persistent_workers=True, prefetch_factor=2)
        loaders = {
            "train": DataLoader(**train_kw),
            "holdout": DataLoader(**holdout_kw),
            "natural_train": None,
            "balanced_sampler": None,
            "targets": [e[1] for e in train_ds.entries],
            "_fl_expanded_dataset": train_ds,  # expose for logging
        }
    else:
        loaders = build_loaders(
            train_csv,
            holdout_csv,
            image_dir,
            batch_size=s2_batch_size,
            num_workers=num_workers,
            seed=int(cfg["random_seed"]),
            mean=mean,
            std=std,
            augmentation=cfg["augmentation"],
            sampling=cfg["sampling"],
        )

    # --- Replay loader (always NO augmentation) ---
    replay_loader = None
    if use_replay:
        replay_ds = MagnetogramDataset(
            Path(cfg["replay_csv"]),
            image_dir,
            mean=mean,
            std=std,
            augmentation="none",   # ← always no-aug for replay
        )
        replay_kw = {
            "dataset": replay_ds,
            "batch_size": int(cfg["replay_batch_size"]),
            "shuffle": True,
            "num_workers": num_workers,
            "pin_memory": True,
        }
        if num_workers > 0:
            replay_kw.update(persistent_workers=True, prefetch_factor=2)
        replay_loader = DataLoader(**replay_kw)

    loaders["replay"] = replay_loader
    loaders["stage2_batch_size"] = s2_batch_size
    return loaders
