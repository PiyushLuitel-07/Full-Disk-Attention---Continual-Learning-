"""Data loading for Phase 2 Experiment 1 (Stage 1 full fine-tuning)."""

import datetime as dt
import random
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _apply_fl_expand_transform(image, transform_id):
    """0=original, 1=horizontal flip, 2=vertical flip, 3=rotation +5 degrees."""
    if transform_id == 1:
        return TF.hflip(image)
    if transform_id == 2:
        return TF.vflip(image)
    if transform_id == 3:
        return TF.rotate(image, angle=5)
    return image


class MagnetogramDataset(Dataset):
    """Load 512x512 magnetograms and their binary targets."""

    def __init__(self, csv_file, image_directory, mean=IMAGENET_MEAN, std=IMAGENET_STD, augmentation="none", temporal_stack=False):
        rows = pd.read_csv(csv_file)
        self.image_directory = Path(image_directory)
        self.rel_paths = rows["label"].tolist()
        self.paths = [self.image_directory / value for value in self.rel_paths]
        self.targets = rows["goes_class"].astype(int).tolist()
        self.mean = tuple(mean)
        self.std = tuple(std)
        self.temporal_stack = bool(temporal_stack)
        if isinstance(augmentation, bool):
            augmentation = "both_flip_rot5" if augmentation else "none"
        self.augmentation = augmentation
        self.augment = (
            transforms.RandomChoice([
                transforms.Lambda(lambda img: img),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.RandomRotation(degrees=5),
            ])
            if augmentation != "none"
            else None
        )

    def __len__(self):
        return len(self.paths)

    def _temporal_paths(self, rel_path, current_path):
        """Return (t-12h, t-6h, t) paths, falling back to current_path if missing."""
        ts_str = rel_path.split("HMI.m")[1].split(".jpg")[0]
        t_cur = dt.datetime.strptime(ts_str, "%Y.%m.%d_%H.%M.%S")
        out = []
        for h in (12, 6):
            t_prev = t_cur - dt.timedelta(hours=h)
            rel_prev = f"{t_prev:%Y/%m/%d}/HMI.m{t_prev:%Y.%m.%d_%H.%M.%S}.jpg"
            p_prev = self.image_directory / rel_prev
            out.append(p_prev if p_prev.is_file() else current_path)
        out.append(current_path)
        return out

    def __getitem__(self, index):
        if self.temporal_stack:
            chans = []
            for p in self._temporal_paths(self.rel_paths[index], self.paths[index]):
                with Image.open(p) as opened_image:
                    chans.append(TF.to_tensor(opened_image.convert("L")))
            tensor = torch.cat(chans, dim=0)
        else:
            with Image.open(self.paths[index]) as opened_image:
                image = opened_image.convert("L")
                if self.augment is not None and (
                    self.augmentation != "fl_flip_rot5" or self.targets[index] == 1
                ):
                    image = self.augment(image)
                tensor = TF.to_tensor(image).repeat(3, 1, 1)

        tensor = TF.normalize(tensor, self.mean, self.std)
        target = torch.tensor(self.targets[index], dtype=torch.long)
        return tensor, target


class FLExpandedDataset(Dataset):
    """FL-only deterministic expansion with optional vertical flip.

    Each non-flare contributes one original image. Each flare contributes
    original + hflip + rotation +5°, with vflip added only for the legacy
    ``fl_expand_sep`` recipe.
    """

    def __init__(self, csv_file, image_directory, mean=IMAGENET_MEAN, std=IMAGENET_STD, include_vflip=False):
        rows = pd.read_csv(csv_file)
        paths = [Path(image_directory) / value for value in rows["label"]]
        targets = rows["goes_class"].astype(int).tolist()
        fl_transforms = (0, 1, 2, 3) if include_vflip else (0, 1, 3)
        self.entries = [(path, target, transform_id) for path, target in zip(paths, targets)
                        for transform_id in (fl_transforms if target == 1 else (0,))]
        self.mean, self.std = tuple(mean), tuple(std)
        self.original_targets = targets

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, target, transform_id = self.entries[index]
        with Image.open(path) as opened_image:
            image = _apply_fl_expand_transform(opened_image.convert("L"), transform_id)
            tensor = TF.to_tensor(image).repeat(3, 1, 1)
        return TF.normalize(tensor, self.mean, self.std), torch.tensor(target, dtype=torch.long)


class CyclicBalancedSampler(Sampler):
    """Sample all FL images and an equal NF subset per epoch, cycling through all NF images."""

    def __init__(self, targets, seed=42):
        self.fl_indices = [i for i, value in enumerate(targets) if value == 1]
        self.nf_indices = [i for i, value in enumerate(targets) if value == 0]

        self.random = random.Random(seed)
        self.nf_pool = self.nf_indices.copy()
        self.random.shuffle(self.nf_pool)
        self.position = 0
        self.epoch = 0
        self.cycle = 1
        self.last_nf_indices = []

    def __len__(self):
        return 2 * len(self.fl_indices)

    def _refill(self, already_selected):
        """Reshuffle the NF pool and defer indices already used in the current epoch."""
        self.cycle += 1
        self.nf_pool = self.nf_indices.copy()
        self.random.shuffle(self.nf_pool)

        selected = set(already_selected)
        self.nf_pool.sort(key=lambda index: index in selected)
        self.position = 0

    def __iter__(self):
        selected_nf = []
        required = len(self.fl_indices)

        while len(selected_nf) < required:
            if self.position == len(self.nf_pool):
                self._refill(selected_nf)

            needed = required - len(selected_nf)
            available = len(self.nf_pool) - self.position
            take = min(needed, available)
            selected_nf.extend(self.nf_pool[self.position:self.position + take])
            self.position += take

        epoch_indices = self.fl_indices + selected_nf
        self.random.shuffle(epoch_indices)
        self.epoch += 1
        self.last_nf_indices = selected_nf
        return iter(epoch_indices)


def _loader(dataset, batch_size, num_workers, sampler=None, shuffle=False):
    """Create one DataLoader with shared performance settings."""
    settings = {
        "dataset": dataset,
        "batch_size": batch_size,
        "sampler": sampler,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        settings.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**settings)


def build_loaders(
    train_csv,
    holdout_csv,
    image_directory,
    batch_size=64,
    num_workers=8,
    seed=42,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    augmentation="none",
    sampling="full_training_data",
    temporal_stack=False,
):
    """Build training and holdout loaders for full_training_data or cyclic_balanced sampling."""
    if augmentation in {"fl_expand_sep", "fl_expand_hflip_rot5"}:
        if sampling != "full_training_data":
            raise ValueError("fl_expand_sep requires full_training_data sampling.")
        train_data = FLExpandedDataset(
            train_csv, image_directory, mean=mean, std=std,
            include_vflip=augmentation == "fl_expand_sep",
        )
        natural_train = MagnetogramDataset(train_csv, image_directory, mean=mean, std=std)
        holdout_data = MagnetogramDataset(holdout_csv, image_directory, mean=mean, std=std)
        return {
            "train": _loader(train_data, batch_size, num_workers, shuffle=True),
            "natural_train": _loader(natural_train, batch_size, num_workers),
            "holdout": _loader(holdout_data, batch_size, num_workers),
            "balanced_sampler": None,
            "targets": [target for _, target, _ in train_data.entries],
            "original_targets": train_data.original_targets,
        }

    train_data = MagnetogramDataset(train_csv, image_directory, mean=mean, std=std, augmentation=augmentation, temporal_stack=temporal_stack)
    holdout_data = MagnetogramDataset(holdout_csv, image_directory, mean=mean, std=std, temporal_stack=temporal_stack)

    if sampling == "cyclic_balanced":
        balanced_sampler = CyclicBalancedSampler(train_data.targets, seed=seed)
        return {
            "train": _loader(train_data, batch_size, num_workers, sampler=balanced_sampler),
            "natural_train": _loader(train_data, batch_size, num_workers),
            "holdout": _loader(holdout_data, batch_size, num_workers),
            "balanced_sampler": balanced_sampler,
            "targets": train_data.targets,
            "original_targets": train_data.targets,
        }

    return {
        "train": _loader(train_data, batch_size, num_workers, shuffle=True),
        "natural_train": None,
        "holdout": _loader(holdout_data, batch_size, num_workers),
        "balanced_sampler": None,
        "targets": train_data.targets,
        "original_targets": train_data.targets,
    }


def build_evaluation_loader(
    csv_file,
    image_directory,
    batch_size=64,
    num_workers=8,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    temporal_stack=False,
):
    """Build an evaluation DataLoader for validation or test splits."""
    dataset = MagnetogramDataset(csv_file, image_directory, mean=mean, std=std, temporal_stack=temporal_stack)
    return _loader(dataset, batch_size, num_workers)
