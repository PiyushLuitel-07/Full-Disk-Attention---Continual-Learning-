"""Stage 3 loaders: 56 new samples + 4 Stage 1 replay + 4 Stage 2 replay."""

import importlib.util
from pathlib import Path

from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
STAGE1_DATALOADER = ROOT / "modeling_phase2" / "experiment_01_stage1_full_ft" / "dataloader.py"
spec = importlib.util.spec_from_file_location("stage1_dataloader", STAGE1_DATALOADER)
stage1_dataloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage1_dataloader)

IMAGENET_MEAN = stage1_dataloader.IMAGENET_MEAN
IMAGENET_STD = stage1_dataloader.IMAGENET_STD
MagnetogramDataset = stage1_dataloader.MagnetogramDataset
build_evaluation_loader = stage1_dataloader.build_evaluation_loader


def loader(dataset, batch_size, workers, shuffle=False, drop_last=False):
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "num_workers": workers,
        "pin_memory": True,
    }
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(**kwargs)


def dataset(csv_path, image_dir, mean, std):
    return MagnetogramDataset(Path(csv_path), image_dir, mean=mean, std=std, augmentation="none")


def build_stage3_loaders(cfg, image_dir, stage3_train_csv, stage1_replay_csv, stage2_replay_csv, mean, std):
    total = int(cfg["batch_size"])
    r1 = int(cfg["stage1_replay_batch_size"])
    r2 = int(cfg["stage2_replay_batch_size"])
    current = total - r1 - r2
    if min(current, r1, r2) <= 0:
        raise ValueError("Batch size must exceed both positive replay batch sizes.")

    train_ds = dataset(stage3_train_csv, image_dir, mean, std)
    replay1_ds = dataset(stage1_replay_csv, image_dir, mean, std)
    replay2_ds = dataset(stage2_replay_csv, image_dir, mean, std)
    workers = int(cfg["num_workers"])
    return {
        "stage3_train": loader(train_ds, current, workers, shuffle=True, drop_last=True),
        "stage3_train_eval": loader(train_ds, total, workers, shuffle=False),
        "stage1_replay": loader(replay1_ds, r1, workers, shuffle=True, drop_last=True),
        "stage2_replay": loader(replay2_ds, r2, workers, shuffle=True, drop_last=True),
        "stage3_batch_size": current,
    }
