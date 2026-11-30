"""DataLoader helpers for Phase 2 Experiment 2: Stage 2 EWC + optional replay."""

from pathlib import Path
import sys

from torch.utils.data import DataLoader

STAGE1_DIR = Path(__file__).resolve().parents[1] / "experiment_01_stage1_full_ft"
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from dataloader import MagnetogramDataset, build_evaluation_loader, build_loaders  # noqa: E402


def build_stage2_loaders(train_csv, holdout_csv, image_dir, cfg, mean, std):
    """Build Stage 2 train/holdout loaders and an optional Stage 1 replay loader."""
    use_replay = cfg.get("replay_csv") is not None
    s2_batch_size = max(1, int(cfg["batch_size"]) - int(cfg["replay_batch_size"])) if use_replay else int(cfg["batch_size"])

    loaders = build_loaders(
        train_csv,
        holdout_csv,
        image_dir,
        batch_size=s2_batch_size,
        num_workers=int(cfg["num_workers"]),
        seed=int(cfg["random_seed"]),
        mean=mean,
        std=std,
        augmentation=cfg["augmentation"],
        sampling=cfg["sampling"],
    )

    replay_loader = None
    if use_replay:
        replay_ds = MagnetogramDataset(
            Path(cfg["replay_csv"]),
            image_dir,
            mean=mean,
            std=std,
            augmentation=cfg["augmentation"],
        )
        replay_kw = {
            "dataset": replay_ds,
            "batch_size": int(cfg["replay_batch_size"]),
            "shuffle": True,
            "num_workers": int(cfg["num_workers"]),
            "pin_memory": True,
        }
        if int(cfg["num_workers"]) > 0:
            replay_kw.update(persistent_workers=True, prefetch_factor=2)
        replay_loader = DataLoader(**replay_kw)

    loaders["replay"] = replay_loader
    loaders["stage2_batch_size"] = s2_batch_size
    return loaders
