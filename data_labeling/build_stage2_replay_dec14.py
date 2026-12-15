"""Rebuild Stage 2 replay from the revised 2020–June 2023 training split."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data_labeling/data_labels"
SOURCE = LABELS / "stage2_jul_dec2023_probe/Stage2_train.csv"
MASTER = LABELS / "noaa_2010_2026/labels_noaa_2010_2026.csv"
OUTPUT = LABELS / "replay_buffers_dec14"
N = 600


def thin(frame):
    selected, last = [], None
    for row in frame.sort_values("time").itertuples():
        if last is None or row.time - last >= pd.Timedelta(hours=6):
            selected.append(row.Index)
            last = row.time
    return frame.loc[selected].sort_values("time").copy()


def main():
    frame = pd.read_csv(SOURCE).rename(columns={"goes_class": "target"})
    exact = pd.read_csv(MASTER, usecols=["label", "goes_class"]).rename(columns={"goes_class": "exact"})
    frame = frame.merge(exact, on="label", how="left", validate="one_to_one")
    if frame.exact.isna().any() or frame.label.duplicated().any():
        raise ValueError("Missing exact classes or duplicate paths in Stage 2 training.")
    frame["time"] = pd.to_datetime(frame.label.str.extract(r"HMI\.m([\d.]+_[\d.]+)\.jpg")[0], format="%Y.%m.%d_%H.%M.%S")
    flares = thin(frame[frame.target == 1])
    if len(flares) < N:
        raise ValueError(f"Only {len(flares)} thinned flares; need {N}.")
    flares = flares.iloc[np.linspace(0, len(flares) - 1, N, dtype=int)]

    hard = thin(frame[(frame.target == 0) & frame.exact.str.startswith("C")])
    if len(hard) < N:
        raise ValueError(f"Only {len(hard)} thinned C-class negatives; need {N}.")
    hard["strength"] = hard.exact.str[1:].astype(float)
    hard["time_bin"] = pd.qcut(hard.time.astype("int64"), q=N, duplicates="drop")
    hard = (hard.sort_values(["time_bin", "strength"], ascending=[True, False])
            .groupby("time_bin", observed=True).head(1).sort_values("time").head(N))
    if len(hard) != N:
        raise ValueError(f"Selected {len(hard)} hard negatives; expected {N}.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    flare_only = flares[["label", "target"]].rename(columns={"target": "goes_class"})
    balanced = (pd.concat([flares, hard])[["label", "target"]]
                .rename(columns={"target": "goes_class"})
                .sample(frac=1, random_state=42))
    if not set(balanced.label).issubset(set(frame.label)):
        raise ValueError("Replay contains paths outside revised Stage 2 training.")
    flare_only.to_csv(OUTPUT / "stage2_flare_only_replay.csv", index=False)
    balanced.to_csv(OUTPUT / "stage2_balanced_replay.csv", index=False)
    print(f"Stage 2 replay: {len(flare_only)} flare-only; balanced={len(balanced)} "
          f"({sum(balanced.goes_class == 1)} FL, {sum(balanced.goes_class == 0)} C-class NF)")


if __name__ == "__main__":
    main()
