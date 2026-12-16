"""Combine 2010–2017 Stage 1 with current Stage 2/3; exclude 2018–2019."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data_labeling/data_labels"
DEC7 = BASE / "continual_stages_dec7_revised"
REVISED = BASE / "stage2_jul_dec2023_probe"
EARLY = BASE / "GOES_2010_2018_NOAA_2019_2026/CL_Labels_noaa_dates"
OUT = BASE / "joint_2017v1"
SOURCES = {
    "s1": EARLY / "Stage1_train.csv",
    "s2": REVISED / "Stage2_train.csv",
    "s3": REVISED / "Stage3_train.csv",
    "v1": EARLY / "Stage1_holdout.csv",
    "v2": REVISED / "Stage2_holdout.csv",
    "v3": DEC7 / "Stage3_holdout.csv",
    "test": DEC7 / "test_2025_2026_8m.csv",
}


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or set(rows[0]) != {"label", "goes_class"}:
        raise ValueError(f"Unexpected CSV format: {path}")
    if any(row["goes_class"] not in {"0", "1"} for row in rows):
        raise ValueError(f"Nonbinary label: {path}")
    return rows


def main():
    parts = {name: read(path) for name, path in SOURCES.items()}
    seen = set()
    for name, rows in parts.items():
        paths = {row["label"] for row in rows}
        if len(paths) != len(rows) or seen & paths:
            raise ValueError(f"Duplicate or overlapping images in {name}")
        seen |= paths
    outputs = {
        "joint_train": parts["s1"] + parts["s2"] + parts["s3"],
        "pooled_v1_v2_v3": parts["v1"] + parts["v2"] + parts["v3"],
        **{name: parts[name] for name in ("v1", "v2", "v3", "test")},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        path = OUT / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["label", "goes_class"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows):,} images, {sum(int(r['goes_class']) for r in rows):,} flares -> {path}")


if __name__ == "__main__":
    main()
