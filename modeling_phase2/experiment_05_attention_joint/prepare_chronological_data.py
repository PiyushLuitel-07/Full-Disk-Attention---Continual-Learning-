"""Build a separate 2010–2023 train / 2024–2025 validation attention probe."""

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data_labeling/data_labels"
MASTER = BASE / "GOES_2010_2018_NOAA_2019_2026/labels_goes_2010_2018_noaa_2019_2026_complete_binary.csv"
EXISTING_TEST = BASE / "joint_dec14/test.csv"
OUTPUT = BASE / "attention_chronological_2023"
PATTERN = re.compile(r"HMI\.m(\d{4})\.(\d{2})\.(\d{2})_(\d{2})\.(\d{2})\.(\d{2})\.jpg$")
TRAIN_END = datetime(2023, 12, 31, 23)
VALIDATION_START = datetime(2024, 1, 1, 23)
VALIDATION_END = datetime(2025, 11, 30, 23)
TEST_START = datetime(2025, 12, 1, 23)


def read_rows(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["label", "goes_class"]:
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        rows = list(reader)
    if not rows or any(row["goes_class"] not in ("0", "1") for row in rows):
        raise ValueError(f"Empty or nonbinary labels in {path}")
    if len({row["label"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate image paths in {path}")
    return rows


def timestamp(row):
    match = PATTERN.search(row["label"])
    if match is None:
        raise ValueError(f"Cannot parse image timestamp: {row['label']}")
    return datetime(*map(int, match.groups()))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "goes_class"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    master = read_rows(MASTER)
    test = read_rows(EXISTING_TEST)
    train = [row for row in master if timestamp(row) <= TRAIN_END]
    validation = [row for row in master if VALIDATION_START <= timestamp(row) <= VALIDATION_END]
    master_by_label = {row["label"]: row["goes_class"] for row in master}
    if any(master_by_label.get(row["label"]) != row["goes_class"] for row in test):
        raise ValueError("Existing test labels differ from the hybrid master labels")
    if min(map(timestamp, test)) != TEST_START:
        raise ValueError("Existing test starts at an unexpected time")
    if not train or not validation:
        raise ValueError("Training or validation period is empty")
    if min(map(timestamp, validation)) - max(map(timestamp, train)) < timedelta(hours=24):
        raise ValueError("Training and validation are less than 24 hours apart")
    if min(map(timestamp, test)) - max(map(timestamp, validation)) < timedelta(hours=24):
        raise ValueError("Validation and test are less than 24 hours apart")
    labels = [set(row["label"] for row in rows) for rows in (train, validation, test)]
    if labels[0] & labels[1] or labels[0] & labels[2] or labels[1] & labels[2]:
        raise ValueError("Partition image paths overlap")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, rows in (("train", train), ("validation", validation), ("test", test)):
        write_rows(OUTPUT / f"{name}.csv", rows)
        times = [timestamp(row) for row in rows]
        summary[name] = {
            "images": len(rows),
            "flares": sum(int(row["goes_class"]) for row in rows),
            "first": min(times).isoformat(sep=" "),
            "last": max(times).isoformat(sep=" "),
        }
        print(f"{name}: {summary[name]}")
    summary["label_source"] = str(MASTER.relative_to(ROOT))
    summary["existing_test_source"] = str(EXISTING_TEST.relative_to(ROOT))
    (OUTPUT / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
