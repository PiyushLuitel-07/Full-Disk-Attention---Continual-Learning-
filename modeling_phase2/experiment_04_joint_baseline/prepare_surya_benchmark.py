"""Match locally downloaded HMI images to the SuryaBench flare split.

This creates an isolated diagnostic dataset. It never edits the existing
continual-learning labels or partitions.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = ROOT / "downloaded_data/hmi_jpgs"
DEFAULT_LABELS = (
    ROOT / "data_labeling/data_labels/GOES_2010_2018_NOAA_2019_2026/"
    "labels_goes_2010_2018_noaa_2019_2026_complete_binary.csv"
)
DEFAULT_OUTPUT = ROOT / "data_labeling/data_labels/surya_benchmark_mobilenet"
FILE_TIME = re.compile(r"HMI\.m(\d{4})\.(\d{2})\.(\d{2})_(\d{2})\.(\d{2})\.(\d{2})\.jpg$")


def timestamp_from_path(value):
    match = FILE_TIME.search(str(value))
    if not match:
        raise ValueError(f"Cannot parse image timestamp: {value}")
    return pd.Timestamp(*map(int, match.groups()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--image-inventory", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify-files", action="store_true",
                        help="Check every matched JPG exists; run this on Nova")
    args = parser.parse_args()

    inventory = pd.read_csv(args.image_inventory, usecols=["label"])
    inventory["timestamp"] = inventory["label"].map(timestamp_from_path)
    if inventory["timestamp"].duplicated().any():
        raise ValueError("Image inventory contains duplicate requested timestamps")

    dataset = load_dataset("nasa-ibm-ai4science/surya-bench-flare-forecasting")
    expected = {"train", "validation", "test"}
    if not expected.issubset(dataset):
        raise ValueError(f"Missing SuryaBench splits: {expected - set(dataset)}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_dataset": "nasa-ibm-ai4science/surya-bench-flare-forecasting",
        "target": "label_max",
        "timestamp_basis": "requested timestamp in local HMI filename",
        "image_inventory": str(args.image_inventory),
        "image_root": str(args.image_root),
        "splits": {},
    }
    all_timestamps = set()
    for name in ("train", "validation", "test"):
        source = dataset[name].to_pandas()
        source["timestamp"] = pd.to_datetime(source["timestamp"], errors="raise", utc=True).dt.tz_localize(None)
        if source["timestamp"].duplicated().any():
            raise ValueError(f"SuryaBench {name} has duplicate timestamps")
        overlap = all_timestamps & set(source["timestamp"])
        if overlap:
            raise ValueError(f"Timestamp overlap between SuryaBench splits: {name}: {len(overlap)}")
        all_timestamps.update(source["timestamp"])

        matched = source.merge(inventory, on="timestamp", how="left", validate="one_to_one", indicator=True)
        matched = matched[matched["_merge"] == "both"].copy()
        if args.verify_files:
            present = matched["label"].map(lambda p: (args.image_root / p).is_file())
            missing_files = int((~present).sum())
            matched = matched[present].copy()
        else:
            missing_files = None
        if matched.empty:
            raise ValueError(f"No local images matched SuryaBench {name}")
        if not matched["label_max"].isin([0, 1]).all():
            raise ValueError(f"Nonbinary label_max in {name}")
        result = matched[["label", "label_max"]].rename(columns={"label_max": "goes_class"})
        result["goes_class"] = result["goes_class"].astype(int)
        result.to_csv(output / f"{name}.csv", index=False)
        summary["splits"][name] = {
            "source_rows": len(source),
            "matched_images": len(result),
            "unmatched_timestamps": len(source) - len(source.merge(inventory, on="timestamp", how="inner")),
            "missing_matched_jpgs": missing_files,
            "flare": int(result["goes_class"].sum()),
            "nonflare": int((result["goes_class"] == 0).sum()),
            "first": str(matched["timestamp"].min()),
            "last": str(matched["timestamp"].max()),
        }
        print(f"{name}: {summary['splits'][name]}")

    split_paths = [set(pd.read_csv(output / f"{name}.csv")["label"]) for name in ("train", "validation", "test")]
    if any(split_paths[i] & split_paths[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Output splits overlap")
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved:", output)


if __name__ == "__main__":
    main()
