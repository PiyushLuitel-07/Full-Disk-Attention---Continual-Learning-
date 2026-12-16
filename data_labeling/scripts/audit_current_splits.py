"""Read-only audit of split images, download timestamps, and NOAA binary labels.

Example:
  python data_labeling/scripts/audit_current_splits.py \
    --split-dir data_labeling/data_labels/joint_2017v1

The report uses the forecast rule T < flare Begin < T+24 hours. It also
reports what the labels would be if T were the actual image observation time.
Neither source labels nor downloaded images are modified.
"""

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOGUE = ROOT / "data_labeling/Catalogue/noaa_events_2010_2026.csv"
DEFAULT_IMAGES = ROOT / "downloaded_data/hmi_jpgs"
DEFAULT_LOG = ROOT / "downloaded_data/download_log.csv"
SPLITS = ("v1", "v2", "v3", "test")
LABEL_PATTERN = re.compile(r"^[ABCMX](?:\d+)(?:\.\d+)?$")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def requested_time(label):
    return datetime.strptime(Path(label).name, "HMI.m%Y.%m.%d_%H.%M.%S.jpg")


def positive_class(value):
    """Use the project's explicit M0.9 correction."""
    value = value.strip().upper()
    if not LABEL_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid GOES class: {value!r}")
    return value == "M0.9" or value.startswith("X") or (
        value.startswith("M") and float(value[1:]) >= 1.0
    )


def load_positive_events(path):
    rows = read_rows(path)
    if not rows or not {"Begin", "GOES class"} <= rows[0].keys():
        raise ValueError(f"Catalogue lacks Begin or GOES class: {path}")
    begins = []
    skipped = Counter()
    for row in rows:
        begin, goes_class = row["Begin"].strip(), row["GOES class"].strip().upper()
        if not begin or begin == "N/A" or not goes_class or goes_class == "N/A":
            skipped["missing_begin_or_class"] += 1
            continue
        try:
            time = datetime.strptime(begin, "%Y-%m-%d %H:%M:%S")
            if positive_class(goes_class):
                begins.append(time)
        except ValueError:
            skipped["invalid_row"] += 1
    return sorted(set(begins)), len(rows), dict(skipped)


def expected_labels(times, positive_begins):
    """Linear scan through sorted observations and positive flare onsets."""
    ordered = sorted(enumerate(times), key=lambda pair: pair[1])
    answers = [0] * len(times)
    first = last = 0
    count = len(positive_begins)
    for index, time in ordered:
        while first < count and positive_begins[first] <= time:
            first += 1
        if last < first:
            last = first
        end = time + timedelta(hours=24)
        while last < count and positive_begins[last] < end:
            last += 1
        answers[index] = int(last > first)
    return answers


def load_download_log(path):
    if not path.is_file():
        raise FileNotFoundError(f"Download log missing: {path}")
    indexed = {}
    for row in read_rows(path):
        key = row["requested_time"].strip()
        # Logs may contain retries. Prefer a successful record for each hour.
        if key not in indexed or row["status"].strip().lower() == "downloaded":
            indexed[key] = row
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--download-log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--catalogue", type=Path, default=DEFAULT_CATALOGUE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_phase2/data_audit")
    parser.add_argument("--check-pixels", action="store_true",
                        help="Decode every JPG and check size and pixel variation (slower)")
    args = parser.parse_args()

    split_dir = args.split_dir.resolve()
    if not split_dir.is_dir():
        raise FileNotFoundError(split_dir)
    train_path = split_dir / "joint_train.csv"
    if not train_path.is_file():
        raise FileNotFoundError(f"Expected joint_train.csv in {split_dir}")
    paths = {"joint_train": train_path, **{name: split_dir / f"{name}.csv" for name in SPLITS}}
    frames = {}
    all_paths = {}
    for name, path in paths.items():
        rows = read_rows(path)
        if not rows or list(rows[0]) != ["label", "goes_class"]:
            raise ValueError(f"Unexpected CSV format: {path}")
        if any(row["goes_class"] not in {"0", "1"} for row in rows):
            raise ValueError(f"Nonbinary label: {path}")
        if len({row["label"] for row in rows}) != len(rows):
            raise ValueError(f"Duplicate image path within {path}")
        for row in rows:
            if row["label"] in all_paths:
                raise ValueError(f"Image in both {all_paths[row['label']]} and {name}: {row['label']}")
            all_paths[row["label"]] = name
        frames[name] = rows

    pooled_path = split_dir / "pooled_v1_v2_v3.csv"
    pooled = read_rows(pooled_path)
    if pooled != frames["v1"] + frames["v2"] + frames["v3"]:
        raise ValueError("Pooled holdout does not exactly concatenate V1, V2, V3")

    positive_begins, catalog_count, skipped_events = load_positive_events(args.catalogue)
    log = load_download_log(args.download_log)
    results = []
    issues = []
    for name, rows in frames.items():
        counts = Counter()
        requested = [requested_time(row["label"]) for row in rows]
        actual = []
        log_rows = []
        for row, time in zip(rows, requested):
            key = time.strftime("%Y-%m-%dT%H:%M:%SZ")
            entry = log.get(key)
            log_rows.append(entry)
            if entry and entry.get("actual_time", "").strip():
                try:
                    actual.append(datetime.fromisoformat(entry["actual_time"].strip().replace("Z", "")))
                except ValueError:
                    actual.append(None)
            else:
                actual.append(None)

        expected_requested = expected_labels(requested, positive_begins)
        known_actual = [(i, time) for i, time in enumerate(actual) if time is not None]
        expected_actual = dict(zip(
            (i for i, _ in known_actual),
            expected_labels([time for _, time in known_actual], positive_begins),
        ))

        for i, row in enumerate(rows):
            label = row["label"]
            given = int(row["goes_class"])
            time = requested[i]
            entry = log_rows[i]
            problems = []
            image_path = args.image_root / label
            if not image_path.is_file() or image_path.stat().st_size == 0:
                problems.append("missing_or_empty_jpg")
            elif args.check_pixels:
                try:
                    with Image.open(image_path) as image:
                        image.load()
                        if image.size != (512, 512):
                            problems.append("wrong_image_size")
                        if image.mode != "L":
                            problems.append("not_8bit_grayscale")
                        minimum, maximum = image.convert("L").getextrema()
                        if minimum == maximum:
                            problems.append("constant_pixel_image")
                except (OSError, UnidentifiedImageError):
                    problems.append("unreadable_jpg")
            if entry is None:
                problems.append("missing_download_log")
            elif entry["status"].strip().lower() != "downloaded":
                problems.append("download_status_not_downloaded")
            if actual[i] is None:
                problems.append("missing_or_invalid_actual_time")
            elif abs(actual[i] - time) > timedelta(minutes=12):
                problems.append("actual_time_over_12_min")
            if given != expected_requested[i]:
                problems.append("label_vs_requested_time")
            if i in expected_actual and given != expected_actual[i]:
                problems.append("label_vs_actual_time")
            if i in expected_actual and expected_requested[i] != expected_actual[i]:
                counts["timestamp_changes_binary_label"] += 1
            for problem in problems:
                counts[problem] += 1
            if problems:
                issues.append({
                    "split": name, "label": label, "stored_binary": given,
                    "expected_requested": expected_requested[i],
                    "expected_actual": expected_actual.get(i, ""),
                    "requested_time": time.isoformat(sep=" "),
                    "actual_time": actual[i].isoformat(sep=" ") if actual[i] else "",
                    "issues": ";".join(problems),
                })
        results.append({
            "split": name, "images": len(rows),
            "flares": sum(int(row["goes_class"]) for row in rows),
            "first_requested": min(requested).isoformat(sep=" "),
            "last_requested": max(requested).isoformat(sep=" "),
            **dict(counts),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_file = args.output_dir / f"{split_dir.name}_issues.csv"
    with detail_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "split", "label", "stored_binary", "expected_requested", "expected_actual",
            "requested_time", "actual_time", "issues",
        ])
        writer.writeheader()
        writer.writerows(issues)
    summary_file = args.output_dir / f"{split_dir.name}_summary.json"
    with summary_file.open("w", encoding="utf-8") as stream:
        json.dump({"split_dir": str(split_dir), "catalogue": str(args.catalogue),
                   "catalogue_rows": catalog_count, "positive_event_onsets": len(positive_begins),
                   "skipped_catalogue_rows": skipped_events, "check_pixels": args.check_pixels,
                   "splits": results, "issue_file": str(detail_file)}, stream, indent=2)
    for result in results:
        print(json.dumps(result, sort_keys=True))
    print(f"Catalogue: {catalog_count:,} rows; {len(positive_begins):,} distinct positive onsets")
    print(f"Issue details: {detail_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()
