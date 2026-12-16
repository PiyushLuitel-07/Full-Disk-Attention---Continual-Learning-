"""Read-only audit of every master label and every JPG on the server.

Run from the repository root. Reports are written to results_phase2/data_audit.
The NOAA forecast window is image_time < flare Begin < image_time + 24 hours.
"""

import argparse
import csv
import json
from bisect import bisect_right, bisect_left
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from audit_current_splits import ROOT, load_download_log, positive_class, read_rows, requested_time


MASTER = ROOT / "data_labeling/data_labels/noaa_2010_2026"
CATALOGUE = ROOT / "data_labeling/Catalogue/noaa_events_2010_2026.csv"
IMAGES = ROOT / "downloaded_data/hmi_jpgs"
JP2 = ROOT / "downloaded_data/hmi_compressed"
LOG = ROOT / "downloaded_data/download_log.csv"


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def image_problems(path):
    if not path.is_file() or path.stat().st_size == 0:
        return ["missing_or_empty_JPG"]
    problems = []
    try:
        with Image.open(path) as image:
            image.load()
            if image.size != (512, 512):
                problems.append("wrong_size")
            if image.mode != "L":
                problems.append("not_8bit_grayscale")
            low, high = image.convert("L").getextrema()
            if low == high:
                problems.append("constant_image")
    except (OSError, UnidentifiedImageError):
        problems.append("unreadable_JPG")
    return problems


def jp2_problems(path):
    if not path.is_file() or path.stat().st_size == 0:
        return ["missing_or_empty_JP2"]
    with path.open("rb") as stream:
        signature = stream.read(12)
    if signature != b"\x00\x00\x00\x0cjP  \r\n\x87\n" and not signature.startswith(b"\xff\x4f"):
        return ["invalid_JP2_signature"]
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=IMAGES)
    parser.add_argument("--jp2-root", type=Path, default=JP2)
    parser.add_argument("--download-log", type=Path, default=LOG)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    parser.add_argument("--master-dir", type=Path, default=MASTER)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_phase2/data_audit")
    args = parser.parse_args()

    detailed = read_rows(args.master_dir / "labels_noaa_2010_2026.csv")
    binary = read_rows(args.master_dir / "labels_noaa_2010_2026_binary.csv")
    catalog = read_rows(args.catalogue)
    if not detailed or not binary or not catalog:
        raise ValueError("An input CSV is empty")
    if not {"label", "goes_class"} <= detailed[0].keys():
        raise ValueError("Detailed master lacks label/goes_class")
    if not {"label", "goes_class"} <= binary[0].keys():
        raise ValueError("Binary master lacks label/goes_class")
    if not {"Begin", "GOES class"} <= catalog[0].keys():
        raise ValueError("Catalogue lacks Begin/GOES class")

    log = load_download_log(args.download_log)
    detail_by_path = {row["label"]: row for row in detailed}
    binary_by_path = {row["label"]: row for row in binary}
    issues = []
    counts = Counter()
    if len(detail_by_path) != len(detailed):
        counts["duplicate_detailed_label_paths"] = len(detailed) - len(detail_by_path)
    if len(binary_by_path) != len(binary):
        counts["duplicate_binary_label_paths"] = len(binary) - len(binary_by_path)

    # Independently reconstruct the strongest future GOES class from NOAA onsets.
    events = []
    for row in catalog:
        begin, cls = row["Begin"].strip(), row["GOES class"].strip().upper()
        if begin in {"", "N/A"} or cls in {"", "N/A"}:
            counts["catalogue_missing_begin_or_class"] += 1
            continue
        try:
            time = datetime.strptime(begin, "%Y-%m-%d %H:%M:%S")
            scale = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}[cls[0]]
            strength = float(cls[1:]) * scale
        except (ValueError, KeyError):
            counts["catalogue_invalid_begin_or_class"] += 1
            continue
        events.append((time, cls, strength))
    events.sort()
    positive_onsets = sorted({time for time, cls, _ in events if positive_class(cls)})
    strict_positive_onsets = sorted({time for time, cls, _ in events
                                     if cls.startswith("X") or (cls.startswith("M") and float(cls[1:]) >= 1.0)})
    counts["catalogue_M0_9_events"] = sum(cls == "M0.9" for _, cls, _ in events)

    def expected_at(time):
        left = bisect_right(positive_onsets, time)
        right = bisect_left(positive_onsets, time + timedelta(hours=24))
        return int(right > left)

    all_labels = set(detail_by_path) | set(binary_by_path)
    ordered = sorted(all_labels, key=requested_time)
    next_event = 0
    active = []
    for label in ordered:
        time = requested_time(label)
        end = time + timedelta(hours=24)
        while next_event < len(events) and events[next_event][0] < end:
            active.append(events[next_event])
            next_event += 1
        active = [event for event in active if event[0] > time]
        expected_class = max(active, key=lambda event: event[2])[1] if active else "NF"
        expected_binary = expected_at(time)
        strict_left = bisect_right(strict_positive_onsets, time)
        strict_right = bisect_left(strict_positive_onsets, end)
        strict_binary = int(strict_right > strict_left)
        if expected_binary != strict_binary:
            counts["project_M0_9_exception_changes_label"] += 1
        stored_class = detail_by_path.get(label, {}).get("goes_class", "").strip().upper()
        stored_binary = binary_by_path.get(label, {}).get("goes_class", "").strip()
        problems = []
        if not stored_class or not stored_binary:
            problems.append("missing_master_row")
        if stored_class and stored_class != expected_class:
            problems.append("exact_class_vs_NOAA")
        if stored_binary and stored_binary != str(expected_binary):
            problems.append("binary_vs_NOAA")
        if stored_class and stored_binary:
            mapped = int(stored_class != "NF" and positive_class(stored_class))
            if stored_binary != str(mapped):
                problems.append("detailed_vs_binary_master")

        key = time.strftime("%Y-%m-%dT%H:%M:%SZ")
        entry = log.get(key)
        actual = None
        if entry is None:
            problems.append("missing_download_log")
        else:
            if entry["status"].strip().lower() != "downloaded":
                problems.append("download_status_not_downloaded")
            try:
                actual = datetime.fromisoformat(entry["actual_time"].strip().replace("Z", ""))
            except ValueError:
                problems.append("missing_or_invalid_actual_time")
            if actual and abs(actual - time) > timedelta(minutes=12):
                problems.append("actual_time_over_12_minutes")
            if actual and stored_binary and stored_binary != str(expected_at(actual)):
                problems.append("binary_vs_NOAA_actual_time")

        image_path = args.image_root / label
        problems.extend(image_problems(image_path))
        problems.extend(jp2_problems((args.jp2_root / label).with_suffix(".jp2")))

        if problems:
            issues.append({"image": label, "stored_class": stored_class,
                           "expected_NOAA_class": expected_class,
                           "stored_binary": stored_binary,
                           "expected_NOAA_binary": expected_binary,
                           "strict_M1_binary": strict_binary,
                           "requested_time": time.isoformat(sep=" "),
                           "actual_time": actual.isoformat(sep=" ") if actual else "",
                           "issues": ";".join(problems)})
            counts.update(problems)

    # Catch image files omitted from both master label files.
    extra_images = []
    for path in args.image_root.rglob("*.jpg"):
        relative = path.relative_to(args.image_root).as_posix()
        if relative not in all_labels:
            problems = image_problems(path)
            problems.extend(jp2_problems((args.jp2_root / relative).with_suffix(".jp2")))
            counts.update(f"unlabeled_{problem}" for problem in problems)
            extra_images.append({"image": relative, "bytes": path.stat().st_size,
                                 "issues": ";".join(problems)})
    counts["JPGs_without_master_label"] = len(extra_images)
    counts["master_rows"] = len(all_labels)
    counts["JPGs_found"] = sum(1 for label in all_labels if (args.image_root / label).is_file()) + len(extra_images)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "full_dataset_issues.csv", issues,
              ["image", "stored_class", "expected_NOAA_class", "stored_binary",
               "expected_NOAA_binary", "strict_M1_binary", "requested_time", "actual_time", "issues"])
    write_csv(args.output_dir / "JPGs_without_master_label.csv", extra_images, ["image", "bytes", "issues"])
    summary = {"catalogue_rows": len(catalog), "counts": dict(counts),
               "master_dir": str(args.master_dir), "image_root": str(args.image_root),
               "jp2_root": str(args.jp2_root)}
    (args.output_dir / "full_dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Detailed reports: {args.output_dir}")


if __name__ == "__main__":
    main()
