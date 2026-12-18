"""Probe GOES-author images excluded from the hybrid inventory.

Downloaded JP2s and the report stay under results_phase2/data_audit. This
script does not change the canonical image directory, labels, or splits.
"""

import argparse
import csv
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[2]
AUTHOR = ROOT / "data_labeling/data_labels/GOES/NEW_full_dataset_cleaned_1_hours_with_loc_and_time_new.csv"
HYBRID = ROOT / "data_labeling/data_labels/GOES_2010_2018_NOAA_2019_2026/labels_goes_2010_2018_noaa_2019_2026_complete_with_loc.csv"
IMAGE_ROOT = ROOT / "downloaded_data/hmi_jpgs"
JP2_ROOT = ROOT / "downloaded_data/hmi_compressed"
OUTPUT = ROOT / "results_phase2/data_audit/missing_author_probe"
API = "https://api.helioviewer.org/v2/getJP2Image/"
TIME_PATTERN = re.compile(r"(\d{4}_\d{2}_\d{2}__\d{2}_\d{2}_\d{2})")


def paths(csv_path):
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        return {row["label"] for row in csv.DictReader(stream)}


def requested_time(label):
    return datetime.strptime(Path(label).name, "HMI.m%Y.%m.%d_%H.%M.%S.jpg")


def request_with_retries(session, params, timeout, attempts):
    last_error = None
    for attempt in range(attempts):
        try:
            response = session.get(API, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(min(8, 2 ** attempt))
    raise last_error


def probe(label, session, output_dir, attempts):
    requested = requested_time(label)
    stamp = requested.strftime("%Y-%m-%dT%H:%M:%SZ")
    result = {
        "label": label,
        "requested_time": requested.isoformat(sep=" "),
        "actual_time": "",
        "offset_seconds": "",
        "status": "",
        "bytes": "",
        "message": "",
    }
    jpg_path = IMAGE_ROOT / label
    jp2_path = JP2_ROOT / Path(label).with_suffix(".jp2")
    if jpg_path.is_file() and jpg_path.stat().st_size:
        result["status"] = "existing_jpg"
        return result
    if jp2_path.is_file() and jp2_path.stat().st_size:
        result["status"] = "existing_jp2_without_jpg"
        result["bytes"] = jp2_path.stat().st_size
        return result

    try:
        metadata = request_with_retries(
            session,
            {"date": stamp, "sourceId": 19, "jpip": "true", "json": "true"},
            60, attempts,
        ).json()
        match = TIME_PATTERN.search(metadata.get("uri", ""))
        if match is None:
            raise ValueError("No observation timestamp in JPIP URI")
        actual = datetime.strptime(match.group(1), "%Y_%m_%d__%H_%M_%S")
        offset = abs(actual - requested)
        result["actual_time"] = actual.isoformat(sep=" ")
        result["offset_seconds"] = int(offset.total_seconds())
        if offset > timedelta(minutes=12):
            result["status"] = "unavailable_over_12_minutes"
            return result

        response = request_with_retries(
            session, {"date": stamp, "sourceId": 19}, 120, attempts,
        )
        data = response.content
        if not (data.startswith(b"\x00\x00\x00\x0cjP") or data.startswith(b"\xff\x4f")):
            raise ValueError("Downloaded response is not a JP2 codestream")
        destination = output_dir / "jp2" / Path(label).with_suffix(".jp2")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        result["status"] = "downloaded_within_12_minutes"
        result["bytes"] = len(data)
    except (requests.RequestException, ValueError, OSError) as error:
        result["status"] = "error"
        result["message"] = str(error)[:500]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    excluded = sorted(paths(AUTHOR) - paths(HYBRID))
    if len(excluded) != 365:
        raise ValueError(f"Expected 365 excluded author images, found {len(excluded)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "probe_results.csv"
    fields = ["label", "requested_time", "actual_time", "offset_seconds",
              "status", "bytes", "message"]
    counts = {}
    with requests.Session() as session, report.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, label in enumerate(excluded, 1):
            result = probe(label, session, args.output_dir, args.attempts)
            writer.writerow(result)
            stream.flush()
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            print(f"{index:3d}/{len(excluded)} {result['status']}: {label}", flush=True)
    print("Status counts:", counts)
    print("Report:", report)


if __name__ == "__main__":
    main()
