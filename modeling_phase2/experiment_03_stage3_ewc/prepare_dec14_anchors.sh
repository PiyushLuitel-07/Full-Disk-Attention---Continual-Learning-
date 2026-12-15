#!/usr/bin/env bash
# Build the two Stage 2 Fisher anchors needed by the revised Stage 3 sweeps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
GPU="${1:?Usage: prepare_dec14_anchors.sh GPU_ID}"
RUNS=results_phase2/stage2_ewc/runs
OUT=results_phase2/stage3_ewc/anchors
TRAIN=data_labeling/data_labels/stage2_jul_dec2023_probe/Stage2_train.csv
mkdir -p "$OUT"

prepare() {
  local run="$1" output="$2" checkpoint
  checkpoint="$RUNS/$run/stage2_best_combined.pt"
  [[ -f "$checkpoint" ]] || { echo "Missing: $checkpoint" >&2; exit 1; }
  if [[ -f "$OUT/$output" ]]; then
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python -c '
import hashlib, json, pathlib, sys
checkpoint, output, train = map(pathlib.Path, sys.argv[1:])
metadata = json.loads(output.with_suffix(".metadata.json").read_text())
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert metadata["source_stage2_checkpoint_sha256"] == digest, "Existing Fisher anchor uses a different Stage 2 checkpoint"
assert pathlib.Path(metadata["data_csv"]).resolve() == train.resolve(), "Existing Fisher anchor uses a different Stage 2 training CSV"
assert metadata["source_selected_epoch"] > 0, "Invalid source epoch"
print("Verified existing Fisher anchor:", output)
' "$checkpoint" "$OUT/$output" "$TRAIN"
    return
  fi
  CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
    modeling_phase2/experiment_03_stage3_ewc/prepare_stage2_fisher.py \
    --checkpoint "$checkpoint" --train-csv "$TRAIN" \
    --output "$OUT/$output" --fisher-batch-size 8 --num-workers 8
}

prepare mobilenet_stage2_ewc_20261213_132058_lam2.5 dec14_ewc_stage2_fisher.pt
prepare mobilenet_stage2_ewc_20261214_144640_lam25 dec14_combo_fl_stage2_fisher.pt
