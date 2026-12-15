#!/usr/bin/env bash
# Run one revised-split Stage 3 chain after its Stage 2 checkpoint is on Nova.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
GPU="${1:?Usage: launch_dec14.sh GPU_ID MODE}"
MODE="${2:?Modes: naive, ewc, replay_fl, replay_balanced, combo_fl, combo_balanced}"
RUNS=results_phase2/stage2_ewc/runs
ANCHORS=results_phase2/stage3_ewc/anchors
S2_TRAIN=data_labeling/data_labels/stage2_jul_dec2023_probe/Stage2_train.csv

case "$MODE" in
  naive)
    SOURCE=20261213_084909_dec13_stage1_to_new_stage2_sqrt_weight
    CL_MODE=naive; L1=0; L2=0; REPLAY=0; FISHER=0 ;;
  ewc)
    SOURCE=20261213_132058_lam2.5
    CL_MODE=ewc_only; L1=2.5; L2=0.25; REPLAY=0; FISHER=1 ;;
  replay_fl)
    SOURCE=20261213_092516_lam0
    CL_MODE=replay_fl; L1=0; L2=0; REPLAY=2; FISHER=0 ;;
  replay_balanced)
    SOURCE=20261213_155447_lam0
    CL_MODE=replay_balanced; L1=0; L2=0; REPLAY=4; FISHER=0 ;;
  combo_fl)
    SOURCE=20261214_085810_lam5
    CL_MODE=ewc_replay_fl; L1=5; L2=0.25; REPLAY=2; FISHER=1 ;;
  combo_balanced)
    SOURCE=20261213_235155_lam0.25
    CL_MODE=ewc_replay_balanced; L1=0.25; L2=0.25; REPLAY=4; FISHER=1 ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac

CHECKPOINT="$RUNS/mobilenet_stage2_ewc_${SOURCE}/stage2_best_combined.pt"
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing Stage 2 checkpoint: $CHECKPOINT" >&2
  exit 1
fi
ANCHOR="$CHECKPOINT"
if [[ "$FISHER" == 1 ]]; then
  mkdir -p "$ANCHORS"
  ANCHOR="$ANCHORS/dec14_${MODE}_stage2_fisher.pt"
  if [[ ! -f "$ANCHOR" ]]; then
    CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
      modeling_phase2/experiment_03_stage3_ewc/prepare_stage2_fisher.py \
      --checkpoint "$CHECKPOINT" --train-csv "$S2_TRAIN" \
      --output "$ANCHOR" --fisher-batch-size 8 --num-workers 8
  fi
fi

CUDA_VISIBLE_DEVICES="$GPU" .venv/bin/python \
  modeling_phase2/experiment_03_stage3_ewc/train_stage3.py \
  --anchor "$ANCHOR" --cl-mode "$CL_MODE" \
  --ewc-lambda-stage1 "$L1" --ewc-lambda-stage2 "$L2" \
  --replay-per-stage "$REPLAY" \
  --backbone-lr 5e-6 --classifier-lr 1.3896074884381348e-5 \
  --weight-decay 0.1965771535821511 \
  --loss sqrt_inverse_weighted_cross_entropy \
  --nf-weight 1.2639152353607783 --fl-weight 1.0 \
  --batch-size 64 --epochs 10 --scheduler-patience 1 --scheduler-factor 0.3 \
  --seed 42 --adapt-bn --evaluate-test --run-name "dec14_${MODE}_revised_v2"
