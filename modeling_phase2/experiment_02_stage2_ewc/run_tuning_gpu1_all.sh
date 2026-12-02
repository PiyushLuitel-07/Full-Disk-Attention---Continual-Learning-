#!/usr/bin/env bash
# Stage 2 tuning: all 15 controlled EWC + replay trials on physical GPU 1.
set -euo pipefail

cd "$(dirname "$0")/../.."
TRAIN="modeling_phase2/experiment_02_stage2_ewc/train_stage2.py"
REPLAY="data_labeling/data_labels/GOES_2010_2018_NOAA_2019_2026/CL_Labels_noaa_dates/stage1_fl_replay.csv"

common=(
  --replay-csv "$REPLAY" --augmentation none --sampling full_training_data
  --loss ordinary_cross_entropy --nf-weight 1.0 --fl-weight 1.0
  --freeze-bn --backbone-lr 2e-6 --classifier-lr 1.5e-5 --weight-decay 0.1
  --batch-size 64 --epochs 20 --scheduler-patience 5 --scheduler-factor 0.3
  --seed 42 --skip-test
)

run_trial() {
  local lambda="$1" replay_batch="$2"
  CUDA_VISIBLE_DEVICES=1 python "$TRAIN" "${common[@]}" \
    --ewc-lambda "$lambda" --replay-batch-size "$replay_batch" \
    --run-name "stage2_tune_lam${lambda}_replay${replay_batch}_e20"
}

for lambda in 0 10 50 100 500; do
  for replay_batch in 2 4 8; do
    run_trial "$lambda" "$replay_batch"
  done
done
