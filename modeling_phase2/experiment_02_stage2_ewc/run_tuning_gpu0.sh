#!/usr/bin/env bash
# Stage 2 tuning, GPU 0: 8 of 15 controlled EWC + replay trials.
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
  CUDA_VISIBLE_DEVICES=0 python "$TRAIN" "${common[@]}" \
    --ewc-lambda "$lambda" --replay-batch-size "$replay_batch" \
    --run-name "stage2_tune_lam${lambda}_replay${replay_batch}_e20"
}

run_trial 0 2
run_trial 0 4
run_trial 0 8
run_trial 10 2
run_trial 10 4
run_trial 10 8
run_trial 50 2
run_trial 50 4
