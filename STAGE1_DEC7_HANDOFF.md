# Handoff Context: NOAA 24-hour Solar-Flare Continual Learning

Last updated: 2026-12-08 (America/Chicago)

This document is a self-contained handoff for continuing the project in a new
chat. Treat the **Dec-7 revised splits** and the active Stage-1 sweeps as the
current protocol. Earlier Stage-2/Stage-3 results are valuable diagnostics, but
they were produced on the earlier split and must not be presented as final
results for the revised protocol.

## 1. Research task

- **Task:** Predict whether at least one >=M1.0 solar flare will begin in the
  next 24 hours from one 512x512 8-bit grayscale SDO/HMI LoS full-disk
  magnetogram.
- **Model:** ImageNet-initialized MobileNetV3-Large. The grayscale image is
  repeated into three channels. All model layers are fine-tuned unless a run
  explicitly says otherwise.
- **Continual-learning setting:** Three chronological domains/stages. Stage 1
  produces an anchor; Stage 2 adapts while retaining Stage-1 performance; Stage
  3 adapts while retaining earlier stages. Methods explored include naive
  fine-tuning, EWC, replay, and EWC+replay.
- **Binary label:** positive/FL means a >=M1.0 flare begins in the following
  24-hour forecast window; negative/NF means no such flare begins in the window.
- **Primary prediction metrics:** TSS, HSS, and CSS. In this project,
  `CSS = sqrt(TSS * HSS)` when both skill scores are non-negative. Also report
  recall and false-positive rate (FPR), because similar CSS values can have
  operationally very different error trade-offs.
- **Default decision threshold:** 0.5 during training. Threshold calibration is
  a separate final-model procedure: select a threshold on validation data only,
  then apply it once to untouched test data.

## 2. Non-negotiable evaluation rules

1. The final chronological test set must **never** choose hyperparameters,
   checkpoints, seeds, thresholds, or methods. It may be calculated and logged
   for audit, but it is not a selection metric.
2. V1 is Stage-1's chronological tuning/holdout split. Later, use historical
   holdouts to quantify retention and current-stage holdout to quantify
   adaptation. Report individual-stage results as well as any pooled score.
3. A pooled score may be dominated by the largest historical holdout. Therefore
   always log individual V1, V2, V3 metrics and macro averages in later stages.
4. Do not claim that high training CSS alone is good learning. A rise in train
   CSS together with a decline in chronological holdout CSS is overfitting.
5. For hyperparameter selection: rank runs with the prescribed chronological
   holdout metric, then repeat leading configurations using multiple seeds.

## 3. Data, labels, and download audit

### NOAA labels

- The project uses NOAA event-catalogue labels for 2010--2026.
- The catalogue class is converted to a binary target using the >=M1.0 rule.
- A professor-directed data correction applies **only** to exact `M0.9` rows:
  all 22 exact `M0.9` rows are treated as binary positive (`1`). Do **not**
  generalize this correction to `M0.8`, `M0.95`, or arbitrary M-subclasses.
- The label-generation code was rebuilt and compared with the existing NOAA
  label file: 128,117 rows, no missing rows, no extra rows, and no GOES-class
  differences under the same requested-time procedure.

### GOES-reference comparison

- A 2010--2018 comparison between the old GOES-reference labels and NOAA labels
  found 63,284 shared image paths.
- Exact class agreement was 99.18%; binary >=M1 agreement was 99.97%.
- There were 22 binary disagreements, concentrated in catalogue event-content
  or timing differences (not an arbitrary code failure).
- GOES-reference-only and NOAA-only image paths are mostly downloader coverage
  differences and end-date coverage differences, not labels assigned to images
  that were never downloaded.

### Download time note

- The downloader requests **hourly** observations because this project uses an
  hourly dataset. It accepts the nearest Helioviewer image only if it is within
  12 minutes of the requested timestamp.
- Download-log audit: 262,031 successfully downloaded images; mean absolute
  image-time offset 0.415 minutes; maximum 11.93 minutes.
- Relabelling with actual observation time instead of requested filename time
  changed 103 exact GOES classes and only a small number of binary labels across
  the split files. The dataset protocol currently uses requested hourly times;
  do not silently mix timestamp conventions across experiments.

## 4. Dec-7 revised chronological partitions (CURRENT PROTOCOL)

CSV directory:

`data_labeling/data_labels/continual_stages_dec7_revised`

| Dataset | Start | End | Samples | FL | NF | FL % |
|---|---|---|---:|---:|---:|---:|
| Stage1_train | 2010-12-06 07:00 | 2015-02-28 23:00 | 31,061 | 7,000 | 24,061 | 22.54 |
| Stage1_holdout / V1 | 2015-03-01 23:00 | 2018-12-31 23:00 | 32,225 | 1,960 | 30,265 | 6.08 |
| Stage2_train | 2020-01-01 00:00 | 2023-03-08 23:00 | 27,312 | 3,781 | 23,531 | 13.84 |
| Stage2_holdout / V2 | 2023-03-09 23:00 | 2023-06-30 23:00 | 2,676 | 1,178 | 1,498 | 44.02 |
| Stage3_train | 2023-07-01 23:00 | 2025-06-30 23:00 | 17,142 | 9,896 | 7,246 | 57.73 |
| Stage3_holdout / V3 | 2025-07-01 23:00 | 2025-11-30 23:00 | 3,608 | 1,382 | 2,226 | 38.30 |
| Final test | 2025-12-01 23:00 | 2026-07-31 23:00 | 5,557 | 1,783 | 3,774 | 32.09 |

Partition checks already completed:

- No duplicated image paths or overlap between partitions.
- No 2019 samples anywhere; 2019 is intentionally excluded.
- Every normal neighboring boundary has an exact 24-hour gap. The larger gap
  between V1 and Stage 2 is intentional because 2019 was removed.
- The `M0.9` correction is included in the FL totals above.

### Why the revised V1 is much harder

Previous Stage-1 training extended into early 2017 and its holdout was 2017
only, so it was close in time to training. The revised Stage-1 training ends in
February 2015, while V1 covers March 2015--December 2018. The much larger
temporal/solar-cycle shift and the positive-rate change (22.5% train vs 6.1%
V1) make historical V1 CSS around 0.58 non-comparable with the revised setup.
Do not expect a revised-split model to reproduce the old V1 number directly.

## 5. Earlier (pre-Dec-7) Stage-2/Stage-3 findings

These results explain the design decisions but are not final revised-split
results.

### Stage-2 bottleneck

- Old Stage2_train covered 2018--2023-03 and had a solar-minimum dead zone:
  2018--2019 had virtually no >=M1 flares and 2020 had about 0.6% positives.
- Old Stage2_train negatives included many quiet-Sun/B-class samples, whereas
  V2 negatives were about 98.5% C-class near-misses. This is a severe negative
  covariate shift: static LoS C-class negatives can resemble positive active
  regions.
- An offline joint-training control suggested V2 AUC around 0.59 was close to a
  data/representation ceiling in that earlier setup. Thus EWC alone could not
  solve the Stage-2 generalization issue.
- Stage-3 train/V3 distributions were more similar: both were dominated by
  C-class negatives and Stage3_train had many positives. This made Stage 3 more
  learnable, provided the method allowed enough plasticity.

### Methods explored

- **EWC:** preserves parameters important to previous stages using a Fisher
  penalty. It limits forgetting but does not correct a changed class prior,
  threshold drift, or changed negative distribution.
- **Replay:** Stage-1 flare-only replay was tried first; later balanced replay
  with temporally thinned FL plus hard C-class negatives was designed for Stage
  3. Replay directly preserves examples/output behavior; EWC constrains
  parameters. They can be combined.
- **BatchNorm:** frozen BN was used in many Stage-2/3 runs to avoid historical
  running-statistics corruption. One earlier Stage-2 BN-adaptation run improved
  Stage2 holdout CSS relative to its comparison run but still had high FPR and
  did not resolve the core shift. BN adaptation should be an explicit ablation,
  not changed silently between methods.
- **Selection issue:** pooled V1+V2 or V1+V2+V3 metrics can be dominated by V1
  because it has more samples. Log per-stage and macro CSS/HSS/TSS before
  selecting later-stage checkpoints.

### Old Stage-2 selection information

- Earlier multi-seed Stage-2 candidates were around EWC lambda 400--500 with
  frozen BN, and used Stage-1 replay in some trials. Representative W&B run:
  `phase2_stage2_ewc_20261204_074914_lam500`.
- A leading old candidate had combined AUC around 0.90 but V2 CSS around 0.07,
  showing why pooled historical metrics alone are insufficient.
- Do not use an old Stage-2 checkpoint as the final anchor after adopting the
  revised Dec-7 split. Rebuild Stage 1 first, then redo Stage 2 and Stage 3
  consistently on the revised partitions.

### Stage-3 observations

- In old runs, strong EWC/replay/frozen-BN combinations often retained V1 very
  well but limited Stage-3 learning and gave weak final test HSS/CSS.
- A V3 threshold sweep on one old Stage-3 model selected threshold 0.65:
  V3 CSS 0.3907/HSS 0.3952; final-test CSS 0.2315/HSS 0.2313. This was a valid
  diagnostic, but not a reason to tune the test threshold.
- Later-stage model choice must balance adaptation and retention: excellent V1
  retention is not enough if V2/V3 and final chronology do not improve.

## 6. Current Stage-1 implementation

Directory:

`modeling_phase2/experiment_01_stage1_full_ft`

Important files:

- `config.py`: points to the Dec-7 revised split directory.
- `train.py`: full fine-tuning training loop, checkpoint saving, W&B logging,
  V1 selection, and final audit evaluation on test.
- `dataloader.py`: augmentation expansion and loaders.

### Default architecture/training choices

- MobileNetV3-Large, ImageNet pretrained, full backbone trainable.
- Input: grayscale repeated to 3 channels, ImageNet normalization in current
  revised-split experiments.
- AdamW, batch size 64, 35 epochs, ReduceLROnPlateau (factor 0.3, patience 5).
- W&B logs training and V1 metrics each epoch; checkpoints include strict best
  V1, mature selection, and last epoch.
- The final test set is evaluated for audit after training but not used as a
  sweep objective.

### W&B CLI compatibility fix

`train.py` now accepts both normal hyphenated arguments (for example
`--backbone-lr`) and W&B underscore-form arguments (for example
`--backbone_learning_rate`). This was necessary because W&B agents pass sweep
keys with underscores. The fix covers backbone/classifier LR, weight decay,
batch size, NF/FL weights, scheduler settings, and seed.

## 7. Revised-split Stage-1 pilot experiments

The following runs use the Dec-7 partitions. Test scores shown were logged for
audit only; they did not select the run.

| Run directory suffix | Recipe summary | Best epoch | Train CSS at best | Best V1 CSS | Test CSS at best | Finding |
|---|---|---:|---:|---:|---:|---|
| `dec7_stage1_aug_only` | FL copies; ordinary CE; B-LR 5e-6/C-LR 3e-5; WD .1/drop .2 | 13 | .9370 | .2697 | not finalized | Extreme memorization |
| `dec7_stage1_sqrt_weight_only` | no aug; sqrt weight; B 5e-6/C 3e-5; WD .1/drop .2 | 6 | .6110 | .2673 | .1885 | Overfits after epoch 6 |
| `dec7_stage1_low_lr_unweighted` | no aug; ordinary CE; B 5e-7/C 3e-6 | -- | near 0 | 0 | -- | Collapsed to all-NF at threshold .5 |
| `dec7_stage1_mid_lr_wd02_drop03_unweighted` | no aug; ordinary CE; B 1e-6/C 6e-6; WD .2/drop .3 | 34 | .5886 | .2192 | .1418 | Weak, slow learning |
| `dec7_stage1_mid_lr_sqrt_weight` | no aug; sqrt; B 2e-6/C 1.2e-5; WD .1/drop .2 | 10 | .5325 | .2591 | .1804 | Moderate, below best |
| `dec7_stage1_midhigh_lr_sqrt_wd02_drop03` | no aug; sqrt; B 3e-6/C 1.8e-5; WD .2/drop .3 | 6 | .4998 | .2774 | .1926 | Near-best V1; lower train learning |
| `dec7_stage1_high_lr_sqrt_wd02_drop03` | no aug; sqrt; B 5e-6/C 3e-5; WD .2/drop .3 | 6 | .6077 | **.2831** | .1890 | Best current revised-split pilot |

### Meaning of these pilots

- Very low LRs (B-LR <=1e-6 in the unweighted tests) can remain in an all-NF
  prediction regime at threshold 0.5.
- Square-root inverse-frequency weighting is currently the most credible loss
  direction. For original Stage1 data its FL weight is:

  `sqrt(24061 / 7000) = 1.853991832313647`

- WD 0.2 and dropout 0.3 improved V1 over the weaker-regulation high-LR pilot.
- The best current pilot learned useful training structure (train CSS .6077)
  and had the highest V1 CSS (.2831), but there is still significant room for
  improved chronological generalization.
- Higher train CSS at later epochs is not automatically preferable: in several
  runs, V1 CSS declined as train CSS continued rising.

## 8. Augmentation decision and active augmentation experiment

### Augmentation used

`fl_expand_hflip_rot5` applies **only** to flare-positive Stage-1 training
images. For each original FL image, it creates:

1. original image;
2. horizontal flip;
3. +5 degree rotation.

No-flare images, V1 images, and test images are not augmented. Thus Stage1
training changes from 7,000 FL / 24,061 NF (31,061 total) to 21,000 FL /
24,061 NF (45,061 total): an effective 46.6% flare fraction.

### Why the first augmentation result is not a win

The matched pilot run is:

`mobilenet_stage1_full_ft_20261207_220050_dec7_stage1_aug_matched_control`

At epoch 11:

- train CSS = .9109;
- V1 CSS = .2719;
- train--V1 gap = .6390;
- V1 precision = .2825; V1 recall = .3408.

It learned the augmented copies very strongly but did not exceed the
non-augmented best V1 CSS (.2831). Its automatically computed sqrt weight was
only 1.0704 because it used the expanded 21,000-FL count. Therefore it is a
strong warning against FL-copy augmentation, but was not a perfectly matched
loss comparison.

### Current augmentation-sweep fairness rule

The augmentation sweep fixes `fl_class_weight=1.853991832313647`, calculated
from the original 7,000 FL / 24,061 NF distribution. It uses
`mild_weighted_cross_entropy` only as the code path for supplying this fixed
weight; numerically it is the same original-data square-root flare weight.
Do not calculate class weights from augmented duplicates.

## 9. Active Stage-1 Bayesian sweeps

### A. Main no-augmentation sweep (PRIMARY)

- W&B sweep ID: `nswjfabm`
- File: `sweeps/noaa_stage1_dec7_bayesian.yaml`
- Expected execution: 36 sequential trials on GPU 0.
- Fixed: no augmentation, full natural data, square-root inverse-weighted CE,
  batch 64, 35 epochs, scheduler patience 5, seed 42.
- Sweep objective: `best_holdout_css` (best V1 CSS over epochs).
- Search ranges:
  - backbone LR: log-uniform 2e-6 to 8e-6;
  - classifier LR: log-uniform 1e-5 to 5e-5;
  - weight decay: log-uniform .08 to .30;
  - dropout: uniform .05 to .30.

### B. Augmentation sweep (SEPARATE ABLATION)

- W&B sweep ID: `r5krdbo4`
- File: `sweeps/noaa_stage1_dec7_augmentation_bayesian.yaml`
- Expected execution: 24 sequential trials on GPU 1.
- Fixed: `fl_expand_hflip_rot5`, original-data fixed FL weight 1.8539918323,
  batch 64, seed 42.
- It runs 24 epochs, approximately matching the optimizer-step budget of 35
  non-augmented epochs because augmentation produces 45,061 samples/epoch.
- Search ranges:
  - backbone LR: log-uniform 1e-6 to 5e-6;
  - classifier LR: log-uniform 6e-6 to 3e-5;
  - weight decay: log-uniform .15 to .40;
  - dropout: uniform .20 to .50.

### Sweep interpretation procedure

1. Do not choose using test metrics.
2. For each sweep, rank trials by `best_holdout_css` (V1 only).
3. Inspect leading runs' train CSS, V1 loss, recall, FPR, and train--V1 CSS
   gap. A high V1 CSS with an all-NF-like recall is not acceptable.
4. Compare the strongest augmentation trial against the strongest no-aug trial.
   Include augmentation in the final Stage-1 recipe only if it improves or
   reproducibly matches V1 while not causing a much worse gap/FPR.
5. Take the five leading configurations from the winning recipe and run three
   random seeds per configuration. Select the stable configuration based on
   V1 mean and standard deviation, not a single lucky seed.
6. Only after the Stage-1 configuration/checkpoint is frozen should it become
   the Stage-1 EWC anchor for revised-split Stage 2.

## 10. Checkpoint policy

Current `train.py` writes:

- `stage1_best_holdout.pt`: strict maximum V1 CSS checkpoint;
- `stage1_selected_mature.pt`: best V1 CSS satisfying the current mature rule;
- `stage1_last.pt`: final epoch checkpoint;
- `epoch_metrics.csv`, `final_metrics.csv`, config, logs, and W&B curves.

The current config's mature rule (`epoch >= 5` and `train CSS >= .90`) is too
strict for the newly revised data: it selects deeply fitted later epochs, while
the best observed V1 values occur around train CSS .5--.6. Do not use the
mature checkpoint as the automatic winner in this Stage-1 sweep. Use strict
best V1 for sweep ranking; revisit a pre-registered mature rule after seeing
the sweep distribution (a train-CSS floor around .55--.60 is more plausible).

## 11. Next work after Stage-1 sweeps

1. Pull results from Nova and analyze both sweeps.
2. Choose whether no augmentation or FL augmentation wins on V1 honestly.
3. Launch 3-seed confirmations for the top five hyperparameter configurations
   of the selected recipe.
4. Freeze the final revised-split Stage-1 checkpoint and calculate its Stage-1
   Fisher matrix correctly from Stage1_train batches.
5. Rebuild Stage-1 replay buffer if replay is used later. Prefer temporally
   thinned data; do not use augmented copies in replay.
6. Redo Stage 2 on revised partitions with clear baselines:
   zero-shot Stage1, naive sequential fine-tuning, EWC-only, replay-only,
   EWC+replay, and offline joint-training upper bound.
7. In Stage 2 and Stage 3, log individual historical/current holdout metrics,
   macro metrics, recall, FPR, AUC, HSS, TSS, CSS, and training curves. Avoid
   selecting solely from a pooled score dominated by earlier/larger splits.
8. After Stage 3 method/checkpoint is frozen, calibrate one final classification
   threshold using an allowed validation protocol, then evaluate the final test
   once.

## 12. Key run names and paths

- Current best revised-split pilot:
  `phase2_stage1_full_ft_20261207_201203_dec7_stage1_high_lr_sqrt_wd02_drop03`
- Augmentation matched control:
  `phase2_stage1_full_ft_20261207_220050_dec7_stage1_aug_matched_control`
- Current Stage-1 result root:
  `results_phase2/stage1_full_ft/`
- Revised CSV root:
  `data_labeling/data_labels/continual_stages_dec7_revised/`
- Main sweep YAML:
  `sweeps/noaa_stage1_dec7_bayesian.yaml`
- Augmentation sweep YAML:
  `sweeps/noaa_stage1_dec7_augmentation_bayesian.yaml`

## 13. Current concise conclusion

The new Stage-1 task is substantially harder and is not directly comparable to
the old Stage-1 score because V1 is farther into the future and has a very
different flare prevalence. The model can learn Stage1_train, but chronological
generalization is the limiting problem. Current evidence favors no augmentation,
square-root class weighting, a backbone LR near 5e-6, classifier LR near 3e-5,
weight decay near .2, and dropout near .3. The active no-augmentation and
augmentation sweeps will test this conclusion systematically before Stage 2 is
restarted on the revised protocol.
