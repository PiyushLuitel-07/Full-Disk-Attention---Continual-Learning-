# Stage 3 continual-learning screening results

## Protocol

- **Starting model:** selected Stage 2 Top-1 anchor (lambda=500, Stage-1 replay=4).
- **Training:** 20 epochs; frozen BatchNorm; batch size 64; backbone LR `2e-6`; classifier LR `1.5e-5`; weight decay `0.1`; seed 42.
- **Checkpoint selection during screening:** highest direct pooled CSS on the concatenation of V1+V2+V3.
- **Diagnostics:** macro CSS is the unweighted mean of V1, V2, and V3 CSS. V1/V2 measure retention; V3 measures adaptation to the most recent training stage.
- **Test values:** logged for monitoring only. They must not be used to select the winning configuration or checkpoint.

## All screened configurations

| ID | Continual-learning method | EWC `(lambda1, lambda2)` | Replay per old stage | Best epoch | Pooled CSS | Macro CSS | V1 CSS | V2 CSS | V3 CSS | Combined recall | Combined FPR | Combined AUC | Test CSS* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | Naive fine-tuning | (0, 0) | 0 | 1 | 0.5223 | 0.3670 | 0.5511 | 0.2164 | 0.3334 | 0.7028 | 0.1509 | 0.8746 | 0.2319 |
| 02 | FL-only replay | (0, 0) | 2 | 1 | 0.3378 | 0.2258 | 0.2444 | 0.1660 | 0.2669 | 0.8215 | 0.4022 | 0.7732 | 0.1499 |
| 03 | FL-only replay | (0, 0) | 4 | 1 | 0.1078 | 0.1306 | 0.0475 | 0.1451 | 0.1992 | 0.8879 | 0.7330 | 0.6863 | 0.0800 |
| 04 | Balanced replay | (0, 0) | 2 | 7 | 0.5249 | 0.3164 | 0.5319 | 0.1393 | 0.2781 | 0.8097 | 0.2202 | 0.8628 | 0.1552 |
| 05 | Balanced replay | (0, 0) | 4 | 5 | **0.5309** | **0.3758** | **0.5684** | 0.2082 | 0.3508 | 0.7131 | **0.1512** | 0.8698 | **0.2395** |
| 06 | EWC only | (5, 10) | 0 | 1 | 0.5187 | 0.3657 | 0.5528 | 0.2081 | 0.3362 | 0.6986 | 0.1509 | 0.8737 | 0.2278 |
| 07 | EWC only | (10, 20) | 0 | 1 | 0.5158 | 0.3706 | 0.5463 | **0.2210** | 0.3444 | 0.6785 | 0.1399 | 0.8748 | 0.2349 |
| 08 | EWC only | (25, 50) | 0 | 1 | 0.5226 | 0.3652 | 0.5420 | 0.2194 | 0.3343 | 0.7038 | 0.1514 | 0.8746 | 0.2301 |
| 09 | EWC only | (50, 100) | 0 | 1 | 0.5192 | 0.3681 | 0.5459 | 0.2191 | 0.3391 | 0.6817 | 0.1394 | **0.8762** | 0.2391 |
| 10 | EWC only | (500, 500) | 0 | 1 | 0.5202 | 0.3678 | 0.5519 | 0.2129 | 0.3385 | 0.6817 | 0.1386 | 0.8761 | 0.2377 |
| 11 | EWC + FL-only replay | (10, 20) | 2 | 1 | 0.3800 | 0.2416 | 0.2940 | 0.1686 | 0.2623 | 0.8221 | 0.3603 | 0.7925 | 0.1489 |
| 12 | EWC + FL-only replay | (10, 20) | 4 | 1 | 0.1164 | 0.1321 | 0.0535 | 0.1423 | 0.2005 | 0.8824 | 0.7161 | 0.6893 | 0.0858 |
| 13 | EWC + FL-only replay | (50, 100) | 2 | 1 | 0.4183 | 0.2686 | 0.3579 | 0.1772 | 0.2708 | 0.8048 | 0.3106 | 0.8087 | 0.1602 |
| 14 | EWC + FL-only replay | (500, 500) | 2 | 1 | 0.4245 | 0.2765 | 0.3730 | 0.1837 | 0.2730 | 0.7955 | 0.2981 | 0.8112 | 0.1785 |
| 15 | EWC + balanced replay | (10, 20) | 2 | 5 | 0.5299 | 0.3727 | 0.5528 | 0.2129 | **0.3525** | 0.7215 | 0.1574 | 0.8691 | 0.2320 |
| 16 | EWC + balanced replay | (10, 20) | 4 | 8 | 0.5273 | 0.3357 | 0.5517 | 0.1443 | 0.3110 | 0.7834 | 0.2006 | 0.8621 | 0.1839 |
| 17 | EWC + balanced replay | (50, 100) | 2 | 8 | 0.5276 | 0.3491 | 0.5499 | 0.1792 | 0.3182 | 0.7502 | 0.1782 | 0.8659 | 0.1962 |
| 18 | EWC + balanced replay | (500, 500) | 2 | 7 | 0.5268 | 0.3327 | 0.5418 | 0.1773 | 0.2791 | 0.7997 | 0.2119 | 0.8669 | 0.1842 |

\*Test CSS is descriptive monitoring, not a tuning or selection metric.

## Screening conclusions

1. **Balanced replay is the strongest family.** Trial 05 is the screening winner: it has the highest pooled CSS, highest macro CSS, highest V1 retention, and highest monitored test CSS.
2. **FL-only replay is unsuitable as implemented.** It inflates recall but produces very large false-positive rates, especially with four replay samples per old stage.
3. **EWC-only does not improve on naive fine-tuning in this one-seed screen.** The EWC-only checkpoints all peak at epoch 1, indicating that their pooled selection metric values retention more than later Stage-3 adaptation.
4. **Adding EWC to balanced replay does not yet provide a clear benefit.** Trial 15 is nearly tied with Trial 05, but Trial 05 is slightly better under pooled CSS and macro CSS.
5. **Later-stage learning must be considered explicitly.** V3 CSS should be used as the adaptation objective with V1/V2 retention constraints in the final confirmation protocol, because the final chronological test follows Stage 3.

## Recommended seed-confirmation baselines

Run at least three random seeds for these five methods:

| Purpose | Trial |
|---|---|
| No continual-learning control | 01 — Naive fine-tuning |
| FL-only replay control | 02 — FL-only replay, 2 per old stage |
| Best replay-only method | 05 — Balanced replay, 4 per old stage |
| Best EWC-only method | 08 — EWC only, `(25, 50)` |
| Best combined method | 15 — EWC + balanced replay, `(10, 20)`, 2 per old stage |

For confirmation, pre-register the final checkpoint rule as: maximize V3 CSS subject to acceptable V1 and V2 retention, while reporting pooled and macro CSS as secondary summaries.
