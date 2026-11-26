# Real-data results (reportable)

All numbers below come from **UNSW-NB15**, never synthetic data. Synthetic smoke-test results are deliberately excluded.

## Dataset and setup

- Source: public UNSW-NB15 training parquet from `mutio18/ML-based-IDS` (`data/UNSW/UNSW_NB15_training-set.parquet`), converted to CSV in `data/raw/unsw/`.
- Size: 175,341 flows, 36 native columns, mapped to 20 canonical features.
- This release uses short column names (`spkts`, `dpkts`, `smean`, `label`) and omits source IP, ports, and TTL values. Those features are zero-filled. UNSW-NB15 has no TCP flag counts (`synack`/`ackdat` are handshake RTTs, so they are not used as counts).
- Because source IP is absent, the split is **stratified-row**, not group-aware: 122,738 train / 26,301 validation / 26,302 test.
- Classes present: BENIGN, DOS, PROBE, MALWARE, EXPLOIT, OTHER. BRUTE_FORCE and BOTNET have zero support and are excluded from interpretation.
- Class imbalance handled with inverse-frequency sample weights in XGBoost and the LSTM.

## Fusion selection (validation only)

The fusion mode was chosen on validation macro-F1 before reading test results:

| Fusion | Validation macro-F1 |
| --- | ---: |
| weighted | 0.4965 |
| two_stage | 0.4675 |
| **stack (selected)** | **0.5060** |

Stacking uses a logistic-regression meta-classifier fitted on validation-time branch probabilities.

## Test-set comparison

| Model | Accuracy | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: |
| **stack** | **0.7755** | **0.5057** | **0.7935** |
| XGBoost | 0.7733 | 0.5031 | 0.7928 |
| weighted | 0.7610 | 0.4947 | 0.7774 |
| two-stage | 0.7281 | 0.4623 | 0.7384 |
| LSTM | 0.6870 | 0.4150 | 0.6914 |

## Selected model: per-class metrics (stack)

| Class | Precision | Recall | F1 | FPR | Support |
| --- | ---: | ---: | ---: | ---: | ---: |
| BENIGN | 0.9372 | 0.8720 | 0.9034 | 0.0274 | 8400 |
| DOS | 0.3328 | 0.8446 | 0.4775 | 0.1273 | 1840 |
| PROBE | 0.7895 | 0.8056 | 0.7975 | 0.0137 | 1574 |
| MALWARE | 0.1877 | 0.4390 | 0.2629 | 0.0332 | 451 |
| EXPLOIT | 0.7977 | 0.5356 | 0.6409 | 0.0566 | 7737 |
| OTHER | 0.9911 | 0.9378 | 0.9637 | 0.0026 | 6300 |

Zero-support classes BRUTE_FORCE and BOTNET have 0.0000 across all metrics.

## Confusion matrix (active classes)

Order: BENIGN, DOS, PROBE, MALWARE, EXPLOIT, OTHER. Predicted columns; actual rows.

```
           BEN   DOS  PRO  MAL  EXP  OTH
BEN      [7325,   28,   40,  213,  772,   22]
DOS      [  11, 1554,   19,   95,  161,    0]
PRO      [   2,  252, 1268,   26,   26,    0]
MAL      [   1,  216,   17,  198,   16,    3]
EXP      [ 438, 2360,  262,  505, 4144,   28]
OTH      [  39,  259,    0,   18,   76, 5908]
```

## Interpretation and limits

- The hybrid stacking model gives a small but real improvement over XGBoost alone (+0.0026 macro-F1); the LSTM branch underperforms on this release.
- High recall but low precision for DOS and MALWARE means many false positives for those classes. Do not claim strong rare-attack detection.
- The absence of source IPs, ports, and TTLs removes features that would normally help distinguish attacks. Results should not be compared directly to papers using the full 45-column UNSW-NB15 release.
- CICIDS2017 is not yet trained; no CICIDS numbers are reported.
- Agent-level metrics (tool-selection accuracy, completion rate, latency) are not yet measured.
