# ShadowTrace

Agentic OSINT investigation with a hybrid XGBoost + LSTM intrusion detection pipeline.

**Status:** working end-to-end system. Synthetic data is used for smoke tests only. **Real-data results are available in [docs/RESULTS.md](docs/RESULTS.md)** (UNSW-NB15); CICIDS2017 is not trained yet. Do not quote synthetic smoke-test numbers.

Resume bullets, a project report section, an interview pitch, and viva Q&A are in [docs/RESUME_AND_INTERVIEW.md](docs/RESUME_AND_INTERVIEW.md).

## What is actually implemented

| Component | Implementation |
| --- | --- |
| Master agent | ReAct-style tool loop (`agent/planner.py`). Deterministic offline planner by default; OpenAI / Gemini / Ollama adapters behind env vars. |
| Grounding | Final risk score and report are computed **only** from tool observations (`agent/report.py`). The LLM selects tools; it never writes the reported facts or numbers. |
| OSINT tools | DNS records (dnspython), RDAP registration data, crt.sh certificate transparency, HTTP header inspection. Shodan, Censys and HIBP are wired but dormant until API keys are set. Private/internal targets are refused by default. |
| IDS tabular branch | XGBoost multi-class classifier with inverse-frequency sample weights over 20 canonical flow features. |
| IDS sequence branch | PyTorch LSTM over left-padded windows of consecutive flows from the same source host, with masked last-valid-step pooling and class-weighted loss. |
| Fusion | Weighted average (default), two-stage (XGBoost unless low confidence, then LSTM), and stacking with a logistic-regression meta-classifier fitted on **validation** probabilities only. |
| Explanations | XGBoost gain importances + model-agnostic perturbation importance (drop in fused confidence when a feature is zeroed). |
| Evaluation | Accuracy, macro/weighted F1, per-class precision/recall/F1/FPR, confusion matrix, and a XGBoost vs LSTM vs hybrid comparison table. `assert_reportable()` blocks synthetic metrics from being printed as results. |
| Interfaces | Streamlit dashboard and CLI. SQLite case memory. |
| Data | Synthetic generator for smoke tests; UNSW-NB15 and CICIDS2017 loaders that map native columns onto the canonical schema. Optional PCAP-to-flow conversion (approximate features). |

## Setup

Python 3.10+ (developed on 3.14.2).

```powershell
cd "D:\my music(0)\shadowtrace"
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Run the dashboard:

```powershell
.\.venv\Scripts\streamlit run src\shadowtrace\app\streamlit_app.py
```

Run CLI commands:

```powershell
.\.venv\Scripts\python -m shadowtrace.app.cli --help   # set PYTHONPATH=src
```

From the project root, set the module search path first:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python -m shadowtrace.app.cli train --dataset synthetic --rounds 10 --epochs 2
.\.venv\Scripts\python -m shadowtrace.app.cli evaluate --real-only
.\.venv\Scripts\python -m shadowtrace.app.cli investigate --goal "Investigate example.com"
.\.venv\Scripts\python -m pytest
```

## Adding real data

1. Place UNSW-NB15 CSVs in `data/raw/unsw/` (`UNSW-NB15_1.csv` … `UNSW-NB15_4.csv`, and/or `UNSW-NB15_testing-set.csv`).
2. Place CICIDS2017 CSVs in `data/raw/cicids/` (the `*_ISCX.csv` files).
3. Train:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python -m shadowtrace.app.cli train --dataset unsw --fusion stack
```

The loader maps native columns to `FEATURES` in `data/schema.py`, normalises labels to the eight canonical classes, fills genuinely absent columns with zero, and records which columns were missing in `LoadedDataset.notes`. Review those notes before trusting a metric.

Some UNSW-NB15 distributions use short column names (`spkts`, `dpkts`, `smean`, `label`) and omit source IP, ports, and TTL fields; both naming conventions are supported. UNSW-NB15 does not contain TCP flag counts (`synack`/`ackdat` are handshake RTTs, not counts), so those features are zero-filled for that dataset.

**Reporting rule:** metrics are only reportable when `evaluation["is_real"]` is true. The CLI `--real-only` flag and `assert_reportable()` enforce this.

## Evaluation protocol

- Group-aware split by source IP when possible (reduces host-level leakage), with stratified row split as fallback. `split_kind` in the evaluation output says which was used.
- Class imbalance handled with inverse-frequency sample weights (no SMOTE dependency).
- The stacking meta-classifier is fitted on validation-time branch probabilities; the test set is untouched until final evaluation.
- Compare `xgboost`, `lstm`, `weighted`, `two_stage`, and `stack` on the same test split before claiming the hybrid helps.

## Known limitations

- Benchmark datasets are old and may not reflect modern encrypted traffic.
- PCAP-derived features are approximate and do not exactly match benchmark CSV features; treat those verdicts as indicative.
- UNSW-NB15's supplied test file often uses binary `Label`; mapping it to attack categories produces a coarse `GENERIC`/`OTHER` fallback. Prefer the training files with `attack_cat` for per-class claims.
- The offline planner is deterministic and narrow; LLM adapters can fail safely but may choose inefficient tool sequences.
- OSINT collection is subject to legal and terms-of-service limits. No key-based tool runs without credentials, and private target lookup is disabled by default.

## Layout

```
src/shadowtrace/
  agent/        planner, LLM adapters, IDS tool bridge, grounded report, SQLite memory
  app/          CLI and Streamlit dashboard
  data/         schema, loaders, synthetic generator, preprocessing, PCAP conversion
  evaluation/   metrics and the reportability guard
  ids/          XGBoost branch, LSTM branch, fusion, explanations, pipeline
  osint/        DNS, RDAP, crt.sh, HTTP headers, optional key-gated tools, registry
tests/          synthetic smoke tests
```
