# Data layout

- `raw/unsw/` — UNSW-NB15 CSVs (`UNSW-NB15_1.csv` … `UNSW-NB15_4.csv`, optionally `UNSW-NB15_testing-set.csv`). Train on the files that include `attack_cat` for per-class claims.
- `raw/cicids/` — CICIDS2017 `*_ISCX.csv` files.
- `synthetic/` — generated smoke-test flows. Never report metrics from this directory.
- `processed/` — reserved for derived artifacts.

Files in `raw/` and `processed/` are gitignored. Place datasets there yourself; the loaders map native columns onto the canonical schema in `src/shadowtrace/data/schema.py`.
