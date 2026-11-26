"""Loaders that map UNSW-NB15 and CICIDS2017 native columns onto the canonical schema."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW_DIR, SYNTHETIC_DIR
from .schema import FEATURES, normalize_label, protocol_code
from .synthetic import generate_synthetic_flows

# Native UNSW-NB15 distributions use different capitalisation and, in some
# releases, shorter column names. Accept both. Flag counts are NOT available in
# UNSW-NB15 (synack/ackdat are handshake RTTs), so they stay zero-filled.
UNSW_COLUMNS: dict[str, list[str]] = {
    "duration": ["dur"],
    "src_bytes": ["sbytes"],
    "dst_bytes": ["dbytes"],
    "src_packets": ["Spkts", "spkts"],
    "dst_packets": ["Dpkts", "dpkts"],
    "src_port": ["sport"],
    "dst_port": ["dsport"],
    "protocol": ["proto", "Protocol"],
    "src_ttl": ["sttl"],
    "dst_ttl": ["dttl"],
    "src_window": ["swin"],
    "dst_window": ["dwin"],
    "mean_pkt_size": ["smeansz", "smean"],
    "flow_bytes_per_sec": ["Sload", "sload", "rate"],
    "srcip": ["srcip", "Source IP"],
}

CICIDS_COLUMNS: dict[str, str] = {
    "duration": "Flow Duration",
    "src_bytes": "Total Length of Fwd Packets",
    "dst_bytes": "Total Length of Bwd Packets",
    "src_packets": "Total Fwd Packets",
    "dst_packets": "Total Backward Packets",
    "src_port": "Source Port",
    "dst_port": "Destination Port",
    "protocol": "Protocol",
    "src_window": "Init_Win_bytes_forward",
    "dst_window": "Init_Win_bytes_backward",
    "mean_pkt_size": "Average Packet Size",
    "flow_bytes_per_sec": "Flow Bytes/s",
    "flow_pkts_per_sec": "Flow Packets/s",
    "syn_count": "SYN Flag Count",
    "ack_count": "ACK Flag Count",
    "fin_count": "FWD Flag Count",
    "rst_count": "RST Flag Count",
    "psh_count": "PSH Flag Count",
    "srcip": "Source IP",
}


@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    dataset: str
    source: str
    is_real: bool
    notes: list[str] = field(default_factory=list)


def _read_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="latin-1", low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def _pick_column(frame: pd.DataFrame, names: list[str] | str) -> str | None:
    candidates = [names] if isinstance(names, str) else names
    for name in candidates:
        if name in frame.columns:
            return name
    return None


def _map_columns(frame: pd.DataFrame, mapping: dict, dataset: str, source: str) -> LoadedDataset:
    notes: list[str] = []
    out = pd.DataFrame(index=frame.index)
    protocol_native: str | None = None
    for canonical, aliases in mapping.items():
        native = _pick_column(frame, aliases)
        if native is not None:
            out[canonical] = frame[native]
            if canonical == "protocol":
                protocol_native = native
        elif canonical == "srcip":
            out[canonical] = "unknown"
            notes.append("source IP not present; falling back to stratified row split")
        else:
            out[canonical] = 0.0
            if canonical not in {"src_ttl", "dst_ttl", "syn_count", "ack_count", "fin_count", "rst_count", "psh_count"}:
                notes.append(f"{aliases[0] if isinstance(aliases, list) else aliases} missing; filled with 0")

    # Protocol names (UNSW) and numeric protocol IDs (CICIDS) both land here.
    out["protocol"] = frame[protocol_native].map(protocol_code) if protocol_native else 0.0

    if "flow_pkts_per_sec" not in mapping:
        duration = pd.to_numeric(out["duration"], errors="coerce").replace(0, np.nan)
        packets = pd.to_numeric(out["src_packets"], errors="coerce") + pd.to_numeric(
            out["dst_packets"], errors="coerce"
        )
        out["flow_pkts_per_sec"] = (packets / duration).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    for feature in FEATURES:
        if feature not in out.columns:
            out[feature] = 0.0
        out[feature] = pd.to_numeric(out[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if dataset == "unsw":
        label_column = "attack_cat"
        time_columns = ["Stime", "Ltime"]
    else:
        label_column = "Label"
        time_columns = ["Timestamp"]

    if label_column not in frame.columns:
        raise ValueError(f"{source}: expected label column '{label_column}'")
    out["label"] = frame[label_column].map(lambda value: normalize_label(value, dataset))
    out["srcip"] = out["srcip"].astype(str).replace({"nan": "unknown", "None": "unknown"})

    if all(column in frame.columns for column in time_columns):
        timestamps = pd.to_datetime(frame[time_columns[0]], unit="s", errors="coerce")
        out["timestamp"] = timestamps
    else:
        out["timestamp"] = pd.NaT

    out["dataset"] = dataset
    out = out[FEATURES + ["label", "srcip", "timestamp", "dataset"]].dropna(subset=["label"])
    notes.append(f"mapped {len(frame)} rows from {source}")
    return LoadedDataset(out, dataset, str(source), True, notes)


def load_synthetic(path: Path | None = None, seed: int = 42) -> LoadedDataset:
    source = path or SYNTHETIC_DIR / "synthetic_flows.csv"
    if source.exists():
        frame = _read_csv(source)
        if "label" in frame.columns and all(feature in frame.columns for feature in FEATURES):
            frame["srcip"] = frame.get("srcip", pd.Series("198.51.100.1", index=frame.index)).astype(str)
            frame["timestamp"] = pd.to_datetime(frame.get("timestamp"), errors="coerce")
            frame["dataset"] = "synthetic"
            return LoadedDataset(frame, "synthetic", str(source), False, ["Synthetic data: not reportable"])
    frame = generate_synthetic_flows(seed=seed)
    return LoadedDataset(frame, "synthetic", "generated in memory", False, ["Synthetic data: not reportable"])


def load_unsw(paths: list[Path] | None = None) -> LoadedDataset:
    sources = paths or sorted((RAW_DIR / "unsw").glob("*.csv"))
    if not sources:
        raise FileNotFoundError(f"No UNSW-NB15 CSV files found in {RAW_DIR / 'unsw'}")
    frames = [_read_csv(path) for path in sources]
    frame = pd.concat(frames, ignore_index=True)
    # UNSW-NB15 training files carry attack_cat; the provided test file uses Label.
    if "attack_cat" not in frame.columns and "Label" in frame.columns:
        binary = frame["Label"].astype(str).str.strip().str.lower()
        frame["attack_cat"] = np.where(binary.isin({"1", "attack", "anomaly"}), "generic", "normal")
    return _map_columns(frame, UNSW_COLUMNS, "unsw", ", ".join(str(path) for path in sources))


def load_cicids(paths: list[Path] | None = None) -> LoadedDataset:
    sources = paths or sorted((RAW_DIR / "cicids").glob("*.csv"))
    if not sources:
        raise FileNotFoundError(f"No CICIDS2017 CSV files found in {RAW_DIR / 'cicids'}")
    frame = pd.concat([_read_csv(path) for path in sources], ignore_index=True)
    return _map_columns(frame, CICIDS_COLUMNS, "cicids", ", ".join(str(path) for path in sources))


def load_dataset(name: str, paths: list[Path] | None = None, seed: int = 42) -> LoadedDataset:
    name = name.lower().strip()
    if name in {"synthetic", "demo", "smoke"}:
        return load_synthetic(seed=seed)
    if name in {"unsw", "unsw-nb15", "unsw_nb15"}:
        return load_unsw(paths)
    if name in {"cicids", "cicids2017"}:
        return load_cicids(paths)
    raise ValueError(f"Unknown dataset '{name}'. Choose synthetic, unsw, or cicids.")
