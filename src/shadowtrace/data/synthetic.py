"""Deterministic synthetic flow generator.

This exists only to smoke-test the pipeline. Metrics computed on it are explicitly
non-reportable; see evaluation/metrics.py and agent/report.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SYNTHETIC_DIR, ensure_dirs
from .schema import CLASSES, FEATURES

PROPORTIONS: dict[str, float] = {
    "BENIGN": 0.58,
    "DOS": 0.13,
    "PROBE": 0.10,
    "BRUTE_FORCE": 0.07,
    "BOTNET": 0.04,
    "MALWARE": 0.03,
    "EXPLOIT": 0.03,
    "OTHER": 0.02,
}


def _profiles(rng: np.random.Generator, n: int, label: str) -> pd.DataFrame:
    """Sample per-class feature clusters with deliberately different signatures."""
    logn = lambda mean, sigma: rng.lognormal(mean, sigma, n)
    normal = lambda mean, sigma: rng.normal(mean, sigma, n)
    data: dict[str, np.ndarray] = {name: np.zeros(n, dtype=float) for name in FEATURES}

    if label == "BENIGN":
        data["duration"] = logn(1.2, 0.8)
        data["src_bytes"] = logn(6.5, 1.0)
        data["dst_bytes"] = logn(7.0, 1.0)
        data["src_packets"] = logn(2.5, 0.7)
        data["dst_packets"] = logn(2.6, 0.7)
        data["dst_port"] = rng.choice([80, 443, 53, 22], n)
        data["protocol"] = rng.choice([6, 17], n)
        data["src_ttl"] = rng.choice([64, 128], n)
        data["dst_ttl"] = rng.choice([64, 128], n)
    elif label == "DOS":
        data["duration"] = logn(-1.0, 0.5)
        data["src_bytes"] = logn(9.0, 0.6)
        data["dst_bytes"] = logn(4.0, 0.8)
        data["src_packets"] = logn(5.5, 0.6)
        data["dst_packets"] = logn(1.0, 0.6)
        data["dst_port"] = rng.choice([80, 443], n)
        data["protocol"] = 6
        data["syn_count"] = rng.poisson(4, n)
        data["flow_pkts_per_sec"] = logn(6.0, 0.5)
    elif label == "PROBE":
        data["duration"] = logn(-0.5, 0.7)
        data["src_bytes"] = logn(4.5, 0.5)
        data["dst_bytes"] = logn(4.0, 0.5)
        data["src_packets"] = rng.poisson(2, n)
        data["dst_packets"] = rng.poisson(1, n)
        data["dst_port"] = rng.integers(1, 65535, n)
        data["protocol"] = rng.choice([6, 17], n)
        data["syn_count"] = rng.poisson(3, n)
        data["rst_count"] = rng.poisson(2, n)
    elif label == "BRUTE_FORCE":
        data["duration"] = logn(2.5, 0.6)
        data["src_bytes"] = logn(5.5, 0.4)
        data["dst_bytes"] = logn(5.0, 0.4)
        data["src_packets"] = rng.poisson(8, n)
        data["dst_packets"] = rng.poisson(7, n)
        data["dst_port"] = rng.choice([22, 21, 3389], n)
        data["protocol"] = 6
        data["syn_count"] = rng.poisson(6, n)
        data["ack_count"] = rng.poisson(6, n)
    elif label == "BOTNET":
        # Low-and-slow periodic beaconing: the temporal branch's target pattern.
        data["duration"] = logn(0.2, 0.3)
        data["src_bytes"] = logn(5.0, 0.2)
        data["dst_bytes"] = logn(5.2, 0.2)
        data["src_packets"] = rng.poisson(3, n)
        data["dst_packets"] = rng.poisson(3, n)
        data["dst_port"] = rng.choice([443, 8080], n)
        data["protocol"] = 6
        data["flow_pkts_per_sec"] = logn(-1.5, 0.2)
        data["ack_count"] = rng.poisson(3, n)
    elif label == "MALWARE":
        data["src_bytes"] = logn(8.0, 0.8)
        data["dst_bytes"] = logn(5.0, 0.9)
        data["src_packets"] = logn(4.0, 0.7)
        data["dst_packets"] = logn(2.0, 0.7)
        data["dst_port"] = rng.choice([443, 25, 53], n)
        data["protocol"] = rng.choice([6, 17], n)
        data["src_ttl"] = rng.choice([45, 57, 64], n)
    elif label == "EXPLOIT":
        data["duration"] = logn(0.5, 0.6)
        data["src_bytes"] = logn(8.5, 0.7)
        data["dst_bytes"] = logn(6.0, 0.7)
        data["src_packets"] = logn(3.5, 0.6)
        data["dst_packets"] = logn(2.5, 0.6)
        data["dst_port"] = rng.choice([80, 443, 445, 1433], n)
        data["protocol"] = 6
        data["psh_count"] = rng.poisson(4, n)
    else:  # OTHER: heterogeneous low-signal flows
        data["duration"] = logn(0.8, 1.2)
        data["src_bytes"] = logn(6.0, 1.5)
        data["dst_bytes"] = logn(5.5, 1.5)
        data["src_packets"] = logn(2.0, 1.0)
        data["dst_packets"] = logn(2.0, 1.0)
        data["dst_port"] = rng.integers(1, 65535, n)
        data["protocol"] = rng.choice([6, 17, 1], n)

    data["src_port"] = rng.integers(1024, 65535, n)
    data["src_window"] = rng.choice([0, 512, 1024, 8192], n)
    data["dst_window"] = rng.choice([0, 512, 1024, 8192], n)
    data["mean_pkt_size"] = np.clip((data["src_bytes"] + data["dst_bytes"]) / np.maximum(data["src_packets"] + data["dst_packets"], 1), 20, 1500)
    data["flow_bytes_per_sec"] = np.clip((data["src_bytes"] + data["dst_bytes"]) / np.maximum(data["duration"], 0.01), 0, 1e8)
    data["flow_pkts_per_sec"] = np.where(
        data["flow_pkts_per_sec"] > 0,
        data["flow_pkts_per_sec"],
        (data["src_packets"] + data["dst_packets"]) / np.maximum(data["duration"], 0.01),
    )
    data["syn_count"] = data["syn_count"].astype(float)
    data["ack_count"] = data["ack_count"].astype(float)
    data["fin_count"] = np.where(data["protocol"] == 6, rng.poisson(1, n), 0).astype(float)
    data["rst_count"] = data["rst_count"].astype(float)
    data["psh_count"] = data["psh_count"].astype(float)

    frame = pd.DataFrame(data, columns=FEATURES)
    # Clamp implausible values so the smoke test resembles cleaned real data.
    for column in FEATURES:
        frame[column] = frame[column].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e9, 1e9)
    return frame


def generate_synthetic_flows(n_flows: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for label, proportion in PROPORTIONS.items():
        count = max(20, int(n_flows * proportion))
        frame = _profiles(rng, count, label)
        frame["label"] = label
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n_hosts = max(40, n_flows // 80)
    frame["srcip"] = [f"198.51.100.{1 + (i % n_hosts)}" for i in range(len(frame))]
    frame["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(len(frame)), unit="s")
    frame["dataset"] = "synthetic"
    return frame


def save_synthetic_flows(n_flows: int = 6000, seed: int = 42) -> pd.DataFrame:
    ensure_dirs()
    path = SYNTHETIC_DIR / "synthetic_flows.csv"
    frame = generate_synthetic_flows(n_flows, seed)
    frame.to_csv(path, index=False)
    return frame
