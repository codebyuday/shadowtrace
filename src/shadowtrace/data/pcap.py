"""Best-effort PCAP-to-flow conversion for traffic analysis.

PCAP-derived features are approximate and do not perfectly match CSV benchmark
features. The report flags this domain mismatch explicitly.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from .schema import FEATURES, protocol_code


def pcap_to_flows(path: str | Path, max_packets: int = 50000) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    try:
        from scapy.all import IP, TCP, UDP, PcapReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scapy is required for PCAP analysis") from exc

    aggregates: dict[tuple, dict] = defaultdict(
        lambda: {
            "packets": 0,
            "bytes": 0,
            "first": None,
            "last": None,
            "syn": 0,
            "ack": 0,
            "fin": 0,
            "rst": 0,
            "psh": 0,
            "ttl": 0,
            "window": 0,
        }
    )
    count = 0
    with PcapReader(str(source)) as reader:
        for packet in reader:
            if count >= max_packets:
                break
            if IP not in packet:
                continue
            ip = packet[IP]
            proto = 6 if TCP in packet else 17 if UDP in packet else int(ip.proto)
            sport = int(packet.sport) if hasattr(packet, "sport") else 0
            dport = int(packet.dport) if hasattr(packet, "dport") else 0
            key = (ip.src, sport, ip.dst, dport, proto)
            entry = aggregates[key]
            timestamp = float(packet.time)
            entry["first"] = timestamp if entry["first"] is None else min(entry["first"], timestamp)
            entry["last"] = timestamp if entry["last"] is None else max(entry["last"], timestamp)
            entry["packets"] += 1
            entry["bytes"] += len(packet)
            entry["ttl"] = int(ip.ttl)
            if TCP in packet:
                flags = int(packet[TCP].flags)
                entry["syn"] += bool(flags & 0x02)
                entry["ack"] += bool(flags & 0x10)
                entry["fin"] += bool(flags & 0x01)
                entry["rst"] += bool(flags & 0x04)
                entry["psh"] += bool(flags & 0x08)
                entry["window"] = int(packet[TCP].window)
            count += 1

    rows: list[dict] = []
    for (src, sport, dst, dport, proto), entry in aggregates.items():
        duration = max(float(entry["last"] - entry["first"]), 0.001) if entry["first"] is not None else 0.001
        row = {name: 0.0 for name in FEATURES}
        row.update(
            {
                "duration": duration,
                "src_bytes": float(entry["bytes"]),
                "dst_bytes": 0.0,
                "src_packets": float(entry["packets"]),
                "dst_packets": 0.0,
                "src_port": float(sport),
                "dst_port": float(dport),
                "protocol": float(protocol_code(proto)),
                "src_ttl": float(entry["ttl"]),
                "mean_pkt_size": entry["bytes"] / max(entry["packets"], 1),
                "flow_bytes_per_sec": entry["bytes"] / duration,
                "flow_pkts_per_sec": entry["packets"] / duration,
                "src_window": float(entry["window"]),
                "syn_count": float(entry["syn"]),
                "ack_count": float(entry["ack"]),
                "fin_count": float(entry["fin"]),
                "rst_count": float(entry["rst"]),
                "psh_count": float(entry["psh"]),
            }
        )
        row["srcip"] = src
        rows.append(row)
    frame = pd.DataFrame(rows, columns=FEATURES + ["srcip"])
    frame["label"] = "UNKNOWN"
    frame["timestamp"] = pd.NaT
    frame["dataset"] = "pcap"
    return frame
