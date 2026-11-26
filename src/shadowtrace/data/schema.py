"""Canonical feature schema shared by all datasets and models."""
from __future__ import annotations

import re

# Features the models see. Every loader maps its native columns onto these names.
FEATURES: list[str] = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "src_packets",
    "dst_packets",
    "src_port",
    "dst_port",
    "protocol",
    "src_ttl",
    "dst_ttl",
    "src_window",
    "dst_window",
    "mean_pkt_size",
    "flow_bytes_per_sec",
    "flow_pkts_per_sec",
    "syn_count",
    "ack_count",
    "fin_count",
    "rst_count",
    "psh_count",
]

CLASSES: list[str] = [
    "BENIGN",
    "DOS",
    "PROBE",
    "BRUTE_FORCE",
    "BOTNET",
    "MALWARE",
    "EXPLOIT",
    "OTHER",
]

# UNSW-NB15 attack_cat values -> canonical classes.
UNSW_LABEL_MAP: dict[str, str] = {
    "normal": "BENIGN",
    "dos": "DOS",
    "probe": "PROBE",
    "reconnaissance": "PROBE",
    "exploits": "EXPLOIT",
    "fuzzers": "EXPLOIT",
    "analysis": "OTHER",
    "generic": "OTHER",
    "backdoor": "MALWARE",
    "shellcode": "MALWARE",
    "worms": "MALWARE",
}

# CICIDS2017 Label values -> canonical classes (prefix matching, longest first).
CICIDS_LABEL_PATTERNS: list[tuple[str, str]] = [
    ("ssh-patator", "BRUTE_FORCE"),
    ("ftp-patator", "BRUTE_FORCE"),
    ("dos slowhttptest", "DOS"),
    ("dos slowloris", "DOS"),
    ("dos goldeneye", "DOS"),
    ("dos hulk", "DOS"),
    ("heartbleed", "DOS"),
    ("web attack", "EXPLOIT"),
    ("infiltration", "OTHER"),
    ("portscan", "PROBE"),
    ("bot", "BOTNET"),
    ("benign", "BENIGN"),
]

PROTOCOL_CODES = {"tcp": 6, "udp": 17, "icmp": 1, "arp": 2, "igmp": 2}


def protocol_code(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if text in PROTOCOL_CODES:
        return float(PROTOCOL_CODES[text])
    try:
        return float(text)
    except ValueError:
        return 0.0


def normalize_label(value: object, dataset: str) -> str:
    text = str(value).strip().lower()
    if dataset == "unsw":
        return UNSW_LABEL_MAP.get(text, "OTHER")
    if dataset == "cicids":
        if text in {"benign", "normal"}:
            return "BENIGN"
        for pattern, label in CICIDS_LABEL_PATTERNS:
            if pattern in text:
                return label
        return "OTHER"
    if text.upper() in CLASSES:
        return text.upper()
    return "OTHER"


def safe_target_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()
