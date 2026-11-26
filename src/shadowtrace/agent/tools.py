"""Bridge that exposes the trained IDS as an agent-callable tool."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..data.pcap import pcap_to_flows
from ..ids.pipeline import HybridIDSPipeline
from ..osint.base import ToolResult


class IDSTool:
    def __init__(self, pipeline_provider: Callable[[], HybridIDSPipeline]) -> None:
        self.pipeline_provider = pipeline_provider

    def analyze(self, path: str, **_: object) -> ToolResult:
        source = Path(path)
        if not source.exists():
            return ToolResult("ids_analyze", str(source), False, f"Traffic file not found: {source}")
        try:
            if source.suffix.lower() in {".pcap", ".pcapng", ".cap"}:
                frame = pcap_to_flows(source)
                note = "PCAP-derived features are approximate; benchmark feature mismatch applies."
            else:
                frame = pd.read_csv(source, encoding="latin-1", low_memory=False)
                frame.columns = [str(column).strip() for column in frame.columns]
                note = ""
            pipeline = self.pipeline_provider()
            result = pipeline.predict_frame(frame)
            attacks = {key: value for key, value in result.distribution.items() if key != "BENIGN" and value}
            summary = (
                f"Classified {len(result.labels)} flow(s) with the {result.dataset} model: "
                f"{result.attack_ratio:.0%} attack-like; {attacks or 'no attack classes'}"
            )
            data = result.to_dict()
            data.setdefault("notes", []).append(note) if note else None
            evidence = [f"{name}: {count} flow(s)" for name, count in attacks.items()]
            return ToolResult("ids_analyze", str(source), True, summary, data, evidence)
        except Exception as exc:
            return ToolResult("ids_analyze", str(source), False, f"IDS analysis failed: {type(exc).__name__}: {exc}")
