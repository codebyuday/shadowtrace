"""Certificate transparency lookup via crt.sh (no API key required)."""
from __future__ import annotations

import requests

from .base import ToolResult, normalize_target


def certificate_transparency(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    value = normalize_target(target, allow_private)
    url = f"https://crt.sh/?q=%25{value}&output=json"
    try:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": "ShadowTrace/0.1"})
        response.raise_for_status()
        entries = response.json()
    except Exception as exc:
        return ToolResult("certificate_transparency", value, False, f"crt.sh lookup failed: {type(exc).__name__}", {"url": url})

    names: set[str] = set()
    issuers: set[str] = set()
    for entry in entries if isinstance(entries, list) else []:
        for name in str(entry.get("name_value", "")).splitlines():
            names.add(name.strip().lower())
        issuer = str(entry.get("issuer_name", "")).strip()
        if issuer:
            issuers.add(issuer[:120])
    wildcard = [name for name in names if name.startswith("*.")]
    data = {
        "url": url,
        "certificate_count": len(entries) if isinstance(entries, list) else 0,
        "unique_names": len(names),
        "wildcard_names": wildcard[:20],
        "sample_names": sorted(names)[:20],
        "issuers": sorted(issuers)[:10],
    }
    summary = f"Found {data['certificate_count']} certificate record(s) and {len(names)} unique name(s) for {value}"
    evidence = [f"observed names: {', '.join(sorted(names)[:5])}"] if names else []
    return ToolResult("certificate_transparency", value, bool(entries), summary, data, evidence)
