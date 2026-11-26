"""Shared tool result type and target validation."""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

HOSTNAME_RE = re.compile(r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.[A-Za-z]{2,}$")


@dataclass
class ToolResult:
    tool: str
    target: str
    ok: bool
    summary: str
    data: dict = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tool": self.tool,
            "target": self.target,
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "evidence": self.evidence,
        }


def normalize_target(target: str, allow_private: bool = False) -> str:
    """Reduce a URL/IP/domain input to a host and refuse private targets by default."""
    value = str(target).strip()
    if "://" in value:
        value = urlparse(value).hostname or value
    value = value.split("/")[0].strip().rstrip(".")
    if value.count(":") == 1:  # host:port, not an IPv6 literal
        value = value.split(":")[0]
    if not value:
        raise ValueError("Empty target")

    try:
        address = ipaddress.ip_address(value)
        if not allow_private and (address.is_private or address.is_loopback or address.is_link_local or address.is_reserved):
            raise ValueError(f"Refusing private or reserved IP address: {value}")
        return value
    except ValueError as exc:
        if "Refusing" in str(exc):
            raise
        # Not an IP literal: validate as a hostname.
        if not HOSTNAME_RE.match(value):
            raise ValueError(f"Invalid domain/IP target: {value}") from exc
        lowered = value.lower()
        if not allow_private and (lowered == "localhost" or lowered.endswith((".local", ".internal", ".test"))):
            raise ValueError(f"Refusing internal hostname: {value}")
        return lowered
