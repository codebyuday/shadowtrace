"""DNS record lookup (no API key required)."""
from __future__ import annotations

import dns.resolver
import dns.reversename

from .base import ToolResult, normalize_target

RECORD_TYPES = ("A", "AAAA", "MX", "NS", "TXT")


def dns_lookup(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    value = normalize_target(target, allow_private)
    data: dict[str, list[str]] = {}
    errors: list[str] = []
    try:
        import ipaddress

        ipaddress.ip_address(value)
        reverse = dns.reversename.from_address(value)
        answers = dns.resolver.resolve(reverse, "PTR", lifetime=timeout)
        data["PTR"] = [str(answer).rstrip(".") for answer in answers][:10]
    except (ValueError, dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
        resolver = dns.resolver.Resolver()
        resolver.timeout = timeout
        resolver.lifetime = timeout
        for record_type in RECORD_TYPES:
            try:
                answers = resolver.resolve(value, record_type, lifetime=timeout)
                data[record_type] = [str(answer).rstrip(".") for answer in answers][:10]
            except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer, dns.resolver.NoNameservers):
                data[record_type] = []
            except Exception as exc:  # network failures are reported, not guessed
                errors.append(f"{record_type}: {type(exc).__name__}")
    except Exception as exc:
        errors.append(f"PTR: {type(exc).__name__}")

    total = sum(len(values) for values in data.values())
    summary = f"Resolved {total} DNS record(s) for {value}" + (f"; errors: {', '.join(errors)}" if errors else "")
    evidence = [f"{kind}: {', '.join(values[:3])}" for kind, values in data.items() if values]
    return ToolResult("dns_lookup", value, total > 0, summary, dict(data), evidence)
