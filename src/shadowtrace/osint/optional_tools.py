"""API-key-gated OSINT tools. They stay dormant until credentials are configured."""
from __future__ import annotations

import os

import requests

from .base import ToolResult, normalize_target


def shodan_host(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    key = os.getenv("SHODAN_API_KEY", "").strip()
    value = normalize_target(target, allow_private)
    if not key:
        return ToolResult("shodan_host", value, False, "Shodan not configured (SHODAN_API_KEY missing)")
    try:
        response = requests.get(
            f"https://api.shodan.io/shodan/host/{value}",
            params={"key": key},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        data = {
            "ports": payload.get("ports", []),
            "vulns": payload.get("vulns", []),
            "organization": payload.get("org", ""),
            "last_update": payload.get("last_update", ""),
        }
        return ToolResult("shodan_host", value, True, f"Shodan reports {len(data['ports'])} open port(s)", data, [str(data["ports"][:10])])
    except Exception as exc:
        return ToolResult("shodan_host", value, False, f"Shodan lookup failed: {type(exc).__name__}")


def censys_host(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    api_id = os.getenv("CENSYS_API_ID", "").strip()
    secret = os.getenv("CENSYS_API_SECRET", "").strip()
    value = normalize_target(target, allow_private)
    if not api_id or not secret:
        return ToolResult("censys_host", value, False, "Censys not configured (API ID/secret missing)")
    try:
        response = requests.get(
            f"https://search.censys.io/api/v2/hosts/{value}",
            auth=(api_id, secret),
            timeout=timeout,
        )
        response.raise_for_status()
        result = response.json().get("result", {})
        data = {
            "ports": [item.get("port") for item in result.get("services", [])],
            "autonomous_system": result.get("autonomous_system", {}).get("name", ""),
            "location": result.get("location", {}).get("country", ""),
        }
        return ToolResult("censys_host", value, True, f"Censys reports {len(data['ports'])} service(s)", data)
    except Exception as exc:
        return ToolResult("censys_host", value, False, f"Censys lookup failed: {type(exc).__name__}")


def hibp_breach(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    key = os.getenv("HIBP_API_KEY", "").strip()
    value = str(target).strip()
    if not key:
        return ToolResult("hibp_breach", value, False, "HIBP not configured (HIBP_API_KEY missing)")
    if "@" not in value:
        return ToolResult("hibp_breach", value, False, "HIBP expects an email address")
    try:
        response = requests.get(
            f"https://haveibeenpwned.com/api/v3/breachedaccount/{value}",
            params={"truncateResponse": "true"},
            headers={"User-Agent": "ShadowTrace/0.1", "hibp-api-key": key},
            timeout=timeout,
        )
        if response.status_code == 404:
            return ToolResult("hibp_breach", value, True, "No breach records found", {"breaches": []})
        response.raise_for_status()
        breaches = [item.get("Name", "") for item in response.json()]
        return ToolResult("hibp_breach", value, True, f"{len(breaches)} breach record(s) found", {"breaches": breaches}, breaches[:10])
    except Exception as exc:
        return ToolResult("hibp_breach", value, False, f"HIBP lookup failed: {type(exc).__name__}")
