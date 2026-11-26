"""RDAP registration lookup, a WHOIS-style source that needs no API key."""
from __future__ import annotations

import datetime as dt

import requests

from .base import ToolResult, normalize_target


def _registrar(entity: dict) -> str:
    for item in entity.get("vcardArray", [None, []])[1]:
        if item[0] == "fn" and len(item) > 3:
            return str(item[3])
    return str(entity.get("handle", ""))


def rdap_lookup(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    import ipaddress

    value = normalize_target(target, allow_private)
    is_ip = False
    try:
        ipaddress.ip_address(value)
        is_ip = True
    except ValueError:
        pass

    url = f"https://rdap.org/{'ip' if is_ip else 'domain'}/{value}"
    try:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": "ShadowTrace/0.1"})
        if response.status_code >= 400:
            return ToolResult("rdap_lookup", value, False, f"RDAP returned HTTP {response.status_code}", {"url": url})
        payload = response.json()
    except Exception as exc:
        return ToolResult("rdap_lookup", value, False, f"RDAP lookup failed: {type(exc).__name__}", {"url": url})

    registrar = ""
    for entity in payload.get("entities", []):
        if "registrar" in entity.get("roles", []):
            registrar = _registrar(entity)
            break

    data = {
        "url": url,
        "handle": payload.get("handle", ""),
        "registrar": registrar,
        "created": payload.get("events", {}).get("registration") or payload.get("registrationDate", ""),
        "updated": payload.get("events", {}).get("last changed", ""),
        "expires": payload.get("events", {}).get("expiration", ""),
        "status": payload.get("status", []),
        "nameservers": [item.get("ldhName", "") for item in payload.get("nameservers", [])],
        "country": payload.get("country", ""),
    }
    evidence = []
    if data["created"]:
        evidence.append(f"registered {data['created']}")
    if registrar:
        evidence.append(f"registrar {registrar}")
    if data["nameservers"]:
        evidence.append(f"nameservers {', '.join(data['nameservers'][:3])}")
    return ToolResult("rdap_lookup", value, True, f"RDAP data retrieved for {value}", data, evidence)
