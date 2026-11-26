"""Passive-ish HTTP response header inspection (no API key required)."""
from __future__ import annotations

import requests

from .base import ToolResult, normalize_target


def http_headers(target: str, timeout: float = 10.0, allow_private: bool = False) -> ToolResult:
    value = normalize_target(target, allow_private)
    url = f"https://{value}"
    try:
        response = requests.get(url, timeout=timeout, allow_redirects=True, stream=True, headers={"User-Agent": "ShadowTrace/0.1"})
        headers = {key.lower(): val for key, val in response.headers.items()}
        data = {
            "url": url,
            "final_url": response.url,
            "status_code": response.status_code,
            "server": headers.get("server", ""),
            "powered_by": headers.get("x-powered-by", ""),
            "content_type": headers.get("content-type", ""),
            "redirect_count": len(response.history),
            "security_headers": {
                key: headers.get(key, "") for key in ("strict-transport-security", "content-security-policy", "x-frame-options")
            },
        }
        response.close()
        evidence = [f"HTTP {response.status_code} from {response.url}"]
        if data["server"]:
            evidence.append(f"server header: {data['server']}")
        return ToolResult("http_headers", value, True, f"HTTP {response.status_code} observed for {value}", data, evidence)
    except Exception as exc:
        return ToolResult("http_headers", value, False, f"HTTP probe failed: {type(exc).__name__}", {"url": url})
