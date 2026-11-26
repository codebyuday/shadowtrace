"""Registry of callable OSINT tools with uniform error handling."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..config import AgentConfig
from .base import ToolResult
from .ct_tools import certificate_transparency
from .dns_tools import dns_lookup
from .http_tools import http_headers
from .optional_tools import censys_host, hibp_breach, shodan_host
from .rdap_tools import rdap_lookup

ToolFunction = Callable[..., ToolResult]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: ToolFunction
    requires_key: bool = False


class ToolRegistry:
    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self._tools: dict[str, Tool] = {}
        self.register(
            Tool("dns_lookup", "Resolve A, AAAA, MX, NS and TXT records for a domain, or PTR for an IP.", {"target": "domain or IP"}, dns_lookup)
        )
        self.register(
            Tool("rdap_lookup", "Registration data (registrar, dates, nameservers) for a domain or IP.", {"target": "domain or IP"}, rdap_lookup)
        )
        self.register(
            Tool("certificate_transparency", "Certificate transparency entries from crt.sh for a domain.", {"target": "domain"}, certificate_transparency)
        )
        self.register(
            Tool("http_headers", "Inspect HTTP response headers and redirects for a host.", {"target": "domain"}, http_headers)
        )
        self.register(Tool("shodan_host", "Host ports, tags and vulnerabilities from Shodan.", {"target": "IP"}, shodan_host, True))
        self.register(Tool("censys_host", "Host services and ASN from Censys.", {"target": "IP"}, censys_host, True))
        self.register(Tool("hibp_breach", "Known breach records for an email address.", {"target": "email"}, hibp_breach, True))

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def call(self, name: str, **kwargs) -> ToolResult:
        tool = self.get(name)
        arguments = dict(kwargs)
        arguments.setdefault("timeout", self.config.tool_timeout)
        arguments.setdefault("allow_private", self.config.allow_private_targets)
        try:
            return tool.fn(**arguments)
        except Exception as exc:
            return ToolResult(name, str(arguments.get("target", "")), False, f"Tool error: {type(exc).__name__}: {exc}")

    def specs(self) -> list[dict]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
                "requires_key": tool.requires_key,
            }
            for tool in self._tools.values()
        ]
