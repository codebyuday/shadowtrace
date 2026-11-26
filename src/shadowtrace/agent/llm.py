"""Planner interface: deterministic offline policy plus pluggable HTTP LLM adapters."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import requests

from ..config import AgentConfig

DOMAIN_RE = re.compile(r"\b(?=.{1,253}\b)(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV6_RE = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){2,}[0-9a-fA-F:.]+\b")


@dataclass
class Action:
    thought: str
    tool: str
    args: dict = field(default_factory=dict)

    @property
    def finish(self) -> bool:
        return self.tool in {"finish", "final", "report"}


def extract_target(goal: str) -> str:
    for pattern in (IPV4_RE, IPV6_RE, DOMAIN_RE):
        match = pattern.search(goal)
        if match:
            return match.group(0).rstrip(".")
    return ""


def extract_email(goal: str) -> str:
    match = EMAIL_RE.search(goal)
    return match.group(0) if match else ""


class BaseLLM:
    def decide(
        self,
        goal: str,
        history: list[dict],
        tool_specs: list[dict],
        target: str,
        traffic_path: str | None,
    ) -> Action:
        raise NotImplementedError


class OfflinePlanner(BaseLLM):
    """Rule-based ReAct policy: no API key, no hallucination, fully reproducible."""

    def decide(
        self,
        goal: str,
        history: list[dict],
        tool_specs: list[dict],
        target: str,
        traffic_path: str | None,
    ) -> Action:
        used = [step["action"]["tool"] for step in history]
        if target:
            sequence = ["dns_lookup", "rdap_lookup", "certificate_transparency", "http_headers"]
            email = extract_email(goal)
            if os.getenv("SHODAN_API_KEY", "").strip():
                sequence.append("shodan_host")
            if os.getenv("CENSYS_API_ID", "").strip() and os.getenv("CENSYS_API_SECRET", "").strip():
                sequence.append("censys_host")
            if email and os.getenv("HIBP_API_KEY", "").strip():
                sequence.append("hibp_breach")
            for name in sequence:
                if name not in used:
                    return Action(
                        thought=f"Collect {name} evidence for {target} before assessing risk.",
                        tool=name,
                        args={"target": email if name == "hibp_breach" else target},
                    )
        if traffic_path and "ids_analyze" not in used:
            return Action(
                thought="Correlate external intelligence with traffic classification.",
                tool="ids_analyze",
                args={"path": traffic_path},
            )
        return Action(
            thought="Enough tool observations collected; consolidate grounded findings.",
            tool="finish",
            args={},
        )


class HTTPLLM(BaseLLM):
    """Generic chat-completions adapter for OpenAI-compatible, Gemini, or Ollama endpoints."""

    def __init__(self, provider: str, model: str, config: AgentConfig) -> None:
        self.provider = provider
        self.model = model
        self.timeout = config.tool_timeout

    def _endpoint(self) -> tuple[str, dict]:
        if self.provider == "openai":
            key = os.getenv("OPENAI_API_KEY", "").strip()
            return "https://api.openai.com/v1/chat/completions", {"Authorization": f"Bearer {key}"}
        if self.provider == "gemini":
            key = os.getenv("GEMINI_API_KEY", "").strip()
            model = self.model or "gemini-2.0-flash"
            return (
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
                {},
            )
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        return f"{base}/api/chat", {}

    def _request_body(self, prompt: str) -> dict:
        if self.provider == "gemini":
            return {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
        if self.provider == "ollama":
            return {"model": self.model or "llama3", "messages": [{"role": "user", "content": prompt}], "stream": False}
        return {
            "model": self.model or "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }

    @staticmethod
    def _response_text(payload: dict, provider: str) -> str:
        if provider == "gemini":
            candidates = payload.get("candidates", [])
            return "".join(part.get("text", "") for part in candidates[0].get("content", {}).get("parts", [])) if candidates else ""
        if provider == "ollama":
            return payload.get("message", {}).get("content", "")
        choices = payload.get("choices", [])
        return choices[0].get("message", {}).get("content", "") if choices else ""

    @staticmethod
    def _parse_action(text: str) -> Action:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return Action(thought="LLM returned no structured action", tool="finish")
        try:
            payload = json.loads(match.group(0))
            return Action(
                thought=str(payload.get("thought", "")),
                tool=str(payload.get("tool", "finish")),
                args=payload.get("args", {}) if isinstance(payload.get("args"), dict) else {},
            )
        except json.JSONDecodeError:
            return Action(thought="LLM returned malformed JSON", tool="finish")

    def decide(
        self,
        goal: str,
        history: list[dict],
        tool_specs: list[dict],
        target: str,
        traffic_path: str | None,
    ) -> Action:
        prompt = (
            "You are ShadowTrace, an investigation planner. Choose exactly one next tool call.\n"
            "Return ONLY JSON: {\"thought\": \"...\", \"tool\": \"<name>\", \"args\": {\"target\": \"...\"}}.\n"
            "Use tool 'finish' with empty args when enough evidence exists.\n"
            f"Goal: {goal}\nTarget: {target or 'none'}\nTraffic path: {traffic_path or 'none'}\n"
            f"Available tools: {json.dumps(tool_specs)}\n"
            f"Prior observations: {json.dumps(history[-6:], default=str)}\n"
        )
        url, headers = self._endpoint()
        try:
            response = requests.post(url, headers=headers, json=self._request_body(prompt), timeout=self.timeout)
            response.raise_for_status()
            return self._parse_action(self._response_text(response.json(), self.provider))
        except Exception as exc:
            return Action(thought=f"LLM unavailable ({type(exc).__name__}); stopping safely", tool="finish")


def make_llm(config: AgentConfig | None = None) -> BaseLLM:
    config = config or AgentConfig()
    provider = config.llm_provider
    if provider == "offline":
        return OfflinePlanner()
    if provider in {"openai", "gemini", "ollama"}:
        return HTTPLLM(provider, config.llm_model, config)
    raise ValueError(f"Unknown LLM provider '{provider}'")
