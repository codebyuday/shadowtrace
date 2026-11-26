"""Deterministic, tool-grounded threat report builder.

The final assessment is computed from tool observations only. Even when an LLM
selects the tools, it never writes the numbers or claims in the final report.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _date_age_days(value: str) -> float | None:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - parsed).total_seconds() / 86400


def build_report(goal: str, steps: list[dict]) -> dict:
    observations = [step["observation"] for step in steps if isinstance(step.get("observation"), dict)]
    successful = [item for item in observations if item.get("ok")]
    target = ""
    for step in steps:
        args = step.get("action", {}).get("args", {})
        if args.get("target"):
            target = str(args["target"])
            break

    risk = 0
    factors: list[dict] = []
    findings: list[dict] = []
    evidence: list[str] = []
    caveats: list[str] = []
    ids_verdict: dict = {"available": False}

    def add(points: int, reason: str) -> None:
        nonlocal risk
        risk += points
        factors.append({"points": points, "reason": reason})

    for item in successful:
        tool = item.get("tool", "")
        data = item.get("data", {})
        findings.append({"tool": tool, "summary": item.get("summary", "")})
        for line in item.get("evidence", []):
            if line and line not in evidence:
                evidence.append(str(line))

        if tool == "rdap_lookup":
            age = _date_age_days(data.get("created", ""))
            if age is not None and age < 365:
                add(12, f"Domain registered {int(age)} days ago")
        elif tool == "dns_lookup":
            total = sum(len(values) for values in data.values() if isinstance(values, list))
            if total == 0:
                add(8, "No DNS records returned")
        elif tool == "certificate_transparency":
            if int(data.get("certificate_count", 0) or 0) >= 50:
                add(10, f"{data['certificate_count']} certificate transparency records")
            if data.get("wildcard_names"):
                add(5, f"{len(data['wildcard_names'])} wildcard certificate name(s)")
        elif tool == "http_headers":
            headers = data.get("security_headers", {})
            if not any(headers.values()):
                add(3, "No common security headers observed")
        elif tool == "shodan_host":
            vulnerabilities = data.get("vulns", [])
            if vulnerabilities:
                add(min(25, 5 * len(vulnerabilities)), f"{len(vulnerabilities)} vulnerability tag(s) from Shodan")
        elif tool == "hibp_breach":
            breaches = data.get("breaches", [])
            if breaches:
                add(10, f"{len(breaches)} breach record(s) from HIBP")
        elif tool == "ids_analyze":
            ratio = float(data.get("attack_ratio", 0.0) or 0.0)
            distribution = data.get("distribution", {})
            attack_classes = {key: value for key, value in distribution.items() if key != "BENIGN" and value}
            top = Counter(attack_classes).most_common(1)
            ids_verdict = {
                "available": True,
                "attack_ratio": round(ratio, 4),
                "top_attack_class": top[0][0] if top else "BENIGN",
                "dataset": data.get("dataset", ""),
                "is_real_data": bool(data.get("is_real")),
                "sample_count": sum(distribution.values()),
            }
            if data.get("is_real") and ratio > 0:
                add(min(40, round(ratio * 50)), f"{ratio:.0%} attack-like flows in traffic sample")
            if not data.get("is_real"):
                caveats.append("IDS verdict came from a synthetic-data model and is not reportable.")
            for note in data.get("notes", []):
                if note:
                    caveats.append(note)

    unavailable = [item["tool"] for item in observations if not item.get("ok")]
    if unavailable:
        caveats.append(f"Unavailable or failed tools: {', '.join(sorted(set(unavailable)))}")
    if not any(item.get("tool") == "ids_analyze" for item in successful):
        caveats.append("No traffic sample was analysed; conclusions are OSINT-only.")
    if not successful:
        caveats.append("No tool observations succeeded; no risk conclusion is supported.")

    risk = min(100, risk)
    level = "Low" if risk < 25 else "Medium" if risk < 50 else "High" if risk < 75 else "Critical"
    return {
        "goal": goal,
        "target": target,
        "generated_at": datetime.now(timezone.utc).strftime(TIME_FORMAT),
        "risk_score": risk,
        "risk_level": level,
        "risk_factors": factors,
        "findings": findings,
        "ids_verdict": ids_verdict,
        "evidence": evidence,
        "caveats": caveats,
        "grounded": True,
        "grounding_note": "All findings and scores derive from tool observations; no LLM-generated facts are included.",
    }
