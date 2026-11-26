"""Master agent: ReAct-style tool loop that produces a consolidated threat report."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..config import AgentConfig, AgentRun, MODELS_DIR
from ..config import ensure_dirs
from ..ids.pipeline import HybridIDSPipeline
from ..osint.registry import ToolRegistry
from .llm import BaseLLM, extract_target, make_llm
from .memory import CaseMemory
from .report import build_report
from .tools import IDSTool


def default_pipeline_provider() -> HybridIDSPipeline:
    ensure_dirs()
    pipeline = HybridIDSPipeline()
    pipeline.load(MODELS_DIR / "hybrid_ids")
    return pipeline


class ShadowTraceAgent:
    def __init__(
        self,
        config: AgentConfig | None = None,
        registry: ToolRegistry | None = None,
        llm: BaseLLM | None = None,
        memory: CaseMemory | None = None,
        pipeline_provider: Callable[[], HybridIDSPipeline] | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.registry = registry or ToolRegistry(self.config)
        self.llm = llm or make_llm(self.config)
        self.memory = memory or CaseMemory()
        self.ids_tool = IDSTool(pipeline_provider or default_pipeline_provider)

    def investigate(self, goal: str, traffic_path: str | Path | None = None) -> AgentRun:
        target = extract_target(goal)
        specs = self.registry.specs() + [
            {
                "name": "ids_analyze",
                "description": "Classify flows in a CSV or PCAP with the trained hybrid IDS.",
                "parameters": {"path": "file path"},
                "requires_key": False,
            }
        ]
        steps: list[dict] = []
        for index in range(self.config.max_steps):
            action = self.llm.decide(goal, steps, specs, target, str(traffic_path) if traffic_path else None)
            if action.tool == "ids_analyze":
                result = self.ids_tool.analyze(str(action.args.get("path") or traffic_path or ""))
            elif action.tool == "finish":
                result = None
            else:
                result = self.registry.call(action.tool, target=str(action.args.get("target") or target))
            step = {
                "step": index + 1,
                "thought": action.thought,
                "action": {"tool": action.tool, "args": action.args},
                "observation": result.to_dict() if result else {"tool": "finish", "ok": True, "summary": "Report consolidated"},
            }
            steps.append(step)
            if action.finish:
                break

        report = build_report(goal, steps)
        run = AgentRun(goal=goal, steps=steps, report=report)
        run.case_id = self.memory.save(run)
        return run
