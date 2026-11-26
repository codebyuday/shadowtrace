"""Project paths and runtime configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DB_PATH = PROJECT_ROOT / "shadowtrace.db"

load_dotenv(PROJECT_ROOT / ".env")


def ensure_dirs() -> None:
    for path in (DATA_DIR, RAW_DIR, PROCESSED_DIR, SYNTHETIC_DIR, MODELS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


@dataclass
class IDSConfig:
    seed: int = 42
    sequence_length: int = 8
    val_size: float = 0.15
    test_size: float = 0.15
    xgb_rounds: int = 250
    xgb_depth: int = 5
    xgb_learning_rate: float = 0.08
    lstm_epochs: int = 12
    lstm_batch_size: int = 64
    lstm_hidden: int = 64
    lstm_layers: int = 1
    lstm_dropout: float = 0.2
    fusion: str = "weighted"  # weighted | two_stage | stack
    xgb_weight: float = 0.5
    two_stage_threshold: float = 0.70
    artifact_dir: Path = MODELS_DIR / "hybrid_ids"

    def __post_init__(self) -> None:
        ensure_dirs()
        self.artifact_dir = Path(self.artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class AgentConfig:
    max_steps: int = 8
    tool_timeout: float = 10.0
    allow_private_targets: bool = field(
        default_factory=lambda: os.getenv("SHADOWTRACE_ALLOW_PRIVATE_TARGETS", "false").lower()
        == "true"
    )
    llm_provider: str = field(
        default_factory=lambda: os.getenv("SHADOWTRACE_LLM_PROVIDER", "offline").lower()
    )
    llm_model: str = field(default_factory=lambda: os.getenv("SHADOWTRACE_LLM_MODEL", ""))


@dataclass
class AgentRun:
    goal: str
    steps: list[dict]
    report: dict
    case_id: str = ""
