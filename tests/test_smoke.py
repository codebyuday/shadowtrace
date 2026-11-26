"""Fast smoke tests — synthetic data only, no network calls."""
from __future__ import annotations

import numpy as np
import pandas as pd

from shadowtrace.agent.llm import OfflinePlanner
from shadowtrace.agent.report import build_report
from shadowtrace.config import IDSConfig
from shadowtrace.data.loaders import load_synthetic
from shadowtrace.data.schema import CLASSES, FEATURES, normalize_label
from shadowtrace.data.synthetic import generate_synthetic_flows
from shadowtrace.ids.fusion import HybridFusion
from shadowtrace.ids.pipeline import HybridIDSPipeline


def test_schema_and_labels() -> None:
    assert len(FEATURES) == 20
    assert normalize_label("DoS Hulk", "cicids") == "DOS"
    assert normalize_label("Exploits", "unsw") == "EXPLOIT"
    assert normalize_label("Normal", "unsw") == "BENIGN"


def test_synthetic_dataset_has_all_classes() -> None:
    frame = generate_synthetic_flows(n_flows=400, seed=1)
    assert set(frame["label"]) == set(CLASSES)
    assert set(FEATURES).issubset(frame.columns)


def test_fusion_modes() -> None:
    config = IDSConfig()
    fusion = HybridFusion(config)
    probs_a = np.full((5, len(CLASSES)), 1.0 / len(CLASSES), dtype=np.float32)
    probs_b = probs_a.copy()
    y = np.arange(5) % len(CLASSES)
    fusion.fit_meta(probs_a, probs_b, y)
    for mode in HybridFusion.MODES:
        output = fusion.predict_proba(probs_a, probs_b, mode)
        assert output.shape == (5, len(CLASSES))
        assert np.allclose(output.sum(axis=1), 1.0, atol=1e-3)


def test_offline_planner_calls_tools_then_finishes() -> None:
    planner = OfflinePlanner()
    specs: list[dict] = []
    first = planner.decide("Investigate example.com", [], specs, "example.com", None)
    assert first.tool == "dns_lookup"
    history = [{"action": {"tool": name}, "observation": {}} for name in ("dns_lookup", "rdap_lookup", "certificate_transparency", "http_headers")]
    assert planner.decide("Investigate example.com", history, specs, "example.com", "traffic.csv").tool == "ids_analyze"
    history.append({"action": {"tool": "ids_analyze"}, "observation": {}})
    assert planner.decide("Investigate example.com", history, specs, "example.com", "traffic.csv").finish


def test_report_is_grounded() -> None:
    steps = [
        {
            "action": {"tool": "dns_lookup", "args": {"target": "example.com"}},
            "observation": {
                "tool": "dns_lookup",
                "ok": True,
                "summary": "Resolved 2 records",
                "data": {"A": ["93.184.216.34"]},
                "evidence": ["A: 93.184.216.34"],
            },
        }
    ]
    report = build_report("Investigate example.com", steps)
    assert report["grounded"] is True
    assert report["evidence"] == ["A: 93.184.216.34"]
    assert report["target"] == "example.com"


def test_pipeline_smoke() -> None:
    config = IDSConfig(seed=7, xgb_rounds=8, lstm_epochs=1, sequence_length=4, lstm_batch_size=64)
    pipeline = HybridIDSPipeline(config)
    evaluation = pipeline.train(load_synthetic(seed=7))
    assert evaluation["is_real"] is False
    assert set(evaluation["models"]) == {"xgboost", "lstm", "weighted", "two_stage", "stack"}
    frame = pd.DataFrame(np.zeros((3, len(FEATURES))), columns=FEATURES)
    frame["srcip"] = ["198.51.100.1"] * 3
    result = pipeline.predict_frame(frame)
    assert len(result.labels) == 3
    assert result.is_real is False
