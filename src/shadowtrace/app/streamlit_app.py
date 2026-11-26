"""Streamlit dashboard: investigation, traffic analysis, training/evaluation, case history."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shadowtrace.agent.planner import ShadowTraceAgent, default_pipeline_provider  # noqa: E402
from shadowtrace.config import IDSConfig, ensure_dirs  # noqa: E402
from shadowtrace.data.loaders import load_dataset  # noqa: E402
from shadowtrace.data.pcap import pcap_to_flows  # noqa: E402
from shadowtrace.evaluation.metrics import comparison_table  # noqa: E402
from shadowtrace.ids.pipeline import HybridIDSPipeline  # noqa: E402

st.set_page_config(page_title="ShadowTrace", page_icon="🕵️", layout="wide")
ensure_dirs()
st.title("ShadowTrace")
st.caption("Agentic OSINT investigation with a hybrid XGBoost + LSTM intrusion detector")


def _dataset_paths(text: str) -> list[Path] | None:
    values = [item.strip() for item in text.split(",") if item.strip()]
    return [Path(item) for item in values] or None


def _show_report(report: dict) -> None:
    col1, col2, col3 = st.columns(3)
    col1.metric("Risk score", f"{report['risk_score']} / 100")
    col2.metric("Risk level", report["risk_level"])
    col3.metric("Grounded", "Yes" if report.get("grounded") else "No")
    if report.get("risk_factors"):
        st.subheader("Risk factors")
        st.dataframe(pd.DataFrame(report["risk_factors"]), use_container_width=True, hide_index=True)
    st.subheader("IDS verdict")
    st.json(report.get("ids_verdict", {}))
    st.subheader("Findings")
    for finding in report.get("findings", []):
        st.write(f"- **{finding['tool']}**: {finding['summary']}")
    st.subheader("Evidence")
    for item in report.get("evidence", []):
        st.write(f"- {item}")
    if report.get("caveats"):
        st.subheader("Caveats")
        for item in report["caveats"]:
            st.warning(item)


tab_investigate, tab_traffic, tab_train, tab_history = st.tabs(
    ["Investigate", "Analyze traffic", "Train & evaluate", "Case history"]
)

with tab_investigate:
    st.header("Investigate a target")
    goal = st.text_input("Goal", "Investigate example.com for suspicious infrastructure")
    traffic = st.text_input("Optional traffic CSV/PCAP path", "")
    if st.button("Run investigation", key="run_agent"):
        try:
            with st.spinner("Running grounded tool loop..."):
                run = ShadowTraceAgent().investigate(goal, traffic or None)
            st.session_state["last_run"] = run
            st.success(f"Case {run.case_id} saved")
        except Exception as exc:
            st.error(f"Investigation failed: {type(exc).__name__}: {exc}")
    run = st.session_state.get("last_run")
    if run:
        _show_report(run.report)
        with st.expander("Agent trace"):
            for step in run.steps:
                st.markdown(f"**Step {step['step']} — {step['action']['tool']}**")
                st.write(f"*Thought:* {step['thought']}")
                st.json(step["observation"])

with tab_traffic:
    st.header("Classify flows in a CSV or PCAP")
    st.info("A trained artifact is required. Train a model in the 'Train & evaluate' tab first.")
    uploaded = st.file_uploader("Traffic file", type=["csv", "pcap", "pcapng", "cap"])
    if uploaded and st.button("Analyze traffic", key="analyze_traffic"):
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            handle.write(uploaded.getbuffer())
            temp_path = Path(handle.name)
        try:
            with st.spinner("Classifying flows..."):
                pipeline = default_pipeline_provider()
                result = pipeline.predict_frame(
                    pd.read_csv(temp_path, encoding="latin-1", low_memory=False)
                    if suffix.lower() == ".csv"
                    else pcap_to_flows(temp_path)
                )
            badge = "REAL DATA" if result.is_real else "SYNTHETIC — NOT REPORTABLE"
            st.markdown(f"**Model trained on:** {result.dataset} — `{badge}`")
            st.dataframe(
                pd.DataFrame(list(result.distribution.items()), columns=["class", "flows"]),
                use_container_width=True,
                hide_index=True,
            )
            st.metric("Attack-like flow ratio", f"{result.attack_ratio:.1%}")
            if result.top_driving_features:
                st.subheader("Top driving features")
                st.dataframe(pd.DataFrame(result.top_driving_features), use_container_width=True, hide_index=True)
            st.subheader("Per-flow verdicts")
            st.dataframe(pd.DataFrame(result.per_flow).head(200), use_container_width=True, hide_index=True)
            for note in result.notes:
                st.caption(note)
        except Exception as exc:
            st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
        finally:
            temp_path.unlink(missing_ok=True)

with tab_train:
    st.header("Train and evaluate the hybrid IDS")
    dataset = st.selectbox("Dataset", ["synthetic", "unsw", "cicids"])
    paths = st.text_input("CSV path(s) for real datasets (comma separated)", "")
    if st.button("Train model", key="train_model"):
        try:
            with st.spinner("Preprocessing, training XGBoost + LSTM, evaluating..."):
                loaded = load_dataset(dataset, paths=_dataset_paths(paths))
                pipeline = HybridIDSPipeline(IDSConfig())
                evaluation = pipeline.train(loaded)
                pipeline.save()
            st.session_state["evaluation"] = evaluation
            st.success(f"Trained on {evaluation['dataset']} ({evaluation['n_train']} train / {evaluation['n_test']} test flows)")
        except Exception as exc:
            st.error(f"Training failed: {type(exc).__name__}: {exc}")
    evaluation = st.session_state.get("evaluation")
    if evaluation:
        if evaluation["is_real"]:
            st.success("REAL DATASET — these metrics are reportable")
        else:
            st.warning("SYNTHETIC SMOKE TEST — do not report these numbers")
        st.dataframe(comparison_table(evaluation["models"]), use_container_width=True, hide_index=True)
        st.caption(f"Split: {evaluation['split_kind']} | fusion: {IDSConfig().fusion}")
        selected = st.selectbox("Model for per-class metrics", list(evaluation["models"]))
        metrics = evaluation["models"][selected]
        st.dataframe(pd.DataFrame.from_dict(metrics["per_class"], orient="index"), use_container_width=True)
        matrix = metrics["confusion_matrix"]
        figure = px.imshow(
            matrix,
            x=metrics["classes"],
            y=metrics["classes"],
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "Actual", "color": "Flows"},
            title=f"Confusion matrix — {selected}",
        )
        st.plotly_chart(figure, use_container_width=True)
        st.subheader("XGBoost feature importances")
        st.dataframe(pd.DataFrame(evaluation["xgb_feature_importance"]), use_container_width=True, hide_index=True)

with tab_history:
    st.header("Stored investigations")
    memory = ShadowTraceAgent().memory
    cases = memory.list_cases()
    if not cases:
        st.info("No cases yet. Run an investigation first.")
    else:
        choice = st.selectbox("Case", [f"{item['id']} — {item['goal']}" for item in cases])
        case_id = choice.split(" — ")[0]
        case = memory.get_case(case_id)
        if case:
            _show_report(case["report"])
