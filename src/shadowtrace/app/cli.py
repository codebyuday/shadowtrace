"""Command-line entry point."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python src/shadowtrace/app/cli.py` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ..agent.planner import ShadowTraceAgent  # noqa: E402
from ..config import IDSConfig, REPORTS_DIR, ensure_dirs  # noqa: E402
from ..data.loaders import load_dataset  # noqa: E402
from ..evaluation.metrics import assert_reportable, comparison_table  # noqa: E402
from ..ids.pipeline import HybridIDSPipeline  # noqa: E402


def _train(args: argparse.Namespace) -> None:
    config = IDSConfig(
        xgb_rounds=args.rounds,
        lstm_epochs=args.epochs,
        fusion=args.fusion,
        sequence_length=args.sequence_length,
    )
    paths = [Path(item) for item in args.paths] if args.paths else None
    loaded = load_dataset(args.dataset, paths=paths, seed=config.seed)
    pipeline = HybridIDSPipeline(config)
    evaluation = pipeline.train(loaded)
    if not args.no_save:
        pipeline.save()
    ensure_dirs()
    report_path = REPORTS_DIR / f"{loaded.dataset}_metrics.json"
    report_path.write_text(
        json.dumps({"reportable": bool(evaluation["is_real"]), **evaluation}, indent=2), encoding="utf-8"
    )
    print(f"Metrics saved to {report_path}")
    print(json.dumps(evaluation, indent=2))
    print(comparison_table(evaluation["models"]).to_string(index=False))
    if not evaluation["is_real"]:
        print("\nWARNING: synthetic smoke-test metrics. Do not put these numbers on a resume or report.")


def _evaluate(args: argparse.Namespace) -> None:
    pipeline = HybridIDSPipeline().load(Path(args.artifact) if args.artifact else None)
    if pipeline.evaluation is None:
        raise SystemExit("No evaluation stored in artifact")
    if args.real_only:
        assert_reportable(bool(pipeline.loaded and pipeline.loaded.is_real))
    print(json.dumps(pipeline.evaluation, indent=2))
    print(comparison_table(pipeline.evaluation["models"]).to_string(index=False))


def _investigate(args: argparse.Namespace) -> None:
    agent = ShadowTraceAgent()
    run = agent.investigate(args.goal, traffic_path=args.traffic)
    print(json.dumps({"case_id": run.case_id, "report": run.report}, indent=2))


def _cases(_: argparse.Namespace) -> None:
    agent = ShadowTraceAgent()
    print(json.dumps(agent.memory.list_cases(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="shadowtrace", description="Agentic OSINT + hybrid IDS")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="Train and evaluate the hybrid IDS")
    train.add_argument("--dataset", default="synthetic", choices=["synthetic", "unsw", "cicids"])
    train.add_argument("--paths", nargs="*", help="Explicit CSV paths for unsw/cicids")
    train.add_argument("--rounds", type=int, default=250)
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--sequence-length", type=int, default=8)
    train.add_argument("--fusion", default="weighted", choices=["weighted", "two_stage", "stack"])
    train.add_argument("--no-save", action="store_true")
    train.set_defaults(func=_train)

    evaluate = sub.add_parser("evaluate", help="Print metrics from a saved artifact")
    evaluate.add_argument("--artifact", default="")
    evaluate.add_argument("--real-only", action="store_true")
    evaluate.set_defaults(func=_evaluate)

    investigate = sub.add_parser("investigate", help="Run an investigation")
    investigate.add_argument("--goal", required=True)
    investigate.add_argument("--traffic", default="")
    investigate.set_defaults(func=_investigate)

    cases = sub.add_parser("cases", help="List stored cases")
    cases.set_defaults(func=_cases)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
