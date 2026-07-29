#!/usr/bin/env python3
"""Run the complete evaluation pipeline (custom metrics + RAGAS + LangSmith).

Ported from v01 `evaluation/run_evaluation.py`. Differences:
- No ``sys.path`` manipulation (installable package).
- ``--generate-data`` regenerates the synthetic suite (xlsx + ground truth +
  seed SQL from one source) instead of pointing at a separate script.
- The v01 HTML report generator is not ported; JSON + CSV reports are written
  to ``evaluation/reports/`` (gitignored — only ground truth is versioned).

Usage::

    python -m evaluation.run_evaluation [--max-cases 5] [--no-ragas]
        [--no-tracing] [--tolerance 0.01] [--generate-data]
"""

from __future__ import annotations

import argparse

from evaluation.config import config
from evaluation.runners.batch_evaluator import BatchEvaluator


def setup_evaluation(generate_data: bool) -> bool:
    """Validate configuration and ensure test data exists."""
    print("=== Invoice Reconciliation Pipeline Evaluation ===\n")

    if not config.validate():
        print("Configuration validation failed!")
        return False
    print("Configuration validated")

    ground_truth_path = config.test_data_path / "ground_truth.json"

    if generate_data or not ground_truth_path.exists():
        print("Generating synthetic test data (xlsx + ground truth + seed SQL)...")
        from evaluation.data.synthetic_generator import generate_seed

        generate_seed(output_dir=config.test_data_path)

    if not ground_truth_path.exists():
        print(f"Ground truth file not found: {ground_truth_path}")
        return False

    print("Test data available")
    return True


def run_evaluation(
    max_cases: int | None = None,
    enable_ragas: bool = True,
    enable_tracing: bool = True,
    financial_tolerance: float = 0.01,
):
    """Run the complete evaluation pipeline."""
    print("\n=== Running Batch Evaluation ===")
    print(f"Max cases: {max_cases or 'All'}")
    print(f"Ragas enabled: {enable_ragas}")
    print(f"Tracing enabled: {enable_tracing}")
    print(f"Financial tolerance: {financial_tolerance}\n")

    evaluator = BatchEvaluator(
        enable_ragas=enable_ragas,
        enable_custom_metrics=True,
        enable_tracing=enable_tracing,
        financial_tolerance=financial_tolerance,
    )

    try:
        report = evaluator.run_batch_evaluation(
            test_data_dir=config.test_data_path, max_cases=max_cases
        )
        evaluator.save_report(report, config.reports_path)

        success_rate = (
            (report.successful_cases / report.total_cases) * 100
            if report.total_cases
            else 0.0
        )
        print("\nEvaluation completed successfully!")
        print(f"   Report ID: {report.evaluation_id}")
        print(f"   Success rate: {success_rate:.1f}%")
        print(f"   Average time: {report.average_execution_time:.2f}s")
        return report

    except Exception as exc:
        print(f"Evaluation failed: {exc}")
        import traceback

        traceback.print_exc()
        return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Invoice Reconciliation Pipeline Evaluation"
    )
    parser.add_argument("--max-cases", type=int, default=None, help="Limit test cases")
    parser.add_argument("--no-ragas", action="store_true", help="Disable RAGAS metrics")
    parser.add_argument("--no-tracing", action="store_true", help="Disable LangSmith logging")
    parser.add_argument(
        "--tolerance", type=float, default=0.01, help="Financial tolerance (default 1%%)"
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Regenerate the synthetic test suite before evaluating",
    )
    args = parser.parse_args()

    if not setup_evaluation(args.generate_data):
        return 1

    report = run_evaluation(
        max_cases=args.max_cases,
        enable_ragas=not args.no_ragas,
        enable_tracing=not args.no_tracing,
        financial_tolerance=args.tolerance,
    )
    return 0 if report is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
