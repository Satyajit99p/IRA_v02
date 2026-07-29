"""Batch evaluation runner for the invoice reconciliation pipeline.

Ported from v01 `evaluation/runners/batch_evaluator.py`. Differences:

- Runs the single v02 orchestrator (built from settings with an injected
  LangSmith/no-op tracer) instead of importing the traced duplicate.
- No ``sys.path.append`` — everything is installed.
- Evaluation-run logging to LangSmith (v01 ``tracer.log_evaluation_run`` /
  ``create_evaluation_session``) lives here now, as an evaluation concern.
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.config import config
from evaluation.metrics.custom_metrics import (
    CustomMetricsEvaluator,
    evaluate_reconciliation_pipeline,
)
from evaluation.metrics.ragas_evaluator import evaluate_pipeline_with_ragas


@dataclass
class EvaluationResult:
    """Complete evaluation result for a single test case."""

    test_case_id: str
    execution_time: float
    success: bool
    error_message: str | None

    pipeline_result: dict[str, Any] | None
    ragas_scores: dict[str, Any] | None
    custom_metrics: dict[str, Any] | None

    timestamp: str
    ground_truth: dict[str, Any]


@dataclass
class BatchEvaluationReport:
    """Complete batch evaluation report."""

    evaluation_id: str
    timestamp: str
    total_cases: int
    successful_cases: int
    failed_cases: int
    average_execution_time: float

    ragas_summary: dict[str, Any] | None
    custom_metrics_summary: dict[str, Any]

    detailed_results: list[EvaluationResult]
    evaluation_config: dict[str, Any]


class _LangSmithEvalLogger:
    """Evaluation-run logging to LangSmith (v01: tracer.log_evaluation_run)."""

    def __init__(self) -> None:
        self.client: Any = None
        if config.langsmith_tracing and config.langsmith_api_key:
            try:
                from langsmith import Client

                self.client = Client(
                    api_url=config.langsmith_endpoint, api_key=config.langsmith_api_key
                )
            except Exception as exc:
                print(f"LangSmith unavailable, evaluation logging disabled: {exc}")

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def project_url(self) -> str | None:
        if not self.enabled:
            return None
        base_url = config.langsmith_endpoint.replace("api.", "")
        return f"{base_url}/o/default/p/{config.langsmith_project}"

    def log_run(
        self,
        test_case_id: str,
        results: dict[str, Any],
        execution_time: float = 0.0,
        success: bool = True,
        error: str | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        try:
            tags = ["evaluation", "batch_run", "success" if success else "failed"]
            run_id = str(uuid.uuid4())
            self.client.create_run(
                name=f"evaluation_{test_case_id}",
                project_name=config.langsmith_project,
                inputs={
                    "test_case_id": test_case_id,
                    "evaluation_type": "invoice_reconciliation",
                },
                outputs={
                    "success": success,
                    "execution_time": execution_time,
                    "error": error,
                    **results,
                },
                run_type="chain",
                tags=tags,
                extra={"evaluation_framework": "ragas_langsmith", "pipeline_version": "2.0.0"},
            )
            return run_id
        except Exception as exc:
            print(f"Failed to log evaluation run for {test_case_id}: {exc}")
            return None


class PipelineRunner:
    """Builds the v02 reconciliation stack once and runs cases against it."""

    def __init__(self) -> None:
        self._db: Any = None
        self._orchestrator: Any = None

    async def __aenter__(self) -> PipelineRunner:
        from ira.adapters.db.postgres import PostgresAdapter
        from ira.adapters.llm.ollama import OllamaProvider
        from ira.adapters.vectorstore.chroma import ChromaAdapter
        from ira.agent.orchestrator import ReconciliationOrchestrator
        from ira.agent.tools import ReconciliationTools
        from ira.agent.tracing import tracer_from_settings
        from ira.core.settings import get_settings
        from ira.services.rag_service import RagService

        settings = get_settings()
        self._db = await PostgresAdapter.connect(settings.database_url)
        rag = RagService(ChromaAdapter.from_settings(settings))
        tools = ReconciliationTools(self._db, rag)
        llm = OllamaProvider(host=config.ollama_host, default_model=config.llm_model)
        from ira.services.ingestion_service import IngestionService

        ingestion = IngestionService(self._db)
        self._orchestrator = ReconciliationOrchestrator(
            tools,
            llm,
            model=config.llm_model,
            tracer=tracer_from_settings(settings),
            persist_vendor_lines=ingestion.replace_invoice_lines,
        )
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._db is not None:
            await self._db.close()

    async def run_case(self, invoice_id: str, file_path: str) -> dict[str, Any]:
        """Run one reconciliation and return the full final state."""
        return dict(
            await self._orchestrator.run_full_state(invoice_id, file_path)
        )


class BatchEvaluator:
    """Batch evaluator for the invoice reconciliation pipeline."""

    def __init__(
        self,
        enable_ragas: bool = True,
        enable_custom_metrics: bool = True,
        enable_tracing: bool = True,
        financial_tolerance: float = 0.01,
    ) -> None:
        self.enable_ragas = enable_ragas
        self.enable_custom_metrics = enable_custom_metrics
        self.financial_tolerance = financial_tolerance

        if self.enable_ragas:
            try:
                from evaluation.metrics.ragas_evaluator import RagasEvaluator

                self.ragas_evaluator: Any = RagasEvaluator()
            except ImportError:
                print("Warning: Ragas not available, skipping Ragas evaluation")
                self.enable_ragas = False
                self.ragas_evaluator = None

        if self.enable_custom_metrics:
            self.custom_evaluator = CustomMetricsEvaluator(
                financial_tolerance=financial_tolerance
            )

        self.logger = _LangSmithEvalLogger() if enable_tracing else None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_test_data(
        self, test_data_dir: Path | str
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Load test cases and ground truth from directory."""
        test_dir = Path(test_data_dir)
        ground_truth_path = test_dir / "ground_truth.json"
        if not ground_truth_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {ground_truth_path}")

        ground_truths = json.loads(ground_truth_path.read_text(encoding="utf-8"))

        test_files = []
        for i, _gt in enumerate(ground_truths):
            excel_file = test_dir / f"vendor_invoice_{i + 1:03d}.xlsx"
            if excel_file.exists():
                test_files.append(str(excel_file))
            else:
                print(f"Warning: Excel file not found: {excel_file}")

        return test_files, ground_truths

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    async def _run_single(
        self,
        runner: PipelineRunner,
        invoice_id: str,
        file_path: str,
        ground_truth: dict[str, Any],
    ) -> EvaluationResult:
        start_time = time.time()
        try:
            pipeline_result = await runner.run_case(invoice_id, file_path)
            execution_time = time.time() - start_time

            result = EvaluationResult(
                test_case_id=invoice_id,
                execution_time=execution_time,
                success=True,
                error_message=None,
                pipeline_result=pipeline_result,
                ragas_scores=None,
                custom_metrics=None,
                timestamp=datetime.now().isoformat(),
                ground_truth=ground_truth,
            )

            if self.enable_ragas and self.ragas_evaluator:
                try:
                    result.ragas_scores = evaluate_pipeline_with_ragas(
                        [pipeline_result], [ground_truth]
                    )
                except Exception as exc:
                    print(f"Ragas evaluation failed for {invoice_id}: {exc}")
                    result.ragas_scores = {"error": str(exc)}

            if self.enable_custom_metrics:
                try:
                    result.custom_metrics = evaluate_reconciliation_pipeline(
                        [pipeline_result], [ground_truth], self.financial_tolerance
                    )
                except Exception as exc:
                    print(f"Custom metrics evaluation failed for {invoice_id}: {exc}")
                    result.custom_metrics = {"error": str(exc)}

            if self.logger and self.logger.enabled:
                self.logger.log_run(
                    test_case_id=invoice_id,
                    results={
                        "ragas_scores": result.ragas_scores,
                        "custom_metrics": result.custom_metrics,
                        "ground_truth_summary": {
                            "expected_status": ground_truth.get("expected_status"),
                            "expected_discrepancies": ground_truth.get(
                                "expected_discrepancies"
                            ),
                        },
                    },
                    execution_time=execution_time,
                    success=True,
                )

            return result

        except Exception as exc:
            execution_time = time.time() - start_time
            error_message = f"Pipeline execution failed: {exc}"
            print(f"Error evaluating {invoice_id}: {error_message}")
            print(f"Traceback: {traceback.format_exc()}")

            if self.logger and self.logger.enabled:
                self.logger.log_run(
                    test_case_id=invoice_id,
                    results={"error_details": traceback.format_exc()},
                    execution_time=execution_time,
                    success=False,
                    error=error_message,
                )

            return EvaluationResult(
                test_case_id=invoice_id,
                execution_time=execution_time,
                success=False,
                error_message=error_message,
                pipeline_result=None,
                ragas_scores=None,
                custom_metrics=None,
                timestamp=datetime.now().isoformat(),
                ground_truth=ground_truth,
            )

    async def _run_batch(
        self, test_data_dir: Path | str, max_cases: int | None
    ) -> BatchEvaluationReport:
        test_files, ground_truths = self.load_test_data(test_data_dir)
        if max_cases is not None:
            test_files = test_files[:max_cases]
            ground_truths = ground_truths[:max_cases]

        print(f"Evaluating {len(test_files)} test cases...")

        results: list[EvaluationResult] = []
        successful_cases = 0
        total_execution_time = 0.0

        async with PipelineRunner() as runner:
            for i, (file_path, ground_truth) in enumerate(
                zip(test_files, ground_truths, strict=False)
            ):
                invoice_id = ground_truth["invoice_id"]
                print(f"Evaluating case {i + 1}/{len(test_files)}: {invoice_id}")
                result = await self._run_single(runner, invoice_id, file_path, ground_truth)
                results.append(result)
                if result.success:
                    successful_cases += 1
                    total_execution_time += result.execution_time
                print(f"  - Success: {result.success}, Time: {result.execution_time:.2f}s")

        average_execution_time = (
            total_execution_time / successful_cases if successful_cases > 0 else 0
        )

        ragas_summary = None
        if self.enable_ragas:
            successful_ragas = [
                r.ragas_scores
                for r in results
                if r.success and r.ragas_scores and "error" not in r.ragas_scores
            ]
            if successful_ragas:
                ragas_summary = self._aggregate_summaries(successful_ragas)

        custom_metrics_summary: dict[str, Any] = {}
        if self.enable_custom_metrics:
            successful_custom = [
                r.custom_metrics
                for r in results
                if r.success and r.custom_metrics and "error" not in r.custom_metrics
            ]
            if successful_custom:
                custom_metrics_summary = self._aggregate_summaries(
                    successful_custom, include_tolerance=True
                )

        report = BatchEvaluationReport(
            evaluation_id=f"batch_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            timestamp=datetime.now().isoformat(),
            total_cases=len(results),
            successful_cases=successful_cases,
            failed_cases=len(results) - successful_cases,
            average_execution_time=average_execution_time,
            ragas_summary=ragas_summary,
            custom_metrics_summary=custom_metrics_summary,
            detailed_results=results,
            evaluation_config={
                "enable_ragas": self.enable_ragas,
                "enable_custom_metrics": self.enable_custom_metrics,
                "financial_tolerance": self.financial_tolerance,
                "test_data_dir": str(test_data_dir),
                "max_cases": max_cases,
            },
        )

        print("\nBatch evaluation completed!")
        print(f"  - Total cases: {report.total_cases}")
        print(f"  - Successful: {report.successful_cases}")
        print(f"  - Failed: {report.failed_cases}")
        print(f"  - Average execution time: {report.average_execution_time:.2f}s")
        if self.logger and self.logger.enabled and self.logger.project_url():
            print(f"View results in LangSmith: {self.logger.project_url()}")

        return report

    def run_batch_evaluation(
        self,
        test_data_dir: Path | str | None = None,
        max_cases: int | None = None,
    ) -> BatchEvaluationReport:
        """Run batch evaluation on the test dataset (sync entry point)."""
        return asyncio.run(
            self._run_batch(test_data_dir or config.test_data_path, max_cases)
        )

    # ------------------------------------------------------------------
    # Aggregation + persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _aggregate_summaries(
        result_dicts: list[dict[str, Any]], *, include_tolerance: bool = False
    ) -> dict[str, Any]:
        """Aggregate 'summary.average_scores' across evaluations (v01 logic)."""
        summaries = [r.get("summary", {}) for r in result_dicts]
        if not summaries:
            return {}

        aggregate: dict[str, Any] = {}
        for metric in summaries[0].get("average_scores", {}):
            scores = [s.get("average_scores", {}).get(metric, 0) for s in summaries]
            aggregate[metric] = {
                "mean": sum(scores) / len(scores),
                "min": min(scores),
                "max": max(scores),
            }

        if include_tolerance:
            tolerance_rates = [s.get("financial_tolerance_met", 0) for s in summaries]
            aggregate["financial_tolerance_met"] = {
                "mean": sum(tolerance_rates) / len(tolerance_rates),
                "min": min(tolerance_rates),
                "max": max(tolerance_rates),
            }

        return {"total_evaluations": len(result_dicts), "aggregated_scores": aggregate}

    def save_report(
        self, report: BatchEvaluationReport, output_dir: Path | str | None = None
    ) -> None:
        """Save evaluation report as JSON + summary CSV (both gitignored)."""
        output = Path(output_dir or config.reports_path)
        output.mkdir(parents=True, exist_ok=True)

        report_path = output / f"{report.evaluation_id}_report.json"
        report_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"Evaluation report saved to: {report_path}")

        self._save_summary_csv(report, output)

    @staticmethod
    def _save_summary_csv(report: BatchEvaluationReport, output_dir: Path) -> None:
        """Save summary results as CSV for analysis."""
        import pandas as pd

        summary_data = []
        for result in report.detailed_results:
            row: dict[str, Any] = {
                "test_case_id": result.test_case_id,
                "success": result.success,
                "execution_time": result.execution_time,
                "error": result.error_message or "None",
            }
            if result.custom_metrics and "summary" in result.custom_metrics:
                for metric, score in (
                    result.custom_metrics["summary"].get("average_scores", {}).items()
                ):
                    row[f"custom_{metric}"] = score
            if result.ragas_scores and "summary" in result.ragas_scores:
                for metric, score in (
                    result.ragas_scores["summary"].get("average_scores", {}).items()
                ):
                    row[f"ragas_{metric}"] = score
            summary_data.append(row)

        csv_path = output_dir / f"{report.evaluation_id}_summary.csv"
        pd.DataFrame(summary_data).to_csv(csv_path, index=False)
        print(f"Summary CSV saved to: {csv_path}")
