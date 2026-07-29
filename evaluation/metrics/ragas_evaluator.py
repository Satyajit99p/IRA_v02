"""RAGAS evaluation metrics for the invoice reconciliation pipeline.

Ported from v01 `evaluation/metrics/ragas_evaluator.py`: faithfulness,
answer relevancy, context precision, context recall. Gracefully degrades
when the ``ragas`` extra is not installed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


@dataclass
class EvaluationInput:
    """Input data for RAGAS evaluation."""

    question: str
    answer: str
    contexts: list[str]
    ground_truth: str | None = None


@dataclass
class RagasResults:
    """Results from RAGAS evaluation."""

    faithfulness_score: float
    answer_relevancy_score: float
    context_precision_score: float
    context_recall_score: float
    overall_score: float


class RagasEvaluator:
    """Evaluator using RAGAS metrics for the reconciliation pipeline."""

    def __init__(self) -> None:
        if not RAGAS_AVAILABLE:
            raise ImportError(
                "Ragas is not available. Install the eval extra: pip install 'ira[eval]'"
            )
        self.metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    def prepare_evaluation_data(
        self,
        pipeline_results: list[dict[str, Any]],
        ground_truths: list[dict[str, Any]],
    ) -> list[EvaluationInput]:
        """Prepare data for RAGAS evaluation from pipeline results."""
        evaluation_inputs = []
        for result, gt in zip(pipeline_results, ground_truths, strict=True):
            evaluation_inputs.append(
                EvaluationInput(
                    question=self._build_evaluation_question(result),
                    answer=result.get("analysis", ""),
                    contexts=self._extract_contexts(result),
                    ground_truth=self._build_ground_truth_answer(gt),
                )
            )
        return evaluation_inputs

    @staticmethod
    def _build_evaluation_question(result: dict[str, Any]) -> str:
        """Build evaluation question from pipeline result."""
        discrepancies = []
        if result.get("missing_tracking"):
            discrepancies.append(f"Missing tracking: {len(result['missing_tracking'])} items")
        if result.get("duplicate_tracking"):
            discrepancies.append(
                f"Duplicate tracking: {len(result['duplicate_tracking'])} items"
            )
        if result.get("mismatched_invoicelines"):
            discrepancies.append(
                f"Mismatched lines: {len(result['mismatched_invoicelines'])} items"
            )
        if result.get("failed_invoicelines"):
            discrepancies.append(f"Failed lines: {len(result['failed_invoicelines'])} items")

        summary = "; ".join(discrepancies) if discrepancies else "No discrepancies found"
        return (
            "Analyze the following invoice reconciliation discrepancies and provide "
            f"root cause analysis: {summary}"
        )

    @staticmethod
    def _extract_contexts(result: dict[str, Any]) -> list[str]:
        """Extract business rules as contexts for evaluation.

        v02 stores business_rules as list[str]; the joined-string form from
        v01 is still handled for compatibility.
        """
        business_rules = result.get("business_rules", "")
        if isinstance(business_rules, str):
            contexts = [rule.strip() for rule in business_rules.split("\n") if rule.strip()]
        elif isinstance(business_rules, list):
            contexts = [str(rule) for rule in business_rules]
        else:
            contexts = []
        return contexts or ["No specific business rules retrieved for this case"]

    @staticmethod
    def _build_ground_truth_answer(ground_truth: dict[str, Any]) -> str:
        """Build ground truth answer from expected results."""
        return json.dumps(
            {
                "issue_classification": ground_truth.get("expected_issues", []),
                "root_cause": ground_truth.get("expected_root_causes", []),
                "status": ground_truth.get("expected_status", ""),
            },
            indent=2,
        )

    def evaluate_batch(self, evaluation_inputs: list[EvaluationInput]) -> list[RagasResults]:
        """Evaluate a batch of inputs using RAGAS metrics."""
        if not evaluation_inputs:
            return []

        data: dict[str, Any] = {
            "question": [inp.question for inp in evaluation_inputs],
            "answer": [inp.answer for inp in evaluation_inputs],
            "contexts": [inp.contexts for inp in evaluation_inputs],
        }
        if all(inp.ground_truth for inp in evaluation_inputs):
            data["ground_truth"] = [inp.ground_truth for inp in evaluation_inputs]

        dataset = Dataset.from_dict(data)

        try:
            results = evaluate(dataset=dataset, metrics=self.metrics)

            ragas_results = []
            for i in range(len(evaluation_inputs)):
                faithfulness_score = (
                    results["faithfulness"][i] if "faithfulness" in results else 0.0
                )
                relevancy_score = (
                    results["answer_relevancy"][i] if "answer_relevancy" in results else 0.0
                )
                precision_score = (
                    results["context_precision"][i]
                    if "context_precision" in results
                    else 0.0
                )
                recall_score = (
                    results["context_recall"][i] if "context_recall" in results else 0.0
                )
                overall = (
                    faithfulness_score + relevancy_score + precision_score + recall_score
                ) / 4
                ragas_results.append(
                    RagasResults(
                        faithfulness_score=faithfulness_score,
                        answer_relevancy_score=relevancy_score,
                        context_precision_score=precision_score,
                        context_recall_score=recall_score,
                        overall_score=overall,
                    )
                )
            return ragas_results

        except Exception as exc:
            logger.warning("Ragas evaluation failed: %s", exc)
            return [
                RagasResults(0.0, 0.0, 0.0, 0.0, 0.0) for _ in evaluation_inputs
            ]

    def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str | None = None,
    ) -> RagasResults:
        """Evaluate a single instance."""
        results = self.evaluate_batch(
            [EvaluationInput(question, answer, contexts, ground_truth)]
        )
        return results[0] if results else RagasResults(0.0, 0.0, 0.0, 0.0, 0.0)

    def generate_ragas_report(self, results: list[RagasResults]) -> dict[str, Any]:
        """Generate comprehensive report from RAGAS evaluation results."""
        if not results:
            return {"error": "No evaluation results provided"}

        faithfulness_scores = [r.faithfulness_score for r in results]
        relevancy_scores = [r.answer_relevancy_score for r in results]
        precision_scores = [r.context_precision_score for r in results]
        recall_scores = [r.context_recall_score for r in results]
        overall_scores = [r.overall_score for r in results]

        def _distribution(scores: list[float]) -> dict[str, float]:
            return {
                "min": min(scores),
                "max": max(scores),
                "std": float(pd.Series(scores).std()),
            }

        return {
            "summary": {
                "total_evaluations": len(results),
                "average_scores": {
                    "faithfulness": sum(faithfulness_scores) / len(faithfulness_scores),
                    "answer_relevancy": sum(relevancy_scores) / len(relevancy_scores),
                    "context_precision": sum(precision_scores) / len(precision_scores),
                    "context_recall": sum(recall_scores) / len(recall_scores),
                    "overall": sum(overall_scores) / len(overall_scores),
                },
            },
            "distribution": {
                "faithfulness": _distribution(faithfulness_scores),
                "answer_relevancy": _distribution(relevancy_scores),
                "context_precision": _distribution(precision_scores),
                "context_recall": _distribution(recall_scores),
            },
            "detailed_results": [
                {
                    "faithfulness": r.faithfulness_score,
                    "answer_relevancy": r.answer_relevancy_score,
                    "context_precision": r.context_precision_score,
                    "context_recall": r.context_recall_score,
                    "overall": r.overall_score,
                }
                for r in results
            ],
        }


def evaluate_pipeline_with_ragas(
    pipeline_results: list[dict], ground_truths: list[dict]
) -> dict[str, Any]:
    """Convenience function to evaluate pipeline results with RAGAS."""
    if not RAGAS_AVAILABLE:
        return {"error": "Ragas not available"}

    evaluator = RagasEvaluator()
    evaluation_inputs = evaluator.prepare_evaluation_data(pipeline_results, ground_truths)
    results = evaluator.evaluate_batch(evaluation_inputs)
    return evaluator.generate_ragas_report(results)
