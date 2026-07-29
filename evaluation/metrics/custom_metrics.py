"""Custom domain-specific metrics for invoice reconciliation evaluation.

Ported as-is from v01 `evaluation/metrics/custom_metrics.py`:
financial accuracy (1% tolerance), discrepancy detection P/R/F1 per type,
analysis quality, and the composite ReconciliationMetrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class DiscrepancyType(Enum):
    """Types of discrepancies in invoice reconciliation."""

    MISSING_TRACKING = "missing_tracking"
    DUPLICATE_TRACKING = "duplicate_tracking"
    MISMATCHED_INVOICELINES = "mismatched_invoicelines"
    FAILED_INVOICELINES = "failed_invoicelines"


@dataclass
class FinancialAccuracyResult:
    """Results from financial accuracy evaluation."""

    amount_accuracy: float
    tolerance_met: bool
    absolute_difference: float
    percentage_difference: float
    status_accuracy: float


@dataclass
class DiscrepancyDetectionResult:
    """Results from discrepancy detection evaluation."""

    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    type_specific_accuracy: dict[str, float]


@dataclass
class AnalysisQualityResult:
    """Results from LLM analysis quality evaluation."""

    json_compliance: float
    structure_completeness: float
    root_cause_accuracy: float
    recommendation_relevance: float
    overall_quality: float


@dataclass
class ReconciliationMetrics:
    """Complete reconciliation evaluation metrics."""

    financial_accuracy: FinancialAccuracyResult
    discrepancy_detection: DiscrepancyDetectionResult
    analysis_quality: AnalysisQualityResult
    overall_pipeline_score: float


class CustomMetricsEvaluator:
    """Evaluator for custom invoice reconciliation metrics."""

    def __init__(self, financial_tolerance: float = 0.01):
        """Initialize with configurable financial tolerance (default 1%)."""
        self.financial_tolerance = financial_tolerance

    def evaluate_financial_accuracy(
        self, pipeline_result: dict[str, Any], ground_truth: dict[str, Any]
    ) -> FinancialAccuracyResult:
        """Evaluate financial calculation accuracy."""
        predicted_excel_total = pipeline_result.get("excel_total", 0.0)
        predicted_system_total = pipeline_result.get("system_total", 0.0)
        predicted_status = pipeline_result.get("status", "")

        expected_excel_total = ground_truth.get("expected_excel_total", 0.0)
        expected_system_total = ground_truth.get("expected_system_total", 0.0)
        expected_status = ground_truth.get("expected_status", "")

        excel_diff = abs(predicted_excel_total - expected_excel_total)
        system_diff = abs(predicted_system_total - expected_system_total)

        # Amount accuracy (0-1 based on tolerance)
        max_expected = max(expected_excel_total, expected_system_total, 1.0)  # avoid /0
        excel_accuracy = max(0, 1 - (excel_diff / max_expected))
        system_accuracy = max(0, 1 - (system_diff / max_expected))
        amount_accuracy = (excel_accuracy + system_accuracy) / 2

        # Tolerance check
        excel_tolerance_met = excel_diff <= (expected_excel_total * self.financial_tolerance)
        system_tolerance_met = system_diff <= (
            expected_system_total * self.financial_tolerance
        )
        tolerance_met = excel_tolerance_met and system_tolerance_met

        # Overall difference metrics
        total_diff = abs(
            (predicted_excel_total - predicted_system_total)
            - (expected_excel_total - expected_system_total)
        )
        percentage_diff = (total_diff / max_expected) * 100 if max_expected > 0 else 0

        status_accuracy = 1.0 if predicted_status == expected_status else 0.0

        return FinancialAccuracyResult(
            amount_accuracy=amount_accuracy,
            tolerance_met=tolerance_met,
            absolute_difference=total_diff,
            percentage_difference=percentage_diff,
            status_accuracy=status_accuracy,
        )

    def evaluate_discrepancy_detection(
        self, pipeline_result: dict[str, Any], ground_truth: dict[str, Any]
    ) -> DiscrepancyDetectionResult:
        """Evaluate discrepancy detection accuracy."""
        predicted_discrepancies = pipeline_result.get("final_report", {}).get("issues", {})
        expected_discrepancies = ground_truth.get("expected_discrepancies", {})

        type_results: dict[str, float] = {}
        total_tp = total_fp = total_fn = 0

        for disc_type in DiscrepancyType:
            disc_key = disc_type.value

            predicted_count = predicted_discrepancies.get(disc_key, 0)
            expected_count = expected_discrepancies.get(disc_key, 0)

            # Count-based metrics treated as binary classification
            predicted_present = predicted_count > 0
            expected_present = expected_count > 0

            tp = int(predicted_present and expected_present)
            fp = int(predicted_present and not expected_present)
            fn = int(not predicted_present and expected_present)

            total_tp += tp
            total_fp += fp
            total_fn += fn

            if expected_count > 0:
                count_accuracy = 1 - abs(predicted_count - expected_count) / max(
                    expected_count, 1
                )
                type_results[disc_key] = max(0, count_accuracy)
            else:
                type_results[disc_key] = 1.0 if predicted_count == 0 else 0.0

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 1.0
        f1_score = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return DiscrepancyDetectionResult(
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            true_positives=total_tp,
            false_positives=total_fp,
            false_negatives=total_fn,
            type_specific_accuracy=type_results,
        )

    def evaluate_analysis_quality(
        self, pipeline_result: dict[str, Any], ground_truth: dict[str, Any]
    ) -> AnalysisQualityResult:
        """Evaluate LLM analysis quality."""
        analysis = pipeline_result.get("analysis", "")
        expected_issues = ground_truth.get("expected_issues", [])
        expected_root_causes = ground_truth.get("expected_root_causes", [])

        json_compliance = self._check_json_compliance(analysis)
        structure_completeness = self._check_structure_completeness(analysis)
        root_cause_accuracy = self._evaluate_root_cause_accuracy(
            analysis, expected_root_causes
        )
        recommendation_relevance = self._evaluate_recommendation_relevance(
            analysis, expected_issues
        )

        overall_quality = (
            json_compliance
            + structure_completeness
            + root_cause_accuracy
            + recommendation_relevance
        ) / 4

        return AnalysisQualityResult(
            json_compliance=json_compliance,
            structure_completeness=structure_completeness,
            root_cause_accuracy=root_cause_accuracy,
            recommendation_relevance=recommendation_relevance,
            overall_quality=overall_quality,
        )

    def _check_json_compliance(self, analysis: str) -> float:
        """Check if analysis follows JSON structure."""
        if not analysis:
            return 0.0

        try:
            parsed = json.loads(analysis)

            required_fields = ["issue classification", "root cause", "recommended fixes"]
            score = 0.0
            for field in required_fields:
                field_variations = [field, field.replace(" ", "_"), field.replace(" ", "")]
                if any(var in str(parsed).lower() for var in field_variations):
                    score += 1.0
            return score / len(required_fields)

        except json.JSONDecodeError:
            # If not valid JSON, check for structured text
            required_keywords = ["classification", "root cause", "fix", "recommend"]
            found_keywords = sum(
                1 for keyword in required_keywords if keyword in analysis.lower()
            )
            return found_keywords / len(required_keywords) * 0.7  # penalty for non-JSON

    def _check_structure_completeness(self, analysis: str) -> float:
        """Check completeness of analysis structure."""
        if not analysis:
            return 0.0

        components = {
            "issue_identification": ["issue", "problem", "discrepancy", "error"],
            "root_cause": ["cause", "reason", "why", "source"],
            "recommendations": ["recommend", "suggest", "fix", "solution", "resolve"],
            "severity": ["critical", "high", "medium", "low", "severe", "minor"],
        }

        score = 0.0
        analysis_lower = analysis.lower()
        for keywords in components.values():
            if any(keyword in analysis_lower for keyword in keywords):
                score += 1.0
        return score / len(components)

    def _evaluate_root_cause_accuracy(
        self, analysis: str, expected_root_causes: list[str]
    ) -> float:
        """Evaluate accuracy of root cause identification."""
        if not expected_root_causes:
            return 1.0  # no ground truth to compare against
        if not analysis:
            return 0.0

        analysis_lower = analysis.lower()
        found_causes = 0
        for expected_cause in expected_root_causes:
            cause_keywords = expected_cause.lower().split()
            if any(keyword in analysis_lower for keyword in cause_keywords):
                found_causes += 1
        return found_causes / len(expected_root_causes)

    def _evaluate_recommendation_relevance(
        self, analysis: str, expected_issues: list[str]
    ) -> float:
        """Evaluate relevance of recommendations to identified issues."""
        if not expected_issues:
            return 1.0
        if not analysis:
            return 0.0

        analysis_lower = analysis.lower()

        issue_keywords: list[str] = []
        for issue in expected_issues:
            issue_keywords.extend(issue.lower().split())

        recommendation_patterns = [
            "recommend", "suggest", "fix", "solution", "resolve", "correct",
        ]
        has_recommendations = any(
            pattern in analysis_lower for pattern in recommendation_patterns
        )
        if not has_recommendations:
            return 0.3  # some credit for content, but no clear recommendations

        relevant_recommendations = sum(
            1 for keyword in issue_keywords if keyword in analysis_lower
        )
        max_relevance = len(set(issue_keywords))  # avoid double counting
        if max_relevance == 0:
            return 0.7  # has recommendations but hard to evaluate relevance
        return min(1.0, (relevant_recommendations / max_relevance) + 0.3)

    def evaluate_complete_pipeline(
        self, pipeline_result: dict[str, Any], ground_truth: dict[str, Any]
    ) -> ReconciliationMetrics:
        """Evaluate complete pipeline with all custom metrics."""
        financial_accuracy = self.evaluate_financial_accuracy(pipeline_result, ground_truth)
        discrepancy_detection = self.evaluate_discrepancy_detection(
            pipeline_result, ground_truth
        )
        analysis_quality = self.evaluate_analysis_quality(pipeline_result, ground_truth)

        weights = {"financial": 0.4, "detection": 0.35, "analysis": 0.25}
        overall_score = (
            financial_accuracy.amount_accuracy * weights["financial"]
            + discrepancy_detection.f1_score * weights["detection"]
            + analysis_quality.overall_quality * weights["analysis"]
        )

        return ReconciliationMetrics(
            financial_accuracy=financial_accuracy,
            discrepancy_detection=discrepancy_detection,
            analysis_quality=analysis_quality,
            overall_pipeline_score=overall_score,
        )

    def evaluate_batch(
        self,
        pipeline_results: list[dict[str, Any]],
        ground_truths: list[dict[str, Any]],
    ) -> list[ReconciliationMetrics]:
        """Evaluate a batch of pipeline results."""
        if len(pipeline_results) != len(ground_truths):
            raise ValueError("Pipeline results and ground truths must have same length")
        return [
            self.evaluate_complete_pipeline(result, gt)
            for result, gt in zip(pipeline_results, ground_truths, strict=True)
        ]

    def generate_metrics_report(self, metrics: list[ReconciliationMetrics]) -> dict[str, Any]:
        """Generate comprehensive metrics report."""
        if not metrics:
            return {"error": "No metrics provided"}

        financial_scores = [m.financial_accuracy.amount_accuracy for m in metrics]
        detection_scores = [m.discrepancy_detection.f1_score for m in metrics]
        analysis_scores = [m.analysis_quality.overall_quality for m in metrics]
        overall_scores = [m.overall_pipeline_score for m in metrics]

        status_accuracies = [m.financial_accuracy.status_accuracy for m in metrics]
        tolerance_met_count = sum(1 for m in metrics if m.financial_accuracy.tolerance_met)

        return {
            "summary": {
                "total_evaluations": len(metrics),
                "average_scores": {
                    "financial_accuracy": sum(financial_scores) / len(financial_scores),
                    "discrepancy_detection": sum(detection_scores) / len(detection_scores),
                    "analysis_quality": sum(analysis_scores) / len(analysis_scores),
                    "overall_pipeline": sum(overall_scores) / len(overall_scores),
                    "status_accuracy": sum(status_accuracies) / len(status_accuracies),
                },
                "financial_tolerance_met": tolerance_met_count / len(metrics),
            },
            "detailed_breakdown": {
                "precision_recall": {
                    "avg_precision": sum(
                        m.discrepancy_detection.precision for m in metrics
                    ) / len(metrics),
                    "avg_recall": sum(m.discrepancy_detection.recall for m in metrics)
                    / len(metrics),
                    "avg_f1": sum(m.discrepancy_detection.f1_score for m in metrics)
                    / len(metrics),
                },
                "analysis_components": {
                    "json_compliance": sum(
                        m.analysis_quality.json_compliance for m in metrics
                    ) / len(metrics),
                    "structure_completeness": sum(
                        m.analysis_quality.structure_completeness for m in metrics
                    ) / len(metrics),
                    "root_cause_accuracy": sum(
                        m.analysis_quality.root_cause_accuracy for m in metrics
                    ) / len(metrics),
                    "recommendation_relevance": sum(
                        m.analysis_quality.recommendation_relevance for m in metrics
                    ) / len(metrics),
                },
            },
            "performance_distribution": {
                "high_performers": sum(1 for score in overall_scores if score >= 0.8),
                "medium_performers": sum(
                    1 for score in overall_scores if 0.6 <= score < 0.8
                ),
                "low_performers": sum(1 for score in overall_scores if score < 0.6),
            },
        }


def evaluate_reconciliation_pipeline(
    pipeline_results: list[dict],
    ground_truths: list[dict],
    financial_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Quick evaluation of reconciliation pipeline with custom metrics."""
    evaluator = CustomMetricsEvaluator(financial_tolerance=financial_tolerance)
    metrics = evaluator.evaluate_batch(pipeline_results, ground_truths)
    return evaluator.generate_metrics_report(metrics)
