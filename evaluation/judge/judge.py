"""LLM-as-Judge evaluation for qualitative assessment of reconciliation responses.

Ported from v01 `extensions/evaluation/judge.py` into the merged
``evaluation/judge/`` location. Uses a local Ollama model to score
faithfulness, relevancy, completeness, and clarity on a 1–5 scale.
Configuration comes from ``evaluation.config`` (v01 pulled a separate
``extensions.config``).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

import ollama

from evaluation.config import config

logger = logging.getLogger(__name__)


class JudgmentCriterion(Enum):
    """Evaluation criteria for LLM judge."""

    FAITHFULNESS = "faithfulness"
    RELEVANCY = "relevancy"
    COMPLETENESS = "completeness"
    CLARITY = "clarity"


@dataclass
class JudgmentResult:
    """Result from LLM judge evaluation."""

    criterion: JudgmentCriterion
    score: int  # 1-5 scale
    reasoning: str
    confidence: float | None = None


@dataclass
class ComprehensiveJudgment:
    """Complete evaluation from LLM judge."""

    overall_score: float  # average of all criteria
    individual_scores: dict[str, JudgmentResult]
    summary: str


_CRITERION_INSTRUCTIONS = {
    JudgmentCriterion.FAITHFULNESS: """
FAITHFULNESS: Evaluate how well the response is supported by the provided context and SQL results.

Score 1: Response contains major hallucinations or contradicts the evidence
Score 2: Response has some unsupported claims or minor inaccuracies
Score 3: Response is mostly supported but has some unsupported details
Score 4: Response is well-supported with minor gaps
Score 5: Response is fully grounded in the provided evidence

Consider:
- Are numerical counts accurate compared to SQL results?
- Are business rules correctly cited from context?
- Does the response make claims not supported by evidence?
""",
    JudgmentCriterion.RELEVANCY: """
RELEVANCY: Evaluate how well the response addresses the specific query and reconciliation task.

Score 1: Response is off-topic or doesn't address the query
Score 2: Response partially addresses the query but misses key points
Score 3: Response addresses the query adequately but lacks focus
Score 4: Response is relevant and addresses most aspects of the query
Score 5: Response directly and comprehensively addresses all aspects of the query

Consider:
- Does the response focus on the specific invoice reconciliation issues?
- Are the identified discrepancies relevant to the query?
- Does the analysis help with the reconciliation task?
""",
    JudgmentCriterion.COMPLETENESS: """
COMPLETENESS: Evaluate whether the response covers all important aspects of the reconciliation analysis.

Score 1: Response misses most critical reconciliation aspects
Score 2: Response covers some aspects but has significant gaps
Score 3: Response covers main aspects but misses some details
Score 4: Response is comprehensive with minor omissions
Score 5: Response thoroughly covers all relevant reconciliation aspects

Consider:
- Are all types of discrepancies (missing, duplicate, mismatched, failed) addressed?
- Is root cause analysis provided where appropriate?
- Are recommended fixes or next steps included?
""",
    JudgmentCriterion.CLARITY: """
CLARITY: Evaluate how clear, well-structured, and understandable the response is.

Score 1: Response is confusing, poorly structured, or hard to understand
Score 2: Response has structure but lacks clarity in key areas
Score 3: Response is generally clear but could be better organized
Score 4: Response is clear and well-structured with minor issues
Score 5: Response is exceptionally clear, well-organized, and easy to understand

Consider:
- Is the response logically organized?
- Are technical terms explained appropriately?
- Is the analysis easy to follow and actionable?
""",
}


class LLMJudge:
    """LLM-based judge for evaluating reconciliation response quality."""

    def __init__(self, model_name: str | None = None, ollama_host: str | None = None):
        self.model_name = model_name or config.judge_model
        self.ollama_host = ollama_host or config.ollama_host
        self._validate_model()

    def _validate_model(self) -> None:
        """Verify that the specified model is available in Ollama."""
        try:
            models = ollama.list()
            entries = models.get("models", []) if isinstance(models, dict) else getattr(
                models, "models", []
            )
            available_models = [
                entry.get("name") or entry.get("model")
                if isinstance(entry, dict)
                else getattr(entry, "model", None)
                for entry in entries
            ]
            available_models = [name for name in available_models if name]

            if self.model_name not in available_models:
                logger.warning(
                    "Model %s not found in Ollama. Available: %s",
                    self.model_name,
                    available_models,
                )
                if available_models:
                    self.model_name = available_models[0]
                    logger.info("Using fallback model: %s", self.model_name)
                else:
                    raise RuntimeError("No Ollama models available")
            else:
                logger.info("Using judge model: %s", self.model_name)
        except Exception as exc:
            logger.error("Failed to validate Ollama model: %s", exc)
            raise

    def _create_judgment_prompt(
        self,
        criterion: JudgmentCriterion,
        query: str,
        response: str,
        context: list[str] | None = None,
        sql_results: dict[str, Any] | None = None,
    ) -> str:
        """Create evaluation prompt for a specific criterion."""
        base_prompt = f"""You are an expert evaluator for invoice reconciliation systems.

Your task is to evaluate the following response based on the criterion: {criterion.value.upper()}

Query: {query}

Response to evaluate: {response}"""

        if context:
            base_prompt += "\n\nRetrieved context:\n" + "\n".join(
                f"- {chunk}" for chunk in context
            )
        if sql_results:
            base_prompt += (
                f"\n\nSQL Results (Ground Truth):\n{json.dumps(sql_results, indent=2)}"
            )

        base_prompt += _CRITERION_INSTRUCTIONS[criterion]

        base_prompt += """

Provide your evaluation in the following JSON format:
{
    "score": [1-5 integer],
    "reasoning": "Detailed explanation of your scoring decision",
    "key_strengths": ["list", "of", "strengths"],
    "key_weaknesses": ["list", "of", "weaknesses"]
}

Be objective and provide specific examples from the response to support your scoring."""

        return base_prompt

    @staticmethod
    def _parse_judgment_response(response_text: str) -> dict[str, Any]:
        """Parse JSON response from judge model (with regex fallback)."""
        try:
            start_idx = response_text.find("{")
            end_idx = response_text.rfind("}") + 1
            if start_idx != -1 and end_idx != 0:
                return json.loads(response_text[start_idx:end_idx])
            raise ValueError("No JSON found in response")
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Failed to parse judge response as JSON: %s", exc)
            score_match = re.search(r'score["\s:]+(\d)', response_text)
            if score_match:
                return {
                    "score": int(score_match.group(1)),
                    "reasoning": "Failed to parse full response",
                    "key_strengths": [],
                    "key_weaknesses": ["Unable to parse detailed evaluation"],
                }
            return {
                "score": 3,  # default neutral score
                "reasoning": "Failed to parse evaluation response",
                "key_strengths": [],
                "key_weaknesses": ["Evaluation parsing failed"],
            }

    def evaluate_response(
        self,
        query: str,
        response: str,
        context: list[str] | None = None,
        sql_results: dict[str, Any] | None = None,
        criteria: list[JudgmentCriterion] | None = None,
    ) -> ComprehensiveJudgment:
        """Evaluate a response across multiple criteria."""
        if criteria is None:
            criteria = list(JudgmentCriterion)

        individual_scores: dict[str, JudgmentResult] = {}
        total_score = 0

        for criterion in criteria:
            try:
                prompt = self._create_judgment_prompt(
                    criterion, query, response, context, sql_results
                )
                ollama_response = ollama.chat(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    options={
                        "temperature": 0.1,  # low temperature for consistent evaluation
                        "top_p": 0.9,
                        "num_predict": 500,
                    },
                )
                judgment_data = self._parse_judgment_response(
                    ollama_response["message"]["content"]
                )
                judgment = JudgmentResult(
                    criterion=criterion,
                    score=judgment_data["score"],
                    reasoning=judgment_data["reasoning"],
                )
                individual_scores[criterion.value] = judgment
                total_score += judgment.score
                logger.debug("Evaluated %s: %d/5", criterion.value, judgment.score)

            except Exception as exc:
                logger.error("Failed to evaluate criterion %s: %s", criterion.value, exc)
                judgment = JudgmentResult(
                    criterion=criterion,
                    score=3,
                    reasoning=f"Evaluation failed: {exc}",
                )
                individual_scores[criterion.value] = judgment
                total_score += 3

        overall_score = total_score / len(criteria) if criteria else 0

        high_scores = [k for k, v in individual_scores.items() if v.score >= 4]
        low_scores = [k for k, v in individual_scores.items() if v.score <= 2]
        summary_parts = []
        if high_scores:
            summary_parts.append(f"Strengths: {', '.join(high_scores)}")
        if low_scores:
            summary_parts.append(f"Areas for improvement: {', '.join(low_scores)}")
        summary = (
            "; ".join(summary_parts)
            if summary_parts
            else "Average performance across all criteria"
        )

        return ComprehensiveJudgment(
            overall_score=overall_score,
            individual_scores=individual_scores,
            summary=summary,
        )

    def quick_evaluate(
        self, query: str, response: str, context: list[str] | None = None
    ) -> float:
        """Quick evaluation focusing on faithfulness and relevancy (1-5 average)."""
        judgment = self.evaluate_response(
            query,
            response,
            context,
            criteria=[JudgmentCriterion.FAITHFULNESS, JudgmentCriterion.RELEVANCY],
        )
        return judgment.overall_score
