from __future__ import annotations

import json
import math
import re
import uuid
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.tracing import TraceBuilder, trace_store
from app.llm.providers import BaseLLMProvider, get_provider
from app.models import (
    EvalCaseResult,
    EvalRunRequest,
    EvalRunSummary,
    GoldenCase,
    QueryRequest,
)
from app.rag.pipeline import RAGPipeline

JUDGE_SYSTEM_PROMPT = """You are an objective LLM-as-a-Judge evaluating a RAG system.
Score the answer on two 1-5 scales:
- faithfulness (1-5): Are all claims in the Answer supported by the Context? (5 = fully grounded or proper abstention)
- relevance (1-5): Does the Answer directly and helpfully address the Question?
Return ONLY valid JSON: {"faithfulness": <number>, "relevance": <number>, "reasoning": "<short explanation>"}."""


class JudgeVerdict(BaseModel):
    faithfulness: float = Field(ge=1.0, le=5.0)
    relevance: float = Field(ge=1.0, le=5.0)
    reasoning: str


def compute_recall_at_k(retrieved_titles: List[str], expected_titles: List[str]) -> float:
    if not expected_titles:
        return 1.0
    retrieved_set = set(retrieved_titles)
    hits = sum(1 for t in expected_titles if t in retrieved_set)
    return round(hits / len(expected_titles), 4)


def compute_mrr(retrieved_titles: List[str], expected_titles: List[str]) -> float:
    if not expected_titles:
        return 1.0
    expected_set = set(expected_titles)
    for rank, title in enumerate(retrieved_titles, start=1):
        if title in expected_set:
            return round(1.0 / rank, 4)
    return 0.0


def _parse_judge_json(raw: str) -> JudgeVerdict:
    try:
        data = json.loads(raw)
        return JudgeVerdict(**data)
    except Exception:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return JudgeVerdict(**data)
            except Exception:
                pass
    return JudgeVerdict(
        faithfulness=3.0,
        relevance=3.0,
        reasoning="Fallback verdict: judge output could not be parsed as JSON.",
    )


async def judge_answer(
    provider: BaseLLMProvider,
    query: str,
    answer: str,
    context_text: str,
) -> JudgeVerdict:
    prompt = f"Question: {query}\nAnswer: {answer}\nContext: {context_text}"
    raw = await provider.chat(JUDGE_SYSTEM_PROMPT, prompt, json_mode=True, temperature=0.0)
    return _parse_judge_json(raw)


def load_golden_set(path: Optional[Path] = None) -> List[GoldenCase]:
    target = path or Path(__file__).resolve().parents[2] / "data" / "golden_set.json"
    with target.open("r", encoding="utf-8") as f:
        items = json.load(f)
    return [GoldenCase(**item) for item in items]


class EvalRunner:
    """Executes golden-set evaluations and stores run history."""

    def __init__(self) -> None:
        self._history: List[EvalRunSummary] = []

    def list_runs(self) -> List[EvalRunSummary]:
        return list(self._history)

    async def run(
        self,
        pipeline: RAGPipeline,
        req: EvalRunRequest,
        cases: Optional[List[GoldenCase]] = None,
    ) -> EvalRunSummary:
        cfg = get_settings()
        provider = get_provider(req.provider, req.model, cfg)
        golden_cases = cases or load_golden_set()

        tracer = TraceBuilder(
            operation="eval.run",
            query=f"golden_set ({len(golden_cases)} cases)",
            provider=provider.name,
            model=provider.model,
        )

        results: List[EvalCaseResult] = []
        latencies: List[float] = []

        for case in golden_cases:
            with tracer.span(f"case.{case.case_id}"):
                rag_resp = await pipeline.query(
                    QueryRequest(
                        query=case.query,
                        mode=req.mode,
                        top_k=req.top_k,
                        provider=req.provider,
                        model=req.model,
                    )
                )
                retrieved_titles = [rc.chunk.doc_title for rc in rag_resp.retrieved_chunks]
                recall = compute_recall_at_k(retrieved_titles, case.expected_doc_titles)
                mrr = compute_mrr(retrieved_titles, case.expected_doc_titles)

                context_text = "\n".join(rc.chunk.text for rc in rag_resp.retrieved_chunks)
                verdict = await judge_answer(provider, case.query, rag_resp.answer, context_text)

                if case.should_abstain:
                    passed = rag_resp.abstained
                else:
                    keyword_ok = (
                        any(kw.lower() in rag_resp.answer.lower() for kw in case.expected_keywords)
                        if case.expected_keywords
                        else True
                    )
                    passed = (
                        not rag_resp.abstained
                        and recall >= 0.5
                        and verdict.faithfulness >= 3.5
                        and keyword_ok
                    )

                latencies.append(rag_resp.latency_ms)
                results.append(
                    EvalCaseResult(
                        case_id=case.case_id,
                        query=case.query,
                        passed=passed,
                        recall_at_k=recall,
                        mrr=mrr,
                        faithfulness=verdict.faithfulness,
                        relevance=verdict.relevance,
                        abstained=rag_resp.abstained,
                        should_abstain=case.should_abstain,
                        latency_ms=rag_resp.latency_ms,
                        judge_reasoning=verdict.reasoning,
                        answer_preview=rag_resp.answer[:220],
                    )
                )

        trace_store.add(tracer.finish(status="ok"))

        total = len(results)
        passed_count = sum(1 for r in results if r.passed)
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))

        summary = EvalRunSummary(
            run_id=uuid.uuid4().hex[:10],
            mode=req.mode,
            top_k=req.top_k,
            provider=provider.name,
            model=provider.model,
            total_cases=total,
            passed_cases=passed_count,
            pass_rate=round(passed_count / total, 4) if total else 0.0,
            avg_recall_at_k=round(sum(r.recall_at_k for r in results) / total, 4) if total else 0.0,
            avg_mrr=round(sum(r.mrr for r in results) / total, 4) if total else 0.0,
            avg_faithfulness=round(sum(r.faithfulness for r in results) / total, 2) if total else 0.0,
            avg_relevance=round(sum(r.relevance for r in results) / total, 2) if total else 0.0,
            p95_latency_ms=sorted_lat[p95_idx] if sorted_lat else 0.0,
            results=results,
        )
        self._history.insert(0, summary)
        return summary


eval_runner = EvalRunner()
