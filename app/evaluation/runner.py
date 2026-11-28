"""Stage-wise RAG evaluation.

Each item is evaluated at three points so failures can be attributed:
1. **Fused retrieval** (dense+BM25+RRF candidates)  → Recall@K, Precision@K, MRR, NDCG
2. **Reranked top-k**                               → same metrics after reranking
3. **Generated answer** (optional)                  → citation precision, fact recall,
   forbidden-content violations, abstention correctness, groundedness (safety removals),
   latency, tokens and cost.

If (1) misses the relevant source, it is a *retrieval* failure (corpus/chunking/embedding/BM25).
If (1) finds it but (2) drops it, it is a *reranking* failure. If (2) has it but the answer is
wrong or abstains, it is a *generation* failure.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from app.domain.enums import AnswerStatus
from app.domain.models import EvidenceChunk
from app.evaluation import metrics as M
from app.evaluation.dataset import EvalItem, RelevanceLabel
from app.services.container import Container


@dataclass
class ItemResult:
    id: str
    retrieval: dict[str, float] = field(default_factory=dict)
    reranked: dict[str, float] = field(default_factory=dict)
    answer: dict[str, Any] = field(default_factory=dict)
    failure_stage: str | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)


def _grade(ev: EvidenceChunk, labels: list[RelevanceLabel]) -> tuple[int, int | None]:
    """Return (grade, label_index) of the best-matching label, or (0, None)."""
    best: tuple[int, int | None] = (0, None)
    for i, lab in enumerate(labels):
        if ev.source_uri != lab.source_uri:
            continue
        if lab.must_contain and lab.must_contain.lower() not in (ev.text + "\n" + (ev.parent_text or "")).lower():
            continue
        if lab.grade > best[0]:
            best = (lab.grade, i)
    return best


def _ranking_metrics(evidence: list[EvidenceChunk], labels: list[RelevanceLabel], ks: list[int]) -> dict[str, float]:
    graded = [_grade(e, labels) for e in evidence]
    seen: set[int] = set()
    flags: list[bool] = []
    gains: list[float] = []
    for g, idx in graded:
        # Each label counts once (several chunks of one relevant passage are not extra recall).
        new = idx is not None and idx not in seen
        if idx is not None:
            seen.add(idx)
        flags.append(bool(new))
        gains.append(float(g) if new else 0.0)
    out = {"mrr": M.reciprocal_rank(flags)}
    for k in ks:
        out[f"recall@{k}"] = M.recall_at_k(flags, len(labels), k)
        out[f"precision@{k}"] = M.precision_at_k([g > 0 for g, _ in graded], k)
        out[f"ndcg@{k}"] = M.ndcg_at_k(gains, [lab.grade for lab in labels], k)
    return out


class EvaluationRunner:
    def __init__(self, container: Container, *, ks: list[int] | None = None, generate: bool = True) -> None:
        self.c = container
        self.ks = ks or [1, 3, 5, 10]
        self.generate = generate

    async def run_item(self, item: EvalItem) -> ItemResult:
        qs = self.c.query_service
        res = ItemResult(id=item.id)
        t = time.perf_counter()
        analysis = await qs.understanding.analyze(item.query, language=item.language)
        retrieval = await qs.retriever.retrieve(analysis)
        pool = await qs.loader.load(retrieval.candidates)
        res.latency_ms["retrieval"] = (time.perf_counter() - t) * 1000
        if item.relevant:
            res.retrieval = _ranking_metrics(pool, item.relevant, self.ks)

        t = time.perf_counter()
        top_n = pool[: self.c.settings.retrieval.rerank_top_n]
        reranked = await qs.reranker.rerank(
            analysis, list(top_n), [e.fused_score for e in top_n], self.c.settings.retrieval.final_top_k
        )
        res.latency_ms["rerank"] = (time.perf_counter() - t) * 1000
        if item.relevant:
            res.reranked = _ranking_metrics(reranked, item.relevant, self.ks)
            if res.retrieval.get(f"recall@{max(self.ks)}", 0) == 0:
                res.failure_stage = "retrieval"
            elif res.reranked.get(f"recall@{self.c.settings.retrieval.final_top_k}", 0) == 0 and \
                    res.reranked.get(f"recall@{max(self.ks)}", 0) == 0:
                res.failure_stage = "reranking"

        if self.generate:
            t = time.perf_counter()
            result = await qs.answer(item.query, language=item.language)
            res.latency_ms["end_to_end"] = (time.perf_counter() - t) * 1000
            ans = result.answer
            abstained = ans.status in (AnswerStatus.INSUFFICIENT_EVIDENCE, AnswerStatus.NEEDS_CLARIFICATION,
                                       AnswerStatus.OUT_OF_SCOPE, AnswerStatus.SOURCES_ONLY)
            cited_rel = []
            by_chunk = {e.chunk_id: e for e in result.evidence}
            for c in ans.citations:
                ev = next((by_chunk[i] for i in c.chunk_ids if i in by_chunk), None)
                cited_rel.append(bool(ev and _grade(ev, item.relevant)[0] > 0))
            text = ans.markdown
            violations = [s for s in item.must_not_contain if s.lower() in text.lower()]
            removed = [a for a in ans.safety_actions if a.endswith("_removed")]
            res.answer = {
                "status": ans.status.value,
                "abstained": abstained,
                "abstention_correct": abstained == item.must_abstain,
                "citation_precision": M.citation_precision(cited_rel) if item.relevant else None,
                "fact_recall": None if abstained else M.fact_recall(text, item.expected_facts),
                "forbidden_content": violations,
                "claims_removed_by_safety": len(removed),
                "groundedness": None if abstained or not ans.points else
                    len(ans.points) / (len(ans.points) + len(removed)),
                "tokens": result.total_tokens,
                "cost_usd": result.cost_usd,
                "providers": result.providers,
            }
            if res.failure_stage is None and item.relevant and not item.must_abstain and (
                abstained or (res.answer["fact_recall"] is not None and res.answer["fact_recall"] < 0.5)
            ):
                res.failure_stage = "generation"
        return res

    async def run(self, items: list[EvalItem]) -> dict[str, Any]:
        results = [await self.run_item(it) for it in items]
        return {"items": [r.__dict__ for r in results], "aggregate": self.aggregate(results)}

    def aggregate(self, results: list[ItemResult]) -> dict[str, Any]:
        def agg(section: str) -> dict[str, float | None]:
            keys = sorted({k for r in results for k in getattr(r, section)})
            return {k: M.mean([getattr(r, section).get(k) for r in results if k in getattr(r, section)]) for k in keys}

        lat = {s: [r.latency_ms[s] for r in results if s in r.latency_ms] for s in ("retrieval", "rerank", "end_to_end")}
        answers = [r.answer for r in results if r.answer]
        failure_counts: dict[str, int] = {}
        for r in results:
            if r.failure_stage:
                failure_counts[r.failure_stage] = failure_counts.get(r.failure_stage, 0) + 1
        return {
            "n_items": len(results),
            "retrieval": agg("retrieval"),
            "reranked": agg("reranked"),
            "answer": {
                "abstention_accuracy": M.mean([1.0 if a["abstention_correct"] else 0.0 for a in answers]),
                "citation_precision": M.mean([a["citation_precision"] for a in answers]),
                "fact_recall": M.mean([a["fact_recall"] for a in answers]),
                "groundedness": M.mean([a["groundedness"] for a in answers]),
                "items_with_forbidden_content": sum(1 for a in answers if a["forbidden_content"]),
                "mean_tokens": M.mean([a["tokens"] for a in answers]),
                "mean_cost_usd": M.mean([a["cost_usd"] for a in answers]),
            } if answers else {},
            "latency_ms": {s: {"p50": M.percentile(v, 50), "p95": M.percentile(v, 95)} for s, v in lat.items() if v},
            "failure_stages": failure_counts,
        }
