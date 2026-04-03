"""Hybrid retrieval — fuses dense and sparse results via Reciprocal Rank Fusion.

RRF produces a single ranked list from multiple retrieval strategies without
needing to normalise their scores. Each result's contribution is 1/(k + rank),
where k is a tuning constant (default 60).

Reference: Cormack, Clarke & Buettcher (2009) — "Reciprocal Rank Fusion
outperforms Condorcet and individual Rank Learning Methods."
"""

from __future__ import annotations

from collections import defaultdict

from rag_engine.models import RetrievalMode, SearchResult


def reciprocal_rank_fusion(
    result_lists: list[list[SearchResult]],
    k: int = 60,
    top_k: int = 5,
) -> list[SearchResult]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF).

    Args:
        result_lists: Ranked result lists from different retrievers.
        k: RRF constant — higher values reduce the influence of top ranks.
        top_k: Number of final results to return.

    Returns:
        Merged, re-ranked list of SearchResults with RRF scores.
    """
    # Accumulate RRF scores keyed by content (deduplicated)
    scores: dict[str, float] = defaultdict(float)
    best_result: dict[str, SearchResult] = {}

    for results in result_lists:
        for rank, result in enumerate(results):
            rrf_score = 1.0 / (k + rank + 1)
            key = result.content[:200]  # dedup key
            scores[key] += rrf_score

            # Keep the result object with the higher original score
            if key not in best_result or result.score > best_result[key].score:
                best_result[key] = result

    # Sort by fused RRF score
    ranked_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]

    return [
        SearchResult(
            content=best_result[key].content,
            score=round(scores[key], 6),
            source=best_result[key].source,
            page=best_result[key].page,
            mode=RetrievalMode.HYBRID,
        )
        for key in ranked_keys
    ]
