"""Tests for Reciprocal Rank Fusion."""

from rag_engine.hybrid import reciprocal_rank_fusion
from rag_engine.models import RetrievalMode, SearchResult


def _make_result(content: str, score: float, mode: RetrievalMode) -> SearchResult:
    return SearchResult(content=content, score=score, source="test", mode=mode)


class TestRRF:
    def test_single_list(self) -> None:
        results = [
            _make_result("A", 0.9, RetrievalMode.DENSE),
            _make_result("B", 0.7, RetrievalMode.DENSE),
        ]
        fused = reciprocal_rank_fusion([results], k=60, top_k=2)
        assert len(fused) == 2
        assert fused[0].content == "A"

    def test_deduplication(self) -> None:
        list1 = [_make_result("A", 0.9, RetrievalMode.DENSE)]
        list2 = [_make_result("A", 0.8, RetrievalMode.SPARSE)]
        fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=5)
        assert len(fused) == 1
        # RRF score should be sum of both contributions
        assert fused[0].score > 1.0 / (60 + 1)

    def test_interleaving(self) -> None:
        list1 = [
            _make_result("A", 0.9, RetrievalMode.DENSE),
            _make_result("B", 0.8, RetrievalMode.DENSE),
        ]
        list2 = [
            _make_result("C", 0.9, RetrievalMode.SPARSE),
            _make_result("A", 0.7, RetrievalMode.SPARSE),
        ]
        fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=3)
        # A appears in both lists, so should be ranked highest
        assert fused[0].content == "A"

    def test_top_k_limit(self) -> None:
        results = [_make_result(f"doc{i}", float(i), RetrievalMode.DENSE) for i in range(10)]
        fused = reciprocal_rank_fusion([results], k=60, top_k=3)
        assert len(fused) == 3

    def test_empty_lists(self) -> None:
        assert reciprocal_rank_fusion([], k=60, top_k=5) == []
        assert reciprocal_rank_fusion([[]], k=60, top_k=5) == []

    def test_output_mode_is_hybrid(self) -> None:
        list1 = [_make_result("A", 0.9, RetrievalMode.DENSE)]
        list2 = [_make_result("B", 0.8, RetrievalMode.SPARSE)]
        fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=5)
        assert all(r.mode == RetrievalMode.HYBRID for r in fused)
