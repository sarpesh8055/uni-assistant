from src.retrieve import cap_per_source

CHUNKS = [{"source": s} for s in ["guide.pdf"] * 5 + ["visa.html", "rules.pdf"]]


def test_cap_lets_other_documents_in():
    # chunks 0-4 are all from one guide; with a cap of 3 the visa page (5) and rules (6) get the free slots
    assert cap_per_source([0, 1, 2, 3, 4, 5, 6], CHUNKS, k=5, cap=3) == [0, 1, 2, 5, 6]


def test_cap_off_keeps_plain_top_k():
    assert cap_per_source([0, 1, 2, 3, 4, 5, 6], CHUNKS, k=5, cap=0) == [0, 1, 2, 3, 4]


def test_fewer_candidates_than_k():
    assert cap_per_source([0, 1, 2, 3], CHUNKS, k=5, cap=3) == [0, 1, 2]


def _tiny_retriever():
    """A HybridRetriever on 3 hand-made chunks with a fake embedding model: no downloads needed."""
    import pytest

    np = pytest.importorskip("numpy")
    from src.retrieve import HybridRetriever

    vectors = {"exam": [1.0, 0.0, 0.0], "fee": [0.0, 1.0, 0.0], "visa": [0.0, 0.0, 1.0]}

    class FakeModel:
        def encode(self, texts, **kw):
            def vec(t):
                for word, v in vectors.items():
                    if word in t.lower():
                        return v
                return [0.0, 0.0, 0.0]
            return np.array(vec(texts)) if isinstance(texts, str) else np.array([vec(t) for t in texts])

    class FakeBM25:
        def get_scores(self, tokens):
            return np.array([float("exam" in tokens), float("fee" in tokens), float("visa" in tokens)])

    r = HybridRetriever.__new__(HybridRetriever)
    r.np, r.model, r.bm25, r.reranker_name, r._reranker = np, FakeModel(), FakeBM25(), "", None
    r.chunks = [{"source": f"{w}.pdf", "page": 1, "text": f"{w} rules"} for w in vectors]
    r.emb = np.array(list(vectors.values()))
    return r


def test_search_many_fuses_versions_and_keeps_the_best_cosine():
    r = _tiny_retriever()
    # the typo version matches nothing; the corrected version matches the exam chunk
    hits = r.search_many(["exma rules?", "exam rules?"], k=2)
    assert hits[0]["source"] == "exam.pdf" and hits[0]["dense_score"] == 1.0
    assert r.search("exma rules?", k=1)[0]["dense_score"] == 0.0


def test_similarity_scores_unindexed_texts_against_all_queries():
    r = _tiny_retriever()
    assert r.similarity(["fee?", "visa?"], ["the fee is 300", "exam info", "visa office"]) == [1.0, 0.0, 1.0]
