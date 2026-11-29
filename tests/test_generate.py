from src.generate import NOT_FOUND_MESSAGE, answer, cited_numbers

HITS = [
    {"source": "po.pdf", "page": 12, "text": "Eine Prüfung kann zweimal wiederholt werden.", "dense_score": 0.88},
    {"source": "visa.pdf", "page": 3, "text": "Students may work 140 full days per year.", "dense_score": 0.84},
]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, q):
        return self.hits


def must_not_be_called(q, hits):
    raise AssertionError("LLM should not be called")


def test_cited_numbers_ignores_out_of_range_and_duplicates():
    assert cited_numbers("A [2]. B [1][2]. C [7].", n_sources=2) == [2, 1]


def test_retrieval_gate_refuses_without_calling_llm():
    low = [{**h, "dense_score": 0.6} for h in HITS]
    r = answer("Wie hoch ist die Miete?", retriever=FakeRetriever(low), llm=must_not_be_called, min_score=0.8)
    assert r["found"] is False and r["sources"] == []
    assert r["answer"] == NOT_FOUND_MESSAGE["de"]
    assert r["reason"].startswith("retrieval_gate")


def test_empty_retrieval_refuses():
    r = answer("anything at all?", retriever=FakeRetriever([]), llm=must_not_be_called)
    assert r["found"] is False


def test_llm_not_found_token_becomes_localized_refusal():
    r = answer("What is the pool opening time?", retriever=FakeRetriever(HITS),
               llm=lambda q, h: "NOT_FOUND", min_score=0.8)
    assert r == {"answer": NOT_FOUND_MESSAGE["en"], "found": False, "reason": "llm_not_found", "sources": [],
                 "origin": None, "queries": ["What is the pool opening time?"]}


def test_answer_without_citations_is_rejected():
    r = answer("How often can I retake an exam?", retriever=FakeRetriever(HITS),
               llm=lambda q, h: "You can retake it twice.", min_score=0.8)
    assert r["found"] is False and r["reason"] == "no_citations"


def test_only_cited_sources_are_returned_with_page():
    r = answer("How often can I retake an exam?", retriever=FakeRetriever(HITS),
               llm=lambda q, h: "You can retake a failed exam twice [1].", min_score=0.8)
    assert r["found"] is True
    assert [(s["source"], s["page"]) for s in r["sources"]] == [("po.pdf", 12)]
    assert "zweimal" in r["sources"][0]["snippet"]


def test_normalize_citations_handles_model_styles():
    from src.generate import normalize_citations
    assert normalize_citations("A【1】 B【2†L3-L5】 C [1, 3] D (Source 2)") == "A[1] B[2] C [1][3] D [2]"
    assert cited_numbers("Max 120 pages【1】.", n_sources=5) == [1]


def test_fullwidth_citation_answer_is_accepted_and_normalized():
    r = answer("What is the maximum length of the thesis?", retriever=FakeRetriever(HITS),
               llm=lambda q, h: "At most 120 pages【1】.", min_score=0.8)
    assert r["found"] is True and r["answer"] == "At most 120 pages[1]."


GOOD = lambda q, h: "You can retake a failed exam twice [1]."


def test_parse_verdict_handles_fences_and_garbage():
    from src.generate import parse_verdict
    assert parse_verdict('```json\n{"supported": false, "unsupported_claims": ["x"]}\n```') == \
        {"supported": False, "unsupported_claims": ["x"]}
    assert parse_verdict("no json here")["supported"] is None      # unknown is not a pass


def test_report_mode_attaches_verdict_but_keeps_answer():
    seen = {}
    def judge(text, hits):
        seen["hits"] = hits
        return '{"supported": false, "unsupported_claims": ["twice"]}'
    r = answer("How often?", retriever=FakeRetriever(HITS), llm=GOOD, min_score=0.8, verify="report", judge=judge)
    assert r["found"] is True and r["faithfulness"]["supported"] is False
    assert [h["source"] for h in seen["hits"]] == ["po.pdf"], "judge must only see the cited sources"


def test_enforce_mode_refuses_unsupported_answer():
    r = answer("How often?", retriever=FakeRetriever(HITS), llm=GOOD, min_score=0.8, verify="enforce",
               judge=lambda t, h: '{"supported": false, "unsupported_claims": ["twice"]}')
    assert r["found"] is False and r["reason"] == "unfaithful"


def test_enforce_mode_keeps_supported_and_unparseable_verdicts():
    for raw in ('{"supported": true, "unsupported_claims": []}', "judge crashed"):
        r = answer("How often?", retriever=FakeRetriever(HITS), llm=GOOD, min_score=0.8, verify="enforce",
                   judge=lambda t, h, raw=raw: raw)
        assert r["found"] is True


def test_off_mode_never_calls_judge():
    r = answer("How often?", retriever=FakeRetriever(HITS), llm=GOOD, min_score=0.8, verify="off",
               judge=lambda t, h: (_ for _ in ()).throw(AssertionError("judge called")))
    assert "faithfulness" not in r


def test_judge_sees_original_citation_numbers():
    """Regression: the judge used to see the cited sources renumbered 1..n, so an answer citing [2]
    pointed at a source the judge could not find and was wrongly marked unsupported."""
    from src.generate import build_context
    seen = {}

    def judge(text, hits):
        seen["ctx"] = build_context(hits)
        return '{"supported": true, "unsupported_claims": []}'

    answer("Can I work?", retriever=FakeRetriever(HITS), llm=lambda q, h: "Up to 140 full days [2].",
           min_score=0.8, verify="report", judge=judge)
    assert seen["ctx"].startswith("[2] (visa.pdf, page 3)")
    assert "[1]" not in seen["ctx"]


def test_previous_chunk_on_same_page_is_prepended_without_duplicating_overlap():
    from src.retrieve import with_previous_chunk
    rule = "(1) The number of examination attempts is limited to three."
    chunks = [
        {"source": "a.pdf", "page": 8, "text": "Other page text that must not leak in."},
        {"source": "a.pdf", "page": 9, "text": f"Section 43 Retakes. {rule}"},
        {"source": "a.pdf", "page": 9, "text": "examination attempts is limited to three. Deviating from this, General Education is unlimited."},
        {"source": "b.pdf", "page": 9, "text": "Another document."},
    ]
    ctx = with_previous_chunk(chunks, 2)
    assert ctx == f"Section 43 Retakes. {rule} Deviating from this, General Education is unlimited."
    assert with_previous_chunk(chunks, 1) == chunks[1]["text"], "previous page must not be added"
    assert with_previous_chunk(chunks, 3) == chunks[3]["text"], "other document must not be added"
    assert with_previous_chunk(chunks, 0) == chunks[0]["text"]


def test_llm_sees_context_but_falls_back_to_text():
    from src.generate import build_context
    ctx = build_context([{"source": "a.pdf", "page": 1, "text": "short", "context": "longer short"},
                         {"source": "b.pdf", "page": 2, "text": "plain"}])
    assert "longer short" in ctx and "plain" in ctx


# ---------------------------------------------------------------- multi-query and web fallback

class MultiRetriever(FakeRetriever):
    """Records which queries were searched. The original question (with typos) finds nothing similar
    enough; searching the corrected version as well does."""
    def __init__(self, hits):
        super().__init__(hits)
        self.searched = []

    def search(self, q):
        self.searched.append([q])
        return [{**h, "dense_score": 0.79} for h in self.hits]

    def search_many(self, queries):
        self.searched.append(list(queries))
        return self.hits


def cite_first(q, hits):
    return "Zweimal [1]."


def test_multi_query_searches_all_versions_and_rescues_a_typo_question():
    r = MultiRetriever(HITS)
    out = answer("wie oft darf ich ein prüfnug wiederhohlen", retriever=r, llm=cite_first, min_score=0.83,
                 verify="off", multi_query=True,
                 rewriter=lambda q: '{"corrected": "Wie oft darf ich eine Prüfung wiederholen?"}')
    assert r.searched == [["wie oft darf ich ein prüfnug wiederhohlen", "Wie oft darf ich eine Prüfung wiederholen?"]]
    assert out["found"] and out["origin"] == "documents"
    assert out["queries"][1] == "Wie oft darf ich eine Prüfung wiederholen?"


def test_without_multi_query_the_typo_question_is_refused():
    out = answer("wie oft darf ich ein prüfnug wiederhohlen", retriever=MultiRetriever(HITS), llm=must_not_be_called,
                 min_score=0.83, verify="off", multi_query=False)
    assert not out["found"] and out["reason"].startswith("retrieval_gate")


def test_multi_query_with_failing_rewriter_still_answers_with_the_original():
    def broken(q):
        raise RuntimeError("quota")

    r = MultiRetriever(HITS)
    answer("How often can I retake?", retriever=r, llm=cite_first, min_score=0.5, verify="off",
           multi_query=True, rewriter=broken)
    assert r.searched == [["How often can I retake?"]]   # plain search, no crash


WEB_HITS = [{"source": "Mensa – Studierendenwerk", "url": "https://stwpb.de/mensa", "page": 1,
             "text": "Die Mensa ist Mo–Fr von 11 bis 14 Uhr geöffnet.", "dense_score": 0.88}]


def test_web_fallback_answers_when_documents_dont_cover_it_and_labels_the_origin():
    seen = {}

    def web_search(queries):
        seen["queries"] = queries
        return WEB_HITS

    def llm(q, hits):
        return "NOT_FOUND" if hits is HITS else "Mo–Fr 11–14 Uhr [1]."

    out = answer("Wann hat die Mensa geöffnet?", retriever=FakeRetriever(HITS), llm=llm, min_score=0.8,
                 verify="off", web=True, web_search=web_search)
    assert out["found"] and out["origin"] == "web"
    assert out["sources"] == [{"n": 1, "source": "Mensa – Studierendenwerk", "page": 1,
                               "snippet": WEB_HITS[0]["text"], "url": "https://stwpb.de/mensa"}]
    assert seen["queries"] == ["Wann hat die Mensa geöffnet?"]


def test_web_fallback_is_not_used_when_documents_answer_or_when_off():
    def web_search(queries):
        raise AssertionError("web should not be searched")

    out = answer("Wie oft?", retriever=FakeRetriever(HITS), llm=cite_first, min_score=0.8, verify="off",
                 web=True, web_search=web_search)
    assert out["origin"] == "documents"
    out = answer("Wann hat die Mensa geöffnet?", retriever=FakeRetriever(HITS), llm=lambda q, h: "NOT_FOUND",
                 min_score=0.8, verify="off", web=False, web_search=web_search)
    assert not out["found"] and "web_reason" not in out


def test_web_fallback_failures_keep_the_documents_refusal():
    def down(queries):
        raise ConnectionError("offline")

    out = answer("Wann hat die Mensa geöffnet?", retriever=FakeRetriever(HITS), llm=lambda q, h: "NOT_FOUND",
                 min_score=0.8, verify="off", web=True, web_search=down)
    assert not out["found"] and out["reason"] == "llm_not_found" and out["web_reason"] == "web_error (ConnectionError)"

    weak = [{**WEB_HITS[0], "dense_score": 0.5}]   # web pages found, but not similar enough: same gate
    out = answer("Wann hat die Mensa geöffnet?", retriever=FakeRetriever(HITS), llm=lambda q, h: "NOT_FOUND",
                 min_score=0.8, verify="off", web=True, web_search=lambda qs: weak)
    assert not out["found"] and out["web_reason"].startswith("retrieval_gate")


def test_unfaithful_answer_does_not_fall_back_to_the_web():
    def web_search(queries):
        raise AssertionError("an unfaithful answer must not be hidden behind a web answer")

    out = answer("Wie oft?", retriever=FakeRetriever(HITS), llm=cite_first, min_score=0.8, verify="enforce",
                 judge=lambda t, h: '{"supported": false, "unsupported_claims": ["Zweimal"]}',
                 web=True, web_search=web_search)
    assert out["reason"] == "unfaithful"


def test_build_context_shows_the_url_of_web_sources():
    from src.generate import build_context

    assert build_context(WEB_HITS).startswith("[1] (Mensa – Studierendenwerk, https://stwpb.de/mensa, page 1)\n")
