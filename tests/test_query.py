from src.query import extract_json, rewrite_queries

TYPO = "wie oft darf ich ein prüfnug wiederhohlen"


def test_rewrite_adds_corrected_translated_and_keyword_versions_after_the_original():
    def rewriter(q):
        return ('```json\n{"corrected": "Wie oft darf ich eine Prüfung wiederholen?", '
                '"translation": "How often can I retake an exam?", '
                '"keywords": "Wiederholung Prüfung Anzahl Versuche"}\n```')

    assert rewrite_queries(TYPO, rewriter) == [
        TYPO,
        "Wie oft darf ich eine Prüfung wiederholen?",
        "How often can I retake an exam?",
        "Wiederholung Prüfung Anzahl Versuche",
    ]


def test_duplicates_and_empty_fields_are_dropped():
    def rewriter(q):
        return '{"corrected": "How often can I retake an exam", "translation": "", "keywords": null}'

    # "corrected" only differs from the original in case and punctuation
    assert rewrite_queries("how often can I retake an exam?", rewriter) == ["how often can I retake an exam?"]


def test_failing_or_garbage_rewriter_falls_back_to_the_original():
    def broken(q):
        raise RuntimeError("429 rate limit")

    assert rewrite_queries(TYPO, broken) == [TYPO]
    assert rewrite_queries(TYPO, lambda q: "Sure! Here are some queries: ...") == [TYPO]
    assert rewrite_queries(TYPO, lambda q: '["not", "an", "object"]') == [TYPO]


def test_extract_json():
    assert extract_json('Verdict: {"supported": true}') == {"supported": True}
    assert extract_json("{broken") == {}
    assert extract_json(None) == {}
