from src.web import allowed, find_pages, web_hits

DOMAINS = ["uni-paderborn.de", "stwpb.de"]


def test_only_allow_listed_domains_and_their_subdomains():
    assert allowed("https://www.uni-paderborn.de/studium", DOMAINS)
    assert allowed("https://kw.uni-paderborn.de/x.pdf", DOMAINS)
    assert allowed("https://stwpb.de/gastronomie/", DOMAINS)
    assert not allowed("https://uni-paderborn.de.evil.com/", DOMAINS)
    assert not allowed("https://notuni-paderborn.de/", DOMAINS)
    assert not allowed("https://www.reddit.com/r/uni-paderborn.de", DOMAINS)
    assert not allowed("ftp://uni-paderborn.de/file", DOMAINS)
    assert not allowed("not a url", DOMAINS)


def test_find_pages_filters_dedupes_and_survives_search_errors():
    calls = []

    def search(q):
        calls.append(q)
        if "broken" in q:
            raise RuntimeError("No results found.")
        return [
            {"href": "https://stwpb.de/mensa/#hours", "title": "Mensa"},
            {"href": "https://www.some-blog.com/paderborn-tips", "title": "Blog"},
            {"href": "https://stwpb.de/mensa/", "title": "Mensa (duplicate)"},
            {"href": "https://www.uni-paderborn.de/mensa", "title": "Uni page"},
        ]

    pages = find_pages(["broken query", "Mensa Öffnungszeiten"], search=search, domains=DOMAINS, max_pages=3)
    assert [p["url"] for p in pages] == ["https://stwpb.de/mensa/", "https://www.uni-paderborn.de/mensa"]
    assert calls[0].startswith("Uni Paderborn ")   # searches are prefixed with the university's name


def test_web_hits_ranks_by_similarity_and_caps_chunks_per_page():
    long_text = "\n\n".join(f"Absatz {i}: Die Mensa ist montags bis freitags von 11 bis 14 Uhr geöffnet." * 10
                            for i in range(6))

    def search(q):
        return [{"href": "https://stwpb.de/mensa", "title": "Mensa"},
                {"href": "https://stwpb.de/cafete", "title": "Cafete"}]

    def fetch(url):
        if url.endswith("cafete"):
            raise TimeoutError("slow page")   # a page that fails is skipped
        return [(1, long_text)]

    def score(queries, texts):
        return [0.9 - i * 0.01 for i in range(len(texts))]

    hits = web_hits(["Wann hat die Mensa geöffnet?"], score, k=5, search=search, fetch=fetch,
                    domains=DOMAINS)
    assert len(hits) == 3                                  # at most 3 chunks per page
    assert all(h["url"] == "https://stwpb.de/mensa" and h["source"] == "Mensa" and h["page"] == 1 for h in hits)
    assert [h["dense_score"] for h in hits] == [0.9, 0.89, 0.88]


def test_web_hits_empty_when_nothing_is_found():
    assert web_hits(["x"], lambda q, t: [], search=lambda q: [], fetch=lambda u: []) == []
