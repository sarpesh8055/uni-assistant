"""Web fallback: when the documents don't cover a question, look on trusted university web pages.

Try it:  python -m src.web "Wann hat die Mensa geöffnet?"

Steps (each one can fail without breaking the answer: no pages found just means "I couldn't find this"):
  1. find_pages   - web search (DuckDuckGo, no API key) for each query version, prefixed with the
                    university's name; keep only results whose host is in WEB_DOMAINS
  2. fetch_pages  - download each page (HTML or PDF) and extract its text with the same code as ingest.py;
                    a redirect to another domain is refused
  3. web_hits     - chunk the text and rank the chunks by cosine similarity to the question versions
The hits look like document hits (source, page, text, dense_score) plus a `url`, so generate.py answers from
them with the same gate, prompt, citation check and judge.

Only allow-listed domains are used: the open web is full of outdated or wrong advice about German
universities, and an assistant that cites official pages must not quietly cite a forum instead.
"""
import sys
from urllib.parse import urlparse

from src.config import TOP_K, WEB_DOMAINS, WEB_MAX_PAGES
from src.ingest import chunk_text, clean_text, guess_language, html_to_text

SEARCH_PREFIX = "Uni Paderborn"   # "site:" filters are unreliable in the free search API; filter the results instead
USER_AGENT = "uni-assistant/0.3 (student project; RAG demo)"
MAX_CHUNKS_PER_PAGE = 60          # embedding runs on CPU: a 100-page PDF would take too long


def allowed(url: str, domains: list[str] = WEB_DOMAINS) -> bool:
    """True for https/http URLs on an allowed domain or its subdomains.
    "kw.uni-paderborn.de" is allowed; "uni-paderborn.de.evil.com" and "notuni-paderborn.de" are not."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme in ("http", "https") and any(host == d or host.endswith("." + d) for d in domains)


def ddg_search(query: str, max_results: int = 8) -> list[dict]:
    from ddgs import DDGS

    return DDGS().text(query, max_results=max_results)   # [{"title", "href", "body"}, ...]


def find_pages(queries: list[str], search=ddg_search, domains: list[str] = WEB_DOMAINS,
               max_pages: int = WEB_MAX_PAGES) -> list[dict]:
    """Unique allowed result pages for the query versions, best first, at most max_pages."""
    pages, seen = [], set()
    for q in queries:
        try:
            results = search(f"{SEARCH_PREFIX} {q}")
        except Exception:  # no results, rate limited, offline: try the next version
            continue
        for r in results or []:
            url = (r.get("href") or "").split("#")[0]
            if url and url not in seen and allowed(url, domains):
                seen.add(url)
                pages.append({"url": url, "title": (r.get("title") or url).strip()})
        if len(pages) >= max_pages:
            break
    return pages[:max_pages]


def fetch_pages(url: str, domains: list[str] = WEB_DOMAINS, timeout: int = 10) -> list[tuple[int, str]]:
    """(page number, raw text) for a web page (one "page 1") or a PDF (one entry per page)."""
    import requests

    r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    if not allowed(r.url, domains):
        raise ValueError(f"redirected off the allowed domains: {r.url}")
    if "pdf" in r.headers.get("content-type", "") or r.url.lower().endswith(".pdf"):
        import pymupdf

        with pymupdf.open(stream=r.content, filetype="pdf") as doc:
            return [(i, page.get_text()) for i, page in enumerate(doc, start=1)]
    return [(1, html_to_text(r.content))]


def web_hits(queries: list[str], score, k: int = TOP_K, search=ddg_search, fetch=fetch_pages,
             domains: list[str] = WEB_DOMAINS) -> list[dict]:
    """The k web chunks most similar to the question versions, at most 3 per page.
    `score(queries, texts) -> list[float]` is HybridRetriever.similarity (injectable for tests)."""
    chunks = []
    for page in find_pages(queries, search=search, domains=domains):
        try:
            parts = fetch(page["url"])
        except Exception:  # timeout, 404, blocked: skip this page
            continue
        n_page = 0
        for page_no, raw in parts:
            text = clean_text(raw)
            if len(text) < 50:
                continue
            for chunk in chunk_text(text):
                if n_page >= MAX_CHUNKS_PER_PAGE:
                    break
                chunks.append({"source": page["title"], "url": page["url"], "page": page_no,
                               "lang": guess_language(chunk), "text": chunk})
                n_page += 1
    if not chunks:
        return []
    scores = score(queries, [c["text"] for c in chunks])
    ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])
    best, per_page = [], {}
    for i in ranked:
        url = chunks[i]["url"]
        if per_page.get(url, 0) >= 3:
            continue
        per_page[url] = per_page.get(url, 0) + 1
        best.append({**chunks[i], "context": chunks[i]["text"], "dense_score": round(scores[i], 4)})
        if len(best) == k:
            break
    return best


if __name__ == "__main__":
    from src.retrieve import get_retriever

    question = " ".join(sys.argv[1:]) or "Wann hat die Mensa geöffnet?"
    for hit in web_hits([question], get_retriever().similarity):
        print(f"\n[cos {hit['dense_score']}] {hit['source']} ({hit['url']}) p.{hit['page']}")
        print(hit["text"][:300].replace("\n", " "), "...")
