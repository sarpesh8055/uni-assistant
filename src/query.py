"""Multi-query: turn one question into several search queries before retrieval.

Try it:  python -m src.query "wie oft darf ich ein prüfnug wiederhohlen"

Why: a typo changes the words BM25 looks for and lowers the cosine score, which can push a question the
documents DO cover under the abstention gate ("I couldn't find this"). One small LLM call returns
  corrected   - the question with spelling fixed, same language
  translation - the question in the other language (the documents exist in German AND English)
  keywords    - a short keyword query with the official terms a regulation would use
All versions are searched and their rankings fused with RRF (retrieve.py, search_many).
If the rewrite fails for any reason, the original question alone is used: it never makes things worse.
"""
import json
import re
import sys

REWRITE_PROMPT = """You prepare search queries for a search over Paderborn University documents
(examination regulations, enrolment rules, fees, deadlines), written in German and English.
Do NOT answer the question and do NOT add facts. Reply with JSON only:
{"corrected": "<the question with spelling and grammar fixed, same language>",
 "translation": "<the corrected question translated: German to English, or English to German>",
 "keywords": "<a short German keyword query with the official terms, e.g. 'Wiederholung Prüfung Anzahl Versuche'>"}"""

FIELDS = ("corrected", "translation", "keywords")


def extract_json(raw: str) -> dict:
    """The first {...} block of a model reply as a dict; {} if there is none or it doesn't parse.
    Models sometimes wrap JSON in prose or code fences."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def call_rewriter(question: str) -> str:
    from src.config import REWRITE_MODEL
    from src.generate import get_client  # imported here: generate.py imports this module

    response = get_client().chat.completions.create(
        model=REWRITE_MODEL,
        temperature=0,
        messages=[{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}],
    )
    return (response.choices[0].message.content or "").strip()


def _key(q: str) -> str:
    return " ".join(re.findall(r"\w+", q.lower()))


def rewrite_queries(question: str, rewriter=call_rewriter, max_queries: int = 4) -> list[str]:
    """[original, corrected, translation, keywords] without duplicates. The original always comes first
    and is kept even if the rewrite fails, so this can only add recall."""
    queries = [question]
    try:
        data = extract_json(rewriter(question))
    except Exception:  # API down, quota used up, ...: search with the original question only
        return queries
    seen = {_key(question)}
    for field in FIELDS:
        value = data.get(field)
        if isinstance(value, str) and value.strip() and len(value) <= 500 and _key(value) not in seen:
            seen.add(_key(value))
            queries.append(value.strip())
    return queries[:max_queries]


if __name__ == "__main__":
    for q in rewrite_queries(" ".join(sys.argv[1:]) or "wie oft darf ich ein prüfnug wiederhohlen"):
        print(q)
