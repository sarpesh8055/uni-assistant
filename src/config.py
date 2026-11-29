"""Central settings so every script uses the same paths and models.

Most values can be overridden with environment variables, which makes eval
experiments a one-liner, e.g.  CHUNK_SIZE=500 python -m src.ingest
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Windows consoles default to cp1252 and crash on "✓", "§" or "ü" in print(). Force UTF-8.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"
BM25_FILE = PROCESSED_DIR / "bm25.pkl"

EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")


def _model_is_cached(repo_id: str) -> bool:
    """True if the Hugging Face cache already holds a snapshot of repo_id (checked without importing HF)."""
    hub_cache = os.getenv("HF_HUB_CACHE") or os.path.join(
        os.getenv("HF_HOME") or os.path.join(Path.home(), ".cache", "huggingface"), "hub"
    )
    snapshots = Path(hub_cache) / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    return snapshots.is_dir() and any(snapshots.iterdir())


# Once the embedding model is downloaded, don't ask the Hub for updates on every start: offline (or behind
# a flaky network) each check is retried ~5 times with back-off, which stalls startup for a minute or more.
# Must be set before huggingface_hub is imported. Set HF_HUB_OFFLINE=0 to force an update check.
if _model_is_cached(EMBED_MODEL):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
# The faithfulness judge can use a different (smaller, separately rate-limited) model.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "") or LLM_MODEL

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))       # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))  # characters shared between neighbouring chunks
TOP_K = int(os.getenv("TOP_K", 5))                    # chunks given to the LLM
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # hybrid | dense | sparse
# At most this many of the TOP_K chunks may come from one document, so one long PDF can't crowd out
# every other source. 3 fixed a crowded-out question with no regressions; 2 lost a page hit. 0 = off.
MAX_PER_SOURCE = int(os.getenv("MAX_PER_SOURCE", 3))

# Optional cross-encoder reranker: re-scores the top RERANK_CANDIDATES fused hits and keeps TOP_K.
# Empty = off. Multilingual options: BAAI/bge-reranker-v2-m3 (best, ~2 GB, slow on CPU),
# cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (small, fast).
RERANKER = os.getenv("RERANKER", "")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", 20))

# Abstention gate: if the best chunk's cosine similarity to the question is below
# this, we answer "I couldn't find this" WITHOUT calling the LLM. e5 scores are
# compressed (unrelated text often scores ~0.7), so tune this on your eval set:
# run `python -m eval.run_eval` and look at the "abstention" section.
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", 0.83))

# Faithfulness check: a second LLM call ("judge") verifies that every claim in the answer is backed by
# the sources it cites. off | report (attach verdict) | enforce (refuse unsupported answers).
# Costs one extra LLM call per answered question.
FAITHFULNESS_CHECK = os.getenv("FAITHFULNESS_CHECK", "off")


def _flag(name: str, default: str = "off") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "on", "true", "yes")


# Multi-query: before searching, one small LLM call rewrites the question: spelling fixed, translated
# DE <-> EN, plus a keyword version. All versions are searched and their rankings fused with RRF, so
# "wie oft darf ich ein prüfnug wiederhohlen" finds the same pages as the correctly spelled question.
# Off by default so eval runs and CI stay free and deterministic; switch it on in .env.
MULTI_QUERY = _flag("MULTI_QUERY")
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "") or JUDGE_MODEL

# Web fallback: if the documents don't cover a question, search the web, but keep only pages from
# WEB_DOMAINS, and answer from them with the same rules (gate, citations, judge). The UI labels such
# answers "from the web". The question is sent to the search engine (DuckDuckGo, no API key).
WEB_FALLBACK = _flag("WEB_FALLBACK")
WEB_DOMAINS = [d.strip().lower() for d in os.getenv("WEB_DOMAINS", "uni-paderborn.de,stwpb.de").split(",")
               if d.strip()]
WEB_MAX_PAGES = int(os.getenv("WEB_MAX_PAGES", 3))
