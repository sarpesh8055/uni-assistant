"""MCP server: use the assistant as a tool from Claude Desktop, Claude Code or any other MCP client.

MCP (Model Context Protocol) is a standard way for an AI app to call outside tools. This server offers:
  ask(question)              - the full pipeline: search, answer with citations, checks (uses the LLM)
  search_documents(query, k) - only the search: the passages with file and page, no LLM, free
  list_sources()             - the documents and web pages the assistant knows, with their URLs

Run (stdio, the client starts it):
  .venv\\Scripts\\python.exe src\\mcp_server.py
Register with Claude Code (one line, absolute paths):
  claude mcp add uni-assistant -- C:\\path\\to\\uni-assistant\\.venv\\Scripts\\python.exe C:\\path\\to\\uni-assistant\\src\\mcp_server.py
Needs the index (python -m src.ingest && python -m src.index) and, for ask(), LLM_API_KEY in .env.

stdio rule: stdout carries the protocol, so nothing in here may print() to it. Logs go to stderr.
"""
import sys
from pathlib import Path

# started as a script (not with -m), so put the project root on sys.path for `import src`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from src.download import SOURCE_URLS  # noqa: E402

mcp = MCPServer(
    "uni-assistant",
    instructions=(
        "Answers questions about Paderborn University (exam regulations of the Electrical Systems Engineering "
        "master, enrolment, re-registration, fees, semester dates, health insurance, housing, visa) from "
        "official documents, in German or English, with file and page citations. Use `ask` for a checked "
        "answer; use `search_documents` to read the original passages yourself. found=false means the "
        "documents don't cover the question: say so instead of guessing."
    ),
)


@mcp.tool()
def ask(question: str) -> dict:
    """Answer a question about Paderborn University rules, deadlines or fees, in German or English.

    Returns `answer` (with [n] citations), `found` (false = not covered by the documents), `origin`
    ("documents" or "web"), and `sources`: the cited file, page and a snippet for each [n]."""
    from src.generate import answer

    result = answer(question)
    for s in result["sources"]:
        s.setdefault("url", SOURCE_URLS.get(s["source"]))
    return result


@mcp.tool()
def search_documents(query: str, k: int = 5) -> list[dict]:
    """Search the official documents (hybrid: meaning + keywords, German and English) and return the
    k best passages with file, page, similarity and the original URL. No LLM call: fast and free."""
    from src.retrieve import get_retriever

    hits = get_retriever().search(query, k=max(1, min(int(k), 20)))
    return [{"source": h["source"], "page": h["page"], "similarity": h["dense_score"],
             "url": SOURCE_URLS.get(h["source"]), "text": h["context"]} for h in hits]


@mcp.tool()
def list_sources() -> list[dict]:
    """The documents and web pages the assistant answers from, with their original URLs."""
    return [{"source": name, "kind": "web page" if name.endswith(".html") else "PDF", "url": url}
            for name, url in SOURCE_URLS.items()]


if __name__ == "__main__":
    mcp.run()   # stdio
