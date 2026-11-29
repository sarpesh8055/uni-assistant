"""Unit tests never call a real LLM or the web: features that would are switched off here, before
src.config is imported. load_dotenv() does not override variables that are already set, so a local
.env with MULTI_QUERY=on or WEB_FALLBACK=on doesn't leak into the tests. Tests that need a feature
pass it explicitly (e.g. answer(..., multi_query=True, rewriter=fake))."""
import os

os.environ["MULTI_QUERY"] = "off"
os.environ["WEB_FALLBACK"] = "off"
