"""Web search tool: one function, two backends (Tavily, SearXNG)."""
import sys

import httpx
from pydantic import BaseModel
from tavily import TavilyClient

from app.config import settings


class SearchResult(BaseModel):
    url: str
    title: str
    content: str            # snippet the agent will read as evidence
    score: float | None = None
    source: str             # "tavily" or "searxng"


def _search_tavily(query: str, max_results: int) -> list[SearchResult]:
    if not settings.tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY missing in .env")
    client = TavilyClient(api_key=settings.tavily_api_key)
    data = client.search(query=query, max_results=max_results, search_depth="basic")
    return [
        SearchResult(url=r["url"], title=r.get("title", ""), content=r.get("content", ""),
                     score=r.get("score"), source="tavily")
        for r in data.get("results", [])
    ]


def _search_searxng(query: str, max_results: int) -> list[SearchResult]:
    resp = httpx.get(f"{settings.searxng_url}/search",
                     params={"q": query, "format": "json"}, timeout=15)
    resp.raise_for_status()
    return [
        SearchResult(url=r["url"], title=r.get("title", ""), content=r.get("content", ""),
                     score=r.get("score"), source="searxng")
        for r in resp.json().get("results", [])[:max_results]
    ]


_BACKENDS = {"tavily": _search_tavily, "searxng": _search_searxng}


def search(query: str, max_results: int = 5, backend: str | None = None) -> list[SearchResult]:
    name = backend or settings.search_backend
    if name not in _BACKENDS:
        raise ValueError(f"Unknown search backend: {name}")
    return _BACKENDS[name](query, max_results)


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "Chandrayaan-3 landing date"
    for name in _BACKENDS:
        print(f"\n== {name} ==")
        for r in search(query, backend=name):
            print(f"- {r.title}\n  {r.url}\n  {r.content[:120]}")