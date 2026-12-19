"""agent loop. The LLM chooses searches and pages; Prompt 2 then judges the evidence."""
import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
import httpx

from groq import APIError, Groq

from app.calllog import log_call
from app.config import settings
from app.credibility import Corroboration, publisher_group, score_evidence
from app.passages import relevant_text
from app.retry import DailyQuotaExceeded, RetriesExhausted, with_backoff
from app.schemas import Evidence, SampleVerdict
from app.tools.fact_check import search_fact_checks
from app.tools.reader import fetch_page
from app.tools.search import search
from app.verify import PROMPT, ask_llm, ask_structured, check_citations, format_evidence

log = logging.getLogger(__name__)
client = Groq(api_key=settings.groq_api_key, max_retries=0)

MAX_ROUNDS = 3        # model turns that may call tools
MAX_EVIDENCE = 8      # keeps the final prompt under Groq's 8K tokens per minute
MAX_CHARS = 1500
SAMPLE_TEMPERATURE = 0.65
RESEARCH_DIRECTIONS = (
    "Start with primary sources, including original records or official statements.",
    "Rephrase the claim as search terms and look for independent reporting that may contradict it.",
    "Search for the specific details that would distinguish a true claim from a similar false one.",
)


PROMPTS = Path(__file__).parent / "prompts"
SYSTEM = (PROMPTS / "research.md").read_text(encoding="utf-8")
CORROBORATE = (PROMPTS / "corroborate.md").read_text(encoding="utf-8")

TOOLS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web. Returns up to 5 results, each with an evidence id, title, URL and snippet.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_page",
        "description": "Read the passages of a URL from an earlier search result that are most relevant to the claim.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "wikipedia_summary",
        "description": "Get the opening summary of an English Wikipedia article by its exact title.",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}}},
]


class Agent:
    def __init__(self, claim: str | None = None, *,
                 reserve_query: Callable[[str], bool] | None = None) -> None:
        self.claim = claim                            # None: keep the start of each page, no retrieval
        self.evidence: list[Evidence] = []
        self.passage_urls: set[str] = set()           # evidence holding passages picked from the full page
        self.trace: list[str] = []
        self.reserve_query = reserve_query

    def _add(self, url: str, title: str, text: str, published_at: date | None = None,
             *, passages: bool = False) -> str:
        """Store text as evidence (one item per URL) and return its id."""
        text = text[:MAX_CHARS]
        for e in self.evidence:
            if e.url == url:
                # passages beat a search snippet even when shorter; otherwise keep the longer text
                if passages or (url not in self.passage_urls and len(text) > len(e.text)):
                    e.text = text
                    if passages:
                        self.passage_urls.add(url)
                    e.published_at = published_at or e.published_at
                elif e.published_at is None:
                    e.published_at = published_at
                return e.id
        if len(self.evidence) >= MAX_EVIDENCE:
            return "not stored, evidence limit reached"
        eid = f"E{len(self.evidence) + 1}"
        self.evidence.append(Evidence(id=eid, url=url, title=title, text=text, published_at=published_at))
        if passages:
            self.passage_urls.add(url)
        return eid

    def web_search(self, query: str, **_extra: object) -> str:
        if self.reserve_query is not None and not self.reserve_query(query):
            return "This search query was already used for this claim. Try different wording or another angle."
        lines = []
        for r in search(query, max_results=5):
            eid = self._add(r.url, r.title, r.content, r.published_at)
            published = f"\nPublished: {r.published_at.isoformat()}" if r.published_at is not None else ""
            lines.append(f"[{eid}] {r.title}\n{r.url}{published}\n{r.content[:300]}")
        return "\n\n".join(lines) or "No results."

    def fact_check_lookup(self, query: str) -> str:
        matches = search_fact_checks(query)
        if not matches:
            return "No published fact-check reviews found for this query."
        return "\n\n".join(
            f"{match.title[:160] or 'Published fact-check review'}\n{match.url}\n"
            f"Matched claim: {match.claim[:300]}\n"
            f"Publisher: {match.publisher[:100] or 'Unknown'}\n"
            f"Publisher rating: {match.rating[:160] or 'Unavailable'}\n"
            f"Review date: {match.review_date[:40] or 'Unavailable'}"
            for match in matches
        )

    def read_page(self, url: str) -> str:
        page = fetch_page(url)
        if not page:
            return "Could not read that page."
        if self.claim is None:
            text = page.text[:MAX_CHARS]
        else:
            text = relevant_text(self.claim, page.text, MAX_CHARS)
        eid = self._add(page.url, page.url, text, page.published_at, passages=self.claim is not None)
        published = f"Published: {page.published_at.isoformat()}\n" if page.published_at is not None else ""
        return f"[{eid}] {published}{text}"

    def wikipedia_summary(self, title: str) -> str:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}"
        r = httpx.get(url, timeout=10, follow_redirects=True,
                      headers={"User-Agent": "pramaan-factchecker/0.1"})
        if r.status_code != 200:
            return f"No Wikipedia article titled {title!r}."
        data = r.json()
        extract = data.get("extract", "")
        page = data.get("content_urls", {}).get("desktop", {}).get("page", url)
        eid = self._add(page, data.get("title", title), extract)
        return f"[{eid}] {extract}"

    def call_tool(self, name: str, arguments: str) -> str:
        tools = {"web_search": self.web_search, "read_page": self.read_page,
                 "wikipedia_summary": self.wikipedia_summary,
                 "fact_check_lookup": self.fact_check_lookup}
        if name not in tools:
            return f"Unknown tool {name!r}."
        try:
            result = tools[name](**json.loads(arguments or "{}"))
        except Exception as err:                      # the model sees the failure and adapts
            result = f"Tool failed: {type(err).__name__}: {err}"
        self.trace.append(f"{name}({arguments}) -> {result[:80]!r}")
        return result


def gather_evidence(claim: str, *, sample_index: int | None = None,
                    reserve_query: Callable[[str], bool] | None = None,
                    passage_retrieval: bool = True) -> Agent:
    agent = Agent(claim if passage_retrieval else None, reserve_query=reserve_query)
    research_input = f"Claim: {claim}"
    if sample_index is not None:
        research_input += f"\n\nResearch direction: {RESEARCH_DIRECTIONS[sample_index]}"
    if settings.google_fact_check_api_key and sample_index in (None, 0):
        lookup = agent.call_tool("fact_check_lookup", json.dumps({"query": claim}))
        research_input += f"\n\nPreliminary Google Fact Check lookup result:\n{lookup}"
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": research_input}]
    for round_no in range(1, MAX_ROUNDS + 1):
        started = time.perf_counter()
        resp = with_backoff(
            client.chat.completions.create,
            model=settings.verify_model,
            messages=messages,
            tools=TOOLS,
            tool_choice="required" if round_no == 1 else "auto",
            temperature=0.5 if sample_index is None else SAMPLE_TEMPERATURE,
        )
        log_call("llm", settings.verify_model, started, "ok",
                 tokens_in=resp.usage.prompt_tokens, tokens_out=resp.usage.completion_tokens,
                 step="agent", round=round_no)
        msg = resp.choices[0].message
        if not msg.tool_calls:                        # the model said DONE
            break
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name,
                                                      "arguments": tc.function.arguments}}
                                        for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            result = agent.call_tool(tc.function.name, tc.function.arguments)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        log.info("Round %d done, %d evidence items", round_no, len(agent.evidence))
    return agent


def agent_verify(claim: str, *, sample_index: int | None = None,
                 reserve_query: Callable[[str], bool] | None = None,
                 passage_retrieval: bool = True) -> tuple[SampleVerdict, Agent]:
    agent = gather_evidence(claim, sample_index=sample_index, reserve_query=reserve_query,
                            passage_retrieval=passage_retrieval)
    pairs = []
    publishers = {publisher_group(item.url) for item in agent.evidence if item.text.strip()} - {""}
    if len(publishers) >= 2:
        prompt = CORROBORATE.format(claim_text=claim, evidence_items=format_evidence(agent.evidence))
        try:
            pairs = ask_structured(prompt, Corroboration, "corroboration", temperature=0.0).pairs
        except DailyQuotaExceeded:
            raise
        except (APIError, RetriesExhausted, RuntimeError) as error:
            log.warning("Source corroboration unavailable (%s)", type(error).__name__)
    score_evidence(agent.evidence, pairs)
    prompt = PROMPT.format(claim_text=claim, evidence_items=format_evidence(agent.evidence))
    verdict = ask_llm(prompt, temperature=0.3 if sample_index is None else SAMPLE_TEMPERATURE)
    return check_citations(verdict, agent.evidence), agent


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    claims = sys.argv[1:] or [
        "The captain of India's 2011 Cricket World Cup winning team was born in Ranchi.",  # two-step, true
        "Mount Everest is located in Bhutan.",                                             # false
    ]
    for claim in claims:
        verdict, agent = agent_verify(claim)
        print(f"\nCLAIM: {claim}")
        for step in agent.trace:
            print(f"  tool: {step}")
        print(f"  -> {verdict.verdict}: {verdict.reasoning}")
        credibility = {item.id: item.credibility_score for item in agent.evidence}
        for c in verdict.citations:
            print(f"     [{c.evidence_id}] {c.url} (source credibility {credibility[c.evidence_id]:.2f}/1)"
                  f"\n         \"{c.snippet}\"")
