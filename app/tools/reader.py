"""Page reader: URL -> clean article text, or None. Never raises."""
import io
import logging
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlparse

import httpx
import trafilatura
from pypdf import PdfReader

from app.credibility import parse_published_at

log = logging.getLogger(__name__)

TIMEOUT = httpx.Timeout(10.0)     # seconds
MAX_BYTES = 5_000_000             # don't download anything bigger than 5 MB
MAX_CHARS = 20_000                # keep LLM prompts small
MIN_CHARS = 200                   # less than this is not a real article
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; FactCheckerBot/0.1)"}
_PUBLISHED_LABEL = re.compile(r"^published(?: on)?(?:\s*:\s*|\s+)", re.IGNORECASE)
_TIME_ZONE_SUFFIX = re.compile(r"\s+\([A-Z]{2,5}\)$")
_HEADER_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y")


@dataclass(frozen=True)
class Page:
    url: str
    text: str
    published_at: date | None


def _download(url: str) -> tuple[bytes, str, str] | None:
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True, headers=HEADERS) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()  #get the content-type header; return an empty string if missing.
            chunks, size = [], 0
            for chunk in resp.iter_bytes(): # iterate the resp body in chunks (method provided by HTTPX that lets you iterate over an HTTP response body in smaller chunks of bytes instead of reading the entire response at once)
                size += len(chunk)
                if size > MAX_BYTES:
                    log.warning("Too big, skipped: %s", url)
                    return None
                chunks.append(chunk)
            return b"".join(chunks), content_type, str(resp.url)


def _pdf_text(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _visible_publication_date(text: str) -> date | None:
    """Read a standalone date in the article header, before its body paragraphs."""
    dates = set()
    for line in text.lstrip().splitlines()[:6]:
        line = line.strip()
        if len(line) > 160:
            break
        value = _TIME_ZONE_SUFFIX.sub("", _PUBLISHED_LABEL.sub("", line))
        for layout in _HEADER_DATE_FORMATS:
            try:
                dates.add(datetime.strptime(value, layout).date())
            except ValueError:
                continue
            break
    return next(iter(dates)) if len(dates) == 1 else None


def fetch_page(url: str) -> Page | None:
    try:
        if urlparse(url).scheme not in ("http", "https"):
            return None
        downloaded = _download(url)
        if downloaded is None:
            return None
        data, content_type, final_url = downloaded
        published_at = None
        if "pdf" in content_type or urlparse(final_url).path.lower().endswith(".pdf"):
            text = _pdf_text(data)
        elif "html" in content_type or "xml" in content_type or not content_type:
            doc = trafilatura.bare_extraction(
                data, url=final_url, include_comments=False, include_tables=False,
                favor_precision=True, with_metadata=True,
                date_extraction_params={"original_date": True, "extensive_search": False},
            )
            if doc is None:
                return None
            text = doc.text
            published_at = parse_published_at(doc.date)
            if published_at is None and text:
                published_at = _visible_publication_date(text)
        else:
            log.info("Unsupported content type %s: %s", content_type, url)
            return None
    except Exception as err:          # network, HTTP 4xx/5xx, bad PDF, anything
        log.warning("Fetch failed %s: %s", url, err)
        return None

    if not text or len(text.strip()) < MIN_CHARS:
        return None
    return Page(final_url, text.strip()[:MAX_CHARS], published_at)


def fetch_text(url: str) -> str | None:
    page = fetch_page(url)
    return page.text if page is not None else None


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    urls = sys.argv[1:] or [
        "https://en.wikipedia.org/wiki/Chandrayaan-3",           # good HTML
        "https://www.bbc.com/news",                              # news page
        "https://arxiv.org/pdf/1803.05355",                      # PDF (the FEVER paper)
        "https://example.com",                                   # too short -> None
        "https://httpbin.org/status/404",                        # 404 -> None
        "https://httpbin.org/delay/15",                          # timeout -> None
        "https://this-domain-does-not-exist-12345.com",          # dead link -> None
        "ftp://example.com/file.txt",                            # wrong scheme -> None
    ]
    for url in urls:
        text = fetch_text(url)
        status = f"{len(text):>6} chars | {text[:70]!r}" if text else "  None"
        print(f"{status}\n    {url}")
