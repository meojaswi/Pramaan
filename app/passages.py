"""Semantic passage retrieval: keep only the parts of a page that are closest to the claim."""
import logging
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import numpy as np

log = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge is trained with this prefix on the query side only; passages are embedded as they are.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNK_CHARS = 480        # three chunks and their separators fit in the agent's 1,500 characters
OVERLAP_CHARS = 100      # a fact on a chunk boundary appears whole in one of the two chunks
MIN_SCORE = 0.5          # below this for every chunk, nothing on the page matches the claim
MAX_GAP = 0.08           # drop passages scoring this much below the page's best one
CACHED_PAGES = 64
SEPARATOR = "\n[...]\n"

_SENTENCE = re.compile(r".+?(?:[.!?][\"'”’)\]]*(?=\s)|\n|$)", re.DOTALL)
_LOCK = Lock()           # voting passes run in parallel threads and share one model


@dataclass(frozen=True)
class Passage:
    text: str            # verbatim: page_text[start:end]
    start: int
    end: int
    score: float         # cosine similarity to the claim


@lru_cache(maxsize=1)
def embedder():
    """Load the model on first use. The import is slow, so it stays out of module load."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


def _embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def chunk_spans(text: str) -> list[tuple[int, int]]:
    """Split text into (start, end) chunks of whole sentences, each overlapping the previous one."""
    pieces = []
    for match in _SENTENCE.finditer(text):
        # a "sentence" longer than a chunk (a table, a PDF without full stops) is cut by length
        for start in range(match.start(), match.end(), CHUNK_CHARS):
            end = min(start + CHUNK_CHARS, match.end())
            if text[start:end].strip():
                pieces.append((start, end))

    spans, first = [], 0
    while first < len(pieces):
        last = first
        while last + 1 < len(pieces) and pieces[last + 1][1] - pieces[first][0] <= CHUNK_CHARS:
            last += 1
        spans.append((pieces[first][0], pieces[last][1]))
        if last + 1 == len(pieces):
            break
        following = last + 1
        # step back over trailing sentences that fit in the overlap, but always move forward
        while following - 1 > first and pieces[last][1] - pieces[following - 1][0] <= OVERLAP_CHARS:
            following -= 1
        first = following
    return spans


@lru_cache(maxsize=CACHED_PAGES)
def _page_vectors(page_text: str) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Chunk and embed a page once. Keyed by text, so a page that changed is embedded again."""
    spans = chunk_spans(page_text)
    return spans, _embed([page_text[start:end] for start, end in spans])


def top_passages(claim: str, page_text: str, k: int = 3) -> list[Passage]:
    """The k passages most similar to the claim, best first."""
    if not page_text.strip():
        return []
    with _LOCK:
        spans, vectors = _page_vectors(page_text)
        query = _embed([QUERY_PREFIX + claim])[0]
    scores = vectors @ query                 # unit vectors, so the dot product is the cosine
    return [Passage(page_text[slice(*spans[i])], *spans[i], float(scores[i]))
            for i in np.argsort(-scores, kind="stable")[:k]]


def relevant_text(claim: str, page_text: str, max_chars: int, k: int = 3) -> str:
    """Passages worth sending to the LLM, in page order, or the start of the page if none match."""
    try:
        passages = top_passages(claim, page_text, k)
    except Exception as err:                 # e.g. the model cannot be downloaded
        log.warning("Passage retrieval unavailable (%s), using the start of the page", type(err).__name__)
        return page_text[:max_chars]
    if not passages or passages[0].score < MIN_SCORE:
        return page_text[:max_chars]
    kept = [p for p in passages if p.score >= passages[0].score - MAX_GAP]

    merged: list[list[int]] = []             # overlapping chunks become one, so no text is sent twice
    for p in sorted(kept, key=lambda p: p.start):
        if merged and p.start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], p.end)
        else:
            merged.append([p.start, p.end])
    return SEPARATOR.join(page_text[start:end].strip() for start, end in merged)[:max_chars]


if __name__ == "__main__":
    from app.tools.reader import fetch_text

    if len(sys.argv) != 3:
        sys.exit('Usage: python -m app.passages "<claim>" <url>')
    page = fetch_text(sys.argv[2])
    if page is None:
        sys.exit("Could not read that page.")
    for passage in top_passages(sys.argv[1], page):
        print(f"{passage.score:.3f}  [{passage.start}:{passage.end}]\n{passage.text.strip()}\n")
    print(f"Page: {len(page)} chars. Sent to the LLM: {len(relevant_text(sys.argv[1], page, 1500))} chars.")
