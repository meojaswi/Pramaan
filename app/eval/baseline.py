"""Baseline (a): the LLM labels the claim from memory, no search."""
from typing import Literal

from groq import Groq
from pydantic import BaseModel

from app.config import settings
from app.retry import with_backoff

client = Groq(api_key=settings.groq_api_key, max_retries=0)

PROMPT = """Label this claim using only your own knowledge.
- SUPPORTED: the claim is true.
- REFUTED: the claim is false.
- UNVERIFIABLE: you do not know enough to decide.

Claim: {claim}"""


class Guess(BaseModel):
    verdict: Literal["SUPPORTED", "REFUTED", "UNVERIFIABLE"]
    reasoning: str


def llm_only(claim: str) -> Guess:
    resp = with_backoff(
        client.chat.completions.create,
        model=settings.verify_model,          # same model as the verifier, so it is a fair fight
        messages=[{"role": "user", "content": PROMPT.format(claim=claim)}],
        temperature=0.3,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "guess", "schema": Guess.model_json_schema()}},
    )
    return Guess.model_validate_json(resp.choices[0].message.content)