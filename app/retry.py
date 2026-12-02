"""Retry Groq calls on 429 and 5xx with exponential backoff and full jitter."""
import logging
import random
import time

from groq import APIConnectionError, APIStatusError, RateLimitError

log = logging.getLogger(__name__)
MAX_RETRIES, BASE_DELAY, MAX_DELAY = 6, 1.0, 30.0


class RetriesExhausted(Exception):
    pass


class DailyQuotaExceeded(RetriesExhausted):
    pass


def _retry_after(err: APIStatusError) -> float | None:
    value = err.response.headers.get("retry-after")
    try:
        return float(value) if value else None
    except ValueError:
        return None


def with_backoff(call, *args, **kwargs):
    for attempt in range(MAX_RETRIES):
        try:
            return call(*args, **kwargs)
        except RateLimitError as err:                       # 429
            details = err.body.get("error") if isinstance(err.body, dict) else None
            message = str(details.get("message", "")).casefold() if isinstance(details, dict) else ""
            if "tokens per day" in message or "requests per day" in message:
                raise DailyQuotaExceeded("Groq daily quota reached") from err
            wait = _retry_after(err) or random.uniform(0, min(MAX_DELAY, BASE_DELAY * 2 ** attempt))
        except APIStatusError as err:
            if err.status_code < 500:
                raise                                       # 400, 401 etc: retrying won't help
            wait = random.uniform(0, min(MAX_DELAY, BASE_DELAY * 2 ** attempt))
        except APIConnectionError:
            wait = random.uniform(0, min(MAX_DELAY, BASE_DELAY * 2 ** attempt))
        log.warning("Attempt %d failed, waiting %.1f s", attempt + 1, wait)
        time.sleep(wait)
    raise RetriesExhausted(f"gave up after {MAX_RETRIES} tries")
