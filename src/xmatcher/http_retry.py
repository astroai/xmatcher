"""Retry timing shared by the HTTP, S3 and Hugging Face readers of the mirror."""

from __future__ import annotations

import email.utils
import random
import time
from datetime import UTC

#: Delay used when a throttling answer carries no usable ``Retry-After``.
DEFAULT_DELAY_S = 1.0
#: Upper bound of one backoff wait, before jitter; it applies to a server's
#: ``Retry-After`` too.
BACKOFF_CAP_S = 60.0
#: Largest fraction of a backoff wait added at random, so parallel workers
#: throttled together do not all retry at the same instant.
JITTER_FRACTION = 0.1


def retry_after_seconds(value: str | None, *, now: float | None = None) -> float:
    """Seconds to wait for a ``Retry-After`` header value.

    RFC 9110 allows delta-seconds (``"120"``) or an HTTP-date
    (``"Wed, 21 Oct 2026 07:28:00 GMT"``); archives behind CDNs send the
    latter. A date in the past means "now" (0 s). A missing or unparsable
    value, including a date outside what the platform can convert, gives
    :data:`DEFAULT_DELAY_S`.
    """
    if not value:
        return DEFAULT_DELAY_S
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(text)
            if when.tzinfo is None:
                when = when.replace(tzinfo=UTC)
            seconds = when.timestamp() - (time.time() if now is None else now)
        except (TypeError, ValueError, OverflowError, OSError):
            return DEFAULT_DELAY_S
    if seconds != seconds:  # NaN
        return DEFAULT_DELAY_S
    return max(0.0, seconds)


def backoff_sleep(delay: float, attempt: int) -> None:
    """Sleep before retry ``attempt`` (0-based) after a wait of ``delay`` seconds.

    The wait is ``delay * 2**attempt`` capped at :data:`BACKOFF_CAP_S`, plus
    0.1 s, stretched by up to :data:`JITTER_FRACTION` at random. Jitter only
    lengthens the wait, so a server's ``Retry-After`` below the cap is always
    honoured. A longer ``Retry-After`` is cut to the cap: the request is
    retried sooner than asked and, if still throttled after the last
    attempt, fails, rather than holding a download worker for the server's
    whole window.
    """
    wait = min(delay * (2**attempt), BACKOFF_CAP_S) + 0.1
    time.sleep(wait * (1.0 + random.uniform(0.0, JITTER_FRACTION)))
