"""TAP service access built on pyvo, with bounded HTTP retries and timeouts.

Every HTTP request a :class:`pyvo.dal.TAPService` makes goes through a
retrying transport adapter: it always carries a timeout, retries rate limits
and transient 5xx answers with the :mod:`xmatcher.http_retry` policy (the one
the mirror uses), and never runs past the deadline of the enclosing query.
:func:`execute_tap_query` bounds a whole query (submission, polling, result
download) by ``timeout_s`` and raises on a result the service truncated.

``requests`` is imported on first use so ``xmatcher --help`` stays fast.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from typing import Any

from .exceptions import ArchiveUnreachableError, TapError
from .http_retry import BACKOFF_CAP_S, DEFAULT_DELAY_S, backoff_sleep, retry_after_seconds

logger = logging.getLogger(__name__)

#: Connect / read timeout of one HTTP request (seconds) when the client sets none.
CONNECT_TIMEOUT_S = 15.0
READ_TIMEOUT_S = 300.0
#: Shortest read timeout, whatever the client asks: PyVO gives a job's status
#: request 10 s, and a busy archive takes longer.
MIN_READ_TIMEOUT_S = 60.0
#: Attempts per HTTP request (rate limits, transient 5xx, dropped connections).
HTTP_ATTEMPTS = 5
#: Attempts to connect to a server that accepts no connection.
CONNECT_ATTEMPTS = 2
#: Status codes retried with ``Retry-After`` / exponential backoff.
RETRY_STATUSES = frozenset({429, 502, 503, 504})
#: Default budget of one TAP query (submit + run + fetch), in seconds.
DEFAULT_QUERY_TIMEOUT_S = 6 * 3600.0
#: TAPService objects kept for reuse (capabilities and table metadata).
SERVICE_CACHE_SIZE = 32

_POLL_INTERVAL_S = 0.5
_POLL_INTERVAL_MAX_S = 5.0

# Absolute ``time.monotonic()`` deadline of the query running in this context.
_deadline: ContextVar[float | None] = ContextVar("xmatcher_tap_deadline", default=None)
# Set when a query of the same :func:`run_queries` call failed: the others stop.
_stop: ContextVar[threading.Event | None] = ContextVar("xmatcher_tap_stop", default=None)


@contextlib.contextmanager
def _deadline_at(end: float) -> Iterator[None]:
    outer = _deadline.get()
    token = _deadline.set(end if outer is None else min(outer, end))
    try:
        yield
    finally:
        _deadline.reset(token)


def deadline(seconds: float) -> contextlib.AbstractContextManager[None]:
    """Bound every TAP/VizieR HTTP request in the block to ``seconds`` in total.

    A nested deadline never extends the enclosing one.
    """
    if not seconds > 0:
        raise ValueError("timeout must be a positive number of seconds")
    return _deadline_at(time.monotonic() + seconds)


def _remaining() -> float | None:
    end = _deadline.get()
    if end is None:
        return None
    left = end - time.monotonic()
    if left <= 0:
        import requests

        raise requests.Timeout("the query deadline expired")
    return left


def _request_timeout(timeout: Any) -> Any:
    """``(connect, read)`` seconds: the caller's or the defaults, never past the deadline."""
    connect, read = timeout if isinstance(timeout, tuple) else (None, timeout)
    connect = CONNECT_TIMEOUT_S if connect is None else connect
    read = READ_TIMEOUT_S if read is None else max(read, MIN_READ_TIMEOUT_S)
    left = _remaining()
    return (connect, read) if left is None else (min(connect, left), min(read, left))


def _sleep_before_retry(delay: float, attempt: int) -> None:
    left = _remaining()
    if left is not None and min(delay * (2**attempt) + 0.1, BACKOFF_CAP_S) >= left:
        import requests

        raise requests.Timeout("the query deadline expires before the next retry")
    backoff_sleep(delay, attempt)


def shown_url(url: str | None) -> str:
    """``url`` as logs, messages and directory names show it: without ``user:password@``."""
    parts = urllib.parse.urlsplit(url or "")
    return parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()


def unreachable_host(exc: BaseException | None) -> str | None:
    """The server ``exc`` could not connect to, or ``None`` for any other failure.

    A name that does not resolve, a refused connection and no answer to the
    connection count; a connection that was made and then failed does not.
    """
    import requests
    from urllib3.exceptions import NewConnectionError

    while exc is not None:
        if isinstance(exc, requests.ConnectionError):
            reason = getattr(exc.args[0] if exc.args else None, "reason", None)
            if isinstance(exc, requests.ConnectTimeout) or isinstance(reason, NewConnectionError):
                url = exc.request.url if exc.request is not None else None
                return urllib.parse.urlsplit(str(url or "")).hostname or "the archive"
        exc = exc.__cause__ or exc.__context__
    return None


def _retry_failure(exc: Exception, attempt: int, host: str) -> bool:
    """Whether to repeat a request that got no answer; says so when it is repeated."""
    unreachable = unreachable_host(exc)
    attempts = CONNECT_ATTEMPTS if unreachable else HTTP_ATTEMPTS
    if attempt >= attempts - 1:
        return False
    logger.warning(
        "%s %s; trying again (attempt %d of %d).",
        unreachable or host,
        "accepts no connection" if unreachable else "did not complete a request",
        attempt + 2,
        attempts,
    )
    logger.info("%s", exc)
    return True


def call_with_retry[T](fn: Callable[[], T], *, host: str) -> T:
    """Call ``fn``, a request to ``host``, under the :mod:`xmatcher.http_retry` policy.

    For clients that own their HTTP session (astroquery VizieR / XMatch):
    dropped connections, timeouts and HTTP 429/502/503/504 are retried with
    ``Retry-After`` or exponential backoff, within the enclosing
    :func:`deadline`.
    """
    import requests

    for attempt in range(HTTP_ATTEMPTS):
        try:
            return fn()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            response = exc.response
            if isinstance(exc, requests.HTTPError) and (
                response is None or response.status_code not in RETRY_STATUSES
            ):
                raise
            if response is None:
                if not _retry_failure(exc, attempt, host):
                    raise
                delay = DEFAULT_DELAY_S
            else:
                if attempt == HTTP_ATTEMPTS - 1:
                    raise
                delay = retry_after_seconds(response.headers.get("Retry-After"))
                logger.info("retrying after %s (attempt %d)", exc, attempt + 1)
            _sleep_before_retry(delay, attempt)
    raise AssertionError("unreachable")  # pragma: no cover


@functools.cache
def _adapter_class() -> type:
    import requests
    from requests.adapters import HTTPAdapter

    class RetryingAdapter(HTTPAdapter):
        """Transport adapter: default timeouts, retries, and the query deadline."""

        def send(self, request, stream=False, timeout=None, verify=True, cert=None, proxies=None):  # type: ignore[no-untyped-def]
            for attempt in range(HTTP_ATTEMPTS):
                try:
                    response = super().send(
                        request,
                        stream=stream,
                        timeout=_request_timeout(timeout),
                        verify=verify,
                        cert=cert,
                        proxies=proxies,
                    )
                except (requests.ConnectionError, requests.Timeout) as exc:
                    if not _retry_failure(
                        exc, attempt, urllib.parse.urlsplit(request.url).hostname or ""
                    ):
                        raise
                    delay = DEFAULT_DELAY_S
                else:
                    if response.status_code not in RETRY_STATUSES or attempt == HTTP_ATTEMPTS - 1:
                        return response
                    delay = retry_after_seconds(response.headers.get("Retry-After"))
                    logger.info(
                        "TAP request %s answered %d; retrying",
                        shown_url(request.url),
                        response.status_code,
                    )
                    response.close()
                _sleep_before_retry(delay, attempt)
            raise AssertionError("unreachable")  # pragma: no cover

    return RetryingAdapter


def retrying_session(session: Any | None = None) -> Any:
    """Mount the retrying adapter on ``session`` (a new one when ``None``).

    ``session`` must be a :class:`requests.Session` (for example an
    authenticated session from :mod:`xmatcher.auth`).
    """
    import requests

    if session is None:
        session = requests.Session()
    elif not isinstance(session, requests.Session):
        raise TypeError("auth_session must be a requests.Session")
    adapter_cls = _adapter_class()
    if not isinstance(session.get_adapter("https://"), adapter_cls):
        adapter = adapter_cls()
        session.mount("http://", adapter)
        session.mount("https://", adapter)
    return session


class _HostAuth:
    """A session's credentials, sent only to the services it was opened for.

    A TAP service names its job and result URLs itself, and they may point to
    another host.  Credentials for an ``https`` service never go over ``http``.
    """

    def __init__(self, auth: Any) -> None:
        self.auth = auth
        self.origins: set[tuple[str, str | None]] = set()

    def allow(self, url: str) -> None:
        parts = urllib.parse.urlsplit(url)
        self.origins |= {(parts.scheme, parts.hostname), ("https", parts.hostname)}

    def __call__(self, request: Any) -> Any:
        parts = urllib.parse.urlsplit(request.url)
        return self.auth(request) if (parts.scheme, parts.hostname) in self.origins else request


def _bind_credentials(session: Any, tap_url: str) -> None:
    """Restrict the credentials of ``session`` to the hosts of its services."""
    import requests

    auth = session.auth
    if auth is None:
        return
    if not isinstance(auth, _HostAuth):
        session.auth = auth = _HostAuth(
            requests.auth.HTTPBasicAuth(*auth) if isinstance(auth, tuple) else auth
        )
    auth.allow(tap_url)


_default_session: Any = None
_service_cache: OrderedDict[tuple[str, Any], Any] = OrderedDict()
_cache_lock = threading.Lock()


def get_tap_service(tap_url: str, auth_session: Any | None = None):
    """Return a (cached) pyvo TAPService for *tap_url* over a retrying session.

    The cache holds :data:`SERVICE_CACHE_SIZE` services, least recently used
    first out, keyed by URL and the session object itself (so a collected
    session can never be confused with a new one).  The credentials of
    ``auth_session`` are sent only to the hosts of the services opened with it.
    """
    import pyvo

    global _default_session
    key = (tap_url, auth_session)
    with _cache_lock:
        service = _service_cache.get(key)
        if service is not None:
            _service_cache.move_to_end(key)
            return service
        if auth_session is None:
            if _default_session is None:
                _default_session = retrying_session()
            session = _default_session
        else:
            session = retrying_session(auth_session)
            _bind_credentials(session, tap_url)
        try:
            service = pyvo.dal.TAPService(tap_url, session=session)
        except Exception as exc:
            raise TapError(f"Failed to connect to TAP service {shown_url(tap_url)}: {exc}") from exc
        logger.info("Connected to TAP service %s", shown_url(tap_url))
        _service_cache[key] = service
        while len(_service_cache) > SERVICE_CACHE_SIZE:
            _service_cache.popitem(last=False)
        return service


def _poll_job(job: Any, progress_cb: Callable[[str], None] | None, *, end: float) -> None:
    """Poll ``job.phase`` until it is terminal, surfacing transitions to the spinner.

    Replaces pyvo's blocking ``job.wait()`` so backend code can report
    state transitions ("queued" → "running") to the user.  The poll interval
    grows from 0.5 s to 5 s.  Raises :class:`TapError` when the job is still
    running at the ``time.monotonic()`` deadline ``end``, or when another query
    of the same :func:`run_queries` failed.
    """
    interval = _POLL_INTERVAL_S
    stop = _stop.get()
    while (phase := job.phase) not in ("COMPLETED", "ERROR", "ABORTED"):
        if progress_cb is not None:
            try:
                progress_cb(f"phase: {phase.lower()}")
            except Exception:  # noqa: BLE001 — never let a UI bug crash the download
                logger.debug("progress_cb raised; ignoring", exc_info=True)
        left = end - time.monotonic()
        if left <= 0:
            raise TapError(f"TAP job still {phase} at the query deadline; abandoned.")
        if stop is None:
            time.sleep(min(interval, left))
        elif stop.wait(min(interval, left)):
            raise TapError("TAP job abandoned: another query of the same download failed.")
        interval = min(interval * 1.5, _POLL_INTERVAL_MAX_S)


def run_queries[T](
    queries: Sequence[Callable[[], T]],
    *,
    at_once: int,
    done: Callable[[int], None] | None = None,
) -> list[T]:
    """The results of ``queries``, in their order, ``at_once`` running side by side.

    The first runs alone, so that what is wrong with all of them (a server
    that is down, a missing column) is found and reported once.  A failure or
    an interrupt stops the others, whose jobs are deleted.  ``done`` is called
    with the number of finished queries.
    """
    if not queries:
        return []
    first = queries[0]()
    if done is not None:
        done(1)
    if len(queries) == 1:
        return [first]
    stop = threading.Event()

    def run(query: Callable[[], T]) -> T:
        _stop.set(stop)
        return query()

    with ThreadPoolExecutor(max_workers=at_once) as pool:
        futures = [pool.submit(run, query) for query in queries[1:]]
        try:
            for count, future in enumerate(as_completed(futures), start=2):
                future.result()
                if done is not None:
                    done(count)
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return [first, *(future.result() for future in futures)]


def _job_failure(job: Any) -> str:
    """The phase a failed job ended in, and the reason the service gives for it."""
    import pyvo

    phase = job.phase
    try:
        job.raise_if_error()
    except pyvo.dal.DALQueryError as exc:
        reason = str(exc).removeprefix("Query Error: ").strip()
        return f"{phase}: {reason}" if reason else phase
    return phase


def _check_overflow(result: Any, maxrec: int | None) -> None:
    """Raise when the service truncated the result at its own row limit.

    A result of exactly ``maxrec`` rows is the cap the caller asked for.
    """
    if str(result.status[0]).upper() != "OVERFLOW":
        return
    rows = len(result)
    if maxrec is not None and rows == maxrec:
        return
    raise TapError(
        f"TAP result truncated by the service at {rows} rows (MAXREC overflow); "
        "narrow the query (smaller region or fewer rows) or mirror the table with "
        "'xmatcher sync', which pages through it."
    )


def execute_tap_query(
    tap_service,
    query: str,
    maxrec: int | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
    timeout_s: float = DEFAULT_QUERY_TIMEOUT_S,
    allow_truncated: bool = False,
):
    """Execute an ADQL query (async) and return the result as an astropy Table.

    PyVO deletes the submitted job on exit, including errors or cancellation
    (the deletion is not bound by the query deadline).  ``timeout_s`` bounds
    the query itself (submission, polling and result download); every HTTP
    request inside it carries a timeout and is retried under the
    :mod:`xmatcher.http_retry` policy.  A result the service truncated at its
    row limit raises :class:`TapError`, unless ``allow_truncated`` (for a
    caller that asks for the rest).

    ``progress_cb`` is invoked with short status strings at three points:
    on submission ("submitting TAP job"), every poll iteration
    ("phase: queued" / "phase: running" / ...), and on completion
    ("fetching N rows").  Pass :data:`None` for silent operation.
    """
    logger.debug("ADQL: %s", query)
    if not timeout_s > 0:
        raise ValueError("timeout_s must be a positive number of seconds")
    end = time.monotonic() + timeout_s
    try:
        with _deadline_at(end):
            job = tap_service.submit_job(query, maxrec=maxrec, language="ADQL")
        with job, _deadline_at(end):
            if progress_cb is not None:
                progress_cb("submitting TAP job")
            job.run()
            _poll_job(job, progress_cb, end=end)
            if job.phase != "COMPLETED":
                raise TapError(f"TAP job did not complete: {_job_failure(job)}")
            result = job.fetch_result()
            if not allow_truncated:
                _check_overflow(result, maxrec)
            table = result.to_table()
            for column in table.colnames:
                # CADC names a column as the query wrote it, quotes included.
                if len(column) > 2 and column[0] == column[-1] == '"':
                    table.rename_column(column, column[1:-1])
            if progress_cb is not None:
                progress_cb(f"fetching {len(table)} rows")
            return table
    except TapError:
        raise
    except Exception as exc:
        if host := unreachable_host(exc):
            raise ArchiveUnreachableError(host) from exc
        raise TapError(f"TAP query failed: {exc}") from exc
