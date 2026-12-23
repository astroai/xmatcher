"""TAP ownership checks use the real PyVO client over the local UWS protocol."""

import functools
import time
from unittest.mock import patch

import pytest
import pyvo

from xmatcher import tap
from xmatcher.exceptions import ArchiveUnreachableError, TapError

from . import tap_fake
from .tap_fake import FakeTAPServer, make_rows


def test_tap_success_deletes_only_its_own_job():
    server = FakeTAPServer(make_rows(3))
    try:
        service = pyvo.dal.TAPService(server.url)
        unrelated = service.submit_job("SELECT TOP 1 id FROM t ORDER BY id")
        try:
            result = tap.execute_tap_query(service, "SELECT TOP 3 id FROM t ORDER BY id")
            assert list(result["id"]) == [0, 1, 2]
            assert set(server.jobs) == {unrelated.job_id}
        finally:
            unrelated.delete()
    finally:
        server.shutdown()


def test_tap_server_error_deletes_its_job():
    server = FakeTAPServer(make_rows(3))
    try:
        service = pyvo.dal.TAPService(server.url)
        with (
            patch.object(tap_fake, "_JOB_XML", tap_fake._JOB_XML.replace("{phase}", "ERROR")),
            pytest.raises(TapError, match="did not complete: ERROR"),
        ):
            tap.execute_tap_query(service, "SELECT id FROM t")
        assert server.jobs == {}
    finally:
        server.shutdown()


@pytest.mark.parametrize("error", [RuntimeError("progress failed"), KeyboardInterrupt()])
def test_tap_callback_failure_or_cancel_deletes_its_job(error):
    server = FakeTAPServer(make_rows(3))
    try:
        service = pyvo.dal.TAPService(server.url)

        def interrupt(_status):
            raise error

        with pytest.raises(TapError if isinstance(error, Exception) else KeyboardInterrupt):
            tap.execute_tap_query(service, "SELECT id FROM t", progress_cb=interrupt)
        assert server.jobs == {}
    finally:
        server.shutdown()


@pytest.mark.filterwarnings("ignore:Results truncated")
def test_tap_overflow_raises_instead_of_returning_truncated_rows():
    server = FakeTAPServer(make_rows(3))
    server.status = "OVERFLOW"
    try:
        service = pyvo.dal.TAPService(server.url)
        with pytest.raises(TapError, match="truncated by the service at 3 rows"):
            tap.execute_tap_query(service, "SELECT id FROM t")
        # Exactly the cap the caller asked for is not a truncation.
        result = tap.execute_tap_query(service, "SELECT TOP 3 id FROM t ORDER BY id", maxrec=3)
        assert len(result) == 3
        assert server.jobs == {}
    finally:
        server.shutdown()


def test_tap_job_error_carries_the_service_message():
    server = FakeTAPServer(make_rows(3))
    try:
        service = pyvo.dal.TAPService(server.url)
        with pytest.raises(TapError, match=r"ERROR: Unknown column t\.\"id\""):
            tap.execute_tap_query(service, 'SELECT t."id" FROM t AS t ORDER BY t."id"')
        assert not server.jobs
    finally:
        server.shutdown()


def test_quoted_result_columns_lose_their_quotes():
    """CADC names a result column as the query wrote it."""
    server = FakeTAPServer([{"&quot;id&quot;": 1}], cols=("&quot;id&quot;",))
    try:
        result = tap.execute_tap_query(pyvo.dal.TAPService(server.url), 'SELECT "id" FROM t')
        assert result.colnames == ["id"]
    finally:
        server.shutdown()


def test_tap_job_past_its_timeout_raises_and_is_deleted():
    server = FakeTAPServer(make_rows(3))
    try:
        service = pyvo.dal.TAPService(server.url)
        with (
            patch.object(tap_fake, "_JOB_XML", tap_fake._JOB_XML.replace("{phase}", "EXECUTING")),
            pytest.raises(TapError, match="still EXECUTING"),
        ):
            tap.execute_tap_query(service, "SELECT id FROM t", timeout_s=0.3)
        assert server.jobs == {}
    finally:
        server.shutdown()


class _FakeResponse:
    def __init__(self, status: int, headers: dict | None = None) -> None:
        self.status_code = status
        self.headers = headers or {}
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_retrying_adapter_retries_rate_limits_with_a_timeout(monkeypatch):
    import requests
    from requests.adapters import HTTPAdapter

    answers = [_FakeResponse(503, {"Retry-After": "0"}), _FakeResponse(429), _FakeResponse(200)]
    seen = []

    def fake_send(self, request, **kwargs):
        seen.append(kwargs["timeout"])
        return answers.pop(0)

    sleeps = []
    monkeypatch.setattr(HTTPAdapter, "send", fake_send)
    monkeypatch.setattr(tap, "backoff_sleep", lambda delay, attempt: sleeps.append(delay))
    adapter = tap._adapter_class()()
    request = requests.Request("GET", "https://tap.example.org/tap/tables").prepare()
    assert adapter.send(request).status_code == 200
    assert seen == [(tap.CONNECT_TIMEOUT_S, tap.READ_TIMEOUT_S)] * 3
    assert sleeps == [0.0, 1.0]

    # PyVO's 10 s for the status of a job is too short for a busy archive.
    answers[:] = [_FakeResponse(200)]
    seen.clear()
    adapter.send(request, timeout=10)
    assert seen == [(tap.CONNECT_TIMEOUT_S, tap.MIN_READ_TIMEOUT_S)]

    # The query deadline caps each request timeout and stops a retry it cannot wait for.
    answers[:] = [_FakeResponse(503, {"Retry-After": "120"}), _FakeResponse(200)]
    seen.clear()
    with tap.deadline(5.0), pytest.raises(requests.Timeout):
        adapter.send(request)
    assert len(seen) == 1 and all(t <= 5.0 for t in seen[0])


def test_call_with_retry_retries_transient_http_errors_only(monkeypatch):
    import requests

    monkeypatch.setattr(tap, "backoff_sleep", lambda delay, attempt: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            response = requests.Response()
            response.status_code = 502
            raise requests.HTTPError(response=response)
        return "ok"

    assert tap.call_with_retry(flaky, host="VizieR") == "ok"
    assert len(calls) == 3

    def forbidden():
        response = requests.Response()
        response.status_code = 403
        raise requests.HTTPError(response=response)

    with pytest.raises(requests.HTTPError):
        tap.call_with_retry(forbidden, host="VizieR")


def test_a_server_that_accepts_no_connection_is_given_up_soon(monkeypatch, caplog):
    """Two attempts, a visible notice, and an error that says what is wrong."""
    import socket

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    sleeps = []
    monkeypatch.setattr(tap, "backoff_sleep", lambda delay, attempt: sleeps.append(delay))
    service = tap.get_tap_service(f"http://127.0.0.1:{port}/tap")
    with pytest.raises(ArchiveUnreachableError, match="No connection to 127.0.0.1") as caught:
        tap.execute_tap_query(service, "SELECT 1 FROM t")
    assert caught.value.host == "127.0.0.1"
    assert len(sleeps) == tap.CONNECT_ATTEMPTS - 1
    assert "127.0.0.1 accepts no connection; trying again (attempt 2 of 2)." in caplog.text


def test_queries_run_side_by_side_after_the_first_and_keep_their_order():
    import threading

    together = threading.Barrier(3, timeout=20)  # passes only when three run at once
    done = []

    def query(i):
        if i:
            together.wait()
        return i

    queries = [functools.partial(query, i) for i in range(7)]
    assert tap.run_queries(queries, at_once=3, done=done.append) == list(range(7))
    assert done == [1, 2, 3, 4, 5, 6, 7]
    assert tap.run_queries([], at_once=3) == []


def test_a_failed_query_stops_the_others_and_deletes_their_jobs():
    """The others are left running at the service otherwise, for hours."""
    server = FakeTAPServer(make_rows(3))
    try:
        service = pyvo.dal.TAPService(server.url)
        ask = "SELECT TOP 3 id FROM t ORDER BY id"

        def endless():
            return tap.execute_tap_query(service, ask)

        def failing():
            while len(server.jobs) < 2:
                time.sleep(0.01)
            raise TapError("no such column")

        with (
            patch.object(pyvo.dal.AsyncTAPJob, "phase", property(lambda job: "EXECUTING")),
            pytest.raises(TapError, match="no such column"),
        ):
            tap.run_queries([lambda: None, endless, endless, failing], at_once=3)
        assert server.jobs == {}
    finally:
        server.shutdown()


def test_only_a_failed_connection_makes_a_server_unreachable():
    import requests
    from urllib3.exceptions import MaxRetryError, NameResolutionError, ReadTimeoutError

    request = requests.Request("GET", "https://tap.example.org/tap").prepare()
    unknown = MaxRetryError(None, "/tap", NameResolutionError("tap.example.org", None, OSError()))
    dropped = MaxRetryError(None, "/tap", ReadTimeoutError(None, "/tap", "read timed out"))
    for exc, host in (
        (requests.ConnectTimeout(request=request), "tap.example.org"),
        (requests.ConnectionError(unknown, request=request), "tap.example.org"),
        (requests.ConnectionError(dropped, request=request), None),
        (requests.ConnectionError("reset by peer"), None),
        (requests.ReadTimeout(request=request), None),
    ):
        assert tap.unreachable_host(exc) == host
        outer = RuntimeError("the client library's own error")
        outer.__cause__ = exc
        assert tap.unreachable_host(outer) == host


def test_service_cache_is_bounded_and_keyed_by_session(monkeypatch):
    import requests

    monkeypatch.setattr(tap, "_service_cache", type(tap._service_cache)())
    monkeypatch.setattr(tap, "SERVICE_CACHE_SIZE", 2)
    first, second = requests.Session(), requests.Session()
    a = tap.get_tap_service("https://one.example.org/tap", auth_session=first)
    assert tap.get_tap_service("https://one.example.org/tap", auth_session=first) is a
    assert tap.get_tap_service("https://one.example.org/tap", auth_session=second) is not a
    assert isinstance(first.get_adapter("https://"), tap._adapter_class())
    tap.get_tap_service("https://two.example.org/tap")
    assert len(tap._service_cache) == 2
    assert ("https://one.example.org/tap", first) not in tap._service_cache
    with pytest.raises(TypeError, match="requests.Session"):
        tap.get_tap_service("https://three.example.org/tap", auth_session=object())


def test_a_password_in_a_tap_url_is_not_logged(caplog):
    with caplog.at_level("INFO", logger="xmatcher.tap"):
        tap.get_tap_service("https://user:s3cret@private.example.org:8443/tap")
    assert "Connected to TAP service https://private.example.org:8443/tap" in caplog.text
    assert "s3cret" not in caplog.text


def test_credentials_stay_on_the_host_of_their_service():
    import requests

    from xmatcher.auth import _make_basic_auth_session

    session = _make_basic_auth_session("user", "secret")
    tap.get_tap_service("https://archive.example/tap", auth_session=session)

    def sent(url: str) -> bool:
        return "Authorization" in session.prepare_request(requests.Request("GET", url)).headers

    assert sent("https://archive.example/tap/async/1/results/result")
    assert not sent("https://elsewhere.example/results/1")
    assert not sent("http://archive.example/tap/async/1")
