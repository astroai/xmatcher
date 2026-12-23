"""Anonymous S3 reads: HATS listing, mirroring, and collection resolution.

The fake S3 endpoint speaks just enough of the object API for the reader:
path-style URLs, ListObjectsV2 XML (with pagination and delimiters), HEAD/GET
objects, 404 for absent keys and 403 for a denied prefix.  It also proves the
mirror path end to end: an S3 tree published as directory partitions (the
IRSA/LSDB layout) is synced into the cache and read back as a HATS catalogue.
"""

from __future__ import annotations

import contextlib
import functools
import io
import threading
import urllib.parse
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl
import pytest

from xmatcher import hats_native, mirror
from xmatcher.s3 import (
    S3Remote,
    is_s3_uri,
    parse_s3_listing,
    parse_s3_objects,
    split_s3_uri,
)
from xmatcher.sources import CatalogueSource, is_remote_hats_uri

BUCKET = "catalogue"


class _S3Handler(BaseHTTPRequestHandler):
    """Minimal path-style S3 stub backed by an in-memory object map."""

    protocol_version = "HTTP/1.1"

    def __init__(
        self,
        *args,
        objects: dict[str, bytes] | None = None,
        forbidden: tuple[str, ...] = (),
        page_size: int = 1000,
        unsized: dict[str, bytes] | None = None,
        **kwargs,
    ) -> None:
        self.objects = dict(objects or {})
        self.forbidden = set(forbidden)
        self.page_size = page_size
        # GET bodies sent without Content-Length (read to connection close).
        self.unsized = dict(unsized or {})
        super().__init__(*args, **kwargs)

    def log_message(self, *args) -> None:  # keep pytest output clean
        return

    def _target(self) -> tuple[urllib.parse.SplitResult, str]:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.lstrip("/")
        _bucket, _, key = path.partition("/")
        return parsed, urllib.parse.unquote(key)

    def _send(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self) -> None:  # noqa: N802 - http.server API
        _, key = self._target()
        if key in self.forbidden:
            self._send(403)
        elif key in self.objects:
            self._send(200, headers={"Content-Length": str(len(self.objects[key]))})
        else:
            self._send(404)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed, key = self._target()
        if parsed.query:
            self._list(parsed)
            return
        if key in self.forbidden:
            self._send(403)
        elif key in self.unsized:
            self.send_response(200)
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(self.unsized[key])
            self.close_connection = True
        elif key in self.objects:
            self._send(200, self.objects[key])
        else:
            self._send(404)

    def _list(self, parsed: urllib.parse.SplitResult) -> None:
        query = urllib.parse.parse_qs(parsed.query)
        prefix = query.get("prefix", [""])[0]
        delimiter = query.get("delimiter", [None])[0]
        token = query.get("continuation-token", [None])[0]
        if any(key.startswith(prefix) for key in self.forbidden):
            self._send(403)
            return

        keys = sorted(key for key in self.objects if key.startswith(prefix))
        start = int(token) if token else 0
        page = keys[start : start + self.page_size]
        contents: list[str] = []
        prefixes: list[str] = []
        for key in page:
            rest = key[len(prefix) :]
            if delimiter and delimiter in rest:
                child = prefix + rest.split(delimiter, 1)[0] + delimiter
                if child not in prefixes:
                    prefixes.append(child)
            else:
                contents.append(key)
        truncated = start + self.page_size < len(keys)
        parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">',
            f"<Prefix>{prefix}</Prefix>",
            f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>",
        ]
        if truncated:
            parts.append(f"<NextContinuationToken>{start + self.page_size}</NextContinuationToken>")
        for child in prefixes:
            parts.append(f"<CommonPrefixes><Prefix>{child}</Prefix></CommonPrefixes>")
        for key in contents:
            parts.append(
                f"<Contents><Key>{key}</Key><Size>{len(self.objects[key])}</Size></Contents>"
            )
        parts.append("</ListBucketResult>")
        self._send(200, "".join(parts).encode())


@contextlib.contextmanager
def fake_s3(
    objects: dict[str, bytes],
    *,
    forbidden: tuple[str, ...] = (),
    page_size: int = 1000,
    unsized: dict[str, bytes] | None = None,
) -> Iterator[str]:
    """Serve ``objects`` as an S3-compatible endpoint; yield its base URL."""
    handler = functools.partial(
        _S3Handler, objects=objects, forbidden=forbidden, page_size=page_size, unsized=unsized
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _tree_objects(root: Path, prefix: str) -> dict[str, bytes]:
    """Map every file under ``root`` to a ``prefix/relative`` S3 object."""
    return {
        f"{prefix}/{path.relative_to(root).as_posix()}": path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


# --------------------------------------------------------------------------- #
# URI handling
# --------------------------------------------------------------------------- #
def test_scheme_helpers_agree_on_s3_identifiers() -> None:
    assert is_s3_uri("s3://bucket/prefix")
    assert not is_s3_uri("https://bucket/prefix")
    assert is_remote_hats_uri("s3://bucket/prefix")
    assert is_remote_hats_uri("https://example.org/hats/cat")
    assert not is_remote_hats_uri("/data/hats/cat")


def test_split_s3_uri_normalizes_the_prefix() -> None:
    assert split_s3_uri("s3://bucket/hats/cat/") == ("bucket", "hats/cat")
    assert split_s3_uri("s3://bucket//hats") == ("bucket", "hats")
    assert split_s3_uri("s3://bucket") == ("bucket", "")


@pytest.mark.parametrize(
    "uri",
    ["s3:///hats", "s3://bucket/hats/../other", "s3://bucket/hats/./cat", "https://bucket/x"],
)
def test_split_s3_uri_rejects_unsafe_identifiers(uri: str) -> None:
    with pytest.raises(ValueError):
        split_s3_uri(uri)


def test_parse_s3_listing_marks_directories_and_reads_the_token() -> None:
    body = (
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<IsTruncated>true</IsTruncated><NextContinuationToken>abc</NextContinuationToken>"
        b"<Contents><Key>hats/cat/properties</Key><Size>12</Size></Contents>"
        b"<CommonPrefixes><Prefix>hats/cat/dataset/</Prefix></CommonPrefixes>"
        b"</ListBucketResult>"
    )
    assert parse_s3_listing(body) == (["properties", "dataset/"], "abc")


def test_parse_s3_listing_treats_directory_markers_as_directories() -> None:
    body = (
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<IsTruncated>false</IsTruncated>"
        b"<Contents><Key>hats/cat/dataset/</Key><Size>0</Size></Contents>"
        b"<Contents><Key>hats/cat/dataset/Npix=5.parquet</Key><Size>9</Size></Contents>"
        b"</ListBucketResult>"
    )
    assert parse_s3_listing(body) == (["dataset/", "Npix=5.parquet"], None)


def test_parse_s3_objects_skips_directory_markers() -> None:
    body = (
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<IsTruncated>false</IsTruncated>"
        b"<Contents><Key>hats/cat/dataset/</Key><Size>0</Size></Contents>"
        b"<Contents><Key>hats/cat/properties</Key><Size>12</Size></Contents>"
        b"</ListBucketResult>"
    )
    assert parse_s3_objects(body) == ({"hats/cat/properties": 12}, None)


def test_parse_s3_listing_reports_a_non_s3_endpoint() -> None:
    with pytest.raises(OSError, match="ListBucketResult"):
        parse_s3_listing(b"<html>login page</html>")


# --------------------------------------------------------------------------- #
# reader surface
# --------------------------------------------------------------------------- #
def test_s3_reader_lists_pages_sizes_and_stages_objects(tmp_path: Path) -> None:
    objects = {
        "hats/cat/properties": b"hats_nrows=1\n",
        "hats/cat/dataset/Norder=0/Dir=0/Npix=5.parquet": b"payload",
        "hats/cat/dataset/Norder=0/Dir=0/Npix=6.parquet": b"payload!",
    }
    with fake_s3(objects, page_size=1) as endpoint:
        remote = S3Remote("s3://catalogue/hats/cat", endpoint=endpoint)
        assert remote.list() == ["dataset/", "properties"]
        assert remote.list("dataset/Norder=0/Dir=0") == ["Npix=5.parquet", "Npix=6.parquet"]
        assert remote.exists("properties")
        assert not remote.exists("missing")
        assert remote.size("dataset/Norder=0/Dir=0/Npix=6.parquet") == 8
        assert remote.size("missing") == -1
        assert remote.read_bytes("properties") == b"hats_nrows=1\n"
        target = tmp_path / "nested" / "props"
        remote.stage_in("properties", target)
        assert target.read_bytes() == b"hats_nrows=1\n"


def test_s3_index_walks_every_object_and_size_across_pages() -> None:
    objects = {
        "hats/cat/properties": b"hats_nrows=1\n",
        "hats/cat/dataset/Norder=0/Dir=0/Npix=5/part0.parquet": b"abc",
        "hats/cat/dataset/Norder=0/Dir=0/Npix=5/part1.parquet": b"abcd",
    }
    with fake_s3(objects, page_size=1) as endpoint:
        index = S3Remote("s3://catalogue/hats/cat", endpoint=endpoint).index()
    assert index == {
        "properties": 13,
        "dataset/Norder=0/Dir=0/Npix=5/part0.parquet": 3,
        "dataset/Norder=0/Dir=0/Npix=5/part1.parquet": 4,
    }


def test_s3_denied_access_is_an_error_not_missing_data() -> None:
    objects = {"hats/cat/properties": b"hats_nrows=1\n"}
    with fake_s3(objects, forbidden=("hats/cat/properties",)) as endpoint:
        remote = S3Remote("s3://catalogue/hats/cat", endpoint=endpoint)
        with pytest.raises(OSError, match="403"):
            remote.exists("properties")
        with pytest.raises(OSError, match="denied anonymous access"):
            remote.size("properties")


def test_s3_reader_quotes_keys_that_need_escaping() -> None:
    remote = S3Remote("s3://bucket/hats/a b", endpoint="https://s3.example.test")
    assert remote.object_url("part 1.parquet") == (
        "https://s3.example.test/bucket/hats/a%20b/part%201.parquet"
    )


# --------------------------------------------------------------------------- #
# collection roots
# --------------------------------------------------------------------------- #
def _minimal_tree(rows: int = 3) -> bytes:
    return f"#HATS catalog\nhats_nrows={rows}\nhats_col_ra=ra\n".encode()


def test_s3_collection_resolves_to_its_primary_table(monkeypatch) -> None:
    objects = {
        "hats/collection.properties": (
            b"hats_primary_table_url=catalogue\n"
            b"all_margins=catalogue_margin_10arcsec\n"
            b"all_indexes=source_id catalogue_index_source_id\n"
        ),
        "hats/catalogue/properties": _minimal_tree(),
        "hats/catalogue_margin_10arcsec/properties": _minimal_tree(),
        "hats/catalogue_index_source_id/properties": _minimal_tree(),
    }
    with fake_s3(objects) as endpoint:
        monkeypatch.setenv("XMATCHER_S3_ENDPOINT", endpoint)
        assert mirror.resolve_hats_tree_root("s3://catalogue/hats") == (
            "s3://catalogue/hats/catalogue"
        )


def test_s3_collection_falls_back_to_the_single_primary_tree(monkeypatch) -> None:
    objects = {
        "hats/catalogue/properties": _minimal_tree(),
        "hats/catalogue_margin_10arcsec/properties": _minimal_tree(),
        "hats/catalogue_index_source_id/properties": _minimal_tree(),
    }
    with fake_s3(objects) as endpoint:
        monkeypatch.setenv("XMATCHER_S3_ENDPOINT", endpoint)
        assert mirror.resolve_hats_tree_root("s3://catalogue/hats") == (
            "s3://catalogue/hats/catalogue"
        )


def test_s3_tree_root_is_returned_unchanged(monkeypatch) -> None:
    objects = {"hats/catalogue/properties": _minimal_tree()}
    with fake_s3(objects) as endpoint:
        monkeypatch.setenv("XMATCHER_S3_ENDPOINT", endpoint)
        assert mirror.resolve_hats_tree_root("s3://catalogue/hats/catalogue") == (
            "s3://catalogue/hats/catalogue"
        )


def test_s3_missing_bucket_is_named(tmp_path: Path) -> None:
    """A private exception that held only the request URL reached the caller."""
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        remote = S3Remote("s3://typo/cat", endpoint=f"http://127.0.0.1:{server.server_port}")
        for listing in (remote.list, remote.index):
            with pytest.raises(FileNotFoundError, match="no S3 bucket 'typo'"):
                listing()
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("root", ["s3://catalogue/hats/cat", "hf://datasets/owner/name/cat"])
def test_a_server_that_does_not_answer_leaves_the_url(monkeypatch, caplog, root: str) -> None:
    """A mirrored s3:// or hf:// tree could not be matched offline, unlike an http one."""
    from xmatcher import http_retry

    monkeypatch.setattr(http_retry.time, "sleep", lambda _s: None)
    for variable in ("XMATCHER_S3_ENDPOINT", "XMATCHER_HF_ENDPOINT"):
        monkeypatch.setenv(variable, "http://127.0.0.1:9")
    assert mirror.resolve_hats_tree_root(root) == root
    assert f"Could not look into {root}" in caplog.text


# --------------------------------------------------------------------------- #
# end-to-end mirror
# --------------------------------------------------------------------------- #
def test_hats_over_s3_mirrors_directory_partitions_and_reads_back(
    tmp_path: Path, monkeypatch
) -> None:
    frame = pl.DataFrame(
        {
            "id": list(range(120)),
            "ra": [10.0 + (i % 40) * 0.001 for i in range(120)],
            "dec": [-5.0 + (i % 30) * 0.001 for i in range(120)],
        }
    )
    tree = tmp_path / "tree"
    mirror._write_hats_native(frame, tree, ra_column="ra", dec_column="dec", threshold=50)

    # Publish the IRSA/LSDB shape: single-file pixels become
    # `Npix=N/part0.snappy.parquet`, and the CSV keeps only Norder/Dir/Npix/count
    # (no file_loc, no Nfiles, no partition_info.parquet).
    # Moving the pixels would leave _metadata naming the old paths; drop it.
    (tree / "dataset" / "_metadata").unlink()
    for pixel in sorted((tree / "dataset").glob("Norder=*/Dir=*/Npix=*.parquet")):
        target = pixel.with_suffix("") / "part0.snappy.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        pixel.replace(target)
    csv = tree / "partition_info.csv"
    pl.read_csv(csv).select(["Norder", "Dir", "Npix", "count"]).write_csv(csv)

    objects = _tree_objects(tree, "hats/cat")
    with fake_s3(objects, page_size=2) as endpoint:
        monkeypatch.setenv("XMATCHER_S3_ENDPOINT", endpoint)
        src = CatalogueSource(
            name="s3-hats",
            is_local=False,
            access_method="hats",
            access_identifier="s3://catalogue/hats/cat",
            ra_column="ra",
            dec_column="dec",
        )
        cache = str(tmp_path / "cache")
        stats = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)
        assert stats.failed == 0
        assert stats.files_downloaded >= 2  # properties/partition_info + pixels
        assert stats.bytes_downloaded > 0

        root, rel = mirror.locate_mirrored(src, cache_root=cache)
        mirrored = Path(root) / rel
        assert (mirrored / "hats.properties").is_file()
        assert list(mirrored.glob("dataset/Norder=*/Dir=*/Npix=*/part*.parquet"))

        rows = hats_native.load_hats_all(
            CatalogueSource(name="mirrored", is_local=True, path=mirrored)
        )
        assert rows.height == 120
        assert sorted(rows["id"].to_list()) == list(range(120))

        # Second run is incremental: the manifest sizes already match.
        again = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)
        assert again.failed == 0
        assert again.files_downloaded == 0
        assert again.files_skipped == stats.files_downloaded


@pytest.mark.parametrize("code", [500, 502, 504])
def test_transient_server_errors_are_retried(monkeypatch, code: int) -> None:
    """S3 front ends answer 500/502/504 under load; those are retried like 503."""
    import io
    import urllib.error
    import urllib.request

    from xmatcher import http_retry

    calls: list[str] = []

    def flaky(request, timeout=None):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, code, "busy", {}, io.BytesIO())  # type: ignore[arg-type]
        return io.BytesIO(b"ok")

    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr(http_retry.time, "sleep", lambda _s: None)
    remote = S3Remote("s3://catalogue/hats/cat")
    assert remote._open("https://catalogue.s3.amazonaws.com/hats/cat/properties").read() == b"ok"
    assert len(calls) == 2


# --------------------------------------------------------------------------- #
# audit 2026-12-21 (I8, I12)
# --------------------------------------------------------------------------- #
def test_s3_child_keeps_an_explicit_endpoint(monkeypatch) -> None:
    monkeypatch.delenv("XMATCHER_S3_ENDPOINT", raising=False)
    remote = S3Remote("s3://catalogue/tree", endpoint="https://minio.example.test")
    child = remote.child("sub")
    assert child.endpoint == "https://minio.example.test"
    assert child.object_url("x") == "https://minio.example.test/catalogue/tree/sub/x"
    # An explicit AWS choice ("") is kept too, whatever the environment says.
    monkeypatch.setenv("XMATCHER_S3_ENDPOINT", "https://elsewhere.example.test")
    assert S3Remote("s3://catalogue/tree", endpoint="").child("sub").endpoint == ""


def test_s3_listing_still_truncated_after_the_page_cap_is_an_error(monkeypatch) -> None:
    from xmatcher import s3

    objects = {f"hats/cat/f{i}": b"x" for i in range(5)}
    monkeypatch.setattr(s3, "_MAX_LIST_PAGES", 2)
    with fake_s3(objects, page_size=2) as endpoint:
        remote = S3Remote("s3://catalogue/hats/cat", endpoint=endpoint)
        with pytest.raises(OSError, match="still truncated"):
            remote.list()
        with pytest.raises(OSError, match="still truncated"):
            remote.index()
        monkeypatch.setattr(s3, "_MAX_LIST_PAGES", 3)
        assert len(remote.list()) == 5
        assert len(remote.index()) == 5


def test_s3_listing_skips_the_prefix_directory_marker() -> None:
    objects = {
        "hats/cat/": b"",
        "hats/cat/dataset/": b"",
        "hats/cat/dataset/Npix=5.parquet": b"abc",
        "hats/cat/properties": b"hats_nrows=1\n",
    }
    with fake_s3(objects) as endpoint:
        remote = S3Remote("s3://catalogue/hats/cat", endpoint=endpoint)
        assert remote.list() == ["dataset/", "properties"]
        assert remote.list("dataset") == ["Npix=5.parquet"]
        assert remote.index() == {"dataset/Npix=5.parquet": 3, "properties": 13}


def test_s3_partial_downloads_do_not_share_a_name(tmp_path: Path) -> None:
    """Another download's partial file beside the target is left alone."""
    objects = {"hats/cat/properties": b"hats_nrows=1\n"}
    other = tmp_path / ".props.s3part"
    other.write_bytes(b"another download in progress")
    with fake_s3(objects) as endpoint:
        S3Remote("s3://catalogue/hats/cat", endpoint=endpoint).stage_in(
            "properties", tmp_path / "props"
        )
    assert (tmp_path / "props").read_bytes() == b"hats_nrows=1\n"
    assert other.read_bytes() == b"another download in progress"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".props.s3part", "props"]


def test_s3_unsized_short_download_fails_the_index_size_check(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """A body with no Content-Length is checked against its listed size."""
    frame = pl.DataFrame({"id": [1, 2, 3], "ra": [10.0, 10.1, 10.2], "dec": [0.0, 0.1, 0.2]})
    tree = tmp_path / "tree"
    mirror._write_hats_native(frame, tree, ra_column="ra", dec_column="dec")
    objects = _tree_objects(tree, "hats/cat")
    [pixel] = [key for key in objects if "/Npix=" in key]
    with fake_s3(objects, unsized={pixel: objects[pixel][:-7]}) as endpoint:
        remote = S3Remote("s3://catalogue/hats/cat", endpoint=endpoint)
        short = tmp_path / "short.parquet"
        remote.stage_in(pixel.removeprefix("hats/cat/"), short)  # nothing to check here
        assert short.stat().st_size == len(objects[pixel]) - 7
        monkeypatch.setenv("XMATCHER_S3_ENDPOINT", endpoint)
        src = CatalogueSource(
            name="s3-short",
            is_local=False,
            access_method="hats",
            access_identifier="s3://catalogue/hats/cat",
            ra_column="ra",
            dec_column="dec",
        )
        with pytest.raises(OSError, match="failed to download"):
            mirror.sync_catalogue(src, cache_root=str(tmp_path / "cache"), rate_limit_rps=0.0)
    assert "size mismatch" in caplog.text


class _Cut:
    """A response whose body ends after ``sent`` bytes of ``body``."""

    def __init__(self, body: bytes, sent: int) -> None:
        self.headers = {"Content-Length": str(len(body))}
        self._stream = io.BytesIO(body[:sent])
        self.read = self._stream.read

    def __enter__(self) -> _Cut:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_download_asks_again_for_a_body_cut_short(monkeypatch) -> None:
    from xmatcher import http_retry

    monkeypatch.setattr(http_retry.time, "sleep", lambda seconds: None)
    answers = [_Cut(b"0123456789", 4), _Cut(b"0123456789", 10)]
    out = io.BytesIO()
    http_retry.download(lambda: answers.pop(0), out, "s3://b/key")
    assert out.getvalue() == b"0123456789" and not answers
    with pytest.raises(OSError, match="truncated download of s3://b/key: received 4 of 10 bytes"):
        http_retry.download(lambda: _Cut(b"0123456789", 4), out, "s3://b/key")


def test_s3_reads_survive_a_dropped_connection(monkeypatch, tmp_path: Path) -> None:
    from xmatcher import http_retry

    monkeypatch.setattr(http_retry.time, "sleep", lambda seconds: None)
    reader = S3Remote("s3://b/tree", endpoint="http://127.0.0.1:1")
    answers = [_Cut(b"payload", sent) for sent in (3, 7, 3, 7)]
    monkeypatch.setattr(S3Remote, "_open", lambda self, url: answers.pop(0))
    assert reader.read_bytes("x") == b"payload"
    reader.stage_in("x", tmp_path / "x")
    assert (tmp_path / "x").read_bytes() == b"payload"


def test_s3_truncated_page_without_a_token_is_an_error() -> None:
    page = b"<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>"
    with pytest.raises(OSError, match="names no next page"):
        parse_s3_objects(page)
