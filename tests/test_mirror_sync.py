"""Mirroring + incremental cache tests: TAP fake on 127.0.0.1, remote HATS over HTTP.

Covers the ``xmatcher sync`` data plane behind :func:`xmatcher.mirror.sync_catalogue`:

* cold TAP sync → local HATS catalogue (proven readable via
  :func:`xmatcher.hats_native.list_hats_pixels`)
* incremental re-sync with zero page downloads (probe-only),
* :code:`--force` re-fetch,
* window-shrink re-sync (one refetched page),
* append-only continuation (new tail page),
* remote HATS mirror over ``http://127.0.0.1`` (``partition_info.parquet``
  listing + per-partition GETs + ``_metadata``/``properties`` HEADs).
"""

from __future__ import annotations

import functools
import hashlib
import http.client
import shutil
import threading
import time
import urllib.error
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl
import pytest

from xmatcher import hats_native, mirror
from xmatcher.exceptions import CrossMatchError, InputError, TapError
from xmatcher.sources import CatalogueSource
from xmatcher.storage import LocalStorage, Storage

from .tap_fake import FakeTAPServer, make_rows

PAGE = 100


def test_http_listing_uses_partition_info_csv_without_pixel_heads(monkeypatch) -> None:
    """CSV-only trees (e.g. LIneA PS1 otmo) must not fall through to HTML walk."""

    props = b"#HATS catalog\nhats_nrows=3\nhats_col_ra=ra\nhats_col_dec=dec\n"
    csv = b"Norder,Npix\n5,0\n5,1\n5,10005\n"
    requests: list[str] = []

    def fake_request(url: str, bucket, **kwargs):
        requests.append(url)
        if url.endswith("partition_info.parquet") or url.endswith("dataset/partition_info.parquet"):
            raise urllib.error.HTTPError(url, 404, "missing", hdrs=None, fp=None)
        if url.endswith("partition_info.csv"):
            return csv, len(csv)
        raise AssertionError(f"unexpected GET {url}")

    def fake_probe(url: str, bucket):
        requests.append(f"HEAD {url}")
        if url.rstrip("/").endswith("properties"):
            return True, len(props)
        if url.rstrip("/").endswith(
            (
                "dataset/_metadata",
                "dataset/_common_metadata",
                "partition_info.parquet",
                "dataset/partition_info.parquet",
            )
        ):
            return False, None
        if "Npix=" in url and url.endswith(".parquet"):
            raise AssertionError(f"pixel HEAD not expected for CSV listing: {url}")
        return False, None

    monkeypatch.setattr(mirror, "_http_request", fake_request)
    monkeypatch.setattr(mirror, "_http_probe", fake_probe)
    monkeypatch.setattr(
        mirror,
        "_http_hats_properties",
        lambda root, bucket: (
            {"rel": "properties", "size": len(props), "sha256": hashlib.sha256(props).hexdigest()},
            3,
        ),
    )

    def _no_html_walk(*args, **kwargs):
        raise AssertionError("HTML walk")

    monkeypatch.setattr(mirror, "_http_walk_hats", _no_html_walk)

    src = CatalogueSource(
        name="ps1_otmo",
        is_local=False,
        access_method="hats",
        access_identifier="https://example.test/otmo",
    )
    files = mirror._remote_hats_listing(src, mirror.TokenBucket(0))
    rels = {entry["rel"] for entry in files}
    assert "dataset/partition_info.csv" in rels
    assert "properties" in rels
    assert "dataset/Norder=5/Dir=0/Npix=0.parquet" in rels
    assert "dataset/Norder=5/Dir=10000/Npix=10005.parquet" in rels
    assert not any(
        url.startswith("HEAD ") and "Npix=" in url and url.endswith(".parquet") for url in requests
    )
    pixels = [entry for entry in files if "Npix=" in entry["rel"]]
    assert all(entry["size"] is None and entry["generation"] for entry in pixels)


def test_http_walk_hats_skips_missing_listed_metadata(monkeypatch) -> None:
    """Collection pages may list hats.properties while only properties exists."""

    def fake_listing(url: str, bucket):
        root = url.rstrip("/")
        if root.endswith("/dataset"):
            return ["Norder=3/", "_common_metadata", "_metadata"], True
        if root.endswith("/dataset/Norder=3"):
            return ["Dir=0/"], True
        if root.endswith("/dataset/Norder=3/Dir=0"):
            return ["Npix=1.parquet"], True
        return ["dataset/", "hats.properties", "partition_info.csv", "properties"], True

    def fake_probe(url: str, bucket):
        if url.rstrip("/").endswith("hats.properties"):
            return False, None
        if url.rstrip("/").endswith("properties"):
            return True, 120
        if url.rstrip("/").endswith("partition_info.csv"):
            return True, 20
        if url.rstrip("/").endswith(("_common_metadata", "_metadata")):
            return True, 40
        if url.rstrip("/").endswith(".parquet"):
            return True, 1000
        return False, None

    monkeypatch.setattr(mirror, "_http_listing", fake_listing)
    monkeypatch.setattr(mirror, "_http_probe", fake_probe)
    monkeypatch.setattr(
        mirror,
        "_http_hats_properties",
        lambda root, bucket: ({"rel": "properties", "size": 120}, 10),
    )

    files, complete = mirror._http_walk_hats(
        "https://example.test/catalogue", mirror.TokenBucket(0)
    )
    assert complete
    rels = {entry["rel"] for entry in files}
    assert "hats.properties" not in rels
    assert "properties" in rels
    assert "partition_info.csv" in rels
    assert any("Npix=1.parquet" in rel for rel in rels)


def test_http_request_retries_incomplete_read(monkeypatch) -> None:
    """Truncated bodies must retry; IncompleteRead is not a URLError."""
    calls = {"n": 0}

    class Response:
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self, size: int = -1) -> bytes:
            calls["n"] += 1
            if calls["n"] == 1:
                raise http.client.IncompleteRead(partial=b"abc", expected=10)
            return b"payload"

    monkeypatch.setattr(mirror.urllib.request, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(mirror.time, "sleep", lambda *_a, **_k: None)

    body, size = mirror._http_request("https://example.test/part.parquet", mirror.TokenBucket(0))
    assert body == b"payload"
    assert size is None
    assert calls["n"] == 2


def test_http_probe_uses_range_get_when_head_is_not_allowed(monkeypatch) -> None:
    calls: list[tuple[str, str | None]] = []

    class Response:
        headers = {"Content-Length": "1", "Content-Range": "bytes 0-0/123"}
        status = 206

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self, size: int = -1) -> bytes:
            assert size == 1
            return b"x"

    def fake_urlopen(request, *, timeout):
        method = request.get_method()
        calls.append((method, request.get_header("Range")))
        if method == "HEAD":
            raise urllib.error.HTTPError(request.full_url, 405, "Method Not Allowed", {}, None)
        return Response()

    monkeypatch.setattr(mirror.urllib.request, "urlopen", fake_urlopen)

    assert mirror._http_probe(
        "https://example.test/catalogue/part.parquet", mirror.TokenBucket(0)
    ) == (
        True,
        123,
    )
    assert calls == [("HEAD", None), ("GET", "bytes=0-0")]


@pytest.mark.parametrize("row_count", [0, 1], ids=["empty", "populated"])
def test_csv_only_http_hats_fallback_mirrors_catalogue_metadata(
    tmp_path: Path, row_count: int
) -> None:
    """HTTP fallback must discover standard CSV partition info and schema files."""
    frame = pl.DataFrame(
        {"id": list(range(row_count)), "ra": [10.0] * row_count, "dec": [5.0] * row_count},
        schema={"id": pl.Int64, "ra": pl.Float64, "dec": pl.Float64},
    )
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    catalogue = serve_dir / "cat"
    mirror._write_hats_native(frame, catalogue, ra_column="ra", dec_column="dec")

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory=str(serve_dir))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        src = CatalogueSource(
            name="csv-only-hats",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{server.server_port}/cat",
            ra_column="ra",
            dec_column="dec",
        )
        cache = str(tmp_path / "cache")
        stats = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)

        assert stats.failed == 0
        local_root, local_rel = mirror.locate_mirrored(src, cache_root=cache)
        local_cat = Path(local_root) / local_rel
        assert (local_cat / "partition_info.csv").is_file()
        assert (local_cat / "dataset" / "_common_metadata").is_file()
        loaded = hats_native.load_hats_all(
            CatalogueSource(name="cached", is_local=True, path=local_cat)
        )
        assert loaded.height == row_count
        assert loaded.schema == frame.schema
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_mirrored_source_preserves_measurement_and_motion_metadata(tmp_path):
    from xmatcher.storage import LocalStorage

    source = CatalogueSource(
        name="pilot",
        is_local=False,
        access_method="tap",
        tap_url="https://example.org/tap",
        release_namespace="pilot:dr1",
        release_metadata={"citation": "upstream"},
        photometry=[{"passband": "g", "value_column": "flux", "unit": "Jy"}],
        property_evidence=[
            {
                "property": "type.native",
                "value_column": "class",
                "category": "literature_assertion",
                "method": "native",
            }
        ],
        frame="galactic",
        ra_column="l",
        dec_column="b",
        ra_err_column="e_l",
        dec_err_column="e_b",
        pos_err_units="mas",
        default_pos_error_arcsec=0.1,
        epoch=2016.0,
        pm_ra_column="pm_l",
        pm_dec_column="pm_b",
    )
    cache = LocalStorage(tmp_path)
    mirrored = mirror._mirrored_source(source, cache, "pilot/version", str(tmp_path))
    assert mirrored.release_namespace == "pilot:dr1"
    assert mirrored.photometry == source.photometry
    assert mirrored.property_evidence == source.property_evidence
    assert mirrored.release_metadata == {"citation": "upstream"}
    assert mirrored.frame == "galactic" and mirrored.pos_err_units == "mas"
    assert mirrored.ra_err_column == "e_l" and mirrored.default_pos_error_arcsec == 0.1
    assert mirrored.path == tmp_path / "pilot/version"
    assert mirrored.access_method == "hats"
    assert source.access_method == "tap" and source.path is None


@pytest.fixture()
def tap_server() -> Iterator[FakeTAPServer]:
    srv = FakeTAPServer(make_rows(200))
    yield srv
    srv.shutdown()


def _tap_source(srv: FakeTAPServer, name: str = "probe") -> CatalogueSource:
    return CatalogueSource(
        name=name,
        is_local=False,
        access_method="tap",
        access_identifier="tap.probe",
        tap_url=srv.url,
        ra_column="ra",
        dec_column="dec",
        id_column="id",
        default_columns=["id", "ra", "dec"],
    )


def _mirror_rows(cache_root: str, src: CatalogueSource) -> pl.DataFrame:
    root, rel = mirror.locate_mirrored(src, cache_root=cache_root)
    pixels = hats_native.list_hats_pixels(Path(root) / rel)
    frames = [pl.read_parquet(p) for _, _, p in pixels]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _tree_ids(tree: Path) -> list[int]:
    """The ids of every partition file under ``tree``."""
    return sorted(pl.read_parquet(sorted((tree / "dataset").rglob("Npix*.parquet")))["id"])


def _sync(src: CatalogueSource, cache_root: str, **kw) -> mirror.SyncStats:
    return mirror.sync_catalogue(
        src,
        cache_root=cache_root,
        page_size=100,
        rate_limit_rps=0.0,
        **kw,
    )


def test_tap_cold_then_incremental_zero_download(tmp_path: Path, tap_server) -> None:
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")

    cold = _sync(src, cache)
    assert cold.pages == 2  # 200 rows / 100 per page
    assert cold.files_downloaded == 2
    assert cold.converted is True

    rows = _mirror_rows(cache, src)
    assert rows.height == 200
    assert set(rows.columns) >= {"id", "ra", "dec"}

    # incremental: no pages, no bytes, no rebuild
    snap_len = len(tap_server.queries)
    again = _sync(src, cache)
    assert again.pages == 0
    assert again.bytes_downloaded == 0
    assert again.converted is False
    # only the table and its two page ranges were counted
    probes = tap_server.queries[snap_len:]
    assert len(probes) == 3 and all("COUNT(*)" in q for q in probes)


def test_tap_table_above_the_row_limit_is_refused_before_download(tmp_path: Path) -> None:
    server = FakeTAPServer(make_rows(4))
    try:
        src, cache = _tap_source(server), str(tmp_path / "cache")
        with pytest.raises(CrossMatchError, match=r"has 4 rows, above the limit of 3 .*--max-rows"):
            _sync(src, cache, max_rows=3)
        assert server.queries == ["SELECT COUNT(*) AS n FROM tap.probe AS t"]
        assert _sync(src, cache, max_rows=4).pages == 1
        # The raised limit holds for the next syncs of the table.
        assert _sync(src, cache, max_rows=1).pages == 0
    finally:
        server.shutdown()


def test_tap_pages_continue_after_a_service_cap(tmp_path: Path, tap_server) -> None:
    """A service that returns fewer rows than a page asks for is read to the end."""
    tap_server.cap = 30
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    for status in ("OK", "OVERFLOW"):
        tap_server.status = status
        assert _sync(src, cache, force=True).pages == 7
        assert _mirror_rows(cache, src)["id"].sort().to_list() == list(range(200))


def test_tap_sync_refuses_fewer_rows_than_the_table_has(tmp_path: Path, tap_server) -> None:
    """Rows no page returns (here: without a key) fail the sync; nothing is published."""
    rows = make_rows(200)
    rows[150]["id"] = rows[149]["id"] = rows[148]["id"]
    tap_server.update(rows)
    tap_server.cap = 149
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    with pytest.raises(CrossMatchError, match="has 200 rows but .* returned 198"):
        mirror.sync_catalogue(src, cache_root=cache, page_size=149, rate_limit_rps=0.0)
    with pytest.raises(CrossMatchError, match="not mirrored"):
        mirror.locate_mirrored(src, cache_root=cache)


def test_tap_rows_inserted_between_and_before_pages_are_fetched(tmp_path: Path, tap_server) -> None:
    rows = make_rows(200)
    for row in rows:
        row["id"] = 10 * (row["id"] + 1)
    tap_server.update(rows)
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    _sync(src, cache)
    # Page 1 ends at key 1000 and page 2 starts at 1010.
    extra = [{**rows[0], "id": 5}, {**rows[0], "id": 1005}]
    tap_server.update(rows + extra)
    _sync(src, cache)
    assert sorted(_mirror_rows(cache, src)["id"]) == sorted(r["id"] for r in rows + extra)


def test_tap_table_without_rows_is_an_error_and_keeps_the_mirror(
    tmp_path: Path, tap_server
) -> None:
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    _sync(src, cache)
    tap_server.update([])
    with pytest.raises(CrossMatchError, match="has no rows"):
        _sync(src, cache)
    assert _mirror_rows(cache, src).height == 200


def test_tap_damaged_stored_page_is_fetched_again(tmp_path: Path, tap_server) -> None:
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    _sync(src, cache)
    page = min((tmp_path / "cache").glob("probe/raw/pages/*.parquet"))
    page.write_bytes(page.read_bytes()[:100])
    tap_server.update(make_rows(201))
    assert _sync(src, cache).pages == 2  # the damaged page and the appended row
    assert _mirror_rows(cache, src)["id"].sort().to_list() == list(range(201))


def test_tap_interrupted_first_sync_continues(tmp_path: Path, tap_server, monkeypatch) -> None:
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    real = mirror._tap_run

    def drop(source, service, query, maxrec=None):
        if "TOP" in query and ">" in query:
            raise KeyboardInterrupt
        return real(source, service, query, maxrec=maxrec)

    monkeypatch.setattr(mirror, "_tap_run", drop)
    with pytest.raises(KeyboardInterrupt):
        _sync(src, cache)
    monkeypatch.setattr(mirror, "_tap_run", real)
    assert _sync(src, cache).pages == 1
    assert _mirror_rows(cache, src).height == 200


def test_tap_mirror_follows_a_change_of_columns(tmp_path: Path, tap_server) -> None:
    src, cache = _tap_source(tap_server), str(tmp_path / "cache")
    _sync(src, cache)
    src.default_columns = ["id", "ra", "dec", "mag"]
    assert _sync(src, cache).pages == 2


def test_tap_mirror_holds_every_column_the_entry_names(tmp_path: Path, tap_server) -> None:
    """An engine reading the mirror found no error column: only default columns were fetched."""
    src = _tap_source(tap_server)
    src.ra_err_column, src.dec_err_column, src.epoch_column = "e_ra", "e_dec", "obs"
    _sync(src, str(tmp_path / "cache"))
    pages = [query for query in tap_server.queries if "TOP" in query]
    assert pages and all(
        '"dec", "e_dec", "e_ra", "id", "obs", "ra" FROM' in query for query in pages
    )


def test_tap_mirror_directory_has_no_password(tap_server) -> None:
    src = _tap_source(tap_server)
    src.tap_url = "https://user:s3cret@tap.example.org:8443/tap"
    assert mirror._version_dir(src).startswith("tap-tap.example.org_8443-tap.probe-")


def test_tap_tables_of_one_name_do_not_sync_at_once(tmp_path: Path, tap_server) -> None:
    """They share the page store: the one that ended first deleted the other's pages."""
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    with (
        mirror._sync_lock(LocalStorage(cache), src),
        pytest.raises(CrossMatchError, match="Another 'xmatcher sync'"),
    ):
        _sync(replace(src, access_identifier="tap.other"), cache)


def test_tap_force_refetches(tmp_path: Path, tap_server) -> None:
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    _sync(src, cache)
    forced = _sync(src, cache, force=True)
    # 200 rows @ page_size=100
    assert forced.pages == 2
    assert forced.files_downloaded == 2
    assert forced.converted is True


def test_tap_force_refetch_drops_stale_pages_after_shrink(tmp_path: Path, tap_server) -> None:
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    _sync(src, cache)

    tap_server.update(make_rows(80))
    forced = _sync(src, cache, force=True)

    rows = _mirror_rows(cache, src)
    assert forced.converted is True
    assert rows.height == 80
    assert rows["id"].max() == 79
    assert len(list((Path(cache) / src.name / "raw" / "pages").glob("*.parquet"))) == 1


def test_failed_tap_force_refresh_preserves_previous_pages_and_manifest(
    tmp_path: Path, tap_server, monkeypatch
) -> None:
    src = _tap_source(tap_server)
    cache = tmp_path / "cache"
    _sync(src, str(cache))
    pages_dir = cache / src.name / "raw" / "pages"
    manifest_path = cache / src.name / "raw" / "sync.json"
    old_page_bytes = {p.name: p.read_bytes() for p in pages_dir.glob("*.parquet")}
    old_manifest = manifest_path.read_bytes()

    updated = make_rows(200)
    for row in updated:
        row["ra"] += 5.0
    tap_server.update(updated)
    original_tap_run = mirror._tap_run

    def fail_on_second_page(source, service, query, maxrec=None):
        if "TOP" in query and ">" in query:
            raise RuntimeError("simulated refresh interruption")
        return original_tap_run(source, service, query, maxrec=maxrec)

    monkeypatch.setattr(mirror, "_tap_run", fail_on_second_page)
    with pytest.raises(RuntimeError, match="refresh interruption"):
        _sync(src, str(cache), force=True)

    assert {name: (pages_dir / name).read_bytes() for name in old_page_bytes} == old_page_bytes
    assert manifest_path.read_bytes() == old_manifest

    monkeypatch.setattr(mirror, "_tap_run", original_tap_run)
    _sync(src, str(cache), force=True)
    rows = _mirror_rows(str(cache), src)
    minimum_ra = rows["ra"].min()
    assert isinstance(minimum_ra, float)
    assert minimum_ra >= 15.0
    assert len(list(pages_dir.glob("*.parquet"))) == 2


def test_tap_sync_rejects_non_unique_ordering_key_across_page_boundary(tmp_path: Path) -> None:
    rows = make_rows(200)
    rows[100]["id"] = rows[99]["id"]
    server = FakeTAPServer(rows)
    try:
        src = _tap_source(server)
        with pytest.raises(CrossMatchError, match="unique, non-null ordering key"):
            _sync(src, str(tmp_path / "cache"))
    finally:
        server.shutdown()


def test_tap_window_shrink_refetches_only_changed_page(tmp_path: Path, tap_server) -> None:
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    _sync(src, cache)

    # shrink the table: [0..199] -> [0..179]; the second page's key range now
    # counts 80 rows, not 100, so exactly that range is refetched
    tap_server.update(make_rows(180))
    st = _sync(src, cache)
    assert st.pages == 1  # single refetch of the shrunk window
    assert st.files_downloaded == 1
    rows = mirror_rows(cache, src)
    assert rows.height == 180


def test_tap_append_adds_tail_page(tmp_path: Path, tap_server) -> None:
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    _sync(src, cache)

    tap_server.update(make_rows(250))  # append-only growth
    st = _sync(src, cache)
    assert st.pages == 1  # keyset continuation past the stored last key
    assert st.files_downloaded == 1
    rows = mirror_rows(cache, src)
    assert rows.height == 250
    assert int(rows["id"].max()) == 249


@pytest.mark.parametrize(
    "scenario",
    [
        "shrink",
        "failed_prune",
        "missing_partition",
        "offline_listing",
        "failed_get",
        "failed_store",
    ],
)
def test_hats_over_http_mirror(tmp_path: Path, monkeypatch, scenario: str) -> None:
    """A HATS catalogue served over plain HTTP mirrors file-for-file."""
    frame = pl.DataFrame(
        {
            "id": list(range(120)),
            "ra": [10.0 + (i % 40) * 0.001 for i in range(120)],
            "dec": [-5.0 + (i % 30) * 0.001 for i in range(120)],
        }
    )
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    threshold = 50 if scenario in ("shrink", "failed_prune", "missing_partition") else 1000
    mirror._write_hats_native(
        frame, serve_dir / "cat", ra_column="ra", dec_column="dec", threshold=threshold
    )
    if scenario == "missing_partition":
        # Publish a Parquet listing: its partitions are probed, so an advertised
        # but unavailable one is caught before any download (CSV listings are not).
        info = pl.read_csv(serve_dir / "cat" / "partition_info.csv")
        info.write_parquet(serve_dir / "cat" / "dataset" / "partition_info.parquet")
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(SimpleHTTPRequestHandler, directory=str(serve_dir)),
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        src = CatalogueSource(
            name="remote-hats",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{httpd.server_address[1]}/cat",
            ra_column="ra",
            dec_column="dec",
        )
        cache = str(tmp_path / "cache")
        st = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
        assert st.failed == 0
        assert st.files_downloaded >= 2  # partition files + properties/metadata
        rows = mirror_rows(cache, src)
        assert rows.height == 120
        # second run: everything is skipped by the manifest
        st2 = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
        assert st2.files_skipped == st.files_downloaded
        assert st2.files_downloaded == 0

        serve_cat = serve_dir / "cat"
        old_local_cat = Path(cache) / src.name / mirror._version_dir(src)
        local_root, local_rel = mirror.locate_mirrored(src, cache_root=cache)
        local_cat = Path(local_root) / local_rel

        def snapshot(*, include_manifest: bool = True) -> dict[str, bytes]:
            return {
                path.relative_to(local_cat).as_posix(): path.read_bytes()
                for path in local_cat.rglob("*")
                if path.is_file() and (include_manifest or path.name != mirror._MANIFEST_NAME)
            }

        cached_before = snapshot()
        manifest_rel = f"{src.name}/{mirror._version_dir(src)}/{mirror._MANIFEST_NAME}"
        manifest_files_before = mirror._read_json(LocalStorage(cache), manifest_rel).get("files")
        if scenario == "shrink":
            # A complete partition_info listing after a shrink removes stale pixels.
            shutil.rmtree(serve_cat)
            smaller = frame.head(20)
            mirror._write_hats_native(
                smaller, serve_cat, ra_column="ra", dec_column="dec", threshold=50
            )
            remote_pixels = hats_native.list_hats_pixels(serve_cat)
            assert len(remote_pixels) < len(hats_native.list_hats_pixels(old_local_cat))
            mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
            assert len(hats_native.list_hats_pixels(local_cat)) == len(remote_pixels)
            assert mirror_rows(cache, src).height == 20
        elif scenario == "failed_prune":
            # A stale pixel that cannot be removed fails the sync but keeps its
            # manifest entry, so the next sync retries the removal.
            shutil.rmtree(serve_cat)
            mirror._write_hats_native(
                frame.head(20), serve_cat, ra_column="ra", dec_column="dec", threshold=50
            )
            remote_pixels = hats_native.list_hats_pixels(serve_cat)
            assert len(remote_pixels) < len(hats_native.list_hats_pixels(old_local_cat))
            real_rm = LocalStorage.rm

            def fail_pixel_rm(storage, rel):
                if "/Norder=" in rel:
                    raise OSError("simulated stale pixel removal failure")
                return real_rm(storage, rel)

            monkeypatch.setattr(LocalStorage, "rm", fail_pixel_rm)
            with pytest.raises(urllib.error.URLError):
                mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
            manifest_after = mirror._read_json(LocalStorage(cache), manifest_rel)
            assert any("Norder=" in rel for rel in manifest_after["files"])
            assert "fetched_at" not in manifest_after
            monkeypatch.setattr(LocalStorage, "rm", real_rm)
            st_ok = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
            assert st_ok.failed == 0
            assert len(hats_native.list_hats_pixels(local_cat)) == len(remote_pixels)
            assert mirror_rows(cache, src).height == 20
        elif scenario == "missing_partition":
            # An advertised but unavailable partition makes the table incomplete.
            advertised_partition = hats_native.list_hats_pixels(serve_cat)[0][2]
            advertised_bytes = advertised_partition.read_bytes()
            advertised_partition.unlink()
            try:
                with pytest.raises(OSError, match="advertised by.*unavailable"):
                    mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
            finally:
                advertised_partition.write_bytes(advertised_bytes)
            assert snapshot() == cached_before
            assert mirror_rows(cache, src).height == 120
        elif scenario == "offline_listing":
            unavailable = serve_dir / "cat.offline"
            serve_cat.rename(unavailable)
            try:
                with pytest.raises(OSError, match="complete HATS listing"):
                    mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
            finally:
                unavailable.rename(serve_cat)
            assert snapshot() == cached_before
            assert mirror_rows(cache, src).height == 120
        elif scenario in ("failed_get", "failed_store"):
            changed = frame.with_columns((pl.col("id") + 1000).alias("id"))
            shutil.rmtree(serve_cat)
            mirror._write_hats_native(
                changed, serve_cat, ra_column="ra", dec_column="dec", threshold=threshold
            )
            if scenario == "failed_get":
                real_request = mirror._http_request

                def fail_partition_download(url, bucket, *, head=False, **kwargs):
                    if not head and "/Norder=" in url and url.endswith(".parquet"):
                        raise urllib.error.URLError("simulated partition download failure")
                    return real_request(url, bucket, head=head, **kwargs)

                monkeypatch.setattr(mirror, "_http_request", fail_partition_download)
            else:
                real_stage_out = LocalStorage.stage_out

                def fail_partition_store(storage, local, rel):
                    if "/Norder=" in rel and rel.endswith(".parquet"):
                        raise OSError("simulated partition store failure")
                    return real_stage_out(storage, local, rel)

                monkeypatch.setattr(LocalStorage, "stage_out", fail_partition_store)
            with pytest.raises(urllib.error.URLError):
                mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=True)
            assert snapshot(include_manifest=False) == {
                key: value for key, value in cached_before.items() if key != mirror._MANIFEST_NAME
            }
            assert (
                mirror._read_json(LocalStorage(cache), manifest_rel).get("files")
                == manifest_files_before
            )
            max_id = mirror_rows(cache, src)["id"].max()
            assert max_id is not None
            assert int(max_id) < 1000
        else:  # pragma: no cover - parameter list is exhaustive
            raise AssertionError(f"unknown scenario: {scenario}")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture()
def http_tree(tmp_path: Path) -> Iterator[tuple[Path, CatalogueSource]]:
    """A three-partition HATS tree and the source of its copy on an HTTP server."""
    frame = pl.DataFrame({"id": range(120), "ra": [i * 3.0 for i in range(120)], "dec": 5.0})
    tree = tmp_path / "serve" / "cat"
    mirror._write_hats_native(frame, tree, ra_column="ra", dec_column="dec")
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(SimpleHTTPRequestHandler, directory=str(tree.parent)),
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield (
        tree,
        CatalogueSource(
            name="remote-hats",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{httpd.server_address[1]}/cat",
            ra_column="ra",
            dec_column="dec",
        ),
    )
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


@pytest.mark.parametrize("listing", ["csv", "parquet"])
def test_http_directory_partitions_are_mirrored_file_by_file(
    tmp_path: Path, http_tree, listing: str
) -> None:
    """``hats_npix_suffix=/``: the server's index of ``Npix=N/`` is not a partition."""
    tree, src = http_tree
    pixels = hats_native.list_hats_pixels(tree)
    assert len(pixels) > 2
    for _, _, file in pixels:
        directory = file.with_suffix("")
        directory.mkdir()
        rows = pl.read_parquet(file)
        rows.head(1).write_parquet(directory / "part0.parquet")
        rows.tail(-1).write_parquet(directory / "part1.parquet")
        file.unlink()
    with (tree / "hats.properties").open("a") as handle:
        handle.write("hats_npix_suffix=/\n")
    info = pl.read_csv(tree / "partition_info.csv")
    info = info.select(c for c in info.columns if c != "file_loc")
    if listing == "parquet":
        locs = [f"Norder={o}/Dir=0/Npix={p}" for o, p in info.select("Norder", "Npix").rows()]
        info.with_columns(pl.Series("file_loc", locs)).write_parquet(
            tree / "dataset" / "partition_info.parquet"
        )
    else:
        info.write_csv(tree / "partition_info.csv")
    cache = str(tmp_path / "cache")
    mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)
    root, rel = mirror.locate_mirrored(src, cache_root=cache)
    files = sorted((Path(root) / rel / "dataset").glob("Norder=*/Dir=*/Npix=*/*.parquet"))
    assert len(files) == 2 * len(pixels)
    assert sorted(pl.read_parquet(files)["id"]) == list(range(120))


def test_http_tree_short_of_its_declared_rows_is_refused(tmp_path: Path, http_tree) -> None:
    """A partition that no listing names leaves no failed download, only missing rows."""
    tree, src = http_tree
    cache = str(tmp_path / "cache")
    mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)
    (tree / "partition_info.csv").unlink()  # the listing is now the server's index
    lost = hats_native.list_hats_pixels(tree)[0][2]
    rows = pl.read_parquet(lost).height
    lost.unlink()
    with pytest.raises(InputError, match=f"declares 120 rows .* hold {120 - rows}: {rows} rows"):
        mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)
    # The complete copy of the previous sync still stands.
    assert _mirror_rows(cache, src).height == 120


def test_remote_hats_zero_row_partition_is_mirrored_with_schema(tmp_path: Path) -> None:
    frame = pl.DataFrame({"id": [1], "ra": [12.0], "dec": [-3.0]})
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    catalogue = serve_dir / "cat"
    mirror._write_hats_native(frame, catalogue, ra_column="ra", dec_column="dec")

    [(order, pixel, partition)] = hats_native.list_hats_pixels(catalogue)
    expected_pixel = (order, pixel)
    pl.read_parquet(partition).head(0).write_parquet(partition)
    info_path = catalogue / "partition_info.csv"
    info = pl.read_csv(info_path).with_columns(
        pl.lit(0).alias("count"), pl.lit(partition.stat().st_size).alias("file_size")
    )
    info.write_csv(info_path)
    properties = catalogue / "hats.properties"
    properties.write_text(properties.read_text().replace("hats_nrows=1", "hats_nrows=0"))

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(SimpleHTTPRequestHandler, directory=str(serve_dir))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        src = CatalogueSource(
            name="zero-hats",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{server.server_port}/cat",
            ra_column="ra",
            dec_column="dec",
        )
        cache = str(tmp_path / "cache")
        stats = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0)

        assert stats.failed == 0
        local_root, local_rel = mirror.locate_mirrored(src, cache_root=cache)
        cached_pixels = hats_native.list_hats_pixels(Path(local_root) / local_rel)
        assert [(norder, npix) for norder, npix, _ in cached_pixels] == [expected_pixel]
        rows = mirror_rows(cache, src)
        assert rows.height == 0
        assert rows.columns == ["id", "ra", "dec"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_hats_over_vos_mirror(tmp_path: Path, monkeypatch) -> None:
    """A ``vos:`` HATS source mirrors node-for-node through the Storage path.

    Regression: ``do_fetch`` routed every source through the HTTP fetcher,
    which hard-raises for ``vos:`` identifiers — every file failed and the
    mirror stayed empty.  A fake ``vos:`` backend (monkeypatched
    ``open_storage``) exercises the real listing + fetch branches."""
    frame = pl.DataFrame(
        {
            "id": list(range(120)),
            "ra": [10.0 + (i % 40) * 0.001 for i in range(120)],
            "dec": [-5.0 + (i % 30) * 0.001 for i in range(120)],
        }
    )
    vos_root = tmp_path / "vos"
    mirror._write_hats_native(
        frame, vos_root / "cat", ra_column="ra", dec_column="dec", threshold=50
    )
    # Exercise the valid CSV-only HATS export shape, where partition paths are
    # derived from Norder/Npix because file_loc and Parquet metadata are absent.
    (vos_root / "cat" / "dataset" / "_metadata").unlink()
    csv_info = vos_root / "cat" / "partition_info.csv"
    pl.read_csv(csv_info).drop("file_loc").write_csv(csv_info)

    from xmatcher.storage import LocalStorage

    class _VlsLikeStorage(LocalStorage):
        """LocalStorage with the real ``vls`` quirks _walk_all_files must handle:

        direct-children basenames, no trailing slash on directories, and a
        leaf file echoing its own basename when listed.
        """

        def list(self, rel: str):
            p = self._path(rel)
            if not p.is_dir():
                return [p.name]  # vls on a leaf file echoes the file itself
            return sorted(e.name for e in p.iterdir())

    def fake_open_storage(root):
        if isinstance(root, str) and root.startswith("vos:"):
            return _VlsLikeStorage(str(vos_root / "cat"))
        return LocalStorage(root)

    monkeypatch.setattr(mirror, "open_storage", fake_open_storage)

    src = CatalogueSource(
        name="vos-hats",
        is_local=False,
        access_method="hats",
        access_identifier="vos:fake/cat",
        ra_column="ra",
        dec_column="dec",
    )
    cache = str(tmp_path / "cache")
    st = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
    assert st.failed == 0
    assert st.files_downloaded >= 2  # partition files + properties/metadata
    rows = mirror_rows(cache, src)
    assert rows.height == 120
    # second run: everything is skipped by the manifest
    st2 = mirror.sync_catalogue(src, cache_root=cache, rate_limit_rps=0.0, force=False)
    assert st2.files_skipped == st.files_downloaded
    assert st2.files_downloaded == 0


class _FaultingStorage(Storage):
    """Protocol-only remote stand-in with injectable transfer/move failures."""

    def __init__(self, root: Path, *, fail_transfer: bool = False, fail_publish: bool = False):
        self._local = LocalStorage(root)
        self.root = self._local.root
        self.fail_transfer = fail_transfer
        self.fail_publish = fail_publish
        self._uploads = 0

    def exists(self, rel: str) -> bool:
        return self._local.exists(rel)

    def list(self, rel: str) -> list[str]:
        children = self._local.list(rel)
        if not children and self._local.size(rel) >= 0:
            return [rel.rsplit("/", 1)[-1]]  # VOS vls may echo leaf names.
        return children

    def mkdir(self, rel: str) -> None:
        self._local.mkdir(rel)

    def rm(self, rel: str) -> None:
        self._local.rm(rel)

    def stage_out(self, local: Path, rel: str) -> None:
        self._uploads += 1
        if self.fail_transfer and self._uploads == 2:
            raise OSError("simulated transfer interruption")
        self._local.stage_out(local, rel)

    def rename(self, src: str, dst: str) -> None:
        if self.fail_publish and src.endswith("-new") and dst == "catalogue":
            self.fail_publish = False
            raise OSError("simulated promotion failure")
        self._local.rename(src, dst)


def _tree_with_files(root: Path, values: dict[str, str]) -> None:
    for rel, content in values.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


@pytest.mark.parametrize("failure", ["transfer", "promotion"])
def test_remote_tree_publish_failure_preserves_previous_tree(tmp_path: Path, failure: str) -> None:
    """Remote publication is all-or-rollback even when staging/moving fails."""
    old = {"properties": "old metadata", "dataset/part.parquet": "old partition"}
    new = {"properties": "new metadata", "dataset/part.parquet": "new partition"}
    live = tmp_path / "remote" / "catalogue"
    _tree_with_files(live, old)
    local = tmp_path / "new-tree"
    _tree_with_files(local, new)
    cache = _FaultingStorage(
        tmp_path / "remote",
        fail_transfer=failure == "transfer",
        fail_publish=failure == "promotion",
    )
    assert not isinstance(cache, LocalStorage)
    assert isinstance(cache, Storage)

    message = "transfer interruption" if failure == "transfer" else "promotion failure"
    with pytest.raises(OSError, match=message):
        mirror._copy_tree_up(cache, local, "catalogue")

    assert {rel: (live / rel).read_text() for rel in old} == old
    assert not (tmp_path / "remote" / ".catalogue.xmatcher-new").exists()
    assert not (tmp_path / "remote" / ".catalogue.xmatcher-old").exists()


def test_remote_tree_publish_recovers_backup_before_transfer(tmp_path: Path) -> None:
    """An interrupted prior promotion leaves the old tree recoverable."""
    old = {"properties": "old metadata", "dataset/part.parquet": "old partition"}
    new = {"properties": "new metadata", "dataset/part.parquet": "new partition"}
    backup = tmp_path / "remote" / ".catalogue.xmatcher-old"
    _tree_with_files(backup, old)
    _tree_with_files(tmp_path / "remote" / ".catalogue.xmatcher-new", {"partial": "stale"})
    local = tmp_path / "new-tree"
    _tree_with_files(local, new)
    cache = _FaultingStorage(tmp_path / "remote", fail_transfer=True)

    with pytest.raises(OSError, match="transfer interruption"):
        mirror._copy_tree_up(cache, local, "catalogue")

    live = tmp_path / "remote" / "catalogue"
    assert {rel: (live / rel).read_text() for rel in old} == old
    assert not backup.exists()
    assert not (tmp_path / "remote" / ".catalogue.xmatcher-new").exists()


def test_remote_tree_publish_replaces_complete_tree(tmp_path: Path) -> None:
    old = {"properties": "old metadata", "dataset/old.parquet": "old partition"}
    new = {"properties": "new metadata", "dataset/part.parquet": "new partition"}
    _tree_with_files(tmp_path / "remote" / "catalogue", old)
    local = tmp_path / "new-tree"
    _tree_with_files(local, new)
    cache = _FaultingStorage(tmp_path / "remote")

    mirror._copy_tree_up(cache, local, "catalogue")

    live = tmp_path / "remote" / "catalogue"
    assert {rel: (live / rel).read_text() for rel in new} == new
    assert not (live / "dataset/old.parquet").exists()
    assert not (tmp_path / "remote" / ".catalogue.xmatcher-new").exists()
    assert not (tmp_path / "remote" / ".catalogue.xmatcher-old").exists()


def test_replica_drops_pixels_removed_from_primary(tmp_path: Path) -> None:
    """A replicated shrink must not leave stale HATS pixels on the replica."""
    primary = tmp_path / "primary"
    replica = tmp_path / "replica"
    current = {
        "catalogue/properties": "hats_nrows=1\n",
        "catalogue/dataset/Norder=0/Dir=0/Npix=0.parquet": "current pixel",
    }
    prior = {
        **current,
        "catalogue/dataset/Norder=0/Dir=0/Npix=1.parquet": "stale pixel",
    }
    _tree_with_files(primary, current)
    _tree_with_files(replica, prior)

    mirror._replicate_tree(LocalStorage(primary), LocalStorage(replica), "catalogue")

    copied = {
        path.relative_to(replica).as_posix()
        for path in (replica / "catalogue").rglob("*")
        if path.is_file()
    }
    assert copied == set(current)
    assert not (replica / "catalogue/dataset/Norder=0/Dir=0/Npix=1.parquet").exists()


def test_ensure_mirrored_local_conversion(tmp_path: Path) -> None:
    """Plain local parquet inputs are converted once into the cache as HATS."""
    frame = list(make_rows(37, ra0=200.0, dec0=10.0))
    df = pl.DataFrame(frame)
    path = tmp_path / "local.parquet"
    df.write_parquet(path)
    src = CatalogueSource(
        name="local-cat",
        is_local=True,
        access_method="local",
        path=path,
        ra_column="ra",
        dec_column="dec",
        default_columns=["id", "ra", "dec"],
    )
    cache = str(tmp_path / "cache")
    mirrored = mirror.ensure_mirrored(src, cache_root=cache, hats_split_rows=10)
    assert mirrored.access_method == "hats"
    assert mirrored.hats_cache_rel
    rows = mirror_rows(cache, mirrored)
    assert rows.height == 37
    root, rel = mirror.locate_mirrored(mirrored, cache_root=cache)
    n_parts_first = len(hats_native.list_hats_pixels(Path(root) / rel))
    # second call reuses the conversion: with hats_split_rows=1 a rebuild would
    # produce far more (smaller) HEALPix partitions — pin the partition count.
    again = mirror.ensure_mirrored(src, cache_root=cache, hats_split_rows=1)
    assert again.hats_cache_rel == mirrored.hats_cache_rel
    root2, rel2 = mirror.locate_mirrored(again, cache_root=cache)
    assert len(hats_native.list_hats_pixels(Path(root2) / rel2)) == n_parts_first


def _local_source(path: Path, **kw) -> CatalogueSource:
    return CatalogueSource(name="cat", is_local=True, path=path, **kw)


def test_ensure_mirrored_converts_a_replaced_file_again(tmp_path: Path) -> None:
    """The cached copy follows the file: other content is never served from the old tree."""
    path, cache = tmp_path / "cat.parquet", str(tmp_path / "cache")
    pl.DataFrame({"id": [1, 2], "ra": [10.0, 11.0], "dec": [1.0, 2.0]}).write_parquet(path)
    first = mirror.ensure_mirrored(_local_source(path), cache_root=cache)
    pl.DataFrame({"id": [7, 8], "ra": [50.0, 51.0], "dec": [1.0, 2.0]}).write_parquet(path)
    second = mirror.ensure_mirrored(_local_source(path), cache_root=cache)
    assert sorted(mirror_rows(cache, second)["id"]) == [7, 8]
    # The tree of the replaced content is not kept.
    assert first.path is not None and not first.path.exists()


def test_two_runs_convert_a_local_file_once(tmp_path: Path, monkeypatch) -> None:
    """Both staged their tree under one name, and one published half of the other's files."""
    path, cache = tmp_path / "cat.parquet", str(tmp_path / "cache")
    pl.DataFrame({"id": [1, 2], "ra": [10.0, 200.0], "dec": [1.0, 2.0]}).write_parquet(path)
    converted: list[str] = []
    real_write = mirror._write_hats_native

    def slow_write(*args, **kwargs):
        converted.append(threading.current_thread().name)
        time.sleep(0.5)  # the other run looks for the tree meanwhile
        return real_write(*args, **kwargs)

    monkeypatch.setattr(mirror, "_write_hats_native", slow_write)
    with ThreadPoolExecutor(2) as pool:
        runs = [
            pool.submit(mirror.ensure_mirrored, _local_source(path), cache_root=cache)
            for _ in range(2)
        ]
        trees = {run.result(timeout=60).path for run in runs}
    assert len(converted) == 1
    [tree] = trees
    assert tree is not None and _tree_ids(tree) == [1, 2]


def test_ensure_mirrored_tells_same_named_files_and_columns_apart(
    tmp_path: Path, monkeypatch
) -> None:
    cache = str(tmp_path / "cache")
    ids = []
    for index, directory in enumerate(("a", "b")):
        (tmp_path / directory).mkdir()
        monkeypatch.chdir(tmp_path / directory)
        pl.DataFrame(
            {"id": [index], "ra": [10.0], "dec": [1.0], "ra2": [200.0], "dec2": [-40.0]}
        ).write_parquet("cat.parquet")
        mirrored = mirror.ensure_mirrored(_local_source(Path("cat.parquet")), cache_root=cache)
        ids += mirror_rows(cache, mirrored)["id"].to_list()
    assert ids == [0, 1]
    other = mirror.ensure_mirrored(
        _local_source(Path("cat.parquet"), ra_column="ra2", dec_column="dec2"), cache_root=cache
    )
    assert other.path is not None and mirrored.path is not None
    pixels = [hats_native.list_hats_pixels(src.path)[0][1] for src in (mirrored, other)]
    assert pixels[0] != pixels[1]
    assert mirrored.path.exists()


def mirror_rows(cache_root: str, src: CatalogueSource) -> pl.DataFrame:
    root, rel = mirror.locate_mirrored(src, cache_root=cache_root)
    pixels = hats_native.list_hats_pixels(Path(root) / rel)
    frames = [pl.read_parquet(p) for _, _, p in pixels]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _backdate_manifest(cache: str, name: str, days: float, raw: bool = True) -> None:
    """Rewind the manifest's fetched_at timestamp (simulates an older sync)."""
    import json
    import time as _t

    rel = Path(cache) / name / ("raw" if raw else "") / "sync.json"
    man = json.loads(rel.read_text())
    man["fetched_at"] = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(_t.time() - days * 86400))
    rel.write_text(json.dumps(man))


def test_fresh_after_skips_probe_and_network(tmp_path: Path, tap_server, monkeypatch) -> None:
    """A mirror synced within --fresh-after days: zero TAP queries, no probe."""
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    assert _sync(src, cache).pages == 2  # cold sync builds the HATS mirror
    queries_before = len(tap_server.queries)
    _backdate_manifest(cache, "probe", days=1)

    def boom(*args, **kwargs):  # the probe path must not run at all
        raise AssertionError("_mirror_tap ran despite a fresh mirror")

    monkeypatch.setattr(mirror, "_mirror_tap", boom)
    stats = _sync(src, cache, fresh_after=30)
    assert stats.pages == 0
    assert stats.files_downloaded == 0
    assert len(tap_server.queries) == queries_before  # truly zero network


def test_fresh_after_still_probes_when_stale(tmp_path: Path, tap_server) -> None:
    """Older than --fresh-after: the incremental probe runs (COUNT(*), no refetch)."""
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    assert _sync(src, cache).pages == 2
    _backdate_manifest(cache, "probe", days=40)
    queries_before = len(tap_server.queries)

    stats = _sync(src, cache, fresh_after=30)
    assert stats.pages == 0  # table unchanged: no page refetched
    assert len(tap_server.queries) > queries_before  # probe queries did run


def test_fresh_after_holds_for_the_columns_that_were_mirrored(tmp_path: Path) -> None:
    """The copy sorted by ``ra``/``dec`` was taken for one sorted by ``l``/``b``."""
    rows = [{**row, "l": row["ra"] + 180.0, "b": -row["dec"]} for row in make_rows(20)]
    server = FakeTAPServer(rows, cols=("id", "ra", "dec", "l", "b"))
    try:
        cache = str(tmp_path / "cache")
        src = _tap_source(server)
        src.default_columns = ["id", "ra", "dec", "l", "b"]
        _sync(src, cache)
        moved = replace(src, ra_column="l", dec_column="b")
        with pytest.raises(CrossMatchError, match="sorted by ra, not l"):
            mirror.locate_mirrored(moved, cache_root=cache)
        assert _sync(moved, cache, fresh_after=30).converted
        assert mirror.locate_mirrored(moved, cache_root=cache)
        assert not _sync(moved, cache, fresh_after=30).converted
        # Another table of this name shares the page store, not the freshness.
        other = replace(src, access_identifier="tap.other")
        _sync(other, cache)
        assert _sync(moved, cache, fresh_after=30).pages == 1
    finally:
        server.shutdown()


def test_fresh_after_does_not_vouch_for_another_catalogue(tmp_path: Path, http_tree) -> None:
    """``sync B --output-dir D --fresh-after N`` succeeded over the copy of A in D."""
    tree, src = http_tree
    shutil.copytree(tree, tree.parent / "other")
    out = tmp_path / "out"
    options = {"output_dir": out, "rate_limit_rps": 0.0, "min_free_gib": 0.0, "fresh_after": 7.0}
    mirror.sync_catalogue(src, **options)
    assert mirror.sync_catalogue(src, **options).files_skipped == 0  # fresh: not even listed
    other = replace(src, access_identifier=src.access_identifier.removesuffix("cat") + "other")
    with pytest.raises(CrossMatchError, match="holds a mirror of"):
        mirror.sync_catalogue(other, **options)


def test_partitions_the_listing_lacks_do_not_stay_in_the_mirror(tmp_path: Path, http_tree) -> None:
    """Readers take every partition file, so those of another tree added their rows."""
    _, src = http_tree
    out = tmp_path / "out"
    stray = pl.DataFrame({"id": [999], "ra": [1.0], "dec": [-80.0]})
    mirror._write_hats_native(stray, out, ra_column="ra", dec_column="dec")
    options = {"output_dir": out, "rate_limit_rps": 0.0, "min_free_gib": 0.0}
    with pytest.raises(CrossMatchError, match=r"1 partition file\(s\) that .* does not have"):
        mirror.sync_catalogue(src, **options)
    assert _tree_ids(out) == [999]
    assert mirror.sync_catalogue(src, force=True, **options).failed == 0
    assert _tree_ids(out) == list(range(120))
    # One left by a killed sync of an earlier release, never recorded.
    stray.write_parquet(out / "dataset" / "Norder=0" / "Dir=0" / "Npix=99.parquet")
    assert mirror.sync_catalogue(src, **options).failed == 0
    assert _tree_ids(out) == list(range(120))


def test_headroom_gate_blocks_sync_when_disk_full(tmp_path: Path, tap_server, monkeypatch) -> None:
    """Fail fast before fetching when the cache root is nearly full."""
    src = _tap_source(tap_server)
    cache = str(tmp_path / "cache")
    import collections

    DU = collections.namedtuple("DU", "total used free")
    monkeypatch.setattr(
        "xmatcher.storage.shutil.disk_usage",
        lambda p: DU(1000, 900, 5.0),  # 5 bytes free
    )
    with pytest.raises(mirror.CrossMatchError, match=r"min-free-gib"):
        _sync(src, cache, min_free_gib=10)


def test_sync_falls_back_to_alternate_endpoint(tmp_path: Path, monkeypatch) -> None:
    """A dead primary TAP endpoint fails over to a same-schema fallback.

    Every query targeting the primary raises an endpoint error; the sync
    must come back served entirely by the fallback (distinct RA offsets
    prove the rows are B's), land in the primary's cache identity, and
    never reach the primary's HTTP layer.
    """
    srv_a = FakeTAPServer(make_rows(200))
    srv_b = FakeTAPServer(make_rows(200, ra0=30.0))
    try:
        src = _tap_source(srv_a)
        src.fallbacks = [_tap_source(srv_b, name="probe-b")]

        real_tap_run = mirror._tap_run

        def flaky(fetch, service, query, **kw):
            if fetch.tap_url == srv_a.url:
                raise urllib.error.URLError("primary endpoint down")
            return real_tap_run(fetch, service, query, **kw)

        monkeypatch.setattr(mirror, "_tap_run", flaky)
        cache = str(tmp_path / "cache")
        stats = _sync(src, cache)
        assert stats.pages == 2
        assert stats.failed == 0

        rows = mirror_rows(cache, src)
        assert rows.height == 200
        minimum_ra = rows["ra"].min()
        assert isinstance(minimum_ra, float)
        assert minimum_ra >= 30.0  # rows came from B
        assert srv_a.queries == []  # primary never served anything
    finally:
        srv_a.shutdown()
        srv_b.shutdown()


def test_sync_sends_credentials_to_the_primary_service_only(
    tmp_path: Path, tap_server, monkeypatch
) -> None:
    src = _tap_source(tap_server)
    src.fallbacks = [replace(src, name="probe-b", tap_url="https://b.example/tap")]
    seen: list[tuple[str | None, object]] = []

    def fail(src, cache, *, auth_session, endpoint, **options):
        seen.append((endpoint.tap_url, auth_session))
        raise TapError("down")

    monkeypatch.setattr(mirror, "_mirror_tap", fail)
    session = object()
    with pytest.raises(TapError):
        _sync(src, str(tmp_path / "cache"), auth_session=session)
    assert seen == [(src.tap_url, session), ("https://b.example/tap", None)]


def test_sync_hats_partial_transfer_fails_over(tmp_path: Path, monkeypatch) -> None:
    """A HATS endpoint that died mid-transfer is retried on the fallback.

    Per-file fetch errors are swallowed into ``stats.failed`` (incremental
    mirroring), so the zero-transfer check alone would keep the broken
    partial mirror; the candidate must be judged by its failure delta.
    """
    calls: list = []

    def flaky(src, cache, *, bucket, force, workers, progress_cb, stats, min_free_gib, endpoint):
        calls.append(endpoint.access_identifier)
        if len(calls) == 1:
            stats.files_downloaded += 3
            stats.failed += 2  # primary died partway through the transfer
        else:
            stats.files_skipped += 5  # fallback completes the mirror

    src = CatalogueSource(
        name="probe-hats",
        is_local=False,
        access_method="hats",
        access_identifier="https://a.example.org/cat",
        default_columns=["id", "ra", "dec"],
        fallbacks=["https://b.example.org/cat"],
    )
    monkeypatch.setattr(mirror, "_mirror_remote_hats", flaky)
    stats = _sync(src, str(tmp_path / "cache"))
    assert calls == [
        "https://a.example.org/cat",
        "https://b.example.org/cat",
    ]
    assert stats.files_downloaded == 3
    assert stats.files_skipped == 5
    assert stats.failed == 0  # the mirror is complete, whichever copy served it


@pytest.mark.parametrize("fault", ["missing file", "properties cut short"])
def test_a_copy_that_fails_leaves_a_complete_mirror_from_the_fallback(
    tmp_path: Path, http_tree, monkeypatch, fault: str
) -> None:
    """The mirror was refused as incomplete, or the cut body ended the sync."""
    tree, src = http_tree
    shutil.copytree(tree, tree.parent / "copy")
    src.fallbacks = [src.access_identifier.removesuffix("cat") + "copy"]
    lost = hats_native.list_hats_pixels(tree)[0][2].name
    real_request = mirror._http_request

    def faulty(url: str, bucket, **kwargs):
        if fault == "properties cut short" and "/cat/" in url:
            raise http.client.IncompleteRead(b"", 988)
        if f"/cat/dataset/Norder=0/Dir=0/{lost}" in url and kwargs.get("dest"):
            raise urllib.error.HTTPError(url, 404, "missing", hdrs=None, fp=None)  # type: ignore[arg-type]
        return real_request(url, bucket, **kwargs)

    monkeypatch.setattr(mirror, "_http_request", faulty)
    replica = tmp_path / "replica"
    mirrored = mirror.ensure_mirrored(
        src,
        cache_root=str(tmp_path / "cache"),
        replica_roots=[str(replica)],
        rate_limit_rps=0.0,
        min_free_gib=0.0,
    )
    assert mirrored.path is not None
    assert _tree_ids(mirrored.path) == list(range(120))
    assert mirror.locate_mirrored(src, cache_roots=[str(replica)])


def test_sync_fallback_column_mismatch_refuses(tmp_path: Path, tap_server) -> None:
    """A fallback with different default_columns is refused before any fetch."""
    srv_b = FakeTAPServer(make_rows(50))
    try:
        src = _tap_source(tap_server)
        fb = _tap_source(srv_b, name="probe-b")
        fb.default_columns = ["id", "ra"]  # differs from the primary's
        src.fallbacks = [fb]

        with pytest.raises(CrossMatchError, match="different columns"):
            _sync(src, str(tmp_path / "cache"))
        # the gate fires before any candidate runs: neither server is hit
        assert srv_b.queries == []
        assert len(tap_server.queries) == 0
    finally:
        srv_b.shutdown()


def test_locate_mirrored_probes_roots_in_order(tmp_path: Path, tap_server) -> None:
    """locate_mirrored(cache_roots=[...]) returns the first surviving copy."""
    r1 = str(tmp_path / "root1")
    r2 = str(tmp_path / "root2")
    src = _tap_source(tap_server)
    _sync(src, r2)  # mirrored into root2 only

    root, rel = mirror.locate_mirrored(src, cache_roots=[r1, r2])
    assert root == r2
    assert rel == f"probe/{mirror._version_dir(src)}"

    with pytest.raises(CrossMatchError) as ei:
        mirror.locate_mirrored(src, cache_roots=[r1, str(tmp_path / "root3")])
    msg = str(ei.value)
    assert "not mirrored yet" in msg
    assert r1 in msg and str(tmp_path / "root3") in msg  # lists every probed root


def test_write_hats_native_empty_frame_produces_readable_catalogue(tmp_path: Path) -> None:
    """An empty input (a region/query with no rows) must still mirror as a
    valid, readable HATS catalogue.

    Regression: ``pl.DataFrame([])`` has no columns, so the
    ``partition_info`` ``.select([...])`` raised ``ColumnNotFoundError`` — a
    local input file with zero rows crashed ``--engine ray-union`` with an
    opaque polars error instead of writing an empty catalogue.
    """
    import hats

    empty = pl.DataFrame(schema={"ra": pl.Float64, "dec": pl.Float64, "id": pl.Utf8})
    out = tmp_path / "empty"
    mirror._write_hats_native(empty, out, ra_column="ra", dec_column="dec", threshold=10)

    info = pl.read_csv(out / "partition_info.csv")
    assert info.height == 0
    assert info.columns == [
        "Norder",
        "Dir",
        "Npix",
        "Nfiles",
        "file_loc",
        "file_size",
        "count",
    ]
    props = (out / "hats.properties").read_text()
    assert "hats_nrows=0" in props
    read = hats.read_hats(out)
    assert read.catalog_info.total_rows == 0
    assert read.get_healpix_pixels() == []


# --------------------------------------------------------------------------- #
# LSDB / Apache-style listings and HATS collection roots
# --------------------------------------------------------------------------- #
def test_hats_walk_ignores_absolute_parent_links(monkeypatch) -> None:
    """Apache listings start with ``/parent/dir/``; descending into it 404s.

    LSDB trees are served this way, and the 404 made the whole walk report
    "incomplete", so no LSDB HATS catalogue could be mirrored at all.
    """
    root = "https://example.test/hats/tns/2026-10-22"
    listings = {
        root: ["/hats/tns/", "dataset/", "properties", "partition_info.csv"],
        f"{root}/dataset": ["/hats/tns/2026-10-22/", "Norder=0/", "_common_metadata"],
        f"{root}/dataset/Norder=0": ["/hats/tns/2026-10-22/dataset/", "Dir=0/"],
        f"{root}/dataset/Norder=0/Dir=0": [
            "/hats/tns/2026-10-22/dataset/Norder=0/",
            "Npix=0.parquet",
        ],
    }

    def fake_listing(url, bucket):
        key = url.rstrip("/")
        return list(listings.get(key, [])), key in listings

    monkeypatch.setattr(mirror, "_http_listing", fake_listing)
    monkeypatch.setattr(mirror, "_http_probe", lambda url, bucket: (True, 10))
    monkeypatch.setattr(
        mirror,
        "_http_hats_properties",
        lambda url, bucket: ({"rel": "properties", "size": 3}, 7),
    )

    files, complete = mirror._http_walk_hats(root, mirror.TokenBucket(0))
    assert complete
    rels = {entry["rel"] for entry in files}
    assert "dataset/Norder=0/Dir=0/Npix=0.parquet" in rels
    assert "properties" in rels


def test_http_listing_drops_absolute_and_external_links(monkeypatch) -> None:
    body = (
        b'<a href="/hats/parent/">up</a><a href="Npix=1.parquet">f</a><a href="https://x/y">x</a>'
    )
    monkeypatch.setattr(mirror, "_http_request", lambda url, bucket, **kw: (body, len(body)))
    names, complete = mirror._http_listing("https://example.test/dir", mirror.TokenBucket(0))
    assert complete
    assert names == ["Npix=1.parquet"]


def _no_collection_properties(monkeypatch) -> None:
    """Answer the collection.properties probe with 404 (offline listing tests)."""

    def missing(url, bucket, **_kwargs):
        raise urllib.error.HTTPError(url, 404, "missing", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr(mirror, "_http_request", missing)


def test_resolve_hats_tree_root_descends_a_collection_past_margin_and_index(monkeypatch) -> None:
    root = "https://example.test/hats/gaia_dr3"
    _no_collection_properties(monkeypatch)
    trees = {
        f"{root}/gaia": True,
        f"{root}/gaia_10arcs": True,
        f"{root}/gaia_300arcs": True,
        f"{root}/gaia_source_id_index": True,
    }
    monkeypatch.setattr(
        mirror,
        "_http_hats_properties",
        lambda url, bucket: ({"rel": "properties", "size": 1}, 10) if url in trees else None,
    )
    monkeypatch.setattr(
        mirror,
        "_http_listing",
        lambda url, bucket: (
            ["/hats/", "gaia/", "gaia_10arcs/", "gaia_300arcs/", "gaia_source_id_index/"],
            True,
        ),
    )
    assert mirror.resolve_hats_tree_root(root) == f"{root}/gaia"


def test_resolve_hats_tree_root_keeps_an_ambiguous_collection(monkeypatch) -> None:
    root = "https://example.test/hats/delve"
    _no_collection_properties(monkeypatch)
    monkeypatch.setattr(
        mirror,
        "_http_hats_properties",
        lambda url, bucket: (
            ({"rel": "properties", "size": 1}, 10)
            if url.rsplit("/", 1)[-1] in {"delve_dr2", "delve_dr3_gold"}
            else None
        ),
    )
    monkeypatch.setattr(
        mirror, "_http_listing", lambda url, bucket: (["delve_dr2/", "delve_dr3_gold/"], True)
    )
    assert mirror.resolve_hats_tree_root(root) == root


def test_resolve_hats_tree_root_returns_a_tree_unchanged(monkeypatch) -> None:
    root = "https://example.test/hats/gaia_dr3/gaia"
    monkeypatch.setattr(
        mirror,
        "_http_hats_properties",
        lambda url, bucket: ({"rel": "properties", "size": 1}, 10),
    )

    def fail(url, bucket):
        raise AssertionError("a tree root must not be listed")

    monkeypatch.setattr(mirror, "_http_listing", fail)
    assert mirror.resolve_hats_tree_root(root + "/") == root + "/"


def test_hats_native_rejects_a_remote_source_with_sync_guidance() -> None:
    src = CatalogueSource(
        name="tns",
        is_local=False,
        access_method="hats",
        access_identifier="https://data.lsdb.io/hats/tns/2026-10-22",
    )
    with pytest.raises(CrossMatchError) as excinfo:
        hats_native._hats_root(src)
    message = str(excinfo.value)
    assert "xmatcher sync hats:https://data.lsdb.io/hats/tns/2026-10-22" in message
    assert "ray-union" in message


def test_a_sync_honours_the_configured_free_space_and_a_home_relative_root(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XMATCHER_MIN_FREE_GIB", raising=False)
    frame = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    frame.write_parquet(tmp_path / "t.parquet")
    src = CatalogueSource(
        name="t",
        is_local=True,
        path=tmp_path / "t.parquet",
        ra_column="ra",
        dec_column="dec",
        cache_config={"min_free_gib": 1e9},
    )
    with pytest.raises(CrossMatchError, match="GiB free"):
        mirror.ensure_mirrored(src, cache_root="~/cache")
    copy = mirror.ensure_mirrored(src, cache_root="~/cache", min_free_gib=0)
    assert copy.hats_cache_root == str(tmp_path / "home" / "cache")
    assert not (tmp_path / "~").exists()


def test_a_local_file_has_nothing_to_mirror(tmp_path):
    source = CatalogueSource(name="mine", is_local=True, path=tmp_path / "mine.csv")
    with pytest.raises(InputError, match="'mine' is a local file: only TAP tables and remote HATS"):
        mirror.sync_catalogue(source, cache_root=str(tmp_path / "cache"))
