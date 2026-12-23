"""Remote catalogue mirroring + incremental local cache (TAP and HATS inputs).

Backs the ``engine=ray-union`` pipeline: every remote input (a TAP table, or a
HATS catalogue served over HTTP / ``vos:`` / ``s3://`` / ``hf://``) is mirrored
into a per-catalogue directory under the configured cache root
(``~/.cache/xmatcher`` by default), stored through
:class:`xmatcher.storage.Storage` (POSIX dir or VOSpace ``vos:`` URI).  Re-syncs
are incremental:

* **Remote HATS** — the manifest stores ``{rel: {size}}``; a file whose
  server-reported size matches is skipped (``--force`` / changed size
  refetches).  On HTTP the listing prefers ``partition_info.parquet``
  (authoritative file list + sizes), then ``partition_info.csv`` (Norder/Npix
  → ``dataset/Norder=*/Dir=*/Npix=*.parquet``), and falls back to an HTML
  directory walk (``http.server``-style listings) with per-file HEAD probes
  for sizes.
* **TAP full table** — pages of :data:`DEFAULT_PAGE_SIZE` rows in the order of
  a unique, non-null key column (the id column, else RA), each continuing after
  the last key of the one before.  The table is counted first and refused above
  ``max_rows`` (:data:`DEFAULT_MAX_ROWS`), and the mirror is published only when
  it holds every counted row.  A re-sync counts the rows of each stored page's
  key range and fetches the ranges whose count changed; it cannot see edits
  that keep the count, so use ``--force`` for mutable tables or pin an
  immutable upstream release.

Rate limiting: one :class:`TokenBucket` per remote host, shared across worker
threads.  HTTP 429/503 → wait ``Retry-After`` (or 1 s) + exponential backoff
(cap 60 s, 3 retries). Truncated bodies (``http.client.IncompleteRead``) and
transient ``URLError``/``OSError`` use the same backoff. ``rate_limit_rps=0``
disables throttling.

The local HATS copy mirrors the *original* catalogue untouched: TAP pages are
kept under ``<cache>/<name>/raw/pages/`` (they double as the incremental
store), and the converted HATS catalogue lives under
``<cache>/<name>/<version>/``.
"""

from __future__ import annotations

import calendar
import contextlib
import hashlib
import http.client
import io as _io
import json
import logging
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import polars as pl

from . import io_utils
from .exceptions import CrossMatchError, InputError, TapError
from .hats_properties import hats_properties, partition_rel, write_hats_metadata
from .hf import HFRemote, is_hf_uri
from .http_retry import DEFAULT_DELAY_S, backoff_sleep, retry_after_seconds
from .remote_tap import _quote_id, _select_columns, _table_ref
from .s3 import S3Remote, is_s3_uri, split_s3_uri
from .sources import CatalogueSource, is_remote_hats_uri
from .storage import LocalStorage, Storage, all_cache_roots, community_roots, open_storage

logger = logging.getLogger(__name__)

DEFAULT_PAGE_SIZE = 100_000
#: Rows above which a TAP table is refused by default (``--max-rows``).
DEFAULT_MAX_ROWS = 1_000_000
_MANIFEST_NAME = "sync.json"
#: Version of the HATS layout ``_write_hats_native`` produces (see there).
#: 3: the root properties file is ``hats.properties`` (hats 0.12 reads no
#: other name); trees of layout 2 carry only the legacy ``properties``.
_HATS_LAYOUT = 3
#: Version of the stored TAP pages and their registry (:func:`_mirror_tap`).
_TAP_PAGES_LAYOUT = 2
#: The same for local files converted into the cache (:func:`_local_tree`).
_LOCAL_LAYOUT = 5
#: HATS properties file names, in lookup order: HATS v1.0 first, so a tree
#: that still carries a legacy v0 ``properties`` is read from its current file.
PROPERTIES_NAMES = ("hats.properties", "properties")
_HATS_PROPERTIES_RELS = (
    "hats.properties",
    "properties",
    "dataset/hats.properties",
    "dataset/properties",
)
_HATS_METADATA_NAMES = frozenset(
    {
        "properties",
        "hats.properties",
        "partition_info.csv",
        "partition_info.parquet",
        "_common_metadata",
        "_metadata",
        "point_map.fits",
        "skymap.fits",
    }
)
_HTTP_RETRIES = 3
#: What a failed HTTP request raises: URLError and HTTPError are OSErrors, but
#: a body cut short is an ``http.client.IncompleteRead``, which is not.
_HTTP_ERRORS = (OSError, http.client.HTTPException)
# A remote HATS sync rewrites its manifest at least this often (seconds), so an
# interrupted or killed multi-day sync resumes instead of starting over.
_MANIFEST_CHECKPOINT_S = 30.0
_DEFAULT_MIN_FREE_GB = 10.0
# Auxiliary HATS trees published beside a catalogue: HEALPix margin caches and
# id indexes.  They are real HATS trees but not the survey catalogue.
# LSDB names them `*_margin_10arcsec` / `*_index_object_id`; hats-import uses
# `*_10arcs` / `*_source_id_index`.
_AUXILIARY_TREE = re.compile(r"(?:\d+arcs(?:ec)?|_margin(?:_|$)|_index(?:_|$))")


def _min_free_gb(explicit: float | None) -> float:
    """Resolve the free-space floor: explicit > env > 10 GiB default."""
    if explicit is not None:
        return float(explicit)
    env = os.environ.get("XMATCHER_MIN_FREE_GIB")
    return float(env) if env else _DEFAULT_MIN_FREE_GB


# --------------------------------------------------------------------------- #
# rate limiter
# --------------------------------------------------------------------------- #
class TokenBucket:
    """Per-host rate limiter (token bucket, thread-safe)."""

    def __init__(self, rps: float, burst: int = 10) -> None:
        if rps < 0:
            raise ValueError("rate limit cannot be negative")
        self.rps = float(rps)
        self.burst = max(1, int(burst))
        self._tokens = float(self.burst)
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a token is available (no-op when ``rps == 0``)."""
        if self.rps <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.burst, self._tokens + (now - self._updated) * self.rps)
                self._updated = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self.rps
            time.sleep(wait)


# --------------------------------------------------------------------------- #
# stats + plan
# --------------------------------------------------------------------------- #
@dataclass
class SyncStats:
    """Counters returned by :func:`sync_catalogue`."""

    bytes_downloaded: int = 0
    files_downloaded: int = 0
    files_skipped: int = 0
    failed: int = 0
    pages: int = 0
    converted: bool = False

    def merge(self, other: SyncStats) -> None:
        self.bytes_downloaded += other.bytes_downloaded
        self.files_downloaded += other.files_downloaded
        self.files_skipped += other.files_skipped
        self.failed += other.failed
        self.pages += other.pages
        self.converted = self.converted or other.converted


# --------------------------------------------------------------------------- #
# source classification
# --------------------------------------------------------------------------- #
def _is_remote_hats(src: CatalogueSource) -> bool:
    return src.access_method == "hats" and is_remote_hats_uri(src.access_identifier)


def _rate_host(src: CatalogueSource) -> str | None:
    if src.access_method == "tap":
        return urllib.parse.urlparse(src.tap_url or "").netloc or None
    ident = src.access_identifier or ""
    if ident.startswith(("http://", "https://")):
        return urllib.parse.urlparse(ident).netloc or None
    if is_s3_uri(ident):
        return f"{split_s3_uri(ident)[0]}.s3.amazonaws.com"
    if is_hf_uri(ident):
        return urllib.parse.urlparse(HFRemote(ident).endpoint).netloc or None
    return None


def _sha1_str(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "catalogue").strip("_")
    return cleaned or "catalogue"


def _version_dir(src: CatalogueSource) -> str:
    """Deterministic cache subdir for a remote source (stable across runs)."""
    if src.access_method == "tap":
        # Without the user:password@ a URL can carry.
        host = urllib.parse.urlparse(src.tap_url or "").netloc.rpartition("@")[2] or "tap"
        table = (src.access_identifier or "table").replace("/", ".")
        return f"tap-{_safe_name(host)}-{_safe_name(table)}-{_sha1_str(f'{src.tap_url}/{src.access_identifier}', 8)}"
    # A trailing slash names the same tree; it must not mirror it a second time.
    ident = (src.access_identifier or "").rstrip("/")
    if is_s3_uri(ident):
        scheme = "s3"
    elif is_hf_uri(ident):
        scheme = "hf"
    elif ident.startswith("vos:"):
        scheme = "vos"
    else:
        scheme = "http"
    return f"hats-{scheme}-{_sha1_str(ident, 12)}"


# --------------------------------------------------------------------------- #
# HTTP helpers
# --------------------------------------------------------------------------- #
def _http_request(
    url: str,
    bucket: TokenBucket,
    *,
    head: bool = False,
    range_probe: bool = False,
    dest: Path | None = None,
) -> tuple[bytes | None, int | None]:
    """GET (or HEAD) ``url`` under the token bucket with 429/5xx backoff.

    Returns ``(body, content_length)``; the body is ``None`` for HEAD and when
    ``dest`` is given, in which case it is streamed to that file in 1 MiB
    chunks (a multi-GiB partition never sits in memory) and a body shorter
    than ``Content-Length`` is retried like a dropped connection.  Raises the
    underlying exception after retries are exhausted.
    """
    last_exc: Exception | None = None
    for attempt in range(_HTTP_RETRIES):
        bucket.acquire()
        try:
            headers = {"Range": "bytes=0-0"} if range_probe else {}
            req = urllib.request.Request(url, headers=headers, method="HEAD" if head else "GET")
            with urllib.request.urlopen(req, timeout=120) as resp:
                length = resp.headers.get("Content-Length")
                size = int(length) if length and length.isdigit() else None
                if range_probe:
                    content_range = resp.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes\s+\d+-\d+/(\d+)", content_range)
                    if match:
                        size = int(match.group(1))
                if head:
                    return None, size
                if dest is not None:
                    with open(dest, "wb") as out:
                        # read(amt) returns b"" instead of raising when a sized
                        # body ends early, so check the length explicitly.
                        shutil.copyfileobj(resp, out, length=1 << 20)
                        received = out.tell()
                    if size is not None and received != size:
                        raise http.client.IncompleteRead(b"", size - received)
                    return None, size
                body = resp.read(1) if range_probe else resp.read()
                return body, size
        except urllib.error.HTTPError as exc:
            last_exc = exc
            # Retry rate-limits and transient 5xx (archive politeness + failover).
            if exc.code in (429, 502, 503, 504):
                delay = retry_after_seconds(exc.headers.get("Retry-After") if exc.headers else None)
            else:
                raise
        except _HTTP_ERRORS as exc:
            # Truncated bodies are common on long HATS parquet GETs.
            last_exc = exc
            delay = DEFAULT_DELAY_S
        if attempt < _HTTP_RETRIES - 1:
            backoff_sleep(delay, attempt)
    assert last_exc is not None
    raise last_exc


def _http_listing(url: str, bucket: TokenBucket) -> tuple[list[str], bool]:
    """Entry names and whether the HTTP directory listing was retrieved."""
    # Directory URLs need the trailing slash on services (notably CDS) that
    # otherwise serve the parent index for ``.../main``.
    url = url.rstrip("/") + "/"
    try:
        body, _ = _http_request(url, bucket)
    except _HTTP_ERRORS:
        return [], False
    if not body:
        return [], False
    text = body.decode("utf-8", errors="replace")
    names: list[str] = []
    for m in re.finditer(r'href="([^"?#]+)"', text):
        name = m.group(1)
        if name in (".", ".."):
            continue
        if name.startswith("/") or "://" in name:
            # Absolute links are not entries of this directory: Apache-style
            # listings put a "/parent/dir/" row at the top, and descending
            # into it 404s, which used to make the whole walk look incomplete
            # (LSDB trees therefore could not be mirrored at all).
            continue
        names.append(urllib.parse.unquote(name))
    return names, True


def _http_probe(url: str, bucket: TokenBucket) -> tuple[bool, int | None]:
    """Return whether a HEAD request succeeded, even when size is unknown."""
    try:
        _, size = _http_request(url, bucket, head=True)
        return True, size
    except urllib.error.HTTPError as exc:
        # 405: method not allowed; 501: the CDS on-the-fly HATS service does
        # not implement HEAD.  Fall back to a one-byte ranged GET.
        if exc.code not in (405, 501):
            return False, None
        try:
            body, size = _http_request(url, bucket, range_probe=True)
            return body is not None, size
        except _HTTP_ERRORS:
            return False, None
    except _HTTP_ERRORS:
        return False, None


def _join_rel(prefix: str, rel: str) -> str:
    prefix = prefix.strip("/")
    rel = rel.lstrip("/")
    return f"{prefix}/{rel}" if prefix else rel


def _has_hats_properties(cache: Storage, prefix: str) -> bool:
    """True when a HATS properties file (``properties`` or ``hats.properties``) exists."""
    return any(cache.exists(_join_rel(prefix, rel)) for rel in _HATS_PROPERTIES_RELS)


def _verify_parquet_file(path: Path, *, expected_rows: int | None = None) -> int:
    """Verify Parquet magic/footer and optional row count; return ``num_rows``."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    pf = pq.ParquetFile(path)
    num_rows = int(pf.metadata.num_rows)
    if num_rows < 0:
        raise OSError(f"Parquet file {path.name} reports negative row count ({num_rows})")
    if expected_rows is not None and num_rows != expected_rows:
        raise OSError(f"Parquet file {path.name} has {num_rows} rows, expected {expected_rows}")
    return num_rows


def _verify_parquet_metadata_file(path: Path) -> None:
    """Verify a Parquet ``_metadata`` or ``_common_metadata`` file footer."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    pq.read_metadata(path)


def _http_hats_properties(root: str, bucket: TokenBucket) -> tuple[dict[str, Any], int] | None:
    """Find parseable HATS properties, rejecting generic login/error pages."""
    for rel in _HATS_PROPERTIES_RELS:
        try:
            body, size = _http_request(f"{root}/{rel}", bucket)
        except _HTTP_ERRORS:
            continue
        if not body:
            continue
        row_count = _hats_property_count(body)
        if row_count is not None:
            entry = _properties_entry(rel, size, body, row_count)
            return {**entry, "sha256": hashlib.sha256(body).hexdigest()}, row_count
    return None


def _properties_entry(rel: str, size: int | None, body: bytes, row_count: int) -> dict[str, Any]:
    """The listing entry of a properties file, with what it says of the partitions."""
    suffix = _properties_dict(body).get("hats_npix_suffix") or ".parquet"
    return {"rel": rel, "size": size, "nrows": row_count, "npix_suffix": suffix}


def _pixel_file(loc: str, npix_suffix: str) -> str | None:
    """The file of a listed partition, or ``None`` when it is a directory of files."""
    if loc.endswith(".parquet"):
        return loc
    return None if npix_suffix == "/" else f"{loc}{npix_suffix}"


_COLLECTION_PROPERTIES = "collection.properties"


def _tree_properties_rel(reader: Any) -> str | None:
    """Rel of a tree's HATS properties file, or ``None`` when it has none."""
    for rel in _HATS_PROPERTIES_RELS:
        if reader.exists(rel):
            return rel
    return None


def _properties_dict(body: bytes) -> dict[str, str]:
    """Parse a HATS ``key=value`` properties file (comments and blanks ignored)."""
    props: dict[str, str] = {}
    for line in body.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        props[key.strip().lower()] = value.strip()
    return props


def _collection_primary(body: bytes, root: str) -> str | None:
    """Relative primary-tree path named by a ``collection.properties`` body.

    ``hats_primary_table_url`` is relative to the collection; an absolute URL
    or a path that climbs out of the collection is refused rather than
    followed.
    """
    primary = (_properties_dict(body).get("hats_primary_table_url") or "").strip().strip("/")
    if not primary:
        return None
    if "://" in primary or any(part in ("", ".", "..") for part in primary.split("/")):
        logger.warning("HATS collection %s names an unsafe primary table %r", root, primary)
        return None
    return primary


def _resolve_reader_tree_root(url: str, reader: Any) -> str:
    """Descend a remote HATS *collection* root to the catalogue tree it holds.

    LSDB publishes the same layout over HTTPS, on S3 and on Hugging Face: a
    collection prefix with ``collection.properties`` and one primary tree
    named by ``hats_primary_table_url``, beside HEALPix margin caches and id
    indexes.  The properties file is authoritative; the listing is only a
    fallback, and an ambiguous prefix is returned unchanged so the caller
    reports "no HATS partitions" instead of silently matching a margin cache.
    """
    root = url.rstrip("/")
    if _tree_properties_rel(reader) is not None:
        return url  # already a tree: keep the caller's exact URL

    primary = None
    if reader.exists(_COLLECTION_PROPERTIES):
        primary = _collection_primary(reader.read_bytes(_COLLECTION_PROPERTIES), root)
    if primary:
        candidate = f"{root}/{primary}"
        if _tree_properties_rel(reader.child(primary)) is not None:
            logger.info("HATS collection %s resolves to its primary tree %s", root, candidate)
            return candidate
        logger.warning(
            "HATS collection %s names a primary table %r without HATS properties",
            root,
            primary,
        )

    trees = [
        f"{root}/{name.strip('/')}"
        for name in reader.list()
        if name.endswith("/") and _tree_properties_rel(reader.child(name.strip("/"))) is not None
    ]
    if len(trees) > 1:
        primary_trees = [t for t in trees if not _AUXILIARY_TREE.search(t.rsplit("/", 1)[-1])]
        if len(primary_trees) == 1:
            trees = primary_trees
    if len(trees) == 1:
        logger.info("HATS collection %s resolves to its single tree %s", root, trees[0])
        return trees[0]
    if trees:
        logger.warning(
            "HATS collection %s holds %d catalogues (%s); pass one tree URL",
            root,
            len(trees),
            ", ".join(trees),
        )
    return root


def resolve_hats_tree_root(url: str, *, bucket: TokenBucket | None = None) -> str:
    """Descend a HATS *collection* root to the single catalogue tree it holds.

    LSDB and the IVOA registry publish collection roots
    (``https://data.lsdb.io/hats/gaia_dr3/``) whose child directories are the
    HATS trees (``…/gaia_dr3/gaia/``).  xmatcher mirrors one tree, so a
    collection URL is resolved once here: the tree named by
    ``collection.properties`` (``hats_primary_table_url``) wins, then a single
    non-auxiliary child tree in the listing.  The URL is returned unchanged
    when it already is a tree, when neither source names a tree, or when the
    listing holds several catalogues — guessing between them would match
    the wrong sky, so the caller gets the normal "no HATS partitions" error
    instead.
    """
    root = url.rstrip("/")
    if is_s3_uri(root):
        return _resolve_reader_tree_root(root, S3Remote(root, limiter=bucket))
    if is_hf_uri(root):
        return _resolve_reader_tree_root(root, HFRemote(root, limiter=bucket))
    if not root.startswith(("http://", "https://")):
        return root
    bucket = bucket or TokenBucket(1.0)
    if _http_hats_properties(root, bucket) is not None:
        return url  # already a tree: keep the caller's exact URL

    # collection.properties is authoritative, as on S3 and Hugging Face. LSDB
    # serves collection roots as landing pages whose links are absolute, so
    # the directory listing below finds no trees there.
    try:
        body, _ = _http_request(f"{root}/{_COLLECTION_PROPERTIES}", bucket)
    except _HTTP_ERRORS:
        body = None
    primary_rel = (
        _collection_primary(body, root) if body and not body.lstrip().startswith(b"<") else None
    )
    if primary_rel:
        candidate = f"{root}/{primary_rel}"
        if _http_hats_properties(candidate, bucket) is not None:
            logger.info("HATS collection %s resolves to its primary tree %s", root, candidate)
            return candidate
        logger.warning(
            "HATS collection %s names a primary table %r without HATS properties",
            root,
            primary_rel,
        )

    names, complete = _http_listing(f"{root}/", bucket)
    if not complete:
        return root
    base = urllib.parse.urlparse(f"{root}/")
    trees: list[str] = []
    for name in names:
        joined = urllib.parse.urlparse(urllib.parse.urljoin(f"{root}/", name))
        if joined.netloc != base.netloc or not joined.path.startswith(base.path):
            continue
        child = joined.path[len(base.path) :].strip("/")
        if not child or "/" in child:
            continue
        candidate = f"{root}/{child}"
        if candidate in trees:
            continue
        if _http_hats_properties(candidate, bucket) is not None:
            trees.append(candidate)
    if len(trees) > 1:
        # A collection usually holds the catalogue plus auxiliary trees: HEALPix
        # margin caches (`*_5arcs`, `*_10arcs`) and id indexes.  Those are not
        # the catalogue, so drop them; if one primary tree is left, use it.
        primary = [
            url
            for url in trees
            if not _AUXILIARY_TREE.search(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
        ]
        if len(primary) == 1:
            trees = primary
        else:
            logger.warning(
                "HATS collection %s holds %d catalogues (%s); pass one tree URL",
                root,
                len(trees),
                ", ".join(trees),
            )
            return root
    if len(trees) == 1:
        logger.info("HATS collection %s resolves to its single tree %s", root, trees[0])
        return trees[0]
    return root


def _hats_property_count(body: bytes) -> int | None:
    props = {}
    for line in body.decode("utf-8", errors="replace").splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            props[key.strip().lower()] = value.strip()
    try:
        row_count = int(props["hats_nrows"])
    except (KeyError, ValueError):
        return None
    return row_count if row_count >= 0 and any(key.startswith("hats_") for key in props) else None


def _validate_hats_partition_info(info: pl.DataFrame, row_count: int, rel: str) -> None:
    """Reject partition tables that cannot account for the advertised rows."""
    if row_count > 0 and info.height == 0:
        raise OSError(f"{rel} does not agree with hats_nrows; preserving the existing mirror")
    if "count" in info.columns:
        counts = [_as_size(value) for value in info["count"].to_list()]
        if any(count is None or count < 0 for count in counts):
            raise OSError(
                f"{rel} contains invalid partition counts; preserving the existing mirror"
            )
        if sum(int(count) for count in counts if count is not None) != row_count:
            raise OSError(
                f"{rel} counts do not agree with hats_nrows; preserving the existing mirror"
            )


# --------------------------------------------------------------------------- #
# remote HATS listing
# --------------------------------------------------------------------------- #
def _partition_info_with_file_locs(info: pl.DataFrame, *, context: str) -> pl.DataFrame:
    """Ensure a partition table exposes ``file_loc`` (synthesize from Norder/Npix)."""
    if "file_loc" in info.columns:
        return info
    column_names = {column.lower(): column for column in info.columns}
    if "norder" not in column_names or "npix" not in column_names:
        raise OSError(f"invalid HATS listing at {context}; preserving the existing mirror")
    file_locs: list[str] = []
    for row in info.rows(named=True):
        try:
            order = int(row[column_names["norder"]])
            pix = int(row[column_names["npix"]])
        except (TypeError, ValueError, KeyError) as exc:
            raise OSError(
                f"invalid pixel row in HATS listing at {context}; preserving the existing mirror"
            ) from exc
        file_locs.append(f"Norder={order}/Dir={(pix // 10000) * 10000}/Npix={pix}")
    return info.with_columns(pl.Series("file_loc", file_locs))


def _http_partition_files_from_info(
    *,
    root: str,
    info: pl.DataFrame,
    info_rel: str,
    info_size: int | None,
    properties: dict[str, Any],
    row_count: int,
    bucket: TokenBucket,
    probe_pixels: bool,
    generation: str | None = None,
) -> list[dict[str, Any]]:
    """Build an HTTP HATS file list from a parsed partition_info table.

    Unprobed pixels have no size to compare on re-sync, so they carry
    ``generation`` (a digest of the properties and partition table): the
    manifest skips them while the tree they were fetched from is unchanged.
    """
    info = _partition_info_with_file_locs(info, context=info_rel)
    _validate_hats_partition_info(info, row_count, info_rel)
    # Root-level CSV (common on LIneA) still stores pixels under dataset/.
    base = "dataset" if info_rel.startswith("dataset/") or info_rel.endswith(".csv") else ""
    files: list[dict[str, Any]] = [{"rel": info_rel, "size": info_size}]
    for row in info.rows(named=True):
        raw_loc = row.get("file_loc")
        if not isinstance(raw_loc, str) or not raw_loc.strip():
            raise OSError(f"invalid file_loc in {info_rel}; preserving the existing mirror")
        loc = raw_loc.strip().strip("/")
        if any(part in (".", "..") for part in loc.split("/")):
            raise OSError(f"unsafe file_loc in {info_rel}; preserving the existing mirror")
        rel = f"{base}/{loc}" if base else loc
        rel = rel.replace("//", "/")
        nfiles = _as_size(row.get("Nfiles")) or 1
        single = _pixel_file(rel, properties.get("npix_suffix", ".parquet"))
        if single is not None and (nfiles == 1 or single == rel):
            entry_dict: dict[str, Any] = {"rel": single, "size": _as_size(row.get("file_size"))}
            if (expected_count := _as_size(row.get("count"))) is not None:
                entry_dict["count"] = expected_count
            if not probe_pixels:
                # CSV listings on large trees (e.g. PS1 otmo, ~27k pixels) would spend
                # hours on HEAD probes before any GET; trust the HATS path convention.
                files.append({**entry_dict, "generation": generation})
                continue
            found, remote_size = _http_probe(f"{root}/{single}", bucket)
            if found:
                if remote_size is not None:
                    entry_dict["size"] = remote_size
                files.append(entry_dict)
                continue
            if single == rel:
                raise OSError(
                    f"partition {loc!r} advertised by {info_rel} is unavailable; "
                    "preserving the existing mirror"
                )
        # A directory of files: the server's index of it names them.
        names, complete = _http_listing(f"{root}/{rel}", bucket)
        parts = [name.strip("/") for name in names if name.lower().endswith(".parquet")]
        if not complete or not parts:
            raise OSError(
                f"partition {loc!r} advertised by {info_rel} is unavailable; "
                "preserving the existing mirror"
            )
        if nfiles not in (1, len(parts)):
            raise OSError(
                f"partition {loc!r} advertised by {info_rel} is incomplete; "
                "preserving the existing mirror"
            )
        for part in parts:
            if Path(part).name != part:
                raise OSError(f"unsafe partition filename in {info_rel}")
            candidate = f"{rel}/{part}"
            if not probe_pixels:
                files.append({"rel": candidate, "size": None, "generation": generation})
                continue
            found, remote_size = _http_probe(f"{root}/{candidate}", bucket)
            if not found:
                raise OSError(
                    f"partition file {candidate!r} advertised by {info_rel} "
                    "is unavailable; preserving the existing mirror"
                )
            files.append({"rel": candidate, "size": remote_size})

    files.append(properties)
    metadata_files = (
        "dataset/partition_info.parquet",
        "partition_info.parquet",
        "dataset/partition_info.csv",
        "partition_info.csv",
        "dataset/_common_metadata",
        "dataset/_metadata",
        "_common_metadata",
        "_metadata",
        "point_map.fits",
        "skymap.fits",
    )
    known = {entry["rel"] for entry in files}
    for extra in metadata_files:
        if extra in known:
            continue
        found, size = _http_probe(f"{root}/{extra}", bucket)
        if found:
            files.append({"rel": extra, "size": size})
    schema_files = {
        "dataset/_common_metadata",
        "dataset/_metadata",
        "_common_metadata",
        "_metadata",
    }
    if row_count == 0 and not any(entry["rel"] in schema_files for entry in files):
        raise OSError(f"empty HATS catalogue {root} has no readable schema metadata")
    return files


def _remote_hats_listing(
    src: CatalogueSource, bucket: TokenBucket | None = None
) -> list[dict[str, Any]]:
    """List ``{rel, size}`` pairs for every HATS file on the remote source.

    Prefers ``partition_info.parquet`` (authoritative list + sizes), then
    ``partition_info.csv`` (Norder/Npix → dataset pixel paths), then an HTML
    walk (``http.server`` listings), then a tree-reader walk (``vos:``,
    ``s3://``, ``hf://``).
    """
    ident = src.access_identifier or ""
    reader = _remote_reader(ident, bucket)
    if reader is not None:
        return _storage_hats_listing(reader, ident)
    if bucket is None:
        bucket = TokenBucket(1.0)
    root = ident.rstrip("/")
    for info_rel in ("dataset/partition_info.parquet", "partition_info.parquet"):
        try:
            body, info_size = _http_request(f"{root}/{info_rel}", bucket)
        except _HTTP_ERRORS:
            continue
        if not body:
            continue
        if not body.startswith(b"PAR1"):
            # CDS (and some other on-the-fly HATS services) answer a missing
            # partition_info.parquet with a 200 HTML directory index.  That is
            # not an authoritative table; fall through to CSV / HTML walk.
            continue
        try:
            info = pl.read_parquet(_io.BytesIO(body))
            if "file_loc" not in info.columns:
                continue
            properties_info = _http_hats_properties(root, bucket)
            if properties_info is None:
                continue
            properties, row_count = properties_info
            return _http_partition_files_from_info(
                root=root,
                info=info,
                info_rel=info_rel,
                info_size=info_size,
                properties=properties,
                row_count=row_count,
                bucket=bucket,
                probe_pixels=True,
            )
        except (ImportError, OSError, ValueError):
            # A parsed authoritative table with malformed or missing partitions
            # is incomplete. Falling back to a directory walk could then prune
            # files the table still advertises.
            raise
    for info_rel in ("dataset/partition_info.csv", "partition_info.csv"):
        try:
            body, info_size = _http_request(f"{root}/{info_rel}", bucket)
        except _HTTP_ERRORS:
            continue
        if not body or body.lstrip().startswith(b"<"):
            # HTML directory index disguised as a 200 for a missing CSV.
            continue
        try:
            info = pl.read_csv(_io.BytesIO(body))
        except Exception:  # noqa: BLE001 - try the next listing source
            continue
        properties_info = _http_hats_properties(root, bucket)
        if properties_info is None:
            continue
        properties, row_count = properties_info
        generation = hashlib.sha256(
            f"{properties['sha256']}:{hashlib.sha256(body).hexdigest()}".encode()
        ).hexdigest()
        try:
            return _http_partition_files_from_info(
                root=root,
                info=info,
                info_rel=info_rel,
                info_size=info_size,
                properties=properties,
                row_count=row_count,
                bucket=bucket,
                probe_pixels=False,
                generation=generation,
            )
        except (ImportError, OSError, ValueError):
            raise
    files, complete = _http_walk_hats(root, bucket)
    if complete:
        return files
    raise OSError(f"could not obtain a complete HATS listing from {root}")


def _as_size(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _http_walk_hats(root: str, bucket: TokenBucket) -> tuple[list[dict[str, Any]], bool]:
    """Walk accessible HTML listings, returning files and listing completeness."""
    # CDS serves ``.../main`` as the parent collection index and ``.../main/``
    # as the catalogue itself; ``_http_listing`` adds the trailing slash.
    out: list[dict[str, Any]] = []
    root_names, complete = _http_listing(root, bucket)
    if not complete:
        return [], False
    dataset_listed = False
    for name in root_names:
        rel = name.strip("/")
        if rel == "dataset":
            dataset_listed = True
        if rel.startswith("Norder="):
            entries, complete = _walk_order_dir(f"{root}/{rel}", bucket, rel)
            out.extend(entries)
            if not complete:
                return out, False
        elif rel.lower().endswith(".parquet") or Path(rel).name in _HATS_METADATA_NAMES:
            found, size = _http_probe(f"{root}/{rel}", bucket)
            if not found:
                # LSDB collection pages sometimes advertise hats.properties while
                # only ``properties`` exists (e.g. Euclid Q1). Skip missing
                # metadata names; pixel completeness is checked below.
                if Path(rel).name in _HATS_METADATA_NAMES:
                    continue
                return out, False
            out.append({"rel": rel, "size": size})

    if dataset_listed:
        dataset_names, complete = _http_listing(f"{root}/dataset", bucket)
        if not complete:
            return out, False
        for name in dataset_names:
            child = name.strip("/")
            rel = f"dataset/{child}"
            if child.startswith("Norder="):
                entries, complete = _walk_order_dir(f"{root}/dataset/{child}", bucket, rel)
                out.extend(entries)
                if not complete:
                    return out, False
            elif child.lower().endswith(".parquet") or child in _HATS_METADATA_NAMES:
                found, size = _http_probe(f"{root}/{rel}", bucket)
                if not found:
                    if child in _HATS_METADATA_NAMES:
                        continue
                    return out, False
                out.append({"rel": rel, "size": size})
    properties_info = _http_hats_properties(root, bucket)
    if properties_info is None or not out:
        return [], False
    properties, row_count = properties_info
    out = [entry for entry in out if entry["rel"] not in _HATS_PROPERTIES_RELS]
    out.append(properties)
    has_pixels = any("Norder=" in entry["rel"] for entry in out)
    has_partition_info = any(
        Path(entry["rel"]).name in ("partition_info.parquet", "partition_info.csv") for entry in out
    )
    has_schema = any(entry["rel"].endswith(("_common_metadata", "_metadata")) for entry in out)
    if (row_count > 0 and not has_pixels) or (
        row_count == 0 and not (has_partition_info and has_schema)
    ):
        return [], False
    return out, True


def _is_absolute_link(name: str) -> bool:
    """True for ``/parent/dir`` and ``scheme://host`` hrefs.

    Directory listings put a parent-directory row at the top; it names a
    sibling path, not an entry of the directory being walked, and descending
    into it 404s.
    """
    return name.startswith("/") or "://" in name


def _walk_order_dir(
    url: str, bucket: TokenBucket, prefix: str
) -> tuple[list[dict[str, Any]], bool]:
    out: list[dict[str, Any]] = []
    names, complete = _http_listing(url, bucket)
    if not complete:
        return [], False
    for name in names:
        if _is_absolute_link(name):
            continue
        child = name.strip("/")
        if child.startswith("Dir="):
            entries, complete = _walk_dir(url + "/" + child, bucket, f"{prefix}/{child}")
            out.extend(entries)
            if not complete:
                return out, False
    return out, True


def _walk_dir(url: str, bucket: TokenBucket, prefix: str) -> tuple[list[dict[str, Any]], bool]:
    out: list[dict[str, Any]] = []
    names, complete = _http_listing(url, bucket)
    if not complete:
        return [], False
    for name in names:
        if _is_absolute_link(name):
            continue
        child = name.strip("/")
        rel = f"{prefix}/{child}" if prefix else child
        if child.lower().endswith(".parquet"):
            found, size = _http_probe(url + "/" + child, bucket)
            if not found:
                return out, False
            out.append({"rel": rel, "size": size})
        elif name.endswith("/"):  # multi-file pixel dir (Npix=NN/…)
            files, complete = _http_listing(url + "/" + child, bucket)
            if not complete:
                return out, False
            for f in files:
                child_file = f.strip("/")
                if child_file.lower().endswith(".parquet"):
                    found, size = _http_probe(url + "/" + child + "/" + child_file, bucket)
                    if not found:
                        return out, False
                    out.append({"rel": rel + "/" + child_file, "size": size})
    return out, True


def _index_children(index: dict[str, int]) -> dict[str, set[str]]:
    """``{parent rel: {child names}}`` from a flat ``{key: size}`` index.

    Directories keep a trailing ``/`` so the part-file filter and the replica
    walker can tell them apart without another request.
    """
    tree: dict[str, set[str]] = {}
    for key in index:
        parts = key.split("/")
        for depth, part in enumerate(parts):
            parent = "/".join(parts[:depth])
            tree.setdefault(parent, set()).add(part + ("/" if depth < len(parts) - 1 else ""))
    return tree


def _storage_hats_listing(reader: Any, ident: str) -> list[dict[str, Any]]:
    """List a HATS tree through a non-HTTP tree reader (``vos:``, ``s3://``, ``hf://``)."""
    storage = reader
    props_rel = _tree_properties_rel(storage)
    if props_rel is None:
        raise OSError(
            f"could not confirm HATS properties at {ident}; preserving the existing mirror"
        )
    with tempfile.TemporaryDirectory(prefix="xmatcher-hats-list-") as directory:
        props_path = Path(directory) / Path(props_rel).name
        storage.stage_in(props_rel, props_path)
        props_body = props_path.read_bytes()
        row_count = _hats_property_count(props_body)
        if row_count is None:
            raise OSError(f"invalid HATS properties at {ident}; preserving the existing mirror")

    info_rel = None
    info = None
    for candidate in ("dataset/partition_info.parquet", "partition_info.parquet"):
        if storage.exists(candidate):
            try:
                info = storage.read_parquet(candidate)
            except Exception:  # noqa: BLE001 - try the canonical CSV copy
                continue
            info_rel = candidate
            break
    if info is None:
        for candidate in ("dataset/partition_info.csv", "partition_info.csv"):
            if not storage.exists(candidate):
                continue
            try:
                with tempfile.TemporaryDirectory(prefix="xmatcher-hats-list-") as directory:
                    local = Path(directory) / "partition_info.csv"
                    storage.stage_in(candidate, local)
                    info = pl.read_csv(local)
            except Exception:  # noqa: BLE001
                continue
            info_rel = candidate
            break
    if info_rel is None:
        raise OSError(
            f"could not confirm a complete HATS listing at {ident}; preserving the existing mirror"
        )
    assert info is not None
    info = _partition_info_with_file_locs(info, context=ident)
    _validate_hats_partition_info(info, row_count, info_rel)
    base = "dataset" if info_rel.startswith("dataset/") or info_rel.endswith(".csv") else ""
    # S3 and Hugging Face report every object size in one paginated listing;
    # using it turns two HEAD probes per partition into one request per page.
    index = storage.index() if callable(getattr(storage, "index", None)) else None
    children = _index_children(index) if index is not None else None

    def exists(rel: str) -> bool:
        return rel in index if index is not None else storage.exists(rel)

    def size(rel: str) -> int:
        return index.get(rel, -1) if index is not None else storage.size(rel)

    def list_children(rel: str) -> list[str]:
        if children is not None:
            return sorted(children.get(rel.strip("/"), ()))
        return storage.list(rel)

    properties = _properties_entry(props_rel, size(props_rel), props_body, row_count)
    out: list[dict[str, Any]] = [
        properties,
        {"rel": info_rel, "size": size(info_rel)},
    ]
    for row in info.rows(named=True):
        raw_loc = row.get("file_loc")
        if not isinstance(raw_loc, str) or not raw_loc.strip():
            raise OSError(f"invalid file_loc in {info_rel}; preserving the existing mirror")
        loc = raw_loc.strip().strip("/")
        if any(part in (".", "..") for part in loc.split("/")):
            raise OSError(f"unsafe file_loc in {info_rel}; preserving the existing mirror")
        rel = f"{base}/{loc}" if base else loc
        nfiles = _as_size(row.get("Nfiles")) or 1
        if not rel.endswith(".parquet") and nfiles > 1:
            part_names = list_children(rel)
            parts = [name for name in part_names if name.endswith(".parquet")]
            if len(parts) != nfiles or any("/" in name or name in (".", "..") for name in parts):
                raise OSError(f"incomplete HATS partition {rel!r}; preserving the existing mirror")
            for part in parts:
                candidate = f"{rel}/{part}"
                if not exists(candidate):
                    raise OSError(
                        f"missing HATS partition file {candidate!r}; preserving the existing mirror"
                    )
                out.append({"rel": candidate, "size": size(candidate)})
            continue
        expected_count = _as_size(row.get("count"))
        found = _pixel_file(rel, properties["npix_suffix"])
        if found is not None and exists(found):
            found_size = size(found)
            entry_dict: dict[str, Any] = {
                "rel": found,
                "size": found_size if found_size >= 0 else _as_size(row.get("file_size")),
            }
            if expected_count is not None:
                entry_dict["count"] = expected_count
            out.append(entry_dict)
            continue
        # hats-import and LSDB write multi-file pixels as
        # `Npix=N/part0.snappy.parquet`, and the IRSA/S3 exports publish no
        # Nfiles column, so a pixel directory is a valid partition too.
        parts = [
            name
            for name in list_children(rel)
            if name.endswith(".parquet") and name not in (".", "..") and "/" not in name
        ]
        if not parts:
            raise OSError(f"missing HATS partition {rel!r}; preserving the existing mirror")
        for part in parts:
            candidate = f"{rel}/{part}"
            part_size = size(candidate)
            if part_size < 0:
                raise OSError(
                    f"missing HATS partition file {candidate!r}; preserving the existing mirror"
                )
            out.append({"rel": candidate, "size": part_size})
    metadata_files = (
        "dataset/_common_metadata",
        "dataset/_metadata",
        "_common_metadata",
        "_metadata",
    )
    for extra in metadata_files:
        if exists(extra) and all(entry["rel"] != extra for entry in out):
            out.append({"rel": extra, "size": size(extra)})
    if row_count == 0 and not any(
        entry["rel"].endswith(("_common_metadata", "_metadata")) for entry in out
    ):
        raise OSError(f"empty HATS catalogue {ident} has no readable schema metadata")
    return out


# --------------------------------------------------------------------------- #
# manifest helpers
# --------------------------------------------------------------------------- #
def _read_json(cache: Storage, rel: str) -> dict[str, Any]:
    try:
        if not cache.exists(rel):
            return {}
        if isinstance(cache, LocalStorage):
            return json.loads(Path(cache.root / rel).read_text())
        tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-mf-"))
        try:
            local = tmpdir / "manifest.json"
            cache.stage_in(rel, local)
            return json.loads(local.read_text())
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _write_json(cache: Storage, rel: str, obj: dict[str, Any]) -> None:
    tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-mf-"))
    local = tmpdir / "manifest.json"
    try:
        local.write_text(json.dumps(obj, indent=2, sort_keys=True))
        cache.stage_out(local, rel)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _copy_tree_up(cache: Storage, local_dir: Path, rel: str) -> None:
    """Copy a local directory tree into the cache root at ``rel``.

    Both backends stage the complete tree beside the live path before
    publication. VOSpace therefore needs a backend that supports moving
    containers; file-by-file publication is unsafe. The rename operations
    protect against transfer and promotion errors, while crash atomicity is
    limited to the guarantees of the storage backend.
    """
    files = [p for p in sorted(local_dir.rglob("*")) if p.is_file()]
    if isinstance(cache, LocalStorage):
        target = Path(cache.root) / rel
        tmp = Path(cache.root) / (rel.rstrip("/") + ".tmp")
        backup = Path(cache.root) / (rel.rstrip("/") + ".old")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        for p in files:
            dest = tmp / p.relative_to(local_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(backup, ignore_errors=True)
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(tmp, target)
        except BaseException:
            if backup.exists():
                os.replace(backup, target)  # restore the previous version
            raise
        shutil.rmtree(backup, ignore_errors=True)
    else:
        target_rel = rel.rstrip("/")
        tmp_rel = target_rel + ".tmp"
        backup_rel = target_rel + ".old"

        # Recover a crash between moving the target aside and promoting the
        # completed staging tree. If both paths exist, publication completed
        # and only backup cleanup was interrupted.
        if cache.exists(backup_rel):
            if cache.exists(target_rel):
                _remove_storage_tree(cache, backup_rel)
            else:
                cache.rename(backup_rel, target_rel)
        # A failed cleanup aborts safely with the live tree still advertised.
        if cache.exists(tmp_rel):
            _remove_storage_tree(cache, tmp_rel)

        cache.mkdir(tmp_rel)
        try:
            for path in files:
                dest_rel = f"{tmp_rel}/{path.relative_to(local_dir)}"
                cache.stage_out(path, dest_rel)
        except BaseException:
            try:
                _remove_storage_tree(cache, tmp_rel)
            except Exception:
                logger.warning("Could not remove incomplete staged mirror %s", tmp_rel)
            raise

        had_target = cache.exists(target_rel)
        if had_target:
            try:
                cache.rename(target_rel, backup_rel)
            except BaseException:
                try:
                    _remove_storage_tree(cache, tmp_rel)
                except Exception:
                    logger.warning("Could not remove incomplete staged mirror %s", tmp_rel)
                raise
        try:
            cache.rename(tmp_rel, target_rel)
        except BaseException as publish_error:
            try:
                # A backend may fail after creating the destination. It is
                # safe to remove it here because the prior tree is in backup.
                if had_target and cache.exists(target_rel):
                    _remove_storage_tree(cache, target_rel)
                if had_target:
                    cache.rename(backup_rel, target_rel)
            except Exception as rollback_error:
                raise OSError(
                    f"failed to publish mirror {target_rel!r}; rollback also failed "
                    f"({rollback_error}); previous mirror remains at {backup_rel!r}"
                ) from publish_error
            try:
                if cache.exists(tmp_rel):
                    _remove_storage_tree(cache, tmp_rel)
            except Exception:
                logger.warning("Could not remove incomplete staged mirror %s", tmp_rel)
            raise

        if had_target:
            try:
                _remove_storage_tree(cache, backup_rel)
            except Exception:
                # The new tree is complete and published; stale backup cleanup
                # is best-effort and is retried before the next publication.
                logger.warning("Could not remove old mirror backup %s", backup_rel)


def _remove_storage_tree(cache: Storage, rel: str) -> None:
    """Remove a file or container tree through the storage protocol.

    VOSpace listings may echo a leaf's own basename and do not mark
    containers. Treat that echo or an empty listing as a leaf; failed
    recursive removal remains noisy rather than silently discarding an
    advertised tree.
    """
    children = cache.list(rel)
    if not children or children == [rel.rsplit("/", 1)[-1]]:
        cache.rm(rel)
        return
    for child in children:
        _remove_storage_tree(cache, f"{rel}/{child}")
    cache.rm(rel)


# --------------------------------------------------------------------------- #
# HATS mirroring
# --------------------------------------------------------------------------- #
def _is_partition(rel: str) -> bool:
    """True for the data files of a HATS tree."""
    return "Norder=" in rel and Path(rel).name not in _HATS_METADATA_NAMES


def _unlisted_partitions(cache: Storage, prefix: str, listed: set[str]) -> list[str]:
    """Partition files of a local tree that are not in its remote listing.

    Readers take every partition file of a tree, so one that another release
    left behind (a killed sync, a directory that held another tree) would add
    its rows to the catalogue.
    """
    if not isinstance(cache, LocalStorage):
        return []
    root = cache.root / prefix
    files = [path for top in ("dataset", "Norder=*") for path in root.glob(f"{top}/**/*.parquet")]
    rels = (path.relative_to(root).as_posix() for path in files)
    return sorted(rel for rel in rels if _is_partition(rel) and rel not in listed)


def _assert_every_row(
    name: str, url: str, remote: list[dict[str, Any]], held: dict[str, dict[str, Any]]
) -> None:
    """Refuse listed partitions that hold fewer (or more) rows than the tree declares.

    A partition the listing leaves out is not a failed download, so the row
    count is the only sign of it.
    """
    declared = next((entry["nrows"] for entry in remote if "nrows" in entry), None)
    rows = [held[e["rel"]].get("rows") for e in remote if _is_partition(e["rel"])]
    if declared is None or None in rows or sum(rows) == declared:
        return
    found = sum(rows)
    raise InputError(
        f"The HATS catalogue '{name}' at {url} declares {declared:,} rows but its "
        f"{len(rows):,} listed partition files hold {found:,}: "
        + (f"{declared - found:,} rows are missing there. " if found < declared else "")
        + "The copy is not used; try again later, or report it to the archive."
    )


def _mirror_remote_hats(
    src: CatalogueSource,
    cache: Storage,
    *,
    bucket: TokenBucket,
    force: bool,
    workers: int,
    progress_cb: Callable[[str], None] | None,
    stats: SyncStats,
    min_free_gib: float,
    endpoint: CatalogueSource | None = None,
    target_prefix: str | None = None,
) -> None:
    """Mirror every remote HATS partition file into ``cache/<name>/<version>`` (or ``target_prefix``).

    ``endpoint`` (fallback copy) swaps the fetching URL while ``src`` keeps
    the cache identity (name + version dir), so a mirror served by a
    different copy still lands where ``locate_mirrored(src)`` looks.
    When ``target_prefix == ""`` (explicit ``output_dir`` sync), files land
    directly under ``cache.root``.
    Before any transfer, a local cache must hold the listed bytes still to
    fetch plus ``min_free_gib`` GiB (see :func:`_assert_fits`).
    """
    fetch = endpoint or src
    version = _version_dir(src)
    prefix = (
        f"{_safe_name(src.name)}/{version}" if target_prefix is None else target_prefix.strip("/")
    )
    raw_remote = _remote_hats_listing(fetch, bucket=bucket)
    # Deduplicate by rel so no two concurrent worker threads write the same .part file.
    seen_rels: set[str] = set()
    remote: list[dict[str, Any]] = []
    for entry in raw_remote:
        rel = entry["rel"]
        if rel not in seen_rels:
            seen_rels.add(rel)
            remote.append(entry)
    remote_rels = {entry["rel"] for entry in remote}
    failed_before = stats.failed
    manifest_rel = _join_rel(prefix, _MANIFEST_NAME)
    manifest = _read_json(cache, manifest_rel)
    if (
        target_prefix is not None
        and not force
        and not manifest.get("source")
        and (unlisted := _unlisted_partitions(cache, prefix, remote_rels))
    ):
        raise CrossMatchError(
            f"{cache.root} holds {len(unlisted)} partition file(s) that "
            f"{src.access_identifier} does not have (first: {unlisted[0]}), and no record of "
            "their sync; choose another output directory, or pass --force to replace them."
        )
    if target_prefix is not None and not force and manifest.get("files"):
        # The cache layout is namespaced by <name>/<version>; an explicit
        # output directory is not.  Files recorded for another catalogue (or
        # another release of it) must not be kept as this one's partitions.
        held = (manifest.get("source"), manifest.get("version"))
        if held != (src.access_identifier, version):
            raise CrossMatchError(
                f"{cache.root} holds a mirror of {held[0]} (version {held[1]}), not "
                f"{src.access_identifier} (version {version}); choose another output "
                "directory, or pass --force to replace it."
            )
    previous_fetched_at = manifest.get("fetched_at")
    # The tree generation (properties + partition_info digest) this sync fetches.
    # Checkpoints record it before the first file is published, so a resumed
    # sync knows which generation unrecorded files on disk were fetched under.
    listing_generation = next((e["generation"] for e in remote if e.get("generation")), None)
    in_progress_generation = manifest.get("generation")
    downloaded_before = stats.files_downloaded
    # Workers update the manifest and counters; checkpoints serialize it.
    lock = threading.Lock()
    last_checkpoint = time.monotonic()
    rewriting = False

    def checkpoint() -> None:
        """Persist per-file progress; the caller holds ``lock``.

        The tree is being rewritten in place, so a checkpoint never claims
        ``fetched_at``: an interrupted mirror stays visibly incomplete.
        """
        nonlocal last_checkpoint
        manifest["version"] = version
        manifest["source"] = src.access_identifier
        if listing_generation:
            manifest["generation"] = listing_generation
        manifest.pop("fetched_at", None)
        _write_json(cache, manifest_rel, manifest)
        last_checkpoint = time.monotonic()

    def do_fetch(entry: dict[str, Any]) -> None:
        nonlocal rewriting
        rel = entry["rel"]
        cache_rel = _join_rel(prefix, rel)
        tmpdir: Path | None = None
        if isinstance(cache, LocalStorage):
            cache._check_writable()
            target = cache._path(cache_rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            local_tmp = target.parent / f".{target.name}.part"
        else:
            tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-"))
            local_tmp = tmpdir / f"{Path(rel).name}.part"
        backup: Path | None = None
        had_old = False
        backup_ready = False
        upload_started = False
        try:
            content_length: int | None = None
            reader = _remote_reader(fetch.access_identifier or "", bucket)
            if reader is not None:
                # vos:/s3://hf:// trees have no HTTP directory endpoint;
                # transfer through the tree reader to a temp file, then publish.
                reader.stage_in(rel, local_tmp)
            else:
                _, content_length = _http_request(_remote_url(fetch, rel), bucket, dest=local_tmp)
            received = local_tmp.stat().st_size
            if content_length is not None and received != content_length:
                raise http.client.IncompleteRead(b"", max(0, content_length - received))
            expected_size = entry.get("size")
            if (
                content_length is None
                and isinstance(expected_size, int)
                and expected_size >= 0
                and received != expected_size
            ):
                raise OSError(
                    f"size mismatch for {rel}: received {received} bytes, expected {expected_size}"
                )
            num_rows: int | None = None
            if Path(rel).name in ("_common_metadata", "_metadata"):
                _verify_parquet_metadata_file(local_tmp)
            elif _is_partition(rel) or rel.lower().endswith(".parquet"):
                num_rows = _verify_parquet_file(local_tmp, expected_rows=entry.get("count"))
            # LocalStorage publishes each .part file with fsync + os.replace. VOSpace lacks
            # that guarantee, so keep one prior file beside the staged update
            # for rollback if its upload fails.
            had_old = not isinstance(cache, LocalStorage) and cache.exists(cache_rel)
            if had_old:
                assert tmpdir is not None
                backup = tmpdir / "previous"
                cache.stage_in(cache_rel, backup)
                backup_ready = True
            with lock:
                if not rewriting:
                    # The first publication invalidates the previous fetched_at.
                    checkpoint()
                    rewriting = True
            upload_started = True
            cache.stage_out(local_tmp, cache_rel)
            stored = cache.size(cache_rel)
            record: dict[str, Any] = {"size": stored}
            if num_rows is not None:
                record["rows"] = num_rows
            if entry.get("generation"):
                record["generation"] = entry["generation"]
            with lock:
                stats.files_downloaded += 1
                stats.bytes_downloaded += max(0, stored) if stored >= 0 else 0
                manifest.setdefault("files", {})[rel] = record
                if time.monotonic() - last_checkpoint >= _MANIFEST_CHECKPOINT_S:
                    checkpoint()
            if progress_cb:
                progress_cb(f"sync {src.name}: fetched {rel}")
        except Exception as exc:  # noqa: BLE001
            with lock:
                stats.failed += 1
            logger.warning("sync %s: failed to fetch %s: %s", src.name, rel, exc)
            if backup_ready and backup is not None:
                try:
                    cache.stage_out(backup, cache_rel)
                except Exception as rollback_exc:  # noqa: BLE001
                    logger.error(
                        "sync %s: could not restore previous %s: %s",
                        src.name,
                        cache_rel,
                        rollback_exc,
                    )
            elif upload_started and not had_old and not isinstance(cache, LocalStorage):
                # A failed VOS upload may have created a partial node.
                try:
                    cache.rm(cache_rel)
                except Exception as rollback_exc:  # noqa: BLE001
                    logger.error(
                        "sync %s: could not remove partial %s: %s",
                        src.name,
                        cache_rel,
                        rollback_exc,
                    )
        finally:
            local_tmp.unlink(missing_ok=True)
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)

    data_todo: list[dict[str, Any]] = []
    metadata_todo: list[dict[str, Any]] = []
    adopted_unmanifested = False
    files_existing = manifest.setdefault("files", {})
    for entry in remote:
        rel = entry["rel"]
        cache_rel = _join_rel(prefix, rel)
        old = files_existing.get(rel)
        old_size = old.get("size") if isinstance(old, dict) else None
        new_size = entry.get("size")
        generation = entry.get("generation")
        if new_size is None and generation is not None:
            # Size-less listing (partition_info.csv): unchanged while the tree
            # generation it was downloaded under is unchanged.
            unchanged = isinstance(old, dict) and old.get("generation") == generation
        else:
            unchanged = old_size == new_size
        on_disk_ok = False
        if not force and isinstance(old_size, int) and old_size >= 0 and unchanged:
            if isinstance(cache, LocalStorage):
                on_disk_ok = cache.exists(cache_rel) and cache.size(cache_rel) == old_size
            else:
                on_disk_ok = True
        if on_disk_ok:
            stats.files_skipped += 1
        elif (
            not force
            and old is None
            and isinstance(cache, LocalStorage)
            and rel.lower().endswith(".parquet")
            and Path(rel).name not in _HATS_METADATA_NAMES
            and cache.exists(cache_rel)
        ):
            # Resume adoption: a partition that landed atomically before an abrupt crash
            # (prior to the next manifest checkpoint) is verified and adopted without
            # re-fetching.  A listing with byte sizes vouches for the file by size.  A
            # size-less (generation-only) listing vouches only when the interrupted sync
            # was fetching this same generation; otherwise the file may be an older
            # release's, and recording it under the new generation would keep it forever.
            disk_size = cache.size(cache_rel)
            same_generation = generation is not None and in_progress_generation == generation
            if isinstance(new_size, int) and new_size >= 0:
                size_ok = disk_size == new_size
            else:
                size_ok = same_generation and disk_size > 0
            if size_ok:
                try:
                    num_rows = _verify_parquet_file(
                        cache._path(cache_rel), expected_rows=entry.get("count")
                    )
                except Exception:  # noqa: BLE001 - corrupted file will be re-downloaded
                    data_todo.append(entry)
                else:
                    rec: dict[str, Any] = {"size": disk_size, "rows": num_rows}
                    if same_generation:
                        rec["generation"] = generation
                    files_existing[rel] = rec
                    adopted_unmanifested = True
                    stats.files_skipped += 1
            else:
                data_todo.append(entry)
        elif Path(rel).name in _HATS_METADATA_NAMES:
            metadata_todo.append(entry)
        else:
            data_todo.append(entry)

    def fetch_phase(entries: list[dict[str, Any]]) -> None:
        if workers > 1 and entries:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(do_fetch, entries))
        else:
            for entry in entries:
                do_fetch(entry)

    _assert_fits(cache, src, data_todo + metadata_todo, files_existing, min_free_gib)
    if progress_cb:
        progress_cb(f"sync {src.name}: {len(data_todo) + len(metadata_todo)} file(s) to fetch")
    try:
        fetch_phase(data_todo)
        if stats.failed == failed_before:
            _assert_every_row(src.name, fetch.access_identifier or "", remote, files_existing)
            fetch_phase(metadata_todo)
    except BaseException:
        # Interrupted (Ctrl-C, worker shutdown): keep what already landed.
        with lock:
            if rewriting or adopted_unmanifested:
                checkpoint()
        raise

    files_manifest = manifest.setdefault("files", {})
    pruned = False
    if stats.failed == failed_before:
        unlisted = _unlisted_partitions(cache, prefix, remote_rels)
        for stale in sorted((set(files_manifest) - remote_rels) | set(unlisted)):
            try:
                cache.rm(_join_rel(prefix, stale))
            except Exception as exc:  # noqa: BLE001
                # Keep the manifest entry so the next sync retries the removal,
                # and still persist the files already pruned or downloaded.
                stats.failed += 1
                logger.warning("sync %s: failed to remove stale %s: %s", src.name, stale, exc)
                continue
            files_manifest.pop(stale, None)
            pruned = True
        manifest["version"] = version
        manifest["source"] = src.access_identifier
        if listing_generation:
            manifest["generation"] = listing_generation
        if stats.failed == failed_before:
            manifest["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        else:
            manifest.pop("fetched_at", None)
    elif stats.files_downloaded > downloaded_before or adopted_unmanifested:
        # Keep successful per-file updates discoverable after a partial sync;
        # metadata and stale-file pruning wait for a complete data phase.
        manifest["version"] = version
        manifest["source"] = src.access_identifier
        manifest.pop("fetched_at", None)
    if (
        stats.files_downloaded > downloaded_before
        or stats.failed == failed_before
        or pruned
        or adopted_unmanifested
    ):
        _write_json(cache, manifest_rel, manifest)
    elif rewriting and previous_fetched_at:
        # Every publication failed, so the previous complete tree still stands.
        manifest["fetched_at"] = previous_fetched_at
        _write_json(cache, manifest_rel, manifest)
    logger.info(
        "sync %s: %d bytes, %d files (%d skipped, %d failed)",
        src.name,
        stats.bytes_downloaded,
        stats.files_downloaded,
        stats.files_skipped,
        stats.failed,
    )


def _assert_fits(
    cache: Storage,
    src: CatalogueSource,
    todo: list[dict[str, Any]],
    previous: dict[str, Any],
    min_free_gib: float,
) -> None:
    """Refuse a sync whose remaining downloads would cross the free-space floor.

    The floor check in :func:`sync_catalogue` only sees the disk as it is; a
    700 GiB tree on a disk with 50 GiB free would otherwise fill it days in.
    Each listed file counts its growth over the copy it replaces.  Files the
    listing gives no size for (``partition_info.csv`` trees without
    ``file_size``) cannot be counted, so the estimate is a lower bound there.
    A ``vos:`` cache has no visible quota and is not checked.
    """
    if not isinstance(cache, LocalStorage):
        return
    need = 0
    for entry in todo:
        size = entry.get("size")
        if isinstance(size, int) and size > 0:
            old = (previous.get(entry["rel"]) or {}).get("size")
            need += size - old if isinstance(old, int) and 0 < old <= size else size
    if not need:
        return
    free = shutil.disk_usage(cache.root).free
    gib = 1024**3
    if free - need < min_free_gib * gib:
        raise CrossMatchError(
            f"sync {src.name}: {need / gib:.1f} GiB still to download but {cache.root} has "
            f"{free / gib:.1f} GiB free, which would leave less than the --min-free-gib "
            f"floor of {min_free_gib:g} GiB; free space or point --cache-root elsewhere."
        )


@contextlib.contextmanager
def _sync_lock(
    cache: Storage, src: CatalogueSource, *, target_prefix: str | None = None
) -> Iterator[None]:
    """Hold an exclusive per-tree lock for the whole sync of ``src``.

    Two concurrent syncs of one tree (a cron job and a manual run, or two
    sessions on a shared ``/arc`` cache) interleave partition writes and the
    last ``sync.json`` write wins, so a mirror can be marked complete over
    the other run's half-written files.  The lock is a ``flock`` on
    ``<name>/.<version>.lock`` (or beside an explicit ``output_dir``),
    released by the kernel if the process dies.  TAP tables of one name share
    the page store ``<name>/raw``, and so the lock ``<name>/.raw.lock``.
    VOSpace has no lock primitive, so ``vos:`` caches are not locked.
    """
    if not isinstance(cache, LocalStorage):
        yield
        return
    import fcntl  # noqa: PLC0415 - POSIX only, like the supported platforms

    if target_prefix == "":
        parent = cache.root.parent
        if parent != cache.root and os.access(parent, os.W_OK):
            path = parent / f".{cache.root.name}.xmatcher-sync.lock"
        else:
            path = cache.root / ".xmatcher-sync.lock"
    else:
        tree = "raw" if src.access_method == "tap" else _version_dir(src)
        path = cache.root / _safe_name(src.name) / f".{tree}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CrossMatchError(
                f"Another 'xmatcher sync' of '{src.name}' is running against {cache.root} "
                f"(lock {path}); wait for it to finish."
            ) from None
        yield


@contextlib.contextmanager
def _conversion_lock(cache: Storage, name: str) -> Iterator[None]:
    """Hold the lock of the conversions of local file ``name``, waiting for another run's.

    The converted tree is staged under one fixed name (:func:`_copy_tree_up`),
    so two runs at once would publish each other's half-written files.
    """
    if not isinstance(cache, LocalStorage):
        yield
        return
    import fcntl  # noqa: PLC0415 - POSIX only, like the supported platforms

    path = cache.root / name / ".local.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _remote_reader(
    ident: str, bucket: TokenBucket | None = None
) -> Storage | S3Remote | HFRemote | None:
    """Tree reader for a non-HTTP HATS root (``vos:``, ``s3://``, ``hf://``)."""
    if ident.startswith("vos:"):
        return open_storage(ident)
    if is_s3_uri(ident):
        return S3Remote(ident, limiter=bucket)
    if is_hf_uri(ident):
        return HFRemote(ident, limiter=bucket)
    return None


def _remote_via_storage(src: CatalogueSource) -> bool:
    """True when the remote HATS source is fetched through a tree reader."""
    return _remote_reader(src.access_identifier or "") is not None


def _remote_url(src: CatalogueSource, rel: str) -> str:
    ident = (src.access_identifier or "").rstrip("/")
    if _remote_via_storage(src):
        raise CrossMatchError("vos:, s3:// and hf:// HATS trees are not fetched over HTTP")
    return f"{ident}/{rel}"


# --------------------------------------------------------------------------- #
# TAP mirroring
# --------------------------------------------------------------------------- #
def _tap_service(src: CatalogueSource, auth_session: Any):
    from .tap import get_tap_service

    return get_tap_service(src.tap_url, auth_session=auth_session)


def _tap_run(src: CatalogueSource, service, query: str, maxrec: int | None = None) -> pl.DataFrame:
    """The rows of ``query``, or the first of them when the service caps its results."""
    from .io_utils import astropy_table_to_polars
    from .tap import execute_tap_query

    return astropy_table_to_polars(
        execute_tap_query(service, query, maxrec=maxrec, allow_truncated=True)
    )


def _tap_key(src: CatalogueSource) -> str:
    """The column a TAP table is paged by."""
    return src.id_column or src.ra_column or "ra"


def _tap_select(src: CatalogueSource) -> str:
    """The columns a mirror of ``src`` holds: the default ones and all that ``src`` names.

    An engine that reads the mirror needs its error, motion and epoch columns,
    which an entry need not list in ``default_columns``.
    """
    from .ray_anchor import required_columns  # noqa: PLC0415 - avoid an import cycle

    if src.default_columns is None:
        return _select_columns(src, None)
    return _select_columns(src, [*src.default_columns, *required_columns(src)])


def _tap_content(src: CatalogueSource) -> dict[str, Any]:
    """What the stored pages of ``src`` hold, as their manifest records it."""
    return {
        "layout": _TAP_PAGES_LAYOUT,
        "version": _version_dir(src),
        "source": src.access_identifier,
        "columns": _tap_select(src),
        "ordering": _tap_key(src),
    }


def _tap_tree(src: CatalogueSource) -> list[Any]:
    """How the HATS tree is made from the pages, as their manifest records it."""
    return [_HATS_LAYOUT, src.ra_column, src.dec_column, src.epoch, src.id_column]


def _tap_range(src: CatalogueSource, after: Any, upto: Any) -> str:
    """``FROM`` and ``WHERE`` clauses of the rows with ``after < key <= upto``."""
    key = f"t.{_quote_id(_tap_key(src))}"
    bounds = [
        f"{key} {op} {_tap_literal(value)}"
        for op, value in ((">", after), ("<=", upto))
        if value is not None
    ]
    where = f" WHERE {' AND '.join(bounds)}" if bounds else ""
    return f"FROM {_table_ref(src.access_identifier or '')} AS t{where}"


def _tap_page_query(
    src: CatalogueSource, *, limit: int, after: Any = None, upto: Any = None
) -> str:
    """The first ``limit`` rows of a key range, in key order.

    ADQL 2.0: ``TOP`` rather than ``LIMIT``, and ``ORDER BY`` takes a column
    name without its table.
    """
    return (
        f"SELECT TOP {limit} {_tap_select(src)} "
        f"{_tap_range(src, after, upto)} ORDER BY {_quote_id(_tap_key(src))}"
    )


def _tap_count_query(src: CatalogueSource, *, after: Any = None, upto: Any = None) -> str:
    return f"SELECT COUNT(*) AS n {_tap_range(src, after, upto)}"


def _tap_literal(value: Any) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _file_sha256(cache: Storage, rel: str) -> str:
    """SHA-256 of the parquet bytes stored at ``rel`` (manifest signature), streamed."""

    def digest(path: Path) -> str:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    if isinstance(cache, LocalStorage):
        return digest(Path(cache.root / rel))
    tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-hash-"))
    try:
        local = tmpdir / "page.parquet"
        cache.stage_in(rel, local)
        return digest(local)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _mirror_tap(
    src: CatalogueSource,
    cache: Storage,
    *,
    bucket: TokenBucket,
    force: bool,
    page_size: int,
    hats_split_rows: int,
    max_rows: int,
    auth_session: Any,
    progress_cb: Callable[[str], None] | None,
    stats: SyncStats,
    endpoint: CatalogueSource | None = None,
) -> None:
    """Incrementally mirror a TAP table into ``cache/<name>/tap-<version>``.

    ``endpoint`` (fallback copy) swaps the service/table identity for the
    queries while ``src`` keeps the cache identity (name + version dir), so
    a mirror served by a different archive still lands where
    ``locate_mirrored(src)`` looks.

    The stored pages (Parquet files under ``<cache>/<name>/raw/pages/``) split
    the key range at their last keys; the rows after the last one are a range
    too, which is the whole table on a first sync.  A page is kept when its
    file is intact and its range still counts as many rows, and its range is
    fetched again otherwise.  The HATS catalogue under
    ``<cache>/<name>/<version>/`` is rebuilt when a page changed.  An
    interrupted first sync continues from the pages it stored.
    """
    fetch = endpoint or src
    name = _safe_name(src.name)
    prefix = f"{name}/{_version_dir(src)}"
    raw = f"{name}/raw"
    manifest_rel = f"{raw}/{_MANIFEST_NAME}"
    key = _tap_key(src)
    service = _tap_service(fetch, auth_session)
    # Pages of another table, column selection or key are not reused.
    content = _tap_content(src)
    stored = _read_json(cache, manifest_rel)
    if any(stored.get(field) != value for field, value in content.items()):
        stored = {}
    # A limit raised once holds for later syncs of the same table.
    max_rows = max(max_rows, int(stored.get("max_rows") or 0))
    first_sync = not stored.get("fetched_at")
    manifest: dict[str, Any] = {**content, "max_rows": max_rows, "page_size": page_size}

    def report(message: str) -> None:
        if progress_cb:
            progress_cb(f"sync {src.name}: {message}")

    def run(query: str, maxrec: int) -> pl.DataFrame:
        bucket.acquire()
        return _tap_run(fetch, service, query, maxrec=maxrec)

    def count(after: Any = None, upto: Any = None) -> int:
        return int(run(_tap_count_query(fetch, after=after, upto=upto), 1).item(0, 0))

    def store(df: pl.DataFrame) -> dict[str, Any]:
        rel = f"{raw}/pages/page_{secrets.token_hex(8)}.parquet"
        cache.write_parquet(df, rel)
        stats.pages += 1
        stats.files_downloaded += 1
        stats.bytes_downloaded += cache.size(rel)
        return {
            "rows": df.height,
            "sha256": _file_sha256(cache, rel),
            "file": Path(rel).name,
            "last_key": df[key][-1],
        }

    def intact(page: dict[str, Any]) -> bool:
        """The page's file is there; on a local cache, with the bytes it was stored with."""
        rel = f"{raw}/pages/{page['file']}"
        return cache.exists(rel) and (
            not isinstance(cache, LocalStorage) or _file_sha256(cache, rel) == page["sha256"]
        )

    def rows_in(pages: list[dict[str, Any]]) -> int:
        return sum(int(page["rows"]) for page in pages)

    def fetch_range(after: Any, upto: Any, rows: int) -> None:
        """Append to ``pages`` the ``rows`` rows with ``after < key <= upto``."""
        while rows > 0:
            df = run(_tap_page_query(fetch, limit=page_size, after=after, upto=upto), page_size)
            if df.is_empty():
                return
            keys = df[key]
            repeated = after is not None and (keys == after).any()
            if repeated or keys.null_count() or keys.is_duplicated().any():
                raise CrossMatchError(
                    f"'{key}' is not a unique, non-null ordering key of TAP table '{src.name}'; "
                    "set id_column to a column that is, so the table can be read in pages."
                )
            pages.append(store(df))
            if first_sync:
                _write_json(cache, manifest_rel, {**manifest, "pages": pages})
            rows -= df.height
            after = keys[-1]
            report(f"{rows_in(pages):,} of {total:,} rows")

    report("counting rows")
    total = count()
    if total == 0:
        raise CrossMatchError(f"TAP table '{src.name}' has no rows; nothing was mirrored.")
    if total > max_rows:
        raise CrossMatchError(
            f"TAP table '{src.name}' has {total:,} rows, above the limit of {max_rows:,} for a "
            "TAP mirror: raise it with --max-rows, or sync the survey's HATS copy "
            "('xmatcher list --hats' names them)."
        )

    pages: list[dict[str, Any]] = []
    previous = [] if force else stored.get("pages") or []
    counted = 0
    after = None
    for page in previous:
        rows = count(after, page["last_key"])
        if rows == page["rows"] and intact(page):
            pages.append(page)
        else:
            fetch_range(after, page["last_key"], rows)
        counted += rows
        after = page["last_key"]
    fetch_range(after, None, total - counted)
    changed = pages != previous

    # The rows received must be the rows there are (again, if the table grew).
    if rows_in(pages) != total and rows_in(pages) != (total := count()):
        raise CrossMatchError(
            f"TAP table '{src.name}' has {total:,} rows but reading it in the order of '{key}' "
            f"returned {rows_in(pages):,}: either '{key}' is not a unique, non-null ordering key "
            "(set id_column to one), or the table changed meanwhile (sync again)."
        )

    tree = _tap_tree(src)
    if changed or force or stored.get("tree") != tree or not _has_hats_properties(cache, prefix):
        _rebuild_tap_hats(
            cache,
            src,
            [f"{raw}/pages/{page['file']}" for page in pages],
            prefix,
            hats_split_rows=hats_split_rows,
        )
        stats.converted = True
    else:
        report("table unchanged, nothing to fetch")
    manifest |= {
        "pages": pages,
        "tree": tree,
        "total_rows": total,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(cache, manifest_rel, manifest)
    live_pages = {page["file"] for page in pages}
    for old_page in cache.list(f"{raw}/pages"):
        if old_page.endswith(".parquet") and old_page not in live_pages:
            cache.rm(f"{raw}/pages/{old_page}")
    logger.info(
        "sync %s: %d rows, %d bytes, %d pages fetched",
        src.name,
        total,
        stats.bytes_downloaded,
        stats.pages,
    )


def _write_hats_native(
    frame: pl.DataFrame,
    out_dir: Path,
    *,
    ra_column: str,
    dec_column: str,
    threshold: int = 100_000,
    max_order: int = 10,
    name: str | None = None,
    epoch: float | None = None,
    survey_id: Sequence[str] = (),
) -> None:
    """Convert ``frame`` into a valid HATS catalogue at ``out_dir``.

    ``name`` is the catalogue name (default: the directory name), ``epoch``
    the Julian year of its positions (``None``: no single epoch, none is
    recorded) and ``survey_id`` its identifier columns.

    Adaptive NESTED tiling: any cell holding more than ``threshold`` rows is
    split until ``max_order``.  The pixel files are written as
    ``dataset/Norder=…/Dir=…/Npix=….parquet``; the metadata comes from
    :func:`xmatcher.hats_properties.write_hats_metadata` (root
    ``hats.properties`` and ``partition_info.csv``, ``dataset/_metadata`` with
    every footer).

    Every row's order-29 index is computed once (:func:`xmatcher.healpix.healpix29`,
    the cdshealpix rule HATS uses); its cell at each order is a shift of it.
    Right ascensions are written in [0, 360).
    """
    from .healpix import HEALPIX29, ORDER29, healpix29, wrapped_ra  # noqa: PLC0415

    out_dir = Path(out_dir)
    dataset = out_dir / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    index_column = "_mask"
    while index_column in frame.columns:
        index_column += "_"
    cell_column = f"{index_column}_cell"
    while cell_column in frame.columns:
        cell_column += "_"
    if not frame.is_empty():
        # Invalid coordinates raise here, before any partition is written.
        frame = frame.with_columns(
            pl.Series(
                index_column,
                healpix29(
                    frame[ra_column].cast(pl.Float64).to_numpy(),
                    frame[dec_column].cast(pl.Float64).to_numpy(),
                    label=f"catalogue to mirror ({ra_column}/{dec_column})",
                ),
            ),
            pl.Series(ra_column, wrapped_ra(frame[ra_column].to_numpy())),
        )
        if HEALPIX29 in frame.columns:
            # The index of an input catalogue's positions, null in the rows it
            # is missing from: this tree's index is that of its own positions.
            frame = frame.with_columns(pl.col(index_column).alias(HEALPIX29)).sort(
                HEALPIX29, maintain_order=True
            )

    def split(sub: pl.DataFrame, order: int) -> list[tuple[int, int, pl.DataFrame]]:
        cells = sub[index_column].to_numpy() >> (2 * (ORDER29 - order))
        parts = sub.with_columns(pl.Series(cell_column, cells)).partition_by(
            cell_column, as_dict=True
        )
        return [(order, int(k[0]), psub.drop(cell_column)) for k, psub in parts.items()]

    segments: list[tuple[int, int, pl.DataFrame]] = []
    if not frame.is_empty():
        # Start from the twelve order-0 base cells: a small frame must still
        # land in the cell that contains each row, never all in pixel 0.
        stack: list[tuple[int, int, pl.DataFrame]] = split(frame, 0)
        while stack:
            order, pix, sub = stack.pop()
            if sub.height <= threshold or order >= max_order:
                if sub.height:
                    segments.append((order, pix, sub))
                continue
            stack.extend(split(sub, order + 1))

    info: list[tuple[int, int, int]] = []
    for order, pix, sub in segments:
        dest = dataset / partition_rel(order, pix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        sub.drop(index_column).write_parquet(dest)
        info.append((order, pix, sub.height))

    props = hats_properties(
        name=name or out_dir.name,
        ra_column=ra_column,
        dec_column=dec_column,
        epoch=epoch,
        healpix_column=HEALPIX29 if HEALPIX29 in frame.columns else None,
        survey_id=survey_id,
    )
    # One writer for every tree xmatcher produces, so `.hats` output and TAP
    # mirrors pass `hats` strict validation like ray-anchor/project-hats trees;
    # a tree without partitions keeps the frame's schema.
    schema = frame.drop(index_column, strict=False).head(0).to_arrow().schema
    write_hats_metadata(out_dir, info, props, schema=schema)


def _mirror_identity(src: CatalogueSource) -> dict[str, Any]:
    """The catalogue name, coordinate epoch and id column a mirrored tree records."""
    return {
        "name": src.name,
        "epoch": src.epoch,
        "survey_id": [src.id_column] if src.id_column else [],
    }


def _rebuild_tap_hats(
    cache: Storage,
    src: CatalogueSource,
    page_rels: list[str],
    prefix: str,
    *,
    hats_split_rows: int,
) -> None:
    """Convert the page store into the ``cache/<name>/<version>`` HATS catalogue."""
    frames = []
    for page_rel in page_rels:
        try:
            frames.append(cache.read_parquet(page_rel))
        except Exception as exc:
            raise CrossMatchError(
                f"The stored page {page_rel} of '{src.name}' cannot be read ({exc}); fetch the "
                f"table again with 'xmatcher sync --force {src.name}'."
            ) from exc
    frame = pl.concat(frames, how="diagonal_relaxed")
    tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-hats-"))
    try:
        _write_hats_native(
            frame,
            tmpdir / "cat",
            ra_column=src.ra_column or "ra",
            dec_column=src.dec_column or "dec",
            threshold=hats_split_rows,
            **_mirror_identity(src),
        )
        _copy_tree_up(cache, tmpdir / "cat", prefix)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# endpoint failover + replica roots
# --------------------------------------------------------------------------- #
_ENDPOINT_ERRORS = (*_HTTP_ERRORS, TapError)


def _gate_fallback(primary: CatalogueSource, fb: CatalogueSource, label: str) -> None:
    """Refuse a named fallback whose schema differs from the primary's.

    The gate only fires when BOTH sides declare ``default_columns``; raw-URL
    fallbacks have no column metadata and pass through.  A same-schema copy
    is the contract for failover: mixing column layouts mid-sync would
    produce a manifest whose pages do not match the mirror.
    """
    if (
        primary.default_columns
        and fb.default_columns
        and (list(primary.default_columns) != list(fb.default_columns))
    ):
        raise CrossMatchError(
            f"fallback '{label}' for '{primary.name}' has different columns "
            f"than the primary ({fb.default_columns} vs {primary.default_columns}); "
            "configure a same-schema copy as the fallback"
        )


def _fallback_candidates(src: CatalogueSource) -> list[CatalogueSource]:
    """``[src, *endpoint-replaced fallback copies]`` for the failover walk.

    Every candidate keeps the primary's identity (name, columns, cache
    version dir); only the endpoint fields swap, so the mirror always lands
    where ``locate_mirrored(src)`` looks no matter which copy served it.
    """
    out = [src]
    for i, fb in enumerate(src.fallbacks):
        label = f"{src.name}.fallback[{i}]"
        if isinstance(fb, CatalogueSource):
            _gate_fallback(src, fb, fb.name or label)
            out.append(replace(src, tap_url=fb.tap_url, access_identifier=fb.access_identifier))
        else:
            out.append(replace(src, access_identifier=str(fb)))
    return out


def _sync_with_failover(
    src: CatalogueSource,
    cache: Storage,
    *,
    bucket: TokenBucket,
    force: bool,
    workers: int,
    page_size: int,
    hats_split_rows: int,
    max_rows: int,
    auth_session: Any,
    progress_cb: Callable[[str], None] | None,
    stats: SyncStats,
    min_free_gib: float,
    target_prefix: str | None = None,
) -> None:
    """Mirror ``src``, retrying endpoint-class failures across its fallbacks.

    Endpoint-class failures only (connection refused/dropped, TAP job
    failure): ``CrossMatchError``-family failures (ceiling, row-count
    mismatch, column gate) always propagate — a mirror that *ran* against a
    different schema is worse than no mirror.  For remote HATS, per-file
    fetch errors are swallowed into ``stats.failed`` (the catalogue is
    mirrored incrementally, so a dead endpoint is only visible as failed
    transfers), so a candidate that failed any file — or moved zero files
    at all (listing or every fetch failed) — is retried against the next
    fallback.  Once a fallback completes the mirror, the files its
    predecessors failed to serve no longer count in ``stats.failed``.
    """
    candidates = _fallback_candidates(src)
    failed_before = stats.failed
    for i, cand in enumerate(candidates):
        if i:
            logger.warning(
                "sync %s: primary endpoint failed; trying fallback %s",
                src.name,
                cand.access_identifier or cand.tap_url or "?",
            )
        try:
            if src.access_method == "hats":
                # stats accumulate across candidates; judge this candidate
                # by the delta it produced.
                dl0, sk0 = stats.files_downloaded, stats.files_skipped
                stats.failed = failed_before
                mirror_kwargs: dict[str, Any] = {
                    "bucket": bucket,
                    "force": force,
                    "workers": workers,
                    "progress_cb": progress_cb,
                    "stats": stats,
                    "min_free_gib": min_free_gib,
                    "endpoint": cand,
                }
                if target_prefix is not None:
                    mirror_kwargs["target_prefix"] = target_prefix
                _mirror_remote_hats(src, cache, **mirror_kwargs)
                d_fail = stats.failed - failed_before
                if d_fail > 0:
                    raise urllib.error.URLError(
                        f"{d_fail} file(s) failed to download from {cand.access_identifier}"
                    )
                if stats.files_downloaded - dl0 == 0 and stats.files_skipped - sk0 == 0:
                    raise urllib.error.URLError(
                        f"no files transferred from {cand.access_identifier}"
                    )
            else:
                _mirror_tap(
                    src,
                    cache,
                    bucket=bucket,
                    force=force,
                    page_size=page_size,
                    hats_split_rows=hats_split_rows,
                    max_rows=max_rows,
                    # The credentials are the primary archive's.
                    auth_session=auth_session if cand.tap_url == src.tap_url else None,
                    progress_cb=progress_cb,
                    stats=stats,
                    endpoint=cand,
                )
            return
        except _ENDPOINT_ERRORS:
            if i == len(candidates) - 1:
                raise
            continue


def _replicate_tree(src_storage: Storage, dst_storage: Storage, rel: str) -> None:
    """Replace the mirrored tree at ``rel`` after staging a complete source copy."""
    rels: list[str] = []
    _walk_all_files(src_storage, rel, rels)
    if not rels:
        raise OSError(f"source tree {rel!r} has no files; preserving replica")
    tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-repl-"))
    try:
        for r in rels:
            prefix = rel.rstrip("/")
            relative = r[len(prefix) :].lstrip("/") if prefix else r
            local = Path(relative)
            if local.is_absolute() or ".." in local.parts:
                raise ValueError(f"replica source contains an unsafe path: {r!r}")
            local = tmpdir / local
            local.parent.mkdir(parents=True, exist_ok=True)
            src_storage.stage_in(r, local)
        if rel:
            _copy_tree_up(dst_storage, tmpdir, rel)
        else:
            # Empty rel means the caller intentionally targets a storage root;
            # replacing that root could remove unrelated data.
            for local in sorted(path for path in tmpdir.rglob("*") if path.is_file()):
                dst_storage.stage_out(local, local.relative_to(tmpdir).as_posix())
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _walk_all_files(storage: Storage, rel: str, acc: list[str], depth: int = 0) -> None:
    """Collect every FILE under ``rel`` (no filename filter).

    Union outputs also carry ``resume.state`` and ``run.jsonl``; staging
    preserves these alongside catalogue data so a copied union can resume.
    """
    if depth > 12:
        raise OSError(f"storage tree is nested too deeply under {rel!r}")
    try:
        children = storage.list(rel)
    except ValueError as exc:  # traversal-shaped rel from a hostile listing
        raise OSError(f"invalid storage listing path {rel!r}") from exc
    if not children:
        return
    if depth and children == [rel.rsplit("/", 1)[-1]]:
        return  # vls on a leaf file echoes the file's own basename
    for name in children:
        child = f"{rel}/{name}".strip("/")
        if name.endswith("/"):
            _walk_all_files(storage, child, acc, depth + 1)
            continue
        if isinstance(storage, LocalStorage):
            path = Path(storage.root) / child
            if path.is_dir():
                _walk_all_files(storage, child, acc, depth + 1)
            elif path.is_file():
                acc.append(child)
            else:
                raise OSError(f"listed storage node disappeared: {child!r}")
            continue
        node_children = storage.list(child)
        if node_children == [name]:  # VOS vls may echo the listed leaf's basename.
            acc.append(child)
        elif node_children:
            _walk_all_files(storage, child, acc, depth + 1)
        elif storage.exists(child):
            if storage.size(child) >= 0:
                acc.append(child)
            else:
                raise OSError(f"could not classify storage node {child!r}; preserving replica")
        else:
            raise OSError(f"listed storage node is unavailable: {child!r}")


def _copy_tree_files(src_storage: Storage, dst_storage: Storage, rel: str) -> None:
    """Copy every file under ``rel`` onto ``dst_storage`` (unfiltered walk;
    see :func:`_walk_all_files`)."""
    rels: list[str] = []
    _walk_all_files(src_storage, rel, rels)
    tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-tree-"))
    try:
        for r in rels:
            local = tmpdir / Path(r).name
            src_storage.stage_in(r, local)
            dst_storage.stage_out(local, r)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _replicate_to_roots(
    cache: Storage,
    src: CatalogueSource,
    replica_roots: list[str],
    *,
    prefix: str | None = None,
) -> None:
    """Best-effort copy of a synced mirror tree onto each replica root.

    Replicas give the union reader a surviving copy when the primary root's
    file is gone (node loss, evicted /scratch).  Only complete mirrors are
    replicated (``stats.failed == 0`` is the caller's gate) and failures here
    never fail the run.
    """
    if not replica_roots:
        return
    rel_prefix = (
        f"{_safe_name(src.name)}/{_version_dir(src)}" if prefix is None else prefix.strip("/")
    )
    if not _has_hats_properties(cache, rel_prefix) and not cache.exists(
        _join_rel(rel_prefix, "dataset/partition_info.parquet")
    ):
        return  # nothing durable was mirrored (fresh gate / no-op)
    from .storage import read_only_root_for

    for root in replica_roots:
        if read_only_root_for(root) is not None:
            logger.error("replica root %s is inside a read-only root; not replicated", root)
            continue
        try:
            _replicate_tree(cache, open_storage(root), rel_prefix)
            logger.info("replicated '%s' mirror to replica root %s", src.name, root)
        except Exception as exc:  # noqa: BLE001 - best-effort by contract
            logger.warning("replica root %s copy failed for '%s': %s", root, src.name, exc)


def _refuse_community_self_mirror(src: CatalogueSource) -> None:
    """Refuse to copy a community tree into the cache where it is mounted.

    An entry whose ``access_identifier`` is a ``vos:`` URI is only mirrored
    when no configured POSIX community root is available locally. Copying the
    same tree into the cache would hide a failed ``local_paths`` verification.
    """
    from .storage import community_roots

    ident = str(src.access_identifier or "")
    if src.access_method != "hats" or not ident.startswith("vos:"):
        return
    mounted = [
        root
        for root in community_roots()
        if not root.startswith("vos:")
        and os.path.isdir(os.path.expandvars(os.path.expanduser(root)))
    ]
    if not mounted:
        return
    raise CrossMatchError(
        f"'{src.name}' names the community tree {ident}, and a community root "
        f"is mounted ({mounted[0]}), but none of its local_paths passed "
        "verification (see the warnings above); refusing to copy the community "
        "tree into the cache. Update the entry's local_paths / hats_nrows / "
        "obs_collection."
    )


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def _check_sync_options(
    *,
    rate_limit_rps: float,
    workers: int,
    page_size: int,
    hats_split_rows: int,
    max_rows: int,
    fresh_after: float | None,
    min_free_gib: float | None,
) -> None:
    """Reject out-of-range :func:`sync_catalogue` options before any I/O."""
    for name, value in (
        ("workers", workers),
        ("page_size", page_size),
        ("hats_split_rows", hats_split_rows),
        ("max_rows", max_rows),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    for name, number in (
        ("rate_limit_rps", rate_limit_rps),
        ("fresh_after", fresh_after),
        ("min_free_gib", min_free_gib),
    ):
        if number is None and name != "rate_limit_rps":
            continue
        if (
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            or number < 0
        ):
            raise ValueError(f"{name} must be a finite number >= 0, got {number!r}")


def sync_catalogue(
    src: CatalogueSource,
    *,
    cache_root: str | None = None,
    output_dir: str | Path | None = None,
    replica_roots: list[str] | None = None,
    rate_limit_rps: float = 1.0,
    workers: int = 8,
    force: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    auth_session: Any = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    hats_split_rows: int = 100_000,
    max_rows: int = DEFAULT_MAX_ROWS,
    fresh_after: float | None = None,
    min_free_gib: float | None = None,
    read_roots: list[str] | None = None,
) -> SyncStats:
    """Mirror ``src`` into the cache (or directly into ``output_dir``), incrementally.

    Returns :class:`SyncStats`.  When ``output_dir`` is provided for a remote
    HATS source, files are mirrored directly into ``output_dir`` (no extra
    ``<name>/<version>`` nesting) with atomic ``.part`` downloads, Content-Length
    + Parquet footer/row-count verification, and clean resume on restart.

    A catalogue served in place by a verified read-only copy (a community
    tree under ``read_roots`` whose sync record matches, or one of the
    entry's ``local_paths``; see :mod:`xmatcher.community`) is not mirrored
    when using ``cache_root``: the call returns empty stats.  The cache root
    and every replica root must be writable; one inside a read-only root raises
    :class:`~xmatcher.exceptions.ReadOnlyRootError` before anything is written.

    A TAP table is counted first and refused, before any row is fetched, when
    it has more than ``max_rows`` rows; a larger limit is remembered for later
    syncs of the same table.  Its columns are read in pages ordered by the id
    column (else RA), which must be unique and non-null.  ``auth_session``
    holds the credentials of the source's archive; fallbacks at other services
    are read without them.

    ``workers``, ``page_size``, ``hats_split_rows`` and ``max_rows`` must be
    positive integers; ``rate_limit_rps``, ``fresh_after`` and ``min_free_gib`` finite
    and non-negative (:class:`ValueError` otherwise).

    ``replica_roots``: after a complete sync, best-effort copies of the
    mirrored HATS tree are written onto each replica root (the union's
    ``--no-sync`` reader probes every root in order and uses the first
    surviving copy).  ``fresh_after`` (days): when the stored mirror
    completed a full sync of this catalogue, with these columns, less than
    this many days ago (and the HATS catalogue exists), skip the change-probe
    network round-trips entirely and trust the copy — the day-scale re-union
    pattern ("synced Monday, union Tuesday…") never re-pays the probe hours.
    Replica roots apply to the cache only; combining them with ``output_dir``
    is a :class:`ValueError`.
    ``min_free_gib`` floors the free space on the cache root or output
    directory before any fetch begins (default 10 GiB; env
    ``XMATCHER_MIN_FREE_GIB`` or config ``cache.min_free_gib`` override), and
    a remote HATS sync also refuses to start when the listed bytes still to
    download would cross it.  A local cache is locked per tree for the whole
    sync: a second concurrent sync of the same tree fails fast.
    """
    from .community import resolve_in_place
    from .storage import assert_headroom, assert_writable, default_cache_root

    _check_sync_options(
        rate_limit_rps=rate_limit_rps,
        workers=workers,
        page_size=page_size,
        hats_split_rows=hats_split_rows,
        max_rows=max_rows,
        fresh_after=fresh_after,
        min_free_gib=min_free_gib,
    )
    target_prefix: str | None = None
    if output_dir is not None:
        if src.access_method != "hats" or not _is_remote_hats(src):
            raise CrossMatchError(
                f"output_dir is supported for remote HATS catalogues; '{src.name}' uses "
                f"access_method={src.access_method!r}."
            )
        if replica_roots:
            raise ValueError("replica_roots replicate cache trees; they cannot follow output_dir")
        root = str(Path(output_dir).expanduser())
        label = "output directory"
        target_prefix = ""
    else:
        root = cache_root or default_cache_root()
        label = "cache root"
    assert_writable(root, label)
    for replica in replica_roots or []:
        assert_writable(replica, "replica cache root")
    stats = SyncStats()
    if output_dir is None:
        if resolve_in_place(src, read_roots=read_roots, cache_root=root) is not None:
            return stats  # a verified read-only copy serves it in place
        _refuse_community_self_mirror(src)
    cache = open_storage(root)
    if src.access_method == "hats" and not _is_remote_hats(src):
        return stats  # already a local HATS catalogue
    if src.access_method not in ("hats", "tap"):
        raise CrossMatchError(
            f"Cannot sync access method '{src.access_method}'; only TAP and HATS are mirrorable."
        )

    min_free = _min_free_gb(min_free_gib)
    assert_headroom(root, min_free, f"{label} '{root}'")
    with _sync_lock(cache, src, target_prefix=target_prefix):
        if fresh_after is not None and not force:
            name = _safe_name(src.name)
            prefix = f"{name}/{_version_dir(src)}" if target_prefix is None else target_prefix
            manifest_rel = (
                _join_rel(prefix, _MANIFEST_NAME)
                if src.access_method == "hats"
                else f"{name}/raw/{_MANIFEST_NAME}"
            )
            manifest = _read_json(cache, manifest_rel)
            # An output directory or a page store can hold another catalogue, and
            # a table can be read with other columns than its mirror was.
            wanted: dict[str, Any] = {}
            if src.access_method == "tap":
                wanted = {**_tap_content(src), "tree": _tap_tree(src)}
            elif target_prefix is not None:
                wanted = {"source": src.access_identifier, "version": _version_dir(src)}
            same = all(manifest.get(field) == value for field, value in wanted.items())
            fetched = manifest.get("fetched_at")
            if same and fetched and _has_hats_properties(cache, prefix):
                try:
                    fetched_ts = float(
                        calendar.timegm(time.strptime(fetched, "%Y-%m-%dT%H:%M:%SZ"))
                    )
                except (ValueError, OverflowError):
                    fetched_ts = 0.0
                age_days = (time.time() - fetched_ts) / 86400.0
                if 0.0 <= age_days < fresh_after:
                    logger.info(
                        "sync %s: mirror fetched %s (%.1f days ago, < fresh-after %.1f); "
                        "skipping the change probe",
                        src.name,
                        fetched,
                        age_days,
                        fresh_after,
                    )
                    return stats
        bucket = TokenBucket(rate_limit_rps) if rate_limit_rps else TokenBucket(0.0)
        _sync_with_failover(
            src,
            cache,
            bucket=bucket,
            force=force,
            workers=workers,
            page_size=page_size,
            hats_split_rows=hats_split_rows,
            max_rows=max_rows,
            auth_session=auth_session,
            progress_cb=progress_cb,
            stats=stats,
            min_free_gib=min_free,
            target_prefix=target_prefix,
        )
        if stats.failed == 0 and output_dir is None:
            _replicate_to_roots(cache, src, list(replica_roots or []))
        return stats


def locate_mirrored(
    src: CatalogueSource,
    cache_root: str | None = None,
    cache_roots: list[str] | None = None,
    read_roots: list[str] | None = None,
) -> tuple[str, str]:
    """Return ``(storage_root, rel)`` of the mirrored HATS copy of ``src``.

    A verified read-only copy (community tree or ``local_paths``) wins and is
    returned as ``(tree_path, "")``, like a local HATS catalogue.

    ``cache_roots`` (primary first; default: ``cache_root``, else those of the
    configuration ``src`` was resolved with) are probed in order for the first
    one holding the copy, and ``read_roots`` are its community roots.  Raises
    :class:`CrossMatchError`
    when no mirror exists on any probed root (run ``xmatcher sync`` or drop
    ``--no-sync``), when a remote HATS mirror's last sync did not complete
    (no ``fetched_at`` in its manifest), or when a TAP mirror was partitioned
    by other position columns than those of ``src``.
    """
    from .community import resolve_in_place
    from .ray_union import _read_hats_properties

    if cache_roots is None:
        cache_roots = [cache_root] if cache_root else all_cache_roots(src.cache_config)
    if read_roots is None:
        read_roots = community_roots(src.cache_config)
    in_place = resolve_in_place(src, read_roots=read_roots, cache_root=cache_roots[0])
    if in_place is not None:
        return str(in_place.path), ""
    if src.access_method == "hats" and not _is_remote_hats(src):
        path = src.path
        if path is None and src.access_identifier:
            path = Path(src.access_identifier)
        if path is None or not Path(path).is_dir():
            raise CrossMatchError(
                f"No local HATS copy for '{src.name}'; run 'xmatcher sync' first."
            )
        return str(path), ""
    if src.access_method not in ("hats", "tap"):
        raise CrossMatchError(
            f"Cannot mirror access method '{src.access_method}' for '{src.name}'; "
            "ray-union supports local HATS, remote HATS (http(s), vos:, s3://, hf://), "
            "and TAP inputs."
        )
    version = _version_dir(src)
    rel = f"{_safe_name(src.name)}/{version}"
    incomplete: list[str] = []
    for root in cache_roots:
        cache = open_storage(root)
        if not (
            _has_hats_properties(cache, rel)
            or cache.exists(f"{rel}/dataset/partition_info.parquet")
        ):
            continue
        if src.access_method == "hats" and not _read_json(cache, f"{rel}/{_MANIFEST_NAME}").get(
            "fetched_at"
        ):
            # A remote HATS tree is rewritten in place; without fetched_at the
            # last sync failed or was interrupted and may mix two upstream builds.
            incomplete.append(root)
            continue
        if src.access_method == "tap":
            # Rows are looked up in the partitions of the columns they were sorted by.
            props = _read_hats_properties(cache, rel)
            for key, column in (("hats_col_ra", src.ra_column), ("hats_col_dec", src.dec_column)):
                if column and props.get(key, column) != column:
                    raise CrossMatchError(
                        f"The mirror of '{src.name}' on {root} is sorted by {props[key]}, not "
                        f"{column}: it cannot serve a match at other position columns. Drop "
                        "--no-sync to mirror the table again."
                    )
        return root, rel
    if incomplete:
        raise CrossMatchError(
            f"The mirror of '{src.name}' is incomplete on {', '.join(incomplete)} (its last "
            f"sync failed or was interrupted); re-run 'xmatcher sync {src.name}'."
        )
    raise CrossMatchError(
        f"Catalogue '{src.name}' is not mirrored yet (probed: {', '.join(cache_roots)}); "
        f"run 'xmatcher sync {src.name}' or drop --no-sync."
    )


def _local_tree(src: CatalogueSource) -> tuple[str, Callable[[str], bool]]:
    """Cache path of a local file's HATS copy, and a test for its outdated siblings.

    The name holds the file (resolved path), its content (size and modification
    time) and how it is read (coordinate columns, epoch, id column), so a
    replaced file or another choice of columns is converted again.  A sibling
    is outdated when it holds the same file with other content.
    """
    path = Path(src.path or "").resolve()
    status = path.stat()
    reading = (src.ra_column, src.dec_column, src.epoch, src.id_column)
    file = f"local{_LOCAL_LAYOUT}-{_sha1_str(str(path), 12)}-"
    content = f"{file}{_sha1_str(f'{status.st_size}/{status.st_mtime_ns}', 12)}-"

    def outdated(sibling: str) -> bool:
        return sibling.startswith(file) and not sibling.startswith(content)

    return f"{_safe_name(src.name)}/{content}{_sha1_str(repr(reading), 8)}", outdated


def ensure_mirrored(
    src: CatalogueSource,
    *,
    cache_root: str | None = None,
    replica_roots: list[str] | None = None,
    rate_limit_rps: float = 1.0,
    workers: int = 8,
    force: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    auth_session: Any = None,
    hats_split_rows: int = 100_000,
    max_rows: int = DEFAULT_MAX_ROWS,
    fresh_after: float | None = None,
    min_free_gib: float | None = None,
    read_roots: list[str] | None = None,
) -> CatalogueSource:
    """Mirror a remote source and return a source pointing at the local HATS copy.

    A verified read-only copy (a community tree under ``read_roots`` whose
    sync record matches the source, or one of the entry's ``local_paths``)
    is used in place and nothing is written.  Local HATS catalogues are
    returned unchanged; other local inputs (plain parquet/csv/fits) are
    converted into the cache as HATS, once per version of the file.  ``replica_roots`` forwards to
    :func:`sync_catalogue` (best-effort replicated copies for the multi-root
    union reader), as do the other options.
    """
    from .community import resolve_in_place
    from .storage import assert_headroom, default_cache_root

    root = cache_root or default_cache_root()
    in_place = resolve_in_place(src, read_roots=read_roots, cache_root=root)
    if in_place is not None:
        return in_place
    assert_headroom(root, _min_free_gb(min_free_gib), f"cache root '{root}'")
    if src.access_method == "hats" and not _is_remote_hats(src):
        return src
    if src.is_local:
        if src.path is None:
            raise CrossMatchError(
                f"ray-union needs file-backed local inputs; '{src.name}' is an in-memory frame."
            )
        rel, outdated = _local_tree(src)
        cache = open_storage(root)
        name = _safe_name(src.name)
        if not force and _has_hats_properties(cache, rel):
            return _mirrored_source(src, cache, rel, root)
        with _conversion_lock(cache, name):
            if not force and _has_hats_properties(cache, rel):
                return _mirrored_source(src, cache, rel, root)  # by the run waited for
            frame = io_utils.scan_frame(src.path).collect()
            tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-hats-"))
            try:
                _write_hats_native(
                    frame,
                    tmpdir / "cat",
                    ra_column=src.ra_column or "ra",
                    dec_column=src.dec_column or "dec",
                    threshold=hats_split_rows,
                    **_mirror_identity(src),
                )
                _copy_tree_up(cache, tmpdir / "cat", rel)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            for sibling in cache.list(name):
                if outdated(sibling):
                    _remove_storage_tree(cache, f"{name}/{sibling}")
        logger.info(
            "converted local input '%s' to HATS at %s (threshold=%d)",
            src.name,
            rel,
            hats_split_rows,
        )
        return _mirrored_source(src, cache, rel, root)
    stats = sync_catalogue(
        src,
        cache_root=root,
        replica_roots=replica_roots,
        rate_limit_rps=rate_limit_rps,
        workers=workers,
        force=force,
        progress_cb=progress_cb,
        auth_session=auth_session,
        hats_split_rows=hats_split_rows,
        max_rows=max_rows,
        fresh_after=fresh_after,
        min_free_gib=min_free_gib,
        read_roots=[],  # already checked above
    )
    if stats.failed:
        raise CrossMatchError(
            f"sync {src.name}: {stats.failed} file(s) failed to mirror; refusing to "
            "match over an incomplete catalogue (re-run to retry, or use "
            "'xmatcher sync --force' to pin down the failures)."
        )
    rel = f"{_safe_name(src.name)}/{_version_dir(src)}"
    return _mirrored_source(src, open_storage(root), rel, root)


def _mirrored_source(src: CatalogueSource, cache: Storage, rel: str, root: str) -> CatalogueSource:
    """Build the local-HATS ``CatalogueSource`` for a mirrored copy at ``rel``."""
    path = Path(cache.root) / rel if isinstance(cache, LocalStorage) else None
    return replace(
        src,
        is_local=False,
        access_method="hats",
        access_identifier=str(path) if path is not None else f"{root.rstrip('/')}/{rel}",
        path=path,
        hats_cache_rel=rel,
        hats_cache_root=root,
        _frame=None,
    )
