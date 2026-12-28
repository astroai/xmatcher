"""Resolve ``hats:<short_name>`` against the IVOA HATS registry.

HATS is a storage format, not a naming authority, so a HATS tree is normally
named by its location.  The IVOA registry does publish HATS services with a
``short_name`` and an access URL, which is the closest thing to a catalogue
namespace; this module resolves those names and caches the answer, so a name
that resolved once keeps working when the registry is unreachable.  HTTPS,
VOSpace, ``s3://`` and Hugging Face (``hf://datasets/…``) trees are resolved;
anything else is reported as unreadable rather than substituted with a
different copy.

Resolution is deliberately strict: an exact ``short_name`` (or resource title)
match wins, a unique prefix is accepted, and anything ambiguous is an error that
lists the candidates.  A wrong catalogue here would silently match the wrong
sky, which is worse than making the user pass a URL.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

from .exceptions import InputError, ReadOnlyRootError
from .storage import cache_root_path, default_cache_root

logger = logging.getLogger(__name__)

#: Cache lifetime for the registry snapshot (the registry changes slowly).
DEFAULT_TTL_SECONDS = 7 * 24 * 3600
_CACHE_VERSION = 1
_READABLE_SCHEMES = ("http://", "https://", "vos:", "s3://", "hf://")


def cache_file(cache_root: str | Path | None = None) -> Path | None:
    """The JSON snapshot path for the HATS registry; a ``vos:`` cache root has none."""
    root = cache_root_path(cache_root or default_cache_root())
    return None if root.startswith("vos:") else Path(root) / "registry" / "hats_registry.json"


def _valid_record(record: object) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("url"), str)
        and isinstance(record.get("short_name", ""), str)
        and isinstance(record.get("title", ""), str)
    )


def _read_cache(path: Path | None) -> dict[str, Any] | None:
    """The snapshot at ``path``, or ``None`` when it is missing or invalid.

    An invalid snapshot (a ``fetched_at`` that is not a finite number, or a
    record without a string ``url``) is discarded, as if absent, so it is
    refreshed rather than failing every lookup.
    """
    if path is None:
        return None
    try:
        snapshot = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(snapshot, dict) or snapshot.get("version") != _CACHE_VERSION:
        return None
    fetched_at = snapshot.get("fetched_at")
    records = snapshot.get("records")
    if (
        isinstance(fetched_at, bool)
        or not isinstance(fetched_at, int | float)
        or not math.isfinite(fetched_at)
        or not isinstance(records, list)
        or not all(_valid_record(record) for record in records)
    ):
        logger.warning("ignoring the invalid HATS registry snapshot at %s", path)
        return None
    return snapshot


def _write_cache(path: Path, records: list[dict[str, str]]) -> None:
    from .storage import assert_writable  # noqa: PLC0415

    assert_writable(path.parent, "HATS registry snapshot directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": _CACHE_VERSION,
        "fetched_at": time.time(),
        "records": records,
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _registry_records() -> list[dict[str, str]]:
    """Query the IVOA registry for HATS services.

    Kept as a separate function so tests can replace the network call without
    installing a fake VO registry.
    """
    try:
        from pyvo import registry  # noqa: PLC0415 - optional at import time
    except ImportError as exc:  # pragma: no cover - pyvo is a hard dependency
        raise InputError(
            "HATS name lookup needs pyvo; install it with `pip install pyvo`."
        ) from exc

    try:
        result = registry.search(servicetype="hats")
    except Exception as exc:  # noqa: BLE001 - pyvo raises a wide variety
        raise InputError(
            f"The IVOA HATS registry is unreachable ({exc}). Pass an explicit "
            "`hats:<https://…>` URL, or retry when the network is available."
        ) from exc

    records: list[dict[str, str]] = []
    for record in result:
        try:
            url = (record.access_url or "").strip()
        except Exception:  # noqa: BLE001 - a broken record must not fail the query
            url = ""
        if not url:
            continue
        records.append(
            {
                "short_name": str(getattr(record, "short_name", "") or "").strip(),
                "title": str(getattr(record, "res_title", "") or "").strip(),
                "url": url,
            }
        )
    return records


def hats_catalogues(
    *,
    cache_root: str | Path | None = None,
    ttl: float = DEFAULT_TTL_SECONDS,
    refresh: bool = False,
) -> dict[str, list[dict[str, str]]]:
    """Return ``{name: [record, …]}`` for the registered HATS catalogues.

    ``name`` is the lower-cased registry short name; records keep the registry
    spelling, the resource title, and the access URL.  A cached snapshot is
    used when it is younger than ``ttl`` or when the registry cannot be
    reached, so offline runs keep resolving names that resolved before.
    """
    path = cache_file(cache_root)
    cached = _read_cache(path)
    snapshot = None if refresh else cached
    if snapshot is not None and time.time() - snapshot["fetched_at"] < ttl:
        records = snapshot["records"]
    else:
        try:
            records = _registry_records()
            if not records:
                # A registry outage can answer with zero rows; that must not
                # replace a good snapshot for the next seven days.
                raise InputError("the IVOA registry returned no HATS services")
        except InputError:
            if cached is None:
                raise
            logger.warning("HATS registry unavailable; using the cached snapshot at %s", path)
            records = cached["records"]
        else:
            try:
                if path is not None:
                    _write_cache(path, records)
            except (OSError, ReadOnlyRootError) as exc:
                # A read-only cache root (shared /arc mounts, containers, a
                # community root) must not make name resolution fail: the
                # lookup still worked.
                logger.debug("cannot cache the HATS registry at %s: %s", path, exc)

    catalogues: dict[str, list[dict[str, str]]] = {}
    for record in records:
        key = str(record.get("short_name", "")).strip().casefold()
        if key:
            catalogues.setdefault(key, []).append(record)
    return catalogues


def _preferred(records: list[dict[str, str]]) -> tuple[str, str] | None:
    """Pick the entry a mirror can actually read; ``None`` when none is.

    Entries of one title are copies of one catalogue.  Registry short names
    hold 16 characters, so catalogues of different titles can share one.
    """
    readable = {r["url"]: r for r in records if r["url"].startswith(_READABLE_SCHEMES)}
    if not readable:
        return None
    if len({str(r.get("title", "")).strip().casefold() for r in readable.values()}) > 1:
        choices = "; ".join(f"{r.get('title') or 'untitled'}: {url}" for url, r in readable.items())
        raise InputError(
            f"'{records[0].get('short_name', '')}' is the short name of {len(readable)} HATS "
            f"registrations of different catalogues; pass the title or `hats:<url>` of one ({choices})."
        )
    url, record = next(iter(readable.items()))
    return record.get("short_name", ""), url


def resolve_hats_short_name(
    name: str,
    *,
    cache_root: str | Path | None = None,
    ttl: float = DEFAULT_TTL_SECONDS,
    refresh: bool = False,
) -> str:
    """Resolve a registry HATS name to a URL the mirror can read."""
    query = name.strip().casefold()
    if not query:
        raise InputError("hats: identifiers need a registry name or a URL.")

    catalogues = hats_catalogues(cache_root=cache_root, ttl=ttl, refresh=refresh)
    matches = list(catalogues.get(query, []))

    if not matches:
        by_title = [
            titled
            for records in catalogues.values()
            if (titled := [r for r in records if r.get("title", "").strip().casefold() == query])
        ]
        if len(by_title) == 1:
            matches = by_title[0]
        elif len(by_title) > 1:
            raise InputError(
                f"'{name}' is the title of {len(by_title)} registered HATS catalogues; "
                "pass the short name instead."
            )

    if not matches:
        prefix = [records for key, records in catalogues.items() if key.startswith(query)]
        if len(prefix) == 1:
            matches = prefix[0]
        elif len(prefix) > 1:
            names = sorted(
                {record.get("short_name", "") for records in prefix for record in records}
            )
            raise InputError(
                f"'{name}' matches {len(names)} registered HATS catalogues: "
                f"{', '.join(names[:8])}{' …' if len(names) > 8 else ''}. "
                "Use the full short name."
            )

    if not matches:
        raise InputError(
            f"No HATS catalogue named '{name}' in the IVOA registry "
            f"({len(catalogues)} registered). Run `xmatcher list --hats` for the "
            "current names, or pass `hats:<https://…>`."
        )

    preferred = _preferred(matches)
    if preferred is None:
        url = matches[0]["url"]
        raise InputError(
            f"HATS catalogue '{matches[0].get('short_name', name)}' is registered as "
            f"{url!r}, which xmatcher cannot read: only HTTP(S), VOSpace, S3 (s3://) "
            "and Hugging Face (hf://datasets/…) trees are mirrored, and this entry is "
            "none of those. Look for an HTTP(S) copy (LSDB's data.lsdb.io mirrors most "
            "public catalogues) and pass it as `hats:<https://…>`."
        )
    return preferred[1]


__all__ = [
    "DEFAULT_TTL_SECONDS",
    "cache_file",
    "hats_catalogues",
    "resolve_hats_short_name",
]
