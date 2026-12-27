"""Catalogue configuration and source resolution.

:class:`CatalogueResolver` loads the active configuration (the bundled
``xmatcher.yaml`` with the user and project overlays, or one explicit file),
validates it, and turns what a user names into a
:class:`~xmatcher.sources.CatalogueSource`: a configured catalogue or alias, a
file, a local or remote HATS tree, a ``vizier:``/``tap:``/``hats:``
identifier, a TAP or VizieR table id, or an in-memory frame. It also holds the
archives' authenticated sessions. :class:`~xmatcher.crossmatch.CrossMatch`
resolves its inputs through one, as ``CrossMatch.catalogues``.
"""

import difflib
import logging
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa

from . import auth, io_utils
from .astro_utils import find_coord_columns, validate_epoch_unit, validate_observer
from .discovery import (
    archive_name_for_url,
    catalogue_entry_from_schema,
    get_table_schema,
    guess_endpoint,
    looks_like_table_id,
    resolve_tap_endpoint,
)
from .exceptions import ConfigError, CrossMatchError, InputError, UnknownCatalogueError
from .hats_registry import resolve_hats_short_name
from .inputs import ACCEPTED, read_table, use_units
from .options import SIDE_SOURCE_OPTIONS
from .sources import ASTROMETRIC_COVARIANCE_KEYS, CatalogueSource, is_remote_hats_uri
from .user_config import bundled_config_path, load_merged_config

logger = logging.getLogger(__name__)

#: What :meth:`CatalogueResolver.resolve_source` accepts: a path, a name or
#: identifier, or a table (:func:`~xmatcher.inputs.read_table`; the types
#: beyond polars come from packages that need not be installed).
FrameInput = str | Path | pl.DataFrame | pl.LazyFrame | Mapping[str, Any] | Any


def _find_default_config_path() -> Path | None:
    """Prefer bundled package yaml (user overlay is merged separately)."""
    bundled = bundled_config_path()
    if bundled.is_file():
        return bundled
    cwd = Path.cwd() / "xmatcher.yaml"
    return cwd if cwd.is_file() else None


DEFAULT_CONFIG_PATH = _find_default_config_path()


def _resolve_alias_chain(name: str, aliases: dict[str, str]) -> str:
    """Follow ``catalogue_aliases`` to a terminal name.

    Aliases normally point straight at a ``catalogues:`` key, but a user
    overlay written before a rename may still point at a former key that is
    now an alias.  Following the chain there keeps those overlays working;
    a cycle is a configuration error rather than an infinite loop.
    """
    by_folded = {key.casefold(): target for key, target in aliases.items()}
    seen: list[str] = []
    current = name
    while current.casefold() in by_folded:
        folded = current.casefold()
        if folded in seen:
            raise ConfigError(f"Alias cycle: {' -> '.join([*seen, folded])}.")
        seen.append(folded)
        current = by_folded[folded]
    return current


# The catalogue metadata a configured entry or a caller's overrides give a
# source: the source options of the one side-option table, plus the release
# and photometry descriptions.
_SOURCE_METADATA_KEYS = frozenset(SIDE_SOURCE_OPTIONS) | {
    "release_namespace",
    "release_metadata",
    "photometry",
    "property_evidence",
}


# The settings each block of the configuration accepts, described in
# docs/configuration.md (a test keeps the two in step).
_TOP_LEVEL_KEYS = frozenset(
    {"archives", "catalogues", "catalogue_aliases", "cache", "stilts_config"}
)
_CATALOGUE_KEYS = _SOURCE_METADATA_KEYS | {
    "archive",
    "service_id",
    "access_identifier",
    "table_name",
    "default_columns",
    "also_at",
    "fallback",
    "local_paths",
    "hats_nrows",
    "obs_collection",
    "sync",
    "description",
    "release",
    "estimated_size",
}
_CACHE_KEYS = frozenset(
    {"root", "replica_roots", "community_roots", "rate_limit_rps", "min_free_gib"}
)
_STILTS_KEYS = frozenset({"stilts_cmd_base", "java_opts", "tmpdir"})


def _reject_unknown(settings: Mapping[Any, Any], known: frozenset[str], where: str) -> None:
    """A misspelt setting is an error: ignored, it would change results without a word."""
    unknown = sorted(map(str, set(settings) - known))
    if not unknown:
        return
    details = []
    for key in unknown:
        close = difflib.get_close_matches(key, sorted(known), n=2)
        details.append(f"'{key}' (did you mean {' or '.join(close)}?)" if close else f"'{key}'")
    raise ConfigError(
        f"Unknown setting(s) in {where}: {', '.join(details)}. Known: {', '.join(sorted(known))}."
    )


def _source_metadata(overrides: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in overrides.items()
        if key in _SOURCE_METADATA_KEYS and value is not None
    }


class CatalogueResolver:
    """The active catalogue configuration, and resolution of inputs to sources."""

    def __init__(
        self, config_file: str | Path | None = None, *, endpoint: str | None = None
    ) -> None:
        """Load ``config_file`` (default: bundled ``xmatcher.yaml`` plus the overlays).

        ``endpoint`` is the default TAP endpoint for ad-hoc table ids that
        name none.
        """
        if config_file is None:
            if DEFAULT_CONFIG_PATH is None:
                raise ConfigError("No xmatcher.yaml found; pass config_file explicitly.")
            self.config, self.config_file = load_merged_config(include_user_overlay=True)
        else:
            path = Path(config_file)
            if not path.is_file():
                raise ConfigError(f"Config file not found: {path}")
            self.config, self.config_file = load_merged_config(
                config_file=path, include_user_overlay=False
            )
        self.archives_config = self.config.get("archives", {})
        self.catalogues_config = self.config.get("catalogues", {})
        self.aliases_config = self.config.get("catalogue_aliases", {})
        self.default_endpoint = endpoint
        self._validate_config()
        # Community roots configured here are protected for the whole process,
        # so a storage opened anywhere below refuses to write into them.
        from .storage import community_roots, register_read_only_roots  # noqa: PLC0415

        register_read_only_roots(community_roots(self.cache_config()))
        self.auth_config = auth.load_auth_config()
        logger.info("Catalogue configuration loaded from %s", self.config_file)

    def close(self) -> None:
        """Close the archive sessions' pooled connections."""
        self.auth_config.close()

    def __enter__(self) -> "CatalogueResolver":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def cache_config(self) -> dict[str, Any]:
        """The configuration's ``cache:`` block (empty when it has none)."""
        return self.config.get("cache") or {}

    # ------------------------------------------------------------------ config
    def _validate_config(self) -> None:
        if not isinstance(self.config, dict):
            raise ConfigError("Configuration must be a mapping.")
        for key in ("archives", "catalogues"):
            if key not in self.config:
                raise ConfigError(f"Missing required top-level key: '{key}'")
            if not isinstance(self.config[key], dict):
                raise ConfigError(f"Top-level key '{key}' must be a mapping.")

        _reject_unknown(self.config, _TOP_LEVEL_KEYS, "the configuration")
        for key, known in (("cache", _CACHE_KEYS), ("stilts_config", _STILTS_KEYS)):
            block = self.config.get(key) or {}
            if not isinstance(block, dict):
                raise ConfigError(f"Top-level key '{key}' must be a mapping.")
            _reject_unknown(block, known, f"'{key}'")

        canonical_names: dict[str, str] = {}
        for name in self.catalogues_config:
            if not isinstance(name, str):
                raise ConfigError(f"Catalogue names must be strings, got {name!r}.")
            folded = name.casefold()
            previous = canonical_names.get(folded)
            if previous is not None and previous != name:
                raise ConfigError(f"Catalogue names '{previous}' and '{name}' differ only by case.")
            canonical_names[folded] = name

        for name, cat in self.catalogues_config.items():
            if not isinstance(cat, dict):
                raise ConfigError(f"Catalogue '{name}' must be a mapping.")
            _reject_unknown(cat, _CATALOGUE_KEYS, f"catalogue '{name}'")
            for required in (
                "archive",
                "service_id",
                "access_identifier",
                "ra_column",
                "dec_column",
            ):
                if required not in cat:
                    raise ConfigError(f"Catalogue '{name}' is missing '{required}'.")
            if cat["archive"] not in self.archives_config:
                raise ConfigError(
                    f"Catalogue '{name}' references unknown archive '{cat['archive']}'."
                )
            if cat["service_id"] not in self.archives_config[cat["archive"]]:
                raise ConfigError(
                    f"Catalogue '{name}' references unknown service '{cat['service_id']}'."
                )
            local_paths = cat.get("local_paths")
            if local_paths is not None and not (
                isinstance(local_paths, str)
                or (
                    isinstance(local_paths, list)
                    and all(isinstance(p, str) and p.strip() for p in local_paths)
                )
            ):
                raise ConfigError(
                    f"Catalogue '{name}' has invalid 'local_paths'; expected a list of paths."
                )
            nrows = cat.get("hats_nrows")
            if nrows is not None and (isinstance(nrows, bool) or not str(nrows).strip().isdigit()):
                raise ConfigError(
                    f"Catalogue '{name}' has invalid 'hats_nrows'; expected a row count."
                )
            for field_name in ("parallax_column", "radial_velocity_column"):
                value = cat.get(field_name)
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    raise ConfigError(
                        f"Catalogue '{name}' has invalid '{field_name}'; expected a column name."
                    )
            for field_name, check in (
                ("epoch_unit", validate_epoch_unit),
                ("observer", validate_observer),
            ):
                if field_name in cat:
                    try:
                        check(cat[field_name])
                    except CrossMatchError as exc:
                        raise ConfigError(f"Catalogue '{name}': {exc}") from exc
            covariance_columns = cat.get("astrometric_covariance_columns")
            if covariance_columns is not None:
                if not isinstance(covariance_columns, dict) or set(covariance_columns) != set(
                    ASTROMETRIC_COVARIANCE_KEYS
                ):
                    raise ConfigError(
                        f"Catalogue '{name}' has invalid astrometric_covariance_columns; "
                        f"expected exactly {list(ASTROMETRIC_COVARIANCE_KEYS)}."
                    )
                if not all(
                    isinstance(value, str) and value.strip()
                    for value in covariance_columns.values()
                ):
                    raise ConfigError(
                        f"Catalogue '{name}' has empty astrometric covariance column names."
                    )

        alias_names: dict[str, str] = {}
        for alias in self.aliases_config:
            if not isinstance(alias, str):
                raise ConfigError(f"Alias names must be strings, got {alias!r}.")
            folded = alias.casefold()
            previous = alias_names.get(folded)
            if previous is not None and previous != alias:
                raise ConfigError(f"Alias names '{previous}' and '{alias}' differ only by case.")
            alias_names[folded] = alias
            if folded in canonical_names:
                raise ConfigError(f"Alias '{alias}' shadows catalogue '{canonical_names[folded]}'.")

        # Aliases may point at another alias (so an overlay written before a
        # rename keeps working).  Validate the whole chain once here instead of
        # failing later during resolution.
        for alias in self.aliases_config:
            resolved = _resolve_alias_chain(alias, self.aliases_config)
            if resolved not in self.catalogues_config:
                raise ConfigError(
                    f"Alias '{alias}' resolves to unknown catalogue '{resolved}'; "
                    "every chain must end at a key under 'catalogues'."
                )

    def get_catalogue_config(self, name: str) -> dict[str, Any]:
        name = self.resolve_name(name)
        if name not in self.catalogues_config:
            exc = CrossMatchError(f"Catalogue '{name}' not found in configuration.")
            exc.source = name
            raise exc
        cat = self.catalogues_config[name]
        archive = cat.get("archive")
        service_id = cat.get("service_id")
        if not archive or not service_id:
            raise CrossMatchError(f"Catalogue '{name}' is missing 'archive' or 'service_id'.")
        if archive not in self.archives_config:
            exc = CrossMatchError(f"Archive '{archive}' (for '{name}') not found.")
            exc.source = archive
            raise exc
        service = self.archives_config[archive].get(service_id)
        if not isinstance(service, dict):
            exc = CrossMatchError(f"Service '{service_id}' (for '{name}') not found.")
            exc.source = service_id
            raise exc
        resolved = dict(service)
        resolved.update(cat)
        resolved["_catalogue_name"] = name
        resolved["_archive_name"] = archive
        return resolved

    def resolve_name(self, name: str) -> str:
        """Return the canonical catalogue key for *name*, following aliases."""
        folded = name.casefold()
        if any(key.casefold() == folded for key in self.aliases_config):
            return _resolve_alias_chain(name, self.aliases_config)
        return next(
            (canonical for canonical in self.catalogues_config if canonical.casefold() == folded),
            name.lower(),
        )

    def find_catalogue_by_access_id(self, table_id: str) -> str | None:
        """Return catalogue key whose ``access_identifier``/``table_name`` matches *table_id*.

        Lets users paste the ACCESS column from ``xmatcher list`` and still get the
        bundled entry (columns, errors, epoch) instead of a bare TAP_SCHEMA probe.
        """
        needle = table_id.strip().strip('"').lower()
        if not needle:
            return None
        for name, cat in self.catalogues_config.items():
            for key in ("access_identifier", "table_name"):
                val = cat.get(key)
                if val is None:
                    continue
                if str(val).strip().strip('"').lower() == needle:
                    return name
        return None

    def suggest(self, name: str, *, n: int = 3, cutoff: float = 0.4) -> list[str]:
        """Return catalogue or alias names similar to ``name`` for hinting.

        Compares ``name`` against the union of ``catalogues_config`` and
        ``aliases_config`` using :mod:`difflib`, **case-insensitively**,
        while preserving the original (display) casing of matched
        candidates in the returned list.

        Implementation: build a ``lowercase -> original`` dict from the
        pool (``catalogues_config`` + ``aliases_config``), match the
        caller's ``name.lower()`` against the lowercase keys, and map the
        matched lowercase keys back to their original casing.  This makes
        the helper robust to YAML configs that use mixed-case catalogue
        names (e.g. ``Gaia_DR3``) rather than the project's default
        lowercase convention.

        Note: when the pool contains two entries differing only in case
        (e.g. ``Gaia_DR3`` and ``gaia_dr3``), the dict collapses them
        and the first-listed entry wins — this is intentional; configs
        shouldn't ship case-only duplicates.

        The default ``cutoff=0.4`` is intentionally permissive; lower it
        if you see noise, raise it if you'd rather the helper stay silent
        on sloppy typos.  Returns an empty list when nothing is close
        enough — callers can simply elide the "did you mean?" suffix in
        that case.
        """
        pool = list(self.catalogues_config) + list(self.aliases_config)
        if not pool:
            return []
        lower_to_orig = {name.lower(): name for name in pool}
        matches = difflib.get_close_matches(
            name.lower(),
            list(lower_to_orig),
            n=n,
            cutoff=cutoff,
        )
        return [lower_to_orig[m] for m in matches]

    # ----------------------------------------------------------------- sources
    def resolve_source(
        self,
        value: FrameInput,
        overrides: Mapping[str, Any] | None = None,
        *,
        side: int | None = None,
    ) -> CatalogueSource:
        """Build a CatalogueSource from a path/name/table plus per-side overrides.

        A ``CatalogueSource`` is taken as it is, with the overrides applied to a copy.
        ``side``, the catalogue's number in a match, names a table in messages.

        Unknown strings that look like TAP/VizieR table ids (e.g. ``II/349/ps1``
        or ``ls_dr10.tractor``) are resolved on the fly via TAP_SCHEMA when an
        endpoint can be guessed or is passed as ``overrides['endpoint']`` /
        ``CatalogueResolver(endpoint=…)``.
        """
        overrides = dict(overrides or {})
        if isinstance(value, CatalogueSource):
            source = replace(value, **_source_metadata(overrides))
            use_units(source, _source_metadata(overrides))
            return source
        name = "table" if side is None else f"catalogue {side}"
        try:
            table = read_table(value)
        except (pl.exceptions.PolarsError, pa.ArrowException, TypeError, ValueError) as exc:
            raise InputError(f"Cannot read {name}, a {type(value).__name__}: {exc}") from exc
        if table is not None:
            frame, units = table
            return self._local_source(name, lf=frame, units=units, overrides=overrides)
        if not isinstance(value, (str, os.PathLike)):
            raise InputError(
                f"Cannot read a {type(value).__name__} as a catalogue; pass {ACCEPTED}."
            )

        text = str(value)
        prefix, sep, rest = text.partition(":")
        prefix_lower = prefix.casefold() if sep else ""
        if prefix_lower == "vizier":
            table_id = rest.strip()
            if not table_id:
                raise InputError(
                    "vizier: identifiers need a table id, e.g. vizier:II/349/ps1.",
                    source=text,
                )
            configured = self._configured_table_source(table_id, "cds", overrides)
            if configured is not None:
                return configured
            return self.source_from_table_id(table_id, endpoint="vizier", overrides=overrides)
        if prefix_lower == "tap":
            tap_endpoint, sep2, table_id = rest.partition("/")
            if not sep2 or not tap_endpoint.strip() or not table_id.strip():
                raise InputError(
                    "TAP identifiers use tap:<endpoint>/<table>, e.g. tap:noirlab/nsc_dr2.object.",
                    source=text,
                )
            table_id = table_id.strip()
            archive_name = resolve_tap_endpoint(tap_endpoint, self.archives_config).archive
            configured = self._configured_table_source(table_id, archive_name, overrides)
            if configured is not None:
                return configured
            return self.source_from_table_id(
                table_id, endpoint=tap_endpoint.strip(), overrides=overrides
            )
        if prefix_lower == "hats":
            target = rest.strip()
            if not target:
                raise InputError(
                    "hats: identifiers need a URL or a registry name, e.g. "
                    "hats:https://… or hats:two_mass.",
                    source=text,
                )
            if is_remote_hats_uri(target):
                return self._remote_hats_source(target, overrides)
            local = io_utils.resolve_local_hats_root(Path(target).expanduser())
            if local.is_dir() and io_utils.is_hats_dir(local):
                return self._hats_source(local, overrides)
            # A bare name is resolved through the IVOA HATS registry (cached),
            # so `hats:two_mass` works without pasting a URL.
            try:
                url = resolve_hats_short_name(target)
            except InputError as exc:
                raise UnknownCatalogueError(
                    f"Cannot resolve HATS catalogue '{target}': {exc}", source=target
                ) from exc
            logger.info("resolved hats:%s to %s", target, url)
            return self._remote_hats_source(url, overrides)

        resolved = self.resolve_name(text)
        if resolved in self.catalogues_config:
            return self._remote_source(self.get_catalogue_config(resolved), overrides)

        if is_remote_hats_uri(text):
            # Remote HATS catalogue over HTTP / vos: / s3:// / hf:// —
            # mirrored on demand by the ray-union pipeline and `xmatcher sync`.
            return self._remote_hats_source(text, overrides)

        path = io_utils.resolve_local_hats_root(Path(text).expanduser())
        if io_utils.is_hats_dir(path):
            return self._hats_source(path, overrides)
        if path.is_file():
            return self._local_source(path.stem, path=path, overrides=overrides)

        if text.startswith(("/", "./", "../", "~")) or (
            io_utils.file_suffix(path) in io_utils.SUPPORTED_SUFFIXES
        ):
            # Clearly a path: catalogue-name suggestions would only mislead.
            if path.is_dir():
                raise InputError(
                    f"'{text}' is a directory without the properties file of a HATS catalogue "
                    "(hats.properties, or properties)."
                )
            raise InputError(f"No such file or directory: '{text}'")

        # Prefer a configured catalogue when the user pastes an ACCESS id from
        # `xmatcher list` (e.g. II/349/ps1 → ps1), before falling back to ad-hoc TAP.
        by_access = self.find_catalogue_by_access_id(text)
        if by_access is not None:
            return self._remote_source(self.get_catalogue_config(by_access), overrides)

        if looks_like_table_id(text):
            # An explicit endpoint wins over the table-id heuristic (VizieR
            # slash vs schema.table), the operand's own before the resolver's;
            # ``tap:<endpoint>/<table>`` scopes an endpoint to one operand.
            endpoint: str | None = (
                overrides.get("endpoint") or self.default_endpoint or guess_endpoint(text)
            )
            if endpoint:
                return self.source_from_table_id(text, endpoint=endpoint, overrides=overrides)

        # Defer the "did you mean?" rendering to the CLI: the exception
        # carries `.source` so callers can decide how loudly to hint.
        raise UnknownCatalogueError(
            f"'{text}' is not a file, HATS dir, or known catalogue.",
            source=text,
        )

    def _configured_table_source(
        self, table_id: str, archive_name: str | None, overrides: dict[str, Any]
    ) -> CatalogueSource | None:
        """Return a curated entry for *table_id* on *archive_name*, if any.

        The archive guard matters for the same table id appearing in multiple
        archives; an explicit ``tap:<endpoint>/`` must not silently resolve to a
        curated entry from a different service.
        """
        by_access = self.find_catalogue_by_access_id(table_id)
        if by_access is None:
            return None
        cfg = self.get_catalogue_config(by_access)
        if archive_name is None or cfg.get("archive") != archive_name:
            return None
        return self._remote_source(cfg, overrides)

    def _remote_hats_source(self, url: str, overrides: dict[str, Any]) -> CatalogueSource:
        """Build a remote-HATS source for an ``http(s):``, ``vos:``, ``s3://`` or ``hf://`` URL.

        A collection root (LSDB/registry URLs such as
        ``…/hats/gaia_dr3/``) is descended to the single catalogue tree it
        holds, so the registry names and the published URLs both mirror.
        Unreachable servers leave the URL untouched; the sync then reports
        the real problem.
        """
        from .mirror import resolve_hats_tree_root  # noqa: PLC0415 - avoid a cycle at import

        url = resolve_hats_tree_root(url)
        name = url.rstrip("/").rsplit("/", 1)[-1] or "remote-hats"
        return CatalogueSource(
            name=name,
            is_local=False,
            access_method="hats",
            access_identifier=url,
            cache_config=self.cache_config(),
            **_source_metadata(overrides),
        )

    def source_from_table_id(
        self,
        table_id: str,
        *,
        endpoint: str,
        overrides: dict[str, Any] | None = None,
    ) -> CatalogueSource:
        """Build a remote :class:`CatalogueSource` from a TAP table id (no YAML write)."""
        overrides = overrides or {}
        tap = resolve_tap_endpoint(endpoint, self.archives_config)
        service_id, tap_url = tap.service_id, tap.url
        # A service no configured archive serves (cadc, a bare URL) still
        # downloads over TAP, under a synthesized archive name.
        archive_name = tap.archive or (
            archive_name_for_url(tap.url) if tap.name == tap.url else tap.name.lower()
        )
        auth_session = self.auth_config.get_auth_session(archive_name)
        schema = get_table_schema(tap_url, table_id, auth_session=auth_session)
        if schema["columns_count"] == 0:
            raise InputError(
                f"No columns found for table '{table_id}' on endpoint '{endpoint}'.",
                source=table_id,
            )
        # Prefer explicit RA/Dec overrides over TAP_SCHEMA heuristics.
        if overrides.get("ra_column"):
            schema = dict(schema)
            schema["ra_column"] = overrides["ra_column"]
        if overrides.get("dec_column"):
            schema = dict(schema)
            schema["dec_column"] = overrides["dec_column"]
        name, entry = catalogue_entry_from_schema(
            table_id,
            schema,
            archive=archive_name,
            service_id=service_id,
        )
        if archive_name in self.archives_config:
            # Merge archive service fields the same way as configured catalogues.
            service = self.archives_config[archive_name].get(service_id, {})
            cfg = dict(service) if isinstance(service, dict) else {}
        else:
            # Synthesize a minimal archive so _remote_source can pick up tap URL.
            cfg = {"access_method": "tap", "access_url": tap_url}
        cfg.update(entry)
        cfg["_catalogue_name"] = name
        cfg["_archive_name"] = archive_name
        src = self._remote_source(cfg, overrides)
        src.column_units = {
            row["column_name"]: row["unit"]
            for row in schema["columns"].iter_rows(named=True)
            if row.get("unit")
        }
        use_units(src, _source_metadata(overrides))
        return src

    def _local_source(
        self,
        name: str,
        *,
        path: Path | None = None,
        lf: pl.LazyFrame | None = None,
        units: dict[str, str] | None = None,
        overrides: dict[str, Any],
    ) -> CatalogueSource:
        src = CatalogueSource(
            name=name,
            is_local=True,
            path=path,
            _frame=lf,
            column_units=units or {},
            **_source_metadata(overrides),
        )
        if path is not None and io_utils.is_fits(path):
            src.column_units = io_utils.fits_units(path)
        elif path is not None and io_utils.file_suffix(path) == ".parquet":
            src.column_units = io_utils.parquet_units(path)
        use_units(src, _source_metadata(overrides))
        # Apply explicit overrides first; fall back to auto-detection. Note that
        # we no longer raise on missing RA/Dec here so ``id_join`` flows can
        # operate on tables without spatial columns; the hard error is now
        # emitted from :func:`xmatcher.matchers.sky_match`.
        if src.ra_column is None or src.dec_column is None:
            schema = src.schema()
            # VizieR tables may hold sexagesimal text (RAJ2000) beside degrees (_RAJ2000).
            numeric = [name for name, dtype in schema.items() if dtype.is_numeric()]
            detected_ra, detected_dec = find_coord_columns(numeric)
            if detected_ra is None:
                detected_ra, detected_dec = find_coord_columns(schema.names())
            if src.ra_column is None:
                src.ra_column = detected_ra
            if src.dec_column is None:
                src.dec_column = detected_dec
        return src

    def _resolve_fallback(
        self, value: Any, *, primary_name: str, primary_access: str | None
    ) -> str | CatalogueSource:
        """Resolve one ``fallback:`` entry of a catalogue config.

        Known catalogue/alias names resolve to their full
        :class:`CatalogueSource`; raw ``http(s)://`` / ``vos:`` / ``s3://`` /
        ``hf://`` URLs are kept for remote-HATS sources as direct mirror endpoints.
        Resolution is config-only (no TAP_SCHEMA probes), so ``describe`` /
        ``list`` stay side-effect-free; the schema gate runs at sync time,
        not here.
        """
        text = str(value).strip()
        if is_remote_hats_uri(text):
            if primary_access != "hats":
                raise CrossMatchError(
                    f"fallback '{text}' for '{primary_name}': raw URLs are only valid "
                    "for HATS catalogues"
                )
            return text
        resolved = self.resolve_name(text)
        if resolved not in self.catalogues_config:
            raise CrossMatchError(
                f"fallback '{text}' for '{primary_name}' is not a known catalogue"
            )
        # Its own fallbacks are not tried, and may name this catalogue.
        return self._remote_source(self.get_catalogue_config(resolved) | {"fallback": None}, {})

    def _remote_source(self, cfg: dict[str, Any], overrides) -> CatalogueSource:
        access_method = cfg.get("access_method")
        access_identifier = cfg.get("access_identifier") or cfg.get("table_name")
        if (
            access_method == "hats"
            and isinstance(access_identifier, str)
            and not is_remote_hats_uri(access_identifier)
        ):
            expanded = os.path.expandvars(os.path.expanduser(access_identifier))
            raw_local = cfg.get("local_paths")
            if (not expanded or "$" in expanded) and raw_local:
                # An unset environment variable falls back to the entry's
                # equivalent read-only copies (verified when used).
                first = raw_local if isinstance(raw_local, str) else raw_local[0]
                expanded = os.path.expandvars(os.path.expanduser(str(first)))
            if not expanded or "$" in expanded:
                raise ConfigError(
                    f"Catalogue '{cfg['_catalogue_name']}' points at local HATS path "
                    f"{access_identifier!r}; set the environment variable or edit the "
                    "catalogue's access_identifier."
                )
            access_identifier = expanded
        # The entry's catalogue metadata, then the caller's overrides; a None
        # override clears only ``epoch`` (no catalogue epoch).
        metadata = {k: cfg[k] for k in _SOURCE_METADATA_KEYS if cfg.get(k) is not None}
        metadata.update(_source_metadata(overrides))
        if "epoch" in overrides:
            metadata["epoch"] = overrides["epoch"]
        # A user's epoch column is in Julian years unless they say otherwise;
        # the registry's unit describes only the registry's own column.
        if "epoch_unit" not in overrides and overrides.get("epoch_column") not in (
            None,
            cfg.get("epoch_column"),
        ):
            metadata["epoch_unit"] = "jyear"
        src = CatalogueSource(
            name=cfg["_catalogue_name"],
            is_local=False,
            access_method=access_method,
            archive=cfg.get("_archive_name"),
            access_identifier=access_identifier,
            tap_url=cfg.get("access_url") or cfg.get("tap_url"),
            default_columns=cfg.get("default_columns"),
            cache_config=self.cache_config(),
            **metadata,
        )
        raw_local = cfg.get("local_paths")
        if isinstance(raw_local, str):
            raw_local = [raw_local]
        src.local_paths = [str(p) for p in (raw_local or [])]
        if cfg.get("hats_nrows") is not None:
            src.expected_hats_nrows = int(cfg["hats_nrows"])
        if cfg.get("obs_collection") is not None:
            src.expected_obs_collection = str(cfg["obs_collection"])
        src.also_at = [str(name) for name in cfg.get("also_at") or []]
        raw_fallbacks = cfg.get("fallback")
        if isinstance(raw_fallbacks, str):
            raw_fallbacks = [raw_fallbacks]
        src.fallbacks = [
            self._resolve_fallback(fb, primary_name=src.name, primary_access=src.access_method)
            for fb in (raw_fallbacks or [])
        ]
        return src

    def _hats_source(self, path: Path, overrides) -> CatalogueSource:
        """A local HATS tree, described by its ``hats.properties``.

        Its position columns (``hats_col_ra``/``hats_col_dec``) and coordinate
        epoch (``hats_coordinate_epoch``, or ``hats_epoch``) fill what
        ``overrides`` leave unset. A declared epoch that is not a Julian year
        is an error unless ``epoch`` is given.
        """
        from .community import assert_sync_complete, read_properties  # noqa: PLC0415
        from .hats_properties import properties_epoch  # noqa: PLC0415

        assert_sync_complete(path)
        declared: dict[str, Any] = {}
        props = read_properties(path) or {}
        for key, prop in (("ra_column", "hats_col_ra"), ("dec_column", "hats_col_dec")):
            if props.get(prop):
                declared[key] = props[prop]
        if overrides.get("epoch") is None:
            try:
                epoch = properties_epoch(props)
            except ValueError as exc:
                raise InputError(
                    f"HATS catalogue '{path}': {exc}; give its epoch as a Julian year (epoch_<n>)."
                ) from exc
            if epoch is not None:
                declared["epoch"] = epoch
        return CatalogueSource(
            name=path.name,
            is_local=False,
            access_method="hats",
            access_identifier=str(path),
            path=path,
            **(declared | _source_metadata(overrides)),
        )
