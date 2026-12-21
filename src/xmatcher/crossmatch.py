"""Catalogue crossmatch orchestrator.

Resolves inputs into :class:`~xmatcher.sources.CatalogueSource` objects, selects a
strategy from the input types, executes it on the appropriate backend, and
returns the result as a polars frame (eager by default, lazy on request).

Top-level operations:

* :meth:`CrossMatch.crossmatch` — classic two-catalogue match.
* :meth:`CrossMatch.crossmatch_multi` — N-catalogue pairwise intersection.
* :meth:`CrossMatch.union_match` — build a master union catalogue via sequential
  full outer joins across all catalogues.
* :meth:`CrossMatch.nway_match` — Bayesian N-way simultaneous crossmatching.
* :meth:`CrossMatch.fof_match` — Friends-of-Friends transitive closure across
  all catalogues, merging multi-survey detections into object bundles.
* :meth:`CrossMatch.crossmatch_request` — typed entry point for new code.
"""

import difflib
import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import auth, io_utils
from .astro_utils import (
    coord_arrays,
    epoch_jyear_expr,
    find_coord_columns,
    require_finite_coordinates,
    sky_extent,
    validate_epoch_unit,
    validate_observer,
)
from .discovery import (
    archive_name_for_url,
    catalogue_entry_from_schema,
    get_table_schema,
    guess_endpoint,
    looks_like_table_id,
    resolve_tap_endpoint,
)
from .exceptions import ConfigError, CrossMatchError, InputError
from .hats_registry import resolve_hats_short_name
from .matchers import (
    _RIGHT_SUFFIX,
    PMATCH_COLUMN,
    _validate_coordinate_frames,
    id_join,
    match_columns,
    sky_match,
)
from .request import MatchRequest, MatchSpec, check_match_params
from .side_options import SIDE_SOURCE_OPTIONS
from .sources import ASTROMETRIC_COVARIANCE_KEYS, CatalogueSource, is_remote_hats_uri
from .user_config import bundled_config_path, load_merged_config

logger = logging.getLogger(__name__)

FrameInput = str | Path | pl.DataFrame | pl.LazyFrame


def _find_default_config_path() -> Path | None:
    """Prefer bundled package yaml (user overlay is merged separately)."""
    bundled = bundled_config_path()
    if bundled.is_file():
        return bundled
    cwd = Path.cwd() / "xmatcher.yaml"
    return cwd if cwd.is_file() else None


DEFAULT_CONFIG_PATH = _find_default_config_path()

# Defaults shared with the CLI for the engine='ray-union' route (mirror + plan).
DEFAULT_SYNC_RATE_LIMIT = 1.0
DEFAULT_MIN_FREE_GB = 10.0
DEFAULT_SYNC_WORKERS = 8
DEFAULT_HATS_THRESHOLD = 100_000
DEFAULT_RADIUS_ARCSEC = 1.0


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


# Per-catalogue resolver overrides: the source options of the one side-option
# table, plus the TAP endpoint for ad-hoc table ids.
_SIDE_OVERRIDE_KEYS = (*SIDE_SOURCE_OPTIONS, "endpoint")
_SOURCE_METADATA_KEYS = frozenset(_SIDE_OVERRIDE_KEYS) - {"endpoint"} | {
    "release_namespace",
    "release_metadata",
    "photometry",
    "property_evidence",
}


def _source_metadata(overrides: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in overrides.items()
        if key in _SOURCE_METADATA_KEYS and value is not None
    }


def _side_overrides(params: dict[str, Any], side: int) -> dict[str, Any]:
    """Extract ``--<key>-<side>`` params as ``{key: value}`` for one catalogue."""
    suffix = f"_{side}"
    out: dict[str, Any] = {"endpoint": params["endpoint"]} if params.get("endpoint") else {}
    for key, value in params.items():
        if (
            key.endswith(suffix)
            and key[: -len(suffix)] in _SIDE_OVERRIDE_KEYS
            and value is not None
        ):
            out[key[: -len(suffix)]] = value
    return out


# Keywords N-way association reads besides the per-catalogue ones; values
# that leave an option at its default are not a request.
_NWAY_PARAMS = frozenset(
    {
        "radius_arcsec",
        "prior_columns",
        "find",
        "lr_magnitude_column",
        "lr_color_column",
        "lr_q",
        "engine",
        "fallback_policy",
        "target_epoch",
        "pm_prior",
        "pm_prior_magnitude_column",
        "ra",
        "dec",
        "radius_deg",
        "endpoint",
        "hats_threshold",
    }
)
_PARAM_DEFAULTS: dict[str, Any] = {
    "matcher": "sky",
    "max_error": 3.0,
    "anchor_id_name": "source_id",
    "partition_order": "auto",
    "retries": 0,
}


def _unhonoured_params(params: dict[str, Any], honoured: frozenset[str]) -> list[str]:
    """Keywords set to a value although the method does not read them."""
    out = []
    for key, value in params.items():
        side = key.rpartition("_")
        per_catalogue = side[0] in _SIDE_OVERRIDE_KEYS or side[0] in honoured
        if key in honoured or (side[2].isdigit() and per_catalogue):
            continue
        if (
            value is None
            or value is False
            or (isinstance(value, (str, list, tuple, dict)) and not value)
        ):
            continue
        if key in _PARAM_DEFAULTS and value == _PARAM_DEFAULTS[key]:
            continue
        out.append(key)
    return out


# Remote downloads around a local catalogue: a footprint wider than
# _SHARD_ABOVE_DEG is split into at most _MAX_REMOTE_CONES cones around groups
# of nearby local sources, when they cover less than half the single cone.
_SHARD_ABOVE_DEG = 1.0
_MAX_REMOTE_CONES = 32
# Each shard keeps the rows within its radius minus _CONE_PAD_DEG, and its
# radius exceeds what its sources need by twice that, so a row on the server's
# cone boundary is never the only copy of a row a match needs.
_CONE_PAD_DEG = 1e-5


# Bounds on how far a row can move between its catalogue epoch and the epoch
# it is compared at: the largest proper motion of any known star (Barnard's
# star, 10.39"/yr) and the largest parallax (Proxima Centauri, 0.77").
_MAX_PROPER_MOTION_ARCSEC_YR = 10.4
_MAX_PARALLAX_ARCSEC = 0.8


def _motion_halo_arcsec(
    remote: CatalogueSource, local: CatalogueSource, local_frame, spec: MatchSpec
) -> float:
    """How far a local-remote pair can drift apart over the epochs a match compares.

    The epochs are ``target_epoch`` and each side's catalogue ``epoch`` or,
    for the local side, the range of its ``epoch_column``. A remote catalogue
    that dates each row stands for its declared ``epoch``, which
    :func:`_check_remote_epochs` verifies on the rows downloaded. A remote
    that dates each row with no declared epoch, or a moving side with no
    epoch, needs an explicit region.
    """
    epochs = [] if spec.target_epoch is None else [float(spec.target_epoch)]
    moving = 0
    for src, frame in ((remote, None), (local, local_frame)):
        if src.pm_ra_column and src.pm_dec_column:
            moving += 1
        if src.epoch_column and frame is not None and src is local:
            expr = epoch_jyear_expr(pl.col(src.epoch_column).cast(pl.Float64), src.epoch_unit)
            span = frame.select(expr.min().alias("lo"), expr.max().alias("hi"))
            span = span.collect() if isinstance(span, pl.LazyFrame) else span
            epochs += [v for v in span.row(0) if v is not None and math.isfinite(v)]
        elif src.epoch_column and src.epoch is None:
            raise CrossMatchError(
                f"Remote catalogue '{src.name}' dates each row ({src.epoch_column}), so the "
                "span of epochs to match over is unknown before the download: give an "
                f"explicit region (ra, dec, radius_deg), or store a local copy first "
                f"(xmatcher sync {src.name})."
            )
        elif src.epoch is not None:
            epochs.append(float(src.epoch))
        elif src.pm_ra_column and src.pm_dec_column:
            raise CrossMatchError(
                f"Catalogue '{src.name}' has proper motions but no epoch: set its epoch, "
                "or give an explicit region (ra, dec, radius_deg)."
            )
    span_yr = max(epochs) - min(epochs) if epochs else 0.0
    parallax = _MAX_PARALLAX_ARCSEC if spec.pairwise_epochs else 0.0
    return moving * (_MAX_PROPER_MOTION_ARCSEC_YR * span_yr + parallax)


def _check_remote_epochs(df: pl.DataFrame, src: CatalogueSource) -> None:
    """Rows of a remote that dates each row must be at its declared epoch.

    The automatic region around the local sources assumed them to be
    (:func:`_motion_halo_arcsec`); rows at other epochs mean it may be too
    small.
    """
    if not src.epoch_column or src.epoch is None or src.epoch_column not in df.columns:
        return
    expr = epoch_jyear_expr(pl.col(src.epoch_column).cast(pl.Float64), src.epoch_unit)
    lo, hi = df.select(expr.min().alias("lo"), expr.max().alias("hi")).row(0)
    if lo is None:
        return
    if max(abs(lo - src.epoch), abs(hi - src.epoch)) > 1e-3:
        raise CrossMatchError(
            f"Remote catalogue '{src.name}' dates its rows {lo:.3f} to {hi:.3f} "
            f"({src.epoch_column}), not at its declared epoch {src.epoch}: the region "
            "derived around the local sources may miss rows that move into the match. "
            "Give an explicit region (ra, dec, radius_deg) wide enough for the motion, "
            f"or store a local copy first (xmatcher sync {src.name})."
        )


def _cap_area(radius_deg: float) -> float:
    return 2.0 * math.pi * (1.0 - math.cos(math.radians(min(radius_deg, 180.0))))


def _remote_regions(
    ra: np.ndarray, dec: np.ndarray, radius_arcsec: float
) -> list[tuple[float, float, float]]:
    """Cones ``(ra, dec, radius_deg)`` covering every local source plus the match radius.

    One bounding cone, or up to :data:`_MAX_REMOTE_CONES` cones around
    groups of sources: the cells of a 3-D grid on the unit sphere, refined
    (cell size halved) as long as each refinement halves the area to
    download. A sparse all-sky target list no longer downloads the whole sky,
    and a few compact groups take one query each.
    """
    halo = radius_arcsec / 3600.0 + 2.0 * _CONE_PAD_DEG

    def cone(rows: np.ndarray) -> tuple[float, float, float]:
        extent = sky_extent(ra[rows], dec[rows])
        assert extent is not None
        return (
            extent["ra_center_deg"],
            extent["dec_center_deg"],
            min(180.0, extent["radius_deg"] + halo),
        )

    best = [cone(np.arange(ra.size))]
    if best[0][2] <= _SHARD_ABOVE_DEG:
        return best
    best_area = _cap_area(best[0][2])
    phi, theta = np.radians(ra), np.radians(dec)
    xyz = np.stack(
        [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)], axis=1
    )
    for step in 2.0 ** -np.arange(-1, 12):
        _, groups = np.unique(np.floor(xyz / step).astype(np.int64), axis=0, return_inverse=True)
        n_groups = int(groups.max()) + 1
        if n_groups > _MAX_REMOTE_CONES:
            break
        cones = [cone(np.flatnonzero(groups == g)) for g in range(n_groups)]
        area = sum(_cap_area(r) for _, _, r in cones)
        if area < 0.5 * best_area:
            best, best_area = cones, area
        elif len(best) > 1:
            break
    return best


def _in_cone(
    df: pl.DataFrame, src: CatalogueSource, region: tuple[float, float, float], pad: float
):
    """Rows of ``df`` within ``region``'s radius minus ``pad`` (boolean array)."""
    ra0, dec0, radius = (math.radians(v) for v in region)
    ra = np.radians(df[src.ra_column].cast(pl.Float64).to_numpy())
    dec = np.radians(df[src.dec_column].cast(pl.Float64).to_numpy())
    # Haversine: accurate at the small separations near a cone's edge.
    h = (
        np.sin((dec - dec0) / 2.0) ** 2
        + np.cos(dec) * math.cos(dec0) * np.sin((ra - ra0) / 2.0) ** 2
    )
    sep = 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    return sep <= radius - math.radians(pad)


def _merge_cones(
    parts: list[pl.DataFrame], src: CatalogueSource, regions: list[tuple[float, float, float]]
) -> pl.DataFrame:
    """One copy of every row: each row belongs to the first cone whose core holds it."""
    kept = []
    for k, (part, region) in enumerate(zip(parts, regions, strict=True)):
        keep = _in_cone(part, src, region, _CONE_PAD_DEG)
        for earlier in regions[:k]:
            keep &= ~_in_cone(part, src, earlier, _CONE_PAD_DEG)
        kept.append(part.filter(pl.Series(keep)))
    return pl.concat(kept, how="vertical_relaxed")


# Joins that keep rows without a catalogue-1 match, whose catalogue-1
# position is therefore null.
_FULL_OUTER_JOINS = frozenset({"1or2", "all"})
_JOINS_WITH_RIGHT_ONLY_ROWS = _FULL_OUTER_JOINS | {"all2", "2not1"}


def _project(
    lf: pl.LazyFrame,
    src: CatalogueSource,
    columns: list[str] | None,
    spec: MatchSpec,
    *,
    side: int,
    keep: Iterable[str] = (),
) -> pl.LazyFrame:
    """Select the requested ``columns`` and every column the match reads.

    The selection is lazy, so a Parquet or CSV scan reads only those columns.
    Requested names absent from the data are an error.
    """
    if not columns:
        return lf
    names = lf.collect_schema().names()
    missing = [name for name in columns if name not in names]
    if missing:
        raise InputError(
            f"columns_{side + 1} names columns not in '{src.name}': {', '.join(missing)}",
            source=src.name,
        )
    wanted = {*columns, *match_columns(src, spec, side=side), *keep}
    if spec.pm_prior_magnitude_column:
        wanted.add(spec.pm_prior_magnitude_column)
    return lf.select([name for name in names if name in wanted])


def _position_columns(src: CatalogueSource) -> tuple[str, str]:
    """The RA/Dec column names of ``src``'s rows.

    A local HATS tree resolves without explicit column names; its properties
    (``hats_col_ra``/``hats_col_dec``) name them.
    """
    if src.ra_column and src.dec_column:
        return src.ra_column, src.dec_column
    if src.access_method == "hats":
        try:
            from .hats_native import _hats_root, _ra_dec_columns  # noqa: PLC0415

            return _ra_dec_columns(src, _hats_root(src))
        except (CrossMatchError, OSError):
            pass
    return src.ra_column or "ra", src.dec_column or "dec"


def _is_hats_output(output_file: str | Path) -> bool:
    return Path(str(output_file).rstrip("/")).suffix.lower() == ".hats"


def _joined_column_name(
    schema_names: set[str],
    original: str,
    suffix: str,
    added: set[str] | None = None,
) -> str | None:
    """Resolve a right-hand catalogue's column name inside a chained result.

    ``_rename_right`` suffixes *only* the columns that collide with the
    accumulator's, so a survey whose coordinate columns are named differently
    from the first catalogue's keeps its own name (``RAJ2000``, ``ra_icrs``,
    …).  Chained matching has to look up the name the result actually carries
    instead of assuming ``f"{first_catalogue_name}{suffix}"``.

    ``added`` (the names the last match step contributed) is the unambiguous
    source when the pre-step schema is known; otherwise the suffixed name is
    preferred and the plain name is the fallback.
    """
    suffixed = f"{original}{suffix}"
    repeated = f"{suffixed}{suffix}"
    if added:
        if original in added:
            return original
        candidates = [name for name in added if name == suffixed or name.startswith(repeated)]
        if candidates:
            return min(candidates, key=len)
    if suffixed in schema_names:
        return suffixed
    repeated_names = sorted(name for name in schema_names if name.startswith(repeated))
    if repeated_names:
        return repeated_names[0]
    if original in schema_names:
        return original
    return None


def _angsep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle separation in degrees."""
    d1, d2 = np.radians((dec1, dec2))
    h = (
        np.sin(np.radians(dec1 - dec2) / 2.0) ** 2
        + np.cos(d1) * np.cos(d2) * np.sin(np.radians(ra1 - ra2) / 2.0) ** 2
    )
    return float(np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))))


def _cone_filter_frame(
    frame: pl.DataFrame,
    ra_col: str,
    dec_col: str,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
) -> pl.DataFrame:
    """Keep rows within ``radius_deg`` of the cone centre (vectorised polars).

    The pixel-level cone test in :func:`_try_mirrored_cone` is deliberately
    over-inclusive; this exact radial filter runs over the concatenated
    partitions (with a tiny float epsilon).
    """
    dec_r = np.radians(dec_deg)
    dec_expr = pl.col(dec_col).cast(pl.Float64)
    ra_expr = pl.col(ra_col).cast(pl.Float64)
    haversine = ((dec_expr - dec_deg).radians() / 2.0).sin().pow(
        2
    ) + dec_expr.radians().cos() * np.cos(dec_r) * ((ra_expr - ra_deg).radians() / 2.0).sin().pow(2)
    dist = 2.0 * haversine.clip(0.0, 1.0).sqrt().arcsin()
    return frame.filter(dist <= np.nextafter(np.radians(radius_deg), np.inf))


def _try_mirrored_cone(
    src: CatalogueSource,
    columns: list[str] | None,
    ra: float,
    dec: float,
    radius_deg: float,
) -> pl.DataFrame | None:
    """Serve a cone download from the mirrored HATS cache copy, when present.

    Returns a DataFrame when a mirror exists, is on local storage, and holds
    every requested column; ``None`` falls back to the live remote (no
    mirror, missing columns — e.g. target-epoch motion columns — or an
    unreadable local copy).  When ``columns`` is ``None`` (plain sky match,
    TAP ``SELECT *``) the mirror's own column set is served.
    """
    if src.access_method not in ("tap", "hats"):
        return None
    try:
        from .mirror import locate_mirrored
        from .storage import default_cache_root

        root, rel = locate_mirrored(src, cache_root=default_cache_root())
    except CrossMatchError:
        return None  # not mirrored yet — plain remote download
    if str(root).startswith("vos:") or not Path(root).is_dir():
        return None  # vos: roots need staging; the ray-union engine owns those
    try:
        from .hats_native import _ra_dec_columns, _read_properties, list_hats_pixels
        from .ray_union import _pixel_center_deg, _pixel_diagonal_deg

        hats_dir = Path(root) / rel
        partitions = list_hats_pixels(hats_dir)
        if not partitions:
            return None
        schema: set | None = None
        first_files: list[Path] | None = None
        for _order, _pix, part_path in partitions:
            files = [part_path] if part_path.is_file() else sorted(part_path.glob("*.parquet"))
            if files:
                schema = set(pl.scan_parquet(files[0]).collect_schema().names())
                first_files = files
                break
        if schema is None or first_files is None:
            return None
        want = set(columns) if columns else schema
        if not want.issubset(schema):
            return None
        ra_col, dec_col = _ra_dec_columns(src, hats_dir)
        if ra_col not in schema or dec_col not in schema:
            return None
        ring_ordering = _read_properties(hats_dir).get("hats_ordering", "NESTED").upper() == "RING"
        lazy_parts: list[pl.LazyFrame] = []
        for order, pix, part_path in partitions:
            if ring_ordering:
                from .ray_union import _cdshealpix

                pix = int(_cdshealpix().from_ring(np.asarray([pix], dtype=np.uint64), order)[0])
            cen_ra, cen_dec = _pixel_center_deg(order, pix)
            if _angsep_deg(cen_ra, cen_dec, ra, dec) > radius_deg + _pixel_diagonal_deg(order, pix):
                continue
            if part_path.is_file():
                lazy_parts.append(pl.scan_parquet(part_path))
            else:
                files = sorted(part_path.glob("*.parquet"))
                if files:
                    lazy_parts.append(pl.scan_parquet(files))
        if not lazy_parts:
            return pl.scan_parquet(first_files).head(0).collect()
        frame = pl.concat(lazy_parts, how="vertical").collect()
        out = _cone_filter_frame(frame, ra_col, dec_col, ra, dec, radius_deg)
        logger.info(
            "served cone for '%s' from the mirrored HATS cache (%d rows)", src.name, out.height
        )
        return out
    except Exception as exc:  # corrupted/incomplete cache -> live remote
        logger.warning(
            "mirrored HATS copy of '%s' unreadable (%s); falling back to the remote",
            src.name,
            exc,
        )
        return None


class CrossMatch:
    """Configuration holder and crossmatch entry point."""

    def __init__(
        self,
        config_file: str | Path | None = None,
        *,
        stilts_cmd_base: str | None = None,
        java_opts: str | None = None,
        tmpdir: str | None = None,
        endpoint: str | None = None,
    ):
        """Load ``config_file`` (default: bundled ``xmatcher.yaml`` plus the user overlay).

        ``stilts_cmd_base``, ``java_opts`` and ``tmpdir`` override the
        ``stilts_config`` block; ``endpoint`` is the default TAP endpoint for
        ad-hoc table ids that name none.
        """
        self._explicit_config = config_file is not None
        if config_file is None:
            if DEFAULT_CONFIG_PATH is None:
                raise ConfigError("No xmatcher.yaml found; pass config_file explicitly.")
            self.config_file = DEFAULT_CONFIG_PATH
        else:
            self.config_file = Path(config_file)
            if not self.config_file.is_file():
                raise ConfigError(f"Config file not found: {self.config_file}")

        self.config = self._load_config()
        self.archives_config = self.config.get("archives", {})
        self.catalogues_config = self.config.get("catalogues", {})
        self.aliases_config = self.config.get("catalogue_aliases", {})
        self.stilts_config = self.config.get("stilts_config", {})

        self.stilts_cmd_base = stilts_cmd_base or self.stilts_config.get("stilts_cmd_base")
        self.stilts_java_opts = java_opts or self.stilts_config.get("java_opts")
        self.stilts_tmpdir = tmpdir or self.stilts_config.get("tmpdir")
        self.default_endpoint = endpoint

        self.auth_config = auth.load_auth_config()
        self.last_spill_stats: dict[str, int] | None = None
        self.last_ray_union_plan: Any = None
        self.last_ray_anchor_plan: Any = None
        self._validate_config()
        # Community roots configured here are protected for the whole process,
        # so a storage opened anywhere below refuses to write into them.
        from .storage import community_roots, register_read_only_roots

        register_read_only_roots(community_roots(self._cache_cfg()))
        logger.info("CrossMatch initialised from %s", self.config_file)

    def close(self) -> None:
        """Close the archive sessions' pooled connections."""
        self.auth_config.close()

    def __enter__(self) -> "CrossMatch":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _cache_cfg(self) -> dict[str, Any]:
        cfg = self.config.get("cache", {}) if isinstance(self.config, dict) else {}
        return cfg if isinstance(cfg, dict) else {}

    # ------------------------------------------------------------------ config
    def _load_config(self) -> dict[str, Any]:
        if self._explicit_config:
            config, path = load_merged_config(
                config_file=self.config_file, include_user_overlay=False
            )
            self.config_file = path
            return config
        config, path = load_merged_config(include_user_overlay=True)
        self.config_file = path
        return config

    def _validate_config(self) -> None:
        if not isinstance(self.config, dict):
            raise ConfigError("Configuration must be a mapping.")
        for key in ("archives", "catalogues"):
            if key not in self.config:
                raise ConfigError(f"Missing required top-level key: '{key}'")
            if not isinstance(self.config[key], dict):
                raise ConfigError(f"Top-level key '{key}' must be a mapping.")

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
    def resolve_source(self, value: FrameInput, overrides: dict[str, Any]) -> CatalogueSource:
        """Build a CatalogueSource from a path/name/frame plus per-side overrides.

        Unknown strings that look like TAP/VizieR table ids (e.g. ``II/349/ps1``
        or ``ls_dr10.tractor``) are resolved on the fly via TAP_SCHEMA when an
        endpoint can be guessed or is passed as ``overrides['endpoint']`` /
        ``CrossMatch(endpoint=…)``.
        """
        if isinstance(value, (pl.DataFrame, pl.LazyFrame)):
            lf = value.lazy() if isinstance(value, pl.DataFrame) else value
            return self._local_source("frame", lf=lf, overrides=overrides)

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
                raise InputError(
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
            path.suffix.lower() in io_utils.SUPPORTED_SUFFIXES
        ):
            # Clearly a path: catalogue-name suggestions would only mislead.
            raise InputError(f"No such file or directory: '{text}'")

        # Prefer a configured catalogue when the user pastes an ACCESS id from
        # `xmatcher list` (e.g. II/349/ps1 → ps1), before falling back to ad-hoc TAP.
        by_access = self.find_catalogue_by_access_id(text)
        if by_access is not None:
            return self._remote_source(self.get_catalogue_config(by_access), overrides)

        if looks_like_table_id(text):
            # An explicit endpoint wins over the table-id heuristic (VizieR
            # slash vs schema.table); ``tap:<endpoint>/<table>`` scopes an
            # endpoint to one operand.
            endpoint: str | None = (
                overrides.get("endpoint") or guess_endpoint(text) or self.default_endpoint
            )
            if endpoint:
                return self.source_from_table_id(text, endpoint=endpoint, overrides=overrides)

        # Defer the "did you mean?" rendering to the CLI: the exception
        # carries `.source` so callers can decide how loudly to hint.
        raise InputError(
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
        if archive_name not in self.archives_config:
            # Synthesize a minimal archive so _remote_source can pick up tap URL.
            name, entry = catalogue_entry_from_schema(
                table_id,
                schema,
                archive=archive_name,
                service_id=service_id,
            )
            cfg = {
                **entry,
                "access_method": "tap",
                "access_url": tap_url,
                "_catalogue_name": name,
                "_archive_name": archive_name,
            }
            return self._remote_source(cfg, overrides)

        name, entry = catalogue_entry_from_schema(
            table_id,
            schema,
            archive=archive_name,
            service_id=service_id,
        )
        # Merge archive service fields the same way as configured catalogues.
        service = self.archives_config[archive_name].get(service_id, {})
        cfg = dict(service) if isinstance(service, dict) else {}
        cfg.update(entry)
        cfg["_catalogue_name"] = name
        cfg["_archive_name"] = archive_name
        return self._remote_source(cfg, overrides)

    def _local_source(self, name, *, path=None, lf=None, overrides) -> CatalogueSource:
        src = CatalogueSource(
            name=name, is_local=True, path=path, _frame=lf, **_source_metadata(overrides)
        )
        # Apply explicit overrides first; fall back to auto-detection. Note that
        # we no longer raise on missing RA/Dec here so ``id_join`` flows can
        # operate on tables without spatial columns; the hard error is now
        # emitted from :func:`xmatcher.matchers.sky_match`.
        if src.ra_column is None or src.dec_column is None:
            try:
                detected_ra, detected_dec = find_coord_columns(src.columns())
            except Exception:
                detected_ra, detected_dec = None, None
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
        return self._remote_source(self.get_catalogue_config(resolved), {})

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
        src = CatalogueSource(
            name=cfg["_catalogue_name"],
            is_local=False,
            ra_column=overrides.get("ra_column") or cfg.get("ra_column"),
            dec_column=overrides.get("dec_column") or cfg.get("dec_column"),
            id_column=overrides.get("id_column") or cfg.get("id_column"),
            release_namespace=overrides.get("release_namespace", cfg.get("release_namespace")),
            release_metadata=overrides.get("release_metadata", cfg.get("release_metadata", {})),
            photometry=overrides.get("photometry", cfg.get("photometry", [])),
            property_evidence=overrides.get("property_evidence", cfg.get("property_evidence", [])),
            frame=overrides.get("frame", cfg.get("frame", "icrs")),
            ra_err_column=overrides.get("ra_err_column") or cfg.get("ra_err_column"),
            dec_err_column=overrides.get("dec_err_column") or cfg.get("dec_err_column"),
            corr_column=overrides.get("corr_column") or cfg.get("corr_column"),
            astrometric_covariance_columns=overrides.get("astrometric_covariance_columns")
            or cfg.get("astrometric_covariance_columns"),
            pos_err_units=overrides.get("pos_err_units") or cfg.get("pos_err_units", "arcsec"),
            default_pos_error_arcsec=overrides.get(
                "default_pos_error_arcsec", cfg.get("default_pos_error_arcsec")
            ),
            epoch=overrides.get("epoch") if "epoch" in overrides else cfg.get("epoch"),
            epoch_column=overrides.get("epoch_column") or cfg.get("epoch_column"),
            # A user's epoch column is in Julian years unless they say otherwise;
            # the registry's unit describes only the registry's own column.
            epoch_unit=overrides.get("epoch_unit")
            or (
                cfg.get("epoch_unit", "jyear")
                if overrides.get("epoch_column") in (None, cfg.get("epoch_column"))
                else "jyear"
            ),
            observer=overrides.get("observer") or cfg.get("observer", "barycentric"),
            pm_ra_column=overrides.get("pm_ra_column") or cfg.get("pm_ra_column"),
            pm_dec_column=overrides.get("pm_dec_column") or cfg.get("pm_dec_column"),
            parallax_column=overrides.get("parallax_column") or cfg.get("parallax_column"),
            radial_velocity_column=overrides.get("radial_velocity_column")
            or cfg.get("radial_velocity_column"),
            access_method=access_method,
            archive=cfg.get("_archive_name"),
            access_identifier=access_identifier,
            tap_url=cfg.get("access_url") or cfg.get("tap_url"),
            default_columns=cfg.get("default_columns"),
        )
        raw_local = cfg.get("local_paths")
        if isinstance(raw_local, str):
            raw_local = [raw_local]
        src.local_paths = [str(p) for p in (raw_local or [])]
        if cfg.get("hats_nrows") is not None:
            src.expected_hats_nrows = int(cfg["hats_nrows"])
        if cfg.get("obs_collection") is not None:
            src.expected_obs_collection = str(cfg["obs_collection"])
        raw_fallbacks = cfg.get("fallback")
        if isinstance(raw_fallbacks, str):
            raw_fallbacks = [raw_fallbacks]
        src.fallbacks = [
            self._resolve_fallback(fb, primary_name=src.name, primary_access=src.access_method)
            for fb in (raw_fallbacks or [])
        ]
        return src

    def _hats_source(self, path: Path, overrides) -> CatalogueSource:
        from .community import assert_sync_complete  # noqa: PLC0415

        assert_sync_complete(path)
        return CatalogueSource(
            name=path.name,
            is_local=False,
            access_method="hats",
            access_identifier=str(path),
            path=path,
            **_source_metadata(overrides),
        )

    # --------------------------------------------------------------- execution
    def crossmatch(
        self,
        catalogue_1_input: FrameInput,
        catalogue_2_input: FrameInput,
        output_file: str | Path | None = None,
        *,
        lazy: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        **params,
    ) -> pl.DataFrame | pl.LazyFrame | None:
        """Run a two-catalogue crossmatch.

        For typed request objects see :meth:`crossmatch_request` with
        :class:`~xmatcher.request.MatchRequest`.

        ``progress_cb``, when supplied, is forwarded to :meth:`_download_remote`
        so the CLI can render a spinner during TAP/CDS downloads.
        """
        check_match_params(params, method="crossmatch", n_catalogues=2)
        engine_choice = (params.get("engine") or "auto").lower()
        if params.get("anchor_partitions") and engine_choice != "ray-anchor":
            raise CrossMatchError("anchor_partitions applies only to engine='ray-anchor'.")
        if engine_choice == "ray-union":
            # the distributed N-way join *is* the union engine: two inputs go
            # through the same full-outer-join pipeline as any N
            return self.union_match(
                [catalogue_1_input, catalogue_2_input],
                output_file=output_file,
                lazy=lazy,
                progress_cb=progress_cb,
                **params,
            )
        if engine_choice == "ray-anchor":
            self.anchor_match(
                [catalogue_1_input, catalogue_2_input],
                output_file=output_file,
                lazy=lazy,
                progress_cb=progress_cb,
                **params,
            )
            return None
        req = MatchRequest._from_checked_params(
            catalogue_1_input,
            catalogue_2_input,
            output_file=output_file,
            lazy=lazy,
            **params,
        )
        hats_threshold = params.pop("hats_threshold", 100_000)
        return self.crossmatch_request(req, hats_threshold=hats_threshold, progress_cb=progress_cb)

    def crossmatch_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        lazy: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | pl.LazyFrame | None:
        """Run an N-catalogue crossmatch using sequential pairwise matching.

        Catalogue 1 and 2 are matched first; the result is then matched against
        catalogue 3, then catalogue 4, and so on.  All pairwise steps share the
        same ``MatchSpec`` derived from ``**params``.

        The first catalogue's RA/Dec columns are used as the spatial reference
        throughout the chain.  Column-name collisions on each successive right
        side are disambiguated with ``_2``, ``_3``, … suffixes.

        A remote first catalogue is downloaded over ``ra``, ``dec`` and
        ``radius_deg`` from ``params``; later remote catalogues are downloaded
        around the first catalogue's sources, or over that region when given.
        """
        check_match_params(params, method="crossmatch_multi", n_catalogues=len(catalogues))
        return self._multi_match_impl(
            catalogues, output_file, lazy, progress_cb=progress_cb, **params
        )

    def union_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        lazy: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | pl.LazyFrame | None:
        """Build a master union catalogue via sequential full outer joins.

        Every catalogue's measurements are preserved — unmatched sources from
        any catalogue appear in the output with nulls for the other catalogues'
        columns. This is the core primitive for building a "gigantic union
        catalogue of all measurements of all sources on the sky."

        Unlike :meth:`crossmatch_multi` (which defaults to inner joins and
        progressively filters), this method uses ``join_type="1or2"`` (full
        outer) at every step, so rows from *every* catalogue survive even if
        they have no positional counterpart in any other catalogue.

        A ``_src_cats`` column is added identifying which catalogue(s)
        contributed to each row (a bitmask string like ``"1+2"``, ``"1+2+3"``,
        ``"3"`` for unmatched).  A ``sep_arcsec`` column holds the latest
        pairwise separation (or null for unmatched rows).

        Parameters
        ----------
        catalogues : list of FrameInput
            2+ catalogues (paths, names, or in-memory frames).
        output_file : str or Path, optional
            Stream final result to file.
        lazy : bool
            Return a ``LazyFrame`` instead of collecting.
        **params
            Same as :meth:`crossmatch` (``radius_arcsec``, ``matcher``,
            ``engine``, ``ra``/``dec``/``radius_deg``, …).

        Returns
        -------
        pl.DataFrame or pl.LazyFrame or None (when output_file is set)
            Master union catalogue with columns from all inputs plus
            ``_src_cats`` and ``sep_arcsec``.

        Examples
        --------
        >>> cm = CrossMatch()
        >>> master = cm.union_match(
        ...     ["gaia", "allwise_dl", "twomass.csv"],
        ...     ra=180, dec=-30, radius_deg=0.01, radius_arcsec=1.5,
        ... )
        >>> # Every row has: cat-1 cols (Gaia), cat-2 cols (_2 suffix),
        >>> # cat-3 cols (_3 suffix), _src_cats, sep_arcsec
        >>> print(master["_src_cats"].value_counts())

        Notes
        -----
        When every catalogue is a remote survey and no ``ra``/``dec``/
        ``radius_deg`` is given, :meth:`union_match` auto-routes to
        ``engine='ray-union'``: the full tables are mirrored and joined
        sky-wide (an ``output_file`` is required). A region or an explicit
        ``engine`` keeps the sequential in-process path.
        """
        check_match_params(params, method="union_match", n_catalogues=len(catalogues))
        union_params = dict(params)
        join_type = params.get("join_type")
        if join_type is not None and join_type not in _FULL_OUTER_JOINS:
            raise CrossMatchError("union_match supports full-outer join types '1or2'/'all' only.")
        union_params["join_type"] = join_type or "1or2"

        # Full-sky unions of N remote surveys: with no region the sequential
        # path has no local footprint to download around, so route all-remote
        # union requests to the distributed engine — it mirrors full tables
        # and needs no position. An explicit engine or any region keeps the
        # sequential in-process path.
        engine_choice = str(params.get("engine") or "auto").lower()
        region_given = any(params.get(key) is not None for key in ("ra", "dec", "radius_deg"))
        if engine_choice == "auto" and len(catalogues) >= 2 and not region_given:
            try:
                all_remote = True
                for i, cat in enumerate(catalogues, start=1):
                    source = self.resolve_source(cat, _side_overrides(params, i))
                    if source.is_local or (
                        source.access_method == "hats"
                        and not is_remote_hats_uri(source.access_identifier)
                    ):
                        all_remote = False
                        break
            except CrossMatchError:
                all_remote = False
            if all_remote:
                if output_file is None:
                    raise CrossMatchError(
                        "Full-sky unions of remote surveys write the joined HATS catalogue "
                        "to disk; pass -o/--output <out>.hats and xmatcher will auto-route "
                        "to engine='ray-union'."
                    )
                logger.info(
                    "auto-routed %d remote surveys to engine='ray-union' "
                    "(no region given; full-sky union)",
                    len(catalogues),
                )
                union_params["engine"] = "ray-union"
        return self._multi_match_impl(
            catalogues,
            output_file,
            lazy,
            progress_cb=progress_cb,
            union_match=True,
            **union_params,
        )

    def anchor_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        lazy: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None:
        """Gaia-anchored master catalogue: one row per anchor source.

        The first catalogue is the anchor (typically Gaia DR3); every later
        catalogue contributes its best counterpart and an ambiguity block
        (``sep_arcsec``, ``sep_second``, ``n_within``, ``crowded``,
        ``pm_warn``, ``quality``).  Anchor rows are never dropped.

        This is a distributed HATS pipeline: inputs are mirrored on demand and
        the output is a HATS directory.  It requires an output path.
        """
        check_match_params(params, method="anchor_match", n_catalogues=len(catalogues))
        if lazy:
            raise CrossMatchError(
                "engine='ray-anchor' writes a HATS tree; lazy output is unsupported."
            )
        self._multi_match_impl(
            catalogues,
            output_file,
            False,
            progress_cb=progress_cb,
            anchor_match=True,
            **params,
        )

    def fof_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        radius_arcsec: float = 1.0,
        hats_threshold: int = 100_000,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Friends-of-Friends transitive closure across all catalogues.

        Matches every pair of catalogues,
        then applies transitive closure: if source A matches B and B matches
        C (in different catalogues), {A, B, C} becomes a single **bundle** —
        one row in the output representing one physical object.

        Unlike :meth:`crossmatch_multi` (which chains pairwise inner joins
        and progressively filters) and :meth:`union_match` (which builds a
        giant table via outer joins), FoF builds a graph from all pairwise
        matches and collapses each connected component into one merged row.

        Parameters
        ----------
        catalogues : list of FrameInput
            2+ catalogues (paths, names, or in-memory frames).  Catalogue 1
            selects the components retained in the output; each retained
            component contains at least one catalogue-1 source.
        output_file : str or Path, optional
            Write result to file.
        radius_arcsec : float
            Search radius for pairwise spatial matching.
        hats_threshold : int
            Max rows per HEALPix pixel for .hats output.
        **params
            Passed through to :meth:`resolve_source` and per-pair matching
            (``engine``, ``ra``, ``dec``, ``radius_deg``, …).

        Returns
        -------
        pl.DataFrame or None
            One row per connected component (bundle).  Columns:

            * ``bundle_id`` — unique integer per bundle.
            * ``n_cats`` — how many catalogues contributed to this bundle.
            * ``_src_cats`` — e.g. ``"1+2+3"``.
            * Data columns of the first primary row in the bundle, unchanged.
            * Columns from other catalogues (collisions suffixed ``_<k>``):
              float columns are NaN-ignoring means, the catalogue's RA/Dec
              pair is a unit-vector mean, and every other column (integer
              IDs, strings, booleans) is the first member's value with its
              original dtype.
        """
        check_match_params(params, method="fof_match", n_catalogues=len(catalogues))
        if params.get("find") not in (None, "all"):
            raise CrossMatchError(
                f"fof_match links every pair within the radius; find={params['find']!r} "
                "does not apply."
            )
        if len(catalogues) < 2:
            raise CrossMatchError(
                "fof_match requires at least 2 catalogues, got %d" % len(catalogues),
            )

        # Resolve all sources (reuse shared multi-match plumbing).
        req = MatchRequest._from_checked_params(
            catalogues[0],
            catalogues[1],
            output_file=None,
            lazy=True,
            radius_arcsec=radius_arcsec,
            find="all",  # FoF needs ALL candidates
            **{k: v for k, v in params.items() if k != "find"},
        )

        sources: list[CatalogueSource] = []
        sources.append(self.resolve_source(req.cat1, req.side1.as_dict()))
        sources.append(self.resolve_source(req.cat2, req.side2.as_dict()))
        for i, cat_input in enumerate(catalogues[2:], start=3):
            sources.append(self.resolve_source(cat_input, _side_overrides(params, i)))

        _validate_coordinate_frames(
            sources, target_epoch=req.spec.target_epoch, id_join=req.id_join
        )

        first_src = sources[0]
        n_total = len(sources)

        # Ensure first source is local.
        if not first_src.is_local and first_src.access_method in ("tap", "cds_xmatch"):
            downloaded = self._download_remote(first_src, req, prefix="1", progress_cb=progress_cb)
            first_src = first_src.with_frame(downloaded.lazy())
            sources[0] = first_src
        elif first_src.access_method == "hats" and not first_src.is_local:
            from . import hats_native

            first_src = first_src.with_frame(hats_native.load_hats_all(first_src).lazy())
            sources[0] = first_src

        # Download or load remaining sources.
        for i, src in enumerate(sources):
            if i == 0:
                continue
            if src.access_method == "hats" and not src.is_local:
                from . import hats_native

                sources[i] = src.with_frame(hats_native.load_hats_all(src).lazy())
                continue
            if src.is_local:
                continue
            downloaded = self._download_remote(
                src,
                req,
                prefix=str(i + 1),
                region_from=first_src.lazy(),
                local=first_src,
                progress_cb=progress_cb,
            )
            sources[i] = src.with_frame(downloaded.lazy())

        frames = [s.lazy().collect() for s in sources]
        orig_cols = [list(f.columns) for f in frames]
        if req.spec.target_epoch is not None:
            from . import matchers as _matchers

            target_ep = float(req.spec.target_epoch)
            empty_src = CatalogueSource(
                name="_empty", is_local=True, ra_column="_ra", dec_column="_dec"
            )
            empty_df = pl.DataFrame(
                {"_ra": pl.Series([], dtype=pl.Float64), "_dec": pl.Series([], dtype=pl.Float64)}
            )
            for i in range(n_total):
                if req.spec.matcher == "skyerr":
                    from .out_of_core import _align_epoch, _validate_sigma

                    frames[i] = _align_epoch(
                        frames[i].lazy(),
                        sources[i],
                        target_ep,
                        propagate_covariance=True,
                        pm_prior=req.spec.pm_prior,
                        magnitude_column=req.spec.pm_prior_magnitude_column,
                    ).collect()
                    _validate_sigma(frames[i].lazy(), _matchers._EPOCH_SIGMA, sources[i])
                else:
                    frames[i], _ = _matchers._apply_proper_motion(
                        frames[i],
                        empty_df,
                        sources[i],
                        empty_src,
                        target_ep,
                        propagate_covariance=req.spec.matcher == "skyellipse",
                        fallback_policy=req.spec.fallback_policy,
                        pm_prior=req.spec.pm_prior,
                    )
                    if req.spec.pm_prior:
                        frames[i], _, sources[i], _ = _matchers._apply_pm_drift_prior(
                            sources[i],
                            empty_src,
                            frames[i],
                            empty_df,
                            target_ep,
                            magnitude_column=req.spec.pm_prior_magnitude_column,
                        )

        for frame, source in zip(frames, sources, strict=True):
            require_finite_coordinates(
                frame[source.ra_column or "ra"].to_numpy(),
                frame[source.dec_column or "dec"].to_numpy(),
                label=f"catalogue '{source.name}'",
            )
        # --- All cross-catalogue edges -----------------------------------
        # Node IDs: [0..N0) for cat0, [N0..N0+N1) for cat1, etc.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        offsets = [0]
        for f in frames:
            offsets.append(offsets[-1] + f.height)
        total_nodes = offsets[-1]

        # All cross-catalogue edges are needed for genuine transitive closure.
        p_ra_col = sources[0].ra_column or "ra"
        p_dec_col = sources[0].dec_column or "dec"

        engine_choice = (req.engine or "auto").lower()
        edge_from: list[np.ndarray] = []
        edge_to: list[np.ndarray] = []
        for i in range(n_total - 1):
            for j in range(i + 1, n_total):
                if frames[i].height == 0 or frames[j].height == 0:
                    continue
                if engine_choice == "ray":
                    from .ray_engine import ray_zone_match

                    l_idx, r_idx, _ = ray_zone_match(
                        frames[i],
                        frames[j],
                        sources[i],
                        sources[j],
                        replace(req.spec, find="all"),
                    )
                else:
                    from . import matchers as _matchers

                    l_idx, r_idx, _ = _matchers._local_match(
                        frames[i],
                        frames[j],
                        sources[i],
                        sources[j],
                        replace(req.spec, find="all"),
                    )
                edge_from.append(offsets[i] + np.asarray(l_idx, dtype=np.int64))
                edge_to.append(offsets[j] + np.asarray(r_idx, dtype=np.int64))

        frames = [f.select(cols) for f, cols in zip(frames, orig_cols, strict=True)]

        rows_from = np.concatenate(edge_from) if edge_from else np.zeros(0, dtype=np.int64)
        rows_to = np.concatenate(edge_to) if edge_to else np.zeros(0, dtype=np.int64)
        logger.info(
            "FoF: %d edges across %d catalogues (%d total nodes).",
            rows_from.size,
            n_total,
            total_nodes,
        )

        # --- Connected components ------------------------------------------
        # Labels are assigned in order of each component's lowest node, so the
        # bundle_id of a component is fixed by its first primary row.
        graph = coo_matrix(
            (np.ones(rows_from.size, dtype=np.int8), (rows_from, rows_to)),
            shape=(total_nodes, total_nodes),
        )
        n_components, component = connected_components(graph, directed=False)
        logger.info("FoF: %d connected components (bundles).", n_components)

        # --- Build output: one row per bundle ------------------------------
        # Columns keep their catalogue dtypes: integer, string and other
        # non-float columns take the first contributing row (an averaged or
        # float64-cast int64 ID such as a Gaia source_id would be corrupted);
        # float columns are NaN-ignoring means, and each catalogue's RA/Dec
        # pair is a unit-vector mean so bundles across RA=0/360 stay put.
        bundle = "_xmatcher_fof_bundle"
        primary = frames[0].with_columns(
            pl.Series(bundle, component[offsets[0] : offsets[1]], dtype=pl.Int64)
        )
        result = (
            primary.group_by(bundle, maintain_order=True)
            .agg(pl.all().first())
            .with_columns(pl.lit("1").alias("_src_cats"), pl.lit(1, dtype=pl.Int64).alias("n_cats"))
        )

        taken = set(frames[0].columns) | {"bundle_id", "n_cats", "_src_cats", bundle}
        for j in range(1, n_total):
            source = sources[j]
            renames: dict[str, str] = {}
            for column in frames[j].columns:
                name = column
                while name in taken:
                    name += f"_{j + 1}"
                renames[column] = name
                taken.add(name)
            members = frames[j].with_columns(
                pl.Series(bundle, component[offsets[j] : offsets[j + 1]], dtype=pl.Int64)
            )
            coords = {source.ra_column or "ra", source.dec_column or "dec"}
            if not coords <= set(members.columns):
                coords = set()
            aggregations = []
            for column, dtype in frames[j].schema.items():
                if column in coords:
                    continue
                expr = pl.col(column)
                if dtype.is_float():
                    expr = expr.fill_nan(None).mean().cast(dtype)
                else:
                    expr = expr.first()
                aggregations.append(expr.alias(renames[column]))
            if coords:
                ra_name, dec_name = source.ra_column or "ra", source.dec_column or "dec"
                ra_rad = pl.col(ra_name).cast(pl.Float64).radians()
                dec_rad = pl.col(dec_name).cast(pl.Float64).radians()
                aggregations.extend(
                    (
                        (dec_rad.cos() * ra_rad.cos()).mean().alias("_xmatcher_fof_x"),
                        (dec_rad.cos() * ra_rad.sin()).mean().alias("_xmatcher_fof_y"),
                        dec_rad.sin().mean().alias("_xmatcher_fof_z"),
                    )
                )
            grouped = members.group_by(bundle, maintain_order=True).agg(aggregations)
            if coords:
                ra_dtype = frames[j].schema[ra_name]
                dec_dtype = frames[j].schema[dec_name]
                ra_out = (
                    pl.arctan2(pl.col("_xmatcher_fof_y"), pl.col("_xmatcher_fof_x")).degrees()
                    % 360.0
                )
                dec_out = pl.arctan2(
                    pl.col("_xmatcher_fof_z"),
                    (pl.col("_xmatcher_fof_x") ** 2 + pl.col("_xmatcher_fof_y") ** 2).sqrt(),
                ).degrees()
                grouped = grouped.with_columns(
                    ra_out.cast(ra_dtype).alias(renames[ra_name]),
                    dec_out.cast(dec_dtype).alias(renames[dec_name]),
                ).drop("_xmatcher_fof_x", "_xmatcher_fof_y", "_xmatcher_fof_z")
            grouped = grouped.select(bundle, *(renames[c] for c in frames[j].columns))
            joined = result.join(
                grouped.with_columns(pl.lit(True).alias("_xmatcher_fof_present")),
                on=bundle,
                how="left",
            )
            present = pl.col("_xmatcher_fof_present").fill_null(False)
            result = joined.with_columns(
                pl.when(present)
                .then(pl.col("_src_cats") + f"+{j + 1}")
                .otherwise(pl.col("_src_cats"))
                .alias("_src_cats"),
                (pl.col("n_cats") + present.cast(pl.Int64)).alias("n_cats"),
            ).drop("_xmatcher_fof_present")

        result = (
            result.sort(bundle)
            .rename({bundle: "bundle_id"})
            .select(
                "bundle_id", "n_cats", "_src_cats", pl.exclude("bundle_id", "n_cats", "_src_cats")
            )
        )

        if output_file:
            io_utils.write_frame(
                result,
                output_file,
                ra_column=p_ra_col,
                dec_column=p_dec_col,
                hats_threshold=hats_threshold,
            )
            return None
        return result

    # ------------------------------------------------------------------ #
    # Shared multi-catalogue implementation (crossmatch_multi + union_match).
    # ------------------------------------------------------------------ #
    def _ray_union_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None:
        """Distributed N-survey full-outer join via :mod:`xmatcher.ray_union`.

        Every input is mirrored into the cache first (:func:`.mirror.ensure_mirrored`),
        then the HATS-sharded Ray pipeline runs.  Writes the joined HATS catalogue
        at ``output_file`` and returns ``None`` (like every other output-file path
        in this module).  A ``vos:`` output is staged in a local directory (an
        existing remote tree is pulled back first, so resume/reruns continue) and
        uploaded on success.
        """
        if output_file is None:
            raise CrossMatchError("engine='ray-union' requires an output file (-o/--output .hats).")
        if params.get("find") not in (None, "all"):
            raise CrossMatchError(
                "engine='ray-union' enumerates counterpart combinations and does not "
                f"support --matches {params.get('find')}. Use --matches all or omit --matches."
            )
        unsupported = [
            key
            for key in (
                "id_join",
                "extra_distance_cols",
                "prior_columns",
                "probabilistic",
                "filter_expr",
                "columns_1",
                "columns_2",
                "memory_budget_bytes",
                "ra",
                "dec",
                "radius_deg",
                "region",
            )
            if params.get(key) is not None
            and params.get(key) is not False
            and params.get(key) != []
            and params.get(key) != {}
        ]
        if unsupported:
            raise CrossMatchError(
                "engine='ray-union' does not support "
                + ", ".join(unsupported)
                + "; use a pairwise or sequential engine for these options."
            )
        matcher = params.get("matcher") or "sky"
        if matcher not in ("sky", "skyerr", "skyellipse"):
            raise CrossMatchError(
                f"engine='ray-union' supports matcher in ('sky', 'skyerr', 'skyellipse'), got matcher='{matcher}'."
            )
        if params.get("pm_prior") and params.get("target_epoch") is None:
            raise CrossMatchError(
                "engine='ray-union' does not support missing-motion priors without target_epoch; "
                "set target_epoch or use the local candidate-release pipeline."
            )
        if params.get("target_epoch") is not None:
            pre_sources = [
                self.resolve_source(cat, _side_overrides(params, i))
                for i, cat in enumerate(catalogues, start=1)
            ]
            has_motion = any(
                (s.epoch is not None or s.epoch_column is not None)
                and ((s.pm_ra_column and s.pm_dec_column) or bool(params.get("pm_prior")))
                for s in pre_sources
            )
            if not has_motion:
                raise CrossMatchError(
                    "engine='ray-union' motion alignment requires source epoch and "
                    "proper-motion metadata (or pm_prior with epoch)."
                )
        join_type = params.get("join_type") or "1or2"
        if join_type not in _FULL_OUTER_JOINS:
            raise CrossMatchError(
                "engine='ray-union' supports full-outer join types '1or2'/'all' only; "
                f"got join_type='{join_type}'."
            )

        from . import ray_union
        from .mirror import ensure_mirrored, locate_mirrored
        from .storage import all_cache_roots, assert_headroom, assert_writable, community_roots

        cache_cfg = self._cache_cfg()
        roots = all_cache_roots(cache_cfg)
        read_roots = community_roots(cache_cfg)
        if params.get("cache_root"):
            # an explicit --cache-root wins the primary slot; configured
            # replicas still ride along as fallback copies.
            roots = [params["cache_root"], *(r for r in roots if r != params["cache_root"])]
        cache_root = roots[0]
        synclimit = params.get("synclimit")
        rate_limit = float(
            synclimit
            if synclimit is not None
            else (cache_cfg.get("rate_limit_rps") or DEFAULT_SYNC_RATE_LIMIT)
        )
        threads = params.get("threads")
        workers = int(threads if threads is not None else DEFAULT_SYNC_WORKERS)
        min_free = float(
            params.get("min_free_gb")
            or os.environ.get("XMATCHER_MIN_FREE_GB")
            or cache_cfg.get("min_free_gb")
            or DEFAULT_MIN_FREE_GB
        )
        # Fail-fast headroom: a multi-day run must not die at 95% into a full disk.
        assert_headroom(cache_root, min_free, f"cache root '{cache_root}'")
        # A vos: output has no POSIX path: the engine writes a local staging
        # dir (any existing remote tree is pulled back first, so resume and
        # reruns continue where they left off) and the tree is uploaded on
        # success.
        out_text = str(output_file)
        vos_out = out_text.startswith("vos:")
        if vos_out:
            from .mirror import _copy_tree_files
            from .storage import LocalStorage, open_storage

            vos_root, _, _name = out_text.rpartition("/")
            if not vos_root or not _name:
                raise CrossMatchError(
                    f"Invalid vos: output '{output_file}' (need a container and a name)."
                )
            vos_storage = open_storage(vos_root)
            # Ray workers write the staged tree, so it must sit where they
            # read their inputs (the shared cache root), never in the
            # driver's own TMPDIR, which other pods cannot see.
            staging_parent = Path(cache_root) / ".vos-staging"
            staging_parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix="xmatcher-union-vos-", dir=staging_parent))
            out_dir = staging / _name
            if vos_storage.list(""):
                try:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    _copy_tree_files(vos_storage, LocalStorage(str(staging)), "")
                    logger.info("staged existing vos: output from %s to %s", vos_root, out_dir)
                except Exception as exc:  # noqa: BLE001 - best-effort pre-stage
                    logger.warning("could not pre-stage existing vos: output: %s", exc)
            engine_output = str(out_dir)
        else:
            out_dir = Path(out_text)
            assert_writable(out_dir, "output directory", cache_cfg)
            out_dir.mkdir(parents=True, exist_ok=True)
            engine_output = out_text
        assert_headroom(str(out_dir.parent), min_free, f"output directory '{out_dir.parent}'")

        # Append-only audit trail for day-scale runs: <out>/run.jsonl gains one
        # JSON object per event (attempt, mirror progress, chunk progress, done).
        run_log = out_dir / "run.jsonl"
        import json as _json

        def _append_run(event: str, **fields: Any) -> None:
            try:
                with open(run_log, "a") as fh:
                    fh.write(
                        _json.dumps(
                            {
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "event": event,
                                **fields,
                            },
                            default=str,
                        )
                        + "\n"
                    )
            except OSError:  # never let logging kill the run
                pass

        def progress(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)
            _append_run("progress", msg=msg)

        fresh_after = params.get("fresh_after")
        if fresh_after is not None:
            fresh_after = float(fresh_after)
        retries = int(params.get("retries") or 0)

        # Driver-level retry: mirror gaps refill incrementally and finished
        # chunks are skipped on re-entry, so a failed attempt (driver OOM,
        # SSH drop, a day-long WAN outage) resumes from where it died.
        attempt = 0
        while True:
            attempt += 1
            try:
                _append_run("attempt_start", attempt=attempt)
                # Per-catalogue column overrides like MatchRequest.from_params
                # (--ra1/--dec1/--id1 apply to the first catalogue, --ra2/--dec2/--id2
                # to the second); extras beyond catalogue 2 resolve like the sequential
                # path — with no overrides.
                sources: list[CatalogueSource] = []
                for i, cat in enumerate(catalogues, start=1):
                    overrides = _side_overrides(params, i)
                    sources.append(self.resolve_source(cat, overrides))
                _validate_coordinate_frames(sources, target_epoch=params.get("target_epoch"))
                if params.get("target_epoch") is not None:
                    has_motion = any(
                        (s.epoch is not None or s.epoch_column is not None)
                        and ((s.pm_ra_column and s.pm_dec_column) or bool(params.get("pm_prior")))
                        for s in sources
                    )
                    if not has_motion:
                        raise CrossMatchError(
                            "engine='ray-union' motion alignment requires source epoch and "
                            "proper-motion metadata (or pm_prior with epoch)."
                        )
                if not params.get("no_sync"):
                    sources = [
                        ensure_mirrored(
                            src,
                            cache_root=cache_root,
                            replica_roots=roots[1:],
                            rate_limit_rps=rate_limit,
                            workers=workers,
                            force=bool(params.get("force_sync")),
                            progress_cb=progress,
                            hats_threshold=int(
                                params.get("hats_threshold", DEFAULT_HATS_THRESHOLD)
                            ),
                            fresh_after=fresh_after,
                            min_free_gb=min_free,
                            read_roots=read_roots,
                        )
                        for src in sources
                    ]
                else:
                    # --no-sync: require cached HATS copies up front, with the actionable
                    # "run xmatcher sync" error instead of a path-shaped crash downstream,
                    # and repoint each remote source at the first surviving copy
                    # (primary root, then replicas) so the union reads a replica when
                    # the primary is gone instead of failing on an empty directory.
                    from .mirror import _mirrored_source
                    from .storage import open_storage

                    for i, src in enumerate(sources):
                        if src.access_method == "tap" or (
                            src.access_method == "hats"
                            and is_remote_hats_uri(src.access_identifier)
                        ):
                            root, rel = locate_mirrored(
                                src, cache_roots=roots, read_roots=read_roots
                            )
                            sources[i] = _mirrored_source(src, open_storage(root), rel, root)
                _append_run("mirror_done", attempt=attempt, sources=[s.name for s in sources])
                ray_union.ray_union_match(
                    sources,
                    sep_arcsec=float(params.get("radius_arcsec", DEFAULT_RADIUS_ARCSEC)),
                    output_file=engine_output,
                    hats_threshold=int(params.get("hats_threshold", DEFAULT_HATS_THRESHOLD)),
                    task_rows=params.get("task_rows"),
                    chunk_memory_gb=params.get("chunk_memory_gb"),
                    max_tuples=params.get("max_tuples"),
                    cache_root=cache_root,
                    progress_cb=progress,
                    matcher=matcher,
                    max_error=float(params.get("max_error", MatchSpec.max_error)),
                    target_epoch=params.get("target_epoch"),
                    pm_prior=bool(params.get("pm_prior", False)),
                    pm_prior_magnitude_column=params.get("pm_prior_magnitude_column"),
                    fallback_policy=str(params.get("fallback_policy", "warn")),
                )
                self.last_ray_union_plan = ray_union.last_plan()  # for tests / doctor
                if vos_out:
                    _copy_tree_files(LocalStorage(str(staging)), vos_storage, "")
                    logger.info("uploaded union output to %s", out_text)
                    _append_run("vos_uploaded", output=out_text)
                    shutil.rmtree(staging, ignore_errors=True)
                _append_run("done", attempt=attempt)
                return None
            except Exception as exc:  # noqa: BLE001
                if attempt > retries:
                    _append_run("failed", attempt=attempt, error=str(exc))
                    raise
                delay = min(10.0 * 2 ** (attempt - 1), 300.0)
                logger.warning(
                    "ray-union attempt %d/%d failed (%s: %s); backing off %.0fs and resuming "
                    "(mirror gaps refill incrementally, finished chunks are skipped)",
                    attempt,
                    retries + 1,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                _append_run("attempt_failed", attempt=attempt, error=str(exc), backoff_s=delay)
                time.sleep(delay)

    def _ray_anchor_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None:
        """Distributed one-row-per-anchor join via :mod:`xmatcher.ray_anchor`."""
        if output_file is None:
            raise CrossMatchError(
                "engine='ray-anchor' requires an output HATS path (-o/--output <out>.hats)."
            )
        if len(catalogues) < 2:
            raise CrossMatchError("engine='ray-anchor' needs an anchor and at least one survey.")
        unsupported = [
            key
            for key in (
                "id_join",
                "extra_distance_cols",
                "prior_columns",
                "probabilistic",
                "filter_expr",
                "columns_1",
                "columns_2",
                "memory_budget_bytes",
                "ra",
                "dec",
                "radius_deg",
                "region",
                "pm_prior",
            )
            if params.get(key) is not None
            and params.get(key) is not False
            and params.get(key) != []
            and params.get(key) != {}
        ]
        if unsupported:
            raise CrossMatchError(
                "engine='ray-anchor' does not support "
                + ", ".join(unsupported)
                + "; use a pairwise or sequential engine for these options."
            )
        matcher = params.get("matcher") or "sky"
        if matcher != "sky":
            raise CrossMatchError(
                "engine='ray-anchor' currently supports matcher='sky'; "
                f"got matcher='{matcher}'. Use ray-union for skyerr/skyellipse."
            )
        find = params.get("find") or "best"
        if find != "best":
            raise CrossMatchError(
                "engine='ray-anchor' always keeps the best counterpart per survey."
            )
        join_type = params.get("join_type") or "1and2"
        if join_type not in ("1and2", "1or2", "all"):
            raise CrossMatchError(
                "engine='ray-anchor' always writes a left join from the anchor; "
                f"got join_type='{join_type}'."
            )
        if str(output_file).startswith("vos:"):
            raise CrossMatchError(
                "engine='ray-anchor' currently writes a local HATS directory; "
                "stage it to VOSpace with `xmatcher sync` afterwards."
            )

        from . import ray_anchor
        from .mirror import _mirrored_source, ensure_mirrored, locate_mirrored
        from .storage import all_cache_roots, assert_headroom, assert_writable, community_roots

        cache_cfg = self._cache_cfg()
        roots = all_cache_roots(cache_cfg)
        read_roots = community_roots(cache_cfg)
        if params.get("cache_root"):
            roots = [params["cache_root"], *(r for r in roots if r != params["cache_root"])]
        cache_root = roots[0]
        synclimit = params.get("synclimit")
        rate_limit = float(
            synclimit
            if synclimit is not None
            else (cache_cfg.get("rate_limit_rps") or DEFAULT_SYNC_RATE_LIMIT)
        )
        threads = params.get("threads")
        workers = int(threads if threads is not None else DEFAULT_SYNC_WORKERS)
        min_free = float(
            params.get("min_free_gb")
            or os.environ.get("XMATCHER_MIN_FREE_GB")
            or cache_cfg.get("min_free_gb")
            or DEFAULT_MIN_FREE_GB
        )
        assert_headroom(cache_root, min_free, f"cache root '{cache_root}'")
        out_dir = Path(str(output_file))
        assert_writable(out_dir, "output directory", cache_cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        assert_headroom(str(out_dir.parent), min_free, f"output directory '{out_dir.parent}'")

        def progress(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)

        sources: list[CatalogueSource] = []
        for i, cat in enumerate(catalogues, start=1):
            sources.append(self.resolve_source(cat, _side_overrides(params, i)))
        _validate_coordinate_frames(sources, target_epoch=params.get("target_epoch"))

        if not params.get("no_sync"):
            sources = [
                ensure_mirrored(
                    src,
                    cache_root=cache_root,
                    replica_roots=roots[1:],
                    rate_limit_rps=rate_limit,
                    workers=workers,
                    force=bool(params.get("force_sync")),
                    progress_cb=progress,
                    hats_threshold=int(params.get("hats_threshold", DEFAULT_HATS_THRESHOLD)),
                    fresh_after=(
                        float(params["fresh_after"])
                        if params.get("fresh_after") is not None
                        else None
                    ),
                    min_free_gb=min_free,
                    read_roots=read_roots,
                )
                for src in sources
            ]
        else:
            from .storage import open_storage

            for i, src in enumerate(sources):
                if src.access_method == "tap" or (
                    src.access_method == "hats" and is_remote_hats_uri(src.access_identifier)
                ):
                    root, rel = locate_mirrored(src, cache_roots=roots, read_roots=read_roots)
                    sources[i] = _mirrored_source(src, open_storage(root), rel, root)

        ray_anchor.ray_anchor_match(
            sources[0],
            sources[1:],
            sep_arcsec=float(params.get("radius_arcsec", DEFAULT_RADIUS_ARCSEC)),
            output_file=str(out_dir),
            hats_threshold=int(params.get("hats_threshold", DEFAULT_HATS_THRESHOLD)),
            task_rows=params.get("task_rows"),
            chunk_memory_gb=params.get("chunk_memory_gb"),
            cache_root=cache_root,
            progress_cb=progress,
            target_epoch=params.get("target_epoch"),
            anchor_id_name=str(params.get("anchor_id_name") or "source_id"),
            matcher=matcher,
            fallback_policy=str(params.get("fallback_policy", "warn")),
            anchor_partitions=params.get("anchor_partitions"),
            read_threads=params.get("read_threads"),
            task_memory_scale=params.get("task_memory_scale"),
        )
        self.last_ray_anchor_plan = ray_anchor.last_plan()

    def _multi_match_impl(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        lazy: bool,
        *,
        union_match: bool = False,
        anchor_match: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | pl.LazyFrame | None:
        if len(catalogues) < 2:
            raise CrossMatchError("At least two catalogues are required for crossmatching.")

        engine_choice = (params.get("engine") or "auto").lower()
        if params.get("anchor_partitions") and not (engine_choice == "ray-anchor" or anchor_match):
            raise CrossMatchError("anchor_partitions applies only to engine='ray-anchor'.")
        if engine_choice == "ray-anchor" or anchor_match:
            self._ray_anchor_multi(
                catalogues,
                output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None
        if engine_choice == "ray-union":
            # the distributed N-way join *is* the union engine: route
            # unconditionally (README's `--engine ray-union` examples never
            # pass --union), regardless of the default join_type.
            self._ray_union_multi(
                catalogues,
                output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None
        if (
            engine_choice == "ray"
            and (union_match or (params.get("join_type") or "1and2") in ("1or2", "all"))
            and output_file is not None
            and (str(output_file).endswith(".hats") or str(output_file).startswith("vos:"))
            and (params.get("matcher") or "sky") in ("sky", "skyerr", "skyellipse")
            and params.get("find") in (None, "all")
            and not params.get("id_join")
            and not params.get("filter_expr")
            and not params.get("extra_distance_cols")
            and not params.get("prior_columns")
            and not params.get("probabilistic")
            and not any(isinstance(c, (pl.DataFrame, pl.LazyFrame)) for c in catalogues)
        ):
            self._ray_union_multi(
                catalogues,
                output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None

        req = MatchRequest._from_checked_params(
            catalogues[0],
            catalogues[1],
            output_file=None,
            lazy=True,
            **params,
        )
        if (
            len(catalogues) > 2
            and req.spec.target_epoch is not None
            and (req.spec.matcher != "sky" or req.spec.pm_prior)
        ):
            raise CrossMatchError(
                "Sequential epoch alignment for more than two catalogues supports plain "
                "sky matching with measured motion. The accumulated row does not carry "
                "per-member propagated uncertainties. Use ray-union for an uncertainty-aware union."
            )
        if req.memory_budget_bytes is not None:
            if union_match and len(catalogues) == 2:
                from .out_of_core import match_to_output, preflight_request, spill_required

                self.last_spill_stats = None
                preflight_request(req)
                left = self.resolve_source(req.cat1, req.side1.as_dict())
                right = self.resolve_source(req.cat2, req.side2.as_dict())
                _validate_coordinate_frames(
                    [left, right], target_epoch=req.spec.target_epoch, id_join=req.id_join
                )
                if left.is_local and right.is_local and spill_required(req, left, right):
                    spill_req = replace(req, output_file=output_file, lazy=False)
                    self.last_spill_stats = match_to_output(
                        spill_req, left, right, source_tags=True, progress_cb=progress_cb
                    )
                    return None
            elif len(catalogues) > 2:
                raise CrossMatchError(
                    "Bounded-memory union matching currently supports exactly two local "
                    "CSV/Parquet catalogues; N-way spill matching is not yet supported. "
                    "Use --engine ray-union for distributed N-way unions."
                )
            else:
                raise CrossMatchError(
                    "Bounded-memory matching currently supports pairwise crossmatch or "
                    "two-catalogue union output only."
                )

        if req.spec.matcher == "lr" and len(catalogues) > 2 and not union_match:
            # Likelihood ratios of three or more catalogues are one N-way
            # association (torchsky associate_many), not a chain of pairwise
            # matches against an accumulated position.
            if req.spec.join_type not in ("1and2", "all1"):
                raise CrossMatchError(
                    "matcher='lr' with more than two catalogues supports join_type "
                    f"'1and2' or 'all1', got {req.spec.join_type!r}"
                )
            unsupported = [
                name
                for name, value in (
                    ("filter_expr", req.spec.filter_expr),
                    ("extra_distance_cols", req.spec.extra_distance_cols),
                    ("prior_columns", req.spec.prior_columns),
                    ("probabilistic", req.spec.probabilistic),
                )
                if value
            ]
            if unsupported:
                raise CrossMatchError(
                    "matcher='lr' with more than two catalogues does not support "
                    + ", ".join(unsupported)
                )
            result = self._nway_impl(
                catalogues,
                output_file,
                radius_arcsec=req.spec.radius_arcsec,
                same_band_columns=[],
                budget=4096,
                find=req.spec.find,
                keep_unmatched=req.spec.join_type == "all1",
                score_column="reliability",
                completeness=req.spec.lr_q,
                require_magnitudes=True,
                hats_threshold=params.get("hats_threshold", 100_000),
                progress_cb=progress_cb,
                params=params,
            )
            if result is None:
                return None
            return result.lazy() if lazy else result

        # Resolve ALL sources up front.
        sources: list[CatalogueSource] = []
        sources.append(self.resolve_source(req.cat1, req.side1.as_dict()))
        sources.append(self.resolve_source(req.cat2, req.side2.as_dict()))
        for i, cat_input in enumerate(catalogues[2:], start=3):
            sources.append(self.resolve_source(cat_input, _side_overrides(params, i)))

        _validate_coordinate_frames(
            sources, target_epoch=req.spec.target_epoch, id_join=req.id_join
        )

        first_src = sources[0]
        n_total = len(sources)

        # Ensure first source is local.
        if not first_src.is_local and first_src.access_method in ("tap", "cds_xmatch"):
            downloaded = self._download_remote(first_src, req, prefix="1", progress_cb=progress_cb)
            first_src = first_src.with_frame(downloaded.lazy())
            sources[0] = first_src

        hats_threshold = params.pop("hats_threshold", 100_000)

        # Download remote sources beyond the first two.
        for i, src in enumerate(sources):
            if src.is_local or src.access_method == "hats":
                continue
            if i <= 1:
                continue
            downloaded = self._download_remote(
                src,
                req,
                prefix=str(i + 1),
                region_from=first_src.lazy(),
                local=first_src,
                progress_cb=progress_cb,
            )
            sources[i] = src.with_frame(downloaded.lazy())

        first_ra, first_dec = _position_columns(first_src)

        # First pair.
        accum_lf = self._dispatch(sources[0], sources[1], req, progress_cb=progress_cb)
        pair_cols = set(accum_lf.collect_schema().names())
        # The result-side names of catalogue 2's coordinate columns: only
        # suffixes when they collide with catalogue 1's names.
        kept_cols = set(sources[0].columns()) if sources[0].is_local else set()
        pair_added = (pair_cols - kept_cols) if kept_cols else None
        second_ra, second_dec = _position_columns(sources[1])
        prev_ra = _joined_column_name(pair_cols, second_ra, "_2", pair_added)
        prev_dec = _joined_column_name(pair_cols, second_dec, "_2", pair_added)
        if prev_ra is None or prev_dec is None:
            if union_match:
                raise CrossMatchError(
                    f"Could not locate catalogue '{sources[1].name}' coordinate columns "
                    "in the match result; pass --ra2/--dec2 to name them explicitly."
                )
            logger.debug(
                "catalogue '%s' coordinate columns not found in the pair result; "
                "later steps will not re-position its rows",
                sources[1].name,
            )
        # Later catalogues' result-side positions: a HATS output of an outer
        # join partitions on the first non-null one per row.
        union_positions: list[tuple[str, str]] = []
        if prev_ra is not None and prev_dec is not None:
            union_positions.append((prev_ra, prev_dec))
        if union_match:
            # Per-row detection: which catalogue(s) contributed?  Requires BOTH
            # RA and Dec to be non-null on a side.
            accum_lf = accum_lf.with_columns(
                pl.when(
                    pl.col(prev_ra).is_not_null()
                    & pl.col(prev_dec).is_not_null()
                    & pl.col(first_ra).is_not_null()
                )
                .then(pl.lit("1+2"))
                .when(pl.col(prev_ra).is_not_null())
                .then(pl.lit("2"))
                .otherwise(pl.lit("1"))
                .alias("_src_cats")
            )

        # Remaining catalogues.
        for i in range(2, n_total):
            right_src = sources[i]
            suffix = f"_{i + 1}"

            # Coalesce spatial columns for unmatched rows.  ``prev_ra``/``prev_dec``
            # are the result-side names of the catalogue added by the previous
            # step, whatever they happen to be called.
            accum_cols = set(accum_lf.collect_schema().names())
            if i == 2:
                ra_candidates = [first_ra, prev_ra]
                dec_candidates = [first_dec, prev_dec]
            else:
                ra_candidates = ["_accum_ra", prev_ra]
                dec_candidates = ["_accum_dec", prev_dec]

            ra_present = [c for c in ra_candidates if c and c in accum_cols]
            dec_present = [c for c in dec_candidates if c and c in accum_cols]
            if ra_present:
                accum_lf = accum_lf.with_columns(
                    pl.coalesce([pl.col(c) for c in ra_present]).alias("_accum_ra")
                )
            if dec_present:
                accum_lf = accum_lf.with_columns(
                    pl.coalesce([pl.col(c) for c in dec_present]).alias("_accum_dec")
                )

            # The accumulator is an in-memory frame, even when catalogue 1 was a
            # HATS tree: a HATS step must match it, not re-read catalogue 1.
            accum_src = replace(
                first_src,
                ra_column="_accum_ra",
                dec_column="_accum_dec",
                # Every member position was already processed on entry to the
                # accumulator. Original epoch/PM fields are input measurements.
                pm_ra_column=None,
                pm_dec_column=None,
                access_method=None,
                is_local=True,
                path=None,
                _frame=accum_lf,
            )
            # columns_1/columns_2 project catalogues 1 and 2, already in the
            # accumulator; later steps read the accumulator and catalogue i whole.
            step_req = replace(
                req,
                side1=replace(req.side1, columns=None),
                side2=replace(req.side2, columns=None),
            )
            if req.id_join:
                step_req = replace(step_req, id_column_2=right_src.id_column)
            accum_lf = self._dispatch(
                accum_src, right_src, step_req, right_suffix=suffix, progress_cb=progress_cb
            )

            step_cols = set(accum_lf.collect_schema().names())
            step_added = step_cols - accum_cols
            right_ra, right_dec = _position_columns(right_src)
            rN_ra_in_result = _joined_column_name(step_cols, right_ra, suffix, step_added)
            rN_dec_in_result = _joined_column_name(step_cols, right_dec, suffix, step_added)
            if rN_ra_in_result is None or rN_dec_in_result is None:
                if union_match:
                    raise CrossMatchError(
                        f"Could not locate catalogue '{right_src.name}' coordinate columns "
                        "in the match result; add them with --ra/--dec for that catalogue."
                    )
                logger.debug(
                    "catalogue '%s' coordinate columns not found in the result; "
                    "later steps will not re-position its rows",
                    right_src.name,
                )
            else:
                union_positions.append((rN_ra_in_result, rN_dec_in_result))

            if union_match:
                # Per-row detection: did this accumulator row match the new
                # catalogue?  Check the right side's coordinate columns only
                # (they are null for an unmatched right row).
                cat_tag = f"+{i + 1}"
                cat_only = str(i + 1)
                accum_lf = accum_lf.with_columns(
                    pl.when(
                        pl.col(rN_ra_in_result).is_not_null() & pl.col("_src_cats").is_not_null()
                    )
                    .then(pl.col("_src_cats") + pl.lit(cat_tag))
                    .when(pl.col(rN_ra_in_result).is_not_null())
                    .then(pl.lit(cat_only))
                    .otherwise(pl.col("_src_cats"))
                    .alias("_src_cats")
                )

            prev_ra, prev_dec = rN_ra_in_result, rN_dec_in_result

        if output_file:
            io_utils.write_frame(
                accum_lf,
                output_file,
                ra_column=first_ra,
                dec_column=first_dec,
                hats_threshold=hats_threshold,
                fallback_positions=(
                    union_positions
                    if union_match or req.spec.join_type in _JOINS_WITH_RIGHT_ONLY_ROWS
                    else ()
                ),
            )
            return None
        return accum_lf if lazy else accum_lf.collect()

    def nway_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        radius_arcsec: float = 1.0,
        prior_columns: list[str] | None = None,
        max_tuples_per_source: int = 10_000,
        chunk_size: int = 50_000,
        hats_threshold: int = 100_000,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Bayesian N-way multi-catalogue association (nway-style).

        Runs :func:`torchsky.catalogs.associate_many` with catalogue 1 as the
        primary. For each primary row, every combination of one gated
        counterpart (or none) per other catalogue is a hypothesis, weighted by
        the exact Gaussian likelihood that all present positions share one
        true position (Budavári & Szalay 2008, full covariances), each
        catalogue's completeness and background density, and the photometric
        terms. A secondary row is the counterpart of at most one primary.

        Unlike :meth:`crossmatch_multi` (which chains pairwise inner joins),
        hypotheses may leave any catalogue out, and the posteriors are
        normalised over all of a primary's hypotheses, "no counterpart"
        included.

        Parameters
        ----------
        catalogues : list of FrameInput
            2+ catalogues (paths, names, or in-memory frames).
        output_file : str or Path, optional
            Write result to file (.parquet/.csv/.fits/.hats).  When ``None``
            (default), returns the DataFrame.
        radius_arcsec : float
            Hard ceiling on each pairwise candidate separation (arcsec); the
            chi-square gate (p = 1e-4) of each pair's covariance is the other bound.
        prior_columns : list of str, optional
            Bands measured in every catalogue. Each adds, per secondary, a
            pair-colour likelihood ratio ``secondary[col] - primary[col]`` learnt
            by EM (:class:`torchsky.catalogs.HistogramRatio`).
        max_tuples_per_source : int
            Primaries with more hypotheses are enumerated best-first, with a
            certified bound on the posterior mass left out (no silent cut);
            0 enumerates every hypothesis.
        chunk_size : int
            Accepted for compatibility; the association runs in one pass.
        hats_threshold : int
            Max rows per HEALPix pixel for .hats output (default 100 000).
        **params
            ``lr_magnitude_column`` (every secondary) or
            ``lr_magnitude_column_<n>`` (catalogue ``n``): magnitude
            likelihood-ratio terms, as for ``matcher="lr"``;
            ``lr_color_column`` turns them into colours against that primary
            column. ``lr_q`` fixes every secondary's completeness (default:
            fitted by EM). ``find="best"`` keeps only each primary's MAP
            hypothesis (default ``"all"``). The rest go to
            :meth:`resolve_source` (``ra``, ``dec``, ``radius_deg``, per-catalogue
            columns and errors).

        Returns
        -------
        pl.DataFrame or None
            One row per hypothesis with at least one counterpart: columns from
            all catalogues (collisions get ``_2``, ``_3``, … suffixes; absent
            members are null), ``sep_arcsec_<k>``, ``p_match`` (the hypothesis
            posterior), ``log_lr``, ``p_any`` and ``nway_best``. Returns ``None``
            when ``output_file`` is set.
        """
        check_match_params(params, method="nway_match", n_catalogues=len(catalogues))
        unhonoured = _unhonoured_params(params, _NWAY_PARAMS)
        if unhonoured:
            raise CrossMatchError(
                f"nway_match does not use {', '.join(sorted(unhonoured))}: N-way association "
                "keeps every counterpart hypothesis and scores it with positions, "
                "prior_columns and the lr_* magnitude terms"
            )
        if len(catalogues) < 2:
            raise CrossMatchError(
                "nway_match requires at least 2 catalogues, got %d" % len(catalogues)
            )
        for name, value, minimum in (
            ("chunk_size", chunk_size, 1),
            ("max_tuples_per_source", max_tuples_per_source, 0),
        ):
            if (
                isinstance(value, bool)
                or not np.isfinite(value)
                or int(value) != value
                or value < minimum
            ):
                raise CrossMatchError(f"{name} must be an integer >= {minimum}")
        lr_q = params.get("lr_q")
        if lr_q is not None and not (np.isfinite(float(lr_q)) and 0.0 <= float(lr_q) <= 1.0):
            raise CrossMatchError("lr_q must be finite and in [0, 1]")
        return self._nway_impl(
            catalogues,
            output_file,
            radius_arcsec=radius_arcsec,
            same_band_columns=list(prior_columns or []),
            budget=int(max_tuples_per_source) or 2**62,
            find=params.get("find") or "all",
            keep_unmatched=False,
            score_column=PMATCH_COLUMN,
            completeness=None if lr_q is None else float(lr_q),
            require_magnitudes=False,
            hats_threshold=hats_threshold,
            progress_cb=progress_cb,
            params=params,
        )

    def _nway_impl(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        *,
        radius_arcsec: float,
        same_band_columns: list[str],
        budget: int,
        find: str,
        keep_unmatched: bool,
        score_column: str,
        completeness: float | None,
        require_magnitudes: bool,
        hats_threshold: int,
        progress_cb: Callable[[str], None] | None,
        params: dict[str, Any],
    ) -> pl.DataFrame | None:
        """Resolve, localise and epoch-align the inputs, then associate them N-way."""
        from . import matchers as _matchers

        if not np.isfinite(radius_arcsec) or radius_arcsec <= 0:
            raise CrossMatchError("nway_match radius_arcsec must be positive and finite")
        if find not in _matchers._NWAY_FIND_MODES:
            # Checked before the association, which build_nway_frame also checks.
            raise CrossMatchError(
                f"find must be one of {sorted(_matchers._NWAY_FIND_MODES)} for N-way "
                f"association, got {find!r}"
            )
        n_cats = len(catalogues)
        magnitude_columns = [
            params.get(f"lr_magnitude_column_{n}") or params.get("lr_magnitude_column")
            for n in range(2, n_cats + 1)
        ]
        if require_magnitudes and not all(magnitude_columns):
            raise CrossMatchError(
                "matcher='lr' requires lr_magnitude_column (or lr_magnitude_column_<n>) "
                "for every secondary catalogue"
            )
        color_column = params.get("lr_color_column")
        if color_column and not any(magnitude_columns):
            raise CrossMatchError("lr_color_column needs lr_magnitude_column")
        engine_choice = (params.get("engine") or "auto").lower()
        fallback_policy = str(params.get("fallback_policy", "warn"))
        if engine_choice not in ("auto", "fast"):
            message = (
                f"engine={engine_choice!r}: N-way association runs in-process "
                "(torchsky associate_many)"
            )
            if fallback_policy == "error":
                raise CrossMatchError(message + " and cannot honour it")
            logger.warning("%s.", message)

        # Resolve all sources and ensure they are local (download if remote).
        sources = [
            self.resolve_source(cat_input, _side_overrides(params, i))
            for i, cat_input in enumerate(catalogues, start=1)
        ]
        target_epoch = params.get("target_epoch")
        pm_prior = bool(params.get("pm_prior", False))
        pm_prior_magnitude_column = params.get("pm_prior_magnitude_column")
        _validate_coordinate_frames(sources, target_epoch=target_epoch)
        for i, src in enumerate(sources):
            if not src.is_local:
                if src.access_method in ("tap", "cds_xmatch"):
                    req = MatchRequest._from_checked_params(
                        catalogues[0],
                        catalogues[0],  # dummy cat1/cat2
                        ra=params.get("ra"),
                        dec=params.get("dec"),
                        radius_deg=params.get("radius_deg"),
                        radius_arcsec=radius_arcsec,
                        target_epoch=target_epoch,
                        probabilistic=True,
                    )
                    downloaded = self._download_remote(
                        src, req, prefix=str(i + 1), progress_cb=progress_cb
                    )
                    src = src.with_frame(downloaded.lazy())
                elif src.access_method == "hats":
                    from . import hats_native

                    src = src.with_frame(hats_native.load_hats_all(src).lazy())
                else:
                    raise CrossMatchError(
                        f"Catalogue {i + 1} ('{src.name}') is not local; "
                        f"N-way association requires local or downloadable catalogues."
                    )
            sources[i] = src

        frames = [s.lazy().collect() for s in sources]

        if target_epoch is not None:
            target_ep = float(target_epoch)
            empty_src = CatalogueSource(
                name="_empty", is_local=True, ra_column="_ra", dec_column="_dec"
            )
            empty_df = pl.DataFrame(
                {"_ra": pl.Series([], dtype=pl.Float64), "_dec": pl.Series([], dtype=pl.Float64)}
            )
            for i in range(n_cats):
                frames[i], _ = _matchers._apply_proper_motion(
                    frames[i],
                    empty_df,
                    sources[i],
                    empty_src,
                    target_ep,
                    propagate_covariance=True,
                    fallback_policy=fallback_policy,
                    pm_prior=pm_prior,
                )
                if pm_prior:
                    frames[i], _, sources[i], _ = _matchers._apply_pm_drift_prior(
                        sources[i],
                        empty_src,
                        frames[i],
                        empty_df,
                        target_ep,
                        magnitude_column=pm_prior_magnitude_column,
                    )

        for frame, source in zip(frames, sources, strict=True):
            require_finite_coordinates(
                frame[source.ra_column or "ra"].to_numpy(),
                frame[source.dec_column or "dec"].to_numpy(),
                label=f"catalogue '{source.name}'",
            )
        for column in same_band_columns:
            if any(column not in frame.columns for frame in frames):
                raise CrossMatchError(
                    f"N-way prior column '{column}' must exist in every catalogue"
                )

        if progress_cb is not None:
            progress_cb("associating catalogues")
        assoc = _matchers.nway_associate(
            frames,
            sources,
            radius_arcsec=float(radius_arcsec),
            magnitude_columns=magnitude_columns,
            color_column=color_column,
            same_band_columns=same_band_columns,
            completeness=completeness,
            budget=budget,
        )
        result = _matchers.build_nway_frame(
            frames,
            assoc,
            find=find,
            keep_unmatched=keep_unmatched,
            score_column=score_column,
        )
        logger.info(
            "N-way association: %d rows from %d catalogues across %d primary sources "
            "(completeness %s).",
            result.height,
            n_cats,
            frames[0].height,
            ", ".join(f"{c:.3f}" for c in assoc.completeness[1:]),
        )

        if output_file:
            io_utils.write_frame(
                result,
                output_file,
                ra_column=sources[0].ra_column or "ra",
                dec_column=sources[0].dec_column or "dec",
                hats_threshold=hats_threshold,
            )
            return None
        return result

    def crossmatch_request(
        self,
        req: MatchRequest,
        *,
        hats_threshold: int = 100_000,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.DataFrame | pl.LazyFrame | None:
        """Run a crossmatch from a typed :class:`~xmatcher.request.MatchRequest`.

        This is the preferred entry point for new code. It gives mypy and IDEs
        full visibility into every parameter.

        ``progress_cb``, when supplied, is forwarded to
        :meth:`_dispatch` so the CLI can render a spinner during TAP/CDS
        downloads.
        """
        if req.memory_budget_bytes is not None:
            from .out_of_core import preflight_request

            preflight_request(req)
        self.last_spill_stats = None
        src1 = self.resolve_source(req.cat1, req.side1.as_dict())
        src2 = self.resolve_source(req.cat2, req.side2.as_dict())
        _validate_coordinate_frames(
            [src1, src2],
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
            pairwise_epochs=req.spec.pairwise_epochs,
        )

        if req.memory_budget_bytes is not None and src1.is_local and src2.is_local:
            from .out_of_core import match_to_output, spill_required

            if spill_required(req, src1, src2):
                self.last_spill_stats = match_to_output(req, src1, src2, progress_cb=progress_cb)
                return None

        result_lf = self._dispatch(src1, src2, req, progress_cb=progress_cb)

        if req.output_file:
            ra1, dec1 = _position_columns(src1)
            fallback: list[tuple[str, str]] = []
            if (
                _is_hats_output(req.output_file)
                and req.spec.join_type in _JOINS_WITH_RIGHT_ONLY_ROWS
            ):
                # Rows found only in catalogue 2 have a null catalogue-1
                # position; partition those on catalogue 2's.
                names = set(result_lf.collect_schema().names())
                ra2_src, dec2_src = _position_columns(src2)
                added = names - set(src1.columns()) if src1.is_local else None
                ra2 = _joined_column_name(names, ra2_src, "_2", added)
                dec2 = _joined_column_name(names, dec2_src, "_2", added)
                if ra2 is not None and dec2 is not None and (ra2, dec2) != (ra1, dec1):
                    fallback.append((ra2, dec2))
            io_utils.write_frame(
                result_lf,
                req.output_file,
                ra_column=ra1,
                dec_column=dec1,
                hats_threshold=hats_threshold,
                fallback_positions=fallback,
            )
            return None
        return result_lf if req.lazy else result_lf.collect()

    # ----------------------------------------------------------------- dispatch
    def _dispatch(
        self,
        src1: CatalogueSource,
        src2: CatalogueSource,
        req: MatchRequest,
        *,
        right_suffix: str = _RIGHT_SUFFIX,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.LazyFrame:
        _validate_coordinate_frames(
            [src1, src2],
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
            pairwise_epochs=req.spec.pairwise_epochs,
        )
        if req.id_join and (src1.access_method == "hats" or src2.access_method == "hats"):
            from .hats_export import scan_hats

            if src1.access_method == "hats":
                src1 = replace(src1.with_frame(scan_hats(src1)), access_method=None)
            if src2.access_method == "hats":
                src2 = replace(src2.with_frame(scan_hats(src2)), access_method=None)
        if src1.access_method == "hats" or src2.access_method == "hats":
            from . import hats_native

            if req.side1.columns or req.side2.columns:
                raise CrossMatchError(
                    "columns_1/columns_2 do not apply to HATS inputs yet; select the "
                    "columns of the result instead"
                )
            lf1 = src1.lazy() if src1.is_local else None
            lf2 = src2.lazy() if src2.is_local else None
            return hats_native.hats_native_crossmatch(
                src1,
                src2,
                req.spec,
                engine=req.engine,
                local_lf1=lf1,
                local_lf2=lf2,
                right_suffix=right_suffix,
            ).lazy()

        if src1.is_local and src2.is_local:
            return self._local_match(
                src1, src2, src1.lazy(), src2.lazy(), req, right_suffix=right_suffix
            )

        if src1.is_local != src2.is_local:
            return self._local_vs_remote(src1, src2, req, progress_cb=progress_cb)

        return self._remote_vs_remote(src1, src2, req, progress_cb=progress_cb)

    def _id_columns(self, src1: CatalogueSource, src2: CatalogueSource, req: MatchRequest):
        if not req.id_join:
            return None
        id1 = req.id_column_1 or src1.id_column
        id2 = req.id_column_2 or src2.id_column
        if not id1 or not id2:
            raise CrossMatchError(
                "ID join requested but id columns are unknown. Provide --id1 and --id2."
            )
        return id1, id2

    def _local_match(
        self,
        src1: CatalogueSource,
        src2: CatalogueSource,
        lf1: pl.LazyFrame,
        lf2: pl.LazyFrame,
        req: MatchRequest,
        *,
        right_suffix: str = _RIGHT_SUFFIX,
    ) -> pl.LazyFrame:
        _validate_coordinate_frames(
            [src1, src2],
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
            pairwise_epochs=req.spec.pairwise_epochs,
        )
        ids = self._id_columns(src1, src2, req)
        lf1 = _project(lf1, src1, req.side1.columns, req.spec, side=0, keep=ids[:1] if ids else ())
        lf2 = _project(lf2, src2, req.side2.columns, req.spec, side=1, keep=ids[1:] if ids else ())
        if ids:
            return id_join(lf1, lf2, ids[0], ids[1], req.spec.join_type, suffix=right_suffix)
        return sky_match(
            src1,
            src2,
            lf1,
            lf2,
            req.spec,
            engine=req.engine,
            stilts_cmd_base=self.stilts_cmd_base,
            java_opts=self.stilts_java_opts,
            tmpdir=self.stilts_tmpdir,
            right_suffix=right_suffix,
        )

    def _local_vs_remote(
        self,
        src1: CatalogueSource,
        src2: CatalogueSource,
        req: MatchRequest,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.LazyFrame:
        local, remote = (src1, src2) if src1.is_local else (src2, src1)
        local_lf = local.lazy()
        remote_prefix = "2" if src1.is_local else "1"

        if (
            remote.access_method == "cds_xmatch"
            and not req.id_join
            and req.spec.target_epoch is None
            and not req.spec.pairwise_epochs
            and not req.spec.diagnostics
            and not req.probabilistic
            and not req.spec.prior_columns
            and req.spec.matcher == "sky"
            and req.spec.find == "all"
            and req.spec.join_type == "1and2"
            and not req.spec.extra_distance_cols
            and not req.spec.filter_expr
            and not req.side1.columns
            and not req.side2.columns
            and req.engine in (None, "auto")
            and req.ra is None
            and req.dec is None
            and req.radius_deg is None
        ):
            from .remote_cds import cds_xmatch_local_remote

            result = cds_xmatch_local_remote(
                local, remote, local_lf, req.spec, local_first=src1.is_local
            )
            return result.lazy()

        remote_lf = self._download_remote(
            remote,
            req,
            prefix=remote_prefix,
            region_from=local_lf,
            local=local,
            progress_cb=progress_cb,
        ).lazy()
        downloaded = remote.with_frame(remote_lf)
        new1 = src1 if src1.is_local else downloaded
        new2 = downloaded if src1.is_local else src2
        return self._local_match(new1, new2, new1.lazy(), new2.lazy(), req)

    def _remote_vs_remote(
        self,
        src1: CatalogueSource,
        src2: CatalogueSource,
        req: MatchRequest,
        *,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.LazyFrame:
        if (
            src1.access_method == "tap"
            and src2.access_method == "tap"
            and src1.tap_url == src2.tap_url
            and not req.id_join
            and req.spec.target_epoch is None
            and not req.spec.pairwise_epochs
            and not req.spec.diagnostics
            and not req.probabilistic
            and not req.spec.prior_columns
            and req.spec.matcher == "sky"
            and req.spec.find == "all"
            and req.spec.join_type == "1and2"
            and not req.spec.extra_distance_cols
            and not req.spec.filter_expr
            and not req.side1.columns
            and not req.side2.columns
            and req.engine in (None, "auto")
            and req.ra is None
            and req.dec is None
            and req.radius_deg is None
        ):
            from .remote_tap import tap_self_join

            auth_session = self.auth_config.get_auth_session(src1.archive)
            return tap_self_join(src1, src2, req.spec, auth_session=auth_session).lazy()

        lf1 = self._download_remote(src1, req, prefix="1", progress_cb=progress_cb).lazy()
        lf2 = self._download_remote(src2, req, prefix="2", progress_cb=progress_cb).lazy()
        new1 = src1.with_frame(lf1)
        new2 = src2.with_frame(lf2)
        return self._local_match(new1, new2, lf1, lf2, req)

    def _download_remote(
        self,
        src: CatalogueSource,
        req: MatchRequest,
        *,
        prefix: str,
        region_from=None,
        local=None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.DataFrame:
        """Download what a match against ``src`` needs from its remote service.

        The region is ``req.ra``/``dec``/``radius_deg``, or, with
        ``region_from`` (the local catalogue), cones around its sources plus
        the match radius (:func:`_remote_regions`), each row kept once.
        """
        explicit = (req.ra, req.dec, req.radius_deg)
        regions: list[tuple[float, float, float]]
        if None not in explicit:
            regions = [(float(req.ra), float(req.dec), float(req.radius_deg))]  # type: ignore[arg-type]
        elif region_from is not None and local is not None and local.ra_column and local.dec_column:
            ra_arr, dec_arr = coord_arrays(region_from, local.ra_column, local.dec_column)
            if ra_arr.size == 0:
                raise CrossMatchError(f"The local catalogue '{local.name}' has no rows.")
            # radius_arcsec caps every matcher's pair separation (skyerr and
            # skyellipse included); epoch matching adds how far rows can move.
            halo = req.spec.radius_arcsec
            if req.spec.target_epoch is not None or req.spec.pairwise_epochs:
                halo += _motion_halo_arcsec(src, local, region_from, req.spec)
            regions = _remote_regions(
                np.asarray(ra_arr, dtype=float), np.asarray(dec_arr, dtype=float), halo
            )
        else:
            raise CrossMatchError(
                f"Downloading remote catalogue '{src.name}' needs a region "
                f"(provide ra/dec and radius_deg)."
            )
        for ra, dec, radius_deg in regions:
            require_finite_coordinates([ra], [dec], label="remote region")
            if not np.isfinite(radius_deg) or not 0.0 < radius_deg <= 180.0:
                raise CrossMatchError("remote region radius_deg must be finite and in (0, 180]")
        if src.access_method not in ("tap", "cds_xmatch", "hats"):
            raise CrossMatchError(f"Cannot download from access method '{src.access_method}'.")

        columns = (
            req.side1.columns if prefix == "1" else req.side2.columns if prefix == "2" else None
        )
        # A projection keeps every column the match reads; with no requested
        # or default projection, SELECT * already includes them.
        projection = columns if columns is not None else src.default_columns
        if projection is not None:
            from .matchers import match_columns

            required = list(match_columns(src, req.spec, side=0 if prefix == "1" else 1))
            if req.id_join and src.id_column:
                required.append(src.id_column)
            if src.astrometric_covariance_columns and (
                req.spec.matcher in {"skyerr", "skyellipse"} or req.probabilistic
            ):
                required.extend(src.astrometric_covariance_columns.values())
            columns = list(dict.fromkeys([*projection, *required]))
        if len(regions) > 1:
            logger.info(
                "Downloading '%s' in %d cones around the local sources.", src.name, len(regions)
            )
        auth_session = self.auth_config.get_auth_session(src.archive)
        parts = []
        for ra, dec, radius_deg in regions:
            part = _try_mirrored_cone(src, columns, ra, dec, radius_deg)
            if part is None and src.access_method == "hats":
                raise CrossMatchError(
                    f"The remote HATS catalogue '{src.name}' has no usable local copy: "
                    f"store one with `xmatcher sync {src.name}`, or match it in place "
                    "with --engine ray-union."
                )
            if part is None and src.access_method == "tap":
                from .remote_tap import download_from_tap

                part = download_from_tap(
                    src,
                    ra=ra,
                    dec=dec,
                    radius_deg=radius_deg,
                    columns=columns,
                    auth_session=auth_session,
                    progress_cb=progress_cb,
                )
            elif part is None:
                from .remote_cds import download_from_cds

                part = download_from_cds(
                    src,
                    ra=ra,
                    dec=dec,
                    radius_arcsec=radius_deg * 3600.0,
                    columns=columns,
                    progress_cb=progress_cb,
                )
            parts.append(part)
        downloaded = parts[0] if len(parts) == 1 else _merge_cones(parts, src, regions)
        moves = req.spec.target_epoch is not None or req.spec.pairwise_epochs
        if moves and None in explicit:
            _check_remote_epochs(downloaded, src)
        return downloaded
