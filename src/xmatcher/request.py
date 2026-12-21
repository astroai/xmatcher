"""Typed request objects for xmatcher crossmatch operations.

The :class:`MatchRequest` dataclass consolidates all match parameters into a
fully-typed specification. Side-level column overrides are bundled into
:class:`SideOverrides` so the orchestrator never needs to re-derive the same
dict twice.

.. code-block:: python

    from xmatcher import CrossMatch, MatchRequest, MatchSpec, SideOverrides

    cm = CrossMatch()
    req = MatchRequest(
        cat1="gaia",
        cat2="wise.parquet",
        spec=MatchSpec(radius_arcsec=2.0, matcher="skyerr"),
        side2=SideOverrides(ra_column="RAJ2000", dec_column="DEJ2000"),
    )
    cm.crossmatch_request(req)
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import polars as pl

from .exceptions import CrossMatchError, OptionError, UnknownOptionError
from .matchers import MatchSpec
from .side_options import SIDE_SOURCE_OPTIONS

FrameInput = str | Path | pl.DataFrame | pl.LazyFrame

# Per-catalogue keyword parameters, spelled ``<key>_<n>`` for catalogue n:
# the source options, plus secondary catalogue n's magnitude column for
# matcher="lr" / nway_match.
_SIDE_PARAM_KEYS = frozenset({*SIDE_SOURCE_OPTIONS, "lr_magnitude_column"})
# Every other keyword the ``CrossMatch`` match methods read from ``**params``.
_MATCH_PARAM_KEYS = frozenset(
    {
        # MatchSpec
        "radius_arcsec",
        "matcher",
        "max_error",
        "join_type",
        "find",
        "prior_columns",
        "probabilistic",
        "target_epoch",
        "pairwise_epochs",
        "diagnostics",
        "filter_expr",
        "extra_distance_cols",
        "lr_magnitude_column",
        "lr_color_column",
        "lr_q",
        "ml_color_columns",
        "ml_model_path",
        "xgb_model_path",
        "macauff_flux_columns",
        "pm_prior",
        "pm_prior_magnitude_column",
        "fallback_policy",
        # MatchRequest
        "engine",
        "id_join",
        "columns_1",
        "columns_2",
        "endpoint",
        "ra",
        "dec",
        "radius_deg",
        "memory_budget_bytes",
        "scratch_dir",
        "partition_order",
        "hats_threshold",
        # ray-union / ray-anchor and their mirrors
        "no_sync",
        "force_sync",
        "synclimit",
        "threads",
        "task_rows",
        "cache_root",
        "max_tuples",
        "chunk_memory_gb",
        "anchor_id_name",
        "anchor_partitions",
        "read_threads",
        "task_memory_scale",
        "retries",
        "fresh_after",
        "min_free_gb",
    }
)
_SIDE_PARAM_RE = re.compile(r"^(?P<key>[a-z_]+)_(?P<side>[1-9][0-9]*)$")


def check_match_params(params: dict[str, Any], *, method: str, n_catalogues: int) -> None:
    """Reject keyword parameters no match method reads.

    ``**params`` would otherwise swallow a misspelling (``radius=5`` instead of
    ``radius_arcsec=5``) and run with the default. Per-catalogue keys must name
    an existing catalogue (``ra_column_3`` needs three inputs).
    """
    for option in ("pairwise_epochs", "diagnostics"):
        if params.get(option) and (
            method not in ("crossmatch", "MatchRequest.from_params")
            or str(params.get("engine") or "").lower().startswith("ray-")
        ):
            raise CrossMatchError(
                f"{option} applies to two-catalogue crossmatch() with an in-memory engine, "
                f"not {method}() with engine={params.get('engine')!r}."
            )
    unknown = []
    for key in params:
        if key in _MATCH_PARAM_KEYS:
            continue
        side = _SIDE_PARAM_RE.match(key)
        if side and side["key"] in _SIDE_PARAM_KEYS and int(side["side"]) <= n_catalogues:
            continue
        unknown.append(key)
    if not unknown:
        return
    known = [*_MATCH_PARAM_KEYS, *(f"{k}_{n}" for k in _SIDE_PARAM_KEYS for n in (1, 2))]
    details = []
    for key in unknown:
        close = difflib.get_close_matches(key, known, n=3)
        details.append(f"{key!r} (did you mean {', '.join(close)}?)" if close else repr(key))
    raise UnknownOptionError(f"{method}() got unexpected keyword argument(s): {'; '.join(details)}")


@dataclass
class SideOverrides:
    """Per-catalogue column overrides supplied by the user.

    Every field is optional — when ``None`` the resolver falls back to auto-
    detection or the YAML config defaults.
    """

    ra_column: str | None = None
    """Right-ascension column name on this side."""

    dec_column: str | None = None
    """Declination column name on this side."""

    id_column: str | None = None
    """Identifier column name on this side."""

    ra_err_column: str | None = None
    """Right-ascension uncertainty column for local ``skyerr`` matching."""

    dec_err_column: str | None = None
    """Declination uncertainty column for local ``skyerr`` matching."""

    corr_column: str | None = None
    """RA/Dec uncertainty correlation column for ``skyellipse`` matching."""

    astrometric_covariance_columns: dict[str, str] | None = None
    """Canonical Gaia-style five-parameter error/correlation column mapping."""

    pos_err_units: str | None = None
    """Units for local positional-error columns (arcsec, mas, arcmin, or deg)."""

    default_pos_error_arcsec: float | None = None
    """Fallback one-axis positional error for local rows, in arcseconds."""

    epoch: float | None = None
    """Catalogue-level Julian-year epoch."""

    epoch_column: str | None = None
    """Per-row epoch column, in Julian years unless ``epoch_unit`` says otherwise."""

    epoch_unit: str | None = None
    """What ``epoch_column`` holds: ``"jyear"``, ``"jd"`` or ``"mjd"``."""

    observer: str | None = None
    """``"earth"`` when positions are seen from the Earth at each row's epoch."""

    pm_ra_column: str | None = None
    """Cosine-weighted right-ascension proper-motion column, in mas/yr."""

    pm_dec_column: str | None = None
    """Declination proper-motion column, in mas/yr."""

    parallax_column: str | None = None
    """Parallax column, in mas, for complete space-motion propagation."""

    radial_velocity_column: str | None = None
    """Barycentric radial-velocity column, in km/s."""

    columns: list[str] | None = None
    """Columns to select on this side (defaults to ``CatalogueSource.default_columns``)."""

    endpoint: str | None = None
    """TAP endpoint short-name for ad-hoc table-id resolution (vizier, noirlab, …)."""

    frame: str | None = None
    """Declared coordinate frame; mixed-frame matching requires prior conversion."""

    def as_dict(self) -> dict[str, Any]:
        """Return a dict suitable for ``resolve_source(…, overrides=…)``."""
        return {
            name: getattr(self, name)
            for name in (*SIDE_SOURCE_OPTIONS, "endpoint")
            if getattr(self, name) is not None
        }

    @classmethod
    def from_params(cls, params: dict[str, Any], side: int) -> SideOverrides:
        """The ``<key>_<side>`` keyword parameters of one catalogue."""
        return cls(
            **{name: params.get(f"{name}_{side}") for name in SIDE_SOURCE_OPTIONS},
            columns=_parse_columns(params.get(f"columns_{side}"), f"columns_{side}"),
            endpoint=params.get("endpoint"),
        )


@dataclass
class MatchRequest:
    """All typed parameters for a single catalogue crossmatch.

    Populate this directly or build one from keyword parameters via
    :meth:`from_params`. The ``CrossMatch`` orchestrator resolves the sources
    and dispatches to the appropriate backend.
    """

    cat1: FrameInput
    """First catalogue: file path, configured name, or in-memory frame."""

    cat2: FrameInput
    """Second catalogue: file path, configured name, or in-memory frame."""

    spec: MatchSpec = field(default_factory=MatchSpec)
    """Match criteria (radius, matcher, join type, find mode, Bayes priors)."""

    # ------------------------------------------------------------------ output
    output_file: str | Path | None = None
    """If set, stream results to this file (``.parquet`` / ``.csv`` / ``.fits``)."""

    lazy: bool = False
    """Return a ``pl.LazyFrame`` instead of collecting eagerly."""

    memory_budget_bytes: int | None = None
    """Enable bounded-memory local matching when projected inputs exceed this many bytes."""

    scratch_dir: str | Path | None = None
    """Parent directory for temporary partitioned Parquet datasets."""

    partition_order: str | int = "auto"
    """Sky-zone order used by bounded-memory matching, or ``"auto"``."""

    # ---------------------------------------------------------------- matching
    engine: str = "auto"
    """Sky-match engine: ``"auto"`` (always ``"fast"``), ``"fast"`` (torchsky
    zone index), ``"torchsky"`` (``crossmatch_sky``), ``"astropy"``, or
    ``"stilts"`` (explicit reference engine)."""

    id_join: bool = False
    """Switch from sky-matching to a pure polars relational ID join."""

    id_column_1: str | None = None
    """ID column on catalogue 1 (for ``id_join=True``)."""

    id_column_2: str | None = None
    """ID column on catalogue 2 (for ``id_join=True``)."""

    # ---------------------------------------------------------- column overrides
    side1: SideOverrides = field(default_factory=SideOverrides)
    """Per-catalogue overrides for the first catalogue."""

    side2: SideOverrides = field(default_factory=SideOverrides)
    """Per-catalogue overrides for the second catalogue."""

    # ---------------------------------------------------------- remote region
    ra: float | None = None
    """Region centre RA (deg) for remote downloads."""

    dec: float | None = None
    """Region centre Dec (deg) for remote downloads."""

    radius_deg: float | None = None
    """Region radius (deg) for remote downloads."""

    # --------------------------------------------------------------- Bayesian
    probabilistic: bool = False
    """Signal that Tier-3 Bayesian qualification should be attempted."""

    def __post_init__(self) -> None:
        region = (self.ra, self.dec, self.radius_deg)
        if any(value is not None for value in region) and None in region:
            raise OptionError("ra, dec and radius_deg must be given together")
        if not isinstance(self.probabilistic, bool):
            raise OptionError("probabilistic must be a boolean")
        if self.probabilistic or self.spec.probabilistic:
            if self.id_join:
                raise OptionError("probabilistic scoring requires positional matching, not id_join")
            self.probabilistic = True
            if not self.spec.probabilistic:
                self.spec = replace(self.spec, probabilistic=True)
        elif self.id_join and self.spec.prior_columns:
            raise OptionError("prior_columns require positional matching, not id_join")

    # ----------------------------------------------------------------- factory
    @classmethod
    def from_params(
        cls,
        cat1: FrameInput,
        cat2: FrameInput,
        output_file: str | Path | None = None,
        *,
        lazy: bool = False,
        **params: Any,
    ) -> MatchRequest:
        """Build a ``MatchRequest`` from keyword arguments.

        Unknown keywords raise ``TypeError``, as for :meth:`CrossMatch.crossmatch`.
        """
        check_match_params(params, method="MatchRequest.from_params", n_catalogues=2)
        return cls._from_checked_params(cat1, cat2, output_file, lazy=lazy, **params)

    @classmethod
    def _from_checked_params(
        cls,
        cat1: FrameInput,
        cat2: FrameInput,
        output_file: str | Path | None = None,
        *,
        lazy: bool = False,
        **params: Any,
    ) -> MatchRequest:
        """:meth:`from_params` for keywords a multi-catalogue caller already checked."""
        prior: list[str] = list(params.get("prior_columns") or [])
        extra_distance: dict[str, float] = dict(params.get("extra_distance_cols") or {})
        # Normalise extra_distance_cols values to float (may arrive as str/int).
        if extra_distance:
            extra_distance = {str(k): float(v) for k, v in extra_distance.items()}
        spec = MatchSpec(
            radius_arcsec=float(params.get("radius_arcsec", 1.0)),
            matcher=params.get("matcher") or "sky",
            max_error=float(params.get("max_error", 3.0)),
            join_type=params.get("join_type", "1and2"),
            find=params.get("find", "best"),
            prior_columns=prior,
            probabilistic=params.get("probabilistic", False),
            target_epoch=params.get("target_epoch"),
            pairwise_epochs=params.get("pairwise_epochs", False),
            diagnostics=params.get("diagnostics", False),
            filter_expr=params.get("filter_expr"),
            extra_distance_cols=extra_distance,
            lr_magnitude_column=params.get("lr_magnitude_column_2")
            or params.get("lr_magnitude_column"),
            lr_color_column=params.get("lr_color_column"),
            lr_q=float(params.get("lr_q", 0.8)),
            ml_color_columns=list(params.get("ml_color_columns") or []),
            ml_model_path=params.get("ml_model_path"),
            xgb_model_path=params.get("xgb_model_path"),
            macauff_flux_columns=list(params.get("macauff_flux_columns") or []),
            pm_prior=bool(params.get("pm_prior")),
            pm_prior_magnitude_column=params.get("pm_prior_magnitude_column"),
            fallback_policy=params.get("fallback_policy", "warn"),
        )
        return cls(
            cat1=cat1,
            cat2=cat2,
            spec=spec,
            output_file=output_file,
            lazy=lazy,
            memory_budget_bytes=params.get("memory_budget_bytes"),
            scratch_dir=params.get("scratch_dir"),
            partition_order=params.get("partition_order", "auto"),
            engine=params.get("engine", "auto"),
            id_join=bool(params.get("id_join")),
            id_column_1=params.get("id_column_1"),
            id_column_2=params.get("id_column_2"),
            side1=SideOverrides.from_params(params, 1),
            side2=SideOverrides.from_params(params, 2),
            ra=params.get("ra"),
            dec=params.get("dec"),
            radius_deg=params.get("radius_deg"),
            probabilistic=params.get("probabilistic", False),
        )


def _parse_columns(value: Any, name: str = "columns") -> list[str] | None:
    """Normalise a ``columns_*`` parameter: a comma-separated string or names."""
    if value is None:
        return None
    if isinstance(value, str):
        items = [c.strip() for c in value.split(",") if c.strip()]
    elif isinstance(value, Iterable):
        items = list(value)
    else:
        raise OptionError(f"{name} must be a comma-separated string or a list of column names")
    if not all(isinstance(item, str) and item for item in items):
        raise OptionError(f"{name} must name columns with nonempty strings")
    return items or None
