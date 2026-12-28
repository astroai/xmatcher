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
        spec=MatchSpec(radius_arcsec=2.0, match_method="scaled-positional-errors"),
        side2=SideOverrides(ra_column="RAJ2000", dec_column="DEJ2000"),
    )
    cm.crossmatch_request(req)
"""

from __future__ import annotations

import difflib
import inspect
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import MISSING, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

from . import capabilities
from .exceptions import OptionError, UnknownOptionError
from .inputs import column_names, number
from .matchers import MatchSpec, require_used_options
from .options import ENGINES, SIDE_SOURCE_OPTIONS
from .resolver import FrameInput

_Method = TypeVar("_Method", bound=Callable[..., Any])

# Per-catalogue keyword parameters, spelled ``<key>_<n>`` for catalogue n:
# the source options, the columns to keep, and secondary catalogue n's magnitude
# column for match_method="likelihood-ratio" / nway_match.
_SIDE_PARAM_KEYS = frozenset({*SIDE_SOURCE_OPTIONS, "columns", "lr_magnitude_column"})
_SPEC_TYPES = get_type_hints(MatchSpec)
#: Every other keyword of the ``CrossMatch`` match methods, with its type and
#: default: the :class:`MatchSpec` fields, then the options of the run.
MATCH_OPTIONS: dict[str, tuple[Any, Any]] = {
    **{
        f.name: (
            _SPEC_TYPES[f.name],
            f.default if f.default_factory is MISSING else f.default_factory(),
        )
        for f in fields(MatchSpec)
    },
    "engine": (str, "auto"),
    "id_join": (bool, False),
    "endpoint": (str | None, None),
    "cone_ra_deg": (float | None, None),
    "cone_dec_deg": (float | None, None),
    "cone_radius_deg": (float | None, None),
    "hats_split_rows": (int, 100_000),
    # bounded-memory matching
    "memory_budget_bytes": (int | None, None),
    "scratch_dir": (str | Path | None, None),
    "partition_order": (str | int, "auto"),
    # ray-union and ray-anchor, and the mirrors they read
    "no_sync": (bool, False),
    "force_sync": (bool, False),
    "sync_workers": (int | None, None),
    "rate_limit_rps": (float | None, None),
    "fresh_after": (float | None, None),
    "cache_root": (str | Path | None, None),
    "min_free_gib": (float | None, None),
    "task_rows": (int | None, None),
    "chunk_memory_gib": (float | None, None),
    "max_combinations_per_source": (int | None, None),
    "retries": (int, 0),
    "anchor_id_name": (str, "source_id"),
    "anchor_partitions": (str | Sequence[str | tuple[int, int]] | None, None),
    "read_threads": (int | None, None),
    "task_memory_scale": (float | None, None),
}
_SIDE_PARAM_RE = re.compile(r"^(?P<key>[a-z_]+)_(?P<side>[1-9][0-9]*)$")


def takes_match_options(
    only: Collection[str] = MATCH_OPTIONS, **defaults: Any
) -> Callable[[_Method], _Method]:
    """Give a match method that reads ``**params`` the signature of the options it takes.

    ``only`` are the options the method reads and ``defaults`` those whose
    default is its own. ``help()`` and completion then show them all;
    ``catalogue_options`` stands for the ``<key>_<n>`` keywords.
    """

    def decorate(method: _Method) -> _Method:
        signature = inspect.signature(method)
        shown = [
            p for p in signature.parameters.values() if p.kind is not inspect.Parameter.VAR_KEYWORD
        ]
        shown += [
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                default=defaults.get(name, default),
                annotation=annotation,
            )
            for name, (annotation, default) in MATCH_OPTIONS.items()
            if name in only and name not in signature.parameters
        ]
        shown.append(
            inspect.Parameter("catalogue_options", inspect.Parameter.VAR_KEYWORD, annotation=Any)
        )
        method.__signature__ = signature.replace(parameters=shown)  # type: ignore[attr-defined]
        return method

    return decorate


def _check_spill_options(
    memory_budget_bytes: int | None, scratch_dir: str | Path | None, partition_order: str | int
) -> None:
    """Raise when an option of bounded-memory matching is set without its budget."""
    if memory_budget_bytes is not None:
        return
    for name, given in (
        ("scratch_dir", scratch_dir is not None),
        ("partition_order", partition_order != "auto"),
    ):
        if given:
            raise OptionError(f"{name} has no effect without memory_budget_bytes.")


def check_split_rows(
    hats_split_rows: int | None, output_file: str | Path | None, engine: str | None = None
) -> None:
    """Raise when ``hats_split_rows`` is no row count, or there are no partitions for it to size."""
    if hats_split_rows in (None, MATCH_OPTIONS["hats_split_rows"][1]):
        return
    if hats_split_rows is not None and hats_split_rows < 1:
        raise OptionError(f"hats_split_rows must be at least 1, got {hats_split_rows}.")
    if str(engine or "").lower() in ("ray-union", "ray-anchor"):
        return  # it sizes the mirrors of TAP tables
    if Path(str(output_file or "").rstrip("/")).suffix.lower() != ".hats":
        raise OptionError(
            "hats_split_rows sizes the partitions of a HATS output; name the output '<name>.hats'."
        )


def check_engine(engine: str | None) -> str:
    """The engine's name in lower case, ``auto`` for ``None``; raise for an unknown one."""
    name = str(engine or "auto").lower()
    if name not in ENGINES:
        raise OptionError(f"engine must be one of {', '.join(ENGINES)}, got {engine!r}")
    return name


def check_match_params(
    params: dict[str, Any],
    *,
    method: str,
    n_catalogues: int,
    output_file: str | Path | None = None,
) -> None:
    """Reject keyword parameters no match method reads, or not with this output.

    ``**params`` would otherwise swallow a misspelling (``radius=5`` instead of
    ``radius_arcsec=5``) and run with the default. Per-catalogue keys must name
    an existing catalogue (``ra_column_3`` needs three inputs), and a switch
    must be a boolean: the string ``"false"`` is true.
    """
    check_engine(params.get("engine"))
    if method == "crossmatch_multi" and n_catalogues == 2:
        path = capabilities.method_path("crossmatch", params.get("engine"))  # one pairwise match
    else:
        path = capabilities.method_path(method, params.get("engine"))
    checked = ["pairwise_epochs", "diagnostics"]
    if path == "sequential" and n_catalogues == 2:
        checked.remove("diagnostics")  # its only step counts every row of catalogue 1
    capabilities.require(path, {option: bool(params.get(option)) for option in checked})
    unknown = []
    for key in params:
        if key in MATCH_OPTIONS:
            continue
        side = _SIDE_PARAM_RE.match(key)
        if side and side["key"] in _SIDE_PARAM_KEYS and int(side["side"]) <= n_catalogues:
            continue
        unknown.append(key)
    if not unknown:
        for key, value in params.items():
            if MATCH_OPTIONS.get(key, (None,))[0] is bool and not isinstance(value, bool | None):
                raise OptionError(f"{key} must be a boolean, got {value!r}")
        _check_spill_options(
            params.get("memory_budget_bytes"),
            params.get("scratch_dir"),
            params.get("partition_order", "auto"),
        )
        check_split_rows(params.get("hats_split_rows"), output_file, params.get("engine"))
        if params.get("lr_magnitude_column_1"):
            raise OptionError(
                "lr_magnitude_column_1 has no effect: likelihood ratios weigh the magnitudes of the "
                "other catalogues. lr_primary_magnitude_column names one of catalogue 1, for colours."
            )
        return
    known = [
        *MATCH_OPTIONS,
        *(f"{k}_{n}" for k in _SIDE_PARAM_KEYS for n in (1, 2)),
    ]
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
    """Right-ascension uncertainty column for local ``scaled-positional-errors`` matching."""

    dec_err_column: str | None = None
    """Declination uncertainty column for local ``scaled-positional-errors`` matching."""

    corr_column: str | None = None
    """RA/Dec uncertainty correlation column for ``error-ellipse`` matching."""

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
        """Return a dict suitable for ``CatalogueResolver.resolve_source(…, overrides=…)``."""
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
            columns=column_names(params.get(f"columns_{side}"), f"columns_{side}"),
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
    cone_ra_deg: float | None = None
    """Region centre RA (deg) for remote downloads."""

    cone_dec_deg: float | None = None
    """Region centre Dec (deg) for remote downloads."""

    cone_radius_deg: float | None = None
    """Region radius (deg) for remote downloads."""

    # --------------------------------------------------------------- Bayesian
    probabilistic: bool = False
    """Signal that Tier-3 Bayesian qualification should be attempted."""

    def __post_init__(self) -> None:
        region = (self.cone_ra_deg, self.cone_dec_deg, self.cone_radius_deg)
        if any(value is not None for value in region) and None in region:
            raise OptionError(
                "cone_ra_deg, cone_dec_deg and cone_radius_deg must be given together"
            )
        if self.cone_ra_deg is not None:
            self.cone_ra_deg = number(self.cone_ra_deg, "cone_ra_deg", "deg")
            self.cone_dec_deg = number(self.cone_dec_deg, "cone_dec_deg", "deg")
            self.cone_radius_deg = number(self.cone_radius_deg, "cone_radius_deg", "deg")
            if not -90.0 <= self.cone_dec_deg <= 90.0:
                raise OptionError(f"cone_dec_deg must be in [-90, 90], got {self.cone_dec_deg:g}")
            if not 0.0 < self.cone_radius_deg <= 180.0:
                raise OptionError(
                    f"cone_radius_deg must be in (0, 180], got {self.cone_radius_deg:g}"
                )
        _check_spill_options(self.memory_budget_bytes, self.scratch_dir, self.partition_order)
        self.engine = engine = check_engine(self.engine)
        if self.id_join and engine not in ("auto", "ray-union", "ray-anchor"):
            raise OptionError(
                f"engine={engine!r} has no effect with id_join, which matches identifiers."
            )
        if not isinstance(self.probabilistic, bool):
            raise OptionError("probabilistic must be a boolean")
        if self.probabilistic or self.spec.probabilistic:
            if self.id_join:
                raise OptionError("probabilistic scoring requires positional matching, not id_join")
            self.probabilistic = True
            if not self.spec.probabilistic:
                self.spec = replace(self.spec, probabilistic=True)
        require_used_options(self.spec, id_join=self.id_join)

    # ----------------------------------------------------------------- factory
    @classmethod
    def from_params(
        cls,
        cat1: FrameInput,
        cat2: FrameInput,
        output_file: str | Path | None = None,
        **params: Any,
    ) -> MatchRequest:
        """Build a ``MatchRequest`` from keyword arguments.

        Unknown keywords raise ``TypeError``, as for :meth:`CrossMatch.crossmatch`,
        and options of a run that a request does not hold (``cache_root``) an
        :class:`~xmatcher.exceptions.OptionError`.
        """
        check_match_params(
            params, method="MatchRequest.from_params", n_catalogues=2, output_file=output_file
        )
        held = {f.name for f in (*fields(MatchSpec), *fields(cls))}
        lost = [
            name
            for name, (_, default) in MATCH_OPTIONS.items()
            if name not in held and params.get(name, default) not in (None, default)
        ]
        if lost:
            raise OptionError(
                f"A MatchRequest does not hold {', '.join(lost)}: give it to CrossMatch.crossmatch."
            )
        return cls._from_checked_params(cat1, cat2, output_file, **params)

    @classmethod
    def _from_checked_params(
        cls,
        cat1: FrameInput,
        cat2: FrameInput,
        output_file: str | Path | None = None,
        **params: Any,
    ) -> MatchRequest:
        """:meth:`from_params` for keywords a multi-catalogue caller already checked."""
        extra_distance: dict[str, float] = dict(params.get("extra_distance_columns") or {})
        # Normalise extra_distance_columns values to float (may arrive as str/int).
        if extra_distance:
            extra_distance = {str(k): float(v) for k, v in extra_distance.items()}
        spec = MatchSpec(
            radius_arcsec=params.get("radius_arcsec", 1.0),
            match_method=params.get("match_method") or "angular-separation",
            max_normalized_offset=params.get("max_normalized_offset", 3.0),
            keep_rows=params.get("keep_rows", "matched"),
            matches=params.get("matches", "best"),
            prior_columns=params.get("prior_columns") or [],
            probabilistic=params.get("probabilistic", False),
            target_epoch=params.get("target_epoch"),
            pairwise_epochs=params.get("pairwise_epochs", False),
            diagnostics=params.get("diagnostics", False),
            post_match_filter=params.get("post_match_filter"),
            extra_distance_columns=extra_distance,
            lr_magnitude_column=params.get("lr_magnitude_column_2")
            or params.get("lr_magnitude_column"),
            lr_primary_magnitude_column=params.get("lr_primary_magnitude_column"),
            lr_counterpart_fraction=params.get("lr_counterpart_fraction"),
            ml_color_columns=params.get("ml_color_columns") or [],
            ml_model_path=params.get("ml_model_path"),
            xgb_model_path=params.get("xgb_model_path"),
            macauff_magnitude_columns=params.get("macauff_magnitude_columns") or [],
            pm_prior=bool(params.get("pm_prior")),
            pm_prior_magnitude_column=params.get("pm_prior_magnitude_column"),
            require_motion=params.get("require_motion", False),
        )
        return cls(
            cat1=cat1,
            cat2=cat2,
            spec=spec,
            output_file=output_file,
            memory_budget_bytes=params.get("memory_budget_bytes"),
            scratch_dir=params.get("scratch_dir"),
            partition_order=params.get("partition_order", "auto"),
            engine=params.get("engine", "auto"),
            id_join=bool(params.get("id_join")),
            id_column_1=params.get("id_column_1"),
            id_column_2=params.get("id_column_2"),
            side1=SideOverrides.from_params(params, 1),
            side2=SideOverrides.from_params(params, 2),
            cone_ra_deg=params.get("cone_ra_deg"),
            cone_dec_deg=params.get("cone_dec_deg"),
            cone_radius_deg=params.get("cone_radius_deg"),
            probabilistic=params.get("probabilistic", False),
        )
