"""Spatial and id match engines operating on polars frames.

Sky-match engines (drop-in alternatives):

* ``stilts`` – shells out to STILTS ``tmatch2`` (``angular-separation`` and ``scaled-positional-errors`` only),
  as an explicit reference engine; ``engine="auto"`` never selects it.
* ``astropy`` – ``match_to_catalog_sky`` / ``search_around_sky`` from astropy.
* ``fast``   – the in-memory engine and what ``engine="auto"`` selects:
  candidates from torchsky's exact declination-zone index (``SkyIndex``,
  ``match_within``, ``match_nearest``), then the matcher filters and rankings
  of this module.
* ``torchsky`` – torchsky ``crossmatch_sky`` directly. Geometry only:
  ``match_method='angular-separation'`` and ``match_method='scaled-positional-errors'`` (per-row radii).

All engines share an identical schema: source columns (left unchanged, right
collisions get a ``_2`` suffix) plus a true great-circle ``sep_arcsec``
column, and the same pairs: ``matches="best"`` keeps the lowest right row index
among equally good counterparts on every engine. ``id_join`` is a pure polars
relational join and is engine-agnostic.

Match criteria:

* ``angular-separation`` – pairs within ``radius_arcsec``.
* ``scaled-positional-errors`` – radial N-sigma matching from per-row positional errors.
* ``error-ellipse`` – full local 2D Mahalanobis matching, including declared
  correlations and target-epoch transported covariance when available.
* ``likelihood-ratio``, ``ml``, ``xgb``, ``auf``, ``macauff`` – candidates within the radius,
  ranked by the score of :mod:`xmatcher.scoring`.

With ``MatchSpec.prior_columns``, every matched pair of a geometric matcher
also gets ``p_match`` in [0, 1]: the positional evidence of
:func:`xmatcher.bayes.compute_p_match` plus, for each prior column, the
magnitude-difference log likelihood ratio that ``match_method="macauff"`` uses
(:func:`xmatcher.scoring._bayesian_qualify`).

Positions and their uncertainties come from :mod:`xmatcher.positions`, and
target-epoch positions from :func:`xmatcher.alignment.align_to_epoch`.
"""

import dataclasses
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields

import numpy as np
import polars as pl

from . import _torchsky, capabilities
from .alignment import (
    _report_missing_motion,
    _row_epochs_jyear,
    _space_motion_rows,
    align_to_epoch,
    epoch_source,
)
from .astro_utils import (
    validate_epoch_unit,
    validate_observer,
)
from .exceptions import CrossMatchError, InputError, OptionError
from .inputs import check_units, column_names, number
from .io_utils import close_columns
from .options import KEEP_ROWS, MATCH_METHODS, MATCHES
from .positions import (
    _MAX_RADIUS_ARCSEC,
    _MIN_RADIUS_ARCSEC,
    _chord_to_arcsec,
    _exact_zeros,
    _first_occurrence_indices,
    _pos_covariance,
    _pos_sigma_arcsec,
    _radec_to_xyz,
    _search_radius,
    _SkySearch,
)
from .results import (
    LOG_LR_COLUMN,
    PMATCH_COLUMN,
    RIGHT_SUFFIX,
    SCORE_COLUMNS,
    SEP_COLUMN,
    build_result,
    filter_error,
    pair_columns,
    result_names,
)
from .scoring import (
    _auf_score,
    _background_radius_arcsec,
    _bayesian_qualify,
    _likelihood_ratio_scoring,
    _macauff_score,
    _ml_classifier,
    _ml_score,
    _pick_best_per_primary,
)
from .sources import CatalogueSource, position_error_to_arcsec_factor

logger = logging.getLogger(__name__)

# Matchers that rank candidates by a score column of their own.
_SCORING_MATCHERS = frozenset(SCORE_COLUMNS)
# Modes that keep at most one pair per source on each side: the engines and
# scorers run with matches="all" and the admitted pairs are reduced afterwards.
_ONE_TO_ONE_MATCHES = frozenset({"unique", "mutual"})
# Above this many dominance rounds the one-to-one assignment finishes the
# remaining pairs with a sequential greedy pass (same result, bounded rounds).
_UNIQUE_MAX_ROUNDS = 64


@dataclass
class MatchSpec:
    radius_arcsec: float = 1.0
    # One of ``options.MATCH_METHODS``.
    match_method: str = "angular-separation"
    max_normalized_offset: float = 3.0  # N-sigma for scaled-positional-errors/error-ellipse
    # Magnitude column for Likelihood Ratio matcher (Sutherland & Saunders 1992).
    # Used to estimate the true-counterpart magnitude distribution q(m) and
    # background surface density n(m).  Required when match_method="likelihood-ratio".
    lr_magnitude_column: str | None = None
    # Optional primary-catalogue magnitude column for the LR matcher: the
    # photometric term becomes the pair colour ``secondary magnitude -
    # primary[lr_primary_magnitude_column]`` (e.g. W1 - G) instead of the secondary
    # magnitude alone.
    lr_primary_magnitude_column: str | None = None
    # Likelihood Ratio matcher: the fraction of primary sources that have a
    # detectable counterpart in the secondary catalogue.  None fits it to the
    # data.
    lr_counterpart_fraction: float | None = None
    # Photometric columns for the Random Forest ML matcher (match_method="ml").
    # Color differences |mag_L - mag_R| on these columns become features
    # alongside separation and local density.  Requires scikit-learn.
    ml_color_columns: list[str] = field(default_factory=list)
    # Path to save/load a pre-trained Random Forest model (joblib format).
    # When set and the file exists, the model is loaded and used for scoring
    # without re-training.  When set and the file does not exist, the model
    # is trained on-the-fly and saved to this path for future reuse.
    ml_model_path: str | None = None
    # Path to save/load a pre-trained XGBoost model (joblib format).
    # Mirrors ml_model_path for the XGBoost matcher (match_method="xgb").
    xgb_model_path: str | None = None
    # Magnitude columns, in both catalogues, for the macauff matcher
    # (match_method="macauff"): their differences are combined with the AUF
    # positional probability.
    macauff_magnitude_columns: list[str] = field(default_factory=list)
    # One of ``options.KEEP_ROWS``.
    keep_rows: str = "matched"
    # "best": each primary keeps its top-ranked counterpart (a counterpart may
    # serve several primaries). "all": every admitted pair. "unique": a greedy
    # one-to-one assignment, best-ranked pairs first, so each source on either
    # side appears at most once; a row whose best counterpart is taken gets its
    # best free one. "mutual": only the pairs that are the best of both their
    # rows (STILTS ``find=best``, TOPCAT's symmetric best match), a subset of
    # "unique".
    matches: str = "best"
    # Magnitude columns, in both catalogues, whose differences add a
    # photometric likelihood ratio to ``p_match``.
    prior_columns: list[str] = field(default_factory=list)
    # Request a positional-only ``p_match`` score even with no photometric
    # priors. Both catalogues must provide positional errors or explicit floors.
    probabilistic: bool = False
    # Epoch to propagate coordinates to before spatial matching (Julian year).
    # Requires pm_ra_column / pm_dec_column + epoch metadata on the catalogue.
    # Target-epoch scaled-positional-errors requires measured motion covariance or pm_prior.
    target_epoch: float | None = None
    # When True, a row away from ``target_epoch`` that cannot be moved (no
    # finite proper motion, or no epoch) is an error; by default it keeps its
    # catalogue position, with a warning.  Target-epoch scaled-positional-errors always
    # requires it.
    require_motion: bool = False
    # When True, sources that lack measured proper motions get a probabilistic
    # drift prior based on Galactic latitude (and optionally magnitude) instead
    # of being treated as stationary.  The drift uncertainty is added in
    # quadrature to the positional errors, inflating the match radius for
    # sources with large epoch baselines (Wilson 2023, RASTI 2, 1).
    pm_prior: bool = False
    # When set alongside pm_prior, the magnitude column is used to refine the
    # PM dispersion via a distance-proxy scale factor (brighter stars are
    # statistically closer → larger proper motion).  ``σ_μ`` is multiplied by
    # ``10^{-0.2 (mag - 15)}``, clipped to [0.3, 3.0].
    pm_prior_magnitude_column: str | None = None
    # Optional polars SQL expression applied as a boolean filter to the final
    # matched pairs, after the engine has reduced to ``matches="best"``: a best
    # match the filter rejects is dropped, not replaced by the next candidate.
    # Left-side column names are used as-is; right-side collisions gain a
    # ``_2`` suffix (e.g. ``abs(mag_g - mag_g_2) < 0.5``).
    post_match_filter: str | None = None
    # Extra columns for N-dimensional candidate ranking, mapping column name
    # to a dimensionless weight.  Columns are z-score normalized across the
    # union of both catalogues and appended to the 3-D Cartesian unit-sphere
    # embedding.  The spatial ``radius_arcsec`` is still enforced as a hard
    # bound; among candidates within that bound the nearest in N-d feature
    # space is chosen.
    extra_distance_columns: dict[str, float] = field(default_factory=dict)
    # Match every pair at the epoch of its row in the catalogue without proper
    # motions (e.g. 2MASS ``jdate``) instead of at one ``target_epoch``: the
    # catalogue with motions is propagated to each candidate's own epoch, and
    # an ``observer="earth"`` catalogue also gets the star's annual parallax at
    # that epoch.  Plain ``angular-separation`` matching only; output keeps catalogue
    # positions and ``separation`` is the per-pair epoch separation.
    pairwise_epochs: bool = False
    # Per-pair ambiguity columns over every admitted candidate:
    # n_within, second_sep_arcsec, shared_right_count, chance_match_prob.
    diagnostics: bool = False

    def __post_init__(self) -> None:
        self.radius_arcsec = number(self.radius_arcsec, "radius_arcsec", "arcsec")
        self.max_normalized_offset = number(self.max_normalized_offset, "max_normalized_offset")
        if self.lr_counterpart_fraction is not None:
            self.lr_counterpart_fraction = number(
                self.lr_counterpart_fraction, "lr_counterpart_fraction"
            )
        if self.target_epoch is not None:
            self.target_epoch = number(self.target_epoch, "target_epoch")
        if not 0.0 < self.radius_arcsec <= 648_000.0:
            raise OptionError("radius_arcsec must be in (0, 648000]")
        if self.max_normalized_offset <= 0.0:
            raise OptionError("max_normalized_offset must be positive")
        if (
            self.lr_counterpart_fraction is not None
            and not 0.0 <= self.lr_counterpart_fraction <= 1.0
        ):
            raise OptionError("lr_counterpart_fraction must be in [0, 1]")
        try:
            self.extra_distance_columns = {
                name: float(weight) for name, weight in self.extra_distance_columns.items()
            }
        except (AttributeError, TypeError, ValueError) as exc:
            raise OptionError(
                "extra_distance_columns must map column names to finite weights"
            ) from exc
        if any(
            not isinstance(name, str) or not name or not math.isfinite(weight) or weight < 0.0
            for name, weight in self.extra_distance_columns.items()
        ):
            raise OptionError(
                "extra_distance_columns must map nonempty names to finite nonnegative weights"
            )
        if self.match_method not in MATCH_METHODS:
            raise OptionError(
                f"match_method must be one of {', '.join(MATCH_METHODS)}, got {self.match_method!r}"
            )
        if self.extra_distance_columns and self.match_method in _SCORING_MATCHERS:
            raise OptionError(
                f"extra_distance_columns ranks pairs by an N-d distance and match_method="
                f"{self.match_method!r} by its score; use one or the other"
            )
        if self.keep_rows not in KEEP_ROWS:
            raise OptionError(
                f"keep_rows must be one of {', '.join(KEEP_ROWS)}, got {self.keep_rows!r}"
            )
        if self.matches not in MATCHES:
            raise OptionError(f"matches must be one of {', '.join(MATCHES)}, got {self.matches!r}")
        for name in (
            "probabilistic",
            "pairwise_epochs",
            "diagnostics",
            "pm_prior",
            "require_motion",
        ):
            if not isinstance(getattr(self, name), bool):
                raise OptionError(f"{name} must be a boolean")
        for name in ("prior_columns", "ml_color_columns", "macauff_magnitude_columns"):
            setattr(self, name, column_names(getattr(self, name), name) or [])
        if self.pairwise_epochs:
            if self.target_epoch is not None:
                raise OptionError(
                    "pairwise_epochs and target_epoch are exclusive: pairwise matching "
                    "moves each pair to its own row's epoch"
                )
            if self.match_method != "angular-separation":
                raise OptionError("pairwise_epochs supports match_method='angular-separation' only")
            if self.extra_distance_columns:
                raise OptionError("pairwise_epochs does not support extra_distance_columns")
            if self.pm_prior:
                raise OptionError(
                    "pm_prior widens positional errors at target_epoch; "
                    "pairwise_epochs has no target epoch"
                )
        if self.pm_prior and self.target_epoch is None:
            raise OptionError(
                "pm_prior widens positional errors at target_epoch and requires target_epoch"
            )
        if self.pm_prior and not self.uses_errors:
            raise OptionError(
                f"pm_prior widens positional errors, which match_method={self.match_method!r} does not use"
            )
        if self.pm_prior_magnitude_column and not self.pm_prior:
            raise OptionError("pm_prior_magnitude_column requires pm_prior")

    @property
    def uses_errors(self) -> bool:
        """Whether the match reads positional errors."""
        return (
            self.match_method in ("scaled-positional-errors", "error-ellipse", "likelihood-ratio")
            or self.probabilistic
            or bool(self.prior_columns)
        )


# The matchers that read each matcher-specific option.
_MATCHER_OPTIONS: dict[str, tuple[str, ...]] = {
    "max_normalized_offset": ("scaled-positional-errors", "error-ellipse"),
    "lr_magnitude_column": ("likelihood-ratio",),
    "lr_primary_magnitude_column": ("likelihood-ratio",),
    "lr_counterpart_fraction": ("likelihood-ratio",),
    "ml_color_columns": ("ml", "xgb"),
    "ml_model_path": ("ml",),
    "xgb_model_path": ("xgb",),
    "macauff_magnitude_columns": ("macauff",),
}
# The options an ID join reads.
_ID_JOIN_OPTIONS = frozenset({"keep_rows", "post_match_filter"})


def require_used_options(spec: MatchSpec, *, id_join: bool = False) -> None:
    """Raise when ``spec`` sets an option its match would not read."""
    default = MatchSpec()
    changed = [
        f.name for f in fields(MatchSpec) if getattr(spec, f.name) != getattr(default, f.name)
    ]
    if id_join:
        unused = [name for name in changed if name not in _ID_JOIN_OPTIONS]
        if unused:
            raise OptionError(f"id_join matches identifiers and does not use {', '.join(unused)}.")
        return
    for name in changed:
        matchers = _MATCHER_OPTIONS.get(name)
        if matchers and spec.match_method not in matchers:
            raise OptionError(
                f"{name} has no effect with match_method={spec.match_method!r}; it is an option of "
                + " and ".join(f"match_method={m!r}" for m in matchers)
                + "."
            )
    if spec.require_motion and spec.target_epoch is None and not spec.pairwise_epochs:
        raise OptionError(
            "require_motion refuses rows that cannot be moved, and nothing is moved without "
            "target_epoch or pairwise_epochs."
        )
    if spec.extra_distance_columns and spec.matches == "all":
        raise OptionError(
            "extra_distance_columns ranks the candidates of a source, and matches='all' keeps them "
            "all; use matches='best', 'unique' or 'mutual'."
        )


# --------------------------------------------------------------------------- #
# polars helpers
# --------------------------------------------------------------------------- #
def _validate_coordinate_frames(
    sources: list[CatalogueSource],
    *,
    target_epoch: float | None = None,
    id_join: bool = False,
    pairwise_epochs: bool = False,
) -> None:
    """Reject comparisons requiring a coordinate transform this matcher lacks."""
    if id_join:
        return
    for source in sources:
        check_units(source)
        validate_epoch_unit(source.epoch_unit)
        validate_observer(source.observer)
        position_error_to_arcsec_factor(source.pos_err_units)
        error = source.default_pos_error_arcsec
        if error is not None and not (math.isfinite(error) and error >= 0):
            raise OptionError(
                f"default_pos_error_arcsec must be a non-negative number of arcseconds; '{source.name}' "
                f"has {error:g}."
            )
    frames = set()
    for source in sources:
        if (
            not isinstance(source.frame, str)
            or not source.frame
            or source.frame != source.frame.strip()
        ):
            raise CrossMatchError(f"Catalogue '{source.name}' needs a declared coordinate frame")
        frames.add(source.frame.lower())
    if len(frames) > 1:
        raise CrossMatchError(
            "Cannot match different coordinate frames; transform inputs to one frame first"
        )
    if target_epoch is not None and frames != {"icrs"}:
        raise CrossMatchError("Target-epoch propagation requires ICRS coordinates")
    if pairwise_epochs and frames != {"icrs"}:
        raise CrossMatchError("Pairwise-epoch propagation requires ICRS coordinates")


# --------------------------------------------------------------------------- #
# positional errors (for scaled-positional-errors / error-ellipse sigma criterion)
# --------------------------------------------------------------------------- #
def _has_error_info(src: CatalogueSource) -> bool:
    return (
        bool(src.ra_err_column and src.dec_err_column)
        or bool(src.astrometric_covariance_columns)
        or src.default_pos_error_arcsec is not None
    )


def require_error_columns(
    spec: MatchSpec, left_src: CatalogueSource, right_src: CatalogueSource
) -> None:
    """Raise when the catalogues lack the positional errors ``spec`` needs.

    ``scaled-positional-errors``, ``error-ellipse``, ``likelihood-ratio`` and the match
    probability need positional errors (error columns, an astrometric covariance or
    a default error) on both catalogues.  Every path checks them here once, whether
    or not a pair is found.
    """
    if spec.match_method in ("scaled-positional-errors", "error-ellipse", "likelihood-ratio"):
        needs = f"match_method={spec.match_method!r} needs"
    elif spec.probabilistic:
        needs = "probabilistic=True needs"
    elif spec.prior_columns:
        needs = "prior_columns need"
    else:
        return
    missing = [
        (n, src) for n, src in enumerate((left_src, right_src), start=1) if not _has_error_info(src)
    ]
    if missing:
        raise OptionError(
            f"{needs} the positional errors of both catalogues; "
            f"{' and '.join(f'catalogue {n} ({src.name!r})' for n, src in missing)} "
            f"{'has' if len(missing) == 1 else 'have'} none. Set "
            + "; ".join(
                f"ra_err_column_{n} and dec_err_column_{n} (or default_pos_error_arcsec_{n})"
                for n, _ in missing
            )
            + "."
        )


def _error_columns(src: CatalogueSource) -> list[str]:
    """The positional-error columns ``src`` declares."""
    names = [src.ra_err_column, src.dec_err_column, src.corr_column]
    names.extend((src.astrometric_covariance_columns or {}).values())
    return [name for name in names if name]


def _motion_columns(src: CatalogueSource) -> list[str]:
    """The epoch and motion columns ``src`` declares."""
    names = [
        src.epoch_column,
        src.pm_ra_column,
        src.pm_dec_column,
        src.parallax_column,
        src.radial_velocity_column,
    ]
    return [name for name in names if name]


def require_positions(src: CatalogueSource, columns: Iterable[str]) -> None:
    """Raise unless the RA and Dec columns of ``src``, which has ``columns``, are known."""
    if src.ra_column and src.dec_column:
        return
    names = list(columns)
    listed = ", ".join(names[:12]) + (", ..." if len(names) > 12 else "")
    raise InputError(
        f"Cannot tell the RA and Dec columns of '{src.name}' (columns: {listed}); "
        "name them with ra_column and dec_column.",
        source=src.name,
    )


def match_columns(src: CatalogueSource, spec: MatchSpec, *, side: int) -> dict[str, str]:
    """The columns of one catalogue a match with ``spec`` reads, with their roles.

    ``side`` is 0 for the primary and 1 for the secondary catalogue.  Column
    projection (``columns_1``/``columns_2``) always keeps these, and
    :func:`sky_match` requires them to exist.  ``pm_prior_magnitude_column``
    is checked separately: either catalogue may hold it.
    """
    needed: dict[str, str] = {}

    def need(names: Iterable[str | None], role: str) -> None:
        for name in names:
            if name:
                needed.setdefault(name, role)

    moves = spec.pairwise_epochs or (
        spec.target_epoch is not None
        and bool(src.pm_ra_column or src.pm_dec_column or spec.pm_prior)
    )
    need([src.ra_column, src.dec_column], "coordinate")
    if spec.uses_errors:
        need(_error_columns(src), "positional error")
    if moves:
        need(_motion_columns(src), "epoch/motion")
    elif spec.target_epoch is not None and src.epoch is None:
        # Without a catalogue epoch each row's own dates it: the alignment
        # reads it to report the rows away from the target that cannot move.
        need([src.epoch_column], "epoch/motion")
    need(spec.prior_columns, "prior_columns")
    need(spec.extra_distance_columns, "extra_distance_columns")
    if spec.match_method in ("ml", "xgb"):
        need(spec.ml_color_columns, "ml_color_columns")
    if spec.match_method == "macauff":
        need(spec.macauff_magnitude_columns, "macauff_magnitude_columns")
    if spec.match_method == "likelihood-ratio":
        need(
            [spec.lr_magnitude_column if side == 1 else spec.lr_primary_magnitude_column],
            "likelihood-ratio",
        )
    return needed


def require_columns(
    needed: Iterable[tuple[CatalogueSource, Iterable[str], Mapping[str, str]]],
) -> None:
    """Raise when a column a match reads is missing from its catalogue.

    ``needed`` holds each catalogue's source, the columns it has, and the
    columns to read with their roles (:func:`match_columns`).
    """
    problems = []
    for src, available, columns in needed:
        names = set(available)
        for column, role in columns.items():
            if column in names:
                continue
            close = close_columns(column, names)
            hint = f"; did you mean {', '.join(close)}?" if close else ""
            problems.append(f"'{src.name}' has no column '{column}' ({role}{hint})")
    if problems:
        raise InputError("; ".join(problems) + ".")


def _require_declared_columns(
    left_columns: Iterable[str],
    right_columns: Iterable[str],
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
) -> None:
    """Raise when a column the request reads is missing from the data."""
    left_columns, right_columns = set(left_columns), set(right_columns)
    prior = spec.pm_prior_magnitude_column
    if prior and prior not in left_columns | right_columns:
        raise InputError(
            f"pm_prior_magnitude_column '{prior}' is in neither '{left_src.name}' nor "
            f"'{right_src.name}'."
        )
    require_columns(
        [
            (left_src, left_columns, match_columns(left_src, spec, side=0)),
            (right_src, right_columns, match_columns(right_src, spec, side=1)),
        ]
    )


def _skyellipse_search_radius(
    cov_l: tuple[np.ndarray, np.ndarray, np.ndarray],
    cov_r: tuple[np.ndarray, np.ndarray, np.ndarray],
    max_normalized_offset: float,
    radius_arcsec: float | None = None,
) -> float:
    """Search radius (arcsec) that holds every pair the error-ellipse criterion can accept.

    The largest eigenvalue of any combined covariance bounds the search radius.
    We use the maximum across all rows as a conservative search bound, capped
    at ``radius_arcsec`` (the hard separation ceiling) when one is given.
    """
    sra2_l, sde2_l, rho_l = cov_l
    sra2_r, sde2_r, rho_r = cov_r
    max_sra2 = float(np.nanmax(sra2_l)) + float(np.nanmax(sra2_r))
    max_sde2 = float(np.nanmax(sde2_l)) + float(np.nanmax(sde2_r))
    # Conservative bound: the trace a+c is an upper bound on the max eigenvalue
    # of a 2×2 positive-semidefinite matrix (λ_max ≤ a+c).  Using max(a,c)
    # alone would under-estimate when the off-diagonal (ρ·σ_ra·σ_dec) is large.
    # We also add the worst-case off-diagonal term for extra safety.
    max_cov = math.sqrt(max(max_sra2, 0.0) * max(max_sde2, 0.0))
    max_eig = max_sra2 + max_sde2 + max_cov
    search_radius_arcsec = max_normalized_offset * math.sqrt(max(max_eig, 0.0))
    if radius_arcsec is not None:
        search_radius_arcsec = min(search_radius_arcsec, float(radius_arcsec))
    return _search_radius(max(search_radius_arcsec, _MIN_RADIUS_ARCSEC))


def _mahalanobis_pairwise(
    delta_ra: np.ndarray,
    delta_dec: np.ndarray,
    sra2_l: np.ndarray,
    sde2_l: np.ndarray,
    rho_l: np.ndarray,
    sra2_r: np.ndarray,
    sde2_r: np.ndarray,
    rho_r: np.ndarray,
) -> np.ndarray:
    """Mahalanobis distance squared for error-ellipse pairs.

    For each pair with combined covariance C = C_left + C_right, computes
    ``d² = Δᵀ·C⁻¹·Δ`` where Δ = (delta_ra, delta_dec) in arcsec.

    Returns an array of d² values.  Pairs with singular covariance get inf,
    or 0 at exactly the same position.
    """
    # Combined covariance parameters.
    sra2 = sra2_l + sra2_r
    sde2 = sde2_l + sde2_r
    cov_ra_dec = rho_l * np.sqrt(sra2_l * sde2_l) + rho_r * np.sqrt(sra2_r * sde2_r)

    det = sra2 * sde2 - cov_ra_dec**2
    safe = np.where(det > 1e-30, det, np.inf)

    # C⁻¹ = [[sde2, -cov], [-cov, sra2]] / det
    inv11 = sde2 / safe
    inv22 = sra2 / safe
    inv12 = -cov_ra_dec / safe

    d2 = inv11 * delta_ra**2 + 2.0 * inv12 * delta_ra * delta_dec + inv22 * delta_dec**2
    d2[np.isfinite(d2) & (d2 < 0)] = 0.0  # clamp tiny negatives from floating point
    d2 = np.where((det > 1e-30) & np.isfinite(d2), d2, np.inf)
    return np.where((delta_ra == 0.0) & (delta_dec == 0.0), 0.0, d2)


def _local_basis(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit east and north vectors (shape ``(n, 3)``) of the local tangent plane."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    sin_ra, cos_ra = np.sin(ra), np.cos(ra)
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    east = np.stack((-sin_ra, cos_ra, np.zeros_like(ra)), axis=-1)
    north = np.stack((-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec), axis=-1)
    return east, north


def _over_limit(seps: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """``seps`` over each pair's error limit: 0 for a coincident pair, also without errors."""
    beyond = np.where(seps > 0.0, np.inf, 0.0)
    return np.divide(seps, limit, out=beyond, where=limit > 0.0)


def _skyellipse_d2(
    l_ra: np.ndarray,
    l_dec: np.ndarray,
    r_ra: np.ndarray,
    r_dec: np.ndarray,
    cov_l: tuple[np.ndarray, ...],
    cov_r: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Pairwise Mahalanobis d² of aligned pair arrays, valid all over the sphere.

    ``cov_*`` are per-pair ``(sigma_sq_ra, sigma_sq_dec, rho)`` in arcsec² on
    each source's own (east, north) axes.  The offset is the exact
    great-circle separation resolved on the tangent plane at the pair's
    midpoint, and each covariance is rotated from its source's axes onto that
    plane.  ``ΔRA·cos(mean Dec)`` is wrong near the poles, where the RA
    difference of a close pair approaches 180° and the two sources' east axes
    are no longer parallel.
    """
    l_xyz = _radec_to_xyz(l_ra, l_dec)
    r_xyz = _radec_to_xyz(r_ra, r_dec)
    mid = l_xyz + r_xyz
    norm = np.linalg.norm(mid, axis=-1, keepdims=True)
    mid = np.where(norm > 0.0, mid / np.where(norm > 0.0, norm, 1.0), l_xyz)
    mid_ra = np.degrees(np.arctan2(mid[:, 1], mid[:, 0]))
    mid_dec = np.degrees(np.arcsin(np.clip(mid[:, 2], -1.0, 1.0)))
    east_m, north_m = _local_basis(mid_ra, mid_dec)

    # (r_l - r_r) is orthogonal to the midpoint, so its projection has the
    # chord length; rescale it to the great-circle arc.
    delta = l_xyz - r_xyz
    chord = np.linalg.norm(delta, axis=-1)
    arc = 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))
    scale = np.divide(arc, chord, out=np.ones_like(chord), where=chord > 0.0)
    scale *= math.degrees(1.0) * 3600.0
    delta_east = np.einsum("ij,ij->i", delta, east_m) * scale
    delta_north = np.einsum("ij,ij->i", delta, north_m) * scale

    def rotated(
        ra: np.ndarray, dec: np.ndarray, cov: tuple[np.ndarray, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sra2, sde2, rho = (np.asarray(values, dtype=float) for values in cov)
        east_s, north_s = _local_basis(ra, dec)
        # Rows of M express the midpoint axes in the source's (east, north).
        m11 = np.einsum("ij,ij->i", east_m, east_s)
        m12 = np.einsum("ij,ij->i", east_m, north_s)
        m21 = np.einsum("ij,ij->i", north_m, east_s)
        m22 = np.einsum("ij,ij->i", north_m, north_s)
        cross = rho * np.sqrt(sra2 * sde2)
        xx = m11 * m11 * sra2 + 2.0 * m11 * m12 * cross + m12 * m12 * sde2
        yy = m21 * m21 * sra2 + 2.0 * m21 * m22 * cross + m22 * m22 * sde2
        xy = m11 * m21 * sra2 + (m11 * m22 + m12 * m21) * cross + m12 * m22 * sde2
        denominator = np.sqrt(xx * yy)
        rho_m = np.divide(xy, denominator, out=np.zeros_like(xy), where=denominator > 0.0)
        return xx, yy, rho_m

    return _mahalanobis_pairwise(
        delta_east,
        delta_north,
        *rotated(l_ra, l_dec, cov_l),
        *rotated(r_ra, r_dec, cov_r),
    )


def _best_per_primary(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the lowest-*scores* candidate per primary row (deterministic ties).

    Ties on *scores* fall back to the smallest separation, then the smallest
    right index, so repeated runs and different engines agree.  Returns the
    three arrays in ascending primary-row order.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps
    order = np.lexsort((right_idx, seps, scores, left_idx))
    best = order[_first_occurrence_indices(left_idx[order])]
    best.sort()
    return left_idx[best], right_idx[best], seps[best]


def _lowest_duplicate(right_idx: np.ndarray, r_ra: np.ndarray, r_dec: np.ndarray) -> np.ndarray:
    """Replace each right index by the lowest right row at the identical position.

    Nearest-neighbour queries (``cKDTree.query``, ``match_to_catalog_sky``)
    return an arbitrary member of a set of exact-duplicate counterparts.
    Duplicates are at the same distance, so mapping to the lowest row index
    changes no separation and gives every engine the same ``matches="best"``
    tie-break as :func:`_best_per_primary` (lowest right index).
    """
    if right_idx.size == 0:
        return right_idx
    positions = pl.DataFrame({"ra": r_ra, "dec": r_dec})
    dup_rows = np.flatnonzero(positions.is_duplicated().to_numpy())
    if dup_rows.size == 0:
        return right_idx
    lowest = np.arange(len(r_ra), dtype=np.int64)
    lowest[dup_rows] = (
        positions[dup_rows]
        .with_columns(row=pl.Series(dup_rows))
        .select(pl.col("row").min().over("ra", "dec"))
        .to_series()
        .to_numpy()
    )
    return lowest[right_idx]


def _skyerr_pair_filter(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    lsig: np.ndarray,
    rsig: np.ndarray,
    max_normalized_offset: float,
    *,
    matches: str,
    radius_arcsec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the per-row N-sigma criterion to candidate pairs.

    ``scaled-positional-errors`` matches a pair iff ``sep <= max_normalized_offset * (sigma_l + sigma_r)``,
    bounded by the requested ``radius_arcsec`` when one is supplied.  Without
    that bound a single corrupted error in the catalogue (some PS1 rows carry
    errors of hundreds of arcseconds) would accept unrelated counterparts far
    outside the requested radius.  The engine's spatial bound is built from
    the *global* sigma maxima as a candidate pre-filter only; applying the
    criterion per row (as ``astropy``, ``stilts``, ``torchsky`` and the
    bounded-memory spill path do) keeps every engine on the same pair set.
    Rows with a non-finite per-row sigma are rejected — an unknown uncertainty
    is not an infinite acceptance radius.

    With ``matches="best"`` the surviving candidates are ranked by *normalised*
    separation ``sep / (sigma_l + sigma_r)``, matching astropy's score, then
    reduced to one row per primary source.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps
    limit = max_normalized_offset * (lsig[left_idx] + rsig[right_idx])
    if radius_arcsec is not None:
        limit = np.minimum(limit, float(radius_arcsec))
    keep = np.isfinite(limit) & np.isfinite(seps) & (seps <= limit)
    left_idx, right_idx, seps, limit = (
        left_idx[keep],
        right_idx[keep],
        seps[keep],
        limit[keep],
    )
    if matches != "best" or left_idx.size == 0:
        return left_idx, right_idx, seps
    scores = _over_limit(seps, limit)
    return _best_per_primary(left_idx, right_idx, seps, scores)


def _skyellipse_pair_filter(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    l_ra: np.ndarray,
    l_dec: np.ndarray,
    r_ra: np.ndarray,
    r_dec: np.ndarray,
    cov_l: tuple[np.ndarray, np.ndarray, np.ndarray],
    cov_r: tuple[np.ndarray, np.ndarray, np.ndarray],
    max_normalized_offset: float,
    *,
    matches: str,
    radius_arcsec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the per-pair 2-D Mahalanobis d² <= max_normalized_offset² criterion.

    Shared across the numerical engines so every engine evaluates
    identical error-ellipse geometry and tie-breaking.  ``radius_arcsec`` is
    the hard separation ceiling: as for ``scaled-positional-errors``, the error criterion may
    only narrow the requested radius, so one corrupt error ellipse cannot
    accept an unrelated counterpart far outside it.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps
    d2 = _skyellipse_d2(
        l_ra[left_idx],
        l_dec[left_idx],
        r_ra[right_idx],
        r_dec[right_idx],
        tuple(values[left_idx] for values in cov_l),
        tuple(values[right_idx] for values in cov_r),
    )
    keep = np.isfinite(d2) & (d2 <= max_normalized_offset**2)
    if radius_arcsec is not None:
        keep &= seps <= float(radius_arcsec)
    left_idx, right_idx, seps, d2 = (
        left_idx[keep],
        right_idx[keep],
        seps[keep],
        d2[keep],
    )
    if matches == "best" and left_idx.size > 0:
        return _best_per_primary(left_idx, right_idx, seps, d2)
    return left_idx, right_idx, seps


# --------------------------------------------------------------------------- #
# N-dimensional feature helpers
# --------------------------------------------------------------------------- #
def _build_nd_features(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    df: pl.DataFrame,
    extra_cols: dict[str, float],
    union_mean: dict[str, tuple[float, float]] | None = None,
    union_df: pl.DataFrame | None = None,
) -> tuple[np.ndarray, dict[str, tuple[float, float]] | None]:
    """Build N-d feature array: [x, y, z] + z-score normalised columns.

    Returns ``(features, stats)`` where *stats* maps column name to
    ``(mean, std)`` for reuse across left/right sides.  When *union_mean* is
    provided (from a previous call on the other side), the same normalisation
    constants are reused instead of being recomputed.
    """
    xyz = _radec_to_xyz(ra_deg, dec_deg)
    if not extra_cols:
        return xyz, None

    extra_parts: list = []
    stats: dict[str, tuple[float, float]] = {}
    for col, weight in extra_cols.items():
        frames = (df,) if union_df is None else (df, union_df)
        if any(col not in frame.columns for frame in frames):
            raise CrossMatchError(f"Requested extra distance column {col!r} is missing.")
        try:
            arrays = [frame[col].to_numpy().astype(float) for frame in frames]
        except (TypeError, ValueError) as exc:
            raise CrossMatchError(
                f"Requested extra distance column {col!r} must contain numeric values."
            ) from exc
        if any(not np.isfinite(values).all() for values in arrays):
            raise CrossMatchError(
                f"Requested extra distance column {col!r} must contain only finite values."
            )
        vals = arrays[0]
        if union_mean is not None and col in union_mean:
            mean, std = union_mean[col]
        else:
            values = vals if len(arrays) == 1 else np.concatenate(arrays)
            with np.errstate(over="ignore", invalid="ignore"):
                mean = float(np.mean(values))
                std = float(np.std(values))
            if std == 0:
                std = 1.0
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
            raise CrossMatchError(
                f"Requested extra distance column {col!r} cannot be normalized finitely."
            )
        stats[col] = (mean, std)
        with np.errstate(over="ignore", invalid="ignore"):
            norm = ((vals - mean) / std) * weight
        if not np.isfinite(norm).all():
            raise CrossMatchError(
                f"Normalized extra distance column {col!r} must contain only finite values."
            )
        extra_parts.append(norm.reshape(-1, 1))

    features = np.hstack([xyz] + extra_parts)
    return features, stats


# Module-level configuration — tunable for benchmarking / memory tuning.
_ND_CHUNK_SIZE = 50_000


def _rank_nd_candidates(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    l_ra: np.ndarray,
    l_dec: np.ndarray,
    r_ra: np.ndarray,
    r_dec: np.ndarray,
    left: pl.DataFrame,
    right: pl.DataFrame,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select the N-dimensional nearest candidate per primary source.

    Used by ``fast`` and ``ray`` whenever ``spec.extra_distance_columns``
    is set with ``matches="best"``.  Evaluates N-d Euclidean distance in chunks of
    ``_ND_CHUNK_SIZE`` candidate pairs to bound memory.
    """
    if left_idx.size == 0 or not spec.extra_distance_columns or spec.matches != "best":
        return left_idx, right_idx, seps
    nd_dists = _nd_distances(left_idx, right_idx, l_ra, l_dec, r_ra, r_dec, left, right, spec)
    return _best_per_primary(left_idx, right_idx, seps, nd_dists)


def _nd_distances(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    l_ra: np.ndarray,
    l_dec: np.ndarray,
    r_ra: np.ndarray,
    r_dec: np.ndarray,
    left: pl.DataFrame,
    right: pl.DataFrame,
    spec: MatchSpec,
) -> np.ndarray:
    """N-d Euclidean distance of each candidate pair (``extra_distance_columns``).

    Evaluated in chunks of ``_ND_CHUNK_SIZE`` pairs to bound memory.
    """
    l_feat, stats = _build_nd_features(
        l_ra, l_dec, left, spec.extra_distance_columns, union_df=right
    )
    r_feat, _ = _build_nd_features(
        r_ra, r_dec, right, spec.extra_distance_columns, union_mean=stats
    )

    n_pairs = left_idx.size
    nd_dists = np.empty(n_pairs, dtype=float)
    chunk_size = max(1, _ND_CHUNK_SIZE)
    for start in range(0, n_pairs, chunk_size):
        end = min(start + chunk_size, n_pairs)
        diff = r_feat[right_idx[start:end]] - l_feat[left_idx[start:end]]
        nd_dists[start:end] = np.linalg.norm(diff, axis=-1)
    return nd_dists


def _pair_order(
    left_idx: np.ndarray, right_idx: np.ndarray, seps: np.ndarray, rank: np.ndarray
) -> np.ndarray:
    """Argsort by (rank, separation, right row, left row); non-finite ranks last.

    Equal to ``np.lexsort((left_idx, right_idx, seps, rank))``, but sorts on
    the rank alone and runs the full four-key sort only inside blocks of tied
    ranks, which are rare for float scores.
    """
    finite_rank = np.where(np.isfinite(rank), rank, np.inf)
    order = np.argsort(finite_rank, kind="stable")
    sorted_rank = finite_rank[order]
    tied = sorted_rank[1:] == sorted_rank[:-1]
    if not tied.any():
        return order
    in_tie = np.zeros(order.size, dtype=bool)
    in_tie[1:] |= tied
    in_tie[:-1] |= tied
    block = np.cumsum(np.concatenate(([True], ~tied)))
    where = np.flatnonzero(in_tie)
    sub = order[where]
    order[where] = sub[np.lexsort((left_idx[sub], right_idx[sub], seps[sub], block[where]))]
    return order


def _one_to_one(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    rank: np.ndarray,
    *,
    mutual: bool = False,
) -> np.ndarray:
    """Positions of a greedy one-to-one assignment of candidate pairs.

    Pairs are taken best first (lowest *rank*, then smallest separation, then
    lowest right row, then lowest left row) and a pair is kept only when
    neither of its rows is already taken, so a row whose best counterpart went
    to a better pair takes its best free one. Non-finite ranks sort last.

    ``mutual=True`` (``matches="mutual"``) keeps only the first round below: the
    pairs that are the best of both their rows, as STILTS ``find=best`` does.
    A row whose best counterpart prefers another row stays unmatched.

    Under that strict order the greedy result equals the result of repeatedly
    keeping every *locally dominant* pair (the best remaining pair of both its
    rows) and removing the pairs that share a row with them, so each round is
    vectorised. The global best pair is always dominant, so every round makes
    progress; after ``_UNIQUE_MAX_ROUNDS`` rounds the rest is finished with a
    sequential pass in the same order. Returned positions are sorted by
    primary row.
    """
    n = left_idx.size
    if n == 0:
        return np.array([], dtype=np.int64)
    left_idx = np.asarray(left_idx, dtype=np.int64)
    right_idx = np.asarray(right_idx, dtype=np.int64)
    # ``cand`` is kept in that order, so it never needs re-sorting.
    cand = _pair_order(left_idx, right_idx, np.asarray(seps, dtype=float), rank)
    # Row -> first position in ``cand`` and "row taken" flags, by direct indexing.
    no_pos = np.iinfo(np.int64).max
    first_of_l = np.full(int(left_idx.max()) + 1, no_pos, dtype=np.int64)
    first_of_r = np.full(int(right_idx.max()) + 1, no_pos, dtype=np.int64)
    taken_l = np.zeros(first_of_l.size, dtype=bool)
    taken_r = np.zeros(first_of_r.size, dtype=bool)
    kept: list[np.ndarray] = []
    for _ in range(1 if mutual else _UNIQUE_MAX_ROUNDS):
        if cand.size == 0:
            break
        li, ri = left_idx[cand], right_idx[cand]
        positions = np.arange(cand.size, dtype=np.int64)
        # Each row's first (best) remaining position. ``ufunc.at`` is defined
        # for repeated indices; plain fancy assignment is not.
        first_of_l[li] = no_pos
        first_of_r[ri] = no_pos
        np.minimum.at(first_of_l, li, positions)
        np.minimum.at(first_of_r, ri, positions)
        dominant = (first_of_l[li] == positions) & (first_of_r[ri] == positions)
        chosen = cand[dominant]
        kept.append(chosen)
        taken_l[left_idx[chosen]] = True
        taken_r[right_idx[chosen]] = True
        cand = cand[~(taken_l[li] | taken_r[ri])]
    else:
        if cand.size and not mutual:
            used_l: set[int] = set()
            used_r: set[int] = set()
            rest = []
            for pos, l_row, r_row in zip(
                cand.tolist(), left_idx[cand].tolist(), right_idx[cand].tolist(), strict=True
            ):
                if l_row in used_l or r_row in used_r:
                    continue
                used_l.add(l_row)
                used_r.add(r_row)
                rest.append(pos)
            kept.append(np.asarray(rest, dtype=np.int64))
    positions = np.concatenate(kept) if kept else np.array([], dtype=np.int64)
    return positions[np.argsort(left_idx[positions], kind="stable")]


def _unique_rank(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
    score: np.ndarray | None,
) -> np.ndarray:
    """Per-pair rank (lower is better) that ``matches="best"`` uses, for ``unique`` and ``mutual``.

    ``extra_distance_columns`` (geometric matchers only) rank by the N-d
    distance; scoring matchers rank by their score, descending; ``scaled-positional-errors`` by separation over
    the pair's limit; ``error-ellipse`` by Mahalanobis d²; ``angular-separation`` by separation.
    """
    if left_idx.size == 0:
        return np.array([], dtype=float)
    l_ra = left[left_src.ra_column].to_numpy()
    l_dec = left[left_src.dec_column].to_numpy()
    r_ra = right[right_src.ra_column].to_numpy()
    r_dec = right[right_src.dec_column].to_numpy()
    if spec.extra_distance_columns:
        return _nd_distances(left_idx, right_idx, l_ra, l_dec, r_ra, r_dec, left, right, spec)
    if score is not None:
        return -np.asarray(score, dtype=float)
    if spec.match_method == "scaled-positional-errors":
        lsig = _pos_sigma_arcsec(left, left_src)
        rsig = _pos_sigma_arcsec(right, right_src)
        if lsig is not None and rsig is not None:
            limit = np.minimum(
                spec.max_normalized_offset * (lsig[left_idx] + rsig[right_idx]),
                float(spec.radius_arcsec),
            )
            return _over_limit(seps, limit)
    if spec.match_method == "error-ellipse":
        cov_l = _pos_covariance(left, left_src)
        cov_r = _pos_covariance(right, right_src)
        if cov_l is not None and cov_r is not None:
            return _skyellipse_d2(
                l_ra[left_idx],
                l_dec[left_idx],
                r_ra[right_idx],
                r_dec[right_idx],
                tuple(values[left_idx] for values in cov_l),
                tuple(values[right_idx] for values in cov_r),
            )
    return np.asarray(seps, dtype=float)


# --------------------------------------------------------------------------- #
# Tier 1 — fast engine (torchsky zone index, no Java, no FITS I/O)
# --------------------------------------------------------------------------- #
def _local_match(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
    *,
    workers: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The local in-memory engine (``engine="fast"``): torchsky candidates.

    Candidates come from torchsky's exact zone index; the matcher-specific
    filters and rankings below are xmatcher's. ``workers`` is accepted for
    the call signature; torchsky uses ``torch.get_num_threads()``.
    """
    del workers
    empty = (np.array([], int), np.array([], int), np.array([], float))
    if left.height == 0 or right.height == 0:
        return empty

    l_ra = left[left_src.ra_column].to_numpy()
    l_dec = left[left_src.dec_column].to_numpy()
    r_ra = right[right_src.ra_column].to_numpy()
    r_dec = right[right_src.dec_column].to_numpy()

    if spec.match_method == "angular-separation":
        radius = _search_radius(spec.radius_arcsec)
    elif spec.match_method in ("likelihood-ratio", "ml", "xgb", "auf", "macauff"):
        # Likelihood Ratio / ML / XGB / AUF / macauff: retrieve ALL candidates
        # within radius_arcsec, then score with post-processing.
        radius = _search_radius(spec.radius_arcsec)
    elif spec.match_method == "error-ellipse":
        # Full 2-D Mahalanobis distance with error ellipses.
        cov_l = _pos_covariance(left, left_src)
        cov_r = _pos_covariance(right, right_src)
        if cov_l is None or cov_r is None:
            raise CrossMatchError(
                f"match_method={spec.match_method!r} needs positional errors on both catalogues"
            )
        radius = _skyellipse_search_radius(
            cov_l, cov_r, spec.max_normalized_offset, spec.radius_arcsec
        )
    else:
        lsig = _pos_sigma_arcsec(left, left_src)
        rsig = _pos_sigma_arcsec(right, right_src)
        if lsig is None or rsig is None:
            raise CrossMatchError(
                f"match_method={spec.match_method!r} needs positional errors on both catalogues"
            )
        search_radius = spec.max_normalized_offset * (
            float(lsig.max(initial=0.0)) + float(rsig.max(initial=0.0))
        )
        if spec.radius_arcsec is not None:
            # The N-sigma criterion may only narrow the requested radius.
            search_radius = min(search_radius, float(spec.radius_arcsec))
        radius = _search_radius(max(search_radius, _MIN_RADIUS_ARCSEC))

    search = _SkySearch(r_ra, r_dec)
    # Likelihood Ratio / ML / XGB / AUF / macauff: retrieve ALL candidates so
    # the scoring function can compute reliabilities across the full candidate set.
    # ND ranking also needs every in-radius candidate; a nearest-k cap can drop
    # the best photometric candidate in crowded fields.
    if spec.match_method in ("likelihood-ratio", "ml", "xgb", "auf", "macauff") or (
        spec.match_method == "angular-separation"
        and spec.extra_distance_columns
        and spec.matches == "best"
    ):
        left_idx, right_idx, seps = search.within(l_ra, l_dec, radius)
        if spec.extra_distance_columns and spec.matches == "best":
            return _rank_nd_candidates(
                left_idx, right_idx, seps, l_ra, l_dec, r_ra, r_dec, left, right, spec
            )
        return left_idx, right_idx, seps

    if spec.match_method == "scaled-positional-errors":
        # ``scaled-positional-errors`` is a per-row criterion, so the global-chord candidate set
        # must be scored rather than reduced to the nearest candidate.
        assert lsig is not None and rsig is not None
        left_idx, right_idx, seps = search.within(l_ra, l_dec, radius)
        left_idx, right_idx, seps = _skyerr_pair_filter(
            left_idx,
            right_idx,
            seps,
            lsig,
            rsig,
            spec.max_normalized_offset,
            matches="all" if spec.extra_distance_columns else spec.matches,
            radius_arcsec=spec.radius_arcsec,
        )
        if spec.extra_distance_columns and spec.matches == "best":
            return _rank_nd_candidates(
                left_idx, right_idx, seps, l_ra, l_dec, r_ra, r_dec, left, right, spec
            )
        return left_idx, right_idx, seps

    if spec.match_method == "error-ellipse":
        assert cov_l is not None and cov_r is not None
        left_idx, right_idx, seps = search.within(l_ra, l_dec, radius)
        left_idx, right_idx, seps = _skyellipse_pair_filter(
            left_idx,
            right_idx,
            seps,
            l_ra,
            l_dec,
            r_ra,
            r_dec,
            cov_l,
            cov_r,
            spec.max_normalized_offset,
            matches="all" if spec.extra_distance_columns else spec.matches,
            radius_arcsec=spec.radius_arcsec,
        )
        if spec.extra_distance_columns and spec.matches == "best":
            return _rank_nd_candidates(
                left_idx, right_idx, seps, l_ra, l_dec, r_ra, r_dec, left, right, spec
            )
        return left_idx, right_idx, seps

    if spec.matches == "best":
        # --- plain sky: spatial-nearest match ------------------------------
        return search.nearest(l_ra, l_dec, radius)

    # matches == "all": every right row within the radius.
    return search.within(l_ra, l_dec, radius)


# --------------------------------------------------------------------------- #
# Torchsky engine (optional tensor-native nearest-neighbour backend)
# --------------------------------------------------------------------------- #
def _load_torchsky_crossmatch():
    return _torchsky.require("catalogs", "engine='torchsky'").crossmatch_sky


def _torchsky_match(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Torchsky's catalog matcher for ``angular-separation`` and ``scaled-positional-errors``.

    Both sides share one frame (:func:`_validate_coordinate_frames`), so the
    coordinates are matched as given, like every other engine.
    """
    if spec.extra_distance_columns or spec.match_method not in {
        "angular-separation",
        "scaled-positional-errors",
    }:
        raise OptionError(
            "engine='torchsky' supports only match_method='angular-separation' or "
            "'scaled-positional-errors', and no extra_distance_columns."
        )
    empty = (
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=float),
    )
    if left.height == 0 or right.height == 0:
        return empty
    crossmatch_sky = _load_torchsky_crossmatch()
    import torch  # noqa: PLC0415 - a dependency of torchsky

    def _tensor(values):
        arr = np.asarray(values, dtype=np.float64)
        if not arr.flags.writeable or not arr.flags.c_contiguous:
            arr = np.array(arr, dtype=np.float64, copy=True, order="C")
        return torch.from_numpy(arr)

    left_ra_t = _tensor(left[left_src.ra_column].to_numpy())
    left_dec_t = _tensor(left[left_src.dec_column].to_numpy())
    right_ra_t = _tensor(right[right_src.ra_column].to_numpy())
    right_dec_t = _tensor(right[right_src.dec_column].to_numpy())

    lsig = rsig = None
    if spec.match_method == "scaled-positional-errors":
        lsig = _pos_sigma_arcsec(left, left_src)
        rsig = _pos_sigma_arcsec(right, right_src)
        if lsig is None or rsig is None:
            raise CrossMatchError(
                "engine='torchsky' match_method='scaled-positional-errors' requires positional errors on both sides"
            )
        radius = spec.max_normalized_offset * (lsig + float(rsig.max(initial=0.0)))
        radius = np.maximum(radius, _MIN_RADIUS_ARCSEC)
        # Pre-query clamp: N-sigma may only narrow the hard radius ceiling.
        # Without this, a corrupt σ can OOM the torchsky neighbour search.
        if spec.radius_arcsec is not None:
            radius = np.minimum(radius, float(spec.radius_arcsec))
        matches = "all"
        radius_arg = _tensor(radius)
    else:
        radius_arg = float(spec.radius_arcsec)
        matches = spec.matches

    result = crossmatch_sky(
        left_ra_t,
        left_dec_t,
        right_ra_t,
        right_dec_t,
        radius_arcsec=radius_arg,
        find=matches,
    )

    def as_numpy(value, dtype):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    left_idx = as_numpy(result.left_index, np.int64)
    right_idx = as_numpy(result.right_index, np.int64)
    seps = as_numpy(result.separation_arcsec, float)
    # torchsky orders the pairs of a left row by separation; every engine by right row.
    order = np.lexsort((right_idx, left_idx))
    left_idx, right_idx, seps = left_idx[order], right_idx[order], seps[order]
    seps = _exact_zeros(
        seps,
        left_ra_t.numpy()[left_idx],
        left_dec_t.numpy()[left_idx],
        right_ra_t.numpy()[right_idx],
        right_dec_t.numpy()[right_idx],
    )
    if spec.match_method == "scaled-positional-errors" and left_idx.size:
        # Same per-row criterion and normalised-separation ranking as every
        # other engine, so `scaled-positional-errors` pair sets are engine-independent.
        left_idx, right_idx, seps = _skyerr_pair_filter(
            left_idx,
            right_idx,
            seps,
            lsig,
            rsig,
            spec.max_normalized_offset,
            matches=spec.matches,
            radius_arcsec=spec.radius_arcsec,
        )
    return left_idx, right_idx, seps


def _astropy_match(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import astropy.units as u
    from astropy.coordinates import SkyCoord, search_around_sky

    empty = (np.array([], int), np.array([], int), np.array([], float))
    if left.height == 0 or right.height == 0:
        return empty

    if spec.extra_distance_columns and spec.matches == "best":
        # As ``fast``: keep every candidate the matcher accepts, then pick the
        # N-dimensional nearest per primary.
        left_idx, right_idx, seps = _astropy_match(
            left, right, left_src, right_src, dataclasses.replace(spec, matches="all")
        )
        return _rank_nd_candidates(
            left_idx,
            right_idx,
            seps,
            left[left_src.ra_column].to_numpy(),
            left[left_src.dec_column].to_numpy(),
            right[right_src.ra_column].to_numpy(),
            right[right_src.dec_column].to_numpy(),
            left,
            right,
            spec,
        )

    lcoord = SkyCoord(
        left[left_src.ra_column].to_numpy() * u.deg, left[left_src.dec_column].to_numpy() * u.deg
    )
    rcoord = SkyCoord(
        right[right_src.ra_column].to_numpy() * u.deg,
        right[right_src.dec_column].to_numpy() * u.deg,
    )

    def pairs_within(radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Astropy compares chords, whose rounding drops pairs at the radius: search a
        # little farther, then keep the separations that are within it.
        radius = _search_radius(radius)
        i, j, sep2d, _ = search_around_sky(lcoord, rcoord, (radius + 1e-6) * u.arcsec)
        within = sep2d.arcsec <= radius
        return i[within], j[within], sep2d.arcsec[within]

    # Plain radius match: fast nearest-neighbour path for matches="best".
    if spec.match_method not in {"scaled-positional-errors", "error-ellipse"}:
        if spec.match_method == "angular-separation" and spec.matches == "best":
            idx, sep2d, _ = lcoord.match_to_catalog_sky(rcoord)
            seps = sep2d.arcsec
            within = seps <= spec.radius_arcsec
            right_idx = _lowest_duplicate(
                np.asarray(idx[within], dtype=np.int64),
                right[right_src.ra_column].to_numpy(),
                right[right_src.dec_column].to_numpy(),
            )
            return np.flatnonzero(within), right_idx, seps[within]
        return pairs_within(spec.radius_arcsec)

    # Error-based match: a pair matches iff within sigma criterion.
    if spec.match_method == "error-ellipse":
        cov_l = _pos_covariance(left, left_src)
        cov_r = _pos_covariance(right, right_src)
        if cov_l is None or cov_r is None:
            raise CrossMatchError(
                f"match_method={spec.match_method!r} needs positional errors on both catalogues"
            )
        # Same conservative radius as ``fast``.
        # Taking ``max(sigma_ra^2, sigma_dec^2)`` per side under-estimates the
        # worst-case Mahalanobis radius whenever the ellipses are elongated
        # and/or correlated, so astropy silently dropped pairs the other
        # engines accept.  One shared bound keeps the engines on the same
        # *candidate* set; the d^2 filter below is the actual criterion.
        search_radius_arcsec = _skyellipse_search_radius(
            cov_l, cov_r, spec.max_normalized_offset, spec.radius_arcsec
        )
        left_idx, right_idx, seps = pairs_within(search_radius_arcsec)
        return _skyellipse_pair_filter(
            left_idx,
            right_idx,
            seps,
            left[left_src.ra_column].to_numpy(),
            left[left_src.dec_column].to_numpy(),
            right[right_src.ra_column].to_numpy(),
            right[right_src.dec_column].to_numpy(),
            cov_l,
            cov_r,
            spec.max_normalized_offset,
            matches=spec.matches,
            radius_arcsec=spec.radius_arcsec,
        )

    lsig = _pos_sigma_arcsec(left, left_src)
    rsig = _pos_sigma_arcsec(right, right_src)
    if lsig is None or rsig is None:
        raise CrossMatchError(
            f"match_method={spec.match_method!r} needs positional errors on both catalogues"
        )
    search_radius = spec.max_normalized_offset * (
        float(lsig.max(initial=0.0)) + float(rsig.max(initial=0.0))
    )
    if spec.radius_arcsec is not None:
        # The N-sigma criterion may only narrow the requested radius.
        search_radius = min(search_radius, float(spec.radius_arcsec))
    left_idx, right_idx, seps = pairs_within(max(search_radius, _MIN_RADIUS_ARCSEC))
    return _skyerr_pair_filter(
        left_idx,
        right_idx,
        seps,
        lsig,
        rsig,
        spec.max_normalized_offset,
        matches=spec.matches,
        radius_arcsec=spec.radius_arcsec,
    )


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Pairwise epochs: each pair at the epoch of its row without motion
# --------------------------------------------------------------------------- #
# The search allowance bounds how far a row can move between the reference
# epoch and any candidate's epoch: the straight-line motion between the two
# ends of the epoch range (x1.01 covers 6D perspective curvature), plus, for
# an Earth-observed catalogue, the annual parallax (the Earth stays within
# 1.017 au of the Sun and the Sun within 0.01 au of the barycentre).
_PAIRWISE_MOTION_FACTOR = 1.01
_PAIRWISE_PARALLAX_FACTOR = 1.05
_PAIRWISE_FLOOR_ARCSEC = 1e-4


@dataclass
class _MotionState:
    """One catalogue's astrometry, ready to be moved to any epoch."""

    ra: np.ndarray
    dec: np.ndarray
    pmra: np.ndarray
    pmdec: np.ndarray
    epoch: np.ndarray
    parallax: np.ndarray | None
    radial_velocity: np.ndarray | None
    complete: np.ndarray

    def take(self, rows: np.ndarray) -> "_MotionState":
        return _MotionState(
            ra=self.ra[rows],
            dec=self.dec[rows],
            pmra=self.pmra[rows],
            pmdec=self.pmdec[rows],
            epoch=self.epoch[rows],
            parallax=None if self.parallax is None else self.parallax[rows],
            radial_velocity=None if self.radial_velocity is None else self.radial_velocity[rows],
            complete=self.complete[rows],
        )

    def moved_to(self, target: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions at *target* (one Julian year, or one per row)."""
        from .astro_utils import propagate_proper_motion, propagate_space_motion

        targets = np.broadcast_to(np.asarray(target, dtype=float), self.ra.shape)
        out_ra = self.ra.copy()
        out_dec = self.dec.copy()
        angular = ~self.complete
        if np.any(angular):
            out_ra[angular], out_dec[angular] = propagate_proper_motion(
                self.ra[angular],
                self.dec[angular],
                self.pmra[angular],
                self.pmdec[angular],
                self.epoch[angular],
                targets[angular],
            )
        if np.any(self.complete):
            assert self.parallax is not None and self.radial_velocity is not None
            rows = self.complete
            try:
                out_ra[rows], out_dec[rows] = propagate_space_motion(
                    self.ra[rows],
                    self.dec[rows],
                    self.pmra[rows],
                    self.pmdec[rows],
                    self.parallax[rows],
                    self.radial_velocity[rows],
                    self.epoch[rows],
                    targets[rows],
                )
            except ValueError as exc:
                raise CrossMatchError(
                    f"6D space-motion propagation failed for {int(rows.sum())} rows: {exc}"
                ) from exc
        return out_ra, out_dec


def _can_move(df: pl.DataFrame, src: CatalogueSource) -> bool:
    return bool(
        src.pm_ra_column
        and src.pm_dec_column
        and src.pm_ra_column in df.columns
        and src.pm_dec_column in df.columns
        and (src.epoch is not None or (src.epoch_column and src.epoch_column in df.columns))
        and validate_observer(src.observer) == "barycentric"
    )


def _motion_state(df: pl.DataFrame, src: CatalogueSource, *, require_motion: bool) -> _MotionState:
    # An undated row of the moving catalogue is dated by the catalogue epoch,
    # as on the fixed side: a NaN epoch would mean "no time difference" for
    # every pair, so the row would silently never move.
    epoch = _fixed_epochs(df, src)
    assert src.pm_ra_column and src.pm_dec_column
    ra = df[src.ra_column].cast(pl.Float64).to_numpy()
    dec = df[src.dec_column].cast(pl.Float64).to_numpy()
    pmra = df[src.pm_ra_column].cast(pl.Float64).to_numpy()
    pmdec = df[src.pm_dec_column].cast(pl.Float64).to_numpy()
    missing = ~(np.isfinite(pmra) & np.isfinite(pmdec)) & np.isfinite(epoch)
    if np.any(missing):
        _report_missing_motion(src, "pairwise epochs", int(missing.sum()), df.height, pm_prior=None)
        # A row with one finite component has no measured motion.
        pmra, pmdec = np.where(missing, np.nan, pmra), np.where(missing, np.nan, pmdec)
    complete, parallax, radial_velocity = _space_motion_rows(
        df,
        src,
        ra,
        dec,
        pmra,
        pmdec,
        epoch,
        label="pairwise epochs",
        require_motion=require_motion,
    )
    if parallax is None and src.parallax_column and src.parallax_column in df.columns:
        parallax = df[src.parallax_column].cast(pl.Float64).to_numpy()
    return _MotionState(ra, dec, pmra, pmdec, epoch, parallax, radial_velocity, complete)


def _fixed_epochs(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray:
    """The epoch of each row of a pairwise-epoch catalogue, validated.

    Rows without an epoch take the catalogue ``epoch`` (logged); without one
    they are an error.  Used for both the fixed and the moving catalogue.
    """
    if src.epoch_column and src.epoch_column not in df.columns:
        raise CrossMatchError(
            f"pairwise_epochs needs the epoch column '{src.epoch_column}' of '{src.name}'."
        )
    epochs = _row_epochs_jyear(df, src)
    if epochs is None:
        raise CrossMatchError(
            f"pairwise_epochs needs the epochs of '{src.name}': declare epoch or epoch_column."
        )
    bad = ~np.isfinite(epochs)
    if np.any(bad):
        if src.epoch is None:
            raise CrossMatchError(
                f"'{src.name}' has {int(bad.sum())} rows with a missing epoch and no "
                "catalogue epoch to date them."
            )
        logger.info(
            "pairwise epochs: %d of %d rows of '%s' have no epoch and are matched at its "
            "catalogue epoch %s.",
            int(bad.sum()),
            df.height,
            src.name,
            src.epoch,
        )
        epochs = np.where(bad, float(src.epoch), epochs)
    return epochs


def _separation_arcsec(
    ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray
) -> np.ndarray:
    chord = np.linalg.norm(_radec_to_xyz(ra1, dec1) - _radec_to_xyz(ra2, dec2), axis=1)
    return _chord_to_arcsec(chord)


def _pairwise_epoch_pairs(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
    engine_pairs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs within ``radius_arcsec`` at the epoch of each pair's fixed row.

    One catalogue (left when it can) has proper motions and barycentric
    positions: it moves.  The other stays where it was observed, and each
    candidate pair is compared at that row's epoch, with the moving star's
    annual parallax added when the fixed catalogue was observed from the
    Earth.  Candidates come from ``engine_pairs`` around a reference-epoch
    position, with each row's search radius widened by how far it can move
    over the fixed catalogue's epoch range.  ``spec.matches`` is applied here
    (``"best"`` keeps the nearest pair per left row); ``"unique"`` and
    ``"mutual"`` arrive as ``"all"`` and are reduced by the caller.
    """
    empty = (np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], float))
    if _can_move(left, left_src):
        mover, fixed, mover_src, fixed_src = left, right, left_src, right_src
    elif _can_move(right, right_src):
        mover, fixed, mover_src, fixed_src = right, left, right_src, left_src
    else:
        raise CrossMatchError(
            "pairwise_epochs needs one catalogue with proper motions, epochs and "
            f"barycentric positions; neither '{left_src.name}' nor '{right_src.name}' has them."
        )
    mover_is_left = mover is left
    epochs = _fixed_epochs(fixed, fixed_src)
    if mover.height == 0 or fixed.height == 0:
        return empty
    earth = validate_observer(fixed_src.observer) == "earth"
    state = _motion_state(mover, mover_src, require_motion=spec.require_motion)
    if earth and state.parallax is None:
        logger.warning(
            "pairwise epochs: '%s' was observed from the Earth but '%s' has no parallax "
            "column; annual parallax is not applied.",
            fixed_src.name,
            mover_src.name,
        )

    first, last = float(epochs.min()), float(epochs.max())
    reference = 0.5 * (first + last)
    ref_ra, ref_dec = state.moved_to(reference)
    reach = np.zeros(mover.height)
    if last > first:
        for end in (first, last):
            end_ra, end_dec = state.moved_to(end)
            reach = np.maximum(reach, _separation_arcsec(ref_ra, ref_dec, end_ra, end_dec))
    slack = _PAIRWISE_MOTION_FACTOR * reach + _PAIRWISE_FLOOR_ARCSEC
    if earth and state.parallax is not None:
        parallax = np.nan_to_num(state.parallax, nan=0.0)
        slack += _PAIRWISE_PARALLAX_FACTOR * np.clip(parallax, 0.0, None) / 1000.0
    if not np.all(np.isfinite(slack)):
        raise CrossMatchError(f"'{mover_src.name}' has rows that cannot be propagated.")

    # Group rows by allowance (powers of two) so slow rows keep a tight search.
    radius = float(spec.radius_arcsec)
    step = max(radius / 4.0, 1e-3)
    group = np.zeros(mover.height, dtype=np.int64)
    wide = slack > step
    group[wide] = np.ceil(np.log2(slack[wide] / step)).astype(np.int64)
    fixed_pos = pl.DataFrame(
        {
            fixed_src.ra_column: fixed[fixed_src.ra_column].cast(pl.Float64),
            fixed_src.dec_column: fixed[fixed_src.dec_column].cast(pl.Float64),
        }
    )
    found_mover: list[np.ndarray] = []
    found_fixed: list[np.ndarray] = []
    for value in np.unique(group):
        rows = np.flatnonzero(group == value)
        search_spec = dataclasses.replace(
            spec,
            matches="all",
            radius_arcsec=min(radius + step * 2.0 ** float(value), _MAX_RADIUS_ARCSEC),
        )
        moved_pos = pl.DataFrame(
            {mover_src.ra_column: ref_ra[rows], mover_src.dec_column: ref_dec[rows]}
        )
        if mover_is_left:
            m_idx, f_idx, _ = engine_pairs(moved_pos, fixed_pos, search_spec)
        else:
            f_idx, m_idx, _ = engine_pairs(fixed_pos, moved_pos, search_spec)
        found_mover.append(rows[np.asarray(m_idx, dtype=np.int64)])
        found_fixed.append(np.asarray(f_idx, dtype=np.int64))
    m_all = np.concatenate(found_mover)
    f_all = np.concatenate(found_fixed)
    logger.info(
        "pairwise epochs: %d candidates for %d moving rows over epochs %.3f-%.3f.",
        m_all.size,
        mover.height,
        first,
        last,
    )
    if m_all.size == 0:
        return empty

    # Exact test: each candidate at its fixed row's own epoch.
    targets = epochs[f_all]
    pair_state = state.take(m_all)
    pair_ra, pair_dec = pair_state.moved_to(targets)
    if earth and pair_state.parallax is not None:
        # A row without a positive parallax is not displaced.
        parallax = np.asarray(pair_state.parallax, dtype=float)
        seen = _torchsky.require("wcs", "observer='earth'").apply_annual_parallax(
            pair_ra,
            pair_dec,
            np.where(np.isfinite(parallax) & (parallax > 0.0), parallax, 0.0),
            epoch_jyear=targets,
        )
        pair_ra, pair_dec = (value.cpu().numpy() for value in seen)
    seps = _separation_arcsec(
        pair_ra,
        pair_dec,
        fixed_pos[fixed_src.ra_column].to_numpy()[f_all],
        fixed_pos[fixed_src.dec_column].to_numpy()[f_all],
    )
    keep = seps <= radius
    m_all, f_all, seps = m_all[keep], f_all[keep], seps[keep]
    l_idx, r_idx = (m_all, f_all) if mover_is_left else (f_all, m_all)
    order = np.lexsort((r_idx, seps, l_idx))
    l_idx, r_idx, seps = l_idx[order], r_idx[order], seps[order]
    if spec.matches == "best":
        return _best_per_primary(l_idx, r_idx, seps, seps)
    return l_idx, r_idx, seps


_ENGINE_LABELS = {
    "astropy": "astropy",
    "fast": "fast (torchsky)",
    "torchsky": "torchsky",
    "ray": "ray (distributed)",
    "stilts": "STILTS",
}


def _engine_pairs(
    chosen: str,
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
    *,
    tree_workers: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate pairs from one in-memory engine (every engine but STILTS)."""
    if chosen == "astropy":
        return _astropy_match(left, right, left_src, right_src, spec)
    if chosen == "fast":
        return _local_match(left, right, left_src, right_src, spec, workers=tree_workers)
    if chosen == "torchsky":
        return _torchsky_match(left, right, left_src, right_src, spec)
    if chosen == "ray":
        from .ray_engine import ray_zone_match

        return ray_zone_match(left, right, left_src, right_src, spec)
    raise CrossMatchError(f"Unknown engine '{chosen}'.")


def sky_match(
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_lf: pl.LazyFrame,
    right_lf: pl.LazyFrame,
    spec: MatchSpec,
    *,
    engine: str = "auto",
    stilts_cmd_base: str | None = None,
    java_opts: str | None = None,
    tmpdir: str | None = None,
    right_suffix: str = RIGHT_SUFFIX,
    _tree_workers: int = -1,
    _rank_column: str | None = None,
) -> pl.LazyFrame:
    """Run a positional crossmatch and return a lazy result frame.

    ``_rank_column`` (internal) adds each pair's ``matches="unique"``/``"mutual"``
    rank, so a partitioned caller can reduce the pairs over all partitions.
    """
    _validate_coordinate_frames(
        [left_src, right_src],
        target_epoch=spec.target_epoch,
        pairwise_epochs=spec.pairwise_epochs,
    )
    require_positions(left_src, left_lf.collect_schema().names())
    require_positions(right_src, right_lf.collect_schema().names())
    _require_declared_columns(
        left_lf.collect_schema().names(),
        right_lf.collect_schema().names(),
        left_src,
        right_src,
        spec,
    )

    if spec.match_method == "likelihood-ratio":
        if not spec.lr_magnitude_column:
            raise OptionError(
                "match_method='likelihood-ratio' requires lr_magnitude_column to be set "
                "(the magnitude column for background density estimation)."
            )
    elif spec.match_method in ("ml", "xgb"):
        if not spec.ml_color_columns:
            raise OptionError(f"match_method={spec.match_method!r} requires ml_color_columns")
        _ml_classifier(spec.match_method)
    require_error_columns(spec, left_src, right_src)

    # ``matches="unique"`` and ``"mutual"`` are global over the admitted pairs:
    # every engine and scorer runs with ``matches="all"`` and the pairs are
    # reduced one-to-one after scoring, before ``post_match_filter`` (as for ``best``).
    one_to_one = spec.matches in _ONE_TO_ONE_MATCHES
    # Diagnostics need every admitted candidate: matches="best" reduces here.
    best_here = spec.diagnostics and spec.matches == "best"
    engine_spec = dataclasses.replace(spec, matches="all") if one_to_one or best_here else spec

    # ``auto`` is the in-memory torchsky engine on every machine: the result
    # must not depend on whether a JVM and STILTS happen to be installed.
    chosen = "fast" if engine == "auto" else engine
    if chosen in capabilities.PATHS:
        capabilities.require(chosen, capabilities.spec_features(engine_spec))

    if spec.target_epoch is not None:
        for src in (left_src, right_src):
            if validate_observer(src.observer) == "earth":
                logger.info(
                    "'%s' is observed from the Earth; annual parallax is applied only with "
                    "pairwise_epochs, not at one target_epoch.",
                    src.name,
                )

    left_all, right_all = left_lf.collect(), right_lf.collect()
    left, left_rows, left_src = _positioned(left_all, left_src, spec)
    right, right_rows, right_src = _positioned(right_all, right_src, spec)

    # --- candidate pairs ---------------------------------------------------
    if spec.match_method == "likelihood-ratio":
        # torchsky's association searches with each pair's own gate; an
        # engine search would be discarded.
        l_idx = r_idx = np.zeros(0, dtype=np.int64)
        seps = np.zeros(0, dtype=float)
    elif chosen == "stilts":
        from . import stilts

        l_idx, r_idx, seps = stilts.stilts_pairs(
            left_src,
            right_src,
            left,
            right,
            engine_spec,
            stilts_cmd_base=stilts_cmd_base,
            java_opts=java_opts,
            tmpdir=tmpdir,
        )
        if engine_spec.matches == "best":
            rank = _unique_rank(left, right, left_src, right_src, l_idx, r_idx, seps, spec, None)
            l_idx, r_idx, seps, _ = _pick_best_per_primary(l_idx, r_idx, seps, -rank)
    elif chosen not in _ENGINE_LABELS:
        raise CrossMatchError(f"Unknown engine '{chosen}'.")
    elif spec.pairwise_epochs:
        l_idx, r_idx, seps = _pairwise_epoch_pairs(
            left,
            right,
            left_src,
            right_src,
            engine_spec,
            lambda lf, rf, search: _engine_pairs(
                chosen, lf, rf, left_src, right_src, search, tree_workers=_tree_workers
            ),
        )
    else:
        l_idx, r_idx, seps = _engine_pairs(
            chosen, left, right, left_src, right_src, engine_spec, tree_workers=_tree_workers
        )
    if spec.match_method != "likelihood-ratio":
        logger.info("%s: %d matched pairs.", _ENGINE_LABELS[chosen], len(l_idx))

    # --- scores ------------------------------------------------------------
    sides = (left, right, left_src, right_src)
    scores: dict[str, np.ndarray] = {}
    if spec.match_method == "likelihood-ratio":
        l_idx, r_idx, seps, log_lr, reliability = _likelihood_ratio_scoring(*sides, engine_spec)
        scores = {"reliability": reliability, LOG_LR_COLUMN: log_lr}
    elif spec.match_method in _SCORING_MATCHERS:
        scorer = {"auf": _auf_score, "macauff": _macauff_score}.get(spec.match_method, _ml_score)
        l_idx, r_idx, seps, score = scorer(*sides, l_idx, r_idx, seps, engine_spec)
        scores = {SCORE_COLUMNS[spec.match_method][0]: score}
    pair: dict[str, np.ndarray] = {SEP_COLUMN: np.asarray(seps, dtype=float), **scores}
    if spec.diagnostics:
        pair |= _match_diagnostics(*sides, l_idx, r_idx, seps, spec)

    def rank_pairs() -> np.ndarray:
        score = pair[SCORE_COLUMNS[spec.match_method][0]] if scores else None
        return _unique_rank(*sides, l_idx, r_idx, pair[SEP_COLUMN], spec, score)

    # --- reduction over the admitted pairs (matches="unique", "mutual", or
    # "best" with diagnostics) ----------------------------------------------
    if (one_to_one or best_here) and l_idx.size:
        rank = rank_pairs()
        if best_here:
            order = np.lexsort((r_idx, seps, rank, l_idx))
            keep = np.sort(order[_first_occurrence_indices(l_idx[order])])
        else:
            keep = _one_to_one(l_idx, r_idx, seps, rank, mutual=spec.matches == "mutual")
        logger.info("matches=%r kept %d of %d admitted pairs.", spec.matches, keep.size, l_idx.size)
        l_idx, r_idx = l_idx[keep], r_idx[keep]
        pair = {name: values[keep] for name, values in pair.items()}

    p_match = _bayesian_qualify(left, right, l_idx, r_idx, pair[SEP_COLUMN], *sides[2:], spec)
    if p_match is not None:
        pair[PMATCH_COLUMN] = p_match
    pair = {name: pair[name] for name in pair_columns(spec)}
    if _rank_column is not None:
        pair[_rank_column] = rank_pairs()
    return build_result(
        left_all, right_all, left_rows[l_idx], right_rows[r_idx], pair, spec, right_suffix
    ).lazy()


def _positioned(
    frame: pl.DataFrame, src: CatalogueSource, spec: MatchSpec
) -> tuple[pl.DataFrame, np.ndarray, CatalogueSource]:
    """The rows of ``frame`` that have a position, moved to ``spec.target_epoch``.

    Returns those rows, their row numbers in ``frame``, and the source naming
    the position to match on. A row with a null or NaN coordinate has nowhere
    to be matched: it is set aside (a warning) and counts as unmatched. An
    infinite coordinate or a declination beyond the poles is an error.
    """
    from .astro_utils import require_finite_coordinates

    assert src.ra_column and src.dec_column
    try:
        positions = frame.select(
            pl.col(src.ra_column).cast(pl.Float64).alias("ra"),
            pl.col(src.dec_column).cast(pl.Float64).alias("dec"),
        ).fill_nan(None)
    except pl.exceptions.PolarsError as exc:
        raise InputError(
            f"The coordinates of '{src.name}' ({src.ra_column}, {src.dec_column}) are not "
            "numbers in decimal degrees; convert sexagesimal text first, e.g. with "
            "astropy.coordinates.SkyCoord.",
            source=src.name,
        ) from exc
    present = positions["ra"].is_not_null() & positions["dec"].is_not_null()
    rows = np.flatnonzero(present.to_numpy())
    if rows.size < frame.height:
        logger.warning(
            "'%s': %d of %d rows have no position and are left unmatched.",
            src.name,
            frame.height - rows.size,
            frame.height,
        )
        frame, positions = frame.filter(present), positions.filter(present)
    # The engines and the separations work in double precision whatever the type.
    frame = frame.with_columns(
        positions["ra"].alias(src.ra_column), positions["dec"].alias(src.dec_column)
    )
    require_finite_coordinates(
        positions["ra"].to_numpy(),
        positions["dec"].to_numpy(),
        label=f"catalogue '{src.name}'",
        rows=rows,
    )
    if spec.target_epoch is None:
        return frame, rows, src
    moved = align_to_epoch(
        frame,
        src,
        float(spec.target_epoch),
        match_method=spec.match_method,
        pm_prior=spec.pm_prior,
        magnitude_column=spec.pm_prior_magnitude_column,
        require_motion=spec.require_motion,
    )
    return moved, rows, epoch_source(src)


def _match_diagnostics(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> dict[str, np.ndarray]:
    """Ambiguity columns of each admitted pair (``MatchSpec.diagnostics``).

    * ``n_within``: admitted candidates of the pair's primary;
    * ``second_sep_arcsec``: separation of the primary's nearest *other*
      admitted candidate (NaN, written null, when it has none);
    * ``shared_right_count``: primaries that admit the pair's secondary;
    * ``chance_match_prob``: ``1 - exp(-pi sep^2 n_bg)``, the probability of
      an unrelated secondary at least this close. ``n_bg`` is the
      secondary's density in the annulus ``[R, max(5R, R + 10")]`` around the
      primary (as for ``match_method="auf"``), with one extra source at the mean
      density of all the primaries' annuli.  That mean counts one source more
      than they hold: empty annuli do not make a chance match impossible.
    """
    n = left_idx.size
    n_within = np.bincount(left_idx, minlength=left.height)[left_idx]
    shared = np.bincount(right_idx, minlength=right.height)[right_idx]
    # Nearest and second-nearest separation of each primary.
    order = np.lexsort((seps, left_idx))
    first = order[_first_occurrence_indices(left_idx[order])]
    nearest = np.full(left.height, np.nan)
    nearest[left_idx[first]] = seps[first]
    rest = np.ones(n, dtype=bool)
    rest[first] = False
    runner = np.full(left.height, np.nan)
    if rest.any():
        o2 = order[rest[order]]
        second = o2[_first_occurrence_indices(left_idx[o2])]
        runner[left_idx[second]] = seps[second]
    is_first = np.zeros(n, dtype=bool)
    is_first[first] = True
    second_sep = np.where(is_first, runner[left_idx], nearest[left_idx])
    radius = float(spec.radius_arcsec)
    outer = _background_radius_arcsec(radius)
    primaries = np.unique(left_idx)
    l_ra = left[left_src.ra_column].cast(pl.Float64).to_numpy()[primaries]
    l_dec = left[left_src.dec_column].cast(pl.Float64).to_numpy()[primaries]
    search = _SkySearch(
        right[right_src.ra_column].cast(pl.Float64).to_numpy(),
        right[right_src.dec_column].cast(pl.Float64).to_numpy(),
    )
    annulus = search.count(l_ra, l_dec, outer) - search.count(l_ra, l_dec, radius)
    area = math.pi * (outer**2 - radius**2)
    density = np.zeros(left.height)
    if primaries.size:
        mean = (float(annulus.sum()) + 1.0) / (primaries.size * area)
        density[primaries] = (annulus + 1.0) / (area + 1.0 / mean)
    chance = -np.expm1(-math.pi * seps**2 * density[left_idx])
    return {
        "n_within": n_within.astype(np.int64),
        "second_sep_arcsec": second_sep,
        "shared_right_count": shared.astype(np.int64),
        "chance_match_prob": chance,
    }


def _has_values(lf: pl.LazyFrame, column: str) -> bool:
    query = lf.select(pl.col(column).is_not_null().any())
    return bool(query.collect(engine="streaming").item())


def id_join(
    left_lf: pl.LazyFrame,
    right_lf: pl.LazyFrame,
    id_left: str,
    id_right: str,
    keep_rows: str = "matched",
    suffix: str = RIGHT_SUFFIX,
    *,
    post_match_filter: str | None = None,
    names: tuple[str, str] = ("catalogue 1", "catalogue 2"),
) -> pl.LazyFrame:
    """Join two catalogues on equal IDs: every pair of rows with the same ID.

    Rows and columns are laid out as in a positional match (matched pairs in
    catalogue-1 order, then the rows without a counterpart that ``keep_rows``
    keeps), but there is no pair column, and the ID appears once, under
    ``id_left``, whichever catalogue a row comes from. A null or NaN ID matches
    nothing. ``post_match_filter`` keeps the pairs that satisfy it.
    """
    left_schema, right_schema = left_lf.collect_schema(), right_lf.collect_schema()
    for lf_schema, column, name in (
        (left_schema, id_left, names[0]),
        (right_schema, id_right, names[1]),
    ):
        if column not in lf_schema:
            raise InputError(
                f"'{name}' has no ID column '{column}'; its columns are "
                f"{', '.join(lf_schema.names())}",
                source=name,
            )
    left_type, right_type = left_schema[id_left], right_schema[id_right]
    if left_type != right_type and not (left_type.is_integer() and right_type.is_integer()):
        # A column without an ID (a table without rows) matches nothing, whatever its type.
        if not _has_values(right_lf, id_right):
            right_lf = right_lf.with_columns(pl.lit(None, left_type).alias(id_right))
            right_type = left_type
        elif not _has_values(left_lf, id_left):
            left_lf = left_lf.with_columns(pl.lit(None, right_type).alias(id_left))
            left_type = right_type
    if left_type != right_type:
        if not (left_type.is_integer() and right_type.is_integer()):
            raise InputError(
                f"The IDs cannot be compared: '{names[0]}' has {left_type} in '{id_left}' and "
                f"'{names[1]}' has {right_type} in '{id_right}'. Convert one of them.",
                source=names[1],
            )
        unsigned = left_type.is_unsigned_integer() and right_type.is_unsigned_integer()
        for lf, column, dtype, name in (
            (left_lf, id_left, left_type, names[0]),
            (right_lf, id_right, right_type, names[1]),
        ):
            if dtype != pl.UInt64 or unsigned:
                continue
            too_large = pl.col(column) > np.iinfo(np.int64).max
            if lf.select(too_large.any()).collect(engine="streaming").item():
                raise InputError(
                    f"The IDs cannot be compared: '{name}' has unsigned IDs above 2^63 - 1 in "
                    f"'{column}', and the other catalogue signed ones. Convert those to UInt64.",
                    source=name,
                )
        common = pl.UInt64 if unsigned else pl.Int64
        left_lf = left_lf.with_columns(pl.col(id_left).cast(common))
        right_lf = right_lf.with_columns(pl.col(id_right).cast(common))

    def known(lf: pl.LazyFrame, column: str) -> pl.LazyFrame:
        """The rows of ``lf`` with an ID: a join takes NaN, a missing ID, as equal to NaN."""
        return lf.filter(pl.col(column).is_not_nan()) if left_type.is_float() else lf

    if keep_rows == "unmatched-1" and not post_match_filter:
        return left_lf.join(
            known(right_lf, id_right),
            left_on=id_left,
            right_on=id_right,
            how="anti",
            maintain_order="left",
        )
    if keep_rows == "unmatched-2" and not post_match_filter:
        return right_lf.join(
            known(left_lf, id_left),
            left_on=id_right,
            right_on=id_left,
            how="anti",
            maintain_order="left",
        )
    left_row, right_row = "_xmatcher_id_row_1", "_xmatcher_id_row_2"
    left, right = left_lf.with_row_index(left_row), right_lf.with_row_index(right_row)
    _, renames = result_names(
        left_schema.names(), [c for c in right_schema.names() if c != id_right], (), suffix
    )
    named = right.rename({**renames, id_right: id_left})
    pairs = left.join(known(named, id_left), on=id_left, how="inner", maintain_order="left_right")
    if post_match_filter:
        columns = pairs.collect_schema().names()
        try:
            pairs = pl.SQLContext(pairs=pairs).execute(
                f"SELECT * FROM pairs WHERE {post_match_filter}"
            )
            pairs.collect_schema()
        except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
            raise filter_error(post_match_filter, columns, exc) from exc

    def others(rows: pl.LazyFrame, row: str) -> pl.LazyFrame:
        return rows.join(pairs.select(row).unique(), on=row, how="anti", maintain_order="left")

    if keep_rows == "unmatched-1":
        return others(left, left_row).drop(left_row)
    if keep_rows == "unmatched-2":
        return others(right, right_row).drop(right_row)
    parts = [pairs]
    if keep_rows in ("all-from-1", "all-sources"):
        parts.append(others(left, left_row))
    if keep_rows in ("all-from-2", "all-sources"):
        parts.append(others(named, right_row))
    result = parts[0] if len(parts) == 1 else pl.concat(parts, how="diagonal")
    return result.drop(left_row, right_row)
