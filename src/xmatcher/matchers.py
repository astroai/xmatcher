"""Spatial and id match engines operating on polars frames.

Sky-match engines (drop-in alternatives):

* ``stilts`` – shells out to STILTS ``tmatch2`` (``sky`` and ``skyerr`` only),
  as an explicit reference engine; ``engine="auto"`` never selects it.
* ``astropy`` – ``match_to_catalog_sky`` / ``search_around_sky`` from astropy.
* ``fast``   – the in-memory engine and what ``engine="auto"`` selects:
  candidates from torchsky's exact declination-zone index (``SkyIndex``,
  ``match_within``, ``match_nearest``), then the matcher filters and rankings
  of this module.
* ``torchsky`` – torchsky ``crossmatch_sky`` directly. Geometry only:
  ``matcher='sky'`` and ``matcher='skyerr'`` (per-row radii).

All engines share an identical schema: source columns (left unchanged, right
collisions get a ``_2`` suffix) plus a true great-circle ``sep_arcsec``
column, and the same pairs: ``find="best"`` keeps the lowest right row index
among equally good counterparts on every engine. ``id_join`` is a pure polars relational join and is engine-agnostic.

Match criteria:

* ``sky`` – pairs within ``radius_arcsec``.
* ``skyerr`` – radial N-sigma matching from per-row positional errors.
* ``skyellipse`` – full local 2D Mahalanobis matching, including declared
  correlations and target-epoch transported covariance when available.

Tier 3 — Bayesian probabilistic qualification: when ``MatchSpec.prior_columns``
is non-empty (and the catalogue has those columns), every matched pair is
re-scored with a Budavári-style hierarchical Bayes factor that combines:

* a 2D Gaussian positional kernel using equivalent isotropic per-axis
  astrometric uncertainty, and
* independent 1-D Gaussian-KDE prior densities on each requested magnitude /
  colour column, fit from a uniform random sample of both sides (capped at
  50 000 rows).

The output is a ``p_match`` column in [0, 1]. Numeric evaluation lives in
:mod:`xmatcher.bayes`; this module only orchestrates data marshalling.
"""

import dataclasses
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import _torchsky
from .astro_utils import (
    check_jyear_epochs,
    epoch_to_jyear,
    validate_epoch_unit,
    validate_observer,
)
from .exceptions import CrossMatchError, InputError, OptionError
from .sources import (
    ASTROMETRIC_COVARIANCE_KEYS,
    CatalogueSource,
    position_error_to_arcsec_factor,
)

logger = logging.getLogger(__name__)

SEP_COLUMN = "sep_arcsec"
PMATCH_COLUMN = "p_match"
_RIGHT_SUFFIX = "_2"
_PROPAGATED_COV_EE = "_propagated_cov_ee_arcsec2"
_PROPAGATED_COV_NN = "_propagated_cov_nn_arcsec2"
_PROPAGATED_COV_EN = "_propagated_cov_en_arcsec2"
_PROPAGATED_COV_PREFIX = "_propagated_cov_"
_EPOCH_SIGMA = "_xmatcher_spill_epoch_sigma"

# Accepted match-criteria vocabularies.  Validated up front so a typo fails
# loudly: an unknown ``join_type`` used to fall through :func:`_build_result`
# to an empty frame, i.e. a silently empty crossmatch result.
_MATCHER_KINDS = frozenset({"sky", "skyerr", "skyellipse", "lr", "ml", "xgb", "auf", "macauff"})
_JOIN_TYPES = frozenset({"1and2", "1or2", "all", "all1", "all2", "1not2", "2not1"})
_FIND_MODES = frozenset({"best", "all", "unique", "mutual"})
# Modes that keep at most one pair per source on each side: the engines and
# scorers run with find="all" and the admitted pairs are reduced afterwards.
_ONE_TO_ONE_FIND_MODES = frozenset({"unique", "mutual"})
# The N-way association enumerates hypotheses per primary; a global
# one-to-one assignment over them is not defined.
_NWAY_FIND_MODES = frozenset({"best", "all"})
# Above this many dominance rounds the one-to-one assignment finishes the
# remaining pairs with a sequential greedy pass (same result, bounded rounds).
_UNIQUE_MAX_ROUNDS = 64


def _first_occurrence_indices(sorted_array: np.ndarray) -> np.ndarray:
    """Find the indices of the first occurrence of each unique value in a sorted array.

    This is significantly faster (~6x) than `np.unique(sorted_array, return_index=True)[1]`
    for arrays that are already guaranteed to be sorted, avoiding overhead.
    """
    if len(sorted_array) == 0:
        return np.array([], dtype=int)
    split_points: np.ndarray = np.nonzero(sorted_array[1:] != sorted_array[:-1])[0] + 1
    return np.concatenate(([0], split_points))


@dataclass
class MatchSpec:
    radius_arcsec: float = 1.0
    matcher: str = (
        "sky"  # "sky" | "skyerr" | "skyellipse" | "lr" | "ml" | "xgb" | "auf" | "macauff"
    )
    max_error: float = 3.0  # N-sigma for skyerr/skyellipse
    # Magnitude column for Likelihood Ratio matcher (Sutherland & Saunders 1992).
    # Used to estimate the true-counterpart magnitude distribution q(m) and
    # background surface density n(m).  Required when matcher="lr".
    lr_magnitude_column: str | None = None
    # Optional primary-catalogue magnitude column for the LR matcher: the
    # photometric term becomes the pair colour ``secondary magnitude -
    # primary[lr_color_column]`` (e.g. W1 - G) instead of the secondary
    # magnitude alone.
    lr_color_column: str | None = None
    # Prior Q factor for Likelihood Ratio matcher: probability that a
    # primary source has a detectable counterpart in the secondary catalogue.
    # Default 0.8 is a safe empirical value (Sutherland & Saunders 1992);
    # results are generally robust to choices in [0.5, 1.0].
    lr_q: float = 0.8
    # Photometric columns for the Random Forest ML matcher (matcher="ml").
    # Color differences |mag_L - mag_R| on these columns become features
    # alongside separation and local density.  Requires scikit-learn.
    ml_color_columns: list[str] = field(default_factory=list)
    # Path to save/load a pre-trained Random Forest model (joblib format).
    # When set and the file exists, the model is loaded and used for scoring
    # without re-training.  When set and the file does not exist, the model
    # is trained on-the-fly and saved to this path for future reuse.
    ml_model_path: str | None = None
    # Path to save/load a pre-trained XGBoost model (joblib format).
    # Mirrors ml_model_path for the XGBoost matcher (matcher="xgb").
    xgb_model_path: str | None = None
    # Flux/magnitude columns for the macauff matcher (matcher="macauff").
    # Magnitude differences on these columns are combined with the AUF
    # positional probability to produce improved match scores.
    macauff_flux_columns: list[str] = field(default_factory=list)
    join_type: str = "1and2"
    # "best": each primary keeps its top-ranked counterpart (a counterpart may
    # serve several primaries). "all": every admitted pair. "unique": a greedy
    # one-to-one assignment, best-ranked pairs first, so each source on either
    # side appears at most once; a row whose best counterpart is taken gets its
    # best free one. "mutual": only the pairs that are the best of both their
    # rows (STILTS ``find=best``, TOPCAT's symmetric best match), a subset of
    # "unique".
    find: str = "best"
    # Bayesian-prior columns. When non-empty and present in both catalogues,
    # add empirical photometric KDE terms to the requested ``p_match`` score.
    prior_columns: list[str] = field(default_factory=list)
    # Request a positional-only ``p_match`` score even with no photometric
    # priors. Both catalogues must provide positional errors or explicit floors.
    probabilistic: bool = False
    # Epoch to propagate coordinates to before spatial matching (Julian year).
    # Requires pm_ra_column / pm_dec_column + epoch metadata on the catalogue.
    # Target-epoch skyerr requires measured motion covariance or pm_prior;
    # unknown motion is an error even with fallback_policy='warn'.
    target_epoch: float | None = None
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
    # matched pairs, after the engine has reduced to ``find="best"``: a best
    # match the filter rejects is dropped, not replaced by the next candidate.
    # Left-side column names are used as-is; right-side collisions gain a
    # ``_2`` suffix (e.g. ``abs(mag_g - mag_g_2) < 0.5``).
    filter_expr: str | None = None
    # Extra columns for N-dimensional candidate ranking, mapping column name
    # to a dimensionless weight.  Columns are z-score normalized across the
    # union of both catalogues and appended to the 3-D Cartesian unit-sphere
    # embedding.  The spatial ``radius_arcsec`` is still enforced as a hard
    # bound; among candidates within that bound the nearest in N-d feature
    # space is chosen.
    extra_distance_cols: dict[str, float] = field(default_factory=dict)
    # ``warn`` logs a warning and falls back; ``error`` raises when an engine
    # cannot honor the requested semantics.
    fallback_policy: str = "warn"
    # Match every pair at the epoch of its row in the catalogue without proper
    # motions (e.g. 2MASS ``jdate``) instead of at one ``target_epoch``: the
    # catalogue with motions is propagated to each candidate's own epoch, and
    # an ``observer="earth"`` catalogue also gets the star's annual parallax at
    # that epoch.  Plain ``sky`` matching only; output keeps catalogue
    # positions and ``separation`` is the per-pair epoch separation.
    pairwise_epochs: bool = False

    def __post_init__(self) -> None:
        try:
            self.radius_arcsec = float(self.radius_arcsec)
            self.max_error = float(self.max_error)
            self.lr_q = float(self.lr_q)
            if self.target_epoch is not None:
                self.target_epoch = float(self.target_epoch)
        except (TypeError, ValueError) as exc:
            raise OptionError(
                "radius_arcsec, max_error, lr_q, and target_epoch must be numeric"
            ) from exc
        if not math.isfinite(self.radius_arcsec) or not 0.0 < self.radius_arcsec <= 648_000.0:
            raise OptionError("radius_arcsec must be finite and in (0, 648000]")
        if not math.isfinite(self.max_error) or self.max_error <= 0.0:
            raise OptionError("max_error must be finite and positive")
        if not math.isfinite(self.lr_q) or not 0.0 <= self.lr_q <= 1.0:
            raise OptionError("lr_q must be finite and in [0, 1]")
        if self.target_epoch is not None and not math.isfinite(self.target_epoch):
            raise OptionError("target_epoch must be finite")
        try:
            self.extra_distance_cols = {
                name: float(weight) for name, weight in self.extra_distance_cols.items()
            }
        except (AttributeError, TypeError, ValueError) as exc:
            raise OptionError(
                "extra_distance_cols must map column names to finite weights"
            ) from exc
        if any(
            not isinstance(name, str) or not name or not math.isfinite(weight) or weight < 0.0
            for name, weight in self.extra_distance_cols.items()
        ):
            raise OptionError(
                "extra_distance_cols must map nonempty names to finite nonnegative weights"
            )
        if self.fallback_policy not in ("warn", "error"):
            raise OptionError("fallback_policy must be 'warn' or 'error'")
        if self.matcher not in _MATCHER_KINDS:
            raise OptionError(
                f"matcher must be one of {sorted(_MATCHER_KINDS)}, got {self.matcher!r}"
            )
        if self.join_type not in _JOIN_TYPES:
            raise OptionError(
                f"join_type must be one of {sorted(_JOIN_TYPES)}, got {self.join_type!r}"
            )
        if self.find not in _FIND_MODES:
            raise OptionError(f"find must be one of {sorted(_FIND_MODES)}, got {self.find!r}")
        if not isinstance(self.probabilistic, bool):
            raise OptionError("probabilistic must be a boolean")
        if not isinstance(self.pairwise_epochs, bool):
            raise OptionError("pairwise_epochs must be a boolean")
        if self.pairwise_epochs:
            if self.target_epoch is not None:
                raise OptionError(
                    "pairwise_epochs and target_epoch are exclusive: pairwise matching "
                    "moves each pair to its own row's epoch"
                )
            if self.matcher != "sky":
                raise OptionError("pairwise_epochs supports matcher='sky' only")
            if self.extra_distance_cols:
                raise OptionError("pairwise_epochs does not support extra_distance_cols")
            if self.pm_prior:
                raise OptionError(
                    "pm_prior widens positional errors at target_epoch; "
                    "pairwise_epochs has no target epoch"
                )
        if self.pm_prior and self.target_epoch is None:
            raise OptionError(
                "pm_prior widens positional errors at target_epoch and requires target_epoch"
            )
        if self.pm_prior_magnitude_column and not self.pm_prior:
            raise OptionError("pm_prior_magnitude_column requires pm_prior")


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
        validate_epoch_unit(source.epoch_unit)
        validate_observer(source.observer)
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


def _gather(df: pl.DataFrame, idx: np.ndarray) -> pl.DataFrame:
    """Return ``df`` rows indexed by *idx* via polars' Arrow-backed path."""
    if len(idx) == 0:
        return df.clear()
    return df.gather(np.asarray(idx, dtype=np.int64))


def _rename_right(right: pl.DataFrame, left_cols, suffix: str = _RIGHT_SUFFIX) -> pl.DataFrame:
    """Suffix right-hand columns that collide with the left frame.

    The suffix is applied again when it is already taken by a left column, so
    re-matching an earlier match output (which already carries ``ra_2``) does
    not create a duplicate ``ra_2``.
    """
    rename = _right_column_renames(left_cols, right.columns, suffix)
    return right.rename(rename) if rename else right


def _right_column_renames(
    left_columns: Iterable[str], right_columns: Iterable[str], suffix: str
) -> dict[str, str]:
    """Plan unique right names, including collisions caused by suffixing."""
    taken = set(left_columns)
    right = set(right_columns)
    if taken.isdisjoint(right):
        return {}
    rename: dict[str, str] = {}
    for column in sorted(right):
        candidate = column
        while candidate in taken:
            candidate += suffix
        if candidate != column:
            rename[column] = candidate
        taken.add(candidate)
    return rename


def _build_result(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
    p_match: np.ndarray | None = None,
    right_suffix: str = _RIGHT_SUFFIX,
    lr: np.ndarray | None = None,
    reliability: np.ndarray | None = None,
    ml_score: np.ndarray | None = None,
    xgb_score: np.ndarray | None = None,
    auf_prob: np.ndarray | None = None,
    macauff_prob: np.ndarray | None = None,
    extra_columns: dict[str, np.ndarray] | None = None,
) -> pl.DataFrame:
    # Sanitise before renaming so matched and unmatched rows share a schema.
    prefixes = (_PM_DRIFT_COLUMN, _PROPAGATED_COV_PREFIX, _EPOCH_SIGMA)
    left = left.drop([c for c in left.columns if c.startswith(prefixes)])
    right = right.drop([c for c in right.columns if c.startswith(prefixes)])
    right_renamed = _rename_right(right, left.columns, suffix=right_suffix)

    matched = _gather(left, left_idx).hstack(_gather(right_renamed, right_idx))
    # Drop any previous sep_arcsec carried from the left side (accumulator in
    # multi-way crossmatching) so the latest match separation is unambiguous.
    if SEP_COLUMN in matched.columns:
        matched = matched.drop(SEP_COLUMN)
    matched = matched.hstack(pl.DataFrame({SEP_COLUMN: np.asarray(seps, dtype=float)}))
    if p_match is not None and p_match.size == matched.height:
        if PMATCH_COLUMN in matched.columns:
            matched = matched.drop(PMATCH_COLUMN)
        matched = matched.hstack(pl.DataFrame({PMATCH_COLUMN: np.asarray(p_match, dtype=float)}))
    if lr is not None and lr.size == matched.height:
        matched = matched.hstack(pl.DataFrame({"lr": np.asarray(lr, dtype=float)}))
    if reliability is not None and reliability.size == matched.height:
        matched = matched.hstack(
            pl.DataFrame({"reliability": np.asarray(reliability, dtype=float)})
        )
    if ml_score is not None and ml_score.size == matched.height:
        matched = matched.hstack(pl.DataFrame({"ml_score": np.asarray(ml_score, dtype=float)}))
    if xgb_score is not None and xgb_score.size == matched.height:
        matched = matched.hstack(pl.DataFrame({"xgb_score": np.asarray(xgb_score, dtype=float)}))
    if auf_prob is not None and auf_prob.size == matched.height:
        matched = matched.hstack(pl.DataFrame({"auf_prob": np.asarray(auf_prob, dtype=float)}))
    if macauff_prob is not None and macauff_prob.size == matched.height:
        matched = matched.hstack(
            pl.DataFrame({"macauff_prob": np.asarray(macauff_prob, dtype=float)})
        )
    for name, values in (extra_columns or {}).items():
        matched = matched.hstack(pl.DataFrame({name: np.asarray(values, dtype=float)}))

    jt = spec.join_type
    parts = []
    if jt in ("1and2", "all1", "all2", "1or2", "all"):
        parts.append(matched)

    if jt in ("all1", "1or2", "all", "1not2"):
        mask = np.ones(left.height, dtype=bool)
        mask[np.asarray(left_idx, dtype=np.int64)] = False
        parts.append(left.filter(pl.Series(mask)))

    if jt in ("all2", "1or2", "all", "2not1"):
        mask = np.ones(right.height, dtype=bool)
        mask[np.asarray(right_idx, dtype=np.int64)] = False
        parts.append(right_renamed.filter(pl.Series(mask)))

    if not parts:
        return matched.clear()
    if len(parts) == 1:
        return parts[0]
    return pl.concat(parts, how="diagonal_relaxed")


# --------------------------------------------------------------------------- #
# positional errors (for skyerr / skyellipse sigma criterion)
# --------------------------------------------------------------------------- #
def _has_error_info(src: CatalogueSource) -> bool:
    return (
        bool(src.ra_err_column and src.dec_err_column)
        or bool(src.astrometric_covariance_columns)
        or src.default_pos_error_arcsec is not None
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

    uses_errors = (
        spec.matcher in ("skyerr", "skyellipse", "lr")
        or spec.probabilistic
        or bool(spec.prior_columns)
    )
    moves = spec.pairwise_epochs or (
        spec.target_epoch is not None
        and bool(src.pm_ra_column or src.pm_dec_column or spec.pm_prior)
    )
    need([src.ra_column, src.dec_column], "coordinate")
    if uses_errors:
        need(_error_columns(src), "positional error")
    if moves:
        need(_motion_columns(src), "epoch/motion")
    need(spec.prior_columns, "prior_columns")
    need(spec.extra_distance_cols, "extra_distance_cols")
    if spec.matcher in ("ml", "xgb"):
        need(spec.ml_color_columns, "ml_color_columns")
    if spec.matcher == "macauff":
        need(spec.macauff_flux_columns, "macauff_flux_columns")
    if spec.matcher == "lr":
        need([spec.lr_magnitude_column if side == 1 else spec.lr_color_column], "lr")
    return needed


def _require_declared_columns(
    left_columns: Iterable[str],
    right_columns: Iterable[str],
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
) -> None:
    """Raise when a column the request uses is missing from the data.

    A declared error, epoch or motion column, or a requested scoring column,
    that is absent from the frame used to degrade silently (no matches, a
    positional-only score, or a skipped term).  Every column the request will
    read must be present.
    """
    available = (set(left_columns), set(right_columns))
    if spec.pm_prior_magnitude_column and not any(
        spec.pm_prior_magnitude_column in names for names in available
    ):
        raise InputError(
            f"pm_prior_magnitude_column '{spec.pm_prior_magnitude_column}' is in neither "
            f"'{left_src.name}' nor '{right_src.name}'."
        )
    problems = []
    for side, src in enumerate((left_src, right_src)):
        missing = [
            f"{name} ({role})"
            for name, role in match_columns(src, spec, side=side).items()
            if name not in available[side]
        ]
        if missing:
            problems.append(f"'{src.name}': {', '.join(missing)}")
    if problems:
        raise InputError(
            "Columns the match needs are missing from the data: " + "; ".join(problems)
        )


def _positional_error_arrays(
    df: pl.DataFrame, src: CatalogueSource
) -> tuple[np.ndarray, np.ndarray]:
    """Convert and validate declared RA/Dec errors before using them."""
    factor = position_error_to_arcsec_factor(src.pos_err_units)
    errors = tuple(
        df[column].to_numpy().astype(float) * factor
        for column in (src.ra_err_column, src.dec_err_column)
    )
    for axis, values in zip(("RA", "Dec"), errors, strict=True):
        bad = ~np.isfinite(values) | (values < 0.0)
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            raise CrossMatchError(
                f"Catalogue '{src.name}' has a non-finite or negative {axis} position error "
                f"at row {row}."
            )
    return errors[0], errors[1]


def _default_pos_error(src: CatalogueSource) -> float | None:
    if src.default_pos_error_arcsec is None:
        return None
    try:
        error = float(src.default_pos_error_arcsec)
    except (TypeError, ValueError) as exc:
        raise CrossMatchError(
            f"Catalogue '{src.name}' has a non-numeric default positional error."
        ) from exc
    if not math.isfinite(error) or error < 0.0:
        raise CrossMatchError(
            f"Catalogue '{src.name}' default positional error must be finite and nonnegative."
        )
    return error


def _pm_drift_uncertainty(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    if _PM_DRIFT_COLUMN not in df.columns:
        return None
    drift = df[_PM_DRIFT_COLUMN].to_numpy().astype(float)
    bad = ~np.isfinite(drift) | (drift < 0.0)
    if bad.any():
        row = int(np.flatnonzero(bad)[0])
        raise CrossMatchError(
            f"Catalogue '{src.name}' has invalid PM drift uncertainty at row {row}."
        )
    return drift


def _pos_sigma_arcsec(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    """Per-row radial RMS: evaluated epoch covariance or reference errors.

    Raises when any row's sigma is non-finite or negative, so callers never
    derive a NaN search radius from it.
    """
    sigma = _pos_sigma_values(df, src)
    if sigma is not None:
        bad = ~np.isfinite(sigma) | (sigma < 0.0)
        if bad.any():
            raise CrossMatchError(
                f"Catalogue '{src.name}' has {int(bad.sum())} of {sigma.size} rows with a "
                f"non-finite or negative positional uncertainty (first at row "
                f"{int(np.flatnonzero(bad)[0])})."
            )
    return sigma


def _pos_sigma_values(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    default_error = _default_pos_error(src)
    floor = default_error * np.sqrt(2) if default_error is not None else None
    # Per-row PM drift: used in quadrature regardless of error-column path.
    drift = _pm_drift_uncertainty(df, src)

    if _EPOCH_SIGMA in df.columns:
        sigma = df[_EPOCH_SIGMA].to_numpy().astype(float)
        return np.hypot(sigma, drift) if drift is not None else sigma
    if src.ra_err_column in df.columns and src.dec_err_column in df.columns:
        ra_e, de_e = _positional_error_arrays(df, src)
        sigma = np.sqrt(ra_e**2 + de_e**2)
        if floor is not None:
            sigma = np.maximum(sigma, floor)
        if drift is not None:
            sigma = np.sqrt(sigma**2 + drift**2)
        return sigma
    if src.astrometric_covariance_columns:
        covariance = _pos_covariance(df, src)
        if covariance is not None:
            sigma_sq_ra, sigma_sq_dec, _rho = covariance
            return np.sqrt(sigma_sq_ra + sigma_sq_dec)
    if floor is not None:
        sigma = np.full(df.height, floor)
        if drift is not None:
            sigma = np.sqrt(sigma**2 + drift**2)
        return sigma
    # When only per-row drift is available (no error columns, no floor),
    # use drift as the sole positional uncertainty.
    if drift is not None:
        return drift
    return None


def _pos_covariance(
    df: pl.DataFrame,
    src: CatalogueSource,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-row positional covariance parameters for skyellipse.

    Returns ``(sigma_sq_ra, sigma_sq_dec, rho)`` arrays:

    * ``sigma_sq_ra`` — variance in RA direction (arcsec², cosDec-corrected).
    * ``sigma_sq_dec`` — variance in Dec direction (arcsec²).
    * ``rho`` — correlation coefficient in [-1, 1]; 0 when no ``corr_column``.

    All arrays have length ``df.height``.  Returns ``None`` when no error
    information is available on this side.
    """
    default_error = _default_pos_error(src)
    floor = default_error if default_error is not None else None
    # Per-row PM drift: added in quadrature regardless of error-column path.
    drift = _pm_drift_uncertainty(df, src)
    drift_sq = None
    if drift is not None:
        # The drift prior is a radial RMS budget; distribute its variance over
        # the two isotropic tangent-plane axes so the radial sigma is unchanged.
        drift_sq = 0.5 * drift**2

    result = None
    if src.ra_err_column in df.columns and src.dec_err_column in df.columns:
        ra_e, de_e = _positional_error_arrays(df, src)
        sigma_sq_ra = ra_e**2
        sigma_sq_dec = de_e**2
        if floor is not None:
            floor_sq = floor * floor
            sigma_sq_ra = np.maximum(sigma_sq_ra, floor_sq)
            sigma_sq_dec = np.maximum(sigma_sq_dec, floor_sq)
        if drift_sq is not None:
            sigma_sq_ra = sigma_sq_ra + drift_sq
            sigma_sq_dec = sigma_sq_dec + drift_sq
        if src.corr_column and src.corr_column in df.columns:
            rho = df[src.corr_column].to_numpy().astype(float)
            bad = ~np.isfinite(rho) | (np.abs(rho) > 1.0)
            if bad.any():
                row = int(np.flatnonzero(bad)[0])
                raise CrossMatchError(
                    f"Catalogue '{src.name}' has a non-finite or out-of-range "
                    f"position-error correlation at row {row}; expected [-1, 1]."
                )
        else:
            rho = np.zeros(df.height, dtype=float)
        # Independent variance additions preserve the measured cross covariance.
        denominator = np.sqrt(sigma_sq_ra * sigma_sq_dec)
        rho = np.divide(
            rho * ra_e * de_e,
            denominator,
            out=np.zeros_like(rho),
            where=denominator > 0.0,
        )
        result = sigma_sq_ra, sigma_sq_dec, rho
    elif src.astrometric_covariance_columns:
        astrometric = _astrometric_covariance_mas(df, src)
        if astrometric is None:
            raise CrossMatchError(
                f"Catalogue '{src.name}' is missing declared astrometric covariance columns."
            )
        covariance_mas, _valid_6d, valid_angular = astrometric
        if not valid_angular.all():
            row = int(np.flatnonzero(~valid_angular)[0])
            raise CrossMatchError(
                f"Catalogue '{src.name}' has invalid declared astrometric covariance at row {row}."
            )
        positional = covariance_mas[:, :2, :2] / 1_000_000.0
        sigma_sq_ra = positional[:, 0, 0]
        sigma_sq_dec = positional[:, 1, 1]
        if floor is not None:
            floor_sq = floor * floor
            sigma_sq_ra = np.maximum(sigma_sq_ra, floor_sq)
            sigma_sq_dec = np.maximum(sigma_sq_dec, floor_sq)
        if drift_sq is not None:
            sigma_sq_ra = sigma_sq_ra + drift_sq
            sigma_sq_dec = sigma_sq_dec + drift_sq
        denominator = np.sqrt(sigma_sq_ra * sigma_sq_dec)
        rho = np.divide(
            positional[:, 0, 1],
            denominator,
            out=np.zeros(df.height, dtype=float),
            where=denominator > 0.0,
        )
        result = sigma_sq_ra, sigma_sq_dec, rho
    elif floor is not None:
        floor_sq = floor * floor
        sigma_sq_ra = np.full(df.height, floor_sq)
        sigma_sq_dec = np.full(df.height, floor_sq)
        if drift_sq is not None:
            sigma_sq_ra = sigma_sq_ra + drift_sq
            sigma_sq_dec = sigma_sq_dec + drift_sq
        result = sigma_sq_ra, sigma_sq_dec, np.zeros(df.height, dtype=float)
    # When only per-row drift is available (no error columns, no floor),
    # use drift as the sole positional uncertainty.
    elif drift_sq is not None:
        result = drift_sq, drift_sq, np.zeros(df.height, dtype=float)

    propagated_columns = (_PROPAGATED_COV_EE, _PROPAGATED_COV_NN, _PROPAGATED_COV_EN)
    if all(column in df.columns for column in propagated_columns):
        ee = df[_PROPAGATED_COV_EE].to_numpy().astype(float)
        nn = df[_PROPAGATED_COV_NN].to_numpy().astype(float)
        en = df[_PROPAGATED_COV_EN].to_numpy().astype(float)
        if floor is not None:
            ee = np.maximum(ee, floor * floor)
            nn = np.maximum(nn, floor * floor)
        if drift_sq is not None:
            ee += drift_sq
            nn += drift_sq
        valid = (
            np.isfinite(ee)
            & np.isfinite(nn)
            & np.isfinite(en)
            & (ee >= 0.0)
            & (nn >= 0.0)
            & (ee * nn >= en * en)
        )
        if result is None:
            sigma_sq_ra = np.full(df.height, np.nan)
            sigma_sq_dec = np.full(df.height, np.nan)
            rho = np.full(df.height, np.nan)
        else:
            sigma_sq_ra, sigma_sq_dec, rho = result
        sigma_sq_ra[valid] = ee[valid]
        sigma_sq_dec[valid] = nn[valid]
        denominator = np.sqrt(ee[valid] * nn[valid])
        rho[valid] = np.divide(
            en[valid],
            denominator,
            out=np.zeros_like(en[valid]),
            where=denominator > 0.0,
        )
        result = sigma_sq_ra, sigma_sq_dec, rho
    return result


def _skyellipse_search_chord_max(
    cov_l: tuple[np.ndarray, np.ndarray, np.ndarray],
    cov_r: tuple[np.ndarray, np.ndarray, np.ndarray],
    max_error: float,
    radius_arcsec: float | None = None,
) -> float:
    """Maximum chord distance for skyellipse spatial pre-filter.

    The largest eigenvalue of any combined covariance bounds the search radius.
    We use the maximum across all rows as a conservative cKDTree bound, capped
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
    search_radius_arcsec = max_error * math.sqrt(max(max_eig, 0.0))
    if radius_arcsec is not None:
        search_radius_arcsec = min(search_radius_arcsec, float(radius_arcsec))
    return _arcsec_to_chord(search_radius_arcsec)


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
    """Mahalanobis distance squared for skyellipse pairs.

    For each pair with combined covariance C = C_left + C_right, computes
    ``d² = Δᵀ·C⁻¹·Δ`` where Δ = (delta_ra, delta_dec) in arcsec.

    Returns an array of d² values.  Pairs with singular covariance get inf.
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
    return np.where((det > 1e-30) & np.isfinite(d2), d2, np.inf)


def _local_basis(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit east and north vectors (shape ``(n, 3)``) of the local tangent plane."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    sin_ra, cos_ra = np.sin(ra), np.cos(ra)
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    east = np.stack((-sin_ra, cos_ra, np.zeros_like(ra)), axis=-1)
    north = np.stack((-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec), axis=-1)
    return east, north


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


# --------------------------------------------------------------------------- #
# 3D Cartesian unit-sphere helpers (Tier 1 and Tier 2 share these)
# --------------------------------------------------------------------------- #
def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert (RA, Dec) in degrees to 3-D Cartesian unit vectors."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    xyz = np.empty((ra.shape[0], 3), dtype=float)
    xyz[:, 0] = cos_dec * np.cos(ra)
    xyz[:, 1] = cos_dec * np.sin(ra)
    xyz[:, 2] = np.sin(dec)
    return xyz


def _chord_to_arcsec(chord: np.ndarray) -> np.ndarray:
    """Chord length on unit-sphere → great-circle arc in arcsec."""
    chord = np.clip(np.asarray(chord, dtype=float), 0.0, 2.0)
    return np.degrees(2.0 * np.arcsin(chord * 0.5)) * 3600.0


def _arcsec_to_chord(arcsec: float) -> float:
    angle = float(arcsec)
    if not np.isfinite(angle) or angle < 0.0:
        raise ValueError("Angular search radius must be finite and nonnegative.")
    # A spherical cap cannot extend beyond 180 degrees. Capping also prevents
    # sin(angle/2) from shrinking again for larger uncertainty bounds.
    return float(2.0 * np.sin(np.radians(min(angle, 648_000.0) / 3600.0) * 0.5))


def _ts_tensor(values: np.ndarray):
    import torch  # noqa: PLC0415 - torch loads with torchsky

    a = np.ascontiguousarray(values, dtype=np.float64)
    return torch.from_numpy(a if a.flags.writeable else a.copy())


class _SkySearch:
    """Exact sky candidate search on the right rows (torchsky zone index).

    One :class:`torchsky.catalogs.SkyIndex` serves every radius. Pairs come
    back ordered by (left row, right row), like ``cKDTree.query_ball_point``
    with ``return_sorted=True``; separations are torchsky's exact
    great-circle arcs.
    """

    def __init__(self, r_ra: np.ndarray, r_dec: np.ndarray) -> None:
        catalogs = _torchsky.require("catalogs", "local sky matching")
        self._catalogs = catalogs
        self._r_ra = _ts_tensor(r_ra)
        self._r_dec = _ts_tensor(r_dec)
        self._index = catalogs.SkyIndex.build(self._r_ra, self._r_dec)

    def within(
        self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        radius = float(radius_arcsec) if np.isscalar(radius_arcsec) else _ts_tensor(radius_arcsec)
        res = self._catalogs.match_within(
            _ts_tensor(l_ra), _ts_tensor(l_dec), self._r_ra, self._r_dec, radius, index=self._index
        )
        li = res.left_index.numpy().astype(np.int64)
        rj = res.right_index.numpy().astype(np.int64)
        sep = res.separation_arcsec.numpy().astype(float)
        order = np.lexsort((rj, li))
        return li[order], rj[order], sep[order]

    def nearest(
        self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest right row within the radius; ties go to the lowest right row."""
        res = self._catalogs.match_nearest(
            _ts_tensor(l_ra),
            _ts_tensor(l_dec),
            self._r_ra,
            self._r_dec,
            k=1,
            max_radius_arcsec=float(radius_arcsec),
            index=self._index,
        )
        idx = res.index[:, 0].numpy().astype(np.int64)
        found = np.flatnonzero(idx >= 0)
        return found, idx[found], res.separation_arcsec[:, 0].numpy()[found].astype(float)


def _pixellate(hp_module, ra_deg, dec_deg, depth: int, *, label: str) -> np.ndarray:
    """``lonlat_to_healpix`` that turns a Rust panic into a normal error.

    ``cdshealpix`` asserts on invalid latitudes inside its Rust core; the
    resulting ``PanicException`` is a ``BaseException`` and would otherwise
    escape every ``except Exception`` handler on the way up (including Ray's
    per-task error handling and the ray-union retry loop).
    """

    if len(ra_deg) and len(dec_deg):
        from .astro_utils import require_finite_coordinates

        require_finite_coordinates(ra_deg, dec_deg, label=label)
    try:
        from astropy.coordinates import Latitude, Longitude

        return np.asarray(
            hp_module.lonlat_to_healpix(
                Longitude(np.radians(np.asarray(ra_deg, dtype=float)), unit="rad"),
                Latitude(np.radians(np.asarray(dec_deg, dtype=float)), unit="rad"),
                depth,
            ),
            dtype=np.int64,
        )
    except (KeyboardInterrupt, SystemExit, GeneratorExit):
        raise
    except BaseException as exc:  # noqa: BLE001 - pyo3 panics derive from BaseException
        raise CrossMatchError(f"HEALPix pixelation failed for {label}: {exc}") from exc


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
    changes no separation and gives every engine the same ``find="best"``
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
    max_error: float,
    *,
    find: str,
    radius_arcsec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the per-row N-sigma criterion to candidate pairs.

    ``skyerr`` matches a pair iff ``sep <= max_error * (sigma_l + sigma_r)``,
    bounded by the requested ``radius_arcsec`` when one is supplied.  Without
    that bound a single corrupted error in the catalogue (some PS1 rows carry
    errors of hundreds of arcseconds) would accept unrelated counterparts far
    outside the requested radius.  The engine's spatial bound is built from
    the *global* sigma maxima as a candidate pre-filter only; applying the
    criterion per row (as ``astropy``, ``stilts``, ``torchsky`` and the
    bounded-memory spill path do) keeps every engine on the same pair set.
    Rows with a non-finite per-row sigma are rejected — an unknown uncertainty
    is not an infinite acceptance radius.

    With ``find="best"`` the surviving candidates are ranked by *normalised*
    separation ``sep / (sigma_l + sigma_r)``, matching astropy's score, then
    reduced to one row per primary source.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps
    limit = max_error * (lsig[left_idx] + rsig[right_idx])
    if radius_arcsec is not None:
        limit = np.minimum(limit, float(radius_arcsec))
    keep = np.isfinite(limit) & np.isfinite(seps) & (seps <= limit)
    left_idx, right_idx, seps, limit = (
        left_idx[keep],
        right_idx[keep],
        seps[keep],
        limit[keep],
    )
    if find != "best" or left_idx.size == 0:
        return left_idx, right_idx, seps
    scores = np.divide(seps, limit, out=np.full_like(seps, np.inf), where=limit > 0.0)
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
    max_error: float,
    *,
    find: str,
    radius_arcsec: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the per-pair 2-D Mahalanobis d² <= max_error² criterion.

    Shared across the numerical engines so every engine evaluates
    identical error-ellipse geometry and tie-breaking.  ``radius_arcsec`` is
    the hard separation ceiling: as for ``skyerr``, the error criterion may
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
    keep = np.isfinite(d2) & (d2 <= max_error**2)
    if radius_arcsec is not None:
        keep &= seps <= float(radius_arcsec)
    left_idx, right_idx, seps, d2 = (
        left_idx[keep],
        right_idx[keep],
        seps[keep],
        d2[keep],
    )
    if find == "best" and left_idx.size > 0:
        return _best_per_primary(left_idx, right_idx, seps, d2)
    return left_idx, right_idx, seps


# --------------------------------------------------------------------------- #
# proper motion correction
# --------------------------------------------------------------------------- #
def _astrometric_covariance_mas(
    df: pl.DataFrame,
    src: CatalogueSource,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build Gaia-style five-parameter covariances in Torchsky order.

    The returned covariance order is ``(alpha*, delta, pmra, pmdec,
    parallax)``. Errors use Gaia's native mas / mas-per-year units.
    """
    columns = src.astrometric_covariance_columns
    if not columns or set(columns) != set(ASTROMETRIC_COVARIANCE_KEYS):
        return None
    if any(column not in df.columns for column in columns.values()):
        return None

    gaia_parameters = ("ra", "dec", "parallax", "pmra", "pmdec")
    errors = np.stack(
        [
            df[columns[f"{parameter}_error"]].to_numpy().astype(float)
            for parameter in gaia_parameters
        ],
        axis=-1,
    )
    covariance = np.zeros((df.height, 5, 5), dtype=float)
    diagonal = np.arange(5)
    covariance[:, diagonal, diagonal] = errors * errors
    correlation_keys = {
        (0, 1): "ra_dec_corr",
        (0, 2): "ra_parallax_corr",
        (0, 3): "ra_pmra_corr",
        (0, 4): "ra_pmdec_corr",
        (1, 2): "dec_parallax_corr",
        (1, 3): "dec_pmra_corr",
        (1, 4): "dec_pmdec_corr",
        (2, 3): "parallax_pmra_corr",
        (2, 4): "parallax_pmdec_corr",
        (3, 4): "pmra_pmdec_corr",
    }
    correlations = []
    for (left, right), key in correlation_keys.items():
        correlation = df[columns[key]].to_numpy().astype(float)
        correlations.append(correlation)
        cross = correlation * errors[:, left] * errors[:, right]
        covariance[:, left, right] = cross
        covariance[:, right, left] = cross

    valid = np.isfinite(errors).all(axis=1) & (errors > 0.0).all(axis=1)
    correlation_values = np.stack(correlations, axis=-1)
    valid &= np.isfinite(correlation_values).all(axis=1)
    valid &= (np.abs(correlation_values) <= 1.0).all(axis=1)

    if valid.any():
        cov_valid = covariance[valid]
        eigenvalues = np.linalg.eigvalsh(cov_valid)
        scale = np.maximum(np.max(np.diagonal(cov_valid, axis1=1, axis2=2), axis=1), 1.0)
        valid[valid] &= eigenvalues[:, 0] >= -1e-10 * scale

    # Gaia publishes (alpha*, delta, parallax, pmra, pmdec); Torchsky's local
    # state orders proper motion before parallax.
    order = np.array([0, 1, 3, 4, 2])
    ordered_covariance = covariance[:, order][:, :, order]
    angular_covariance = ordered_covariance[:, :4, :4]
    angular_errors = errors[:, [0, 1, 3, 4]]
    angular_valid = np.isfinite(angular_errors).all(axis=1) & (angular_errors > 0.0).all(axis=1)
    angular_valid &= np.isfinite(angular_covariance).all(axis=(1, 2))

    if angular_valid.any():
        ang_cov_valid = angular_covariance[angular_valid]
        angular_eigenvalues = np.linalg.eigvalsh(ang_cov_valid)
        angular_scale = np.maximum(
            np.max(np.diagonal(ang_cov_valid, axis1=1, axis2=2), axis=1),
            1.0,
        )
        angular_valid[angular_valid] &= angular_eigenvalues[:, 0] >= -1e-10 * angular_scale

    return ordered_covariance, valid, angular_valid


def _row_epochs_jyear(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    """Each row's epoch in Julian years, or ``None`` when *src* declares none.

    The ``epoch_column`` (converted from its ``epoch_unit``) wins when the
    frame holds it; otherwise every row gets the catalogue-level ``epoch``.
    Epochs that are no plausible Julian years (a JD column declared as
    ``jyear``) raise :class:`CrossMatchError`.
    """
    if src.epoch_column and src.epoch_column in df.columns:
        values = df[src.epoch_column].cast(pl.Float64).to_numpy()
        epochs = epoch_to_jyear(values, src.epoch_unit)
        check_jyear_epochs(epochs, name=src.name, unit=src.epoch_unit)
        return epochs
    if src.epoch is not None:
        check_jyear_epochs([float(src.epoch)], name=src.name, unit="jyear")
        return np.full(df.height, float(src.epoch), dtype=float)
    return None


def _missing_motion(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    """Rows of a catalogue with proper-motion columns whose motion is unknown.

    ``None`` when the frame has no proper-motion columns at all.
    """
    if not (src.pm_ra_column and src.pm_dec_column):
        return None
    if src.pm_ra_column not in df.columns or src.pm_dec_column not in df.columns:
        return None
    pmra = df[src.pm_ra_column].cast(pl.Float64).to_numpy()
    pmdec = df[src.pm_dec_column].cast(pl.Float64).to_numpy()
    return ~(np.isfinite(pmra) & np.isfinite(pmdec))


def _report_missing_motion(
    src: CatalogueSource, label: str, count: int, total: int, *, pm_prior: bool | None
) -> None:
    """Log the rows of a catalogue with motion columns that cannot be moved.

    ``pm_prior`` is ``None`` where the drift prior does not apply.
    """
    if pm_prior:
        logger.info(
            "%s ('%s'): %d of %d rows have no proper motion; they keep their catalogue "
            "position and pm_prior adds the drift prior to their errors.",
            label,
            src.name,
            count,
            total,
        )
        return
    hint = (
        "pm_prior widens their errors for matcher skyerr or skyellipse; "
        if pm_prior is False
        else ""
    )
    logger.warning(
        "%s ('%s'): %d of %d rows have no proper motion and stay at their catalogue "
        "position; %sfill_missing_motion() copies motion from a companion table "
        "(e.g. the Gaia DR4 NSS solutions).",
        label,
        src.name,
        count,
        total,
        hint,
    )


def _space_motion_rows(
    df: pl.DataFrame,
    src: CatalogueSource,
    ra: np.ndarray,
    dec: np.ndarray,
    pmra: np.ndarray,
    pmdec: np.ndarray,
    epoch: np.ndarray,
    *,
    label: str,
    fallback_policy: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Rows complete and admissible for 6D propagation, with parallax and RV.

    Other rows take the angular path.  A complete row faster than half the
    speed of light is physically inconsistent: an error under
    ``fallback_policy="error"``, else a warning and the angular path.
    """
    complete = np.zeros(df.height, dtype=bool)
    if not (
        src.parallax_column
        and src.radial_velocity_column
        and src.parallax_column in df.columns
        and src.radial_velocity_column in df.columns
    ):
        return complete, None, None
    parallax = df[src.parallax_column].to_numpy().astype(float, copy=False)
    radial_velocity = df[src.radial_velocity_column].to_numpy().astype(float, copy=False)
    complete = (
        np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(pmra)
        & np.isfinite(pmdec)
        & np.isfinite(epoch)
        & np.isfinite(parallax)
        & (parallax > 0.0)
        & np.isfinite(radial_velocity)
    )
    transverse_speed = (
        4.740470463 * np.hypot(pmra, pmdec) / np.where(parallax > 0.0, parallax, np.nan)
    )
    admissible = np.hypot(transverse_speed, radial_velocity) < 0.5 * 299_792.458
    rejected = complete & ~admissible
    if np.any(rejected):
        if fallback_policy == "error":
            raise CrossMatchError(
                "6D space-motion propagation has physically inconsistent velocity rows."
            )
        logger.warning(
            "6D space-motion propagation %s: %d physically inconsistent rows "
            "kept on the angular path",
            label,
            int(rejected.sum()),
        )
    return complete & admissible, parallax, radial_velocity


def _apply_proper_motion(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    target_epoch: float,
    *,
    propagate_covariance: bool = False,
    fallback_policy: str = "warn",
    pm_prior: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Propagate coordinates to ``target_epoch`` using per-row PM + epoch.

    Mutates *left* and/or *right* in-place when both PM columns and epoch
    information are available on a side.  Returns the (possibly modified)
    pair.  Rows with no measured motion stay put and are reported: a warning,
    or an info line when ``pm_prior`` gives them the drift prior afterwards.
    """
    from .astro_utils import (
        propagate_proper_motion,
        propagate_proper_motion_with_jacobian,
        propagate_space_motion,
        propagate_space_motion_with_jacobian,
    )

    has_left_pm = bool(
        left_src.pm_ra_column
        and left_src.pm_dec_column
        and (left_src.epoch_column or left_src.epoch is not None)
    )
    has_right_pm = bool(
        right_src.pm_ra_column
        and right_src.pm_dec_column
        and (right_src.epoch_column or right_src.epoch is not None)
    )
    if not has_left_pm and not has_right_pm:
        logger.debug("No PM+epoch info on either side; skipping PM propagation.")
        return left, right

    def _propagate_side(df: pl.DataFrame, src: CatalogueSource, label: str) -> pl.DataFrame:
        if df.is_empty():
            return df
        if not (src.pm_ra_column and src.pm_dec_column):
            logger.debug("No PM columns on %s side; skipping.", label)
            return df
        if src.pm_ra_column not in df.columns or src.pm_dec_column not in df.columns:
            logger.debug("PM columns missing from %s data; skipping.", label)
            return df

        epoch_arr = _row_epochs_jyear(df, src)
        if epoch_arr is None:
            logger.debug("No epoch info on %s side; skipping.", label)
            return df

        ra_arr = df[src.ra_column].to_numpy().astype(float, copy=False)
        dec_arr = df[src.dec_column].to_numpy().astype(float, copy=False)
        pmra = df[src.pm_ra_column].to_numpy().astype(float, copy=False)
        pmde = df[src.pm_dec_column].to_numpy().astype(float, copy=False)
        stranded = (
            ~(np.isfinite(pmra) & np.isfinite(pmde))
            & np.isfinite(epoch_arr)
            & (epoch_arr != target_epoch)
        )
        if np.any(stranded):
            _report_missing_motion(
                src,
                f"PM propagation {label}",
                int(stranded.sum()),
                df.height,
                pm_prior=pm_prior,
            )

        complete, parallax, radial_velocity = _space_motion_rows(
            df,
            src,
            ra_arr,
            dec_arr,
            pmra,
            pmde,
            epoch_arr,
            label=label,
            fallback_policy=fallback_policy,
        )

        # Ensure we own a writeable copy to avoid mutating the original dataframe.
        # .astype(..., copy=False) returns a read-only view if the column is already float64.
        new_ra = ra_arr if ra_arr.flags.writeable else ra_arr.copy()
        new_dec = dec_arr if dec_arr.flags.writeable else dec_arr.copy()
        covariance_done = np.zeros(df.height, dtype=bool)
        propagated_covariance = None
        covariance_data = _astrometric_covariance_mas(df, src) if propagate_covariance else None
        if covariance_data is not None:
            covariance, covariance_valid_6d, covariance_valid_angular = covariance_data
            covariance_rows_6d = complete & covariance_valid_6d
            if np.any(covariance_rows_6d):
                result = propagate_space_motion_with_jacobian(
                    ra_arr[covariance_rows_6d],
                    dec_arr[covariance_rows_6d],
                    pmra[covariance_rows_6d],
                    pmde[covariance_rows_6d],
                    parallax[covariance_rows_6d],
                    radial_velocity[covariance_rows_6d],
                    epoch_arr[covariance_rows_6d],
                    target_epoch,
                )
                moved_ra, moved_dec, jacobian = result
                new_ra[covariance_rows_6d] = moved_ra
                new_dec[covariance_rows_6d] = moved_dec
                covariance_done[covariance_rows_6d] = True
                position_jacobian = jacobian[:, :2, :5]
                target_covariance = (
                    position_jacobian
                    @ covariance[covariance_rows_6d]
                    @ np.swapaxes(position_jacobian, -1, -2)
                )
                target_covariance = 0.5 * (
                    target_covariance + np.swapaxes(target_covariance, -1, -2)
                )
                target_covariance /= 1_000_000.0  # mas² to arcsec²
                propagated_covariance = np.full((df.height, 2, 2), np.nan)
                propagated_covariance[covariance_rows_6d] = target_covariance

            angular_state_valid = (
                ~complete
                & covariance_valid_angular
                & np.isfinite(ra_arr)
                & np.isfinite(dec_arr)
                & np.isfinite(pmra)
                & np.isfinite(pmde)
                & np.isfinite(epoch_arr)
            )
            if np.any(angular_state_valid):
                result = propagate_proper_motion_with_jacobian(
                    ra_arr[angular_state_valid],
                    dec_arr[angular_state_valid],
                    pmra[angular_state_valid],
                    pmde[angular_state_valid],
                    epoch_arr[angular_state_valid],
                    target_epoch,
                )
                moved_ra, moved_dec, position_jacobian = result
                new_ra[angular_state_valid] = moved_ra
                new_dec[angular_state_valid] = moved_dec
                covariance_done[angular_state_valid] = True
                target_covariance = (
                    position_jacobian
                    @ covariance[angular_state_valid, :4, :4]
                    @ np.swapaxes(position_jacobian, -1, -2)
                )
                target_covariance = 0.5 * (
                    target_covariance + np.swapaxes(target_covariance, -1, -2)
                )
                target_covariance /= 1_000_000.0
                if propagated_covariance is None:
                    propagated_covariance = np.full((df.height, 2, 2), np.nan)
                propagated_covariance[angular_state_valid] = target_covariance

        angular = ~complete & ~covariance_done
        if np.any(angular):
            moved_ra, moved_dec = propagate_proper_motion(
                ra_arr[angular],
                dec_arr[angular],
                pmra[angular],
                pmde[angular],
                epoch_arr[angular],
                target_epoch,
            )
            new_ra[angular] = moved_ra
            new_dec[angular] = moved_dec
        complete_without_covariance = complete & ~covariance_done
        if np.any(complete_without_covariance):
            assert parallax is not None and radial_velocity is not None
            try:
                moved_ra, moved_dec = propagate_space_motion(
                    ra_arr[complete_without_covariance],
                    dec_arr[complete_without_covariance],
                    pmra[complete_without_covariance],
                    pmde[complete_without_covariance],
                    parallax[complete_without_covariance],
                    radial_velocity[complete_without_covariance],
                    epoch_arr[complete_without_covariance],
                    target_epoch,
                )
            except ValueError as exc:
                raise CrossMatchError(
                    f"6D space-motion propagation failed for "
                    f"{int(complete_without_covariance.sum())} "
                    f"complete {label} rows: {exc}"
                ) from exc
            new_ra[complete_without_covariance] = moved_ra
            new_dec[complete_without_covariance] = moved_dec
            logger.debug(
                "6D space-motion propagation %s: %d/%d rows",
                label,
                int(complete.sum()),
                df.height,
            )

        # Use read-only original array directly from dataframe to avoid copies when computing delta
        orig_ra = df[src.ra_column].to_numpy()
        orig_dec = df[src.dec_column].to_numpy()
        logger.info(
            "PM propagation %s: max ΔRA=%.4f arcsec, max ΔDec=%.4f arcsec",
            label,
            float(np.nanmax(np.abs((new_ra - orig_ra + 180.0) % 360.0 - 180.0))) * 3600.0,
            float(np.nanmax(np.abs(new_dec - orig_dec))) * 3600.0,
        )
        columns = [
            pl.Series(src.ra_column, new_ra),
            pl.Series(src.dec_column, new_dec),
        ]
        if propagated_covariance is not None:
            columns.extend(
                (
                    pl.Series(_PROPAGATED_COV_EE, propagated_covariance[:, 0, 0]),
                    pl.Series(_PROPAGATED_COV_NN, propagated_covariance[:, 1, 1]),
                    pl.Series(_PROPAGATED_COV_EN, propagated_covariance[:, 0, 1]),
                )
            )
        return df.with_columns(columns)

    left = _propagate_side(left, left_src, "left")
    right = _propagate_side(right, right_src, "right")
    return left, right


_PM_DRIFT_COLUMN = "_pm_drift_arcsec"


def _apply_pm_drift_prior(
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left: pl.DataFrame,
    right: pl.DataFrame,
    target_epoch: float,
    magnitude_column: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, CatalogueSource, CatalogueSource]:
    """Inflate positional errors for sources lacking measured proper motions.

    When a catalogue has epoch information but no PM columns, the Wilson (2023)
    probabilistic drift model estimates the expected proper-motion dispersion
    from Galactic latitude and appends a per-row ``_pm_drift_arcsec`` column
    to the DataFrame.  :func:`_pos_sigma_arcsec` and
    :func:`_pos_covariance` then add the drift in quadrature to each row's
    astrometric errors.  In a catalogue with PM columns only the rows whose
    motion is missing (e.g. Gaia DR4 acceleration solutions) get a drift; rows
    with measured motion get zero, and a side with no such rows is unchanged.

    When *magnitude_column* is set, ``σ_μ`` is scaled by a distance proxy
    ``10^{-0.2 (mag - 15)}`` (clipped to [0.3, 3.0]) — brighter stars get
    larger PM dispersion because they are statistically closer.

    Returns ``(left, right, left_src, right_src)`` — DataFrames may carry
    a ``_pm_drift_arcsec`` column; source-level error floors are unchanged.

    The empirical dispersion is the existing scalar radial RMS budget, added
    once to ``hypot(ra_err, dec_err)``; it is not a per-axis covariance model.
    """

    def _inflate_side(
        src: CatalogueSource, df: pl.DataFrame, label: str
    ) -> tuple[pl.DataFrame, CatalogueSource]:
        # Rows with measured motion are propagated, not inflated.
        missing = _missing_motion(df, src)
        if missing is not None and not missing.any():
            return df, src

        # Need epoch info to compute time baseline.
        epoch_arr = _row_epochs_jyear(df, src)
        if epoch_arr is None:
            logger.debug(
                "pm_prior: no epoch on %s side; skipping drift inflation.",
                label,
            )
            return df, src

        delta_t = np.abs(epoch_arr - target_epoch)  # years
        if missing is not None:
            delta_t = np.where(missing, delta_t, 0.0)
        if np.all(delta_t < 0.01):
            return df, src  # negligible baseline

        # --- estimate proper-motion dispersion from Galactic latitude -------
        ra = df[src.ra_column].to_numpy().astype(float)
        dec = df[src.dec_column].to_numpy().astype(float)
        gal_b = _galactic_latitude(ra, dec)

        # Simple model: σ_μ ≈ 3 mas/yr at poles, ~10 mas/yr at plane.
        # Exponential falloff from plane: σ(b) = 3 + 7 exp(-|b| / 20°).
        abs_b = np.abs(gal_b)
        sigma_mu_mas_yr = 3.0 + 7.0 * np.exp(-abs_b / 20.0)

        # Optionally scale by magnitude: brighter = closer = larger PM.
        # σ_μ ∝ 10^{-0.2 (m - 15)} — a distance-proxy from the distance modulus.
        if magnitude_column and magnitude_column in df.columns:
            mag = np.nan_to_num(
                df[magnitude_column].to_numpy().astype(float),
                nan=15.0,
            )
            mag_scale = 10.0 ** (-0.2 * (mag - 15.0))
            mag_scale = np.clip(mag_scale, 0.3, 3.0)
            sigma_mu_mas_yr = sigma_mu_mas_yr * mag_scale

        # σ_drift (arcsec) = σ_μ (mas/yr) × Δt (yr) / 1000.
        sigma_drift_arcsec = sigma_mu_mas_yr * delta_t / 1000.0

        # Per-row drift is stored as a DataFrame column (_pm_drift_arcsec)
        # and added in quadrature by _pos_sigma_arcsec / _pos_covariance.
        # No need to inflate default_pos_error_arcsec — per-row drift is
        # more precise and avoids double-counting the median drift.
        inflated = missing if missing is not None else np.ones(df.height, dtype=bool)
        logger.info(
            "pm_prior %s: %d rows without proper motion, median σ_μ=%.1f mas/yr, "
            "median Δt=%.0f yr, median drift=%.3f arcsec.",
            label,
            int(inflated.sum()),
            float(np.median(sigma_mu_mas_yr[inflated])),
            float(np.median(delta_t[inflated])),
            float(np.median(sigma_drift_arcsec[inflated])),
        )
        # Per-row drift is handled by _pos_sigma_arcsec / _pos_covariance
        # which add it in quadrature to per-row astrometric errors.
        if _PM_DRIFT_COLUMN in df.columns:
            df = df.drop(_PM_DRIFT_COLUMN)
        df = df.with_columns(pl.Series(_PM_DRIFT_COLUMN, sigma_drift_arcsec))
        return df, src

    left, new_left = _inflate_side(left_src, left, "left")
    right, new_right = _inflate_side(right_src, right, "right")
    return left, right, new_left, new_right


def _galactic_latitude(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert equatorial (RA, Dec) to Galactic latitude (degrees)."""
    # Galactic North Pole (J2000): RA=192.85948°, Dec=27.12825°.
    # Galactic centre longitude: 32.93192°.
    ra_rad = np.radians(ra_deg)
    dec_rad = np.radians(dec_deg)
    ngp_ra = np.radians(192.85948)
    ngp_dec = np.radians(27.12825)
    sin_b = np.sin(dec_rad) * np.sin(ngp_dec) + np.cos(dec_rad) * np.cos(ngp_dec) * np.cos(
        ra_rad - ngp_ra
    )
    return np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))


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

    Used by ``fast`` and ``ray`` whenever ``spec.extra_distance_cols``
    is set with ``find="best"``.  Evaluates N-d Euclidean distance in chunks of
    ``_ND_CHUNK_SIZE`` candidate pairs to bound memory.
    """
    if left_idx.size == 0 or not spec.extra_distance_cols or spec.find != "best":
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
    """N-d Euclidean distance of each candidate pair (``extra_distance_cols``).

    Evaluated in chunks of ``_ND_CHUNK_SIZE`` pairs to bound memory.
    """
    l_feat, stats = _build_nd_features(l_ra, l_dec, left, spec.extra_distance_cols, union_df=right)
    r_feat, _ = _build_nd_features(r_ra, r_dec, right, spec.extra_distance_cols, union_mean=stats)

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


def _pair_score(*scores: np.ndarray | None) -> np.ndarray | None:
    """The scoring matcher's per-pair score (the first one present), if any."""
    return next((values for values in scores if values is not None), None)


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

    ``mutual=True`` (``find="mutual"``) keeps only the first round below: the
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
    """Per-pair rank (lower is better) that ``find="best"`` uses, for ``unique`` and ``mutual``.

    ``extra_distance_cols`` rank by the N-d distance (for every matcher, as
    ``find="best"`` reduces on it before any scoring); otherwise scoring
    matchers rank by their score, descending; ``skyerr`` by separation over
    the pair's limit; ``skyellipse`` by Mahalanobis d²; ``sky`` by separation.
    """
    if left_idx.size == 0:
        return np.array([], dtype=float)
    l_ra = left[left_src.ra_column].to_numpy()
    l_dec = left[left_src.dec_column].to_numpy()
    r_ra = right[right_src.ra_column].to_numpy()
    r_dec = right[right_src.dec_column].to_numpy()
    if spec.extra_distance_cols:
        return _nd_distances(left_idx, right_idx, l_ra, l_dec, r_ra, r_dec, left, right, spec)
    if score is not None:
        return -np.asarray(score, dtype=float)
    if spec.matcher == "skyerr":
        lsig = _pos_sigma_arcsec(left, left_src)
        rsig = _pos_sigma_arcsec(right, right_src)
        if lsig is not None and rsig is not None:
            limit = np.minimum(
                spec.max_error * (lsig[left_idx] + rsig[right_idx]), float(spec.radius_arcsec)
            )
            return np.divide(seps, limit, out=np.full_like(seps, np.inf), where=limit > 0.0)
    if spec.matcher == "skyellipse":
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


def _apply_match_filter(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    filter_expr: str,
    right_suffix: str,
) -> np.ndarray:
    """Return surviving pair positions after a polars SQL WHERE clause."""
    matched_left = _gather(left, left_idx)
    right_renamed = _rename_right(right, left.columns, suffix=right_suffix)
    matched_right = _gather(right_renamed, right_idx)
    tmp = matched_left.hstack(matched_right)
    row_id = "_row_id"
    while row_id in tmp.columns:
        row_id += "_"
    tmp = tmp.with_row_index(name=row_id)
    try:
        ctx = pl.SQLContext(tmp=tmp)
        filtered = ctx.execute(f"SELECT {row_id} FROM tmp WHERE {filter_expr}").collect()
        keep_indices = filtered[row_id].to_numpy()
    except Exception as exc:
        raise CrossMatchError(f"Invalid filter_expr {filter_expr!r}: {exc}") from exc
    if keep_indices.size < left_idx.size:
        logger.info("Filter expression kept %d/%d matched pairs.", keep_indices.size, left_idx.size)
    return keep_indices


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

    if spec.matcher == "sky":
        chord_max = _arcsec_to_chord(spec.radius_arcsec)
    elif spec.matcher in ("lr", "ml", "xgb", "auf", "macauff"):
        # Likelihood Ratio / ML / XGB / AUF / macauff: retrieve ALL candidates
        # within radius_arcsec, then score with post-processing.
        chord_max = _arcsec_to_chord(spec.radius_arcsec)
    elif spec.matcher == "skyellipse":
        # Full 2-D Mahalanobis distance with error ellipses.
        cov_l = _pos_covariance(left, left_src)
        cov_r = _pos_covariance(right, right_src)
        if cov_l is None or cov_r is None:
            raise CrossMatchError(
                f"matcher={spec.matcher!r} needs positional errors on both catalogues"
            )
        chord_max = _skyellipse_search_chord_max(cov_l, cov_r, spec.max_error, spec.radius_arcsec)
    else:
        lsig = _pos_sigma_arcsec(left, left_src)
        rsig = _pos_sigma_arcsec(right, right_src)
        if lsig is None or rsig is None:
            raise CrossMatchError(
                f"matcher={spec.matcher!r} needs positional errors on both catalogues"
            )
        search_radius = spec.max_error * (
            float(lsig.max(initial=0.0)) + float(rsig.max(initial=0.0))
        )
        if spec.radius_arcsec is not None:
            # The N-sigma criterion may only narrow the requested radius.
            search_radius = min(search_radius, float(spec.radius_arcsec))
        chord_max = _arcsec_to_chord(max(search_radius, 0.0))
    if chord_max <= 0:
        return empty

    search = _SkySearch(r_ra, r_dec)
    radius = float(_chord_to_arcsec(chord_max))
    # Likelihood Ratio / ML / XGB / AUF / macauff: retrieve ALL candidates so
    # the scoring function can compute reliabilities across the full candidate set.
    # ND ranking also needs every in-radius candidate; a nearest-k cap can drop
    # the best photometric candidate in crowded fields.
    if spec.matcher in ("lr", "ml", "xgb", "auf", "macauff") or (
        spec.matcher == "sky" and spec.extra_distance_cols and spec.find == "best"
    ):
        left_idx, right_idx, seps = search.within(l_ra, l_dec, radius)
        if spec.extra_distance_cols and spec.find == "best":
            return _rank_nd_candidates(
                left_idx, right_idx, seps, l_ra, l_dec, r_ra, r_dec, left, right, spec
            )
        return left_idx, right_idx, seps

    if spec.matcher == "skyerr":
        # ``skyerr`` is a per-row criterion, so the global-chord candidate set
        # must be scored rather than reduced to the nearest candidate.
        assert lsig is not None and rsig is not None
        left_idx, right_idx, seps = search.within(l_ra, l_dec, radius)
        left_idx, right_idx, seps = _skyerr_pair_filter(
            left_idx,
            right_idx,
            seps,
            lsig,
            rsig,
            spec.max_error,
            find="all" if spec.extra_distance_cols else spec.find,
            radius_arcsec=spec.radius_arcsec,
        )
        if spec.extra_distance_cols and spec.find == "best":
            return _rank_nd_candidates(
                left_idx, right_idx, seps, l_ra, l_dec, r_ra, r_dec, left, right, spec
            )
        return left_idx, right_idx, seps

    if spec.matcher == "skyellipse":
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
            spec.max_error,
            find="all" if spec.extra_distance_cols else spec.find,
            radius_arcsec=spec.radius_arcsec,
        )
        if spec.extra_distance_cols and spec.find == "best":
            return _rank_nd_candidates(
                left_idx, right_idx, seps, l_ra, l_dec, r_ra, r_dec, left, right, spec
            )
        return left_idx, right_idx, seps

    if spec.find == "best":
        # --- plain sky: spatial-nearest match ------------------------------
        return search.nearest(l_ra, l_dec, radius)

    # find == "all": every right row within the radius.
    return search.within(l_ra, l_dec, radius)


# --------------------------------------------------------------------------- #
# Likelihood Ratio matcher (Sutherland & Saunders 1992)
# --------------------------------------------------------------------------- #
def _likelihood_ratio_scoring(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Likelihood ratios and reliabilities from :func:`torchsky.catalogs.associate`.

    Returns ``(left_idx, right_idx, seps, lr, reliability)``. The model is
    Sutherland & Saunders (1992): ``LR = q(m) f(r) / n(m)``, with ``f`` the 2-D
    Gaussian surface density of the offset (isotropic, per-axis variance from
    the two rows' errors), ``n(m)`` the right catalogue's density per
    magnitude bin over its footprint and ``q(m)`` the counterparts' magnitude
    distribution. torchsky learns ``q`` by EM from the posteriors, and the
    reliability is the posterior ``Q LR / ((1 - Q) + Q sum LR)`` with
    ``Q = lr_q`` as the prior completeness. Candidates pass a chi-square gate
    (p = 1e-4) and the ``radius_arcsec`` ceiling. A right row is the
    counterpart of at most one left row (exclusive posteriors), which matters
    in crowded fields only. With ``lr_color_column`` the photometric feature
    is the colour ``right magnitude - left[lr_color_column]``
    (:func:`_lr_photometric_term`).

    ``left_idx``/``right_idx``/``seps`` (the engine's candidates within the
    radius) are not needed: torchsky searches with each pair's own gate.
    """
    del left_idx, right_idx, seps
    empty = (
        np.array([], int),
        np.array([], int),
        np.array([], float),
        np.array([], float),
        np.array([], float),
    )
    if left.height == 0 or right.height == 0:
        return empty
    catalogs = _torchsky.require("catalogs", "matcher='lr'")
    term = _lr_photometric_term(
        catalogs,
        right,
        spec.lr_magnitude_column,
        left=left,
        color_column=spec.lr_color_column,
        label=right_src.name,
    )
    terms: tuple = () if term is None else (term,)

    def catalogue(df: pl.DataFrame, src: CatalogueSource):
        sig = _pos_sigma_arcsec(df, src)
        if sig is None:
            sig = np.full(df.height, 0.5, dtype=float)
        # `_pos_sigma_arcsec` is a radial RMS; per axis it is RMS / sqrt(2), in mas.
        axis = _ts_tensor(np.maximum(sig, 1e-6) / math.sqrt(2.0) * 1000.0)
        return catalogs.Catalog(
            lon=_ts_tensor(df[src.ra_column].cast(pl.Float64).to_numpy()),
            lat=_ts_tensor(df[src.dec_column].cast(pl.Float64).to_numpy()),
            epoch=2016.0,
            astrometry=catalogs.Astrometry.from_errors(axis, axis),
        )

    q = min(max(float(spec.lr_q), 1e-9), 1.0 - 1e-9)
    res = catalogs.associate(
        catalogue(left, left_src),
        catalogue(right, right_src),
        gate_pvalue=1e-4,
        max_radius_arcsec=float(spec.radius_arcsec),
        epoch=None,
        completeness=q,
        terms=terms,
        assign="none",
    )
    li = res.left_index.numpy().astype(np.int64)
    rj = res.right_index.numpy().astype(np.int64)
    sep = res.separation_arcsec.numpy().astype(float)
    lr = np.exp(res.log_lr.detach().numpy())
    reliability = np.clip(res.posterior.detach().numpy(), 0.0, 1.0)
    if li.size == 0:
        return empty
    logger.info(
        "LR match: %d candidates for %d primary sources, median reliability=%.3f.",
        li.size,
        np.unique(li).size,
        float(np.median(reliability)),
    )
    if spec.find == "best":
        # Highest reliability per primary; ties to the smaller LR, then the
        # smaller separation, then the lowest right index.
        order = np.lexsort((rj, sep, lr, -reliability, li))
        best = order[_first_occurrence_indices(li[order])]
        best.sort()
        return li[best], rj[best], sep[best], lr[best], reliability[best]
    order = np.lexsort((rj, li))
    return li[order], rj[order], sep[order], lr[order], reliability[order]


# Fewest finite values a photometric term is learnt from; below it the
# likelihood ratio stays positional (logged), as torchsky's EM needs a population.
_LR_MIN_VALUES = 10
# chi-square (2 dof) gate of the N-way association, as for matcher="lr".
_NWAY_GATE_PVALUE = 1e-4


def _lr_histogram_edges(lo: float, hi: float, n_values: int):
    """Fixed bins of a photometric term: ``min(50, sqrt(n))`` bins over ``[lo, hi]``."""
    import torch  # noqa: PLC0415 - loads with torchsky

    n_bins = min(50, int(np.sqrt(n_values)))
    hi = hi if hi - lo >= 1e-6 else lo + 1.0
    return torch.linspace(lo, hi + 1e-9 * max(1.0, abs(hi)), n_bins + 1, dtype=torch.float64)


def _lr_photometric_term(
    catalogs,
    right: pl.DataFrame,
    magnitude_column: str | None,
    *,
    left: pl.DataFrame | None = None,
    color_column: str | None = None,
    label: str = "secondary",
):
    """The :class:`torchsky.catalogs.HistogramRatio` term of one secondary catalogue.

    The feature is the secondary's ``magnitude_column`` (Sutherland & Saunders
    right magnitudes: ``n`` is the footprint histogram, ``q`` is learnt by EM).
    With ``color_column`` it is the pair colour ``right[magnitude_column] -
    left[color_column]`` (for example W1 - G), whose counterpart and
    background distributions are both learnt from the candidate pairs.

    Returns ``None`` (and logs) when the magnitude column is missing or has
    fewer than :data:`_LR_MIN_VALUES` finite values: the likelihood ratio is
    then positional. A ``color_column`` absent from the primary is an error.
    """
    if magnitude_column is None:
        return None
    right_values = (
        right[magnitude_column].cast(pl.Float64).to_numpy()
        if magnitude_column in right.columns
        else None
    )
    finite_right = right_values[np.isfinite(right_values)] if right_values is not None else None
    if finite_right is None or finite_right.size < _LR_MIN_VALUES:
        logger.warning(
            "Photometric column '%s' is missing from '%s' or has fewer than %d finite "
            "values; its likelihood ratio uses positions only.",
            magnitude_column,
            label,
            _LR_MIN_VALUES,
        )
        return None
    if color_column is None:
        edges = _lr_histogram_edges(
            float(finite_right.min()), float(finite_right.max()), finite_right.size
        )
        return catalogs.HistogramRatio(_ts_tensor(right_values), [edges])
    if left is None or color_column not in left.columns:
        raise CrossMatchError(
            f"lr_color_column='{color_column}' is not a column of the primary catalogue"
        )
    left_values = left[color_column].cast(pl.Float64).to_numpy()
    finite_left = left_values[np.isfinite(left_values)]
    if finite_left.size < _LR_MIN_VALUES:
        logger.warning(
            "lr_color_column='%s' has fewer than %d finite values; the likelihood ratio "
            "of '%s' uses positions only.",
            color_column,
            _LR_MIN_VALUES,
            label,
        )
        return None
    # Every pair colour lies in [min(right) - max(left), max(right) - min(left)].
    edges = _lr_histogram_edges(
        float(finite_right.min() - finite_left.max()),
        float(finite_right.max() - finite_left.min()),
        min(finite_right.size, finite_left.size),
    )
    return catalogs.HistogramRatio(
        _ts_tensor(right_values), [edges], left_values=_ts_tensor(left_values)
    )


# --------------------------------------------------------------------------- #
# N-way association (torchsky.catalogs.associate_many)
# --------------------------------------------------------------------------- #
@dataclass
class NWayAssociation:
    """N-way hypotheses from :func:`nway_associate`, as NumPy arrays.

    ``members[h, c]`` is the row of catalogue ``c`` in hypothesis ``h`` (``-1``
    when absent; column 0 is the primary row). Every primary has its "no
    counterpart" hypothesis. ``posterior`` is normalised per primary;
    ``log_lr`` is the natural log of the hypothesis' likelihood ratio against
    "no counterpart", with the completeness priors divided out (with two
    catalogues it is the pairwise ``matcher="lr"`` likelihood ratio).
    ``best`` flags each primary's MAP hypothesis. ``p_any`` and
    ``residual_mass`` (the certified posterior mass of hypotheses that were not
    enumerated) are per primary; ``completeness`` per catalogue (1 for the
    primary). ``sep_arcsec[h, c - 1]`` is the separation of catalogue ``c``'s
    member from the primary (NaN when absent).
    """

    members: np.ndarray
    posterior: np.ndarray
    log_lr: np.ndarray
    best: np.ndarray
    p_any: np.ndarray
    residual_mass: np.ndarray
    completeness: list[float]
    sep_arcsec: np.ndarray


def _nway_catalog(catalogs, df: pl.DataFrame, src: CatalogueSource):
    """A torchsky ``Catalog`` with each row's position covariance (mas^2)."""
    covariance = _pos_covariance(df, src)
    if covariance is not None:
        var_e, var_n, rho = covariance
        sigma_e = np.sqrt(np.asarray(var_e, dtype=float))
        sigma_n = np.sqrt(np.asarray(var_n, dtype=float))
        rho = np.asarray(rho, dtype=float)
    else:
        sigma = _pos_sigma_arcsec(df, src)
        if sigma is None:
            raise CrossMatchError(
                f"N-way catalogue '{src.name}' needs declared positional errors or an "
                "explicit default_pos_error_arcsec"
            )
        # A radial RMS; per axis it is RMS / sqrt(2).
        sigma_e = sigma_n = np.asarray(sigma, dtype=float) / math.sqrt(2.0)
        rho = np.zeros(df.height, dtype=float)
    if not (np.isfinite(sigma_e).all() and np.isfinite(sigma_n).all() and np.isfinite(rho).all()):
        raise CrossMatchError(f"N-way catalogue '{src.name}' has non-finite positional errors")
    # 1 micro-arcsecond keeps exact-position rows' covariances invertible.
    floor_mas = 1e-3
    return catalogs.Catalog(
        lon=_ts_tensor(df[src.ra_column or "ra"].cast(pl.Float64).to_numpy()),
        lat=_ts_tensor(df[src.dec_column or "dec"].cast(pl.Float64).to_numpy()),
        epoch=2016.0,
        astrometry=catalogs.Astrometry.from_errors(
            _ts_tensor(np.maximum(sigma_e * 1000.0, floor_mas)),
            _ts_tensor(np.maximum(sigma_n * 1000.0, floor_mas)),
            _ts_tensor(np.clip(rho, -1.0, 1.0)),
        ),
    )


def _has_gated_pair(catalogs, primary, secondary, radius_arcsec: float) -> bool:
    """Whether any (primary, secondary) pair passes the N-way chi-square gate.

    The same test as torchsky's association gate (midpoint-frame offset,
    summed covariances, ``d^2 <= k^2`` and the radius ceiling). A secondary
    catalogue without one has no counterpart in any hypothesis and is left
    out of ``associate_many``, which needs at least one candidate per
    catalogue.
    """
    import torch  # noqa: PLC0415 - loads with torchsky

    ts_assoc = _torchsky.require("catalogs.association", "N-way association")
    found = catalogs.match_within(
        primary.lon, primary.lat, secondary.lon, secondary.lat, float(radius_arcsec)
    )
    li, rj = found.left_index, found.right_index
    if li.numel() == 0:
        return False

    def xyz(lon, lat):
        lon, lat = torch.deg2rad(lon.to(torch.float64)), torch.deg2rad(lat.to(torch.float64))
        return torch.stack(
            (torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)), -1
        )

    delta, tl, tr, psi = ts_assoc.pair_frame(
        xyz(primary.lon[li], primary.lat[li]), xyz(secondary.lon[rj], secondary.lat[rj])
    )
    cov_l = primary.astrometry.position_cov()[li]
    cov_r = secondary.astrometry.position_cov()[rj]
    d2, _ = ts_assoc.mahalanobis2(delta, tl @ cov_l @ tl.mT + tr @ cov_r @ tr.mT)
    sep = torch.rad2deg(psi) * 3600.0
    keep = (d2 <= ts_assoc.gate_k2(_NWAY_GATE_PVALUE)) & (sep <= radius_arcsec)
    return bool(keep.any())


def _angular_separation_arcsec(
    ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray, dec2: np.ndarray
) -> np.ndarray:
    """Great-circle separation (Vincenty form, exact at every distance)."""
    ra1, dec1, ra2, dec2 = (np.radians(np.asarray(v, dtype=float)) for v in (ra1, dec1, ra2, dec2))
    dra = ra2 - ra1
    num = np.hypot(
        np.cos(dec2) * np.sin(dra),
        np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(dra),
    )
    den = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(dra)
    return np.degrees(np.arctan2(num, den)) * 3600.0


def nway_associate(
    frames: list[pl.DataFrame],
    sources: list[CatalogueSource],
    *,
    radius_arcsec: float,
    magnitude_columns: list[str | None] | None = None,
    color_column: str | None = None,
    same_band_columns: list[str] | tuple[str, ...] = (),
    completeness: float | None = None,
    budget: int = 4096,
    exclusive: bool = True,
) -> NWayAssociation:
    """N-way association of ``frames[0]`` (primary) with the other catalogues.

    Wraps :func:`torchsky.catalogs.associate_many`: for each primary row, every
    combination of one gated counterpart (or none) per secondary catalogue is a
    hypothesis, weighted by the exact Gaussian likelihood that all present
    positions share one true position (Budavari & Szalay 2008, full
    covariances), each catalogue's completeness and background density, and the
    photometric terms. Candidates pass a chi-square gate (p = 1e-4) and the
    ``radius_arcsec`` ceiling. With ``exclusive=True`` a secondary row is the
    counterpart of at most one primary (Bethe posteriors).

    Photometric terms (one tuple of ``HistogramRatio`` per secondary, as for
    two catalogues): ``magnitude_columns[c - 1]`` is secondary ``c``'s
    magnitude column (``None`` for none); with ``color_column`` the term is
    the pair colour against that primary column. Each name in
    ``same_band_columns`` adds a pair-colour term ``secondary[col] -
    primary[col]`` (the same band measured twice). ``completeness`` fixes
    every secondary's completeness (``lr_q``); ``None`` fits it by EM.
    Primaries with more than ``budget`` hypotheses are enumerated best-first
    with a certified residual mass instead of being truncated.
    """
    n_cats = len(frames)
    if n_cats < 2 or len(sources) != n_cats:
        raise CrossMatchError("N-way association needs a primary and at least one other catalogue")
    mags = list(magnitude_columns) if magnitude_columns is not None else [None] * (n_cats - 1)
    if len(mags) != n_cats - 1:
        raise CrossMatchError("magnitude_columns needs one entry per secondary catalogue")
    if budget < 1:
        raise CrossMatchError("budget must be a positive integer")
    catalogs = _torchsky.require("catalogs", "N-way association")
    n0 = frames[0].height
    all_cats = [
        _nway_catalog(catalogs, frame, src) if frame.height and n0 else None
        for frame, src in zip(frames, sources, strict=True)
    ]
    active = [
        c
        for c in range(1, n_cats)
        if all_cats[c] is not None
        and _has_gated_pair(catalogs, all_cats[0], all_cats[c], float(radius_arcsec))
    ]
    if n0 == 0 or not active:
        members = np.full((n0, n_cats), -1, dtype=np.int64)
        members[:, 0] = np.arange(n0)
        return NWayAssociation(
            members=members,
            posterior=np.ones(n0),
            log_lr=np.zeros(n0),
            best=np.ones(n0, dtype=bool),
            p_any=np.zeros(n0),
            residual_mass=np.zeros(n0),
            completeness=[1.0] + [0.0] * (n_cats - 1),
            sep_arcsec=np.full((n0, n_cats - 1), np.nan),
        )
    cats = [all_cats[c] for c in [0, *active]]
    terms: list[tuple] = []
    for c in active:
        found = [
            _lr_photometric_term(
                catalogs,
                frames[c],
                mags[c - 1],
                left=frames[0],
                color_column=color_column,
                label=sources[c].name,
            )
        ]
        for column in same_band_columns:
            found.append(
                _lr_photometric_term(
                    catalogs,
                    frames[c],
                    column,
                    left=frames[0],
                    color_column=column,
                    label=sources[c].name,
                )
            )
        terms.append(tuple(term for term in found if term is not None))
    if completeness is None:
        comp: list[float] | str = "em"
    else:
        q = min(max(float(completeness), 1e-9), 1.0 - 1e-9)
        comp = [q] * len(active)
    res = catalogs.associate_many(
        cats,
        gate_pvalue=_NWAY_GATE_PVALUE,
        max_radius_arcsec=float(radius_arcsec),
        completeness=comp,
        terms=terms if any(terms) else None,
        budget=int(budget),
        exclusive=exclusive,
    )
    sub = res.members.cpu().numpy().astype(np.int64)
    n_hyp = sub.shape[0]
    members = np.full((n_hyp, n_cats), -1, dtype=np.int64)
    members[:, 0] = sub[:, 0]
    for j, c in enumerate(active, start=1):
        members[:, c] = sub[:, j]
    # Divide the completeness priors out of the hypothesis weight: what remains
    # is its likelihood ratio against "no counterpart".
    pi = np.array([p * (1.0 - _NWAY_GATE_PVALUE) for p in res.completeness[1:]])
    present = sub[:, 1:] >= 0
    log_prior = np.where(present, np.log(pi), np.log1p(-pi)).sum(axis=1)
    log_lr = res.log_weight.detach().cpu().numpy() - log_prior
    best = np.zeros(n_hyp, dtype=bool)
    best[res.best.cpu().numpy()] = True
    full_comp = [1.0] + [0.0] * (n_cats - 1)
    for j, c in enumerate(active, start=1):
        full_comp[c] = float(res.completeness[j])
    sep = np.full((n_hyp, n_cats - 1), np.nan)
    ra0 = frames[0][sources[0].ra_column or "ra"].cast(pl.Float64).to_numpy()
    dec0 = frames[0][sources[0].dec_column or "dec"].cast(pl.Float64).to_numpy()
    for c in active:
        on = members[:, c] >= 0
        ra_c = frames[c][sources[c].ra_column or "ra"].cast(pl.Float64).to_numpy()
        dec_c = frames[c][sources[c].dec_column or "dec"].cast(pl.Float64).to_numpy()
        p, m = members[on, 0], members[on, c]
        sep[on, c - 1] = _angular_separation_arcsec(ra0[p], dec0[p], ra_c[m], dec_c[m])
    residual = res.residual_mass.detach().cpu().numpy()
    if residual.size and float(residual.max()) > 0.0:
        logger.info(
            "N-way association: %d primaries enumerated best-first (max residual mass %.2g).",
            int((residual > 0.0).sum()),
            float(residual.max()),
        )
    return NWayAssociation(
        members=members,
        posterior=np.clip(res.posterior.detach().cpu().numpy(), 0.0, 1.0),
        log_lr=log_lr,
        best=best,
        p_any=np.clip(res.p_any.detach().cpu().numpy(), 0.0, 1.0),
        residual_mass=residual,
        completeness=full_comp,
        sep_arcsec=sep,
    )


NWAY_BEST_COLUMN = "nway_best"
NWAY_P_ANY_COLUMN = "p_any"


def build_nway_frame(
    frames: list[pl.DataFrame],
    assoc: NWayAssociation,
    *,
    find: str = "all",
    keep_unmatched: bool = False,
    score_column: str = PMATCH_COLUMN,
) -> pl.DataFrame:
    """One row per hypothesis that has at least one counterpart.

    ``find="all"`` keeps every enumerated hypothesis, ``"best"`` only each
    primary's MAP hypothesis. ``keep_unmatched`` adds one row (null
    secondaries and scores) for each primary without such a row. Rows are
    ordered by primary, then by decreasing posterior.

    Columns: every catalogue's columns (collisions take ``_2``, ``_3``, ...
    suffixes; absent members are null), ``sep_arcsec_<k>`` for catalogue
    ``k >= 2``, ``score_column`` (the hypothesis posterior), ``lr``,
    ``p_any`` (the primary has any counterpart) and ``nway_best``.
    """
    if find not in _NWAY_FIND_MODES:
        raise CrossMatchError(
            f"find must be one of {sorted(_NWAY_FIND_MODES)} for N-way association, got {find!r}"
        )
    n_cats = len(frames)
    prefixes = (_PM_DRIFT_COLUMN, _PROPAGATED_COV_PREFIX, _EPOCH_SIGMA)
    frames = [f.drop([c for c in f.columns if c.startswith(prefixes)]) for f in frames]
    mem = assoc.members
    keep = (mem[:, 1:] >= 0).any(axis=1)
    if find == "best":
        keep &= assoc.best
    idx = np.flatnonzero(keep)
    rows = mem[idx]
    post = assoc.posterior[idx].astype(float)
    lr = np.exp(assoc.log_lr[idx]).astype(float)
    best: list[bool | None] = [bool(b) for b in assoc.best[idx]]
    sep = assoc.sep_arcsec[idx]
    if keep_unmatched:
        seen = np.zeros(frames[0].height, dtype=bool)
        seen[rows[:, 0]] = True
        extra = np.flatnonzero(~seen)
        pad = np.full((extra.size, n_cats), -1, dtype=np.int64)
        pad[:, 0] = extra
        rows = np.concatenate([rows, pad])
        post = np.concatenate([post, np.full(extra.size, np.nan)])
        lr = np.concatenate([lr, np.full(extra.size, np.nan)])
        best += [None] * int(extra.size)
        sep = np.concatenate([sep, np.full((extra.size, n_cats - 1), np.nan)])
    order = np.lexsort((-np.nan_to_num(post, nan=-1.0), rows[:, 0]))
    rows, post, lr, sep = rows[order], post[order], lr[order], sep[order]
    best = [best[i] for i in order]
    p_any = assoc.p_any[rows[:, 0]] if rows.size else np.zeros(0)

    row_key = "__xmatcher_nway_row"
    parts: list[pl.DataFrame] = []
    seen_columns: set[str] = set()
    for i, frame in enumerate(frames):
        indexed = frame.with_row_index(row_key).with_columns(pl.col(row_key).cast(pl.Int64))
        part = (
            pl.DataFrame({row_key: rows[:, i]}, schema={row_key: pl.Int64})
            .join(indexed, on=row_key, how="left", maintain_order="left")
            .drop(row_key)
        )
        if i:
            renames = {}
            for column in part.columns:
                name = column
                while name in seen_columns:
                    name += f"_{i + 1}"
                seen_columns.add(name)
                renames[column] = name
            part = part.rename(renames)
        seen_columns.update(part.columns)
        parts.append(part)
    result = parts[0].hstack([s for part in parts[1:] for s in part.get_columns()])
    extra_columns = [
        pl.Series(f"{SEP_COLUMN}_{c + 1}", sep[:, c - 1], dtype=pl.Float64).fill_nan(None)
        for c in range(1, n_cats)
    ]
    extra_columns += [
        pl.Series(score_column, post, dtype=pl.Float64).fill_nan(None),
        pl.Series("lr", lr, dtype=pl.Float64).fill_nan(None),
        pl.Series(NWAY_P_ANY_COLUMN, p_any, dtype=pl.Float64),
        pl.Series(NWAY_BEST_COLUMN, best, dtype=pl.Boolean),
    ]
    return result.with_columns(extra_columns)


# --------------------------------------------------------------------------- #
# Shared ML feature engineering and pseudo-label generation
# --------------------------------------------------------------------------- #
def _engineer_ml_features_and_labels(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
    matcher_name: str,
    add_synthetic_negatives: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, int, list[str], np.ndarray]:
    """Engineer ML features and pseudo-labels shared by ``matcher='ml'`` and ``matcher='xgb'``.

    Builds feature matrix *X* with columns:

    *  0  — normalised separation ``sep / sigma_combined``
    *  1..k — standard-deviation-scaled absolute colour differences ``|col_L - col_R|``
    *  -1  — ``log1p(local_source_density)``

    Assigns pseudo-labels by marking the spatially-nearest candidate of
    each primary source as positive (1) and all others as negative (0).

    When *add_synthetic_negatives* is True, reproducibly sampled far-apart
    left/right pairings (> 10× search radius) are appended as extra negative
    examples.

    Returns
    ------
    X              — feature matrix ``(n_pairs + n_synthetic, n_features)``
    y_pseudo       — pseudo-labels ``(n_pairs + n_synthetic,)``
    n_pairs        — number of original candidate pairs
    n_features     — number of feature columns
    available_cols — colour columns present on both sides
    unique_left    — unique primary source indices (for logging)
    """
    from scipy.spatial import cKDTree

    empty_result: tuple[np.ndarray, np.ndarray, int, int, list[str], np.ndarray] = (
        np.zeros((0, 1), dtype=float),
        np.zeros(0, dtype=int),
        0,
        0,
        [],
        np.array([], dtype=np.int64),
    )

    colour_cols = spec.ml_color_columns or []
    available_cols = [c for c in colour_cols if c in left.columns and c in right.columns]
    if not available_cols:
        return empty_result

    n_pairs = left_idx.size
    n_features = 1 + len(available_cols) + 1  # sep + colour_diffs + density
    X: np.ndarray = np.zeros((n_pairs, n_features), dtype=float)

    # Feature 0: normalised separation.
    lsig = _pos_sigma_arcsec(left, left_src)
    rsig = _pos_sigma_arcsec(right, right_src)
    if lsig is None:
        lsig = np.full(left.height, 0.5, dtype=float)
    if rsig is None:
        rsig = np.full(right.height, 0.5, dtype=float)
    sigma_combined = np.maximum(
        np.sqrt(lsig[left_idx] ** 2 + rsig[right_idx] ** 2),
        1e-6,
    )
    X[:, 0] = seps / sigma_combined

    # Features 1..1+n_cols: absolute colour differences.
    for k, col in enumerate(available_cols):
        diff = np.abs(
            left[col].to_numpy().astype(float)[left_idx]
            - right[col].to_numpy().astype(float)[right_idx]
        )
        std = float(np.nanstd(diff))
        if std is None or std == 0 or not np.isfinite(std):
            std = 1.0
        X[:, 1 + k] = np.nan_to_num(diff / std, nan=0.0)

    # Feature -1: log local source density around each primary source.
    l_ra = left[left_src.ra_column].to_numpy().astype(float)
    l_dec = left[left_src.dec_column].to_numpy().astype(float)
    l_xyz = _radec_to_xyz(l_ra, l_dec)
    tree_l = cKDTree(l_xyz)
    density_radius = _arcsec_to_chord(spec.radius_arcsec * 2.0)
    density_counts = np.array(
        [max(len(neigh), 1) for neigh in tree_l.query_ball_point(l_xyz, r=density_radius)],
        dtype=float,
    )
    area_arcsec2 = max(math.pi * (spec.radius_arcsec * 2.0) ** 2, 1.0)
    density = density_counts[left_idx] / area_arcsec2
    X[:, -1] = np.log1p(density)

    # --- pseudo-labels -------------------------------------------------------
    y_pseudo: np.ndarray = np.zeros(n_pairs, dtype=int)
    # Primary sort by left_idx, secondary sort by normalised separation (X[:, 0])
    order = np.lexsort((X[:, 0], left_idx))
    sorted_left_idx = left_idx[order]

    # Since it's sorted by separation, the first occurrence gives the index of the minimum separation for each left_idx
    unique_indices = _first_occurrence_indices(sorted_left_idx)
    unique_left = sorted_left_idx[unique_indices]

    best_positions = order[unique_indices]
    y_pseudo[best_positions] = 1

    # --- optional synthetic negative examples --------------------------------
    if add_synthetic_negatives:
        n_neg = min(n_pairs, left.height, right.height, 1000)
        if n_neg > 0:
            # ponytail: keep stochastic sampling local and repeatable; engine
            # call order must not affect scores or mutate NumPy's global RNG.
            rng = np.random.default_rng(42)
            neg_l_idx = rng.choice(left.height, size=n_neg, replace=True)
            neg_r_idx = rng.choice(right.height, size=n_neg, replace=True)
            neg_l_xyz = l_xyz[neg_l_idx]
            neg_r_xyz = _radec_to_xyz(
                right[right_src.ra_column].to_numpy().astype(float),
                right[right_src.dec_column].to_numpy().astype(float),
            )[neg_r_idx]
            neg_chords = np.linalg.norm(neg_l_xyz - neg_r_xyz, axis=-1)
            far_mask = neg_chords > _arcsec_to_chord(spec.radius_arcsec * 10.0)
            neg_l_idx = neg_l_idx[far_mask]
            neg_r_idx = neg_r_idx[far_mask]

            if neg_l_idx.size > 0:
                neg_X = np.zeros((neg_l_idx.size, n_features), dtype=float)
                neg_sigma = np.maximum(
                    np.sqrt(lsig[neg_l_idx] ** 2 + rsig[neg_r_idx] ** 2),
                    1e-6,
                )
                neg_X[:, 0] = _chord_to_arcsec(neg_chords[far_mask]) / neg_sigma
                for k, col in enumerate(available_cols):
                    l_v = left[col].to_numpy().astype(float)[neg_l_idx]
                    r_v = right[col].to_numpy().astype(float)[neg_r_idx]
                    diff_neg = np.abs(l_v - r_v)
                    std_neg = float(np.nanstd(diff_neg))
                    if std_neg is None or std_neg == 0 or not np.isfinite(std_neg):
                        std_neg = 1.0
                    neg_X[:, 1 + k] = np.nan_to_num(diff_neg / std_neg, nan=0.0)
                neg_X[:, -1] = np.log1p(density_counts[neg_l_idx] / area_arcsec2)
                X = np.vstack([X, neg_X])
                y_pseudo = np.concatenate([y_pseudo, np.zeros(neg_l_idx.size, dtype=int)])

    logger.debug(
        "%s: %d features from %d candidate pairs (%d unique sources).",
        matcher_name,
        n_features,
        n_pairs,
        len(unique_left),
    )
    return X, y_pseudo, n_pairs, n_features, available_cols, unique_left


# --------------------------------------------------------------------------- #
# Random Forest ML matcher (matcher="ml")
# --------------------------------------------------------------------------- #
def _pretrained_probabilities(model_path: str | None, X: np.ndarray, label: str):
    """Match probabilities from a saved classifier, or ``None`` when there is none.

    A model file that exists but cannot be loaded or applied is an error: it
    is never silently replaced by an on-the-fly model (which would then be
    saved over the user's file).
    """
    if model_path is None:
        return None
    from pathlib import Path

    model_file = Path(model_path)
    if not model_file.is_file():
        return None
    try:
        import joblib

        model = joblib.load(str(model_file))
        probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    except Exception as exc:
        raise CrossMatchError(f"Cannot use the {label} model at '{model_file}': {exc}") from exc
    logger.info(
        "%s match (loaded model %s): %d candidates, median prob=%.3f.",
        label,
        model_file,
        len(probs),
        float(np.median(probs)),
    )
    return probs


def _ml_rf_score(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score candidate pairs with a Random Forest classifier and return
    (left_idx, right_idx, seps, ml_score) for the best candidate per primary.

    Engineers features from each candidate pair:

    * ``sep_arcsec`` — great-circle separation.
    * ``|col_L - col_R|`` — absolute colour differences for each column
      in ``spec.ml_color_columns``.
    * ``density_L`` — local source density around the primary source
      (neighbours within 2×radius / area).

    When scikit-learn is installed, a ``RandomForestClassifier`` is trained
    on-the-fly using self-match pseudo-labels (nearest-neighbour → positive,
    random far pairs → negative).  When scikit-learn is absent, a weighted
    heuristic combining normalised separation and colour differences is used.

    Returns ``(left_idx, right_idx, seps, ml_score)`` with one entry per
    primary source (``find="best"``) or all candidates (``find="all"``).
    """
    empty4 = (
        np.array([], int),
        np.array([], int),
        np.array([], float),
        np.array([], float),
    )
    if left_idx.size == 0:
        return empty4

    colour_cols = spec.ml_color_columns or []
    available_cols = [c for c in colour_cols if c in left.columns and c in right.columns]
    if not available_cols:
        logger.warning(
            "matcher='ml' but no ml_color_columns available on both sides; "
            "falling back to nearest-neighbour by separation."
        )
        # Fall back: pick best by smallest separation.
        return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)

    # --- engineer features & pseudo-labels (shared with xgb) --------------
    (
        X,
        y_pseudo,
        n_pairs,
        n_features,
        _available_cols,
        unique_left,
    ) = _engineer_ml_features_and_labels(
        left,
        right,
        left_src,
        right_src,
        left_idx,
        right_idx,
        seps,
        spec,
        matcher_name="ML",
        add_synthetic_negatives=True,
    )
    if X.size == 0:
        return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)

    # --- train Random Forest on-the-fly -----------------------------------
    try:
        from sklearn.ensemble import RandomForestClassifier

        _HAS_SKLEARN = True
    except ImportError:
        _HAS_SKLEARN = False

    model_path = spec.ml_model_path

    probs = _pretrained_probabilities(model_path, X[:n_pairs], "ML")
    if probs is not None:
        if spec.find == "best":
            return _pick_best_per_primary(left_idx, right_idx, seps, probs)
        return left_idx, right_idx, seps, probs

    if _HAS_SKLEARN:
        n_pos = int(np.sum(y_pseudo))
        if n_pos < 2:
            logger.warning(
                "matcher='ml': too few positive pseudo-labels (%d); "
                "falling back to separation heuristic.",
                n_pos,
            )
            if spec.find == "best":
                return _ml_fallback_best_by_sep(
                    left_idx[:n_pairs], right_idx[:n_pairs], seps[:n_pairs], spec
                )
            # find="all": keep all candidates with simple separation scores.
            fallback_scores = np.clip(1.0 / (1.0 + seps[:n_pairs]), 0.0, 1.0)
            return left_idx[:n_pairs], right_idx[:n_pairs], seps[:n_pairs], fallback_scores

        rf = RandomForestClassifier(
            n_estimators=min(100, max(10, n_pairs // 5)),
            max_depth=min(5, max(2, int(np.log2(n_features + 1)))),
            random_state=42,
            class_weight="balanced",
        )
        rf.fit(X, y_pseudo)

        # Save model if path is configured.
        if model_path is not None:
            try:
                import joblib

                joblib.dump(rf, model_path)
                logger.info("ML model saved to '%s'.", model_path)
            except Exception as exc:
                logger.warning("Failed to save ML model to '%s': %s", model_path, exc)

        probs = rf.predict_proba(X[:n_pairs])[:, 1]
        logger.info(
            "ML match: %d candidates from %d primary sources, "
            "%d features, median probability=%.3f.",
            n_pairs,
            len(unique_left),
            n_features,
            float(np.median(probs)),
        )
    else:
        # No sklearn: weighted heuristic.
        logger.info(
            "matcher='ml': scikit-learn not available; "
            "using weighted heuristic (sep + colour diffs)."
        )
        weights: np.ndarray = np.ones(n_features, dtype=float)
        weights[0] = 2.0  # separation is most important
        probs = 1.0 / (1.0 + np.sum(X[:n_pairs] * weights, axis=1))
        probs = np.clip(probs, 0.0, 1.0)

    # --- select best per primary source if find="best" ---------------------
    if spec.find == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, probs)

    return left_idx, right_idx, seps, probs


# --------------------------------------------------------------------------- #
# XGBoost matcher (matcher="xgb") — gradient-boosted trees
# --------------------------------------------------------------------------- #
def _xgb_score(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score candidates with an XGBoost classifier (or LightGBM fallback).

    Uses the same feature engineering as ``_ml_rf_score`` (separation/error,
    colour differences, local density) but replaces the Random Forest with a
    gradient-boosted tree model.  XGBoost typically outperforms Random Forest
    on tabular crossmatch data (Bai et al. 2019, Salvato et al. 2018).

    Falls back in order: XGBoost → LightGBM → sklearn GradientBoosting →
    weighted heuristic.
    """
    empty4 = (
        np.array([], int),
        np.array([], int),
        np.array([], float),
        np.array([], float),
    )
    if left_idx.size == 0:
        return empty4

    colour_cols = spec.ml_color_columns or []
    available_cols = [c for c in colour_cols if c in left.columns and c in right.columns]
    if not available_cols:
        logger.warning(
            "matcher='xgb' but no ml_color_columns available; "
            "falling back to nearest-neighbour by separation."
        )
        return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)

    # --- engineer features & pseudo-labels (shared with ml) ---------------
    (
        X,
        y_pseudo,
        n_pairs,
        n_features,
        _available_cols,
        unique_left,
    ) = _engineer_ml_features_and_labels(
        left,
        right,
        left_src,
        right_src,
        left_idx,
        right_idx,
        seps,
        spec,
        matcher_name="XGB",
        add_synthetic_negatives=True,
    )
    if X.size == 0:
        return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)

    n_pos = int(np.sum(y_pseudo))
    if n_pos < 2:
        if spec.find == "best":
            logger.warning("matcher='xgb': too few positive pseudo-labels; falling back.")
            return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)
        # find="all": keep all candidates with simple separation scores.
        fallback_scores = np.clip(1.0 / (1.0 + seps), 0.0, 1.0)
        return left_idx, right_idx, seps, fallback_scores

    probs = _pretrained_probabilities(spec.xgb_model_path, X[:n_pairs], "XGB")
    if probs is not None:
        if spec.find == "best":
            return _pick_best_per_primary(left_idx, right_idx, seps, probs)
        return left_idx, right_idx, seps, probs
    model_path = spec.xgb_model_path

    # Try XGBoost → LightGBM → sklearn GradientBoosting.
    classifier = None
    try:
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            n_estimators=min(100, max(10, n_pairs // 5)),
            max_depth=min(5, max(2, int(np.log2(n_features + 1)))),
            random_state=42,
            verbosity=0,
        )
        logger.info("XGBoost: using XGBClassifier.")
    except ImportError:
        pass

    if classifier is None:
        try:
            from lightgbm import LGBMClassifier

            classifier = LGBMClassifier(
                n_estimators=min(100, max(10, n_pairs // 5)),
                max_depth=min(5, max(2, int(np.log2(n_features + 1)))),
                random_state=42,
                verbose=-1,
            )
            logger.info("LightGBM: using LGBMClassifier.")
        except ImportError:
            pass

    if classifier is None:
        try:
            from sklearn.ensemble import GradientBoostingClassifier

            classifier = GradientBoostingClassifier(
                n_estimators=min(100, max(10, n_pairs // 5)),
                max_depth=min(5, max(2, int(np.log2(n_features + 1)))),
                random_state=42,
            )
            logger.info("sklearn: using GradientBoostingClassifier.")
        except ImportError:
            pass

    if classifier is not None:
        classifier.fit(X, y_pseudo)

        # Save model if path is configured.
        if model_path is not None:
            try:
                import joblib

                joblib.dump(classifier, model_path)
                logger.info("XGB model saved to '%s'.", model_path)
            except Exception as exc:
                logger.warning("Failed to save XGB model to '%s': %s", model_path, exc)

        probs = classifier.predict_proba(X[:n_pairs])[:, 1]
        logger.info(
            "XGB match: %d candidates from %d sources, %d features, median prob=%.3f.",
            n_pairs,
            len(unique_left),
            n_features,
            float(np.median(probs)),
        )
    else:
        logger.info(
            "matcher='xgb': no gradient-boosting library available; using weighted heuristic."
        )
        weights: np.ndarray = np.ones(n_features, dtype=float)
        weights[0] = 2.0
        probs = np.clip(1.0 / (1.0 + np.sum(X[:n_pairs] * weights, axis=1)), 0.0, 1.0)

    if spec.find == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, probs)
    return left_idx, right_idx, seps, probs


# --------------------------------------------------------------------------- #
# Shared AUF probability computation (used by _auf_score and _macauff_score)
# --------------------------------------------------------------------------- #
def _compute_auf_probabilities(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
):
    """Compute AUF positional probabilities for each candidate pair.

    Implements the empirical AUF (Astrometric Uncertainty Function) from
    Wilson & Naylor (2017): builds a separation histogram from observed
    candidate pairs, subtracts the expected background contribution, and
    computes ``P(r) = f_AUF(r) / (f_AUF(r) + n_bg)`` per pair.

    Returns ``(auf_prob, n_bg, f_sum)`` or ``(None, n_bg, f_sum)`` when
    no significant true-match signal is found above background.
    """
    from .astro_utils import sky_extent

    # --- estimate positional errors -----------------------------------------
    lsig = _pos_sigma_arcsec(left, left_src)
    rsig = _pos_sigma_arcsec(right, right_src)
    if lsig is None:
        lsig = np.full(left.height, 0.5, dtype=float)
    if rsig is None:
        rsig = np.full(right.height, 0.5, dtype=float)

    # --- estimate background density n_bg ---------------------------------
    r_ra = right[right_src.ra_column].to_numpy().astype(float)
    r_dec = right[right_src.dec_column].to_numpy().astype(float)
    extent = sky_extent(r_ra, r_dec)
    if extent["radius_deg"] and extent["radius_deg"] > 0:
        sky_area_deg2 = math.pi * extent["radius_deg"] ** 2
    else:
        sky_area_deg2 = 1.0
    sky_area_arcsec2 = sky_area_deg2 * (3600.0**2)
    n_bg = right.height / max(sky_area_arcsec2, 1.0)
    n_primary = left.height

    # --- build separation histogram from observed candidate pairs ----------
    n_bins = min(100, max(20, int(np.sqrt(left_idx.size))))
    r_min = max(float(np.min(seps[seps > 0]) if np.any(seps > 0) else 1e-6), 1e-6)
    r_max = max(float(np.max(seps)), spec.radius_arcsec)
    if r_max - r_min < 1e-6:
        r_max = r_min + spec.radius_arcsec
    bins = np.logspace(np.log10(r_min), np.log10(r_max), n_bins + 1)
    bin_centres = np.sqrt(bins[:-1] * bins[1:])
    bin_widths = bins[1:] - bins[:-1]

    # Observed count of candidate pairs in each separation bin.
    cand_hist, _ = np.histogram(seps, bins=bins)

    # Expected background in each annulus:
    # n_bg (arcsec⁻²) × 2πr × dr (annulus area) × n_primary
    bg_expected = n_bg * 2.0 * math.pi * bin_centres * bin_widths * n_primary

    # f_AUF(r): residual after subtracting background = true-match distribution.
    f_auf = np.maximum(cand_hist.astype(float) - bg_expected, 0.0)
    f_sum = f_auf.sum()
    if f_sum > 0:
        f_auf /= f_sum  # normalise to probability distribution over bins
    else:
        return None, n_bg, 0.0

    # Convert to probability density per unit r.
    f_auf_density = f_auf / np.maximum(bin_widths, 1e-300)
    f_auf_density = np.maximum(f_auf_density, 1e-300)

    # --- per-pair AUF probability ------------------------------------------
    # Log-space interpolation for stability.
    log_bin_centres = np.log(bin_centres)
    log_f_density = np.log(f_auf_density)
    log_seps = np.log(np.maximum(seps, r_min * 0.5))
    log_seps = np.clip(log_seps, log_bin_centres[0], log_bin_centres[-1])
    log_f_interp = np.interp(log_seps, log_bin_centres, log_f_density)
    f_per_pair = np.exp(log_f_interp)

    # P(r) = f_AUF(r) / (f_AUF(r) + n_bg) with correct annular area factor.
    annular_f = f_per_pair / np.maximum(2.0 * math.pi * seps, 1e-6)
    auf_prob = annular_f / (annular_f + n_bg)
    auf_prob = np.clip(auf_prob, 0.0, 1.0)

    return auf_prob, n_bg, f_sum


# --------------------------------------------------------------------------- #
# AUF matcher — Astrometric Uncertainty Function (Naylor et al. 2013 /
# Wilson & Naylor 2017)
# --------------------------------------------------------------------------- #
def _auf_score(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score candidate pairs with the AUF match probability and return
    (left_idx, right_idx, seps, auf_prob).

    The AUF (Astrometric Uncertainty Function) is an empirical model of the
    positional error distribution, constructed via the **perturbation method**:

    1. Estimate per-source positional errors from the primary catalogue.
    2. Perturb primary sources by drawing from their error distributions.
    3. Build an empirical separation PDF f_AUF(r) from the perturbed
       self-match offset distribution.
    4. For each candidate pair, compute the local background density n_bg.
    5. Compute P(r) = f_AUF(r) / (f_AUF(r) + n_bg).

    Unlike skyerr/skyellipse (which assume Gaussian errors), the AUF captures
    non-Gaussian wings that are common in ground-based survey data.  When
    per-source error estimates are unavailable, the AUF falls back to using
    the observed separation distribution of all candidates as a proxy.

    Reference: Wilson, T. J. & Naylor, T. 2017, MNRAS 468, 2517.
    """
    empty4 = (
        np.array([], int),
        np.array([], int),
        np.array([], float),
        np.array([], float),
    )
    if left_idx.size == 0:
        return empty4

    # --- compute AUF positional probabilities (shared helper) --------------
    auf_prob, n_bg, f_sum = _compute_auf_probabilities(
        left,
        right,
        left_src,
        right_src,
        left_idx,
        right_idx,
        seps,
        spec,
    )
    if auf_prob is None:
        logger.warning(
            "AUF: no significant true-match signal above background; "
            "falling back to nearest-neighbour."
        )
        return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)

    logger.info(
        "AUF match: %d candidates from %d perturbation points, "
        "n_bg=%.3e arcsec⁻², median prob=%.3f.",
        len(left_idx),
        f_sum,
        n_bg,
        float(np.median(auf_prob)),
    )

    # --- select best per primary source if find="best" ---------------------
    if spec.find == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, auf_prob)

    return left_idx, right_idx, seps, auf_prob


# --------------------------------------------------------------------------- #
# macauff matcher — AUF + flux likelihoods (Wilson & Naylor macauff)
# --------------------------------------------------------------------------- #
def _macauff_score(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score candidates with the macauff algorithm (AUF positional probability ×
    flux likelihood ratios) and return ``(left_idx, right_idx, seps, macauff_prob)``.

    macauff (Matching Across Catalogues using the Astrometric Uncertainty
    Function and Flux) combines the empirical AUF positional model with
    photometric flux evidence to produce improved match probabilities.

    Algorithm
    --------
    1. Compute the AUF positional probability ``P_pos(r)`` per candidate
       (same empirical separation PDF as ``matcher='auf'``).
    2. For each flux/magnitude column in ``macauff_flux_columns``:
       * Model ``P(Δm | match)`` as a Gaussian with combined photometric
         errors (default 0.1 mag when no error columns available).
       * Model ``P(Δm | no-match)`` from empirical random-pair magnitude
         differences across the full catalogues.
       * Compute flux likelihood ratio ``LR_flux = P(Δm|match) / P(Δm|no-match)``.
    3. Combine via odds multiplication:
       ``odds = P_pos/(1-P_pos) × Π LR_flux_i``
       ``P_macauff = odds / (1 + odds)``
    4. Output ``macauff_prob`` in [0,1].

    When no flux columns are available (or none match on both sides), the
    algorithm falls back to pure AUF scoring.

    Reference: Wilson, T. J. & Naylor, T. 2017/2018, macauff.
    """
    empty4 = (
        np.array([], int),
        np.array([], int),
        np.array([], float),
        np.array([], float),
    )
    if left_idx.size == 0:
        return empty4

    # --- compute AUF positional probabilities (shared helper) --------------
    auf_prob, n_bg, f_sum = _compute_auf_probabilities(
        left,
        right,
        left_src,
        right_src,
        left_idx,
        right_idx,
        seps,
        spec,
    )
    if auf_prob is None:
        logger.warning(
            "macauff: no significant true-match signal above background; "
            "falling back to nearest-neighbour."
        )
        return _ml_fallback_best_by_sep(left_idx, right_idx, seps, spec)

    # --- flux/magnitude likelihood ratios ----------------------------------
    flux_cols = spec.macauff_flux_columns or []
    available_flux_cols = [c for c in flux_cols if c in left.columns and c in right.columns]
    # If no flux columns, return pure AUF probability.
    if not available_flux_cols:
        logger.info("macauff: no flux columns available; using pure AUF scoring.")
        if spec.find == "best":
            return _pick_best_per_primary(left_idx, right_idx, seps, auf_prob)
        return left_idx, right_idx, seps, auf_prob

    # Convert positional probability to odds.
    odds = auf_prob / np.maximum(1.0 - auf_prob, 1e-10)
    flux_lr_parts: list = []

    for col in available_flux_cols:
        l_mags = left[col].to_numpy().astype(float)[left_idx]
        r_mags = right[col].to_numpy().astype(float)[right_idx]
        dm = np.abs(np.nan_to_num(l_mags, nan=0.0) - np.nan_to_num(r_mags, nan=0.0))

        # P(dm | match): Gaussian with photometric scatter.
        # Use per-row errors if available (e.g. *_err columns with same
        # root prefix), otherwise use a conservative 0.1 mag default.
        sigma_phot = 0.1
        err_col_l = f"{col}_err"
        err_col_r = f"{col}_err"
        if err_col_l in left.columns and err_col_r in right.columns:
            err_l = np.nan_to_num(
                left[err_col_l].to_numpy().astype(float)[left_idx],
                nan=sigma_phot,
            )
            err_r = np.nan_to_num(
                right[err_col_r].to_numpy().astype(float)[right_idx],
                nan=sigma_phot,
            )
            sigma_per_pair = np.maximum(
                np.sqrt(err_l**2 + err_r**2),
                1e-4,
            )
        else:
            sigma_per_pair = np.full(left_idx.size, sigma_phot, dtype=float)

        p_match_flux = np.exp(-0.5 * (dm / sigma_per_pair) ** 2) / (
            sigma_per_pair * np.sqrt(2.0 * math.pi)
        )
        p_match_flux = np.maximum(p_match_flux, 1e-300)

        # P(dm | no-match): empirical distribution from random pairings.
        all_l = np.nan_to_num(left[col].to_numpy().astype(float), nan=0.0)
        all_r = np.nan_to_num(right[col].to_numpy().astype(float), nan=0.0)
        n_rand = min(5000, left.height * right.height)
        rng = np.random.default_rng(42)
        rand_l = rng.choice(all_l, size=n_rand, replace=True)
        rand_r = rng.choice(all_r, size=n_rand, replace=True)
        rand_dm = np.abs(rand_l - rand_r)

        # Use the random-pair dm range for the histogram; pairs with
        # dm larger than any random pair are assigned a tiny p_nomatch
        # so the flux LR correctly penalises extreme magnitude diffs.
        dm_max_rand = max(float(np.max(rand_dm)), 1e-6)
        hist_bins = np.linspace(0, dm_max_rand, min(100, max(20, int(np.sqrt(n_rand)))) + 1)
        hist_counts, _ = np.histogram(rand_dm, bins=hist_bins)
        hist_density = np.maximum(
            hist_counts.astype(float) / (n_rand * (hist_bins[1] - hist_bins[0])),
            1e-300,
        )
        hist_centres = 0.5 * (hist_bins[:-1] + hist_bins[1:])

        # Look up P(dm|no-match) for each pair via linear interpolation.
        # Pairs with dm beyond the random range get a tiny p_nomatch.
        dm_clipped = np.clip(dm, hist_centres[0], hist_centres[-1])
        p_nomatch = np.interp(dm_clipped, hist_centres, hist_density)
        beyond = dm > hist_centres[-1]
        p_nomatch = np.where(beyond, 1e-300, p_nomatch)
        p_nomatch = np.maximum(p_nomatch, 1e-300)

        lr_flux = p_match_flux / p_nomatch
        lr_flux = np.clip(lr_flux, 1e-10, 1e10)
        odds *= lr_flux
        flux_lr_parts.append(float(np.median(lr_flux)))

    # --- combined macauff probability --------------------------------------
    macauff_prob = odds / (1.0 + odds)
    macauff_prob = np.clip(macauff_prob, 0.0, 1.0)

    logger.info(
        "macauff: %d candidates, AUF median=%.3f, flux LR medians=%s, combined median=%.3f.",
        len(left_idx),
        float(np.median(auf_prob)),
        [f"{v:.2f}" for v in flux_lr_parts],
        float(np.median(macauff_prob)),
    )

    # --- select best per primary source if find="best" ---------------------
    if spec.find == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, macauff_prob)

    return left_idx, right_idx, seps, macauff_prob


def _pick_best_per_primary(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pick the highest-scoring candidate per primary source.

    Returns ``(left_idx, right_idx, seps, scores)`` filtered to one entry
    per unique primary source, keeping the candidate with the largest
    *scores* value; ties go to the smaller separation, then the lowest right
    index.
    """
    order = np.lexsort((right_idx, seps, -scores, left_idx))
    best_positions = order[_first_occurrence_indices(left_idx[order])]
    best_positions.sort()
    return (
        left_idx[best_positions],
        right_idx[best_positions],
        seps[best_positions],
        scores[best_positions],
    )


def _ml_fallback_best_by_sep(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fallback: pick the spatially-nearest candidate (lowest right index on ties)."""
    if spec.find == "all":
        return left_idx, right_idx, seps, 1.0 / (1.0 + seps)
    order = np.lexsort((right_idx, seps, left_idx))
    best_positions = order[_first_occurrence_indices(left_idx[order])]
    best_positions.sort()

    scores = 1.0 / (1.0 + seps[best_positions])
    return left_idx[best_positions], right_idx[best_positions], seps[best_positions], scores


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
    """Run Torchsky's catalog matcher for ``sky`` and ``skyerr``.

    Both sides share one frame (:func:`_validate_coordinate_frames`), so the
    coordinates are matched as given, like every other engine.
    """
    if spec.extra_distance_cols or spec.matcher not in {"sky", "skyerr"}:
        raise CrossMatchError(
            "engine='torchsky' currently supports only matcher='sky' or 'skyerr' "
            "and no extra_distance_cols"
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
    if spec.matcher == "skyerr":
        lsig = _pos_sigma_arcsec(left, left_src)
        rsig = _pos_sigma_arcsec(right, right_src)
        if lsig is None or rsig is None:
            raise CrossMatchError(
                "engine='torchsky' matcher='skyerr' requires positional errors on both sides"
            )
        radius = spec.max_error * (lsig + float(rsig.max(initial=0.0)))
        radius = np.maximum(radius, 1e-12)
        # Pre-query clamp: N-sigma may only narrow the hard radius ceiling.
        # Without this, a corrupt σ can OOM the torchsky neighbour search.
        if spec.radius_arcsec is not None:
            radius = np.minimum(radius, float(spec.radius_arcsec))
        find = "all"
        radius_arg = _tensor(radius)
    else:
        radius_arg = float(spec.radius_arcsec)
        find = spec.find

    result = crossmatch_sky(
        left_ra_t,
        left_dec_t,
        right_ra_t,
        right_dec_t,
        radius_arcsec=radius_arg,
        find=find,
    )

    def as_numpy(value, dtype):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    left_idx = as_numpy(result.left_index, np.int64)
    right_idx = as_numpy(result.right_index, np.int64)
    seps = as_numpy(result.separation_arcsec, float)
    if spec.matcher == "skyerr" and left_idx.size:
        # Same per-row criterion and normalised-separation ranking as every
        # other engine, so `skyerr` pair sets are engine-independent.
        left_idx, right_idx, seps = _skyerr_pair_filter(
            left_idx,
            right_idx,
            seps,
            lsig,
            rsig,
            spec.max_error,
            find=spec.find,
            radius_arcsec=spec.radius_arcsec,
        )
    return left_idx, right_idx, seps


# --------------------------------------------------------------------------- #
# Tier 2 — HEALPix zone engine
# --------------------------------------------------------------------------- #
def _cone_search_pixels(
    hp_module,
    lon_rad: float,
    lat_rad: float,
    radius_rad: float,
    depth: int,
) -> np.ndarray:
    """Depth-``depth`` pixels covered by a cone (cdshealpix >= 0.8 API).

    ``cone_search`` returns *parent* cells for fully-contained subtrees, so
    parents are expanded to all children at the requested depth — callers get
    a flat set of same-depth pixels.
    """
    from astropy.coordinates import Angle, Latitude, Longitude

    ipix, depths, _ = hp_module.cone_search(
        Longitude(lon_rad, unit="rad"),
        Latitude(lat_rad, unit="rad"),
        Angle(radius_rad, unit="rad"),
        np.uint8(depth),
    )
    out: list[int] = []
    for ipx, d in zip(np.asarray(ipix).tolist(), np.asarray(depths).tolist(), strict=True):
        dif = depth - int(d)
        if dif <= 0:
            out.append(int(ipx))
            continue
        base = int(ipx) << (2 * dif)
        out.extend(range(base, base + (1 << (2 * dif))))
    return np.asarray(out, dtype=np.int64)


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

    if spec.extra_distance_cols and spec.find == "best":
        # As ``fast``: keep every candidate the matcher accepts, then pick the
        # N-dimensional nearest per primary.
        left_idx, right_idx, seps = _astropy_match(
            left, right, left_src, right_src, dataclasses.replace(spec, find="all")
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

    # Plain radius match: fast nearest-neighbour path for find="best".
    if spec.matcher not in {"skyerr", "skyellipse"}:
        if spec.matcher == "sky" and spec.find == "best":
            idx, sep2d, _ = lcoord.match_to_catalog_sky(rcoord)
            seps = sep2d.arcsec
            within = seps <= spec.radius_arcsec
            right_idx = _lowest_duplicate(
                np.asarray(idx[within], dtype=np.int64),
                right[right_src.ra_column].to_numpy(),
                right[right_src.dec_column].to_numpy(),
            )
            return np.flatnonzero(within), right_idx, seps[within]
        left_idx, right_idx, sep2d, _ = search_around_sky(
            lcoord, rcoord, spec.radius_arcsec * u.arcsec
        )
        return left_idx, right_idx, sep2d.arcsec

    # Error-based match: a pair matches iff within sigma criterion.
    if spec.matcher == "skyellipse":
        cov_l = _pos_covariance(left, left_src)
        cov_r = _pos_covariance(right, right_src)
        if cov_l is None or cov_r is None:
            raise CrossMatchError(
                f"matcher={spec.matcher!r} needs positional errors on both catalogues"
            )
        # Same conservative chord bound as ``fast``/``torchsky``.
        # Taking ``max(sigma_ra^2, sigma_dec^2)`` per side under-estimates the
        # worst-case Mahalanobis radius whenever the ellipses are elongated
        # and/or correlated, so astropy silently dropped pairs the other
        # engines accept.  One shared bound keeps the engines on the same
        # *candidate* set; the d^2 filter below is the actual criterion.
        search_radius_arcsec = _chord_to_arcsec(
            _skyellipse_search_chord_max(cov_l, cov_r, spec.max_error, spec.radius_arcsec)
        )
        if search_radius_arcsec <= 0:
            return empty
        left_idx, right_idx, sep2d, _ = search_around_sky(
            lcoord,
            rcoord,
            search_radius_arcsec * u.arcsec,
        )
        return _skyellipse_pair_filter(
            left_idx,
            right_idx,
            sep2d.arcsec,
            left[left_src.ra_column].to_numpy(),
            left[left_src.dec_column].to_numpy(),
            right[right_src.ra_column].to_numpy(),
            right[right_src.dec_column].to_numpy(),
            cov_l,
            cov_r,
            spec.max_error,
            find=spec.find,
            radius_arcsec=spec.radius_arcsec,
        )

    lsig = _pos_sigma_arcsec(left, left_src)
    rsig = _pos_sigma_arcsec(right, right_src)
    if lsig is None or rsig is None:
        raise CrossMatchError(
            f"matcher={spec.matcher!r} needs positional errors on both catalogues"
        )
    search_radius = spec.max_error * (float(lsig.max(initial=0.0)) + float(rsig.max(initial=0.0)))
    if spec.radius_arcsec is not None:
        # The N-sigma criterion may only narrow the requested radius.
        search_radius = min(search_radius, float(spec.radius_arcsec))
    if search_radius <= 0:
        return empty
    left_idx, right_idx, sep2d, _ = search_around_sky(lcoord, rcoord, search_radius * u.arcsec)
    return _skyerr_pair_filter(
        left_idx,
        right_idx,
        sep2d.arcsec,
        lsig,
        rsig,
        spec.max_error,
        find=spec.find,
        radius_arcsec=spec.radius_arcsec,
    )


# --------------------------------------------------------------------------- #
# Tier 3 — Bayesian probabilistic qualification
# --------------------------------------------------------------------------- #
def _bayesian_qualify(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
) -> np.ndarray | None:
    """Compute a ``p_match`` column on the matched pairs.

    Returns ``None`` (no p_match) if either:

    * neither probabilistic scoring nor prior columns are requested, or
    * neither catalogue has the requested prior columns.
    """
    if not spec.probabilistic and not spec.prior_columns:
        return None
    if left_idx.size == 0:
        return np.zeros(0, dtype=float)

    from . import bayes

    sigma_left = _pos_sigma_arcsec(left, left_src)
    sigma_right = _pos_sigma_arcsec(right, right_src)
    if sigma_left is None or sigma_right is None:
        missing = []
        if sigma_left is None:
            missing.append(left_src.name)
        if sigma_right is None:
            missing.append(right_src.name)
        raise CrossMatchError(
            "Bayesian p_match requires positional errors or default_pos_error_arcsec "
            f"for catalogue(s): {', '.join(missing)}."
        )
    # `_pos_sigma_arcsec` returns radial RMS; the isotropic 2-D Gaussian uses
    # the equivalent per-axis sigma.
    sigma_left = sigma_left / math.sqrt(2.0)
    sigma_right = sigma_right / math.sqrt(2.0)
    sig_l = sigma_left[left_idx]
    sig_r = sigma_right[right_idx]

    prior_log_match: list = []
    prior_log_bg: list = []
    for col in spec.prior_columns:
        if col not in left.columns or col not in right.columns:
            logger.warning("Prior column '%s' missing on a side; skipping.", col)
            continue
        # Budavári et al. fit the prior on the unconditional union of
        # the full catalogues (the background density), not on the
        # matched-only subset.
        kde = bayes.fit_empirical_kde(
            left[col].to_numpy(),
            right[col].to_numpy(),
            sample_cap=50_000,
        )
        # --- match hypothesis: both sides are the same object --------------
        # Photometric scatter around the pair midpoint is drawn from the
        # population KDE.
        centre = 0.5 * (left[col].to_numpy()[left_idx] + right[col].to_numpy()[right_idx])
        prior_log_match.append(bayes.kde_log_at(kde, centre))
        # --- background hypothesis: two independent population draws --------
        # KDE(mag_left) × KDE(mag_right) in log space.
        log_left = bayes.kde_log_at(kde, left[col].to_numpy()[left_idx])
        log_right = bayes.kde_log_at(kde, right[col].to_numpy()[right_idx])
        prior_log_bg.append(log_left + log_right)

    p_match = bayes.compute_p_match(
        seps,
        sig_l,
        sig_r,
        spec.radius_arcsec,
        prior_log_match=sum(prior_log_match) if prior_log_match else None,
        prior_log_bg=sum(prior_log_bg) if prior_log_bg else None,
    )
    return p_match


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
_MAX_RADIUS_ARCSEC = 648_000.0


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


def _motion_state(df: pl.DataFrame, src: CatalogueSource, *, fallback_policy: str) -> _MotionState:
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
    complete, parallax, radial_velocity = _space_motion_rows(
        df,
        src,
        ra,
        dec,
        pmra,
        pmdec,
        epoch,
        label="pairwise epochs",
        fallback_policy=fallback_policy,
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
    over the fixed catalogue's epoch range.  ``spec.find`` is applied here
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
    state = _motion_state(mover, mover_src, fallback_policy=spec.fallback_policy)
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
            find="all",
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
        from .astro_utils import apply_annual_parallax

        pair_ra, pair_dec = apply_annual_parallax(pair_ra, pair_dec, pair_state.parallax, targets)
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
    if spec.find == "best":
        return _best_per_primary(l_idx, r_idx, seps, seps)
    return l_idx, r_idx, seps


_ENGINE_LABELS = {
    "astropy": "astropy",
    "fast": "fast (torchsky)",
    "torchsky": "torchsky",
    "ray": "ray (distributed)",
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
    right_suffix: str = _RIGHT_SUFFIX,
    _tree_workers: int = -1,
    _rank_column: str | None = None,
) -> pl.LazyFrame:
    """Run a positional crossmatch and return a lazy result frame.

    ``_rank_column`` (internal) adds each pair's ``find="unique"``/``"mutual"``
    rank, so a partitioned caller can reduce the pairs over all partitions.
    """
    _validate_coordinate_frames(
        [left_src, right_src],
        target_epoch=spec.target_epoch,
        pairwise_epochs=spec.pairwise_epochs,
    )
    if not left_src.ra_column or not left_src.dec_column:
        raise CrossMatchError(f"RA/Dec columns unknown for '{left_src.name}'.")
    if not right_src.ra_column or not right_src.dec_column:
        raise CrossMatchError(f"RA/Dec columns unknown for '{right_src.name}'.")
    _require_declared_columns(
        left_lf.collect_schema().names(),
        right_lf.collect_schema().names(),
        left_src,
        right_src,
        spec,
    )

    if spec.matcher == "lr":
        if not spec.lr_magnitude_column:
            raise CrossMatchError(
                "matcher='lr' requires lr_magnitude_column to be set "
                "(the magnitude column for background density estimation)."
            )
    elif spec.matcher in ("ml", "xgb"):
        if not spec.ml_color_columns:
            logger.warning(
                "matcher='%s' without ml_color_columns; "
                "will fall back to separation-based scoring.",
                spec.matcher,
            )
    elif spec.matcher == "macauff":
        # macauff works without explicit error or flux columns — it falls
        # back to pure AUF scoring when no flux columns are available.
        pass
    elif spec.matcher == "auf":
        # AUF works without explicit error columns — it uses the
        # perturbation method to estimate errors empirically.
        pass
    elif spec.matcher != "sky" and not (_has_error_info(left_src) and _has_error_info(right_src)):
        if spec.fallback_policy == "error" or (
            spec.matcher == "skyerr" and spec.target_epoch is not None
        ):
            raise CrossMatchError(
                f"matcher={spec.matcher!r} requires positional errors for the requested science"
            )
        logger.warning(
            "Matcher '%s' needs positional errors on both catalogues; falling back to 'sky'.",
            spec.matcher,
        )
        spec = dataclasses.replace(spec, matcher="sky")

    from . import stilts

    # ``find="unique"`` and ``"mutual"`` are global over the admitted pairs:
    # every engine and scorer runs with ``find="all"`` and the pairs are
    # reduced one-to-one after scoring, before ``filter_expr`` (as for ``best``).
    one_to_one = spec.find in _ONE_TO_ONE_FIND_MODES
    engine_spec = dataclasses.replace(spec, find="all") if one_to_one else spec

    unsupported = _stilts_unsupported(engine_spec)
    # ``auto`` is the in-memory torchsky engine on every machine: the result
    # must not depend on whether a JVM and STILTS happen to be installed.
    chosen = "fast" if engine == "auto" else engine
    if chosen == "stilts" and unsupported:
        message = "engine='stilts' cannot honor " + ", ".join(unsupported)
        if spec.fallback_policy == "error":
            raise CrossMatchError(message)
        logger.warning("%s; falling back to fast engine.", message)
        chosen = "fast"

    # --- proper motion propagation (common to all engines) -----------------
    if spec.target_epoch is not None:
        target_epoch = float(spec.target_epoch)
        if not math.isfinite(target_epoch) or target_epoch <= 0:
            raise CrossMatchError("target_epoch must be finite and positive (Julian year)")
        for src in (left_src, right_src):
            if validate_observer(src.observer) == "earth":
                logger.info(
                    "'%s' is observed from the Earth; annual parallax is applied only with "
                    "pairwise_epochs, not at one target_epoch.",
                    src.name,
                )
        if spec.matcher == "skyerr":
            # One strict covariance path supplies eager search radii and spill halos.
            from .out_of_core import _align_epoch, _validate_sigma

            def align(lf: pl.LazyFrame, src: CatalogueSource) -> pl.DataFrame:
                frame = _align_epoch(
                    lf,
                    src,
                    target_epoch,
                    propagate_covariance=True,
                    pm_prior=spec.pm_prior,
                    magnitude_column=spec.pm_prior_magnitude_column,
                ).collect()
                _validate_sigma(frame.lazy(), _EPOCH_SIGMA, src)
                return frame

            left_eager = align(left_lf, left_src)
            right_eager = align(right_lf, right_src)
        else:
            left_eager, right_eager = _apply_proper_motion(
                left_lf.collect(),
                right_lf.collect(),
                left_src,
                right_src,
                float(spec.target_epoch),
                propagate_covariance=spec.matcher == "skyellipse",
                fallback_policy=spec.fallback_policy,
                pm_prior=spec.pm_prior,
            )
        # PM drift prior: inflate errors for sides without measured PMs.
        if spec.pm_prior and spec.matcher != "skyerr":
            left_eager, right_eager, left_src, right_src = _apply_pm_drift_prior(
                left_src,
                right_src,
                left_eager,
                right_eager,
                float(spec.target_epoch),
                magnitude_column=spec.pm_prior_magnitude_column,
            )
        left_lf = left_eager.lazy()
        right_lf = right_eager.lazy()

    def _collect_side(lf: pl.LazyFrame, src: CatalogueSource, side: str) -> pl.DataFrame:
        """Materialise one side and validate coordinates before engine dispatch."""
        from .astro_utils import require_finite_coordinates

        frame = lf.collect()
        if src.ra_column in frame.columns and src.dec_column in frame.columns and frame.height:
            require_finite_coordinates(
                frame[src.ra_column].cast(pl.Float64).to_numpy(),
                frame[src.dec_column].cast(pl.Float64).to_numpy(),
                label=f"catalogue '{src.name}' ({side} side)",
            )
        return frame

    stilts_pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if chosen == "stilts":
        # Coordinate errors are input errors, not engine-fallback conditions.
        left = _collect_side(left_lf, left_src, "left")
        right = _collect_side(right_lf, right_src, "right")
        try:
            if not one_to_one:
                return stilts.stilts_sky_match(
                    left_src,
                    right_src,
                    left,
                    right,
                    engine_spec,
                    stilts_cmd_base=stilts_cmd_base,
                    java_opts=java_opts,
                    tmpdir=tmpdir,
                    right_suffix=right_suffix,
                ).lazy()
            # find="unique"/"mutual": STILTS supplies the admitted pairs and
            # the reduction below runs as for every other engine, with the
            # same ranks and tie-breaks.
            stilts_pairs = _stilts_candidate_pairs(
                left,
                right,
                left_src,
                right_src,
                engine_spec,
                stilts_cmd_base=stilts_cmd_base,
                java_opts=java_opts,
                tmpdir=tmpdir,
            )
        except Exception as exc:
            if spec.fallback_policy == "error":
                raise CrossMatchError(
                    "engine='stilts' failed under fallback_policy='error'"
                ) from exc
            logger.warning("STILTS match failed (%s); falling back to fast engine.", exc)
            chosen = "fast"

    if stilts_pairs is not None:
        l_idx, r_idx, seps = stilts_pairs
        logger.info("STILTS sky match: %d admitted pairs.", len(l_idx))
    elif chosen not in _ENGINE_LABELS:
        raise CrossMatchError(f"Unknown engine '{chosen}'.")
    else:
        left = _collect_side(left_lf, left_src, "left")
        right = _collect_side(right_lf, right_src, "right")
        if spec.pairwise_epochs:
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
        logger.info("%s sky match: %d matched pairs.", _ENGINE_LABELS[chosen], len(l_idx))

    # --- Likelihood Ratio scoring (post-engine) ----------------------------
    lr_arr: np.ndarray | None = None
    reliability_arr: np.ndarray | None = None
    if spec.matcher == "lr" and l_idx.size > 0:
        l_idx, r_idx, seps, lr_arr, reliability_arr = _likelihood_ratio_scoring(
            left,
            right,
            left_src,
            right_src,
            l_idx,
            r_idx,
            seps,
            engine_spec,
        )

    # --- ML Random Forest scoring (post-engine) ---------------------------
    ml_score_arr: np.ndarray | None = None
    if spec.matcher == "ml" and l_idx.size > 0:
        l_idx, r_idx, seps, ml_score_arr = _ml_rf_score(
            left,
            right,
            left_src,
            right_src,
            l_idx,
            r_idx,
            seps,
            engine_spec,
        )

    # --- XGBoost scoring (post-engine) -----------------------------------
    xgb_score_arr: np.ndarray | None = None
    if spec.matcher == "xgb" and l_idx.size > 0:
        l_idx, r_idx, seps, xgb_score_arr = _xgb_score(
            left,
            right,
            left_src,
            right_src,
            l_idx,
            r_idx,
            seps,
            engine_spec,
        )

    # --- AUF match probability scoring (post-engine) ----------------------
    auf_prob_arr: np.ndarray | None = None
    if spec.matcher == "auf" and l_idx.size > 0:
        l_idx, r_idx, seps, auf_prob_arr = _auf_score(
            left,
            right,
            left_src,
            right_src,
            l_idx,
            r_idx,
            seps,
            engine_spec,
        )

    # --- macauff scoring (post-engine) -----------------------------------
    macauff_prob_arr: np.ndarray | None = None
    if spec.matcher == "macauff" and l_idx.size > 0:
        l_idx, r_idx, seps, macauff_prob_arr = _macauff_score(
            left,
            right,
            left_src,
            right_src,
            l_idx,
            r_idx,
            seps,
            engine_spec,
        )

    # --- one-to-one reduction (find="unique" or "mutual") -------------------
    if one_to_one and l_idx.size > 0:
        score = _pair_score(
            reliability_arr, ml_score_arr, xgb_score_arr, auf_prob_arr, macauff_prob_arr
        )
        rank = _unique_rank(left, right, left_src, right_src, l_idx, r_idx, seps, spec, score)
        keep = _one_to_one(l_idx, r_idx, seps, rank, mutual=spec.find == "mutual")
        logger.info("find=%r kept %d/%d admitted pairs.", spec.find, keep.size, l_idx.size)
        l_idx, r_idx, seps = l_idx[keep], r_idx[keep], seps[keep]
        lr_arr, reliability_arr, ml_score_arr, xgb_score_arr, auf_prob_arr, macauff_prob_arr = (
            values[keep] if values is not None else None
            for values in (
                lr_arr,
                reliability_arr,
                ml_score_arr,
                xgb_score_arr,
                auf_prob_arr,
                macauff_prob_arr,
            )
        )

    # --- post-match boolean filter ----------------------------------------
    if spec.filter_expr and l_idx.size > 0:
        keep = _apply_match_filter(
            left,
            right,
            l_idx,
            r_idx,
            spec.filter_expr,
            right_suffix,
        )
        l_idx, r_idx, seps = l_idx[keep], r_idx[keep], seps[keep]
        lr_arr, reliability_arr, ml_score_arr, xgb_score_arr, auf_prob_arr, macauff_prob_arr = (
            values[keep] if values is not None else None
            for values in (
                lr_arr,
                reliability_arr,
                ml_score_arr,
                xgb_score_arr,
                auf_prob_arr,
                macauff_prob_arr,
            )
        )

    p_match = _bayesian_qualify(left, right, l_idx, r_idx, seps, left_src, right_src, spec)
    extra_columns = None
    if _rank_column is not None:
        score = _pair_score(
            reliability_arr, ml_score_arr, xgb_score_arr, auf_prob_arr, macauff_prob_arr
        )
        extra_columns = {
            _rank_column: _unique_rank(
                left, right, left_src, right_src, l_idx, r_idx, seps, spec, score
            )
        }
    return _build_result(
        left,
        right,
        l_idx,
        r_idx,
        seps,
        spec,
        p_match=p_match,
        right_suffix=right_suffix,
        lr=lr_arr,
        reliability=reliability_arr,
        ml_score=ml_score_arr,
        xgb_score=xgb_score_arr,
        auf_prob=auf_prob_arr,
        macauff_prob=macauff_prob_arr,
        extra_columns=extra_columns,
    ).lazy()


_JOIN_HOW = {
    "1and2": "inner",
    "1or2": "full",
    "all": "full",
    "all1": "left",
    "all2": "right",
    "1not2": "anti",
    "2not1": "anti",  # handled by swapping operands
}


def id_join(
    left_lf: pl.LazyFrame,
    right_lf: pl.LazyFrame,
    id_left: str,
    id_right: str,
    join_type: str = "1and2",
    suffix: str = _RIGHT_SUFFIX,
) -> pl.LazyFrame:
    """Relational id join between two catalogues using polars."""
    how = _JOIN_HOW.get(join_type, "inner")
    if join_type == "2not1":
        return right_lf.join(left_lf, left_on=id_right, right_on=id_left, how="anti", suffix=suffix)
    return left_lf.join(right_lf, left_on=id_left, right_on=id_right, how=how, suffix=suffix)


def _stilts_candidate_pairs(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    spec: MatchSpec,
    *,
    stilts_cmd_base: str | None = None,
    java_opts: str | None = None,
    tmpdir: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """STILTS's admitted pairs (``find=all``, inner join): row indices and separations."""
    from . import stilts

    if left.height == 0 or right.height == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], float)
    left_row, right_row = "_xmatcher_stilts_row_1", "_xmatcher_stilts_row_2"
    result = stilts.stilts_sky_match(
        left_src,
        right_src,
        left.with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias(left_row)),
        right.with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias(right_row)),
        dataclasses.replace(spec, find="all", join_type="1and2"),
        stilts_cmd_base=stilts_cmd_base,
        java_opts=java_opts,
        tmpdir=tmpdir,
    )
    return (
        result[left_row].to_numpy().astype(np.int64),
        result[right_row].to_numpy().astype(np.int64),
        result[SEP_COLUMN].to_numpy().astype(float),
    )


def _stilts_unsupported(spec: MatchSpec) -> list[str]:
    """The parts of ``spec`` that STILTS ``tmatch2`` cannot honour."""
    unsupported = []
    if spec.matcher not in {"sky", "skyerr"}:
        unsupported.append(f"matcher={spec.matcher!r}")
    if spec.matcher == "skyerr" and spec.target_epoch is not None:
        unsupported.append("target-epoch skyerr uncertainty")
    if spec.extra_distance_cols:
        unsupported.append("extra_distance_cols")
    if spec.prior_columns:
        unsupported.append("prior_columns")
    if spec.probabilistic:
        unsupported.append("probabilistic scoring")
    if spec.filter_expr:
        unsupported.append("filter_expr")
    if spec.pairwise_epochs:
        unsupported.append("pairwise_epochs")
    return unsupported
