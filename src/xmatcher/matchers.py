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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import overload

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
# Natural log of the likelihood ratio (matcher="lr" and N-way association).
LOG_LR_COLUMN = "log_lr"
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
# Matchers that rank candidates by a score column of their own.
_SCORING_MATCHERS = frozenset({"lr", "ml", "xgb", "auf", "macauff"})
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
    # Per-pair ambiguity columns over every admitted candidate:
    # n_within, second_sep_arcsec, shared_right_count, chance_match_prob.
    diagnostics: bool = False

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
        if self.extra_distance_cols and self.matcher in _SCORING_MATCHERS:
            raise OptionError(
                f"extra_distance_cols ranks pairs by an N-d distance and matcher="
                f"{self.matcher!r} by its score; use one or the other"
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
        if not isinstance(self.diagnostics, bool):
            raise OptionError("diagnostics must be a boolean")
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
        matched = matched.hstack(pl.DataFrame({LOG_LR_COLUMN: np.asarray(lr, dtype=float)}))
    if reliability is not None and reliability.size == matched.height:
        matched = matched.hstack(
            pl.DataFrame({"reliability": np.asarray(reliability, dtype=float)})
        )
    if ml_score is not None and ml_score.size == matched.height:
        matched = matched.hstack(
            pl.DataFrame({"ml_score": np.asarray(ml_score, dtype=float)}).fill_nan(None)
        )
    if xgb_score is not None and xgb_score.size == matched.height:
        matched = matched.hstack(
            pl.DataFrame({"xgb_score": np.asarray(xgb_score, dtype=float)}).fill_nan(None)
        )
    if auf_prob is not None and auf_prob.size == matched.height:
        matched = matched.hstack(pl.DataFrame({"auf_prob": np.asarray(auf_prob, dtype=float)}))
    if macauff_prob is not None and macauff_prob.size == matched.height:
        matched = matched.hstack(
            pl.DataFrame({"macauff_prob": np.asarray(macauff_prob, dtype=float)})
        )
    for name, values in (extra_columns or {}).items():
        column = pl.Series(name, np.asarray(values))
        matched = matched.hstack([column.fill_nan(None) if column.dtype.is_float() else column])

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

    def count(self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float) -> np.ndarray:
        """Number of right rows within ``radius_arcsec`` of each left row."""
        counts = self._catalogs.count_within(
            _ts_tensor(l_ra),
            _ts_tensor(l_dec),
            self._r_ra,
            self._r_dec,
            float(radius_arcsec),
            index=self._index,
        )
        return counts.numpy().astype(np.int64)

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


def _propagate_rows(
    df: pl.DataFrame,
    src: CatalogueSource,
    target_epoch: float,
    epochs: np.ndarray,
    *,
    covariance: bool,
    fallback_policy: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Positions of ``df``'s rows at ``target_epoch``, and their 2x2 covariance.

    Every row has finite proper motion and a finite epoch (``epochs``, Julian
    years): :func:`align_to_epoch` picks them.  Complete rows (finite positive
    parallax and radial velocity) move in 6D, the others with their angular
    motion.  With ``covariance`` and a declared five-parameter covariance the
    positional covariance (arcsec², east/north) is transported; it is NaN for
    rows whose covariance is invalid, and ``None`` without the columns.
    """
    from .astro_utils import (
        propagate_proper_motion,
        propagate_proper_motion_with_jacobian,
        propagate_space_motion,
        propagate_space_motion_with_jacobian,
    )

    assert src.ra_column and src.dec_column and src.pm_ra_column and src.pm_dec_column
    ra_arr = df[src.ra_column].cast(pl.Float64).to_numpy()
    dec_arr = df[src.dec_column].cast(pl.Float64).to_numpy()
    pmra = df[src.pm_ra_column].cast(pl.Float64).to_numpy()
    pmde = df[src.pm_dec_column].cast(pl.Float64).to_numpy()
    complete, parallax, radial_velocity = _space_motion_rows(
        df,
        src,
        ra_arr,
        dec_arr,
        pmra,
        pmde,
        epochs,
        label=f"'{src.name}'",
        fallback_policy=fallback_policy,
    )
    new_ra = ra_arr.copy()
    new_dec = dec_arr.copy()
    done = np.zeros(df.height, dtype=bool)
    transported = None
    covariance_data = _astrometric_covariance_mas(df, src) if covariance else None
    if covariance_data is not None:
        matrix, valid_6d, valid_angular = covariance_data
        transported = np.full((df.height, 2, 2), np.nan)
        rows = complete & valid_6d
        if np.any(rows):
            assert parallax is not None and radial_velocity is not None
            new_ra[rows], new_dec[rows], jacobian = propagate_space_motion_with_jacobian(
                ra_arr[rows],
                dec_arr[rows],
                pmra[rows],
                pmde[rows],
                parallax[rows],
                radial_velocity[rows],
                epochs[rows],
                target_epoch,
            )
            position = jacobian[:, :2, :5]
            transported[rows] = position @ matrix[rows] @ np.swapaxes(position, -1, -2)
            done |= rows
        rows = ~complete & valid_angular
        if np.any(rows):
            new_ra[rows], new_dec[rows], position = propagate_proper_motion_with_jacobian(
                ra_arr[rows], dec_arr[rows], pmra[rows], pmde[rows], epochs[rows], target_epoch
            )
            transported[rows] = position @ matrix[rows, :4, :4] @ np.swapaxes(position, -1, -2)
            done |= rows
        # Symmetrise, and mas² to arcsec².
        transported = 0.5 * (transported + np.swapaxes(transported, -1, -2)) / 1_000_000.0
    rows = ~complete & ~done
    if np.any(rows):
        new_ra[rows], new_dec[rows] = propagate_proper_motion(
            ra_arr[rows], dec_arr[rows], pmra[rows], pmde[rows], epochs[rows], target_epoch
        )
    rows = complete & ~done
    if np.any(rows):
        assert parallax is not None and radial_velocity is not None
        try:
            new_ra[rows], new_dec[rows] = propagate_space_motion(
                ra_arr[rows],
                dec_arr[rows],
                pmra[rows],
                pmde[rows],
                parallax[rows],
                radial_velocity[rows],
                epochs[rows],
                target_epoch,
            )
        except ValueError as exc:
            raise CrossMatchError(
                f"6D space-motion propagation failed for {int(rows.sum())} complete rows "
                f"of '{src.name}': {exc}"
            ) from exc
    logger.debug(
        "'%s': %d rows moved to epoch %s (%d in 6D).",
        src.name,
        df.height,
        target_epoch,
        int(complete.sum()),
    )
    return new_ra, new_dec, transported


_PM_DRIFT_COLUMN = "_pm_drift_arcsec"
_PROPAGATED_COLUMNS = (_PROPAGATED_COV_EE, _PROPAGATED_COV_NN, _PROPAGATED_COV_EN)
# Rows aligned by ``align_to_epoch`` carry their epoch here while they are moved.
_ALIGN_EPOCH = "_xmatcher_align_epoch"


def _pm_drift_arcsec(
    df: pl.DataFrame,
    src: CatalogueSource,
    delta_t: np.ndarray,
    magnitude_column: str | None = None,
) -> np.ndarray:
    """Radial RMS drift (arcsec) of rows with no measured motion over ``delta_t`` years.

    The probabilistic model of Wilson (2023, RASTI 2, 1): the proper-motion
    dispersion from Galactic latitude, σ_μ = 3 + 7 exp(-|b| / 20°) mas/yr, and,
    with ``magnitude_column`` (when ``df`` holds it), scaled by the distance
    proxy ``10^{-0.2 (mag - 15)}`` clipped to [0.3, 3.0]: brighter stars are
    statistically closer.  The drift is a scalar radial RMS budget, added once
    in quadrature to ``hypot(ra_err, dec_err)`` (:func:`_pos_sigma_arcsec`) or
    spread over both axes (:func:`_pos_covariance`), not a per-axis model.
    """
    ra = df[src.ra_column].cast(pl.Float64).to_numpy()
    dec = df[src.dec_column].cast(pl.Float64).to_numpy()
    sigma_mu = 3.0 + 7.0 * np.exp(-np.abs(_galactic_latitude(ra, dec)) / 20.0)
    if magnitude_column and magnitude_column in df.columns:
        mag = np.nan_to_num(df[magnitude_column].cast(pl.Float64).to_numpy(), nan=15.0)
        sigma_mu = sigma_mu * np.clip(10.0 ** (-0.2 * (mag - 15.0)), 0.3, 3.0)
    drift = sigma_mu * np.abs(delta_t) / 1000.0
    if drift.size:
        logger.info(
            "pm_prior '%s': %d rows without proper motion, median σ_μ=%.1f mas/yr, "
            "median Δt=%.0f yr, median drift=%.3f arcsec.",
            src.name,
            drift.size,
            float(np.median(sigma_mu)),
            float(np.median(np.abs(delta_t))),
            float(np.median(drift)),
        )
    return drift


def _sigma_expr(src: CatalogueSource, alias: str) -> pl.Expr:
    """Each row's declared radial positional error (arcsec), floored, as an expression.

    The polars form of :func:`_pos_sigma_arcsec` without a motion term: null
    when the catalogue declares no error column and no default error.
    """
    factor = position_error_to_arcsec_factor(src.pos_err_units)
    floor = (
        float(src.default_pos_error_arcsec) * math.sqrt(2.0)
        if src.default_pos_error_arcsec is not None
        else None
    )
    if src.ra_err_column and src.dec_err_column:
        sigma = (
            (pl.col(src.ra_err_column).cast(pl.Float64) * factor) ** 2
            + (pl.col(src.dec_err_column).cast(pl.Float64) * factor) ** 2
        ).sqrt()
        if floor is not None:
            sigma = sigma.fill_nan(floor).fill_null(floor).clip(lower_bound=floor)
        return sigma.alias(alias)
    if floor is not None:
        return pl.lit(floor, dtype=pl.Float64).alias(alias)
    return pl.lit(None, dtype=pl.Float64).alias(alias)


def _validate_sigma(lf: pl.LazyFrame, column: str, src: CatalogueSource) -> None:
    """Raise when a row's positional uncertainty in ``column`` is null, NaN or negative."""
    sigma = pl.col(column)
    invalid = (
        lf.select((sigma.is_null() | ~sigma.is_finite() | (sigma < 0.0)).sum())
        .collect(engine="streaming")
        .item()
    )
    if invalid:
        raise CrossMatchError(
            f"'{src.name}' contains {invalid} invalid positional-uncertainty row(s)."
        )


def _stranded_error(src: CatalogueSource, count: int) -> CrossMatchError:
    return CrossMatchError(
        f"'{src.name}' needs finite proper motion for rows away from target_epoch "
        f"({count} rows have none); set pm_prior to give them the drift prior, "
        "fill their motion with fill_missing_motion(), or supply an explicitly "
        "stationary model."
    )


def _undated_error(src: CatalogueSource, count: int) -> CrossMatchError:
    return CrossMatchError(
        f"'{src.name}' has {count} rows without an epoch and no catalogue epoch to date "
        "them, so they cannot be moved to target_epoch: declare epoch or epoch_column."
    )


@overload
def align_to_epoch(
    frame: pl.DataFrame,
    src: CatalogueSource,
    target_epoch: float,
    *,
    matcher: str = ...,
    pm_prior: bool = ...,
    magnitude_column: str | None = ...,
    fallback_policy: str = ...,
) -> pl.DataFrame: ...


@overload
def align_to_epoch(
    frame: pl.LazyFrame,
    src: CatalogueSource,
    target_epoch: float,
    *,
    matcher: str = ...,
    pm_prior: bool = ...,
    magnitude_column: str | None = ...,
    fallback_policy: str = ...,
) -> pl.LazyFrame: ...


def align_to_epoch(
    frame: pl.DataFrame | pl.LazyFrame,
    src: CatalogueSource,
    target_epoch: float,
    *,
    matcher: str = "sky",
    pm_prior: bool = False,
    magnitude_column: str | None = None,
    fallback_policy: str = "warn",
) -> pl.DataFrame | pl.LazyFrame:
    """Move one catalogue's positions to ``target_epoch``.

    The one epoch alignment of every path: in-memory matches, the
    bounded-memory path, HATS-native pixel tasks, FoF, N-way association,
    ``ray-union`` and ``ray-anchor`` all move positions here, so they agree
    row for row.  Its epochs and motions are checked in one pass first.  A
    ``DataFrame`` is moved at once; a ``LazyFrame`` stays lazy and streams,
    each batch moved in turn.  Row order, schema and identity are kept.

    A row with finite proper motion and an epoch moves (in 6D where parallax
    and radial velocity are complete).  A row of a dated catalogue without an
    epoch takes the catalogue ``epoch`` (logged).  Epochs that are no
    plausible Julian years are an error.

    ``matcher`` is the matcher the frame is aligned for:

    * ``"skyerr"`` adds ``_EPOCH_SIGMA``, each row's radial positional
      uncertainty at the target epoch (sqrt of the trace of its transported
      five-parameter covariance, floored at the declared default error; the
      declared errors for rows that do not move).  A moving row needs a valid
      covariance, and a deterministic radial velocity for 6D rows.  Every row
      away from the target epoch must move: a catalogue or row without motion
      is an error unless ``pm_prior``.
    * ``"skyellipse"`` (and the N-way association) adds the transported 2x2
      positional covariance (``_PROPAGATED_COV_*``, NaN for rows without one)
      when the catalogue declares the five-parameter covariance.
    * other matchers move positions only.

    Except for ``skyerr``, a catalogue that declares neither an epoch nor
    proper motions is taken to be at the target epoch.  Any other row away
    from the target epoch that cannot move (no finite motion, no motion
    columns, or no epoch at all) keeps its catalogue position: a warning, or
    an error under ``fallback_policy="error"``.  ``pm_prior`` instead gives
    every dated row that cannot move the drift prior of
    :func:`_pm_drift_arcsec`, in ``_PM_DRIFT_COLUMN`` or, for ``skyerr``, in
    ``_EPOCH_SIGMA``.
    """
    from .astro_utils import JYEAR_PLAUSIBLE_RANGE, epoch_jyear_expr, implausible_epochs_error

    if src.frame.lower() != "icrs":
        raise CrossMatchError("Epoch alignment requires ICRS coordinates.")
    target = float(target_epoch)
    if not math.isfinite(target) or target <= 0:
        raise CrossMatchError("target_epoch must be a finite positive Julian year.")
    assert src.ra_column and src.dec_column
    strict = matcher == "skyerr"
    eager = isinstance(frame, pl.DataFrame)
    lf = frame.lazy().with_columns(pl.col(src.ra_column, src.dec_column).cast(pl.Float64))
    if strict:
        lf = lf.with_columns(_sigma_expr(src, _EPOCH_SIGMA))
    has_motion = bool(src.pm_ra_column and src.pm_dec_column)
    if not (has_motion or pm_prior or strict or src.epoch is not None or src.epoch_column):
        # Neither an epoch nor a motion declared: taken to be at the target epoch.
        return lf.collect() if eager else lf

    # Each row's epoch: its own when the catalogue can move (the catalogue
    # epoch for rows without one); a dated catalogue without motion columns
    # or the prior stands at its nominal epoch (2MASS at J2000.0).
    if src.epoch_column and (has_motion or pm_prior or src.epoch is None):
        own = epoch_jyear_expr(pl.col(src.epoch_column).cast(pl.Float64), src.epoch_unit)
        own = pl.when(own.is_finite()).then(own)
        epoch = own if src.epoch is None else own.fill_null(float(src.epoch))
        undated_own = own.is_null()
    else:
        epoch = pl.lit(None if src.epoch is None else float(src.epoch), dtype=pl.Float64)
        undated_own = pl.lit(src.epoch is None)
    lf = lf.with_columns(epoch.alias(_ALIGN_EPOCH))
    epoch = pl.col(_ALIGN_EPOCH)
    dated = epoch.is_not_null()
    low, high = JYEAR_PLAUSIBLE_RANGE
    outside = dated & ((epoch < low) | (epoch > high))
    away = ~dated | (epoch != target)
    if has_motion:
        assert src.pm_ra_column and src.pm_dec_column
        motion = (
            pl.col(src.pm_ra_column).cast(pl.Float64).is_finite()
            & pl.col(src.pm_dec_column).cast(pl.Float64).is_finite()
        ).fill_null(False)
    else:
        motion = pl.lit(False)
    stats = (
        lf.select(
            pl.len().alias("rows"),
            outside.sum().alias("outside"),
            epoch.filter(outside).median().alias("median"),
            (undated_own & dated).sum().alias("filled"),
            (~dated).sum().alias("undated"),
            (dated & away & ~motion).sum().alias("still"),
            (dated & away & motion).sum().alias("moving"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if stats["outside"]:
        unit = src.epoch_unit if src.epoch_column else "jyear"
        raise implausible_epochs_error(
            src.name, unit, int(stats["outside"]), float(stats["median"])
        )
    if stats["filled"]:
        logger.info(
            "'%s': %d of %d rows have no epoch and are moved from its catalogue epoch %s.",
            src.name,
            stats["filled"],
            stats["rows"],
            src.epoch,
        )
    # Rows that should move but cannot: without an epoch, or (unless the
    # drift prior stands in for their motion) without finite motion.
    undated, still = int(stats["undated"]), 0 if pm_prior else int(stats["still"])
    if undated or still:
        if strict or fallback_policy == "error":
            raise _undated_error(src, undated) if undated else _stranded_error(src, still)
        if still:
            _report_missing_motion(src, "target epoch", still, int(stats["rows"]), pm_prior=False)
        if undated:
            logger.warning(
                "'%s': %d of %d rows have no epoch and stay at their catalogue position.",
                src.name,
                undated,
                stats["rows"],
            )
    elif pm_prior and has_motion and stats["still"]:
        _report_missing_motion(
            src, "target epoch", int(stats["still"]), int(stats["rows"]), pm_prior=True
        )
    drifting = pm_prior and bool(stats["still"])
    if not (stats["moving"] or drifting or strict):
        lf = lf.drop(_ALIGN_EPOCH)
        return lf.collect() if eager else lf

    schema = lf.collect_schema()
    declared = src.astrometric_covariance_columns or {}
    transported = (
        matcher == "skyellipse"
        and set(declared) == set(ASTROMETRIC_COVARIANCE_KEYS)
        and all(name in schema for name in declared.values())
    )
    added = [*(_PROPAGATED_COLUMNS if transported else ())]
    if drifting and not strict:
        added.append(_PM_DRIFT_COLUMN)
    out_schema = pl.Schema(
        {
            **{name: dtype for name, dtype in schema.items() if name != _ALIGN_EPOCH},
            **dict.fromkeys(added, pl.Float64),
        }
    )

    def align(batch: pl.DataFrame) -> pl.DataFrame:
        epochs = batch[_ALIGN_EPOCH].to_numpy().astype(float)
        dated_rows = np.isfinite(epochs)
        away_rows = dated_rows & (epochs != target)
        if has_motion:
            assert src.pm_ra_column and src.pm_dec_column
            moving_rows = away_rows & (
                np.isfinite(batch[src.pm_ra_column].cast(pl.Float64).to_numpy())
                & np.isfinite(batch[src.pm_dec_column].cast(pl.Float64).to_numpy())
            )
        else:
            moving_rows = np.zeros(batch.height, dtype=bool)
        drift_rows = away_rows & ~moving_rows if pm_prior else np.zeros(batch.height, bool)
        ra = batch[src.ra_column].to_numpy().copy()
        dec = batch[src.dec_column].to_numpy().copy()
        sigma = batch[_EPOCH_SIGMA].to_numpy().astype(float).copy() if strict else None
        cov = np.full((batch.height, 2, 2), np.nan) if transported else None
        if moving_rows.any():
            subset = batch.filter(pl.Series(moving_rows))
            if strict:
                _require_epoch_covariance(subset, src)
            moved_ra, moved_dec, moved_cov = _propagate_rows(
                subset,
                src,
                target,
                epochs[moving_rows],
                covariance=strict or bool(transported),
                # A skyerr uncertainty cannot keep a physically inconsistent row.
                fallback_policy="error" if strict else fallback_policy,
            )
            ra[moving_rows], dec[moving_rows] = moved_ra, moved_dec
            if strict:
                assert sigma is not None
                sigma[moving_rows] = _epoch_sigma(moved_cov, src)
            elif cov is not None and moved_cov is not None:
                cov[moving_rows] = moved_cov
        columns = [pl.Series(src.ra_column, ra), pl.Series(src.dec_column, dec)]
        if drift_rows.any() or (drifting and not strict):
            drift = np.zeros(batch.height)
            drift[drift_rows] = _pm_drift_arcsec(
                batch.filter(pl.Series(drift_rows)),
                src,
                epochs[drift_rows] - target,
                magnitude_column,
            )
            if strict:
                assert sigma is not None
                sigma[drift_rows] = np.hypot(sigma[drift_rows], drift[drift_rows])
            else:
                columns.append(pl.Series(_PM_DRIFT_COLUMN, drift))
        if sigma is not None:
            bad = ~np.isfinite(sigma) | (sigma < 0.0)
            if bad.any():
                raise CrossMatchError(
                    f"'{src.name}' contains {int(bad.sum())} invalid positional-uncertainty row(s)."
                )
            columns.append(pl.Series(_EPOCH_SIGMA, sigma))
        if cov is not None:
            columns += [
                pl.Series(_PROPAGATED_COV_EE, cov[:, 0, 0]),
                pl.Series(_PROPAGATED_COV_NN, cov[:, 1, 1]),
                pl.Series(_PROPAGATED_COV_EN, cov[:, 0, 1]),
            ]
        return batch.with_columns(columns).drop(_ALIGN_EPOCH).select(out_schema.names())

    if eager:
        return align(lf.collect())
    # No predicate pushdown: every row is checked and moved before a spatial
    # filter sees it.
    return lf.map_batches(
        align,
        schema=out_schema,
        streamable=True,
        predicate_pushdown=False,
        projection_pushdown=False,
        slice_pushdown=False,
    )


def _require_epoch_covariance(rows: pl.DataFrame, src: CatalogueSource) -> None:
    """A target-epoch ``skyerr`` uncertainty needs every moving row's covariance."""
    covariance = _astrometric_covariance_mas(rows, src)
    if covariance is None:
        raise CrossMatchError(
            f"'{src.name}' needs measured astrometric covariance for target-epoch skyerr."
        )
    _, valid_physical, valid_angular = covariance
    complete = np.zeros(rows.height, dtype=bool)
    if src.parallax_column and src.radial_velocity_column:
        parallax = rows[src.parallax_column].cast(pl.Float64).to_numpy()
        rv = rows[src.radial_velocity_column].cast(pl.Float64).to_numpy()
        complete = np.isfinite(parallax) & (parallax > 0) & np.isfinite(rv)
    if complete.any() and src.release_metadata.get("radial_velocity_uncertainty") != (
        "deterministic"
    ):
        raise CrossMatchError(
            "target-epoch skyerr radial-velocity uncertainty must be explicitly "
            "deterministic; five-parameter covariance omits RV uncertainty."
        )
    if not np.where(complete, valid_physical, valid_angular).all():
        raise CrossMatchError(
            f"'{src.name}' contains missing or invalid target-epoch astrometric covariance."
        )


def _epoch_sigma(covariance: np.ndarray | None, src: CatalogueSource) -> np.ndarray:
    """Radial RMS (arcsec) of transported positional covariances, floored."""
    if covariance is None:
        raise CrossMatchError("Torchsky target-epoch covariance propagation is unavailable.")
    east, north = covariance[:, 0, 0], covariance[:, 1, 1]
    if not (np.isfinite(east) & np.isfinite(north) & (east >= 0) & (north >= 0)).all():
        raise CrossMatchError("target-epoch positional covariance is invalid.")
    sigma = np.sqrt(east + north)
    if src.default_pos_error_arcsec is not None:
        sigma = np.maximum(sigma, src.default_pos_error_arcsec * math.sqrt(2))
    return sigma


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

    ``extra_distance_cols`` (geometric matchers only) rank by the N-d
    distance; scoring matchers rank by their score, descending; ``skyerr`` by separation over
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
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Likelihood ratios and reliabilities from :func:`torchsky.catalogs.associate`.

    Returns ``(left_idx, right_idx, seps, log_lr, reliability)``, with
    ``log_lr`` the natural log of the likelihood ratio. The model is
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
    (:func:`_lr_photometric_term`). torchsky searches with each pair's own
    gate, so no engine search precedes it. Both catalogues need positional
    errors (or ``default_pos_error_arcsec``).
    """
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
            raise CrossMatchError(
                f"matcher='lr' needs positional errors or default_pos_error_arcsec for "
                f"catalogue '{src.name}'"
            )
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
    log_lr = res.log_lr.detach().numpy().astype(float)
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
        order = np.lexsort((rj, sep, log_lr, -reliability, li))
        best = order[_first_occurrence_indices(li[order])]
        best.sort()
        return li[best], rj[best], sep[best], log_lr[best], reliability[best]
    order = np.lexsort((rj, li))
    return li[order], rj[order], sep[order], log_lr[order], reliability[order]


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
    ``k >= 2``, ``score_column`` (the hypothesis posterior), ``log_lr``,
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
    lr = assoc.log_lr[idx].astype(float)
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
        pl.Series(LOG_LR_COLUMN, lr, dtype=pl.Float64).fill_nan(None),
        pl.Series(NWAY_P_ANY_COLUMN, p_any, dtype=pl.Float64),
        pl.Series(NWAY_BEST_COLUMN, best, dtype=pl.Boolean),
    ]
    return result.with_columns(extra_columns)


# --------------------------------------------------------------------------- #
# matcher="ml" / "xgb": classifiers trained on the candidates' pseudo-labels
# --------------------------------------------------------------------------- #
# Scores are out-of-fold: the primaries are split into _ML_FOLDS folds and a
# pair is scored by the model trained on the other folds.
_ML_FOLDS = 5
# Fewest primaries with candidates the classifier is trained from.
_ML_MIN_PRIMARIES = 2 * _ML_FOLDS
# Synthetic negatives: random pairs farther apart than this many radii.
_ML_NEGATIVE_RADII = 10.0
_ML_MAX_NEGATIVES = 1000
_ML_MODEL_FORMAT = "xmatcher-classifier-1"


def _ml_feature_names(colour_columns: Sequence[str]) -> list[str]:
    """Feature columns, in order: see :func:`_ml_features`."""
    names = ["sep_over_sigma", "log1p_density"]
    for column in colour_columns:
        names += [f"abs_diff:{column}", f"missing:{column}"]
    return names


def _ml_features(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
    density: np.ndarray,
) -> np.ndarray:
    """Feature matrix of the pairs, in :func:`_ml_feature_names` order.

    * separation over the combined radial error (0.5" for a catalogue
      without errors);
    * ``log1p`` of the secondary's surface density (arcsec^-2) within
      ``2 R`` of the primary (``density``, one value per primary row);
    * per ``ml_color_columns`` column, ``|left - right|`` in the column's own
      units, NaN where either side is missing, and a 0/1 missing indicator.

    No feature is rescaled per run, so a saved model applies to other data.
    """
    lsig = _pos_sigma_arcsec(left, left_src)
    rsig = _pos_sigma_arcsec(right, right_src)
    lsig = np.full(left.height, 0.5) if lsig is None else lsig
    rsig = np.full(right.height, 0.5) if rsig is None else rsig
    columns = spec.ml_color_columns
    X = np.empty((left_idx.size, 2 + 2 * len(columns)), dtype=float)
    X[:, 0] = seps / np.maximum(np.hypot(lsig[left_idx], rsig[right_idx]), 1e-6)
    X[:, 1] = np.log1p(density[left_idx])
    for k, column in enumerate(columns):
        diff = np.abs(
            left[column].cast(pl.Float64).to_numpy()[left_idx]
            - right[column].cast(pl.Float64).to_numpy()[right_idx]
        )
        missing = ~np.isfinite(diff)
        diff[missing] = np.nan
        X[:, 2 + 2 * k] = diff
        X[:, 3 + 2 * k] = missing
    return X


def _ml_classifier(matcher: str):
    """A fresh classifier for ``matcher``; both handle NaN features natively."""
    if matcher == "ml":
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise CrossMatchError(
                "matcher='ml' needs scikit-learn>=1.4: pip install 'xmatcher[ml]'"
            ) from exc
        return RandomForestClassifier(
            n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=1
        )
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise CrossMatchError("matcher='xgb' needs xgboost>=2: pip install 'xmatcher[ml]'") from exc
    return XGBClassifier(n_estimators=100, max_depth=4, random_state=42, verbosity=0, n_jobs=1)


def _load_ml_model(path, matcher: str, features: list[str]):
    """The classifier saved at ``path`` for ``matcher`` with these features.

    A file that cannot be read, or was saved for another matcher or feature
    list, is an error.  The file is a pickle: load only files you trust.
    """
    try:
        import joblib

        artifact = joblib.load(str(path))
    except Exception as exc:
        raise CrossMatchError(f"Cannot use the {matcher} model at '{path}': {exc}") from exc
    if not isinstance(artifact, dict) or artifact.get("format") != _ML_MODEL_FORMAT:
        raise CrossMatchError(
            f"Cannot use the {matcher} model at '{path}': not an xmatcher model "
            f"({_ML_MODEL_FORMAT}); delete it to train a new one."
        )
    if artifact.get("matcher") != matcher or artifact.get("features") != features:
        raise CrossMatchError(
            f"The model at '{path}' was trained for matcher={artifact.get('matcher')!r} on "
            f"features {artifact.get('features')}; this match uses matcher={matcher!r} on "
            f"{features}."
        )
    return artifact["model"]


def _save_ml_model(path, model, matcher: str, features: list[str], spec: MatchSpec) -> None:
    """Write the classifier and what it was trained on, atomically."""
    import os
    from pathlib import Path

    import joblib

    from . import __version__

    target = Path(path)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    artifact = {
        "format": _ML_MODEL_FORMAT,
        "matcher": matcher,
        "features": features,
        "radius_arcsec": spec.radius_arcsec,
        "xmatcher_version": __version__,
        "model": model,
    }
    try:
        joblib.dump(artifact, str(tmp))
        os.replace(tmp, target)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise CrossMatchError(f"Cannot save the {matcher} model to '{target}': {exc}") from exc
    logger.info("%s model saved to '%s'.", matcher, target)


def _ml_score(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rank candidates with a classifier: ``ml_score`` or ``xgb_score``.

    ``matcher="ml"`` is a scikit-learn Random Forest, ``"xgb"`` XGBoost, on
    :func:`_ml_features`.  Without a saved model the classifier learns from
    pseudo-labels: each primary's nearest candidate (in separation over
    error) is a positive, its other candidates and up to 1000 random pairs
    more than 10 radii apart are negatives.  Every pair is scored by the
    model trained on the other folds of primaries (out-of-fold), never by a
    model that saw its own label.  The score ranks candidates; it is not a
    calibrated probability.

    With ``ml_model_path`` / ``xgb_model_path``: an existing file is loaded
    and scores every pair; otherwise a model trained on all pairs is saved
    there.  Too few primaries (fewer than 10) or no negatives to learn from
    leave the score null and keep the nearest candidate under ``find="best"``
    (warned), or raise under ``fallback_policy="error"``.
    """
    from pathlib import Path

    if left_idx.size == 0:
        return left_idx, right_idx, seps, np.zeros(0, dtype=float)
    matcher = spec.matcher
    model_path = spec.ml_model_path if matcher == "ml" else spec.xgb_model_path
    features = _ml_feature_names(spec.ml_color_columns)
    classifier = _ml_classifier(matcher)

    radius = float(spec.radius_arcsec)
    l_ra = left[left_src.ra_column].cast(pl.Float64).to_numpy()
    l_dec = left[left_src.dec_column].cast(pl.Float64).to_numpy()
    r_ra = right[right_src.ra_column].cast(pl.Float64).to_numpy()
    r_dec = right[right_src.dec_column].cast(pl.Float64).to_numpy()
    density_radius = min(2.0 * radius, _MAX_RADIUS_ARCSEC)
    density = _SkySearch(r_ra, r_dec).count(l_ra, l_dec, density_radius) / (
        math.pi * density_radius**2
    )
    X = _ml_features(left, right, left_src, right_src, left_idx, right_idx, seps, spec, density)

    if model_path is not None and Path(model_path).is_file():
        model = _load_ml_model(model_path, matcher, features)
        scores = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
        logger.info("%s: scored %d candidates with '%s'.", matcher, left_idx.size, model_path)
    else:
        # Pseudo-labels: each primary's nearest candidate in separation/error.
        order = np.lexsort((right_idx, X[:, 0], left_idx))
        y = np.zeros(left_idx.size, dtype=int)
        y[order[_first_occurrence_indices(left_idx[order])]] = 1

        rng = np.random.default_rng(42)
        n_neg = min(_ML_MAX_NEGATIVES, left.height * right.height)
        neg_l = rng.integers(0, left.height, n_neg)
        neg_r = rng.integers(0, right.height, n_neg)
        neg_sep = _chord_to_arcsec(
            np.linalg.norm(
                _radec_to_xyz(l_ra[neg_l], l_dec[neg_l]) - _radec_to_xyz(r_ra[neg_r], r_dec[neg_r]),
                axis=-1,
            )
        )
        far = neg_sep > _ML_NEGATIVE_RADII * radius
        X_neg = _ml_features(
            left, right, left_src, right_src, neg_l[far], neg_r[far], neg_sep[far], spec, density
        )

        primaries = np.unique(left_idx)
        trainable = primaries.size >= _ML_MIN_PRIMARIES and (X_neg.shape[0] > 0 or (y == 0).any())
        if not trainable:
            message = (
                f"matcher={matcher!r} cannot train: {primaries.size} primaries with candidates "
                f"(at least {_ML_MIN_PRIMARIES} needed) and {int((y == 0).sum()) + X_neg.shape[0]} "
                "negatives"
            )
            if spec.fallback_policy == "error":
                raise CrossMatchError(message)
            logger.warning("%s; the score is null and find='best' keeps the nearest.", message)
            return _unscored(left_idx, right_idx, seps, spec)

        fold_of = np.empty(left.height, dtype=np.int64)
        fold_of[rng.permutation(primaries)] = np.arange(primaries.size) % _ML_FOLDS
        pair_fold = fold_of[left_idx]
        scores = np.empty(left_idx.size, dtype=float)
        for fold in range(_ML_FOLDS):
            held = pair_fold == fold
            if not held.any():
                continue
            model = _ml_classifier(matcher)
            model.fit(
                np.vstack([X[~held], X_neg]),
                np.concatenate([y[~held], np.zeros(X_neg.shape[0], int)]),
            )
            scores[held] = model.predict_proba(X[held])[:, 1]
        if model_path is not None:
            classifier.fit(
                np.vstack([X, X_neg]), np.concatenate([y, np.zeros(X_neg.shape[0], int)])
            )
            _save_ml_model(model_path, classifier, matcher, features, spec)
        logger.info(
            "%s: %d candidates of %d primaries, %d features, out-of-fold median score %.3f.",
            matcher,
            left_idx.size,
            primaries.size,
            len(features),
            float(np.median(scores)),
        )
    if spec.find == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, scores)
    return left_idx, right_idx, seps, scores


def _unscored(
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Candidates with a null (NaN) score; ``find="best"`` keeps the nearest."""
    if spec.find != "best":
        return left_idx, right_idx, seps, np.full(left_idx.size, np.nan)
    order = np.lexsort((right_idx, seps, left_idx))
    best = np.sort(order[_first_occurrence_indices(left_idx[order])])
    return left_idx[best], right_idx[best], seps[best], np.full(best.size, np.nan)


# --------------------------------------------------------------------------- #
# Empirical counterpart probability (matcher="auf", and the positional term
# of matcher="macauff")
# --------------------------------------------------------------------------- #
# Background annulus around every primary: [R, max(5 R, R + 10")].
_AUF_BACKGROUND_FACTOR = 5.0
_AUF_BACKGROUND_PAD_ARCSEC = 10.0
# Combined 1-sigma magnitude difference of a true pair when the catalogues
# carry no ``<column>_err`` columns.
_DEFAULT_PHOT_SIGMA = 0.1
# Random pairs and bin width of the background magnitude-difference density.
_PHOT_BACKGROUND_PAIRS = 20_000
_PHOT_BACKGROUND_BIN = 0.1


def _isotonic_decreasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted least-squares non-increasing fit (pool adjacent violators)."""
    means: list[float] = []
    sums: list[float] = []
    sizes: list[int] = []
    for value, weight in zip(values.tolist(), weights.tolist(), strict=True):
        means.append(value)
        sums.append(weight)
        sizes.append(1)
        while len(means) > 1 and means[-2] < means[-1]:
            w = sums[-2] + sums[-1]
            m = (means[-2] * sums[-2] + means[-1] * sums[-1]) / w if w > 0 else means[-1]
            n = sizes[-2] + sizes[-1]
            means[-2:], sums[-2:], sizes[-2:] = [m], [w], [n]
    return np.repeat(np.asarray(means, dtype=float), sizes)


def _compute_auf_probabilities(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    seps: np.ndarray,
    spec: MatchSpec,
) -> tuple[np.ndarray, float]:
    """Per-pair probability that a candidate is the counterpart, from its separation.

    The candidate separations ``H(r)`` (all primaries, linear bins out to the
    radius ``R``) are the true counterparts plus a background of uniform
    surface density ``n_bg`` around every primary: ``B(r) = N_1 n_bg
    pi (r_hi^2 - r_lo^2)`` per bin.  The fraction of true pairs in a bin is
    ``(H - B) / H``, fitted non-increasing in ``r`` (the counterpart surface
    density falls with separation for any unimodal positional error), and
    each pair gets its bin's value.  ``n_bg`` is counted in the annulus
    ``[R, max(5 R, R + 10")]`` around every primary, so it follows the
    secondary's density inside the primary's footprint.

    Returns ``(probability, n_bg)``; a field with no excess of close pairs
    over the background gives probabilities of 0, not a substitute score.
    """
    radius = float(spec.radius_arcsec)
    l_ra = left[left_src.ra_column].cast(pl.Float64).to_numpy()
    l_dec = left[left_src.dec_column].cast(pl.Float64).to_numpy()
    search = _SkySearch(
        right[right_src.ra_column].cast(pl.Float64).to_numpy(),
        right[right_src.dec_column].cast(pl.Float64).to_numpy(),
    )
    outer = min(
        max(_AUF_BACKGROUND_FACTOR * radius, radius + _AUF_BACKGROUND_PAD_ARCSEC),
        _MAX_RADIUS_ARCSEC,
    )
    annulus = int(search.count(l_ra, l_dec, outer).sum() - search.count(l_ra, l_dec, radius).sum())
    area = left.height * math.pi * (outer**2 - radius**2)
    n_bg = annulus / area if area > 0 else 0.0

    n_bins = int(np.clip(np.sqrt(seps.size), 4, 40))
    edges = np.linspace(0.0, radius, n_bins + 1)
    observed, _ = np.histogram(np.minimum(seps, radius), bins=edges)
    background = left.height * n_bg * math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = np.where(observed > 0, (observed - background) / observed, 0.0)
    fitted = np.clip(_isotonic_decreasing(np.clip(excess, 0.0, 1.0), observed.astype(float)), 0, 1)
    bin_of = np.clip(np.searchsorted(edges, seps, side="right") - 1, 0, n_bins - 1)
    return fitted[bin_of], n_bg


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
    """Score candidates with the empirical counterpart probability ``auf_prob``.

    See :func:`_compute_auf_probabilities`.  The separation distribution of
    the true counterparts is learnt from the data, so non-Gaussian wings are
    kept; this is the empirical radial model, not the perturbation AUF of
    Wilson & Naylor (2017).  Each candidate is scored on its own: the
    probabilities of one primary's candidates are not normalised together.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps, np.zeros(0, dtype=float)
    auf_prob, n_bg = _compute_auf_probabilities(left, right, left_src, right_src, seps, spec)
    logger.info(
        "AUF match: %d candidates, n_bg=%.3e arcsec^-2, median probability=%.3f.",
        left_idx.size,
        n_bg,
        float(np.median(auf_prob)),
    )
    if spec.find == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, auf_prob)
    return left_idx, right_idx, seps, auf_prob


def _phot_sigma(
    left: pl.DataFrame,
    right: pl.DataFrame,
    column: str,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
) -> np.ndarray:
    """Combined 1-sigma difference of ``column`` for each pair.

    From ``<column>_err`` on both sides when both catalogues have it (rows
    without a finite positive error take :data:`_DEFAULT_PHOT_SIGMA`), else
    :data:`_DEFAULT_PHOT_SIGMA`.
    """
    error = f"{column}_err"
    sigma = np.full(left_idx.size, _DEFAULT_PHOT_SIGMA, dtype=float)
    if error in left.columns and error in right.columns:
        measured = np.hypot(
            left[error].cast(pl.Float64).to_numpy()[left_idx],
            right[error].cast(pl.Float64).to_numpy()[right_idx],
        )
        good = np.isfinite(measured) & (measured > 0)
        sigma[good] = measured[good]
    return sigma


def _phot_log_ratio(
    left: pl.DataFrame,
    right: pl.DataFrame,
    column: str,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
) -> tuple[np.ndarray, int]:
    """``log P(dm | same) - log P(dm | random)`` of ``column`` for each pair.

    ``dm = m_left - m_right``.  ``P(dm | same)`` is a Gaussian of width
    :func:`_phot_sigma`.  ``P(dm | random)`` is the density of ``dm`` over
    random pairs of the two catalogues' finite values, in
    :data:`_PHOT_BACKGROUND_BIN` bins with half a count added to every bin;
    beyond the sampled range the density is that half count, an explicit
    floor, so an extreme ``dm`` keeps its full Gaussian penalty.  A pair
    missing either magnitude gets 0 (no photometric evidence).

    Returns ``(log_ratio, n_missing)``.
    """
    all_left = left[column].cast(pl.Float64).to_numpy()
    all_right = right[column].cast(pl.Float64).to_numpy()
    dm = all_left[left_idx] - all_right[right_idx]
    present = np.isfinite(dm)
    out = np.zeros(dm.size, dtype=float)
    finite_left = all_left[np.isfinite(all_left)]
    finite_right = all_right[np.isfinite(all_right)]
    if not present.any() or not finite_left.size or not finite_right.size:
        return out, int((~present).sum())
    rng = np.random.default_rng(42)
    random_dm = rng.choice(finite_left, _PHOT_BACKGROUND_PAIRS) - rng.choice(
        finite_right, _PHOT_BACKGROUND_PAIRS
    )
    lo = math.floor(float(random_dm.min()) / _PHOT_BACKGROUND_BIN) * _PHOT_BACKGROUND_BIN
    hi = math.ceil(float(random_dm.max()) / _PHOT_BACKGROUND_BIN) * _PHOT_BACKGROUND_BIN
    edges = np.arange(lo, hi + 1.5 * _PHOT_BACKGROUND_BIN, _PHOT_BACKGROUND_BIN)
    counts, _ = np.histogram(random_dm, bins=edges)
    norm = (random_dm.size + 0.5 * counts.size) * _PHOT_BACKGROUND_BIN
    log_density = np.log(counts + 0.5) - math.log(norm)
    floor = math.log(0.5) - math.log(norm)
    d = dm[present]
    k = np.searchsorted(edges, d, side="right") - 1
    inside = (k >= 0) & (k < counts.size)
    log_random = np.where(inside, log_density[np.clip(k, 0, counts.size - 1)], floor)
    sigma = _phot_sigma(left, right, column, left_idx, right_idx)[present]
    log_same = -0.5 * (d / sigma) ** 2 - np.log(sigma * math.sqrt(2.0 * math.pi))
    out[present] = log_same - log_random
    return out, int((~present).sum())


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
    """Positional probability combined with magnitude agreement: ``macauff_prob``.

    ``logit(macauff_prob) = logit(auf_prob) + sum_i log LR_i``, where
    ``auf_prob`` is :func:`_compute_auf_probabilities` and ``LR_i`` the
    magnitude-difference likelihood ratio of each ``macauff_flux_columns``
    column (:func:`_phot_log_ratio`), computed in log space so a large
    magnitude mismatch is never neutralised by underflow.  Without flux
    columns it is ``auf_prob``.  A pair missing a magnitude has no evidence
    from that column.  Inspired by macauff (Wilson & Naylor 2018), with the
    empirical radial model of ``matcher="auf"``.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps, np.zeros(0, dtype=float)
    auf_prob, n_bg = _compute_auf_probabilities(left, right, left_src, right_src, seps, spec)
    with np.errstate(divide="ignore"):
        log_odds = np.log(auf_prob) - np.log1p(-auf_prob)
    medians = []
    for column in spec.macauff_flux_columns:
        log_lr, missing = _phot_log_ratio(left, right, column, left_idx, right_idx)
        if missing:
            logger.info(
                "macauff: %d of %d candidate pairs lack '%s' on a side; no evidence from it.",
                missing,
                left_idx.size,
                column,
            )
        log_odds = log_odds + log_lr
        medians.append(float(np.median(log_lr)))
    with np.errstate(over="ignore"):
        macauff_prob = np.where(
            np.isnan(log_odds), 0.0, 1.0 / (1.0 + np.exp(-np.clip(log_odds, -745.0, 745.0)))
        )
    logger.info(
        "macauff: %d candidates, n_bg=%.3e arcsec^-2, median AUF %.3f, median log LR %s, "
        "median probability %.3f.",
        left_idx.size,
        n_bg,
        float(np.median(auf_prob)),
        [f"{v:.2f}" for v in medians],
        float(np.median(macauff_prob)),
    )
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
    """The ``p_match`` column of the matched pairs, or ``None`` when not requested.

    Positional evidence from :func:`xmatcher.bayes.compute_p_match`; each
    ``prior_columns`` column adds the magnitude-difference log likelihood
    ratio of :func:`_phot_log_ratio` (the same term as ``matcher="macauff"``).
    A pair missing that column on a side gets no evidence from it.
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
    sig_l = sigma_left[left_idx] / math.sqrt(2.0)
    sig_r = sigma_right[right_idx] / math.sqrt(2.0)

    log_lr = None
    for column in spec.prior_columns:
        term, missing_pairs = _phot_log_ratio(left, right, column, left_idx, right_idx)
        if missing_pairs:
            logger.info(
                "p_match: %d of %d pairs lack '%s' on a side; no evidence from it.",
                missing_pairs,
                left_idx.size,
                column,
            )
        log_lr = term if log_lr is None else log_lr + term
    return bayes.compute_p_match(seps, sig_l, sig_r, spec.radius_arcsec, log_lr)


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
            raise CrossMatchError(f"matcher={spec.matcher!r} requires ml_color_columns")
        _ml_classifier(spec.matcher)
    elif spec.matcher in ("auf", "macauff"):
        # The empirical radial model needs no positional errors.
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
    # Diagnostics need every admitted candidate: find="best" reduces here.
    best_here = spec.diagnostics and spec.find == "best"
    engine_spec = dataclasses.replace(spec, find="all") if one_to_one or best_here else spec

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
        left_lf, right_lf = (
            align_to_epoch(
                lf.collect(),
                src,
                target_epoch,
                matcher=spec.matcher,
                pm_prior=spec.pm_prior,
                magnitude_column=spec.pm_prior_magnitude_column,
                fallback_policy=spec.fallback_policy,
            ).lazy()
            for lf, src in ((left_lf, left_src), (right_lf, right_src))
        )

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
        # STILTS ranks skyerr candidates by its own error-scaled criterion
        # before the radius cut, so its best can be out of radius while an
        # in-radius candidate exists: reduce its admitted pairs here instead.
        reduce_here = one_to_one or best_here or (spec.matcher == "skyerr" and spec.find == "best")
        try:
            if not reduce_here:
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
            # STILTS supplies the admitted pairs and the reduction below runs
            # as for every other engine, with the same ranks and tie-breaks.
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

    if spec.matcher == "lr":
        # torchsky's association searches with each pair's own gate; an
        # engine search would be discarded.
        if chosen in ("astropy", "ray"):
            message = f"matcher='lr' runs torchsky's association; engine={chosen!r} does not apply"
            if spec.fallback_policy == "error":
                raise CrossMatchError(message)
            logger.warning("%s; using it.", message)
        left = _collect_side(left_lf, left_src, "left")
        right = _collect_side(right_lf, right_src, "right")
        l_idx = r_idx = np.zeros(0, dtype=np.int64)
        seps = np.zeros(0, dtype=float)
    elif stilts_pairs is not None:
        l_idx, r_idx, seps = stilts_pairs
        logger.info("STILTS sky match: %d admitted pairs.", len(l_idx))
        if spec.find == "best" and not best_here:
            rank = _unique_rank(left, right, left_src, right_src, l_idx, r_idx, seps, spec, None)
            l_idx, r_idx, seps, _ = _pick_best_per_primary(l_idx, r_idx, seps, -rank)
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
    if spec.matcher == "lr":
        l_idx, r_idx, seps, lr_arr, reliability_arr = _likelihood_ratio_scoring(
            left, right, left_src, right_src, engine_spec
        )

    # --- classifier scoring (post-engine) ---------------------------------
    ml_score_arr: np.ndarray | None = None
    xgb_score_arr: np.ndarray | None = None
    if spec.matcher in ("ml", "xgb") and l_idx.size > 0:
        l_idx, r_idx, seps, classifier_score = _ml_score(
            left, right, left_src, right_src, l_idx, r_idx, seps, engine_spec
        )
        if spec.matcher == "ml":
            ml_score_arr = classifier_score
        else:
            xgb_score_arr = classifier_score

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

    diagnostics: dict[str, np.ndarray] = {}
    if spec.diagnostics:
        diagnostics = _match_diagnostics(left, right, left_src, right_src, l_idx, r_idx, seps, spec)

    # --- reduction over the admitted pairs (find="unique", "mutual", or
    # "best" with diagnostics) ---------------------------------------------
    if (one_to_one or best_here) and l_idx.size > 0:
        score = _pair_score(
            reliability_arr, ml_score_arr, xgb_score_arr, auf_prob_arr, macauff_prob_arr
        )
        rank = _unique_rank(left, right, left_src, right_src, l_idx, r_idx, seps, spec, score)
        if best_here:
            order = np.lexsort((r_idx, seps, rank, l_idx))
            keep = np.sort(order[_first_occurrence_indices(l_idx[order])])
        else:
            keep = _one_to_one(l_idx, r_idx, seps, rank, mutual=spec.find == "mutual")
        logger.info("find=%r kept %d/%d admitted pairs.", spec.find, keep.size, l_idx.size)
        l_idx, r_idx, seps = l_idx[keep], r_idx[keep], seps[keep]
        diagnostics = {name: values[keep] for name, values in diagnostics.items()}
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
        diagnostics = {name: values[keep] for name, values in diagnostics.items()}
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
    extra_columns: dict[str, np.ndarray] | None = dict(diagnostics) if diagnostics else None
    if _rank_column is not None:
        score = _pair_score(
            reliability_arr, ml_score_arr, xgb_score_arr, auf_prob_arr, macauff_prob_arr
        )
        extra_columns = {
            **(extra_columns or {}),
            _rank_column: _unique_rank(
                left, right, left_src, right_src, l_idx, r_idx, seps, spec, score
            ),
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
      an unrelated secondary at least this close, with ``n_bg`` the
      secondary's density in the annulus ``[R, max(5R, R + 10")]`` around the
      primary (as for ``matcher="auf"``).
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
    outer = min(
        max(_AUF_BACKGROUND_FACTOR * radius, radius + _AUF_BACKGROUND_PAD_ARCSEC),
        _MAX_RADIUS_ARCSEC,
    )
    primaries = np.unique(left_idx)
    l_ra = left[left_src.ra_column].cast(pl.Float64).to_numpy()[primaries]
    l_dec = left[left_src.dec_column].cast(pl.Float64).to_numpy()[primaries]
    search = _SkySearch(
        right[right_src.ra_column].cast(pl.Float64).to_numpy(),
        right[right_src.dec_column].cast(pl.Float64).to_numpy(),
    )
    annulus = search.count(l_ra, l_dec, outer) - search.count(l_ra, l_dec, radius)
    density = np.zeros(left.height)
    density[primaries] = annulus / (math.pi * (outer**2 - radius**2))
    chance = -np.expm1(-math.pi * seps**2 * density[left_idx])
    return {
        "n_within": n_within.astype(np.int64),
        "second_sep_arcsec": second_sep,
        "shared_right_count": shared.astype(np.int64),
        "chance_match_prob": chance,
    }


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
