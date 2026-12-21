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
among equally good counterparts on every engine. ``id_join`` is a pure polars
relational join and is engine-agnostic.

Match criteria:

* ``sky`` – pairs within ``radius_arcsec``.
* ``skyerr`` – radial N-sigma matching from per-row positional errors.
* ``skyellipse`` – full local 2D Mahalanobis matching, including declared
  correlations and target-epoch transported covariance when available.
* ``lr``, ``ml``, ``xgb``, ``auf``, ``macauff`` – candidates within the radius,
  ranked by the score of :mod:`xmatcher.scoring`.

With ``MatchSpec.prior_columns``, every matched pair of a geometric matcher
also gets ``p_match`` in [0, 1]: the positional evidence of
:func:`xmatcher.bayes.compute_p_match` plus, for each prior column, the
magnitude-difference log likelihood ratio that ``matcher="macauff"`` uses
(:func:`xmatcher.scoring._bayesian_qualify`).

Positions and their uncertainties come from :mod:`xmatcher.positions`, and
target-epoch positions from :func:`xmatcher.alignment.align_to_epoch`.
"""

import dataclasses
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import _torchsky, capabilities
from .alignment import (
    _EPOCH_SIGMA,
    _PM_DRIFT_COLUMN,
    _PROPAGATED_COV_PREFIX,
    _report_missing_motion,
    _row_epochs_jyear,
    _space_motion_rows,
    align_to_epoch,
)
from .astro_utils import (
    validate_epoch_unit,
    validate_observer,
)
from .exceptions import CrossMatchError, InputError, OptionError
from .positions import (
    _MAX_RADIUS_ARCSEC,
    _arcsec_to_chord,
    _chord_to_arcsec,
    _first_occurrence_indices,
    _pos_covariance,
    _pos_sigma_arcsec,
    _radec_to_xyz,
    _SkySearch,
)
from .scoring import (
    _AUF_BACKGROUND_FACTOR,
    _AUF_BACKGROUND_PAD_ARCSEC,
    _auf_score,
    _bayesian_qualify,
    _likelihood_ratio_scoring,
    _macauff_score,
    _ml_classifier,
    _ml_score,
    _pick_best_per_primary,
)
from .sources import (
    CatalogueSource,
)

logger = logging.getLogger(__name__)

SEP_COLUMN = "sep_arcsec"
PMATCH_COLUMN = "p_match"
# Natural log of the likelihood ratio (matcher="lr" and N-way association).
LOG_LR_COLUMN = "log_lr"
_RIGHT_SUFFIX = "_2"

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
# Above this many dominance rounds the one-to-one assignment finishes the
# remaining pairs with a sequential greedy pass (same result, bounded rounds).
_UNIQUE_MAX_ROUNDS = 64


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
    # The pair columns of this match. In a multi-catalogue chain the left side
    # (the accumulator) already carries the previous step's: each holds the
    # latest step's value, so the previous ones are dropped.
    pair: dict[str, pl.Series] = {SEP_COLUMN: pl.Series(SEP_COLUMN, np.asarray(seps, dtype=float))}
    scores = {
        PMATCH_COLUMN: p_match,
        LOG_LR_COLUMN: lr,
        "reliability": reliability,
        "ml_score": ml_score,
        "xgb_score": xgb_score,
        "auf_prob": auf_prob,
        "macauff_prob": macauff_prob,
    }
    for name, values in scores.items():
        if values is not None and values.size == matched.height:
            series = pl.Series(name, np.asarray(values, dtype=float))
            pair[name] = series.fill_nan(None) if name in ("ml_score", "xgb_score") else series
    for name, values in (extra_columns or {}).items():
        column = pl.Series(name, np.asarray(values))
        pair[name] = column.fill_nan(None) if column.dtype.is_float() else column
    matched = matched.drop([name for name in pair if name in matched.columns])
    matched = matched.hstack(list(pair.values()))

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


def resolve_error_matcher(
    spec: MatchSpec, left_src: CatalogueSource, right_src: CatalogueSource
) -> MatchSpec:
    """``spec`` with the matcher the catalogues' declared errors support.

    ``skyerr`` and ``skyellipse`` need positional errors (error columns, an
    astrometric covariance or a default error) on both catalogues.  Without
    them the match is an error under ``fallback_policy="error"`` and for a
    target-epoch ``skyerr`` (its uncertainty is the science); otherwise it
    warns and runs ``sky``.  Every path resolves the matcher here once.
    """
    if spec.matcher not in ("skyerr", "skyellipse") or (
        _has_error_info(left_src) and _has_error_info(right_src)
    ):
        return spec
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
    return dataclasses.replace(spec, matcher="sky")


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
    elif spec.target_epoch is not None and src.epoch is None:
        # Without a catalogue epoch each row's own dates it: the alignment
        # reads it to report the rows away from the target that cannot move.
        need([src.epoch_column], "epoch/motion")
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
    spec = resolve_error_matcher(spec, left_src, right_src)

    from . import stilts

    # ``find="unique"`` and ``"mutual"`` are global over the admitted pairs:
    # every engine and scorer runs with ``find="all"`` and the pairs are
    # reduced one-to-one after scoring, before ``filter_expr`` (as for ``best``).
    one_to_one = spec.find in _ONE_TO_ONE_FIND_MODES
    # Diagnostics need every admitted candidate: find="best" reduces here.
    best_here = spec.diagnostics and spec.find == "best"
    engine_spec = dataclasses.replace(spec, find="all") if one_to_one or best_here else spec

    # ``auto`` is the in-memory torchsky engine on every machine: the result
    # must not depend on whether a JVM and STILTS happen to be installed.
    chosen = "fast" if engine == "auto" else engine
    if chosen == "stilts" and capabilities.fall_back(
        "stilts", capabilities.spec_features(engine_spec), spec.fallback_policy
    ):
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
        if chosen in capabilities.PATHS:
            capabilities.fall_back(chosen, capabilities.spec_features(spec), spec.fallback_policy)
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
    if spec.matcher in ("ml", "xgb"):
        l_idx, r_idx, seps, classifier_score = _ml_score(
            left, right, left_src, right_src, l_idx, r_idx, seps, engine_spec
        )
        if spec.matcher == "ml":
            ml_score_arr = classifier_score
        else:
            xgb_score_arr = classifier_score

    # --- AUF match probability scoring (post-engine) ----------------------
    auf_prob_arr: np.ndarray | None = None
    if spec.matcher == "auf":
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
    if spec.matcher == "macauff":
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
