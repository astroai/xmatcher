"""Scoring matchers: each admitted candidate pair gets a match score.

* ``likelihood-ratio``: the likelihood ratio of a counterpart against chance, from the
  positional kernel and, with ``prior_columns``, magnitude histograms
  (torchsky's ``HistogramRatio``), with its reliability.
* ``ml`` / ``xgb``: a classifier trained out of fold on the candidates'
  pseudo-labels (a model can be saved and loaded).
* ``auf``: the astrometric uncertainty function against a local background
  density.
* ``macauff``: the AUF with photometric likelihood ratios.
* ``prior_columns`` on a geometric matcher: the Bayesian qualification that
  adds ``p_match`` (numerics in :mod:`xmatcher.bayes`).

:func:`xmatcher.matchers.sky_match` calls them after the cone search; the
positions and uncertainties they use come from :mod:`xmatcher.positions`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from . import _torchsky
from .exceptions import CrossMatchError, InputError
from .healpix import healpix
from .positions import (
    _MAX_RADIUS_ARCSEC,
    _chord_to_arcsec,
    _first_occurrence_indices,
    _pos_sigma_arcsec,
    _radec_to_xyz,
    _SkySearch,
    _ts_tensor,
)
from .sources import CatalogueSource

if TYPE_CHECKING:
    from .matchers import MatchSpec

logger = logging.getLogger(__name__)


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
    ``Q = lr_counterpart_fraction`` as the prior completeness. Candidates pass a chi-square gate
    (p = 1e-4) and the ``radius_arcsec`` ceiling. A right row is the
    counterpart of at most one left row (exclusive posteriors), which matters
    in crowded fields only. Without ``lr_counterpart_fraction``, ``Q`` is fitted by maximum
    marginal likelihood. With ``lr_primary_magnitude_column`` the photometric feature
    is the colour ``right magnitude - left[lr_primary_magnitude_column]``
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
    catalogs = _torchsky.require("catalogs", "match_method='likelihood-ratio'")
    term = _lr_photometric_term(
        catalogs,
        right,
        spec.lr_magnitude_column,
        left=left,
        color_column=spec.lr_primary_magnitude_column,
        label=right_src.name,
        left_label=left_src.name,
    )
    terms: tuple = () if term is None else (term,)

    def catalogue(df: pl.DataFrame, src: CatalogueSource):
        sig = _pos_sigma_arcsec(df, src)
        if sig is None:
            raise CrossMatchError(
                f"match_method='likelihood-ratio' needs positional errors or default_pos_error_arcsec for "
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

    primary, secondary = catalogue(left, left_src), catalogue(right, right_src)
    q = (
        "em"
        if spec.lr_counterpart_fraction is None
        else min(max(spec.lr_counterpart_fraction, 1e-9), 1.0 - 1e-9)
    )
    if spec.lr_counterpart_fraction is None and left.height < _FEW_SOURCES:
        logger.warning(
            "'%s' has only %d sources to fit the counterpart fraction from; set lr_counterpart_fraction when it "
            "is known.",
            left_src.name,
            left.height,
        )
    with _torchsky.association_errors():
        res = catalogs.associate(
            primary,
            secondary,
            gate_pvalue=1e-4,
            max_radius_arcsec=float(spec.radius_arcsec),
            epoch=None,
            right_footprint=_footprint(catalogs, primary, secondary, float(spec.radius_arcsec)),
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
        "LR match: %d candidates for %d primary sources, counterpart fraction %.3f, "
        "median reliability %.3f.",
        li.size,
        np.unique(li).size,
        float(res.completeness),
        float(np.median(reliability)),
    )
    if spec.matches == "best":
        # Highest reliability per primary; ties to the smaller LR, then the
        # smaller separation, then the lowest right index.
        order = np.lexsort((rj, sep, log_lr, -reliability, li))
        best = order[_first_occurrence_indices(li[order])]
        best.sort()
        return li[best], rj[best], sep[best], log_lr[best], reliability[best]
    order = np.lexsort((rj, li))
    return li[order], rj[order], sep[order], log_lr[order], reliability[order]


# HEALPix order of the footprints: cells of 3.4 arcmin, whose corners are at
# most _FOOTPRINT_CELL_ARCSEC from their centre.
_FOOTPRINT_ORDER = 10
_FOOTPRINT_CELL_ARCSEC = 216.0


def background_reach_arcsec(spec: MatchSpec, *, footprint: bool) -> float:
    """How far around a source a match reads the other catalogue, for its pairs and background.

    With ``footprint`` (a likelihood ratio) the density is that of whole
    footprint cells. The other magnitude terms learn the field's magnitude
    distribution, which the candidates alone do not show: they read as far.
    """
    radius = float(spec.radius_arcsec)
    if (
        footprint
        or spec.prior_columns
        or (spec.match_method == "macauff" and spec.macauff_magnitude_columns)
    ):
        cells = radius + 2.0 * _FOOTPRINT_CELL_ARCSEC
        return max(cells, _background_radius_arcsec(radius))
    if spec.diagnostics or spec.match_method in ("auf", "macauff"):
        return _background_radius_arcsec(radius)
    if spec.match_method in ("ml", "xgb"):
        return 2.0 * radius
    return radius


def in_whole_cells(
    ra: np.ndarray, dec: np.ndarray, regions: Sequence[tuple[float, float, float]]
) -> np.ndarray:
    """Rows whose footprint cell lies wholly in one of the cones (RA, Dec, radius in degrees).

    A cell cut by the edge of a download would count its area but not its rows.
    """
    import cdshealpix.nested as cds  # noqa: PLC0415

    keep = np.zeros(ra.size, dtype=bool)
    if not ra.size:
        return keep
    cells, inverse = np.unique(healpix(ra, dec, _FOOTPRINT_ORDER), return_inverse=True)
    lon, lat = cds.healpix_to_lonlat(cells.astype(np.uint64), _FOOTPRINT_ORDER)
    centres = _radec_to_xyz(lon.deg, lat.deg)
    whole = np.zeros(cells.size, dtype=bool)
    for ra0, dec0, radius in regions:
        cone = _radec_to_xyz(np.array([ra0]), np.array([dec0]))
        distance = _chord_to_arcsec(np.linalg.norm(centres - cone, axis=-1))
        whole |= distance + _FOOTPRINT_CELL_ARCSEC <= radius * 3600.0
    return whole[inverse]


def _footprint(catalogs, primary, secondary, radius_arcsec: float):
    """The sky ``secondary`` covers, as a torchsky ``MOC``, for its background density.

    The HEALPix cells that hold its rows, and those of the primary rows with one of its rows
    within ``radius_arcsec``. torchsky gives a primary row outside the footprint no
    counterpart, and a sparse catalogue's row can lie just across the border of a cell that
    holds none.
    """
    import torch  # noqa: PLC0415 - loads with torchsky

    moc = _torchsky.require("sphere", "the footprint of an association").MOC
    footprint = moc.from_lonlat(secondary.lon, secondary.lat, _FOOTPRINT_ORDER)
    outside = ~footprint.contains(primary.lon, primary.lat)
    if not outside.any():
        return footprint
    lon, lat = primary.lon[outside], primary.lat[outside]
    near = catalogs.match_within(lon, lat, secondary.lon, secondary.lat, radius_arcsec).left_index
    return moc.from_lonlat(
        torch.cat((secondary.lon, lon[near])),
        torch.cat((secondary.lat, lat[near])),
        _FOOTPRINT_ORDER,
    )


# Below this many sources (or candidate pairs), a fraction fitted to them is
# poorly constrained: a warning.
_FEW_SOURCES = 50

# Fewest finite values a photometric term is learnt from; below it the
# likelihood ratio stays positional (logged), as torchsky's EM needs a population.
_LR_MIN_VALUES = 10


# The range of any real magnitude; values beyond it are missing-value codes.
_MAGNITUDE_RANGE = (-30.0, 50.0)


def _magnitudes(frame: pl.DataFrame, column: str, name: str) -> np.ndarray:
    """``column`` as magnitudes, NaN where missing.

    Values outside :data:`_MAGNITUDE_RANGE` are codes for a missing
    measurement (99, -999): they count as missing (a warning). A column with
    mostly such values does not hold magnitudes, which is an error.
    """
    values = frame[column].cast(pl.Float64).to_numpy()
    finite = np.isfinite(values)
    low, high = _MAGNITUDE_RANGE
    odd = finite & ((values < low) | (values > high))
    n_odd, n_finite = int(odd.sum()), int(finite.sum())
    if 2 * n_odd > n_finite:
        raise InputError(
            f"'{column}' of '{name}' does not hold magnitudes: {n_odd} of its {n_finite} values "
            f"are outside {low:g} to {high:g}. Convert fluxes to magnitudes first.",
            source=name,
        )
    if n_odd:
        logger.warning(
            "'%s': %d of %d values of '%s' are outside %g to %g and count as missing.",
            name,
            n_odd,
            n_finite,
            column,
            low,
            high,
        )
        # A new array: the values can still be the caller's memory.
        values = np.where(odd, np.nan, values)
    return values


def _lr_photometric_term(
    catalogs,
    right: pl.DataFrame,
    magnitude_column: str | None,
    *,
    left: pl.DataFrame | None = None,
    color_column: str | None = None,
    label: str = "secondary",
    left_label: str = "primary",
):
    """The :class:`torchsky.catalogs.HistogramRatio` term of one secondary catalogue.

    The feature is the secondary's ``magnitude_column`` (Sutherland & Saunders
    right magnitudes: ``n`` is the footprint histogram, ``q`` is learnt by EM).
    With ``color_column`` it is the pair colour ``right[magnitude_column] -
    left[color_column]`` (for example W1 - G), whose counterpart and
    background distributions are both learnt from the candidate pairs.

    Returns ``None`` (and logs) when a column has fewer than
    :data:`_LR_MIN_VALUES` finite values: the likelihood ratio is then
    positional.
    """
    if magnitude_column is None:
        return None
    right_values = _magnitudes(right, magnitude_column, label)
    finite_right = right_values[np.isfinite(right_values)]
    if finite_right.size < _LR_MIN_VALUES:
        logger.warning(
            "'%s' of '%s' has fewer than %d values; its likelihood ratio uses positions only.",
            magnitude_column,
            label,
            _LR_MIN_VALUES,
        )
        return None
    if color_column is None:
        return catalogs.HistogramRatio.from_values(_ts_tensor(right_values))
    assert left is not None
    left_values = _magnitudes(left, color_column, left_label)
    finite_left = left_values[np.isfinite(left_values)]
    if finite_left.size < _LR_MIN_VALUES:
        logger.warning(
            "lr_primary_magnitude_column='%s' has fewer than %d finite values; the likelihood ratio "
            "of '%s' uses positions only.",
            color_column,
            _LR_MIN_VALUES,
            label,
        )
        return None
    return catalogs.HistogramRatio.from_values(
        _ts_tensor(right_values), left_values=_ts_tensor(left_values)
    )


# --------------------------------------------------------------------------- #
# match_method="ml" / "xgb": classifiers trained on the candidates' pseudo-labels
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


def _ml_classifier(match_method: str):
    """A fresh classifier for ``match_method``; both handle NaN features natively."""
    if match_method == "ml":
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise CrossMatchError(
                "match_method='ml' needs scikit-learn>=1.4: pip install 'xmatcher[ml]'"
            ) from exc
        return RandomForestClassifier(
            n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=1
        )
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise CrossMatchError(
            "match_method='xgb' needs xgboost>=2: pip install 'xmatcher[ml]'"
        ) from exc
    return XGBClassifier(n_estimators=100, max_depth=4, random_state=42, verbosity=0, n_jobs=1)


def _load_ml_model(path, match_method: str, features: list[str]):
    """The classifier saved at ``path`` for ``match_method`` with these features.

    A file that cannot be read, or was saved for another matcher or feature
    list, is an error.  The file is a pickle: load only files you trust.
    """
    try:
        import joblib

        artifact = joblib.load(str(path))
    except Exception as exc:
        raise CrossMatchError(f"Cannot use the {match_method} model at '{path}': {exc}") from exc
    if not isinstance(artifact, dict) or artifact.get("format") != _ML_MODEL_FORMAT:
        raise CrossMatchError(
            f"Cannot use the {match_method} model at '{path}': not an xmatcher model "
            f"({_ML_MODEL_FORMAT}); delete it to train a new one."
        )
    if artifact.get("match_method") != match_method or artifact.get("features") != features:
        raise CrossMatchError(
            f"The model at '{path}' was trained for match_method={artifact.get('match_method')!r} on "
            f"features {artifact.get('features')}; this match uses match_method={match_method!r} on "
            f"{features}."
        )
    return artifact["model"]


def _save_ml_model(path, model, match_method: str, features: list[str], spec: MatchSpec) -> None:
    """Write the classifier and what it was trained on, atomically."""
    import os
    from pathlib import Path

    import joblib

    from . import __version__

    target = Path(path)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    artifact = {
        "format": _ML_MODEL_FORMAT,
        "match_method": match_method,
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
        raise CrossMatchError(f"Cannot save the {match_method} model to '{target}': {exc}") from exc
    logger.info("%s model saved to '%s'.", match_method, target)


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

    ``match_method="ml"`` is a scikit-learn Random Forest, ``"xgb"`` XGBoost, on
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
    are an error.
    """
    from pathlib import Path

    if left_idx.size == 0:
        return left_idx, right_idx, seps, np.zeros(0, dtype=float)
    match_method = spec.match_method
    model_path = spec.ml_model_path if match_method == "ml" else spec.xgb_model_path
    features = _ml_feature_names(spec.ml_color_columns)
    classifier = _ml_classifier(match_method)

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
        model = _load_ml_model(model_path, match_method, features)
        scores = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
        logger.info("%s: scored %d candidates with '%s'.", match_method, left_idx.size, model_path)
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
        fold_of = np.empty(left.height, dtype=np.int64)
        fold_of[rng.permutation(primaries)] = np.arange(primaries.size) % _ML_FOLDS
        pair_fold = fold_of[left_idx]
        # Every fold's model needs a negative from the other folds, or a random one.
        trainable = primaries.size >= _ML_MIN_PRIMARIES and (
            X_neg.shape[0] > 0 or np.unique(pair_fold[y == 0]).size > 1
        )
        if not trainable:
            raise CrossMatchError(
                f"match_method={match_method!r} cannot train: {primaries.size} primaries with candidates "
                f"(at least {_ML_MIN_PRIMARIES} needed) and {int((y == 0).sum()) + X_neg.shape[0]} "
                "negatives. Match more sources, or load a trained model."
            )

        scores = np.empty(left_idx.size, dtype=float)
        for fold in range(_ML_FOLDS):
            held = pair_fold == fold
            if not held.any():
                continue
            model = _ml_classifier(match_method)
            model.fit(
                np.vstack([X[~held], X_neg]),
                np.concatenate([y[~held], np.zeros(X_neg.shape[0], int)]),
            )
            scores[held] = model.predict_proba(X[held])[:, 1]
        if model_path is not None:
            classifier.fit(
                np.vstack([X, X_neg]), np.concatenate([y, np.zeros(X_neg.shape[0], int)])
            )
            _save_ml_model(model_path, classifier, match_method, features, spec)
        logger.info(
            "%s: %d candidates of %d primaries, %d features, out-of-fold median score %.3f.",
            match_method,
            left_idx.size,
            primaries.size,
            len(features),
            float(np.median(scores)),
        )
    if spec.matches == "best":
        return _pick_best_per_primary(left_idx, right_idx, seps, scores)
    return left_idx, right_idx, seps, scores


# --------------------------------------------------------------------------- #
# Empirical counterpart probability (match_method="auf", and the positional term
# of match_method="macauff")
# --------------------------------------------------------------------------- #
def _background_radius_arcsec(radius: float) -> float:
    """Outer radius of the annulus ``[R, max(5 R, R + 10")]`` that measures the background."""
    return min(max(5.0 * radius, radius + 10.0), _MAX_RADIUS_ARCSEC)


# Combined 1-sigma magnitude difference of a true pair when the catalogues
# carry no ``<column>_err`` columns.
_DEFAULT_PHOT_SIGMA = 0.1

# Random pairs and bin width of the background magnitude-difference density.
_PHOT_BACKGROUND_PAIRS = 20_000

_PHOT_BACKGROUND_BIN = 0.1


def _true_fraction(observed: np.ndarray, background: np.ndarray) -> np.ndarray:
    """``(observed - background) / observed`` per bin, fitted non-increasing, in [0, 1].

    Adjacent bins that would increase are pooled (their counts are summed),
    before anything is clipped, so a fluctuation in one bin is balanced by
    its neighbours. An empty bin has no pairs to score but its expected
    background counts in the pool.
    """
    pools: list[tuple[float, float, int]] = []

    def fraction(pool: tuple[float, float, int]) -> float:
        n_obs, n_bg, _ = pool
        if n_obs > 0:
            return (n_obs - n_bg) / n_obs
        return -math.inf if n_bg > 0 else 0.0

    for n_obs, n_bg in zip(observed.tolist(), background.tolist(), strict=True):
        pools.append((n_obs, n_bg, 1))
        while len(pools) > 1 and fraction(pools[-2]) < fraction(pools[-1]):
            (o1, b1, k1), (o2, b2, k2) = pools[-2:]
            pools[-2:] = [(o1 + o2, b1 + b2, k1 + k2)]
    fitted = np.array([fraction(pool) for pool in pools])
    return np.clip(np.repeat(fitted, [size for *_, size in pools]), 0.0, 1.0)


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
    density falls with separation for any unimodal positional error;
    :func:`_true_fraction`), and each pair gets its bin's value.  ``n_bg`` is counted in the annulus
    ``[R, max(5 R, R + 10")]`` around every primary, so it follows the
    secondary's density inside the primary's footprint, plus one source: empty
    annuli do not make a chance pair impossible, and a probability of 1 would
    leave ``macauff`` deaf to the magnitudes.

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
    outer = _background_radius_arcsec(radius)
    annulus = int(search.count(l_ra, l_dec, outer).sum() - search.count(l_ra, l_dec, radius).sum())
    area = left.height * math.pi * (outer**2 - radius**2)
    n_bg = (annulus + 1.0) / area if area > 0 else 0.0

    n_bins = int(np.clip(np.sqrt(seps.size), 4, 40))
    edges = np.linspace(0.0, radius, n_bins + 1)
    observed, _ = np.histogram(np.minimum(seps, radius), bins=edges)
    background = left.height * n_bg * math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    if seps.size < _FEW_SOURCES:
        logger.warning(
            "match_method=%r measures the counterparts' separations from the data, and %d candidate "
            "pairs are too few for reliable probabilities.",
            spec.match_method,
            seps.size,
        )
    fitted = _true_fraction(observed, background)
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
    if spec.matches == "best":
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
    names: tuple[str, str],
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
    all_left = _magnitudes(left, column, names[0])
    all_right = _magnitudes(right, column, names[1])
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
    magnitude-difference likelihood ratio of each ``macauff_magnitude_columns``
    column (:func:`_phot_log_ratio`), computed in log space so a large
    magnitude mismatch is never neutralised by underflow.  Without
    magnitude columns it is ``auf_prob``.  A pair missing a magnitude has no evidence
    from that column.  Inspired by macauff (Wilson & Naylor 2018), with the
    empirical radial model of ``match_method="auf"``.
    """
    if left_idx.size == 0:
        return left_idx, right_idx, seps, np.zeros(0, dtype=float)
    auf_prob, n_bg = _compute_auf_probabilities(left, right, left_src, right_src, seps, spec)
    with np.errstate(divide="ignore"):
        log_odds = np.log(auf_prob) - np.log1p(-auf_prob)
    medians = []
    for column in spec.macauff_magnitude_columns:
        log_lr, missing = _phot_log_ratio(
            left, right, column, left_idx, right_idx, (left_src.name, right_src.name)
        )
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
    if spec.matches == "best":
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
    ratio of :func:`_phot_log_ratio` (the same term as ``match_method="macauff"``).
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
        term, missing_pairs = _phot_log_ratio(
            left, right, column, left_idx, right_idx, (left_src.name, right_src.name)
        )
        if missing_pairs:
            logger.info(
                "p_match: %d of %d pairs lack '%s' on a side; no evidence from it.",
                missing_pairs,
                left_idx.size,
                column,
            )
        log_lr = term if log_lr is None else log_lr + term
    return bayes.compute_p_match(seps, sig_l, sig_r, spec.radius_arcsec, log_lr)
