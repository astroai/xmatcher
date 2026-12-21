"""Pairwise Bayesian match probability (``p_match``).

The match hypothesis puts the offset in a 2-D isotropic Gaussian whose
per-axis variance is ``sigma_left^2 + sigma_right^2``; the background
hypothesis is a uniform density inside the search disc. Photometric
evidence enters as a log likelihood ratio per pair (see
``xmatcher.matchers._bayesian_qualify``). ``p_match`` uses equal prior odds
and is not calibrated for population prevalence or local source density.
Positional covariance is reduced to an isotropic per-axis sigma, so use
``skyellipse`` when covariance orientation matters. N-way association is
:func:`xmatcher.matchers.nway_associate` (torchsky).
"""

from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------------- #
# Positional log likelihoods
# --------------------------------------------------------------------------- #
def positional_log_likelihood(
    sep_arcsec: np.ndarray,
    sigma_left: np.ndarray,
    sigma_right: np.ndarray,
) -> np.ndarray:
    """Log ``p(sep | match)`` under a 2-D isotropic Gaussian.

    Both sigmas are equivalent isotropic per-axis errors in arcsec. The
    combined variance is
    ``sigma² = sigma_left² + sigma_right²`` (errors add in quadrature for
    independent 2-D Gaussians — see Budavári & Szalay 2008, eq. 16).

    The log-density of a 2-D isotropic Gaussian with variance σ² is
    ``-ψ²/(2σ²) - log(2π) - 2·log(σ)``.
    """
    sep = np.asarray(sep_arcsec, dtype=float)
    sig_l = np.asarray(sigma_left, dtype=float)
    sig_r = np.asarray(sigma_right, dtype=float)
    try:
        sep, sig_l, sig_r = np.broadcast_arrays(sep, sig_l, sig_r)
    except ValueError as exc:
        raise ValueError("separation and positional-error arrays must be broadcastable") from exc
    if not np.isfinite(sep).all() or (sep < 0.0).any():
        raise ValueError("separations must be finite and nonnegative")
    if (
        not np.isfinite(sig_l).all()
        or not np.isfinite(sig_r).all()
        or (sig_l < 0.0).any()
        or (sig_r < 0.0).any()
    ):
        raise ValueError("positional errors must be finite and nonnegative")
    # An exact zero measurement is allowed; retain a small explicit numerical
    # floor while rejecting corrupt negative or non-finite measurements.
    sigma_safe = np.maximum(np.hypot(sig_l, sig_r), 1e-6)
    return -0.5 * (sep / sigma_safe) ** 2 - np.log(2.0 * math.pi) - 2.0 * np.log(sigma_safe)


def background_log_likelihood(
    sep_arcsec: np.ndarray,
    radius_arcsec: float,
) -> np.ndarray:
    """Log ``p(sep | background)`` for a uniform-density disc of given radius."""
    radius = float(radius_arcsec)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("search radius must be finite and nonnegative")
    radius = max(radius, 1e-6)
    return np.full(
        np.asarray(sep_arcsec, dtype=float).shape,
        -math.log(math.pi * radius * radius),
        dtype=float,
    )


# --------------------------------------------------------------------------- #
# Bayes-factor aggregator
# --------------------------------------------------------------------------- #
def compute_p_match(
    sep_arcsec: np.ndarray,
    sigma_left: np.ndarray,
    sigma_right: np.ndarray,
    radius_arcsec: float,
    log_lr_photometry: np.ndarray | None = None,
) -> np.ndarray:
    """``p_match`` in [0, 1] per pair: the posterior of the match hypothesis.

    ``log(odds) = log p(sep | match) - log p(sep | background)
    + log_lr_photometry``, with equal prior odds. ``log_lr_photometry`` is the
    summed photometric log likelihood ratio of each pair (0 where a pair has
    no photometric evidence); ``None`` means positional only.
    """
    sep = np.asarray(sep_arcsec, dtype=float)
    if sep.size == 0:
        return np.zeros(0, dtype=float)
    log_odds = positional_log_likelihood(sep, sigma_left, sigma_right) - background_log_likelihood(
        sep, radius_arcsec
    )
    if log_lr_photometry is not None:
        log_odds = log_odds + np.asarray(log_lr_photometry, dtype=float)
    # logistic(log_odds) without overflow for large |log_odds|.
    return np.exp(-np.logaddexp(0.0, -log_odds))
