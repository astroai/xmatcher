"""Bayesian N-way association of three or more catalogues (torchsky's association).

:func:`nway_associate` scores every counterpart hypothesis of each primary
source with positions, positional covariances and the magnitude terms of
``prior_columns``; :func:`build_nway_frame` turns the result into one row per
hypothesis.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

import numpy as np
import polars as pl

from . import _torchsky
from .exceptions import CrossMatchError
from .positions import _pos_covariance, _pos_sigma_arcsec, _ts_tensor
from .results import LOG_LR_COLUMN, PMATCH_COLUMN, SEP_COLUMN, result_names
from .scoring import _footprint, _lr_photometric_term
from .sources import CatalogueSource

NWAY_BEST_COLUMN = "nway_best"
NWAY_P_ANY_COLUMN = "p_any"

# The N-way association enumerates hypotheses per primary; a global
# one-to-one assignment over them is not defined.
_NWAY_MATCHES = frozenset({"best", "all"})

# chi-square (2 dof) gate of the N-way association, as for match_method="likelihood-ratio".
_NWAY_GATE_PVALUE = 1e-4

# Memory torchsky's enumeration takes for one combination of counterparts, at
# its peak (measured with three to five catalogues).
_COMBINATION_BYTES = 1000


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
    catalogues it is the pairwise ``match_method="likelihood-ratio"`` likelihood ratio).
    ``best`` flags each primary's MAP hypothesis. ``p_any`` is per primary;
    ``completeness`` per catalogue (1 for the primary). ``sep_arcsec[h, c - 1]``
    is the separation of catalogue ``c``'s member from the primary (NaN when
    absent).
    """

    members: np.ndarray
    posterior: np.ndarray
    log_lr: np.ndarray
    best: np.ndarray
    p_any: np.ndarray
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
    # 1 micro-arcsecond keeps exact-position rows' covariances invertible, and
    # so does a correlation just short of 1 (a rounded one is often 1).
    floor_mas, largest_rho = 1e-3, 1.0 - 1e-9
    return catalogs.Catalog(
        lon=_ts_tensor(df[src.ra_column or "ra"].cast(pl.Float64).to_numpy()),
        lat=_ts_tensor(df[src.dec_column or "dec"].cast(pl.Float64).to_numpy()),
        epoch=2016.0,
        astrometry=catalogs.Astrometry.from_errors(
            _ts_tensor(np.maximum(sigma_e * 1000.0, floor_mas)),
            _ts_tensor(np.maximum(sigma_n * 1000.0, floor_mas)),
            _ts_tensor(np.clip(rho, -largest_rho, largest_rho)),
        ),
    )


def _candidate_counts(catalogs, primary, secondary, radius_arcsec: float) -> np.ndarray:
    """How many secondary rows pass the N-way chi-square gate, per primary row.

    The same test as torchsky's association gate (midpoint-frame offset,
    summed covariances, ``d^2 <= k^2`` and the radius ceiling).
    """
    import torch  # noqa: PLC0415 - loads with torchsky

    ts_assoc = _torchsky.require("catalogs.association", "N-way association")
    found = catalogs.match_within(
        primary.lon, primary.lat, secondary.lon, secondary.lat, float(radius_arcsec)
    )
    li, rj = found.left_index, found.right_index
    n0 = int(primary.lon.numel())
    if li.numel() == 0:
        return np.zeros(n0, dtype=np.int64)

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
    return torch.bincount(li[keep], minlength=n0).cpu().numpy()


def _check_combinations(candidates: list[np.ndarray]) -> None:
    """Stop before enumerating more combinations of counterparts than memory holds.

    A primary has one per choice of a candidate, or none, in every catalogue.
    """
    combinations = np.prod([counts + 1.0 for counts in candidates], axis=0)
    needed = float(combinations.sum()) * _COMBINATION_BYTES
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    if needed <= memory:
        return
    worst = int(combinations.argmax())
    raise CrossMatchError(
        f"N-way association: the sources have {combinations.sum():,.0f} combinations of "
        f"counterparts, which need about {needed / 1024**3:,.0f} GiB of memory; this computer "
        f"has {memory / 1024**3:,.0f} GiB. The most crowded source (row {worst} of the matched "
        f"rows of catalogue 1) has {', '.join(str(int(c[worst])) for c in candidates)} candidates "
        "in the other catalogues. Narrow radius_arcsec, or match one cone of the sky at a time."
    )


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
) -> NWayAssociation:
    """N-way association of ``frames[0]`` (primary) with the other catalogues.

    Wraps :func:`torchsky.catalogs.associate_many`: for each primary row, every
    combination of one gated counterpart (or none) per secondary catalogue is a
    hypothesis, weighted by the exact Gaussian likelihood that all present
    positions share one true position (Budavari & Szalay 2008, full
    covariances), each catalogue's completeness and background density, and the
    photometric terms. Candidates pass a chi-square gate (p = 1e-4) and the
    ``radius_arcsec`` ceiling. A secondary row is the counterpart of at most one
    primary (Bethe posteriors).

    Photometric terms (one tuple of ``HistogramRatio`` per secondary, as for
    two catalogues): ``magnitude_columns[c - 1]`` is secondary ``c``'s
    magnitude column (``None`` for none); with ``color_column`` the term is
    the pair colour against that primary column. Each name in
    ``same_band_columns`` adds a pair-colour term ``secondary[col] -
    primary[col]`` (the same band measured twice). ``completeness`` fixes
    every secondary's completeness (``lr_counterpart_fraction``); ``None`` fits it by EM.
    Every hypothesis is enumerated: more than memory holds is an error.
    """
    n_cats = len(frames)
    if n_cats < 2 or len(sources) != n_cats:
        raise CrossMatchError("N-way association needs a primary and at least one other catalogue")
    mags = list(magnitude_columns) if magnitude_columns is not None else [None] * (n_cats - 1)
    if len(mags) != n_cats - 1:
        raise CrossMatchError("magnitude_columns needs one entry per secondary catalogue")
    catalogs = _torchsky.require("catalogs", "N-way association")
    n0 = frames[0].height
    all_cats = [
        _nway_catalog(catalogs, frame, src) if frame.height and n0 else None
        for frame, src in zip(frames, sources, strict=True)
    ]
    candidates = {
        c: _candidate_counts(catalogs, all_cats[0], all_cats[c], float(radius_arcsec))
        for c in range(1, n_cats)
        if all_cats[c] is not None
    }
    # associate_many needs at least one candidate per catalogue.
    active = [c for c, counts in candidates.items() if counts.any()]
    if n0 == 0 or not active:
        members = np.full((n0, n_cats), -1, dtype=np.int64)
        members[:, 0] = np.arange(n0)
        return NWayAssociation(
            members=members,
            posterior=np.ones(n0),
            log_lr=np.zeros(n0),
            best=np.ones(n0, dtype=bool),
            p_any=np.zeros(n0),
            completeness=[1.0] + [0.0] * (n_cats - 1),
            sep_arcsec=np.full((n0, n_cats - 1), np.nan),
        )
    _check_combinations([candidates[c] for c in active])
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
                left_label=sources[0].name,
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
                    left_label=sources[0].name,
                )
            )
        terms.append(tuple(term for term in found if term is not None))
    if completeness is None:
        comp: list[float] | str = "em"
    else:
        q = min(max(float(completeness), 1e-9), 1.0 - 1e-9)
        comp = [q] * len(active)
    with _torchsky.association_errors():
        res = catalogs.associate_many(
            cats,
            gate_pvalue=_NWAY_GATE_PVALUE,
            max_radius_arcsec=float(radius_arcsec),
            completeness=comp,
            footprints=[
                None,
                *(_footprint(catalogs, cats[0], cat, float(radius_arcsec)) for cat in cats[1:]),
            ],
            terms=terms if any(terms) else None,
            # Every combination: beyond its budget torchsky returns only the most
            # probable ones.
            budget=2**62,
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
    return NWayAssociation(
        members=members,
        posterior=np.clip(res.posterior.detach().cpu().numpy(), 0.0, 1.0),
        log_lr=log_lr,
        best=best,
        p_any=np.clip(res.p_any.detach().cpu().numpy(), 0.0, 1.0),
        completeness=full_comp,
        sep_arcsec=sep,
    )


def with_row_numbers(
    assoc: NWayAssociation, rows: list[np.ndarray], n_primary: int
) -> NWayAssociation:
    """``assoc`` of some rows of each catalogue, in the catalogues' own row numbers.

    ``rows[c]`` holds the row number of each associated row of catalogue
    ``c``, and ``n_primary`` counts the primary's rows: those that were not
    associated get a NaN ``p_any``.
    """
    members = np.column_stack(
        [
            np.where(index >= 0, numbers[index] if numbers.size else -1, -1)
            for index, numbers in zip(assoc.members.T, rows, strict=True)
        ]
    )
    p_any = np.full(n_primary, np.nan)
    p_any[rows[0]] = assoc.p_any
    return replace(assoc, members=members, p_any=p_any)


def build_nway_frame(
    frames: list[pl.DataFrame],
    assoc: NWayAssociation,
    *,
    matches: str = "all",
    keep_unmatched: bool = False,
    score_column: str = PMATCH_COLUMN,
) -> pl.DataFrame:
    """One row per hypothesis that has at least one counterpart.

    ``matches="all"`` keeps every enumerated hypothesis, ``"best"`` only each
    primary's MAP hypothesis. ``keep_unmatched`` adds one row (null
    secondaries and scores) for each primary without such a row. Rows are
    ordered by primary, then by decreasing posterior.

    Columns: every catalogue's columns (collisions take ``_2``, ``_3``, ...
    suffixes; absent members are null), ``sep_arcsec_<k>`` for catalogue
    ``k >= 2``, ``score_column`` (the hypothesis posterior), ``log_lr``,
    ``p_any`` (the primary has any counterpart) and ``nway_best``.
    """
    if matches not in _NWAY_MATCHES:
        raise CrossMatchError(
            f"matches must be one of {sorted(_NWAY_MATCHES)} for N-way association, got {matches!r}"
        )
    n_cats = len(frames)
    mem = assoc.members
    keep = (mem[:, 1:] >= 0).any(axis=1)
    if matches == "best":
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
    added = [f"{SEP_COLUMN}_{c + 1}" for c in range(1, n_cats)]
    added += [score_column, LOG_LR_COLUMN, NWAY_P_ANY_COLUMN, NWAY_BEST_COLUMN]
    names, _ = result_names(frames[0].columns, [], added)
    seen_columns: set[str] = set(added)
    for i, frame in enumerate(frames):
        indexed = frame.with_row_index(row_key).with_columns(pl.col(row_key).cast(pl.Int64))
        part = (
            pl.DataFrame({row_key: rows[:, i]}, schema={row_key: pl.Int64})
            .join(indexed, on=row_key, how="left", maintain_order="left")
            .drop(row_key)
        )
        if i:
            _, names = result_names(seen_columns, part.columns, (), f"_{i + 1}")
        part = part.rename(names)
        seen_columns.update(part.columns)
        parts.append(part)
    result = parts[0].hstack([s for part in parts[1:] for s in part.get_columns()])
    extra_columns = [
        pl.Series(name, sep[:, i], dtype=pl.Float64).fill_nan(None)
        for i, name in enumerate(added[: n_cats - 1])
    ]
    extra_columns += [
        pl.Series(score_column, post, dtype=pl.Float64).fill_nan(None),
        pl.Series(LOG_LR_COLUMN, lr, dtype=pl.Float64).fill_nan(None),
        pl.Series(NWAY_P_ANY_COLUMN, p_any, dtype=pl.Float64).fill_nan(None),
        pl.Series(NWAY_BEST_COLUMN, best, dtype=pl.Boolean),
    ]
    return result.with_columns(extra_columns)
