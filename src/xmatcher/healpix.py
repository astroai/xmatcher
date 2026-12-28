"""The HEALPix rule of every HATS tree xmatcher writes, repairs or checks.

HATS and LSDB compute the ``_healpix_29`` spatial index with cdshealpix
(``cdshealpix.nested.lonlat_to_healpix`` at order 29). A point on a cell
edge or vertex (``(0°, 0°)``, ``(90°, 0°)``, ``(45°, 0°)``, ...) has to fall
into the same cell whichever tool computes it, so the converter, the mirror
and ray-union writers, the surgical repair and the ``qa-hats`` check all take
their indices from :func:`healpix29`, and the partition of a row at order
``k`` from :func:`healpix`, the order-29 index shifted down. cdshealpix is
hierarchical (an order-``k`` cell is the order-29 index ``>> 2·(29-k)``), so
a row's ``_healpix_29`` and its ``Npix`` always agree.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

#: Name of the HATS spatial index column.
HEALPIX29 = "_healpix_29"
#: Order of the spatial index.
ORDER29 = 29


def healpix29(ra_deg: ArrayLike, dec_deg: ArrayLike, *, label: str = "coordinates") -> np.ndarray:
    """Order-29 NESTED HEALPix indices (``int64``) of RA/Dec in degrees.

    Raises :class:`~xmatcher.exceptions.CrossMatchError` when a coordinate is
    not finite or a declination lies outside ``[-90, 90]``: cdshealpix would
    panic on it. ``label`` names the rows in that message.
    """
    import cdshealpix  # noqa: PLC0415
    from astropy.coordinates import Latitude, Longitude  # noqa: PLC0415

    from .astro_utils import require_finite_coordinates  # noqa: PLC0415

    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    if ra.size == 0:
        return np.empty(0, dtype=np.int64)
    require_finite_coordinates(ra, dec, label=label)
    cells = cdshealpix.nested.lonlat_to_healpix(
        Longitude(ra, unit="deg"), Latitude(dec, unit="deg"), ORDER29
    )
    return np.asarray(cells, dtype=np.int64)


def ring_to_nested(orders: Sequence[int], pixels: Sequence[int]) -> list[int]:
    """The NESTED numbers of RING ``pixels``, each at its own order."""
    import cdshealpix  # noqa: PLC0415

    ring = np.asarray(pixels, dtype=np.uint64)
    at = np.asarray(orders, dtype=np.int64)
    nested = np.empty(len(ring), dtype=np.int64)
    for order in np.unique(at):
        here = at == order
        nested[here] = cdshealpix.from_ring(ring[here], int(order))
    return [int(pix) for pix in nested]


def wrapped_ra(ra_deg: np.ndarray) -> np.ndarray:
    """Right ascensions in [0, 360), as HATS stores them; those already there are unchanged."""
    outside = (ra_deg < 0.0) | (ra_deg >= 360.0)
    if not outside.any():
        return ra_deg
    wrapped = np.mod(ra_deg, 360.0).astype(ra_deg.dtype)
    # A small negative angle rounds to 360.
    return np.where(outside, np.where(wrapped >= 360.0, 0, wrapped), ra_deg).astype(ra_deg.dtype)


def healpix(
    ra_deg: ArrayLike, dec_deg: ArrayLike, order: int, *, label: str = "coordinates"
) -> np.ndarray:
    """Order-``order`` NESTED HEALPix cells (``int64``) of RA/Dec in degrees."""
    if not 0 <= int(order) <= ORDER29:
        raise ValueError(f"HEALPix order must lie in [0, {ORDER29}], not {order}")
    return healpix29(ra_deg, dec_deg, label=label) >> (2 * (ORDER29 - int(order)))


__all__ = ["HEALPIX29", "ORDER29", "healpix", "healpix29", "ring_to_nested", "wrapped_ra"]
