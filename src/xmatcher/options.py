"""The names of the match options, for Python and the command line alike.

Standard library only, so that the command line imports it cheaply.
"""

from __future__ import annotations

from collections.abc import Callable

#: ``match_method``: the criterion that accepts and ranks counterparts.
MATCH_METHODS = (
    "angular-separation",
    "scaled-positional-errors",
    "error-ellipse",
    "likelihood-ratio",
    "ml",
    "xgb",
    "auf",
    "macauff",
)
#: ``engine``: what searches the candidates; ``auto`` is ``fast``.
ENGINES = ("auto", "fast", "torchsky", "astropy", "stilts", "ray", "ray-union", "ray-anchor")
#: ``matches``: the pairs kept per source.
MATCHES = ("best", "all", "unique", "mutual")
#: ``keep_rows``: the rows of the result.
KEEP_ROWS = (
    "matched",
    "all-sources",
    "all-from-1",
    "all-from-2",
    "unmatched-1",
    "unmatched-2",
)

# The per-catalogue options that describe a catalogue's columns and astrometry,
# with the caster the CLI's ``--<key>-<n> VALUE`` applies (``None``: not
# settable from the command line).  This one table drives the ``<key>_<n>``
# keyword parameters, :class:`~xmatcher.request.SideOverrides`, the resolver
# overrides and the CLI; a test keeps ``SideOverrides`` in step with it.
SIDE_SOURCE_OPTIONS: dict[str, Callable[[str], object] | None] = {
    "ra_column": str,
    "dec_column": str,
    "id_column": str,
    "frame": str,
    "ra_err_column": str,
    "dec_err_column": str,
    "corr_column": str,
    "astrometric_covariance_columns": None,
    "pos_err_units": str,
    "default_pos_error_arcsec": float,
    "epoch": float,
    "epoch_column": str,
    "epoch_unit": str,
    "observer": str,
    "pm_ra_column": str,
    "pm_dec_column": str,
    "parallax_column": str,
    "radial_velocity_column": str,
}
