"""The one table of per-catalogue options (stdlib only, so the CLI imports it cheaply)."""

from __future__ import annotations

from collections.abc import Callable

# The per-catalogue options that describe a catalogue's columns and astrometry,
# with the caster ``--catalogue-option KEY=VALUE`` applies (``None``: not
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
