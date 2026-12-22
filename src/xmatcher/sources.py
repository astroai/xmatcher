"""Uniform catalogue-source abstraction.

A :class:`CatalogueSource` describes *where* a catalogue comes from (a local
file/frame, a TAP service, the CDS XMatch service, or a HATS catalogue) together
with the metadata needed to match it (coordinate / id / error columns, epoch).

Local sources can produce a :class:`polars.LazyFrame` directly; remote sources
are materialised by the relevant backend (TAP/CDS/HATS) during execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from . import io_utils
from .exceptions import CrossMatchError, OptionError

#: URL schemes naming a remote HATS tree the mirror can read.
REMOTE_HATS_SCHEMES = ("http://", "https://", "vos:", "s3://", "hf://")


def is_remote_hats_uri(text: object) -> bool:
    """True for an HTTP(S), VOSpace, S3, or Hugging Face remote HATS tree."""
    return isinstance(text, str) and text.startswith(REMOTE_HATS_SCHEMES)


_POSITION_ERROR_UNIT_TO_ARCSEC = {
    "arcsec": 1.0,
    "mas": 1e-3,
    "deg": 3600.0,
    "arcmin": 60.0,
}


def position_error_to_arcsec_factor(units: object) -> float:
    """Return the conversion factor for supported positional-error units."""
    if units is None:
        unit = "arcsec"
    elif isinstance(units, str):
        unit = units.strip().lower()
    else:
        unit = ""
    try:
        return _POSITION_ERROR_UNIT_TO_ARCSEC[unit]
    except KeyError as exc:
        raise CrossMatchError(
            f"Unsupported positional-error unit {units!r}; use arcsec, mas, arcmin, or deg."
        ) from exc


ASTROMETRIC_COVARIANCE_KEYS = (
    "ra_error",
    "dec_error",
    "parallax_error",
    "pmra_error",
    "pmdec_error",
    "ra_dec_corr",
    "ra_parallax_corr",
    "ra_pmra_corr",
    "ra_pmdec_corr",
    "dec_parallax_corr",
    "dec_pmra_corr",
    "dec_pmdec_corr",
    "parallax_pmra_corr",
    "parallax_pmdec_corr",
    "pmra_pmdec_corr",
)


@dataclass
class CatalogueSource:
    name: str
    is_local: bool
    ra_column: str | None = None
    dec_column: str | None = None
    id_column: str | None = None

    # Positional error metadata (for scaled-positional-errors / error-ellipse).
    ra_err_column: str | None = None
    dec_err_column: str | None = None
    corr_column: str | None = None
    astrometric_covariance_columns: dict[str, str] | None = None
    pos_err_units: str = "arcsec"
    default_pos_error_arcsec: float | None = None

    # Epoch / proper-motion metadata.
    epoch: float | None = None
    epoch_column: str | None = None
    pm_ra_column: str | None = None
    pm_dec_column: str | None = None
    parallax_column: str | None = None
    radial_velocity_column: str | None = None
    frame: str = "icrs"

    # Remote access metadata.
    access_method: str | None = None  # None | "tap" | "cds_xmatch" | "hats"
    archive: str | None = None
    access_identifier: str | None = None
    tap_url: str | None = None
    default_columns: list[str] | None = None

    # Mirror location inside the xmatcher cache root (set by ensure_mirrored).
    hats_cache_rel: str | None = None

    # Cache root that actually holds the mirrored copy at ``hats_cache_rel``
    # (a replica root when the primary copy is gone; set by _mirrored_source).
    hats_cache_root: str | None = None

    # Alternate endpoints for the same data (mirror archives / mirrored
    # copies other data centres keep).  Entries are resolved CatalogueSource
    # objects (same-schema copies in xmatcher.yaml) or raw http(s)/vos: HATS
    # URLs for remote-HATS sources.  Used by the sync failover walk.
    fallbacks: list[str | CatalogueSource] = field(default_factory=list)

    # Local payload (exactly one is set for local sources).
    path: Path | None = None
    _frame: pl.LazyFrame | None = field(default=None, repr=False)

    # Explicit upstream release/measurement metadata. Append fields to preserve
    # existing positional constructors; never infer survey conventions.
    release_namespace: str | None = None
    release_metadata: dict[str, Any] = field(default_factory=dict)
    photometry: list[dict[str, Any]] = field(default_factory=list)
    property_evidence: list[dict[str, Any]] = field(default_factory=list)

    # Equivalent read-only copies (catalogue ``local_paths``) and the pins a
    # copy must match (``hats_nrows`` / ``obs_collection`` in the entry).
    local_paths: list[str] = field(default_factory=list)
    expected_hats_nrows: int | None = None
    expected_obs_collection: str | None = None
    # Set when the source is served in place from a read-only copy
    # ("community" or "local_paths"); such a tree is never written.
    read_only_origin: str | None = None

    # The same release at other archives, by registry name or table identifier
    # (their columns have their own names): the error names them when this
    # archive cannot be reached.
    also_at: list[str] = field(default_factory=list)

    # The units an in-memory table declares for its columns.
    column_units: dict[str, str] = field(default_factory=dict, repr=False)

    # The configuration's ``cache:`` block: where mirrored copies are.
    cache_config: dict[str, Any] = field(default_factory=dict, repr=False)

    # What ``epoch_column`` holds: "jyear" (Julian years), "jd" (Julian Dates)
    # or "mjd" (Modified Julian Dates).  ``epoch`` is always a Julian year.
    epoch_unit: str = "jyear"
    # Where the positions are referred to: "barycentric" (catalogue
    # convention) or "earth" (seen from the Earth at each row's epoch, so a
    # nearby star carries its annual parallax; e.g. 2MASS).
    observer: str = "barycentric"

    def __post_init__(self) -> None:
        for what, one, two, advice in (
            (
                "Positional errors",
                "ra_err_column",
                "dec_err_column",
                "; when one column holds the error of either axis, name it for both",
            ),
            ("Proper motions", "pm_ra_column", "pm_dec_column", ""),
        ):
            given, other = (one, two) if getattr(self, one) else (two, one)
            if getattr(self, given) and not getattr(self, other):
                raise OptionError(
                    f"'{self.name}' has {given}='{getattr(self, given)}' but no {other}. "
                    f"{what} need both{advice}."
                )

    def lazy(self) -> pl.LazyFrame:
        """Return the catalogue as a LazyFrame (local sources only)."""
        if self._frame is not None:
            return self._frame
        if self.path is not None:
            frame = io_utils.scan_frame(self.path)
            if io_utils.is_fits(self.path):
                self._frame = frame  # a FITS table is read whole: once is enough
            return frame
        raise ValueError(f"Source '{self.name}' is not local; cannot produce a frame directly.")

    def schema(self) -> pl.Schema:
        """The columns and types of a local table; of a FITS file, from its header."""
        if self._frame is None and self.path is not None and io_utils.is_fits(self.path):
            arrow, _ = io_utils.read_fits_batches(self.path, mask_invalid=True)
            return pl.DataFrame(arrow.empty_table()).schema
        return self.lazy().collect_schema()

    def with_frame(self, frame: pl.LazyFrame) -> CatalogueSource:
        """Return a copy of this source backed by an in-memory frame (post-download)."""
        import copy

        clone = copy.copy(self)
        clone._frame = frame
        clone.path = None
        clone.is_local = True
        return clone

    def columns(self) -> list[str]:
        if self.is_local:
            return self.schema().names()
        return list(self.default_columns or [])
