"""6-Layer streaming Per-HATS QA validator (``xmatcher qa-hats``).

Validates any local HATS v0/v1.0 catalogue in bounded memory (<4 GiB RAM even
on 10.56B-row surveys like PS1) and emits structured JSON (``qa_report.json``)
plus a human-readable Markdown summary (``QA_REPORT.md``).

Layers
------
1. **Structure & interop**: ``hats.properties`` / ``properties``, ``NESTED``
   ordering, 1:1 ``partition_info`` vs Parquet files (zero overlaps/orphans;
   every ``Dir``, ``Nfiles``, ``count``, ``file_size`` and ``file_loc``
   field checked against the files; every partition index present agreeing
   with the others), uniform Parquet schema across *all* partitions
   (explicitly flagging string-typed photometric columns such as
   J-PLUS/J-PAS), exact ``sum(rows) == hats_nrows``, and live open tests with
   Polars, xmatcher, hats and LSDB (when installed); a reader error fails.
2. **Coordinates, HEALPix & footprint**: zero NaN/Inf RA/Dec, strict
   ``[0, 360)`` / ``[-90, 90]`` bounds (distinguishing RA-wrap edge cases),
   bit-exact ``_healpix_29`` vs ``cdshealpix`` ``ang2pix``, zero
   out-of-partition points, MOC sky fraction, and observed Dec/RA range.
3. **Native key uniqueness**: non-null, non-empty, unique single or composite
   native IDs (exact per-partition + bounded-memory cross-partition check,
   which warns when it has to sample).
4. **Astrometry, epochs & PM-sign physics**: epoch range (``1990-2030``) and
   sentinel detection (``0``, ``-999``, ``99.9``), positional error quantiles
   and extreme-tail rates (``> 10"``), 2x2 / 5x5 covariance positive-definite
   check, and (with ``--gaia-ref``) high-PM (default ``mu > 50 mas/yr``)
   epoch propagation sign verification.
5. **Photometry, units, morphology & colour-locus**: per-band finite fraction,
   streaming quantiles (min/p01/p50/p99/max), sentinel audit (``-99``, ``99``,
   ``-999``, errors ``<= 0``, ivars ``< 0``; an ivar of ``0`` is the usual
   "no measurement" and is only counted), optional ``--ps1-ndet-audit``
   (``nDetections`` / ``nStackDetections`` finite-photometry matrix), and
   (with ``--gaia-ref``) bright-star (default ``15 < G < 18``) colour-locus
   median/MAD sanity check, Gaia moved to each row's epoch.
6. **End-user usability & ACL**: a 60" cone search through the partition
   index (the partitions the cone overlaps, neighbours included, must return
   the row at its centre), column projection smoke test, and POSIX mode/ACL
   check of every directory and file of the tree (``public`` -> ``o+rX``;
   ``private`` -> ``o-rwx``).

``QAConfig.column_kinds`` says what a column is (:data:`COLUMN_KINDS`) where
its name does not, and ``QAConfig.gaia_checks`` (:class:`GaiaChecks`) holds the
thresholds of the Gaia checks.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import resource
import stat
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .community import PROPERTIES_NAMES, read_properties
from .exceptions import CrossMatchError
from .hats_export import scan_hats
from .hats_native import list_hats_pixels
from .hats_properties import properties_epoch
from .healpix import HEALPIX29, ORDER29, healpix29
from .io_utils import is_hats_dir
from .storage import assert_writable

logger = logging.getLogger(__name__)

# Batch & reservoir bounds keep peak memory well under 4 GiB even on 10B+ rows.
_BATCH_SIZE = 262_144
_RESERVOIR_SIZE = 100_000
_MAX_CROSS_PART_HASHES = 4_000_000
#: Detail entries kept in a report list; the counts are always exact.
_MAX_LISTED = 20
_MAS_TO_RAD = math.pi / (180.0 * 3600.0 * 1000.0)
_RAD_TO_ARCSEC = 180.0 * 3600.0 / math.pi

_SENTINEL_VALUES = (-9999.0, -999.0, -99.0, 99.0, 99.9, 999.0, 999.9, 9999.0)
_EPOCH_SENTINELS = (0.0, -999.0, -9999.0, 99.0, 99.9, 999.0, 999.9, 9999.0)

_DEFAULT_ID_CANDIDATES = (
    "source_id",
    "objID",
    "object_id",
    "COADD_OBJECT_ID",
    "objid",
    "sourceid",
    "source_name",
    "designation",
    "id",
    "ID",
)

_DEFAULT_EPOCH_CANDIDATES = (
    "ref_epoch",
    "REF_EPOCH",
    "epochMean",
    "MeanObsMJD",
    "mean_epoch",
    "Epoch",
    "MJD",
    "mjd",
)

_DEFAULT_ERR_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("ra_error", "dec_error", "mas"),
    ("raMeanErr", "decMeanErr", "arcsec"),
    ("sigra", "sigdec", "arcsec"),
    ("e_RA_ICRS", "e_DE_ICRS", "arcsec"),
    ("e_raj2000", "e_dej2000", "mas"),
    ("RA_IVAR", "DEC_IVAR", "ivar_deg2"),
)

_GAIA_5D_ERRORS = (
    "ra_error",
    "dec_error",
    "parallax_error",
    "pmra_error",
    "pmdec_error",
)
_GAIA_5D_CORRS: tuple[tuple[int, int, str], ...] = (
    (0, 1, "ra_dec_corr"),
    (0, 2, "ra_parallax_corr"),
    (0, 3, "ra_pmra_corr"),
    (0, 4, "ra_pmdec_corr"),
    (1, 2, "dec_parallax_corr"),
    (1, 3, "dec_pmra_corr"),
    (1, 4, "dec_pmdec_corr"),
    (2, 3, "parallax_pmra_corr"),
    (2, 4, "parallax_pmdec_corr"),
    (3, 4, "pmra_pmdec_corr"),
)

_MORPH_CANDIDATES = (
    "class_star",
    "CLASS_STAR",
    "TYPE",
    "mergedclass",
    "EXT_MASH",
    "EXT_XGB",
    "pStar",
    "point_like_prob",
    "base_ClassificationExtendedness_value",
    "ruwe",
)

# Regexes to recognise photometric & error/ivar columns when not explicitly passed.
_PHOT_NAME_RE = re.compile(
    r"(?:^|_)(?:mag|flux|phot|psfmag|kronmag|apermag|cmodel|w[1-4]mpro|"
    # a band letter and m or mag must end the name or a part of it (j_m, Gmag,
    # j_m_ext, Vmag1), not start a longer word (VizieR's r_Mg1, a reference column)
    r"[ugrizvyjhk]_?m(?:ag)?(?=$|_|\d)|[ugrizvyjhk]_psf|[ugrizvyjhk]_auto|fuv_mag|nuv_mag)"
    r"|(?:mag|flux)(?:$|_)",
    re.IGNORECASE,
)
_PHOT_EXCLUDE_RE = re.compile(
    r"(?:flag|qual|sys|mask|nobs|n_obs|nb_transits|nb_stat_transits|npt|std|min|max|"
    r"over_error|snr|chi|bit|status|type|class|prob|origin|filter|name|id|err|sig|ivar|"
    r"difference|diff|z_phot|image|mjd|epoch|cov|radius|weight|chisq)",
    re.IGNORECASE,
)
_PS1_MAG_COL_RE = re.compile(r"^[grizy]Mean(?:PSF|Kron|Ap)Mag$")
_ERR_NAME_RE = re.compile(r"(?:err|sig|ivar)", re.IGNORECASE)
_ERR_EXCLUDE_RE = re.compile(r"(?:over_error)", re.IGNORECASE)
#: Words that mark a photometric quantity; a word ending in ``mag`` (``gmag``) does too.
_PHOT_TOKENS = ("flux", "fluxerr", "magerr", "cmodel")
#: Words of a column name that mark descriptive text (``MAG_NAME``, ``FLUX_UNIT``,
#: ``PHOT_ID``, ``MAG_BAND``), never a number stored as text.
_TEXT_TOKENS = ("name", "id", "type", "band", "filter", "comment", "note", "unit", "desc")
_STRING_PHOT_ALLOW_TOKENS = ("flag", "qual", "sys", *_TEXT_TOKENS)


def _name_tokens(name: str) -> list[str]:
    """Lower-case words of a column name, split at non-letters and camelCase humps.

    ``FLUX_IVAR_G`` and ``psfFluxIvar`` both hold the word ``ivar``;
    ``DERIVATIVE`` does not.
    """
    return [t.lower() for t in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]


def _is_ivar(name: str) -> bool:
    """True when ``name`` is an inverse variance (the word ``ivar``)."""
    return "ivar" in _name_tokens(name)


def _is_string_photometry(name: str) -> bool:
    """True when a string column named ``name`` looks like photometry stored as text.

    Layer 1 flags these columns, and ``repair_string_photometry_tree`` casts them.
    """
    tokens = _name_tokens(name)
    phot = "class_star" in name.lower() or any(
        t.endswith("mag") or t in _PHOT_TOKENS for t in tokens
    )
    return phot and not any(t.startswith(_STRING_PHOT_ALLOW_TOKENS) for t in tokens)


def _is_mag_column(name: str) -> bool:
    """True when ``name`` looks like a magnitude band rather than a linear flux/count/stat."""
    low = name.lower()
    if "flux" in low:
        return False
    return not bool(_PHOT_EXCLUDE_RE.search(name))


def _is_arrow_string_or_binary(dtype: pa.DataType) -> bool:
    return bool(
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or pa.types.is_binary(dtype)
        or pa.types.is_large_binary(dtype)
        or getattr(pa.types, "is_string_view", lambda _t: False)(dtype)
    )


def _is_arrow_numeric(dtype: pa.DataType) -> bool:
    return bool(pa.types.is_integer(dtype) or pa.types.is_floating(dtype))


def _worst_verdict(*verdicts: str) -> str:
    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    best = "PASS"
    for v in verdicts:
        if rank.get(v, 0) > rank[best]:
            best = v
    return best


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    divisor = (1024.0 * 1024.0) if os.uname().sysname == "Darwin" else 1024.0
    return round(usage / divisor, 2)


class _ReservoirStats:
    """Bounded-memory streaming numeric summary + reservoir quantile estimator."""

    def __init__(self, cap: int = _RESERVOIR_SIZE, seed: int = 42) -> None:
        self.cap = cap
        self._rng = np.random.default_rng(seed)
        self.total: int = 0
        self.finite: int = 0
        self.non_finite: int = 0
        self.le_zero: int = 0
        self.zero: int = 0
        self.gt_threshold: int = 0
        self.sentinels: dict[str, int] = {}
        self.min_val: float | None = None
        self.max_val: float | None = None
        self._buf = np.empty(cap, dtype=np.float64)
        self._filled: int = 0

    def update(
        self,
        arr: np.ndarray,
        *,
        sentinels: tuple[float, ...] = (),
        gt_threshold: float | None = None,
        count_le_zero: bool = False,
    ) -> None:
        n = int(arr.size)
        if n == 0:
            return
        self.total += n
        fin_mask = np.isfinite(arr)
        fin = arr[fin_mask]
        nf = int(fin.size)
        self.finite += nf
        self.non_finite += n - nf
        if nf == 0:
            return
        cmin = float(np.min(fin))
        cmax = float(np.max(fin))
        self.min_val = cmin if self.min_val is None else min(self.min_val, cmin)
        self.max_val = cmax if self.max_val is None else max(self.max_val, cmax)
        if count_le_zero:
            self.le_zero += int(np.sum(fin <= 0.0))
            self.zero += int(np.sum(fin == 0.0))
        if gt_threshold is not None:
            self.gt_threshold += int(np.sum(fin > gt_threshold))
        for s in sentinels:
            cnt = int(np.sum(np.isclose(fin, s, rtol=0.0, atol=1e-6)))
            if cnt > 0:
                key = f"{s:g}"
                self.sentinels[key] = self.sentinels.get(key, 0) + cnt

        # Vectorised reservoir update (Algorithm R-style batch fill/replace).
        if self._filled < self.cap:
            take = min(nf, self.cap - self._filled)
            self._buf[self._filled : self._filled + take] = fin[:take]
            self._filled += take
            if take < nf:
                self._replace_batch(fin[take:], self.finite - (nf - take))
        else:
            self._replace_batch(fin, self.finite - nf)

    def _replace_batch(self, vals: np.ndarray, seen_before: int) -> None:
        m = int(vals.size)
        if m == 0:
            return
        idx = np.arange(seen_before, seen_before + m, dtype=np.int64)
        # Keep each element i with probability cap / (i + 1).
        probs = self.cap / (idx.astype(np.float64) + 1.0)
        keep = self._rng.random(m) < probs
        n_keep = int(np.sum(keep))
        if n_keep == 0:
            return
        slots = self._rng.integers(0, self.cap, size=n_keep)
        self._buf[slots] = vals[keep]

    def summary(self) -> dict[str, Any]:
        finite_frac = (self.finite / self.total) if self.total > 0 else 0.0
        out: dict[str, Any] = {
            "total": self.total,
            "finite": self.finite,
            "non_finite": self.non_finite,
            "finite_fraction": round(finite_frac, 6),
            "min": self.min_val,
            "max": self.max_val,
        }
        if self._filled > 0:
            sample = self._buf[: self._filled]
            p01, p50, p99 = np.percentile(sample, [1.0, 50.0, 99.0])
            out["p01"] = float(p01)
            out["p50"] = float(p50)
            out["p99"] = float(p99)
        else:
            out["p01"] = None
            out["p50"] = None
            out["p99"] = None
        if self.sentinels:
            out["sentinels"] = dict(sorted(self.sentinels.items()))
        else:
            out["sentinels"] = {}
        return out


#: What a column is checked as (``QAConfig.column_kinds``): photometry
#: (layer 5, ``mag`` also in the colour locus), a photometric error or inverse
#: variance (layer 5), a positional error in a given unit (layer 4), or none.
COLUMN_KINDS: dict[str, str] = {
    "mag": "photometry: a magnitude",
    "flux": "photometry: a flux",
    "phot_error": "photometric error (must be > 0)",
    "phot_ivar": "photometric inverse variance (0 is no measurement)",
    "pos_error_mas": "positional error in mas",
    "pos_error_arcsec": "positional error in arcsec",
    "pos_error_deg": "positional error in degrees",
    "pos_ivar_deg2": "positional inverse variance in 1/deg^2",
    "ignore": "no photometric or positional check",
}
_PHOT_KINDS = ("mag", "flux")
_PHOT_ERR_KINDS = ("phot_error", "phot_ivar")
_POS_ERR_UNITS = {
    "pos_error_mas": "mas",
    "pos_error_arcsec": "arcsec",
    "pos_error_deg": "deg",
    "pos_ivar_deg2": "ivar_deg2",
}


@dataclass(frozen=True)
class GaiaChecks:
    """Thresholds of the ``gaia_ref`` checks.

    The layer 4 proper-motion sign check uses stars moving faster than
    ``pm_min_mas_yr``, matched within ``pm_radius_arcsec`` (or
    ``pm_unknown_epoch_radius_arcsec`` when the epoch is unknown). The layer
    5 colour locus uses ``locus_g_min < G < locus_g_max`` stars matched within
    ``locus_radius_arcsec`` and warns on a band whose ``band - G`` median
    exceeds ``locus_max_abs_median`` or whose MAD exceeds ``locus_max_mad``
    (magnitudes). Each check stops after ``max_matches`` matched stars.
    """

    pm_min_mas_yr: float = 50.0
    pm_radius_arcsec: float = 1.5
    pm_unknown_epoch_radius_arcsec: float = 5.0
    locus_radius_arcsec: float = 1.0
    locus_g_min: float = 15.0
    locus_g_max: float = 18.0
    locus_max_abs_median: float = 10.0
    locus_max_mad: float = 5.0
    max_matches: int = 50_000

    def __post_init__(self) -> None:
        for name in (
            "pm_min_mas_yr",
            "pm_radius_arcsec",
            "pm_unknown_epoch_radius_arcsec",
            "locus_radius_arcsec",
            "locus_max_abs_median",
            "locus_max_mad",
        ):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
                raise CrossMatchError(f"GaiaChecks.{name} must be a positive number; got {value!r}")
        if not (math.isfinite(self.locus_g_min) and math.isfinite(self.locus_g_max)) or not (
            self.locus_g_min < self.locus_g_max
        ):
            raise CrossMatchError(
                "GaiaChecks needs locus_g_min < locus_g_max; got "
                f"{self.locus_g_min!r}, {self.locus_g_max!r}"
            )
        if isinstance(self.max_matches, bool) or not (
            isinstance(self.max_matches, int) and self.max_matches >= 1
        ):
            raise CrossMatchError(
                f"GaiaChecks.max_matches must be a positive integer; got {self.max_matches!r}"
            )


@dataclass
class QAConfig:
    """Configuration for a 6-layer HATS QA run."""

    hats_path: Path
    output_dir: Path
    id_cols: list[str] = field(default_factory=list)
    phot_cols: list[str] = field(default_factory=list)
    #: Photometric error and inverse-variance columns (layer 5).
    err_cols: list[str] = field(default_factory=list)
    #: Column name -> a :data:`COLUMN_KINDS` key; overrides name detection,
    #: ``phot_cols`` and ``err_cols`` for that column.
    column_kinds: dict[str, str] = field(default_factory=dict)
    gaia_checks: GaiaChecks = field(default_factory=GaiaChecks)
    epoch: float | None = None
    epoch_col: str | None = None
    epoch_format: str | None = None  # "jyear" | "mjd" | "jd" | None (auto)
    gaia_ref: Path | None = None
    sample_parts: int | None = None
    expect_acl: str | None = None  # "public" | "private" | None
    ps1_ndet_audit: bool = False
    ra_col: str | None = None
    dec_col: str | None = None


def _select_sample_partitions(
    parts: list[tuple[int, int, Path]], sample_parts: int | None
) -> list[tuple[int, int, Path]]:
    if sample_parts is None or sample_parts <= 0 or len(parts) <= sample_parts:
        return list(parts)
    # Deterministic evenly spaced indices spanning the full HEALPix order/pixel range.
    indices = np.linspace(0, len(parts) - 1, num=sample_parts, dtype=int)
    seen: set[int] = set()
    chosen: list[tuple[int, int, Path]] = []
    for idx in indices.tolist():
        if idx not in seen:
            seen.add(idx)
            chosen.append(parts[idx])
    return chosen


def _pixel_parquet_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else sorted(path.glob("*.parquet"))


#: Partition indexes in the order readers prefer them.
_PARTITION_INDEXES = (
    "dataset/partition_info.parquet",
    "partition_info.parquet",
    "dataset/partition_info.csv",
    "partition_info.csv",
)
_INDEX_NAMES = {
    "norder": "Norder",
    "npix": "Npix",
    "dir": "Dir",
    "nfiles": "Nfiles",
    "count": "count",
    "file_size": "file_size",
    "file_loc": "file_loc",
}


def _read_partition_info(root: Path) -> tuple[str | None, pl.DataFrame | None, list[str]]:
    """The preferred partition index, its rows, and problems with every index.

    The rows carry ``Norder`` and ``Npix`` and, when the index has them,
    ``Dir``, ``Nfiles``, ``count``, ``file_size`` and ``file_loc`` (any case
    in the file). Every other
    index present must list the same partitions and counts: a reader that
    prefers the other one would otherwise see a different tree.
    """
    found: list[tuple[str, pl.DataFrame]] = []
    problems: list[str] = []
    for rel in _PARTITION_INDEXES:
        path = root / rel
        if not path.is_file():
            continue
        try:
            raw = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"Unreadable {rel}: {exc}")
            continue
        cols = {c.lower(): c for c in raw.columns}
        if "norder" not in cols or "npix" not in cols:
            problems.append(f"{rel} has no Norder/Npix columns")
            continue
        wanted = [k for k in _INDEX_NAMES if k in cols]
        try:
            table = raw.select(
                pl.col(cols[k])
                .cast(pl.String if k == "file_loc" else pl.Int64, strict=True)
                .alias(_INDEX_NAMES[k])
                for k in wanted
            )
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{rel} holds non-integer partition fields: {exc}")
            continue
        found.append((rel, table))
    if not found:
        return None, None, problems
    rel, table = found[0]
    for other_rel, other in found[1:]:
        keys = [c for c in ("Norder", "Npix", "count") if c in table.columns and c in other.columns]
        if sorted(table.select(keys).rows()) != sorted(other.select(keys).rows()):
            problems.append(f"{other_rel} disagrees with {rel} ({', '.join(keys)})")
    return rel, table, problems


@dataclass(frozen=True)
class _DiskPartition:
    """What the files of one partition hold (``rows`` is ``None`` if a footer is unreadable)."""

    path: Path
    files: int
    rows: int | None
    size: int


def _file_loc_matches(root: Path, loc: str, path: Path) -> bool:
    """True when ``file_loc`` names ``path`` (relative to ``dataset/`` or the root)."""
    loc = loc.strip().strip("/")
    return any(
        base / name == path for base in (root / "dataset", root) for name in (loc, f"{loc}.parquet")
    )


def _partition_info_problems(
    info: pl.DataFrame, disk: dict[tuple[int, int], _DiskPartition], rel: str, root: Path
) -> list[str]:
    """Rows of ``info`` whose fields disagree with the files of their partition."""
    bad = dict.fromkeys(("Dir", "Nfiles", "count", "file_size", "file_loc"), 0)
    for row in info.iter_rows(named=True):
        if "Dir" in row and row["Dir"] != (row["Npix"] // 10000) * 10000:
            bad["Dir"] += 1
        part = disk.get((row["Norder"], row["Npix"]))
        if part is None:
            continue  # reported as missing on disk
        if "Nfiles" in row and row["Nfiles"] != part.files:
            bad["Nfiles"] += 1
        if "count" in row and part.rows is not None and row["count"] != part.rows:
            bad["count"] += 1
        if "file_size" in row and row["file_size"] != part.size:
            bad["file_size"] += 1
        if "file_loc" in row and not _file_loc_matches(root, row["file_loc"] or "", part.path):
            bad["file_loc"] += 1
    what = {
        "Dir": "Dir != Npix // 10000 * 10000",
        "Nfiles": "Nfiles != the files on disk",
        "count": "count != the rows in their files",
        "file_size": "file_size != the bytes of their files",
        "file_loc": "a file_loc that does not name their partition",
    }
    return [f"{n} row(s) of {rel} have {what[k]}" for k, n in bad.items() if n]


def _find_healpix_overlaps(cells: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
    """Detect exact nested HEALPix duplicates or ancestor/descendant overlaps."""
    overlaps: list[dict[str, Any]] = []
    ordered = sorted(cells, key=lambda x: (x[0], x[1]))
    seen: set[tuple[int, int]] = set()
    min_order = ordered[0][0] if ordered else 0
    for order, pix in ordered:
        if (order, pix) in seen:
            overlaps.append({"type": "duplicate", "order": order, "pixel": pix})
            continue
        for anc_order in range(min_order, order):
            anc_pix = pix >> (2 * (order - anc_order))
            if (anc_order, anc_pix) in seen:
                overlaps.append(
                    {
                        "type": "ancestor_overlap",
                        "ancestor": [anc_order, anc_pix],
                        "descendant": [order, pix],
                    }
                )
                break
        seen.add((order, pix))
    return overlaps


def _moc_sky_fraction(cells: Sequence[tuple[int, int]]) -> float:
    """Exact sky fraction covered by non-overlapping nested HEALPix cells."""
    total = 0.0
    for order, _ in cells:
        total += 1.0 / float(12 * (4**order))
    return min(1.0, total)


def _epoch_to_jyear(
    values: np.ndarray, *, epoch_format: str | None, col_name: str | None
) -> tuple[np.ndarray, str | None]:
    """Convert raw epoch values to Julian years; return them and the format used.

    The format is ``epoch_format`` when given, else read from the column
    name (``mjd``, ``jd``), else from the median of the finite non-zero
    values. With nothing to judge from (every value null, NaN or zero) the
    format is ``None``: the values are returned as they are and a caller
    must not adopt a format for later batches.
    """
    fmt: str | None = (epoch_format or "").strip().lower()
    if fmt not in ("jyear", "mjd", "jd"):
        cname = (col_name or "").lower()
        fin = values[np.isfinite(values) & (values != 0.0)]
        if "mjd" in cname:
            fmt = "mjd"
        elif "jd" in cname:
            fmt = "jd"
        elif not fin.size:
            fmt = None
        else:
            med = float(np.median(fin))
            if 2_400_000.0 <= med <= 2_500_000.0:
                fmt = "jd"
            elif 30_000.0 <= med <= 80_000.0:
                fmt = "mjd"
            else:
                fmt = "jyear"
    if fmt == "mjd":
        return 2000.0 + (values - 51544.5) / 365.25, "mjd"
    if fmt == "jd":
        return 2000.0 + (values - 2451545.0) / 365.25, "jd"
    return values.astype(np.float64, copy=False), fmt


_NO_GAIA_EPOCH = (
    "--gaia-ref declares no Julian-year hats_coordinate_epoch and has no ref_epoch column; "
    "check skipped"
)


def _parse_static_epoch(props: dict[str, str]) -> float | None:
    """The declared coordinate epoch, or ``None`` when absent or not a Julian year."""
    try:
        return properties_epoch(props)
    except ValueError:
        return None


def _radec_to_unit_vec(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def _propagate_unit_vec(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    pmra_mas_yr: np.ndarray,
    pmdec_mas_yr: np.ndarray,
    dt_yr: np.ndarray | float,
) -> np.ndarray:
    """Propagate ICRS positions along tangent-plane PM vectors on the unit sphere."""
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cos_ra, sin_ra = np.cos(ra), np.sin(ra)
    cos_dec, sin_dec = np.cos(dec), np.sin(dec)
    r0 = np.column_stack((cos_dec * cos_ra, cos_dec * sin_ra, sin_dec))
    e_ra = np.column_stack((-sin_ra, cos_ra, np.zeros_like(ra)))
    e_dec = np.column_stack((-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec))
    dt = np.asarray(dt_yr, dtype=np.float64)
    if dt.ndim == 0:
        dt = np.full(ra.shape, float(dt), dtype=np.float64)
    disp = (dt * pmra_mas_yr * _MAS_TO_RAD)[:, None] * e_ra + (dt * pmdec_mas_yr * _MAS_TO_RAD)[
        :, None
    ] * e_dec
    r1 = r0 + disp
    norms = np.linalg.norm(r1, axis=1, keepdims=True)
    return r1 / np.where(norms > 0.0, norms, 1.0)


def _unit_vec_to_radec(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ra = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(vec[:, 2], -1.0, 1.0)))
    return np.where(ra >= 360.0, 0.0, ra), dec


class _NearestTarget:
    """Nearest target row of each query direction (exact torchsky sky search).

    ``query`` returns, like ``cKDTree.query``, the separation (arcsec, ``inf``
    beyond the radius) and the target row (``-1`` beyond it).
    """

    def __init__(self, t_vec: np.ndarray) -> None:
        from .matchers import _SkySearch  # noqa: PLC0415

        self._search = _SkySearch(*_unit_vec_to_radec(t_vec))

    def query(self, vec: np.ndarray, radius_arcsec: float) -> tuple[np.ndarray, np.ndarray]:
        found, idx, sep = self._search.nearest(*_unit_vec_to_radec(vec), radius_arcsec)
        dist = np.full(len(vec), np.inf)
        dist[found] = sep
        rows = np.full(len(vec), -1, dtype=np.int64)
        rows[found] = idx
        return dist, rows


def _angsep_arcsec_vecs(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    chord = np.linalg.norm(v1 - v2, axis=1)
    return 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)) * _RAD_TO_ARCSEC


def _overlapping_cells(
    target_order: int,
    target_pix: int,
    ref_parts: list[tuple[int, int, Path]],
) -> list[tuple[int, int, Path]]:
    out: list[tuple[int, int, Path]] = []
    for ro, rp, path in ref_parts:
        if ro == target_order:
            if rp == target_pix:
                out.append((ro, rp, path))
        elif ro < target_order:
            if (target_pix >> (2 * (target_order - ro))) == rp:
                out.append((ro, rp, path))
        else:
            if (rp >> (2 * (ro - target_order))) == target_pix:
                out.append((ro, rp, path))
    return out


# --------------------------------------------------------------------------- #
# Layer 1: Structure & interop
# --------------------------------------------------------------------------- #
def _run_layer1(
    cfg: QAConfig,
) -> tuple[
    dict[str, Any],
    dict[str, str],
    list[tuple[int, int, Path]],
    pa.Schema | None,
    str,
    str,
]:
    root = cfg.hats_path
    issues: list[str] = []
    warnings: list[str] = []

    props_file: str | None = None
    for name in PROPERTIES_NAMES:
        if (root / name).is_file():
            props_file = name
            break
    props = read_properties(root) or {}
    if props_file is None:
        issues.append("Missing properties / hats.properties file")

    ordering = (props.get("hats_ordering") or "NESTED").strip().upper()
    if ordering != "NESTED":
        issues.append(f"hats_ordering={ordering!r} (expected 'NESTED')")

    ra_col = cfg.ra_col or props.get("hats_col_ra") or "ra"
    dec_col = cfg.dec_col or props.get("hats_col_dec") or "dec"

    info_rel, info, info_problems = _read_partition_info(root)
    issues.extend(info_problems)
    if info_rel is None and not info_problems:
        issues.append("Missing partition_info.csv and partition_info.parquet")
    declared_cells = (
        [(int(o), int(px)) for o, px in info.select("Norder", "Npix").rows()]
        if info is not None
        else []
    )

    disk_parts = list_hats_pixels(root)
    disk_cells = [(o, p) for o, p, _ in disk_parts]
    declared_set = set(declared_cells)
    disk_set = set(disk_cells)
    missing_on_disk = sorted(declared_set - disk_set)
    orphan_on_disk = sorted(disk_set - declared_set)
    overlaps = _find_healpix_overlaps(declared_cells if declared_cells else disk_cells)

    if missing_on_disk:
        issues.append(f"{len(missing_on_disk)} partition(s) declared in {info_rel} missing on disk")
    if orphan_on_disk:
        issues.append(f"{len(orphan_on_disk)} orphan partition(s) on disk not in {info_rel}")
    if overlaps:
        issues.append(f"{len(overlaps)} overlapping or duplicate HEALPix partition(s)")

    # Uniform Parquet schema + exact footer row sum across ALL partitions (metadata-only).
    ref_schema: pa.Schema | None = None
    ref_schema_part: str | None = None
    schema_mismatches: list[dict[str, Any]] = []
    n_schema_mismatches = 0
    unreadable_files: list[str] = []
    total_rows = 0
    total_parquet_files = 0
    on_disk: dict[tuple[int, int], _DiskPartition] = {}
    for order, pix, ppath in disk_parts:
        files = _pixel_parquet_files(ppath)
        if not files:
            issues.append(f"Partition Norder={order}/Npix={pix} contains no Parquet files")
        part_rows: int | None = 0
        for f in files:
            total_parquet_files += 1
            try:
                pf = pq.ParquetFile(f)
                n = int(pf.metadata.num_rows)
                sch = pf.schema_arrow
            except Exception as exc:  # noqa: BLE001
                unreadable_files.append(f"{f.relative_to(root)}: {exc}")
                part_rows = None
                continue
            total_rows += n
            part_rows = None if part_rows is None else part_rows + n
            if ref_schema is None:
                ref_schema = sch
                ref_schema_part = str(f.relative_to(root))
            elif not sch.equals(ref_schema, check_metadata=False):
                n_schema_mismatches += 1
                if len(schema_mismatches) < _MAX_LISTED:
                    schema_mismatches.append(
                        {
                            "file": str(f.relative_to(root)),
                            "reference": ref_schema_part,
                            "differences": _diff_arrow_schemas(ref_schema, sch),
                        }
                    )
        size = sum(f.stat().st_size for f in files)
        on_disk[(order, pix)] = _DiskPartition(ppath, len(files), part_rows, size)
    if info is not None and info_rel is not None:
        issues.extend(_partition_info_problems(info, on_disk, info_rel, root))

    if unreadable_files:
        issues.append(f"{len(unreadable_files)} unreadable Parquet partition file(s)")
    if n_schema_mismatches:
        listed = f" (first {_MAX_LISTED} listed)" if n_schema_mismatches > _MAX_LISTED else ""
        issues.append(
            f"Non-uniform Parquet schema: {n_schema_mismatches} file(s) differ from "
            f"{ref_schema_part}{listed}"
        )

    # String-typed photometric column check (explicitly catches J-PLUS / J-PAS style bugs).
    string_phot_cols: list[dict[str, str]] = []
    if ref_schema is not None:
        explicit_phot = set(cfg.phot_cols)
        for fld in ref_schema:
            if not _is_arrow_string_or_binary(fld.type):
                continue
            kind = cfg.column_kinds.get(fld.name)
            if (
                kind in _PHOT_KINDS
                if kind is not None
                else fld.name in explicit_phot or _is_string_photometry(fld.name)
            ):
                string_phot_cols.append({"column": fld.name, "arrow_type": str(fld.type)})
    if string_phot_cols:
        names = ", ".join(item["column"] for item in string_phot_cols[:10])
        issues.append(
            f"{len(string_phot_cols)} string-typed photometric column(s) detected: {names}"
        )

    # Exact row count check vs hats_nrows.
    declared_nrows: int | None = None
    if "hats_nrows" in props:
        try:
            declared_nrows = int(props["hats_nrows"])
        except ValueError:
            issues.append(f"Invalid hats_nrows={props['hats_nrows']!r}")
    else:
        issues.append("Missing hats_nrows in properties")

    nrows_match = declared_nrows is not None and total_rows == declared_nrows
    if declared_nrows is not None and not nrows_match:
        issues.append(
            f"Row count mismatch: sum(parquet footers)={total_rows} != hats_nrows={declared_nrows}"
        )

    # Check ra/dec columns exist in schema.
    if ref_schema is not None:
        col_names = set(ref_schema.names)
        if ra_col not in col_names:
            issues.append(f"RA column {ra_col!r} not found in Parquet schema")
        if dec_col not in col_names:
            issues.append(f"Dec column {dec_col!r} not found in Parquet schema")

    # Live interoperability open tests.
    interop: dict[str, Any] = {}
    # 1. polars.scan_parquet
    if disk_parts and _pixel_parquet_files(disk_parts[0][2]):
        sample_file = _pixel_parquet_files(disk_parts[0][2])[0]
        try:
            df_head = pl.scan_parquet(sample_file).head(5).collect()
            interop["polars_scan_parquet"] = {
                "status": "ok",
                "sample_rows": df_head.height,
                "n_columns": df_head.width,
            }
        except Exception as exc:  # noqa: BLE001
            interop["polars_scan_parquet"] = {"status": "fail", "error": str(exc)}
            issues.append(f"polars.scan_parquet failed: {exc}")
    else:
        interop["polars_scan_parquet"] = {"status": "skipped", "reason": "no parquet partitions"}

    # 2. xmatcher (is_hats_dir + scan_hats)
    try:
        detected = is_hats_dir(root)
        xm_head = scan_hats(root).head(5).collect() if detected and disk_parts else None
        if not detected:
            interop["xmatcher"] = {"status": "fail", "error": "is_hats_dir returned False"}
            issues.append("xmatcher.is_hats_dir returned False")
        else:
            interop["xmatcher"] = {
                "status": "ok",
                "sample_rows": xm_head.height if xm_head is not None else 0,
            }
    except Exception as exc:  # noqa: BLE001
        interop["xmatcher"] = {"status": "fail", "error": str(exc)}
        issues.append(f"xmatcher.scan_hats failed: {exc}")

    # 3. lsdb.open_catalog (optional). A legacy tree with only ``properties``
    # is skipped, not failed, when the reader's one complaint is that it finds
    # no ``hats.properties`` (hats >= 0.12 reads no other name) and polars and
    # xmatcher open the tree; any other error is reported.
    is_legacy_props_only = props_file == "properties" and not (root / "hats.properties").exists()
    polars_and_xmatcher_ok = (
        interop.get("polars_scan_parquet", {}).get("status") == "ok"
        and interop.get("xmatcher", {}).get("status") == "ok"
    )
    legacy_skip = is_legacy_props_only and polars_and_xmatcher_ok
    try:
        import lsdb  # type: ignore[import-not-found]  # noqa: PLC0415

        lsdb_ver = getattr(lsdb, "__version__", "unknown")
        try:
            cat = lsdb.open_catalog(str(root))
            interop["lsdb_open_catalog"] = {
                "status": "ok",
                "lsdb_version": lsdb_ver,
                "n_partitions": len(getattr(cat, "get_healpix_pixels", lambda: [])()),
            }
        except Exception as exc:  # noqa: BLE001
            if legacy_skip and _missing_hats_properties(exc):
                interop["lsdb_open_catalog"] = {
                    "status": "skipped_legacy_properties",
                    "lsdb_version": lsdb_ver,
                    "reason": (
                        f"installed lsdb {lsdb_ver} requires hats.properties on HATS v1.0; "
                        f"legacy properties tree opened cleanly via polars+xmatcher ({exc})"
                    ),
                }
            else:
                interop["lsdb_open_catalog"] = {
                    "status": "fail",
                    "lsdb_version": lsdb_ver,
                    "error": str(exc),
                }
                issues.append(f"lsdb.open_catalog raised: {exc}")
    except ImportError:
        interop["lsdb_open_catalog"] = {"status": "skipped", "reason": "lsdb not installed"}

    # 4. hats.read_hats (optional informational / compatibility check)
    try:
        import hats  # noqa: PLC0415

        hats_ver = getattr(hats, "__version__", "unknown")
        try:
            hcat = hats.read_hats(str(root))
            interop["hats_read_hats"] = {
                "status": "ok",
                "hats_version": hats_ver,
                "n_partitions": len(hcat.get_healpix_pixels()),
            }
        except Exception as exc:  # noqa: BLE001
            if legacy_skip and _missing_hats_properties(exc):
                interop["hats_read_hats"] = {
                    "status": "skipped_legacy_properties",
                    "hats_version": hats_ver,
                    "reason": (
                        f"installed hats {hats_ver} requires hats.properties; "
                        f"legacy properties tree opened cleanly via polars+xmatcher ({exc})"
                    ),
                }
            else:
                interop["hats_read_hats"] = {
                    "status": "fail",
                    "hats_version": hats_ver,
                    "error": str(exc),
                }
                issues.append(f"hats.read_hats raised: {exc}")
    except ImportError:
        interop["hats_read_hats"] = {"status": "skipped", "reason": "hats not installed"}

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    result = {
        "verdict": verdict,
        "properties_file": props_file,
        "hats_version": props.get("hats_version"),
        "obs_collection": props.get("obs_collection"),
        "hats_ordering": ordering,
        "ra_column": ra_col,
        "dec_column": dec_col,
        "partition_info_file": info_rel,
        "declared_partitions": len(declared_cells),
        "disk_partitions": len(disk_parts),
        "total_parquet_files": total_parquet_files,
        "missing_on_disk": len(missing_on_disk),
        "orphan_on_disk": len(orphan_on_disk),
        "overlaps": overlaps[:_MAX_LISTED],
        "n_overlaps": len(overlaps),
        "uniform_schema": n_schema_mismatches == 0 and len(unreadable_files) == 0,
        "n_schema_mismatches": n_schema_mismatches,
        "schema_mismatches": schema_mismatches,
        "n_columns": len(ref_schema.names) if ref_schema is not None else 0,
        "string_phot_columns": string_phot_cols,
        "declared_nrows": declared_nrows,
        "sum_parquet_rows": total_rows,
        "nrows_match": nrows_match,
        "interop": interop,
        "issues": issues,
        "warnings": warnings,
    }
    return result, props, disk_parts, ref_schema, ra_col, dec_col


def _missing_hats_properties(exc: BaseException) -> bool:
    """True when a reader failed only because it found no properties file it reads.

    hats >= 0.12 (and lsdb) raise ``FileNotFoundError`` when a tree has no
    ``hats.properties``; any other exception, chained ones included, is a
    real failure to report.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, FileNotFoundError):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _diff_arrow_schemas(ref: pa.Schema, other: pa.Schema) -> list[str]:
    diffs: list[str] = []
    ref_map = {f.name: str(f.type) for f in ref}
    oth_map = {f.name: str(f.type) for f in other}
    for name in sorted(set(ref_map) - set(oth_map)):
        diffs.append(f"missing column {name!r} (expected {ref_map[name]})")
    for name in sorted(set(oth_map) - set(ref_map)):
        diffs.append(f"extra column {name!r} ({oth_map[name]})")
    for name in sorted(set(ref_map) & set(oth_map)):
        if ref_map[name] != oth_map[name]:
            diffs.append(f"column {name!r}: {oth_map[name]} != {ref_map[name]}")
    return diffs


# --------------------------------------------------------------------------- #
# Layer 2: Coordinates, HEALPix & footprint
# --------------------------------------------------------------------------- #
def _run_layer2(
    props: dict[str, str],
    all_parts: list[tuple[int, int, Path]],
    sample_parts: list[tuple[int, int, Path]],
    schema: pa.Schema | None,
    ra_col: str,
    dec_col: str,
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    if schema is None or ra_col not in schema.names or dec_col not in schema.names:
        return {
            "verdict": "FAIL",
            "issues": [f"Coordinate columns ({ra_col!r}, {dec_col!r}) unavailable in schema"],
            "warnings": [],
        }

    hp_col = props.get("hats_col_healpix") or HEALPIX29
    raw_order = props.get("hats_col_healpix_order") or str(ORDER29)
    hp_order = int(raw_order) if raw_order.strip().isdigit() else -1
    if not 0 <= hp_order <= ORDER29:
        issues.append(f"Invalid hats_col_healpix_order={raw_order!r}")
        hp_order = ORDER29
    has_hp_col = hp_col in schema.names and not issues

    cols = [ra_col, dec_col] + ([hp_col] if has_hp_col else [])

    rows_checked = 0
    nan_ra = 0
    inf_ra = 0
    nan_dec = 0
    inf_dec = 0
    ra_lt_0 = 0
    ra_eq_360 = 0
    ra_gt_360 = 0
    dec_lt_m90 = 0
    dec_gt_90 = 0
    hp29_checked = 0
    hp29_mismatches = 0
    out_of_partition = 0
    ra_min: float | None = None
    ra_max: float | None = None
    dec_min: float | None = None
    dec_max: float | None = None
    ra_wrap_near_zero = 0
    ra_wrap_near_360 = 0

    for order, pix, ppath in sample_parts:
        for f in _pixel_parquet_files(ppath):
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=cols):
                df = pl.from_arrow(batch)
                assert isinstance(df, pl.DataFrame)
                n = df.height
                if n == 0:
                    continue
                rows_checked += n
                ra = df[ra_col].cast(pl.Float64).to_numpy()
                dec = df[dec_col].cast(pl.Float64).to_numpy()

                is_nan_ra = np.isnan(ra)
                is_inf_ra = np.isinf(ra)
                is_nan_dec = np.isnan(dec)
                is_inf_dec = np.isinf(dec)
                nan_ra += int(np.sum(is_nan_ra))
                inf_ra += int(np.sum(is_inf_ra))
                nan_dec += int(np.sum(is_nan_dec))
                inf_dec += int(np.sum(is_inf_dec))

                fin = (~is_nan_ra) & (~is_inf_ra) & (~is_nan_dec) & (~is_inf_dec)
                if not np.any(fin):
                    continue
                ra_f = ra[fin]
                dec_f = dec[fin]

                lt0 = ra_f < 0.0
                eq360 = ra_f == 360.0
                gt360 = ra_f > 360.0
                dlt = dec_f < -90.0
                dgt = dec_f > 90.0
                ra_lt_0 += int(np.sum(lt0))
                ra_eq_360 += int(np.sum(eq360))
                ra_gt_360 += int(np.sum(gt360))
                dec_lt_m90 += int(np.sum(dlt))
                dec_gt_90 += int(np.sum(dgt))

                valid = (~lt0) & (~eq360) & (~gt360) & (~dlt) & (~dgt)
                if not np.any(valid):
                    continue
                ra_v = ra_f[valid]
                dec_v = dec_f[valid]

                c_ra_min, c_ra_max = float(np.min(ra_v)), float(np.max(ra_v))
                c_dec_min, c_dec_max = float(np.min(dec_v)), float(np.max(dec_v))
                ra_min = c_ra_min if ra_min is None else min(ra_min, c_ra_min)
                ra_max = c_ra_max if ra_max is None else max(ra_max, c_ra_max)
                dec_min = c_dec_min if dec_min is None else min(dec_min, c_dec_min)
                dec_max = c_dec_max if dec_max is None else max(dec_max, c_dec_max)
                ra_wrap_near_zero += int(np.sum(ra_v < 1e-4))
                ra_wrap_near_360 += int(np.sum(ra_v > 360.0 - 1e-4))

                # The one HEALPix rule of every writer (cdshealpix, as HATS uses):
                # the partition cell and the spatial index both derive from it.
                index29 = healpix29(ra_v, dec_v)
                computed_part = index29 >> (2 * (ORDER29 - order))
                out_of_partition += int(np.sum(computed_part != pix))

                # Bit-exact _healpix_29 check.
                if has_hp_col:
                    hp_s = df[hp_col]
                    hp_arr = hp_s.to_numpy()
                    # Align to valid mask (fin -> valid).
                    hp_valid = hp_arr[fin][valid]
                    hp_null_mask = (
                        hp_s.is_null().to_numpy()[fin][valid]
                        if hp_s.null_count() > 0
                        else np.zeros(ra_v.size, dtype=bool)
                    )
                    expected_hp = index29 >> (2 * (ORDER29 - hp_order))
                    hp29_checked += int(ra_v.size)
                    if np.any(hp_null_mask):
                        hp29_mismatches += int(np.sum(hp_null_mask))
                    non_null = ~hp_null_mask
                    if np.any(non_null):
                        hp29_mismatches += int(
                            np.sum(hp_valid[non_null].astype(np.int64) != expected_hp[non_null])
                        )

    if nan_ra or inf_ra or nan_dec or inf_dec:
        issues.append(
            f"Non-finite coordinates: nan_ra={nan_ra}, inf_ra={inf_ra}, "
            f"nan_dec={nan_dec}, inf_dec={inf_dec}"
        )
    if ra_lt_0 or ra_eq_360 or ra_gt_360:
        issues.append(
            f"RA out of [0, 360): ra<0={ra_lt_0}, ra==360={ra_eq_360}, ra>360={ra_gt_360} "
            "(RA-wrap boundary violation)"
        )
    if dec_lt_m90 or dec_gt_90:
        issues.append(f"Dec out of [-90, 90]: dec<-90={dec_lt_m90}, dec>90={dec_gt_90}")
    if out_of_partition:
        issues.append(f"{out_of_partition} point(s) lie outside their HATS (Norder, Npix) cell")
    if hp29_mismatches:
        issues.append(
            f"{hp29_mismatches} row(s) have {hp_col} not bit-exact vs cdshealpix order {hp_order}"
        )
    if hp_col not in schema.names:
        warnings.append(f"Column {hp_col!r} not present; skipped bit-exact HEALPix index check")

    all_cells = [(o, p) for o, p, _ in all_parts]
    moc_frac = _moc_sky_fraction(all_cells)
    declared_moc: float | None = None
    if "moc_sky_fraction" in props:
        try:
            declared_moc = float(props["moc_sky_fraction"])
        except ValueError:
            declared_moc = None
    if declared_moc is not None and abs(moc_frac - declared_moc) > 0.05:
        warnings.append(
            f"Computed MOC sky fraction ({moc_frac:.4f}) differs from "
            f"moc_sky_fraction ({declared_moc:.4f})"
        )

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "partitions_scanned": len(sample_parts),
        "partitions_total": len(all_parts),
        "rows_checked": rows_checked,
        "nan_ra": nan_ra,
        "inf_ra": inf_ra,
        "nan_dec": nan_dec,
        "inf_dec": inf_dec,
        "ra_lt_0": ra_lt_0,
        "ra_eq_360": ra_eq_360,
        "ra_gt_360": ra_gt_360,
        "dec_lt_m90": dec_lt_m90,
        "dec_gt_90": dec_gt_90,
        "ra_wrap_edge_counts": {
            "ra_near_0_lt_1e-4": ra_wrap_near_zero,
            "ra_near_360_gt_359.9999": ra_wrap_near_360,
            "ra_exact_360": ra_eq_360,
            "ra_negative": ra_lt_0,
            "ra_above_360": ra_gt_360,
        },
        "healpix_column": hp_col if has_hp_col else None,
        "healpix_order": hp_order if has_hp_col else None,
        "hp29_checked": hp29_checked,
        "hp29_mismatches": hp29_mismatches,
        "out_of_partition": out_of_partition,
        "moc_sky_fraction": round(moc_frac, 6),
        "declared_moc_sky_fraction": declared_moc,
        "ra_range_deg": [ra_min, ra_max],
        "dec_range_deg": [dec_min, dec_max],
        "issues": issues,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Layer 3: Native key uniqueness
# --------------------------------------------------------------------------- #
def _resolve_id_cols(cfg: QAConfig, props: dict[str, str], schema: pa.Schema | None) -> list[str]:
    if cfg.id_cols:
        return list(cfg.id_cols)
    if schema is None:
        return []
    col_set = set(schema.names)
    survey_id = props.get("hats_cols_survey_id")
    if survey_id:
        tokens = [t.strip() for t in survey_id.replace(",", " ").split() if t.strip()]
        if tokens and all(t in col_set for t in tokens):
            return tokens
    for cand in _DEFAULT_ID_CANDIDATES:
        if cand in col_set:
            return [cand]
    return []


def _run_layer3(
    cfg: QAConfig,
    props: dict[str, str],
    sample_parts: list[tuple[int, int, Path]],
    schema: pa.Schema | None,
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    id_cols = _resolve_id_cols(cfg, props, schema)
    if not id_cols:
        warnings.append("No native ID column specified or auto-detected; skipping uniqueness check")
        return {
            "verdict": "WARN",
            "id_columns": [],
            "issues": [],
            "warnings": warnings,
        }
    if schema is None or any(c not in schema.names for c in id_cols):
        missing = [c for c in id_cols if schema is None or c not in schema.names]
        issues.append(f"ID column(s) not in Parquet schema: {missing}")
        return {
            "verdict": "FAIL",
            "id_columns": id_cols,
            "issues": issues,
            "warnings": [],
        }

    # Estimate total rows in sampled partitions to decide exact vs hash-sampled cross-partition set.
    est_rows = 0
    for _, _, ppath in sample_parts:
        for f in _pixel_parquet_files(ppath):
            est_rows += int(pq.ParquetFile(f).metadata.num_rows)

    cross_stride = 1
    if est_rows > _MAX_CROSS_PART_HASHES:
        cross_stride = max(2, int(math.ceil(est_rows / _MAX_CROSS_PART_HASHES)))
        warnings.append(
            f"Cross-partition duplicate check sampled 1 in {cross_stride} IDs "
            f"({est_rows} rows exceed {_MAX_CROSS_PART_HASHES}); duplicates across "
            "partitions may be missed"
        )
    cross_hashes_dropped = 0

    rows_checked = 0
    null_rows = 0
    empty_string_rows = 0
    within_partition_dups = 0
    cross_partition_dups = 0
    seen_cross: set[int] = set()
    str_id_cols = [c for c in id_cols if _is_arrow_string_or_binary(schema.field(c).type)]

    for _, _, ppath in sample_parts:
        part_hashes: set[int] = set()
        for f in _pixel_parquet_files(ppath):
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=id_cols):
                df = pl.from_arrow(batch)
                assert isinstance(df, pl.DataFrame)
                n = df.height
                if n == 0:
                    continue
                rows_checked += n
                null_expr = pl.any_horizontal([pl.col(c).is_null() for c in id_cols])
                null_mask = df.select(null_expr.alias("_n"))["_n"].to_numpy()
                null_rows += int(np.sum(null_mask))

                if str_id_cols:
                    empty_expr = pl.any_horizontal(
                        [
                            pl.col(c).cast(pl.String).str.strip_chars().str.len_bytes() == 0
                            for c in str_id_cols
                        ]
                    )
                    empty_mask = df.select(empty_expr.fill_null(False).alias("_e"))["_e"].to_numpy()
                    empty_string_rows += int(np.sum(empty_mask))

                valid_df = df.filter(~null_expr)
                if valid_df.is_empty():
                    continue
                h_arr = valid_df.hash_rows(seed=0).to_numpy()
                uniq, counts = np.unique(h_arr, return_counts=True)
                within_partition_dups += int(np.sum(counts - 1))
                # Also check against earlier batches in the same partition.
                for h_val in uniq.tolist():
                    if h_val in part_hashes:
                        within_partition_dups += 1
                    else:
                        part_hashes.add(h_val)

        # Cross-partition check (exact when cross_stride == 1, hash-sampled otherwise).
        for h_val in part_hashes:
            if cross_stride > 1 and (h_val % cross_stride) != 0:
                continue
            if h_val in seen_cross:
                cross_partition_dups += 1
            elif len(seen_cross) < _MAX_CROSS_PART_HASHES:
                seen_cross.add(h_val)
            else:
                cross_hashes_dropped += 1

    if null_rows:
        issues.append(f"{null_rows} row(s) have NULL native ID")
    if empty_string_rows:
        issues.append(f"{empty_string_rows} row(s) have empty/blank native ID string")
    if within_partition_dups:
        issues.append(f"{within_partition_dups} duplicate native ID(s) within partitions")
    if cross_partition_dups:
        issues.append(f"{cross_partition_dups} duplicate native ID(s) across partitions")
    if cross_hashes_dropped:
        warnings.append(
            f"Cross-partition duplicate check reached its {_MAX_CROSS_PART_HASHES}-ID budget; "
            f"{cross_hashes_dropped} later ID(s) were not compared across partitions"
        )

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "id_columns": id_cols,
        "partitions_checked": len(sample_parts),
        "rows_checked": rows_checked,
        "null_rows": null_rows,
        "empty_string_rows": empty_string_rows,
        "within_partition_duplicates": within_partition_dups,
        "cross_partition_duplicates": cross_partition_dups,
        "cross_partition_mode": "exact"
        if cross_stride == 1 and not cross_hashes_dropped
        else f"hash_sampled_1_in_{cross_stride}",
        "cross_partition_ids_not_compared": cross_hashes_dropped,
        "issues": issues,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Layer 4: Astrometry, epochs & PM-sign physics
# --------------------------------------------------------------------------- #
def _detect_pos_err_cols(cfg: QAConfig, schema: pa.Schema) -> list[tuple[str, str]]:
    """Return ``[(col_name, unit), ...]`` for positional error columns.

    Columns given a positional kind in ``cfg.column_kinds`` are used with its
    unit; without any, the first known RA/Dec error pair the schema holds.
    """
    col_set = set(schema.names)
    kinds = cfg.column_kinds
    given = [(c, _POS_ERR_UNITS[k]) for c, k in kinds.items() if k in _POS_ERR_UNITS]
    if given:
        return [(c, unit) for c, unit in given if c in col_set]
    for ra_e, dec_e, unit in _DEFAULT_ERR_PAIRS:
        if ra_e in col_set and dec_e in col_set and ra_e not in kinds and dec_e not in kinds:
            return [(ra_e, unit), (dec_e, unit)]
    return []


def _to_arcsec(arr: np.ndarray, unit: str) -> np.ndarray:
    if unit == "mas":
        return arr * 1e-3
    if unit == "deg":
        return arr * 3600.0
    if unit == "ivar_deg2":
        out = np.full_like(arr, np.nan, dtype=np.float64)
        pos = np.isfinite(arr) & (arr > 0.0)
        out[pos] = 3600.0 / np.sqrt(arr[pos])
        return out
    return arr.astype(np.float64, copy=False)


def _run_gaia_pm_check(
    target_parts: list[tuple[int, int, Path]],
    target_ra_col: str,
    target_dec_col: str,
    target_static_epoch: float | None,
    target_epoch_col: str | None,
    target_epoch_format: str | None,
    gaia_root: Path,
    checks: GaiaChecks,
) -> dict[str, Any]:
    """Verify proper-motion propagation sign on high-PM Gaia stars (``checks.pm_min_mas_yr``)."""
    gaia_props = read_properties(gaia_root) or {}
    gaia_ra_col = gaia_props.get("hats_col_ra") or "ra"
    gaia_dec_col = gaia_props.get("hats_col_dec") or "dec"
    gaia_epoch = _parse_static_epoch(gaia_props)
    gaia_parts = list_hats_pixels(gaia_root)
    if not gaia_parts:
        return {"status": "warn", "reason": "no partitions in --gaia-ref"}

    # Check Gaia schema for pmra/pmdec.
    first_g_files = _pixel_parquet_files(gaia_parts[0][2])
    if not first_g_files:
        return {"status": "warn", "reason": "no parquet files in --gaia-ref"}
    g_schema = pq.read_schema(first_g_files[0])
    g_names = set(g_schema.names)
    pmra_col = "pmra" if "pmra" in g_names else ("pmRA" if "pmRA" in g_names else None)
    pmdec_col = "pmdec" if "pmdec" in g_names else ("pmDE" if "pmDE" in g_names else None)
    g_epoch_col = "ref_epoch" if "ref_epoch" in g_names else None
    if not (pmra_col and pmdec_col and gaia_ra_col in g_names and gaia_dec_col in g_names):
        return {"status": "warn", "reason": "Gaia ref missing ra/dec/pmra/pmdec columns"}
    if gaia_epoch is None and g_epoch_col is None:
        return {"status": "warn", "reason": _NO_GAIA_EPOCH}

    sep_unprop_all: list[np.ndarray] = []
    sep_prop_all: list[np.ndarray] = []
    sep_rev_all: list[np.ndarray] = []
    dt_all: list[np.ndarray] = []

    t_cols = [target_ra_col, target_dec_col] + ([target_epoch_col] if target_epoch_col else [])
    g_cols = [gaia_ra_col, gaia_dec_col, pmra_col, pmdec_col] + (
        [g_epoch_col] if g_epoch_col else []
    )
    max_matches = checks.max_matches
    n_collected = 0
    aperture_arcsec = checks.pm_radius_arcsec
    min_mu2 = checks.pm_min_mas_yr**2

    for order, pix, ppath in target_parts:
        if n_collected >= max_matches:
            break
        ov_gaia = _overlapping_cells(order, pix, gaia_parts)
        if not ov_gaia:
            continue

        # Load high-PM Gaia stars in overlapping partitions (sparse: typically <1% of rows!).
        g_frames: list[pl.DataFrame] = []
        for _, _, gp in ov_gaia:
            for gf in _pixel_parquet_files(gp):
                for batch in pq.ParquetFile(gf).iter_batches(
                    batch_size=_BATCH_SIZE, columns=g_cols
                ):
                    gdf = pl.from_arrow(batch)
                    assert isinstance(gdf, pl.DataFrame)
                    gdf = gdf.filter(
                        pl.col(gaia_ra_col).cast(pl.Float64).is_finite()
                        & pl.col(gaia_dec_col).cast(pl.Float64).is_finite()
                        & pl.col(pmra_col).cast(pl.Float64).is_finite()
                        & pl.col(pmdec_col).cast(pl.Float64).is_finite()
                        & (
                            (
                                pl.col(pmra_col).cast(pl.Float64).pow(2)
                                + pl.col(pmdec_col).cast(pl.Float64).pow(2)
                            )
                            > min_mu2
                        )
                    )
                    if gdf.height:
                        g_frames.append(gdf)
        if not g_frames:
            continue
        gdf_all = pl.concat(g_frames, how="vertical_relaxed")
        g_ra = gdf_all[gaia_ra_col].cast(pl.Float64).to_numpy()
        g_dec = gdf_all[gaia_dec_col].cast(pl.Float64).to_numpy()
        g_pmra = gdf_all[pmra_col].cast(pl.Float64).to_numpy()
        g_pmdec = gdf_all[pmdec_col].cast(pl.Float64).to_numpy()
        if g_epoch_col:
            g_ep = gdf_all[g_epoch_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
            good_ep = np.isfinite(g_ep) & (g_ep > 1990.0)
            if gaia_epoch is not None:
                g_ep = np.where(good_ep, g_ep, gaia_epoch)
            else:  # no declared epoch to fall back on: drop rows without one
                g_ra, g_dec, g_pmra, g_pmdec, g_ep = (
                    a[good_ep] for a in (g_ra, g_dec, g_pmra, g_pmdec, g_ep)
                )
                if not g_ra.size:
                    continue
        else:
            assert gaia_epoch is not None
            g_ep = np.full(g_ra.size, gaia_epoch, dtype=np.float64)

        # Load target coordinates in this partition (streamed per file, bounded).
        t_ra_list: list[np.ndarray] = []
        t_dec_list: list[np.ndarray] = []
        t_ep_list: list[np.ndarray] = []
        for tf in _pixel_parquet_files(ppath):
            for batch in pq.ParquetFile(tf).iter_batches(batch_size=_BATCH_SIZE, columns=t_cols):
                tdf = pl.from_arrow(batch)
                assert isinstance(tdf, pl.DataFrame)
                tra = tdf[target_ra_col].cast(pl.Float64).to_numpy()
                tdec = tdf[target_dec_col].cast(pl.Float64).to_numpy()
                ok = (
                    np.isfinite(tra)
                    & np.isfinite(tdec)
                    & (tra >= 0.0)
                    & (tra < 360.0)
                    & (np.abs(tdec) <= 90.0)
                )
                if not np.any(ok):
                    continue
                t_ra_list.append(tra[ok])
                t_dec_list.append(tdec[ok])
                if target_epoch_col:
                    raw_ep = tdf[target_epoch_col].cast(pl.Float64).to_numpy()[ok]
                    ep_jy, _ = _epoch_to_jyear(
                        raw_ep, epoch_format=target_epoch_format, col_name=target_epoch_col
                    )
                    t_ep_list.append(ep_jy)
        if not t_ra_list:
            continue
        t_ra = np.concatenate(t_ra_list)
        t_dec = np.concatenate(t_dec_list)
        t_vec = _radec_to_unit_vec(t_ra, t_dec)
        tree = _NearestTarget(t_vec)

        unknown_epoch = target_static_epoch is None and target_epoch_col is None
        if unknown_epoch:
            v_unprop = _radec_to_unit_vec(g_ra, g_dec)
            d_u, i_u = tree.query(v_unprop, checks.pm_unknown_epoch_radius_arcsec)
            matched_u = np.isfinite(d_u)
            if not np.any(matched_u):
                continue
            m_idx = np.where(matched_u)[0]
            sep_u = _angsep_arcsec_vecs(v_unprop[m_idx], t_vec[i_u[m_idx]])
            sep_unprop_all.append(sep_u)
            n_collected += int(m_idx.size)
            continue

        if t_ep_list:
            t_ep = np.concatenate(t_ep_list)
            fin_ep = t_ep[np.isfinite(t_ep) & (t_ep >= 1990.0) & (t_ep <= 2030.0)]
            if fin_ep.size:
                approx_t_ep = float(np.median(fin_ep))
            elif target_static_epoch is not None:
                approx_t_ep = target_static_epoch
            else:
                continue
        else:
            t_ep = None
            assert target_static_epoch is not None
            approx_t_ep = target_static_epoch

        dt_approx = approx_t_ep - g_ep
        v_unprop = _radec_to_unit_vec(g_ra, g_dec)
        v_prop = _propagate_unit_vec(g_ra, g_dec, g_pmra, g_pmdec, dt_approx)
        v_rev = _propagate_unit_vec(g_ra, g_dec, g_pmra, g_pmdec, -dt_approx)

        # Symmetric three-hypothesis nearest-neighbour association (unbiased wrt PM sign!).
        d_p, i_p = tree.query(v_prop, aperture_arcsec)
        d_u, i_u = tree.query(v_unprop, aperture_arcsec)
        d_r, i_r = tree.query(v_rev, aperture_arcsec)

        best_d = np.minimum(np.minimum(d_p, d_u), d_r)
        matched = np.isfinite(best_d)
        if not np.any(matched):
            continue
        m_idx = np.where(matched)[0]
        # Pick the target index of whichever hypothesis was closest.
        t_idx = np.where(
            (d_p[m_idx] <= d_u[m_idx]) & (d_p[m_idx] <= d_r[m_idx]),
            i_p[m_idx],
            np.where(d_u[m_idx] <= d_r[m_idx], i_u[m_idx], i_r[m_idx]),
        )
        # Recompute exact separations using each matched target row's true epoch (if per-row).
        if t_ep is not None:
            row_ep = t_ep[t_idx]
            row_ep = np.where(
                np.isfinite(row_ep) & (row_ep >= 1990.0) & (row_ep <= 2030.0), row_ep, approx_t_ep
            )
            dt_exact = row_ep - g_ep[m_idx]
            v_p_exact = _propagate_unit_vec(
                g_ra[m_idx], g_dec[m_idx], g_pmra[m_idx], g_pmdec[m_idx], dt_exact
            )
            v_r_exact = _propagate_unit_vec(
                g_ra[m_idx], g_dec[m_idx], g_pmra[m_idx], g_pmdec[m_idx], -dt_exact
            )
        else:
            dt_exact = dt_approx[m_idx]
            v_p_exact = v_prop[m_idx]
            v_r_exact = v_rev[m_idx]

        tv_m = t_vec[t_idx]
        sep_u = _angsep_arcsec_vecs(v_unprop[m_idx], tv_m)
        sep_p = _angsep_arcsec_vecs(v_p_exact, tv_m)
        sep_r = _angsep_arcsec_vecs(v_r_exact, tv_m)

        sep_unprop_all.append(sep_u)
        sep_prop_all.append(sep_p)
        sep_rev_all.append(sep_r)
        dt_all.append(dt_exact)
        n_collected += int(m_idx.size)

    if target_static_epoch is None and target_epoch_col is None:
        if sep_unprop_all:
            su_only = np.concatenate(sep_unprop_all)
            med_u_only: float | None = round(float(np.median(su_only)), 5)
            n_u = int(su_only.size)
        else:
            med_u_only = None
            n_u = 0
        return {
            "status": "warn",
            "diagnosis": "unknown_epoch",
            "reason": (
                "no --epoch, --epoch-col, or hats_coordinate_epoch provided; "
                "skipped PM propagation sign check"
            ),
            "n_high_pm_matches": n_u,
            "capped": n_u >= max_matches,
            "median_sep_unpropagated_arcsec": med_u_only,
        }

    if not sep_prop_all:
        return {
            "status": "warn",
            "n_high_pm_matches": 0,
            "reason": (
                f"no high-PM (mu > {checks.pm_min_mas_yr:g} mas/yr) Gaia counterparts matched "
                f"within {aperture_arcsec:g} arcsec"
            ),
        }

    su = np.concatenate(sep_unprop_all)
    sp = np.concatenate(sep_prop_all)
    sr = np.concatenate(sep_rev_all)
    dt_vec = np.concatenate(dt_all)
    med_u = float(np.median(su))
    med_p = float(np.median(sp))
    med_r = float(np.median(sr))
    med_abs_dt = float(np.median(np.abs(dt_vec)))
    n_m = int(sp.size)

    if med_abs_dt < 0.25:
        status = "pass" if med_p <= 0.25 else "warn"
        diag = "same_epoch_as_gaia"
    elif n_m < 5:
        status = "warn"
        diag = "insufficient_high_pm_matches"
    elif med_p < med_u and med_p <= med_r:
        status = "pass"
        diag = "propagation_shrinks_separation"
    elif med_r < med_u and med_r < med_p:
        status = "fail"
        diag = "flipped_pm_sign_detected"
    else:
        status = "fail"
        diag = "propagation_did_not_shrink_separation"

    return {
        "status": status,
        "diagnosis": diag,
        "n_high_pm_matches": n_m,
        "capped": n_m >= max_matches,
        "median_abs_dt_yr": round(med_abs_dt, 4),
        "median_sep_unpropagated_arcsec": round(med_u, 5),
        "median_sep_propagated_arcsec": round(med_p, 5),
        "median_sep_reversed_sign_arcsec": round(med_r, 5),
        "shrink_ratio": round(med_p / med_u, 4) if med_u > 0 else None,
    }


def _run_layer4(
    cfg: QAConfig,
    props: dict[str, str],
    sample_parts: list[tuple[int, int, Path]],
    schema: pa.Schema | None,
    ra_col: str,
    dec_col: str,
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []

    if schema is None:
        return {"verdict": "FAIL", "issues": ["No readable Parquet schema"], "warnings": []}

    col_set = set(schema.names)
    static_epoch = cfg.epoch
    if static_epoch is None:
        try:
            static_epoch = properties_epoch(props)
        except ValueError as exc:
            warnings.append(f"{exc}; no static epoch is used")

    epoch_col = cfg.epoch_col
    if epoch_col is None:
        for cand in _DEFAULT_EPOCH_CANDIDATES:
            if cand in col_set:
                epoch_col = cand
                break
    if epoch_col is not None and epoch_col not in col_set:
        issues.append(f"Requested epoch column {epoch_col!r} not in schema")
        epoch_col = None

    err_specs = _detect_pos_err_cols(cfg, schema)
    has_2d_corr = "ra_dec_corr" in col_set and (
        ("ra_error" in col_set and "dec_error" in col_set)
        or any(c == "ra_dec_corr" for c, _ in err_specs)
    )
    has_5d_cov = all(c in col_set for c in _GAIA_5D_ERRORS) and all(
        name in col_set for _, _, name in _GAIA_5D_CORRS
    )

    need_cols: list[str] = []
    if epoch_col:
        need_cols.append(epoch_col)
    for c, _ in err_specs:
        if c not in need_cols:
            need_cols.append(c)
    if has_2d_corr and "ra_dec_corr" not in need_cols:
        need_cols.append("ra_dec_corr")
    if has_5d_cov:
        for c in _GAIA_5D_ERRORS:
            if c not in need_cols:
                need_cols.append(c)
        for _, _, c in _GAIA_5D_CORRS:
            if c not in need_cols:
                need_cols.append(c)

    epoch_stats = _ReservoirStats(seed=401)
    epoch_raw_sentinels: dict[str, int] = {}
    epoch_out_of_range = 0
    detected_epoch_fmt: str | None = cfg.epoch_format

    err_stats: dict[str, _ReservoirStats] = {
        c: _ReservoirStats(seed=410 + i) for i, (c, _) in enumerate(err_specs)
    }

    cov2d_checked = 0
    cov2d_non_pd = 0
    cov5d_checked = 0
    cov5d_non_pd = 0

    if need_cols:
        for _, _, ppath in sample_parts:
            for f in _pixel_parquet_files(ppath):
                pf = pq.ParquetFile(f)
                for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=need_cols):
                    df = pl.from_arrow(batch)
                    assert isinstance(df, pl.DataFrame)
                    if df.height == 0:
                        continue

                    if epoch_col:
                        raw_ep = df[epoch_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                        sent_mask = np.zeros(raw_ep.size, dtype=bool)
                        for s in _EPOCH_SENTINELS:
                            hit = np.isfinite(raw_ep) & np.isclose(raw_ep, s, rtol=0.0, atol=1e-6)
                            cnt = int(np.sum(hit))
                            if cnt:
                                key = f"{s:g}"
                                epoch_raw_sentinels[key] = epoch_raw_sentinels.get(key, 0) + cnt
                                sent_mask |= hit
                        # Sentinels say nothing about the format; a batch with no
                        # real value leaves it undecided for the next one.
                        ep_jy, batch_fmt = _epoch_to_jyear(
                            np.where(sent_mask, np.nan, raw_ep),
                            epoch_format=detected_epoch_fmt,
                            col_name=epoch_col,
                        )
                        if batch_fmt is not None:
                            detected_epoch_fmt = batch_fmt
                        valid_ep = ep_jy[~sent_mask]
                        fin_valid = valid_ep[np.isfinite(valid_ep)]
                        if fin_valid.size:
                            epoch_out_of_range += int(
                                np.sum((fin_valid < 1990.0) | (fin_valid > 2030.0))
                            )
                        epoch_stats.update(valid_ep)

                    for c, unit in err_specs:
                        raw_e = df[c].cast(pl.Float64).to_numpy()
                        arcsec = _to_arcsec(raw_e, unit)
                        err_stats[c].update(
                            arcsec,
                            sentinels=_SENTINEL_VALUES,
                            gt_threshold=10.0,
                            count_le_zero=True,
                        )

                    if has_2d_corr:
                        corr = df["ra_dec_corr"].cast(pl.Float64).to_numpy()
                        fin_c = corr[np.isfinite(corr)]
                        if fin_c.size:
                            cov2d_checked += int(fin_c.size)
                            cov2d_non_pd += int(np.sum(np.abs(fin_c) >= 1.0))

                    if has_5d_cov:
                        errs5 = np.column_stack(
                            [df[c].cast(pl.Float64).to_numpy() for c in _GAIA_5D_ERRORS]
                        )
                        corrs5 = [df[c].cast(pl.Float64).to_numpy() for _, _, c in _GAIA_5D_CORRS]
                        ok5 = np.all(np.isfinite(errs5) & (errs5 > 0.0), axis=1)
                        for ca in corrs5:
                            ok5 &= np.isfinite(ca)
                        idx5 = np.where(ok5)[0]
                        if idx5.size:
                            # Sub-batch eigvalsh so 5x5xN stays < 10 MiB.
                            for start in range(0, idx5.size, 32_768):
                                sl = idx5[start : start + 32_768]
                                k = sl.size
                                mat = np.broadcast_to(np.eye(5, dtype=np.float64), (k, 5, 5)).copy()
                                for (r_i, c_i, _), ca in zip(_GAIA_5D_CORRS, corrs5, strict=True):
                                    vals = ca[sl]
                                    mat[:, r_i, c_i] = vals
                                    mat[:, c_i, r_i] = vals
                                min_eig = np.linalg.eigvalsh(mat)[:, 0]
                                cov5d_checked += k
                                cov5d_non_pd += int(np.sum(min_eig <= 0.0))

    # Evaluate epoch diagnostics.
    epoch_report: dict[str, Any] = {
        "static_epoch_jyear": static_epoch,
        "epoch_column": epoch_col,
        "epoch_format": detected_epoch_fmt,
    }
    if epoch_col:
        es = epoch_stats.summary()
        es["raw_sentinels"] = dict(sorted(epoch_raw_sentinels.items()))
        es["out_of_1990_2030"] = epoch_out_of_range
        epoch_report.update(es)
        if epoch_out_of_range > 0:
            frac_oor = epoch_out_of_range / max(1, epoch_stats.finite)
            msg = (
                f"Epoch column {epoch_col!r} has {epoch_out_of_range} value(s) "
                f"({frac_oor:.2%}) outside [1990, 2030]"
            )
            if frac_oor > 0.05:
                issues.append(msg)
            else:
                warnings.append(msg)
        if epoch_raw_sentinels:
            warnings.append(f"Epoch sentinels detected in {epoch_col!r}: {epoch_raw_sentinels}")

    # Evaluate positional errors.
    err_report: dict[str, Any] = {}
    for c, unit in err_specs:
        st = err_stats[c]
        summary = st.summary()
        summary["unit_in"] = unit
        summary["unit_reported"] = "arcsec"
        summary["le_zero_count"] = st.le_zero
        summary["gt_10arcsec_count"] = st.gt_threshold
        tail_rate = st.gt_threshold / max(1, st.finite)
        summary["gt_10arcsec_fraction"] = round(tail_rate, 6)
        err_report[c] = summary
        if tail_rate > 0.50:
            issues.append(f"Positional error {c!r} has {tail_rate:.1%} values > 10 arcsec")
        elif tail_rate > 0.05:
            warnings.append(
                f"Positional error {c!r} has {tail_rate:.1%} extreme-tail values > 10 arcsec"
            )
        if st.le_zero > 0:
            warnings.append(f"Positional error {c!r} has {st.le_zero} non-positive (<= 0) values")

    # Evaluate covariance PD.
    cov_report: dict[str, Any] = {
        "cov2d_checked": cov2d_checked,
        "cov2d_non_pd": cov2d_non_pd,
        "cov5d_checked": cov5d_checked,
        "cov5d_non_pd": cov5d_non_pd,
    }
    if cov2d_non_pd > 0:
        frac2 = cov2d_non_pd / max(1, cov2d_checked)
        msg = (
            f"2D positional correlation non-PD (|ra_dec_corr| >= 1): {cov2d_non_pd}/{cov2d_checked}"
        )
        (issues if frac2 > 0.01 else warnings).append(msg)
    if cov5d_non_pd > 0:
        frac5 = cov5d_non_pd / max(1, cov5d_checked)
        msg = f"5D astrometric covariance non-PD: {cov5d_non_pd}/{cov5d_checked} ({frac5:.4%})"
        (issues if frac5 > 0.01 else warnings).append(msg)

    # Gaia PM-sign physics test.
    pm_report: dict[str, Any] | None = None
    if cfg.gaia_ref is not None:
        pm_report = _run_gaia_pm_check(
            target_parts=sample_parts,
            target_ra_col=ra_col,
            target_dec_col=dec_col,
            target_static_epoch=static_epoch,
            target_epoch_col=epoch_col,
            target_epoch_format=detected_epoch_fmt,
            gaia_root=cfg.gaia_ref,
            checks=cfg.gaia_checks,
        )
        if pm_report.get("status") == "fail":
            issues.append(
                f"Gaia high-PM epoch propagation failed ({pm_report.get('diagnosis')}): "
                f'median sep unprop={pm_report.get("median_sep_unpropagated_arcsec")}", '
                f'prop={pm_report.get("median_sep_propagated_arcsec")}", '
                f'rev={pm_report.get("median_sep_reversed_sign_arcsec")}"'
            )
        elif pm_report.get("status") == "warn":
            warnings.append(
                f"Gaia PM check warning: {pm_report.get('reason') or pm_report.get('diagnosis')}"
            )

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "epoch": epoch_report,
        "positional_errors": err_report,
        "covariance_pd": cov_report,
        "gaia_pm_sign_check": pm_report,
        "issues": issues,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Layer 5: Photometry, units, morphology & colour-locus
# --------------------------------------------------------------------------- #
def _select_phot_and_err_cols(
    cfg: QAConfig, schema: pa.Schema
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(numeric_phot_cols, numeric_err_cols, string_phot_cols)``."""
    col_set = set(schema.names)
    phot_cols: list[str] = []
    err_cols: list[str] = []
    str_phot: list[str] = []

    if cfg.phot_cols:
        for c in cfg.phot_cols:
            if c not in col_set:
                continue
            dt = schema.field(c).type
            if _is_arrow_numeric(dt):
                phot_cols.append(c)
            elif _is_arrow_string_or_binary(dt):
                str_phot.append(c)
    else:
        for fld in schema:
            name = fld.name
            if _PHOT_NAME_RE.search(name) and not _PHOT_EXCLUDE_RE.search(name):
                if _is_arrow_numeric(fld.type):
                    phot_cols.append(name)
                elif _is_arrow_string_or_binary(fld.type):
                    str_phot.append(name)

    if cfg.err_cols:
        for c in cfg.err_cols:
            if c in col_set and _is_arrow_numeric(schema.field(c).type):
                err_cols.append(c)
    else:
        for fld in schema:
            name = fld.name
            if (
                _ERR_NAME_RE.search(name)
                and not _ERR_EXCLUDE_RE.search(name)
                and _is_arrow_numeric(fld.type)
                and any(
                    tok in name.lower()
                    for tok in ("mag", "flux", "mpro", "psf", "kron", "aper", "cmodel", "ivar")
                )
            ):
                err_cols.append(name)

    # A column given a kind goes only to that kind's checks.
    kinds = cfg.column_kinds
    phot_cols = [c for c in phot_cols if kinds.get(c, "mag") in _PHOT_KINDS]
    str_phot = [c for c in str_phot if kinds.get(c, "mag") in _PHOT_KINDS]
    err_cols = [c for c in err_cols if kinds.get(c, "phot_error") in _PHOT_ERR_KINDS]
    for fld in schema:
        kind = kinds.get(fld.name)
        if kind in _PHOT_KINDS and fld.name not in phot_cols and fld.name not in str_phot:
            if _is_arrow_numeric(fld.type):
                phot_cols.append(fld.name)
            elif _is_arrow_string_or_binary(fld.type):
                str_phot.append(fld.name)
        elif kind in _PHOT_ERR_KINDS and fld.name not in err_cols and _is_arrow_numeric(fld.type):
            err_cols.append(fld.name)
    return phot_cols, err_cols, str_phot


def _is_ivar_col(cfg: QAConfig, name: str) -> bool:
    kind = cfg.column_kinds.get(name)
    return kind == "phot_ivar" if kind is not None else _is_ivar(name)


def _is_mag_col(cfg: QAConfig, name: str) -> bool:
    kind = cfg.column_kinds.get(name)
    return kind == "mag" if kind is not None else _is_mag_column(name)


def _ndet_bucket(arr: np.ndarray) -> np.ndarray:
    """Map nDetections/nStackDetections into bucket codes: 0:null/neg, 1:==0, 2:==1, 3:==2, 4:>=3."""
    out = np.zeros(arr.size, dtype=np.int8)
    fin = np.isfinite(arr)
    out[fin & (arr == 0)] = 1
    out[fin & (arr == 1)] = 2
    out[fin & (arr == 2)] = 3
    out[fin & (arr >= 3)] = 4
    return out


_NDET_LABELS = ("null_or_neg", "eq_0", "eq_1", "eq_2", "ge_3")


def _gaia_epochs(
    gdf: pl.DataFrame, epoch_col: str | None, declared: float | None
) -> np.ndarray | None:
    """Each Gaia row's epoch: its ``ref_epoch`` column, else the declared one.

    ``None`` when neither is known; a row with neither is NaN.
    """
    if epoch_col is None:
        return None if declared is None else np.full(gdf.height, declared, dtype=np.float64)
    ep = gdf[epoch_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    good = np.isfinite(ep) & (ep > 1990.0)
    return np.where(good, ep, np.nan if declared is None else declared)


def _run_gaia_colour_locus(
    target_parts: list[tuple[int, int, Path]],
    target_ra_col: str,
    target_dec_col: str,
    target_static_epoch: float | None,
    target_epoch_col: str | None,
    target_epoch_format: str | None,
    phot_cols: list[str],
    gaia_root: Path,
    checks: GaiaChecks,
) -> dict[str, Any]:
    """Bright-star colour-locus median/MAD sanity check against Gaia G.

    Gaia stars with ``checks.locus_g_min < G < checks.locus_g_max`` are moved
    to each target row's epoch (its ``target_epoch_col`` value, else
    ``target_static_epoch``) when both epochs are known, and matched within
    ``checks.locus_radius_arcsec``; a star without proper motion (either
    component missing) stays where it is. With an epoch unknown, positions
    are compared as they are, and the report says so.
    """
    if not phot_cols:
        return {"status": "skipped", "reason": "no numeric photometric columns"}

    gaia_props = read_properties(gaia_root) or {}
    g_ra_col = gaia_props.get("hats_col_ra") or "ra"
    g_dec_col = gaia_props.get("hats_col_dec") or "dec"
    gaia_epoch = _parse_static_epoch(gaia_props)
    gaia_parts = list_hats_pixels(gaia_root)
    if not gaia_parts:
        return {"status": "warn", "reason": "no partitions in --gaia-ref"}
    g_files0 = _pixel_parquet_files(gaia_parts[0][2])
    if not g_files0:
        return {"status": "warn", "reason": "no parquet files in --gaia-ref"}
    g_names = set(pq.read_schema(g_files0[0]).names)
    g_mag_col = (
        "phot_g_mean_mag"
        if "phot_g_mean_mag" in g_names
        else ("Gmag" if "Gmag" in g_names else None)
    )
    if g_mag_col is None:
        return {"status": "warn", "reason": "Gaia ref missing phot_g_mean_mag / Gmag"}
    pmra_col = "pmra" if "pmra" in g_names else ("pmRA" if "pmRA" in g_names else None)
    pmdec_col = "pmdec" if "pmdec" in g_names else ("pmDE" if "pmDE" in g_names else None)
    g_epoch_col = "ref_epoch" if "ref_epoch" in g_names else None
    has_pm = pmra_col is not None and pmdec_col is not None

    g_cols = [g_ra_col, g_dec_col, g_mag_col]
    if pmra_col and pmdec_col:
        g_cols.extend([pmra_col, pmdec_col])
    if g_epoch_col:
        g_cols.append(g_epoch_col)

    bands = list(phot_cols)
    t_cols = [target_ra_col, target_dec_col, *bands]
    if target_epoch_col:
        t_cols.append(target_epoch_col)
    color_samples: dict[str, list[np.ndarray]] = {b: [] for b in bands}
    max_matches = checks.max_matches
    radius = checks.locus_radius_arcsec
    n_matched_total = 0
    dt_used: list[np.ndarray] = []
    g_lo, g_hi = checks.locus_g_min, checks.locus_g_max

    for order, pix, ppath in target_parts:
        if n_matched_total >= max_matches:
            break
        ov_gaia = _overlapping_cells(order, pix, gaia_parts)
        if not ov_gaia:
            continue
        g_frames: list[pl.DataFrame] = []
        for _, _, gp in ov_gaia:
            for gf in _pixel_parquet_files(gp):
                for batch in pq.ParquetFile(gf).iter_batches(
                    batch_size=_BATCH_SIZE, columns=g_cols
                ):
                    gdf = pl.from_arrow(batch)
                    assert isinstance(gdf, pl.DataFrame)
                    gdf = gdf.filter(
                        pl.col(g_ra_col).cast(pl.Float64).is_finite()
                        & pl.col(g_dec_col).cast(pl.Float64).is_finite()
                        & (pl.col(g_mag_col).cast(pl.Float64) > g_lo)
                        & (pl.col(g_mag_col).cast(pl.Float64) < g_hi)
                    )
                    if gdf.height:
                        g_frames.append(gdf)
        if not g_frames:
            continue
        gdf_all = pl.concat(g_frames, how="vertical_relaxed")
        g_ra = gdf_all[g_ra_col].cast(pl.Float64).to_numpy()
        g_dec = gdf_all[g_dec_col].cast(pl.Float64).to_numpy()
        g_mag = gdf_all[g_mag_col].cast(pl.Float64).to_numpy()
        known_ep = _gaia_epochs(gdf_all, g_epoch_col, gaia_epoch)
        if has_pm and known_ep is not None:
            assert pmra_col is not None and pmdec_col is not None
            pmr = gdf_all[pmra_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
            pmd = gdf_all[pmdec_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
            # No proper motion (either component missing): the star is static.
            moving = np.isfinite(pmr) & np.isfinite(pmd) & np.isfinite(known_ep)
            pmr = np.where(moving, pmr, 0.0)
            pmd = np.where(moving, pmd, 0.0)
            g_ep = np.where(moving, known_ep, 0.0)
            mu_max = float(np.max(np.hypot(pmr, pmd))) if pmr.size else 0.0
        else:
            moving = np.zeros(g_ra.size, dtype=bool)
            pmr = pmd = g_ep = np.zeros(g_ra.size)
            mu_max = 0.0
        v_static = _radec_to_unit_vec(g_ra, g_dec)

        for tf in _pixel_parquet_files(ppath):
            if n_matched_total >= max_matches:
                break
            for batch in pq.ParquetFile(tf).iter_batches(batch_size=_BATCH_SIZE, columns=t_cols):
                tdf = pl.from_arrow(batch)
                assert isinstance(tdf, pl.DataFrame)
                tra = tdf[target_ra_col].cast(pl.Float64).to_numpy()
                tdec = tdf[target_dec_col].cast(pl.Float64).to_numpy()
                ok = _valid_radec(tra, tdec)
                if not np.any(ok):
                    continue
                ok_rows = np.where(ok)[0]
                t_ep = np.full(ok_rows.size, np.nan)
                if target_epoch_col:
                    raw = tdf[target_epoch_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                    t_ep, _ = _epoch_to_jyear(
                        raw[ok_rows], epoch_format=target_epoch_format, col_name=target_epoch_col
                    )
                    t_ep = np.where(
                        np.isfinite(t_ep) & (t_ep >= 1990.0) & (t_ep <= 2030.0), t_ep, np.nan
                    )
                if target_static_epoch is not None:
                    t_ep = np.where(np.isfinite(t_ep), t_ep, target_static_epoch)
                t_vec = _radec_to_unit_vec(tra[ok], tdec[ok])
                tree = _NearestTarget(t_vec)
                known = np.isfinite(t_ep)
                if np.any(moving) and np.any(known):
                    # Associate at the batch's median epoch with a radius wide
                    # enough for the epoch spread, then measure each pair at
                    # its own target row's epoch.
                    approx = float(np.median(t_ep[known]))
                    spread = float(np.max(np.abs(t_ep[known] - approx)))
                    wide = radius + mu_max * spread / 1000.0
                    v_g = _propagate_unit_vec(
                        g_ra, g_dec, pmr, pmd, np.where(moving, approx - g_ep, 0.0)
                    )
                    dists, idx = tree.query(v_g, wide)
                    g_hit = np.where(np.isfinite(dists))[0]
                    t_hit = idx[g_hit]
                    row_ep = np.where(known[t_hit], t_ep[t_hit], approx)
                    dt = np.where(moving[g_hit], row_ep - g_ep[g_hit], 0.0)
                    v_exact = _propagate_unit_vec(
                        g_ra[g_hit], g_dec[g_hit], pmr[g_hit], pmd[g_hit], dt
                    )
                    close = _angsep_arcsec_vecs(v_exact, t_vec[t_hit]) <= radius
                    g_hit, t_hit, dt = g_hit[close], t_hit[close], dt[close]
                    dt_used.append(dt[moving[g_hit]])
                else:
                    dists, idx = tree.query(v_static, radius)
                    g_hit = np.where(np.isfinite(dists))[0]
                    t_hit = idx[g_hit]
                if not g_hit.size:
                    continue
                n_matched_total += int(g_hit.size)
                ok_idx = ok_rows[t_hit]
                g_sub = g_mag[g_hit]
                for b in bands:
                    b_vals = tdf[b].cast(pl.Float64).to_numpy()[ok_idx]
                    valid_b = np.isfinite(b_vals) & (np.abs(b_vals) < 90.0)
                    if np.any(valid_b):
                        color_samples[b].append(b_vals[valid_b] - g_sub[valid_b])

    band_reports: dict[str, Any] = {}
    locus_warnings: list[str] = []
    for b in bands:
        if not color_samples[b]:
            continue
        arr = np.concatenate(color_samples[b])
        if arr.size < 5:
            continue
        med = float(np.median(arr))
        mad = float(1.4826 * np.median(np.abs(arr - med)))
        band_reports[b] = {
            "n_bright_stars": int(arr.size),
            "median_band_minus_G": round(med, 4),
            "mad_sigma": round(mad, 4),
        }
        if abs(med) > checks.locus_max_abs_median or mad > checks.locus_max_mad:
            locus_warnings.append(
                f"Colour locus {b} - G looks anomalous (median={med:.2f}, MAD={mad:.2f})"
            )

    epochs_known = (
        has_pm
        and (gaia_epoch is not None or g_epoch_col is not None)
        and (target_static_epoch is not None or target_epoch_col is not None)
    )
    dts = np.concatenate(dt_used) if dt_used else np.empty(0)
    common = {
        "n_matched": n_matched_total,
        "capped": n_matched_total >= max_matches,
        "gaia_epoch": gaia_epoch,
        "target_epoch": target_epoch_col or target_static_epoch,
        "proper_motion_applied": epochs_known,
        "median_abs_dt_yr": round(float(np.median(np.abs(dts))), 3) if dts.size else 0.0,
    }
    if not epochs_known:
        common["reason_not_propagated"] = "Gaia proper motions not applied: " + (
            "the Gaia reference has no pmra/pmdec"
            if not has_pm
            else "the Gaia or target epoch is unknown"
        )
    if not band_reports:
        return {
            "status": "warn",
            **common,
            "bands": {},
            "reason": (
                f"no bright ({g_lo:g} < G < {g_hi:g}) magnitude-like matches for colour locus"
            ),
        }
    return {
        "status": "warn" if locus_warnings else "pass",
        **common,
        "bands": band_reports,
        "warnings": locus_warnings,
    }


def _run_layer5(
    cfg: QAConfig,
    sample_parts: list[tuple[int, int, Path]],
    schema: pa.Schema | None,
    ra_col: str,
    dec_col: str,
    epochs: dict[str, Any],
) -> dict[str, Any]:
    """Photometry checks; ``epochs`` is layer 4's epoch report (static, column, format)."""
    issues: list[str] = []
    warnings: list[str] = []

    if schema is None:
        return {"verdict": "FAIL", "issues": ["No readable Parquet schema"], "warnings": []}

    phot_cols, err_cols, str_phot_cols = _select_phot_and_err_cols(cfg, schema)
    if str_phot_cols:
        issues.append(
            f"String-typed photometric column(s) cannot be audited numerically: {str_phot_cols}"
        )

    col_set = set(schema.names)
    morph_cols = [c for c in _MORPH_CANDIDATES if c in col_set]
    ndet_cols = [c for c in ("nDetections", "nStackDetections") if c in col_set]

    # For --ps1-ndet-audit, restrict finite-photometry check strictly to true magnitude bands
    # (never count/std/min/max helper columns like *MeanPSFMagNpt).
    ps1_mag_cols: list[str] = []
    if cfg.ps1_ndet_audit:
        if cfg.phot_cols or cfg.column_kinds:
            ps1_mag_cols = [c for c in phot_cols if _is_mag_col(cfg, c)] or list(phot_cols)
        else:
            ps1_mag_cols = [
                c
                for c in schema.names
                if _PS1_MAG_COL_RE.match(c) and _is_arrow_numeric(schema.field(c).type)
            ]
            if not ps1_mag_cols:
                ps1_mag_cols = [c for c in phot_cols if _is_mag_col(cfg, c)]
            for c in ps1_mag_cols:
                if c not in phot_cols:
                    phot_cols.append(c)
    ps1_mag_set = set(ps1_mag_cols)

    need_cols: list[str] = []
    for c in [*phot_cols, *err_cols, *morph_cols, *(ndet_cols if cfg.ps1_ndet_audit else [])]:
        if c not in need_cols:
            need_cols.append(c)

    phot_stats = {c: _ReservoirStats(seed=500 + i) for i, c in enumerate(phot_cols)}
    err_stats = {c: _ReservoirStats(seed=600 + i) for i, c in enumerate(err_cols)}
    morph_num_stats: dict[str, _ReservoirStats] = {}
    morph_str_counts: dict[str, dict[str, int]] = {}
    for i, c in enumerate(morph_cols):
        if _is_arrow_numeric(schema.field(c).type):
            morph_num_stats[c] = _ReservoirStats(seed=700 + i)
        else:
            morph_str_counts[c] = {}

    # PS1 nDetections / nStackDetections finite-photometry matrix.
    ps1_matrix: dict[str, dict[str, dict[str, int]]] = {}
    if cfg.ps1_ndet_audit:
        for nc in ndet_cols:
            ps1_matrix[nc] = {lbl: {"rows": 0, "with_finite_phot": 0} for lbl in _NDET_LABELS}

    if need_cols:
        for _, _, ppath in sample_parts:
            for f in _pixel_parquet_files(ppath):
                pf = pq.ParquetFile(f)
                for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=need_cols):
                    df = pl.from_arrow(batch)
                    assert isinstance(df, pl.DataFrame)
                    if df.height == 0:
                        continue
                    any_fin_phot = np.zeros(df.height, dtype=bool)
                    for c in phot_cols:
                        arr = df[c].cast(pl.Float64).to_numpy()
                        phot_stats[c].update(arr, sentinels=_SENTINEL_VALUES)
                        if cfg.ps1_ndet_audit and c in ps1_mag_set:
                            fin_real = (
                                np.isfinite(arr)
                                & (~np.isclose(arr, -999.0, atol=1e-4))
                                & (~np.isclose(arr, -99.0, atol=1e-4))
                            )
                            any_fin_phot |= fin_real
                    for c in err_cols:
                        arr = df[c].cast(pl.Float64).to_numpy()
                        err_stats[c].update(arr, sentinels=_SENTINEL_VALUES, count_le_zero=True)
                    for c, st in morph_num_stats.items():
                        st.update(df[c].cast(pl.Float64).to_numpy(), sentinels=_SENTINEL_VALUES)
                    for c, counts_map in morph_str_counts.items():
                        vc = df[c].cast(pl.String).fill_null("<NULL>").value_counts()
                        for val, cnt in zip(vc[c].to_list(), vc["count"].to_list(), strict=True):
                            counts_map[str(val)] = counts_map.get(str(val), 0) + int(cnt)
                    if cfg.ps1_ndet_audit and ndet_cols:
                        for nc in ndet_cols:
                            buckets = _ndet_bucket(df[nc].cast(pl.Float64).to_numpy())
                            for b_code, lbl in enumerate(_NDET_LABELS):
                                m = buckets == b_code
                                cnt = int(np.sum(m))
                                if cnt:
                                    ps1_matrix[nc][lbl]["rows"] += cnt
                                    ps1_matrix[nc][lbl]["with_finite_phot"] += int(
                                        np.sum(m & any_fin_phot)
                                    )

    phot_report: dict[str, Any] = {}
    mag_like_cols: list[str] = []
    for c in phot_cols:
        s = phot_stats[c].summary()
        phot_report[c] = s
        if s["finite"] == 0 and s["total"] > 0:
            warnings.append(f"Photometric column {c!r} has 0% finite values")
        if s["sentinels"]:
            warnings.append(f"Photometric column {c!r} contains sentinel values: {s['sentinels']}")
        p50 = s["p50"]
        p99 = s["p99"]
        looks_mag_range = (p50 is not None and 5.0 <= float(p50) <= 32.0) or (
            p99 is not None and 5.0 <= float(p99) <= 35.0
        )
        # A column declared a magnitude is one; a name is trusted only when
        # the values look like magnitudes.
        if cfg.column_kinds.get(c) == "mag" or (
            c not in cfg.column_kinds and _is_mag_column(c) and looks_mag_range
        ):
            mag_like_cols.append(c)

    err_report: dict[str, Any] = {}
    for c in err_cols:
        st = err_stats[c]
        s = st.summary()
        s["le_zero_count"] = st.le_zero
        s["le_zero_fraction"] = round(st.le_zero / max(1, st.finite), 6)
        s["zero_count"] = st.zero
        err_report[c] = s
        # An inverse variance of 0 is the usual "no measurement" (SDSS, DESI, Legacy Surveys);
        # only a negative one is invalid. An error must be positive.
        bad, rel = (st.le_zero - st.zero, "< 0") if _is_ivar_col(cfg, c) else (st.le_zero, "<= 0")
        if bad > 0:
            warnings.append(
                f"Error/ivar column {c!r} has {bad} values {rel} ({bad / max(1, st.finite):.2%})"
            )

    morph_report: dict[str, Any] = {}
    for c, st in morph_num_stats.items():
        morph_report[c] = st.summary()
    for c, counts_map in morph_str_counts.items():
        morph_report[c] = {
            "value_counts": dict(sorted(counts_map.items(), key=lambda kv: -kv[1])[:12])
        }

    ps1_report: dict[str, Any] | None = None
    if cfg.ps1_ndet_audit:
        ps1_report = {"audited_mag_columns": ps1_mag_cols}
        for nc, buckets_map in ps1_matrix.items():
            ps1_report[nc] = {
                lbl: {
                    "rows": info["rows"],
                    "with_finite_phot": info["with_finite_phot"],
                    "finite_phot_fraction": round(info["with_finite_phot"] / info["rows"], 6)
                    if info["rows"] > 0
                    else None,
                }
                for lbl, info in buckets_map.items()
            }
        if not ndet_cols:
            warnings.append(
                "--ps1-ndet-audit requested, but nDetections / nStackDetections not found"
            )

    colour_report: dict[str, Any] | None = None
    if cfg.gaia_ref is not None:
        colour_report = _run_gaia_colour_locus(
            target_parts=sample_parts,
            target_ra_col=ra_col,
            target_dec_col=dec_col,
            target_static_epoch=epochs.get("static_epoch_jyear"),
            target_epoch_col=epochs.get("epoch_column"),
            target_epoch_format=epochs.get("epoch_format"),
            phot_cols=mag_like_cols,
            gaia_root=cfg.gaia_ref,
            checks=cfg.gaia_checks,
        )
        for w in colour_report.get("warnings") or []:
            warnings.append(w)

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "photometry": phot_report,
        "errors_and_ivars": err_report,
        "morphology": morph_report,
        "string_phot_columns": str_phot_cols,
        "ps1_ndet_audit": ps1_report,
        "gaia_colour_locus": colour_report,
        "issues": issues,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Layer 6: End-user usability & ACL
# --------------------------------------------------------------------------- #
def _check_acl_paths(root: Path, expect_acl: str | None) -> dict[str, Any]:
    """Check the world-access mode of every directory and file under ``root``.

    The whole tree is walked (``--sample-parts`` does not limit it): one
    unreadable partition is enough to break a public catalogue. Violations
    are counted exactly and the first :data:`_MAX_LISTED` listed.
    """
    violations: list[dict[str, str]] = []
    n_violations = 0
    n_checked = 0
    root_mode = oct(stat.S_IMODE(os.stat(root).st_mode))

    def check(path: Path, st: os.stat_result) -> None:
        nonlocal n_violations, n_checked
        n_checked += 1
        if expect_acl is None:
            return
        mode = stat.S_IMODE(st.st_mode)
        is_dir = stat.S_ISDIR(st.st_mode)
        if expect_acl == "public":
            req = 0o005 if is_dir else 0o004
            if (mode & req) == req:
                return
            expected = "o+rX" if is_dir else "o+r"
        elif (mode & 0o007) != 0:
            expected = "o-rwx (zero world access)"
        else:
            return
        n_violations += 1
        if len(violations) < _MAX_LISTED:
            violations.append(
                {
                    "path": str(path.relative_to(root)) if path != root else ".",
                    "kind": "dir" if is_dir else "file",
                    "mode": oct(mode),
                    "expected": expected,
                }
            )

    check(root, os.stat(root))
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        for name in sorted(dirnames) + sorted(filenames):
            path = base / name
            try:
                st = os.stat(path)
            except OSError:  # a broken link: there is nothing to read
                continue
            check(path, st)
    return {
        "expect_acl": expect_acl,
        "root_mode": root_mode,
        "paths_checked": n_checked,
        "n_violations": n_violations,
        "violations": violations,
    }


_CONE_RADIUS_ARCSEC = 60.0
#: HEALPix order of the cone's cells; a partition at any order maps onto them.
_CONE_DEPTH = 14


def _valid_radec(r: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.isfinite(r) & np.isfinite(d) & (r >= 0.0) & (r < 360.0) & (np.abs(d) <= 90.0)


def _first_valid_position(
    parts: list[tuple[int, int, Path]], ra_col: str, dec_col: str
) -> tuple[float, float] | None:
    """The first finite, in-range position of ``parts``."""
    for _, _, ppath in parts:
        for f in _pixel_parquet_files(ppath):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=[ra_col, dec_col]):
                df = cast(pl.DataFrame, pl.from_arrow(batch))
                r = df[ra_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                d = df[dec_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                ok = np.flatnonzero(_valid_radec(r, d))
                if ok.size:
                    return float(r[ok[0]]), float(d[ok[0]])
    return None


def _cone_query(
    all_parts: list[tuple[int, int, Path]],
    center: tuple[float, float],
    ra_col: str,
    dec_col: str,
    radius_arcsec: float,
) -> dict[str, Any]:
    """Rows within ``radius_arcsec`` of ``center``, read only from the partitions it overlaps."""
    import astropy.units as u  # noqa: PLC0415
    import cdshealpix  # noqa: PLC0415
    from astropy.coordinates import Angle, Latitude, Longitude  # noqa: PLC0415

    t0 = time.perf_counter()
    ra0, dec0 = center
    cells, _, _ = cdshealpix.nested.cone_search(
        Longitude(ra0 * u.deg),
        Latitude(dec0 * u.deg),
        Angle(radius_arcsec * u.arcsec),
        depth=_CONE_DEPTH,
        flat=True,
    )
    cell_set = {int(c) for c in cells}
    by_order: dict[int, set[int]] = {}
    queried: list[tuple[int, int, Path]] = []
    for order, pix, ppath in all_parts:
        if order <= _CONE_DEPTH:
            hit = pix in by_order.setdefault(
                order, {c >> (2 * (_CONE_DEPTH - order)) for c in cell_set}
            )
        else:
            hit = (pix >> (2 * (order - _CONE_DEPTH))) in cell_set
        if hit:
            queried.append((order, pix, ppath))
    center_vec = _radec_to_unit_vec(np.array([ra0]), np.array([dec0]))
    n_hits = 0
    max_sep = 0.0
    for _, _, ppath in queried:
        for f in _pixel_parquet_files(ppath):
            for batch in pq.ParquetFile(f).iter_batches(
                batch_size=_BATCH_SIZE, columns=[ra_col, dec_col]
            ):
                df = cast(pl.DataFrame, pl.from_arrow(batch))
                r = df[ra_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                d = df[dec_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
                ok = _valid_radec(r, d)
                if not np.any(ok):
                    continue
                vecs = _radec_to_unit_vec(r[ok], d[ok])
                seps = _angsep_arcsec_vecs(vecs, np.broadcast_to(center_vec, vecs.shape))
                within = seps <= radius_arcsec
                if np.any(within):
                    n_hits += int(np.sum(within))
                    max_sep = max(max_sep, float(np.max(seps[within])))
    return {
        "status": "ok",
        "center_deg": [round(ra0, 6), round(dec0, 6)],
        "radius_arcsec": radius_arcsec,
        "partitions_queried": [[o, p] for o, p, _ in queried],
        "n_matches": n_hits,
        "max_sep_arcsec": round(max_sep, 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _run_layer6(
    cfg: QAConfig,
    all_parts: list[tuple[int, int, Path]],
    sample_parts: list[tuple[int, int, Path]],
    schema: pa.Schema | None,
    ra_col: str,
    dec_col: str,
) -> dict[str, Any]:
    issues: list[str] = []
    warnings: list[str] = []
    root = cfg.hats_path

    # 1. Cone search through the partition index: the partitions a 60" cone
    # around a real row overlaps (the row's own and any neighbour the cone
    # reaches, at any order) are found from the HEALPix cells, read, and must
    # return that row; a row stored in the wrong partition is not found.
    cone_report: dict[str, Any] = {"status": "skipped"}
    if schema is not None and ra_col in schema.names and dec_col in schema.names and sample_parts:
        seed = _first_valid_position(sample_parts, ra_col, dec_col)
        if seed is not None:
            try:
                cone_report = _cone_query(all_parts, seed, ra_col, dec_col, _CONE_RADIUS_ARCSEC)
                if cone_report["n_matches"] < 1:
                    cone_report["status"] = "fail"
                    issues.append(
                        "Cone search through the partition index did not return the row "
                        f"at {cone_report['center_deg']}"
                    )
            except Exception as exc:  # noqa: BLE001
                cone_report = {"status": "fail", "error": str(exc)}
                issues.append(f"Cone search through the partition index failed: {exc}")

    # 2. Column projection smoke test.
    proj_report: dict[str, Any] = {"status": "skipped"}
    if schema is not None and ra_col in schema.names and dec_col in schema.names and sample_parts:
        proj_cols = [ra_col, dec_col]
        for extra in schema.names:
            if extra not in proj_cols:
                proj_cols.append(extra)
                break
        try:
            t0 = time.perf_counter()
            sample_file = _pixel_parquet_files(sample_parts[0][2])[0]
            out_df = pl.scan_parquet(sample_file).select(proj_cols).head(100).collect()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if list(out_df.columns) == proj_cols:
                proj_report = {
                    "status": "ok",
                    "columns": proj_cols,
                    "rows_read": out_df.height,
                    "elapsed_ms": elapsed_ms,
                }
            else:
                proj_report = {"status": "fail", "columns": list(out_df.columns)}
                issues.append("Column projection smoke test returned unexpected columns")
        except Exception as exc:  # noqa: BLE001
            proj_report = {"status": "fail", "error": str(exc)}
            issues.append(f"Column projection smoke test failed: {exc}")

    # 3. POSIX mode / ACL check.
    acl_report = _check_acl_paths(root, cfg.expect_acl)
    if acl_report["n_violations"]:
        issues.append(
            f"ACL check (--expect-acl {cfg.expect_acl}) failed on "
            f"{acl_report['n_violations']} of {acl_report['paths_checked']} path(s); "
            f"first: {acl_report['violations'][0]}"
        )

    verdict = "FAIL" if issues else ("WARN" if warnings else "PASS")
    return {
        "verdict": verdict,
        "cone_search": cone_report,
        "column_projection_smoke": proj_report,
        "acl": acl_report,
        "issues": issues,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Report rendering & public entry point
# --------------------------------------------------------------------------- #
def _render_markdown(report: dict[str, Any]) -> str:
    layers = report["layers"]
    lines: list[str] = [
        f"# HATS QA Report: `{report['hats_path']}`",
        "",
        f"- **Overall Verdict**: **{report['overall_verdict']}**",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Elapsed**: `{report['runtime']['elapsed_s']:.2f} s` | **Peak RSS**: `{report['runtime']['peak_rss_mb']:.1f} MiB`",
        "",
        "## Layer Summary",
        "",
        "| Layer | Verdict | Key Findings |",
        "|---|---|---|",
    ]
    labels = [
        ("layer1_structure", "1. HATS v1.0 Structure & Interop"),
        ("layer2_coordinates", "2. Coordinates, HEALPix & Footprint"),
        ("layer3_keys", "3. Native Key Uniqueness"),
        ("layer4_astrometry", "4. Astrometry, Epochs & PM Sign"),
        ("layer5_photometry", "5. Photometry, Units & Colour Locus"),
        ("layer6_usability_acl", "6. Usability & ACL"),
    ]
    for key, title in labels:
        layer = layers[key]
        notes = layer.get("issues") or layer.get("warnings") or ["All checks passed"]
        brief = "; ".join(str(n) for n in notes[:2]).replace("|", "/")
        lines.append(f"| {title} | **{layer['verdict']}** | {brief} |")

    # Detailed sections per layer
    l1 = layers["layer1_structure"]
    lines.extend(
        [
            "",
            "## Layer 1 — HATS v1.0 Structure & Interop",
            f"- Properties: `{l1.get('properties_file')}` (`hats_version={l1.get('hats_version')}`, `hats_ordering={l1.get('hats_ordering')}`)",
            f"- Partitions: declared={l1.get('declared_partitions')}, on_disk={l1.get('disk_partitions')}, missing={l1.get('missing_on_disk')}, orphan={l1.get('orphan_on_disk')}, overlaps={l1.get('n_overlaps')}",
            f"- Row count: sum(footers)={l1.get('sum_parquet_rows')}, hats_nrows={l1.get('declared_nrows')}, exact_match={l1.get('nrows_match')}",
            f"- Uniform schema: `{l1.get('uniform_schema')}` ({l1.get('n_columns')} columns)",
            f"- String-typed photometric columns: `{[c['column'] for c in l1.get('string_phot_columns', [])]}`",
            f"- Interop: polars=`{l1.get('interop', {}).get('polars_scan_parquet', {}).get('status')}`, xmatcher=`{l1.get('interop', {}).get('xmatcher', {}).get('status')}`, lsdb=`{l1.get('interop', {}).get('lsdb_open_catalog', {}).get('status')}`, hats=`{l1.get('interop', {}).get('hats_read_hats', {}).get('status')}`",
        ]
    )

    l2 = layers["layer2_coordinates"]
    lines.extend(
        [
            "",
            "## Layer 2 — Coordinates, HEALPix & Footprint",
            f"- Scanned `{l2.get('partitions_scanned')}/{l2.get('partitions_total')}` partitions (`{l2.get('rows_checked')}` rows)",
            f"- Non-finite: NaN RA={l2.get('nan_ra')}, Inf RA={l2.get('inf_ra')}, NaN Dec={l2.get('nan_dec')}, Inf Dec={l2.get('inf_dec')}",
            f"- Range violations: RA<0={l2.get('ra_lt_0')}, RA==360={l2.get('ra_eq_360')}, RA>360={l2.get('ra_gt_360')}, Dec<-90={l2.get('dec_lt_m90')}, Dec>90={l2.get('dec_gt_90')}",
            f"- Out-of-partition points: `{l2.get('out_of_partition')}` | `_healpix_29` mismatches: `{l2.get('hp29_mismatches')}`",
            f"- MOC sky fraction: `{l2.get('moc_sky_fraction')}` | Dec range: `{l2.get('dec_range_deg')}`",
        ]
    )

    l3 = layers["layer3_keys"]
    lines.extend(
        [
            "",
            "## Layer 3 — Native Key Uniqueness",
            f"- ID columns: `{l3.get('id_columns')}` | Mode: `{l3.get('cross_partition_mode')}`",
            f"- Nulls: `{l3.get('null_rows')}` | Empty strings: `{l3.get('empty_string_rows')}` | Within-part dups: `{l3.get('within_partition_duplicates')}` | Cross-part dups: `{l3.get('cross_partition_duplicates')}`",
        ]
    )

    l4 = layers["layer4_astrometry"]
    lines.extend(
        [
            "",
            "## Layer 4 — Astrometry, Epochs & PM-Sign Physics",
            f"- Epoch: `{l4.get('epoch')}`",
            f"- Covariance PD: `{l4.get('covariance_pd')}`",
        ]
    )
    if l4.get("gaia_pm_sign_check") is not None:
        lines.append(f"- Gaia PM-sign check: `{l4['gaia_pm_sign_check']}`")

    l5 = layers["layer5_photometry"]
    lines.extend(
        [
            "",
            "## Layer 5 — Photometry, Units, Morphology & Colour Locus",
            f"- Audited `{len(l5.get('photometry', {}))}` photometric col(s), `{len(l5.get('errors_and_ivars', {}))}` error/ivar col(s)",
        ]
    )
    if l5.get("photometry"):
        lines.extend(
            [
                "",
                "| Band | Finite % | min | p01 | p50 | p99 | max | Sentinels |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for col, st in l5["photometry"].items():
            fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "—"  # noqa: E731
            lines.append(
                f"| `{col}` | {100.0 * st['finite_fraction']:.1f}% | {fmt(st['min'])} | {fmt(st['p01'])} | "
                f"{fmt(st['p50'])} | {fmt(st['p99'])} | {fmt(st['max'])} | `{st['sentinels']}` |"
            )
    if l5.get("ps1_ndet_audit"):
        lines.extend(["", "### PS1 `nDetections` / `nStackDetections` Finite-Photometry Matrix"])
        for nc, bmap in l5["ps1_ndet_audit"].items():
            lines.append(f"- `{nc}`: `{bmap}`")
    if l5.get("gaia_colour_locus"):
        lines.append(f"- Gaia colour locus: `{l5['gaia_colour_locus']}`")

    l6 = layers["layer6_usability_acl"]
    lines.extend(
        [
            "",
            "## Layer 6 — End-User Usability & ACL",
            f"- Cone search: `{l6.get('cone_search')}`",
            f"- Column projection smoke: `{l6.get('column_projection_smoke')}`",
            f"- ACL (`expect={l6.get('acl', {}).get('expect_acl')}`): root mode `{l6.get('acl', {}).get('root_mode')}`, violations=`{l6.get('acl', {}).get('n_violations', 0)}` of `{l6.get('acl', {}).get('paths_checked')}` paths",
        ]
    )
    lines.append("")
    return "\n".join(lines)


def qa_hats(
    hats_path: str | Path,
    output_dir: str | Path,
    *,
    id_cols: Sequence[str] | None = None,
    phot_cols: Sequence[str] | None = None,
    err_cols: Sequence[str] | None = None,
    epoch: float | None = None,
    epoch_col: str | None = None,
    epoch_format: str | None = None,
    gaia_ref: str | Path | None = None,
    sample_parts: int | None = None,
    expect_acl: str | None = None,
    ps1_ndet_audit: bool = False,
    ra_col: str | None = None,
    dec_col: str | None = None,
    column_kinds: Mapping[str, str] | None = None,
    gaia_checks: GaiaChecks | None = None,
) -> dict[str, Any]:
    """Run the 6-layer Per-HATS QA suite and write ``qa_report.json`` + ``QA_REPORT.md``.

    ``err_cols`` are photometric error or inverse-variance columns.
    ``column_kinds`` maps a column to a :data:`COLUMN_KINDS` key, which
    decides the checks that read it (positional error columns and their unit
    are given this way); ``gaia_checks`` holds the thresholds of the
    ``gaia_ref`` checks. Returns the full report dictionary
    (``report["overall_verdict"]`` is ``"PASS"``, ``"WARN"``, or ``"FAIL"``).
    """
    root = Path(hats_path).expanduser().resolve()
    if not root.is_dir():
        raise CrossMatchError(f"HATS path does not exist or is not a directory: {root}")
    out_dir = Path(output_dir).expanduser()
    assert_writable(out_dir, "qa-hats output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    if expect_acl is not None and expect_acl not in ("public", "private"):
        raise CrossMatchError(f"Invalid expect_acl={expect_acl!r}; expected 'public' or 'private'.")
    if epoch is not None and (not math.isfinite(epoch) or not (1900.0 <= epoch <= 2100.0)):
        raise CrossMatchError(f"Invalid epoch={epoch!r}; expected Julian year in [1900, 2100].")
    if epoch_format is not None and epoch_format not in ("jyear", "mjd", "jd"):
        raise CrossMatchError(
            f"Invalid epoch_format={epoch_format!r}; expected 'jyear', 'mjd', or 'jd'."
        )
    kinds = {str(c).strip(): str(k).strip() for c, k in (column_kinds or {}).items()}
    unknown = sorted({k for k in kinds.values() if k not in COLUMN_KINDS})
    if unknown or "" in kinds:
        raise CrossMatchError(
            f"Invalid column kind(s) {unknown or ['']}; expected one of {sorted(COLUMN_KINDS)}."
        )
    gaia_path: Path | None = None
    if gaia_ref is not None:
        gaia_path = Path(gaia_ref).expanduser().resolve()
        if not gaia_path.is_dir():
            raise CrossMatchError(f"--gaia-ref directory does not exist: {gaia_path}")

    cfg = QAConfig(
        hats_path=root,
        output_dir=out_dir,
        id_cols=[c.strip() for c in (id_cols or []) if c.strip()],
        phot_cols=[c.strip() for c in (phot_cols or []) if c.strip()],
        err_cols=[c.strip() for c in (err_cols or []) if c.strip()],
        column_kinds=kinds,
        gaia_checks=gaia_checks or GaiaChecks(),
        epoch=epoch,
        epoch_col=epoch_col,
        epoch_format=epoch_format,
        gaia_ref=gaia_path,
        sample_parts=sample_parts,
        expect_acl=expect_acl,
        ps1_ndet_audit=ps1_ndet_audit,
        ra_col=ra_col,
        dec_col=dec_col,
    )

    t0 = time.perf_counter()
    layer1, props, all_parts, schema, resolved_ra, resolved_dec = _run_layer1(cfg)
    sampled = _select_sample_partitions(all_parts, cfg.sample_parts)

    layer2 = _run_layer2(props, all_parts, sampled, schema, resolved_ra, resolved_dec)
    layer3 = _run_layer3(cfg, props, sampled, schema)
    layer4 = _run_layer4(cfg, props, sampled, schema, resolved_ra, resolved_dec)
    layer5 = _run_layer5(cfg, sampled, schema, resolved_ra, resolved_dec, layer4.get("epoch") or {})
    layer6 = _run_layer6(cfg, all_parts, sampled, schema, resolved_ra, resolved_dec)

    layers = {
        "layer1_structure": layer1,
        "layer2_coordinates": layer2,
        "layer3_keys": layer3,
        "layer4_astrometry": layer4,
        "layer5_photometry": layer5,
        "layer6_usability_acl": layer6,
    }
    overall = _worst_verdict(*(layer["verdict"] for layer in layers.values()))
    report: dict[str, Any] = {
        "hats_path": str(root),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_verdict": overall,
        "layer_verdicts": {k: v["verdict"] for k, v in layers.items()},
        "runtime": {
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "peak_rss_mb": _peak_rss_mb(),
            "partitions_total": len(all_parts),
            "partitions_sampled": len(sampled),
        },
        "layers": layers,
    }

    (out_dir / "qa_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=False, default=str) + "\n",
        encoding="utf-8",
    )
    (out_dir / "QA_REPORT.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


__all__ = ["COLUMN_KINDS", "GaiaChecks", "QAConfig", "qa_hats"]
