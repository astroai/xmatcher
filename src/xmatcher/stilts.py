"""Candidate pairs from the STILTS ``tmatch2`` command (``engine="stilts"``).

Positions go to STILTS as temporary FITS files and row numbers come back;
:func:`xmatcher.matchers.sky_match` reduces and joins them as for every engine.
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from . import capabilities
from .exceptions import StiltsError

if TYPE_CHECKING:
    from .matchers import MatchSpec
    from .sources import CatalogueSource

logger = logging.getLogger(__name__)

# Well-known locations of the ``stilts`` wrapper shipped with TOPCAT.
_TOPCAT_STILTS_CANDIDATES = (
    "/Applications/TOPCAT.app/Contents/Resources/app/stilts",
    "~/Applications/TOPCAT.app/Contents/Resources/app/stilts",
)


def _resolve_base_command(stilts_cmd_base: str | None) -> list[str] | None:
    """Return the argv prefix to invoke STILTS, or None if unavailable."""
    if stilts_cmd_base:
        try:
            return shlex.split(stilts_cmd_base)
        except ValueError:
            return None
    if shutil.which("stilts"):
        return ["stilts"]
    jar = os.getenv("STILTS_JAR")
    if jar and Path(jar).is_file() and shutil.which("java"):
        return ["java", "-jar", jar]
    for candidate in _TOPCAT_STILTS_CANDIDATES:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return [str(path)]
    return None


def stilts_available(stilts_cmd_base: str | None = None) -> bool:
    return _resolve_base_command(stilts_cmd_base) is not None


def _build_command(
    base: list[str],
    task: str,
    params: dict[str, Any],
    java_opts: str | None,
    tmpdir: str | None,
) -> list[str]:
    cmd = list(base)
    opts = shlex.split(java_opts) if java_opts else []
    if tmpdir:
        opts.append(f"-Djava.io.tmpdir={tmpdir}")
    if Path(base[0]).name == "java":
        cmd[1:1] = opts
    else:
        # The ``stilts`` script hands what follows a leading -J to java.
        cmd += [f"-J{opt}" for opt in opts]
    cmd.append(task)
    for key, value in params.items():
        if value is not None:
            cmd.append(f"{key}={value}")
    return cmd


def _run_stilts(
    base: list[str],
    task: str,
    params: dict[str, Any],
    java_opts: str | None = None,
    tmpdir: str | None = None,
) -> None:
    cmd = _build_command(base, task, params, java_opts, tmpdir)
    logger.debug("Running STILTS: %s", " ".join(shlex.quote(a) for a in cmd))
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, errors="replace")
    except FileNotFoundError as exc:
        raise StiltsError(f"STILTS executable not found: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise StiltsError(
            f"STILTS task '{task}' failed (exit {exc.returncode}):\n{(exc.stderr or '').strip()}"
        ) from exc


def _great_circle_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Great-circle separation in arcsec."""
    lon1, lat1, lon2, lat2 = (
        np.radians(np.asarray(a, dtype=float)) for a in (ra1, dec1, ra2, dec2)
    )
    haversine = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))) * 3600.0


def stilts_pairs(
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left: pl.DataFrame,
    right: pl.DataFrame,
    spec: MatchSpec,
    *,
    stilts_cmd_base: str | None = None,
    java_opts: str | None = None,
    tmpdir: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair ``spec`` admits, from STILTS ``tmatch2``: row numbers and separations.

    STILTS reads only row numbers, positions and, for ``match_method="scaled-positional-errors"``, each row's
    error radius: ``max_normalized_offset`` times its positional error, so that its
    ``sep <= err1 + err2`` rule is xmatcher's. The error radius is capped at
    the search radius: STILTS bins the sky by the largest error, which one
    corrupted row would otherwise blow up.
    """
    capabilities.require("stilts", capabilities.spec_features(spec), error=StiltsError)
    base = _resolve_base_command(stilts_cmd_base)
    if base is None:
        raise StiltsError(
            "engine='stilts' needs STILTS: put `stilts` on PATH, or set STILTS_JAR to "
            "stilts.jar with Java installed."
        )
    if tmpdir is not None:
        tmpdir = os.path.expandvars(os.path.expanduser(tmpdir))
        if not os.path.isdir(tmpdir):
            raise StiltsError(f"The tmpdir of STILTS, '{tmpdir}', is not a folder.")
    empty = np.zeros(0, dtype=np.int64)
    if not left.height or not right.height:
        return empty, empty, np.zeros(0)

    from astropy.table import Table

    from .positions import _pos_sigma_arcsec

    radius = float(spec.radius_arcsec)
    scaled = spec.match_method == "scaled-positional-errors"
    sides, limits = [], []
    for frame, src in ((left, left_src), (right, right_src)):
        columns = {
            "row": np.arange(frame.height, dtype=np.int64),
            "ra": frame[src.ra_column].cast(pl.Float64).to_numpy(),
            "dec": frame[src.dec_column].cast(pl.Float64).to_numpy(),
        }
        if scaled:
            sigma = _pos_sigma_arcsec(frame, src)
            if sigma is None:
                raise StiltsError(
                    f"match_method={spec.match_method!r} needs positional errors for '{src.name}'."
                )
            limits.append(spec.max_normalized_offset * sigma)
            columns["err"] = np.minimum(limits[-1], radius)
        sides.append(columns)
    with tempfile.TemporaryDirectory(prefix="xmatcher_stilts_", dir=tmpdir) as tmp:
        params: dict[str, Any] = {}
        for n, columns in enumerate(sides, start=1):
            path = Path(tmp) / f"in{n}.fits"
            Table(columns).write(path)
            params |= {
                f"in{n}": str(path),
                f"ifmt{n}": "fits",
                f"values{n}": " ".join(name for name in columns if name != "row"),
            }
        out = Path(tmp) / "out.fits"
        if not scaled:
            scale = radius
        else:  # only the size of the sky bins
            scale = max(min(radius, sum(float(limit.max()) for limit in limits)), 1e-6)
        params |= {
            "matcher": "skyerr" if scaled else "sky",
            "params": repr(scale),
            "join": "1and2",
            "find": "all",
            "ocmd": "keepcols 'row_1 row_2'",
            "out": str(out),
            "ofmt": "fits",
        }
        _run_stilts(base, "tmatch2", params, java_opts, tmpdir)
        pairs = Table.read(out)
        l_idx, r_idx = (np.asarray(pairs[f"row_{n}"]).astype(np.int64) for n in (1, 2))
    order = np.lexsort((r_idx, l_idx))
    l_idx, r_idx = l_idx[order], r_idx[order]
    seps = _great_circle_arcsec(
        sides[0]["ra"][l_idx], sides[0]["dec"][l_idx], sides[1]["ra"][r_idx], sides[1]["dec"][r_idx]
    )
    if scaled:
        keep = seps <= np.minimum(limits[0][l_idx] + limits[1][r_idx], radius)
        l_idx, r_idx, seps = l_idx[keep], r_idx[keep], seps[keep]
    return l_idx, r_idx, seps
