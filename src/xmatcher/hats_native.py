"""HATS-native crossmatch via xmatcher matchers.

One task per left HATS pixel; right side loads the same pixel plus HEALPix
neighbours for boundary-safe matching. Engines ``fast``/``zone``/``ray``/…
and matchers ``sky``/``skyerr``/``skyellipse`` are honored. Outer joins
(``1or2``, …) materialize both sides then call :func:`sky_match` once.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl

from . import _torchsky
from .exceptions import CrossMatchError
from .matchers import MatchSpec, sky_match
from .sources import CatalogueSource, is_remote_hats_uri

logger = logging.getLogger(__name__)


def _hats_root(src: CatalogueSource) -> Path:
    path = src.access_identifier or (str(src.path) if src.path else None)
    if not path:
        raise CrossMatchError(f"No HATS path for '{src.name}'.")
    if is_remote_hats_uri(path):
        # A completed `xmatcher sync` mirror stands in for the remote tree.
        from .mirror import locate_mirrored  # noqa: PLC0415 - mirror imports this module
        from .storage import default_cache_root  # noqa: PLC0415

        try:
            cache_root, rel = locate_mirrored(src, cache_root=default_cache_root())
        except CrossMatchError as exc:
            raise CrossMatchError(
                f"Remote HATS catalogue '{src.name}' ({path}) must be mirrored before a "
                f"local match: run `xmatcher sync hats:{path}`, or use "
                f"engine='ray-union', which mirrors on demand. ({exc})"
            ) from exc
        if str(cache_root).startswith("vos:"):
            raise CrossMatchError(
                f"The mirror of '{src.name}' is on {cache_root}; a local match needs a "
                "local cache root (or engine='ray-union', which stages vos: trees)."
            )
        return Path(cache_root) / rel
    root = Path(path).expanduser()
    if not root.exists():
        raise CrossMatchError(f"HATS path does not exist: {root}")
    from .community import assert_sync_complete  # noqa: PLC0415

    assert_sync_complete(root)
    return root


def _read_properties(root: Path) -> dict[str, str]:
    props: dict[str, str] = {}
    for name in ("hats.properties", "properties"):  # HATS v1.0 before legacy v0
        p = root / name
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()
        break
    return props


def _ra_dec_columns(src: CatalogueSource, root: Path) -> tuple[str, str]:
    ra = src.ra_column
    dec = src.dec_column
    if ra and dec:
        return ra, dec
    props = _read_properties(root)
    ra = ra or props.get("hats_col_ra") or "ra"
    dec = dec or props.get("hats_col_dec") or "dec"
    return ra, dec


def list_hats_pixels(root: Path) -> list[tuple[int, int, Path]]:
    """Return ``(order, pixel, path)`` for each Npix partition under root."""
    dataset = root / "dataset"
    base = dataset if dataset.exists() else root
    found: list[tuple[int, int, Path]] = []
    for npix_dir in sorted(base.glob("Norder=*/Dir=*/Npix=*")):
        if npix_dir.is_dir():
            try:
                order = int(npix_dir.parent.parent.name.split("=")[1])
                pix = int(npix_dir.name.split("=")[1])
            except Exception:
                continue
            found.append((order, pix, npix_dir))
            continue
        if npix_dir.suffix == ".parquet":
            try:
                order = int(npix_dir.parent.parent.name.split("=")[1])
                pix = int(npix_dir.stem.split("=")[1])
            except Exception:
                continue
            found.append((order, pix, npix_dir))
    return found


def _load_pixel_path(path: Path) -> pl.DataFrame:
    files = _pixel_parquet_files(path)
    if not files:
        return pl.DataFrame()
    return pl.read_parquet(files)


def _pixel_parquet_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else sorted(path.glob("*.parquet"))


def _empty_hats_frame(root: Path) -> pl.DataFrame:
    """Read a zero-partition catalogue's schema and reject missing data."""
    advertised_rows = _read_properties(root).get("hats_nrows")
    if advertised_rows is not None and int(advertised_rows) > 0:
        raise CrossMatchError(f"Catalogue '{root}' is missing its HATS data partitions.")
    for base in (root / "dataset", root):
        metadata = base / "_common_metadata"
        if metadata.is_file():
            return pl.DataFrame(schema=pl.read_parquet_schema(metadata))
    return pl.DataFrame()


def _pixel_schema(root: Path, pixels: Sequence[tuple[int, int, Path]]) -> pl.Schema:
    for _, _, path in pixels:
        if files := _pixel_parquet_files(path):
            return pl.Schema(pl.read_parquet_schema(files[0]))
    return _empty_hats_frame(root).schema


def load_hats_all(src: CatalogueSource) -> pl.DataFrame:
    """Materialize an entire HATS catalogue (outer-join / small-catalog path)."""
    root = _hats_root(src)
    return _load_hats_pixels(root, list_hats_pixels(root))


def _load_hats_pixels(root: Path, pixels: Sequence[tuple[int, int, Path]]) -> pl.DataFrame:
    frames = [_load_pixel_path(path) for _, _, path in pixels]
    frames = [frame for frame in frames if frame.width]
    return pl.concat(frames, how="diagonal_relaxed") if frames else _empty_hats_frame(root)


def _healpix_neighbors(order: int, center_pix: int, *, radius_arcsec: float = 0.0) -> list[int]:
    """Return nested HEALPix pixels covering a cap around ``center_pix``."""
    pix = int(center_pix)
    nside = 2 ** int(order)
    import torch  # noqa: PLC0415 - a dependency of torchsky

    ts_healpix = _torchsky.require("sphere.healpix", "HATS margins")
    cap_covering_pixels = _torchsky.require("catalogs", "HATS margins").cap_covering_pixels
    center = torch.tensor([pix], dtype=torch.int64)
    lon, lat = ts_healpix.pix2ang(nside, center, nest=True, lonlat=True)
    pixrad = ts_healpix.max_pixel_radius(nside, degrees=False)
    radius_rad = min(
        math.pi, math.radians(max(float(radius_arcsec), 0.0) / 3600.0) + (2.0 * pixrad)
    )
    covered = cap_covering_pixels(nside, lon, lat, radius_rad, nest=True)
    return sorted({int(p) for p in covered.tolist()})


def margin_pixels(
    order: int,
    center_pix: int,
    radius_arcsec: float,
    right_pixels: Sequence[int],
) -> list[int]:
    """Right pixels for a left pixel match: covering of the match cap.

    Intersection with ``right_pixels`` is O(cover size), not O(N_right).
    """
    right_set = {int(p) for p in right_pixels}
    if not right_set:
        return []
    return [
        p
        for p in _healpix_neighbors(order, int(center_pix), radius_arcsec=float(radius_arcsec))
        if p in right_set
    ]


def _frame_source(base: CatalogueSource, df: pl.DataFrame) -> CatalogueSource:
    return replace(
        base,
        is_local=True,
        ra_column=base.ra_column or "ra",
        dec_column=base.dec_column or "dec",
        access_method=None,
        path=None,
        _frame=df.lazy(),
    )


def _match_frames(
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_df: pl.DataFrame,
    right_df: pl.DataFrame,
    spec: MatchSpec,
    engine: str,
    right_suffix: str,
    *,
    worker_task: bool = False,
) -> pl.DataFrame:
    lsrc = _frame_source(left_src, left_df)
    rsrc = _frame_source(right_src, right_df)
    if worker_task:
        eng = "fast" if engine in {"auto", "ray"} else engine
    else:
        eng = "fast" if engine == "auto" else engine
    result = sky_match(
        lsrc,
        rsrc,
        lsrc.lazy(),
        rsrc.lazy(),
        spec,
        engine=eng,
        right_suffix=right_suffix,
        # Ray allocates one CPU per pixel task; no nested tree pool.
        _tree_workers=1 if worker_task and engine == "ray" else -1,
    )
    return result.collect()


def _checked_pixel_task(expected: dict[str, Any] | None, *args: Any) -> pl.DataFrame:
    """:func:`_pixel_task_payload` on a worker checked against the driver."""
    from . import ray_cluster  # noqa: PLC0415

    ray_cluster.check_worker(expected)
    return _pixel_task_payload(*args)


def _pixel_tasks_on_ray(
    left_pixels: list[tuple[int, int, Path]],
    args: tuple[Any, ...],
    right_empty_schema: pl.Schema | None,
    spec: MatchSpec,
) -> pl.DataFrame | None:
    """Match each left pixel as a Ray task; ``None`` to run them serially here.

    Only a private local Ray may fall back to the serial path (and only under
    ``fallback_policy='warn'``): a named cluster that fails is an error.
    """
    try:
        import ray as ray_mod  # noqa: PLC0415
    except ImportError as exc:
        if spec.fallback_policy == "error":
            raise CrossMatchError(f"HATS native Ray execution failed: {exc}") from exc
        logger.warning("HATS native Ray unavailable (%s); serial pixel tasks", exc)
        return None
    from . import ray_cluster  # noqa: PLC0415

    try:
        session = ray_cluster.connect(ray_mod, engine="ray")
    except ray_cluster.RayInitError as exc:
        if spec.fallback_policy == "error" or exc.target.remote:
            raise CrossMatchError(f"HATS native Ray execution failed: {exc}") from exc
        logger.warning("HATS native Ray unavailable (%s); serial pixel tasks", exc)
        return None
    try:
        ray_cluster.preflight(ray_mod, session, engine="ray")
        right_index, right_hats, right_all, *rest = args
        remote_fn: Any = ray_mod.remote(_checked_pixel_task)
        index_ref = ray_mod.put(right_index)
        frame_ref = ray_mod.put(right_all)
        frames: dict[int, pl.DataFrame] = {}

        def submit(item: tuple[int, tuple[int, int, Path]]) -> Any:
            _, (order, pix, path) = item
            return remote_fn.remote(
                session.expected,
                order,
                pix,
                str(path),
                index_ref,
                right_hats,
                frame_ref,
                *rest,
                right_empty_schema,
            )

        ray_cluster.run_bounded(
            ray_mod,
            list(enumerate(left_pixels)),
            submit,
            lambda item, frame: frames.__setitem__(item[0], frame),
            settings=session.settings,
            label="HATS native ray",
            request_of=lambda _item: {"CPU": 1.0},
            target=session.target,
        )
        return pl.concat([frames[i] for i in range(len(left_pixels))], how="diagonal_relaxed")
    except Exception as exc:
        # A named cluster that fails must not quietly turn into a serial
        # run on this machine.
        if spec.fallback_policy == "error" or session.target.remote:
            raise CrossMatchError(f"HATS native Ray execution failed: {exc}") from exc
        logger.warning("HATS native Ray unavailable (%s); serial pixel tasks", exc)
        return None
    finally:
        if session.owns:
            # Stop only the cluster this call started.
            ray_mod.shutdown()


def _pixel_task_payload(
    order: int,
    pix: int,
    left_path: str,
    right_index: dict[int, str],
    right_hats: bool,
    right_payload,
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    right_suffix: str,
    engine: str = "fast",
    right_empty_schema: pl.Schema | None = None,
) -> pl.DataFrame:
    left_df = _load_pixel_path(Path(left_path))
    if right_hats:
        marg = (
            _healpix_neighbors(order, pix, radius_arcsec=spec.radius_arcsec) if right_index else []
        )
        frames = [_load_pixel_path(Path(right_index[p])) for p in marg if p in right_index]
        frames = [f for f in frames if f.height > 0]
        if frames:
            right_df = pl.concat(frames, how="diagonal_relaxed")
        else:
            right_df = pl.DataFrame(schema=right_empty_schema)
    else:
        right_df = right_payload
    return _match_frames(
        src1,
        src2,
        left_df,
        right_df,
        spec,
        engine,
        right_suffix,
        worker_task=True,
    )


def hats_native_crossmatch(
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    *,
    engine: str = "fast",
    local_lf1: pl.LazyFrame | None = None,
    local_lf2: pl.LazyFrame | None = None,
    right_suffix: str = "_2",
) -> pl.DataFrame:
    """Crossmatch with real matchers; HATS sides read as parquet pixels."""
    left_hats = src1.access_method == "hats"
    right_hats = src2.access_method == "hats"
    if not left_hats and not right_hats:
        raise CrossMatchError("hats_native_crossmatch requires at least one HATS source")

    eng = (engine or "fast").strip().lower()
    left_root = _hats_root(src1) if left_hats else None
    right_root = _hats_root(src2) if right_hats else None
    left_pixels = list_hats_pixels(left_root) if left_root is not None else []
    right_pixels = list_hats_pixels(right_root) if right_root is not None else []
    if left_root is not None:
        ra, dec = _ra_dec_columns(src1, left_root)
        src1 = replace(src1, ra_column=ra, dec_column=dec)
    if right_root is not None:
        ra, dec = _ra_dec_columns(src2, right_root)
        src2 = replace(src2, ra_column=ra, dec_column=dec)

    needs_global_population = (
        spec.matcher in ("lr", "ml", "xgb", "auf", "macauff")
        or bool(spec.prior_columns)
        or spec.probabilistic
        or bool(spec.extra_distance_cols)
        or spec.target_epoch is not None
        or any(
            _read_properties(root).get("hats_ordering", "NESTED").upper() == "RING"
            for root in (left_root, right_root)
            if root is not None
        )
    )
    if left_hats and right_hats:
        orders = {order for order, _, _ in left_pixels} | {order for order, _, _ in right_pixels}
        # ponytail: the pixel fast path needs one common NESTED order and a
        # fixed angular radius. Global matching is O(N) memory for adaptive
        # tiling/uncertainty; upgrade to interval-based margins with measured
        # right-side uncertainty bounds before partitioning those cases.
        needs_global_population |= len(orders) > 1 or spec.matcher in ("skyerr", "skyellipse")
    can_partition_left = (
        left_root is not None
        and spec.join_type in ("1and2", "all1", "1not2")
        and not needs_global_population
    )

    if not can_partition_left:
        logger.info(
            "HATS native global match (join=%s, matcher=%s, engine=%s): materializing catalogues",
            spec.join_type,
            spec.matcher,
            eng,
        )
        left_df = (
            _load_hats_pixels(left_root, left_pixels)
            if left_root is not None
            else (local_lf1 if local_lf1 is not None else src1.lazy()).collect()
        )
        right_df = (
            _load_hats_pixels(right_root, right_pixels)
            if right_root is not None
            else (local_lf2 if local_lf2 is not None else src2.lazy()).collect()
        )
        return _match_frames(
            src1,
            src2,
            left_df,
            right_df,
            spec,
            eng,
            right_suffix,
            worker_task=False,
        )

    assert left_root is not None
    left_inventory = left_pixels
    right_all = None
    right_empty_schema = None
    if right_root is not None:
        right_empty_schema = _pixel_schema(right_root, right_pixels)
    else:
        right_lf = local_lf2 if local_lf2 is not None else src2.lazy()
        right_all = right_lf.collect() if left_pixels else right_lf.limit(0).collect()
        # Pruning drops left pixels with no right source nearby: only an inner
        # join may lose those rows, and the needed-pixel set is computed at a
        # single order, so a mixed-order left tree is not pruned.  (Target-epoch
        # matches take the global path above, so positions here do not move.)
        if (
            spec.join_type == "1and2"
            and right_all.height > 0
            and len({order for order, _, _ in left_pixels}) == 1
        ):
            import torch  # noqa: PLC0415 - a dependency of torchsky

            ts_hp = _torchsky.require("sphere.healpix", "HATS pruning")
            order0 = left_pixels[0][0]
            ra2_c, dec2_c = src2.ra_column or "ra", src2.dec_column or "dec"
            if ra2_c in right_all.columns and dec2_c in right_all.columns:
                coords = right_all.select(
                    pl.col(ra2_c).cast(pl.Float64), pl.col(dec2_c).cast(pl.Float64)
                ).filter(pl.col(ra2_c).is_finite() & pl.col(dec2_c).is_finite())
                base_pixs = (
                    ts_hp.ang2pix(
                        2 ** int(order0),
                        torch.from_numpy(coords[ra2_c].to_numpy(writable=True)),
                        torch.from_numpy(coords[dec2_c].to_numpy(writable=True)),
                        nest=True,
                        lonlat=True,
                    )
                    .unique()
                    .tolist()
                )
                needed: set[int] = set()
                for bp in base_pixs:
                    needed.update(
                        _healpix_neighbors(order0, int(bp), radius_arcsec=float(spec.radius_arcsec))
                    )
                left_pixels = [p for p in left_pixels if p[1] in needed]

    if not left_pixels:
        return _match_frames(
            src1,
            src2,
            pl.DataFrame(schema=_pixel_schema(left_root, left_inventory)),
            right_all.head(0) if right_all is not None else pl.DataFrame(schema=right_empty_schema),
            spec,
            eng,
            right_suffix,
            worker_task=True,
        )

    right_idx_str = {pix: str(path) for _, pix, path in right_pixels}

    if eng == "ray":
        args = (right_idx_str, right_hats, right_all, src1, src2, spec, right_suffix, eng)
        on_ray = _pixel_tasks_on_ray(left_pixels, args, right_empty_schema, spec)
        if on_ray is not None:
            return on_ray

    results = [
        _pixel_task_payload(
            order,
            pix,
            str(path),
            right_idx_str,
            right_hats,
            right_all,
            src1,
            src2,
            spec,
            right_suffix,
            eng,
            right_empty_schema,
        )
        for order, pix, path in left_pixels
    ]
    return pl.concat(results, how="diagonal_relaxed")
