"""HATS-native crossmatch via xmatcher matchers.

One task per left HATS pixel; right side loads the same pixel plus HEALPix
neighbours for boundary-safe matching. Engines ``fast``/``ray``/…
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

import numpy as np
import polars as pl

from . import _torchsky
from .exceptions import CrossMatchError
from .matchers import _ONE_TO_ONE_FIND_MODES, MatchSpec, sky_match
from .sources import CatalogueSource, is_remote_hats_uri

logger = logging.getLogger(__name__)

# ``find="unique"`` and ``"mutual"`` on the pixel path: every pixel task
# returns all its admitted pairs with these row identities and the pair's
# rank, and the driver reduces them over all pixels (a counterpart near a
# pixel boundary is a candidate of left rows in several pixels).
_LPIX, _LROW = "__xm_left_pix", "__xm_left_row"
_RPIX, _RROW = "__xm_right_pix", "__xm_right_row"
_RANK = "__xm_unique_rank"
_UNIQUE_COLUMNS = (_LPIX, _LROW, _RPIX, _RROW, _RANK)
# A local (non-HATS) right catalogue is sharded by HEALPix pixel; each shard
# row keeps its original row number here, so a task restores the original
# row order (and with it every tie-break) of the shards it reads.
_RORDER = "__xm_right_order"


def _hats_root(src: CatalogueSource, *, task: str = "match") -> Path:
    """Local root of a HATS source: its directory, or the mirror of a remote tree.

    A local path must be a HATS catalogue (a ``properties`` file). ``task``
    names what needs the tree in error messages; only ``"match"`` can point
    at ``engine='ray-union'``, which mirrors remote trees on demand.
    """
    path = src.access_identifier or (str(src.path) if src.path else None)
    if not path:
        raise CrossMatchError(f"No HATS path for '{src.name}'.")
    on_demand = task == "match"
    if is_remote_hats_uri(path):
        # A completed `xmatcher sync` mirror stands in for the remote tree.
        from .mirror import locate_mirrored  # noqa: PLC0415 - mirror imports this module
        from .storage import default_cache_root  # noqa: PLC0415

        try:
            cache_root, rel = locate_mirrored(src, cache_root=default_cache_root())
        except CrossMatchError as exc:
            alternative = (
                ", or use engine='ray-union', which mirrors on demand" if on_demand else ""
            )
            raise CrossMatchError(
                f"Remote HATS catalogue '{src.name}' ({path}) must be mirrored before a "
                f"local {task}: run `xmatcher sync hats:{path}`{alternative}. ({exc})"
            ) from exc
        if str(cache_root).startswith("vos:"):
            alternative = (
                " (or engine='ray-union', which stages vos: trees)"
                if on_demand
                else "; run `xmatcher sync` with a local XMATCHER_CACHE_ROOT"
            )
            raise CrossMatchError(
                f"The mirror of '{src.name}' is on {cache_root}; a local {task} needs a "
                f"local cache root{alternative}."
            )
        return Path(cache_root) / rel
    root = Path(path).expanduser()
    if not root.exists():
        raise CrossMatchError(f"HATS path does not exist: {root}")
    from .io_utils import is_hats_dir  # noqa: PLC0415

    if not is_hats_dir(root):
        raise CrossMatchError(
            f"'{root}' is not a HATS catalogue: a HATS tree is a directory with a "
            "properties file and dataset/Norder=*/Dir=*/Npix=* partitions."
        )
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


def _empty_hats_metadata(root: Path) -> Path:
    """The ``_common_metadata`` holding a zero-partition catalogue's schema.

    A tree without data partitions is an empty catalogue only when its
    properties say so (``hats_nrows=0``); otherwise its data is missing.
    """
    advertised_rows = _read_properties(root).get("hats_nrows", "").strip()
    if advertised_rows != "0":
        stated = f"hats_nrows={advertised_rows}" if advertised_rows else "no hats_nrows"
        raise CrossMatchError(
            f"Catalogue '{root}' is missing its HATS data partitions: it has none and "
            f"declares {stated} (an empty catalogue declares hats_nrows=0)."
        )
    for base in (root / "dataset", root):
        metadata = base / "_common_metadata"
        if metadata.is_file():
            return metadata
    raise CrossMatchError(
        f"Catalogue '{root}' has no data partitions and no _common_metadata giving its schema."
    )


def _empty_hats_frame(root: Path) -> pl.DataFrame:
    """A zero-partition catalogue's schema as an empty frame (see above)."""
    return pl.DataFrame(schema=pl.read_parquet_schema(_empty_hats_metadata(root)))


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


def _with_row_ids(df: pl.DataFrame, pix: int, pix_column: str, row_column: str) -> pl.DataFrame:
    """Tag each row with its pixel and its row number in that pixel."""
    return df.with_columns(
        pl.lit(int(pix), dtype=pl.Int64).alias(pix_column),
        pl.int_range(pl.len(), dtype=pl.Int64).alias(row_column),
    )


def _unique_over_pixels(
    frame: pl.DataFrame, spec: MatchSpec, left_columns: Sequence[str]
) -> pl.DataFrame:
    """One-to-one reduction over the pairs of every pixel (``unique``, ``mutual``).

    *frame* holds every pixel's admitted pairs (and, for outer joins, its left
    rows without any) with the row identities and rank columns. The pairs are
    reduced as :func:`xmatcher.matchers._one_to_one` does in memory, then
    ``filter_expr`` and the join type apply, as in :func:`sky_match`.
    """
    from . import matchers  # noqa: PLC0415

    internal = [c for c in _UNIQUE_COLUMNS if c in frame.columns]
    if _RROW not in frame.columns:
        return frame.drop(internal)
    pairs = frame.filter(pl.col(_RROW).is_not_null())

    def dense(pix: str, row: str) -> np.ndarray:
        # (pixel, row) -> its dense rank in (pixel, row) order: the pixel's
        # offset plus the row, then ranked (as np.unique, without its sort of
        # row tuples, which is ~20x slower at 10^7 pairs).
        sizes = pairs.group_by(pix).agg((pl.col(row).max() + 1).alias("n")).sort(pix)
        starts = sizes["n"].cum_sum() - sizes["n"]
        flat = pl.col(pix).replace_strict(sizes[pix], starts, return_dtype=pl.Int64) + pl.col(row)
        return pairs.select(flat.rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()

    keep = matchers._one_to_one(
        dense(_LPIX, _LROW),
        dense(_RPIX, _RROW),
        pairs[matchers.SEP_COLUMN].to_numpy(),
        pairs[_RANK].to_numpy(),
        mutual=spec.find == "mutual",
    )
    kept = pairs[keep]
    if spec.filter_expr and kept.height:
        try:
            kept = (
                pl.SQLContext(tmp=kept)
                .execute(f"SELECT * FROM tmp WHERE {spec.filter_expr}")
                .collect()
            )
        except Exception as exc:
            raise CrossMatchError(f"Invalid filter_expr {spec.filter_expr!r}: {exc}") from exc
    order = [_LPIX, _LROW]
    if spec.join_type == "1and2":
        return kept.sort(order).drop(internal)
    left_ids = frame.select(order).unique()
    unmatched = (
        frame.join(left_ids.join(kept.select(order), on=order, how="anti"), on=order, how="semi")
        .unique(subset=order, keep="first")
        .select([c for c in left_columns if c in frame.columns])
        .sort(order)
    )
    if spec.join_type == "1not2":
        return unmatched.drop([c for c in internal if c in unmatched.columns])
    return pl.concat([kept.sort(order), unmatched], how="diagonal_relaxed").drop(internal)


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
    rank_column: str | None = None,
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
        _rank_column=rank_column,
    )
    return result.collect()


def _shard_right(
    right_all: pl.DataFrame, src: CatalogueSource, order: int
) -> dict[int, pl.DataFrame]:
    """A local right catalogue split by its rows' NESTED pixel at ``order``.

    Each row keeps its original row number in ``_RORDER``.  Non-finite
    coordinates raise here, as a pixel task would.
    """
    from .healpix import healpix  # noqa: PLC0415

    ra = right_all[src.ra_column or "ra"].cast(pl.Float64).to_numpy()
    dec = right_all[src.dec_column or "dec"].cast(pl.Float64).to_numpy()
    pix = healpix(ra, dec, order, label=f"catalogue '{src.name}' (right side)")
    tagged = right_all.with_columns(
        pl.int_range(pl.len(), dtype=pl.Int64).alias(_RORDER), pl.Series("__xm_shard", pix)
    )
    return {
        int(key[0]): shard.drop("__xm_shard")
        for key, shard in tagged.partition_by("__xm_shard", as_dict=True).items()
    }


def _right_shards_for(
    shards: dict[int, Any], shard_order: int, order: int, pix: int, radius_arcsec: float
) -> list[Any]:
    """The shards a left pixel can match: those covering a cap of the match
    radius around its ancestor cell at ``shard_order``."""
    ancestor = int(pix) >> (2 * (int(order) - int(shard_order)))
    cover = _healpix_neighbors(shard_order, ancestor, radius_arcsec=radius_arcsec)
    return [shards[p] for p in cover if p in shards]


def _merge_shards(shards: Sequence[pl.DataFrame], schema: pl.Schema | None) -> pl.DataFrame:
    """Rows of ``shards`` in their original order, without ``_RORDER``."""
    if not shards:
        return pl.DataFrame(schema=schema)
    return pl.concat(shards, how="vertical").sort(_RORDER).drop(_RORDER)


def _checked_pixel_task(
    expected: dict[str, Any] | None, shard_refs: Sequence[Any], *args: Any
) -> pl.DataFrame:
    """:func:`_pixel_task_payload` on a worker checked against the driver,
    with PyTorch limited to the one CPU the task reserves.

    ``shard_refs`` are object refs to the right shards this pixel can match
    (a local right catalogue); Ray resolves only top-level refs, so they are
    fetched here and passed on as the right payload.
    """
    import ray  # noqa: PLC0415

    from . import ray_cluster  # noqa: PLC0415

    ray_cluster.start_task(expected)
    order, pix, path, right_index, right_hats, _, *rest = args
    shards = ray.get(list(shard_refs)) if shard_refs else []
    return _pixel_task_payload(order, pix, path, right_index, right_hats, shards, *rest)


def _pixel_tasks_on_ray(
    left_pixels: list[tuple[int, int, Path]],
    args: tuple[Any, ...],
    right_empty_schema: pl.Schema | None,
    spec: MatchSpec,
    pair_ids: bool = False,
    paths: Sequence[Path] = (),
    shard_order: int = 0,
) -> pl.DataFrame | None:
    """Match each left pixel as a Ray task; ``None`` to run them serially here.

    Only a private local Ray may fall back to the serial path (and only under
    ``fallback_policy='warn'``): a named cluster that fails is an error.
    ``paths`` are the HATS roots the tasks read, checked by the preflight.  A
    local right catalogue arrives as shards (``args[2]``, see
    :func:`_shard_right`): each is put in the object store once and a task
    receives only those of its own margin, not the whole catalogue.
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
        ray_cluster.preflight(ray_mod, session, engine="ray", paths=paths)
        right_index, right_hats, right_shards, *rest = args
        remote_fn: Any = ray_mod.remote(_checked_pixel_task)
        index_ref = ray_mod.put(right_index)
        shard_refs = {pix: ray_mod.put(shard) for pix, shard in (right_shards or {}).items()}
        frames: dict[int, pl.DataFrame] = {}

        def submit(item: tuple[int, tuple[int, int, Path]]) -> Any:
            _, (order, pix, path) = item
            margin = (
                []
                if right_hats
                else _right_shards_for(shard_refs, shard_order, order, pix, spec.radius_arcsec)
            )
            return remote_fn.remote(
                session.expected,
                margin,
                order,
                pix,
                str(path),
                index_ref,
                right_hats,
                None,
                *rest,
                right_empty_schema,
                pair_ids,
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
    right_index: dict[tuple[int, int], str],
    right_hats: bool,
    right_payload: Sequence[pl.DataFrame],
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    right_suffix: str,
    engine: str = "fast",
    right_empty_schema: pl.Schema | None = None,
    pair_ids: bool = False,
) -> pl.DataFrame:
    left_df = _load_pixel_path(Path(left_path))
    if pair_ids:
        left_df = _with_row_ids(left_df, pix, _LPIX, _LROW)
    if right_hats:
        marg = (
            _healpix_neighbors(order, pix, radius_arcsec=spec.radius_arcsec) if right_index else []
        )
        frames = []
        for p in marg:
            if (order, p) not in right_index:
                continue
            frame = _load_pixel_path(Path(right_index[(order, p)]))
            if frame.height > 0:
                frames.append(_with_row_ids(frame, p, _RPIX, _RROW) if pair_ids else frame)
        if frames:
            right_df = pl.concat(frames, how="diagonal_relaxed")
        else:
            right_df = pl.DataFrame(schema=right_empty_schema)
            if pair_ids:
                right_df = _with_row_ids(right_df, -1, _RPIX, _RROW)
    else:
        # The shards of a local right catalogue around this pixel, in the
        # catalogue's row order; they carry their row identities from the
        # driver.
        right_df = _merge_shards(right_payload, right_empty_schema)
    return _match_frames(
        src1,
        src2,
        left_df,
        right_df,
        spec,
        engine,
        right_suffix,
        worker_task=True,
        rank_column=_RANK if pair_ids else None,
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
        or spec.pairwise_epochs
        or spec.diagnostics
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
    # find="unique"/"mutual": pixels return all their admitted pairs (inner,
    # or with their unmatched left rows for the outer joins); the reduction,
    # the filter and the join type apply over all pixels (_unique_over_pixels).
    unique = spec.find in _ONE_TO_ONE_FIND_MODES
    pixel_spec = (
        replace(
            spec,
            find="all",
            filter_expr=None,
            join_type="1and2" if spec.join_type == "1and2" else "all1",
        )
        if unique
        else spec
    )
    right_all = None
    right_empty_schema = None
    right_shards: dict[int, pl.DataFrame] | None = None
    shard_order = min(order for order, _, _ in left_pixels) if left_pixels else 0
    if right_root is not None:
        right_empty_schema = _pixel_schema(right_root, right_pixels)
    else:
        right_lf = local_lf2 if local_lf2 is not None else src2.lazy()
        right_all = right_lf.collect() if left_pixels else right_lf.limit(0).collect()
        if unique:
            right_all = _with_row_ids(right_all, -1, _RPIX, _RROW)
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
        empty = _match_frames(
            src1,
            src2,
            pl.DataFrame(schema=_pixel_schema(left_root, left_inventory)),
            right_all.head(0) if right_all is not None else pl.DataFrame(schema=right_empty_schema),
            spec,
            eng,
            right_suffix,
            worker_task=True,
        )
        return empty.drop([c for c in _UNIQUE_COLUMNS if c in empty.columns])

    right_idx_str = {(order, pix): str(path) for order, pix, path in right_pixels}
    if right_all is not None:
        right_empty_schema = right_all.schema
        right_shards = _shard_right(right_all, src2, shard_order)
        right_all = None  # the shards hold the rows now

    def finish(frame: pl.DataFrame) -> pl.DataFrame:
        if not unique:
            return frame
        left_columns = [*_pixel_schema(left_root, left_inventory).names(), _LPIX, _LROW]
        return _unique_over_pixels(frame, spec, left_columns)

    if eng == "ray":
        args = (right_idx_str, right_hats, right_shards, src1, src2, pixel_spec, right_suffix, eng)
        on_ray = _pixel_tasks_on_ray(
            left_pixels,
            args,
            right_empty_schema,
            pixel_spec,
            pair_ids=unique,
            paths=[root for root in (left_root, right_root) if root is not None],
            shard_order=shard_order,
        )
        if on_ray is not None:
            return finish(on_ray)

    results = [
        _pixel_task_payload(
            order,
            pix,
            str(path),
            right_idx_str,
            right_hats,
            []
            if right_shards is None
            else _right_shards_for(right_shards, shard_order, order, pix, spec.radius_arcsec),
            src1,
            src2,
            pixel_spec,
            right_suffix,
            eng,
            right_empty_schema,
            unique,
        )
        for order, pix, path in left_pixels
    ]
    return finish(pl.concat(results, how="diagonal_relaxed"))
