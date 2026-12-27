"""Adversarial checks for distributed matching, independent of a Ray cluster."""

import dataclasses
import itertools
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from tests.test_ray_union import _pixeled_catalogue
from xmatcher import alignment, hats_native, matchers, positions, ray_union
from xmatcher.exceptions import CrossMatchError, InputError
from xmatcher.hats_properties import hats_dir
from xmatcher.healpix import healpix


def _combos(
    pools, *, max_combinations_per_source=10000, match_method="angular-separation", **kwargs
):
    return ray_union._block_combos(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0]),
        pools,
        10.0,
        max_combinations_per_source,
        centre_label=1,
        cat_labels=list(range(2, len(pools) + 2)),
        match_method=match_method,
        **kwargs,
    )


def test_union_chunk_builds_each_pool_index_once(tmp_path, monkeypatch, counted_search):
    """One torchsky index per pool and task, queried once per block of centre
    rows (scipy's cKDTree was rebuilt per block and queried row by row)."""
    rng = np.random.default_rng(5)
    frame = pl.DataFrame({"ra": rng.uniform(42, 42.01, 30), "dec": rng.uniform(5, 5.01, 30)})
    sources = [_pixeled_catalogue(tmp_path / str(i), str(i), frame, 6) for i in range(3)]
    plan = _plan(sources, tmp_path / "out")
    monkeypatch.setattr(ray_union, "_HUB_BLOCK", 10)
    chunk = next(c for c in plan.chunks if c.center == 2)
    ray_union._run_chunk(plan, chunk)
    # Two lower pools: one leader index for catalogue 1 (queried by 2's pool),
    # then one index per pool for the centre blocks. Each query of a lower pool
    # is followed by one of the matched rows alone, measured from that pool.
    assert counted_search.built == [30, 30, 30, 30, *[10] * 6]
    assert counted_search.queries[::2] == [30, *[10] * 6]
    assert all(n < 15 for n in counted_search.queries[3::2])


def test_union_pairs_use_torchsky_separations_and_radius_rule():
    """Union pairs follow the same search as every other engine: torchsky's
    exact great-circle separations and its inclusive radius, so a pair at
    exactly the radius joins its row set."""
    import torch
    from torchsky.catalogs import match_within

    ra = np.array([1.234567e-4, 2.0e-4, 3.0e-4])
    dec = np.array([0.0, 1.1e-4, -2.0e-4])
    seps = match_within(
        torch.zeros(1, dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        torch.tensor(ra),
        torch.tensor(dec),
        10.0,
    )
    order = np.argsort(seps.right_index.numpy())
    exact = seps.separation_arcsec.numpy()[order]
    sels, got, _, _ = ray_union._block_combos(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0]),
        [(ra, dec)],
        float(exact[1]),  # the middle pair sits exactly on the radius
        10,
        centre_label=1,
        cat_labels=[2],
    )
    assert sels[0].tolist() == [0, 1]
    assert got[0].tolist() == exact[:2].tolist()  # bit-identical separations


def test_union_cap_uses_actual_separations_with_sparse_pool_ids():
    ra = np.array([10.0, 2 / 3600, 20.0, 1 / 3600, 30.0, 3 / 3600])
    sels, seps, _, _ = _combos([(ra, np.zeros(6))], max_combinations_per_source=2)
    assert set(sels[0]) == {1, 3}
    np.testing.assert_allclose(np.sort(seps[0]), [1.0, 2.0], atol=1e-7)


def test_union_rows_are_never_part_of_another_row():
    """A catalogue is null only when it has no mate."""
    near = (np.array([1.0, 2.0]) / 3600, np.zeros(2))
    nothing = (np.array([1.0]), np.zeros(1))
    for cap in (10, 2):
        sels, seps, srcs, _ = _combos([near, nothing, near], max_combinations_per_source=cap)
        rows = list(zip(*(sels[k].tolist() for k in range(3)), strict=True))
        assert rows == [(0, -1, 0), (0, -1, 1), (1, -1, 0), (1, -1, 1)][:cap]
        assert set(srcs) == {"1+2+4"}
        # each catalogue's own separation, not the closest one's
        np.testing.assert_allclose(seps[0], [1.0, 1.0, 2.0, 2.0][:cap], atol=1e-7)
        assert np.isnan(seps[1]).all()
        np.testing.assert_allclose(seps[2], [1.0, 2.0, 1.0, 2.0][:cap], atol=1e-7)


def test_union_cap_is_exact_against_complete_product():
    pools = [
        (np.array([3.0, 1.0, 2.0]) / 3600, np.zeros(3)),
        (np.array([6.0, 4.0, 5.0]) / 3600, np.zeros(3)),
    ]
    _, complete, _, _ = _combos(pools)
    sels, capped, _, _ = _combos(pools, max_combinations_per_source=5)
    assert len(set(zip(sels[0], sels[1], strict=True))) == 5
    closest, kept = (np.sort(np.fmin(seps[0], seps[1])) for seps in (complete, capped))
    np.testing.assert_allclose(kept, closest[:5], atol=1e-7)


def test_union_separation_preserves_sub_milliarcsecond_precision():
    _, seps, _, _ = _combos([(np.array([1e-7]), np.array([0.0]))])
    np.testing.assert_allclose(seps[0], [0.00036], atol=1e-10)


def test_union_ellipse_handles_ra_wrap():
    sels, seps, _, _ = _combos(
        [(np.array([359.9999]), np.array([0.0]))],
        match_method="error-ellipse",
        centre_err=(np.ones(1), np.ones(1), np.zeros(1)),
        pool_errs=[(np.ones(1), np.ones(1), np.zeros(1))],
    )
    assert sels[0].tolist() == [0]
    np.testing.assert_allclose(seps[0], [0.36], atol=1e-8)


def _plan(sources, out, **kwargs):
    options = {
        "sep_arcsec": 1.0,
        "task_rows": 10000,
        "chunk_memory_gib": 1.0,
        "max_combinations_per_source": 1000,
        "out_dir": str(out),
    }
    return ray_union.build_union_plan(sources, **(options | kwargs))


def _wide_pair(tmp_path, columns):
    extra = {f"c{i}": [float(i)] for i in range(columns)}
    return [
        _pixeled_catalogue(
            tmp_path / f"{columns}-{i}",
            f"w{i}",
            pl.DataFrame({"ra": [10.0], "dec": [0.0]} | extra),
            6,
        )
        for i in range(2)
    ]


def test_union_memory_estimates_read_the_column_types(tmp_path):
    """Each task's estimate comes from its own rows and column types, not a
    fixed 64 bytes per row: a wide schema costs more, and the guard compares
    the estimate with --chunk-memory-gib in GiB."""

    narrow = _plan(_wide_pair(tmp_path, 0), tmp_path / "out")
    wide = _plan(_wide_pair(tmp_path, 400), tmp_path / "out")
    chunk = wide.chunks[0]
    assert chunk.est_rows == 2
    # two 1-row pools of 402 float columns, held twice, and one output block
    assert chunk.memory_bytes > 2 * 2 * 402 * 8
    assert chunk.memory_bytes > 10 * narrow.chunks[0].memory_bytes
    largest = max(t.memory_bytes for t in [*wide.chunks, *wide.rest])
    _plan(_wide_pair(tmp_path, 400), tmp_path / "out", chunk_memory_gib=largest / 1024**3)
    with pytest.raises(CrossMatchError, match="from the column types"):
        _plan(
            _wide_pair(tmp_path, 400),
            tmp_path / "out",
            chunk_memory_gib=0.999 * largest / 1024**3,
        )


def test_union_rest_estimate_counts_only_the_partner_positions(tmp_path):
    """A rest task reads its partners' positions only, so a wide partner
    adds little to its estimate (and the task reads only those columns)."""
    narrow = _pixeled_catalogue(tmp_path / "n", "n", pl.DataFrame({"ra": [10.0], "dec": [0.0]}), 6)
    wide = _pixeled_catalogue(
        tmp_path / "w",
        "w",
        pl.DataFrame(
            {"ra": [10.0, 50.0], "dec": [0.0, 0.0]} | {f"c{i}": [1.0, 2.0] for i in range(400)}
        ),
        6,
    )
    third = _pixeled_catalogue(tmp_path / "t", "t", pl.DataFrame({"ra": [50.0], "dec": [0.0]}), 6)
    plan = _plan([narrow, third, wide], tmp_path / "out")
    rest = next(r for r in plan.rest if r.cat == 1)
    assert rest.cand_idx == {2: [1]}
    chunk = next(c for c in plan.chunks if c.key == f"c1-{rest.part_idx:05d}")
    assert rest.memory_bytes < chunk.memory_bytes / 10
    assert ray_union._run_rest(plan, rest)["rows"] == 0  # its one row pairs with w


def test_assemble_block_does_not_allocate_unused_null_frame(monkeypatch):
    cats = [
        ray_union.CataloguePlan(
            "left",
            "",
            "",
            "ra",
            "dec",
            final_cols=["ra", "dec", "id"],
            dtypes={"ra": pl.Float64, "dec": pl.Float64, "id": pl.Int64},
        ),
        ray_union.CataloguePlan(
            "right",
            "",
            "",
            "ra_2",
            "dec_2",
            final_cols=["ra_2", "dec_2", "id_2"],
            dtypes={"ra_2": pl.Float64, "dec_2": pl.Float64, "id_2": pl.Int64},
        ),
    ]
    plan = ray_union.UnionPlan(cats, 1.0, 10, "")

    def unexpected_null_frame(*args, **kwargs):
        raise AssertionError("a nonempty partner frame must not allocate null columns")

    monkeypatch.setattr(ray_union, "_null_cat_frame", unexpected_null_frame)
    result = ray_union._assemble_block(
        plan,
        0,
        pl.DataFrame({"ra": [10.0], "dec": [0.0], "id": [1]}),
        (np.array([10.001]), np.array([0.0])),
        {1: pl.DataFrame({"ra_2": [10.0], "dec_2": [0.0], "id_2": [2]})},
        {1: np.array([0])},
        {1: np.array([0.0])},
        ["1+2"],
        np.array([0]),
    )
    assert result.select("id", "id_2").rows() == [(1, 2)]
    assert result.select("ra", "_union_ra").rows() == [(10.0, 10.001)]


@pytest.mark.parametrize("match_method", ["scaled-positional-errors", "error-ellipse"])
def test_union_plan_errors_never_widen_the_cone(tmp_path, monkeypatch, match_method):
    """The radius is the hard ceiling of every matcher's pair test, so large
    (or corrupt) positional errors cannot reach a pair beyond it: the plan
    reads no partition to measure them and cones stay at the radius."""
    from xmatcher.storage import LocalStorage

    sources = []
    for i, ra in enumerate([0.0, 0.15]):
        src = _pixeled_catalogue(
            tmp_path / str(i), str(i), pl.DataFrame({"ra": [ra], "dec": [0.0], "err": [400.0]}), 12
        )
        sources.append(dataclasses.replace(src, ra_err_column="err", dec_err_column="err"))
    reads = []
    real_read = LocalStorage.read_parquet

    def counted(self, rel, columns=None):
        reads.append(rel)
        return real_read(self, rel, columns)

    monkeypatch.setattr(LocalStorage, "read_parquet", counted)
    plan = _plan(sources, tmp_path / "out", match_method=match_method)
    assert reads == []  # no data read while planning
    assert plan.chunks[0].cand_idx.get(1) is None  # 540" away, radius 1"
    result = ray_union._run_chunk(plan, plan.chunks[0])
    assert result["rows"] == 1  # the centre row alone


def test_union_plan_covers_actual_motion(tmp_path):
    moving = _pixeled_catalogue(
        tmp_path / "a",
        "a",
        pl.DataFrame({"ra": [0.0], "dec": [0.0], "pmra": [360000.0], "pmdec": [0.0]}),
        12,
    )
    moving = dataclasses.replace(moving, epoch=2000.0, pm_ra_column="pmra", pm_dec_column="pmdec")
    fixed = _pixeled_catalogue(
        tmp_path / "b", "b", pl.DataFrame({"ra": [0.9998984794], "dec": [0.0]}), 12
    )
    plan = _plan([moving, fixed], tmp_path / "out", target_epoch=2010.0)
    assert plan.chunks[0].cand_idx.get(1) == [0]
    assert ray_union._run_chunk(plan, plan.chunks[0])["rows"] == 1


def test_union_motion_widens_only_the_moving_partitions_cone(tmp_path):
    """Motion is measured per partition: one fast mover reaches its own
    counterpart, but a static partition elsewhere keeps its narrow cone
    instead of one widened by the catalogue-wide maximum."""
    moving = _pixeled_catalogue(
        tmp_path / "a",
        "a",
        pl.DataFrame(
            {"ra": [0.0, 30.0], "dec": [0.0, 0.0], "pmra": [360000.0, 0.0], "pmdec": [0.0, 0.0]}
        ),
        10,
    )
    moving = dataclasses.replace(moving, epoch=2000.0, pm_ra_column="pmra", pm_dec_column="pmdec")
    fixed = _pixeled_catalogue(
        tmp_path / "b", "b", pl.DataFrame({"ra": [0.9998984794, 30.5], "dec": [0.0, 0.0]}), 10
    )
    plan = _plan([moving, fixed], tmp_path / "out", target_epoch=2010.0)

    def index_of(cat, ra):
        pix = int(healpix(np.array([ra]), np.array([0.0]), 10)[0])
        return next(i for i, p in enumerate(cat.partitions) if p.pix == pix)

    a, b = plan.catalogues
    fast, static = index_of(a, 0.0), index_of(a, 30.0)
    assert a.partitions[fast].motion_deg == pytest.approx(1.0, rel=1e-3)
    assert a.partitions[static].motion_deg == 0.0
    assert [p.motion_deg for p in b.partitions] == [0.0, 0.0]
    by_centre = {c.center_idx: c for c in plan.chunks if c.center == 0}
    # the fast mover reaches its counterpart; a static row 0.5 deg away does not
    assert by_centre[fast].cand_idx.get(1) == [index_of(b, 0.9998984794)]
    assert by_centre[static].cand_idx.get(1) is None
    result = ray_union._run_chunk(plan, by_centre[fast])
    assert result["rows"] == 1
    out = pl.read_parquet(tmp_path / "out" / "chunks" / f"{by_centre[fast].key}.parquet")
    assert out["_src_cats"].to_list() == ["1+2"]


def test_union_motion_bounds_read_only_the_propagation_columns(tmp_path, monkeypatch):
    from xmatcher.storage import LocalStorage

    moving = _pixeled_catalogue(
        tmp_path / "a",
        "a",
        pl.DataFrame(
            {
                "ra": [0.0],
                "dec": [0.0],
                "pmra": [1000.0],
                "pmdec": [0.0],
                "payload": ["x" * 1000],
            }
        ),
        10,
    )
    moving = dataclasses.replace(moving, epoch=2000.0, pm_ra_column="pmra", pm_dec_column="pmdec")
    fixed = _pixeled_catalogue(tmp_path / "b", "b", pl.DataFrame({"ra": [0.0], "dec": [0.0]}), 10)
    reads = []
    real_read = LocalStorage.read_partition

    def recorded(self, rel, schema):
        reads.append(list(schema))
        return real_read(self, rel, schema)

    monkeypatch.setattr(LocalStorage, "read_partition", recorded)
    seen = []

    def bounds(plan, items):
        seen.extend(items)
        return ray_union._local_motion_bounds(plan, items)

    plan = _plan([moving, fixed], tmp_path / "out", target_epoch=2010.0, motion_bounds=bounds)
    assert seen == [(0, 0)]  # the catalogue without proper motion is not read
    assert reads == [["ra", "dec", "pmra", "pmdec"]]
    assert plan.catalogues[0].partitions[0].motion_deg == pytest.approx(10.0 / 3600.0)


def test_union_rejects_positions_that_propagation_makes_non_finite(tmp_path, monkeypatch):
    """A non-finite propagated position is an error (as before propagation),
    never a NaN that the motion bound or the matcher skips."""

    real = alignment._propagate_rows

    def broken(rows, *args, **kwargs):
        ra, dec, covariance = real(rows, *args, **kwargs)
        return np.full_like(ra, np.nan), dec, covariance

    monkeypatch.setattr(alignment, "_propagate_rows", broken)
    moving = _pixeled_catalogue(
        tmp_path / "a",
        "a",
        pl.DataFrame({"ra": [0.0], "dec": [0.0], "pmra": [10.0], "pmdec": [0.0]}),
        10,
    )
    moving = dataclasses.replace(moving, epoch=2000.0, pm_ra_column="pmra", pm_dec_column="pmdec")
    fixed = _pixeled_catalogue(tmp_path / "b", "b", pl.DataFrame({"ra": [0.0], "dec": [0.0]}), 10)
    with pytest.raises(CrossMatchError, match="at epoch 2010.0"):
        _plan([moving, fixed], tmp_path / "out", target_epoch=2010.0)


def _spread_catalogue(path, name, n=24, order=4):
    ra = np.linspace(5.0, 355.0, n)
    dec = np.linspace(-60.0, 60.0, n)
    return _pixeled_catalogue(path, name, pl.DataFrame({"ra": ra, "dec": dec}), order)


def test_union_planner_reads_footers_concurrently(tmp_path, monkeypatch):
    """Footers are read on a thread pool: a planner reading them one after
    another never has two readers in flight and the barrier breaks."""
    import threading

    source = _spread_catalogue(tmp_path / "a", "a")
    barrier = threading.Barrier(2, timeout=10)
    real = ray_union._row_count

    def paired(storage, rel):
        barrier.wait()
        return real(storage, rel)

    monkeypatch.setattr(ray_union, "_row_count", paired)
    plan = _plan([source, source], tmp_path / "out")
    assert sum(p.est_rows for p in plan.catalogues[0].partitions) == 24


def test_union_planner_computes_cell_geometry_per_order(tmp_path, monkeypatch):
    """One cdshealpix call per order, not one per partition."""
    import cdshealpix

    source = _spread_catalogue(tmp_path / "a", "a")
    calls = []

    class Counting:
        def __getattr__(self, name):
            return getattr(cdshealpix, name)

        @staticmethod
        def vertices(pixels, order, **kwargs):
            calls.append(len(pixels))
            return cdshealpix.vertices(pixels, order, **kwargs)

    monkeypatch.setattr(ray_union, "_cdshealpix", lambda: Counting())
    _plan([source, source], tmp_path / "out")
    assert calls == [24, 24]


def test_union_cone_follows_the_partition_not_the_coarsest_one(tmp_path):
    """A deep partition reads its own surroundings even when another input has
    an order-0 partition far away."""
    ra, dec = np.meshgrid(np.linspace(40.0, 50.0, 21), np.linspace(-5.0, 5.0, 21))
    field = pl.DataFrame({"ra": ra.ravel(), "dec": dec.ravel()})
    deep = _pixeled_catalogue(tmp_path / "deep", "deep", field, 5)
    coarse = _pixeled_catalogue(
        tmp_path / "coarse", "coarse", pl.DataFrame({"ra": [200.0], "dec": [60.0]}), 0
    )
    plan = _plan([deep, deep, coarse], tmp_path / "out")
    chunks = [chunk for chunk in plan.chunks if chunk.center == 0]
    assert len(chunks) > 20
    # The partition itself and at most its eight neighbours.
    assert max(len(chunk.cand_idx[1]) for chunk in chunks) <= 9
    assert all(2 not in chunk.cand_idx for chunk in chunks)


def test_cell_radius_reaches_every_position_of_the_cell():
    import cdshealpix

    rng = np.random.default_rng(3)
    for order in (0, 1, 3, 8, 20):
        pixels = np.r_[0, 12 * 4**order - 1, rng.integers(0, 12 * 4**order, 20)]
        parts = [ray_union.PartitionPlan(order, int(pix), "") for pix in pixels]
        inside = (pixels[:, None] << 8) + np.arange(256)
        lon, lat = cdshealpix.healpix_to_lonlat(inside.ravel().astype(np.uint64), order + 4)
        lon0, lat0 = cdshealpix.healpix_to_lonlat(pixels.astype(np.uint64), order)
        points = ray_union.positions._radec_to_xyz(lon.deg, lat.deg).reshape(len(pixels), 256, 3)
        centres = ray_union.positions._radec_to_xyz(lon0.deg, lat0.deg)
        chord = np.linalg.norm(points - centres[:, None], axis=2).max(axis=1)
        reach = np.degrees(2.0 * np.arcsin(chord / 2.0))
        radii = np.asarray(ray_union._cell_radii_deg(parts))
        assert (radii >= reach).all()
        assert (radii <= reach * 1.1).all()  # and no wider than the cell needs


def test_native_hats_handles_different_partition_orders(tmp_path):
    sources = []
    for i, order in enumerate([6, 9]):
        src = _pixeled_catalogue(
            tmp_path / str(i), str(i), pl.DataFrame({"ra": [42.0], "dec": [5.0], "id": [i]}), order
        )
        sources.append(
            dataclasses.replace(src, access_method="hats", access_identifier=str(src.path))
        )
    result = hats_native.hats_native_crossmatch(*sources, matchers.MatchSpec(radius_arcsec=1.0))
    assert result.height == 1
    assert result["id_2"].to_list() == [1]


def test_fof_connects_via_secondary_catalogue():
    from xmatcher import CrossMatch

    frames = [
        pl.DataFrame({"ra": [x / 3600], "dec": [0.0], "id": [i]})
        for i, x in enumerate([0.0, 0.75, 1.5])
    ]
    result = CrossMatch().fof_match(frames, radius_arcsec=1.0)
    assert result["_src_cats"].to_list() == ["1+2+3"]


def test_ray_union_honors_error_and_motion_side_overrides():
    from xmatcher.crossmatch import _side_overrides

    supplied = {
        "ra_err_column_1": "err",
        "pos_err_units_1": "mas",
        "epoch_1": 2000.0,
        "pm_ra_column_1": "pmra",
        "pm_dec_column_1": "pmdec",
    }
    assert _side_overrides(supplied, 1) == {k[:-2]: v for k, v in supplied.items()}


def test_ray_union_rejects_ignored_semantic_options(tmp_path):
    from xmatcher import CrossMatch

    with pytest.raises(CrossMatchError, match="post_match_filter"):
        CrossMatch().union_match(
            ["missing-a", "missing-b"],
            engine="ray-union",
            output_file=tmp_path / "out.hats",
            post_match_filter="ra > 0",
        )


def test_ray_union_rejects_output_overlapping_input(tmp_path):

    src = _pixeled_catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [0.0], "dec": [0.0]}), 2)
    with pytest.raises(CrossMatchError, match="overlap"):
        ray_union.ray_union_match([src, src], sep_arcsec=1.0, output_file=str(src.path))


@pytest.mark.parametrize("radius", [float("nan"), float("inf"), -1.0, 0.0])
def test_union_plan_rejects_nonfinite_or_nonpositive_radius(tmp_path, radius):

    src = _pixeled_catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [0.0], "dec": [0.0]}), 2)
    with pytest.raises(CrossMatchError, match="radius_arcsec"):
        ray_union.build_union_plan(
            [src],
            sep_arcsec=radius,
            task_rows=10000,
            chunk_memory_gib=1.0,
            max_combinations_per_source=1000,
            out_dir=str(tmp_path / "out"),
        )


def test_cli_global_config_can_precede_subcommand():
    from xmatcher.cli import split_subcommand

    assert split_subcommand(["--config", "custom.yaml", "list"]) == (
        "list",
        ["--config", "custom.yaml"],
    )
    assert split_subcommand(["--config", "list", "describe", "gaia"]) == (
        "describe",
        ["--config", "list", "gaia"],
    )


def test_cli_invalid_ranking_weights_fail_loudly(capsys):
    from xmatcher.cli.match import parse_args

    with pytest.raises(SystemExit) as exc:
        parse_args(["a.csv", "b.csv", "--extra-distance-columns", "mag:oops"])
    assert exc.value.code == 2
    assert "invalid weight" in capsys.readouterr().err


def _capture_nway_covariances(monkeypatch) -> list[np.ndarray]:
    """Record each catalogue's position covariance (mas^2) passed to associate_many."""
    import torchsky.catalogs as ts_catalogs

    captured: list[np.ndarray] = []
    original = ts_catalogs.associate_many

    def capture(catalogs, *args, **kwargs):
        captured.extend(c.astrometry.position_cov().numpy() for c in catalogs)
        return original(catalogs, *args, **kwargs)

    monkeypatch.setattr(ts_catalogs, "associate_many", capture)
    return captured


def test_nway_uses_per_axis_uncertainty(monkeypatch):
    from xmatcher import CrossMatch

    captured = _capture_nway_covariances(monkeypatch)
    frame = pl.DataFrame({"ra": [42.0], "dec": [5.0], "err": [1.0]})
    CrossMatch().nway_match(
        [frame, frame],
        radius_arcsec=1.0,
        ra_err_column_1="err",
        dec_err_column_1="err",
        ra_err_column_2="err",
        dec_err_column_2="err",
    )
    # 1 arcsec per axis, as declared: no radial-to-axis rescaling.
    np.testing.assert_allclose(captured, np.full((2, 1, 2, 2), 1e6 * np.eye(2)))


def test_mirrored_cone_keeps_exact_centres_at_tiny_radii():
    from xmatcher.crossmatch import _cone_filter_frame

    for dec in np.linspace(-89.0, 89.0, 50):
        frame = pl.DataFrame({"ra": [42.0], "dec": [dec]})
        assert _cone_filter_frame(frame, "ra", "dec", 42.0, dec, 1e-9).height == 1


def test_union_output_has_valid_coordinates_and_disjoint_tiling(tmp_path):
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude

    a = _pixeled_catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [42.0], "dec": [5.0]}), 3)
    # A secondary-only source lies inside the primary's coarse pixel but is
    # outside the matching radius. Its fine input tile overlaps the hub tile.
    b = _pixeled_catalogue(tmp_path / "b", "b", pl.DataFrame({"ra": [42.1], "dec": [5.0]}), 7)
    out = tmp_path / "out"
    plan = _plan([a, b], out)
    for chunk in plan.chunks:
        ray_union._run_chunk(plan, chunk)
    for rest in plan.rest:
        ray_union._run_rest(plan, rest)
    ray_union._assemble(plan)
    props = hats_native._read_properties(out)
    pixels = hats_native.list_hats_pixels(out)
    assert len(pixels) == 1
    for order, pix, file in pixels:
        frame = pl.read_parquet(file)
        ra, dec = props["hats_col_ra"], props["hats_col_dec"]
        assert frame[ra].null_count() == frame[dec].null_count() == 0
        actual = cdshealpix.lonlat_to_healpix(
            Longitude(frame[ra].to_numpy(), unit="deg"),
            Latitude(frame[dec].to_numpy(), unit="deg"),
            order,
        )
        assert np.all(actual == pix)


def _assembled(sources, out):
    """The union of ``sources`` run in this process, and its files by tile."""
    plan = _plan(sources, out)
    for chunk in plan.chunks:
        ray_union._run_chunk(plan, chunk)
    for rest in plan.rest:
        ray_union._run_rest(plan, rest)
    ray_union._assemble(plan)
    return {
        (order, pix): pl.read_parquet(file)
        for order, pix, file in hats_native.list_hats_pixels(out)
    }


def test_union_tiles_outside_a_deep_first_catalogue_by_row_count(tmp_path, monkeypatch):
    """Rows outside a small, deep catalogue 1 fill coarse tiles, not one file
    per cell of its depth, and split only where they are many."""
    from xmatcher.healpix import healpix29

    rng = np.random.default_rng(1)
    deep = pl.DataFrame({"ra": rng.uniform(40, 41, 30), "dec": rng.uniform(5, 6, 30)})
    sky = pl.DataFrame(
        {
            "ra": np.concatenate([rng.uniform(0, 360, 400), rng.uniform(200, 202, 300)]),
            "dec": np.concatenate(
                [np.degrees(np.arcsin(rng.uniform(-1, 1, 400))), rng.uniform(-1, 1, 300)]
            ),
        }
    )
    sources = [
        _pixeled_catalogue(tmp_path / "deep", "deep", deep, 8),
        _pixeled_catalogue(tmp_path / "angular-separation", "angular-separation", sky, 1),
    ]
    hub = {(o, p) for o, p, _ in hats_native.list_hats_pixels(sources[0].path)}

    for limit in (1_000_000, 100):
        monkeypatch.setattr(ray_union, "_OUTSIDE_TILE_ROWS", limit)
        tiles = _assembled(sources, tmp_path / f"out{limit}")
        assert sum(frame.height for frame in tiles.values()) == 730
        outside = {tile: frame for tile, frame in tiles.items() if tile not in hub}
        assert max(frame.height for frame in outside.values()) <= limit
        assert len(outside) < 60
        if limit > 700:  # 11 whole base cells, and the cells around the hub
            assert sum(order == 0 for order, _ in outside) == 11
        spans = sorted((p << 2 * (29 - o), (p + 1) << 2 * (29 - o)) for o, p in tiles)
        assert all(end <= start for (_, end), (start, _) in itertools.pairwise(spans))
        for (order, pix), frame in tiles.items():
            index = healpix29(frame["_union_ra"].to_numpy(), frame["_union_dec"].to_numpy())
            assert (index >> 2 * (29 - order) == pix).all()
            assert frame["_healpix_29"].to_list() == index.tolist()


def test_union_keeps_input_columns_of_any_name(tmp_path):
    frame = pl.DataFrame({"ra": [42.0], "dec": [5.0], "_hub": [7], "_out": ["x"]})
    far = pl.DataFrame({"ra": [200.0], "dec": [5.0], "_hub": [8], "_out": ["y"]})
    sources = [
        _pixeled_catalogue(tmp_path / str(i), str(i), f, 3) for i, f in enumerate([frame, far])
    ]
    rows = pl.concat(_assembled(sources, tmp_path / "out").values()).sort("_union_ra")
    assert rows.select("_hub", "_out", "_hub_2", "_out_2").rows() == [
        (7, "x", None, None),
        (None, None, 8, "y"),
    ]


def test_native_hats_empty_result_retains_measurement_schema(tmp_path):
    sources = []
    for i, ra in enumerate([42.0, 42.01]):
        src = _pixeled_catalogue(
            tmp_path / str(i), str(i), pl.DataFrame({"ra": [ra], "dec": [5.0], "id": [i]}), 6
        )
        sources.append(
            dataclasses.replace(src, access_method="hats", access_identifier=str(src.path))
        )
    result = hats_native.hats_native_crossmatch(*sources, matchers.MatchSpec(radius_arcsec=1.0))
    assert result.is_empty()
    assert set(result.columns) == {"ra", "dec", "id", "ra_2", "dec_2", "id_2", "sep_arcsec"}


def test_hats_loader_retains_zero_row_partition_schema(tmp_path):
    from tests.test_ray_union import _catalogue

    empty = pl.DataFrame(schema={"ra": pl.Float64, "dec": pl.Float64, "id": pl.String})
    src = _catalogue(tmp_path / "empty", "empty", empty)
    src = dataclasses.replace(src, access_method="hats", access_identifier=str(src.path))
    assert hats_native.load_hats_all(src).schema == empty.schema


def test_sparse_deep_cone_does_not_expand_full_sky():
    # A full-sky cone at order 29 covers >10^18 cells, but only three exist.
    # The covering must stay compressed and intersect actual partitions.
    cat = ray_union.CataloguePlan(
        "sparse",
        "",
        "",
        "ra",
        "dec",
        partitions=[ray_union.PartitionPlan(29, pix, "") for pix in [0, 100, 2**58]],
    )
    got = ray_union._cone_candidate_idx(cat.partitions[0], [cat], [29], 180.0)
    assert got == {0: [0, 1, 2]}


def test_union_rejects_overlapping_input_tiles():
    cat = ray_union.CataloguePlan(
        "overlap",
        "",
        "",
        "ra",
        "dec",
        partitions=[ray_union.PartitionPlan(1, 0, ""), ray_union.PartitionPlan(2, 1, "")],
    )

    with pytest.raises(CrossMatchError, match="overlap"):
        ray_union._partition_index(cat, 2)


def test_union_null_columns_preserve_nested_and_temporal_types(tmp_path):
    frames = [
        pl.DataFrame({"ra": [42.0], "dec": [5.0], "samples": [[1.0, 2.0]]}),
        pl.DataFrame({"ra": [43.0], "dec": [5.0], "samples": [[3.0]]}).with_columns(
            pl.Series("observed", [1], dtype=pl.Datetime("ns", "UTC"))
        ),
    ]
    sources = [_pixeled_catalogue(tmp_path / str(i), str(i), f, 6) for i, f in enumerate(frames)]
    plan = _plan(sources, tmp_path / "out")
    null = ray_union._null_cat_frame(plan.catalogues[1], 1)
    assert null.schema["samples_2"] == pl.List(pl.Float64)
    assert null.schema["observed"] == pl.Datetime("ns", "UTC")
    for chunk in plan.chunks:
        ray_union._run_chunk(plan, chunk)
    for rest in plan.rest:
        ray_union._run_rest(plan, rest)
    assert ray_union._assemble(plan)["rows"] == 2


def test_empty_union_is_readable_hats_with_schema(tmp_path):
    from tests.test_ray_union import _catalogue

    empty = pl.DataFrame(schema={"ra": pl.Float64, "dec": pl.Float64, "id": pl.String})
    source = _catalogue(tmp_path / "empty", "empty", empty)
    out = tmp_path / "out"
    plan = _plan([source], out)
    for chunk in plan.chunks:
        ray_union._run_chunk(plan, chunk)
    assert ray_union._assemble(plan)["rows"] == 0
    assert hats_native._read_properties(out)["hats_nrows"] == "0"
    result = hats_native.load_hats_all(
        dataclasses.replace(source, path=out, access_identifier=str(out))
    )
    assert result.schema["id"] == pl.String
    assert result.height == 0


def test_native_hats_margin_honours_radii_larger_than_adjacent_pixels():
    # A 4-degree radius must reach pixels well beyond the immediate neighbours
    # (an earlier healpy path returned only those, whatever the radius).
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude

    order = 6
    centre = int(
        cdshealpix.lonlat_to_healpix(Longitude(42.0, unit="deg"), Latitude(5.0, unit="deg"), order)[
            0
        ]
    )
    distant = int(
        cdshealpix.lonlat_to_healpix(Longitude(45.0, unit="deg"), Latitude(5.0, unit="deg"), order)[
            0
        ]
    )
    assert distant in hats_native.margin_pixels(order, centre, 4 * 3600, [distant])


def test_nway_empty_result_retains_input_schema():
    from xmatcher import CrossMatch

    left = pl.DataFrame({"ra": [0.0], "dec": [0.0], "id": ["a"]})
    right = pl.DataFrame({"ra": [1.0], "dec": [0.0], "id": ["b"]})
    errors = {f"default_pos_error_arcsec_{i}": 0.1 for i in (1, 2)}
    out = CrossMatch().nway_match([left, right], **errors)
    assert out.schema["id"] == out.schema["id_2"] == pl.String
    assert out.is_empty()


def test_nway_scores_use_propagated_covariance(monkeypatch):
    from xmatcher import CrossMatch

    captured = _capture_nway_covariances(monkeypatch)

    from xmatcher.sources import ASTROMETRIC_COVARIANCE_KEYS

    def propagate(rows, src, *args, covariance=False, **kwargs):
        assert covariance
        transported = np.zeros((rows.height, 2, 2))
        transported[:, 0, 0], transported[:, 1, 1] = 4.0, 16.0
        return rows[src.ra_column].to_numpy(), rows[src.dec_column].to_numpy(), transported

    monkeypatch.setattr(alignment, "_propagate_rows", propagate)
    frame = pl.DataFrame(
        {"ra": [42.0], "dec": [5.0], "pmra": [1.0], "pmdec": [0.0]}
        | {key: [1.0] for key in ASTROMETRIC_COVARIANCE_KEYS[:5]}
        | {key: [0.0] for key in ASTROMETRIC_COVARIANCE_KEYS[5:]}
    )
    covariance = {key: key for key in ASTROMETRIC_COVARIANCE_KEYS}
    params: dict = {}
    for side in (1, 2):
        params |= {
            f"astrometric_covariance_columns_{side}": covariance,
            f"pm_ra_column_{side}": "pmra",
            f"pm_dec_column_{side}": "pmdec",
            f"epoch_{side}": 2016.0,
        }
    CrossMatch().nway_match([frame, frame], target_epoch=2020.0, **params)
    # The full propagated covariance (4 and 16 arcsec^2), not an isotropic average.
    np.testing.assert_allclose(captured, np.full((2, 1, 2, 2), np.diag([4e6, 16e6])))


def test_mirrored_cone_does_not_inflate_tiny_requested_radius():
    from xmatcher.crossmatch import _cone_filter_frame

    frame = pl.DataFrame({"ra": [42.0, 42.0 + 1e-8], "dec": [0.0, 0.0]})
    selected = _cone_filter_frame(frame, "ra", "dec", 42.0, 0.0, 1e-9)
    assert selected.height == 1


def test_union_tuple_cap_handles_products_larger_than_int64():
    pools = [(np.array([1 / 3600]), np.array([0.0])) for _ in range(70)]
    sels, seps, membership, _ = _combos(pools, max_combinations_per_source=1)
    assert all(sep.tolist() == pytest.approx([1.0]) for sep in seps.values())
    assert all(indices.tolist() == [0] for indices in sels.values())
    assert membership[0].count("+") == 70


def test_remote_projection_preserves_coordinates_and_scoring_columns(monkeypatch):
    from xmatcher import CrossMatch, MatchRequest, crossmatch, remote_tap
    from xmatcher.sources import CatalogueSource

    captured = []
    source = CatalogueSource(
        "remote",
        is_local=False,
        access_method="tap",
        access_identifier="t",
        ra_column="ra",
        dec_column="dec",
        ra_err_column="err",
        dec_err_column="err",
        default_columns=["id"],
    )
    req = MatchRequest.from_params(
        "a",
        "b",
        cone_ra_deg=42.0,
        cone_dec_deg=5.0,
        cone_radius_deg=0.1,
        prior_columns=["mag"],
        extra_distance_columns={"colour": 1.0},
    )
    monkeypatch.setattr(crossmatch, "_try_mirrored_cone", lambda *a: None)
    monkeypatch.setattr(
        remote_tap,
        "download_from_tap",
        lambda *a, columns=None, **k: captured.append(columns) or pl.DataFrame(),
    )
    CrossMatch()._download_remote(source, req, side=1)
    assert {"id", "ra", "dec", "err", "mag", "colour"}.issubset(captured[0])


def test_shared_endpoint_is_applied_to_multi_source_resolution():
    from xmatcher.crossmatch import _side_overrides

    assert (
        _side_overrides({"endpoint": "vizier", "endpoint_2": "noirlab"}, 1)["endpoint"] == "vizier"
    )
    assert (
        _side_overrides({"endpoint": "vizier", "endpoint_2": "noirlab"}, 2)["endpoint"] == "noirlab"
    )


def test_nway_requires_declared_scoring_uncertainties():
    from xmatcher import CrossMatch

    frame = pl.DataFrame({"ra": [42.0], "dec": [5.0]})
    with pytest.raises(CrossMatchError, match="positional.*error"):
        CrossMatch().nway_match([frame, frame])


def test_nonlocal_partition_fingerprint_detects_same_size_edits(tmp_path, monkeypatch):
    import shutil

    from xmatcher.storage import Storage

    file = tmp_path / "part"
    file.write_bytes(b"first")

    class Remote(Storage):
        def stage_in(self, rel, local):
            shutil.copyfile(file, local)

    cat = ray_union.CataloguePlan(
        "remote", "vos:test", "", "ra", "dec", partitions=[ray_union.PartitionPlan(0, 0, "part")]
    )
    plan = ray_union.UnionPlan([cat], 1.0, 10, str(tmp_path / "out"))
    monkeypatch.setattr(ray_union, "open_storage", lambda root: Remote())
    first = ray_union._input_fingerprint(plan.catalogues)
    file.write_bytes(b"other")
    assert ray_union._input_fingerprint(plan.catalogues) != first


def test_partition_fingerprint_tracks_individual_files_inside_pixel_directory(tmp_path):
    import os

    pixel = tmp_path / "Npix=4"
    pixel.mkdir()
    leaf = pixel / "part0.snappy.parquet"
    leaf.write_bytes(b"first")
    cat = ray_union.CataloguePlan(
        "catalogue",
        str(tmp_path),
        "",
        "ra",
        "dec",
        partitions=[ray_union.PartitionPlan(0, 4, pixel.name)],
    )
    first = ray_union._input_fingerprint([cat])
    initial_stat = leaf.stat()
    leaf.write_bytes(b"other")
    os.utime(leaf, ns=(initial_stat.st_atime_ns, initial_stat.st_mtime_ns + 1_000_000))

    assert ray_union._input_fingerprint([cat]) != first


class _CountedSearch(positions._SkySearch):
    """A sky index that records its size when built and each query's size."""

    built: list[int] = []
    queries: list[int] = []

    def __init__(self, r_ra, r_dec):
        type(self).built.append(len(r_ra))
        super().__init__(r_ra, r_dec)

    def within(self, l_ra, l_dec, radius_arcsec):
        type(self).queries.append(len(l_ra))
        return super().within(l_ra, l_dec, radius_arcsec)


@pytest.fixture()
def counted_search(monkeypatch):
    _CountedSearch.built = []
    _CountedSearch.queries = []
    monkeypatch.setattr(positions, "_SkySearch", _CountedSearch)
    return _CountedSearch


def test_union_rest_reuses_partner_index_and_writes_empty_checkpoint(
    tmp_path, monkeypatch, counted_search
):
    frame = pl.DataFrame({"ra": [42.0, 42.0001, 42.0002], "dec": [5.0, 5.0, 5.0]})
    sources = [_pixeled_catalogue(tmp_path / str(i), str(i), frame, 6) for i in range(2)]
    plan = _plan(sources, tmp_path / "out")
    rest = ray_union.RestPlan(0, 0, {1: [0]})
    monkeypatch.setattr(ray_union, "_HUB_BLOCK", 1)

    assert ray_union._run_rest(plan, rest)["rows"] == 0
    assert counted_search.built == [3]  # one torchsky index, reused across blocks
    assert counted_search.queries == [1, 1, 1]  # one query per block
    checkpoint = tmp_path / "out" / "chunks" / f"{rest.key}.parquet"
    assert pl.read_parquet(checkpoint).schema == ray_union._empty_union(plan).schema


def test_tap_same_service_best_uses_canonical_matcher(monkeypatch):
    from xmatcher import CrossMatch, MatchRequest, remote_tap
    from xmatcher.sources import CatalogueSource

    left = CatalogueSource(
        "a",
        is_local=False,
        access_method="tap",
        access_identifier="a",
        tap_url="https://example.invalid/tap",
        ra_column="ra",
        dec_column="dec",
    )
    right = dataclasses.replace(left, name="b", access_identifier="b")
    cm = CrossMatch()
    frames = [
        pl.DataFrame({"ra": [42.0], "dec": [5.0]}),
        pl.DataFrame({"ra": [42.0 + 0.2 / 3600, 42.0 + 0.8 / 3600], "dec": [5.0, 5.0]}),
    ]
    monkeypatch.setattr(cm, "_download_remote", lambda src, *a, side, **k: frames[side - 1])
    monkeypatch.setattr(
        remote_tap, "tap_self_join", lambda *a, **k: pytest.fail("server join cannot honour best")
    )
    req = MatchRequest.from_params(
        "a",
        "b",
        engine="fast",
        matches="best",
        cone_ra_deg=42.0,
        cone_dec_deg=5.0,
        cone_radius_deg=0.01,
    )
    monkeypatch.setattr(
        cm.catalogues, "resolve_source", lambda value, *_, **__: {"a": left, "b": right}[value]
    )
    result = cm.crossmatch_request(req)
    assert result.height == 1
    assert result["sep_arcsec"][0] < 0.3


def test_cds_uncertainty_request_uses_canonical_matcher(monkeypatch):
    from xmatcher import CrossMatch, MatchRequest, remote_cds
    from xmatcher.sources import CatalogueSource

    left = CatalogueSource(
        "a", is_local=True, ra_column="ra", dec_column="dec", default_pos_error_arcsec=0.01
    )
    right = dataclasses.replace(
        left, name="b", is_local=False, access_method="cds_xmatch", access_identifier="cat"
    )
    local = pl.DataFrame({"ra": [42.0], "dec": [5.0]})
    left = left.with_frame(local.lazy())
    remote = pl.DataFrame({"ra": [42.0 + 0.5 / 3600], "dec": [5.0]})
    cm = CrossMatch()
    monkeypatch.setattr(cm, "_download_remote", lambda *a, **k: remote)
    monkeypatch.setattr(
        remote_cds,
        "cds_xmatch_local_remote",
        lambda *a, **k: pytest.fail("server cannot honour scaled-positional-errors"),
    )
    req = MatchRequest.from_params("a", "b", engine="fast", match_method="scaled-positional-errors")
    monkeypatch.setattr(
        cm.catalogues, "resolve_source", lambda value, *_, **__: {"a": left, "b": right}[value]
    )
    assert cm.crossmatch_request(req).is_empty()


def test_nway_accepts_explicit_uncertainties_for_every_catalogue(monkeypatch):
    from xmatcher import CrossMatch

    captured = _capture_nway_covariances(monkeypatch)

    frame = pl.DataFrame({"ra": [42.0], "dec": [5.0]})
    result = CrossMatch().nway_match(
        [frame, frame, frame],
        **{f"default_pos_error_arcsec_{i}": i * 0.1 for i in (1, 2, 3)},
    )
    sigma_mas = [np.sqrt(np.diagonal(cov[0])) for cov in captured]
    np.testing.assert_allclose(sigma_mas, [[100.0] * 2, [200.0] * 2, [300.0] * 2])
    # Hypotheses with one or both counterparts; the MAP one holds both.
    assert result.height == 3
    best = result.filter(pl.col("nway_best"))
    assert best.height == 1 and best["ra_3"].null_count() == 0
    assert result["p_match"].is_finite().all()


def test_mirrored_cone_honours_ring_partition_ordering(tmp_path, monkeypatch):
    import cdshealpix

    from xmatcher import mirror
    from xmatcher.crossmatch import _try_mirrored_cone

    source = _pixeled_catalogue(
        tmp_path / "mirror", "mirror", pl.DataFrame({"ra": [42.0], "dec": [5.0]}), 6
    )
    order, nested, file = hats_native.list_hats_pixels(source.path)[0]
    ring = int(cdshealpix.to_ring(np.array([nested], dtype=np.uint64), order)[0])
    ring_file = (
        source.path
        / "dataset"
        / f"Norder={order}"
        / f"Dir={hats_dir(ring)}"
        / f"Npix={ring}.parquet"
    )
    ring_file.parent.mkdir(parents=True, exist_ok=True)
    file.rename(ring_file)
    properties = source.path / "properties"
    properties.write_text(properties.read_text().replace("NESTED", "RING"))
    source = dataclasses.replace(source, is_local=False, access_method="tap")
    monkeypatch.setattr(mirror, "locate_mirrored", lambda *a, **k: (str(source.path), ""))
    result = _try_mirrored_cone(source, None, 42.0, 5.0, 0.01)
    assert result is not None
    assert result.height == 1


@pytest.mark.parametrize(
    "ra,dec,radius", [(np.nan, 5.0, 0.1), (42.0, 95.0, 0.1), (42.0, 5.0, -1.0)]
)
def test_an_impossible_region_is_refused(ra, dec, radius):
    from xmatcher import MatchRequest

    with pytest.raises(CrossMatchError, match="cone_.* must be"):
        MatchRequest("a", "b", cone_ra_deg=ra, cone_dec_deg=dec, cone_radius_deg=radius)


@pytest.mark.parametrize("matches", ["best", "all"])
def test_ray_pixel_task_uses_one_cpu(monkeypatch, matches):
    import ray
    import torch

    from xmatcher import matchers, ray_engine

    calls = []
    real = torch.set_num_threads
    before = torch.get_num_threads()

    def set_threads(n):
        calls.append(n)
        real(n)

    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(ray_engine, "_RAY_PIXEL_BATCH", None)
    function = ray_engine._get_ray_pixel_batch()._function
    xyz = np.array([[1.0, 0.0, 0.0]])
    try:
        left, right, _ = function(
            np.array([0]),
            xyz,
            {0: xyz},
            {0: np.array([0])},
            matchers.MatchSpec(matches=matches),
            0.01,
        )
    finally:
        real(before)
    assert left.tolist() == right.tolist() == [0]
    # One torch thread per Ray task: tasks parallelise across pixels.
    assert calls == [1]


def test_ray_engine_splits_a_dense_pixel_and_keeps_every_pair(monkeypatch):
    """A pixel denser than _MAX_BATCH_ROWS becomes several tasks (one dense
    pixel was one straggler task), and every pair still comes back once."""
    from types import SimpleNamespace

    import ray

    from tests.test_ray_cluster import FakeRay
    from xmatcher import ray_cluster, ray_engine
    from xmatcher.sources import CatalogueSource

    real_fn = ray_engine._get_ray_pixel_batch()._function
    sizes = []

    def recorded(indices, *args):
        sizes.append(len(indices))
        return real_fn(indices, *args)

    fake = FakeRay()
    monkeypatch.setattr(ray, "get", lambda value: value)  # the task's nested refs
    monkeypatch.setattr(ray_engine, "_get_ray_pixel_batch", lambda: fake.remote(recorded))
    monkeypatch.setattr(ray_engine, "_MAX_BATCH_ROWS", 4)
    rng = np.random.default_rng(11)
    ra = 10.0 + rng.uniform(0, 1e-3, 10)
    dec = rng.uniform(0, 1e-3, 10)
    left = pl.DataFrame({"ra": ra, "dec": dec})
    right = pl.DataFrame({"ra": ra + 1e-5, "dec": dec})
    src = CatalogueSource(name="l", is_local=True, ra_column="ra", dec_column="dec")
    session = SimpleNamespace(
        settings=ray_cluster.RaySettings(), expected=None, target=ray_cluster.LOCAL
    )
    spec = matchers.MatchSpec(radius_arcsec=10.0, matches="all")
    li, rj, _ = ray_engine._ray_zone_dispatch(fake, session, left, right, src, src, spec)
    assert sorted(sizes) == [2, 4, 4]
    expected_l, expected_r, _ = matchers._local_match(left, right, src, src, spec)
    assert li.tolist() == expected_l.tolist() and rj.tolist() == expected_r.tolist()


def test_ray_engine_reads_the_pixels_at_the_corner_of_a_batch(monkeypatch):
    """The batch's cone reaches the counterpart's pixel only with a corner:
    ``cdshealpix.cone_search`` left that pixel out and the pair was lost."""
    from types import SimpleNamespace

    import ray

    from tests.test_ray_cluster import FakeRay
    from xmatcher import ray_cluster, ray_engine
    from xmatcher.sources import CatalogueSource

    fake = FakeRay()
    real_fn = ray_engine._get_ray_pixel_batch()._function
    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(ray_engine, "_get_ray_pixel_batch", lambda: fake.remote(real_fn))
    left = pl.DataFrame({"ra": [302.344216, 302.73499], "dec": [40.227349, 38.2295]})
    right = pl.DataFrame({"ra": [302.34394], "dec": [40.228449]})
    src = CatalogueSource(name="l", is_local=True, ra_column="ra", dec_column="dec")
    session = SimpleNamespace(
        settings=ray_cluster.RaySettings(), expected=None, target=ray_cluster.LOCAL
    )
    spec = matchers.MatchSpec(radius_arcsec=10.0, matches="all")
    li, rj, _ = ray_engine._ray_zone_dispatch(fake, session, left, right, src, src, spec)
    assert (li.tolist(), rj.tolist()) == ([0], [0])


def test_native_hats_ray_worker_limits_tree_threads(monkeypatch):
    from xmatcher import hats_native, matchers
    from xmatcher.sources import CatalogueSource

    actual_match = matchers._local_match
    calls = []

    def match(*args, **kwargs):
        calls.append(kwargs.get("workers"))
        return actual_match(*args, **kwargs)

    monkeypatch.setattr(matchers, "_local_match", match)
    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]})
    source = CatalogueSource(name="test", is_local=True, ra_column="ra", dec_column="dec")
    result = hats_native._match_frames(
        source, source, frame, frame, matchers.MatchSpec(), "ray", "_2", worker_task=True
    )
    assert result.height == 1
    assert calls == [1]


def test_native_hats_ray_task_checks_the_worker_and_limits_threads(monkeypatch):
    from xmatcher import hats_native, ray_cluster

    calls = []
    monkeypatch.setattr(ray_cluster, "start_task", lambda expected: calls.append(expected))
    monkeypatch.setattr(hats_native, "_pixel_task_payload", lambda *args: args)
    # The plan and the shards are top-level object refs, resolved by Ray.
    assert hats_native._checked_pixel_task({"python": "3.13"}, "plan", 2, "left", [], "a", "b") == (
        "plan",
        2,
        "left",
        [],
        ("a", "b"),
    )
    assert calls == [{"python": "3.13"}]


def _native_pair(tmp_path, right_is_hats=False, threshold=20):
    from xmatcher.mirror import _write_hats_native
    from xmatcher.sources import CatalogueSource

    rng = np.random.default_rng(17)
    n = 300
    ra = rng.uniform(0, 360, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    left = pl.DataFrame({"id": range(n), "ra": ra, "dec": dec})
    # a twin of every left row 0.5" away, plus a second one for ties
    right = pl.DataFrame(
        {
            "rid": range(2 * n),
            "ra": np.concatenate([ra, ra]) + 0.5 / 3600,
            "dec": np.concatenate([dec, dec]),
        }
    )
    _write_hats_native(
        left, tmp_path / "left", ra_column="ra", dec_column="dec", threshold=threshold
    )
    src1 = CatalogueSource(name="L", is_local=True, path=tmp_path / "left", access_method="hats")
    if right_is_hats:
        _write_hats_native(
            right, tmp_path / "right", ra_column="ra", dec_column="dec", threshold=threshold
        )
        src2 = CatalogueSource(
            name="R", is_local=True, path=tmp_path / "right", access_method="hats"
        )
        return src1, src2, None
    right.write_parquet(tmp_path / "right.parquet")
    src2 = CatalogueSource(
        name="R", is_local=True, path=tmp_path / "right.parquet", ra_column="ra", dec_column="dec"
    )
    return src1, src2, right


def test_native_hats_pixel_tasks_read_only_their_right_margin(tmp_path, monkeypatch):
    """A local right catalogue is sharded by pixel: each left pixel's task
    gets the rows of its margin, not the whole catalogue, and the result
    (ties included) is the global match's."""
    from xmatcher.matchers import MatchSpec

    src1, src2, right = _native_pair(tmp_path)
    spec = MatchSpec(radius_arcsec=2.0, matches="best")
    expected = hats_native.hats_native_crossmatch(src1, src2, spec, engine="fast")
    seen = []
    real = hats_native._pixel_task_payload

    def recorded(plan, pix_id, path, right_pixels, shards):
        seen.append(sum(shard.height for shard in shards))
        return real(plan, pix_id, path, right_pixels, shards)

    monkeypatch.setattr(hats_native, "_pixel_task_payload", recorded)
    got = hats_native.hats_native_crossmatch(src1, src2, spec, engine="fast")
    assert len(seen) > 1 and max(seen) < right.height
    assert got.sort("id").equals(expected.sort("id"))
    # ties go to the lowest right row, as in one global match
    assert (got["rid"] < 300).all()


def test_native_hats_right_cells_are_keyed_by_order():
    """Right cells are found by (order, pixel), at any order: a pixel number
    alone names a different cell at every order."""
    pix = 40_000  # order 6, base pixel 9
    cells = hats_native._Cells(
        [
            (6, pix, "same cell"),
            (8, pix << 4, "finer, inside it"),
            (4, pix >> 4, "coarser, around it"),
            (8, pix, "same number, base pixel 0"),
            (6, 2_500, "the order-6 cell holding (8, pix), elsewhere"),
        ]
    )
    assert sorted(cells.around(6, pix, 2.0)) == [
        "coarser, around it",
        "finer, inside it",
        "same cell",
    ]


def test_native_hats_ray_preflight_checks_the_input_trees(tmp_path, monkeypatch):
    """Ray pixel tasks read the HATS trees from the workers: the preflight
    checks the workers can see them."""
    import ray

    from xmatcher import ray_cluster
    from xmatcher.matchers import MatchSpec

    src1, src2, _ = _native_pair(tmp_path)
    seen = []
    monkeypatch.setattr(
        ray_cluster, "preflight", lambda ray, session, **kw: seen.append(kw.get("paths"))
    )
    monkeypatch.setattr(
        ray_cluster,
        "connect",
        lambda ray, **kw: ray_cluster.RaySession(
            ray_cluster.LOCAL, ray_cluster.RaySettings(), owns=False
        ),
    )
    monkeypatch.setattr(ray_cluster, "run_bounded", lambda *a, **k: 0)
    monkeypatch.setattr(ray, "put", lambda value: value)
    tasks = [
        hats_native._Task(i, str(path), [], [])
        for i, (_, _, path) in enumerate(hats_native.list_hats_pixels(src1.path))
    ]
    plan = hats_native._PixelPlan(
        src1,
        src2,
        src1,
        src2,
        MatchSpec(),
        MatchSpec(),
        "_2",
        "ray",
        right_hats=False,
        left_schema=pl.Schema(),
        right_schema=pl.Schema(),
        pair_ids=False,
        rank=False,
    )

    with pytest.raises(CrossMatchError, match="execution failed"):  # no task ran
        hats_native._pixel_tasks_on_ray(tasks, plan, {}, paths=[src1.path])
    assert seen == [[src1.path]]


@pytest.mark.parametrize("backend", ["pair", "union"])
def test_strict_ray_preserves_failed_explicit_address(monkeypatch, tmp_path, backend):
    import os

    import ray

    from xmatcher import ray_cluster, ray_engine
    from xmatcher.sources import CatalogueSource

    address = "unreachable-test-address:6379"
    calls = []

    def init(**kwargs):
        calls.append(kwargs["address"])
        raise ConnectionError("unreachable")

    monkeypatch.setenv("RAY_ADDRESS", address)
    monkeypatch.setattr(ray_cluster, "_require_answer", lambda *args: None)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", init)
    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]})
    with pytest.raises(CrossMatchError, match="RAY_ADDRESS=unreachable-test-address:6379"):
        if backend == "pair":
            source = CatalogueSource(name="test", is_local=True, ra_column="ra", dec_column="dec")
            ray_engine.ray_zone_match(frame, frame, source, source, matchers.MatchSpec())
        else:
            source = _pixeled_catalogue(tmp_path / "input", "test", frame, order=1)
            ray_union.ray_union_match(
                [source, source],
                sep_arcsec=1,
                output_file=str(tmp_path / "output"),
            )
    assert calls == [address]
    assert os.environ["RAY_ADDRESS"] == address


@pytest.mark.parametrize("engine", ["ray-union", "ray-anchor"])
def test_ray_engines_give_workers_absolute_paths(tmp_path, monkeypatch, engine):
    """Workers run in another directory than the driver: relative inputs and
    outputs are resolved by the driver, which hands on absolute paths."""
    from xmatcher import ray_anchor, ray_cluster

    monkeypatch.chdir(tmp_path)
    frame = pl.DataFrame({"source_id": [1], "ra": [10.0], "dec": [0.0]})
    sources = [_pixeled_catalogue(Path(name), name, frame, 1) for name in ("a", "b")]
    checked: dict = {}
    monkeypatch.setattr(
        ray_cluster,
        "connect",
        lambda ray, *, engine: ray_cluster.RaySession(
            ray_cluster.ClusterTarget("", "caller"), ray_cluster.RaySettings(), owns=False
        ),
    )
    monkeypatch.setattr(ray_cluster, "preflight", lambda *args, **kwargs: checked.update(kwargs))
    planned = []

    def stop(plan, *args, **kwargs):
        planned.append(plan)
        raise CrossMatchError("planned")

    monkeypatch.setattr(ray_union, "_input_fingerprint", stop)
    monkeypatch.setattr(ray_anchor, "_input_fingerprint", stop)
    with pytest.raises(CrossMatchError, match="planned"):
        if engine == "ray-union":
            ray_union.ray_union_match(sources, sep_arcsec=1.0, output_file="out")
        else:
            ray_anchor.ray_anchor_match(sources[0], sources[1:], sep_arcsec=1.0, output_file="out")
    assert checked["out_dir"] == tmp_path / "out"
    assert checked["paths"] == [tmp_path / "a", tmp_path / "b"]
    assert [cat.root for cat in planned[0]] == [str(tmp_path / "a"), str(tmp_path / "b")]


@pytest.mark.parametrize("engine", ["ray-union", "ray-anchor"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"ra_column_3": "RAJ"}, r"Catalogue 3 \('c'\) has no column 'RAJ': set ra_column_3 to"),
        (
            {"epoch_column_1": "t", "id_column_1": "id"},
            r"Catalogue 1 \('a'\) .* 't': set epoch_col",
        ),
    ],
)
def test_ray_engines_check_columns_before_mirroring(
    tmp_path, monkeypatch, engine, options, message
):
    """A wrong column name is reported at once: no input is mirrored and no
    output directory is made."""
    from xmatcher import CrossMatch, mirror

    def unexpected(*args, **kwargs):
        raise AssertionError("mirrored before the columns were checked")

    monkeypatch.setattr(mirror, "ensure_mirrored", unexpected)
    paths = []
    for name in "abc":
        paths.append(tmp_path / f"{name}.parquet")
        frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0], "pmra": [1.0], "pmdec": [1.0]})
        frame.write_parquet(paths[-1])
    options = {"pm_ra_column_1": "pmra", "pm_dec_column_1": "pmdec", **options}
    out = tmp_path / "out.hats"
    with pytest.raises(InputError, match=message + ".*Its columns are: id, ra, dec"):
        CrossMatch().crossmatch_multi(
            paths,
            output_file=out,
            engine=engine,
            target_epoch=2000.0,
            epoch_1=2016.0,
            **options,
        )
    assert not out.exists()


@pytest.mark.parametrize("engine", ["ray-union", "ray-anchor"])
def test_ray_engines_refuse_an_output_that_cannot_be_a_hats_directory(tmp_path, engine):
    """They made a directory of any name, ``out.parquet`` included."""
    from xmatcher import CrossMatch
    from xmatcher.exceptions import OptionError

    source = tmp_path / "a.parquet"
    pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]}).write_parquet(source)
    for name in ("out.parquet", "out.FITS", "out.csv.gz"):
        with pytest.raises(OptionError, match="writes a HATS directory, not a"):
            CrossMatch().crossmatch_multi(
                [source, source], output_file=tmp_path / name, engine=engine
            )
        assert not (tmp_path / name).exists()
    occupied = tmp_path / "out.hats"
    occupied.write_text("mine")
    with pytest.raises(InputError, match="is a file"):
        CrossMatch().crossmatch_multi([source, source], output_file=occupied, engine=engine)
    assert occupied.read_text() == "mine"


def test_ray_union_checks_what_each_input_offers_before_mirroring(tmp_path, monkeypatch):
    from xmatcher import CrossMatch, mirror
    from xmatcher.exceptions import OptionError

    monkeypatch.setattr(mirror, "ensure_mirrored", None)
    good, bare = tmp_path / "good.parquet", tmp_path / "bare.csv"
    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0], "e": [0.1]})
    frame.write_parquet(good)
    pl.DataFrame({"name": ["x"], "foo": [10.0], "bar": [5.0]}).write_csv(bare)

    def union(*inputs, **options):
        CrossMatch().union_match(
            list(inputs), output_file=tmp_path / "out.hats", engine="ray-union", **options
        )

    with pytest.raises(InputError, match=r"set ra_column_2, dec_column_2 to .*name, foo, bar\."):
        union(good, bare)
    with pytest.raises(OptionError, match=r"catalogue 2 \('good'\) has none. Set ra_err_column_2"):
        union(
            good,
            good,
            match_method="scaled-positional-errors",
            ra_err_column_1="e",
            dec_err_column_1="e",
        )
    with pytest.raises(InputError, match=r"catalogue 2 \('.*'\) is an in-memory table"):
        union(good, frame)
    assert not (tmp_path / "out.hats").exists()


def test_union_planner_checks_the_columns_of_a_tree(tmp_path):
    """The schema of a remote catalogue is known once it is mirrored."""
    frame = pl.DataFrame({"ra": [10.0], "dec": [0.0], "g": [15.0]})
    good = _pixeled_catalogue(tmp_path / "a", "a", frame, 1)
    wrong = dataclasses.replace(good, pm_ra_column="pmra", pm_dec_column="pmdec", epoch=2016.0)
    with pytest.raises(InputError, match=r"'pmra', 'pmdec': set pm_ra_column_2, pm_dec_column_2"):
        _plan([good, wrong], tmp_path / "out", target_epoch=2000.0)
    _plan([good, wrong], tmp_path / "out")  # without a target epoch it is not read
    dated = dataclasses.replace(good, epoch=2016.0, default_pos_error_arcsec=0.1)
    with pytest.raises(InputError, match="pm_prior_magnitude_column 'z' is in none of"):
        _plan(
            [dated, dated],
            tmp_path / "out",
            match_method="scaled-positional-errors",
            target_epoch=2000.0,
            pm_prior=True,
            pm_prior_magnitude_column="z",
        )


def test_union_magnitude_prior_reads_a_renamed_column(tmp_path):
    """Both catalogues hold ``g``: the second's is ``g_2`` in the output, and its
    drift prior still depends on it."""
    sources = [
        dataclasses.replace(
            _pixeled_catalogue(
                tmp_path / name, name, pl.DataFrame({"ra": [10.0], "dec": [0.0], "g": [g]}), 1
            ),
            epoch=2016.0,
            default_pos_error_arcsec=0.001,
        )
        for name, g in (("bright", 10.0), ("faint", 22.0))
    ]
    plan = _plan(
        sources,
        tmp_path / "out",
        match_method="scaled-positional-errors",
        target_epoch=2000.0,
        pm_prior=True,
        pm_prior_magnitude_column="g",
    )
    bright, faint = (ray_union._read_pool(plan, cat, [0])[2][0] for cat in plan.catalogues)
    assert bright == pytest.approx(10.0 * faint, rel=0.01)
    assert "g_2" in ray_union._alignment_columns(plan.catalogues[1])


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_union_has_the_rows_of_the_in_memory_union(tmp_path, count):
    """One source in N surveys is one row, as ``union_match`` returns it, and a
    crowded place gives one row per combination of its mates."""
    from collections import Counter

    from xmatcher import CrossMatch

    rng = np.random.default_rng(count)
    isolated = 12
    base_ra = np.r_[rng.uniform(0, 360, isolated - 1), 359.99995, np.full(4, 80.0)]
    base_dec = np.r_[rng.uniform(-80, 80, isolated - 1), -30.0, np.full(4, 89.999)]
    frames = []
    for k in range(count):
        kept = np.flatnonzero(rng.random(base_ra.size) < 0.8)
        # An isolated source's detections all lie within the radius of each other.
        offset = rng.uniform(-1, 1, (2, kept.size)) / 3600.0
        offset *= np.where(kept < isolated, 0.6, 2.0)
        dec = base_dec[kept] + offset[1]
        ra = (base_ra[kept] + offset[0] / np.cos(np.radians(dec))) % 360.0
        frames.append(pl.DataFrame({"id": [f"{k}-{i}" for i in kept], "ra": ra, "dec": dec}))
    sources = [
        _pixeled_catalogue(tmp_path / f"c{k}", f"c{k}", frame, (0, 5, 2, 7, 3)[k])
        for k, frame in enumerate(frames)
    ]
    plan = _plan(sources, tmp_path / "out", sep_arcsec=2.0)
    for chunk in plan.chunks:
        ray_union._run_chunk(plan, chunk)
    for rest in plan.rest:
        ray_union._run_rest(plan, rest)
    ray_union._assemble(plan)
    distributed = pl.concat(
        pl.read_parquet(path) for _, _, path in hats_native.list_hats_pixels(tmp_path / "out")
    )
    in_memory = CrossMatch().union_match(frames, radius_arcsec=2.0, matches="all")

    ids = ["id", *(f"id_{k}" for k in range(2, count + 1))]
    separations = [c for c in in_memory.columns if c.startswith("sep_arcsec")]
    assert separations == [c for c in distributed.columns if c.startswith("sep_arcsec")]
    assert len(separations) == count - 1
    columns = ["_src_cats", *ids, pl.col(separations).round(6)]
    assert Counter(distributed.select(columns).rows()) == Counter(in_memory.select(columns).rows())
    # Every isolated source has one row.
    alone = distributed.with_columns(
        pl.coalesce(ids).str.split("-").list.last().cast(pl.Int64).alias("source")
    ).filter(pl.col("source") < isolated)
    assert alone["source"].is_unique().all()
    crowded = distributed.height - alone.height
    assert crowded > 0
