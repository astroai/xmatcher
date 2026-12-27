"""HATS trees through every engine, in this process: the task bodies of the Ray
engines run without a cluster."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from xmatcher import CrossMatch, epoch_candidates, hats_native, ray_union
from xmatcher.convert import convert
from xmatcher.exceptions import CrossMatchError, InputError
from xmatcher.hats_native import list_hats_pixels, load_hats_all
from xmatcher.hats_project import project_hats
from xmatcher.sources import CatalogueSource

STEP = 0.1 / 3600.0


@pytest.fixture(autouse=True)
def _without_ray(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ray", None)


def _source(root: Path, **options: Any) -> CatalogueSource:
    return CatalogueSource(
        name=root.stem,
        is_local=True,
        access_method="hats",
        path=str(root),
        ra_column="ra",
        dec_column="dec",
        **options,
    )


def _tree(root: Path, frame: pl.DataFrame, rows: int = 25, **options: Any) -> Path:
    table = root.with_suffix(".parquet")
    frame.write_parquet(table)
    convert(table, root, hats_split_rows=rows, **options)
    return root


def _files(root: Path) -> list[Path]:
    return sorted(root.glob("dataset/Norder=*/Dir=*/Npix=*.parquet"))


def _change(root: Path, which: int, change: Any, *, keep_metadata: bool = False) -> None:
    file = _files(root)[which]
    change(pl.read_parquet(file, glob=False)).write_parquet(file)
    if not keep_metadata:
        for name in ("_metadata", "_common_metadata"):
            (root / "dataset" / name).unlink()


def _union(roots: list[Path], out: Path, options: dict[str, Any], **sep: Any) -> pl.DataFrame:
    """Every task of ``engine="ray-union"``, one after the other."""
    plan = ray_union.build_union_plan(
        [_source(root, **options) for root in roots],
        task_rows=2_000_000,
        chunk_memory_gib=8.0,
        max_combinations_per_source=1000,
        out_dir=str(out),
        **sep,
    )
    out.mkdir(parents=True)
    for chunk in plan.chunks:
        ray_union._run_chunk(plan, chunk)
    for rest in plan.rest:
        ray_union._run_rest(plan, rest)
    ray_union._assemble(plan)
    return load_hats_all(_source(out))


@pytest.mark.parametrize(
    ("method", "limits"),
    [
        ("angular-separation", {"sep_arcsec": 1.0}),
        ("scaled-positional-errors", {"sep_arcsec": 3.0, "max_normalized_offset": 2.0}),
        ("error-ellipse", {"sep_arcsec": 3.0, "max_normalized_offset": 1.0 / np.hypot(0.25, 0.25)}),
    ],
)
@pytest.mark.parametrize("rows", [20, 5000])
def test_union_keeps_every_source_of_pairs_exactly_at_the_radius(
    tmp_path: Path, method: str, limits: dict[str, float], rows: int
) -> None:
    """The last digits of an arc depend on the point it is measured from: both
    tasks of a pair (its row set, and the row alone) must judge the same one."""
    n = 200
    i = np.arange(n)
    ra = np.round((150 + (i % 20) * 0.02) / STEP)
    dec = np.round((-20 + (i // 20) * 0.01) / STEP)
    # Partners 1.0 and 0.3 arcsec away, to the north and to the south.
    shift = np.where(i % 2 == 0, 10, 3) * np.where(i % 4 < 2, 1, -1)
    error = np.full(n, 0.25)

    def catalogue(offset: np.ndarray, first: int) -> pl.DataFrame:
        return pl.DataFrame(
            {"id": i + first, "ra": ra * STEP, "dec": (dec + offset) * STEP, "e": error}
        )

    frames = [catalogue(0 * i, 0), catalogue(shift, 1000), catalogue(-shift, 2000)]
    trees = [_tree(tmp_path / f"c{k}.hats", frame, rows) for k, frame in enumerate(frames)]
    errors = {"ra_err_column": "e", "dec_err_column": "e", "pos_err_units": "arcsec"}
    options = errors if method != "angular-separation" else {}

    two = _union(trees[:2], tmp_path / "two.hats", options, match_method=method, **limits)
    match: dict[str, Any] = {"radius_arcsec": limits["sep_arcsec"], "match_method": method}
    if options:
        match["max_normalized_offset"] = limits["max_normalized_offset"]
    match |= {f"{name}_{k}": value for k in (1, 2) for name, value in options.items()}
    memory = CrossMatch().union_match([str(tree) for tree in trees[:2]], matches="all", **match)
    ids = ["id", "id_2"]
    assert two.select(ids).sort(ids).equals(memory.select(ids).sort(ids))

    three = _union(trees, tmp_path / "three.hats", options, match_method=method, **limits)
    for name, frame in zip(("id", "id_2", "id_3"), frames, strict=True):
        assert set(three[name].drop_nulls()) == set(frame["id"])


def _uneven(tmp_path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Two catalogues over three far fields: the same sources, with magnitudes 1 and 2."""
    rng = np.random.default_rng(2)
    ra = np.repeat([5.0, 95.0, 200.0], 20) + rng.uniform(0, 0.05, 60)
    dec = rng.uniform(-0.05, 0.05, 60)
    left = pl.DataFrame({"id": np.arange(60), "ra": ra, "dec": dec, "mag": np.full(60, 1.0)})
    return left, left.with_columns(pl.col("dec") + 0.2 / 3600, pl.col("mag") + 1.0)


@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("matches", ["all", "unique"])
@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
def test_a_column_some_partitions_lack_is_null_there(
    tmp_path: Path, which: int, matches: str, keep_rows: str
) -> None:
    left, right = _uneven(tmp_path)
    full = _tree(tmp_path / "right.hats", right)
    partial = _tree(tmp_path / "left.hats", left)
    _change(partial, which, lambda frame: frame.drop("mag"))
    match: dict[str, Any] = {"radius_arcsec": 1.0, "matches": matches, "keep_rows": keep_rows}

    out = CrossMatch().crossmatch(str(partial), str(full), **match)
    assert out["mag"].null_count() == 20
    assert out["mag"].drop_nulls().unique().to_list() == [1.0]
    assert out["mag_2"].to_list() == [2.0] * 60

    out = CrossMatch().crossmatch(str(full), str(partial), **match)
    assert out["mag"].to_list() == [2.0] * 60
    assert out["mag_2"].null_count() == 20
    assert out["mag_2"].drop_nulls().unique().to_list() == [1.0]


def test_a_local_catalogue_near_one_partition_gets_the_columns_of_the_whole_tree(
    tmp_path: Path,
) -> None:
    left, right = _uneven(tmp_path)
    tree = _tree(tmp_path / "right.hats", right)
    _change(tree, 0, lambda frame: frame.drop("mag"))
    near = pl.read_parquet(_files(tree)[0], glob=False)["id"]
    out = CrossMatch().crossmatch(
        left.filter(pl.col("id").is_in(near.implode())),
        str(tree),
        radius_arcsec=1.0,
        ra_column_1="ra",
        dec_column_1="dec",
    )
    assert out["mag_2"].to_list() == [None] * 20


def test_ray_engines_and_projection_read_partitions_that_differ(tmp_path: Path) -> None:
    left, right = _uneven(tmp_path)
    big = 5_000_000_000
    trees = [_tree(tmp_path / "a.hats", left), _tree(tmp_path / "b.hats", right)]
    _change(trees[1], 0, lambda frame: frame.drop("mag"))
    _change(trees[1], 1, lambda f: f.with_columns(pl.col("id") + big), keep_metadata=True)
    _change(trees[1], 2, lambda f: f.with_columns(pl.col("id").cast(pl.Int32)), keep_metadata=True)
    ids = set(load_hats_all(_source(trees[1]))["id"])
    assert len(ids) == 60
    assert sum(value >= big for value in ids) == 20

    union = _union(trees, tmp_path / "union.hats", {}, sep_arcsec=1.0)
    assert union.height == 60
    assert union["mag"].to_list() == [1.0] * 60
    assert union["mag_2"].null_count() == 20
    assert set(union["id_2"]) == ids

    CrossMatch().anchor_match(
        [str(tree) for tree in trees],
        str(tmp_path / "anchor.hats"),
        radius_arcsec=1.0,
        id_column_1="id",
        min_free_gib=0,
    )
    anchor = load_hats_all(_source(tmp_path / "anchor.hats"))
    magnitude, number = (
        next(name for name in anchor.columns if name.startswith(prefix) and name != prefix[:-1])
        for prefix in ("mag_", "id_")
    )
    assert anchor[magnitude].null_count() == 20
    assert set(anchor[number]) == ids

    project_hats(_source(trees[1]), tmp_path / "narrow.hats", columns=["id", "ra", "dec", "mag"])
    narrow = load_hats_all(_source(tmp_path / "narrow.hats"))
    assert set(narrow["id"]) == ids
    assert narrow["mag"].null_count() == 20


def _with_empty_pixel(root: Path) -> None:
    index = root / "partition_info.csv"
    table = pl.read_csv(index)
    row = {name: 0 for name in table.columns} | {"Norder": 5, "Npix": 7777}
    pl.concat([table, pl.DataFrame([row], schema=table.schema)], how="vertical").write_csv(index)


def _with_backup(root: Path) -> None:
    file = _files(root)[0]
    shutil.copy(file, f"{file}.bak")


def _with_hidden_files(root: Path) -> None:
    file = _files(root)[0]
    (file.parent / f"._{file.name}").write_bytes(b"\0")
    directory = file.with_suffix("")
    directory.mkdir()
    file.rename(directory / "part0.parquet")
    (directory / "._part0.parquet").write_bytes(b"\0")


@pytest.mark.parametrize("change", [_with_empty_pixel, _with_backup, _with_hidden_files])
def test_ray_engines_list_the_partitions_that_other_matches_list(tmp_path: Path, change) -> None:
    left, right = _uneven(tmp_path)
    trees = [_tree(tmp_path / "a.hats", left), _tree(tmp_path / "b.hats", right)]
    change(trees[1])
    assert CrossMatch().crossmatch(str(trees[0]), str(trees[1]), radius_arcsec=1.0).height == 60
    assert _union(trees, tmp_path / "union.hats", {}, sep_arcsec=1.0).height == 60


def test_ray_engines_refuse_stray_partitions_of_a_tree_without_an_index(tmp_path: Path) -> None:
    left, _ = _uneven(tmp_path)
    tree = _tree(tmp_path / "a.hats", left)
    _with_backup(tree)
    (tree / "partition_info.csv").unlink()
    with pytest.raises(CrossMatchError, match=r"1 Npix= entries that are not partitions"):
        _union([tree, tree], tmp_path / "union.hats", {}, sep_arcsec=1.0)


def test_anchor_output_keeps_decimals_nanoseconds_and_categories(tmp_path: Path) -> None:
    left, right = _uneven(tmp_path)
    types = {
        "price": pl.Decimal(10, 2),
        "time": pl.Datetime("ns"),
        "band": pl.Categorical(),
        "kind": pl.Enum(["1", "2"]),
    }
    right = right.with_columns(
        pl.col("id").cast(types["price"]).alias("price"),
        pl.col("id").cast(types["time"]).alias("time"),
        pl.lit("g").cast(types["band"]).alias("band"),
        pl.lit("1").cast(types["kind"]).alias("kind"),
    )
    trees = [_tree(tmp_path / "a.hats", left), _tree(tmp_path / "b.hats", right)]
    declared = pl.scan_parquet(trees[1] / "dataset" / "_common_metadata", glob=False)
    assert declared.collect_schema()["time"] == types["time"]
    out = tmp_path / "anchor.hats"
    CrossMatch().anchor_match(
        [str(tree) for tree in trees],
        str(out),
        radius_arcsec=1.0,
        id_column_1="id",
        min_free_gib=0,
    )
    schema = load_hats_all(_source(out)).schema
    for name, dtype in types.items():
        assert schema[next(c for c in schema if c.startswith(f"{name}_"))] == dtype
    footer = pq.read_metadata(out / "dataset" / "_metadata")
    assert footer.num_rows == 60
    assert not [key for key in footer.metadata if key.startswith(b"xmatcher")]


def test_epoch_candidates_of_a_ring_ordered_tree(tmp_path: Path) -> None:
    from cdshealpix import to_ring

    left, right = _uneven(tmp_path)
    nested = _tree(tmp_path / "nested.hats", right, epoch=2016.0)
    ring = tmp_path / "ring.hats"
    for order, pix, path in list_hats_pixels(nested):
        number = int(to_ring(np.array([pix], dtype=np.uint64), order)[0])
        folder = ring / "dataset" / f"Norder={order}" / f"Dir={number // 10000 * 10000}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, folder / f"Npix={number}.parquet")
    properties = (nested / "hats.properties").read_text().replace("NESTED", "RING")
    assert "hats_ordering=RING" in properties
    (ring / "hats.properties").write_text(properties)
    measured = left.with_columns(epoch=2016.0, radius=1.0)

    def candidates(tree: Path, **options: Any) -> pl.DataFrame:
        return epoch_candidates(
            measured, tree, epoch="epoch", radius="radius", columns=["id"], **options
        )

    found = candidates(ring, pm=None)
    assert found.height == 60
    assert found.equals(candidates(nested, pm=None))
    with pytest.raises(InputError, match=r"no columns \['pmra', 'pmdec'\]"):
        candidates(nested, pm=("pmra", "pmdec"), max_pm_mas_yr=1000.0)


def test_hats_inputs_use_the_stilts_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    left, right = _uneven(tmp_path)
    trees = [_tree(tmp_path / "a.hats", left), _tree(tmp_path / "b.hats", right)]
    used = []
    match = hats_native.sky_match

    def recorded(*args: Any, **options: Any) -> pl.LazyFrame:
        used.append([options.pop(k) for k in ("stilts_cmd_base", "java_opts", "tmpdir")])
        return match(*args, **{**options, "engine": "fast"})

    monkeypatch.setattr(hats_native, "sky_match", recorded)
    settings = ["/opt/stilts", "-Xmx2g", str(tmp_path)]
    matcher = CrossMatch()
    matcher.stilts_cmd_base, matcher.stilts_java_opts, matcher.stilts_tmpdir = settings
    out = matcher.crossmatch(str(trees[0]), str(trees[1]), radius_arcsec=1.0, engine="stilts")
    assert out.height == 60
    assert used
    assert all(values == settings for values in used)


def test_union_leaves_the_correlations_of_the_inputs_alone() -> None:
    left = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0], "ra_err": [0.2], "dec_err": [0.2]})
    right = pl.DataFrame(
        {
            "id": [11, 12, 13],
            "ra": [10.0, 20.0, 30.0],
            "dec": [0.0, 0.0, 0.0],
            "ra_err": [0.2, None, 0.2],
            "dec_err": [0.2] * 3,
            "corr": [-0.3] * 3,
        }
    )
    options: dict[str, Any] = {"corr_column_2": "corr", "default_pos_error_arcsec_2": 0.3}
    for k in (1, 2):
        options[f"pos_err_units_{k}"] = "arcsec"
        for name in ("ra", "dec"):
            options |= {f"{name}_column_{k}": name, f"{name}_err_column_{k}": f"{name}_err"}
    out = CrossMatch().union_match(
        [left, right], radius_arcsec=2.0, match_method="error-ellipse", **options
    )
    assert out["corr"].drop_nulls().to_list() == [-0.3] * 3
    assert right["corr"].to_list() == [-0.3] * 3


def test_bounded_memory_match_refuses_a_misspelt_magnitude_column(tmp_path: Path) -> None:
    left, right = _uneven(tmp_path)
    for name, frame in (("a", left), ("b", right)):
        frame.with_columns(pmra=1.0, pmdec=1.0, epoch=2000.0).write_parquet(
            tmp_path / f"{name}.parquet"
        )
    options: dict[str, Any] = {
        "radius_arcsec": 1.0,
        "match_method": "scaled-positional-errors",
        "target_epoch": 2016.0,
        "pm_prior": True,
        "pm_prior_magnitude_column": "magg",
    }
    for k in (1, 2):
        options |= {f"epoch_{k}": 2000.0, f"default_pos_error_arcsec_{k}": 0.2}
    files = [str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")]
    bounded: dict[str, Any] = {
        "output_file": str(tmp_path / "o.parquet"),
        "memory_budget_bytes": 2000,
    }
    for spill in (dict[str, Any](), bounded):
        with pytest.raises(InputError, match="'magg' is in neither 'a' nor 'b'"):
            CrossMatch().crossmatch(files[0], files[1], **options, **spill)
