"""Ray-union driver tests: independent brute-force oracle + resume + rest tiling.

The oracle re-implements the documented union semantics from scratch
(pairwise separations + star-shaped row-set enumeration), so a mismatch
means :mod:`xmatcher.ray_union` drifted from its spec rather than from
itself.  All inputs are tiny deterministic frames; ``ray.init`` runs
once per test through :func:`ray_union_match`.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from xmatcher import hats_native, mirror, ray_union
from xmatcher.exceptions import CrossMatchError
from xmatcher.hats_properties import hats_dir
from xmatcher.healpix import healpix29
from xmatcher.sources import CatalogueSource

HAVE_RAY = importlib.util.find_spec("ray") is not None

pytestmark = pytest.mark.skipif(not HAVE_RAY, reason="ray is not installed")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _catalogue(path: Path, name: str, df: pl.DataFrame) -> CatalogueSource:
    path.mkdir(parents=True, exist_ok=True)
    (path / "dataset" / "Norder=0" / "Dir=0").mkdir(parents=True, exist_ok=True)
    df.write_parquet(path / "dataset" / "Norder=0" / "Dir=0" / "Npix=0.parquet")
    (path / "properties").write_text(
        "dataproduct_type=object\nobs_collection=xmatcher-test\n"
        "hats_col_ra=ra\nhats_col_dec=dec\nhats_ordering=NESTED\nhats_nrows=%d\n" % df.height
    )
    return CatalogueSource(name=name, is_local=True, path=path, ra_column="ra", dec_column="dec")


def _empty_catalogue(path: Path, name: str) -> CatalogueSource:
    """Write a valid zero-row native HATS catalogue with an advertised schema."""
    frame = pl.DataFrame(schema={"id": pl.Utf8, "ra": pl.Float64, "dec": pl.Float64})
    mirror._write_hats_native(frame, path, ra_column="ra", dec_column="dec")
    return CatalogueSource(name=name, is_local=True, path=path, ra_column="ra", dec_column="dec")


def _read_output(out: Path) -> pl.DataFrame:
    pixels = hats_native.list_hats_pixels(out)
    frames = [pl.read_parquet(p) for _, _, p in pixels]
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def _sep_arcsec(r1, r2) -> float:
    d1, d2 = math.radians(r1["dec"]), math.radians(r2["dec"])
    dra = math.radians(r1["ra"] - r2["ra"])
    chord = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(dra)
    return math.degrees(math.acos(max(-1.0, min(1.0, chord)))) * 3600.0


def _oracle_union3(
    a: pl.DataFrame, b: pl.DataFrame, c: pl.DataFrame, sep_arcsec: float
) -> list[tuple[str, tuple[str, ...], tuple[float, float]]]:
    """Sequential 3-way full-outer union: a row set sits at its member of the
    lowest-indexed catalogue, and holds the separation of each other member
    from there (``(sep_arcsec_2, sep_arcsec_3)``).

    * An A row takes a mate within ``sep_arcsec`` in both B and C where they
      have one, in every combination (B-C pairs need not match each other).
    * B rows that have NO A match lead their own sets (``2`` / ``2+3``) —
      a B row with an A match is folded into A's sets and never appears
      again, exactly the engine's chunk-ownership rule.
    * C rows with no match among the A rows or the *unfolded* B rows are
      ``3`` singles (a folded B row offers its A position, not its own).
    """
    a_rows = a.to_dicts()
    b_rows = b.to_dicts()
    c_rows = c.to_dicts()

    def mates(row, others: list[dict], sep: float) -> list[tuple[dict, float]]:
        out = []
        for o in others:
            s = _sep_arcsec(row, o)
            if s <= sep:
                out.append((o, s))
        return out

    nan = float("nan")
    results: list[tuple[str, tuple[str, ...], tuple[float, float]]] = []
    for ar in a_rows:
        bm = mates(ar, b_rows, sep_arcsec)
        cm = mates(ar, c_rows, sep_arcsec)
        if not bm and not cm:
            results.append(("1", (ar["id"],), (nan, nan)))
        if not cm:
            results += [("1+2", (ar["id"], bo["id"]), (bs, nan)) for bo, bs in bm]
        if not bm:
            results += [("1+3", (ar["id"], co["id"]), (nan, cs)) for co, cs in cm]
        for bo, bs in bm:
            for co, cs in cm:
                results.append(("1+2+3", (ar["id"], bo["id"], co["id"]), (bs, cs)))
    for br in b_rows:
        if any(_sep_arcsec(ar, br) <= sep_arcsec for ar in a_rows):
            continue  # folded into A's sets
        cm = mates(br, c_rows, sep_arcsec)
        if not cm:
            results.append(("2", (br["id"],), (nan, nan)))
        for co, cs in cm:
            results.append(("2+3", (br["id"], co["id"]), (nan, cs)))
    leading_b = [br for br in b_rows if not any(_sep_arcsec(ar, br) <= sep_arcsec for ar in a_rows)]
    for cr in c_rows:
        # A B row folded into an A set sits at the A position in the
        # sequential union, so it cannot absorb a C row on its own.
        if any(_sep_arcsec(ar, cr) <= sep_arcsec for ar in a_rows) or any(
            _sep_arcsec(br, cr) <= sep_arcsec for br in leading_b
        ):
            continue
        results.append(("3", (cr["id"],), (nan, nan)))
    return sorted(results)


def _row_seps(row: dict[str, Any]) -> tuple[float, float]:
    """A row's separations in a union of three, null exactly where it has no
    member of the catalogue or is led by it."""
    members = row["_src_cats"].split("+")
    seps = row["sep_arcsec_2"], row["sep_arcsec_3"]
    assert [sep is not None for sep in seps] == [str(k) in members[1:] for k in (2, 3)]
    second, third = (math.nan if sep is None else float(sep) for sep in seps)
    return second, third


def _row_sep(row: dict[str, Any]) -> float:
    """A row's separation; an unmatched row has none (null)."""
    sep = row["sep_arcsec"]
    assert (sep is None) == ("+" not in row["_src_cats"])
    return math.nan if sep is None else float(sep)


def _ray_rows3(df: pl.DataFrame) -> list[tuple[str, tuple[str, ...], tuple[float, float]]]:
    def canonical(row) -> tuple[str, tuple[str, ...], tuple[float, float]]:
        ids = tuple(v for v in (row.get("id"), row.get("id_2"), row.get("id_3")) if v is not None)
        return (row["_src_cats"], ids, _row_seps(row))

    return sorted(canonical(r) for r in df.to_dicts())


def _assert_matches_oracle(got: list, want: list) -> None:
    assert len(got) == len(want), (len(got), len(want))
    for g, w in zip(got, want, strict=True):
        assert g[0] == w[0], (g, w)
        assert g[1] == w[1], (g, w)
        assert np.allclose(g[2], w[2], atol=1e-2, equal_nan=True), (g, w)


@pytest.mark.parametrize("case", ["empty_hub", "empty_side", "all_empty"])
def test_ray_union_accepts_valid_empty_hats_catalogues(tmp_path: Path, case: str) -> None:
    """Valid zero-row HATS inputs retain full-outer rows and output schema."""
    import hats
    import pyarrow.parquet as pq

    empty = _empty_catalogue(tmp_path / f"{case}_empty", "empty")
    nonempty = _catalogue(
        tmp_path / f"{case}_nonempty",
        "nonempty",
        pl.DataFrame({"id": ["kept"], "ra": [10.0], "dec": [5.0]}),
    )
    if case == "empty_hub":
        sources, expected_ids, expected_membership = [empty, nonempty], ["kept"], ["2"]
    elif case == "empty_side":
        sources, expected_ids, expected_membership = [nonempty, empty], ["kept"], ["1"]
    else:
        second_empty = _empty_catalogue(tmp_path / f"{case}_empty_second", "empty-second")
        sources, expected_ids, expected_membership = [empty, second_empty], [], []

    out = tmp_path / f"out_{case}"
    ray_union.ray_union_match(sources, sep_arcsec=2.0, output_file=str(out))

    result = _read_output(out)
    assert result.height == len(expected_ids)
    if expected_ids:
        assert result["_src_cats"].to_list() == expected_membership
        if case == "empty_hub":
            assert result["id_2"].to_list() == expected_ids
        else:
            assert result["id"].to_list() == expected_ids
    schema_names = set(pq.read_schema(out / "dataset" / "_common_metadata").names)
    assert {"id", "ra", "dec", "id_2", "ra_2", "dec_2"} <= schema_names
    catalogue = hats.read_hats(out)
    assert catalogue.catalog_info.total_rows == len(expected_ids)


def test_union_plan_rejects_missing_partitions_for_nonempty_hats(tmp_path: Path) -> None:
    """A missing nonempty data partition is not a valid empty catalogue."""
    source = _catalogue(
        tmp_path / "broken",
        "broken",
        pl.DataFrame({"id": ["row"], "ra": [10.0], "dec": [5.0]}),
    )
    for _, _, path in hats_native.list_hats_pixels(source.path):
        if path.is_dir():
            for parquet in path.glob("*.parquet"):
                parquet.unlink()
        else:
            path.unlink()

    with pytest.raises(CrossMatchError):
        ray_union.build_union_plan(
            [source],
            sep_arcsec=2.0,
            task_rows=1000,
            chunk_memory_gib=1.0,
            max_combinations_per_source=100,
            out_dir=str(tmp_path / "never-started"),
        )


def test_union_plan_rejects_partially_missing_hats(tmp_path: Path) -> None:
    frame = pl.DataFrame({"ra": [45.0, 200.0], "dec": [0.0, 0.0], "id": ["a0", "a1"]})
    left = _tiled_catalogue(tmp_path / "left", "left", frame, threshold=1)
    right = _tiled_catalogue(tmp_path / "right", "right", frame, threshold=1)
    pixels = hats_native.list_hats_pixels(tmp_path / "left")
    assert len(pixels) == 2
    pixels[0][2].unlink()
    with pytest.raises(CrossMatchError, match="inventory disagrees"):
        ray_union.ray_union_match(
            [left, right], sep_arcsec=1.0, output_file=str(tmp_path / "union")
        )


def test_ray_union_3catalogue_vs_oracle(tmp_path: Path) -> None:
    """3-catalogue union: multi-edge seps, A-star sets, B-rest {2,3} combos
    vs a sequential 3-way oracle.  Regression: non-hub centre chunks with a
    lower-indexed mate emitted duplicate {j, k} row sets (a single oracle row
    '1+2+3' instead of four duplicates).

    Every fixture group holds >= 16 rows so the tiler (threshold 15) splits
    it all the way to fine pixels — a sparse pixel would balloon the cone
    radius and kill the rest geometry.
    """
    a = pl.DataFrame(
        {
            # cluster α: 40 rows (20 positions x twins) around (0,0), all mated
            # to B-near and c0; cluster α1: 32 rows at (5,5) — '1' singles.
            # Every cluster keeps >= 32 rows so the tiler never stops coarse on
            # a boundary-split child (<= threshold rows).
            "id": [f"a{i}" for i in range(40)] + [f"a1_{i}" for i in range(32)],
            "ra": [0.001 * (i % 20) for i in range(40)] + [5.0 + 0.001 * i for i in range(32)],
            "dec": [0.001 * (i % 20) for i in range(40)] + [5.0 + 0.001 * i for i in range(32)],
        }
    )
    b = pl.DataFrame(
        {
            # near: 32 rows (16 positions x twins) at (0,0)+0.001i — mates of
            # cluster α; far: 32 rows at (15,5)+0.001i — rest of B, mated to
            # C-far; b2: 32 rows at (30,30) — '2' singles
            "id": [f"b{i}" for i in range(32)]
            + [f"bf{i}" for i in range(32)]
            + [f"b2_{i}" for i in range(32)],
            "ra": [0.001 * (i % 16) for i in range(32)]
            + [15.0 + 0.001 * i for i in range(32)]
            + [30.0 + 0.001 * i for i in range(32)],
            "dec": [0.001 * (i % 16) for i in range(32)]
            + [5.0 + 0.001 * i for i in range(32)]
            + [30.0 + 0.001 * i for i in range(32)],
        }
    )
    c = pl.DataFrame(
        {
            # c0: 32 rows near (0,0) — mates of cluster α; cf: 32 rows near
            # B-far (covered by B's cone, NOT rest); c1: 32 rows at (45,45)
            "id": [f"c0_{i}" for i in range(32)]
            + [f"cf{i}" for i in range(32)]
            + [f"c1_{i}" for i in range(32)],
            "ra": [0.0007 + 0.001 * i for i in range(32)]
            + [15.0002 + 0.001 * i for i in range(32)]
            + [45.0 + 0.001 * i for i in range(32)],
            "dec": [0.0007 + 0.001 * i for i in range(32)]
            + [5.0002 + 0.001 * i for i in range(32)]
            + [45.0 + 0.001 * i for i in range(32)],
        }
    )
    src_a = _tiled_catalogue(tmp_path / "a", "a", a, threshold=15)
    src_b = _tiled_catalogue(tmp_path / "b", "b", b, threshold=15)
    src_c = _tiled_catalogue(tmp_path / "c", "c", c, threshold=15)
    out = tmp_path / "out"
    ray_union.ray_union_match([src_a, src_b, src_c], sep_arcsec=5.0, output_file=str(out))

    plan = ray_union.last_plan()
    assert plan is not None
    assert plan.rest, "expected uncovered rest partitions"
    # B's far cluster and (30,30) singles, plus C's (45,45) singles, must be
    # rest runs; the C-far cluster sits inside B's far cone, so no rest
    # partition may be centered near it (its {2,3} sets star from B's chunk)
    b_rest = [r for r in plan.rest if r.cat == 1]
    c_rest = [r for r in plan.rest if r.cat == 2]
    assert b_rest and c_rest, plan.rest
    near_bfar = False
    for r in b_rest:
        ra_c, dec_c = ray_union._pixel_center_deg(
            plan.catalogues[r.cat].partitions[r.part_idx].order,
            plan.catalogues[r.cat].partitions[r.part_idx].pix,
        )
        if abs(ra_c - 15.0) < 1.0 and abs(dec_c - 5.0) < 1.0:
            near_bfar = True
    assert near_bfar, "B's far cluster must be rest"
    # C's only uncovered pixels are the (45,45) singles — the far cluster is
    # covered by B's cone (its {2,3} sets star from B's chunk)
    for r in c_rest:
        ra_c, dec_c = ray_union._pixel_center_deg(
            plan.catalogues[r.cat].partitions[r.part_idx].order,
            plan.catalogues[r.cat].partitions[r.part_idx].pix,
        )
        assert abs(ra_c - 45.0) < 1.5 and abs(dec_c - 45.0) < 1.5, (r, ra_c, dec_c)

    df = _read_output(out)
    _assert_matches_oracle(_ray_rows3(df), _oracle_union3(a, b, c, 5.0))

    import hats  # noqa: PLC0415

    hats.read_hats(out)  # raises on overlapping trees
    props = (out / "hats.properties").read_text()
    assert "obs_collection=" in props
    got_nrows = next(
        int(line.split("=", 1)[1]) for line in props.splitlines() if line.startswith("hats_nrows=")
    )
    assert got_nrows == len(_ray_rows3(df)), (got_nrows, len(_ray_rows3(df)))


def _oracle_union(
    a: pl.DataFrame, b: pl.DataFrame, sep_arcsec: float
) -> list[tuple[str, tuple[str, ...], float]]:
    """Every output row as ``(_src_cats, (ids,), sep_arcsec)``.

    Semantics mirrored from the sequential-union oracle (and the module
    docstring): rows radiate from the lowest-indexed catalogue present; each
    output row chooses AT MOST ONE partner per catalogue (null or a mate
    within radius — the "captain" of that catalogue); a singleton is kept
    ONLY for rows without any mate (the sequential full-outer join never
    emits a lone row for a matched one).  ``sep`` = minimum separation over
    the chosen edges.
    """
    a_rows = a.to_dicts()
    b_rows = b.to_dicts()
    results: list[tuple[str, tuple[str, ...], float | None]] = []
    covered_b: set[int] = set()

    def emit(ids: tuple[str | None, str | None], sep: float | None) -> None:
        src = "+".join(str(k + 1) for k, v in enumerate(ids) if v is not None)
        results.append(
            (src, tuple(v for v in ids if v is not None), sep if sep is not None else float("nan"))
        )

    for ar in a_rows:
        mates = [
            (j, _sep_arcsec(ar, br))
            for j, br in enumerate(b_rows)
            if _sep_arcsec(ar, br) <= sep_arcsec
        ]
        for j, _ in mates:
            covered_b.add(j)
        if not mates:
            emit((ar["id"], None), None)  # singleton only when unmated
        for j, d in mates:  # at most one mate per partner catalogue
            emit((ar["id"], b_rows[j]["id"]), d)

    for j, br in enumerate(b_rows):
        if j not in covered_b:
            emit((None, br["id"]), None)

    return sorted((src, ids, sep if sep is not None else float("nan")) for src, ids, sep in results)


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_ray_union_matches_brute_force_oracle(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    a = pl.DataFrame(
        {
            "ra": (rng.normal(0.0, 0.02, 40) % 360.0).round(6),
            "dec": (rng.normal(0.0, 0.02, 40) % 90.0).round(6),
            "id": [f"A{i}" for i in range(40)],
        }
    )
    b = pl.DataFrame(
        {
            "ra": (rng.normal(0.0, 0.02, 25) % 360.0).round(6),
            "dec": (rng.normal(0.0, 0.02, 25) % 90.0).round(6),
            "id": [f"B{i}" for i in range(25)],
        }
    )
    base = tmp_path / "cats"
    src_a = _catalogue(base / "cata", "cata", a)
    src_b = _catalogue(base / "catb", "catb", b)

    out = tmp_path / "out"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=30.0,
        output_file=str(out),
        max_combinations_per_source=100_000,
    )

    df = _read_output(out)
    assert sorted(df["_src_cats"].unique().to_list()) == ["1", "1+2", "2"]
    oracle = _oracle_union(a, b, 30.0)

    def canonical(row) -> tuple[str, tuple[str, ...], float]:
        ids = tuple(v for v in (row.get("id"), row.get("id_2")) if v is not None)
        return (row["_src_cats"], ids, _row_sep(row))

    ray_rows = sorted(canonical(r) for r in df.to_dicts())
    assert len(ray_rows) == len(oracle)
    for got, want in zip(ray_rows, oracle, strict=True):
        assert got[0] == want[0], (got, want)
        assert got[1] == want[1], (got, want)
        assert (
            (got[2] == want[2])
            or (math.isnan(got[2]) and math.isnan(want[2]))
            or (abs(got[2] - want[2]) < 1e-4)
        ), (got, want)


def test_resume_skips_done_chunks(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    a = pl.DataFrame(
        {
            "ra": (rng.normal(0.0, 0.02, 30) % 360.0).round(6),
            "dec": (rng.normal(0.0, 0.02, 30) % 90.0).round(6),
            "id": [f"A{i}" for i in range(30)],
        }
    )
    b = pl.DataFrame(
        {
            "ra": (rng.normal(0.0, 0.02, 20) % 360.0).round(6),
            "dec": (rng.normal(0.0, 0.02, 20) % 90.0).round(6),
            "id": [f"B{i}" for i in range(20)],
        }
    )
    base = tmp_path / "cats"
    src_a = _catalogue(base / "a", "a", a)
    src_b = _catalogue(base / "b", "b", b)
    out = tmp_path / "out"
    ray_union.ray_union_match([src_a, src_b], sep_arcsec=20.0, output_file=str(out))

    chunks = list((out / "chunks").glob("*.parquet"))
    assert chunks
    mtimes = {p.name: p.stat().st_mtime_ns for p in chunks}
    state = (out / "resume.state").read_text()
    assert '"status": "done"' in state
    first_rows = sum(pl.read_parquet(p).height for _, _, p in hats_native.list_hats_pixels(out))

    # second run: chunks untouched (skipped), final dataset identical
    ray_union.ray_union_match([src_a, src_b], sep_arcsec=20.0, output_file=str(out))
    for p in (out / "chunks").glob("*.parquet"):
        assert p.stat().st_mtime_ns == mtimes[p.name]
    assert (
        sum(pl.read_parquet(p).height for _, _, p in hats_native.list_hats_pixels(out))
        == first_rows
    )
    assert '"status": "done"' in (out / "resume.state").read_text()


def test_far_partner_rows_survive_as_singles(tmp_path: Path) -> None:
    """Partner rows far outside the hub footprint (no mate within the radius)
    must not be lost: they come out as ``2`` singles inside the hub tile, in a
    valid (hats-readable) output tree."""
    a = pl.DataFrame(
        {
            "id": [f"A{i}" for i in range(50)],
            "ra": [10.0 + i * 0.001 for i in range(50)],
            "dec": [-5.0 + i * 0.001 for i in range(50)],
        }
    )
    b = pl.DataFrame(
        {
            "id": [f"B{i}" for i in range(12)],
            "ra": [80.0 + i * 0.001 for i in range(12)],
            "dec": [80.0 + i * 0.001 for i in range(12)],
        }
    )
    base = tmp_path / "src"
    src_a = _catalogue(base / "a", "a", a)
    src_b = _catalogue(base / "b", "b", b)
    out = tmp_path / "out"
    ray_union.ray_union_match([src_a, src_b], sep_arcsec=5.0, output_file=str(out))

    pixels = hats_native.list_hats_pixels(out)
    total = sum(pl.read_parquet(p).height for _, _, p in pixels)
    assert total == 62

    import hats  # noqa: PLC0415

    cat = hats.read_hats(out)  # raises on overlapping trees
    assert len(cat.get_healpix_pixels()) == len(pixels)
    df = _read_output(out)
    assert sorted(df["_src_cats"].unique().to_list()) == ["1", "2"]
    assert (df["_src_cats"] == "2").sum() == 12


def test_union_names_columns_as_the_in_memory_union(tmp_path: Path) -> None:
    """``id_2`` held the second catalogue's own ``id_2`` column or its ``id``,
    whichever the file lists first."""
    from xmatcher import CrossMatch

    first = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]})
    second = pl.DataFrame({"id_2": ["own"], "id": [2], "ra": [10.0], "dec": [0.0]})
    memory = CrossMatch().union_match([first, second], radius_arcsec=1.0, matches="all")
    assert memory is not None
    plan = ray_union.build_union_plan(
        [
            _pixeled_catalogue(tmp_path / name, name, frame, 1)
            for name, frame in (("a", first), ("b", second))
        ],
        sep_arcsec=1.0,
        task_rows=1000,
        chunk_memory_gib=1.0,
        max_combinations_per_source=1000,
        out_dir=str(tmp_path / "out"),
    )
    ray_union._run_chunk(plan, plan.chunks[0])
    (chunk,) = (tmp_path / "out" / "chunks").glob("*.parquet")
    names = ["id", "id_2", "id_2_2"]
    assert pl.read_parquet(chunk).select(names).rows() == memory.select(names).rows()
    assert memory.select(names).rows() == [(1, 2, "own")]


def test_cone_ranges_hold_every_cell_a_cone_meets() -> None:
    """``cdshealpix.cone_search`` left out cells a cone reaches only with a
    corner: the partitions there were never read, and their matches lost."""
    from xmatcher.healpix import healpix

    rng = np.random.default_rng(1)
    turn = np.linspace(0.0, 2.0 * np.pi, 720)
    for _ in range(400):
        order = int(rng.integers(0, 9))
        part = ray_union.PartitionPlan(order, int(rng.integers(0, 12 * 4**order)), "")
        depth = int(np.clip(order + rng.integers(-3, 4), 0, 10))
        radius = ray_union._cell_radii_deg([part])[0] + 10 ** rng.uniform(-4, 3) / 3600.0
        # Points all around the cone, on its edge and halfway to its centre.
        lon, lat = np.radians(ray_union._pixel_center_deg(order, part.pix))
        r = np.radians(radius) * np.array([[1.0 - 1e-9], [0.5]])
        sin_dec = np.sin(lat) * np.cos(r) + np.cos(lat) * np.sin(r) * np.cos(turn)
        ra = lon + np.arctan2(
            np.sin(turn) * np.sin(r) * np.cos(lat), np.cos(r) - np.sin(lat) * sin_dec
        )
        cells = healpix(
            np.degrees(ra).ravel() % 360.0, np.degrees(np.arcsin(sin_dec)).ravel(), depth
        )
        ranges = np.array(ray_union._cone_ranges(order, part.pix, radius, depth))
        assert (ranges[1:, 0] > ranges[:-1, 1]).all()
        interval = np.searchsorted(ranges[:, 0], cells, side="right") - 1
        assert (interval >= 0).all() and (cells < ranges[interval, 1]).all()


@pytest.mark.parametrize("engine", ["ray-union", "ray-anchor"])
def test_pairs_across_a_cell_corner_are_found(tmp_path: Path, engine: str) -> None:
    """The counterpart lies in a partition that meets the first one's at a corner."""
    from dataclasses import replace

    from xmatcher import ray_anchor

    a = pl.DataFrame({"ra": [146.25000983], "dec": [-29.99991656], "id": [1]})
    b = pl.DataFrame({"ra": [146.25001766], "dec": [-30.00003644], "id": [2]})
    sources = [
        replace(_pixeled_catalogue(tmp_path / name, name, frame, order), id_column="id")
        for name, frame, order in (("a", a, 2), ("b", b, 4))
    ]
    out = str(tmp_path / "out")
    if engine == "ray-anchor":
        anchor_plan = ray_anchor.build_anchor_plan(
            sources[0], sources[1:], sep_arcsec=2.0, out_dir=out
        )
        ray_anchor.run_anchor_partition(anchor_plan, 0)
        (written,) = (tmp_path / "out").rglob("Npix=*.parquet")
        assert pl.read_parquet(written).select("source_id", "id_b").rows() == [(1, 2)]
        return
    plan = ray_union.build_union_plan(
        sources,
        sep_arcsec=2.0,
        task_rows=1000,
        chunk_memory_gib=1.0,
        max_combinations_per_source=1000,
        out_dir=out,
    )
    rows = [ray_union._run_chunk(plan, chunk)["rows"] for chunk in plan.chunks]
    assert (sum(rows), [ray_union._run_rest(plan, rest)["rows"] for rest in plan.rest]) == (1, [])


def _tiled_catalogue(root: Path, name: str, df: pl.DataFrame, threshold: int) -> CatalogueSource:
    """Local HATS catalogue with real (threshold-tiled) partitions."""
    from xmatcher.mirror import _write_hats_native

    _write_hats_native(df, root, ra_column="ra", dec_column="dec", threshold=threshold)
    return CatalogueSource(name=name, is_local=True, path=root, ra_column="ra", dec_column="dec")


def test_rest_partition_rows_emitted_once(tmp_path: Path) -> None:
    """Regression: rows of a partition no earlier cone covers were emitted
    TWICE (own centre chunk + rest task).  Fine input tiling (threshold=15)
    with a far-flung B cluster: the far partition is genuinely uncovered, and
    the covered near rows are identical twins of A rows (matched at 0")."""
    a = pl.DataFrame(
        {
            "id": [f"A{i}" for i in range(40)],
            "ra": [10.0 + 0.001 * (i % 20) for i in range(40)],
            "dec": [-5.0 + 0.001 * (i % 20) for i in range(40)],
        }
    )
    b = pl.DataFrame(
        {
            "id": [f"Bnear{i}" for i in range(16)] + [f"Bfar{i}" for i in range(20)],
            "ra": [10.0 + 0.001 * i for i in range(16)] + [80.0 + 0.001 * i for i in range(20)],
            "dec": [-5.0 + 0.001 * i for i in range(16)] + [80.0 + 0.001 * i for i in range(20)],
        }
    )
    src_a = _tiled_catalogue(tmp_path / "a", "a", a, threshold=15)
    src_b = _tiled_catalogue(tmp_path / "b", "b", b, threshold=15)
    out = tmp_path / "out"
    ray_union.ray_union_match([src_a, src_b], sep_arcsec=5.0, output_file=str(out))

    plan = ray_union.last_plan()
    assert plan is not None
    assert plan.rest, "expected at least one uncovered (rest) partition"
    for r in plan.rest:  # every rest partition must be the far cluster
        rest_part = plan.catalogues[r.cat].partitions[r.part_idx]
        ra_c, dec_c = ray_union._pixel_center_deg(rest_part.order, rest_part.pix)
        assert abs(ra_c - 80.0) < 1.0 and abs(dec_c - 80.0) < 1.0, rest_part

    df = _read_output(out)
    oracle = _oracle_union(a, b, 5.0)

    def canonical(row) -> tuple[str, tuple[str, ...], float]:
        ids = tuple(v for v in (row.get("id"), row.get("id_2")) if v is not None)
        return (row["_src_cats"], ids, _row_sep(row))

    ray_rows = sorted(canonical(r) for r in df.to_dicts())
    assert len(ray_rows) == len(oracle), (len(ray_rows), len(oracle))
    for got, want in zip(ray_rows, oracle, strict=True):
        assert got[0] == want[0], (got, want)
        assert got[1] == want[1], (got, want)
        # engine sep has a ~0.003 arcsec float-noise floor for near-coincident
        # rows (chord from cos/sin roundtrip); ids above are the real contract
        assert (
            (got[2] == want[2])
            or (math.isnan(got[2]) and math.isnan(want[2]))
            or (abs(got[2] - want[2]) < 1e-2)
        ), (got, want)

    import hats  # noqa: PLC0415

    hats.read_hats(out)  # raises on overlapping trees
    total = sum(pl.read_parquet(p).height for _, _, p in hats_native.list_hats_pixels(out))
    assert total == 60  # 8 '1' (A twins at positions 16..19) + 32 '1+2' (A
    # twins at positions 0..15, each mated to one of the 16 Bnear rows)
    # + 20 '2' (Bfar)


def test_block_combos_gates_rows_with_lower_indexed_mate() -> None:
    """A centre row of catalogue j that ALSO has a lower-indexed mate is
    owned by that lower centre: its {j, k} sets must not star from HERE too
    (regression: the canonical filter only dropped combos *selecting* a
    lower partner, so a mated B row still emitted its {B, C} sets and
    participated twice; the sequential oracle emits one '1+2+3' row)."""
    radius = 5.0
    centre_ra = np.array([0.0])
    centre_dec = np.array([0.0005])  # 1.8" from the lower-indexed mate
    cat_sel, seps, srcs, _ = ray_union._block_combos(
        centre_ra,
        centre_dec,
        np.array([7], dtype=np.int64),
        [
            (np.array([0.0]), np.array([0.0])),  # catalogue 1 (LOWER)
            (np.array([0.0010]), np.array([0.0])),  # catalogue 3 (higher)
        ],
        radius,
        max_combinations_per_source=10_000,
        centre_label=2,
        cat_labels=[1, 3],
        centre_cat=1,
    )
    assert srcs == [], f"mated row must be skipped entirely, got {srcs}"
    # sanity: same row with NO lower mate keeps its {2,3} set + single handling
    cat_sel2, seps2, srcs2, _ = ray_union._block_combos(
        centre_ra,
        centre_dec,
        np.array([7], dtype=np.int64),
        [
            (np.array([], dtype=float), np.array([], dtype=float)),  # no A row
            (np.array([0.0010]), np.array([0.0])),
        ],
        radius,
        max_combinations_per_source=10_000,
        centre_label=2,
        cat_labels=[1, 3],
        centre_cat=1,
    )
    assert srcs2 == ["2+3"]
    assert np.isnan(seps2[0]).all()  # no mate in catalogue 1
    assert seps2[1] == pytest.approx([np.hypot(1.8, 3.6)], abs=1e-3)


def test_max_tuples_cap_full_product_under_cap_and_sep_cut() -> None:
    """max_combinations_per_source truncation: (1) products below the cap must emit EVERY
    combo (a per-partner pow-root cap dropped valid
    combos at max_combinations_per_source=10_000); (2) above the cap, the cut is by
    separation, not pool index."""
    n = 40
    ra = (0.00002 * np.arange(n)).round(9)  # 0.072" spacing, 2.9" span
    dec = np.zeros(n)
    radius = 5.0
    centre = (np.zeros(1), np.zeros(1))

    # product = 40 <= cap: every combo, in pool-index order, no singles
    cat_sel, seps, srcs, _ = ray_union._block_combos(
        centre[0],
        centre[1],
        np.array([0], dtype=np.int64),
        [(ra, dec), (np.array([], dtype=float), np.array([], dtype=float))],
        radius,
        max_combinations_per_source=10_000,
        centre_label=1,
        cat_labels=[2, 3],
    )
    assert len(seps[0]) == n
    assert all(s == "1+2" for s in srcs)
    assert np.allclose(seps[0], np.sort(seps[0]))  # index order == sep order here

    # product = 40 > cap 10: exactly the ten CLOSEST combos survive
    cat_sel, seps, srcs, _ = ray_union._block_combos(
        centre[0],
        centre[1],
        np.array([0], dtype=np.int64),
        [(ra, dec), (np.array([], dtype=float), np.array([], dtype=float))],
        radius,
        max_combinations_per_source=10,
        centre_label=1,
        cat_labels=[2, 3],
    )
    assert len(seps[0]) == 10
    expected = 0.00002 * np.arange(10) * 3600.0  # includes the exact zero-distance match
    np.testing.assert_allclose(np.sort(seps[0]), expected, atol=0.01)

    with pytest.raises(CrossMatchError, match="would omit 30 eligible source"):
        ray_union._block_combos(
            centre[0],
            centre[1],
            np.array([0], dtype=np.int64),
            [(ra, dec)],
            radius,
            max_combinations_per_source=10,
            centre_label=1,
            cat_labels=[2],
            block_label="test chunk",
            require_source_coverage=True,
        )


# --------------------------------------------------------------------------- #
# driver-level resilience: progress, resume.state, run.jsonl on a real run
# --------------------------------------------------------------------------- #
def test_driver_progress_state_and_run_log(tmp_path: Path) -> None:
    """A real (tiny) ray-union leaves a progress trail + audit log."""
    import json as _json

    from xmatcher import CrossMatch

    a = _catalogue(
        tmp_path / "a",
        "cat_a",
        pl.DataFrame(
            {
                "ra": [0.0, 0.5, 10.0],
                "dec": [0.0, 0.5, 10.0],
                "m": [1.0, 2.0, 3.0],
            }
        ),
    )
    b = _catalogue(
        tmp_path / "b",
        "cat_b",
        pl.DataFrame(
            {
                "ra": [0.00001, 0.50001, 80.0],
                "dec": [0.00001, 0.50001, -80.0],
                "n": [4.0, 5.0, 6.0],
            }
        ),
    )
    out = tmp_path / "driver.hats"
    msgs: list[str] = []
    cm = CrossMatch()
    assert a.path is not None and b.path is not None
    cm.union_match(
        [a.path, b.path],
        output_file=out,
        engine="ray-union",
        radius_arcsec=1.5,
        progress_cb=msgs.append,
    )
    assert (out / "run.jsonl").exists()
    assert (out / "resume.state").exists()

    state = _json.loads((out / "resume.state").read_text())
    assert state["status"] == "done"
    assert state["rows"] >= 3  # 2 matched pairs + 2 singles (1+2 == 3 rows)

    events = [_json.loads(line) for line in (out / "run.jsonl").read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "attempt_start"  # crossmatch driver wrapper
    assert "start" in kinds  # ray-union pipeline start
    assert kinds[-1] == "done"
    assert "chunk_done" in kinds
    assert any("ray-union:" in m and "%" in m for m in msgs), msgs

    joined = _read_output(out)
    assert {c for c in ("ra", "dec", "m", "n", "_src_cats", "sep_arcsec")} <= set(joined.columns)

    # Every task's telemetry is kept, keyed like its chunk file.
    plan = ray_union.last_plan()
    assert plan is not None
    keys = {c.key for c in plan.chunks} | {r.key for r in plan.rest}
    assert set(state["task_stats"]) == keys
    for stats in state["task_stats"].values():
        assert stats["seconds"] >= 0 and stats["peak_rss_gib"] > 0
        assert "centre_rows" in stats and "pool_rows" in stats

    # The end-of-run QA summary counts rows by membership.
    by_sources = joined["_src_cats"].value_counts().iter_rows()
    assert state["qa"]["rows_by_sources"] == dict(sorted(by_sources))
    assert state["qa"]["matched_rows"] == 2
    assert state["qa"]["ambiguous_centre_rows"] == 0
    # the pipeline's done event carries it too (the driver wrapper logs its own)
    assert [e["qa"] for e in events if e["event"] == "done" and "qa" in e] == [state["qa"]]


def test_union_counts_centre_rows_with_several_mates(tmp_path: Path) -> None:
    """A centre row with two candidate mates in one catalogue leads two row
    sets: the chunk reports it as ambiguous."""
    sources = [
        _pixeled_catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [10.0], "dec": [0.0]}), 6),
        _pixeled_catalogue(
            tmp_path / "b",
            "b",
            pl.DataFrame({"ra": [10.0, 10.0 + 0.5 / 3600], "dec": [0.0, 0.0]}),
            6,
        ),
    ]
    plan = ray_union.build_union_plan(
        sources,
        sep_arcsec=1.0,
        task_rows=100,
        chunk_memory_gib=1.0,
        max_combinations_per_source=10,
        out_dir=str(tmp_path / "out"),
    )
    result = ray_union._run_chunk(plan, plan.chunks[0])
    assert result["rows"] == 2
    assert result["stats"]["ambiguous_centre_rows"] == 1


def test_union_tasks_run_one_per_worker_process(monkeypatch) -> None:
    """A fresh worker per task returns the pools' memory and makes the peak
    RSS in task_stats the task's own; each task checks its worker and limits
    its threads first."""
    from xmatcher import ray_cluster

    chunk_fn = ray_union._chunk_task_factory()
    rest_fn = ray_union._rest_task_factory()
    assert chunk_fn._default_options["max_calls"] == 1
    assert rest_fn._default_options["max_calls"] == 1
    calls: list[object] = []
    monkeypatch.setattr(ray_cluster, "start_task", lambda expected: calls.append(expected))
    monkeypatch.setattr(ray_union, "_run_chunk", lambda plan, chunk: {"key": "c", "rows": 1})
    monkeypatch.setattr(ray_union, "_run_rest", lambda plan, rest: {"key": "r", "rows": 0})
    result = chunk_fn._function(None, None, {"python": "3.13"})
    assert result["stats"]["seconds"] >= 0 and result["stats"]["peak_rss_gib"] > 0
    assert rest_fn._function(None, None, None)["key"] == "r"
    assert calls == [{"python": "3.13"}, None]


def test_union_joins_the_cluster_before_it_plans(tmp_path: Path, monkeypatch) -> None:
    """A cluster that cannot be joined is reported before the planner reads
    every partition footer."""
    from xmatcher import ray_cluster

    source = _catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [1.0], "dec": [2.0]}))
    planned: list[bool] = []
    monkeypatch.setattr(ray_union, "build_union_plan", lambda *a, **k: planned.append(True))

    def refuse(ray, *, engine, settings=None):
        raise ray_cluster.RayInitError("cluster stopped", target=ray_cluster.LOCAL)

    monkeypatch.setattr(ray_cluster, "connect", refuse)
    with pytest.raises(CrossMatchError, match="cluster stopped"):
        ray_union.ray_union_match([source, source], sep_arcsec=1.0, output_file=str(tmp_path / "o"))
    assert planned == []


def test_union_without_ray_names_the_extra(tmp_path: Path, monkeypatch) -> None:
    import sys

    source = _catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [1.0], "dec": [2.0]}))
    monkeypatch.setitem(sys.modules, "ray", None)
    with pytest.raises(CrossMatchError, match=r"needs Ray: install xmatcher with the 'ray' extra"):
        ray_union.ray_union_match([source, source], sep_arcsec=1.0, output_file=str(tmp_path / "o"))


# --------------------------------------------------------------------------- #
# mixed HATS depths + RING ordering + RAY_ADDRESS-less init fallback
# --------------------------------------------------------------------------- #
def _pixeled_catalogue(path: Path, name: str, df: pl.DataFrame, order: int) -> CatalogueSource:
    """Local HATS catalogue tiled at ``order``: one parquet per occupied
    NESTED pixel (the mirror-layout shape the union reads)."""
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude

    path.mkdir(parents=True, exist_ok=True)
    pix = np.asarray(
        cdshealpix.lonlat_to_healpix(
            Longitude(df["ra"].to_numpy(), unit="deg"),
            Latitude(df["dec"].to_numpy(), unit="deg"),
            np.full(len(df), order, dtype=np.uint64),
        )
    )
    for p in np.unique(pix):
        sub = df.filter(pl.Series("_p", pix) == p)
        dirtree = (int(p) // 10000) * 10000
        rel = path / "dataset" / f"Norder={order}" / f"Dir={dirtree}" / f"Npix={int(p)}.parquet"
        rel.parent.mkdir(parents=True, exist_ok=True)
        sub.write_parquet(rel)
    (path / "properties").write_text(
        "dataproduct_type=object\nobs_collection=xmatcher-test\n"
        "hats_col_ra=ra\nhats_col_dec=dec\nhats_ordering=NESTED\n"
        "hats_nrows=%d\nhats_max_depth=%d\n" % (df.height, order)
    )
    return CatalogueSource(name=name, is_local=True, path=path, ra_column="ra", dec_column="dec")


def _ring_catalogue(path: Path, name: str, df: pl.DataFrame, order: int) -> CatalogueSource:
    """Local HATS catalogue with RING pixel ids on disk + ``hats_ordering=RING``
    (a mirror that preserved the source's own ordering)."""
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude

    path.mkdir(parents=True, exist_ok=True)
    nested = np.asarray(
        cdshealpix.lonlat_to_healpix(
            Longitude(df["ra"].to_numpy(), unit="deg"),
            Latitude(df["dec"].to_numpy(), unit="deg"),
            np.full(len(df), order, dtype=np.uint64),
        )
    )
    ring = np.asarray(cdshealpix.to_ring(nested, order))
    for p in np.unique(ring):
        sub = df.filter(pl.Series("_p", ring) == p)
        dirtree = (int(p) // 10000) * 10000
        rel = path / "dataset" / f"Norder={order}" / f"Dir={dirtree}" / f"Npix={int(p)}.parquet"
        rel.parent.mkdir(parents=True, exist_ok=True)
        sub.write_parquet(rel)
    (path / "properties").write_text(
        "dataproduct_type=object\nobs_collection=xmatcher-test\n"
        "hats_col_ra=ra\nhats_col_dec=dec\nhats_ordering=RING\n"
        "hats_nrows=%d\nhats_max_depth=%d\n" % (df.height, order)
    )
    return CatalogueSource(name=name, is_local=True, path=path, ra_column="ra", dec_column="dec")


def test_union_mixed_orders_oracle(tmp_path: Path) -> None:
    """Inputs at Norder 0 / 1 / 2: matches found across depth boundaries.

    The cone radius is sized by the coarsest partition diagonal, so the
    deeper catalogues' pixels are searched with the full radius and every
    in-radius pair is found whatever the input tilings.
    """
    from xmatcher.storage import open_storage

    a = pl.DataFrame(
        {
            "ra": [5.0, -5.0, 5.0, -5.0],
            "dec": [5.0, 5.0, -5.0, -5.0],
            "id": ["a0", "a1", "a2", "a3"],
        }
    )
    b = pl.DataFrame({"ra": [5.0005, 120.0], "dec": [5.0005, 30.0], "id": ["b0", "b1"]})
    c = pl.DataFrame(
        {
            "ra": [4.9995, 120.0005, 240.0, -120.0],
            "dec": [4.9995, 30.0005, -20.0, 60.0],
            "id": ["c0", "c1", "c2", "c3"],
        }
    )
    base = tmp_path / "cats"
    src_a = _pixeled_catalogue(base / "cata", "cata", a, 0)
    src_b = _pixeled_catalogue(base / "catb", "catb", b, 1)
    src_c = _pixeled_catalogue(base / "catc", "catc", c, 2)

    # the depth exercise is real: 1 / >=2 / >=4 partitions at orders 0/1/2
    def n_parts(src: CatalogueSource) -> int:
        return len(ray_union._list_partitions("", open_storage(str(src.path)), {})[0])

    assert n_parts(src_a) == 1
    assert n_parts(src_b) >= 2
    assert n_parts(src_c) >= 4

    out = tmp_path / "out"
    ray_union.ray_union_match(
        [src_a, src_b, src_c],
        sep_arcsec=60.0,
        output_file=str(out),
        max_combinations_per_source=100_000,
    )
    df = _read_output(out)
    _assert_matches_oracle(_ray_rows3(df), _oracle_union3(a, b, c, 60.0))

    # the specific cross-depth sets are present
    srcs = sorted(df["_src_cats"].unique().to_list())
    assert "1+2+3" in srcs  # a0-b0-c0 cluster across all three depths
    assert "2+3" in srcs  # b1-c1 at Norder 1 x Norder 2
    assert "3" in srcs  # c2, c3 singles
    # plan geometry keeps each catalogue's own depth
    plan = ray_union.last_plan()
    assert sorted({p.order for p in plan.catalogues[0].partitions}) == [0]
    assert sorted({p.order for p in plan.catalogues[1].partitions}) == [1]
    assert sorted({p.order for p in plan.catalogues[2].partitions}) == [2]


def test_union_ring_input_converted(tmp_path: Path) -> None:
    """A RING-ordered input is converted to NESTED in the plan: the union
    matches the oracle and the plan's pixels are the NESTED equivalents of
    the on-disk RING ids."""
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude

    a = pl.DataFrame({"ra": [0.0, 20.0], "dec": [0.0, 30.0], "id": ["a0", "a1"]})
    b = pl.DataFrame({"ra": [0.001, 20.0], "dec": [0.001, 30.0], "id": ["b0", "b1"]})
    base = tmp_path / "cats"
    src_a = _pixeled_catalogue(base / "cata", "cata", a, 1)
    src_b = _ring_catalogue(base / "catb", "catb", b, 1)

    def _pix(ra: float, dec: float, order: int) -> int:
        return int(
            np.asarray(
                cdshealpix.lonlat_to_healpix(
                    Longitude(np.array([ra]), unit="deg"),
                    Latitude(np.array([dec]), unit="deg"),
                    np.array([order], dtype=np.uint64),
                )
            )[0]
        )

    on_disk_ring = [
        int(np.asarray(cdshealpix.to_ring(np.asarray([_pix(ra, dec, 1)], dtype=np.uint64), 1))[0])
        for ra, dec in zip(b["ra"], b["dec"], strict=True)
    ]
    expected_nested = sorted(
        _pix(float(ra), float(dec), 1) for ra, dec in zip(b["ra"], b["dec"], strict=True)
    )
    # sanity: the fixture really is RING-tiled (ring ids != nested ids)
    assert on_disk_ring != expected_nested

    out = tmp_path / "out"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=60.0,
        output_file=str(out),
        max_combinations_per_source=100_000,
    )

    df = _read_output(out)
    oracle = _oracle_union(a, b, 60.0)

    def canonical(row) -> tuple[str, tuple[str, ...], float]:
        ids = tuple(v for v in (row.get("id"), row.get("id_2")) if v is not None)
        return (row["_src_cats"], ids, _row_sep(row))

    ray_rows = sorted(canonical(r) for r in df.to_dicts())
    assert len(ray_rows) == len(oracle)
    for got, want in zip(ray_rows, oracle, strict=True):
        assert got[0] == want[0], (got, want)
        assert got[1] == want[1], (got, want)

    plan = ray_union.last_plan()
    b_pix = sorted(p.pix for p in plan.catalogues[1].partitions)
    assert b_pix == expected_nested, (b_pix, expected_nested)


def test_ray_init_without_address_starts_private_local_cluster(tmp_path: Path, monkeypatch) -> None:
    """RAY_ADDRESS unset -> a private local cluster, never 'auto' discovery
    (which attaches to an unrelated cluster another process started)."""
    import ray

    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    calls: list[dict] = []
    real_init = ray.init

    def fake_init(**kw) -> object:
        calls.append(kw)
        return real_init(**kw, num_cpus=2, include_dashboard=False)

    monkeypatch.setattr(ray, "init", fake_init)
    try:
        a = _catalogue(
            tmp_path / "cata", "cata", pl.DataFrame({"ra": [0.0], "dec": [0.0], "id": ["a0"]})
        )
        b = _catalogue(
            tmp_path / "catb", "catb", pl.DataFrame({"ra": [0.001], "dec": [0.0], "id": ["b0"]})
        )
        out = tmp_path / "out"
        ray_union.ray_union_match(
            [a, b],
            sep_arcsec=60.0,
            output_file=str(out),
            max_combinations_per_source=100_000,
        )
        assert [call["address"] for call in calls] == ["local"]
        result = _read_output(out)
        assert result.select("id", "id_2").rows() == [("a0", "b0")]
    finally:
        ray.shutdown()


# --------------------------------------------------------------------------- #
# HATS Dir= convention (regression: Dir was `pix // 10000`, so any output
# pixel >= 10000 landed in a directory no HATS-conforming reader looks in)
# --------------------------------------------------------------------------- #
def test_hats_dir_follows_hats_convention() -> None:
    """`Dir=` must be ``(pix // 10000) * 10000`` — the value ``hats`` derives."""
    assert hats_dir(0) == 0
    assert hats_dir(9_999) == 0
    assert hats_dir(10_000) == 10_000
    assert hats_dir(12_345) == 10_000
    assert hats_dir(1_234_567) == 1_230_000

    pytest.importorskip("hats")
    from hats.pixel_math import HealpixPixel

    for pix in (0, 9_999, 10_000, 12_345, 1_234_567):
        assert hats_dir(pix) == HealpixPixel(0, pix).dir, pix


def _deep_pixel_catalogue(root: Path, name: str, df: pl.DataFrame, order: int) -> CatalogueSource:
    """HATS catalogue tiled at a chosen order (mirrors `_pixeled_catalogue`)."""
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude

    root.mkdir(parents=True, exist_ok=True)
    ra = df["ra"].to_numpy()
    dec = df["dec"].to_numpy()
    pix = np.asarray(
        cdshealpix.lonlat_to_healpix(
            Longitude(ra, unit="deg"), Latitude(dec, unit="deg"), np.full(len(df), order)
        )
    ).astype(np.int64)
    for p in np.unique(pix):
        sub = df.filter(pl.Series("_p", pix) == p)
        rel = (
            root
            / "dataset"
            / f"Norder={order}"
            / f"Dir={(int(p) // 10000) * 10000}"
            / f"Npix={int(p)}.parquet"
        )
        rel.parent.mkdir(parents=True, exist_ok=True)
        sub.write_parquet(rel)
    (root / "properties").write_text(
        "dataproduct_type=object\nobs_collection=xmatcher-test\n"
        "hats_col_ra=ra\nhats_col_dec=dec\nhats_ordering=NESTED\n"
        "hats_nrows=%d\nhats_max_depth=%d\n" % (df.height, order)
    )
    return CatalogueSource(name=name, is_local=True, path=root, ra_column="ra", dec_column="dec")


def test_union_output_dir_convention_for_deep_pixels(tmp_path: Path) -> None:
    """Output partitions above pixel 10000 must use the ``*10000`` Dir tree.

    The bug was invisible below Norder 7 (nside <= 64 has no pixel >= 10000),
    so a small deep-order input pins it: every emitted file, and every
    ``partition_info`` row, must agree with the ``hats`` library's
    ``HealpixPixel.dir``.
    """
    import cdshealpix
    from astropy.coordinates import Latitude, Longitude
    from hats.pixel_math import HealpixPixel

    order = 6
    # Pick a coordinate whose order-``order`` pixel is >= 10000.
    ra0, dec0 = None, -40.0
    for candidate in np.arange(0.0, 360.0, 5.0):
        pix = int(
            np.asarray(
                cdshealpix.lonlat_to_healpix(
                    Longitude(np.asarray([candidate]), unit="deg"),
                    Latitude(np.asarray([dec0]), unit="deg"),
                    order,
                )
            )[0]
        )
        if pix > 10_000:
            ra0 = float(candidate)
            break
    assert ra0 is not None, "no order-6 pixel > 10000 found"

    a = pl.DataFrame({"ra": [ra0], "dec": [dec0], "id": ["a"]})
    b = pl.DataFrame({"ra": [ra0 + 0.00005], "dec": [dec0], "id": ["b"]})
    src_a = _deep_pixel_catalogue(tmp_path / "a", "a", a, order)
    src_b = _deep_pixel_catalogue(tmp_path / "b", "b", b, order)

    out = tmp_path / "out"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=5.0,
        output_file=str(out),
        max_combinations_per_source=1_000,
    )

    files = sorted(out.rglob("Npix=*.parquet"))
    assert files, "expected output partitions"
    for f in files:
        order_name = f.parent.parent.name
        dir_name = f.parent.name
        pix = int(f.name.removeprefix("Npix=").removesuffix(".parquet"))
        assert pix > 10_000, f"test needs a deep pixel, got {pix}"
        expected = HealpixPixel(int(order_name.removeprefix("Norder=")), pix).dir
        assert dir_name == f"Dir={expected}", f"{f}: {dir_name} != Dir={expected}"

    info = pl.read_csv(out / "partition_info.csv")
    for row in info.iter_rows(named=True):
        assert row["Dir"] == HealpixPixel(row["Norder"], row["Npix"]).dir

    import hats  # noqa: PLC0415

    assert hats.read_hats(out).get_healpix_pixels(), "output must be readable"


@pytest.mark.parametrize("match_method", ["scaled-positional-errors", "error-ellipse"])
def test_ray_union_skyerr_and_skyellipse(tmp_path: Path, match_method: str) -> None:
    """ray_union_match with match_method='scaled-positional-errors' and 'error-ellipse' filters pairs by
    per-row N-sigma / 2-D Mahalanobis distance."""
    # Row 0: 0.45" apart with ~1.0" errors -> matches under max_normalized_offset=1.0
    # Row 1: 0.80" apart with tiny 0.05" errors -> rejected under max_normalized_offset=1.0
    a = pl.DataFrame(
        {
            "id": ["a0", "a1"],
            "ra": [10.0, 20.0],
            "dec": [0.0, 0.0],
            "rae": [1.0, 0.05],
            "dee": [1.0, 0.05],
            "corr": [0.0, 0.0],
        }
    )
    b = pl.DataFrame(
        {
            "id": ["b0", "b1"],
            "ra": [10.0 + 0.45 / 3600.0, 20.0 + 0.80 / 3600.0],
            "dec": [0.0, 0.0],
            "rae": [1.0, 0.05],
            "dee": [1.0, 0.05],
            "corr": [0.0, 0.0],
        }
    )
    src_a = dataclasses_replace_err(_catalogue(tmp_path / f"a_{match_method}", "a", a))
    src_b = dataclasses_replace_err(_catalogue(tmp_path / f"b_{match_method}", "b", b))
    out = tmp_path / f"out_{match_method}.hats"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=2.0,
        output_file=str(out),
        match_method=match_method,
        max_normalized_offset=1.0,
    )
    df = _read_output(out)
    # a0+b0 matched ("1+2"), a1 ("1") and b1 ("2") stayed unmatched singletons
    assert sorted(df["_src_cats"].to_list()) == ["1", "1+2", "2"]


def dataclasses_replace_err(src: CatalogueSource) -> CatalogueSource:
    from dataclasses import replace

    return replace(
        src,
        ra_err_column="rae",
        dec_err_column="dee",
        corr_column="corr",
        pos_err_units="arcsec",
    )


def test_ray_union_matches_at_the_target_epoch(tmp_path: Path) -> None:
    """A source moves to target_epoch with its proper motion; a catalogue at
    that epoch without proper motions stays where it is."""
    from dataclasses import replace

    # Source moves +100 mas/yr in RA over 16 years (2000 -> 2016) = +1.6 arcsec.
    a = pl.DataFrame(
        {
            "id": ["a0"],
            "ra": [10.0],
            "dec": [0.0],
            "pmra": [100.0],
            "pmdec": [0.0],
            "epoch": [2000.0],
        }
    )
    b = pl.DataFrame(
        {
            "id": ["b0"],
            "ra": [10.0 + 1.6 / 3600.0],
            "dec": [0.0],
            "epoch": [2016.0],
        }
    )
    src_a = replace(
        _catalogue(tmp_path / "a_pm", "a", a),
        pm_ra_column="pmra",
        pm_dec_column="pmdec",
        epoch_column="epoch",
        epoch=2000.0,
    )
    src_b = replace(
        _catalogue(tmp_path / "b_pm", "b", b),
        epoch_column="epoch",
        epoch=2016.0,
    )
    out = tmp_path / "out_pm.hats"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=0.5,
        output_file=str(out),
        target_epoch=2016.0,
    )
    df = _read_output(out)
    assert df.height == 1
    assert df["_src_cats"][0] == "1+2"
    # The catalogue keeps its position; the row's is the one it was matched at.
    assert df["ra"].to_list() == [10.0]
    assert df["_union_ra"][0] == pytest.approx(10.0 + 1.6 / 3600.0, abs=1e-8)
    assert "hats_coordinate_epoch=J2016.0" in (out / "hats.properties").read_text()
    assert not [column for column in df.columns if column.startswith("_xmatcher")]
    # The planner measured the move on the cluster and kept it per partition.
    plan = ray_union.last_plan()
    assert plan is not None
    moved = plan.catalogues[0].partitions[0].motion_deg * 3600.0
    assert moved == pytest.approx(1.6, rel=1e-3)
    assert plan.catalogues[1].partitions[0].motion_deg == 0.0  # no proper motion


def test_resume_invalidates_changed_input_and_preserves_existing_ray(tmp_path):
    import ray

    a = _pixeled_catalogue(
        tmp_path / "a", "a", pl.DataFrame({"ra": [42.0], "dec": [5.0], "id": ["a"]}), 2
    )
    b = _pixeled_catalogue(
        tmp_path / "b", "b", pl.DataFrame({"ra": [42.0], "dec": [5.0], "id": ["b"]}), 2
    )
    out = tmp_path / "out"
    ray.init(ignore_reinit_error=True, num_cpus=2, logging_level=40)
    try:
        ray_union.ray_union_match([a, b], sep_arcsec=1.0, output_file=str(out))
        assert ray.is_initialized(), "a library call must preserve the caller's Ray session"
        assert _read_output(out)["_src_cats"].to_list() == ["1+2"]
        file = hats_native.list_hats_pixels(b.path)[0][2]
        pl.DataFrame({"ra": [43.0], "dec": [5.0], "id": ["b"]}).write_parquet(file)
        ray_union.ray_union_match([a, b], sep_arcsec=1.0, output_file=str(out))
        assert set(_read_output(out)["_src_cats"]) == {"1", "2"}
    finally:
        ray.shutdown()


def test_resume_rejects_missing_or_corrupt_fingerprint(tmp_path):
    from xmatcher.exceptions import CrossMatchError

    a = _pixeled_catalogue(tmp_path / "a", "a", pl.DataFrame({"ra": [42.0], "dec": [5.0]}), 2)
    out = tmp_path / "out"
    (out / "chunks").mkdir(parents=True)
    pl.DataFrame({"sentinel": [1]}).write_parquet(out / "chunks" / "c0-00000.parquet")
    (out / "resume.state").write_text("interrupted JSON")
    with pytest.raises(CrossMatchError, match="fingerprint"):
        ray_union.ray_union_match([a, a], sep_arcsec=1.0, output_file=str(out))
    assert (out / "chunks" / "c0-00000.parquet").is_file()


# --------------------------------------------------------------------------- #
# output-size guard: a dense field must fail with advice, not OOM the worker
# --------------------------------------------------------------------------- #
def test_block_combos_stops_before_a_dense_expansion(monkeypatch) -> None:
    """Two pools of 40 coincident rows expand to 40 * 40 * 40 = 64k row sets.

    The budget is checked per row before any combination is materialised.
    """
    ra = np.linspace(10.0, 10.0 + 1e-4, 40)
    dec = np.zeros(40)
    with pytest.raises(ray_union.BlockOverflow, match="chunk c0-00000 rows 0-40"):
        ray_union._block_combos(
            ra,
            dec,
            np.arange(40, dtype=np.int64),
            [(ra.copy(), dec.copy()), (ra.copy(), dec.copy())],
            2.0,
            10_000,
            centre_label=1,
            cat_labels=(2, 3),
            max_block_rows=1_000,
            block_label="chunk c0-00000 rows 0-40",
        )


def _dense_pair(tmp_path: Path) -> list[CatalogueSource]:
    step = 0.1 / 3600.0  # 0.1 arcsec grid: every row has ~50 mates inside 2"
    rows = [(10.0 + (i % 10) * step, 5.0 + (i // 10) * step) for i in range(50)]
    ra = [r[0] for r in rows]
    dec = [r[1] for r in rows]
    return [
        _catalogue(
            tmp_path / "left", "left", pl.DataFrame({"ra": ra, "dec": dec, "id": range(50)})
        ),
        _catalogue(
            tmp_path / "right", "right", pl.DataFrame({"ra": ra, "dec": dec, "id2": range(50)})
        ),
    ]


def test_dense_block_is_split_to_fit_the_task_estimate(tmp_path: Path, monkeypatch) -> None:
    """A dense field expands a block far past its inputs.  The block is split
    until its output fits the allowance the task's memory estimate holds, and
    the rows are those of one unsplit block, in the same order."""
    sources = _dense_pair(tmp_path)

    def run(out: Path) -> pl.DataFrame:
        plan = ray_union.build_union_plan(
            sources,
            sep_arcsec=2.0,
            task_rows=10_000,
            chunk_memory_gib=1.0,
            max_combinations_per_source=100,
            out_dir=str(out),
        )
        (chunk,) = [c for c in plan.chunks if c.center == 0]
        ray_union._run_chunk(plan, chunk)
        return pl.read_parquet(out / "chunks" / f"{chunk.key}.parquet")

    sizes: list[int] = []
    real = ray_union._block_combos

    def recorded(centre_ra, *args, **kwargs):
        sizes.append(len(centre_ra))
        return real(centre_ra, *args, **kwargs)

    monkeypatch.setattr(ray_union, "_block_combos", recorded)
    split = run(tmp_path / "split")
    # 50 centre rows emit one set per mate: far over a 50 * 4 + 100 budget
    assert split.height > ray_union._block_rows(50, 100)
    assert sizes[0] == 50 and min(sizes) < 50
    monkeypatch.setattr(ray_union, "_BLOCK_ROWS_PER_CENTRE", 1000)
    sizes.clear()
    whole = run(tmp_path / "whole")
    assert sizes == [50]
    assert split.equals(whole)


def test_union_refuses_a_budget_below_one_output_block(tmp_path: Path) -> None:
    """Each task's estimate includes one output block, so a budget that
    cannot hold it is refused while planning, before any task runs."""
    with pytest.raises(CrossMatchError, match="--chunk-memory-gib"):
        ray_union.build_union_plan(
            _dense_pair(tmp_path),
            sep_arcsec=2.0,
            task_rows=10_000,
            chunk_memory_gib=1e-5,
            max_combinations_per_source=10_000,
            out_dir=str(tmp_path / "out"),
        )


def test_union_reserves_each_tasks_own_estimate(tmp_path: Path, monkeypatch) -> None:
    """Every task reserves the worker baseline plus its own data estimate
    (not a flat --chunk-memory-gib), and a task no worker can hold stops the
    run before anything is submitted."""
    from xmatcher import ray_cluster

    rng = np.random.default_rng(3)
    big = pl.DataFrame({"ra": rng.uniform(10, 10.5, 300), "dec": rng.uniform(5, 5.5, 300)})
    small = pl.DataFrame({"ra": [200.0], "dec": [-40.0]})
    sources = [
        _tiled_catalogue(tmp_path / "a", "a", pl.concat([big, small]), threshold=200),
        _tiled_catalogue(tmp_path / "b", "b", big, threshold=200),
    ]
    seen: dict[str, float] = {}

    def capture(ray, items, submit, on_result, *, request_of, **kwargs):
        for item in items:
            seen[item[1].key] = request_of(item)["memory"]
        raise RuntimeError("captured")

    monkeypatch.setattr(ray_cluster, "run_bounded", capture)
    with pytest.raises(RuntimeError, match="captured"):
        ray_union.ray_union_match(sources, sep_arcsec=1.0, output_file=str(tmp_path / "o1"))
    plan = ray_union.last_plan()
    assert plan is not None
    planned: list[Any] = [*plan.chunks, *plan.rest]
    tasks = {t.key: t for t in planned}
    assert seen == {
        k: float(ray_cluster.TASK_BASE_BYTES + t.memory_bytes) for k, t in tasks.items()
    }
    assert len(set(seen.values())) > 1  # sized per task

    full = dict(seen)
    for name, scale in (("o2", 0.5), ("o3", 0.0)):
        seen.clear()
        with pytest.raises(RuntimeError, match="captured"):
            ray_union.ray_union_match(
                sources,
                sep_arcsec=1.0,
                output_file=str(tmp_path / name),
                task_memory_scale=scale,
            )
        assert seen == {key: int(memory * scale) for key, memory in full.items()}

    monkeypatch.setattr(ray_cluster, "largest_worker_memory", lambda ray: 1024**3)
    seen.clear()
    with pytest.raises(
        CrossMatchError, match=r"reserves 2\.\d GiB of memory, more than any running worker"
    ):
        ray_union.ray_union_match(sources, sep_arcsec=1.0, output_file=str(tmp_path / "o2"))
    assert seen == {}


def test_ray_union_output_is_a_strictly_valid_hats_catalogue(tmp_path: Path) -> None:
    """The union tree must pass `hats` strict validation and read back in full."""
    import pyarrow.dataset as pds

    hats = pytest.importorskip("hats")
    from hats.io.validation import is_valid_catalog

    rng = np.random.default_rng(7)
    n = 400
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    a = _catalogue(
        tmp_path / "cata",
        "cata",
        pl.DataFrame({"ra": ra, "dec": dec, "id": [f"a{i}" for i in range(n)]}),
    )
    # Half of B sits on A, half far away; B also carries a column A lacks, so
    # merged pixels exercise the Null-typed columns of unmatched chunks.
    b_ra = np.concatenate([ra[: n // 2] + 1e-5, (ra[n // 2 :] + 90.0) % 360.0])
    b = _catalogue(
        tmp_path / "catb",
        "catb",
        pl.DataFrame(
            {"ra": b_ra, "dec": dec, "id": [f"b{i}" for i in range(n)], "mag": rng.normal(20, 1, n)}
        ),
    )
    out = tmp_path / "union.hats"
    ray_union.ray_union_match([a, b], sep_arcsec=1.0, output_file=str(out))

    assert is_valid_catalog(out, strict=True)
    rows = hats.read_hats(out).catalog_info.total_rows
    union = _read_output(out)
    assert rows == union.height
    assert union["_healpix_29"].null_count() == 0
    expected_index = healpix29(union["_union_ra"].to_numpy(), union["_union_dec"].to_numpy())
    np.testing.assert_array_equal(union["_healpix_29"].to_numpy(), expected_index)
    assert "hats_col_healpix=_healpix_29" in (out / "hats.properties").read_text()
    assert pds.parquet_dataset(str(out / "dataset" / "_metadata")).count_rows() == rows
    assert pds.dataset(str(out / "dataset"), format="parquet").count_rows() == rows


def test_ray_union_reads_coordinate_names_from_hats_properties(tmp_path: Path) -> None:
    """A tree such as PS1 (raMean/decMean) names its coordinates in `properties`."""

    def tree(path: Path, name: str, ra: list[float], ids: list[str]) -> CatalogueSource:
        df = pl.DataFrame({"raMean": ra, "decMean": [0.0] * len(ra), "objID": ids})
        (path / "dataset" / "Norder=0" / "Dir=0").mkdir(parents=True)
        df.write_parquet(path / "dataset" / "Norder=0" / "Dir=0" / "Npix=4.parquet")
        (path / "properties").write_text(
            "dataproduct_type=object\nobs_collection=ps1-like\nhats_col_ra=raMean\n"
            f"hats_col_dec=decMean\nhats_ordering=NESTED\nhats_nrows={df.height}\n"
        )
        return CatalogueSource(name=name, is_local=True, path=path)

    a = tree(tmp_path / "a", "a", [10.0, 20.0], ["a0", "a1"])
    b = tree(tmp_path / "b", "b", [10.0 + 0.5 / 3600, 30.0], ["b0", "b1"])
    out = tmp_path / "union.hats"
    ray_union.ray_union_match([a, b], sep_arcsec=1.0, output_file=str(out))

    union = _read_output(out)
    assert sorted(union["_src_cats"].to_list()) == ["1", "1+2", "2"]


@pytest.mark.parametrize("match_method", ["scaled-positional-errors", "error-ellipse"])
def test_ray_union_error_matchers_never_exceed_the_radius(
    tmp_path: Path, match_method: str
) -> None:
    """sep_arcsec is the hard ceiling, as in the serial engines: 10" errors do
    not merge a pair 5" apart at a 1" radius."""
    row = {"id": ["a0"], "ra": [10.0], "dec": [0.0], "rae": [10.0], "dee": [10.0], "corr": [0.0]}
    a = pl.DataFrame(row)
    b = a.with_columns(pl.lit("b0").alias("id"), (pl.col("ra") + 5.0 / 3600.0).alias("ra"))
    src_a = dataclasses_replace_err(_catalogue(tmp_path / "a", "a", a))
    src_b = dataclasses_replace_err(_catalogue(tmp_path / "b", "b", b))
    out = tmp_path / "out.hats"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=1.0,
        output_file=str(out),
        match_method=match_method,
        max_normalized_offset=3.0,
    )
    assert sorted(_read_output(out)["_src_cats"].to_list()) == ["1", "2"]


def test_ray_union_skyellipse_merges_a_close_pair_across_the_pole(tmp_path: Path) -> None:
    """0.72" apart across the pole with 0.5" errors: d2 = 1.04 <= 1.5**2."""
    dec = 90.0 - 0.36 / 3600.0
    row = {"id": ["a0"], "ra": [0.0], "dec": [dec], "rae": [0.5], "dee": [0.5], "corr": [0.0]}
    a = pl.DataFrame(row)
    b = a.with_columns(pl.lit("b0").alias("id"), pl.lit(180.0).alias("ra"))
    src_a = dataclasses_replace_err(_catalogue(tmp_path / "a", "a", a))
    src_b = dataclasses_replace_err(_catalogue(tmp_path / "b", "b", b))
    out = tmp_path / "out.hats"
    ray_union.ray_union_match(
        [src_a, src_b],
        sep_arcsec=5.0,
        output_file=str(out),
        match_method="error-ellipse",
        max_normalized_offset=1.5,
    )
    assert _read_output(out)["_src_cats"].to_list() == ["1+2"]
