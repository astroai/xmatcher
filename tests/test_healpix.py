"""One HEALPix rule (cdshealpix, as HATS uses) for every HATS writer, repair and QA check."""

from __future__ import annotations

import tomllib
from pathlib import Path

import cdshealpix
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.coordinates import Latitude, Longitude

from xmatcher import mirror
from xmatcher.convert import convert
from xmatcher.exceptions import CrossMatchError
from xmatcher.hats_qa import qa_hats
from xmatcher.healpix import HEALPIX29, healpix, healpix29
from xmatcher.repair_hats import repair_partitions_surgical

# Cell vertices and edges: torchsky.catalogs.healpix29 (0.6) puts these in a
# different order-29 cell than cdshealpix, and (45, 0) in another base cell.
_VERTICES = [(0.0, 0.0), (90.0, 0.0), (45.0, 0.0), (180.0, 0.0), (270.0, 0.0)]
_EDGES = [(0.0, 90.0), (0.0, -90.0), (45.0, 41.8103148957786), (135.0, -41.8103148957786)]


def _cds(ra: np.ndarray, dec: np.ndarray, order: int) -> np.ndarray:
    cells = cdshealpix.nested.lonlat_to_healpix(
        Longitude(ra, unit="deg"), Latitude(dec, unit="deg"), order
    )
    return np.asarray(cells, dtype=np.int64)


def _vertex_grid() -> tuple[np.ndarray, np.ndarray]:
    """Every vertex of the order-3 cells, plus the named points."""
    lon, lat = cdshealpix.nested.vertices(np.arange(12 * 4**3, dtype=np.uint64), 3)
    ra = np.degrees(np.asarray(lon.to_value("rad")).ravel()) % 360.0
    dec = np.degrees(np.asarray(lat.to_value("rad")).ravel())
    named = np.array(_VERTICES + _EDGES)
    return np.concatenate([ra, named[:, 0]]), np.concatenate([dec, named[:, 1]])


def test_the_rule_is_cdshealpix_at_every_vertex_and_order() -> None:
    ra, dec = _vertex_grid()
    index = healpix29(ra, dec)
    assert index.dtype == np.int64
    assert np.array_equal(index, _cds(ra, dec, 29))
    for order in (0, 1, 3, 7, 10, 18, 29):
        # A partition cell is the order-29 index shifted down: never a separate rule.
        assert np.array_equal(healpix(ra, dec, order), _cds(ra, dec, order)), order


def test_invalid_coordinates_raise_instead_of_panicking() -> None:
    with pytest.raises(CrossMatchError, match="non-finite or out-of-range"):
        healpix29([10.0, 20.0], [5.0, 91.0])
    with pytest.raises(CrossMatchError, match="non-finite or out-of-range"):
        healpix29([np.nan], [0.0])
    with pytest.raises(ValueError, match="order"):
        healpix([0.0], [0.0], 30)
    assert healpix29([], []).size == 0


def _vertex_frame() -> pl.DataFrame:
    rng = np.random.default_rng(7)
    ra = np.concatenate([[p[0] for p in _VERTICES + _EDGES], rng.uniform(0.0, 360.0, 200)])
    dec = np.concatenate(
        [[p[1] for p in _VERTICES + _EDGES], np.degrees(np.arcsin(rng.uniform(-1, 1, 200)))]
    )
    return pl.DataFrame({"source_id": np.arange(ra.size, dtype=np.int64), "ra": ra, "dec": dec})


def test_converted_tree_with_exact_vertices_passes_qa_layer2(tmp_path: Path) -> None:
    frame = _vertex_frame()
    frame.write_parquet(tmp_path / "v.parquet")
    convert(tmp_path / "v.parquet", tmp_path / "v.hats", hats_max_rows=20)
    report = qa_hats(tmp_path / "v.hats", tmp_path / "qa", id_cols=["source_id"])
    layer2 = report["layers"]["layer2_coordinates"]
    assert layer2["verdict"] == "PASS", layer2
    assert layer2["hp29_checked"] == frame.height
    assert layer2["hp29_mismatches"] == 0
    assert layer2["out_of_partition"] == 0
    # Every partition holds exactly the rows whose cdshealpix cell it is.
    for f in (tmp_path / "v.hats" / "dataset").glob("Norder=*/Dir=*/Npix=*.parquet"):
        part = pq.read_table(f)
        order = int(f.parent.parent.name.split("=")[1])
        pix = int(f.stem.split("=")[1])
        ra = part.column("ra").to_numpy()
        dec = part.column("dec").to_numpy()
        assert np.array_equal(part.column(HEALPIX29).to_numpy(), _cds(ra, dec, 29))
        assert np.all(_cds(ra, dec, order) == pix)


def test_mirrored_tree_with_exact_vertices_puts_each_row_in_its_cell(tmp_path: Path) -> None:
    frame = _vertex_frame()
    mirror._write_hats_native(frame, tmp_path / "m", ra_column="ra", dec_column="dec", threshold=20)
    report = qa_hats(tmp_path / "m", tmp_path / "qa", id_cols=["source_id"])
    layer2 = report["layers"]["layer2_coordinates"]
    assert layer2["out_of_partition"] == 0, layer2
    assert not layer2["issues"]
    rows = 0
    for f in (tmp_path / "m" / "dataset").glob("Norder=*/Dir=*/Npix=*.parquet"):
        part = pl.read_parquet(f)
        assert "_mask" not in part.columns
        order = int(f.parent.parent.name.split("=")[1])
        pix = int(f.stem.split("=")[1])
        assert np.all(_cds(part["ra"].to_numpy(), part["dec"].to_numpy(), order) == pix)
        rows += part.height
    assert rows == frame.height


def test_surgical_repair_leaves_cdshealpix_indices_alone(tmp_path: Path) -> None:
    frame = _vertex_frame()
    frame.write_parquet(tmp_path / "v.parquet")
    convert(tmp_path / "v.parquet", tmp_path / "v.hats", hats_max_rows=20)
    result = repair_partitions_surgical(tmp_path / "v.hats", recompute_hp29=True, dry_run=True)
    assert result["hp29_rows_fixed"] == 0
    assert result["partitions_modified"] == 0


def test_surgical_repair_writes_the_cdshealpix_index(tmp_path: Path) -> None:
    import pyarrow.compute as pc

    frame = _vertex_frame()
    frame.write_parquet(tmp_path / "v.parquet")
    convert(tmp_path / "v.parquet", tmp_path / "v.hats", hats_max_rows=1000)
    files = sorted((tmp_path / "v.hats" / "dataset").glob("Norder=*/Dir=*/Npix=*.parquet"))
    for f in files:
        table = pq.read_table(f)
        at = table.schema.get_field_index(HEALPIX29)
        wrong = pc.add(table.column(HEALPIX29), pa.scalar(1, pa.int64()))
        pq.write_table(table.set_column(at, HEALPIX29, wrong), f)
    result = repair_partitions_surgical(tmp_path / "v.hats", recompute_hp29=True)
    assert result["hp29_rows_fixed"] == frame.height
    for f in files:
        fixed = pq.read_table(f)
        assert np.array_equal(
            fixed.column(HEALPIX29).to_numpy(),
            _cds(fixed.column("ra").to_numpy(), fixed.column("dec").to_numpy(), 29),
        )


def test_cdshealpix_is_a_core_dependency_not_an_extra() -> None:
    """qa-hats and every HATS writer use it, so no extra may be needed for it."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    assert any(dep.replace(" ", "").startswith("cdshealpix>=") for dep in project["dependencies"])
    for extra, deps in project["optional-dependencies"].items():
        assert not any(dep.startswith("cdshealpix") for dep in deps), extra
