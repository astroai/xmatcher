"""Tests of the CANFAR repair scripts: ``scripts/canfar/repair_hats.py`` and ``repair_upstream_hats.py``."""

from __future__ import annotations

import errno
import importlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Any

import cdshealpix
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.coordinates import Latitude, Longitude

from xmatcher import hats_native, mirror
from xmatcher.convert import convert
from xmatcher.exceptions import CrossMatchError
from xmatcher.hats_qa import qa_hats

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "canfar"


def _script(name: str) -> Any:
    """A module of ``scripts/canfar``, imported as when a script there runs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(_SCRIPTS))
        return importlib.import_module(name)


repair_hats = _script("repair_hats")
deduplicate_hats_tree = repair_hats.deduplicate_hats_tree
fix_acl_public = repair_hats.fix_acl_public
repair_partitions_surgical = repair_hats.repair_partitions_surgical
repair_string_photometry_tree = repair_hats.repair_string_photometry_tree
upgrade_hats_metadata_additive = repair_hats.upgrade_hats_metadata_additive
verify_and_swap_staged_tree = repair_hats.verify_and_swap_staged_tree


def _hp29(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    return cdshealpix.nested.lonlat_to_healpix(
        Longitude(ra, unit="deg"),
        Latitude(dec, unit="deg"),
        np.full(ra.size, 29, dtype=np.uint64),
    ).astype(np.int64)


def _write_tree(
    root: Path,
    df: pl.DataFrame,
    *,
    ra_col: str = "ra",
    dec_col: str = "dec",
    threshold: int = 50,
    hats_v1: bool = True,
    epoch: str | None = None,
    survey_id: str | None = None,
) -> Path:
    if "_healpix_29" not in df.columns:
        ra = df[ra_col].cast(pl.Float64).to_numpy()
        dec = df[dec_col].cast(pl.Float64).to_numpy()
        df = df.with_columns(pl.Series("_healpix_29", _hp29(ra, dec)))
    mirror._write_hats_native(df, root, ra_column=ra_col, dec_column=dec_col, threshold=threshold)
    props_lines = [
        ln
        for ln in (root / "hats.properties").read_text(encoding="utf-8").splitlines()
        if not ln.startswith(("hats_epoch=", "hats_coordinate_epoch="))
    ]
    props_lines.extend(["hats_col_healpix=_healpix_29", "hats_col_healpix_order=29"])
    if epoch:
        props_lines.append(f"hats_coordinate_epoch={epoch}")
    if survey_id:
        props_lines.append(f"hats_cols_survey_id={survey_id}")
    if hats_v1:
        props_lines.append("hats_version=v1.0")
        (root / "hats.properties").write_text("\n".join(props_lines) + "\n", encoding="utf-8")
    else:  # a legacy v0 tree: only the old ``properties`` name
        (root / "properties").write_text("\n".join(props_lines) + "\n", encoding="utf-8")
        (root / "hats.properties").unlink()
    return root


def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    os.chmod(root, dir_mode)
    for p in root.rglob("*"):
        os.chmod(p, dir_mode if p.is_dir() else file_mode)


def test_repair_string_photometry_vector_and_scalar_sentinels(tmp_path: Path) -> None:
    """Cast J-PLUS/J-PAS vector strings + scalar strings to numeric with sentinels -> null."""
    df = pl.DataFrame(
        {
            "TILE_ID": ["99046", "99046", "99047", "99047"],
            "NUMBER": ["9", "22", "1", "2"],
            "ALPHA_J2000": [10.0, 10.1, 20.0, 20.1],
            "DELTA_J2000": [5.0, 5.1, 15.0, 15.1],
            "CLASS_STAR": ["0.98", "99.0", "", "NaN"],
            "MAG_SCALAR": ["18.5", "-99", "-999.0", "99"],
            "FLAGS": ["0 0 16", "NaN 0 0", "0 0 0", "1 2 3"],
            "MASK_FLAGS": ["1 1 0", "0 0 0", "NaN NaN 0", "0 1 0"],
            "MAG_AUTO": [
                "18.95 99.0000 19.10",
                "20.75 -99.0 -999",
                "NaN 21.00 20.50",
                "17.50 18.00 99.9",
            ],
            "MAG_ERR_AUTO": [
                "0.14 99.0000 0.20",
                "0.00 -0.05 0.12",
                "NaN 0.08 0.10",
                "0.05 0.06 99.0",
            ],
        }
    )
    src = _write_tree(
        tmp_path / "jplus_raw",
        df,
        ra_col="ALPHA_J2000",
        dec_col="DELTA_J2000",
        threshold=100,
    )
    # Raw tree fails Layer 1 due to string-typed photometry.
    raw_qa = qa_hats(src, tmp_path / "qa_raw", id_columns=["TILE_ID", "NUMBER"])
    assert raw_qa["layers"]["layer1_structure"]["verdict"] == "FAIL"

    staged = tmp_path / "jplus_staged"
    res = repair_string_photometry_tree(
        src,
        staged,
        epoch=2018.0,
        survey_id=["TILE_ID", "NUMBER"],
    )
    assert res["rows"] == 4
    assert res["cast_columns"]["TILE_ID"] == "scalar_int"
    assert res["cast_columns"]["CLASS_STAR"] == "scalar_float"
    assert res["cast_columns"]["MAG_SCALAR"] == "scalar_float"
    assert res["cast_columns"]["FLAGS"] == "list_int"
    assert res["cast_columns"]["MAG_AUTO"] == "list_float"
    assert res["cast_columns"]["MAG_ERR_AUTO"] == "list_float"

    repaired_df = hats_native.load_hats_all(
        mirror.CatalogueSource(name="rep", is_local=True, path=staged)
    ).sort(["TILE_ID", "NUMBER"])
    assert repaired_df.schema["TILE_ID"] == pl.Int64
    assert repaired_df.schema["CLASS_STAR"] == pl.Float32
    assert repaired_df.schema["MAG_SCALAR"] == pl.Float32
    assert repaired_df.schema["FLAGS"] == pl.List(pl.Int32)
    assert repaired_df.schema["MAG_AUTO"] == pl.List(pl.Float32)

    # Check exact sentinel -> null conversions (both scalar and list elements).
    assert repaired_df["CLASS_STAR"].to_list()[0] == pytest.approx(0.98, abs=1e-4)
    assert repaired_df["CLASS_STAR"].to_list()[1:] == [None, None, None]
    assert repaired_df["MAG_SCALAR"].to_list()[0] == pytest.approx(18.5, abs=1e-4)
    assert repaired_df["MAG_SCALAR"].to_list()[1:] == [None, None, None]
    mag_auto = repaired_df["MAG_AUTO"].to_list()
    assert mag_auto[0][1] is None  # 99.0000 -> null
    assert mag_auto[1][1] is None and mag_auto[1][2] is None  # -99, -999 -> null
    assert mag_auto[2][0] is None  # NaN -> null
    assert mag_auto[3][2] is None  # 99.9 -> null
    mag_err = repaired_df["MAG_ERR_AUTO"].to_list()
    assert mag_err[1][0] is None and mag_err[1][1] is None  # <= 0 errors -> null
    assert repaired_df["FLAGS"].to_list()[1] == [None, 0, 0]

    # Repaired tree passes ALL 6 QA layers!
    _chmod_tree(staged, 0o755, 0o644)
    qa_rep = qa_hats(
        staged, tmp_path / "qa_rep", id_columns=["TILE_ID", "NUMBER"], expect_acl="public"
    )
    assert qa_rep["overall_verdict"] == "PASS", qa_rep["layers"]


def test_deduplicate_hats_tree_within_and_cross_partition(tmp_path: Path) -> None:
    """Deterministic dedup keeps highest-completeness row within & across partitions and updates hats_nrows."""
    df = pl.DataFrame(
        {
            "source_id": [101, 101, 102, 103, 103],
            "RA": [10.0, 10.0, 10.1, 10.2, 200.0],  # 103 duplicated across two order-0 partitions
            "Dec": [5.0, 5.0, 5.1, 5.2, -45.0],
            "G_0": [float("nan"), 15.5, 16.0, 17.0, float("nan")],
            "CaHK_0": [float("nan"), 16.2, 16.8, 17.8, float("nan")],
            "FeH_Pristine": [float("nan"), -2.1, -1.5, -2.5, float("nan")],
        }
    )
    src = _write_tree(tmp_path / "pristine_raw", df, ra_col="RA", dec_col="Dec", threshold=10)
    staged = tmp_path / "pristine_staged"
    res = deduplicate_hats_tree(src, staged, id_cols=["source_id"], epoch=2016.0)

    assert res["rows_before"] == 5
    assert res["rows_after"] == 3
    assert res["dropped_within_partition"] == 1
    assert res["dropped_cross_partition"] == 1

    # Verify the more complete rows won for both source_id=101 (within) and source_id=103 (cross).
    out_df = hats_native.load_hats_all(
        mirror.CatalogueSource(name="dedup", is_local=True, path=staged)
    ).sort("source_id")
    assert out_df["source_id"].to_list() == [101, 102, 103]
    assert out_df["G_0"].to_list() == pytest.approx([15.5, 16.0, 17.0])
    assert out_df["FeH_Pristine"].to_list() == pytest.approx([-2.1, -1.5, -2.5])

    # Properties updated with exact hats_nrows=3 and hats_coordinate_epoch=J2016.0.
    props_txt = (staged / "hats.properties").read_text(encoding="utf-8")
    assert "hats_nrows=3" in props_txt
    assert "hats_coordinate_epoch=J2016.0" in props_txt

    _chmod_tree(staged, 0o755, 0o644)
    qa_rep = qa_hats(staged, tmp_path / "qa_dedup", id_columns=["source_id"], expect_acl="public")
    assert qa_rep["overall_verdict"] == "PASS", qa_rep["layers"]


def test_upgrade_hats_metadata_additive_and_acl_public(tmp_path: Path) -> None:
    """Additive upgrade writes hats.properties + epoch + _metadata without touching legacy properties or parquet files."""
    df = pl.DataFrame(
        {
            "source_id": [1, 2, 3, 4],
            "ra": [20.0, 20.1, 20.2, 20.3],
            "dec": [5.0, 5.1, 5.2, 5.3],
            "gmag": [17.0, 17.5, 18.0, 18.5],
        }
    )
    tree = _write_tree(tmp_path / "legacy_v0", df, hats_v1=False)
    legacy_bytes_before = (tree / "properties").read_bytes()
    pfile = hats_native.list_hats_pixels(tree)[0][2]
    mtime_before = pfile.stat().st_mtime_ns
    # Remove _common_metadata and _metadata to exercise generation.
    (tree / "dataset" / "_common_metadata").unlink()
    (tree / "dataset" / "_metadata").unlink()
    # Restrict permissions to 0o770 / 0o660 to test additive ACL fix.
    _chmod_tree(tree, 0o770, 0o660)

    acl_res = fix_acl_public(tree, dry_run=False)
    assert acl_res["paths_changed"] >= 3
    assert (stat.S_IMODE(os.stat(tree).st_mode) & 0o075) == 0o075  # group preserved + o+rX added

    up_res = upgrade_hats_metadata_additive(
        tree,
        epoch=2016.0,
        survey_id=["source_id"],
        generate_parquet_metadata=True,
        dry_run=False,
    )
    assert up_res["wrote_hats_properties"] is True
    assert up_res["generated_parquet_metadata"] is True
    assert up_res["meta_rows"] == 4
    # Legacy properties untouched; data parquet untouched!
    assert (tree / "properties").read_bytes() == legacy_bytes_before
    assert pfile.stat().st_mtime_ns == mtime_before
    assert (tree / "hats.properties").is_file()
    assert "hats_coordinate_epoch=J2016.0" in (tree / "hats.properties").read_text()
    assert (tree / "dataset" / "_common_metadata").is_file()
    assert (tree / "dataset" / "_metadata").is_file()


def test_repair_partitions_surgical_only_rewrites_affected_files(tmp_path: Path) -> None:
    """Surgical repair fixes _healpix_29 & dups ONLY on affected partitions, leaving clean partitions untouched."""
    # Place rows in 4 distinct order-0 HEALPix partitions.
    df = pl.DataFrame(
        {
            "object_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "ra": [45.0, 45.1, 135.0, 135.1, 225.0, 225.1, 315.0, 315.1],
            "dec": [20.0, 20.1, 20.0, 20.1, -20.0, -20.1, -20.0, -20.1],
            "gmag": [18.0, 18.1, 19.0, 19.1, 20.0, 20.1, 21.0, 21.1],
        }
    )
    tree = _write_tree(tmp_path / "euclid_like", df, epoch="J2024.0", survey_id="object_id")
    parts = hats_native.list_hats_pixels(tree)
    assert len(parts) == 4

    # Corrupt partition 0: flip 1 LSB in _healpix_29.
    p0 = parts[0][2]
    tbl0 = pq.read_table(p0).to_pydict()
    tbl0["_healpix_29"][0] = int(tbl0["_healpix_29"][0]) ^ 1
    pq.write_table(pa.table(tbl0), p0)

    # Corrupt partition 1: duplicate object_id across its 2 rows.
    p1 = parts[1][2]
    df1 = pl.read_parquet(p1).with_columns(pl.lit(999, dtype=pl.Int64).alias("object_id"))
    df1.write_parquet(p1)

    # Record inodes/mtimes of clean partitions 2 and 3.
    p2_stat_before = (parts[2][2].stat().st_ino, parts[2][2].stat().st_mtime_ns)
    p3_stat_before = (parts[3][2].stat().st_ino, parts[3][2].stat().st_mtime_ns)

    backup_dir = tmp_path / "surgical_bak"
    res = repair_partitions_surgical(
        tree,
        recompute_hp29=True,
        dedup_id_cols=["object_id"],
        epoch=2024.0,
        backup_dir=backup_dir,
        dry_run=False,
    )
    assert res["partitions_scanned"] == 4
    assert res["partitions_modified"] == 2
    assert res["hp29_rows_fixed"] == 1
    assert res["duplicate_rows_dropped"] == 1
    assert res["new_nrows"] == 7

    # Clean partitions 2 & 3 were NEVER rewritten!
    assert (parts[2][2].stat().st_ino, parts[2][2].stat().st_mtime_ns) == p2_stat_before
    assert (parts[3][2].stat().st_ino, parts[3][2].stat().st_mtime_ns) == p3_stat_before
    # Originals backed up.
    assert (backup_dir / p0.relative_to(tree)).is_file()
    assert (backup_dir / p1.relative_to(tree)).is_file()

    _chmod_tree(tree, 0o755, 0o644)
    qa_rep = qa_hats(tree, tmp_path / "qa_surgical", id_columns=["object_id"], expect_acl="public")
    assert qa_rep["overall_verdict"] == "PASS", qa_rep["layers"]


def test_verify_and_swap_staged_tree_blocks_fail_and_swaps_pass(tmp_path: Path) -> None:
    """Atomic stage-verify-swap refuses to overwrite target on QA FAIL, and swaps cleanly on PASS."""
    bad_df = pl.DataFrame(
        {
            "source_id": [1, 2],
            "ra": [10.0, 10.1],
            "dec": [5.0, 5.1],
            "MAG_AUTO": ["18.0", "19.0"],
        }
    )
    good_df = pl.DataFrame(
        {
            "source_id": [1, 2],
            "ra": [10.0, 10.1],
            "dec": [5.0, 5.1],
            "gmag": [18.0, 19.0],
        }
    )
    target = _write_tree(tmp_path / "live_target", bad_df, epoch="J2018.0", survey_id="source_id")
    bad_staged = _write_tree(
        tmp_path / "bad_staged", bad_df, epoch="J2018.0", survey_id="source_id"
    )
    good_staged = _write_tree(
        tmp_path / "good_staged", good_df, epoch="J2018.0", survey_id="source_id"
    )

    # 1. Failing staged tree must raise and leave live_target untouched.
    with pytest.raises(CrossMatchError, match="Refusing to swap"):
        verify_and_swap_staged_tree(
            bad_staged,
            target,
            qa_output_dir=tmp_path / "qa_bad",
            id_cols=["source_id"],
            epoch=2018.0,
        )
    assert (
        "MAG_AUTO"
        in hats_native.load_hats_all(
            mirror.CatalogueSource(name="t", is_local=True, path=target)
        ).columns
    )

    # 2. Passing staged tree swaps atomically and leaves backup of original target.
    swap_res = verify_and_swap_staged_tree(
        good_staged,
        target,
        qa_output_dir=tmp_path / "qa_good",
        id_cols=["source_id"],
        epoch=2018.0,
        chmod_public=True,
    )
    assert swap_res["swapped"] is True
    assert swap_res["qa_verdict"] == "PASS"
    assert swap_res["backup"] is not None and Path(swap_res["backup"]).is_dir()
    assert (
        "gmag"
        in hats_native.load_hats_all(
            mirror.CatalogueSource(name="t2", is_local=True, path=target)
        ).columns
    )


def test_verify_and_swap_handles_cephfs_same_stdev_exdev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-st_dev CephFS quota-boundary EXDEV falls back to sibling staging and swaps atomically."""
    old_df = pl.DataFrame(
        {
            "source_id": [1, 2],
            "ra": [10.0, 10.1],
            "dec": [5.0, 5.1],
            "gmag": [17.0, 18.0],
        }
    )
    new_df = pl.DataFrame(
        {
            "source_id": [1, 2],
            "ra": [10.0, 10.1],
            "dec": [5.0, 5.1],
            "gmag": [19.5, 20.5],
        }
    )
    staging_root = tmp_path / "quota_a"
    target_root = tmp_path / "quota_b"
    target = _write_tree(target_root / "catalog", old_df, epoch="J2018.0", survey_id="source_id")
    staged = _write_tree(staging_root / "catalog", new_df, epoch="J2018.0", survey_id="source_id")

    # Sanity check: both roots share st_dev (just like CephFS subtrees under different quotas).
    assert os.stat(staging_root).st_dev == os.stat(target_root).st_dev

    real_replace = os.replace

    def fake_cephfs_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        src_p = Path(src).resolve()
        dst_p = Path(dst).resolve()
        if src_p.parent != dst_p.parent:
            raise OSError(errno.EXDEV, "Invalid cross-device link", str(src), None, str(dst))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fake_cephfs_replace)

    swap_res = verify_and_swap_staged_tree(
        staged,
        target,
        qa_output_dir=tmp_path / "qa_exdev",
        id_cols=["source_id"],
        epoch=2018.0,
        chmod_public=True,
    )
    assert swap_res["swapped"] is True
    assert swap_res["qa_verdict"] == "PASS"
    assert swap_res["backup"] is not None and Path(swap_res["backup"]).is_dir()

    loaded = hats_native.load_hats_all(
        mirror.CatalogueSource(name="exdev_t", is_local=True, path=target)
    ).sort("source_id")
    assert loaded["gmag"].to_list() == [19.5, 20.5]

    # No stray rename-probe or .new-* staging remnants left in either root.
    for root_dir in (staging_root, target_root):
        names = [p.name for p in root_dir.iterdir()]
        assert not any("rename-probe" in n for n in names), names
        assert not any(".new-" in n for n in names), names


def test_canfar_repair_upstream_script_end_to_end(tmp_path: Path) -> None:
    """Exercise scripts/canfar/repair_upstream_hats.py Batch A, Batch B, and Re-QA end-to-end."""
    mod = _script("repair_upstream_hats")

    hats_root = tmp_path / "hats"
    staging_root = tmp_path / "staging"
    qa_root = tmp_path / "qa"

    # Synthetic jplus/dr3 (string phot) + pristine/dr2 (dups) + clauds (0o660 ACL) + sdss (dup)
    _write_tree(
        hats_root / "jplus" / "dr3",
        pl.DataFrame(
            {
                "TILE_ID": ["1", "1"],
                "NUMBER": ["10", "11"],
                "ALPHA_J2000": [10.0, 10.1],
                "DELTA_J2000": [5.0, 5.1],
                "CLASS_STAR": ["0.95", "0.10"],
                "FLAGS": ["0 0", "0 0"],
                "MASK_FLAGS": ["0 0", "1 1"],
                "MAG_APER_3_0": ["18.1 19.2", "99.0 20.1"],
                "MAG_ERR_APER_3_0": ["0.1 0.2", "99.0 0.3"],
                "MAG_PSFCOR": ["18.0 19.1", "99.0 20.0"],
                "MAG_ERR_PSFCOR": ["0.1 0.2", "99.0 0.3"],
                "MAG_AUTO": ["17.9 19.0", "99.0 19.9"],
                "MAG_ERR_AUTO": ["0.1 0.2", "99.0 0.3"],
            }
        ),
        ra_col="ALPHA_J2000",
        dec_col="DELTA_J2000",
    )
    _write_tree(
        hats_root / "pristine" / "dr2",
        pl.DataFrame(
            {
                "source_id": [10, 10, 20],
                "RA": [15.0, 15.0, 15.1],
                "Dec": [5.0, 5.0, 5.1],
                "G_0": [float("nan"), 16.5, 17.2],
            }
        ),
        ra_col="RA",
        dec_col="Dec",
    )
    clauds_dir = _write_tree(
        hats_root / "clauds",
        pl.DataFrame({"id": [1, 2], "ra": [30.0, 30.1], "dec": [-5.0, -5.1], "gmag": [19.0, 20.0]}),
        hats_v1=False,
    )
    _chmod_tree(clauds_dir, 0o770, 0o660)
    _write_tree(
        hats_root / "sdss" / "photoprimary_dr13",
        pl.DataFrame(
            {
                "id": [5, 5, 6],
                "RA": [40.0, 40.0, 40.1],
                "DEC": [10.0, 10.0, 10.1],
                "rmag": [18.0, 18.0, 19.0],
            }
        ),
        ra_col="RA",
        dec_col="DEC",
    )

    rc_a = mod.main(
        [
            "--batch",
            "A",
            "--execute",
            "--hats-root",
            str(hats_root),
            "--staging-root",
            str(staging_root),
            "--qa-root",
            str(qa_root),
            "--gaia-ref",
            "",
        ]
    )
    assert rc_a == 0
    rc_b = mod.main(
        [
            "--batch",
            "B",
            "--execute",
            "--hats-root",
            str(hats_root),
            "--staging-root",
            str(staging_root),
            "--qa-root",
            str(qa_root),
            "--gaia-ref",
            "",
        ]
    )
    assert rc_b == 0
    rc_qa = mod.main(
        [
            "--batch",
            "re-qa",
            "--hats-root",
            str(hats_root),
            "--staging-root",
            str(staging_root),
            "--qa-root",
            str(qa_root),
            "--gaia-ref",
            "",
        ]
    )
    assert rc_qa == 0
    summary = json.loads((qa_root / "repair_summary_batch_re-qa.json").read_text())
    verdicts = {r["survey"]: r["overall_verdict"] for r in summary["results"]["re_qa"]}
    assert verdicts == {
        "clauds": "PASS",
        "jplus/dr3": "PASS",
        "pristine/dr2": "PASS",
        "sdss/photoprimary_dr13": "PASS",
    }


def test_re_qa_goes_on_after_a_directory_that_is_no_catalogue(tmp_path: Path) -> None:
    (tmp_path / "hats" / "clauds").mkdir(parents=True)
    _small_tree(tmp_path / "hats" / "gaia" / "dr3")
    results = _script("repair_upstream_hats").run_re_qa(
        hats_root=tmp_path / "hats",
        qa_root=tmp_path / "qa",
        gaia_ref=None,
        only=None,
        sample_parts=8,
    )
    verdicts = {r["survey"]: r["overall_verdict"] for r in results}
    assert verdicts.pop("clauds") == "ERROR"
    assert verdicts and "ERROR" not in verdicts.values()


def test_permission_denied_resilience_in_acl_metadata_and_batch_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PermissionError on externally-owned trees skips cleanly without aborting Batch A."""
    mod = _script("repair_upstream_hats")

    hats_root = tmp_path / "hats"
    staging_root = tmp_path / "staging"
    qa_root = tmp_path / "qa"

    clauds_dir = _write_tree(
        hats_root / "clauds",
        pl.DataFrame({"id": [1, 2], "ra": [30.0, 30.1], "dec": [-5.0, -5.1], "gmag": [19.0, 20.0]}),
        hats_v1=False,
    )
    _chmod_tree(clauds_dir, 0o770, 0o660)

    des_dir = _write_tree(
        hats_root / "des" / "y6_gold",
        pl.DataFrame(
            {
                "COADD_OBJECT_ID": [10, 11],
                "RA": [12.0, 12.1],
                "DEC": [-3.0, -3.1],
                "g": [18.0, 19.0],
            }
        ),
        ra_col="RA",
        dec_col="DEC",
        hats_v1=False,
    )

    real_chmod = os.chmod

    def fake_chmod(path: str | os.PathLike[str], mode: int) -> None:
        if Path(path).name == "properties" and "clauds" in str(path):
            raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
        real_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", fake_chmod)

    # 1. Direct fix_acl_public skips denied file and fixes the rest.
    acl_res = fix_acl_public(clauds_dir, dry_run=False)
    assert acl_res["status"] == "skipped_permission_denied"
    assert acl_res["skipped_permission_denied"] == 1
    assert acl_res["paths_changed"] >= 1

    # 2. Direct upgrade_hats_metadata_additive skips non-writable tree cleanly.
    real_atomic_write = repair_hats.write_text_atomic

    def fake_atomic_write(text: str, path: Path) -> None:
        if "clauds" in str(path):
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        real_atomic_write(text, path)

    monkeypatch.setattr(repair_hats, "write_text_atomic", fake_atomic_write)

    meta_denied = upgrade_hats_metadata_additive(clauds_dir, epoch=2018.0, dry_run=False)
    assert meta_denied["status"] == "skipped_permission_denied"
    assert meta_denied["wrote_hats_properties"] is False

    # 3. Batch A with --skip-rebuilds survives clauds PermissionError and still upgrades des/y6_gold.
    # (`clauds/properties` is still 0o660 because step 1 was denied.)
    rc = mod.main(
        [
            "--batch",
            "A",
            "--skip-rebuilds",
            "--execute",
            "--hats-root",
            str(hats_root),
            "--staging-root",
            str(staging_root),
            "--qa-root",
            str(qa_root),
            "--gaia-ref",
            "",
        ]
    )
    assert rc == 0
    assert (des_dir / "hats.properties").is_file()
    summary = json.loads((qa_root / "repair_summary_batch_A.json").read_text())
    batch_a = summary["results"]["batch_A"]
    clauds_acl = [
        r for r in batch_a if r.get("survey") == "clauds" and r.get("action") == "fix_acl_public"
    ]
    clauds_meta = [
        r
        for r in batch_a
        if r.get("survey") == "clauds" and r.get("action") == "upgrade_hats_metadata_additive"
    ]
    des_meta = [
        r
        for r in batch_a
        if r.get("survey") == "des/y6_gold" and r.get("action") == "upgrade_hats_metadata_additive"
    ]
    assert len(clauds_acl) == 1 and clauds_acl[0]["skipped_permission_denied"] == 1
    assert len(clauds_meta) == 1 and clauds_meta[0]["status"] == "skipped_permission_denied"
    assert len(des_meta) == 1 and des_meta[0]["status"] == "ok"
    assert des_meta[0]["wrote_hats_properties"] is True


def test_surgical_repair_keeps_the_exact_arrow_and_parquet_schema(
    tmp_path: Path,
) -> None:
    """Surgical repair preserves nullable=False / Arrow types / format_version so append_row_groups passes."""
    tree = tmp_path / "euclid_nonnull"
    dataset = tree / "dataset"

    strict_schema = pa.schema(
        [
            pa.field("_healpix_29", pa.int64(), nullable=False),
            pa.field("object_id", pa.int64(), nullable=False),
            pa.field("ra", pa.float64(), nullable=True),
            pa.field("dec", pa.float64(), nullable=True),
            pa.field("gmag", pa.float32(), nullable=True),
            pa.field("flag_u32", pa.uint32(), nullable=True),
            pa.field("label", pa.string(), nullable=True),
        ],
        metadata={b"hats_test": b"euclid"},
    )

    # Create 2 order-0 partitions (pix 0 and pix 1) with exact strict_schema & Parquet v1.0.
    coords = [
        (0, np.array([45.0, 45.1]), np.array([20.0, 20.1]), [100, 101]),
        (1, np.array([135.0, 135.1]), np.array([20.0, 20.1]), [200, 201]),
    ]
    part_paths: list[Path] = []
    pinfo_rows: list[dict[str, int]] = []
    combined_meta: pq.FileMetaData | None = None
    for idx, (pix, ra, dec, oids) in enumerate(coords):
        hp29 = _hp29(ra, dec)
        if idx == 0:
            hp29 = hp29.copy()
            hp29[0] ^= 1  # 1-LSB mismatch on partition 0 only
        pdir = dataset / "Norder=0" / "Dir=0"
        pdir.mkdir(parents=True, exist_ok=True)
        pfile = pdir / f"Npix={pix}.parquet"
        tbl = pa.table(
            {
                "_healpix_29": pa.array(hp29, type=pa.int64()),
                "object_id": pa.array(oids, type=pa.int64()),
                "ra": pa.array(ra, type=pa.float64()),
                "dec": pa.array(dec, type=pa.float64()),
                "gmag": pa.array([18.5, 19.2], type=pa.float32()),
                "flag_u32": pa.array([1, 2], type=pa.uint32()),
                "label": pa.array(["a", "b"], type=pa.string()),
            },
            schema=strict_schema,
        )
        pq.write_table(tbl, pfile, version="1.0")
        meta = pq.ParquetFile(pfile).metadata
        meta.set_file_path(pfile.relative_to(dataset).as_posix())
        if combined_meta is None:
            combined_meta = meta
        else:
            combined_meta.append_row_groups(meta)
        part_paths.append(pfile)
        pinfo_rows.append({"Norder": 0, "Npix": pix})

    assert combined_meta is not None
    pq.write_metadata(strict_schema, dataset / "_common_metadata", version="1.0")
    combined_meta.write_metadata_file(dataset / "_metadata")
    pl.DataFrame(pinfo_rows).write_csv(tree / "partition_info.csv")
    (tree / "hats.properties").write_text(
        "\n".join(
            [
                "#HATS catalog",
                "obs_collection=euclid_nonnull",
                "dataproduct_type=object",
                "hats_version=v1.0",
                "hats_ordering=NESTED",
                "hats_nrows=4",
                "hats_col_ra=ra",
                "hats_col_dec=dec",
                "hats_col_healpix=_healpix_29",
                "hats_col_healpix_order=29",
                "hats_coordinate_epoch=J2024.0",
                "hats_cols_survey_id=object_id",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    p0, p1 = part_paths
    p1_stat_before = (p1.stat().st_ino, p1.stat().st_mtime_ns)
    backup_dir = tmp_path / "backups"

    res = repair_partitions_surgical(
        tree,
        recompute_hp29=True,
        dedup_id_cols=["object_id"],
        epoch=2024.0,
        backup_dir=backup_dir,
        dry_run=False,
    )
    assert res["partitions_modified"] == 1
    assert res["hp29_rows_fixed"] == 1
    assert res["new_nrows"] == 4
    # Clean partition 1 untouched.
    assert (p1.stat().st_ino, p1.stat().st_mtime_ns) == p1_stat_before
    # Rewritten partition 0 preserves exact Arrow & Parquet schema (nullable=False, v1.0, metadata).
    p1_schema = pq.read_schema(p1)
    assert pq.read_schema(p0).equals(p1_schema, check_metadata=True)
    assert pq.read_schema(p0).field("_healpix_29").nullable is False
    assert pq.read_schema(p0).metadata == {b"hats_test": b"euclid"}
    assert pq.ParquetFile(p0).schema.equals(pq.ParquetFile(p1).schema)
    assert pq.ParquetFile(p0).metadata.format_version == "1.0"
    _chmod_tree(tree, 0o755, 0o644)
    qa_rep = qa_hats(tree, tmp_path / "qa_strict", id_columns=["object_id"], expect_acl="public")
    assert qa_rep["overall_verdict"] == "PASS", qa_rep["layers"]


# --------------------------------------------------------------------------- #
# Staging, backups and read-only roots: nothing that exists is lost
# --------------------------------------------------------------------------- #
def _small_tree(root: Path) -> Path:
    df = pl.DataFrame(
        {
            "source_id": np.arange(6, dtype=np.int64),
            "ra": [10.0, 10.1, 10.2, 200.0, 200.1, 200.2],
            "dec": [5.0, 5.1, 5.2, -30.0, -30.1, -30.2],
            "mag": ["18.1", "18.2", "99", "17.0", "17.5", "-99"],
        }
    )
    return _write_tree(root, df, threshold=100, survey_id="source_id")


def _listing(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


@pytest.mark.parametrize("where", ["same", "inside", "parent"])
def test_staging_that_overlaps_the_source_is_refused_before_deleting(
    tmp_path: Path, where: str
) -> None:
    tree = _small_tree(tmp_path / "cats" / "tree")
    before = _listing(tree)
    staging = {
        "same": tree,
        "inside": tree / "dataset" / "staged",
        "parent": tmp_path / "cats",
    }[where]
    with pytest.raises(CrossMatchError, match="must not be, lie inside or contain"):
        repair_string_photometry_tree(tree, staging)
    with pytest.raises(CrossMatchError, match="must not be, lie inside or contain"):
        deduplicate_hats_tree(tree, staging, id_cols=["source_id"])
    assert _listing(tree) == before


def _rows(root: Path) -> pl.DataFrame:
    return hats_native.load_hats_all(mirror.CatalogueSource(name="t", is_local=True, path=root))


def _bytes(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_staging_replaces_an_existing_tree_only_when_asked(tmp_path: Path) -> None:
    tree = _small_tree(tmp_path / "tree")
    staging = _small_tree(tmp_path / "another_catalogue")
    before = _bytes(staging)
    calls = (
        lambda **k: repair_string_photometry_tree(tree, staging, **k),
        lambda **k: deduplicate_hats_tree(tree, staging, id_cols=["source_id"], **k),
    )
    for call in calls:
        with pytest.raises(CrossMatchError, match="already holds a HATS tree"):
            call()
        assert _bytes(staging) == before
    assert calls[1](overwrite=True)["rows_after"] == 6
    assert _bytes(staging) != before
    # overwrite never extends to a directory that is no HATS tree.
    unrelated = tmp_path / "notes"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("mine")
    with pytest.raises(CrossMatchError, match="holds no HATS tree"):
        repair_string_photometry_tree(tree, unrelated, overwrite=True)
    assert (unrelated / "keep.txt").read_text() == "mine"


def test_a_failed_rebuild_leaves_the_staging_directory_as_it_was(tmp_path: Path) -> None:
    src = _write_tree(tmp_path / "raw", _four_partition_frame(MAG_APER=["18 19"] * 8), threshold=2)
    staging = _small_tree(tmp_path / "staged")
    before = _bytes(staging)
    with pytest.raises(CrossMatchError, match="not in the tree"):
        repair_string_photometry_tree(src, staging, scalar_float_cols=["NOPE"], overwrite=True)
    with pytest.raises(CrossMatchError, match="holds several numbers"):
        repair_string_photometry_tree(src, staging, scalar_float_cols=["MAG_APER"], overwrite=True)
    assert _bytes(staging) == before
    # The message's advice works in the same new directory after a failure.
    fresh = tmp_path / "fresh"
    with pytest.raises(CrossMatchError, match="pass it in list_float_cols"):
        repair_string_photometry_tree(src, fresh, scalar_float_cols=["MAG_APER"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["raw", "staged"]
    assert repair_string_photometry_tree(src, fresh, list_float_cols=["MAG_APER"])["rows"] == 8


@pytest.mark.parametrize("blank", [None, "", "  "])
def test_dedup_keeps_every_row_without_a_complete_key(tmp_path: Path, blank: str | None) -> None:
    ids = ["a", "a", "b", blank, blank, blank, blank, "c"]
    src = _write_tree(tmp_path / "raw", _four_partition_frame(name=ids), threshold=100)
    res = deduplicate_hats_tree(src, tmp_path / "staged", id_cols=["name"])
    assert (res["rows_before"], res["rows_after"], res["rows_without_id"]) == (8, 7, 4)
    assert _rows(tmp_path / "staged")["name"].to_list().count(blank) == 4
    # A composite key with one missing part identifies nothing either.
    res = deduplicate_hats_tree(src, tmp_path / "staged2", id_cols=["name", "object_id"])
    assert (res["rows_after"], res["rows_without_id"]) == (8, 4)


def test_surgical_dedup_keeps_rows_without_an_id(tmp_path: Path) -> None:
    ids = pl.Series([1, 1, None, None, None, None, 5, 6], dtype=pl.Int64)
    frame = _four_partition_frame().with_columns(object_id=ids)
    tree = _write_tree(tmp_path / "tree", frame, threshold=2)
    res = repair_partitions_surgical(tree, dedup_id_cols=["object_id"])
    assert (res["duplicate_rows_dropped"], res["new_nrows"]) == (1, 7)
    assert _rows(tree)["object_id"].null_count() == 4


def test_swap_never_replaces_an_existing_backup_path(tmp_path: Path) -> None:
    frame = _four_partition_frame(gmag=[18.0] * 8)
    staged = _write_tree(tmp_path / "staged", frame, survey_id="object_id", epoch="J2016.0")
    target = _write_tree(tmp_path / "live", frame, survey_id="object_id", epoch="J2016.0")
    folder = tmp_path / "backups"
    folder.mkdir()
    (folder / "thesis.txt").write_text("precious")
    before = _bytes(target)
    with pytest.raises(CrossMatchError, match="already exists"):
        verify_and_swap_staged_tree(
            staged, target, qa_output_dir=tmp_path / "qa", backup_path=folder, allow_warn=True
        )
    assert (folder / "thesis.txt").read_text() == "precious"
    assert _bytes(target) == before and staged.is_dir()
    done = verify_and_swap_staged_tree(
        staged, target, qa_output_dir=tmp_path / "qa", backup_path=folder / "live", allow_warn=True
    )
    assert done["swapped"] and _bytes(folder / "live") == before


def test_swap_changes_permissions_only_when_asked_and_never_in_a_dry_run(tmp_path: Path) -> None:
    frame = _four_partition_frame(gmag=[18.0] * 8)
    staged = _write_tree(tmp_path / "staged", frame, survey_id="object_id", epoch="J2016.0")
    _chmod_tree(staged, 0o700, 0o600)

    def swap(**options: Any) -> dict[str, Any]:
        return verify_and_swap_staged_tree(
            staged, tmp_path / "live", qa_output_dir=tmp_path / "qa", allow_warn=True, **options
        )

    def modes(root: Path) -> set[int]:
        return {stat.S_IMODE(p.stat().st_mode) for p in [root, *root.rglob("*")]}

    assert swap(dry_run=True, chmod_public=True)["swapped"] is False
    assert modes(staged) == {0o700, 0o600}
    assert swap()["swapped"] is True
    assert modes(tmp_path / "live") == {0o700, 0o600}


@pytest.mark.parametrize(
    "column, kind, value",
    [
        ("MAG_AUTO", "scalar_float_cols", "<21.5"),
        ("MAG_AUTO", None, "<21.5"),
        ("NUMBER", "scalar_int_cols", "9.7"),
        ("FLAGS", "list_int_cols", "0 4294967296"),
        ("MAG_APER", "list_float_cols", "18.1 bad"),
    ],
)
def test_string_repair_refuses_text_the_cast_would_lose(
    tmp_path: Path, monkeypatch, column: str, kind: str | None, value: str
) -> None:
    good = "1 2" if (kind or "").startswith("list") else "18"
    # Partitions are in _healpix_29 order: row 8 is the first of the last one, and row 7
    # is past what auto-detection samples.
    values = [good] * 6 + [value, good]
    monkeypatch.setattr(repair_hats, "_SAMPLE_ROWS", 1)
    src = _write_tree(tmp_path / "raw", _four_partition_frame(**{column: values}), threshold=100)
    options = {kind: [column]} if kind else {}
    lost = value.split()[-1]
    with pytest.raises(CrossMatchError, match=f"{column}.*{re.escape(lost)}.*null_text"):
        repair_string_photometry_tree(src, tmp_path / "staged", **options)
    assert not (tmp_path / "staged").exists()
    repair_string_photometry_tree(src, tmp_path / "staged", null_text=[lost], **options)
    out = _rows(tmp_path / "staged").sort("object_id")[column].to_list()
    repaired = out.pop(6)
    assert repaired is None or repaired[-1] is None
    assert None not in out


def test_repair_writes_refuse_a_read_only_root(tmp_path: Path, monkeypatch) -> None:
    from xmatcher.exceptions import ReadOnlyRootError

    community = tmp_path / "community"
    tree = _small_tree(community / "survey" / "dr1")
    outside = _small_tree(tmp_path / "work" / "tree")
    monkeypatch.setenv("XMATCHER_COMMUNITY_ROOTS", str(community))
    os.chmod(tree, 0o700)
    before = {p: p.stat().st_mode for p in [tree, *tree.rglob("*")]}
    listing = _listing(community)
    for call in (
        lambda: repair_partitions_surgical(tree, recompute_hp29=True, dedup_id_cols=["source_id"]),
        lambda: repair_partitions_surgical(outside, backup_dir=community / "bak"),
        lambda: fix_acl_public(tree),
        lambda: upgrade_hats_metadata_additive(tree, epoch=2016.0),
        lambda: repair_string_photometry_tree(outside, community / "staged"),
        lambda: deduplicate_hats_tree(outside, community / "staged", id_cols=["source_id"]),
        lambda: verify_and_swap_staged_tree(outside, tree, qa_output_dir=tmp_path / "qa"),
        lambda: verify_and_swap_staged_tree(
            outside, tmp_path / "work" / "new", qa_output_dir=tmp_path / "qa", backup_path=community
        ),
        lambda: qa_hats(outside, community / "qa"),
    ):
        with pytest.raises(ReadOnlyRootError):
            call()
    assert _listing(community) == listing
    assert {p: p.stat().st_mode for p in before} == before
    # Reading is fine: dry runs and QA of the read-only tree.
    assert repair_partitions_surgical(tree, recompute_hp29=True, dry_run=True)["dry_run"]
    assert fix_acl_public(tree, dry_run=True)["paths_changed"] > 0
    assert qa_hats(tree, tmp_path / "qa_ro")["overall_verdict"] in ("PASS", "WARN", "FAIL")
    assert _listing(community) == listing


# --------------------------------------------------------------------------- #
# Column kinds, schema scan, uniform schema, dedup, index
# --------------------------------------------------------------------------- #
def _four_partition_frame(**extra: list) -> pl.DataFrame:
    """Eight rows in four order-0 pixels (two rows each)."""
    return pl.DataFrame(
        {
            "object_id": np.arange(1, 9, dtype=np.int64),
            "ra": [45.0, 45.1, 135.0, 135.1, 225.0, 225.1, 315.0, 315.1],
            "dec": [20.0, 20.1, 20.0, 20.1, -20.0, -20.1, -20.0, -20.1],
            **extra,
        }
    )


def test_string_repair_cleans_only_magnitude_like_columns(tmp_path: Path) -> None:
    """Fluxes and ivars keep -99/99; metadata text (``*_ID``, ``*_UNIT``) is never cast."""
    df = pl.DataFrame(
        {
            "ra": [10.0, 10.1, 10.2, 10.3],
            "dec": [5.0, 5.1, 5.2, 5.3],
            "FLUX_AUTO": ["-99.0", "99", "12.5", "NaN"],
            "FLUX_IVAR_G": ["99", "-99", "0.5", ""],
            "psfFluxIvar": ["-99", "1e3", "2", "3"],
            "MAG_AUTO": ["-99", "18.5", "99", "20"],
            "MAGERR_AUTO": ["0.1", "-0.05", "0.2", "99"],
            "e_Gmag": ["0.01", "0", "-99", "0.02"],
            "CLASS_STAR": ["0.98", "99.0", "", "NaN"],
            "MAG_ID": ["1", "2", "3", "4"],
            "FLUX_UNIT": ["1", "1", "1", "1"],
            "MAG_BAND": ["1", "2", "3", "4"],
            "MAG_LABEL": ["AB", "AB", "", "AB"],
        }
    )
    src = _write_tree(tmp_path / "raw", df, threshold=100)
    res = repair_string_photometry_tree(src, tmp_path / "staged")
    out = hats_native.load_hats_all(
        mirror.CatalogueSource(name="s", is_local=True, path=tmp_path / "staged")
    ).sort("ra")

    assert out["FLUX_AUTO"].to_list() == [-99.0, 99.0, 12.5, None]
    assert out["FLUX_IVAR_G"].to_list() == [99.0, -99.0, 0.5, None]
    assert out["psfFluxIvar"].to_list() == [-99.0, 1000.0, 2.0, 3.0]
    assert out["MAG_AUTO"].to_list() == [None, 18.5, None, 20.0]
    assert out["MAGERR_AUTO"].to_list() == pytest.approx([0.1, None, 0.2, None])
    assert out["e_Gmag"].to_list() == pytest.approx([0.01, None, None, 0.02])
    assert out["CLASS_STAR"].to_list() == pytest.approx([0.98, None, None, None])
    for text in ("MAG_ID", "FLUX_UNIT", "MAG_BAND", "MAG_LABEL"):
        assert out[text].dtype == pl.String, text
        assert text not in res["cast_columns"]
    assert out["MAG_ID"].to_list() == ["1", "2", "3", "4"]
    assert res["not_numeric_columns"] == ["MAG_LABEL"]


def test_string_repair_reads_every_partition_and_never_drops_vector_values(
    tmp_path: Path,
) -> None:
    """A vector column empty in the first partition is still a list; a scalar cast that would
    drop numbers raises."""
    vec = ["", "", "", "", "18 19 20", "18.5 99 21", "", "17 17 17"]
    src = _write_tree(tmp_path / "raw", _four_partition_frame(MAG_APER=vec), threshold=2)
    assert len(hats_native.list_hats_pixels(src)) == 4
    res = repair_string_photometry_tree(src, tmp_path / "staged")
    assert res["cast_columns"]["MAG_APER"] == "list_float"
    out = hats_native.load_hats_all(
        mirror.CatalogueSource(name="s", is_local=True, path=tmp_path / "staged")
    ).sort("object_id")
    assert out["MAG_APER"].to_list()[4:6] == [[18.0, 19.0, 20.0], [18.5, None, 21.0]]
    assert out["MAG_APER"].to_list()[0] is None

    with pytest.raises(CrossMatchError, match="holds several numbers in one value"):
        repair_string_photometry_tree(src, tmp_path / "staged2", scalar_float_cols=["MAG_APER"])
    with pytest.raises(CrossMatchError, match="not in the tree"):
        repair_string_photometry_tree(src, tmp_path / "staged3", scalar_float_cols=["NOPE"])


def test_dataset_metadata_refuses_files_with_different_schemas(tmp_path: Path) -> None:
    tree = _write_tree(tmp_path / "tree", _four_partition_frame(gmag=[18.0] * 8), threshold=2)
    parts = hats_native.list_hats_pixels(tree)
    odd = parts[2][2]
    pl.read_parquet(odd).with_columns(pl.col("gmag").cast(pl.Float32)).write_parquet(odd)
    for meta in (tree / "dataset").glob("_*metadata"):
        meta.unlink()
    with pytest.raises(CrossMatchError, match="different schema") as err:
        upgrade_hats_metadata_additive(tree, generate_parquet_metadata=True)
    assert odd.name in str(err.value) and parts[0][2].name in str(err.value)


def _split_partition(path: Path, first_rows: int) -> Path:
    """Turn a leaf ``Npix=N.parquet`` into an ``Npix=N/`` directory of two files."""
    table = pq.read_table(path)
    path.unlink()
    folder = path.with_suffix("")
    folder.mkdir()
    pq.write_table(table.slice(0, first_rows), folder / "part0.parquet")
    pq.write_table(table.slice(first_rows), folder / "part1.parquet")
    return folder


def test_surgical_dedup_spans_the_files_of_one_partition(tmp_path: Path) -> None:
    df = _four_partition_frame(gmag=[18.0, 18.1, 19.0, float("nan"), 20.0, 20.1, 21.0, 21.1])
    df = df.with_columns(
        pl.when(pl.col("object_id") == 4).then(3).otherwise(pl.col("object_id")).alias("object_id")
    )
    tree = _write_tree(tmp_path / "tree", df, threshold=2)
    pix = next(
        p
        for _, _, p in hats_native.list_hats_pixels(tree)
        if pl.read_parquet(p)["object_id"].to_list().count(3) == 2
    )
    folder = _split_partition(pix, 1)
    assert len(list(folder.glob("*.parquet"))) == 2

    dry = repair_partitions_surgical(tree, dedup_id_cols=["object_id"], dry_run=True)
    assert dry["duplicate_rows_dropped"] == 1
    res = repair_partitions_surgical(tree, dedup_id_cols=["object_id"])
    assert res["duplicate_rows_dropped"] == 1
    assert res["new_nrows"] == 7
    kept = pl.read_parquet(sorted(folder.glob("*.parquet")))
    assert kept["object_id"].to_list() == [3]
    assert kept["gmag"].to_list() == [19.0]  # the complete row wins
    info = pl.read_csv(tree / "partition_info.csv")
    assert info["count"].sum() == 7


def test_surgical_fixes_null_healpix_and_updates_a_parquet_index(tmp_path: Path) -> None:
    tree = _write_tree(tmp_path / "tree", _four_partition_frame(gmag=[18.0] * 8), threshold=2)
    target = hats_native.list_hats_pixels(tree)[1][2]
    table = pq.read_table(target)
    good = table.column("_healpix_29").to_pylist()
    hp = pa.array([None, *good[1:]], type=pa.int64())
    ids = pa.array([table.column("object_id")[0].as_py()] * table.num_rows, type=pa.int64())
    table = table.set_column(table.schema.get_field_index("_healpix_29"), "_healpix_29", hp)
    table = table.set_column(table.schema.get_field_index("object_id"), "object_id", ids)
    pq.write_table(table, target)
    # A tree indexed by partition_info.parquet only.
    pl.read_csv(tree / "partition_info.csv").write_parquet(tree / "partition_info.parquet")
    (tree / "partition_info.csv").unlink()

    res = repair_partitions_surgical(tree, recompute_hp29=True, dedup_id_cols=["object_id"])
    assert res["hp29_rows_fixed"] == 1
    assert res["duplicate_rows_dropped"] == 1
    assert pq.read_table(target).column("_healpix_29").to_pylist() == [good[0]]
    assert not (tree / "partition_info.csv").exists()
    info = pl.read_parquet(tree / "partition_info.parquet")
    assert info["count"].sum() == 7
    for row in info.iter_rows(named=True):
        files = hats_native.list_hats_pixels(tree)
        path = next(p for o, n, p in files if (o, n) == (row["Norder"], row["Npix"]))
        assert row["count"] == pq.ParquetFile(path).metadata.num_rows
        assert row["file_size"] == path.stat().st_size


def test_dedup_external_buckets_keep_the_complete_row(tmp_path: Path, monkeypatch) -> None:
    """Many tiny hash buckets give the same result: one complete row per id."""
    rng = np.random.default_rng(3)
    n = 120
    ids = rng.integers(0, 40, size=n)
    ra = rng.choice([45.0, 135.0, 225.0, 315.0], size=n) + rng.uniform(0, 1, n)
    dec = rng.choice([20.0, -20.0], size=n) + rng.uniform(0, 1, n)
    # Row i is "complete" only when it is the first occurrence of its id.
    first = np.zeros(n, dtype=bool)
    first[np.unique(ids, return_index=True)[1]] = True
    order = rng.permutation(n)  # shuffle so the complete row is anywhere
    df = pl.DataFrame(
        {
            "source_id": ids[order],
            "ra": ra[order],
            "dec": dec[order],
            "g": np.where(first, 18.0, np.nan)[order],
            "row": np.arange(n)[order],
        }
    )
    src = _write_tree(tmp_path / "raw", df, threshold=20, survey_id="source_id")
    monkeypatch.setattr(repair_hats, "_DEDUP_BUCKET_ROWS", 3)
    res = deduplicate_hats_tree(src, tmp_path / "staged", id_cols=["source_id"])
    n_ids = len(np.unique(ids))
    assert res["rows_after"] == n_ids
    assert res["dropped_within_partition"] + res["dropped_cross_partition"] == n - n_ids
    out = hats_native.load_hats_all(
        mirror.CatalogueSource(name="s", is_local=True, path=tmp_path / "staged")
    )
    assert out["source_id"].n_unique() == n_ids
    assert out["g"].to_list() == [18.0] * n_ids
    assert not list((tmp_path / "staged").glob(".dedup-keys*"))


def test_staged_rebuild_of_a_legacy_tree_writes_only_hats_properties(tmp_path: Path) -> None:
    """A staged rebuild is a new tree: hats.properties, never a legacy ``properties`` copy.

    Its ``_metadata`` lists every row group (the shared footer writer).
    """
    df = pl.DataFrame(
        {
            "source_id": [1, 1, 2, 3],
            "ra": [10.0, 10.0, 10.1, 200.0],
            "dec": [5.0, 5.0, 5.1, -45.0],
            "g": [15.0, 15.1, 16.0, 17.0],
        }
    )
    src = _write_tree(tmp_path / "legacy", df, threshold=10, hats_v1=False)
    assert (src / "properties").is_file() and not (src / "hats.properties").exists()
    staged = tmp_path / "staged"
    deduplicate_hats_tree(src, staged, id_cols=["source_id"])
    assert (staged / "hats.properties").is_file()
    assert not (staged / "properties").exists()
    meta = pq.read_metadata(staged / "dataset" / "_metadata")
    assert meta.num_rows == 3


# --------------------------------------------------------------------------- #
# Surgical repair: checks first, recovers from an interruption, keeps backups
# --------------------------------------------------------------------------- #
def _tree_with_a_duplicate(root: Path) -> Path:
    """Eight rows in four partitions; ``object_id`` 1 appears twice in one of them."""
    frame = _four_partition_frame(gmag=[18.0] * 8)
    first = pl.col("object_id") == 2
    return _write_tree(
        root,
        frame.with_columns(object_id=pl.when(first).then(1).otherwise("object_id")),
        threshold=2,
    )


@pytest.mark.parametrize("problem", ["index", "schema"])
def test_surgical_repair_checks_the_tree_before_it_writes(tmp_path: Path, problem: str) -> None:
    tree = _tree_with_a_duplicate(tmp_path / "tree")
    if problem == "index":
        info = tree / "partition_info.csv"
        pl.read_csv(info)[:-1].write_csv(info)
        match = "does not list the partitions on disk"
    else:
        odd = hats_native.list_hats_pixels(tree)[-1][2]
        pl.read_parquet(odd).with_columns(extra=pl.lit(1.5)).write_parquet(odd)
        match = "different schema"
    before = _bytes(tree)
    with pytest.raises(CrossMatchError, match=match):
        repair_partitions_surgical(tree, dedup_id_cols=["object_id"])
    assert _bytes(tree) == before


def test_surgical_repair_of_a_tree_whose_first_partition_is_empty(tmp_path: Path) -> None:
    """An empty directory, listed with no rows, came before the files with an ID column."""
    tree = _tree_with_a_duplicate(tmp_path / "tree")
    order, pix, first = hats_native.list_hats_pixels(tree)[0]
    rows = pl.read_parquet(first).height
    first.unlink()
    first.with_suffix("").mkdir()
    index = pl.read_csv(tree / "partition_info.csv")
    here = (pl.col("Norder") == order) & (pl.col("Npix") == pix)
    index = index.with_columns(pl.when(here).then(0).otherwise("count").alias("count"))
    index.write_csv(tree / "partition_info.csv")
    kept = _rows(tree)["object_id"].n_unique()
    assert rows and repair_partitions_surgical(tree, dedup_id_cols=["object_id"])
    assert _rows(tree).height == kept


def test_a_missing_gaia_reference_stops_the_repairs(tmp_path: Path, capsys) -> None:
    """Its checks were skipped without a word, and the staged trees swapped in."""
    options = ["--batch", "re-qa", "--hats-root", str(tmp_path), "--qa-root", str(tmp_path / "qa")]
    with pytest.raises(SystemExit):
        _script("repair_upstream_hats").main([*options, "--gaia-ref", str(tmp_path / "gone")])
    assert "--gaia-ref" in capsys.readouterr().err


def test_an_interrupted_surgical_repair_is_finished_by_the_next_run(
    tmp_path: Path, monkeypatch
) -> None:
    tree = _tree_with_a_duplicate(tmp_path / "tree")
    original = _bytes(tree)

    def interrupt(*_args: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(repair_hats, "_update_partition_indexes", interrupt)
        with pytest.raises(KeyboardInterrupt):
            repair_partitions_surgical(
                tree, dedup_id_cols=["object_id"], backup_dir=tmp_path / "bak"
            )
    assert _rows(tree).height == 7
    assert "hats_nrows=8" in (tree / "hats.properties").read_text()

    res = repair_partitions_surgical(tree, dedup_id_cols=["object_id"], backup_dir=tmp_path / "bak")
    assert (res["resumed"], res["partitions_modified"], res["new_nrows"]) == (True, 0, 7)
    assert "hats_nrows=7" in (tree / "hats.properties").read_text()
    assert pl.read_csv(tree / "partition_info.csv")["count"].sum() == 7
    assert pq.read_metadata(tree / "dataset" / "_metadata").num_rows == 7
    assert _listing(tree) == sorted({*original, *(p for p in _listing(tree) if "." not in p)})
    # The backup holds the original of every file that changed.
    backup = _bytes(tmp_path / "bak")
    after = _bytes(tree)
    assert {k for k in original if original[k] != after[k]} <= set(backup)
    assert all(original[name] == content for name, content in backup.items())
    assert repair_partitions_surgical(tree, dedup_id_cols=["object_id"])["resumed"] is False


def test_a_backup_of_another_version_is_kept_and_never_a_reference(tmp_path: Path) -> None:
    tree = _tree_with_a_duplicate(tmp_path / "tree")
    backup = tmp_path / "bak"
    repair_partitions_surgical(tree, dedup_id_cols=["object_id"], backup_dir=backup)
    for _, _, path in hats_native.list_hats_pixels(tree):
        pl.read_parquet(path).with_columns(new=pl.lit(1.5)).write_parquet(path)
    before, saved = _bytes(tree), _bytes(backup)
    # Nothing to repair: the new column stays.
    res = repair_partitions_surgical(tree, recompute_hp29=True, backup_dir=backup)
    assert res["partitions_modified"] == 0 and _bytes(tree) == before
    # The same partition needs a repair again: its earlier backup is not overwritten.
    path = next(
        p for _, _, p in hats_native.list_hats_pixels(tree) if pq.read_table(p).num_rows == 1
    )
    frame = pl.read_parquet(path)
    pl.concat([frame, frame]).write_parquet(path)
    before = _bytes(tree)
    with pytest.raises(CrossMatchError, match="another version .* choose a new backup_dir"):
        repair_partitions_surgical(tree, dedup_id_cols=["object_id"], backup_dir=backup)
    assert _bytes(tree) == before and _bytes(backup) == saved


def test_surgical_repair_uses_the_cdshealpix_index(tmp_path: Path) -> None:
    """Cell vertices and edges, where HEALPix codes differ, are left alone or fixed exactly."""
    ra = np.array([0.0, 90.0, 45.0, 180.0, 270.0, 0.0, 0.0, 45.0, 135.0])
    dec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 90.0, -90.0, 41.8103148957786, -41.8103148957786])
    pl.DataFrame({"ra": ra, "dec": dec}).write_parquet(tmp_path / "v.parquet")
    tree = tmp_path / "v.hats"
    convert(tmp_path / "v.parquet", tree)
    assert repair_partitions_surgical(tree, recompute_hp29=True)["hp29_rows_fixed"] == 0
    for _, _, f in hats_native.list_hats_pixels(tree):
        pl.read_parquet(f).with_columns(pl.col("_healpix_29") + 1).write_parquet(f)
    assert repair_partitions_surgical(tree, recompute_hp29=True)["hp29_rows_fixed"] == ra.size
    fixed = _rows(tree)
    want = _hp29(fixed["ra"].to_numpy(), fixed["dec"].to_numpy())
    assert np.array_equal(fixed["_healpix_29"].to_numpy(), want)


def test_metadata_upgrade_keeps_a_later_hats_version(tmp_path: Path) -> None:
    tree = _small_tree(tmp_path / "tree")
    props = tree / "hats.properties"
    props.write_text(re.sub("hats_version=.*", "hats_version=v1.1", props.read_text()))
    assert upgrade_hats_metadata_additive(tree)["updates"] == {}
    assert "hats_version=v1.1" in props.read_text()


def test_metadata_upgrade_reports_a_declared_value_that_differs(tmp_path: Path) -> None:
    tree = _small_tree(tmp_path / "tree")
    with (tree / "hats.properties").open("a") as props:
        props.write("hats_coordinate_epoch=J2015.5\n")
    before = (tree / "hats.properties").read_text()
    assert upgrade_hats_metadata_additive(tree, epoch=2015.5)["kept"] == {}
    kept = upgrade_hats_metadata_additive(tree, epoch=2016.0)["kept"]
    assert kept == {"hats_coordinate_epoch": "J2015.5"}
    assert (tree / "hats.properties").read_text() == before


@pytest.mark.parametrize("compliant", [True, False])
def test_surgical_repair_keeps_the_names_of_list_elements(tmp_path: Path, compliant: bool) -> None:
    tree = _tree_with_a_duplicate(tmp_path / "tree")
    for _, _, path in hats_native.list_hats_pixels(tree):
        frame = pl.read_parquet(path).with_columns(FLUX=pl.Series([[1.0, 2.0], [3.0]]))
        pq.write_table(frame.to_arrow(), path, use_compliant_nested_type=compliant)
    schema = pq.ParquetFile(hats_native.list_hats_pixels(tree)[0][2]).schema
    res = repair_partitions_surgical(tree, dedup_id_cols=["object_id"])
    assert res["partitions_modified"] == 1
    for _, _, path in hats_native.list_hats_pixels(tree):
        assert pq.ParquetFile(path).schema.equals(schema)


def test_a_repair_keeps_the_permissions_of_the_metadata(tmp_path: Path) -> None:
    """A tree that others read stays readable to them whatever the umask of the repair."""
    tree = _tree_with_a_duplicate(tmp_path / "tree")
    _chmod_tree(tree, 0o755, 0o644)
    umask = os.umask(0o077)
    try:
        res = repair_partitions_surgical(tree, dedup_id_cols=["object_id"])
    finally:
        os.umask(umask)
    assert res["partitions_modified"] == 1
    modes = {p.name: stat.S_IMODE(p.stat().st_mode) for p in tree.rglob("*") if p.is_file()}
    assert set(modes.values()) == {0o644}, modes


def test_metadata_upgrade_reads_the_older_name_of_the_epoch(tmp_path: Path) -> None:
    tree = _small_tree(tmp_path / "tree")
    with (tree / "hats.properties").open("a") as props:
        props.write("hats_epoch=J2015.5\n")
    before = (tree / "hats.properties").read_text()
    assert upgrade_hats_metadata_additive(tree, epoch=2016.0)["kept"] == {"hats_epoch": "J2015.5"}
    assert (tree / "hats.properties").read_text() == before
    updates = upgrade_hats_metadata_additive(tree, epoch=2015.5)["updates"]
    assert updates == {"hats_coordinate_epoch": "J2015.5"}


def test_surgical_repair_records_the_epoch_of_a_sound_tree(tmp_path: Path) -> None:
    tree = _write_tree(tmp_path / "tree", _four_partition_frame(), epoch="J2015.5")
    before = _bytes(tree)
    res = repair_partitions_surgical(tree, recompute_hp29=True, epoch=2016.0)
    assert res["partitions_modified"] == 0
    assert "hats_coordinate_epoch=J2016.0" in (tree / "hats.properties").read_text()
    data = {name for name in before if "Npix=" in name}
    assert data and all(_bytes(tree)[name] == before[name] for name in data)
    # Asked again, there is nothing left to write.
    before = _bytes(tree)
    assert repair_partitions_surgical(tree, epoch=2016.0)["new_nrows"] is None
    assert _bytes(tree) == before


def test_string_repair_changes_only_the_columns_it_casts(tmp_path: Path) -> None:
    n = 4
    schema = pa.schema(
        [
            pa.field("ra", pa.float64(), metadata={"fits_tunit": "deg"}),
            pa.field("dec", pa.float64(), nullable=False),
            pa.field("MAG_AUTO", pa.string(), metadata={"unit": "mag"}),
            pa.field("code", pa.binary(3)),
            pa.field("raw", pa.binary()),
            pa.field("name", pa.string()),
            pa.field("tags", pa.map_(pa.string(), pa.int32())),
            pa.field("band", pa.dictionary(pa.int32(), pa.string())),
        ]
    )
    table = pa.table(
        {
            "ra": np.arange(n) + 10.0,
            "dec": np.arange(n) * 1.0,
            "MAG_AUTO": ["18.5", "99", None, "19"],
            "code": pa.array([b"abc"] * n, pa.binary(3)),
            "raw": pa.array([b"\xff"] * n),
            "name": ["x"] * n,
            "tags": pa.array([[("k", 1)]] * n, pa.map_(pa.string(), pa.int32())),
            "band": pa.array(["g", "r"] * 2).dictionary_encode(),
        },
        schema=schema,
    )
    pq.write_table(table, tmp_path / "in.parquet")
    convert(tmp_path / "in.parquet", tmp_path / "raw.hats")
    repair_string_photometry_tree(tmp_path / "raw.hats", tmp_path / "staged")
    for (_, _, old), (_, _, new) in zip(
        hats_native.list_hats_pixels(tmp_path / "raw.hats"),
        hats_native.list_hats_pixels(tmp_path / "staged"),
        strict=True,
    ):
        before, after = pq.read_table(old), pq.read_table(new)
        i = before.schema.get_field_index("MAG_AUTO")
        assert after.field(i).type == pa.float32()
        assert after.field(i).metadata == {b"unit": b"mag"}
        assert after.remove_column(i).equals(before.remove_column(i), check_metadata=True)
