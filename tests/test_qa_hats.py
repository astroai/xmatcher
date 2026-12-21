"""Comprehensive unit and integration tests for the 6-layer ``xmatcher qa-hats`` suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cdshealpix
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.coordinates import Latitude, Longitude

from xmatcher import cli, hats_native, mirror
from xmatcher.hats_qa import _propagate_unit_vec, qa_hats


def _hp29(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    lon = Longitude(ra, unit="deg")
    lat = Latitude(dec, unit="deg")
    return cdshealpix.nested.lonlat_to_healpix(
        lon, lat, np.full(ra.size, 29, dtype=np.uint64)
    ).astype(np.int64)


def _write_hats_v1(
    root: Path,
    df: pl.DataFrame,
    *,
    ra_col: str = "ra",
    dec_col: str = "dec",
    epoch: str = "J2010.0",
    obs_collection: str = "synthetic_survey",
    survey_id: str = "source_id",
    threshold: int = 100,
    add_hp29: bool = True,
) -> Path:
    if add_hp29 and "_healpix_29" not in df.columns:
        ra = df[ra_col].cast(pl.Float64).to_numpy()
        dec = df[dec_col].cast(pl.Float64).to_numpy()
        df = df.with_columns(pl.Series("_healpix_29", _hp29(ra, dec)))
    mirror._write_hats_native(df, root, ra_column=ra_col, dec_column=dec_col, threshold=threshold)
    props_text = (root / "hats.properties").read_text(encoding="utf-8")
    lines = [
        ln
        for ln in props_text.splitlines()
        if not ln.startswith(("obs_collection=", "hats_epoch=", "hats_coordinate_epoch="))
    ]
    lines.extend(
        [
            f"obs_collection={obs_collection}",
            f"hats_coordinate_epoch={epoch}",
            "hats_version=v1.0",
            f"hats_cols_survey_id={survey_id}",
            "hats_col_healpix=_healpix_29",
            "hats_col_healpix_order=29",
        ]
    )
    (root / "hats.properties").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _make_gaia_and_target(tmp_path: Path, *, flip_pm_sign: bool = False) -> tuple[Path, Path]:
    """Create a synthetic Gaia DR4 (J2017.5) ref and a J2005.0 target catalogue."""
    rng = np.random.default_rng(12345)
    n = 120
    # Spread across several HEALPix pixels in one sky region.
    ra_g = rng.uniform(150.0, 155.0, size=n)
    dec_g = rng.uniform(10.0, 15.0, size=n)
    pmra = rng.choice([-1.0, 1.0], size=n) * rng.uniform(80.0, 250.0, size=n)
    pmdec = rng.choice([-1.0, 1.0], size=n) * rng.uniform(80.0, 250.0, size=n)
    g_mag = rng.uniform(15.2, 17.8, size=n)

    gaia_df = pl.DataFrame(
        {
            "source_id": np.arange(10_000, 10_000 + n, dtype=np.int64),
            "ra": ra_g,
            "dec": dec_g,
            "ref_epoch": np.full(n, 2017.5, dtype=np.float64),
            "pmra": pmra,
            "pmdec": pmdec,
            "phot_g_mean_mag": g_mag,
            "bp_rp": rng.uniform(0.5, 1.8, size=n),
        }
    )
    gaia_dir = _write_hats_v1(
        tmp_path / "gaia_ref",
        gaia_df,
        epoch="J2017.5",
        obs_collection="gaia_dr4",
        threshold=40,
    )

    # Target observed at J2005.0 (dt = -12.5 yr from J2017.5); shift by +/- dt.
    dt = -12.5
    sign = -1.0 if flip_pm_sign else 1.0
    vecs_t = _propagate_unit_vec(ra_g, dec_g, pmra, pmdec, sign * dt)
    ra_t = (np.rad2deg(np.arctan2(vecs_t[:, 1], vecs_t[:, 0])) + 360.0) % 360.0
    dec_t = np.rad2deg(np.arcsin(np.clip(vecs_t[:, 2], -1.0, 1.0)))
    # Add tiny 20 mas astrometric noise.
    ra_t = (ra_t + rng.normal(0.0, 0.02 / 3600.0, size=n)) % 360.0
    dec_t = np.clip(dec_t + rng.normal(0.0, 0.02 / 3600.0, size=n), -90.0, 90.0)

    # J2005.0 in MJD = 51544.5 + 5.0 * 365.25 = 53370.75
    mjd_t = np.full(n, 53370.75, dtype=np.float64) + rng.uniform(-30.0, 30.0, size=n)
    r_mag = g_mag + 0.35 + rng.normal(0.0, 0.08, size=n)
    r_err = rng.uniform(0.01, 0.05, size=n)

    target_df = pl.DataFrame(
        {
            "objID": np.arange(1, n + 1, dtype=np.int64),
            "ra": ra_t,
            "dec": dec_t,
            "epochMean": mjd_t,
            "ra_error": rng.uniform(5.0, 30.0, size=n),
            "dec_error": rng.uniform(5.0, 30.0, size=n),
            "ra_dec_corr": rng.uniform(-0.3, 0.3, size=n),
            "rmag": r_mag,
            "e_rmag": r_err,
            "class_star": rng.uniform(0.8, 1.0, size=n),
        }
    )
    target_dir = _write_hats_v1(
        tmp_path / ("target_flipped" if flip_pm_sign else "target_good"),
        target_df,
        epoch="J2005.0",
        obs_collection="target_survey",
        survey_id="objID",
        threshold=40,
    )
    return gaia_dir, target_dir


def _chmod_tree(root: Path, dir_mode: int, file_mode: int) -> None:
    os.chmod(root, dir_mode)
    for p in root.rglob("*"):
        os.chmod(p, dir_mode if p.is_dir() else file_mode)


def test_qa_hats_full_pass_with_gaia_ref_and_cli(tmp_path: Path) -> None:
    """Clean HATS v1.0 tree passes all 6 layers including Gaia PM-sign, colour locus, and ACL."""
    gaia_dir, target_dir = _make_gaia_and_target(tmp_path, flip_pm_sign=False)
    _chmod_tree(target_dir, 0o755, 0o644)
    out_dir = tmp_path / "qa_out"

    rc = cli.main(
        [
            "qa-hats",
            str(target_dir),
            "--output-dir",
            str(out_dir),
            "--id-cols",
            "objID",
            "--phot-cols",
            "rmag",
            "--err-cols",
            "ra_error,dec_error",
            "--epoch-col",
            "epochMean",
            "--epoch-format",
            "mjd",
            "--gaia-ref",
            str(gaia_dir),
            "--expect-acl",
            "public",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "qa_report.json").read_text(encoding="utf-8"))
    md = (out_dir / "QA_REPORT.md").read_text(encoding="utf-8")
    assert "Layer Summary" in md
    assert report["overall_verdict"] == "PASS", report["layers"]
    for key, verdict in report["layer_verdicts"].items():
        assert verdict == "PASS", f"{key} failed: {report['layers'][key]}"

    # Layer 1 checks
    l1 = report["layers"]["layer1_structure"]
    assert l1["properties_file"] == "hats.properties"
    assert l1["nrows_match"] is True
    assert l1["uniform_schema"] is True
    assert l1["string_phot_columns"] == []
    assert l1["interop"]["polars_scan_parquet"]["status"] == "ok"
    assert l1["interop"]["xmatcher"]["status"] == "ok"

    # Layer 2 checks
    l2 = report["layers"]["layer2_coordinates"]
    assert l2["hp29_mismatches"] == 0
    assert l2["out_of_partition"] == 0
    assert 0.0 < l2["moc_sky_fraction"] <= 1.0

    # Layer 4 PM-sign physics check
    pm = report["layers"]["layer4_astrometry"]["gaia_pm_sign_check"]
    assert pm["status"] == "pass"
    assert pm["diagnosis"] == "propagation_shrinks_separation"
    assert pm["median_sep_propagated_arcsec"] < 0.15
    assert pm["median_sep_unpropagated_arcsec"] > 1.0

    # Layer 5 colour locus check (true r - G = +0.35, sigma = 0.08)
    cl = report["layers"]["layer5_photometry"]["gaia_colour_locus"]
    assert cl["status"] == "pass"
    assert abs(cl["bands"]["rmag"]["median_band_minus_G"] - 0.35) < 0.1
    assert cl["bands"]["rmag"]["mad_sigma"] < 0.3


def test_qa_hats_detects_string_photometry_jplus_style(tmp_path: Path) -> None:
    """Layer 1 & 5 must FAIL when photometric columns are stored as strings (J-PLUS/J-PAS bug)."""
    df = pl.DataFrame(
        {
            "TILE_ID": [1, 1, 2, 2],
            "NUMBER": [10, 11, 10, 11],
            "ra": [20.0, 20.1, 20.2, 20.3],
            "dec": [10.0, 10.1, 10.2, 10.3],
            "MAG_AUTO": ["18.1,17.9", "19.2,18.8", "20.1,19.7", "17.5,17.3"],
            "CLASS_STAR": ["0.98", "0.12", "0.95", "0.50"],
        }
    )
    tree = _write_hats_v1(tmp_path / "jplus_bad", df, survey_id="TILE_ID NUMBER", threshold=100)
    report = qa_hats(tree, tmp_path / "qa_jplus", id_cols=["TILE_ID", "NUMBER"])
    assert report["overall_verdict"] == "FAIL"
    l1 = report["layers"]["layer1_structure"]
    assert l1["verdict"] == "FAIL"
    flagged = {c["column"] for c in l1["string_phot_columns"]}
    assert "MAG_AUTO" in flagged
    assert "CLASS_STAR" in flagged


def test_qa_hats_detects_mixed_parquet_schema_and_overlaps(tmp_path: Path) -> None:
    """Layer 1 must FAIL on non-uniform partition schemas and overlapping HEALPix cells."""
    df = pl.DataFrame(
        {
            "source_id": list(range(60)),
            "ra": [10.0 + (i % 15) * 20.0 for i in range(60)],
            "dec": [-45.0 + (i // 15) * 30.0 for i in range(60)],
            "gmag": [18.0 + 0.01 * i for i in range(60)],
        }
    )
    tree = _write_hats_v1(tmp_path / "mixed_schema", df, threshold=15)
    parts = hats_native.list_hats_pixels(tree)
    assert len(parts) >= 2

    # Cast gmag to Float32 in one partition to create a cross-partition schema mismatch.
    bad_file = parts[1][2]
    bad_df = pl.read_parquet(bad_file).with_columns(pl.col("gmag").cast(pl.Float32))
    bad_df.write_parquet(bad_file)

    # Also inject a duplicate/ancestor overlap in partition_info.csv.
    order0, pix0, _ = parts[0]
    info = pl.read_csv(tree / "partition_info.csv")
    if order0 > 0:
        extra = pl.DataFrame({"Norder": [order0 - 1], "Npix": [pix0 >> 2]})
    else:
        extra = pl.DataFrame({"Norder": [order0], "Npix": [pix0]})
    # Match columns of partition_info.csv
    for col in info.columns:
        if col not in extra.columns:
            extra = extra.with_columns(pl.lit(info[col][0]).alias(col))
    pl.concat([info, extra.select(info.columns)], how="vertical_relaxed").write_csv(
        tree / "partition_info.csv"
    )

    report = qa_hats(tree, tmp_path / "qa_mixed")
    l1 = report["layers"]["layer1_structure"]
    assert l1["verdict"] == "FAIL"
    assert l1["uniform_schema"] is False
    assert len(l1["schema_mismatches"]) >= 1
    assert l1["n_overlaps"] >= 1


def test_qa_hats_detects_out_of_partition_coords_ra_wrap_and_hp29_mismatch(
    tmp_path: Path,
) -> None:
    """Layer 2 must FAIL on out-of-partition coords, RA-wrap violations, and bad _healpix_29."""
    df = pl.DataFrame(
        {
            "source_id": [1, 2, 3, 4],
            "ra": [10.0, 10.1, 10.2, 10.3],
            "dec": [5.0, 5.1, 5.2, 5.3],
        }
    )
    tree = _write_hats_v1(tmp_path / "bad_coords", df, threshold=100)
    [(order, pix, pfile)] = hats_native.list_hats_pixels(tree)

    # Corrupt partition: row 0 moved to opposite sky (out of partition),
    # row 1 gets RA=360.0 (wrap edge violation), row 2 gets flipped _healpix_29 bit.
    tbl = pq.read_table(pfile).to_pydict()
    tbl["ra"][0] = 200.0
    tbl["dec"][0] = -40.0
    tbl["ra"][1] = 360.0
    tbl["_healpix_29"][2] = int(tbl["_healpix_29"][2]) ^ 1
    pq.write_table(pa.table(tbl), pfile)

    report = qa_hats(tree, tmp_path / "qa_bad_coords")
    l2 = report["layers"]["layer2_coordinates"]
    assert l2["verdict"] == "FAIL"
    assert l2["out_of_partition"] >= 1
    assert l2["ra_eq_360"] == 1
    assert l2["hp29_mismatches"] >= 1


def test_qa_hats_detects_flipped_pm_sign(tmp_path: Path) -> None:
    """Layer 4 must FAIL with ``flipped_pm_sign_detected`` when PM sign is inverted."""
    gaia_dir, target_flipped = _make_gaia_and_target(tmp_path, flip_pm_sign=True)
    report = qa_hats(
        target_flipped,
        tmp_path / "qa_flipped",
        id_cols=["objID"],
        epoch_col="epochMean",
        epoch_format="mjd",
        gaia_ref=gaia_dir,
    )
    l4 = report["layers"]["layer4_astrometry"]
    assert l4["verdict"] == "FAIL"
    pm = l4["gaia_pm_sign_check"]
    assert pm["status"] == "fail"
    assert pm["diagnosis"] == "flipped_pm_sign_detected"
    assert pm["median_sep_reversed_sign_arcsec"] < 0.15
    assert pm["median_sep_propagated_arcsec"] > pm["median_sep_unpropagated_arcsec"]


def test_qa_hats_detects_duplicate_ids_and_non_pd_cov_and_ps1_ndet(tmp_path: Path) -> None:
    """Verify Layer 3 duplicate IDs, Layer 4 non-PD 5D cov, and Layer 5 PS1 nDetections matrix."""
    n = 40
    df = pl.DataFrame(
        {
            "objID": [100] * 2 + list(range(101, 101 + n - 2)),  # duplicate ID 100
            "ra": np.linspace(45.0, 45.2, n),
            "dec": np.linspace(20.0, 20.2, n),
            "ra_error": np.full(n, 10.0),
            "dec_error": np.full(n, 10.0),
            "parallax_error": np.full(n, 1.0),
            "pmra_error": np.full(n, 1.0),
            "pmdec_error": np.full(n, 1.0),
            "ra_dec_corr": np.concatenate([np.array([0.95, 0.95]), np.zeros(n - 2)]),
            "ra_parallax_corr": np.concatenate([np.array([0.95, 0.95]), np.zeros(n - 2)]),
            "ra_pmra_corr": np.zeros(n),
            "ra_pmdec_corr": np.zeros(n),
            "dec_parallax_corr": np.concatenate([np.array([-0.95, -0.95]), np.zeros(n - 2)]),
            "dec_pmra_corr": np.zeros(n),
            "dec_pmdec_corr": np.zeros(n),
            "parallax_pmra_corr": np.zeros(n),
            "parallax_pmdec_corr": np.zeros(n),
            "pmra_pmdec_corr": np.zeros(n),
            "nDetections": [1] * 10 + [2] * 10 + [5] * 20,
            "nStackDetections": [0] * 10 + [1] * 10 + [3] * 20,
            "gMeanPSFMag": [float("nan")] * 10 + [-999.0] * 5 + [19.5] * 25,
            "gMeanPSFMagErr": [-0.01] * 2 + [0.02] * (n - 2),
        }
    )
    tree = _write_hats_v1(tmp_path / "ps1_like", df, survey_id="objID", threshold=100)
    report = qa_hats(
        tree,
        tmp_path / "qa_ps1",
        id_cols=["objID"],
        phot_cols=["gMeanPSFMag"],
        err_cols=["gMeanPSFMagErr"],
        ps1_ndet_audit=True,
    )
    assert report["layers"]["layer3_keys"]["verdict"] == "FAIL"
    assert report["layers"]["layer3_keys"]["within_partition_duplicates"] == 1

    # Non-PD 5D covariance (rows 0, 1 have +0.95, +0.95, -0.95 -> impossible triangle -> min eig < 0).
    l4 = report["layers"]["layer4_astrometry"]
    assert l4["covariance_pd"]["cov5d_non_pd"] == 2
    assert l4["verdict"] == "FAIL"  # 2/40 = 5% > 1%

    # PS1 nDetections matrix: eq_1 has 0% finite phot, eq_2 has 50% (5 of 10 are -999 sentinel), ge_3 has 100%.
    l5 = report["layers"]["layer5_photometry"]
    ndet = l5["ps1_ndet_audit"]["nDetections"]
    assert ndet["eq_1"]["rows"] == 10
    assert ndet["eq_1"]["with_finite_phot"] == 0
    assert ndet["eq_2"]["rows"] == 10
    assert ndet["eq_2"]["with_finite_phot"] == 5
    assert ndet["ge_3"]["rows"] == 20
    assert ndet["ge_3"]["with_finite_phot"] == 20
    assert l5["photometry"]["gMeanPSFMag"]["sentinels"]["-999"] == 5
    assert l5["errors_and_ivars"]["gMeanPSFMagErr"]["le_zero_count"] == 2


def test_qa_hats_zero_ivar_is_no_measurement_but_negative_ivar_warns(tmp_path: Path) -> None:
    """An inverse variance of 0 (no measurement) is counted, not warned; < 0 is; an error must be > 0."""
    n = 40
    df = pl.DataFrame(
        {
            "objID": list(range(n)),
            "ra": np.linspace(45.0, 45.2, n),
            "dec": np.linspace(20.0, 20.2, n),
            "FLUX_G": [0.0] * 10 + [12.5] * (n - 10),
            "FLUX_IVAR_G": [0.0] * 10 + [3.0] * (n - 10),
            "FLUX_IVAR_R": [0.0] * 10 + [-1.0] * 2 + [3.0] * (n - 12),
            "FLUX_G_ERR": [0.0] * 3 + [0.1] * (n - 3),
        }
    )
    tree = _write_hats_v1(tmp_path / "ivar", df, survey_id="objID", threshold=100)
    errs = ["FLUX_IVAR_G", "FLUX_IVAR_R", "FLUX_G_ERR"]
    rep = qa_hats(
        tree, tmp_path / "qa_ivar", id_cols=["objID"], phot_cols=["FLUX_G"], err_cols=errs
    )
    l5 = rep["layers"]["layer5_photometry"]
    ev = l5["errors_and_ivars"]
    assert (ev["FLUX_IVAR_G"]["zero_count"], ev["FLUX_IVAR_G"]["le_zero_count"]) == (10, 10)
    assert (ev["FLUX_IVAR_R"]["zero_count"], ev["FLUX_IVAR_R"]["le_zero_count"]) == (10, 12)
    assert not any("FLUX_IVAR_G" in w for w in l5["warnings"])
    assert any("'FLUX_IVAR_R' has 2 values < 0" in w for w in l5["warnings"])
    assert any("'FLUX_G_ERR' has 3 values <= 0" in w for w in l5["warnings"])
    assert l5["verdict"] == "WARN"


def test_qa_hats_acl_enforcement_and_sample_parts(tmp_path: Path) -> None:
    """Layer 6 enforces public (o+rX) and private (o-rwx) POSIX modes; sample_parts caps L2-L6."""
    df = pl.DataFrame(
        {
            "source_id": list(range(80)),
            "ra": [10.0 + (i % 20) * 16.0 for i in range(80)],
            "dec": [-60.0 + (i // 20) * 35.0 for i in range(80)],
            "gmag": [18.0] * 80,
        }
    )
    tree = _write_hats_v1(tmp_path / "acl_tree", df, threshold=15)
    total_parts = len(hats_native.list_hats_pixels(tree))
    assert total_parts >= 3

    # World-readable tree fails --expect-acl private, passes --expect-acl public.
    _chmod_tree(tree, 0o755, 0o644)
    rep_priv_fail = qa_hats(tree, tmp_path / "qa_priv_fail", expect_acl="private", sample_parts=2)
    assert rep_priv_fail["layers"]["layer6_usability_acl"]["verdict"] == "FAIL"
    assert len(rep_priv_fail["layers"]["layer6_usability_acl"]["acl"]["violations"]) >= 1
    assert rep_priv_fail["layers"]["layer1_structure"]["disk_partitions"] == total_parts
    assert rep_priv_fail["layers"]["layer2_coordinates"]["partitions_scanned"] == 2

    # CLI returns exit code 1 on FAIL.
    rc_fail = cli.main(
        [
            "qa-hats",
            str(tree),
            "--output-dir",
            str(tmp_path / "qa_cli_fail"),
            "--expect-acl",
            "private",
        ]
    )
    assert rc_fail == 1

    # Restrict to 0o700 / 0o600: passes private, fails public.
    _chmod_tree(tree, 0o700, 0o600)
    rep_priv_ok = qa_hats(tree, tmp_path / "qa_priv_ok", expect_acl="private")
    assert rep_priv_ok["layers"]["layer6_usability_acl"]["verdict"] == "PASS"

    rep_pub_fail = qa_hats(tree, tmp_path / "qa_pub_fail", expect_acl="public")
    assert rep_pub_fail["layers"]["layer6_usability_acl"]["verdict"] == "FAIL"


def test_qa_hats_ra_zero_wrap_pm_sign_and_cross_partition_dup_ids(tmp_path: Path) -> None:
    """High-PM stars crossing RA=0/360 pass Layer 4; cross-partition duplicate IDs fail Layer 3."""
    rng = np.random.default_rng(77)
    n = 40
    # Stars straddling RA = 0 / 360 with large westward PM so they cross the RA=0 meridian.
    ra_g = np.where(
        np.arange(n) % 2 == 0, rng.uniform(0.0001, 0.002, n), rng.uniform(359.998, 359.9999, n)
    )
    dec_g = rng.uniform(-5.0, 5.0, size=n)
    pmra = np.full(n, -300.0)  # moves West across RA=0 into 359.99...
    pmdec = rng.uniform(-100.0, 100.0, size=n)

    gaia_df = pl.DataFrame(
        {
            "source_id": np.arange(1, n + 1, dtype=np.int64),
            "ra": ra_g,
            "dec": dec_g,
            "ref_epoch": np.full(n, 2017.5),
            "pmra": pmra,
            "pmdec": pmdec,
            "phot_g_mean_mag": rng.uniform(15.5, 17.5, size=n),
        }
    )
    gaia_dir = _write_hats_v1(tmp_path / "gaia_wrap", gaia_df, epoch="J2017.5", threshold=20)

    dt = -10.0  # J2007.5
    vecs_t = _propagate_unit_vec(ra_g, dec_g, pmra, pmdec, dt)
    ra_t = (np.rad2deg(np.arctan2(vecs_t[:, 1], vecs_t[:, 0])) + 360.0) % 360.0
    dec_t = np.rad2deg(np.arcsin(np.clip(vecs_t[:, 2], -1.0, 1.0)))

    # Duplicate ID across two well-separated sky partitions (order 0 pixels).
    ids = list(range(1, n + 1))
    ids[-1] = ids[0]
    ra_t_with_dup = ra_t.copy()
    dec_t_with_dup = dec_t.copy()
    ra_t_with_dup[-1] = 180.0
    dec_t_with_dup[-1] = -45.0

    target_df = pl.DataFrame(
        {
            "objID": np.array(ids, dtype=np.int64),
            "ra": ra_t_with_dup,
            "dec": dec_t_with_dup,
            "epoch_jy": np.full(n, 2007.5),
            "rmag": rng.uniform(16.0, 18.0, size=n),
        }
    )
    target_dir = _write_hats_v1(
        tmp_path / "target_wrap", target_df, epoch="J2007.5", survey_id="objID", threshold=20
    )

    report = qa_hats(
        target_dir,
        tmp_path / "qa_wrap",
        id_cols=["objID"],
        epoch_col="epoch_jy",
        epoch_format="jyear",
        gaia_ref=gaia_dir,
    )
    assert report["layers"]["layer2_coordinates"]["verdict"] == "PASS"
    assert report["layers"]["layer3_keys"]["verdict"] == "FAIL"
    assert report["layers"]["layer3_keys"]["cross_partition_duplicates"] >= 1
    pm = report["layers"]["layer4_astrometry"]["gaia_pm_sign_check"]
    assert pm["status"] == "pass"
    assert pm["median_sep_propagated_arcsec"] < 0.05
    assert report["layers"]["layer6_usability_acl"]["cone_search"]["status"] == "ok"


def _refresh_file_sizes(tree: Path) -> None:
    """Record the sizes of rewritten partition files, as a writer would."""
    info = pl.read_csv(tree / "partition_info.csv")
    sizes = [(tree / "dataset" / f"{loc}.parquet").stat().st_size for loc in info["file_loc"]]
    info.with_columns(pl.Series("file_size", sizes)).write_csv(tree / "partition_info.csv")


def test_qa_hats_unknown_epoch_warns_and_cli_epoch_override_passes(tmp_path: Path) -> None:
    """Missing epoch emits L4 WARN (unknown_epoch, not FAIL); ``--epoch`` enables PM-sign PASS."""
    gaia_dir, target_dir = _make_gaia_and_target(tmp_path, flip_pm_sign=False)
    # Strip hats_coordinate_epoch from target hats.properties and drop epochMean from parquet files.
    props_p = target_dir / "hats.properties"
    props_p.write_text(
        "\n".join(
            ln
            for ln in props_p.read_text().splitlines()
            if not ln.startswith(("hats_coordinate_epoch=", "hats_epoch="))
        )
        + "\n",
        encoding="utf-8",
    )
    for _, _, pfile in hats_native.list_hats_pixels(target_dir):
        pl.read_parquet(pfile).drop("epochMean").write_parquet(pfile)
    _refresh_file_sizes(target_dir)

    # Without --epoch: L4 must WARN with diagnosis == unknown_epoch (never FAIL by assuming J2000).
    rep_warn = qa_hats(
        target_dir,
        tmp_path / "qa_no_ep",
        id_cols=["objID"],
        phot_cols=["rmag"],
        gaia_ref=gaia_dir,
    )
    l4 = rep_warn["layers"]["layer4_astrometry"]
    assert l4["verdict"] == "WARN"
    assert l4["gaia_pm_sign_check"]["status"] == "warn"
    assert l4["gaia_pm_sign_check"]["diagnosis"] == "unknown_epoch"
    assert l4["gaia_pm_sign_check"]["n_high_pm_matches"] > 0

    # With CLI --epoch 2005.0: L4 passes PM-sign shrinkage test!
    out_cli = tmp_path / "qa_with_ep"
    rc = cli.main(
        [
            "qa-hats",
            str(target_dir),
            "--output-dir",
            str(out_cli),
            "--id-cols",
            "objID",
            "--phot-cols",
            "rmag",
            "--epoch",
            "2005.0",
            "--gaia-ref",
            str(gaia_dir),
        ]
    )
    assert rc == 0
    rep_ok = json.loads((out_cli / "qa_report.json").read_text())
    assert rep_ok["layers"]["layer4_astrometry"]["verdict"] == "PASS"
    assert (
        rep_ok["layers"]["layer4_astrometry"]["gaia_pm_sign_check"]["diagnosis"]
        == "propagation_shrinks_separation"
    )


def test_qa_hats_auto_phot_excludes_non_mag_and_ps1_ndet_ignores_npt(tmp_path: Path) -> None:
    """Auto phot_cols excludes *Npt/*Std/n_obs/z_phot/flux_over_error; PS1 audit checks real mags."""
    n = 30
    df = pl.DataFrame(
        {
            "objID": np.arange(1, n + 1, dtype=np.int64),
            "ra": np.linspace(30.0, 30.2, n),
            "dec": np.linspace(10.0, 10.2, n),
            "nDetections": [1] * 10 + [2] * 10 + [4] * 10,
            "nStackDetections": [0] * 10 + [1] * 10 + [3] * 10,
            "gMeanPSFMag": [-999.0] * 10 + [19.5] * 20,
            "gMeanPSFMagNpt": [0] * 10 + [2] * 20,
            "gMeanPSFMagStd": [-999.0] * 10 + [0.05] * 20,
            "gMeanPSFMagMin": [-999.0] * 10 + [19.4] * 20,
            "gMeanPSFMagMax": [-999.0] * 10 + [19.6] * 20,
            "phot_g_n_obs": [99] * n,
            "grvs_mag_nb_transits": [99] * n,
            "phot_bp_mean_flux_over_error": [-1.0] * n,
            "magnitude_difference": [0.1] * n,
            "z_phot": [0.5] * n,
            "XMIN_IMAGE": [9999.0] * n,
            "UMJD": [float("nan")] * n,
            "rms_epoch": [99.0] * n,
            "Total_flux": [1.5] * n,
        }
    )
    tree = _write_hats_v1(tmp_path / "ps1_auto", df, survey_id="objID", threshold=100)
    # Run WITHOUT --phot-cols so auto-detection & --ps1-ndet-audit are exercised.
    rep = qa_hats(tree, tmp_path / "qa_ps1_auto", id_cols=["objID"], ps1_ndet_audit=True)
    l5 = rep["layers"]["layer5_photometry"]
    phot_keys = set(l5["photometry"].keys())
    assert "gMeanPSFMag" in phot_keys
    for excluded in (
        "gMeanPSFMagNpt",
        "gMeanPSFMagStd",
        "gMeanPSFMagMin",
        "gMeanPSFMagMax",
        "phot_g_n_obs",
        "grvs_mag_nb_transits",
        "magnitude_difference",
        "z_phot",
        "XMIN_IMAGE",
        "UMJD",
        "rms_epoch",
    ):
        assert excluded not in phot_keys
    assert "phot_bp_mean_flux_over_error" not in l5["errors_and_ivars"]

    ndet = l5["ps1_ndet_audit"]
    assert ndet["audited_mag_columns"] == ["gMeanPSFMag"]
    assert ndet["nDetections"]["eq_1"]["rows"] == 10
    assert ndet["nDetections"]["eq_1"]["with_finite_phot"] == 0
    assert ndet["nDetections"]["eq_2"]["with_finite_phot"] == 10
    assert ndet["nDetections"]["ge_3"]["with_finite_phot"] == 10


_SMALL = pl.DataFrame(
    {
        "source_id": [1, 2, 3, 4],
        "ra": [20.0, 20.1, 20.2, 20.3],
        "dec": [5.0, 5.1, 5.2, 5.3],
        "gmag": [17.0, 17.5, 18.0, 18.5],
    }
)


def _legacy_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "legacy_props"
    mirror._write_hats_native(_SMALL, tree, ra_column="ra", dec_column="dec", threshold=100)
    # a legacy v0 tree: only the old ``properties`` name
    (tree / "hats.properties").rename(tree / "properties")
    return tree


def test_qa_hats_legacy_properties_skips_hats_012_warn(tmp_path: Path) -> None:
    """Legacy ``properties``-only trees stay L1 PASS when hats>=0.12 finds no hats.properties
    but polars+xmatcher succeed."""
    rep = qa_hats(_legacy_tree(tmp_path), tmp_path / "qa_legacy")
    l1 = rep["layers"]["layer1_structure"]
    assert l1["verdict"] == "PASS"
    assert l1["interop"]["hats_read_hats"]["status"] == "skipped_legacy_properties"
    assert l1["warnings"] == []


def test_qa_hats_reports_other_reader_errors(tmp_path: Path, monkeypatch) -> None:
    """Audit 2026-12-21 Q6: only a missing hats.properties is skipped; other errors are not,
    and a v1.0 tree is never skipped as a version problem."""
    import hats

    def _broken(_path: str):
        raise ValueError("partition_info names a pixel twice")

    monkeypatch.setattr(hats, "read_hats", _broken)
    for tree in (_legacy_tree(tmp_path / "legacy"), _write_hats_v1(tmp_path / "v1", _SMALL)):
        l1 = qa_hats(tree, tmp_path / f"qa_{tree.name}")["layers"]["layer1_structure"]
        assert l1["interop"]["hats_read_hats"]["status"] == "fail"
        assert l1["verdict"] == "FAIL"
        assert any("partition_info names a pixel twice" in i for i in l1["issues"])


def test_reference_columns_are_not_taken_for_magnitudes():
    # VizieR's r_<element> reference columns (Gaia-ESO: r_Mg1, r_Mn1, r_Mo1) and words that
    # start with a band letter and m are not magnitudes; 2MASS, Gaia and VizieR names are
    import pyarrow as pa

    from xmatcher.hats_qa import QAConfig, _select_phot_and_err_cols

    numeric = ["j_m", "j_m_ext", "Gmag", "Vmag1", "phot_g_mean_mag", "r_Mass"]
    text = ["r_Mg1", "r_Mn1", "r_Mo1", "h_merge", "Hmag"]
    schema = pa.schema([(n, pa.float32()) for n in numeric] + [(n, pa.string()) for n in text])
    phot, _, str_phot = _select_phot_and_err_cols(
        QAConfig(hats_path=Path("x"), output_dir=Path("y")), schema
    )
    assert phot == ["j_m", "j_m_ext", "Gmag", "Vmag1", "phot_g_mean_mag"]
    assert str_phot == ["Hmag"]


# --------------------------------------------------------------------------- #
# Audit 2026-12-21 Q6: verdicts that were wrong
# --------------------------------------------------------------------------- #
def _spread_frame(n: int, seed: int = 1, **extra: Any) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "source_id": np.arange(n, dtype=np.int64),
            "ra": rng.uniform(0, 360, n),
            "dec": rng.uniform(-70, 70, n),
            **extra,
        }
    )


def test_partition_info_fields_are_checked_against_the_files(tmp_path: Path) -> None:
    tree = _write_hats_v1(tmp_path / "t", _spread_frame(60), threshold=10)
    assert qa_hats(tree, tmp_path / "qa0")["layers"]["layer1_structure"]["verdict"] == "PASS"
    info = pl.read_csv(tree / "partition_info.csv")
    good = info.clone()
    row = pl.int_range(pl.len())
    loc = pl.col("file_loc")
    info = info.with_columns(
        pl.when(row == 0).then(pl.col("count") + 1).otherwise(pl.col("count")),
        pl.when(row == 1).then(pl.col("Nfiles") + 1).otherwise(pl.col("Nfiles")),
        pl.when(row == 2).then(pl.col("Dir") + 1).otherwise(pl.col("Dir")),
        pl.when(row == 3).then(pl.col("file_size") - 1).otherwise(pl.col("file_size")),
        pl.when(row == 4).then(loc.shift(1)).otherwise(loc),
    )
    info.write_csv(tree / "partition_info.csv")
    issues = qa_hats(tree, tmp_path / "qa1")["layers"]["layer1_structure"]["issues"]
    assert any("have count != the rows" in i for i in issues), issues
    assert any("have Nfiles != the files" in i for i in issues), issues
    assert any("have Dir != Npix" in i for i in issues), issues
    assert any("1 row(s) of partition_info.csv have file_size" in i for i in issues), issues
    assert any("1 row(s) of partition_info.csv have a file_loc" in i for i in issues), issues

    # A second index that disagrees with the first (a stale parquet copy) is a failure.
    good.write_csv(tree / "partition_info.csv")
    good.with_columns(pl.col("count") * 2).write_parquet(tree / "partition_info.parquet")
    l1 = qa_hats(tree, tmp_path / "qa2")["layers"]["layer1_structure"]
    assert any(
        "partition_info.csv disagrees with partition_info.parquet" in i for i in l1["issues"]
    )


def test_schema_mismatch_count_is_exact(tmp_path: Path) -> None:
    tree = _write_hats_v1(tmp_path / "t", _spread_frame(300, g=np.full(300, 18.0)), threshold=5)
    parts = hats_native.list_hats_pixels(tree)
    assert len(parts) > 23
    for _, _, path in parts[1:23]:
        pl.read_parquet(path).with_columns(pl.col("g").cast(pl.Float32)).write_parquet(path)
    l1 = qa_hats(tree, tmp_path / "qa")["layers"]["layer1_structure"]
    assert l1["n_schema_mismatches"] == 22
    assert len(l1["schema_mismatches"]) == 20
    assert any("22 file(s) differ" in i for i in l1["issues"])


def test_epoch_format_is_not_fixed_by_a_batch_without_epochs(tmp_path: Path) -> None:
    """A first partition holding only sentinels must not make later MJDs read as years."""
    df = _spread_frame(40)
    first_cell = df.with_columns(pl.lit(0.0).alias("obs_time"))
    tree = _write_hats_v1(tmp_path / "t", first_cell, threshold=10)
    parts = hats_native.list_hats_pixels(tree)
    for i, (_, _, path) in enumerate(parts):
        frame = pl.read_parquet(path)
        if i:
            frame = frame.with_columns(pl.lit(58000.0).alias("obs_time"))  # MJD 2017.8
        frame.write_parquet(path)
    l4 = qa_hats(tree, tmp_path / "qa", epoch_col="obs_time")["layers"]["layer4_astrometry"]
    assert l4["epoch"]["epoch_format"] == "mjd"
    assert l4["epoch"]["out_of_1990_2030"] == 0


def test_every_photometric_column_is_audited(tmp_path: Path) -> None:
    mags = {f"mag_{i}": np.full(20, 18.0) for i in range(30)}
    tree = _write_hats_v1(tmp_path / "t", _spread_frame(20, **mags), threshold=100)
    l5 = qa_hats(tree, tmp_path / "qa")["layers"]["layer5_photometry"]
    assert len(l5["photometry"]) == 30


def test_duplicate_check_warns_when_it_samples(tmp_path: Path, monkeypatch) -> None:
    tree = _write_hats_v1(tmp_path / "t", _spread_frame(40), threshold=10)
    monkeypatch.setattr(sys.modules[qa_hats.__module__], "_MAX_CROSS_PART_HASHES", 8)
    l3 = qa_hats(tree, tmp_path / "qa")["layers"]["layer3_keys"]
    assert l3["verdict"] == "WARN"
    assert any("sampled 1 in" in w for w in l3["warnings"])
    assert l3["cross_partition_mode"].startswith("hash_sampled")


def test_ivar_is_a_word_of_the_column_name() -> None:
    from xmatcher.hats_qa import _is_ivar

    assert _is_ivar("FLUX_IVAR_G") and _is_ivar("psfFluxIvar") and _is_ivar("ivar_r")
    assert not _is_ivar("RIVAR_FLAG") and not _is_ivar("DIVARIANT_ERR")


def test_cone_search_reads_the_neighbour_partition(tmp_path: Path) -> None:
    """Two rows 51" apart on either side of a base-cell vertex: the cone around one must
    find both, reading two partitions."""
    from xmatcher.healpix import healpix

    ra = np.array([44.995, 45.005])
    dec = np.array([-0.005, 0.005])
    assert healpix(ra[:1], dec[:1], 0)[0] != healpix(ra[1:], dec[1:], 0)[0]
    df = pl.DataFrame({"source_id": [1, 2], "ra": ra, "dec": dec})
    tree = _write_hats_v1(tmp_path / "t", df, threshold=100)
    assert len(hats_native.list_hats_pixels(tree)) == 2
    cone = qa_hats(tree, tmp_path / "qa")["layers"]["layer6_usability_acl"]["cone_search"]
    assert cone["status"] == "ok"
    assert cone["n_matches"] == 2
    assert len(cone["partitions_queried"]) == 2


def test_acl_check_covers_every_sampled_file(tmp_path: Path) -> None:
    tree = _write_hats_v1(tmp_path / "t", _spread_frame(300), threshold=5)
    n_files = sum(1 for _ in (tree / "dataset").rglob("Npix=*.parquet"))
    assert n_files > 25
    acl = qa_hats(tree, tmp_path / "qa", expect_acl="public")["layers"]["layer6_usability_acl"]
    assert acl["acl"]["paths_checked"] >= n_files


def test_the_package_name_is_the_function_whatever_is_imported_first() -> None:
    """PR #234 follow-up: the module is ``hats_qa``, so importing it (as repair_hats and the
    CLI do) never replaces the package's ``qa_hats`` function with a module."""
    code = (
        "from xmatcher.hats_qa import QAConfig\n"
        "import xmatcher.repair_hats\n"
        "from xmatcher import qa_hats\n"
        "assert callable(qa_hats), qa_hats\n"
        "import xmatcher\n"
        "assert xmatcher.qa_hats is qa_hats, xmatcher.qa_hats\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_acl_check_walks_partitions_outside_the_sample_and_counts_exactly(
    tmp_path: Path,
) -> None:
    """--sample-parts limits the row checks, never the ACL check, and violations are
    counted exactly however many are listed."""
    tree = _write_hats_v1(tmp_path / "t", _spread_frame(300), threshold=5)
    _chmod_tree(tree, 0o755, 0o644)
    files = sorted((tree / "dataset").rglob("Npix=*.parquet"))
    assert len(files) > 25
    # One unreadable file, in the last partition: not the one partition sampled.
    os.chmod(files[-1], 0o600)
    one = qa_hats(tree, tmp_path / "qa1", expect_acl="public", sample_parts=1)
    l6 = one["layers"]["layer6_usability_acl"]
    assert one["runtime"]["partitions_sampled"] == 1
    assert l6["verdict"] == "FAIL"
    assert l6["acl"]["n_violations"] == 1
    assert l6["acl"]["violations"][0]["path"] == str(files[-1].relative_to(tree))
    for f in files:
        os.chmod(f, 0o600)
    every = qa_hats(tree, tmp_path / "qa2", expect_acl="public", sample_parts=1)
    acl = every["layers"]["layer6_usability_acl"]["acl"]
    assert acl["n_violations"] == len(files)
    assert len(acl["violations"]) == 20
    assert f"failed on {len(files)} of" in every["layers"]["layer6_usability_acl"]["issues"][0]


def test_photometric_error_columns_are_not_positional_errors(tmp_path: Path) -> None:
    """err_cols are photometric: a flux inverse variance read as a positional one gave
    'positional errors' of thousands of arcsec and failed layer 4."""
    n = 40
    df = _spread_frame(n, FLUX_G=np.full(n, 12.5), FLUX_IVAR_G=np.full(n, 3.0))
    tree = _write_hats_v1(tmp_path / "t", df, threshold=100)
    rep = qa_hats(tree, tmp_path / "qa", phot_cols=["FLUX_G"], err_cols=["FLUX_IVAR_G"])
    l4 = rep["layers"]["layer4_astrometry"]
    assert l4["positional_errors"] == {}
    assert l4["verdict"] != "FAIL", l4["issues"]
    assert "FLUX_IVAR_G" in rep["layers"]["layer5_photometry"]["errors_and_ivars"]


def test_column_kinds_decide_the_checks_a_column_gets(tmp_path: Path) -> None:
    from xmatcher.exceptions import CrossMatchError

    n = 40
    df = _spread_frame(
        n,
        gmag=np.full(n, 18.0),  # a magnitude by name, declared not to be one
        sb_ring=np.full(n, 21.0),  # not a magnitude by name, declared one
        pos_unc=np.full(n, 10.0),  # 10 mas
        FLUX_IVAR_G=np.r_[np.zeros(3), np.full(n - 3, 3.0)],  # declared an error
    )
    tree = _write_hats_v1(tmp_path / "t", df, threshold=100)
    kinds = {
        "gmag": "ignore",
        "sb_ring": "mag",
        "pos_unc": "pos_error_mas",
        "FLUX_IVAR_G": "phot_error",
    }
    rep = qa_hats(tree, tmp_path / "qa", column_kinds=kinds)
    l5 = rep["layers"]["layer5_photometry"]
    assert set(l5["photometry"]) == {"sb_ring"}
    assert set(l5["errors_and_ivars"]) == {"FLUX_IVAR_G"}
    # Declared an error, a 0 is a bad error, not an inverse variance with no measurement.
    assert any("'FLUX_IVAR_G' has 3 values <= 0" in w for w in l5["warnings"])
    pos = rep["layers"]["layer4_astrometry"]["positional_errors"]
    assert set(pos) == {"pos_unc"}
    assert pos["pos_unc"]["unit_in"] == "mas"
    assert pos["pos_unc"]["p50"] == pytest.approx(0.01)
    with pytest.raises(CrossMatchError, match="Invalid column kind"):
        qa_hats(tree, tmp_path / "bad", column_kinds={"gmag": "magnitude"})


def test_gaia_check_thresholds_come_from_the_config(tmp_path: Path) -> None:
    from xmatcher.exceptions import CrossMatchError
    from xmatcher.hats_qa import GaiaChecks

    gaia_dir, target_dir = _make_gaia_and_target(tmp_path)
    kw: dict[str, Any] = {
        "id_cols": ["objID"],
        "phot_cols": ["rmag"],
        "epoch_col": "epochMean",
        "epoch_format": "mjd",
        "gaia_ref": gaia_dir,
    }
    default = qa_hats(target_dir, tmp_path / "qa0", **kw)
    assert default["layers"]["layer5_photometry"]["gaia_colour_locus"]["status"] == "pass"
    assert default["layers"]["layer4_astrometry"]["gaia_pm_sign_check"]["status"] == "pass"
    strict = GaiaChecks(locus_max_mad=1e-6, pm_min_mas_yr=1000.0)
    rep = qa_hats(target_dir, tmp_path / "qa1", gaia_checks=strict, **kw)
    locus = rep["layers"]["layer5_photometry"]["gaia_colour_locus"]
    assert locus["status"] == "warn" and "rmag - G looks anomalous" in locus["warnings"][0]
    pm = rep["layers"]["layer4_astrometry"]["gaia_pm_sign_check"]
    assert pm["status"] == "warn" and "mu > 1000 mas/yr" in pm["reason"]
    capped = qa_hats(target_dir, tmp_path / "qa2", gaia_checks=GaiaChecks(max_matches=3), **kw)
    assert capped["layers"]["layer5_photometry"]["gaia_colour_locus"]["capped"] is True
    with pytest.raises(CrossMatchError, match="locus_g_min < locus_g_max"):
        GaiaChecks(locus_g_min=18.0, locus_g_max=15.0)
    with pytest.raises(CrossMatchError, match="max_matches"):
        GaiaChecks(max_matches=0)


def test_colour_locus_moves_gaia_to_each_rows_epoch(tmp_path: Path) -> None:
    """Target rows observed at two epochs, 30 years apart, with a static epoch in the
    properties that is neither: the locus must use the per-row epochs to find them."""
    rng = np.random.default_rng(5)
    n = 60
    ra_g = rng.uniform(150.0, 155.0, n)
    dec_g = rng.uniform(10.0, 15.0, n)
    pmra = rng.choice([-1.0, 1.0], n) * rng.uniform(150.0, 300.0, n)
    pmdec = rng.choice([-1.0, 1.0], n) * rng.uniform(150.0, 300.0, n)
    g_mag = rng.uniform(15.5, 17.5, n)
    gaia = pl.DataFrame(
        {
            "source_id": np.arange(n, dtype=np.int64),
            "ra": ra_g,
            "dec": dec_g,
            "pmra": pmra,
            "pmdec": pmdec,
            "phot_g_mean_mag": g_mag,
        }
    )
    gaia_dir = _write_hats_v1(tmp_path / "gaia", gaia, epoch="J2016.0", threshold=30)
    obs = np.where(np.arange(n) % 2 == 0, 2000.0, 2030.0)
    vec = _propagate_unit_vec(ra_g, dec_g, pmra, pmdec, obs - 2016.0)
    target = pl.DataFrame(
        {
            "objID": np.arange(n, dtype=np.int64),
            "ra": (np.rad2deg(np.arctan2(vec[:, 1], vec[:, 0])) + 360.0) % 360.0,
            "dec": np.rad2deg(np.arcsin(np.clip(vec[:, 2], -1.0, 1.0))),
            "obs_epoch": obs,
            "rmag": g_mag + 0.35,
        }
    )
    target_dir = _write_hats_v1(
        tmp_path / "target", target, epoch="J2016.0", survey_id="objID", threshold=30
    )
    rep = qa_hats(
        target_dir,
        tmp_path / "qa",
        id_cols=["objID"],
        phot_cols=["rmag"],
        epoch_col="obs_epoch",
        epoch_format="jyear",
        gaia_ref=gaia_dir,
    )
    locus = rep["layers"]["layer5_photometry"]["gaia_colour_locus"]
    assert locus["status"] == "pass", locus
    assert locus["n_matched"] == n
    assert locus["proper_motion_applied"] is True
    assert locus["median_abs_dt_yr"] == pytest.approx(15.0, abs=0.01)
    assert locus["bands"]["rmag"]["median_band_minus_G"] == pytest.approx(0.35, abs=1e-3)
