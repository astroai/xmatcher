"""Tests for HATS v1.0 ``hats.properties`` mirror, atomic resume, and Gaia DR4 registry."""

from __future__ import annotations

import functools
import json
import threading
import urllib.error
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl
import pytest

from xmatcher import CatalogueResolver, cli, community, hats_native, mirror
from xmatcher.sources import CatalogueSource


def _make_hats_v1_tree(
    root: Path,
    frame: pl.DataFrame,
    *,
    ra_col: str = "ra",
    dec_col: str = "dec",
    obs_collection: str = "gaia",
    epoch: str = "J2017.5",
    threshold: int = 20,
    minimal_partition_info: bool = True,
) -> Path:
    """Create a HATS v1.0 tree using ``hats.properties`` ONLY (no ``properties``)."""
    mirror._write_hats_native(
        frame, root, ra_column=ra_col, dec_column=dec_col, threshold=threshold
    )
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
        ]
    )
    (root / "hats.properties").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if minimal_partition_info:
        # Match data.lsdb.io Gaia DR4 format: partition_info.csv with only Norder,Npix.
        info = pl.read_csv(root / "partition_info.csv").select(["Norder", "Npix"])
        info.write_csv(root / "partition_info.csv")
    return root


def _serve_dir(directory: Path):
    httpd = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        functools.partial(SimpleHTTPRequestHandler, directory=str(directory)),
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread


def test_hats_v1_properties_mirror_locate_fresh_and_replicate(tmp_path: Path) -> None:
    """``hats.properties``-only trees must work across sync, locate, fresh_after, and replicate."""
    frame = pl.DataFrame(
        {
            "source_id": list(range(60)),
            "ra": [10.0 + (i % 15) * 15.0 for i in range(60)],
            "dec": [-40.0 + (i // 15) * 25.0 for i in range(60)],
        }
    )
    serve = tmp_path / "serve"
    _make_hats_v1_tree(serve / "gaia_dr4", frame, threshold=15)

    httpd, thread = _serve_dir(serve)
    try:
        src = CatalogueSource(
            name="gaia_dr4_test",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{httpd.server_port}/gaia_dr4",
            ra_column="ra",
            dec_column="dec",
        )
        cache = tmp_path / "cache"
        replica = tmp_path / "replica"
        st = mirror.sync_catalogue(
            src,
            cache_root=str(cache),
            replica_roots=[str(replica)],
            rate_limit_rps=0.0,
            workers=4,
            min_free_gib=0.0,
        )
        assert st.failed == 0
        assert st.files_downloaded >= 4

        # locate_mirrored must succeed with hats.properties only (no `properties` file).
        root, rel = mirror.locate_mirrored(src, cache_root=str(cache))
        local_cat = Path(root) / rel
        assert (local_cat / "hats.properties").is_file()
        assert not (local_cat / "properties").exists()

        # Replica root must have received the mirrored tree.
        rep_cat = replica / rel
        assert (rep_cat / "hats.properties").is_file()
        assert len(hats_native.list_hats_pixels(rep_cat)) == len(
            hats_native.list_hats_pixels(local_cat)
        )

        # fresh_after must skip network probe even when server is down.
        httpd.shutdown()
        st_fresh = mirror.sync_catalogue(
            src,
            cache_root=str(cache),
            rate_limit_rps=0.0,
            fresh_after=7.0,
            min_free_gib=0.0,
        )
        assert st_fresh.files_downloaded == 0
        assert st_fresh.failed == 0
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_sync_output_dir_atomic_part_and_clean_resume(tmp_path: Path) -> None:
    """Explicit ``--output-dir`` sync writes a flat HATS tree and resumes cleanly after crash/corruption."""
    frame = pl.DataFrame(
        {
            "source_id": list(range(80)),
            "ra": [5.0 + (i % 20) * 17.0 for i in range(80)],
            "dec": [-60.0 + (i // 20) * 40.0 for i in range(80)],
        }
    )
    serve = tmp_path / "serve"
    _make_hats_v1_tree(serve / "cat", frame, threshold=15)

    httpd, thread = _serve_dir(serve)
    try:
        url = f"http://127.0.0.1:{httpd.server_port}/cat"
        out_dir = tmp_path / "target_dr4"
        rc = cli.main(
            [
                "sync",
                f"hats:{url}",
                "--output-dir",
                str(out_dir),
                "--workers",
                "4",
                "--rate-limit-rps",
                "0",
                "--min-free-gib",
                "0",
            ]
        )
        assert rc == 0
        assert (out_dir / "hats.properties").is_file()
        assert (out_dir / "partition_info.csv").is_file()
        assert (out_dir / "sync.json").is_file()
        # No leftover .part files anywhere.
        assert list(out_dir.rglob("*.part")) == []

        pixels = hats_native.list_hats_pixels(out_dir)
        assert len(pixels) >= 2
        loaded = hats_native.load_hats_all(CatalogueSource(name="out", is_local=True, path=out_dir))
        assert loaded.height == 80

        # Simulate an abrupt crash: partitions landed after the last manifest
        # checkpoint, so sync.json (which records the generation being fetched)
        # lists none of them and has no fetched_at; one parquet file is also
        # corrupt. Resume must adopt the valid partitions, which this size-less
        # listing vouches for only through the recorded generation, and
        # re-download ONLY the corrupted partition (+ metadata).
        record = json.loads((out_dir / "sync.json").read_text())
        assert record["generation"]
        record["files"] = {}
        record.pop("fetched_at")
        (out_dir / "sync.json").write_text(json.dumps(record))
        corrupt_part = pixels[0][2]
        corrupt_part.write_bytes(b"NOT_A_PARQUET_FILE")

        src = CatalogueSource(
            name="cat",
            is_local=False,
            access_method="hats",
            access_identifier=url,
            ra_column="ra",
            dec_column="dec",
        )
        st_resume = mirror.sync_catalogue(
            src,
            output_dir=out_dir,
            workers=4,
            rate_limit_rps=0.0,
            min_free_gib=0.0,
        )
        assert st_resume.failed == 0
        # Valid partitions were adopted & skipped; corrupted partition was repaired.
        assert st_resume.files_skipped == len(pixels) - 1
        assert st_resume.files_downloaded >= 1
        reloaded = hats_native.load_hats_all(
            CatalogueSource(name="out", is_local=True, path=out_dir)
        )
        assert reloaded.height == 80
        assert json.loads((out_dir / "sync.json").read_text())["fetched_at"]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_sync_rejects_corrupt_parquet_and_row_count_mismatch(tmp_path: Path) -> None:
    """Parquet footer & partition_info row-count verification must block corrupt partitions."""
    frame = pl.DataFrame(
        {"source_id": [1, 2, 3, 4], "ra": [10.0, 10.1, 10.2, 10.3], "dec": [5.0, 5.1, 5.2, 5.3]}
    )
    serve = tmp_path / "serve"
    cat_dir = _make_hats_v1_tree(
        serve / "bad_rows", frame, threshold=100, minimal_partition_info=False
    )
    # Tamper partition_info.csv count so expected rows != actual footer rows (4 vs 5).
    info = pl.read_csv(cat_dir / "partition_info.csv").with_columns(pl.lit(5).alias("count"))
    info.write_csv(cat_dir / "partition_info.csv")
    props = (cat_dir / "hats.properties").read_text().replace("hats_nrows=4", "hats_nrows=5")
    (cat_dir / "hats.properties").write_text(props)

    httpd, thread = _serve_dir(serve)
    try:
        src = CatalogueSource(
            name="bad_rows",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{httpd.server_port}/bad_rows",
            ra_column="ra",
            dec_column="dec",
        )
        out_dir = tmp_path / "out_bad"
        with pytest.raises(urllib.error.URLError, match="failed to download"):
            mirror.sync_catalogue(
                src,
                output_dir=out_dir,
                workers=2,
                rate_limit_rps=0.0,
                min_free_gib=0.0,
            )
        # Partition was NOT published and no .part file leaked.
        assert list(out_dir.rglob("*.part")) == []
        assert hats_native.list_hats_pixels(out_dir) == []
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_gaia_dr4_registry_entries_and_community_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 8 Gaia DR4 collections are registered at J2017.5 with community relative paths."""
    resolver = CatalogueResolver()
    expected = {
        "gaia_dr4": ("https://data.lsdb.io/hats/gaia_dr4/gaia", "gaia/dr4", "ra", "dec"),
        "gaia_dr4_all_source": (
            "https://data.lsdb.io/hats/gaia_dr4_all_source/gaia_dr4_all_source",
            "gaia/dr4_all_source",
            "ra",
            "dec",
        ),
        "gaia_dr4_xp": (
            "https://data.lsdb.io/hats/gaia_dr4_xp_continuous_mean_spectrum/gaia_dr4_xp_continuous_mean_spectrum",
            "gaia/dr4_xp_continuous",
            "ra",
            "dec",
        ),
        "gaia_dr4_dr3_neighbourhood": (
            "https://data.lsdb.io/hats/gaia_dr4_dr3_neighbourhood/gaia_dr4_dr3_neighbourhood",
            "gaia/dr4_dr3_neighbourhood",
            "ra",
            "dec",
        ),
        "gaia_dr4_rvs": (
            "https://data.lsdb.io/hats/gaia_dr4_rvs_mean_spectrum/gaia_dr4_rvs_mean_spectrum",
            "gaia/dr4_rvs_mean_spectrum",
            "ra",
            "dec",
        ),
        "gaia_dr4_all_source_rvs": (
            "https://data.lsdb.io/hats/gaia_dr4_all_source_rvs/gaia_dr4_all_source_rvs",
            "gaia/dr4_all_source_rvs",
            "ra",
            "dec",
        ),
        "gaia_dr4_vari_summary": (
            "https://data.lsdb.io/hats/gaia_dr4_vari_summary/gaia_dr4_vari_summary",
            "gaia/dr4_vari_summary",
            "ra",
            "dec",
        ),
        "gaia_dr4_nss_two_body_orbit": (
            "https://data.lsdb.io/hats/gaia_dr4_nss_two_body_orbit/gaia_dr4_nss_two_body_orbit",
            "gaia/dr4_nss_two_body_orbit",
            "ra_source",
            "dec_source",
        ),
    }
    for name, (url, rel_path, ra_c, dec_c) in expected.items():
        src = resolver.resolve_source(name, {})
        assert src.access_method == "hats"
        assert src.access_identifier == url
        assert src.epoch == 2017.5
        assert src.ra_column == ra_c
        assert src.dec_column == dec_c
        assert rel_path in src.local_paths

    # Aliases resolve cleanly.
    assert resolver.resolve_name("gaia_dr4_xp_continuous_mean_spectrum") == "gaia_dr4_xp"
    assert resolver.resolve_name("gaia_dr4_rvs_mean_spectrum") == "gaia_dr4_rvs"
    assert resolver.resolve_name("gaia_dr4_hats") == "gaia_dr4"

    # Relative local_paths resolves against XMATCHER_COMMUNITY_ROOTS with hats.properties.
    comm_root = tmp_path / "arc_hats"
    dr4_tree = comm_root / "gaia" / "dr4"
    dr4_tree.mkdir(parents=True)
    (dr4_tree / "hats.properties").write_text(
        "obs_collection=gaia\nhats_nrows=2000033276\nhats_col_ra=ra\nhats_col_dec=dec\n",
        encoding="utf-8",
    )
    (dr4_tree / "partition_info.csv").write_text("Norder,Npix\n0,0\n", encoding="utf-8")
    monkeypatch.setenv("XMATCHER_COMMUNITY_ROOTS", str(comm_root))

    src_dr4 = resolver.resolve_source("gaia_dr4", {})
    found = community.find_read_only_copy(src_dr4, read_roots=[str(comm_root)])
    assert found is not None
    assert found.path == dr4_tree
    assert found.origin == "community"
