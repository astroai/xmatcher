"""Regressions for the Ray post-audit and Ray deep reviews (December 2026).

Each test names the finding it guards.  None of them starts a Ray cluster:
the anchor tests force the serial path, and Ray calls use a stand-in object.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pyarrow.parquet as pq
import pytest

from xmatcher import community, hats_native, mirror, ray_anchor, ray_cluster, ray_union
from xmatcher.exceptions import CrossMatchError
from xmatcher.mirror import _write_hats_native
from xmatcher.sources import CatalogueSource


def _cat(path: Path, frame: pl.DataFrame) -> Path:
    _write_hats_native(frame, path, ra_column="ra", dec_column="dec")
    return path


def _src(name: str, path: Path, id_column: str = "id") -> CatalogueSource:
    return CatalogueSource(
        name=name,
        is_local=True,
        path=path,
        access_method="hats",
        ra_column="ra",
        dec_column="dec",
        id_column=id_column,
    )


@pytest.fixture()
def anchor_run(tmp_path: Path, monkeypatch):
    """A finished serial ray-anchor run: (plan, output dir)."""
    monkeypatch.setitem(sys.modules, "ray", None)
    anchor = _cat(
        tmp_path / "anchor",
        pl.DataFrame({"id": [1, 2, 3], "ra": [10.0, 10.001, 10.002], "dec": [0.0] * 3}),
    )
    survey = _cat(tmp_path / "a", pl.DataFrame({"sid": [101], "ra": [10.0], "dec": [0.0]}))
    out = tmp_path / "out"
    ray_anchor.ray_anchor_match(
        _src("anchor", anchor),
        [_src("a", survey, id_column="sid")],
        sep_arcsec=1.5,
        output_file=str(out),
    )
    plan = ray_anchor.last_plan()
    assert plan is not None
    return plan, out


def _outputs(out: Path) -> list[Path]:
    return sorted((out / "dataset").rglob("Npix=*.parquet"))


# --------------------------------------------------------------------------- #
# ray-anchor
# --------------------------------------------------------------------------- #
def test_anchor_refuses_a_partition_the_driver_cannot_see(anchor_run) -> None:
    """R2: a missing output partition is an error, never a smaller catalogue."""
    plan, out = anchor_run
    _outputs(out)[0].unlink()
    with pytest.raises(CrossMatchError, match="have no output"):
        ray_anchor._write_metadata(plan, {}, set())


def test_anchor_refuses_an_output_short_of_its_anchor_rows(anchor_run) -> None:
    """R21: one output row per anchor row, checked against the anchor footer."""
    plan, out = anchor_run
    dest = _outputs(out)[0]
    pl.read_parquet(dest).head(1).write_parquet(dest)
    with pytest.raises(CrossMatchError, match="holds 1 rows"):
        ray_anchor._write_metadata(plan, {}, set())


def test_anchor_partition_footer_carries_dropped_row_counts(anchor_run) -> None:
    """M7: the counts survive in the footer; a file without them, or a
    truncated one, is recomputed and left in place for the atomic rewrite."""
    _, out = anchor_run
    dest = _outputs(out)[0]
    assert ray_anchor._finished_partition(dest) == {}
    pl.read_parquet(dest).write_parquet(dest)  # no footer key: an older writer
    assert ray_anchor._finished_partition(dest) is None
    dest.write_bytes(dest.read_bytes()[:-20])
    assert ray_anchor._finished_partition(dest) is None
    assert dest.exists()


def test_anchor_tree_metadata_omits_partition_bookkeeping(anchor_run) -> None:
    """R22: the footer keys stay in the partition, not the tree's metadata files."""
    _, out = anchor_run
    keys = {ray_anchor._INVALID_META_KEY.encode(), ray_anchor._WRITER_META_KEY.encode()}
    for name in ("_metadata", "_common_metadata"):
        assert not keys & set(pq.read_metadata(out / "dataset" / name).metadata or {}), name
    assert keys <= set(pq.read_metadata(_outputs(out)[0]).metadata or {})
    # Every partition's row groups are still listed.
    assert pq.read_metadata(out / "dataset" / "_metadata").num_rows == sum(
        pq.read_metadata(f).num_rows for f in _outputs(out)
    )


def test_anchor_fingerprint_covers_the_motion_halo(tmp_path: Path) -> None:
    """M2: a different halo selects different candidates, so it must not resume."""
    anchor = _cat(tmp_path / "anchor", pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]}))
    survey = _cat(tmp_path / "a", pl.DataFrame({"sid": [1], "ra": [10.0], "dec": [0.0]}))

    def fingerprint(halo: float) -> dict:
        plan = ray_anchor.build_anchor_plan(
            _src("anchor", anchor),
            [_src("a", survey, id_column="sid")],
            sep_arcsec=1.0,
            out_dir=str(tmp_path / "out"),
            motion_halo_arcsec=halo,
        )
        return ray_anchor._fingerprint(plan)

    assert fingerprint(10.0) != fingerprint(20.0)


def test_pm_warn_uses_the_epochs_after_propagation() -> None:
    """R11: a survey propagated to the target epoch has no baseline left."""
    anchor = SimpleNamespace(
        pm_ra_column="pmra", pm_dec_column="pmdec", epoch_column=None, epoch=2016.0
    )
    frame = pl.DataFrame({"pmra": [5000.0], "pmdec": [0.0]})

    def warn(survey: SimpleNamespace) -> bool:
        plan = SimpleNamespace(
            target_epoch=2016.0, anchor_epoch=2016.0, anchor=anchor, sep_arcsec=1.0
        )
        return bool(ray_anchor._pm_warn(frame, plan, survey)[0])  # type: ignore[arg-type]

    still = SimpleNamespace(pm_ra_column=None, pm_dec_column=None, epoch_column=None, epoch=2000.0)
    moved = SimpleNamespace(
        pm_ra_column="pmra", pm_dec_column="pmdec", epoch_column=None, epoch=2000.0
    )
    assert warn(still)
    assert not warn(moved)


# --------------------------------------------------------------------------- #
# Ray drivers: durability, locking, scheduling, init
# --------------------------------------------------------------------------- #
def test_union_tree_records_the_target_epoch(tmp_path: Path) -> None:
    """Positions moved to the target epoch must not advertise the hub's, and
    positions of several epochs advertise none."""
    (tmp_path / "properties").write_text("hats_epoch=J2016.0\nobs_title=legacy\n")
    (tmp_path / "hats.properties").write_text("hats_epoch=J2016.0\nobs_title=Gaia DR3\n")
    hub = SimpleNamespace(root=str(tmp_path), rel="", name="gaia", epoch=None)
    out = tmp_path / "union"
    props = ray_union._union_props(SimpleNamespace(catalogues=[hub], target_epoch=2020.0), out)  # type: ignore[arg-type]
    assert props["hats_coordinate_epoch"] == "J2020.0"
    assert "hats_epoch" not in props
    assert props["obs_title"] == "Gaia DR3"  # hats.properties wins over properties
    assert props["obs_collection"] == "union"
    props = ray_union._union_props(SimpleNamespace(catalogues=[hub], target_epoch=None), out)  # type: ignore[arg-type]
    assert props["hats_coordinate_epoch"] == "J2016.0"
    older = SimpleNamespace(epoch=2000.0)
    props = ray_union._union_props(SimpleNamespace(catalogues=[hub, older], target_epoch=None), out)  # type: ignore[arg-type]
    assert "hats_coordinate_epoch" not in props


def test_finished_parquet_reads_the_footer_and_never_deletes(tmp_path: Path) -> None:
    """M1/R9: a truncated resume point is redone; a read error costs no data."""
    path = tmp_path / "chunk.parquet"
    pl.DataFrame({"a": [1, 2]}).write_parquet(path)
    assert ray_union._finished_parquet(path)
    path.write_bytes(path.read_bytes()[:-20])
    assert not ray_union._finished_parquet(path)
    assert path.exists()
    assert not ray_union._finished_parquet(tmp_path / "missing.parquet")


def test_output_lock_is_exclusive_and_survives_the_sweep(tmp_path: Path) -> None:
    """R9/M9: one run per output directory; only a dead run's temporaries go."""
    out = tmp_path / "out"
    (out / "chunks" / ".chunk-abc").mkdir(parents=True)
    (out / "dataset").mkdir()
    (out / ".resume.state.123.tmp").write_text("x")
    (out / "dataset" / "Npix=1.parquet").write_text("kept")
    with ray_union._output_lock(out, "ray-union"):
        with (
            pytest.raises(CrossMatchError, match="Another ray-union run"),
            ray_union._output_lock(out, "ray-union"),
        ):
            pass
        ray_union._sweep_temporaries(out)
    assert not (out / "chunks" / ".chunk-abc").exists()
    assert not (out / ".resume.state.123.tmp").exists()
    assert (out / "dataset" / "Npix=1.parquet").exists()
    assert (out / ".xmatcher-run.lock").exists()


def test_memory_fit_ignores_nodes_without_cpus() -> None:
    """R6: a 0-CPU head (or a dead node) does not count as a worker that can
    hold a task's reservation."""
    fake = SimpleNamespace(
        nodes=lambda: [
            {"Alive": True, "Resources": {"CPU": 0.0, "memory": 100.0 * 1024**3}},
            {"Alive": True, "Resources": {"CPU": 2.0, "memory": 10.0 * 1024**3}},
            {"Alive": False, "Resources": {"CPU": 8.0, "memory": 50.0 * 1024**3}},
        ]
    )
    assert ray_cluster.largest_worker_memory(fake, None) == 10 * 1024**3


def _failing_ray(calls: list[str]) -> SimpleNamespace:
    def init(**kwargs):
        calls.append(f"init:{kwargs['address']}")
        raise RuntimeError("version mismatch")

    return SimpleNamespace(
        init=init, shutdown=lambda: calls.append("shutdown"), is_initialized=lambda: False
    )


def test_named_cluster_failure_is_fatal_and_cleaned_up(monkeypatch) -> None:
    """R18/M5: no local fallback for a named cluster; the half-start is shut down."""
    calls: list[str] = []
    monkeypatch.setenv("RAY_ADDRESS", "head:6379")
    monkeypatch.setattr(ray_cluster, "_require_answer", lambda *args: None)
    with pytest.raises(CrossMatchError, match="RAY_ADDRESS=head:6379"):
        ray_cluster.connect(_failing_ray(calls), engine="ray-union")
    assert calls == ["init:head:6379", "shutdown"]

    calls.clear()
    monkeypatch.delenv("RAY_ADDRESS")
    with pytest.raises(CrossMatchError, match="local Ray cluster"):
        ray_cluster.connect(_failing_ray(calls), engine="ray-union")
    assert calls == ["init:local", "shutdown"]


# --------------------------------------------------------------------------- #
# properties precedence, sync completeness and identity
# --------------------------------------------------------------------------- #
def test_readers_prefer_hats_properties(tmp_path: Path) -> None:
    """R25: a tree with both files is read from its HATS v1.0 one."""
    (tmp_path / "properties").write_text("hats_col_ra=old_ra\n")
    (tmp_path / "hats.properties").write_text("hats_col_ra=ra\n")
    assert hats_native._read_properties(tmp_path)["hats_col_ra"] == "ra"
    assert (community.read_properties(tmp_path) or {})["hats_col_ra"] == "ra"


def test_incomplete_output_dir_sync_is_refused(tmp_path: Path) -> None:
    """C3/R4: a sync record without fetched_at blocks every reader."""
    tree = _cat(tmp_path / "tree", pl.DataFrame({"ra": [1.0], "dec": [2.0]}))
    community.assert_sync_complete(tree)  # no record: an ordinary local tree
    (tree / "sync.json").write_text(json.dumps({"source": "s", "version": "v", "files": {}}))
    with pytest.raises(CrossMatchError, match="not a complete copy"):
        community.assert_sync_complete(tree)
    with pytest.raises(CrossMatchError, match="not a complete copy"):
        hats_native._hats_root(CatalogueSource(name="t", is_local=True, path=tree))
    (tree / "sync.json").write_text(
        json.dumps({"source": "s", "version": "v", "files": {}, "fetched_at": "2026-12-06"})
    )
    community.assert_sync_complete(tree)


def _remote_src(ident: str = "https://example.test/cat") -> CatalogueSource:
    return CatalogueSource(
        name="remote-hats", is_local=False, access_method="hats", access_identifier=ident
    )


def _fetch_parquet(fetched: list[str]):
    def fetch(url, bucket, *, dest=None, **_k):
        fetched.append(url)
        if url.endswith(".parquet"):
            pl.DataFrame({"ra": [1.0]}).write_parquet(dest)
        else:
            dest.write_text("hats_nrows=1\n")
        return None, dest.stat().st_size

    return fetch


def test_sizeless_listing_never_adopts_an_unrecorded_partition(tmp_path: Path, monkeypatch) -> None:
    """C2/R3: a generation-only listing cannot vouch for a file left on disk."""
    rel = "dataset/Norder=0/Dir=0/Npix=1.parquet"
    out = tmp_path / "out"
    (out / rel).parent.mkdir(parents=True)
    pl.DataFrame({"ra": [9.0]}).write_parquet(out / rel)  # left by an older release
    listing = [{"rel": "properties", "generation": "g2"}, {"rel": rel, "generation": "g2"}]
    monkeypatch.setattr(mirror, "_remote_hats_listing", lambda *_a, **_k: listing)
    fetched: list[str] = []
    monkeypatch.setattr(mirror, "_http_request", _fetch_parquet(fetched))
    mirror.sync_catalogue(_remote_src(), output_dir=out, rate_limit_rps=0.0, min_free_gb=0.0)
    assert any(url.endswith(rel) for url in fetched)
    assert pl.read_parquet(out / rel)["ra"].to_list() == [1.0]


def test_sizeless_listing_adopts_files_fetched_under_its_own_generation(
    tmp_path: Path, monkeypatch
) -> None:
    """C2/R3: a crash mid-sync keeps its progress when the tree did not change."""
    rel = "dataset/Norder=0/Dir=0/Npix=1.parquet"
    out = tmp_path / "out"
    (out / rel).parent.mkdir(parents=True)
    pl.DataFrame({"ra": [9.0]}).write_parquet(out / rel)  # landed before the crash
    (out / "sync.json").write_text(
        json.dumps(
            {
                "source": "https://example.test/cat",
                "version": mirror._version_dir(_remote_src()),
                "generation": "g2",
                "files": {},
            }
        )
    )
    listing = [{"rel": "properties", "generation": "g2"}, {"rel": rel, "generation": "g2"}]
    monkeypatch.setattr(mirror, "_remote_hats_listing", lambda *_a, **_k: listing)
    fetched: list[str] = []
    monkeypatch.setattr(mirror, "_http_request", _fetch_parquet(fetched))
    stats = mirror.sync_catalogue(
        _remote_src(), output_dir=out, rate_limit_rps=0.0, min_free_gb=0.0
    )
    assert not any(url.endswith(rel) for url in fetched)
    assert stats.files_skipped == 1
    record = json.loads((out / "sync.json").read_text())
    assert record["files"][rel]["generation"] == "g2"
    assert record["fetched_at"]


def test_output_dir_holding_another_catalogue_is_refused(tmp_path: Path, monkeypatch) -> None:
    """M3/R16: a reused output directory must not mix two catalogues."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "sync.json").write_text(
        json.dumps(
            {"source": "https://other.test/cat", "version": "v1", "files": {"x": {"size": 1}}}
        )
    )
    listing = [{"rel": "properties", "size": 12}]
    monkeypatch.setattr(mirror, "_remote_hats_listing", lambda *_a, **_k: listing)
    fetched: list[str] = []
    monkeypatch.setattr(mirror, "_http_request", _fetch_parquet(fetched))
    with pytest.raises(CrossMatchError, match="holds a mirror of https://other.test/cat"):
        mirror.sync_catalogue(_remote_src(), output_dir=out, rate_limit_rps=0.0, min_free_gb=0.0)
    assert fetched == []
    mirror.sync_catalogue(
        _remote_src(), output_dir=out, rate_limit_rps=0.0, min_free_gb=0.0, force=True
    )
    record = json.loads((out / "sync.json").read_text())
    assert record["source"] == "https://example.test/cat"
    assert "x" not in record["files"]
