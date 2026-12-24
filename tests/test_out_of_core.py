"""Bounded-memory local CSV/Parquet matching contract."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl
import pytest

from xmatcher import CatalogueSource, CrossMatch, MatchRequest, MatchSpec, SideOverrides
from xmatcher.cli.match import parse_args
from xmatcher.exceptions import CrossMatchError, InputError


def _catalogues(tmp_path: Path) -> tuple[Path, Path]:
    left = pl.DataFrame(
        {
            "id": range(24),
            "ra": [15.0 + i * 0.01 for i in range(24)],
            # Straddle an order=2 declination-zone boundary at zero.
            "dec": [-0.00002 if i % 2 else 0.00002 for i in range(24)],
            "payload": ["left-" + "x" * 100 for _ in range(24)],
        }
    )
    right = pl.DataFrame(
        {
            "id": range(24),
            "ra": [15.0 + i * 0.01 + 0.00001 for i in range(24)],
            "dec": [0.00002 if i % 2 else -0.00002 for i in range(24)],
            "payload": ["right-" + "y" * 100 for _ in range(24)],
        }
    )
    p1, p2 = tmp_path / "left.csv", tmp_path / "right.parquet"
    left.write_csv(p1)
    right.write_parquet(p2)
    return p1, p2


def test_forced_spill_matches_in_memory_and_cleans_scratch(tmp_path):
    p1, p2 = _catalogues(tmp_path)
    cm = CrossMatch()
    expected = cm.crossmatch(p1, p2, radius_arcsec=1.0, engine="fast")
    output = tmp_path / "matches.parquet"
    scratch = tmp_path / "scratch"

    result = cm.crossmatch(
        p1,
        p2,
        output_file=output,
        radius_arcsec=1.0,
        engine="fast",
        memory_budget_bytes=4096,
        scratch_dir=scratch,
        partition_order=2,
    )

    assert result is None
    assert pl.read_parquet(output).equals(expected)
    assert list(scratch.iterdir()) == []
    assert cm.last_spill_stats is not None
    stats = cm.last_spill_stats
    assert stats["batch_pairs"] > 1
    assert stats["peak_proxy_bytes"] <= max(
        stats["memory_budget_bytes"], stats["minimum_batch_proxy_bytes"]
    )


def test_forced_spill_outer_matches_eager_with_unmatched_islands(tmp_path):
    padding = "o" * 600
    left = pl.DataFrame(
        {
            "id": [0, 1, 2],
            "ra": [10.0, 20.0, 30.0],
            "dec": [0.00002, 1.0, -0.00002],
            "left_value": ["matched", "left-only", "boundary"],
            "pad": [padding] * 3,
        }
    )
    right = pl.DataFrame(
        {
            "id": [10, 11, 12],
            "ra": [10.00001, 40.0, 30.00001],
            "dec": [-0.00002, 2.0, 0.00002],
            "right_value": ["matched", "right-only", "boundary"],
            "pad": [padding] * 3,
        }
    )
    p1, p2 = tmp_path / "outer-left.parquet", tmp_path / "outer-right.csv"
    left.write_parquet(p1)
    right.write_csv(p2)
    cm = CrossMatch()
    expected = cm.crossmatch(p1, p2, radius_arcsec=1.0, keep_rows="all-sources", engine="fast")
    output = tmp_path / "outer.parquet"
    scratch = tmp_path / "scratch"

    cm.crossmatch(
        p1,
        p2,
        output_file=output,
        radius_arcsec=1.0,
        keep_rows="all-sources",
        engine="fast",
        memory_budget_bytes=1024,
        scratch_dir=scratch,
        partition_order=2,
    )

    actual = pl.read_parquet(output)
    assert actual.equals(expected)
    assert actual["left_value"].to_list() == ["matched", "boundary", "left-only", None]
    assert actual["right_value"].to_list() == ["matched", "boundary", None, "right-only"]
    assert list(scratch.iterdir()) == []
    assert cm.last_spill_stats is not None
    assert cm.last_spill_stats["peak_proxy_bytes"] <= max(
        cm.last_spill_stats["memory_budget_bytes"],
        cm.last_spill_stats["minimum_batch_proxy_bytes"],
    )
    second = tmp_path / "outer-order4.parquet"
    cm.crossmatch(
        p1,
        p2,
        output_file=second,
        radius_arcsec=1.0,
        keep_rows="all-sources",
        engine="fast",
        memory_budget_bytes=1024,
        partition_order=4,
    )
    assert (
        hashlib.sha256(output.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    )


def test_forced_spill_two_catalogue_union_matches_eager_tags(tmp_path):
    p1, p2 = _catalogues(tmp_path)
    right = pl.read_parquet(p2).with_columns(
        pl.when(pl.col("id") == 23).then(999.0).otherwise(pl.col("ra")).alias("ra")
    )
    right.write_parquet(p2)
    cm = CrossMatch()
    expected = cm.union_match([p1, p2], radius_arcsec=1.0, engine="fast")
    output = tmp_path / "union.parquet"

    result = cm.union_match(
        [p1, p2],
        output_file=output,
        radius_arcsec=1.0,
        engine="fast",
        memory_budget_bytes=4096,
        partition_order=2,
    )

    assert result is None
    assert pl.read_parquet(output).equals(expected)
    assert set(expected["_src_cats"]) == {"1+2", "1", "2"}


def test_outer_spill_preserves_colliding_right_payload_names(tmp_path):
    p1, p2 = _catalogues(tmp_path)
    right = pl.read_parquet(p2).with_columns(
        pl.when(pl.col("id") == 23).then(200.0).otherwise(pl.col("ra")).alias("ra"),
        pl.lit("native").alias("ra_2"),
    )
    right.write_parquet(p2)
    out = tmp_path / "out.parquet"
    cm = CrossMatch()

    expected = cm.crossmatch(p1, p2, keep_rows="all-sources", engine="fast")
    cm.crossmatch(
        p1,
        p2,
        out,
        keep_rows="all-sources",
        engine="fast",
        memory_budget_bytes=4096,
        partition_order=2,
    )

    assert expected.filter(pl.col("id").is_null()).select("ra_2", "ra_2_2").rows() == [
        (200.0, "native")
    ]
    assert pl.read_parquet(out).equals(expected)


@pytest.mark.parametrize("empty_side", ["left", "right"])
def test_forced_spill_outer_preserves_nonempty_side(tmp_path, empty_side):
    padding = "e" * 1200
    empty = pl.DataFrame(
        schema={"id": pl.Int64, "ra": pl.Float64, "dec": pl.Float64, "pad": pl.String}
    )
    populated = pl.DataFrame(
        {"id": [1, 2], "ra": [10.0, 20.0], "dec": [0.0, 1.0], "pad": [padding] * 2}
    )
    left, right = (empty, populated) if empty_side == "left" else (populated, empty)
    p1, p2 = tmp_path / "left.parquet", tmp_path / "right.parquet"
    left.write_parquet(p1)
    right.write_parquet(p2)
    expected = CrossMatch().crossmatch(
        p1, p2, radius_arcsec=1.0, keep_rows="all-sources", engine="fast"
    )
    output = tmp_path / "empty-side.parquet"

    CrossMatch().crossmatch(
        p1,
        p2,
        output_file=output,
        radius_arcsec=1.0,
        keep_rows="all-sources",
        engine="fast",
        memory_budget_bytes=1024,
        partition_order=2,
    )

    assert pl.read_parquet(output).equals(expected)


def test_forced_spill_outer_find_all_matches_eager(tmp_path):
    padding = "a" * 600
    left = pl.DataFrame({"id": [1, 2], "ra": [10.0, 20.0], "dec": [0.0, 0.0], "pad": [padding] * 2})
    right = pl.DataFrame(
        {
            "id": [10, 11, 12],
            "ra": [10.00001, 9.99999, 30.0],
            "dec": [0.0, 0.0, 0.0],
            "pad": [padding] * 3,
        }
    )
    p1, p2 = tmp_path / "all-left.csv", tmp_path / "all-right.csv"
    left.write_csv(p1)
    right.write_csv(p2)
    expected = CrossMatch().crossmatch(
        p1, p2, radius_arcsec=1.0, matches="all", keep_rows="all-sources", engine="fast"
    )
    output = tmp_path / "all-outer.parquet"

    CrossMatch().crossmatch(
        p1,
        p2,
        output_file=output,
        radius_arcsec=1.0,
        matches="all",
        keep_rows="all-sources",
        engine="fast",
        memory_budget_bytes=1024,
        partition_order=2,
    )

    assert pl.read_parquet(output).equals(expected)


@pytest.mark.parametrize("matches", ["best", "all"])
def test_spill_is_deterministic_with_equal_distance_ties(tmp_path, matches):
    padding = "z" * 600
    left = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0], "pad": [padding]})
    right = pl.DataFrame(
        {
            "id": [10, 11],
            "ra": [10.0 - 0.25 / 3600.0, 10.0 + 0.25 / 3600.0],
            "dec": [0.0, 0.0],
            "pad": [padding, padding],
        }
    )
    p1, p2 = tmp_path / "left.csv", tmp_path / "right.csv"
    left.write_csv(p1)
    right.write_csv(p2)
    digests = []
    for order in (1, 4):
        output = tmp_path / f"matches-{order}.csv"
        CrossMatch().crossmatch(
            p1,
            p2,
            output_file=output,
            radius_arcsec=1.0,
            matches=matches,
            engine="fast",
            memory_budget_bytes=1024,
            partition_order=order,
        )
        digests.append(hashlib.sha256(output.read_bytes()).hexdigest())
        matched = pl.read_csv(output)
        assert matched["id_2"].to_list() == ([10] if matches == "best" else [10, 11])
    assert digests[0] == digests[1]


def test_uncertainty_halo_matches_exact_astropy_path(tmp_path):
    padding = "p" * 200
    left = pl.DataFrame(
        {
            "id": range(8),
            "ra": [20.0 + i * 0.02 for i in range(8)],
            "dec": [-0.00002] * 8,
            "ra_err": [0.1] * 8,
            "dec_err": [0.1] * 8,
            "pad": [padding] * 8,
        }
    )
    rows = []
    for i in range(8):
        rows.extend(
            [
                (2 * i, 20.0 + i * 0.02 + 0.20 / 3600.0, 0.00002, 0.01, 0.01, padding),
                (2 * i + 1, 20.0 + i * 0.02 + 0.50 / 3600.0, 0.00002, 0.2, 0.2, padding),
            ]
        )
    right = pl.DataFrame(rows, schema=left.schema, orient="row")
    p1, p2 = tmp_path / "left.parquet", tmp_path / "right.parquet"
    left.write_parquet(p1)
    right.write_parquet(p2)
    side = SideOverrides(ra_err_column="ra_err", dec_err_column="dec_err")
    spec = MatchSpec(
        match_method="scaled-positional-errors", max_normalized_offset=3.0, matches="best"
    )
    cm = CrossMatch()
    expected = cm.crossmatch_request(
        MatchRequest(p1, p2, spec=spec, side1=side, side2=side, engine="astropy")
    ).sort("id")
    output = tmp_path / "uncertainty.parquet"

    cm.crossmatch_request(
        MatchRequest(
            p1,
            p2,
            spec=spec,
            side1=side,
            side2=side,
            engine="astropy",
            output_file=output,
            memory_budget_bytes=1024,
            partition_order=3,
        )
    )

    assert pl.read_parquet(output).sort("id").equals(expected)


@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
def test_spill_failure_is_atomic_and_keeps_resumable_work(tmp_path, monkeypatch, keep_rows):
    p1, p2 = _catalogues(tmp_path)
    output = tmp_path / "matches.parquet"
    output.write_bytes(b"original")
    scratch = tmp_path / "scratch"

    def fail(*args, **kwargs):
        raise RuntimeError("injected batch failure")

    monkeypatch.setattr("xmatcher.out_of_core.sky_match", fail)
    with pytest.raises(RuntimeError, match="injected batch failure"):
        CrossMatch().crossmatch(
            p1,
            p2,
            output_file=output,
            radius_arcsec=1.0,
            keep_rows=keep_rows,
            engine="fast",
            memory_budget_bytes=4096,
            scratch_dir=scratch,
        )
    assert output.read_bytes() == b"original"
    (kept,) = scratch.iterdir()
    assert kept.name.startswith("xmatcher-spill-")


def test_large_fits_is_rejected_before_the_eager_reader(tmp_path, monkeypatch):
    left, right = tmp_path / "left.fits", tmp_path / "right.parquet"
    left.write_bytes(b"not-a-fits-table" * 200)
    pl.DataFrame({"ra": [1.0], "dec": [2.0]}).write_parquet(right)

    def must_not_read(path):
        raise AssertionError("large FITS should be rejected before eager reading")

    monkeypatch.setattr("xmatcher.io_utils._read_fits", must_not_read)
    with pytest.raises(CrossMatchError, match="CSV/Parquet"):
        CrossMatch().crossmatch(
            left,
            right,
            output_file=tmp_path / "out.parquet",
            memory_budget_bytes=1024,
        )


def test_spill_requires_a_streaming_output(tmp_path):
    p1, p2 = _catalogues(tmp_path)
    with pytest.raises(CrossMatchError, match="requires output_file"):
        CrossMatch().crossmatch(
            p1,
            p2,
            radius_arcsec=1.0,
            engine="fast",
            memory_budget_bytes=4096,
        )


def test_cli_exposes_bounded_memory_controls():
    args, _ = parse_args(
        [
            "left.csv",
            "right.parquet",
            "--memory-budget-bytes",
            "8192",
            "--scratch-dir",
            "/tmp/xmatcher",
            "--partition-order",
            "4",
        ]
    )
    assert args.memory_budget_bytes == 8192
    assert args.scratch_dir == "/tmp/xmatcher"
    assert args.partition_order == "4"


def test_spill_ranks_capped_skyerr_candidates_like_the_eager_path(tmp_path):
    """With the radius cap active, best = min θ / min(N·σ_pair, R) on both paths.

    c0 is 0.9" away with 10" errors (rank 0.9 / 1"); c1 is 0.5" away with
    0.2" errors (rank 0.5 / 0.75").  Ranking by θ / (N·σ_pair) alone picks c0.
    """
    padding = "p" * 200
    left = pl.DataFrame(
        {
            "id": [0],
            "ra": [30.0],
            "dec": [0.0],
            "ra_err": [0.05],
            "dec_err": [0.0],
            "pad": [padding],
        }
    )
    right = pl.DataFrame(
        {
            "id": [0, 1],
            "ra": [30.0 + 0.9 / 3600.0, 30.0 + 0.5 / 3600.0],
            "dec": [0.0, 0.0],
            "ra_err": [10.0, 0.2],
            "dec_err": [0.0, 0.0],
            "pad": [padding, padding],
        }
    )
    p1, p2 = tmp_path / "left.parquet", tmp_path / "right.parquet"
    left.write_parquet(p1)
    right.write_parquet(p2)
    side = SideOverrides(ra_err_column="ra_err", dec_err_column="dec_err")
    spec = MatchSpec(
        match_method="scaled-positional-errors",
        max_normalized_offset=3.0,
        matches="best",
        radius_arcsec=1.0,
    )
    cm = CrossMatch()
    expected = cm.crossmatch_request(
        MatchRequest(p1, p2, spec=spec, side1=side, side2=side, engine="fast")
    )
    assert expected["id_2"].to_list() == [1]
    output = tmp_path / "capped.parquet"
    cm.crossmatch_request(
        MatchRequest(
            p1,
            p2,
            spec=spec,
            side1=side,
            side2=side,
            engine="fast",
            output_file=output,
            memory_budget_bytes=1024,
            partition_order=3,
        )
    )
    assert pl.read_parquet(output)["id_2"].to_list() == [1]


def _spill(cm, p1, p2, output, scratch, **kwargs):
    return cm.crossmatch(
        p1,
        p2,
        output_file=output,
        radius_arcsec=1.0,
        engine="fast",
        memory_budget_bytes=4096,
        scratch_dir=scratch,
        partition_order=2,
        **kwargs,
    )


def test_spill_reports_progress_per_zone(tmp_path):
    p1, p2 = _catalogues(tmp_path)
    messages: list[str] = []
    _spill(CrossMatch(), p1, p2, tmp_path / "out.parquet", None, progress_cb=messages.append)
    zones = [m for m in messages if "zone" in m]
    assert zones and zones[-1].endswith("2/2")
    assert messages[0].endswith("partitioning the inputs")
    assert messages[-1].endswith("writing the output")


def test_interrupted_spill_resumes_from_its_checkpoints(tmp_path, monkeypatch):
    from xmatcher import out_of_core

    p1, p2 = _catalogues(tmp_path)
    cm = CrossMatch()
    expected = cm.crossmatch(p1, p2, radius_arcsec=1.0, engine="fast")
    output, scratch = tmp_path / "out.parquet", tmp_path / "scratch"
    real = out_of_core._match_partition_pair
    calls = []

    def fail_in_second_zone(left_path, *args, **kwargs):
        calls.append(left_path)
        if len({str(path) for path in calls}) == 2:
            raise KeyboardInterrupt
        return real(left_path, *args, **kwargs)

    monkeypatch.setattr(out_of_core, "_match_partition_pair", fail_in_second_zone)
    with pytest.raises(KeyboardInterrupt):
        _spill(cm, p1, p2, output, scratch)
    assert not output.exists()
    (kept,) = scratch.iterdir()
    assert (kept / "left.done").exists() and (kept / "right.done").exists()

    monkeypatch.setattr(out_of_core, "_match_partition_pair", real)
    _spill(cm, p1, p2, output, scratch)
    assert pl.read_parquet(output).equals(expected)
    assert cm.last_spill_stats is not None
    assert cm.last_spill_stats["partitions_resumed"] == 1
    assert cm.last_spill_stats["partitions_matched"] == 1
    assert list(scratch.iterdir()) == []


def test_spill_does_not_resume_work_for_a_changed_input(tmp_path, monkeypatch):
    from xmatcher import out_of_core

    p1, p2 = _catalogues(tmp_path)
    output, scratch = tmp_path / "out.parquet", tmp_path / "scratch"
    monkeypatch.setattr(
        out_of_core, "_match_partition_pair", lambda *a, **k: (_ for _ in ()).throw(OSError)
    )
    with pytest.raises(OSError):
        _spill(CrossMatch(), p1, p2, output, scratch)
    monkeypatch.undo()
    pl.read_parquet(p2).head(10).write_parquet(p2)  # a different right catalogue
    cm = CrossMatch()
    _spill(cm, p1, p2, output, scratch)
    assert cm.last_spill_stats is not None
    assert cm.last_spill_stats["partitions_resumed"] == 0
    assert len(list(scratch.iterdir())) == 1  # only the abandoned spill remains


def _dense_field(tmp_path: Path, n: int = 400) -> tuple[Path, Path]:
    """Two catalogues of ``n`` rows within one 2"x2" box (every pair within
    3"), padded so that they spill under a 64 KiB budget."""
    import numpy as np

    paths = []
    for name, seed in (("left", 1), ("right", 2)):
        rng = np.random.default_rng(seed)
        frame = pl.DataFrame(
            {
                "id": range(n),
                "ra": 150.0 + rng.uniform(0.0, 2.0, n) / 3600,
                "dec": 2.0 + rng.uniform(0.0, 2.0, n) / 3600,
                "pad": [rng.bytes(100).hex() for _ in range(n)],
            }
        )
        path = tmp_path / f"{name}.parquet"
        frame.write_parquet(path)
        paths.append(path)
    return paths[0], paths[1]


def _dense_request(tmp_path: Path, **spec) -> MatchRequest:
    p1, p2 = _dense_field(tmp_path)
    return MatchRequest(
        p1,
        p2,
        spec=MatchSpec(radius_arcsec=3.0, matches="all", **spec),
        engine="fast",
        memory_budget_bytes=64 * 1024,
        output_file=tmp_path / "matches.parquet",
    )


def test_dense_field_spill_warns_of_candidates_beyond_the_budget(tmp_path, monkeypatch, caplog):
    import logging

    from xmatcher import out_of_core

    # Skip the 160,000-pair match itself: the estimate comes first.
    monkeypatch.setattr(out_of_core, "_match_partition_pair", lambda *a, **k: a[3])
    cm = CrossMatch()
    with caplog.at_level(logging.WARNING, logger="xmatcher.out_of_core"):
        cm.crossmatch_request(_dense_request(tmp_path))
    (warning,) = [r.getMessage() for r in caplog.records if "candidate pairs" in r.getMessage()]
    assert "Raise memory_budget_bytes or narrow radius_arcsec" in warning
    stats = cm.last_spill_stats
    assert stats is not None
    # The fine grid sees the field's density: tens of thousands of pairs.
    assert stats["estimated_candidate_rows"] > 40_000
    assert stats["estimated_candidate_bytes"] > 64 * 1024


def test_spill_refuses_candidates_beyond_the_free_disk(tmp_path, monkeypatch):
    """No fallback writes candidates that do not fit on the disk."""
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10**6, 10**6 - 4096, 4096))
    with pytest.raises(CrossMatchError, match="free"):
        CrossMatch().crossmatch_request(_dense_request(tmp_path))


def _spill_directly(left: Path, right: Path, output: Path, budget: int, **options) -> dict:
    """The bounded-memory match, whatever the size of the inputs."""
    from xmatcher.out_of_core import match_to_output

    resolve = CrossMatch().catalogues.resolve_source
    request = MatchRequest(
        left,
        right,
        spec=MatchSpec(radius_arcsec=options.pop("radius_arcsec", 3.0), matches="all"),
        output_file=output,
        memory_budget_bytes=budget,
        **options,
    )
    return match_to_output(request, resolve(left, {}), resolve(right, {}))


def test_sparse_field_spill_needs_few_batches(tmp_path):
    """Batches follow the pairs there are, not the product of the row counts."""
    import numpy as np

    n = 20_000
    rng = np.random.default_rng(0)
    ra, dec = rng.uniform(0.0, 5.0, n), rng.uniform(-2.0, 3.0, n)
    paths = []
    for name in ("left", "right"):
        paths.append(tmp_path / f"{name}.parquet")
        pl.DataFrame({"id": range(n), "ra": ra, "dec": dec}).write_parquet(paths[-1])
    output = tmp_path / "out.parquet"
    stats = _spill_directly(*paths, output, 64 * 1024 * 1024, radius_arcsec=1.0)
    assert pl.scan_parquet(output).select(pl.len()).collect().item() >= n
    assert stats["batch_pairs"] <= 4


def test_crowded_field_spill_stays_within_the_budget(tmp_path):
    """Every pair of the field is a candidate: batches shrink to hold the budget."""
    left, right = _dense_field(tmp_path)
    output = tmp_path / "out.parquet"
    budget = 4 * 1024 * 1024
    stats = _spill_directly(left, right, output, budget)
    assert stats["batch_pairs"] > 10
    assert stats["peak_proxy_bytes"] <= budget
    assert stats["observed_batch_bytes"] <= budget
    expected = CrossMatch().crossmatch(left, right, radius_arcsec=3.0, matches="all")
    assert expected.height == 160_000
    keys = ["id", "id_2", "sep_arcsec"]
    assert pl.read_parquet(output, columns=keys).sort(keys).equals(expected.select(keys).sort(keys))


def test_spill_batches_are_sized_from_rows_in_memory(tmp_path):
    """Rows that compress well on disk still count at their size in memory."""
    n = 4000
    paths = []
    for name in ("left", "right"):
        paths.append(tmp_path / f"{name}.parquet")
        pl.DataFrame(
            {
                "id": range(n),
                "ra": [10.0 + i * 0.001 for i in range(n)],
                "dec": [1.0] * n,
                "note": ["x" * 2000] * n,
            }
        ).write_parquet(paths[-1])
    budget = 4 * 1024 * 1024
    output = tmp_path / "out.parquet"
    stats = _spill_directly(*paths, output, budget, radius_arcsec=1.0, partition_order=0)
    assert pl.scan_parquet(output).select(pl.len()).collect().item() == n
    assert stats["observed_batch_bytes"] <= budget


def test_pair_slices_cover_every_row_with_pairs():
    import numpy as np

    from xmatcher.out_of_core import _pair_slices

    counts = np.array([0, 3, 2, 9, 0, 0, 1, 4, 0])
    assert list(_pair_slices(counts, 5)) == [(0, 3, 5), (3, 1, 9), (4, 5, 5)]
    assert list(_pair_slices(np.zeros(4, dtype=np.int64), 5)) == []


@pytest.mark.parametrize("radius_deg", [1e-4, 3.0, 25.0])
@pytest.mark.parametrize("order", [0, 2, 4])
def test_zones_within_never_misses_a_pair(order, radius_deg):
    import numpy as np

    from xmatcher.out_of_core import _zones_within

    n_ra = 2 << order
    width = 360.0 / n_ra
    rng = np.random.default_rng(order)
    n = 4000
    # Uniform positions, the poles, and both sides of zone edges.
    ra = np.concatenate([rng.uniform(0, 360, n), rng.integers(0, n_ra, n) * width])
    dec = np.concatenate([np.degrees(np.arcsin(rng.uniform(-1, 1, n))), rng.uniform(80, 90, n)])
    dec = np.where(rng.random(2 * n) < 0.5, dec, -dec)
    # A second position at up to the radius, in a random direction.
    distance = np.radians(radius_deg) * np.sqrt(rng.random(2 * n))
    angle = rng.uniform(0, 2 * np.pi, 2 * n)
    d1 = np.radians(dec)
    sin_d2 = np.sin(d1) * np.cos(distance) + np.cos(d1) * np.sin(distance) * np.cos(angle)
    d2 = np.arcsin(np.clip(sin_d2, -1, 1))
    ra2 = np.degrees(
        np.radians(ra)
        + np.arctan2(
            np.sin(angle) * np.sin(distance) * np.cos(d1), np.cos(distance) - np.sin(d1) * sin_d2
        )
    )

    def zones(ra_deg, dec_deg):
        band = np.clip(np.floor((dec_deg + 90.0) / width), 0, n_ra // 2 - 1)
        return (band * n_ra + np.clip(np.floor((ra_deg % 360.0) / width), 0, n_ra - 1)).astype(int)

    pairs = set(zip(zones(ra, dec).tolist(), zones(ra2, np.degrees(d2)).tolist(), strict=True))
    assert all(_zones_within(z1, z2, n_ra, radius_deg) for z1, z2 in pairs)
    if order == 4 and radius_deg < 1:
        assert not _zones_within(8 * n_ra, 8 * n_ra + n_ra // 2, n_ra, radius_deg)


def test_spill_refuses_a_directory_that_is_not_a_hats_tree(tmp_path, monkeypatch):
    """The refusal comes before any work, and the user's files stay."""
    from xmatcher import out_of_core

    left, right = _catalogues(tmp_path)
    monkeypatch.setattr(out_of_core, "_stage", lambda *a: pytest.fail("the inputs were staged"))
    out = tmp_path / "results.hats"
    out.mkdir()
    (out / "notes.txt").write_text("keep me")
    with pytest.raises(InputError, match="contains other files"):
        _spill_directly(left, right, out, 4096)
    assert [path.name for path in out.iterdir()] == ["notes.txt"]
    with pytest.raises(CrossMatchError, match=r"\.parquet, \.csv and \.hats only; got '\.txt'"):
        _spill_directly(left, right, tmp_path / "out.txt", 4096)


@pytest.mark.parametrize("stray", [False, True])
def test_spill_replaces_only_a_hats_tree(tmp_path, stray):
    left, right = _catalogues(tmp_path)
    out = tmp_path / "results.hats"
    _spill_directly(left, right, out, 1 << 20)
    if stray:
        (out / "notes.txt").write_text("keep me")
        with pytest.raises(InputError, match="contains other files"):
            _spill_directly(left, right, out, 1 << 20)
        assert (out / "notes.txt").read_text() == "keep me"
    else:
        _spill_directly(left, right, out, 1 << 20)
        assert (out / "dataset").is_dir()


@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
def test_spill_writes_a_hats_tree(tmp_path, keep_rows):
    """A bounded-memory match writes .hats through the streaming converter:
    the tree holds the rows of the in-memory match, and an outer join's
    catalogue-2-only rows are placed by catalogue 2's position."""
    from xmatcher.hats_export import scan_hats

    n = 40
    left = pl.DataFrame(
        {
            "id": range(n),
            "ra": [15.0 + i * 0.5 for i in range(n)],
            "dec": [0.0] * n,
            "payload": [hashlib.sha256(str(i).encode()).hexdigest() * 3 for i in range(n)],
        }
    )
    # Half the right rows have a counterpart; the others lie 1 deg away.
    right = pl.DataFrame(
        {
            "id": range(n),
            "ra": [15.0 + i * 0.5 + 0.00001 for i in range(n)],
            "dec": [0.0 if i % 2 else 1.0 for i in range(n)],
        }
    )
    p1, p2 = tmp_path / "left.parquet", tmp_path / "right.parquet"
    left.write_parquet(p1)
    right.write_parquet(p2)
    cm = CrossMatch()
    expected = cm.crossmatch(p1, p2, radius_arcsec=0.5, engine="fast", keep_rows=keep_rows)
    out = tmp_path / "matches.hats"
    cm.crossmatch(
        p1,
        p2,
        output_file=out,
        radius_arcsec=0.5,
        engine="fast",
        keep_rows=keep_rows,
        memory_budget_bytes=4096,
        partition_order=2,
        hats_split_rows=10,
    )
    assert cm.last_spill_stats is not None
    got = scan_hats(
        CatalogueSource(name="out", is_local=True, path=out, access_method="hats")
    ).collect()
    got = got.drop([c for c in got.columns if c.startswith(("_healpix", "_union"))])
    assert sorted(got.columns) == sorted(expected.columns)
    from polars.testing import assert_frame_equal

    assert_frame_equal(
        got.select(expected.columns), expected, check_row_order=False, check_dtypes=False
    )
    if keep_rows == "all-sources":
        assert expected.filter(pl.col("id").is_null()).height > 0


@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
@pytest.mark.parametrize("target_epoch", [None, 2000.0])
def test_a_spilled_hats_tree_records_the_epoch_of_its_positions(tmp_path, keep_rows, target_epoch):
    """The positions written are the catalogue's, whatever epoch the match was made at."""
    p1, p2 = _catalogues(tmp_path)
    recorded = []
    for budget in (None, 4096):
        out = tmp_path / f"out-{budget}.hats"
        cm = CrossMatch()
        cm.crossmatch(
            p1,
            p2,
            output_file=out,
            radius_arcsec=1.0,
            keep_rows=keep_rows,
            epoch_1=2016.0,
            epoch_2=2016.0,
            target_epoch=target_epoch,
            memory_budget_bytes=budget,
        )
        assert (cm.last_spill_stats is not None) == (budget is not None)
        lines = (out / "hats.properties").read_text().splitlines()
        recorded.append([line for line in lines if line.startswith("hats_coordinate_epoch")])
    assert recorded[0] == recorded[1]
    assert len(recorded[1]) == (keep_rows == "matched")


def test_spill_expands_the_home_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "home").mkdir()
    p1, p2 = _catalogues(tmp_path)
    cm = CrossMatch()
    cm.crossmatch(
        p1,
        p2,
        output_file="~/out.parquet",
        radius_arcsec=1.0,
        memory_budget_bytes=4096,
        scratch_dir="~/scratch",
    )
    assert cm.last_spill_stats is not None
    assert pl.read_parquet(tmp_path / "home" / "out.parquet").height == 24
    assert (tmp_path / "home" / "scratch").is_dir()
    assert not (tmp_path / "~").exists()


def test_spilled_union_keeps_an_input_column_named_src_cats(tmp_path):
    """The result of an earlier union has a ``_src_cats`` of its own."""
    p1, p2 = _catalogues(tmp_path)
    pl.read_csv(p1).with_columns(_src_cats=pl.lit("earlier")).write_csv(p1)
    cm = CrossMatch()
    expected = cm.union_match([p1, p2], radius_arcsec=1.0)
    out = tmp_path / "union.parquet"
    cm.union_match([p1, p2], out, radius_arcsec=1.0, memory_budget_bytes=4096)
    assert cm.last_spill_stats is not None
    assert expected["_src_cats_1"].to_list() == ["earlier"] * 24
    assert pl.read_parquet(out).equals(expected)


@pytest.mark.parametrize("rows", [0, 3])
def test_spill_without_any_positional_error_matches_the_eager_path(tmp_path, rows):
    """The search halo is 0 then: no radius to search with was an error."""
    left = pl.DataFrame(
        {"ra": [10.0, 20.0, 30.0], "dec": [1.0, 2.0, 3.0], "e": [0.0] * 3, "pad": ["o" * 600] * 3}
    )
    p1, p2 = tmp_path / "left.parquet", tmp_path / "right.parquet"
    left.write_parquet(p1)
    left.head(rows).with_columns(pl.col("dec") + 0.1).write_parquet(p2)
    options = {f"{axis}_err_column_{side}": "e" for axis in ("ra", "dec") for side in (1, 2)}
    options |= {"match_method": "scaled-positional-errors", "keep_rows": "all-sources"}
    cm = CrossMatch()
    expected = cm.crossmatch(p1, p2, **options)
    assert expected.height == 3 + rows
    out = tmp_path / "out.parquet"
    cm.crossmatch(p1, p2, output_file=out, memory_budget_bytes=1024, **options)
    assert cm.last_spill_stats is not None
    assert pl.read_parquet(out).equals(expected)
