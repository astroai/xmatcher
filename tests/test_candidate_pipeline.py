"""Sparse candidate releases conserve sources and explicit alternatives."""

import contextlib
import hashlib
import json
import math
import shutil

import polars as pl
import pytest

from xmatcher.exceptions import CrossMatchError
from xmatcher.releases.candidates import (
    normalize_candidate_hypotheses,
    verify_candidate_release,
    write_candidate_release,
)
from xmatcher.sources import CatalogueSource


def _source(name, ra, dec, *, ids=None, **metadata):
    return CatalogueSource(
        name=name,
        is_local=True,
        id_column="id",
        ra_column="ra",
        dec_column="dec",
        release_namespace=f"pilot/{name}/v1",
        _frame=pl.DataFrame(
            {"id": ids if ids is not None else list(range(len(ra))), "ra": ra, "dec": dec}
        ).lazy(),
        **metadata,
    )


def test_candidate_release_preserves_islands_and_all_competitors(tmp_path):
    # Two plausible counterparts, one source in each survey with no counterpart.
    sources = [
        _source("optical", [359.99999, 120.0], [0.0, 0.0], ids=[2**60, 2**60 + 1]),
        _source("infrared", [0.00001, 359.99998, 240.0], [0.0, 0.0, 0.0]),
        _source("uv", [35.0], [90.0]),
    ]
    manifest = write_candidate_release(
        tmp_path / "candidates",
        sources,
        radius_arcsec=1.0,
        memory_budget_bytes=1024,
        partition_order=3,
    )
    assert manifest["source_count"] == 6
    assert manifest["candidate_count"] == 2
    directory = tmp_path / "candidates"
    inventory = pl.read_parquet(directory / "sources.parquet")
    pairs = pl.read_parquet(directory / "candidates.parquet")
    assert inventory["source_id"].n_unique() == 6
    assert sorted([pairs["source_id"].n_unique(), pairs["candidate_id"].n_unique()]) == [1, 2]
    assert pairs["sep_arcsec"].sort().to_list() == pytest.approx([0.036, 0.072], abs=1e-7)
    assert inventory.filter(pl.col("candidate_count") == 0).height == 3
    assert verify_candidate_release(directory) == manifest
    with pytest.raises(FileExistsError):
        write_candidate_release(directory, sources, radius_arcsec=1.0)
    # Content checksums detect damaged publications.
    with (directory / "candidates.parquet").open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        verify_candidate_release(directory)


def test_candidate_set_does_not_depend_on_partition_layout(tmp_path):
    sources = [
        _source("a", [0.0, 80.0, 190.0], [0.0, 89.99999, -89.99999]),
        _source("b", [359.99999, 200.0, 330.0], [0.0, 89.99999, -89.99999]),
    ]
    results = []
    for order in (1, 5):
        directory = tmp_path / str(order)
        write_candidate_release(
            directory, sources, radius_arcsec=1.0, memory_budget_bytes=2048, partition_order=order
        )
        results.append(pl.read_parquet(directory / "candidates.parquet"))
    assert results[0].equals(results[1])
    assert results[0].height == 3


def test_hypotheses_include_no_match_for_every_source_and_normalize_stably():
    sources = pl.DataFrame({"source_id": ["a", "b", "c"]})
    candidates = pl.DataFrame(
        {
            "source_id": ["a", "a", "b"],
            "candidate_id": ["x", "y", "z"],
            "log_weight": [math.log(2), 0.0, 1000.0],
        }
    )
    result = normalize_candidate_hypotheses(
        sources, candidates, candidate_namespace="targets/v1"
    ).collect()
    a = result.filter(pl.col("source_id") == "a")
    assert a.filter(pl.col("candidate_id") == "x")["probability"].item() == pytest.approx(0.5)
    assert a.filter(pl.col("candidate_id") == "y")["probability"].item() == pytest.approx(0.25)
    assert a.filter(pl.col("hypothesis_kind") == "no_match")["probability"].item() == pytest.approx(
        0.25
    )
    assert result.filter(pl.col("source_id") == "c")["probability"].item() == 1.0
    assert result.group_by("source_id").agg(pl.col("probability").sum())[
        "probability"
    ].to_list() == pytest.approx([1.0] * 3)
    assert result["score_semantics"].unique().to_list() == ["assumed_prior_posterior"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_hypotheses_fail_on_invalid_or_unregistered_evidence(bad):
    sources = pl.DataFrame({"source_id": ["a"]})
    with pytest.raises(ValueError, match="log weight"):
        normalize_candidate_hypotheses(
            sources,
            pl.DataFrame(
                {
                    "source_id": ["a"],
                    "candidate_id": ["b"],
                    "log_weight": [bad],
                }
            ),
            candidate_namespace="targets/v1",
        )
    with pytest.raises(ValueError, match="unknown source"):
        normalize_candidate_hypotheses(
            sources,
            pl.DataFrame(
                {
                    "source_id": ["unknown"],
                    "candidate_id": ["b"],
                    "log_weight": [0.0],
                }
            ),
            candidate_namespace="targets/v1",
        )


def test_candidate_failure_never_publishes_partial_release(tmp_path):
    invalid = _source("bad", [0.0], [91.0])
    with pytest.raises(ValueError, match="coordinate"):
        write_candidate_release(tmp_path / "release", [invalid, _source("b", [0.0], [0.0])])
    assert not (tmp_path / "release").exists()


def test_candidate_release_rejects_duplicate_native_identities(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        write_candidate_release(
            tmp_path / "release", [_source("duplicate", [0.0, 1.0], [0.0, 0.0], ids=[1, 1])]
        )
    assert not (tmp_path / "release").exists()


def test_candidate_release_rejects_unconverted_coordinate_frames(tmp_path):
    with pytest.raises(ValueError, match="ICRS"):
        write_candidate_release(
            tmp_path / "release", [_source("galactic", [0.0], [0.0], frame="galactic")]
        )
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("parameter", ["radius_arcsec", "target_epoch"])
def test_candidate_release_rejects_boolean_scientific_parameters(tmp_path, parameter):
    kwargs = {parameter: True}
    with pytest.raises(ValueError, match="finite|radius"):
        write_candidate_release(
            tmp_path / "release",
            [_source("a", [0.0], [0.0]), _source("b", [1.0], [0.0])],
            **kwargs,
        )
    assert not (tmp_path / "release").exists()


def test_empty_hypotheses_preserve_explicit_empty_schema():
    sources = pl.DataFrame(schema={"source_id": pl.String})
    pairs = pl.DataFrame(
        schema={"source_id": pl.String, "candidate_id": pl.String, "log_weight": pl.Float64}
    )
    assert (
        normalize_candidate_hypotheses(sources, pairs, candidate_namespace="targets/v1")
        .collect()
        .height
        == 0
    )


def test_hypotheses_reject_boolean_no_match_weight():
    pairs = pl.DataFrame(
        schema={"source_id": pl.String, "candidate_id": pl.String, "log_weight": pl.Float64}
    )
    with pytest.raises(ValueError, match="no-match log weight"):
        normalize_candidate_hypotheses(
            pl.DataFrame({"source_id": ["a"]}),
            pairs,
            candidate_namespace="targets/v1",
            no_match_log_weight=True,
        )


def test_hypotheses_orient_pairs_and_do_not_compete_between_surveys():
    inventory = pl.DataFrame(
        {
            "source_id": ["opt", "ir", "uv"],
            "release_namespace": ["optical/v1", "infrared/v1", "uv/v1"],
        }
    )
    pairs = pl.DataFrame(
        {
            "source_id": ["ir", "opt", "ir"],
            "candidate_id": ["opt", "uv", "uv"],
            "source_namespace": ["infrared/v1", "optical/v1", "infrared/v1"],
            "candidate_namespace": ["optical/v1", "uv/v1", "uv/v1"],
            "log_weight": [0.0, 0.0, 0.0],
        }
    )
    result = normalize_candidate_hypotheses(
        inventory, pairs, candidate_namespace="infrared/v1"
    ).collect()
    assert result.height == 4
    assert set(result["source_id"]) == {"opt", "uv"}
    assert result.filter(pl.col("hypothesis_kind") == "counterpart")["candidate_id"].to_list() == [
        "ir",
        "ir",
    ]
    assert result["probability"].to_list() == [0.5] * 4
    assert result["candidate_namespace"].unique().to_list() == ["infrared/v1"]


def test_hypotheses_reject_pair_endpoint_in_wrong_inventory_namespace():
    inventory = pl.DataFrame(
        {
            "source_id": ["s", "c", "d"],
            "release_namespace": ["source/v1", "infrared/v1", "optical/v1"],
        }
    )
    pairs = pl.DataFrame(
        {
            "source_id": ["s"],
            "candidate_id": ["d"],
            "source_namespace": ["source/v1"],
            "candidate_namespace": ["infrared/v1"],
            "log_weight": [0.0],
        }
    )

    with pytest.raises(ValueError):
        normalize_candidate_hypotheses(inventory, pairs, candidate_namespace="infrared/v1")


def test_hypotheses_reject_unregistered_candidate_namespace():
    inventory = pl.DataFrame(
        {"source_id": ["s", "c"], "release_namespace": ["source/v1", "target/v1"]}
    )
    pairs = pl.DataFrame(
        {
            "source_id": ["s"],
            "candidate_id": ["c"],
            "source_namespace": ["source/v1"],
            "candidate_namespace": ["target/v1"],
            "log_weight": [0.0],
        }
    )

    with pytest.raises(ValueError):
        normalize_candidate_hypotheses(inventory, pairs, candidate_namespace="typo/v1")


def test_hypotheses_allow_unobserved_empty_target_namespace():
    inventory = pl.DataFrame({"source_id": ["s"], "release_namespace": ["source/v1"]})
    pairs = pl.DataFrame(
        schema={
            "source_id": pl.String,
            "candidate_id": pl.String,
            "source_namespace": pl.String,
            "candidate_namespace": pl.String,
            "log_weight": pl.Float64,
        }
    )

    result = normalize_candidate_hypotheses(
        inventory, pairs, candidate_namespace="empty-target/v1"
    ).collect()

    assert result.select("source_id", "candidate_id", "probability", "hypothesis_kind").rows() == [
        ("s", None, 1.0, "no_match")
    ]
    assert result["candidate_namespace"].unique().to_list() == ["empty-target/v1"]


def test_failed_candidate_match_does_not_promise_a_resume(tmp_path, monkeypatch, caplog):
    """The match's work goes with the unpublished release directory."""
    from xmatcher import out_of_core

    monkeypatch.setattr(
        out_of_core, "sky_match", lambda *a, **k: (_ for _ in ()).throw(OSError("disk error"))
    )
    sources = [_source("a", [0.0], [0.0]), _source("b", [0.0], [0.0])]
    with caplog.at_level("INFO"), pytest.raises(OSError, match="disk error"):
        write_candidate_release(tmp_path / "release", sources)
    assert "resumes from it" not in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_candidates_beyond_the_budget_warn_and_are_written(tmp_path, caplog):
    ra, dec = [10.0 + i * 1e-6 for i in range(60)], [0.0] * 60
    manifest = write_candidate_release(
        tmp_path / "release",
        [_source("a", ra, dec), _source("b", ra, dec)],
        memory_budget_bytes=64 * 1024,
    )
    assert manifest["candidate_count"] == 60 * 60
    assert "Raise memory_budget_bytes or narrow radius_arcsec" in caplog.text


def test_candidate_release_leaves_no_lock_after_a_failed_build(tmp_path):
    output = tmp_path / "release"
    sources = [_source("one", [0.0], [0.0]), _source("two", [1.0], [1.0])]
    with pytest.raises(ValueError, match="coordinate"):
        write_candidate_release(output, [_source("bad", [0.0], [91.0]), sources[1]])
    assert not list(tmp_path.glob(".release*"))
    assert write_candidate_release(output, sources)["source_count"] == 2
    assert not list(tmp_path.glob(".release*"))


def _reseal(directory, manifest):
    """Re-record file hashes and the content identity after an edit."""
    from xmatcher.releases.candidates import _OUTSIDE_IDENTITY, _SCHEMA, _identity
    from xmatcher.releases.release_io import content_id, file_sha256, table_digest

    for name, metadata in manifest["files"].items():
        metadata["sha256"] = file_sha256(directory / name)
        metadata["content"] = table_digest(directory / name, omit=_OUTSIDE_IDENTITY[name])
        metadata["rows"] = pl.read_parquet(directory / name).height
    manifest["source_count"] = manifest["files"]["sources.parquet"]["rows"]
    manifest["candidate_count"] = manifest["files"]["candidates.parquet"]["rows"]
    manifest["release_id"] = content_id(_SCHEMA, _identity(manifest))
    (directory / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def three_survey_release(tmp_path):
    sources = [
        _source("a", [10.0, 50.0], [0.0, 0.0], epoch=2016.0),
        _source("b", [10.00001, 50.00001], [0.0, 0.0], epoch=2016.0),
        _source("c", [10.00002], [0.0], epoch=2016.0),
    ]
    directory = tmp_path / "candidates"
    manifest = write_candidate_release(
        directory,
        sources,
        target_epoch=2016.0,
        survey_pairs=[("pilot/b/v1", "pilot/a/v1")],
    )
    assert manifest["parameters"]["survey_pairs"] == [["pilot/a/v1", "pilot/b/v1"]]
    assert "score_semantics" not in manifest
    assert manifest["files"]["sources.parquet"]["sha256"].startswith("sha256:")
    return directory, json.loads((directory / "manifest.json").read_text())


@pytest.fixture(scope="module")
def valid_release(tmp_path_factory):
    ra = [10.0, 50.0, 90.0]
    sources = [_source("a", ra, [1.0] * 3), _source("b", ra, [1.0001, 1.0002, 1.0])]
    directory = tmp_path_factory.mktemp("candidates") / "release"
    manifest = write_candidate_release(directory, sources)
    assert manifest["candidate_count"] == 3
    _reseal(directory, manifest)
    verify_candidate_release(directory)
    return directory


@pytest.mark.parametrize(
    ("table", "edit", "message"),
    [
        ("sources", lambda t: t.reverse(), "sorted by source_id"),
        ("sources", lambda t: pl.concat([t.head(1), t]), "sorted by source_id"),
        (
            "sources",
            lambda t: pl.concat([t.head(1).with_columns(source_id=pl.lit(None, pl.String)), t]),
            "sorted by",
        ),
        ("sources", lambda t: t.with_columns(native_id=pl.lit(None, pl.String)), "native ID"),
        ("sources", lambda t: t.with_columns(dec_deg=200.0), "valid coordinates"),
        ("sources", lambda t: t.with_columns(ra_deg=float("nan")), "valid coordinates"),
        ("sources", lambda t: t.with_columns(ra_deg=pl.lit(None, pl.Float64)), "coordinates"),
        (
            "sources",
            lambda t: t.with_columns(
                ra_deg=pl.col("ra_deg") + 1e-6 * pl.col("release_namespace").str.contains("/a/")
            ),
            "sep_arcsec differs",
        ),
        ("sources", lambda t: t.drop("epoch_jyear"), "must have the columns"),
        ("sources", lambda t: t.with_columns(pl.col("dec_deg").cast(pl.Float32)), "columns"),
        ("sources", lambda t: t.with_columns(candidate_count=pl.lit(9, pl.UInt64)), "count"),
        ("candidates", lambda t: t.reverse(), "sorted by"),
        ("candidates", lambda t: pl.concat([t.head(1), t]), "sorted by"),
        ("candidates", lambda t: t.with_columns(score=1.0), "must have the columns"),
        ("candidates", lambda t: t.select(reversed(t.columns)), "must have the columns"),
        ("candidates", lambda t: t.with_columns(sep_arcsec=0.0), "sep_arcsec differs"),
        ("candidates", lambda t: t.with_columns(candidate_id=pl.lit("z")), "unknown candidate"),
    ],
)
def test_candidate_verification_rejects_invalid_tables(
    tmp_path, valid_release, table, edit, message
):
    """Every edit is resealed: hashes and identity match, the tables are wrong."""
    from xmatcher.releases.release_io import ReleaseError

    directory = tmp_path / "release"
    shutil.copytree(valid_release, directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / f"{table}.parquet"
    edit(pl.read_parquet(path)).write_parquet(path)
    _reseal(directory, manifest)
    with pytest.raises(ReleaseError, match=message):
        verify_candidate_release(directory)


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m.update(files=None),
        lambda m: m.update(files=[]),
        lambda m: m["files"].update({"sources.parquet": None}),
        lambda m: m["files"]["sources.parquet"].pop("sha256"),
        lambda m: m["files"]["sources.parquet"].update(rows="three"),
        lambda m: m["files"]["sources.parquet"].update(extra=1),
        lambda m: m.pop("parameters"),
        lambda m: m.update(parameters=None),
        lambda m: m.update(input_release_ids={"a": 1}),
        lambda m: m.update(association_state="accepted"),
        lambda m: m.update(provenance=[1]),
        lambda m: m.update(source_count=float("nan")),
        lambda m: m.update(schema_version="xmatch.candidates.release.v1"),
    ],
)
def test_candidate_verification_names_a_malformed_manifest(three_survey_release, edit):
    from xmatcher.releases.candidates import _SCHEMA, _identity
    from xmatcher.releases.release_io import ReleaseError, content_id

    directory, manifest = three_survey_release
    edit(manifest)
    # Keep the ID right where the edit leaves one to compute.
    with contextlib.suppress(AttributeError, KeyError, ValueError):
        manifest["release_id"] = content_id(_SCHEMA, _identity(manifest))
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseError):
        verify_candidate_release(directory)


def test_candidate_verification_names_missing_and_unreadable_files(three_survey_release):
    from xmatcher.releases.release_io import ReleaseError

    directory, manifest = three_survey_release
    path = directory / "candidates.parquet"
    path.write_bytes(b"not parquet")
    manifest["files"]["candidates.parquet"]["sha256"] = (
        f"sha256:{hashlib.sha256(b'not parquet').hexdigest()}"
    )
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseError, match="cannot read candidates.parquet"):
        verify_candidate_release(directory)
    path.unlink()
    with pytest.raises(ReleaseError, match="cannot read candidates.parquet"):
        verify_candidate_release(directory)
    for text in ("{", "\x00", "[]"):
        (directory / "manifest.json").write_text(text)
        with pytest.raises(ReleaseError, match="manifest|unsupported"):
            verify_candidate_release(directory)
    (directory / "manifest.json").unlink()
    with pytest.raises(ReleaseError, match="cannot read the candidate release manifest"):
        verify_candidate_release(directory)


def test_recomputed_separations_hold_anywhere_on_the_sky(tmp_path):
    """The tolerance covers the seam, both poles, wide and tiny separations."""
    import numpy as np

    rng = np.random.default_rng(4)
    ra = np.concatenate([[359.9999999, 0.0, 180.0, 12.0], rng.uniform(0, 360, 200)])
    dec = np.concatenate([[0.0, 90.0, -90.0, 45.0], np.degrees(np.arcsin(rng.uniform(-1, 1, 200)))])
    near = _source(
        "b", (ra + rng.normal(0, 1e-7, ra.size)).tolist(), np.clip(dec, -90, 90).tolist()
    )
    for index, radius in enumerate((1.0, 180 * 3600.0)):
        sources = [_source("a", ra.tolist(), dec.tolist()), near]
        # The writer verifies what it wrote.
        manifest = write_candidate_release(tmp_path / f"{index}", sources, radius_arcsec=radius)
        assert manifest["candidate_count"] >= ra.size
    assert manifest["candidate_count"] == ra.size**2


def test_candidate_identity_leaves_out_separations_and_file_bytes(three_survey_release):
    directory, manifest = three_survey_release
    release_id = manifest["release_id"]
    path = directory / "candidates.parquet"
    pairs = pl.read_parquet(path)
    # Another writer, and another platform's last bit.
    pairs.with_columns(pl.col("sep_arcsec") * (1 + 1e-15)).write_parquet(path, compression="lz4")
    _reseal(directory, manifest)
    assert manifest["release_id"] == release_id
    assert verify_candidate_release(directory)["release_id"] == release_id
    pairs.with_columns(pl.col("candidate_id").str.replace("v1", "v2")).write_parquet(path)
    _reseal(directory, manifest)
    assert manifest["release_id"] != release_id


def test_candidate_release_rejects_reversed_namespace_order(three_survey_release):
    directory, manifest = three_survey_release
    pairs = pl.read_parquet(directory / "candidates.parquet")
    pairs.select(
        pl.col("candidate_id").alias("source_id"),
        pl.col("source_id").alias("candidate_id"),
        pl.col("candidate_namespace").alias("source_namespace"),
        pl.col("source_namespace").alias("candidate_namespace"),
        "sep_arcsec",
        "evaluation_epoch_jyear",
    ).sort("source_id", "candidate_id").write_parquet(directory / "candidates.parquet")
    _reseal(directory, manifest)
    with pytest.raises(ValueError, match="sort before"):
        verify_candidate_release(directory)


def test_candidate_release_rejects_pairs_outside_declared_survey_pairs(three_survey_release):
    directory, manifest = three_survey_release
    manifest["parameters"]["survey_pairs"] = [["pilot/a/v1", "pilot/c/v1"]]
    _reseal(directory, manifest)
    with pytest.raises(ValueError, match="survey_pairs"):
        verify_candidate_release(directory)


@pytest.mark.parametrize(
    "pairs",
    [
        [["pilot/b/v1", "pilot/a/v1"]],
        [["pilot/a/v1", "pilot/a/v1"]],
        [["pilot/a/v1", "pilot/z/v1"]],
        [["pilot/a/v1", "pilot/b/v1"], ["pilot/a/v1", "pilot/b/v1"]],
        [["pilot/a/v1"]],
    ],
)
def test_candidate_release_rejects_malformed_survey_pairs(three_survey_release, pairs):
    directory, manifest = three_survey_release
    manifest["parameters"]["survey_pairs"] = pairs
    _reseal(directory, manifest)
    with pytest.raises(ValueError, match="survey_pairs"):
        verify_candidate_release(directory)


@pytest.mark.parametrize("epoch", [-1.0, 0, True, "2016"])
def test_candidate_release_rejects_a_non_positive_target_epoch(three_survey_release, epoch):
    directory, manifest = three_survey_release
    manifest["parameters"]["target_epoch"] = epoch
    _reseal(directory, manifest)
    with pytest.raises(ValueError, match="target_epoch"):
        verify_candidate_release(directory)


def test_candidate_release_rejects_a_row_epoch_other_than_the_target(three_survey_release):
    directory, manifest = three_survey_release
    pairs = pl.read_parquet(directory / "candidates.parquet")
    pairs.with_columns(pl.lit(2000.0).alias("evaluation_epoch_jyear")).write_parquet(
        directory / "candidates.parquet"
    )
    _reseal(directory, manifest)
    with pytest.raises(ValueError, match="evaluation_epoch_jyear"):
        verify_candidate_release(directory)


def test_candidate_release_rejects_score_semantics_without_a_score(three_survey_release):
    directory, manifest = three_survey_release
    manifest["score_semantics"] = "ranking_score"
    _reseal(directory, manifest)
    with pytest.raises(ValueError, match="fields"):
        verify_candidate_release(directory)


def test_frame_overrides_reach_typed_and_params_matching():
    from xmatcher import CrossMatch, MatchRequest, SideOverrides
    from xmatcher.exceptions import CrossMatchError

    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]})
    with pytest.raises(CrossMatchError, match="frame"):
        CrossMatch().crossmatch_request(
            MatchRequest(
                frame,
                frame,
                side1=SideOverrides(frame="galactic"),
                side2=SideOverrides(frame="icrs"),
                engine="fast",
            )
        )
    with pytest.raises(CrossMatchError, match="frame"):
        CrossMatch().crossmatch(frame, frame, frame_1="galactic", frame_2="icrs", engine="fast")


@pytest.mark.parametrize(
    ("motion", "message"),
    [
        ({"target_epoch": 2016.0}, "ray-union.*motion"),
        # Validated as for every other path (MatchSpec).
        ({"pm_prior": True}, "pm_prior .* requires target_epoch"),
    ],
)
def test_distributed_union_rejects_unimplemented_motion(tmp_path, motion, message):
    from xmatcher import CrossMatch
    from xmatcher.exceptions import CrossMatchError

    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]})
    with pytest.raises(CrossMatchError, match=message):
        CrossMatch().union_match(
            [frame, frame],
            output_file=tmp_path / "union.hats",
            engine="ray-union",
            **motion,
        )
    assert not (tmp_path / "union.hats").exists()


def test_distributed_entry_point_rejects_mixed_frames(tmp_path):
    from xmatcher.exceptions import CrossMatchError
    from xmatcher.ray_union import ray_union_match

    with pytest.raises(CrossMatchError, match="frame"):
        ray_union_match(
            [
                _source("one", [0.0], [0.0]),
                _source("two", [0.0], [0.0], frame="galactic"),
            ],
            sep_arcsec=1.0,
            output_file=str(tmp_path / "union"),
        )
    assert not (tmp_path / "union").exists()


def test_candidate_validation_failure_does_not_publish(tmp_path, monkeypatch):
    def reject(_):
        raise ValueError("invalid proposed release")

    monkeypatch.setattr("xmatcher.releases.candidates.verify_candidate_release", reject)
    with pytest.raises(ValueError, match="invalid proposed release"):
        write_candidate_release(tmp_path / "release", [_source("one", [0.0], [0.0])])
    assert not (tmp_path / "release").exists()
    assert not list(tmp_path.glob(".release*"))


def test_forced_spill_aligns_epochs_before_partitioning(tmp_path):
    from xmatcher import CrossMatch, MatchRequest, MatchSpec, SideOverrides

    # A high-motion star crosses an RA partition boundary and the seam.
    left = pl.DataFrame(
        {
            "id": [1],
            "ra": [359.99],
            "dec": [0.0],
            "pmra": [3600.0],
            "pmdec": [0.0],
            "pad": ["x" * 2000],
        }
    )
    right = pl.DataFrame({"id": [2], "ra": [0.01], "dec": [0.0], "pad": ["y" * 2000]})
    left.write_parquet(tmp_path / "left.parquet")
    right.write_parquet(tmp_path / "right.parquet")
    request = MatchRequest(
        tmp_path / "left.parquet",
        tmp_path / "right.parquet",
        spec=MatchSpec(radius_arcsec=0.01, target_epoch=2020.0, require_motion=True),
        side1=SideOverrides(epoch=2000.0, pm_ra_column="pmra", pm_dec_column="pmdec"),
        side2=SideOverrides(epoch=2020.0),
        engine="fast",
        memory_budget_bytes=1024,
        partition_order=4,
        output_file=tmp_path / "matches.parquet",
    )
    CrossMatch().crossmatch_request(request)
    assert pl.read_parquet(request.output_file)["id_2"].to_list() == [2]


def test_target_epoch_spill_rejects_missing_motion_instead_of_assuming_stationary(tmp_path):
    from xmatcher import CrossMatch, MatchRequest, MatchSpec, SideOverrides
    from xmatcher.exceptions import CrossMatchError

    path = tmp_path / "input.parquet"
    pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0], "pad": ["x" * 2000]}).write_parquet(path)
    with pytest.raises(CrossMatchError, match="proper motion"):
        CrossMatch().crossmatch_request(
            MatchRequest(
                path,
                path,
                spec=MatchSpec(target_epoch=2020.0, require_motion=True),
                side1=SideOverrides(epoch=2000.0),
                side2=SideOverrides(epoch=2020.0),
                memory_budget_bytes=1024,
                output_file=tmp_path / "out.parquet",
                engine="fast",
            )
        )


def test_candidate_release_hashes_each_source_id_once(tmp_path, monkeypatch):
    # Before: the match input and sources.parquet each hashed every ID again.
    import xmatcher.releases.observations as observations

    hashed: list[int] = []
    original = observations.sha256_hex

    def counting(payloads):
        hashed.append(len(payloads))
        return original(payloads)

    monkeypatch.setattr(observations, "sha256_hex", counting)
    sources = [
        _source("a", [float(i) for i in range(50)], [0.0] * 50),
        _source("b", [float(i) + 1e-5 for i in range(30)], [0.0] * 30),
    ]
    manifest = write_candidate_release(tmp_path / "release", sources, radius_arcsec=1.0)
    assert manifest["source_count"] == 80
    assert sum(hashed) == 80


def test_candidates_refuse_columns_declared_in_other_units(tmp_path):
    """The match reads renamed columns, so it could not see the units itself."""
    from astropy import units as u
    from astropy.table import Table

    from xmatcher import CatalogueResolver
    from xmatcher.exceptions import InputError

    def source(namespace, ra_unit, pm_unit):
        table = Table(
            {
                "id": [1],
                "ra": [10.0] * ra_unit,
                "dec": [0.0] * u.deg,
                "pmra": [1.0] * pm_unit,
                "pmdec": [0.0] * pm_unit,
            }
        )
        metadata = {"id_column": "id", "release_namespace": namespace, "epoch": 2000.0}
        motion = {"pm_ra_column": "pmra", "pm_dec_column": "pmdec"}
        return CatalogueResolver().resolve_source(table, {**metadata, **motion})

    good = source("dr1", u.deg, u.mas / u.yr)
    for bad, message in (
        (source("dr2", u.hourangle, u.mas / u.yr), "'ra' .* hourangle"),
        (source("dr2", u.deg, u.arcsec / u.yr), "'pmra' .* arcsec / yr"),
    ):
        with pytest.raises(InputError, match=message):
            write_candidate_release(tmp_path / "release", [good, bad], target_epoch=2010.0)
    assert list(tmp_path.iterdir()) == []


def test_candidate_inventory_holds_the_epoch_each_row_is_moved_from(tmp_path):
    nan = float("nan")
    moving = _source("a", [1.0, 2.0, 3.0], [0.0] * 3, epoch=2000.0)
    moving._frame = moving.lazy().with_columns(
        epoch=pl.Series([2005.0, None, nan]), pmra=pl.lit(1000.0), pmdec=pl.lit(0.0)
    )
    moving.epoch_column, moving.pm_ra_column, moving.pm_dec_column = "epoch", "pmra", "pmdec"
    fixed = _source("b", [1 + 5 / 3600, 2 + 10 / 3600, 3 + 10 / 3600], [0.0] * 3, epoch=2010.0)
    directory = tmp_path / "release"
    manifest = write_candidate_release(
        directory, [moving, fixed], radius_arcsec=0.01, target_epoch=2010.0
    )
    assert manifest["candidate_count"] == 3
    rows = pl.read_parquet(directory / "sources.parquet").sort("release_namespace", "native_id")
    assert rows["epoch_jyear"].to_list() == [2005.0, 2000.0, 2000.0, 2010.0, 2010.0, 2010.0]
    # An MJD read as a Julian year is refused also when nothing is moved.
    moving._frame = moving.lazy().with_columns(epoch=57000.0)
    with pytest.raises(CrossMatchError, match='epoch_unit="mjd"'):
        write_candidate_release(tmp_path / "other", [moving, fixed])


def test_hypotheses_keep_integer_ids_and_refuse_a_null_namespace():
    pairs = pl.DataFrame({"source_id": [1], "candidate_id": [7], "log_weight": [0.0]})
    result = normalize_candidate_hypotheses(
        pl.DataFrame({"source_id": [1, 2]}), pairs, candidate_namespace="targets/v1"
    ).collect()
    assert result.select("source_id", "candidate_id", "probability").rows() == [
        (1, None, 0.5),
        (1, 7, 0.5),
        (2, None, 1.0),
    ]
    # Source "lost" had no row in the result: neither a counterpart nor no-match.
    inventory = pl.DataFrame(
        {"source_id": ["s", "lost", "c"], "release_namespace": ["source/v1", None, "target/v1"]}
    )
    named = pl.DataFrame(
        {
            "source_id": ["s"],
            "candidate_id": ["c"],
            "source_namespace": ["source/v1"],
            "candidate_namespace": ["target/v1"],
            "log_weight": [0.0],
        }
    )
    with pytest.raises(ValueError, match="release_namespace must not be null"):
        normalize_candidate_hypotheses(inventory, named, candidate_namespace="target/v1")
