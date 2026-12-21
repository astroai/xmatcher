"""Shared release publication: strict digests, locks, and content identity."""

from __future__ import annotations

import fcntl
import json
import os

import polars as pl
import pytest

from xmatcher.release_io import content_id, file_sha256, is_sha256_hex, publish_directory
from xmatcher.sources import CatalogueSource

_HEX = "0123456789abcdef" * 4


@pytest.mark.parametrize(
    ("text", "valid"),
    [
        (_HEX, True),
        (_HEX.upper(), False),
        (_HEX[:-2] + "_a", False),
        (" " + _HEX[1:], False),
        (_HEX[:-1] + "\n", False),
        (_HEX + "0", False),
        ("+" + _HEX[1:], False),
        (None, False),
    ],
)
def test_sha256_hex_is_strict(text, valid):
    assert is_sha256_hex(text) is valid


@pytest.mark.parametrize("bad", [_HEX[:-3] + "a_a", _HEX.upper(), " " + _HEX[1:]])
def test_association_digests_reject_non_hex_spellings(bad):
    from xmatcher.association import (
        ASSOCIATION_RELEASE_SCHEMA_VERSION,
        _content_id,
        _sha256,
    )

    assert _sha256(f"sha256:{_HEX}", "digest") == f"sha256:{_HEX}"
    with pytest.raises(ValueError, match="hexadecimal"):
        _sha256(f"sha256:{bad}", "digest")
    with pytest.raises(ValueError, match="must identify"):
        _content_id(
            f"{ASSOCIATION_RELEASE_SCHEMA_VERSION}:{bad}", ASSOCIATION_RELEASE_SCHEMA_VERSION, "id"
        )


def test_publish_directory_publishes_atomically_and_removes_its_lock(tmp_path):
    target = tmp_path / "release"
    with publish_directory(target, what="test release") as temporary:
        assert temporary.parent == tmp_path and temporary.name.startswith(".release.tmp-")
        (temporary / "payload").write_text("x")
        assert (tmp_path / ".release.lock").exists()
        assert not target.exists()
    assert (target / "payload").read_text() == "x"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["release"]
    with (
        pytest.raises(FileExistsError, match="test release path already exists"),
        publish_directory(target, what="test release"),
    ):
        pass


def test_publish_directory_failure_publishes_nothing(tmp_path):
    target = tmp_path / "release"
    with (
        pytest.raises(RuntimeError, match="boom"),
        publish_directory(target, what="test release") as temporary,
    ):
        (temporary / "payload").write_text("x")
        raise RuntimeError("boom")
    assert list(tmp_path.iterdir()) == []


def test_publish_directory_refuses_a_concurrent_writer(tmp_path):
    lock = tmp_path / ".release.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            pytest.raises(FileExistsError, match="another writer"),
            publish_directory(tmp_path / "release", what="test release"),
        ):
            pass
    finally:
        os.close(descriptor)
    assert not (tmp_path / "release").exists()


def test_publish_directory_recovers_from_a_crashed_writer(tmp_path):
    # A crashed writer leaves its lock file (no longer locked) and its
    # temporary directory behind; neither blocks the next writer.
    (tmp_path / ".release.lock").write_text("")
    crashed = tmp_path / ".release.tmp-0123456789abcdef"
    crashed.mkdir()
    (crashed / "partial").write_text("x")
    unrelated = tmp_path / ".release.tmp-keep"
    unrelated.mkdir()
    with publish_directory(tmp_path / "release", what="test release") as temporary:
        (temporary / "payload").write_text("y")
    assert not crashed.exists()
    assert unrelated.exists()
    assert (tmp_path / "release" / "payload").read_text() == "y"
    assert not (tmp_path / ".release.lock").exists()


def _observation_source() -> CatalogueSource:
    return CatalogueSource(
        name="pilot",
        is_local=True,
        id_column="id",
        ra_column="ra",
        dec_column="dec",
        release_namespace="pilot:dr1",
        _frame=pl.DataFrame(
            {"id": [1, 2], "ra": [1.0, 2.0], "dec": [0.0, 0.0], "g": [1.0, 2.0]}
        ).lazy(),
        photometry=[{"passband": "g", "value_column": "g", "unit": "Jy"}],
    )


def test_observation_release_identity_is_derived_from_content(tmp_path):
    from xmatcher.observations import (
        OBSERVATION_RELEASE_SCHEMA_VERSION,
        verify_observation_release,
        write_observation_release,
    )

    provenance = {"software_version": "test"}
    first = write_observation_release(
        tmp_path / "a", [_observation_source()], provenance=provenance
    )
    second = write_observation_release(
        tmp_path / "b", [_observation_source()], provenance=provenance
    )
    other = write_observation_release(
        tmp_path / "c", [_observation_source()], provenance={"software_version": "other"}
    )
    identity = {key: value for key, value in first.items() if key != "release_id"}
    assert first["release_id"] == content_id(OBSERVATION_RELEASE_SCHEMA_VERSION, identity)
    assert first["release_id"].startswith(f"{OBSERVATION_RELEASE_SCHEMA_VERSION}:")
    assert second["release_id"] == first["release_id"]
    assert other["release_id"] != first["release_id"]
    assert verify_observation_release(tmp_path / "a") == first


def test_observation_release_detects_rerecorded_checksums(tmp_path):
    from xmatcher.observations import verify_observation_release, write_observation_release

    target = tmp_path / "release"
    manifest = write_observation_release(target, [_observation_source()], provenance={})
    shard = target / manifest["sources"][0]["photometry_path"]
    # Same rows, other order: a different payload with the same row count.
    pl.read_parquet(shard).reverse().write_parquet(shard)
    edited = json.loads((target / "manifest.json").read_text())
    edited["sources"][0]["photometry_sha256"] = file_sha256(shard)
    (target / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="identity"):
        verify_observation_release(target)

    edited["release_id"] = "anything"
    (target / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="identity"):
        verify_observation_release(target)
    edited["extra"] = 1
    (target / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="fields"):
        verify_observation_release(target)
