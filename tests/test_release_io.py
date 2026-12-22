"""Shared release publication: strict digests, locks, and content identity."""

from __future__ import annotations

import fcntl
import json
import os
from typing import Any

import polars as pl
import pytest

from xmatcher.releases.release_io import content_id, file_sha256, is_sha256_hex, publish_directory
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
    from xmatcher.releases.association import (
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


@pytest.mark.parametrize(("umask", "mode"), [(0o022, 0o755), (0o027, 0o750), (0o077, 0o700)])
def test_published_directory_has_the_permissions_of_the_umask(tmp_path, umask, mode):
    previous = os.umask(umask)
    try:
        with publish_directory(tmp_path / "release", what="test release") as temporary:
            assert temporary.stat().st_mode & 0o777 == 0o700
            (temporary / "shard").mkdir()
    finally:
        os.umask(previous)
    assert (tmp_path / "release").stat().st_mode & 0o777 == mode
    assert (tmp_path / "release" / "shard").stat().st_mode & 0o777 == mode


def test_every_published_file_is_flushed_before_the_rename(tmp_path, monkeypatch):
    from xmatcher.releases import release_io

    flushed = []
    monkeypatch.setattr(release_io, "_fsync", lambda path: flushed.append((path, path.exists())))
    with publish_directory(tmp_path / "release", what="test release") as temporary:
        (temporary / "shard").mkdir()
        (temporary / "shard" / "table.parquet").write_text("x")
        (temporary / "manifest.json").write_text("{}")
    built = {path.relative_to(temporary).as_posix() for path, _ in flushed[:-1]}
    assert built == {".", "shard", "shard/table.parquet", "manifest.json"}
    assert all(exists for _, exists in flushed)
    assert flushed[-1][0] == tmp_path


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
    from xmatcher.releases.observations import (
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
    identity = json.loads(json.dumps(first))
    del identity["release_id"]
    for kind in ("inventory", "photometry", "evidence"):
        del identity["sources"][0][f"{kind}_sha256"]
    assert first["release_id"] == content_id(OBSERVATION_RELEASE_SCHEMA_VERSION, identity)
    assert first["release_id"].startswith(f"{OBSERVATION_RELEASE_SCHEMA_VERSION}:")
    assert second["release_id"] == first["release_id"]
    renamed = _observation_source()
    renamed.name = "another-file-name"
    third = write_observation_release(tmp_path / "d", [renamed], provenance=provenance)
    assert third["release_id"] == first["release_id"]
    assert other["release_id"] != first["release_id"]
    assert verify_observation_release(tmp_path / "a") == first


def test_observation_release_detects_rerecorded_checksums(tmp_path):
    from xmatcher.releases.observations import verify_observation_release, write_observation_release
    from xmatcher.releases.release_io import table_digest

    target = tmp_path / "release"
    manifest = write_observation_release(target, [_observation_source()], provenance={})
    shard = target / manifest["sources"][0]["photometry_path"]
    # Same rows, other order: a different payload with the same row count.
    pl.read_parquet(shard).reverse().write_parquet(shard)
    edited = json.loads((target / "manifest.json").read_text())
    edited["sources"][0]["photometry_sha256"] = file_sha256(shard)
    (target / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="content digest mismatch"):
        verify_observation_release(target)
    edited["sources"][0]["photometry_content"] = table_digest(shard)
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


@pytest.mark.parametrize(("bucket_rows", "fanout"), [(1 << 21, 64), (40, 4), (5, 2)])
@pytest.mark.parametrize("repeat", [None, "k517", "k3"])
def test_distinct_keys_find_a_repeat_held_or_spilled(tmp_path, bucket_rows, fanout, repeat):
    from xmatcher.releases.release_io import DistinctKeys

    with DistinctKeys(tmp_path, bucket_rows=bucket_rows, fanout=fanout) as keys:
        for start in range(0, 1000, 100):
            names = [f"k{index}" for index in range(start, start + 100)]
            keys.add(pl.DataFrame({"release": ["r"] * 100, "member": names}))
        if repeat is not None:
            keys.add(pl.DataFrame({"release": ["r"], "member": [repeat]}))
        # The same member under another release is another key.
        keys.add(pl.DataFrame({"release": ["s"], "member": ["k5"]}))
        assert keys.repeated() is (repeat is not None)
    assert list(tmp_path.iterdir()) == []


def test_distinct_keys_end_on_one_key_repeated_beyond_the_bucket(tmp_path):
    from xmatcher.releases.release_io import DistinctKeys

    with DistinctKeys(tmp_path, bucket_rows=3, fanout=2) as keys:
        for _ in range(20):
            keys.add(pl.DataFrame({"member": ["same"]}))
        assert keys.repeated()
    assert list(tmp_path.iterdir()) == []


def test_json_text_spells_identifiers_like_json_dumps():
    from xmatcher.releases.release_io import json_text

    values = ["abc", 'q"x', "x\\y", "é", "中文", "tab\tid", "a b", "~!", "e\U0001f600", "nul\x00"]
    assert json_text(pl.Series(values), "id").to_list() == [json.dumps(v) for v in values]
    # str.strip whitespace, including the separators Unicode does not call spaces.
    for bad in ["", " a", "a ", "\x1ca", "a\x1f", "\u00a0a", "a\u3000", "\u2028a"]:
        with pytest.raises(ValueError, match="id must be a non-empty string"):
            json_text(pl.Series(["fine", bad]), "id")
    with pytest.raises(ValueError, match="id must be"):
        json_text(pl.Series(["fine", None]), "id")


def test_sha256_hex_hashes_utf8_bytes():
    import hashlib

    from xmatcher.releases.release_io import sha256_hex

    values = ["", "a", "é", '["x","y"]']
    assert sha256_hex(pl.Series(values)).to_list() == [
        hashlib.sha256(value.encode()).hexdigest() for value in values
    ]


def test_release_modules_live_only_in_their_subpackage():
    import importlib

    import xmatcher

    for module, name in (
        ("observations", "write_observation_release"),
        ("candidates", "write_candidate_release"),
        ("association", "write_association_release"),
        ("release_io", "publish_directory"),
    ):
        assert hasattr(importlib.import_module(f"xmatcher.releases.{module}"), name)
        assert name not in xmatcher.__all__ and not hasattr(xmatcher, name)
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(f"xmatcher.{module}")


def test_release_failures_are_crossmatch_errors(tmp_path):
    from xmatcher.exceptions import CrossMatchError, OptionError
    from xmatcher.releases.association import AssociationComponentMember
    from xmatcher.releases.candidates import verify_candidate_release, write_candidate_release
    from xmatcher.releases.observations import source_inventory, write_observation_release
    from xmatcher.releases.release_io import ReleaseError, ReleaseExistsError

    source = _observation_source()
    write_observation_release(tmp_path / "taken", [source], provenance={})
    with pytest.raises(ReleaseExistsError) as exists:
        write_observation_release(tmp_path / "taken", [source], provenance={})
    assert isinstance(exists.value, CrossMatchError)
    with pytest.raises(OptionError, match="radius_arcsec"):
        write_candidate_release(tmp_path / "new", [source], radius_arcsec=-1.0)
    with pytest.raises(ReleaseError, match="unsupported candidate release"):
        verify_candidate_release(tmp_path / "taken")
    with pytest.raises(ReleaseError, match="member_id"):
        AssociationComponentMember("release", "")
    # Raised inside the Polars plan that hashes the IDs.
    blank = _observation_source()
    blank._frame = pl.LazyFrame({"id": ["a", " "], "ra": [1.0, 2.0], "dec": [0.0, 0.0]})
    with pytest.raises(CrossMatchError, match="native identifier"):
        source_inventory(blank).collect(engine="streaming")
    # A dated row that cannot be moved to the target epoch fails in the match.
    blank._frame = pl.LazyFrame({"id": [1], "ra": [1.0], "dec": [0.0]})
    blank.epoch, blank.release_namespace = 2000.0, "pilot:dr2"
    with pytest.raises(CrossMatchError, match="proper motion"):
        write_candidate_release(tmp_path / "new", [source, blank], target_epoch=2016.0)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["taken"]


def test_release_metadata_is_checked_before_any_work(tmp_path, monkeypatch):
    import datetime

    from xmatcher.exceptions import OptionError
    from xmatcher.releases import candidates, observations

    def no_work(*args, **kwargs):
        pytest.fail("the release was started")

    monkeypatch.setattr(observations, "publish_directory", no_work)
    monkeypatch.setattr(candidates, "publish_directory", no_work)
    source, dated = _observation_source(), _observation_source()
    dated.release_namespace = "pilot:dr2"
    dated.release_metadata = {"retrieved": datetime.date(2026, 1, 1)}
    for provenance in ({"retrieved": datetime.date(2026, 1, 1)}, {"snr": float("nan")}):
        with pytest.raises(OptionError, match="provenance must hold only JSON values"):
            observations.write_observation_release(tmp_path / "o", [source], provenance=provenance)
        with pytest.raises(OptionError, match="provenance must hold only JSON values"):
            candidates.write_candidate_release(tmp_path / "c", [source], provenance=provenance)
    with pytest.raises(OptionError, match="metadata of source 'pilot:dr2' must hold only JSON"):
        observations.write_observation_release(tmp_path / "o", [source, dated], provenance={})
    dated.release_metadata = {}
    dated.photometry = [{"passband": "g", "value_column": "absent", "unit": "Jy"}]
    with pytest.raises(ValueError, match="absent"):
        observations.write_observation_release(tmp_path / "o", [source, dated], provenance={})
    with pytest.raises(ValueError, match="release_namespace must occur once"):
        observations.write_observation_release(tmp_path / "o", [source, source], provenance={})


def test_release_identity_does_not_depend_on_int_or_float_spelling(tmp_path):
    from xmatcher.releases.candidates import write_candidate_release
    from xmatcher.releases.observations import write_observation_release

    ids = set()
    for index, (radius, epoch) in enumerate([(3, 2016), (3.0, 2016.0)]):
        sources = [_observation_source(), _observation_source()]
        sources[1].release_namespace = "pilot:dr2"
        for source in sources:
            source.epoch = epoch
        candidates = write_candidate_release(
            tmp_path / f"c{index}", sources, radius_arcsec=radius, target_epoch=epoch
        )
        observations = write_observation_release(tmp_path / f"o{index}", sources, provenance={})
        ids.add((candidates["release_id"], observations["release_id"]))
    assert len(ids) == 1


def _mixed_table(rows: int) -> pl.DataFrame:
    """Every column type a release can record, with nulls, NaN and -0.0."""
    import datetime

    i = pl.col("i")
    values = pl.DataFrame({"i": range(rows)}).with_columns(
        half=pl.when(i % 5 == 0).then(float("nan")).when(i % 5 == 1).then(-0.0).otherwise(i / 2),
        text=pl.when(i % 7 == 0).then(None).otherwise(pl.format("é{}", i)),
    )
    return values.with_columns(
        small=(i % 100).cast(pl.UInt8),
        single=pl.when(i % 3 == 0).then(None).otherwise(pl.col("half")).cast(pl.Float32),
        flag=pl.when(i % 4 == 0).then(None).otherwise(i % 2 == 0),
        raw=pl.col("text").cast(pl.Binary),
        day=pl.lit(datetime.date(2020, 1, 1)) + pl.duration(days=i % 100),
        at=(pl.lit(datetime.datetime(2020, 1, 1)) + pl.duration(seconds=i)).dt.replace_time_zone(
            "UTC"
        ),
        clock=pl.time(i % 24, 3, 4),
        span=pl.duration(milliseconds=i),
        price=pl.when(i % 6 == 0).then(None).otherwise((i * -3).cast(pl.Decimal(20, 3))),
        kind=(i % 9).cast(pl.String).cast(pl.Categorical),
        items=pl.when(i % 8 == 0).then(None).otherwise(pl.concat_list("text", "text")),
        pair=pl.concat_list("half", "half").cast(pl.Array(pl.Float64, 2)),
        native=pl.when(i % 10 == 0).then(None).otherwise(pl.struct("i", "text", "half")),
        nothing=pl.lit(None),
    )


def _reference_digest(frame: pl.DataFrame) -> str:
    """docs/releases.md's definition, in plain Python."""
    import hashlib
    import struct

    formats: dict[Any, tuple[str, str]] = {
        pl.Int64: ("int64", "<q"),
        pl.UInt8: ("uint8", "<B"),
        pl.Float64: ("float64", "<d"),
        pl.Float32: ("float32", "<f"),
    }

    def spell(dtype):
        if isinstance(dtype, pl.Struct):
            return ["struct", [[field.name, spell(field.dtype)] for field in dtype.fields]]
        if isinstance(dtype, pl.List):
            return ["list", spell(dtype.inner)]
        return "string" if dtype == pl.String else formats[dtype][0]

    def encode(values, dtype) -> bytes:
        out = bytes(value is not None for value in values)
        if isinstance(dtype, pl.Struct):
            for field in dtype.fields:
                column = [None if value is None else value[field.name] for value in values]
                out += encode(column, field.dtype)
        elif isinstance(dtype, pl.List):
            lists = [value or [] for value in values]
            out += b"".join(struct.pack("<q", len(value)) for value in lists)
            out += encode([item for value in lists for item in value], dtype.inner)
        elif dtype == pl.String:
            texts = [(value or "").encode() for value in values]
            out += b"".join(struct.pack("<q", len(text)) for text in texts) + b"".join(texts)
        else:
            _, code = formats[dtype]
            for value in values:
                number = float("nan") if value != value else (value or 0)
                out += struct.pack(code, number)
        return out

    header = ["xmatch.table.v1", frame.height, [[k, spell(v)] for k, v in frame.schema.items()]]
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode())
    for start in range(0, frame.height, 65536):
        for column in frame.slice(start, 65536):
            digest.update(encode(column.to_list(), column.dtype))
    return f"xmatch.table.v1:{digest.hexdigest()}"


@pytest.mark.parametrize("rows", [0, 23, 65536 + 11])
def test_table_digest_follows_its_documented_definition(tmp_path, rows):
    from xmatcher.releases.release_io import table_digest

    frame = _mixed_table(rows).select("i", "half", "small", "single", "text", "items", "native")
    frame.write_parquet(tmp_path / "table.parquet", row_group_size=20_000)
    assert table_digest(tmp_path / "table.parquet") == _reference_digest(frame)


def test_table_digest_ignores_the_writer_but_no_value(tmp_path):
    import pyarrow.parquet as pq

    from xmatcher.releases.release_io import table_digest

    frame, path = _mixed_table(1000), tmp_path / "table.parquet"
    frame.write_parquet(path)
    # Pinned: a new digest of the same table changes every release_id.
    expected = "xmatch.table.v1:7f331eaa129a93d426578c6bdb07768babd1632d0468ec4a84d9e7a3b7381298"
    assert table_digest(path) == expected
    for options in ({"row_group_size": 77, "compression": "snappy"}, {"statistics": False}):
        frame.write_parquet(tmp_path / "other.parquet", **options)
        assert table_digest(tmp_path / "other.parquet") == expected
    pq.write_table(pq.read_table(path), tmp_path / "other.parquet", row_group_size=333)
    assert table_digest(tmp_path / "other.parquet") == expected

    changed = {table_digest(path, omit=("text",)), expected}
    for name in frame.columns[:-1]:  # "nothing" holds only nulls
        frame.with_columns(pl.col(name).reverse()).write_parquet(tmp_path / "other.parquet")
        changed.add(table_digest(tmp_path / "other.parquet"))
    frame.rename({"i": "j"}).write_parquet(tmp_path / "other.parquet")
    changed.add(table_digest(tmp_path / "other.parquet"))
    frame.with_columns(pl.col("i").cast(pl.Int32)).write_parquet(tmp_path / "other.parquet")
    changed.add(table_digest(tmp_path / "other.parquet"))
    assert len(changed) == len(frame.columns) + 3


def test_empty_tables_with_other_columns_have_other_digests(tmp_path):
    from xmatcher.releases.release_io import table_digest

    digests = set()
    for index, schema in enumerate(({"a": pl.String}, {"b": pl.String}, {"a": pl.Int64})):
        pl.DataFrame(schema=schema).write_parquet(tmp_path / f"{index}.parquet")
        digests.add(table_digest(tmp_path / f"{index}.parquet"))
    assert len(digests) == 3
