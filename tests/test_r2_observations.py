"""Round-2 audit: observation identity hashing and release verification."""

from __future__ import annotations

import contextlib
import hashlib
import json

import polars as pl
import pytest

from xmatcher import CatalogueResolver
from xmatcher.releases.observations import (
    _digest,
    namespaced_source_id,
    normalize_photometry,
    normalize_property_evidence,
    source_inventory,
    verify_observation_release,
    write_observation_release,
)

_TEXT_IDS = [
    "17",
    "a:b",
    'quote"back\\slash',
    "tab\tinside",
    "é",
    "中文",
    "sep\u2028\u2029x",
    "emoji\U0001f600",
    "nul\x00inside",
    "é",  # NFD spelling stays distinct from NFC "é"
]
_INT_IDS = [0, -1, 1, 2**53 + 1, 2**63 - 1, -(2**63)]


def _source(frame: pl.DataFrame | pl.LazyFrame, **metadata: object):
    return CatalogueResolver().resolve_source(
        frame,
        {"id_column": "id", "release_namespace": 'ns:"é"\\1', **metadata},
    )


@pytest.mark.parametrize("values", [_TEXT_IDS, _INT_IDS], ids=["text", "int"])
def test_batched_source_ids_equal_the_reference_definition(values) -> None:
    source = _source(pl.DataFrame({"id": values}))
    ids = source_inventory(source).collect(engine="streaming")["source_id"].to_list()
    assert ids == [namespaced_source_id('ns:"é"\\1', value) for value in values]


def test_source_ids_are_pinned() -> None:
    assert namespaced_source_id("ns:1", 9007199254740993) == (
        "xmatch.source.v1:44bab4f0bfee791ab95d148364d85823da0264e38b9c3ea5f8d67536d72cd967"
    )
    assert namespaced_source_id("ns:1", 'é"x') == (
        "xmatch.source.v1:71c576d9b81f1e0eba73a20c86a67411e905a244d94f766db2fe05639e528afa"
    )


def test_unsigned_and_narrow_integer_ids_hash_like_int64() -> None:
    wide = source_inventory(_source(pl.DataFrame({"id": [7, 2**30]}))).collect()
    for dtype in (pl.UInt64, pl.Int32, pl.UInt32):
        narrow = source_inventory(
            _source(pl.DataFrame({"id": pl.Series([7, 2**30], dtype=dtype)}))
        ).collect()
        assert narrow["source_id"].to_list() == wide["source_id"].to_list()


def test_measurement_ids_equal_the_reference_definition() -> None:
    mapping = {"passband": "s:g", "value_column": "g", "unit": "uJy"}
    evidence = {"property": "z", "value_column": "g", "category": "measured", "method": "m"}
    source = _source(
        pl.DataFrame({"id": [3, 1, 2], "g": [1.0, 2.0, None]}),
        photometry=[mapping],
        property_evidence=[evidence],
    )
    photometry = normalize_photometry(source).collect()
    expected = [
        f"xmatch.photometry.v1:{_digest([sid, _digest(mapping)])}"
        for sid in photometry["source_id"]
    ]
    assert photometry["measurement_id"].to_list() == expected
    rows = normalize_property_evidence(source).collect()
    assert rows["evidence_id"].to_list() == [
        f"xmatch.property.evidence.v1:{_digest([sid, _digest(evidence)])}"
        for sid in rows["source_id"]
    ]


def test_identity_is_invariant_to_row_order_and_chunking() -> None:
    n = 5000
    frame = pl.DataFrame({"id": list(range(n)), "g": [float(i) for i in range(n)]})
    mapping = {"passband": "s:g", "value_column": "g", "unit": "Jy"}
    reference = normalize_photometry(_source(frame, photometry=[mapping])).collect()
    chunked = pl.concat([frame.slice(i, 97) for i in range(0, n, 97)], rechunk=False)
    shuffled = chunked.sample(fraction=1.0, shuffle=True, seed=3)
    other = (
        normalize_photometry(_source(shuffled.lazy(), photometry=[mapping]))
        .collect(engine="streaming")
        .sort("native_value")
    )
    assert other.select("source_id", "measurement_id").equals(
        reference.select("source_id", "measurement_id")
    )


def test_release_verification_detects_shard_tampering(tmp_path) -> None:
    source = _source(
        pl.DataFrame({"id": [1, 2, 3], "g": [1.0, 2.0, 3.0]}),
        photometry=[{"passband": "s:g", "value_column": "g", "unit": "Jy"}],
    )
    target = tmp_path / "release"
    manifest = write_observation_release(target, [source], provenance={})
    shard = target / manifest["sources"][0]["photometry_path"]
    original = shard.read_bytes()

    # Reordered rows are other bytes, even with identical content.
    frame = pl.read_parquet(shard)
    frame.reverse().write_parquet(shard)
    with pytest.raises(ValueError, match="checksum"):
        verify_observation_release(target)

    # Dropping a row and recording its new checksum still trips the row count.
    frame.head(2).write_parquet(shard)
    entry = json.loads((target / "manifest.json").read_text())
    entry["sources"][0]["photometry_sha256"] = (
        f"sha256:{hashlib.sha256(shard.read_bytes()).hexdigest()}"
    )
    (target / "manifest.json").write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="count"):
        verify_observation_release(target)

    shard.write_bytes(original)
    (target / "manifest.json").write_text(json.dumps(manifest))
    assert verify_observation_release(target) == manifest


def _count_hashed(monkeypatch) -> list[int]:
    import xmatcher.releases.observations as observations

    hashed: list[int] = []
    original = observations.sha256_hex

    def counting(payloads: pl.Series) -> pl.Series:
        hashed.append(len(payloads))
        return original(payloads)

    monkeypatch.setattr(observations, "sha256_hex", counting)
    return hashed


_BANDS = [{"passband": f"s:{band}", "value_column": band, "unit": "Jy"} for band in "gri"]
_EVIDENCE = [{"property": "z", "value_column": "g", "category": "measured", "method": "m"}]


def test_release_hashes_each_source_id_once(tmp_path, monkeypatch) -> None:
    # Before: the inventory, every photometry mapping and every evidence
    # mapping hashed the source IDs again (5n here, plus 4n record IDs).
    n = 1000
    hashed = _count_hashed(monkeypatch)
    source = _source(
        pl.DataFrame({"id": list(range(n)), **{band: [1.0] * n for band in "gri"}}),
        photometry=_BANDS,
        property_evidence=_EVIDENCE,
    )
    write_observation_release(tmp_path / "release", [source], provenance={})
    assert sum(hashed) == n + n * (len(_BANDS) + len(_EVIDENCE))


def test_photometry_hashes_each_source_id_once(monkeypatch) -> None:
    n = 1000
    hashed = _count_hashed(monkeypatch)
    source = _source(
        pl.DataFrame({"id": list(range(n)), **{band: [1.0] * n for band in "gri"}}),
        photometry=_BANDS,
    )
    rows = normalize_photometry(source).collect(engine="streaming")
    assert rows.height == 3 * n
    assert sum(hashed) == n + 3 * n


def test_text_ids_with_python_whitespace_are_refused() -> None:
    # str.strip whitespace that Unicode does not call a space (\x1c-\x1f)
    # must be refused exactly as namespaced_source_id refuses it.
    for bad in ["\x1cid", "id\x1f", "\u00a0id", " id"]:
        with pytest.raises(ValueError, match="native identifier"):
            namespaced_source_id("ns", bad)
        with pytest.raises(ValueError, match="native identifier"):
            source_inventory(_source(pl.DataFrame({"id": ["ok", bad]}))).collect()


def test_inventory_validation_spills_and_still_finds_repeats(tmp_path, monkeypatch) -> None:
    from xmatcher.releases import release_io
    from xmatcher.releases.observations import validate_source_inventory

    path = tmp_path / "inventory.parquet"
    ids = [f"xmatch.source.v1:{index:064x}" for index in range(5000)]
    pl.DataFrame({"source_id": ids}).write_parquet(path, row_group_size=700)
    original = release_io.DistinctKeys.__init__

    def small(self, parent, *, bucket_rows=1 << 21, fanout=64):
        original(self, parent, bucket_rows=600, fanout=4)

    monkeypatch.setattr(release_io.DistinctKeys, "__init__", small)
    validate_source_inventory(path)
    pl.DataFrame({"source_id": [*ids, ids[1234]]}).write_parquet(path, row_group_size=700)
    with pytest.raises(ValueError, match="duplicate"):
        validate_source_inventory(path)
    pl.DataFrame({"source_id": [*ids, None]}).write_parquet(path)
    with pytest.raises(ValueError, match="null"):
        validate_source_inventory(path)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["inventory.parquet"]


def _sealed(target, edit_manifest=None) -> None:
    """Re-record every hash, count and the identity after an edit."""
    from xmatcher.releases.observations import OBSERVATION_RELEASE_SCHEMA_VERSION, _identity
    from xmatcher.releases.release_io import content_id, file_sha256, table_digest

    manifest = json.loads((target / "manifest.json").read_text())
    for entry in manifest["sources"]:
        for kind in ("inventory", "photometry", "evidence"):
            shard = target / entry[f"{kind}_path"]
            entry[f"{kind}_sha256"] = file_sha256(shard)
            entry[f"{kind}_content"] = table_digest(shard)
            entry[f"{kind}_count"] = pl.read_parquet(shard).height
        entry["source_count"] = entry["inventory_count"]
    if edit_manifest is not None:
        edit_manifest(manifest)
    with contextlib.suppress(AttributeError, KeyError, TypeError):
        manifest["release_id"] = content_id(OBSERVATION_RELEASE_SCHEMA_VERSION, _identity(manifest))
    (target / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def two_source_release(tmp_path):
    frame = pl.DataFrame(
        {"id": [3, 1, 2], "ra": [1.0, 2.0, None], "dec": [0.0] * 3, "g": [1.0] * 3}
    )
    columns = {"ra_column": "ra", "dec_column": "dec"}
    sources = [
        _source(frame, photometry=_BANDS[:1], property_evidence=_EVIDENCE, **columns),
        _source(frame, **{**columns, "release_namespace": "ns:2"}),
    ]
    target = tmp_path / "release"
    write_observation_release(target, sources, provenance={})
    _sealed(target)
    assert verify_observation_release(target)["sources"][1]["release_namespace"] == "ns:2"
    return target


@pytest.mark.parametrize(
    ("kind", "edit", "message"),
    [
        ("inventory", lambda t: pl.concat([t, t.head(1)]), "duplicate native identity"),
        ("inventory", lambda t: t.with_columns(source_id=pl.lit(None, pl.String)), "null native"),
        ("inventory", lambda t: t.with_columns(native_id=pl.lit(None, pl.String)), "native ID"),
        ("inventory", lambda t: t.with_columns(dec_deg=200.0), "impossible coordinates"),
        ("inventory", lambda t: t.with_columns(ra_deg=float("inf")), "impossible coordinates"),
        ("inventory", lambda t: t.with_columns(release_namespace=pl.lit("z")), "another release"),
        ("inventory", lambda t: t.drop("native"), "must have the columns"),
        ("inventory", lambda t: t.with_columns(extra=1), "must have the columns"),
        ("photometry", lambda t: t.with_columns(source_id=pl.lit("nope")), "unknown sources"),
        ("photometry", lambda t: t.head(2), "one photometry row per source and mapping"),
        ("photometry", lambda t: pl.concat([t.head(2), t.head(1)]), "duplicate measurement_id"),
        ("photometry", lambda t: t.select("source_id"), "must have the columns"),
        (
            "evidence",
            lambda t: t.with_columns(evidence_id=pl.lit(None, pl.String)),
            "null evidence",
        ),
        ("evidence", lambda t: t.with_columns(release_namespace=pl.lit("z")), "another release"),
    ],
)
def test_observation_verification_rejects_invalid_tables(two_source_release, kind, edit, message):
    from xmatcher.releases.release_io import ReleaseError

    path = two_source_release / "source-0000" / f"{kind}.parquet"
    edit(pl.read_parquet(path)).write_parquet(path)
    _sealed(two_source_release)
    with pytest.raises(ReleaseError, match=message):
        verify_observation_release(two_source_release)


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m.update(sources=None),
        lambda m: m["sources"].__setitem__(0, None),
        lambda m: m["sources"][0].pop("inventory_path"),
        lambda m: m["sources"][0].update(inventory_path=None),
        lambda m: m["sources"][0].update(name="file.parquet"),
        lambda m: m["sources"][0].update(photometry=None),
        lambda m: m["sources"][0].update(photometry=[]),
        lambda m: m["sources"][0].update(release_namespace=1),
        lambda m: m["sources"][0].update(source_count=2),
        lambda m: m["sources"][1].update(release_namespace=m["sources"][0]["release_namespace"]),
        lambda m: m["sources"].reverse(),
        lambda m: m.pop("provenance"),
    ],
)
def test_observation_verification_names_a_malformed_manifest(two_source_release, edit):
    from xmatcher.releases.release_io import ReleaseError

    _sealed(two_source_release, edit)
    with pytest.raises(ReleaseError):
        verify_observation_release(two_source_release)


def test_observation_inventory_keeps_missing_and_refuses_impossible_positions(tmp_path) -> None:
    frame = pl.DataFrame({"id": [1, 2, 3], "ra": [1.0, float("nan"), None], "dec": [0.0, 1.0, 2.0]})
    source = _source(frame, ra_column="ra", dec_column="dec")
    manifest = write_observation_release(tmp_path / "release", [source], provenance={})
    inventory = pl.read_parquet(tmp_path / "release" / manifest["sources"][0]["inventory_path"])
    assert inventory["ra_deg"].to_list() == [1.0, None, None]
    assert inventory["native"].struct.field("ra").is_nan().to_list() == [False, True, None]
    source = _source(frame.with_columns(dec=91.0), ra_column="ra", dec_column="dec")
    with pytest.raises(ValueError, match="3 sources with impossible coordinates"):
        write_observation_release(tmp_path / "other", [source], provenance={})
    assert not (tmp_path / "other").exists()


def test_verification_leaves_a_read_only_release_alone(two_source_release, monkeypatch) -> None:
    from xmatcher.releases import release_io

    original = release_io.DistinctKeys.__init__

    def spill(self, parent, *, bucket_rows=1 << 21, fanout=64):
        assert not parent.is_relative_to(two_source_release)
        original(self, parent, bucket_rows=1, fanout=2)

    monkeypatch.setattr(release_io.DistinctKeys, "__init__", spill)
    verify_observation_release(two_source_release)


def test_verification_counts_the_rows_of_each_source(tmp_path) -> None:
    from xmatcher.releases.release_io import ReleaseError

    frame = pl.DataFrame({"id": [1, 2], "g": [1.0, 2.0], "r": [3.0, 4.0]})
    target = tmp_path / "release"
    write_observation_release(target, [_source(frame, photometry=_BANDS[:2])], provenance={})
    path = target / "source-0000" / "photometry.parquet"
    rows = pl.read_parquet(path)
    # Three rows of one source and one of the other: the total and the IDs fit.
    moved = [rows["source_id"][0]] * 3 + [rows["source_id"][1]]
    rows.with_columns(source_id=pl.Series(moved)).write_parquet(path)
    _sealed(target)
    with pytest.raises(ReleaseError, match="one photometry row per source and mapping"):
        verify_observation_release(target)


def test_release_path_with_brackets_is_not_a_pattern(tmp_path) -> None:
    source = _source(
        pl.DataFrame({"id": [1], "g": [1.0]}), photometry=_BANDS[:1], property_evidence=_EVIDENCE
    )
    target = tmp_path / "field[1]" / "release"
    manifest = write_observation_release(target, [source], provenance={})
    assert verify_observation_release(target) == manifest


def test_optional_text_settings_are_recorded_as_text(tmp_path) -> None:
    """``method: 5`` made an integer column, which verification refused."""
    source = _source(
        pl.DataFrame({"id": [1], "g": [1.0]}),
        photometry=[{**_BANDS[0], "method": 5}],
        property_evidence=[{**_EVIDENCE[0], "reference_frame": 1, "doppler_convention": 2}],
    )
    target = tmp_path / "release"
    manifest = write_observation_release(target, [source], provenance={})
    assert verify_observation_release(target) == manifest
    assert normalize_photometry(source).collect()["measurement_method"].to_list() == ["5"]


def test_release_refuses_epochs_that_are_no_julian_years(tmp_path) -> None:
    from xmatcher.exceptions import CrossMatchError

    frame = pl.DataFrame({"id": [1, 2, 3], "epoch": [57000.0, None, 57001.0]})
    source = _source(frame, epoch_column="epoch")
    with pytest.raises(CrossMatchError, match='2 epochs outside .* epoch_unit="mjd"'):
        write_observation_release(tmp_path / "release", [source], provenance={})
    source.epoch_unit = "mjd"
    write_observation_release(tmp_path / "release", [source], provenance={})
    epochs = pl.read_parquet(tmp_path / "release/source-0000/inventory.parquet")["epoch_jyear"]
    assert epochs.to_list() == [
        pytest.approx(2014.937, abs=1e-3),
        None,
        pytest.approx(2014.94, abs=1e-3),
    ]


def test_mappings_that_mean_the_same_give_the_same_release(tmp_path) -> None:
    """``limit_sigma: 5`` or ``5.0``, a field unset or ``None``: one release identity."""
    frame = pl.DataFrame({"id": [1], "g": [1.0]})
    same = (
        {**_BANDS[0], "limit_sigma": 5, "missing_values": [-99]},
        {**_BANDS[0], "limit_sigma": 5.0, "missing_values": [-99.0], "method": None},
    )
    manifests = [
        write_observation_release(
            tmp_path / f"release-{index}", [_source(frame, photometry=[mapping])], provenance={}
        )
        for index, mapping in enumerate(same)
    ]
    assert manifests[0]["release_id"] == manifests[1]["release_id"]
    assert manifests[0]["sources"][0]["photometry"] == manifests[1]["sources"][0]["photometry"]


def test_nested_evidence_is_valid_json(tmp_path) -> None:
    import datetime as dt

    frame = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "samples": [[0.5, float("nan")], [float("inf")], None],
            "nights": [[dt.date(2026, 1, 2)], [], None],
        }
    )
    evidence = [{**_EVIDENCE[0], "value_column": name} for name in ("samples", "nights")]
    values = normalize_property_evidence(_source(frame, property_evidence=evidence)).collect()

    def refuse(name: str) -> None:
        raise ValueError(f"{name} is not JSON")

    decoded = [
        value and json.loads(value, parse_constant=refuse) for value in values["native_value"]
    ]
    assert decoded == [[0.5, None], [None], None, ["2026-01-02"], [], None]


def test_releases_are_written_and_read_under_the_home_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    source = _source(pl.DataFrame({"id": [1], "g": [1.0]}), photometry=_BANDS[:1])
    manifest = write_observation_release("~/release", [source], provenance={})
    assert (tmp_path / "release" / "manifest.json").is_file()
    assert not (tmp_path / "~").exists()
    assert verify_observation_release("~/release") == manifest
