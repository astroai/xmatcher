"""Golden identities of observation, candidate and association releases.

Releases are content addressed: a refactor or a faster implementation must
reproduce every record ID, component ID, file checksum and release ID. The
JSON Lines releases (association, component, equivalence, delta) are pinned
byte for byte. Parquet releases are pinned by the content digest of each table
and the release ID built from them, which no Polars version or platform changes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import polars as pl
import pytest

from xmatcher import CatalogueResolver
from xmatcher.releases.association import (
    AssociationComponentMember,
    AssociationDecision,
    AssociationMemberEquivalence,
    AssociationProvenance,
    AssociationRecord,
    ScoreSemantics,
    construct_association_components,
    construct_association_components_from_edge_shards,
    write_association_component_delta_release,
    write_association_component_release,
    write_association_member_equivalence_release,
    write_association_release,
)
from xmatcher.releases.candidates import write_candidate_release
from xmatcher.releases.observations import write_observation_release
from xmatcher.sources import CatalogueSource

# --- observation release ---------------------------------------------------------------


def _observation_sources() -> list[CatalogueSource]:
    resolver = CatalogueResolver()
    first = resolver.resolve_source(
        pl.DataFrame(
            {
                "id": [30, 1, 2, 10, 2**62],
                "ra": [10.0, 359.5, 0.25, 180.0, 45.0],
                "dec": [-5.0, 0.0, 89.0, -30.0, 12.5],
                "epoch": [2016.0, 2016.0, 2015.5, None, 2000.0],
                "g": [1.5, -0.2, None, float("nan"), 3.0],
                "g_err": [0.1, 0.2, 0.3, 0.1, -1.0],
                "r": [20.0, 21.5, 99.0, 18.25, None],
                "r_err": [0.05, 0.1, 0.2, 0.0, None],
                "z_flux": [12.0, -3.0, 4.0, 5.0, 6.0],
                "z_ivar": [4.0, 0.0, 1.0, -1.0, None],
                "flags": ["AAU", "AUA", "UAA", "XAA", "AAA"],
                "quality": ["ok", "ok", "edge", None, "ok"],
                "mjd": [57000.5, 57001.5, None, 57003.5, 57004.5],
                "spec_z": [0.31, None, 1.5, 0.0, 2.25],
                "posterior": [[0.1, 0.2], [0.3], [], None, [0.5, 0.5]],
            }
        ),
        {
            "id_column": "id",
            "ra_column": "ra",
            "dec_column": "dec",
            "epoch_column": "epoch",
            "release_namespace": "pin:optical:dr1",
            "release_metadata": {"citation": "pinned fixture"},
            "photometry": [
                {
                    "passband": "pin:g",
                    "value_column": "g",
                    "error_column": "g_err",
                    "unit": "uJy",
                    "method": "psf",
                    "quality_column": "quality",
                },
                {
                    "passband": "pin:r",
                    "value_column": "r",
                    "error_column": "r_err",
                    "unit": "ABmag",
                    "missing_values": [99],
                    "status_column": "flags",
                    "status_char_index": 1,
                    "status_values": {"A": "measured", "U": "upper_limit"},
                    "observation_time_column": "mjd",
                    "time_format": "mjd",
                    "time_scale": "tdb",
                },
                {
                    "passband": "pin:z",
                    "value_column": "z_flux",
                    "error_column": "z_ivar",
                    "error_kind": "inverse_variance",
                    "unit": "DN",
                    "flux_scale_jy": 1e-9,
                    "calibration_id": "pin:z:zp",
                    "limit_sigma": 5.0,
                    "limit_confidence": 0.95,
                    "limit_convention": "flux",
                },
            ],
            "property_evidence": [
                {
                    "property": "redshift.spec",
                    "value_column": "spec_z",
                    "unit": "dimensionless",
                    "category": "inferred_spectroscopy",
                    "method": "pin:z:v1",
                },
                {
                    "property": "redshift.posterior",
                    "value_column": "posterior",
                    "category": "prediction",
                    "method": "pin:photoz",
                    "model_id": "pin:model:1",
                    "input_features": ["g", "r"],
                },
            ],
        },
    )
    second = resolver.resolve_source(
        pl.DataFrame(
            {
                "name": ["b-1", 'q"x\\y', "é", "中文", "tab\tid"],
                "ra": [1.0, 2.0, 3.0, 4.0, 5.0],
                "dec": [0.5, 0.5, 0.5, 0.5, 0.5],
                "flux": [1.0, 2.0, None, 4.0, 5.0],
            }
        ),
        {
            "id_column": "name",
            "ra_column": "ra",
            "dec_column": "dec",
            "epoch": 2000.0,
            "release_namespace": "pin:radio:é",
            "photometry": [{"passband": "pin:1.4GHz", "value_column": "flux", "unit": "nanomaggy"}],
        },
    )
    return [first, second]


_OBSERVATION_FIRST_IDS = {
    "source_ids": "xmatch.source.v1:"
    "0bb48df79d4c5fd50a992340baf40689c7bcab752bd3d3cb8cbfd96003c6c501",
    "measurement_ids": "xmatch.photometry.v1:"
    "007628def994f55b58721cfd946d4210addb587f1f00d28cd906e50ec8775f9f",
    "evidence_ids": "xmatch.property.evidence.v1:"
    "e21c08cec3801d97b3f86ad90764ff7fe1c0fb2e8479527f847979fe6a6ae38f",
}
_OBSERVATION_CONTENT = {
    "release_id": "xmatch.observations.release.v2:"
    "21e4f8951519faa35d5ee66ec3f7a6ad769d62e33ec06d9a80ed45dbaa113ace",
    "source-0000/inventory.parquet": "xmatch.table.v1:"
    "02545179a69d3b30fa99834e72d9b019830f10f12e812fb7df89b76f8cfd72d6",
    "source-0000/photometry.parquet": "xmatch.table.v1:"
    "998dec16599eed2b8f2717c2ac667cd0751e4683b8f237d87fb77e850c9cc111",
    "source-0000/evidence.parquet": "xmatch.table.v1:"
    "b5a4d49f690eca2b981a60af675abfc044894fdd67bae9b8e5409a37105209d9",
    "source-0001/inventory.parquet": "xmatch.table.v1:"
    "9f79f6d4bea79401985587775056f11f78bd5c18d532114c4bef0a3084a9ba80",
    "source-0001/photometry.parquet": "xmatch.table.v1:"
    "e181f17267cfdffe9dc050ccb3fba8ec77659441b1891b63b4d47d0bd1111dca",
    "source-0001/evidence.parquet": "xmatch.table.v1:"
    "b25c854941d9a50b04518b59b345fb58cea554f9429c2503f4b6edda0ccc40ee",
}


@pytest.fixture(scope="module")
def observation_release(tmp_path_factory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("observations") / "release"
    manifest = write_observation_release(
        root,
        _observation_sources(),
        provenance={"software_version": "pinned", "upstream_checksum": "none"},
    )
    ids: dict[str, list[str]] = {"source_ids": [], "measurement_ids": [], "evidence_ids": []}
    content: dict[str, str] = {"release_id": manifest["release_id"]}
    for entry in manifest["sources"]:
        for kind in ("inventory", "photometry", "evidence"):
            content[entry[f"{kind}_path"]] = entry[f"{kind}_content"]
        ids["source_ids"] += pl.read_parquet(root / entry["inventory_path"])["source_id"].to_list()
        ids["measurement_ids"] += pl.read_parquet(root / entry["photometry_path"])[
            "measurement_id"
        ].to_list()
        ids["evidence_ids"] += pl.read_parquet(root / entry["evidence_path"])[
            "evidence_id"
        ].to_list()
    _report("observation", ids=ids, content=content)
    return {"ids": ids, "content": content}


def test_observation_release_is_pinned(observation_release) -> None:
    ids = observation_release["ids"]
    assert {kind: values[0] for kind, values in ids.items()} == _OBSERVATION_FIRST_IDS
    assert [len(values) for values in ids.values()] == [10, 20, 10]
    assert observation_release["content"] == _OBSERVATION_CONTENT


# --- candidate release -----------------------------------------------------------------


def _candidate_source(name: str, ids: list[Any], ra: list[float], dec: list[float]):
    return CatalogueSource(
        name=name,
        is_local=True,
        id_column="id",
        ra_column="ra",
        dec_column="dec",
        epoch=2016.0,
        release_namespace=f"pin/{name}/v1",
        _frame=pl.DataFrame({"id": ids, "ra": ra, "dec": dec}).lazy(),
    )


_CANDIDATE_CONTENT = {
    "candidates.parquet": "xmatch.table.v1:"
    "e6880f15502f40d59a2e77f7b76033dbbaa3a74792d4ad349a7246c7900b8d57",
    "sources.parquet": "xmatch.table.v1:"
    "863a118830fffd1b348d8c5b4dfe847e6da710282af69d7e1f668e008126c502",
    "release_id": "xmatch.candidates.release.v2:"
    "428394629872f2e77750c01738406ec68c1487c6819d5dc5ffdc90cd1fc0c48f",
}
_SEPARATIONS = [0.072, 0.179315046, 0.179315046, 0.358630091, 0.358630091, 0.036, 0.537945137]


@pytest.fixture(scope="module")
def candidate_release(tmp_path_factory) -> dict[str, Any]:
    sources = [
        _candidate_source(
            "optical", [5, 2**60, 7, 9], [359.99999, 120.0, 10.0, 10.0002], [0.0, 0.0, 5.0, 5.0]
        ),
        _candidate_source("infrared", ["a", "b", "é"], [0.00001, 359.99998, 10.0001], [0, 0, 5]),
        _candidate_source("uv", [1, 2], [35.0, 10.00005], [90.0, 5.0]),
    ]
    root = tmp_path_factory.mktemp("candidates") / "release"
    manifest = write_candidate_release(
        root,
        sources,
        radius_arcsec=1.0,
        memory_budget_bytes=1024,
        partition_order=3,
        provenance={"observation_release_id": "pinned"},
    )
    content = {name: value["content"] for name, value in manifest["files"].items()}
    content["release_id"] = manifest["release_id"]
    _report("candidate", content=content)
    separations = pl.read_parquet(root / "candidates.parquet")["sep_arcsec"].to_list()
    return {"separations": separations, "content": content}


def test_candidate_release_is_pinned(candidate_release) -> None:
    assert candidate_release["content"] == _CANDIDATE_CONTENT
    # Outside the identity: their last bits depend on the platform.
    assert candidate_release["separations"] == pytest.approx(_SEPARATIONS, abs=1e-8)


# --- association, component, equivalence and delta releases ----------------------------

_A, _B, _B2 = "cat:a", "cat:b", "cat:b2"
_SELECTED, _CANDIDATE, _REJECTED = (
    AssociationDecision.SELECTED,
    AssociationDecision.CANDIDATE,
    AssociationDecision.REJECTED,
)


def _records(
    edges: list[tuple[str, str, AssociationDecision]], provenance: AssociationProvenance
) -> list[AssociationRecord]:
    records = [
        AssociationRecord(
            evidence_id=f"pin:evidence:{index}",
            source_id=source,
            candidate_id=candidate,
            method="pin",
            method_version="1",
            separation_arcsec=0.1 * index,
            evaluation_epoch_jyear=2016.0,
            decision=decision,
            score_name="posterior",
            score_value=0.5,
            score_semantics=ScoreSemantics.ASSUMED_PRIOR_POSTERIOR,
            calibration_id=None,
            flags=(),
            provenance=provenance,
        )
        for index, (source, candidate, decision) in enumerate(edges)
    ]
    return sorted(records, key=lambda record: record.association_id)


_PARENT_EDGES = [
    ("a1", "b1", _SELECTED),
    ("a2", "b1", _SELECTED),
    ("a3", "b2", _CANDIDATE),
    ("a4", "b3", _SELECTED),
    ("a5", "b4", _SELECTED),
    ('é"q', "b5", _SELECTED),
    ("a6", "b6", _REJECTED),
]
_CURRENT_EDGES = [
    ("a1", "b1'", _SELECTED),
    ("a2", "b1'", _SELECTED),
    ("a4", "b3'", _SELECTED),
    ("a5", "b3'", _SELECTED),
    ("a5", "b4'", _SELECTED),
    ("a8", "中", _SELECTED),
    ("a3", "b2'", _REJECTED),
]
_EQUIVALENT = {"b1": "b1'", "b3": "b3'", "b4": "b4'", "b5": "b5'"}

_C = "xmatch.association.component.v1:"
_COMPONENTS = {
    "a3": _C + "0de0cb5d9d09a8a60449dbaedee2f61a6db1b930f6b194759219406d23d2c704",
    "b2": _C + "3218e313a2108c6f88db670b43fe9fa49497537ee1b5548909bf4661dae15422",
    "a1a2b1": _C + "9bbd8145fa971fba0d917c0462e1630356b919e3f64ee0356df191462bf4717f",
    "a4b3": _C + "9d039b4e8e54b05688b3db74ab484e9403e67ea9ba2af3008c65106d08afb1bf",
    "a7": _C + "a0d0facfba1ab20ae84fca4a807059fd752c300450cb29a1b8d5487bc181c5b3",
    "a5b4": _C + "aedbca605895ea209d74f695afe3cfc161fc622be38e3389b383f26cb41e7607",
    "eqb5": _C + "c69eea8347100a00efd0d739bc056eb75590ac72614da6dc121f0a0cbacd5870",
}
_ASSOCIATION_PINS: dict[str, Any] = {
    "parent": "xmatch.association.release.v1:"
    "28bbe80608c0e158edeb67f069bd2cc1e728b4895df9ba1d02cd713df6cc06dc",
    "current": "xmatch.association.release.v1:"
    "23d46612631f50680e7fd253c4df54958122d899b0fdead6a3566a05535b0b09",
    "parent_components": [
        [_COMPONENTS["a3"], ["a3"], []],
        [_COMPONENTS["b2"], ["b2"], []],
        [_COMPONENTS["a1a2b1"], ["a1", "a2", "b1"], []],
        [_COMPONENTS["a4b3"], ["a4", "b3"], []],
        [_COMPONENTS["a7"], ["a7"], []],
        [_COMPONENTS["a5b4"], ["a5", "b4"], []],
        [_COMPONENTS["eqb5"], ['é"q', "b5"], []],
    ],
    "parent_component_release": "xmatch.association.component.release.v1:"
    "7ae8042a025ed7bd0810f9a268fe118f98cb24064790fcb2547231e7fb287a2f",
    "parent_memberships": "sha256:f35ac29aa84ecc6f45707a67827f7fc4aa88749205235317b116f9b6d0d2a8f4",
    "equivalence_release": "xmatch.association.member.equivalence.release.v1:"
    "e1c94d880dc7e22fdfe6094429c6b7cc733772114b6d0b16d9a4ada26a699214",
    "current_components": [
        [
            _C + "07b34ac139bc5c527e238ca7baaa85fcd1be8c2e917867e02fd6b434e8e979da",
            ['é"q'],
            [_COMPONENTS["eqb5"]],
        ],
        [
            _C + "6d9e1957a1548b75c5ee9b59dad83131a1c9e63cdab746947f75c5c66173c94d",
            ["a1", "a2", "b1'"],
            [_COMPONENTS["a1a2b1"]],
        ],
        [
            _C + "74a8bc8692da2660ba7e5f3f49b9cf39a499de558689ebb9284568ac369738b7",
            ["a4", "a5", "b3'", "b4'"],
            [_COMPONENTS["a4b3"], _COMPONENTS["a5b4"]],
        ],
        [
            _C + "a030587471450a3392ac14803b8ea3e73aa3697a9e678b58d055c225d372084e",
            ["a3"],
            [_COMPONENTS["a3"]],
        ],
        [
            _C + "b0aea30a2be3f405ffca7e675397727adf51812e43d4d15e603a6ae9ef0e87e3",
            ["a8", "中"],
            [],
        ],
        [
            _C + "ce131a55c26584dc78627dc9a5badaa708b4c282d177557caf5e54f50536f806",
            ["b5'"],
            [_COMPONENTS["eqb5"]],
        ],
    ],
    "current_component_release": "xmatch.association.component.release.v1:"
    "1ab967b8f809635e9227b01676e7d29714bcf387d0c8f45570816b4e839d6b95",
    "current_memberships": "sha256:"
    "7b0855f93573d933029b08822a3c002f31923426caffa03f485b9187e9f99b41",
    "delta_release": "xmatch.association.component.delta.release.v1:"
    "c1b94297e9a165b68b49cf9b8d8c45951bb7a4d66ac9364c048bd12df507730f",
    "deltas_sha256": "c84af675aebca8af87c03a8024b9d6c6614b47256fa534b8e506526382b2e80f",
    "delta_kinds": ["retired", "retired", "split", "merged", "continued", "created", "continued"],
    "shard_components": [
        [
            _C + "4af6e450fa70be735a8168c66e9592fa53b7a335475c9f9b4379d22e009a0510",
            ["8", "9", "3"],
        ],
        [
            _C + "9a3871a0dfa1943ffd201f249dbda5b28421da45675cececf783a158bbe087fc",
            ["10", "11"],
        ],
        [
            _C + "a93bafa0eefea04639751cf7d06dca63bbe2cd39573fa82ea82213c51f045e54",
            ["7", "9007199254740993", "1"],
        ],
        [
            _C + "f45eaccdcaa60c92f9bdb22368b28c3e4850eef73ec864739bd33b76d4d45403",
            ["solo"],
        ],
    ],
}


def test_association_releases_are_pinned(tmp_path) -> None:
    parent_provenance = AssociationProvenance((_A, _B), "pinned", "sha256:" + "1" * 64)
    current_provenance = AssociationProvenance((_A, _B2), "pinned", "sha256:" + "2" * 64)
    parent = write_association_release(
        _records(_PARENT_EDGES, parent_provenance),
        tmp_path / "parent",
        provenance=parent_provenance,
    )
    current = write_association_release(
        _records(_CURRENT_EDGES, current_provenance),
        tmp_path / "current",
        provenance=current_provenance,
        parent_release_id=parent.release_id,
    )
    parent_components = construct_association_components(
        tmp_path / "parent",
        source_input_release_id=_A,
        candidate_input_release_id=_B,
        included_decisions=[_SELECTED],
        additional_members=[
            AssociationComponentMember(_A, "a7"),
            AssociationComponentMember(_A, "a3"),
            AssociationComponentMember(_B, "b2"),
        ],
    )
    parent_component_release = write_association_component_release(
        parent_components, tmp_path / "parent", tmp_path / "parent-components"
    )
    equivalences = sorted(
        (
            AssociationMemberEquivalence(
                parent.release_id,
                current.release_id,
                AssociationComponentMember(_B, old),
                AssociationComponentMember(_B2, new),
            )
            for old, new in _EQUIVALENT.items()
        ),
        key=lambda item: item.equivalence_id,
    )
    equivalence_release = write_association_member_equivalence_release(
        equivalences, tmp_path / "parent", tmp_path / "current", tmp_path / "equivalences"
    )
    current_components = construct_association_components(
        tmp_path / "current",
        source_input_release_id=_A,
        candidate_input_release_id=_B2,
        included_decisions=[_SELECTED, _CANDIDATE],
        additional_members=[
            AssociationComponentMember(_A, 'é"q'),
            AssociationComponentMember(_B2, "b5'"),
            AssociationComponentMember(_A, "a3"),
        ],
        parent_component_directory=tmp_path / "parent-components",
        member_equivalence_directory=tmp_path / "equivalences",
    )
    current_component_release = write_association_component_release(
        current_components,
        tmp_path / "current",
        tmp_path / "current-components",
        parent_component_directory=tmp_path / "parent-components",
    )
    delta_release = write_association_component_delta_release(
        tmp_path / "parent-components",
        tmp_path / "current-components",
        tmp_path / "deltas",
        member_equivalence_directory=tmp_path / "equivalences",
    )
    shards = []
    for index, edges in enumerate(([(7, 1), (2**53 + 1, 1), (8, 3)], [(9, 3), (10, 11)], [])):
        path = tmp_path / f"edges-{index}.parquet"
        pl.DataFrame(
            {"src": [s for s, _ in edges], "cand": [c for _, c in edges]},
            schema={"src": pl.Int64, "cand": pl.Int64},
        ).write_parquet(path)
        shards.append(path)
    shard_components = construct_association_components_from_edge_shards(
        shards,
        association_release_id=parent.release_id,
        source_input_release_id=_A,
        candidate_input_release_id=_B,
        source_id_column="src",
        candidate_id_column="cand",
        additional_members=[AssociationComponentMember(_B, "solo")],
    )
    pins = {
        "parent": parent.release_id,
        "current": current.release_id,
        "parent_components": [
            [c.component_id, [m.member_id for m in c.members], list(c.parent_component_ids)]
            for c in parent_components
        ],
        "parent_component_release": parent_component_release.component_release_id,
        "parent_memberships": parent_component_release.memberships_sha256,
        "equivalence_release": equivalence_release.equivalence_release_id,
        "current_components": [
            [c.component_id, [m.member_id for m in c.members], list(c.parent_component_ids)]
            for c in current_components
        ],
        "current_component_release": current_component_release.component_release_id,
        "current_memberships": current_component_release.memberships_sha256,
        "delta_release": delta_release.delta_release_id,
        "deltas_sha256": hashlib.sha256(
            (tmp_path / "deltas" / "deltas.jsonl").read_bytes()
        ).hexdigest(),
        "delta_kinds": [
            json.loads(line)["kind"]
            for line in (tmp_path / "deltas" / "deltas.jsonl").read_text().splitlines()
        ],
        "shard_components": [
            [c.component_id, [m.member_id for m in c.members]] for c in shard_components
        ],
    }
    _report("association", pins=pins)
    assert pins == _ASSOCIATION_PINS


def _report(name: str, **values: Any) -> None:
    import os

    if os.environ.get("XMATCHER_PRINT_PINS"):
        print(f"\n### {name}\n{json.dumps(values, indent=1, ensure_ascii=False)}")
