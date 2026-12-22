"""Column-wise component construction, delta classification and uniqueness checks.

Components come from a sparse-graph connected-components call over
integer-encoded endpoints, and lines, digests and IDs are computed a column
at a time; these tests hold them to straightforward reference definitions.
"""

from __future__ import annotations

import random
from pathlib import Path

import polars as pl
import pytest

from xmatcher.releases import release_io
from xmatcher.releases.association import (
    ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION,
    AssociationComponent,
    AssociationComponentDeltaKind,
    AssociationComponentMember,
    AssociationComponentMembership,
    AssociationDecision,
    AssociationProvenance,
    AssociationRecord,
    ScoreSemantics,
    _canonical_json,
    _ids_json,
    _member_line,
    _membership_line,
    classify_association_component_deltas,
    construct_association_components,
    construct_association_components_from_edge_shards,
    iter_association_component_release,
    verify_association_component_release,
    write_association_component_release,
    write_association_release,
)

_TRICKY = ["a", 'q"x', "back\\slash", "é", "中文", "tab\tid", "e\U0001f600", "nul\x00x", "~"]


def test_spelled_lines_are_the_canonical_json() -> None:
    release = "xmatch.association.release.v1:" + "a" * 64
    component = "xmatch.association.component.v1:" + "b" * 64
    parents = ("xmatch.association.component.v1:" + "c" * 64,)
    for input_release_id in ("cat:a", "cat:é"):
        for member_id in _TRICKY:
            member = AssociationComponentMember(input_release_id, member_id)
            assert _member_line(input_release_id, member_id) == (
                _canonical_json(member.to_dict()) + b"\n"
            )
            for lineage in ((), parents):
                membership = AssociationComponentMembership(
                    release, component, input_release_id, member_id, lineage
                )
                assert _membership_line(
                    release, component, input_release_id, member_id, _ids_json(lineage)
                ) == (_canonical_json(membership.to_dict()) + b"\n")


def _reference_groups(
    edges: list[tuple[str, str]], same_release: bool, isolated: list[tuple[str, str]]
) -> set[frozenset[tuple[str, str]]]:
    """Plain dict union-find: the definition the sparse-graph call must reproduce."""
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def matches(key: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(key, key)
        while parent[key] != key:
            key = parent[key]
        return key

    for key in isolated:
        matches(key)
    for source, candidate in edges:
        left = matches(("cat:a", source))
        right = matches(("cat:a" if same_release else "cat:b", candidate))
        parent[left] = right
    groups: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for key in parent:
        groups.setdefault(matches(key), set()).add(key)
    return {frozenset(group) for group in groups.values()}


@pytest.mark.parametrize("same_release", [False, True])
def test_edge_shard_components_equal_a_reference_union_find(tmp_path, same_release) -> None:
    rng = random.Random(11)
    names = [*_TRICKY, *(f"n{index}" for index in range(60))]
    edges = [(rng.choice(names), rng.choice(names)) for _ in range(150)]
    # Self loops, and one edge repeated until its int8 weight sum wraps to 0.
    edges += [("n1", "n1")] * 3 + [("r1", "r2")] * 256
    isolated = [("cat:a", "alone"), ("cat:b", "n2")]
    shards = []
    for index in range(3):
        path = tmp_path / f"shard-{index}.parquet"
        part = edges[index::3]
        pl.DataFrame(
            {"source_id": [s for s, _ in part], "candidate_id": [c for _, c in part]},
            schema={"source_id": pl.String, "candidate_id": pl.String},
        ).write_parquet(path)
        shards.append(path)
    components = construct_association_components_from_edge_shards(
        shards,
        association_release_id="xmatch.association.release.v1:" + "a" * 64,
        source_input_release_id="cat:a",
        candidate_input_release_id="cat:a" if same_release else "cat:b",
        additional_members=[AssociationComponentMember(*key) for key in isolated],
    )
    actual = {frozenset((m.input_release_id, m.member_id) for m in c.members) for c in components}
    assert actual == _reference_groups(edges, same_release, isolated)
    # Each constructed component equals one built (and validated) member by member.
    for component in components:
        rebuilt = AssociationComponent(
            component.association_release_id, tuple(reversed(component.members))
        )
        assert rebuilt == component
        assert rebuilt.component_id == component.component_id
    assert [c.component_id for c in components] == sorted(c.component_id for c in components)


def test_edge_shards_refuse_identifiers_with_surrounding_whitespace(tmp_path) -> None:
    path = tmp_path / "edges.parquet"
    pl.DataFrame({"source_id": ["a", "b\x1c"], "candidate_id": ["c", "d"]}).write_parquet(path)
    with pytest.raises(ValueError, match="member_id must be a non-empty string"):
        construct_association_components_from_edge_shards(
            [path],
            association_release_id="xmatch.association.release.v1:" + "a" * 64,
            source_input_release_id="cat:a",
            candidate_input_release_id="cat:b",
        )


def _release(tmp_path: Path, name: str, edges, parent_release_id=None):
    provenance = AssociationProvenance(("cat:a", "cat:b"), "test", "sha256:" + "0" * 64)
    records = sorted(
        (
            AssociationRecord(
                evidence_id=f"e{index}",
                source_id=source,
                candidate_id=candidate,
                method="test",
                method_version="1",
                separation_arcsec=0.1,
                evaluation_epoch_jyear=2016.0,
                decision=AssociationDecision.SELECTED,
                score_name="p",
                score_value=0.5,
                score_semantics=ScoreSemantics.ASSUMED_PRIOR_POSTERIOR,
                calibration_id=None,
                flags=(),
                provenance=provenance,
            )
            for index, (source, candidate) in enumerate(edges)
        ),
        key=lambda record: record.association_id,
    )
    write_association_release(
        records, tmp_path / name, provenance=provenance, parent_release_id=parent_release_id
    )
    return tmp_path / name


def _reference_deltas(parent, current) -> set[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    """The topology rules of association-v1.md, written out member by member."""
    owner = {member: c.component_id for c in parent for member in c.members}
    parents_of = {c.component_id: {owner[m] for m in c.members if m in owner} for c in current}
    children_of: dict[str, set[str]] = {c.component_id: set() for c in parent}
    for child, parent_ids in parents_of.items():
        for parent_id in parent_ids:
            children_of[parent_id].add(child)
    deltas: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    for child, parent_ids in parents_of.items():
        if not parent_ids:
            deltas.add(("created", (), (child,)))
        elif len(parent_ids) > 1:
            deltas.add(("merged", tuple(sorted(parent_ids)), (child,)))
        elif len(children_of[next(iter(parent_ids))]) == 1:
            deltas.add(("continued", tuple(parent_ids), (child,)))
    for parent_id, children in children_of.items():
        if not children:
            deltas.add(("retired", (parent_id,), ()))
        elif len(children) > 1:
            deltas.add(("split", (parent_id,), tuple(sorted(children))))
    return deltas


def test_deltas_equal_the_reference_rules_on_random_releases(tmp_path) -> None:
    rng = random.Random(5)
    parent_edges = [(f"s{rng.randrange(80)}", f"c{rng.randrange(80)}") for _ in range(70)]
    current_edges = parent_edges[10:50] + [
        (f"s{rng.randrange(90)}", f"c{rng.randrange(90)}") for _ in range(40)
    ]
    endpoints = {"source_input_release_id": "cat:a", "candidate_input_release_id": "cat:b"}
    selected = [AssociationDecision.SELECTED]
    parent_dir = _release(tmp_path, "parent", parent_edges)
    parent = construct_association_components(parent_dir, included_decisions=selected, **endpoints)
    write_association_component_release(parent, parent_dir, tmp_path / "parent-components")
    from xmatcher.releases.association import load_association_release_manifest

    current_dir = _release(
        tmp_path,
        "current",
        current_edges,
        parent_release_id=load_association_release_manifest(parent_dir).release_id,
    )
    current = construct_association_components(
        current_dir,
        included_decisions=selected,
        parent_component_directory=tmp_path / "parent-components",
        **endpoints,
    )
    write_association_component_release(
        current,
        current_dir,
        tmp_path / "current-components",
        parent_component_directory=tmp_path / "parent-components",
    )
    deltas = classify_association_component_deltas(
        tmp_path / "parent-components", tmp_path / "current-components"
    )
    actual = {(d.kind.value, d.parent_component_ids, d.current_component_ids) for d in deltas}
    expected = _reference_deltas(parent, current)
    assert actual == expected
    kinds = {kind for kind, _, _ in actual}
    assert kinds == {kind.value for kind in AssociationComponentDeltaKind}
    assert all(d.delta_id.startswith(ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION) for d in deltas)
    assert [d.delta_id for d in deltas] == sorted(d.delta_id for d in deltas)


@pytest.fixture
def small_buckets(monkeypatch):
    """Force the member uniqueness check through its spill files."""
    original = release_io.DistinctKeys.__init__

    def small(self, parent, *, bucket_rows=1 << 21, fanout=64):
        original(self, parent, bucket_rows=3, fanout=2)

    monkeypatch.setattr(release_io.DistinctKeys, "__init__", small)


def test_member_in_two_components_is_refused_past_the_memory_bucket(
    tmp_path, small_buckets
) -> None:
    release_dir = _release(tmp_path, "release", [("s1", "c1")])
    from xmatcher.releases.association import load_association_release_manifest

    release_id = load_association_release_manifest(release_dir).release_id
    members = [AssociationComponentMember("cat:a", f"m{index}") for index in range(40)]
    components = sorted(
        (
            AssociationComponent(release_id, tuple(members[index : index + 4]))
            for index in range(0, 40, 4)
        ),
        key=lambda component: component.component_id,
    )
    target = tmp_path / "components"
    manifest = write_association_component_release(components, release_dir, target)
    assert manifest.membership_count == 40
    assert verify_association_component_release(target) == manifest
    assert len(list(iter_association_component_release(target))) == 40
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    duplicated = sorted(
        [*components, AssociationComponent(release_id, (members[17],))],
        key=lambda component: component.component_id,
    )
    with pytest.raises(ValueError, match="multiple components"):
        write_association_component_release(duplicated, release_dir, tmp_path / "duplicated")
    assert not (tmp_path / "duplicated").exists()
