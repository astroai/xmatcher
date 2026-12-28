"""Versioned candidate-association records and release artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from json.encoder import encode_basestring_ascii as _json_str
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .release_io import (
    DistinctKeys,
    ReleaseError,
    is_sha256_hex,
    json_text,
    publish_directory,
    scan_table,
    sha256_hex,
    write_durable,
)

# Persisted v1 wire names stay fixed across the package rename to preserve IDs.
ASSOCIATION_SCHEMA_VERSION = "xmatch.association.v1"
ASSOCIATION_RELEASE_SCHEMA_VERSION = "xmatch.association.release.v1"
ASSOCIATION_COMPONENT_SCHEMA_VERSION = "xmatch.association.component.v1"
ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION = "xmatch.association.component.membership.v1"
ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION = "xmatch.association.component.release.v1"
ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION = "xmatch.association.component.delta.v1"
ASSOCIATION_COMPONENT_DELTA_RELEASE_SCHEMA_VERSION = "xmatch.association.component.delta.release.v1"
ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION = "xmatch.association.member.equivalence.v1"
ASSOCIATION_MEMBER_EQUIVALENCE_RELEASE_SCHEMA_VERSION = (
    "xmatch.association.member.equivalence.release.v1"
)

_RELEASE_MANIFEST = "manifest.json"
_RELEASE_RECORDS = "associations.jsonl"
_COMPONENT_MEMBERSHIPS = "memberships.jsonl"
_COMPONENT_DELTAS = "deltas.jsonl"
_MEMBER_EQUIVALENCES = "equivalences.jsonl"


class ScoreSemantics(StrEnum):
    """Scientific interpretation of an association score."""

    RANKING_SCORE = "ranking_score"
    ASSUMED_PRIOR_POSTERIOR = "assumed_prior_posterior"
    CALIBRATED_PROBABILITY = "calibrated_probability"


class AssociationDecision(StrEnum):
    """Disposition of a candidate without implying physical truth."""

    CANDIDATE = "candidate"
    SELECTED = "selected"
    REJECTED = "rejected"


class AssociationComponentDeltaKind(StrEnum):
    """Topology change between two component releases."""

    CREATED = "created"
    CONTINUED = "continued"
    MERGED = "merged"
    SPLIT = "split"
    RETIRED = "retired"


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ReleaseError(f"{name} must be a non-empty string without surrounding whitespace")
    return value


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReleaseError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ReleaseError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ReleaseError(f"{name} must be a finite number")
    # -0.0 == 0.0 but serialises differently; keep one canonical spelling.
    return result + 0.0


def _exact_keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    actual = set(data)
    if actual != expected:
        raise ReleaseError(
            f"{name} fields must be exactly {sorted(expected)}; got {sorted(actual)}"
        )


def _sha256(value: str, name: str) -> str:
    digest = _text(value, name)
    if not digest.startswith("sha256:") or not is_sha256_hex(digest[7:]):
        raise ReleaseError(f"{name} must be 'sha256:' followed by 64 lowercase hexadecimal digits")
    return digest


def _content_id(value: str, schema_version: str, name: str) -> str:
    identifier = _text(value, name)
    prefix = f"{schema_version}:"
    if not identifier.startswith(prefix) or not is_sha256_hex(identifier.removeprefix(prefix)):
        raise ReleaseError(f"{name} must identify {schema_version}")
    return identifier


def _canonical_json(data: Mapping[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _require_canonical(line: bytes, data: Mapping[str, Any], name: str, line_number: int) -> None:
    # The file checksum alone would accept any spelling of the same rows, giving
    # one content two release IDs; only the canonical bytes are a release.
    if line != _canonical_json(data) + b"\n":
        raise ReleaseError(f"{name} line {line_number} is not canonical JSON")


# The canonical lines of members and memberships are spelled directly, field
# by field in sorted-key order, instead of one json.dumps per member: they are
# the bytes ``_canonical_json(x.to_dict()) + b"\n"`` (tests pin the equality).


def _member_line(input_release_id: str, member_id: str) -> bytes:
    return (
        f'{{"input_release_id":{_json_str(input_release_id)},"member_id":{_json_str(member_id)}}}\n'
    ).encode()


def _membership_line(
    association_release_id: str,
    component_id: str,
    input_release_id: str,
    member_id: str,
    parents_json: str,
) -> bytes:
    return (
        f'{{"association_release_id":{_json_str(association_release_id)},'
        f'"component_id":{_json_str(component_id)},'
        f'"input_release_id":{_json_str(input_release_id)},'
        f'"member_id":{_json_str(member_id)},'
        f'"parent_component_ids":{parents_json},'
        f'"schema_version":"{ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION}"}}\n'
    ).encode()


def _ids_json(values: Iterable[str]) -> str:
    return json.dumps(list(values), separators=(",", ":"))


def _member_key(member: AssociationComponentMember) -> tuple[str, str]:
    return member.input_release_id, member.member_id


class _MemberKeys(DistinctKeys):
    """Disk-backed uniqueness of ``(input_release_id, member_id)`` keys, batched."""

    _BATCH = 65536

    def __init__(self, parent: Path | None = None) -> None:
        super().__init__(Path(parent or tempfile.gettempdir()))
        self._releases: list[str] = []
        self._members: list[str] = []

    def append(self, input_release_id: str, member_id: str) -> None:
        self._releases.append(input_release_id)
        self._members.append(member_id)
        if len(self._members) >= self._BATCH:
            self._flush()

    def _flush(self) -> None:
        if self._members:
            self.add(
                pl.DataFrame(
                    {"input_release_id": self._releases, "member_id": self._members},
                    schema={"input_release_id": pl.String, "member_id": pl.String},
                )
            )
            self._releases, self._members = [], []

    def repeated(self) -> bool:
        self._flush()
        return super().repeated()


def _require_bijection(parent_members: _MemberKeys, current_members: _MemberKeys) -> None:
    if parent_members.repeated():
        raise ReleaseError("a parent member cannot have multiple current equivalents")
    if current_members.repeated():
        raise ReleaseError("a current member cannot have multiple parent equivalents")


@dataclass(frozen=True)
class AssociationProvenance:
    """Inputs and executable configuration that produced a candidate record."""

    input_release_ids: tuple[str, ...]
    software_version: str
    parameters_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.input_release_ids, (tuple, list)):
            raise ReleaseError("input_release_ids must be a sequence")
        releases = tuple(
            sorted(_text(value, "input_release_ids item") for value in self.input_release_ids)
        )
        if len(releases) < 2 or len(set(releases)) != len(releases):
            raise ReleaseError("input_release_ids must contain at least two distinct releases")
        object.__setattr__(self, "input_release_ids", releases)
        _text(self.software_version, "software_version")
        _sha256(self.parameters_sha256, "parameters_sha256")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationProvenance:
        _exact_keys(
            data,
            {"input_release_ids", "software_version", "parameters_sha256"},
            "provenance",
        )
        releases = data["input_release_ids"]
        if not isinstance(releases, list):
            raise ReleaseError("input_release_ids must be a list")
        return cls(tuple(releases), data["software_version"], data["parameters_sha256"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_release_ids": list(self.input_release_ids),
            "software_version": self.software_version,
            "parameters_sha256": self.parameters_sha256,
        }


@dataclass(frozen=True)
class AssociationRecord:
    """One evaluated source/candidate pair under ``xmatch.association.v1``."""

    evidence_id: str
    source_id: str
    candidate_id: str
    method: str
    method_version: str
    separation_arcsec: float
    evaluation_epoch_jyear: float | None
    decision: AssociationDecision
    score_name: str
    score_value: float
    score_semantics: ScoreSemantics
    calibration_id: str | None
    flags: tuple[str, ...]
    provenance: AssociationProvenance

    def __post_init__(self) -> None:
        if not isinstance(self.decision, AssociationDecision):
            raise ReleaseError("decision is not defined by association.v1")
        if not isinstance(self.score_semantics, ScoreSemantics):
            raise ReleaseError("score_semantics is not defined by association.v1")
        if not isinstance(self.provenance, AssociationProvenance):
            raise ReleaseError("provenance must be AssociationProvenance")
        if not isinstance(self.flags, (tuple, list)):
            raise ReleaseError("flags must be a sequence")
        for name in (
            "evidence_id",
            "source_id",
            "candidate_id",
            "method",
            "method_version",
            "score_name",
        ):
            _text(getattr(self, name), name)
        separation = _finite_number(self.separation_arcsec, "separation_arcsec")
        if separation < 0:
            raise ReleaseError("separation_arcsec must be non-negative")
        object.__setattr__(self, "separation_arcsec", separation)
        if self.evaluation_epoch_jyear is not None:
            epoch = _finite_number(self.evaluation_epoch_jyear, "evaluation_epoch_jyear")
            if epoch <= 0:
                raise ReleaseError("evaluation_epoch_jyear must be positive")
            object.__setattr__(self, "evaluation_epoch_jyear", epoch)
        score = _finite_number(self.score_value, "score_value")
        if self.score_semantics is not ScoreSemantics.RANKING_SCORE and not 0 <= score <= 1:
            raise ReleaseError(f"{self.score_semantics.value} score_value must be in [0, 1]")
        object.__setattr__(self, "score_value", score)
        if self.score_semantics is ScoreSemantics.CALIBRATED_PROBABILITY:
            _text(self.calibration_id, "calibration_id")
        elif self.calibration_id is not None:
            raise ReleaseError("calibration_id is only valid for calibrated_probability")
        flags = tuple(sorted(_text(value, "flags item") for value in self.flags))
        if len(set(flags)) != len(flags):
            raise ReleaseError("flags must not contain duplicates")
        if self.evaluation_epoch_jyear is None and "epoch_unknown" not in flags:
            raise ReleaseError("evaluation_epoch_jyear=None requires the epoch_unknown flag")
        object.__setattr__(self, "flags", flags)

    @cached_property
    def association_id(self) -> str:
        identity = {
            "schema_version": ASSOCIATION_SCHEMA_VERSION,
            "evidence_id": self.evidence_id,
            "source_id": self.source_id,
            "candidate_id": self.candidate_id,
            "method": self.method,
            "method_version": self.method_version,
            "evaluation_epoch_jyear": self.evaluation_epoch_jyear,
            "input_release_ids": list(self.provenance.input_release_ids),
            "software_version": self.provenance.software_version,
            "parameters_sha256": self.provenance.parameters_sha256,
        }
        payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        return f"{ASSOCIATION_SCHEMA_VERSION}:{hashlib.sha256(payload).hexdigest()}"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationRecord:
        _exact_keys(
            data,
            {
                "schema_version",
                "association_id",
                "evidence_id",
                "source_id",
                "candidate_id",
                "method",
                "method_version",
                "separation_arcsec",
                "evaluation_epoch_jyear",
                "decision",
                "score",
                "flags",
                "provenance",
            },
            "association",
        )
        if data["schema_version"] != ASSOCIATION_SCHEMA_VERSION:
            raise ReleaseError(f"schema_version must be {ASSOCIATION_SCHEMA_VERSION!r}")
        score = data["score"]
        if not isinstance(score, Mapping):
            raise ReleaseError("score must be an object")
        _exact_keys(score, {"name", "value", "semantics", "calibration_id"}, "score")
        provenance = data["provenance"]
        if not isinstance(provenance, Mapping):
            raise ReleaseError("provenance must be an object")
        flags = data["flags"]
        if not isinstance(flags, list):
            raise ReleaseError("flags must be a list")
        try:
            decision = AssociationDecision(data["decision"])
            semantics = ScoreSemantics(score["semantics"])
        except (TypeError, ValueError) as exc:
            raise ReleaseError(
                "decision or score semantics is not defined by association.v1"
            ) from exc
        record = cls(
            evidence_id=data["evidence_id"],
            source_id=data["source_id"],
            candidate_id=data["candidate_id"],
            method=data["method"],
            method_version=data["method_version"],
            separation_arcsec=data["separation_arcsec"],
            evaluation_epoch_jyear=data["evaluation_epoch_jyear"],
            decision=decision,
            score_name=score["name"],
            score_value=score["value"],
            score_semantics=semantics,
            calibration_id=score["calibration_id"],
            flags=tuple(flags),
            provenance=AssociationProvenance.from_mapping(provenance),
        )
        if data["association_id"] != record.association_id:
            raise ReleaseError("association_id does not match the record identity")
        return record

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_SCHEMA_VERSION,
            "association_id": self.association_id,
            "evidence_id": self.evidence_id,
            "source_id": self.source_id,
            "candidate_id": self.candidate_id,
            "method": self.method,
            "method_version": self.method_version,
            "separation_arcsec": self.separation_arcsec,
            "evaluation_epoch_jyear": self.evaluation_epoch_jyear,
            "decision": self.decision.value,
            "score": {
                "name": self.score_name,
                "value": self.score_value,
                "semantics": self.score_semantics.value,
                "calibration_id": self.calibration_id,
            },
            "flags": list(self.flags),
            "provenance": self.provenance.to_dict(),
        }


def _release_identity(
    *,
    record_count: int,
    records_sha256: str,
    parent_release_id: str | None,
    provenance: AssociationProvenance,
) -> dict[str, Any]:
    return {
        "schema_version": ASSOCIATION_RELEASE_SCHEMA_VERSION,
        "association_schema_version": ASSOCIATION_SCHEMA_VERSION,
        "record_count": record_count,
        "records_sha256": records_sha256,
        "parent_release_id": parent_release_id,
        "provenance": provenance.to_dict(),
    }


def _release_id(**identity: Any) -> str:
    digest = hashlib.sha256(_canonical_json(_release_identity(**identity))).hexdigest()
    return f"{ASSOCIATION_RELEASE_SCHEMA_VERSION}:{digest}"


@dataclass(frozen=True)
class AssociationReleaseManifest:
    """Content identity and shared provenance for an association release."""

    release_id: str
    record_count: int
    records_sha256: str
    parent_release_id: str | None
    provenance: AssociationProvenance
    association_schema_version: str = ASSOCIATION_SCHEMA_VERSION
    records_path: str = _RELEASE_RECORDS

    def __post_init__(self) -> None:
        if self.association_schema_version != ASSOCIATION_SCHEMA_VERSION:
            raise ReleaseError(f"association_schema_version must be {ASSOCIATION_SCHEMA_VERSION!r}")
        if self.records_path != _RELEASE_RECORDS:
            raise ReleaseError(f"records_path must be {_RELEASE_RECORDS!r}")
        if isinstance(self.record_count, bool) or not isinstance(self.record_count, int):
            raise ReleaseError("record_count must be a non-negative integer")
        if self.record_count < 0:
            raise ReleaseError("record_count must be a non-negative integer")
        _sha256(self.records_sha256, "records_sha256")
        if not isinstance(self.provenance, AssociationProvenance):
            raise ReleaseError("provenance must be AssociationProvenance")
        if self.parent_release_id is not None:
            _content_id(
                self.parent_release_id,
                ASSOCIATION_RELEASE_SCHEMA_VERSION,
                "parent_release_id",
            )
        expected = _release_id(
            record_count=self.record_count,
            records_sha256=self.records_sha256,
            parent_release_id=self.parent_release_id,
            provenance=self.provenance,
        )
        if self.release_id != expected:
            raise ReleaseError("release_id does not match the release identity")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationReleaseManifest:
        _exact_keys(
            data,
            {
                "schema_version",
                "release_id",
                "association_schema_version",
                "records_path",
                "record_count",
                "records_sha256",
                "parent_release_id",
                "provenance",
            },
            "association release manifest",
        )
        if data["schema_version"] != ASSOCIATION_RELEASE_SCHEMA_VERSION:
            raise ReleaseError(f"schema_version must be {ASSOCIATION_RELEASE_SCHEMA_VERSION!r}")
        provenance = data["provenance"]
        if not isinstance(provenance, Mapping):
            raise ReleaseError("provenance must be an object")
        return cls(
            release_id=data["release_id"],
            record_count=data["record_count"],
            records_sha256=data["records_sha256"],
            parent_release_id=data["parent_release_id"],
            provenance=AssociationProvenance.from_mapping(provenance),
            association_schema_version=data["association_schema_version"],
            records_path=data["records_path"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "release_id": self.release_id,
            "association_schema_version": self.association_schema_version,
            "records_path": self.records_path,
            "record_count": self.record_count,
            "records_sha256": self.records_sha256,
            "parent_release_id": self.parent_release_id,
            "provenance": self.provenance.to_dict(),
        }


def load_association_release_manifest(
    directory: str | os.PathLike[str],
) -> AssociationReleaseManifest:
    """Load and validate a release manifest without reading its records."""
    path = Path(directory).expanduser() / _RELEASE_MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"cannot read association release manifest: {path}") from exc
    if not isinstance(data, Mapping):
        raise ReleaseError("association release manifest must be an object")
    return AssociationReleaseManifest.from_mapping(data)


def _validated_release_records(
    directory: Path,
    manifest: AssociationReleaseManifest,
) -> Iterator[AssociationRecord]:
    path = directory / manifest.records_path
    digest = hashlib.sha256()
    previous_id: str | None = None
    count = 0

    try:
        handle = path.open("rb")
    except OSError as exc:
        raise ReleaseError(f"cannot read association release records: {path}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            digest.update(line)
            if not line.endswith(b"\n"):
                raise ReleaseError(
                    f"association record line {line_number} is not newline-terminated"
                )
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise ReleaseError(
                    f"association record line {line_number} is not valid JSON"
                ) from exc
            if not isinstance(data, Mapping):
                raise ReleaseError(f"association record line {line_number} must be an object")
            record = AssociationRecord.from_mapping(data)
            _require_canonical(line, record.to_dict(), "association record", line_number)
            if record.provenance != manifest.provenance:
                raise ReleaseError(
                    f"association record line {line_number} provenance differs from the manifest"
                )
            if previous_id is not None and record.association_id <= previous_id:
                raise ReleaseError("association records must be strictly ordered by association_id")
            previous_id = record.association_id
            count += 1
            yield record

    if count != manifest.record_count:
        raise ReleaseError(
            f"record_count mismatch: manifest has {manifest.record_count}, records have {count}"
        )
    actual_digest = f"sha256:{digest.hexdigest()}"
    if actual_digest != manifest.records_sha256:
        raise ReleaseError("records_sha256 does not match associations.jsonl")


def iter_association_release(
    directory: str | os.PathLike[str],
) -> Iterator[AssociationRecord]:
    """Stream validated records; checksum/count validation completes at EOF."""
    path = Path(directory).expanduser()
    manifest = load_association_release_manifest(path)
    yield from _validated_release_records(path, manifest)


def verify_association_release(
    directory: str | os.PathLike[str],
) -> AssociationReleaseManifest:
    """Stream through every record and return the validated manifest."""
    path = Path(directory).expanduser()
    manifest = load_association_release_manifest(path)
    for _ in _validated_release_records(path, manifest):
        pass
    return manifest


def write_association_release(
    records: Iterable[AssociationRecord | Mapping[str, Any]],
    directory: str | os.PathLike[str],
    *,
    provenance: AssociationProvenance,
    parent_release_id: str | None = None,
) -> AssociationReleaseManifest:
    """Atomically write a deterministic, content-addressed association release.

    ``records`` is consumed once and must be strictly ordered by
    :attr:`AssociationRecord.association_id`. This keeps publication bounded to
    one record plus the writer buffers; callers can use their table engine's
    external sort before publication.
    """
    if not isinstance(provenance, AssociationProvenance):
        raise ReleaseError("provenance must be AssociationProvenance")
    if parent_release_id is not None:
        _content_id(
            parent_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "parent_release_id",
        )

    with publish_directory(directory, what="association release") as temporary:
        digest = hashlib.sha256()
        count = 0
        previous_id: str | None = None
        records_path = temporary / _RELEASE_RECORDS
        with records_path.open("xb") as handle:
            for item in records:
                record = (
                    item
                    if isinstance(item, AssociationRecord)
                    else AssociationRecord.from_mapping(item)
                )
                if record.provenance != provenance:
                    raise ReleaseError(
                        "association record provenance differs from release provenance"
                    )
                if previous_id is not None and record.association_id <= previous_id:
                    raise ReleaseError(
                        "association records must be strictly ordered by association_id"
                    )
                previous_id = record.association_id
                line = _canonical_json(record.to_dict()) + b"\n"
                handle.write(line)
                digest.update(line)
                count += 1
            handle.flush()
            os.fsync(handle.fileno())

        records_sha256 = f"sha256:{digest.hexdigest()}"
        identity = {
            "record_count": count,
            "records_sha256": records_sha256,
            "parent_release_id": parent_release_id,
            "provenance": provenance,
        }
        manifest = AssociationReleaseManifest(
            release_id=_release_id(**identity),
            **identity,
        )
        write_durable(temporary / _RELEASE_MANIFEST, _canonical_json(manifest.to_dict()) + b"\n")
    return manifest


@dataclass(frozen=True)
class AssociationComponentMember:
    """One catalogue object in a release-scoped association component."""

    input_release_id: str
    member_id: str

    def __post_init__(self) -> None:
        _text(self.input_release_id, "input_release_id")
        _text(self.member_id, "member_id")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationComponentMember:
        _exact_keys(data, {"input_release_id", "member_id"}, "association component member")
        return cls(data["input_release_id"], data["member_id"])

    def to_dict(self) -> dict[str, str]:
        return {
            "input_release_id": self.input_release_id,
            "member_id": self.member_id,
        }


def _member_equivalence_id(
    *,
    parent_association_release_id: str,
    current_association_release_id: str,
    parent_member: AssociationComponentMember,
    current_member: AssociationComponentMember,
) -> str:
    identity = {
        "schema_version": ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION,
        "parent_association_release_id": parent_association_release_id,
        "current_association_release_id": current_association_release_id,
        "parent_member": parent_member.to_dict(),
        "current_member": current_member.to_dict(),
    }
    return (
        f"{ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION}:"
        f"{hashlib.sha256(_canonical_json(identity)).hexdigest()}"
    )


@dataclass(frozen=True)
class AssociationMemberEquivalence:
    """A reviewed one-to-one member identity across input-release namespaces."""

    parent_association_release_id: str
    current_association_release_id: str
    parent_member: AssociationComponentMember
    current_member: AssociationComponentMember

    def __post_init__(self) -> None:
        _content_id(
            self.parent_association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "parent_association_release_id",
        )
        _content_id(
            self.current_association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "current_association_release_id",
        )
        if not isinstance(self.parent_member, AssociationComponentMember):
            raise ReleaseError("parent_member must be AssociationComponentMember")
        if not isinstance(self.current_member, AssociationComponentMember):
            raise ReleaseError("current_member must be AssociationComponentMember")
        if self.parent_member.input_release_id == self.current_member.input_release_id:
            raise ReleaseError("member equivalence requires an input-release namespace change")

    @cached_property
    def equivalence_id(self) -> str:
        return _member_equivalence_id(
            parent_association_release_id=self.parent_association_release_id,
            current_association_release_id=self.current_association_release_id,
            parent_member=self.parent_member,
            current_member=self.current_member,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationMemberEquivalence:
        _exact_keys(
            data,
            {
                "schema_version",
                "equivalence_id",
                "parent_association_release_id",
                "current_association_release_id",
                "parent_member",
                "current_member",
            },
            "association member equivalence",
        )
        if data["schema_version"] != ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION:
            raise ReleaseError(
                f"schema_version must be {ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION!r}"
            )
        if not isinstance(data["parent_member"], Mapping) or not isinstance(
            data["current_member"], Mapping
        ):
            raise ReleaseError("parent_member and current_member must be objects")
        equivalence = cls(
            parent_association_release_id=data["parent_association_release_id"],
            current_association_release_id=data["current_association_release_id"],
            parent_member=AssociationComponentMember.from_mapping(data["parent_member"]),
            current_member=AssociationComponentMember.from_mapping(data["current_member"]),
        )
        if data["equivalence_id"] != equivalence.equivalence_id:
            raise ReleaseError("equivalence_id does not match the member equivalence identity")
        return equivalence

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION,
            "equivalence_id": self.equivalence_id,
            "parent_association_release_id": self.parent_association_release_id,
            "current_association_release_id": self.current_association_release_id,
            "parent_member": self.parent_member.to_dict(),
            "current_member": self.current_member.to_dict(),
        }


def _member_equivalence_release_identity(
    *,
    parent_association_release_id: str,
    current_association_release_id: str,
    equivalence_count: int,
    equivalences_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": ASSOCIATION_MEMBER_EQUIVALENCE_RELEASE_SCHEMA_VERSION,
        "equivalence_schema_version": ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION,
        "parent_association_release_id": parent_association_release_id,
        "current_association_release_id": current_association_release_id,
        "equivalence_count": equivalence_count,
        "equivalences_sha256": equivalences_sha256,
    }


def _member_equivalence_release_id(**identity: Any) -> str:
    digest = hashlib.sha256(
        _canonical_json(_member_equivalence_release_identity(**identity))
    ).hexdigest()
    return f"{ASSOCIATION_MEMBER_EQUIVALENCE_RELEASE_SCHEMA_VERSION}:{digest}"


@dataclass(frozen=True)
class AssociationMemberEquivalenceReleaseManifest:
    """Content identity for a reviewed, bijective member crosswalk."""

    equivalence_release_id: str
    parent_association_release_id: str
    current_association_release_id: str
    equivalence_count: int
    equivalences_sha256: str
    equivalence_schema_version: str = ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION
    equivalences_path: str = _MEMBER_EQUIVALENCES

    def __post_init__(self) -> None:
        if self.equivalence_schema_version != ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION:
            raise ReleaseError(
                "equivalence_schema_version must be "
                f"{ASSOCIATION_MEMBER_EQUIVALENCE_SCHEMA_VERSION!r}"
            )
        if self.equivalences_path != _MEMBER_EQUIVALENCES:
            raise ReleaseError(f"equivalences_path must be {_MEMBER_EQUIVALENCES!r}")
        _content_id(
            self.parent_association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "parent_association_release_id",
        )
        _content_id(
            self.current_association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "current_association_release_id",
        )
        if (
            isinstance(self.equivalence_count, bool)
            or not isinstance(self.equivalence_count, int)
            or self.equivalence_count < 0
        ):
            raise ReleaseError("equivalence_count must be a non-negative integer")
        _sha256(self.equivalences_sha256, "equivalences_sha256")
        expected = _member_equivalence_release_id(
            parent_association_release_id=self.parent_association_release_id,
            current_association_release_id=self.current_association_release_id,
            equivalence_count=self.equivalence_count,
            equivalences_sha256=self.equivalences_sha256,
        )
        if self.equivalence_release_id != expected:
            raise ReleaseError(
                "equivalence_release_id does not match the member equivalence release identity"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationMemberEquivalenceReleaseManifest:
        _exact_keys(
            data,
            {
                "schema_version",
                "equivalence_release_id",
                "equivalence_schema_version",
                "equivalences_path",
                "parent_association_release_id",
                "current_association_release_id",
                "equivalence_count",
                "equivalences_sha256",
            },
            "association member equivalence release manifest",
        )
        if data["schema_version"] != ASSOCIATION_MEMBER_EQUIVALENCE_RELEASE_SCHEMA_VERSION:
            raise ReleaseError(
                f"schema_version must be {ASSOCIATION_MEMBER_EQUIVALENCE_RELEASE_SCHEMA_VERSION!r}"
            )
        return cls(
            equivalence_release_id=data["equivalence_release_id"],
            parent_association_release_id=data["parent_association_release_id"],
            current_association_release_id=data["current_association_release_id"],
            equivalence_count=data["equivalence_count"],
            equivalences_sha256=data["equivalences_sha256"],
            equivalence_schema_version=data["equivalence_schema_version"],
            equivalences_path=data["equivalences_path"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_MEMBER_EQUIVALENCE_RELEASE_SCHEMA_VERSION,
            "equivalence_release_id": self.equivalence_release_id,
            "equivalence_schema_version": self.equivalence_schema_version,
            "equivalences_path": self.equivalences_path,
            "parent_association_release_id": self.parent_association_release_id,
            "current_association_release_id": self.current_association_release_id,
            "equivalence_count": self.equivalence_count,
            "equivalences_sha256": self.equivalences_sha256,
        }


def load_association_member_equivalence_release_manifest(
    directory: str | os.PathLike[str],
) -> AssociationMemberEquivalenceReleaseManifest:
    """Load an equivalence manifest without reading its crosswalk rows."""
    path = Path(directory).expanduser() / _RELEASE_MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"cannot read association member equivalence manifest: {path}") from exc
    if not isinstance(data, Mapping):
        raise ReleaseError("association member equivalence release manifest must be an object")
    return AssociationMemberEquivalenceReleaseManifest.from_mapping(data)


def _validated_member_equivalences(
    directory: Path,
    manifest: AssociationMemberEquivalenceReleaseManifest,
) -> Iterator[AssociationMemberEquivalence]:
    path = directory / manifest.equivalences_path
    digest = hashlib.sha256()
    previous_id: str | None = None
    count = 0
    # The crosswalk is a bijection: checked at EOF in bounded memory.
    parent_members, current_members = _MemberKeys(), _MemberKeys()
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise ReleaseError(f"cannot read association member equivalences: {path}") from exc
    with handle, parent_members, current_members:
        for line_number, line in enumerate(handle, start=1):
            digest.update(line)
            if not line.endswith(b"\n"):
                raise ReleaseError(
                    f"association member equivalence line {line_number} is not newline-terminated"
                )
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise ReleaseError(
                    f"association member equivalence line {line_number} is not valid JSON"
                ) from exc
            if not isinstance(data, Mapping):
                raise ReleaseError(
                    f"association member equivalence line {line_number} must be an object"
                )
            equivalence = AssociationMemberEquivalence.from_mapping(data)
            _require_canonical(
                line, equivalence.to_dict(), "association member equivalence", line_number
            )
            if (
                equivalence.parent_association_release_id != manifest.parent_association_release_id
                or equivalence.current_association_release_id
                != manifest.current_association_release_id
            ):
                raise ReleaseError(
                    f"association member equivalence line {line_number} endpoint differs "
                    "from the manifest"
                )
            if previous_id is not None and equivalence.equivalence_id <= previous_id:
                raise ReleaseError(
                    "association member equivalences must be strictly ordered by equivalence_id"
                )
            previous_id = equivalence.equivalence_id
            parent_members.append(*_member_key(equivalence.parent_member))
            current_members.append(*_member_key(equivalence.current_member))
            count += 1
            yield equivalence
        _require_bijection(parent_members, current_members)
    if count != manifest.equivalence_count:
        raise ReleaseError(
            "equivalence_count mismatch: manifest has "
            f"{manifest.equivalence_count}, equivalences have {count}"
        )
    if f"sha256:{digest.hexdigest()}" != manifest.equivalences_sha256:
        raise ReleaseError("equivalences_sha256 does not match equivalences.jsonl")


def iter_association_member_equivalence_release(
    directory: str | os.PathLike[str],
) -> Iterator[AssociationMemberEquivalence]:
    """Stream equivalences; checksum, ordering, and bijection validate at EOF."""
    path = Path(directory).expanduser()
    manifest = load_association_member_equivalence_release_manifest(path)
    yield from _validated_member_equivalences(path, manifest)


def verify_association_member_equivalence_release(
    directory: str | os.PathLike[str],
    *,
    parent_association_release_directory: str | os.PathLike[str] | None = None,
    current_association_release_directory: str | os.PathLike[str] | None = None,
) -> AssociationMemberEquivalenceReleaseManifest:
    """Stream-verify a member crosswalk and optional association endpoints."""
    path = Path(directory).expanduser()
    manifest = load_association_member_equivalence_release_manifest(path)
    parent_manifest: AssociationReleaseManifest | None = None
    current_manifest: AssociationReleaseManifest | None = None
    if parent_association_release_directory is not None:
        parent_manifest = verify_association_release(parent_association_release_directory)
        if manifest.parent_association_release_id != parent_manifest.release_id:
            raise ReleaseError("parent association release does not match the equivalence manifest")
    if current_association_release_directory is not None:
        current_manifest = verify_association_release(current_association_release_directory)
        if manifest.current_association_release_id != current_manifest.release_id:
            raise ReleaseError(
                "current association release does not match the equivalence manifest"
            )
    if (
        parent_manifest is not None
        and current_manifest is not None
        and current_manifest.parent_release_id != parent_manifest.release_id
    ):
        raise ReleaseError("association releases are not direct parent/current lineage")
    for equivalence in _validated_member_equivalences(path, manifest):
        if (
            parent_manifest is not None
            and equivalence.parent_member.input_release_id
            not in parent_manifest.provenance.input_release_ids
        ):
            raise ReleaseError("parent member input release is absent from parent provenance")
        if (
            current_manifest is not None
            and equivalence.current_member.input_release_id
            not in current_manifest.provenance.input_release_ids
        ):
            raise ReleaseError("current member input release is absent from current provenance")
    return manifest


def write_association_member_equivalence_release(
    equivalences: Iterable[AssociationMemberEquivalence],
    parent_association_release_directory: str | os.PathLike[str],
    current_association_release_directory: str | os.PathLike[str],
    directory: str | os.PathLike[str],
) -> AssociationMemberEquivalenceReleaseManifest:
    """Atomically publish a deterministic, bijective member crosswalk.

    Rows must be strictly ordered by ``equivalence_id``. Equivalence is an
    explicit reviewed assertion; this writer never infers it from bare IDs.
    """
    parent_manifest = verify_association_release(parent_association_release_directory)
    current_manifest = verify_association_release(current_association_release_directory)
    if current_manifest.parent_release_id != parent_manifest.release_id:
        raise ReleaseError("association releases are not direct parent/current lineage")

    with publish_directory(directory, what="association member equivalence") as temporary:
        digest = hashlib.sha256()
        count = 0
        previous_id: str | None = None
        path = temporary / _MEMBER_EQUIVALENCES
        parent_members, current_members = _MemberKeys(temporary), _MemberKeys(temporary)
        with path.open("xb") as handle, parent_members, current_members:
            for equivalence in equivalences:
                if not isinstance(equivalence, AssociationMemberEquivalence):
                    raise ReleaseError(
                        "equivalences must contain AssociationMemberEquivalence values"
                    )
                if (
                    equivalence.parent_association_release_id != parent_manifest.release_id
                    or equivalence.current_association_release_id != current_manifest.release_id
                ):
                    raise ReleaseError("member equivalence differs from association endpoints")
                if (
                    equivalence.parent_member.input_release_id
                    not in parent_manifest.provenance.input_release_ids
                ):
                    raise ReleaseError(
                        "parent member input release is absent from parent provenance"
                    )
                if (
                    equivalence.current_member.input_release_id
                    not in current_manifest.provenance.input_release_ids
                ):
                    raise ReleaseError(
                        "current member input release is absent from current provenance"
                    )
                if previous_id is not None and equivalence.equivalence_id <= previous_id:
                    raise ReleaseError(
                        "association member equivalences must be strictly ordered by equivalence_id"
                    )
                previous_id = equivalence.equivalence_id
                parent_members.append(*_member_key(equivalence.parent_member))
                current_members.append(*_member_key(equivalence.current_member))
                line = _canonical_json(equivalence.to_dict()) + b"\n"
                handle.write(line)
                digest.update(line)
                count += 1
            _require_bijection(parent_members, current_members)
            handle.flush()
            os.fsync(handle.fileno())
        identity = {
            "parent_association_release_id": parent_manifest.release_id,
            "current_association_release_id": current_manifest.release_id,
            "equivalence_count": count,
            "equivalences_sha256": f"sha256:{digest.hexdigest()}",
        }
        manifest = AssociationMemberEquivalenceReleaseManifest(
            equivalence_release_id=_member_equivalence_release_id(**identity),
            **identity,
        )
        write_durable(temporary / _RELEASE_MANIFEST, _canonical_json(manifest.to_dict()) + b"\n")
    return manifest


_KEY = ["input_release_id", "member_id"]
_MEMBER_SCHEMA = {"input_release_id": pl.String, "member_id": pl.String}
_CROSSWALK_SCHEMA = {
    "input_release_id": pl.String,
    "member_id": pl.String,
    "parent_input_release_id": pl.String,
    "parent_member_id": pl.String,
}


def _column_chunks(rows: Iterable[tuple[Any, ...]], schema: Mapping[str, Any]) -> pl.DataFrame:
    """Gather rows into a frame 64k at a time, so no Python list holds them all."""
    names = list(schema)
    chunks: list[pl.DataFrame] = []
    columns: list[list[Any]] = [[] for _ in names]
    for row in rows:
        for column, value in zip(columns, row, strict=True):
            column.append(value)
        if len(columns[0]) >= 65536:
            chunks.append(pl.DataFrame(dict(zip(names, columns, strict=True)), schema=schema))
            columns = [[] for _ in names]
    chunks.append(pl.DataFrame(dict(zip(names, columns, strict=True)), schema=schema))
    return pl.concat(chunks)


def _equivalence_crosswalk(
    directory: str | os.PathLike[str],
    *,
    parent_association_release_id: str,
    current_association_release_id: str,
    parent_input_release_ids: tuple[str, ...],
    current_input_release_ids: tuple[str, ...],
) -> pl.DataFrame:
    """Verified current-to-parent member crosswalk, one row per equivalence."""
    path = Path(directory).expanduser()
    manifest = load_association_member_equivalence_release_manifest(path)
    if (
        manifest.parent_association_release_id != parent_association_release_id
        or manifest.current_association_release_id != current_association_release_id
    ):
        raise ReleaseError("member equivalence release does not match component endpoints")

    def rows() -> Iterator[tuple[str, str, str, str]]:
        # one validating pass: the generator raises at EOF on checksum/count errors
        for equivalence in _validated_member_equivalences(path, manifest):
            current, parent = equivalence.current_member, equivalence.parent_member
            if parent.input_release_id not in parent_input_release_ids:
                raise ReleaseError("parent member input release is absent from parent provenance")
            if current.input_release_id not in current_input_release_ids:
                raise ReleaseError("current member input release is absent from current provenance")
            yield (
                current.input_release_id,
                current.member_id,
                parent.input_release_id,
                parent.member_id,
            )

    return _column_chunks(rows(), _CROSSWALK_SCHEMA)


def _parent_overlaps(
    members: pl.DataFrame,
    parent_members: pl.DataFrame,
    crosswalk: pl.DataFrame | None,
) -> pl.DataFrame:
    """Distinct ``(component, parent_component_id)`` pairs of exact member overlap.

    ``members`` has ``component``, ``input_release_id`` and ``member_id``;
    ``parent_members`` has ``component_id``, ``input_release_id`` and
    ``member_id``.  A member with a crosswalk row is looked up as its parent
    equivalent only, any other member as itself.
    """
    keyed = members.select("component", *_KEY)
    if crosswalk is not None:
        keyed = keyed.join(crosswalk, on=_KEY, how="left").select(
            "component",
            pl.coalesce("parent_input_release_id", "input_release_id").alias("input_release_id"),
            pl.coalesce("parent_member_id", "member_id").alias("member_id"),
        )
    return (
        keyed.join(
            parent_members.select(pl.col("component_id").alias("parent_component_id"), *_KEY),
            on=_KEY,
            how="inner",
        )
        .select("component", "parent_component_id")
        .unique()
    )


def _component_id(
    association_release_id: str,
    *,
    member_count: int,
    members_sha256: str,
) -> str:
    identity = {
        "schema_version": ASSOCIATION_COMPONENT_SCHEMA_VERSION,
        "association_release_id": association_release_id,
        "member_count": member_count,
        "members_sha256": members_sha256,
    }
    digest = hashlib.sha256(_canonical_json(identity)).hexdigest()
    return f"{ASSOCIATION_COMPONENT_SCHEMA_VERSION}:{digest}"


def _component_member_identity(
    members: Iterable[AssociationComponentMember],
) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for member in members:
        digest.update(_member_line(member.input_release_id, member.member_id))
        count += 1
    return count, f"sha256:{digest.hexdigest()}"


@dataclass(frozen=True)
class AssociationComponent:
    """Exact membership and optional ancestry for one release-scoped component."""

    association_release_id: str
    members: tuple[AssociationComponentMember, ...]
    parent_component_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _content_id(
            self.association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "association_release_id",
        )
        if not isinstance(self.members, (tuple, list)):
            raise ReleaseError("members must be a sequence")
        if not all(isinstance(member, AssociationComponentMember) for member in self.members):
            raise ReleaseError("members must contain AssociationComponentMember values")
        members = tuple(
            sorted(self.members, key=lambda item: (item.input_release_id, item.member_id))
        )
        if not members:
            raise ReleaseError("an association component must contain at least one member")
        if len(set(members)) != len(members):
            raise ReleaseError("association component members must not contain duplicates")
        object.__setattr__(self, "members", members)
        if not isinstance(self.parent_component_ids, (tuple, list)):
            raise ReleaseError("parent_component_ids must be a sequence")
        parents = tuple(
            sorted(
                _content_id(value, ASSOCIATION_COMPONENT_SCHEMA_VERSION, "parent_component_id")
                for value in self.parent_component_ids
            )
        )
        if len(set(parents)) != len(parents):
            raise ReleaseError("parent_component_ids must not contain duplicates")
        object.__setattr__(self, "parent_component_ids", parents)

    @cached_property
    def component_id(self) -> str:
        member_count, members_sha256 = _component_member_identity(self.members)
        return _component_id(
            self.association_release_id,
            member_count=member_count,
            members_sha256=members_sha256,
        )


@dataclass(frozen=True)
class AssociationComponentMembership:
    """One canonical row in a component membership release."""

    association_release_id: str
    component_id: str
    input_release_id: str
    member_id: str
    parent_component_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _content_id(
            self.association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "association_release_id",
        )
        _content_id(self.component_id, ASSOCIATION_COMPONENT_SCHEMA_VERSION, "component_id")
        _text(self.input_release_id, "input_release_id")
        _text(self.member_id, "member_id")
        if not isinstance(self.parent_component_ids, (tuple, list)):
            raise ReleaseError("parent_component_ids must be a sequence")
        parents = tuple(
            sorted(
                _content_id(value, ASSOCIATION_COMPONENT_SCHEMA_VERSION, "parent_component_id")
                for value in self.parent_component_ids
            )
        )
        if len(set(parents)) != len(parents):
            raise ReleaseError("parent_component_ids must not contain duplicates")
        object.__setattr__(self, "parent_component_ids", parents)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationComponentMembership:
        _exact_keys(
            data,
            {
                "schema_version",
                "association_release_id",
                "component_id",
                "input_release_id",
                "member_id",
                "parent_component_ids",
            },
            "association component membership",
        )
        if data["schema_version"] != ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION:
            raise ReleaseError(
                f"schema_version must be {ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION!r}"
            )
        parents = data["parent_component_ids"]
        if not isinstance(parents, list):
            raise ReleaseError("parent_component_ids must be a list")
        return cls(
            association_release_id=data["association_release_id"],
            component_id=data["component_id"],
            input_release_id=data["input_release_id"],
            member_id=data["member_id"],
            parent_component_ids=tuple(parents),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION,
            "association_release_id": self.association_release_id,
            "component_id": self.component_id,
            "input_release_id": self.input_release_id,
            "member_id": self.member_id,
            "parent_component_ids": list(self.parent_component_ids),
        }


def _component_release_identity(
    *,
    association_release_id: str,
    component_count: int,
    membership_count: int,
    memberships_sha256: str,
    parent_component_release_id: str | None,
    provenance: AssociationProvenance,
) -> dict[str, Any]:
    return {
        "schema_version": ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
        "membership_schema_version": ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION,
        "association_release_id": association_release_id,
        "component_count": component_count,
        "membership_count": membership_count,
        "memberships_sha256": memberships_sha256,
        "parent_component_release_id": parent_component_release_id,
        "provenance": provenance.to_dict(),
    }


def _component_release_id(**identity: Any) -> str:
    digest = hashlib.sha256(_canonical_json(_component_release_identity(**identity))).hexdigest()
    return f"{ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION}:{digest}"


@dataclass(frozen=True)
class AssociationComponentReleaseManifest:
    """Content identity and provenance for component membership and lineage."""

    component_release_id: str
    association_release_id: str
    component_count: int
    membership_count: int
    memberships_sha256: str
    parent_component_release_id: str | None
    provenance: AssociationProvenance
    membership_schema_version: str = ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION
    memberships_path: str = _COMPONENT_MEMBERSHIPS

    def __post_init__(self) -> None:
        _content_id(
            self.association_release_id,
            ASSOCIATION_RELEASE_SCHEMA_VERSION,
            "association_release_id",
        )
        if self.membership_schema_version != ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION:
            raise ReleaseError(
                "membership_schema_version must be "
                f"{ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION!r}"
            )
        if self.memberships_path != _COMPONENT_MEMBERSHIPS:
            raise ReleaseError(f"memberships_path must be {_COMPONENT_MEMBERSHIPS!r}")
        for value, name in (
            (self.component_count, "component_count"),
            (self.membership_count, "membership_count"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ReleaseError(f"{name} must be a non-negative integer")
        if self.component_count > self.membership_count:
            raise ReleaseError("component_count must not exceed membership_count")
        _sha256(self.memberships_sha256, "memberships_sha256")
        if self.parent_component_release_id is not None:
            _content_id(
                self.parent_component_release_id,
                ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
                "parent_component_release_id",
            )
        if not isinstance(self.provenance, AssociationProvenance):
            raise ReleaseError("provenance must be AssociationProvenance")
        expected = _component_release_id(
            association_release_id=self.association_release_id,
            component_count=self.component_count,
            membership_count=self.membership_count,
            memberships_sha256=self.memberships_sha256,
            parent_component_release_id=self.parent_component_release_id,
            provenance=self.provenance,
        )
        if self.component_release_id != expected:
            raise ReleaseError("component_release_id does not match the component release identity")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationComponentReleaseManifest:
        _exact_keys(
            data,
            {
                "schema_version",
                "component_release_id",
                "association_release_id",
                "membership_schema_version",
                "memberships_path",
                "component_count",
                "membership_count",
                "memberships_sha256",
                "parent_component_release_id",
                "provenance",
            },
            "association component release manifest",
        )
        if data["schema_version"] != ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION:
            raise ReleaseError(
                f"schema_version must be {ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION!r}"
            )
        provenance = data["provenance"]
        if not isinstance(provenance, Mapping):
            raise ReleaseError("provenance must be an object")
        return cls(
            component_release_id=data["component_release_id"],
            association_release_id=data["association_release_id"],
            component_count=data["component_count"],
            membership_count=data["membership_count"],
            memberships_sha256=data["memberships_sha256"],
            parent_component_release_id=data["parent_component_release_id"],
            provenance=AssociationProvenance.from_mapping(provenance),
            membership_schema_version=data["membership_schema_version"],
            memberships_path=data["memberships_path"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
            "component_release_id": self.component_release_id,
            "association_release_id": self.association_release_id,
            "membership_schema_version": self.membership_schema_version,
            "memberships_path": self.memberships_path,
            "component_count": self.component_count,
            "membership_count": self.membership_count,
            "memberships_sha256": self.memberships_sha256,
            "parent_component_release_id": self.parent_component_release_id,
            "provenance": self.provenance.to_dict(),
        }


def load_association_component_release_manifest(
    directory: str | os.PathLike[str],
) -> AssociationComponentReleaseManifest:
    """Load a component release manifest without reading its membership rows."""
    path = Path(directory).expanduser() / _RELEASE_MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"cannot read association component release manifest: {path}") from exc
    if not isinstance(data, Mapping):
        raise ReleaseError("association component release manifest must be an object")
    return AssociationComponentReleaseManifest.from_mapping(data)


def _finish_component(
    component_id: str,
    association_release_id: str,
    member_count: int,
    member_digest: Any,
) -> None:
    expected = _component_id(
        association_release_id,
        member_count=member_count,
        members_sha256=f"sha256:{member_digest.hexdigest()}",
    )
    if component_id != expected:
        raise ReleaseError("component_id does not match its exact release-scoped membership")


_MEMBERSHIP_KEYS = frozenset(
    {
        "schema_version",
        "association_release_id",
        "component_id",
        "input_release_id",
        "member_id",
        "parent_component_ids",
    }
)


def _validated_component_memberships(
    directory: Path,
    manifest: AssociationComponentReleaseManifest,
    *,
    parent_component_ids: set[str] | None = None,
) -> Iterator[AssociationComponentMembership]:
    """Stream verified membership rows; counts, digests and uniqueness end at EOF.

    Each line must be the canonical spelling of its fields.  The release ID
    must be the manifest's and the input release one of its provenance, and
    a component's ID and lineage are checked once, when the component
    starts, so a member costs one JSON parse and one string comparison.
    """
    path = directory / manifest.memberships_path
    digest = hashlib.sha256()
    release_id = manifest.association_release_id
    input_release_ids = manifest.provenance.input_release_ids
    previous_key: tuple[str, str] | None = None
    current_component_id: str | None = None
    current_parent_ids: tuple[str, ...] = ()
    current_parents_json = "[]"
    current_member_digest = hashlib.sha256()
    current_member_count = 0
    membership_count = 0
    component_count = 0
    # One member in one component: checked at EOF in bounded memory.
    seen_members = _MemberKeys()

    try:
        handle = path.open("rb")
    except OSError as exc:
        raise ReleaseError(f"cannot read association component memberships: {path}") from exc
    with handle, seen_members:
        for line_number, line in enumerate(handle, start=1):
            digest.update(line)
            if not line.endswith(b"\n"):
                raise ReleaseError(
                    f"association component membership line {line_number} is not newline-terminated"
                )
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise ReleaseError(
                    f"association component membership line {line_number} is not valid JSON"
                ) from exc
            if not isinstance(data, dict):
                raise ReleaseError(
                    f"association component membership line {line_number} must be an object"
                )
            _exact_keys(data, _MEMBERSHIP_KEYS, "association component membership")
            if data["schema_version"] != ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION:
                raise ReleaseError(
                    f"schema_version must be {ASSOCIATION_COMPONENT_MEMBERSHIP_SCHEMA_VERSION!r}"
                )
            if data["association_release_id"] != release_id:
                raise ReleaseError(
                    f"association component membership line {line_number} release differs "
                    "from the manifest"
                )
            input_release_id = data["input_release_id"]
            if not isinstance(input_release_id, str) or input_release_id not in input_release_ids:
                raise ReleaseError(
                    f"association component membership line {line_number} input release "
                    "is absent from provenance"
                )
            member_id = _text(data["member_id"], "member_id")
            component_id = data["component_id"]
            if component_id != current_component_id:
                _content_id(component_id, ASSOCIATION_COMPONENT_SCHEMA_VERSION, "component_id")
                if current_component_id is not None:
                    if component_id <= current_component_id:
                        raise ReleaseError(
                            "association component memberships must be strictly ordered by "
                            "component_id, input_release_id, member_id"
                        )
                    _finish_component(
                        current_component_id,
                        release_id,
                        current_member_count,
                        current_member_digest,
                    )
                parents = data["parent_component_ids"]
                if not isinstance(parents, list):
                    raise ReleaseError("parent_component_ids must be a list")
                current_parent_ids = tuple(
                    sorted(
                        _content_id(
                            value, ASSOCIATION_COMPONENT_SCHEMA_VERSION, "parent_component_id"
                        )
                        for value in parents
                    )
                )
                if len(set(current_parent_ids)) != len(current_parent_ids):
                    raise ReleaseError("parent_component_ids must not contain duplicates")
                current_parents_json = _ids_json(current_parent_ids)
                missing = (
                    set(current_parent_ids).difference(parent_component_ids)
                    if parent_component_ids is not None
                    else set()
                )
                if missing:
                    raise ReleaseError("parent_component_ids contains an unknown parent component")
                current_component_id = component_id
                current_member_digest = hashlib.sha256()
                current_member_count = 0
                component_count += 1
                previous_key = None
            elif data["parent_component_ids"] != list(current_parent_ids):
                raise ReleaseError(
                    "parent_component_ids must be identical for every component member"
                )
            if line != _membership_line(
                release_id, component_id, input_release_id, member_id, current_parents_json
            ):
                raise ReleaseError(
                    f"association component membership line {line_number} is not canonical JSON"
                )
            key = (input_release_id, member_id)
            if previous_key is not None and key <= previous_key:
                raise ReleaseError(
                    "association component memberships must be strictly ordered by "
                    "component_id, input_release_id, member_id"
                )
            previous_key = key
            seen_members.append(input_release_id, member_id)
            current_member_digest.update(_member_line(input_release_id, member_id))
            current_member_count += 1
            membership_count += 1
            membership = object.__new__(AssociationComponentMembership)
            membership.__dict__.update(
                association_release_id=release_id,
                component_id=component_id,
                input_release_id=input_release_id,
                member_id=member_id,
                parent_component_ids=current_parent_ids,
            )
            yield membership
        if seen_members.repeated():
            raise ReleaseError("an association member cannot belong to multiple components")

    if current_component_id is not None:
        _finish_component(
            current_component_id,
            release_id,
            current_member_count,
            current_member_digest,
        )
    if component_count != manifest.component_count:
        raise ReleaseError(
            f"component_count mismatch: manifest has {manifest.component_count}, "
            f"memberships have {component_count}"
        )
    if membership_count != manifest.membership_count:
        raise ReleaseError(
            f"membership_count mismatch: manifest has {manifest.membership_count}, "
            f"memberships have {membership_count}"
        )
    actual_digest = f"sha256:{digest.hexdigest()}"
    if actual_digest != manifest.memberships_sha256:
        raise ReleaseError("memberships_sha256 does not match memberships.jsonl")


def _verified_parent_component_ids(
    directory: str | os.PathLike[str],
) -> tuple[AssociationComponentReleaseManifest, set[str]]:
    path = Path(directory).expanduser()
    manifest = load_association_component_release_manifest(path)
    component_ids = {
        membership.component_id for membership in _validated_component_memberships(path, manifest)
    }
    return manifest, component_ids


def iter_association_component_release(
    directory: str | os.PathLike[str],
    *,
    parent_component_directory: str | os.PathLike[str] | None = None,
) -> Iterator[AssociationComponentMembership]:
    """Stream membership rows; checksum, counts, and component IDs validate at EOF."""
    path = Path(directory).expanduser()
    manifest = load_association_component_release_manifest(path)
    parent_component_ids: set[str] | None = None
    if parent_component_directory is not None:
        parent_manifest, parent_component_ids = _verified_parent_component_ids(
            parent_component_directory
        )
        if manifest.parent_component_release_id != parent_manifest.component_release_id:
            raise ReleaseError("parent component release does not match the manifest")
    yield from _validated_component_memberships(
        path,
        manifest,
        parent_component_ids=parent_component_ids,
    )


def verify_association_component_release(
    directory: str | os.PathLike[str],
    *,
    association_release_directory: str | os.PathLike[str] | None = None,
    parent_component_directory: str | os.PathLike[str] | None = None,
) -> AssociationComponentReleaseManifest:
    """Verify a component release and its optional association/parent inputs."""
    path = Path(directory).expanduser()
    manifest = load_association_component_release_manifest(path)
    association_manifest: AssociationReleaseManifest | None = None
    if association_release_directory is not None:
        association_manifest = verify_association_release(association_release_directory)
        if manifest.association_release_id != association_manifest.release_id:
            raise ReleaseError("association release does not match the component manifest")
        if manifest.provenance != association_manifest.provenance:
            raise ReleaseError("component provenance differs from the association release")

    parent_component_ids: set[str] | None = None
    if parent_component_directory is not None:
        parent_manifest, parent_component_ids = _verified_parent_component_ids(
            parent_component_directory
        )
        if manifest.parent_component_release_id != parent_manifest.component_release_id:
            raise ReleaseError("parent component release does not match the manifest")
        if (
            association_manifest is not None
            and association_manifest.parent_release_id != parent_manifest.association_release_id
        ):
            raise ReleaseError(
                "parent component release does not match association release lineage"
            )

    for _ in _validated_component_memberships(
        path,
        manifest,
        parent_component_ids=parent_component_ids,
    ):
        pass
    return manifest


def write_association_component_release(
    components: Iterable[AssociationComponent],
    association_release_directory: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    *,
    parent_component_directory: str | os.PathLike[str] | None = None,
) -> AssociationComponentReleaseManifest:
    """Atomically publish deterministic component membership and lineage.

    Components must be strictly ordered by ``component_id``. Member order is
    canonicalized within each component. A parent component directory is
    required when any component declares lineage.
    """
    association_manifest = verify_association_release(association_release_directory)
    parent_component_release_id: str | None = None
    parent_component_ids: set[str] | None = None
    if parent_component_directory is not None:
        parent_manifest, parent_component_ids = _verified_parent_component_ids(
            parent_component_directory
        )
        if association_manifest.parent_release_id != parent_manifest.association_release_id:
            raise ReleaseError(
                "parent component release does not match association release lineage"
            )
        parent_component_release_id = parent_manifest.component_release_id

    input_release_ids = association_manifest.provenance.input_release_ids
    release_id = association_manifest.release_id
    with publish_directory(directory, what="association component release") as temporary:
        digest = hashlib.sha256()
        component_count = 0
        membership_count = 0
        previous_component_id: str | None = None
        memberships_path = temporary / _COMPONENT_MEMBERSHIPS
        # One member in one component: checked before publication, in bounded
        # memory (spill files in the private build directory).
        with memberships_path.open("xb") as handle, _MemberKeys(temporary) as seen_members:
            for component in components:
                if not isinstance(component, AssociationComponent):
                    raise ReleaseError("components must contain AssociationComponent values")
                if component.association_release_id != association_manifest.release_id:
                    raise ReleaseError(
                        "component association release differs from the input release"
                    )
                component_id = component.component_id
                if previous_component_id is not None and component_id <= previous_component_id:
                    raise ReleaseError(
                        "association components must be strictly ordered by component_id"
                    )
                previous_component_id = component_id
                missing_parents = set(component.parent_component_ids).difference(
                    parent_component_ids or ()
                )
                if component.parent_component_ids and parent_component_ids is None:
                    raise ReleaseError(
                        "parent component release is required when component lineage is present"
                    )
                if missing_parents:
                    raise ReleaseError("parent_component_ids contains an unknown parent component")

                # Repeating lineage on every member keeps one canonical stream.
                parents_json = _ids_json(component.parent_component_ids)
                for member in component.members:
                    if member.input_release_id not in input_release_ids:
                        raise ReleaseError(
                            "component member input release is absent from provenance"
                        )
                    seen_members.append(member.input_release_id, member.member_id)
                    line = _membership_line(
                        release_id,
                        component_id,
                        member.input_release_id,
                        member.member_id,
                        parents_json,
                    )
                    handle.write(line)
                    digest.update(line)
                    membership_count += 1
                component_count += 1
            if seen_members.repeated():
                raise ReleaseError("an association member cannot belong to multiple components")
            handle.flush()
            os.fsync(handle.fileno())

        memberships_sha256 = f"sha256:{digest.hexdigest()}"
        identity = {
            "association_release_id": association_manifest.release_id,
            "component_count": component_count,
            "membership_count": membership_count,
            "memberships_sha256": memberships_sha256,
            "parent_component_release_id": parent_component_release_id,
            "provenance": association_manifest.provenance,
        }
        manifest = AssociationComponentReleaseManifest(
            component_release_id=_component_release_id(**identity),
            **identity,
        )
        write_durable(temporary / _RELEASE_MANIFEST, _canonical_json(manifest.to_dict()) + b"\n")
    return manifest


def _membership_table(
    directory: str | os.PathLike[str],
    *,
    parent_manifest: AssociationComponentReleaseManifest | None = None,
    parent_component_ids: set[str] | None = None,
) -> tuple[AssociationComponentReleaseManifest, pl.DataFrame, pl.DataFrame]:
    """Read and verify a component release in one pass, as columns.

    Returns the manifest, the memberships (``component_id``,
    ``input_release_id``, ``member_id``) and each component's declared
    ``parent_component_ids``.
    """
    path = Path(directory).expanduser()
    manifest = load_association_component_release_manifest(path)
    if (
        parent_manifest is not None
        and manifest.parent_component_release_id != parent_manifest.component_release_id
    ):
        raise ReleaseError("parent component release does not match the manifest")
    lineage: list[tuple[str, tuple[str, ...]]] = []

    def rows() -> Iterator[tuple[str, str, str]]:
        for membership in _validated_component_memberships(
            path, manifest, parent_component_ids=parent_component_ids
        ):
            if not lineage or lineage[-1][0] != membership.component_id:
                lineage.append((membership.component_id, membership.parent_component_ids))
            yield membership.component_id, membership.input_release_id, membership.member_id

    members = _column_chunks(
        rows(), {"component_id": pl.String, "input_release_id": pl.String, "member_id": pl.String}
    )
    declared = pl.DataFrame(
        {
            "component_id": [component for component, _ in lineage],
            "parent_component_ids": [list(parents) for _, parents in lineage],
        },
        schema={"component_id": pl.String, "parent_component_ids": pl.List(pl.String)},
    )
    return manifest, members, declared


def _component_labels(nodes: int, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Connected-component label of every node of an undirected edge list.

    The shared sparse-graph primitive (as in ``fof_match``); Torchsky's
    union-find is private (``torchsky.catalogs._pairs``).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix(
        (np.ones(left.size, dtype=np.int8), (left, right)), shape=(nodes, nodes)
    ).tocsr()
    # Repeated edges were summed: any non-zero entry is one edge.
    graph.data[:] = 1
    _, labels = connected_components(graph, directed=False)
    return labels


def _trusted_member(input_release_id: str, member_id: str) -> AssociationComponentMember:
    # Members of constructed components were checked column-wise.
    member = object.__new__(AssociationComponentMember)
    member.__dict__.update(input_release_id=input_release_id, member_id=member_id)
    return member


def _build_components(
    association_release_id: str,
    sources: pl.DataFrame,
    candidates: pl.DataFrame,
    isolated: pl.DataFrame,
    *,
    parent_members: pl.DataFrame | None = None,
    crosswalk: pl.DataFrame | None = None,
) -> list[AssociationComponent]:
    """Connected components of the ``sources[i]``--``candidates[i]`` edges.

    Every frame has ``input_release_id`` and ``member_id``; ``isolated`` adds
    members that need no edge.  Endpoints are encoded as integers by a Polars
    join, components come from :func:`_component_labels`, and each
    component's member lines, member digest and ID are computed column-wise:
    the only per-component Python steps are two SHA-256 calls and building
    the returned objects.
    """
    _content_id(
        association_release_id, ASSOCIATION_RELEASE_SCHEMA_VERSION, "association_release_id"
    )
    nodes = pl.concat([sources, candidates, isolated]).unique().with_row_index("node")
    if not nodes.height:
        return []
    left = sources.join(nodes, on=_KEY, how="left", maintain_order="left")["node"].to_numpy()
    right = candidates.join(nodes, on=_KEY, how="left", maintain_order="left")["node"].to_numpy()
    labels = _component_labels(nodes.height, left, right)
    members = nodes.select(*_KEY).with_columns(component=pl.Series(labels)).sort("component", *_KEY)
    del nodes, left, right, labels

    names = members["input_release_id"].unique().sort().to_list()
    codes = {_text(name, "input_release_id"): code for code, name in enumerate(names)}
    members = members.with_columns(
        line=pl.concat_str(
            pl.lit('{"input_release_id":'),
            pl.col("input_release_id").replace_strict(
                {name: _json_str(name) for name in names}, return_dtype=pl.String
            ),
            pl.lit(',"member_id":'),
            pl.lit(json_text(members["member_id"], "member_id")),
            pl.lit("}\n"),
        )
    )
    # Each component's members are one block of rows, blocks in label order.
    identity = pl.concat_str(
        pl.lit(f'{{"association_release_id":{_json_str(association_release_id)},"member_count":'),
        pl.col("count").cast(pl.String),
        pl.lit(',"members_sha256":"sha256:'),
        pl.col("lines").map_batches(sha256_hex, return_dtype=pl.String),
        pl.lit(f'","schema_version":"{ASSOCIATION_COMPONENT_SCHEMA_VERSION}"}}'),
    )
    components = (
        members.group_by("component", maintain_order=True)
        .agg(pl.len().alias("count"), pl.col("line").str.join("").alias("lines"))
        .select(
            "component",
            (pl.col("count").cum_sum() - pl.col("count")).alias("start"),
            "count",
            (
                pl.lit(f"{ASSOCIATION_COMPONENT_SCHEMA_VERSION}:")
                + identity.map_batches(sha256_hex, return_dtype=pl.String)
            ).alias("component_id"),
        )
    )
    members = members.drop("line")
    if parent_members is None:
        components = components.with_columns(parents=pl.lit([], dtype=pl.List(pl.String)))
    else:
        overlaps = (
            _parent_overlaps(members, parent_members, crosswalk)
            .group_by("component")
            .agg(pl.col("parent_component_id").sort().alias("parents"))
        )
        components = components.join(overlaps, on="component", how="left").with_columns(
            pl.col("parents").fill_null([])
        )
    components = components.sort("component_id").select("component_id", "start", "count", "parents")
    # Python strings for the members, with one object per input release.
    member_releases = [
        names[code]
        for code in members["input_release_id"]
        .replace_strict(codes, return_dtype=pl.UInt32)
        .to_list()
    ]
    member_ids = members["member_id"].to_list()
    del members
    result = []
    for component_id, begin, count, parents in components.iter_rows():
        end = begin + count
        component = object.__new__(AssociationComponent)
        component.__dict__.update(
            association_release_id=association_release_id,
            members=tuple(map(_trusted_member, member_releases[begin:end], member_ids[begin:end])),
            parent_component_ids=tuple(parents),
            component_id=component_id,
        )
        result.append(component)
    return result


def _additional_members(
    additional_members: Iterable[AssociationComponentMember],
    input_release_ids: tuple[str, ...] | None,
) -> pl.DataFrame:
    def rows() -> Iterator[tuple[str, str]]:
        for member in additional_members:
            if not isinstance(member, AssociationComponentMember):
                raise ReleaseError(
                    "additional_members must contain AssociationComponentMember values"
                )
            if input_release_ids is not None and member.input_release_id not in input_release_ids:
                raise ReleaseError(
                    "additional member input release is absent from association provenance"
                )
            yield member.input_release_id, member.member_id

    return _column_chunks(rows(), _MEMBER_SCHEMA)


def _endpoints(release: str, ids: pl.Series) -> pl.DataFrame:
    return pl.DataFrame({"member_id": ids.cast(pl.String)}).select(
        pl.lit(release, dtype=pl.String).alias("input_release_id"), "member_id"
    )


def construct_association_components(
    association_release_directory: str | os.PathLike[str],
    *,
    source_input_release_id: str,
    candidate_input_release_id: str,
    included_decisions: Iterable[AssociationDecision],
    additional_members: Iterable[AssociationComponentMember] = (),
    parent_component_directory: str | os.PathLike[str] | None = None,
    member_equivalence_directory: str | os.PathLike[str] | None = None,
) -> list[AssociationComponent]:
    """Build deterministic connected components from an association release.

    Endpoint release IDs and included decisions are required so construction
    never guesses catalogue namespaces or scientific acceptance policy. Supply
    inventory members to retain isolated sources and sources whose edges were
    excluded by that policy; connectivity alone does not assert object identity.
    Edges, members and the parent release are held as Polars columns, not
    Python objects, until the components are returned.
    """
    manifest = load_association_release_manifest(association_release_directory)
    endpoint_releases = (
        _text(source_input_release_id, "source_input_release_id"),
        _text(candidate_input_release_id, "candidate_input_release_id"),
    )
    if not set(endpoint_releases).issubset(manifest.provenance.input_release_ids):
        raise ReleaseError("endpoint input release is absent from association provenance")
    try:
        decisions = set(included_decisions)
    except TypeError as exc:
        raise ReleaseError("included_decisions must be an iterable") from exc
    if not all(isinstance(decision, AssociationDecision) for decision in decisions):
        raise ReleaseError("included_decisions must contain AssociationDecision values")

    parent_members: pl.DataFrame | None = None
    crosswalk: pl.DataFrame | None = None
    if member_equivalence_directory is not None and parent_component_directory is None:
        raise ReleaseError("member equivalence requires a parent component release")
    if parent_component_directory is not None:
        parent_manifest, parent_members, _ = _membership_table(parent_component_directory)
        if manifest.parent_release_id != parent_manifest.association_release_id:
            raise ReleaseError(
                "parent component release does not match association release lineage"
            )
        if member_equivalence_directory is not None:
            crosswalk = _equivalence_crosswalk(
                member_equivalence_directory,
                parent_association_release_id=parent_manifest.association_release_id,
                current_association_release_id=manifest.release_id,
                parent_input_release_ids=parent_manifest.provenance.input_release_ids,
                current_input_release_ids=manifest.provenance.input_release_ids,
            )

    isolated = _additional_members(additional_members, manifest.provenance.input_release_ids)
    release = Path(association_release_directory).expanduser()

    def edges() -> Iterator[tuple[str, str]]:
        # one validating pass: the generator raises at EOF on checksum/count errors
        for record in _validated_release_records(release, manifest):
            if record.decision in decisions:
                yield record.source_id, record.candidate_id

    pairs = _column_chunks(edges(), {"source_id": pl.String, "candidate_id": pl.String})
    return _build_components(
        manifest.release_id,
        _endpoints(endpoint_releases[0], pairs["source_id"]),
        _endpoints(endpoint_releases[1], pairs["candidate_id"]),
        isolated,
        parent_members=parent_members,
        crosswalk=crosswalk,
    )


def construct_association_components_from_edge_shards(
    edge_shard_paths: Iterable[str | os.PathLike[str]],
    *,
    association_release_id: str,
    source_input_release_id: str,
    candidate_input_release_id: str,
    source_id_column: str = "source_id",
    candidate_id_column: str = "candidate_id",
    additional_members: Iterable[AssociationComponentMember] = (),
) -> list[AssociationComponent]:
    """Build components from Parquet edge shards instead of an association release.

    Tile campaigns may emit mutual-best edges per tile without publishing a
    monolithic association.v1 release; this unions those shards under the same
    deterministic component-ID contract. Nothing is verified against a release
    manifest: ``association_release_id`` is only the ID the components are
    scoped to, and every edge is included. Only the two ID columns of each
    shard are read, and edges are held as Polars columns.

    Each shard needs ``source_id_column`` and ``candidate_id_column`` holding
    string or integer IDs; integers are spelled exactly (``str(int)``), and
    float columns are rejected because they cannot carry int64 IDs exactly.
    """
    source_release = _text(source_input_release_id, "source_input_release_id")
    candidate_release = _text(candidate_input_release_id, "candidate_input_release_id")
    release_id = _text(association_release_id, "association_release_id")
    src_col = _text(source_id_column, "source_id_column")
    cand_col = _text(candidate_id_column, "candidate_id_column")
    isolated = _additional_members(additional_members, None)

    shards = []
    for path in edge_shard_paths:
        shard = Path(path).expanduser()
        if not shard.is_file():
            raise ReleaseError(f"edge shard not found: {shard}")
        frame = scan_table(shard)
        schema = frame.collect_schema()
        for column in (src_col, cand_col):
            if column not in schema:
                raise ReleaseError(f"edge shard {shard} has no column {column!r}")
            dtype = schema[column]
            if dtype != pl.String and not dtype.is_integer():
                raise ReleaseError(
                    f"edge shard {shard} column {column!r} must hold string or integer IDs, "
                    f"not {dtype}"
                )
        edges = frame.select(
            pl.col(src_col).cast(pl.String).alias("source_id"),
            pl.col(cand_col).cast(pl.String).alias("candidate_id"),
        ).collect()
        empty = pl.any_horizontal(
            pl.col(name).is_null() | (pl.col(name) == "") for name in edges.columns
        )
        if edges.select(empty.any()).item():
            raise ReleaseError(f"empty endpoint id in edge shard {shard}")
        shards.append(edges)
    pairs = (
        pl.concat(shards)
        if shards
        else pl.DataFrame(schema={"source_id": pl.String, "candidate_id": pl.String})
    )
    return _build_components(
        release_id,
        _endpoints(source_release, pairs["source_id"]),
        _endpoints(candidate_release, pairs["candidate_id"]),
        isolated,
    )


def _component_delta_id(
    *,
    parent_association_release_id: str,
    parent_component_release_id: str,
    current_association_release_id: str,
    current_component_release_id: str,
    kind: AssociationComponentDeltaKind,
    parent_component_ids: tuple[str, ...],
    current_component_ids: tuple[str, ...],
) -> str:
    identity = {
        "schema_version": ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION,
        "parent_association_release_id": parent_association_release_id,
        "parent_component_release_id": parent_component_release_id,
        "current_association_release_id": current_association_release_id,
        "current_component_release_id": current_component_release_id,
        "kind": kind.value,
        "parent_component_ids": list(parent_component_ids),
        "current_component_ids": list(current_component_ids),
    }
    return (
        f"{ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION}:"
        f"{hashlib.sha256(_canonical_json(identity)).hexdigest()}"
    )


@dataclass(frozen=True)
class AssociationComponentDelta:
    """One deterministic topology change between release-scoped components."""

    parent_association_release_id: str
    parent_component_release_id: str
    current_association_release_id: str
    current_component_release_id: str
    kind: AssociationComponentDeltaKind
    parent_component_ids: tuple[str, ...]
    current_component_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        for value, schema, name in (
            (
                self.parent_association_release_id,
                ASSOCIATION_RELEASE_SCHEMA_VERSION,
                "parent_association_release_id",
            ),
            (
                self.parent_component_release_id,
                ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
                "parent_component_release_id",
            ),
            (
                self.current_association_release_id,
                ASSOCIATION_RELEASE_SCHEMA_VERSION,
                "current_association_release_id",
            ),
            (
                self.current_component_release_id,
                ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
                "current_component_release_id",
            ),
        ):
            _content_id(value, schema, name)
        if not isinstance(self.kind, AssociationComponentDeltaKind):
            raise ReleaseError("kind is not defined by association component delta.v1")
        for name in ("parent_component_ids", "current_component_ids"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)):
                raise ReleaseError(f"{name} must be a sequence")
            normalized = tuple(
                sorted(
                    _content_id(value, ASSOCIATION_COMPONENT_SCHEMA_VERSION, name)
                    for value in values
                )
            )
            if len(set(normalized)) != len(normalized):
                raise ReleaseError(f"{name} must not contain duplicates")
            object.__setattr__(self, name, normalized)
        counts = (len(self.parent_component_ids), len(self.current_component_ids))
        expected = {
            AssociationComponentDeltaKind.CREATED: (0, 1),
            AssociationComponentDeltaKind.CONTINUED: (1, 1),
            AssociationComponentDeltaKind.RETIRED: (1, 0),
        }
        if self.kind in expected and counts != expected[self.kind]:
            raise ReleaseError(f"{self.kind.value} component delta has invalid endpoint counts")
        if self.kind is AssociationComponentDeltaKind.MERGED and not (
            counts[0] >= 2 and counts[1] == 1
        ):
            raise ReleaseError("merged component delta has invalid endpoint counts")
        if self.kind is AssociationComponentDeltaKind.SPLIT and not (
            counts[0] == 1 and counts[1] >= 2
        ):
            raise ReleaseError("split component delta has invalid endpoint counts")

    @cached_property
    def delta_id(self) -> str:
        return _component_delta_id(
            parent_association_release_id=self.parent_association_release_id,
            parent_component_release_id=self.parent_component_release_id,
            current_association_release_id=self.current_association_release_id,
            current_component_release_id=self.current_component_release_id,
            kind=self.kind,
            parent_component_ids=self.parent_component_ids,
            current_component_ids=self.current_component_ids,
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationComponentDelta:
        _exact_keys(
            data,
            {
                "schema_version",
                "delta_id",
                "parent_association_release_id",
                "parent_component_release_id",
                "current_association_release_id",
                "current_component_release_id",
                "kind",
                "parent_component_ids",
                "current_component_ids",
            },
            "association component delta",
        )
        if data["schema_version"] != ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION:
            raise ReleaseError(
                f"schema_version must be {ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION!r}"
            )
        for name in ("parent_component_ids", "current_component_ids"):
            if not isinstance(data[name], list):
                raise ReleaseError(f"{name} must be a list")
        try:
            kind = AssociationComponentDeltaKind(data["kind"])
        except (TypeError, ValueError) as exc:
            raise ReleaseError("kind is not defined by association component delta.v1") from exc
        delta = cls(
            parent_association_release_id=data["parent_association_release_id"],
            parent_component_release_id=data["parent_component_release_id"],
            current_association_release_id=data["current_association_release_id"],
            current_component_release_id=data["current_component_release_id"],
            kind=kind,
            parent_component_ids=tuple(data["parent_component_ids"]),
            current_component_ids=tuple(data["current_component_ids"]),
        )
        if data["delta_id"] != delta.delta_id:
            raise ReleaseError("delta_id does not match the component delta identity")
        return delta

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION,
            "delta_id": self.delta_id,
            "parent_association_release_id": self.parent_association_release_id,
            "parent_component_release_id": self.parent_component_release_id,
            "current_association_release_id": self.current_association_release_id,
            "current_component_release_id": self.current_component_release_id,
            "kind": self.kind.value,
            "parent_component_ids": list(self.parent_component_ids),
            "current_component_ids": list(self.current_component_ids),
        }


def _classified_component_deltas(
    parent_component_directory: str | os.PathLike[str],
    current_component_directory: str | os.PathLike[str],
    *,
    member_equivalence_directory: str | os.PathLike[str] | None = None,
) -> tuple[
    AssociationComponentReleaseManifest,
    AssociationComponentReleaseManifest,
    list[AssociationComponentDelta],
]:
    parent_manifest, parent_members, parent_lineage = _membership_table(parent_component_directory)
    current_manifest, current_members, declared = _membership_table(
        current_component_directory,
        parent_manifest=parent_manifest,
        parent_component_ids=set(parent_lineage["component_id"].to_list()),
    )
    crosswalk = None
    if member_equivalence_directory is not None:
        crosswalk = _equivalence_crosswalk(
            member_equivalence_directory,
            parent_association_release_id=parent_manifest.association_release_id,
            current_association_release_id=current_manifest.association_release_id,
            parent_input_release_ids=parent_manifest.provenance.input_release_ids,
            current_input_release_ids=current_manifest.provenance.input_release_ids,
        )
    overlaps = _parent_overlaps(
        current_members.rename({"component_id": "component"}), parent_members, crosswalk
    ).rename({"component": "current_component_id"})
    # Each current component's parents and each parent's children, sorted,
    # with an empty list where there are none.
    parents = (
        declared.select(pl.col("component_id").alias("current_component_id"))
        .join(
            overlaps.group_by("current_component_id").agg(
                pl.col("parent_component_id").sort().alias("parents")
            ),
            on="current_component_id",
            how="left",
        )
        .with_columns(pl.col("parents").fill_null([]))
    )
    lineage = declared.join(
        parents, left_on="component_id", right_on="current_component_id", how="left"
    )
    if lineage.select((pl.col("parent_component_ids") != pl.col("parents")).any()).item():
        raise ReleaseError(
            "current component lineage does not match exact parent membership overlap"
        )
    children = (
        parent_lineage.select(pl.col("component_id").alias("parent_component_id"))
        .join(
            overlaps.group_by("parent_component_id").agg(
                pl.col("current_component_id").sort().alias("children")
            ),
            on="parent_component_id",
            how="left",
        )
        .with_columns(pl.col("children").fill_null([]))
    )
    only_child = children.filter(pl.col("children").list.len() == 1).select("parent_component_id")

    def delta(
        kind: AssociationComponentDeltaKind,
        parent_ids: tuple[str, ...],
        current_ids: tuple[str, ...],
    ) -> AssociationComponentDelta:
        return AssociationComponentDelta(
            parent_association_release_id=parent_manifest.association_release_id,
            parent_component_release_id=parent_manifest.component_release_id,
            current_association_release_id=current_manifest.association_release_id,
            current_component_release_id=current_manifest.component_release_id,
            kind=kind,
            parent_component_ids=parent_ids,
            current_component_ids=current_ids,
        )

    kind = AssociationComponentDeltaKind
    count = pl.col("parents").list.len()
    deltas = [
        delta(kind.CREATED, (), (current,))
        for (current,) in parents.filter(count == 0).select("current_component_id").iter_rows()
    ]
    deltas += [
        delta(kind.MERGED, tuple(parent_ids), (current,))
        for current, parent_ids in parents.filter(count > 1).iter_rows()
    ]
    continued = parents.filter(count == 1).with_columns(
        pl.col("parents").list.first().alias("parent_component_id")
    )
    deltas += [
        delta(kind.CONTINUED, (parent,), (current,))
        for current, parent in continued.join(only_child, on="parent_component_id", how="semi")
        .select("current_component_id", "parent_component_id")
        .iter_rows()
    ]
    size = pl.col("children").list.len()
    deltas += [
        delta(kind.RETIRED, (parent,), ())
        for (parent,) in children.filter(size == 0).select("parent_component_id").iter_rows()
    ]
    deltas += [
        delta(kind.SPLIT, (parent,), tuple(child_ids))
        for parent, child_ids in children.filter(size > 1).iter_rows()
    ]
    return parent_manifest, current_manifest, sorted(deltas, key=lambda item: item.delta_id)


def classify_association_component_deltas(
    parent_component_directory: str | os.PathLike[str],
    current_component_directory: str | os.PathLike[str],
    *,
    member_equivalence_directory: str | os.PathLike[str] | None = None,
) -> list[AssociationComponentDelta]:
    """Classify exact or explicitly equivalent member overlap."""
    return _classified_component_deltas(
        parent_component_directory,
        current_component_directory,
        member_equivalence_directory=member_equivalence_directory,
    )[2]


def _component_delta_release_identity(
    *,
    parent_association_release_id: str,
    parent_component_release_id: str,
    current_association_release_id: str,
    current_component_release_id: str,
    delta_count: int,
    deltas_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": ASSOCIATION_COMPONENT_DELTA_RELEASE_SCHEMA_VERSION,
        "delta_schema_version": ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION,
        "parent_association_release_id": parent_association_release_id,
        "parent_component_release_id": parent_component_release_id,
        "current_association_release_id": current_association_release_id,
        "current_component_release_id": current_component_release_id,
        "delta_count": delta_count,
        "deltas_sha256": deltas_sha256,
    }


def _component_delta_release_id(**identity: Any) -> str:
    digest = hashlib.sha256(
        _canonical_json(_component_delta_release_identity(**identity))
    ).hexdigest()
    return f"{ASSOCIATION_COMPONENT_DELTA_RELEASE_SCHEMA_VERSION}:{digest}"


@dataclass(frozen=True)
class AssociationComponentDeltaReleaseManifest:
    """Content identity for a deterministic component delta artifact."""

    delta_release_id: str
    parent_association_release_id: str
    parent_component_release_id: str
    current_association_release_id: str
    current_component_release_id: str
    delta_count: int
    deltas_sha256: str
    delta_schema_version: str = ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION
    deltas_path: str = _COMPONENT_DELTAS

    def __post_init__(self) -> None:
        if self.delta_schema_version != ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION:
            raise ReleaseError(
                f"delta_schema_version must be {ASSOCIATION_COMPONENT_DELTA_SCHEMA_VERSION!r}"
            )
        if self.deltas_path != _COMPONENT_DELTAS:
            raise ReleaseError(f"deltas_path must be {_COMPONENT_DELTAS!r}")
        for value, schema, name in (
            (
                self.parent_association_release_id,
                ASSOCIATION_RELEASE_SCHEMA_VERSION,
                "parent_association_release_id",
            ),
            (
                self.parent_component_release_id,
                ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
                "parent_component_release_id",
            ),
            (
                self.current_association_release_id,
                ASSOCIATION_RELEASE_SCHEMA_VERSION,
                "current_association_release_id",
            ),
            (
                self.current_component_release_id,
                ASSOCIATION_COMPONENT_RELEASE_SCHEMA_VERSION,
                "current_component_release_id",
            ),
        ):
            _content_id(value, schema, name)
        if isinstance(self.delta_count, bool) or not isinstance(self.delta_count, int):
            raise ReleaseError("delta_count must be a non-negative integer")
        if self.delta_count < 0:
            raise ReleaseError("delta_count must be a non-negative integer")
        _sha256(self.deltas_sha256, "deltas_sha256")
        expected = _component_delta_release_id(
            parent_association_release_id=self.parent_association_release_id,
            parent_component_release_id=self.parent_component_release_id,
            current_association_release_id=self.current_association_release_id,
            current_component_release_id=self.current_component_release_id,
            delta_count=self.delta_count,
            deltas_sha256=self.deltas_sha256,
        )
        if self.delta_release_id != expected:
            raise ReleaseError(
                "delta_release_id does not match the component delta release identity"
            )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> AssociationComponentDeltaReleaseManifest:
        _exact_keys(
            data,
            {
                "schema_version",
                "delta_release_id",
                "delta_schema_version",
                "deltas_path",
                "parent_association_release_id",
                "parent_component_release_id",
                "current_association_release_id",
                "current_component_release_id",
                "delta_count",
                "deltas_sha256",
            },
            "association component delta release manifest",
        )
        if data["schema_version"] != ASSOCIATION_COMPONENT_DELTA_RELEASE_SCHEMA_VERSION:
            raise ReleaseError(
                f"schema_version must be {ASSOCIATION_COMPONENT_DELTA_RELEASE_SCHEMA_VERSION!r}"
            )
        return cls(
            delta_release_id=data["delta_release_id"],
            parent_association_release_id=data["parent_association_release_id"],
            parent_component_release_id=data["parent_component_release_id"],
            current_association_release_id=data["current_association_release_id"],
            current_component_release_id=data["current_component_release_id"],
            delta_count=data["delta_count"],
            deltas_sha256=data["deltas_sha256"],
            delta_schema_version=data["delta_schema_version"],
            deltas_path=data["deltas_path"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ASSOCIATION_COMPONENT_DELTA_RELEASE_SCHEMA_VERSION,
            "delta_release_id": self.delta_release_id,
            "delta_schema_version": self.delta_schema_version,
            "deltas_path": self.deltas_path,
            "parent_association_release_id": self.parent_association_release_id,
            "parent_component_release_id": self.parent_component_release_id,
            "current_association_release_id": self.current_association_release_id,
            "current_component_release_id": self.current_component_release_id,
            "delta_count": self.delta_count,
            "deltas_sha256": self.deltas_sha256,
        }


def load_association_component_delta_release_manifest(
    directory: str | os.PathLike[str],
) -> AssociationComponentDeltaReleaseManifest:
    """Load a component delta manifest without reading its delta rows."""
    path = Path(directory).expanduser() / _RELEASE_MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReleaseError(f"cannot read association component delta manifest: {path}") from exc
    if not isinstance(data, Mapping):
        raise ReleaseError("association component delta release manifest must be an object")
    return AssociationComponentDeltaReleaseManifest.from_mapping(data)


def _validated_component_deltas(
    directory: Path,
    manifest: AssociationComponentDeltaReleaseManifest,
) -> Iterator[AssociationComponentDelta]:
    path = directory / manifest.deltas_path
    digest = hashlib.sha256()
    previous_id: str | None = None
    count = 0
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise ReleaseError(f"cannot read association component deltas: {path}") from exc
    with handle:
        for line_number, line in enumerate(handle, start=1):
            digest.update(line)
            if not line.endswith(b"\n"):
                raise ReleaseError(
                    f"association component delta line {line_number} is not newline-terminated"
                )
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise ReleaseError(
                    f"association component delta line {line_number} is not valid JSON"
                ) from exc
            if not isinstance(data, Mapping):
                raise ReleaseError(
                    f"association component delta line {line_number} must be an object"
                )
            delta = AssociationComponentDelta.from_mapping(data)
            _require_canonical(line, delta.to_dict(), "association component delta", line_number)
            for field in (
                "parent_association_release_id",
                "parent_component_release_id",
                "current_association_release_id",
                "current_component_release_id",
            ):
                if getattr(delta, field) != getattr(manifest, field):
                    raise ReleaseError(
                        f"association component delta line {line_number} endpoint differs "
                        "from the manifest"
                    )
            if previous_id is not None and delta.delta_id <= previous_id:
                raise ReleaseError(
                    "association component deltas must be strictly ordered by delta_id"
                )
            previous_id = delta.delta_id
            count += 1
            yield delta
    if count != manifest.delta_count:
        raise ReleaseError(
            f"delta_count mismatch: manifest has {manifest.delta_count}, deltas have {count}"
        )
    actual_digest = f"sha256:{digest.hexdigest()}"
    if actual_digest != manifest.deltas_sha256:
        raise ReleaseError("deltas_sha256 does not match deltas.jsonl")


def iter_association_component_delta_release(
    directory: str | os.PathLike[str],
) -> Iterator[AssociationComponentDelta]:
    """Stream delta rows; checksum and count validation complete at EOF."""
    path = Path(directory).expanduser()
    manifest = load_association_component_delta_release_manifest(path)
    yield from _validated_component_deltas(path, manifest)


def verify_association_component_delta_release(
    directory: str | os.PathLike[str],
    *,
    parent_component_directory: str | os.PathLike[str] | None = None,
    current_component_directory: str | os.PathLike[str] | None = None,
    member_equivalence_directory: str | os.PathLike[str] | None = None,
) -> AssociationComponentDeltaReleaseManifest:
    """Verify a delta artifact and, when supplied, its component endpoints.

    With both endpoints the classification is recomputed; it then needs the
    ``member_equivalence_directory`` the deltas were made with, if any.
    """
    if member_equivalence_directory is not None and (
        parent_component_directory is None or current_component_directory is None
    ):
        raise ReleaseError("member equivalence requires both component releases")
    path = Path(directory).expanduser()
    manifest = load_association_component_delta_release_manifest(path)
    actual = list(_validated_component_deltas(path, manifest))
    expected: list[AssociationComponentDelta] | None = None
    if parent_component_directory is not None and current_component_directory is not None:
        # classification reads and verifies both endpoints exactly once
        parent_manifest, current_manifest, expected = _classified_component_deltas(
            parent_component_directory,
            current_component_directory,
            member_equivalence_directory=member_equivalence_directory,
        )
    else:
        if parent_component_directory is not None:
            parent_manifest = verify_association_component_release(parent_component_directory)
        if current_component_directory is not None:
            current_manifest = verify_association_component_release(current_component_directory)
    if parent_component_directory is not None and (
        manifest.parent_association_release_id != parent_manifest.association_release_id
        or manifest.parent_component_release_id != parent_manifest.component_release_id
    ):
        raise ReleaseError("parent component release does not match the delta manifest")
    if current_component_directory is not None and (
        manifest.current_association_release_id != current_manifest.association_release_id
        or manifest.current_component_release_id != current_manifest.component_release_id
    ):
        raise ReleaseError("current component release does not match the delta manifest")
    if expected is not None and actual != expected:
        raise ReleaseError("component deltas do not match exact endpoint membership overlap")
    return manifest


def write_association_component_delta_release(
    parent_component_directory: str | os.PathLike[str],
    current_component_directory: str | os.PathLike[str],
    directory: str | os.PathLike[str],
    *,
    member_equivalence_directory: str | os.PathLike[str] | None = None,
) -> AssociationComponentDeltaReleaseManifest:
    """Atomically publish deterministic deltas for two verified endpoints."""
    parent_manifest, current_manifest, deltas = _classified_component_deltas(
        parent_component_directory,
        current_component_directory,
        member_equivalence_directory=member_equivalence_directory,
    )
    with publish_directory(directory, what="association component delta") as temporary:
        digest = hashlib.sha256()
        deltas_path = temporary / _COMPONENT_DELTAS
        with deltas_path.open("xb") as handle:
            for delta in deltas:
                line = _canonical_json(delta.to_dict()) + b"\n"
                handle.write(line)
                digest.update(line)
            handle.flush()
            os.fsync(handle.fileno())
        identity = {
            "parent_association_release_id": parent_manifest.association_release_id,
            "parent_component_release_id": parent_manifest.component_release_id,
            "current_association_release_id": current_manifest.association_release_id,
            "current_component_release_id": current_manifest.component_release_id,
            "delta_count": len(deltas),
            "deltas_sha256": f"sha256:{digest.hexdigest()}",
        }
        manifest = AssociationComponentDeltaReleaseManifest(
            delta_release_id=_component_delta_release_id(**identity),
            **identity,
        )
        write_durable(temporary / _RELEASE_MANIFEST, _canonical_json(manifest.to_dict()) + b"\n")
    return manifest
