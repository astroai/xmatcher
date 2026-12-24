"""Source-conserving sparse candidates and per-source association alternatives.

Candidate connectivity is not physical identity. Fixed-radius searches describe
only the declared search region; callers supply uncertainty/motion bounds and
scientific likelihoods before adopting associations.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path

import polars as pl

from ..exceptions import OptionError
from ..io_utils import FrameLike, to_lazy
from ..matchers import MatchSpec
from ..out_of_core import match_to_output
from ..request import MatchRequest
from ..sources import CatalogueSource
from .release_io import (
    ReleaseError,
    canonical_json,
    content_id,
    count_rows,
    file_sha256,
    json_object,
    off_sky,
    publish_directory,
    read_manifest,
    scan_table,
    strictly_sorted,
    table_digest,
    verify_table,
    write_durable,
)

# v2: prefixed file checksums, no score semantics (pairs carry no score), and
# verified namespace-order, epoch and survey-pair invariants.
_SCHEMA = "xmatch.candidates.release.v2"
# The columns of sources.parquet: those kept of the source inventory, and the degree.
_INVENTORY_SCHEMA = {
    "source_id": pl.String,
    "release_namespace": pl.String,
    "native_id": pl.String,
    "native_id_type": pl.String,
    "ra_deg": pl.Float64,
    "dec_deg": pl.Float64,
    "epoch_jyear": pl.Float64,
}
_PAIR_SCHEMA = {
    "source_id": pl.String,
    "candidate_id": pl.String,
    "source_namespace": pl.String,
    "candidate_namespace": pl.String,
    "sep_arcsec": pl.Float64,
    "evaluation_epoch_jyear": pl.Float64,
}
_TABLES = {
    "sources.parquet": {**_INVENTORY_SCHEMA, "candidate_count": pl.UInt64},
    "candidates.parquet": _PAIR_SCHEMA,
}
# A separation's last bits come from the platform's trigonometry, so the
# identity leaves the column out and verification recomputes it.
_OUTSIDE_IDENTITY = {"sources.parquet": (), "candidates.parquet": ("sep_arcsec",)}
_SEPARATION_TOLERANCE_ARCSEC = 1e-6


def write_candidate_release(
    directory: str | Path,
    sources: Sequence[CatalogueSource],
    *,
    radius_arcsec: float = 1.0,
    target_epoch: float | None = None,
    memory_budget_bytes: int = 1024**3,
    partition_order: str | int = "auto",
    survey_pairs: Iterable[tuple[str, str]] | None = None,
    provenance: dict | None = None,
) -> dict:
    """Publish all admissible pairs plus an inventory including isolated sources.

    Inputs must be local and release-namespaced. ``memory_budget_bytes`` (1 GiB
    by default) sizes the match's batches; more candidate pairs than it holds
    are a warning. It is not an RSS guarantee for Polars scans/sorts. Target-epoch searches require explicit finite motion
    on rows whose reference epoch differs. Raw positions remain in the source
    inventory. No probability or adopted physical identity is manufactured.
    """
    from .observations import check_epochs, source_inventory, validate_source_inventory

    output = Path(directory).expanduser()
    if not sources or any(not source.is_local for source in sources):
        raise ReleaseError("sources must contain local CatalogueSource inputs")
    if any(source.frame.lower() != "icrs" for source in sources):
        raise ReleaseError(
            "candidate releases require ICRS coordinates; transform other frames first"
        )
    if (
        isinstance(radius_arcsec, bool)
        or not isinstance(radius_arcsec, (int, float))
        or not math.isfinite(radius_arcsec)
        or not 0 < radius_arcsec <= 180 * 3600
    ):
        raise OptionError("radius_arcsec must be finite and in (0, 648000]")
    if (
        isinstance(memory_budget_bytes, bool)
        or not isinstance(memory_budget_bytes, int)
        or memory_budget_bytes < 1024
    ):
        raise OptionError("memory_budget_bytes must be at least 1024")
    if target_epoch is not None and (
        isinstance(target_epoch, bool)
        or not isinstance(target_epoch, (int, float))
        or not math.isfinite(target_epoch)
        or target_epoch <= 0
    ):
        raise OptionError("target_epoch must be a finite positive Julian year")
    # JSON spells 3 and 3.0 differently, and the identity hashes JSON.
    radius_arcsec = float(radius_arcsec)
    target_epoch = None if target_epoch is None else float(target_epoch)
    provenance = json_object(provenance or {}, "provenance")
    raw_namespaces = [source.release_namespace for source in sources]
    if any(not isinstance(value, str) or not value.strip() for value in raw_namespaces):
        raise ReleaseError("every source needs a release_namespace")
    namespaces = [str(value) for value in raw_namespaces]
    if len(set(namespaces)) != len(namespaces):
        raise ReleaseError("release_namespace must be unique across sources")
    ordered = sorted(zip(namespaces, sources, strict=True), key=lambda item: item[0])
    namespaces = [name for name, _ in ordered]
    combinations = list(itertools.combinations(namespaces, 2))
    if survey_pairs is not None:
        requested = {tuple(sorted(pair)) for pair in survey_pairs}
        if not requested <= set(combinations):
            raise OptionError("survey_pairs must name distinct registered release namespaces")
        combinations = sorted(requested)
    with publish_directory(output, what="candidate release") as temporary:
        scratch = temporary / "scratch"
        scratch.mkdir()
        normalized: dict[str, CatalogueSource] = {}
        inventories = []
        for index, (namespace, source) in enumerate(ordered):
            inventory = source_inventory(source)
            if invalid := count_rows(inventory, off_sky()):
                raise ReleaseError(
                    f"{namespace} has {invalid:,} sources without valid coordinates (a finite "
                    "right ascension and a declination within 90 degrees): remove them first"
                )
            motion_fields = {
                "pm_ra_column": source.pm_ra_column,
                "pm_dec_column": source.pm_dec_column,
                "parallax_column": source.parallax_column,
                "radial_velocity_column": source.radial_velocity_column,
            }
            motion_aliases = {
                key: f"_candidate_{key}" for key, name in motion_fields.items() if name
            }
            # Source IDs are hashed once per source, into this scratch
            # inventory; the match input and sources.parquet both read it.
            hashed = scratch / f"inventory-{index}.parquet"
            inventory.select(
                *_INVENTORY_SCHEMA,
                *[
                    pl.col("native").struct.field(name).alias(motion_aliases[key])
                    for key, name in motion_fields.items()
                    if name
                ],
            ).sink_parquet(hashed, engine="streaming")
            validate_source_inventory(hashed)
            check_epochs(source, hashed)
            inventories.append(scan_table(hashed).select(*_INVENTORY_SCHEMA))
            path = scratch / f"input-{index}.parquet"
            scan_table(hashed).select(
                "source_id",
                "release_namespace",
                "ra_deg",
                "dec_deg",
                "epoch_jyear",
                *motion_aliases.values(),
            ).sink_parquet(path, engine="streaming")
            normalized[namespace] = dataclasses.replace(
                source,
                path=path,
                _frame=None,
                id_column="source_id",
                ra_column="ra_deg",
                dec_column="dec_deg",
                epoch_column="epoch_jyear"
                if source.epoch_column or source.epoch is not None
                else None,
                epoch_unit="jyear",
                **motion_aliases,
            )
        pair_paths = []
        statistics = []
        for index, (left_namespace, right_namespace) in enumerate(combinations):
            left, right = normalized[left_namespace], normalized[right_namespace]
            raw_path = scratch / f"matches-{index}.parquet"
            request = MatchRequest(
                left.path,
                right.path,
                spec=MatchSpec(
                    radius_arcsec=radius_arcsec,
                    matches="all",
                    target_epoch=target_epoch,
                    require_motion=target_epoch is not None,
                ),
                engine="fast",
                output_file=raw_path,
                memory_budget_bytes=memory_budget_bytes,
                partition_order=partition_order,
                scratch_dir=scratch,
            )
            statistics.append(match_to_output(request, left, right, resumable=False))
            pair_path = scratch / f"pairs-{index}.parquet"
            scan_table(raw_path).select(
                "source_id",
                pl.col("source_id_2").alias("candidate_id"),
                pl.col("release_namespace").alias("source_namespace"),
                pl.col("release_namespace_2").alias("candidate_namespace"),
                "sep_arcsec",
                pl.lit(target_epoch, dtype=pl.Float64).alias("evaluation_epoch_jyear"),
            ).sink_parquet(pair_path, engine="streaming")
            pair_paths.append(pair_path)
        pairs = (
            pl.concat([scan_table(path) for path in pair_paths])
            if pair_paths
            else pl.LazyFrame(schema=_PAIR_SCHEMA)
        )
        pairs.sort("source_id", "candidate_id").sink_parquet(
            temporary / "candidates.parquet", engine="streaming"
        )
        pairs = scan_table(temporary / "candidates.parquet")
        endpoints = (
            pl.concat(
                [pairs.select("source_id"), pairs.select(pl.col("candidate_id").alias("source_id"))]
            )
            .group_by("source_id")
            .agg(pl.len().cast(pl.UInt64).alias("candidate_count"))
        )
        pl.concat(inventories).join(endpoints, on="source_id", how="left").with_columns(
            pl.col("candidate_count").fill_null(0)
        ).sort("source_id").sink_parquet(temporary / "sources.parquet", engine="streaming")
        files = {
            name: {
                "content": table_digest(temporary / name, omit=_OUTSIDE_IDENTITY[name]),
                "rows": scan_table(temporary / name)
                .select(pl.len())
                .collect(engine="streaming")
                .item(),
                "sha256": file_sha256(temporary / name),
            }
            for name in _OUTSIDE_IDENTITY
        }
        manifest = {
            "schema_version": _SCHEMA,
            "source_count": files["sources.parquet"]["rows"],
            "candidate_count": files["candidates.parquet"]["rows"],
            "input_release_ids": namespaces,
            "files": files,
            "parameters": {
                "radius_arcsec": radius_arcsec,
                "target_epoch": target_epoch,
                "survey_pairs": combinations,
            },
            "association_state": "unevaluated_candidates",
            "provenance": provenance,
            "execution": statistics,
        }
        manifest = json.loads(canonical_json(manifest))
        manifest["release_id"] = content_id(_SCHEMA, _identity(manifest))
        write_durable(
            temporary / "manifest.json",
            (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode(),
        )
        shutil.rmtree(scratch)
        manifest = verify_candidate_release(temporary)
    return manifest


_MANIFEST_KEYS = {
    "schema_version",
    "release_id",
    "source_count",
    "candidate_count",
    "input_release_ids",
    "files",
    "parameters",
    "association_state",
    "provenance",
    "execution",
}


def _identity(manifest: dict) -> dict:
    """The manifest minus its ID, the run's statistics and the checksums of the files' bytes."""
    kept = {key: value for key, value in manifest.items() if key not in {"release_id", "execution"}}
    kept["files"] = {
        name: {key: value for key, value in entry.items() if key != "sha256"}
        for name, entry in manifest["files"].items()
    }
    return kept


def _verified_parameters(manifest: dict) -> tuple[float, float | None, list[tuple[str, str]]]:
    namespaces = manifest["input_release_ids"]
    if (
        not isinstance(namespaces, list)
        or not namespaces
        or any(not isinstance(name, str) or not name.strip() for name in namespaces)
        or namespaces != sorted(set(namespaces))
    ):
        raise ReleaseError("input_release_ids must be sorted, unique release namespaces")
    parameters = manifest["parameters"]
    if not isinstance(parameters, dict) or set(parameters) != {
        "radius_arcsec",
        "target_epoch",
        "survey_pairs",
    }:
        raise ReleaseError("unexpected candidate release parameters")
    radius = parameters["radius_arcsec"]
    if (
        isinstance(radius, bool)
        or not isinstance(radius, (int, float))
        or not math.isfinite(radius)
        or not 0 < radius <= 648000
    ):
        raise ReleaseError("invalid candidate release radius")
    epoch = parameters["target_epoch"]
    if epoch is not None and (
        isinstance(epoch, bool)
        or not isinstance(epoch, (int, float))
        or not math.isfinite(epoch)
        or epoch <= 0
    ):
        raise ReleaseError("target_epoch must be null or a finite positive Julian year")
    raw_pairs = parameters["survey_pairs"]
    if not isinstance(raw_pairs, list) or any(
        not isinstance(pair, list)
        or len(pair) != 2
        or not all(isinstance(name, str) for name in pair)
        for pair in raw_pairs
    ):
        raise ReleaseError("survey_pairs must be a list of namespace pairs")
    pairs = [(left, right) for left, right in raw_pairs]
    if pairs != sorted(set(pairs)) or not set(pairs) <= set(itertools.combinations(namespaces, 2)):
        raise ReleaseError(
            "survey_pairs must be sorted, unique (smaller, larger) pairs of input_release_ids"
        )
    return float(radius), epoch, pairs


def _separation_arcsec(ra1: str, dec1: str, ra2: str, dec2: str) -> pl.Expr:
    """Great-circle separation of two positions in degrees (Vincenty's formula)."""
    delta = (pl.col(ra2) - pl.col(ra1)).radians()
    lat1, lat2 = pl.col(dec1).radians(), pl.col(dec2).radians()
    east = lat2.cos() * delta.sin()
    north = lat1.cos() * lat2.sin() - lat1.sin() * lat2.cos() * delta.cos()
    along = lat1.sin() * lat2.sin() + lat1.cos() * lat2.cos() * delta.cos()
    return pl.arctan2((east**2 + north**2).sqrt(), along).degrees() * 3600.0


def verify_candidate_release(directory: str | Path) -> dict:
    """Verify a candidate release's payload and its documented invariants.

    Checks the file checksums, exact columns, row counts and content digests,
    the content identity, the parameters (finite radius, a null or finite
    positive target epoch, survey pairs drawn from the input namespaces), that
    both tables are sorted without null or repeated IDs, source coordinates,
    endpoint referential integrity, that every pair's source side has the
    lexicographically smaller namespace and belongs to a declared survey pair,
    and that every row's ``evaluation_epoch_jyear`` is the release's target
    epoch. Without a target epoch every separation is recomputed. Raises
    :class:`~xmatcher.releases.release_io.ReleaseError`.
    """
    root = Path(directory).expanduser()
    manifest = read_manifest(root, _SCHEMA, _MANIFEST_KEYS, "candidate release")
    files = manifest["files"]
    if (
        not isinstance(files, dict)
        or set(files) != set(_TABLES)
        or any(
            not isinstance(entry, dict) or set(entry) != {"content", "rows", "sha256"}
            for entry in files.values()
        )
    ):
        raise ReleaseError(
            f"candidate release files must be {sorted(_TABLES)}, each with content, rows and sha256"
        )
    for name, columns in _TABLES.items():
        verify_table(root / name, name, columns, omit=_OUTSIDE_IDENTITY[name], **files[name])
    if manifest["release_id"] != content_id(_SCHEMA, _identity(manifest)):
        raise ReleaseError("candidate release manifest identity mismatch")
    if (
        manifest["source_count"] != files["sources.parquet"]["rows"]
        or manifest["candidate_count"] != files["candidates.parquet"]["rows"]
    ):
        raise ReleaseError("candidate release summary count mismatch")
    if manifest["association_state"] != "unevaluated_candidates":
        raise ReleaseError("association_state must be 'unevaluated_candidates'")
    if not isinstance(manifest["provenance"], dict):
        raise ReleaseError("provenance must be an object")
    radius, target_epoch, survey_pairs = _verified_parameters(manifest)
    if not strictly_sorted(root / "sources.parquet", ["source_id"]):
        raise ReleaseError("sources.parquet must be sorted by source_id, each present once")
    if not strictly_sorted(root / "candidates.parquet", ["source_id", "candidate_id"]):
        raise ReleaseError(
            "candidates.parquet must be sorted by (source_id, candidate_id), each pair present once"
        )
    sources, pairs = (
        scan_table(root / "sources.parquet"),
        scan_table(root / "candidates.parquet"),
    )
    if count_rows(sources, pl.col("native_id").is_null() | pl.col("native_id_type").is_null()):
        raise ReleaseError("candidate release source has no native ID")
    if count_rows(sources, ~pl.col("release_namespace").is_in(manifest["input_release_ids"])):
        raise ReleaseError("candidate release source outside input_release_ids")
    if count_rows(sources, off_sky()):
        raise ReleaseError("candidate release source without valid coordinates")
    endpoints = pl.concat(
        [pairs.select("source_id"), pairs.select(pl.col("candidate_id").alias("source_id"))]
    )
    if (
        endpoints.join(sources.select("source_id"), on="source_id", how="anti")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("unknown candidate release endpoint")
    joined = pairs.join(
        sources.select(
            "source_id",
            pl.col("release_namespace").alias("_actual_source"),
            pl.col("ra_deg").alias("_source_ra"),
            pl.col("dec_deg").alias("_source_dec"),
        ),
        on="source_id",
        how="left",
    ).join(
        sources.select(
            pl.col("source_id").alias("candidate_id"),
            pl.col("release_namespace").alias("_actual_candidate"),
            pl.col("ra_deg").alias("_candidate_ra"),
            pl.col("dec_deg").alias("_candidate_dec"),
        ),
        on="candidate_id",
        how="left",
    )
    invalid = (
        joined.select(
            (
                pl.col("source_id").is_null()
                | pl.col("candidate_id").is_null()
                | pl.col("source_namespace").is_null()
                | pl.col("candidate_namespace").is_null()
                | (pl.col("source_id") == pl.col("candidate_id"))
                | (pl.col("source_namespace") != pl.col("_actual_source"))
                | (pl.col("candidate_namespace") != pl.col("_actual_candidate"))
                | (pl.col("source_namespace") == pl.col("candidate_namespace"))
                | pl.col("sep_arcsec").is_null()
                | ~pl.col("sep_arcsec").is_finite()
                | ~pl.col("sep_arcsec").is_between(0, radius)
            ).any()
        )
        .collect(engine="streaming")
        .item()
    )
    if invalid:
        raise ReleaseError("invalid candidate separation or endpoint namespace")
    if target_epoch is None:
        expected = _separation_arcsec(
            "_source_ra", "_source_dec", "_candidate_ra", "_candidate_dec"
        )
        difference = (pl.col("sep_arcsec") - expected).abs()
        if count_rows(joined, difference > _SEPARATION_TOLERANCE_ARCSEC):
            raise ReleaseError("sep_arcsec differs from the separation of the source positions")
    if (
        pairs.select((pl.col("source_namespace") >= pl.col("candidate_namespace")).any())
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("candidate pair source namespace must sort before its candidate's")
    declared = pl.LazyFrame(
        {
            "source_namespace": [left for left, _ in survey_pairs],
            "candidate_namespace": [right for _, right in survey_pairs],
        },
        schema={"source_namespace": pl.String, "candidate_namespace": pl.String},
    )
    if (
        pairs.join(declared, on=["source_namespace", "candidate_namespace"], how="anti")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("candidate pair outside the declared survey_pairs")
    epoch = pl.col("evaluation_epoch_jyear")
    wrong_epoch = epoch.is_not_null() if target_epoch is None else epoch.ne_missing(target_epoch)
    if pairs.select(wrong_epoch.any()).collect(engine="streaming").item():
        raise ReleaseError("evaluation_epoch_jyear differs from the release target_epoch")
    counts = endpoints.group_by("source_id").agg(pl.len().cast(pl.UInt64).alias("_actual_count"))
    invalid_count = (
        sources.join(counts, on="source_id", how="left")
        .select(
            (
                pl.col("candidate_count").is_null()
                | (pl.col("candidate_count") != pl.col("_actual_count").fill_null(0))
            ).any()
        )
        .collect(engine="streaming")
        .item()
    )
    if invalid_count:
        raise ReleaseError("source candidate_count mismatch")
    return manifest


def normalize_candidate_hypotheses(
    sources: FrameLike,
    candidates: FrameLike,
    *,
    candidate_namespace: str,
    log_weight_column: str = "log_weight",
    no_match_log_weight: float = 0.0,
) -> pl.LazyFrame:
    """Normalize explicitly supplied log weights with a no-match alternative.

    These are alternatives within one named target survey, not a global
    one-to-one assignment or a blend model. Release pairs are oriented against
    that target; observations from distinct surveys must not compete as if only
    one survey could observe a source. Pair-only inputs without namespace columns
    must already represent exactly the declared target population.
    Weights must incorporate the caller's declared likelihood and
    priors (including search/coverage selection). No-match means no counterpart
    in that declared candidate population. Normalization is not calibration.
    """
    if not isinstance(candidate_namespace, str) or not candidate_namespace.strip():
        raise OptionError("candidate_namespace must explicitly identify the target population")
    inventory = to_lazy(sources)
    raw_pairs = to_lazy(candidates)
    namespace_columns = {"source_namespace", "candidate_namespace"}
    names = set(raw_pairs.collect_schema().names())
    if namespace_columns & names:
        if not namespace_columns <= names or "release_namespace" not in inventory.collect_schema():
            raise ReleaseError(
                "namespaced pairs require complete namespace columns and inventory namespaces"
            )
        if count_rows(inventory, pl.col("release_namespace").is_null()):
            raise ReleaseError("inventory release_namespace must not be null")
        target_in_inventory = (
            inventory.select((pl.col("release_namespace") == candidate_namespace).any())
            .collect(engine="streaming")
            .item()
        )
        pair_count = raw_pairs.select(pl.len()).collect(engine="streaming").item()
        target_in_pairs = (
            raw_pairs.select(
                (
                    (pl.col("source_namespace") == candidate_namespace)
                    | (pl.col("candidate_namespace") == candidate_namespace)
                ).any()
            )
            .collect(engine="streaming")
            .item()
        )
        if not target_in_inventory and pair_count and not target_in_pairs:
            raise ReleaseError("candidate_namespace is absent from the supplied namespace evidence")
        endpoints = pl.concat(
            [
                raw_pairs.select(
                    pl.col("source_id").alias("endpoint_id"),
                    pl.col("source_namespace").alias("endpoint_namespace"),
                ),
                raw_pairs.select(
                    pl.col("candidate_id").alias("endpoint_id"),
                    pl.col("candidate_namespace").alias("endpoint_namespace"),
                ),
            ]
        )
        actual_namespaces = inventory.select(
            pl.col("source_id").alias("endpoint_id"),
            pl.col("release_namespace").alias("actual_namespace"),
        )
        if (
            endpoints.join(actual_namespaces, on="endpoint_id", how="left")
            .filter(
                pl.col("endpoint_namespace").is_null()
                | pl.col("actual_namespace").is_null()
                | (pl.col("endpoint_namespace") != pl.col("actual_namespace"))
            )
            .select(pl.len())
            .collect(engine="streaming")
            .item()
        ):
            raise ReleaseError("candidate endpoint namespace differs from its inventory namespace")
        forward = raw_pairs.filter(pl.col("candidate_namespace") == candidate_namespace).select(
            "source_id", "candidate_id", log_weight_column
        )
        reverse = raw_pairs.filter(pl.col("source_namespace") == candidate_namespace).select(
            pl.col("candidate_id").alias("source_id"),
            pl.col("source_id").alias("candidate_id"),
            log_weight_column,
        )
        raw_pairs = pl.concat([forward, reverse])
        inventory = inventory.filter(pl.col("release_namespace") != candidate_namespace)
    inventory = inventory.select("source_id")
    pairs = raw_pairs.select(
        "source_id", "candidate_id", pl.col(log_weight_column).cast(pl.Float64).alias("log_weight")
    )
    if (
        isinstance(no_match_log_weight, bool)
        or not isinstance(no_match_log_weight, (int, float))
        or math.isnan(no_match_log_weight)
        or no_match_log_weight == math.inf
    ):
        raise OptionError("no-match log weight must be finite or negative infinity")
    if (
        inventory.select(
            pl.col("source_id").is_null().any() | pl.col("source_id").is_duplicated().any()
        )
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("source IDs must be unique and non-null")
    invalid = (
        pairs.select(
            (
                pl.col("log_weight").is_null()
                | pl.col("log_weight").is_nan()
                | (pl.col("log_weight") == math.inf)
                | pl.col("source_id").is_null()
                | pl.col("candidate_id").is_null()
            ).any()
        )
        .collect(engine="streaming")
        .item()
    )
    if invalid:
        raise ReleaseError("candidate endpoints and log weights must be valid")
    if (
        pairs.join(inventory, on="source_id", how="anti")
        .select(pl.len())
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("candidate references an unknown source")
    if (
        pairs.select(pl.struct("source_id", "candidate_id").is_duplicated().any())
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("duplicate candidate hypothesis")
    no_match = inventory.with_columns(
        pl.lit(None, dtype=pairs.collect_schema()["candidate_id"]).alias("candidate_id"),
        pl.lit(no_match_log_weight, dtype=pl.Float64).alias("log_weight"),
    )
    alternatives = pl.concat([pairs, no_match]).with_columns(
        pl.col("log_weight").max().over("source_id").alias("_max_weight")
    )
    if (
        alternatives.select((pl.col("_max_weight") == -math.inf).any())
        .collect(engine="streaming")
        .item()
    ):
        raise ReleaseError("every source needs at least one finite log weight")
    alternatives = alternatives.with_columns(
        (pl.col("log_weight") - pl.col("_max_weight")).exp().alias("_weight")
    )
    return (
        alternatives.with_columns(
            (pl.col("_weight") / pl.col("_weight").sum().over("source_id")).alias("probability"),
            pl.when(pl.col("candidate_id").is_null())
            .then(pl.lit("no_match"))
            .otherwise(pl.lit("counterpart"))
            .alias("hypothesis_kind"),
            pl.lit("assumed_prior_posterior").alias("score_semantics"),
            pl.lit(candidate_namespace).alias("candidate_namespace"),
        )
        .drop("_max_weight", "_weight")
        .sort("source_id", "candidate_id")
    )
