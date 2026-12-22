#!/usr/bin/env python
"""Time observation, candidate and association release building on synthetic data.

Each step uses the public API only, so the same script times any checkout
(``PYTHONPATH=<checkout>/src``).  Keep it single-threaded on a shared machine::

    OMP_NUM_THREADS=2 POLARS_MAX_THREADS=2 pixi run python scripts/bench_releases.py \\
        --rows 200000 --json release-timings.json

Steps (rows = ``--rows``):

- ``observations.*``: inventory and three-band photometry of one catalogue,
  then a release with three bands and one evidence mapping, and its check;
- ``candidates.release``: two catalogues of ``--candidate-rows`` rows each
  (the spill matcher dominates this step);
- ``association.*``: components of ``rows`` random edges read from a Parquet
  shard, their component release and its check; an association release of
  ``--association-records`` records, a child release of the same size with
  a parent component release, the child's components with lineage, and the
  delta release between the two.

Each line also prints the process's peak resident memory so far. The peak
only grows, so the step that raises it is the one that needed more.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from xmatcher import CatalogueResolver
from xmatcher.releases.association import (
    AssociationDecision,
    AssociationProvenance,
    AssociationRecord,
    ScoreSemantics,
    construct_association_components,
    construct_association_components_from_edge_shards,
    verify_association_component_release,
    write_association_component_delta_release,
    write_association_component_release,
    write_association_release,
)
from xmatcher.releases.candidates import write_candidate_release
from xmatcher.releases.observations import (
    normalize_photometry,
    source_inventory,
    verify_observation_release,
    write_observation_release,
)
from xmatcher.sources import CatalogueSource

_BANDS = "gri"


def _peak_mib() -> float:
    """The process's peak resident memory so far (ru_maxrss is bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _timed(results: dict[str, float], name: str, step: Callable[[], Any]) -> Any:
    start = time.perf_counter()
    value = step()
    results[name] = round(time.perf_counter() - start, 3)
    print(f"{name:42s} {results[name]:9.3f} s  peak {_peak_mib():7.0f} MiB", flush=True)
    return value


def _catalogue(path: Path, rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {
        "id": np.arange(rows, dtype=np.int64) * 3 + seed,
        "ra": rng.uniform(0, 360, rows),
        "dec": np.degrees(np.arcsin(rng.uniform(-1, 1, rows))),
        "z": rng.uniform(0, 3, rows),
    }
    for band in _BANDS:
        data[f"{band}_flux"] = rng.normal(10, 3, rows)
        data[f"{band}_err"] = rng.uniform(0.1, 1, rows)
    pl.DataFrame(data).write_parquet(path)


def _observations(work: Path, rows: int, results: dict[str, float]) -> None:
    path = work / "catalogue.parquet"
    _catalogue(path, rows, 1)
    source = CatalogueResolver().resolve_source(
        str(path),
        {
            "id_column": "id",
            "ra_column": "ra",
            "dec_column": "dec",
            "release_namespace": "bench:optical",
            "photometry": [
                {
                    "passband": f"bench:{band}",
                    "value_column": f"{band}_flux",
                    "error_column": f"{band}_err",
                    "unit": "uJy",
                }
                for band in _BANDS
            ],
            "property_evidence": [
                {"property": "z", "value_column": "z", "category": "measured", "method": "m"}
            ],
        },
    )
    _timed(results, "observations.inventory", lambda: source_inventory(source).collect())
    _timed(results, "observations.photometry_3band", lambda: normalize_photometry(source).collect())
    release = work / "observations"
    _timed(
        results,
        "observations.release_3band",
        lambda: write_observation_release(release, [source], provenance={}),
    )
    _timed(results, "observations.verify", lambda: verify_observation_release(release))


def _candidates(work: Path, rows: int, results: dict[str, float]) -> None:
    rng = np.random.default_rng(2)
    ra = rng.uniform(0, 360, rows)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, rows)))
    sources = [
        CatalogueSource(
            name=name,
            is_local=True,
            id_column="id",
            ra_column="ra",
            dec_column="dec",
            epoch=2016.0,
            release_namespace=f"bench/{name}",
            _frame=pl.DataFrame({"id": np.arange(rows), "ra": ra + shift, "dec": dec}).lazy(),
        )
        for name, shift in (("a", 0.0), ("b", 1e-5))
    ]
    _timed(
        results,
        "candidates.release",
        lambda: write_candidate_release(work / "candidates", sources, radius_arcsec=1.0),
    )


def _records(pairs: np.ndarray, provenance: AssociationProvenance) -> list[AssociationRecord]:
    records = [
        AssociationRecord(
            evidence_id=f"e{index}",
            source_id=f"s{left}",
            candidate_id=f"c{right}",
            method="bench",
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
        for index, (left, right) in enumerate(pairs.tolist())
    ]
    return sorted(records, key=lambda record: record.association_id)


def _association(work: Path, rows: int, records: int, results: dict[str, float]) -> None:
    rng = np.random.default_rng(3)
    provenance = AssociationProvenance(("cat:a", "cat:b"), "bench", "sha256:" + "0" * 64)
    tiny = write_association_release(
        _records(np.array([[0, 0]]), provenance), work / "tiny", provenance=provenance
    )
    shard = work / "edges.parquet"
    pl.DataFrame(
        {"source_id": rng.integers(0, rows, rows), "candidate_id": rng.integers(0, rows, rows)}
    ).write_parquet(shard)
    components = _timed(
        results,
        "association.edge_shard_components",
        lambda: construct_association_components_from_edge_shards(
            [shard],
            association_release_id=tiny.release_id,
            source_input_release_id="cat:a",
            candidate_input_release_id="cat:b",
        ),
    )
    _timed(
        results,
        "association.component_release_write",
        lambda: write_association_component_release(
            components, work / "tiny", work / "edge-components"
        ),
    )
    _timed(
        results,
        "association.component_release_verify",
        lambda: verify_association_component_release(work / "edge-components"),
    )

    pairs = rng.integers(0, records, (records, 2))
    parent_records = _records(pairs, provenance)
    parent = _timed(
        results,
        "association.release_write",
        lambda: write_association_release(parent_records, work / "parent", provenance=provenance),
    )
    moved = pairs.copy()
    moved[: records // 10, 1] = rng.integers(0, records, records // 10)
    child_records = _records(moved, provenance)
    write_association_release(
        child_records, work / "child", provenance=provenance, parent_release_id=parent.release_id
    )
    endpoints = {"source_input_release_id": "cat:a", "candidate_input_release_id": "cat:b"}
    parent_components = construct_association_components(
        work / "parent", included_decisions=[AssociationDecision.SELECTED], **endpoints
    )
    write_association_component_release(
        parent_components, work / "parent", work / "parent-components"
    )
    child_components = _timed(
        results,
        "association.components_with_lineage",
        lambda: construct_association_components(
            work / "child",
            included_decisions=[AssociationDecision.SELECTED],
            parent_component_directory=work / "parent-components",
            **endpoints,
        ),
    )
    write_association_component_release(
        child_components,
        work / "child",
        work / "child-components",
        parent_component_directory=work / "parent-components",
    )
    _timed(
        results,
        "association.delta_release_write",
        lambda: write_association_component_delta_release(
            work / "parent-components", work / "child-components", work / "deltas"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--candidate-rows", type=int, default=20_000)
    parser.add_argument("--association-records", type=int, default=50_000)
    parser.add_argument("--json", type=Path, help="write the timings here")
    args = parser.parse_args(argv)
    results: dict[str, float] = {}
    work = Path(tempfile.mkdtemp(prefix="bench-releases-"))
    try:
        _observations(work, args.rows, results)
        if args.candidate_rows:
            _candidates(work, args.candidate_rows, results)
        _association(work, args.rows, args.association_records, results)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if args.json is not None:
        args.json.write_text(
            json.dumps({"parameters": vars(args) | {"json": str(args.json)}, "seconds": results})
            + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
