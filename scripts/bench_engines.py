#!/usr/bin/env python
"""Correctness-checked benchmarks of the pairwise matching engines.

Every timed run is checked before its time is reported:

* ``identity``: a catalogue matched with itself must return exactly the
  identity pairs (``matches="best"``).
* ``offset``: counterparts displaced by 0.1" per axis among as many unrelated
  sources (``matches="best"``); every engine must return the pairs ``fast``
  returns, and the fraction of true pairs recovered is reported.
* ``crowded``: about two sources per match disc (``matches="all"``); every
  engine must return the pairs ``fast`` returns.
* ``scaled-positional-errors``: per-row errors of 0.05"-0.5" and displacements drawn from them
  (``match_method="scaled-positional-errors"``, ``matches="best"``); as ``offset``.
* ``wide``: ``CrossMatch.crossmatch`` on Parquet files with 200 extra
  columns, whole and projected to the matched columns (``fast`` only).
* ``cli``: ``xmatcher match`` end to end on Parquet files (a subprocess).

Ray starts only when ``--engines`` names it. ``--json`` writes the results;
``--baseline`` compares medians with an earlier ``--json`` file and fails
when one is more than ``--tolerance`` times slower.

Examples::

    pixi run python scripts/bench_engines.py --sizes 2k --n-warmup 0 --n-timed 1
    pixi run python scripts/bench_engines.py --sizes 10k,100k --engines fast,astropy,ray
    pixi run python scripts/bench_engines.py --workloads wide,cli --json bench.json
    pixi run python scripts/bench_engines.py --baseline bench.json --tolerance 1.5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from xmatcher import CrossMatch  # noqa: E402
from xmatcher.matchers import MatchSpec, sky_match  # noqa: E402
from xmatcher.sources import CatalogueSource  # noqa: E402

ENGINES = ("fast", "astropy", "torchsky", "ray")
WORKLOADS = ("identity", "offset", "crowded", "scaled-positional-errors", "wide", "cli")
_ARCSEC = 1.0 / 3600.0
_WIDE_COLUMNS = 200

Pairs = tuple[tuple[int, int], ...]


def _src(errors: bool = False) -> CatalogueSource:
    extra = {"ra_err_column": "err", "dec_err_column": "err"} if errors else {}
    return CatalogueSource(
        name="synthetic", is_local=True, ra_column="ra", dec_column="dec", **extra
    )


def _patch(n: int, density: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """``n`` uniform positions at ``density`` per square degree, |dec| <= 60."""
    side = min(math.sqrt(n / density), 120.0)
    return rng.uniform(0.0, side, n), rng.uniform(-side / 2.0, side / 2.0, n)


def _pairs(result: pl.DataFrame) -> Pairs:
    return tuple(sorted(result.select("id", "id_2").iter_rows()))


def _counterparts(n: int, density: float, sigma_arcsec: np.ndarray | float, seed: int):
    """Left sources, and right = displaced counterparts (ids 0..n-1) + n unrelated."""
    rng = np.random.default_rng(seed)
    ra, dec = _patch(n, density, rng)
    sigma = np.broadcast_to(np.asarray(sigma_arcsec, dtype=float), (n,))
    d_ra = rng.normal(0.0, 1.0, n) * sigma * _ARCSEC / np.cos(np.radians(dec))
    d_dec = rng.normal(0.0, 1.0, n) * sigma * _ARCSEC
    bg_ra, bg_dec = _patch(n, density, rng)
    left = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "err": sigma})
    right = pl.DataFrame(
        {
            "id": np.arange(2 * n),
            "ra": np.r_[ra + d_ra, bg_ra],
            "dec": np.r_[dec + d_dec, bg_dec],
            "err": np.r_[sigma, rng.uniform(0.05, 0.5, n)],
        }
    )
    return left, right


class Case:
    """One sky_match workload: frames, spec, and how to check a result."""

    def __init__(self, left, right, spec, *, errors=False, expected=None, truth=None):
        self.left, self.right, self.spec = left.lazy(), right.lazy(), spec
        self.source = _src(errors)
        self.expected: Pairs | None = expected
        self.truth = truth

    def run(self, engine: str) -> pl.DataFrame:
        return sky_match(
            self.source, self.source, self.left, self.right, self.spec, engine=engine
        ).collect()

    def check(self, engine: str, result: pl.DataFrame) -> dict[str, float]:
        pairs = _pairs(result)
        if self.expected is None:  # the first engine (fast) sets the reference
            self.expected = pairs
        elif pairs != self.expected:
            raise AssertionError(
                f"{engine} returned {len(pairs)} pairs; the reference has {len(self.expected)}"
            )
        if self.truth is None:
            return {}
        found = sum(1 for left, right in pairs if left == right)
        return {"recall": found / self.truth}


def _case(workload: str, n: int, radius: float, density: float, seed: int) -> Case:
    if workload == "identity":
        rng = np.random.default_rng(seed)
        ra, dec = _patch(n, density, rng)
        frame = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec})
        spec = MatchSpec(radius_arcsec=radius, matches="best")
        return Case(frame, frame, spec, expected=tuple((i, i) for i in range(n)))
    if workload == "offset":
        left, right = _counterparts(n, density, 0.1, seed)
        spec = MatchSpec(radius_arcsec=radius, matches="best")
        return Case(left, right, spec, truth=n)
    if workload == "crowded":
        # About two sources per match disc: pi R^2 rho = 2.
        crowded = 2.0 / (math.pi * (radius * _ARCSEC) ** 2)
        left, right = _counterparts(n, crowded, 0.1, seed)
        spec = MatchSpec(radius_arcsec=radius, matches="all")
        return Case(left, right, spec)
    if workload == "scaled-positional-errors":
        rng = np.random.default_rng(seed + 1)
        left, right = _counterparts(n, density, rng.uniform(0.05, 0.5, n), seed)
        spec = MatchSpec(
            radius_arcsec=radius, match_method="scaled-positional-errors", matches="best"
        )
        return Case(left, right, spec, errors=True, truth=n)
    raise ValueError(workload)


def _timed(
    run: Callable[[], object],
    check: Callable[[object], dict[str, float]],
    n_warmup: int,
    n_timed: int,
) -> tuple[list[float], object, dict[str, float]]:
    """Time ``run``; ``check`` every result (untimed) and return the last one's metrics."""
    durations: list[float] = []
    result: object = None
    metrics: dict[str, float] = {}
    for iteration in range(n_warmup + n_timed):
        started = time.perf_counter()
        result = run()
        elapsed = time.perf_counter() - started
        metrics = check(result)
        if iteration >= n_warmup:
            durations.append(elapsed)
    return durations, result, metrics


def _record(workload, size, engine, durations, **extra) -> dict[str, object]:
    median = float(np.median(durations))
    return {
        "workload": workload,
        "size": size,
        "engine": engine,
        "median_s": median,
        "min_s": min(durations),
        "max_s": max(durations),
        "rows_per_s": size / median if median > 0 else math.inf,
        **extra,
    }


def _sky_workload(workload, size, engines, args) -> list[dict[str, object]]:
    case = _case(workload, size, args.radius, args.density, seed=size)
    records = []
    for engine in engines:

        def run(engine: str = engine) -> pl.DataFrame:
            return case.run(engine)

        def check(result: object, engine: str = engine) -> dict[str, float]:
            assert isinstance(result, pl.DataFrame)
            return case.check(engine, result)

        durations, result, metrics = _timed(run, check, args.n_warmup, args.n_timed)
        assert isinstance(result, pl.DataFrame)
        records.append(_record(workload, size, engine, durations, pairs=result.height, **metrics))
    return records


def _files(size: int, density: float, tmp: Path) -> tuple[Path, Path, list[str]]:
    left, right = _counterparts(size, density, 0.1, seed=size)
    rng = np.random.default_rng(size + 7)
    payload = {f"c{k:03d}": rng.normal(size=1) for k in range(_WIDE_COLUMNS)}
    paths = (tmp / "left.parquet", tmp / "right.parquet")
    for frame, path in zip((left, right), paths, strict=True):
        frame.with_columns(
            pl.lit(float(v[0])).alias(name) for name, v in payload.items()
        ).write_parquet(path)
    return paths[0], paths[1], ["id", "ra", "dec"]


def _wide_workload(size, args, tmp: Path) -> list[dict[str, object]]:
    left, right, kept = _files(size, args.density, tmp)
    cm = CrossMatch()
    records = []
    for label, columns in (("whole", None), ("projected", kept)):
        params = {"columns_1": columns, "columns_2": columns} if columns else {}

        def run(params=params) -> pl.DataFrame:
            result = cm.crossmatch(left, right, radius_arcsec=args.radius, engine="fast", **params)
            assert isinstance(result, pl.DataFrame)
            return result

        width = 2 * len(kept) + 1 if columns else 2 * (_WIDE_COLUMNS + 4) + 1

        def check(result: object, label: str = label, width: int = width) -> dict[str, float]:
            assert isinstance(result, pl.DataFrame)
            if result.width != width:
                raise AssertionError(f"wide/{label}: {result.width} columns, expected {width}")
            return {}

        durations, result, _ = _timed(run, check, args.n_warmup, args.n_timed)
        assert isinstance(result, pl.DataFrame)
        records.append(_record("wide", size, f"fast/{label}", durations, pairs=result.height))
    return records


def _cli_workload(size, args, tmp: Path) -> list[dict[str, object]]:
    left, right, _ = _files(size, args.density, tmp)
    out = tmp / "out.parquet"
    command = [sys.executable, "-m", "xmatcher", "match", str(left), str(right)]
    command += ["-r", str(args.radius), "--engine", "fast", "-o", str(out)]
    env = {**os.environ, "PYTHONPATH": str(_PROJECT_ROOT / "src")}

    def run() -> int:
        done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
        if done.returncode:
            raise AssertionError(f"xmatcher match exited {done.returncode}: {done.stderr[-400:]}")
        return pl.scan_parquet(out).select(pl.len()).collect().item()

    durations, pairs, _ = _timed(run, lambda _: {}, args.n_warmup, args.n_timed)
    return [_record("cli", size, "fast", durations, pairs=pairs)]


def _parse_list(raw: str, allowed: tuple[str, ...], what: str) -> list[str]:
    values = [token.strip() for token in raw.split(",") if token.strip()]
    unknown = sorted(set(values) - set(allowed))
    if unknown or not values:
        raise ValueError(f"{what}: choose from {', '.join(allowed)} (got {raw!r})")
    return values


def _parse_sizes(raw: str) -> list[int]:
    sizes = []
    for token in raw.split(","):
        value = token.strip().lower()
        multiplier = {"k": 1_000, "m": 1_000_000}.get(value[-1:], 1)
        if multiplier > 1:
            value = value[:-1]
        try:
            size = int(value) * multiplier
        except ValueError as exc:
            raise ValueError(f"invalid size token: {token!r}") from exc
        if size <= 0:
            raise ValueError(f"sizes must be positive: {token!r}")
        sizes.append(size)
    return sizes


def _regressions(records, baseline_path: Path, tolerance: float) -> list[str]:
    baseline = {
        (r["workload"], r["size"], r["engine"]): r["median_s"]
        for r in json.loads(baseline_path.read_text())["results"]
    }
    slow = []
    for record in records:
        before = baseline.get((record["workload"], record["size"], record["engine"]))
        if before and record["median_s"] > tolerance * before:
            slow.append(
                f"{record['workload']}/{record['size']}/{record['engine']}: "
                f"{record['median_s']:.4f}s against {before:.4f}s"
            )
    return slow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sizes", default="1k,10k,100k", help="Sizes; k/m suffixes accepted.")
    parser.add_argument("--engines", default="fast", help=f"Engines: {', '.join(ENGINES)}.")
    parser.add_argument(
        "--workloads",
        default="identity,offset,crowded,scaled-positional-errors",
        help=f"Workloads: {', '.join(WORKLOADS)}.",
    )
    parser.add_argument("--radius", type=float, default=1.0, help="Match radius (arcsec).")
    parser.add_argument("--density", type=float, default=1000.0, help="Sources per deg².")
    parser.add_argument("--n-warmup", type=int, default=1, help="Warm-up runs per case.")
    parser.add_argument("--n-timed", type=int, default=3, help="Timed runs per case.")
    parser.add_argument("--json", type=Path, help="Write the results to this JSON file.")
    parser.add_argument("--baseline", type=Path, help="Compare with an earlier --json file.")
    parser.add_argument(
        "--tolerance", type=float, default=2.0, help="Allowed slowdown against --baseline."
    )
    args = parser.parse_args(argv)
    try:
        sizes = _parse_sizes(args.sizes)
        engines = _parse_list(args.engines, ENGINES, "--engines")
        workloads = _parse_list(args.workloads, WORKLOADS, "--workloads")
    except ValueError as exc:
        parser.error(str(exc))
    if not (math.isfinite(args.radius) and args.radius > 0):
        parser.error("--radius must be finite and positive")
    if not (math.isfinite(args.density) and args.density > 0):
        parser.error("--density must be finite and positive")
    if args.n_warmup < 0 or args.n_timed < 1:
        parser.error("--n-warmup must be >= 0 and --n-timed >= 1")
    if not args.tolerance >= 1.0:
        parser.error("--tolerance must be at least 1")
    # The reference pairs come from fast, so it runs first.
    engines = ["fast", *(e for e in engines if e != "fast")]

    started_ray = False
    if "ray" in engines:
        import ray  # noqa: PLC0415

        if not ray.is_initialized():
            address = os.environ.get("RAY_ADDRESS")
            ray.init(
                address=address or None,
                include_dashboard=False,
                logging_level=40,
                **({} if address else {"num_cpus": 2}),
            )
            started_ray = True

    records: list[dict[str, object]] = []
    failures = 0
    header = (
        f"{'Workload':>24} {'Size':>9} {'Engine':>15} {'Median':>9} {'Pairs':>9} {'Rows/s':>11}"
    )
    print(f'radius={args.radius:g}" density={args.density:g}/deg² n={args.n_timed}')
    print(header)
    print("-" * len(header))
    try:
        for workload in workloads:
            for size in sizes:
                try:
                    with tempfile.TemporaryDirectory(prefix="xmatcher-bench-") as tmp:
                        if workload == "wide":
                            new = _wide_workload(size, args, Path(tmp))
                        elif workload == "cli":
                            new = _cli_workload(size, args, Path(tmp))
                        else:
                            new = _sky_workload(workload, size, engines, args)
                except Exception as exc:  # noqa: BLE001 - report and count every failure
                    failures += 1
                    print(f"{workload:>24} {size:>9,} FAILED: {exc}", file=sys.stderr)
                    continue
                for r in new:
                    recall = f"  recall={r['recall']:.4f}" if "recall" in r else ""
                    print(
                        f"{r['workload']:>24} {r['size']:>9,} {r['engine']:>15} "
                        f"{r['median_s']:>8.4f}s {r['pairs']:>9,} {r['rows_per_s']:>11,.0f}{recall}"
                    )
                records += new
    finally:
        if started_ray:
            import ray  # noqa: PLC0415

            ray.shutdown()
    if args.json:
        args.json.write_text(
            json.dumps({"radius_arcsec": args.radius, "results": records}, indent=1)
        )
    slow = _regressions(records, args.baseline, args.tolerance) if args.baseline else []
    for line in slow:
        print(f"slower than baseline: {line}", file=sys.stderr)
    print(f"failures={failures} regressions={len(slow)}")
    return 1 if failures or slow else 0


if __name__ == "__main__":
    sys.exit(main())
