"""Shared pytest fixtures and hooks for the xmatcher test suite."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from .test_real_catalogues import allwise_csv, gaia_csv, usno_csv  # noqa: F401

# Global accumulator for benchmark results, populated by test_benchmarks.py.
BENCH_RESULTS: list[dict] = []


@pytest.fixture(autouse=True)
def _isolate_disk_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite independent of the host's free space.

    The production sync/union guard defaults to 10 GiB, but CI runners and
    small volumes can sit below that; failing every mirror test there would
    test the runner, not the code.  Tests that exercise the guard pass
    ``min_free_gb`` explicitly, so the default is disabled for the suite.
    """
    monkeypatch.setenv("XMATCHER_MIN_FREE_GB", "0")


@pytest.fixture(autouse=True)
def _isolate_storage_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep xmatcher tests independent of the user's storage configuration."""
    monkeypatch.setattr("xmatcher.user_config.user_config_path", lambda: tmp_path / "xmatcher.yaml")
    for var in ("XMATCHER_CACHE_ROOT", "XMATCHER_OUTPUT_ROOT", "XMATCHER_COMMUNITY_ROOTS"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _isolate_ray_cluster(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[None]:
    """Keep the Ray engines off the user's CANFAR cluster and real Ray token.

    Discovery reads ``~/.canfar/lab/ray`` and the token ``~/.ray/auth_token``;
    without this a developer with a running cluster would send test tasks to
    it.  Ray's own token cache is left alone: tests never join a real
    remote cluster.
    """
    from xmatcher import ray_cluster

    home = tmp_path_factory.mktemp("ray-cluster")
    token = home / "ray-auth-token"
    token.write_text("test-token")
    monkeypatch.setattr(ray_cluster, "canfar_ray_home", lambda: home / "canfar-lab-ray")
    monkeypatch.setattr(ray_cluster, "ray_token_path", lambda environ=None: token)
    monkeypatch.setattr(ray_cluster, "_reset_ray_token_cache", lambda: None)
    isolated = (
        "CANFAR_RAY_JOBS_ADDRESS",
        "RAY_AUTH_TOKEN",
        "RAY_AUTH_TOKEN_PATH",
        ray_cluster.MAX_IN_FLIGHT_ENV,
        ray_cluster.STALL_SECONDS_ENV,
        ray_cluster.RUNTIME_ENV_ENV,
    )
    for var in isolated:
        monkeypatch.delenv(var, raising=False)
    yield
    # use_ray_token() sets RAY_AUTH_TOKEN_PATH directly, which monkeypatch
    # does not undo.  Left set, it reached the next module-scoped ray.init()
    # (set up before this fixture), whose cluster then expected the test
    # token while this process sent the one Ray had cached: InvalidAuthToken.
    # monkeypatch, torn down after this, restores any value set beforehand.
    for var in isolated:
        os.environ.pop(var, None)


# --------------------------------------------------------------------------- #
# Custom CLI options
# --------------------------------------------------------------------------- #
def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-stilts",
        action="store_true",
        default=False,
        help="Include STILTS engine in benchmark comparisons.",
    )


# --------------------------------------------------------------------------- #
# Pretty-print benchmark table at session end
# --------------------------------------------------------------------------- #
def _aggregate(results: list[dict]) -> dict:
    groups: dict = {}
    for r in results:
        key = (r["scenario"], r["radius"])
        groups.setdefault(key, []).append(r)
    return groups


def _sep_max_deviation(results: list[dict]) -> str:
    baseline_seps = None
    for r in results:
        if r["engine"] == "astropy" and r.get("result") is not None:
            baseline_seps = r["result"].sort("_bench_left_row")["sep_arcsec"].to_numpy()
            break
    if baseline_seps is None:
        return ""

    parts = []
    for r in results:
        if r["engine"] == "astropy" or r.get("result") is None or not r["matches"]:
            continue
        engine_seps = r["result"].sort("_bench_left_row")["sep_arcsec"].to_numpy()
        if len(engine_seps) != len(baseline_seps):
            parts.append(f"{r['engine']}:count-diff")
            continue
        diff_arcsec = np.abs(engine_seps - baseline_seps)
        max_uas = float(diff_arcsec.max()) * 1e6
        parts.append(f"{r['engine']}:{max_uas:.1f}µas")
    return " | ".join(parts) if parts else ""


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if not BENCH_RESULTS:
        return

    groups = _aggregate(BENCH_RESULTS)
    astropy_times: dict = {}
    for key, entries in groups.items():
        for e in entries:
            if e["engine"] == "astropy":
                astropy_times[key] = e["time_s"]
                break

    sep = "=" * 120
    print("\n" + sep)
    print("BENCHMARK RESULTS — xmatcher matcher engine comparison")
    print(sep)
    header = (
        f"{'Scenario':<22} {'N₁':>6} {'N₂':>6} {'r(″)':>5} {'Engine':>10} "
        f"{'Time(s)':>8} {'SpdUp':>6} {'Matches':>8} {'sep_max(″)':>10}"
    )
    print(header)
    print("-" * 120)

    for key in sorted(groups):
        entries = groups[key]
        scenario, radius = key
        astro_time = astropy_times.get(key)
        for e in sorted(entries, key=lambda x: x["engine"]):
            if astro_time and astro_time > 0:
                speedup = f"{astro_time / e['time_s']:.1f}x"
            else:
                speedup = "—"
            sep_max_str = f"{e['sep_max']:.3f}" if e["sep_max"] else "—"
            n_left = e.get("n_left", "?")
            n_right = e.get("n_right", "?")
            print(
                f"{scenario:<22} {str(n_left):>6} {str(n_right):>6} "
                f"{radius:>5.1f} {e['engine']:>10} "
                f"{e['time_s']:>8.4f} {speedup:>6} {e['matches']:>8} {sep_max_str:>10}"
            )

    print()
    print("Separation agreement (max |sep - sep_astropy| vs astropy baseline):")
    for key in sorted(groups):
        scenario, radius = key
        dev = _sep_max_deviation(groups[key])
        if dev:
            print(f"  {scenario:<22} r={radius:.1f}\u2033: {dev}")

    print(sep)
    print(f"Total benchmarks: {len(BENCH_RESULTS)}")
    print("Run with: pytest -m bench tests/test_benchmarks.py -v -s")
    print("Include STILTS: pytest -m bench tests/test_benchmarks.py -v -s --run-stilts")
    print(sep + "\n")
