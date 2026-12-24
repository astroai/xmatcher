"""The benchmark harness runs and checks its results (audit P7)."""

from __future__ import annotations

import importlib.util
import json
import shlex
import tomllib
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_engines.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("bench_engines", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_sky_workload_runs_and_is_checked(bench, tmp_path):
    out = tmp_path / "bench.json"
    argv = ["--sizes", "300", "--n-warmup", "0", "--n-timed", "1", "--json", str(out)]
    assert bench.main([*argv, "--engines", "fast,astropy"]) == 0
    results = json.loads(out.read_text())["results"]
    assert {(r["workload"], r["engine"]) for r in results} == {
        (w, e)
        for w in ("identity", "offset", "crowded", "scaled-positional-errors")
        for e in ("fast", "astropy")
    }
    assert all(r["recall"] > 0.9 for r in results if "recall" in r)


def test_the_smoke_task_of_ci_names_real_workloads_and_engines(bench, monkeypatch):
    tasks = tomllib.loads((_SCRIPT.parent.parent / "pixi.toml").read_text())["tasks"]
    python, script, *argv = shlex.split(tasks["bench-smoke"])
    assert (python, script) == ("python", "scripts/bench_engines.py")
    ran = []

    def sky(workload, size, engines, args):
        ran.append(workload)
        return []

    monkeypatch.setattr(bench, "_sky_workload", sky)
    monkeypatch.setattr(bench, "_wide_workload", lambda *_: ran.append("wide") or [])
    monkeypatch.setattr(bench, "_cli_workload", lambda *_: ran.append("cli") or [])
    assert bench.main(argv) == 0
    assert tuple(ran) == bench.WORKLOADS


def test_a_wrong_engine_result_fails_the_run(bench, monkeypatch):
    real = bench.Case.run

    def drop_a_pair(self, engine):
        result = real(self, engine)
        return result.slice(1) if engine == "astropy" else result

    monkeypatch.setattr(bench.Case, "run", drop_a_pair)
    argv = ["--sizes", "200", "--n-warmup", "0", "--n-timed", "1", "--workloads", "offset"]
    assert bench.main([*argv, "--engines", "fast,astropy"]) == 1


def test_baseline_comparison_flags_slowdowns(bench, tmp_path):
    record = {"workload": "offset", "size": 10, "engine": "fast", "median_s": 1.0}
    baseline = tmp_path / "base.json"
    baseline.write_text(json.dumps({"results": [record]}))
    assert bench._regressions([{**record, "median_s": 1.9}], baseline, 2.0) == []
    (slow,) = bench._regressions([{**record, "median_s": 2.1}], baseline, 2.0)
    assert slow.startswith("offset/10/fast")
