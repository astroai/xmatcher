"""Joining a Ray cluster: discovery, token, software checks, visibility, load.

Most tests drive :mod:`xmatcher.ray_cluster` with a small synchronous fake of
the Ray API; one starts a real local cluster to check that the driver's
xmatcher reaches the workers as a ``py_modules`` package.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import time
from pathlib import Path
from typing import Any

import pytest

from xmatcher import ray_cluster
from xmatcher.exceptions import CrossMatchError
from xmatcher.ray_cluster import ClusterTarget, RaySession, RaySettings

GIB = 1024**3


# --------------------------------------------------------------------------- #
# a synchronous fake of the Ray API
# --------------------------------------------------------------------------- #
class _Ref:
    def __init__(self, fn: Any, args: tuple[Any, ...], options: dict[str, Any]) -> None:
        self.fn, self.args, self.options = fn, args, options
        self.done = False
        self.value: Any = None

    def run(self) -> None:
        if not self.done:
            self.value = self.fn(*self.args)
            self.done = True


class _Remote:
    def __init__(self, ray: FakeRay, fn: Any, options: dict[str, Any] | None = None) -> None:
        self.ray, self.fn, self.opts = ray, fn, options or {}

    def options(self, **options: Any) -> _Remote:
        return _Remote(self.ray, self.fn, {**self.opts, **options})

    def remote(self, *args: Any) -> _Ref:
        ref = _Ref(self.fn, args, self.opts)
        self.ray.submitted.append(ref)
        return ref


class FakeRay:
    """Tasks finish one per ``wait`` call, oldest first, unless ``stalled``."""

    def __init__(self, nodes: list[dict[str, Any]] | None = None) -> None:
        self.submitted: list[_Ref] = []
        self.max_outstanding = 0
        self.stalled = 0  # number of wait calls that return nothing
        self.cancelled: list[_Ref] = []
        self._nodes = nodes if nodes is not None else [_node("n1", cpu=4, memory=8 * GIB)]
        self.init_kwargs: dict[str, Any] | None = None
        self.init_error: BaseException | None = None
        self.shutdowns = 0
        self.initialized = False

    # lifecycle
    def is_initialized(self) -> bool:
        return self.initialized

    def init(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        if self.init_error is not None:
            raise self.init_error
        self.initialized = True

    def shutdown(self) -> None:
        self.shutdowns += 1
        self.initialized = False

    # tasks
    def remote(self, fn: Any) -> _Remote:
        return _Remote(self, fn)

    def put(self, value: Any) -> Any:
        return value

    def wait(self, refs: list[_Ref], *, num_returns: int, timeout: float) -> Any:
        outstanding = [r for r in refs if not r.done]
        self.max_outstanding = max(self.max_outstanding, len(refs))
        if self.stalled > 0:
            self.stalled -= 1
            return [], refs
        if timeout and outstanding:
            outstanding[0].run()
        ready = [r for r in refs if r.done][:num_returns]
        return ready, [r for r in refs if r not in ready]

    def get(self, ref: _Ref) -> Any:
        ref.run()
        return ref.value

    def cancel(self, ref: _Ref) -> None:
        self.cancelled.append(ref)

    # cluster state
    def nodes(self) -> list[dict[str, Any]]:
        return self._nodes

    def available_resources(self) -> dict[str, float]:
        return {"CPU": sum(n["Resources"].get("CPU", 0.0) for n in self._nodes)}

    def cluster_resources(self) -> dict[str, float]:
        return self.available_resources()


def _node(node_id: str, *, cpu: float, memory: float, alive: bool = True) -> dict[str, Any]:
    return {
        "NodeID": node_id,
        "NodeManagerAddress": f"10.0.0.{len(node_id)}",
        "Alive": alive,
        "Resources": {"CPU": cpu, "memory": memory},
    }


def _cluster(name: str = "c1", ip: str = "10.1.2.3", *, heartbeat_age: float | None = 1.0) -> Path:
    home = ray_cluster.canfar_ray_home()
    cluster_dir = home / "clusters" / name
    cluster_dir.mkdir(parents=True, exist_ok=True)
    (home / "active").write_text(name + "\n")
    (cluster_dir / "head.json").write_text(
        json.dumps(
            {
                "session_id": "abc",
                "ip": ip,
                "port": 6379,
                "dashboard_port": 8265,
                "manager_port": 5000,
                "mode": "headless",
                "started": 0,
            }
        )
    )
    if heartbeat_age is not None:
        beat = cluster_dir / "manager-heartbeat"
        beat.touch()
        stamp = time.time() - heartbeat_age
        os.utime(beat, (stamp, stamp))
    return cluster_dir


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def test_no_cluster_anywhere_is_a_private_local_cluster() -> None:
    target = ray_cluster.resolve_target()
    assert target == ray_cluster.LOCAL
    assert not target.remote


def test_active_cluster_head_record_gives_a_ray_client_address() -> None:
    _cluster("other", ip="10.9.9.9")  # a second cluster: only the active one counts
    _cluster("c1", ip="10.1.2.3")
    target = ray_cluster.resolve_target()
    assert target.address == "ray://10.1.2.3:10001"
    assert (target.source, target.cluster) == ("head.json", "c1")
    assert target.remote and target.client
    assert "clusters/c1/head.json" in str(target.origin)


def test_jobs_address_overrides_the_head_record(monkeypatch) -> None:
    _cluster("c1", ip="10.1.2.3")
    monkeypatch.setenv("CANFAR_RAY_JOBS_ADDRESS", "http://10.7.7.7:8265")
    target = ray_cluster.resolve_target()
    assert target.address == "ray://10.7.7.7:10001"
    assert target.source == "CANFAR_RAY_JOBS_ADDRESS"
    assert target.cluster == "c1"  # pools still come from the active cluster


def test_ray_address_wins_over_canfar_discovery(monkeypatch) -> None:
    _cluster("c1")
    monkeypatch.setenv("CANFAR_RAY_JOBS_ADDRESS", "http://10.7.7.7:8265")
    monkeypatch.setenv("RAY_ADDRESS", "10.0.0.1:6379")
    assert ray_cluster.resolve_target() == ClusterTarget("10.0.0.1:6379", "RAY_ADDRESS")
    monkeypatch.setenv("RAY_ADDRESS", "local")
    assert not ray_cluster.resolve_target().remote


def test_ingress_jobs_url_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(
        "CANFAR_RAY_JOBS_ADDRESS", "https://ws-uv.canfar.net/session/contrib/abc/dashboard"
    )
    with pytest.raises(CrossMatchError, match="not the head pod's Jobs address"):
        ray_cluster.resolve_target()


def test_active_cluster_without_head_record_is_not_running() -> None:
    cluster_dir = _cluster("c1")
    (cluster_dir / "head.json").unlink()
    with pytest.raises(CrossMatchError, match="'c1' is not running.*RAY_ADDRESS=local"):
        ray_cluster.resolve_target()


def test_stale_manager_heartbeat_is_refused() -> None:
    _cluster("c1", heartbeat_age=600.0)
    with pytest.raises(CrossMatchError, match="looks stopped"):
        ray_cluster.resolve_target()


def test_invalid_active_pointer_is_refused() -> None:
    _cluster("c1")
    (ray_cluster.canfar_ray_home() / "active").write_text("Not-A-Name")
    with pytest.raises(CrossMatchError, match="names no valid Ray cluster"):
        ray_cluster.resolve_target()


# --------------------------------------------------------------------------- #
# token
# --------------------------------------------------------------------------- #
def test_token_file_is_passed_to_ray_explicitly(monkeypatch) -> None:
    resets: list[bool] = []
    monkeypatch.setattr(ray_cluster, "_reset_ray_token_cache", lambda: resets.append(True))
    target = ClusterTarget("ray://10.1.2.3:10001", "head.json", cluster="c1")
    path = ray_cluster.use_ray_token(target)
    assert path == ray_cluster.ray_token_path()
    assert path is not None and path.read_text() == "test-token"
    # Finding the token changes nothing; connect() points Ray at it.
    assert "RAY_AUTH_TOKEN_PATH" not in os.environ
    assert resets == []


def test_connect_points_ray_at_the_token_only_while_it_connects(monkeypatch) -> None:
    """The token path is set for ray.init and removed again, so a later Ray in
    this process is not handed this cluster's token."""
    _cluster("c1")
    resets: list[bool] = []
    monkeypatch.setattr(ray_cluster, "_reset_ray_token_cache", lambda: resets.append(True))
    seen: list[str | None] = []
    fake = FakeRay()
    real_init = fake.init

    def init(**kwargs: Any) -> None:
        seen.append(os.environ.get("RAY_AUTH_TOKEN_PATH"))
        real_init(**kwargs)

    fake.init = init  # type: ignore[method-assign]
    ray_cluster.connect(fake, engine="ray-union")
    assert seen == [str(ray_cluster.ray_token_path())]
    assert resets == [True]
    assert "RAY_AUTH_TOKEN_PATH" not in os.environ


def test_connect_restores_a_token_path_the_caller_set(monkeypatch, tmp_path) -> None:
    _cluster("c1")
    monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", "/caller/token")
    fake = FakeRay()
    fake.init_error = ConnectionError("unreachable")
    with pytest.raises(CrossMatchError):
        ray_cluster.connect(fake, engine="ray-anchor")
    assert os.environ["RAY_AUTH_TOKEN_PATH"] == "/caller/token"


def test_check_target_reports_problems_without_connecting(monkeypatch, tmp_path) -> None:
    """A stopped cluster, a missing token or a missing Ray are found before any
    long preparatory work, without a connection."""
    assert ray_cluster.check_target("ray-union") == ray_cluster.LOCAL
    _cluster("c1", heartbeat_age=10_000.0)
    with pytest.raises(CrossMatchError, match="looks stopped"):
        ray_cluster.check_target("ray-union")
    _cluster("c1")
    missing = tmp_path / "missing-token"
    monkeypatch.setattr(ray_cluster, "ray_token_path", lambda environ=None: missing)
    with pytest.raises(CrossMatchError, match="needs a Ray token"):
        ray_cluster.check_target("ray-anchor")
    monkeypatch.setitem(__import__("sys").modules, "ray", None)
    with pytest.raises(CrossMatchError, match=r"needs Ray: install xmatcher with the 'ray' extra"):
        ray_cluster.check_target("ray-union")


def test_an_address_nothing_listens_at_fails_before_ray_retries_it(monkeypatch) -> None:
    """ray.init keeps retrying a dead ``host:port`` for minutes."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # bound, never listening
        monkeypatch.setenv("RAY_ADDRESS", f"127.0.0.1:{port}")
        fake = FakeRay()
        message = rf"nothing answers at .*RAY_ADDRESS=127.0.0.1:{port}.*RAY_ADDRESS=local"
        with pytest.raises(ray_cluster.RayInitError, match=message) as err:
            ray_cluster.connect(fake, engine="ray-union")
        assert err.value.target.remote
        assert fake.init_kwargs is None
        with pytest.raises(CrossMatchError, match=message):
            ray_cluster.check_target("ray-union")
        probe.listen(1)
        assert ray_cluster.check_target("ray-union").address == f"127.0.0.1:{port}"


def test_missing_token_is_reported_before_connecting(monkeypatch, tmp_path) -> None:
    missing = tmp_path / "nowhere" / "auth_token"
    monkeypatch.setattr(ray_cluster, "ray_token_path", lambda environ=None: missing)
    _cluster("c1")
    fake = FakeRay()
    with pytest.raises(CrossMatchError, match=re.escape(f"has none: {missing} is missing")):
        ray_cluster.connect(fake, engine="ray-union")
    assert fake.init_kwargs is None


def test_token_is_not_needed_locally_or_when_auth_is_disabled(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(ray_cluster, "ray_token_path", lambda environ=None: tmp_path / "missing")
    assert ray_cluster.use_ray_token(ray_cluster.LOCAL) is None
    monkeypatch.setenv("RAY_AUTH_MODE", "disabled")
    assert ray_cluster.use_ray_token(ClusterTarget("h:6379", "RAY_ADDRESS")) is None


class AuthenticationError(ConnectionError):
    """Named like ``ray.exceptions.AuthenticationError``."""


def test_refused_token_is_explained(monkeypatch) -> None:
    _cluster("c1")
    fake = FakeRay()
    fake.init_error = AuthenticationError("Token authentication is enabled but ... invalid")
    with pytest.raises(ray_cluster.RayInitError, match="refused this session's Ray token") as err:
        ray_cluster.connect(fake, engine="ray-anchor")
    assert err.value.target.remote
    assert fake.shutdowns == 1


def test_version_mismatch_is_explained(monkeypatch) -> None:
    _cluster("c1")
    fake = FakeRay()
    fake.init_error = RuntimeError(
        "Version mismatch: The cluster was started with:\n    Ray: 2.61.0\n    Python: 3.13.9\n"
        "This process on Ray Client was started with:\n    Ray: 2.60.1\n    Python: 3.12.1\n"
    )
    with pytest.raises(CrossMatchError, match="runs another Ray or Python.*2.61.0"):
        ray_cluster.connect(fake, engine="ray")


def test_unreachable_head_names_the_client_port() -> None:
    _cluster("c1")
    fake = FakeRay()
    fake.init_error = ConnectionError("ray client connection timeout")
    with pytest.raises(CrossMatchError, match="could not join the CANFAR Ray cluster 'c1'.*10001"):
        ray_cluster.connect(fake, engine="ray-union")


# --------------------------------------------------------------------------- #
# what workers run
# --------------------------------------------------------------------------- #
def test_remote_join_ships_the_driver_xmatcher_with_the_delivery(monkeypatch) -> None:
    _cluster("c1")
    monkeypatch.setenv(
        ray_cluster.RUNTIME_ENV_ENV, json.dumps({"py_executable": "/opt/env/bin/python"})
    )
    fake = FakeRay()
    session = ray_cluster.connect(fake, engine="ray-union")
    assert fake.init_kwargs is not None
    assert fake.init_kwargs["address"] == "ray://10.1.2.3:10001"
    runtime_env = fake.init_kwargs["runtime_env"]
    assert runtime_env["py_executable"] == "/opt/env/bin/python"
    package = Path(runtime_env["py_modules"][0])
    assert package.name == "xmatcher" and (package / "ray_cluster.py").is_file()
    assert "__pycache__/" in runtime_env["excludes"]
    assert session.owns and session.expected is not None
    assert session.expected["xmatcher_digest"] == ray_cluster.source_digest()


def test_local_cluster_gets_no_runtime_env_and_no_checks() -> None:
    fake = FakeRay()
    session = ray_cluster.connect(fake, engine="ray")
    assert fake.init_kwargs is not None
    assert fake.init_kwargs["address"] == "local"
    assert "runtime_env" not in fake.init_kwargs
    assert session.expected is None


def test_caller_initialised_ray_is_used_as_is() -> None:
    fake = FakeRay()
    fake.initialized = True
    session = ray_cluster.connect(fake, engine="ray")
    assert fake.init_kwargs is None and not session.owns


def test_runtime_env_setting_must_be_a_json_object(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(ray_cluster.RUNTIME_ENV_ENV, "py_executable=/x")
    with pytest.raises(CrossMatchError, match="JSON object"):
        RaySettings.from_env()
    spec = tmp_path / "env.json"
    spec.write_text(json.dumps({"uv": ["polars==1.40.0"]}))
    monkeypatch.setenv(ray_cluster.RUNTIME_ENV_ENV, f"@{spec}")
    assert RaySettings.from_env().runtime_env == {"uv": ["polars==1.40.0"]}


def test_load_settings_are_validated(monkeypatch) -> None:
    assert RaySettings.from_env().max_in_flight == ray_cluster.DEFAULT_MAX_IN_FLIGHT
    monkeypatch.setenv(ray_cluster.MAX_IN_FLIGHT_ENV, "0")
    with pytest.raises(CrossMatchError, match="positive integer"):
        RaySettings.from_env()
    monkeypatch.setenv(ray_cluster.MAX_IN_FLIGHT_ENV, "8")
    monkeypatch.setenv(ray_cluster.STALL_SECONDS_ENV, "-1")
    with pytest.raises(CrossMatchError, match="positive number of seconds"):
        RaySettings.from_env()


def _report(**packages: str | None) -> dict[str, Any]:
    report = ray_cluster.environment_report()
    report["packages"] = {**report["packages"], **packages}
    return report


def test_mismatches_name_python_source_and_libraries() -> None:
    expected = _report(polars="1.40.0", torch="2.14.1", hats=None)
    same = _report(polars="1.40.0", torch="2.14.1+cu126", hats="0.11.0")
    assert ray_cluster.environment_mismatches(expected, same) == []

    other = _report(polars="1.41.0", torch=None)
    # A Python no test job runs: "3.12" matched the driver on the 3.12 job.
    other["python"] = "2.7"
    other["xmatcher_digest"] = "0" * 16
    problems = ray_cluster.environment_mismatches(expected, other)
    assert any(p.startswith("Python 2.7 (driver ") for p in problems)
    assert any("did not reach this worker" in p for p in problems)
    assert "polars 1.41.0 (driver 1.40.0)" in problems
    assert "torch missing (driver 2.14.1)" in problems


def test_worker_with_other_libraries_refuses_to_run_a_task() -> None:
    actual = ray_cluster.environment_report()
    expected = {**actual, "packages": {**actual["packages"], "polars": "0.1.0"}}
    with pytest.raises(CrossMatchError, match=r"polars .* \(driver 0\.1\.0\).*\"uv\""):
        ray_cluster.check_worker(expected)
    ray_cluster.check_worker(actual)  # the driver's own report passes
    ray_cluster.check_worker(None)  # local runs are not checked


# --------------------------------------------------------------------------- #
# preflight: software and visibility
# --------------------------------------------------------------------------- #
def _remote_session(**settings: Any) -> RaySession:
    return RaySession(
        ClusterTarget("ray://10.1.2.3:10001", "head.json", cluster="c1"),
        RaySettings(**settings),
        owns=True,
        expected=ray_cluster.environment_report(),
    )


def test_preflight_probes_every_worker_and_passes_on_a_shared_output(tmp_path, monkeypatch):
    monkeypatch.setattr(ray_cluster, "_node_affinity", lambda node_id: ("affinity", node_id))
    fake = FakeRay(nodes=[_node("a", cpu=2, memory=GIB), _node("b", cpu=2, memory=GIB)])
    head = _node("head", cpu=0, memory=64 * GIB)
    fake._nodes.append(head)
    inputs = tmp_path / "input"
    inputs.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    ray_cluster.preflight(fake, _remote_session(), engine="ray-union", out_dir=out, paths=[inputs])
    pinned = [ref.options["scheduling_strategy"][1] for ref in fake.submitted]
    assert pinned == ["a", "b"]  # not the 0-CPU head
    assert not any(out.iterdir())  # probe files are removed


def test_preflight_starts_a_worker_when_none_runs(tmp_path) -> None:
    fake = FakeRay(nodes=[_node("head", cpu=0, memory=64 * GIB)])
    ray_cluster.preflight(fake, _remote_session(), engine="ray")
    assert [ref.options for ref in fake.submitted] == [{"num_cpus": 1}]


def test_preflight_refuses_a_worker_with_other_software(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ray_cluster, "_node_affinity", lambda node_id: node_id)
    session = _remote_session()
    assert session.expected is not None
    session.expected["packages"]["polars"] = "0.1.0"
    with pytest.raises(CrossMatchError, match=r"preflight.*polars .*\(driver 0\.1\.0\)"):
        ray_cluster.preflight(FakeRay(), session, engine="ray-anchor")


def test_preflight_refuses_an_output_the_workers_do_not_share(tmp_path, monkeypatch) -> None:
    """A per-node directory: the worker sees its own copy of the path, not the driver's."""
    monkeypatch.setattr(ray_cluster, "_node_affinity", lambda node_id: node_id)
    driver_out = tmp_path / "driver-scratch" / "out"
    worker_out = tmp_path / "worker-scratch" / "out"
    driver_out.mkdir(parents=True)
    worker_out.mkdir(parents=True)
    real_probe = ray_cluster._probe_task

    def probe_on_other_node(token: str, out_dir: str | None, paths: list[str]) -> dict:
        return real_probe(token, str(worker_out), [str(tmp_path / "driver-only")])

    monkeypatch.setattr(ray_cluster, "_probe_task", probe_on_other_node)
    with pytest.raises(CrossMatchError) as err:
        ray_cluster.preflight(
            FakeRay(), _remote_session(), engine="ray-anchor", out_dir=driver_out, paths=[]
        )
    message = str(err.value)
    assert "are not visible to this driver" in message
    assert "does not see the files this driver writes" in message
    assert "cannot see" in message and "driver-only" in message
    assert "must share the inputs and the output directory" in message
    assert not any(driver_out.iterdir())


def test_preflight_is_skipped_when_workers_share_the_driver_machine(tmp_path) -> None:
    fake = FakeRay()
    session = RaySession(ray_cluster.LOCAL, RaySettings(), owns=True)
    ray_cluster.preflight(fake, session, engine="ray-union", out_dir=tmp_path)
    assert fake.submitted == []


# --------------------------------------------------------------------------- #
# in-flight cap and stall diagnostics
# --------------------------------------------------------------------------- #
def test_in_flight_tasks_never_exceed_the_cap() -> None:
    fake = FakeRay()
    task = fake.remote(lambda value: value * 2)
    results: list[tuple[int, int]] = []
    done = ray_cluster.run_bounded(
        fake,
        range(50),
        lambda item: task.remote(item),
        lambda item, result: results.append((item, result)),
        settings=RaySettings(max_in_flight=4),
        label="test",
        request_of=lambda _item: {"CPU": 1.0},
    )
    assert done == 50
    assert sorted(results) == [(i, 2 * i) for i in range(50)]
    assert fake.max_outstanding == 4
    assert len(fake.submitted) == 50


def test_items_are_submitted_lazily() -> None:
    """A generator of 10**9 items is never materialised."""
    fake = FakeRay()
    task = fake.remote(lambda value: value)
    seen: list[int] = []
    pulled_at_first_result: list[int] = []

    def items():
        i = 0
        while True:
            seen.append(i)
            yield i
            i += 1
            if i >= 6:
                return

    ray_cluster.run_bounded(
        fake,
        items(),
        lambda item: task.remote(item),
        lambda *_: pulled_at_first_result.append(len(seen)),
        settings=RaySettings(max_in_flight=2),
        label="test",
        request_of=lambda _item: {},
    )
    assert pulled_at_first_result[0] == 2  # only the first two were pulled
    assert seen == list(range(6)) and fake.max_outstanding == 2


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 100.0
        return self.now


def _stalled_run(fake: FakeRay, request: dict[str, float], caplog, cluster: str | None = None):
    fake.stalled = 5
    task = fake.remote(lambda value: value)
    caplog.set_level(logging.WARNING, logger="xmatcher.ray_cluster")
    ray_cluster.run_bounded(
        fake,
        range(3),
        lambda item: task.remote(item),
        lambda *_: None,
        settings=RaySettings(max_in_flight=3, stall_seconds=250.0),
        label="ray-anchor",
        request_of=lambda _item: request,
        target=ClusterTarget("ray://h:10001", "head.json", cluster=cluster),
        clock=_Clock(),
    )
    return [r.getMessage() for r in caplog.records if "no task has finished" in r.getMessage()]


def test_stall_warns_without_cancelling_long_tasks(caplog) -> None:
    fake = FakeRay(nodes=[_node("a", cpu=4, memory=16 * GIB)])
    warnings = _stalled_run(fake, {"CPU": 1.0, "memory": 4 * GIB}, caplog)
    assert warnings, "a stall must be reported"
    assert len(warnings) < 5  # once per stall period, not on every wait
    assert "Nothing is cancelled" in warnings[0]
    assert "probably just long" in warnings[0]
    assert fake.cancelled == []
    assert all(ref.done for ref in fake.submitted)  # the run still finished


def test_stall_names_tasks_no_pool_can_hold(caplog) -> None:
    cluster_dir = _cluster("c1")
    (cluster_dir / "cluster.json").write_text(
        json.dumps(
            {
                "name": "c1",
                "pools": {
                    "cpu": {"cores": 2, "ram_gb": 8, "max_workers": 1000},
                    "mem-xl": {"cores": 8, "ram_gb": 64, "max_workers": 0},
                },
            }
        )
    )
    fake = FakeRay(nodes=[_node("a", cpu=2, memory=5 * GIB)])
    warnings = _stalled_run(fake, {"CPU": 1.0, "memory": 40 * GIB}, caplog, cluster="c1")
    assert "infeasible" in warnings[0]
    assert "cpu 2c/5.2 GiB" in warnings[0]  # mem-xl has max 0: it cannot start


def test_stall_waits_for_the_autoscaler_when_a_pool_fits(caplog) -> None:
    cluster_dir = _cluster("c1")
    (cluster_dir / "cluster.json").write_text(
        json.dumps({"pools": {"mem-xl": {"cores": 8, "ram_gb": 64, "max_workers": 2}}})
    )
    fake = FakeRay(nodes=[])
    warnings = _stalled_run(fake, {"CPU": 1.0, "memory": 40 * GIB}, caplog, cluster="c1")
    assert "autoscaler should add one" in warnings[0]
    assert "mem-xl" in warnings[0]


def test_stall_names_the_autoscalers_launch_error(caplog) -> None:
    cluster_dir = _cluster("c1")
    (cluster_dir / "cluster.json").write_text(
        json.dumps({"pools": {"cpu": {"cores": 1, "ram_gb": 4, "max_workers": 8}}})
    )
    refused = "Skaha could not pull images.canfar.net/astroai/ray-worker:26.12"
    (cluster_dir / "autoscaler-status.json").write_text(
        json.dumps(
            {
                "pools": {
                    "cpu": {
                        "running": 0,
                        "consecutive_failures": 12,
                        "last_error": refused,
                    }
                }
            }
        )
    )
    fake = FakeRay(nodes=[])
    warnings = _stalled_run(fake, {"CPU": 1.0}, caplog, cluster="c1")
    assert "cannot start a worker" in warnings[0]
    assert f"pool cpu failed its last 12 launch(es): {refused}" in warnings[0]
    assert "should add one" not in warnings[0]


@pytest.mark.parametrize(
    "cluster_json, status_json",
    [
        ({"pools": ["cpu", "mem"]}, {"pools": {"cpu": {"running": 0}}}),
        ({"pools": {"cpu": {"cores": 1, "ram_gb": "lots", "max_workers": 8}}}, {}),
        ({"pools": {"cpu": {"cores": 1, "ram_gb": 4, "max_workers": "x"}}}, {}),
        (
            {"pools": {"cpu": {"cores": 1, "ram_gb": 4, "max_workers": 8}}},
            {"pools": {"cpu": {"running": "?", "last_error": "boom"}}},
        ),
        (
            {"pools": {"cpu": {"cores": 1, "ram_gb": 4, "max_workers": 8}}},
            {"pools": ["cpu"]},
        ),
    ],
)
def test_malformed_canfar_cluster_files_never_end_a_run(caplog, cluster_json, status_json) -> None:
    """canfar-lab's files may be mid-write or of another shape: the stall
    diagnosis treats them as unknown instead of raising out of run_bounded."""
    cluster_dir = _cluster("c1")
    (cluster_dir / "cluster.json").write_text(json.dumps(cluster_json))
    (cluster_dir / "autoscaler-status.json").write_text(json.dumps(status_json))
    fake = FakeRay(nodes=[])
    warnings = _stalled_run(fake, {"CPU": 1.0, "memory": 40 * GIB}, caplog, cluster="c1")
    assert warnings
    assert all(ref.done for ref in fake.submitted)


def test_a_failing_stall_diagnosis_is_logged_not_raised(caplog, monkeypatch) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("cluster state API changed")

    monkeypatch.setattr(ray_cluster, "diagnose_stall", broken)
    fake = FakeRay()
    warnings = _stalled_run(fake, {"CPU": 1.0}, caplog)
    assert "could not be diagnosed (cluster state API changed)" in warnings[0]
    assert all(ref.done for ref in fake.submitted)


def test_driver_failure_cancels_the_pending_tasks() -> None:
    """A task error ends the run; the tasks still queued or running are
    cancelled instead of holding the cluster for a run that is over."""
    fake = FakeRay()
    task = fake.remote(lambda value: value)

    def on_result(_item: int, value: int) -> None:
        if value == 1:
            raise ValueError("task 1 failed")

    with pytest.raises(ValueError, match="task 1 failed"):
        ray_cluster.run_bounded(
            fake,
            range(10),
            lambda item: task.remote(item),
            on_result,
            settings=RaySettings(max_in_flight=4),
            label="test",
            request_of=lambda _item: {"CPU": 1.0},
        )
    assert [ref.args[0] for ref in fake.cancelled] == [2, 3, 4]


def test_stall_ignores_a_launch_error_the_autoscaler_recovered_from(caplog) -> None:
    cluster_dir = _cluster("c1")
    (cluster_dir / "cluster.json").write_text(
        json.dumps({"pools": {"cpu": {"cores": 1, "ram_gb": 4, "max_workers": 8}}})
    )
    (cluster_dir / "autoscaler-status.json").write_text(
        json.dumps({"pools": {"cpu": {"consecutive_failures": 0, "last_error": "old"}}})
    )
    fake = FakeRay(nodes=[])
    warnings = _stalled_run(fake, {"CPU": 1.0}, caplog, cluster="c1")
    assert "autoscaler should add one" in warnings[0]


# --------------------------------------------------------------------------- #
# memory reservations, worker threads
# --------------------------------------------------------------------------- #
def test_a_reservation_no_worker_can_hold_stops_the_run() -> None:
    fake = FakeRay(nodes=[_node("a", cpu=4, memory=16 * GIB), _node("b", cpu=4, memory=32 * GIB)])
    ray_cluster.require_memory_fit(fake, None, {"small": 2 * GIB, "big": 32 * GIB}, engine="x")
    with pytest.raises(CrossMatchError, match=r"task big reserves 40.0 GiB.*\(32.0 GiB\)"):
        ray_cluster.require_memory_fit(fake, None, {"small": 2 * GIB, "big": 40 * GIB}, engine="x")


def test_a_worker_below_the_baseline_is_not_told_to_split_its_inputs() -> None:
    """No input is small enough for it: only its size or the reservation helps."""
    small = FakeRay(nodes=[_node("a", cpu=2, memory=1.7 * GIB)])
    with pytest.raises(CrossMatchError, match="--task-memory-scale") as error:
        ray_cluster.require_memory_fit(small, None, {"t": 2 * GIB}, engine="x")
    assert "project-hats" not in str(error.value)
    large = FakeRay(nodes=[_node("a", cpu=2, memory=8 * GIB)])
    with pytest.raises(CrossMatchError, match="project-hats"):
        ray_cluster.require_memory_fit(large, None, {"t": 9 * GIB}, engine="x")


def test_reservations_fit_a_pool_the_autoscaler_can_start() -> None:
    cluster_dir = _cluster("c1")
    (cluster_dir / "cluster.json").write_text(
        json.dumps({"pools": {"mem-xl": {"cores": 8, "ram_gb": 100, "max_workers": 2}}})
    )
    target = ClusterTarget("ray://h:10001", "head.json", cluster="c1")
    fake = FakeRay(nodes=[_node("a", cpu=2, memory=4 * GIB)])
    assert ray_cluster.largest_worker_memory(fake, target) == pytest.approx(65 * GIB)
    ray_cluster.require_memory_fit(fake, target, {"t": 60 * GIB}, engine="x")
    with pytest.raises(CrossMatchError, match="more than any worker"):
        ray_cluster.require_memory_fit(fake, target, {"t": 70 * GIB}, engine="x")


def test_unknown_worker_sizes_are_not_refused() -> None:
    fake = FakeRay(nodes=[])
    assert ray_cluster.largest_worker_memory(fake, None) == 0.0
    ray_cluster.require_memory_fit(fake, None, {"t": 1e15}, engine="x")


def test_start_task_limits_torch_to_one_thread() -> None:
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        ray_cluster.start_task(None)
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


# --------------------------------------------------------------------------- #
# writer record
# --------------------------------------------------------------------------- #
def test_resuming_output_of_another_xmatcher_warns(caplog, tmp_path) -> None:
    caplog.set_level(logging.WARNING, logger="xmatcher.ray_cluster")
    current = ray_cluster.writer_record()
    ray_cluster.warn_on_writer_change(current, "ray-union", tmp_path)
    assert not caplog.records
    ray_cluster.warn_on_writer_change(
        {**current, "xmatcher": "0.7.2", "xmatcher_digest": "f" * 16}, "ray-union", tmp_path
    )
    assert "written by xmatcher 0.7.2" in caplog.records[0].getMessage()


# --------------------------------------------------------------------------- #
# a real local cluster: py_modules carries the driver's source
# --------------------------------------------------------------------------- #
def test_py_modules_package_matches_the_driver_source(tmp_path) -> None:
    ray = pytest.importorskip("ray")
    if ray.is_initialized():
        pytest.skip("another test left Ray running")
    ray.init(
        num_cpus=1,
        include_dashboard=False,
        logging_level=logging.ERROR,
        runtime_env=ray_cluster.compose_runtime_env({}),
    )
    try:

        @ray.remote
        def where() -> dict[str, Any]:
            import xmatcher

            return {"file": xmatcher.__file__, **ray_cluster.environment_report()}

        report = ray.get(where.remote(), timeout=300)
    finally:
        ray.shutdown()
    driver_pkg = str(Path(ray_cluster.__file__).resolve().parent)
    assert not report["file"].startswith(driver_pkg), "the worker must import the shipped copy"
    assert ray_cluster.environment_mismatches(ray_cluster.environment_report(), report) == []
