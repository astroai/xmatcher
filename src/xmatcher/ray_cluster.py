"""Join a Ray cluster and run xmatcher's tasks on it.

Shared by the three Ray engines (``ray``, ``ray-union``, ``ray-anchor``) and
the HATS-native Ray path:

* **Where** (:func:`resolve_target`): ``RAY_ADDRESS`` when set (inside a Ray
  job Ray sets it), else the CANFAR cluster that canfar-lab manages, reached
  through Ray Client at ``ray://<head ip>:10001``: the head from
  ``CANFAR_RAY_JOBS_ADDRESS`` or from the active cluster's
  ``~/.canfar/lab/ray/clusters/<name>/head.json``.  With neither, a private
  cluster on this machine.  An address that cannot be joined is an error:
  a distributed run never quietly becomes a local one.
* **Token** (:func:`use_ray_token`): the token file is passed to Ray
  explicitly (``RAY_AUTH_TOKEN_PATH``, default ``~/.ray/auth_token``) while
  it connects, and the driver's environment is restored afterwards; a
  missing or refused token, or another Ray or Python on the cluster, is
  reported as such.  :func:`check_target` makes the checks that need no
  Ray connection, so a caller can run them before long preparatory work.
* **Software** (:func:`compose_runtime_env`): the driver's own ``xmatcher``
  package ships to every node as a Ray ``py_modules`` package, uploaded
  through Ray itself, so no node needs a shared filesystem for xmatcher's
  code.  Its dependencies come from however the node provides them (the
  worker image, or a Ray ``runtime_env`` in ``XMATCHER_RAY_RUNTIME_ENV``:
  ``py_executable``, ``uv``, ``pip`` …).  :func:`preflight` and every task
  refuse a worker whose Python, xmatcher source or library versions differ
  from the driver's.
* **Visibility** (:func:`preflight`): workers must see the inputs and write
  into the output directory, and the driver must see what they write.  A
  probe checks exactly that, whatever the filesystem is.
* **Load** (:func:`run_bounded`): at most ``XMATCHER_RAY_MAX_IN_FLIGHT``
  tasks are submitted and unfinished at once, so an autoscaling cluster never
  sees more demand than that; when no task finishes for
  ``XMATCHER_RAY_STALL_SECONDS`` a diagnostic says why.  A stall cancels
  nothing (long tasks are legitimate); a failure of the driver loop (a task
  error, an interrupt) cancels the tasks still pending.
* **Memory** (:func:`require_memory_fit`): a task's memory reservation is
  its own estimate; one that no worker of the cluster can hold stops the
  run before any task is submitted.
* **Workers** (:func:`start_task`): every task checks its worker's software
  and limits PyTorch to the one CPU the task reserves.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import socket
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .exceptions import CrossMatchError

logger = logging.getLogger(__name__)

#: Ray Client server port; ``ray start --head`` listens there by default.
RAY_CLIENT_PORT = 10001
DEFAULT_MAX_IN_FLIGHT = 64
DEFAULT_STALL_SECONDS = 900.0
MAX_IN_FLIGHT_ENV = "XMATCHER_RAY_MAX_IN_FLIGHT"
STALL_SECONDS_ENV = "XMATCHER_RAY_STALL_SECONDS"
RUNTIME_ENV_ENV = "XMATCHER_RAY_RUNTIME_ENV"
#: Same variable and default as CANFAR Studio's head lookup.
_HEARTBEAT_TIMEOUT_ENV = "RAY_MANAGER_HEARTBEAT_TIMEOUT_SECONDS"
_DEFAULT_HEARTBEAT_TIMEOUT_S = 120.0
_CLUSTER_NAME_RE = re.compile(r"^[a-z][a-z0-9]{0,19}$")
#: canfar-lab workers advertise this fraction of a pool's RAM as Ray memory.
_POOL_HEAP_FRACTION = 0.65
#: Memory a Ray task reserves for its worker process, besides its data.
TASK_BASE_BYTES = 2 * 1024**3
_GIB = 1024**3
#: How long one ``ray.wait`` blocks before the loop checks for a stall.
_WAIT_S = 5.0
#: Libraries whose version must match between the driver and its workers:
#: they decide what a task computes and how it writes Parquet.
CHECKED_PACKAGES = (
    "ray",
    "numpy",
    "polars",
    "pyarrow",
    "astropy",
    "scipy",
    "torch",
    "torchsky",
    "torchfits",
    "hats",
    "cdshealpix",
)
_PROBE_PREFIX = ".xmatcher-probe-"


class RayInitError(CrossMatchError):
    """``ray.init`` failed; ``target`` says which cluster it was for."""

    def __init__(self, message: str, *, target: ClusterTarget) -> None:
        super().__init__(message)
        self.target = target

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_init_error, (str(self), self.target))


def _rebuild_init_error(message: str, target: ClusterTarget) -> RayInitError:
    return RayInitError(message, target=target)


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RaySettings:
    """Cluster-side settings: how hard to drive the cluster, what workers run.

    They never change a result, so they live in the environment, not in the
    match parameters or the resume fingerprints.
    """

    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT
    stall_seconds: float = DEFAULT_STALL_SECONDS
    runtime_env: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RaySettings:
        env = os.environ if environ is None else environ
        return cls(
            max_in_flight=_positive_int(env, MAX_IN_FLIGHT_ENV, DEFAULT_MAX_IN_FLIGHT),
            stall_seconds=_positive_float(env, STALL_SECONDS_ENV, DEFAULT_STALL_SECONDS),
            runtime_env=_delivery_runtime_env(env.get(RUNTIME_ENV_ENV, "")),
        )


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise CrossMatchError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _positive_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not value > 0 or value == float("inf"):
        raise CrossMatchError(f"{name} must be a positive number of seconds, got {raw!r}")
    return value


def _delivery_runtime_env(raw: str) -> dict[str, Any]:
    """``XMATCHER_RAY_RUNTIME_ENV``: a JSON object, or ``@path`` to one."""
    raw = raw.strip()
    if not raw:
        return {}
    text = raw
    if raw.startswith("@"):
        path = Path(raw[1:]).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CrossMatchError(f"{RUNTIME_ENV_ENV}: cannot read {path}: {exc}") from exc
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise CrossMatchError(
            f"{RUNTIME_ENV_ENV} must be a Ray runtime_env as a JSON object (or @file): {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise CrossMatchError(
            f"{RUNTIME_ENV_ENV} must be a JSON object, got {type(value).__name__}"
        )
    return value


# --------------------------------------------------------------------------- #
# where the cluster is
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ClusterTarget:
    """The cluster a run joins (``address`` is what ``ray.init`` gets)."""

    address: str
    #: ``RAY_ADDRESS``, ``CANFAR_RAY_JOBS_ADDRESS``, ``head.json``, ``local``
    #: or ``caller`` (Ray was already initialised by the caller).
    source: str
    #: The CANFAR cluster's name, when known.
    cluster: str | None = None
    #: The ``head.json`` or Jobs URL the address came from.
    origin: str | None = None

    @property
    def remote(self) -> bool:
        """True when tasks run on other machines than the driver."""
        return self.source != "caller" and self.address != "local"

    @property
    def client(self) -> bool:
        """True under Ray Client, where the head runs the driver's Ray side."""
        return self.address.startswith("ray://")

    def describe(self) -> str:
        if self.source == "caller":
            return "the Ray cluster the caller initialised"
        if not self.remote:
            return "a local Ray cluster"
        if self.source == "head.json":
            return f"the CANFAR Ray cluster '{self.cluster}' at {self.address} (from {self.origin})"
        if self.source == "CANFAR_RAY_JOBS_ADDRESS":
            return f"the Ray cluster at {self.address} (CANFAR_RAY_JOBS_ADDRESS={self.origin})"
        return f"the Ray cluster at {self.source}={self.address}"


LOCAL = ClusterTarget("local", "local")


def canfar_ray_home() -> Path:
    """canfar-lab's per-user Ray state, ``~/.canfar/lab/ray``."""
    return Path.home() / ".canfar" / "lab" / "ray"


def resolve_target(environ: Mapping[str, str] | None = None) -> ClusterTarget:
    """The cluster to join: ``RAY_ADDRESS``, then CANFAR, then a local one."""
    env = os.environ if environ is None else environ
    address = env.get("RAY_ADDRESS", "").strip()
    if address:
        return ClusterTarget(address, "RAY_ADDRESS")
    jobs = env.get("CANFAR_RAY_JOBS_ADDRESS", "").strip()
    if jobs:
        return ClusterTarget(
            _client_address_from_jobs_url(jobs),
            "CANFAR_RAY_JOBS_ADDRESS",
            cluster=_active_cluster_name(),
            origin=jobs,
        )
    return _target_from_head_record(env)


def _client_address(host: str) -> str:
    return f"ray://[{host}]:{RAY_CLIENT_PORT}" if ":" in host else f"ray://{host}:{RAY_CLIENT_PORT}"


def _client_address_from_jobs_url(url: str) -> str:
    """``http://<head ip>:8265`` -> ``ray://<head ip>:10001``."""
    parts = urlsplit(url if "://" in url else f"http://{url}")
    if parts.scheme != "http" or not parts.hostname:
        raise CrossMatchError(
            f"CANFAR_RAY_JOBS_ADDRESS={url} is not the head pod's Jobs address "
            "(http://<head ip>:8265). Ray Client needs the head pod itself, not a session "
            "ingress: unset CANFAR_RAY_JOBS_ADDRESS to use the active cluster's head.json, "
            f"or set RAY_ADDRESS=ray://<head ip>:{RAY_CLIENT_PORT}."
        )
    return _client_address(parts.hostname)


def _active_cluster_name() -> str | None:
    try:
        name = (canfar_ray_home() / "active").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return name if _CLUSTER_NAME_RE.match(name) else None


def _target_from_head_record(env: Mapping[str, str]) -> ClusterTarget:
    """The active CANFAR cluster's head, or :data:`LOCAL` when there is none."""
    pointer = canfar_ray_home() / "active"
    try:
        name = pointer.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return LOCAL
    except OSError as exc:
        raise CrossMatchError(f"Cannot read {pointer}: {exc}") from exc
    local_hint = "or set RAY_ADDRESS=local to run on a private cluster on this machine"
    if not _CLUSTER_NAME_RE.match(name):
        raise CrossMatchError(
            f"{pointer} names no valid Ray cluster ({name!r}). Run `canfar lab cluster "
            f"start`, {local_hint}."
        )
    cluster_dir = canfar_ray_home() / "clusters" / name
    record_path = cluster_dir / "head.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CrossMatchError(
            f"The CANFAR Ray cluster '{name}' is not running: {record_path} is missing. "
            f"Start it with `canfar lab cluster start`, {local_hint}."
        ) from None
    except (OSError, ValueError) as exc:
        raise CrossMatchError(f"Cannot read {record_path}: {exc}") from exc
    ip = str(record.get("ip") or "").strip() if isinstance(record, dict) else ""
    if not ip:
        raise CrossMatchError(
            f"{record_path} records no head IP; restart the cluster with `canfar lab cluster "
            f"start`, {local_hint}."
        )
    heartbeat = cluster_dir / "manager-heartbeat"
    limit = _positive_float(env, _HEARTBEAT_TIMEOUT_ENV, _DEFAULT_HEARTBEAT_TIMEOUT_S)
    try:
        age = time.time() - heartbeat.stat().st_mtime
    except FileNotFoundError:
        age = 0.0  # a manager that does not beat yet: let Ray decide
    if age > limit:
        raise CrossMatchError(
            f"The CANFAR Ray cluster '{name}' looks stopped: its manager last touched "
            f"{heartbeat} {age:.0f} s ago (limit {limit:.0f} s, "
            f"{_HEARTBEAT_TIMEOUT_ENV}). Check `canfar lab cluster status`, restart it with "
            f"`canfar lab cluster start`, {local_hint}."
        )
    return ClusterTarget(_client_address(ip), "head.json", cluster=name, origin=str(record_path))


# --------------------------------------------------------------------------- #
# token
# --------------------------------------------------------------------------- #
def ray_token_path(environ: Mapping[str, str] | None = None) -> Path:
    """The Ray token file: ``RAY_AUTH_TOKEN_PATH``, else ``~/.ray/auth_token``."""
    env = os.environ if environ is None else environ
    explicit = env.get("RAY_AUTH_TOKEN_PATH", "").strip()
    return Path(explicit).expanduser() if explicit else Path.home() / ".ray" / "auth_token"


def _reset_ray_token_cache() -> None:
    # Ray caches the token the first time it needs one; make it read ours.
    raylet: Any = importlib.import_module("ray._raylet")
    raylet.AuthenticationTokenLoader.instance().reset_cache()


def _sends_token(target: ClusterTarget) -> bool:
    return target.remote and os.environ.get("RAY_AUTH_MODE", "").strip().lower() != "disabled"


def use_ray_token(target: ClusterTarget) -> Path | None:
    """The token file Ray must send to ``target`` (``None``: no file is needed).

    Ray sends a token to every cluster unless ``RAY_AUTH_MODE=disabled``:
    ``RAY_AUTH_TOKEN`` when set, else the file named here.  A missing token
    is reported before connecting, with where it was looked for.  Nothing is
    changed: :func:`connect` points Ray at the file only while it connects.
    """
    if not _sends_token(target) or os.environ.get("RAY_AUTH_TOKEN", "").strip():
        return None
    path = ray_token_path()
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError:
        token = ""
    if not token:
        raise CrossMatchError(
            f"{target.describe()} needs a Ray token, and this session has none: {path} is "
            "missing or empty and RAY_AUTH_TOKEN is not set. A canfar-lab cluster's manager "
            "creates ~/.ray/auth_token on /arc when it starts; from another home, copy it "
            "there or point RAY_AUTH_TOKEN_PATH at it. For a cluster without token auth, set "
            "RAY_AUTH_MODE=disabled."
        )
    return path


_TOKEN_PATH_ENV = "RAY_AUTH_TOKEN_PATH"


@contextlib.contextmanager
def _token_environment(target: ClusterTarget, token: Path | None) -> Iterator[None]:
    """Point Ray at ``token`` while it connects to ``target``, then restore the environment.

    Ray reads the token once, when it connects, and keeps it; leaving
    ``RAY_AUTH_TOKEN_PATH`` set would hand this session's token to any later
    Ray the process starts.
    """
    if not _sends_token(target):
        yield
        return
    previous = os.environ.get(_TOKEN_PATH_ENV)
    if token is not None:
        os.environ[_TOKEN_PATH_ENV] = str(token)
    _reset_ray_token_cache()
    try:
        yield
    finally:
        if token is not None:
            if previous is None:
                os.environ.pop(_TOKEN_PATH_ENV, None)
            else:
                os.environ[_TOKEN_PATH_ENV] = previous


def import_ray(engine: str) -> Any:
    """The ``ray`` module, or an error that names the extra providing it."""
    try:
        return importlib.import_module("ray")
    except ImportError as exc:
        raise CrossMatchError(
            f"engine='{engine}' needs Ray: install xmatcher with the 'ray' extra "
            f"(pip install 'xmatcher[ray]') ({exc})."
        ) from exc


#: Seconds a cluster's head has to accept a connection.
_ANSWER_S = 10.0


def _require_answer(target: ClusterTarget, engine: str) -> None:
    """Raise when nothing listens at a ``host:port`` address.

    ``ray.init`` retries such an address for many minutes.  Ray Client
    (``ray://``) gives up by itself, and ``auto`` names no host.
    """
    host, _, port = target.address.rpartition(":")
    if not target.remote or target.client or not (host and port.isdigit()):
        return
    try:
        socket.create_connection((host.strip("[]"), int(port)), timeout=_ANSWER_S).close()
    except (OSError, OverflowError) as exc:
        raise RayInitError(
            f"engine='{engine}': nothing answers at {target.describe()} ({exc}). Start the "
            "cluster or correct RAY_ADDRESS; RAY_ADDRESS=local runs on a private cluster on "
            "this machine.",
            target=target,
        ) from exc


def _checked_target(engine: str) -> tuple[ClusterTarget, Path | None]:
    target = resolve_target()
    token = use_ray_token(target)
    _require_answer(target, engine)
    return target, token


def check_target(engine: str) -> ClusterTarget:
    """The checks :func:`connect` makes before it connects, without connecting.

    Ray must be importable, the cluster :func:`resolve_target` names must
    look alive and answer, and its token must exist.  A caller with long
    preparatory work (mirroring inputs, planning) runs this first, so these
    problems are reported before that work rather than after it.
    """
    import_ray(engine)
    return _checked_target(engine)[0]


def _is_auth_failure(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).lower()
        if (
            type(current).__name__ == "AuthenticationError"
            or "unauthenticated" in text
            or "authentication token" in text
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _explain_init_failure(
    exc: BaseException, target: ClusterTarget, engine: str, token: Path | None
) -> str:
    text = " ".join(str(exc).split()) or type(exc).__name__
    where = target.describe()
    if _is_auth_failure(exc):
        sent = str(token) if token is not None else "$RAY_AUTH_TOKEN"
        return (
            f"engine='{engine}': {where} refused this session's Ray token (from {sent}). It "
            "must be the token the cluster started with (the cluster owner's "
            "~/.ray/auth_token). If the token changed after the cluster started, restart it: "
            f"`canfar lab cluster stop -y && canfar lab cluster start`. ({text[:300]})"
        )
    if "version mismatch" in text.lower():
        return (
            f"engine='{engine}': {where} runs another Ray or Python than this session "
            f"(Ray {_ray_version()}, Python {_python_minor()}). Run the driver with the "
            "cluster's Ray and Python minor (the CANFAR cluster pins ray[default]==2.61.0 on "
            f"Python 3.13). ({text[:400]})"
        )
    if not target.remote:
        return f"engine='{engine}' could not start {where}: {text}"
    hint = ""
    if target.client:
        hint = (
            " Is the cluster running (`canfar lab cluster status`), and can this session reach "
            f"port {RAY_CLIENT_PORT} of the head? Under Ray Client the head runs this run's "
            "Ray side, so a runtime_env from XMATCHER_RAY_RUNTIME_ENV must also work there."
        )
    return f"engine='{engine}' could not join {where}: {text}.{hint}"


# --------------------------------------------------------------------------- #
# what workers run
# --------------------------------------------------------------------------- #
def _package_dir() -> Path:
    import xmatcher  # noqa: PLC0415

    return Path(xmatcher.__file__).resolve().parent


def compose_runtime_env(delivery: Mapping[str, Any]) -> dict[str, Any]:
    """``delivery`` plus the driver's own xmatcher as a ``py_modules`` package.

    Ray zips the package, stores it in the cluster and unpacks it on every
    node first on ``sys.path``, so workers run exactly the driver's source
    (a working tree included) whatever xmatcher their environment has.
    """
    env = dict(delivery)
    env["py_modules"] = [str(_package_dir()), *(env.get("py_modules") or [])]
    env["excludes"] = [*(env.get("excludes") or []), "__pycache__/", "*.pyc"]
    return env


_DIGEST: str | None = None


def source_digest() -> str:
    """Short SHA-256 of the imported xmatcher package's files (bytecode excluded)."""
    global _DIGEST  # noqa: PLW0603 - computed once per process
    if _DIGEST is None:
        root = _package_dir()
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        _DIGEST = digest.hexdigest()[:16]
    return _DIGEST


def _ray_version() -> str | None:
    try:
        return importlib.metadata.version("ray")
    except importlib.metadata.PackageNotFoundError:
        return None


def _python_minor() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        # Importable without metadata (a source tree on sys.path): present,
        # version unknown, so it is not compared.
        return "unknown" if importlib.util.find_spec(name) is not None else None


def environment_report() -> dict[str, Any]:
    """What this process runs: Python minor, xmatcher source and library versions."""
    import xmatcher  # noqa: PLC0415

    return {
        "python": _python_minor(),
        "xmatcher": str(xmatcher.__version__),
        "xmatcher_digest": source_digest(),
        "packages": {name: _package_version(name) for name in CHECKED_PACKAGES},
        "executable": sys.executable,
        "host": socket.gethostname(),
    }


def writer_record() -> dict[str, Any]:
    """Who wrote an output: recorded in ``resume.state`` and partition footers."""
    import xmatcher  # noqa: PLC0415

    return {
        "xmatcher": str(xmatcher.__version__),
        "xmatcher_digest": source_digest(),
        "ray": _ray_version(),
    }


def warn_on_writer_change(prior: object, engine: str, out: Path) -> None:
    """Log when a resumed output was written by another xmatcher."""
    if not isinstance(prior, dict):
        return
    current = writer_record()
    if prior.get("xmatcher_digest") != current["xmatcher_digest"]:
        logger.warning(
            "%s: resuming %s, written by xmatcher %s (source %s); this run is xmatcher %s "
            "(source %s). Finished partitions are reused as they are.",
            engine,
            out,
            prior.get("xmatcher"),
            prior.get("xmatcher_digest"),
            current["xmatcher"],
            current["xmatcher_digest"],
        )


def _public(version: str) -> str:
    # 2.14.1+cu126 and 2.14.1 are one release built for other hardware.
    return version.split("+", 1)[0]


def environment_mismatches(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """How ``actual`` (a worker) differs from ``expected`` (the driver)."""
    problems = []
    if actual.get("python") != expected.get("python"):
        problems.append(f"Python {actual.get('python')} (driver {expected.get('python')})")
    if actual.get("xmatcher_digest") != expected.get("xmatcher_digest"):
        problems.append(
            f"xmatcher {actual.get('xmatcher')} source {actual.get('xmatcher_digest')} "
            f"(driver {expected.get('xmatcher')} source {expected.get('xmatcher_digest')}): "
            "the driver's xmatcher did not reach this worker"
        )
    have_all = actual.get("packages") or {}
    for name, want in (expected.get("packages") or {}).items():
        if want is None:
            continue
        have = have_all.get(name)
        if have is None:
            problems.append(f"{name} missing (driver {want})")
        elif "unknown" not in (have, want) and _public(have) != _public(want):
            problems.append(f"{name} {have} (driver {want})")
    return problems


def suggested_delivery(expected: Mapping[str, Any]) -> dict[str, Any]:
    """A ``uv`` runtime_env that installs the driver's library versions."""
    packages = expected.get("packages") or {}
    pins = [
        f"{name}=={_public(version)}"
        for name, version in packages.items()
        if version and version != "unknown" and name != "ray"
    ]
    return {"uv": pins}


def _skew_message(problems: Sequence[str], where: str, expected: Mapping[str, Any]) -> str:
    return (
        f"{where} does not run the driver's software: {'; '.join(problems)}. xmatcher ships "
        "its own code to the workers; their Python and libraries come from the worker image "
        f"or from {RUNTIME_ENV_ENV} (a Ray runtime_env as JSON, or @file). For example, to "
        "install the driver's versions on each node: "
        f"{RUNTIME_ENV_ENV}='{json.dumps(suggested_delivery(expected))}' "
        '(torch from PyPI is the CUDA build; for CPU-only pools use {"uv": {"packages": [...], '
        '"uv_pip_install_options": ["--extra-index-url", '
        '"https://download.pytorch.org/whl/cpu"]}}).'
    )


_CHECKED: set[str] = set()


def check_worker(expected: Mapping[str, Any] | None) -> None:
    """Refuse to run a task on a worker whose software differs from the driver's.

    Called first by every task, so a worker that joins mid-run (autoscaling,
    another pool's image) is checked too; the result is cached per process.
    """
    if not expected:
        return
    key = json.dumps(expected, sort_keys=True)
    if key in _CHECKED:
        return
    actual = environment_report()
    problems = environment_mismatches(expected, actual)
    if problems:
        where = f"Ray worker {actual['host']} ({actual['executable']})"
        raise CrossMatchError(_skew_message(problems, where, expected))
    _CHECKED.add(key)


def peak_rss_gib() -> float:
    """Peak resident set size of this process, GiB (``ru_maxrss``).

    Under Ray each xmatcher task runs in a fresh worker process
    (``max_calls=1``), so this is the task's own peak.
    """
    import resource  # noqa: PLC0415 - POSIX only, like the supported platforms

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB, macOS bytes.
    return round(peak / (_GIB if sys.platform == "darwin" else 1024**2), 3)


def start_task(expected: Mapping[str, Any] | None) -> None:
    """First call of every xmatcher Ray task: check the worker, limit its threads.

    Each task reserves one CPU, so PyTorch (torchsky's matching and epoch
    propagation) gets one thread; its default, one per core, would make the
    tasks Ray packs onto a node compete for every core.
    """
    check_worker(expected)
    import torch  # noqa: PLC0415 - a dependency of torchsky

    torch.set_num_threads(1)


# --------------------------------------------------------------------------- #
# joining
# --------------------------------------------------------------------------- #
@dataclass
class RaySession:
    """A joined cluster: where, how to drive it, what workers must run."""

    target: ClusterTarget
    settings: RaySettings
    #: True when this call started the connection (and must shut it down).
    owns: bool
    #: The driver's :func:`environment_report`; ``None`` when workers share
    #: the driver's machine and interpreter, or the caller set Ray up.
    expected: dict[str, Any] | None = None


def connect(ray: Any, *, engine: str, settings: RaySettings | None = None) -> RaySession:
    """Join the cluster :func:`resolve_target` names (see the module doc).

    A Ray the caller already initialised is used as it is.  A failed
    ``ray.init`` is followed by ``ray.shutdown()``: a half-started cluster
    would otherwise outlive the run.
    """
    settings = settings or RaySettings.from_env()
    if ray.is_initialized():
        return RaySession(ClusterTarget("", "caller"), settings, owns=False)
    target, token = _checked_target(engine)
    kwargs: dict[str, Any] = {
        "address": target.address,
        "ignore_reinit_error": True,
        "logging_level": logging.WARNING,
    }
    expected = None
    if target.remote:
        kwargs["runtime_env"] = compose_runtime_env(settings.runtime_env)
        expected = environment_report()
    try:
        with _token_environment(target, token):
            ray.init(**kwargs)
    except Exception as exc:
        ray.shutdown()
        raise RayInitError(
            _explain_init_failure(exc, target, engine, token), target=target
        ) from exc
    if target.remote:
        logger.info("%s: joined %s", engine, target.describe())
    return RaySession(target, settings, owns=True, expected=expected)


def put(ray: Any, value: Any, *, session: RaySession, engine: str, what: str) -> Any:
    """``ray.put`` that says why the Ray Client server could not load ``value``."""
    try:
        return ray.put(value)
    except Exception as exc:
        if not session.target.client:
            raise
        raise CrossMatchError(
            f"engine='{engine}': the Ray Client server on the head could not load the {what} "
            f"({' '.join(str(exc).split())[:300]}). Under Ray Client the head runs this run's "
            "Ray side, so it needs xmatcher's dependencies too: whatever provides them to the "
            f"workers ({RUNTIME_ENV_ENV} or the image) must also work on the head."
        ) from exc


# --------------------------------------------------------------------------- #
# preflight: software and visibility
# --------------------------------------------------------------------------- #
def _probe_task(token: str, out_dir: str | None, paths: Sequence[str]) -> dict[str, Any]:
    """Runs on one worker: its software, and what it sees of the driver's files."""
    report = environment_report()
    report["missing"] = [path for path in paths if not os.path.exists(path)]
    if out_dir is not None:
        out = Path(out_dir)
        note = out / f"{_PROBE_PREFIX}{token}.driver.tmp"
        try:
            report["sees_driver"] = note.read_text(encoding="utf-8") == token
        except OSError:
            report["sees_driver"] = False
        mine = out / f"{_PROBE_PREFIX}{token}.{uuid.uuid4().hex[:12]}.tmp"
        try:
            mine.write_text(token, encoding="utf-8")
            report["wrote"] = mine.name
        except OSError as exc:
            report["write_error"] = f"{type(exc).__name__}: {exc}"
    return report


def _worker_nodes(ray: Any) -> list[dict[str, Any]]:
    """Alive nodes that run tasks (a ``--num-cpus=0`` head does not)."""
    return [
        node
        for node in ray.nodes()
        if node.get("Alive", node.get("alive", True))
        and float((node.get("Resources") or {}).get("CPU", 0.0)) > 0
    ]


def _node_affinity(node_id: str) -> Any:
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy  # noqa: PLC0415

    return NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)


def preflight(
    ray: Any,
    session: RaySession,
    *,
    engine: str,
    out_dir: Path | None = None,
    paths: Sequence[Path] = (),
) -> None:
    """Check every worker before the first task: software, inputs, output.

    One probe per running worker node (at least one, which an autoscaling
    cluster starts a worker for).  Refuses with every problem found: a
    worker whose software differs (:func:`environment_mismatches`), inputs a
    worker cannot see, or an output directory that the workers and this
    driver do not share.  Nothing to check when the workers share the
    driver's machine.
    """
    if session.expected is None:
        return
    token = uuid.uuid4().hex[:16]
    driver_note = None
    if out_dir is not None:
        driver_note = out_dir / f"{_PROBE_PREFIX}{token}.driver.tmp"
        driver_note.write_text(token, encoding="utf-8")
    probe = ray.remote(_probe_task)
    nodes = _worker_nodes(ray)
    if nodes:
        items = [
            (str(node.get("NodeManagerAddress") or node["NodeID"]), node["NodeID"])
            for node in nodes
        ]
    else:
        items = [("the first worker", None)]
    args = (token, str(out_dir) if out_dir is not None else None, [str(p) for p in paths])

    def submit(item: tuple[str, str | None]) -> Any:
        _, node_id = item
        if node_id is None:
            return probe.options(num_cpus=1).remote(*args)
        return probe.options(num_cpus=0, scheduling_strategy=_node_affinity(node_id)).remote(*args)

    reports: list[tuple[str, dict[str, Any]]] = []
    try:
        run_bounded(
            ray,
            items,
            submit,
            lambda item, report: reports.append((item[0], report)),
            settings=session.settings,
            label=f"{engine} preflight",
            request_of=lambda item: {"CPU": 0.0 if item[1] else 1.0},
            target=session.target,
        )
        problems = _preflight_problems(reports, session.expected, out_dir)
    finally:
        if out_dir is not None:
            for note in out_dir.glob(f"{_PROBE_PREFIX}{token}.*tmp"):
                note.unlink(missing_ok=True)
    if problems:
        raise CrossMatchError(
            f"engine='{engine}' preflight on {session.target.describe()}: " + " ".join(problems)
        )
    hosts = ", ".join(sorted({report.get("host", "?") for _, report in reports}))
    logger.info("%s preflight passed on %d worker(s): %s", engine, len(reports), hosts)


def _preflight_problems(
    reports: Sequence[tuple[str, dict[str, Any]]],
    expected: Mapping[str, Any],
    out_dir: Path | None,
) -> list[str]:
    problems: list[str] = []
    shared = False
    for node, report in reports:
        where = f"Ray worker {report.get('host', node)} ({report.get('executable')})"
        skew = environment_mismatches(expected, report)
        if skew:
            problems.append(_skew_message(skew, where, expected))
        if report.get("missing"):
            problems.append(f"{where} cannot see {', '.join(report['missing'])}.")
            shared = True
        if out_dir is None:
            continue
        if report.get("write_error"):
            problems.append(f"{where} cannot write into {out_dir}: {report['write_error']}.")
            shared = True
        elif not (out_dir / str(report.get("wrote"))).is_file():
            problems.append(f"Files {where} writes into {out_dir} are not visible to this driver.")
            shared = True
        if not report.get("sees_driver"):
            problems.append(f"{where} does not see the files this driver writes into {out_dir}.")
            shared = True
    if shared:
        problems.append(
            "The workers and this driver must share the inputs and the output directory: put "
            "them on a filesystem every node mounts (on CANFAR, /arc), not a per-node one "
            "such as /scratch or /tmp."
        )
    return problems


# --------------------------------------------------------------------------- #
# bounded task loop and stall diagnostics
# --------------------------------------------------------------------------- #
def run_bounded[T](
    ray: Any,
    items: Iterable[T],
    submit: Callable[[T], Any],
    on_result: Callable[[T, Any], None],
    *,
    settings: RaySettings,
    label: str,
    request_of: Callable[[T], Mapping[str, float]],
    target: ClusterTarget | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run ``submit(item)`` for every item, at most ``settings.max_in_flight`` at once.

    ``on_result(item, result)`` sees each finished task in completion order;
    a task's error propagates.  When none finishes for
    ``settings.stall_seconds`` a warning explains what the tasks wait for
    (:func:`diagnose_stall`), again every ``stall_seconds``; a stall cancels
    nothing.  When the loop itself fails (a task's error, ``on_result``, an
    interrupt), the tasks still pending are cancelled before the error
    propagates, so they do not keep the cluster busy for a run that is over.
    Returns the number of tasks run.
    """
    pending: dict[Any, T] = {}
    source = iter(items)
    exhausted = False

    def top_up() -> None:
        nonlocal exhausted
        while not exhausted and len(pending) < settings.max_in_flight:
            try:
                item = next(source)
            except StopIteration:
                exhausted = True
                return
            pending[submit(item)] = item

    done = 0
    try:
        top_up()
        last_progress = clock()
        warn_at = last_progress + settings.stall_seconds
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1, timeout=_WAIT_S)
            if not ready:
                now = clock()
                if now >= warn_at:
                    logger.warning(
                        "%s",
                        _stall_message(
                            ray,
                            label=label,
                            outstanding=len(pending),
                            waited=now - last_progress,
                            requests=[request_of(item) for item in pending.values()],
                            target=target,
                        ),
                    )
                    warn_at = now + settings.stall_seconds
                continue
            if len(pending) > 1:
                ready, _ = ray.wait(list(pending), num_returns=len(pending), timeout=0)
            for ref in ready:
                item = pending.pop(ref)
                on_result(item, ray.get(ref))
                done += 1
            last_progress = clock()
            warn_at = last_progress + settings.stall_seconds
            top_up()
    except BaseException:
        _cancel(ray, pending)
        raise
    return done


def _cancel(ray: Any, refs: Iterable[Any]) -> None:
    """Best-effort ``ray.cancel`` of every ref; a failure to cancel is only logged."""
    for ref in list(refs):
        try:
            ray.cancel(ref)
        except Exception as exc:  # noqa: BLE001 - the original error matters more
            logger.debug("could not cancel a pending Ray task: %s", exc)


def _stall_message(
    ray: Any,
    *,
    label: str,
    outstanding: int,
    waited: float,
    requests: Sequence[Mapping[str, float]],
    target: ClusterTarget | None,
) -> str:
    """:func:`diagnose_stall`, which must never end the run it reports on."""
    try:
        return diagnose_stall(
            ray,
            label=label,
            outstanding=outstanding,
            waited=waited,
            requests=requests,
            target=target,
        )
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the run
        return (
            f"{label}: no task has finished for {_duration(waited)}; {outstanding} in flight. "
            f"Nothing is cancelled. The stall could not be diagnosed ({exc})."
        )


@dataclass(frozen=True)
class _Pool:
    name: str
    cores: float
    memory: float  # bytes a worker advertises to Ray


def _canfar_pools(cluster: str | None) -> list[_Pool] | None:
    """The pools of a canfar-lab cluster (``cluster.json``), ``None`` if unknown.

    The file belongs to canfar-lab and may be mid-write or of another shape:
    anything unreadable means "unknown", never an error of the run.
    """
    if not cluster:
        return None
    path = canfar_ray_home() / "clusters" / cluster / "cluster.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        specs = data.get("pools") or {}
        pools = []
        for name, spec in specs.items():
            if not isinstance(spec, dict) or int(spec.get("max_workers", 1) or 0) <= 0:
                continue
            ram = float(spec.get("ram_gb", 0) or 0)
            pools.append(
                _Pool(str(name), float(spec.get("cores", 0) or 0), ram * _POOL_HEAP_FRACTION * _GIB)
            )
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return pools


def _canfar_launch_errors(cluster: str, pools: Sequence[str]) -> list[str]:
    """Why the canfar-lab autoscaler cannot start workers for *pools*, from its status file.

    Like :func:`_canfar_pools`, an unreadable status file gives no reason.
    """
    path = canfar_ray_home() / "clusters" / cluster / "autoscaler-status.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        status = data.get("pools") or {}
        reasons = []
        for name in pools:
            pool = status.get(name)
            if not isinstance(pool, dict) or int(pool.get("running", 0) or 0) > 0:
                continue
            if pool.get("blocked"):
                reasons.append(f"pool {name} is blocked: {pool['blocked']}")
            elif pool.get("last_error") and int(pool.get("consecutive_failures", 0) or 0) > 0:
                reasons.append(
                    f"pool {name} failed its last {int(pool['consecutive_failures'])} "
                    f"launch(es): {pool['last_error']}"
                )
    except (OSError, ValueError, TypeError, AttributeError):
        return []
    return reasons


def largest_worker_memory(ray: Any, target: ClusterTarget | None) -> float:
    """The most Ray memory one worker can offer, in bytes (0: unknown).

    The larger of the running worker nodes (a head without CPUs runs no
    task) and, for a canfar-lab cluster, the pools its autoscaler can start.
    """
    try:
        running = [float((n.get("Resources") or {}).get("memory", 0.0)) for n in _worker_nodes(ray)]
    except Exception:  # noqa: BLE001 - unknown is an answer
        running = []
    pools = _canfar_pools(target.cluster if target else None) or []
    return max([*running, *(p.memory for p in pools)], default=0.0)


def require_memory_fit(
    ray: Any,
    target: ClusterTarget | None,
    reservations: Mapping[str, float],
    *,
    engine: str,
) -> None:
    """Refuse a run whose largest task reservation no worker can hold.

    ``reservations`` maps a task name to the Ray memory it reserves.  Ray
    would leave such a task pending forever; a reservation that is silently
    lowered to fit instead lets the task run out of memory.  Nothing is
    checked when the cluster's worker sizes are unknown (no worker running,
    no pool list): Ray then reports the task as pending and the stall
    diagnosis explains it.
    """
    if not reservations:
        return
    name, need = max(reservations.items(), key=lambda item: item[1])
    cap = largest_worker_memory(ray, target)
    if cap <= 0 or need <= cap:
        return
    where = target.describe() if target is not None else "the Ray cluster"
    smaller = (
        "make the task smaller (narrow wide inputs with `xmatcher project-hats` or split them "
        "into smaller HATS partitions), "
        if cap > TASK_BASE_BYTES
        else ""
    )
    raise CrossMatchError(
        f"engine='{engine}': task {name} reserves {need / _GIB:.1f} GiB of memory, more than "
        f"any worker of {where} offers ({cap / _GIB:.1f} GiB), of which "
        f"{TASK_BASE_BYTES / _GIB:.0f} GiB is the allowance for a worker process. Give the "
        f"cluster bigger workers, {smaller}or reserve less with --task-memory-scale "
        "(0 reserves nothing)."
    )


def _duration(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


def diagnose_stall(
    ray: Any,
    *,
    label: str,
    outstanding: int,
    waited: float,
    requests: Sequence[Mapping[str, float]],
    target: ClusterTarget | None = None,
) -> str:
    """Why no task has finished: infeasible, waiting for workers, or just long."""
    cpu = max((float(r.get("CPU", 0.0)) for r in requests), default=0.0)
    memory = max((float(r.get("memory", 0.0)) for r in requests), default=0.0)
    ask = f"{cpu:g} CPU" + (f" and {memory / _GIB:.1f} GiB of memory" if memory else "")
    head = (
        f"{label}: no task has finished for {_duration(waited)}; {outstanding} in flight, "
        f"the largest asking {ask}. Nothing is cancelled."
    )
    try:
        nodes = [
            (
                float((node.get("Resources") or {}).get("CPU", 0.0)),
                float((node.get("Resources") or {}).get("memory", 0.0)),
            )
            for node in _worker_nodes(ray)
        ]
        free = ray.available_resources()
        total = ray.cluster_resources()
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not fail the run
        return f"{head} The cluster could not be inspected ({exc})."
    fitting = [n for n in nodes if n[0] >= cpu and n[1] >= memory]
    if fitting:
        return (
            f"{head} {len(fitting)} running worker(s) can hold such a task "
            f"({float(free.get('CPU', 0.0)):g} of {float(total.get('CPU', 0.0)):g} CPUs free): "
            "the tasks are probably just long."
        )
    largest = (
        f"largest running worker: {max(n[0] for n in nodes):g} CPU / "
        f"{max(n[1] for n in nodes) / _GIB:.1f} GiB"
        if nodes
        else "no worker is running"
    )
    remedy = (
        "Lower the per-task memory (--chunk-memory-gib, --task-memory-scale) or give the "
        "cluster bigger workers."
    )
    pools = _canfar_pools(target.cluster if target else None)
    if pools is not None and target is not None:
        able = [p.name for p in pools if p.cores >= cpu and p.memory >= memory]
        if not able:
            shapes = ", ".join(f"{p.name} {p.cores:g}c/{p.memory / _GIB:.1f} GiB" for p in pools)
            return (
                f"{head} No pool of the CANFAR cluster '{target.cluster}' can ever hold one "
                f"({shapes or 'no pools'}): the tasks are infeasible. {remedy} For example "
                "`canfar lab cluster start --pool <name>:ram=<GB>`."
            )
        waiting = (
            f"{head} No running worker can hold one yet ({largest}); pool(s) {', '.join(able)} can"
        )
        failures = _canfar_launch_errors(target.cluster or "", able)
        if failures:
            return (
                f"{waiting}, but the autoscaler cannot start a worker: {'; '.join(failures)}. "
                "Until that is fixed, the tasks never start."
            )
        return (
            f"{waiting}, so the autoscaler should add one. If none starts, "
            "`canfar lab cluster status` shows the pending workers and Skaha's launch errors."
        )
    return (
        f"{head} No running worker can hold one ({largest}). Unless the cluster adds "
        f"bigger workers, the tasks never start. {remedy}"
    )


__all__ = [
    "CHECKED_PACKAGES",
    "DEFAULT_MAX_IN_FLIGHT",
    "DEFAULT_STALL_SECONDS",
    "MAX_IN_FLIGHT_ENV",
    "RAY_CLIENT_PORT",
    "RUNTIME_ENV_ENV",
    "STALL_SECONDS_ENV",
    "ClusterTarget",
    "RayInitError",
    "RaySession",
    "RaySettings",
    "check_target",
    "check_worker",
    "compose_runtime_env",
    "connect",
    "diagnose_stall",
    "environment_mismatches",
    "environment_report",
    "import_ray",
    "largest_worker_memory",
    "peak_rss_gib",
    "preflight",
    "put",
    "require_memory_fit",
    "resolve_target",
    "run_bounded",
    "start_task",
    "use_ray_token",
    "writer_record",
]
