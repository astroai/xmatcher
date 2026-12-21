"""Storage abstraction tests: LocalStorage round-trips, atomicity, the
VOSpace CLI argv seam, and traversal rejection at the storage boundary."""

from __future__ import annotations

import io
import os
import stat
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from xmatcher.exceptions import ConfigError
from xmatcher.storage import (
    LocalStorage,
    Storage,
    VOSpaceStorage,
    all_cache_roots,
    assert_headroom,
    default_cache_root,
    default_output_root,
    open_storage,
)


def test_local_roundtrip(tmp_path: Path) -> None:
    store = open_storage(tmp_path / "cache")
    assert isinstance(store, LocalStorage)

    df = pl.DataFrame({"id": [1, 2], "ra": [10.0, 11.0]})
    store.write_parquet(df, "c/part.parquet")
    assert store.exists("c/part.parquet")
    assert store.size("c/part.parquet") > 0
    assert store.list("c") == ["part.parquet"]
    assert store.read_parquet("c/part.parquet").equals(df)

    out = tmp_path / "stage.parquet"
    store.stage_in("c/part.parquet", out)
    assert out.exists()
    store.stage_out(out, "c/copy.parquet")
    assert store.read_parquet("c/copy.parquet").height == 2

    store.rename("c/part.parquet", "c/moved.parquet")
    assert not store.exists("c/part.parquet")
    assert store.exists("c/moved.parquet")

    store.rm("c/moved.parquet")
    assert not store.exists("c/moved.parquet")
    store.rm("c/moved.parquet")  # missing is a no-op
    store.rm("c")  # directories too


def test_write_parquet_atomic_failure_path(tmp_path: Path, monkeypatch) -> None:
    """A failed write leaves no partial target and no stray tmp file.

    Regression guard: writing directly to the target (no tmp + os.replace)
    would pass the old success-only assertion; here the failure path is
    exercised so the atomic contract actually has teeth.
    """
    store = LocalStorage(tmp_path)
    target = tmp_path / "x" / "y.parquet"
    store.write_parquet(pl.DataFrame({"a": [1]}), "x/y.parquet")
    before = target.read_bytes()

    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("polars.DataFrame.write_parquet", explode)
    with pytest.raises(OSError, match="disk full"):
        store.write_parquet(pl.DataFrame({"a": [2]}), "x/y.parquet")
    # pre-existing target untouched, no orphaned tmp
    assert target.read_bytes() == before
    assert list((tmp_path / "x").iterdir()) == [target]


def test_write_parquet_preserves_umask_created_permissions(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    previous_umask = os.umask(0o027)
    try:
        store.write_parquet(pl.DataFrame({"a": [1]}), "shared.parquet")
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE((tmp_path / "shared.parquet").stat().st_mode) == 0o640


def test_stage_out_failure_leaves_no_tmp(tmp_path: Path, monkeypatch) -> None:
    store = LocalStorage(tmp_path)
    src = tmp_path / "payload.dat"
    src.write_bytes(b"data-bytes")
    store.stage_out(src, "c/t.dat")
    assert (tmp_path / "c" / "t.dat").read_bytes() == b"data-bytes"

    def explode(*args, **kwargs):
        raise OSError("copy failed")

    monkeypatch.setattr("shutil.copy2", explode)
    with pytest.raises(OSError, match="copy failed"):
        store.stage_out(src, "c/t.dat")
    # pre-existing target untouched, no orphaned tmp
    assert (tmp_path / "c" / "t.dat").read_bytes() == b"data-bytes"
    assert sorted(p.name for p in (tmp_path / "c").iterdir()) == ["t.dat"]


def test_concurrent_stage_out_uses_distinct_temporary_files(tmp_path: Path, monkeypatch) -> None:
    store = LocalStorage(tmp_path / "cache")
    sources = [tmp_path / "one", tmp_path / "two"]
    sources[0].write_bytes(b"one")
    sources[1].write_bytes(b"two")
    both_opened = threading.Barrier(2)
    both_written = threading.Barrier(2)

    def synchronized_copy(src, dst):
        with Path(dst).open("wb") as handle:
            both_opened.wait(timeout=5)
            handle.write(Path(src).read_bytes())
            both_written.wait(timeout=5)

    monkeypatch.setattr("xmatcher.storage.shutil.copy2", synchronized_copy)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(store.stage_out, src, "same.dat") for src in sources]
        errors = [future.exception(timeout=10) for future in futures]

    assert errors == [None, None]
    assert (store.root / "same.dat").read_bytes() in {b"one", b"two"}


def test_rel_traversal_rejected(tmp_path: Path) -> None:
    """Server-controlled rels must not escape the storage root."""
    store = LocalStorage(tmp_path)
    victim = tmp_path.parent / "victim.parquet"
    victim.write_bytes(b"precious")
    for rel in ("../victim.parquet", "a/../../victim.parquet", ".."):
        with pytest.raises(ValueError, match="escapes the root"):
            store.write_parquet(pl.DataFrame({"a": [1]}), rel)
        with pytest.raises(ValueError, match="escapes the root"):
            store.stage_out(victim, rel)
    assert victim.read_bytes() == b"precious"
    # VOSpace URI building rejects traversal-shaped rels too
    vos = VOSpaceStorage.__new__(VOSpaceStorage)
    vos.root = "vos:x"
    with pytest.raises(ValueError, match="escapes the root"):
        vos._uri("../x.parquet")
    with pytest.raises(ValueError, match="escapes the root"):
        vos._argv("put", "/tmp/local", "a/../../victim.parquet")


def test_rel_symlink_cannot_escape_local_storage_root(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path / "cache")
    outside = tmp_path / "outside"
    outside.mkdir()
    (store.root / "escape").symlink_to(outside, target_is_directory=True)
    payload = tmp_path / "payload.dat"
    payload.write_bytes(b"must stay inside")

    with pytest.raises(ValueError, match="escapes the root"):
        store.stage_out(payload, "escape/payload.dat")

    assert not (outside / "payload.dat").exists()


def test_assert_headroom_uses_binary_gibibytes(tmp_path: Path, monkeypatch) -> None:
    from collections import namedtuple

    from xmatcher.exceptions import CrossMatchError

    DiskUsage = namedtuple("DiskUsage", "total used free")
    monkeypatch.setattr(
        "xmatcher.storage.shutil.disk_usage",
        lambda _: DiskUsage(2**40, 2**40 - 1_000_000_000, 1_000_000_000),
    )
    with pytest.raises(CrossMatchError, match="below the --min-free-gib floor"):
        assert_headroom(tmp_path, 1.0, "test filesystem")

    monkeypatch.setattr(
        "xmatcher.storage.shutil.disk_usage",
        lambda _: DiskUsage(2**40, 0, 1024**3),
    )
    assert_headroom(tmp_path, 1.0, "test filesystem")


def test_rm_unlinks_internal_symlinks_without_removing_their_targets(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path / "cache")
    target = store.root / "target"
    target.mkdir()
    alias = store.root / "alias"
    alias.symlink_to(target, target_is_directory=True)
    dangling = store.root / "dangling"
    dangling.symlink_to(store.root / "missing")

    store.rm("alias")
    store.rm("dangling")

    assert target.is_dir()
    assert not alias.is_symlink()
    assert not dangling.is_symlink()


class _VOSLikeStorage(Storage):
    """Local files with the VOS list/leaf behavior, without LocalStorage identity."""

    def __init__(self, root: Path, *, fail_stage_in: set[str] | None = None) -> None:
        self.local = LocalStorage(root)
        self.root = self.local.root
        self.fail_stage_in = fail_stage_in or set()

    def exists(self, rel: str) -> bool:
        return self.local.exists(rel)

    def size(self, rel: str) -> int:
        return self.local.size(rel)

    def list(self, rel: str) -> list[str]:
        path = self.local._path(rel)
        if not path.is_dir():
            return [path.name]  # vls on a leaf can echo the leaf basename.
        return sorted(child.name for child in path.iterdir())

    def stage_in(self, rel: str, local: Path) -> None:
        if rel in self.fail_stage_in:
            raise OSError("injected VOS backup read failure")
        self.local.stage_in(rel, local)

    def stage_out(self, local: Path, rel: str) -> None:
        self.local.stage_out(local, rel)

    def rm(self, rel: str) -> None:
        self.local.rm(rel)


def test_vos_replica_walk_descends_into_basename_listed_directories(tmp_path: Path) -> None:
    """VOS directory basenames must be traversed as directories, not staged as files."""
    from xmatcher.mirror import _replicate_tree

    source_root = tmp_path / "source"
    source = LocalStorage(source_root)
    files = {
        "catalogue/properties": b"hats_nrows=1\n",
        "catalogue/dataset/Norder=0/Dir=0/Npix=1.parquet": b"pixel",
        "catalogue/chunks/resume.state": b"resume",
    }
    for rel, content in files.items():
        path = source.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    _replicate_tree(_VOSLikeStorage(source_root), LocalStorage(tmp_path / "replica"), "catalogue")

    replica = tmp_path / "replica"
    assert {
        path.relative_to(replica).as_posix(): path.read_bytes()
        for path in replica.rglob("*")
        if path.is_file()
    } == files


def test_vos_backup_read_failure_preserves_existing_mirror_file(
    tmp_path: Path, monkeypatch
) -> None:
    """A failed backup read must not trigger cleanup of the pre-existing node."""
    from xmatcher import mirror
    from xmatcher.sources import CatalogueSource

    rel = "Norder=0/Dir=0/Npix=1.parquet"
    source_root = tmp_path / "remote"
    source_file = source_root / rel
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(b"new")
    source = _VOSLikeStorage(source_root)

    cache_root = tmp_path / "cache"
    src = CatalogueSource(
        name="catalogue",
        is_local=False,
        access_method="hats",
        access_identifier="vos:example/catalogue",
    )
    cache_rel = f"catalogue/{mirror._version_dir(src)}/{rel}"
    old_file = cache_root / cache_rel
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(b"old")
    cache = _VOSLikeStorage(cache_root, fail_stage_in={cache_rel})

    monkeypatch.setattr(
        mirror,
        "_remote_hats_listing",
        lambda *_args, **_kwargs: [{"rel": rel, "size": 3}],
    )
    monkeypatch.setattr(mirror, "open_storage", lambda _root: source)
    stats = mirror.SyncStats()

    mirror._mirror_remote_hats(
        src,
        cache,
        bucket=mirror.TokenBucket(0),
        force=True,
        workers=1,
        progress_cb=None,
        stats=stats,
        min_free_gb=0.0,
    )

    assert stats.failed == 1
    assert old_file.read_bytes() == b"old"


def _fake_vos_binary(monkeypatch, tmp_path: Path, scripts: dict[str, str] | None = None):
    """Install a fake ``vos`` binary with per-URI stdout scripts.

    ``scripts`` maps the last argv item (the URI or local path) to stdout;
    entries missing from the map emit nothing.
    """
    fake = tmp_path / "bin" / "vos"
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_text("#!/bin/sh\ncat", encoding="utf-8")
    fake.chmod(0o755)
    runs: list[list[str]] = []
    scripts = scripts or {}

    def fake_run(argv, **kw):
        runs.append(argv)
        out = scripts.get(argv[-1], "")
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    monkeypatch.setattr("shutil.which", lambda name, **kw: str(fake) if name == "vos" else None)
    monkeypatch.setattr("xmatcher.storage.subprocess.run", fake_run)
    return runs


def test_vospace_argv_seam(monkeypatch, tmp_path) -> None:
    """The vos CLI argv seam is pinned.

    Verified here against the reference pyvos console scripts: ``vls`` has no
    ``--recursive``/``-L`` flags and ``vrm`` has no ``--force``, so this test
    would fail loudly if anyone reintroduces those non-portable flags.
    """
    runs = _fake_vos_binary(
        monkeypatch, tmp_path, scripts={"vos:probe/root": "dataset\nproperties\n"}
    )
    store = VOSpaceStorage("vos:probe/root")  # _ensure_root probes vls
    assert runs[-1] == ["vos", "vls", "vos:probe/root"]

    store.list("dataset")
    assert ["vos", "vls", "vos:probe/root/dataset"] in runs
    assert not any("--recursive" in r for r in runs)

    store.list("")
    assert ["vos", "vls", "vos:probe/root"] in runs

    store.size("dataset/Npix=3.parquet")
    assert ["vos", "vls", "-l", "vos:probe/root/dataset/Npix=3.parquet"] in runs
    assert not any("-L" in r for r in runs)

    store.rm("dataset/Npix=3.parquet")
    assert ["vos", "vrm", "vos:probe/root/dataset/Npix=3.parquet"] in runs
    assert not any("--force" in r for r in runs)

    store.stage_in("dataset/Npix=3.parquet", Path("/tmp/go.parquet"))
    assert ["vos", "vcp", "vos:probe/root/dataset/Npix=3.parquet", "/tmp/go.parquet"] in runs

    store.mkdir("dataset")
    assert ["vos", "vmkdir", "-p", "vos:probe/root/dataset"] in runs


def test_vospace_list_parses_basenames_and_sizes(monkeypatch, tmp_path) -> None:
    """vls output (basenames, no trailing slash on dirs) feeds _walk_all_files."""
    long_out = (
        "-rw-r--r--  usr  grp  1234  2024-01-01  Npix=3.parquet\n"
        "-rw-r--r--  usr  grp  0  2024-01-01  dataset\n"
    )
    runs = _fake_vos_binary(
        monkeypatch,
        tmp_path,
        scripts={
            "vos:probe/root/data/Npix=3.parquet": long_out,
            "vos:probe/root/data": "Npix=3.parquet\ndataset/\n",
        },
    )
    store = VOSpaceStorage("vos:probe/root")
    # list dir: basename-only entries, trailing slashes stripped
    names = store.list("data")
    assert names == ["Npix=3.parquet", "dataset"]
    # size: the numeric column closest to the name wins (not the year)
    assert store.size("data/Npix=3.parquet") == 1234
    assert ["vos", "vls", "-l", "vos:probe/root/data/Npix=3.parquet"] in runs


def test_vospace_stage_out_mkdirs_parents(monkeypatch, tmp_path) -> None:
    """vcp does not create intermediate containers; stage_out must mkdir first.

    The upload goes to a temporary node that is renamed over the target.
    """
    runs = _fake_vos_binary(monkeypatch, tmp_path)
    store = VOSpaceStorage("vos:probe/root")
    local = tmp_path / "put.parquet"
    local.write_bytes(b"x")
    store.stage_out(local, "name/v1/dataset/Npix=3.parquet")
    final = "vos:probe/root/name/v1/dataset/Npix=3.parquet"
    mkdir = runs.index(["vos", "vmkdir", "-p", "vos:probe/root/name/v1/dataset"])
    [put] = [i for i, r in enumerate(runs) if r[:3] == ["vos", "vcp", str(local)]]
    tmp = runs[put][3]
    assert tmp.startswith("vos:probe/root/name/v1/dataset/.Npix=3.parquet.")
    assert tmp.endswith(".part")
    assert mkdir < put < runs.index(["vos", "vrm", final]) < runs.index(["vos", "vmv", tmp, final])


def test_vospace_python_stage_out_reuses_existing_parent(tmp_path: Path) -> None:
    """The python-vos fallback must tolerate repeated mkdirs like `vmkdir -p`."""

    class Node:
        def __init__(self, node_type: str) -> None:
            self.type = node_type

    class Client:
        def __init__(self) -> None:
            self.nodes = {"vos:probe/root": Node("vos:ContainerNode")}
            self.mkdir_calls: list[str] = []
            self.copied: dict[str, bytes] = {}

        def get_node(self, uri: str) -> Node:
            if uri not in self.nodes:
                raise FileNotFoundError(uri)
            return self.nodes[uri]

        def mkdir(self, uri: str) -> None:
            self.mkdir_calls.append(uri)
            if uri in self.nodes:
                raise FileExistsError(uri)
            self.nodes[uri] = Node("vos:ContainerNode")

        def copy(self, source: str, destination: str) -> None:
            self.copied[destination] = Path(source).read_bytes()
            self.nodes[destination] = Node("vos:DataNode")

        def delete(self, uri: str) -> None:
            if uri not in self.nodes:
                raise FileNotFoundError(uri)
            del self.nodes[uri]
            self.copied.pop(uri, None)

        def move(self, src: str, dst: str) -> None:
            self.nodes[dst] = self.nodes.pop(src)
            self.copied[dst] = self.copied.pop(src)

    store = VOSpaceStorage.__new__(VOSpaceStorage)
    store.root = "vos:probe/root"
    store._binary = None
    store._client = Client()
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    store.stage_out(first, "dataset/first.parquet")
    store.stage_out(second, "dataset/second.parquet")
    store.stage_out(second, "dataset/first.parquet")  # replaces the existing node

    assert store._client.copied == {
        "vos:probe/root/dataset/first.parquet": b"second",
        "vos:probe/root/dataset/second.parquet": b"second",
    }
    assert store._client.mkdir_calls == ["vos:probe/root/dataset"]
    # Every ancestor of a deep target is created, one level at a time.
    store.stage_out(first, "a/b/c/deep.parquet")
    assert store._client.mkdir_calls[1:] == [
        "vos:probe/root/a",
        "vos:probe/root/a/b",
        "vos:probe/root/a/b/c",
    ]
    assert store._client.copied["vos:probe/root/a/b/c/deep.parquet"] == b"first"

    store._client.nodes["vos:probe/root/not-a-container"] = Node("vos:DataNode")
    with pytest.raises(OSError, match="exists and is not a container"):
        store.mkdir("not-a-container")


def test_vospace_python_list_normalizes_names() -> None:
    """python-vos 3.7 returns child names, not Node objects, from listdir."""

    class Node:
        uri = "vos:probe/root/catalogue/dataset/"

    class Client:
        def listdir(self, uri: str) -> list[object]:
            assert uri == "vos:probe/root/catalogue"
            return ["properties", Node()]

    store = VOSpaceStorage.__new__(VOSpaceStorage)
    store.root = "vos:probe/root"
    store._binary = None
    store._client = Client()

    assert store.list("catalogue") == ["dataset", "properties"]


def _scripted_vos(monkeypatch, tmp_path: Path, handler):
    """Install a fake ``vos`` binary whose result comes from ``handler(argv)``.

    ``handler`` returns ``(returncode, stdout, stderr)``; the calls and their
    ``timeout`` keyword are recorded.
    """
    fake = tmp_path / "bin" / "vos"
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_text("#!/bin/sh\ncat", encoding="utf-8")
    fake.chmod(0o755)
    runs: list[tuple[list[str], float | None]] = []

    def fake_run(argv, **kw):
        runs.append((argv, kw.get("timeout")))
        code, out, err = handler(argv)
        return subprocess.CompletedProcess(argv, code, stdout=out, stderr=err)

    monkeypatch.setattr("shutil.which", lambda name, **kw: str(fake) if name == "vos" else None)
    monkeypatch.setattr("xmatcher.storage.subprocess.run", fake_run)
    return runs


def test_vospace_cli_missing_is_absent_but_failures_raise(monkeypatch, tmp_path) -> None:
    """Exit ENOENT means missing; an auth or network failure must not read as absent."""
    import errno

    status = {"code": 0, "err": ""}

    def handler(argv):
        if argv[-1] == "vos:probe/root":
            return 0, "", ""
        return status["code"], "", status["err"]

    _scripted_vos(monkeypatch, tmp_path, handler)
    store = VOSpaceStorage("vos:probe/root")
    status.update(code=errno.ENOENT, err="ERROR:: NodeNotFound: vos:probe/root/x")
    assert store.exists("x") is False
    assert store.size("x") == -1
    assert store.list("x") == []
    store.rm("x")  # a missing node is a no-op
    status.update(code=errno.EACCES, err="ERROR:: permission denied (certificate expired)")
    for call in (store.exists, store.size, store.list, store.rm):
        with pytest.raises(OSError, match="certificate expired"):
            call("x")
    # A usage error also exits 2, but is a failure, not a missing node.
    status.update(code=errno.ENOENT, err="usage: vls [-h] node\nvls: error: bad flag")
    with pytest.raises(OSError, match="usage"):
        store.exists("x")


def test_vospace_cli_root_access_failure_is_not_a_mkdir(monkeypatch, tmp_path) -> None:
    import errno

    runs = _scripted_vos(monkeypatch, tmp_path, lambda argv: (errno.EACCES, "", "denied"))
    with pytest.raises(ConfigError, match="Cannot access VOSpace root"):
        VOSpaceStorage("vos:probe/root")
    assert not any(argv[1] == "vmkdir" for argv, _ in runs)


def test_vospace_cli_commands_time_out(monkeypatch, tmp_path) -> None:
    from xmatcher import storage

    runs = _scripted_vos(monkeypatch, tmp_path, lambda argv: (0, "", ""))
    store = VOSpaceStorage("vos:probe/root")
    store.stage_in("a.parquet", tmp_path / "a.parquet")
    timeouts = {argv[1]: timeout for argv, timeout in runs}
    assert timeouts == {"vls": storage.VOS_TIMEOUT_S, "vcp": storage.VOS_TRANSFER_TIMEOUT_S}

    def hang(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    monkeypatch.setattr("xmatcher.storage.subprocess.run", hang)
    with pytest.raises(OSError, match="timed out"):
        store.exists("a.parquet")


def test_vospace_failed_upload_leaves_no_partial_node(monkeypatch, tmp_path) -> None:
    def handler(argv):
        if argv[1] == "vcp":
            return 1, "", "ERROR:: connection reset"
        return 0, "", ""

    runs = _scripted_vos(monkeypatch, tmp_path, handler)
    store = VOSpaceStorage("vos:probe/root")
    local = tmp_path / "put.parquet"
    local.write_bytes(b"x")
    with pytest.raises(OSError, match="connection reset"):
        store.stage_out(local, "dataset/Npix=3.parquet")
    calls = [argv for argv, _ in runs]
    [put] = [argv for argv in calls if argv[1] == "vcp"]
    assert put[-1] != "vos:probe/root/dataset/Npix=3.parquet"
    assert ["vos", "vrm", put[-1]] in calls  # the partial upload is removed
    assert not any(argv[1] == "vmv" for argv in calls)
    assert ["vos", "vrm", "vos:probe/root/dataset/Npix=3.parquet"] not in calls


def test_vospace_reads_directory_partitions(monkeypatch, tmp_path) -> None:
    """A HATS ``Npix=N/`` partition is staged as a directory and read whole."""
    parts = [pl.DataFrame({"id": [1, 2]}), pl.DataFrame({"id": [3]})]

    def handler(argv):
        if argv[1] == "vcp":  # `vcp` copies a container recursively
            local = Path(argv[-1])
            local.mkdir()
            for i, frame in enumerate(parts):
                frame.write_parquet(local / f"part{i}.parquet")
        return 0, "", ""

    _scripted_vos(monkeypatch, tmp_path, handler)
    store = VOSpaceStorage("vos:probe/root")
    assert store.read_parquet("dataset/Norder=0/Dir=0/Npix=3")["id"].to_list() == [1, 2, 3]
    assert store.parquet_schema("dataset/Norder=0/Dir=0/Npix=3") == {"id": pl.Int64}


def test_vospace_python_client_failures_and_directories(tmp_path: Path) -> None:
    class Node:
        def __init__(self, node_type: str) -> None:
            self.type = node_type
            self.props = {"length": "3"}

    class Denied(Exception):
        errno = 13

    class Client:
        def __init__(self) -> None:
            self.files = {
                "vos:probe/root/Npix=3/part0.parquet": tmp_path / "src0.parquet",
                "vos:probe/root/Npix=3/part1.parquet": tmp_path / "src1.parquet",
            }
            self.denied = False

        def get_node(self, uri: str) -> Node:
            if self.denied:
                raise Denied("forbidden")
            if uri in self.files:
                return Node("vos:DataNode")
            if uri in ("vos:probe/root", "vos:probe/root/Npix=3"):
                return Node("vos:ContainerNode")
            raise FileNotFoundError(uri)

        def isdir(self, uri: str) -> bool:
            return self.get_node(uri).type == "vos:ContainerNode"

        def listdir(self, uri: str) -> list[str]:
            self.get_node(uri)
            prefix = uri.rstrip("/") + "/"
            return sorted(
                {u[len(prefix) :].split("/")[0] for u in self.files if u.startswith(prefix)}
            )

        def copy(self, source: str, destination: str) -> None:
            Path(destination).write_bytes(self.files[source].read_bytes())

    pl.DataFrame({"id": [1]}).write_parquet(tmp_path / "src0.parquet")
    pl.DataFrame({"id": [2]}).write_parquet(tmp_path / "src1.parquet")
    store = VOSpaceStorage.__new__(VOSpaceStorage)
    store.root = "vos:probe/root"
    store._binary = None
    store._client = Client()

    assert store.exists("missing") is False
    assert store.size("missing") == -1
    assert store.list("missing") == []
    assert store.read_parquet("Npix=3")["id"].to_list() == [1, 2]
    store._client.denied = True
    for call in (store.exists, store.size, store.list):
        with pytest.raises(OSError, match="forbidden"):
            call("Npix=3")


def test_open_storage_routing(tmp_path: Path) -> None:
    assert isinstance(open_storage(tmp_path), LocalStorage)
    assert isinstance(open_storage(str(tmp_path)), LocalStorage)


def test_default_cache_root(monkeypatch) -> None:
    key = "XMATCHER_CACHE_ROOT"
    monkeypatch.delenv(key, raising=False)
    assert default_cache_root() == str(Path.home() / ".cache" / "xmatcher")
    monkeypatch.setenv(key, "/tmp/xc-root")
    assert default_cache_root() == "/tmp/xc-root"


def test_all_cache_roots_precedence_and_dedup(monkeypatch) -> None:
    """Primary = $XMATCHER_CACHE_ROOT > cache.root > default; replicas follow."""
    key = "XMATCHER_CACHE_ROOT"
    default = str(Path.home() / ".cache" / "xmatcher")
    monkeypatch.delenv(key, raising=False)

    # unset everything -> the default root alone (never [])
    assert all_cache_roots() == [default]

    # config root primary, replicas appended, blanks dropped
    cfg = {"root": "/cfg/root", "roots": ["vos:rep-a", "", "vos:rep-a", "vos:rep-b"]}
    assert all_cache_roots(cfg) == ["/cfg/root", "vos:rep-a", "vos:rep-b"]

    # env wins the primary slot; configured replicas still ride along
    monkeypatch.setenv(key, "/env/root")
    assert all_cache_roots(cfg) == ["/env/root", "vos:rep-a", "vos:rep-b"]
    assert all_cache_roots() == ["/env/root"]

    # env identical to a replica does not duplicate it
    assert all_cache_roots({"roots": ["/env/root", "vos:rep-a"]}) == [
        "/env/root",
        "vos:rep-a",
    ]


def test_default_output_root_uses_explicit_env(monkeypatch) -> None:
    """Bare output names use the working directory unless a root is set."""
    key = "XMATCHER_OUTPUT_ROOT"
    monkeypatch.delenv(key, raising=False)

    assert default_output_root() is None

    monkeypatch.setenv(key, "vos:hats/xmatcher")
    assert default_output_root() == "vos:hats/xmatcher"

    monkeypatch.setenv(key, "   ")
    assert default_output_root() is None


def test_vospace_requires_backend(monkeypatch) -> None:
    """Without a vos binary or python package, a vos: root is a ConfigError."""
    monkeypatch.setattr("shutil.which", lambda name, **kw: None)
    saved = sys.modules.pop("vos", None)
    try:
        with pytest.raises(ConfigError, match="VOSpace cache root"):
            VOSpaceStorage("vos:some/container")
    finally:
        if saved is not None:
            sys.modules["vos"] = saved


class _RangeClient:
    """A python-vos client serving files with HTTP range requests, counting the bytes."""

    def __init__(self, files: dict[str, Path], *, honour_range: bool = True) -> None:
        self.files = files
        self.honour_range = honour_range
        self.bytes_served = 0
        self.ranges: list[str] = []

    def get_node(self, uri: str):
        if uri in self.files:
            return types.SimpleNamespace(
                type="vos:DataNode", props={"length": str(self.files[uri].stat().st_size)}
            )
        if any(u.startswith(uri.rstrip("/") + "/") for u in self.files):
            return types.SimpleNamespace(type="vos:ContainerNode", props={})
        raise FileNotFoundError(uri)

    def isdir(self, uri: str) -> bool:
        return self.get_node(uri).type == "vos:ContainerNode"

    def listdir(self, uri: str) -> list[str]:
        prefix = uri.rstrip("/") + "/"
        return sorted({u[len(prefix) :].split("/")[0] for u in self.files if u.startswith(prefix)})

    def copy(self, source: str, destination: str) -> None:
        raise AssertionError(f"a footer read copied the whole of {source}")

    def open(self, uri: str, view: str | None = None, byte_range: str | None = None):
        assert view == "data" and byte_range is not None and byte_range.startswith("bytes=")
        self.ranges.append(byte_range)
        body = self.files[uri].read_bytes()
        start, end = (int(v) for v in byte_range.removeprefix("bytes=").split("-"))
        payload = body[start : end + 1] if self.honour_range else body
        self.bytes_served += len(payload)
        stream = io.BytesIO(payload)
        status = 206 if self.honour_range else 200
        return types.SimpleNamespace(
            read=stream.read, close=stream.close, resp=types.SimpleNamespace(status_code=status)
        )


def _range_store(client: _RangeClient) -> VOSpaceStorage:
    store = VOSpaceStorage.__new__(VOSpaceStorage)
    store.root = "vos:probe/root"
    store._binary = None
    store._client = client
    return store


def test_vospace_footers_are_read_with_byte_ranges_not_whole_files(tmp_path: Path) -> None:
    """Row counts and schemas of a vos: partition read only its footer (audit 2.7)."""
    rng = np.random.default_rng(0)
    big = pl.DataFrame({"id": np.arange(200_000), "flux": rng.normal(size=200_000)})
    big.write_parquet(tmp_path / "big.parquet", compression="uncompressed")
    pl.DataFrame({"id": [1, 2], "flux": [0.5, 0.25]}).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame({"id": [3], "flux": [0.125]}).write_parquet(tmp_path / "b.parquet")
    client = _RangeClient(
        {
            "vos:probe/root/Npix=1.parquet": tmp_path / "big.parquet",
            "vos:probe/root/Npix=2/a.parquet": tmp_path / "a.parquet",
            "vos:probe/root/Npix=2/b.parquet": tmp_path / "b.parquet",
        }
    )
    store = _range_store(client)
    size = (tmp_path / "big.parquet").stat().st_size
    assert store.parquet_row_count("Npix=1.parquet") == 200_000
    assert store.parquet_schema("Npix=1.parquet") == {"id": pl.Int64, "flux": pl.Float64}
    assert client.bytes_served < size / 20, (client.bytes_served, size)
    assert store.parquet_row_count("Npix=2") == 3
    assert [f.num_rows for f in store.parquet_footers("Npix=2")] == [2, 1]
    with pytest.raises(FileNotFoundError):
        store.parquet_footers("Npix=9.parquet")
    local = LocalStorage(tmp_path)
    assert local.parquet_row_count("big.parquet") == 200_000


def test_vospace_footer_read_refuses_a_server_that_ignores_the_range(tmp_path: Path) -> None:
    frame = pl.DataFrame({"id": np.arange(200_000)})
    frame.write_parquet(tmp_path / "f.parquet", compression="uncompressed")
    store = _range_store(
        _RangeClient({"vos:probe/root/f.parquet": tmp_path / "f.parquet"}, honour_range=False)
    )
    with pytest.raises(OSError, match="ignored the byte range"):
        store.parquet_row_count("f.parquet")
