"""Storage abstraction tests: LocalStorage round-trips, atomicity, the
VOSpace CLI argv seam, and traversal rejection at the storage boundary."""

from __future__ import annotations

import io
import os
import stat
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
    min_free_gib,
    open_storage,
    rate_limit_rps,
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
        vos._uri("a/../../victim.parquet")


def test_rel_symlink_cannot_escape_local_storage_root(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path / "cache")
    outside = tmp_path / "outside"
    outside.mkdir()
    store.root.mkdir()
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
    target.mkdir(parents=True)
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
        min_free_gib=0.0,
    )

    assert stats.failed == 1
    assert old_file.read_bytes() == b"old"


def test_vospace_python_stage_out_reuses_existing_parent(tmp_path: Path) -> None:
    """Repeated mkdirs of an existing container succeed, like `vmkdir -p`."""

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
    store._client = Client()

    assert store.list("catalogue") == ["dataset", "properties"]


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
    store._client = Client()

    assert store.exists("missing") is False
    assert store.size("missing") == -1
    assert store.list("missing") == []
    assert store.read_parquet("Npix=3")["id"].to_list() == [1, 2]
    store._client.denied = True
    for call in (store.exists, store.size, store.list):
        with pytest.raises(OSError, match="forbidden"):
            call("Npix=3")


def test_vospace_root_access_failure_is_not_a_mkdir(monkeypatch) -> None:
    """A denied root raises; only a missing root is created."""

    class Denied(Exception):
        errno = 13

    class Client:
        mkdirs: list[str] = []

        def get_node(self, uri: str):
            raise Denied("certificate expired")

        def mkdir(self, uri: str) -> None:
            self.mkdirs.append(uri)

    monkeypatch.setitem(sys.modules, "vos", types.SimpleNamespace(Client=Client))
    with pytest.raises(ConfigError, match="Cannot access VOSpace root.*certificate expired"):
        VOSpaceStorage("vos:probe/root")
    assert Client.mkdirs == []


def test_vospace_failed_upload_leaves_no_partial_node(tmp_path: Path) -> None:
    """The upload goes to a temporary node; on failure it is removed, the target untouched."""

    class Client:
        def __init__(self) -> None:
            self.nodes = {"vos:probe/root", "vos:probe/root/dataset"}
            self.calls: list[tuple[str, str]] = []

        def get_node(self, uri: str):
            if uri not in self.nodes:
                raise FileNotFoundError(uri)
            return types.SimpleNamespace(type="vos:ContainerNode")

        def copy(self, source: str, destination: str) -> None:
            self.calls.append(("copy", destination))
            self.nodes.add(destination)  # a partial node is left behind
            raise ConnectionResetError("connection reset")

        def delete(self, uri: str) -> None:
            self.calls.append(("delete", uri))
            self.nodes.discard(uri)

        def move(self, src: str, dst: str) -> None:
            self.calls.append(("move", dst))

    store = VOSpaceStorage.__new__(VOSpaceStorage)
    store.root = "vos:probe/root"
    store.read_only_root = None
    store._client = Client()
    local = tmp_path / "put.parquet"
    local.write_bytes(b"x")
    with pytest.raises(OSError, match="connection reset"):
        store.stage_out(local, "dataset/Npix=3.parquet")
    [(_, partial)] = [c for c in store._client.calls if c[0] == "copy"]
    assert partial.startswith("vos:probe/root/dataset/.Npix=3.parquet.") and partial.endswith(
        ".part"
    )
    assert ("delete", partial) in store._client.calls
    assert partial not in store._client.nodes
    assert not any(kind == "move" for kind, _ in store._client.calls)
    assert ("delete", "vos:probe/root/dataset/Npix=3.parquet") not in store._client.calls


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
    cfg = {"root": "/cfg/root", "replica_roots": ["vos:rep-a", "", "vos:rep-a", "vos:rep-b"]}
    assert all_cache_roots(cfg) == ["/cfg/root", "vos:rep-a", "vos:rep-b"]

    # env wins the primary slot; configured replicas still ride along
    monkeypatch.setenv(key, "/env/root")
    assert all_cache_roots(cfg) == ["/env/root", "vos:rep-a", "vos:rep-b"]
    assert all_cache_roots() == ["/env/root"]

    # env identical to a replica does not duplicate it
    assert all_cache_roots({"replica_roots": ["/env/root", "vos:rep-a"]}) == [
        "/env/root",
        "vos:rep-a",
    ]


def test_an_explicit_cache_root_replaces_the_default_one(monkeypatch) -> None:
    """The default root stayed behind it as a replica, and got a copy of each mirror."""
    monkeypatch.setenv("XMATCHER_CACHE_ROOT", "/env/root")
    replicas = {"root": "/cfg/root", "replica_roots": ["vos:rep-a", "~/rep"]}
    home = str(Path.home())
    assert all_cache_roots(replicas, "~/mine") == [f"{home}/mine", "vos:rep-a", f"{home}/rep"]
    assert all_cache_roots({"replica_roots": "/a:vos:b/c:/d"}, "/e") == [
        "/e",
        "/a",
        "vos:b/c",
        "/d",
    ]


def test_the_least_free_space_is_the_first_one_given(monkeypatch) -> None:
    monkeypatch.delenv("XMATCHER_MIN_FREE_GIB", raising=False)
    assert min_free_gib(None) == 10.0
    assert min_free_gib(None, {"min_free_gib": 3}) == 3.0
    monkeypatch.setenv("XMATCHER_MIN_FREE_GIB", "5")
    assert min_free_gib(None, {"min_free_gib": 3}) == 5.0
    # 0 turns the check off; it was read as "not given".
    assert min_free_gib(0.0, {"min_free_gib": 3}) == 0.0
    monkeypatch.setenv("XMATCHER_MIN_FREE_GIB", "ten")
    with pytest.raises(ConfigError, match="XMATCHER_MIN_FREE_GIB must be a number, not 'ten'"):
        min_free_gib(None)


def test_rate_limit_rps_resolution():
    assert rate_limit_rps(None) == 1.0
    assert rate_limit_rps(None, {"rate_limit_rps": 5}) == 5.0
    assert rate_limit_rps(2, {"rate_limit_rps": 5}) == 2.0
    # 0 is no limit, not "unset".
    assert rate_limit_rps(None, {"rate_limit_rps": 0}) == 0.0
    assert rate_limit_rps(0, {"rate_limit_rps": 5}) == 0.0


def test_default_output_root_uses_explicit_env(monkeypatch) -> None:
    """Bare output names use the working directory unless a root is set."""
    key = "XMATCHER_OUTPUT_ROOT"
    monkeypatch.delenv(key, raising=False)

    assert default_output_root() is None

    monkeypatch.setenv(key, "vos:hats/xmatcher")
    assert default_output_root() == "vos:hats/xmatcher"

    monkeypatch.setenv(key, "   ")
    assert default_output_root() is None


def test_vospace_requires_the_python_client(monkeypatch) -> None:
    """Without the python vos package, a vos: root is a ConfigError."""
    monkeypatch.setitem(sys.modules, "vos", None)  # import vos raises ImportError
    with pytest.raises(ConfigError, match="python 'vos' package"):
        VOSpaceStorage("vos:some/container")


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


def test_opening_a_storage_makes_no_folder(tmp_path: Path) -> None:
    """A replica on a disk that is not mounted cannot be made, and must not be."""
    store = open_storage(str(tmp_path / "gone" / "cache"))
    assert not store.exists("x") and store.list("") == []
    assert not (tmp_path / "gone").exists()
    store.write_parquet(pl.DataFrame({"a": [1]}), "x/a.parquet")
    assert store.exists("x/a.parquet")


def test_a_partition_directory_is_read_without_its_hidden_files(tmp_path: Path) -> None:
    """macOS leaves a ``._name`` beside each file it copies to a foreign disk."""
    part = tmp_path / "Npix=3"
    part.mkdir()
    for i in range(2):
        pl.DataFrame({"a": [i]}).write_parquet(part / f"{i}.parquet")
    (part / "._0.parquet").write_bytes(b"resource fork")
    store = LocalStorage(tmp_path)
    assert store.read_parquet("Npix=3", columns=["a"])["a"].to_list() == [0, 1]
    assert store.parquet_schema("Npix=3") == {"a": pl.Int64}
