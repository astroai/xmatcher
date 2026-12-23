"""A ``vos:`` output of a distributed match, on a VOSpace that is a local directory."""

from __future__ import annotations

import errno
import shutil
import sys
import types
from pathlib import Path

import polars as pl
import pytest

from xmatcher import CrossMatch, ray_union, write_frame
from xmatcher.exceptions import InputError, OptionError
from xmatcher.vos_output import STAGING_DIR, StagedTree


@pytest.fixture
def space(tmp_path, monkeypatch) -> Path:
    """The directory behind ``vos:``, served by a stand-in of the ``vos`` package."""
    root = tmp_path / "vospace"

    def local(uri: str) -> Path:
        return root / uri.removeprefix("vos:") if uri.startswith("vos:") else Path(uri)

    class Client:
        def get_node(self, uri: str) -> types.SimpleNamespace:
            path = local(uri)
            if not path.exists():
                raise FileNotFoundError(errno.ENOENT, "no such node", uri)
            kind = "vos:ContainerNode" if path.is_dir() else "vos:DataNode"
            return types.SimpleNamespace(uri=uri, type=kind, props={})

        def isdir(self, uri: str) -> bool:
            return self.get_node(uri).type == "vos:ContainerNode"

        def listdir(self, uri: str) -> list[str]:
            return sorted(p.name for p in local(uri).iterdir()) if self.isdir(uri) else [uri]

        def mkdir(self, uri: str) -> None:
            local(uri).mkdir()

        def copy(self, source: str, target: str) -> None:
            copied.append(source if source.startswith("vos:") else target)
            shutil.copyfile(local(source), local(target))

        def move(self, source: str, target: str) -> None:
            local(source).rename(local(target))

        def delete(self, uri: str) -> None:
            local(uri).rmdir() if self.isdir(uri) else local(uri).unlink()

    copied: list[str] = []
    Client.copied = copied  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vos", types.SimpleNamespace(Client=Client))  # type: ignore[arg-type]
    (root / "me" / "other.hats").mkdir(parents=True)
    (root / "me" / "other.hats" / "Npix=0.parquet").write_text("another catalogue")
    return root


def _write(tree: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text)


def _read(tree: Path) -> dict[str, str]:
    return {str(p.relative_to(tree)): p.read_text() for p in tree.rglob("*") if p.is_file()}


def test_only_the_named_tree_is_copied(space, tmp_path):
    """The whole container, every other catalogue in it too, was copied both ways."""
    _write(space / "me" / "out.hats", {"resume.state": "old", "dataset/Npix=1.parquet": "1"})
    staged = StagedTree("vos:me/out.hats", tmp_path)
    staged.fetch()
    assert _read(staged.path) == {"resume.state": "old", "dataset/Npix=1.parquet": "1"}
    _write(staged.path, {"resume.state": "new", "dataset/Npix=2.parquet": "2"})
    (staged.path / "dataset/Npix=1.parquet").unlink()  # the run has other partitions
    staged.upload()
    assert _read(space / "me" / "out.hats") == {
        "resume.state": "new",
        "dataset/Npix=2.parquet": "2",
    }
    assert _read(space / "me" / "other.hats") == {"Npix=0.parquet": "another catalogue"}
    client = sys.modules["vos"].Client
    assert not [uri for uri in client.copied if "other.hats" in uri]
    assert list((tmp_path / STAGING_DIR).iterdir()) == []


def test_an_output_without_a_container_is_an_option_error(space, tmp_path):
    with pytest.raises(OptionError, match="names no tree in a VOSpace container"):
        StagedTree("vos:out.hats", tmp_path)


@pytest.fixture
def inputs(tmp_path) -> list[Path]:
    paths = [tmp_path / "a.hats", tmp_path / "b.hats"]
    frame = pl.DataFrame({"id": [1, 2], "ra": [10.0, 20.0], "dec": [1.0, 2.0]})
    for path in paths:
        write_frame(frame, path)
    return paths


def test_a_failed_run_is_continued_by_the_next_one(space, tmp_path, inputs, monkeypatch):
    """Its finished chunks were left in a directory that no later run looked at."""
    seen: list[dict[str, str]] = []

    def match(trees, *, output_file, **_):
        out = Path(output_file)
        seen.append({k: v for k, v in _read(out).items() if k != "run.jsonl"})
        _write(out, {f"chunk{len(seen)}": "done"})
        if len(seen) == 1:
            raise OSError("a worker was lost")

    monkeypatch.setattr(ray_union, "ray_union_match", match)
    matcher = CrossMatch()
    run = {"engine": "ray-union", "radius_arcsec": 1.0, "cache_root": str(tmp_path / "cache")}
    with pytest.raises(OSError, match="a worker was lost"):
        matcher.union_match(inputs, "vos:me/new.hats", **run)
    assert not (space / "me" / "new.hats").exists()
    matcher.union_match(inputs, "vos:me/new.hats", **run)
    assert seen == [{}, {"chunk1": "done"}]
    result = _read(space / "me" / "new.hats")
    assert result.pop("run.jsonl").count('"event": "attempt_start"') == 2
    assert result == {"chunk1": "done", "chunk2": "done"}


def test_a_wrong_input_is_not_tried_again(space, tmp_path, inputs, monkeypatch):
    tries: list[int] = []

    def match(trees, **_):
        tries.append(1)
        raise InputError("no such column")

    monkeypatch.setattr(ray_union, "ray_union_match", match)
    with pytest.raises(InputError, match="no such column"):
        CrossMatch().union_match(
            inputs,
            tmp_path / "out.hats",
            engine="ray-union",
            radius_arcsec=1.0,
            retries=3,
            cache_root=str(tmp_path / "cache"),
        )
    assert len(tries) == 1


def test_a_written_tree_replaces_the_one_that_stands_there(space):
    """The partitions of the earlier result stayed among those of the new one."""
    frame = pl.DataFrame({"id": [1, 2], "ra": [10.0, 200.0], "dec": [1.0, -50.0]})
    output = space / "me" / "matched.hats"
    _write(space / "me" / "matched.hats.old", {"notes.txt": "my backup"})
    write_frame(frame, "vos:me/matched.hats")
    write_frame(frame.head(1), "vos:me/matched.hats")
    assert pl.concat(map(pl.read_parquet, output.rglob("Npix=*.parquet")))["id"].to_list() == [1]
    assert sorted(p.name for p in (space / "me").iterdir()) == [
        "matched.hats",
        "matched.hats.old",
        "other.hats",
    ]
    assert _read(space / "me" / "matched.hats.old") == {"notes.txt": "my backup"}


def test_a_container_with_other_files_is_not_replaced(space):
    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [1.0]})
    with pytest.raises(InputError, match="contains other files"):
        write_frame(frame, "vos:me/other.hats")
    assert _read(space / "me" / "other.hats") == {"Npix=0.parquet": "another catalogue"}
