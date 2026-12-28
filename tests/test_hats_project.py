from __future__ import annotations

import functools
import json
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from xmatcher.exceptions import CrossMatchError, InputError, OptionError
from xmatcher.hats_project import project_hats
from xmatcher.mirror import _write_hats_native
from xmatcher.sources import CatalogueSource


def _source(path: Path) -> CatalogueSource:
    return CatalogueSource(
        name="wide",
        is_local=True,
        path=path,
        access_method="hats",
        ra_column="ra",
        dec_column="dec",
        id_column="id",
    )


@pytest.fixture()
def wide_hats(tmp_path: Path) -> Path:
    frame = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "ra": [10.0, 20.0, 30.0],
            "dec": [0.0, 1.0, -1.0],
            "mag": [12.0, 13.0, 14.0],
            "extra": ["a", "b", "c"],
        }
    )
    _write_hats_native(frame, tmp_path / "wide", ra_column="ra", dec_column="dec")
    return tmp_path / "wide"


def test_project_hats_keeps_rows_and_selected_columns(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow"
    stats = project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True)
    assert stats["rows"] == 3
    result = pl.read_parquet(next((out / "dataset").glob("Norder=*/*/*.parquet"))).sort("id")
    assert result.columns == ["id", "ra", "dec"]
    assert result["id"].to_list() == [1, 2, 3]
    assert "hats_nrows=3" in (out / "hats.properties").read_text()
    assert (out / "partition_info.csv").is_file()


def test_project_hats_rejects_missing_column(wide_hats: Path, tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"has no column 'nope'\.$"):
        project_hats(_source(wide_hats), tmp_path / "narrow", ["id", "nope"], no_sync=True)
    with pytest.raises(InputError, match=r"has no column 'RA', 'Dec'\. Did you mean ra, dec\?"):
        project_hats(_source(wide_hats), tmp_path / "narrow", ["id", "RA", "Dec"], no_sync=True)


def test_project_hats_rejects_output_overlap(wide_hats: Path) -> None:
    with pytest.raises(CrossMatchError, match="must not overlap"):
        project_hats(_source(wide_hats), wide_hats, ["id", "ra", "dec"], no_sync=True)


def test_project_hats_reads_https_tree_without_full_mirror(wide_hats: Path, tmp_path: Path) -> None:
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(wide_hats))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        remote = CatalogueSource(
            name="remote",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{server.server_port}",
            ra_column="ra",
            dec_column="dec",
            id_column="id",
        )
        out = tmp_path / "remote_narrow"
        stats = project_hats(remote, out, ["id", "ra", "dec"], rate_limit_rps=0.0)
        assert stats["rows"] == 3
        result = pl.read_parquet(next((out / "dataset").glob("Norder=*/*/*.parquet")))
        assert result.columns == ["id", "ra", "dec"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _properties(out: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in (out / "hats.properties").read_text().splitlines()
        if "=" in line
    )


def test_project_hats_keeps_the_positions(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow"
    with pytest.raises(InputError, match=r"columns must include the positions \(ra, dec\)"):
        project_hats(_source(wide_hats), out, ["id", "ra", "mag"], no_sync=True)
    assert not out.exists() or not any(out.iterdir())


def test_project_hats_refuses_a_non_empty_output(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow"
    project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True)
    with pytest.raises(CrossMatchError, match="already exists and is not empty"):
        project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True)


def _multi_partition_tree(path: Path) -> Path:
    frame = pl.DataFrame(
        {
            "id": list(range(6)),
            "ra": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "dec": [0.0, 1.0, -1.0, 2.0, -2.0, 3.0],
            "mag": [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
        }
    )
    _write_hats_native(frame, path, ra_column="ra", dec_column="dec", threshold=1)
    return path


def test_project_hats_resume_reuses_finished_partitions(tmp_path: Path) -> None:
    tree = _multi_partition_tree(tmp_path / "wide")
    out = tmp_path / "narrow"
    columns = ["id", "ra", "dec"]
    project_hats(_source(tree), out, columns, no_sync=True)
    files = sorted((out / "dataset").glob("Norder=*/*/*.parquet"))
    assert len(files) > 1, "the fixture must produce more than one partition"
    before = {path: path.stat().st_mtime_ns for path in files}

    removed = files[0]
    removed.unlink()
    stats = project_hats(_source(tree), out, columns, no_sync=True, resume=True)

    after = {
        path: path.stat().st_mtime_ns
        for path in sorted((out / "dataset").glob("Norder=*/*/*.parquet"))
    }
    assert removed in after
    for path, stamp in before.items():
        if path != removed:
            assert after[path] == stamp, f"{path.name} was rewritten on resume"
    assert stats["rows"] == 6


def test_project_hats_resume_requires_the_same_projection(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow"
    project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True)
    with pytest.raises(CrossMatchError, match="does not match"):
        project_hats(_source(wide_hats), out, ["id", "ra", "dec", "mag"], no_sync=True, resume=True)


def test_project_hats_resume_rejects_changed_input_partition(
    wide_hats: Path, tmp_path: Path
) -> None:
    out = tmp_path / "narrow"
    columns = ["id", "ra", "dec", "mag"]
    project_hats(_source(wide_hats), out, columns, no_sync=True)
    leaf = next((wide_hats / "dataset").glob("Norder=*/*/*.parquet"))
    pl.read_parquet(leaf).with_columns(pl.col("mag") + 0.5).write_parquet(leaf)

    with pytest.raises(CrossMatchError, match="does not match"):
        project_hats(_source(wide_hats), out, columns, no_sync=True, resume=True)


def test_project_hats_resume_without_state_is_an_error(tmp_path: Path) -> None:
    out = tmp_path / "occupied"
    out.mkdir()
    (out / "stray.txt").write_text("not a projection")
    tree = _multi_partition_tree(tmp_path / "wide")
    with pytest.raises(CrossMatchError, match="no resume state"):
        project_hats(_source(tree), out, ["id", "ra", "dec"], no_sync=True, resume=True)


def test_project_hats_resume_skips_completed_partitions(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow"
    first = project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True, resume=True)
    parts = sorted((out / "dataset").glob("Norder=*/*/*.parquet"))
    assert parts
    parts[0].unlink()
    resumed = project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True, resume=True)
    assert resumed["rows"] == first["rows"]
    assert (out / "project.state").is_file()
    with pytest.raises(CrossMatchError, match="resume state"):
        project_hats(_source(wide_hats), out, ["id", "ra", "dec", "mag"], no_sync=True, resume=True)


def test_project_hats_no_sync_names_the_missing_mirror(tmp_path: Path) -> None:
    remote = CatalogueSource(
        name="remote",
        is_local=False,
        access_method="hats",
        access_identifier="https://example.invalid/hats/survey",
        ra_column="ra",
        dec_column="dec",
        id_column="id",
    )
    with pytest.raises(CrossMatchError, match="not mirrored yet"):
        project_hats(
            remote, tmp_path / "out", ["id"], no_sync=True, cache_root=str(tmp_path / "cache")
        )


def test_project_hats_local_and_https_trees_agree(wide_hats: Path, tmp_path: Path) -> None:
    columns = ["id", "ra", "dec", "mag"]
    local_out = tmp_path / "local"
    local_stats = project_hats(_source(wide_hats), local_out, columns, no_sync=True)

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(wide_hats))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        remote = CatalogueSource(
            name="wide",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{server.server_port}",
            ra_column="ra",
            dec_column="dec",
            id_column="id",
        )
        remote_out = tmp_path / "remote"
        remote_stats = project_hats(remote, remote_out, columns, rate_limit_rps=0.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert local_stats == remote_stats
    local_files = sorted((local_out / "dataset").glob("Norder=*/*/*.parquet"))
    remote_files = sorted((remote_out / "dataset").glob("Norder=*/*/*.parquet"))
    assert [p.relative_to(local_out) for p in local_files] == [
        p.relative_to(remote_out) for p in remote_files
    ]
    for local_file, remote_file in zip(local_files, remote_files, strict=True):
        assert_frame_equal(pl.read_parquet(local_file), pl.read_parquet(remote_file))
    assert _properties(local_out) == _properties(remote_out)
    assert_frame_equal(
        pl.read_csv(local_out / "partition_info.csv"),
        pl.read_csv(remote_out / "partition_info.csv"),
    )


def test_project_hats_uses_the_remote_column_projection(tmp_path: Path) -> None:
    """CDS serves ``?columns=``; a server that honours it must still match local.

    The reader batches at most eight columns per request, so a 20-column
    selection exercises the multi-request hstack path as well as the
    server-ignores-columns fallback covered by the other HTTP test.
    """
    import io
    import urllib.parse

    frame = pl.DataFrame(
        {f"c{i}": list(range(4)) for i in range(20)}
        | {"ra": [10.0, 20.0, 30.0, 40.0], "dec": [0.0] * 4}
    )
    tree = tmp_path / "wide"
    _write_hats_native(frame, tree, ra_column="ra", dec_column="dec")

    class ColumnHandler(SimpleHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.endswith(".parquet") and parsed.query.startswith("columns="):
                wanted = [
                    urllib.parse.unquote(part)
                    for part in parsed.query.removeprefix("columns=").split(",")
                ]
                selected = pl.read_parquet(
                    Path(self.directory) / parsed.path.lstrip("/"), columns=wanted
                )
                buffer = io.BytesIO()
                selected.write_parquet(buffer)
                body = buffer.getvalue()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

    handler = functools.partial(ColumnHandler, directory=str(tree))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        remote = CatalogueSource(
            name="wide",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{server.server_port}",
            ra_column="ra",
            dec_column="dec",
        )
        columns = [*[f"c{i}" for i in range(12)], "ra", "dec"]
        out = tmp_path / "remote"
        stats = project_hats(remote, out, columns, rate_limit_rps=0.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert stats["rows"] == 4
    result = pl.read_parquet(next((out / "dataset").glob("Norder=*/*/*.parquet")))
    assert result.columns == columns
    assert result["c11"].to_list() == [0, 1, 2, 3]


def test_project_hats_keeps_zero_row_partitions(wide_hats: Path, tmp_path: Path) -> None:
    # A source tree can carry an advertised pixel with no rows; dropping it
    # would silently change the partition layout project-hats promises to keep.
    source_schema = pl.read_parquet(
        next((wide_hats / "dataset").glob("Norder=*/*/*.parquet"))
    ).schema
    empty_rel = "Norder=1/Dir=0/Npix=1.parquet"
    empty_path = wide_hats / "dataset" / empty_rel
    empty_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(schema=source_schema).write_parquet(empty_path)

    out = tmp_path / "narrow"
    project_hats(_source(wide_hats), out, ["id", "ra", "dec"], no_sync=True)
    projected = out / "dataset" / empty_rel
    assert projected.is_file()
    info = pl.read_csv(out / "partition_info.csv")
    assert info.filter(pl.col("file_loc") == "Norder=1/Dir=0/Npix=1")["count"].to_list() == [0]


# --------------------------------------------------------------------------- #
# Audit 2026-12-21 C11: validate before the resume state; check resumed schemas
# --------------------------------------------------------------------------- #
class _Served:
    """Serve a local tree over HTTP for the duration of a ``with`` block."""

    def __init__(self, root: Path) -> None:
        handler = functools.partial(SimpleHTTPRequestHandler, directory=str(root))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> CatalogueSource:
        self.thread.start()
        return CatalogueSource(
            name="remote",
            is_local=False,
            access_method="hats",
            access_identifier=f"http://127.0.0.1:{self.server.server_port}/",
            ra_column="ra",
            dec_column="dec",
            id_column="id",
        )

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def test_https_projection_writes_no_state_for_a_missing_column(
    wide_hats: Path, tmp_path: Path
) -> None:
    out = tmp_path / "remote_narrow"
    with (
        _Served(wide_hats) as remote,
        pytest.raises(CrossMatchError, match="has no column"),
    ):
        project_hats(remote, out, ["id", "nope"], rate_limit_rps=0.0)
    assert not (out / "project.state").exists()


def test_https_resume_state_names_the_validated_columns(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "remote_narrow"
    with _Served(wide_hats) as remote:
        project_hats(remote, out, ["id", "ra", "dec", "id"], rate_limit_rps=0.0)
        # The same projection asked without the repeated column resumes.
        stats = project_hats(remote, out, ["id", "ra", "dec"], rate_limit_rps=0.0, resume=True)
    assert stats["columns"] == ["id", "ra", "dec"]
    state = json.loads((out / "project.state").read_text())
    assert state["input_files"] and all(rel.endswith(".parquet") for rel, _ in state["input_files"])


def test_https_resume_refuses_a_remote_tree_that_changed(wide_hats: Path, tmp_path: Path) -> None:
    """The resume state names the remote partition files and sizes.

    Without them a new release served at the same URL would be resumed into
    a mix of old and new partitions.
    """
    out = tmp_path / "remote_narrow"
    columns = ["id", "ra", "dec", "mag"]
    with _Served(wide_hats) as remote:
        project_hats(remote, out, columns, rate_limit_rps=0.0)
        # A new release at the same URL: one more row, so another partition size.
        release = pl.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "ra": [10.0, 20.0, 30.0, 11.0],
                "dec": [0.0, 1.0, -1.0, 0.5],
                "mag": [12.0, 13.0, 14.0, 15.0],
                "extra": ["a", "b", "c", "d"],
            }
        )
        _write_hats_native(release, wide_hats, ra_column="ra", dec_column="dec")
        with pytest.raises(CrossMatchError, match="does not match"):
            project_hats(remote, out, columns, rate_limit_rps=0.0, resume=True)


def test_https_projection_reads_the_properties_before_writing_state(
    wide_hats: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source whose properties cannot be read leaves no resume state behind."""
    import xmatcher.mirror as mirror

    real_request, real_listing = mirror._http_request, mirror._remote_hats_listing

    def request(url: str, *args: object, **kwargs: object) -> tuple[bytes | None, int | None]:
        if url.endswith("properties"):
            raise CrossMatchError("properties unreadable")
        return real_request(url, *args, **kwargs)  # type: ignore[arg-type]

    def listing(*args: object, **kwargs: object) -> list[dict[str, object]]:
        # The tree lists fine; reading its properties afterwards fails.
        files = real_listing(*args, **kwargs)  # type: ignore[arg-type]
        monkeypatch.setattr(mirror, "_http_request", request)
        return files

    monkeypatch.setattr(mirror, "_remote_hats_listing", listing)
    out = tmp_path / "remote_narrow"
    with _Served(wide_hats) as remote, pytest.raises(CrossMatchError, match="unreadable"):
        project_hats(remote, out, ["id", "ra", "dec"], rate_limit_rps=0.0)
    assert not (out / "project.state").exists()


@pytest.mark.parametrize("remote", [False, True])
def test_resume_refuses_a_partition_with_another_schema(
    wide_hats: Path, tmp_path: Path, remote: bool
) -> None:
    out = tmp_path / "narrow"
    columns = ["id", "ra", "dec"]

    def run(src: CatalogueSource, **kw: object) -> None:
        if remote:
            project_hats(src, out, columns, rate_limit_rps=0.0, **kw)  # type: ignore[arg-type]
        else:
            project_hats(src, out, columns, no_sync=True, **kw)  # type: ignore[arg-type]

    with _Served(wide_hats) as served:
        src = served if remote else _source(wide_hats)
        run(src)
        part = next((out / "dataset").glob("Norder=*/*/*.parquet"))
        # Same rows, another type: a row count check alone would accept it.
        pl.read_parquet(part).with_columns(pl.col("ra").cast(pl.Float32)).write_parquet(part)
        with pytest.raises(CrossMatchError, match="project-hats resume"):
            run(src, resume=True)


def test_column_names_with_spaces_are_projected(tmp_path: Path) -> None:
    frame = pl.DataFrame({"ra": [10.0], "dec": [0.0], "e_B V": [0.1], "x": [1]})
    _write_hats_native(frame, tmp_path / "wide", ra_column="ra", dec_column="dec")
    out = tmp_path / "narrow"
    project_hats(_source(tmp_path / "wide"), out, ["ra", "dec", "e_B V"], no_sync=True)
    assert pl.read_parquet(next(out.rglob("Npix=*.parquet"))).columns == ["ra", "dec", "e_B V"]
    # The list is separated by spaces; without it readers load every column.
    assert "hats_cols_default" not in _properties(out)


def test_https_projection_joins_directory_partitions(wide_hats: Path, tmp_path: Path) -> None:
    """Without the optional ``_common_metadata``, and with two files per pixel."""
    (wide_hats / "dataset" / "_common_metadata").unlink(missing_ok=True)
    files = sorted(wide_hats.rglob("Npix=*.parquet"))
    ids = pl.concat([pl.read_parquet(file) for file in files])["id"].sort()
    for file in files:
        rows = pl.read_parquet(file)
        file.unlink()
        file.with_suffix("").mkdir()
        rows.head(1).write_parquet(file.with_suffix("") / "part0.parquet")
        rows.tail(-1).write_parquet(file.with_suffix("") / "part1.parquet")
    with (wide_hats / "hats.properties").open("a") as handle:
        handle.write("hats_npix_suffix=/\n")
    with _Served(wide_hats) as remote:
        out = tmp_path / "narrow"
        project_hats(remote, out, ["id", "ra", "dec"], rate_limit_rps=0.0)
        written = pl.concat([pl.read_parquet(f) for f in out.rglob("Npix=*.parquet")])
        assert written["id"].sort().equals(ids)
        next(iter(sorted(wide_hats.rglob("part0.parquet")))).unlink()
        with pytest.raises(InputError, match="declares 3 rows but its partitions hold 2"):
            project_hats(remote, tmp_path / "short", ["id", "ra", "dec"], rate_limit_rps=0.0)


def test_overwrite_replaces_a_projection_and_nothing_else(wide_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow"
    project_hats(wide_hats, out, ["id", "ra", "dec"])
    with pytest.raises(CrossMatchError, match="has no column"):
        project_hats(wide_hats, out, ["ra", "dec", "nope"], overwrite=True)
    assert "id" in _columns(out)  # a refused projection leaves the old tree
    stats = project_hats(wide_hats, out, ["ra", "dec", "mag"], overwrite=True)
    assert stats["rows"] == 3
    assert _columns(out) == ["ra", "dec", "mag"]

    other = tmp_path / "notes"
    other.mkdir()
    (other / "todo.txt").write_text("keep me")
    with pytest.raises(InputError, match="not a HATS tree"):
        project_hats(wide_hats, other, ["ra", "dec"], overwrite=True)
    assert (other / "todo.txt").read_text() == "keep me"
    with pytest.raises(OptionError, match="resume .* overwrite"):
        project_hats(wide_hats, out, ["ra", "dec"], resume=True, overwrite=True)


def test_overwrite_replaces_a_link_and_keeps_the_tree_it_points_to(
    wide_hats: Path, tmp_path: Path
) -> None:
    release = tmp_path / "release"
    project_hats(wide_hats, release, ["id", "ra", "dec"])
    out = tmp_path / "current"
    out.symlink_to(release)
    project_hats(wide_hats, out, ["ra", "dec", "mag"], overwrite=True)
    assert not out.is_symlink() and _columns(out) == ["ra", "dec", "mag"]
    assert _columns(release) == ["id", "ra", "dec"]


def _columns(tree: Path) -> list[str]:
    return list(pl.read_parquet_schema(next(tree.glob("dataset/Norder=*/Dir=*/Npix=*.parquet"))))


def test_a_local_tree_is_projected_whatever_the_space_of_the_cache_disk(
    wide_hats: Path, tmp_path: Path, monkeypatch
) -> None:
    """Nothing is written to the cache, and the command has no option for its floor."""

    class Usage:
        free = 5 * 1024**3

    monkeypatch.delenv("XMATCHER_MIN_FREE_GIB", raising=False)
    monkeypatch.setattr("xmatcher.storage.shutil.disk_usage", lambda _path: Usage())
    assert project_hats(wide_hats, tmp_path / "narrow", ["id", "ra", "dec"])["rows"] == 3


def test_the_hidden_files_of_a_partition_directory_are_not_data(
    wide_hats: Path, tmp_path: Path
) -> None:
    for file in list((wide_hats / "dataset").glob("Norder=*/*/*.parquet")):
        content = file.read_bytes()
        file.unlink()
        folder = file.with_suffix("")
        folder.mkdir()
        (folder / "part0.parquet").write_bytes(content)
        (folder / "._part0.parquet").write_bytes(b"resource fork")
    out = project_hats(wide_hats, tmp_path / "narrow", ["id", "ra", "dec"])
    assert out["rows"] == 3
