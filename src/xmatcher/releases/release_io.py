"""Shared I/O for immutable, content-addressed release directories.

A release is published once: it is built in a private temporary sibling of
the target and renamed into place, never replaced.  An exclusive ``flock`` on
``.<name>.lock`` beside the target keeps two local writers from building the
same release; the kernel releases it if a writer dies, so a crashed writer's
lock file is not stale state, and its leftover temporary directory is removed
by the next writer.  Object stores need their own conditional-create primitive.

The column helpers compute content identities a batch at a time: JSON
spellings and payloads are assembled by Polars, so the only per-row Python
step is the SHA-256 call itself, and :class:`DistinctKeys` checks uniqueness
in bounded memory with hash-partitioned spill files.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
from collections.abc import Iterator, Mapping
from json.encoder import encode_basestring_ascii
from pathlib import Path
from typing import Any, Self

import polars as pl

from ..exceptions import InputError, OptionError

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# Non-empty printable ASCII without quotes, backslashes or surrounding spaces:
# its JSON spelling is the text in quotes, and it passes the identifier check.
_PLAIN_TEXT = (
    r"^[\x21\x23-\x5b\x5d-\x7e](?:[\x20\x21\x23-\x5b\x5d-\x7e]*[\x21\x23-\x5b\x5d-\x7e])?$"
)


class ReleaseError(InputError, ValueError):
    """Raised when a release, or a record or table for one, is not valid.

    Also a :class:`ValueError`, the conventional type for invalid data.
    """


class ReleaseExistsError(ReleaseError, FileExistsError):
    """Raised when a release path exists or another writer holds it.

    Also a :class:`FileExistsError`: a release is never replaced.
    """


def is_sha256_hex(text: object) -> bool:
    """True for exactly 64 lowercase hexadecimal digits."""
    return isinstance(text, str) and _SHA256_HEX.fullmatch(text) is not None


def sha256_hex(payloads: pl.Series) -> pl.Series:
    """Hex SHA-256 of each value's UTF-8 bytes (the one per-row Python step)."""
    sha256 = hashlib.sha256
    return pl.Series(
        payloads.name,
        [sha256(payload).hexdigest() for payload in payloads.cast(pl.Binary).to_list()],
        dtype=pl.String,
    )


def json_text(values: pl.Series, name: str) -> pl.Series:
    """``json.dumps`` spelling of each identifier, as ``ensure_ascii`` escapes it.

    Every value must be non-empty text without surrounding whitespace (by
    :meth:`str.strip`), or :class:`ReleaseError` names ``name``.  Plain printable
    ASCII, nearly every catalogue identifier, is quoted by Polars; only the
    rest are checked and escaped one by one.
    """
    message = f"{name} must be a non-empty string without surrounding whitespace"
    if values.null_count():
        raise ReleaseError(message)
    values = values.cast(pl.String)
    plain = values.str.contains(_PLAIN_TEXT)
    spelled = pl.select(pl.lit('"') + pl.lit(values) + pl.lit('"')).to_series()
    if plain.all():
        return spelled.rename(values.name)
    escaped = []
    for value in values.filter(~plain).to_list():
        if not value or value != value.strip():
            raise ReleaseError(message)
        escaped.append(encode_basestring_ascii(value))
    return spelled.scatter((~plain).arg_true(), escaped).rename(values.name)


class DistinctKeys:
    """Check in bounded memory that no key is added twice.

    Keys are the rows of Polars frames with one schema.  Up to
    ``bucket_rows`` of them are held and checked in memory.  Past that, every
    frame is hash-partitioned into ``fanout`` Arrow spill files in a private
    directory under ``parent`` and each file is checked on its own; a file
    still holding more than ``bucket_rows`` keys is partitioned again with
    another seed.  Equal keys always share a file, so memory stays near
    ``bucket_rows`` keys whatever the total.  Use it as a context manager:
    leaving removes the spill files.
    """

    _MAX_DEPTH = 4

    def __init__(self, parent: Path, *, bucket_rows: int = 1 << 21, fanout: int = 64) -> None:
        self._parent = Path(parent)
        self._bucket_rows = bucket_rows
        self._fanout = fanout
        self._held: list[pl.DataFrame] = []
        self._held_rows = 0
        self._spill: _Partitions | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._held = []
        if self._spill is not None:
            self._spill.close()
            shutil.rmtree(self._spill.directory, ignore_errors=True)
            self._spill = None

    def add(self, keys: pl.DataFrame) -> None:
        if self._spill is not None:
            self._spill.write(keys)
            return
        self._held.append(keys)
        self._held_rows += keys.height
        if self._held_rows > self._bucket_rows:
            directory = self._parent / f".distinct-{secrets.token_hex(8)}"
            self._spill = _Partitions(directory, self._fanout, seed=0)
            for frame in self._held:
                self._spill.write(frame)
            self._held, self._held_rows = [], 0

    def repeated(self) -> bool:
        """Whether any key was added more than once."""
        if self._spill is None:
            return bool(self._held) and bool(pl.concat(self._held).is_duplicated().any())
        return any(self._file_repeats(path, rows, depth=1) for path, rows in self._spill.close())

    def _file_repeats(self, path: Path, rows: int, *, depth: int) -> bool:
        if rows <= self._bucket_rows or depth >= self._MAX_DEPTH:
            return bool(pl.read_ipc_stream(path).is_duplicated().any())
        # Too many keys share this file: split it again with another seed.  A
        # batch repeating a key ends the check early, so a file of one key
        # repeated many times is not split forever.
        nested = _Partitions(path.with_suffix(".split"), self._fanout, seed=depth)
        try:
            for batch in _arrow_batches(path):
                frame = pl.DataFrame(pl.from_arrow(batch))
                if frame.is_duplicated().any():
                    return True
                nested.write(frame)
            return any(
                self._file_repeats(part, count, depth=depth + 1) for part, count in nested.close()
            )
        finally:
            nested.close()
            shutil.rmtree(nested.directory, ignore_errors=True)


def _arrow_batches(path: Path) -> Iterator[Any]:
    import pyarrow as pa

    with pa.ipc.open_stream(path) as reader:
        yield from reader


class _Partitions:
    """``fanout`` Arrow IPC stream files; a key's file is chosen by its row hash."""

    def __init__(self, directory: Path, fanout: int, *, seed: int) -> None:
        self.directory = directory
        directory.mkdir(mode=0o700)
        self._fanout = fanout
        self._seed = seed
        self._writers: dict[int, Any] = {}
        self._rows: dict[int, int] = {}

    def _path(self, index: int) -> Path:
        return self.directory / f"part-{index:03d}.arrows"

    def write(self, keys: pl.DataFrame) -> None:
        import pyarrow as pa

        if not keys.height:
            return
        bucket = (keys.hash_rows(seed=self._seed) % self._fanout).alias("\x00bucket")
        parts = keys.with_columns(bucket).partition_by(
            "\x00bucket", as_dict=True, include_key=False
        )
        for (index,), part in parts.items():
            table = part.to_arrow()
            if index not in self._writers:
                self._writers[index] = pa.ipc.new_stream(self._path(index), table.schema)
                self._rows[index] = 0
            self._writers[index].write_table(table)
            self._rows[index] += part.height

    def close(self) -> list[tuple[Path, int]]:
        """Close every file; return each non-empty file with its row count."""
        for writer in self._writers.values():
            writer.close()
        self._writers = {}
        return [(self._path(index), rows) for index, rows in sorted(self._rows.items())]


def canonical_json(data: Mapping[str, Any] | list[Any]) -> bytes:
    """Sorted-key, separator-free JSON; non-finite numbers are refused."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def json_object(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    """``value`` as JSON reads it back, or :class:`OptionError` naming ``name``."""
    if not isinstance(value, Mapping):
        raise OptionError(f"{name} must be a mapping; got {type(value).__name__}.")
    try:
        return json.loads(canonical_json(dict(value)))
    except (TypeError, ValueError) as exc:
        raise OptionError(f"{name} must hold only JSON values: {exc}.") from exc


def content_id(schema_version: str, identity: Mapping[str, Any]) -> str:
    """``<schema_version>:<sha256 of the canonical JSON of identity>``."""
    return f"{schema_version}:{hashlib.sha256(canonical_json(identity)).hexdigest()}"


def file_sha256(path: Path) -> str:
    """``sha256:<hex>`` of a file's bytes, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def write_durable(path: Path, data: bytes) -> None:
    """Create ``path`` (never overwrite) with ``data`` and fsync it."""
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync(path: Path) -> None:
    """Flush a file or directory to disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def _exclusive_lock(path: Path, target: Path, what: str) -> Iterator[None]:
    import fcntl  # noqa: PLC0415 - POSIX only, like the supported platforms

    while True:
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(descriptor)
            raise ReleaseExistsError(
                f"another writer is publishing the {what} at {target} (lock {path})"
            ) from None
        # The previous holder unlinks the file on success; a lock taken on an
        # unlinked inode would not exclude the next writer, so start over.
        try:
            current = os.stat(path).st_ino
        except FileNotFoundError:
            current = None
        if current == os.fstat(descriptor).st_ino:
            break
        os.close(descriptor)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        os.close(descriptor)


@contextlib.contextmanager
def publish_directory(target: str | os.PathLike[str], *, what: str) -> Iterator[Path]:
    """Yield an empty private directory that becomes ``target`` on success.

    Every file is flushed to disk before the rename, and ``target`` gets the
    permissions of any new directory there (the umask's).  Raises
    :class:`ReleaseExistsError` when ``target`` exists (before or after the
    build) or another local writer holds its lock.  On any exception the
    temporary directory is removed and nothing is published.
    """
    target = Path(target)

    def refuse_existing() -> None:
        if target.exists() or target.is_symlink():
            raise ReleaseExistsError(f"{what} path already exists: {target}")

    refuse_existing()
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{target.name}.tmp-"
    leftover = re.compile(re.escape(prefix) + r"[0-9a-f]{16}")
    with _exclusive_lock(target.parent / f".{target.name}.lock", target, what):
        refuse_existing()
        # Holding the lock, any temporary sibling is a crashed writer's.
        for path in target.parent.glob(f"{glob.escape(prefix)}*"):
            if leftover.fullmatch(path.name):
                shutil.rmtree(path, ignore_errors=True)
        temporary = target.parent / f"{prefix}{secrets.token_hex(8)}"
        temporary.mkdir()
        try:
            mode = stat.S_IMODE(temporary.stat().st_mode)
            temporary.chmod(0o700)
            yield temporary
            refuse_existing()
            for directory, _, names in os.walk(temporary):
                for name in names:
                    _fsync(Path(directory, name))
                _fsync(Path(directory))
            temporary.chmod(mode)
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        _fsync(target.parent)
