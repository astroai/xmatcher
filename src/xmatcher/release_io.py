"""Shared I/O for immutable, content-addressed release directories.

A release is published once: it is built in a private temporary sibling of
the target and renamed into place, never replaced.  An exclusive ``flock`` on
``.<name>.lock`` beside the target keeps two local writers from building the
same release; the kernel releases it if a writer dies, so a crashed writer's
lock file is not stale state, and its leftover temporary directory is removed
by the next writer.  Object stores need their own conditional-create primitive.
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
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def is_sha256_hex(text: object) -> bool:
    """True for exactly 64 lowercase hexadecimal digits."""
    return isinstance(text, str) and _SHA256_HEX.fullmatch(text) is not None


def canonical_json(data: Mapping[str, Any] | list[Any]) -> bytes:
    """Sorted-key, separator-free JSON; non-finite numbers are refused."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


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


def _fsync_directory(path: Path) -> None:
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
            raise FileExistsError(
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

    Raises :class:`FileExistsError` when ``target`` exists (before or after the
    build) or another local writer holds its lock.  On any exception the
    temporary directory is removed and nothing is published.
    """
    target = Path(target)

    def refuse_existing() -> None:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"{what} path already exists: {target}")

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
        temporary.mkdir(mode=0o700)
        try:
            yield temporary
            refuse_existing()
            _fsync_directory(temporary)
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        _fsync_directory(target.parent)
