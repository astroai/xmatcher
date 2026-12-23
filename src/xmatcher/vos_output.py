"""A ``vos:`` output tree of a distributed match.

Ray workers write files, and VOSpace has none, so the tree is written to a local
directory and copied to VOSpace once it is complete. The local directory is
named after the output: a run that failed is continued by the next one.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path

from .exceptions import OptionError
from .mirror import _copy_tree_files, _walk_all_files
from .storage import LocalStorage, open_storage

logger = logging.getLogger(__name__)

#: Directory of the cache root that holds the local trees.
STAGING_DIR = ".vos-staging"


class StagedTree:
    """The local copy, at ``path``, of the output tree ``output`` (a ``vos:`` URI).

    It lies under ``cache_root``, which every worker reads its inputs from.
    """

    def __init__(self, output: str, cache_root: str | Path) -> None:
        container, _, self.name = output.rstrip("/").rpartition("/")
        if not container:
            raise OptionError(
                f"The output '{output}' names no tree in a VOSpace container, "
                "such as vos:me/results/master.hats."
            )
        self.output = f"{container}/{self.name}"
        self._remote = open_storage(container)
        digest = hashlib.sha256(self.output.encode()).hexdigest()[:16]
        self._root = Path(cache_root) / STAGING_DIR / digest
        self.path = self._root / self.name

    def fetch(self) -> None:
        """Copy the tree that stands at the output, for the run to continue or replace.

        What a failed run left here is newer, and is kept.
        """
        if self.path.exists():
            logger.info("continuing the output %s in %s", self.output, self.path)
        elif self._remote.list(self.name):
            partial = self._root / "partial"
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir(parents=True)
            self._remote.stage_in(self.name, partial / self.name)
            (partial / self.name).rename(self.path)
            logger.info("copied the existing output %s to %s", self.output, self.path)
        else:
            self.path.mkdir(parents=True)

    def upload(self) -> None:
        """Copy the finished tree to VOSpace, then delete the local one.

        Partitions of an earlier output that this one does not have are removed.
        """
        local = LocalStorage(self._root)
        _copy_tree_files(local, self._remote, self.name)
        old: list[str] = []
        _walk_all_files(self._remote, self.name, old)
        for rel in old:
            if rel.endswith(".parquet") and not local.exists(rel):
                self._remote.rm(rel)
        shutil.rmtree(self._root)
        logger.info("copied the output to %s", self.output)
