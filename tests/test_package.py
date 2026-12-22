"""The package as installed: every module imports, and the public names exist."""

import importlib
import pkgutil

import xmatcher


def test_every_module_imports():
    modules = [m.name for m in pkgutil.walk_packages(xmatcher.__path__, "xmatcher.")]
    assert len(modules) > 50
    for name in modules:
        if not name.endswith("__main__"):
            importlib.import_module(name)


def test_every_public_name_exists():
    for name in xmatcher.__all__:
        assert getattr(xmatcher, name) is not None, name
