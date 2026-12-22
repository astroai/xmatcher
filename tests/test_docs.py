"""Documentation drift guards.

These tests catch the copy-paste failures prose review misses: a documented
flag that no longer exists, a relative link that moved, or an anchor that no
longer matches its heading. Historical records and the dated audit are
excluded on purpose — they quote the old spelling as a finding.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

import pytest

import xmatcher
import xmatcher.cli as cli
import xmatcher.cli.match as match_cli
from xmatcher import CatalogueResolver
from xmatcher.options import SIDE_SOURCE_OPTIONS

ROOT = Path(__file__).resolve().parents[1]
CURRENT_DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
REPOSITORY = "https://github.com/astroai/xmatcher/blob/main/"
HISTORICAL_GLOBS = ("release-*", "audit-*")


def _current_docs() -> list[Path]:
    return [
        path
        for path in CURRENT_DOCS
        if not any(path.name.startswith(prefix.rstrip("*")) for prefix in HISTORICAL_GLOBS)
    ]


def _cli_flags() -> set[str]:
    flags = {"--help", "-h", "--version", "-v"}
    parsers = [command.parser() for command in cli.COMMANDS.values()]
    for parser in [cli.build_top_parser(), *parsers]:
        for action in parser._actions:
            flags.update(action.option_strings)
    return flags


def _documented_flag_exists(flag: str, flags: set[str]) -> bool:
    """A parser flag, or a per-catalogue ``--KEY-N`` (``--KEY-N`` itself names the form)."""
    return flag in flags or match_cli.catalogue_option(flag.replace("-N", "-1")) is not None


def test_documented_flags_exist_in_the_cli():
    flags = _cli_flags()
    unknown: list[str] = []
    for path in _current_docs():
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if line.startswith(("pip ", "uv ")):
                continue  # another program's flags
            for match in re.finditer(r"(?<![\w-])--[a-z][a-z0-9-]*[a-z0-9](?:-N\b)?", line):
                if not _documented_flag_exists(match.group(0), flags):
                    unknown.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)}")
    assert not unknown, "documented but undefined CLI flags:\n  " + "\n  ".join(unknown)


def test_naming_migration_table_matches_the_registry():
    """The documented former→canonical table is the actual alias contract."""

    text = (ROOT / "docs" / "naming.md").read_text()
    section = text.split("## Migration (applied)", 1)[1].split("###", 1)[0]
    rows = re.findall(r"^\| `([a-z0-9_]+)` \| `([a-z0-9_]+)` \|", section, re.MULTILINE)
    assert rows, "naming.md migration table not found"

    resolver = CatalogueResolver()
    for former, canonical in rows:
        assert canonical in resolver.catalogues_config, f"{canonical} is not a catalogue key"
        assert resolver.resolve_name(former) == canonical, (
            f"{former} no longer resolves to {canonical}"
        )


def _slug(heading: str) -> str:
    # GitHub keeps one hyphen per space, so "A & B" becomes "a--b".
    slug = re.sub(r"[^\w\s-]", "", heading.strip().lower())
    return re.sub(r"\s", "-", slug)


def _anchors(path: Path) -> set[str]:
    anchors: set[str] = set()
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            anchors.add(_slug(line.lstrip("#").strip()))
    return anchors


@pytest.mark.parametrize("path", CURRENT_DOCS, ids=lambda p: p.name)
def test_relative_markdown_links_resolve(path: Path):
    text = path.read_text()
    broken: list[str] = []
    for match in re.finditer(r"\[[^\]]*\]\(([^)\s]+)\)", text):
        href = match.group(1)
        # An absolute link to the repository's main branch names a file here.
        here = href.startswith(REPOSITORY)
        if href.startswith(("http://", "https://", "mailto:")) and not here:
            continue
        target, _, anchor = href.removeprefix(REPOSITORY).partition("#")
        if target.startswith("docs/archive/") and not (ROOT / "docs/archive").is_dir():
            continue  # a source archive leaves the old release notes out
        base = ROOT if here else path.parent
        resolved = (base / target).resolve() if target else path
        if not resolved.exists():
            broken.append(href)
        elif anchor and resolved.suffix == ".md" and anchor not in _anchors(resolved):
            broken.append(f"{href} (missing anchor)")
    assert not broken, f"broken links in {path.relative_to(ROOT)}: {broken}"


def test_readme_links_are_absolute():
    """PyPI shows the README, where a relative link leads nowhere."""
    hrefs = re.findall(r"\]\(([^)\s]+)\)", (ROOT / "README.md").read_text())
    assert [href for href in hrefs if not href.startswith(("https://", "#"))] == []


def _python_blocks() -> list[tuple[str, str]]:
    """The Python examples of the README and the guides, with where they are."""
    blocks = []
    for path in (ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))):
        text = path.read_text()
        for found in re.finditer(r"^( *)```python\n(.*?)^\1```", text, re.S | re.M):
            line = text.count("\n", 0, found.start()) + 1
            blocks.append((f"{path.name}:{line}", textwrap.dedent(found[2])))
    return blocks


def _documented_object(name: str) -> object | None:
    """The public function, class or ``CrossMatch``/``CatalogueResolver`` method ``name``."""
    if name in xmatcher.__all__:  # an imported submodule is an attribute too
        return getattr(xmatcher, name)
    owners = (xmatcher.CrossMatch, xmatcher.CatalogueResolver)
    return next((getattr(owner, name) for owner in owners if hasattr(owner, name)), None)


def test_documented_calls_use_real_keywords():
    per_catalogue = {*SIDE_SOURCE_OPTIONS, "lr_magnitude_column", "columns"}
    checked, wrong = 0, []
    for where, code in _python_blocks():
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue  # a printed signature
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            name = (
                call.func.attr if isinstance(call.func, ast.Attribute) else ast.unparse(call.func)
            )
            target = None if name in ("join", "close") else _documented_object(name)
            if not callable(target) or not call.keywords:
                continue
            checked += 1
            known = inspect.signature(target).parameters
            for keyword in (word.arg for word in call.keywords if word.arg):
                option, _, number = keyword.rpartition("_")
                if keyword not in known and not (number.isdigit() and option in per_catalogue):
                    wrong.append(f"{where}: {name}({keyword}=)")
    assert checked > 40
    assert not wrong, wrong


def test_printed_signatures_are_the_real_ones():
    checked, wrong = 0, []
    for where, code in _python_blocks():
        for printed in re.finditer(r"^def (\w+)\((.*?)\n?\)(?: ->[^\n]*)?$", code, re.S | re.M):
            target = _documented_object(printed[1])
            if target is None:
                continue
            args = ast.parse(f"def f({printed[2]}\n): ...").body[0].args  # type: ignore[attr-defined]
            names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
            real = [
                name
                for name, parameter in inspect.signature(target).parameters.items()  # type: ignore[arg-type]
                if name != "self" and parameter.kind is not parameter.VAR_KEYWORD
            ]
            checked += 1
            names = [name for name in names if name != "self"]
            if (set(names) - set(real)) if args.kwarg else (names != real):
                wrong.append(f"{where}: {printed[1]} has {real}")
    assert checked > 3
    assert not wrong, wrong
