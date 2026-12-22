"""Documentation drift guards.

These tests catch the copy-paste failures prose review misses: a documented
flag that no longer exists, a relative link that moved, or an anchor that no
longer matches its heading. Historical records and the dated audit are
excluded on purpose — they quote the old spelling as a finding.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import xmatcher.cli as cli
import xmatcher.cli.match as match_cli
from xmatcher import CatalogueResolver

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
