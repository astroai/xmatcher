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
import shlex
import textwrap
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import xmatcher
import xmatcher.cli as cli
import xmatcher.cli.match as match_cli
from xmatcher import CatalogueResolver, user_config
from xmatcher.io_utils import check_output, write_frame
from xmatcher.options import SIDE_SOURCE_OPTIONS
from xmatcher.request import MATCH_OPTIONS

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


@pytest.mark.parametrize(
    "path",
    [*CURRENT_DOCS, ROOT / "CONTRIBUTING.md", ROOT / "CHANGELOG.md"],
    ids=lambda p: p.name,
)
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


def _printed_signatures() -> list[tuple[str, str, str]]:
    """``(where, name, parameters)`` of the signatures in the Python blocks and api.md's tables."""
    found = [
        (where, printed[1], printed[2])
        for where, code in _python_blocks()
        for printed in re.finditer(r"^def (\w+)\((.*?)\n?\)(?: ->[^\n]*)?$", code, re.S | re.M)
    ]
    for line in (ROOT / "docs" / "api.md").read_text().splitlines():
        if row := re.match(r"\| `(\w+)` \| `\((.*?)\) -> [^`]*` \|", line):
            found.append(("api.md table", row[1], row[2].replace("\\|", "|")))
    return found


def test_printed_signatures_are_the_real_ones():
    checked, wrong = set(), []
    for where, name, text in _printed_signatures():
        target = check_output if name == "check_output" else _documented_object(name)
        if target is None:
            continue
        args = ast.parse(f"def f({text}\n): ...").body[0].args  # type: ignore[attr-defined]
        positional = [*args.posonlyargs, *args.args]
        defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
        printed = {
            arg.arg: inspect.Parameter.empty if default is None else ast.literal_eval(default)
            for arg, default in (
                *zip(positional, defaults, strict=True),
                *zip(args.kwonlyargs, args.kw_defaults, strict=True),
            )
            if arg.arg != "self"
        }
        real = {
            key: parameter.default
            for key, parameter in inspect.signature(target).parameters.items()  # type: ignore[arg-type]
            if key != "self" and parameter.kind is not parameter.VAR_KEYWORD
        }
        checked.add(name)
        if args.kwarg:  # the options shown are not all there are
            real = {key: real[key] for key in printed if key in real}
        if list(printed.items()) != list(real.items()):
            wrong.append(f"{where}: {name} has {real}")
    assert {"crossmatch", "fill_missing_motion", "write_frame", "check_output"} <= checked
    assert not wrong, wrong


def test_every_match_option_is_in_the_api_reference():
    text = (ROOT / "docs" / "api.md").read_text()
    assert [name for name in MATCH_OPTIONS if f"`{name}`" not in text] == []


def test_the_adopt_example_uses_a_free_name():
    """An entry named like a bundled catalogue or alias is refused, or stops every later command."""
    config = CatalogueResolver()
    names = [
        name
        for path in _current_docs()
        for name in re.findall(r"^xmatcher adopt .*--name ([a-z]\w*)", path.read_text(), re.M)
    ]
    assert names
    assert not {*config.catalogues_config, *config.aliases_config} & set(names)


def _write_moving_field(survey: Path, gaia: Path, epoch: float) -> None:
    """300 stars seen at ``epoch`` with 0.05" errors, and their Gaia rows (J2016.0)."""
    rng = np.random.default_rng(5)
    n = 300
    dec = rng.uniform(-1.0, 1.0, n)
    ra = 150.0 + rng.uniform(-1.0, 1.0, n)
    pmra, pmdec = rng.uniform(-400.0, 400.0, (2, n))
    years, error = epoch - 2016.0, 0.05
    ra_then = ra + (pmra * years / 1000 + rng.normal(0, error, n)) / 3600 / np.cos(np.radians(dec))
    dec_then = dec + (pmdec * years / 1000 + rng.normal(0, error, n)) / 3600
    errors = {"e_ra": np.full(n, error), "e_dec": np.full(n, error)}
    write_frame(
        pl.DataFrame(
            {"star": range(n), "ra": ra_then, "dec": dec_then, "pmra": pmra, "pmdec": pmdec}
            | errors
        ),
        survey,
    )
    mas = {"ra_error": np.full(n, 0.1), "dec_error": np.full(n, 0.1)}
    write_frame(
        pl.DataFrame(
            {"source_id": range(n), "ra": ra, "dec": dec, "pmra": pmra, "pmdec": pmdec} | mas
        ),
        gaia,
    )


@pytest.mark.parametrize(
    ("page", "survey", "epoch"),
    [("README.md", "survey.csv", 2000.0), ("docs/usage.md", "historical_survey_1995.csv", 1995.0)],
)
def test_the_proper_motion_command_finds_every_moving_star(
    page, survey, epoch, tmp_path, monkeypatch
):
    """The example for two files of one's own runs as written and gives the true pairs."""
    code = (ROOT / page).read_text().replace("\\\n", " ")
    (command,) = re.findall(rf"^xmatcher (match {re.escape(survey)} .*)$", code, re.M)
    _write_moving_field(tmp_path / survey, tmp_path / "gaia_dr3.parquet", epoch)
    monkeypatch.chdir(tmp_path)
    arguments = shlex.split(command)
    assert cli.main(arguments) == 0
    pairs = pl.read_parquet(arguments[arguments.index("-o") + 1])
    assert pairs["star"].to_list() == pairs["source_id"].to_list()
    # Both examples keep pairs within a few errors; chance leaves out 1 % of the true ones.
    assert pairs.height > 290
    assert pairs["sep_arcsec"].median() < 0.1


def _settings_tables(section: str) -> set[str]:
    """The settings in the first column of the tables of one configuration.md section."""
    text = (ROOT / "docs" / "configuration.md").read_text()
    body = re.split(r"^## ", text, flags=re.MULTILINE)
    (found,) = [part for part in body if part.startswith(section + "\n")]
    rows = [line for line in found.splitlines() if line.startswith("| `")]
    return {name for row in rows for name in re.findall(r"`([^`]+)`", row.split("|")[1])}


def test_the_configuration_reference_lists_every_setting():
    entry = _settings_tables("`catalogues`: where the data is")
    columns = _settings_tables("`catalogues`: what the columns are")
    assert not entry & columns
    assert entry | columns == set(user_config.CATALOGUE_SETTINGS)
    assert _settings_tables("Top-level blocks") == set(user_config.TOP_LEVEL_SETTINGS)
    assert _settings_tables("`cache`") == set(user_config.CACHE_SETTINGS)
    assert _settings_tables("`stilts_config`") == set(user_config.STILTS_SETTINGS)


def test_the_bundled_archives_have_only_documented_settings():
    documented = _settings_tables("`archives`")
    for archive in CatalogueResolver().archives_config.values():
        for name, value in archive.items():
            assert name == "description" or set(value) <= documented, name


def test_the_example_configuration_loads(tmp_path, monkeypatch):
    text = (ROOT / "docs" / "configuration.md").read_text()
    (example,) = re.findall(r"```yaml\n(.*?)```", text, flags=re.DOTALL)
    (tmp_path / "xmatcher.yaml").write_text(example)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    source = CatalogueResolver().resolve_source("mine")
    assert (source.name, source.epoch, source.pos_err_units) == ("my_survey", 2019.5, "mas")
