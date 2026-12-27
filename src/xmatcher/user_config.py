"""The configuration files: their settings, the merge of the overlays, and ``adopt``."""

from __future__ import annotations

import copy
import difflib
import math
import os
import re
import tempfile
import textwrap
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigError
from .options import SIDE_SOURCE_OPTIONS

_YAML_STYLE: dict[str, Any] = {
    "default_flow_style": False,
    "sort_keys": False,
    "allow_unicode": True,
}

# What a setting holds, in the words of an error, and the check of a value.
_Kind = tuple[str, Callable[[Any], bool]]


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _is_number_as_text(value: Any) -> bool:
    try:
        return isinstance(value, str) and math.isfinite(float(value))
    except ValueError:
        return False


def _is_list_of(check: Callable[[Any], bool]) -> Callable[[Any], bool]:
    return lambda value: isinstance(value, list) and all(map(check, value))


_TEXT: _Kind = ("text", _is_text)
_LABEL: _Kind = ("text", lambda value: not isinstance(value, dict | list))
_NUMBER: _Kind = ("a number", _is_number)
_NOT_NEGATIVE: _Kind = ("a number, 0 or more", lambda value: _is_number(value) and value >= 0)
_COUNT: _Kind = ("a whole number", lambda value: _NOT_NEGATIVE[1](value) and value == int(value))
_NAMES: _Kind = ("a list of names", _is_list_of(_is_text))
_ONE_OR_MORE: _Kind = (
    "a name or path, or a list of them",
    lambda value: _is_text(value) or _NAMES[1](value),
)
_MAPPING: _Kind = ("a mapping", lambda value: isinstance(value, dict))
_MAPPINGS: _Kind = ("a list of mappings", _is_list_of(_MAPPING[1]))

# The settings of each block, described in docs/configuration.md (a test keeps
# the two in step). Archives are not checked beyond being mappings: ``adopt``
# copies whole ones into the user's file, former settings included.
TOP_LEVEL_SETTINGS: dict[str, _Kind] = dict.fromkeys(
    ("archives", "catalogues", "catalogue_aliases", "cache", "stilts_config"), _MAPPING
)
CATALOGUE_SETTINGS: dict[str, _Kind] = {
    **{
        name: {str: _TEXT, float: _NUMBER, None: _MAPPING}[caster]
        for name, caster in SIDE_SOURCE_OPTIONS.items()
    },
    "default_pos_error_arcsec": _NOT_NEGATIVE,
    "archive": _TEXT,
    "service_id": _TEXT,
    "access_identifier": _TEXT,
    "table_name": _TEXT,
    "default_columns": _NAMES,
    "also_at": _NAMES,
    "fallback": _ONE_OR_MORE,
    "local_paths": _ONE_OR_MORE,
    "hats_nrows": _COUNT,
    "obs_collection": _TEXT,
    "sync": _MAPPING,
    "description": _LABEL,
    "release": _LABEL,
    "estimated_size": _LABEL,
    "release_namespace": _TEXT,
    "release_metadata": _MAPPING,
    "photometry": _MAPPINGS,
    "property_evidence": _MAPPINGS,
}
SYNC_SETTINGS: dict[str, _Kind] = {"rate_limit_rps": _NOT_NEGATIVE}
CACHE_SETTINGS: dict[str, _Kind] = {
    "root": _TEXT,
    "replica_roots": _ONE_OR_MORE,
    "community_roots": _ONE_OR_MORE,
    "rate_limit_rps": _NOT_NEGATIVE,
    "min_free_gib": _NOT_NEGATIVE,
}
STILTS_SETTINGS: dict[str, _Kind] = dict.fromkeys(("stilts_cmd_base", "java_opts", "tmpdir"), _TEXT)


def _value_problem(value: Any, kind: _Kind, what: str) -> list[str]:
    """The complaint about ``value``, if any; ``null`` leaves a setting unset."""
    if value is None or kind[1](value):
        return []
    problem = f"{what} must be {kind[0]}, not {value!r}"
    if kind in (_NUMBER, _NOT_NEGATIVE) and _is_number_as_text(value):
        # YAML takes 1e-3 for text, without a word.
        problem += " (text to YAML; write a number without quotes, like 0.001 or 1.0e-3)"
    return [problem]


def _problems(settings: Mapping[Any, Any], known: Mapping[str, _Kind], where: str) -> list[str]:
    """Unknown settings, which would be ignored without a word, and unusable values."""
    problems = []
    for key, value in settings.items():
        if key in known:
            problems += _value_problem(value, known[key], f"'{key}' {where}")
            continue
        close = difflib.get_close_matches(str(key), known, n=2)
        hint = f"did you mean {' or '.join(close)}?" if close else f"known: {', '.join(known)}"
        problems.append(f"unknown setting '{key}' {where} ({hint})")
    return problems


def _config_problems(config: dict[Any, Any]) -> list[str]:
    """What is wrong with one configuration file, whatever it is merged with."""
    problems = _problems(config, TOP_LEVEL_SETTINGS, "at the top level")
    blocks = {key: value for key, value in config.items() if isinstance(value, dict)}
    for name, known in (("cache", CACHE_SETTINGS), ("stilts_config", STILTS_SETTINGS)):
        problems += _problems(blocks.get(name, {}), known, f"in '{name}'")
    for block, kind, what in (
        ("archives", _MAPPING, "archive"),
        ("catalogues", _MAPPING, "catalogue"),
        ("catalogue_aliases", _TEXT, "the catalogue of alias"),
    ):
        for name, value in blocks.get(block, {}).items():
            if value is None:
                problems.append(f"{what} '{name}' is empty")
            problems += _value_problem(value, kind, f"{what} '{name}'")
    for name, entry in blocks.get("catalogues", {}).items():
        if isinstance(entry, dict):
            where = f"in catalogue '{name}'"
            problems += _problems(entry, CATALOGUE_SETTINGS, where)
            if isinstance(entry.get("sync"), dict):
                problems += _problems(entry["sync"], SYNC_SETTINGS, f"under 'sync' {where}")
    return problems


def bundled_config_path() -> Path:
    """Return the package-shipped ``xmatcher.yaml`` path."""
    try:
        from importlib.resources import files

        return Path(str(files("xmatcher") / "xmatcher.yaml"))
    except Exception:
        return Path(__file__).parent / "xmatcher.yaml"


def user_config_path() -> Path:
    """Canonical user overlay path (``~/.config/xmatcher/xmatcher.yaml``)."""
    return Path.home() / ".config" / "xmatcher" / "xmatcher.yaml"


def find_user_config_path() -> Path | None:
    """Return the user overlay path if it exists, else ``None``."""
    path = user_config_path()
    return path if path.is_file() else None


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *overlay* onto a shallow copy of *base*.

    Mapping values are merged; other values replace. Lists replace entirely.
    """
    out: dict[str, Any] = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config_file(path: Path) -> dict[str, Any]:
    """One configuration file, checked by itself so that an error can name it.

    A block with nothing in it is left out, as if the file did not mention it.
    """
    try:
        with open(path) as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Error parsing {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file is not a YAML mapping: {path}")
    if problems := _config_problems(data):
        raise ConfigError(f"{path}: {'; '.join(problems)}.")
    return {block: value for block, value in data.items() if value is not None}


def _without_nulls(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` without the settings that a ``null`` leaves unset."""

    def drop(settings: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in settings.items() if value is not None}

    out = dict(config)
    for block in {"cache", "stilts_config"} & set(out):
        out[block] = drop(out[block])
    if "catalogues" in out:
        out["catalogues"] = {name: drop(entry) for name, entry in out["catalogues"].items()}
    return out


def load_merged_config(
    *,
    config_file: Path | None = None,
    include_user_overlay: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Load config: explicit file alone, else bundled ∪ user ∪ cwd overlays.

    Returns ``(config_dict, primary_path)`` where *primary_path* is the
    explicit file, the last overlay applied, or the bundled path.
    """
    if config_file is not None:
        path = Path(config_file)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        return _without_nulls(load_config_file(path)), path

    bundled = bundled_config_path()
    if not bundled.is_file():
        raise ConfigError("No bundled xmatcher.yaml found; pass config_file explicitly.")
    config = load_config_file(bundled)
    primary = bundled
    if include_user_overlay:
        for overlay in overlay_paths():
            config = deep_merge(config, load_config_file(overlay))
            primary = overlay
    return _without_nulls(config), primary


def overlay_paths() -> list[Path]:
    """The overlays merged over the bundled config, in merge order.

    The user overlay (``~/.config/xmatcher/xmatcher.yaml``), then a
    project-local ``./xmatcher.yaml``; each only when it exists and is not
    the bundled file or the user overlay itself.
    """
    paths: list[Path] = []
    seen = {bundled_config_path().resolve()}
    user = find_user_config_path()
    if user is not None:
        paths.append(user)
        seen.add(user.resolve())
    cwd_cfg = Path.cwd() / "xmatcher.yaml"
    if cwd_cfg.is_file() and cwd_cfg.resolve() not in seen:
        paths.append(cwd_cfg)
    return paths


def format_catalogue_yaml(name: str, entry: dict[str, Any], *, indent: int = 2) -> str:
    """Serialize one catalogue entry as an indented YAML block under ``catalogues:``."""
    pad = " " * indent
    # Dump just the entry mapping, then prefix each line.
    body = yaml.safe_dump(
        {name: entry},
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    ).rstrip()
    lines = body.splitlines()
    # safe_dump already emits `name:` at column 0; re-indent under catalogues.
    return "\n".join(pad + line if line else line for line in lines) + "\n"


def _check_new_names(name: str, alias: str | None, config: dict[str, Any]) -> None:
    """Refuse a new catalogue ``name`` or ``alias`` that ``config`` already uses.

    Names and aliases are looked up in any case, so one name for two things
    makes every command refuse the configuration, and an alias pointed
    elsewhere changes what existing scripts match.
    """
    used = {str(key).casefold(): f"a catalogue ('{key}')" for key in config.get("catalogues") or {}}
    for key, target in (config.get("catalogue_aliases") or {}).items():
        used.setdefault(str(key).casefold(), f"an alias of '{target}'")
    for new, option in ((name, "--name"), (alias, "--alias")):
        if new is None:
            continue
        if taken := used.get(new.casefold()):
            raise ConfigError(f"'{new}' is already {taken}; choose another {option}.")
        used[new.casefold()] = "the name of the new catalogue"


def _with_added(text: str, before: Mapping[str, Any], after: dict[str, Any]) -> str:
    """The configuration ``text``, which holds ``before``, with what ``after`` adds to its blocks.

    The rest of the text is kept, comments included. Only a file that the
    added lines do not fit (blocks in braces) is written anew.
    """
    for block, settings in after.items():
        had = before.get(block, {})
        added = {name: value for name, value in settings.items() if name not in had}
        if not added:
            continue
        lines = text.splitlines()
        head = re.compile(rf"{block}:\s*(\{{\s*\}}|null|~)?\s*(?P<comment>#.*)?$")
        found = next(((i, m) for i, line in enumerate(lines) if (m := head.match(line))), None)
        if found is None:
            lines += yaml.safe_dump({block: added}, **_YAML_STYLE).splitlines()
        else:
            start, match = found
            lines[start] = f"{block}:  {match['comment'] or ''}".rstrip()
            body = (line for line in lines[start + 1 :] if line.split("#")[0].strip())
            first = next(body, "")
            indent = first[: len(first) - len(first.lstrip())] or "  "
            entries = textwrap.indent(yaml.safe_dump(added, **_YAML_STYLE), indent)
            lines[start + 1 : start + 1] = entries.splitlines()
        text = "\n".join(lines) + "\n"
    try:
        kept = {k: v for k, v in yaml.safe_load(text).items() if v is not None}
    except (yaml.YAMLError, AttributeError):
        kept = {}
    return text if kept == after else yaml.safe_dump(after, **_YAML_STYLE)


def append_catalogue_to_user_config(
    name: str,
    entry: dict[str, Any],
    *,
    path: Path | None = None,
    alias: str | None = None,
    archives: dict[str, Any] | None = None,
) -> Path:
    """Create or update the user YAML with one catalogue (and optional alias).

    Ensures ``archives`` exist (copied from *archives* or the bundled file)
    so validation succeeds when the user file is loaded alone or as overlay.
    A name or alias that a catalogue or alias already has, in any case, is a
    :class:`~xmatcher.exceptions.ConfigError` and nothing is written. The
    rest of the file is kept as it is, and a link to a file stays one.
    """
    dest = path or user_config_path()
    dest.parent.mkdir(parents=True, exist_ok=True)

    data = load_config_file(dest) if dest.is_file() else {}
    before = copy.deepcopy(data)

    # Always merge needed archives so a second adopt from another endpoint
    # (e.g. cds then noao_datalab) does not leave a dangling archive ref.
    existing_archives = data.setdefault("archives", {})
    if not isinstance(existing_archives, dict):
        raise ConfigError(f"'archives' in {dest} must be a mapping.")
    if archives:
        for archive_name, archive_body in archives.items():
            if archive_name not in existing_archives:
                existing_archives[archive_name] = archive_body
    elif not existing_archives:
        bundled = load_config_file(bundled_config_path())
        data["archives"] = bundled.get("archives", {})

    cats = data.setdefault("catalogues", {})
    if not isinstance(cats, dict):
        raise ConfigError(f"'catalogues' in {dest} must be a mapping.")
    _check_new_names(name, alias, deep_merge(load_config_file(bundled_config_path()), data))
    cats[name] = entry

    needed_archive = entry.get("archive")
    if needed_archive and needed_archive not in data.get("archives", {}):
        if archives and needed_archive in archives:
            data.setdefault("archives", {})[needed_archive] = archives[needed_archive]
        else:
            bundled = load_config_file(bundled_config_path())
            bundled_archives = bundled.get("archives", {})
            if needed_archive in bundled_archives:
                data.setdefault("archives", {})[needed_archive] = bundled_archives[needed_archive]
            else:
                raise ConfigError(f"Cannot adopt '{name}': archive '{needed_archive}' is unknown.")

    if alias:
        aliases = data.setdefault("catalogue_aliases", {})
        if not isinstance(aliases, dict):
            raise ConfigError(f"'catalogue_aliases' in {dest} must be a mapping.")
        aliases[alias.lower()] = name

    text = _with_added(dest.read_text(encoding="utf-8") if dest.is_file() else "", before, data)
    written = dest.resolve()
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=written.parent,
            prefix=f".{written.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            temporary = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, written)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return dest
