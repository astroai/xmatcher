"""``xmatcher doctor``: compare the active configuration with the bundled baseline."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from ..exceptions import ConfigError
from .common import (
    EXIT_USAGE,
    Console,
    add_global_options,
    make_console,
    new_parser,
    setup_logging,
)

EXAMPLES = """\
Examples:
  # Human-readable drift report against the bundled baseline
  xmatcher doctor

  # Machine-readable JSON for CI
  xmatcher doctor --json

  # Strict mode — exit 1 on any drift (including user-only or missing entries)
  xmatcher doctor --strict

  # Quiet — just emit a single summary line
  xmatcher doctor --quiet
"""

# Field classifications used by `_diff_configs` to bucket catalogue / archive
# differences.  A field listed in OUTDATED_FIELDS contributes to exit code 1
# (silent breakage risk on the user side).  Informational fields are still
# reported (so the user *sees* them) but do not flip the exit status by
# themselves.  Any field not in either set is treated as outdated — the
# surplus is then surfaced without ambiguity.
OUTDATED_CATALOGUE_FIELDS: frozenset[str] = frozenset(
    {
        "archive",
        "service_id",
        "access_identifier",
        "table_name",
        "release",
        "ra_column",
        "dec_column",
        "id_column",
        "ra_err_column",
        "dec_err_column",
        "pm_ra_column",
        "pm_dec_column",
        "parallax_column",
        "radial_velocity_column",
        "epoch_column",
        "epoch_unit",
        "observer",
        "pos_err_units",
        "default_pos_error_arcsec",
        "default_columns",
    }
)
INFORMATIONAL_CATALOGUE_FIELDS: frozenset[str] = frozenset(
    {"description", "estimated_size", "epoch"}
)


def build_parser():
    """Standalone parser for the ``doctor`` subcommand.

    The ``doctor`` subcommand compares the user's active ``xmatcher.yaml``
    against the bundled baseline and reports drift.  Output is human-readable
    by default; ``--json`` emits a structured report on ``stdout``;
    ``--strict`` elevates intentional-override drift (missing-in-user /
    user-only) to exit code 1, useful for CI templates that want to enforce
    an exact match to the baseline.
    """
    parser = new_parser(
        "xmatcher doctor",
        description=(
            "Validate the active configuration against the bundled baseline\n"
            "and report drift.\n\n"
            "Without --config, the active configuration is the baseline with\n"
            "your overlays (~/.config/xmatcher/xmatcher.yaml, then ./xmatcher.yaml)\n"
            "merged over it, as every command loads it; with no overlay there is\n"
            "no user config. With --config FILE, that file is compared alone.\n\n"
            "Three categories of drift are tracked:\n\n"
            "  - outdated fields    : a catalogue/alias exists in both\n"
            "                         configs but differs in a structural\n"
            "                         field (ra_column, default_columns, …).\n"
            "                         May indicate silent breakage.\n"
            "  - missing-in-user    : a bundled entry has been removed.\n"
            "                         Usually an intentional trim.\n"
            "  - user-only          : an entry is present in the user's\n"
            "                         config but not the baseline (an\n"
            "                         overlay addition, e.g. from `adopt`).\n"
            "                         Usually a deliberate local addition.\n\n"
            "Default exit code is 0 unless at least one outdated field is\n"
            "found, or ``--strict`` is set and the topology has drifted."
        ),
        epilog=EXAMPLES,
    )
    parser.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=False,
        help="Exit 1 on ANY drift (including missing-in-user / user-only).",
    )
    parser.add_argument(
        "--quiet",
        dest="quiet",
        action="store_true",
        default=False,
        help="Suppress the per-entry report; emit only a one-line summary.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="Emit the drift report as JSON on stdout (machine-readable).",
    )
    add_global_options(parser)
    return parser


def _load_bundled_config() -> tuple[Path, dict[str, Any]]:
    """Load the bundled ``xmatcher.yaml`` that ships with the package.

    This is the *baseline* used by :func:`run` to detect drift in the
    user's active config.  We resolve it via ``importlib.resources`` so the
    lookup works whether the package was installed (wheel / sdist / pixi
    env), is loaded straight from a checkout, or is symlinked into a venv.
    """
    from importlib.resources import files

    bundled_path = Path(str(files("xmatcher") / "xmatcher.yaml"))
    try:
        with open(bundled_path) as fh:
            data = yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not read bundled xmatcher.yaml: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("Bundled xmatcher.yaml is not a YAML mapping.")
    return bundled_path, data


def _normalise_for_compare(value: Any) -> Any:
    """Coerce YAML-loaded values into a canonical form for equality checks.

    Normalisations:

    * ``None`` and absent are both represented as ``None`` (the equality
      check in :func:`_compare_field` already handles this idempotently).
    * Lists are converted to frozensets of their element types so that
      ``default_columns: [ra, dec]`` and ``default_columns: [dec, ra]``
      compare equal (order is irrelevant for the engine).
    * Bare numeric scalars are coerced to ``float`` so ``epoch: 2016`` and
      ``epoch: 2016.0`` compare equal — YAML's int/float type leak is a
      common false-positive source.
    """
    if isinstance(value, list):
        # Tuples are not permitted in xmatcher.yaml so a list is unambiguous.
        return frozenset(_normalise_for_compare(v) for v in value)
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _compare_field(bundled_value: Any, user_value: Any) -> bool:
    """Return True iff the two values should be treated as equivalent."""
    b = _normalise_for_compare(bundled_value)
    u = _normalise_for_compare(user_value)
    if b is None and u is None:
        return True
    if b is None or u is None:
        # Treat null and absent as equal — YAML allows either spelling and
        # users shouldn't see drift between them.
        return b is u
    return b == u


def _diff_field_lists(bundled_val: Any, user_val: Any) -> tuple[list[Any], list[Any]]:
    """Return ``(bundled_added, user_extra)`` as ordered lists.

    Used for lists such as ``default_columns`` — we report symmetric diff
    rather than a binary equal/unequal verdict because users want to see
    which columns were renamed / added upstream.
    """
    b_set = set(_normalise_for_compare(v) for v in (bundled_val or []))
    u_set = set(_normalise_for_compare(v) for v in (user_val or []))
    bundled_added = [v for v in (bundled_val or []) if _normalise_for_compare(v) not in u_set]
    user_extra = [v for v in (user_val or []) if _normalise_for_compare(v) not in b_set]
    return bundled_added, user_extra


def _diff_configs(bundled: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    """Compare the bundled baseline against the user's active config.

    Returns a report dict with four top-level arrays:

    * ``outdated_fields`` — list of ``{section_type, name, field, …}``
      records where a field differs between baseline and user.  Bucketed
      into ``outdated`` (silent-breakage risk) and ``informational``
      (cosmetic change).
    * ``missing_in_user`` — baseline entries that the user has trimmed.
    * ``user_only`` — entries present in the user config but not the bundle.
    * ``alias_redirects`` — same as outdated_fields but flagged specially
      because they break positional-name resolution.

    The report is purely structural — no formatting or exit-code logic lives
    here so the same data can drive both human and ``--json`` output.
    """
    report: dict[str, Any] = {
        "outdated_fields": [],
        "informational_fields": [],
        "missing_in_user": [],
        "user_only": [],
        "alias_redirects": [],
    }

    # ---- catalogues ---------------------------------------------------
    bundled_cats = dict(bundled.get("catalogues") or {})
    user_cats = dict(user.get("catalogues") or {})
    for name in sorted(bundled_cats):
        if name not in user_cats:
            report["missing_in_user"].append({"section_type": "catalogue", "name": name})
            continue
        bundled_entry = bundled_cats[name] or {}
        usr = user_cats[name] or {}
        # Union of all fields appearing in either side, plus the known
        # structural / informational fields so we never silently skip
        # them on the other side.
        keys = (
            set(bundled_entry)
            | set(usr)
            | OUTDATED_CATALOGUE_FIELDS
            | INFORMATIONAL_CATALOGUE_FIELDS
        )
        for field in sorted(keys):
            in_bund = field in bundled_entry
            in_user = field in usr
            bund_v = bundled_entry.get(field)
            user_v = usr.get(field)
            if (
                (in_bund and not in_user)
                or (not in_bund and in_user)
                or not _compare_field(bund_v, user_v)
            ):
                bucket = "informational" if field in INFORMATIONAL_CATALOGUE_FIELDS else "outdated"
                entry = {
                    "section_type": "catalogue",
                    "name": name,
                    "field": field,
                    "_bucket": bucket,
                }
                if field == "default_columns":
                    bundled_added, user_extra = _diff_field_lists(bund_v, user_v)
                    entry["bundled_added"] = bundled_added
                    entry["user_extra"] = user_extra
                else:
                    entry["bundled_value"] = bund_v
                    entry["user_value"] = user_v
                if bucket == "outdated":
                    report["outdated_fields"].append(entry)
                else:
                    report["informational_fields"].append(entry)

    for name in sorted(user_cats):
        if name not in bundled_cats:
            report["user_only"].append({"section_type": "catalogue", "name": name})

    # ---- aliases ------------------------------------------------------
    bundled_aliases = dict(bundled.get("catalogue_aliases") or {})
    user_aliases = dict(user.get("catalogue_aliases") or {})
    for alias in sorted(bundled_aliases):
        bund_target = bundled_aliases[alias]
        if alias not in user_aliases:
            report["missing_in_user"].append({"section_type": "alias", "name": alias})
            continue
        if bund_target != user_aliases[alias]:
            report["alias_redirects"].append(
                {
                    "section_type": "alias",
                    "name": alias,
                    "field": "target",
                    "_bucket": "outdated",
                    "bundled_value": bund_target,
                    "user_value": user_aliases[alias],
                }
            )
            # Alias redirects are surfaced separately because they change
            # positional-name resolution, which is more visible to the user
            # than a single-column rename.  Still count them as outdated so
            # the exit-code policy is symmetric.
            report["outdated_fields"].append(
                {
                    "section_type": "alias",
                    "name": alias,
                    "field": "target",
                    "_bucket": "outdated",
                    "bundled_value": bund_target,
                    "user_value": user_aliases[alias],
                }
            )

    for alias in sorted(user_aliases):
        if alias not in bundled_aliases:
            report["user_only"].append({"section_type": "alias", "name": alias})

    # ---- archives -----------------------------------------------------
    bundled_archives = dict(bundled.get("archives") or {})
    user_archives = dict(user.get("archives") or {})
    for archive in sorted(bundled_archives):
        if archive not in user_archives:
            report["missing_in_user"].append({"section_type": "archive", "name": archive})
        # We don't deep-compare nested service dicts (TAP URLs change too
        # often per release to be useful as drift signals).  Topology and
        # archive keys are what matter here.
    for archive in sorted(user_archives):
        if archive not in bundled_archives:
            report["user_only"].append({"section_type": "archive", "name": archive})

    return report


def _doctor_exit_code(report: dict[str, Any], *, strict: bool = False) -> int:
    """Map a drift report to an exit code per the policy in the docstring."""
    if report["outdated_fields"]:
        return 1
    if strict and (report["missing_in_user"] or report["user_only"]):
        return 1
    return 0


def _doctor_summary(report: dict[str, Any], *, overlays: bool) -> str:
    added = "overlay addition(s)" if overlays else "user-only"
    return (
        f"{len(report['outdated_fields'])} outdated, "
        f"{len(report['alias_redirects'])} alias redirect(s), "
        f"{len(report['missing_in_user'])} missing, {len(report['user_only'])} {added}"
    )


def _emit_doctor_human(
    report: dict[str, Any],
    *,
    console: Console,
    active_path: Path | None,
    overlays: Sequence[Path],
    bundled_path: Path,
    strict: bool,
    quiet: bool,
) -> int:
    """Render the drift report to stdout, then return the chosen exit code.

    ``active_path`` is an explicit ``--config`` file (compared alone);
    ``overlays`` are the user/project overlays merged over the baseline.
    With neither there is no user config and nothing can drift.
    """
    rc = _doctor_exit_code(report, strict=strict)
    no_user_config = active_path is None and not overlays
    summary = _doctor_summary(report, overlays=bool(overlays))

    if quiet:
        if no_user_config:
            sys.stdout.write("xmatcher doctor: no user config — the bundled baseline is active.\n")
            return rc
        marker = "[strict] " if strict and rc == 0 else ""
        verb = "drift" if rc else "matches baseline"
        sys.stdout.write(f"xmatcher doctor: {summary} — {marker}{verb}.\n")
        return rc

    # ---- header ---------------------------------------------------
    console.header("xmatcher doctor — configuration drift report")
    if active_path is not None:
        console.info(f"  active config:    {console.cyan(str(active_path))} (compared alone)")
    elif overlays:
        console.info(
            f"  user overlays:    {console.cyan(', '.join(str(path) for path in overlays))} "
            "(merged over the baseline)"
        )
    else:
        console.info(f"  active config:    {console.cyan('bundled default (no user config)')}")
    console.info(f"  bundled baseline: {console.dim(str(bundled_path))}")
    sys.stdout.write("\n")
    if no_user_config:
        console.info("xmatcher doctor: no user config — the bundled baseline is active.")
        return rc

    # ---- outdated fields ------------------------------------------
    if report["outdated_fields"]:
        console.header(console.yellow("[ OUTDATED FIELDS ] — exit 1"))
        for entry in report["outdated_fields"]:
            name = entry["name"]
            field = entry["field"]
            label = f"  {name}.{field}"
            sys.stdout.write(console.bold(label) + "\n")
            if "bundled_added" in entry:
                added = entry["bundled_added"]
                extra = entry["user_extra"]
                if added:
                    sys.stdout.write(f"    + bundled added:   {console.green(repr(added))}\n")
                if extra:
                    sys.stdout.write(f"    - user has extra:  {console.yellow(repr(extra))}\n")
            else:
                sys.stdout.write(
                    f"    bundled: {console.dim(repr(entry['bundled_value']))}\n"
                    f"    user:    {console.cyan(repr(entry['user_value']))}\n"
                )
        sys.stdout.write("\n")
    else:
        console.dim_print("  [ OUTDATED FIELDS ] — none.\n")

    # ---- informational --------------------------------------------
    if report["informational_fields"]:
        console.header(console.dim("[ INFORMATIONAL ] — cosmetic only"))
        for entry in report["informational_fields"]:
            label = f"  {entry['name']}.{entry['field']}"
            sys.stdout.write(f"{console.dim(label)}\n")
            sys.stdout.write(
                f"    bundled: {console.dim(repr(entry['bundled_value']))}\n"
                f"    user:    {console.dim(repr(entry['user_value']))}\n"
            )
        sys.stdout.write("\n")
    else:
        console.dim_print("  [ INFORMATIONAL ] — none.\n")

    # ---- missing in user ------------------------------------------
    if report["missing_in_user"]:
        console.header(console.dim("[ MISSING IN USER ] — informational"))
        for entry in report["missing_in_user"]:
            kind = entry["section_type"]
            sys.stdout.write(f"  - {kind}: {console.dim(entry['name'])}\n")
        sys.stdout.write("\n")
    else:
        console.dim_print("  [ MISSING IN USER ] — none.\n")

    # ---- user-only / overlay additions ----------------------------
    added_label = "[ OVERLAY ADDITIONS ]" if overlays else "[ USER-ONLY ]"
    if report["user_only"]:
        console.header(console.cyan(f"{added_label} — local additions"))
        for entry in report["user_only"]:
            kind = entry["section_type"]
            sys.stdout.write(f"  + {kind}: {console.cyan(entry['name'])}\n")
        sys.stdout.write("\n")
    else:
        console.dim_print(f"  {added_label} — none.\n")

    # ---- verdict ---------------------------------------------------
    if rc == 0:
        console.info(f"xmatcher doctor: {summary} — matches baseline.")
    else:
        console.error(f"xmatcher doctor: {summary} — drift detected.")
    return rc


def _emit_doctor_json(
    report: dict[str, Any],
    *,
    active_path: Path | None,
    overlays: Sequence[Path],
    bundled_path: Path,
    strict: bool,
) -> int:
    """Render the drift report as JSON on stdout, then return the chosen exit code."""
    rc = _doctor_exit_code(report, strict=strict)
    payload = {
        "drift": rc != 0,
        "strict": strict,
        "user_config": active_path is not None or bool(overlays),
        "config_active": str(active_path) if active_path else None,
        "config_overlays": [str(path) for path in overlays],
        "config_bundled": str(bundled_path),
        "outdated_fields": [
            {k: v for k, v in e.items() if k != "_bucket"} for e in report["outdated_fields"]
        ],
        "informational_fields": [
            {k: v for k, v in e.items() if k != "_bucket"} for e in report["informational_fields"]
        ],
        "missing_in_user": report["missing_in_user"],
        "user_only": report["user_only"],
        "alias_redirects": report["alias_redirects"],
        "summary": {
            "n_outdated": len(report["outdated_fields"]),
            "n_informational": len(report["informational_fields"]),
            "n_missing": len(report["missing_in_user"]),
            "n_user_only": len(report["user_only"]),
            "n_alias_redirects": len(report["alias_redirects"]),
        },
    }
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, default=str))
    sys.stdout.write("\n")
    return rc


def run(argv: Sequence[str]) -> int:
    """Dispatch ``xmatcher doctor``: compare the active config to the bundled baseline.

    With ``--config FILE`` the file is the whole configuration and is compared
    alone.  Otherwise the active configuration is the bundled baseline with
    the user (``~/.config/xmatcher/xmatcher.yaml``) and project
    (``./xmatcher.yaml``) overlays merged over it, exactly as every command
    loads it; the merged view is compared, so entries an overlay does not
    mention are not "missing", and the entries it adds are reported as
    overlay additions.  Without an overlay there is no user config.

    Exit codes: 0 (matches baseline / informational only), 1 (drift detected),
    2 (cannot load / invalid).
    """
    from ..user_config import deep_merge, load_yaml_mapping, overlay_paths  # noqa: PLC0415

    parser = build_parser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))

    # Load bundled baseline first — if this fails we surface a hard error
    # (rc=2) because there is no baseline to compare against.
    try:
        bundled_path, bundled_cfg = _load_bundled_config()
    except ConfigError as exc:
        console.error(f"Error: {exc}")
        return EXIT_USAGE

    from ..resolver import CatalogueResolver  # noqa: PLC0415 - keeps --help light

    active_path: Path | None = None
    overlays: list[Path] = []
    try:
        # Validates the active configuration exactly as every command loads it.
        CatalogueResolver(args.config_file).close()
        if args.config_file:
            active_path = Path(args.config_file)
            active_cfg = load_yaml_mapping(active_path)
        else:
            overlays = overlay_paths()
            active_cfg = bundled_cfg
            for overlay in overlays:
                active_cfg = deep_merge(active_cfg, load_yaml_mapping(overlay))
    except (ConfigError, OSError, yaml.YAMLError) as exc:
        console.error(f"Error: could not load active config: {exc}")
        return EXIT_USAGE

    report = _diff_configs(bundled_cfg, active_cfg)
    strict = bool(args.strict)
    if args.as_json:
        return _emit_doctor_json(
            report,
            active_path=active_path,
            overlays=overlays,
            bundled_path=bundled_path,
            strict=strict,
        )
    return _emit_doctor_human(
        report,
        console=console,
        active_path=active_path,
        overlays=overlays,
        bundled_path=bundled_path,
        strict=strict,
        quiet=bool(args.quiet),
    )
