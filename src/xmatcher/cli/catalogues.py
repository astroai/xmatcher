"""Catalogue commands: ``list``, ``describe``, ``discover``, ``search``, ``adopt`` and ``sync``."""

from __future__ import annotations

import difflib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..discovery import (
    TapEndpoint,
    archive_name_for_url,
    catalogue_entry_from_schema,
    discover_tables,
    get_public_endpoints,
    get_table_schema,
    resolve_tap_endpoint,
    tap_endpoints,
)
from ..exceptions import ConfigError, CrossMatchError, InputError
from ..tap import deadline
from ..user_config import append_catalogue_to_user_config, format_catalogue_yaml, user_config_path
from .common import (
    EXIT_FAILURE,
    EXIT_USAGE,
    Console,
    Progress,
    add_global_options,
    bounded_float,
    guarded,
    load_catalogues,
    make_console,
    new_parser,
    non_negative_float,
    pad,
    positive_int,
    setup_logging,
    suggest,
    visible_len,
)

if TYPE_CHECKING:
    import polars as pl

    from ..resolver import CatalogueResolver
    from ..sources import CatalogueSource

_LIST_EXAMPLES = """\
Examples:
  xmatcher list
  xmatcher list --aliases     # also show alias -> catalogue mappings
  xmatcher list --no-color    # plain text, friendly to pipes
"""

_DESCRIBE_EXAMPLES = """\
Examples:
  xmatcher describe gaia
  xmatcher describe nsc_noao
  xmatcher describe vizier:II/349/ps1
  xmatcher describe tap:noirlab/nsc_dr2.object
"""

_DISCOVER_EXAMPLES = """\
Examples:
  xmatcher discover noirlab
  xmatcher discover noirlab --schema nsc_dr2.object
  xmatcher discover noao_datalab --schema nsc_dr2.object --json
  xmatcher discover https://gea.esac.esa.int/tap-server/tap
"""

_SEARCH_EXAMPLES = """\
Examples:
  xmatcher search           # all tables on every known endpoint
  xmatcher search gaia      # only tables whose name matches "gaia"
  xmatcher search gaia --json --timeout 10
"""

_ADOPT_EXAMPLES = """\
Examples:
  # Probe VizieR and append to ~/.config/xmatcher/xmatcher.yaml
  xmatcher adopt vizier II/349/ps1 --name ps1

  # Preview the YAML without writing
  xmatcher adopt noirlab catwise2020.main --name catwise --dry-run

  # Any TAP service: a configured archive name or a full URL
  xmatcher adopt https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/tap cfht.megapipe --dry-run

  # Draft an entry from a shared HATS catalogue
  xmatcher adopt hats /data/surveys/vhs/dr7 --name vhs_dr7 --dry-run

  # Match an ad-hoc table id without adopting (endpoint auto-guessed for VizieR)
  xmatcher match sources.csv II/349/ps1 --cone-ra-deg 150.1 --cone-dec-deg 2.18 --cone-radius-deg 0.05
"""


def _suggest_endpoint(
    name: str, resolver: CatalogueResolver, n: int = 3, cutoff: float = 0.4
) -> str:
    pool = [endpoint.name for endpoint in tap_endpoints(resolver.archives_config)]
    lower_to_orig = {cand.lower(): cand for cand in pool}
    matches = difflib.get_close_matches(
        name.lower(),
        list(lower_to_orig),
        n=n,
        cutoff=cutoff,
    )
    if matches:
        suggestions = [lower_to_orig[m] for m in matches]
        return f"Did you mean: {', '.join(suggestions)}?"
    return ""


def _archive_name(tap: TapEndpoint) -> str:
    """The archive serving ``tap``: the configured one, else the name ``adopt`` gives it."""
    if tap.archive is not None:
        return tap.archive
    return tap.name if tap.name in get_public_endpoints() else archive_name_for_url(tap.url)


def _session(resolver: CatalogueResolver, tap: TapEndpoint) -> Any:
    """The credentials of the archive serving ``tap`` (``None`` without any)."""
    return resolver.auth_config.get_auth_session(_archive_name(tap))


def _open_endpoint(
    resolver: CatalogueResolver, endpoint: str, console: Console
) -> tuple[TapEndpoint, Any] | None:
    """Resolve ``endpoint`` and the credentials to query it with, as discover and adopt do.

    ``endpoint`` is a public short name, a configured archive (or
    ``archive/service``) or a TAP URL.  An unknown endpoint is reported, with
    suggestions and the known endpoints, and gives ``None``.
    """
    try:
        tap = resolve_tap_endpoint(endpoint, resolver.archives_config)
    except InputError as exc:
        console.error(str(exc))
        suggestion = _suggest_endpoint(endpoint, resolver)
        if suggestion:
            console.hint(f"  {suggestion}")
        console.hint("Known endpoints (or pass a full TAP URL):")
        for known in tap_endpoints(resolver.archives_config):
            label = known.description or console.dim("(configured archive)")
            sys.stderr.write(f"  {pad(console.cyan(known.name), 14)}{label}\n")
        return None
    return tap, _session(resolver, tap)


def build_list_parser():
    parser = new_parser(
        "xmatcher list",
        description=(
            "List every catalogue defined in the active config.\n\n"
            "Names and aliases are matched case-insensitively by every command.\n"
            "Explicit identifiers (vizier:<id>, tap:<endpoint>/<table>, hats:<url>)\n"
            "can be used without adding an entry to xmatcher.yaml."
        ),
        epilog=_LIST_EXAMPLES,
    )
    parser.add_argument(
        "--aliases",
        dest="show_aliases",
        action="store_true",
        help="Also print alias -> catalogue mappings.",
    )
    parser.add_argument(
        "--hats",
        dest="show_hats",
        action="store_true",
        help="List the HATS catalogues registered in the IVOA registry. A snapshot is "
        "cached for 7 days and used when the registry cannot be reached.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="With --hats, query the registry now instead of using the cached snapshot.",
    )
    add_global_options(parser)
    return parser


def build_describe_parser():
    parser = new_parser(
        "xmatcher describe",
        description=(
            "Print what `xmatcher match` knows about a catalogue: the metadata of a configured\n"
            "name or explicit identifier, or the rows, columns and detected coordinates of a\n"
            "local file or HATS directory."
        ),
        epilog=_DESCRIBE_EXAMPLES,
    )
    parser.add_argument(
        "name",
        help="Catalogue name or alias (e.g. gaia, nsc_noao), a local file or HATS directory, "
        "or a vizier:<id>, tap:<endpoint>/<table> or hats:<url-or-name> identifier.",
    )
    add_global_options(parser)
    return parser


def build_discover_parser():
    parser = new_parser(
        "xmatcher discover",
        description="Browse tables on a remote TAP endpoint; with --schema, dump column metadata.",
        epilog=_DISCOVER_EXAMPLES,
    )
    parser.add_argument(
        "endpoint",
        help="Endpoint short-name (vizier, noirlab, gaia, cadc), configured archive "
        "name, or full TAP URL.",
    )
    parser.add_argument(
        "--schema",
        dest="schema_table",
        metavar="TABLE",
        help="Dump column schema for a single table and suggest a YAML snippet.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the tables (or, with --schema, the columns) as JSON on stdout.",
    )
    add_global_options(parser)
    return parser


def build_search_parser():
    parser = new_parser(
        "xmatcher search",
        description=(
            "Search every known TAP endpoint (public endpoints and configured archives,\n"
            "each URL once, concurrently) for tables whose name matches a substring.\n"
            "Endpoints that fail or time out are reported; the exit code is 1 when no\n"
            "table matched."
        ),
        epilog=_SEARCH_EXAMPLES,
    )
    parser.add_argument(
        "pattern",
        nargs="?",
        default="*",
        help="Substring to search for (default: '*' = all tables).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the matching tables and any failed endpoints as JSON on stdout.",
    )
    parser.add_argument(
        "--timeout",
        dest="timeout_s",
        metavar="SECONDS",
        type=bounded_float(0.0, 3600.0, low_open=True),
        default=30.0,
        help="Give up on an endpoint after this many seconds.",
    )
    add_global_options(parser)
    return parser


def build_adopt_parser():
    parser = new_parser(
        "xmatcher adopt",
        description=(
            "Probe a remote TAP table (or read a HATS tree's properties with "
            "endpoint 'hats') and append a catalogue entry to "
            "~/.config/xmatcher/xmatcher.yaml (merged over the bundled config)."
        ),
        epilog=_ADOPT_EXAMPLES,
    )
    parser.add_argument(
        "endpoint",
        help=(
            "Endpoint short-name (vizier, noirlab, gaia, cadc), configured archive "
            "name, full TAP URL, or 'hats' to draft an entry from a HATS tree."
        ),
    )
    parser.add_argument(
        "table",
        help=(
            "Table id (e.g. II/349/ps1 or ls_dr10.tractor); with 'hats', a local "
            "tree path or an http(s) HATS URL."
        ),
    )
    parser.add_argument(
        "--name",
        dest="catalogue_name",
        help="Catalogue key to write (default: derived from the table id).",
    )
    parser.add_argument(
        "--alias",
        help="Optional short alias pointing at the new catalogue.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the YAML snippet without writing the user config.",
    )
    add_global_options(parser)
    return parser


def build_sync_parser():
    """Standalone parser for the ``sync`` subcommand."""
    from ..mirror import DEFAULT_MAX_ROWS

    parser = new_parser(
        "xmatcher sync",
        description=(
            "Mirror remote catalogues (TAP, or HATS over HTTP / vos: / s3:// / hf://) "
            "into the durable cache root as HATS, with incremental re-sync on later runs."
        ),
        epilog=(
            "Examples:\n"
            "  xmatcher sync gaia_hats allwise_hats twomass_hats\n"
            "  xmatcher sync my_tap_table --rate-limit-rps 2 --workers 4 --cache-root /data/xmatcher-cache\n"
            "  xmatcher sync vizier:VII/118/ngc2000 # a TAP table, up to --max-rows rows\n"
            "  xmatcher sync --force allwise_hats   # refetch everything\n"
        ),
    )
    parser.add_argument(
        "catalogues",
        nargs="+",
        help="Catalogues to mirror: configured names/aliases, explicit "
        "vizier:<id> / tap:<endpoint>/<table>, or HATS URLs "
        "(https://…, vos:…, s3://…, hf://datasets/…).",
    )
    parser.add_argument(
        "--rate-limit-rps",
        dest="rate_limit_rps",
        type=non_negative_float,
        help="Requests/sec per remote host (default 1.0; 0 disables throttling).",
    )
    parser.add_argument(
        "--force",
        dest="force_sync",
        action="store_true",
        help="Refetch every file/page, ignoring the incremental manifest.",
    )
    parser.add_argument(
        "--cache-root",
        dest="cache_root",
        help="Writable cache for mirrored HATS catalogues. Default: $XMATCHER_CACHE_ROOT, "
        "then cache.root in the configuration, then ~/.cache/xmatcher.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        dest="output_dir",
        metavar="DIR",
        help="Mirror a single remote HATS catalogue directly into this directory "
        "(flat HATS tree with atomic .part downloads and clean resume). The cache, "
        "replica and community roots are not used.",
    )
    parser.add_argument(
        "--workers",
        dest="workers",
        type=positive_int,
        default=8,
        help="Parallel download workers (default 8).",
    )
    parser.add_argument(
        "--hats-split-rows",
        dest="hats_split_rows",
        metavar="ROWS",
        type=positive_int,
        default=100_000,
        help="Subdivide a HEALPix cell above this row count when converting to HATS.",
    )
    parser.add_argument(
        "--max-rows",
        dest="max_rows",
        metavar="N",
        type=positive_int,
        default=DEFAULT_MAX_ROWS,
        help="Refuse a TAP table with more rows than this before downloading any "
        f"(default {DEFAULT_MAX_ROWS:,}). Survey-size tables are better synced from their "
        "HATS copy (xmatcher list --hats).",
    )
    parser.add_argument(
        "--fresh-after",
        dest="fresh_after",
        metavar="DAYS",
        type=non_negative_float,
        help="Skip the change-probe for copies fully synced within this many days "
        "(default: always probe).",
    )
    parser.add_argument(
        "--min-free-gib",
        dest="min_free_gib",
        metavar="GIB",
        type=non_negative_float,
        help="Fail fast when the cache root has less free space than this many GiB "
        "(default 10.0; env XMATCHER_MIN_FREE_GIB overrides).",
    )
    add_global_options(parser)
    return parser


def list_catalogues(
    resolver: CatalogueResolver, console: Console, *, show_aliases: bool = False
) -> None:
    """Print all configured catalogues — colour-aware, table-formatted.

    Shows memorable survey names first. Archive/table details live in
    ``xmatcher describe`` so users are not nudged to paste ACCESS ids.
    """
    widths = (max(map(len, resolver.catalogues_config), default=4), 6)
    header = f"  {'NAME':<{widths[0]}}  {'SIZE':>{widths[1]}}  DESCRIPTION"
    console.header(header)
    console.dim_print("\u2500" * visible_len(header))
    # Prefer primary surveys; demote archive mirrors of the same survey.
    # With `gaia` defaulting to CDS VizieR, gaia_dr3_cds is primary and the
    # ESA / NOIRLab mirrors are demoted.
    primary: list[str] = []
    mirrors: list[str] = []
    for name in sorted(resolver.catalogues_config):
        if name in {"gaia_esa", "gaia_noirlab"}:
            mirrors.append(name)
        else:
            primary.append(name)

    def _emit(name: str, *, mirror: bool = False) -> None:
        cat = resolver.catalogues_config[name]
        size = str(cat.get("estimated_size", "?"))
        desc = cat.get("description", "")
        if mirror:
            desc = f"(mirror) {desc}"
        size_styled = console.green(size) if size in {"small", "medium", "large", "huge"} else size
        label = console.dim(name) if mirror else console.bold(name)
        sys.stdout.write(f"  {pad(label, widths[0])}  {pad(size_styled, widths[1], '>')}  {desc}\n")

    for name in primary:
        _emit(name)
    if mirrors:
        console.dim_print("")
        console.dim_print("  Alternative Gaia archives (gaia defaults to CDS VizieR):")
        for name in mirrors:
            _emit(name, mirror=True)
    if show_aliases:
        sys.stdout.write("\n")
        console.header("ALIAS                     CATALOGUE")
        console.dim_print("\u2500" * 46)
        for alias in sorted(resolver.aliases_config, key=str.casefold):
            sys.stdout.write(f"  {pad(alias, 24)}  {resolver.aliases_config[alias]}\n")

    sys.stdout.write("\n")
    console.info(
        f"{len(resolver.catalogues_config)} catalogues, {len(resolver.aliases_config)} aliases."
    )
    console.hint("Use 'xmatcher describe <name>' for archive/table/column details.")
    console.hint(
        "Match with a NAME/alias (e.g. gaia, ps1), vizier:<id>, "
        "tap:<endpoint>/<table>, or hats:<url>."
    )
    if not show_aliases:
        console.hint("Run 'xmatcher list --aliases' to see all short names.")


def list_hats_catalogues(console: Console, *, refresh: bool = False) -> int:
    """Print the HATS catalogues registered in the IVOA registry.

    These are the names ``hats:<name>`` accepts; the URL is what the mirror
    would sync.  An entry registered under a scheme no reader supports is
    listed with that reason rather than hidden, because hiding it would make
    the registry look smaller than it is.  The registry snapshot is cached
    for a week (and used offline); ``refresh`` queries the registry now.
    """
    from ..hats_registry import hats_catalogues  # noqa: PLC0415 - keeps --help offline
    from ..sources import is_remote_hats_uri  # noqa: PLC0415 - keeps --help offline

    catalogues = hats_catalogues(refresh=refresh)
    console.header(f"{'NAME':<26}  HATS URL")
    console.dim_print("\u2500" * 78)
    readable = 0
    for key in sorted(catalogues):
        records = catalogues[key]
        record = next((r for r in records if is_remote_hats_uri(r["url"])), records[0])
        name = record.get("short_name") or key
        url = record["url"]
        is_readable = is_remote_hats_uri(url)
        readable += int(is_readable)
        label = console.bold(name) if is_readable else console.dim(name)
        suffix = "" if is_readable else console.dim("  (not readable by the mirror)")
        sys.stdout.write(f"  {pad(label, 26)}  {url}{suffix}\n")
    sys.stdout.write("\n")
    console.info(f"{len(catalogues)} registered HATS catalogues, {readable} readable here.")
    console.hint("Match one with 'hats:<name>', e.g. hats:two_mass, or pass hats:<url>.")
    return 0


_EXPLICIT_PREFIXES = frozenset({"vizier", "tap", "hats"})


def describe(resolver: CatalogueResolver, name: str, console: Console) -> bool:
    """Describe a configured catalogue, a local file or tree, or an explicit identifier.

    Everything resolves exactly as ``xmatcher match`` resolves it (a curated
    entry for the table of a ``vizier:`` or ``tap:`` identifier is described as
    that entry).
    """
    prefix, sep, _ = name.partition(":")
    if sep and prefix.casefold() in _EXPLICIT_PREFIXES:
        source = resolver.resolve_source(name)
        if source.name in resolver.catalogues_config:
            _describe_entry(resolver, source.name, name, console)
        else:
            _describe_source(source, name, console)
        return True
    resolved = resolver.resolve_name(name)
    if resolved not in resolver.catalogues_config and Path(name).expanduser().exists():
        _describe_local(resolver.resolve_source(name), name, console)
        return True
    if resolved not in resolver.catalogues_config:
        console.error(f"  Catalogue '{name}' not found.")
        suggestion = suggest(resolver, name)
        if suggestion:
            console.hint(f"  {suggestion}")
        return False
    _describe_entry(resolver, resolved, name, console)
    return True


def _kv(console: Console, label: str, value: object) -> None:
    sys.stdout.write(f"  {pad(console.dim(label + ':'), 20)}{console.cyan(str(value))}\n")


def _describe_entry(
    resolver: CatalogueResolver, resolved: str, shown_as: str, console: Console
) -> None:
    cat = resolver.catalogues_config[resolved]
    # Single styled line so the contiguous substring ``"Catalogue: NAME"``
    # is visible on real terminals too (ANSI escapes wrap the whole line,
    # not interleaved between the label and the name).
    console.header(f"Catalogue: {resolved}")

    def kv(label: str, value: object) -> None:
        _kv(console, label, value)

    if shown_as.casefold() != resolved.casefold():
        kv("Identifier" if ":" in shown_as else "Alias", f"{shown_as} -> {resolved}")
    kv("Description", cat.get("description", "—"))
    kv("Archive", cat.get("archive", "?"))
    kv("Service", cat.get("service_id", "?"))
    if cat.get("release"):
        kv("Release", cat["release"])
    kv("Table", cat.get("access_identifier", "?"))
    kv("RA column", cat.get("ra_column", "—"))
    kv("Dec column", cat.get("dec_column", "—"))
    kv("ID column", cat.get("id_column", "—"))
    if cat.get("ra_err_column"):
        kv("RA err column", cat["ra_err_column"])
    if cat.get("dec_err_column"):
        kv("Dec err column", cat["dec_err_column"])
    kv("Epoch", cat.get("epoch", "—"))
    if cat.get("default_columns"):
        cols = ", ".join(str(c) for c in cat["default_columns"])
        kv("Default cols", console.yellow(cols))
    if cat.get("estimated_size"):
        kv("Est. rows", cat["estimated_size"])

    if cat.get("pm_ra_column") or cat.get("pm_dec_column"):
        sys.stdout.write("\n")
        console.dim_print("  (proper-motion columns available)")
    if cat.get("parallax_column"):
        kv("Parallax column", cat["parallax_column"])
    if cat.get("radial_velocity_column"):
        kv("Radial velocity", cat["radial_velocity_column"])


def _describe_local(source: CatalogueSource, name: str, console: Console) -> None:
    """Describe a local table or HATS tree: its rows, coordinates and columns."""
    from ..io_utils import count_rows, file_suffix  # noqa: PLC0415 - keeps --help light

    assert source.path is not None
    if source.is_local:
        schema = source.schema()
        ra, dec = source.ra_column, source.dec_column
    else:
        from ..crossmatch import _position_columns  # noqa: PLC0415
        from ..hats_export import scan_hats  # noqa: PLC0415

        schema = scan_hats(source.path).collect_schema()
        ra, dec = _position_columns(source)
    console.header(f"Catalogue: {name}")
    _kv(console, "Format", file_suffix(source.path)[1:].upper() if source.is_local else "HATS")
    _kv(console, "Rows", f"{count_rows(source.path):,}")
    _kv(console, "RA column", ra or "not found: name it with --ra-column-N")
    _kv(console, "Dec column", dec or "not found: name it with --dec-column-N")
    sys.stdout.write(f"\n  Columns ({len(schema)}):\n")
    width = max((len(column) for column in schema), default=0)
    for column, dtype in schema.items():
        unit = source.column_units.get(column)
        sys.stdout.write(
            f"    {pad(console.cyan(column), width)}  {dtype}{f' [{unit}]' if unit else ''}\n"
        )


def _describe_source(source: CatalogueSource, identifier: str, console: Console) -> None:
    """Describe an explicit identifier that no configured catalogue covers."""
    console.header(f"Catalogue: {source.name}")

    def kv(label: str, value: object) -> None:
        _kv(console, label, value)

    kv("Identifier", identifier)
    kv("Access", source.access_method or "local")
    if source.archive:
        kv("Archive", source.archive)
    if source.tap_url:
        kv("Endpoint", source.tap_url)
    kv("Table" if source.access_method != "hats" else "Location", source.access_identifier or "?")
    kv("RA column", source.ra_column or "—")
    kv("Dec column", source.dec_column or "—")
    kv("ID column", source.id_column or "—")
    if source.ra_err_column:
        kv("RA err column", source.ra_err_column)
    if source.dec_err_column:
        kv("Dec err column", source.dec_err_column)
    kv("Epoch", source.epoch if source.epoch is not None else "—")
    if source.default_columns:
        kv("Default cols", console.yellow(", ".join(str(c) for c in source.default_columns)))
    console.hint("Not in your configuration; 'xmatcher adopt' saves it under a name.")


def _discover_with_case_fallback(
    url: str, pattern: str | None, auth_session, *, timeout_s: float = 30.0
) -> pl.DataFrame:
    """Run a TAP name filter, retrying lowercased when it matches nothing.

    TAP ``TAP_SCHEMA`` filters are server-side ``LIKE`` matches, which almost
    every service evaluates case-sensitively; ``xmatcher search unWISE``
    should still find ``unwise_dr1`` tables.  Both queries share one
    ``timeout_s`` budget.
    """
    with deadline(timeout_s):
        tables = discover_tables(
            url, name_filter=pattern, auth_session=auth_session, timeout_seconds=timeout_s
        )
        if tables.height == 0 and pattern and any(ch.isupper() for ch in pattern):
            tables = discover_tables(
                url,
                name_filter=pattern.lower(),
                auth_session=auth_session,
                timeout_seconds=timeout_s,
            )
    return tables


def _table_records(tables: pl.DataFrame) -> list[dict[str, str]]:
    return [
        {
            "schema_name": str(row.get("schema_name") or ""),
            "table_name": str(row.get("table_name") or ""),
            "description": str(row.get("description") or ""),
        }
        for row in tables.iter_rows(named=True)
    ]


def _write_tables(records: list[dict[str, str]], *, name_width: int, desc_width: int) -> None:
    for record in records:
        schema, desc = record["schema_name"], record["description"]
        full = record["table_name"].strip('"')
        # Most services store the whole identifier (nsc_dr2.object, "II/246/out").
        if schema and "/" not in full and not full.startswith(f"{schema}."):
            full = f"{schema}.{full}"
        desc_short = (desc[:desc_width] + "…") if len(desc) > desc_width else desc
        sys.stdout.write(f"  {pad(full, name_width)} {desc_short}\n")


def handle_search(
    resolver: CatalogueResolver,
    pattern: str,
    console: Console,
    *,
    as_json: bool = False,
    timeout_s: float = 30.0,
) -> int:
    """Search every known TAP endpoint, each URL once and concurrently.

    Endpoints that fail or do not answer within ``timeout_s`` are reported
    (never silently treated as "no matching tables").  Returns 0 when at
    least one table matched, else 1.
    """
    from concurrent.futures import ThreadPoolExecutor, wait  # noqa: PLC0415

    endpoints = tap_endpoints(resolver.archives_config)
    name_filter = None if pattern in ("*", "%") else pattern
    if name_filter is not None and not name_filter.startswith("%"):
        name_filter = f"%{name_filter}%"

    def query(endpoint: TapEndpoint) -> pl.DataFrame:
        return _discover_with_case_fallback(
            endpoint.url, name_filter, _session(resolver, endpoint), timeout_s=timeout_s
        )

    pool = ThreadPoolExecutor(max_workers=max(1, min(8, len(endpoints))))
    try:
        with Progress(
            f"Searching {len(endpoints)} TAP endpoint(s) …", enabled=console.enabled and not as_json
        ):
            futures = [(endpoint, pool.submit(query, endpoint)) for endpoint in endpoints]
            # Each query is bounded by its own deadline; the margin covers
            # thread start-up and a slow final read.
            wait([future for _, future in futures], timeout=timeout_s + 1.0)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    results: list[dict[str, Any]] = []
    for endpoint, future in futures:
        entry: dict[str, Any] = {
            "name": endpoint.name,
            "url": endpoint.url,
            "archive": endpoint.archive,
            "tables": [],
            "error": None,
        }
        if not future.done():
            entry["error"] = f"no answer within {timeout_s:g} s"
        elif future.exception() is not None:
            entry["error"] = str(future.exception())
        else:
            entry["tables"] = _table_records(future.result())
        results.append(entry)
    failed = [entry for entry in results if entry["error"] is not None]
    found_any = any(entry["tables"] for entry in results)

    if as_json:
        payload = {"pattern": pattern, "endpoints": results, "failed": [e["name"] for e in failed]}
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0 if found_any else 1

    for entry in results:
        label = entry["name"]
        console.header(
            f"\u2500\u2500 {console.bold(label)}  {console.dim(entry['url'])} \u2500\u2500"
        )
        if entry["error"] is not None:
            console.error(f"  [{console.dim('unreachable')}: {entry['error']}]")
        elif not entry["tables"]:
            console.dim_print("  (no matching tables)")
        else:
            _write_tables(entry["tables"], name_width=40, desc_width=60)
    if failed:
        console.error(
            f"\n{len(failed)} of {len(results)} endpoint(s) failed: "
            + ", ".join(entry["name"] for entry in failed)
        )
    if not found_any:
        console.error("\nNo matching tables found.")
        console.hint("Tip: use 'xmatcher discover <endpoint>' for known endpoint names.")
        console.hint("     or 'xmatcher adopt <endpoint> <table> --name <short>' to save one.")
        return 1
    return 0


def _suggested_entry(
    tap: TapEndpoint,
    resolver: CatalogueResolver,
    table: str,
    schema: dict[str, Any],
    name: str | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """``(name, entry, new_archive)``: a catalogue entry for ``table`` on ``tap``.

    ``new_archive`` is the archive block the entry needs when no configured
    archive serves ``tap`` (``None`` otherwise).
    """
    archive_name, new_archive = _archive_for(tap, resolver)
    short, entry = catalogue_entry_from_schema(
        table, schema, archive=archive_name, service_id=tap.service_id, name=name
    )
    return short, entry, new_archive


def _archive_for(
    tap: TapEndpoint, resolver: CatalogueResolver
) -> tuple[str, dict[str, Any] | None]:
    """``(archive name, new archive block or None)`` for an entry served by ``tap``."""
    name = _archive_name(tap)
    if tap.archive is not None:
        return name, None
    if name in resolver.archives_config:
        raise ConfigError(
            f"Archive '{name}' is already configured for another service; add an archive "
            f"for {tap.url} to your xmatcher.yaml and adopt with its name."
        )
    body = {
        "description": tap.description or f"TAP service at {tap.url}",
        tap.service_id: {
            "access_url": tap.url,
            "access_method": "tap",
            "column_selection_supported": True,
        },
    }
    return name, body


def handle_discover(
    resolver: CatalogueResolver,
    endpoint: str,
    schema_table: str | None,
    console: Console,
    *,
    as_json: bool = False,
) -> int:
    opened = _open_endpoint(resolver, endpoint, console)
    if opened is None:
        return EXIT_FAILURE
    tap, auth_session = opened
    if not as_json:
        console.info(f"Endpoint: {console.cyan(tap.url)}")

    if schema_table:
        try:
            with Progress(
                f"Fetching schema for '{schema_table}' …", enabled=console.enabled and not as_json
            ):
                schema = get_table_schema(tap.url, schema_table, auth_session=auth_session)
        except Exception as exc:
            console.error(f"Failed to query schema for '{schema_table}': {exc}")
            return 1
        cols = schema["columns"]
        if cols.height == 0:
            console.error(f"\nTable '{schema_table}' not found or has no columns.")
            return 1
        snippet_error: str | None = None
        short_name, new_archive = "", None
        entry: dict[str, Any] = {}
        try:
            short_name, entry, new_archive = _suggested_entry(tap, resolver, schema_table, schema)
        except CrossMatchError as exc:
            snippet_error = str(exc)
        if as_json:
            payload = {
                "endpoint": endpoint,
                "url": tap.url,
                "archive": tap.archive,
                "table": schema_table,
                "access_identifier": schema["access_identifier"],
                "ra_column": schema["ra_column"],
                "dec_column": schema["dec_column"],
                "columns": cols.to_dicts(),
                "suggested_entry": {short_name: entry} if entry else None,
                "suggested_archive": new_archive,
            }
            sys.stdout.write(json.dumps(payload, indent=2, default=str) + "\n")
            return 0
        console.header(f"\nTable: {console.bold(schema_table)}  ({cols.height} columns)")
        if schema["ra_column"]:
            console.info(f"  Guessed RA column:  {console.green(schema['ra_column'])}")
        if schema["dec_column"]:
            console.info(f"  Guessed Dec column: {console.green(schema['dec_column'])}")
        sys.stdout.write("\n")
        console.header(f"  {pad('COLUMN', 30)}{pad('TYPE', 20)}{pad('UCD', 30)}{pad('UNIT', 12)}")
        for row in cols.iter_rows(named=True):
            sys.stdout.write(
                f"  {pad(console.cyan(str(row.get('column_name', ''))), 30)}"
                f"{pad(str(row.get('datatype', '')), 20)}"
                f"{pad(str(row.get('ucd', '')), 30)}"
                f"{pad(str(row.get('unit', '')), 12)}\n"
            )
        if snippet_error is not None:
            console.hint(f"No YAML snippet: {snippet_error}")
        else:
            tip = f"# ─── Suggested entry (or: xmatcher adopt {endpoint} {schema_table}) ───"
            sys.stdout.write(f"\n{console.dim(tip)}\n")
            sys.stdout.write(format_catalogue_yaml(short_name, entry))
        console.hint(
            f"Tip: `xmatcher adopt {endpoint} {schema_table}` writes this into {user_config_path()}."
        )
        return 0

    try:
        with Progress(
            f"Discovering tables on {endpoint} …", enabled=console.enabled and not as_json
        ):
            tables = discover_tables(tap.url, auth_session=auth_session)
    except Exception as exc:
        console.error(f"Failed to discover tables: {exc}")
        return 1
    records = _table_records(tables)
    if as_json:
        payload = {"endpoint": endpoint, "url": tap.url, "archive": tap.archive, "tables": records}
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0 if records else 1
    if not records:
        console.error("\nNo tables found on this endpoint.")
        return 1
    console.info(f"\n{console.bold(str(len(records)))} table(s) on this endpoint:\n")
    _write_tables(records, name_width=45, desc_width=80)
    console.hint(f"Tip: use 'xmatcher discover {endpoint} --schema <table>' for column details.")
    console.hint(f"     or 'xmatcher adopt {endpoint} <table>' to save a user-config entry.")
    return 0


def _name_taken(resolver: CatalogueResolver, name: str, alias: str | None) -> str | None:
    """Why the configuration has no room for a catalogue ``name`` with ``alias``, if it has none.

    Names are matched without regard to case, and one that is both a catalogue
    and an alias makes the whole configuration invalid.
    """
    catalogues = {key.casefold() for key in resolver.catalogues_config}
    aliases = {key.casefold(): target for key, target in resolver.aliases_config.items()}
    if name.casefold() in catalogues:
        return (
            f"Catalogue '{name}' already exists in the active config. "
            "Pass --name to choose a different key."
        )
    if name.casefold() in aliases:
        return (
            f"'{name}' is already an alias of '{aliases[name.casefold()]}'. "
            "Pass --name to choose a different key."
        )
    if not alias:
        return None
    alias = alias.lower()
    if alias in catalogues or alias == name.casefold():
        return (
            f"Alias '{alias}' collides with an existing catalogue name. Choose a different --alias."
        )
    if alias in aliases:
        return f"Alias '{alias}' already points at '{aliases[alias]}'. Choose a different --alias."
    return None


def handle_adopt_hats(
    resolver: CatalogueResolver,
    location: str,
    console: Console,
    *,
    catalogue_name: str | None = None,
    alias: str | None = None,
    dry_run: bool = False,
) -> int:
    """Draft a catalogue entry from a HATS tree into the user config overlay."""
    from ..community import draft_hats_entry  # noqa: PLC0415

    try:
        name, entry, notes = draft_hats_entry(location, name=catalogue_name)
    except (ValueError, OSError) as exc:
        console.error(str(exc))
        return 1
    snippet = format_catalogue_yaml(name, entry)
    note_text = "".join(f"  # unverified: {note}\n" for note in notes)
    if dry_run:
        console.info(f"Dry run — would write to {user_config_path()}:\n")
        sys.stdout.write(snippet)
        sys.stdout.write(note_text)
        if alias:
            sys.stdout.write(f"  # alias: {alias.lower()} -> {name}\n")
        return 0
    problem = _name_taken(resolver, name, alias)
    if problem is not None:
        console.error(problem)
        return 1
    # A --config file without the hats archive leaves it to the bundled one.
    archives = {k: v for k, v in resolver.archives_config.items() if k == "hats"}
    try:
        path = append_catalogue_to_user_config(name, entry, alias=alias, archives=archives)
    except ConfigError as exc:
        console.error(str(exc))
        return 1
    console.info(f"Adopted {console.bold(name)} → {path}")
    if alias:
        console.info(f"Alias {console.cyan(alias.lower())} → {name}")
    for note in notes:
        console.hint(f"  unverified: {note}")
    console.hint(f"Try: xmatcher describe {alias or name}")
    return 0


def handle_adopt(
    resolver: CatalogueResolver,
    endpoint: str,
    table: str,
    console: Console,
    *,
    catalogue_name: str | None = None,
    alias: str | None = None,
    dry_run: bool = False,
) -> int:
    """Probe *table* on *endpoint* and append it to the user config overlay.

    *endpoint* is resolved like ``xmatcher discover`` resolves it (public
    short name, configured archive, or TAP URL) and the archive's credentials
    are used for the probe.  An endpoint no configured archive serves gets a
    new archive block in the overlay.  ``endpoint == "hats"`` drafts the
    entry from a HATS tree's properties (and schema) instead: *table* is then
    a local tree path or a remote URL.
    """
    if endpoint.casefold() == "hats":
        return handle_adopt_hats(
            resolver, table, console, catalogue_name=catalogue_name, alias=alias, dry_run=dry_run
        )
    opened = _open_endpoint(resolver, endpoint, console)
    if opened is None:
        return EXIT_FAILURE
    tap, auth_session = opened

    console.info(f"Probing {console.cyan(table)} on {console.cyan(tap.url)} …")
    try:
        with Progress(f"Fetching schema for '{table}' …", enabled=console.enabled):
            schema = get_table_schema(tap.url, table, auth_session=auth_session)
    except Exception as exc:
        console.error(f"Failed to query schema for '{table}': {exc}")
        return 1
    if schema["columns_count"] == 0:
        console.error(f"Table '{table}' not found or has no columns on '{endpoint}'.")
        return 1

    try:
        name, entry, new_archive = _suggested_entry(tap, resolver, table, schema, catalogue_name)
    except CrossMatchError as exc:
        console.error(str(exc))
        return 1
    archive_name = _archive_name(tap)

    snippet = format_catalogue_yaml(name, entry)
    if dry_run:
        console.info(f"Dry run — would write to {user_config_path()}:\n")
        sys.stdout.write(snippet)
        if new_archive is not None:
            sys.stdout.write(f"  # adds archive: {archive_name} -> {tap.url}\n")
        if alias:
            sys.stdout.write(f"  # alias: {alias.lower()} -> {name}\n")
        return 0

    problem = _name_taken(resolver, name, alias)
    if problem is not None:
        console.error(problem)
        return 1

    try:
        path = append_catalogue_to_user_config(
            name,
            entry,
            alias=alias,
            archives={archive_name: new_archive or resolver.archives_config[archive_name]},
        )
    except ConfigError as exc:
        console.error(str(exc))
        return 1

    console.info(f"Adopted {console.bold(name)} → {path}")
    if new_archive is not None:
        console.info(f"Archive {console.cyan(archive_name)} → {tap.url}")
    if alias:
        console.info(f"Alias {console.cyan(alias.lower())} → {name}")
    console.hint(f"Try: xmatcher describe {alias or name}")
    console.hint(
        f"     xmatcher match <local.parquet> {alias or name} "
        "--cone-ra-deg … --cone-dec-deg … --cone-radius-deg …"
    )
    return 0


def run_sync(argv: Sequence[str]) -> int:
    parser = build_sync_parser()
    args = parser.parse_args(list(argv))
    if args.output_dir and len(args.catalogues) > 1:
        parser.error("--output-dir accepts a single catalogue at a time")
    if args.output_dir and args.cache_root:
        parser.error("--cache-root has no effect with --output-dir, which uses no cache")
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE

    def body() -> int:
        from ..community import resolve_in_place
        from ..mirror import SyncStats, sync_catalogue
        from ..storage import all_cache_roots, community_roots, replica_roots

        cache_cfg = resolver.cache_config()
        cache_root: str | None = None
        replicas: list[str] = []
        read_roots: list[str] = []
        if not args.output_dir:
            # A direct --output-dir sync touches no cache, replica or community root.
            # --cache-root replaces the default root: only configured replicas get a copy.
            cache_root = args.cache_root or all_cache_roots(cache_cfg)[0]
            replicas = [root for root in replica_roots(cache_cfg) if root != cache_root]
            read_roots = community_roots(cache_cfg)
        rate_limit = args.rate_limit_rps
        if rate_limit is None:
            rate_limit = float(cache_cfg.get("rate_limit_rps", 1.0))
        total = SyncStats()
        for name in args.catalogues:
            resolved = resolver.resolve_name(name)
            cat_cfg = resolver.catalogues_config.get(resolved, {})
            src = resolver.resolve_source(name)
            if cache_root is not None:
                in_place = resolve_in_place(src, read_roots=read_roots, cache_root=cache_root)
                if in_place is not None:
                    console.info(
                        f"  {name}: served in place by the read-only "
                        f"{in_place.read_only_origin} copy {in_place.access_identifier}; "
                        "nothing to sync"
                    )
                    continue
            one_limit = rate_limit
            if args.rate_limit_rps is None:
                one_limit = float((cat_cfg.get("sync") or {}).get("rate_limit_rps", rate_limit))
            dest_label = (
                f"output directory: {args.output_dir}"
                if args.output_dir
                else f"cache: {cache_root}"
            )
            progress = Progress(f"Syncing {name} ({dest_label})", enabled=console.enabled)
            with progress:
                stats = sync_catalogue(
                    src,
                    cache_root=cache_root,
                    output_dir=args.output_dir,
                    replica_roots=replicas,
                    rate_limit_rps=one_limit,
                    workers=int(args.workers),
                    force=bool(args.force_sync),
                    progress_cb=progress.update,
                    auth_session=resolver.auth_config.get_auth_session(src.archive or ""),
                    hats_split_rows=int(args.hats_split_rows),
                    max_rows=int(args.max_rows),
                    fresh_after=args.fresh_after,
                    min_free_gib=args.min_free_gib,
                    read_roots=[],  # checked above
                )
            total.merge(stats)
            console.info(
                f"  {name}: {stats.bytes_downloaded} bytes, {stats.files_downloaded} file(s), "
                f"{stats.pages} page(s) ({stats.files_skipped} skipped, {stats.failed} failed)"
            )
        console.info(
            f"Sync complete: {total.files_downloaded} file(s), {total.bytes_downloaded} bytes "
            f"({total.files_skipped} skipped, {total.failed} failed)."
        )
        return 0 if total.failed == 0 else 1

    return guarded(resolver, console, body)


def run_describe(argv: Sequence[str]) -> int:
    parser = build_describe_parser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE
    return guarded(resolver, console, lambda: 0 if describe(resolver, args.name, console) else 1)


def run_adopt(argv: Sequence[str]) -> int:
    parser = build_adopt_parser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE
    return guarded(
        resolver,
        console,
        lambda: handle_adopt(
            resolver,
            args.endpoint,
            args.table,
            console,
            catalogue_name=args.catalogue_name,
            alias=args.alias,
            dry_run=args.dry_run,
        ),
    )


def run_list(argv: Sequence[str]) -> int:
    parser = build_list_parser()
    args = parser.parse_args(list(argv))
    if args.refresh and not args.show_hats:
        parser.error("--refresh applies to --hats only")
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE

    def body() -> int:
        if args.show_hats:
            return list_hats_catalogues(console, refresh=bool(args.refresh))
        list_catalogues(resolver, console, show_aliases=bool(args.show_aliases))
        return 0

    return guarded(resolver, console, body)


def run_discover(argv: Sequence[str]) -> int:
    args = build_discover_parser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE
    return guarded(
        resolver,
        console,
        lambda: handle_discover(
            resolver, args.endpoint, args.schema_table, console, as_json=args.as_json
        ),
    )


def run_search(argv: Sequence[str]) -> int:
    args = build_search_parser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE
    return guarded(
        resolver,
        console,
        lambda: handle_search(
            resolver, args.pattern, console, as_json=args.as_json, timeout_s=args.timeout_s
        ),
    )
