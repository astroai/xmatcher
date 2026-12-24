"""HATS and catalogue-file commands: ``convert``, ``project-hats``, ``export-hats``,
``qa-hats`` and ``qa-match``."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence

from ..exceptions import CrossMatchError
from .common import (
    EXIT_FAILURE,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    Progress,
    add_global_options,
    bounded_float,
    bounded_int,
    finite_float,
    guarded,
    load_catalogues,
    make_console,
    new_parser,
    non_negative_float,
    positive_int,
    reword_options,
    setup_logging,
    split_csv,
)

#: The ``qa-hats --column-kind`` kinds: ``xmatcher.hats_qa.COLUMN_KINDS``, named
#: here so that building the parser does not import the QA module.
COLUMN_KINDS = (
    "mag",
    "flux",
    "phot_error",
    "phot_ivar",
    "pos_error_mas",
    "pos_error_arcsec",
    "pos_error_deg",
    "pos_ivar_deg2",
    "ignore",
)

#: ``qa-hats --gaia-<FIELD>`` thresholds: (``xmatcher.hats_qa.GaiaChecks`` field,
#: metavar, type, help with the field's default).
GAIA_CHECKS = (
    (
        "pm_min_mas_yr",
        "MAS_YR",
        finite_float,
        "Layer 4 sign check: stars moving faster than this (default 50).",
    ),
    (
        "pm_radius_arcsec",
        "ARCSEC",
        finite_float,
        "Layer 4 sign check: match radius (default 1.5).",
    ),
    (
        "pm_unknown_epoch_radius_arcsec",
        "ARCSEC",
        finite_float,
        "Layer 4 sign check: match radius when the epoch is unknown (default 5).",
    ),
    (
        "locus_radius_arcsec",
        "ARCSEC",
        finite_float,
        "Layer 5 colour locus: match radius (default 1).",
    ),
    (
        "locus_g_min",
        "MAG",
        finite_float,
        "Layer 5 colour locus: stars with G above this (default 15).",
    ),
    (
        "locus_g_max",
        "MAG",
        finite_float,
        "Layer 5 colour locus: stars with G below this (default 18).",
    ),
    (
        "locus_max_abs_median",
        "MAG",
        finite_float,
        "Layer 5 colour locus: warn on a band whose |band - G| median exceeds this (default 10).",
    ),
    (
        "locus_max_mad",
        "MAG",
        finite_float,
        "Layer 5 colour locus: warn on a band whose band - G MAD exceeds this (default 5).",
    ),
    (
        "max_matches",
        "N",
        positive_int,
        "Stop each Gaia check after this many matched stars (default 50000).",
    ),
)


def _column_kind(value: str) -> tuple[str, str]:
    """argparse type for ``--column-kind COL=KIND``."""
    column, sep, kind = value.partition("=")
    column, kind = column.strip(), kind.strip()
    if not sep or not column:
        raise argparse.ArgumentTypeError(f"expected COL=KIND; got {value!r}")
    if kind not in COLUMN_KINDS:
        raise argparse.ArgumentTypeError(
            f"unknown kind {kind!r} for {column!r}; expected one of {', '.join(COLUMN_KINDS)}"
        )
    return column, kind


def build_project_hats_parser():
    """Standalone parser for the ``project-hats`` subcommand."""
    parser = new_parser(
        "xmatcher project-hats",
        description=(
            "Write a narrow HATS tree with only the requested columns. "
            "The partition layout and row counts are preserved."
        ),
        epilog=(
            "Examples:\n"
            "  xmatcher project-hats gaia_hats gaia_core.hats "
            "--columns Source,RA_ICRS,DE_ICRS,Plx,pmRA,pmDE,Gmag\n"
            "  xmatcher project-hats sdss_hats sdss_phot.hats "
            "--columns objID,RA_ICRS,DE_ICRS,upmag,gpmag,rpmag,ipmag,zpmag\n"
        ),
    )
    parser.add_argument(
        "source", help="Source catalogue: configured name/alias, HATS URL, or local HATS dir."
    )
    parser.add_argument("output", help="Destination HATS directory.")
    parser.add_argument(
        "--columns",
        required=True,
        help="Comma-separated columns to retain.",
    )
    parser.add_argument(
        "--no-sync",
        dest="no_sync",
        action="store_true",
        help="Do not mirror a remote source; require an existing cached copy.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        help="Resume a partial projection; requires a matching project.state.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing HATS output.")
    parser.add_argument(
        "--cache-root",
        dest="cache_root",
        help="Durable cache root for mirrored HATS catalogues.",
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
        "--rate-limit-rps",
        dest="rate_limit_rps",
        type=non_negative_float,
        default=1.0,
        help="Requests/sec when projecting an HTTPS HATS tree directly (default 1.0).",
    )
    add_global_options(parser)
    return parser


def build_export_hats_parser():
    """Standalone parser for the ``export-hats`` subcommand."""
    parser = new_parser(
        "xmatcher export-hats",
        description=(
            "Flatten a local or synced HATS catalogue into a single Parquet or FITS file.\n\n"
            "Parquet uses a Polars scan over Npix partitions and a streaming sink; FITS is\n"
            "written in one bounded-memory pass, as by `xmatcher convert`. The _healpix_29\n"
            "index column is dropped unless --keep-healpix29 is given. An existing output\n"
            "is refused unless --overwrite is given. Keep survey-scale catalogues\n"
            "partitioned (HATS) when a single file is not required."
        ),
        epilog=(
            "Examples:\n"
            "  xmatcher export-hats ./gaia_core.hats gaia_core.parquet\n"
            "  xmatcher export-hats ./gaia_core.hats gaia_core.fits "
            "--columns Source,RA_ICRS,DE_ICRS --overwrite\n"
        ),
    )
    parser.add_argument(
        "source",
        help="Source catalogue: configured HATS name/alias, or local HATS directory.",
    )
    parser.add_argument(
        "output",
        help="Destination file ending in .parquet or .fits.",
    )
    parser.add_argument(
        "--columns",
        help="Optional comma-separated columns to retain (default: all).",
    )
    parser.add_argument(
        "--keep-healpix29",
        dest="keep_healpix29",
        action="store_true",
        help="Keep the HATS _healpix_29 index column.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output.")
    add_global_options(parser)
    return parser


def build_qa_hats_parser():
    """Standalone parser for the ``qa-hats`` subcommand."""
    parser = new_parser(
        "xmatcher qa-hats",
        description=(
            "Check a local HATS v0/v1.0 catalogue in six layers (structure, coordinates,\n"
            "identifiers, astrometry, photometry, usability), in bounded memory, and print\n"
            "each layer's PASS, WARN or FAIL verdict with its findings.\n\n"
            "Exit status: 0 for PASS/WARN, 1 if any layer reports FAIL, 2 when the check\n"
            "cannot run (not a HATS catalogue, a column that is not there)."
        ),
        epilog=(
            "Examples:\n"
            "  xmatcher qa-hats ./survey.hats\n"
            "  xmatcher qa-hats /arc/projects/hats/gaia/dr4 --output-dir ./qa/gaia_dr4 --expect-acl public\n"
            "  xmatcher qa-hats /arc/projects/hats/ps1/otmo --output-dir ./qa/ps1 \\\n"
            "      --id-columns objID --epoch-column epochMean --epoch-format mjd \\\n"
            "      --gaia-ref /arc/projects/hats/gaia/dr4 --sample-parts 64 --ps1-ndet-audit\n"
        ),
    )
    parser.add_argument(
        "hats_path",
        help="Path to a local HATS catalogue or collection directory.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        dest="output_dir",
        metavar="DIR",
        help="Also write the full report to DIR, as qa_report.json and QA_REPORT.md.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the full report as JSON on stdout.",
    )
    parser.add_argument(
        "--id-columns",
        metavar="COL,...",
        help="Comma-separated native ID column(s) for Layer 3 uniqueness checks.",
    )
    parser.add_argument(
        "--phot-columns",
        metavar="COL,...",
        help="Comma-separated photometric columns for Layer 1 dtype and Layer 5 checks.",
    )
    parser.add_argument(
        "--err-columns",
        metavar="COL,...",
        help="Comma-separated photometric error or inverse-variance columns (layer 5). "
        "Positional errors come from RA/Dec error pairs or a positional --column-kind.",
    )
    parser.add_argument(
        "--column-kind",
        dest="column_kinds",
        metavar="COL=KIND",
        type=_column_kind,
        action="append",
        default=[],
        help="Check COL as KIND, overriding its name and --phot-columns/--err-columns; repeatable. "
        f"KIND: {', '.join(COLUMN_KINDS)}.",
    )
    parser.add_argument(
        "--epoch",
        dest="epoch",
        metavar="JYEAR",
        type=finite_float,
        help="Static catalogue coordinate epoch in Julian years (e.g. 2016.0); overrides hats_coordinate_epoch.",
    )
    parser.add_argument(
        "--epoch-column",
        metavar="COL",
        help="Per-row observation epoch column for Layer 4 epoch & PM-sign checks.",
    )
    parser.add_argument(
        "--epoch-format",
        dest="epoch_format",
        choices=("jyear", "mjd", "jd"),
        help="Format of --epoch-column (default: auto-detect).",
    )
    parser.add_argument(
        "--gaia-ref",
        dest="gaia_ref",
        metavar="GAIA_HATS",
        help="Path to a local Gaia HATS reference catalogue for Layer 4 PM-sign & Layer 5 colour-locus checks.",
    )
    parser.add_argument(
        "--sample-parts",
        dest="sample_parts",
        metavar="N",
        type=positive_int,
        help="Deterministically sample N partitions for row-level Layers 2-6 (Layer 1 always audits ALL partitions).",
    )
    parser.add_argument(
        "--expect-acl",
        dest="expect_acl",
        choices=("public", "private"),
        help="Enforce POSIX world-access policy in Layer 6 (public: o+rX; private: o-rwx).",
    )
    parser.add_argument(
        "--ps1-ndet-audit",
        dest="ps1_ndet_audit",
        action="store_true",
        help="Compute the PS1 nDetections / nStackDetections finite-photometry matrix in Layer 5.",
    )
    parser.add_argument(
        "--ra-column",
        metavar="COL",
        help="Override RA column name (default: hats_col_ra from properties).",
    )
    parser.add_argument(
        "--dec-column",
        metavar="COL",
        help="Override Dec column name (default: hats_col_dec from properties).",
    )
    gaia = parser.add_argument_group(
        "Gaia reference checks", "Thresholds of the --gaia-ref checks (they need --gaia-ref)."
    )
    for name, metavar, kind, text in GAIA_CHECKS:
        gaia.add_argument(
            "--gaia-" + name.replace("_", "-"),
            dest="gaia_" + name,
            metavar=metavar,
            type=kind,
            help=text,
        )
    add_global_options(parser, config=False)
    return parser


def build_qa_match_parser():
    """Standalone parser for the ``qa-match`` subcommand."""
    parser = new_parser(
        "xmatcher qa-match",
        description=(
            "Summarise and check a pairwise match result (any file with a sep_arcsec\n"
            "column): separations, matched fraction and, for a match run with\n"
            "--diagnostics, how ambiguous its pairs are.\n\n"
            "Exit code is 0 for PASS/WARN, 1 if a check fails and 2 for a usage error."
        ),
        epilog=(
            "Examples:\n"
            "  xmatcher match a.parquet b.parquet -r 1.5 --diagnostics -o matches.parquet\n"
            "  xmatcher qa-match matches.parquet -r 1.5\n"
            "  xmatcher qa-match matches.parquet --json > summary.json\n"
        ),
    )
    parser.add_argument("result", help="Match result (.parquet, .csv, .fits or .hats).")
    parser.add_argument(
        "-r",
        "--radius-arcsec",
        dest="radius_arcsec",
        metavar="ARCSEC",
        type=bounded_float(0.0, math.inf, low_open=True),
        help="Check that no separation exceeds the match radius.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the summary as JSON on stdout.",
    )
    add_global_options(parser, config=False)
    return parser


def build_convert_parser():
    """Standalone parser for the ``convert`` subcommand."""
    parser = new_parser(
        "xmatcher convert",
        description=(
            "Convert a catalogue between FITS, Parquet, HATS and CSV, in any direction.\n"
            "Formats come from the names: .fits/.fit, .parquet (or a Parquet directory),\n"
            ".hats (or any HATS directory as input), .csv/.tsv. Rows stream in batches, so\n"
            "memory stays bounded; a HATS output takes three passes over the input."
        ),
        epilog=(
            "Examples:\n"
            "  xmatcher convert gaia_field.fits gaia_field.hats\n"
            "  xmatcher convert gaia_field.hats gaia_field.parquet --columns source_id,ra,dec\n"
            "  xmatcher convert survey.parquet survey.hats --ra-column RA_ICRS --dec-column DE_ICRS\n"
            "  xmatcher convert survey.hats survey.fits --overwrite\n"
        ),
    )
    parser.add_argument("source", help="Input FITS / Parquet / HATS / CSV path.")
    parser.add_argument("output", help="Output path; its suffix names the format.")
    parser.add_argument("--columns", help="Comma-separated columns to keep (in this order).")
    parser.add_argument(
        "--hdu",
        help="FITS table to read (HDU number or EXTNAME); needed when a file holds several.",
    )
    parser.add_argument("--ra-column", help="RA column for a HATS output.")
    parser.add_argument("--dec-column", help="Dec column for a HATS output.")
    parser.add_argument(
        "--hats-split-rows",
        metavar="ROWS",
        type=positive_int,
        default=1_000_000,
        help="Subdivide a HEALPix cell above this row count, up to --hats-max-order "
        "(default 1,000,000 rows).",
    )
    parser.add_argument(
        "--hats-max-order",
        dest="hats_max_order",
        metavar="ORDER",
        type=bounded_int(0, 29),
        default=10,
        help="Deepest HEALPix order of a HATS output (default 10).",
    )
    parser.add_argument(
        "--keep-healpix29",
        dest="keep_healpix29",
        action="store_true",
        help="Keep a HATS input's _healpix_29 column.",
    )
    parser.add_argument(
        "--batch-rows",
        dest="batch_rows",
        metavar="ROWS",
        type=positive_int,
        default=262_144,
        help="Rows per streamed batch (default 262,144).",
    )
    parser.add_argument(
        "--epoch",
        metavar="JYEAR",
        type=finite_float,
        help="Coordinate epoch of the positions (Julian year), recorded as "
        "hats_coordinate_epoch in a HATS output (default: a HATS source's declared epoch).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output.")
    add_global_options(parser, config=False)
    return parser


def run_project_hats(argv: Sequence[str]) -> int:
    args = build_project_hats_parser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE

    def body() -> int:
        from ..hats_project import project_hats  # noqa: PLC0415 - keeps --help light

        source = resolver.resolve_source(args.source)
        progress = Progress(f"Projecting {args.source}", enabled=console.enabled)
        with progress:
            stats = project_hats(
                source,
                args.output,
                split_csv(args.columns),
                cache_root=args.cache_root,
                hats_split_rows=int(args.hats_split_rows),
                no_sync=bool(args.no_sync),
                rate_limit_rps=float(args.rate_limit_rps),
                resume=bool(args.resume),
                overwrite=bool(args.overwrite),
                progress_cb=progress.update,
            )
        console.info(
            f"Wrote {stats['rows']} rows x {len(stats['columns'])} columns to {args.output} "
            f"({stats['partitions']} partition(s))."
        )
        return EXIT_OK

    return guarded(resolver, console, body)


def run_export_hats(argv: Sequence[str]) -> int:
    args = build_export_hats_parser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver = load_catalogues(args.config_file, console)
    if resolver is None:
        return EXIT_USAGE

    def body() -> int:
        from ..hats_export import export_hats  # noqa: PLC0415 - keeps --help light

        source = resolver.resolve_source(args.source)
        progress = Progress(f"Exporting {args.source}", enabled=console.enabled)
        with progress:
            stats = export_hats(
                source,
                args.output,
                columns=split_csv(args.columns) or None,
                keep_healpix29=bool(args.keep_healpix29),
                overwrite=bool(args.overwrite),
            )
        console.info(
            f"Wrote {stats['rows']} rows x {len(stats['columns'])} columns to {args.output} "
            f"({stats['partitions']} partition(s))."
        )
        return EXIT_OK

    return guarded(resolver, console, body)


def run_qa_hats(argv: Sequence[str]) -> int:
    """``xmatcher qa-hats``: 0 for PASS or WARN, 1 for FAIL, 2 when the check cannot run."""
    parser = build_qa_hats_parser()
    args = parser.parse_args(list(argv))
    column_kinds: dict[str, str] = {}
    for column, kind in args.column_kinds:
        if column in column_kinds:
            parser.error(f"--column-kind names {column!r} twice")
        column_kinds[column] = kind
    thresholds = {
        name: getattr(args, "gaia_" + name)
        for name, *_ in GAIA_CHECKS
        if getattr(args, "gaia_" + name) is not None
    }
    if thresholds and not args.gaia_ref:
        parser.error("the --gaia-* thresholds need --gaia-ref")
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    try:
        from ..hats_qa import GaiaChecks, format_report, qa_hats  # noqa: PLC0415 - light --help

        report = qa_hats(
            args.hats_path,
            args.output_dir,
            id_columns=split_csv(args.id_columns) or None,
            phot_columns=split_csv(args.phot_columns) or None,
            err_columns=split_csv(args.err_columns) or None,
            epoch=args.epoch,
            epoch_column=args.epoch_column,
            epoch_format=args.epoch_format,
            gaia_ref=args.gaia_ref,
            sample_parts=args.sample_parts,
            expect_acl=args.expect_acl,
            ps1_ndet_audit=bool(args.ps1_ndet_audit),
            ra_column=args.ra_column,
            dec_column=args.dec_column,
            column_kinds=column_kinds or None,
            gaia_checks=GaiaChecks(**thresholds) if thresholds else None,
        )
    except (CrossMatchError, OSError, ValueError) as exc:
        console.error(f"Error: {exc}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        console.error("Interrupted.")
        return EXIT_INTERRUPTED

    if args.as_json:
        print(json.dumps(report, indent=2, default=str))
    else:
        console.info(format_report(report))
        if args.output_dir:
            console.info(f"Full report: {args.output_dir}/QA_REPORT.md and qa_report.json")
    return EXIT_FAILURE if report["overall_verdict"] == "FAIL" else EXIT_OK


def run_qa_match(argv: Sequence[str]) -> int:
    """``xmatcher qa-match``: 0 for PASS or WARN, 1 for FAIL, 2 when the check cannot run."""
    args = build_qa_match_parser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    from ..match_qa import summarize_match  # noqa: PLC0415 - keeps --help light

    try:
        summary = summarize_match(args.result, radius_arcsec=args.radius_arcsec)
    except (CrossMatchError, OSError) as exc:
        console.error(f"Error: {exc}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        console.error("Interrupted.")
        return EXIT_INTERRUPTED
    if args.as_json:
        # JSON has no NaN: a statistic of separations that are not finite is null.
        finite = {
            key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in summary.items()
        }
        print(json.dumps(finite, indent=2, allow_nan=False))
    else:
        console.header(f"{args.result}: {summary['status']}")
        for key, value in summary.items():
            if key in ("checks", "status"):
                continue
            shown = f"{value:.4g}" if isinstance(value, float) else value
            console.info(f"  {key}: {shown}")
        for item in summary["checks"]:
            console.info(f"  [{item['status']}] {item['check']}: {item['detail']}")
    return EXIT_FAILURE if summary["status"] == "FAIL" else EXIT_OK


def run_convert(argv: Sequence[str]) -> int:
    parser = build_convert_parser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))

    def body() -> int:
        from ..convert import convert  # noqa: PLC0415 - keeps --help light

        hdu: int | str | None = args.hdu
        if isinstance(hdu, str) and hdu.isdigit():
            hdu = int(hdu)
        report = convert(
            args.source,
            args.output,
            columns=split_csv(args.columns) or None,
            hdu=hdu,
            ra_column=args.ra_column,
            dec_column=args.dec_column,
            hats_split_rows=int(args.hats_split_rows),
            hats_max_order=int(args.hats_max_order),
            keep_healpix29=bool(args.keep_healpix29),
            batch_rows=int(args.batch_rows),
            overwrite=bool(args.overwrite),
            epoch=args.epoch,
        )
        parts = f", {report.partitions} partition(s)" if report.dst_format == "hats" else ""
        console.info(
            f"Wrote {report.rows} rows x {len(report.columns)} columns "
            f"({report.src_format} -> {report.dst_format}) to {args.output}{parts}."
        )
        return EXIT_OK

    return guarded(None, console, body, reword=lambda message: reword_options(message, parser))
