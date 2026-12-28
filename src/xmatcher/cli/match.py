"""``xmatcher match``: cross-match two or more catalogues (the default command).

Per-catalogue settings use one syntax for any number of catalogues,
``--KEY-N VALUE``, which is the Python keyword ``KEY_N`` with dashes:
``--ra-column-3 RAdeg`` is ``ra_column_3="RAdeg"``.  These flags are read from
the command line before argparse sees it (argparse cannot declare a flag for
every catalogue number); :data:`CATALOGUE_OPTIONS` lists the keys.
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exceptions import InputError, OptionError, UnknownCatalogueError
from ..options import KEEP_ROWS, MATCH_METHODS, MATCHES, SIDE_SOURCE_OPTIONS
from .common import (
    EXIT_FAILURE,
    EXIT_OK,
    EXIT_USAGE,
    Console,
    HelpFormatter,
    Progress,
    add_global_options,
    bounded_float,
    finite_float,
    guarded,
    load_crossmatch,
    make_console,
    new_parser,
    non_negative_float,
    non_negative_int,
    positive_int,
    reword_options,
    setup_logging,
    split_csv,
)

if TYPE_CHECKING:
    import polars as pl

    from ..crossmatch import CrossMatch

#: The per-catalogue settings, ``--KEY-N VALUE`` on the command line and
#: ``KEY_N`` in Python, with the argparse type of the value.  ``columns`` is
#: the column selection; ``lr_magnitude_column`` is a secondary catalogue's
#: magnitude for ``--match-method likelihood-ratio``.
CATALOGUE_OPTIONS: dict[str, Callable[[str], object]] = {
    **{name: cast for name, cast in SIDE_SOURCE_OPTIONS.items() if cast is not None},
    "epoch": finite_float,
    "default_pos_error_arcsec": non_negative_float,
    "columns": str,
    "lr_magnitude_column": str,
}

_CATALOGUE_FLAG_RE = re.compile(r"^--(?P<key>[a-z][a-z0-9-]*?)-(?P<n>[1-9][0-9]*)$")


_DESCRIPTION = """\
Cross-match two or more catalogues.

Inputs may be local Parquet/CSV/TSV/FITS files, HATS directories,
configured catalogue names/aliases, or explicit identifiers:
vizier:<id>, tap:<endpoint>/<table>, or hats:<url>.
The default matches positions within 1 arcsecond. Coordinate columns
are inferred from the inputs when possible."""

_EXAMPLES = """\
Examples:
  xmatcher match a.parquet b.csv -r 1.5 -o matches.parquet
  xmatcher match targets.fits gaia --matches best --keep-rows all-from-1 -o out.parquet
  xmatcher match a.csv b.csv c.csv --ra-column-3 RAdeg --dec-column-3 DEdeg -o abc.parquet
  xmatcher match targets.csv gaia --plan
"""

_EXAMPLES_ALL = """\
Examples:
  # Two local files, default radius (1 arcsec)
  xmatcher match a.parquet b.csv

  # Keep every target and attach its best Gaia counterpart, if available
  xmatcher match targets.fits gaia --radius-arcsec 1.0 \\
      --matches best --keep-rows all-from-1 -o targets_with_gaia.parquet

  # Match using each source's positional uncertainties
  xmatcher match xray.fits optical.parquet --match-method scaled-positional-errors \\
      --ra-err-column-1 ra_err --dec-err-column-1 dec_err --pos-err-units-1 arcsec \\
      --ra-err-column-2 e_RAJ2000 --dec-err-column-2 e_DEJ2000 --pos-err-units-2 arcsec

  # Add Bayesian match probabilities using shared photometry and positional uncertainties
  xmatcher match a.parquet b.csv --probabilistic --prior-columns g,r -o m.parquet

  # Match by source identifier
  xmatcher match a.csv b.csv --id-join --id-column-1 source_id --id-column-2 source_id

  # N-way match, union, and Friends-of-Friends
  xmatcher match gaia allwise.csv twomass.csv -r 1.5 -o nway.parquet
  xmatcher match gaia allwise.csv twomass.csv --union -o master.hats
  xmatcher match gaia allwise.csv twomass.csv --fof -o bundles.parquet

  # Explicit catalogue identifiers
  xmatcher match targets.csv vizier:II/349/ps1 -r 1.0
  xmatcher match targets.csv tap:noirlab/nsc_dr2.object \\
      --cone-ra-deg 150.1 --cone-dec-deg 2.2 --cone-radius-deg 0.1

  # Check what a match would read and write, then run it with a JSON summary
  xmatcher match targets.csv gaia -o out.parquet --plan
  xmatcher match targets.csv gaia -o out.parquet --summary-json run.json --no-clobber
"""

_CATALOGUE_OPTIONS_BRIEF = """\
Set a column or property of catalogue N (1, 2, 3, ...) with --KEY-N VALUE,
e.g. --ra-column-1 RA --id-column-2 objid --epoch-3 2000.0.
Run 'xmatcher match --help-all' for every KEY."""


def _catalogue_options_full() -> str:
    keys = ", ".join(key.replace("_", "-") for key in CATALOGUE_OPTIONS)
    import textwrap  # noqa: PLC0415 - help text only

    return (
        "Set a column or property of catalogue N (1, 2, 3, ...) with --KEY-N VALUE,\n"
        "the Python keyword KEY_N with dashes (--ra-column-3 is ra_column_3). KEY:\n"
        + textwrap.fill(keys, width=76, initial_indent="  ", subsequent_indent="  ")
        + "\n--columns-N selects the columns read from catalogue N (not from a HATS input).\n"
        "epoch-unit is jyear, jd or mjd; observer is barycentric or earth.\n"
        "Example: --ra-err-column-1 ra_err --pos-err-units-1 mas"
    )


def catalogue_option(flag: str) -> tuple[str, int] | None:
    """``(KEY, N)`` when ``flag`` is a per-catalogue flag ``--KEY-N``, else ``None``."""
    match = _CATALOGUE_FLAG_RE.match(flag)
    if match is None:
        return None
    key = match["key"].replace("-", "_")
    if key not in CATALOGUE_OPTIONS:
        return None
    return key, int(match["n"])


def split_catalogue_options(
    argv: Sequence[str], parser: argparse.ArgumentParser
) -> tuple[list[str], dict[tuple[str, int], object]]:
    """Take the ``--KEY-N VALUE`` flags out of ``argv``.

    Returns the remaining arguments for argparse and ``{(KEY, N): value}``.
    A flag without a value or with an invalid one is a usage error.
    """
    rest: list[str] = []
    options: dict[tuple[str, int], object] = {}
    known = parser._option_string_actions
    tokens = list(argv)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "--":
            rest.extend(tokens[i:])
            break
        flag, eq, inline = token.partition("=")
        found = catalogue_option(flag) if flag.startswith("--") else None
        if found is None:
            if flag not in known and flag.startswith("--") and catalogue_option(f"{flag}-1"):
                parser.error(f"{flag} needs the number of its catalogue: {flag}-1, {flag}-2, ...")
            rest.append(token)
            i += 1
            continue
        if eq:
            raw = inline
            i += 1
        elif i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            raw = tokens[i + 1]
            i += 2
        else:
            parser.error(f"argument {flag}: expected one argument")
        try:
            options[found] = CATALOGUE_OPTIONS[found[0]](raw)
        except argparse.ArgumentTypeError as exc:
            parser.error(f"argument {flag}: {exc}")
    return rest, options


def _extra_distance_cols(raw: str) -> dict[str, float]:
    """Argparse type for ``--extra-distance-columns``: ``COLUMN[:WEIGHT],...``."""
    result: dict[str, float] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        column, sep, weight = pair.partition(":")
        if not sep:
            result[pair] = 1.0
            continue
        try:
            result[column.strip()] = float(weight.strip())
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid weight in {pair!r}") from None
    return result


class _HelpAllAction(argparse.Action):
    """``--help-all``: print the help with every option and exit."""

    def __init__(
        self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=None
    ):
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        build_parser(full=True).print_help()
        parser.exit()


def build_parser(full: bool = False) -> argparse.ArgumentParser:
    """The ``match`` parser; ``full`` shows every option in ``--help``.

    The concise help (``full=False``) lists the common options; the others
    are accepted the same way and shown by ``--help-all``.
    """
    parser = new_parser(
        "xmatcher match",
        usage="%(prog)s CATALOGUE1 CATALOGUE2 [CATALOGUE ...] [options]",
        description=_DESCRIPTION if full else _DESCRIPTION.split("\n\n")[0],
        formatter_class=HelpFormatter,
        epilog=_EXAMPLES_ALL if full else _EXAMPLES,
    )

    def more(text: str) -> str:
        """Help shown by ``--help-all`` only."""
        return text if full else argparse.SUPPRESS

    def brief(short: str, long: str) -> str:
        """``short`` in the concise help, ``long`` with ``--help-all``."""
        return long if full else short

    parser.add_argument(
        "catalogues",
        nargs="*",
        help="Two or more files, HATS directories, catalogue names or identifiers.",
    )

    g_match = parser.add_argument_group("Matching")
    g_out = parser.add_argument_group("Output")
    parser.add_argument_group(
        "Catalogue options",
        description=_catalogue_options_full() if full else _CATALOGUE_OPTIONS_BRIEF,
    )
    g_reg = parser.add_argument_group("Remote cone search")
    g_pm = parser.add_argument_group("Proper motion and coordinate epoch")
    g_prob = parser.add_argument_group("Bayesian match probabilities")
    g_msm = parser.add_argument_group("Photometry and likelihood ratios")
    g_engine = parser.add_argument_group("Execution engine")
    g_storage = parser.add_argument_group("HATS output and local memory")
    g_ray = parser.add_argument_group("Distributed HATS matching")
    g_run = parser.add_argument_group("Run control")

    g_match.add_argument(
        "-r",
        "--radius-arcsec",
        metavar="ARCSEC",
        type=bounded_float(0.0, 648_000.0, low_open=True),
        default=1.0,
        help="Maximum angular separation between counterparts, in arcseconds.",
    )
    g_match.add_argument(
        "--match-method",
        choices=MATCH_METHODS,
        default="angular-separation",
        metavar="METHOD",
        help=brief(
            "angular-separation, scaled-positional-errors, error-ellipse, "
            "likelihood-ratio, ml, xgb, auf or macauff.",
            "Criterion for accepting and ranking counterparts. Positional methods: "
            "angular-separation, scaled-positional-errors, error-ellipse. "
            "Other methods: likelihood-ratio, ml, xgb, auf, macauff.",
        ),
    )
    g_match.add_argument(
        "--matches",
        choices=MATCHES,
        help=brief(
            "Pairs kept per source: best (default), all, unique (one-to-one) or mutual.",
            "Keep the best-ranked eligible match per source of catalogue 1 (best), all "
            "eligible matches (all), a one-to-one assignment, best-ranked pairs first, in "
            "which each source of either catalogue appears at most once (unique), or only "
            "the pairs that are the best match of both their sources (mutual, STILTS "
            "find=best). Default: best for pair matching; ray-union enumerates combinations.",
        ),
    )
    g_match.add_argument(
        "--id-join",
        action="store_true",
        help="Match rows with equal identifiers (--id-column-1, --id-column-2).",
    )
    g_match.add_argument(
        "--max-normalized-offset",
        type=bounded_float(0.0, math.inf, low_open=True),
        default=3.0,
        metavar="N",
        help=more(
            "Dimensionless threshold N. Scaled positional errors limit separation to N times "
            "the sum of the radial positional errors. Error ellipses limit Mahalanobis "
            "distance to N."
        ),
    )
    g_match.add_argument(
        "--post-match-filter",
        metavar="SQL",
        help=more(
            "Apply a SQL condition to selected matches. A rejected best match leaves the "
            "source without a retained counterpart."
        ),
    )
    g_match.add_argument(
        "--extra-distance-columns",
        type=_extra_distance_cols,
        default={},
        metavar="COLUMN:WEIGHT,...",
        help=more(
            "Rank eligible pairs using sky position and weighted column differences "
            "(e.g. g:0.5,bp_rp:0.3)."
        ),
    )

    g_out.add_argument(
        "-o",
        "--output",
        dest="output_file",
        metavar="FILE",
        help=brief(
            "Output .parquet/.csv/.fits/.hats (default: CSV on stdout).",
            "Output file (.parquet/.csv/.fits/.hats); an existing file is overwritten "
            "unless --no-clobber. Default: CSV to stdout.",
        ),
    )
    g_out.add_argument(
        "--keep-rows",
        choices=KEEP_ROWS,
        metavar="ROWS",
        help=brief(
            "matched (default), all-sources, all-from-1, all-from-2, unmatched-1 or unmatched-2.",
            "Retain matched rows, all-sources, all-from-1, all-from-2, unmatched-1 or "
            "unmatched-2 after match selection. Default: matched, or all-sources with --union.",
        ),
    )
    g_out.add_argument(
        "--union",
        dest="union_match",
        action="store_true",
        help=brief(
            "Keep the unmatched sources of every input.",
            "Build a catalogue that includes unmatched sources from all inputs.",
        ),
    )
    g_out.add_argument(
        "--fof",
        dest="fof_match",
        action="store_true",
        help=brief(
            "Group sources linked by chains of matches (Friends-of-Friends).",
            "Group sources linked by chains of matches (Friends-of-Friends). "
            "Keep groups that contain a source from catalogue 1.",
        ),
    )
    g_out.add_argument(
        "--nway",
        dest="nway_match",
        action="store_true",
        help=brief(
            "Bayesian N-way association of catalogue 1's sources.",
            "Bayesian N-way association: one row per counterpart hypothesis of each "
            "catalogue-1 source, with p_match, log_lr, p_any and nway_best.",
        ),
    )
    g_out.add_argument(
        "--diagnostics",
        action="store_true",
        help=more(
            "Add each pair's ambiguity columns over every admitted candidate: n_within, "
            "second_sep_arcsec, shared_right_count and chance_match_prob. Two-catalogue, "
            "in-memory engines only."
        ),
    )

    g_reg.add_argument(
        "--cone-ra-deg",
        type=bounded_float(-math.inf, math.inf),
        metavar="DEG",
        help="Right ascension of the remote search centre, in degrees.",
    )
    g_reg.add_argument(
        "--cone-dec-deg",
        type=bounded_float(-90.0, 90.0),
        metavar="DEG",
        help="Declination of the remote search centre, in degrees.",
    )
    g_reg.add_argument(
        "--cone-radius-deg",
        type=bounded_float(0.0, 180.0, low_open=True),
        metavar="DEG",
        help=brief(
            "Radius of the remote search region, in degrees (with the two above).",
            "Angular radius of the remote search region, in degrees. "
            "Supply --cone-ra-deg and --cone-dec-deg together with this option.",
        ),
    )
    g_reg.add_argument(
        "--endpoint",
        help=more(
            "TAP endpoint for ad-hoc table ids, as a configured archive name "
            "(vizier, noirlab, gaia, cadc, ...) or a TAP URL."
        ),
    )

    g_pm.add_argument(
        "--target-epoch",
        type=bounded_float(-math.inf, math.inf),
        metavar="JYEAR",
        help=brief(
            "Propagate positions with proper motions to this epoch (e.g. 2016.0).",
            "Propagate positions with available motion measurements to this Julian-year "
            "epoch (e.g. 2016.0).",
        ),
    )
    g_pm.add_argument(
        "--require-motion",
        action="store_true",
        help=more(
            "Fail when a row cannot be moved to --target-epoch (no proper motion or no "
            "epoch). By default it keeps its catalogue position, with a warning."
        ),
    )
    g_pm.add_argument(
        "--pairwise-epochs",
        action="store_true",
        help=more(
            "Match each pair at the epoch of its row in the catalogue without proper "
            "motions (e.g. 2MASS jdate), adding the annual parallax for a catalogue observed "
            "from the Earth. Instead of --target-epoch; matcher sky only."
        ),
    )
    g_pm.add_argument(
        "--pm-prior",
        action="store_true",
        help=more(
            "Inflate errors for sources lacking proper motions (Wilson 2023). "
            "Requires --target-epoch."
        ),
    )
    g_pm.add_argument(
        "--pm-prior-magnitude-column",
        help=more("Magnitude column for refining the PM drift dispersion estimate."),
    )

    g_prob.add_argument(
        "--probabilistic",
        action="store_true",
        help=more(
            "Add a Bayesian match probability (p_match) to the selected pairs. "
            "Both catalogues need positional uncertainties. Add --prior-columns for photometry."
        ),
    )
    g_prob.add_argument(
        "--prior-columns",
        type=split_csv,
        default=[],
        help=more(
            "Shared photometry columns used to estimate the Bayesian match probability (e.g. g,r)."
        ),
    )

    g_msm.add_argument(
        "--lr-magnitude-column",
        metavar="COLUMN",
        help=more(
            "Magnitude column of every secondary catalogue for likelihood-ratio matching "
            "and --nway; --lr-magnitude-column-N COLUMN sets catalogue N's."
        ),
    )
    g_msm.add_argument(
        "--lr-primary-magnitude-column",
        metavar="COLUMN",
        help=more(
            "Use comparison magnitude minus primary magnitude as the likelihood-ratio "
            "photometric term (e.g. supply G for W1 - G)."
        ),
    )
    g_msm.add_argument(
        "--lr-counterpart-fraction",
        type=bounded_float(0.0, 1.0),
        default=None,
        metavar="FRACTION",
        help=more(
            "Fraction of primary sources that have a counterpart in a comparison "
            "catalogue (0-1). Default: fitted to the data."
        ),
    )
    g_msm.add_argument(
        "--ml-color-columns",
        type=split_csv,
        default=[],
        help=more("Comma-separated photometric features for ml/xgb (required by both)."),
    )
    g_msm.add_argument(
        "--ml-model-path",
        help=more("Path to save/load a pre-trained Random Forest model (joblib)."),
    )
    g_msm.add_argument(
        "--xgb-model-path",
        help=more("Path to save/load a pre-trained XGBoost model (joblib)."),
    )
    g_msm.add_argument(
        "--macauff-magnitude-columns",
        type=split_csv,
        default=[],
        metavar="COLUMNS",
        help=more(
            "Shared magnitude columns for macauff photometric likelihoods (comma-separated). "
            "The default scatter is 0.1 mag when magnitude errors are unavailable."
        ),
    )

    g_engine.add_argument(
        "--engine",
        choices=["auto", "stilts", "astropy", "fast", "torchsky", "ray", "ray-union", "ray-anchor"],
        default="auto",
        metavar="ENGINE",
        help=brief(
            "auto, fast, stilts, astropy, torchsky, ray, ray-union or ray-anchor.",
            "auto: the in-memory engine (fast); fast: in-memory spherical search; "
            "stilts/astropy: use their spherical matchers; "
            "torchsky: direct sky or scaled-error search; "
            "ray: distribute pair matching; ray-union: keep sources across all inputs; "
            "ray-anchor: one output row per source in the first catalogue, with the best "
            "counterpart from each later catalogue.",
        ),
    )
    g_storage.add_argument(
        "--hats-split-rows",
        metavar="ROWS",
        type=positive_int,
        default=100_000,
        help=more("Subdivide a HEALPix cell above this row count when writing HATS."),
    )
    g_storage.add_argument(
        "--memory-budget-bytes",
        type=positive_int,
        help=more(
            "Memory budget in bytes for matching two local CSV or Parquet catalogues. "
            "Above this size, matching uses temporary files."
        ),
    )
    g_storage.add_argument(
        "--scratch-dir",
        help=more("Parent directory for temporary files used during memory-limited matching."),
    )
    g_storage.add_argument(
        "--partition-order",
        default="auto",
        help=more("Sky partition order for memory-limited matching (0-12 or 'auto')."),
    )

    g_ray.add_argument(
        "--no-sync",
        action="store_true",
        help=more(
            "Skip auto-mirroring of remote inputs; require cached HATS copies. Local files are "
            "still converted to HATS."
        ),
    )
    g_ray.add_argument(
        "--force-sync",
        action="store_true",
        help=more("Mirror the remote inputs again, whatever the cache holds."),
    )
    g_ray.add_argument(
        "--sync-workers",
        type=positive_int,
        metavar="COUNT",
        help=more("Parallel downloads while mirroring (default 8)."),
    )
    g_ray.add_argument(
        "--rate-limit-rps",
        type=non_negative_float,
        help=more("Requests/sec rate limit for mirroring remote catalogues (default 1.0)."),
    )
    g_ray.add_argument(
        "--cache-root",
        help=more(
            "Writable cache for mirrored HATS catalogues. Default: $XMATCHER_CACHE_ROOT, "
            "then cache.root in the configuration, then ~/.cache/xmatcher."
        ),
    )
    g_ray.add_argument(
        "--task-rows",
        type=positive_int,
        help=more("Target rows per Ray chunk task (default 2,000,000)."),
    )
    g_ray.add_argument(
        "--max-combinations-per-source",
        metavar="COUNT",
        type=positive_int,
        help=more("Maximum counterpart combinations per source with ray-union (default 10,000)."),
    )
    g_ray.add_argument(
        "--chunk-memory-gib",
        type=bounded_float(0.0, math.inf, low_open=True),
        help=more(
            "Largest estimated task memory in GiB: input pools and one output block, "
            "from the column types (default 8.0)."
        ),
    )
    g_ray.add_argument(
        "--anchor-id-name",
        default="source_id",
        help=more(
            "Output name for the anchor catalogue's ID column. "
            "Used by engine=ray-anchor, e.g. to rename Gaia's VizieR 'Source' column."
        ),
    )
    g_ray.add_argument(
        "--anchor-partitions",
        metavar="ORDER/PIX[,ORDER/PIX...]",
        help=more(
            "With ray-anchor, process only these HEALPix partitions of the first catalogue "
            "(e.g. 2/69,6/42837). The output records the selection."
        ),
    )
    g_ray.add_argument(
        "--read-threads",
        type=positive_int,
        help=more("engine=ray-anchor: partition files read concurrently per task (default 8)."),
    )
    g_ray.add_argument(
        "--task-memory-scale",
        type=non_negative_float,
        help=more(
            "engine=ray-union and ray-anchor: reserve this multiple of each task's estimated peak "
            "memory as Ray memory (default 1.0; 0 schedules by CPU only)."
        ),
    )
    g_ray.add_argument(
        "--retries",
        type=non_negative_int,
        default=0,
        help=more(
            "Driver-level retries for the distributed union: on failure, re-run "
            "the same request after a backoff (mirror gaps refill incrementally, "
            "finished chunks are skipped)."
        ),
    )
    g_ray.add_argument(
        "--fresh-after",
        type=non_negative_float,
        help=more(
            "Skip the mirror change-probe for copies fully synced within this many "
            "days (default: always probe)."
        ),
    )
    g_ray.add_argument(
        "--min-free-gib",
        metavar="GIB",
        type=non_negative_float,
        help=more(
            "Fail fast when the cache root or output filesystem has less free space "
            "than this many GiB (default 10.0; env XMATCHER_MIN_FREE_GIB overrides)."
        ),
    )

    g_run.add_argument(
        "--plan",
        action="store_true",
        help=brief(
            "Print what the match would read and write; match nothing.",
            "Resolve the inputs and print what the match would read and write (sources, "
            "route, columns, rows, size, output schema); match nothing.",
        ),
    )
    g_run.add_argument(
        "--summary-json",
        metavar="FILE",
        help=brief(
            "Write a JSON summary of the run (or of the --plan) to FILE ('-': stdout).",
            "Write a JSON summary of the run (or of the --plan) to FILE; '-' writes it to "
            "standard output, with -o or --plan.",
        ),
    )
    g_run.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Print no progress and no summary line.",
    )
    g_run.add_argument(
        "--no-clobber",
        action="store_true",
        help="Refuse to replace an existing output (exit 1).",
    )
    g_run.add_argument(
        "--help-all",
        action=_HelpAllAction,
        help="Show every option and exit.",
    )

    add_global_options(parser)
    return parser


def as_options(message: str) -> str:
    """``message`` from the library with its keywords written as command-line options.

    ``ra_column_2='RA'`` becomes ``--ra-column-2 RA``, and ``ra_column``, for a
    catalogue the message names, ``--ra-column-N``.
    """
    return reword_options(message, build_parser(), numbered=CATALOGUE_OPTIONS)


def resolve_output_path(output_file: str | None) -> str | None:
    """Apply ``XMATCHER_OUTPUT_ROOT`` to bare output filenames."""
    if not output_file:
        return output_file
    from ..storage import default_output_root  # noqa: PLC0415 - keeps --help light

    out_root = default_output_root()
    if (
        not out_root
        or os.path.isabs(output_file)
        or "/" in output_file
        or output_file.startswith("~")
    ):
        return output_file
    return os.path.join(out_root, output_file)


def operation(args: argparse.Namespace) -> str:
    """The ``CrossMatch`` method the request runs."""
    if args.fof_match:
        return "fof_match"
    if args.nway_match:
        return "nway_match"
    if args.union_match:
        return "union_match"
    return "crossmatch" if len(args.catalogues) == 2 else "crossmatch_multi"


#: What ``match`` itself reads; every other option is a keyword of the match method.
_COMMAND_OPTIONS = frozenset(
    {
        "catalogues",
        "config_file",
        "fof_match",
        "no_clobber",
        "no_color",
        "nway_match",
        "output_file",
        "plan",
        "quiet",
        "summary_json",
        "union_match",
        "verbose",
    }
)


def build_params(
    args: argparse.Namespace, catalogue_options: dict[tuple[str, int], object]
) -> dict[str, Any]:
    """The keyword arguments of the match method: the options given or with a default."""
    params = {
        name: value
        for name, value in vars(args).items()
        if name not in _COMMAND_OPTIONS and value is not None
    }
    params.update({f"{key}_{n}": value for (key, n), value in catalogue_options.items()})
    return params


def run_match(
    cm: CrossMatch,
    catalogues: Sequence[str],
    op: str,
    params: dict[str, Any],
    *,
    output_file: str | None,
    progress_cb: Callable[[str], None] | None = None,
) -> pl.DataFrame | None:
    """Run the ``op`` match method of ``cm`` on ``catalogues`` with ``params``."""
    inputs = list(catalogues) if op == "crossmatch" else [list(catalogues)]
    return getattr(cm, op)(*inputs, output_file=output_file, progress_cb=progress_cb, **params)


class _WarningLog(logging.Handler):
    """Collects the warnings the library logs during a run."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _output_frame(output_file: str) -> pl.LazyFrame | None:
    """The written output, read lazily (``None`` when it is not a local file or tree)."""
    from .. import io_utils  # noqa: PLC0415 - keeps --help light

    path = io_utils.output_path(output_file)
    if path.is_dir() and io_utils.is_hats_dir(path):
        from ..hats_export import scan_hats  # noqa: PLC0415

        return scan_hats(path)
    if path.is_file():
        return io_utils.scan_frame(path)
    return None


def _print_csv(frame: pl.DataFrame) -> None:
    """Write ``frame`` to standard output as CSV.

    In blocks through Python: polars reports a closed pipe as a plain
    ``OSError``, which cannot be told from a failed write.
    """
    from ..convert import format_problem  # noqa: PLC0415 - keeps --help light

    problem = format_problem("csv", frame.head(0).to_arrow().schema)
    if problem is not None:
        raise InputError(problem)
    sys.stdout.write(frame.head(0).write_csv())
    for block in frame.iter_slices(50_000):
        sys.stdout.write(block.write_csv(include_header=False))


def _output_exists(output_file: str) -> bool:
    """Whether a file, a tree or a VOSpace node stands at ``output_file``."""
    if not output_file.startswith("vos:"):
        from ..io_utils import output_path  # noqa: PLC0415 - keeps --help light

        return output_path(output_file).exists()
    from ..storage import open_storage  # noqa: PLC0415 - keeps --help light

    root, _, name = output_file.rstrip("/").rpartition("/")
    return open_storage(root).exists(name)


def _output_rows(output_file: str) -> int | None:
    """The rows of the written output (``None`` when it is not a local file or tree)."""
    from ..io_utils import count_rows, output_path  # noqa: PLC0415 - keeps --help light

    path = output_path(output_file)
    return count_rows(path) if path.exists() else None


def run_summary(
    result: pl.DataFrame | None,
    args: argparse.Namespace,
    op: str,
    *,
    wall_seconds: float,
    warnings: list[str],
) -> dict[str, Any]:
    """The ``--summary-json`` record of a finished run."""
    from ..match_qa import summarize_match  # noqa: PLC0415 - keeps --help light

    frame: pl.DataFrame | pl.LazyFrame | None = result
    if args.output_file:
        frame = _output_frame(args.output_file)
    stats: dict[str, Any] = {"rows": None, "pairs": None, "matched_fraction": None}
    # An id join, FoF bundles and N-way hypotheses have no separation; a column
    # of that name there comes from the match that made an input.
    if frame is None:
        pass
    elif args.id_join or op in ("fof_match", "nway_match"):
        stats["rows"] = _output_rows(args.output_file) if args.output_file else result.height
    else:
        try:
            qa = summarize_match(frame, radius_arcsec=args.radius_arcsec)
        except InputError:  # three or more catalogues have one separation each
            stats["rows"] = _output_rows(args.output_file) if args.output_file else result.height
        else:
            stats.update(qa)
            stats["qa_status"] = stats.pop("status")
    return {
        "status": "ok",
        "operation": op,
        "inputs": list(args.catalogues),
        "engine": args.engine,
        "output": args.output_file,
        **stats,
        "wall_seconds": round(wall_seconds, 3),
        "warnings": warnings,
    }


def write_json(record: dict[str, Any], target: str) -> None:
    """Write ``record`` as JSON to ``target`` (``-``: standard output)."""
    text = json.dumps(record, indent=2, default=str) + "\n"
    if target == "-":
        sys.stdout.write(text)
        return
    Path(target).expanduser().write_text(text)


def _execute(
    args: argparse.Namespace,
    catalogue_options: dict[tuple[str, int], object],
    cm: CrossMatch,
    console: Console,
) -> int:
    op = operation(args)
    params = build_params(args, catalogue_options)
    if args.plan:
        from .plan import build_plan, print_plan  # noqa: PLC0415

        plan = build_plan(cm, args.catalogues, op, params, output_file=args.output_file)
        if args.no_clobber and plan["output"] and plan["output"]["exists"]:
            plan["warnings"].append(f"{args.output_file} exists: --no-clobber refuses it")
        if args.summary_json:
            write_json(plan, args.summary_json)
        if args.summary_json != "-":
            print_plan(plan, console)
        return EXIT_OK

    if args.no_clobber and args.output_file and _output_exists(args.output_file):
        console.error(f"Error: {args.output_file} exists; --no-clobber refuses to replace it.")
        return EXIT_FAILURE

    n = len(args.catalogues)
    progress = Progress(
        f"Cross-matching {n} catalogues", enabled=console.enabled and not args.quiet
    )
    collected = _WarningLog()
    package_logger = logging.getLogger("xmatcher")
    package_logger.addHandler(collected)
    start = time.perf_counter()
    try:
        with progress:
            progress.update("preparing inputs")
            result = run_match(
                cm,
                args.catalogues,
                op,
                params,
                output_file=args.output_file,
                progress_cb=progress.update,
            )
    finally:
        package_logger.removeHandler(collected)
    elapsed = time.perf_counter() - start

    if not args.quiet:
        rows = _output_rows(args.output_file) if args.output_file else result.height
        count = "Matches" if rows is None else f"{rows:,} row{'' if rows == 1 else 's'}"
        target = f" written to {args.output_file}" if args.output_file else ""
        print(f"{count}{target} in {elapsed:.1f} s.", file=sys.stderr)
    if not args.output_file:
        _print_csv(result)
    if args.summary_json:
        summary = run_summary(result, args, op, wall_seconds=elapsed, warnings=collected.messages)
        write_json(summary, args.summary_json)
    return EXIT_OK


def parse_args(
    argv: Sequence[str],
) -> tuple[argparse.Namespace, dict[tuple[str, int], object]]:
    """Parse ``match`` arguments: the options and the ``{(KEY, N): value}`` catalogue options.

    Invalid arguments and combinations exit 2 with a usage message.
    """
    parser = build_parser()
    rest, catalogue_options = split_catalogue_options(argv, parser)
    args = parser.parse_args(rest)
    region = (args.cone_ra_deg, args.cone_dec_deg, args.cone_radius_deg)
    if any(value is not None for value in region) and None in region:
        parser.error("--cone-ra-deg, --cone-dec-deg and --cone-radius-deg must be given together")
    if len(args.catalogues) < 2:
        parser.error(_too_few(args.catalogues))
    n = len(args.catalogues)
    for key, side in catalogue_options:
        if side > n:
            parser.error(
                f"--{key.replace('_', '-')}-{side}: there is no catalogue {side} ({n} given)"
            )
    if args.anchor_partitions and args.engine != "ray-anchor":
        parser.error("--anchor-partitions applies only to --engine ray-anchor")
    outputs = [
        flag for flag in ("--fof", "--union", "--nway") if getattr(args, f"{flag[2:]}_match")
    ]
    if len(outputs) > 1:
        parser.error(f"{' and '.join(outputs)} are different outputs; choose one")
    if args.summary_json and args.summary_json != "-":
        summary = Path(args.summary_json).expanduser().resolve()
        if summary.is_dir() or not summary.parent.is_dir():
            parser.error(
                f"--summary-json {args.summary_json} is not a file in a directory that exists"
            )
        output = resolve_output_path(args.output_file)
        for what, name in (("-o", output), *(("the input", c) for c in args.catalogues)):
            if name and Path(name).expanduser().resolve() == summary:
                parser.error(f"--summary-json would replace {what} {name}")
    if args.summary_json == "-" and not (args.output_file or args.plan):
        parser.error("--summary-json - needs -o or --plan: the matched rows go to standard output")
    return args, catalogue_options


def _command_like(name: str, cutoff: float) -> str | None:
    """The command that ``name``, which is no file, may be a misspelling of."""
    from . import COMMANDS  # noqa: PLC0415 - the table names this module

    if Path(name).expanduser().exists():
        return None
    return next(iter(difflib.get_close_matches(name, COMMANDS, n=1, cutoff=cutoff)), None)


def _too_few(catalogues: Sequence[str]) -> str:
    """Why one name is no match: the command it may be a misspelling of, or the usage."""
    message = "a match needs at least two catalogues: xmatcher CATALOGUE1 CATALOGUE2 [options]"
    command = _command_like(catalogues[0], 0.6) if catalogues else None
    return message + (f" (or did you mean `xmatcher {command}`?)" if command else "")


def run(argv: Sequence[str], *, bare: bool = False) -> int:
    """``xmatcher match``, or ``xmatcher CAT1 CAT2 ...`` when ``bare``."""
    args, catalogue_options = parse_args(argv)
    args.output_file = resolve_output_path(args.output_file)
    setup_logging(args.verbose, reword=as_options)
    console = make_console(no_color=bool(args.no_color))
    cm = load_crossmatch(args.config_file, console)
    if cm is None:
        return EXIT_USAGE

    def execute() -> int:
        try:
            return _execute(args, catalogue_options, cm, console)
        except UnknownCatalogueError as exc:
            command = _command_like(args.catalogues[0], 0.75) if bare else None
            if command is None or exc.source != args.catalogues[0]:
                raise
            raise OptionError(
                f"'{exc.source}' is neither a command nor a catalogue; did you mean "
                f"`xmatcher {command}`?"
            ) from exc

    return guarded(cm.catalogues, console, execute, reword=as_options)
