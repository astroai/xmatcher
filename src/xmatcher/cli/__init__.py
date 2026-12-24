"""The ``xmatcher`` command line: one module per group of subcommands.

:data:`COMMANDS` is the one table of subcommands: dispatch, the top-level
help and the shell completion scripts are generated from it.  ``xmatcher
CAT1 CAT2 ...`` without a command keyword runs ``match``.

Exit statuses: 0 success; 1 the operation failed; 2 usage error (invalid
option, option combination or configuration); 130 interrupted; 141 the reader
of standard output went away.  The check commands (``qa-hats``, ``qa-match``, ``doctor``) exit 1 when the check fails.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from . import catalogues, completion, doctor, hats, match
from .common import EXIT_OK, Command, add_global_options, new_parser, pipe_closed

TAGLINE = (
    "Cross-match two or more astronomical catalogues: local files, HATS\n"
    "directories, or the name of a configured remote catalogue (TAP or\n"
    "CDS XMatch)."
)

TOP_EXAMPLES = """\
Examples:
  xmatcher a.parquet b.csv -r 1.5 -o matches.parquet
  xmatcher match targets.csv gaia --plan
  xmatcher match gaia allwise.csv twomass.csv --union -o master.hats
  xmatcher list
  xmatcher discover noirlab --schema nsc_dr2.object
  eval "$(xmatcher completion bash)"

Exit status: 0 success, 1 failure, 2 usage error, 130 interrupted.
"""


def build_top_parser():
    """The parser behind ``xmatcher --help``: the commands and the global options."""
    width = max(len(name) for name in COMMANDS)
    listing = "".join(
        f"  {name:<{width}}  {command.summary}\n" for name, command in COMMANDS.items()
    )
    parser = new_parser(
        "xmatcher",
        description=(
            f"{TAGLINE}\n\nCommands:\n{listing}\n"
            "Without a command, `xmatcher CAT1 CAT2 ...` runs `match`.\n"
            "Run `xmatcher COMMAND --help` for its options, `--help-all` for everything."
        ),
        epilog=TOP_EXAMPLES,
    )
    add_global_options(parser)
    parser.add_argument(
        "--help-all", action="store_true", help="Show the full help of every command and exit."
    )
    return parser


def build_help_parser():
    parser = new_parser(
        "xmatcher help", description="Show the top-level help, or the help of one command."
    )
    parser.add_argument("command", nargs="?", choices=list(COMMANDS), help="Command to describe.")
    return parser


def run_help(argv: Sequence[str]) -> int:
    """``xmatcher help [COMMAND]``: print the requested help and exit 0."""
    args = build_help_parser().parse_args(list(argv))
    if args.command in (None, "help"):
        build_top_parser().print_help()
    else:
        COMMANDS[args.command].parser().print_help()
    return EXIT_OK


def print_help_all() -> int:
    """``xmatcher --help-all``: the top-level help, then every command's full help."""
    build_top_parser().print_help()
    for name, command in COMMANDS.items():
        print(f"\n{'=' * 78}\n")
        parser = match.build_parser(full=True) if name == "match" else command.parser()
        parser.print_help()
    return EXIT_OK


#: Every subcommand, in help order.
COMMANDS: dict[str, Command] = {
    "match": Command(
        "cross-match catalogues (the default for `xmatcher CAT1 CAT2`)",
        match.build_parser,
        match.run,
        "catalogue",
    ),
    "list": Command(
        "list configured catalogues and their aliases",
        catalogues.build_list_parser,
        catalogues.run_list,
    ),
    "describe": Command(
        "show columns & access info for a catalogue",
        catalogues.build_describe_parser,
        catalogues.run_describe,
        "catalogue",
    ),
    "discover": Command(
        "browse tables and columns on a remote TAP endpoint",
        catalogues.build_discover_parser,
        catalogues.run_discover,
        "endpoint",
    ),
    "search": Command(
        "search every TAP endpoint for tables matching a substring",
        catalogues.build_search_parser,
        catalogues.run_search,
    ),
    "adopt": Command(
        "add a remote table or HATS catalogue to your configuration",
        catalogues.build_adopt_parser,
        catalogues.run_adopt,
        "endpoint",
    ),
    "sync": Command(
        "store a local copy of remote catalogues in the HATS cache",
        catalogues.build_sync_parser,
        catalogues.run_sync,
        "catalogue",
    ),
    "project-hats": Command(
        "write selected columns to a new HATS catalogue",
        hats.build_project_hats_parser,
        hats.run_project_hats,
        "catalogue",
    ),
    "export-hats": Command(
        "write a HATS catalogue to one Parquet or FITS file",
        hats.build_export_hats_parser,
        hats.run_export_hats,
        "catalogue",
    ),
    "qa-hats": Command(
        "run 6-layer bounded-memory QA on a HATS catalogue",
        hats.build_qa_hats_parser,
        hats.run_qa_hats,
        "file",
    ),
    "qa-match": Command(
        "summarise and check a pairwise match result",
        hats.build_qa_match_parser,
        hats.run_qa_match,
        "file",
    ),
    "convert": Command(
        "convert between FITS, Parquet, HATS and CSV (any direction)",
        hats.build_convert_parser,
        hats.run_convert,
        "file",
    ),
    "completion": Command(
        "emit a shell tab-completion script (bash | zsh | fish)",
        completion.build_parser,
        completion.run,
        "shell",
    ),
    "doctor": Command(
        "report drift between your xmatcher.yaml and the bundled baseline",
        doctor.build_parser,
        doctor.run,
    ),
    "help": Command(
        "show the help of xmatcher or of one command", build_help_parser, run_help, "command"
    ),
}


def split_subcommand(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """Locate the subcommand keyword in ``argv`` and split it off.

    Flag tokens before the keyword are kept (``xmatcher -v list`` gives
    ``("list", ["-v"])``).  The first positional token decides: a command
    keyword, or ``(None, argv)`` so the caller runs ``match``.
    """
    skip_value = False
    for i, tok in enumerate(argv):
        if skip_value:
            skip_value = False
            continue
        if tok == "--config":
            skip_value = True
            continue
        if tok == "--":
            return None, list(argv)
        if tok.startswith("-"):
            continue
        if tok in COMMANDS:
            return tok, list(argv[:i]) + list(argv[i + 1 :])
        return None, list(argv)
    return None, list(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``xmatcher`` console script and ``python -m xmatcher``.

    ``xmatcher`` and ``xmatcher --help`` print the commands; ``xmatcher
    --help-all`` every command's full help; ``xmatcher COMMAND ...`` runs the
    :data:`COMMANDS` entry; anything else runs ``match`` (``xmatcher CAT1
    CAT2``).
    """
    try:
        status = _run(list(argv) if argv is not None else sys.argv[1:])
        sys.stdout.flush()
    except BrokenPipeError:
        return pipe_closed()
    return status


def _run(argv_list: list[str]) -> int:
    if not argv_list:
        build_top_parser().print_help()
        return EXIT_OK
    cmd, remaining = split_subcommand(argv_list)
    if cmd is None:
        positional = any(not tok.startswith("-") for tok in argv_list)
        if not positional and "--help-all" in argv_list:
            return print_help_all()
        if not positional and any(tok in ("-h", "--help") for tok in argv_list):
            build_top_parser().parse_args(argv_list)  # prints the help, exits 0
        return match.run(argv_list, bare=True)
    return COMMANDS[cmd].run(remaining)


__all__ = ["COMMANDS", "main", "split_subcommand"]
