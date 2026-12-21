"""``xmatcher completion``: bash, zsh and fish completion scripts.

The scripts are generated from the command table (passed in as
``commands``), so the subcommands they complete cannot drift from the
dispatcher.  Catalogue names and TAP endpoints come from the active
``xmatcher.yaml`` at emission time.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ..discovery import get_public_endpoints
from .common import Command, add_global_options, make_console, new_parser, setup_logging

if TYPE_CHECKING:
    from ..resolver import CatalogueResolver

logger = logging.getLogger(__name__)

EXAMPLES = """\
Examples:
  # bash — source directly into the current shell
  eval "$(xmatcher completion bash)"

  # bash — save into the user-level completion directory (loads at login)
  xmatcher completion bash > ~/.local/share/bash-completion/completions/xmatcher

  # zsh — drop into a $fpath directory (e.g. $ZDOTDIR/completions)
  xmatcher completion zsh > "${ZDOTDIR:-$HOME}/.zsh/completions/_xmatcher"

  # fish — standard user-level completion path
  xmatcher completion fish > ~/.config/fish/completions/xmatcher.fish

  # Inspect the script before installing
  xmatcher completion bash | less
"""

# Fallback catalogue / endpoint lists used when the active xmatcher.yaml
# cannot be loaded at completion-emission time.  Kept small so emitted
# shell scripts stay lightweight; users with extensive local configs
# will see their full catalogue set when ``xmatcher completion`` is run
# from that environment, so the fallback is only here to guarantee
# completion never breaks.
FALLBACK_CATALOGUES: tuple[str, ...] = (
    "gaia",
    "gaia_esa",
    "allwise",
    "allwise_noao",
    "twomass",
    "nsc",
    "nsc_noao",
    "ps1",
    "sdss",
    "des",
    "des_noao",
    "vizier",
)
FALLBACK_ENDPOINTS: tuple[str, ...] = (
    "gaia",
    "noirlab",
    "vizier",
    "cadc",
)


def collect_completion_names(
    resolver: CatalogueResolver | None,
) -> tuple[list[str], list[str]]:
    """Return ``(catalogues, endpoints)`` lists for shell-tab completion.

    ``catalogues`` is the union of catalogue names, aliases, and public
    TAP endpoint short-names (so a user can complete any of them when
    typing a positional for ``xmatcher match`` / ``xmatcher describe`` /
    ``xmatcher discover``).  ``endpoints`` is the smaller set of TAP
    endpoint short-names used by ``xmatcher discover`` specifically.

    Falls back to :data:`FALLBACK_CATALOGUES` / :data:`FALLBACK_ENDPOINTS`
    whenever any lookup fails — so the completion subcommand never breaks
    (the worst-case is offering a short static list rather than the user's
    full catalogue set).
    """
    catalogues: set[str] = set(FALLBACK_CATALOGUES)
    endpoints: set[str] = set(FALLBACK_ENDPOINTS)
    if resolver is not None:
        try:
            catalogues.update(resolver.catalogues_config.keys())
            catalogues.update(resolver.aliases_config.keys())
        except Exception as exc:  # noqa: BLE001
            logger.debug("completion: could not enumerate catalogues: %s", exc)
        try:
            for ep_name in get_public_endpoints():
                endpoints.add(ep_name)
                # Public TAP endpoints are also valid positional names
                # for ``xmatcher match`` (e.g. ``xmatcher a.csv gaia``).
                catalogues.add(ep_name)
        except Exception as exc:  # noqa: BLE001
            logger.debug("completion: could not enumerate endpoints: %s", exc)
    return sorted(catalogues), sorted(endpoints)


# These functions generate self-contained POSIX-style shell scripts that
# the user installs via `eval` (bash) or by saving into the appropriate
# completion directory (zsh, fish).  All three accept the same sequences
# (catalogues, endpoints) so the embedded completion list is the user's
# active config, captured at emission time.
#
# Quoting strategy per shell:
#   bash  — wrap each name in single quotes, escape internal ' as '\''.
#            Names with whitespace are stored as separate array entries,
#            preserving round-trip fidelity through `compgen -W`.
#   zsh   — single-quoted array entries; zsh `_describe` handles quoting
#            internally so we don't need shell-side escaping tricks.
#   fish  — single-quoted with `\'` for embedded apostrophes (fish's
#            only escape inside single quotes).


def _bash_quote_array_entry(s: str) -> str:
    """Single-quote-quote a string for inclusion in a bash array literal.

    Replaces internal single-quotes with ``'\\''`` (the standard POSIX
    safe escape sequence: close-quote, escaped-quote, re-open).
    """
    if not s:
        return "''"
    return "'" + s.replace("'", "'\\''") + "'"


def _zsh_quote(s: str) -> str:
    """Quote a string for inclusion in a zsh array literal."""
    if not s:
        return "''"
    return "'" + s.replace("'", "'\\''") + "'"


def _fish_quote(s: str) -> str:
    """Quote a string for inclusion in a fish single-quoted literal.

    Fish uses ``\\'`` (backslash-escaped) for embedded apostrophes inside
    single-quoted strings.
    """
    if not s:
        return "''"
    return "'" + s.replace("'", "\\'") + "'"


def _names_with(commands: Mapping[str, Command], kind: str) -> list[str]:
    """Subcommands whose first positional completes as ``kind``."""
    return [name for name, command in commands.items() if command.completes == kind]


def emit_bash(
    commands: Mapping[str, Command], catalogues: Sequence[str], endpoints: Sequence[str]
) -> str:
    """Return the bash completion-script body."""
    cat_array = "\n".join(f"    {_bash_quote_array_entry(c)}" for c in catalogues)
    ep_array = "\n".join(f"    {_bash_quote_array_entry(c)}" for c in endpoints)
    names = " ".join(commands)
    keywords = "|".join(commands)
    return f"""\
# bash completion for xmatcher — generated by `xmatcher completion bash`.
# Install (current shell only):
#   eval "$(xmatcher completion bash)"
# Install persistently:
#   xmatcher completion bash > ~/.local/share/bash-completion/completions/xmatcher

_xmatcher_catalogues=(
{cat_array}
)
_xmatcher_endpoints=(
{ep_array}
)
_xmatcher_shells=( bash zsh fish )
_xmatcher_subcommands=( {names} )

_xmatcher() {{
    local cur="" words="" cword=0 i subcmd=""
    # Use bash-completion's _init_completion if available, otherwise
    # fall back to raw COMP_WORDS parsing so we never require an extra
    # dependency for tab completion.
    if type _init_completion &>/dev/null; then
        _init_completion 2>/dev/null || {{
            cur="${{COMP_WORDS[COMP_CWORD]}}"
            words=( "${{COMP_WORDS[@]}}" )
            cword=$COMP_CWORD
        }}
    else
        cur="${{COMP_WORDS[COMP_CWORD]}}"
        words=( "${{COMP_WORDS[@]}}" )
        cword=$COMP_CWORD
    fi

    # Skip past leading flag tokens to locate the subcommand keyword.
    for ((i = 1; i < cword; i++)); do
        case "${{words[i]}}" in
            {keywords})
                subcmd="${{words[i]}}"; break ;;
        esac
    done

    # Subcommand keyword position (1st positional, before any subcmd).
    if [[ -z "$subcmd" && "$cur" != -* ]]; then
        COMPREPLY=( $(compgen -W "${{_xmatcher_subcommands[*]}}" -- "$cur") )
        return 0
    fi

    # Completing an option: offer the standard global flag set.
    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W "-h --help -v --verbose --config --no-color --version" -- "$cur") )
        return 0
    fi

    case "$subcmd" in
        {"|".join(_names_with(commands, "catalogue"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_catalogues[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with(commands, "endpoint"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_endpoints[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with(commands, "shell"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_shells[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with(commands, "command"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_subcommands[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with(commands, "file"))})
            COMPREPLY=( $(compgen -f -- "$cur") )
            ;;
    esac
    return 0
}}
complete -F _xmatcher xmatcher
"""


def emit_zsh(
    commands: Mapping[str, Command], catalogues: Sequence[str], endpoints: Sequence[str]
) -> str:
    """Return the zsh completion-script body."""
    cat_array = " ".join(_zsh_quote(c) for c in catalogues)
    ep_array = " ".join(_zsh_quote(c) for c in endpoints)
    described = "\n".join(
        f"    {_zsh_quote(f'{name}:{command.summary}')}" for name, command in commands.items()
    )
    # The literal ``{{``/``}}`` in the script below are escaped because
    # this Python string is an f-string; raw zsh sees single braces.
    return f"""\
#compdef xmatcher
# zsh completion for xmatcher — generated by `xmatcher completion zsh`.
# Install:
#   xmatcher completion zsh > "${{ZDOTDIR:-$HOME}}/.zsh/completions/_xmatcher"

_xmatcher_subcommands=(
{described}
)
_xmatcher_catalogues=( {cat_array} )
_xmatcher_endpoints=( {ep_array} )
_xmatcher_shells=( bash zsh fish )

_xmatcher() {{
    local state
    _arguments -C \\
        '(-h --help)'{{-h,--help}}'[show help and exit]' \\
        '(-v --verbose)'{{-v,--verbose}}'[increase verbosity]' \\
        '--config[custom xmatcher.yaml]:file:_files' \\
        '--no-color[disable ANSI colours]' \\
        '--version[show version and exit]' \\
        '*:: :->rest'
    case $state in
        rest)
            if (( CURRENT == 1 )); then
                _describe 'subcommand' _xmatcher_subcommands
                return
            fi
            case $words[1] in
                {"|".join(_names_with(commands, "catalogue"))})
                    _describe 'catalogue' _xmatcher_catalogues
                    ;;
                {"|".join(_names_with(commands, "endpoint"))})
                    _describe 'endpoint' _xmatcher_endpoints
                    ;;
                {"|".join(_names_with(commands, "shell"))})
                    _describe 'shell' _xmatcher_shells
                    ;;
                {"|".join(_names_with(commands, "command"))})
                    _describe 'subcommand' _xmatcher_subcommands
                    ;;
                {"|".join(_names_with(commands, "file"))})
                    _files
                    ;;
            esac
            ;;
    esac
}}
_xmatcher "$@"
"""


def emit_fish(
    commands: Mapping[str, Command], catalogues: Sequence[str], endpoints: Sequence[str]
) -> str:
    """Return the fish completion-script body."""
    cat_lines = "\n".join(f"set -a _xmatcher_catalogues {_fish_quote(c)}" for c in catalogues)
    ep_lines = "\n".join(f"set -a _xmatcher_endpoints {_fish_quote(c)}" for c in endpoints)
    names = " ".join(commands)
    described = "\n".join(
        f"complete -c xmatcher -f -n 'test (count (commandline -opc)) -eq 1' "
        f"-a {_fish_quote(name)} -d {_fish_quote(command.summary)}"
        for name, command in commands.items()
    )
    return f"""\
# fish completion for xmatcher — generated by `xmatcher completion fish`.
# Install:
#   xmatcher completion fish > ~/.config/fish/completions/xmatcher.fish

function _xmatcher_subcmd
    for token in $argv
        switch $token
            case {names}
                echo $token
                return
        end
    end
end

function _xmatcher_needs_catalogue
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with(commands, "catalogue"))}
end

function _xmatcher_needs_endpoint
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with(commands, "endpoint"))}
end

function _xmatcher_needs_shell
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with(commands, "shell"))}
end

function _xmatcher_needs_command
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with(commands, "command"))}
end

set -l _xmatcher_subcommands {names}

{cat_lines}

{ep_lines}

# Subcommand keyword (1st positional, no subcommand typed yet).
{described}

# Catalogue names for `xmatcher match <TAB>`, `xmatcher describe <TAB>`, …
complete -c xmatcher -f -n '_xmatcher_needs_catalogue (commandline -opc); and test (count (commandline -opc)) -eq 2' -a '$_xmatcher_catalogues'

# Endpoint names for `xmatcher discover <TAB>` and `xmatcher adopt <TAB>`.
complete -c xmatcher -f -n '_xmatcher_needs_endpoint (commandline -opc); and test (count (commandline -opc)) -eq 2' -a '$_xmatcher_endpoints'

# Shell names for `xmatcher completion <TAB>`.
complete -c xmatcher -f -n '_xmatcher_needs_shell (commandline -opc); and test (count (commandline -opc)) -eq 2' -a 'bash zsh fish'

# Command names for `xmatcher help <TAB>`.
complete -c xmatcher -f -n '_xmatcher_needs_command (commandline -opc); and test (count (commandline -opc)) -eq 2' -a '$_xmatcher_subcommands'
"""


EMITTERS = {"bash": emit_bash, "zsh": emit_zsh, "fish": emit_fish}


def build_parser():
    """Parser for ``xmatcher completion``."""
    parser = new_parser(
        "xmatcher completion",
        description=(
            "Emit a shell-completion script for the requested shell.\n\n"
            "Catalogue names and TAP endpoints are resolved from the active\n"
            "xmatcher.yaml at emission time and embedded into the script, so\n"
            "`xmatcher completion` always reflects the user's current config.\n"
            "If the config can't be loaded a small hardcoded list is used\n"
            "so completion is never broken."
        ),
        epilog=EXAMPLES,
    )
    parser.add_argument(
        "shell",
        choices=tuple(EMITTERS),
        help="Shell to emit a completion script for.",
    )
    add_global_options(parser)
    return parser


def run(argv: Sequence[str]) -> int:
    """``xmatcher completion <shell>``: emit a completion script to stdout.

    Catalogue and endpoint names are pulled from the active ``xmatcher.yaml``
    so ``xmatcher match <TAB>``, ``xmatcher describe <TAB>``, and
    ``xmatcher discover <TAB>`` complete against the user's *actual*
    catalogue set.  When the config can't be loaded the emitters fall back
    to a short hardcoded list so completion is never broken.
    """
    from ..resolver import CatalogueResolver  # noqa: PLC0415 - keeps --help light
    from . import COMMANDS  # noqa: PLC0415 - the table imports this module

    args = build_parser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = make_console(no_color=bool(args.no_color))
    resolver: CatalogueResolver | None = None
    try:
        resolver = CatalogueResolver(args.config_file)
    except Exception as exc:  # noqa: BLE001
        console.hint(f"# Couldn't load config ({exc}); using fallback catalogue list.")
    catalogues, endpoints = collect_completion_names(resolver)
    sys.stdout.write(EMITTERS[args.shell](COMMANDS, catalogues, endpoints))
    return 0
