"""Command-line interface for the *xmatcher* cross-match tool.

This module exposes a single entry point, :func:`main`, that powers the
``xmatcher`` console script defined in ``pyproject.toml``.

The CLI is split into:

* :class:`Console` — a tiny ANSI-colour helper that auto-disables for
  non-TTY streams, ``NO_COLOR`` (https://no-color.org/), ``XMATCHER_NO_COLOR``,
  or ``--no-color``.
* One parser builder and one runner per subcommand, registered in the
  :data:`COMMANDS` table.  The table drives dispatch, the top-level help and
  every shell-completion script, so they cannot disagree.
* :func:`main` which dispatches to the requested subcommand, or defaults to
  ``match`` when given positional catalogues directly (``xmatcher cat1 cat2``).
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
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl

    from .crossmatch import CrossMatch
    from .sources import CatalogueSource

import yaml

# Keep this import block free of polars/numpy/astropy: `xmatcher --help` and
# usage errors must not pay for the match stack. Heavy modules are imported
# where a command needs them.
from . import __version__
from .discovery import (
    TapEndpoint,
    archive_name_for_url,
    catalogue_entry_from_schema,
    discover_tables,
    get_public_endpoints,
    get_table_schema,
    resolve_tap_endpoint,
    tap_endpoints,
)
from .exceptions import ConfigError, CrossMatchError, InputError
from .side_options import SIDE_SOURCE_OPTIONS
from .tap import deadline
from .user_config import append_catalogue_to_user_config, format_catalogue_yaml, user_config_path

logger = logging.getLogger(__name__)

# Match ANSI CSI sequences (colour, bold, dim, reset, …).  Used by the
# ``_pad`` / ``_visible_len`` helpers so column widths in coloured tables
# stay aligned on a real terminal.
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


class _HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Preserve newlines in descriptions/epilogs and append option defaults.

    Defaults are only shown for meaningful values: ``None`` ("not set") and
    boolean flags add noise without information.
    """

    def _get_help_string(self, action: argparse.Action) -> str:
        help_text = action.help or ""
        if (
            "%(default)" not in help_text
            and action.default is not None
            and action.default is not argparse.SUPPRESS
            and not isinstance(action.default, bool)
        ):
            help_text += " (default: %(default)s)"
        return help_text


def _visible_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def _pad(s: str, width: int, align: str = "<") -> str:
    """Right/left/centre-pad ``s`` to *visible* ``width`` (ANSI-aware)."""
    pad_needed = max(0, width - _visible_len(s))
    if align == "<":
        return s + " " * pad_needed
    if align == ">":
        return " " * pad_needed + s
    left = pad_needed // 2
    right = pad_needed - left
    return " " * left + s + " " * right


# ────────────────────────────────────────────────────────────────────────────
# ANSI colour helper
# ────────────────────────────────────────────────────────────────────────────


class Console:
    """A minimal, dependency-free ANSI-colour helper.

    Colours are emitted only when *enabled* is True.  The default detection
    follows the `no-color <https://no-color.org/>`_ standard plus a couple
    of project-specific escape hatches:

    * ``NO_COLOR`` environment variable set to any non-empty value
      → colour disabled.
    * ``XMATCHER_NO_COLOR`` environment variable (project equivalent) →
      colour disabled.
    * Both ``stdout`` and ``stderr`` being a TTY → colour enabled.
    * Anywhere else (pipe, redirect, pytest capsys, CI logs) →
      colour disabled to keep machine output clean.
    """

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"

    def __init__(self, *, enabled: bool | None = None) -> None:
        if enabled is None:
            # Honour https://no-color.org/ (presence/any value disables) plus
            # the project-specific XMATCHER_NO_COLOR.  Falls back to a TTY
            # check on stdout AND stderr so pipes, CI logs, and pytest
            # capsys fixtures all see plain output.
            disabled = (
                "NO_COLOR" in os.environ
                or "XMATCHER_NO_COLOR" in os.environ
                or not sys.stdout.isatty()
                or not sys.stderr.isatty()
            )
            enabled = not disabled
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return str(text)
        return f"{code}{text}{self.RESET}"

    def cyan(self, t: str) -> str:
        return self._wrap(self.CYAN, t)

    def green(self, t: str) -> str:
        return self._wrap(self.GREEN, t)

    def yellow(self, t: str) -> str:
        return self._wrap(self.YELLOW, t)

    def red(self, t: str) -> str:
        return self._wrap(self.RED, t)

    def dim(self, t: str) -> str:
        return self._wrap(self.DIM, t)

    def bold(self, t: str) -> str:
        return self._wrap(self.BOLD, t)

    def header(self, text: str, *, file=None) -> None:
        print(self.cyan(self.bold(text)), file=file or sys.stdout)

    def hint(self, text: str, *, file=None) -> None:
        print(self.yellow(text), file=file or sys.stderr)

    def error(self, text: str, *, file=None) -> None:
        print(self.red(text), file=file or sys.stderr)

    def dim_print(self, text: str, *, file=None) -> None:
        print(self.dim(text), file=file or sys.stdout)

    def info(self, text: str, *, file=None) -> None:
        print(text, file=file or sys.stdout)


# ────────────────────────────────────────────────────────────────────────────
# Progress spinner (dependency-free, TTY-aware)
# ────────────────────────────────────────────────────────────────────────────


class Progress:
    """A tiny, dependency-free spinner for long-running operations.

    Renders a Unicode-Braille spinner + label + elapsed time + status to
    stderr, in-place via CR + clear-to-EOL.  Silently no-ops when
    ``enabled`` is False (non-TTY, CI logs, ``XMATCHER_NO_PROGRESS=1``).

    Status updates are emitted via :meth:`update` — backends pass the
    callback through to the engine to surface server-side or client-side
    state changes ("submitting", "phase: queued", "fetching 12 345 rows")
    without needing threads of their own.

    Threading model: only the *animation thread* runs in the background.
    It does nothing except read ``self._status`` (written atomically under
    the GIL by any thread) and rewrite a single stderr line.  Backend
    I/O stays on the main thread.  This avoids races with pyvo /
    astroquery network calls which the upstream libraries do not
    guarantee thread-safe.
    """

    # Unicode Braille pattern spinner — works in nearly every modern TTY.
    _SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    _REFRESH_HZ = 10  # Animation frame rate (10 fps).

    def __init__(self, label: str = "", *, enabled: bool = True) -> None:
        self.label = label
        self.enabled = enabled
        self._status = ""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_ts = 0.0

    @property
    def status(self) -> str:
        """The current status string (read by the animation loop)."""
        return self._status

    def update(self, status: str) -> None:
        """Push a status string from the backend; replaces the previous one."""
        if self.enabled:
            self._status = status

    def __enter__(self) -> Progress:
        if not self.enabled:
            return self
        self._start_ts = time.monotonic()
        self._thread = threading.Thread(
            target=self._animate,
            name="xmatcher-progress",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self.enabled or self._thread is None:
            return
        # Render one final time with the current status so the user's last
        # ``update('phase: running 42 rows')`` is visible *before* we blank
        # the line.  Without this the animation loop exits on the next tick
        # and any update posted in the last ~100 ms is lost.
        try:
            elapsed = time.monotonic() - self._start_ts
            sys.stderr.write(f"\r\033[K✓ {self.label} [{elapsed:5.1f}s] {self._status}")
            sys.stderr.flush()
        except Exception:
            pass
        self._stop.set()
        self._thread.join()
        # CR + clear-to-EOL cleans up the spinner line.  No trailing newline
        # — the *next* stderr write starts at column 1.
        try:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()
        except Exception:
            pass

    def _animate(self) -> None:
        frames = self._SPINNER_FRAMES
        idx = 0
        while not self._stop.wait(1.0 / self._REFRESH_HZ):
            try:
                elapsed = time.monotonic() - self._start_ts
                spin = frames[idx % len(frames)]
                sys.stderr.write(f"\r\033[K{spin} {self.label} [{elapsed:5.1f}s] {self._status}")
                sys.stderr.flush()
                idx += 1
            except Exception:
                # Never let a transient stderr exception kill the daemon.
                break


def _make_console(no_color: bool = False) -> Console:
    """Construct a :class:`Console` with the user's preference applied.

    Honour ``--no-color``, the ``NO_COLOR`` and ``XMATCHER_NO_COLOR``
    environment variables (presence-based per https://no-color.org/),
    and fall back to auto-detection (TTY on both stdout and stderr).
    """
    if no_color or "NO_COLOR" in os.environ or "XMATCHER_NO_COLOR" in os.environ:
        return Console(enabled=False)
    return Console()


# ────────────────────────────────────────────────────────────────────────────
# Constants — used by every subcommand's help text
# ────────────────────────────────────────────────────────────────────────────


TAGLINE = (
    "Cross-match two or more astronomical catalogues — local files, HATS "
    "directories,\nor the name of a configured remote catalogue (TAP or "
    "CDS XMatch). The\nCLI auto-detects input types, coordinate columns, "
    "and matching strategy."
)

TOP_EXAMPLES = """\
Examples:
  # Match two local files; CSV result on stdout
  xmatcher a.parquet b.csv

  # Save matches to a Parquet file
  xmatcher a.parquet b.csv -o matches.parquet -r 1.5 --engine fast

  # Match a local file against a configured remote catalogue
  xmatcher my_sources.csv gaia -o my_gaia.parquet -r 2.0

  # Build a master union catalogue across N catalogues
  xmatcher match gaia allwise.csv twomass.csv --union -o master.parquet

  # Inspection / discovery
  xmatcher list
  xmatcher describe gaia
  xmatcher discover noirlab --schema nsc_dr2.object
  xmatcher search gaia
  xmatcher adopt vizier II/349/ps1 --name ps1

  # Shell tab completion (bash | zsh | fish) — emit, then `eval` or save
  eval "$(xmatcher completion bash)"
  # or: xmatcher completion zsh > "$HOME/.zsh/completions/_xmatcher"
  # or: xmatcher completion fish > "$HOME/.config/fish/completions/xmatcher.fish"

  # When piping into files or CI logs, disable colour:
  xmatcher --no-color list > catalogues.txt
"""

MATCH_EXAMPLES = """\
Examples:
  # Two local files, default radius (1 arcsec)
  xmatcher match a.parquet b.csv

  # Keep every target and attach its best Gaia counterpart, if available
  xmatcher match targets.fits gaia --match-radius-arcsec 1.0 \\
      --matches best --keep-rows all-from-1 -o targets_with_gaia.parquet

  # Match using each source's positional uncertainties
  xmatcher match xray.fits optical.parquet --match-method scaled-positional-errors \\
      --catalogue-option 1 ra_err_column=ra_err,dec_err_column=dec_err,pos_err_units=arcsec \\
      --catalogue-option 2 ra_err_column=e_RAJ2000,dec_err_column=e_DEJ2000,pos_err_units=arcsec

  # Add Bayesian match probabilities using shared photometry and positional uncertainties
  xmatcher match a.parquet b.csv --probabilistic --priors g,r -o m.parquet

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

  # Require the requested match method and engine
  xmatcher match a.parquet b.csv --match-method scaled-positional-errors --fallback-policy error
"""

LIST_EXAMPLES = """\
Examples:
  xmatcher list
  xmatcher list --aliases     # also show alias -> catalogue mappings
  xmatcher list --no-color    # plain text, friendly to pipes
"""

DESCRIBE_EXAMPLES = """\
Examples:
  xmatcher describe gaia
  xmatcher describe nsc_noao
  xmatcher describe vizier:II/349/ps1
  xmatcher describe tap:noirlab/nsc_dr2.object
"""

DISCOVER_EXAMPLES = """\
Examples:
  xmatcher discover noirlab
  xmatcher discover noirlab --schema nsc_dr2.object
  xmatcher discover noao_datalab --schema nsc_dr2.object --json
  xmatcher discover https://gea.esac.esa.int/tap-server/tap
"""

SEARCH_EXAMPLES = """\
Examples:
  xmatcher search           # all tables on every known endpoint
  xmatcher search gaia      # only tables whose name matches "gaia"
  xmatcher search gaia --json --timeout 10
"""

ADOPT_EXAMPLES = """\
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

COMPLETION_EXAMPLES = """\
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

DOCTOR_EXAMPLES = """\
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


# Fallback catalogue / endpoint lists used when the active xmatcher.yaml
# cannot be loaded at completion-emission time.  Kept small so emitted
# shell scripts stay lightweight; users with extensive local configs
# will see their full catalogue set when ``xmatcher completion`` is run
# from that environment, so the fallback is only here to guarantee
# completion never breaks.
_FALLBACK_CATALOGUES: tuple[str, ...] = (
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
_FALLBACK_ENDPOINTS: tuple[str, ...] = (
    "gaia",
    "noirlab",
    "vizier",
    "cadc",
)


def _collect_completion_names(
    cm: CrossMatch | None,
) -> tuple[list[str], list[str]]:
    """Return ``(catalogues, endpoints)`` lists for shell-tab completion.

    ``catalogues`` is the union of catalogue names, aliases, and public
    TAP endpoint short-names (so a user can complete any of them when
    typing a positional for ``xmatcher match`` / ``xmatcher describe`` /
    ``xmatcher discover``).  ``endpoints`` is the smaller set of TAP
    endpoint short-names used by ``xmatcher discover`` specifically.

    Falls back to :data:`_FALLBACK_CATALOGUES` /
    :data:`_FALLBACK_ENDPOINTS` whenever any lookup fails — so the
    completion subcommand never breaks (the worst-case is offering a
    short static list rather than the user's full catalogue set).
    """
    catalogues: set[str] = set(_FALLBACK_CATALOGUES)
    endpoints: set[str] = set(_FALLBACK_ENDPOINTS)
    if cm is not None:
        try:
            catalogues.update(cm.catalogues_config.keys())
            catalogues.update(cm.aliases_config.keys())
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


# ────────────────────────────────────────────────────────────────────────────
# Helpers shared by parsers
# ────────────────────────────────────────────────────────────────────────────


def _add_global_options(parser: argparse.ArgumentParser, *, config: bool = True) -> None:
    """Add the flags every subcommand supports.

    ``-v/--verbose``, ``--config``, ``--no-color``, ``--version``, and
    ``--help`` are attached to every subparser so users can use them
    either before or after the subcommand keyword (e.g. both
    ``xmatcher -v list`` and ``xmatcher list --no-color`` work).
    ``config=False`` leaves out ``--config`` for commands that never read
    the configuration (``convert``, ``qa-hats``), so it is rejected there.
    """
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for INFO, -vv for DEBUG).",
    )
    if config:
        parser.add_argument(
            "--config",
            dest="config_file",
            help="Path to a custom xmatcher.yaml (default: bundled or "
            "~/.config/xmatcher/xmatcher.yaml).",
        )
    parser.add_argument(
        "--no-color",
        dest="no_color",
        action="store_true",
        default=False,
        help="Disable ANSI colour output. NO_COLOR=1 also disables.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"xmatcher {__version__}",
    )


def _suggest_endpoint(name: str, cm: CrossMatch, n: int = 3, cutoff: float = 0.4) -> str:
    pool = [endpoint.name for endpoint in tap_endpoints(cm.archives_config)]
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


def _report_unknown_endpoint(
    exc: InputError, endpoint: str, cm: CrossMatch, console: Console
) -> int:
    console.error(str(exc))
    suggestion = _suggest_endpoint(endpoint, cm)
    if suggestion:
        console.hint(f"  {suggestion}")
    console.hint("Known endpoints (or pass a full TAP URL):")
    for known in tap_endpoints(cm.archives_config):
        label = known.description or console.dim("(configured archive)")
        sys.stderr.write(f"  {_pad(console.cyan(known.name), 14)}{label}\n")
    return 1


def _suggest(cm: CrossMatch, name: str, *, n: int = 3) -> str:
    matches = cm.suggest(name, n=n)
    return f"Did you mean: {', '.join(matches)}?" if matches else ""


def setup_logging(verbose: int) -> None:
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )


def _bounded_float(low: float, high: float, *, low_open: bool = False) -> Callable[[str], float]:
    """Argparse type: a finite float in ``[low, high]`` (``(low, high]`` if *low_open*)."""
    interval = f"{'(' if low_open else '['}{low:g}, {high:g}]"

    def parse(raw: str) -> float:
        try:
            value = float(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
        too_low = value <= low if low_open else value < low
        if not math.isfinite(value) or too_low or value > high:
            raise argparse.ArgumentTypeError(f"{raw!r} must be a finite number in {interval}")
        return value

    return parse


def _positive_int(raw: str) -> int:
    """Argparse type: an integer greater than zero."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{raw!r} must be a positive integer")
    return value


def _bounded_int(low: int, high: int) -> Callable[[str], int]:
    """Argparse type: an integer in ``[low, high]``."""

    def parse(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{raw!r} must be an integer in [{low}, {high}]")
        return value

    return parse


#: Argparse type: a finite number >= 0 (rates, day counts, GiB floors).
_non_negative_float = _bounded_float(0.0, math.inf)
#: Argparse type: any finite number.
_finite_float = _bounded_float(-math.inf, math.inf)


_MATCH_METHOD_NAMES = {
    "angular-separation": "sky",
    "scaled-positional-errors": "skyerr",
    "error-ellipse": "skyellipse",
    "likelihood-ratio": "lr",
    "ml": "ml",
    "xgb": "xgb",
    "auf": "auf",
    "macauff": "macauff",
}
_ROW_SELECTION_NAMES = {
    "matched": "1and2",
    "all-sources": "1or2",
    "all-from-1": "all1",
    "all-from-2": "all2",
    "unmatched-1": "1not2",
    "unmatched-2": "2not1",
}


def _named_choice(names: dict[str, str], *legacy: str) -> Callable[[str], str]:
    """Accept readable CLI values and their existing internal names."""
    accepted = set(names.values()).union(legacy)

    def parse(raw: str) -> str:
        if raw in names:
            return names[raw]
        if raw in accepted:
            return raw
        raise argparse.ArgumentTypeError(f"{raw!r} is invalid; choose from {', '.join(names)}")

    return parse


def _parse_extra_distance_cols(raw):
    if not raw:
        return {}
    result = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if ":" in pair:
            col, _, w = pair.partition(":")
            try:
                result[col.strip()] = float(w.strip())
            except ValueError as exc:
                raise CrossMatchError(f"Invalid weight in --extra-distance-cols '{pair}'") from exc
        else:
            result[pair] = 1.0
    return result


# Input catalogue settings accepted by ``--catalogue-option``: the side options
# with a command-line caster (dict-valued settings such as
# ``astrometric_covariance_columns`` stay YAML/Python-only), plus the
# secondary catalogue's magnitude column for --matcher lr.
_SIDE_CLI_TYPES: dict[str, Callable[[str], object]] = {
    **{name: cast for name, cast in SIDE_SOURCE_OPTIONS.items() if cast is not None},
    "lr_magnitude_column": str,
}


def _parse_side_overrides(values: Sequence[str] | None, side: int) -> dict[str, object]:
    """Parse repeatable comma-separated ``KEY=VALUE`` side overrides."""
    parsed: dict[str, object] = {}
    for raw in values or []:
        for chunk in str(raw).split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            key, sep, value = chunk.partition("=")
            key = key.strip()
            value = value.strip()
            if not sep or not key or not value:
                raise CrossMatchError(
                    f"Invalid setting for catalogue {side}: {chunk!r}. Expected KEY=VALUE "
                    f"(keys: {', '.join(_SIDE_CLI_TYPES)})."
                )
            caster = _SIDE_CLI_TYPES.get(key)
            if caster is None:
                raise CrossMatchError(
                    f"Unknown key for catalogue {side}: {key!r}. Expected one of: "
                    f"{', '.join(_SIDE_CLI_TYPES)}."
                )
            try:
                parsed[f"{key}_{side}"] = caster(value)
            except ValueError as exc:
                raise CrossMatchError(
                    f"Invalid setting for catalogue {side}: {key}={value!r}."
                ) from exc
    return parsed


def _build_params(args) -> dict:
    """Extract the match parameters from CLI args as a kwargs dict."""
    prior_columns = [c.strip() for c in (args.priors or "").split(",") if c.strip()]
    extra_distance = _parse_extra_distance_cols(args.extra_distance_cols)
    ml_color_columns = [c.strip() for c in (args.ml_color_cols or "").split(",") if c.strip()]
    macauff_flux_cols = [c.strip() for c in (args.macauff_flux_cols or "").split(",") if c.strip()]
    lr_magnitudes = _parse_lr_magnitude_columns(
        args.lr_magnitude_column, len(getattr(args, "catalogues", None) or [])
    )
    side_overrides = {
        **_parse_side_overrides(getattr(args, "side1_overrides", None), 1),
        **_parse_side_overrides(getattr(args, "side2_overrides", None), 2),
    }
    for raw_side, value in getattr(args, "side_n_overrides", None) or []:
        try:
            side = int(raw_side)
        except ValueError:
            side = 0
        n_catalogues = len(getattr(args, "catalogues", None) or [])
        if not 1 <= side <= n_catalogues:
            raise CrossMatchError(
                f"--catalogue-option {raw_side}: expected a catalogue number "
                f"from 1 to {n_catalogues}."
            )
        side_overrides.update(_parse_side_overrides([value], side))
    params = dict(
        radius_arcsec=args.radius_arcsec,
        matcher=args.matcher or "sky",
        max_error=args.max_error,
        engine=args.engine,
        id_join=args.id_join,
        id_column_1=args.id_column_1,
        id_column_2=args.id_column_2,
        ra_column_1=args.ra_column_1,
        dec_column_1=args.dec_column_1,
        ra_column_2=args.ra_column_2,
        dec_column_2=args.dec_column_2,
        columns_1=args.columns_1,
        columns_2=args.columns_2,
        prior_columns=prior_columns,
        target_epoch=args.target_epoch,
        pairwise_epochs=bool(getattr(args, "pairwise_epochs", False)),
        diagnostics=bool(getattr(args, "diagnostics", False)),
        filter_expr=args.filter_expr,
        extra_distance_cols=extra_distance,
        memory_budget_bytes=args.memory_budget_bytes,
        scratch_dir=args.scratch_dir,
        partition_order=args.partition_order,
        lr_magnitude_column=lr_magnitudes.pop("lr_magnitude_column", None),
        lr_color_column=getattr(args, "lr_color_column", None),
        lr_q=args.lr_q,
        ml_color_columns=ml_color_columns,
        ml_model_path=args.ml_model_path,
        xgb_model_path=args.xgb_model_path,
        macauff_flux_columns=macauff_flux_cols,
        pm_prior=args.pm_prior,
        pm_prior_magnitude_column=args.pm_prior_mag_col,
        ra=args.ra,
        dec=args.dec,
        radius_deg=args.radius_deg,
        probabilistic=args.probabilistic,
        hats_threshold=args.hats_threshold,
        endpoint=getattr(args, "endpoint", None),
        no_sync=bool(getattr(args, "no_sync", False)),
        synclimit=getattr(args, "synclimit", None),
        task_rows=getattr(args, "task_rows", None),
        cache_root=getattr(args, "cache_root", None),
        max_tuples=getattr(args, "max_tuples", None),
        chunk_memory_gb=getattr(args, "chunk_memory_gb", None),
        anchor_id_name=getattr(args, "anchor_id_name", "source_id"),
        anchor_partitions=getattr(args, "anchor_partitions", None),
        read_threads=getattr(args, "read_threads", None),
        task_memory_scale=getattr(args, "task_memory_scale", None),
        retries=getattr(args, "retries", None),
        fresh_after=getattr(args, "fresh_after", None),
        min_free_gb=getattr(args, "min_free_gb", None),
        fallback_policy=getattr(args, "fallback_policy", None),
    )
    if args.find is not None:
        params["find"] = args.find
    # Without an explicit row selection each operation keeps its own default
    # (inner for pairwise/multi matches, full outer for --union).
    if args.join_type is not None:
        params["join_type"] = args.join_type
    # Catalogue settings override their individual column flags.
    params.update(side_overrides)
    params.update(lr_magnitudes)
    return params


def _parse_lr_magnitude_columns(value: str | None, n_catalogues: int) -> dict[str, str]:
    """``--lr-magnitude-column``: one name for every secondary, or one per secondary.

    ``W1mag,Jmag`` with three catalogues names catalogue 2's and catalogue 3's
    magnitude columns (``lr_magnitude_column_2``, ``lr_magnitude_column_3``).
    """
    names = [c.strip() for c in (value or "").split(",") if c.strip()]
    if not names:
        return {}
    if len(names) == 1:
        return {"lr_magnitude_column": names[0]}
    if len(names) != n_catalogues - 1:
        raise CrossMatchError(
            f"--lr-magnitude-column lists {len(names)} columns for {n_catalogues - 1} "
            "secondary catalogues; give one name, or one per secondary catalogue."
        )
    return {f"lr_magnitude_column_{n}": name for n, name in enumerate(names, start=2)}


# ────────────────────────────────────────────────────────────────────────────
# Parsers
# ────────────────────────────────────────────────────────────────────────────


def _build_match_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``match`` subcommand (and default ``xmatcher CAT1 CAT2``)."""
    parser = argparse.ArgumentParser(
        prog="xmatcher match",
        usage="%(prog)s CATALOGUE1 CATALOGUE2 [CATALOGUE ...] [options]",
        description=(
            "Cross-match two or more catalogues.\n\n"
            "Inputs may be local Parquet/CSV/TSV/FITS files, HATS directories,\n"
            "configured catalogue names/aliases, or explicit identifiers:\n"
            "vizier:<id>, tap:<endpoint>/<table>, or hats:<url>.\n"
            "The default matches positions within 1 arcsecond. Coordinate columns\n"
            "are inferred from the inputs when possible.\n\n"
            "Start here:\n"
            "  xmatcher match a.parquet b.csv -r 1.5\n"
            "  xmatcher match targets.csv gaia -o out.parquet\n"
            "  xmatcher match targets.csv gaia --keep-rows all-from-1 -o targets_with_gaia.parquet\n"
            "  xmatcher match a b c --union -o master.hats\n"
            "  xmatcher list --aliases"
        ),
        formatter_class=_HelpFormatter,
        epilog=MATCH_EXAMPLES,
    )
    parser.add_argument(
        "catalogues",
        nargs="*",
        help="Two or more catalogues: files, HATS dirs, configured names/aliases, "
        "or vizier:<id> / tap:<endpoint>/<table> / hats:<url>.",
    )

    g_geom = parser.add_argument_group("Sky coordinates and match radius")
    g_alg = parser.add_argument_group("Counterpart criteria")
    g_pairs = parser.add_argument_group("Match selection")
    g_out = parser.add_argument_group("Output catalogue")
    g_pm = parser.add_argument_group("Proper motion and coordinate epoch")
    g_id = parser.add_argument_group("Match by source identifier")
    g_reg = parser.add_argument_group("Remote cone search")
    g_side = parser.add_argument_group(
        "Input catalogue settings",
        description=(
            "Repeat or supply comma-separated KEY=VALUE pairs. Keys:\n"
            "  ra_column, dec_column, id_column, ra_err_column, dec_err_column,\n"
            "  corr_column, pos_err_units, default_pos_error_arcsec, epoch,\n"
            "  epoch_column, epoch_unit (jyear, jd or mjd), observer (barycentric\n"
            "  or earth), pm_ra_column, pm_dec_column, parallax_column,\n"
            "  radial_velocity_column, frame, lr_magnitude_column.\n"
            "Example: --catalogue-option 1 ra_err_column=ra_err,pos_err_units=mas"
        ),
    )
    g_prob = parser.add_argument_group("Bayesian match probabilities")
    g_msm = parser.add_argument_group("Photometry and likelihood ratios")
    g_engine = parser.add_argument_group("Execution engine")
    g_storage = parser.add_argument_group("HATS output and local memory")
    g_ray = parser.add_argument_group("Distributed HATS matching")

    g_out.add_argument(
        "-o",
        "--output",
        dest="output_file",
        metavar="FILE",
        help="Output file (.parquet/.csv/.fits/.hats); an existing file is overwritten. "
        "Default: CSV to stdout.",
    )
    g_storage.add_argument(
        "--hats-split-rows",
        "--hats-threshold",
        dest="hats_threshold",
        metavar="ROWS",
        type=int,
        default=100_000,
        help="Subdivide a HEALPix cell above this row count when writing HATS. "
        "Also used to estimate leaf sizes when Ray cannot read row counts.",
    )
    g_storage.add_argument(
        "--memory-budget-bytes",
        type=int,
        help="Memory budget in bytes for matching two local CSV or Parquet catalogues. "
        "Above this size, matching uses temporary files.",
    )
    g_storage.add_argument(
        "--scratch-dir",
        help="Parent directory for temporary files used during memory-limited matching.",
    )
    g_storage.add_argument(
        "--partition-order",
        default="auto",
        help="Sky partition order for memory-limited matching (0–12 or 'auto').",
    )

    g_geom.add_argument(
        "-r",
        "--match-radius-arcsec",
        "--radius",
        dest="radius_arcsec",
        metavar="ARCSEC",
        type=_bounded_float(0.0, 648_000.0, low_open=True),
        default=1.0,
        help="Maximum angular separation between counterparts, in arcseconds.",
    )
    g_geom.add_argument(
        "--ra-column-1", "--ra1", metavar="COLUMN", help="RA column in catalogue 1."
    )
    g_geom.add_argument(
        "--dec-column-1", "--dec1", metavar="COLUMN", help="Declination column in catalogue 1."
    )
    g_geom.add_argument(
        "--ra-column-2", "--ra2", metavar="COLUMN", help="RA column in catalogue 2."
    )
    g_geom.add_argument(
        "--dec-column-2", "--dec2", metavar="COLUMN", help="Declination column in catalogue 2."
    )
    g_side.add_argument(
        "--columns-1",
        dest="columns_1",
        help="Comma-separated columns to read from catalogue 1.",
    )
    g_side.add_argument(
        "--columns-2",
        dest="columns_2",
        help="Comma-separated columns to read from catalogue 2.",
    )

    g_side.add_argument(
        "--catalogue-option",
        "--side",
        dest="side_n_overrides",
        action="append",
        nargs=2,
        metavar=("N", "KEY=VALUE"),
        help="Set a column name, uncertainty unit, coordinate frame or epoch for catalogue N.",
    )
    g_side.add_argument(
        "--side1",
        dest="side1_overrides",
        action="append",
        metavar="KEY=VALUE",
        help="Set an option for catalogue 1.",
    )
    g_side.add_argument(
        "--side2",
        dest="side2_overrides",
        action="append",
        metavar="KEY=VALUE",
        help="Set an option for catalogue 2.",
    )

    g_alg.add_argument(
        "--match-method",
        "--matcher",
        dest="matcher",
        type=_named_choice(_MATCH_METHOD_NAMES),
        default="angular-separation",
        metavar="METHOD",
        help="Criterion for accepting and ranking counterparts. Positional methods: "
        "angular-separation, scaled-positional-errors, error-ellipse. "
        "Other methods: likelihood-ratio, ml, xgb, auf, macauff.",
    )
    g_alg.add_argument(
        "--max-normalized-offset",
        "--max-error",
        dest="max_error",
        type=_bounded_float(0.0, math.inf, low_open=True),
        default=3.0,
        metavar="N",
        help="Dimensionless threshold N. Scaled positional errors limit separation to N times "
        "the sum of the radial positional errors. Error ellipses limit Mahalanobis distance to N.",
    )
    g_out.add_argument(
        "--keep-rows",
        "--join",
        dest="join_type",
        type=_named_choice(_ROW_SELECTION_NAMES, "all"),
        metavar="ROWS",
        help="Retain matched rows, all-sources, all-from-1, all-from-2, unmatched-1 or "
        "unmatched-2 after match selection. Default: matched, or all-sources with --union.",
    )
    g_pairs.add_argument(
        "--matches",
        "--find",
        dest="find",
        choices=["best", "all", "unique", "mutual"],
        help="Keep the best-ranked eligible match per source of catalogue 1 (best), all "
        "eligible matches (all), a one-to-one assignment, best-ranked pairs first, in "
        "which each source of either catalogue appears at most once (unique), or only "
        "the pairs that are the best match of both their sources (mutual, STILTS "
        "find=best). Default: best for pair matching; ray-union enumerates combinations.",
    )
    g_pairs.add_argument(
        "--post-match-filter",
        "--filter-expr",
        dest="filter_expr",
        metavar="SQL",
        help="Apply a SQL condition to selected matches. A rejected best match leaves the "
        "source without a retained counterpart.",
    )
    g_pairs.add_argument(
        "--extra-distance-cols",
        dest="extra_distance_cols",
        metavar="COLUMN:WEIGHT,...",
        help="Rank eligible pairs using sky position and weighted column differences "
        "(e.g. g:0.5,bp_rp:0.3).",
    )
    g_engine.add_argument(
        "--engine",
        choices=[
            "auto",
            "stilts",
            "astropy",
            "fast",
            "torchsky",
            "ray",
            "ray-union",
            "ray-anchor",
        ],
        default="auto",
        metavar="ENGINE",
        help=(
            "auto: the in-memory engine (fast); fast: in-memory spherical search; "
            "stilts/astropy: use their spherical matchers; "
            "torchsky: direct sky or scaled-error search; "
            "ray: distribute pair matching; ray-union: keep sources across all inputs; "
            "ray-anchor: one output row per source in the first catalogue, with the best "
            "counterpart from each later catalogue."
        ),
    )
    g_engine.add_argument(
        "--fallback-policy",
        dest="fallback_policy",
        choices=["warn", "error"],
        default="warn",
        help="When an engine or matcher cannot honour the request: 'warn' logs and "
        "substitutes a supported path; 'error' aborts. Use 'error' for reproducible "
        "science runs.",
    )
    g_out.add_argument(
        "--union",
        dest="union_match",
        action="store_true",
        help="Build a catalogue that includes unmatched sources from all inputs.",
    )
    g_out.add_argument(
        "--fof",
        dest="fof_match",
        action="store_true",
        help="Group sources linked by chains of matches (Friends-of-Friends). "
        "Keep groups that contain a source from catalogue 1.",
    )
    g_out.add_argument(
        "--nway",
        dest="nway_match",
        action="store_true",
        help="Bayesian N-way association: one row per counterpart hypothesis of each "
        "catalogue-1 source (every hypothesis, or its best with --find best), with "
        "p_match, log_lr, p_any and nway_best. Uses --priors, --lr-magnitude-column, "
        "--lr-color-column, --lr-q and --max-tuples.",
    )
    g_out.add_argument(
        "--diagnostics",
        dest="diagnostics",
        action="store_true",
        help="Add each pair's ambiguity columns over every admitted candidate: n_within, "
        "second_sep_arcsec, shared_right_count and chance_match_prob. Two-catalogue, "
        "in-memory engines only.",
    )

    g_ray.add_argument(
        "--no-sync",
        dest="no_sync",
        action="store_true",
        help="Skip auto-mirroring of remote inputs; require cached HATS copies.",
    )
    g_ray.add_argument(
        "--synclimit",
        dest="synclimit",
        type=float,
        help="Requests/sec rate limit for mirroring remote catalogues (default 1.0).",
    )
    g_ray.add_argument(
        "--cache-root",
        dest="cache_root",
        help="Writable cache for mirrored HATS catalogues. Default: $XMATCHER_CACHE_ROOT, "
        "then cache.root in the configuration, then ~/.cache/xmatcher.",
    )
    g_ray.add_argument(
        "--task-rows",
        dest="task_rows",
        type=int,
        help="Target rows per Ray chunk task (default 2,000,000).",
    )
    g_ray.add_argument(
        "--max-combinations-per-source",
        "--max-tuples",
        dest="max_tuples",
        metavar="COUNT",
        type=int,
        help="Maximum counterpart combinations per source with ray-union or --nway "
        "(default 10,000; 0 = no limit with --nway).",
    )
    g_ray.add_argument(
        "--chunk-memory-gb",
        dest="chunk_memory_gb",
        type=float,
        help="Largest estimated task memory in GiB: input pools and one output block, "
        "from the column types (default 8.0).",
    )
    g_ray.add_argument(
        "--anchor-id-name",
        dest="anchor_id_name",
        default="source_id",
        help="Output name for the anchor catalogue's ID column (default: source_id). "
        "Used by engine=ray-anchor, e.g. to rename Gaia's VizieR 'Source' column.",
    )
    g_ray.add_argument(
        "--anchor-partitions",
        dest="anchor_partitions",
        metavar="ORDER/PIX[,ORDER/PIX…]",
        help="With ray-anchor, process only these HEALPix partitions of the first catalogue "
        "(e.g. 2/69,6/42837). The output records the selection.",
    )
    g_ray.add_argument(
        "--read-threads",
        dest="read_threads",
        type=int,
        help="engine=ray-anchor: partition files read concurrently per task (default 8).",
    )
    g_ray.add_argument(
        "--task-memory-scale",
        dest="task_memory_scale",
        type=float,
        help="engine=ray-anchor: reserve this multiple of each task's estimated peak "
        "memory as Ray memory (default 1.0; 0 schedules by CPU only).",
    )
    g_ray.add_argument(
        "--retries",
        dest="retries",
        type=int,
        default=0,
        help="Driver-level retries for the distributed union: on failure, re-run "
        "the same request after a backoff (mirror gaps refill incrementally, "
        "finished chunks are skipped). Default 0 (no retries).",
    )
    g_ray.add_argument(
        "--fresh-after",
        dest="fresh_after",
        type=float,
        help="Skip the mirror change-probe for copies fully synced within this many "
        "days (default: always probe).",
    )
    g_ray.add_argument(
        "--min-free-gib",
        "--min-free-gb",
        dest="min_free_gb",
        metavar="GIB",
        type=float,
        help="Fail fast when the cache root or output filesystem has less free space "
        "than this many GiB (default 10.0; env XMATCHER_MIN_FREE_GB overrides).",
    )

    g_id.add_argument(
        "--id-join",
        dest="id_join",
        action="store_true",
        help="Match rows with equal source identifiers.",
    )
    g_id.add_argument("--id-column-1", "--id1", metavar="COLUMN", help="ID column in catalogue 1.")
    g_id.add_argument("--id-column-2", "--id2", metavar="COLUMN", help="ID column in catalogue 2.")

    g_prob.add_argument(
        "--probabilistic",
        dest="probabilistic",
        action="store_true",
        help="Add a Bayesian match probability (p_match) to the selected pairs. "
        "Both catalogues need positional uncertainties. Add --priors for photometry.",
    )
    g_prob.add_argument(
        "--priors",
        dest="priors",
        default="",
        help="Shared photometry columns used to estimate the Bayesian match probability "
        "(e.g. g,r).",
    )

    g_pm.add_argument(
        "--target-epoch",
        dest="target_epoch",
        type=_bounded_float(-math.inf, math.inf),
        metavar="JYEAR",
        help="Propagate positions with available motion measurements to this Julian-year "
        "epoch (e.g. 2016.0).",
    )
    g_pm.add_argument(
        "--pairwise-epochs",
        dest="pairwise_epochs",
        action="store_true",
        help="Match each pair at the epoch of its row in the catalogue without proper "
        "motions (e.g. 2MASS jdate), adding the annual parallax for a catalogue observed "
        "from the Earth. Instead of --target-epoch; matcher sky only.",
    )
    g_pm.add_argument(
        "--pm-prior",
        dest="pm_prior",
        action="store_true",
        help="Inflate errors for sources lacking proper motions (Wilson 2023). "
        "Requires --target-epoch.",
    )
    g_pm.add_argument(
        "--pm-prior-mag-col",
        dest="pm_prior_mag_col",
        help="Magnitude column for refining the PM drift dispersion estimate.",
    )

    g_msm.add_argument(
        "--lr-magnitude-column",
        dest="lr_magnitude_column",
        metavar="COLUMN",
        help="Comparison catalogue magnitude column for likelihood-ratio matching. "
        "Supply one name for every comparison catalogue or a comma-separated list, "
        "one per catalogue (e.g. W1mag,Jmag).",
    )
    g_msm.add_argument(
        "--lr-primary-magnitude-column",
        "--lr-color-column",
        dest="lr_color_column",
        metavar="COLUMN",
        help="Use comparison magnitude minus primary magnitude as the likelihood-ratio "
        "photometric term (e.g. supply G for W1 − G).",
    )
    g_msm.add_argument(
        "--lr-counterpart-fraction",
        "--lr-q",
        dest="lr_q",
        type=_bounded_float(0.0, 1.0),
        default=0.8,
        metavar="FRACTION",
        help="Prior fraction of primary sources expected to have a counterpart in a "
        "comparison catalogue (0–1).",
    )
    g_msm.add_argument(
        "--ml-color-cols",
        dest="ml_color_cols",
        help="Comma-separated photometric features for ml/xgb (required by both).",
    )
    g_msm.add_argument(
        "--ml-model-path",
        dest="ml_model_path",
        help="Path to save/load a pre-trained Random Forest model (joblib).",
    )
    g_msm.add_argument(
        "--xgb-model-path",
        dest="xgb_model_path",
        help="Path to save/load a pre-trained XGBoost model (joblib).",
    )
    g_msm.add_argument(
        "--macauff-magnitude-columns",
        "--macauff-flux-cols",
        dest="macauff_flux_cols",
        metavar="COLUMNS",
        help="Shared magnitude columns for macauff photometric likelihoods (comma-separated). "
        "The default scatter is 0.1 mag when magnitude errors are unavailable.",
    )

    g_reg.add_argument(
        "--cone-ra-deg",
        "--ra",
        dest="ra",
        type=_bounded_float(-math.inf, math.inf),
        metavar="DEG",
        help="Right ascension of the remote search centre, in degrees.",
    )
    g_reg.add_argument(
        "--cone-dec-deg",
        "--dec",
        dest="dec",
        type=_bounded_float(-90.0, 90.0),
        metavar="DEG",
        help="Declination of the remote search centre, in degrees.",
    )
    g_reg.add_argument(
        "--cone-radius-deg",
        "--radius-deg",
        dest="radius_deg",
        type=_bounded_float(0.0, 180.0, low_open=True),
        metavar="DEG",
        help="Angular radius of the remote search region, in degrees. "
        "Supply --cone-ra-deg and --cone-dec-deg together with this option.",
    )
    g_reg.add_argument(
        "--endpoint",
        help="TAP endpoint for ad-hoc table ids (vizier, noirlab, gaia, cadc).",
    )

    _add_global_options(parser)
    return parser


def _build_sync_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``sync`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher sync",
        description=(
            "Mirror remote catalogues (TAP, or HATS over HTTP / vos: / s3:// / hf://) "
            "into the durable cache root as HATS, with incremental re-sync on later runs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  xmatcher sync gaia allwise twomass\n"
            "  xmatcher sync my_tap_table --rate-limit 2 --threads 4 --cache-root /data/xmatcher-cache\n"
            "  xmatcher sync --force allwise        # refetch everything\n"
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
        "--rate-limit",
        "--rate-limit-rps",
        dest="rate_limit_rps",
        type=_non_negative_float,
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
        "--threads",
        "--workers",
        dest="workers",
        type=_positive_int,
        default=8,
        help="Parallel download workers (default 8).",
    )
    parser.add_argument(
        "--hats-split-rows",
        "--hats-threshold",
        dest="hats_threshold",
        metavar="ROWS",
        type=_positive_int,
        default=100_000,
        help="Subdivide a HEALPix cell above this row count when converting to HATS.",
    )
    parser.add_argument(
        "--fresh-after",
        dest="fresh_after",
        metavar="DAYS",
        type=_non_negative_float,
        help="Skip the change-probe for copies fully synced within this many days "
        "(default: always probe).",
    )
    parser.add_argument(
        "--min-free-gib",
        "--min-free-gb",
        dest="min_free_gb",
        metavar="GIB",
        type=_non_negative_float,
        help="Fail fast when the cache root has less free space than this many GiB "
        "(default 10.0; env XMATCHER_MIN_FREE_GB overrides).",
    )
    _add_global_options(parser)
    return parser


def _build_project_hats_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``project-hats`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher project-hats",
        description=(
            "Write a narrow HATS tree with only the requested columns. "
            "The partition layout and row counts are preserved."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
    parser.add_argument(
        "--cache-root",
        dest="cache_root",
        help="Durable cache root for mirrored HATS catalogues.",
    )
    parser.add_argument(
        "--hats-split-rows",
        "--hats-threshold",
        dest="hats_threshold",
        metavar="ROWS",
        type=_positive_int,
        default=100_000,
        help="Subdivide a HEALPix cell above this row count when converting to HATS.",
    )
    parser.add_argument(
        "--rate-limit",
        dest="rate_limit_rps",
        type=_non_negative_float,
        default=1.0,
        help="Requests/sec when projecting an HTTPS HATS tree directly (default 1.0).",
    )
    _add_global_options(parser)
    return parser


def _build_export_hats_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``export-hats`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher export-hats",
        description=(
            "Flatten a local or synced HATS catalogue into a single Parquet or FITS file.\n\n"
            "Parquet uses a Polars scan over Npix partitions and a streaming sink; FITS is\n"
            "written in one bounded-memory pass, as by `xmatcher convert`. The _healpix_29\n"
            "index column is dropped unless --keep-healpix29 is given. An existing output\n"
            "is refused unless --overwrite is given. Keep survey-scale catalogues\n"
            "partitioned (HATS) when a single file is not required."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
    _add_global_options(parser)
    return parser


def _build_qa_hats_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``qa-hats`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher qa-hats",
        description=(
            "Run the bounded-memory 6-layer Per-HATS QA suite on a local HATS v0/v1.0\n"
            "catalogue and emit qa_report.json + QA_REPORT.md with PASS/WARN/FAIL verdicts.\n\n"
            "Exit code is 0 for PASS/WARN and 1 if any layer reports FAIL."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  xmatcher qa-hats /arc/projects/hats/gaia/dr4 --output-dir ./qa/gaia_dr4 --expect-acl public\n"
            "  xmatcher qa-hats /arc/projects/hats/ps1/otmo --output-dir ./qa/ps1 \\\n"
            "      --id-cols objID --epoch-col epochMean --epoch-format mjd \\\n"
            "      --gaia-ref /arc/projects/hats/gaia/dr4 --sample-parts 64 --ps1-ndet-audit\n"
        ),
    )
    parser.add_argument(
        "hats_path",
        help="Path to a local HATS catalogue directory.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        dest="output_dir",
        required=True,
        metavar="DIR",
        help="Directory where qa_report.json and QA_REPORT.md will be written.",
    )
    parser.add_argument(
        "--id-cols",
        dest="id_cols",
        metavar="COL,...",
        help="Comma-separated native ID column(s) for Layer 3 uniqueness checks.",
    )
    parser.add_argument(
        "--phot-cols",
        dest="phot_cols",
        metavar="COL,...",
        help="Comma-separated photometric columns for Layer 1 dtype and Layer 5 checks.",
    )
    parser.add_argument(
        "--err-cols",
        dest="err_cols",
        metavar="COL,...",
        help="Comma-separated positional/photometric error or ivar columns.",
    )
    parser.add_argument(
        "--epoch",
        dest="epoch",
        metavar="JYEAR",
        type=_finite_float,
        help="Static catalogue coordinate epoch in Julian years (e.g. 2016.0); overrides hats_coordinate_epoch.",
    )
    parser.add_argument(
        "--epoch-col",
        dest="epoch_col",
        metavar="COL",
        help="Per-row observation epoch column for Layer 4 epoch & PM-sign checks.",
    )
    parser.add_argument(
        "--epoch-format",
        dest="epoch_format",
        choices=("jyear", "mjd", "jd"),
        help="Format of --epoch-col (default: auto-detect).",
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
        type=_positive_int,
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
        "--ra-col",
        dest="ra_col",
        metavar="COL",
        help="Override RA column name (default: hats_col_ra from properties).",
    )
    parser.add_argument(
        "--dec-col",
        dest="dec_col",
        metavar="COL",
        help="Override Dec column name (default: hats_col_dec from properties).",
    )
    _add_global_options(parser, config=False)
    return parser


def _build_qa_match_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``qa-match`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher qa-match",
        description=(
            "Summarise and check a pairwise match result (any file with a sep_arcsec\n"
            "column): separations, matched fraction and, for a match run with\n"
            "--diagnostics, how ambiguous its pairs are.\n\n"
            "Exit code is 0 for PASS/WARN and 1 if a check fails."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  xmatcher match a.parquet b.parquet -r 1.5 --diagnostics -o matches.parquet\n"
            "  xmatcher qa-match matches.parquet --radius-arcsec 1.5\n"
            "  xmatcher qa-match matches.parquet --json > summary.json\n"
        ),
    )
    parser.add_argument("result", help="Match result file (.parquet, .csv, .fits).")
    parser.add_argument(
        "--radius-arcsec",
        dest="radius_arcsec",
        type=_bounded_float(0.0, math.inf, low_open=True),
        help="Check that no separation exceeds the match radius.",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Print the summary as JSON on stdout.",
    )
    _add_global_options(parser, config=False)
    return parser


def _build_convert_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``convert`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher convert",
        description=(
            "Convert a catalogue between FITS, Parquet, HATS and CSV, in any direction.\n"
            "Formats come from the names: .fits/.fit, .parquet (or a Parquet directory),\n"
            ".hats (or any HATS directory as input), .csv/.tsv. Rows stream in batches, so\n"
            "memory stays bounded; a HATS output takes three passes over the input."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  xmatcher convert gaia_field.fits gaia_field.hats\n"
            "  xmatcher convert gaia_field.hats gaia_field.parquet --columns source_id,ra,dec\n"
            "  xmatcher convert survey.parquet survey.hats --ra-col RA_ICRS --dec-col DE_ICRS\n"
            "  xmatcher convert survey.hats survey.fits --overwrite\n"
        ),
    )
    parser.add_argument("source", help="Input FITS / Parquet / HATS / CSV path.")
    parser.add_argument("output", help="Output path; its suffix names the format.")
    parser.add_argument("--columns", help="Comma-separated columns to keep (in this order).")
    parser.add_argument("--hdu", help="FITS table HDU (number or EXTNAME; default 1).")
    parser.add_argument("--ra-col", dest="ra_col", help="RA column for a HATS output.")
    parser.add_argument("--dec-col", dest="dec_col", help="Dec column for a HATS output.")
    parser.add_argument(
        "--hats-split-rows",
        "--hats-max-rows",
        dest="hats_max_rows",
        metavar="ROWS",
        type=_positive_int,
        default=1_000_000,
        help="Subdivide a HEALPix cell above this row count, up to --hats-max-order "
        "(default 1,000,000 rows).",
    )
    parser.add_argument(
        "--hats-max-order",
        dest="hats_max_order",
        metavar="ORDER",
        type=_bounded_int(0, 29),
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
        type=_positive_int,
        default=262_144,
        help="Rows per streamed batch (default 262,144).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output.")
    _add_global_options(parser, config=False)
    return parser


def _build_list_subparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmatcher list",
        description=(
            "List every catalogue defined in the active config.\n\n"
            "Names and aliases are matched case-insensitively by every command.\n"
            "Explicit identifiers (vizier:<id>, tap:<endpoint>/<table>, hats:<url>)\n"
            "can be used without adding an entry to xmatcher.yaml."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=LIST_EXAMPLES,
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
    _add_global_options(parser)
    return parser


def _build_describe_subparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmatcher describe",
        description=(
            "Print full metadata (columns, access info, defaults) for a configured catalogue\n"
            "or an explicit identifier (resolved exactly as `xmatcher match` resolves it)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=DESCRIBE_EXAMPLES,
    )
    parser.add_argument(
        "name",
        help="Catalogue name or alias (e.g. gaia, nsc_noao), or an explicit "
        "vizier:<id>, tap:<endpoint>/<table> or hats:<url-or-name> identifier.",
    )
    _add_global_options(parser)
    return parser


def _build_discover_subparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmatcher discover",
        description="Browse tables on a remote TAP endpoint; with --schema, dump column metadata.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=DISCOVER_EXAMPLES,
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
    _add_global_options(parser)
    return parser


def _build_search_subparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmatcher search",
        description=(
            "Search every known TAP endpoint (public endpoints and configured archives,\n"
            "each URL once, concurrently) for tables whose name matches a substring.\n"
            "Endpoints that fail or time out are reported; the exit code is 1 when no\n"
            "table matched."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=SEARCH_EXAMPLES,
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
        type=_bounded_float(0.0, 3600.0, low_open=True),
        default=30.0,
        help="Give up on an endpoint after this many seconds.",
    )
    _add_global_options(parser)
    return parser


def _build_adopt_subparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmatcher adopt",
        description=(
            "Probe a remote TAP table (or read a HATS tree's properties with "
            "endpoint 'hats') and append a catalogue entry to "
            "~/.config/xmatcher/xmatcher.yaml (merged over the bundled config)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=ADOPT_EXAMPLES,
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
    _add_global_options(parser)
    return parser


def _build_completion_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``completion`` subcommand."""
    parser = argparse.ArgumentParser(
        prog="xmatcher completion",
        description=(
            "Emit a shell-completion script for the requested shell.\n\n"
            "Catalogue names and TAP endpoints are resolved from the active\n"
            "xmatcher.yaml at emission time and embedded into the script, so\n"
            "`xmatcher completion` always reflects the user's current config.\n"
            "If the config can't be loaded a small hardcoded list is used\n"
            "so completion is never broken."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=COMPLETION_EXAMPLES,
    )
    parser.add_argument(
        "shell",
        choices=("bash", "zsh", "fish"),
        help="Shell to emit a completion script for.",
    )
    _add_global_options(parser)
    return parser


def _build_doctor_subparser() -> argparse.ArgumentParser:
    """Standalone parser for the ``doctor`` subcommand.

    The ``doctor`` subcommand compares the user's active ``xmatcher.yaml``
    against the bundled baseline and reports drift.  Output is human-readable
    by default; ``--json`` emits a structured report on ``stdout``;
    ``--strict`` elevates intentional-override drift (missing-in-user /
    user-only) to exit code 1, useful for CI templates that want to enforce
    an exact match to the baseline.
    """
    parser = argparse.ArgumentParser(
        prog="xmatcher doctor",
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
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=DOCTOR_EXAMPLES,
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
    _add_global_options(parser)
    return parser


# ────────────────────────────────────────────────────────────────────────────
# Shell-completion script emitters
# ────────────────────────────────────────────────────────────────────────────
# These functions generate self-contained POSIX-style shell scripts that
# the user installs via `eval` (bash) or by saving into the appropriate
# completion directory (zsh, fish).  All three accept the same two
# sequences (catalogues, endpoints) so the embedded completion list is
# the user's active config, captured at emission time.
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


def _names_with(kind: str) -> list[str]:
    """Subcommands whose first positional completes as ``kind``."""
    return [name for name, command in COMMANDS.items() if command.completes == kind]


def _emit_bash(catalogues: Sequence[str], endpoints: Sequence[str]) -> str:
    """Return the bash completion-script body."""
    cat_array = "\n".join(f"    {_bash_quote_array_entry(c)}" for c in catalogues)
    ep_array = "\n".join(f"    {_bash_quote_array_entry(c)}" for c in endpoints)
    names = " ".join(COMMANDS)
    keywords = "|".join(COMMANDS)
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
        {"|".join(_names_with("catalogue"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_catalogues[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with("endpoint"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_endpoints[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with("shell"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_shells[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with("command"))})
            COMPREPLY=( $(compgen -W "${{_xmatcher_subcommands[*]}}" -- "$cur") )
            ;;
        {"|".join(_names_with("file"))})
            COMPREPLY=( $(compgen -f -- "$cur") )
            ;;
    esac
    return 0
}}
complete -F _xmatcher xmatcher
"""


def _emit_zsh(catalogues: Sequence[str], endpoints: Sequence[str]) -> str:
    """Return the zsh completion-script body."""
    cat_array = " ".join(_zsh_quote(c) for c in catalogues)
    ep_array = " ".join(_zsh_quote(c) for c in endpoints)
    described = "\n".join(
        f"    {_zsh_quote(f'{name}:{command.summary}')}" for name, command in COMMANDS.items()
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
                {"|".join(_names_with("catalogue"))})
                    _describe 'catalogue' _xmatcher_catalogues
                    ;;
                {"|".join(_names_with("endpoint"))})
                    _describe 'endpoint' _xmatcher_endpoints
                    ;;
                {"|".join(_names_with("shell"))})
                    _describe 'shell' _xmatcher_shells
                    ;;
                {"|".join(_names_with("command"))})
                    _describe 'subcommand' _xmatcher_subcommands
                    ;;
                {"|".join(_names_with("file"))})
                    _files
                    ;;
            esac
            ;;
    esac
}}
_xmatcher "$@"
"""


def _emit_fish(catalogues: Sequence[str], endpoints: Sequence[str]) -> str:
    """Return the fish completion-script body."""
    cat_lines = "\n".join(f"set -a _xmatcher_catalogues {_fish_quote(c)}" for c in catalogues)
    ep_lines = "\n".join(f"set -a _xmatcher_endpoints {_fish_quote(c)}" for c in endpoints)
    names = " ".join(COMMANDS)
    described = "\n".join(
        f"complete -c xmatcher -f -n 'test (count (commandline -opc)) -eq 1' "
        f"-a {_fish_quote(name)} -d {_fish_quote(command.summary)}"
        for name, command in COMMANDS.items()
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
    contains -- "$cmd" {" ".join(_names_with("catalogue"))}
end

function _xmatcher_needs_endpoint
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with("endpoint"))}
end

function _xmatcher_needs_shell
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with("shell"))}
end

function _xmatcher_needs_command
    set -l cmd (_xmatcher_subcmd $argv)
    contains -- "$cmd" {" ".join(_names_with("command"))}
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


def _build_top_parser() -> argparse.ArgumentParser:
    """The top-level parser shown by ``xmatcher --help``.

    Carries *no positional* and only the global options
    (``-v``, ``--config``, ``--no-color``, ``--version``).  Subcommand
    dispatch is handled in :func:`main` via dedicated subparsers, so we
    don't use ``add_subparsers`` here — that decision keeps the help
    output clean (subcommands are listed in the description) and avoids
    argparse's subparsers "ambiguous option" restrictions.  This parser
    also serves as the top-level help blurb so users running
    ``xmatcher --help`` see the friendly one-screen summary instead of the
    full flat-form help.
    """
    width = max(len(name) for name in COMMANDS)
    listing = "".join(
        f"  {name:<{width}}  {command.summary}\n" for name, command in COMMANDS.items()
    )
    subcommand_blurb = (
        "\n\nAvailable commands:\n" + listing + "\n"
        "Catalogue inputs: a configured name/alias, a local file or HATS directory,\n"
        "or an explicit vizier:<id>, tap:<endpoint>/<table>, hats:<url> identifier.\n"
        "\n"
        "Run `xmatcher COMMAND --help` for command-specific options."
    )
    parser = argparse.ArgumentParser(
        prog="xmatcher",
        description=TAGLINE + subcommand_blurb,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=TOP_EXAMPLES,
    )
    _add_global_options(parser)
    return parser


# ────────────────────────────────────────────────────────────────────────────
# Pretty-printer helpers (use Console)
# ────────────────────────────────────────────────────────────────────────────


def list_catalogues(cm: CrossMatch, console: Console, *, show_aliases: bool = False) -> None:
    """Print all configured catalogues — colour-aware, table-formatted.

    Shows memorable survey names first. Archive/table details live in
    ``xmatcher describe`` so users are not nudged to paste ACCESS ids.
    """
    widths = (20, 8, 56)
    header = f"{'NAME':<{widths[0]}}  {'ROWS':>{widths[1]}}  DESCRIPTION"
    console.header(header)
    console.dim_print("\u2500" * _visible_len(header))
    # Prefer primary surveys; demote archive mirrors of the same survey.
    # With `gaia` defaulting to CDS VizieR, gaia_dr3_cds is primary and the
    # ESA / NOIRLab mirrors are demoted.
    primary: list[str] = []
    mirrors: list[str] = []
    for name in sorted(cm.catalogues_config):
        if name in {"gaia_esa", "gaia_noirlab"}:
            mirrors.append(name)
        else:
            primary.append(name)

    def _emit(name: str, *, mirror: bool = False) -> None:
        cat = cm.catalogues_config[name]
        size = str(cat.get("estimated_size", "?"))
        desc = cat.get("description", "")
        if mirror:
            desc = f"(mirror) {desc}"
        size_styled = console.green(size) if size in {"small", "medium", "large", "huge"} else size
        label = console.dim(name) if mirror else console.bold(name)
        sys.stdout.write(
            f"  {_pad(label, widths[0])}  {_pad(size_styled, widths[1], '>')}  {desc}\n"
        )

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
        for alias in sorted(cm.aliases_config, key=str.casefold):
            sys.stdout.write(f"  {_pad(alias, 24)}  {cm.aliases_config[alias]}\n")

    sys.stdout.write("\n")
    console.info(f"{len(cm.catalogues_config)} catalogues, {len(cm.aliases_config)} aliases.")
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
    from .hats_registry import hats_catalogues  # noqa: PLC0415 - keeps --help offline
    from .sources import is_remote_hats_uri  # noqa: PLC0415 - keeps --help offline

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
        sys.stdout.write(f"  {_pad(label, 26)}  {url}{suffix}\n")
    sys.stdout.write("\n")
    console.info(f"{len(catalogues)} registered HATS catalogues, {readable} readable here.")
    console.hint("Match one with 'hats:<name>', e.g. hats:two_mass, or pass hats:<url>.")
    return 0


_EXPLICIT_PREFIXES = frozenset({"vizier", "tap", "hats"})


def describe(cm: CrossMatch, name: str, console: Console) -> bool:
    """Describe a configured catalogue, or an explicit ``vizier:``/``tap:``/``hats:`` id.

    Explicit identifiers resolve exactly as ``xmatcher match`` resolves them
    (a curated entry for the same table is described as that entry).
    """
    prefix, sep, _ = name.partition(":")
    if sep and prefix.casefold() in _EXPLICIT_PREFIXES:
        source = cm.resolve_source(name, {})
        if source.name in cm.catalogues_config:
            _describe_entry(cm, source.name, name, console)
        else:
            _describe_source(source, name, console)
        return True
    resolved = cm.resolve_name(name)
    if resolved not in cm.catalogues_config:
        console.error(f"  Catalogue '{name}' not found.")
        suggestion = _suggest(cm, name)
        if suggestion:
            console.hint(f"  {suggestion}")
        return False
    _describe_entry(cm, resolved, name, console)
    return True


def _kv(console: Console, label: str, value: object) -> None:
    sys.stdout.write(f"  {_pad(console.dim(label + ':'), 20)}{console.cyan(str(value))}\n")


def _describe_entry(cm: CrossMatch, resolved: str, shown_as: str, console: Console) -> None:
    cat = cm.catalogues_config[resolved]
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
        schema, table, desc = record["schema_name"], record["table_name"], record["description"]
        full = f"{schema}.{table}" if schema else table
        desc_short = (desc[:desc_width] + "…") if len(desc) > desc_width else desc
        sys.stdout.write(f"  {_pad(full, name_width)} {desc_short}\n")


def handle_search(
    cm: CrossMatch,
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

    endpoints = tap_endpoints(cm.archives_config)
    name_filter = None if pattern in ("*", "%") else pattern
    if name_filter is not None and not name_filter.startswith("%"):
        name_filter = f"%{name_filter}%"

    def query(endpoint: TapEndpoint) -> pl.DataFrame:
        session = cm.auth_config.get_auth_session(endpoint.archive) if endpoint.archive else None
        return _discover_with_case_fallback(endpoint.url, name_filter, session, timeout_s=timeout_s)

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
    tap: TapEndpoint, cm: CrossMatch, table: str, schema: dict[str, Any], name: str | None = None
) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
    """``(name, entry, new_archive)``: a catalogue entry for ``table`` on ``tap``.

    ``new_archive`` is the archive block the entry needs when no configured
    archive serves ``tap`` (``None`` otherwise).
    """
    archive_name, new_archive = _archive_for(tap, cm)
    short, entry = catalogue_entry_from_schema(
        table, schema, archive=archive_name, service_id=tap.service_id, name=name
    )
    return short, entry, new_archive


def _archive_for(tap: TapEndpoint, cm: CrossMatch) -> tuple[str, dict[str, Any] | None]:
    if tap.archive is not None:
        return tap.archive, None
    name = tap.name if tap.name in get_public_endpoints() else archive_name_for_url(tap.url)
    if name in cm.archives_config:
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
    cm: CrossMatch,
    endpoint: str,
    schema_table: str | None,
    console: Console,
    *,
    as_json: bool = False,
) -> int:
    try:
        tap = resolve_tap_endpoint(endpoint, cm.archives_config)
    except InputError as exc:
        return _report_unknown_endpoint(exc, endpoint, cm, console)
    auth_session = cm.auth_config.get_auth_session(tap.archive) if tap.archive else None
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
            short_name, entry, new_archive = _suggested_entry(tap, cm, schema_table, schema)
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
        console.header(
            f"  {_pad('COLUMN', 30)}{_pad('TYPE', 20)}{_pad('UCD', 30)}{_pad('UNIT', 12)}"
        )
        for row in cols.iter_rows(named=True):
            sys.stdout.write(
                f"  {_pad(console.cyan(str(row.get('column_name', ''))), 30)}"
                f"{_pad(str(row.get('datatype', '')), 20)}"
                f"{_pad(str(row.get('ucd', '')), 30)}"
                f"{_pad(str(row.get('unit', '')), 12)}\n"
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


def handle_adopt_hats(
    cm: CrossMatch,
    location: str,
    console: Console,
    *,
    catalogue_name: str | None = None,
    alias: str | None = None,
    dry_run: bool = False,
) -> int:
    """Draft a catalogue entry from a HATS tree into the user config overlay."""
    from .community import draft_hats_entry  # noqa: PLC0415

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
    if name in cm.catalogues_config:
        console.error(
            f"Catalogue '{name}' already exists in the active config. "
            "Pass --name to choose a different key."
        )
        return 1
    try:
        path = append_catalogue_to_user_config(
            name, entry, alias=alias, archives={"hats": cm.archives_config["hats"]}
        )
    except (ConfigError, KeyError) as exc:
        console.error(str(exc))
        return 1
    console.info(f"Adopted {console.bold(name)} → {path}")
    for note in notes:
        console.hint(f"  unverified: {note}")
    console.hint(f"Try: xmatcher describe {alias or name}")
    return 0


def handle_adopt(
    cm: CrossMatch,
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
            cm, table, console, catalogue_name=catalogue_name, alias=alias, dry_run=dry_run
        )
    try:
        tap = resolve_tap_endpoint(endpoint, cm.archives_config)
    except InputError as exc:
        return _report_unknown_endpoint(exc, endpoint, cm, console)
    try:
        archive_name, new_archive = _archive_for(tap, cm)
    except ConfigError as exc:
        console.error(str(exc))
        return 1
    auth_session = cm.auth_config.get_auth_session(archive_name)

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
        name, entry = catalogue_entry_from_schema(
            table,
            schema,
            archive=archive_name,
            service_id=tap.service_id,
            name=catalogue_name,
        )
    except Exception as exc:
        console.error(str(exc))
        return 1

    snippet = format_catalogue_yaml(name, entry)
    if dry_run:
        console.info(f"Dry run — would write to {user_config_path()}:\n")
        sys.stdout.write(snippet)
        if new_archive is not None:
            sys.stdout.write(f"  # adds archive: {archive_name} -> {tap.url}\n")
        if alias:
            sys.stdout.write(f"  # alias: {alias.lower()} -> {name}\n")
        return 0

    if name in cm.catalogues_config:
        console.error(
            f"Catalogue '{name}' already exists in the active config. "
            "Pass --name to choose a different key."
        )
        return 1

    if alias:
        alias_key = alias.lower()
        if alias_key in cm.catalogues_config:
            console.error(
                f"Alias '{alias_key}' collides with an existing catalogue name. "
                "Choose a different --alias."
            )
            return 1
        existing = cm.aliases_config.get(alias_key)
        if existing is not None and existing != name:
            console.error(
                f"Alias '{alias_key}' already points at '{existing}'. Choose a different --alias."
            )
            return 1

    try:
        path = append_catalogue_to_user_config(
            name,
            entry,
            alias=alias,
            archives={archive_name: new_archive or cm.archives_config[archive_name]},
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


# ────────────────────────────────────────────────────────────────────────────
# Match execution
# ────────────────────────────────────────────────────────────────────────────


def _resolve_output_path(output_file: str | None) -> str | None:
    """Apply XMATCHER_OUTPUT_ROOT to bare output filenames."""
    if not output_file:
        return output_file
    from .storage import default_output_root  # noqa: PLC0415 - keeps --help light

    out_root = default_output_root()
    if (
        not out_root
        or os.path.isabs(output_file)
        or "/" in output_file
        or output_file.startswith("~")
    ):
        return output_file
    return os.path.join(out_root, output_file)


def _execute_match(args, cm: CrossMatch, console: Console) -> int:
    """Drive the crossmatch orchestration."""
    if args.output_file:
        args.output_file = _resolve_output_path(args.output_file)
    if len(args.catalogues) < 2:
        console.error("Error: at least two catalogues are required for a crossmatch.")
        console.hint("Usage: xmatcher CAT1 CAT2 [CAT3 …] [-r ARCSEC] [-o OUT] [options]")
        console.hint("Try 'xmatcher --help' for usage, 'xmatcher list' for catalogues,")
        console.hint("     'xmatcher discover <endpoint>' to explore remote tables.")
        return 2

    if getattr(args, "anchor_partitions", None) and args.engine != "ray-anchor":
        console.error("Error: --anchor-partitions applies only to --engine ray-anchor.")
        return 2
    outputs = [
        flag
        for flag, on in (
            ("--fof", args.fof_match),
            ("--union", args.union_match),
            ("--nway", getattr(args, "nway_match", False)),
        )
        if on
    ]
    if len(outputs) > 1:
        console.error(f"Error: {' and '.join(outputs)} are different outputs; choose one.")
        return 2
    params = _build_params(args)
    n = len(args.catalogues)
    label = f"Cross-matching {n} catalogue{'s' if n != 1 else ''}"
    progress = Progress(label, enabled=console.enabled)

    with progress:
        progress.update("preparing inputs")
        if args.fof_match:
            result: pl.DataFrame | pl.LazyFrame | None = cm.fof_match(
                args.catalogues,
                output_file=args.output_file,
                radius_arcsec=params.pop("radius_arcsec", 1.0),
                hats_threshold=params.pop("hats_threshold", 100_000),
                progress_cb=progress.update,
                **params,
            )
        elif getattr(args, "nway_match", False):
            max_tuples = params.pop("max_tuples", None)
            result = cm.nway_match(
                args.catalogues,
                output_file=args.output_file,
                radius_arcsec=params.pop("radius_arcsec", 1.0),
                prior_columns=params.pop("prior_columns", None),
                max_tuples_per_source=10_000 if max_tuples is None else max_tuples,
                hats_threshold=params.pop("hats_threshold", 100_000),
                progress_cb=progress.update,
                **params,
            )
        elif len(args.catalogues) == 2 and not args.union_match:
            result = cm.crossmatch(
                args.catalogues[0],
                args.catalogues[1],
                output_file=args.output_file,
                progress_cb=progress.update,
                **params,
            )
        elif args.union_match:
            result = cm.union_match(
                args.catalogues,
                output_file=args.output_file,
                progress_cb=progress.update,
                **params,
            )
        else:
            result = cm.crossmatch_multi(
                args.catalogues,
                output_file=args.output_file,
                progress_cb=progress.update,
                **params,
            )

    if args.output_file is None and result is not None:
        print(f"Matched {result.height} rows.", file=sys.stderr)
        result.write_csv(sys.stdout)
    elif args.output_file:
        print(f"Results written to {args.output_file}.", file=sys.stderr)
    return 0


# ────────────────────────────────────────────────────────────────────────────
# Dispatchers for each subcommand
# ────────────────────────────────────────────────────────────────────────────


def _guarded(
    cm: CrossMatch,
    console: Console,
    body: Callable[[], int],
) -> int:
    """Run ``body()`` with the CLI's standard exception handlers.

    Used by every subcommand runner so that ``CrossMatchError``,
    ``KeyboardInterrupt``, argparse's ``SystemExit`` (from ``-h`` /
    ``--version``), and unexpected errors are reported consistently.
    """
    try:
        return body()
    except CrossMatchError as exc:
        hint = ""
        source = getattr(exc, "source", None)
        if source:
            hint = _suggest(cm, source)

        console.error(f"Error: {exc}")
        if hint:
            console.hint(f"  {hint}")
        return 1
    except KeyboardInterrupt:
        console.error("Interrupted.")
        return 130
    except SystemExit:
        raise
    except OSError as exc:
        # Missing inputs, permission problems and unreadable files are
        # user-path mistakes: report them without a traceback.
        logger.debug("I/O error", exc_info=True)
        console.error(f"Error: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error")
        console.error(f"Unexpected error: {exc}")
        return 1


def _load_cli_crossmatch(config_file: str | Path | None, console: Console) -> CrossMatch | None:
    from .crossmatch import CrossMatch  # noqa: PLC0415 - keeps --help light

    try:
        return CrossMatch(config_file=config_file)
    except ConfigError as exc:
        console.error(f"Error: {exc}")
        return None


def _run_match_subcommand(argv: Sequence[str]) -> int:
    parser = _build_match_subparser()
    args = parser.parse_args(list(argv))
    region = (args.ra, args.dec, args.radius_deg)
    if any(value is not None for value in region) and None in region:
        parser.error("--cone-ra-deg, --cone-dec-deg and --cone-radius-deg must be given together")
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1
    return _guarded(cm, console, lambda: _execute_match(args, cm, console))


def _run_sync_subcommand(argv: Sequence[str]) -> int:
    parser = _build_sync_subparser()
    args = parser.parse_args(list(argv))
    if args.output_dir and len(args.catalogues) > 1:
        parser.error("--output-dir accepts a single catalogue at a time")
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1

    def body() -> int:
        from .community import resolve_in_place
        from .mirror import SyncStats, sync_catalogue
        from .storage import all_cache_roots, community_roots

        cache_cfg = cm.config.get("cache", {}) if isinstance(cm.config, dict) else {}
        cache_root: str | None = None
        replicas: list[str] = []
        read_roots: list[str] = []
        if not args.output_dir:
            # A direct --output-dir sync touches no cache, replica or community root.
            roots = all_cache_roots(cache_cfg)
            if args.cache_root:
                roots = [args.cache_root, *(r for r in roots if r != args.cache_root)]
            cache_root, replicas = roots[0], roots[1:]
            read_roots = community_roots(cache_cfg)
        rate_limit = args.rate_limit_rps
        if rate_limit is None:
            rate_limit = float(cache_cfg.get("rate_limit_rps", 1.0))
        total = SyncStats()
        for name in args.catalogues:
            resolved = cm.resolve_name(name)
            cat_cfg = cm.catalogues_config.get(resolved, {})
            src = cm.resolve_source(name, {})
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
                    hats_threshold=int(args.hats_threshold),
                    fresh_after=args.fresh_after,
                    min_free_gb=args.min_free_gb,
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

    return _guarded(cm, console, body)


def _run_project_hats(argv: Sequence[str]) -> int:
    parser = _build_project_hats_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1

    def body() -> int:
        from .hats_project import project_hats

        columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        source = cm.resolve_source(args.source, {})
        progress = Progress(f"Projecting {args.source}", enabled=console.enabled)
        with progress:
            stats = project_hats(
                source,
                args.output,
                columns,
                cache_root=args.cache_root,
                hats_threshold=int(args.hats_threshold),
                sync=not args.no_sync,
                rate_limit_rps=float(args.rate_limit_rps),
                resume=bool(args.resume),
                progress_cb=progress.update,
            )
        console.info(
            f"Wrote {stats['rows']} rows x {len(stats['columns'])} columns to {args.output} "
            f"({stats['partitions']} partition(s))."
        )
        return 0

    return _guarded(cm, console, body)


def _run_export_hats(argv: Sequence[str]) -> int:
    parser = _build_export_hats_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1

    def body() -> int:
        from .hats_export import export_hats

        source = cm.resolve_source(args.source, {})
        columns = None
        if args.columns:
            columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        progress = Progress(f"Exporting {args.source}", enabled=console.enabled)
        with progress:
            stats = export_hats(
                source,
                args.output,
                columns=columns,
                keep_healpix29=bool(args.keep_healpix29),
                overwrite=bool(args.overwrite),
            )
        console.info(
            f"Wrote {stats['rows']} rows x {len(stats['columns'])} columns to {args.output} "
            f"({stats['partitions']} partition(s))."
        )
        return 0

    return _guarded(cm, console, body)


def _run_qa_hats(argv: Sequence[str]) -> int:
    parser = _build_qa_hats_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))

    def _split_csv(val: str | None) -> list[str] | None:
        if not val:
            return None
        return [c.strip() for c in val.split(",") if c.strip()]

    try:
        from .hats_qa import qa_hats

        report = qa_hats(
            args.hats_path,
            args.output_dir,
            id_cols=_split_csv(args.id_cols),
            phot_cols=_split_csv(args.phot_cols),
            err_cols=_split_csv(args.err_cols),
            epoch=args.epoch,
            epoch_col=args.epoch_col,
            epoch_format=args.epoch_format,
            gaia_ref=args.gaia_ref,
            sample_parts=args.sample_parts,
            expect_acl=args.expect_acl,
            ps1_ndet_audit=bool(args.ps1_ndet_audit),
            ra_col=args.ra_col,
            dec_col=args.dec_col,
        )
    except (CrossMatchError, OSError, ValueError) as exc:
        console.error(f"Error: {exc}")
        return 2

    verdict = report["overall_verdict"]
    verdicts_str = " ".join(
        f"L{i}={v}" for i, v in enumerate(report["layer_verdicts"].values(), start=1)
    )
    msg = (
        f"qa-hats {verdict}: {verdicts_str} "
        f"({report['runtime']['elapsed_s']:.2f}s, peak {report['runtime']['peak_rss_mb']:.1f} MiB) "
        f"-> {args.output_dir}"
    )
    if verdict == "FAIL":
        console.error(msg)
        return 1
    console.info(msg)
    return 0


def _run_qa_match(argv: Sequence[str]) -> int:
    parser = _build_qa_match_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    from .match_qa import summarize_match  # noqa: PLC0415 - keeps --help light

    try:
        summary = summarize_match(args.result, radius_arcsec=args.radius_arcsec)
    except CrossMatchError as exc:
        console.error(f"Error: {exc}")
        return 1
    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        console.header(f"{args.result}: {summary['status']}")
        for key, value in summary.items():
            if key in ("checks", "status"):
                continue
            shown = f"{value:.4g}" if isinstance(value, float) else value
            console.info(f"  {key}: {shown}")
        for item in summary["checks"]:
            console.info(f"  [{item['status']}] {item['check']}: {item['detail']}")
    return 1 if summary["status"] == "FAIL" else 0


def _run_convert(argv: Sequence[str]) -> int:
    parser = _build_convert_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    from .convert import convert  # noqa: PLC0415 - keeps --help light

    hdu: int | str | None = args.hdu
    if isinstance(hdu, str) and hdu.isdigit():
        hdu = int(hdu)
    try:
        report = convert(
            args.source,
            args.output,
            columns=[c.strip() for c in args.columns.split(",") if c.strip()]
            if args.columns
            else None,
            hdu=hdu,
            ra_column=args.ra_col,
            dec_column=args.dec_col,
            hats_max_rows=int(args.hats_max_rows),
            hats_max_order=int(args.hats_max_order),
            keep_healpix29=bool(args.keep_healpix29),
            batch_rows=int(args.batch_rows),
            overwrite=bool(args.overwrite),
        )
    except CrossMatchError as exc:
        console.error(f"Error: {exc}")
        return 1
    except KeyboardInterrupt:
        console.error("Interrupted.")
        return 130
    parts = f", {report.partitions} partition(s)" if report.dst_format == "hats" else ""
    console.info(
        f"Wrote {report.rows} rows x {len(report.columns)} columns "
        f"({report.src_format} -> {report.dst_format}) to {args.output}{parts}."
    )
    return 0


def _run_simple_describe(argv: Sequence[str]) -> int:
    parser = _build_describe_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1
    return _guarded(cm, console, lambda: 0 if describe(cm, args.name, console) else 1)


def _run_completion(argv: Sequence[str]) -> int:
    """Dispatch ``xmatcher completion <shell>``: emit a completion script to stdout.

    Catalogue and endpoint names are pulled from the active ``xmatcher.yaml``
    so ``xmatcher match <TAB>``, ``xmatcher describe <TAB>``, and
    ``xmatcher discover <TAB>`` complete against the user's *actual*
    catalogue set.  When the config can't be loaded (:func:`CrossMatch`
    raises on a missing/broken file), the emitters fall back to a
    short hardcoded list so completion is never broken.

    The script is written to stdout so users can either ``eval`` it (bash)
    or redirect to the completion-destined file (zsh, fish).
    """
    parser = _build_completion_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    from .crossmatch import CrossMatch  # noqa: PLC0415 - keeps --help light

    cm: CrossMatch | None = None
    try:
        cm = CrossMatch(config_file=args.config_file)
    except Exception as exc:  # noqa: BLE001
        console.hint(
            f"# Couldn't load config ({exc}); using fallback catalogue list.",
            file=sys.stderr,
        )
    catalogues, endpoints = _collect_completion_names(cm)
    if args.shell == "bash":
        sys.stdout.write(_emit_bash(catalogues, endpoints))
    elif args.shell == "zsh":
        sys.stdout.write(_emit_zsh(catalogues, endpoints))
    elif args.shell == "fish":
        sys.stdout.write(_emit_fish(catalogues, endpoints))
    # argparse already constrains args.shell to {bash,zsh,fish}, so any
    # other branch is unreachable in practice.
    return 0


def _run_adopt_subcommand(argv: Sequence[str]) -> int:
    parser = _build_adopt_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1
    return _guarded(
        cm,
        console,
        lambda: handle_adopt(
            cm,
            args.endpoint,
            args.table,
            console,
            catalogue_name=args.catalogue_name,
            alias=args.alias,
            dry_run=args.dry_run,
        ),
    )


def _run_list(argv: Sequence[str]) -> int:
    parser = _build_list_subparser()
    args = parser.parse_args(list(argv))
    if args.refresh and not args.show_hats:
        parser.error("--refresh applies to --hats only")
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(args.no_color))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1

    def body() -> int:
        if args.show_hats:
            return list_hats_catalogues(console, refresh=bool(args.refresh))
        list_catalogues(cm, console, show_aliases=bool(args.show_aliases))
        return 0

    return _guarded(cm, console, body)


def _run_discover(argv: Sequence[str]) -> int:
    args = _build_discover_subparser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(args.no_color))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1
    return _guarded(
        cm,
        console,
        lambda: handle_discover(
            cm, args.endpoint, args.schema_table, console, as_json=args.as_json
        ),
    )


def _run_search(argv: Sequence[str]) -> int:
    args = _build_search_subparser().parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(args.no_color))
    cm = _load_cli_crossmatch(args.config_file, console)
    if cm is None:
        return 1
    return _guarded(
        cm,
        console,
        lambda: handle_search(
            cm, args.pattern, console, as_json=args.as_json, timeout_s=args.timeout_s
        ),
    )


def _build_help_subparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xmatcher help",
        description="Show the top-level help, or the help of one command.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", nargs="?", choices=list(COMMANDS), help="Command to describe.")
    return parser


def _run_help(argv: Sequence[str]) -> int:
    """``xmatcher help [COMMAND]``: print the requested help and exit 0."""
    args = _build_help_subparser().parse_args(list(argv))
    if args.command in (None, "help"):
        _build_top_parser().print_help()
    else:
        COMMANDS[args.command].parser().print_help()
    return 0


# ────────────────────────────────────────────────────────────────────────────
# Top-level dispatcher: main()
# ────────────────────────────────────────────────────────────────────────────


def _split_subcommand(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """Locate the first subcommand keyword in ``argv`` and split it off.

    Returns ``(keyword, remaining)`` where ``remaining`` is ``argv`` with
    the located keyword removed and any leading flag-only tokens kept (so
    ``xmatcher -v list`` becomes ``("list", ["-v"])``).

    Flag tokens are skipped while looking for the keyword — so
    ``xmatcher --no-color describe gaia`` is correctly recognised as
    ``describe`` with remaining ``["--no-color", "gaia"]``.

    Returns ``(None, list(argv))`` when no keyword is found, so callers
    can default to the ``match`` parser.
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
        if tok in SUBCOMMANDS:
            return tok, list(argv[:i]) + list(argv[i + 1 :])
        return None, list(argv)
    return None, list(argv)


def _load_bundled_config() -> tuple[Path, dict[str, Any]]:
    """Load the bundled ``xmatcher.yaml`` that ships with the package.

    This is the *baseline* used by :func:`_run_doctor` to detect drift in the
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


def _run_doctor(argv: Sequence[str]) -> int:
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
    from .user_config import deep_merge, load_yaml_mapping, overlay_paths  # noqa: PLC0415

    parser = _build_doctor_subparser()
    args = parser.parse_args(list(argv))
    setup_logging(args.verbose)
    console = _make_console(no_color=bool(getattr(args, "no_color", False)))

    # Load bundled baseline first — if this fails we surface a hard error
    # (rc=2) because there is no baseline to compare against.
    try:
        bundled_path, bundled_cfg = _load_bundled_config()
    except ConfigError as exc:
        console.error(f"Error: {exc}")
        return 2

    from .crossmatch import CrossMatch  # noqa: PLC0415 - keeps --help light

    active_path: Path | None = None
    overlays: list[Path] = []
    try:
        # Validates the active configuration exactly as every command loads it.
        CrossMatch(config_file=args.config_file)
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
        return 2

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


@dataclass(frozen=True)
class Command:
    """One subcommand: its help summary, parser, runner and completion kind.

    ``completes`` is what its first positional completes as in the shell
    scripts: ``catalogue``, ``endpoint``, ``shell``, ``command``, ``file``, or
    ``None`` for nothing.
    """

    summary: str
    parser: Callable[[], argparse.ArgumentParser]
    run: Callable[[Sequence[str]], int]
    completes: str | None = None


#: Every subcommand, in help order.  Dispatch, the top-level help and the
#: bash / zsh / fish completion scripts are all generated from this table.
COMMANDS: dict[str, Command] = {
    "match": Command(
        "cross-match catalogues (the default for `xmatcher CAT1 CAT2`)",
        _build_match_subparser,
        _run_match_subcommand,
        "catalogue",
    ),
    "list": Command(
        "list configured catalogues and their aliases", _build_list_subparser, _run_list
    ),
    "describe": Command(
        "show columns & access info for a catalogue",
        _build_describe_subparser,
        _run_simple_describe,
        "catalogue",
    ),
    "discover": Command(
        "browse tables and columns on a remote TAP endpoint",
        _build_discover_subparser,
        _run_discover,
        "endpoint",
    ),
    "search": Command(
        "search every TAP endpoint for tables matching a substring",
        _build_search_subparser,
        _run_search,
    ),
    "adopt": Command(
        "add a remote table or HATS catalogue to your configuration",
        _build_adopt_subparser,
        _run_adopt_subcommand,
        "endpoint",
    ),
    "sync": Command(
        "store a local copy of remote catalogues in the HATS cache",
        _build_sync_subparser,
        _run_sync_subcommand,
        "catalogue",
    ),
    "project-hats": Command(
        "write selected columns to a new HATS catalogue",
        _build_project_hats_subparser,
        _run_project_hats,
        "catalogue",
    ),
    "export-hats": Command(
        "write a HATS catalogue to one Parquet or FITS file",
        _build_export_hats_subparser,
        _run_export_hats,
        "catalogue",
    ),
    "qa-hats": Command(
        "run 6-layer bounded-memory QA on a HATS catalogue",
        _build_qa_hats_subparser,
        _run_qa_hats,
        "file",
    ),
    "qa-match": Command(
        "summarise and check a pairwise match result",
        _build_qa_match_subparser,
        _run_qa_match,
        "file",
    ),
    "convert": Command(
        "convert between FITS, Parquet, HATS and CSV (any direction)",
        _build_convert_subparser,
        _run_convert,
        "file",
    ),
    "completion": Command(
        "emit a shell tab-completion script (bash | zsh | fish)",
        _build_completion_subparser,
        _run_completion,
        "shell",
    ),
    "doctor": Command(
        "report drift between your xmatcher.yaml and the bundled baseline",
        _build_doctor_subparser,
        _run_doctor,
    ),
    "help": Command(
        "show the help of xmatcher or of one command", _build_help_subparser, _run_help, "command"
    ),
}
SUBCOMMANDS = tuple(COMMANDS)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``xmatcher`` console script and ``python -m xmatcher``.

    Dispatch rules (in order):

    * ``xmatcher --help`` / ``xmatcher -h``  → top-level help blurb showing the
      subcommands and a few examples (via :func:`_build_top_parser`).
    * ``xmatcher --version``            → handled natively by every parser
      via ``argparse``'s ``action="version"`` (prints version, exits 0).
    * ``xmatcher <subcommand> …``      → the :data:`COMMANDS` entry's parser
      and runner (``xmatcher help [COMMAND]`` prints a help text).
    * Anything else                    → defaults to the ``match`` subcommand
      so ``xmatcher cat1 cat2`` works directly without an explicit ``match``
      keyword.
    """
    argv_list = list(argv) if argv is not None else sys.argv[1:]

    if any(t in ("-h", "--help") for t in argv_list):
        cmd_peek, _ = _split_subcommand(argv_list)
        if cmd_peek is None:
            parser = _build_top_parser()
            try:
                parser.parse_args(argv_list)
            except SystemExit:
                raise
            return 0

    cmd, remaining = _split_subcommand(argv_list)
    if cmd is None:
        return _run_match_subcommand(argv_list)
    return COMMANDS[cmd].run(remaining)


if __name__ == "__main__":
    sys.exit(main())
