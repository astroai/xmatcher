"""Helpers every ``xmatcher`` subcommand shares: console, progress, argparse types, errors.

Keep this module free of polars/numpy/astropy: ``xmatcher --help`` and usage
errors must not pay for the match stack.  Heavy modules are imported where a
command needs them.
"""

from __future__ import annotations

import argparse
import difflib
import logging
import math
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from .. import __version__
from ..exceptions import (
    ConfigError,
    CrossMatchError,
    OptionError,
    UnknownCatalogueError,
    UnknownOptionError,
)

if TYPE_CHECKING:
    from ..crossmatch import CrossMatch
    from ..resolver import CatalogueResolver

logger = logging.getLogger(__name__)

#: Exit statuses of every subcommand.  A check command (``qa-hats``,
#: ``qa-match``, ``doctor``) exits 1 when its check fails.
EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130
#: The reader of standard output went away (``xmatcher ... | head``), as a
#: shell reports a program that SIGPIPE ended.
EXIT_PIPE_CLOSED = 141

# Match ANSI CSI sequences (colour, bold, dim, reset, …).  Used by the
# ``pad`` / ``visible_len`` helpers so column widths in coloured tables
# stay aligned on a real terminal.
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


class HelpFormatter(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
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


class Parser(argparse.ArgumentParser):
    """Reports a usage error in one line, naming the option that was probably meant."""

    def parse_args(self, args=None, namespace=None) -> Any:  # type: ignore[override]
        parsed, extra = self.parse_known_args(args, namespace)
        if extra:
            self.error(self._unknown(extra))
        return parsed

    def _unknown(self, extra: Sequence[str]) -> str:
        option = next((item.partition("=")[0] for item in extra if item.startswith("-")), None)
        if option is None:
            return f"unexpected argument {extra[0]!r}"
        known = [name for name in self._option_string_actions if name.startswith("--")]
        close = difflib.get_close_matches(option, known, n=2, cutoff=0.75)
        word = option.lstrip("-")
        if len(word) > 2:
            close += [name for name in known if word in name and name not in close]
        hint = f"; did you mean {' or '.join(close[:3])}?" if close else ""
        return f"unknown option {option}{hint}"

    def error(self, message: str) -> NoReturn:
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\nSee `{self.prog} --help`.\n")


def new_parser(prog: str, **kwargs) -> argparse.ArgumentParser:
    """An ``ArgumentParser`` for one subcommand.

    Abbreviated long options are refused: a prefix such as ``--match-radius``
    would otherwise be a hidden second spelling of ``--radius-arcsec``.
    """
    kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
    return Parser(prog=prog, allow_abbrev=False, **kwargs)


def visible_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


def pad(s: str, width: int, align: str = "<") -> str:
    """Right/left/centre-pad ``s`` to *visible* ``width`` (ANSI-aware)."""
    pad_needed = max(0, width - visible_len(s))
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
    ``enabled`` is False (non-TTY, CI logs, ``--quiet``).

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


def make_console(no_color: bool = False) -> Console:
    """Construct a :class:`Console` with the user's preference applied.

    Honour ``--no-color``, the ``NO_COLOR`` and ``XMATCHER_NO_COLOR``
    environment variables (presence-based per https://no-color.org/),
    and fall back to auto-detection (TTY on both stdout and stderr).
    """
    if no_color or "NO_COLOR" in os.environ or "XMATCHER_NO_COLOR" in os.environ:
        return Console(enabled=False)
    return Console()


class _RewordedFormatter(logging.Formatter):
    """Log lines in the command's words."""

    def __init__(self, fmt: str, reword: Callable[[str], str]) -> None:
        super().__init__(fmt)
        self._reword = reword

    def format(self, record: logging.LogRecord) -> str:
        return self._reword(super().format(record))


def setup_logging(verbose: int, *, reword: Callable[[str], str] = str) -> None:
    level = logging.WARNING
    if verbose == 1:
        level = logging.INFO
    elif verbose >= 2:
        level = logging.DEBUG
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_RewordedFormatter("%(levelname)s %(name)s: %(message)s", reword))
    logging.basicConfig(level=level, handlers=[handler])


# ────────────────────────────────────────────────────────────────────────────
# Argparse value types: an invalid value is a usage error (exit 2)
# ────────────────────────────────────────────────────────────────────────────


def bounded_float(low: float, high: float, *, low_open: bool = False) -> Callable[[str], float]:
    """Argparse type: a finite float in ``[low, high]`` (``(low, high]`` if *low_open*)."""
    if math.isinf(high):
        wanted = f"a finite number {'above' if low_open else 'of at least'} {low:g}"
    else:
        wanted = f"a number in {'(' if low_open else '['}{low:g}, {high:g}]"

    def parse(raw: str) -> float:
        try:
            value = float(raw)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
        too_low = value <= low if low_open else value < low
        if not math.isfinite(value) or too_low or value > high:
            raise argparse.ArgumentTypeError(f"{raw!r} must be {wanted}")
        return value

    return parse


def positive_int(raw: str) -> int:
    """Argparse type: an integer greater than zero."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{raw!r} must be a positive integer")
    return value


def non_negative_int(raw: str) -> int:
    """Argparse type: an integer >= 0."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid int value: {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"{raw!r} must not be negative")
    return value


def bounded_int(low: int, high: int) -> Callable[[str], int]:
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
non_negative_float = bounded_float(0.0, math.inf)
#: Argparse type: any finite number.
finite_float = bounded_float(-math.inf, math.inf)


def split_csv(value: str | None) -> list[str]:
    """``"a, b,,c"`` → ``["a", "b", "c"]``; ``None`` or blank → ``[]``."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


# ────────────────────────────────────────────────────────────────────────────
# Options, configuration and error handling shared by the runners
# ────────────────────────────────────────────────────────────────────────────


def add_global_options(parser: argparse.ArgumentParser, *, config: bool = True) -> None:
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


def suggest(resolver: CatalogueResolver, name: str, *, n: int = 3) -> str:
    matches = resolver.suggest(name, n=n)
    return f"Did you mean: {', '.join(matches)}?" if matches else ""


def load_catalogues(config_file: str | Path | None, console: Console) -> CatalogueResolver | None:
    """The :class:`CatalogueResolver` of the active configuration, or ``None`` (reported).

    For the commands that only resolve catalogues. A configuration that
    cannot be loaded is a usage error: callers return :data:`EXIT_USAGE`.
    """
    from ..resolver import CatalogueResolver  # noqa: PLC0415 - keeps --help light

    try:
        return CatalogueResolver(config_file)
    except ConfigError as exc:
        console.error(f"Error: {exc}")
        return None


def load_crossmatch(config_file: str | Path | None, console: Console) -> CrossMatch | None:
    """The :class:`CrossMatch` of the active configuration, or ``None`` (reported).

    A configuration that cannot be loaded is a usage error: callers return
    :data:`EXIT_USAGE`.
    """
    from ..crossmatch import CrossMatch  # noqa: PLC0415 - keeps --help light

    try:
        return CrossMatch(config_file=config_file)
    except ConfigError as exc:
        console.error(f"Error: {exc}")
        return None


_KEYWORD_RE = re.compile(
    r"(?<![\w./\-])(?P<name>[a-z][a-z_]*[a-z]\d*)(?:_(?P<n>[1-9]\d*|N|<n>))?"
    r"(?:=(?P<value>'[^']*'|\"[^\"]*\"|[\w.]*\w))?(?![\w(/]|\.\w)"
)


def reword_options(
    message: str, parser: argparse.ArgumentParser, *, numbered: Collection[str] = ()
) -> str:
    """``message`` from the library with its keywords written as ``parser``'s options.

    ``numbered`` are the keywords of one catalogue (``--ra-column-N``). A
    keyword that is also a word (``matches``) is one with a value, or in lower
    case as the first word of the message.
    """
    options = {a.dest: a.option_strings[-1] for a in parser._actions if a.option_strings}

    def option(found: re.Match[str]) -> str:
        name, n, value = found["name"], found["n"], found["value"]
        plain = "_" in name or found.start() == 0
        if name in numbered and (n or (plain and name not in options)):
            text = f"--{name.replace('_', '-')}-{'N' if n in (None, '<n>') else n}"
        elif not n and name in options and (plain or value):
            text = options[name]
        else:
            return found[0]
        if value is None or value == "True":
            return text
        return f"{text} {value.strip(chr(39) + chr(34))}"

    return _KEYWORD_RE.sub(option, message)


def pipe_closed() -> int:
    """End quietly once the reader of standard output is gone; the exit status."""
    # What is still buffered has nowhere to go: the interpreter flushes it on exit.
    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return EXIT_PIPE_CLOSED


def guarded(
    resolver: CatalogueResolver | None,
    console: Console,
    body: Callable[[], int],
    *,
    reword: Callable[[str], str] = str,
) -> int:
    """Run ``body()`` with the CLI's standard exception handlers and exit statuses.

    An invalid option value or combination that the library detects
    (:class:`~xmatcher.OptionError`, :class:`~xmatcher.UnknownOptionError`)
    is a usage error (2); any other :class:`~xmatcher.CrossMatchError`, an
    I/O error or an unexpected exception is a failure (1); an interrupt is
    130.  argparse's ``SystemExit`` (``-h``, ``--version``, usage errors) and a
    closed output pipe pass through. An error naming an unknown source gets a "did you
    mean" hint from ``resolver``'s catalogue names. ``reword`` turns the
    library's messages into the command's words.
    """
    try:
        return body()
    except (OptionError, UnknownOptionError) as exc:
        console.error(f"Error: {reword(str(exc))}")
        return EXIT_USAGE
    except CrossMatchError as exc:
        console.error(f"Error: {reword(str(exc))}")
        unknown = isinstance(exc, UnknownCatalogueError) and exc.source
        hint = suggest(resolver, unknown) if resolver is not None and unknown else ""
        if hint:
            console.hint(f"  {hint}")
        return EXIT_FAILURE
    except KeyboardInterrupt:
        console.error("Interrupted.")
        return EXIT_INTERRUPTED
    except (SystemExit, BrokenPipeError):
        raise
    except OSError as exc:
        # Missing inputs, permission problems and unreadable files are
        # user-path mistakes: report them without a traceback.
        logger.debug("I/O error", exc_info=True)
        console.error(f"Error: {exc}")
        return EXIT_FAILURE
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error")
        console.error(f"Unexpected error: {exc}")
        return EXIT_FAILURE
