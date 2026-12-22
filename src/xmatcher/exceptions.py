"""Custom exceptions raised by the xmatcher package.

Every public exception is documented in :mod:`xmatcher.__init__` and inherits
from :class:`CrossMatchError` so callers can catch the full family with a
single ``except CrossMatchError``. Exceptions that are never raised by the
current implementation have been pruned to keep the surface honest.

:class:`InputError` carries an optional ``source`` attribute — the user-supplied
identifier that triggered the failure — so the CLI's error handler can offer
"did you mean?" suggestions without regex-parsing the rendered message.
"""

from __future__ import annotations


class CrossMatchError(Exception):
    """Base class for every public xmatcher exception.

    Subclasses may attach an optional ``source`` attribute — the
    user-supplied identifier that triggered the failure — so the CLI's
    error handler can offer "did you mean?" suggestions.
    """

    source: str | None = None


class ConfigError(CrossMatchError):
    """Raised when the YAML config is missing, malformed, or invalid."""


class InputError(CrossMatchError):
    """Raised when an input file/frame is unreadable or unusable.

    The optional ``source`` attribute (keyword-only) holds the user-supplied
    identifier that triggered the failure, when one is available. The CLI's
    error-handler uses it to render a "did you mean?" suggestion against the
    known catalogue name space without having to regex-parse the message.
    """

    def __init__(self, message: str, *, source: str | None = None) -> None:
        super().__init__(message)
        self.source = source


class OptionError(CrossMatchError, ValueError):
    """Raised when a match option has an invalid value or combination.

    Also a :class:`ValueError`, the conventional type for a bad argument value.
    """


class UnknownOptionError(CrossMatchError, TypeError):
    """Raised when a match method receives a keyword parameter it does not read.

    Also a :class:`TypeError`, as Python raises for an unexpected keyword.
    """


class TapError(CrossMatchError):
    """Raised when a TAP query (ADQL) or sync/async job fails."""


class ArchiveUnreachableError(TapError):
    """Raised when an archive's server accepts no connection.

    ``host`` is the server's name.
    """

    def __init__(self, host: str, hint: str = "") -> None:
        super().__init__(
            f"No connection to {host}: its server is down, or this computer is offline.{hint}"
        )
        self.host = host


class StiltsError(CrossMatchError):
    """Raised when the STILTS subprocess fails or is not available."""


class ReadOnlyRootError(ConfigError):
    """Raised when a write would land inside a read-only (community) root.

    Community HATS trees under configured ``community_roots`` are read in
    place and never written: no sync, replica, registry snapshot, cache
    index or output may be created under them.
    """
