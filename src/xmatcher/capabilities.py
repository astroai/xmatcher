"""What each execution path honours: the one engine capability matrix.

Every engine gate reads this table: the in-memory engines, the
bounded-memory spill, HATS-native partitioned matching, ``ray-union``,
``ray-anchor``, the sequential, FoF and N-way multi-catalogue paths, and the
server-side CDS XMatch and TAP joins.  A path lists the request features it
limits (allowed values, or "must be off") with the reason; every other
feature it honours.

What a gap does depends on the path (:attr:`Path.on_gap`):

``"raise"``
    The request asked for this path, which cannot run it: an error.  Another
    engine is never substituted for the one asked for.
``"reroute"``
    An internal optimisation gives way to a general path that honours the
    request in full (server-side joins to a download, HATS-native pixel tasks
    to a global match): logged, never an error.

:func:`first_gap` returns the first feature a path cannot honour.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from .exceptions import OptionError

if TYPE_CHECKING:
    from .matchers import MatchSpec
    from .request import MatchRequest
    from .sources import CatalogueSource

logger = logging.getLogger(__name__)

SCORING_MATCHERS = frozenset({"likelihood-ratio", "ml", "xgb", "auf", "macauff"})

# Text of a boolean feature in a message; value features read "name='value'".
_FEATURE_TEXT = {
    "target_epoch": "target_epoch",
    "epoch_uncertainty": "target-epoch scaled-positional-errors uncertainty",
    "epoch_errors": "target-epoch uncertainties (match_method other than 'angular-separation', or pm_prior)",
    "pm_prior": "pm_prior",
    "pairwise_epochs": "pairwise_epochs",
    "prior_columns": "prior_columns",
    "probabilistic": "probabilistic scoring",
    "extra_distance_columns": "extra_distance_columns",
    "post_match_filter": "post_match_filter",
    "filtered_unmatched": "post_match_filter with keep_rows other than 'matched'",
    "distance_all_sources": "extra_distance_columns with keep_rows='all-sources'",
    "diagnostics": "diagnostics",
    "id_join": "id_join",
    "columns": "columns_N",
    "region": "a region (cone_ra_deg, cone_dec_deg, cone_radius_deg)",
    "memory_budget": "memory_budget_bytes",
}
_VALUE_FEATURES = ("match_method", "matches", "keep_rows")


@dataclass(frozen=True)
class Limit:
    """The values of one feature a path honours, and why it honours no other."""

    allowed: frozenset[Any]
    reason: str


def _only(values: set[Any] | frozenset[Any], reason: str) -> Limit:
    return Limit(frozenset(values), reason)


def _off(reason: str) -> Limit:
    return Limit(frozenset({False}), reason)


@dataclass(frozen=True)
class Path:
    """An execution path, the features it limits, and what a gap does."""

    name: str
    label: str
    on_gap: Literal["raise", "reroute"]
    limits: Mapping[str, Limit]
    instead: str = ""
    """What runs instead on a ``reroute`` gap."""


@dataclass(frozen=True)
class Gap:
    """A feature a path cannot honour."""

    path: Path
    feature: str
    value: Any
    reason: str

    def message(self) -> str:
        if self.feature in _VALUE_FEATURES:
            text = f"{self.feature}={self.value!r}"
        else:
            text = _FEATURE_TEXT.get(self.feature, self.feature)
        return f"{self.path.label} cannot honor {text}: {self.reason}"


_WHOLE = "whole-catalogue statistics"
_RAY_ONLY = "use a pairwise or sequential engine for it"


def _server(service: str) -> dict[str, Limit]:
    return {
        "match_method": _only({"angular-separation"}, f"{service} matches positions only"),
        "matches": _only({"all"}, f"{service} returns every pair within the radius"),
        "keep_rows": _only({"matched"}, f"{service} returns matched pairs only"),
        "id_join": _off(f"{service} matches positions"),
        "target_epoch": _off(f"{service} matches the catalogue positions"),
        "pm_prior": _off(f"{service} matches the catalogue positions"),
        "pairwise_epochs": _off(f"{service} matches the catalogue positions"),
        "prior_columns": _off(f"{service} has no priors"),
        "probabilistic": _off(f"{service} has no probabilistic scoring"),
        "extra_distance_columns": _off(f"{service} has no extra distance terms"),
        "post_match_filter": _off(f"{service} filters nothing"),
        "diagnostics": _off(f"{service} returns no candidate counts"),
        "columns": _off(f"{service} returns every column"),
        "region": _off(f"{service} matches the whole table"),
    }


_LR_ASSOCIATION = _only(
    {
        "angular-separation",
        "scaled-positional-errors",
        "error-ellipse",
        "ml",
        "xgb",
        "auf",
        "macauff",
    },
    "match_method='likelihood-ratio' runs torchsky's association, which searches with each pair's own gate",
)

PATHS: dict[str, Path] = {
    path.name: path
    for path in (
        Path("fast", "engine='fast'", "raise", {}),
        Path("torchsky", "engine='torchsky'", "raise", {}),
        Path(
            "astropy",
            "engine='astropy'",
            "raise",
            {"match_method": _LR_ASSOCIATION},
        ),
        Path(
            "ray",
            "engine='ray'",
            "raise",
            {"match_method": _LR_ASSOCIATION},
        ),
        Path(
            "stilts",
            "engine='stilts'",
            "raise",
            {
                "match_method": _only(
                    {"angular-separation", "scaled-positional-errors"},
                    "tmatch2 has no elliptical or scoring matcher",
                ),
                "pairwise_epochs": _off("tmatch2 does not move rows per pair"),
                "extra_distance_columns": _off("tmatch2 has no extra distance terms"),
            },
        ),
        Path(
            "spill",
            "bounded-memory matching",
            "raise",
            {
                "id_join": _off("an ID join has no sky partition"),
                "keep_rows": _only(
                    {"matched", "all-sources"},
                    "the zone writer emits inner and full-outer joins",
                ),
                "match_method": _only(
                    {"angular-separation", "scaled-positional-errors"},
                    f"zone halos need a radial error bound, and scoring matchers need {_WHOLE}",
                ),
                "matches": _only(
                    {"best", "all"},
                    "unique and mutual are one-to-one over the whole candidate set",
                ),
                "pairwise_epochs": _off("per-pair epochs have no zone halo"),
                "prior_columns": _off(f"priors are {_WHOLE}"),
                "probabilistic": _off(f"probabilistic scoring uses {_WHOLE}"),
                "extra_distance_columns": _off(f"their z-scores use {_WHOLE}"),
                "post_match_filter": _off("it is not applied across zones"),
                "diagnostics": _off("they count candidates across zones"),
            },
        ),
        Path(
            "non-local",
            "matching HATS or remote inputs",
            "raise",
            {
                "memory_budget": _off(
                    "the budget bounds the local CSV/Parquet spill; HATS pixels and "
                    "remote rows are read in memory"
                ),
            },
        ),
        Path(
            "hats-input",
            "matching HATS inputs",
            "raise",
            {"columns": _off("HATS pixels are read whole; select the columns of the result")},
        ),
        Path(
            "hats-native",
            "HATS-native partitioned matching",
            "reroute",
            {
                "match_method": _only(
                    {"angular-separation", "scaled-positional-errors", "error-ellipse"},
                    f"scoring matchers fit {_WHOLE}",
                ),
                "prior_columns": _off(f"priors are {_WHOLE}"),
                "probabilistic": _off(f"probabilistic scoring uses {_WHOLE}"),
                "extra_distance_columns": _off(f"their z-scores use {_WHOLE}"),
                "diagnostics": _off("they count candidates over the whole catalogue"),
                "pairwise_epochs": _off("no pixel margin bounds per-pair epoch motion yet"),
            },
            instead="a global match of the materialised catalogues",
        ),
        Path(
            "ray-union",
            "engine='ray-union'",
            "raise",
            {
                "id_join": _off(_RAY_ONLY),
                "match_method": _only(
                    {"angular-separation", "scaled-positional-errors", "error-ellipse"},
                    f"scoring matchers need {_WHOLE}",
                ),
                "matches": _only({"all"}, "it enumerates every counterpart combination"),
                "keep_rows": _only({"all-sources"}, "it writes a full-outer union"),
                "pairwise_epochs": _off("it aligns every catalogue to one target_epoch"),
                "prior_columns": _off(_RAY_ONLY),
                "probabilistic": _off(_RAY_ONLY),
                "extra_distance_columns": _off(_RAY_ONLY),
                "post_match_filter": _off(_RAY_ONLY),
                "diagnostics": _off(_RAY_ONLY),
                "columns": _off("it writes every column of every catalogue"),
                "region": _off("it joins the whole sky"),
                "memory_budget": _off("its tasks size themselves (chunk_memory_gib)"),
            },
        ),
        Path(
            "ray-anchor",
            "engine='ray-anchor'",
            "raise",
            {
                "id_join": _off(_RAY_ONLY),
                "match_method": _only(
                    {"angular-separation"}, "it ranks counterparts by separation"
                ),
                "matches": _only({"best"}, "it keeps the best counterpart per survey"),
                "keep_rows": _only({"all-from-1"}, "it keeps every anchor row (a left join)"),
                "pm_prior": _off("its anchor cones are sized from measured motion"),
                "pairwise_epochs": _off("it aligns every catalogue to one target_epoch"),
                "prior_columns": _off(_RAY_ONLY),
                "probabilistic": _off(_RAY_ONLY),
                "extra_distance_columns": _off(_RAY_ONLY),
                "post_match_filter": _off(_RAY_ONLY),
                "diagnostics": _off(_RAY_ONLY),
                "columns": _off("it writes its own anchor-join columns"),
                "region": _off("it joins the whole sky"),
                "memory_budget": _off("its tasks size themselves (task_rows)"),
            },
        ),
        Path(
            "sequential",
            "sequential multi-catalogue matching",
            "raise",
            {
                "pairwise_epochs": _off("each step matches an accumulated row, not one pair"),
                "keep_rows": _only(
                    {"matched", "all-from-1", "unmatched-1", "all-sources"},
                    "each later catalogue is matched against the rows kept so far",
                ),
                "filtered_unmatched": _off(
                    "it filters the finished rows, where a missing counterpart is null, and "
                    "would drop rows that keep_rows keeps; filter the result instead"
                ),
                "distance_all_sources": _off(
                    "a source missing from catalogue 1 has no value to compare in the later ones"
                ),
                "diagnostics": _off(
                    "from the third catalogue on, only the rows kept so far would be counted"
                ),
                "memory_budget": _off(
                    "the chain has no spill; a two-catalogue crossmatch or union_match "
                    "spills, and ray-union joins N catalogues out of core"
                ),
            },
        ),
        Path(
            "lr-association",
            "match_method='likelihood-ratio' with more than two catalogues",
            "raise",
            {
                "keep_rows": _only(
                    {"matched", "all-from-1"},
                    "the N-way association keeps the matched or every primary row",
                ),
                "prior_columns": _off(
                    "it scores with likelihood ratios; nway_match takes same-band prior_columns"
                ),
                "probabilistic": _off("it scores with likelihood ratios"),
                "extra_distance_columns": _off("it scores with likelihood ratios"),
                "post_match_filter": _off("it filters no pairs"),
                "diagnostics": _off("it reports associations, not candidate counts"),
                "columns": _off("it returns every column; select the columns of the result"),
            },
        ),
        Path(
            "fof",
            "fof_match",
            "raise",
            {
                "matches": _only({"all"}, "it links every pair within the radius"),
                "match_method": _only(
                    {"angular-separation", "scaled-positional-errors", "error-ellipse"},
                    "it links every pair, whatever its score",
                ),
                "pairwise_epochs": _off("it aligns every catalogue to one target_epoch"),
                "diagnostics": _off("it reports bundles, not candidate counts"),
            },
        ),
        Path(
            "nway",
            "nway_match",
            "raise",
            {
                "pairwise_epochs": _off("it aligns every catalogue to one target_epoch"),
                "diagnostics": _off("it reports associations, not candidate counts"),
            },
        ),
        Path(
            "cds-server",
            "CDS XMatch",
            "reroute",
            _server("the CDS XMatch service"),
            instead="a download of the remote rows matched locally",
        ),
        Path(
            "tap-server",
            "tap_self_join",
            "reroute",
            _server("an ADQL self-join"),
            instead="a download of both tables matched locally",
        ),
    )
}


_MIRRORED = frozenset({"ray-union", "ray-anchor"})
#: The options that only some paths read, with those paths.
_OPTION_PATHS: dict[str, frozenset[str]] = {
    **dict.fromkeys(
        (
            "no_sync",
            "force_sync",
            "rate_limit_rps",
            "sync_workers",
            "cache_root",
            "fresh_after",
            "min_free_gib",
            "task_rows",
            "chunk_memory_gib",
            "task_memory_scale",
        ),
        _MIRRORED,
    ),
    **dict.fromkeys(("max_combinations_per_source", "retries"), frozenset({"ray-union"})),
    **dict.fromkeys(
        ("anchor_id_name", "anchor_partitions", "read_threads"),
        frozenset({"ray-anchor"}),
    ),
}


def require_read(path: str, params: Mapping[str, Any]) -> None:
    """Raise when ``params`` sets an option that ``path`` does not read."""
    from .request import MATCH_OPTIONS  # noqa: PLC0415 - request imports this module

    for option, readers in _OPTION_PATHS.items():
        value = params.get(option)
        if path in readers or value is None or value == MATCH_OPTIONS[option][1]:
            continue
        engines = " and ".join(f"engine={name!r}" for name in sorted(readers, reverse=True))
        raise OptionError(f"{option} has no effect here; it is an option of {engines}.")


def spec_features(spec: MatchSpec) -> dict[str, Any]:
    """The features of one :class:`~xmatcher.matchers.MatchSpec`."""
    epoch = spec.target_epoch is not None
    return {
        "match_method": spec.match_method,
        "matches": spec.matches,
        "keep_rows": spec.keep_rows,
        "target_epoch": epoch,
        "epoch_uncertainty": epoch and spec.match_method == "scaled-positional-errors",
        "epoch_errors": epoch and (spec.match_method != "angular-separation" or spec.pm_prior),
        "pm_prior": spec.pm_prior,
        "pairwise_epochs": spec.pairwise_epochs,
        "prior_columns": bool(spec.prior_columns),
        "probabilistic": spec.probabilistic,
        "extra_distance_columns": bool(spec.extra_distance_columns),
        "post_match_filter": bool(spec.post_match_filter),
        "filtered_unmatched": bool(spec.post_match_filter) and spec.keep_rows != "matched",
        "distance_all_sources": bool(spec.extra_distance_columns)
        and spec.keep_rows == "all-sources",
        "diagnostics": spec.diagnostics,
    }


def request_features(req: MatchRequest, *, columns: bool | None = None) -> dict[str, Any]:
    """The features of a :class:`~xmatcher.request.MatchRequest`.

    ``columns`` overrides the request's own ``columns_1``/``columns_2`` (a
    multi-catalogue caller passes whether any ``columns_N`` is set).
    """
    return {
        **spec_features(req.spec),
        "probabilistic": req.spec.probabilistic or req.probabilistic,
        "id_join": req.id_join,
        "columns": bool(req.side1.columns or req.side2.columns) if columns is None else columns,
        "region": any(
            value is not None for value in (req.cone_ra_deg, req.cone_dec_deg, req.cone_radius_deg)
        ),
        "memory_budget": req.memory_budget_bytes is not None,
    }


def first_gap(path: str, features: Mapping[str, Any]) -> Gap | None:
    """The first of ``features`` that ``path`` cannot honour, or ``None``.

    Only the features given are checked, in the order of the path's limits.
    """
    entry = PATHS[path]
    for feature, limit in entry.limits.items():
        if feature in features and features[feature] not in limit.allowed:
            return Gap(entry, feature, features[feature], limit.reason)
    return None


def require(
    path: str, features: Mapping[str, Any], *, error: type[Exception] = OptionError
) -> None:
    """Raise ``error`` when ``path`` cannot honour one of ``features``.

    A gap is an option combination the path does not run: an
    :class:`~xmatcher.OptionError` (a usage error, CLI exit status 2).
    """
    gap = first_gap(path, features)
    if gap is not None:
        raise error(gap.message())


def reroutes(path: str, features: Mapping[str, Any]) -> bool:
    """Whether ``path`` gives way to its general stand-in for ``features`` (logged).

    Only a ``reroute`` path has one; a gap of any other path raises.
    """
    gap = first_gap(path, features)
    if gap is None:
        return False
    if gap.path.on_gap == "raise":
        raise OptionError(gap.message())
    logger.info("%s; running %s instead.", gap.message(), gap.path.instead)
    return True


def method_path(method: str, engine: str | None) -> str:
    """The path a ``CrossMatch`` method takes for ``engine``, for an early check."""
    engine = str(engine or "").lower()
    if engine in ("ray-union", "ray-anchor"):
        return engine
    return {
        "anchor_match": "ray-anchor",
        "fof_match": "fof",
        "nway_match": "nway",
        "crossmatch_multi": "sequential",
        "union_match": "sequential",
    }.get(method, "fast")


def remote_union(sources: Iterable[CatalogueSource], params: Mapping[str, Any]) -> bool:
    """Whether ``union_match`` runs a full-sky union of remote surveys as ``ray-union``.

    With no region the sequential path has no local footprint to download
    around, so a union of remote surveys only (TAP or CDS tables, remote HATS
    URIs) with ``engine='auto'`` mirrors the full tables and joins them with
    ``ray-union``.  An explicit engine or a region keeps the sequential path.
    ``sources`` is consumed lazily: the first local source decides.
    """
    from .sources import is_remote_hats_uri  # noqa: PLC0415 - sources imports this module's users

    if str(params.get("engine") or "auto").lower() != "auto" or any(
        params.get(key) is not None for key in ("cone_ra_deg", "cone_dec_deg", "cone_radius_deg")
    ):
        return False
    return all(
        not src.is_local
        and not (src.access_method == "hats" and not is_remote_hats_uri(src.access_identifier))
        for src in sources
    )
