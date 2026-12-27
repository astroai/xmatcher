"""``xmatcher match --plan``: what a match would read and write, without matching it.

The plan resolves every input as the match would, then reports the route the
match takes, the columns each catalogue is read for, row counts and sizes,
and the output schema.  The schema comes from running the same match method
on empty copies of the local inputs, so it is the schema the run writes; it
is unknown (``None``, with the reason) for remote or HATS inputs and for the
distributed engines, whose columns are only known when they run.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..exceptions import InputError, OptionError, UnknownOptionError
from ..tap import shown_url
from .common import Console

if TYPE_CHECKING:
    from ..crossmatch import CrossMatch
    from ..sources import CatalogueSource

_FILE_SUFFIXES = frozenset({".parquet", ".csv", ".tsv", ".tab"})


def _kind(src: CatalogueSource) -> str:
    if src.is_local:
        return "file" if src.path is not None else "frame"
    if src.access_method == "hats":
        return "hats" if src.path is not None else "remote hats"
    return str(src.access_method or "remote")


def _hats_properties(src: CatalogueSource) -> dict[str, str]:
    from ..community import read_properties  # noqa: PLC0415

    return (read_properties(src.path) or {}) if src.path is not None else {}


def _rows(src: CatalogueSource) -> int | None:
    """The input's row count, from metadata where the format has it."""
    from ..io_utils import count_rows  # noqa: PLC0415

    return count_rows(src.path) if src.path is not None else src.expected_hats_nrows


def _file_bytes(src: CatalogueSource) -> int | None:
    if src.is_local and src.path is not None:
        return src.path.stat().st_size
    if src.access_method == "hats":
        estsize = _hats_properties(src).get("hats_estsize")  # kiB
        if estsize is not None:
            return int(float(estsize) * 1024)
    return None


def _output_schema(
    cm: CrossMatch,
    sources: Sequence[CatalogueSource],
    op: str,
    params: dict[str, Any],
    route: str,
    output_file: str | None,
) -> tuple[list[dict[str, str]] | None, str | None]:
    """``(columns, None)``, or ``(None, why the columns are not known yet)``."""
    import polars as pl  # noqa: PLC0415

    from ..crossmatch import _is_hats_output  # noqa: PLC0415
    from ..hats_export import HEALPIX29, scan_hats  # noqa: PLC0415
    from .match import run_match  # noqa: PLC0415

    if route in ("ray-union", "ray-anchor"):
        return None, f"engine {route} names its columns when it runs"
    if not all(src.is_local and src.path is not None for src in sources):
        return None, "remote and HATS inputs: the columns are known when the match runs"
    schema_params = {name: value for name, value in params.items() if name != "hats_split_rows"}
    if schema_params.get("engine") == "stilts":
        schema_params["engine"] = "fast"  # same columns; STILTS needs Java
    package_logger = logging.getLogger("xmatcher")
    level = package_logger.level
    with tempfile.TemporaryDirectory(prefix="xmatcher-plan-") as tmp:
        empties = []
        for i, src in enumerate(sources, start=1):
            assert src.path is not None
            target = Path(tmp) / str(i) / f"{src.path.stem}.parquet"
            target.parent.mkdir()
            pl.DataFrame(schema=src.schema()).write_parquet(target)
            empties.append(str(target))
        # A HATS output is written for real: it can gain the _union_ra, _union_dec columns.
        written = str(Path(tmp) / "out.hats") if _is_hats_output(output_file or "") else None
        # The empty run's warnings (nothing to train on, no pairs) are not the run's.
        package_logger.setLevel(logging.ERROR)
        try:
            result = run_match(cm, empties, op, schema_params, output_file=written)
            schema = (scan_hats(written) if written else result.lazy()).collect_schema()
        except (OptionError, UnknownOptionError, InputError):
            raise  # the run would fail in the same way
        except Exception as exc:  # noqa: BLE001 - reported in the plan
            return None, f"not derived: {exc}"
        finally:
            package_logger.setLevel(level)
    columns = [{"name": name, "dtype": str(dtype)} for name, dtype in schema.items()]
    if written and route == "spill" and HEALPIX29 not in schema:
        columns.append({"name": HEALPIX29, "dtype": "Int64"})  # its writer adds the index
    return columns, None


def _route(
    cm: CrossMatch,
    op: str,
    params: dict[str, Any],
    req: Any,
    catalogues: Sequence[str],
    sources: Sequence[CatalogueSource],
    output_file: str | None,
) -> str:
    """The path ``op`` takes: the same decisions the match methods make."""
    from .. import capabilities  # noqa: PLC0415
    from ..crossmatch import _ray_union_takes  # noqa: PLC0415

    engine = str(params.get("engine") or "auto").lower()
    if engine in ("ray-union", "ray-anchor"):
        return engine
    if op == "crossmatch":
        return cm._match_route(req, sources[0], sources[1])
    if op == "union_match" and capabilities.remote_union(sources, params):
        return "ray-union"
    if (
        engine == "ray"
        and op in ("union_match", "crossmatch_multi")
        and _ray_union_takes(list(catalogues), output_file, params, union_match=op == "union_match")
    ):
        return "ray-union"
    if (
        op == "crossmatch_multi"
        and req.spec.match_method == "likelihood-ratio"
        and len(catalogues) > 2
    ):
        return "nway"  # likelihood ratios of three or more catalogues: one N-way association
    return {"fof_match": "fof", "nway_match": "nway"}.get(op, "sequential")


def build_plan(
    cm: CrossMatch,
    catalogues: Sequence[str],
    op: str,
    params: dict[str, Any],
    *,
    output_file: str | None,
) -> dict[str, Any]:
    """The plan of ``op`` on ``catalogues`` with ``params``: a JSON-ready record.

    What the run would refuse before it reads the catalogues' rows raises the same error here.
    """
    from ..crossmatch import (  # noqa: PLC0415
        _around,
        _check_ray_output,
        _check_sources,
        _region_needed,
        _side_overrides,
    )
    from ..io_utils import check_output, output_path  # noqa: PLC0415
    from ..matchers import match_columns  # noqa: PLC0415
    from ..out_of_core import preflight_request, projected_input_bytes  # noqa: PLC0415
    from ..request import MatchRequest, SideOverrides, check_match_params  # noqa: PLC0415

    check_match_params(params, method=op, n_catalogues=len(catalogues), output_file=output_file)
    pair_params = {
        key: value
        for key, value in params.items()
        if not (key.rsplit("_", 1)[-1].isdigit() and int(key.rsplit("_", 1)[-1]) > 2)
    }
    req = MatchRequest._from_checked_params(
        catalogues[0], catalogues[1], output_file=output_file, **pair_params
    )
    preflight_request(req)
    sources = [
        cm.catalogues.resolve_source(cat, _side_overrides(params, i))
        for i, cat in enumerate(catalogues, 1)
    ]
    region = params.get("cone_ra_deg") is not None
    _check_sources(
        sources,
        output_file=output_file,
        region=region,
        endpoint=params.get("endpoint"),
        target_epoch=req.spec.target_epoch,
        id_join=req.id_join,
        pairwise_epochs=req.spec.pairwise_epochs,
    )
    route = _route(cm, op, params, req, catalogues, sources, output_file)
    if route in ("ray-union", "ray-anchor"):
        if output_file is None:
            raise OptionError(f"engine={route!r} writes a HATS directory: give -o <out>.hats.")
        _check_ray_output(output_file, route)
    elif output_file is not None:
        check_output(output_file)
    if route in ("download", "sequential", "fof", "nway") and not region:
        remote = [src for src in sources if src.access_method in ("tap", "cds_xmatch")]
        if remote and not _around(sources, every=True):
            raise _region_needed(remote[0])

    # First: an option the match refuses is refused here with the match's own message.
    columns, note = _output_schema(cm, sources, op, params, route, output_file)
    inputs = []
    for i, (cat, src) in enumerate(zip(catalogues, sources, strict=True), start=1):
        side = 0 if i == 1 else 1
        lr_column = params.get(f"lr_magnitude_column_{i}") or params.get("lr_magnitude_column")
        spec = replace(req.spec, lr_magnitude_column=lr_column) if side else req.spec
        overrides = SideOverrides.from_params(params, i)
        file_bytes = _file_bytes(src)
        read_bytes = file_bytes
        if src.is_local and src.path is not None and src.path.suffix.lower() in _FILE_SUFFIXES:
            # Parquet and CSV scans read only the selected columns.
            read_bytes = projected_input_bytes(src, overrides, spec, side=side)
        id_column = overrides.id_column or src.id_column
        inputs.append(
            {
                "catalogue": i,
                "input": cat,
                "name": src.name,
                "kind": _kind(src),
                "location": str(src.path)
                if src.path is not None
                else shown_url(src.access_identifier),
                "tap_url": shown_url(src.tap_url) or None,
                "ra_column": src.ra_column,
                "dec_column": src.dec_column,
                "id_column": id_column,
                "frame": src.frame,
                "epoch": src.epoch,
                "match_columns": (
                    {id_column: "identifier"}
                    if req.id_join and id_column
                    else match_columns(src, spec, side=side)
                ),
                "columns": overrides.columns or (None if src.is_local else src.default_columns),
                "rows": _rows(src),
                "file_bytes": file_bytes,
                "read_bytes": read_bytes,
            }
        )

    output: dict[str, Any] = {
        "path": output_file,
        "format": _output_format(output_file),
        # VOSpace is not asked: opening it can create the container.
        "exists": (
            None
            if (output_file or "").startswith("vos:")
            else bool(output_file) and output_path(str(output_file)).exists()
        ),
        "columns": columns,
        "columns_note": note,
    }
    known = [item["read_bytes"] for item in inputs]
    return {
        "operation": op,
        "engine": str(params.get("engine") or "auto"),
        "route": route,
        "radius_arcsec": params.get("radius_arcsec"),
        "inputs": inputs,
        "read_bytes": sum(known) if None not in known else None,
        "output": output,
        "warnings": [],
    }


def _output_format(output_file: str | None) -> str:
    if not output_file:
        return "csv (standard output)"
    suffix = Path(output_file).suffix.lower().lstrip(".")
    return suffix or "hats"


def _size(n: int | None) -> str:
    if n is None:
        return "unknown size"
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{n} B"  # pragma: no cover - the loop returns


def print_plan(plan: dict[str, Any], console: Console) -> None:
    """Print ``plan`` for a reader, on standard output."""

    def line(text: str = "") -> None:
        print(text)

    line(f"Plan: {plan['operation']} with engine {plan['engine']}, route {plan['route']}")
    for item in plan["inputs"]:
        rows = "unknown rows" if item["rows"] is None else f"{item['rows']:,} rows"
        line(
            f"  catalogue {item['catalogue']}: {item['input']} ({item['kind']}"
            f"{', ' + item['location'] if item['location'] else ''})"
        )
        line(f"    {rows}, {_size(item['file_bytes'])}; reads ~{_size(item['read_bytes'])}")
        if "identifier" not in item["match_columns"].values():
            line(f"    position: {item['ra_column']}, {item['dec_column']}")
        reads = ", ".join(f"{name} ({role})" for name, role in item["match_columns"].items())
        line(f"    match columns: {reads or 'none'}")
        line(f"    keeps: {', '.join(item['columns']) if item['columns'] else 'all columns'}")
    output = plan["output"]
    exists = " (exists; replaced)" if output["exists"] else ""
    if output["path"]:
        line(f"  output: {output['path']} ({output['format']}){exists}")
    else:
        line("  output: CSV on standard output")
    if output["columns"] is None:
        line(f"    columns: unknown ({output['columns_note']})")
    else:
        line(f"    {len(output['columns'])} columns:")
        for column in output["columns"]:
            line(f"      {column['name']}: {column['dtype']}")
    for warning in plan["warnings"]:
        console.error(f"Warning: {warning}")
    console.hint("Nothing was matched (--plan).")
