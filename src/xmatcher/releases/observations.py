"""Lazy measurement ledgers and immutable, source-preserving Parquet releases.

Mappings describe upstream columns; they do not assert physical identity or
reduce conflicting evidence. No survey conventions are guessed here.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import polars as pl

from ..astro_utils import JYEAR_PLAUSIBLE_RANGE, epoch_jyear_expr, implausible_epochs_error
from ..inputs import check_units
from ..sources import CatalogueSource
from .release_io import (
    DistinctKeys,
    ReleaseError,
    content_id,
    count_rows,
    file_sha256,
    json_object,
    json_text,
    off_sky,
    publish_directory,
    read_manifest,
    scan_table,
    sha256_hex,
    table_digest,
    verify_table,
    write_durable,
)

# Persisted v1 wire names stay fixed across the package rename to preserve IDs.
# v2 releases are content-addressed (v1 took a caller-chosen release_id).
OBSERVATION_RELEASE_SCHEMA_VERSION = "xmatch.observations.release.v2"
SOURCE_ID_SCHEMA_VERSION = "xmatch.source.v1"
_FLUX_FACTORS = {"Jy": 1.0, "mJy": 1e-3, "uJy": 1e-6, "nJy": 1e-9, "nanomaggy": 3.631e-6}
_STATUSES = {
    "measured",
    "upper_limit",
    "missing",
    "masked",
    "outside_footprint",
    "not_detected",
    "ambiguous",
    "invalid",
}
_CATEGORIES = {
    "measured",
    "inferred_spectroscopy",
    "inferred_photometry_astrometry",
    "literature_assertion",
    "prediction",
}
_PHOTOMETRY_SCHEMA = {
    "source_id": pl.String,
    "release_namespace": pl.String,
    "measurement_id": pl.String,
    "passband": pl.String,
    "native_value": pl.Float64,
    "native_error": pl.Float64,
    "native_unit": pl.String,
    "flux_jy": pl.Float64,
    "flux_error_jy": pl.Float64,
    "flux_error_lower_jy": pl.Float64,
    "flux_error_upper_jy": pl.Float64,
    "upper_limit_jy": pl.Float64,
    "status": pl.String,
    "measurement_method": pl.String,
    "calibration_id": pl.String,
    "observation_time": pl.Float64,
    "time_format": pl.String,
    "time_scale": pl.String,
    "quality": pl.String,
    "flags": pl.List(pl.String),
    "passband_version": pl.String,
    "passband_uri": pl.String,
    "limit_sigma": pl.Float64,
    "limit_confidence": pl.Float64,
    "limit_convention": pl.String,
}
_EVIDENCE_SCHEMA = {
    "source_id": pl.String,
    "release_namespace": pl.String,
    "evidence_id": pl.String,
    "property": pl.String,
    "native_value": pl.String,
    "native_value_type": pl.String,
    "native_error": pl.Float64,
    "native_unit": pl.String,
    "category": pl.String,
    "method": pl.String,
    "quality": pl.String,
    "reference_frame": pl.String,
    "doppler_convention": pl.String,
    "observation_time": pl.Float64,
    "time_format": pl.String,
    "time_scale": pl.String,
    "model_id": pl.String,
    "input_features_json": pl.String,
    "association_id": pl.String,
    "upstream_evidence_id": pl.String,
}


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ReleaseError(f"{name} must be a non-empty string without surrounding whitespace")
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def namespaced_source_id(release_namespace: str, native_id: str | int) -> str:
    """Stable identity over the explicit release namespace and typed native ID."""
    _text(release_namespace, "release_namespace")
    if isinstance(native_id, bool) or not isinstance(native_id, (str, int)):
        raise ReleaseError("native identifier must be a string or integer")
    if isinstance(native_id, str):
        _text(native_id, "native identifier")
    return f"{SOURCE_ID_SCHEMA_VERSION}:{_digest([release_namespace, type(native_id).__name__, native_id])}"


def _hashed(payload: pl.Expr, prefix: str) -> pl.Expr:
    """``<prefix>:`` plus the hex SHA-256 of each payload string."""
    # Element-wise, so the streaming engine hashes each morsel independently.
    digest = payload.map_batches(sha256_hex, return_dtype=pl.String, is_elementwise=True)
    return pl.lit(f"{prefix}:") + digest


def _source_ids(release_namespace: str, values: pl.Series) -> pl.Series:
    """Batch form of :func:`namespaced_source_id` with byte-identical payloads.

    The canonical JSON ``[namespace, type, value]`` is a fixed prefix plus the
    value spelled exactly as ``json.dumps`` spells it, assembled by Polars.
    """
    if values.null_count():
        raise ReleaseError("native identifier must be a string or integer")
    text = values.dtype == pl.String
    spelled = json_text(values, "native identifier") if text else values.cast(pl.String)
    prefix = json.dumps([release_namespace, "str" if text else "int"], separators=(",", ":"))
    payload = pl.lit(prefix[:-1] + ",") + pl.lit(spelled) + pl.lit("]")
    return pl.select(_hashed(payload, SOURCE_ID_SCHEMA_VERSION)).to_series().rename(values.name)


def _native(source: CatalogueSource) -> tuple[pl.LazyFrame, pl.Schema]:
    """The source rows and schema, with a valid namespace, native ID column and units."""
    _text(source.release_namespace, "release_namespace")
    _text(source.id_column, "id_column")
    check_units(source)
    frame = source.lazy()
    schema = frame.collect_schema()
    if source.id_column not in schema:
        raise ReleaseError(f"native id_column {source.id_column!r} is missing")
    dtype = schema[source.id_column]
    if dtype != pl.String and not dtype.is_integer():
        raise ReleaseError("native id_column must have string or integer dtype")
    return frame, schema


def _source_id(source: CatalogueSource) -> pl.Expr:
    # SHA-256 over the typed native ID, never row numbers or float casts.
    namespace = source.release_namespace
    return pl.col(source.id_column).map_batches(
        lambda values: _source_ids(namespace, values),
        return_dtype=pl.String,
        is_elementwise=True,
    )


def _key_column(schema: pl.Schema) -> str:
    """A column name for the source ID that no source column uses."""
    name = "source_id"
    while name in schema:
        name = f"_{name}"
    return name


def _column(
    schema: pl.Schema, name: str | None, dtype: pl.DataType | type[pl.DataType] = pl.Float64
) -> pl.Expr:
    if name is None:
        return pl.lit(None, dtype=dtype)
    if name not in schema:
        raise ReleaseError(f"mapped column {name!r} is missing")
    if dtype == pl.Float64 and schema[name].is_temporal():
        # The cast would give the count of days or microseconds since 1970.
        raise ReleaseError(
            f"mapped column {name!r} has type {schema[name]}; convert it to numbers first, dates to "
            "Julian years, JD or MJD"
        )
    return pl.col(name).cast(dtype)


def _epoch(source: CatalogueSource, schema: pl.Schema) -> pl.Expr:
    """Each row's reference epoch: its own, or the catalogue's where it has none."""
    declared = pl.lit(source.epoch, dtype=pl.Float64)
    if not source.epoch_column:
        return declared
    own = epoch_jyear_expr(_column(schema, source.epoch_column), source.epoch_unit)
    return pl.when(own.is_finite()).then(own).otherwise(declared)


def _inventory(
    source: CatalogueSource, schema: pl.Schema, source_id: pl.Expr, native: pl.Expr
) -> list[pl.Expr]:
    return [
        source_id.alias("source_id"),
        pl.lit(source.release_namespace).alias("release_namespace"),
        pl.col(source.id_column).cast(pl.String).alias("native_id"),
        pl.lit(str(schema[source.id_column])).alias("native_id_type"),
        _column(schema, source.ra_column).fill_nan(None).alias("ra_deg"),
        _column(schema, source.dec_column).fill_nan(None).alias("dec_deg"),
        _epoch(source, schema).alias("epoch_jyear"),
        native.alias("native"),
    ]


def source_inventory(source: CatalogueSource) -> pl.LazyFrame:
    """One row per native source, including sources with no photometry.

    All original fields are retained in ``native``. Missing astrometry is null;
    epoch is the explicitly declared astrometric reference epoch, not equinox.
    """
    frame, schema = _native(source)
    return frame.select(_inventory(source, schema, _source_id(source), pl.struct(pl.all())))


def required_observation_columns(source: CatalogueSource) -> list[str]:
    """Explicit acquisition selection for source, photometry and evidence fields.

    This does not modify matching defaults or download additional data.
    """
    columns = [
        getattr(source, name)
        for name in (
            "id_column",
            "ra_column",
            "dec_column",
            "epoch_column",
            "pm_ra_column",
            "pm_dec_column",
            "parallax_column",
            "radial_velocity_column",
            "ra_err_column",
            "dec_err_column",
            "corr_column",
        )
    ]
    columns.extend((source.astrometric_covariance_columns or {}).values())
    for mapping in (*source.photometry, *source.property_evidence):
        columns.extend(value for key, value in mapping.items() if key.endswith("_column"))
    return list(
        dict.fromkeys(_text(column, "mapped column") for column in columns if column is not None)
    )


def _mapping(
    raw: Mapping[str, Any], allowed: set[str], required: tuple[str, ...]
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ReleaseError("measurement mappings must be dictionaries")
    unknown = set(raw) - allowed
    if unknown:
        raise ReleaseError(f"unknown measurement mapping fields: {sorted(unknown)}")
    for name in required:
        _text(raw.get(name), name)
    # The mapping is hashed into the measurement IDs: what means the same must
    # be the same there (5 and 5.0, or an unset field and a missing one).
    result = {name: value for name, value in raw.items() if value is not None}
    for name in (
        "observation_time",
        "zeropoint_jy",
        "flux_scale_jy",
        "limit_sigma",
        "limit_confidence",
    ):
        if result.get(name) is not None:
            value = result[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ReleaseError(f"{name} must be finite")
            result[name] = float(value)
    missing = result.get("missing_values", [])
    if not isinstance(missing, list) or any(
        isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
        for item in missing
    ):
        raise ReleaseError("missing_values must be a list of finite numeric sentinels")
    if missing:
        result["missing_values"] = [float(item) for item in missing]
    if result.get("zeropoint_jy") is not None and result["zeropoint_jy"] <= 0:
        raise ReleaseError("zeropoint_jy must be positive")
    if result.get("limit_sigma") is not None and result["limit_sigma"] <= 0:
        raise ReleaseError("limit_sigma must be positive")
    if result.get("limit_confidence") is not None and not 0 < result["limit_confidence"] < 1:
        raise ReleaseError("limit_confidence must be between zero and one")
    if (
        result.get("observation_time_column") is not None
        or result.get("observation_time") is not None
    ):
        _text(result.get("time_format"), "time_format")
        _text(result.get("time_scale"), "time_scale")
    if "observation_time_column" in result and "observation_time" in result:
        raise ReleaseError("set observation_time_column or observation_time, not both")
    return result


_PHOTOMETRY_FIELDS = {
    "passband",
    "passband_version",
    "passband_uri",
    "value_column",
    "error_column",
    "error_kind",
    "unit",
    "method",
    "calibration_id",
    "zeropoint_jy",
    "flux_scale_jy",
    "missing_values",
    "status_column",
    "status_char_index",
    "status_values",
    "quality_column",
    "observation_time_column",
    "observation_time",
    "time_format",
    "time_scale",
    "limit_sigma",
    "limit_confidence",
    "limit_convention",
}
_EVIDENCE_FIELDS = {
    "property",
    "value_column",
    "error_column",
    "unit",
    "category",
    "method",
    "quality_column",
    "reference_frame",
    "doppler_convention",
    "observation_time_column",
    "observation_time",
    "time_format",
    "time_scale",
    "model_id",
    "input_features",
    "association_id_column",
    "upstream_evidence_id_column",
}


def _photometry_mappings(source: CatalogueSource) -> list[dict[str, Any]]:
    """The checked photometry mappings, as the measurement IDs hash them."""
    required = ("passband", "value_column", "unit")
    return [_mapping(raw, _PHOTOMETRY_FIELDS, required) for raw in source.photometry]


def _evidence_mappings(source: CatalogueSource) -> list[dict[str, Any]]:
    """The checked property evidence mappings, as the evidence IDs hash them."""
    required = ("property", "value_column", "category", "method")
    return [_mapping(raw, _EVIDENCE_FIELDS, required) for raw in source.property_evidence]


def _json_value(value: Any) -> str:
    """A nested value as JSON, which has no NaN or infinity (null) and no dates (ISO text)."""

    def plain(item: Any) -> Any:
        if isinstance(item, float):
            return item if math.isfinite(item) else None
        if isinstance(item, Mapping):
            return {name: plain(part) for name, part in item.items()}
        if isinstance(item, (list, pl.Series)):
            return [plain(part) for part in item]
        return item

    return json.dumps(plain(value), default=str)


def _time(schema: pl.Schema, mapping: Mapping[str, Any]) -> pl.Expr:
    return (
        _column(schema, mapping["observation_time_column"])
        if mapping.get("observation_time_column")
        else pl.lit(mapping.get("observation_time"), dtype=pl.Float64)
    )


def _nullable_text(value: Any) -> pl.Expr:
    return pl.lit(value, dtype=pl.String)


def _record_id(key: str, mapping: Mapping[str, Any], prefix: str) -> pl.Expr:
    # f"{prefix}:{_digest([source_id, mapping_hash])}" without per-row json.dumps;
    # source IDs are ASCII "xmatch.source.v1:<hex>" so need no JSON escaping.
    payload = pl.lit('["') + pl.col(key) + pl.lit(f'","{_digest(mapping)}"]')
    return _hashed(payload, prefix)


def _concat(
    frame: pl.LazyFrame, selects: list[list[pl.Expr]], schema: Mapping[str, Any]
) -> pl.LazyFrame:
    if not selects:
        return pl.DataFrame(schema=schema).lazy()
    return pl.concat([frame.select(columns) for columns in selects])


def _keyed(source: CatalogueSource) -> tuple[pl.LazyFrame, pl.Schema, str]:
    """The source rows with their source ID computed once, in a free column."""
    frame, schema = _native(source)
    key = _key_column(schema)
    return frame.with_columns(_source_id(source).alias(key)), schema, key


def normalize_photometry(source: CatalogueSource) -> pl.LazyFrame:
    """Long native photometry with supported flux-density conversions to Jy.

    Unknown units and Vega magnitudes without a supplied zero point remain
    native-only. Upper limits are never generated from missing rows. Rows are
    grouped by mapping, in mapping order; source IDs are hashed once.
    """
    frame, schema, key = _keyed(source)
    return _concat(frame, _photometry(source, schema, key), _PHOTOMETRY_SCHEMA)


def _photometry(source: CatalogueSource, schema: pl.Schema, key: str) -> list[list[pl.Expr]]:
    """One validated select per photometry mapping, reading the source ID from ``key``."""
    rows = []
    seen = set()
    for mapping in _photometry_mappings(source):
        mapping_id = _digest(mapping)
        if mapping_id in seen:
            raise ReleaseError(
                "duplicate photometry mapping creates duplicate measurement identity"
            )
        seen.add(mapping_id)
        value = _column(schema, mapping["value_column"])
        missing = mapping.get("missing_values", [])
        raw_error = _column(schema, mapping.get("error_column"))
        error_kind = mapping.get("error_kind", "sigma")
        if error_kind not in ("sigma", "variance", "inverse_variance"):
            raise ReleaseError("error_kind must be sigma, variance or inverse_variance")
        if error_kind != "sigma" and not mapping.get("error_column"):
            raise ReleaseError("variance and inverse_variance require an error_column")
        raw_error_valid = raw_error.is_not_null() & raw_error.is_finite()
        raw_error_valid &= raw_error > 0 if error_kind == "inverse_variance" else raw_error >= 0
        # An inverse variance of 0 is the usual "no measurement" (SDSS, DESI,
        # Legacy Surveys): the row is missing, not an invalid uncertainty.
        no_measurement = (
            (raw_error == 0).fill_null(False) if error_kind == "inverse_variance" else pl.lit(False)
        )
        if error_kind == "inverse_variance":
            error = pl.when(raw_error_valid).then(1.0 / raw_error.sqrt()).otherwise(None)
        elif error_kind == "variance":
            error = pl.when(raw_error_valid).then(raw_error.sqrt()).otherwise(None)
        else:
            error = raw_error
        valid_value = value.is_not_null() & value.is_finite()
        valid_error = raw_error_valid & error.is_not_null() & error.is_finite()
        status_char_index = mapping.get("status_char_index")
        if status_char_index is not None and (
            type(status_char_index) is not int
            or status_char_index < 0
            or not mapping.get("status_column")
        ):
            raise ReleaseError("status_char_index requires a zero-based index and status_column")
        if mapping.get("status_values") and not mapping.get("status_column"):
            raise ReleaseError("status_values requires the status_column it describes")
        if mapping.get("status_column"):
            status_values = mapping.get("status_values")
            if (
                not isinstance(status_values, dict)
                or not status_values
                or not set(status_values.values()) <= _STATUSES
            ):
                raise ReleaseError(
                    "status_column requires explicit status_values using canonical statuses"
                )
            status = _column(schema, mapping["status_column"], pl.String)
            if status_char_index is not None:
                status = status.str.slice(status_char_index, 1)
            status = status.replace_strict(status_values, default="invalid", return_dtype=pl.String)
        else:
            status = (
                pl.when(value.is_null())
                .then(pl.lit("missing"))
                .when(valid_value)
                .then(pl.lit("measured"))
                .otherwise(pl.lit("invalid"))
            )
        if missing:
            # A Float32 column holds the Float32 nearest to the sentinel, so
            # -99.99 is compared as the column spells it.
            sentinels = pl.Series(missing, dtype=pl.Float64)
            native_type = schema[mapping["value_column"]]
            if native_type.is_float():
                sentinels = sentinels.cast(native_type).cast(pl.Float64)
            is_missing = value.is_in(sentinels.to_list())
            status = pl.when(is_missing).then(pl.lit("missing")).otherwise(status)
        status = (
            pl.when(status.is_in(["measured", "upper_limit"]) & ~valid_value)
            .then(pl.lit("invalid"))
            .otherwise(status)
        )
        status = (
            pl.when(no_measurement & (status == "measured"))
            .then(pl.lit("missing"))
            .otherwise(status)
        )
        unit = mapping["unit"]
        factor = _FLUX_FACTORS.get(unit)
        scale = mapping.get("flux_scale_jy")
        if scale is not None:
            if scale <= 0 or factor is not None or unit in {"ABmag", "Vegamag"}:
                raise ReleaseError(
                    "flux_scale_jy must be positive and used with a native linear unit"
                )
            _text(mapping.get("calibration_id"), "calibration_id")
            factor = scale
        if mapping.get("zeropoint_jy") is not None and unit != "Vegamag":
            raise ReleaseError(
                f"zeropoint_jy is the zero point of Vegamag values; the unit here is {unit!r}"
            )
        zero = 3631.0 if unit == "ABmag" else mapping.get("zeropoint_jy")
        magnitude = unit in {"ABmag", "Vegamag"} and zero is not None
        if factor is not None:
            flux = value * factor
            sigma = error * factor
            lower, upper = sigma, sigma
        elif magnitude:
            log_zero = math.log10(zero)
            flux = pl.lit(10.0).pow(log_zero - 0.4 * value)
            sigma = pl.lit(None, dtype=pl.Float64)
            lower = flux - pl.lit(10.0).pow(log_zero - 0.4 * (value + error))
            upper = pl.lit(10.0).pow(log_zero - 0.4 * (value - error)) - flux
        else:
            flux = sigma = lower = upper = pl.lit(None, dtype=pl.Float64)
        conversion_nonfinite = valid_value & flux.is_not_null() & ~flux.is_finite()
        uncertainty_nonfinite = (
            valid_value
            & valid_error
            & (factor is not None or magnitude)
            & (
                (lower.is_not_null() & ~lower.is_finite())
                | (upper.is_not_null() & ~upper.is_finite())
            )
        )
        flux = pl.when(flux.is_finite()).then(flux).otherwise(None)
        invalid_upper_limit = (status == "upper_limit") & flux.is_not_null() & (flux <= 0)
        status = pl.when(invalid_upper_limit).then(pl.lit("invalid")).otherwise(status)
        measured = status == "measured"
        flags = pl.concat_list(
            pl.when(raw_error.is_not_null() & ~valid_error & ~no_measurement)
            .then(pl.lit("invalid_uncertainty"))
            .otherwise(pl.lit(None, dtype=pl.String)),
            pl.when(valid_value & (factor is None) & (not magnitude))
            .then(pl.lit("native_only"))
            .otherwise(pl.lit(None, dtype=pl.String)),
            pl.when(conversion_nonfinite)
            .then(pl.lit("conversion_nonfinite"))
            .otherwise(pl.lit(None, dtype=pl.String)),
            pl.when(uncertainty_nonfinite)
            .then(pl.lit("conversion_uncertainty_nonfinite"))
            .otherwise(pl.lit(None, dtype=pl.String)),
            pl.when(invalid_upper_limit)
            .then(pl.lit("invalid_upper_limit"))
            .otherwise(pl.lit(None, dtype=pl.String)),
        ).list.drop_nulls()
        rows.append(
            [
                pl.col(key).alias("source_id"),
                pl.lit(source.release_namespace).alias("release_namespace"),
                _record_id(key, mapping, "xmatch.photometry.v1").alias("measurement_id"),
                pl.lit(mapping["passband"]).alias("passband"),
                value.alias("native_value"),
                error.alias("native_error"),
                pl.lit(unit).alias("native_unit"),
                pl.when(measured).then(flux).otherwise(None).cast(pl.Float64).alias("flux_jy"),
                pl.when(measured & valid_error & sigma.is_finite())
                .then(sigma)
                .otherwise(None)
                .cast(pl.Float64)
                .alias("flux_error_jy"),
                pl.when(measured & valid_error & lower.is_finite())
                .then(lower)
                .otherwise(None)
                .cast(pl.Float64)
                .alias("flux_error_lower_jy"),
                pl.when(measured & valid_error & upper.is_finite())
                .then(upper)
                .otherwise(None)
                .cast(pl.Float64)
                .alias("flux_error_upper_jy"),
                pl.when(status == "upper_limit")
                .then(flux)
                .otherwise(None)
                .cast(pl.Float64)
                .alias("upper_limit_jy"),
                status.alias("status"),
                _nullable_text(mapping.get("method", "unknown")).alias("measurement_method"),
                _nullable_text(mapping.get("calibration_id")).alias("calibration_id"),
                _time(schema, mapping).alias("observation_time"),
                _nullable_text(mapping.get("time_format")).alias("time_format"),
                _nullable_text(mapping.get("time_scale")).alias("time_scale"),
                _column(schema, mapping.get("quality_column"), pl.String).alias("quality"),
                flags.alias("flags"),
                _nullable_text(mapping.get("passband_version")).alias("passband_version"),
                _nullable_text(mapping.get("passband_uri")).alias("passband_uri"),
                pl.lit(mapping.get("limit_sigma"), dtype=pl.Float64).alias("limit_sigma"),
                pl.lit(mapping.get("limit_confidence"), dtype=pl.Float64).alias("limit_confidence"),
                _nullable_text(mapping.get("limit_convention")).alias("limit_convention"),
            ]
        )
    return rows


def normalize_property_evidence(source: CatalogueSource) -> pl.LazyFrame:
    """Preserve raw classifications/properties and their declared provenance.

    Values are typed native strings, including categorical codes; the complete
    native row remains in source_inventory. No unit/frame transformation occurs.
    """
    frame, schema, key = _keyed(source)
    return _concat(frame, _evidence(source, schema, key), _EVIDENCE_SCHEMA)


def _evidence(source: CatalogueSource, schema: pl.Schema, key: str) -> list[list[pl.Expr]]:
    """One validated select per evidence mapping, reading the source ID from ``key``."""
    rows = []
    seen = set()
    for mapping in _evidence_mappings(source):
        mapping_id = _digest(mapping)
        if mapping_id in seen:
            raise ReleaseError("duplicate property evidence mapping")
        seen.add(mapping_id)
        if mapping["category"] not in _CATEGORIES:
            raise ReleaseError(f"unsupported evidence category: {mapping['category']}")
        if mapping["category"] == "prediction":
            _text(mapping.get("model_id"), "prediction model_id")
        value_column = mapping["value_column"]
        if value_column not in schema:
            raise ReleaseError(f"mapped column {value_column!r} is missing")
        dtype = schema[value_column]
        if dtype.is_nested():
            nested = pl.col(value_column)
            if isinstance(dtype, pl.Array):
                nested = nested.arr.to_list()  # map_elements passes an array as a bare handle
            native_value = nested.map_elements(_json_value, return_dtype=pl.String)
        else:
            native_value = _column(schema, value_column, pl.String)
        rows.append(
            [
                pl.col(key).alias("source_id"),
                pl.lit(source.release_namespace).alias("release_namespace"),
                _record_id(key, mapping, "xmatch.property.evidence.v1").alias("evidence_id"),
                pl.lit(mapping["property"]).alias("property"),
                native_value.alias("native_value"),
                pl.lit(str(dtype)).alias("native_value_type"),
                _column(schema, mapping.get("error_column")).alias("native_error"),
                _nullable_text(mapping.get("unit")).alias("native_unit"),
                pl.lit(mapping["category"]).alias("category"),
                pl.lit(mapping["method"]).alias("method"),
                _column(schema, mapping.get("quality_column"), pl.String).alias("quality"),
                _nullable_text(mapping.get("reference_frame", "unknown")).alias("reference_frame"),
                _nullable_text(mapping.get("doppler_convention", "unknown")).alias(
                    "doppler_convention"
                ),
                _time(schema, mapping).alias("observation_time"),
                _nullable_text(mapping.get("time_format")).alias("time_format"),
                _nullable_text(mapping.get("time_scale")).alias("time_scale"),
                _nullable_text(mapping.get("model_id")).alias("model_id"),
                pl.lit(json.dumps(mapping.get("input_features", []), sort_keys=True)).alias(
                    "input_features_json"
                ),
                _column(schema, mapping.get("association_id_column"), pl.String).alias(
                    "association_id"
                ),
                _column(schema, mapping.get("upstream_evidence_id_column"), pl.String).alias(
                    "upstream_evidence_id"
                ),
            ]
        )
    return rows


def validate_source_inventory(path: str | Path) -> None:
    """Refuse null or repeated ``source_id`` values, in bounded memory.

    The column is read in Arrow batches; up to two million IDs are checked in
    memory, and larger inventories are hash-partitioned into temporary spill
    files beside ``path`` (see :class:`~xmatcher.releases.release_io.DistinctKeys`).
    """
    path = Path(path).expanduser()
    _check_ids(path, "source_id", path.parent)


def _check_ids(path: Path, column: str, scratch: Path) -> None:
    """Refuse a null or repeated ID; past two million, spill files go to ``scratch``."""
    import pyarrow.parquet as pq

    what = "native identity in release_namespace" if column == "source_id" else column
    with DistinctKeys(scratch) as keys, pq.ParquetFile(path) as table:
        for batch in table.iter_batches(batch_size=65536, columns=[column]):
            ids = pl.DataFrame(pl.from_arrow(batch))
            if ids[column].null_count():
                raise ReleaseError(f"null {what}")
            keys.add(ids)
        if keys.repeated():
            raise ReleaseError(f"duplicate {what}")


def _check_positions(inventory: Path, namespace: str) -> None:
    """Refuse a source whose coordinates are given but are no sky position."""
    off = count_rows(scan_table(inventory), off_sky().fill_null(False))
    if off:
        raise ReleaseError(
            f"{namespace} has {off:,} sources with impossible coordinates: right ascension must be "
            "finite and declination within 90 degrees"
        )


def check_epochs(source: CatalogueSource, inventory: Path) -> None:
    """Refuse epochs that are no plausible Julian years, such as an MJD read as one."""
    epoch = pl.col("epoch_jyear")
    outside = epoch.filter(~epoch.is_between(*JYEAR_PLAUSIBLE_RANGE))
    count, median = (
        scan_table(inventory)
        .select(outside.len().alias("count"), outside.median().alias("median"))
        .collect(engine="streaming")
        .row(0)
    )
    if count:
        unit = source.epoch_unit if source.epoch_column else "jyear"
        raise implausible_epochs_error(str(source.release_namespace), unit, count, median)


def _write_source_shards(source: CatalogueSource, shard: Path) -> dict[str, Path]:
    """Write one source's inventory, photometry and evidence shards.

    Source IDs are hashed once, in the pass that writes the inventory; the same
    pass keeps the source ID and the mapped measurement columns in a narrow
    scratch file, from which every photometry and evidence mapping is built.
    """
    frame, schema = _native(source)
    key = _key_column(schema)
    photometry = _photometry(source, schema, key)
    evidence = _evidence(source, schema, key)
    keyed = frame.with_columns(_source_id(source).alias(key))
    paths = {kind: shard / f"{kind}.parquet" for kind in ("inventory", "photometry", "evidence")}
    inventory = keyed.select(_inventory(source, schema, pl.col(key), pl.struct(schema.names())))
    sinks = [inventory.sink_parquet(paths["inventory"], lazy=True)]
    measured = shard / ".measured.parquet"
    if photometry or evidence:
        mapped = dict.fromkeys(
            value
            for mapping in (*source.photometry, *source.property_evidence)
            for name, value in mapping.items()
            if name.endswith("_column") and value is not None
        )
        sinks.append(keyed.select(key, *mapped).sink_parquet(measured, lazy=True))
    pl.collect_all(sinks, engine="streaming")
    validate_source_inventory(paths["inventory"])
    _check_positions(paths["inventory"], str(source.release_namespace))
    check_epochs(source, paths["inventory"])
    if photometry or evidence:
        base = scan_table(measured)
        _concat(base, photometry, _PHOTOMETRY_SCHEMA).sink_parquet(
            paths["photometry"], engine="streaming"
        )
        _concat(base, evidence, _EVIDENCE_SCHEMA).sink_parquet(
            paths["evidence"], engine="streaming"
        )
        measured.unlink()
    else:
        for kind, empty in (("photometry", _PHOTOMETRY_SCHEMA), ("evidence", _EVIDENCE_SCHEMA)):
            pl.DataFrame(schema=empty).lazy().sink_parquet(paths[kind], engine="streaming")
    return paths


def _manifest_entry(source: CatalogueSource) -> dict[str, Any]:
    """One source's manifest entry before its shards, with its mappings checked."""
    _, schema = _native(source)
    metadata = {
        name: getattr(source, name)
        for name in (
            "id_column",
            "ra_column",
            "dec_column",
            "epoch",
            "epoch_column",
            "epoch_unit",
            "observer",
            "frame",
            "pm_ra_column",
            "pm_dec_column",
            "parallax_column",
            "radial_velocity_column",
            "ra_err_column",
            "dec_err_column",
            "corr_column",
            "astrometric_covariance_columns",
            "pos_err_units",
            "default_pos_error_arcsec",
        )
    }
    for name in ("epoch", "default_pos_error_arcsec"):
        if metadata[name] is not None:
            metadata[name] = float(metadata[name])
    entry = {
        "release_namespace": source.release_namespace,
        "release_metadata": source.release_metadata,
        "source_metadata": metadata,
        "photometry": _photometry_mappings(source),
        "property_evidence": _evidence_mappings(source),
    }
    entry = json_object(entry, f"the metadata of source {source.release_namespace!r}")
    _photometry(source, schema, "source_id")
    _evidence(source, schema, "source_id")
    return entry


def write_observation_release(
    path: str | Path,
    sources: Iterable[CatalogueSource],
    *,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Stream per-namespace Parquet shards and atomically publish a manifest.

    The ``release_id`` is derived from the manifest content (schema version,
    provenance, per-source metadata and every shard's path, row count and
    content digest), so a changed shard or manifest cannot keep it, and
    another Parquet writer of the same tables gives the same one.
    Never replace a release. Duplicate namespaces/native IDs fail publication.
    Provenance must supply real acquisition/checksum/software facts; this
    function records it without claiming independent verification of upstreams.
    """
    checked = json_object(provenance, "provenance")
    catalogues = [(source, _manifest_entry(source)) for source in sources]
    if not catalogues:
        raise ReleaseError("sources must contain at least one explicit catalogue")
    namespaces = [entry["release_namespace"] for _, entry in catalogues]
    if len(set(namespaces)) != len(namespaces):
        raise ReleaseError(
            "each release_namespace must occur once; concatenate same-release inputs explicitly"
        )
    with publish_directory(path, what="observation release") as temporary:
        manifest: dict[str, Any] = {
            "schema_version": OBSERVATION_RELEASE_SCHEMA_VERSION,
            "provenance": checked,
            "sources": [],
        }
        for index, (source, entry) in enumerate(catalogues):
            shard = temporary / f"source-{index:04d}"
            shard.mkdir()
            for kind, destination in _write_source_shards(source, shard).items():
                count = scan_table(destination).select(pl.len()).collect().item()
                entry[f"{kind}_path"] = str(destination.relative_to(temporary))
                entry[f"{kind}_count"] = count
                entry[f"{kind}_content"] = table_digest(destination)
                entry[f"{kind}_sha256"] = file_sha256(destination)
            entry["source_count"] = entry["inventory_count"]
            manifest["sources"].append(entry)
        manifest["release_id"] = content_id(OBSERVATION_RELEASE_SCHEMA_VERSION, _identity(manifest))
        write_durable(
            temporary / "manifest.json",
            (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
        )
    return manifest


_MANIFEST_KEYS = {"schema_version", "release_id", "provenance", "sources"}
_INVENTORY_SCHEMA = {
    "source_id": pl.String,
    "release_namespace": pl.String,
    "native_id": pl.String,
    "native_id_type": pl.String,
    "ra_deg": pl.Float64,
    "dec_deg": pl.Float64,
    "epoch_jyear": pl.Float64,
    "native": pl.Struct,  # the source's own columns
}
_SHARDS = {
    "inventory": _INVENTORY_SCHEMA,
    "photometry": _PHOTOMETRY_SCHEMA,
    "evidence": _EVIDENCE_SCHEMA,
}
_SOURCE_KEYS = {
    "release_namespace",
    "release_metadata",
    "source_metadata",
    "photometry",
    "property_evidence",
    "source_count",
    *(f"{kind}_{field}" for kind in _SHARDS for field in ("path", "count", "content", "sha256")),
}


def _identity(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest minus its ID and the checksums of the shards' bytes."""
    kept = {key: value for key, value in manifest.items() if key != "release_id"}
    kept["sources"] = [
        {key: value for key, value in entry.items() if not key.endswith("_sha256")}
        for entry in manifest["sources"]
    ]
    return kept


def verify_observation_release(path: str | Path) -> dict[str, Any]:
    """Verify a release's shards, their relations and the release identity.

    Checks each shard's checksum, exact columns, row count and content digest;
    that the ``release_id`` is the one recomputed from the manifest, so an
    edited manifest is refused even when its shards match it; that every
    source ID, measurement ID and evidence ID is present once; that
    coordinates are possible; and that photometry and evidence hold one row
    per mapping of each source and no other. Raises
    :class:`~xmatcher.releases.release_io.ReleaseError`.
    """
    root = Path(path).expanduser().resolve()
    manifest = read_manifest(
        root, OBSERVATION_RELEASE_SCHEMA_VERSION, _MANIFEST_KEYS, "observation release"
    )
    sources = manifest["sources"]
    if not isinstance(sources, list) or not sources:
        raise ReleaseError("observation release lists no sources")
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or set(source) != _SOURCE_KEYS:
            raise ReleaseError(f"observation release source fields must be {sorted(_SOURCE_KEYS)}")
        for kind, columns in _SHARDS.items():
            name = f"source-{index:04d}/{kind}.parquet"
            if source[f"{kind}_path"] != name or not (root / name).resolve().is_relative_to(root):
                raise ReleaseError(
                    f"observation shard {source[f'{kind}_path']!r} must be {name!r}, inside the "
                    "release directory"
                )
            verify_table(
                root / name,
                name,
                columns,
                rows=source[f"{kind}_count"],
                content=source[f"{kind}_content"],
                sha256=source[f"{kind}_sha256"],
            )
    if manifest["release_id"] != content_id(
        OBSERVATION_RELEASE_SCHEMA_VERSION, _identity(manifest)
    ):
        raise ReleaseError("observation release identity mismatch")
    namespaces = [_text(source["release_namespace"], "release_namespace") for source in sources]
    if len(set(namespaces)) != len(namespaces):
        raise ReleaseError("each release_namespace must occur once")
    for index, source in enumerate(sources):
        _verify_source(root / f"source-{index:04d}", source)
    return manifest


def _verify_source(shard: Path, source: dict[str, Any]) -> None:
    """Check one source's tables against each other, given that each is intact."""
    namespace, count = source["release_namespace"], source["inventory_count"]
    if source["source_count"] != count:
        raise ReleaseError("observation release source_count mismatch")
    inventory = scan_table(shard / "inventory.parquet")
    _check_positions(shard / "inventory.parquet", namespace)
    if count_rows(inventory, pl.col("native_id").is_null()):
        raise ReleaseError(f"{namespace} has a source without a native ID")
    records = (
        ("photometry", "photometry", "measurement_id"),
        ("evidence", "property_evidence", "evidence_id"),
    )
    with tempfile.TemporaryDirectory(prefix="xmatcher-verify-") as scratch:
        _check_ids(shard / "inventory.parquet", "source_id", Path(scratch))
        for kind, mappings, column in records:
            path = shard / f"{kind}.parquet"
            if not isinstance(source[mappings], list) or (
                source[f"{kind}_count"] != count * len(source[mappings])
            ):
                raise ReleaseError(f"{namespace} must have one {kind} row per source and mapping")
            _check_ids(path, column, Path(scratch))
            known = inventory.select("source_id")
            orphans = scan_table(path).join(known, on="source_id", how="anti")
            if orphans.select(pl.len()).collect(engine="streaming").item():
                raise ReleaseError(f"{namespace} has {kind} rows of unknown sources")
            # The total above does not show one source with the rows of another.
            per_source = scan_table(path).group_by("source_id").agg(pl.len().alias("rows"))
            if count_rows(per_source, pl.col("rows") != len(source[mappings])):
                raise ReleaseError(f"{namespace} must have one {kind} row per source and mapping")
    for kind in _SHARDS:
        rows = scan_table(shard / f"{kind}.parquet")
        if count_rows(rows, pl.col("release_namespace") != namespace):
            raise ReleaseError(f"{kind} rows of {namespace} name another release_namespace")
