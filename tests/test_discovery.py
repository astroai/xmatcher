"""TAP_SCHEMA discovery fallbacks."""

from __future__ import annotations

import polars as pl
import pytest

from xmatcher import discovery
from xmatcher.exceptions import InputError, TapError


def _service(monkeypatch, columns, *, has_schema_name=False, fails=None):
    """A service whose TAP_SCHEMA holds ``columns[(schema, table_name)]``; returns its queries."""
    queries: list[str] = []

    def execute(service, query):
        queries.append(query)
        if fails is not None and fails(query):
            raise TapError("TAP job did not complete: ERROR: the service is busy")
        if "schema_name" in query and not has_schema_name:
            raise TapError("TAP job did not complete: ERROR: no column schema_name")
        for (schema, table), names in columns.items():
            if f"table_name = '{table}'" in query and (
                "schema_name" not in query or f"schema_name = '{schema}'" in query
            ):
                return pl.DataFrame({"column_name": names})
        return pl.DataFrame(schema={"column_name": pl.String})

    monkeypatch.setattr(discovery, "execute_tap_query", execute)
    monkeypatch.setattr(discovery, "get_tap_service", lambda url, auth_session=None: object())
    monkeypatch.setattr("xmatcher.io_utils.astropy_table_to_polars", lambda table: table)
    return queries


@pytest.mark.parametrize(
    "table, stored, asked",
    [
        ("nsc_dr2.object", (None, "nsc_dr2.object"), 1),  # Data Lab: the full name
        ("II/246/out", (None, '"II/246/out"'), 1),  # VizieR: with quotes
        ("gaiadr3.gaia_source", ("gaiadr3", "gaia_source"), 3),  # the bare name and its schema
    ],
)
def test_columns_are_found_however_the_service_names_the_table(monkeypatch, table, stored, asked):
    queries = _service(
        monkeypatch, {stored: ['"ra"', "dec"]}, has_schema_name=stored[0] is not None
    )
    df = discovery.discover_columns("https://example.org/tap", table)
    assert df["column_name"].to_list() == ["ra", "dec"]
    assert len(queries) == asked


def test_a_busy_service_is_not_a_missing_table(monkeypatch):
    """The failed query was forgotten when the other spellings found nothing,
    and the table was reported as absent."""
    _service(
        monkeypatch,
        {(None, "desi_dr1.photometry"): ["ra", "dec"]},
        fails=lambda query: "table_name = 'desi_dr1.photometry'" in query,
    )
    with pytest.raises(TapError, match="busy"):
        discovery.discover_columns("https://example.org/tap", "desi_dr1.photometry")


def test_an_unknown_table_has_no_columns(monkeypatch):
    """Not those of a table with the same name in another schema either."""
    _service(monkeypatch, {("ls_dr9", "tractor"): ["ra", "dec"]}, has_schema_name=True)
    df = discovery.discover_columns("https://example.org/tap", "ls_dr99.tractor")
    assert df.is_empty()


def test_discover_tables_bounds_the_query_by_its_timeout(monkeypatch):
    seen = {}

    def fake_execute(service, query, timeout_s=None):
        seen["timeout_s"] = timeout_s
        return query

    monkeypatch.setattr(discovery, "execute_tap_query", fake_execute)
    monkeypatch.setattr(discovery, "get_tap_service", lambda url, auth_session=None: object())
    monkeypatch.setattr("xmatcher.io_utils.astropy_table_to_polars", lambda table: pl.DataFrame())
    discovery.discover_tables("https://example.org/tap", timeout_seconds=7.5)
    assert seen["timeout_s"] == 7.5


def test_table_schema_lookups_are_cached(monkeypatch):
    discovery.clear_schema_cache()
    calls = []

    def fake_columns(url, table, schema_name=None, auth_session=None):
        calls.append((url, table, schema_name))
        return pl.DataFrame({"column_name": ["ra", "dec"], "ucd": ["pos.eq.ra", "pos.eq.dec"]})

    monkeypatch.setattr(discovery, "discover_columns", fake_columns)
    first = discovery.get_table_schema("https://example.org/tap", "s.t")
    first["ra_column"] = "mutated by the caller"
    second = discovery.get_table_schema("https://example.org/tap", "s.t")
    assert second["ra_column"] == "ra"
    assert len(calls) == 1
    discovery.get_table_schema("https://example.org/tap", "s.t", auth_session=object())
    assert len(calls) == 2
    discovery.clear_schema_cache()


_ARCHIVES = {
    "cds": {"tap_service": {"access_url": "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"}},
    "my_tap": {
        "description": "Private TAP",
        "tap_service": {"access_url": "https://tap.example.org/tap", "access_method": "tap"},
    },
    "hats": {"hats_service": {"access_method": "hats"}},
}


def test_resolve_tap_endpoint_accepts_names_archives_and_urls():
    vizier = discovery.resolve_tap_endpoint("VizieR", _ARCHIVES)
    assert (vizier.archive, vizier.url) == ("cds", "https://tapvizier.cds.unistra.fr/TAPVizieR/tap")
    configured = discovery.resolve_tap_endpoint("my_tap", _ARCHIVES)
    assert (configured.archive, configured.url) == ("my_tap", "https://tap.example.org/tap")
    assert discovery.resolve_tap_endpoint("my_tap/tap_service", _ARCHIVES) == configured
    by_url = discovery.resolve_tap_endpoint("https://tap.example.org/tap/", _ARCHIVES)
    assert by_url.archive == "my_tap"
    unknown_url = discovery.resolve_tap_endpoint("https://other.example.org/tap", _ARCHIVES)
    assert unknown_url.archive is None
    assert discovery.archive_name_for_url(unknown_url.url) == "tap_other_example_org"
    with pytest.raises(InputError, match="Unknown TAP endpoint 'hats'"):
        discovery.resolve_tap_endpoint("hats", _ARCHIVES)


def test_tap_endpoints_lists_each_url_once():
    endpoints = discovery.tap_endpoints(_ARCHIVES)
    urls = [endpoint.url for endpoint in endpoints]
    assert len(urls) == len(set(urls))
    assert "https://tap.example.org/tap" in urls
    assert [e.name for e in endpoints][:4] == ["cadc", "gaia", "noirlab", "vizier"]
