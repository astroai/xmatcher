"""TAP_SCHEMA discovery fallbacks."""

from __future__ import annotations

import polars as pl
import pytest

from xmatcher import discovery
from xmatcher.exceptions import InputError


def test_discover_columns_falls_back_when_schema_name_is_unsupported(monkeypatch):
    """Data Lab's TAP_SCHEMA has no ``schema_name`` column.

    Splitting ``nsc_dr2.object`` into schema/table and filtering on
    ``schema_name`` made the server reject the query, so ``discover
    --schema`` failed. The fallback must query the dotted id instead.
    """
    queries: list[str] = []

    def fake_execute(service, query):
        queries.append(query)
        if "schema_name" in query:
            raise RuntimeError("Column [schema_name] does not exist.")
        return query

    def fake_convert(query):
        if "table_name = 'nsc_dr2.object'" in query:
            return pl.DataFrame({"column_name": ['"ra"', "dec"]})
        return pl.DataFrame(schema={"column_name": pl.Utf8})

    monkeypatch.setattr(discovery, "execute_tap_query", fake_execute)
    monkeypatch.setattr(discovery, "get_tap_service", lambda url, auth_session=None: object())
    monkeypatch.setattr("xmatcher.io_utils.astropy_table_to_polars", fake_convert)

    df = discovery.discover_columns("https://example.org/tap", "nsc_dr2.object")

    assert df["column_name"].to_list() == ["ra", "dec"]
    assert any("table_name = 'nsc_dr2.object'" in query for query in queries)
    assert "schema_name" in queries[0]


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
