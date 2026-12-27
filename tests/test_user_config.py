"""Tests for user-config merge, adopt helpers, and ad-hoc table-id resolution."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml

from xmatcher import CatalogueResolver
from xmatcher.discovery import (
    catalogue_entry_from_schema,
    guess_endpoint,
    looks_like_table_id,
    split_table_id,
)
from xmatcher.exceptions import ConfigError, InputError
from xmatcher.user_config import (
    append_catalogue_to_user_config,
    deep_merge,
    format_catalogue_yaml,
    load_merged_config,
)


def test_box_cone_predicate_for_noirlab():
    from xmatcher.remote_tap import _cone_predicate, _uses_box_cone

    assert _uses_box_cone("https://datalab.noirlab.edu/tap")
    assert not _uses_box_cone("https://tapvizier.cds.unistra.fr/TAPVizieR/tap")
    pred = _cone_predicate('"ra"', '"dec"', 150.1, 2.18, 0.05, box=True)
    assert "BETWEEN" in pred
    assert "CONTAINS" not in pred
    pred2 = _cone_predicate('"ra"', '"dec"', 150.1, 2.18, 0.05, box=False)
    assert "CONTAINS" in pred2
    wrap = _cone_predicate('"ra"', '"dec"', 0.1, 0.0, 0.5, box=True)
    assert " OR " in wrap
    assert "BETWEEN" in wrap


def test_looks_like_table_id_and_guess():
    assert looks_like_table_id("II/349/ps1")
    assert looks_like_table_id("J/A+A/588/A103/cat2rxs")
    assert looks_like_table_id("ls_dr10.tractor")
    assert not looks_like_table_id("gaia")
    assert not looks_like_table_id("my_sources.csv")
    assert not looks_like_table_id("data/my_catalog")
    assert guess_endpoint("II/349/ps1") == "vizier"
    assert guess_endpoint("ls_dr10.tractor") == "noirlab"
    assert guess_endpoint("gaiadr3.gaia_source") == "gaia"
    assert split_table_id("ls_dr10.tractor") == ("ls_dr10", "tractor")
    assert split_table_id("II/349/ps1") == (None, "II/349/ps1")


def test_get_catalogue_config_resolves_aliases():
    resolver = CatalogueResolver()
    cfg = resolver.get_catalogue_config("gaia")
    assert cfg["_catalogue_name"] == "gaia_dr3_cds"
    cfg2 = resolver.get_catalogue_config("gaia_esa")
    assert cfg2["_catalogue_name"] == "gaia_esa"


def test_catalogue_entry_from_schema_builds_yaml_ready_dict():
    schema = {
        "access_identifier": "II/349/ps1",
        "ra_column": "RAJ2000",
        "dec_column": "DEJ2000",
        "columns_list": ["objID", "RAJ2000", "DEJ2000", "gmag", "rmag"],
    }
    name, entry = catalogue_entry_from_schema("II/349/ps1", schema, archive="cds", name="ps1_test")
    assert name == "ps1_test"
    assert entry["archive"] == "cds"
    assert entry["ra_column"] == "RAJ2000"
    assert entry["id_column"] == "objID"
    assert "default_pos_error_arcsec" not in entry
    assert "gmag" in entry["default_columns"]
    block = format_catalogue_yaml(name, entry)
    assert "ps1_test:" in block
    assert "access_identifier: II/349/ps1" in block or 'access_identifier: "II/349/ps1"' in block


def test_detect_radec_columns_uses_tap_ucd_when_names_are_uninformative():
    from xmatcher.discovery import detect_radec_columns

    columns = pl.DataFrame(
        {
            "column_name": ["alpha_native", "delta_native"],
            "ucd": ["pos.eq.ra;meta.main", "pos.eq.dec;meta.main"],
        }
    )
    assert detect_radec_columns(columns) == ("alpha_native", "delta_native")


def test_detect_radec_columns_handles_empty_tap_schema():
    from xmatcher.discovery import detect_radec_columns

    assert detect_radec_columns(pl.DataFrame()) == (None, None)


def test_auth_sessions_come_from_the_documented_variables(monkeypatch):
    from xmatcher.auth import ARCHIVES, AuthConfig

    documented = (Path(__file__).parents[1] / "docs" / "usage.md").read_text()
    for archive in ARCHIVES:
        monkeypatch.setenv(f"XMATCHER_{archive.upper()}_USER", archive)
        monkeypatch.setenv(f"XMATCHER_{archive.upper()}_PASSWORD", "secret")
        assert f"`XMATCHER_{archive.upper()}_USER`" in documented
    auth = AuthConfig()
    for archive in ARCHIVES:
        assert auth.get_auth_session(archive).auth.username == archive
    assert auth.get_auth_session("elsewhere") is None


def test_auth_sessions_time_out_and_close(monkeypatch):
    """``requests`` waits forever by default; an archive session must not."""
    import requests

    from xmatcher.auth import SESSION_TIMEOUT_S, AuthConfig, _make_basic_auth_session

    timeouts = []

    def send(self, request, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        response = requests.Response()
        response.status_code = 200
        response.request = request
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    session = _make_basic_auth_session("user", "secret")
    session.get("https://archive.example.test/tap")
    session.get("https://archive.example.test/tap", timeout=None)
    session.get("https://archive.example.test/tap", timeout=5)
    assert timeouts == [SESSION_TIMEOUT_S, SESSION_TIMEOUT_S, 5]

    closed = []

    class Session:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed.append(self.name)

    with AuthConfig({"cds": Session("cds"), "cadc": Session("cadc")}) as auth:
        assert auth.get_auth_session("cds").name == "cds"
    assert sorted(closed) == ["cadc", "cds"]


def test_deep_merge_and_user_overlay(tmp_path, monkeypatch):
    bundled = {
        "archives": {
            "cds": {"tap_service": {"access_url": "http://example", "access_method": "tap"}}
        },
        "catalogues": {
            "gaia_esa": {
                "archive": "cds",
                "service_id": "tap_service",
                "access_identifier": "I/355/gaiadr3",
                "ra_column": "RA_ICRS",
                "dec_column": "DE_ICRS",
            }
        },
        "catalogue_aliases": {"gaia": "gaia_esa"},
    }
    overlay = {
        "catalogues": {
            "ps1": {
                "archive": "cds",
                "service_id": "tap_service",
                "access_identifier": "II/349/ps1",
                "ra_column": "RAJ2000",
                "dec_column": "DEJ2000",
            }
        },
        "catalogue_aliases": {"ps1_cds": "ps1"},
    }
    merged = deep_merge(bundled, overlay)
    assert "gaia_esa" in merged["catalogues"]
    assert "ps1" in merged["catalogues"]
    assert merged["catalogue_aliases"]["ps1_cds"] == "ps1"

    user = tmp_path / "user.yaml"
    user.write_text(yaml.safe_dump(overlay))
    monkeypatch.setattr("xmatcher.user_config.find_user_config_path", lambda: user)
    monkeypatch.setattr(
        "xmatcher.user_config.bundled_config_path",
        lambda: Path(__file__).resolve().parents[1] / "src" / "xmatcher" / "xmatcher.yaml",
    )
    cfg, primary = load_merged_config(include_user_overlay=True)
    assert primary == user
    assert "ps1" in cfg["catalogues"]
    assert "gaia_dr3_cds" in cfg["catalogues"]
    assert "gaia_esa" in cfg["catalogues"]  # from real bundled baseline


def test_append_catalogue_merges_archives_on_second_adopt(tmp_path):
    dest = tmp_path / "xmatcher.yaml"
    cds = {
        "cds": {
            "tap_service": {
                "access_url": "https://tapvizier.cds.unistra.fr/TAPVizieR/tap",
                "access_method": "tap",
            }
        }
    }
    noao = {
        "noao_datalab": {
            "tap_service": {
                "access_url": "https://datalab.noirlab.edu/tap",
                "access_method": "tap",
            }
        }
    }
    entry1 = {
        "description": "a",
        "archive": "cds",
        "service_id": "tap_service",
        "access_identifier": "II/349/ps1",
        "ra_column": "RAJ2000",
        "dec_column": "DEJ2000",
    }
    entry2 = {
        "description": "b",
        "archive": "noao_datalab",
        "service_id": "tap_service",
        "access_identifier": "catwise2020.main",
        "ra_column": "ra",
        "dec_column": "dec",
    }
    append_catalogue_to_user_config("ps1_extra", entry1, path=dest, archives=cds)
    append_catalogue_to_user_config("catwise_extra", entry2, path=dest, archives=noao)
    data = yaml.safe_load(dest.read_text())
    assert "cds" in data["archives"]
    assert "noao_datalab" in data["archives"]
    assert "ps1_extra" in data["catalogues"]
    assert "catwise_extra" in data["catalogues"]


def test_append_catalogue_to_user_config(tmp_path):
    dest = tmp_path / "xmatcher.yaml"
    archives = {
        "cds": {
            "description": "CDS",
            "tap_service": {
                "access_url": "https://tapvizier.cds.unistra.fr/TAPVizieR/tap",
                "access_method": "tap",
            },
        }
    }
    entry = {
        "description": "test",
        "archive": "cds",
        "service_id": "tap_service",
        "access_identifier": "II/349/ps1",
        "ra_column": "RAJ2000",
        "dec_column": "DEJ2000",
    }
    path = append_catalogue_to_user_config(
        "ps1_local", entry, path=dest, alias="ps1x", archives=archives
    )
    assert path == dest
    data = yaml.safe_load(dest.read_text())
    assert "ps1_local" in data["catalogues"]
    assert data["catalogue_aliases"]["ps1x"] == "ps1_local"
    with pytest.raises(ConfigError, match="is already a catalogue"):
        append_catalogue_to_user_config("ps1_local", entry, path=dest, archives=archives)


@pytest.mark.parametrize(
    "name, alias, message",
    [
        ("gaia", None, "'gaia' is already an alias of 'gaia_dr3_cds'"),
        ("Gaia_ESA", None, "already a catalogue"),
        ("mine", "gaia_esa", "already a catalogue"),
        ("mine", "GAIA", "already an alias"),
        ("mine", "Mine", "already the name of the new catalogue"),
    ],
)
def test_adopting_a_name_in_use_is_refused(tmp_path, name, alias, message):
    """Every later command refused the configuration it wrote, or ``gaia`` meant the new entry."""
    dest = tmp_path / "xmatcher.yaml"
    entry = {
        "archive": "cds",
        "service_id": "tap_service",
        "access_identifier": "II/999/test",
        "ra_column": "RAJ2000",
        "dec_column": "DEJ2000",
    }
    with pytest.raises(ConfigError, match=message):
        append_catalogue_to_user_config(name, entry, path=dest, alias=alias)
    assert not dest.exists()


def test_failed_user_config_serialization_preserves_previous_file(tmp_path, monkeypatch):
    dest = tmp_path / "xmatcher.yaml"
    original = "archives: {cds: {}}\ncatalogues: {}\n"
    dest.write_text(original)
    entry = {
        "description": "test",
        "archive": "cds",
        "service_id": "tap_service",
        "access_identifier": "II/999/test",
    }

    def fail_dump(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr("xmatcher.user_config.yaml.safe_dump", fail_dump)
    with pytest.raises(OSError, match="write failed"):
        append_catalogue_to_user_config("test", entry, path=dest)

    assert dest.read_text() == original


def test_bundled_new_survey_aliases():
    resolver = CatalogueResolver()
    assert resolver.resolve_name("ps1") == "ps1_dr1"
    assert resolver.resolve_name("twomass") == "twomass_psc"
    assert resolver.resolve_name("catwise") == "catwise_2020"
    assert resolver.resolve_name("sdss") == "sdss"
    assert resolver.resolve_name("nvss") == "nvss"
    assert resolver.resolve_name("delve3") == "delve3"
    assert resolver.resolve_name("desi") == "desi"
    assert resolver.resolve_name("cosmos-web") == "cosmos_web"
    assert resolver.resolve_name("z-cosmos") == "zcosmos"
    src = resolver.resolve_source("ps1")
    assert src.access_identifier == "II/349/ps1"
    assert src.ra_column == "RAJ2000"
    src_cw = resolver.resolve_source("cosmos-web")
    assert src_cw.access_identifier == "J/A+A/704/A339/phot"
    assert src_cw.ra_column == "RAJ2000"


def test_resolve_access_identifier_uses_bundled_catalogue():
    """Pasting ACCESS from `xmatcher list` must resolve to the short-name entry."""
    resolver = CatalogueResolver()
    src = resolver.resolve_source("II/349/ps1")
    assert src.name == "ps1_dr1"
    assert src.default_columns is not None
    assert "gmag" in src.default_columns
    # Data Lab tractor id → legacy_dr10, not a raw TAP_SCHEMA probe.
    src2 = resolver.resolve_source("ls_dr10.tractor")
    assert src2.name == "legacy_dr10"
    assert src2.access_identifier == "ls_dr10.tractor"


def test_source_from_table_id_uses_mock_schema(monkeypatch):
    resolver = CatalogueResolver()

    def fake_schema(tap_url, table_id, auth_session=None):
        return {
            "columns": pl.DataFrame({"column_name": ["RAJ2000", "DEJ2000"], "unit": ["deg", None]}),
            "columns_count": 5,
            "ra_column": "RAJ2000",
            "dec_column": "DEJ2000",
            "columns_list": ["objID", "RAJ2000", "DEJ2000", "gmag", "rmag"],
            "access_identifier": table_id.strip('"'),
        }

    monkeypatch.setattr("xmatcher.resolver.get_table_schema", fake_schema)
    # Unknown VizieR id (not in bundled config) → ad-hoc TAP path.
    src = resolver.resolve_source("II/999/not_a_real_cat")
    assert not src.is_local
    assert src.access_method == "tap"
    assert src.access_identifier == "II/999/not_a_real_cat"
    assert src.ra_column == "RAJ2000"

    with pytest.raises(InputError):
        resolver.resolve_source("not_a_catalogue_or_table")


def test_the_default_endpoint_comes_before_the_guess(monkeypatch):
    """``CatalogueResolver(endpoint=...)`` had no effect: a guess is made for every table id."""
    asked = []

    def fake_schema(tap_url, table_id, auth_session=None):
        asked.append(tap_url)
        return {
            "columns": pl.DataFrame({"column_name": ["ra", "dec"], "unit": ["deg", "deg"]}),
            "columns_count": 2,
            "ra_column": "ra",
            "dec_column": "dec",
            "columns_list": ["ra", "dec"],
            "access_identifier": table_id,
        }

    monkeypatch.setattr("xmatcher.resolver.get_table_schema", fake_schema)
    urls = [
        CatalogueResolver(endpoint=default).resolve_source("cfht.object", overrides).tap_url
        for default, overrides in (
            (None, {}),
            ("cadc", {}),
            ("cadc", {"endpoint": "gaia"}),
        )
    ]
    assert urls == asked
    hosts = ("datalab.noirlab.edu", "cadc-ccda", "gea.esac.esa.int")
    assert all(host in url for host, url in zip(hosts, urls, strict=True))


def _gaia(**settings):
    return {"catalogues": {"gaia_dr3_cds": settings}}


@pytest.mark.parametrize(
    ("overlay", "message"),
    [
        (
            _gaia(ra_err_colum="e_RA"),
            "unknown setting 'ra_err_colum' in catalogue 'gaia_dr3_cds' "
            "(did you mean ra_err_column or dec_err_column?)",
        ),
        (_gaia(sync={"rate_limit": 2}), "'rate_limit' under 'sync' in catalogue 'gaia_dr3_cds'"),
        ({"catalogue_alias": {"g": "gaia"}}, "'catalogue_alias' at the top level (did you mean"),
        ({"cache": {"roots": ["/data"]}}, "'roots' in 'cache' (did you mean root"),
        ({"stilts_config": {"java_opt": "-Xmx4G"}}, "'java_opt' in 'stilts_config' (did you mean"),
        # Values that a match would misread, or fail on much later.
        ({"stilts_config": ["-Xmx4G"]}, "'stilts_config' at the top level must be a mapping"),
        ({"archives": {"cds": None}}, "archive 'cds' is empty"),
        ({"catalogue_aliases": ["g"]}, "'catalogue_aliases' at the top level must be a mapping"),
        ({"catalogue_aliases": {"g": 3}}, "the catalogue of alias 'g' must be text, not 3"),
        (_gaia(archive=["cds"]), "'archive' in catalogue 'gaia_dr3_cds' must be text"),
        (_gaia(ra_column=["ra"]), "'ra_column' in catalogue 'gaia_dr3_cds' must be text"),
        (_gaia(also_at="gaia_esa"), "must be a list of names, not 'gaia_esa'"),
        (_gaia(default_columns="ra, dec"), "must be a list of names, not 'ra, dec'"),
        (_gaia(epoch="J2016"), "must be a number, not 'J2016'."),
        (_gaia(default_pos_error_arcsec="1e-3"), "not '1e-3' (text to YAML; write a number"),
        (_gaia(default_pos_error_arcsec=-1), "must be a number, 0 or more, not -1"),
        (_gaia(hats_nrows=1.5), "must be a whole number, not 1.5"),
        (_gaia(local_paths={"a": 1}), "must be a name or path, or a list of them"),
        (_gaia(photometry={"passband": "g"}), "must be a list of mappings"),
        ({"cache": {"rate_limit_rps": -1}}, "'rate_limit_rps' in 'cache' must be a number, 0 or"),
        ({"cache": {"min_free_gib": True}}, "'min_free_gib' in 'cache' must be a number, 0 or"),
    ],
)
def test_a_misspelt_or_unusable_setting_is_an_error_that_names_its_file(
    tmp_path, monkeypatch, overlay, message
):
    path = tmp_path / "xmatcher.yaml"
    path.write_text(yaml.safe_dump(overlay))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ConfigError) as error:
        CatalogueResolver()
    assert str(error.value).startswith(f"{path}: ")
    assert message in str(error.value)


def test_the_error_names_the_file_at_fault_and_every_problem_in_it(tmp_path, monkeypatch):
    user = tmp_path / "user.yaml"
    monkeypatch.setattr("xmatcher.user_config.user_config_path", lambda: user)
    user.write_text("cache: {roots: /data}\ncatalogues: {gaia_dr3_cds: {epoch: J2016}}\n")
    (tmp_path / "xmatcher.yaml").write_text("catalogue_aliases: {g: gaia_dr3_cds}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ConfigError, match="'roots'.*; 'epoch'") as error:
        CatalogueResolver()
    assert str(error.value).startswith(f"{user}: ")


def test_an_unknown_error_unit_is_found_when_the_file_is_read(tmp_path, monkeypatch):
    (tmp_path / "xmatcher.yaml").write_text(yaml.safe_dump(_gaia(pos_err_units="marcsec")))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ConfigError, match="gaia_dr3_cds.*'marcsec'"):
        CatalogueResolver()


def test_an_empty_block_changes_nothing_and_a_null_unsets_a_setting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    bundled = CatalogueResolver()
    blocks = "archives:\ncatalogues:\ncatalogue_aliases:\ncache:\nstilts_config:\n"
    (tmp_path / "xmatcher.yaml").write_text(blocks)
    assert CatalogueResolver().config == bundled.config

    assert bundled.resolve_source("gaia").pm_ra_column == "pmRA"
    (tmp_path / "xmatcher.yaml").write_text(
        yaml.safe_dump(_gaia(pm_ra_column=None, pm_dec_column=None) | {"cache": {"root": None}})
    )
    changed = CatalogueResolver()
    assert changed.resolve_source("gaia").pm_ra_column is None
    assert changed.cache_config() == {}

    (tmp_path / "xmatcher.yaml").write_text(yaml.safe_dump(_gaia(ra_column=None)))
    with pytest.raises(ConfigError, match="missing 'ra_column'"):
        CatalogueResolver()


def test_an_adopted_archive_with_former_settings_still_loads(tmp_path, monkeypatch):
    """``adopt`` copies whole archives into the user's file, so those are not checked."""
    archive = {"tap_service": {"adql_features": ["cone_search"]}, "service_priority": []}
    (tmp_path / "xmatcher.yaml").write_text(yaml.safe_dump({"archives": {"cds": archive}}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    source = CatalogueResolver().resolve_source("gaia")
    assert source.tap_url == "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"


_ENTRY = {
    "archive": "cds",
    "service_id": "tap_service",
    "access_identifier": "II/999/test",
    "ra_column": "RAJ2000",
    "dec_column": "DEJ2000",
}


@pytest.mark.parametrize(
    "text",
    [
        "# ours\ncache:\n  min_free_gib: 5  # agreed\n",
        "# ours\narchives:\n    # one\n    cds: {}\ncatalogues: {}  # none yet\n",
        "# ours\ncatalogues:\n\n    # first\n    other:\n        archive: cds\n"
        "        service_id: x\n        access_identifier: y\n        ra_column: ra\n"
        "        dec_column: dec\n# the end\ncatalogue_aliases:\n",
    ],
)
def test_adopt_keeps_the_rest_of_the_file(tmp_path, text):
    """It wrote the file anew, without its comments, and replaced a link by a copy."""
    target = tmp_path / "dotfiles" / "xm.yaml"
    target.parent.mkdir()
    target.write_text(text)
    link = tmp_path / "xmatcher.yaml"
    link.symlink_to(target)
    before = yaml.safe_load(text)
    append_catalogue_to_user_config("mine", _ENTRY, path=link, alias="m")
    assert link.is_symlink()
    written = target.read_text()
    data = yaml.safe_load(written)
    assert data["catalogues"] == {**(before.get("catalogues") or {}), "mine": _ENTRY}
    assert data["catalogue_aliases"] == {"m": "mine"} and "cds" in data["archives"]
    assert data.get("cache") == before.get("cache")
    kept = iter(written.splitlines())
    comments = [line.split("#")[1] for line in text.splitlines() if "#" in line]
    assert all(any(comment in line for line in kept) for comment in comments)


def test_adopt_into_blocks_in_braces(tmp_path):
    path = tmp_path / "xmatcher.yaml"
    other = {**_ENTRY, "access_identifier": "II/1/x"}
    path.write_text(yaml.safe_dump({"catalogues": {"other": other}}, default_flow_style=True))
    append_catalogue_to_user_config("mine", _ENTRY, path=path)
    assert yaml.safe_load(path.read_text())["catalogues"] == {"other": other, "mine": _ENTRY}
