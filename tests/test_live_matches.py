"""Matches against the archives themselves, as a user makes them.

Opt-in, because it needs the archives to be up: run with ``XMATCHER_LIVE=1``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.cli import main
from xmatcher.exceptions import ArchiveUnreachableError, TapError

pytestmark = pytest.mark.skipif(
    os.environ.get("XMATCHER_LIVE") != "1",
    reason="live matches are opt-in: set XMATCHER_LIVE=1",
)

#: Fast stars at their J2000 positions, with their Gaia DR3 identifiers. They
#: move up to 160 arcsec between the two epochs.
STARS = pl.DataFrame(
    {
        "name": ["Barnard's star", "Proxima Centauri", "61 Cygni A", "Lalande 21185"],
        "ra": [269.4520770, 217.4289380, 316.7247483, 165.8341450],
        "dec": [4.6933650, -62.6794919, 38.7494174, 35.9698801],
        "gaia": [
            4472832130942575872,
            5853498713190525696,
            1872046609345556480,
            762815470562110464,
        ],
    }
)


#: What an error says when the archive, not xmatcher, is at fault.
ARCHIVE_DOWN = ("No connection to", "timed out", "502", "503", "504", "Connection")


def live[T](call: Callable[[], T]) -> T:
    """The result of ``call``; an archive that is down skips the test."""
    try:
        return call()
    except ArchiveUnreachableError as exc:
        pytest.skip(str(exc))
    except TapError as exc:
        if any(text in str(exc) for text in ARCHIVE_DOWN):
            pytest.skip(f"archive unavailable: {exc}")
        raise


def run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    """The output of a command that must succeed, unless its archive is down."""
    status = main(argv)
    captured = capsys.readouterr()
    if status and any(text in captured.err for text in ARCHIVE_DOWN):
        pytest.skip(captured.err.strip())
    assert status == 0, captured.err
    return captured.out


@pytest.fixture(autouse=True)
def private_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("XMATCHER_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("XMATCHER_MIN_FREE_GIB", "0")
    yield


@pytest.mark.parametrize("catalogue", ["gaia", "gaia_esa", "gaia_noirlab"])
def test_old_positions_of_fast_stars_find_their_gaia_sources(catalogue: str) -> None:
    def match() -> pl.DataFrame:
        with CrossMatch() as cm:
            return cm.crossmatch(
                STARS,
                catalogue,
                radius_arcsec=1.0,
                target_epoch=2000.0,
                epoch_1=2000.0,
                keep_rows="all-from-1",
            )

    result = live(match)
    identifier = next(name for name in ("source_id", "Source") if name in result.columns)
    found = dict(result.select("name", identifier).iter_rows())
    assert found == dict(STARS.select("name", "gaia").iter_rows())
    assert result["ra"].sort().equals(STARS["ra"].sort())


@pytest.mark.parametrize("catalogue", ["twomass", "allwise"])
def test_a_target_list_is_matched_from_the_command_line(
    tmp_path: Path, catalogue: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Three Hipparcos stars far apart: one small cone around each.
    targets, out = tmp_path / "targets.csv", tmp_path / "out.fits"
    targets.write_text("star,ra,dec\nVega,279.2347,38.7837\nM67,132.846,11.814\nPole,37.95,89.26\n")
    argv = ["match", str(targets), catalogue, "--radius-arcsec", "20", "-o", str(out)]
    run([*argv, "--keep-rows", "all-from-1"], capsys)
    from xmatcher.io_utils import scan_frame

    result = scan_frame(out).collect()
    assert result.height == 3
    assert result["sep_arcsec"].count() >= 1


@pytest.mark.parametrize("pair", [("gaia", "twomass"), ("gaia_noirlab", "allwise")])
def test_two_remote_catalogues_are_matched_over_a_cone(pair: tuple[str, str]) -> None:
    def match() -> pl.DataFrame:
        with CrossMatch() as cm:
            return cm.crossmatch(
                *pair,
                cone_ra_deg=132.846,
                cone_dec_deg=11.814,
                cone_radius_deg=0.1,
                radius_arcsec=1.0,
            )

    result = live(match)
    assert result.height > 100
    assert result["sep_arcsec"].is_between(0.0, 1.0).all()


def test_a_small_vizier_table_is_mirrored_and_matched(capsys: pytest.CaptureFixture[str]) -> None:
    table = "vizier:VII/118/ngc2000"
    run(["sync", table], capsys)
    m31 = pl.DataFrame({"ra": [10.6847], "dec": [41.2690]})
    with CrossMatch() as cm:
        result = cm.crossmatch(m31, table, radius_arcsec=120.0)
    assert "224" in str(result.row(0))


@pytest.mark.parametrize(
    "argv",
    [["search", "ngc2000"], ["describe", "gaia"], ["discover", "noirlab"], ["describe", "allwise"]],
)
def test_archives_can_be_browsed(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert run(argv, capsys).strip()
