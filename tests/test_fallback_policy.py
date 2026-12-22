"""A match runs the engine and matcher asked for, or fails."""

from __future__ import annotations

import builtins
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from xmatcher import CatalogueSource, CrossMatchError, MatchSpec, OptionError
from xmatcher.matchers import _local_match, _torchsky_match, sky_match


def _source(name: str, **kwargs) -> CatalogueSource:
    return CatalogueSource(
        name=name,
        is_local=True,
        ra_column="ra",
        dec_column="dec",
        **kwargs,
    )


def test_ray_engine_fails_when_ray_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ray", None)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    right = pl.DataFrame({"ra": [10.00005], "dec": [5.00005]})
    with pytest.raises(CrossMatchError, match=r"engine='ray' needs Ray.*xmatcher\[ray\]"):
        sky_match(
            _source("left"),
            _source("right"),
            left.lazy(),
            right.lazy(),
            MatchSpec(),
            engine="ray",
        ).collect()


@pytest.mark.parametrize("matcher", ["skyerr", "skyellipse"])
def test_error_matchers_never_run_without_errors(matcher) -> None:
    """They used to run a plain ``sky`` match with a warning."""
    frame = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    with pytest.raises(
        OptionError, match=r"catalogue 2 \('right'\) has none.*default_pos_error_arcsec_2"
    ):
        sky_match(
            _source("left", default_pos_error_arcsec=0.1),
            _source("right"),
            frame.lazy(),
            frame.lazy(),
            MatchSpec(matcher=matcher),
        )


def test_stilts_failure_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from xmatcher import stilts

    def broken(*args: object, **kwargs: object):
        raise RuntimeError("no JVM")

    monkeypatch.setattr(stilts, "stilts_sky_match", broken)
    frame = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    with pytest.raises(CrossMatchError, match="engine='stilts' failed: no JVM"):
        sky_match(
            _source("left"),
            _source("right"),
            frame.lazy(),
            frame.lazy(),
            MatchSpec(),
            engine="stilts",
        )


def test_fast_needs_no_healpix_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # engine="fast" is torchsky's zone index: no cdshealpix, no fallback.
    original_import = builtins.__import__

    def no_healpix(name: str, *args: object, **kwargs: object):
        if name == "cdshealpix":
            raise ImportError("test missing cdshealpix")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_healpix)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    right = pl.DataFrame({"ra": [10.00005], "dec": [5.00005]})
    l_idx, r_idx, _ = _local_match(
        left,
        right,
        _source("left"),
        _source("right"),
        MatchSpec(),
    )
    assert l_idx.tolist() == r_idx.tolist() == [0]


def test_auto_never_runs_stilts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xmatcher import stilts

    monkeypatch.setattr(stilts, "stilts_available", lambda _command: True)

    def stilts_must_not_run(*args: object, **kwargs: object):
        raise AssertionError("STILTS cannot implement this matcher")

    monkeypatch.setattr(stilts, "stilts_sky_match", stilts_must_not_run)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0], "rae": [0.1], "dee": [0.1]})
    right = pl.DataFrame({"ra": [10.00005], "dec": [5.0], "rae": [0.1], "dee": [0.1]})
    source_left = _source("left", ra_err_column="rae", dec_err_column="dee")
    source_right = _source("right", ra_err_column="rae", dec_err_column="dee")

    result = sky_match(
        source_left,
        source_right,
        left.lazy(),
        right.lazy(),
        MatchSpec(matcher="skyellipse"),
        engine="auto",
    ).collect()

    assert result.height == 1


def test_stilts_rejects_unsupported_match_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xmatcher import stilts

    monkeypatch.setattr(stilts, "stilts_available", lambda _command: True)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0], "rae": [0.1], "dee": [0.1]})
    right = pl.DataFrame({"ra": [10.00005], "dec": [5.0], "rae": [0.1], "dee": [0.1]})
    source_left = _source("left", ra_err_column="rae", dec_err_column="dee")
    source_right = _source("right", ra_err_column="rae", dec_err_column="dee")

    with pytest.raises(CrossMatchError, match="cannot honor matcher='skyellipse'"):
        sky_match(
            source_left,
            source_right,
            left.lazy(),
            right.lazy(),
            MatchSpec(matcher="skyellipse"),
            engine="stilts",
        )


def test_torchsky_engine_adapts_nearest_match_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    captured = {}

    def fake_crossmatch(left_ra, left_dec, right_ra, right_dec, *, radius_arcsec, find, **_kwargs):
        captured["inputs"] = (
            left_ra,
            left_dec,
            right_ra,
            right_dec,
            radius_arcsec,
            find,
        )
        return SimpleNamespace(
            left_index=np.array([0], dtype=np.int64),
            right_index=np.array([1], dtype=np.int64),
            separation_arcsec=np.array([0.25]),
        )

    monkeypatch.setattr("xmatcher.matchers._load_torchsky_crossmatch", lambda: fake_crossmatch)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    right = pl.DataFrame({"ra": [50.0, 10.00005], "dec": [5.0, 5.00005]})

    left_idx, right_idx, separation = _torchsky_match(
        left,
        right,
        _source("left"),
        _source("right"),
        MatchSpec(radius_arcsec=1.5),
    )

    assert left_idx.tolist() == [0]
    assert right_idx.tolist() == [1]
    assert separation.tolist() == [0.25]
    assert captured["inputs"][-2:] == (1.5, "best")


def test_torchsky_skyerr_nan_sigma_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")

    def fake_crossmatch(left_ra, left_dec, right_ra, right_dec, *, radius_arcsec, find, **_kwargs):
        return SimpleNamespace(
            left_index=np.array([0], dtype=np.int64),
            right_index=np.array([0], dtype=np.int64),
            separation_arcsec=np.array([0.0]),
        )

    monkeypatch.setattr("xmatcher.matchers._load_torchsky_crossmatch", lambda: fake_crossmatch)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0], "rae": [np.nan], "dee": [np.nan]})
    right = pl.DataFrame({"ra": [10.0], "dec": [5.0], "rae": [0.1], "dee": [0.1]})
    with pytest.raises(CrossMatchError, match="non-finite or negative RA position error"):
        _torchsky_match(
            left,
            right,
            _source("left", ra_err_column="rae", dec_err_column="dee"),
            _source("right", ra_err_column="rae", dec_err_column="dee"),
            MatchSpec(matcher="skyerr", max_error=3.0),
        )


@pytest.mark.parametrize(
    "spec",
    [
        MatchSpec(extra_distance_cols={"mag": 1.0}),
        MatchSpec(matcher="skyellipse"),
    ],
)
def test_torchsky_rejects_unsupported_semantics(spec: MatchSpec) -> None:
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0], "mag": [15.0]})
    right = pl.DataFrame({"ra": [10.00005], "dec": [5.00005], "mag": [15.1]})

    with pytest.raises(CrossMatchError, match="currently supports only"):
        sky_match(
            _source("left", default_pos_error_arcsec=0.1),
            _source("right", default_pos_error_arcsec=0.1),
            left.lazy(),
            right.lazy(),
            spec,
            engine="torchsky",
        ).collect()


def test_torchsky_missing_package_fails_loud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_torchsky():
        raise CrossMatchError("engine='torchsky' requires the optional torchsky package")

    monkeypatch.setattr("xmatcher.matchers._load_torchsky_crossmatch", missing_torchsky)
    left = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    right = pl.DataFrame({"ra": [10.00005], "dec": [5.00005]})

    with pytest.raises(CrossMatchError, match="requires the optional torchsky"):
        sky_match(
            _source("left"),
            _source("right"),
            left.lazy(),
            right.lazy(),
            MatchSpec(),
            engine="torchsky",
        ).collect()
