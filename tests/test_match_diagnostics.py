"""Opt-in per-pair ambiguity columns (``diagnostics=True``, audit S13)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.exceptions import CrossMatchError, OptionError
from xmatcher.matchers import MatchSpec, sky_match
from xmatcher.sources import CatalogueSource

_DIAGNOSTICS = ["n_within", "second_sep_arcsec", "shared_right_count", "chance_match_prob"]
_ARCSEC = 1.0 / 3600.0


def _src(name, **kw):
    return CatalogueSource(name=name, is_local=True, ra_column="ra", dec_column="dec", **kw)


def _scene():
    """Two primaries sharing two candidates, and one isolated primary in a crowd."""
    left = pl.DataFrame(
        {"lid": [0, 1, 2], "ra": [10.0, 10.0, 20.0], "dec": [0.0, 1.2 * _ARCSEC, 0.0]}
    )
    ring = 8  # background sources 5" around primary 2: in its [1", 11"] annulus
    angles = np.linspace(0.0, 2.0 * math.pi, ring, endpoint=False)
    right = pl.DataFrame(
        {
            "rid": np.arange(3 + ring),
            "ra": np.r_[10.0, 10.0, 20.0, 20.0 + 5.0 * _ARCSEC * np.cos(angles)],
            "dec": np.r_[0.3, 0.9, 0.5, 5.0 * np.sin(angles)] * _ARCSEC,
        }
    )
    return left, right, ring


def _match(left, right, **spec):
    return sky_match(
        _src("l"),
        _src("r"),
        left.lazy(),
        right.lazy(),
        MatchSpec(radius_arcsec=1.0, diagnostics=True, **spec),
        engine="fast",
    ).collect()


def test_diagnostics_describe_every_admitted_candidate():
    left, right, ring = _scene()
    out = _match(left, right, matches="all").sort("lid", "rid")
    assert out.select("lid", "rid").rows() == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)]
    assert out["n_within"].to_list() == [2, 2, 2, 2, 1]
    assert out["shared_right_count"].to_list() == [2, 2, 2, 2, 1]
    assert out["second_sep_arcsec"][:4].to_list() == pytest.approx([0.9, 0.3, 0.3, 0.9])
    assert out["second_sep_arcsec"][4] is None
    # Each density counts one source more, at the mean of the three annuli
    # (itself one source up): an empty annulus (primaries 0 and 1) leaves a small chance.
    area = math.pi * (11.0**2 - 1.0**2)
    prior = area * 3 / (ring + 1)
    for row, sep, count in [(0, 0.3, 0), (1, 0.9, 0), (4, 0.5, ring)]:
        density = (count + 1) / (area + prior)
        assert out["chance_match_prob"][row] == pytest.approx(
            1 - math.exp(-math.pi * sep**2 * density)
        )


def test_an_empty_neighbourhood_leaves_a_chance_of_coincidence():
    left = pl.DataFrame({"lid": [0], "ra": [10.0], "dec": [0.0]})
    right = pl.DataFrame({"rid": [0], "ra": [10.0], "dec": [0.5 / 3600]})
    chance = _match(left, right)["chance_match_prob"].item()
    assert chance == pytest.approx(0.5**2 / (11.0**2 - 1.0**2) / 2, rel=0.01)


def test_diagnostics_with_find_best_count_the_dropped_candidates():
    left, right, _ = _scene()
    out = _match(left, right, matches="best").sort("lid")
    assert out.select("lid", "rid").rows() == [(0, 0), (1, 1), (2, 2)]
    assert out["n_within"].to_list() == [2, 2, 1]
    assert out["second_sep_arcsec"][:2].to_list() == pytest.approx([0.9, 0.9])


def test_diagnostics_are_opt_in():
    left, right, _ = _scene()
    out = sky_match(
        _src("l"), _src("r"), left.lazy(), right.lazy(), MatchSpec(radius_arcsec=1.0)
    ).collect()
    assert not set(_DIAGNOSTICS) & set(out.columns)


def _field(seed):
    rng = np.random.default_rng(seed)
    n = 300
    ra = 10.0 + rng.uniform(0.0, 0.02, n)
    dec = rng.uniform(0.0, 0.02, n)
    left = pl.DataFrame({"lid": np.arange(n), "ra": ra, "dec": dec, "err": 0.3, "mag": 18.0})
    m = 2 * n
    right = pl.DataFrame(
        {
            "rid": np.arange(m),
            "ra": np.r_[ra + rng.normal(0, 0.3, n) * _ARCSEC, 10 + rng.uniform(0, 0.02, n)],
            "dec": np.r_[dec + rng.normal(0, 0.3, n) * _ARCSEC, rng.uniform(0, 0.02, n)],
            "err": rng.uniform(0.1, 0.6, m),
            "mag": rng.uniform(15.0, 21.0, m),
        }
    )
    return left, right


@pytest.mark.parametrize(
    "match_method", ["angular-separation", "scaled-positional-errors", "likelihood-ratio", "auf"]
)
def test_diagnostics_do_not_change_the_best_pairs(match_method):
    left, right = _field(seed=3)
    side = {"ra_err_column": "err", "dec_err_column": "err"}
    spec = MatchSpec(
        radius_arcsec=2.0, match_method=match_method, matches="best", lr_magnitude_column="mag"
    )
    plain = sky_match(
        _src("l", **side), _src("r", **side), left.lazy(), right.lazy(), spec, engine="fast"
    ).collect()
    spec.diagnostics = True
    with_diagnostics = sky_match(
        _src("l", **side), _src("r", **side), left.lazy(), right.lazy(), spec, engine="fast"
    ).collect()
    assert (
        with_diagnostics.select("lid", "rid").sort("lid").rows()
        == plain.select("lid", "rid").sort("lid").rows()
    )
    assert (with_diagnostics["n_within"] >= 1).all()


def test_crossmatch_and_cli_carry_diagnostics(tmp_path):
    from xmatcher.cli import main

    left, right, _ = _scene()
    out = CrossMatch().crossmatch(left, right, radius_arcsec=1.0, diagnostics=True)
    assert set(_DIAGNOSTICS) <= set(out.columns)
    paths = [tmp_path / "l.parquet", tmp_path / "r.parquet"]
    left.write_parquet(paths[0])
    right.write_parquet(paths[1])
    result = tmp_path / "out.parquet"
    argv = ["match", *map(str, paths), "-r", "1", "--diagnostics", "-o", str(result)]
    assert main(argv) == 0
    assert set(_DIAGNOSTICS) <= set(pl.read_parquet(result).columns)


def test_diagnostics_of_two_catalogues_through_every_method():
    left, right, _ = _scene()
    cm = CrossMatch()
    pair = cm.crossmatch(left, right, radius_arcsec=1.0, diagnostics=True)
    names = ["lid", "rid", "sep_arcsec", *_DIAGNOSTICS]
    multi = cm.crossmatch_multi([left, right], radius_arcsec=1.0, diagnostics=True)
    assert multi.select(names).equals(pair.select(names))
    union = cm.union_match([left, right], radius_arcsec=1.0, diagnostics=True)
    both = union.filter(pl.col("sep_arcsec").is_not_null()).select(names)
    assert both.sort("lid").equals(pair.select(names).sort("lid"))


def test_a_chain_refuses_diagnostics_of_the_rows_kept_so_far():
    left, right, _ = _scene()
    for method in (CrossMatch().crossmatch_multi, CrossMatch().union_match):
        with pytest.raises(OptionError, match="only the rows kept so far would be counted"):
            method([left, right, right], radius_arcsec=1.0, diagnostics=True)


@pytest.mark.parametrize(
    "call",
    [
        lambda cm, f: cm.crossmatch(f, f, radius_arcsec=1.0, engine="ray-union", diagnostics=True),
        lambda cm, f: cm.crossmatch(
            f, f, f + ".out.parquet", radius_arcsec=1.0, memory_budget_bytes=1024, diagnostics=True
        ),
    ],
    ids=["ray", "bounded-memory"],
)
def test_diagnostics_need_an_in_memory_match(call, tmp_path):
    left, right, _ = _scene()
    path = tmp_path / "cat.parquet"
    pl.concat([left.drop("lid"), right.drop("rid")]).write_parquet(path)
    with pytest.raises(CrossMatchError, match="diagnostics"):
        call(CrossMatch(), str(path))
