"""``find="unique"``: a one-to-one assignment, best-ranked pairs first."""

import numpy as np
import polars as pl
import pytest

from xmatcher import _torchsky, matchers
from xmatcher.cli import _build_match_subparser, _build_params
from xmatcher.crossmatch import CrossMatch
from xmatcher.exceptions import CrossMatchError
from xmatcher.matchers import MatchSpec, _one_to_one, build_nway_frame, sky_match
from xmatcher.sources import CatalogueSource

_ENGINES = ["fast", "zone", "astropy", "torchsky"]
_ARCSEC = 1.0 / 3600.0


def _src(name):
    return CatalogueSource(
        name=name,
        is_local=True,
        ra_column="ra",
        dec_column="dec",
        ra_err_column="e_ra",
        dec_err_column="e_dec",
        pos_err_units="arcsec",
        frame="icrs",
    )


def _match(left, right, **kwargs):
    engine = kwargs.pop("engine", "fast")
    spec = MatchSpec(**kwargs)
    return sky_match(_src("L"), _src("R"), left.lazy(), right.lazy(), spec, engine=engine).collect()


def _greedy_reference(left_idx, right_idx, seps, rank):
    """Sequential greedy in the documented order (the definition)."""
    rank = np.where(np.isfinite(rank), rank, np.inf)
    order = np.lexsort((left_idx, right_idx, seps, rank))
    used_l, used_r, kept = set(), set(), []
    for pos in order:
        li, ri = int(left_idx[pos]), int(right_idx[pos])
        if li in used_l or ri in used_r:
            continue
        used_l.add(li)
        used_r.add(ri)
        kept.append(int(pos))
    return sorted(kept)


@pytest.mark.parametrize("max_rounds", [1, 2, 64])
@pytest.mark.parametrize("seed", range(12))
def test_one_to_one_equals_sequential_greedy(seed, max_rounds, monkeypatch):
    monkeypatch.setattr(matchers, "_UNIQUE_MAX_ROUNDS", max_rounds)
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    left_idx = rng.integers(0, max(1, n // 3), n)
    right_idx = rng.integers(0, max(1, n // 4), n)
    # Coarse values force ties on rank and separation; some ranks are invalid.
    seps = rng.integers(0, 5, n).astype(float)
    rank = rng.integers(0, 6, n).astype(float)
    rank[rng.random(n) < 0.05] = np.nan
    # Duplicate (left, right) pairs must not break the assignment either.
    got = _one_to_one(left_idx, right_idx, seps, rank)
    assert sorted(got.tolist()) == _greedy_reference(left_idx, right_idx, seps, rank)
    assert np.unique(left_idx[got]).size == got.size
    assert np.unique(right_idx[got]).size == got.size
    assert np.all(np.diff(left_idx[got]) >= 0)


def test_one_to_one_empty():
    empty = np.array([], dtype=np.int64)
    assert _one_to_one(empty, empty, empty.astype(float), empty.astype(float)).size == 0


def _contested():
    """Two primaries whose nearest counterpart is the same source R0.

    L0 is 0.2" from R0, L1 is 0.5" from R0 and 0.9" from R1.
    """
    left = pl.DataFrame(
        {"ra": [10.0, 10.0], "dec": [0.0, 0.7 * _ARCSEC], "e_ra": 0.3, "e_dec": 0.3}
    ).with_row_index("lid")
    right = pl.DataFrame(
        {
            "ra": [10.0, 10.0],
            "dec": [0.2 * _ARCSEC, 1.6 * _ARCSEC],
            "e_ra": 0.3,
            "e_dec": 0.3,
        }
    ).with_row_index("rid")
    return left, right


def test_best_shares_a_counterpart_and_unique_does_not():
    left, right = _contested()
    best = _match(left, right, radius_arcsec=2.0, find="best").sort("lid")
    assert best["rid"].to_list() == [0, 0]

    unique = _match(left, right, radius_arcsec=2.0, find="unique").sort("lid")
    assert unique["lid"].to_list() == [0, 1]
    assert unique["rid"].to_list() == [0, 1]
    assert unique["sep_arcsec"].to_numpy() == pytest.approx([0.2, 0.9], abs=1e-6)


def test_unique_drops_a_primary_whose_only_candidate_is_taken():
    left, right = _contested()
    unique = _match(left, right, radius_arcsec=0.6, find="unique")
    assert unique["lid"].to_list() == [0]
    assert unique["rid"].to_list() == [0]

    kept = _match(left, right, radius_arcsec=0.6, find="unique", join_type="all1").sort("lid")
    assert kept["lid"].to_list() == [0, 1]
    assert kept["rid"].to_list() == [0, None]


def test_unique_filter_rejects_without_replacement():
    left, right = _contested()
    out = _match(left, right, radius_arcsec=2.0, find="unique", filter_expr="rid = 1")
    # L0 -> R0 is rejected by the filter, and L1 keeps R1: R0 is not re-offered.
    assert out["lid"].to_list() == [1]
    assert out["rid"].to_list() == [1]


def test_unique_skyerr_ranks_by_normalised_separation():
    # R0 is 0.3" from L1 and 0.7" from L0, but L0's errors are large and L1's
    # tiny: L0 -> R0 is ~0.24 of its limit, L1 -> R0 ~0.85 of its limit.
    left = pl.DataFrame(
        {"ra": [10.0, 10.0], "dec": [0.0, 1.0 * _ARCSEC], "e_ra": [0.4, 0.03], "e_dec": [0.4, 0.03]}
    ).with_row_index("lid")
    right = pl.DataFrame(
        {"ra": [10.0, 10.0], "dec": [0.7 * _ARCSEC, 2.5 * _ARCSEC], "e_ra": 0.02, "e_dec": 0.02}
    ).with_row_index("rid")
    sky = _match(left, right, radius_arcsec=5.0, find="unique").sort("lid")
    assert list(zip(sky["lid"], sky["rid"], strict=True)) == [(0, 1), (1, 0)]

    kwargs = {"radius_arcsec": 5.0, "matcher": "skyerr", "max_error": 5.0}
    best = _match(left, right, find="best", **kwargs).sort("lid")
    assert best["rid"].to_list() == [0, 0]
    # R0 goes to L0; L1's only other candidate (R1, 1.5") is outside its limit.
    skyerr = _match(left, right, find="unique", **kwargs).sort("lid")
    assert list(zip(skyerr["lid"], skyerr["rid"], strict=True)) == [(0, 0)]


def _field(seed=3, n_left=300, n_right=260):
    rng = np.random.default_rng(seed)
    left = pl.DataFrame(
        {
            "ra": 150.0 + rng.uniform(0, 0.05, n_left),
            "dec": 2.0 + rng.uniform(0, 0.05, n_left),
            "e_ra": rng.uniform(0.1, 0.6, n_left),
            "e_dec": rng.uniform(0.1, 0.6, n_left),
        }
    ).with_row_index("lid")
    right = pl.DataFrame(
        {
            "ra": 150.0 + rng.uniform(0, 0.05, n_right),
            "dec": 2.0 + rng.uniform(0, 0.05, n_right),
            "e_ra": rng.uniform(0.1, 0.6, n_right),
            "e_dec": rng.uniform(0.1, 0.6, n_right),
        }
    ).with_row_index("rid")
    return left, right


@pytest.mark.parametrize("matcher", ["sky", "skyerr", "skyellipse"])
def test_unique_is_one_to_one_and_engine_independent(matcher):
    left, right = _field()
    kwargs = {"radius_arcsec": 8.0, "matcher": matcher, "max_error": 3.0}
    results = {}
    for engine in _ENGINES:
        if engine == "torchsky" and (not _torchsky.installed() or matcher == "skyellipse"):
            continue
        out = _match(left, right, find="unique", engine=engine, **kwargs).sort("lid")
        assert out["lid"].is_unique().all()
        assert out["rid"].is_unique().all()
        results[engine] = list(zip(out["lid"].to_list(), out["rid"].to_list(), strict=True))
    reference = results.pop("fast")
    assert reference, "the field should produce matches"
    for engine, pairs in results.items():
        assert pairs == reference, engine

    admitted = _match(left, right, find="all", **kwargs)
    admitted_pairs = set(zip(admitted["lid"].to_list(), admitted["rid"].to_list(), strict=True))
    assert set(reference) <= admitted_pairs
    # Every admitted pair has a row already taken: the assignment is maximal.
    used_l = {li for li, _ in reference}
    used_r = {ri for _, ri in reference}
    assert all(li in used_l or ri in used_r for li, ri in admitted_pairs)


def test_unique_scoring_matcher_keeps_scores():
    left, right = _field(seed=5)
    out = _match(left, right, radius_arcsec=8.0, matcher="auf", find="unique")
    assert out["lid"].is_unique().all()
    assert out["rid"].is_unique().all()
    assert "auf_prob" in out.columns
    assert out["auf_prob"].is_not_null().all()


def test_unique_extra_distance_cols_prefers_photometric_twin():
    # R0 is nearer L1 on the sky but L0's photometric twin; L1 matches R1.
    left = pl.DataFrame(
        {
            "ra": [10.0, 10.0],
            "dec": [0.0, 0.5 * _ARCSEC],
            "mag": [15.0, 19.0],
            "e_ra": 0.3,
            "e_dec": 0.3,
        }
    ).with_row_index("lid")
    right = pl.DataFrame(
        {
            "ra": [10.0, 10.0],
            "dec": [0.4 * _ARCSEC, 1.5 * _ARCSEC],
            "mag": [15.0, 19.0],
            "e_ra": 0.3,
            "e_dec": 0.3,
        }
    ).with_row_index("rid")
    out = _match(
        left, right, radius_arcsec=2.0, find="unique", extra_distance_cols={"mag": 1.0}
    ).sort("lid")
    assert out["rid"].to_list() == [0, 1]


def test_unique_is_rejected_where_a_global_assignment_is_not_available(tmp_path):
    with pytest.raises(CrossMatchError, match="N-way"):
        build_nway_frame([], None, find="unique")

    left, right = _field(seed=9, n_left=40, n_right=40)
    p1, p2 = tmp_path / "l.parquet", tmp_path / "r.parquet"
    left.write_parquet(p1)
    right.write_parquet(p2)
    with pytest.raises(CrossMatchError, match="find='unique'"):
        CrossMatch().crossmatch(
            p1,
            p2,
            output_file=tmp_path / "out.parquet",
            radius_arcsec=2.0,
            engine="fast",
            find="unique",
            memory_budget_bytes=4096,
            scratch_dir=tmp_path / "scratch",
            partition_order=2,
        )


def test_cli_accepts_matches_unique():
    parser = _build_match_subparser()
    params = _build_params(parser.parse_args(["a.parquet", "b.parquet", "--matches", "unique"]))
    assert params["find"] == "unique"


def test_spec_rejects_unknown_find():
    with pytest.raises(ValueError, match="unique"):
        MatchSpec(radius_arcsec=1.0, find="best1")
