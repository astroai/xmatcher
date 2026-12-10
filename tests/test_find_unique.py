"""``find="unique"`` (a one-to-one assignment, best-ranked pairs first) and
``find="mutual"`` (only the pairs that are the best of both their rows)."""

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


@pytest.mark.parametrize("find", ["unique", "mutual"])
def test_one_to_one_is_rejected_where_a_global_assignment_is_not_available(tmp_path, find):
    with pytest.raises(CrossMatchError, match="N-way"):
        build_nway_frame([], None, find=find)

    left, right = _field(seed=9, n_left=40, n_right=40)
    p1, p2 = tmp_path / "l.parquet", tmp_path / "r.parquet"
    left.write_parquet(p1)
    right.write_parquet(p2)
    with pytest.raises(CrossMatchError, match=f"find='{find}'"):
        CrossMatch().crossmatch(
            p1,
            p2,
            output_file=tmp_path / "out.parquet",
            radius_arcsec=2.0,
            engine="fast",
            find=find,
            memory_budget_bytes=4096,
            scratch_dir=tmp_path / "scratch",
            partition_order=2,
        )


@pytest.mark.parametrize("find", ["unique", "mutual"])
def test_cli_accepts_matches_unique_and_mutual(find):
    parser = _build_match_subparser()
    params = _build_params(parser.parse_args(["a.parquet", "b.parquet", "--matches", find]))
    assert params["find"] == find


def test_spec_rejects_unknown_find():
    with pytest.raises(ValueError, match="unique"):
        MatchSpec(radius_arcsec=1.0, find="best1")


# --------------------------------------------------------------------------- #
# HATS-native pixel path: the assignment is global, not per left pixel
# --------------------------------------------------------------------------- #
def _write_hats_tree(root, frame, order):
    """A one-order NESTED HATS tree of *frame* (one parquet per pixel)."""
    import astropy.units as u
    from astropy.coordinates import Latitude, Longitude

    lonlat_to_healpix = pytest.importorskip("cdshealpix.nested").lonlat_to_healpix
    pix = np.asarray(
        lonlat_to_healpix(
            Longitude(frame["ra"].to_numpy(), u.deg),
            Latitude(frame["dec"].to_numpy(), u.deg),
            order,
        ),
        dtype=np.int64,
    )
    root.mkdir(parents=True)
    (root / "properties").write_text("hats_col_ra=ra\nhats_col_dec=dec\nhats_npix_suffix=/\n")
    for p in np.unique(pix):
        pixel_dir = root / "dataset" / f"Norder={order}" / "Dir=0" / f"Npix={int(p)}"
        pixel_dir.mkdir(parents=True)
        frame.filter(pl.Series(pix == p)).write_parquet(pixel_dir / "catalog.parquet")
    return root, np.unique(pix).size


def _hats_src(name, root):
    return CatalogueSource(
        name=name,
        is_local=False,
        access_method="hats",
        access_identifier=str(root),
        ra_column="ra",
        dec_column="dec",
        ra_err_column="e_ra",
        dec_err_column="e_dec",
        pos_err_units="arcsec",
        frame="icrs",
    )


def _boundary_field(seed=11, n=900):
    """Dense sources over several order-8 pixels (~0.23 deg), pairs across edges."""
    rng = np.random.default_rng(seed)

    def side(name, size):
        return pl.DataFrame(
            {
                "ra": 45.0 + rng.uniform(0.0, 0.5, size),
                "dec": 10.0 + rng.uniform(0.0, 0.5, size),
                "e_ra": rng.uniform(0.2, 1.0, size),
                "e_dec": rng.uniform(0.2, 1.0, size),
            }
        ).with_row_index(name)

    return side("lid", n), side("rid", int(n * 0.8))


def _pairs(frame):
    return sorted(
        (int(li), int(ri))
        for li, ri in zip(frame["lid"].to_list(), frame["rid"].to_list(), strict=True)
        if ri is not None
    )


@pytest.mark.parametrize(
    ("join_type", "filter_expr"),
    [
        ("1and2", None),
        ("all1", None),
        ("1not2", None),
        ("1and2", "rid % 3 <> 0"),
        ("all1", "rid % 3 <> 0"),
        ("1not2", "rid % 3 <> 0"),
    ],
)
def test_hats_native_unique_equals_in_memory(tmp_path, join_type, filter_expr):
    from xmatcher import hats_native

    left, right = _boundary_field()
    lroot, n_left_pix = _write_hats_tree(tmp_path / "L", left, order=8)
    rroot, _ = _write_hats_tree(tmp_path / "R", right, order=8)
    assert n_left_pix >= 4, "the field must span several pixels"
    kwargs = {"radius_arcsec": 30.0, "join_type": join_type, "filter_expr": filter_expr}

    hats = hats_native.hats_native_crossmatch(
        _hats_src("L", lroot), _hats_src("R", rroot), MatchSpec(find="unique", **kwargs)
    )
    memory = _match(left, right, find="unique", **kwargs)
    assert not any(c.startswith("__xm_") for c in hats.columns)
    assert set(hats.columns) == set(memory.columns)
    assert sorted(hats["lid"].to_list()) == sorted(memory["lid"].to_list())
    if join_type != "1not2":
        assert _pairs(hats) == _pairs(memory)
        assert hats["rid"].drop_nulls().is_unique().all()

    # The pixel path really is different from a per-pixel assignment: with
    # find="best" some counterpart serves primaries in two different pixels.
    best = hats_native.hats_native_crossmatch(
        _hats_src("L", lroot), _hats_src("R", rroot), MatchSpec(find="best", radius_arcsec=30.0)
    )
    assert not best["rid"].is_unique().all()


@pytest.mark.parametrize("matcher", ["sky", "skyerr"])
def test_hats_native_unique_with_local_right_catalogue(tmp_path, matcher):
    from xmatcher import hats_native

    left, right = _boundary_field(seed=12, n=1500)
    lroot, _ = _write_hats_tree(tmp_path / "L", left, order=8)
    kwargs = {"radius_arcsec": 30.0, "matcher": matcher, "max_error": 10.0}
    hats = hats_native.hats_native_crossmatch(
        _hats_src("L", lroot),
        _src("R"),
        MatchSpec(find="unique", **kwargs),
        local_lf2=right.lazy(),
    )
    memory = _match(left, right, find="unique", **kwargs)
    assert _pairs(hats) == _pairs(memory)
    assert hats["rid"].is_unique().all()


def test_hats_native_unique_on_ray(tmp_path):
    pytest.importorskip("ray")
    from xmatcher import hats_native

    left, right = _boundary_field(seed=11)
    lroot, _ = _write_hats_tree(tmp_path / "L", left, order=8)
    rroot, _ = _write_hats_tree(tmp_path / "R", right, order=8)
    # fallback_policy="error": a Ray that cannot start fails the test instead
    # of quietly running the serial pixel path.
    spec = MatchSpec(radius_arcsec=30.0, find="unique", join_type="all1", fallback_policy="error")
    on_ray = hats_native.hats_native_crossmatch(
        _hats_src("L", lroot), _hats_src("R", rroot), spec, engine="ray"
    )
    memory = _match(left, right, radius_arcsec=30.0, find="unique", join_type="all1")
    assert _pairs(on_ray) == _pairs(memory)
    assert sorted(on_ray["lid"].to_list()) == sorted(memory["lid"].to_list())


@pytest.mark.parametrize("find", ["unique", "mutual"])
def test_nway_rejects_unique_before_resolving_catalogues(monkeypatch, find):
    # Rejected before any catalogue is resolved (downloaded, or a HATS tree
    # loaded whole), not only later in build_nway_frame.
    left, right = _field(seed=21, n_left=20, n_right=20)

    def resolved(*_args, **_kwargs):
        raise AssertionError("catalogues resolved before find was checked")

    monkeypatch.setattr(CrossMatch, "resolve_source", resolved)
    with pytest.raises(CrossMatchError, match="N-way"):
        CrossMatch().nway_match([left, right, right], radius_arcsec=2.0, find=find)


# --------------------------------------------------------------------------- #
# engine="stilts" (and "auto" when STILTS is installed)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("find", ["unique", "mutual"])
@pytest.mark.parametrize("engine", ["stilts", "auto"])
@pytest.mark.parametrize("join_type", ["1and2", "all1"])
def test_stilts_engine_supplies_candidates_and_unique_assigns(monkeypatch, engine, join_type, find):
    """STILTS returns every admitted pair; the assignment must still run.

    A stand-in returns STILTS's ``find=all`` inner join (computed here by the
    fast engine), so this runs without Java.
    """
    from xmatcher import stilts

    left, right = _field(seed=31, n_left=400, n_right=300)
    requests = []

    def fake_stilts(left_src, right_src, lft, rgt, spec, **kwargs):
        requests.append((spec.find, spec.join_type))
        return sky_match(left_src, right_src, lft.lazy(), rgt.lazy(), spec, engine="fast").collect()

    monkeypatch.setattr(stilts, "stilts_available", lambda *a, **k: True)
    monkeypatch.setattr(stilts, "stilts_sky_match", fake_stilts)
    kwargs = {"radius_arcsec": 20.0, "find": find, "join_type": join_type}
    got = _match(left, right, engine=engine, fallback_policy="error", **kwargs)
    monkeypatch.undo()
    expected = _match(left, right, engine="fast", **kwargs)
    assert requests == [("all", "1and2")]
    assert got.columns == expected.columns
    assert _pairs(got) == _pairs(expected)
    assert sorted(got["lid"].to_list()) == sorted(expected["lid"].to_list())
    assert got["rid"].drop_nulls().is_unique().all()


@pytest.mark.parametrize("matcher", ["sky", "skyerr"])
def test_real_stilts_engine_unique_matches_fast(matcher):
    from xmatcher import stilts

    if not stilts.stilts_available():
        pytest.skip("STILTS is not installed")
    left, right = _field(seed=32, n_left=500, n_right=400)
    kwargs = {"radius_arcsec": 20.0, "find": "unique", "matcher": matcher, "max_error": 10.0}
    on_stilts = _match(left, right, engine="stilts", fallback_policy="error", **kwargs)
    on_fast = _match(left, right, engine="fast", **kwargs)
    assert _pairs(on_stilts) == _pairs(on_fast)
    assert on_stilts["rid"].is_unique().all()


# --------------------------------------------------------------------------- #
# find="mutual": the pairs that are the best of both their rows
# --------------------------------------------------------------------------- #
def _mutual_reference(left_idx, right_idx, seps, rank):
    """Pairs first, in the documented order, for both their rows (the definition)."""
    rank = np.where(np.isfinite(rank), rank, np.inf)
    order = np.lexsort((left_idx, right_idx, seps, rank))
    best_l: dict[int, int] = {}
    best_r: dict[int, int] = {}
    for pos in order.tolist():
        best_l.setdefault(int(left_idx[pos]), pos)
        best_r.setdefault(int(right_idx[pos]), pos)
    return sorted(pos for pos in best_l.values() if best_r[int(right_idx[pos])] == pos)


@pytest.mark.parametrize("seed", range(12))
def test_mutual_keeps_the_pairs_best_for_both_rows(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    left_idx = rng.integers(0, max(1, n // 3), n)
    right_idx = rng.integers(0, max(1, n // 4), n)
    seps = rng.integers(0, 5, n).astype(float)
    rank = rng.integers(0, 6, n).astype(float)
    rank[rng.random(n) < 0.05] = np.nan
    mutual = _one_to_one(left_idx, right_idx, seps, rank, mutual=True)
    assert sorted(mutual.tolist()) == _mutual_reference(left_idx, right_idx, seps, rank)
    unique = _one_to_one(left_idx, right_idx, seps, rank)
    assert set(mutual.tolist()) <= set(unique.tolist())
    assert np.all(np.diff(left_idx[mutual]) >= 0)


def test_mutual_drops_a_row_whose_best_counterpart_prefers_another():
    left, right = _contested()
    # L1's best is R0, whose best is L0; R1's best is L1, whose best is R0.
    mutual = _match(left, right, radius_arcsec=2.0, find="mutual")
    assert list(zip(mutual["lid"], mutual["rid"], strict=True)) == [(0, 0)]
    unique = _match(left, right, radius_arcsec=2.0, find="unique").sort("lid")
    assert unique["rid"].to_list() == [0, 1]
    kept = _match(left, right, radius_arcsec=2.0, find="mutual", join_type="all1").sort("lid")
    assert kept["lid"].to_list() == [0, 1]
    assert kept["rid"].to_list() == [0, None]


@pytest.mark.parametrize("matcher", ["sky", "skyerr", "skyellipse"])
def test_mutual_pairs_are_each_others_best_on_every_engine(matcher):
    left, right = _field(seed=4)
    kwargs = {"radius_arcsec": 8.0, "matcher": matcher, "max_error": 3.0}
    results = {}
    for engine in _ENGINES:
        if engine == "torchsky" and (not _torchsky.installed() or matcher == "skyellipse"):
            continue
        out = _match(left, right, find="mutual", engine=engine, **kwargs)
        assert out["lid"].is_unique().all()
        assert out["rid"].is_unique().all()
        results[engine] = sorted(zip(out["lid"].to_list(), out["rid"].to_list(), strict=True))
    reference = results.pop("fast")
    assert reference, "the field should produce matches"
    for engine, pairs in results.items():
        assert pairs == reference, engine

    # The definition, from find="best" run from each side.
    best_l = _match(left, right, find="best", **kwargs)
    best_r = _match(right, left, find="best", **kwargs)
    best_of_l = dict(zip(best_l["lid"].to_list(), best_l["rid"].to_list(), strict=True))
    best_of_r = dict(zip(best_r["rid"].to_list(), best_r["lid"].to_list(), strict=True))
    assert reference == sorted((li, ri) for li, ri in best_of_l.items() if best_of_r.get(ri) == li)
    unique = _match(left, right, find="unique", **kwargs)
    assert set(reference) <= set(zip(unique["lid"].to_list(), unique["rid"].to_list(), strict=True))


@pytest.mark.parametrize("join_type", ["1and2", "all1"])
def test_hats_native_mutual_equals_in_memory(tmp_path, join_type):
    from xmatcher import hats_native

    left, right = _boundary_field()
    lroot, _ = _write_hats_tree(tmp_path / "L", left, order=8)
    rroot, _ = _write_hats_tree(tmp_path / "R", right, order=8)
    kwargs = {"radius_arcsec": 30.0, "join_type": join_type}
    hats = hats_native.hats_native_crossmatch(
        _hats_src("L", lroot), _hats_src("R", rroot), MatchSpec(find="mutual", **kwargs)
    )
    memory = _match(left, right, find="mutual", **kwargs)
    assert not any(c.startswith("__xm_") for c in hats.columns)
    assert _pairs(hats) == _pairs(memory)
    assert sorted(hats["lid"].to_list()) == sorted(memory["lid"].to_list())


def test_real_stilts_find_best_equals_mutual(tmp_path):
    """STILTS ``tmatch2 find=best`` (TOPCAT's symmetric best match) is ``mutual``."""
    from xmatcher import stilts

    base = stilts._resolve_base_command(None)
    if base is None:
        pytest.skip("STILTS is not installed")
    left, right = _field(seed=33, n_left=500, n_right=400)
    p1, p2, out = tmp_path / "l.csv", tmp_path / "r.csv", tmp_path / "best.csv"
    left.select("lid", "ra", "dec").write_csv(p1)
    right.select("rid", "ra", "dec").write_csv(p2)
    stilts._run_stilts(
        base,
        "tmatch2",
        {
            "in1": p1,
            "ifmt1": "csv",
            "in2": p2,
            "ifmt2": "csv",
            "matcher": "sky",
            "values1": "ra dec",
            "values2": "ra dec",
            "params": 20.0,
            "find": "best",
            "join": "1and2",
            "out": out,
            "ofmt": "csv",
        },
    )
    native = pl.read_csv(out)
    mutual = _match(left, right, radius_arcsec=20.0, find="mutual")
    assert native.height > 0
    assert sorted(zip(native["lid"].to_list(), native["rid"].to_list(), strict=True)) == _pairs(
        mutual
    )
