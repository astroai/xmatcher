"""Epoch candidates: closest approach, and the partitioned search against brute force."""

from __future__ import annotations

import logging
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import torch

from xmatcher import epoch_candidates
from xmatcher.exceptions import CrossMatchError, InputError

torchsky_catalogs = pytest.importorskip("torchsky.catalogs")
torchsky_wcs = pytest.importorskip("torchsky.wcs")
T = 2017.5


def _sep_arcsec(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = (np.radians(np.asarray(x, float)) for x in (ra1, dec1, ra2, dec2))
    h = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((a2 - a1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(h))) * 3600.0


def _moved(ra, dec, pmra, pmdec, epoch):
    # a source with either component missing has no motion (the model)
    pmra, pmdec = np.asarray(pmra, float), np.asarray(pmdec, float)
    known = np.isfinite(pmra) & np.isfinite(pmdec)
    lon, lat = torchsky_wcs.propagate_proper_motion(
        np.asarray(ra, float),
        np.asarray(dec, float),
        np.where(known, pmra, 0.0),
        np.where(known, pmdec, 0.0),
        source_epoch_jyear=T,
        target_epoch_jyear=np.asarray(epoch, float),
    )
    return lon.numpy(), lat.numpy()


def _unit_and_velocity(ra, dec, pmra, pmdec):
    a, d = np.radians(ra), np.radians(dec)
    unit = np.stack((np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)), axis=1)
    east = np.stack((-np.sin(a), np.cos(a), np.zeros_like(a)), axis=1)
    north = np.stack((-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)), axis=1)
    known = np.isfinite(pmra) & np.isfinite(pmdec)  # half a motion is none
    pmra, pmdec = np.where(known, pmra, 0.0), np.where(known, pmdec, 0.0)
    return unit, np.radians(1.0 / 3.6e6) * (pmra[:, None] * east + pmdec[:, None] * north)


def _closest(q_ra, q_dec, ra, dec, pmra, pmdec, dt0, dt1):
    """Reference in NumPy: ``(smallest, largest separation, years to the smallest)``."""
    q, _ = _unit_and_velocity(q_ra, q_dec, np.zeros_like(q_ra), np.zeros_like(q_ra))
    p, v = _unit_and_velocity(ra, dec, pmra, pmdec)
    a, b, e = ((x * y).sum(1) for x, y in ((p, q), (v, q), (v, v)))

    def sep(dt):
        m = p + dt[:, None] * v
        return np.degrees(np.arctan2(np.linalg.norm(np.cross(m, q), axis=1), (m * q).sum(1))) * 3600

    turns = (e > 0) & (a != 0)
    turn = np.clip(np.where(turns, b / np.where(turns, a * e, 1.0), dt0), dt0, dt1)
    times = np.stack((dt0, turn, dt1))
    seps = np.stack([sep(t) for t in times])
    return seps.min(0), seps.max(0), times[seps.argmin(0), np.arange(q.shape[0])]


def test_the_reference_matches_sampled_tracks():
    rng = np.random.default_rng(3)
    n = 300
    ra = rng.uniform(0, 360, n)
    dec = np.concatenate([rng.uniform(-89, 89, n - 4), [89.99, -89.99, 0.0, 0.0]])
    ra[-2:] = [359.9999, 0.0001]  # across RA 0/360
    pmra = rng.normal(0, 3000, n)
    pmdec = rng.normal(0, 3000, n)
    pmra[:20] = np.nan  # no motion: static, even with pmdec known
    dt0 = rng.uniform(-30, 5, n)
    dt1 = dt0 + rng.uniform(0, 30, n)
    # the fixed points: near each track at a random time inside or outside its window
    tq = rng.uniform(dt0 - 10, dt1 + 10)
    q_ra, q_dec = _moved(ra, dec, pmra, pmdec, T + tq)
    q_dec = np.clip(q_dec + rng.normal(0, 2, n) / 3600, -90, 90)
    s_min, s_max, t_min = _closest(q_ra, q_dec, ra, dec, pmra, pmdec, dt0, dt1)

    def sampled(lo, hi, k=2001):
        tt = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, k)[None, :]
        g_ra, g_dec = _moved(*(np.repeat(x, k) for x in (ra, dec, pmra, pmdec)), T + tt.ravel())
        return tt, _sep_arcsec(np.repeat(q_ra, k), np.repeat(q_dec, k), g_ra, g_dec).reshape(n, -1)

    tt, seps = sampled(dt0, dt1)
    assert np.all(s_min <= seps.min(1) + 1e-6)  # never above any sampled separation
    assert np.allclose(s_max, seps.max(1), atol=1e-6)
    step = (dt1 - dt0) / 2000
    best = tt[np.arange(n), seps.argmin(1)]
    _, fine = sampled(np.maximum(best - step, dt0), np.minimum(best + step, dt1))
    assert np.allclose(
        s_min, fine.min(1), atol=1e-4
    )  # the sampled minimum, refined (6"/yr x 1e-5 yr)
    assert np.all((t_min >= dt0) & (t_min <= dt1))
    # a known epoch: the separation at that epoch, as torchsky propagates it
    s_at, s_at_max, _ = _closest(q_ra, q_dec, ra, dec, pmra, pmdec, dt0, dt0)
    m_ra, m_dec = _moved(ra, dec, pmra, pmdec, T + dt0)
    assert np.allclose(s_at, _sep_arcsec(q_ra, q_dec, m_ra, m_dec), atol=1e-6) and np.array_equal(
        s_at, s_at_max
    )


BASE = 6  # order of the toy tree's cells (0.9 deg), one cell split to BASE + 1


def _h29(ra, dec):
    return torchsky_catalogs.healpix29(
        torch.tensor(np.asarray(ra, float)), torch.tensor(np.asarray(dec, float))
    ).numpy()


def _write_tree(root, ref: pl.DataFrame, split: int, epoch: str | None = "J2017.5"):
    """A HATS tree of order-BASE cells, one of them (``split``) split into order BASE + 1."""
    h29 = _h29(ref["ra"].to_numpy(), ref["dec"].to_numpy())
    p_base = h29 >> (2 * (29 - BASE))
    p_fine = h29 >> (2 * (28 - BASE))
    order = np.where(p_base == split, BASE + 1, BASE)
    pix = np.where(p_base == split, p_fine, p_base)
    for o, p in sorted(set(zip(order.tolist(), pix.tolist(), strict=True))):
        d = root / "dataset" / f"Norder={o}" / "Dir=0"
        d.mkdir(parents=True, exist_ok=True)
        ref.filter(pl.Series((order == o) & (pix == p))).write_parquet(d / f"Npix={p}.parquet")
    props = ["hats_col_ra=ra", "hats_col_dec=dec", "hats_cols_survey_id=source_id"]
    if epoch:
        props.append(f"hats_coordinate_epoch={epoch}")
    (root / "hats.properties").write_text("\n".join(props) + "\n")
    return root


@pytest.fixture(scope="module")
def sky(tmp_path_factory):
    """A reference across RA 0/360 with fast stars, and measurements on and near its tracks."""
    rng = np.random.default_rng(11)
    n = 4000
    ra = rng.uniform(-2, 2, n) % 360
    dec = rng.uniform(28, 32, n)
    fast = rng.random(n) < 0.05
    pmra = np.where(fast, rng.normal(0, 4000, n), rng.normal(0, 20, n))
    pmdec = np.where(fast, rng.normal(0, 4000, n), rng.normal(0, 20, n))
    pmra[:30] = np.nan  # two-parameter solutions: no motion
    pmdec[:30] = np.nan
    # ten 8"/yr stars that were in another cell in 1990 (220" away)
    t_ra, t_dec = rng.uniform(-2, 2, 4000) % 360, rng.uniform(28.5, 31.5, 4000)
    ang = rng.uniform(0, 2 * np.pi, 4000)
    t_pmra, t_pmdec = 8000 * np.cos(ang), 8000 * np.sin(ang)
    o_ra, o_dec = _moved(t_ra, t_dec, t_pmra, t_pmdec, np.full(4000, 1990.0))
    cross = np.flatnonzero(
        (_h29(t_ra, t_dec) >> (2 * (29 - BASE))) != (_h29(o_ra, o_dec) >> (2 * (29 - BASE)))
    )[:10]
    assert cross.size == 10
    ra, dec = np.concatenate([ra, t_ra[cross]]), np.concatenate([dec, t_dec[cross]])
    pmra, pmdec = np.concatenate([pmra, t_pmra[cross]]), np.concatenate([pmdec, t_pmdec[cross]])
    fast = np.concatenate([fast, np.zeros(10, bool)])
    n += 10
    ref = pl.DataFrame(
        {
            "source_id": np.arange(n, dtype=np.int64) + 10**15,
            "ra": ra,
            "dec": dec,
            "pmra": pmra,
            "pmdec": pmdec,
            "g": rng.uniform(5, 20, n),
        }  # fmt: skip
    )
    cells, counts = np.unique(_h29(ra, dec) >> (2 * (29 - BASE)), return_counts=True)
    root = _write_tree(tmp_path_factory.mktemp("ref"), ref, split=int(cells[np.argmax(counts)]))
    m = 600
    k = rng.choice(n, m)
    k[:200] = rng.choice(np.flatnonzero(fast), 200)  # many on fast tracks
    known = rng.random(m) < 0.5
    t0 = np.where(known, rng.uniform(1990, 2025, m), 1990.0)
    t1 = np.where(known, t0, 2025.0)
    seen = rng.uniform(1985, 2030, m)  # sometimes outside the window: then mostly no match
    q_ra, q_dec = _moved(ra[k], dec[k], pmra[k], pmdec[k], seen)
    q_ra = q_ra + rng.normal(0, 1.5, m) / 3600 / np.cos(np.radians(q_dec))
    q_dec = q_dec + rng.normal(0, 1.5, m) / 3600
    q_ra, q_dec = np.concatenate([q_ra, o_ra[cross]]), np.concatenate([q_dec, o_dec[cross]])
    t0, t1 = np.concatenate([t0, np.full(10, 1990.0)]), np.concatenate([t1, np.full(10, 1990.0)])
    meas = pl.DataFrame(
        {
            "ra": q_ra,
            "dec": q_dec,
            "t0": t0,
            "t1": t1,
            "r": np.concatenate([rng.uniform(0.5, 6.0, m), np.ones(10)]),
        }
    ).with_columns(
        pl.when(pl.int_range(pl.len()) == 7).then(None).otherwise(pl.col("ra")).alias("ra")
    )
    return ref, root, meas


def _brute(ref: pl.DataFrame, meas: pl.DataFrame) -> pl.DataFrame:
    n, m = ref.height, meas.height
    i = np.repeat(np.arange(m), n)
    j = np.tile(np.arange(n), m)
    q_ra, q_dec, t0, t1, r = (
        meas[c].to_numpy().astype(float) for c in ("ra", "dec", "t0", "t1", "r")
    )
    s_min, s_max, t_min = _closest(
        q_ra[i], q_dec[i], ref["ra"].to_numpy()[j], ref["dec"].to_numpy()[j], ref["pmra"].to_numpy()[j],
        ref["pmdec"].to_numpy()[j], t0[i] - T, t1[i] - T,
    )  # fmt: skip
    keep = s_min <= r[i]
    return pl.DataFrame(
        {
            "row": i[keep],
            "source_id": ref["source_id"].to_numpy()[j[keep]],
            "brute": s_min[keep],
            "brute_max": s_max[keep],
            "brute_epoch": T + t_min[keep],
        }
    )


def test_partitioned_search_finds_exactly_the_brute_force_pairs(sky):
    ref, root, meas = sky
    got = epoch_candidates(
        meas, root, radius="r", epoch=("t0", "t1"), max_pm_mas_yr=20000, columns=["source_id", "g"]
    )
    want = _brute(ref, meas)
    assert got.columns == [
        "row",
        "sep_arcsec",
        "sep_max_arcsec",
        "epoch_closest",
        "rank",
        "source_id",
        "g",
    ]
    assert want.height > 300 and 7 not in got["row"].to_list()  # a row without a position has none
    both = got.join(want, on=["row", "source_id"], how="full", coalesce=True)
    assert both.height == got.height == want.height
    assert np.allclose(both["sep_arcsec"].to_numpy(), both["brute"].to_numpy(), atol=1e-9)
    assert np.allclose(both["sep_max_arcsec"].to_numpy(), both["brute_max"].to_numpy(), atol=1e-9)
    moving = both.join(ref, on="source_id", how="left").filter(
        pl.sum_horizontal(pl.col("pmra", "pmdec").fill_nan(None).abs()) > 100.0
    )
    assert moving.height > 50
    assert np.allclose(
        moving["epoch_closest"].to_numpy(), moving["brute_epoch"].to_numpy(), atol=1e-4
    )
    # pairs across partitions: the measurement's cell is not the source's
    plan = torchsky_catalogs.PartitionPlan.from_pixels(*zip(*_cells(root), strict=True))
    q = meas[got["row"].to_numpy()]
    s = got.select("source_id").join(ref, on="source_id", how="left", maintain_order="left")
    owner_q = plan.owner(torch.tensor(q["ra"].to_numpy()), torch.tensor(q["dec"].to_numpy()))
    owner_s = plan.owner(torch.tensor(s["ra"].to_numpy()), torch.tensor(s["dec"].to_numpy()))
    assert int((owner_q != owner_s).sum()) >= 10 and len(_cells(root)) > 20
    # rank 1 is the nearest; sep_max >= sep; a known epoch has one separation
    first = got.filter(pl.col("rank") == 1)
    assert first.height == got["row"].n_unique()
    assert (
        first["sep_arcsec"].to_list()
        == got.group_by("row").agg(pl.col("sep_arcsec").min()).sort("row")["sep_arcsec"].to_list()
    )
    assert (got["sep_max_arcsec"] >= got["sep_arcsec"] - 1e-12).all()
    known = got.join(
        meas.with_row_index("row").with_columns(pl.col("row").cast(pl.Int64)), on="row"
    )
    known = known.filter(pl.col("t0") == pl.col("t1"))
    assert (
        np.allclose(known["sep_arcsec"], known["sep_max_arcsec"])
        and (known["epoch_closest"] == known["t0"]).all()
    )


def _cells(root):
    return sorted(
        (int(f.parent.parent.name.split("=")[1]), int(f.stem.split("=")[1]))
        for f in root.glob("dataset/*/*/Npix=*.parquet")
    )


def test_workers_give_the_same_candidates(sky):
    _, root, meas = sky
    kw = dict(radius="r", epoch=("t0", "t1"), max_pm_mas_yr=20000)
    one = epoch_candidates(meas, root, **kw)
    two = epoch_candidates(meas, root, workers=2, **kw)
    assert one.equals(two) and one.columns[-1] == "source_id"


def test_a_known_epoch_column_and_a_scalar_radius(sky):
    ref, root, meas = sky
    meas = meas.with_columns(pl.col("t0").alias("epoch"))
    got = epoch_candidates(meas, root, radius=2.0, epoch="epoch", max_pm_mas_yr=20000)
    want = _brute(ref, meas.with_columns(pl.col("epoch").alias("t1"), pl.lit(2.0).alias("r")))
    assert sorted(zip(got["row"], got["source_id"], strict=True)) == sorted(
        zip(want["row"], want["source_id"], strict=True)
    )


def test_errors_are_explicit(sky, tmp_path):
    ref, root, meas = sky
    kw = dict(radius="r", epoch=("t0", "t1"))
    with pytest.raises(InputError, match="max_pm_mas_yr is required"):
        epoch_candidates(meas, root, **kw)
    with pytest.raises(InputError, match="exceeds max_pm_mas_yr=1000"):
        epoch_candidates(meas, root, max_pm_mas_yr=1000, **kw)
    with pytest.raises(InputError, match="window"):
        epoch_candidates(
            meas.with_columns(pl.lit(None, pl.Float64).alias("t1")), root, max_pm_mas_yr=20000, **kw
        )
    with pytest.raises(InputError, match="shadow"):
        epoch_candidates(meas, root, max_pm_mas_yr=20000, columns=["rank"], **kw)
    with pytest.raises(InputError, match="no columns"):
        epoch_candidates(meas, root, max_pm_mas_yr=20000, columns=["nope"], **kw)
    bare = _write_tree(tmp_path / "bare", ref.head(50), split=-1, epoch=None)
    with pytest.raises(InputError, match="hats_coordinate_epoch"):
        epoch_candidates(meas, bare, max_pm_mas_yr=20000, **kw)
    # a static reference needs no motion bound; an explicit epoch replaces the property
    static = epoch_candidates(meas, bare, pm=None, reference_epoch=2016.0, **kw)
    assert static.is_empty() or static["epoch_closest"].is_between(1990, 2025).all()


def test_the_package_name_is_the_function_whatever_is_imported_first():
    code = (
        "import xmatcher.epoch_window\n"
        "from xmatcher import epoch_candidates\n"
        "assert callable(epoch_candidates), epoch_candidates\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_no_positioned_rows_and_no_candidates(sky):
    _, root, meas = sky
    none = epoch_candidates(meas.with_columns(pl.lit(None, pl.Float64).alias("ra")), root, radius="r",
                            epoch=("t0", "t1"), max_pm_mas_yr=20000)  # fmt: skip
    assert (
        none.is_empty()
        and none.schema["source_id"] == pl.Int64
        and none.schema["rank"] == pl.UInt32
    )
    far = epoch_candidates(meas.with_columns(pl.lit(-60.0).alias("dec")), root, radius="r", epoch=("t0", "t1"),
                           max_pm_mas_yr=20000)  # fmt: skip
    assert far.is_empty() and far.columns == none.columns


def test_epoch_units_and_both_epoch_keys(sky, tmp_path):
    ref, root, meas = sky
    kw = dict(radius="r", max_pm_mas_yr=20000)
    jyear = epoch_candidates(meas, root, epoch=("t0", "t1"), **kw)
    jd = meas.with_columns(
        (2451545.0 + (pl.col(c) - 2000.0) * 365.25).alias(c) for c in ("t0", "t1")
    )
    as_jd = epoch_candidates(jd, root, epoch=("t0", "t1"), epoch_unit="jd", **kw)
    assert sorted(zip(as_jd["row"], as_jd["source_id"], strict=True)) == sorted(
        zip(jyear["row"], jyear["source_id"], strict=True)
    )
    # a JD column read as Julian years is an error, not an empty result
    with pytest.raises(CrossMatchError, match="epoch_unit"):
        epoch_candidates(jd, root, epoch=("t0", "t1"), **kw)
    # Ray writers record the epoch as hats_epoch
    tree = _write_tree(tmp_path / "hats_epoch", ref.head(200), split=-1, epoch=None)
    props = tree / "hats.properties"
    props.write_text(props.read_text() + "hats_epoch=J2017.5\n")
    epoch_candidates(meas, tree, epoch=("t0", "t1"), **kw)


def test_invalid_positions_are_errors(sky):
    _, root, meas = sky
    kw = dict(radius="r", epoch=("t0", "t1"), max_pm_mas_yr=20000)
    with pytest.raises(InputError, match="dec"):
        epoch_candidates(meas.with_columns(pl.lit(95.0).alias("dec")), root, **kw)


def test_rows_without_motion_are_counted_and_reported_once(tmp_path, caplog):
    """Reference rows without proper motion stay static and are reported once, as a warning.

    A real zero motion is not counted; a null, a NaN or one missing component is.
    """
    n = 40
    ref = pl.DataFrame(
        {
            "source_id": np.arange(n, dtype=np.int64),
            "ra": np.linspace(0.5, 1.5, n),
            "dec": np.linspace(29.5, 30.5, n),
            "pmra": [0.0] * 10 + [None] * 3 + [float("nan")] * 2 + [5.0] * 25,
            "pmdec": [0.0] * 10 + [1.0] * 3 + [1.0] * 2 + [None] + [5.0] * 24,
        }
    )
    root = _write_tree(tmp_path / "ref", ref, split=-1)
    meas = pl.DataFrame({"ra": [1.0], "dec": [30.0], "t": [2020.0]})
    with caplog.at_level(logging.WARNING, logger="xmatcher.epoch_window"):
        epoch_candidates(meas, root, radius=7200.0, epoch="t", max_pm_mas_yr=100)
    reports = [r.getMessage() for r in caplog.records if "no proper motion" in r.getMessage()]
    assert len(reports) == 1 and "6 of 40 reference rows" in reports[0]
    caplog.clear()
    moving = ref.with_columns(pl.lit(1.0).alias("pmra"), pl.lit(1.0).alias("pmdec"))
    root = _write_tree(tmp_path / "moving", moving, split=-1)
    with caplog.at_level(logging.WARNING, logger="xmatcher.epoch_window"):
        epoch_candidates(meas, root, radius=7200.0, epoch="t", max_pm_mas_yr=100)
    assert not [r for r in caplog.records if "no proper motion" in r.getMessage()]
