"""Scoring matchers: AUF, macauff, prior_columns (p_match), ml and xgb.

Regression tests for the 2026-12-21 audit findings S1, S2, S6, S7 and S11.
"""

import itertools
import math
import pickle

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch, bayes
from xmatcher.exceptions import CrossMatchError
from xmatcher.matchers import MatchSpec, sky_match
from xmatcher.scoring import _ml_feature_names, _ml_features, _phot_log_ratio
from xmatcher.sources import CatalogueSource


def _src(name, **kw):
    return CatalogueSource(name=name, is_local=True, ra_column="ra", dec_column="dec", **kw)


def _field(n, box_deg, offset_arcsec, seed=0):
    """``n`` primaries in a ``box_deg`` box; each has a counterpart ``offset_arcsec`` away."""
    rng = np.random.default_rng(seed)
    ra = 10.0 + rng.uniform(0.0, box_deg, n)
    dec = 5.0 + rng.uniform(0.0, box_deg, n)
    mag = rng.uniform(14.0, 20.0, n)
    angle = rng.uniform(0.0, 2.0 * math.pi, n)
    left = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "mag": mag})
    right = pl.DataFrame(
        {
            "rid": np.arange(n),
            "ra": ra + offset_arcsec / 3600.0 * np.cos(angle) / np.cos(np.radians(dec)),
            "dec": dec + offset_arcsec / 3600.0 * np.sin(angle),
            "mag": mag + rng.normal(0.0, 0.05, n),
        }
    )
    return left, right


def _match(left, right, **spec):
    return sky_match(
        _src("left"), _src("right"), left.lazy(), right.lazy(), MatchSpec(**spec), engine="fast"
    ).collect()


# --------------------------------------------------------------------- AUF (S6)
def test_auf_dense_field_scores_true_pairs_high():
    # 400 sources in a 0.02 deg box: the old planar-cone background and
    # log-binned histogram gave the 0.2" true pairs auf_prob ~ 1e-5.
    left, right = _field(400, 0.02, 0.2)
    out = _match(left, right, radius_arcsec=2.0, match_method="auf", matches="all")
    true = out.filter(pl.col("id") == pl.col("rid"))["auf_prob"]
    false = out.filter(pl.col("id") != pl.col("rid"))["auf_prob"]
    assert true.len() == 400
    assert true.min() > 0.9
    assert false.median() < 0.5


def test_auf_without_counterparts_is_low_not_a_separation_heuristic():
    # Unrelated catalogues: no excess of close pairs over the background, so
    # the probability is low; it used to be replaced by 1 / (1 + sep).
    rng = np.random.default_rng(3)
    left = pl.DataFrame({"ra": 10 + rng.uniform(0, 0.05, 500), "dec": rng.uniform(0, 0.05, 500)})
    right = pl.DataFrame({"ra": 10 + rng.uniform(0, 0.05, 500), "dec": rng.uniform(0, 0.05, 500)})
    out = _match(left, right, radius_arcsec=5.0, match_method="auf", matches="all")
    assert out.height > 50
    assert out["auf_prob"].median() < 0.2
    assert not np.allclose(out["auf_prob"].to_numpy(), 1.0 / (1.0 + out["sep_arcsec"].to_numpy()))


def test_auf_probabilities_are_bounded_and_non_increasing_with_separation():
    left, right = _field(300, 0.03, 0.3, seed=5)
    out = _match(left, right, radius_arcsec=3.0, match_method="auf", matches="all").sort(
        "sep_arcsec"
    )
    prob = out["auf_prob"].to_numpy()
    assert ((prob >= 0.0) & (prob <= 1.0)).all()
    assert (np.diff(prob) <= 1e-12).all()


# ----------------------------------------------------------------- macauff (S1)
def test_macauff_extreme_magnitude_mismatch_is_penalised():
    # A counterpart 15 mag off used to keep macauff_prob ~ 1: the Gaussian
    # underflowed and both likelihoods were floored to the same 1e-300.
    target_l = pl.DataFrame({"id": [-1], "ra": [10.0], "dec": [5.0], "mag": [15.0]})
    target_r = pl.DataFrame(
        {
            "rid": [-1, -2],
            "ra": [10.0, 10.0],
            "dec": [5.0 + 0.2 / 3600.0, 5.0 - 0.25 / 3600.0],
            "mag": [15.02, 30.0],
        }
    )
    left, right = _field(300, 0.05, 0.2, seed=1)
    left = pl.concat([target_l, left.with_columns(pl.col("ra") + 1.0)])
    right = pl.concat([target_r, right.with_columns(pl.col("ra") + 1.0)])
    out = _match(
        left,
        right,
        radius_arcsec=2.0,
        match_method="macauff",
        matches="all",
        macauff_magnitude_columns=["mag"],
    ).filter(pl.col("id") == -1)
    prob = dict(out.select("rid", "macauff_prob").rows())
    assert prob[-1] > 0.99
    assert prob[-2] < 1e-6


def test_macauff_reads_magnitudes_in_a_field_without_background_sources():
    # No unrelated source near any primary: auf_prob was exactly 1, whose
    # infinite log odds no magnitude difference could lower.
    left, right = _field(200, 2.0, 0.2, seed=4)
    right = right.with_columns(
        pl.when(pl.col("rid") < 5).then(pl.col("mag") + 6.0).otherwise(pl.col("mag"))
    )
    out = _match(
        left,
        right,
        radius_arcsec=2.0,
        match_method="macauff",
        matches="all",
        macauff_magnitude_columns=["mag"],
    ).filter(pl.col("id") == pl.col("rid"))
    assert out.height == 200
    assert out.filter(pl.col("rid") < 5)["macauff_prob"].max() < 1e-6
    assert out.filter(pl.col("rid") >= 5)["macauff_prob"].min() > 0.99


def test_phot_log_ratio_is_finite_for_extreme_differences_and_zero_when_missing():
    population = np.random.default_rng(0).uniform(14.0, 22.0, 500)
    left = pl.DataFrame({"mag": np.r_[[15.0, 15.0, np.nan, 15.0], population]})
    right = pl.DataFrame({"mag": np.r_[[15.0, 30.0, 15.0, np.nan], population]})
    idx = np.arange(4)
    log_lr, missing = _phot_log_ratio(left, right, "mag", idx, idx, ("a", "b"))
    assert missing == 2
    assert log_lr[0] > 0.0
    assert np.isfinite(log_lr[1]) and log_lr[1] < -1000.0
    assert log_lr[2] == 0.0 and log_lr[3] == 0.0


def test_macauff_missing_magnitude_carries_no_evidence():
    left, right = _field(200, 0.05, 0.2, seed=2)
    left = left.with_columns(
        pl.when(pl.col("id") == 0).then(None).otherwise(pl.col("mag")).alias("mag")
    )
    kwargs = dict(radius_arcsec=2.0, matches="all")
    auf = _match(left, right, match_method="auf", **kwargs)
    mac = _match(left, right, match_method="macauff", macauff_magnitude_columns=["mag"], **kwargs)
    pair = (pl.col("id") == 0) & (pl.col("rid") == 0)
    assert mac.filter(pair)["macauff_prob"][0] == pytest.approx(auf.filter(pair)["auf_prob"][0])


# ------------------------------------------------------------ prior_columns (S7)
def test_prior_columns_null_magnitude_does_not_crash_and_mismatch_lowers_p_match():
    # Three targets at 0.3": equal magnitudes, a 4-mag disagreement and a
    # missing magnitude, among 300 unrelated sources spread over 8 mag.
    rng = np.random.default_rng(0)
    n = 300
    fill_mag = rng.uniform(14.0, 22.0, n)
    fill_ra = 20.0 + rng.uniform(0.0, 1.0, n)
    fill_dec = rng.uniform(0.0, 1.0, n)
    left = pl.DataFrame(
        {
            "id": np.r_[[0, 1, 2], np.arange(3, 3 + n)],
            "ra": np.r_[[10.0, 11.0, 12.0], fill_ra],
            "dec": np.r_[[0.0, 0.0, 0.0], fill_dec],
            "mag": np.r_[[15.0, 15.0, np.nan], fill_mag],
        }
    ).with_columns(pl.col("mag").fill_nan(None), pl.lit(0.1).alias("err"))
    right = pl.DataFrame(
        {
            "ra": np.r_[[10.0, 11.0, 12.0], fill_ra + 0.5 / 3600.0],
            "dec": np.r_[[0.3 / 3600.0] * 3, fill_dec],
            "mag": np.r_[[15.0, 19.0, 15.0], fill_mag + 3.0],
        }
    ).with_columns(pl.lit(0.1).alias("err"))
    errors = {"ra_err_column": "err", "dec_err_column": "err", "pos_err_units": "arcsec"}
    out = sky_match(
        _src("left", **errors),
        _src("right", **errors),
        left.lazy(),
        right.lazy(),
        MatchSpec(radius_arcsec=2.0, prior_columns=["mag"]),
        engine="fast",
    ).collect()
    p = out.filter(pl.col("id") < 3).sort("id")["p_match"].to_numpy()
    assert np.isfinite(p).all()
    # Same separation: agreeing magnitudes raise p_match, a 4-mag
    # disagreement lowers it, a missing magnitude leaves it positional.
    sigma = np.array([0.1 * math.sqrt(2.0) / math.sqrt(2.0)])
    positional = bayes.compute_p_match(np.array([0.3]), sigma, sigma, 2.0)[0]
    assert p[0] > positional > p[1]
    assert p[2] == pytest.approx(positional)


def test_compute_p_match_does_not_overflow():
    sep = np.array([0.0, 1.9])
    sig = np.array([1e-6, 1e-6])
    p = bayes.compute_p_match(sep, sig, sig, 2.0, np.array([800.0, -800.0]))
    assert p[0] == 1.0 and p[1] == 0.0


# ------------------------------------------------------------------ ml/xgb (S2)
def test_ml_features_keep_missing_photometry_missing():
    left = pl.DataFrame(
        {"ra": [10.0, 10.0], "dec": [0.0, 0.0], "g": [None, 15.0], "r": [14.0, 14.0]}
    )
    right = pl.DataFrame(
        {"ra": [10.0, 10.0], "dec": [0.0, 0.0], "g": [15.0, 16.0], "r": [14.0, 14.0]}
    )
    spec = MatchSpec(match_method="ml", ml_color_columns=["g", "r"])
    idx = np.arange(2)
    X = _ml_features(left, right, _src("l"), _src("r"), idx, idx, np.zeros(2), spec, np.zeros(2))
    names = _ml_feature_names(["g", "r"])
    g, g_missing = names.index("abs_diff:g"), names.index("missing:g")
    # A missing g is not a perfect (0 mag) colour match.
    assert np.isnan(X[0, g]) and X[0, g_missing] == 1.0
    assert X[1, g] == 1.0 and X[1, g_missing] == 0.0


@pytest.mark.parametrize("match_method", ["ml", "xgb"])
def test_ml_requires_colour_columns(match_method):
    left, right = _field(20, 0.05, 0.2)
    with pytest.raises(CrossMatchError, match="ml_color_columns"):
        _match(left, right, match_method=match_method)


@pytest.mark.parametrize("match_method", ["ml", "xgb"])
def test_ml_too_few_primaries_is_an_error(match_method):
    left, right = _field(3, 0.05, 0.2)
    with pytest.raises(CrossMatchError, match="cannot train"):
        _match(left, right, radius_arcsec=2.0, match_method=match_method, ml_color_columns=["mag"])


@pytest.mark.parametrize("match_method", ["ml", "xgb"])
def test_ml_with_all_its_negatives_in_one_fold_is_an_error(match_method):
    # A compact group has no random pair 10 radii apart, and one primary has a second
    # candidate: the fold holding it left one class to train on, an IndexError.
    step = np.arange(12)
    left = pl.DataFrame({"ra": 10.0 + step % 4 * 3 / 3600, "dec": step // 4 * 3 / 3600})
    left = left.with_columns(mag=pl.Series(15.0 + step / 4))
    second = left.head(1).with_columns(pl.col("dec") + 0.5 / 3600)
    right = pl.concat([left.with_columns(pl.col("ra") + 0.1 / 3600), second])
    with pytest.raises(CrossMatchError, match="cannot train: 12 primaries .* and 1 negatives"):
        _match(left, right, radius_arcsec=2.0, match_method=match_method, ml_color_columns=["mag"])


@pytest.mark.parametrize("match_method", ["ml", "xgb"])
def test_ml_beats_nearest_neighbour_with_colours(match_method):
    # Dense field: the nearest candidate is wrong for some primaries; the
    # magnitude difference tells them apart.
    left, right = _field(400, 0.02, 0.3, seed=1)
    best = _match(
        left, right, radius_arcsec=2.0, match_method=match_method, ml_color_columns=["mag"]
    )
    nearest = _match(left, right, radius_arcsec=2.0)
    accuracy = (best["id"] == best["rid"]).mean()
    assert accuracy > (nearest["id"] == nearest["rid"]).mean()
    assert accuracy >= 0.97


@pytest.mark.parametrize("match_method", ["ml", "xgb"])
def test_ml_model_is_saved_atomically_with_its_schema_and_checked_on_load(tmp_path, match_method):
    left, right = _field(60, 0.05, 0.2, seed=4)
    path = tmp_path / "model.joblib"
    field = "ml_model_path" if match_method == "ml" else "xgb_model_path"
    kwargs = dict(radius_arcsec=2.0, match_method=match_method, matches="all", **{field: str(path)})
    trained = _match(left, right, ml_color_columns=["mag"], **kwargs)
    assert path.is_file()
    assert [p.name for p in tmp_path.iterdir()] == ["model.joblib"]
    import joblib

    artifact = joblib.load(path)
    assert artifact["format"] == "xmatcher-classifier-1"
    assert artifact["match_method"] == match_method
    assert artifact["features"] == _ml_feature_names(["mag"])
    loaded = _match(left, right, ml_color_columns=["mag"], **kwargs)
    assert loaded.height == trained.height
    assert loaded[f"{match_method}_score"].is_not_null().all()

    left2 = left.with_columns(pl.col("mag").alias("g"))
    right2 = right.with_columns(pl.col("mag").alias("g"))
    with pytest.raises(CrossMatchError, match="trained for"):
        _match(left2, right2, ml_color_columns=["mag", "g"], **kwargs)


def test_ml_foreign_pickle_is_rejected(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(pickle.dumps({"not": "a model"}))
    left, right = _field(20, 0.05, 0.2)
    with pytest.raises(CrossMatchError, match="not an xmatcher model"):
        _match(
            left,
            right,
            radius_arcsec=2.0,
            match_method="ml",
            ml_color_columns=["mag"],
            ml_model_path=str(path),
        )


@pytest.mark.parametrize(
    ("match_method", "column", "extra"),
    [
        ("auf", "auf_prob", {}),
        ("macauff", "macauff_prob", {"macauff_magnitude_columns": ["mag"]}),
        ("ml", "ml_score", {"ml_color_columns": ["mag"]}),
        ("xgb", "xgb_score", {"ml_color_columns": ["mag"]}),
    ],
)
def test_scoring_matcher_without_pairs_keeps_its_score_column(match_method, column, extra):
    # No pair within the radius: the result is empty but keeps the schema a
    # match with pairs has, so a planned schema and a chunked write agree.
    left, right = _field(5, 0.05, 30.0)
    out = _match(left, right, radius_arcsec=1.0, match_method=match_method, **extra)
    assert out.height == 0
    assert out.schema[column] == pl.Float64


@pytest.mark.parametrize("match_method, column", [("auf", "auf_prob"), ("macauff", "macauff_prob")])
def test_each_step_of_a_scored_chain_keeps_its_score(tmp_path, match_method, column):
    left, right = _field(400, 0.2, 0.3, seed=1)
    third = right.with_columns(pl.col("dec") + 0.2 / 3600.0, pl.col("rid") + 1000)
    paths = []
    for name, frame in (("a", left), ("b", right), ("c", third)):
        paths.append(tmp_path / f"{name}.parquet")
        frame.write_parquet(paths[-1])
    extra = {"macauff_magnitude_columns": ["mag"]} if match_method == "macauff" else {}
    out = CrossMatch().crossmatch_multi(
        [str(p) for p in paths],
        radius_arcsec=2.0,
        match_method=match_method,
        matches="best",
        **extra,
    )
    assert out is not None and out.height > 300
    for step in (2, 3):
        assert out[f"{column}_{step}"].is_not_null().all()
    # Catalogue 3 is catalogue 2 moved by 0.2".
    assert out["sep_arcsec_3"].median() > out["sep_arcsec_2"].median() > 0


def test_reliabilities_of_competing_primaries_are_exact():
    """Primaries that share candidates: a sum over every one-to-one assignment."""
    rng = np.random.default_rng(11)
    n_left, n_right = 4, 5
    arcsec = 1.0 / 3600.0
    left = pl.DataFrame(
        {
            "id": np.arange(n_left),
            "ra": 10.0 + rng.normal(0, 0.6, n_left) * arcsec,
            "dec": rng.normal(0, 0.6, n_left) * arcsec,
        }
    )
    # The cluster, and distant sources that set the background density.
    right = pl.DataFrame(
        {
            "id": np.arange(n_right + 40),
            "ra": np.append(
                10.0 + rng.normal(0, 0.6, n_right) * arcsec, rng.uniform(10.01, 10.1, 40)
            ),
            "dec": np.append(rng.normal(0, 0.6, n_right) * arcsec, rng.uniform(0.01, 0.1, 40)),
        }
    )
    # Without magnitudes the likelihood ratio is positional.
    right = right.with_columns(pl.lit(None, pl.Float64).alias("mag"))
    fraction = 0.7
    out = CrossMatch().crossmatch(
        left,
        right,
        match_method="likelihood-ratio",
        lr_magnitude_column="mag",
        radius_arcsec=10.0,
        matches="all",
        lr_counterpart_fraction=fraction,
        default_pos_error_arcsec_1=0.5,
        default_pos_error_arcsec_2=0.5,
    )
    assert out is not None and out.height == n_left * n_right  # everyone competes
    lr = np.full((n_left, n_right), np.nan)
    lr[out["id"].to_numpy(), out["id_2"].to_numpy()] = np.exp(out["log_lr"].to_numpy())
    prior = fraction * (1.0 - 1e-4)
    total, taken = 0.0, np.zeros_like(lr)
    for chosen in itertools.product(range(-1, n_right), repeat=n_left):
        used = [j for j in chosen if j >= 0]
        if len(set(used)) < len(used):
            continue
        weight = math.prod(
            prior * lr[i, j] if j >= 0 else 1.0 - prior for i, j in enumerate(chosen)
        )
        total += weight
        for i, j in enumerate(chosen):
            if j >= 0:
                taken[i, j] += weight
    got = np.zeros_like(lr)
    got[out["id"].to_numpy(), out["id_2"].to_numpy()] = out["reliability"].to_numpy()
    np.testing.assert_allclose(got, taken / total, rtol=1e-9)
