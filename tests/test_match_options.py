"""Match options that are misplaced, and catalogue values that are missing or coded."""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.exceptions import InputError, OptionError
from xmatcher.scoring import _FEW_SOURCES, _true_fraction

ARCSEC = 1.0 / 3600.0
ERRORS = {"default_pos_error_arcsec_1": 0.3, "default_pos_error_arcsec_2": 0.3}


@pytest.fixture(scope="module")
def field():
    """1000 sources with a bright counterpart for 70% of them, over faint unrelated sources."""
    rng = np.random.default_rng(4)
    n = 1000
    ra, dec = 150.0 + rng.uniform(0, 0.4, n), rng.uniform(0, 0.4, n)
    has = rng.random(n) < 0.7
    m, extra = int(has.sum()), 4000
    left = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "mag": rng.normal(17, 0.7, n)})
    right = pl.DataFrame(
        {
            "true": np.r_[np.flatnonzero(has), np.full(extra, -1)],
            "ra": np.r_[ra[has] + rng.normal(0, 0.3, m) * ARCSEC, 150 + rng.uniform(0, 0.4, extra)],
            "dec": np.r_[dec[has] + rng.normal(0, 0.3, m) * ARCSEC, rng.uniform(0, 0.4, extra)],
            "mag": np.r_[
                left["mag"].to_numpy()[has] + rng.normal(0, 0.05, m), rng.normal(21.5, 0.8, extra)
            ],
        }
    )
    return left, right


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"max_normalized_offset": 5.0},
            "max_normalized_offset has no effect with match_method='angular-separation'",
        ),
        (
            {"lr_magnitude_column": "mag"},
            "lr_magnitude_column has no effect.*match_method='likelihood-ratio'",
        ),
        ({"lr_counterpart_fraction": 0.5}, "lr_counterpart_fraction has no effect"),
        (
            {"ml_color_columns": ["mag"]},
            "ml_color_columns.*match_method='ml' and match_method='xgb'",
        ),
        (
            {"macauff_magnitude_columns": ["mag"], "match_method": "auf"},
            "macauff_magnitude_columns",
        ),
        ({"extra_distance_columns": {"mag": 1.0}, "matches": "all"}, "ranks the candidates"),
        ({"pm_prior": True, "target_epoch": 2020.0}, "pm_prior widens positional errors"),
        ({"id_join": True, "radius_arcsec": 2.0}, "id_join.*does not use radius_arcsec"),
        ({"id_join": True, "matches": "all", "target_epoch": 2016.0}, "matches, target_epoch"),
    ],
)
def test_an_option_the_match_would_ignore_is_an_error(field, options, message):
    with pytest.raises(OptionError, match=message):
        CrossMatch().crossmatch(*field, **options)


def test_a_misspelt_column_is_named_with_its_likely_spelling(field):
    left, right = field
    with pytest.raises(InputError, match=r"'catalogue \d' has no column 'MAG'.*did you mean mag\?"):
        CrossMatch().crossmatch(
            left, right, match_method="likelihood-ratio", lr_magnitude_column="MAG", **ERRORS
        )


@pytest.mark.parametrize("given", ["ra_err_column_1", "dec_err_column_1"])
def test_one_error_column_is_not_enough(field, given):
    left, right = field
    left = left.with_columns(e=pl.lit(0.2))
    with pytest.raises(OptionError, match=f"has {given[:-2]}='e' but no .*name it for both"):
        CrossMatch().crossmatch(
            left,
            right,
            match_method="scaled-positional-errors",
            default_pos_error_arcsec_2=0.2,
            **{given: "e"},
        )


@pytest.mark.parametrize("match_method", ["scaled-positional-errors", "error-ellipse"])
@pytest.mark.parametrize("missing", [None, float("nan"), -1.0])
def test_a_missing_error_is_the_default_error(field, match_method, missing):
    left, right = field
    known = left.with_columns(e=pl.lit(0.2))
    holes = left.with_columns(e=pl.when(pl.col("id") % 5 == 0).then(missing).otherwise(0.2))
    options = {
        "match_method": match_method,
        "ra_err_column_1": "e",
        "dec_err_column_1": "e",
        "default_pos_error_arcsec_2": 0.3,
    }
    cm = CrossMatch()
    filled = cm.crossmatch(holes, right, **options, default_pos_error_arcsec_1=0.2)
    assert filled["id", "true"].equals(cm.crossmatch(known, right, **options)["id", "true"])
    with pytest.raises(InputError, match="200 of 1000 rows have no usable positional error"):
        cm.crossmatch(holes, right, **options)


@pytest.mark.parametrize("code", [99.0, -999.0, -999999500.0])
@pytest.mark.parametrize("match_method", ["likelihood-ratio", "macauff"])
def test_a_missing_magnitude_code_does_not_spoil_the_scores(field, match_method, code, caplog):
    left, right = field
    option = (
        {"lr_magnitude_column": "mag", **ERRORS}
        if match_method == "likelihood-ratio"
        else {"macauff_magnitude_columns": ["mag"]}
    )
    coded = right.with_columns(
        mag=pl.when(pl.int_range(pl.len()) == 5).then(code).otherwise(pl.col("mag"))
    )
    blank = right.with_columns(
        mag=pl.when(pl.int_range(pl.len()) == 5).then(None).otherwise(pl.col("mag"))
    )
    match = {"radius_arcsec": 2.0, "match_method": match_method, **option}
    cm = CrossMatch()
    with caplog.at_level(logging.WARNING, logger="xmatcher"):
        got = cm.crossmatch(left, coded, **match)
    assert "1 of" in caplog.text and "count as missing" in caplog.text
    score = "reliability" if match_method == "likelihood-ratio" else "macauff_prob"
    assert got[score].to_list() == cm.crossmatch(left, blank, **match)[score].to_list()
    assert (got["id"] == got["true"]).mean() > (0.97 if match_method == "likelihood-ratio" else 0.8)


def test_fluxes_are_not_magnitudes(field):
    left, right = field
    flux = 10 ** (-0.4 * (pl.col("mag") - 25))
    with pytest.raises(InputError, match="'mag' of 'catalogue 1' does not hold magnitudes"):
        CrossMatch().crossmatch(
            left.with_columns(mag=flux),
            right.with_columns(mag=flux),
            radius_arcsec=2.0,
            match_method="macauff",
            macauff_magnitude_columns=["mag"],
        )


def test_the_counterpart_fraction_is_fitted(field, caplog):
    left, right = field
    match = {
        "radius_arcsec": 2.0,
        "match_method": "likelihood-ratio",
        "lr_magnitude_column": "mag",
        **ERRORS,
    }
    cm = CrossMatch()
    with caplog.at_level(logging.INFO, logger="xmatcher.scoring"):
        fitted = cm.crossmatch(left, right, **match)
        cm.crossmatch(left.head(_FEW_SOURCES - 1), right, **match)
    assert "counterpart fraction 0.7" in caplog.text
    assert "set lr_counterpart_fraction when it is known" in caplog.text
    given = cm.crossmatch(left, right, **match, lr_counterpart_fraction=0.7)
    np.testing.assert_allclose(fitted["reliability"], given["reliability"], atol=0.02)


def test_true_fraction_balances_neighbouring_bins():
    # Pure background, counts scattering about 10 per bin: no true pairs.
    observed = np.array([13.0, 7.0, 0.0, 14.0, 6.0, 20.0])
    background = np.full(6, 10.0)
    np.testing.assert_allclose(_true_fraction(observed, background)[1:], 0.0)
    # A core of counterparts is kept, with the tail pooled to none.
    fitted = _true_fraction(np.array([100.0, 50.0, 9.0, 12.0]), background[:4])
    np.testing.assert_allclose(fitted, [0.9, 0.8, 1 - 20 / 21, 1 - 20 / 21])


@pytest.mark.parametrize("match_method", ["auf", "macauff"])
def test_unrelated_catalogues_have_no_counterparts(match_method):
    rng = np.random.default_rng(8)
    left, right = (
        pl.DataFrame({"ra": 10 + rng.uniform(0, 0.5, n), "dec": rng.uniform(0, 0.5, n)})
        for n in (2000, 8000)
    )
    out = CrossMatch().crossmatch(
        left, right, radius_arcsec=3.0, match_method=match_method, matches="all"
    )
    assert out[f"{match_method}_prob"].mean() < 0.05


def test_float32_coordinates_agree_between_engines(field):
    left, right = (frame.with_columns(pl.col("ra", "dec").cast(pl.Float32)) for frame in field)
    cm = CrossMatch()
    results = [
        cm.crossmatch(left, right, radius_arcsec=2.0, engine=engine, matches="all").sort(
            "id", "true"
        )
        for engine in ("fast", "astropy", "torchsky")
    ]
    for other in results[1:]:
        assert other["id", "true"].equals(results[0]["id", "true"])
        np.testing.assert_allclose(other["sep_arcsec"], results[0]["sep_arcsec"], atol=1e-6)


def test_a_target_epoch_without_epochs_is_reported(field, caplog):
    CrossMatch().crossmatch(*field, target_epoch=2000.0)
    assert caplog.text.count("declares no epoch and no proper motions") == 2


def test_a_half_measured_proper_motion_does_not_move_a_pairwise_epoch_match():
    star = {"ra": [10.0], "dec": [0.0], "pmra": [5000.0], "pmdec": [None]}
    left = pl.DataFrame(star, schema_overrides={"pmdec": pl.Float64})
    right = pl.DataFrame({"ra": [10.0], "dec": [0.0], "t": [2000.0]})
    out = CrossMatch().crossmatch(
        left,
        right,
        pairwise_epochs=True,
        epoch_1=2016.0,
        pm_ra_column_1="pmra",
        pm_dec_column_1="pmdec",
        epoch_column_2="t",
    )
    assert out["sep_arcsec"].to_list() == pytest.approx([0.0], abs=1e-6)


# ------------------------------------------------------------ many catalogues
def test_nway_leaves_a_source_without_a_position_unmatched(field):
    left, right = field
    left = left.head(200)
    holes = left.with_columns(ra=pl.when(pl.col("id") == 3).then(None).otherwise(pl.col("ra")))
    match = {
        "radius_arcsec": 2.0,
        "matches": "best",
        "match_method": "likelihood-ratio",
        "keep_rows": "all-from-1",
    }
    match |= {"lr_magnitude_column": "mag", "default_pos_error_arcsec_3": 0.3, **ERRORS}
    out = CrossMatch().crossmatch_multi([holes, right, right], **match)
    assert out["id"].to_list() == left["id"].to_list()
    row = out.row(3, named=True)
    assert row["ra"] is None and row["true"] is None and row["reliability"] is None
    complete = CrossMatch().crossmatch_multi([left, right, right], **match)
    others = pl.col("id") != 3
    assert out.filter(others)["true"].to_list() == complete.filter(others)["true"].to_list()


def test_nway_names_a_missing_error_column(field):
    left, right = field
    with pytest.raises(InputError, match=r"'catalogue \d' has no column 'nope' .positional error"):
        CrossMatch().nway_match(
            [left, right],
            ra_err_column_1="nope",
            dec_err_column_1="nope",
            default_pos_error_arcsec_2=0.3,
        )


def test_fof_keeps_a_source_without_a_position_and_the_input_columns():
    left = pl.DataFrame(
        {"id": [1, 2], "ra": [10.0, None], "dec": [0.0, 0.0], "bundle_id": [70, 71]}
    )
    right = pl.DataFrame({"id": [5, 6], "ra": [10.0, None], "dec": [0.0, 0.0], "n_cats": [9, 9]})
    out = CrossMatch().fof_match([left, right], radius_arcsec=1.0)
    assert out["bundle_id"].to_list() == [0, 1]
    assert out["bundle_id_1"].to_list() == [70, 71]
    assert out["n_cats"].to_list() == [2, 1]
    assert out["n_cats_2"].to_list() == [9, None]
    assert out["id_2"].to_list() == [5, None]


@pytest.mark.parametrize(
    ("method", "options", "message"),
    [
        ("fof_match", {"keep_rows": "all-from-1"}, "fof_match does not use keep_rows"),
        (
            "fof_match",
            {"post_match_filter": "mag < 20"},
            "fof_match does not use post_match_filter",
        ),
        ("fof_match", {"columns_1": ["id"]}, "fof_match does not use columns_1"),
        ("fof_match", {"match_method": "auf"}, "whatever its score"),
        ("fof_match", {"engine": "stilts"}, "does not use engine='stilts'"),
        ("nway_match", {"engine": "astropy"}, "cannot run an N-way association"),
        ("crossmatch_multi", {"sync_workers": 4}, "sync_workers has no effect here.*'ray-union'"),
        ("union_match", {"anchor_partitions": 3}, "an option of engine='ray-anchor'"),
    ],
)
def test_a_multi_catalogue_method_refuses_what_it_does_not_read(field, method, options, message):
    left, right = field
    with pytest.raises(OptionError, match=message):
        getattr(CrossMatch(), method)([left, right, right], **options)
