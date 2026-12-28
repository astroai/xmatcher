"""N-way association through torchsky ``associate_many`` (nway_match, match_method='likelihood-ratio')."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.exceptions import CrossMatchError

_ERRORS = {f"{k}_{i}": "err" for i in (1, 2, 3) for k in ("ra_err_column", "dec_err_column")}


def _scene(seed: int = 29, n: int = 600, n_bg: int = 4800, keep=(0.8, 0.6)):
    """Primary plus two secondaries with about one background source per gate.

    Per-axis errors are log-uniform in 0.08-0.5 arcsec. Each secondary holds a fraction
    ``keep`` of the primaries plus uniform background; true counterparts have
    magnitude ``G - 1 +- 0.2`` (G in 14-18), background 18-22: the injected
    scene of torchsky's ``test_nway_photometric_terms_raise_map_accuracy``.
    """
    rng = np.random.default_rng(seed)
    box = 0.1 * math.sqrt(n / 1500)  # torchsky's density on a smaller patch
    ra = 150 + rng.uniform(0, box, n)
    dec = 2 + rng.uniform(0, box, n)
    gmag = 14 + 4 * rng.uniform(size=n)
    frames, truth = [], []
    for c, frac in enumerate((1.0, *keep)):
        src = np.flatnonzero(rng.uniform(size=n) < frac)
        n_bg_c = n_bg if c else 0
        ra0 = np.concatenate([ra[src], 150 + rng.uniform(0, box, n_bg_c)])
        dec0 = np.concatenate([dec[src], 2 + rng.uniform(0, box, n_bg_c)])
        sig = 0.08 * (0.5 / 0.08) ** rng.uniform(size=ra0.size)  # log-uniform, arcsec
        dec_obs = dec0 + rng.normal(size=ra0.size) * sig / 3600
        ra_obs = ra0 + rng.normal(size=ra0.size) * sig / 3600 / np.cos(np.radians(dec0))
        if c == 0:
            mag = gmag.copy()
        else:
            mag = 18 + 4 * rng.uniform(size=ra0.size)
            mag[: src.size] = gmag[src] - 1.0 + 0.2 * rng.normal(size=src.size)
        frames.append(
            pl.DataFrame(
                {"id": np.arange(ra0.size), "ra": ra_obs, "dec": dec_obs, "err": sig, "mag": mag}
            )
        )
        t = np.full(n, -1)
        t[src] = np.arange(src.size)
        truth.append(t)
    return frames, truth


def _map_accuracy(result: pl.DataFrame, truth: list[np.ndarray]) -> float:
    """Fraction of primaries whose MAP members (or absences) are all right."""
    pred = np.full((truth[0].size, 2), -1)
    rows = result["id"].to_numpy()
    pred[rows, 0] = result["id_2"].fill_null(-1).to_numpy()
    pred[rows, 1] = result["id_3"].fill_null(-1).to_numpy()
    return float(((pred[:, 0] == truth[1]) & (pred[:, 1] == truth[2])).mean())


def test_photometric_terms_raise_nway_map_accuracy():
    frames, truth = _scene()
    cm = CrossMatch()
    acc = {}
    for name, extra in (
        ("plain", {}),
        ("mag", {"lr_magnitude_column": "mag"}),
        ("colour", {"lr_magnitude_column": "mag", "lr_primary_magnitude_column": "mag"}),
    ):
        result = cm.nway_match(frames, radius_arcsec=30.0, matches="best", **_ERRORS, **extra)
        assert result is not None
        acc[name] = _map_accuracy(result, truth)
    # Same direction as torchsky's injected scene: photometry fixes MAP triples
    # that position alone gets wrong.
    assert acc["mag"] > acc["plain"] + 0.08, acc
    assert acc["colour"] > acc["plain"] + 0.08, acc
    assert min(acc["mag"], acc["colour"]) > 0.85, acc


def test_lr_with_three_catalogues_is_one_nway_association():
    frames, truth = _scene(seed=3, n=300, n_bg=2400)
    cm = CrossMatch()
    result = cm.crossmatch_multi(
        frames,
        radius_arcsec=30.0,
        match_method="likelihood-ratio",
        lr_magnitude_column="mag",
        lr_counterpart_fraction=0.7,
        engine="fast",
        **_ERRORS,
    )
    assert result is not None
    # matches="best" (the default): one MAP row per primary with a counterpart.
    assert result["id"].is_unique().all()
    assert result["nway_best"].all()
    reliability = result["reliability"].to_numpy()
    assert ((reliability >= 0.0) & (reliability <= 1.0)).all()
    assert (result["p_any"].to_numpy() >= reliability - 1e-12).all()
    assert _map_accuracy(result, truth) > 0.85

    every = cm.crossmatch_multi(
        frames,
        radius_arcsec=30.0,
        match_method="likelihood-ratio",
        lr_magnitude_column="mag",
        lr_counterpart_fraction=0.7,
        matches="all",
        **_ERRORS,
    )
    assert every is not None
    # Posteriors of a primary's hypotheses with a counterpart sum to p_any.
    sums = every.group_by("id").agg(pl.col("reliability").sum(), pl.col("p_any").first())
    np.testing.assert_allclose(sums["reliability"], sums["p_any"], atol=1e-9)
    assert every.filter(pl.col("nway_best")).sort("id").equals(result.sort("id"))

    with_unmatched = cm.crossmatch_multi(
        frames,
        radius_arcsec=30.0,
        match_method="likelihood-ratio",
        lr_magnitude_column="mag",
        lr_counterpart_fraction=0.7,
        keep_rows="all-from-1",
        **_ERRORS,
    )
    assert with_unmatched is not None
    assert with_unmatched.height == frames[0].height
    unmatched = with_unmatched.filter(pl.col("reliability").is_null())
    assert unmatched["id_2"].null_count() == unmatched.height
    assert unmatched["nway_best"].null_count() == unmatched.height


def test_lr_with_three_catalogues_fails_closed():
    frames, _ = _scene(seed=4, n=40, n_bg=100)
    cm = CrossMatch()
    with pytest.raises(CrossMatchError, match="keep_rows"):
        cm.crossmatch_multi(
            frames,
            match_method="likelihood-ratio",
            lr_magnitude_column="mag",
            keep_rows="all-sources",
            **_ERRORS,
        )
    with pytest.raises(CrossMatchError, match="every secondary"):
        cm.crossmatch_multi(
            frames, match_method="likelihood-ratio", lr_magnitude_column_2="mag", **_ERRORS
        )
    with pytest.raises(CrossMatchError, match="positional errors"):
        cm.crossmatch_multi(frames, match_method="likelihood-ratio", lr_magnitude_column="mag")
    with pytest.raises(CrossMatchError, match="lr_primary_magnitude_column"):
        cm.crossmatch_multi(
            frames,
            match_method="likelihood-ratio",
            lr_magnitude_column="mag",
            lr_primary_magnitude_column="nope",
            **_ERRORS,
        )


def test_nway_with_two_catalogues_equals_pairwise_lr():
    frames, _ = _scene(seed=5, n=300, n_bg=2400, keep=(0.7,))
    cm = CrossMatch()
    common = dict(radius_arcsec=30.0, lr_magnitude_column="mag", lr_counterpart_fraction=0.7)
    errors = {k: v for k, v in _ERRORS.items() if not k.endswith("_3")}
    pair = cm.crossmatch(
        frames[0],
        frames[1],
        match_method="likelihood-ratio",
        matches="all",
        engine="fast",
        **common,
        **errors,
    )
    many = cm.nway_match(frames, **common, **errors)
    assert pair is not None and many is not None
    pair = pair.sort("id", "id_2")
    many = many.sort("id", "id_2")
    assert pair.select("id", "id_2").equals(many.select("id", "id_2"))
    np.testing.assert_allclose(many["p_match"], pair["reliability"], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(many["log_lr"], pair["log_lr"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(many["sep_arcsec_2"], pair["sep_arcsec"], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("fraction", [None, 0.9])
def test_a_sparse_catalogue_keeps_counterparts_across_a_cell_border(fraction):
    # 1000 pairs 4 arcsec apart, 20 per square degree. The footprint was the HEALPix
    # cells holding a secondary: a primary alone in the next cell got probability 0.
    n = 1000
    rng = np.random.default_rng(3)
    ra, dec, angle = rng.uniform(100, 107, n), rng.uniform(-3.5, 3.5, n), rng.uniform(0, 6.28, n)
    primary = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "err": 0.3})
    other = primary.with_columns(
        ra=ra + 4.0 / 3600 * np.cos(angle) / np.cos(np.radians(dec)),
        dec=dec + 4.0 / 3600 * np.sin(angle),
        err=3.0,
        mag=rng.uniform(14, 20, n),
    )
    cm = CrossMatch()
    kw = {"radius_arcsec": 30.0, "matches": "best", "lr_counterpart_fraction": fraction}
    pairs = cm.crossmatch(
        primary,
        other,
        match_method="likelihood-ratio",
        lr_magnitude_column="mag",
        **{name: column for name, column in _ERRORS.items() if not name.endswith("_3")},
        **kw,
    )
    assert pairs is not None and pairs["id"].to_list() == list(range(n))
    assert pairs["reliability"].min() > 0.99
    groups = cm.nway_match([primary, other, other], **_ERRORS, **kw)
    assert groups is not None and groups["id"].to_list() == list(range(n))
    assert groups["id_2"].equals(groups["id"], check_dtypes=False) and groups["p_match"].min() > 0.9


def _schema(frame: pl.DataFrame) -> dict[str, pl.DataType]:
    return dict(frame.schema)


def test_nway_output_schema_is_stable():
    cm = CrossMatch()
    base = {"ra": [10.0, 30.0], "dec": [0.0, 10.0], "mag": [18.0, 20.0], "err": [0.3, 0.3]}
    cat1 = pl.DataFrame({"id": [1, 2], **base})
    cat2 = pl.DataFrame({"id": [10, 20], **base, "extra": ["a", "b"]}).with_columns(
        pl.col("ra") + 0.2 / 3600
    )
    cat3 = pl.DataFrame({"id": [100, 200], **base}).with_columns(pl.col("dec") - 0.2 / 3600)
    far = cat3.with_columns(pl.col("dec") + 1.0)
    far2 = cat2.with_columns(pl.col("dec") + 1.0)
    full = cm.nway_match([cat1, cat2, cat3], radius_arcsec=2.0, **_ERRORS)
    empty = cm.nway_match([cat1, far2, far], radius_arcsec=2.0, **_ERRORS)
    partial = cm.nway_match([cat1, cat2, far], radius_arcsec=2.0, **_ERRORS)
    assert full is not None and empty is not None and partial is not None
    expected = [
        "id", "ra", "dec", "mag", "err",
        "id_2", "ra_2", "dec_2", "mag_2", "err_2", "extra",
        "id_3", "ra_3", "dec_3", "mag_3", "err_3",
        "sep_arcsec_2", "sep_arcsec_3", "p_match", "log_lr", "p_any", "nway_best",
    ]  # fmt: skip
    assert full.columns == expected
    assert _schema(empty) == _schema(full) == _schema(partial)
    assert empty.height == 0
    # Partial hypotheses: catalogue 3 is absent, its columns are null.
    assert partial.height == 2
    assert partial["id_3"].null_count() == 2 and partial["sep_arcsec_3"].null_count() == 2
    # Within the radius but outside every chi-square gate (5" at 0.3" errors):
    # catalogue 3 takes no part rather than failing the association.
    gated_out = cat3.with_columns(pl.col("dec") + 5.0 / 3600)
    gated = cm.nway_match([cat1, cat2, gated_out], radius_arcsec=30.0, **_ERRORS)
    assert gated is not None and _schema(gated) == _schema(full)
    assert gated.height == 2 and gated["id_3"].null_count() == 2
    assert full.filter(pl.col("nway_best")).height == 2
    best = full.filter(pl.col("nway_best")).sort("id")
    assert best["id_2"].to_list() == [10, 20] and best["id_3"].to_list() == [100, 200]
    np.testing.assert_allclose(best["sep_arcsec_2"], [0.2, 0.2 * math.cos(math.radians(10))])


def test_nway_match_cli_end_to_end(tmp_path):
    from xmatcher.cli import main

    frames, truth = _scene(seed=7, n=200, n_bg=1600)
    paths = []
    for i, frame in enumerate(frames, start=1):
        path = tmp_path / f"cat{i}.parquet"
        frame.rename({"mag": f"m{i}"}).write_parquet(path)
        paths.append(str(path))
    out = tmp_path / "nway.parquet"
    argv = ["match", *paths, "-r", "30", "--match-method", "likelihood-ratio", "--engine", "fast"]
    argv += ["--lr-magnitude-column-2", "m2", "--lr-magnitude-column-3", "m3"]
    argv += ["--lr-primary-magnitude-column", "m1", "--lr-counterpart-fraction", "0.7"]
    for i in (1, 2, 3):
        argv += [f"--ra-err-column-{i}", "err", f"--dec-err-column-{i}", "err"]
    argv += ["-o", str(out)]
    assert main(argv) == 0
    result = pl.read_parquet(out)
    assert {"reliability", "log_lr", "p_any", "nway_best", "sep_arcsec_2", "sep_arcsec_3"} <= set(
        result.columns
    )
    assert result["id"].is_unique().all()
    assert _map_accuracy(result, truth) > 0.85

    # A magnitude column for a catalogue that does not exist is a usage error.
    with pytest.raises(SystemExit) as exc:
        main([*argv, "--lr-magnitude-column-4", "m4"])
    assert exc.value.code == 2


def test_nway_cli_runs_the_full_association_with_priors(tmp_path):
    from xmatcher.cli import main

    frames, _ = _scene(seed=7, n=200, n_bg=1600)
    paths = []
    for i, frame in enumerate(frames, start=1):
        path = tmp_path / f"cat{i}.parquet"
        frame.write_parquet(path)
        paths.append(str(path))
    out = tmp_path / "nway.parquet"
    argv = ["match", *paths, "-r", "30", "--nway", "--prior-columns", "mag"]
    for i in (1, 2, 3):
        argv += [f"--ra-err-column-{i}", "err", f"--dec-err-column-{i}", "err"]
    assert main([*argv, "-o", str(out)]) == 0
    result = pl.read_parquet(out)
    assert {"p_match", "log_lr", "p_any", "nway_best"} <= set(result.columns)
    # matches="all" (the default) keeps several hypotheses per primary.
    assert result.height > result["nway_best"].sum()


def _crowded_scene(n_cats: int = 4, per_circle: float = 20.0, n: int = 12):
    """Precise catalogues around coarse primaries, ``per_circle`` sources within 3 arcsec."""
    rng = np.random.default_rng(3)
    side = 0.02
    n_true = int(per_circle / (np.pi * (3 / 3600) ** 2) * side**2)
    ra, dec = 10 + rng.uniform(0, side, n_true), rng.uniform(0, side, n_true)
    frames = []
    for c in range(n_cats):
        rows = np.arange(n) if c == 0 else np.flatnonzero(rng.uniform(size=n_true) < 0.9)
        sigma = 1.0 if c == 0 else 0.05
        offset = rng.normal(0, sigma / math.sqrt(2) / 3600, (2, rows.size))
        frames.append(
            pl.DataFrame({"id": rows, "ra": ra[rows] + offset[0], "dec": dec[rows] + offset[1]})
        )
    errors = {f"default_pos_error_arcsec_{c + 1}": 0.05 if c else 1.0 for c in range(n_cats)}
    return frames, errors


def test_nway_in_a_crowded_field_ranks_every_combination():
    """Above 10,000 combinations of a source too, all are returned."""
    frames, errors = _crowded_scene()
    result = CrossMatch().nway_match(frames, radius_arcsec=3.0, matches="all", **errors)
    assert result is not None
    per_source = result.group_by("id").agg(
        pl.len(), pl.col("p_match").sum(), pl.col("p_any").first()
    )
    assert per_source["len"].max() > 10_000
    # With "no counterpart", the posteriors of a source add up to 1.
    np.testing.assert_allclose(per_source["p_match"], per_source["p_any"], atol=1e-9)
    best = result.filter("nway_best").drop_nulls(["id_2", "id_3", "id_4"])
    # Three precise positions of one object: the combination never mixes objects.
    assert best.height > 0
    assert best.filter(
        (pl.col("id_2") != pl.col("id_3")) | (pl.col("id_2") != pl.col("id_4"))
    ).is_empty()


def test_nway_beyond_the_memory_stops_first(monkeypatch):
    from xmatcher import nway

    frames, errors = _crowded_scene()
    monkeypatch.setattr(nway, "_COMBINATION_BYTES", 2**40)
    with pytest.raises(
        CrossMatchError, match=r"candidates in the other catalogues\. Narrow radius"
    ):
        CrossMatch().nway_match(frames, radius_arcsec=3.0, **errors)


@pytest.mark.parametrize("function", ["associate", "associate_many"])
def test_an_association_that_does_not_settle_is_an_xmatcher_error(monkeypatch, function):
    """Torchsky's message names an option that xmatcher does not have."""
    import torchsky.catalogs

    def fail(*args, **kwargs):
        raise RuntimeError("exclusive association did not converge; pass exclusive=False")

    monkeypatch.setattr(torchsky.catalogs, function, fail)
    frames, _ = _scene(seed=7, n=20, n_bg=40)
    n = 2 if function == "associate" else 3
    errors = {key: value for key, value in _ERRORS.items() if int(key[-1]) <= n}
    with pytest.raises(CrossMatchError, match=r"did not settle.*Narrow radius_arcsec"):
        CrossMatch().crossmatch_multi(
            frames[:n],
            radius_arcsec=30.0,
            match_method="likelihood-ratio",
            lr_magnitude_column="mag",
            **errors,
        )


def test_nway_rejects_options_it_does_not_use(tmp_path, capsys):
    from xmatcher.cli import main

    frames, _ = _scene(seed=7, n=20, n_bg=40)
    paths = []
    for i, frame in enumerate(frames, start=1):
        path = tmp_path / f"cat{i}.parquet"
        frame.write_parquet(path)
        paths.append(str(path))
    assert main(["match", *paths, "--nway", "--post-match-filter", "sep_arcsec < 1"]) == 2
    assert "--nway does not use --post-match-filter" in capsys.readouterr().err
    assert main(["match", *paths, "--nway", "--max-combinations-per-source", "9"]) == 2
    assert "--nway does not use --max-combinations-per-source" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["match", *paths, "--nway", "--fof"])
    assert exc.value.code == 2
    assert "--fof and --nway" in capsys.readouterr().err


def test_nway_cli_defaults_are_not_requests():
    from xmatcher.cli.match import build_params, parse_args
    from xmatcher.crossmatch import _NWAY_PARAMS, _unhonoured_params

    args, options = parse_args(["a", "b", "c", "--nway"])
    assert _unhonoured_params(build_params(args, options), _NWAY_PARAMS) == []


def test_lr_with_three_catalogues_aligns_at_a_target_epoch():
    """crossmatch_multi(match_method='likelihood-ratio') at a target_epoch is the N-way association
    aligned at that epoch (the sequential-chain epoch rule used to refuse it)."""
    frames, _ = _scene(seed=6, n=60, n_bg=300)
    cm = CrossMatch()
    common = dict(
        radius_arcsec=30.0, match_method="likelihood-ratio", lr_magnitude_column="mag", **_ERRORS
    )
    plain = cm.crossmatch_multi(frames, **common)
    # No catalogue declares motion: every one stays at its position.
    aligned = cm.crossmatch_multi(frames, target_epoch=2016.0, **common)
    assert plain is not None and aligned is not None
    assert aligned.sort("id").equals(plain.sort("id"))


@pytest.mark.parametrize("rho", [1.0, -1.0])
def test_a_correlation_of_one_is_accepted_as_by_error_ellipse(rho):
    """A rounded correlation stopped the whole association with an error of torchsky."""
    first = pl.DataFrame(
        {"id": [1, 2], "ra": [10.0, 10.01], "dec": 5.0, "err": 0.1, "rho": [rho, 0.2]}
    )
    second = first.with_columns(rho=pl.lit(0.1))
    options = {
        f"{name}_{i}": column
        for i in (1, 2)
        for name, column in (
            ("ra_err_column", "err"),
            ("dec_err_column", "err"),
            ("corr_column", "rho"),
        )
    }
    out = CrossMatch().nway_match([first, second], radius_arcsec=2.0, **options)
    assert out.sort("id")["id_2"].to_list() == [1, 2]
