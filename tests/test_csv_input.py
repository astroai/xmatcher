"""CSV catalogues: whole-file types, null spellings, and one reader for every command."""

from __future__ import annotations

import polars as pl
import pytest

from xmatcher import CrossMatch, InputError, csv_input
from xmatcher.cli import main
from xmatcher.convert import convert
from xmatcher.csv_input import scan_csv


@pytest.fixture(autouse=True)
def small_sample(monkeypatch):
    """Types come from the first 20 rows, so a short file has a long tail."""
    monkeypatch.setattr(csv_input, "SAMPLE_ROWS", 20)
    csv_input._schema.cache_clear()


def _write(path, values, *, header="id,ra,dec,x"):
    rows = [f"{i},{10 + i},5.0,{value}" for i, value in enumerate(values)]
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


@pytest.mark.parametrize(
    ("early", "late", "dtype"),
    [
        ("20", "20.5", pl.Float64),  # integers, then a float
        ("", "3.25", pl.Float64),  # blank throughout the sample
        ("7", "HD 7", pl.String),
        ("1", str(2**63 + 5), pl.UInt64),
        ("1", str(2**64 + 5), pl.String),
        ("-1", str(2**63 + 5), pl.String),
        ("+1", "-2", pl.Int64),  # polars infers text from a plus sign and from Inf
        ("+1", "+2.5", pl.Float64),
        ("Inf", "1.5", pl.Float64),
        ("+1", "HD 7", pl.String),
        ("+1", str(2**63 + 5), pl.String),
        ("+01", "2", pl.String),
    ],
)
def test_types_hold_for_the_whole_file(tmp_path, early, late, dtype):
    path = _write(tmp_path / "a.csv", [early] * 40 + [late])
    frame = scan_csv(path).collect()
    assert frame.schema["x"] == dtype
    assert str(frame["x"][-1]) == (late if dtype == pl.String else late.lstrip("+"))
    assert frame["x"].null_count() == (40 if early == "" else 0)


def test_null_spellings_do_not_make_a_number_a_string(tmp_path):
    values = ["1.5", *csv_input.NULL_VALUES, "", "2"]
    frame = scan_csv(_write(tmp_path / "a.csv", values)).collect()
    assert frame["x"].drop_nulls().to_list() == [1.5, 2.0]


def test_match_and_convert_read_a_csv_alike(tmp_path):
    left = _write(tmp_path / "left.csv", ["20"] * 40 + ["20.5", "N/A"])
    right = _write(tmp_path / "right.csv", ["1"] * 42)
    matched = CrossMatch().crossmatch(left, right, radius_arcsec=1.0)
    assert matched["x"].to_list() == [20.0] * 40 + [20.5, None]
    convert(left, tmp_path / "left.parquet")
    converted = pl.read_parquet(tmp_path / "left.parquet")
    assert converted.equals(scan_csv(left).collect())
    # What convert writes, match reads back.
    convert(tmp_path / "left.parquet", tmp_path / "again.csv")
    assert scan_csv(tmp_path / "again.csv").collect().equals(converted)


def test_dates_stay_strings_and_reach_fits(tmp_path):
    source = _write(tmp_path / "obs.csv", ["2024-01-02", "2024-01-03T04:05:06"])
    convert(source, tmp_path / "obs.fits")
    from astropy.table import Table

    assert list(Table.read(tmp_path / "obs.fits")["x"]) == ["2024-01-02", "2024-01-03T04:05:06"]


def test_brackets_in_a_file_name_are_no_glob(tmp_path):
    path = _write(tmp_path / "field [1].csv", ["1", "2"])
    assert scan_csv(path).collect().height == 2
    scan_csv(path).collect().write_parquet(tmp_path / "field [1].parquet")
    out = CrossMatch().crossmatch(tmp_path / "field [1].parquet", path, radius_arcsec=1.0)
    assert out.height == 2


@pytest.mark.parametrize(
    "text", ["id, ra, dec\n1, 2.5, 3\n2, 4.5, 5\n\n", "id,ra,dec\n1,2.5,3\n2,4.5,5\n\n\n"]
)
def test_padded_fields_and_blank_lines(tmp_path, text):
    path = tmp_path / "a.csv"
    path.write_text(text)
    assert scan_csv(path).collect().to_dict(as_series=False) == {
        "id": [1, 2],
        "ra": [2.5, 4.5],
        "dec": [3, 5],
    }


def test_header_only_and_changed_files(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("id,ra,dec\n")
    assert scan_csv(path).collect().shape == (0, 3)
    _write(path, ["1", "2"])
    assert scan_csv(path).collect().shape == (2, 4)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# made by me\nid,ra,dec\n1,2,3\n", "starts with a '#' line"),
        ("id;ra;dec\n1;2;3\n", "single column, 'id;ra;dec', which looks like several .* by ';'"),
        ("id\tra\tdec\n1\t2\t3\n", "looks like several separated by .*tabs in a .tsv file"),
        ("id,ra,dec,ra\n1,2,3,4\n", "several columns named 'ra'"),
        ("id,ra,dec\n1,2,3\n1,2,3,4\n", "Could not read .*a.csv"),
    ],
)
def test_malformed_files_are_one_line_errors(tmp_path, capsys, text, message):
    path = tmp_path / "a.csv"
    path.write_text(text)
    with pytest.raises(InputError, match=message):
        scan_csv(path)
    assert main(["match", str(path), str(path)]) == 1
    captured = capsys.readouterr().err
    assert "Traceback" not in captured and len(captured.strip().splitlines()) == 1


@pytest.mark.parametrize(
    "line", ['2,5" lens,11,21', '2,5",11,21', '2,"a" b,11,21', '2,"a,11,21'], ids=str
)
def test_a_quotation_mark_inside_a_field_is_reported_with_its_line(tmp_path, line):
    path = tmp_path / "marks.csv"
    path.write_text(f'id,name,ra,dec\n1,"5"" lens, blue",10,20\n{line}\n3,c,12,22\n')
    with pytest.raises(InputError, match=r"line 3 has a quotation mark inside a field") as error:
        scan_csv(path)
    assert line in str(error.value)
