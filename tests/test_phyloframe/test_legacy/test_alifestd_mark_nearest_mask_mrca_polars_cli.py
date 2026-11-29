import os
import subprocess

import pandas as pd
import polars as pl
import pytest

from phyloframe.legacy import alifestd_mark_nearest_mask_mrca_polars
from phyloframe.legacy._alifestd_mark_nearest_mask_mrca_polars import (
    _create_parser,
)

assets = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

MODULE = "phyloframe.legacy._alifestd_mark_nearest_mask_mrca_polars"

MASK = 'pl.col("origin_time") >= 3000'


@pytest.fixture
def input_csv():
    return f"{assets}/nk_ecoeaselection-workingformat.csv"


def _expected(input_csv: str, **kwargs) -> pl.DataFrame:
    return alifestd_mark_nearest_mask_mrca_polars(
        pl.read_csv(input_csv),
        pl.col("origin_time") >= 3000,
        mark_as="expected",
        **kwargs,
    )


def test_cli_help():
    subprocess.run(  # nosec B603
        ["python3", "-m", MODULE, "--mask", MASK, "--help"],
        check=True,
    )


def test_cli_version():
    subprocess.run(  # nosec B603
        ["python3", "-m", MODULE, "--version"],
        check=True,
    )


def test_create_parser():
    parser = _create_parser()
    assert parser is not None


@pytest.mark.parametrize("ext", [".csv", ".pqt"])
def test_cli(input_csv, ext, tmp_path):
    output_file = str(tmp_path / f"output{ext}")
    subprocess.run(  # nosec B603
        [
            "python3",
            "-m",
            MODULE,
            "--mask",
            MASK,
            "--eager-write",
            output_file,
        ],
        check=True,
        input=input_csv.encode(),
    )
    result_df = (
        pd.read_csv(output_file)
        if ext == ".csv"
        else pd.read_parquet(output_file)
    )
    expected = _expected(input_csv)
    for suffix in "id", "time_of", "time_since":
        assert (
            result_df[f"nearest_mask_mrca_{suffix}"].tolist()
            == expected[f"expected_{suffix}"].to_list()
        )
    assert expected["expected_time_since"].n_unique() > 1


def test_cli_column_name_options(input_csv, tmp_path):
    output_file = str(tmp_path / "output.csv")
    subprocess.run(  # nosec B603
        [
            "python3",
            "-m",
            MODULE,
            "--with-column",
            f"({MASK}).alias('is_extant')",
            "--mask",
            '"is_extant"',
            "--no-include-self",
            "--mark-as",
            "custom_col_name",
            "--eager-write",
            output_file,
        ],
        check=True,
        input=input_csv.encode(),
    )
    result_df = pd.read_csv(output_file)
    expected = _expected(input_csv, include_self=False)
    for suffix in "id", "time_of", "time_since":
        assert (
            result_df[f"custom_col_name_{suffix}"].tolist()
            == expected[f"expected_{suffix}"].to_list()
        )
    assert not expected["expected_id"].equals(
        _expected(input_csv)["expected_id"]
    )
