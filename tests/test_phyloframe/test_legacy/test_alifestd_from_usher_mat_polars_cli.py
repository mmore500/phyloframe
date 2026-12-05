import gzip
import os
import pathlib
import subprocess

import polars as pl
import pytest

from phyloframe.legacy._alifestd_from_usher_mat_polars import (
    _create_parser,
)

from ._impl import make_usher_mat


def test_alifestd_from_usher_mat_polars_cli_help():
    subprocess.run(  # nosec B603
        [
            "python3",
            "-m",
            "phyloframe.legacy._alifestd_from_usher_mat_polars",
            "--help",
        ],
        check=True,
    )


def test_alifestd_from_usher_mat_polars_cli_version():
    subprocess.run(  # nosec B603
        [
            "python3",
            "-m",
            "phyloframe.legacy._alifestd_from_usher_mat_polars",
            "--version",
        ],
        check=True,
    )


def _make_example_mat() -> bytes:
    return make_usher_mat(
        "(Homo_sapiens:1,node_1_condensed_2_leaves:0)root;",
        [[], [(241, "C", "T"), (23403, "A", "G")], []],
        clade_annotations=[["19A", "B"], ["", ""], ["", ""]],
        condensed_nodes={"node_1_condensed_2_leaves": ["X1", "X2"]},
    )


@pytest.mark.parametrize("output_ext", [".csv", ".pqt"])
def test_alifestd_from_usher_mat_polars_cli(
    tmp_path: pathlib.Path, output_ext: str
):
    pytest.importorskip("ptars")  # optional dependency, Python 3.11+ only
    input_file = tmp_path / "tree.pb"
    input_file.write_bytes(_make_example_mat())
    output_file = tmp_path / f"out{output_ext}"
    subprocess.run(  # nosec B603
        [
            "python3",
            "-m",
            "phyloframe.legacy._alifestd_from_usher_mat_polars",
            "--input-file",
            str(input_file),
            "-o",
            str(output_file),
        ],
        check=True,
    )
    assert os.path.exists(output_file)
    result = {".csv": pl.read_csv, ".pqt": pl.read_parquet}[output_ext](
        output_file,
    )
    assert result["taxon_label"].to_list() == [
        "root",
        "Homo_sapiens",
        "X1",
        "X2",
    ]
    mutations = result["mutations"].fill_null("").to_list()
    assert mutations == ["", "C241T,A23403G", "", ""]
    assert "clade_annotation_0" in result.columns
    assert "ancestor_list" not in result.columns


def test_alifestd_from_usher_mat_polars_cli_options(tmp_path: pathlib.Path):
    pytest.importorskip("ptars")  # optional dependency, Python 3.11+ only
    input_file = tmp_path / "tree.pb.gz"
    input_file.write_bytes(gzip.compress(_make_example_mat()))
    output_file = tmp_path / "out.csv"
    subprocess.run(  # nosec B603
        [
            "python3",
            "-m",
            "phyloframe.legacy._alifestd_from_usher_mat_polars",
            "--input-file",
            str(input_file),
            "-o",
            str(output_file),
            "--clade-name",
            "nextstrain_clade",
            "--clade-name",
            "pango_lineage",
            "--create-ancestor-list",
            "--no-uncondense",
        ],
        check=True,
    )
    result = pl.read_csv(output_file)
    assert result["taxon_label"].to_list() == [
        "root",
        "Homo_sapiens",
        "node_1_condensed_2_leaves",
    ]
    assert result["nextstrain_clade"].to_list() == ["19A", None, None]
    assert result["pango_lineage"].to_list() == ["B", None, None]
    assert result["ancestor_list"].to_list() == ["[none]", "[0]", "[0]"]


def test_alifestd_from_usher_mat_polars_create_parser():
    parser = _create_parser()
    args = parser.parse_args(["-i", "in.pb", "-o", "out.pqt"])
    assert args.input_file == "in.pb"
    assert args.output_file == "out.pqt"
    assert args.clade_names == []
    assert args.create_ancestor_list is False
    assert args.uncondense is True

    args = parser.parse_args(
        [
            "-i",
            "in.pb.gz",
            "-o",
            "out.csv",
            "--clade-name",
            "nextstrain_clade",
            "--clade-name",
            "pango_lineage",
            "--create-ancestor-list",
            "--no-uncondense",
        ],
    )
    assert args.clade_names == ["nextstrain_clade", "pango_lineage"]
    assert args.create_ancestor_list is True
    assert args.uncondense is False
