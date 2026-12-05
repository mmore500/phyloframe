import gzip
import io
import pathlib
import typing

import polars as pl
import pytest

pytest.importorskip("ptars")  # optional dependency, Python 3.11+ only

from phyloframe.legacy import (  # noqa: E402
    alifestd_count_leaf_nodes_polars,
    alifestd_from_newick_polars,
    alifestd_from_usher_mat_polars,
    alifestd_has_contiguous_ids_polars,
    alifestd_is_topologically_sorted_polars,
)
from phyloframe.legacy._alifestd_from_usher_mat_polars import (  # noqa: E402
    _PARSIMONY_FILE_DESCRIPTOR,
)

from ._impl import make_usher_mat  # noqa: E402

# preorder: root, node_1, A, node_2_condensed_2_leaves,
# node_3_condensed_2_leaves, B
_newick = (
    "((A:1,node_2_condensed_2_leaves:0)node_1:1,"
    "node_3_condensed_2_leaves:2,B:1)root:0;"
)
_node_mutations = [
    [],
    [(241, "C", "T")],
    [(3037, "C", "T")],
    [],
    [(14408, "C", "T"), (23403, "A", "G")],
    [(100, "G", "AG")],
]
_clade_annotations = [
    ["19A", ""],
    ["20A", "B.1"],
    ["", ""],
    ["", ""],
    ["", ""],
    ["", ""],
]
_condensed_nodes = {
    "node_2_condensed_2_leaves": ["X1", "X2"],
    "node_3_condensed_2_leaves": ["Y1", "Y2"],
}


def _make_example_mat() -> io.BytesIO:
    return make_usher_mat(
        _newick,
        _node_mutations,
        clade_annotations=_clade_annotations,
        condensed_nodes=_condensed_nodes,
    )


def _by_label(phylogeny_df: pl.DataFrame) -> dict:
    return {row["taxon_label"]: row for row in phylogeny_df.to_dicts()}


def test_file_descriptor():
    from google.protobuf import descriptor_pool

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(_PARSIMONY_FILE_DESCRIPTOR)
    actual = {
        message_name: {
            field.name: field.number
            for field in pool.FindMessageTypeByName(
                f"Parsimony.{message_name}",
            ).fields
        }
        for message_name in (
            "mut",
            "mutation_list",
            "condensed_node",
            "node_metadata",
            "data",
        )
    }
    assert actual == {
        "mut": {
            "position": 1,
            "ref_nuc": 2,
            "par_nuc": 3,
            "mut_nuc": 4,
            "chromosome": 5,
        },
        "mutation_list": {"mutation": 1},
        "condensed_node": {"node_name": 1, "condensed_leaves": 2},
        "node_metadata": {"clade_annotations": 1},
        "data": {
            "newick": 1,
            "node_mutations": 2,
            "condensed_nodes": 3,
            "metadata": 4,
        },
    }


@pytest.mark.parametrize("create_ancestor_list", [False, True])
def test_empty(create_ancestor_list: bool):
    result = alifestd_from_usher_mat_polars(
        io.BytesIO(), create_ancestor_list=create_ancestor_list
    )
    assert isinstance(result, pl.DataFrame)
    assert len(result) == 0
    for column in (
        "id",
        "ancestor_id",
        "taxon_label",
        "origin_time_delta",
        "branch_length",
        "num_mutations",
        "mutations",
    ):
        assert column in result.columns
    assert ("ancestor_list" in result.columns) == create_ancestor_list


def test_just_root():
    result = alifestd_from_usher_mat_polars(
        make_usher_mat("root;", [[(241, "C", "T")]]),
        create_ancestor_list=True,
    )
    assert len(result) == 1
    assert result["id"].to_list() == [0]
    assert result["ancestor_id"].to_list() == [0]
    assert result["taxon_label"].to_list() == ["root"]
    assert result["mutations"].to_list() == ["C241T"]
    assert result["num_mutations"].to_list() == [1]
    assert result["ancestor_list"].to_list() == ["[none]"]


def test_tree_matches_newick():
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), uncondense=False
    )
    expected = alifestd_from_newick_polars(_newick)
    assert result.select(expected.columns).equals(expected)
    assert result["id"].to_list() == [0, 1, 2, 3, 4, 5]
    assert result["ancestor_id"].to_list() == [0, 0, 1, 1, 0, 0]
    assert result["branch_length"].to_list() == [0.0, 1.0, 1.0, 0.0, 2.0, 1.0]


def test_mutations():
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), uncondense=False
    )
    assert result["mutations"].dtype == pl.String
    assert result["mutations"].to_list() == [
        "",
        "C241T",
        "C3037T",
        "",
        "C14408T,A23403G",
        "G100R",
    ]
    assert result["num_mutations"].dtype == pl.UInt32
    assert result["num_mutations"].to_list() == [0, 1, 1, 0, 2, 1]


@pytest.mark.parametrize(
    "mut_nuc, expected",
    [
        ("A", "A"),
        ("C", "C"),
        ("G", "G"),
        ("T", "T"),
        ("AC", "M"),
        ("AG", "R"),
        ("AT", "W"),
        ("CG", "S"),
        ("CT", "Y"),
        ("GT", "K"),
        ("ACG", "V"),
        ("ACT", "H"),
        ("AGT", "D"),
        ("CGT", "B"),
        ("ACGT", "N"),
    ],
)
def test_mutations_iupac(mut_nuc: str, expected: str):
    for par_nuc in "ACGT":
        result = alifestd_from_usher_mat_polars(
            make_usher_mat("root;", [[(29903, par_nuc, mut_nuc)]]),
        )
        assert result["mutations"].to_list() == [f"{par_nuc}29903{expected}"]


def test_mutations_masked():
    result = alifestd_from_usher_mat_polars(
        make_usher_mat("(A,B)root;", [[], [(-1, "A", "A")], [(7, "G", "C")]]),
    )
    assert result["mutations"].to_list() == ["", "MASKED", "G7C"]
    assert result["num_mutations"].to_list() == [0, 1, 1]


@pytest.mark.parametrize("opener", [open, gzip.open])
def test_file_on_disk(tmp_path: pathlib.Path, opener: typing.Callable):
    path = tmp_path / "tree.pb"
    with opener(path, "wb") as mat_file:
        mat_file.write(_make_example_mat().getvalue())

    with opener(path, "rb") as mat_file:
        result = alifestd_from_usher_mat_polars(mat_file)

    assert result.equals(alifestd_from_usher_mat_polars(_make_example_mat()))


def test_clade_annotations_default_names():
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), uncondense=False
    )
    assert result["clade_annotation_0"].to_list() == [
        "19A",
        "20A",
        None,
        None,
        None,
        None,
    ]
    assert result["clade_annotation_1"].to_list() == [
        None,
        "B.1",
        None,
        None,
        None,
        None,
    ]


@pytest.mark.parametrize(
    "clade_names, expected",
    [
        ([], ["clade_annotation_0", "clade_annotation_1"]),
        (["nextstrain_clade"], ["nextstrain_clade", "clade_annotation_1"]),
        (
            ["nextstrain_clade", "pango_lineage"],
            ["nextstrain_clade", "pango_lineage"],
        ),
        (
            ["nextstrain_clade", "pango_lineage", "extra"],
            ["nextstrain_clade", "pango_lineage"],
        ),
    ],
)
def test_clade_names(clade_names: list, expected: list):
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), clade_names=clade_names
    )
    assert result.columns[-2:] == expected
    assert "extra" not in result.columns
    by_label = _by_label(result)
    assert by_label["node_1"][expected[0]] == "20A"
    assert by_label["node_1"][expected[1]] == "B.1"
    assert by_label["root"][expected[1]] is None
    assert by_label["X2"][expected[0]] is None


def test_no_clade_annotations():
    result = alifestd_from_usher_mat_polars(
        make_usher_mat(_newick, _node_mutations),
    )
    assert not any("clade" in column for column in result.columns)


def test_empty_clade_annotations():
    # entries present for each node, but with no annotation slots
    result = alifestd_from_usher_mat_polars(
        make_usher_mat(_newick, _node_mutations, clade_annotations=[[]] * 6),
    )
    assert not any("clade" in column for column in result.columns)


def test_uncondense():
    result = alifestd_from_usher_mat_polars(_make_example_mat())
    assert len(result) == 9
    assert result["id"].to_list() == [*range(9)]
    by_label = _by_label(result)

    # placeholder without mutations becomes first sample, rest are siblings
    assert "node_2_condensed_2_leaves" not in by_label
    assert by_label["X1"]["id"] == 3
    assert by_label["X1"]["ancestor_id"] == by_label["node_1"]["id"]
    assert by_label["X2"]["ancestor_id"] == by_label["node_1"]["id"]
    assert by_label["X2"]["branch_length"] == by_label["X1"]["branch_length"]

    # placeholder with mutations is kept as parent of its samples
    parent = by_label["node_3_condensed_2_leaves"]
    assert parent["id"] == 4
    assert parent["mutations"] == "C14408T,A23403G"
    for label in "Y1", "Y2":
        assert by_label[label]["ancestor_id"] == parent["id"]
        assert by_label[label]["branch_length"] == 0.0
        assert by_label[label]["origin_time_delta"] == 0.0

    for label in "X2", "Y1", "Y2":
        assert by_label[label]["mutations"] == ""
        assert by_label[label]["num_mutations"] == 0
        assert by_label[label]["clade_annotation_0"] is None

    assert alifestd_has_contiguous_ids_polars(result)
    assert alifestd_is_topologically_sorted_polars(result)
    assert alifestd_count_leaf_nodes_polars(result) == 6


def test_uncondense_disabled():
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), uncondense=False
    )
    assert len(result) == 6
    assert {*_condensed_nodes} <= {*result["taxon_label"].to_list()}


def test_uncondense_single_sample():
    result = alifestd_from_usher_mat_polars(
        make_usher_mat(
            "(A,node_1_condensed_1_leaves)root;",
            [[], [], []],
            condensed_nodes={"node_1_condensed_1_leaves": ["X1"]},
        ),
    )
    assert result["taxon_label"].to_list() == ["root", "A", "X1"]
    assert result["ancestor_id"].to_list() == [0, 0, 0]


def test_uncondense_no_samples():
    result = alifestd_from_usher_mat_polars(
        make_usher_mat(
            "(A,node_1_condensed_0_leaves)root;",
            [[], [], []],
            condensed_nodes={"node_1_condensed_0_leaves": []},
        ),
    )
    assert result["taxon_label"].to_list() == [
        "root",
        "A",
        "node_1_condensed_0_leaves",
    ]


def test_uncondense_without_condensed_nodes():
    assert alifestd_from_usher_mat_polars(
        make_usher_mat("(A,B)root;", [[], [], []]),
    ).equals(
        alifestd_from_usher_mat_polars(
            make_usher_mat("(A,B)root;", [[], [], []]),
            uncondense=False,
        ),
    )


def test_create_ancestor_list():
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), create_ancestor_list=True
    )
    assert result["ancestor_list"].to_list() == [
        "[none]",
        "[0]",
        "[1]",
        "[1]",
        "[0]",
        "[0]",
        "[1]",
        "[4]",
        "[4]",
    ]


@pytest.mark.parametrize(
    "dtype_id, expected",
    [(pl.Int64, pl.Int64), (pl.Int32, pl.Int32), (None, pl.Int8)],
)
def test_dtype_id(dtype_id: pl.DataType, expected: pl.DataType):
    result = alifestd_from_usher_mat_polars(
        _make_example_mat(), dtype_id=dtype_id
    )
    assert result["id"].dtype == expected
    assert result["ancestor_id"].dtype == expected


def test_dtype_id_default():
    result = alifestd_from_usher_mat_polars(_make_example_mat())
    assert result["id"].dtype == pl.Int64
    assert result["ancestor_id"].dtype == pl.Int64


def test_dtype_id_auto_counts_uncondensed():
    # 3 nodes in newick fit Int8, but 200 uncondensed nodes do not
    result = alifestd_from_usher_mat_polars(
        make_usher_mat(
            "(A,node_1_condensed_198_leaves)root;",
            [[], [], []],
            condensed_nodes={
                "node_1_condensed_198_leaves": [f"X{i}" for i in range(198)],
            },
        ),
        dtype_id=None,
    )
    assert len(result) == 200
    assert result["id"].dtype == pl.Int16
    assert result["id"].to_list() == [*range(200)]


def test_mismatched_mutation_lists():
    with pytest.raises(ValueError, match="mutation lists"):
        alifestd_from_usher_mat_polars(make_usher_mat("(A,B)root;", [[], []]))


def test_mismatched_clade_annotations():
    with pytest.raises(ValueError, match="clade annotation entries"):
        alifestd_from_usher_mat_polars(
            make_usher_mat(
                "(A,B)root;",
                [[], [], []],
                clade_annotations=[["19A"], [""]],
            ),
        )


def test_forest():
    with pytest.raises(ValueError, match="forest"):
        alifestd_from_usher_mat_polars(
            make_usher_mat("(A,B)root1;(C,D)root2;", [[]] * 6),
        )
