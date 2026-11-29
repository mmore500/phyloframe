import numpy as np
import pandas as pd
import pytest

from phyloframe.legacy import (
    alifestd_make_empty,
    alifestd_mark_lineage_cummin_asexual,
)
from phyloframe.legacy._alifestd_mark_lineage_cummin_asexual import (
    _alifestd_mark_lineage_cummin_asexual_fast_path,
)


def test_empty():
    mt = alifestd_make_empty()
    mt["v"] = pd.Series(dtype=float)
    res = alifestd_mark_lineage_cummin_asexual(mt, "v")
    assert "lineage_cummin" in res.columns
    assert len(res) == 0


def test_singleton():
    df = pd.DataFrame(
        {
            "id": [0],
            "ancestor_list": ["[None]"],
            "v": [7.0],
        }
    )
    res = alifestd_mark_lineage_cummin_asexual(df, "v")
    assert res["lineage_cummin"].tolist() == [7.0]


@pytest.mark.parametrize("mutate", [True, False])
def test_simple_tree(mutate: bool):
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "ancestor_list": ["[None]", "[0]", "[0]", "[1]", "[1]"],
            "v": [10.0, 5.0, 20.0, 8.0, 1.0],
        }
    )
    original = df.copy()
    res = alifestd_mark_lineage_cummin_asexual(df, "v", mutate=mutate)
    assert res.set_index("id")["lineage_cummin"].to_dict() == {
        0: 10.0,
        1: 5.0,
        2: 10.0,
        3: 5.0,
        4: 1.0,
    }
    if not mutate:
        assert original.equals(df)


def test_reverse_clade_min():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "ancestor_list": ["[None]", "[0]", "[0]", "[1]", "[1]"],
            "v": [10.0, 5.0, 20.0, 8.0, 1.0],
        }
    )
    res = alifestd_mark_lineage_cummin_asexual(df, "v", reverse=True)
    assert res.set_index("id")["lineage_cummin"].to_dict() == {
        0: 1.0,
        1: 1.0,
        2: 20.0,
        3: 8.0,
        4: 1.0,
    }


def test_forest():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "ancestor_list": ["[None]", "[None]", "[0]", "[1]"],
            "v": [10.0, 20.0, 5.0, 30.0],
        }
    )
    res = alifestd_mark_lineage_cummin_asexual(df, "v")
    assert res.set_index("id")["lineage_cummin"].to_dict() == {
        0: 10.0,
        1: 20.0,
        2: 5.0,
        3: 20.0,
    }


def test_skipna():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2],
            "ancestor_list": ["[None]", "[0]", "[1]"],
            "v": [3.0, np.nan, 1.0],
        }
    )
    res = alifestd_mark_lineage_cummin_asexual(df, "v", skipna=True)
    assert res["lineage_cummin"].tolist() == [3.0, 3.0, 1.0]


def test_not_asexual():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2],
            "ancestor_list": ["[None]", "[0]", "[0,1]"],
            "v": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(NotImplementedError):
        alifestd_mark_lineage_cummin_asexual(df, "v")


def test_non_contiguous_ids():
    df = pd.DataFrame(
        {
            "id": [0, 2, 5],
            "ancestor_id": [0, 0, 2],
            "ancestor_list": ["[None]", "[0]", "[2]"],
            "v": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(NotImplementedError):
        alifestd_mark_lineage_cummin_asexual(df, "v")


def test_unsorted():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2],
            "ancestor_id": [0, 2, 0],
            "ancestor_list": ["[None]", "[2]", "[0]"],
            "v": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(NotImplementedError):
        alifestd_mark_lineage_cummin_asexual(df, "v")


def test_missing_values_column():
    df = pd.DataFrame(
        {
            "id": [0, 1],
            "ancestor_list": ["[None]", "[0]"],
            "v": [0.0, 1.0],
        }
    )
    with pytest.raises(ValueError):
        alifestd_mark_lineage_cummin_asexual(df, "no_such_col")


@pytest.mark.parametrize("reverse", [False, True])
def test_skipna_no_value_in_scope(reverse: bool):
    # 0 <- 1 <- 2, 0 <- 3
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "ancestor_id": [0, 0, 1, 0],
            "v": [np.nan, np.nan, 2.0, -np.inf],
        }
    )
    res = alifestd_mark_lineage_cummin_asexual(df, "v", reverse=reverse)
    # NaN where no non-NaN value in scope; genuine inf values retained
    expected = (
        [-np.inf, 2.0, 2.0, -np.inf]
        if reverse
        else [np.nan, np.nan, 2.0, -np.inf]
    )
    np.testing.assert_array_equal(res["lineage_cummin"], expected)


def test_skipna_all_nan():
    df = pd.DataFrame(
        {"id": [0, 1], "ancestor_id": [0, 0], "v": [np.nan, np.nan]}
    )
    res = alifestd_mark_lineage_cummin_asexual(df, "v")
    assert res["lineage_cummin"].isna().all()


@pytest.mark.parametrize(
    "reverse, expected",
    [(False, [1.0, np.nan, np.nan, 1.0]), (True, [np.nan, np.nan, 2.0, 3.0])],
)
def test_no_skipna_propagates(reverse: bool, expected: list):
    # 0 <- 1 <- 2, 0 <- 3
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "ancestor_id": [0, 0, 1, 0],
            "v": [1.0, np.nan, 2.0, 3.0],
        }
    )
    res = alifestd_mark_lineage_cummin_asexual(
        df, "v", reverse=reverse, skipna=False
    )
    np.testing.assert_array_equal(res["lineage_cummin"], expected)


@pytest.mark.parametrize("dtype", ["int32", "uint32", "uint64"])
@pytest.mark.parametrize("reverse", [False, True])
def test_id_dtype(dtype: str, reverse: bool):
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "ancestor_id": [0, 0, 0, 1, 1],
            "v": [2.0, 5.0, 1.0, 3.0, 8.0],
        }
    )
    expected = alifestd_mark_lineage_cummin_asexual(df, "v", reverse=reverse)
    res = alifestd_mark_lineage_cummin_asexual(
        df.astype({"id": dtype, "ancestor_id": dtype}),
        "v",
        reverse=reverse,
    )
    assert (
        res["lineage_cummin"].tolist() == expected["lineage_cummin"].tolist()
    )
    assert res["lineage_cummin"].nunique() > 1


@pytest.mark.parametrize("reverse", [False, True])
def test_fast_path_ancestor_id_overflow(reverse: bool):
    # too large for int64, so would index as negative
    ancestor_ids = np.array([2**63], dtype=np.uint64)
    with pytest.raises(AssertionError):
        _alifestd_mark_lineage_cummin_asexual_fast_path(
            ancestor_ids, np.array([1.0]), reverse, True
        )
