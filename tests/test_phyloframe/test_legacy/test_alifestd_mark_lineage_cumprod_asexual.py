import numpy as np
import pandas as pd
import pytest

from phyloframe.legacy import (
    alifestd_make_empty,
    alifestd_mark_lineage_cumprod_asexual,
)
from phyloframe.legacy._alifestd_mark_lineage_cumprod_asexual import (
    _alifestd_mark_lineage_cumprod_asexual_fast_path,
)


def test_empty():
    mt = alifestd_make_empty()
    mt["v"] = pd.Series(dtype=float)
    res = alifestd_mark_lineage_cumprod_asexual(mt, "v")
    assert "lineage_cumprod" in res.columns
    assert len(res) == 0


def test_singleton():
    df = pd.DataFrame(
        {
            "id": [0],
            "ancestor_list": ["[None]"],
            "v": [3.0],
        }
    )
    res = alifestd_mark_lineage_cumprod_asexual(df, "v")
    assert res["lineage_cumprod"].tolist() == [3.0]


@pytest.mark.parametrize("mutate", [True, False])
def test_simple_tree(mutate: bool):
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "ancestor_list": ["[None]", "[0]", "[1]", "[2]"],
            "v": [2.0, 3.0, 5.0, 7.0],
        }
    )
    original = df.copy()
    res = alifestd_mark_lineage_cumprod_asexual(df, "v", mutate=mutate)
    assert res.set_index("id")["lineage_cumprod"].to_dict() == {
        0: 2.0,
        1: 6.0,
        2: 30.0,
        3: 210.0,
    }
    if not mutate:
        assert original.equals(df)


def test_reverse():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "ancestor_list": ["[None]", "[0]", "[0]", "[0]"],
            "v": [2.0, 3.0, 5.0, 7.0],
        }
    )
    res = alifestd_mark_lineage_cumprod_asexual(df, "v", reverse=True)
    # clade product at root = 2 * 3 * 5 * 7 = 210
    assert res.set_index("id")["lineage_cumprod"].to_dict() == {
        0: 210.0,
        1: 3.0,
        2: 5.0,
        3: 7.0,
    }


def test_forest():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2, 3],
            "ancestor_list": ["[None]", "[None]", "[0]", "[1]"],
            "v": [2.0, 3.0, 4.0, 5.0],
        }
    )
    res = alifestd_mark_lineage_cumprod_asexual(df, "v")
    assert res.set_index("id")["lineage_cumprod"].to_dict() == {
        0: 2.0,
        1: 3.0,
        2: 8.0,
        3: 15.0,
    }


def test_skipna():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2],
            "ancestor_list": ["[None]", "[0]", "[1]"],
            "v": [2.0, np.nan, 5.0],
        }
    )
    res = alifestd_mark_lineage_cumprod_asexual(df, "v", skipna=True)
    assert res["lineage_cumprod"].tolist() == [2.0, 2.0, 10.0]


def test_not_asexual():
    df = pd.DataFrame(
        {
            "id": [0, 1, 2],
            "ancestor_list": ["[None]", "[0]", "[0,1]"],
            "v": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(NotImplementedError):
        alifestd_mark_lineage_cumprod_asexual(df, "v")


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
        alifestd_mark_lineage_cumprod_asexual(df, "v")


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
        alifestd_mark_lineage_cumprod_asexual(df, "v")


def test_missing_values_column():
    df = pd.DataFrame(
        {
            "id": [0, 1],
            "ancestor_list": ["[None]", "[0]"],
            "v": [0.0, 1.0],
        }
    )
    with pytest.raises(ValueError):
        alifestd_mark_lineage_cumprod_asexual(df, "no_such_col")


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
    expected = alifestd_mark_lineage_cumprod_asexual(df, "v", reverse=reverse)
    res = alifestd_mark_lineage_cumprod_asexual(
        df.astype({"id": dtype, "ancestor_id": dtype}),
        "v",
        reverse=reverse,
    )
    assert (
        res["lineage_cumprod"].tolist() == expected["lineage_cumprod"].tolist()
    )
    assert res["lineage_cumprod"].nunique() > 1


@pytest.mark.parametrize("reverse", [False, True])
def test_fast_path_ancestor_id_overflow(reverse: bool):
    # too large for int64, so would index as negative
    ancestor_ids = np.array([2**63], dtype=np.uint64)
    with pytest.raises(AssertionError):
        _alifestd_mark_lineage_cumprod_asexual_fast_path(
            ancestor_ids, np.array([1.0]), reverse
        )
