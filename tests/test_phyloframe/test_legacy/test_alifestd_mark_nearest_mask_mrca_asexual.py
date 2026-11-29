import numpy as np
import pandas as pd
import pytest

from phyloframe.legacy import (
    alifestd_make_empty,
    alifestd_mark_nearest_mask_mrca_asexual,
)


def _make_tree() -> pd.DataFrame:
    #        s            s: id 0, t=1
    #       / \
    #      q   X          q: id 1, t=2; X: id 2, extant leaf
    #     / \
    #    A   r            A: id 3, candidate leaf; r: id 4, t=3
    #       / \
    #      B   R          B: id 5, candidate leaf; R: id 6, extant leaf
    return pd.DataFrame(
        {
            "id": range(7),
            "ancestor_list": [
                "[None]",
                "[0]",
                "[0]",
                "[1]",
                "[1]",
                "[4]",
                "[4]",
            ],
            "origin_time": [1, 2, 6, 5, 3, 5, 6],
            "is_extant": [False, False, True, False, False, False, True],
        },
    )


@pytest.mark.parametrize("include_self", [True, False])
def test_empty(include_self: bool):
    mt = alifestd_make_empty()
    mt["origin_time"] = pd.Series(dtype=float)
    mt["is_extant"] = pd.Series(dtype=bool)
    res = alifestd_mark_nearest_mask_mrca_asexual(
        mt, "is_extant", include_self=include_self
    )
    assert len(res) == 0
    assert res["nearest_mask_mrca_id"].dtype == "Int64"
    assert res["nearest_mask_mrca_time_of"].dtype == float
    assert res["nearest_mask_mrca_time_since"].dtype == float


@pytest.mark.parametrize("mutate", [True, False])
def test_simple(mutate: bool):
    df = _make_tree()
    original = df.copy()
    res = alifestd_mark_nearest_mask_mrca_asexual(
        df, "is_extant", mutate=mutate
    )
    # A's nearest ancestor with an extant taxon below is q, and B's is r
    assert res["nearest_mask_mrca_id"].tolist() == [0, 1, 2, 1, 4, 4, 6]
    assert res["nearest_mask_mrca_time_of"].tolist() == [1, 2, 6, 2, 3, 3, 6]
    assert res["nearest_mask_mrca_time_since"].tolist() == [
        0,
        0,
        0,
        3,
        0,
        2,
        0,
    ]
    if not mutate:
        assert original.equals(df)


def test_simple_exclude_self():
    res = alifestd_mark_nearest_mask_mrca_asexual(
        _make_tree(), "is_extant", include_self=False, mark_as="m"
    )
    # extant leaves X and R share only root s; other taxa are unaffected
    assert res["m_id"].tolist() == [0, 1, 0, 1, 4, 4, 0]
    assert res["m_time_of"].tolist() == [1, 2, 1, 2, 3, 3, 1]
    assert res["m_time_since"].tolist() == [0, 0, 5, 3, 0, 2, 5]


def test_exclude_self_sole_masked_taxon_is_null():
    df = _make_tree()
    df["mask"] = df["id"] == 6
    res = alifestd_mark_nearest_mask_mrca_asexual(
        df, "mask", include_self=False
    )
    assert res["nearest_mask_mrca_id"].isna().tolist() == [False] * 6 + [True]
    assert res["nearest_mask_mrca_id"].tolist()[:6] == [0, 1, 0, 1, 4, 4]
    np.testing.assert_array_equal(
        res["nearest_mask_mrca_time_of"], [1, 2, 1, 2, 3, 3, np.nan]
    )
    np.testing.assert_array_equal(
        res["nearest_mask_mrca_time_since"], [0, 0, 5, 3, 0, 2, np.nan]
    )


@pytest.mark.parametrize("include_self", [True, False])
def test_no_masked_taxa(include_self: bool):
    df = _make_tree()
    df["mask"] = False
    res = alifestd_mark_nearest_mask_mrca_asexual(
        df, "mask", include_self=include_self
    )
    assert res["nearest_mask_mrca_id"].dtype == "Int64"
    for suffix in "id", "time_of", "time_since":
        assert res[f"nearest_mask_mrca_{suffix}"].isna().all()


def test_multiple_roots():
    # trees 0 -- 1 and 2 -- 3, only the first with a masked taxon
    df = pd.DataFrame(
        {
            "id": range(4),
            "ancestor_id": [0, 0, 2, 2],
            "origin_time": [0.0, 1.0, 0.0, 1.0],
            "mask": [False, True, False, False],
        },
    )
    res = alifestd_mark_nearest_mask_mrca_asexual(df, "mask")
    assert res["nearest_mask_mrca_id"].isna().tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert res["nearest_mask_mrca_id"].tolist()[:2] == [0, 1]


def test_nondefault_index():
    df = _make_tree()
    df.index = df.index[::-1] + 10
    res = alifestd_mark_nearest_mask_mrca_asexual(df, "is_extant")
    assert res.index.tolist() == df.index.tolist()
    assert res["nearest_mask_mrca_id"].tolist() == [0, 1, 2, 1, 4, 4, 6]
    assert res["nearest_mask_mrca_time_since"].tolist() == [
        0,
        0,
        0,
        3,
        0,
        2,
        0,
    ]


def test_null_mask_raises():
    df = _make_tree()
    df["mask"] = [True, None, False, True, False, False, True]
    with pytest.raises(NotImplementedError):
        alifestd_mark_nearest_mask_mrca_asexual(df, "mask")


@pytest.mark.parametrize("column", ["is_extant", "origin_time"])
def test_missing_column_raises(column: str):
    with pytest.raises(ValueError):
        alifestd_mark_nearest_mask_mrca_asexual(
            _make_tree().drop(columns=column), "is_extant"
        )


@pytest.mark.parametrize(
    "df",
    [
        pytest.param(
            pd.DataFrame(
                {
                    "id": [3, 13, 23],
                    "ancestor_list": ["[None]", "[3]", "[3]"],
                    "origin_time": [0, 1, 1],
                    "mask": True,
                }
            ),
            id="noncontiguous",
        ),
        pytest.param(
            pd.DataFrame(
                {
                    "id": [0, 1, 2],
                    "ancestor_list": ["[1]", "[None]", "[1]"],
                    "origin_time": [1, 0, 1],
                    "mask": True,
                }
            ),
            id="unsorted",
        ),
        pytest.param(
            pd.DataFrame(
                {
                    "id": [0, 1, 2],
                    "ancestor_list": ["[None]", "[None]", "[0, 1]"],
                    "origin_time": [0, 0, 1],
                    "mask": True,
                }
            ),
            id="sexual",
        ),
    ],
)
def test_not_working_format_raises(df: pd.DataFrame):
    with pytest.raises(NotImplementedError):
        alifestd_mark_nearest_mask_mrca_asexual(df, "mask")
