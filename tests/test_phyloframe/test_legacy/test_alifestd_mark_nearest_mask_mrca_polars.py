import datetime
import typing

import numpy as np
import polars as pl
import pytest

from phyloframe.legacy import (
    alifestd_mark_nearest_mask_mrca_asexual,
    alifestd_mark_nearest_mask_mrca_polars,
    alifestd_mask_persistence_elite_polars,
)

apply_params = pytest.mark.parametrize(
    "apply",
    [
        pytest.param(lambda x: x, id="DataFrame"),
        pytest.param(lambda x: x.lazy(), id="LazyFrame"),
    ],
)


def _make_tree() -> pl.DataFrame:
    #        s            s: id 0, t=1
    #       / \
    #      q   X          q: id 1, t=2; X: id 2, extant leaf
    #     / \
    #    A   r            A: id 3, candidate leaf; r: id 4, t=3
    #       / \
    #      B   R          B: id 5, candidate leaf; R: id 6, extant leaf
    return pl.DataFrame(
        {
            "id": range(7),
            "ancestor_id": [0, 0, 0, 1, 1, 4, 4],
            "origin_time": [1, 2, 6, 5, 3, 5, 6],
            "is_extant": [False, False, True, False, False, False, True],
            "is_candidate": [False, False, False, True, False, True, False],
        },
    )


def _make_random_tree(seed: int, n: int = 60) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ancestor_ids = np.concatenate([[0], rng.integers(0, np.arange(1, n))])
    ancestor_ids[n // 2] = n // 2  # second root
    origin_times = np.zeros(n)
    for id_, ancestor_id in enumerate(ancestor_ids):  # integers, so ties
        origin_times[id_] = origin_times[ancestor_id] + rng.integers(3)
    return pl.DataFrame(
        {
            "id": range(n),
            "ancestor_id": ancestor_ids,
            "origin_time": origin_times,
            "mask": rng.random(n) < rng.choice([0.05, 0.3]),
        },
    )


def _mark(
    phylogeny_df: pl.DataFrame,
    mask_ids: typing.List[int],
    **kwargs,
) -> typing.Dict[str, list]:
    """Result columns, with mask given as list of ids."""
    res = (
        alifestd_mark_nearest_mask_mrca_polars(
            phylogeny_df,
            pl.col("id").is_in(mask_ids),
            mark_as="m",
            **kwargs,
        )
        .lazy()
        .collect()
    )
    return {
        "id": res["m_id"].to_list(),
        "time_of": res["m_time_of"].to_list(),
        "time_since": res["m_time_since"].to_list(),
    }


def _expected_mrca_ids(
    phylogeny_df: pl.DataFrame, include_self: bool
) -> typing.List[typing.Optional[int]]:
    """Brute-force reference: walk each lineage, searching each clade."""
    ancestor_ids = phylogeny_df["ancestor_id"].to_list()
    mask = phylogeny_df["mask"].to_list()

    def lineage(id_: int) -> typing.List[int]:
        res = [id_]
        while ancestor_ids[res[-1]] != res[-1]:
            res.append(ancestor_ids[res[-1]])
        return res

    clades = [set() for __ in ancestor_ids]
    for id_ in range(len(ancestor_ids)):
        for ancestor_id in lineage(id_):
            clades[ancestor_id].add(id_)

    return [
        next(
            (
                ancestor_id
                for ancestor_id in lineage(id_)
                if any(
                    mask[other] and (include_self or other != id_)
                    for other in clades[ancestor_id]
                )
            ),
            None,
        )
        for id_ in range(len(ancestor_ids))
    ]


@apply_params
@pytest.mark.parametrize("include_self", [True, False])
def test_empty(apply: typing.Callable, include_self: bool):
    df_pl = pl.DataFrame(
        {
            "id": pl.Series([], dtype=pl.UInt32),
            "ancestor_id": pl.Series([], dtype=pl.UInt32),
            "origin_time": pl.Series([], dtype=pl.Float64),
            "is_extant": pl.Series([], dtype=pl.Boolean),
        }
    )
    res = (
        alifestd_mark_nearest_mask_mrca_polars(
            apply(df_pl), "is_extant", include_self=include_self
        )
        .lazy()
        .collect()
    )
    assert res.is_empty()
    assert res.schema == {
        **df_pl.schema,
        "nearest_mask_mrca_id": pl.UInt32,
        "nearest_mask_mrca_time_of": pl.Float64,
        "nearest_mask_mrca_time_since": pl.Float64,
    }


@apply_params
def test_simple(apply: typing.Callable):
    df_pl = _make_tree()
    res = (
        alifestd_mark_nearest_mask_mrca_polars(apply(df_pl), "is_extant")
        .lazy()
        .collect()
    )
    # A's nearest ancestor with an extant taxon below is q, and B's is r
    assert res["nearest_mask_mrca_id"].to_list() == [0, 1, 2, 1, 4, 4, 6]
    assert res["nearest_mask_mrca_time_of"].to_list() == [1, 2, 6, 2, 3, 3, 6]
    assert res["nearest_mask_mrca_time_since"].to_list() == [
        0,
        0,
        0,
        3,
        0,
        2,
        0,
    ]
    assert res.drop(
        "nearest_mask_mrca_id",
        "nearest_mask_mrca_time_of",
        "nearest_mask_mrca_time_since",
    ).equals(df_pl)


@apply_params
def test_simple_exclude_self(apply: typing.Callable):
    res = _mark(apply(_make_tree()), [2, 6], include_self=False)
    # extant leaves X and R share only root s; other taxa are unaffected
    assert res == {
        "id": [0, 1, 0, 1, 4, 4, 0],
        "time_of": [1, 2, 1, 2, 3, 3, 1],
        "time_since": [0, 0, 5, 3, 0, 2, 5],
    }


def test_mask_expression_and_mark_as():
    df_pl = _make_tree()
    res = alifestd_mark_nearest_mask_mrca_polars(
        df_pl, pl.col("origin_time") >= 6, mark_as="extant_mrca"
    )
    expected = alifestd_mark_nearest_mask_mrca_polars(df_pl, "is_extant")
    for suffix in "id", "time_of", "time_since":
        assert res[f"extant_mrca_{suffix}"].equals(
            expected[f"nearest_mask_mrca_{suffix}"], check_names=False
        )


@pytest.mark.parametrize("include_self", [True, False])
def test_masked_inner_nodes(include_self: bool):
    # chain 0 -- 1 -- 2 -- 3, with leaf 4 off node 1
    df_pl = pl.DataFrame(
        {
            "id": range(5),
            "ancestor_id": [0, 0, 1, 2, 1],
            "origin_time": [0, 10, 20, 30, 15],
        },
    )
    res = _mark(df_pl, [1, 3], include_self=include_self)
    if include_self:
        # masked taxa are their own; node 2 has 3 below, leaf 4 has 1 above
        assert res["id"] == [0, 1, 2, 3, 1]
        assert res["time_since"] == [0, 0, 0, 0, 5]
    else:
        # node 1 has 3 below, but node 3 must go up to 1 for another
        assert res["id"] == [0, 1, 2, 1, 1]
        assert res["time_since"] == [0, 0, 0, 20, 5]


def test_exclude_self_ancestors_need_another_masked_taxon():
    # 0 -- 1 -- 2, with leaf 3 off root: masked leaf 2 is alone under
    # node 1, so node 1 is no ancestor shared with another masked taxon
    df_pl = pl.DataFrame(
        {
            "id": range(4),
            "ancestor_id": [0, 0, 1, 0],
            "origin_time": [0, 1, 2, 3],
        },
    )
    assert _mark(df_pl, [2, 3], include_self=False)["id"] == [0, 1, 0, 0]
    assert _mark(df_pl, [2, 3], include_self=True)["id"] == [0, 1, 2, 3]


def test_exclude_self_sole_masked_taxon_is_null():
    df_pl = _make_tree()
    assert _mark(df_pl, [6], include_self=False) == {
        "id": [0, 1, 0, 1, 4, 4, None],
        "time_of": [1, 2, 1, 2, 3, 3, None],
        "time_since": [0, 0, 5, 3, 0, 2, None],
    }


@apply_params
@pytest.mark.parametrize("include_self", [True, False])
def test_no_masked_taxa(apply: typing.Callable, include_self: bool):
    df_pl = _make_tree()
    res = (
        alifestd_mark_nearest_mask_mrca_polars(
            apply(df_pl), pl.lit(False), include_self=include_self
        )
        .lazy()
        .collect()
    )
    assert res.schema == {
        **df_pl.schema,
        "nearest_mask_mrca_id": pl.Int64,
        "nearest_mask_mrca_time_of": pl.Int64,
        "nearest_mask_mrca_time_since": pl.Int64,
    }
    for suffix in "id", "time_of", "time_since":
        assert res[f"nearest_mask_mrca_{suffix}"].is_null().all()


def test_all_masked():
    df_pl = _make_tree()
    res = _mark(df_pl, list(range(7)))
    assert res["id"] == list(range(7))
    assert res["time_since"] == [0] * 7

    # each taxon's parent has it or a sibling as another masked taxon
    res = _mark(df_pl, list(range(7)), include_self=False)
    assert res["id"] == [0, 1, 0, 1, 4, 4, 4]


def test_multiple_roots():
    # trees 0 -- 1 and 2 -- 3, only the first with a masked taxon
    df_pl = pl.DataFrame(
        {
            "id": range(4),
            "ancestor_id": [0, 0, 2, 2],
            "origin_time": [0, 1, 0, 1],
        },
    )
    assert _mark(df_pl, [1])["id"] == [0, 1, None, None]
    assert _mark(df_pl, [1, 3], include_self=False)["id"] == [0, None, 2, None]


def test_singleton():
    df_pl = pl.DataFrame({"id": [0], "ancestor_id": [0], "origin_time": [7]})
    assert _mark(df_pl, [0]) == {"id": [0], "time_of": [7], "time_since": [0]}
    assert _mark(df_pl, [0], include_self=False)["id"] == [None]
    assert _mark(df_pl, [])["id"] == [None]


def test_ancestor_list():
    df_pl = _make_tree()
    res = alifestd_mark_nearest_mask_mrca_polars(
        df_pl.with_columns(
            ancestor_list=pl.Series(
                ["[none]", "[0]", "[0]", "[1]", "[1]", "[4]", "[4]"]
            ),
        ).drop("ancestor_id"),
        "is_extant",
    )
    assert res["nearest_mask_mrca_id"].to_list() == [0, 1, 2, 1, 4, 4, 6]


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64, pl.UInt16])
def test_origin_time_dtype(dtype: type):
    df_pl = _make_tree().with_columns(pl.col("origin_time").cast(dtype))
    res = alifestd_mark_nearest_mask_mrca_polars(df_pl, "is_extant")
    assert res["nearest_mask_mrca_time_of"].dtype == dtype
    assert res["nearest_mask_mrca_time_since"].dtype == dtype
    assert res["nearest_mask_mrca_time_since"].to_list() == [
        0,
        0,
        0,
        3,
        0,
        2,
        0,
    ]


def test_datetime_origin_time():
    epoch = datetime.datetime(2020, 1, 1)
    df_pl = _make_tree().with_columns(
        origin_time=epoch + pl.duration(days="origin_time"),
    )
    res = alifestd_mark_nearest_mask_mrca_polars(df_pl, "is_extant")
    assert res["nearest_mask_mrca_time_of"].to_list() == [
        epoch + datetime.timedelta(days=days) for days in [1, 2, 6, 2, 3, 3, 6]
    ]
    assert res["nearest_mask_mrca_time_since"].to_list() == [
        datetime.timedelta(days=days) for days in [0, 0, 0, 3, 0, 2, 0]
    ]


def test_id_dtype():
    df_pl = _make_tree().with_columns(
        pl.col("id", "ancestor_id").cast(pl.UInt8)
    )
    res = alifestd_mark_nearest_mask_mrca_polars(
        df_pl, pl.col("id") == 6, include_self=False
    )
    assert res["nearest_mask_mrca_id"].dtype == pl.UInt8
    assert res["nearest_mask_mrca_id"].to_list() == [0, 1, 0, 1, 4, 4, None]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("include_self", [True, False])
def test_matches_brute_force(seed: int, include_self: bool):
    df_pl = _make_random_tree(seed)
    res = alifestd_mark_nearest_mask_mrca_polars(
        df_pl, "mask", include_self=include_self
    )
    expected_ids = _expected_mrca_ids(df_pl, include_self)
    assert res["nearest_mask_mrca_id"].to_list() == expected_ids

    origin_times = df_pl["origin_time"].to_list()
    expected_times_of = [
        None if id_ is None else origin_times[id_] for id_ in expected_ids
    ]
    assert res["nearest_mask_mrca_time_of"].to_list() == expected_times_of
    assert res["nearest_mask_mrca_time_since"].to_list() == [
        None if time_of is None else origin_time - time_of
        for origin_time, time_of in zip(origin_times, expected_times_of)
    ]


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("include_self", [True, False])
def test_matches_pandas(seed: int, include_self: bool):
    df_pl = _make_random_tree(seed)
    res = alifestd_mark_nearest_mask_mrca_polars(
        df_pl, "mask", include_self=include_self
    )
    res_pd = alifestd_mark_nearest_mask_mrca_asexual(
        df_pl.to_pandas(), "mask", include_self=include_self
    )
    for suffix in "id", "time_of", "time_since":
        column = f"nearest_mask_mrca_{suffix}"
        expected = pl.Series(res_pd[column], nan_to_null=True)
        assert res[column].to_list() == expected.to_list()


def test_persistence_elite_tiebreak():
    df_pl = alifestd_mark_nearest_mask_mrca_polars(
        _make_tree(), "is_extant", mark_as="extant_mrca"
    )
    kwargs = dict(
        candidate_mask="is_candidate",
        extant_mask="is_extant",
        criterion_cherry=pl.lit(0),
        mark_as="is_persistent",
    )

    # extant leaf X ties between candidates A and B via root s, taking A
    # by lowest id, alongside B as closest to extant leaf R
    res = alifestd_mask_persistence_elite_polars(df_pl, **kwargs)
    assert res["is_persistent"].arg_true().to_list() == [3, 5]

    # ... but B is more closely related to an extant taxon, so takes the
    # tie: one persisting lineage, one mark
    res = alifestd_mask_persistence_elite_polars(
        df_pl,
        criterion_tiebreak=pl.struct("extant_mrca_time_since", "id"),
        **kwargs,
    )
    assert res["is_persistent"].arg_true().to_list() == [5]


def test_null_mask_raises():
    with pytest.raises(NotImplementedError):
        alifestd_mark_nearest_mask_mrca_polars(
            _make_tree(), pl.when(pl.col("id") > 0).then(True)
        )


def test_missing_column_raises():
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        alifestd_mark_nearest_mask_mrca_polars(_make_tree(), "missing")
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        alifestd_mark_nearest_mask_mrca_polars(
            _make_tree().drop("origin_time"), "is_extant"
        )


@pytest.mark.parametrize(
    "df_pl",
    [
        pytest.param(
            pl.DataFrame(
                {
                    "id": [3, 13, 23],
                    "ancestor_id": [3, 3, 3],
                    "origin_time": [0, 1, 1],
                }
            ),
            id="noncontiguous",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "id": [0, 1, 2],
                    "ancestor_id": [1, 1, 1],
                    "origin_time": [1, 0, 1],
                }
            ),
            id="unsorted",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "id": [0, 1, 2],
                    "ancestor_list": ["[none]", "[none]", "[0, 1]"],
                    "origin_time": [0, 0, 1],
                }
            ),
            id="sexual",
        ),
    ],
)
def test_not_working_format_raises(df_pl: pl.DataFrame):
    with pytest.raises(NotImplementedError):
        alifestd_mark_nearest_mask_mrca_polars(df_pl, pl.lit(True))
