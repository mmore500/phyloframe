import typing

import numpy as np
import polars as pl
import pytest

from phyloframe.legacy import (
    alifestd_mask_persistence_elite_polars,
    alifestd_mask_persistence_thresh_polars,
    alifestd_prune_extinct_lineages_polars,
)

apply_params = pytest.mark.parametrize(
    "apply",
    [
        pytest.param(lambda x: x, id="DataFrame"),
        pytest.param(lambda x: x.lazy(), id="LazyFrame"),
    ],
)


def _make_tree() -> pl.DataFrame:
    #        0
    #     1     2
    #    3 4   5 6
    #   7 8
    return pl.DataFrame(
        {
            "id": range(9),
            "ancestor_id": [0, 0, 0, 1, 1, 2, 2, 3, 3],
            "origin_time": [0, 1, 1, 2, 3, 3, 9, 9, 4],
            "is_leaf": [False] * 4 + [True] * 5,
        },
    )


def _make_random_tree(seed: int, n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ancestor_ids = np.concatenate([[0], rng.integers(0, np.arange(1, n))])
    ancestor_ids[n // 2] = n // 2  # second root
    origin_times = np.zeros(n)
    for id_, ancestor_id in enumerate(ancestor_ids):
        origin_times[id_] = origin_times[ancestor_id] + rng.integers(3)
    return pl.DataFrame(
        {
            "id": range(n),
            "ancestor_id": ancestor_ids,
            "origin_time": origin_times,
            "is_extant": rng.random(n) < 0.1,
            "is_candidate": rng.random(n) < 0.5,
        },
    )


def _mark(
    phylogeny_df: pl.DataFrame,
    candidate_ids: typing.List[int],
    extant_ids: typing.List[int],
    **kwargs,
) -> typing.List[int]:
    """Ids of taxa marked, with masks given as lists of ids."""
    res = alifestd_mask_persistence_thresh_polars(
        phylogeny_df,
        candidate_mask=pl.col("id").is_in(candidate_ids),
        extant_mask=pl.col("id").is_in(extant_ids),
        mark_as="m",
        **kwargs,
    )
    return res["m"].arg_true().to_list()


@apply_params
def test_empty(apply: typing.Callable):
    df_pl = apply(_make_tree().clear())
    res = (
        alifestd_mask_persistence_thresh_polars(
            df_pl, candidate_mask="is_leaf", extant_mask="is_leaf", thresh=0
        )
        .lazy()
        .collect()
    )
    assert res.is_empty()
    assert "alifestd_mask_persistence_thresh_polars" in res.columns


@apply_params
def test_simple(apply: typing.Callable):
    df_pl = _make_tree()
    res = (
        alifestd_mask_persistence_thresh_polars(
            apply(df_pl),
            candidate_mask=pl.col("is_leaf")
            & pl.col("origin_time").is_between(3, 4),
            extant_mask=pl.col("is_leaf") & (pl.col("origin_time") > 8),
            thresh=2,
            mark_as="m",
        )
        .lazy()
        .collect()
    )
    # leaves 4, 5, and 8 each diverged from the lineage of leaf 6 or 7 two
    # time units before their own origin times
    assert res["m"].arg_true().to_list() == [4, 5, 8]
    assert res.drop("m").equals(df_pl)


@pytest.mark.parametrize(
    "thresh, expected",
    [
        (0, [0, 1, 2, 3, 6, 7]),  # leaves 6 and 7, and their ancestors
        (1.5, [0, 1, 2, 3, 6, 7]),
        (2, [0, 1, 2, 3, 4, 5, 6, 7, 8]),  # inclusive
    ],
)
def test_thresh(thresh: float, expected: list):
    assert _mark(_make_tree(), range(9), [6, 7], thresh=thresh) == expected


def test_criterion():
    df_pl = _make_tree().with_columns(
        depth=pl.Series([0, 1, 1, 2, 2, 2, 2, 3, 3]),
    )
    for criterion in "depth", pl.col("depth"), pl.col("origin_time") / 2:
        res = _mark(df_pl, range(9), [6, 7], thresh=1, criterion=criterion)
        assert res == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    # leaf 5 is four time units, but one edge, from the lineage of leaf 6
    df_pl = df_pl.with_columns(origin_time=pl.col("origin_time") * 2)
    assert _mark(df_pl, [5], [6], thresh=1) == []
    assert _mark(df_pl, [5], [6], thresh=1, criterion="depth") == [5]


def test_mask_column_names():
    df_pl = _make_tree().with_columns(
        is_candidate=pl.col("id").is_in([4, 5, 8]),
        is_extant=pl.col("id").is_in([6, 7]),
    )
    res = alifestd_mask_persistence_thresh_polars(
        df_pl, candidate_mask="is_candidate", extant_mask="is_extant", thresh=2
    )
    col = "alifestd_mask_persistence_thresh_polars"
    assert res[col].arg_true().to_list() == [4, 5, 8]


def test_inner_node_extant():
    # leaf 8 descends from extant node 3, two time units later
    assert _mark(_make_tree(), [4, 8], [3], thresh=0) == []
    assert _mark(_make_tree(), [4, 8], [3], thresh=2) == [4, 8]


@pytest.mark.parametrize(
    "candidate_ids, extant_ids", [([], [6, 7]), ([4, 5, 8], [])]
)
def test_no_extant_or_no_candidates(candidate_ids: list, extant_ids: list):
    assert _mark(_make_tree(), candidate_ids, extant_ids, thresh=9) == []


def test_multiple_roots():
    df_pl = pl.DataFrame(
        {
            "id": range(6),
            "ancestor_id": [0, 1, 0, 0, 1, 1],
            "origin_time": [0, 0, 1, 2, 1, 2],
        },
    )
    assert _mark(df_pl, [2, 3], [5], thresh=9) == []  # no extant in tree
    assert _mark(df_pl, range(6), [3, 5], thresh=0) == [0, 1, 3, 5]


def test_datetime_origin_time():
    df_pl = _make_tree().with_columns(
        origin_time=pl.datetime(2020, 1, 1)
        + pl.duration(days=pl.col("origin_time")),
    )
    kwargs = dict(thresh=pl.duration(days=2))
    assert _mark(df_pl, [4, 5, 8], [6, 7], **kwargs) == [4, 5, 8]
    kwargs = dict(thresh=pl.duration(days=1))
    assert _mark(df_pl, [4, 5, 8], [6, 7], **kwargs) == []


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("thresh", [0, 1, 3])
def test_marks_by_distance_from_extant_lineages(thresh: int, seed: int):
    df_pl = _make_random_tree(seed)
    ancestor_ids = df_pl["ancestor_id"].to_list()
    origin_times = df_pl["origin_time"].to_list()

    has_extant_descendant = df_pl["is_extant"].to_list()
    for id_ in reversed(range(len(df_pl))):
        has_extant_descendant[ancestor_ids[id_]] |= has_extant_descendant[id_]

    expected = []
    for candidate_id in df_pl["is_candidate"].arg_true():
        id_ = candidate_id
        while not has_extant_descendant[id_] and ancestor_ids[id_] != id_:
            id_ = ancestor_ids[id_]
        distance = origin_times[candidate_id] - origin_times[id_]
        if has_extant_descendant[id_] and distance <= thresh:
            expected.append(candidate_id)

    res = alifestd_mask_persistence_thresh_polars(
        df_pl,
        candidate_mask="is_candidate",
        extant_mask="is_extant",
        thresh=thresh,
        mark_as="m",
    )
    assert res["m"].arg_true().to_list() == expected
    assert 0 < len(expected) < df_pl["is_candidate"].sum()


@pytest.mark.parametrize("seed", range(5))
def test_thresh_zero_marks_lineages_kept_by_prune(seed: int):
    df_pl = _make_random_tree(seed)
    res = alifestd_mask_persistence_thresh_polars(
        df_pl,
        candidate_mask=pl.lit(True),
        extant_mask="is_extant",
        thresh=0,
        criterion="id",  # increases along every branch
        mark_as="m",
    )
    pruned = alifestd_prune_extinct_lineages_polars(
        df_pl, criterion="is_extant"
    )
    assert res.filter("m")["origin_time"].equals(pruned["origin_time"])


@pytest.mark.parametrize("seed", range(5))
def test_marks_elite_within_thresh(seed: int):
    # each extant taxon's closest candidate is as near to its lineage as any
    df_pl = _make_random_tree(seed)
    kwargs = dict(candidate_mask="is_candidate", extant_mask="is_extant")
    elite = alifestd_mask_persistence_elite_polars(
        df_pl, criterion_trunk=pl.lit(0), mark_as="elite", **kwargs
    )
    for thresh in 0, 1, 3:
        res = alifestd_mask_persistence_thresh_polars(
            elite, thresh=thresh, mark_as="m", **kwargs
        )
        if res["m"].any():
            assert (res["elite"] & res["m"]).any()


def test_prune_extinct_lineages():
    res = alifestd_mask_persistence_thresh_polars(
        _make_tree(),
        candidate_mask=pl.col("id").is_in([4, 5, 8]),
        extant_mask=pl.col("id") == 6,
        thresh=2,
        mark_as="is_persistent",
    ).pipe(alifestd_prune_extinct_lineages_polars, criterion="is_persistent")
    assert res["id"].to_list() == [0, 2, 5]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(candidate_mask=pl.when(pl.col("id") > 0).then(True)),
        dict(extant_mask=pl.when(pl.col("id") > 0).then(True)),
        dict(criterion=pl.when(pl.col("id") > 0).then(pl.col("id"))),
    ],
)
def test_null_raises(kwargs: dict):
    kwargs = dict(candidate_mask="is_leaf", extant_mask="is_leaf") | kwargs
    with pytest.raises(NotImplementedError):
        alifestd_mask_persistence_thresh_polars(
            _make_tree(), thresh=0, **kwargs
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(candidate_mask="missing"),
        dict(extant_mask="missing"),
        dict(criterion="missing"),
    ],
)
def test_missing_column_raises(kwargs: dict):
    kwargs = dict(candidate_mask="is_leaf", extant_mask="is_leaf") | kwargs
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        alifestd_mask_persistence_thresh_polars(
            _make_tree(), thresh=0, **kwargs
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
    ],
)
def test_not_working_format_raises(df_pl: pl.DataFrame):
    with pytest.raises(NotImplementedError):
        alifestd_mask_persistence_thresh_polars(
            df_pl,
            candidate_mask=pl.lit(True),
            extant_mask=pl.lit(True),
            thresh=0,
        )
