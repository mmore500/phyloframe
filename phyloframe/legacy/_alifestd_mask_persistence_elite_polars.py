import argparse
import functools
import logging
import os
import typing

import joinem
from joinem._dataframe_cli import _add_parser_base, _run_dataframe_cli
import numpy as np
import polars as pl
import polars.selectors as cs

from .._auxlib._begin_prod_logging import begin_prod_logging
from .._auxlib._cmp import cmp
from .._auxlib._cmp_lex import cmp_lex
from .._auxlib._format_cli_description import format_cli_description
from .._auxlib._get_phyloframe_version import get_phyloframe_version
from .._auxlib._jit import jit
from .._auxlib._log_context_duration import log_context_duration
from .._auxlib._reversed_enumerate import reversed_enumerate_jit
from ._alifestd_has_contiguous_ids_polars import (
    alifestd_has_contiguous_ids_polars,
)
from ._alifestd_is_chronologically_ordered_polars import (
    alifestd_is_chronologically_ordered_polars,
)
from ._alifestd_is_topologically_sorted_polars import (
    alifestd_is_topologically_sorted_polars,
)
from ._alifestd_mark_node_depth_polars import alifestd_mark_node_depth_polars
from ._alifestd_try_add_ancestor_id_col_polars import (
    alifestd_try_add_ancestor_id_col_polars,
)


@jit(nopython=True)
def _compare_mrcas(
    first: int,
    second: int,
    mrca_values: typing.Tuple[np.ndarray, np.ndarray],
) -> int:
    """Implementation detail for `_alifestd_mask_persistence_elite_fast_path`.

    Returns -1, 0, or 1 if node `first` is a better mrca than, as good as,
    or worse than node `second`, comparing fields of their distances in
    order, then their tiebreak ranks. Node -1 is better than any other, and
    node n worse.
    """
    distances, tiebreak_ranks = mrca_values
    if first == second:  # same node
        return 0
    elif first == -1 or second == len(distances):  # sentinel: better
        return -1
    elif second == -1 or first == len(distances):  # sentinel: worse
        return 1
    else:  # first distance field differing, else tiebreak rank
        return cmp_lex(distances[first], distances[second]) or cmp(
            tiebreak_ranks[first], tiebreak_ranks[second]
        )


@jit(nopython=True)
def _sweep_up_clade_mrcas(
    ancestor_ids: np.ndarray,
    candidate_mask: np.ndarray,
    extant_mask: np.ndarray,
    # ranked by cherry, then tiebreak, criterion values, so that the
    # best-ranked candidate in a clade is the closest via its root...
    candidate_ranks_cherry: np.ndarray,
    cherry_values: np.ndarray,
    # largest trunk values less node's, i.e., trunk distance to node from
    # any extant taxon below (offset by shared constant RE signedness)...
    trunk_distances: np.ndarray,
    tiebreak_ranks: np.ndarray,
) -> typing.Tuple[
    np.ndarray, typing.Tuple[np.ndarray, np.ndarray], np.ndarray
]:
    """Implementation detail for `_alifestd_mask_persistence_elite_fast_path`.

    Finds the best-ranked candidate persisting ancestor in each node's
    clade, and whether each node is the best (least distance to a candidate)
    mrca so far for any extant taxon in its clade.

    Returns, for each node:

    - whether its clade contains any persisting ancestor candidates;
    - distance via the node to its clade's best-ranked persisting ancestor
      candidate, and that candidate's tiebreak rank, as a pair of arrays;
      and
    - the rank of its clade's best-ranked candidate persisting ancestor if
      the node is such a best mrca, or else n (sentinel value).
    """
    n = len(ancestor_ids)
    # n is sentinel, for non-candidates
    candidate_ranks = np.where(candidate_mask, candidate_ranks_cherry, n)

    mrca_distances = trunk_distances + cherry_values
    mrca_tiebreak_ranks = tiebreak_ranks.copy()
    mrca_values = (mrca_distances, mrca_tiebreak_ranks)  # compared in order
    best_candidate_ranks = np.full(n, n)  # sentinels

    clade_candidate_ids = np.arange(n)  # best-ranked taxon in clade
    clade_mrca_ids = np.full(n, -1)  # sentinels, if no extant taxa

    # work from leaves to root
    for id_, ancestor_id in reversed_enumerate_jit(ancestor_ids):
        candidate_id = clade_candidate_ids[id_]
        has_candidate = candidate_mask[candidate_id]
        mrca_id = id_ if has_candidate else n  # n is sentinel

        if has_candidate:
            # node is mrca of extant taxon and candidate persisting ancestor
            mrca_distances[id_] = trunk_distances[id_] + (
                cherry_values[candidate_id] - cherry_values[id_]
            )
            mrca_tiebreak_ranks[id_] = tiebreak_ranks[candidate_id]

        if extant_mask[id_] or (
            _compare_mrcas(mrca_id, clade_mrca_ids[id_], mrca_values) <= 0
        ):
            # node is best mrca so far for itself or an extant taxon below
            clade_mrca_ids[id_] = mrca_id
            best_candidate_ranks[id_] = candidate_ranks[candidate_id]

        # each extant taxon in clade has a best mrca so far; to be better mrca
        # for any of them, an ancestor must match or beat the easiest of
        # these to beat (i.e., the worst), so only that mrca id is passed up
        clade_mrca_id = clade_mrca_ids[id_]
        ancestor_mrca_id = clade_mrca_ids[ancestor_id]
        if _compare_mrcas(clade_mrca_id, ancestor_mrca_id, mrca_values) == 1:
            # easier to beat than any passed up to ancestor so far
            clade_mrca_ids[ancestor_id] = clade_mrca_id

        # pass up best-ranked candidate persisting ancestor among clade
        candidate_rank = candidate_ranks[candidate_id]
        if candidate_rank < candidate_ranks[clade_candidate_ids[ancestor_id]]:
            clade_candidate_ids[ancestor_id] = candidate_id

    clade_has_candidate = candidate_mask[clade_candidate_ids]
    return clade_has_candidate, mrca_values, best_candidate_ranks


@jit(nopython=True)
def _sweep_down_best_candidate_ranks(
    ancestor_ids: np.ndarray,
    clade_has_candidate: np.ndarray,
    mrca_values: typing.Tuple[np.ndarray, np.ndarray],
    best_candidate_ranks: np.ndarray,
) -> np.ndarray:
    """Implementation detail for `_alifestd_mask_persistence_elite_fast_path`.

    Takes results of `_sweep_up_clade_mrcas` (i.e., nodes' mrca values and
    best candidate ranks), and decides which candidate persisting ancestors
    to mark.

    Nodes begin with the rank of their clade's best-ranked candidate, if the
    best mrca so far for an extant taxon, or else none. Working down from
    the root, a node takes its parent's rank instead if it has none, or if
    one of its ancestors is a better mrca to some other candidate persisting
    ancestor.

    Returns the rank reaching each node, or n (sentinel value) if none. A
    candidate is to be marked if the rank reaching it is its own.
    """
    n = len(ancestor_ids)
    mrca_ids = np.where(clade_has_candidate, np.arange(n), n)  # n is sentinel
    lineage_mrca_ids = mrca_ids.copy()  # best mrca along node's lineage
    best_candidate_ranks = best_candidate_ranks.copy()

    # work from root to leaves
    for id_, ancestor_id in enumerate(ancestor_ids):
        mrca_id = mrca_ids[id_]
        ancestor_mrca_id = lineage_mrca_ids[ancestor_id]

        has_better_ancestor = (
            _compare_mrcas(ancestor_mrca_id, mrca_id, mrca_values) == -1
        )
        if has_better_ancestor:
            lineage_mrca_ids[id_] = ancestor_mrca_id

        if has_better_ancestor or best_candidate_ranks[id_] == n:  # pass down
            best_candidate_ranks[id_] = best_candidate_ranks[ancestor_id]

    return best_candidate_ranks


@jit(nopython=True)
def _alifestd_mask_persistence_elite_fast_path(
    ancestor_ids: np.ndarray,
    candidate_mask: np.ndarray,
    extant_mask: np.ndarray,
    # ranked by cherry, then tiebreak, criterion values, so that the
    # best-ranked candidate in a clade is the closest via its root...
    candidate_ranks_cherry: np.ndarray,
    cherry_values: np.ndarray,
    # largest trunk values less node's, i.e., trunk distance to node from
    # any extant taxon below (offset by shared constant RE signedness)...
    trunk_distances: np.ndarray,
    tiebreak_ranks: np.ndarray,
) -> np.ndarray:
    """Implementation detail for `alifestd_mask_persistence_elite_polars`."""
    (
        clade_has_candidate,
        mrca_values,
        best_candidate_ranks,
    ) = _sweep_up_clade_mrcas(
        ancestor_ids=ancestor_ids,
        candidate_mask=candidate_mask,
        extant_mask=extant_mask,
        candidate_ranks_cherry=candidate_ranks_cherry,
        cherry_values=cherry_values,
        trunk_distances=trunk_distances,
        tiebreak_ranks=tiebreak_ranks,
    )
    best_candidate_ranks = _sweep_down_best_candidate_ranks(
        ancestor_ids=ancestor_ids,
        clade_has_candidate=clade_has_candidate,
        mrca_values=mrca_values,
        best_candidate_ranks=best_candidate_ranks,
    )
    is_best_candidate = candidate_ranks_cherry == best_candidate_ranks
    return candidate_mask & is_best_candidate


def _validate_values(selected: pl.DataFrame) -> None:
    """Implementation detail for `alifestd_mask_persistence_elite_polars`."""
    for name in "candidate_mask", "extant_mask":
        if selected[name].has_nulls():
            raise NotImplementedError(f"null {name} values not yet supported")

    is_finite = pl.all().is_finite().fill_null(False)
    for name in "criterion_cherry", "criterion_trunk", "criterion_tiebreak":
        fields = selected.select(name).unnest(cs.struct())  # column per field
        if not all(dtype.is_numeric() for dtype in fields.dtypes):
            raise NotImplementedError(
                f"non-numeric {name} values not yet supported",
            )
        if not all(fields.select(is_finite.all()).row(0)):
            raise NotImplementedError(
                f"null or non-finite {name} values not yet supported",
            )
        is_ordered = (
            alifestd_is_chronologically_ordered_polars(
                selected.select("id", "ancestor_id", origin_time=field),
            )
            for field in fields
        )
        if name != "criterion_tiebreak" and not all(is_ordered):
            raise NotImplementedError(
                f"{name} values decreasing from ancestor to descendant "
                "not yet supported",
            )


def alifestd_mask_persistence_elite_polars(
    phylogeny_df: pl.DataFrame,
    *,
    candidate_mask: typing.Union[str, pl.Expr],
    extant_mask: typing.Union[str, pl.Expr],
    criterion_cherry: typing.Union[str, pl.Expr] = pl.struct(
        "origin_time", "node_depth"
    ),
    criterion_trunk: typing.Union[str, pl.Expr] = pl.struct(
        "origin_time", "node_depth"
    ),
    mark_as: str = "alifestd_mask_persistence_elite_polars",
    criterion_tiebreak: typing.Union[str, pl.Expr] = pl.struct(
        pl.col("origin_time").max() - pl.col("origin_time"), "id"
    ),
) -> pl.DataFrame:
    r"""Mark persisting ancestors that are the closest relative ("elite"),
    among designated candidates, of at least one extant taxon.

    Useful to identify which earlier-sampled taxa (candidate persisting
    ancestors) have lineages that persist among later-sampled taxa (extant).
    Depending on available candidates, closest found relatives may not be
    direct ancestors of extant taxa (e.g., for a reconstructed tree with all
    taxa as leaves).

    Distance between an extant taxon and a candidate ancestor is measured
    via their most recent common ancestor (MRCA), as the trunk distance
    along the extant taxon's lineage back to the MRCA, plus the cherry
    distance from the MRCA out to the candidate ancestor:

        distance = (criterion_trunk[extant] - criterion_trunk[mrca])
                 + (criterion_cherry[candidate] - criterion_cherry[mrca])

    By default, distance is elapsed time, with edge count disambiguating
    candidates at the same elapsed time.

    If several candidates tie as an extant taxon's closest relative, the
    one with the lowest `criterion_tiebreak` value is marked. A taxon that
    is both extant and a candidate may qualify as its own closest relative.

    Parameters
    ----------
    phylogeny_df : polars.DataFrame or polars.LazyFrame
        The phylogeny as a dataframe in alife standard format.

        Must represent an asexual phylogeny with contiguous,
        topologically sorted ids.
    candidate_mask : str or polars.Expr
        Column name or boolean expression marking taxa eligible to be
        marked as closest relatives, e.g., leaves within an earlier time
        window. May include inner nodes. Null values are not supported.
    extant_mask : str or polars.Expr
        Column name or boolean expression marking taxa whose closest
        relatives are sought, e.g., leaves after a time threshold. May
        include inner nodes. Null values are not supported.
    criterion_cherry : str or polars.Expr, default pl.struct("origin_time", "node_depth")
        Column name or expression used to measure cherry distance, from
        MRCA to candidate, e.g., "origin_time" for elapsed time or
        "node_depth" for number of edges. Values must be numeric and
        finite, and must not decrease from ancestor to descendant.

        If a struct, distances are compared by its first field, with ties
        broken by its next field, and so on, with requirements applying to
        each field.

        Pass a constant, e.g., `pl.lit(0)`, to ignore cherry distance;
        see Notes.
    criterion_trunk : str or polars.Expr, default pl.struct("origin_time", "node_depth")
        Column name or expression used to measure trunk distance, from MRCA
        to extant taxon, as for `criterion_cherry`. If both are structs,
        trunk and cherry distances are added field by field: first field to
        first field, and so on.

        Pass a constant, e.g., `pl.lit(0)`, to ignore trunk distance.
    mark_as : str, default "alifestd_mask_persistence_elite_polars"
        Column name for the boolean mask.
    criterion_tiebreak : str or polars.Expr, default pl.struct(pl.col("origin_time").max() - pl.col("origin_time"), "id")
        Column name or expression used to choose among candidates tied as
        an extant taxon's closest, taking the candidate with the lowest
        value. Values must be numeric and finite. If a struct, fields are
        compared lexicographically. Candidates still tied by
        `criterion_tiebreak` value are all marked.

        By default, takes the latest tied candidate by "origin_time", or
        the one with the lowest id (i.e., earliest ancestor) among equally
        late candidates, so that each extant taxon marks at most one
        candidate.

        Pass a constant, e.g., `pl.lit(0)`, to mark all tied candidates.

        To account for ties among candidates equally distant from an
        extant taxon, a tiebreak taking the candidate most closely related
        to any extant taxon is recommended (see Examples).

    Raises
    ------
    NotImplementedError
        If `phylogeny_df` has no "ancestor_id" column, if ids are
        non-contiguous or not topologically sorted, if `extant_mask` or
        `candidate_mask` has null values, if criterion values are null,
        non-numeric, or non-finite, or if `criterion_cherry` or
        `criterion_trunk` values decrease from ancestor to descendant (see
        `alifestd_coerce_chronological_consistency_polars`).

    Returns
    -------
    polars.DataFrame
        The phylogeny with an added boolean mask column, a subset of
        `candidate_mask`.

    See Also
    --------
    alifestd_find_pair_distance_polars :
        Calculates distance between a single pair of taxa.
    alifestd_mark_lineage_cummax_polars, alifestd_mark_lineage_ffill_polars :
        Ingredients for recommended tiebreak recipe, see Examples.
    alifestd_mark_sample_tips_lineage_polars :
        Marks leaves closest to the lineage of a single target leaf.
    alifestd_mask_persistence_threshabs_polars :
        Marks all candidates within a threshold distance of an extant
        taxon's lineage. Masks may be combined, e.g., via `&` operator.
    alifestd_prune_extinct_lineages_polars :
        Drops taxa without marked descendants, e.g., pass `mark_as` column
        as `criterion` to keep only lineages of marked candidates.

    Notes
    -----
    Which persisting ancestor candidates are chosen depends on how trunk and
    cherry distances are counted:

    - to choose by patristic distance: count both (default), in elapsed
      time as in `alifestd_find_pair_distance_polars`;
    - to choose only by distance to most recent common ancestor: pass
      `criterion_cherry=pl.lit(0)`, so that all candidates sharing an extant
      taxon's most recent common ancestor with any candidate tie, and are
      chosen among by `criterion_tiebreak`; and
    - to choose only by divergence from extant taxon's lineage (i.e.,
      non-shared ancestry): pass `criterion_trunk=pl.lit(0)`.

    Column "node_depth" is calculated if not present in `phylogeny_df`; see
    `alifestd_mark_node_depth_polars`.

    Marking generalizes the persistence filter of the MODES toolbox, which
    keeps taxa at one time point with descendants a filter length later
    (Dolson et al., 2019), to support reconstructed or otherwise incomplete
    ancestry trees.

    References
    ----------
    Dolson EL, Vostinar AE, Wiser MJ, and Ofria C. The MODES toolbox:
        measurements of open-ended dynamics in evolving systems. Artificial
        Life 2019, 25(1):50-73 (https://doi.org/10.1162/artl_a_00280)

    Examples
    --------
    Take phylogeny `df` in working format. To mark leaves from times 40 to
    60 with lineages that persist among leaves after time 100:

    >>> is_leaf = pl.col("is_leaf")
    >>> origin_time = pl.col("origin_time")
    >>> candidate_mask = is_leaf & origin_time.is_between(40, 60)
    >>> extant_mask = is_leaf & (origin_time > 100)
    >>> persistence_df = alifestd_mark_leaves_polars(df).pipe(
    ...     alifestd_mask_persistence_elite_polars,
    ...     candidate_mask=candidate_mask,
    ...     extant_mask=extant_mask,
    ...     mark_as="is_persistent",
    ... )

    To then drop all but these leaves' lineages:

    >>> persistence_df = alifestd_prune_extinct_lineages_polars(
    ...     persistence_df, criterion="is_persistent"
    ... )

    To instead mark by most recent common ancestor, ignoring cherry
    branch lengths:

    >>> persistence_df = alifestd_mark_leaves_polars(df).pipe(
    ...     alifestd_mask_persistence_elite_polars,
    ...     candidate_mask=candidate_mask,
    ...     extant_mask=extant_mask,
    ...     criterion_cherry=pl.lit(0),
    ...     mark_as="is_persistent",
    ... )

    To account for ties among candidates equally distant from an extant
    taxon, it is recommended to break ties in favor of the candidate most
    closely related to any extant taxon. For example, by elapsed time, in

              s
             / \
            q   X
           / \
          /   r
         /   / \
        A   B   R

    with candidates A and B and extant taxa X and R, candidates A and B
    are equivalent matches for X, equally distant via root s. By default,
    X marks A (by lowest id), in addition to B, marked by R. Taking B for
    X instead, as its ancestor r is the latest with an extant taxon in its
    clade, marks only B, a closest match for both X and R.

    First, find the origin time and node depth of each taxon's nearest
    ancestor (self included) with an extant taxon in its clade:

    >>> has_extant = pl.col("clade_has_extant")
    >>> extant_mrca_df = (
    ...     alifestd_mark_leaves_polars(df)
    ...     .pipe(alifestd_mark_node_depth_polars)
    ...     .pipe(
    ...         alifestd_mark_lineage_cummax_polars,
    ...         extant_mask,
    ...         reverse=True,
    ...         mark_as="clade_has_extant",
    ...     )
    ...     .pipe(
    ...         alifestd_mark_lineage_ffill_polars,
    ...         pl.when(has_extant).then(origin_time),
    ...         mark_as="extant_mrca_time_of",
    ...     )
    ...     .pipe(
    ...         alifestd_mark_lineage_ffill_polars,
    ...         pl.when(has_extant).then(pl.col("node_depth")),
    ...         mark_as="extant_mrca_node_depth",
    ...     )
    ... )

    Then, take the tied candidate where that ancestor is latest, or
    deepest among those at the same origin time:

    >>> persistence_df = alifestd_mask_persistence_elite_polars(
    ...     extant_mrca_df,
    ...     candidate_mask=candidate_mask,
    ...     extant_mask=extant_mask,
    ...     criterion_cherry="origin_time",
    ...     criterion_tiebreak=pl.struct(
    ...         -pl.col("extant_mrca_time_of"),
    ...         -pl.col("extant_mrca_node_depth"),
    ...         "id",
    ...     ),
    ...     mark_as="is_persistent",
    ... )

    Cherry distance here is elapsed time alone, as by default it also
    counts edges ("node_depth"), settling such ties before
    `criterion_tiebreak` applies (e.g., X taking A, by fewer edges). Trunk
    distance still counts edges, as otherwise an extant taxon ties between
    most recent common ancestors at the same origin time (e.g., R between
    its sister B and A, if r originates with q).

    Fill null `extant_mrca_time_of` and `extant_mrca_node_depth` values,
    as occur in trees with no extant taxon, before use (e.g., via
    `fill_null`).

    Candidates may include inner nodes. To mark the latest ancestor before
    time 50 of each leaf after time 100, take all taxa before time 50 as
    candidates:

    >>> persistence_df = alifestd_mark_leaves_polars(df).pipe(
    ...     alifestd_mask_persistence_elite_polars,
    ...     candidate_mask=origin_time < 50,
    ...     extant_mask=extant_mask,
    ...     mark_as="is_persistent",
    ... )

    Each such ancestor is closer than its own ancestors and its other
    descendants, by fewer edges where any are at the same time.
    """
    phylogeny_df = alifestd_try_add_ancestor_id_col_polars(phylogeny_df)
    schema_names = phylogeny_df.lazy().collect_schema().names()
    if "ancestor_id" not in schema_names:
        raise NotImplementedError(
            "alifestd_mask_persistence_elite_polars only supports asexual phylogenies.",
        )
    if phylogeny_df.lazy().limit(1).collect().is_empty():
        return phylogeny_df.with_columns(
            pl.lit(False, dtype=pl.Boolean).alias(mark_as),
        )
    if not alifestd_has_contiguous_ids_polars(phylogeny_df):
        raise NotImplementedError("non-contiguous ids not supported")
    if not alifestd_is_topologically_sorted_polars(phylogeny_df):
        raise NotImplementedError(
            "non-topologically-sorted data not supported",
        )

    selected = phylogeny_df
    if "node_depth" not in schema_names:
        selected = alifestd_mark_node_depth_polars(selected)

    candidate_rank_cherry = pl.struct(
        cherry=criterion_cherry, tiebreak=criterion_tiebreak
    ).rank("dense")
    tiebreak_rank = pl.struct(tiebreak=criterion_tiebreak).rank("dense")
    selected = (
        selected.lazy()
        .select(
            "id",
            "ancestor_id",
            candidate_mask=candidate_mask,
            extant_mask=extant_mask,
            candidate_rank_cherry=(candidate_rank_cherry - 1).cast(pl.Int64),
            tiebreak_rank=tiebreak_rank,
            criterion_cherry=criterion_cherry,
            criterion_trunk=criterion_trunk,
            criterion_tiebreak=criterion_tiebreak,
        )
        .with_columns(pl.col("candidate_mask", "extant_mask").cast(pl.Boolean))
        .select(pl.all().to_physical())  # e.g., datetimes as integers
        .collect()
    )
    _validate_values(selected)

    # rows: taxa, columns: criterion struct fields
    cherry_values, trunk_values = (
        values.to_numpy().reshape(len(selected), -1)
        for values in selected.select("criterion_cherry", "criterion_trunk")
    )
    # zero pad cherry and trunk fields to equal width
    num_fields = max(cherry_values.shape[1], trunk_values.shape[1])
    cherry_values, trunk_values = (
        np.pad(v, [(0, 0), (0, num_fields - v.shape[1])])
        for v in (cherry_values, trunk_values)
    )

    result = _alifestd_mask_persistence_elite_fast_path(
        ancestor_ids=selected["ancestor_id"].to_numpy(),
        candidate_mask=selected["candidate_mask"].to_numpy(),
        extant_mask=selected["extant_mask"].to_numpy(),
        candidate_ranks_cherry=selected["candidate_rank_cherry"].to_numpy(),
        cherry_values=cherry_values,
        trunk_distances=trunk_values.max(axis=0) - trunk_values,
        # as rank, to avoid casting
        tiebreak_ranks=selected["tiebreak_rank"].to_numpy(),
    )
    return phylogeny_df.with_columns(**{mark_as: result})


_raw_description = f"""\
{os.path.basename(__file__)} | \
(phyloframe v{get_phyloframe_version()}/joinem v{joinem.__version__})

Mark persisting ancestors that are the closest relative ("elite"), among
designated candidates, of at least one extant taxon.

Useful to identify which earlier-sampled taxa (candidates) have lineages
that persist among later-sampled taxa (extant).

Data is assumed to be in alife standard format.
Only supports asexual phylogenies.

Additional Notes
================
- Requires contiguous, topologically sorted ids.

- Mask and criterion arguments are evaluated as Python expressions, with
polars available as `pl`, e.g.,
`--extant-mask 'pl.col("is_leaf") & (pl.col("origin_time") > 100)'`.
Column names must be quoted, e.g., `--criterion-trunk '"node_depth"'`.

- Uses `--criterion-cherry` and `--criterion-trunk` to measure distance
from the most recent common ancestor of an extant taxon and a candidate out
to the candidate (cherry) and to the extant taxon (trunk). By default,
compares elapsed time by 'origin_time', then number of edges by
'node_depth', which is calculated if not present.

- Pass `--criterion-cherry 'pl.lit(0)'` to mark candidates by most recent
common ancestor, whatever their own branch lengths, or
`--criterion-trunk 'pl.lit(0)'` to mark candidates by how far they sit from
an extant taxon's lineage.

- Among candidates tied as an extant taxon's closest, the one with the
lowest `--criterion-tiebreak` value is marked (default: latest
'origin_time', then lowest 'id'). Pass `--criterion-tiebreak 'pl.lit(0)'`
to mark all tied candidates.

- Use `--eager-read` if modifying data file inplace.

- This CLI entrypoint is experimental and may be subject to change.

See Also
========
phyloframe.legacy._alifestd_mark_leaves_polars :
    Adds `is_leaf` column, e.g., to define mask columns.

phyloframe.legacy._alifestd_mask_persistence_threshabs_polars :
    Marks all candidates within a threshold distance of an extant taxon's
    lineage.

phyloframe.legacy._alifestd_prune_extinct_lineages_polars :
    Drops taxa without marked descendants, e.g., pass `--mark-as` column as
    `--criterion` to keep only lineages of marked candidates.
"""


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        add_help=False,
        allow_abbrev=False,
        description=format_cli_description(_raw_description),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser = _add_parser_base(
        parser=parser,
        dfcli_module="phyloframe.legacy._alifestd_mask_persistence_elite_polars",
        dfcli_version=get_phyloframe_version(),
    )
    parser.add_argument(
        "--candidate-mask",
        required=True,
        type=str,
        help=(
            "Python expression evaluating to a column name or boolean polars "
            "expression marking taxa eligible to be marked as closest "
            "relatives, e.g., leaves within an earlier time window, with "
            "polars available as `pl`."
        ),
    )
    parser.add_argument(
        "--extant-mask",
        required=True,
        type=str,
        help=(
            "Python expression evaluating to a column name or boolean polars "
            "expression marking taxa whose closest relatives are sought, "
            "e.g., leaves after a time threshold, with polars available as "
            "`pl`."
        ),
    )
    parser.add_argument(
        "--criterion-cherry",
        default='pl.struct("origin_time", "node_depth")',
        type=str,
        help=(
            "Python expression evaluating to a column name or polars "
            "expression used to measure distance from MRCA to candidate, "
            "with polars available as `pl` "
            '(default: pl.struct("origin_time", "node_depth")).'
        ),
    )
    parser.add_argument(
        "--criterion-trunk",
        default='pl.struct("origin_time", "node_depth")',
        type=str,
        help=(
            "Python expression evaluating to a column name or polars "
            "expression used to measure distance from MRCA to extant taxon, "
            "with polars available as `pl` "
            '(default: pl.struct("origin_time", "node_depth")).'
        ),
    )
    parser.add_argument(
        "--mark-as",
        default="alifestd_mask_persistence_elite_polars",
        type=str,
        help=(
            "Column name for the boolean mask "
            "(default: alifestd_mask_persistence_elite_polars)."
        ),
    )
    parser.add_argument(
        "--criterion-tiebreak",
        default=(
            'pl.struct(pl.col("origin_time").max() - pl.col("origin_time"), '
            '"id")'
        ),
        type=str,
        help=(
            "Python expression evaluating to a column name or polars "
            "expression used to choose among tied candidates, taking the "
            "lowest, with polars available as `pl` "
            "(default: latest origin_time, then lowest id)."
        ),
    )
    return parser


if __name__ == "__main__":
    begin_prod_logging()

    parser = _create_parser()
    args, __ = parser.parse_known_args()

    kwargs = {
        name: eval(getattr(args, name), {"pl": pl})  # nosec B307
        for name in (
            "candidate_mask",
            "extant_mask",
            "criterion_cherry",
            "criterion_trunk",
            "criterion_tiebreak",
        )
    }

    with log_context_duration(
        "phyloframe.legacy._alifestd_mask_persistence_elite_polars",
        logging.info,
    ):
        _run_dataframe_cli(
            base_parser=parser,
            output_dataframe_op=functools.partial(
                alifestd_mask_persistence_elite_polars,
                mark_as=args.mark_as,
                **kwargs,
            ),
        )
