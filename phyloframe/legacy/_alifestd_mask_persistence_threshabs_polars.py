import argparse
import functools
import logging
import os
import typing

import joinem
from joinem._dataframe_cli import _add_parser_base, _run_dataframe_cli
import numpy as np
import polars as pl

from .._auxlib._begin_prod_logging import begin_prod_logging
from .._auxlib._format_cli_description import format_cli_description
from .._auxlib._get_phyloframe_version import get_phyloframe_version
from .._auxlib._log_context_duration import log_context_duration
from ._alifestd_has_contiguous_ids_polars import (
    alifestd_has_contiguous_ids_polars,
)
from ._alifestd_is_topologically_sorted_polars import (
    alifestd_is_topologically_sorted_polars,
)
from ._alifestd_mark_lineage_cummax_asexual import (
    _alifestd_mark_lineage_cummax_asexual_fast_path,
)
from ._alifestd_prune_extinct_lineages_asexual import (
    _create_has_extant_descendant_contiguous_sorted,
)
from ._alifestd_try_add_ancestor_id_col_polars import (
    alifestd_try_add_ancestor_id_col_polars,
)


def alifestd_mask_persistence_threshabs_polars(
    phylogeny_df: pl.DataFrame,
    *,
    candidate_mask: typing.Union[str, pl.Expr],
    extant_mask: typing.Union[str, pl.Expr],
    thresh: float,
    criterion: typing.Union[str, pl.Expr] = "origin_time",
    mark_as: str = "alifestd_mask_persistence_threshabs_polars",
) -> pl.DataFrame:
    """Mark persisting ancestors that are within a threshold distance,
    among designated candidates, of a node along at least one extant taxon's
    lineage.

    Useful to identify which earlier-sampled taxa (candidates) have
    lineages that persist among later-sampled taxa (extant). Depending on
    available candidates, relatives found may not be direct ancestors of
    extant taxa (e.g., for a reconstructed tree with all taxa as leaves).

    Distance of a candidate ancestor from extant taxa's lineages is measured
    from its latest most recent common ancestor (MRCA) with any extant
    taxon, out to the candidate ancestor:

        distance = criterion[candidate] - criterion[mrca]

    Direct ancestors of extant taxa, and extant taxa themselves, are at
    distance zero.

    Parameters
    ----------
    phylogeny_df : polars.DataFrame or polars.LazyFrame
        The phylogeny as a dataframe in alife standard format.

        Must represent an asexual phylogeny with contiguous,
        topologically sorted ids.
    candidate_mask : str or polars.Expr
        Column name or boolean expression marking taxa eligible to be
        marked, e.g., leaves within an earlier time window. May include
        inner nodes. Null values are not supported.
    extant_mask : str or polars.Expr
        Column name or boolean expression marking taxa whose lineages
        candidates are measured from, e.g., leaves after a time threshold.
        May include inner nodes. Null values are not supported.
    thresh : float
        Greatest distance at which candidates are marked.

        Pass zero to mark only candidates with extant descendants (for
        `criterion` that increases along every branch, e.g., "node_depth").
    criterion : str or polars.Expr, default "origin_time"
        Column name or expression used to measure distance, e.g.,
        "origin_time" for elapsed time or "node_depth" for number of edges.
        Null values are not supported.
    mark_as : str, default "alifestd_mask_persistence_threshabs_polars"
        Column name for the boolean mask.

    Raises
    ------
    NotImplementedError
        If `phylogeny_df` has no "ancestor_id" column, if ids are
        non-contiguous or not topologically sorted, or if `extant_mask`,
        `candidate_mask`, or `criterion` has null values.

    Returns
    -------
    polars.DataFrame
        The phylogeny with an added boolean mask column, a subset of
        `candidate_mask`.

    See Also
    --------
    alifestd_mark_node_depth_polars :
        Adds "node_depth" column, e.g., for use as `criterion`.
    alifestd_mask_persistence_elite_polars :
        Marks only the closest candidate relative of each extant taxon.
        Masks may be combined, e.g., via `&` operator.
    alifestd_prune_extinct_lineages_polars :
        Drops taxa without marked descendants, e.g., pass `mark_as` column
        as `criterion` to keep only lineages of marked candidates.

    Notes
    -----
    Multiple threshold criteria may be combined, e.g., via `&` or `|`
    operators on resulting masks.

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
    Take phylogeny `df` in working format, with column "node_depth". To
    mark taxa before time 50 with descendants among leaves after time 100:

    >>> is_leaf = pl.col("is_leaf")
    >>> origin_time = pl.col("origin_time")
    >>> extant_mask = is_leaf & (origin_time > 100)
    >>> persistence_df = alifestd_mark_leaves_polars(df).pipe(
    ...     alifestd_mask_persistence_threshabs_polars,
    ...     candidate_mask=origin_time < 50,
    ...     extant_mask=extant_mask,
    ...     thresh=0,
    ...     criterion="node_depth",
    ...     mark_as="is_persistent",
    ... )

    To instead mark leaves from times 40 to 60 that diverged from the
    lineage of a leaf after time 100 no more than 5 time units before:

    >>> persistence_df = alifestd_mark_leaves_polars(df).pipe(
    ...     alifestd_mask_persistence_threshabs_polars,
    ...     candidate_mask=is_leaf & origin_time.is_between(40, 60),
    ...     extant_mask=extant_mask,
    ...     thresh=5,
    ...     mark_as="is_persistent",
    ... )
    """
    phylogeny_df = alifestd_try_add_ancestor_id_col_polars(phylogeny_df)
    schema_names = phylogeny_df.lazy().collect_schema().names()
    if "ancestor_id" not in schema_names:
        raise NotImplementedError(
            "alifestd_mask_persistence_threshabs_polars only supports asexual phylogenies.",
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

    selected = (
        phylogeny_df.lazy()
        .select(
            "ancestor_id",
            candidate_mask=candidate_mask,
            extant_mask=extant_mask,
            criterion=criterion,
        )
        .with_columns(pl.col("candidate_mask", "extant_mask").cast(pl.Boolean))
        .collect()
    )
    for name in "candidate_mask", "extant_mask", "criterion":
        if selected[name].has_nulls():
            raise NotImplementedError(f"null {name} values not yet supported")

    ancestor_ids = selected["ancestor_id"].to_numpy()
    has_extant_descendant = _create_has_extant_descendant_contiguous_sorted(
        ancestor_ids,
        selected["extant_mask"].to_numpy(),
    )
    # latest mrca with any extant taxon, or -1 if none
    mrca_ids = pl.Series(
        _alifestd_mark_lineage_cummax_asexual_fast_path(
            ancestor_ids,
            np.where(has_extant_descendant, np.arange(len(ancestor_ids)), -1),
            reverse=False,
            skipna=False,
        ),
    )

    criterion = pl.col("criterion")
    # no mrca case filtered below…
    distance = criterion - criterion.gather(mrca_ids.clip(0))
    result = selected.select(
        pl.col("candidate_mask") & (mrca_ids != -1) & (distance <= thresh),
    ).to_series()
    return phylogeny_df.with_columns(result.alias(mark_as))


_raw_description = f"""\
{os.path.basename(__file__)} | \
(phyloframe v{get_phyloframe_version()}/joinem v{joinem.__version__})

Mark persisting ancestors that are within a threshold distance, among
designated candidates, of at least one extant taxon's lineage.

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
Column names must be quoted, e.g., `--criterion '"node_depth"'`.

- Uses `--criterion` to measure distance from a candidate's latest most
recent common ancestor with any extant taxon out to the candidate.
Candidates at distance `--thresh` or less are marked. Pass `--thresh 0` to
mark only candidates with extant descendants, where the criterion increases
along every branch (e.g., 'node_depth').

- Use `--eager-read` if modifying data file inplace.

- This CLI entrypoint is experimental and may be subject to change.

See Also
========
phyloframe.legacy._alifestd_mark_leaves_polars :
    Adds `is_leaf` column, e.g., to define mask columns.

phyloframe.legacy._alifestd_mark_node_depth_polars :
    Adds `node_depth` column, e.g., for use as `--criterion`.

phyloframe.legacy._alifestd_mask_persistence_elite_polars :
    Marks only the closest candidate relative of each extant taxon.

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
        dfcli_module="phyloframe.legacy._alifestd_mask_persistence_threshabs_polars",
        dfcli_version=get_phyloframe_version(),
    )
    parser.add_argument(
        "--candidate-mask",
        required=True,
        type=str,
        help=(
            "Python expression evaluating to a column name or boolean polars "
            "expression marking taxa eligible to be marked, e.g., leaves "
            "within an earlier time window, with polars available as `pl`."
        ),
    )
    parser.add_argument(
        "--extant-mask",
        required=True,
        type=str,
        help=(
            "Python expression evaluating to a column name or boolean polars "
            "expression marking taxa whose lineages candidates are measured "
            "from, e.g., leaves after a time threshold, with polars "
            "available as `pl`."
        ),
    )
    parser.add_argument(
        "--thresh",
        required=True,
        type=float,
        help="Greatest distance at which candidates are marked.",
    )
    parser.add_argument(
        "--criterion",
        default='"origin_time"',
        type=str,
        help=(
            "Python expression evaluating to a column name or polars "
            "expression used to measure distance, with polars available as "
            '`pl` (default: "origin_time").'
        ),
    )
    parser.add_argument(
        "--mark-as",
        default="alifestd_mask_persistence_threshabs_polars",
        type=str,
        help=(
            "Column name for the boolean mask "
            "(default: alifestd_mask_persistence_threshabs_polars)."
        ),
    )
    return parser


if __name__ == "__main__":
    begin_prod_logging()

    parser = _create_parser()
    args, __ = parser.parse_known_args()

    kwargs = {
        name: eval(getattr(args, name), {"pl": pl})  # nosec B307
        for name in ("candidate_mask", "extant_mask", "criterion")
    }

    with log_context_duration(
        "phyloframe.legacy._alifestd_mask_persistence_threshabs_polars",
        logging.info,
    ):
        _run_dataframe_cli(
            base_parser=parser,
            output_dataframe_op=functools.partial(
                alifestd_mask_persistence_threshabs_polars,
                thresh=args.thresh,
                mark_as=args.mark_as,
                **kwargs,
            ),
        )
