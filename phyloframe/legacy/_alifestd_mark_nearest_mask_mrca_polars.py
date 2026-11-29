import argparse
import functools
import logging
import os
import typing

import joinem
from joinem._dataframe_cli import _add_parser_base, _run_dataframe_cli
import polars as pl

from .._auxlib._add_bool_arg import add_bool_arg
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
from ._alifestd_mark_nearest_mask_mrca_asexual import (
    _alifestd_mark_nearest_mask_mrca_asexual_fast_path,
)
from ._alifestd_try_add_ancestor_id_col_polars import (
    alifestd_try_add_ancestor_id_col_polars,
)


def alifestd_mark_nearest_mask_mrca_polars(
    phylogeny_df: pl.DataFrame,
    mask: typing.Union[str, pl.Expr],
    *,
    include_self: bool = True,
    mark_as: str = "nearest_mask_mrca",
) -> pl.DataFrame:
    """Add columns characterizing each taxon's most recent common ancestor
    (MRCA) with the masked taxon it is most closely related to.

    That is, each taxon's nearest ancestor (self included) with any masked
    taxon in its clade, and how long before the taxon that ancestor
    originated.

    Useful to measure how closely each taxon is related to any of a set of
    taxa of interest, e.g., extant taxa.

    The output column name prefix can be changed via the ``mark_as``
    parameter.

    New Columns
    -----------
    nearest_mask_mrca_id : int
        The id of the taxon's nearest ancestor (self included) whose clade
        contains a masked taxon, or null if none.

    nearest_mask_mrca_time_of : int or float
        The `origin_time` of that ancestor, or null if none.

    nearest_mask_mrca_time_since : int or float
        The duration elapsed between that ancestor's `origin_time` and
        this taxon's `origin_time`, or null if none. Smaller values mean
        closer relation to some masked taxon.

    Parameters
    ----------
    phylogeny_df : polars.DataFrame or polars.LazyFrame
        The phylogeny as a dataframe in alife standard format.

        Must represent an asexual phylogeny with contiguous,
        topologically sorted ids, and have an "origin_time" column.
    mask : str or polars.Expr
        Column name or boolean expression marking target taxa, e.g., extant
        leaves. May include inner nodes. Null values are not supported.
    include_self : bool, default True
        Does a masked taxon count as its own closest masked relative?

        If True, masked taxa are their own MRCA, with zero time since. If
        False, only other masked taxa count: a masked taxon's MRCA is its
        nearest ancestor (self included) with another masked taxon in its
        clade.
    mark_as : str, default "nearest_mask_mrca"
        Output column name prefix.

    Raises
    ------
    NotImplementedError
        If `phylogeny_df` has no "ancestor_id" column, if ids are
        non-contiguous or not topologically sorted, or if `mask` has null
        values.

    Returns
    -------
    polars.DataFrame or polars.LazyFrame
        The phylogeny with added `nearest_mask_mrca_id`,
        `nearest_mask_mrca_time_of`, and `nearest_mask_mrca_time_since`
        columns.

        Values are null for taxa in trees with no masked taxon (or, unless
        `include_self`, for masked taxa in trees with no other).

    See Also
    --------
    alifestd_mark_nearest_mask_mrca_asexual :
        Pandas-based implementation.
    alifestd_mark_ot_mrca_polars :
        Marks MRCA of the entire population extant at each taxon's
        `origin_time`.
    alifestd_mask_persistence_elite_polars :
        Marks candidates that are the closest relative of at least one
        extant taxon, e.g., pass `nearest_mask_mrca_time_since` in
        `criterion_tiebreak` to prefer the tied candidate most closely
        related to any extant taxon.

    Examples
    --------
    Take phylogeny `df` in working format, with boolean columns
    "is_candidate" and "is_extant". When marking persisting ancestors by
    most recent common ancestor (i.e., `criterion_cherry=pl.lit(0)`), an
    extant taxon distantly related to all candidates ties among every
    candidate below one deep node. To break such ties in favor of the
    candidate most closely related to any extant taxon, rather than marking
    an arbitrary extra candidate:

    >>> persistence_df = alifestd_mark_nearest_mask_mrca_polars(
    ...     df, mask="is_extant", mark_as="extant_mrca"
    ... ).pipe(
    ...     alifestd_mask_persistence_elite_polars,
    ...     candidate_mask="is_candidate",
    ...     extant_mask="is_extant",
    ...     criterion_cherry=pl.lit(0),
    ...     criterion_tiebreak=pl.struct("extant_mrca_time_since", "id"),
    ...     mark_as="is_persistent",
    ... )
    """
    phylogeny_df = alifestd_try_add_ancestor_id_col_polars(phylogeny_df)
    schema = phylogeny_df.lazy().collect_schema()
    if "ancestor_id" not in schema.names():
        raise NotImplementedError(
            "alifestd_mark_nearest_mask_mrca_polars only supports asexual "
            "phylogenies.",
        )

    selected = (
        phylogeny_df.lazy()
        .select("ancestor_id", "origin_time", mask=mask)
        .with_columns(pl.col("mask").cast(pl.Boolean))
        .collect()
    )
    if selected["mask"].has_nulls():
        raise NotImplementedError("null mask values not yet supported")
    if not alifestd_has_contiguous_ids_polars(phylogeny_df):
        raise NotImplementedError("non-contiguous ids not supported")
    if not alifestd_is_topologically_sorted_polars(phylogeny_df):
        raise NotImplementedError(
            "non-topologically-sorted data not supported",
        )

    mrca_ids = pl.Series(
        values=_alifestd_mark_nearest_mask_mrca_asexual_fast_path(
            selected["ancestor_id"].to_numpy(),
            selected["mask"].to_numpy(),
            include_self,
        ),
        dtype=pl.Int64,
    )
    has_mrca = mrca_ids >= 0  # else sentinel
    mrca_ids = mrca_ids.set(~has_mrca, None).cast(schema["id"])

    # contiguous ids, so gather by position; null ids give null times
    times_of = selected["origin_time"].gather(mrca_ids)
    return phylogeny_df.with_columns(
        mrca_ids.alias(f"{mark_as}_id"),
        times_of.alias(f"{mark_as}_time_of"),
        (selected["origin_time"] - times_of).alias(f"{mark_as}_time_since"),
    )


_raw_description = f"""\
{os.path.basename(__file__)} | \
(phyloframe v{get_phyloframe_version()}/joinem v{joinem.__version__})

Add columns characterizing each taxon's most recent common ancestor (MRCA)
with the masked taxon it is most closely related to.

That is, each taxon's nearest ancestor (self included) with any masked taxon
in its clade, and how long before the taxon that ancestor originated.

Data is assumed to be in alife standard format.
Only supports asexual phylogenies.

Additional Notes
================
- Requires contiguous, topologically sorted ids and 'origin_time' column.

- Adds columns with suffixes '_id', '_time_of', and '_time_since' to the
`--mark-as` prefix.

- The `--mask` argument is evaluated as a Python expression, with polars
available as `pl`, e.g.,
`--mask 'pl.col("is_leaf") & (pl.col("origin_time") > 100)'`.
Column names must be quoted, e.g., `--mask '"is_extant"'`.

- Use `--eager-read` if modifying data file inplace.

- This CLI entrypoint is experimental and may be subject to change.

See Also
========
phyloframe.legacy._alifestd_mark_nearest_mask_mrca_asexual :
    CLI entrypoint for Pandas-based implementation.

phyloframe.legacy._alifestd_mask_persistence_elite_polars :
    Marks candidates that are the closest relative of at least one extant
    taxon, e.g., pass `--mark-as` time since column in
    `--criterion-tiebreak` to prefer the tied candidate most closely related
    to any extant taxon.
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
        dfcli_module="phyloframe.legacy._alifestd_mark_nearest_mask_mrca_polars",
        dfcli_version=get_phyloframe_version(),
    )
    parser.add_argument(
        "--mask",
        required=True,
        type=str,
        help=(
            "Python expression evaluating to a column name or boolean polars "
            "expression marking target taxa, e.g., extant leaves, with "
            "polars available as `pl`."
        ),
    )
    add_bool_arg(
        parser,
        "include-self",
        default=True,
        help="count masked taxa as their own closest masked relative; "
        "use --no-include-self to count only other masked taxa",
    )
    parser.add_argument(
        "--mark-as",
        default="nearest_mask_mrca",
        type=str,
        help="output column name prefix (default: nearest_mask_mrca)",
    )
    return parser


if __name__ == "__main__":
    begin_prod_logging()

    parser = _create_parser()
    args, __ = parser.parse_known_args()

    with log_context_duration(
        "phyloframe.legacy._alifestd_mark_nearest_mask_mrca_polars",
        logging.info,
    ):
        _run_dataframe_cli(
            base_parser=parser,
            output_dataframe_op=functools.partial(
                alifestd_mark_nearest_mask_mrca_polars,
                mask=eval(args.mask, {"pl": pl}),  # nosec B307
                include_self=args.include_self,
                mark_as=args.mark_as,
            ),
        )
