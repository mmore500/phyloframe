import argparse
import functools
import logging
import os

import joinem
from joinem._dataframe_cli import _add_parser_base, _run_dataframe_cli
import numpy as np
import pandas as pd

from .._auxlib._add_bool_arg import add_bool_arg
from .._auxlib._begin_prod_logging import begin_prod_logging
from .._auxlib._delegate_polars_implementation import (
    delegate_polars_implementation,
)
from .._auxlib._format_cli_description import format_cli_description
from .._auxlib._get_phyloframe_version import get_phyloframe_version
from .._auxlib._jit import jit
from .._auxlib._log_context_duration import log_context_duration
from .._auxlib._reversed_enumerate import reversed_enumerate_jit
from ._alifestd_has_contiguous_ids import alifestd_has_contiguous_ids
from ._alifestd_is_topologically_sorted import alifestd_is_topologically_sorted
from ._alifestd_try_add_ancestor_id_col import alifestd_try_add_ancestor_id_col


@jit(nopython=True)
def _alifestd_mark_nearest_mask_mrca_asexual_fast_path(
    ancestor_ids: np.ndarray,
    mask: np.ndarray,
    include_self: bool,
) -> np.ndarray:
    """Implementation detail for `alifestd_mark_nearest_mask_mrca_asexual`.

    Returns, for each node, the id of its nearest ancestor (self included)
    whose clade contains a masked taxon, or -1 (sentinel value) if none.
    Unless `include_self`, a masked node does not count toward itself, so
    needs an ancestor whose clade contains a second masked taxon.
    """
    n = len(ancestor_ids)

    # work from leaves to root, counting masked taxa in each clade
    clade_counts = mask.astype(np.int64)
    for id_, ancestor_id in reversed_enumerate_jit(ancestor_ids):
        if ancestor_id != id_:  # not root
            clade_counts[ancestor_id] += clade_counts[id_]

    # work from root to leaves, passing down nearest ancestor whose clade
    # contains any masked taxon, and that with at least two
    nearest_any = np.full(n, -1)  # sentinels
    nearest_other = np.full(n, -1)
    for id_, ancestor_id in enumerate(ancestor_ids):
        if clade_counts[id_] >= 1:
            nearest_any[id_] = id_
        elif ancestor_id != id_:  # not root
            nearest_any[id_] = nearest_any[ancestor_id]

        if clade_counts[id_] >= 2:
            nearest_other[id_] = id_
        elif ancestor_id != id_:  # not root
            nearest_other[id_] = nearest_other[ancestor_id]

    if include_self:
        return nearest_any
    else:  # masked taxa are in own clade, so need another besides
        return np.where(mask, nearest_other, nearest_any)


def alifestd_mark_nearest_mask_mrca_asexual(
    phylogeny_df: pd.DataFrame,
    mask: str,
    mutate: bool = False,
    *,
    include_self: bool = True,
    mark_as: str = "nearest_mask_mrca",
) -> pd.DataFrame:
    """Add columns characterizing each taxon's most recent common ancestor
    (MRCA) with the masked taxon it is most closely related to.

    That is, each taxon's nearest ancestor (self included) with any masked
    taxon in its clade, and how long before the taxon that ancestor
    originated.

    The output column name prefix can be changed via the ``mark_as``
    parameter.

    New Columns
    -----------
    nearest_mask_mrca_id : nullable int
        The id of the taxon's nearest ancestor (self included) whose clade
        contains a masked taxon, or null if none.

    nearest_mask_mrca_time_of : int or float
        The `origin_time` of that ancestor, or NaN if none.

    nearest_mask_mrca_time_since : int or float
        The duration elapsed between that ancestor's `origin_time` and
        this taxon's `origin_time`, or NaN if none. Smaller values mean
        closer relation to some masked taxon.

    Parameters
    ----------
    phylogeny_df : pandas.DataFrame
        The phylogeny as a dataframe in alife standard format.

        Must represent an asexual phylogeny with contiguous,
        topologically sorted ids, and have an "origin_time" column.
    mask : str
        Name of boolean column marking target taxa, e.g., extant leaves.
        May include inner nodes. Null values are not supported.
    mutate : bool, default False
        Are side effects on the input argument `phylogeny_df` allowed?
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
        If `phylogeny_df` is not asexual, if ids are non-contiguous or not
        topologically sorted, or if `mask` has null values.
    ValueError
        If `phylogeny_df` has no `mask` or "origin_time" column.

    Returns
    -------
    pandas.DataFrame
        The phylogeny with added `nearest_mask_mrca_id`,
        `nearest_mask_mrca_time_of`, and `nearest_mask_mrca_time_since`
        columns.

        Values are null for taxa in trees with no masked taxon (or, unless
        `include_self`, for masked taxa in trees with no other).

    See Also
    --------
    alifestd_mark_nearest_mask_mrca_polars :
        Polars-based implementation.
    alifestd_mark_ot_mrca_asexual :
        Marks MRCA of the entire population extant at each taxon's
        `origin_time`.

    Notes
    -----
    Input dataframe is not mutated by this operation unless `mutate` set
    True. If mutate set True, operation does not occur in place; still use
    return value to get transformed phylogeny dataframe.
    """
    if not mutate:
        phylogeny_df = phylogeny_df.copy()

    for column in mask, "origin_time":
        if column not in phylogeny_df.columns:
            raise ValueError(
                f"column {column!r} not found in phylogeny_df",
            )

    phylogeny_df = alifestd_try_add_ancestor_id_col(phylogeny_df, mutate=True)
    if "ancestor_id" not in phylogeny_df.columns:
        raise NotImplementedError(
            "alifestd_mark_nearest_mask_mrca_asexual only supports asexual "
            "phylogenies.",
        )

    if phylogeny_df[mask].isna().any():
        raise NotImplementedError("null mask values not yet supported")

    if phylogeny_df.empty:
        origin_times = phylogeny_df["origin_time"]
        phylogeny_df[f"{mark_as}_id"] = pd.array([], dtype="Int64")
        phylogeny_df[f"{mark_as}_time_of"] = origin_times.copy()
        phylogeny_df[f"{mark_as}_time_since"] = origin_times - origin_times
        return phylogeny_df

    if not alifestd_has_contiguous_ids(phylogeny_df):
        raise NotImplementedError("non-contiguous ids not supported")

    if not alifestd_is_topologically_sorted(phylogeny_df):
        raise NotImplementedError(
            "non-topologically-sorted data not supported",
        )

    mrca_ids = _alifestd_mark_nearest_mask_mrca_asexual_fast_path(
        phylogeny_df["ancestor_id"].to_numpy(),
        phylogeny_df[mask].to_numpy(dtype=bool),
        include_self,
    )
    has_mrca = mrca_ids >= 0  # else sentinel

    origin_times = phylogeny_df["origin_time"]
    # contiguous ids, so index by position; sentinels are masked out after
    times_of = pd.Series(
        origin_times.to_numpy()[np.where(has_mrca, mrca_ids, 0)],
        index=phylogeny_df.index,
    ).where(has_mrca)

    nullable_mrca_ids = pd.array(mrca_ids, dtype="Int64")
    nullable_mrca_ids[~has_mrca] = pd.NA

    phylogeny_df[f"{mark_as}_id"] = nullable_mrca_ids
    phylogeny_df[f"{mark_as}_time_of"] = times_of
    phylogeny_df[f"{mark_as}_time_since"] = origin_times - times_of
    return phylogeny_df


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

- Use `--eager-read` if modifying data file inplace.

- This CLI entrypoint is experimental and may be subject to change.

See Also
========
phyloframe.legacy._alifestd_mark_nearest_mask_mrca_polars :
    CLI entrypoint for Polars-based implementation.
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
        dfcli_module="phyloframe.legacy._alifestd_mark_nearest_mask_mrca_asexual",
        dfcli_version=get_phyloframe_version(),
    )
    parser.add_argument(
        "--mask",
        required=True,
        type=str,
        help="name of boolean column marking target taxa, e.g., extant leaves",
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
        "phyloframe.legacy._alifestd_mark_nearest_mask_mrca_asexual",
        logging.info,
    ):
        _run_dataframe_cli(
            base_parser=parser,
            output_dataframe_op=delegate_polars_implementation()(
                functools.partial(
                    alifestd_mark_nearest_mask_mrca_asexual,
                    mask=args.mask,
                    include_self=args.include_self,
                    mark_as=args.mark_as,
                ),
            ),
        )
