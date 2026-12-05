import argparse
import gzip
import logging
import os
import pathlib
import typing

import polars as pl

from .._auxlib._add_bool_arg import add_bool_arg
from .._auxlib._configure_prod_logging import configure_prod_logging
from .._auxlib._eval_kwargs import eval_kwargs
from .._auxlib._format_cli_description import format_cli_description
from .._auxlib._get_phyloframe_version import get_phyloframe_version
from .._auxlib._log_context_duration import log_context_duration
from .._auxlib._min_scalar_type_polars import min_scalar_type_polars
from ._alifestd_from_newick_polars import alifestd_from_newick_polars
from ._alifestd_make_ancestor_list_col_polars import (
    alifestd_make_ancestor_list_col_polars,
)

# Serialized FileDescriptorProto for UShER's parsimony.proto, which defines
# the mutation-annotated tree format. Equivalent to
#
#   syntax = "proto3";
#   package Parsimony;
#   message mut {
#     int32 position = 1;
#     int32 ref_nuc = 2;
#     int32 par_nuc = 3;
#     repeated int32 mut_nuc = 4;
#     string chromosome = 5;
#   }
#   message mutation_list { repeated mut mutation = 1; }
#   message condensed_node {
#     string node_name = 1;
#     repeated string condensed_leaves = 2;
#   }
#   message node_metadata { repeated string clade_annotations = 1; }
#   message data {
#     string newick = 1;
#     repeated mutation_list node_mutations = 2;
#     repeated condensed_node condensed_nodes = 3;
#     repeated node_metadata metadata = 4;
#   }
#
# See https://github.com/yatisht/usher/blob/master/parsimony.proto
_PARSIMONY_FILE_DESCRIPTOR = (
    b'\n\x0fparsimony.proto\x12\tParsimony"^\n\x03mut\x12\x10\n\x08positi'
    b"on\x18\x01 \x01(\x05\x12\x0f\n\x07ref_nuc\x18\x02 \x01(\x05\x12\x0f"
    b"\n\x07par_nuc\x18\x03 \x01(\x05\x12\x0f\n\x07mut_nuc\x18\x04 \x03("
    b'\x05\x12\x12\n\nchromosome\x18\x05 \x01(\t"1\n\rmutation_list\x12 '
    b'\n\x08mutation\x18\x01 \x03(\x0b2\x0e.Parsimony.mut"=\n\x0econdense'
    b"d_node\x12\x11\n\tnode_name\x18\x01 \x01(\t\x12\x18\n\x10condensed_"
    b'leaves\x18\x02 \x03(\t"*\n\rnode_metadata\x12\x19\n\x11clade_annota'
    b'tions\x18\x01 \x03(\t"\xa8\x01\n\x04data\x12\x0e\n\x06newick\x18'
    b"\x01 \x01(\t\x120\n\x0enode_mutations\x18\x02 \x03(\x0b2\x18.Parsim"
    b"ony.mutation_list\x122\n\x0fcondensed_nodes\x18\x03 \x03(\x0b2\x19."
    b"Parsimony.condensed_node\x12*\n\x08metadata\x18\x04 \x03(\x0b2\x18."
    b"Parsimony.node_metadatab\x06proto3"
)

# IUPAC nucleotide codes, indexed by bitmask A=1, C=2, G=4, T=8; as in
# https://github.com/yatisht/usher/blob/master/src/mutation_annotated_tree.cpp
_IUPAC_BY_MASK = "NACMGRSVTWYHKDBN"


def _decode_usher_mat(mat: bytes) -> pl.DataFrame:
    """Decode mutation-annotated tree protobuf bytes into a one-row dataframe
    with a column per top-level field.

    Implementation detail for `alifestd_from_usher_mat_polars`.
    """
    try:
        from google.protobuf import descriptor_pool
        import ptars
    except (ImportError, ModuleNotFoundError) as e:
        raise ImportError(
            "ptars and protobuf unavailable, "
            "but are required to read UShER mutation-annotated trees. "
            "To get them, install phyloframe optional usher extras "
            "(Python 3.11+ only): python -m pip install phyloframe[usher].",
        ) from e

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(_PARSIMONY_FILE_DESCRIPTOR)
    descriptor = pool.FindMessageTypeByName("Parsimony.data")
    handler = ptars.HandlerPool([descriptor.file]).get_for_message(descriptor)
    return pl.from_arrow(handler.list_to_record_batch([mat]))


def _unpack_repeated(whole: pl.DataFrame, column: str) -> pl.DataFrame:
    """Unpack a repeated message field into a dataframe with a row per entry.

    Implementation detail for `alifestd_from_usher_mat_polars`.
    """
    return whole.select(pl.col(column).explode()).drop_nulls().unnest(column)


def _format_mutations(mutation: pl.Expr) -> pl.Expr:
    """Format a list column of mutation structs as comma-separated strings.

    Follows UShER's own notation: parent nucleotide, one-based position, then
    mutated nucleotide (e.g., ``C241T``), with ambiguous mutated nucleotides
    as IUPAC codes and masked mutations as ``MASKED``.

    Implementation detail for `alifestd_from_usher_mat_polars`.
    """
    position = pl.element().struct.field("position")
    par_nuc = pl.element().struct.field("par_nuc")
    mut_nuc_mask = (
        pl.element()
        .struct.field("mut_nuc")
        .list.eval(pl.lit(2, dtype=pl.Int32).pow(pl.element()))
        .list.sum()
    )
    return mutation.list.eval(
        pl.when(position < 0)
        .then(pl.lit("MASKED"))
        .otherwise(
            pl.concat_str(
                pl.lit("ACGT").str.slice(par_nuc, 1),
                position,
                pl.lit(_IUPAC_BY_MASK).str.slice(mut_nuc_mask, 1),
            ),
        ),
    ).list.join(",")


def _uncondense_leaves(
    phylogeny_df: pl.DataFrame,
    condensed_nodes: pl.DataFrame,
) -> pl.DataFrame:
    """Expand placeholder leaves into the identical samples they stand for.

    Follows UShER's `Tree::uncondense_leaves`: a placeholder without mutations
    becomes its first sample, with remaining samples added as its siblings; a
    placeholder with mutations is kept as parent to all of its samples.

    Implementation detail for `alifestd_from_usher_mat_polars`.
    """
    phylogeny_df = phylogeny_df.join(
        condensed_nodes,
        left_on="taxon_label",
        right_on="node_name",
        how="left",
        maintain_order="left",
        validate="m:1",
    )
    is_placeholder = pl.col("condensed_leaves").list.len().fill_null(0) > 0
    is_first_sample = is_placeholder & (pl.col("num_mutations") == 0)

    added_df = (
        phylogeny_df.lazy()
        .filter(is_placeholder)
        .select(
            pl.when(is_first_sample)
            .then(pl.col("ancestor_id"))
            .otherwise(pl.col("id"))
            .alias("ancestor_id"),
            pl.when(is_first_sample)
            .then(pl.col("condensed_leaves").list.slice(1))
            .otherwise(pl.col("condensed_leaves"))
            .alias("taxon_label"),
            pl.when(is_first_sample)
            .then(pl.col("origin_time_delta"))
            .otherwise(pl.lit(0.0))
            .alias("origin_time_delta"),
            pl.when(is_first_sample)
            .then(pl.col("branch_length"))
            .otherwise(pl.lit(0.0))
            .alias("branch_length"),
            pl.lit(0, dtype=phylogeny_df.schema["num_mutations"]).alias(
                "num_mutations",
            ),
            pl.lit("").alias("mutations"),
        )
        .filter(pl.col("taxon_label").list.len() > 0)
        .explode("taxon_label")
        .with_row_index("id", offset=len(phylogeny_df))
        .with_columns(pl.col("id").cast(phylogeny_df.schema["id"]))
        .collect()
    )

    phylogeny_df = phylogeny_df.with_columns(
        pl.when(is_first_sample)
        .then(pl.col("condensed_leaves").list.first())
        .otherwise(pl.col("taxon_label"))
        .alias("taxon_label"),
    ).drop("condensed_leaves")

    # remaining columns (i.e., clade annotations) are null for added rows
    return pl.concat([phylogeny_df, added_df], how="diagonal")


def alifestd_from_usher_mat_polars(
    mat: bytes,
    *,
    clade_names: typing.Sequence[str] = (),
    create_ancestor_list: bool = False,
    dtype_id: typing.Optional[pl.datatypes.DataType] = pl.Int64,
    uncondense: bool = True,
) -> pl.DataFrame:
    """Convert an UShER mutation-annotated tree to a phylogeny dataframe.

    Parses the content of an UShER mutation-annotated tree (MAT) protobuf
    file and returns a polars DataFrame in alife standard format with
    columns: id, ancestor_id, taxon_label, origin_time_delta, branch_length,
    num_mutations, and mutations. Includes a column for each clade annotation
    slot, if any, and optionally includes ancestor_list.

    Requires optional dependencies `ptars` and `protobuf`, which may be
    installed via ``python -m pip install phyloframe[usher]`` (Python 3.11+
    only).

    Parameters
    ----------
    mat : bytes
        Full content of an UShER mutation-annotated tree protobuf file
        (i.e., ``.pb`` or ``.pb.gz``). Gzipped content is decompressed
        automatically.
    clade_names : sequence of str, optional
        Column names for clade annotation slots, in order. The file does not
        record what its annotation slots mean, so slots without a name
        provided are named ``clade_annotation_0``, ``clade_annotation_1``,
        etc. Pass ``["nextstrain_clade", "pango_lineage"]`` for the public
        SARS-CoV-2 trees.
    create_ancestor_list : bool, default False
        If True, include an ``ancestor_list`` column in the result.
    dtype_id : pl.DataType or None, default pl.Int64
        Polars dtype for the ``id`` and ``ancestor_id`` columns. If None, the
        smallest signed integer dtype that can hold all node ids is chosen
        automatically.
    uncondense : bool, default True
        If True, expand placeholder leaves that stand for several identical
        samples (e.g., ``node_1_condensed_3_leaves``) into one leaf per
        sample. See Notes.

    Returns
    -------
    pl.DataFrame
        Phylogeny dataframe in alife standard format.

    Raises
    ------
    ImportError
        If optional dependencies `ptars` and `protobuf` are unavailable.
    ValueError
        If the count of per-node mutation lists or clade annotations does not
        match the count of nodes in the tree.

    Notes
    -----
    Column ``mutations`` gives the mutations along the branch leading to each
    node as a comma-separated string in UShER's own notation, e.g.,
    ``C241T,A23403G``. Each mutation is the nucleotide at the parent node,
    the one-based position, and then the nucleotide at the node. Ambiguous
    nucleotides are given as IUPAC codes (e.g., ``G100R``) and masked
    mutations as ``MASKED``. Nodes without mutations have an empty string.
    Reference nucleotides and chromosome names are not retained.

    Column ``num_mutations`` counts the mutations listed for each node.
    Columns ``branch_length`` and ``origin_time_delta`` are taken as-is from
    the tree's Newick string, which may omit them or may differ from the
    mutation counts. UShER itself reports branch lengths by mutation count,
    so prefer ``num_mutations`` for parsimony branch lengths.

    Clade annotations (e.g., lineage names) are stored only at the root node
    of each clade, and are null elsewhere.

    Uncondensing follows UShER: a placeholder leaf without mutations becomes
    its first sample and the remaining samples are added as its siblings,
    while a placeholder leaf with mutations is kept as the parent of all its
    samples. Added rows are appended with new ids, so ids remain contiguous
    and topologically sorted but may no longer follow preorder traversal.

    See Also
    --------
    alifestd_from_newick_polars :
        Reads phylogenies from Newick format.
    """
    if mat[:2] == b"\x1f\x8b":  # gzip magic number
        mat = gzip.decompress(mat)

    whole = _decode_usher_mat(mat)

    # the newick parser assigns ids in preorder traversal order, which is
    # also the order of per-node entries --- so, entry index equals node id
    phylogeny_df = alifestd_from_newick_polars(
        whole["newick"][0],
        allow_forest=False,
    )

    node_mutations = _unpack_repeated(whole, "node_mutations")
    if len(node_mutations) != len(phylogeny_df):
        raise ValueError(
            f"mutation-annotated tree has {len(node_mutations)} mutation "
            f"lists but {len(phylogeny_df)} nodes",
        )
    phylogeny_df = phylogeny_df.hstack(
        node_mutations.select(
            pl.col("mutation")
            .list.len()
            .cast(pl.UInt32)
            .alias("num_mutations"),
            _format_mutations(pl.col("mutation")).alias("mutations"),
        ),
    )

    metadata = _unpack_repeated(whole, "metadata")
    if len(metadata):
        if len(metadata) != len(phylogeny_df):
            raise ValueError(
                f"mutation-annotated tree has {len(metadata)} clade "
                f"annotation entries but {len(phylogeny_df)} nodes",
            )
        num_slots = metadata["clade_annotations"].list.len().max()
        column_names = [
            *clade_names[:num_slots],
            *(
                f"clade_annotation_{i}"
                for i in range(len(clade_names), num_slots)
            ),
        ]
        if column_names:
            phylogeny_df = phylogeny_df.hstack(
                metadata.select(
                    pl.col("clade_annotations")
                    .list.get(i, null_on_oob=True)
                    .replace("", None)
                    .alias(column_name)
                    for i, column_name in enumerate(column_names)
                ),
            )

    condensed_nodes = _unpack_repeated(whole, "condensed_nodes")
    if uncondense and len(condensed_nodes):
        phylogeny_df = _uncondense_leaves(phylogeny_df, condensed_nodes)

    pl_dtype_id = (
        min_scalar_type_polars(-max(len(phylogeny_df), 1))
        if dtype_id is None
        else dtype_id
    )
    phylogeny_df = phylogeny_df.with_columns(
        pl.col("id", "ancestor_id").cast(pl_dtype_id),
    )

    if create_ancestor_list:
        phylogeny_df = phylogeny_df.with_columns(
            alifestd_make_ancestor_list_col_polars(
                phylogeny_df["id"],
                phylogeny_df["ancestor_id"],
            ).alias("ancestor_list"),
        )

    return phylogeny_df


_raw_description = f"""{os.path.basename(__file__)} | (phyloframe v{get_phyloframe_version()})

Convert UShER mutation-annotated tree protobuf data to Alife standard format (Polars).

Requires optional dependencies: python3 -m pip install "phyloframe[usher]" (Python 3.11+ only).

Note that this CLI entrypoint is experimental and may be subject to change.
"""


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=format_cli_description(_raw_description),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input-file",
        type=str,
        help=(
            "UShER mutation-annotated tree protobuf file (.pb or .pb.gz) "
            "to convert to Alife standard dataframe format."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-file",
        type=str,
        help="Path to write Alife standard dataframe output to.",
    )
    parser.add_argument(
        "--clade-name",
        action="append",
        dest="clade_names",
        type=str,
        default=[],
        help=(
            "Column name for a clade annotation slot. "
            "Specify once per slot, in order. "
            "Slots without a name are named 'clade_annotation_0', etc."
        ),
    )
    add_bool_arg(
        parser,
        "create-ancestor-list",
        default=False,
        help="Include an ancestor_list column in the output.",
    )
    add_bool_arg(
        parser,
        "uncondense",
        default=True,
        help=(
            "Expand placeholder leaves that stand for several identical "
            "samples into one leaf per sample (default)."
        ),
    )
    parser.add_argument(
        "--output-kwarg",
        action="append",
        dest="output_kwargs",
        type=str,
        default=[],
        help=(
            "Additional keyword arguments to pass to output engine call. "
            "Provide as 'key=value'. "
            "Specify multiple kwargs by using this flag multiple times. "
            "Arguments will be evaluated as Python expressions. "
            "Example: 'include_header=False'"
        ),
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=get_phyloframe_version(),
    )
    return parser


if __name__ == "__main__":
    configure_prod_logging()

    parser = _create_parser()
    args = parser.parse_args()

    logging.info(
        f"reading mutation-annotated tree data from {args.input_file}...",
    )
    mat_bytes = pathlib.Path(args.input_file).read_bytes()

    with log_context_duration(
        "phyloframe.legacy.alifestd_from_usher_mat_polars", logging.info
    ):
        logging.info("converting from mutation-annotated tree format...")
        phylogeny_df = alifestd_from_usher_mat_polars(
            mat_bytes,
            clade_names=args.clade_names,
            create_ancestor_list=args.create_ancestor_list,
            uncondense=args.uncondense,
        )

    output_ext = os.path.splitext(args.output_file)[1]
    output_kwargs = eval_kwargs(args.output_kwargs)
    dispatch_writer = {
        ".csv": pl.DataFrame.write_csv,
        ".fea": pl.DataFrame.write_ipc,
        ".feather": pl.DataFrame.write_ipc,
        ".pqt": pl.DataFrame.write_parquet,
        ".parquet": pl.DataFrame.write_parquet,
    }

    logging.info(
        f"writing alife-standard {output_ext} phylogeny data to "
        f"{args.output_file}...",
    )
    dispatch_writer[output_ext](
        phylogeny_df,
        args.output_file,
        **output_kwargs,
    )

    logging.info("done!")
