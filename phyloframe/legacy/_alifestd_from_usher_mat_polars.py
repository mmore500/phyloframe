import argparse
import gzip
import logging
import os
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

# UShER's parsimony.proto, which defines the mutation-annotated tree format,
# as (field name, field number, field type) for each message; see
# https://github.com/yatisht/usher/blob/master/parsimony.proto
_PARSIMONY_SCHEMA = {
    "mut": [
        ("position", 1, "int32"),
        ("ref_nuc", 2, "int32"),
        ("par_nuc", 3, "int32"),
        ("mut_nuc", 4, "repeated int32"),
        ("chromosome", 5, "string"),
    ],
    "mutation_list": [("mutation", 1, "repeated mut")],
    "condensed_node": [
        ("node_name", 1, "string"),
        ("condensed_leaves", 2, "repeated string"),
    ],
    "node_metadata": [("clade_annotations", 1, "repeated string")],
    "data": [
        ("newick", 1, "string"),
        ("node_mutations", 2, "repeated mutation_list"),
        ("condensed_nodes", 3, "repeated condensed_node"),
        ("metadata", 4, "repeated node_metadata"),
    ],
}

# IUPAC nucleotide codes, indexed by bitmask A=1, C=2, G=4, T=8; as in
# https://github.com/yatisht/usher/blob/master/src/mutation_annotated_tree.cpp
_IUPAC_BY_MASK = "NACMGRSVTWYHKDBN"


def _make_usher_mat_handler() -> typing.Any:
    """Create a ptars handler that decodes mutation-annotated tree protobuf
    bytes into an Arrow record batch with a column per top-level field.

    Implementation detail for `alifestd_from_usher_mat_polars`.
    """
    try:
        from google.protobuf import descriptor_pb2, descriptor_pool
        import ptars
    except (ImportError, ModuleNotFoundError) as e:
        raise ImportError(
            "missing optional usher extras, "
            "install with: python -m pip install phyloframe[usher]",
        ) from e

    field_proto = descriptor_pb2.FieldDescriptorProto
    scalar_types = {
        "int32": field_proto.TYPE_INT32,
        "string": field_proto.TYPE_STRING,
    }
    file_proto = descriptor_pb2.FileDescriptorProto(
        name="parsimony.proto",
        package="Parsimony",
        syntax="proto3",
    )
    for message_name, fields in _PARSIMONY_SCHEMA.items():
        message_proto = file_proto.message_type.add(name=message_name)
        for field_name, field_number, field_type in fields:
            *repeated, type_name = field_type.split()
            field = message_proto.field.add(
                name=field_name,
                number=field_number,
                label=(
                    field_proto.LABEL_REPEATED
                    if repeated
                    else field_proto.LABEL_OPTIONAL
                ),
                type=scalar_types.get(type_name, field_proto.TYPE_MESSAGE),
            )
            if type_name not in scalar_types:
                field.type_name = f".Parsimony.{type_name}"

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(file_proto.SerializeToString())
    descriptor = pool.FindMessageTypeByName("Parsimony.data")
    return ptars.HandlerPool([descriptor.file]).get_for_message(descriptor)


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
    condensed_nodes_df: pl.DataFrame,
) -> pl.DataFrame:
    """Expand placeholder leaves into the identical samples they stand for.

    Follows UShER's `Tree::uncondense_leaves`: a placeholder without mutations
    becomes its first sample, with remaining samples added as its siblings; a
    placeholder with mutations is kept as parent to all of its samples.

    Implementation detail for `alifestd_from_usher_mat_polars`.
    """
    phylogeny_df = phylogeny_df.join(
        condensed_nodes_df,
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
    mat_file: typing.BinaryIO,
    *,
    clade_names: typing.Sequence[str] = (),
    create_ancestor_list: bool = False,
    dtype_id: typing.Optional[pl.datatypes.DataType] = pl.Int64,
    uncondense: bool = True,
) -> pl.DataFrame:
    """Convert an UShER mutation-annotated tree to a phylogeny dataframe.

    Reads an UShER mutation-annotated tree (MAT) protobuf file and returns a
    polars DataFrame in alife standard format with columns: id, ancestor_id,
    taxon_label, origin_time_delta, branch_length, num_mutations, and
    mutations. Includes a column for each clade annotation slot, if any, and
    optionally includes ancestor_list.

    Requires optional dependencies `ptars` and `protobuf`, which may be
    installed via ``python -m pip install phyloframe[usher]`` (Python 3.11+
    only).

    Parameters
    ----------
    mat_file : binary file object
        UShER mutation-annotated tree protobuf file (i.e., ``.pb``), opened
        for reading in binary mode. Compressed files (i.e., ``.pb.gz``)
        should be opened with decompression, e.g., ``gzip.open``.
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
    handler = _make_usher_mat_handler()

    logging.info("decoding mutation-annotated tree protobuf...")
    whole_df = pl.from_arrow(handler.list_to_record_batch([mat_file.read()]))

    # the newick parser assigns ids in preorder traversal order, which is
    # also the order of per-node entries --- so, entry index equals node id
    logging.info("parsing newick tree...")
    phylogeny_df = alifestd_from_newick_polars(
        whole_df["newick"][0],
        allow_forest=False,
    )

    logging.info("formatting mutations...")
    node_mutations_df = (
        whole_df.select(pl.col("node_mutations").explode())
        .drop_nulls()
        .unnest("node_mutations")
    )
    if len(node_mutations_df) != len(phylogeny_df):
        raise ValueError(
            f"mutation-annotated tree has {len(node_mutations_df)} mutation "
            f"lists but {len(phylogeny_df)} nodes",
        )
    phylogeny_df = phylogeny_df.hstack(
        node_mutations_df.select(
            pl.col("mutation")
            .list.len()
            .cast(pl.UInt32)
            .alias("num_mutations"),
            _format_mutations(pl.col("mutation")).alias("mutations"),
        ),
    )

    logging.info("setting up clade annotations...")
    metadata_df = (
        whole_df.select(pl.col("metadata").explode())
        .drop_nulls()
        .unnest("metadata")
    )
    if len(metadata_df):
        if len(metadata_df) != len(phylogeny_df):
            raise ValueError(
                f"mutation-annotated tree has {len(metadata_df)} clade "
                f"annotation entries but {len(phylogeny_df)} nodes",
            )
        num_slots = metadata_df["clade_annotations"].list.len().max()
        column_names = [
            *clade_names[:num_slots],
            *(
                f"clade_annotation_{i}"
                for i in range(len(clade_names), num_slots)
            ),
        ]
        if column_names:
            phylogeny_df = phylogeny_df.hstack(
                metadata_df.select(
                    pl.col("clade_annotations")
                    .list.get(i, null_on_oob=True)
                    .replace("", None)
                    .alias(column_name)
                    for i, column_name in enumerate(column_names)
                ),
            )
    else:
        logging.info("... none present!")

    condensed_nodes_df = (
        whole_df.select(pl.col("condensed_nodes").explode())
        .drop_nulls()
        .unnest("condensed_nodes")
    )
    if uncondense and len(condensed_nodes_df):
        logging.info(
            f"uncondensing {len(condensed_nodes_df)} placeholder leaves...",
        )
        phylogeny_df = _uncondense_leaves(phylogeny_df, condensed_nodes_df)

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
    opener = gzip.open if args.input_file.endswith(".gz") else open
    with opener(args.input_file, "rb") as mat_file, log_context_duration(
        "phyloframe.legacy.alifestd_from_usher_mat_polars", logging.info
    ):
        logging.info("converting from mutation-annotated tree format...")
        phylogeny_df = alifestd_from_usher_mat_polars(
            mat_file,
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
