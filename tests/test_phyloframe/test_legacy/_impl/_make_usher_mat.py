import io
import typing

from phyloframe.legacy._alifestd_from_usher_mat_polars import (
    _PARSIMONY_FILE_DESCRIPTOR,
)


def make_usher_mat(
    newick: str,
    node_mutations: typing.Sequence[
        typing.Sequence[typing.Tuple[int, str, str]]
    ],
    *,
    clade_annotations: typing.Sequence[typing.Sequence[str]] = (),
    condensed_nodes: typing.Mapping[str, typing.Sequence[str]] = {},
) -> io.BytesIO:
    """Create an UShER mutation-annotated tree protobuf binary file object.

    Parameters
    ----------
    newick : str
        Tree topology.
    node_mutations : sequence of sequence of tuple
        For each node, in preorder, its mutations as ``(position, par_nuc,
        mut_nuc)``, where nucleotides are given as letters and ``mut_nuc`` may
        give several letters for an ambiguous call.
    clade_annotations : sequence of sequence of str, optional
        For each node, in preorder, its clade annotations.
    condensed_nodes : mapping of str to sequence of str, optional
        Sample names stood for by each condensed placeholder leaf.
    """
    from google.protobuf import descriptor_pool, message_factory

    pool = descriptor_pool.DescriptorPool()
    pool.AddSerializedFile(_PARSIMONY_FILE_DESCRIPTOR)
    data = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("Parsimony.data"),
    )(newick=newick)

    for mutations in node_mutations:
        mutation_list = data.node_mutations.add()
        for position, par_nuc, mut_nuc in mutations:
            mutation_list.mutation.add(
                position=position,
                ref_nuc="ACGT".index(par_nuc),
                par_nuc="ACGT".index(par_nuc),
                mut_nuc=["ACGT".index(nuc) for nuc in mut_nuc],
                chromosome="NC_045512v2",
            )

    for annotations in clade_annotations:
        data.metadata.add(clade_annotations=annotations)

    for node_name, condensed_leaves in condensed_nodes.items():
        data.condensed_nodes.add(
            node_name=node_name,
            condensed_leaves=condensed_leaves,
        )

    return io.BytesIO(data.SerializeToString())
