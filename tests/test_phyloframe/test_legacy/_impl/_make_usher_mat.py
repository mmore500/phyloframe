import io
import typing

# Serialized FileDescriptorProto compiled from UShER's parsimony.proto, kept
# independent of the reader's own schema definition as a cross-check; see
# https://github.com/yatisht/usher/blob/master/parsimony.proto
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
