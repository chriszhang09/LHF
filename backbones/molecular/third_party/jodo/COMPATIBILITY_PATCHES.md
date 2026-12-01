# Compatibility-only patches

The source is pinned to `GRAPH-0/JODO` commit
`0e6326a6b8d8ad027b3fbf3ddfd5065133a36693`.

The following compatibility changes are applied without changing tensor math or model
parameters:

1. `models/layers.py` corrects the `propagate_type` annotations required by
   modern PyTorch Geometric's generated `MessagePassing.propagate` signature.
2. `models/mol_gnn.py` falls back to
   `torch_geometric.utils.scatter` when the separately compiled
   `torch_scatter` package is unavailable. The used reduction is additive.

The public package includes the DGT model, collator, and evaluation routines used by the molecular workflows. Graph transforms retain the upstream EdgeCom channel order.

## Optional frame-connectivity adaptation

The retained `DGT_concat.forward` also accepts an optional `force_extra_adj`
mask. When supplied by the frame wrapper, it sets both structural attention
adjacencies to one on valid frame-involving edges. The original behavior is
unchanged when the argument is absent. This is an intentional architectural
adaptation, not a compatibility-only patch. It applies after constructing the
adjacencies from the self-conditioned chemical graph and spatial distances,
so self-conditioning cannot disconnect the frame. Physical pair locality is
unchanged. The controlling option is `--jodo_frame_fully_connected True`.


The publication cleanup removes the unused `CDGS` architecture and its package
export. The retained `DGT_concat` implementation and learned parameter keys are
unchanged.
