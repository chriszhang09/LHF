"""Clean-molecule LHF for native joint JODO; fixed identity frame at sampling."""

import torch
from rdkit import Chem

from backbones.molecular.diffusion.jodo_joint_diffusion import EnJointJODOFrameDiffusion
from backbones.molecular.diffusion.learned_frames import LearnedCleanFrameMixin


class EnLHFCleanJointJODODiffusion(LearnedCleanFrameMixin, EnJointJODOFrameDiffusion):
    """Keep one differentiable clean frame across both self-conditioning passes.

    JODO's integer field is formal charge, whereas EDM's is atomic number.
    Only clean categorical element labels are used to construct this frame.
    Sampling uses the fixed identity frame and never calls the encoder.
    """

    def __init__(self, *args, atom_decoder, **kwargs):
        super().__init__(*args, **kwargs)
        numbers = [Chem.GetPeriodicTable().GetAtomicNumber(s) for s in atom_decoder]
        if len(numbers) != self.num_classes:
            raise ValueError('JODO frame vocabulary must match categorical channels')
        if not set(numbers).issubset(set(self.frame_encoder.elements.tolist())):
            raise ValueError('JODO frame encoder is missing a dataset element')
        self.register_buffer('frame_atomic_numbers', torch.tensor(numbers, dtype=torch.long))

    def forward(self, x, h, node_mask=None, edge_mask=None, context=None):
        if self._pending_learned_frame is not None:
            raise RuntimeError('Nested learned-frame losses are unsupported')
        numbers = self.frame_atomic_numbers[h['categorical'].argmax(dim=-1)]
        frame, diagnostics = self.frame_encoder(x, numbers, node_mask)
        self.last_learned_frame_diagnostics = {
            k: v.detach() for k, v in diagnostics.items() if k != 'attention'}
        self._pending_learned_frame = frame
        try:
            # Preserve h['integer'] as formal charge and h['edge'] as bonds.
            loss = EnJointJODOFrameDiffusion.forward(
                self, x, h, node_mask, edge_mask, context)
            if self.training:
                loss = loss + self.frame_regularization_weight * diagnostics['regularization']
            return loss
        finally:
            self._pending_learned_frame = None

    def log_info(self):
        result = super().log_info()
        result.update(lhf_clean_training_frame=1, lhf_sampling_identity_frame=1,
                      lhf_frame_regularization_weight=self.frame_regularization_weight)
        return result
