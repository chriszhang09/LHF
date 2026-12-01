"""EDM epsilon diffusion with a learned clean frame and identity-frame sampling."""
from backbones.molecular.diffusion.edm_direct_diffusion import EnEDMFrameDiffusion
from backbones.molecular.diffusion.learned_frames import LearnedCleanFrameMixin


class EnLHFCleanFrameDiffusion(LearnedCleanFrameMixin, EnEDMFrameDiffusion):
    """Optimize the native EDM loss through the clean frame encoder."""
