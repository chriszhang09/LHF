"""Diffusion configuration and migration of historical checkpoint arguments.

Only state-dictionary diffusion checkpoints are supported. Historical frame
option names are read here so trained diffusion weights remain usable.
"""


def normalize_diffusion_args(args):
    model = getattr(args, "probabilistic_model", "diffusion")
    if model not in {"edm_diffusion", "jodo_diffusion"}:
        raise ValueError(
            f"Unsupported model {model!r}; this release supports EDM and JODO diffusion"
        )
    migrations = {
        "prior": ("si_prior", "gaussian"),
        "frame_scale": ("si_frame_scale", 2.0),
        "frame_atom_noise_scale": ("si_frame_atom_noise_scale", 1.0),
        "rotate_coordinates_by_frame": ("si_rotate_coordinates_by_frame", None),
        "no_validation_generation": ("no_si_validation_generation", False),
    }
    for current, (legacy, default) in migrations.items():
        if not hasattr(args, current):
            setattr(args, current, getattr(args, legacy, default))
    if args.prior is None:
        args.prior = "gaussian"
    if args.prior not in {"gaussian", "haar_frame", "o3_frame"}:
        raise ValueError("Diffusion supports gaussian, haar_frame, or o3_frame priors")
    if model == "diffusion" and args.prior != "gaussian":
        raise ValueError("Use edm_diffusion for fixed Haar-frame conditioning")
    if not hasattr(args, 'frame_conditioning'):
        args.frame_conditioning = 'haar'
    if args.frame_conditioning not in {'haar', 'lhf_gen'}:
        raise ValueError('Unknown frame_conditioning model structure')
    if args.frame_conditioning != 'haar':
        if model not in {'edm_diffusion', 'jodo_diffusion'} or args.prior != 'haar_frame':
            raise ValueError('LHF models require EDM or JODO diffusion and prior haar_frame')
        if model == 'jodo_diffusion' and args.frame_conditioning != 'lhf_gen':
            raise ValueError('Joint JODO currently supports only clean lhf_gen frames')
        if args.rotate_coordinates_by_frame:
            raise ValueError('LHF models require unrotated physical coordinates')
        args.rotate_coordinates_by_frame = False
        if getattr(args, 'aib9_target_canonicalization', 'none') != 'none':
            raise ValueError('LHF models require target canonicalization none')
        if model == 'edm_diffusion' and args.frame_conditioning == 'lhf_gen' and not getattr(args, 'include_charges', True) and getattr(args, 'dataset', None) != 'geom':
            raise ValueError('Clean lhf_gen requires atomic-number charges')
    if getattr(args, "chiral_prior_fold", None) is None:
        args.chiral_prior_fold = False
    if args.chiral_prior_fold and model != "diffusion":
        raise ValueError(
            "The terminal fold diagnostic only applies to original Gaussian diffusion"
        )
    return args
