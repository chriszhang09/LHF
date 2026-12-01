"""Train one of the four molecular generation configurations in Appendix E."""

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["qm9", "geom"], required=True)
    parser.add_argument("--backbone", choices=["edm", "jodo"], required=True)
    parser.add_argument("--datadir", required=True)
    parser.add_argument("--baseline", action="store_true", help="Train the unconditioned backbone")
    options, overrides = parser.parse_known_args()
    is_jodo = options.backbone == "jodo"
    is_geom = options.dataset == "geom"
    name = f"{options.backbone}_{options.dataset}_" + ("base" if options.baseline else "lhf")
    command = [
        sys.executable, "-m", "shared_training.molecular.train",
        "--dataset", options.dataset + ("_jodo" if is_jodo else ""),
        "--datadir", options.datadir,
        "--model", "jodo_joint_dgt" if is_jodo else "egnn_dynamics",
        "--probabilistic_model", options.backbone + "_diffusion",
        "--exp_name", name, "--diffusion_steps", "1000",
        "--nf", "384" if is_jodo and is_geom else "256",
        "--batch_size", "16" if is_jodo and is_geom else "64",
        "--checkpoint_save_epochs", "1" if is_geom else "20",
        "--test_epochs", "3" if is_geom else "20", "--ema_save_epochs", "0",
        "--seed", "42", "--loader_seed", "42", "--dp", "False",
        "--no_train_visualization", "--no_validation_generation", "--no_wandb",
    ]
    if is_jodo:
        width = "96" if is_geom else "64"
        command += [
            "--n_layers", "10" if is_geom else "8", "--jodo_heads", "16",
            "--jodo_edge_nf", width, "--jodo_distance_nf", width,
            "--jodo_mlp_ratio", "4" if is_geom else "2",
            "--jodo_spatial_cutoff", "3" if is_geom else "2",
            "--lr", "0.0002", "--lr_warmup_steps", "100000",
            "--adaptive_grad_clip_max", "20" if is_geom else "10",
            "--max_train_steps", "1500000", "--n_epochs", "10000",
            "--diffusion_noise_schedule", "cosine", "--normalize_factors", "[1,4,4]",
            "--ema_decay", "0.999", "--data_augmentation", "False",
        ]
    else:
        command += [
            "--n_layers", "4" if is_geom else "9", "--lr", "0.0001",
            "--n_epochs", "3000", "--diffusion_noise_schedule", "polynomial_2",
            "--diffusion_noise_precision", "0.00001", "--diffusion_loss_type", "l2",
            "--attention", "True", "--tanh", "True", "--normalize_factors", "[1,4,10]",
            "--include_charges", "False" if is_geom else "True", "--ema_decay", "0.9999",
        ]
    if options.baseline:
        command += ["--prior", "gaussian"]
    else:
        command += [
            "--prior", "haar_frame", "--frame_conditioning", "lhf_gen",
            "--no_rotate_coordinates_by_frame", "--frame_scale", "2",
            "--frame_hidden", "64", "--frame_regularization_weight", "0",
        ]
        if is_geom and not is_jodo:
            command += ["--frame_encoder", "multichannel_egnn", "--frame_encoder_layers", "5",
                        "--frame_vector_channels", "8"]
        if not is_geom and not is_jodo:
            command += ["--frame_fallback_mode", "atom_triplet"]
    subprocess.run(command + overrides, check=True)


if __name__ == "__main__":
    main()
