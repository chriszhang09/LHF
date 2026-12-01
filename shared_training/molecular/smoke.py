"""Run the eight Gaussian and LHF QM9/Drugs diffusion workflows on tiny synthetic fixtures.

Usage: python -m shared_training.molecular.smoke

Each configuration trains for two epochs, reloads its checkpoint, generates
three samples in unequal batches, computes metrics, and scores validation/test
data. This checks CLI integration and output schemas, not benchmark quality.
Logs and generated artifacts are isolated in a temporary directory.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch


def main():
    repo = Path(__file__).resolve().parents[2]
    root = Path(tempfile.mkdtemp(prefix="diffusion-workflows-"))
    print(f"Smoke-test artifacts: {root}", flush=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "MPLCONFIGDIR": str(root / "matplotlib"),
        "OMP_NUM_THREADS": "1",
        "WANDB_MODE": "disabled",
    }
    # Small schema fixtures exercise the actual public CLIs, not benchmark quality.
    qm9 = root / "data/qm9"
    qm9.mkdir(parents=True)
    graphs = root / "data/qm9_jodo_graphs"
    graphs.mkdir()
    for split, size in [("train", 4), ("valid", 2), ("test", 2)]:
        positions = (
            np.random.default_rng(42).normal(size=(size, 5, 3)).astype("float32")
        )
        charges = np.tile([1, 6, 7, 8, 9], (size, 1))
        index = np.arange(size)
        np.savez(
            qm9 / f"{split}.npz",
            positions=positions,
            charges=charges,
            num_atoms=np.full(size, 5),
            index=index,
        )
        np.savez(
            graphs / f"{split}.npz",
            index=index,
            formal_charges=np.zeros_like(charges),
            edge_types=np.zeros((size, 5, 5), dtype="int64"),
        )
    geom = root / "geom"
    geom.mkdir()
    rows = []
    for i in range(10):
        for j, z in enumerate([1, 6, 7, 8, 9]):
            rows.append([i, z, j * 0.7, 0, 0])
    np.save(geom / "geom_drugs_30.npy", np.array(rows))
    np.save(geom / "geom_permutation.npy", np.arange(10))
    np.save(geom / "geom_drugs_n_30.npy", np.full(10, 5))
    jodo_geom = root / "geom_jodo"
    jodo_geom.mkdir()
    torch.manual_seed(42)
    molecules = [
        dict(
            num_atom=5,
            atom_type=torch.tensor([0, 2, 3, 4, 5]),
            pos=torch.randn(5, 3),
            fc=torch.zeros(5, dtype=torch.long),
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_type=torch.ones(2, dtype=torch.long),
        )
        for _ in range(8)
    ]
    torch.save(molecules, jodo_geom / "data_geom_drug_1_tensors.pt")
    torch.save(
        {"train": np.arange(4), "valid": np.arange(4, 6), "test": np.arange(6, 8)},
        jodo_geom / "split_dict_geom_drug_1.pt",
    )
    results = []
    for dataset, backbone, datadir in [
        ("qm9", "edm", root / "data"),
        ("qm9_jodo", "jodo", root / "data"),
        ("geom", "edm", geom),
        ("geom_jodo", "jodo", jodo_geom),
    ]:
        for prior in ["gaussian", "haar_frame"]:
            name = f"{dataset}_{prior}"
            cmd = [
                sys.executable,
                "-m", "shared_training.molecular.train",
                "--dataset",
                dataset,
                "--datadir",
                str(datadir),
                "--model",
                "jodo_joint_dgt" if backbone == "jodo" else "egnn_dynamics",
                "--probabilistic_model",
                backbone + "_diffusion",
                "--prior",
                prior,
                "--diffusion_noise_schedule",
                "cosine" if backbone == "jodo" else "polynomial_2",
                "--diffusion_steps",
                "2",
                "--nf",
                "16",
                "--n_layers",
                "1",
                "--jodo_heads",
                "4",
                "--jodo_edge_nf",
                "4",
                "--jodo_distance_nf",
                "4",
                "--jodo_dropout",
                "0",
                "--batch_size",
                "2",
                "--n_epochs",
                "2",
                "--test_epochs",
                "1",
                "--n_stability_samples",
                "3",
                "--stability_batch_size",
                "2",
                "--no_train_visualization",
                "--no_validation_generation",
                "--checkpoint_save_epochs",
                "1",
                "--ema_save_epochs",
                "0",
                "--exp_name",
                name,
                "--no_wandb",
                "--device",
                "cpu",
                "--dp",
                "False",
            ]
            if dataset == "geom":
                cmd += ["--include_charges", "False"]
            if prior == "haar_frame":
                cmd += ["--frame_conditioning", "lhf_gen", "--no_rotate_coordinates_by_frame"]
                if dataset == "geom":
                    cmd += ["--frame_encoder", "multichannel_egnn", "--frame_encoder_layers", "2", "--frame_vector_channels", "4"]
            with (root / f"{name}.log").open("w") as log:
                r = subprocess.run(
                    cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            if r.returncode:
                print((root / f"{name}.log").read_text()[-5500:])
                raise SystemExit(f"{name} training failed")
            run = root / "outputs" / name
            for module in ["evaluate", "validate"]:
                cmd = [
                    sys.executable,
                    "-m",
                    "eval.molecular." + ("sample" if module == "evaluate" else module),
                    "--model_path",
                    str(run),
                    "--device",
                    "cpu",
                ]
                cmd += (
                    [
                        "--n_samples",
                        "3",
                        "--batch_size_gen",
                        "2",
                        "--save_to_xyz",
                        "True",
                    ]
                    if module == "evaluate"
                    else ["--batch_size", "2"]
                )
                with (root / f"{name}_{module}.log").open("w") as log:
                    r = subprocess.run(
                        cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                if r.returncode:
                    print((root / f"{name}_{module}.log").read_text()[-5500:])
                    raise SystemExit(f"{name} {module} failed")
            metric = json.loads((run / "eval/metrics.json").read_text())
            scores = json.loads((run / "eval/validation.json").read_text())
            assert set(scores["scores"]) == {"valid", "test"}
            assert ("metrics_2d" in metric) == (backbone == "jodo")
            samples = torch.load(run / "eval/generated_samples.pt", weights_only=True)
            assert len(samples["x"]) == 3
            if prior == "haar_frame":
                assert samples["sampling_frame"] == "identity"
                assert samples["frame_conditioning"] == "lhf_gen"
            result = {
                "dataset": dataset,
                "prior": prior,
                "train": "pass",
                "sampling_and_metrics": "pass",
                "validation": "pass",
            }
            results.append(result)
            print(result, flush=True)
    (root / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"All eight workflows passed. Logs and outputs: {root}", flush=True)


if __name__ == "__main__":
    main()
