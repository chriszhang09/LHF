# Molecular generation with EDM and JODO

The four configurations in Appendix E train on QM9 or GEOM-Drugs. EDM learns coordinates and atom features. JODO also learns chemical bonds and formal charges. Each LHF model learns a frame from a clean molecule and conditions the denoiser on three ordered nodes at radius 2. Sampling holds the identity frame fixed throughout each trajectory. The resulting archive contains the physical atoms. The original molecular run manifests describe sampling with one random Haar frame per trajectory. These instructions use the identity-frame sampler specified in the manuscript, so the same seed can yield different Cartesian coordinates from an archived sample.

Run the commands from the repository root after installing the dependencies and preparing the data. The guide uses `LHF_DATA` for the directory containing your local datasets. [Download and prepare the datasets](../../data/README.md).

## Training

| Dataset and model | Frame encoder | Denoiser | Batch size | Paper EMA epoch label |
|---|---|---|---:|---:|
| QM9, EDM | 7-element MLP, width 64 | EGNN, 9 layers, width 256 | 64 | 1240 |
| QM9, JODO | 7-element MLP, width 64 | DGT, 8 blocks, width 256 | 64 | 400 |
| GEOM-Drugs, EDM | 5-layer EGNN, 64 scalar features, 8 vector channels | EGNN, 4 layers, width 256 | 64 | 15 |
| GEOM-Drugs, JODO | 16-element MLP, width 64 | DGT, 10 blocks, width 384 | 16 | 75 |

Choose one command. The GEOM EDM loader uses up to 30 conformers per molecule, while the GEOM JODO loader uses the one-conformer graph split.

```bash
python -m shared_training.molecular.paper --dataset qm9 --backbone edm --datadir "$LHF_DATA"
python -m shared_training.molecular.paper --dataset qm9 --backbone jodo --datadir "$LHF_DATA"
python -m shared_training.molecular.paper --dataset geom --backbone edm --datadir "$LHF_DATA/geom_edm"
python -m shared_training.molecular.paper --dataset geom --backbone jodo --datadir "$LHF_DATA/geom_jodo"
```

Add `--baseline` to train the corresponding Gaussian model. The launcher accepts overrides such as `--device cuda`, `--batch_size 16`, `--exp_name my_run` or `--n_epochs 1`. Use `python -m shared_training.molecular.train --help` for all trainer options. The launcher stores run artifacts in `outputs/{backbone}_{dataset}_{lhf|base}/`. Each periodic checkpoint directory includes model weights, EMA weights, saved arguments and optimizer state.

## Sampling and evaluation

Set `RUN` to a checkpoint directory from your training run. This example uses QM9 JODO epoch 400. The paper evaluates 10,000 sampled molecules. To check the pipeline locally, lower `--n_samples` first.

```bash
RUN=outputs/jodo_qm9_lhf/checkpoints/epoch_000400
OUT=outputs/jodo_qm9_lhf/epoch400_samples
python -m eval.molecular.sample --model_path "$RUN" --datadir "$LHF_DATA" \
  --n_samples 10000 --batch_size_gen 32 --seed 42 --output_dir "$OUT"
python -m eval.molecular.validate --model_path "$RUN" --datadir "$LHF_DATA" --batch_size 32
python -m eval.molecular.score "$OUT/generated_samples.pt" --output "$OUT/paper_graph_metrics.json"
python -m eval.molecular.geometry "$OUT/generated_samples.pt" \
  --reference "$LHF_DATA/jodo_reference/QM9/target_geometry_stat.pk" --output "$OUT/geometry.json"
```

For GEOM, pass the same `--datadir` used for training and the corresponding GEOM reference to the geometry command. Set `--reference` to the actual location of the official JODO held-out geometry statistics. An alternative is an SDF containing the official held-out molecules, with their bonds, all hydrogens and 3D conformers. The geometry command enumerates their reference measurements in memory.

The sampler writes `generated_samples.pt` and routine training-protocol metrics. For the table protocol, `score` runs the archived JODO reference routines and reports fractions. It computes coordinate-inferred graph metrics for both models, plus generated-bond and formal-charge metrics for JODO. Validity, valid-and-connected and valid-and-unique each use all generated molecules as their denominator.

The geometry evaluator uses generated bonds for JODO and infers them from coordinates for EDM. It evaluates all samples, enumerates eight predefined types per family and caps each distribution at 20,000 observations per type. The reported means are unweighted over types observed on both sides. The five Gaussian kernels follow the JODO biased squared MMD estimator. This implementation accumulates in float64 blocks, which can produce small rounding differences from the original float32 evaluator.

## Dataset-free verification

```bash
python -m shared_training.molecular.smoke
```

The CPU smoke test generates temporary synthetic inputs and exercises training, checkpoint loading, sampling, graph metrics and validation for both backbones and datasets with Gaussian and learned-frame conditioning. It prints the temporary results directory.

The DGT implementation and reference evaluation routines are adapted from GRAPH-0/JODO. [JODO source and revision](../../backbones/molecular/third_party/jodo/UPSTREAM_REVISION) · [JODO license](../../backbones/molecular/third_party/jodo/LICENSE).
