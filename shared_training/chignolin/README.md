# Chignolin conformer generation

The fixed-topology experiment trains a coordinate diffusion model on CLN025, a ten-residue peptide with 93 heavy atoms. Each data split contains 70% native conformations and 30% whole-peptide reflections. Refer to the [data guide](../../data/README.md) to obtain and prepare the trajectory. Run commands below from the repository root.

## Environment and offline check

The EGNN smoke test requires NumPy and PyTorch. Preparing the trajectory and loading the evaluation utilities also uses RDKit. The radius-based models use PyTorch Geometric and its compiled radius-search kernel. Equiformer V1 and V3 also use `torch-scatter` and e3nn. The commands below are for a Linux CPU environment with Python 3.11. For CUDA 12.1, use `cu121` in both wheel URLs. For macOS or another PyTorch build, use the instructions for that platform. [PyTorch 2.5.1 installation options](https://pytorch.org/get-started/previous-versions/#v251) · [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html)

```bash
python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'numpy<2' rdkit
python -m shared_training.chignolin.smoke
```

For the four radius-graph models, install the extensions for your PyTorch build.

```bash
python -m pip install 'torch-geometric==2.6.1' 'e3nn==0.6.0'
python -m pip install 'torch-cluster==1.6.3' 'torch-scatter==2.1.2' \
  -f 'https://data.pyg.org/whl/torch-2.5.0+cpu.html'
python -m shared_training.chignolin.smoke --backbone all --method all
```

The smoke run performs a gradient update and samples an eight-step trajectory from random coordinates and a synthetic chain graph. It checks the LHF encoder gradient, the identity sampling frame and the shape and finiteness of the generated physical coordinates.

## Train and resume

Choose one backbone and one method per run. Methods are `base` (the backbone’s physical graph), `extra_edges` (564 additional directed physical edges) and `lhf` (three ordered frame nodes with 564 auxiliary edges). All variants train on the same fixed atom attributes and coordinate-only loss.

| Backbone option | Physical graph | Blocks | Updates in Table 1 |
| --- | --- | ---: | ---: |
| `egnn` | One- and two-bond neighbors, 468 directed physical edges | 6 | 300,000 |
| `painn` | Noisy-coordinate radius graph, 6 Å | 4 | 100,000 |
| `ewald_painn` | Same local graph plus a physical-atom Fourier update | 4 | 100,000 |
| `equiformer_v1` | Noisy-coordinate radius graph, 4 Å, O(3) attention | 4 | 50,000 |
| `equiformer_v3` | Noisy-coordinate radius graph, 4 Å, SE(3) attention | 4 | 50,000 |

EGNN chooses the additional physical edges by chemical hop distance with a fixed tie-breaking seed. The other backbones select the nearest missing physical pairs in the current noisy geometry. The clean encoder supplies the LHF axes during training. This release implements the paper’s Section 4.3 sampler, holding the identity frame fixed during generation. Earlier Chignolin implementations sampled one Haar SO(3) frame per trajectory. The two sampling conventions consume different random draws and can produce different sample coordinates at the same seed.

```bash
python -m shared_training.chignolin.train \
  --backbone egnn --method lhf --data "$LHF_DATA/chignolin" \
  --device cuda --out runs/chignolin/egnn-lhf
```

The command applies the selected backbone’s block count, optimizer-step count, and microbatch size automatically. Defaults include 256 hidden features, a batch of 32, seed 42, 200 diffusion steps, and a 4 Å coordinate scale. Equiformer V3 accumulates eight microbatches of four. The trainer validates the prepared split hashes at startup and uses `train.npy` on the selected device. Use `--resume runs/chignolin/egnn-lhf/checkpoint.pt` with the same model and training settings to restore the optimizer, EMA and random generators.

## Sample and evaluate

Training writes the final EMA ensemble, geometry statistics and model state under the run’s `milestones/` directory. The sampling CLI defaults to the checkpoint’s generation batch size. To reproduce a milestone ensemble, use the same seed, batch size, device and software versions. To draw a new ensemble and score it, use the following command.

```bash
python -m eval.chignolin.sample --checkpoint runs/chignolin/egnn-lhf/checkpoint.pt \
  --data "$LHF_DATA/chignolin" --out runs/chignolin/egnn-lhf/table1 \
  --device cuda --count 10000 --seed 10042
```

To score an existing NumPy array of shape `(samples, 93, 3)` in Å, use the calibrated topology produced during data preparation.

```bash
python -m eval.chignolin.metrics --samples runs/chignolin/egnn-lhf/table1/samples.npy \
  --topology "$LHF_DATA/chignolin/topology.json" --out runs/chignolin/egnn-lhf/metrics.json
```

The JSON field `coordination_all` gives the fraction of all samples with nine reliable, uniformly L or uniformly D α-carbon signs. `L_fraction_within_coordinated` gives the all-L proportion among those homochiral conformations. Multiply these fractions by 100 for the percentages in Table 1. Per-pattern JSON keys use `R` for the inverted D-amino-acid configuration.

`geometry_valid_rate` uses all samples as its denominator. Preparation derives native reference signs, median bond lengths and median bond angles from the first 10,000 unreflected training conformations. Geometry checks cover all 98 bonds (error < 0.2 Å), all 136 angles (error < 25°), steric clashes, best-fit plane deviations (< 0.2 Å) and the magnitudes and threonine consistency of the signed chiral volumes. The volume magnitude threshold is 0.15. Homochirality and validity each use the full generated ensemble as their denominator.

See the [upstream model sources and license notices](../../backbones/chignolin/SOURCES.md).
