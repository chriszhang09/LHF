# Learned Handed Frames for Chirality-Aware Equivariant Molecular Diffusion

**Chengyi Zhang, Xuanxi Zhang, and Weizhou Wang** · Chengyi Zhang and Xuanxi Zhang contributed equally.

[Read the paper on arXiv (2612.02346)](https://arxiv.org/abs/2612.02346)

This repository implements learned handed frames (LHF) for Chignolin conformer generation and molecular generation on QM9 and GEOM-Drugs. During training, an encoder learns a right-handed frame from each clean structure. Three ordered nodes represent that frame in the denoiser. During sampling, the denoiser uses a fixed identity frame and returns the physical atoms.

## Installation

From the repository root, create a Python 3.11 environment and install the dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start

Run one training update and sample coordinates on a small synthetic graph with the Chignolin EGNN. This example runs on CPU and generates its own inputs.

```bash
python -m shared_training.chignolin.smoke
```

## Data preprocessing

Choose a local directory for downloaded data. For QM9 with EDM, the following command downloads the source files, keeps explicit hydrogens, and writes the training, validation, and test splits under `$LHF_DATA/qm9/`.

```bash
export LHF_DATA="$HOME/datasets/learned-handed-frames"
python -m data.processing.qm9 --datadir "$LHF_DATA"
```

QM9 with JODO also requires bond and formal-charge labels from the source SDF. On GEOM-Drugs, EDM uses up to 30 conformers per molecule and JODO uses one. For Chignolin, request the CLN025 trajectory from D. E. Shaw Research before preparing the reflected splits. The dataset guide gives the download sources, preprocessing commands, and loader paths for each experiment. [Dataset guide](data/README.md)

## Training

Train LHF-EDM on the QM9 splits prepared above. The preset uses the paper’s nine-layer EGNN and saves checkpoints under `outputs/edm_qm9_lhf/checkpoints/`. Add `--baseline` to train the corresponding unconditioned model.

```bash
python -m shared_training.molecular.paper --dataset qm9 --backbone edm --datadir "$LHF_DATA"
```

- **QM9 and GEOM-Drugs** support EDM and JODO. The molecular guide lists all four training presets and the checkpoint used for each paper result. [Molecular training guide](shared_training/molecular/README.md)
- **Chignolin** supports EGNN, PaiNN, Ewald PaiNN, and Equiformer V1 and V3. The guide covers backbone dependencies and the baseline, edge-matched, and LHF settings. [Chignolin training guide](shared_training/chignolin/README.md)

## Evaluation

Generate molecules from a trained checkpoint, then score the saved samples. This example uses the QM9 LHF-EDM checkpoint from epoch 1,240 and draws 100 molecules. Use `--n_samples 10000` for the paper’s evaluation sample count.

```bash
RUN=outputs/edm_qm9_lhf/checkpoints/epoch_001240
OUT=outputs/edm_qm9_lhf/samples

python -m eval.molecular.sample --model_path "$RUN" --datadir "$LHF_DATA" \
  --n_samples 100 --batch_size_gen 32 --seed 42 --output_dir "$OUT"
python -m eval.molecular.score "$OUT/generated_samples.pt" --output "$OUT/graph_metrics.json"
```

For EDM, graph scores use bonds inferred from coordinates. JODO also supports scoring its generated bonds. Chignolin evaluation measures homochirality across nine stereocenters, the L/D ratio among homochiral conformations, and geometric validity. [Evaluation guide](eval/README.md)

## Acknowledgements

The molecular generators build on EDM and JODO. The Chignolin implementations include components from OCP, EwaldMP, Equiformer, and Equiformer V3. [Licenses](LICENSE) · [Chignolin source credits](backbones/chignolin/SOURCES.md) · [JODO source revision](backbones/molecular/third_party/jodo/UPSTREAM_REVISION)

## Citation

```bibtex
@misc{zhang_learned_handed_frames,
  title  = {Learned Handed Frames for Chirality-Aware Equivariant Molecular Diffusion},
  author = {Zhang, Chengyi and Zhang, Xuanxi and Wang, Weizhou},
  year = {2026},
  eprint = {2612.02346},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.02346}
}
```

[Software citation metadata](CITATION.cff)
