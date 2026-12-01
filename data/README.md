# Download and load the paper datasets

Run these commands from the repository root with the project environment active. Set `LHF_DATA` to an absolute directory with enough space for raw downloads and processed arrays. Paths in the last column can be passed directly to the training commands.

```bash
export LHF_DATA="$HOME/datasets/learned-handed-frames"
mkdir -p "$LHF_DATA/raw"
```

| Paper experiment | Training data | Trainer argument |
| --- | --- | --- |
| Chignolin, all five backbones | 93-heavy-atom CLN025 coordinates, 70% L and 30% D in every split | `--data "$LHF_DATA/chignolin"` |
| QM9, EDM and JODO | Same 130,831 explicit-hydrogen molecules for both. JODO also reads SDF bonds and formal charges | `--datadir "$LHF_DATA"` |
| GEOM-Drugs, EDM | Up to 30 low-energy conformers per molecule | `--datadir "$LHF_DATA/geom_edm"` |
| GEOM-Drugs, JODO | One lowest-energy conformer with its chemical graph per molecule | `--datadir "$LHF_DATA/geom_jodo"` |

## Chignolin (CLN025)

Request the CLN025 trajectory and matching topology for Lindorff-Larsen et al., *How Fast-Folding Proteins Fold*, from D. E. Shaw Research at `trajectories@deshawresearch.com`. Specify the 106 µs, 340 K simulation of YYDPETGTWY. Preserve the acquisition order and select one frame every 200 ps, which gives 530,000 frames. [Original study](https://doi.org/10.1126/science.1208351) · [D. E. Shaw Research](https://www.deshawresearch.com/resources.html)

The input to the splitter is an ordered float array of shape `(530000, 93, 3)` in ångströms and a matching heavy-atom PDB. If you have the authors’ aligned `chignolin_106us_200ps_heavy_aligned.npy` and `cln025_heavy.pdb`, put them in a local directory and point `CLN_COORDS` and `CLN_PDB` below to them. For downloaded trajectory segments, export the whole, unwrapped protein with matching PDB topology and 200 ps spacing, keeping peptide atoms in trajectory order. Convert DCD or XTC segments with MDTraj. Replace the PDB and segment names below with your local paths and list all segments in chronological order.

```bash
python -m pip install mdtraj
python -m data.processing.chignolin_trajectory \
  --topology "$LHF_DATA/raw/cln025_protein.pdb" \
  --segments "$LHF_DATA/raw/part-000.dcd" "$LHF_DATA/raw/part-001.dcd" \
  --out "$LHF_DATA/cln_aligned"

CLN_COORDS="$LHF_DATA/cln_aligned/heavy_aligned.npy"
CLN_PDB="$LHF_DATA/cln_aligned/cln025_heavy.pdb"
```

The converter extracts the 93 protein heavy atoms and converts nanometers to ångströms. The paper inputs were Cα-aligned to a folded reference. Pass `--reference /path/to/folded_heavy.pdb` to align against that frame if available. The default aligns to the first trajectory frame and yields a new preprocessing realization. All atom labels, sequence, connectivity and native stereocenters must agree with the selected topology.

```bash
python -m data.processing.chignolin_native \
  --trajectory "$CLN_COORDS" --pdb "$CLN_PDB" --out "$LHF_DATA/chignolin_native"
python -m data.processing.chignolin \
  --source-dir "$LHF_DATA/chignolin_native" --pdb "$CLN_PDB" \
  --atom-info "$LHF_DATA/chignolin_native/chignolin_atom_info.npy" \
  --out "$LHF_DATA/chignolin"
```

The first step reproduces the seed-42 train/holdout split and holdout shuffle. It writes 424,000 training, 53,000 validation and 53,000 test frames. The second step subtracts each frame’s centroid. It reflects the x coordinate of every atom in 30% of frames selected separately within train, validation and test with seeds 42, 43 and 44. The train-only geometry calibration uses the first 10,000 native training frames. `prepared.json` records counts and hashes. The loader reads `train.npy`, `valid.npy`, `test.npy` and `topology.json`. The reflection flags are diagnostic.

```bash
python - <<'PYTHON'
import os
from pathlib import Path
import numpy as np

root = Path(os.environ["LHF_DATA"]) / "chignolin"
print(np.load(root / "train.npy", mmap_mode="r").shape,
      np.load(root / "train_reflected.npy").mean())
PYTHON
# (424000, 93, 3) 0.3
```

## QM9

Build the EDM splits first for either backbone. The preprocessor downloads QM9 coordinates, the uncharacterized-molecule list and thermochemical reference values from Figshare. It excludes the 3,054 uncharacterized entries, uses the seed-0 EDM partition, and keeps hydrogens. [Original QM9 dataset](https://doi.org/10.6084/m9.figshare.c.978904) · [EDM](https://github.com/ehoogeboom/e3_diffusion_for_molecules)

The three Figshare files below can also be staged manually in `$LHF_DATA/qm9` before running the same command.

| File | Bytes | Publisher MD5 | Download |
| --- | ---: | --- | --- |
| `dsgdb9nsd.xyz.tar.bz2` | 86,144,227 | `ad1ebd51ee7f5b3a6e32e974e5d54012` | [Molecular geometries](https://ndownloader.figshare.com/files/3195389) |
| `uncharacterized.txt` | 486,752 | `a361887bacb427b8a0ce7903d92a53b4` | [Exclusion list](https://ndownloader.figshare.com/files/3195404) |
| `atomref.txt` | 964 | `2d30b2df8329d8fd805c0a4d158a0a0f` | [Atom reference energies](https://ndownloader.figshare.com/files/3195395) |

```bash
python -m data.processing.qm9 --datadir "$LHF_DATA"
```

The output is `$LHF_DATA/qm9/{train,valid,test}.npz` with 100,000, 17,748 and 13,083 molecules. Load EDM with `--dataset qm9`. For JODO, add exact chemical graphs from the original SDF. The command fetches `qm9.zip` when the SDF is missing. If you already have `gdb9.sdf`, place it under `$LHF_DATA/raw/qm9_sdf/`. [PyTorch Geometric QM9 source and download URL](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/datasets/qm9.html)

```bash
python -m data.processing.qm9_jodo \
  --base-root "$LHF_DATA/qm9" --raw-root "$LHF_DATA/raw/qm9_sdf" \
  --output "$LHF_DATA/qm9_jodo_graphs" --download-if-missing
```

The builder checks molecule IDs, atom order and coordinates against the EDM splits and writes one matching graph NPZ per split. Keep `qm9` and `qm9_jodo_graphs` side by side. Load both with `--dataset qm9_jodo`.

## GEOM-Drugs for EDM

Download the crude MessagePack release and the authors’ original EDM split permutation. The Dataverse archive is 42,687,717,910 bytes with MD5 `7778e84c50b7cde755cca670d1f75091`. Allow additional space for its unpacked contents and the dense processed array. The reference conformer extractor builds the atom array in memory. Use a high-memory machine. [GEOM dataset and file descriptions](https://github.com/learningmatter-mit/geom) · [EDM data instructions and split](https://github.com/ehoogeboom/e3_diffusion_for_molecules/tree/main/data/geom)

```bash
mkdir -p "$LHF_DATA/raw/edm_geom" "$LHF_DATA/geom_edm"
curl --fail --location --continue-at - \
  --output "$LHF_DATA/raw/drugs_crude.msgpack.tar.gz" \
  https://dataverse.harvard.edu/api/access/datafile/4360331
tar -xzf "$LHF_DATA/raw/drugs_crude.msgpack.tar.gz" -C "$LHF_DATA/raw/edm_geom"
curl --fail --location --output "$LHF_DATA/geom_edm/geom_permutation.npy" \
  https://raw.githubusercontent.com/ehoogeboom/e3_diffusion_for_molecules/main/data/geom/geom_permutation.npy
GEOM_MSGPACK=$(find "$LHF_DATA/raw/edm_geom" -name drugs_crude.msgpack -type f)
python -m data.processing.geom_edm \
  --data-dir "$LHF_DATA/geom_edm" --data-file "$GEOM_MSGPACK"
```

The command verifies the published permutation’s SHA-256 and checks that its length matches all 6,922,516 retained conformers. It writes `geom_drugs_30.npy` (conformer ID, atomic number and xyz), `geom_drugs_n_30.npy` (atom counts) and the SMILES list. Load the arrays with `--dataset geom`. The loader applies the permutation and takes its first 10% for validation, next 10% for test, and remainder for training, with floor rounding for each 10% slice.

## GEOM-Drugs for JODO

Download `data.zip` from the JODO authors’ processed dataset release. The archive is 717,969,595 bytes with MD5 `4637e87b210fb63a1b13c9f70c7a6a86`. The original PyTorch archive contains PyTorch Geometric and RDKit objects. Use the authors’ archive and install PyTorch Geometric for the one-time conversion. The resulting tensor cache uses the original molecule-level split. [JODO data instructions](https://github.com/GRAPH-0/JODO#dataset) · [Processed datasets on Zenodo](https://zenodo.org/records/7966493)

```bash
python -m pip install torch-geometric
mkdir -p "$LHF_DATA/geom_jodo"
curl --fail --location --continue-at - --output "$LHF_DATA/raw/jodo-data.zip" \
  https://zenodo.org/records/7966493/files/data.zip
unzip -n -j "$LHF_DATA/raw/jodo-data.zip" \
  'data/geom/data_geom_drug_1.pt' 'data/geom/split_dict_geom_drug_1.pt' -d "$LHF_DATA/geom_jodo"
python -m data.processing.geom_jodo --data-dir "$LHF_DATA/geom_jodo"
```

Load with `--dataset geom_jodo`. Keep `data_geom_drug_1_tensors.pt` and `split_dict_geom_drug_1.pt` together. Read split sizes and atom/bond summaries in `geom_jodo_manifest.json`. For the paper’s geometry MMD evaluator, extract the matching QM9 or GEOM held-out reference from the same archive. Use these files for EDM and JODO.

```bash
mkdir -p "$LHF_DATA/jodo_reference/QM9" "$LHF_DATA/jodo_reference/geom"
unzip -n -j "$LHF_DATA/raw/jodo-data.zip" 'data/QM9/target_geometry_stat.pk' \
  -d "$LHF_DATA/jodo_reference/QM9"
unzip -n -j "$LHF_DATA/raw/jodo-data.zip" 'data/geom/target_geometry_stat.pk' \
  -d "$LHF_DATA/jodo_reference/geom"
```

Pass the appropriate extracted file to the geometry evaluator using `--reference`.

See the [molecular training guide](../shared_training/molecular/README.md) and [Chignolin training guide](../shared_training/chignolin/README.md) for the full training and sampling commands.
