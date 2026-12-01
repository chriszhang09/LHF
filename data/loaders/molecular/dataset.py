from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from data.loaders.molecular.qm9.args import init_argparse
from data.loaders.molecular.qm9.collate import PreprocessQM9
from backbones.molecular.third_party.jodo.datasets.build_dataset import (
    EdgeComTransform as JoDoEdgeComTransform,
    collate_edge as jodo_collate_edge,
)
from data.loaders.molecular.qm9.utils import initialize_datasets
import os
import random
import copy

import numpy as np
import torch
from torch_geometric.data import Data


def _torch_load_full(path):
    """Load JoDo's PyG serialization across old and new PyTorch releases."""
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def _resolve_jodo_geom_files(datadir):
    configured = os.path.abspath(os.fspath(datadir))
    roots = [configured]
    if os.path.isfile(configured):
        data_candidates = [configured]
        roots = [os.path.dirname(configured)]
    else:
        data_candidates = [
            os.path.join(configured, 'data_geom_drug_1_tensors.pt'),
            os.path.join(configured, 'data_geom_drug_1_si.pt'),
            os.path.join(configured, 'data_geom_drug_1.pt'),
            os.path.join(configured, 'geom', 'data_geom_drug_1_tensors.pt'),
            os.path.join(configured, 'geom', 'data_geom_drug_1.pt'),
            os.path.join(
                configured, 'data', 'geom', 'data_geom_drug_1_tensors.pt'),
            os.path.join(configured, 'data', 'geom', 'data_geom_drug_1.pt'),
        ]
    for data_path in data_candidates:
        if not os.path.isfile(data_path):
            continue
        split_path = os.path.join(
            os.path.dirname(data_path), 'split_dict_geom_drug_1.pt')
        if not os.path.isfile(split_path):
            raise FileNotFoundError(
                'JoDo GEOM split file is missing next to the processed data: '
                f'{split_path}')
        return data_path, split_path
    raise FileNotFoundError(
        'JoDo GEOM preprocessing output was not found. Expected '
        '`data_geom_drug_1.pt` under one of: ' + ', '.join(roots))


class GeomJODOSplitDataset(torch.utils.data.Dataset):
    """View of JoDo's one-lowest-energy-conformer GEOM serialization."""

    def __init__(self, molecules, indices, transform=None):
        self.molecules = molecules
        self.perm = torch.as_tensor(indices, dtype=torch.long).reshape(-1)
        self.transform = transform
        self.num_atoms = torch.tensor([
            int(self._field(self.molecules[int(index)], 'num_atom'))
            for index in self.perm
        ], dtype=torch.long)

    @staticmethod
    def _field(molecule, name):
        if isinstance(molecule, dict):
            return molecule[name]
        return getattr(molecule, name)

    def __len__(self):
        return int(self.perm.numel())

    @staticmethod
    def _as_pyg_data(molecule):
        """Restore the upstream PyG contract after tensor-only preprocessing."""
        if isinstance(molecule, dict):
            return Data(**{
                key: copy.copy(value) for key, value in molecule.items()
            })
        return copy.copy(molecule)

    def __getitem__(self, item):
        molecule = self._as_pyg_data(
            self.molecules[int(self.perm[int(item)])])
        atom_type = self._field(molecule, 'atom_type').long()
        num_atoms = int(self._field(molecule, 'num_atom'))
        if atom_type.shape != (num_atoms,):
            raise ValueError('JoDo GEOM atom_type has an unexpected shape')
        if atom_type.min().item() < 0 or atom_type.max().item() >= 16:
            raise ValueError('JoDo GEOM atom_type lies outside [0, 15]')

        edge_index = self._field(molecule, 'edge_index').long()
        edge_types = torch.zeros(num_atoms, num_atoms, dtype=torch.long)
        edge_types[edge_index[0], edge_index[1]] = self._field(
            molecule, 'edge_type').long()
        if not torch.equal(edge_types, edge_types.transpose(0, 1)):
            raise ValueError('JoDo GEOM bond tensor is not symmetric')
        if self.transform is not None:
            molecule = self.transform(molecule)
        return molecule


class QM9JODOUpstreamDataset(torch.utils.data.Dataset):
    """Expose verified QM9 tensors through JoDo's native PyG contract."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
        self.num_atoms = dataset.data['num_atoms']
        self.perm = getattr(dataset, 'perm', None)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        molecule = self.dataset[item]
        num_atoms = int(molecule['num_atoms'])
        atom_one_hot = molecule['one_hot'][:num_atoms]
        atom_type = atom_one_hot.long().argmax(dim=-1)
        edge_types = molecule['edge_types'][:num_atoms, :num_atoms].long()
        edge_index = edge_types.nonzero(as_tuple=False).transpose(0, 1)
        edge_type = edge_types[edge_index[0], edge_index[1]]
        data = Data(
            atom_type=atom_type,
            pos=molecule['positions'][:num_atoms].float(),
            charge=molecule['charges'][:num_atoms].long(),
            fc=molecule['formal_charges'][:num_atoms].long(),
            edge_index=edge_index.long(),
            edge_type=edge_type,
            num_atom=num_atoms,
        )
        return self.transform(data)


def collate_jodo_edge(items):
    """Run JoDo's upstream ``collate_edge`` then expose EDM key aliases.

    The transform, two-axis padding, masks, and formal-charge rank are left
    exactly as returned by the vendored JoDo implementation.  Only key names
    are adapted at this boundary so the existing trainer can consume them.
    """
    batch = jodo_collate_edge(items)
    batch['one_hot'] = batch.pop('atom_one_hot')
    batch['edge_features'] = batch.pop('edge_one_hot')
    return batch


def _retrieve_jodo_geom_dataloaders(cfg):
    data_path, split_path = _resolve_jodo_geom_files(cfg.datadir)
    print(f'Loading JoDo GEOM molecules from {data_path}')
    print(f'Loading JoDo GEOM split from {split_path}')
    molecules = _torch_load_full(data_path)
    split_indices = _torch_load_full(split_path)
    expected_splits = {'train', 'valid', 'test'}
    if set(split_indices) != expected_splits:
        raise ValueError(
            'JoDo GEOM split must contain exactly train/valid/test; got '
            f'{sorted(split_indices)}')

    edge_com_transform = JoDoEdgeComTransform(
        range(16), include_aromatic=True)
    loader_seed = getattr(cfg, 'loader_seed', None)
    if loader_seed is None:
        loader_seed = getattr(cfg, 'seed', 42)
    split_offsets = {'train': 0, 'valid': 1, 'test': 2}
    loaders = {}
    for split in ('train', 'valid', 'test'):
        split_dataset = GeomJODOSplitDataset(
            molecules, split_indices[split], transform=edge_com_transform)
        sampler = None
        shuffle = split == 'train'
        if split == 'train' and getattr(cfg, 'ddp', False):
            sampler = DistributedSampler(
                split_dataset,
                num_replicas=int(cfg.world_size),
                rank=int(cfg.rank),
                shuffle=True,
                seed=int(loader_seed),
                drop_last=False,
            )
            shuffle = False
        loaders[split] = DataLoader(
            split_dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=cfg.num_workers,
            pin_memory=getattr(cfg, 'cuda', False),
            collate_fn=collate_jodo_edge,
            worker_init_fn=_seed_worker,
            generator=_loader_generator(
                int(loader_seed) + split_offsets[split]),
        )
    return loaders


def _resolve_geom_data_file(cfg):
    configured_path = os.fspath(getattr(cfg, 'datadir', 'data/geom'))
    if configured_path.endswith('.npy'):
        candidates = [configured_path]
    else:
        filename = (
            'cmcds_imb_edm.npy'
            if cfg.dataset == 'cmcds_imb_edm'
            else 'geom_drugs_30.npy')
        candidates = [os.path.join(configured_path, filename)]
    if cfg.dataset != 'cmcds_imb_edm':
        legacy_path = os.path.join('data', 'geom', 'geom_drugs_30.npy')
        if legacy_path not in candidates:
            candidates.append(legacy_path)

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        'GEOM-Drugs preprocessing output was not found. Expected one of: '
        + ', '.join(os.path.abspath(path) for path in candidates))


def _seed_worker(worker_id):
    """Seed NumPy/Python from the deterministic seed assigned by PyTorch."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _loader_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def retrieve_dataloaders(cfg):
    if cfg.dataset == 'geom_jodo':
        dataloaders = _retrieve_jodo_geom_dataloaders(cfg)
        charge_scale = None
    elif ('qm9' in cfg.dataset or
          cfg.dataset in {'fmg_chiral', 'aib9', 'chignolin'}):
        batch_size = cfg.batch_size
        num_workers = cfg.num_workers
        filter_n_atoms = cfg.filter_n_atoms
        # Initialize dataloader
        args = init_argparse('qm9')
        for sample_count in ('num_train', 'num_valid', 'num_test'):
            setattr(
                args, sample_count,
                int(getattr(cfg, sample_count, -1)))
        # data_dir = cfg.data_root_dir
        args, datasets, num_species, charge_scale = initialize_datasets(args, cfg.datadir, cfg.dataset,
                                                                        subtract_thermo=(args.subtract_thermo and cfg.dataset not in {'fmg_chiral', 'aib9', 'chignolin'} and not cfg.dataset.startswith('qm9_chiral_')),
                                                                        force_download=args.force_download,
                                                                        remove_h=cfg.remove_h)
        qm9_to_eV = {'U0': 27.2114, 'U': 27.2114, 'G': 27.2114, 'H': 27.2114, 'zpve': 27211.4, 'gap': 27.2114, 'homo': 27.2114,
                     'lumo': 27.2114}

        for dataset in datasets.values():
            dataset.convert_units(qm9_to_eV)

        if filter_n_atoms is not None:
            print("Retrieving molecules with only %d atoms" % filter_n_atoms)
            datasets = filter_atoms(datasets, filter_n_atoms)

        # Construct PyTorch dataloaders from datasets
        if cfg.dataset == 'qm9_jodo':
            edge_com_transform = JoDoEdgeComTransform(
                range(5), include_aromatic=False)
            datasets = {
                split: QM9JODOUpstreamDataset(
                    split_dataset, edge_com_transform)
                for split, split_dataset in datasets.items()
            }
            collate_fn = collate_jodo_edge
        else:
            preprocess = PreprocessQM9(load_charges=cfg.include_charges)
            collate_fn = preprocess.collate_fn
        pin_memory = getattr(cfg, 'cuda', False)
        loader_seed = getattr(cfg, 'loader_seed', None)
        if loader_seed is None:
            loader_seed = getattr(cfg, 'seed', 42)
        split_offsets = {'train': 0, 'valid': 1, 'test': 2}
        dataloaders = {}
        for split, split_dataset in datasets.items():
            shuffle = bool(
                args.shuffle and split == 'train' and
                cfg.dataset != 'fmg_chiral')
            sampler = None
            if split == 'train' and getattr(cfg, 'ddp', False):
                sampler = DistributedSampler(
                    split_dataset,
                    num_replicas=int(cfg.world_size),
                    rank=int(cfg.rank),
                    shuffle=shuffle,
                    seed=int(loader_seed),
                    drop_last=False,
                )
                shuffle = False
            dataloaders[split] = DataLoader(
                split_dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=collate_fn,
                worker_init_fn=_seed_worker,
                generator=_loader_generator(
                    int(loader_seed) + split_offsets.get(split, 0)),
            )
    elif cfg.dataset == 'cmcds_imb_edm' or 'geom' in cfg.dataset:
        from data.loaders.molecular import build_geom_dataset
        from data.loaders.molecular.metadata import get_dataset_info
        data_file = _resolve_geom_data_file(cfg)
        dataset_info = get_dataset_info(cfg.dataset, cfg.remove_h)
        filter_molecule_size = getattr(cfg, 'filter_molecule_size', None)
        sequential = bool(getattr(cfg, 'sequential', False))

        # Retrieve GEOM dataloaders.
        split_data = build_geom_dataset.load_split_data(data_file,
                                                        val_proportion=0.1,
                                                        test_proportion=0.1,
                                                        filter_size=filter_molecule_size)
        transform = build_geom_dataset.GeomDrugsTransform(dataset_info,
                                                          cfg.include_charges,
                                                          cfg.device,
                                                          sequential)
        dataloaders = {}
        for key, data_list in zip(['train', 'valid', 'test'], split_data):
            dataset = build_geom_dataset.GeomDrugsDataset(data_list,
                                                          transform=transform)
            shuffle = (key == 'train') and not sequential

            dataloaders[key] = build_geom_dataset.GeomDrugsDataLoader(
                sequential=sequential, dataset=dataset,
                batch_size=cfg.batch_size,
                shuffle=shuffle)
        del split_data
        charge_scale = None
    else:
        raise ValueError(f'Unknown dataset {cfg.dataset}')

    return dataloaders, charge_scale


def filter_atoms(datasets, n_nodes):
    for key in datasets:
        dataset = datasets[key]
        idxs = dataset.data['num_atoms'] == n_nodes
        for key2 in dataset.data:
            dataset.data[key2] = dataset.data[key2][idxs]

        datasets[key].num_pts = dataset.data['one_hot'].size(0)
        datasets[key].perm = None
    return datasets
