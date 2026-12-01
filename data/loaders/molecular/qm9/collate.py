import torch


def batch_stack(props):
    """
    Stack a list of torch.tensors so they are padded to the size of the
    largest tensor along each axis.

    Parameters
    ----------
    props : list of Pytorch Tensors
        Pytorch tensors to stack

    Returns
    -------
    props : Pytorch tensor
        Stacked pytorch tensor.

    Notes
    -----
    TODO : Review whether the behavior when elements are not tensors is safe.
    """
    if not torch.is_tensor(props[0]):
        return torch.tensor(props)
    elif props[0].dim() == 0:
        return torch.stack(props)
    else:
        return torch.nn.utils.rnn.pad_sequence(props, batch_first=True, padding_value=0)


def batch_stack_pairs(props):
    """Pad dense pair tensors along both node axes before stacking.

    ``pad_sequence`` only pads axis zero and therefore cannot batch square
    ``N x N`` bond tensors from molecules with different node counts.  JoDo
    uses dense pair states, so both node axes must share the batch maximum.
    Any trailing channel axes are preserved unchanged.
    """
    if not props or not all(torch.is_tensor(prop) for prop in props):
        raise TypeError('dense pair properties must be non-empty tensors')
    first = props[0]
    if first.dim() < 2:
        raise ValueError('dense pair properties require at least two axes')
    trailing_shape = first.shape[2:]
    max_nodes = max(prop.size(0) for prop in props)
    stacked = first.new_zeros(
        (len(props), max_nodes, max_nodes, *trailing_shape))
    for index, prop in enumerate(props):
        if prop.dim() != first.dim() or prop.shape[2:] != trailing_shape:
            raise ValueError('dense pair properties have inconsistent channels')
        if prop.size(0) != prop.size(1):
            raise ValueError('dense pair properties must be square')
        nodes = prop.size(0)
        stacked[index, :nodes, :nodes] = prop
    return stacked


def drop_zeros(props, to_keep):
    """
    Function to drop zeros from batches when the entire dataset is padded to the largest molecule size.

    Parameters
    ----------
    props : Pytorch tensor
        Full Dataset


    Returns
    -------
    props : Pytorch tensor
        The dataset with  only the retained information.

    Notes
    -----
    TODO : Review whether the behavior when elements are not tensors is safe.
    """
    if not torch.is_tensor(props[0]):
        return props
    elif props[0].dim() == 0:
        return props
    else:
        return props[:, to_keep, ...]


class PreprocessQM9:
    def __init__(self, load_charges=True, include_aromatic=False):
        self.load_charges = load_charges
        self.include_aromatic = bool(include_aromatic)

    def add_trick(self, trick):
        self.tricks.append(trick)

    def collate_fn(self, batch):
        """
        Collation function that collates datapoints into the batch format for cormorant

        Parameters
        ----------
        batch : list of datapoints
            The data to be collated.

        Returns
        -------
        batch : dict of Pytorch tensors
            The collated data.
        """
        pair_properties = {'edge_features', 'edge_types'}
        batch = {
            prop: (
                batch_stack_pairs([mol[prop] for mol in batch])
                if prop in pair_properties else
                batch_stack([mol[prop] for mol in batch]))
            for prop in batch[0].keys()
        }

        to_keep = (batch['charges'].sum(0) > 0)

        trimmed = {}
        for key, prop in batch.items():
            if key in {'edge_features', 'edge_types'}:
                # JODO's dense pair variables have two node axes; trim both
                # with the identical batch-level padding mask.
                trimmed[key] = prop[:, to_keep][:, :, to_keep]
            else:
                trimmed[key] = drop_zeros(prop, to_keep)
        batch = trimmed

        if 'edge_types' in batch:
            # Exact JODO EdgeCom representation.  QM9 uses two channels and
            # drops aromatic bonds; GEOM-Drugs keeps aromaticity explicitly
            # as a third channel.  In both cases the bond-order channel only
            # represents single/double/triple bonds and is divided by three.
            edge_type = batch.pop('edge_types')
            edge_aromatic = (edge_type == 4).float()
            edge_bond = edge_type.float()
            edge_bond = torch.where(
                edge_bond == 4, torch.zeros_like(edge_bond), edge_bond)
            edge_connectivity = edge_bond != 0
            if self.include_aromatic:
                edge_connectivity |= edge_aromatic != 0
            edge_channels = [
                edge_connectivity.float(),
                edge_bond / 3.0,
            ]
            if self.include_aromatic:
                edge_channels.append(edge_aromatic)
            batch['edge_features'] = torch.stack(edge_channels, dim=-1)

        atom_mask = batch['charges'] > 0
        batch['atom_mask'] = atom_mask

        #Obtain edges
        batch_size, n_nodes = atom_mask.size()
        edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)

        #mask diagonal
        diag_mask = ~torch.eye(edge_mask.size(1), dtype=torch.bool).unsqueeze(0)
        edge_mask *= diag_mask

        #edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
        batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

        if self.load_charges:
            batch['charges'] = batch['charges'].unsqueeze(2)
        else:
            batch['charges'] = torch.zeros(0)
        return batch
