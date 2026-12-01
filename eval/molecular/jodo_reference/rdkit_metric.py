from rdkit import Chem
import copy

def mol2smiles(mol):
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)

def eval_rdmol(rd_mols, train_smiles=None):
    # validity and complete rate
    valid_smiles = []

    complete_n = 0
    for mol in rd_mols:
        mol = copy.deepcopy(mol)
        smiles = mol2smiles(mol)
        if smiles is not None:
            try:
                mol_frags = Chem.rdmolops.GetMolFrags(mol, asMols=True)
            except:
                continue
            if len(mol_frags) == 1:
                complete_n += 1
            largest_mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())
            smiles = mol2smiles(largest_mol)
            valid_smiles.append(smiles)

    Validity = len(valid_smiles) / len(rd_mols)
    Complete = complete_n / len(rd_mols)
    if Validity > 0:
        # unique & valid rate
        Unique = len(set(valid_smiles)) / len(rd_mols)
    else:
        Unique = 0

    Novelty = -1
    if train_smiles is not None:
        # num_novel = 0
        # for smiles in set(valid_smiles):
        #     if smiles not in train_smiles:
        #         num_novel += 1
        # Novelty = num_novel / len(rd_mols)
        gen_smiles_set = set(valid_smiles) - {None}
        train_set = set(train_smiles) - {None}
        Novelty = len(gen_smiles_set - train_set) / len(rd_mols)

    return dict(
        Validity=Validity,
        Complete=Complete,
        Unique=Unique,
        Novelty=Novelty
    )
