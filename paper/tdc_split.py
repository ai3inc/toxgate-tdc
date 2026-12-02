"""TDC's train/validation split for the ADMET group, reimplemented line by line from tdc/utils/split.py (create_scaffold_split).

get_train_valid_split(seed, benchmark) in PyTDC reads <benchmark>/train_val.csv and calls create_scaffold_split(train_val, seed,
frac=[0.875, 0.125, 0.0], entity="Drug"). The scaffold is MurckoScaffoldSmiles(mol, includeChirality=False). The current RDKit build
raises 'bad any cast' in that function, so the scaffold string is computed through MolHash (Murcko scaffold) and stripped of
stereochemistry; two molecules fall in one group exactly when their Murcko scaffolds are equal, which is all the split uses
(verified against PyTDC's own function under an older RDKit: paper/check_tdc_split.py).
"""
from collections import defaultdict
from random import Random


def _scaffold(smiles, mode):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if mode == "murcko":      # the function PyTDC calls
        from rdkit.Chem.Scaffolds import MurckoScaffold
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    from rdkit.Chem import rdMolHash
    h = rdMolHash.MolHash(m, rdMolHash.HashFunction.MurckoScaffold)
    sm = Chem.MolFromSmiles(h) if h else None
    if sm is None:
        return h
    Chem.RemoveStereochemistry(sm)
    return Chem.MolToSmiles(sm)


def create_scaffold_split(df, seed, frac=(0.875, 0.125, 0.0), entity="Drug", mode="molhash"):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    random = Random(seed)
    s = df[entity].values
    scaffolds = defaultdict(set)
    error_smiles = 0
    for i, smiles in enumerate(s):
        try:
            scaffold = _scaffold(smiles, mode)
            scaffolds[scaffold].add(i)
        except Exception:
            error_smiles += 1
    train, val, test = [], [], []
    train_size = int((len(df) - error_smiles) * frac[0])
    val_size = int((len(df) - error_smiles) * frac[1])
    test_size = (len(df) - error_smiles) - train_size - val_size
    index_sets = list(scaffolds.values())
    big_index_sets, small_index_sets = [], []
    for index_set in index_sets:
        if len(index_set) > val_size / 2 or len(index_set) > test_size / 2:
            big_index_sets.append(index_set)
        else:
            small_index_sets.append(index_set)
    random.seed(seed)
    random.shuffle(big_index_sets)
    random.shuffle(small_index_sets)
    index_sets = big_index_sets + small_index_sets
    if frac[2] == 0:
        for index_set in index_sets:
            if len(train) + len(index_set) <= train_size:
                train += index_set
            else:
                val += index_set
    else:
        for index_set in index_sets:
            if len(train) + len(index_set) <= train_size:
                train += index_set
            elif len(val) + len(index_set) <= val_size:
                val += index_set
            else:
                test += index_set
    return {"train": df.iloc[train].reset_index(drop=True), "valid": df.iloc[val].reset_index(drop=True), "test": df.iloc[test].reset_index(drop=True)}
