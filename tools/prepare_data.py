"""Convert the data of the article's repository to the format of this lab.

Source: the authors' DrugSynergy repository
(github.com/LBiophyEvo/DrugSynergy), folder data/oneil. It holds the O'Neil
screening campaign as the article uses it:

    data/oneil/loewe/loewe.feather    measurements and Loewe synergy scores
    data/oneil/cell_lines_ge.feather  gene expression of the cell lines
    data/oneil/cell_lines_onehot.feather
    data/oneil/mol_*_dic.joblib       the drug representations

Usage:
    python3 tools/prepare_data.py PATH/TO/DrugSynergy-main

The source files use the Feather v2 format and pickled PyTorch tensors. This
script reads them with the pure Python readers in tools/, so that neither
pyarrow nor torch is necessary. If pyarrow is installed, pandas.read_feather
does the same in one line.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ipc
import torch_pickle

OUT = Path(__file__).resolve().parent.parent / "data"

# name in the lab -> name of the file in the article's repository
DRUG_REPRESENTATIONS = {"morgan": "mol_morgan_dic.joblib",
                        "onehot": "mol_onehot_dic.joblib",
                        "maccs": "mol_maccs_dic.joblib",
                        "map4": "mol_map4_dic.joblib",
                        "rdkit": "mol_rdkit_dic.joblib",
                        "chembert": "mol_chembert_384_dic.joblib"}


def read_cell_matrix(path):
    """Read a cell line table and return the names and the matrix."""
    cols, _ = ipc.read_feather(path)
    feat = [k for k in cols if k.startswith("feat_")]
    names = np.asarray(cols["cell_line_name"])
    matrix = np.stack([cols[f"feat_{i}"] for i in range(len(feat))],
                      axis=1).astype(np.float32)
    return names, matrix


def main(repo: Path):
    src = repo / "data" / "oneil"

    # --- measurements -----------------------------------------------------
    cols, n = ipc.read_feather(src / "loewe" / "loewe.feather")

    # Read the maps BEFORE any change. A DataFrame can share the memory of
    # these arrays, and a change in place then breaks the correspondence.
    smiles, tissue_of = {}, {}
    for i in range(n):
        smiles[cols["Drug1_ID"][i]] = cols["Drug1"][i]
        smiles[cols["Drug2_ID"][i]] = cols["Drug2"][i]
        tissue_of[cols["Cell_Line_ID"][i]] = cols["tissue_name"][i]
    assert len(set(smiles.values())) == len(smiles), \
        "two drugs share one SMILES: the correspondence is broken"

    table = pd.DataFrame({
        "drug_a": np.array(cols["Drug1_ID"], dtype=object, copy=True),
        "drug_b": np.array(cols["Drug2_ID"], dtype=object, copy=True),
        "cell_line": np.array(cols["Cell_Line_ID"], dtype=object, copy=True),
        "synergy_score": np.round(cols["synergy_loewe"], 4),
        "is_synergy": cols["target"].astype(int),
    })

    # A pair has no order. Put the two drugs in a fixed order, so that one
    # pair does not count as two different pairs in the splits.
    swap = table.drug_a > table.drug_b
    table.loc[swap, ["drug_a", "drug_b"]] = table.loc[swap, ["drug_b", "drug_a"]].values

    # --- cell lines -------------------------------------------------------
    cell_names, expression = read_cell_matrix(src / "cell_lines_ge.feather")
    keep = [i for i, c in enumerate(cell_names) if c in tissue_of]
    cell_names, expression = cell_names[keep], expression[keep]
    tissues = np.array([tissue_of[c] for c in cell_names])

    onehot_names, onehot = read_cell_matrix(src / "cell_lines_onehot.feather")
    order = [list(onehot_names).index(c) for c in cell_names]
    cell_onehot = onehot[order]

    # --- drugs ------------------------------------------------------------
    used = sorted(set(table.drug_a) | set(table.drug_b))
    drug_names = np.array(used)
    drug_arrays = {}
    for name, filename in DRUG_REPRESENTATIONS.items():
        path = src / filename
        if not path.exists():
            print(f"  (absent, ignored: {filename})")
            continue
        rep = torch_pickle.load(path)
        rep.pop("shape", None)
        missing = [d for d in used if d not in rep]
        assert not missing, f"{filename}: no vector for {missing}"
        drug_arrays[name] = np.stack([np.asarray(rep[d]) for d in used]).astype(np.float32)

    # --- write ------------------------------------------------------------
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "measurements.csv", index=False)
    pd.DataFrame({"cell_line": cell_names, "tissue": tissues}
                 ).to_csv(OUT / "cell_lines.csv", index=False)
    pd.DataFrame({"drug": drug_names, "smiles": [smiles[d] for d in drug_names]}
                 ).to_csv(OUT / "drugs.csv", index=False)
    np.savez_compressed(OUT / "drug_features.npz", drug=drug_names, **drug_arrays)
    np.savez_compressed(OUT / "cell_features.npz", cell_line=cell_names,
                        tissue=tissues, expression=expression, onehot=cell_onehot)

    pairs = set(zip(table.drug_a, table.drug_b))
    print(f"{len(table)} measurements · {len(drug_names)} drugs · "
          f"{len(cell_names)} cell lines · {len(set(tissues))} tissues")
    print(f"{len(pairs)} different pairs · "
          f"{table.is_synergy.sum()} synergistic ({table.is_synergy.mean():.2%})")
    for name, a in drug_arrays.items():
        print(f"  drug representation {name:9s} {a.shape}")
    print(f"  cell representation expression {expression.shape}")
    print(f"  cell representation onehot     {cell_onehot.shape}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
